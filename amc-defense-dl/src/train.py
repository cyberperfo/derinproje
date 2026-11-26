"""
Derin model eğitimi.

    * Optimizasyon : AdamW (ağırlık sönümü ayrık) + CosineAnnealingLR
    * Düzenlileştirme: dropout, label smoothing, rastgele faz döndürme artırımı,
                       gradyan kırpma (LSTM için patlayan gradyana karşı)
    * EarlyStopping : doğrulama kaybı `patience` epoch iyileşmezse durur
    * Checkpoint    : en iyi doğrulama kaybındaki ağırlıklar + yeniden kurulum için
                      tüm yapılandırma (model, veri, normalizasyon, geçmiş)
    * GPU'da otomatik karma hassasiyet (AMP, fp16)

Kullanım (proje kökünden):
    python -m src.train --model cnn_bilstm_attn --n-per-pair 500
    python -m src.train --model cnn1d --n-per-pair 500
    python -m src.train --model cnn_bilstm_attn --source radioml
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.models import MODEL_REGISTRY, build_model, count_parameters, make_criterion
from src.preprocessing import (
    PROJECT_ROOT, DatasetBundle, IQNormalizer, make_dataloaders, prepare_dataset, set_seed, summarize,
)
from src.signal_generator import ChannelConfig

_BUNDLE_CACHE: Dict[str, DatasetBundle] = {}


# --------------------------------------------------------------------------- #
# Veri yapılandırması (train / classical / evaluate ortak)
# --------------------------------------------------------------------------- #
def add_data_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("veri")
    g.add_argument("--source", choices=["synthetic", "radioml"], default="synthetic")
    g.add_argument("--data-path", type=str, default=None, help="RadioML .pkl veya sentetik .npz yolu")
    g.add_argument("--n-per-pair", type=int, default=500, help="Sentetik: (sınıf, SNR) başına örnek")
    g.add_argument("--normalization", choices=IQNormalizer.METHODS, default="power")
    g.add_argument("--fading", choices=["none", "rayleigh", "rician"], default="rayleigh")
    g.add_argument("--jammer", choices=["none", "tone", "noise"], default="none")
    g.add_argument("--jsr-db", type=float, default=-10.0)
    g.add_argument("--seed", type=int, default=42)


def data_config_from_args(args) -> Dict:
    channel = ChannelConfig(fading=args.fading, jammer=args.jammer, jsr_db=args.jsr_db)
    return {
        "source": args.source, "path": args.data_path, "n_per_pair": args.n_per_pair,
        "normalization": args.normalization, "seed": args.seed, "channel": asdict(channel),
    }


def load_bundle(cfg: Dict) -> DatasetBundle:
    """Aynı yapılandırma -> aynı (deterministik) train/val/test ayrımı."""
    key = json.dumps(cfg, sort_keys=True)
    if key not in _BUNDLE_CACHE:
        _BUNDLE_CACHE[key] = prepare_dataset(
            source=cfg["source"], path=cfg["path"], n_per_pair=cfg["n_per_pair"],
            normalization=cfg["normalization"], seed=cfg["seed"],
            channel=ChannelConfig(**cfg["channel"]),
        )
    return _BUNDLE_CACHE[key]


# --------------------------------------------------------------------------- #
# Eğitim yardımcıları
# --------------------------------------------------------------------------- #
class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best = float("inf")
        self.counter = 0

    def step(self, value: float) -> bool:
        """Değer iyileştiyse True döner."""
        if value < self.best - self.min_delta:
            self.best, self.counter = value, 0
            return True
        self.counter += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.counter >= self.patience


def run_epoch(model: nn.Module, loader, criterion, device: torch.device,
              optimizer: Optional[torch.optim.Optimizer] = None,
              scaler: Optional[torch.amp.GradScaler] = None, use_amp: bool = False,
              grad_clip: float = 5.0) -> Tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train(args) -> Path:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp

    data_cfg = data_config_from_args(args)
    bundle = load_bundle(data_cfg)
    print(summarize(bundle), "\n")
    loaders = make_dataloaders(bundle, batch_size=args.batch_size, num_workers=args.num_workers,
                               augment=not args.no_augment, seed=args.seed)

    model_kwargs = {"input_features": args.input_features}
    model = build_model(args.model, num_classes=len(bundle.classes), **model_kwargs).to(device)
    n_params = count_parameters(model)
    criterion = make_criterion(args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    stopper = EarlyStopping(patience=args.patience)

    run_name = args.run_name or args.model
    out_dir = Path(args.out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoints" / f"{run_name}.pt"

    print(f"Model: {args.model} ({n_params:,} parametre) | cihaz: {device} | AMP: {use_amp}")
    print(f"{'Epoch':>5} {'train_loss':>10} {'train_acc':>9} {'val_loss':>9} {'val_acc':>8} {'lr':>9} {'sn':>6}")

    history, best_epoch, best_state = [], 0, None
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler,
                                    use_amp, args.grad_clip)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device, use_amp=use_amp)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        dt = time.perf_counter() - t0
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "lr": lr, "time_s": dt})

        improved = stopper.step(va_loss)
        if improved:
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"{epoch:>5} {tr_loss:>10.4f} {tr_acc:>9.4f} {va_loss:>9.4f} {va_acc:>8.4f} {lr:>9.2e} {dt:>6.1f}"
              + ("  *" if improved else ""))
        if stopper.should_stop:
            print(f"Erken durdurma: {args.patience} epoch boyunca val_loss iyileşmedi.")
            break

    if best_state is None:  # val_loss hiç sonlu olmadıysa (NaN) son ağırlıkları kullan
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    te_loss, te_acc = run_epoch(model, loaders["test"], criterion, device, use_amp=use_amp)
    print(f"\nEn iyi epoch: {best_epoch} | test_loss {te_loss:.4f} | test_acc {te_acc:.4f}")

    torch.save({
        "model_name": args.model,
        "model_kwargs": model_kwargs,
        "model_state": best_state,
        "n_params": n_params,
        "classes": bundle.classes,
        "snrs": bundle.snrs,
        "normalizer": bundle.normalizer.state_dict(),
        "data_config": data_cfg,
        "history": history,
        "best_epoch": best_epoch,
        "test_acc": te_acc,
        "train_args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }, ckpt_path)
    with open(out_dir / "results" / f"{run_name}_history.json", "w", encoding="utf-8") as f:
        json.dump({"history": history, "best_epoch": best_epoch, "test_acc": te_acc, "n_params": n_params},
                  f, indent=2)
    print(f"Checkpoint: {ckpt_path}")
    return ckpt_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AMC derin model eğitimi")
    p.add_argument("--model", choices=list(MODEL_REGISTRY), default="cnn_bilstm_attn")
    p.add_argument("--input-features", choices=["iq", "iq_ap"], default="iq_ap")
    p.add_argument("--run-name", type=str, default=None, help="Çıktı adı (varsayılan: model adı)")
    add_data_args(p)
    g = p.add_argument_group("eğitim")
    g.add_argument("--epochs", type=int, default=60)
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=1e-2)
    g.add_argument("--label-smoothing", type=float, default=0.05)
    g.add_argument("--patience", type=int, default=10)
    g.add_argument("--grad-clip", type=float, default=5.0)
    g.add_argument("--num-workers", type=int, default=2)
    g.add_argument("--no-augment", action="store_true")
    g.add_argument("--no-amp", action="store_true")
    g.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
