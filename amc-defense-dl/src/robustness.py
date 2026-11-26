"""
Dayanıklılık (genelleme) testi — yeniden eğitim YOK.

Eğitilmiş derin modeller, eğitimde hiç görmedikleri kanal koşullarında yeni üretilmiş
(farklı seed'li) test verisiyle değerlendirilir:
    * eğitim koşulu (referans), sönümlemesiz AWGN, Rician
    * ton / dar bant gürültü karıştırıcı (farklı JSR)
    * 5x taşıyıcı frekans kayması (CFO), 5x Doppler (hızlı sönümleme)

Çıktı : outputs/figures/robustness_bar.png    Senaryo başına SNR ≥ 0 dB doğruluğu
        outputs/figures/robustness_snr.png    Senaryo başına SNR-doğruluk eğrileri
        outputs/results/robustness.json       Tüm sayılar
        outputs/results/robustness.md         Tablo (sunum / rapor için)

Kullanım:
    python -m src.robustness                  # T4 GPU'da ~2-3 dk
    python -m src.robustness --n-per-pair 50  # daha hızlı, daha gürültülü ölçüm
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from src import evaluate as ev
from src.preprocessing import PROJECT_ROOT, IQNormalizer
from src.signal_generator import ChannelConfig, generate_dataset

plt = ev.plt


def scenarios(base: ChannelConfig) -> List[Tuple[str, str, ChannelConfig]]:
    """(anahtar, görünen ad, kanal). İlk senaryo eğitim koşuludur (referans)."""
    return [
        ("train", "Eğitim koşulu", base),
        ("awgn", "Yalnız AWGN (sönümlemesiz)", replace(base, fading="none")),
        ("rician", "Rician (K = 4 dB)", replace(base, fading="rician")),
        ("tone_m10", "Ton karıştırıcı, JSR −10 dB", replace(base, jammer="tone", jsr_db=-10.0)),
        ("tone_0", "Ton karıştırıcı, JSR 0 dB", replace(base, jammer="tone", jsr_db=0.0)),
        ("noise_m5", "Dar bant gürültü karıştırıcı, JSR −5 dB", replace(base, jammer="noise", jsr_db=-5.0)),
        ("cfo5", "5× frekans kayması (CFO)", replace(base, max_cfo=base.max_cfo * 5)),
        ("doppler5", "5× Doppler (hızlı sönümleme)", replace(base, max_doppler=base.max_doppler * 5)),
    ]


def summarize(y: np.ndarray, pred: np.ndarray, snr: np.ndarray) -> Dict:
    ok = y == pred
    return {
        "accuracy": float(ok.mean()),
        "acc_snr_ge0": float(ok[snr >= 0].mean()),
        "per_snr": {int(s): float(ok[snr == s].mean()) for s in np.unique(snr)},
    }


def run(ckpt_paths: List[Path], n_per_pair: int, seed: int, device: torch.device) -> Tuple[Dict, List]:
    models = []
    for p in ckpt_paths:
        model, ck = ev.load_checkpoint(p, device)
        models.append((p.stem, ev.DISPLAY.get(p.stem, p.stem), model, IQNormalizer.from_state_dict(ck["normalizer"]),
                       ck["data_config"]))
    if not models:
        raise SystemExit("outputs/checkpoints/*.pt bulunamadı. Önce src.train çalıştırın.")
    if any(m[4].get("source") != "synthetic" for m in models):
        print("UYARI: RadioML ile eğitilmiş model sentetik kanal senaryolarında test ediliyor.")
    base = ChannelConfig(**models[0][4]["channel"])

    results: Dict[str, Dict] = {}
    scen = scenarios(base)
    for i, (key, label, ch) in enumerate(scen):
        X, y, snr = generate_dataset(n_per_pair=n_per_pair, channel=ch, seed=seed + i, verbose=False)
        results[key] = {"label": label, "models": {}}
        line = f"[{i + 1}/{len(scen)}] {label:<42}"
        for mkey, mlabel, model, norm, _ in models:
            pred = ev.predict_proba(model, norm.transform(X), device).argmax(1)
            results[key]["models"][mkey] = summarize(y, pred, snr)
            line += f"  {mlabel}: %{results[key]['models'][mkey]['acc_snr_ge0'] * 100:5.1f}"
        print(line + "   (SNR ≥ 0 dB)")
    return results, [(m[0], m[1]) for m in models]


def plot_bar(results: Dict, models: List, path: Path) -> None:
    keys = list(results)
    n = len(models)
    h = 0.8 / n
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(keys) + 1.4))
    yy = np.arange(len(keys))[::-1]
    for j, (mk, ml) in enumerate(models):
        c, _ = ev.style_for(mk)
        vals = [results[k]["models"][mk]["acc_snr_ge0"] * 100 for k in keys]
        pos = yy + (n - 1) / 2 * h - j * h
        ax.barh(pos, vals, height=h * 0.92, color=c, label=ml, zorder=3)
        for p, v in zip(pos, vals):
            ax.text(v + 0.8, p, f"{v:.1f}", va="center", fontsize=8, color=ev.INK2)
    ref = [results[keys[0]]["models"][mk]["acc_snr_ge0"] * 100 for mk, _ in models]
    ax.axvline(max(ref), color=ev.AXIS, ls=":", lw=1.2, zorder=1)
    ax.set_yticks(yy, [results[k]["label"] for k in keys])
    ax.set_xlim(0, 105)
    ax.grid(axis="y", visible=False)
    ax.set(title="Dayanıklılık: eğitimde görülmemiş kanal koşulları", xlabel="Doğruluk, SNR ≥ 0 dB (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_snr(results: Dict, models: List, path: Path) -> None:
    keys = list(results)
    cols = 4
    rows = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.7 * rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, k in zip(axes, keys):
        for mk, ml in models:
            c, m = ev.style_for(mk)
            per = results[k]["models"][mk]["per_snr"]
            s = sorted(per)
            ax.plot(s, [per[v] * 100 for v in s], color=c, marker=m, ms=3, lw=1.6, label=ml)
        ax.set_title(results[k]["label"], fontsize=9)
        ax.set_ylim(0, 100)
    for ax in axes[len(keys):]:
        ax.set_visible(False)
    for ax in axes[(rows - 1) * cols:]:
        ax.set_xlabel("SNR (dB)")
    for ax in axes[::cols]:
        ax.set_ylabel("Doğruluk (%)")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle("SNR'a göre doğruluk — dayanıklılık senaryoları", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_md(results: Dict, models: List, path: Path) -> None:
    keys = list(results)
    ref = keys[0]
    head = "| Senaryo | " + " | ".join(f"{ml} (SNR≥0)" for _, ml in models) + " | Fark (" + \
           (f"{models[0][1]} − {models[1][1]}" if len(models) > 1 else "—") + ") |"
    L = ["# Dayanıklılık testi (yeniden eğitim yok)", "",
         "Doğruluk, SNR ≥ 0 dB örnekleri üzerinden; parantez içi eğitim koşuluna göre değişim (puan).", "",
         head, "|---|" + "---:|" * (len(models) + 1)]
    for k in keys:
        cells = []
        for mk, _ in models:
            v = results[k]["models"][mk]["acc_snr_ge0"] * 100
            d = v - results[ref]["models"][mk]["acc_snr_ge0"] * 100
            cells.append(f"%{v:.1f}" + ("" if k == ref else f" ({d:+.1f})"))
        diff = "—" if len(models) < 2 else \
            f"{(results[k]['models'][models[0][0]]['acc_snr_ge0'] - results[k]['models'][models[1][0]]['acc_snr_ge0']) * 100:+.1f}"
        L.append(f"| {results[k]['label']} | " + " | ".join(cells) + f" | {diff} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Dayanıklılık testi (görülmemiş kanal koşulları)")
    p.add_argument("--checkpoints", nargs="*", default=None, help="(varsayılan: outputs/checkpoints/*.pt)")
    p.add_argument("--n-per-pair", type=int, default=100, help="Senaryo başına (sınıf, SNR) örnek sayısı")
    p.add_argument("--seed", type=int, default=7000, help="Eğitim verisinden farklı olmalı")
    p.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    args = p.parse_args()

    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev.apply_style()

    ckpts = [Path(c) for c in args.checkpoints] if args.checkpoints is not None \
        else sorted((out / "checkpoints").glob("*.pt"))
    ckpts.sort(key=lambda c: ev.ORDER.index(c.stem) if c.stem in ev.ORDER else len(ev.ORDER))
    results, models = run(ckpts, args.n_per_pair, args.seed, device)

    plot_bar(results, models, out / "figures" / "robustness_bar.png")
    plot_snr(results, models, out / "figures" / "robustness_snr.png")
    with open(out / "results" / "robustness.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    write_md(results, models, out / "results" / "robustness.md")
    print(f"\n[grafik] {out / 'figures' / 'robustness_bar.png'}\n[grafik] {out / 'figures' / 'robustness_snr.png'}")
    print(f"[rapor]  {out / 'results' / 'robustness.md'}")


if __name__ == "__main__":
    main()
