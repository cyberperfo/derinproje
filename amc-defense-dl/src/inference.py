"""
Canlı demo için çıkarım yardımcıları (Streamlit'ten bağımsız -> pytest ile test edilebilir).

    * list_checkpoints : outputs/checkpoints/*.pt dosyalarını bulur
    * load_model       : checkpoint -> (model, normalizer, meta)
    * simulate_frame   : seçilen modülasyon / SNR / kanal ile tek bir I/Q çerçevesi üretir
    * classify         : normalizasyon + softmax olasılıkları + dikkat ağırlıkları + gecikme
    * spectrum_db      : görselleştirme için güç spektrumu (dB)
    * snr_sweep        : bir modülasyon için SNR'ye göre canlı doğruluk taraması
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from src.models import build_model
from src.preprocessing import PROJECT_ROOT, IQNormalizer
from src.signal_generator import FRAME_LEN, ChannelConfig, generate_signals

CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
DISPLAY = {"cnn_bilstm_attn": "CNN-BiLSTM-Attention", "cnn1d": "1D-CNN",
           "cnn_bilstm_attn_aj": "CNN-BiLSTM-Attention (AJ)", "cnn1d_aj": "1D-CNN (AJ)"}


@dataclass
class LoadedModel:
    key: str
    name: str
    model: torch.nn.Module
    normalizer: IQNormalizer
    classes: List[str]
    device: torch.device
    meta: Dict = field(default_factory=dict)


@dataclass
class Prediction:
    probs: np.ndarray                 # (C,)
    pred: int
    attention: Optional[np.ndarray]   # (T,) veya None (1D-CNN)
    latency_ms: float


def list_checkpoints(directory: Path | str = CHECKPOINT_DIR) -> List[Path]:
    d = Path(directory)
    return sorted(d.glob("*.pt")) if d.exists() else []


def load_model(path: Path | str, device: Optional[torch.device] = None) -> LoadedModel:
    path = Path(path)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]), **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    meta = {k: ckpt.get(k) for k in ("model_name", "n_params", "test_acc", "best_epoch", "data_config")}
    return LoadedModel(path.stem, DISPLAY.get(path.stem, DISPLAY.get(ckpt["model_name"], path.stem)), model,
                       IQNormalizer.from_state_dict(ckpt["normalizer"]), list(ckpt["classes"]), device, meta)


def simulate_frame(mod: str, snr_db: float, channel: ChannelConfig, seed: Optional[int] = None,
                   n: int = 1, length: int = FRAME_LEN) -> np.ndarray:
    """(n, 2, length) float32 ham (normalize edilmemiş) I/Q."""
    rng = np.random.default_rng(seed)
    return generate_signals(mod, snr_db, n, length=length, channel=channel, rng=rng)


@torch.no_grad()
def classify(lm: LoadedModel, X: np.ndarray) -> List[Prediction]:
    """X: (2, L) veya (N, 2, L) ham I/Q -> her çerçeve için Prediction."""
    if X.ndim == 2:
        X = X[None]
    Xn = lm.normalizer.transform(X.astype(np.float32))
    xb = torch.from_numpy(np.ascontiguousarray(Xn)).to(lm.device)
    if lm.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits, att = lm.model(xb, return_attention=True)
    if lm.device.type == "cuda":
        torch.cuda.synchronize()
    latency = (time.perf_counter() - t0) * 1000 / len(X)
    probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
    att = None if att is None else att.float().cpu().numpy()
    return [Prediction(probs[i], int(probs[i].argmax()), None if att is None else att[i], latency)
            for i in range(len(X))]


def spectrum_db(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(2, L) I/Q -> (normalize frekans, güç dB), fftshift'li."""
    c = x[0] + 1j * x[1]
    w = np.hanning(len(c))
    S = np.fft.fftshift(np.fft.fft(c * w))
    p = 20 * np.log10(np.abs(S) / (np.abs(S).max() + 1e-12) + 1e-6)
    f = np.fft.fftshift(np.fft.fftfreq(len(c)))
    return f, p


def snr_sweep(lm: LoadedModel, mod: str, snrs: Sequence[int], channel: ChannelConfig,
              n_per_snr: int = 100, seed: int = 0) -> Dict[int, float]:
    """Her SNR'de n_per_snr yeni çerçeve üretip modelin doğruluğunu döndürür."""
    target = lm.classes.index(mod)
    out = {}
    for i, s in enumerate(snrs):
        X = simulate_frame(mod, s, channel, seed=seed + i, n=n_per_snr)
        preds = classify(lm, X)
        out[int(s)] = float(np.mean([p.pred == target for p in preds]))
    return out
