"""
AMC modelleri (PyTorch).

1) CNN1D               : Karşılaştırma (baseline) modeli — saf 1D evrişimli ağ.
2) CNNBiLSTMAttention  : Ana model — 1D-CNN + BiLSTM + Multi-Head Self-Attention + Attention Pooling.

Her iki model de girişi (B, 2, L) ham I/Q olarak alır. İçerideki IQFeatureExpander
isteğe bağlı olarak iki fiziksel kanal ekler (input_features="iq_ap"):
    * genlik      |x[t]|                       -> AM / QAM genlik seviyeleri
    * faz farkı   arg(x[t] * conj(x[t-1])) / pi -> anlık frekans; sabit faz kaymasına
                                                  karşı değişmez (FSK / FM / PSK geçişleri)
Böylece karşılaştırma adildir: iki model de aynı girdiyi görür, fark yalnızca mimaridir.

Kayıp fonksiyonu: CrossEntropyLoss (softmax + negatif log-olabilirlik, çok sınıflı
sınıflandırma için maksimum olabilirlik kestirimi). Düşük SNR'de etiketler fiilen
belirsiz olduğundan hafif label smoothing (varsayılan 0.05) aşırı güveni azaltır.

Komut satırı (özet + parametre sayısı + gecikme ölçümü):
    python -m src.models
"""
from __future__ import annotations

import math
import time
from typing import Dict, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Ortak yapı taşları
# --------------------------------------------------------------------------- #
class IQFeatureExpander(nn.Module):
    """(B, 2, L) I/Q -> (B, C, L).  mode="iq": C=2,  mode="iq_ap": C=4 (I, Q, genlik, faz farkı)."""

    def __init__(self, mode: str = "iq_ap"):
        super().__init__()
        if mode not in ("iq", "iq_ap"):
            raise ValueError("input_features 'iq' veya 'iq_ap' olmalı")
        self.mode = mode

    @property
    def out_channels(self) -> int:
        return 2 if self.mode == "iq" else 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "iq":
            return x
        i, q = x[:, 0], x[:, 1]
        amp = torch.sqrt(i * i + q * q + 1e-12)
        i_prev = F.pad(i[:, :-1], (1, 0))
        q_prev = F.pad(q[:, :-1], (1, 0))
        dphi = torch.atan2(q * i_prev - i * q_prev, i * i_prev + q * q_prev) / math.pi
        return torch.cat([x, amp.unsqueeze(1), dphi.unsqueeze(1)], dim=1)


def conv_block(c_in: int, c_out: int, k: int) -> nn.Sequential:
    """Conv1d -> BatchNorm -> ReLU  ('same' dolgulu; BN olduğu için bias gereksiz)."""
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
    )


class AttentionPooling(nn.Module):
    """Toplamsal (Bahdanau) dikkat havuzlama:
        e_t = v^T tanh(W h_t),  a = softmax(e),  c = sum_t a_t h_t
    a_t ağırlıkları hangi zaman adımlarının karara katkı verdiğini gösterir (demo görselleştirmesi).
    """

    def __init__(self, d_model: int, hidden: int = 128):
        super().__init__()
        self.proj = nn.Linear(d_model, hidden)
        self.score = nn.Linear(hidden, 1, bias=False)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e = self.score(torch.tanh(self.proj(h))).squeeze(-1)  # (B, T)
        a = torch.softmax(e, dim=1)
        ctx = torch.bmm(a.unsqueeze(1), h).squeeze(1)          # (B, D)
        return ctx, a


# --------------------------------------------------------------------------- #
# 1) Baseline: saf 1D-CNN
# --------------------------------------------------------------------------- #
class CNN1D(nn.Module):
    """
    Giriş (B,2,128) -> [özellik] (B,4,128)
      Blok1: Conv(4->64,  k=7) BN ReLU MaxPool2  -> (B, 64, 64)
      Blok2: Conv(64->64, k=5) BN ReLU MaxPool2  -> (B, 64, 32)
      Blok3: Conv(64->128,k=3) BN ReLU MaxPool2  -> (B,128, 16)
      Blok4: Conv(128->128,k=3) BN ReLU MaxPool2 -> (B,128,  8)
      Global Ortalama Havuzlama                  -> (B,128)
      FC 128 -> ReLU -> Dropout(0.5) -> FC 11
    Yalnızca yerel (alıcı alanı sınırlı) örüntüleri görür; uzun menzilli zamansal
    bağımlılık modellemesi yoktur -> ana modelle karşılaştırmanın amacı budur.
    """

    def __init__(self, num_classes: int = 11, input_features: str = "iq_ap",
                 channels: Tuple[int, ...] = (64, 64, 128, 128),
                 kernels: Tuple[int, ...] = (7, 5, 3, 3), dropout: float = 0.5):
        super().__init__()
        self.features = IQFeatureExpander(input_features)
        layers, c = [], self.features.out_channels
        for c_out, k in zip(channels, kernels):
            layers += [conv_block(c, c_out, k), nn.MaxPool1d(2)]
            c = c_out
        self.cnn = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(c, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        logits = self.classifier(self.pool(self.cnn(self.features(x))))
        return (logits, None) if return_attention else logits


# --------------------------------------------------------------------------- #
# 2) Ana model: 1D-CNN + BiLSTM + Self-Attention
# --------------------------------------------------------------------------- #
class CNNBiLSTMAttention(nn.Module):
    """
    Giriş (B,2,128) -> [özellik] (B,4,128)
      CNN ön-uç (yerel faz/genlik geçişleri):
        Conv(4->64,  k=7) BN ReLU                 -> (B, 64,128)
        Conv(64->64, k=5) BN ReLU  MaxPool2       -> (B, 64, 64)
        Conv(64->128,k=3) BN ReLU  Dropout(0.2)   -> (B,128, 64)
      transpoz                                    -> (B, 64,128)  [T=64 zaman adımı]
      BiLSTM x2 (gizli 128/yön, katmanlar arası dropout 0.3) -> (B, 64,256)
      Multi-Head Self-Attention (4 kafa) + artık bağlantı + LayerNorm -> (B, 64,256)
      Attention Pooling (zaman adımı ağırlıkları a_t)               -> (B,256)
      FC 256->128 -> GELU -> Dropout(0.5) -> FC 128->11
    """

    def __init__(self, num_classes: int = 11, input_features: str = "iq_ap",
                 conv_channels: Tuple[int, int, int] = (64, 64, 128),
                 conv_kernels: Tuple[int, int, int] = (7, 5, 3),
                 lstm_hidden: int = 128, lstm_layers: int = 2, attn_heads: int = 4,
                 lstm_dropout: float = 0.3, cls_dropout: float = 0.5):
        super().__init__()
        self.features = IQFeatureExpander(input_features)
        c0 = self.features.out_channels
        c1, c2, c3 = conv_channels
        k1, k2, k3 = conv_kernels
        self.cnn = nn.Sequential(
            conv_block(c0, c1, k1),
            conv_block(c1, c2, k2),
            nn.MaxPool1d(2),
            conv_block(c2, c3, k3),
            nn.Dropout(0.2),
        )
        self.bilstm = nn.LSTM(c3, lstm_hidden, num_layers=lstm_layers, batch_first=True,
                              bidirectional=True, dropout=lstm_dropout if lstm_layers > 1 else 0.0)
        d = 2 * lstm_hidden
        self.mhsa = nn.MultiheadAttention(d, attn_heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.pool = AttentionPooling(d, 128)
        self.classifier = nn.Sequential(
            nn.Linear(d, 128), nn.GELU(), nn.Dropout(cls_dropout), nn.Linear(128, num_classes),
        )
        self._init_lstm()

    def _init_lstm(self) -> None:
        """Xavier (giriş), ortogonal (tekrarlayan) ağırlıklar; unutma kapısı bias = 1
        (uzun dizilerde gradyan akışını kolaylaştırır)."""
        for name, p in self.bilstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
                h = p.shape[0] // 4
                p.data[h:2 * h].fill_(1.0)  # PyTorch kapı sırası: i, f, g, o

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        h = self.cnn(self.features(x)).transpose(1, 2)   # (B, T, C)
        h, _ = self.bilstm(h)                            # (B, T, 2H)
        a, _ = self.mhsa(h, h, h, need_weights=False)
        h = self.norm(h + a)
        ctx, weights = self.pool(h)                      # (B, 2H), (B, T)
        logits = self.classifier(ctx)
        return (logits, weights) if return_attention else logits


# --------------------------------------------------------------------------- #
# Fabrika, kayıp fonksiyonu, özet
# --------------------------------------------------------------------------- #
MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "cnn1d": CNN1D,
    "cnn_bilstm_attn": CNNBiLSTMAttention,
}


def build_model(name: str, num_classes: int = 11, **kwargs) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Bilinmeyen model {name!r}. Seçenekler: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes=num_classes, **kwargs)


def make_criterion(label_smoothing: float = 0.05) -> nn.CrossEntropyLoss:
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, input_shape: Tuple[int, ...] = (1, 2, 128)) -> str:
    """Üst seviye blokların çıkış boyutları ve parametre sayıları (Slayt 5 tablosu)."""
    shapes: Dict[str, Tuple[int, ...]] = {}
    hooks = []
    for name, m in model.named_children():
        def hook(_m, _inp, out, name=name):
            out = out[0] if isinstance(out, tuple) else out
            shapes[name] = tuple(out.shape)
        hooks.append(m.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hooks:
        h.remove()

    lines = [f"{model.__class__.__name__}", f"{'Blok':<12}{'Çıkış boyutu':<22}{'Parametre':>12}", "-" * 46]
    for name, m in model.named_children():
        n = sum(p.numel() for p in m.parameters())
        lines.append(f"{name:<12}{str(shapes.get(name, '-')):<22}{n:>12,}")
    lines += ["-" * 46, f"{'TOPLAM':<34}{count_parameters(model):>12,}"]
    return "\n".join(lines)


@torch.no_grad()
def measure_latency(model: nn.Module, batch: int = 1, length: int = 128,
                    device: str = "cpu", reps: int = 50) -> float:
    """Ortalama çıkarım süresi (ms / batch) — gerçek zamanlılık iddiası için."""
    model = model.to(device).eval()
    x = torch.randn(batch, 2, length, device=device)
    for _ in range(10):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000.0


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device}\n")
    for name in MODEL_REGISTRY:
        model = build_model(name)
        print(model_summary(model))
        for b in (1, 256):
            ms = measure_latency(model, batch=b, device=device)
            print(f"  Gecikme (batch={b:>3}): {ms:7.2f} ms  ->  {b / ms * 1000:,.0f} sinyal/sn")
        print()
    print(f"Kayıp fonksiyonu: {make_criterion()}")


if __name__ == "__main__":
    main()
