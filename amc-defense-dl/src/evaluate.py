"""
Model değerlendirme ve karşılaştırma.

Girdi : outputs/checkpoints/*.pt          (derin modeller, src/train.py)
        outputs/results/*_preds.npz        (klasik modeller, src/classical.py)
Çıktı : outputs/figures/loss_acc_curve.png  Eğitim / doğrulama kayıp ve doğruluk eğrileri
        outputs/figures/snr_accuracy.png    SNR'a göre doğruluk (tüm modeller)
        outputs/figures/cm_low_snr.png      Düşük SNR karışıklık matrisi (ana model)
        outputs/figures/cm_high_snr.png     Yüksek SNR karışıklık matrisi (ana model)
        outputs/results/metrics.json        Tüm sayısal metrikler
        outputs/results/error_analysis.md   Karşılaştırma tablosu + en çok karışan sınıflar + teknik açıklama

Kullanım:
    python -m src.evaluate                       # tüm checkpoint ve tahmin dosyalarını otomatik bulur
    python -m src.evaluate --low-snr -10 -2 --high-snr 0 18
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from src.models import build_model  # noqa: E402
from src.preprocessing import PROJECT_ROOT  # noqa: E402
from src.train import load_bundle  # noqa: E402

# --------------------------------------------------------------------------- #
# Görsel stil (renk modele bağlıdır, sıraya değil -> tüm grafiklerde tutarlı)
# --------------------------------------------------------------------------- #
DISPLAY = {"cnn_bilstm_attn": "CNN-BiLSTM-Attention", "cnn1d": "1D-CNN",
           "cnn_bilstm_attn_aj": "CNN-BiLSTM-Attention (AJ)", "cnn1d_aj": "1D-CNN (AJ)", "rf": "Random Forest", "svm": "SVM"}
ORDER = ["cnn_bilstm_attn", "cnn_bilstm_attn_aj", "cnn1d", "cnn1d_aj", "rf", "svm"]
SERIES_COLORS = {"cnn_bilstm_attn": "#257de0", "cnn1d": "#f47230", "cnn_bilstm_attn_aj": "#0e3d7e",
                 "cnn1d_aj": "#a8420f", "rf": "#00b894", "svm": "#f2a600"}
EXTRA_COLORS = ["#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = {"cnn_bilstm_attn": "o", "cnn1d": "s", "cnn_bilstm_attn_aj": "o", "cnn1d_aj": "s", "rf": "^", "svm": "D"}
EXTRA_MARKERS = ["v", "P", "X", "*"]
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.labelsize": 10,
        "legend.frameon": False, "legend.fontsize": 9,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "lines.linewidth": 2.0, "lines.markersize": 5,
    })


_extra_assign: Dict[str, int] = {}


def style_for(key: str) -> Tuple[str, str]:
    if key in SERIES_COLORS:
        return SERIES_COLORS[key], MARKERS[key]
    i = _extra_assign.setdefault(key, len(_extra_assign)) % len(EXTRA_COLORS)
    return EXTRA_COLORS[i], EXTRA_MARKERS[i]


# --------------------------------------------------------------------------- #
# Sonuçların yüklenmesi
# --------------------------------------------------------------------------- #
@dataclass
class ModelResult:
    key: str
    label: str
    y_true: np.ndarray
    y_pred: np.ndarray
    snr: np.ndarray
    classes: List[str]
    kind: str = "dl"
    history: Optional[list] = None
    best_epoch: Optional[int] = None
    n_params: Optional[int] = None


@torch.no_grad()
def predict_proba(model: torch.nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch_size])).to(device)
        out.append(torch.softmax(model(xb).float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def load_checkpoint(path: Path, device: torch.device) -> Tuple[torch.nn.Module, Dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], num_classes=len(ckpt["classes"]), **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt


def load_dl_result(path: Path, device: torch.device) -> ModelResult:
    model, ckpt = load_checkpoint(path, device)
    bundle = load_bundle(ckpt["data_config"])
    probs = predict_proba(model, bundle.test.X, device)
    key = path.stem
    return ModelResult(key, DISPLAY.get(key, key), bundle.test.y, probs.argmax(1), bundle.test.snr,
                       list(ckpt["classes"]), "dl", ckpt.get("history"), ckpt.get("best_epoch"), ckpt.get("n_params"))


def load_classical_result(path: Path) -> ModelResult:
    with np.load(path, allow_pickle=False) as d:
        key = path.stem.replace("_preds", "")
        return ModelResult(key, DISPLAY.get(key, key), d["y_true"], d["y_pred"], d["snr"],
                           [str(c) for c in d["classes"]], "classical")


# --------------------------------------------------------------------------- #
# Metrikler
# --------------------------------------------------------------------------- #
def compute_metrics(r: ModelResult) -> Dict:
    correct = r.y_true == r.y_pred
    snrs = sorted(np.unique(r.snr).tolist())
    per_snr = {int(s): float(correct[r.snr == s].mean()) for s in snrs}
    labels = list(range(len(r.classes)))
    f1_cls = f1_score(r.y_true, r.y_pred, labels=labels, average=None, zero_division=0)
    return {
        "label": r.label,
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(r.y_true, r.y_pred, labels=labels, average="macro", zero_division=0)),
        "acc_snr_ge0": float(correct[r.snr >= 0].mean()),
        "acc_at_max_snr": per_snr[snrs[-1]],
        "peak_snr_acc": max(per_snr.values()),
        "per_snr": per_snr,
        "per_class_f1": {c: float(v) for c, v in zip(r.classes, f1_cls)},
        "n_params": r.n_params,
        "best_epoch": r.best_epoch,
    }


def region_cm(r: ModelResult, lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray, float, int]:
    mask = (r.snr >= lo) & (r.snr <= hi)
    cm = confusion_matrix(r.y_true[mask], r.y_pred[mask], labels=list(range(len(r.classes))))
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    acc = float((r.y_true[mask] == r.y_pred[mask]).mean() * 100.0)
    return cm, cm_pct, acc, int(mask.sum())


# --------------------------------------------------------------------------- #
# Grafikler
# --------------------------------------------------------------------------- #
def plot_loss_acc(results: List[ModelResult], path: Path) -> bool:
    dl = [r for r in results if r.history]
    if not dl:
        return False
    fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in dl:
        c, _ = style_for(r.key)
        ep = [h["epoch"] for h in r.history]
        for ax, k, scale in ((ax_l, "loss", 1.0), (ax_a, "acc", 100.0)):
            ax.plot(ep, [h[f"train_{k}"] * scale for h in r.history], color=c, ls="--", lw=1.5)
            ax.plot(ep, [h[f"val_{k}"] * scale for h in r.history], color=c, ls="-")
            if r.best_epoch:
                b = r.history[r.best_epoch - 1]
                ax.plot(r.best_epoch, b[f"val_{k}"] * scale, marker="o", ms=8, color=c, mec=SURFACE, mew=2, zorder=5)
    ax_l.set(title="Kayıp (Loss)", xlabel="Epoch", ylabel="Cross-entropy")
    ax_a.set(title="Doğruluk", xlabel="Epoch", ylabel="Doğruluk (%)")
    handles = [Line2D([], [], color=style_for(r.key)[0], label=r.label) for r in dl]
    handles += [Line2D([], [], color=INK2, ls="--", lw=1.5, label="Eğitim"),
                Line2D([], [], color=INK2, ls="-", label="Doğrulama"),
                Line2D([], [], color=INK2, ls="", marker="o", ms=8, mec=SURFACE, mew=2, label="En iyi epoch")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def _spread(values: List[float], gap: float, top: float) -> List[float]:
    """Doğrudan etiketlerin üst üste binmemesi için dikey konumları ayırır (girdi sıralı)."""
    pos = list(values)
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    if pos and pos[-1] > top:
        pos[-1] = top
        for i in range(len(pos) - 2, -1, -1):
            pos[i] = min(pos[i], pos[i + 1] - gap)
    return pos


def plot_snr_accuracy(results: List[ModelResult], metrics: Dict[str, Dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ends = []
    snrs = None
    for r in results:
        c, m = style_for(r.key)
        per = metrics[r.key]["per_snr"]
        snrs = sorted(per)
        y = [per[s] * 100 for s in snrs]
        ax.plot(snrs, y, color=c, marker=m, ms=5, label=r.label, zorder=3)
        ends.append((y[-1], r.label, snrs[-1]))
    n_cls = len(results[0].classes)
    chance = 100.0 / n_cls
    ax.axhline(chance, color=AXIS, ls=":", lw=1.2, zorder=1)
    ax.text(snrs[0], chance + 1.5, f"Şans seviyesi (%{chance:.1f})", color=INK2, fontsize=8)

    if len(results) <= 4:  # doğrudan etiketler (lejant da mevcut)
        ends.sort()
        ys = _spread([e[0] for e in ends], gap=4.5, top=101)
        for (y_end, label, x_end), y_txt in zip(ends, ys):
            ax.annotate(label, xy=(x_end, y_end), xytext=(x_end + 1.0, y_txt), textcoords="data",
                        fontsize=8.5, color=INK, va="center")
        ax.set_xlim(snrs[0] - 1, snrs[-1] + 11)
    ax.set_xticks([s for s in snrs if s % 4 == 0])
    ax.set_ylim(0, 104)
    ax.set(title="SNR'a göre sınıflandırma doğruluğu (test kümesi)", xlabel="SNR (dB)", ylabel="Doğruluk (%)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(r: ModelResult, lo: int, hi: int, title: str, path: Path) -> None:
    _, cm_pct, acc, n = region_cm(r, lo, hi)
    k = len(r.classes)
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    mesh = ax.pcolormesh(cm_pct, cmap=cmap, vmin=0, vmax=100, edgecolors=SURFACE, linewidth=2)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(k) + 0.5)
    ax.set_yticks(np.arange(k) + 0.5)
    ax.set_xticklabels(r.classes, rotation=45, ha="right")
    ax.set_yticklabels(r.classes)
    ax.tick_params(length=0)
    for i in range(k):
        for j in range(k):
            v = cm_pct[i, j]
            if v >= 1:
                ax.text(j + 0.5, i + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if v >= 55 else INK)
    cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label("Satır yüzdesi (%)", color=INK2)
    ax.set_title(f"{title}\n{r.label} | SNR {lo}…{hi} dB | doğruluk %{acc:.1f} | n={n:,}")
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Hata analizi
# --------------------------------------------------------------------------- #
EXPLANATIONS = {
    frozenset({"QAM16", "QAM64"}): (
        "İkisi de kare ızgaralı QAM; QAM16 noktaları QAM64 ızgarasının alt kümesine çok yakındır. "
        "128 örneklik çerçeve (8 örnek/sembol) yalnızca ~16 sembol içerir: 64 noktalı takımyıldızı "
        "doldurmaya yetmez. Gürültü ve sönümleme genlik seviyelerini bulanıklaştırır; 4. derece "
        "kümülantlar da birbirine yakındır (|C42| ≈ 0.68 ve 0.62)."),
    frozenset({"AM-DSB", "WBFM"}): (
        "Kaynak sinyaldeki sessiz kesitlerde AM-DSB de WBFM de saf taşıyıcıya dönüşür; bu "
        "çerçeveler fiziksel olarak ayırt edilemez. İkisi de yavaş değişen analog mesaj taşır; "
        "kısa pencerede (128 örnek) FM'in frekans sapması da sınırlı görünür. RadioML'de de "
        "bilinen bir karışıklıktır."),
    frozenset({"8PSK", "QPSK"}): (
        "QPSK fazları 8PSK fazlarının alt kümesidir; ikisi de sabit genlikli. Faz gürültüsü, CFO ve "
        "düşük SNR faz dağılımını genişletince π/4 aralıklı noktalar ayrışamaz."),
    frozenset({"CPFSK", "GFSK"}): (
        "İkisi de sürekli fazlı, sabit zarflı ikili FSK'dır; GFSK yalnızca frekans geçişlerini "
        "Gauss filtresiyle yumuşatır. Gürültü bu ince geçiş farkını maskeler."),
    frozenset({"BPSK", "PAM4"}): (
        "İkisi de tek boyutlu (gerçel) takımyıldızdır; rastgele faz dönmesinden sonra da bir doğru "
        "üzerinde kalırlar. Ayrım yalnızca genlik seviye sayısına (2 / 4) dayanır; gürültü bunu bulanıklaştırır."),
    frozenset({"GFSK", "WBFM"}): (
        "İkisi de sabit zarflı frekans modülasyonudur; fark mesajın sayısal (ikili) ya da analog olmasıdır. "
        "Düşük SNR'de anlık frekans izi gürültüye gömülür."),
    frozenset({"CPFSK", "WBFM"}): (
        "İkisi de sabit zarflı frekans modülasyonudur; anlık frekansın kesikli (FSK) mi sürekli (FM) mi "
        "olduğu düşük SNR'de ayırt edilemez."),
    frozenset({"AM-DSB", "AM-SSB"}): (
        "İkisi de genlik modülasyonu ailesindendir; düşük SNR'de taşıyıcı bileşeni ve tek/çift yan bant "
        "yapısı gürültüyle örtülür."),
}


def explain(true_c: str, pred_c: str, low_region: bool) -> str:
    key = frozenset({true_c, pred_c})
    if key in EXPLANATIONS:
        return EXPLANATIONS[key]
    if pred_c == "AM-SSB" and low_region:
        return ("'Gürültü havuzu' etkisi: sessiz kesitli AM-SSB çerçeveleri pratikte saf gürültüdür. Model, "
                "yapısı gürültü altında kaybolan sinyalleri bu sınıfa atamayı öğrenir.")
    if low_region:
        return ("Sinyal gücü gürültü seviyesinin altında; ayırt edici faz/genlik yapısı gürültüye gömülü. "
                "Hata, kısa gözlem penceresinin (128 örnek) bilgi sınırından kaynaklanır.")
    return "Yüksek SNR'de nadir görülen karışıklık; sönümleme derinliği (Rayleigh) veya CFO kaynaklı olabilir."


def top_confusions(cm: np.ndarray, cm_pct: np.ndarray, classes: List[str], k: int = 5):
    pairs = [(cm_pct[i, j], cm[i, j], classes[i], classes[j])
             for i in range(len(classes)) for j in range(len(classes)) if i != j and cm[i, j] > 0]
    return sorted(pairs, reverse=True)[:k]


def write_report(results: List[ModelResult], metrics: Dict[str, Dict], main: ModelResult,
                 low: Tuple[int, int], high: Tuple[int, int], path: Path) -> None:
    L = [f"# Hata Analizi ve Model Karşılaştırması", "",
         f"Ana model: **{main.label}** — test kümesi: {len(main.y_true):,} örnek", "",
         "## Model karşılaştırması (test kümesi)", "",
         "| Model | Parametre | Genel doğruluk | Makro F1 | Ort. doğruluk (SNR ≥ 0 dB) | "
         f"Doğruluk @ {max(metrics[main.key]['per_snr'])} dB |",
         "|---|---:|---:|---:|---:|---:|"]
    for r in results:
        m = metrics[r.key]
        params = f"{m['n_params']:,}" if m["n_params"] else "— (öznitelik tabanlı)"
        L.append(f"| {r.label} | {params} | %{m['accuracy'] * 100:.1f} | {m['macro_f1']:.3f} | "
                 f"%{m['acc_snr_ge0'] * 100:.1f} | %{m['acc_at_max_snr'] * 100:.1f} |")

    L += ["", f"## Sınıf bazlı F1 — {main.label}", "", "| Sınıf | F1 |", "|---|---:|"]
    for c, v in metrics[main.key]["per_class_f1"].items():
        L.append(f"| {c} | {v:.3f} |")

    for name, (lo, hi), is_low in (("Düşük SNR", low, True), ("Yüksek SNR", high, False)):
        cm, cm_pct, acc, n = region_cm(main, lo, hi)
        L += ["", f"## En çok karışan sınıflar — {name} ({lo}…{hi} dB, doğruluk %{acc:.1f}, n={n:,})", ""]
        for pct, cnt, t, p in top_confusions(cm, cm_pct, main.classes):
            L.append(f"- **{t} → {p}**: {t} örneklerinin %{pct:.1f}'i ({cnt} örnek) {p} olarak tahmin edildi.  ")
            L.append(f"  *Neden:* {explain(t, p, is_low)}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Ana akış
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="AMC model değerlendirme")
    p.add_argument("--checkpoints", nargs="*", default=None, help="(varsayılan: outputs/checkpoints/*.pt)")
    p.add_argument("--classical", nargs="*", default=None, help="(varsayılan: outputs/results/*_preds.npz)")
    p.add_argument("--main", type=str, default="cnn_bilstm_attn", help="Karışıklık matrisi / hata analizi için model")
    p.add_argument("--low-snr", type=int, nargs=2, default=[-10, -2])
    p.add_argument("--high-snr", type=int, nargs=2, default=[0, 18])
    p.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    args = p.parse_args()

    out = Path(args.out_dir)
    fig_dir, res_dir = out / "figures", out / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    apply_style()

    ckpts = [Path(c) for c in args.checkpoints] if args.checkpoints is not None \
        else sorted((out / "checkpoints").glob("*.pt"))
    classical = [Path(c) for c in args.classical] if args.classical is not None \
        else sorted(res_dir.glob("*_preds.npz"))
    results = [load_dl_result(c, device) for c in ckpts] + [load_classical_result(c) for c in classical]
    if not results:
        raise SystemExit("Değerlendirilecek model yok. Önce src.train / src.classical çalıştırın.")
    results.sort(key=lambda r: ORDER.index(r.key) if r.key in ORDER else len(ORDER))

    ref = results[0]
    for r in results[1:]:
        if len(r.y_true) != len(ref.y_true) or not np.array_equal(r.y_true, ref.y_true):
            print(f"UYARI: {r.label} farklı bir test kümesiyle değerlendirilmiş (veri yapılandırması farklı). "
                  "Karşılaştırma geçersiz olabilir.")

    metrics = {r.key: compute_metrics(r) for r in results}
    main_r = next((r for r in results if r.key == args.main), next((r for r in results if r.kind == "dl"), results[0]))

    if plot_loss_acc(results, fig_dir / "loss_acc_curve.png"):
        print(f"[grafik] {fig_dir / 'loss_acc_curve.png'}")
    plot_snr_accuracy(results, metrics, fig_dir / "snr_accuracy.png")
    plot_confusion(main_r, *args.low_snr, "Karışıklık matrisi — düşük SNR", fig_dir / "cm_low_snr.png")
    plot_confusion(main_r, *args.high_snr, "Karışıklık matrisi — yüksek SNR", fig_dir / "cm_high_snr.png")
    for f in ("snr_accuracy.png", "cm_low_snr.png", "cm_high_snr.png"):
        print(f"[grafik] {fig_dir / f}")

    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    write_report(results, metrics, main_r, tuple(args.low_snr), tuple(args.high_snr), res_dir / "error_analysis.md")
    print(f"[rapor]  {res_dir / 'metrics.json'}\n[rapor]  {res_dir / 'error_analysis.md'}\n")

    print(f"{'Model':<22}{'Doğruluk':>10}{'Makro F1':>10}{'SNR≥0':>8}{'Maks SNR':>10}")
    for r in results:
        m = metrics[r.key]
        print(f"{r.label:<22}{m['accuracy']:>10.4f}{m['macro_f1']:>10.4f}{m['acc_snr_ge0']:>8.4f}{m['acc_at_max_snr']:>10.4f}")


if __name__ == "__main__":
    main()
