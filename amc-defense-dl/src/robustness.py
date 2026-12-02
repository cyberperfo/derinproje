"""
Dayanıklılık (genelleme) testi.

Eğitilmiş derin modeller farklı kanal koşullarında yeni üretilmiş (farklı seed'li)
test verisiyle değerlendirilir:
    * temiz eğitim koşulu (referans), sönümlemesiz AWGN, Rician
    * ton / dar bant gürültü karıştırıcı (farklı JSR; +10 dB karıştırıcıyla eğitim aralığının dışında)
    * 5x taşıyıcı frekans kayması (CFO), 5x Doppler (hızlı sönümleme)

outputs/checkpoints/ içinde karıştırıcıyla eğitilmiş modeller (…_aj.pt) varsa onlar da
değerlendirilir ve tabloda kendi temel modelleriyle farkları verilir.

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
import textwrap
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from src import evaluate as ev
from src.preprocessing import PROJECT_ROOT, IQNormalizer
from src.signal_generator import ChannelConfig, generate_dataset

plt = ev.plt


def clean_base(channel: Dict) -> ChannelConfig:
    """Eğitim kanalından karıştırıcı ayarlarını atar: referans senaryo her zaman karıştırıcısızdır
    (karıştırıcıyla eğitilmiş modeller de aynı temiz referansa göre karşılaştırılır)."""
    return replace(ChannelConfig(**channel), jammer="none", jsr_db=-10.0, jsr_db_max=None, jammer_prob=1.0)


def scenarios(base: ChannelConfig) -> List[Tuple[str, str, ChannelConfig]]:
    """(anahtar, görünen ad, kanal). İlk senaryo temiz eğitim koşuludur (referans).
    Senaryo seed'i sıraya bağlıdır; yeni senaryolar listenin SONUNA eklenir -> eski sayılar değişmez."""
    return [
        ("train", "Eğitim koşulu (karıştırıcısız)", base),
        ("awgn", "Yalnız AWGN (sönümlemesiz)", replace(base, fading="none")),
        ("rician", "Rician (K = 4 dB)", replace(base, fading="rician")),
        ("tone_m10", "Ton karıştırıcı, JSR −10 dB", replace(base, jammer="tone", jsr_db=-10.0)),
        ("tone_0", "Ton karıştırıcı, JSR 0 dB", replace(base, jammer="tone", jsr_db=0.0)),
        ("noise_m5", "Dar bant gürültü karıştırıcı, JSR −5 dB", replace(base, jammer="noise", jsr_db=-5.0)),
        ("cfo5", "5× frekans kayması (CFO)", replace(base, max_cfo=base.max_cfo * 5)),
        ("doppler5", "5× Doppler (hızlı sönümleme)", replace(base, max_doppler=base.max_doppler * 5)),
        ("noise_0", "Dar bant gürültü karıştırıcı, JSR 0 dB", replace(base, jammer="noise", jsr_db=0.0)),
        ("tone_10", "Ton karıştırıcı, JSR +10 dB (eğitim aralığı dışı)", replace(base, jammer="tone", jsr_db=10.0)),
        ("noise_10", "Gürültü karıştırıcı, JSR +10 dB (eğitim aralığı dışı)",
         replace(base, jammer="noise", jsr_db=10.0)),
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
    base = clean_base(models[0][4]["channel"])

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
        ax.set_title(textwrap.fill(results[k]["label"], 34), fontsize=9)  # uzun başlıklar komşuya taşmasın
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


def diff_pairs(models: List) -> List[Tuple[str, str, str]]:
    """Fark sütunları: (a, b, başlık) -> a − b.
    Karıştırıcıyla eğitilmiş (…_aj) modeller kendi temel modelleriyle karşılaştırılır;
    böyle bir çift yoksa ilk iki model karşılaştırılır."""
    keys = {mk: ml for mk, ml in models}
    pairs = [(mk, mk[:-3], f"AJ − temel ({keys[mk[:-3]]})") for mk, _ in models
             if mk.endswith("_aj") and mk[:-3] in keys]
    if not pairs and len(models) > 1:
        pairs = [(models[0][0], models[1][0], f"{models[0][1]} − {models[1][1]}")]
    return pairs


def write_md(results: Dict, models: List, path: Path) -> None:
    keys = list(results)
    ref = keys[0]
    pairs = diff_pairs(models)
    head = "| Senaryo | " + " | ".join(f"{ml} (SNR≥0)" for _, ml in models) + "".join(
        f" | Fark: {t}" for _, _, t in pairs) + " |"
    L = ["# Dayanıklılık testi", "",
         "Doğruluk, SNR ≥ 0 dB örnekleri üzerinden; parantez içi temiz eğitim koşuluna göre değişim (puan).",
         "(AJ) = karıştırıcıyla eğitilmiş model (anti-jamming); diğerleri karıştırıcısız eğitildi.", "",
         head, "|---|" + "---:|" * (len(models) + len(pairs))]
    for k in keys:
        cells = []
        for mk, _ in models:
            v = results[k]["models"][mk]["acc_snr_ge0"] * 100
            d = v - results[ref]["models"][mk]["acc_snr_ge0"] * 100
            cells.append(f"%{v:.1f}" + ("" if k == ref else f" ({d:+.1f})"))
        for a, b, _ in pairs:
            cells.append(f"{(results[k]['models'][a]['acc_snr_ge0'] - results[k]['models'][b]['acc_snr_ge0']) * 100:+.1f}")
        L.append(f"| {results[k]['label']} | " + " | ".join(cells) + " |")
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
