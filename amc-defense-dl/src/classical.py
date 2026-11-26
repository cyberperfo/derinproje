"""
Klasik ML baseline'ları: elle tasarlanmış öznitelikler + Random Forest / SVM.

Literatürdeki "öznitelik tabanlı (feature-based) AMC" yaklaşımını temsil eder:
    * Yüksek dereceli kümülantlar (Swami & Sadler, 2000): |C20|, |C40|, |C41|, |C42|, |C60|, |C63|
    * Anlık genlik / faz / frekans istatistikleri (Azzouz & Nandi, 1996): sigma_aa, gamma_max, ...
    * Spektral öznitelikler: düzlük, x^2 ve x^4 spektral tepe oranları (BPSK / QPSK ayırımı)

Derin modellerle AYNI test kümesi kullanılır (aynı veri yapılandırması + seed).
Çıktı: outputs/results/{rf,svm}_preds.npz  -> src/evaluate.py tarafından okunur.

Kullanım:
    python -m src.classical --models rf svm --n-per-pair 500
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessing import PROJECT_ROOT, set_seed
from src.train import add_data_args, data_config_from_args, load_bundle

FEATURE_NAMES = [
    "|C20|", "|C40|", "|C41|", "|C42|", "|C60|", "|C63|",
    "sigma_aa", "gamma_max", "kurt_amp", "papr",
    "std_dphi", "std_abs_dphi", "mean_abs_dphi", "kurt_dphi",
    "spec_flatness", "peak_x1", "peak_x2", "peak_x4",
]


def extract_features(X: np.ndarray) -> np.ndarray:
    """(N, 2, L) I/Q -> (N, F) öznitelik matrisi."""
    x = X[:, 0].astype(np.float64) + 1j * X[:, 1].astype(np.float64)
    x = x / (np.sqrt(np.mean(np.abs(x) ** 2, axis=1, keepdims=True)) + 1e-12)
    L = x.shape[1]

    def M(p: int, q: int) -> np.ndarray:
        return np.mean(x ** (p - q) * np.conj(x) ** q, axis=1)

    M20, M21, M40, M41, M42, M60, M63 = M(2, 0), M(2, 1), M(4, 0), M(4, 1), M(4, 2), M(6, 0), M(6, 3)
    C40 = M40 - 3 * M20 ** 2
    C41 = M41 - 3 * M20 * M21
    C42 = M42 - np.abs(M20) ** 2 - 2 * M21 ** 2
    C60 = M60 - 15 * M20 * M40 + 30 * M20 ** 3
    C63 = M63 - 9 * C42 * M21 - 6 * M21 ** 3
    cumulants = [np.abs(c) for c in (M20, C40, C41, C42, C60, C63)]

    amp = np.abs(x)
    a_cn = amp / (amp.mean(axis=1, keepdims=True) + 1e-12) - 1.0
    sigma_aa = np.std(np.abs(a_cn), axis=1)
    gamma_max = np.max(np.abs(np.fft.fft(a_cn, axis=1)) ** 2, axis=1) / L
    kurt_amp = kurtosis(amp, axis=1)
    papr = np.max(amp ** 2, axis=1) / np.mean(amp ** 2, axis=1)

    dphi = np.angle(x[:, 1:] * np.conj(x[:, :-1]))
    std_dphi = np.std(dphi, axis=1)
    std_abs_dphi = np.std(np.abs(dphi), axis=1)
    mean_abs_dphi = np.mean(np.abs(dphi), axis=1)
    kurt_dphi = kurtosis(dphi, axis=1)

    def peak_ratio(s: np.ndarray) -> np.ndarray:
        p = np.abs(np.fft.fft(s, axis=1)) ** 2
        return p.max(axis=1) / (p.sum(axis=1) + 1e-12)

    p = np.abs(np.fft.fft(x, axis=1)) ** 2 + 1e-12
    flatness = np.exp(np.mean(np.log(p), axis=1)) / np.mean(p, axis=1)

    feats = np.stack(cumulants + [
        sigma_aa, gamma_max, kurt_amp, papr,
        std_dphi, std_abs_dphi, mean_abs_dphi, kurt_dphi,
        flatness, peak_ratio(x), peak_ratio(x ** 2), peak_ratio(x ** 4),
    ], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_classifier(name: str, seed: int):
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale", random_state=seed))
    raise ValueError(f"Bilinmeyen klasik model: {name!r}")


def main() -> None:
    p = argparse.ArgumentParser(description="Klasik ML baseline (RF / SVM)")
    add_data_args(p)
    p.add_argument("--models", nargs="+", choices=["rf", "svm"], default=["rf", "svm"])
    p.add_argument("--svm-max-train", type=int, default=15000,
                   help="SVM eğitimi O(n^2); eğitim kümesinden en fazla bu kadar örnek kullanılır")
    p.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs"))
    args = p.parse_args()

    set_seed(args.seed)
    data_cfg = data_config_from_args(args)
    bundle = load_bundle(data_cfg)
    out_dir = Path(args.out_dir) / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    F_tr, F_va, F_te = (extract_features(s.X) for s in (bundle.train, bundle.val, bundle.test))
    print(f"[öznitelik] {F_tr.shape[1]} öznitelik, {time.perf_counter() - t0:.1f} sn")

    rng = np.random.default_rng(args.seed)
    for name in args.models:
        Xtr, ytr = F_tr, bundle.train.y
        if name == "svm" and len(ytr) > args.svm_max_train:
            idx = rng.choice(len(ytr), args.svm_max_train, replace=False)
            Xtr, ytr = Xtr[idx], ytr[idx]
        clf = build_classifier(name, args.seed)
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr)
        train_time = time.perf_counter() - t0
        val_acc = float((clf.predict(F_va) == bundle.val.y).mean())
        t0 = time.perf_counter()
        y_pred = clf.predict(F_te)
        infer_ms = (time.perf_counter() - t0) / len(y_pred) * 1000
        test_acc = float((y_pred == bundle.test.y).mean())
        print(f"[{name}] eğitim {train_time:.1f} sn ({len(ytr)} örnek) | val {val_acc:.4f} | test {test_acc:.4f}")

        np.savez_compressed(
            out_dir / f"{name}_preds.npz",
            y_true=bundle.test.y, y_pred=y_pred.astype(np.int64), snr=bundle.test.snr,
            classes=np.array(bundle.classes),
            meta=np.array(json.dumps({"train_time_s": train_time, "n_train": int(len(ytr)),
                                      "infer_ms_per_sample": infer_ms, "val_acc": val_acc,
                                      "data_config": data_cfg})),
        )
        if name == "rf":
            imp = sorted(zip(FEATURE_NAMES, clf.feature_importances_), key=lambda t: -t[1])
            print("  En önemli öznitelikler: " + ", ".join(f"{n} ({v:.3f})" for n, v in imp[:6]))


if __name__ == "__main__":
    main()
