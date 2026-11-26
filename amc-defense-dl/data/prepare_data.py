"""
Veri hazırlama aracı.

Sentetik veri (indirme gerektirmez, hızlı prototipleme):
    python data/prepare_data.py synthetic --n-per-pair 500 --fading rayleigh
    python data/prepare_data.py synthetic --n-per-pair 200 --jammer tone --jsr-db -5

RadioML 2016.10a (gerçek veri):
    1) https://www.deepsig.ai/datasets adresinden RML2016.10a.tar.bz2 dosyasını indirin
       (lisans: CC BY-NC-SA 4.0).
    2) python data/prepare_data.py radioml --archive <indirilen>/RML2016.10a.tar.bz2
       -> data/RML2016.10a_dict.pkl çıkarılır ve doğrulanır.
"""
from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.preprocessing import DATA_DIR, load_radioml2016, save_npz  # noqa: E402
from src.signal_generator import MODULATIONS, ChannelConfig, generate_dataset  # noqa: E402


def _print_stats(X, y, snr, classes) -> None:
    print(f"\nX: {X.shape} {X.dtype}  |  toplam {len(y):,} örnek")
    print(f"SNR seviyeleri: {sorted(np.unique(snr).tolist())}")
    print("Sınıf dağılımı:")
    for ci, c in enumerate(classes):
        print(f"  {c:<7} {int((y == ci).sum()):>7}")


def cmd_synthetic(args) -> None:
    channel = ChannelConfig(fading=args.fading, jammer=args.jammer, jsr_db=args.jsr_db)
    X, y, snr = generate_dataset(n_per_pair=args.n_per_pair, channel=channel, seed=args.seed)
    out = Path(args.out) if args.out else DATA_DIR / f"synthetic_{args.fading}_{args.jammer}_n{args.n_per_pair}_s{args.seed}.npz"
    save_npz(out, X, y, snr, MODULATIONS)
    _print_stats(X, y, snr, MODULATIONS)
    print(f"\nKaydedildi: {out}")


def _safe_extract_pkl(archive: Path, dest: Path) -> Path:
    """Arşivden yalnızca .pkl dosyasını, yol geçişi (path traversal) olmadan çıkarır."""
    with tarfile.open(archive, "r:*") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".pkl")]
        if not members:
            raise RuntimeError("Arşivde .pkl dosyası bulunamadı.")
        m = members[0]
        target = dest / Path(m.name).name
        with tar.extractfile(m) as src, open(target, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    return target


def cmd_radioml(args) -> None:
    if args.archive:
        pkl = _safe_extract_pkl(Path(args.archive), DATA_DIR)
        print(f"Çıkarıldı: {pkl}")
    else:
        pkl = Path(args.path)
    X, y, snr, classes = load_radioml2016(pkl)
    _print_stats(X, y, snr, classes)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synthetic", help="Sentetik I/Q veri seti üret")
    s.add_argument("--n-per-pair", type=int, default=200)
    s.add_argument("--fading", choices=["none", "rayleigh", "rician"], default="rayleigh")
    s.add_argument("--jammer", choices=["none", "tone", "noise"], default="none")
    s.add_argument("--jsr-db", type=float, default=-10.0)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", type=str, default=None)
    s.set_defaults(func=cmd_synthetic)

    r = sub.add_parser("radioml", help="RadioML 2016.10a arşivini aç ve doğrula")
    r.add_argument("--archive", type=str, default=None, help="RML2016.10a.tar.bz2 yolu")
    r.add_argument("--path", type=str, default=str(DATA_DIR / "RML2016.10a_dict.pkl"))
    r.set_defaults(func=cmd_radioml)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
