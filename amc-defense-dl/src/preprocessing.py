"""
Veri yükleme ve ön işleme boru hattı.

    * RadioML 2016.10a yükleyicisi (RML2016.10a_dict.pkl)
    * Sentetik veri (src/signal_generator.py) üretimi + .npz önbelleği
    * I/Q normalizasyonu (örnek bazlı güç / maks / kanal bazlı z-score)
    * (Sınıf x SNR) tabakalı Train / Val / Test ayrımı (%70 / %15 / %15)
    * PyTorch Dataset / DataLoader (opsiyonel faz döndürme artırımı)

Komut satırı (proje kökünden):
    python -m src.preprocessing --source synthetic --n-per-pair 200
    python -m src.preprocessing --source radioml --path data/RML2016.10a_dict.pkl
"""
from __future__ import annotations

import argparse
import math
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.signal_generator import JAMMERS, MODULATIONS, SNRS, ChannelConfig, generate_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RADIOML_PATH = DATA_DIR / "RML2016.10a_dict.pkl"
DEFAULT_SYNTHETIC_PATH = DATA_DIR / "synthetic_rml.npz"


# --------------------------------------------------------------------------- #
# Tekrar üretilebilirlik
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Python, NumPy ve PyTorch rastgele üreteçlerini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Ham veri yükleyiciler
# --------------------------------------------------------------------------- #
def load_radioml2016(path: Path | str = DEFAULT_RADIOML_PATH) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """RadioML 2016.10a sözlüğünü (X, y, snr, classes) dizilerine dönüştürür.

    Dosya, {(modülasyon, snr): ndarray(1000, 2, 128)} yapısında bir Python 2 pickle'ıdır.
    UYARI: pickle yüklemek kod çalıştırabilir; dosyayı yalnızca resmi DeepSig
    kaynağından indirin.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} bulunamadı. RML2016.10a.tar.bz2 arşivini https://www.deepsig.ai/datasets "
            "adresinden indirip 'python data/prepare_data.py radioml --archive <arşiv>' ile açın "
            "veya --source synthetic kullanın."
        )
    with open(path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    def _s(v):
        return v.decode() if isinstance(v, bytes) else v

    data = {(_s(k[0]), int(k[1])): v for k, v in raw.items()}
    classes = sorted({k[0] for k in data})
    snrs = sorted({k[1] for k in data})

    xs, ys, ss = [], [], []
    for ci, mod in enumerate(classes):
        for snr in snrs:
            arr = np.asarray(data[(mod, snr)], dtype=np.float32)
            xs.append(arr)
            ys.append(np.full(len(arr), ci, dtype=np.int64))
            ss.append(np.full(len(arr), snr, dtype=np.int16))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ss), classes


def save_npz(path: Path | str, X: np.ndarray, y: np.ndarray, snr: np.ndarray, classes: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y, snr=snr, classes=np.array(list(classes)))


def load_npz(path: Path | str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    with np.load(path, allow_pickle=False) as d:
        return d["X"].astype(np.float32), d["y"].astype(np.int64), d["snr"].astype(np.int16), [str(c) for c in d["classes"]]


def _jammer_tag(ch: ChannelConfig) -> str:
    """Önbellek dosya adı için karıştırıcı etiketi (farklı JSR/oran ayarları karışmasın)."""
    if ch.jammer == "none":
        return "none"
    tag = f"{ch.jammer}_jsr{ch.jsr_db:g}"
    if ch.jsr_db_max is not None:
        tag += f"to{ch.jsr_db_max:g}"
    if ch.jammer_prob < 1.0:
        tag += f"_p{ch.jammer_prob:g}"
    return tag


def add_channel_args(p: argparse.ArgumentParser) -> None:
    """Kanal / karıştırıcı komut satırı argümanları (preprocessing ve train ortak)."""
    p.add_argument("--fading", choices=["none", "rayleigh", "rician"], default="rayleigh")
    p.add_argument("--jammer", choices=list(JAMMERS), default="none",
                   help="mixed: her örnek için rastgele ton veya dar bant gürültü")
    p.add_argument("--jsr-db", type=float, default=-10.0, help="JSR (dB); --jsr-db-max ile alt sınır")
    p.add_argument("--jsr-db-max", type=float, default=None, help="Verilirse JSR ~ U[jsr-db, jsr-db-max]")
    p.add_argument("--jammer-prob", type=float, default=1.0, help="Karıştırılan örnek oranı (0-1)")


def channel_from_args(args) -> ChannelConfig:
    if not 0.0 <= args.jammer_prob <= 1.0:
        raise ValueError("--jammer-prob 0 ile 1 arasında olmalı")
    return ChannelConfig(fading=args.fading, jammer=args.jammer, jsr_db=args.jsr_db,
                         jsr_db_max=args.jsr_db_max, jammer_prob=args.jammer_prob)


def load_raw(source: str = "synthetic", path: Optional[Path | str] = None, n_per_pair: int = 200,
             seed: int = 2016, channel: Optional[ChannelConfig] = None,
             use_cache: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Kaynağa göre ham (normalize edilmemiş) veriyi döndürür.

    source="radioml"   : RadioML 2016.10a pickle dosyası
    source="synthetic" : sentetik üretim; path verilirse (veya varsayılan) .npz önbelleği kullanılır.
                         Önbellek parametreleri dosya adına yazılır -> farklı ayarlar karışmaz.
    """
    if source == "radioml":
        return load_radioml2016(path or DEFAULT_RADIOML_PATH)
    if source != "synthetic":
        raise ValueError("source 'synthetic' veya 'radioml' olmalı")

    channel = channel or ChannelConfig()
    if path is None:
        path = DATA_DIR / f"synthetic_{channel.fading}_{_jammer_tag(channel)}_n{n_per_pair}_s{seed}.npz"
    path = Path(path)
    if use_cache and path.exists():
        print(f"[veri] Önbellekten yükleniyor: {path}")
        return load_npz(path)

    print(f"[veri] Sentetik veri üretiliyor ({len(MODULATIONS)} sınıf x {len(SNRS)} SNR x {n_per_pair})...")
    X, y, snr = generate_dataset(n_per_pair=n_per_pair, channel=channel, seed=seed)
    if use_cache:
        save_npz(path, X, y, snr, MODULATIONS)
        print(f"[veri] Kaydedildi: {path}")
    return X, y, snr, list(MODULATIONS)


# --------------------------------------------------------------------------- #
# Normalizasyon
# --------------------------------------------------------------------------- #
class IQNormalizer:
    """I/Q normalizasyonu.

    power  : her çerçeve birim ortalama güce ölçeklenir (önerilen; alıcı AGC'sine denk,
             veri sızıntısı yok, eğitim istatistiği gerektirmez)
    max    : her çerçeve maks |I|,|Q| = 1 olacak şekilde ölçeklenir
    zscore : I ve Q kanalları için yalnızca EĞİTİM kümesinden hesaplanan ortalama/std
    none   : dönüşüm yok
    """
    METHODS = ("power", "max", "zscore", "none")

    def __init__(self, method: str = "power"):
        if method not in self.METHODS:
            raise ValueError(f"method {self.METHODS} içinden olmalı")
        self.method = method
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "IQNormalizer":
        if self.method == "zscore":
            self.mean_ = X.mean(axis=(0, 2)).astype(np.float32)
            self.std_ = (X.std(axis=(0, 2)) + 1e-8).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        single = X.ndim == 2  # tek çerçeve (2, L)
        if single:
            X = X[None]
        X = X.astype(np.float32, copy=True)
        if self.method == "power":
            energy = np.mean(np.sum(X ** 2, axis=1), axis=1)  # ortalama |x|^2
            X /= np.sqrt(energy + 1e-12)[:, None, None]
        elif self.method == "max":
            X /= np.max(np.abs(X), axis=(1, 2), keepdims=True) + 1e-12
        elif self.method == "zscore":
            if self.mean_ is None:
                raise RuntimeError("zscore için önce fit() çağrılmalı")
            X = (X - self.mean_[None, :, None]) / self.std_[None, :, None]
        return X[0] if single else X

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def state_dict(self) -> Dict:
        return {
            "method": self.method,
            "mean": None if self.mean_ is None else self.mean_.tolist(),
            "std": None if self.std_ is None else self.std_.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: Dict) -> "IQNormalizer":
        obj = cls(state["method"])
        if state.get("mean") is not None:
            obj.mean_ = np.asarray(state["mean"], dtype=np.float32)
            obj.std_ = np.asarray(state["std"], dtype=np.float32)
        return obj


# --------------------------------------------------------------------------- #
# Tabakalı ayrım
# --------------------------------------------------------------------------- #
@dataclass
class DataSplit:
    X: np.ndarray
    y: np.ndarray
    snr: np.ndarray

    def __len__(self) -> int:
        return len(self.y)


@dataclass
class DatasetBundle:
    train: DataSplit
    val: DataSplit
    test: DataSplit
    classes: List[str]
    snrs: List[int]
    normalizer: IQNormalizer
    source: str


def stratified_split(X: np.ndarray, y: np.ndarray, snr: np.ndarray,
                     ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
                     seed: int = 42) -> Tuple[DataSplit, DataSplit, DataSplit]:
    """(sınıf, SNR) çiftine göre tabakalı ayrım: her küme her SNR'de her sınıfı
    aynı oranda içerir -> SNR bazlı doğruluk eğrileri tarafsız olur."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("ratios toplamı 1 olmalı")
    strata = y.astype(np.int64) * 1000 + (snr.astype(np.int64) + 500)
    counts = np.unique(strata, return_counts=True)[1]
    if counts.min() < 10:
        raise ValueError(f"Her (sınıf, SNR) çiftinde en az 10 örnek gerekli (en az: {counts.min()}).")

    idx = np.arange(len(y))
    train_idx, rest_idx = train_test_split(idx, test_size=1.0 - ratios[0], stratify=strata, random_state=seed)
    test_frac = ratios[2] / (ratios[1] + ratios[2])
    val_idx, test_idx = train_test_split(rest_idx, test_size=test_frac, stratify=strata[rest_idx], random_state=seed)

    def _mk(i: np.ndarray) -> DataSplit:
        i = np.sort(i)
        return DataSplit(X[i], y[i], snr[i])

    return _mk(train_idx), _mk(val_idx), _mk(test_idx)


def prepare_dataset(source: str = "synthetic", path: Optional[Path | str] = None, n_per_pair: int = 200,
                    normalization: str = "power", ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
                    seed: int = 42, channel: Optional[ChannelConfig] = None,
                    use_cache: bool = True) -> DatasetBundle:
    """Yükle -> ayır -> (yalnız train üzerinde fit) normalize et."""
    X, y, snr, classes = load_raw(source, path, n_per_pair=n_per_pair, seed=seed,
                                  channel=channel, use_cache=use_cache)
    train, val, test = stratified_split(X, y, snr, ratios=ratios, seed=seed)

    norm = IQNormalizer(normalization).fit(train.X)  # sızıntı yok: sadece train
    for split in (train, val, test):
        split.X = norm.transform(split.X)

    return DatasetBundle(train, val, test, classes, sorted(np.unique(snr).tolist()), norm, source)


# --------------------------------------------------------------------------- #
# PyTorch
# --------------------------------------------------------------------------- #
def random_phase_rotation(x: torch.Tensor) -> torch.Tensor:
    """I/Q çerçevesini rastgele bir açıyla döndürür (kanalın bilinmeyen fazını taklit eder).
    Modülasyon sınıfı faz dönmesine karşı değişmez olduğu için etiket korunur."""
    theta = torch.rand(()) * 2.0 * math.pi
    c, s = torch.cos(theta), torch.sin(theta)
    i, q = x[0], x[1]
    return torch.stack([c * i - s * q, s * i + c * q])


class IQDataset(Dataset):
    """(x[2, L], y, snr) döndüren PyTorch veri kümesi."""

    def __init__(self, split: DataSplit, augment: bool = False):
        self.X = torch.from_numpy(np.ascontiguousarray(split.X, dtype=np.float32))
        self.y = torch.from_numpy(split.y.astype(np.int64))
        self.snr = torch.from_numpy(split.snr.astype(np.int64))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        x = self.X[i]
        if self.augment:
            x = random_phase_rotation(x)
        return x, self.y[i], self.snr[i]


def make_dataloaders(bundle: DatasetBundle, batch_size: int = 256, num_workers: int = 0,
                     augment: bool = True, seed: int = 42) -> Dict[str, DataLoader]:
    g = torch.Generator().manual_seed(seed)
    pin = torch.cuda.is_available()
    return {
        "train": DataLoader(IQDataset(bundle.train, augment=augment), batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=pin, generator=g, drop_last=False),
        "val": DataLoader(IQDataset(bundle.val), batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=pin),
        "test": DataLoader(IQDataset(bundle.test), batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=pin),
    }


# --------------------------------------------------------------------------- #
# Özet (EDA / sunum Slayt 2 için)
# --------------------------------------------------------------------------- #
def summarize(bundle: DatasetBundle) -> str:
    lines = [
        f"Kaynak          : {bundle.source}",
        f"Örnek biçimi    : {bundle.train.X.shape[1:]}  (I/Q kanal x zaman adımı)",
        f"Sınıf sayısı    : {len(bundle.classes)} -> {', '.join(bundle.classes)}",
        f"SNR aralığı     : {bundle.snrs[0]} dB ... {bundle.snrs[-1]} dB ({len(bundle.snrs)} seviye)",
        f"Normalizasyon   : {bundle.normalizer.method}",
        "",
        f"{'Küme':<6}{'Örnek':>9}{'Oran':>8}",
    ]
    total = sum(len(s) for s in (bundle.train, bundle.val, bundle.test))
    for name, s in (("train", bundle.train), ("val", bundle.val), ("test", bundle.test)):
        lines.append(f"{name:<6}{len(s):>9}{len(s) / total:>8.1%}")
    lines += ["", f"{'Sınıf':<8}{'train':>8}{'val':>8}{'test':>8}"]
    for ci, c in enumerate(bundle.classes):
        lines.append(f"{c:<8}" + "".join(f"{int((s.y == ci).sum()):>8}" for s in (bundle.train, bundle.val, bundle.test)))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="AMC veri hazırlama ve özet")
    p.add_argument("--source", choices=["synthetic", "radioml"], default="synthetic")
    p.add_argument("--path", type=str, default=None, help="RadioML .pkl veya sentetik .npz yolu")
    p.add_argument("--n-per-pair", type=int, default=200, help="Sentetik: (sınıf, SNR) başına örnek")
    p.add_argument("--normalization", choices=IQNormalizer.METHODS, default="power")
    add_channel_args(p)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    channel = channel_from_args(args)
    bundle = prepare_dataset(args.source, args.path, n_per_pair=args.n_per_pair,
                             normalization=args.normalization, seed=args.seed, channel=channel)
    print()
    print(summarize(bundle))


if __name__ == "__main__":
    main()
