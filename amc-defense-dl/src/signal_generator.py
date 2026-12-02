"""
Sentetik I/Q sinyal üreteci (RadioML 2016.10a ile uyumlu format).

RadioML 2016.10a ile aynı 11 modülasyon sınıfını, aynı SNR ızgarasını
(-20 dB ... +18 dB, 2 dB adım) ve aynı örnek biçimini (2 x 128, I/Q) üretir.
Böylece gerçek veri seti indirilmeden tüm boru hattı (eğitim, değerlendirme,
demo) uçtan uca test edilebilir.

Sinyal zinciri:
    kaynak (sembol / mesaj) -> modülasyon + darbe şekillendirme (RRC / Gauss)
    -> rastgele zamanlama kayması -> kanal:
        * Rayleigh / Rician düz sönümleme (Clarke sum-of-sinusoids, Doppler'li)
        * taşıyıcı frekans kayması (CFO) + rastgele faz kayması
        * (opsiyonel) karıştırıcı: ton, dar bant gürültü veya karışık (örnek başına
          rastgele tip); sabit ya da örnek başına rastgele JSR; yalnız örneklerin bir
          kısmına uygulanabilir (jammer_prob)
        * AWGN (ortalama sinyal gücüne göre SNR)

Notlar:
    * Analog sınıflarda (AM-DSB, AM-SSB, WBFM) RadioML'deki "sessiz ses" kesitleri
      taklit edilir (silence_prob). Sessiz AM-DSB ve WBFM saf taşıyıcıya dönüşür;
      bu, literatürde raporlanan AM-DSB <-> WBFM karışıklığının fiziksel nedenidir.
    * Tüm üretim tek bir np.random.Generator üzerinden yapılır -> seed ile
      birebir tekrar üretilebilir.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.signal import butter, hilbert, lfilter

# --------------------------------------------------------------------------- #
# Sabitler (RadioML 2016.10a ile birebir)
# --------------------------------------------------------------------------- #
MODULATIONS: Tuple[str, ...] = (
    "8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK", "GFSK",
    "PAM4", "QAM16", "QAM64", "QPSK", "WBFM",
)  # RadioML'deki alfabetik sıralama ile aynı -> sınıf indeksleri uyumlu
ANALOG_MODS = ("AM-DSB", "AM-SSB", "WBFM")
SNRS: Tuple[int, ...] = tuple(range(-20, 20, 2))  # -20, -18, ..., 18
FRAME_LEN = 128
SAMPLES_PER_SYMBOL = 8

_TWO_PI = 2.0 * np.pi
_MARGIN = 64  # filtre geçici rejimini atmak için baştan kırpılan örnek sayısı


# --------------------------------------------------------------------------- #
# Filtreler ve takımyıldızlar
# --------------------------------------------------------------------------- #
def rrc_taps(beta: float = 0.35, sps: int = SAMPLES_PER_SYMBOL, span: int = 8) -> np.ndarray:
    """Kök yükseltilmiş kosinüs (RRC) darbe şekillendirme filtresi (birim enerji)."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    taps = np.empty_like(t, dtype=np.float64)
    eps = 1e-8
    for i, ti in enumerate(t):
        if abs(ti) < eps:
            taps[i] = 1.0 - beta + 4.0 * beta / np.pi
        elif abs(abs(ti) - 1.0 / (4.0 * beta)) < eps:
            taps[i] = (beta / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * np.cos(np.pi * ti * (1.0 + beta))
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            taps[i] = num / den
    return taps / np.sqrt(np.sum(taps ** 2))


def gaussian_taps(bt: float = 0.35, sps: int = SAMPLES_PER_SYMBOL, span: int = 4) -> np.ndarray:
    """GFSK için Gauss frekans şekillendirme filtresi (birim DC kazanç)."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    sigma = np.sqrt(np.log(2.0)) / (_TWO_PI * bt)
    g = np.exp(-(t ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def _unit_power(c: np.ndarray) -> np.ndarray:
    return c / np.sqrt(np.mean(np.abs(c) ** 2))


def _psk(m: int, offset: float = 0.0) -> np.ndarray:
    return np.exp(1j * (_TWO_PI * np.arange(m) / m + offset))


def _qam(m: int) -> np.ndarray:
    s = int(round(np.sqrt(m)))
    levels = np.arange(-(s - 1), s, 2, dtype=np.float64)
    i, q = np.meshgrid(levels, levels)
    return _unit_power((i + 1j * q).ravel())


CONSTELLATIONS: Dict[str, np.ndarray] = {
    "BPSK": _unit_power(np.array([-1.0, 1.0], dtype=np.complex128)),
    "QPSK": _psk(4, np.pi / 4),
    "8PSK": _psk(8),
    "PAM4": _unit_power(np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.complex128)),
    "QAM16": _qam(16),
    "QAM64": _qam(64),
}

_RRC = rrc_taps()
_GAUSS = gaussian_taps()
_MSG_LP = butter(4, 0.06)  # analog mesaj için alçak geçiren filtre (b, a)
_JAM_LP = butter(4, 0.1)   # dar bant gürültü karıştırıcı filtresi (b, a)
JAMMERS: Tuple[str, ...] = ("none", "tone", "noise", "mixed")


def _rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.abs(x) ** 2, axis=1, keepdims=True)) + 1e-12


# --------------------------------------------------------------------------- #
# Modülatörler (hepsi batch halinde çalışır: çıktı (B, total_len) complex)
# --------------------------------------------------------------------------- #
def _mod_linear(name: str, batch: int, total_len: int, sps: int, rng: np.random.Generator) -> np.ndarray:
    const = CONSTELLATIONS[name]
    n_sym = int(np.ceil(total_len / sps)) + 1
    symbols = const[rng.integers(0, len(const), size=(batch, n_sym))]
    upsampled = np.zeros((batch, n_sym * sps), dtype=np.complex128)
    upsampled[:, ::sps] = symbols
    shaped = lfilter(_RRC, 1.0, upsampled, axis=1)[:, :total_len]
    return shaped / _rms(shaped)


def _mod_fsk(batch: int, total_len: int, sps: int, rng: np.random.Generator,
             h: float = 0.5, gaussian: bool = False) -> np.ndarray:
    """Sürekli fazlı ikili FSK (CPFSK) / Gauss filtreli FSK (GFSK)."""
    n_sym = int(np.ceil(total_len / sps)) + 1
    bits = rng.integers(0, 2, size=(batch, n_sym)) * 2.0 - 1.0
    freq = np.repeat(bits, sps, axis=1)
    if gaussian:
        freq = lfilter(_GAUSS, 1.0, freq, axis=1)
    phase = np.pi * h / sps * np.cumsum(freq, axis=1)  # sembol başına pi*h faz
    phase += rng.uniform(0.0, _TWO_PI, size=(batch, 1))
    return np.exp(1j * phase)[:, :total_len]


def _message(batch: int, total_len: int, rng: np.random.Generator,
             silence_prob: float) -> Tuple[np.ndarray, np.ndarray]:
    """Ses benzeri bant sınırlı mesaj: birkaç ton + filtrelenmiş gürültü.

    Döndürür: (mesaj [-1, 1] aralığında, sessiz kesit maskesi)
    """
    t = np.arange(total_len)[None, None, :]
    n_tones = 3
    f = rng.uniform(0.002, 0.03, size=(batch, n_tones, 1))
    a = rng.uniform(0.3, 1.0, size=(batch, n_tones, 1))
    ph = rng.uniform(0.0, _TWO_PI, size=(batch, n_tones, 1))
    tones = np.sum(a * np.cos(_TWO_PI * f * t + ph), axis=1)

    noise = lfilter(_MSG_LP[0], _MSG_LP[1], rng.standard_normal((batch, total_len)), axis=1)
    noise /= noise.std(axis=1, keepdims=True) + 1e-12

    m = tones + 0.3 * noise
    m /= np.max(np.abs(m), axis=1, keepdims=True) + 1e-12
    silent = rng.random(batch) < silence_prob
    return m, silent


def _mod_am_dsb(batch, total_len, sps, rng, silence_prob):
    m, silent = _message(batch, total_len, rng, silence_prob)
    m[silent] *= 0.01
    mu = rng.uniform(0.5, 1.0, size=(batch, 1))  # modülasyon indeksi
    s = (1.0 + mu * m).astype(np.complex128)
    return s / _rms(s)


def _mod_am_ssb(batch, total_len, sps, rng, silence_prob):
    m, silent = _message(batch, total_len, rng, silence_prob)
    s = hilbert(m, axis=1)  # analitik sinyal = m + j*H{m}  -> üst yan bant
    s = s / _rms(s)
    s[silent] *= 0.01  # sessiz SSB ~ sadece gürültü (RadioML'deki davranış)
    return s


def _mod_wbfm(batch, total_len, sps, rng, silence_prob):
    m, silent = _message(batch, total_len, rng, silence_prob)
    m[silent] *= 0.01
    kf = rng.uniform(0.05, 0.12, size=(batch, 1))  # örnek başına max frekans sapması
    phase = _TWO_PI * kf * np.cumsum(m, axis=1) + rng.uniform(0.0, _TWO_PI, size=(batch, 1))
    return np.exp(1j * phase)


def modulate(mod: str, batch: int, total_len: int, sps: int, rng: np.random.Generator,
             silence_prob: float = 0.15) -> np.ndarray:
    """Birim ortalama güçlü temiz (kanalsız) karmaşık taban bant sinyal üretir."""
    if mod in CONSTELLATIONS:
        return _mod_linear(mod, batch, total_len, sps, rng)
    if mod == "CPFSK":
        return _mod_fsk(batch, total_len, sps, rng, gaussian=False)
    if mod == "GFSK":
        return _mod_fsk(batch, total_len, sps, rng, gaussian=True)
    if mod == "AM-DSB":
        return _mod_am_dsb(batch, total_len, sps, rng, silence_prob)
    if mod == "AM-SSB":
        return _mod_am_ssb(batch, total_len, sps, rng, silence_prob)
    if mod == "WBFM":
        return _mod_wbfm(batch, total_len, sps, rng, silence_prob)
    raise ValueError(f"Bilinmeyen modülasyon: {mod!r}. Geçerli: {MODULATIONS}")


# --------------------------------------------------------------------------- #
# Kanal modeli
# --------------------------------------------------------------------------- #
@dataclass
class ChannelConfig:
    """Taktik saha kanal parametreleri (frekanslar örnekleme hızına normalize)."""
    fading: str = "rayleigh"      # "none" | "rayleigh" | "rician"
    max_doppler: float = 2e-3     # maksimum normalize Doppler (fd / fs)
    rician_k_db: float = 4.0      # Rician K faktörü (LOS / NLOS güç oranı)
    n_paths: int = 16             # Clarke modelindeki saçıcı sayısı
    max_cfo: float = 1e-3         # maksimum normalize taşıyıcı frekans kayması
    random_phase: bool = True     # rastgele başlangıç fazı
    jammer: str = "none"          # "none" | "tone" | "noise" (dar bant) | "mixed" (örnek başına ton/gürültü)
    jsr_db: float = -10.0         # karıştırıcı / sinyal güç oranı (dB); jsr_db_max verilirse alt sınır
    silence_prob: float = 0.15    # analog sınıflarda sessiz kesit olasılığı
    jsr_db_max: Optional[float] = None  # verilirse örnek başına JSR ~ U[jsr_db, jsr_db_max]
    jammer_prob: float = 1.0      # karıştırıcının etkin olduğu örnek oranı (karışık eğitim için)


def _fading_gain(batch: int, length: int, cfg: ChannelConfig, rng: np.random.Generator) -> np.ndarray:
    """E[|h|^2] = 1 olan zamanla değişen düz sönümleme katsayısı (B, L)."""
    t = np.arange(length)[None, None, :]
    n = cfg.n_paths
    fd = rng.uniform(0.0, cfg.max_doppler, size=(batch, 1, 1))
    alpha = rng.uniform(0.0, _TWO_PI, size=(batch, n, 1))  # geliş açıları
    phi = rng.uniform(0.0, _TWO_PI, size=(batch, n, 1))
    h = np.exp(1j * (_TWO_PI * fd * np.cos(alpha) * t + phi)).sum(axis=1) / np.sqrt(n)
    if cfg.fading == "rician":
        k = 10.0 ** (cfg.rician_k_db / 10.0)
        los = np.exp(1j * rng.uniform(0.0, _TWO_PI, size=(batch, 1)))
        h = np.sqrt(k / (k + 1.0)) * los + np.sqrt(1.0 / (k + 1.0)) * h
    return h


def _tone_jammer(batch: int, length: int, fj: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(length)[None, :]
    return np.exp(1j * (_TWO_PI * fj * t + rng.uniform(0.0, _TWO_PI, size=(batch, 1))))


def _noise_jammer(batch: int, length: int, fj: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(length)[None, :]
    w = rng.standard_normal((batch, length)) + 1j * rng.standard_normal((batch, length))
    w = lfilter(_JAM_LP[0], _JAM_LP[1], w, axis=1)
    return (w / _rms(w)) * np.exp(1j * _TWO_PI * fj * t)


def _jammer(batch: int, length: int, cfg: ChannelConfig, rng: np.random.Generator) -> np.ndarray:
    """Karıştırıcı sinyali (B, L). Sabit yapılandırmalarda (jsr_db_max=None, jammer_prob=1)
    rastgele sayı tüketim sırası eski sürümle aynıdır -> eski sonuçlar birebir tekrar üretilir."""
    if cfg.jammer not in JAMMERS or cfg.jammer == "none":
        raise ValueError(f"Bilinmeyen karıştırıcı tipi: {cfg.jammer!r}. Geçerli: {JAMMERS[1:]}")
    if cfg.jsr_db_max is None:
        jsr = np.full((batch, 1), cfg.jsr_db)
    else:
        if cfg.jsr_db_max < cfg.jsr_db:
            raise ValueError("jsr_db_max, jsr_db'den küçük olamaz")
        jsr = rng.uniform(cfg.jsr_db, cfg.jsr_db_max, size=(batch, 1))  # örnek başına rastgele JSR
    pj = 10.0 ** (jsr / 10.0)
    fj = rng.uniform(-0.25, 0.25, size=(batch, 1))
    if cfg.jammer == "tone":
        j = _tone_jammer(batch, length, fj, rng)
    elif cfg.jammer == "noise":
        j = _noise_jammer(batch, length, fj, rng)
    else:  # "mixed": her örnek için ton veya dar bant gürültü (eşit olasılık)
        is_tone = rng.random((batch, 1)) < 0.5
        j = np.where(is_tone, _tone_jammer(batch, length, fj, rng), _noise_jammer(batch, length, fj, rng))
    if cfg.jammer_prob < 1.0:  # örneklerin yalnız bir kısmı karıştırılır
        pj = pj * (rng.random((batch, 1)) < cfg.jammer_prob)
    return np.sqrt(pj) * j


def apply_channel(sig: np.ndarray, snr_db: Union[float, np.ndarray], cfg: ChannelConfig,
                  rng: np.random.Generator) -> np.ndarray:
    """Birim güçlü sinyale sönümleme, CFO/faz, karıştırıcı ve AWGN uygular.

    SNR, sönümleme öncesi ortalama sinyal gücüne (=1) göre tanımlıdır
    (E[|h|^2] = 1 olduğu için ortalama alınan SNR ile aynıdır).
    snr_db = np.inf verilirse gürültü eklenmez.
    """
    batch, length = sig.shape
    t = np.arange(length)[None, :]
    out = sig.astype(np.complex128, copy=True)

    if cfg.fading in ("rayleigh", "rician"):
        out *= _fading_gain(batch, length, cfg, rng)
    elif cfg.fading != "none":
        raise ValueError(f"Bilinmeyen sönümleme tipi: {cfg.fading!r}")

    cfo = rng.uniform(-cfg.max_cfo, cfg.max_cfo, size=(batch, 1))
    theta = rng.uniform(0.0, _TWO_PI, size=(batch, 1)) if cfg.random_phase else 0.0
    out *= np.exp(1j * (_TWO_PI * cfo * t + theta))

    if cfg.jammer != "none":
        out += _jammer(batch, length, cfg, rng)

    snr = np.broadcast_to(np.asarray(snr_db, dtype=np.float64).reshape(-1, 1), (batch, 1))
    noise_power = 10.0 ** (-snr / 10.0)
    noise = rng.standard_normal((batch, length)) + 1j * rng.standard_normal((batch, length))
    return out + np.sqrt(noise_power / 2.0) * noise


# --------------------------------------------------------------------------- #
# Genel API
# --------------------------------------------------------------------------- #
def complex_to_iq(x: np.ndarray) -> np.ndarray:
    """(B, L) complex -> (B, 2, L) float32 [I; Q] (RadioML biçimi)."""
    return np.stack([x.real, x.imag], axis=1).astype(np.float32)


def iq_to_complex(x: np.ndarray) -> np.ndarray:
    """(..., 2, L) float -> (..., L) complex."""
    return x[..., 0, :] + 1j * x[..., 1, :]


def generate_signals(mod: str, snr_db: float, n: int, length: int = FRAME_LEN,
                     sps: int = SAMPLES_PER_SYMBOL, channel: Optional[ChannelConfig] = None,
                     rng: Optional[np.random.Generator] = None,
                     return_complex: bool = False) -> np.ndarray:
    """Tek bir (modülasyon, SNR) çifti için n adet çerçeve üretir.

    Döndürür: (n, 2, length) float32 I/Q   (return_complex=True ise (n, length) complex)
    """
    channel = channel or ChannelConfig()
    rng = rng if rng is not None else np.random.default_rng()
    total_len = length + _MARGIN + sps
    clean = modulate(mod, n, total_len, sps, rng, silence_prob=channel.silence_prob)

    # Rastgele zamanlama kayması: sembol içinde rastgele başlangıç noktası
    starts = _MARGIN + rng.integers(0, sps, size=n)
    idx = starts[:, None] + np.arange(length)[None, :]
    frame = np.take_along_axis(clean, idx, axis=1)

    noisy = apply_channel(frame, snr_db, channel, rng)
    return noisy if return_complex else complex_to_iq(noisy)


def generate_dataset(n_per_pair: int = 200, mods: Sequence[str] = MODULATIONS,
                     snrs: Sequence[int] = SNRS, length: int = FRAME_LEN,
                     channel: Optional[ChannelConfig] = None, seed: int = 2016,
                     verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RadioML 2016.10a yapısında sentetik veri seti üretir.

    Döndürür:
        X   : (N, 2, length) float32
        y   : (N,) int64  -> mods içindeki indeks
        snr : (N,) int16
    N = len(mods) * len(snrs) * n_per_pair  (sınıf ve SNR açısından tam dengeli)
    """
    rng = np.random.default_rng(seed)
    channel = channel or ChannelConfig()
    xs, ys, ss = [], [], []
    for mi, mod in enumerate(mods):
        for snr in snrs:
            xs.append(generate_signals(mod, snr, n_per_pair, length=length, channel=channel, rng=rng))
            ys.append(np.full(n_per_pair, mi, dtype=np.int64))
            ss.append(np.full(n_per_pair, snr, dtype=np.int16))
        if verbose:
            print(f"  [üretildi] {mod:<7} x {len(snrs)} SNR x {n_per_pair} örnek")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)
