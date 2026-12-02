"""Veri boru hattı birim testleri:  python -m pytest -q"""
import numpy as np
import pytest

from src.preprocessing import IQDataset, IQNormalizer, stratified_split
from src.signal_generator import (
    MODULATIONS, SNRS, ChannelConfig, apply_channel, generate_dataset, generate_signals,
)


@pytest.mark.parametrize("mod", MODULATIONS)
def test_each_modulation_shape_and_finite(mod):
    x = generate_signals(mod, 10, n=8, rng=np.random.default_rng(0))
    assert x.shape == (8, 2, 128) and x.dtype == np.float32
    assert np.isfinite(x).all()


def test_awgn_power_matches_snr():
    rng = np.random.default_rng(1)
    sig = np.ones((2000, 128), dtype=np.complex128)  # birim güç
    cfg = ChannelConfig(fading="none", max_cfo=0.0)
    for snr in (-10, 0, 10):
        out = apply_channel(sig, snr, cfg, rng)
        noise_p = np.mean(np.abs(out) ** 2) - 1.0
        assert noise_p == pytest.approx(10 ** (-snr / 10), rel=0.05, abs=0.01)


def test_rayleigh_unit_average_gain():
    rng = np.random.default_rng(2)
    sig = np.ones((4000, 128), dtype=np.complex128)
    out = apply_channel(sig, np.inf, ChannelConfig(fading="rayleigh"), rng)
    assert np.mean(np.abs(out) ** 2) == pytest.approx(1.0, rel=0.05)


def test_dataset_reproducible_and_balanced():
    a = generate_dataset(n_per_pair=20, seed=7, verbose=False)
    b = generate_dataset(n_per_pair=20, seed=7, verbose=False)
    np.testing.assert_array_equal(a[0], b[0])
    X, y, snr = a
    assert len(y) == len(MODULATIONS) * len(SNRS) * 20
    assert set(np.bincount(y)) == {len(SNRS) * 20}


def test_stratified_split_ratios_and_no_overlap():
    X, y, snr = generate_dataset(n_per_pair=20, seed=3, verbose=False)
    X[:, 0, 0] = np.arange(len(y), dtype=np.float32)  # benzersiz örnek imzası
    tr, va, te = stratified_split(X, y, snr, seed=0)
    assert len(tr) + len(va) + len(te) == len(y)
    assert len(tr) / len(y) == pytest.approx(0.70, abs=0.01)
    keys = [set(s.X[:, 0, 0].tolist()) for s in (tr, va, te)]
    assert not (keys[0] & keys[1]) and not (keys[0] & keys[2]) and not (keys[1] & keys[2])
    for s in (tr, va, te):  # her küme tüm (sınıf, SNR) çiftlerini içerir
        assert len(set(zip(s.y.tolist(), s.snr.tolist()))) == len(MODULATIONS) * len(SNRS)


def test_power_normalizer_and_torch_dataset():
    X, y, snr = generate_dataset(n_per_pair=10, mods=("QPSK",), seed=4, verbose=False)
    Xn = IQNormalizer("power").fit_transform(X)
    np.testing.assert_allclose(np.mean(np.sum(Xn ** 2, axis=1), axis=1), 1.0, rtol=1e-4)
    from src.preprocessing import DataSplit
    ds = IQDataset(DataSplit(Xn, y, snr), augment=True)
    x0, y0, s0 = ds[0]
    assert tuple(x0.shape) == (2, 128)
    assert float((x0 ** 2).sum(0).mean()) == pytest.approx(1.0, rel=1e-4)  # döndürme gücü korur


def _jammer_power(cfg, n=4000, seed=5):
    """Sıfır sinyal + gürültüsüz kanal -> çıkış yalnız karıştırıcıdır; örnek başına güç."""
    out = apply_channel(np.zeros((n, 128), dtype=np.complex128), np.inf, cfg, np.random.default_rng(seed))
    return np.mean(np.abs(out) ** 2, axis=1)


@pytest.mark.parametrize("jammer", ["tone", "noise", "mixed"])
def test_fixed_jsr_power(jammer):
    p = _jammer_power(ChannelConfig(fading="none", jammer=jammer, jsr_db=0.0), n=500)
    np.testing.assert_allclose(p, 1.0, rtol=1e-6)  # JSR 0 dB -> birim güç (her örnek)


def test_random_jsr_range_and_jammer_prob():
    p = _jammer_power(ChannelConfig(fading="none", jammer="mixed", jsr_db=-10.0, jsr_db_max=5.0))
    jsr = 10 * np.log10(p)
    assert jsr.min() >= -10.0 - 1e-6 and jsr.max() <= 5.0 + 1e-6
    assert jsr.std() > 3.0  # gerçekten rastgele (U[-10, 5] için std ~ 4.3)

    p = _jammer_power(ChannelConfig(fading="none", jammer="mixed", jsr_db=0.0, jammer_prob=0.5))
    off = p < 1e-12
    assert off.mean() == pytest.approx(0.5, abs=0.04)
    np.testing.assert_allclose(p[~off], 1.0, rtol=1e-6)


def test_mixed_jammer_has_both_types():
    """Ton karıştırıcının genliği sabittir (|j| = 1); gürültü karıştırıcınınki değişir."""
    cfg = ChannelConfig(fading="none", jammer="mixed", jsr_db=0.0)
    out = apply_channel(np.zeros((400, 128), dtype=np.complex128), np.inf, cfg, np.random.default_rng(6))
    is_tone = np.abs(out).std(axis=1) < 1e-6
    assert 0.35 < is_tone.mean() < 0.65


def test_bad_jammer_config_raises():
    sig = np.zeros((4, 128), dtype=np.complex128)
    with pytest.raises(ValueError):
        apply_channel(sig, 0, ChannelConfig(jammer="sweep"), np.random.default_rng(0))
    with pytest.raises(ValueError):
        apply_channel(sig, 0, ChannelConfig(jammer="tone", jsr_db=5.0, jsr_db_max=0.0), np.random.default_rng(0))
