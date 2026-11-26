"""Demo çıkarım yardımcıları (Streamlit gerektirmez):
    python -m pytest -q tests/test_inference.py
"""
import numpy as np
import pytest
import torch

from src.inference import classify, list_checkpoints, load_model, simulate_frame, snr_sweep, spectrum_db
from src.signal_generator import ChannelConfig
from src.train import build_parser, train


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("inf")
    args = build_parser().parse_args([
        "--model", "cnn_bilstm_attn", "--n-per-pair", "10", "--epochs", "1", "--batch-size", "64",
        "--num-workers", "0", "--data-path", str(tmp / "d.npz"), "--out-dir", str(tmp),
    ])
    return train(args)


def test_list_and_load(ckpt):
    assert ckpt in list_checkpoints(ckpt.parent)
    lm = load_model(ckpt, torch.device("cpu"))
    assert len(lm.classes) == 11 and lm.meta["n_params"] > 0


def test_classify_and_attention(ckpt):
    lm = load_model(ckpt, torch.device("cpu"))
    x = simulate_frame("QPSK", 10, ChannelConfig(), seed=0)
    assert x.shape == (1, 2, 128)
    preds = classify(lm, x[0])
    p = preds[0]
    assert np.isclose(p.probs.sum(), 1.0, atol=1e-4)
    assert p.attention is not None and p.attention.shape == (64,)
    assert p.latency_ms >= 0


def test_spectrum_and_sweep(ckpt):
    lm = load_model(ckpt, torch.device("cpu"))
    x = simulate_frame("BPSK", 0, ChannelConfig(jammer="tone"), seed=1)[0]
    f, pw = spectrum_db(x)
    assert f.shape == pw.shape == (128,) and np.isfinite(pw).all()
    res = snr_sweep(lm, "BPSK", [-10, 10], ChannelConfig(), n_per_snr=4)
    assert set(res) == {-10, 10} and all(0.0 <= v <= 1.0 for v in res.values())
