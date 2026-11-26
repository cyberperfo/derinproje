"""Eğitim -> değerlendirme uçtan uca duman testi (küçük veri, 2 epoch):
    python -m pytest -q tests/test_training.py
"""
import numpy as np
import torch

from src import evaluate as ev
from src.classical import FEATURE_NAMES, extract_features
from src.train import build_parser, train


def test_train_and_evaluate_end_to_end(tmp_path):
    args = build_parser().parse_args([
        "--model", "cnn1d", "--n-per-pair", "10", "--epochs", "2", "--batch-size", "64",
        "--num-workers", "0", "--data-path", str(tmp_path / "d.npz"), "--out-dir", str(tmp_path),
    ])
    ckpt_path = train(args)
    assert ckpt_path.exists()

    r = ev.load_dl_result(ckpt_path, torch.device("cpu"))
    m = ev.compute_metrics(r)
    assert 0.0 <= m["accuracy"] <= 1.0 and len(m["per_snr"]) == 20

    ev.apply_style()
    ev.plot_loss_acc([r], tmp_path / "la.png")
    ev.plot_snr_accuracy([r], {r.key: m}, tmp_path / "snr.png")
    ev.plot_confusion(r, -10, -2, "test", tmp_path / "cm.png")
    ev.write_report([r], {r.key: m}, r, (-10, -2), (0, 18), tmp_path / "rep.md")
    for f in ("la.png", "snr.png", "cm.png", "rep.md"):
        assert (tmp_path / f).stat().st_size > 0


def test_classical_features_finite():
    from src.signal_generator import generate_dataset
    X, _, _ = generate_dataset(n_per_pair=3, seed=0, verbose=False)
    F = extract_features(X)
    assert F.shape == (len(X), len(FEATURE_NAMES))
    assert np.isfinite(F).all()
