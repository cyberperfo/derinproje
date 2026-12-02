"""Dayanıklılık testi duman testi (küçük veri):
    python -m pytest -q tests/test_robustness.py
"""
import torch

from src import robustness as rb
from src.train import build_parser, train


def test_robustness_end_to_end(tmp_path):
    args = build_parser().parse_args([
        "--model", "cnn1d", "--n-per-pair", "10", "--epochs", "1", "--batch-size", "64",
        "--num-workers", "0", "--data-path", str(tmp_path / "d.npz"), "--out-dir", str(tmp_path),
    ])
    ckpt = train(args)
    results, models = rb.run([ckpt], n_per_pair=2, seed=1, device=torch.device("cpu"))
    assert len(results) == len(rb.scenarios(rb.clean_base({}))) == 11 and models == [("cnn1d", "1D-CNN")]
    for r in results.values():
        m = r["models"]["cnn1d"]
        assert 0.0 <= m["acc_snr_ge0"] <= 1.0 and len(m["per_snr"]) == 20

    rb.ev.apply_style()
    rb.plot_bar(results, models, tmp_path / "bar.png")
    rb.plot_snr(results, models, tmp_path / "snr.png")
    rb.write_md(results, models, tmp_path / "r.md")
    for f in ("bar.png", "snr.png", "r.md"):
        assert (tmp_path / f).stat().st_size > 0


def test_clean_base_strips_jammer_and_diff_pairs():
    base = rb.clean_base({"fading": "rayleigh", "jammer": "mixed", "jsr_db": -10.0,
                          "jsr_db_max": 5.0, "jammer_prob": 0.5})
    assert base.jammer == "none" and base.jsr_db_max is None and base.jammer_prob == 1.0
    models = [("cnn_bilstm_attn", "A"), ("cnn_bilstm_attn_aj", "A (AJ)"), ("cnn1d", "B"), ("cnn1d_aj", "B (AJ)")]
    assert [(a, b) for a, b, _ in rb.diff_pairs(models)] == [
        ("cnn_bilstm_attn_aj", "cnn_bilstm_attn"), ("cnn1d_aj", "cnn1d")]
    assert [(a, b) for a, b, _ in rb.diff_pairs(models[::2])] == [("cnn_bilstm_attn", "cnn1d")]
