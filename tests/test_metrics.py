"""Unit tests for pure-NumPy metrics and C++ `bin/logit_scorer` math parity."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from aigc_detect import metrics as M

BIN_PATH = Path(__file__).resolve().parents[1] / "bin" / "logit_scorer"


def _run_cpp_synthetic(payload: dict) -> dict:
    assert BIN_PATH.is_file(), f"Missing C++ binary at {BIN_PATH}"
    proc = subprocess.run(
        [str(BIN_PATH), "--test-synthetic"],
        input=json.dumps(payload) + "\n",
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected 1 JSON line, got: {proc.stdout!r}\nstderr: {proc.stderr!r}"
    return json.loads(lines[0])


def test_numpy_pass1_exact_values() -> None:
    # 4 steps, vocab 3
    logits = np.array(
        [
            [2.0, 1.0, 0.0],
            [0.0, 3.0, 1.0],
            [1.0, 1.0, 1.0],
            [4.0, 0.0, -2.0],
        ],
        dtype=np.float64,
    )
    targets = np.array([0, 1, 2, 0], dtype=np.int64)
    res = M.compute_pass1_metrics(logits, targets, lastde_samples=50, seed=7)

    lp = M.log_softmax(logits, axis=-1)
    expected_ll = float(np.mean(lp[np.arange(4), targets]))
    # Ranks: 0->1, 1->1, 2->1 (tied with 1.0 -> strictly greater count is 0), 0->1
    assert math.isclose(res["ll"], expected_ll, rel_tol=1e-12)
    assert math.isclose(res["log_rank"], 0.0, abs_tol=1e-12)
    # mean(log r) == 0 -> guarded denominator 1e-6
    assert math.isclose(res["lrr"], (-expected_ll) / 1e-6, rel_tol=1e-9)
    assert res["fast_detectgpt"] is not None and math.isfinite(res["fast_detectgpt"])
    assert res["lastde"] is not None and math.isfinite(res["lastde"])
    assert res["lastde_pp"] is not None and math.isfinite(res["lastde_pp"])


def test_numpy_sign_conventions_ai_vs_human() -> None:
    rng = np.random.default_rng(123)
    t_len, vocab = 64, 32
    logits = rng.normal(0.0, 2.5, size=(t_len, vocab))
    probs = np.exp(M.log_softmax(logits, axis=-1))

    # AI-like: picks argmax (high probability, low rank)
    ai_targets = np.argmax(logits, axis=-1)
    # Human-like: picks low-probability / noisy tokens
    human_targets = np.argmin(logits, axis=-1)

    ai_res = M.compute_pass1_metrics(logits, ai_targets, lastde_samples=60, seed=42)
    hu_res = M.compute_pass1_metrics(logits, human_targets, lastde_samples=60, seed=42)

    for key in ("ll", "log_rank", "fast_detectgpt", "lastde", "lastde_pp"):
        assert ai_res[key] is not None and hu_res[key] is not None
        assert ai_res[key] > hu_res[key], f"Expected {key}: AI ({ai_res[key]}) > human ({hu_res[key]})"

    # CPD: full context is sharper on AI targets than perturbed context
    logits_q = logits * 0.4 + rng.normal(0.0, 0.3, size=(t_len, vocab))
    lp_full = M.log_softmax(logits, axis=-1)
    cpd_ai = M.compute_cpd_metric(lp_full, logits_q, ai_targets)
    cpd_hu = M.compute_cpd_metric(lp_full, logits_q, human_targets)
    assert cpd_ai is not None and cpd_hu is not None
    assert cpd_ai > cpd_hu

    # Dual-model IRM (higher = more AI) and Binoculars (lower = more AI)
    base_logits = logits * 0.6
    inst_logits = logits
    irm_ai = M.compute_irm(inst_logits, base_logits, ai_targets)
    irm_hu = M.compute_irm(inst_logits, base_logits, human_targets)
    assert irm_ai is not None and irm_hu is not None and irm_ai > irm_hu

    bino_ai = M.compute_binoculars(base_logits, inst_logits, ai_targets)
    bino_hu = M.compute_binoculars(base_logits, inst_logits, human_targets)
    assert bino_ai is not None and bino_hu is not None and bino_ai < bino_hu
    assert np.allclose(np.sum(probs, axis=-1), 1.0)


def test_numpy_edge_cases() -> None:
    # Masked -inf logits (p_t(v) == 0)
    logits_p = np.array(
        [
            [3.0, 1.0, -np.inf, -np.inf],
            [0.0, 2.0, -np.inf, 1.0],
            [1.5, -0.5, 0.5, -np.inf],
            [4.0, -np.inf, -np.inf, -np.inf],
        ],
        dtype=np.float64,
    )
    targets = np.array([0, 1, 0, 0], dtype=np.int64)
    res = M.compute_pass1_metrics(logits_p, targets, lastde_samples=20, seed=1)
    for k, v in res.items():
        assert v is not None and math.isfinite(v), f"{k} not finite: {v}"

    # CPD with p_t(v) == 0 and q having extreme negative logits
    logits_q = np.array(
        [
            [1.0, 2.0, -50.0, -np.inf],
            [1.0, 1.0, -np.inf, 2.0],
            [0.0, 1.0, 2.0, -50.0],
            [1.0, -50.0, -50.0, -50.0],
        ],
        dtype=np.float64,
    )
    lp_p = M.log_softmax(logits_p, axis=-1)
    cpd_val = M.compute_cpd_metric(lp_p, logits_q, targets)
    assert cpd_val is not None and math.isfinite(cpd_val)

    # Short sequence (< 4 tokens): lastde and lastde_pp are None
    short = M.compute_pass1_metrics(logits_p[:3], targets[:3], lastde_samples=10, seed=1)
    assert short["lastde"] is None
    assert short["lastde_pp"] is None

    # Zero-norm TPS vector (all log-probs == 0)
    assert math.isfinite(M.compute_lastde(np.zeros(12, dtype=np.float64)))


def test_cpp_vs_numpy_parity_random() -> None:
    if not BIN_PATH.is_file():
        pytest.skip(f"bin/logit_scorer not built yet at {BIN_PATH}")

    rng = np.random.default_rng(2026)
    t_len, vocab, k_samples = 40, 64, 25
    logits_p = rng.normal(0.0, 2.0, size=(t_len, vocab)).astype(np.float32)
    targets = rng.integers(0, vocab, size=(t_len,), dtype=np.int64)
    sampled_l = rng.normal(-2.5, 1.2, size=(k_samples, t_len)).astype(np.float32)

    cpd_count = 16
    logits_q = rng.normal(0.0, 1.8, size=(cpd_count, vocab)).astype(np.float32)
    cpd_indices = np.arange(t_len - cpd_count, t_len, dtype=np.int64)

    py_p1 = M.compute_pass1_metrics(
        logits_p, targets, lastde_samples=k_samples, sampled_l=sampled_l
    )
    lp_p = M.log_softmax(logits_p[cpd_indices], axis=-1).astype(np.float32)
    py_cpd = M.compute_cpd_metric(lp_p, logits_q, targets[cpd_indices])

    cpp_out = _run_cpp_synthetic(
        {
            "logits_p": logits_p.tolist(),
            "targets": targets.tolist(),
            "sampled_l": sampled_l.tolist(),
            "logits_q": logits_q.tolist(),
            "cpd_indices": cpd_indices.tolist(),
            "cpd_window": 16,
            "n_tokens_window_test": 100,
        }
    )
    assert cpp_out["error"] is None
    cm = cpp_out["metrics"]

    for key in ("ll", "log_rank", "lrr", "fast_detectgpt", "lastde", "lastde_pp"):
        assert math.isclose(cm[key], py_p1[key], rel_tol=1e-5, abs_tol=1e-5), (
            f"Mismatch on {key}: cpp={cm[key]} vs py={py_p1[key]}"
        )
    assert math.isclose(cm["cpd"], py_cpd, rel_tol=1e-5, abs_tol=1e-5), (
        f"Mismatch on cpd: cpp={cm['cpd']} vs py={py_cpd}"
    )

    # Verify strided CPD window coverage: every t in [k, N-1] covered exactly once
    # with context length in [k, 2k - 1]
    assert cpp_out["window_coverage_ok"] is True


def test_cpp_vs_numpy_edge_cases() -> None:
    if not BIN_PATH.is_file():
        pytest.skip(f"bin/logit_scorer not built yet at {BIN_PATH}")

    # Extreme / masked logits with JSON null for -inf via large negative value (-1e30)
    # and all-rank-1 case (mean log r == 0)
    logits_p = [
        [5.0, 2.0, -1000.0, -1000.0],
        [1.0, 6.0, -1000.0, -2.0],
        [4.0, -1000.0, 0.0, -1000.0],
        [7.0, 1.0, 0.0, -1000.0],
        [3.0, 3.0, -1.0, -1000.0],
        [2.0, 8.0, -1000.0, 0.0],
    ]
    targets = [0, 1, 0, 0, 0, 1]
    logits_q = [
        [1.0, 2.0, -1000.0, -1000.0],
        [2.0, 1.0, -1000.0, 0.0],
        [0.0, 1.0, -1000.0, -1000.0],
    ]
    cpd_indices = [3, 4, 5]

    arr_p = np.asarray(logits_p, dtype=np.float32)
    arr_q = np.asarray(logits_q, dtype=np.float32)
    arr_t = np.asarray(targets, dtype=np.int64)
    arr_idx = np.asarray(cpd_indices, dtype=np.int64)

    py_p1 = M.compute_pass1_metrics(arr_p, arr_t, lastde_samples=0)
    lp_p = M.log_softmax(arr_p[arr_idx], axis=-1).astype(np.float32)
    py_cpd = M.compute_cpd_metric(lp_p, arr_q, arr_t[arr_idx])

    cpp_out = _run_cpp_synthetic(
        {
            "logits_p": logits_p,
            "targets": targets,
            "logits_q": logits_q,
            "cpd_indices": cpd_indices,
            "lastde_samples": 16,
            "seed": 42,
        }
    )
    assert cpp_out["error"] is None
    cm = cpp_out["metrics"]

    assert math.isclose(cm["ll"], py_p1["ll"], rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(cm["log_rank"], 0.0, abs_tol=1e-12)
    assert math.isclose(cm["lrr"], py_p1["lrr"], rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(cm["fast_detectgpt"], py_p1["fast_detectgpt"], rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(cm["lastde"], py_p1["lastde"], rel_tol=1e-5, abs_tol=1e-5)
    assert cm["lastde_pp"] is not None and math.isfinite(cm["lastde_pp"])
    assert math.isclose(cm["cpd"], py_cpd, rel_tol=1e-5, abs_tol=1e-5)


def test_cpp_true_neg_inf_masking() -> None:
    if not BIN_PATH.is_file():
        pytest.skip(f"bin/logit_scorer not built yet at {BIN_PATH}")

    # Dedicated test exercising true -inf in logits_p / logits_q (encoded as string "-inf"
    # in synthetic JSON loader so standard JSON remains valid).
    cpp_out = _run_cpp_synthetic(
        {
            "mode": "neginf_smoke",
        }
    )
    assert cpp_out["error"] is None
    cm = cpp_out["metrics"]
    for key in ("ll", "log_rank", "lrr", "fast_detectgpt", "lastde", "cpd"):
        assert cm[key] is not None and math.isfinite(cm[key]), f"{key}: {cm[key]}"


def test_fast_detectgpt_cross_sign_and_edge_cases() -> None:
    rng = np.random.default_rng(77)
    t_len, vocab = 48, 32
    base_logits = rng.normal(0.0, 1.5, size=(t_len, vocab))
    inst_logits = base_logits * 1.4 + rng.normal(0.0, 0.4, size=(t_len, vocab))

    ai_targets = np.argmax(inst_logits, axis=-1)
    hu_targets = np.argmin(inst_logits, axis=-1)

    ai_val = M.compute_fast_detectgpt_cross(base_logits, inst_logits, ai_targets)
    hu_val = M.compute_fast_detectgpt_cross(base_logits, inst_logits, hu_targets)
    assert ai_val is not None and hu_val is not None
    assert ai_val > hu_val

    # Masked -inf entries in base/instruct logits must stay finite
    masked_base = base_logits.copy()
    masked_inst = inst_logits.copy()
    masked_base[:, -4:] = -np.inf
    masked_inst[:, -2:] = -np.inf
    safe_targets = np.argmax(masked_base, axis=-1)
    masked_val = M.compute_fast_detectgpt_cross(masked_base, masked_inst, safe_targets)
    assert masked_val is not None and math.isfinite(masked_val)

    # Empty targets return None
    assert M.compute_fast_detectgpt_cross(base_logits[:0], inst_logits[:0], np.array([], dtype=np.int64)) is None


def test_torch_helpers_vs_numpy_parity() -> None:
    torch = pytest.importorskip("torch")
    from aigc_detect.backends import hf_transformers as H

    rng = np.random.default_rng(2027)
    t_len, vocab, k_samples = 36, 48, 20
    logits_inst = rng.normal(0.0, 2.0, size=(t_len, vocab)).astype(np.float32)
    logits_base = rng.normal(0.0, 1.7, size=(t_len, vocab)).astype(np.float32)
    logits_q = rng.normal(0.0, 1.5, size=(t_len, vocab)).astype(np.float32)
    # Inject -inf masks (keep support nested so expectations under p_ref remain finite)
    logits_base[:, -3:] = -np.inf
    logits_inst[:, -2:] = -np.inf
    logits_q[:, -1:] = -np.inf
    targets = rng.integers(0, vocab - 5, size=(t_len,), dtype=np.int64)
    sampled_l = rng.normal(-2.5, 1.1, size=(k_samples, t_len)).astype(np.float32)

    py_p1 = M.compute_pass1_metrics(
        logits_inst, targets, lastde_samples=k_samples, sampled_l=sampled_l
    )
    th_p1, lp_inst = H._torch_pass1_metrics(
        torch.from_numpy(logits_inst),
        torch.from_numpy(targets),
        lastde_samples=k_samples,
        sampled_l=sampled_l,
    )
    for key in ("ll", "log_rank", "lrr", "fast_detectgpt", "lastde", "lastde_pp"):
        assert math.isclose(th_p1[key], py_p1[key], rel_tol=1e-4, abs_tol=1e-4), (
            f"Mismatch {key}: torch={th_p1[key]} vs np={py_p1[key]}"
        )

    lp_full_np = M.log_softmax(logits_inst, axis=-1).astype(np.float32)
    py_cpd = M.compute_cpd_metric(lp_full_np, logits_q, targets)
    th_cpd = H._torch_cpd_metric(
        lp_inst, torch.from_numpy(logits_q), torch.from_numpy(targets)
    )
    assert math.isclose(th_cpd, py_cpd, rel_tol=1e-4, abs_tol=1e-4)

    py_irm = M.compute_irm(logits_inst, logits_base, targets)
    py_bino = M.compute_binoculars(logits_base, logits_inst, targets)
    py_fdgx = M.compute_fast_detectgpt_cross(logits_base, logits_inst, targets)
    th_dual = H._torch_dual_metrics(
        torch.from_numpy(logits_base),
        torch.from_numpy(logits_inst),
        torch.from_numpy(targets),
    )
    assert math.isclose(th_dual["irm"], py_irm, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(th_dual["binoculars"], py_bino, rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(th_dual["fast_detectgpt_x"], py_fdgx, rel_tol=1e-4, abs_tol=1e-4)


def test_cli_preset_resolution() -> None:
    import argparse
    from aigc_detect import cli

    p = argparse.ArgumentParser()
    cli._add_scorer_args(p)
    args = cli._resolve_preset_args(p.parse_args(["--preset", "qwen3.5-4b"]))
    assert args.backend == "hf"
    assert args.model == "Qwen/Qwen3.5-4B"
    assert args.base_model == "Qwen/Qwen3.5-4B-Base"
    assert args.dtype == "bfloat16"
    assert args.local_files_only is True

    # Explicit overrides take precedence
    args2 = cli._resolve_preset_args(
        p.parse_args(["--preset", "qwen3.5-4b", "--dtype", "float32", "--cpd-mode", "none"])
    )
    assert args2.dtype == "float32"
    assert args2.cpd_mode == "none"

    with pytest.raises(ValueError):
        cli._resolve_preset_args(p.parse_args([]))
