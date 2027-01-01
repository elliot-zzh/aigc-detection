"""Offline unit and CLI tests for scripts/fit_calibration.py."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "fit_calibration.py"


def _load_fit_module():
    spec = importlib.util.spec_from_file_location("fit_calibration", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fit_calibration"] = mod
    spec.loader.exec_module(mod)
    return mod


fit_cal = _load_fit_module()


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


class TestCoreMath:
    def test_compute_human_percentile_anchors_and_tails(self) -> None:
        knots = tuple(float(i) for i in range(len(fit_cal.HUMAN_KNOT_PROBS)))
        tail_scale = 2.0

        # Exact knot values map back to HUMAN_KNOT_PROBS
        for k, p in zip(knots, fit_cal.HUMAN_KNOT_PROBS):
            assert fit_cal.compute_human_percentile(k, knots, tail_scale) == pytest.approx(p)

        # Midpoint interpolation
        mid = fit_cal.compute_human_percentile(4.5, knots, tail_scale)
        expected_mid = 0.5 * (fit_cal.HUMAN_KNOT_PROBS[4] + fit_cal.HUMAN_KNOT_PROBS[5])
        assert mid == pytest.approx(expected_mid)

        # Smooth exponential tails
        low = fit_cal.compute_human_percentile(knots[0] - 2.0, knots, tail_scale)
        assert low == pytest.approx(0.01 * math.exp(-1.0))
        high = fit_cal.compute_human_percentile(knots[-1] + 2.0, knots, tail_scale)
        assert high == pytest.approx(1.0 - 0.001 * math.exp(-1.0))

        # Monotonicity across duplicate knots
        dup_knots = (0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
        vals = [
            fit_cal.compute_human_percentile(x, dup_knots, 1.0)
            for x in np.linspace(-2.0, 11.0, 50)
        ]
        assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))

    def test_fpr_score_from_percentile_anchors_and_clamp(self) -> None:
        assert fit_cal.fpr_score_from_percentile(-0.5) == pytest.approx(0.0)
        assert fit_cal.fpr_score_from_percentile(0.0) == pytest.approx(0.0)
        assert fit_cal.fpr_score_from_percentile(0.50) == pytest.approx(0.20)
        assert fit_cal.fpr_score_from_percentile(0.80) == pytest.approx(0.40)
        assert fit_cal.fpr_score_from_percentile(0.95) == pytest.approx(0.65)
        assert fit_cal.fpr_score_from_percentile(0.99) == pytest.approx(0.85)
        assert fit_cal.fpr_score_from_percentile(1.0) == pytest.approx(1.0)
        assert fit_cal.fpr_score_from_percentile(1.5) == pytest.approx(1.0)

    def test_fit_human_knots_small_sample_stabilized(self) -> None:
        rng = np.random.default_rng(7)
        samples = rng.normal(0.0, 1.0, size=20)
        raw_q = np.quantile(samples, fit_cal.HUMAN_KNOT_PROBS, method="linear")

        knots, tail_scale, stabilized = fit_cal.fit_human_knots(
            samples, small_sample_stabilize=True
        )
        assert stabilized is True
        assert len(knots) == len(fit_cal.HUMAN_KNOT_PROBS)
        assert tail_scale > 0.0 and math.isfinite(tail_scale)
        assert all(knots[i] <= knots[i + 1] for i in range(len(knots) - 1))

        # Upper tail knots (p >= 0.90) are >= empirical quantiles; lower (p <= 0.05) <= empirical.
        for i, p in enumerate(fit_cal.HUMAN_KNOT_PROBS):
            if p >= 0.90:
                assert knots[i] >= raw_q[i] - 1e-12
            elif p <= 0.05:
                assert knots[i] <= raw_q[i] + 1e-12

    def test_fit_human_knots_large_sample_empirical(self) -> None:
        rng = np.random.default_rng(11)
        samples = rng.normal(1.0, 0.5, size=fit_cal.SMALL_SAMPLE_THRESHOLD)
        raw_q = np.quantile(samples, fit_cal.HUMAN_KNOT_PROBS, method="linear")

        knots, tail_scale, stabilized = fit_cal.fit_human_knots(
            samples, small_sample_stabilize=True
        )
        assert stabilized is False
        assert tail_scale > 0.0 and math.isfinite(tail_scale)
        assert np.allclose(knots, np.maximum.accumulate(raw_q))

        with pytest.raises(ValueError, match=">= 2"):
            fit_cal.fit_human_knots([1.0])

    def test_fit_span_calibration(self) -> None:
        rng = np.random.default_rng(3)
        with pytest.raises(ValueError, match=">= 50"):
            fit_cal.fit_span_calibration(rng.normal(0.0, 1.0, size=49))

        vals = rng.normal(0.0, 1.0, size=120)
        knots, ts, n_span = fit_cal.fit_span_calibration(vals)
        assert n_span == 120
        assert len(knots) == len(fit_cal.HUMAN_KNOT_PROBS)
        assert ts > 0.0 and math.isfinite(ts)
        assert all(knots[i] <= knots[i + 1] for i in range(len(knots) - 1))

    def test_fit_profile_and_matched_full_override(self) -> None:
        rng = np.random.default_rng(19)
        hu = rng.normal(0.0, 1.0, size=60)
        ai = rng.normal(3.0, 1.0, size=60)
        sk, sts, n_sp = fit_cal.fit_span_calibration(rng.normal(0.0, 1.0, size=80))

        prof = fit_cal.fit_profile(hu, ai, span_knots=sk, span_tail_scale=sts, n_span=n_sp)
        assert prof["n_human"] == 60
        assert prof["n_ai"] == 60
        assert prof["stabilized"] is False
        assert prof["used_full_stats"] is False
        assert prof["weak"] is False
        assert prof["direction"] == "higher_is_ai"
        assert prof["auroc"] > 0.90
        assert prof["oof_auroc"] > 0.90
        assert prof["tpr_at_5pct_fpr"] > 0.50
        assert prof["span_knots"] == sk
        assert prof["span_tail_scale"] == sts
        assert prof["n_span"] == 80
        # Output must be directly JSON-serializable (no private numpy arrays).
        json.dumps(prof)

        # Excerpt-length mismatch rescued by matched full-doc stats
        weak_ai = rng.normal(-0.5, 1.0, size=40)
        strong_full_ai = rng.normal(4.0, 0.5, size=20)
        prof_ovr = fit_cal.fit_profile(
            hu,
            weak_ai,
            matched_full_hu=hu[:20],
            matched_full_ai=strong_full_ai,
        )
        assert prof_ovr["used_full_stats"] is True
        assert prof_ovr["weak"] is False
        assert prof_ovr["auroc"] > 0.95

        with pytest.raises(ValueError, match=">= 10"):
            fit_cal.fit_profile([0.1, 0.2], [1.0, 2.0])

    def test_evaluate_profile_loo(self) -> None:
        rng = np.random.default_rng(23)
        hu = rng.normal(0.0, 1.0, size=40)
        ai = rng.normal(2.5, 1.0, size=30)

        res = fit_cal.evaluate_profile_loo(hu, ai, small_sample_stabilize=True)
        assert res["n_human"] == 40
        assert res["n_ai"] == 30
        assert res["stabilized"] is True
        assert 0.0 <= res["auroc"] <= 1.0
        assert res["auroc"] > 0.90
        assert 0.0 <= res["loo_fpr_at_5pct"] <= 1.0
        assert 0.0 <= res["loo_fpr_at_1pct"] <= 1.0
        assert res["loo_fpr_at_5pct_count"] >= res["loo_fpr_at_1pct_count"]
        assert res["loo_fpr_at_5pct"] == pytest.approx(
            res["loo_fpr_at_5pct_count"] / 40, abs=1e-4
        )


class TestCLI:
    def test_verify_installed_calibration_table_no_inputs(self) -> None:
        proc = _run_cli("--verify")
        assert proc.returncode == 0, proc.stderr
        assert "30 profiles" in proc.stdout
        assert "OK" in proc.stdout
        assert "muse-glimmer/general/lrr" in proc.stdout
        assert "qwen3.5-4b-contrast/paper/delta_neg_fdg_norm" in proc.stdout

    def test_print_table_and_output_json_require_input(self, tmp_path: Path) -> None:
        proc_print = _run_cli("--print-table")
        assert proc_print.returncode == 2
        assert "--input" in proc_print.stderr

        out_json = tmp_path / "out.json"
        proc_out = _run_cli("--output-json", str(out_json))
        assert proc_out.returncode == 2
        assert "--input" in proc_out.stderr
        assert not out_json.exists()

    def test_fit_from_synthetic_jsonl_and_spans(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(101)
        paper_rows: list[dict] = []
        essay_rows: list[dict] = []

        for _ in range(55):
            paper_rows.append(
                {
                    "label": 0,
                    "genre": "paper",
                    "metrics": {
                        "delta_neg_fdg_norm": float(rng.normal(0.0, 0.5)),
                        "delta_lrr": float(rng.normal(-0.2, 0.4)),
                    },
                }
            )
            paper_rows.append(
                {
                    "label": 1,
                    "genre": "paper",
                    "metrics": {
                        "delta_neg_fdg_norm": float(rng.normal(1.8, 0.5)),
                        "delta_lrr": float(rng.normal(1.2, 0.4)),
                    },
                }
            )

        # Mix top-level metric fields to confirm fallback extraction works.
        for _ in range(25):
            essay_rows.append(
                {
                    "label": 0,
                    "genre": "essay",
                    "delta_neg_fdg_norm": float(rng.normal(0.1, 0.5)),
                    "delta_lrr": float(rng.normal(-0.1, 0.4)),
                }
            )
            essay_rows.append(
                {
                    "label": 1,
                    "genre": "essay",
                    "delta_neg_fdg_norm": float(rng.normal(2.0, 0.5)),
                    "delta_lrr": float(rng.normal(1.4, 0.4)),
                }
            )

        # Mix both {"metric": value, "weight": w} and {"metrics": {...}, "weight": w}
        span_rows: list[dict] = []
        for i in range(60):
            if i % 2 == 0:
                span_rows.append(
                    {
                        "delta_neg_fdg_norm": float(rng.normal(0.0, 0.8)),
                        "weight": 1.5,
                    }
                )
            else:
                span_rows.append(
                    {
                        "metrics": {"delta_neg_fdg_norm": float(rng.normal(0.0, 0.8))},
                        "weight": 2.0,
                    }
                )

        p1 = _write_jsonl(tmp_path / "paper.jsonl", paper_rows)
        p2 = _write_jsonl(tmp_path / "essay.jsonl", essay_rows)
        sp = _write_jsonl(tmp_path / "spans.jsonl", span_rows)
        out_json = tmp_path / "fitted.json"

        proc = _run_cli(
            "--input",
            str(p1),
            "--input",
            str(p2),
            "--spans",
            str(sp),
            "--model-id",
            "qwen3.5-4b-contrast",
            "--baselines",
            "general,paper",
            "--metrics",
            "delta_neg_fdg_norm,delta_lrr",
            "--verify",
            "--print-table",
            "--output-json",
            str(out_json),
        )
        assert proc.returncode == 0, proc.stderr

        # Print-table output
        assert "CALIBRATION_TABLE:" in proc.stdout
        assert '"qwen3.5-4b-contrast": {' in proc.stdout
        assert '"delta_neg_fdg_norm": MetricCalibration(' in proc.stdout
        assert '"delta_lrr": MetricCalibration(' in proc.stdout

        # Verify output with delta against existing CALIBRATION_TABLE
        assert "=== Fitted Calibration Verification (qwen3.5-4b-contrast) ===" in proc.stdout
        assert "LOO5%" in proc.stdout
        assert "dAUC" in proc.stdout

        # JSON output
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["model_id"] == "qwen3.5-4b-contrast"
        assert data["baselines"] == ["general", "paper"]
        assert data["metrics"] == ["delta_neg_fdg_norm", "delta_lrr"]

        paper_prof = data["profiles"]["qwen3.5-4b-contrast"]["paper"]["delta_neg_fdg_norm"]
        assert paper_prof["n_human"] == 55
        assert paper_prof["n_ai"] == 55
        assert paper_prof["stabilized"] is False
        assert paper_prof["n_span"] == 60
        assert paper_prof["span_knots"] is not None
        assert paper_prof["span_tail_scale"] > 0

        gen_prof = data["profiles"]["qwen3.5-4b-contrast"]["general"]["delta_lrr"]
        assert gen_prof["n_human"] == 80
        assert gen_prof["n_ai"] == 80
        assert gen_prof["span_knots"] is None

        diag = data["diagnostics"]["paper"]["delta_neg_fdg_norm"]
        assert "loo_fpr_at_5pct" in diag
        assert "loo_fpr_at_1pct" in diag
        assert "span_high_risk_rate" in diag
        assert "delta_vs_existing" in diag

    def test_frozen_model_refused_without_flag(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(77)
        rows = [
            {"label": 0, "genre": "paper", "metrics": {"lrr": float(rng.normal(0.0, 1.0))}}
            for _ in range(15)
        ] + [
            {"label": 1, "genre": "paper", "metrics": {"lrr": float(rng.normal(2.0, 1.0))}}
            for _ in range(15)
        ]
        inp = _write_jsonl(tmp_path / "docs.jsonl", rows)

        refused = _run_cli(
            "--input",
            str(inp),
            "--model-id",
            "muse-glimmer",
            "--baselines",
            "paper",
            "--metrics",
            "lrr",
            "--verify",
        )
        assert refused.returncode == 2
        assert "frozen" in refused.stderr.lower()
        assert "--include-frozen" in refused.stderr

        allowed = _run_cli(
            "--input",
            str(inp),
            "--model-id",
            "muse-glimmer",
            "--include-frozen",
            "--baselines",
            "paper",
            "--metrics",
            "lrr",
            "--verify",
        )
        assert allowed.returncode == 0, allowed.stderr
        assert "muse-glimmer/paper/lrr" in allowed.stdout
