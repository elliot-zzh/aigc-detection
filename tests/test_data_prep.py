"""Offline unit and CLI tests for ``aigc_detect.data_prep``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aigc_detect.data_prep import (
    AuditThresholds,
    atomic_write_jsonl,
    audit_document,
    audit_manifest,
    build_manifest_from_dir,
    centered_rolling_mean,
    cjk_ratio,
    compute_token_signals,
    find_cross_doc_duplicates,
    find_repeated_lines,
    find_repeated_paragraphs,
    fit_train_only_token_calibration,
    format_audit_markdown,
    group_stratified_split,
    is_math_or_table_line,
    load_jsonl,
    merge_manifests,
    prepare_distillation_payload,
    soft_weight_moderate,
)
from aigc_detect.data_prep.cli import main as cli_main


def _make_raw_npz(
    rng: np.random.Generator,
    n_tok: int,
    *,
    shift: float = 0.0,
    include_lapd: bool = True,
    n_chunks: int = 2,
) -> dict[str, np.ndarray]:
    chunk_idx = np.repeat(np.arange(n_chunks, dtype=np.int16), repeats=(n_tok + n_chunks - 1) // n_chunks)[:n_tok]
    cs = np.arange(n_tok, dtype=np.int32) * 2
    ce = cs + 2
    lp_p = rng.normal(-2.0 - shift, 1.0, size=n_tok)
    mu_p = np.zeros(n_tok)
    var_p = np.full(n_tok, 1.0)
    lp_b = rng.normal(-2.0, 1.0, size=n_tok)
    mu_b = np.zeros(n_tok)
    var_b = np.full(n_tok, 1.0)
    out = {
        "char_start": cs,
        "char_end": ce,
        "chunk_idx": chunk_idx,
        "lp_p": lp_p,
        "mu_p": mu_p,
        "var_p": var_p,
        "lp_b": lp_b,
        "mu_b": mu_b,
        "var_b": var_b,
    }
    if include_lapd:
        out["s_obs_lapd"] = rng.normal(shift, 1.0, size=n_tok)
        out["mu_lapd"] = np.zeros(n_tok)
        out["var_lapd"] = np.full(n_tok, 1.0)
    return out


# ---------------------------------------------------------------------------
# corpus.py
# ---------------------------------------------------------------------------


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "items.jsonl"
    rows = [{"id": "a", "text": "中文测试"}, {"id": "b", "value": 42}]
    atomic_write_jsonl(path, rows)
    loaded = load_jsonl(path)
    assert loaded == rows


def test_build_manifest_dedupe_resume_and_portable_paths(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    nested = src / "sub"
    nested.mkdir(parents=True)
    out = tmp_path / "prepared"

    doc1_text = "这是一段用于测试文档提取与预处理的中文学术正文内容。" * 20
    doc2_text = "这是另一篇完全不同的测试文章，讨论人工智能文本检测方法。" * 20

    (src / "doc_a.txt").write_text(doc1_text, encoding="utf-8")
    (nested / "doc_a_dup.txt").write_text(doc1_text, encoding="utf-8")  # duplicate content
    (src / "empty.txt").write_text("   \n\t  ", encoding="utf-8")
    (src / "zero.txt").write_bytes(b"")
    (src / "bad.pdf").write_bytes(b"not a valid pdf")
    (src / "ignored.xyz").write_text("unsupported extension", encoding="utf-8")

    rows = build_manifest_from_dir(
        src,
        out,
        label=0,
        genre="paper",
        source_model="human_ref",
        domain="cs",
        humanized=False,
        preprocess_mode="paper",
        id_prefix="hum",
    )
    assert len(rows) == 1
    r0 = rows[0]
    required_keys = {
        "id",
        "label",
        "genre",
        "source_model",
        "domain",
        "humanized",
        "orig_id",
        "char_len",
        "cjk_ratio",
        "sha256",
        "path",
        "preprocess_applied",
    }
    assert required_keys.issubset(r0.keys())
    assert r0["id"] == "hum_0001"
    assert r0["label"] == 0
    assert r0["path"] == "texts/hum_0001.txt"
    assert not Path(r0["path"]).is_absolute()
    assert (out / r0["path"]).is_file()
    assert r0["cjk_ratio"] > 0.8

    # Resume after adding one new doc
    (nested / "doc_b.md").write_text("# 标题\n\n" + doc2_text, encoding="utf-8")
    rows2 = build_manifest_from_dir(
        src,
        out,
        label=0,
        genre="paper",
        source_model="human_ref",
        domain="cs",
        id_prefix="hum",
        resume=True,
    )
    assert len(rows2) == 2
    assert [r["id"] for r in rows2] == ["hum_0001", "hum_0002"]
    assert load_jsonl(out / "manifest.jsonl") == rows2

    # Resume again without changes stays idempotent
    rows3 = build_manifest_from_dir(src, out, label=0, id_prefix="hum", resume=True)
    assert rows3 == rows2


def test_merge_manifests_dedupe(tmp_path: Path) -> None:
    m1 = tmp_path / "m1.jsonl"
    m2 = tmp_path / "m2.jsonl"
    merged_out = tmp_path / "merged.jsonl"
    atomic_write_jsonl(m1, [{"id": "d1", "label": 0}, {"id": "d2", "label": 1}])
    atomic_write_jsonl(m2, [{"id": "d2", "label": 1, "note": "dup"}, {"id": "d3", "label": 0}])

    merged = merge_manifests([m1, m2], merged_out, dedupe_by_id=True)
    assert [r["id"] for r in merged] == ["d1", "d2", "d3"]
    assert "note" not in merged[1]

    merged_all = merge_manifests([m1, m2], merged_out, dedupe_by_id=False)
    assert len(merged_all) == 4


# ---------------------------------------------------------------------------
# audit.py
# ---------------------------------------------------------------------------


def test_audit_helpers() -> None:
    assert cjk_ratio("中文abc") == pytest.approx(2 / 5)
    assert is_math_or_table_line("| col1 | col2 | col3 |")
    assert is_math_or_table_line("1.23 + 4.56 = 5.79 ≤ 6.00")
    assert not is_math_or_table_line("这是一句正常的中文学术论文正文描述。")

    rep_lines = find_repeated_lines(["页眉文本内容很长"] * 4 + ["正常正文内容"], min_len=6, min_count=3)
    assert rep_lines == [("页眉文本内容很长", 4)]

    para = "这是一段长度超过五十个字符的重复段落，用于验证重复段落检测逻辑是否正常工作。" * 2
    rep_paras = find_repeated_paragraphs(f"{para}\n\n中间段落\n\n{para}", min_len=50)
    assert len(rep_paras) == 1 and rep_paras[0][1] == 2


def test_audit_document_flags_encoding_boilerplate_and_non_body() -> None:
    noisy_para = "这是重复的测试段落，用来触发重复段落检测以及各种异常标记。" * 3
    text = (
        "摘要：本文研究文本检测。\n"
        "基金项目：测试基金\n"
        "DOI: 10.1234/example.2025.001\n"
        "作者邮箱 test@example.org\n"
        "出现异常 (cid:12) 和控制符 \x01\x02\x03\x04\x05\x06 以及替换符 \ufffd\ufffd\ufffd\ufffd\ufffd\ufffd。\n"
        "私用区：" + ("\ue5cc" * 60) + " 以及方框 □□□□ 和重复字符 " + " ".join(["啊" * 12] * 4) + "\n"
        "参考文献\n"
        "Abstract: This is a leaked English abstract. " + ("English filler text. " * 20) + "\n\n"
        f"{noisy_para}\n\n{noisy_para}"
    )
    rep = audit_document("noisy_1", text, thresholds=AuditThresholds(min_chars=1000, min_cjk_ratio=0.5))
    assert rep["encoding"]["cid"] == 1
    assert rep["encoding"]["founder_pua"] == 60
    assert rep["encoding"]["control"] == 6
    assert rep["encoding"]["replacement"] == 6
    assert rep["encoding"]["broken_glyph_run"] >= 1
    assert rep["encoding"]["repeat_char_run_ge10"] >= 4
    assert "funding" in rep["boilerplate"]
    assert "doi_line" in rep["boilerplate"]
    assert "email" in rep["boilerplate"]
    assert "references_heading" in rep["non_body"]
    assert "en_abstract_block" in rep["non_body"]

    expected_flags = {
        "too_short",
        "low_cjk_ratio",
        "high_pua",
        "high_control",
        "high_replacement",
        "high_repeat_runs",
        "has_cid",
        "has_broken_glyph_run",
        "has_references_heading",
        "has_en_abstract",
        "has_repeated_paragraphs",
    }
    assert expected_flags.issubset(set(rep["flags"]))


def test_find_cross_doc_duplicates_and_audit_manifest(tmp_path: Path) -> None:
    base_body = (
        "自然语言处理模型在长文本生成任务中展现出较高的流畅度与连贯性，"
        "但在局部概率分布、词表熵值以及句法结构多样性方面仍存在可观测差异。"
    ) * 15
    other_body = (
        "材料科学实验通过控制退火温度和冷却速率来调节晶体颗粒的微观形貌，"
        "进而改善器件的导电性能和长期热稳定性。"
    ) * 15

    dups = find_cross_doc_duplicates({"a": base_body, "b": base_body, "c": other_body})
    assert len(dups) == 1
    assert {dups[0]["doc1"], dups[0]["doc2"]} == {"a", "b"}
    assert dups[0]["overlap_ratio"] >= 0.9

    texts_dir = tmp_path / "texts"
    texts_dir.mkdir()
    (texts_dir / "d1.txt").write_text(base_body, encoding="utf-8")
    (texts_dir / "d2.txt").write_text(base_body, encoding="utf-8")
    (texts_dir / "d3.txt").write_text(other_body, encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    atomic_write_jsonl(
        manifest,
        [
            {"id": "d1", "genre": "paper", "path": "texts/d1.txt"},
            {"id": "d2", "genre": "paper", "path": "texts/d2.txt"},
            {"id": "d3", "genre": "essay", "path": "texts/d3.txt"},
        ],
    )

    report = audit_manifest(manifest, group_by="genre")
    assert report["total_docs"] == 3
    assert set(report["summary_by_group"].keys()) == {"essay", "paper"}
    assert len(report["cross_doc_duplicates"]) == 1

    md = format_audit_markdown(report)
    assert "# Corpus Quality Audit Report" in md
    assert "| `paper` |" in md
    assert "| `d1` | `d2` |" in md


# ---------------------------------------------------------------------------
# distill.py
# ---------------------------------------------------------------------------


def test_compute_token_signals_dual_and_single() -> None:
    rng = np.random.default_rng(0)
    raw_dual = _make_raw_npz(rng, 20, shift=1.0, include_lapd=True)
    sig_dual = compute_token_signals(raw_dual)
    assert set(sig_dual.keys()) == {
        "neg_fdg_norm_p",
        "neg_fdg_norm_b",
        "delta_neg_fdg_norm",
        "lapd_tok",
    }
    np.testing.assert_allclose(
        sig_dual["delta_neg_fdg_norm"],
        sig_dual["neg_fdg_norm_p"] - sig_dual["neg_fdg_norm_b"],
    )

    raw_single = _make_raw_npz(rng, 20, shift=1.0, include_lapd=False)
    sig_single = compute_token_signals(raw_single)
    assert "lapd_tok" not in sig_single
    assert "delta_neg_fdg_norm" in sig_single


def test_centered_rolling_mean() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = centered_rolling_mean(x, window=3)
    np.testing.assert_allclose(out, [1.5, 2.0, 3.0, 4.0, 4.5])
    assert centered_rolling_mean(x, window=1).tolist() == x.tolist()


def test_group_stratified_split_zero_leakage_and_label_check() -> None:
    rows = []
    for i in range(8):
        rows.append({"id": f"h_{i}", "orig_id": f"orig_h_{i}", "label": 0, "genre": "paper", "humanized": False})
    for i in range(8):
        rows.append({"id": f"ai_{i}", "orig_id": f"orig_ai_{i}", "label": 1, "genre": "paper", "humanized": False})
        rows.append({"id": f"ai_{i}_rw", "orig_id": f"orig_ai_{i}", "label": 1, "genre": "paper", "humanized": True})

    tr, va = group_stratified_split(rows, val_frac=0.25, seed=7)
    by_id = {r["id"]: r for r in rows}
    tr_groups = {by_id[d]["orig_id"] for d in tr}
    va_groups = {by_id[d]["orig_id"] for d in va}
    assert tr_groups.isdisjoint(va_groups)
    assert set(tr) | set(va) == set(by_id)
    assert len(va) > 0 and len(tr) > 0

    bad_rows = [
        {"id": "x1", "orig_id": "same_g", "label": 0, "genre": "paper", "humanized": False},
        {"id": "x2", "orig_id": "same_g", "label": 1, "genre": "paper", "humanized": False},
    ]
    with pytest.raises(ValueError, match="non-homogeneous"):
        group_stratified_split(bad_rows)


def test_soft_weight_moderate_behavior() -> None:
    w_agree_long = soft_weight_moderate(1, 500, z_chunk=2.0, z0_c=0.0, c_std=1.0)
    w_disagree_short = soft_weight_moderate(1, 50, z_chunk=-2.0, z0_c=0.0, c_std=1.0)
    assert 0.0 < w_disagree_short < w_agree_long <= 1.0


def test_fit_train_only_calibration_ignores_val_outliers() -> None:
    rng = np.random.default_rng(123)
    signals = {}
    labels = {}
    chunk_idx = {}
    train_ids = []
    val_ids = []

    for i in range(6):
        did = f"tr_h_{i}"
        raw = _make_raw_npz(rng, 200, shift=-1.2, include_lapd=True, n_chunks=1)
        signals[did] = compute_token_signals(raw)
        labels[did] = 0
        chunk_idx[did] = raw["chunk_idx"]
        train_ids.append(did)
    for i in range(6):
        did = f"tr_a_{i}"
        raw = _make_raw_npz(rng, 200, shift=1.2, include_lapd=True, n_chunks=1)
        signals[did] = compute_token_signals(raw)
        labels[did] = 1
        chunk_idx[did] = raw["chunk_idx"]
        train_ids.append(did)

    # Validation docs with normal values vs extreme outliers
    for i, lbl in enumerate((0, 1)):
        did = f"va_{i}"
        raw = _make_raw_npz(rng, 200, shift=-1.0 if lbl == 0 else 1.0, include_lapd=True, n_chunks=1)
        signals[did] = compute_token_signals(raw)
        labels[did] = lbl
        chunk_idx[did] = raw["chunk_idx"]
        val_ids.append(did)

    cal_normal = fit_train_only_token_calibration(
        signals, labels, train_ids, val_ids, doc_chunk_idx=chunk_idx
    )

    # Inject massive outlier into validation signals
    signals_outlier = dict(signals)
    signals_outlier["va_1"] = {
        k: v + 1e5 for k, v in signals["va_1"].items()
    }
    cal_outlier = fit_train_only_token_calibration(
        signals_outlier, labels, train_ids, val_ids, doc_chunk_idx=chunk_idx
    )

    assert cal_normal["fdg"] == cal_outlier["fdg"]
    assert cal_normal["lapd"] == cal_outlier["lapd"]
    assert cal_normal["token_logreg"] == cal_outlier["token_logreg"]
    assert cal_normal["chunk_logreg"] == cal_outlier["chunk_logreg"]

    # Also verify single-signal calibration (no lapd_tok)
    single_signals = {
        did: {"delta_neg_fdg_norm": sig["delta_neg_fdg_norm"]} for did, sig in signals.items()
    }
    cal_single = fit_train_only_token_calibration(
        single_signals, labels, train_ids, val_ids, doc_chunk_idx=chunk_idx
    )
    assert cal_single["mode"] == "single_signal"
    assert cal_single["lapd"] is None
    assert cal_single["weights"] == {"delta_neg_fdg_norm": 1.0, "lapd_norm": 0.0}


def test_prepare_distillation_payload_outputs(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    out_dir = tmp_path / "distill"

    summary_rows = []
    for i in range(8):
        lbl = 0 if i < 4 else 1
        did = f"doc_{i:02d}"
        shift = -1.5 if lbl == 0 else 1.5
        raw = _make_raw_npz(rng, 160, shift=shift, include_lapd=True, n_chunks=2)
        np.savez_compressed(docs_dir / f"{did}.npz", **raw)
        summary_rows.append(
            {
                "doc_id": did,
                "orig_id": f"orig_{i:02d}",
                "label": lbl,
                "genre": "paper",
                "humanized": False,
            }
        )

    summary_path = tmp_path / "doc_summary.jsonl"
    atomic_write_jsonl(summary_path, summary_rows)

    res = prepare_distillation_payload(summary_path, docs_dir, out_dir, val_frac=0.25, seed=42)
    assert res["mode"] == "dual_signal"
    assert (out_dir / "split.json").is_file()
    assert (out_dir / "calibration_train_only.json").is_file()
    assert (out_dir / "tokens_smoothed.npz").is_file()

    with np.load(out_dir / "tokens_smoothed.npz") as packed:
        assert "doc_00__z_smooth" in packed
        assert "doc_00__z_raw" in packed
        assert packed["doc_00__z_smooth"].dtype == np.float16


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------


def test_cli_help_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "aigc_detect.data_prep", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for sub in ("ingest", "merge", "audit", "prepare-distill"):
        assert sub in proc.stdout


def test_cli_all_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    body = "这是用于命令行冒烟测试的中文论文正文内容，包含足够多的字符。" * 30
    (raw_dir / "a.txt").write_text(body, encoding="utf-8")
    (raw_dir / "b.txt").write_text(body + "补充说明。", encoding="utf-8")

    ing_dir = tmp_path / "ingested"
    assert (
        cli_main(
            [
                "ingest",
                "--input-dir",
                str(raw_dir),
                "--output-dir",
                str(ing_dir),
                "--label",
                "0",
                "--genre",
                "paper",
                "--json",
            ]
        )
        == 0
    )
    ing_out = json.loads(capsys.readouterr().out)
    assert ing_out["count"] == 2

    merged_path = tmp_path / "merged.jsonl"
    assert (
        cli_main(
            [
                "merge",
                "--inputs",
                str(ing_dir / "manifest.jsonl"),
                "--output",
                str(merged_path),
                "--json",
            ]
        )
        == 0
    )
    mrg_out = json.loads(capsys.readouterr().out)
    assert mrg_out["count"] == 2

    md_out = tmp_path / "audit.md"
    json_out = tmp_path / "audit.json"
    assert (
        cli_main(
            [
                "audit",
                "--manifest",
                str(merged_path),
                "--base-dir",
                str(ing_dir),
                "--group-by",
                "genre",
                "--md-out",
                str(md_out),
                "--json-out",
                str(json_out),
                "--json",
            ]
        )
        == 0
    )
    aud_out = json.loads(capsys.readouterr().out)
    assert aud_out["total_docs"] == 2
    assert md_out.is_file() and json_out.is_file()

    # prepare-distill via CLI
    rng = np.random.default_rng(11)
    docs_dir = tmp_path / "npz_docs"
    docs_dir.mkdir()
    summary_rows = []
    for i in range(6):
        lbl = 0 if i < 3 else 1
        did = f"s_{i}"
        np.savez_compressed(
            docs_dir / f"{did}.npz",
            **_make_raw_npz(rng, 100, shift=-1.0 if lbl == 0 else 1.0, include_lapd=False, n_chunks=1),
        )
        summary_rows.append({"id": did, "orig_id": f"og_{i}", "label": lbl, "genre": "essay", "humanized": False})
    summary_path = tmp_path / "summary.jsonl"
    atomic_write_jsonl(summary_path, summary_rows)

    distill_dir = tmp_path / "distill_out"
    assert (
        cli_main(
            [
                "prepare-distill",
                "--summary",
                str(summary_path),
                "--docs-dir",
                str(docs_dir),
                "--output-dir",
                str(distill_dir),
                "--json",
            ]
        )
        == 0
    )
    dis_out = json.loads(capsys.readouterr().out)
    assert dis_out["mode"] == "single_signal"
    assert (distill_dir / "tokens_smoothed.npz").is_file()
