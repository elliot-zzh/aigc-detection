"""Tests for framework-agnostic InferenceEngine and engine-backed CLI commands."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path
from typing import Any

import pytest

import aigc_detect
from aigc_detect.engine import (
    MODEL_SPEC_MAP,
    InferenceEngine,
    MockScorer,
    ModelConflictError,
    ModelNotReadyError,
    UnprocessableInputError,
    ValidationError,
    probe_models,
    validate_analysis_params,
)

SAMPLE_ZH = (
    "这是一段用于测试独立推理引擎与命令行封装的中文学术文本内容。"
    "它包含足够多的句子和字数，以便验证文档提取、预处理、滑窗切分以及句子级热力图输出。"
    "此外，这段文本也用于验证不同领域基线和检测指标之间的切换逻辑是否保持一致。"
)

CLI_BIN = str(Path(sys.executable).parent / "aigc-detect")


def _make_blank_png(width: int = 64, height: int = 64) -> bytes:
    raw = b"".join(b"\x00" + b"\xff\xff\xff" * width for _ in range(height))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _make_text_pdf(text: str) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(50, 50, 400, 400), stream=_make_blank_png())
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx(paragraphs: list[str]) -> bytes:
    from docx import Document

    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _cli_env(**overrides: str | None) -> dict[str, str]:
    env = os.environ.copy()
    env["AIGC_MOCK_SCORER"] = "1"
    env.pop("AIGC_MOCK_AVAILABLE_MODELS", None)
    env.pop("AIGC_DEFAULT_MODEL", None)
    for k, v in overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return env


def test_package_exports_and_cli_compat() -> None:
    assert hasattr(aigc_detect, "engine")
    assert aigc_detect.engine.InferenceEngine is InferenceEngine

    from aigc_detect.cli import METRIC_DIRECTIONS, MODEL_PRESETS, _binary_metrics

    assert "lrr" in METRIC_DIRECTIONS
    assert "qwen3.5-4b" in MODEL_PRESETS
    assert callable(_binary_metrics)


def test_engine_formats_and_callbacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AIGC_MOCK_SCORER", "1")
    monkeypatch.delenv("AIGC_MOCK_AVAILABLE_MODELS", raising=False)
    monkeypatch.delenv("AIGC_DEFAULT_MODEL", raising=False)

    docx_path = tmp_path / "sample.docx"
    docx_path.write_bytes(_make_docx([SAMPLE_ZH]))

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(
        _make_text_pdf(
            "This is a text-based PDF document with enough content to pass extraction "
            "and exercise the full InferenceEngine pipeline offline without FastAPI."
        )
    )

    md_path = tmp_path / "sample.md"
    md_path.write_text(f"# 标题\n\n{SAMPLE_ZH}\n", encoding="utf-8")

    typ_path = tmp_path / "sample.typ"
    typ_path.write_text(
        f'#set page(paper: "a4")\n= 引言\n{SAMPLE_ZH}\n',
        encoding="utf-8",
    )

    with InferenceEngine() as engine:
        status = engine.startup(background=False)
        assert set(status.keys()) == {
            "status",
            "model_state",
            "model",
            "model_id",
            "device",
            "error",
            "models",
        }
        assert status["status"] == "ok"
        assert status["model_state"] == "ready"
        assert status["model_id"] == "qwen3.5-4b-contrast"

        for fpath, expected_fmt in [
            (docx_path, "docx"),
            (pdf_path, "pdf"),
            (md_path, "markdown"),
            (typ_path, "typst"),
        ]:
            events: list[str] = []
            res = engine.analyze_file(
                fpath,
                chunk_tokens=64,
                context_tokens=32,
                on_status=lambda stage, _msg: events.append(f"status:{stage}"),
                on_progress=lambda _d, _t: events.append("progress"),
            )
            assert set(res.keys()) == {
                "document",
                "preprocess",
                "summary",
                "processed_text",
                "spans",
            }
            assert res["document"]["format"] == expected_fmt
            assert res["document"]["filename"] == fpath.name
            assert "".join(s["text"] for s in res["spans"]) == res["processed_text"]
            assert events[0] == "status:preprocessing"
            assert events[1] == "status:scoring"
            assert "progress" in events
            assert events[-1] == "status:analyzing"

        # analyze_bytes
        raw_bytes = _make_docx([SAMPLE_ZH])
        res_bytes = engine.analyze_bytes(raw_bytes, "mem.docx", chunk_tokens=64)
        assert res_bytes["document"]["format"] == "docx"
        assert res_bytes["document"]["filename"] == "mem.docx"

        # analyze_text
        res_text = engine.analyze_text(
            SAMPLE_ZH,
            mode="essay",
            baseline="paper",
            metric="lastde",
            chunk_tokens=64,
            context_tokens=16,
        )
        assert res_text["document"]["format"] == "text"
        assert res_text["summary"]["baseline"] == "paper"
        assert res_text["summary"]["metric"] == "lastde"


def test_engine_model_switching_and_single_model_discipline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIGC_MOCK_SCORER", "1")
    monkeypatch.delenv("AIGC_MOCK_AVAILABLE_MODELS", raising=False)
    monkeypatch.setenv("AIGC_DEFAULT_MODEL", "qwen3.5-4b")

    lifecycle: list[str] = []

    def _fake_create(spec: Any) -> Any:
        lifecycle.append(f"create:{spec.id}")

        class _TrackedScorer(MockScorer):
            def close(self) -> None:
                lifecycle.append(f"close:{spec.id}")

        return _TrackedScorer(model_id=spec.id)

    monkeypatch.setattr("aigc_detect.engine.create_scorer", _fake_create)

    with InferenceEngine() as engine:
        st = engine.startup(background=False)
        assert st["model_id"] == "qwen3.5-4b"
        assert lifecycle == ["create:qwen3.5-4b"]

        st2 = engine.select_model("muse-glimmer", background=False)
        assert st2["model_id"] == "muse-glimmer"
        assert st2["model_state"] == "ready"
        # Old scorer must always be closed before new scorer is created
        assert lifecycle == [
            "create:qwen3.5-4b",
            "close:qwen3.5-4b",
            "create:muse-glimmer",
        ]

        # Selecting already-ready model is a no-op
        st3 = engine.select_model("muse-glimmer", background=False)
        assert st3["model_id"] == "muse-glimmer"
        assert len(lifecycle) == 3

    assert lifecycle[-1] == "close:muse-glimmer"


def test_engine_errors_and_conflicts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AIGC_MOCK_SCORER", "1")
    monkeypatch.delenv("AIGC_MOCK_AVAILABLE_MODELS", raising=False)

    # Param validation bounds
    with pytest.raises(ValidationError):
        validate_analysis_params("invalid", 320, 64, "general", "auto")
    with pytest.raises(ValidationError):
        validate_analysis_params("auto", 320, 64, "blog", "auto")
    with pytest.raises(ValidationError):
        validate_analysis_params("auto", 320, 64, "essay", "auto")
    with pytest.raises(ValidationError):
        validate_analysis_params("auto", 320, 64, "general", "binoculars")
    with pytest.raises(ValidationError):
        validate_analysis_params("auto", 32, 64, "general", "auto")
    with pytest.raises(ValidationError):
        validate_analysis_params("auto", 320, -1, "general", "auto")
    with pytest.raises(ValidationError):
        validate_analysis_params("auto", 1536, 512, "general", "auto")

    # Engine before startup -> ModelNotReadyError ("loading")
    engine = InferenceEngine()
    with pytest.raises(ModelNotReadyError):
        engine.ensure_ready()

    # Zero available models -> unavailable
    monkeypatch.setenv("AIGC_MOCK_AVAILABLE_MODELS", "")
    st_none = engine.startup(background=False)
    assert st_none["model_state"] == "unavailable"
    with pytest.raises(ModelNotReadyError):
        engine.analyze_text(SAMPLE_ZH)

    # Partial availability -> conflict when requesting unavailable model
    monkeypatch.setenv("AIGC_MOCK_AVAILABLE_MODELS", "muse-glimmer")
    engine.startup(background=False)
    with pytest.raises(ModelConflictError):
        engine.select_model("qwen3.5-4b", background=False)
    with pytest.raises(ValidationError):
        engine.select_model("unknown-model", background=False)

    # Busy analyzing -> ModelConflictError
    started = threading.Event()
    release = threading.Event()

    class _BlockingScorer(MockScorer):
        def score_long(self, text: str, **kwargs: Any) -> dict[str, Any]:
            started.set()
            release.wait(timeout=5.0)
            return super().score_long(text, **kwargs)

    monkeypatch.setenv("AIGC_MOCK_AVAILABLE_MODELS", "muse-glimmer,qwen3.5-4b")
    with engine._lock:
        engine._scorer = _BlockingScorer("muse-glimmer")

    worker_err: list[Exception] = []

    def _run_job() -> None:
        try:
            engine.analyze_text(SAMPLE_ZH, chunk_tokens=64)
        except Exception as exc:  # pragma: no cover
            worker_err.append(exc)

    t = threading.Thread(target=_run_job, daemon=True)
    t.start()
    assert started.wait(timeout=5.0)
    try:
        with pytest.raises(ModelConflictError):
            engine.select_model("qwen3.5-4b", background=False)
    finally:
        release.set()
        t.join(timeout=5.0)
    assert not worker_err

    # Input extraction errors
    with pytest.raises(ValidationError):
        engine.extract_input()
    with pytest.raises(ValidationError):
        engine.extract_input(file_path=tmp_path / "does_not_exist.txt")
    with pytest.raises(ValidationError):
        engine.extract_input(file_bytes=b"hello", filename="bad.xyz")
    with pytest.raises(UnprocessableInputError):
        engine.extract_input(text="   ")

    scan_pdf = tmp_path / "scan.pdf"
    scan_pdf.write_bytes(_make_scanned_pdf())
    with pytest.raises(UnprocessableInputError):
        engine.extract_input(file_path=scan_pdf)

    # Empty after extraction/preprocessing (whitespace-only file) -> UnprocessableInputError
    blank_txt = tmp_path / "blank.txt"
    blank_txt.write_text("   \n\t  ", encoding="utf-8")
    with pytest.raises(UnprocessableInputError):
        engine.analyze_file(blank_txt, mode="paper")

    # Load failure with background=False raises ModelNotReadyError
    def _boom(_spec: Any) -> Any:
        raise RuntimeError("boom on load")

    monkeypatch.setattr("aigc_detect.engine.create_scorer", _boom)
    with pytest.raises(ModelNotReadyError, match="boom on load"):
        engine.select_model("qwen3.5-4b", background=False)
    assert engine.status()["model_state"] == "error"

    # Close leaves engine unready
    engine.close()
    with pytest.raises(ModelNotReadyError):
        engine.ensure_ready()

    # probe_models respects mock env
    monkeypatch.setenv("AIGC_MOCK_AVAILABLE_MODELS", "qwen3.5-4b")
    by_id = {m["id"]: m for m in probe_models()}
    assert set(by_id.keys()) == set(MODEL_SPEC_MAP.keys())
    assert by_id["muse-glimmer"]["available"] is False
    assert by_id["qwen3.5-4b"]["available"] is True


def test_cli_models_and_detect(tmp_path: Path) -> None:
    env = _cli_env()

    # models --json
    proc = subprocess.run(
        [CLI_BIN, "models", "--json"],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    models = json.loads(proc.stdout)
    assert [m["id"] for m in models] == ["qwen3.5-4b-contrast", "qwen3.5-4b", "muse-glimmer"]
    assert all(m["available"] for m in models)

    # models (human-readable)
    proc_txt = subprocess.run(
        [CLI_BIN, "models"],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    assert "muse-glimmer" in proc_txt.stdout
    assert "qwen3.5-4b" in proc_txt.stdout

    # detect --text (human-readable) — defaults to qwen3.5-4b-contrast, baseline=paper, metric=delta_neg_fdg_norm
    proc_hr = subprocess.run(
        [CLI_BIN, "detect", "--text", SAMPLE_ZH, "--chunk-tokens", "64"],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    assert "Verdict" in proc_hr.stdout
    assert "Top spans" in proc_hr.stdout
    assert "baseline=paper" in proc_hr.stdout
    assert "delta_neg_fdg_norm=" in proc_hr.stdout
    assert "neg_fdg_norm=" in proc_hr.stdout
    assert "delta_lrr=" in proc_hr.stdout

    # detect --text --json (full)
    proc_full = subprocess.run(
        [CLI_BIN, "detect", "--text", SAMPLE_ZH, "--chunk-tokens", "64", "--json"],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    full_data = json.loads(proc_full.stdout)
    assert set(full_data.keys()) == {
        "document",
        "preprocess",
        "summary",
        "processed_text",
        "spans",
    }
    assert full_data["summary"]["model_id"] == "qwen3.5-4b-contrast"
    assert full_data["summary"]["baseline"] == "paper"
    assert full_data["summary"]["primary_metric"] == "delta_neg_fdg_norm"
    assert full_data["summary"]["delta_neg_fdg_norm"] is not None
    assert full_data["summary"]["neg_fdg_norm"] is not None

    # detect --text --json --compact --out PATH
    out_file = tmp_path / "reports" / "full.json"
    proc_cmp = subprocess.run(
        [
            CLI_BIN,
            "detect",
            "--text",
            SAMPLE_ZH,
            "--model",
            "qwen3.5-4b",
            "--baseline",
            "paper",
            "--metric",
            "lastde",
            "--chunk-tokens",
            "64",
            "--top-spans",
            "2",
            "--json",
            "--compact",
            "--out",
            str(out_file),
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    cmp_data = json.loads(proc_cmp.stdout)
    assert set(cmp_data.keys()) == {"document", "preprocess", "summary", "top_spans"}
    assert "processed_text" not in cmp_data
    assert "spans" not in cmp_data
    assert len(cmp_data["top_spans"]) <= 2
    assert cmp_data["summary"]["model_id"] == "qwen3.5-4b"
    assert cmp_data["summary"]["baseline"] == "paper"
    assert cmp_data["summary"]["primary_metric"] == "lastde"

    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert "processed_text" in saved and "spans" in saved

    # detect --stdin --json --compact
    proc_stdin = subprocess.run(
        [CLI_BIN, "detect", "--stdin", "--chunk-tokens", "64", "--json", "--compact"],
        input=SAMPLE_ZH,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    stdin_data = json.loads(proc_stdin.stdout)
    assert stdin_data["document"]["filename"] == "stdin.txt"

    # detect --file (.docx)
    docx_path = tmp_path / "paper.docx"
    docx_path.write_bytes(_make_docx([SAMPLE_ZH]))
    proc_file = subprocess.run(
        [
            CLI_BIN,
            "detect",
            "--file",
            str(docx_path),
            "--chunk-tokens",
            "64",
            "--json",
            "--compact",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    file_data = json.loads(proc_file.stdout)
    assert file_data["document"]["filename"] == "paper.docx"
    assert file_data["document"]["format"] == "docx"

    # detect --model qwen3.5-4b-contrast (human-readable + JSON)
    proc_c_hr = subprocess.run(
        [
            CLI_BIN,
            "detect",
            "--model",
            "qwen3.5-4b-contrast",
            "--mode",
            "paper",
            "--baseline",
            "paper",
            "--text",
            SAMPLE_ZH,
            "--chunk-tokens",
            "64",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    assert "delta_neg_fdg_norm" in proc_c_hr.stdout
    assert "neg_fdg_norm" in proc_c_hr.stdout
    assert "delta_lrr" in proc_c_hr.stdout
    assert "C2_chat_genre" in proc_c_hr.stdout

    proc_c_json = subprocess.run(
        [
            CLI_BIN,
            "detect",
            "--model",
            "qwen3.5-4b-contrast",
            "--mode",
            "paper",
            "--baseline",
            "paper",
            "--text",
            SAMPLE_ZH,
            "--chunk-tokens",
            "64",
            "--json",
            "--compact",
        ],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=True,
    )
    c_data = json.loads(proc_c_json.stdout)
    assert c_data["summary"]["model_id"] == "qwen3.5-4b-contrast"
    assert c_data["summary"]["primary_metric"] == "delta_neg_fdg_norm"
    assert c_data["document"]["prompt_genre"] == "paper"
    assert c_data["summary"]["delta_neg_fdg_norm"] is not None
    assert c_data["summary"]["delta_lrr"] is not None

    # Error cases -> non-zero exit code + stderr message
    err_cases = [
        ([CLI_BIN, "detect", "--file", str(tmp_path / "missing.txt")], env),
        ([CLI_BIN, "detect", "--text", "   "], env),
        ([CLI_BIN, "detect", "--text", SAMPLE_ZH, "--chunk-tokens", "8"], env),
        (
            [CLI_BIN, "detect", "--text", SAMPLE_ZH, "--model", "qwen3.5-4b"],
            _cli_env(AIGC_MOCK_AVAILABLE_MODELS="muse-glimmer"),
        ),
        (
            [CLI_BIN, "detect", "--text", SAMPLE_ZH],
            _cli_env(AIGC_MOCK_AVAILABLE_MODELS=""),
        ),
    ]
    for cmd, cmd_env in err_cases:
        p = subprocess.run(
            cmd,
            env=cmd_env,
            text=True,
            capture_output=True,
            timeout=20,
        )
        assert p.returncode != 0, f"Expected non-zero exit for {cmd}"
        assert p.stderr.strip(), f"Expected stderr message for {cmd}"

    # Scanned PDF via CLI
    scan_pdf = tmp_path / "scan.pdf"
    scan_pdf.write_bytes(_make_scanned_pdf())
    p_scan = subprocess.run(
        [CLI_BIN, "detect", "--file", str(scan_pdf)],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert p_scan.returncode != 0
    assert "scanned" in p_scan.stderr.lower()
