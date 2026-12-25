"""Tests for Typst preprocessing, document extraction, analyzer, and FastAPI backend."""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import tempfile
import zlib
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aigc_detect.analyzer import analyze_processed_text, segment_spans
from aigc_detect.extract import (
    DocumentExtractError,
    ScannedPdfError,
    extract_document,
)
from aigc_detect.preprocess import preprocess_with_report


def _make_blank_png(width: int = 64, height: int = 64) -> bytes:
    """Create a valid minimal RGB PNG image using stdlib only."""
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


def test_typst_preprocessing() -> None:
    raw = (
        "// 文件顶部注释\n"
        "/* 多行\n注释 */\n"
        "#set page(paper: \"a4\")\n"
        "#show heading: set text(\n"
        "  weight: \"bold\"\n"
        ")\n"
        "#import \"@preview/foo:0.1.0\": bar\n"
        "#let alpha = 1\n"
        "= 引言 <sec:intro>\n"
        "本文研究检测方法 @wang2025 与邮箱 alice@example.com 以及网址 https://example.org/doc 。\n"
        "使用 #strong[深度模型] 与 #emph[多尺度熵] 以及 #text(fill: red)[重点内容] 和 #underline[下划线]。\n"
        "附加说明 #footnote[脚注正文] 以及公式 $x + 1 = 2$ 与价格 $100 到 $200 之间。\n"
        "#figure(image(\"a.png\"), caption: [架构图]) <fig-1>\n"
        "#table(columns: 2, [A], [B])\n"
        "- 第一条 *加粗* 与 _斜体_ 以及 `code_val` 和 snake_case_name\n"
        "+ 第二条 #cite(<wang2025>) #ref(<fig-1>)\n"
        "#bibliography(\"refs.bib\")\n"
    )
    rep = preprocess_with_report(raw, mode="paper", source_format="typst")
    assert "typst" in rep.applied
    assert "文件顶部注释" not in rep.text
    assert "多行" not in rep.text
    assert "#set" not in rep.text
    assert "#show" not in rep.text
    assert "#import" not in rep.text
    assert "#let" not in rep.text
    assert "a.png" not in rep.text
    assert "架构图" not in rep.text
    assert "refs.bib" not in rep.text
    assert "<sec:intro>" not in rep.text
    assert "@wang2025" not in rep.text
    assert "alice@example.com" in rep.text
    assert "https://" not in rep.text  # stripped by markdown bare-url stage
    assert "引言\n\n" in rep.text
    assert "深度模型" in rep.text
    assert "多尺度熵" in rep.text
    assert "重点内容" in rep.text
    assert "下划线" in rep.text
    assert "脚注正文" in rep.text
    assert "x + 1 = 2" not in rep.text
    assert "$100" in rep.text and "$200" in rep.text
    assert "加粗" in rep.text
    assert "斜体" in rep.text
    assert "code_val" in rep.text
    assert "snake_case_name" in rep.text


def test_typst_auto_detection_without_source_format() -> None:
    raw = (
        "#set text(lang: \"zh\")\n"
        "= 方法\n"
        "这是 #strong[自动识别] 的 Typst 文档。\n"
    )
    rep = preprocess_with_report(raw, mode="auto")
    assert "typst" in rep.applied
    assert "自动识别" in rep.text
    assert "#set" not in rep.text


def test_corpus_retention_stays_high_with_typst() -> None:
    samples = [
        (
            "本文针对中文科技论文的语义连贯性评估问题，设计了一套基于滑动窗口的对数概率分析流程。\n\n"
            "实验中我们对比了多种窗口长度与上下文重叠比例，结果表明：当上下文长度保持在 64 到 128 个词元时，"
            "统计量在长篇幅文本上具备良好的方差稳定性，且不会显著增加推理开销。"
        ),
        (
            "上周去了一趟西湖边散步，午后的风很凉快，岸边的柳条轻轻晃动。路上有不少游客在拍照，"
            "但我更喜欢坐在长椅上看水面上的光影变化。\n\n"
            "回到住处后，我顺手整理了几条读书笔记，觉得最近阅读节奏稍微有些快，"
            "之后应该放慢速度，仔细体会作者在细节处留下的线索。价格大约在 $30 到 $50 之间，邮箱 contact@example.com。"
        ),
        (
            "在软件工程实践中，自动化测试并不是为了追求百分之百的代码覆盖率，而是为了在重构和迭代时提供可靠反馈。\n\n"
            "当模块边界清晰、依赖注入合理时，核心业务逻辑可以在不启动外部服务的情况下快速完成验证。"
        ),
    ]
    orig = clean = 0
    for raw in samples:
        rep = preprocess_with_report(raw, mode="auto")
        assert "typst" not in rep.applied
        orig += rep.orig_chars
        clean += rep.clean_chars
    assert clean / orig >= 0.999


def test_extractors() -> None:
    # Text PDF
    pdf_bytes = _make_text_pdf(
        "This is a text-based PDF document with enough characters for extraction verification."
    )
    doc = extract_document(pdf_bytes, "paper.pdf")
    assert doc.format == "pdf"
    assert doc.pages == 1
    assert doc.recommended_mode == "paper"
    assert "extraction verification" in doc.text

    # Scanned/image-only PDF
    scanned_bytes = _make_scanned_pdf()
    with pytest.raises(ScannedPdfError):
        extract_document(scanned_bytes, "scan.pdf")

    # DOCX
    docx_bytes = _make_docx(["第一段正文内容。", "第二段正文内容。"])
    docx_doc = extract_document(docx_bytes, "report.docx")
    assert docx_doc.format == "docx"
    assert docx_doc.pages is None
    assert "第一段正文内容。" in docx_doc.text
    assert "第二段正文内容。" in docx_doc.text

    # DOC (via macOS textutil if available)
    if os.path.isfile("/usr/bin/textutil"):
        with tempfile.TemporaryDirectory() as td:
            txt_p = Path(td) / "sample.txt"
            doc_p = Path(td) / "sample.doc"
            txt_p.write_text("Legacy DOC test content 中文测试。", encoding="utf-8")
            proc = subprocess.run(
                ["/usr/bin/textutil", "-convert", "doc", "-output", str(doc_p), str(txt_p)],
                capture_output=True,
                timeout=20,
            )
            if proc.returncode == 0 and doc_p.is_file():
                doc_res = extract_document(doc_p.read_bytes(), "sample.doc")
                assert doc_res.format == "doc"
                assert "Legacy DOC test content" in doc_res.text

    # Text-based formats
    for fname, fmt, mode in [
        ("a.md", "markdown", "auto"),
        ("a.tex", "latex", "paper"),
        ("a.typ", "typst", "paper"),
        ("a.txt", "text", "auto"),
    ]:
        res = extract_document("示例内容 hello".encode("utf-8"), fname)
        assert res.format == fmt
        assert res.recommended_mode == mode
        assert "示例内容" in res.text

    # GB18030 fallback
    gb_res = extract_document("中文编码测试".encode("gb18030"), "legacy.txt")
    assert gb_res.text == "中文编码测试"

    # Unsupported extension
    with pytest.raises(DocumentExtractError):
        extract_document(b"abc", "file.xyz")


def test_segment_spans_lossless() -> None:
    text = (
        "短句。这是第一段比较长的中文句子，用于验证无损切分以及短句合并逻辑是否严格正确！\n\n"
        "Second paragraph has English. Short. And another sentence with “quotes” and (parens)?\n"
        "末尾没有标点的句子"
    )
    spans = segment_spans(text)
    assert "".join(s["text"] for s in spans) == text
    assert spans[0]["start"] == 0
    assert spans[-1]["end"] == len(text)
    for prev, cur in zip(spans, spans[1:]):
        assert prev["end"] == cur["start"]
    assert any(s["is_break"] for s in spans)


def test_analyzer_monotonicity_and_parity() -> None:
    from aigc_detect.metrics import compute_lastde

    text = (
        "第一句内容足够长，确保不会被合并并且可以独立获得平滑后的检测概率估计。"
        "第二句内容同样足够长，用于比较高LRR与低LRR下的概率变化趋势。"
    )
    chars = list(text)
    offsets = [(i, i + 1) for i in range(len(chars))]
    scored_idx = np.arange(1, len(chars), dtype=np.int64)
    n = scored_idx.size

    # Higher LRR (lower negative log-prob relative to log(rank)) -> more AI-like
    ai_lp = np.full(n, -2.2, dtype=np.float32)
    ai_rk = np.full(n, 3, dtype=np.int32)  # log(3)=1.0986 -> LRR ~ 2.00; use rank=2 -> LRR ~ 3.17
    ai_rk[:] = 2
    hu_lp = np.full(n, -2.2, dtype=np.float32)
    hu_rk = np.full(n, 4, dtype=np.int32)  # log(4)=1.3863 -> LRR ~ 1.59

    ai_res = analyze_processed_text(
        text,
        {
            "token_offsets": offsets,
            "scored_token_indices": scored_idx,
            "log_probs": ai_lp,
            "ranks": ai_rk,
        },
    )
    hu_res = analyze_processed_text(
        text,
        {
            "token_offsets": offsets,
            "scored_token_indices": scored_idx,
            "log_probs": hu_lp,
            "ranks": hu_rk,
        },
    )
    assert ai_res["summary"]["lrr"] > hu_res["summary"]["lrr"]
    assert ai_res["summary"]["log_rank"] > hu_res["summary"]["log_rank"]
    assert ai_res["summary"]["ai_probability"] > hu_res["summary"]["ai_probability"]
    assert ai_res["summary"]["high_risk_rate"] >= hu_res["summary"]["high_risk_rate"]
    assert ai_res["summary"]["verdict"] == "likely_ai"
    assert hu_res["summary"]["verdict"] == "likely_human"

    # Verify exact parity with metrics_math.hpp formulas (1-based rank, log(rank))
    expected_lrr = float(-np.mean(hu_lp) / np.mean(np.log(hu_rk.astype(np.float64))))
    expected_lr = float(-np.mean(np.log(hu_rk.astype(np.float64))))
    expected_ld = compute_lastde(hu_lp.astype(np.float64))
    assert abs(hu_res["summary"]["lrr"] - expected_lrr) < 1e-6
    assert abs(hu_res["summary"]["log_rank"] - expected_lr) < 1e-6
    assert abs(hu_res["summary"]["lastde"] - expected_ld) < 1e-6


def test_cpp_align_tokens_and_plan_chunks() -> None:
    from aigc_detect.backends.llama_cpp_scorer import utf8_byte_spans_to_char_offsets

    bin_path = Path(__file__).resolve().parents[1] / "bin" / "logit_scorer"
    if not bin_path.is_file():
        pytest.skip(f"bin/logit_scorer not built at {bin_path}")

    # Multi-byte UTF-8 alignment: BOS control token, leading space, split CJK char "你" (e4 bd a0)
    text = "你好A"
    # Verify via raw C++ align_tokens using Python-constructed valid UTF-8 pieces
    align_req = {
        "mode": "align_tokens",
        "text": "你好 world",
        "pieces": ["", " 你", "好", " world"],
        "is_control": [True, False, False, False],
    }
    proc = subprocess.run(
        [str(bin_path), "--test-synthetic"],
        input=json.dumps(align_req, ensure_ascii=False) + "\n",
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["error"] is None
    spans = out["token_byte_spans"]
    assert spans == [[0, 0], [0, 3], [3, 6], [6, 12]]
    char_offsets = utf8_byte_spans_to_char_offsets("你好 world", spans)
    assert char_offsets == [(0, 0), (0, 1), (1, 2), (2, 8)]

    # Split 3-byte char byte spans -> char offsets must both cover character 0
    split_offsets = utf8_byte_spans_to_char_offsets(text, [[0, 1], [1, 3], [3, 6], [6, 7]])
    assert split_offsets == [(0, 1), (0, 1), (1, 2), (2, 3)]

    # Sliding-window chunk plan covers every target [1, n_tokens-1] exactly once
    for n_tok, chunk_tok, ctx_tok in [(2, 320, 64), (321, 320, 64), (1000, 320, 64), (1000, 64, 32)]:
        plan_req = {
            "mode": "plan_chunks",
            "n_tokens": n_tok,
            "chunk_tokens": chunk_tok,
            "context_tokens": ctx_tok,
        }
        proc2 = subprocess.run(
            [str(bin_path), "--test-synthetic"],
            input=json.dumps(plan_req) + "\n",
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        p_out = json.loads(proc2.stdout.strip())
        assert p_out["error"] is None
        seen: list[int] = []
        for ch in p_out["chunks"]:
            assert ch["win_end"] - ch["win_start"] <= chunk_tok + ctx_tok
            assert ch["target_begin"] - ch["win_start"] <= ctx_tok
            assert ch["win_end"] == ch["target_end"] - 1
            seen.extend(range(ch["target_begin"], ch["target_end"]))
        assert seen == list(range(1, n_tok))


# ---------------------------------------------------------------------------
# FastAPI endpoint tests (via minimal ASGI caller so httpx isn't required)
# ---------------------------------------------------------------------------

def _build_multipart(
    fields: dict[str, str] | None = None,
    file_part: tuple[str, str, bytes, str] | None = None,
) -> tuple[bytes, str]:
    boundary = "----AigcTestBoundary7MA4YWxkTrZu0gW"
    chunks: list[bytes] = []
    for k, v in (fields or {}).items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        chunks.append(v.encode("utf-8") + b"\r\n")
    if file_part is not None:
        field_name, filename, content, ctype = file_part
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n".encode()
        )
        chunks.append(content + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


async def _asgi_request(
    app: Any,
    method: str,
    path: str,
    body: bytes = b"",
    content_type: str = "",
) -> tuple[int, dict[str, str], bytes]:
    headers: list[tuple[bytes, bytes]] = []
    if content_type:
        headers.append((b"content-type", content_type.encode("latin-1")))
    if body:
        headers.append((b"content-length", str(len(body)).encode("latin-1")))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 18420),
    }
    sent = False
    disconnect_event = asyncio.Event()

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect_event.wait()
        return {"type": "http.disconnect"}

    status = 0
    resp_headers: dict[str, str] = {}
    out_chunks: list[bytes] = []

    async def send(message: dict[str, Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])
            for k, v in message.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            out_chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status, resp_headers, b"".join(out_chunks)


def test_fastapi_endpoints_with_mock_scorer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIGC_MOCK_SCORER", "1")
    from aigc_detect.web import server

    async def _run_all() -> None:
        async with server.lifespan(server.app):
            # Health
            st, _, raw = await _asgi_request(server.app, "GET", "/api/health")
            assert st == 200
            h = json.loads(raw)
            assert h["status"] == "ok"
            assert h["model_state"] == "ready"
            assert h["device"] == "mock"
            assert "Qwen3.5-4B (Instruct − Base)" in h["model"]

            # Pasted text analyze
            body, ct = _build_multipart(
                fields={
                    "text": "这是一段用于测试本地检测接口的长中文文本内容，包含足够多的字数以便进行切分和打分。第二句也用来验证平滑计算与输出格式。",
                    "mode": "auto",
                    "chunk_tokens": "64",
                }
            )
            st, _, raw = await _asgi_request(server.app, "POST", "/api/analyze", body, ct)
            assert st == 200
            res = json.loads(raw)
            assert set(res.keys()) == {"document", "preprocess", "summary", "processed_text", "spans"}
            assert res["document"]["filename"] == "pasted.txt"
            assert "".join(s["text"] for s in res["spans"]) == res["processed_text"]
            assert res["summary"]["primary_metric"] == "delta_neg_fdg_norm"
            assert res["summary"]["baseline"] == "paper"
            baselines = res["summary"]["baselines"]
            from aigc_detect.analyzer import CONTRAST_METRIC_KEYS
            assert set(baselines.keys()) == set(CONTRAST_METRIC_KEYS)
            for mk in CONTRAST_METRIC_KEYS:
                assert baselines[mk]["direction"] == "higher_is_ai"
                for key in ("human_median", "ai_median", "human_cutoff", "ai_cutoff"):
                    assert isinstance(baselines[mk][key], (int, float))

            # Stream analyze
            st, hdrs, raw = await _asgi_request(server.app, "POST", "/api/analyze/stream", body, ct)
            assert st == 200
            assert "text/event-stream" in hdrs.get("content-type", "")
            sse_text = raw.decode("utf-8")
            assert "event: status" in sse_text
            assert "event: progress" in sse_text
            assert "event: result" in sse_text
            # Verify SSE payload schema matches web/src/types.ts
            parsed_events: list[tuple[str, dict[str, Any]]] = []
            for block in sse_text.strip().split("\n\n"):
                lines = block.splitlines()
                ev_name = next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("event:")), "")
                ev_data = json.loads("\n".join(ln.split(":", 1)[1].lstrip() for ln in lines if ln.startswith("data:")))
                parsed_events.append((ev_name, ev_data))
            status_ev = next(d for n, d in parsed_events if n == "status")
            assert "stage" in status_ev and "message" in status_ev
            prog_ev = next(d for n, d in parsed_events if n == "progress")
            assert "stage" in prog_ev and "chunk" in prog_ev and "total_chunks" in prog_ev

            # Empty text -> 422
            body_e, ct_e = _build_multipart(fields={"text": "   "})
            st, _, _ = await _asgi_request(server.app, "POST", "/api/analyze", body_e, ct_e)
            assert st == 422

            # Unsupported extension -> 400
            body_u, ct_u = _build_multipart(file_part=("file", "bad.xyz", b"hello", "application/octet-stream"))
            st, _, _ = await _asgi_request(server.app, "POST", "/api/analyze", body_u, ct_u)
            assert st == 400

            # Scanned PDF -> 422
            body_s, ct_s = _build_multipart(
                file_part=("file", "scan.pdf", _make_scanned_pdf(), "application/pdf")
            )
            st, _, raw_s = await _asgi_request(server.app, "POST", "/api/analyze", body_s, ct_s)
            assert st == 422
            assert "scanned" in raw_s.decode("utf-8").lower()

            # Missing input -> 400
            body_m, ct_m = _build_multipart(fields={"mode": "auto"})
            st, _, _ = await _asgi_request(server.app, "POST", "/api/analyze", body_m, ct_m)
            assert st == 400

            # Invalid chunk_tokens -> 400
            body_c, ct_c = _build_multipart(fields={"text": "测试", "chunk_tokens": "16"})
            st, _, _ = await _asgi_request(server.app, "POST", "/api/analyze", body_c, ct_c)
            assert st == 400

    asyncio.run(_run_all())


def test_model_switching_and_unavailable_states(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIGC_MOCK_SCORER", "1")
    monkeypatch.delenv("AIGC_MOCK_AVAILABLE_MODELS", raising=False)
    monkeypatch.delenv("AIGC_DEFAULT_MODEL", raising=False)
    from aigc_detect.web import server

    from aigc_detect.analyzer import CALIBRATION_TABLE

    async def _run_switch() -> None:
        async with server.lifespan(server.app):
            st, _, raw = await _asgi_request(server.app, "GET", "/api/health")
            assert st == 200
            h = json.loads(raw)
            assert h["model_id"] == "qwen3.5-4b-contrast"
            ids = [m["id"] for m in h["models"]]
            assert ids == ["qwen3.5-4b-contrast", "qwen3.5-4b", "muse-glimmer"]
            assert all(m["available"] for m in h["models"])

            # Switch to Qwen3.5-4B
            payload = json.dumps({"model_id": "qwen3.5-4b"}).encode("utf-8")
            st, _, raw = await _asgi_request(
                server.app, "POST", "/api/model/select", payload, "application/json"
            )
            assert st == 200
            h2 = json.loads(raw)
            assert h2["model_id"] == "qwen3.5-4b"
            assert h2["model_state"] == "ready"
            assert "Qwen3.5-4B" in h2["model"]

            # Analyze uses Qwen3.5-4B calibration (lastde primary)
            body, ct = _build_multipart(
                fields={
                    "text": "这是一段用于测试模型切换功能的中文学术文本内容，包含足够多的字数以便进行切分和打分。第二句也用来验证不同模型的校准参数。",
                    "mode": "auto",
                    "chunk_tokens": "64",
                }
            )
            st, _, raw = await _asgi_request(server.app, "POST", "/api/analyze", body, ct)
            assert st == 200
            res = json.loads(raw)
            assert res["summary"]["model_id"] == "qwen3.5-4b"
            assert res["summary"]["baseline"] == "paper"
            assert res["summary"]["primary_metric"] == "lastde"
            assert res["summary"]["baselines"]["lrr"]["human_median"] == pytest.approx(
                CALIBRATION_TABLE["qwen3.5-4b"]["paper"]["lrr"].human_median
            )

            # Unknown model -> 400
            bad_payload = json.dumps({"model_id": "nonexistent"}).encode("utf-8")
            st, _, _ = await _asgi_request(
                server.app, "POST", "/api/model/select", bad_payload, "application/json"
            )
            assert st == 400

    asyncio.run(_run_switch())

    # Single available model -> selecting unavailable returns 409
    monkeypatch.setenv("AIGC_MOCK_AVAILABLE_MODELS", "muse-glimmer")

    async def _run_partial() -> None:
        async with server.lifespan(server.app):
            st, _, raw = await _asgi_request(server.app, "GET", "/api/health")
            h = json.loads(raw)
            by_id = {m["id"]: m for m in h["models"]}
            assert by_id["muse-glimmer"]["available"] is True
            assert by_id["qwen3.5-4b"]["available"] is False

            payload = json.dumps({"model_id": "qwen3.5-4b"}).encode("utf-8")
            st, _, _ = await _asgi_request(
                server.app, "POST", "/api/model/select", payload, "application/json"
            )
            assert st == 409

    asyncio.run(_run_partial())

    # Zero available models -> unavailable state, analyze returns 503
    monkeypatch.setenv("AIGC_MOCK_AVAILABLE_MODELS", "")

    async def _run_none() -> None:
        async with server.lifespan(server.app):
            st, _, raw = await _asgi_request(server.app, "GET", "/api/health")
            assert st == 200
            h = json.loads(raw)
            assert h["model_state"] == "unavailable"
            assert h["model_id"] is None
            assert h["model"] is None
            assert all(not m["available"] for m in h["models"])

            body, ct = _build_multipart(fields={"text": "测试文本"})
            st, _, _ = await _asgi_request(server.app, "POST", "/api/analyze", body, ct)
            assert st == 503

    asyncio.run(_run_none())


def test_hf_scorer_score_long_matches_pass1() -> None:
    import torch
    from aigc_detect.backends.hf_transformers import HFTransformersScorer, _torch_pass1_metrics

    class _FakeTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
            del add_special_tokens
            ids = [1 + (ord(ch) % 7) for ch in text]
            out: dict[str, Any] = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
            return out

    class _FakeOut:
        def __init__(self, logits: torch.Tensor) -> None:
            self.logits = logits

    class _FakeCausalLM:
        def __init__(self, vocab: int = 12) -> None:
            self.vocab = vocab

        def __call__(self, input_ids: torch.Tensor, use_cache: bool = False):
            del use_cache
            # Shift-invariant logits depending on token id so sliding windows match full sequence
            bsz, seqlen = input_ids.shape
            logits = torch.zeros((bsz, seqlen, self.vocab), dtype=torch.float32)
            for b in range(bsz):
                for t in range(seqlen):
                    base = float(input_ids[b, t].item())
                    prev = float(input_ids[b, t - 1].item()) if t > 0 else 0.0
                    for v in range(self.vocab):
                        logits[b, t, v] = ((base * 3.0 + prev * 0.7 + v * 1.7) % 5.0) - 2.5
            return _FakeOut(logits)

    scorer = HFTransformersScorer.__new__(HFTransformersScorer)
    scorer.model = _FakeCausalLM()
    scorer.base_model = None
    scorer.tokenizer = _FakeTokenizer()
    scorer._torch = torch
    scorer.device = "cpu"
    scorer.n_ctx = 64

    text = "人工智能检测测试文本内容用于验证滑窗逻辑。"
    progress: list[tuple[int, int]] = []
    res = scorer.score_long(
        text,
        chunk_tokens=6,
        context_tokens=4,
        on_progress=lambda d, tot: progress.append((d, tot)),
    )
    assert res["n_tokens"] == len(text)
    assert res["scored_token_indices"].tolist() == list(range(1, len(text)))
    assert len(progress) == res["n_chunks"]
    assert progress[-1] == (res["n_chunks"], res["n_chunks"])

    # Compare aggregated lrr / log_rank against full-sequence _torch_pass1_metrics
    ids = scorer.tokenizer(text)["input_ids"]
    full_logits = scorer._forward_logits(scorer.model, ids)[:-1]
    targets_t = torch.tensor(ids[1:], dtype=torch.long)
    p1, _ = _torch_pass1_metrics(full_logits, targets_t, lastde_samples=0)

    lps = res["log_probs"].astype(np.float64)
    lrs = np.log(res["ranks"].astype(np.float64))
    ll = float(np.mean(lps))
    mean_lr = float(np.mean(lrs))
    assert ll == pytest.approx(p1["ll"], abs=1e-5)
    assert -mean_lr == pytest.approx(p1["log_rank"], abs=1e-5)
    assert (-ll) / max(1e-6, mean_lr) == pytest.approx(p1["lrr"], abs=1e-5)


def test_calibration_table_all_30_profiles() -> None:
    from aigc_detect.analyzer import (
        CALIBRATION_TABLE,
        CONTRAST_METRIC_KEYS,
        MODEL_METRIC_KEYS,
        VALID_BASELINES,
        get_calibration_profiles,
        resolve_calibration,
    )

    assert set(CALIBRATION_TABLE.keys()) == {"muse-glimmer", "qwen3.5-4b", "qwen3.5-4b-contrast"}
    assert VALID_BASELINES == ("general", "paper")
    count = 0
    for model_id in ("muse-glimmer", "qwen3.5-4b", "qwen3.5-4b-contrast"):
        profiles = get_calibration_profiles(model_id)
        assert set(profiles.keys()) == {"general", "paper"}
        expected_metrics = MODEL_METRIC_KEYS[model_id]
        for b in VALID_BASELINES:
            assert set(profiles[b].keys()) == set(expected_metrics)
            for m in expected_metrics:
                _, resolved_m, cal, baselines = resolve_calibration(model_id, baseline=b, metric=m)
                assert resolved_m == m
                assert len(cal.human_knots) == 13
                assert all(x <= y for x, y in zip(cal.human_knots, cal.human_knots[1:]))
                assert cal.tail_scale > 0.0
                assert cal.scale_ai > cal.scale_human
                assert cal.ai_cutoff >= cal.human_cutoff
                assert 0.0 <= cal.auroc <= 1.0
                assert "auroc" in baselines[m]
                assert "weak" in baselines[m]
                assert profiles[b][m]["human_knots"] == list(cal.human_knots)
                assert profiles[b][m]["tail_scale"] == cal.tail_scale
                count += 1
    assert count == 30

    # Removed essay baseline raises ValueError
    with pytest.raises(ValueError):
        resolve_calibration("qwen3.5-4b-contrast", baseline="essay", metric="delta_lrr")

    # Weak Qwen single general combos are flagged
    for weak_m in ("lrr", "log_rank", "neg_fdg_norm"):
        _, _, cal_w, _ = resolve_calibration("qwen3.5-4b", baseline="general", metric=weak_m)
        assert cal_w.weak is True

    # Contrast general strong metrics remain strong
    assert len(CONTRAST_METRIC_KEYS) == 8
    for strong_m in ("delta_neg_fdg_norm", "delta_lrr", "delta_log_rank", "neg_fdg_norm"):
        _, _, cal_s, _ = resolve_calibration("qwen3.5-4b-contrast", baseline="general", metric=strong_m)
        assert cal_s.weak is False

    # Requesting delta_* on single-model detectors or neg_fdg_norm on muse-glimmer raises ValueError
    with pytest.raises(ValueError):
        resolve_calibration("muse-glimmer", baseline="general", metric="delta_lrr")
    with pytest.raises(ValueError):
        resolve_calibration("muse-glimmer", baseline="general", metric="delta_neg_fdg_norm")
    with pytest.raises(ValueError):
        resolve_calibration("muse-glimmer", baseline="general", metric="neg_fdg_norm")
    with pytest.raises(ValueError):
        resolve_calibration("qwen3.5-4b", baseline="paper", metric="delta_ll")
    with pytest.raises(ValueError):
        resolve_calibration("qwen3.5-4b", baseline="paper", metric="delta_neg_fdg_norm")

    # Auto defaults match contract
    _, m_muse, _, _ = resolve_calibration("muse-glimmer", baseline="paper", metric="auto")
    _, m_qwen, _, _ = resolve_calibration("qwen3.5-4b", baseline="paper", metric="auto")
    _, m_contrast, _, _ = resolve_calibration("qwen3.5-4b-contrast", baseline="paper", metric="auto")
    assert m_muse == "lrr"
    assert m_qwen == "lastde"
    assert m_contrast == "delta_neg_fdg_norm"


def test_hf_scorer_score_long_contrast() -> None:
    import torch
    from aigc_detect.backends.hf_transformers import HFTransformersScorer, _torch_pass1_metrics

    prefix_tokens = [10, 11, 12]

    class _FakeChatTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            del tokenize, add_generation_prompt, enable_thinking
            return f"<chat>{messages[0]['content']}</chat>"

        def __call__(
            self,
            text: str,
            add_special_tokens: bool = False,
            return_offsets_mapping: bool = False,
        ) -> dict[str, Any]:
            del add_special_tokens
            if text.startswith("<chat>"):
                return {"input_ids": list(prefix_tokens)}
            ids = [1 + (ord(ch) % 7) for ch in text]
            out: dict[str, Any] = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
            return out

    class _FakeOut:
        def __init__(self, logits: torch.Tensor) -> None:
            self.logits = logits

    class _FakeCausalLM:
        def __init__(self, bias: float, vocab: int = 14) -> None:
            self.bias = bias
            self.vocab = vocab

        def __call__(self, input_ids: torch.Tensor, use_cache: bool = False):
            del use_cache
            bsz, seqlen = input_ids.shape
            logits = torch.zeros((bsz, seqlen, self.vocab), dtype=torch.float32)
            for b in range(bsz):
                for t in range(seqlen):
                    base = float(input_ids[b, t].item())
                    prev = float(input_ids[b, t - 1].item()) if t > 0 else 0.0
                    for v in range(self.vocab):
                        logits[b, t, v] = ((base * 2.5 + prev * 0.6 + v * 1.3 + self.bias) % 5.0) - 2.5
            return _FakeOut(logits)

    scorer = HFTransformersScorer.__new__(HFTransformersScorer)
    scorer.model = _FakeCausalLM(bias=0.4)
    scorer.base_model = _FakeCausalLM(bias=0.0)
    scorer.tokenizer = _FakeChatTokenizer()
    scorer._torch = torch
    scorer.device = "cpu"
    scorer.n_ctx = 64

    text = "人工智能对比检测测试文本内容。"
    progress: list[tuple[int, int]] = []
    res = scorer.score_long_contrast(
        text,
        chunk_tokens=6,
        context_tokens=4,
        prompt_genre="paper",
        on_progress=lambda d, tot: progress.append((d, tot)),
    )
    assert res["prompt_genre"] == "paper"
    assert res["n_tokens"] == len(text)
    assert res["scored_token_indices"].tolist() == list(range(1, len(text)))
    assert res["base_log_probs"].shape == res["log_probs"].shape
    assert res["base_ranks"].shape == res["ranks"].shape
    assert len(progress) == 2 * res["n_chunks"]
    assert progress[0] == (1, 2 * res["n_chunks"])
    assert progress[-1] == (2 * res["n_chunks"], 2 * res["n_chunks"])

    # Verify Pass 1 (Instruct) matches full prefixed sequence and Pass 2 (Base) matches unprompted sequence
    ids = scorer.tokenizer(text)["input_ids"]
    p_len = len(prefix_tokens)
    inst_full = scorer._forward_logits(scorer.model, prefix_tokens + ids)[p_len : p_len + len(ids) - 1]
    base_full = scorer._forward_logits(scorer.base_model, ids)[:-1]
    targets_t = torch.tensor(ids[1:], dtype=torch.long)
    p1_inst, _ = _torch_pass1_metrics(inst_full, targets_t, lastde_samples=0)
    p1_base, _ = _torch_pass1_metrics(base_full, targets_t, lastde_samples=0)

    inst_lps = res["log_probs"].astype(np.float64)
    inst_lrs = np.log(res["ranks"].astype(np.float64))
    base_lps = res["base_log_probs"].astype(np.float64)
    base_lrs = np.log(res["base_ranks"].astype(np.float64))

    inst_lrr = float(-np.mean(inst_lps) / max(1e-6, np.mean(inst_lrs)))
    base_lrr = float(-np.mean(base_lps) / max(1e-6, np.mean(base_lrs)))
    assert inst_lrr == pytest.approx(p1_inst["lrr"], abs=1e-5)
    assert base_lrr == pytest.approx(p1_base["lrr"], abs=1e-5)

    # Verify analyzer computes delta_lrr == inst_lrr - base_lrr and delta_neg_fdg_norm
    analyzed = analyze_processed_text(
        text,
        res,
        model_id="qwen3.5-4b-contrast",
        model_name="Qwen3.5-4B (Instruct − Base)",
        baseline="paper",
        metric="auto",
    )
    assert analyzed["summary"]["primary_metric"] == "delta_neg_fdg_norm"
    assert analyzed["summary"]["delta_lrr"] == pytest.approx(inst_lrr - base_lrr, abs=1e-5)
    assert analyzed["summary"]["delta_neg_fdg_norm"] is not None
    # Verify exact doc-level delta_neg_fdg_norm = inst_neg_fdg_norm - base_neg_fdg_norm
    inst_mus = res["mus"].astype(np.float64)
    inst_vars = np.maximum(res["vars"].astype(np.float64), 0.0)
    base_mus = res["base_mus"].astype(np.float64)
    base_vars = np.maximum(res["base_vars"].astype(np.float64), 0.0)
    n_sc = float(inst_lps.size)
    exp_inst_fdg = float(-np.sum(inst_lps - inst_mus) / np.sqrt(n_sc * np.sum(inst_vars) + 1e-12))
    exp_base_fdg = float(-np.sum(base_lps - base_mus) / np.sqrt(n_sc * np.sum(base_vars) + 1e-12))
    assert analyzed["summary"]["neg_fdg_norm"] == pytest.approx(exp_inst_fdg, abs=1e-5)
    assert analyzed["summary"]["delta_neg_fdg_norm"] == pytest.approx(
        exp_inst_fdg - exp_base_fdg, abs=1e-5
    )
    prose_spans = [sp for sp in analyzed["spans"] if not sp["is_break"]]
    assert prose_spans
    for sp in prose_spans:
        assert sp["delta_neg_fdg_norm"] is not None
        assert sp["delta_neg_fdg_norm_raw"] is not None
        assert sp["neg_fdg_norm"] is not None
        assert sp["neg_fdg_norm_raw"] is not None


def test_contrast_api_and_400_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIGC_MOCK_SCORER", "1")
    monkeypatch.delenv("AIGC_MOCK_AVAILABLE_MODELS", raising=False)
    monkeypatch.delenv("AIGC_DEFAULT_MODEL", raising=False)
    from aigc_detect.analyzer import CONTRAST_METRIC_KEYS
    from aigc_detect.web import server

    async def _run() -> None:
        async with server.lifespan(server.app):
            text_val = "这是一段用于测试对比检测接口和流式事件输出的中文学术文本内容。" * 3

            # Default startup model is already qwen3.5-4b-contrast
            st_h, _, raw_h = await _asgi_request(server.app, "GET", "/api/health")
            assert st_h == 200
            h0 = json.loads(raw_h)
            assert h0["model_id"] == "qwen3.5-4b-contrast"
            by_id0 = {m["id"]: m for m in h0["models"]}
            assert "delta_lrr" in by_id0["qwen3.5-4b-contrast"]["available_metrics"]
            assert "neg_fdg_norm" in by_id0["qwen3.5-4b-contrast"]["available_metrics"]

            # Switch to muse-glimmer and verify delta_lrr / neg_fdg_norm -> HTTP 400
            st_muse, _, _ = await _asgi_request(
                server.app,
                "POST",
                "/api/model/select",
                json.dumps({"model_id": "muse-glimmer"}).encode("utf-8"),
                "application/json",
            )
            assert st_muse == 200
            for forbidden_metric in ("delta_lrr", "neg_fdg_norm"):
                b_bad, c_bad = _build_multipart(fields={"text": text_val, "metric": forbidden_metric})
                st_bad, _, _ = await _asgi_request(server.app, "POST", "/api/analyze", b_bad, c_bad)
                assert st_bad == 400

            # Switch back to qwen3.5-4b-contrast
            st_sel, _, raw_sel = await _asgi_request(
                server.app,
                "POST",
                "/api/model/select",
                json.dumps({"model_id": "qwen3.5-4b-contrast"}).encode("utf-8"),
                "application/json",
            )
            assert st_sel == 200
            h = json.loads(raw_sel)
            assert h["model_id"] == "qwen3.5-4b-contrast"
            by_id = {m["id"]: m for m in h["models"]}
            assert "delta_lrr" in by_id["qwen3.5-4b-contrast"]["available_metrics"]

            # Analyze returns contrast metrics & prompt_genre
            b_ok, c_ok = _build_multipart(
                fields={"text": text_val, "mode": "paper", "baseline": "paper", "chunk_tokens": "64"}
            )
            st_ok, _, raw_ok = await _asgi_request(server.app, "POST", "/api/analyze", b_ok, c_ok)
            assert st_ok == 200
            res = json.loads(raw_ok)
            assert res["document"]["prompt_genre"] == "paper"
            assert res["summary"]["model_id"] == "qwen3.5-4b-contrast"
            assert res["summary"]["baseline"] == "paper"
            assert res["summary"]["primary_metric"] == "delta_neg_fdg_norm"
            assert res["summary"]["delta_neg_fdg_norm"] is not None
            assert res["summary"]["neg_fdg_norm"] is not None
            assert res["summary"]["delta_lrr"] is not None
            assert res["summary"]["delta_log_rank"] is not None
            assert res["summary"]["delta_ll"] is not None
            assert set(res["summary"]["available_metrics"]) == set(CONTRAST_METRIC_KEYS)

            # Stream emits 2 * n_chunks progress updates
            st_sse, _, raw_sse = await _asgi_request(
                server.app, "POST", "/api/analyze/stream", b_ok, c_ok
            )
            assert st_sse == 200
            sse_blocks = raw_sse.decode("utf-8").strip().split("\n\n")
            prog_events = [
                json.loads(
                    "\n".join(ln.split(":", 1)[1].lstrip() for ln in blk.splitlines() if ln.startswith("data:"))
                )
                for blk in sse_blocks
                if any(ln.strip() == "event: progress" for ln in blk.splitlines())
            ]
            n_chunks = res["document"]["n_chunks"]
            assert len(prog_events) == 2 * n_chunks
            assert prog_events[-1]["chunk"] == 2 * n_chunks
            assert prog_events[-1]["total_chunks"] == 2 * n_chunks

    asyncio.run(_run())


def test_preprocess_cover_metadata_stripping_and_prose_guard() -> None:
    raw = (
        "本 科 课 程 论 文\n"
        "课程名称 军事理论\n"
        "姓名与学号 黄崇祺\u30003260104086\n"
        "年级与专业 2026 级 混合班\n"
        "所在学院 竺可桢学院\n"
        "所在班级 混合 2606 班\n"
        "指导教师：张三 职称：教授\n"
        "论文题目：新时代国防建设研究\n"
        "\n"
        "专业人才的培养离不开系统化的军事理论教育，这是高校育人的重要环节。\n"
        "学院近年来持续推进课程改革，取得了显著的教学成效。\n"
    )
    rep_paper = preprocess_with_report(raw, mode="paper")
    for dropped in ("本 科 课 程 论 文", "课程名称", "黄崇祺", "3260104086", "竺可桢学院", "指导教师", "论文题目"):
        assert dropped not in rep_paper.text, f"Expected dropped: {dropped!r} in {rep_paper.text!r}"
    assert "专业人才的培养离不开系统化的军事理论教育" in rep_paper.text
    assert "学院近年来持续推进课程改革" in rep_paper.text

    # Also active in auto mode
    rep_auto = preprocess_with_report(raw, mode="auto")
    assert "3260104086" not in rep_auto.text
    assert "专业人才的培养离不开系统化的军事理论教育" in rep_auto.text

    # Disabled in essay and off modes
    rep_essay = preprocess_with_report(raw, mode="essay")
    assert "黄崇祺" in rep_essay.text
    rep_off = preprocess_with_report(raw, mode="off")
    assert "本 科 课 程 论 文" in rep_off.text


def test_api_params_sse_order_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIGC_MOCK_SCORER", "1")
    monkeypatch.delenv("AIGC_MOCK_AVAILABLE_MODELS", raising=False)
    monkeypatch.delenv("AIGC_DEFAULT_MODEL", raising=False)
    from aigc_detect.web import server

    async def _run() -> None:
        async with server.lifespan(server.app):
            text_val = "这是一段用于测试领域基线与滑窗参数以及事件顺序的中文学术文本内容，包含足够多的字符。" * 4
            body, ct = _build_multipart(
                fields={
                    "text": text_val,
                    "mode": "paper",
                    "baseline": "paper",
                    "metric": "lastde",
                    "chunk_tokens": "64",
                    "context_tokens": "128",
                }
            )
            st, _, raw = await _asgi_request(server.app, "POST", "/api/analyze", body, ct)
            assert st == 200
            res = json.loads(raw)
            assert res["document"]["chunk_tokens"] == 64
            assert res["document"]["context_tokens"] == 128
            assert res["summary"]["baseline"] == "paper"
            assert res["summary"]["metric"] == "lastde"
            assert res["summary"]["primary_metric"] == "lastde"
            assert set(res["summary"]["calibration_profiles"].keys()) == {"general", "paper"}

            # Verify SSE event order: status:preprocessing -> status:scoring -> progress -> status:analyzing -> result
            st, _, raw = await _asgi_request(server.app, "POST", "/api/analyze/stream", body, ct)
            assert st == 200
            events: list[tuple[str, dict[str, Any]]] = []
            for block in raw.decode("utf-8").strip().split("\n\n"):
                lines = block.splitlines()
                ev_name = next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("event:")), "")
                ev_data = json.loads("\n".join(ln.split(":", 1)[1].lstrip() for ln in lines if ln.startswith("data:")))
                events.append((ev_name, ev_data))
            seq = [f"{n}:{d['stage']}" if n == "status" else n for n, d in events]
            idx_pre = seq.index("status:preprocessing")
            idx_scr = seq.index("status:scoring")
            idx_prg = seq.index("progress")
            idx_ana = seq.index("status:analyzing")
            idx_res = seq.index("result")
            assert idx_pre < idx_scr < idx_prg < idx_ana < idx_res

            # Validation errors -> HTTP 400
            invalid_cases = [
                {"text": "测试", "baseline": "blog"},
                {"text": "测试", "baseline": "essay"},
                {"text": "测试", "metric": "binoculars"},
                {"text": "测试", "chunk_tokens": "1600"},
                {"text": "测试", "context_tokens": "1200"},
                {"text": "测试", "chunk_tokens": "1536", "context_tokens": "512"},
                {"text": "测试", "context_tokens": "-1"},
            ]
            for fields in invalid_cases:
                b, c = _build_multipart(fields=fields)
                s_code, _, _ = await _asgi_request(server.app, "POST", "/api/analyze", b, c)
                assert s_code == 400, f"Expected 400 for {fields}, got {s_code}"

            # Boundary chunk_tokens=1024, context_tokens=512 (sum=1536 <= 2000) succeeds
            b_ok, c_ok = _build_multipart(
                fields={"text": text_val, "chunk_tokens": "1024", "context_tokens": "512"}
            )
            s_ok, _, _ = await _asgi_request(server.app, "POST", "/api/analyze", b_ok, c_ok)
            assert s_ok == 200

            # Weak Qwen general+lrr handles uncalibrated weak metrics cleanly without crashing
            await _asgi_request(
                server.app, "POST", "/api/model/select",
                json.dumps({"model_id": "qwen3.5-4b"}).encode("utf-8"),
                "application/json",
            )
            b_w, c_w = _build_multipart(
                fields={"text": text_val, "baseline": "general", "metric": "lrr"}
            )
            sw, _, raw_w = await _asgi_request(server.app, "POST", "/api/analyze", b_w, c_w)
            assert sw == 200
            rw = json.loads(raw_w)
            assert rw["summary"]["baselines"]["lrr"]["weak"] is True
            assert rw["summary"]["ai_probability"] is None
            assert rw["summary"]["high_risk_rate"] is None
            assert rw["summary"]["verdict"] == "low_separation"

    asyncio.run(_run())


def test_cpp_plan_chunks_large_window() -> None:
    bin_path = Path(__file__).resolve().parents[1] / "bin" / "logit_scorer"
    if not bin_path.is_file():
        pytest.skip(f"bin/logit_scorer not built at {bin_path}")
    plan_req = {
        "mode": "plan_chunks",
        "n_tokens": 5000,
        "chunk_tokens": 1024,
        "context_tokens": 512,
    }
    proc = subprocess.run(
        [str(bin_path), "--test-synthetic"],
        input=json.dumps(plan_req) + "\n",
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["error"] is None
    assert out["n_chunks"] == 5
    seen: list[int] = []
    for ch in out["chunks"]:
        assert ch["win_end"] - ch["win_start"] <= 1024 + 512
        assert ch["target_begin"] - ch["win_start"] <= 512
        assert ch["win_end"] == ch["target_end"] - 1
        seen.extend(range(ch["target_begin"], ch["target_end"]))
    assert seen == list(range(1, 5000))


def test_stream_preprocessing_first_dedup_and_extract_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AIGC_MOCK_SCORER", "1")
    monkeypatch.delenv("AIGC_MOCK_AVAILABLE_MODELS", raising=False)
    monkeypatch.delenv("AIGC_DEFAULT_MODEL", raising=False)
    from aigc_detect.web import server

    def _parse_sse(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
        events: list[tuple[str, dict[str, Any]]] = []
        for block in raw.decode("utf-8").strip().split("\n\n"):
            if not block.strip():
                continue
            lines = block.splitlines()
            ev_name = next(
                (ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("event:")),
                "",
            )
            ev_data = json.loads(
                "\n".join(ln.split(":", 1)[1].lstrip() for ln in lines if ln.startswith("data:"))
            )
            events.append((ev_name, ev_data))
        return events

    async def _run() -> None:
        async with server.lifespan(server.app):
            # Missing input still returns synchronous HTTP 400
            b_missing, c_missing = _build_multipart(fields={"mode": "auto"})
            st_m, _, _ = await _asgi_request(
                server.app, "POST", "/api/analyze/stream", b_missing, c_missing
            )
            assert st_m == 400

            # Valid text emits single status:preprocessing first before scoring/progress/analyzing/result
            text_val = "这是一段用于测试流式预处理状态顺序与去重的中文学术文本内容。" * 4
            body, ct = _build_multipart(
                fields={"text": text_val, "mode": "paper", "chunk_tokens": "64"}
            )
            st, hdrs, raw = await _asgi_request(
                server.app, "POST", "/api/analyze/stream", body, ct
            )
            assert st == 200
            assert "text/event-stream" in hdrs.get("content-type", "")
            events = _parse_sse(raw)
            seq = [f"{n}:{d['stage']}" if n == "status" else n for n, d in events]
            assert seq[0] == "status:preprocessing"
            assert seq.count("status:preprocessing") == 1
            idx_scr = seq.index("status:scoring")
            idx_prg = seq.index("progress")
            idx_ana = seq.index("status:analyzing")
            idx_res = seq.index("result")
            assert 0 < idx_scr < idx_prg < idx_ana < idx_res

            # Extraction failure (empty text) emits status:preprocessing then SSE error (422)
            b_empty, c_empty = _build_multipart(fields={"text": "   "})
            st_e, _, raw_e = await _asgi_request(
                server.app, "POST", "/api/analyze/stream", b_empty, c_empty
            )
            assert st_e == 200
            ev_empty = _parse_sse(raw_e)
            assert ev_empty[0][0] == "status" and ev_empty[0][1]["stage"] == "preprocessing"
            assert ev_empty[-1][0] == "error"
            assert ev_empty[-1][1]["status"] == 422

            # Extraction failure (unsupported extension) emits status:preprocessing then SSE error (400)
            b_ext, c_ext = _build_multipart(
                file_part=("file", "bad.xyz", b"hello", "application/octet-stream")
            )
            st_u, _, raw_u = await _asgi_request(
                server.app, "POST", "/api/analyze/stream", b_ext, c_ext
            )
            assert st_u == 200
            ev_ext = _parse_sse(raw_u)
            assert ev_ext[0][0] == "status" and ev_ext[0][1]["stage"] == "preprocessing"
            assert ev_ext[-1][0] == "error"
            assert ev_ext[-1][1]["status"] == 400

    asyncio.run(_run())
