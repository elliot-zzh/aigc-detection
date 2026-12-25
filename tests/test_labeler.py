"""Tests for the standalone human-labeling backend (segmentation + FastAPI API)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aigc_detect.labeler.segment import segment_document
from aigc_detect.labeler.server import SCHEMA_VERSION, app, make_safe_doc_id


def _assert_lossless(processed_text: str, paragraphs: list[dict]) -> None:
    for p_idx, para in enumerate(paragraphs):
        assert para["index"] == p_idx
        assert processed_text[para["start"] : para["end"]] == para["text"]
        for s_idx, sub in enumerate(para["sub_sentences"]):
            assert sub["index"] == s_idx
            assert processed_text[sub["start"] : sub["end"]] == sub["text"]
            assert sub["start"] >= para["start"]
            assert sub["end"] <= para["end"]


# ---------------------------------------------------------------------------
# Segmentation tests
# ---------------------------------------------------------------------------


def test_segment_chinese_lossless_and_quotes():
    text = (
        "研究表明，在1,000个样本中，模型表现出较高的稳定性；"
        "他说：“这种方法很好。”随后又补充了一句！\n\n"
        "第二段包含时间12:30以及链接https://example.com:8080/a,b?x=1:2，请不要拆开。"
    )
    paras = segment_document(text)
    assert len(paras) == 2
    _assert_lossless(text, paras)

    p0_subs = [s["text"] for s in paras[0]["sub_sentences"]]
    assert p0_subs[0] == "研究表明，"
    assert p0_subs[1] == "在1,000个样本中，"
    assert p0_subs[2] == "模型表现出较高的稳定性；"
    # Colon keeps split before quote; closing quote attaches to the quoted sentence!
    assert p0_subs[3] == "他说："
    assert p0_subs[4] == "“这种方法很好。”"
    assert p0_subs[5] == "随后又补充了一句！"

    p1_subs = [s["text"] for s in paras[1]["sub_sentences"]]
    assert len(p1_subs) == 2
    assert p1_subs[0] == "第二段包含时间12:30以及链接https://example.com:8080/a,b?x=1:2，"
    assert p1_subs[1] == "请不要拆开。"


def test_segment_english_numbers_times_urls_and_brackets():
    text = (
        "In 2026, revenue reached 1,250,000 dollars; by 12:45 p.m., "
        "the report (see https://example.org/docs?a=1,2:3) stated \"done,\" "
        "and everyone agreed!\n"
        "Wait... yes? No!"
    )
    paras = segment_document(text)
    assert len(paras) == 2
    _assert_lossless(text, paras)

    p0_subs = [s["text"] for s in paras[0]["sub_sentences"]]
    assert p0_subs[0] == "In 2026,"
    assert p0_subs[1] == "revenue reached 1,250,000 dollars;"
    assert p0_subs[2] == "by 12:45 p.m.,"
    assert "https://example.org/docs?a=1,2:3" in p0_subs[3]
    assert p0_subs[3].endswith('"done,"')
    assert p0_subs[4] == "and everyone agreed!"

    p1_subs = [s["text"] for s in paras[1]["sub_sentences"]]
    assert p1_subs == ["Wait... yes?", "No!"]


def test_segment_merges_punctuation_only_fragments():
    text = "第一句，……，第二句；！！第三句。"
    paras = segment_document(text)
    assert len(paras) == 1
    _assert_lossless(text, paras)

    subs = [s["text"] for s in paras[0]["sub_sentences"]]
    # Punctuation-only chunks "……，" and "！！" must be merged into previous clauses.
    assert subs == ["第一句，……，", "第二句；！！", "第三句。"]


# ---------------------------------------------------------------------------
# FastAPI endpoint tests
# ---------------------------------------------------------------------------


def test_config_endpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "outputs"
    monkeypatch.setenv("LABELER_INPUT_DIR", str(in_dir))
    monkeypatch.setenv("LABELER_OUTPUT_DIR", str(out_dir))

    client = TestClient(app)
    res = client.get("/api/labeler/config")
    assert res.status_code == 200
    data = res.json()
    assert data["input_dir"] == str(in_dir)
    assert data["output_dir"] == str(out_dir)
    for ext in (".pdf", ".doc", ".docx", ".md", ".markdown", ".tex", ".latex", ".typ", ".txt"):
        assert ext in data["supported_extensions"]


def test_preprocess_upload_and_paste():
    client = TestClient(app)

    # 1. File upload (multipart/form-data)
    content = "# 标题\n\n人工智能发展迅速，在1,000项评测中表现出色。\n".encode("utf-8")
    res = client.post(
        "/api/labeler/preprocess",
        files={"file": ("sample.md", content, "text/markdown")},
        data={"mode": "auto", "relative_path": "sub/sample.md"},
    )
    assert res.status_code == 200
    doc = res.json()
    assert doc["schema"] == SCHEMA_VERSION
    assert doc["filename"] == "sample.md"
    assert doc["relative_path"] == "sub/sample.md"
    assert doc["format"] == "markdown"
    assert doc["doc_id"] == make_safe_doc_id("sub/sample.md")
    _assert_lossless(doc["processed_text"], doc["paragraphs"])

    # 2. Pasted text (form-data)
    res2 = client.post(
        "/api/labeler/preprocess",
        data={"text": "First clause, second clause.", "filename": "note.txt", "mode": "essay"},
    )
    assert res2.status_code == 200
    doc2 = res2.json()
    assert doc2["preprocess"]["mode"] == "essay"
    assert doc2["filename"] == "note.txt"
    _assert_lossless(doc2["processed_text"], doc2["paragraphs"])

    # 3. Pasted text (JSON)
    res3 = client.post(
        "/api/labeler/preprocess",
        json={"text": "你好，世界。", "filename": "cn.txt", "mode": "off"},
    )
    assert res3.status_code == 200
    doc3 = res3.json()
    assert doc3["preprocess"]["mode"] == "off"
    assert doc3["paragraphs"][0]["sub_sentences"][0]["text"] == "你好，"
    assert doc3["paragraphs"][0]["sub_sentences"][1]["text"] == "世界。"


def test_directory_workflow_scan_load_save_export(tmp_path: Path):
    in_dir = tmp_path / "texts"
    out_dir = tmp_path / "labels"
    in_dir.mkdir()
    (in_dir / "nested").mkdir()
    (in_dir / ".hidden_dir").mkdir()

    (in_dir / "a.txt").write_text("第一句，第二句。\n\n第二段内容。", encoding="utf-8")
    (in_dir / "nested" / "b.md").write_text("Hello world, this is a test!", encoding="utf-8")
    # Unsupported and hidden files must be skipped.
    (in_dir / "ignored.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (in_dir / ".secret.txt").write_text("should be ignored", encoding="utf-8")
    (in_dir / ".hidden_dir" / "c.txt").write_text("should be ignored", encoding="utf-8")

    client = TestClient(app)

    # Initial scan
    scan1 = client.post(
        "/api/labeler/directory/scan",
        json={"input_dir": str(in_dir), "output_dir": str(out_dir), "mode": "auto"},
    )
    assert scan1.status_code == 200
    body = scan1.json()
    assert body["summary"] == {"total": 2, "done": 0, "in_progress": 0, "unlabeled": 2}
    rel_paths = [f["relative_path"] for f in body["files"]]
    assert rel_paths == ["a.txt", "nested/b.md"]

    # Load a.txt
    load_a = client.post(
        "/api/labeler/directory/load",
        json={
            "input_dir": str(in_dir),
            "relative_path": "a.txt",
            "output_dir": str(out_dir),
            "mode": "auto",
        },
    )
    assert load_a.status_code == 200
    doc_a = load_a.json()["document"]
    assert load_a.json()["loaded_existing"] is False
    assert load_a.json()["text_mismatch_warning"] is False

    # Partially label a.txt (mark paragraph 0 and its clauses)
    doc_a["annotator"] = "alice"
    doc_a["paragraphs"][0]["score"] = 8
    doc_a["paragraphs"][0]["note"] = "slightly templated"
    doc_a["paragraphs"][0]["sub_sentences"][0]["score"] = 4
    doc_a["paragraphs"][0]["sub_sentences"][1]["score"] = 5

    save_a = client.post(
        "/api/labeler/directory/save",
        json={"output_dir": str(out_dir), "record": doc_a},
    )
    assert save_a.status_code == 200
    assert save_a.json()["summary"]["status"] == "in_progress"
    saved_file = Path(save_a.json()["path"])
    assert saved_file.is_file()
    assert json.loads(saved_file.read_text(encoding="utf-8"))["schema"] == SCHEMA_VERSION

    # Reload a.txt -> merges saved labels
    reload_a = client.post(
        "/api/labeler/directory/load",
        json={
            "input_dir": str(in_dir),
            "relative_path": "a.txt",
            "output_dir": str(out_dir),
            "mode": "auto",
        },
    )
    assert reload_a.status_code == 200
    assert reload_a.json()["loaded_existing"] is True
    assert reload_a.json()["document"]["paragraphs"][0]["score"] == 8
    assert reload_a.json()["document"]["paragraphs"][0]["note"] == "slightly templated"
    assert reload_a.json()["document"]["paragraphs"][0]["sub_sentences"][1]["score"] == 5

    # Load and finish nested/b.md
    load_b = client.post(
        "/api/labeler/directory/load",
        json={
            "input_dir": str(in_dir),
            "relative_path": "nested/b.md",
            "output_dir": str(out_dir),
            "mode": "auto",
        },
    )
    doc_b = load_b.json()["document"]
    doc_b["paragraphs"][0]["score"] = 1
    for sub in doc_b["paragraphs"][0]["sub_sentences"]:
        sub["score"] = 0
    save_b = client.post(
        "/api/labeler/directory/save",
        json={"output_dir": str(out_dir), "record": doc_b},
    )
    assert save_b.status_code == 200
    assert save_b.json()["summary"]["status"] == "done"

    # Rescan shows accurate progress
    scan2 = client.post(
        "/api/labeler/directory/scan",
        json={"input_dir": str(in_dir), "output_dir": str(out_dir), "mode": "auto"},
    )
    assert scan2.json()["summary"] == {"total": 2, "done": 1, "in_progress": 1, "unlabeled": 0}

    # Export combined bundle via POST and GET
    exp_post = client.post(
        "/api/labeler/directory/export",
        json={"output_dir": str(out_dir)},
    )
    assert exp_post.status_code == 200
    bundle = exp_post.json()
    assert bundle["schema"] == SCHEMA_VERSION
    assert bundle["document_count"] == 2
    assert bundle["annotator"] == "alice"
    assert bundle["summary"]["done_documents"] == 1
    assert bundle["summary"]["in_progress_documents"] == 1
    assert [d["relative_path"] for d in bundle["documents"]] == ["a.txt", "nested/b.md"]

    exp_get = client.get("/api/labeler/directory/export", params={"output_dir": str(out_dir)})
    assert exp_get.status_code == 200
    assert exp_get.json()["document_count"] == 2

    # Text mismatch warning when source file changes
    (in_dir / "a.txt").write_text("Completely changed content.", encoding="utf-8")
    reload_changed = client.post(
        "/api/labeler/directory/load",
        json={
            "input_dir": str(in_dir),
            "relative_path": "a.txt",
            "output_dir": str(out_dir),
            "mode": "auto",
        },
    )
    assert reload_changed.status_code == 200
    assert reload_changed.json()["loaded_existing"] is False
    assert reload_changed.json()["text_mismatch_warning"] is True
    assert reload_changed.json()["warning"]


def test_path_traversal_and_validation_rejected(tmp_path: Path):
    in_dir = tmp_path / "texts"
    out_dir = tmp_path / "labels"
    in_dir.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top secret", encoding="utf-8")

    client = TestClient(app)

    # Traversal via ../
    r1 = client.post(
        "/api/labeler/directory/load",
        json={
            "input_dir": str(in_dir),
            "relative_path": "../secret.txt",
            "output_dir": str(out_dir),
        },
    )
    assert r1.status_code == 400

    # Absolute path
    r2 = client.post(
        "/api/labeler/directory/load",
        json={
            "input_dir": str(in_dir),
            "relative_path": str(outside),
            "output_dir": str(out_dir),
        },
    )
    assert r2.status_code == 400

    # Invalid doc_id traversal on save
    r3 = client.post(
        "/api/labeler/directory/save",
        json={
            "output_dir": str(out_dir),
            "record": {
                "doc_id": "../escape",
                "filename": "x.txt",
                "processed_text": "hi",
                "paragraphs": [],
            },
        },
    )
    assert r3.status_code == 400

    # Out-of-range paragraph score
    r4 = client.post(
        "/api/labeler/directory/save",
        json={
            "output_dir": str(out_dir),
            "record": {
                "doc_id": "ok_doc",
                "filename": "x.txt",
                "processed_text": "hi",
                "paragraphs": [{"index": 0, "start": 0, "end": 2, "text": "hi", "score": 11, "sub_sentences": []}],
            },
        },
    )
    assert r4.status_code == 400

    # Out-of-range sub-sentence score
    r5 = client.post(
        "/api/labeler/directory/save",
        json={
            "output_dir": str(out_dir),
            "record": {
                "doc_id": "ok_doc",
                "filename": "x.txt",
                "processed_text": "hi",
                "paragraphs": [
                    {
                        "index": 0,
                        "start": 0,
                        "end": 2,
                        "text": "hi",
                        "score": 5,
                        "sub_sentences": [{"index": 0, "start": 0, "end": 2, "text": "hi", "score": 6}],
                    }
                ],
            },
        },
    )
    assert r5.status_code == 400
