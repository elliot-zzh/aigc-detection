"""Offline CPU smoke tests for modern encoders (ModernBERT) & LLM2Vec (Qwen3) `finetune/`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from finetune.config import (
    BACKBONE_PRESETS,
    DEFAULT_BACKBONE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_PAPER_PROMPT,
    DEFAULT_STRIDE,
    LossConfig,
    ModelConfig,
    PromptConfig,
    TrainConfig,
    build_preset_config,
)
from finetune.dataset import (
    DualSignalDataset,
    PaperRecord,
    SpanLabel,
    build_doc_balanced_weights,
    chunk_token_sequence,
    load_human_labels,
    load_manifest_records,
    lomo_doc_split,
    project_spans_to_tokens,
    standardize_teacher_splits,
    stratified_doc_split,
)
from finetune.estimate_cost import BACKBONES, CORPORA, GPUS, compute_estimate
from finetune.eval_model import (
    build_arg_parser as build_eval_arg_parser,
    evaluate_labeled_records,
    evaluate_paraphrase_pairs,
    load_checkpoint_and_tokenizer,
    parse_lengths,
)
from finetune.export_onnx import (
    is_onnx_available,
    load_detector_for_export,
    write_webgpu_config,
)
from finetune.extract_teacher import build_arg_parser as build_teacher_arg_parser
from finetune.model import (
    DualSignalDetector,
    MaskedAttentionPool,
    compute_multitask_loss,
    detect_backbone_type,
)
from finetune.smoke_test import (
    TinyCharTokenizer,
    _make_tiny_modernbert,
    build_synthetic_fixture,
    run_bidirectionality_proof,
    run_long_context_chunk_smoke,
    run_mntp_smoke,
    run_smoke_mode,
)
from finetune.train import (
    _apply_split_file,
    build_arg_parser as build_train_arg_parser,
    train as run_train,
)


@pytest.mark.parametrize(
    ("backbone", "prompt_mode"),
    [
        ("modernbert", "off"),
        ("modernbert", "paper"),
        ("qwen3-llm2vec", "paper"),
    ],
)
def test_dual_signal_smoke_batch(backbone: str, prompt_mode: str) -> None:
    res = run_smoke_mode(prompt_mode, backbone=backbone, attempt_onnx=is_onnx_available())
    assert res["track"] == backbone
    assert res["prompt_mode"] == prompt_mode
    assert res["doc_logit_shape"] == [2]
    assert res["token_logits_shape"] == res["batch_shape"]
    if prompt_mode == "paper":
        assert res["prefix_tokens"] > 0
    else:
        assert res["prefix_tokens"] == 0
    assert res["has_teacher"] is True
    assert res["has_human"] is True
    assert res["grad_norm_sum"] > 0.0
    assert res["weight_delta_max"]["doc_head"] > 0.0
    assert res["weight_delta_max"]["token_head"] > 0.0
    assert res["weight_delta_max"]["encoder_attn"] > 0.0


def test_llm2vec_bidirectionality_proof() -> None:
    res = run_bidirectionality_proof()
    assert res["unmasked_attn_modules"] == 2
    assert res["causal_hidden_max_abs_diff"] == 0.0
    assert res["causal_logit_max_abs_diff"] == 0.0
    assert res["bidir_hidden_max_abs_diff"] > 1e-5
    assert res["bidir_logit_max_abs_diff"] > 1e-5
    assert res["bidir_pad_invariance_diff"] == 0.0


def test_mntp_stage1_smoke() -> None:
    res = run_mntp_smoke()
    assert res["n_masked_tokens"] > 0
    assert res["logits_shape"] == [2, 24, 512]
    assert res["loss"] > 0.0
    assert res["grad_norm_sum"] > 0.0
    assert res["weight_delta_q_proj"] > 0.0
    assert res["tied_lm_head"] is True


def test_long_context_2048_chunking() -> None:
    res = run_long_context_chunk_smoke()
    assert res["max_length"] == 2048
    assert res["stride"] == 512
    assert res["n_chunks"] >= 3
    assert all(length <= 2048 for length in res["chunk_lengths"])


def test_onnx_export_or_clean_skip() -> None:
    res = run_smoke_mode("paper", backbone="qwen3-llm2vec", attempt_onnx=True)
    if is_onnx_available():
        assert res["onnx_export"].startswith("ok (")
    else:
        assert "skipped" in res["onnx_export"]


def test_defaults_and_presets() -> None:
    assert DEFAULT_BACKBONE == "jhu-clsp/mmBERT-base"
    assert DEFAULT_MAX_LENGTH == 2048
    assert DEFAULT_STRIDE == 512
    assert {"mmbert-base", "mmbert-small", "gte-multilingual-base", "qwen3-0.6b-llm2vec"} <= set(BACKBONE_PRESETS)

    q_cfg = build_preset_config("qwen3-0.6b-llm2vec")
    assert q_cfg.model.backbone_name == "Qwen/Qwen3-0.6B-Base"
    assert q_cfg.model.backbone_type == "llm2vec"
    assert q_cfg.model.enable_bidirectional is True
    assert q_cfg.max_length == 2048
    assert q_cfg.stride == 512

    assert detect_backbone_type("jhu-clsp/mmBERT-base") == "encoder"
    assert detect_backbone_type("Alibaba-NLP/gte-multilingual-base") == "encoder"
    assert detect_backbone_type("Qwen/Qwen3-0.6B-Base") == "llm2vec"


def test_prompt_config_modes() -> None:
    assert PromptConfig(prompt_mode="off").resolve_prefix() == ""
    assert PromptConfig(prompt_mode="paper").resolve_prefix() == DEFAULT_PAPER_PROMPT
    assert PromptConfig(prompt_mode="custom", custom_prompt="Custom prefix").resolve_prefix() == "Custom prefix"


def test_human_labels_normalization_and_bundle(tmp_path: Path) -> None:
    _, _, labels_dir = build_synthetic_fixture(tmp_path)
    single_lookup = load_human_labels(labels_dir)
    assert "syn_human_01" in single_lookup
    assert "syn_ai_01" in single_lookup
    ai_entry = single_lookup["syn_ai_01"]
    assert pytest.approx(ai_entry["para_spans"][0].value) == 0.9
    assert pytest.approx(ai_entry["sub_spans"][1].value) == 1.0

    docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(labels_dir.glob("*.labels.json"))]
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(
        json.dumps({"schema": "aigc-human-labels-v1", "documents": docs}, ensure_ascii=False),
        encoding="utf-8",
    )
    bundle_lookup = load_human_labels(bundle_path)
    assert "syn_human_01" in bundle_lookup
    assert pytest.approx(bundle_lookup["syn_human_01"]["para_spans"][0].value) == 0.1


def test_span_projection_and_chunking() -> None:
    offsets = [(0, 2), (2, 4), (4, 6), (6, 8)]
    spans = [SpanLabel(start=1, end=5, value=0.8)]
    vals, mask = project_spans_to_tokens(offsets, spans)
    assert mask.tolist() == [1.0, 1.0, 1.0, 0.0]
    assert pytest.approx(float(vals[1])) == 0.8

    chunks = chunk_token_sequence(n_content_tokens=10, max_content_tokens=4, stride=1)
    assert chunks == [(0, 4), (3, 7), (6, 10)]


def test_splits_are_doc_level() -> None:
    recs = [
        PaperRecord(doc_id=f"h{i}", text="human", label=0, source_model="human") for i in range(6)
    ] + [
        PaperRecord(doc_id=f"a1_{i}", text="ai", label=1, source_model="modelA") for i in range(4)
    ] + [
        PaperRecord(doc_id=f"a2_{i}", text="ai", label=1, source_model="modelB") for i in range(4)
    ]
    tr, va = stratified_doc_split(recs, val_ratio=0.25, seed=7)
    assert not ({r.doc_id for r in tr} & {r.doc_id for r in va})
    assert len(tr) + len(va) == len(recs)

    tr_lomo, va_lomo = lomo_doc_split(recs, holdout_model="modelB")
    assert all(r.source_model != "modelB" for r in tr_lomo)
    assert sum(1 for r in va_lomo if r.source_model == "modelB") == 4


def test_loss_without_optional_signals() -> None:
    doc_logit = torch.tensor([0.2, -0.3], requires_grad=True)
    token_logits = torch.randn(2, 6, requires_grad=True)
    labels = torch.tensor([1.0, 0.0])
    content_mask = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
    out = compute_multitask_loss(
        doc_logit=doc_logit,
        token_logits=token_logits,
        doc_labels=labels,
        loss_cfg=LossConfig(),
        content_mask=content_mask,
    )
    assert torch.isfinite(out["loss"])
    assert bool(out["has_teacher"].item()) is False
    assert bool(out["has_human"].item()) is False
    out["loss"].backward()
    assert doc_logit.grad is not None and token_logits.grad is not None


def test_config_roundtrip_and_webgpu_config(tmp_path: Path) -> None:
    cfg = build_preset_config("qwen3-0.6b-llm2vec")
    cfg_path = cfg.save_json(tmp_path / "cfg.json")
    loaded = TrainConfig.from_json(cfg_path)
    assert loaded.model.backbone_name == "Qwen/Qwen3-0.6B-Base"
    assert loaded.model.backbone_type == "llm2vec"
    assert loaded.max_length == 2048
    assert loaded.stride == 512
    assert loaded.prompt.resolve_prefix() == DEFAULT_PAPER_PROMPT

    webgpu_path = write_webgpu_config(
        tmp_path,
        model_cfg=loaded.model,
        prompt_cfg=loaded.prompt,
        max_length=loaded.max_length,
        stride=loaded.stride,
        backbone_type="llm2vec",
        bidirectional=True,
    )
    payload = json.loads(webgpu_path.read_text(encoding="utf-8"))
    assert payload["window"] == {"max_length": 2048, "stride": 512}
    assert payload["backbone_type"] == "llm2vec"
    assert payload["bidirectional"] is True
    assert payload["use_cache"] is False
    assert list(payload["outputs"].keys()) == ["doc_logit", "token_logits"]


def test_cost_estimator_and_portability() -> None:
    assert CORPORA[0].n_papers == 500
    assert CORPORA[0].base_qwen_tokens == 2_750_000
    row = compute_estimate(BACKBONES[0], GPUS[0], CORPORA[0], method="full", grad_ckpt=True)
    assert row["seq_len"] == 2048
    assert row["fits_vram"] is True
    assert row["fits_budget"] is None
    assert row["budget_pct"] is None
    assert row["vram_gb"] > 0.0
    assert row["runtime_hours"] > 0.0

    row_budget = compute_estimate(
        BACKBONES[0],
        GPUS[0],
        CORPORA[0],
        method="full",
        grad_ckpt=True,
        budget_hours=10.0,
    )
    assert row_budget["fits_budget"] is True
    assert isinstance(row_budget["budget_pct"], float) and row_budget["budget_pct"] > 0.0

    row_over = compute_estimate(
        BACKBONES[0],
        GPUS[0],
        CORPORA[0],
        method="full",
        grad_ckpt=True,
        budget_hours=0.001,
    )
    assert row_over["fits_budget"] is False
    assert isinstance(row_over["budget_pct"], float) and row_over["budget_pct"] > 100.0

    forbidden = (
        "/Us" + "ers/",
        "/con" + "tent/",
        "hel" + "ium",
        "son" + "net55",
        "cnki_" + "human_",
        "jialin" + "yyzz",
        "higgs" + "qi",
        "pi" + "zen",
        "co" + "lab",
        "134 " + "paper",
        "30h " + "budget",
        "100h " + "budget",
    )
    repo_root = Path(__file__).resolve().parent.parent
    scan_roots = (
        "aigc_detect",
        "finetune",
        "scripts",
        "web/src",
        "web_shared/src",
        "web_webgpu/src",
        "web_labeler/src",
    )
    scan_suffixes = {".py", ".sh", ".ts", ".tsx", ".js", ".jsx", ".css", ".md"}
    files_to_scan = [repo_root / "README.md", repo_root / "AGENTS.md"]
    for rel_root in scan_roots:
        root_dir = repo_root / rel_root
        if not root_dir.is_dir():
            continue
        for p in root_dir.rglob("*"):
            if p.is_file() and p.suffix in scan_suffixes and "__pycache__" not in p.parts:
                files_to_scan.append(p)
    for path in files_to_scan:
        text_low = path.read_text(encoding="utf-8").lower()
        for term in forbidden:
            assert term.lower() not in text_low, (
                f"Forbidden term {term!r} in {path.relative_to(repo_root)}"
            )


def test_manifest_verbatim_text_and_metadata(tmp_path: Path) -> None:
    verbatim_text = "  保留前导空格和原始排版用于对齐。  \n第二句继续。"
    manifest_path = tmp_path / "manifest.jsonl"
    teacher_path = tmp_path / "teacher.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "id": "doc_01",
                "label": 1,
                "genre": "paper",
                "source_model": "model-alpha",
                "humanized": True,
                "domain_raw": "stem",
                "text": verbatim_text,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    teacher_path.write_text(
        json.dumps(
            {
                "doc_id": "doc_01",
                "spans": [
                    {"start": 2, "end": 6, "delta_neg_fdg_norm": 1.25},
                    {"start": 6, "end": 12, "delta_neg_fdg_norm": 0.75},
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    recs = load_manifest_records(
        manifest_path,
        genre_filter="paper",
        teacher_path=teacher_path,
        teacher_metric="delta_neg_fdg_norm",
    )
    assert len(recs) == 1
    rec = recs[0]
    assert rec.doc_id == "doc_01"
    assert rec.text == verbatim_text
    assert rec.humanized is True
    assert rec.domain == "stem"
    assert len(rec.teacher_spans) == 2


def test_split_file_and_train_cli_flags(tmp_path: Path) -> None:
    recs = [
        PaperRecord(doc_id="h1", text="a", label=0, source_model="human", domain="stem"),
        PaperRecord(doc_id="h2", text="b", label=0, source_model="human", domain="hum_soc"),
        PaperRecord(doc_id="a1", text="c", label=1, source_model="model-alpha", humanized=False, domain="stem"),
        PaperRecord(doc_id="a2", text="d", label=1, source_model="model-beta", humanized=True, domain="hum_soc"),
    ]
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps({"train_ids": ["h1", "a1"], "val_ids": ["h2", "a2"]}),
        encoding="utf-8",
    )
    tr, va = _apply_split_file(recs, split_path)
    assert [r.doc_id for r in tr] == ["h1", "a1"]
    assert [r.doc_id for r in va] == ["h2", "a2"]

    bad_split = tmp_path / "bad_split.json"
    bad_split.write_text(json.dumps({"train_ids": ["h1", "a1"], "val_ids": ["a1"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="overlapping"):
        _apply_split_file(recs, bad_split)

    args = build_train_arg_parser().parse_args(
        [
            "--teacher-metric", "delta_lrr",
            "--allow-download",
            "--lora-r", "8",
            "--lora-alpha", "16",
            "--seed", "123",
            "--split-file", str(split_path),
            "--max-steps", "1",
        ]
    )
    assert args.teacher_metric == "delta_lrr"
    assert args.allow_download is True
    assert args.lora_r == 8
    assert args.lora_alpha == 16
    assert args.seed == 123
    assert args.split_file == str(split_path)
    assert args.max_steps == 1


def test_max_steps_1_smoke_metrics_and_val_predictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_path = tmp_path / "manifest.jsonl"
    teacher_path = tmp_path / "teacher.jsonl"
    split_path = tmp_path / "split.json"
    out_dir = tmp_path / "run_out"

    docs = [
        {"doc_id": "tr_h1", "label": 0, "genre": "paper", "source_model": "human", "humanized": False, "domain": "stem", "text": "人类训练论文一实验方法与结果分析。"},
        {"doc_id": "tr_a1", "label": 1, "genre": "paper", "source_model": "model-alpha", "humanized": False, "domain": "stem", "text": "人工智能训练论文一综述框架与结论。"},
        {"doc_id": "va_h1", "label": 0, "genre": "paper", "source_model": "human", "humanized": False, "domain": "stem", "text": "人类验证论文一数据集与统计显著性。"},
        {"doc_id": "va_h2", "label": 0, "genre": "paper", "source_model": "human", "humanized": False, "domain": "hum_soc", "text": "人类验证论文二历史文献与制度分析。"},
        {"doc_id": "va_a1", "label": 1, "genre": "paper", "source_model": "model-alpha", "humanized": False, "domain": "stem", "text": "人工智能验证论文一模型结构与性能评估。"},
        {"doc_id": "va_a2", "label": 1, "genre": "paper", "source_model": "model-beta", "humanized": True, "domain": "hum_soc", "text": "人工智能改写验证论文二社会影响与讨论。"},
    ]
    manifest_path.write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n",
        encoding="utf-8",
    )
    teacher_rows = []
    for d in docs:
        tlen = len(d["text"])
        spans = [
            {"start": i, "end": min(i + 2, tlen), "delta_neg_fdg_norm": float((i % 5) - 2) * 0.5 + (0.6 if d["label"] else -0.6)}
            for i in range(0, tlen, 2)
        ]
        teacher_rows.append({"doc_id": d["doc_id"], "spans": spans})
    teacher_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in teacher_rows) + "\n",
        encoding="utf-8",
    )
    split_path.write_text(
        json.dumps(
            {
                "train_ids": ["tr_h1", "tr_a1"],
                "val_ids": ["va_h1", "va_h2", "va_a1", "va_a2"],
            }
        ),
        encoding="utf-8",
    )

    import transformers
    import finetune.train as train_mod

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: TinyCharTokenizer(vocab_size=512)),
    )
    monkeypatch.setattr(
        train_mod,
        "DualSignalDetector",
        lambda model_cfg: DualSignalDetector(model_cfg, encoder=_make_tiny_modernbert(vocab_size=512)),
    )

    cfg = TrainConfig(
        manifest_path=str(manifest_path),
        teacher_path=str(teacher_path),
        output_dir=str(out_dir),
        split_file=str(split_path),
        max_length=128,
        stride=32,
        batch_size=2,
        eval_batch_size=2,
        grad_accum_steps=1,
        epochs=3,
        max_steps=1,
        amp_dtype="fp32",
        seed=42,
        prompt=PromptConfig(prompt_mode="off"),
    )
    payload = run_train(cfg, device_override="cpu")
    assert payload["global_step"] == 1
    assert payload["max_steps_reached"] is True
    assert payload["elapsed_s"] >= 0.0
    assert (out_dir / "last_model.pt").is_file()
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "val_predictions.json").is_file()

    disk_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "train_length_stats" in disk_metrics
    tls = disk_metrics["train_length_stats"]
    assert {"min", "p25", "med", "p75", "max", "human_mean", "ai_mean", "train_len_auroc"} <= set(tls)
    assert tls["min"] is not None and tls["max"] is not None and tls["min"] <= tls["max"]

    assert "length_robustness" in disk_metrics
    lr = disk_metrics["length_robustness"]
    assert set(lr.keys()) == {"auroc_at_len", "len_logit_pearson", "val_chunk_len_auroc"}
    assert set(lr["auroc_at_len"].keys()) == {"256", "512", "1024", "2048"}
    assert set(lr["len_logit_pearson"].keys()) == {"human", "ai"}
    assert isinstance(lr["val_chunk_len_auroc"], float) or lr["val_chunk_len_auroc"] is None

    val_summary = payload["history"][0]["val"]
    assert "doc_auroc" in val_summary
    assert "tpr_at_5pct_fpr" in val_summary
    assert "tpr_at_1pct_fpr" in val_summary
    assert "token_pearson" in val_summary
    assert "token_spearman" in val_summary
    assert set(val_summary["per_slice_auroc"].keys()) == {
        "standard",
        "humanized",
        "domain:stem",
        "domain:hum_soc",
        "model:model-alpha",
        "model:model-beta",
    }
    assert all(isinstance(v, float) for v in val_summary["per_slice_auroc"].values())

    val_preds = json.loads((out_dir / "val_predictions.json").read_text(encoding="utf-8"))
    assert [r["doc_id"] for r in val_preds] == ["va_a1", "va_a2", "va_h1", "va_h2"]
    for row in val_preds:
        assert {"doc_id", "label", "source_model", "humanized", "domain", "doc_logit", "doc_prob", "n_chunks"} <= set(row)
        assert 0.0 <= row["doc_prob"] <= 1.0


def test_extract_teacher_write_manifest_out_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest_in = tmp_path / "in.jsonl"
    teacher_out = tmp_path / "teacher.jsonl"
    manifest_out = tmp_path / "aligned.jsonl"

    parser_args = build_teacher_arg_parser().parse_args(
        ["--manifest", str(manifest_in), "--output", str(teacher_out), "--write-manifest-out", str(manifest_out)]
    )
    assert parser_args.write_manifest_out == manifest_out

    manifest_in.write_text(
        "\n".join(
            [
                json.dumps({"doc_id": "d1", "label": 0, "genre": "paper", "source_model": "human", "domain": "stem", "title": "T1", "text": "第一篇测试论文内容。"}, ensure_ascii=False),
                json.dumps({"doc_id": "d2", "label": 1, "genre": "paper", "source_model": "model-alpha", "humanized": True, "style_group": "rewritten", "batch": "b2", "domain": "hum_soc", "title": "T2", "text": "第二篇测试论文内容。"}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Pre-seed d1 in both outputs to verify resume skips d1 without duplication.
    teacher_out.write_text(json.dumps({"doc_id": "d1", "spans": []}) + "\n", encoding="utf-8")
    manifest_out.write_text(json.dumps({"doc_id": "d1", "text": "cached"}) + "\n", encoding="utf-8")

    class _FakeScorer:
        def score_long_contrast(self, text: str, **kw):
            return {
                "n_tokens": 2,
                "latency_ms": 1.0,
                "token_offsets": [(0, 2), (2, 4)],
                "scored_token_indices": [0, 1],
                "log_probs": [-1.0, -2.0],
                "ranks": [2.0, 3.0],
                "mus": [-1.2, -1.8],
                "vars": [0.5, 0.5],
                "base_log_probs": [-1.5, -2.2],
                "base_ranks": [3.0, 4.0],
                "base_mus": [-1.4, -2.0],
                "base_vars": [0.6, 0.6],
            }

        def close(self) -> None:
            pass

    import aigc_detect.engine as engine_mod
    from finetune.extract_teacher import extract_teacher_corpus

    monkeypatch.setattr(engine_mod, "create_scorer", lambda spec: _FakeScorer())
    monkeypatch.setattr(engine_mod, "close_scorer", lambda scorer: None)

    n = extract_teacher_corpus(
        manifest_path=manifest_in,
        output_path=teacher_out,
        write_manifest_out=manifest_out,
        preprocess_mode="off",
        resume=True,
    )
    assert n == 1
    t_rows = [json.loads(line) for line in teacher_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    m_rows = [json.loads(line) for line in manifest_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["doc_id"] for r in t_rows] == ["d1", "d2"]
    assert [r["doc_id"] for r in m_rows] == ["d1", "d2"]
    assert m_rows[1]["humanized"] is True
    assert m_rows[1]["domain"] == "hum_soc"
    assert m_rows[1]["style_group"] == "rewritten"
    assert m_rows[1]["batch"] == "b2"
    assert m_rows[1]["title"] == "T2"
    assert m_rows[1]["n_tokens"] == 2
    assert m_rows[1]["text"] == "第二篇测试论文内容。"


def test_export_onnx_lora_merge_and_webgpu_teacher_metric(tmp_path: Path) -> None:
    import torch.nn as nn

    class _FakePeftEncoder(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.merged = False

        def forward(self, **kwargs):
            return self.inner(**kwargs)

        def merge_and_unload(self) -> nn.Module:
            self.merged = True
            return self.inner

    base_enc = _make_tiny_modernbert(vocab_size=512)
    fake_peft = _FakePeftEncoder(base_enc)
    cfg = TrainConfig(
        model=ModelConfig(backbone_name="jhu-clsp/mmBERT-base", use_lora=True),
        prompt=PromptConfig(prompt_mode="paper"),
        loss=LossConfig(teacher_metric="delta_lrr"),
    )

    # Bypass peft import inside DualSignalDetector by injecting the wrapper post-init.
    def _factory(model_cfg: ModelConfig) -> DualSignalDetector:
        m_cfg = ModelConfig(**{**model_cfg.to_dict(), "use_lora": False})
        det = DualSignalDetector(m_cfg, encoder=base_enc)
        det.encoder = fake_peft
        det.config.use_lora = True
        return det

    init_det = _factory(cfg.model)
    ckpt = {"state_dict": init_det.state_dict()}

    loaded_det = load_detector_for_export(ckpt, cfg, detector_factory=_factory)
    assert fake_peft.merged is True
    assert loaded_det.encoder is base_enc
    assert loaded_det.config.use_lora is False
    assert cfg.model.use_lora is False

    webgpu_path = write_webgpu_config(
        tmp_path,
        model_cfg=cfg.model,
        prompt_cfg=cfg.prompt,
        max_length=cfg.max_length,
        stride=cfg.stride,
        teacher_metric=cfg.loss.teacher_metric,
        backbone_type=loaded_det.backbone_type,
        bidirectional=loaded_det.bidirectional,
    )
    payload = json.loads(webgpu_path.read_text(encoding="utf-8"))
    assert payload["teacher_metric"] == "delta_lrr"
    assert payload["prompt"]["prompt_mode"] == "paper"
    assert payload["prompt"]["prefix"] == DEFAULT_PAPER_PROMPT


def test_multi_length_dataset_alignment_and_diversity() -> None:
    tokenizer = TinyCharTokenizer(vocab_size=512)
    text = "".join(chr(0x4E00 + (i % 64)) for i in range(600))
    spans = [SpanLabel(start=i, end=i + 1, value=float(i) * 0.01) for i in range(len(text))]
    rec = PaperRecord(doc_id="ml_01", text=text, label=1, teacher_spans=spans)
    prompt_cfg = PromptConfig(prompt_mode="paper")

    ds_train = DualSignalDataset(
        [rec],
        tokenizer,
        prompt_cfg=prompt_cfg,
        max_length=1024,
        stride=128,
        is_train=True,
        multi_length=True,
        multi_length_prob=1.0,
        min_crop_tokens=64,
        length_buckets=(64, 128, 256, 384, 512),
        seed=7,
    )
    assert len(ds_train) == 1
    observed_lens: set[int] = set()
    for _ in range(40):
        item = ds_train[0]
        n_prefix = int(item["n_prefix"])
        n_tail = int(item["n_tail"])
        cm = item["content_mask"]
        n_content = int(cm.sum())
        assert 64 <= n_content <= 600
        assert len(item["input_ids"]) == n_prefix + n_content + n_tail
        assert (cm[:n_prefix] == 0.0).all()
        assert (cm[n_prefix : n_prefix + n_content] == 1.0).all()
        if n_tail:
            assert (cm[-n_tail:] == 0.0).all()

        char_start, char_end = item["chunk_span"]
        assert char_end - char_start == n_content
        t_tgt = item["teacher_targets"]
        t_msk = item["teacher_mask"]
        assert (t_msk[:n_prefix] == 0.0).all()
        assert (t_msk[n_prefix : n_prefix + n_content] == 1.0).all()
        assert (t_tgt[:n_prefix] == 0.0).all()
        if n_tail:
            assert (t_msk[-n_tail:] == 0.0).all()
            assert (t_tgt[-n_tail:] == 0.0).all()
        expected = [float(i) * 0.01 for i in range(char_start, char_end)]
        assert t_tgt[n_prefix : n_prefix + n_content].tolist() == pytest.approx(expected, abs=1e-5)
        observed_lens.add(n_content)

    assert len(observed_lens) >= 5

    ds_eval = DualSignalDataset(
        [rec],
        tokenizer,
        prompt_cfg=prompt_cfg,
        max_length=1024,
        stride=128,
        is_train=False,
        multi_length=True,
    )
    assert int(ds_eval[0]["content_mask"].sum()) == 600


def test_doc_balanced_weights_equal_per_doc_and_class() -> None:
    tokenizer = TinyCharTokenizer(vocab_size=512)
    recs = [
        PaperRecord(doc_id="h_short", text="短" * 50, label=0),
        PaperRecord(doc_id="h_long", text="长" * 520, label=0),
        PaperRecord(doc_id="ai_med", text="机" * 260, label=1),
    ]
    ds = DualSignalDataset(
        recs,
        tokenizer,
        prompt_cfg=PromptConfig(prompt_mode="off"),
        max_length=128,
        stride=32,
    )
    weights = build_doc_balanced_weights(ds)
    assert weights.dtype == torch.float64
    assert len(weights) == len(ds)

    per_doc: dict[str, float] = {}
    per_class: dict[int, float] = {0: 0.0, 1: 0.0}
    for ch, w in zip(ds.chunks, weights.tolist()):
        per_doc[ch["doc_id"]] = per_doc.get(ch["doc_id"], 0.0) + w
        per_class[int(ch["label"])] += w

    assert per_doc["h_short"] == pytest.approx(0.5)
    assert per_doc["h_long"] == pytest.approx(0.5)
    assert per_doc["ai_med"] == pytest.approx(1.0)
    assert per_class[0] == pytest.approx(1.0)
    assert per_class[1] == pytest.approx(1.0)


def test_standardize_teacher_splits_no_val_leakage() -> None:
    def _make_pair(val_offset: float):
        tr = [
            PaperRecord(
                doc_id="t1",
                text="abcd",
                label=0,
                teacher_spans=[SpanLabel(0, 2, 1.0), SpanLabel(2, 4, 3.0)],
            ),
            PaperRecord(
                doc_id="t2",
                text="efgh",
                label=1,
                teacher_spans=[SpanLabel(0, 2, 5.0), SpanLabel(2, 4, 7.0)],
            ),
        ]
        va = [
            PaperRecord(
                doc_id="v1",
                text="ijkl",
                label=1,
                teacher_spans=[SpanLabel(0, 2, val_offset)],
            )
        ]
        return tr, va

    tr_a, va_a = _make_pair(2.0)
    tr_b, va_b = _make_pair(1000.0)

    mean_a, std_a = standardize_teacher_splits(tr_a, va_a)
    mean_b, std_b = standardize_teacher_splits(tr_b, va_b)

    assert mean_a == pytest.approx(4.0)
    assert mean_a == pytest.approx(mean_b)
    assert std_a == pytest.approx(std_b)

    tr_vals_a = [sp.value for r in tr_a for sp in r.teacher_spans]
    tr_vals_b = [sp.value for r in tr_b for sp in r.teacher_spans]
    assert tr_vals_a == pytest.approx(tr_vals_b)
    assert va_b[0].teacher_spans[0].value == pytest.approx((1000.0 - mean_a) / std_a)


def test_anti_length_bias_config_defaults_and_cli_flags(tmp_path: Path) -> None:
    cfg = TrainConfig()
    assert cfg.multi_length is True
    assert cfg.multi_length_prob == pytest.approx(0.70)
    assert cfg.min_crop_tokens == 128
    assert cfg.length_buckets == (128, 256, 512, 768, 1024, 1536, 2048)
    assert cfg.balance_doc_chunks is True

    cfg_path = cfg.save_json(tmp_path / "alb_cfg.json")
    loaded = TrainConfig.from_json(cfg_path)
    assert loaded.length_buckets == cfg.length_buckets
    assert isinstance(loaded.length_buckets, tuple)

    args = build_train_arg_parser().parse_args(
        [
            "--no-multi-length",
            "--no-balance-docs",
            "--min-crop-tokens", "96",
            "--multi-length-prob", "0.5",
        ]
    )
    assert args.no_multi_length is True
    assert args.no_balance_docs is True
    assert args.min_crop_tokens == 96
    assert args.multi_length_prob == pytest.approx(0.5)


def test_eval_model_labeled_and_slices_and_lengths() -> None:
    tokenizer = TinyCharTokenizer(vocab_size=512)
    model = DualSignalDetector(
        ModelConfig(backbone_name="jhu-clsp/mmBERT-base", use_lora=False),
        encoder=_make_tiny_modernbert(vocab_size=512),
    ).eval()

    rows = [
        {
            "doc_id": "h_paper_stem",
            "label": 0,
            "source_model": "human",
            "humanized": False,
            "domain": "stem",
            "genre": "paper",
            "category": "human",
            "text": "实验方法与数据集构建过程。" * 10,
        },
        {
            "doc_id": "h_essay_hum",
            "label": 0,
            "source_model": "human",
            "humanized": False,
            "domain": "hum_soc",
            "genre": "essay",
            "category": "human",
            "text": "历史文献与社会制度变迁。" * 8,
        },
        {
            "doc_id": "ai_full_alpha",
            "label": 1,
            "source_model": "model-alpha",
            "humanized": False,
            "domain": "stem",
            "genre": "paper",
            "category": "ai_full",
            "text": "模型结构优化与性能评估。" * 12,
        },
        {
            "doc_id": "ai_pol_beta",
            "label": 1,
            "source_model": "model-beta",
            "humanized": True,
            "domain": "hum_soc",
            "genre": "essay",
            "category": "ai_polished",
            "text": "语言润色后的论证结构分析。" * 9,
        },
    ]

    res = evaluate_labeled_records(
        model,
        rows,
        tokenizer,
        prompt_cfg=PromptConfig(prompt_mode="off"),
        max_length=128,
        stride=32,
        batch_size=2,
        device="cpu",
        amp_dtype="fp32",
        threshold_logit=0.5,
        lengths=(32, 64),
    )

    assert res["n_docs"] == 4
    assert res["n_human"] == 2
    assert res["n_ai"] == 2
    assert res["threshold_logit"] == pytest.approx(0.5)
    assert isinstance(res["doc_auroc"], float)
    assert isinstance(res["tpr_at_5pct_fpr"], float)
    assert isinstance(res["tpr_at_1pct_fpr"], float)
    assert 0.0 <= res["fpr_at_0.5"] <= 1.0
    assert 0.0 <= res["tpr_at_0.5"] <= 1.0
    assert 0.0 <= res["fpr_at_thresh"] <= 1.0
    assert 0.0 <= res["tpr_at_thresh"] <= 1.0

    expected_slices = {
        "standard",
        "humanized",
        "domain:stem",
        "domain:hum_soc",
        "model:model-alpha",
        "model:model-beta",
        "paper",
        "essay",
        "ai_full",
        "ai_polished",
    }
    assert set(res["per_slice_auroc"].keys()) == expected_slices
    assert all(isinstance(v, float) for v in res["per_slice_auroc"].values())

    assert set(res["auroc_at_len"].keys()) == {"32", "64"}
    assert all(isinstance(v, float) for v in res["auroc_at_len"].values())
    assert set(res["len_logit_pearson"].keys()) == {"human", "ai"}
    assert len(res["predictions"]) == 4

    # Verify thresholded FPR/TPR match per-doc logits.
    preds = res["predictions"]
    exp_fpr_th = sum(1 for p in preds if p["label"] == 0 and p["doc_logit"] >= 0.5) / 2
    exp_tpr_th = sum(1 for p in preds if p["label"] == 1 and p["doc_logit"] >= 0.5) / 2
    assert res["fpr_at_thresh"] == pytest.approx(exp_fpr_th)
    assert res["tpr_at_thresh"] == pytest.approx(exp_tpr_th)


def test_eval_model_paraphrase_pairs_and_escape_rates() -> None:
    import math

    tokenizer = TinyCharTokenizer(vocab_size=512)
    real_model = DualSignalDetector(
        ModelConfig(backbone_name="jhu-clsp/mmBERT-base", use_lora=False),
        encoder=_make_tiny_modernbert(vocab_size=512),
    ).eval()

    rows = [
        {
            "id": "p1",
            "attack_group": "std",
            "source_model": "model-alpha",
            "orig_text": "alpha",
            "para_text": "beta",
        },
        {
            "id": "p2",
            "attack_group": "std",
            "source_model": "model-alpha",
            "orig_text": "gamma",
            "para_text": "delta",
        },
        {
            "id": "p3",
            "attack_group": "agg",
            "source_model": "model-beta",
            "orig_text": "epsilon",
            "para_text": "zeta",
        },
    ]

    # Smoke check end-to-end with real tiny ModernBERT model.
    real_res = evaluate_paraphrase_pairs(
        real_model,
        rows,
        tokenizer,
        prompt_cfg=PromptConfig(prompt_mode="off"),
        max_length=64,
        stride=16,
        batch_size=2,
        device="cpu",
        amp_dtype="fp32",
        threshold_logit=0.0,
    )
    assert real_res["n_pairs"] == 3
    assert set(real_res["groups"].keys()) == {"std", "agg", "all"}
    assert real_res["groups"]["std"]["n_pairs"] == 2
    assert real_res["groups"]["agg"]["n_pairs"] == 1
    assert real_res["groups"]["all"]["n_pairs"] == 3

    # Exact escape-rate and delta_logit verification with deterministic logits.
    class _FixedLogitDetector(torch.nn.Module):
        def __init__(self, logits_by_len: dict[int, float]) -> None:
            super().__init__()
            self.logits_by_len = logits_by_len

        def forward(self, input_ids, attention_mask, content_mask):
            lens = content_mask.sum(dim=1).long().tolist()
            doc_logits = torch.tensor([self.logits_by_len[int(n)] for n in lens], dtype=torch.float32)
            token_logits = torch.zeros_like(content_mask)
            return doc_logits, token_logits

    # Use distinct content lengths so each text gets an exact logit.
    det_rows = [
        {"id": "d1", "attack_group": "std", "source_model": "m1", "orig_text": "a" * 5, "para_text": "b" * 4},
        {"id": "d2", "attack_group": "std", "source_model": "m1", "orig_text": "a" * 7, "para_text": "b" * 6},
        {"id": "d3", "attack_group": "agg", "source_model": "m2", "orig_text": "a" * 9, "para_text": "b" * 8},
    ]
    # p1: orig=2.0 (p~0.881) -> para=-1.0 (p~0.269): escapes p50, p80, thresh=1.5
    # p2: orig=0.5 (p~0.622) -> para=1.0  (p~0.731): escapes none (not elig for p80/thresh)
    # p3: orig=2.5 (p~0.924) -> para=1.0  (p~0.731): escapes p80 & thresh=1.5, NOT p50
    fixed = _FixedLogitDetector({5: 2.0, 4: -1.0, 7: 0.5, 6: 1.0, 9: 2.5, 8: 1.0})
    det_res = evaluate_paraphrase_pairs(
        fixed,  # type: ignore[arg-type]
        det_rows,
        tokenizer,
        prompt_cfg=PromptConfig(prompt_mode="off"),
        max_length=64,
        stride=16,
        batch_size=3,
        device="cpu",
        amp_dtype="fp32",
        threshold_logit=1.5,
    )
    by_id = {p["id"]: p for p in det_res["pairs"]}
    assert by_id["d1"]["delta_logit"] == pytest.approx(-3.0)
    assert by_id["d2"]["delta_logit"] == pytest.approx(0.5)
    assert by_id["d3"]["delta_logit"] == pytest.approx(-1.5)
    assert by_id["d1"]["orig_prob"] == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))

    assert det_res["groups"]["std"]["median_delta_logit"] == pytest.approx(-1.25)
    assert det_res["groups"]["std"]["escape_rate_p50"] == pytest.approx(0.5)
    assert det_res["groups"]["std"]["escape_rate_p80"] == pytest.approx(1.0)
    assert det_res["groups"]["std"]["escape_rate_thresh"] == pytest.approx(1.0)

    assert det_res["groups"]["agg"]["median_delta_logit"] == pytest.approx(-1.5)
    assert det_res["groups"]["agg"]["escape_rate_p50"] == pytest.approx(0.0)
    assert det_res["groups"]["agg"]["escape_rate_p80"] == pytest.approx(1.0)
    assert det_res["groups"]["agg"]["escape_rate_thresh"] == pytest.approx(1.0)

    assert det_res["groups"]["all"]["median_delta_logit"] == pytest.approx(-1.5)
    assert det_res["groups"]["all"]["escape_rate_p50"] == pytest.approx(1.0 / 3.0)
    assert det_res["groups"]["all"]["escape_rate_p80"] == pytest.approx(1.0)
    assert det_res["groups"]["all"]["escape_rate_thresh"] == pytest.approx(1.0)


def test_eval_model_cli_and_checkpoint_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = build_eval_arg_parser().parse_args(
        [
            "--checkpoint", "best_model.pt",
            "--labeled-jsonl", "a.jsonl",
            "--labeled-jsonl", "b.jsonl",
            "--paraphrase-jsonl", "para.jsonl",
            "--onnx-path", "m.onnx",
            "--onnx-path", "m.int8.onnx",
            "--lengths", "256,512,1024",
            "--threshold-logit", "1.25",
            "--output", "out.json",
            "--batch-size", "8",
            "--device", "cpu",
            "--allow-download",
        ]
    )
    assert [str(p) for p in args.labeled_jsonl] == ["a.jsonl", "b.jsonl"]
    assert [str(p) for p in args.onnx_path] == ["m.onnx", "m.int8.onnx"]
    assert parse_lengths(args.lengths) == (256, 512, 1024)
    assert args.threshold_logit == pytest.approx(1.25)
    assert args.batch_size == 8
    assert args.device == "cpu"
    assert args.allow_download is True

    import transformers

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: TinyCharTokenizer(vocab_size=512)),
    )
    enc_save = _make_tiny_modernbert(vocab_size=512)
    cfg = TrainConfig(
        model=ModelConfig(backbone_name="jhu-clsp/mmBERT-base", use_lora=False),
        prompt=PromptConfig(prompt_mode="off"),
        max_length=128,
        stride=32,
    )
    det_save = DualSignalDetector(cfg.model, encoder=enc_save).eval()
    ckpt_path = tmp_path / "best_model.pt"
    torch.save({"state_dict": det_save.state_dict(), "config": cfg.to_dict()}, ckpt_path)

    loaded_det, loaded_tok, loaded_cfg, loaded_dev = load_checkpoint_and_tokenizer(
        ckpt_path,
        device="cpu",
        local_files_only=True,
        encoder=_make_tiny_modernbert(vocab_size=512),
    )
    assert isinstance(loaded_tok, TinyCharTokenizer)
    assert loaded_cfg.max_length == 128
    assert loaded_dev.type == "cpu"
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    mask = torch.ones_like(ids)
    cmask = mask.float()
    with torch.no_grad():
        d_ref, t_ref = det_save(ids, mask, cmask)
        d_got, t_got = loaded_det(ids, mask, cmask)
    assert torch.allclose(d_ref, d_got, atol=1e-6)
    assert torch.allclose(t_ref, t_got, atol=1e-6)


def test_masked_attention_pool_and_autocast_consist_bce() -> None:
    torch.manual_seed(0)
    pool = MaskedAttentionPool(hidden_size=16, attn_hidden_dim=8, dropout=0.0).eval()
    hidden = torch.randn(3, 6, 16)
    mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # all-zero mask row
        ]
    )
    out = pool(hidden, mask)
    assert out.shape == (3, 16)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[2], torch.zeros(16))

    all_zero_mask = torch.zeros(2, 6)
    out_zero = pool(hidden[:2], all_zero_mask)
    assert out_zero.shape == (2, 16)
    assert torch.isfinite(out_zero).all()
    assert torch.allclose(out_zero, torch.zeros(2, 16))

    doc_logit = torch.tensor([0.3, -0.4], requires_grad=True)
    token_logits = torch.randn(2, 6, requires_grad=True)
    labels = torch.tensor([1.0, 0.0])
    content_mask = torch.tensor(
        [
            [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        ]
    )
    loss_cfg = LossConfig(consist_loss_weight=0.5)
    assert loss_cfg.consist_loss_weight > 0.0
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        losses = compute_multitask_loss(
            doc_logit=doc_logit,
            token_logits=token_logits,
            doc_labels=labels,
            loss_cfg=loss_cfg,
            content_mask=content_mask,
        )
    assert torch.isfinite(losses["loss"])
    assert torch.isfinite(losses["loss_consist"])
    losses["loss"].backward()
    assert doc_logit.grad is not None and torch.isfinite(doc_logit.grad).all()
    assert token_logits.grad is not None and torch.isfinite(token_logits.grad).all()
