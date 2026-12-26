"""Strictly offline CPU smoke tests for modern encoders (ModernBERT) and LLM2Vec (Qwen3).

Verifies:
1. Modern encoder track: tiny `ModernBertConfig` (`prompt_mode="off"` and `"paper"`),
   teacher + `aigc-human-labels-v1` human labels, shapes, finite loss, backward + step,
   and positive weight deltas.
2. LLM2Vec track: tiny `Qwen3Config` (`use_cache=False`, bidirectional unmasking) —
   explicitly verifies bidirectionality by mutating future token `t + 5` and asserting
   that `hidden_states[:, t]` and `token_logits[:, t]` change (`max_abs_diff > 1e-5`)
   under bidirectional mode while staying `0.0` under original causal mode, plus
   padding invariance.
3. MNTP Stage-1 smoke test on tiny `Qwen3Config` (shifted `t - 1` label alignment,
   finite CE loss, valid gradients, positive weight deltas).
4. Long-context dataset chunking check at `max_length=2048`, `stride=512`.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from transformers import ModernBertConfig, ModernBertModel, Qwen3Config, Qwen3Model

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finetune.config import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_STRIDE,
    LossConfig,
    MNTPConfig,
    ModelConfig,
    PromptConfig,
)
from finetune.dataset import (
    DualSignalDataset,
    PaperRecord,
    load_manifest_records,
    make_collate_fn,
)
from finetune.export_onnx import export_detector_to_onnx, is_onnx_available, write_webgpu_config
from finetune.mntp import MNTPModel, apply_mntp_mask
from finetune.model import DualSignalDetector


class TinyCharTokenizer:
    """Deterministic offline character-level tokenizer matching HF offset semantics."""

    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    bos_token_id = 1
    eos_token_id = 2
    mask_token_id = 3

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = vocab_size

    def _encode_single(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for idx, ch in enumerate(text):
            if ch.isspace():
                continue
            tid = 4 + (ord(ch) % (self.vocab_size - 4))
            ids.append(tid)
            offsets.append((idx, idx + 1))
        return ids, offsets

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        ids, offsets = self._encode_single(text)
        if add_special_tokens:
            ids = [self.cls_token_id] + ids + [self.sep_token_id]
            offsets = [(0, 0)] + offsets + [(0, 0)]
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _make_tiny_modernbert(vocab_size: int = 512) -> ModernBertModel:
    cfg = ModernBertConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,  # exercises both full_attention and sliding_attention layers
        num_attention_heads=4,
        vocab_size=vocab_size,
        max_position_embeddings=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
    )
    return ModernBertModel(cfg)


def _make_tiny_qwen3(vocab_size: int = 512, *, attn_implementation: str = "eager") -> Qwen3Model:
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=vocab_size,
        max_position_embeddings=256,
        use_cache=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    cfg._attn_implementation = attn_implementation
    return Qwen3Model(cfg)


def build_synthetic_fixture(tmp_dir: Path) -> tuple[Path, Path, Path]:
    """Create synthetic manifest, teacher JSONL, and `aigc-human-labels-v1` files."""
    human_text = (
        "本研究基于田野调查与历史文献对比，探讨地方财政改革对农村公共服务供给的长期影响。"
        "结果表明，不同地区的制度执行差异显著改变了基层治理效率。"
    )
    ai_text = (
        "本文旨在全面分析人工智能技术在现代教育体系中的应用现状及其发展趋势。"
        "综上所述，通过多维度协同优化策略，能够显著提升整体教学质量与管理效能。"
    )

    manifest_path = tmp_dir / "manifest.jsonl"
    manifest_rows = [
        {
            "id": "syn_human_01",
            "genre": "paper",
            "label": 0,
            "source_model": "human",
            "split_group": "human",
            "filename": "syn_human_01.txt",
            "relative_path": "papers/syn_human_01.txt",
            "text": human_text,
        },
        {
            "id": "syn_ai_01",
            "genre": "paper",
            "label": 1,
            "source_model": "synthetic-llm",
            "split_group": "ai",
            "filename": "syn_ai_01.txt",
            "relative_path": "papers/syn_ai_01.txt",
            "text": ai_text,
        },
    ]
    manifest_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n",
        encoding="utf-8",
    )

    teacher_path = tmp_dir / "teacher.jsonl"
    teacher_rows = [
        {
            "doc_id": "syn_human_01",
            "spans": [
                {"start": i, "end": i + 2, "delta_neg_fdg_norm": -0.4 + 0.01 * i, "delta_lrr": -0.2, "neg_fdg_norm": -0.5}
                for i in range(0, len(human_text) - 2, 3)
            ],
        },
        {
            "doc_id": "syn_ai_01",
            "spans": [
                {"start": i, "end": i + 2, "delta_neg_fdg_norm": 0.6 + 0.01 * i, "delta_lrr": 0.3, "neg_fdg_norm": 0.8}
                for i in range(0, len(ai_text) - 2, 3)
            ],
        },
    ]
    teacher_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in teacher_rows) + "\n",
        encoding="utf-8",
    )

    labels_dir = tmp_dir / "human_labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    human_label_doc = {
        "schema": "aigc-human-labels-v1",
        "doc_id": "syn_human_01",
        "filename": "syn_human_01.txt",
        "relative_path": "papers/syn_human_01.txt",
        "format": "text",
        "pages": None,
        "source": "directory",
        "annotator": "smoke-test",
        "saved_at": "2026-12-26T00:00:00Z",
        "preprocess": {"mode": "paper", "orig_chars": len(human_text), "clean_chars": len(human_text), "applied": []},
        "processed_text": human_text,
        "paragraphs": [
            {
                "index": 0,
                "start": 0,
                "end": len(human_text),
                "text": human_text,
                "score": 1,
                "note": "human writing",
                "sub_sentences": [
                    {"index": 0, "start": 0, "end": 18, "text": human_text[:18], "score": 0},
                    {"index": 1, "start": 18, "end": 39, "text": human_text[18:39], "score": 1},
                ],
            }
        ],
        "summary": {"status": "done", "labeled_paragraphs": 1, "total_paragraphs": 1, "labeled_clauses": 2, "total_clauses": 2},
    }
    ai_label_doc = {
        "schema": "aigc-human-labels-v1",
        "doc_id": "syn_ai_01",
        "filename": "syn_ai_01.txt",
        "relative_path": "papers/syn_ai_01.txt",
        "format": "text",
        "pages": None,
        "source": "directory",
        "annotator": "smoke-test",
        "saved_at": "2026-12-26T00:00:00Z",
        "preprocess": {"mode": "paper", "orig_chars": len(ai_text), "clean_chars": len(ai_text), "applied": []},
        "processed_text": ai_text,
        "paragraphs": [
            {
                "index": 0,
                "start": 0,
                "end": len(ai_text),
                "text": ai_text,
                "score": 9,
                "note": "formulaic AI",
                "sub_sentences": [
                    {"index": 0, "start": 0, "end": 22, "text": ai_text[:22], "score": 4},
                    {"index": 1, "start": 22, "end": 33, "text": ai_text[22:33], "score": 5},
                ],
            }
        ],
        "summary": {"status": "done", "labeled_paragraphs": 1, "total_paragraphs": 1, "labeled_clauses": 2, "total_clauses": 2},
    }
    (labels_dir / "syn_human_01.labels.json").write_text(
        json.dumps(human_label_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (labels_dir / "syn_ai_01.labels.json").write_text(
        json.dumps(ai_label_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest_path, teacher_path, labels_dir


def run_smoke_mode(
    prompt_mode: str,
    *,
    backbone: str = "modernbert",
    attempt_onnx: bool = True,
) -> dict[str, Any]:
    """Execute 1 real CPU mini-batch for `modernbert` or `qwen3-llm2vec`."""
    torch.manual_seed(42)
    tokenizer = TinyCharTokenizer(vocab_size=512)

    if backbone == "modernbert":
        encoder = _make_tiny_modernbert(vocab_size=512)
        model_cfg = ModelConfig(
            backbone_name="tiny-modernbert-offline",
            backbone_type="encoder",
            enable_bidirectional=True,
            dropout=0.1,
            local_files_only=True,
        )
        enc_weight_getter = lambda m: m.encoder.layers[0].attn.Wqkv.weight  # noqa: E731
    elif backbone == "qwen3-llm2vec":
        encoder = _make_tiny_qwen3(vocab_size=512, attn_implementation="eager")
        model_cfg = ModelConfig(
            backbone_name="tiny-qwen3-llm2vec-offline",
            backbone_type="llm2vec",
            enable_bidirectional=True,
            dropout=0.1,
            local_files_only=True,
        )
        enc_weight_getter = lambda m: m.encoder.layers[0].self_attn.q_proj.weight  # noqa: E731
    else:
        raise ValueError(f"Unsupported smoke backbone: {backbone!r}")

    prompt_cfg = PromptConfig(prompt_mode=prompt_mode)  # type: ignore[arg-type]
    loss_cfg = LossConfig(
        doc_loss_weight=1.0,
        teacher_loss_weight=0.5,
        human_loss_weight=2.0,
        consist_loss_weight=0.25,
    )

    model = DualSignalDetector(model_cfg, encoder=encoder)
    model.train()
    optimizer = torch.optim.AdamW(model.parameter_groups(lr=1e-3, head_lr=2e-3, weight_decay=0.01))

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        manifest_path, teacher_path, labels_dir = build_synthetic_fixture(tmp_dir)
        records: list[PaperRecord] = load_manifest_records(
            manifest_path,
            genre_filter="paper",
            teacher_path=teacher_path,
            teacher_metric=loss_cfg.teacher_metric,
            human_labels_dir=labels_dir,
            standardize_teacher=True,
        )
        assert len(records) == 2

        ds = DualSignalDataset(records, tokenizer, prompt_cfg=prompt_cfg, max_length=160, stride=32)
        assert len(ds) >= 2
        collate_fn = make_collate_fn(pad_token_id=tokenizer.pad_token_id)
        batch = collate_fn([ds[0], ds[1]])

        if prompt_mode == "paper":
            assert len(ds.prefix_ids) > 0
            assert float(batch["content_mask"][:, : 1 + len(ds.prefix_ids)].sum().item()) == 0.0
        else:
            assert len(ds.prefix_ids) == 0

        before_doc_w = model.doc_head[-1].weight.detach().clone()
        before_tok_w = model.token_head[-1].weight.detach().clone()
        before_enc_w = enc_weight_getter(model).detach().clone()

        doc_logit, token_logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            content_mask=batch["content_mask"],
        )
        bsz, seq_len = batch["input_ids"].shape
        assert doc_logit.shape == (bsz,)
        assert token_logits.shape == (bsz, seq_len)

        losses = model.compute_loss(
            doc_logit=doc_logit,
            token_logits=token_logits,
            doc_labels=batch["doc_labels"],
            loss_cfg=loss_cfg,
            content_mask=batch["content_mask"],
            teacher_targets=batch["teacher_targets"],
            teacher_mask=batch["teacher_mask"],
            human_sub_targets=batch["human_sub_targets"],
            human_sub_mask=batch["human_sub_mask"],
            human_para_targets=batch["human_para_targets"],
            human_para_mask=batch["human_para_mask"],
        )
        for key in ("loss", "loss_doc", "loss_teacher", "loss_human", "loss_consist"):
            assert torch.isfinite(losses[key]).all(), f"{key} is not finite"
        assert bool(losses["has_teacher"].item())
        assert bool(losses["has_human"].item())

        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()

        grad_norm_total = 0.0
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"
                grad_norm_total += float(param.grad.detach().norm().item())
        assert grad_norm_total > 0.0

        optimizer.step()

        delta_doc = float((model.doc_head[-1].weight.detach() - before_doc_w).abs().max().item())
        delta_tok = float((model.token_head[-1].weight.detach() - before_tok_w).abs().max().item())
        delta_enc = float((enc_weight_getter(model).detach() - before_enc_w).abs().max().item())
        assert delta_doc > 0.0 and delta_tok > 0.0 and delta_enc > 0.0

        cfg_file = write_webgpu_config(
            tmp_dir / "onnx_out",
            model_cfg=model_cfg,
            prompt_cfg=prompt_cfg,
            max_length=DEFAULT_MAX_LENGTH,
            stride=DEFAULT_STRIDE,
            backbone_type=model.backbone_type,
            bidirectional=model.bidirectional,
        )
        assert cfg_file.is_file()

        onnx_status = "skipped (not requested)"
        if attempt_onnx:
            if is_onnx_available():
                onnx_path = export_detector_to_onnx(
                    model,
                    tmp_dir / "onnx_out" / "model.onnx",
                    seq_len=seq_len,
                    quantize="none",
                    verify=True,
                )
                onnx_status = f"ok ({onnx_path.stat().st_size} bytes)"
            else:
                onnx_status = "skipped (onnx package not installed)"

        return {
            "track": backbone,
            "backbone_type": model.backbone_type,
            "bidirectional": model.bidirectional,
            "prompt_mode": prompt_mode,
            "batch_shape": [bsz, seq_len],
            "prefix_tokens": len(ds.prefix_ids),
            "doc_logit_shape": list(doc_logit.shape),
            "token_logits_shape": list(token_logits.shape),
            "loss": round(float(losses["loss"].item()), 6),
            "has_teacher": bool(losses["has_teacher"].item()),
            "has_human": bool(losses["has_human"].item()),
            "grad_norm_sum": round(grad_norm_total, 6),
            "weight_delta_max": {
                "doc_head": round(delta_doc, 6),
                "token_head": round(delta_tok, 6),
                "encoder_attn": round(delta_enc, 6),
            },
            "onnx_export": onnx_status,
        }


def run_bidirectionality_proof() -> dict[str, Any]:
    """Verify Qwen3 causal mode blocks future leakage while LLM2Vec mode attends bidirectionally."""
    torch.manual_seed(123)
    base_enc = _make_tiny_qwen3(vocab_size=512, attn_implementation="eager")
    init_state = {k: v.clone() for k, v in base_enc.state_dict().items()}

    causal_cfg = ModelConfig(
        backbone_name="tiny-qwen3-causal",
        backbone_type="llm2vec",
        enable_bidirectional=False,
    )
    bidir_cfg = ModelConfig(
        backbone_name="tiny-qwen3-llm2vec",
        backbone_type="llm2vec",
        enable_bidirectional=True,
    )

    causal_det = DualSignalDetector(causal_cfg, encoder=base_enc).eval()
    bidir_enc = _make_tiny_qwen3(vocab_size=512, attn_implementation="eager")
    bidir_enc.load_state_dict(init_state)
    bidir_det = DualSignalDetector(bidir_cfg, encoder=bidir_enc).eval()
    # Copy head weights so causal vs bidir differ strictly by attention mask.
    bidir_det.attn_pool.load_state_dict(causal_det.attn_pool.state_dict())
    bidir_det.doc_head.load_state_dict(causal_det.doc_head.state_dict())
    bidir_det.token_head.load_state_dict(causal_det.token_head.state_dict())

    assert bidir_det.n_unmasked_attn_modules == 2

    t_probe = 4
    t_future = t_probe + 5
    ids_a = torch.randint(4, 500, (1, 18))
    ids_b = ids_a.clone()
    ids_b[0, t_future] = (ids_b[0, t_future] + 17) % 490 + 4
    attn = torch.ones((1, 18), dtype=torch.long)
    cmask = torch.ones((1, 18), dtype=torch.float32)

    with torch.no_grad():
        hc_a = causal_det.encode_hidden(ids_a, attn)
        hc_b = causal_det.encode_hidden(ids_b, attn)
        _, lc_a = causal_det(ids_a, attn, cmask)
        _, lc_b = causal_det(ids_b, attn, cmask)

        hb_a = bidir_det.encode_hidden(ids_a, attn)
        hb_b = bidir_det.encode_hidden(ids_b, attn)
        _, lb_a = bidir_det(ids_a, attn, cmask)
        _, lb_b = bidir_det(ids_b, attn, cmask)

        # Also check padding invariance in bidirectional mode.
        attn_pad = torch.ones((1, 18), dtype=torch.long)
        attn_pad[0, 14:] = 0
        ids_p1 = ids_a.clone()
        ids_p2 = ids_a.clone()
        ids_p2[0, 16] = (ids_p2[0, 16] + 23) % 490 + 4
        hp1 = bidir_det.encode_hidden(ids_p1, attn_pad)
        hp2 = bidir_det.encode_hidden(ids_p2, attn_pad)

    causal_hidden_diff = float((hc_a[:, t_probe] - hc_b[:, t_probe]).abs().max().item())
    causal_logit_diff = float((lc_a[:, t_probe] - lc_b[:, t_probe]).abs().max().item())
    bidir_hidden_diff = float((hb_a[:, t_probe] - hb_b[:, t_probe]).abs().max().item())
    bidir_logit_diff = float((lb_a[:, t_probe] - lb_b[:, t_probe]).abs().max().item())
    pad_invariance_diff = float((hp1[:, t_probe] - hp2[:, t_probe]).abs().max().item())

    assert causal_hidden_diff == 0.0, f"Expected 0.0 causal hidden diff, got {causal_hidden_diff}"
    assert causal_logit_diff == 0.0, f"Expected 0.0 causal logit diff, got {causal_logit_diff}"
    assert bidir_hidden_diff > 1e-5, f"Expected bidir hidden diff > 1e-5, got {bidir_hidden_diff}"
    assert bidir_logit_diff > 1e-5, f"Expected bidir logit diff > 1e-5, got {bidir_logit_diff}"
    assert pad_invariance_diff == 0.0, f"Expected 0.0 pad invariance diff, got {pad_invariance_diff}"

    return {
        "track": "llm2vec-bidir-proof",
        "probe_pos": t_probe,
        "mutated_future_pos": t_future,
        "unmasked_attn_modules": bidir_det.n_unmasked_attn_modules,
        "causal_hidden_max_abs_diff": causal_hidden_diff,
        "causal_logit_max_abs_diff": causal_logit_diff,
        "bidir_hidden_max_abs_diff": round(bidir_hidden_diff, 6),
        "bidir_logit_max_abs_diff": round(bidir_logit_diff, 6),
        "bidir_pad_invariance_diff": pad_invariance_diff,
    }


def run_mntp_smoke() -> dict[str, Any]:
    """Verify Stage-1 MNTP shifted-label masking, finite loss, gradients, and weight updates."""
    torch.manual_seed(7)
    enc = _make_tiny_qwen3(vocab_size=512, attn_implementation="eager")
    model_cfg = ModelConfig(
        backbone_name="tiny-qwen3-llm2vec-offline",
        backbone_type="llm2vec",
        enable_bidirectional=True,
    )
    mntp_cfg = MNTPConfig(mask_prob=0.25, tie_lm_head=True, ignore_index=-100)
    model = MNTPModel(model_cfg, mntp_cfg, encoder=enc).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ids = torch.randint(4, 500, (2, 24))
    attn = torch.ones((2, 24), dtype=torch.long)
    attn[1, 18:] = 0
    cmask = attn.float()
    cmask[:, :2] = 0.0  # pretend prefix occupies first 2 tokens

    gen = torch.Generator().manual_seed(99)
    masked_ids, labels = apply_mntp_mask(
        ids,
        attn,
        content_mask=cmask,
        mask_token_id=3,
        vocab_size=512,
        mask_prob=mntp_cfg.mask_prob,
        ignore_index=mntp_cfg.ignore_index,
        generator=gen,
    )

    # Every non-ignored label at position `t - 1` must match original token at position `t`.
    active = labels != mntp_cfg.ignore_index
    n_masked = int(active.sum().item())
    assert n_masked > 0
    assert not bool(active[:, -1].any().item()), "Last position has no next token t"
    for b, t_prev in torch.nonzero(active, as_tuple=False).tolist():
        assert int(labels[b, t_prev].item()) == int(ids[b, t_prev + 1].item())

    before_w = model.encoder.layers[0].self_attn.q_proj.weight.detach().clone()
    out = model(input_ids=masked_ids, attention_mask=attn, labels=labels)
    assert out["logits"].shape == (2, 24, 512)
    assert torch.isfinite(out["loss"])

    opt.zero_grad(set_to_none=True)
    out["loss"].backward()
    grad_norm = sum(
        float(p.grad.detach().norm().item())
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    )
    assert grad_norm > 0.0
    opt.step()

    delta_w = float((model.encoder.layers[0].self_attn.q_proj.weight.detach() - before_w).abs().max().item())
    assert delta_w > 0.0

    return {
        "track": "qwen3-mntp-stage1",
        "n_masked_tokens": n_masked,
        "logits_shape": list(out["logits"].shape),
        "loss": round(float(out["loss"].item()), 6),
        "grad_norm_sum": round(grad_norm, 6),
        "weight_delta_q_proj": round(delta_w, 6),
        "tied_lm_head": model.lm_head.weight.data_ptr() == model.encoder.embed_tokens.weight.data_ptr(),
    }


def run_long_context_chunk_smoke() -> dict[str, Any]:
    """Verify `DualSignalDataset` chunking at `max_length=2048`, `stride=512`."""
    tokenizer = TinyCharTokenizer(vocab_size=512)
    long_text = "本研究探讨人工智能生成学术论文的检测方法。" * 220  # ~4,620 chars/tokens
    rec = PaperRecord(doc_id="long_doc_01", text=long_text, label=1, source_model="synthetic")
    prompt_cfg = PromptConfig(prompt_mode="paper")
    ds = DualSignalDataset(
        [rec],
        tokenizer,
        prompt_cfg=prompt_cfg,
        max_length=DEFAULT_MAX_LENGTH,
        stride=DEFAULT_STRIDE,
    )
    assert len(ds) >= 3, f"Expected >=3 chunks at 2048/512, got {len(ds)}"
    for sample in ds.samples:
        assert len(sample["input_ids"]) <= DEFAULT_MAX_LENGTH
    return {
        "track": "long-context-2048",
        "max_length": DEFAULT_MAX_LENGTH,
        "stride": DEFAULT_STRIDE,
        "prefix_tokens": len(ds.prefix_ids),
        "n_chunks": len(ds),
        "chunk_lengths": [int(len(s["input_ids"])) for s in ds.samples],
    }


def main() -> int:
    results = [
        run_smoke_mode("off", backbone="modernbert", attempt_onnx=True),
        run_smoke_mode("paper", backbone="modernbert", attempt_onnx=True),
        run_smoke_mode("paper", backbone="qwen3-llm2vec", attempt_onnx=True),
        run_bidirectionality_proof(),
        run_mntp_smoke(),
        run_long_context_chunk_smoke(),
    ]
    for res in results:
        print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
