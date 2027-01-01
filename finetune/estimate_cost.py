"""FLOPs, VRAM, wall-clock runtime, and cloud cost estimator at seq_len=2048 (bf16).

Modern candidates (evaluated at `seq_len=2048`, `bf16`):
- `jhu-clsp/mmBERT-base` (307M, 22L, H=768, FFN=1152 GeGLU, A=12, V=256k, ~1.15x CJK fertility,
  ModernBERT alternating 1:2 global:sliding-128 attention)
- `jhu-clsp/mmBERT-small` (140M, 22L, H=384, FFN=1152 GeGLU, A=6, V=256k, ~1.15x CJK fertility)
- `Qwen/Qwen3-0.6B-Base` (596M LLM2Vec, 28L, H=1024, FFN=3072 SwiGLU, A=16, KV=8, V=151,936,
  ~1.0x CJK fertility; reports BOTH direct FT and Stage-1 MNTP warmup + Stage-2 FT)

Legacy comparison:
- `BAAI/bge-m3` (568M XLM-R, 24L, H=1024, FFN=4096, A=16, V=250,002, ~1.5x CJK fertility)

Hardware:
- NVIDIA A100 80GB (~312 TFLOPS bf16 peak, ~$2.00/hr typical cloud)
- NVIDIA L4 24GB (~121 TFLOPS bf16 peak, ~$0.65/hr typical cloud)

Base paper corpus token counts (in Qwen-equivalent tokens before backbone fertility multiplier):
- 500 papers ≈ 2.75M Qwen tokens
- 1,000 papers ≈ 5.5M Qwen tokens
- 10,000 papers ≈ 55.0M Qwen tokens
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    backbone_type: str  # "encoder" | "llm2vec" | "legacy-encoder"
    params_m: float
    layers: int
    hidden: int
    ffn: int
    heads: int
    vocab: int
    max_ctx: int
    train_seq_len: int
    cjk_fertility: float
    global_attn_frac: float = 1.0
    local_window: int = 0
    lora_trainable_frac: float = 0.012
    supports_mntp: bool = False


@dataclass(frozen=True)
class GpuSpec:
    name: str
    vram_gb: float
    bf16_tflops_peak: float
    mfu: float
    usd_per_hour: float
    budget_hours: Optional[float] = None


@dataclass(frozen=True)
class CorpusSpec:
    label: str
    n_papers: int
    base_qwen_tokens: int
    ft_epochs: int = 5
    mntp_epochs: int = 1


BACKBONES: tuple[BackboneSpec, ...] = (
    BackboneSpec(
        name="jhu-clsp/mmBERT-base",
        backbone_type="encoder",
        params_m=307.0,
        layers=22,
        hidden=768,
        ffn=1152,
        heads=12,
        vocab=256_000,
        max_ctx=8192,
        train_seq_len=2048,
        cjk_fertility=1.15,
        global_attn_frac=1.0 / 3.0,  # ModernBERT: 1 full : 2 sliding-128
        local_window=128,
        lora_trainable_frac=0.012,
        supports_mntp=False,
    ),
    BackboneSpec(
        name="jhu-clsp/mmBERT-small",
        backbone_type="encoder",
        params_m=140.0,
        layers=22,
        hidden=384,
        ffn=1152,
        heads=6,
        vocab=256_000,
        max_ctx=8192,
        train_seq_len=2048,
        cjk_fertility=1.15,
        global_attn_frac=1.0 / 3.0,
        local_window=128,
        lora_trainable_frac=0.015,
        supports_mntp=False,
    ),
    BackboneSpec(
        name="Qwen/Qwen3-0.6B-Base",
        backbone_type="llm2vec",
        params_m=596.0,
        layers=28,
        hidden=1024,
        ffn=3072,
        heads=16,
        vocab=151_936,
        max_ctx=32768,
        train_seq_len=2048,
        cjk_fertility=1.00,
        global_attn_frac=1.0,
        local_window=0,
        lora_trainable_frac=0.017,  # r=16 Q/K/V/O + gate/up/down
        supports_mntp=True,
    ),
    BackboneSpec(
        name="BAAI/bge-m3 (legacy)",
        backbone_type="legacy-encoder",
        params_m=568.0,
        layers=24,
        hidden=1024,
        ffn=4096,
        heads=16,
        vocab=250_002,
        max_ctx=8192,
        train_seq_len=2048,
        cjk_fertility=1.50,
        global_attn_frac=1.0,
        local_window=0,
        lora_trainable_frac=0.010,
        supports_mntp=False,
    ),
)

GPUS: tuple[GpuSpec, ...] = (
    GpuSpec(
        name="A100 80GB",
        vram_gb=80.0,
        bf16_tflops_peak=312.0,
        mfu=0.38,
        usd_per_hour=2.00,
    ),
    GpuSpec(
        name="L4 24GB",
        vram_gb=24.0,
        bf16_tflops_peak=121.0,
        mfu=0.32,
        usd_per_hour=0.65,
    ),
)

CORPORA: tuple[CorpusSpec, ...] = (
    CorpusSpec(label="500 papers", n_papers=500, base_qwen_tokens=2_750_000, ft_epochs=5, mntp_epochs=1),
    CorpusSpec(label="1,000 papers", n_papers=1_000, base_qwen_tokens=5_500_000, ft_epochs=5, mntp_epochs=1),
    CorpusSpec(label="10,000 papers", n_papers=10_000, base_qwen_tokens=55_000_000, ft_epochs=3, mntp_epochs=1),
)

BYTES_PER_GB = 1024.0 ** 3


def _effective_attn_span(spec: BackboneSpec) -> float:
    """Average attention span per token accounting for alternating global/sliding layers."""
    s = float(spec.train_seq_len)
    if spec.global_attn_frac >= 0.999 or spec.local_window <= 0:
        return s
    return spec.global_attn_frac * s + (1.0 - spec.global_attn_frac) * min(s, float(spec.local_window))


def forward_flops_per_token(spec: BackboneSpec, *, include_lm_head: bool = False) -> float:
    """Transformer forward FLOPs per token: linear matmuls + attention (+ optional LM head for MNTP)."""
    emb_params = spec.vocab * spec.hidden
    non_emb_params = max(0.0, spec.params_m * 1e6 - emb_params)
    eff_span = _effective_attn_span(spec)
    attn_flops_per_tok = 4.0 * spec.layers * spec.hidden * eff_span
    lm_head_flops = (2.0 * spec.hidden * spec.vocab) if include_lm_head else 0.0
    return 2.0 * non_emb_params + attn_flops_per_tok + lm_head_flops


def estimate_vram_gb(
    spec: BackboneSpec,
    *,
    micro_batch: int,
    method: str,
    grad_ckpt: bool,
    include_lm_head: bool = False,
) -> dict[str, float]:
    """Estimate training VRAM (bf16 weights + grads + AdamW fp32 states + activations)."""
    n_params = spec.params_m * 1e6
    trainable = n_params if method == "full" else n_params * spec.lora_trainable_frac

    weights_gb = (n_params * 2.0) / BYTES_PER_GB
    grads_gb = (trainable * 2.0) / BYTES_PER_GB
    optim_gb = (trainable * 12.0) / BYTES_PER_GB

    b = micro_batch
    s = spec.train_seq_len
    h = spec.hidden
    a = spec.heads
    l_cnt = spec.layers
    eff_span = _effective_attn_span(spec)

    # Linear intermediates + attention matrix (bf16 + softmax/dropout buffer).
    act_per_layer = b * s * ((10.0 * h + 2.0 * spec.ffn) * 2.0 + 4.0 * a * eff_span)
    if grad_ckpt:
        activations_bytes = l_cnt * (b * s * h * 2.0) + act_per_layer
    else:
        activations_bytes = l_cnt * act_per_layer

    # For MNTP, account for peak logits tensor [b, s, vocab] in bf16/fp32 CE (chunked or full).
    if include_lm_head:
        activations_bytes += b * s * spec.vocab * 2.0

    activations_gb = activations_bytes / BYTES_PER_GB
    subtotal = weights_gb + grads_gb + optim_gb + activations_gb
    total_gb = subtotal * 1.15 + 1.5
    return {
        "weights_gb": round(weights_gb, 2),
        "grads_gb": round(grads_gb, 2),
        "optim_gb": round(optim_gb, 2),
        "activations_gb": round(activations_gb, 2),
        "total_gb": round(total_gb, 2),
    }


def choose_micro_batch(
    spec: BackboneSpec,
    gpu: GpuSpec,
    method: str,
    grad_ckpt: bool,
    *,
    include_lm_head: bool = False,
) -> tuple[int, dict[str, float]]:
    """Pick largest power-of-two micro-batch that fits comfortably in VRAM."""
    candidates = [16, 8, 4, 2, 1]
    chosen = 1
    mem = estimate_vram_gb(spec, micro_batch=1, method=method, grad_ckpt=grad_ckpt, include_lm_head=include_lm_head)
    for mb in candidates:
        cand_mem = estimate_vram_gb(spec, micro_batch=mb, method=method, grad_ckpt=grad_ckpt, include_lm_head=include_lm_head)
        if cand_mem["total_gb"] <= gpu.vram_gb * 0.92:
            return mb, cand_mem
    return chosen, mem


def compute_estimate(
    spec: BackboneSpec,
    gpu: GpuSpec,
    corpus: CorpusSpec,
    *,
    method: str,
    grad_ckpt: bool,
    stage: str = "finetune",
    budget_hours: Optional[float] = None,
) -> dict[str, Any]:
    """Compute FLOPs, VRAM, throughput, runtime, and cloud cost for `stage` ('finetune' | 'mntp')."""
    is_mntp = stage == "mntp"
    micro_batch, mem = choose_micro_batch(spec, gpu, method, grad_ckpt, include_lm_head=is_mntp)
    fits_vram = mem["total_gb"] <= gpu.vram_gb * 0.95

    fwd_flops = forward_flops_per_token(spec, include_lm_head=is_mntp)
    base_mult = 3.0 if method == "full" else 2.35
    if grad_ckpt:
        base_mult += 1.0
    train_flops_per_tok = fwd_flops * base_mult

    effective_tflops = gpu.bf16_tflops_peak * gpu.mfu
    tok_per_sec = (effective_tflops * 1e12) / train_flops_per_tok

    epochs = corpus.mntp_epochs if is_mntp else corpus.ft_epochs
    backbone_tokens = int(round(corpus.base_qwen_tokens * spec.cjk_fertility))
    total_train_tokens = backbone_tokens * epochs
    total_flops = total_train_tokens * train_flops_per_tok
    runtime_sec = (total_train_tokens / tok_per_sec) * 1.15
    runtime_hours = runtime_sec / 3600.0
    cost_usd = runtime_hours * gpu.usd_per_hour

    eff_budget = budget_hours if budget_hours is not None else gpu.budget_hours
    if eff_budget is not None:
        if eff_budget <= 0:
            raise ValueError(f"budget_hours must be positive, got {eff_budget}.")
        budget_pct: Optional[float] = round((runtime_hours / eff_budget) * 100.0, 2)
        fits_budget: Optional[bool] = runtime_hours <= eff_budget
    else:
        budget_pct = None
        fits_budget = None

    return {
        "backbone": spec.name,
        "backbone_type": spec.backbone_type,
        "stage": stage,
        "params_m": spec.params_m,
        "seq_len": spec.train_seq_len,
        "cjk_fertility": spec.cjk_fertility,
        "gpu": gpu.name,
        "method": method,
        "grad_ckpt": grad_ckpt,
        "micro_batch": micro_batch,
        "vram_gb": mem["total_gb"],
        "vram_breakdown": mem,
        "fits_vram": fits_vram,
        "fwd_gflops_per_tok": round(fwd_flops / 1e9, 3),
        "train_gflops_per_tok": round(train_flops_per_tok / 1e9, 3),
        "tok_per_sec": int(round(tok_per_sec)),
        "corpus": corpus.label,
        "n_papers": corpus.n_papers,
        "tokens": backbone_tokens,
        "epochs": epochs,
        "total_pflops": round(total_flops / 1e15, 3),
        "runtime_min": round(runtime_sec / 60.0, 2),
        "runtime_hours": round(runtime_hours, 4),
        "cost_usd": round(cost_usd, 3),
        "budget_pct": budget_pct,
        "fits_budget": fits_budget,
    }


def generate_all_estimates(
    *,
    budget_hours: Optional[float] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return `(finetune_rows, llm2vec_mntp_plus_ft_rows)` at `seq_len=2048`."""
    ft_rows: list[dict[str, Any]] = []
    combined_rows: list[dict[str, Any]] = []

    for spec in BACKBONES:
        for gpu in GPUS:
            for method in ("full", "lora"):
                grad_ckpt = True  # Recommended default at seq_len=2048 (especially L4 24GB).
                for corpus in CORPORA:
                    ft = compute_estimate(
                        spec,
                        gpu,
                        corpus,
                        method=method,
                        grad_ckpt=grad_ckpt,
                        stage="finetune",
                        budget_hours=budget_hours,
                    )
                    ft_rows.append(ft)
                    if spec.supports_mntp:
                        mntp = compute_estimate(
                            spec,
                            gpu,
                            corpus,
                            method=method,
                            grad_ckpt=grad_ckpt,
                            stage="mntp",
                            budget_hours=budget_hours,
                        )
                        tot_hours = ft["runtime_hours"] + mntp["runtime_hours"]
                        tot_cost = ft["cost_usd"] + mntp["cost_usd"]
                        eff_budget = budget_hours if budget_hours is not None else gpu.budget_hours
                        if eff_budget is not None:
                            if eff_budget <= 0:
                                raise ValueError(f"budget_hours must be positive, got {eff_budget}.")
                            comb_budget_pct: Optional[float] = round((tot_hours / eff_budget) * 100.0, 2)
                            comb_fits_budget: Optional[bool] = tot_hours <= eff_budget
                            comb_fits = bool(mntp["fits_vram"] and ft["fits_vram"] and comb_fits_budget)
                        else:
                            comb_budget_pct = None
                            comb_fits_budget = None
                            comb_fits = bool(mntp["fits_vram"] and ft["fits_vram"])
                        combined_rows.append(
                            {
                                "backbone": spec.name,
                                "gpu": gpu.name,
                                "method": method,
                                "grad_ckpt": grad_ckpt,
                                "seq_len": spec.train_seq_len,
                                "corpus": corpus.label,
                                "n_papers": corpus.n_papers,
                                "mntp_min": mntp["runtime_min"],
                                "mntp_vram_gb": mntp["vram_gb"],
                                "ft_min": ft["runtime_min"],
                                "ft_vram_gb": ft["vram_gb"],
                                "total_hours": round(tot_hours, 4),
                                "total_min": round(tot_hours * 60.0, 2),
                                "total_cost_usd": round(tot_cost, 3),
                                "budget_pct": comb_budget_pct,
                                "fits_budget": comb_fits_budget,
                                "fits": comb_fits,
                            }
                        )
    return ft_rows, combined_rows


def _fmt_time(minutes: float) -> str:
    return f"{minutes:.1f}m" if minutes < 60.0 else f"{minutes / 60.0:.2f}h"


def format_markdown_tables(
    ft_rows: list[dict[str, Any]],
    combined_rows: list[dict[str, Any]],
    *,
    show_budget: Optional[bool] = None,
) -> str:
    include_budget = (
        show_budget
        if show_budget is not None
        else (
            any(r.get("budget_pct") is not None for r in ft_rows)
            or any(c.get("budget_pct") is not None for c in combined_rows)
        )
    )

    if include_budget:
        lines = [
            "## Direct Fine-Tuning (`seq_len=2048`, `bf16`, `grad_ckpt=on`)",
            "",
            "| Backbone | Fert. | GPU | Method | MB | VRAM (GB) | tok/s | Corpus (ep) | Time | Est. Cost | % Budget | Fit |",
            "|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|:---:|",
        ]
        for r in ft_rows:
            fits_budget = True if r["fits_budget"] is None else bool(r["fits_budget"])
            fit_str = "YES" if (r["fits_vram"] and fits_budget) else ("OOM" if not r["fits_vram"] else "OVER")
            pct_str = f"{r['budget_pct']:.2f}%" if r["budget_pct"] is not None else "n/a"
            lines.append(
                f"| {r['backbone']} | {r['cjk_fertility']:.2f}x | {r['gpu']} | {r['method']} | {r['micro_batch']} | "
                f"{r['vram_gb']:.1f} | {r['tok_per_sec']:,} | {r['n_papers']:,}p ({r['epochs']}ep) | "
                f"{_fmt_time(r['runtime_min'])} | ${r['cost_usd']:.2f} | {pct_str} | {fit_str} |"
            )

        lines.extend([
            "",
            "## LLM2Vec Two-Stage: MNTP Warmup (1ep) + Fine-Tuning (`seq_len=2048`, `bf16`, `grad_ckpt=on`)",
            "",
            "| Backbone | GPU | Method | Corpus | MNTP (1ep) | MNTP VRAM | FT | Total Time | Est. Cost | % Budget | Fit |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for c in combined_rows:
            fit_str = "YES" if c["fits"] else "OVER/OOM"
            pct_str = f"{c['budget_pct']:.2f}%" if c["budget_pct"] is not None else "n/a"
            lines.append(
                f"| {c['backbone']} | {c['gpu']} | {c['method']} | {c['corpus']} | "
                f"{_fmt_time(c['mntp_min'])} | {c['mntp_vram_gb']:.1f}G | {_fmt_time(c['ft_min'])} | "
                f"{_fmt_time(c['total_min'])} | ${c['total_cost_usd']:.2f} | {pct_str} | {fit_str} |"
            )
    else:
        lines = [
            "## Direct Fine-Tuning (`seq_len=2048`, `bf16`, `grad_ckpt=on`)",
            "",
            "| Backbone | Fert. | GPU | Method | MB | VRAM (GB) | tok/s | Corpus (ep) | Time | Est. Cost | Fit |",
            "|---|---:|---|---|---:|---:|---:|---|---:|---:|:---:|",
        ]
        for r in ft_rows:
            fit_str = "YES" if r["fits_vram"] else "OOM"
            lines.append(
                f"| {r['backbone']} | {r['cjk_fertility']:.2f}x | {r['gpu']} | {r['method']} | {r['micro_batch']} | "
                f"{r['vram_gb']:.1f} | {r['tok_per_sec']:,} | {r['n_papers']:,}p ({r['epochs']}ep) | "
                f"{_fmt_time(r['runtime_min'])} | ${r['cost_usd']:.2f} | {fit_str} |"
            )

        lines.extend([
            "",
            "## LLM2Vec Two-Stage: MNTP Warmup (1ep) + Fine-Tuning (`seq_len=2048`, `bf16`, `grad_ckpt=on`)",
            "",
            "| Backbone | GPU | Method | Corpus | MNTP (1ep) | MNTP VRAM | FT | Total Time | Est. Cost | Fit |",
            "|---|---|---|---|---:|---:|---:|---:|---:|:---:|",
        ])
        for c in combined_rows:
            fit_str = "YES" if c["fits"] else "OOM"
            lines.append(
                f"| {c['backbone']} | {c['gpu']} | {c['method']} | {c['corpus']} | "
                f"{_fmt_time(c['mntp_min'])} | {c['mntp_vram_gb']:.1f}G | {_fmt_time(c['ft_min'])} | "
                f"{_fmt_time(c['total_min'])} | ${c['total_cost_usd']:.2f} | {fit_str} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Estimate 2048-ctx FLOPs, VRAM, runtime, and cost for <1B models.")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of markdown tables.")
    p.add_argument(
        "--budget-hours",
        type=float,
        default=None,
        help="Optional GPU time budget in hours (adds %% Budget and budget fit checks).",
    )
    args = p.parse_args(argv)

    ft_rows, combined_rows = generate_all_estimates(budget_hours=args.budget_hours)
    if args.json:
        print(
            json.dumps(
                {
                    "seq_len": 2048,
                    "budget_hours": args.budget_hours,
                    "backbones": [asdict(b) for b in BACKBONES],
                    "gpus": [asdict(g) for g in GPUS],
                    "finetune_rows": ft_rows,
                    "llm2vec_combined_rows": combined_rows,
                },
                indent=2,
            )
        )
        return 0

    budget_note = f" {args.budget_hours:g}h budget;" if args.budget_hours is not None else ""
    print("# Modern `<1B` & LLM2Vec Cost Estimates (`seq_len=2048`, `bf16`)\n")
    print(
        f"Assumptions: A100 80GB = 312 TFLOPS bf16, 38% MFU, $2.00/hr; "
        f"L4 24GB = 121 TFLOPS bf16, 32% MFU, $0.65/hr;{budget_note} +15% eval/checkpoint overhead.\n"
    )
    print(format_markdown_tables(ft_rows, combined_rows, show_budget=(args.budget_hours is not None)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
