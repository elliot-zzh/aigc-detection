# Modern `<1B` & LLM2Vec Dual-Signal AIGC Detector Fine-Tuning

Self-contained PyTorch subproject for distilling **`qwen3.5-4b-contrast`** (`delta_neg_fdg_norm` / `delta_lrr` / `neg_fdg_norm`) and optional **`aigc-human-labels-v1`** human annotations into a modern `<1B` long-context (`2048`-token default) model deployable in **`web_webgpu/`** via ONNX Runtime Web.

> **Offline & portability note**: Training defaults to `local_files_only=True`. No hardcoded user paths or private dataset filenames appear in code; pass manifest, teacher JSONL, and human-label paths via CLI flags or config JSON.

## Verified 2025–2026 Candidate Backbones

Evaluated against `transformers 5.27.1` (native `ModernBertConfig`/`ModernBertModel`, `Qwen3Config`/`Qwen3Model`, `Gemma3Config`/`Gemma3TextModel` all verified present), native **≥2k context**, modern **CJK tokenization**, and **ONNX / Transformers.js WebGPU** compatibility:

| Model (HF Repo ID) | Track / Params | Arch Era | Tokenizer & CJK Fertility | Native Ctx | Teacher Alignment | ONNX / WebGPU Support & Est. Size | Verdict |
|---|---:|---|---|---:|---|---|---|
| **`jhu-clsp/mmBERT-base`** *(default)* | Encoder, **307M** (110M non-emb) | 2025 ModernBERT (RoPE, GeGLU, 1:2 global/sliding-128 attn) | Gemma-2 256k SPM-BPE; 1,800+ langs, **~1.15×** CJK | **8,192** | Good (different family; relies on span overlap) | Official `onnx-community/mmBERT-base-ONNX`; ~615 MB FP16 / ~310 MB INT8 | **Primary encoder rec** |
| **`jhu-clsp/mmBERT-small`** | Encoder, **140M** (42M non-emb) | 2025 ModernBERT | Gemma-2 256k SPM-BPE; 1,800+ langs, **~1.15×** CJK | **8,192** | Good | Official `onnx-community/mmBERT-small-ONNX`; ~280 MB FP16 / ~145 MB INT8 | **Lightest WebGPU rec** |
| `Alibaba-NLP/gte-multilingual-base` | Encoder, **305M** | 2024–25 Transformer++ (RoPE, GLU, post-LN) | XLM-R 250k SPM (70+ langs, ~1.5× CJK) | **8,192** | Good | Native `transformers >= 5.18`; ~610 MB FP16 / ~305 MB INT8 | Strong alternative |
| `EuroBERT/EuroBERT-210m` / `EuroBERT-610m` | Encoder, **210M / 610M** | 2025 Llama-3-style bidir encoder (RoPE, SwiGLU, RMSNorm) | Llama-3 128k BPE (15 langs incl. Chinese) | **8,192** | Good | Custom `eurobert` model type (`trust_remote_code`); ~420 MB / ~1.2 GB FP16 | Viable; less standard WebGPU kernel path |
| **`Qwen/Qwen3-0.6B-Base`** | LLM2Vec, **596M** (0.44B non-emb) | 2025 Qwen3 (RoPE, GQA 16Q/8KV, SwiGLU, RMSNorm) | Qwen3 151,936 BPE, **~1.00×** CJK (best alignment) | **32,768** | **Highest** (same Qwen family prior) | Single-pass bidir ONNX (`use_cache=False`, no KV cache); `onnx-community/Qwen3-0.6B-ONNX` exists (~1.2 GB FP16 / ~560 MB q4f16) | **Primary LLM2Vec rec** |
| `Qwen/Qwen3-Embedding-0.6B` | LLM2Vec / Embedding, **596M** | 2025 Qwen3 | Qwen3 152k BPE, ~1.00× CJK | **32,768** | High (already contrastive-tuned for retrieval) | `Qwen3-Embedding-0.6B-ONNX` (~1.2 GB FP16 / ~560 MB q4f16) | Useful init for doc-level; verify token-level head |
| `Qwen/Qwen3.5-0.8B-Base` | Multimodal hybrid, **873M** | 2026 hybrid **3:1 Gated DeltaNet** (18 linear + 6 full attn) + vision | Qwen3.5 248,320 vocab | **262,144** | Same gen as teacher | Heavy VLM wrapper; linear recurrent DeltaNet is **strictly causal** & awkward for bidir LLM2Vec / WebGPU | **Skip** for LLM2Vec WebGPU |
| `google/gemma-3-270m` | Causal `<1B`, **270M** (100M non-emb) | 2025 Gemma 3 (5:1 local-512 / global attn) | Gemma 3 262k vocab (140+ langs) | **32,768** | Medium (different family; gated HF license) | Smallest base LLM (~540 MB FP16 / ~270 MB INT8) | Interesting compact LLM2Vec experiment |

### Audit of Previously Recommended Legacy Models

- **`BAAI/bge-m3` (568M, 8,192 ctx)** — **Deprecated as primary recommendation**: built on the **2019 XLM-RoBERTa** architecture and **2019 250k SentencePiece vocab** (~1.5× CJK subword fertility). At `seq_len=2048` on 10k papers it is **~4× slower** than `mmBERT-base` and even slightly slower than `Qwen3-0.6B-Base` despite having fewer parameters.
- **`FacebookAI/xlm-roberta-base` (278M, 512 ctx)** — **Disqualified**: 2019 architecture and **512 max context length**, failing the ~2k long-context requirement.

## LLM2Vec vs Modern Encoder: Pros & Cons

| Dimension | Modern Encoder (`mmBERT-base` / `small`) | LLM2Vec (`Qwen3-0.6B-Base`, bidir) |
|---|---|---|
| **Native bidirectionality** | Yes — pre-trained with MLM on full bidirectional context | No — requires causal unmasking (`is_causal=False` + 4D mask) + optional Stage-1 **MNTP** warmup |
| **Teacher alignment (`qwen3.5-4b-contrast`)** | Different tokenizer/pretraining family; relies on char-offset span projection | Same Qwen family tokenization (~1.00× CJK fertility) and strong Chinese academic prior |
| **Training speed (`seq_len=2048`)** | **Very fast** (33.5m A100 / 1.71h L4 for 10k papers on `mmBERT-base`) | Moderate (1.98h A100 direct FT; 2.83h with 1ep MNTP warmup) |
| **Browser download & WebGPU latency** | **Smallest & fastest** (`~145–310 MB` INT8; alternating local/global attn) | Larger (`~560 MB` q4f16 / `~600 MB` INT8 / `~1.2 GB` FP16; full 28L attn) |
| **Adaptation risk** | Low — stable out-of-the-box classification/token-tagging convergence | Medium — direct FT works, but MNTP warmup reduces representation shock from unmasking |
| **Export complexity** | Standard `AutoModel` ONNX export (already supported in `onnx-community`) | Single-pass `use_cache=False`, eager 4D additive mask (no KV cache needed) |

**Practical recommendation**: Start with **`mmBERT-base`** (`--preset mmbert-base`) as the fast, low-risk baseline and **`mmBERT-small`** for ultra-fast WebGPU delivery. Run **`Qwen3-0.6B-Base` LLM2Vec** (`--preset qwen3-0.6b-llm2vec`, comparing direct FT vs MNTP warmup + FT) as the high-capacity teacher-aligned challenger.

## Dual-Signal Architecture & Multi-Task Loss

- **Document head (`doc_logit`: `[B]`)**: Masked additive attention pooling strictly over *content* tokens (`content_mask`, excluding optional prompt prefix, special tokens, and padding) -> `LayerNorm -> Dropout -> Linear(H, 1)`.
- **Token head (`token_logits`: `[B, L]`)**: Per-token `LayerNorm -> Linear(H, H/2) -> GELU -> Dropout -> Linear(H/2, 1)`.
- **Prompt prefix (`prompt_mode: "off" | "paper" | "custom"`)**: Optional prefix matching `qwen3.5-4b-contrast`, masked to `0` in `content_mask`.
- **Default window**: `max_length = 2048`, `stride = 512` (synced with `web_webgpu/src/webgpuAdapter.ts`).
- **LLM2Vec bidirectional unmasking (no global monkey-patching)**:
  - `enable_bidirectional_attention(encoder)` sets `config.use_cache = False` and `submodule.is_causal = False` on the model instance only.
  - `build_bidirectional_attention_mask(attention_mask, dtype)` builds an explicit 4D additive `[B, 1, L, L]` mask (finite `-1e4` / `-1e9` floors) passed per layer type (`dict` mapping for `transformers >= 5.x` `Qwen3Model`). Works identically in PyTorch eager/SDPA and single-pass ONNX export.

$$\mathcal{L} = w_{\text{doc}}\mathcal{L}_{\text{doc}} + w_{\text{teacher}}\mathcal{L}_{\text{teacher}} + w_{\text{human}}\mathcal{L}_{\text{human}} + w_{\text{consist}}\mathcal{L}_{\text{consist}}$$

- **$\mathcal{L}_{\text{teacher}}$**: Masked Huber/MSE aligning `token_logits` to `qwen3.5-4b-contrast` spans (`delta_neg_fdg_norm`, `delta_lrr`, or `neg_fdg_norm`).
- **$\mathcal{L}_{\text{human}}$** (optional, default weight `2.0`): Masked Huber/BCE against `aigc-human-labels-v1` annotations (`sub_sentences` `0–5` -> `[0, 1]`, `paragraphs` `0–10` -> `[0, 1]`).
- **$\mathcal{L}_{\text{consist}}$**: MIL consistency BCE linking masked `sigmoid(token_logits)` (`mean` / `topk_mean` / `hybrid`) to `is_ai`.

## Module Layout

- `finetune/config.py` — `ModelConfig`, `PromptConfig`, `LossConfig`, `MNTPConfig`, `TrainConfig`, and verified `BACKBONE_PRESETS` (`mmbert-base`, `mmbert-small`, `gte-multilingual-base`, `qwen3-0.6b-llm2vec`).
- `finetune/model.py` — `DualSignalDetector`, `MaskedAttentionPool`, `detect_backbone_type`, `enable_bidirectional_attention`, `build_bidirectional_attention_mask`, and `compute_multitask_loss`.
- `finetune/mntp.py` — Stage-1 LLM2Vec **MNTP** (`apply_mntp_mask` predicting masked token `t` from `h_{t-1}`, `MNTPModel` with tied/untied LM head).
- `finetune/dataset.py` — Manifest (`genre == "paper"`), teacher JSONL, and `aigc-human-labels-v1` loaders, sliding windows (`max_length=2048`, `stride=512`), stratified & LOMO splits.
- `finetune/train.py` — Unified CLI supporting `--stage finetune|mntp`, `--preset`, `--backbone-type`, `--init-encoder`, AMP, grad accumulation, and document-level AUROC checkpointing.
- `finetune/export_onnx.py` — Single-pass ONNX export (`use_cache=False`, eager 4D masks, no KV cache) + `webgpu_config.json` (`max_length: 2048`, `stride: 512`, `backbone_type`, `bidirectional`).
- `finetune/estimate_cost.py` — 2048-ctx FLOPs, VRAM, throughput, and cloud cost estimator.
- `finetune/smoke_test.py` — Strictly offline CPU smoke tests (tiny `ModernBertConfig`, tiny `Qwen3Config` bidirectionality proof, MNTP Stage-1, and 2048-ctx chunking).

## Workflows

### A. Modern Encoder (`mmBERT-base`, single-stage)

```bash
.venv/bin/python -m finetune.train \
  --stage finetune \
  --preset mmbert-base \
  --manifest data/manifest.jsonl \
  --teacher results/teacher_qwen35_contrast.jsonl \
  --human-labels data/human_labels \
  --prompt-mode paper \
  --max-length 2048 \
  --stride 512 \
  --amp-dtype bf16 \
  --grad-ckpt \
  --output-dir results/finetune_mmbert_base

.venv/bin/python -m finetune.export_onnx \
  --checkpoint results/finetune_mmbert_base/best_model.pt \
  --output-dir results/finetune_mmbert_base/onnx \
  --quantize int8
```

### B. LLM2Vec (`Qwen3-0.6B-Base`, Stage-1 MNTP + Stage-2 Finetune)

```bash
# Stage 1: Bidirectional MNTP warmup (optional; skip to test direct FT)
.venv/bin/python -m finetune.train \
  --stage mntp \
  --preset qwen3-0.6b-llm2vec \
  --manifest data/manifest.jsonl \
  --max-length 2048 \
  --stride 512 \
  --epochs 1 \
  --amp-dtype bf16 \
  --grad-ckpt \
  --output-dir results/qwen3_mntp

# Stage 2: Dual-signal fine-tuning initialized from MNTP encoder
.venv/bin/python -m finetune.train \
  --stage finetune \
  --preset qwen3-0.6b-llm2vec \
  --init-encoder results/qwen3_mntp/best_mntp_encoder.pt \
  --manifest data/manifest.jsonl \
  --teacher results/teacher_qwen35_contrast.jsonl \
  --human-labels data/human_labels \
  --prompt-mode paper \
  --max-length 2048 \
  --stride 512 \
  --amp-dtype bf16 \
  --grad-ckpt \
  --output-dir results/finetune_qwen3_llm2vec

# Single-pass bidirectional ONNX export (use_cache=False, no KV cache)
.venv/bin/python -m finetune.export_onnx \
  --checkpoint results/finetune_qwen3_llm2vec/best_model.pt \
  --output-dir results/finetune_qwen3_llm2vec/onnx \
  --quantize int8
```

## Compute, VRAM & Cost Estimates (`seq_len=2048`, `bf16`)

Generated verbatim by `.venv/bin/python finetune/estimate_cost.py`:

Assumptions: A100 80GB = 312 TFLOPS `bf16`, 38% MFU, \$2.00/hr, **30h budget**; L4 24GB = 121 TFLOPS `bf16`, 32% MFU, \$0.65/hr, **100h budget**; +15% eval/checkpoint overhead. Base paper corpus sizes in Qwen-equivalent tokens: 134p ≈ 737k, 1,000p ≈ 5.5M, 10,000p ≈ 55.0M (multiplied by each backbone's CJK fertility).

### Direct Fine-Tuning (`seq_len=2048`, `bf16`, `grad_ckpt=on`)

| Backbone | Fert. | GPU | Method | MB | VRAM (GB) | tok/s | Corpus (ep) | Time | Est. Cost | % Budget | Fit |
|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|:---:|
| jhu-clsp/mmBERT-base | 1.15x | A100 80GB | full | 16 | 9.9 | 108,695 | 134p (5ep) | 0.8m | \$0.03 | 0.04% | YES |
| jhu-clsp/mmBERT-base | 1.15x | A100 80GB | full | 16 | 9.9 | 108,695 | 1,000p (5ep) | 5.6m | \$0.19 | 0.31% | YES |
| jhu-clsp/mmBERT-base | 1.15x | A100 80GB | full | 16 | 9.9 | 108,695 | 10,000p (3ep) | 33.5m | \$1.11 | 1.86% | YES |
| jhu-clsp/mmBERT-base | 1.15x | A100 80GB | lora | 16 | 5.4 | 129,786 | 134p (5ep) | 0.6m | \$0.02 | 0.03% | YES |
| jhu-clsp/mmBERT-base | 1.15x | A100 80GB | lora | 16 | 5.4 | 129,786 | 1,000p (5ep) | 4.7m | \$0.16 | 0.26% | YES |
| jhu-clsp/mmBERT-base | 1.15x | A100 80GB | lora | 16 | 5.4 | 129,786 | 10,000p (3ep) | 28.0m | \$0.93 | 1.56% | YES |
| jhu-clsp/mmBERT-base | 1.15x | L4 24GB | full | 16 | 9.9 | 35,498 | 134p (5ep) | 2.3m | \$0.03 | 0.04% | YES |
| jhu-clsp/mmBERT-base | 1.15x | L4 24GB | full | 16 | 9.9 | 35,498 | 1,000p (5ep) | 17.1m | \$0.18 | 0.28% | YES |
| jhu-clsp/mmBERT-base | 1.15x | L4 24GB | full | 16 | 9.9 | 35,498 | 10,000p (3ep) | 1.71h | \$1.11 | 1.71% | YES |
| jhu-clsp/mmBERT-base | 1.15x | L4 24GB | lora | 16 | 5.4 | 42,386 | 134p (5ep) | 1.9m | \$0.02 | 0.03% | YES |
| jhu-clsp/mmBERT-base | 1.15x | L4 24GB | lora | 16 | 5.4 | 42,386 | 1,000p (5ep) | 14.3m | \$0.15 | 0.24% | YES |
| jhu-clsp/mmBERT-base | 1.15x | L4 24GB | lora | 16 | 5.4 | 42,386 | 10,000p (3ep) | 1.43h | \$0.93 | 1.43% | YES |
| jhu-clsp/mmBERT-small | 1.15x | A100 80GB | full | 16 | 5.6 | 271,070 | 134p (5ep) | 0.3m | \$0.01 | 0.02% | YES |
| jhu-clsp/mmBERT-small | 1.15x | A100 80GB | full | 16 | 5.6 | 271,070 | 1,000p (5ep) | 2.2m | \$0.07 | 0.12% | YES |
| jhu-clsp/mmBERT-small | 1.15x | A100 80GB | full | 16 | 5.6 | 271,070 | 10,000p (3ep) | 13.4m | \$0.45 | 0.75% | YES |
| jhu-clsp/mmBERT-small | 1.15x | A100 80GB | lora | 16 | 3.5 | 323,666 | 134p (5ep) | 0.2m | \$0.01 | 0.01% | YES |
| jhu-clsp/mmBERT-small | 1.15x | A100 80GB | lora | 16 | 3.5 | 323,666 | 1,000p (5ep) | 1.9m | \$0.06 | 0.10% | YES |
| jhu-clsp/mmBERT-small | 1.15x | A100 80GB | lora | 16 | 3.5 | 323,666 | 10,000p (3ep) | 11.2m | \$0.38 | 0.62% | YES |
| jhu-clsp/mmBERT-small | 1.15x | L4 24GB | full | 16 | 5.6 | 88,528 | 134p (5ep) | 0.9m | \$0.01 | 0.02% | YES |
| jhu-clsp/mmBERT-small | 1.15x | L4 24GB | full | 16 | 5.6 | 88,528 | 1,000p (5ep) | 6.8m | \$0.07 | 0.11% | YES |
| jhu-clsp/mmBERT-small | 1.15x | L4 24GB | full | 16 | 5.6 | 88,528 | 10,000p (3ep) | 41.1m | \$0.45 | 0.68% | YES |
| jhu-clsp/mmBERT-small | 1.15x | L4 24GB | lora | 16 | 3.5 | 105,705 | 134p (5ep) | 0.8m | \$0.01 | 0.01% | YES |
| jhu-clsp/mmBERT-small | 1.15x | L4 24GB | lora | 16 | 3.5 | 105,705 | 1,000p (5ep) | 5.7m | \$0.06 | 0.10% | YES |
| jhu-clsp/mmBERT-small | 1.15x | L4 24GB | lora | 16 | 3.5 | 105,705 | 10,000p (3ep) | 34.4m | \$0.37 | 0.57% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | A100 80GB | full | 16 | 19.5 | 26,566 | 134p (5ep) | 2.7m | \$0.09 | 0.15% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | A100 80GB | full | 16 | 19.5 | 26,566 | 1,000p (5ep) | 19.8m | \$0.66 | 1.10% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | A100 80GB | full | 16 | 19.5 | 26,566 | 10,000p (3ep) | 1.98h | \$3.97 | 6.61% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | A100 80GB | lora | 16 | 10.7 | 31,720 | 134p (5ep) | 2.2m | \$0.07 | 0.12% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | A100 80GB | lora | 16 | 10.7 | 31,720 | 1,000p (5ep) | 16.6m | \$0.55 | 0.92% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | A100 80GB | lora | 16 | 10.7 | 31,720 | 10,000p (3ep) | 1.66h | \$3.32 | 5.54% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | L4 24GB | full | 16 | 19.5 | 8,676 | 134p (5ep) | 8.1m | \$0.09 | 0.14% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | L4 24GB | full | 16 | 19.5 | 8,676 | 1,000p (5ep) | 1.01h | \$0.66 | 1.01% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | L4 24GB | full | 16 | 19.5 | 8,676 | 10,000p (3ep) | 6.08h | \$3.95 | 6.08% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | L4 24GB | lora | 16 | 10.7 | 10,359 | 134p (5ep) | 6.8m | \$0.07 | 0.11% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | L4 24GB | lora | 16 | 10.7 | 10,359 | 1,000p (5ep) | 50.9m | \$0.55 | 0.85% | YES |
| Qwen/Qwen3-0.6B-Base | 1.00x | L4 24GB | lora | 16 | 10.7 | 10,359 | 10,000p (3ep) | 5.09h | \$3.31 | 5.09% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | A100 80GB | full | 16 | 18.9 | 35,913 | 134p (5ep) | 3.0m | \$0.10 | 0.16% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | A100 80GB | full | 16 | 18.9 | 35,913 | 1,000p (5ep) | 22.0m | \$0.73 | 1.22% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | A100 80GB | full | 16 | 18.9 | 35,913 | 10,000p (3ep) | 2.20h | \$4.40 | 7.34% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | A100 80GB | lora | 16 | 10.4 | 42,881 | 134p (5ep) | 2.5m | \$0.08 | 0.14% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | A100 80GB | lora | 16 | 10.4 | 42,881 | 1,000p (5ep) | 18.4m | \$0.61 | 1.02% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | A100 80GB | lora | 16 | 10.4 | 42,881 | 10,000p (3ep) | 1.84h | \$3.69 | 6.15% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | L4 24GB | full | 16 | 18.9 | 11,729 | 134p (5ep) | 9.0m | \$0.10 | 0.15% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | L4 24GB | full | 16 | 18.9 | 11,729 | 1,000p (5ep) | 1.12h | \$0.73 | 1.12% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | L4 24GB | full | 16 | 18.9 | 11,729 | 10,000p (3ep) | 6.74h | \$4.38 | 6.74% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | L4 24GB | lora | 16 | 10.4 | 14,004 | 134p (5ep) | 7.6m | \$0.08 | 0.13% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | L4 24GB | lora | 16 | 10.4 | 14,004 | 1,000p (5ep) | 56.5m | \$0.61 | 0.94% | YES |
| BAAI/bge-m3 (legacy) | 1.50x | L4 24GB | lora | 16 | 10.4 | 14,004 | 10,000p (3ep) | 5.65h | \$3.67 | 5.65% | YES |

### LLM2Vec Two-Stage: MNTP Warmup (1ep) + Fine-Tuning (`seq_len=2048`, `bf16`, `grad_ckpt=on`)

| Backbone | GPU | Method | Corpus | MNTP (1ep) | MNTP VRAM | FT | Total Time | Est. Cost | % Budget | Fit |
|---|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| Qwen/Qwen3-0.6B-Base | A100 80GB | full | 134 papers | 0.7m | 30.1G | 2.7m | 3.3m | \$0.11 | 0.19% | YES |
| Qwen/Qwen3-0.6B-Base | A100 80GB | full | 1,000 papers | 5.1m | 30.1G | 19.8m | 24.9m | \$0.83 | 1.38% | YES |
| Qwen/Qwen3-0.6B-Base | A100 80GB | full | 10,000 papers | 50.8m | 30.1G | 1.98h | 2.83h | \$5.66 | 9.43% | YES |
| Qwen/Qwen3-0.6B-Base | A100 80GB | lora | 134 papers | 0.6m | 21.4G | 2.2m | 2.8m | \$0.09 | 0.16% | YES |
| Qwen/Qwen3-0.6B-Base | A100 80GB | lora | 1,000 papers | 4.2m | 21.4G | 16.6m | 20.9m | \$0.70 | 1.16% | YES |
| Qwen/Qwen3-0.6B-Base | A100 80GB | lora | 10,000 papers | 42.5m | 21.4G | 1.66h | 2.37h | \$4.74 | 7.90% | YES |
| Qwen/Qwen3-0.6B-Base | L4 24GB | full | 134 papers | 2.1m | 20.9G | 8.1m | 10.2m | \$0.11 | 0.17% | YES |
| Qwen/Qwen3-0.6B-Base | L4 24GB | full | 1,000 papers | 15.5m | 20.9G | 1.01h | 1.27h | \$0.83 | 1.27% | YES |
| Qwen/Qwen3-0.6B-Base | L4 24GB | full | 10,000 papers | 2.59h | 20.9G | 6.08h | 8.66h | \$5.63 | 8.66% | YES |
| Qwen/Qwen3-0.6B-Base | L4 24GB | lora | 134 papers | 1.7m | 21.4G | 6.8m | 8.6m | \$0.09 | 0.14% | YES |
| Qwen/Qwen3-0.6B-Base | L4 24GB | lora | 1,000 papers | 13.0m | 21.4G | 50.9m | 1.06h | \$0.69 | 1.06% | YES |
| Qwen/Qwen3-0.6B-Base | L4 24GB | lora | 10,000 papers | 2.17h | 21.4G | 5.09h | 7.26h | \$4.72 | 7.26% | YES |

## Offline Verification

```bash
.venv/bin/python -m py_compile finetune/*.py
.venv/bin/python finetune/smoke_test.py
.venv/bin/python finetune/estimate_cost.py
.venv/bin/pytest -v tests/test_finetune_smoke.py
pnpm --dir web_webgpu exec tsc --noEmit && pnpm --dir web_webgpu build
```
