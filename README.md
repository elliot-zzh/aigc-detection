# aigc-detect

Offline-first AIGC detection toolkit combining Qwen3.5-4B Instruct − Base contrast scoring, `<1B` dual-signal distillation, a standalone browser WebGPU/WASM detector, and a human-labeling UI.

Licensed under the [Apache License, Version 2.0](LICENSE).

## Components

| Directory | Description |
|---|---|
| `aigc_detect/` | Core Python package and `aigc-detect` CLI (offline `local_files_only=True` HF Transformers scorer, preprocessing, document extraction, dataset-free `data_prep/` pipeline, FastAPI backend). |
| `web/` | Local detector frontend (`React` + `Vite` + `TypeScript`, port `5173`, proxies backend `18420`). |
| `web_shared/` | Shared UI components, heatmapping, and adapter interfaces used by `web/` and `web_webgpu/`. |
| `web_webgpu/` | Standalone client-side browser detector powered by WebGPU/WASM ONNX Runtime Web (zero backend required). |
| `finetune/` | PyTorch dual-signal distillation pipeline for `<1B` modern encoders and bidirectional LLM2Vec models, with ONNX export. |
| `web_labeler/` | Lightweight human-labeling web UI and FastAPI backend (`aigc_detect/labeler/`, port `18421`, frontend `5174`, no ML models). |
| `cpp/` | Frozen C++ `llama.cpp` full-logit scorer sources (optional local binary `bin/logit_scorer`). |

## Local Server & CLI

The local backend and CLI default to **`qwen3.5-4b-contrast`** (Qwen3.5-4B Instruct − Base contrast scoring) with primary metric **`delta_neg_fdg_norm`** and strictly offline loading (`local_files_only=True`).

```bash
# Install (editable)
.venv/bin/pip install -e ".[dev,hf,web]"

# Launch detector web app (backend 127.0.0.1:18420, frontend 127.0.0.1:5173)
./launch.sh

# CLI examples
.venv/bin/aigc-detect models --json
.venv/bin/aigc-detect preprocess --text "..." --mode auto --json
.venv/bin/aigc-detect detect --file path/to/doc.pdf --baseline paper --metric auto --json
```

Override ports with `BACKEND_PORT` / `FRONTEND_PORT`, and override the default model with `AIGC_DEFAULT_MODEL`. For deterministic backend/API development without model weights, set `AIGC_MOCK_SCORER=1`.

## Standalone Browser App (WebGPU / WASM)

`web_webgpu/` runs detection entirely in the browser with no Python server:

- **Default model**: `https://hf-mirror.com/Ellliottt/aigc-detect-paper-small-onnx` (supports custom Hugging Face repo IDs, full URLs, and official `https://huggingface.co/...`).
- **Non-blocking worker**: Inference runs inside a dedicated Web Worker (`inference.worker.ts`) via `@huggingface/transformers` (WebGPU with WASM fallback).
- **Persistent caching**: Downloaded ONNX weights are cached in OPFS with automatic Cache API fallback (`modelCache.ts`).
- **Document extraction**: Client-side extraction for PDF, DOCX, Markdown, LaTeX, Typst, and TXT (OCR excluded).
- **Windowing**: Configurable chunk size and overlap defaulting to `2048` / `512` tokens.

```bash
pnpm --dir web_webgpu install
pnpm --dir web_webgpu dev
pnpm --dir web_webgpu build
```

### Netlify Deployment

To deploy the standalone browser app on Netlify:

- **Base directory**: `web_webgpu`
- **Build command**: `pnpm build`
- **Publish directory**: `dist`
- Cross-origin isolation (`COOP`/`COEP`) headers and `/pdfjs/*` `CORP` headers are configured in `web_webgpu/netlify.toml`.

## Data Preparation Pipeline (No Datasets Bundled)

This repository does **not** distribute training or evaluation datasets. Use the portable, offline `aigc_detect.data_prep` pipeline (`python -m aigc_detect.data_prep`) to prepare your own corpora for auditing, calibration, and distillation:

```bash
# Ingest a directory of PDF/DOCX/MD/TEX/TYP/TXT files into a manifest + cleaned texts
.venv/bin/python -m aigc_detect.data_prep ingest \
  --input-dir path/to/raw_docs --output-dir path/to/prepared --label 0 --genre paper

# Merge multiple manifests
.venv/bin/python -m aigc_detect.data_prep merge \
  --inputs path/to/a/manifest.jsonl path/to/b/manifest.jsonl --output path/to/merged.jsonl

# Audit encoding anomalies, boilerplate, and cross-document near-duplicates
.venv/bin/python -m aigc_detect.data_prep audit \
  --manifest path/to/merged.jsonl --md-out path/to/audit.md

# Build leak-free group-stratified splits & train-only distillation calibration
.venv/bin/python -m aigc_detect.data_prep prepare-distill \
  --summary path/to/doc_summary.jsonl --docs-dir path/to/docs_npz --output-dir path/to/distill_out
```

## `<1B` Dual-Signal Fine-Tuning

`finetune/` distills `qwen3.5-4b-contrast` token-level signals and optional human span annotations (`aigc-human-labels-v1`) into compact long-context encoders (`mmBERT-base`, `mmBERT-small`, `gte-multilingual-base`) or bidirectional LLM2Vec models (`Qwen3-0.6B-Base`), then exports single-pass ONNX models for `web_webgpu/`.

See [finetune/README.md](finetune/README.md) for architecture details, training commands, and ONNX export instructions.

## Human Labeling App

```bash
# Backend 127.0.0.1:18421, frontend 127.0.0.1:5174
./launch_labeler.sh
```

Override defaults with `LABELER_BACKEND_PORT`, `LABELER_FRONTEND_PORT`, `LABELER_INPUT_DIR`, and `LABELER_OUTPUT_DIR`.

## Testing & Build

```bash
# Full offline test suite (C++ parity tests skip cleanly if bin/logit_scorer is absent)
.venv/bin/pytest

# Build all frontends
pnpm --dir web build
pnpm --dir web_webgpu build
pnpm --dir web_labeler build
```

## License

This project is licensed under the [Apache License, Version 2.0](LICENSE).
