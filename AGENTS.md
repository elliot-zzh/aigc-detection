# Project Guidelines

## Standing Rules

- **Default model**: The web app and `InferenceEngine` default to **`qwen3.5-4b-contrast`** (`MODEL_SPECS` order: `qwen3.5-4b-contrast`, `qwen3.5-4b`, `muse-glimmer`). `AIGC_DEFAULT_MODEL` can still override this at runtime.
- **Muse-Glimmer is frozen**: Do **not** update, re-benchmark, add new metrics to, or modify `muse-glimmer` (`bin/logit_scorer`, `cpp/`, or its 6 calibration profiles) unless explicitly requested by the user.
- **Accuracy work targets Qwen only**: Any new metrics, prompting, preprocessing, calibration, or other accuracy improvements must be tested and applied to **`qwen3.5-4b` (single)** and **`qwen3.5-4b-contrast` (contrast)** only.
- **Offline & tooling constraints**:
  - Keep inference and tests strictly offline (`local_files_only=True`).
  - Use `.venv/bin/python` / `.venv/bin/pytest` for Python and `pnpm` for Node/Vite frontends.
  - Do not overwrite existing corpus files (`data/*`) or pre-existing benchmark baselines (`results/*_eval.json`).
  - Never use `/Applications/Splash.app` or `/Applications/MLX-Serve.app`.

## Architecture

- **`aigc_detect/`** — Core Python package (`aigc-detect` CLI):
  - `engine.py`: Framework-agnostic `InferenceEngine`, `MODEL_SPECS` registry, `MockScorer` (`AIGC_MOCK_SCORER=1`).
  - `analyzer.py`: Sentence segmentation, kernel smoothing, `CALIBRATION_TABLE` (30 profiles total: 6 frozen `muse-glimmer`, 8 `qwen3.5-4b`, 16 `qwen3.5-4b-contrast`), `VALID_BASELINES = ("general", "paper")`, default baseline `paper`, and `DEFAULT_PRIMARY_METRIC`:
    - `qwen3.5-4b-contrast`: `delta_neg_fdg_norm`
    - `qwen3.5-4b`: `lastde`
    - `muse-glimmer`: `lrr` (frozen)
  - `metrics.py`: Pure-NumPy zero-shot metric implementations.
  - `preprocess.py`: Modular text cleanup (`off`, `auto`, `paper`, `essay`; Unicode, control/PUA/rule-glyph cleanup, HTML, LaTeX, Typst, Markdown, fullwidth-aware paper boilerplate, citations, line unwrapping).
  - `data_prep/`: Dataset-free, portable data preparation subpackage (`corpus.py`, `audit.py`, `distill.py`, `cli.py`; `python -m aigc_detect.data_prep <ingest|merge|audit|prepare-distill>`). No datasets are bundled.
  - `extract.py`: Document extraction for `.pdf`, `.docx`, `.doc`, `.md`, `.tex`, `.typ`, `.txt` (with GB18030 fallback).
  - `backends/hf_transformers.py`: Offline Hugging Face Transformers scorer (`local_files_only=True`) supporting single-model and Instruct−Base contrast scoring.
  - `backends/llama_cpp_scorer.py`: Wrapper around local `bin/logit_scorer` (frozen).
  - `web/server.py`: FastAPI detector backend (default port `18420`, SSE streaming at `/api/analyze/stream`).
  - `labeler/`: Lightweight FastAPI human-labeling backend (no ML models, default port `18421`) and lossless segmenter.
  - `cli.py`: CLI subcommands `score`, `eval`, `preprocess`, `models`, `detect`.
- **`web/`** — React + Vite + TypeScript local server detector UI (default port `5173`, proxies backend `18420`). Restricted to `qwen3.5-4b-contrast` and its contrast metrics (`delta_neg_fdg_norm`, `neg_fdg_norm`, `delta_lrr`, `delta_log_rank`, `delta_ll`); backend `muse-glimmer` remains frozen per standing rules.
- **`web_shared/`** — Shared React components, heatmapping, and adapter interfaces imported by `web/` and `web_webgpu/`.
- **`web_webgpu/`** — Standalone browser WebGPU/WASM ONNX detector UI (no backend required; Web Worker inference, OPFS caching with Cache API fallback, HF URL/mirror support, client-side PDF/DOCX/MD/TEX/TYP/TXT extraction without OCR, chunk/overlap defaults `2048`/`512`, Netlify config in `web_webgpu/netlify.toml`).
- **`web_labeler/`** — React + Vite + TypeScript human-labeling UI (default port `5174`, proxies backend `18421`).
- **`finetune/`** — Self-contained `<1B` & LLM2Vec dual-signal fine-tuning and single-pass ONNX export subproject (`finetune/README.md`).
- **`cpp/`** — Frozen C++ `llama.cpp` full-logit scorer sources (local build output `cpp/build/` and binary `bin/logit_scorer` are gitignored).
- **`LICENSE`** — Official Apache License, Version 2.0.
- **`README.md`** — Concise root project overview and deployment guide.
- **`scripts/`** — Active utility scripts only:
  - `download_qwen35_4b.sh`: Downloads Qwen3.5-4B models (uses `HF_BIN` / `hf` from `PATH`, writes logs to `LOG_DIR` or `./logs`).
  - `fit_calibration.py`: Portable FPR-anchored calibration fitter and `CALIBRATION_TABLE` integrity verifier (`--verify`, `--input`, `--spans`, `--print-table`, `--output-json`).
  - One-off historical benchmark/ablation scripts live under gitignored `results/scripts/`.
- **`tests/`** — Offline pytest suite (`test_calibration.py`, `test_data_prep.py`, `test_engine_and_cli.py`, `test_finetune_smoke.py`, `test_labeler.py`, `test_metrics.py`, `test_preprocess.py`, `test_web_backend.py`).

## Common Commands

- **Launch detector web app**: `./launch.sh` (backend `127.0.0.1:18420`, frontend `127.0.0.1:5173`; override via `BACKEND_PORT` / `FRONTEND_PORT`).
- **Launch human labeler**: `./launch_labeler.sh` (backend `127.0.0.1:18421`, frontend `127.0.0.1:5174`; override via `LABELER_BACKEND_PORT`, `LABELER_FRONTEND_PORT`, `LABELER_INPUT_DIR`, `LABELER_OUTPUT_DIR`).
- **CLI examples**:
  - `.venv/bin/aigc-detect models --json`
  - `.venv/bin/aigc-detect preprocess --text "..." --mode auto --json`
  - `.venv/bin/aigc-detect detect --file path/to/doc.pdf --baseline paper --metric auto --json`
- **Build frontends** (offline):
  - `pnpm --dir web build`
  - `pnpm --dir web_webgpu build`
  - `pnpm --dir web_labeler build`

## Testing

- Run the full offline test suite: `.venv/bin/pytest`
- C++ parity tests automatically skip when `bin/logit_scorer` is absent.
- Optional external corpus retention check in `tests/test_preprocess.py`: set `AIGC_CORPUS_PATH=/path/to/corpus.jsonl` before running `.venv/bin/pytest`.
- Backend/API tests run deterministically with `AIGC_MOCK_SCORER=1` (no model weights required).

## Calibration Workflow

- Calibration profiles in `aigc_detect/analyzer.py` are fitted offline from user-supplied JSONL files (never committed).
- Verify installed `CALIBRATION_TABLE` integrity (30 profiles, no external files needed): `.venv/bin/python scripts/fit_calibration.py --verify`
- Fit/verify against local scored JSONL + optional span JSONL: `.venv/bin/python scripts/fit_calibration.py --input path/to/scored.jsonl --spans path/to/spans.jsonl --verify --print-table`
- Keep `muse-glimmer` profiles untouched when updating Qwen calibration (`--model-id muse-glimmer` is refused unless `--include-frozen` is passed).

## Portability Rules

- Do not hardcode user-specific absolute paths, private dataset filenames, or required local binaries in tracked code, scripts, or tests.
- Resolve repo root dynamically (`Path(__file__).resolve()...` in Python, `BASH_SOURCE[0]` in shell scripts) and accept optional paths via environment variables or CLI flags.
- Local artifacts (`data/`, `results/`, `logs/`, `bin/`, `cpp/build/`, `dist/`, `.venv/`, `node_modules/`, model weights) stay gitignored.
