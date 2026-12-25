"""Framework-agnostic offline inference engine for arbitrary-length AIGC detection."""

from __future__ import annotations

import gc
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from aigc_detect.analyzer import (
    CONTRAST_METRIC_KEYS,
    QWEN_SINGLE_METRIC_KEYS,
    SINGLE_METRIC_KEYS,
    VALID_BASELINES,
    VALID_METRICS,
    analyze_processed_text,
)
from aigc_detect.extract import (
    DocumentExtractError,
    ExtractedDocument,
    ScannedPdfError,
    extract_document,
)
from aigc_detect.preprocess import VALID_MODES as PREPROCESS_MODES
from aigc_detect.preprocess import preprocess_with_report

MODEL_DISPLAY_NAME = "Qwen3.5-4B (Instruct − Base)"
_MOCK_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]|[^\s]")


class EngineError(Exception):
    """Base error for inference engine operations."""


class ValidationError(EngineError):
    """Invalid parameters, unknown model_id, missing input, or unsupported format."""


class UnprocessableInputError(EngineError):
    """Empty text, scanned PDF, or no analyzable text after preprocessing."""


class ModelConflictError(EngineError):
    """Model switch conflict (busy analyzing or requested model unavailable locally)."""


class ModelNotReadyError(EngineError):
    """Model is loading, failed to load, closed, or no local models are available."""


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    short_name: str
    backend: str
    primary_metric: str
    repo_id: Optional[str] = None
    base_repo_id: Optional[str] = None
    available_metrics: tuple[str, ...] = SINGLE_METRIC_KEYS


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="qwen3.5-4b-contrast",
        name="Qwen3.5-4B (Instruct − Base)",
        short_name="Qwen3.5 Contrast",
        backend="hf_contrast",
        primary_metric="delta_neg_fdg_norm",
        repo_id="Qwen/Qwen3.5-4B",
        base_repo_id="Qwen/Qwen3.5-4B-Base",
        available_metrics=CONTRAST_METRIC_KEYS,
    ),
    ModelSpec(
        id="qwen3.5-4b",
        name="Qwen3.5-4B-Base",
        short_name="Qwen3.5-4B",
        backend="hf_transformers",
        primary_metric="lastde",
        repo_id="Qwen/Qwen3.5-4B-Base",
        available_metrics=QWEN_SINGLE_METRIC_KEYS,
    ),
    ModelSpec(
        id="muse-glimmer",
        name="Muse-Glimmer-1.5-30B-Q4_K",
        short_name="Muse-Glimmer 30B",
        backend="llama_cpp",
        primary_metric="lrr",
    ),
)
MODEL_SPEC_MAP: dict[str, ModelSpec] = {spec.id: spec for spec in MODEL_SPECS}


class MockScorer:
    """Lightweight deterministic mock scorer enabled by `AIGC_MOCK_SCORER=1`."""

    device = "mock"

    def __init__(self, model_id: str = "muse-glimmer") -> None:
        self.model_id = model_id

    def score_long(
        self,
        text: str,
        *,
        chunk_tokens: int = 320,
        context_tokens: int = 64,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        del context_tokens
        t0 = time.perf_counter()
        matches = list(_MOCK_TOKEN_RE.finditer(text))
        offsets = [(m.start(), m.end()) for m in matches]
        n_tokens = len(matches)
        if n_tokens < 2:
            return {
                "n_tokens": n_tokens,
                "n_chunks": 0,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "token_offsets": offsets,
                "scored_token_indices": np.empty(0, dtype=np.int64),
                "log_probs": np.empty(0, dtype=np.float32),
                "ranks": np.empty(0, dtype=np.int32),
                "mus": np.empty(0, dtype=np.float32),
                "vars": np.empty(0, dtype=np.float32),
            }

        eff_chunk = max(1, int(chunk_tokens))
        total_chunks = (n_tokens - 1 + eff_chunk - 1) // eff_chunk
        for idx in range(total_chunks):
            if on_progress is not None:
                on_progress(idx + 1, total_chunks)

        scored_idx = np.arange(1, n_tokens, dtype=np.int64)
        log_probs = np.empty(scored_idx.size, dtype=np.float32)
        ranks = np.empty(scored_idx.size, dtype=np.int32)
        mus = np.empty(scored_idx.size, dtype=np.float32)
        vars_ = np.empty(scored_idx.size, dtype=np.float32)
        shift = 0.0 if self.model_id == "muse-glimmer" else -0.3
        for i, ti in enumerate(scored_idx):
            tok = matches[int(ti)].group(0)
            code = ord(tok[0])
            seed_val = (code % 17) / 17.0
            lp = -2.1 + shift - 0.9 * seed_val
            log_probs[i] = lp
            ranks[i] = int(1 + (code % 6))
            mus[i] = lp - 0.15 + 0.55 * ((code % 7) / 6.0)
            vars_[i] = 1.4 + 0.8 * ((code % 5) / 4.0)

        return {
            "n_tokens": n_tokens,
            "n_chunks": total_chunks,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "token_offsets": offsets,
            "scored_token_indices": scored_idx,
            "log_probs": log_probs,
            "ranks": ranks,
            "mus": mus,
            "vars": vars_,
        }

    def score_long_contrast(
        self,
        text: str,
        *,
        chunk_tokens: int = 320,
        context_tokens: int = 64,
        prompt_genre: str = "paper",
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        del context_tokens
        t0 = time.perf_counter()
        matches = list(_MOCK_TOKEN_RE.finditer(text))
        offsets = [(m.start(), m.end()) for m in matches]
        n_tokens = len(matches)
        if n_tokens < 2:
            return {
                "n_tokens": n_tokens,
                "n_chunks": 0,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "token_offsets": offsets,
                "scored_token_indices": np.empty(0, dtype=np.int64),
                "log_probs": np.empty(0, dtype=np.float32),
                "ranks": np.empty(0, dtype=np.int32),
                "mus": np.empty(0, dtype=np.float32),
                "vars": np.empty(0, dtype=np.float32),
                "base_log_probs": np.empty(0, dtype=np.float32),
                "base_ranks": np.empty(0, dtype=np.int32),
                "base_mus": np.empty(0, dtype=np.float32),
                "base_vars": np.empty(0, dtype=np.float32),
                "prompt_genre": prompt_genre,
            }

        eff_chunk = max(1, int(chunk_tokens))
        total_chunks = (n_tokens - 1 + eff_chunk - 1) // eff_chunk
        total_steps = 2 * total_chunks
        for step in range(total_steps):
            if on_progress is not None:
                on_progress(step + 1, total_steps)

        scored_idx = np.arange(1, n_tokens, dtype=np.int64)
        log_probs = np.empty(scored_idx.size, dtype=np.float32)
        ranks = np.empty(scored_idx.size, dtype=np.int32)
        mus = np.empty(scored_idx.size, dtype=np.float32)
        vars_ = np.empty(scored_idx.size, dtype=np.float32)
        base_log_probs = np.empty(scored_idx.size, dtype=np.float32)
        base_ranks = np.empty(scored_idx.size, dtype=np.int32)
        base_mus = np.empty(scored_idx.size, dtype=np.float32)
        base_vars = np.empty(scored_idx.size, dtype=np.float32)
        for i, ti in enumerate(scored_idx):
            tok = matches[int(ti)].group(0)
            code = ord(tok[0])
            seed_val = (code % 17) / 17.0
            base_lp = -2.4 - 0.8 * seed_val
            base_rk = int(2 + (code % 6))
            inst_lp = base_lp + 0.12 - 0.05 * ((code % 5) / 5.0)
            inst_rk = max(1, base_rk - (1 if code % 3 == 0 else 0))
            log_probs[i] = inst_lp
            ranks[i] = inst_rk
            mus[i] = inst_lp - 0.10 + 0.50 * ((code % 7) / 6.0)
            vars_[i] = 1.3 + 0.7 * ((code % 5) / 4.0)
            base_log_probs[i] = base_lp
            base_ranks[i] = base_rk
            base_mus[i] = base_lp - 0.18 + 0.58 * ((code % 7) / 6.0)
            base_vars[i] = 1.5 + 0.85 * ((code % 5) / 4.0)

        return {
            "n_tokens": n_tokens,
            "n_chunks": total_chunks,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "token_offsets": offsets,
            "scored_token_indices": scored_idx,
            "log_probs": log_probs,
            "ranks": ranks,
            "mus": mus,
            "vars": vars_,
            "base_log_probs": base_log_probs,
            "base_ranks": base_ranks,
            "base_mus": base_mus,
            "base_vars": base_vars,
            "prompt_genre": prompt_genre,
        }

    def close(self) -> None:
        return None


def probe_models() -> list[dict[str, Any]]:
    """Probe local availability of supported single-model detectors without downloading."""
    is_mock = os.environ.get("AIGC_MOCK_SCORER") == "1"
    mock_allow_env = os.environ.get("AIGC_MOCK_AVAILABLE_MODELS")
    mock_allowed: Optional[set[str]] = None
    if is_mock and mock_allow_env is not None:
        mock_allowed = {s.strip() for s in mock_allow_env.split(",") if s.strip()}

    out: list[dict[str, Any]] = []
    for spec in MODEL_SPECS:
        available = False
        reason: Optional[str] = None
        if is_mock:
            if mock_allowed is None or spec.id in mock_allowed:
                available = True
            else:
                available = False
                reason = "Not cached locally"
        elif spec.backend == "llama_cpp":
            try:
                from aigc_detect.backends.llama_cpp_scorer import (
                    DEFAULT_BINARY,
                    resolve_muse_model_path,
                )

                if not DEFAULT_BINARY.is_file():
                    reason = "logit_scorer binary not built"
                else:
                    resolve_muse_model_path()
                    available = True
            except Exception:
                reason = "Model file not found in local cache"
        elif spec.backend == "hf_transformers" and spec.repo_id is not None:
            try:
                from aigc_detect.backends.hf_transformers import is_hf_model_cached

                if is_hf_model_cached(spec.repo_id):
                    available = True
                else:
                    reason = "Not found in local HF cache"
            except Exception:
                reason = "Not found in local HF cache"
        elif (
            spec.backend == "hf_contrast"
            and spec.repo_id is not None
            and spec.base_repo_id is not None
        ):
            try:
                from aigc_detect.backends.hf_transformers import is_hf_model_cached

                inst_ok = is_hf_model_cached(spec.repo_id)
                base_ok = is_hf_model_cached(spec.base_repo_id)
                if inst_ok and base_ok:
                    available = True
                else:
                    missing = []
                    if not inst_ok:
                        missing.append(spec.repo_id)
                    if not base_ok:
                        missing.append(spec.base_repo_id)
                    reason = f"Missing in local HF cache: {', '.join(missing)}"
            except Exception:
                reason = "Not found in local HF cache"

        out.append(
            {
                "id": spec.id,
                "name": spec.name,
                "short_name": spec.short_name,
                "backend": spec.backend,
                "primary_metric": spec.primary_metric,
                "available_metrics": list(spec.available_metrics),
                "available": available,
                "unavailable_reason": None if available else reason,
            }
        )
    return out


def close_scorer(scorer: Any) -> None:
    """Close a scorer instance if supported and trigger garbage collection."""
    if scorer is None:
        return
    if hasattr(scorer, "close"):
        try:
            scorer.close()
        except Exception:
            pass
    gc.collect()


def create_scorer(spec: ModelSpec) -> Any:
    """Create a scorer instance for `spec` strictly offline (or mock if enabled)."""
    if os.environ.get("AIGC_MOCK_SCORER") == "1":
        return MockScorer(model_id=spec.id)

    if spec.backend == "llama_cpp":
        from aigc_detect.backends.llama_cpp_scorer import (
            LlamaCppScorer,
            resolve_muse_model_path,
        )

        model_path = resolve_muse_model_path()
        scorer = LlamaCppScorer(
            model_path=model_path,
            n_ctx=2048,
            n_gpu_layers=99,
            cpd_mode="none",
            lastde_samples=0,
        )
        scorer.start()
        return scorer

    if spec.backend == "hf_transformers" and spec.repo_id is not None:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()
        except Exception:
            pass

        from aigc_detect.backends.hf_transformers import HFTransformersScorer

        return HFTransformersScorer(
            model_path=spec.repo_id,
            base_model_path=None,
            dtype="bfloat16",
            local_files_only=True,
            cpd_mode="none",
            lastde_samples=0,
        )

    if (
        spec.backend == "hf_contrast"
        and spec.repo_id is not None
        and spec.base_repo_id is not None
    ):
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()
        except Exception:
            pass

        from aigc_detect.backends.hf_transformers import HFTransformersScorer

        return HFTransformersScorer(
            model_path=spec.repo_id,
            base_model_path=spec.base_repo_id,
            dtype="bfloat16",
            local_files_only=True,
            cpd_mode="none",
            lastde_samples=0,
        )

    raise ValidationError(f"Unsupported backend {spec.backend!r} for model {spec.id!r}")


def validate_analysis_params(
    mode: str,
    chunk_tokens: int,
    context_tokens: int,
    baseline: str,
    metric: str,
) -> tuple[str, int, int, str, str]:
    """Validate preprocessing, baseline, metric, and sliding-window bounds."""
    if mode not in PREPROCESS_MODES:
        raise ValidationError(
            f"Invalid mode {mode!r}; expected one of {PREPROCESS_MODES}"
        )
    if baseline not in VALID_BASELINES:
        raise ValidationError(
            f"Invalid baseline {baseline!r}; expected one of {VALID_BASELINES}"
        )
    if metric not in VALID_METRICS:
        raise ValidationError(
            f"Invalid metric {metric!r}; expected one of {VALID_METRICS}"
        )
    if chunk_tokens < 64 or chunk_tokens > 1536:
        raise ValidationError("chunk_tokens must be between 64 and 1536.")
    if context_tokens < 0 or context_tokens > 1024:
        raise ValidationError("context_tokens must be between 0 and 1024.")
    if chunk_tokens + context_tokens > 2000:
        raise ValidationError("chunk_tokens + context_tokens must be <= 2000.")
    return mode, chunk_tokens, context_tokens, baseline, metric


class InferenceEngine:
    """Single-model offline inference engine with thread-safe lifecycle management."""

    def __init__(self) -> None:
        self._model_state: str = "loading"  # "loading" | "ready" | "error" | "unavailable"
        self._active_model_id: Optional[str] = None
        self._device: Optional[str] = None
        self._error: Optional[str] = None
        self._scorer: Any = None
        self._load_gen: int = 0
        self._is_analyzing: bool = False
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()

    def __enter__(self) -> "InferenceEngine":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def _load_model(
        self,
        model_id: str,
        *,
        background: bool,
        raise_on_error: bool,
    ) -> None:
        spec = MODEL_SPEC_MAP[model_id]
        with self._state_lock:
            self._load_gen += 1
            my_gen = self._load_gen
            self._active_model_id = model_id
            self._model_state = "loading"
            self._device = None
            self._error = None

        def _do_load() -> None:
            try:
                with self._lock:
                    old_scorer = self._scorer
                    self._scorer = None
                    close_scorer(old_scorer)
                    new_scorer = create_scorer(spec)
                    with self._state_lock:
                        if my_gen != self._load_gen:
                            close_scorer(new_scorer)
                            return
                        self._scorer = new_scorer
                        self._device = getattr(new_scorer, "device", None)
                        self._model_state = "ready"
                        self._error = None
            except Exception as exc:
                with self._state_lock:
                    if my_gen == self._load_gen:
                        self._scorer = None
                        self._device = None
                        self._model_state = "error"
                        self._error = str(exc)
                if raise_on_error:
                    raise ModelNotReadyError(
                        f"Failed to load model '{model_id}': {exc}"
                    ) from exc

        if not background or os.environ.get("AIGC_MOCK_SCORER") == "1":
            _do_load()
            return

        threading.Thread(target=_do_load, daemon=True).start()

    def startup(
        self,
        preferred_model: Optional[str] = None,
        *,
        background: bool = True,
    ) -> dict[str, Any]:
        """Probe local models and load preferred (or first available) model."""
        models = probe_models()
        available_ids = [m["id"] for m in models if m["available"]]
        preferred = (
            preferred_model
            if preferred_model is not None
            else os.environ.get("AIGC_DEFAULT_MODEL")
        )

        if not available_ids:
            with self._state_lock:
                self._load_gen += 1
                self._active_model_id = None
                self._device = None
                self._model_state = "unavailable"
                self._error = "No local detection models available."
            with self._lock:
                old = self._scorer
                self._scorer = None
                close_scorer(old)
            return self.status()

        default_id = preferred if preferred in available_ids else available_ids[0]
        self._load_model(default_id, background=background, raise_on_error=False)
        return self.status()

    def select_model(
        self,
        model_id: str,
        *,
        background: bool = True,
    ) -> dict[str, Any]:
        """Switch active detector model, maintaining single-model RAM discipline."""
        if model_id not in MODEL_SPEC_MAP:
            raise ValidationError(
                f"Unknown model_id {model_id!r}; expected one of {list(MODEL_SPEC_MAP.keys())}"
            )

        with self._state_lock:
            if self._is_analyzing:
                raise ModelConflictError(
                    "Cannot switch models while an analysis is in progress."
                )
            already_ready = (
                self._active_model_id == model_id and self._model_state == "ready"
            )

        models = probe_models()
        target = next((m for m in models if m["id"] == model_id), None)
        if target is None or not target["available"]:
            reason = target["unavailable_reason"] if target else "unknown"
            raise ModelConflictError(
                f"Model '{model_id}' is not available locally ({reason})."
            )

        if already_ready:
            return self.status()

        self._load_model(
            model_id,
            background=background,
            raise_on_error=not background,
        )
        return self.status()

    def close(self) -> None:
        """Cancel any pending load, unload the active scorer, and free memory."""
        with self._state_lock:
            self._load_gen += 1
            self._active_model_id = None
            self._device = None
            self._model_state = "unavailable"
            self._error = "Engine closed."
        with self._lock:
            scorer = self._scorer
            self._scorer = None
            close_scorer(scorer)

    def status(self) -> dict[str, Any]:
        """Return health/status payload matching the `/api/health` contract."""
        models = probe_models()
        with self._state_lock:
            active_id = self._active_model_id
            model_state = self._model_state
            device = self._device
            error = self._error
        active_name = (
            MODEL_SPEC_MAP[active_id].name if active_id in MODEL_SPEC_MAP else None
        )
        return {
            "status": "ok",
            "model_state": model_state,
            "model": active_name,
            "model_id": active_id,
            "device": device,
            "error": error,
            "models": models,
        }

    def ensure_ready(self) -> None:
        """Raise `ModelNotReadyError` unless an active scorer is ready."""
        with self._state_lock:
            m_state = self._model_state
            err = self._error
            has_scorer = self._scorer is not None
        if m_state == "loading":
            raise ModelNotReadyError("Model is still loading; please retry shortly.")
        if m_state == "unavailable":
            raise ModelNotReadyError("No local detection model is available.")
        if m_state == "error" or not has_scorer:
            raise ModelNotReadyError(f"Model unavailable: {err or 'unknown error'}")

    def extract_input(
        self,
        *,
        file_path: Optional[str | Path] = None,
        file_bytes: Optional[bytes] = None,
        filename: Optional[str] = None,
        text: Optional[str] = None,
    ) -> ExtractedDocument:
        """Extract document text from a file path, raw bytes, or pasted text."""
        if file_path is not None:
            path = Path(file_path)
            if not path.is_file():
                raise ValidationError(f"File not found: {file_path}")
            try:
                data = path.read_bytes()
            except OSError as exc:
                raise ValidationError(f"Failed to read file {file_path!r}: {exc}") from exc
            safe_name = filename or path.name
            try:
                return extract_document(data, safe_name)
            except ScannedPdfError as exc:
                raise UnprocessableInputError(str(exc)) from exc
            except DocumentExtractError as exc:
                raise ValidationError(str(exc)) from exc

        if file_bytes is not None:
            safe_name = filename or "upload.txt"
            try:
                return extract_document(file_bytes, safe_name)
            except ScannedPdfError as exc:
                raise UnprocessableInputError(str(exc)) from exc
            except DocumentExtractError as exc:
                raise ValidationError(str(exc)) from exc

        if text is not None:
            if not text.strip():
                raise UnprocessableInputError("Input text is empty.")
            return ExtractedDocument(
                text=text,
                filename=filename or "pasted.txt",
                format="text",
                pages=None,
                recommended_mode="auto",
            )

        raise ValidationError("Provide either a file upload or text form field.")

    def analyze_document(
        self,
        extracted: ExtractedDocument,
        *,
        mode: str = "auto",
        chunk_tokens: int = 320,
        context_tokens: int = 64,
        baseline: str = "paper",
        metric: str = "auto",
        on_status: Optional[Callable[[str, str], None]] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        """Preprocess, score, and analyze an `ExtractedDocument`."""
        mode, chunk_tokens, context_tokens, baseline, metric = validate_analysis_params(
            mode, chunk_tokens, context_tokens, baseline, metric
        )
        self.ensure_ready()

        if on_status is not None:
            on_status("preprocessing", f"Preprocessing {extracted.filename}…")
        effective_mode = extracted.recommended_mode if mode == "auto" else mode
        rep = preprocess_with_report(
            extracted.text,
            mode=effective_mode,
            source_format=extracted.format,
        )
        if not rep.text.strip():
            raise UnprocessableInputError(
                "Document contains no analyzable text after extraction/preprocessing."
            )

        prompt_genre: Optional[str] = None
        with self._state_lock:
            self._is_analyzing = True
        try:
            with self._lock:
                scorer = self._scorer
                active_id = self._active_model_id
                if scorer is None or active_id is None:
                    raise ModelNotReadyError("No model is currently loaded.")
                spec = MODEL_SPEC_MAP[active_id]
                if metric != "auto" and metric not in spec.available_metrics:
                    raise ValidationError(
                        f"Metric {metric!r} is not supported by model {spec.id!r}; "
                        f"expected one of {spec.available_metrics}"
                    )
                if on_status is not None:
                    on_status("scoring", f"Scoring with {spec.short_name}…")
                if spec.backend == "hf_contrast":
                    prompt_genre = "essay" if effective_mode == "essay" else "paper"
                    token_result = scorer.score_long_contrast(
                        rep.text,
                        chunk_tokens=chunk_tokens,
                        context_tokens=context_tokens,
                        prompt_genre=prompt_genre,
                        on_progress=on_progress,
                    )
                else:
                    token_result = scorer.score_long(
                        rep.text,
                        chunk_tokens=chunk_tokens,
                        context_tokens=context_tokens,
                        on_progress=on_progress,
                    )
        finally:
            with self._state_lock:
                self._is_analyzing = False

        if on_status is not None:
            on_status("analyzing", "Computing sentence heatmap…")
        analyzed = analyze_processed_text(
            rep.text,
            token_result,
            model_name=spec.name,
            model_id=spec.id,
            baseline=baseline,
            metric=metric,
        )
        doc_meta: dict[str, Any] = {
            "filename": extracted.filename,
            "format": extracted.format,
            "pages": extracted.pages,
            "orig_chars": rep.orig_chars,
            "clean_chars": rep.clean_chars,
            "n_tokens": int(token_result["n_tokens"]),
            "n_chunks": int(token_result["n_chunks"]),
            "chunk_tokens": int(chunk_tokens),
            "context_tokens": int(context_tokens),
            "latency_ms": float(token_result["latency_ms"]),
        }
        if prompt_genre is not None:
            doc_meta["prompt_genre"] = prompt_genre
        return {
            "document": doc_meta,
            "preprocess": {
                "mode": mode,
                "effective_mode": effective_mode,
                "orig_chars": rep.orig_chars,
                "clean_chars": rep.clean_chars,
                "applied": rep.applied,
            },
            "summary": analyzed["summary"],
            "processed_text": rep.text,
            "spans": analyzed["spans"],
        }

    def analyze_file(
        self,
        path: str | Path,
        *,
        mode: str = "auto",
        chunk_tokens: int = 320,
        context_tokens: int = 64,
        baseline: str = "paper",
        metric: str = "auto",
        on_status: Optional[Callable[[str, str], None]] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        """Extract and analyze a document from disk."""
        mode, chunk_tokens, context_tokens, baseline, metric = validate_analysis_params(
            mode, chunk_tokens, context_tokens, baseline, metric
        )
        self.ensure_ready()
        extracted = self.extract_input(file_path=path)
        return self.analyze_document(
            extracted,
            mode=mode,
            chunk_tokens=chunk_tokens,
            context_tokens=context_tokens,
            baseline=baseline,
            metric=metric,
            on_status=on_status,
            on_progress=on_progress,
        )

    def analyze_bytes(
        self,
        file_bytes: bytes,
        filename: str,
        *,
        mode: str = "auto",
        chunk_tokens: int = 320,
        context_tokens: int = 64,
        baseline: str = "paper",
        metric: str = "auto",
        on_status: Optional[Callable[[str, str], None]] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        """Extract and analyze raw document bytes."""
        mode, chunk_tokens, context_tokens, baseline, metric = validate_analysis_params(
            mode, chunk_tokens, context_tokens, baseline, metric
        )
        self.ensure_ready()
        extracted = self.extract_input(file_bytes=file_bytes, filename=filename)
        return self.analyze_document(
            extracted,
            mode=mode,
            chunk_tokens=chunk_tokens,
            context_tokens=context_tokens,
            baseline=baseline,
            metric=metric,
            on_status=on_status,
            on_progress=on_progress,
        )

    def analyze_text(
        self,
        text: str,
        *,
        filename: str = "pasted.txt",
        mode: str = "auto",
        chunk_tokens: int = 320,
        context_tokens: int = 64,
        baseline: str = "paper",
        metric: str = "auto",
        on_status: Optional[Callable[[str, str], None]] = None,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        """Analyze raw input text."""
        mode, chunk_tokens, context_tokens, baseline, metric = validate_analysis_params(
            mode, chunk_tokens, context_tokens, baseline, metric
        )
        self.ensure_ready()
        extracted = self.extract_input(text=text, filename=filename)
        return self.analyze_document(
            extracted,
            mode=mode,
            chunk_tokens=chunk_tokens,
            context_tokens=context_tokens,
            baseline=baseline,
            metric=metric,
            on_status=on_status,
            on_progress=on_progress,
        )


__all__ = [
    "EngineError",
    "InferenceEngine",
    "MODEL_DISPLAY_NAME",
    "MODEL_SPECS",
    "MODEL_SPEC_MAP",
    "MockScorer",
    "ModelConflictError",
    "ModelNotReadyError",
    "ModelSpec",
    "UnprocessableInputError",
    "ValidationError",
    "close_scorer",
    "create_scorer",
    "probe_models",
    "validate_analysis_params",
]
