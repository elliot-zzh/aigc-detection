"""Subprocess wrapper for the standalone C++ `bin/logit_scorer` binary."""

from __future__ import annotations

import collections
import json
import os
import selectors
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

DEFAULT_BINARY = Path(__file__).resolve().parents[2] / "bin" / "logit_scorer"
MUSE_HF_GLOB = (
    "models--meta-models--Muse-Glimmer-1.5-30B-GGUF/snapshots/*/"
    "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
)


def resolve_muse_model_path(explicit: str | Path | None = None) -> Path:
    """Resolve `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from override or HF cache."""
    if explicit is not None:
        return Path(explicit).expanduser()
    env_override = os.environ.get("AIGC_MODEL_PATH")
    if env_override:
        return Path(env_override).expanduser()
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    matches = sorted(hub_root.glob(MUSE_HF_GLOB))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Muse-Glimmer GGUF model not found under {hub_root / MUSE_HF_GLOB}. "
        "Set AIGC_MODEL_PATH to the .gguf path."
    )


def utf8_byte_spans_to_char_offsets(
    text: str, byte_spans: list[list[int]]
) -> list[tuple[int, int]]:
    """Convert UTF-8 byte spans `[byte_start, byte_end]` to Python `str` char offsets.

    Handles multi-byte characters split across consecutive BPE/byte-fallback tokens:
    any non-empty byte span touching a character maps to a range covering that character.
    """
    raw = text.encode("utf-8")
    n_bytes = len(raw)
    n_chars = len(text)
    if n_bytes == 0:
        return [(0, 0) for _ in byte_spans]

    b2c = [0] * (n_bytes + 1)
    bpos = 0
    for cidx, ch in enumerate(text):
        clen = len(ch.encode("utf-8"))
        for k in range(clen):
            b2c[bpos + k] = cidx
        bpos += clen
    b2c[n_bytes] = n_chars

    offsets: list[tuple[int, int]] = []
    for sp in byte_spans:
        bs = max(0, min(n_bytes, int(sp[0])))
        be = max(bs, min(n_bytes, int(sp[1])))
        if bs == be:
            ci = b2c[bs]
            offsets.append((ci, ci))
        else:
            cs = b2c[bs]
            ce = min(n_chars, b2c[be - 1] + 1)
            offsets.append((cs, max(cs, ce)))
    return offsets


class LlamaCppScorer:
    """Streaming JSONL client for `bin/logit_scorer`.

    Loads the GGUF model once and streams JSONL requests over stdin,
    reading JSON progress/result lines from stdout.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        binary_path: str | Path = DEFAULT_BINARY,
        n_ctx: int = 2048,
        n_gpu_layers: int = 99,
        cpd_window: int = 32,
        cpd_mode: str = "strided",
        lastde_samples: int = 100,
        seed: int = 42,
        max_tokens: Optional[int] = None,
        timeout: float = 300.0,
    ) -> None:
        self.model_path = str(model_path)
        self.binary_path = str(binary_path)
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.cpd_window = cpd_window
        self.cpd_mode = cpd_mode
        self.lastde_samples = lastde_samples
        self.seed = seed
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.device = "metal" if n_gpu_layers != 0 else "cpu"
        self._proc: Optional[subprocess.Popen[str]] = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=200)
        self._stderr_thread: Optional[threading.Thread] = None

    def _drain_stderr(self, stream: Any) -> None:
        try:
            for line in stream:
                self._stderr_tail.append(line)
        except (OSError, ValueError):
            pass

    def _build_cmd(self) -> list[str]:
        cmd = [
            self.binary_path,
            "--model",
            self.model_path,
            "--n-ctx",
            str(self.n_ctx),
            "--n-gpu-layers",
            str(self.n_gpu_layers),
            "--cpd-window",
            str(self.cpd_window),
            "--cpd-mode",
            str(self.cpd_mode),
            "--lastde-samples",
            str(self.lastde_samples),
            "--seed",
            str(self.seed),
        ]
        if self.max_tokens is not None:
            cmd.extend(["--max-tokens", str(self.max_tokens)])
        return cmd

    def _readline_with_timeout(self, sample_id: str) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        sel = selectors.DefaultSelector()
        try:
            sel.register(self._proc.stdout, selectors.EVENT_READ)
            events = sel.select(timeout=self.timeout)
            if not events:
                self.close()
                raise TimeoutError(
                    f"logit_scorer timed out after {self.timeout}s on sample {sample_id!r}"
                )
        finally:
            sel.close()

        line = self._proc.stdout.readline()
        if not line:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=2.0)
            stderr_tail = "".join(self._stderr_tail)[-2000:]
            rc = self._proc.poll()
            self.close()
            raise RuntimeError(
                f"logit_scorer exited unexpectedly (rc={rc}) on sample {sample_id!r}. "
                f"stderr: {stderr_tail}"
            )
        return line

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not Path(self.binary_path).is_file():
            raise FileNotFoundError(f"logit_scorer binary not found: {self.binary_path}")
        if not Path(self.model_path).is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self._stderr_tail.clear()
        self._proc = subprocess.Popen(
            self._build_cmd(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stderr is not None
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            args=(self._proc.stderr,),
            daemon=True,
        )
        self._stderr_thread.start()

    def close(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        self._proc = None
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
            self._stderr_thread = None

    def __enter__(self) -> "LlamaCppScorer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def score_one(self, sample_id: str, text: str) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None

        payload = json.dumps({"id": sample_id, "text": text}, ensure_ascii=False)
        self._proc.stdin.write(payload + "\n")
        self._proc.stdin.flush()
        return json.loads(self._readline_with_timeout(sample_id))

    def score_long(
        self,
        text: str,
        *,
        chunk_tokens: int = 320,
        context_tokens: int = 64,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        """Score arbitrary-length text via sliding windows and return token-level stats."""
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None

        sample_id = "long_doc"
        req = {
            "id": sample_id,
            "text": text,
            "return_tokens": True,
            "stream_progress": on_progress is not None,
            "chunk_tokens": int(chunk_tokens),
            "context_tokens": int(context_tokens),
        }
        self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

        while True:
            raw_line = self._readline_with_timeout(sample_id)
            obj = json.loads(raw_line)
            if obj.get("event") == "progress":
                if on_progress is not None:
                    on_progress(int(obj["chunk"]), int(obj["total_chunks"]))
                continue
            break

        err = obj.get("error")
        if err is not None and err != "too_few_tokens":
            raise RuntimeError(f"logit_scorer error: {err}")

        byte_spans = obj.get("token_byte_spans", [])
        offsets = utf8_byte_spans_to_char_offsets(text, byte_spans)
        scored_idx = np.asarray(obj.get("scored_token_indices", []), dtype=np.int64)
        raw_lps = obj.get("log_probs", [])
        log_probs = np.asarray(
            [float("nan") if v is None else float(v) for v in raw_lps],
            dtype=np.float32,
        )
        ranks = np.asarray(obj.get("ranks", []), dtype=np.int32)

        return {
            "n_tokens": int(obj.get("n_tokens", 0)),
            "n_chunks": int(obj.get("n_chunks", 0)),
            "latency_ms": float(obj.get("latency_ms") or 0.0),
            "token_offsets": offsets,
            "scored_token_indices": scored_idx,
            "log_probs": log_probs,
            "ranks": ranks,
            "metrics": obj.get("metrics", {}),
        }

    def score_many(self, items: Iterable[tuple[str, str]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        with self:
            for sample_id, text in items:
                results.append(self.score_one(sample_id, text))
        return results
