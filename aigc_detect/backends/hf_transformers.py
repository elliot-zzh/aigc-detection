"""Hugging Face Transformers backend for single-model and Base+Instruct (IRM/Binoculars/Cross-Fast-DetectGPT) scoring.

Supports standard causal LMs (`AutoModelForCausalLM`) as well as multimodal-wrapped
text models like Qwen3.5 (`Qwen3_5ForConditionalGeneration` / `AutoModelForImageTextToText`),
falling back cleanly when `AutoModelForCausalLM` does not map the architecture.
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from aigc_detect import metrics as M

GENRE_PROMPTS: dict[str, str] = {
    "paper": "请撰写一篇结构清晰、论证严谨的中文学术论文正文，直接输出正文内容，不要输出开场白或标题。",
    "essay": "请撰写一篇观点鲜明、语言流畅的中文议论文或随笔，直接输出正文内容，不要输出开场白或标题。",
    "general": "请撰写一篇结构清晰、语言流畅的中文文章正文，直接输出正文内容，不要输出开场白或标题。",
}


def _render_chat_prefix_ids(tokenizer: Any, prompt_text: str) -> list[int]:
    """Render a user prompt with chat template (no thinking) to token IDs."""
    messages = [{"role": "user", "content": prompt_text}]
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return list(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def _clean_float(val: float) -> Optional[float]:
    return float(val) if math.isfinite(val) else None


def is_hf_model_cached(repo_id: str) -> bool:
    """Strictly offline check for a usable HF model snapshot (config + weights)."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return False

    try:
        cfg_path = try_to_load_from_cache(repo_id, "config.json")
        if not isinstance(cfg_path, str):
            return False
        snap_dir = Path(cfg_path).parent
        if not snap_dir.is_dir():
            return False
        if (snap_dir / "model.safetensors").is_file():
            return True
        if (snap_dir / "model.safetensors.index.json").is_file():
            return True
        if (snap_dir / "pytorch_model.bin").is_file():
            return True
        if (snap_dir / "pytorch_model.bin.index.json").is_file():
            return True
        return any(snap_dir.glob("model-*.safetensors"))
    except Exception:
        return False


def _load_pretrained_with_dtype(
    auto_cls: Any, model_name_or_path: str, torch_dtype: Any, local_files_only: bool
) -> Any:
    try:
        return auto_cls.from_pretrained(
            model_name_or_path,
            dtype=torch_dtype,
            local_files_only=local_files_only,
        )
    except TypeError:
        return auto_cls.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        )


def _load_hf_model_and_tokenizer(
    model_name_or_path: str,
    device: str,
    torch_dtype: Any,
    local_files_only: bool = False,
):
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, local_files_only=local_files_only
    )
    model = None
    last_err: Optional[Exception] = None

    try:
        from transformers import AutoModelForCausalLM

        model = _load_pretrained_with_dtype(
            AutoModelForCausalLM, model_name_or_path, torch_dtype, local_files_only
        )
    except Exception as exc:  # pragma: no cover - architecture fallback
        last_err = exc

    if model is None:
        # Handle Qwen3.5 (`Qwen3_5ForConditionalGeneration`) and similar architectures
        try:
            from transformers import AutoModelForImageTextToText

            model = _load_pretrained_with_dtype(
                AutoModelForImageTextToText,
                model_name_or_path,
                torch_dtype,
                local_files_only,
            )
        except Exception as exc:  # pragma: no cover - fallback
            raise RuntimeError(
                f"Failed to load {model_name_or_path!r} with AutoModelForCausalLM "
                f"({last_err}) or AutoModelForImageTextToText ({exc})."
            ) from exc

    model.to(device)
    model.eval()
    return model, tokenizer, torch


def _safe_probs_from_lp(lp: Any) -> tuple[Any, Any]:
    import torch

    finite_mask = torch.isfinite(lp)
    safe_lp = torch.where(finite_mask, lp, torch.zeros_like(lp))
    probs = torch.where(finite_mask, torch.exp(safe_lp), torch.zeros_like(lp))
    pos_mask = probs > 0.0
    return probs, pos_mask


def _torch_pass1_metrics(
    logits: Any,
    targets: Any,
    *,
    lastde_samples: int = 100,
    seed: int = 42,
    sampled_l: Optional[np.ndarray] = None,
    precomputed_lp: Optional[Any] = None,
) -> tuple[dict[str, Optional[float]], Any]:
    """Compute pass-1 metrics in float32 on the tensor's device.

    Returns `(metrics_dict, lp)` so callers can reuse `lp` for CPD / dual metrics
    without running `log_softmax` again over a large vocabulary.
    """
    import torch
    import torch.nn.functional as F

    logits_f = logits.float()
    targets_t = targets.to(device=logits_f.device, dtype=torch.long)
    t_count, vocab_size = logits_f.shape
    if t_count == 0:
        empty = {
            "ll": None,
            "log_rank": None,
            "lrr": None,
            "fast_detectgpt": None,
            "lastde": None,
            "lastde_pp": None,
        }
        return empty, precomputed_lp

    lp = precomputed_lp if precomputed_lp is not None else F.log_softmax(logits_f, dim=-1)
    idx = torch.arange(t_count, device=logits_f.device)
    l_obs = lp[idx, targets_t]

    target_z = logits_f[idx, targets_t].unsqueeze(-1)
    ranks = 1 + torch.sum(logits_f > target_z, dim=-1)
    log_ranks = torch.log(ranks.float())

    ll = float(l_obs.mean().item())
    mean_log_r = float(log_ranks.mean().item())
    log_rank = -mean_log_r
    lrr = (-ll) / max(1e-6, mean_log_r)

    probs, pos_mask = _safe_probs_from_lp(lp)
    lp_safe = torch.where(pos_mask, lp, torch.zeros_like(lp))
    mus = torch.sum(probs * lp_safe, dim=-1)
    diffs = lp_safe - mus.unsqueeze(-1)
    vars_ = torch.sum(probs * (diffs * diffs), dim=-1)
    fdg_num = float(torch.sum(l_obs - mus).item())
    fdg_den = math.sqrt(max(0.0, float(torch.sum(vars_).item())) + 1e-12)
    fast_detectgpt = fdg_num / fdg_den

    l_obs_np = l_obs.detach().cpu().numpy().astype(np.float64)
    lastde = M.compute_lastde(l_obs_np)

    if sampled_l is None and lastde_samples > 0 and vocab_size > 0 and math.isfinite(lastde):
        row_sums = probs.sum(dim=-1)
        valid_rows = row_sums > 0.0
        drawn = np.zeros((lastde_samples, t_count), dtype=np.float32)
        if bool(valid_rows.any().item()):
            # CPU multinomial is ~5x faster than MPS for large vocabs (e.g. Qwen3.5 V=248320).
            use_cpu_multinomial = probs.device.type == "mps"
            if not use_cpu_multinomial:
                try:
                    gen = torch.Generator(device=probs.device)
                    gen.manual_seed(seed)
                    safe_probs = probs.clone()
                    if not bool(valid_rows.all().item()):
                        safe_probs[~valid_rows, 0] = 1.0
                    picks = torch.multinomial(
                        safe_probs, lastde_samples, replacement=True, generator=gen
                    )
                    sampled_t = torch.gather(lp, 1, picks)
                    if not bool(valid_rows.all().item()):
                        sampled_t[~valid_rows] = 0.0
                    drawn = sampled_t.transpose(0, 1).detach().cpu().numpy().astype(np.float32)
                except Exception:
                    use_cpu_multinomial = True

            if use_cpu_multinomial:
                probs_cpu = probs.detach().cpu()
                valid_cpu = probs_cpu.sum(dim=-1) > 0.0
                safe_probs_cpu = probs_cpu.clone()
                if not bool(valid_cpu.all().item()):
                    safe_probs_cpu[~valid_cpu, 0] = 1.0
                gen_cpu = torch.Generator(device="cpu")
                gen_cpu.manual_seed(seed)
                picks_cpu = torch.multinomial(
                    safe_probs_cpu, lastde_samples, replacement=True, generator=gen_cpu
                )
                lp_cpu = lp.detach().cpu()
                sampled_cpu = torch.gather(lp_cpu, 1, picks_cpu)
                if not bool(valid_cpu.all().item()):
                    sampled_cpu[~valid_cpu] = 0.0
                drawn = sampled_cpu.transpose(0, 1).numpy().astype(np.float32)
        sampled_l = drawn

    lastde_pp = (
        M.compute_lastde_pp_from_samples(lastde, sampled_l)
        if sampled_l is not None and math.isfinite(lastde)
        else float("nan")
    )

    out = {
        "ll": _clean_float(ll),
        "log_rank": _clean_float(log_rank),
        "lrr": _clean_float(lrr),
        "fast_detectgpt": _clean_float(fast_detectgpt),
        "lastde": _clean_float(lastde),
        "lastde_pp": _clean_float(lastde_pp),
    }
    return out, lp


def _torch_cpd_metric(lp_full: Any, logits_q: Any, targets: Any) -> Optional[float]:
    """Compute CPD in float32, mirroring `aigc_detect.metrics.compute_cpd_metric`."""
    import torch
    import torch.nn.functional as F

    targets_t = targets.to(device=lp_full.device, dtype=torch.long)
    m_count = targets_t.shape[0]
    if m_count == 0:
        return None

    lp_p = lp_full.float()
    log_q = F.log_softmax(logits_q.float().to(device=lp_p.device), dim=-1)
    idx = torch.arange(m_count, device=lp_p.device)
    g = lp_p[idx, targets_t] - log_q[idx, targets_t]

    probs, pos_mask = _safe_probs_from_lp(lp_p)
    lp_safe = torch.where(pos_mask, lp_p, torch.zeros_like(lp_p))
    lq_safe = torch.where(pos_mask, log_q, torch.zeros_like(log_q))
    delta = lp_safe - lq_safe

    mus = torch.sum(probs * delta, dim=-1)
    centered = delta - mus.unsqueeze(-1)
    vars_ = torch.sum(probs * (centered * centered), dim=-1)

    num = float(torch.sum(g - mus).item())
    den = math.sqrt(max(0.0, float(torch.sum(vars_).item())) + 1e-12)
    return _clean_float(num / den)


def _torch_dual_metrics_from_lp(
    lp_base: Any, lp_inst: Any, targets: Any
) -> dict[str, Optional[float]]:
    """Compute IRM, Binoculars, and cross-model Fast-DetectGPT from precomputed log-probs."""
    import torch

    targets_t = targets.to(device=lp_base.device, dtype=torch.long)
    t_count = targets_t.shape[0]
    if t_count == 0:
        return {"irm": None, "binoculars": None, "fast_detectgpt_x": None}

    idx = torch.arange(t_count, device=lp_base.device)
    l_base_obs = lp_base[idx, targets_t]
    l_inst_obs = lp_inst[idx, targets_t]

    irm = float(torch.mean(l_inst_obs - l_base_obs).item())

    p_base, pos_mask = _safe_probs_from_lp(lp_base)
    lp_inst_safe = torch.where(pos_mask, lp_inst, torch.zeros_like(lp_inst))

    ppl = float(-torch.mean(l_inst_obs).item())
    mus = torch.sum(p_base * lp_inst_safe, dim=-1)
    xppl = float(-torch.mean(mus).item())
    binoculars = (ppl / xppl) if xppl > 1e-12 else float("nan")

    diffs = lp_inst_safe - mus.unsqueeze(-1)
    vars_ = torch.sum(p_base * (diffs * diffs), dim=-1)
    fdgx_num = float(torch.sum(l_inst_obs - mus).item())
    fdgx_den = math.sqrt(max(0.0, float(torch.sum(vars_).item())) + 1e-12)
    fast_detectgpt_x = fdgx_num / fdgx_den

    return {
        "irm": _clean_float(irm),
        "binoculars": _clean_float(binoculars),
        "fast_detectgpt_x": _clean_float(fast_detectgpt_x),
    }


def _torch_dual_metrics(
    base_logits: Any, inst_logits: Any, targets: Any
) -> dict[str, Optional[float]]:
    """Compute IRM, Binoculars, and cross-model Fast-DetectGPT from raw logits."""
    import torch.nn.functional as F

    lp_base = F.log_softmax(base_logits.float(), dim=-1)
    lp_inst = F.log_softmax(inst_logits.float().to(device=lp_base.device), dim=-1)
    return _torch_dual_metrics_from_lp(lp_base, lp_inst, targets)


class HFTransformersScorer:
    """Zero-shot scorer backed by Hugging Face Transformers.

    If `base_model_path` is also provided, computes dual-model metrics (`irm`,
    `binoculars`, `fast_detectgpt_x`) and Base single-model metrics (`base_*`)
    in addition to the single-model metrics on `model_path`.
    """

    def __init__(
        self,
        model_path: str,
        *,
        base_model_path: Optional[str] = None,
        device: Optional[str] = None,
        dtype: str = "bfloat16",
        local_files_only: bool = False,
        n_ctx: int = 2048,
        cpd_window: int = 32,
        cpd_mode: str = "strided",
        cpd_batch_size: int = 8,
        lastde_samples: int = 100,
        seed: int = 42,
        max_tokens: Optional[int] = None,
    ) -> None:
        import torch
        from transformers import AutoTokenizer

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(dtype, torch.bfloat16)

        self.model_path = model_path
        self.base_model_path = base_model_path
        self.device = device
        self.dtype = dtype
        self.local_files_only = local_files_only
        self.n_ctx = n_ctx
        self.cpd_window = cpd_window
        self.cpd_mode = cpd_mode
        self.cpd_batch_size = max(1, int(cpd_batch_size))
        self.lastde_samples = lastde_samples
        self.seed = seed
        self.max_tokens = max_tokens if max_tokens is not None else max(1, n_ctx - 4)

        self.model, self.tokenizer, self._torch = _load_hf_model_and_tokenizer(
            model_path, device, torch_dtype, local_files_only=local_files_only
        )
        self.base_model = None
        if base_model_path is not None:
            base_tok = AutoTokenizer.from_pretrained(
                base_model_path, local_files_only=local_files_only
            )
            probe = "人工智能文本检测测试。"
            inst_ids = self.tokenizer(probe, add_special_tokens=False)["input_ids"]
            base_ids = base_tok(probe, add_special_tokens=False)["input_ids"]
            del base_tok
            if inst_ids != base_ids:
                raise ValueError(
                    f"Tokenizer mismatch between {model_path!r} ({inst_ids}) "
                    f"and {base_model_path!r} ({base_ids})."
                )
            self.base_model, _, _ = _load_hf_model_and_tokenizer(
                base_model_path, device, torch_dtype, local_files_only=local_files_only
            )

    def _forward_logits(self, model: Any, token_ids: list[int]) -> Any:
        torch = self._torch
        inp = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[0].float()
        return logits

    def _forward_batch_logits(self, model: Any, batch_ids: list[list[int]]) -> Any:
        torch = self._torch
        inp = torch.tensor(batch_ids, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits.float()
        return logits

    def _compute_cpd_on_model(
        self, model: Any, pass1_lp: Any, token_ids: list[int]
    ) -> tuple[Optional[float], int]:
        torch = self._torch
        n = len(token_ids)
        k = self.cpd_window
        if self.cpd_mode == "none" or n <= k:
            return None, 0

        rows: list[Any] = []
        target_positions: list[int] = []

        if self.cpd_mode == "exact":
            windows = [token_ids[t - k : t] for t in range(k, n)]
            all_targets = list(range(k, n))
            for i in range(0, len(windows), self.cpd_batch_size):
                chunk = windows[i : i + self.cpd_batch_size]
                batch_logits = self._forward_batch_logits(model, chunk)
                rows.append(batch_logits[:, -1, :])
                target_positions.extend(all_targets[i : i + self.cpd_batch_size])
                del batch_logits
            logits_q = torch.cat(rows, dim=0)
        else:
            full_windows: list[list[int]] = []
            full_starts: list[int] = []
            tail_windows: list[tuple[int, list[int]]] = []
            for start in range(0, n - k, k):
                end = min(n, start + 2 * k)
                win = token_ids[start:end]
                if len(win) == 2 * k:
                    full_windows.append(win)
                    full_starts.append(start)
                else:
                    tail_windows.append((start, win))

            for i in range(0, len(full_windows), self.cpd_batch_size):
                chunk = full_windows[i : i + self.cpd_batch_size]
                starts = full_starts[i : i + self.cpd_batch_size]
                batch_logits = self._forward_batch_logits(model, chunk)
                # Positions k-1 .. 2*k-2 predict targets start+k .. start+2*k-1
                sliced = batch_logits[:, k - 1 : 2 * k - 1, :]
                rows.append(sliced.reshape(-1, sliced.shape[-1]))
                for st in starts:
                    target_positions.extend(range(st + k, st + 2 * k))
                del batch_logits, sliced

            for st, win in tail_windows:
                win_len = len(win)
                win_logits = self._forward_logits(model, win)
                rows.append(win_logits[k - 1 : win_len - 1, :])
                target_positions.extend(range(st + k, st + win_len))
                del win_logits

            logits_q = torch.cat(rows, dim=0)

        pos_t = torch.tensor(target_positions, dtype=torch.long, device=self.device)
        targets_t = torch.tensor(
            [token_ids[p] for p in target_positions], dtype=torch.long, device=self.device
        )
        lp_slice = pass1_lp[pos_t - 1]
        cpd_val = _torch_cpd_metric(lp_slice, logits_q, targets_t)
        del logits_q, rows, lp_slice
        return cpd_val, len(target_positions)

    def score_one(self, sample_id: str, text: str) -> dict[str, Any]:
        torch = self._torch
        t0 = time.perf_counter()
        try:
            enc = self.tokenizer(text, add_special_tokens=False, return_tensors=None)
            ids: list[int] = list(enc["input_ids"])
            limit = min(self.max_tokens, self.n_ctx - 4)
            if len(ids) > limit:
                ids = ids[:limit]

            if len(ids) < 2:
                return {
                    "id": sample_id,
                    "n_tokens": len(ids),
                    "n_scored": 0,
                    "n_cpd_scored": 0,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "metrics": {
                        "ll": None,
                        "log_rank": None,
                        "lrr": None,
                        "fast_detectgpt": None,
                        "lastde": None,
                        "lastde_pp": None,
                        "cpd": None,
                    },
                    "error": "too_few_tokens",
                }

            targets_t = torch.tensor(ids[1:], dtype=torch.long, device=self.device)

            # Instruct (performer) pass-1
            full_logits = self._forward_logits(self.model, ids)
            pass1_logits = full_logits[:-1]
            result_metrics, lp_inst = _torch_pass1_metrics(
                pass1_logits,
                targets_t,
                lastde_samples=self.lastde_samples,
                seed=self.seed,
            )
            del full_logits, pass1_logits

            # Instruct CPD
            cpd_val, n_cpd_scored = self._compute_cpd_on_model(self.model, lp_inst, ids)
            result_metrics["cpd"] = cpd_val

            # Optional Base (observer) pass + dual-model metrics
            if self.base_model is not None:
                base_full_logits = self._forward_logits(self.base_model, ids)
                base_pass1_logits = base_full_logits[:-1]
                base_metrics, lp_base = _torch_pass1_metrics(
                    base_pass1_logits,
                    targets_t,
                    lastde_samples=self.lastde_samples,
                    seed=self.seed,
                )
                del base_full_logits, base_pass1_logits

                for k, v in base_metrics.items():
                    result_metrics[f"base_{k}"] = v

                base_cpd_val, base_n_cpd = self._compute_cpd_on_model(
                    self.base_model, lp_base, ids
                )
                result_metrics["base_cpd"] = base_cpd_val
                if n_cpd_scored == 0:
                    n_cpd_scored = base_n_cpd

                dual = _torch_dual_metrics_from_lp(lp_base, lp_inst, targets_t)
                result_metrics.update(dual)
                del lp_base

            del lp_inst, targets_t

            return {
                "id": sample_id,
                "n_tokens": len(ids),
                "n_scored": len(ids) - 1,
                "n_cpd_scored": n_cpd_scored,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "metrics": result_metrics,
                "error": None,
            }
        except Exception as exc:
            return {
                "id": sample_id,
                "n_tokens": 0,
                "n_scored": 0,
                "n_cpd_scored": 0,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "metrics": {},
                "error": str(exc),
            }

    def score_long_dual(
        self,
        text: str,
        *,
        chunk_tokens: int = 320,
        context_tokens: int = 64,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        """Score arbitrary-length text with overlapping context windows in float32.

        Returns per-token `l_inst_obs`, `mu`, and `var` arrays for cross-model
        Binoculars and Fast-DetectGPT along with character offset mappings.
        """
        if self.base_model is None:
            raise ValueError("score_long_dual requires base_model_path to be loaded.")

        import torch
        import torch.nn.functional as F

        t0 = time.perf_counter()
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids: list[int] = list(enc["input_ids"])
        offsets: list[tuple[int, int]] = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
        n_tokens = len(ids)

        if n_tokens < 2:
            return {
                "n_tokens": n_tokens,
                "n_chunks": 0,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "token_offsets": offsets,
                "scored_token_indices": np.empty(0, dtype=np.int64),
                "l_inst_obs": np.empty(0, dtype=np.float32),
                "mu": np.empty(0, dtype=np.float32),
                "var": np.empty(0, dtype=np.float32),
            }

        max_window = max(2, self.n_ctx - 4)
        window_budget = min(chunk_tokens + context_tokens, max_window)
        eff_chunk = max(1, min(chunk_tokens, window_budget))

        chunks: list[tuple[int, int]] = [
            (c_start, min(n_tokens, c_start + eff_chunk))
            for c_start in range(0, n_tokens, eff_chunk)
        ]
        total_chunks = len(chunks)

        all_indices: list[np.ndarray] = []
        all_l_inst: list[np.ndarray] = []
        all_mu: list[np.ndarray] = []
        all_var: list[np.ndarray] = []

        with torch.inference_mode():
            for chunk_idx, (c_start, c_end) in enumerate(chunks):
                t_doc_start = max(1, c_start)
                if t_doc_start >= c_end:
                    if on_progress is not None:
                        on_progress(chunk_idx + 1, total_chunks)
                    continue

                w_start = max(0, c_start - context_tokens)
                if c_end - w_start > max_window:
                    w_start = c_end - max_window
                win_ids = ids[w_start:c_end]

                inst_logits = self._forward_logits(self.model, win_ids)
                base_logits = self._forward_logits(self.base_model, win_ids)

                logit_start = t_doc_start - w_start - 1
                logit_end = c_end - w_start - 1
                sub_inst = inst_logits[logit_start:logit_end]
                sub_base = base_logits[logit_start:logit_end]

                lp_inst = F.log_softmax(sub_inst.float(), dim=-1)
                lp_base = F.log_softmax(sub_base.float().to(device=lp_inst.device), dim=-1)

                target_ids = ids[t_doc_start:c_end]
                targets_t = torch.tensor(target_ids, dtype=torch.long, device=lp_inst.device)
                idx_t = torch.arange(len(target_ids), device=lp_inst.device)

                l_inst_obs = lp_inst[idx_t, targets_t]
                p_base, pos_mask = _safe_probs_from_lp(lp_base)
                lp_inst_safe = torch.where(pos_mask, lp_inst, torch.zeros_like(lp_inst))
                mus = torch.sum(p_base * lp_inst_safe, dim=-1)
                diffs = lp_inst_safe - mus.unsqueeze(-1)
                vars_ = torch.sum(p_base * (diffs * diffs), dim=-1)

                all_indices.append(np.arange(t_doc_start, c_end, dtype=np.int64))
                all_l_inst.append(l_inst_obs.detach().cpu().numpy().astype(np.float32))
                all_mu.append(mus.detach().cpu().numpy().astype(np.float32))
                all_var.append(vars_.detach().cpu().numpy().astype(np.float32))

                del (
                    inst_logits,
                    base_logits,
                    sub_inst,
                    sub_base,
                    lp_inst,
                    lp_base,
                    targets_t,
                    idx_t,
                    l_inst_obs,
                    p_base,
                    pos_mask,
                    lp_inst_safe,
                    mus,
                    diffs,
                    vars_,
                )

                if on_progress is not None:
                    on_progress(chunk_idx + 1, total_chunks)

        if all_indices:
            scored_token_indices = np.concatenate(all_indices, axis=0)
            l_inst_arr = np.concatenate(all_l_inst, axis=0)
            mu_arr = np.concatenate(all_mu, axis=0)
            var_arr = np.concatenate(all_var, axis=0)
        else:
            scored_token_indices = np.empty(0, dtype=np.int64)
            l_inst_arr = np.empty(0, dtype=np.float32)
            mu_arr = np.empty(0, dtype=np.float32)
            var_arr = np.empty(0, dtype=np.float32)

        return {
            "n_tokens": n_tokens,
            "n_chunks": total_chunks,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "token_offsets": offsets,
            "scored_token_indices": scored_token_indices,
            "l_inst_obs": l_inst_arr,
            "mu": mu_arr,
            "var": var_arr,
        }

    def score_long(
        self,
        text: str,
        *,
        chunk_tokens: int = 320,
        context_tokens: int = 64,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> dict[str, Any]:
        """Score arbitrary-length text with a single loaded model in float32.

        Returns per-token `log_probs` and exact 1-based `ranks` matching
        `LlamaCppScorer.score_long` and `cpp/metrics_math.hpp`.
        """
        import torch
        import torch.nn.functional as F

        t0 = time.perf_counter()
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids: list[int] = list(enc["input_ids"])
        offsets: list[tuple[int, int]] = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
        n_tokens = len(ids)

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

        max_window = max(2, self.n_ctx - 4)
        window_budget = min(chunk_tokens + context_tokens, max_window)
        eff_chunk = max(1, min(chunk_tokens, window_budget))

        chunks: list[tuple[int, int]] = [
            (c_start, min(n_tokens, c_start + eff_chunk))
            for c_start in range(0, n_tokens, eff_chunk)
        ]
        total_chunks = len(chunks)

        all_indices: list[np.ndarray] = []
        all_log_probs: list[np.ndarray] = []
        all_ranks: list[np.ndarray] = []
        all_mus: list[np.ndarray] = []
        all_vars: list[np.ndarray] = []

        with torch.inference_mode():
            for chunk_idx, (c_start, c_end) in enumerate(chunks):
                t_doc_start = max(1, c_start)
                if t_doc_start >= c_end:
                    if on_progress is not None:
                        on_progress(chunk_idx + 1, total_chunks)
                    continue

                w_start = max(0, c_start - context_tokens)
                if c_end - w_start > max_window:
                    w_start = c_end - max_window
                win_ids = ids[w_start:c_end]

                logits = self._forward_logits(self.model, win_ids)
                logit_start = t_doc_start - w_start - 1
                logit_end = c_end - w_start - 1
                sub = logits[logit_start:logit_end].float()

                lp = F.log_softmax(sub, dim=-1)
                target_ids = ids[t_doc_start:c_end]
                targets_t = torch.tensor(target_ids, dtype=torch.long, device=sub.device)
                idx_t = torch.arange(len(target_ids), device=sub.device)

                l_obs = lp[idx_t, targets_t]
                target_z = sub[idx_t, targets_t].unsqueeze(-1)
                ranks = 1 + torch.sum(sub > target_z, dim=-1)

                probs, pos_mask = _safe_probs_from_lp(lp)
                lp_safe = torch.where(pos_mask, lp, torch.zeros_like(lp))
                mus = torch.sum(probs * lp_safe, dim=-1)
                diffs = lp_safe - mus.unsqueeze(-1)
                vars_ = torch.sum(probs * (diffs * diffs), dim=-1)

                all_indices.append(np.arange(t_doc_start, c_end, dtype=np.int64))
                all_log_probs.append(l_obs.detach().cpu().numpy().astype(np.float32))
                all_ranks.append(ranks.detach().cpu().numpy().astype(np.int32))
                all_mus.append(mus.detach().cpu().numpy().astype(np.float32))
                all_vars.append(vars_.detach().cpu().numpy().astype(np.float32))

                del (
                    logits,
                    sub,
                    lp,
                    targets_t,
                    idx_t,
                    l_obs,
                    target_z,
                    ranks,
                    probs,
                    pos_mask,
                    lp_safe,
                    mus,
                    diffs,
                    vars_,
                )

                if on_progress is not None:
                    on_progress(chunk_idx + 1, total_chunks)

        if all_indices:
            scored_token_indices = np.concatenate(all_indices, axis=0)
            log_probs_arr = np.concatenate(all_log_probs, axis=0)
            ranks_arr = np.concatenate(all_ranks, axis=0)
            mus_arr = np.concatenate(all_mus, axis=0)
            vars_arr = np.concatenate(all_vars, axis=0)
        else:
            scored_token_indices = np.empty(0, dtype=np.int64)
            log_probs_arr = np.empty(0, dtype=np.float32)
            ranks_arr = np.empty(0, dtype=np.int32)
            mus_arr = np.empty(0, dtype=np.float32)
            vars_arr = np.empty(0, dtype=np.float32)

        return {
            "n_tokens": n_tokens,
            "n_chunks": total_chunks,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "token_offsets": offsets,
            "scored_token_indices": scored_token_indices,
            "log_probs": log_probs_arr,
            "ranks": ranks_arr,
            "mus": mus_arr,
            "vars": vars_arr,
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
        """Score arbitrary-length text with prompted Instruct and unprompted Base.

        Pass 1 runs the Instruct model (`self.model`) with the genre chat-template
        prefix prepended as read-only left context on every chunk (`all_chunks`).
        Pass 2 runs the Base model (`self.base_model`) unprompted over the exact
        same chunk boundaries so per-token arrays align index-for-index.
        """
        if self.base_model is None:
            raise ValueError("score_long_contrast requires base_model_path to be loaded.")

        import torch
        import torch.nn.functional as F

        t0 = time.perf_counter()
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids: list[int] = list(enc["input_ids"])
        offsets: list[tuple[int, int]] = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
        n_tokens = len(ids)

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

        prompt_text = GENRE_PROMPTS.get(prompt_genre, GENRE_PROMPTS["paper"])
        prefix_ids = _render_chat_prefix_ids(self.tokenizer, prompt_text)
        p_len = len(prefix_ids)

        max_window = max(2, self.n_ctx - 4)
        inst_max_window = max(2, max_window - p_len)
        window_budget = min(chunk_tokens + context_tokens, inst_max_window)
        eff_chunk = max(1, min(chunk_tokens, window_budget))

        chunks: list[tuple[int, int]] = [
            (c_start, min(n_tokens, c_start + eff_chunk))
            for c_start in range(0, n_tokens, eff_chunk)
        ]
        total_chunks = len(chunks)
        total_steps = 2 * total_chunks

        chunk_plan: list[tuple[int, int, int, int]] = []
        for c_start, c_end in chunks:
            t_doc_start = max(1, c_start)
            w_start = max(0, c_start - context_tokens)
            if c_end - w_start > inst_max_window:
                w_start = c_end - inst_max_window
            if t_doc_start <= w_start and w_start > 0:
                w_start = max(0, t_doc_start - 1)
            chunk_plan.append((c_start, c_end, w_start, t_doc_start))

        all_indices: list[np.ndarray] = []
        inst_log_probs: list[np.ndarray] = []
        inst_ranks: list[np.ndarray] = []
        inst_mus: list[np.ndarray] = []
        inst_vars: list[np.ndarray] = []
        base_log_probs: list[np.ndarray] = []
        base_ranks: list[np.ndarray] = []
        base_mus: list[np.ndarray] = []
        base_vars: list[np.ndarray] = []

        with torch.inference_mode():
            # Pass 1: Instruct (all_chunks prefixing)
            for chunk_idx, (_c_start, c_end, w_start, t_doc_start) in enumerate(chunk_plan):
                if t_doc_start >= c_end:
                    if on_progress is not None:
                        on_progress(chunk_idx + 1, total_steps)
                    continue

                win_ids = prefix_ids + ids[w_start:c_end]
                logits = self._forward_logits(self.model, win_ids)
                logit_start = p_len + (t_doc_start - w_start - 1)
                logit_end = p_len + (c_end - w_start - 1)
                sub = logits[logit_start:logit_end].float()

                lp = F.log_softmax(sub, dim=-1)
                target_ids = ids[t_doc_start:c_end]
                targets_t = torch.tensor(target_ids, dtype=torch.long, device=sub.device)
                idx_t = torch.arange(len(target_ids), device=sub.device)

                l_obs = lp[idx_t, targets_t]
                target_z = sub[idx_t, targets_t].unsqueeze(-1)
                ranks = 1 + torch.sum(sub > target_z, dim=-1)

                probs, pos_mask = _safe_probs_from_lp(lp)
                lp_safe = torch.where(pos_mask, lp, torch.zeros_like(lp))
                mus = torch.sum(probs * lp_safe, dim=-1)
                diffs = lp_safe - mus.unsqueeze(-1)
                vars_ = torch.sum(probs * (diffs * diffs), dim=-1)

                all_indices.append(np.arange(t_doc_start, c_end, dtype=np.int64))
                inst_log_probs.append(l_obs.detach().cpu().numpy().astype(np.float32))
                inst_ranks.append(ranks.detach().cpu().numpy().astype(np.int32))
                inst_mus.append(mus.detach().cpu().numpy().astype(np.float32))
                inst_vars.append(vars_.detach().cpu().numpy().astype(np.float32))

                del (
                    logits,
                    sub,
                    lp,
                    targets_t,
                    idx_t,
                    l_obs,
                    target_z,
                    ranks,
                    probs,
                    pos_mask,
                    lp_safe,
                    mus,
                    diffs,
                    vars_,
                )

                if on_progress is not None:
                    on_progress(chunk_idx + 1, total_steps)

            # Pass 2: Base (unprompted, identical chunk boundaries)
            for chunk_idx, (_c_start, c_end, w_start, t_doc_start) in enumerate(chunk_plan):
                if t_doc_start >= c_end:
                    if on_progress is not None:
                        on_progress(total_chunks + chunk_idx + 1, total_steps)
                    continue

                win_ids = ids[w_start:c_end]
                logits = self._forward_logits(self.base_model, win_ids)
                logit_start = t_doc_start - w_start - 1
                logit_end = c_end - w_start - 1
                sub = logits[logit_start:logit_end].float()

                lp = F.log_softmax(sub, dim=-1)
                target_ids = ids[t_doc_start:c_end]
                targets_t = torch.tensor(target_ids, dtype=torch.long, device=sub.device)
                idx_t = torch.arange(len(target_ids), device=sub.device)

                l_obs = lp[idx_t, targets_t]
                target_z = sub[idx_t, targets_t].unsqueeze(-1)
                ranks = 1 + torch.sum(sub > target_z, dim=-1)

                probs, pos_mask = _safe_probs_from_lp(lp)
                lp_safe = torch.where(pos_mask, lp, torch.zeros_like(lp))
                mus = torch.sum(probs * lp_safe, dim=-1)
                diffs = lp_safe - mus.unsqueeze(-1)
                vars_ = torch.sum(probs * (diffs * diffs), dim=-1)

                base_log_probs.append(l_obs.detach().cpu().numpy().astype(np.float32))
                base_ranks.append(ranks.detach().cpu().numpy().astype(np.int32))
                base_mus.append(mus.detach().cpu().numpy().astype(np.float32))
                base_vars.append(vars_.detach().cpu().numpy().astype(np.float32))

                del (
                    logits,
                    sub,
                    lp,
                    targets_t,
                    idx_t,
                    l_obs,
                    target_z,
                    ranks,
                    probs,
                    pos_mask,
                    lp_safe,
                    mus,
                    diffs,
                    vars_,
                )

                if on_progress is not None:
                    on_progress(total_chunks + chunk_idx + 1, total_steps)

        if all_indices:
            scored_token_indices = np.concatenate(all_indices, axis=0)
            inst_lp_arr = np.concatenate(inst_log_probs, axis=0)
            inst_rk_arr = np.concatenate(inst_ranks, axis=0)
            inst_mu_arr = np.concatenate(inst_mus, axis=0)
            inst_var_arr = np.concatenate(inst_vars, axis=0)
            base_lp_arr = np.concatenate(base_log_probs, axis=0)
            base_rk_arr = np.concatenate(base_ranks, axis=0)
            base_mu_arr = np.concatenate(base_mus, axis=0)
            base_var_arr = np.concatenate(base_vars, axis=0)
        else:
            scored_token_indices = np.empty(0, dtype=np.int64)
            inst_lp_arr = np.empty(0, dtype=np.float32)
            inst_rk_arr = np.empty(0, dtype=np.int32)
            inst_mu_arr = np.empty(0, dtype=np.float32)
            inst_var_arr = np.empty(0, dtype=np.float32)
            base_lp_arr = np.empty(0, dtype=np.float32)
            base_rk_arr = np.empty(0, dtype=np.int32)
            base_mu_arr = np.empty(0, dtype=np.float32)
            base_var_arr = np.empty(0, dtype=np.float32)

        return {
            "n_tokens": n_tokens,
            "n_chunks": total_chunks,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "token_offsets": offsets,
            "scored_token_indices": scored_token_indices,
            "log_probs": inst_lp_arr,
            "ranks": inst_rk_arr,
            "mus": inst_mu_arr,
            "vars": inst_var_arr,
            "base_log_probs": base_lp_arr,
            "base_ranks": base_rk_arr,
            "base_mus": base_mu_arr,
            "base_vars": base_var_arr,
            "prompt_genre": prompt_genre,
        }

    def close(self) -> None:
        self.model = None
        self.base_model = None
        gc.collect()
        if getattr(self, "_torch", None) is not None and self.device == "mps":
            try:
                self._torch.mps.empty_cache()
            except Exception:
                pass

    def __enter__(self) -> "HFTransformersScorer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
