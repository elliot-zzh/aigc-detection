"""Pure-NumPy reference implementations of zero-shot AIGC detection metrics.

Sign conventions:
- ll: higher = more AI
- log_rank: higher = more AI (equals -mean(log(rank)))
- lrr: higher = more AI (equals -ll / max(1e-6, mean(log(rank))))
- fast_detectgpt: higher = more AI
- lastde: higher = more AI
- lastde_pp: higher = more AI
- cpd: higher = more AI
- irm: higher = more AI (mean(log p_instruct(x_t) - log p_base(x_t)))
- binoculars: lower = more AI (standard Hans et al. 2024 ppl / x-ppl ratio)
- fast_detectgpt_x: higher = more AI (cross-model Fast-DetectGPT, Base sampling / Instruct scoring)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log_softmax in float64."""
    x = np.asarray(logits, dtype=np.float64)
    finite_mask = np.isfinite(x)
    x_safe = np.where(finite_mask, x, -np.inf)
    max_x = np.max(x_safe, axis=axis, keepdims=True)
    shifted = np.where(finite_mask, x_safe - max_x, -np.inf)
    exp_x = np.where(finite_mask, np.exp(shifted), 0.0)
    lse = max_x + np.log(np.sum(exp_x, axis=axis, keepdims=True))
    return np.where(finite_mask, x_safe - lse, -np.inf)


def compute_lastde(tps: np.ndarray) -> float:
    """Compute Lastde (TrustMedia-zju, ICLR 2025) from token log-probs sequence.

    Multi-scale coarse-graining tau in {1, 2, 3, 4} (stride 1), sliding window s = 3,
    adjacent cosine similarity binned into eps = 10 * s = 30 uniform intervals over [-1, 1],
    Shannon entropy DE^(tau), Agg-MDE = pop_std({DE^(tau)}) + 1e-6, Lastde = LL / Agg-MDE.
    """
    arr = np.asarray(tps, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return float("nan")

    s = 3
    eps = 10 * s  # 30
    scales = (1, 2, 3, 4)
    ll = float(np.mean(arr))

    des: list[float] = []
    for tau in scales:
        if n < tau + s:
            continue
        n_cg = n - tau + 1
        n_vec = n_cg - s + 1
        if n_vec < 2:
            continue

        # Overlapping stride-1 coarse-graining
        tp = np.array([np.mean(arr[j : j + tau]) for j in range(n_cg)], dtype=np.float64)
        # Sliding window vectors of length s
        vecs = np.stack([tp[m : m + s] for m in range(n_vec)], axis=0)
        a = vecs[:-1]
        b = vecs[1:]
        na = np.sum(a * a, axis=1)
        nb = np.sum(b * b, axis=1)
        dot = np.sum(a * b, axis=1)
        valid = (na > 1e-24) & (nb > 1e-24)
        cs = np.zeros(n_vec - 1, dtype=np.float64)
        cs[valid] = np.clip(dot[valid] / (np.sqrt(na[valid]) * np.sqrt(nb[valid])), -1.0, 1.0)

        bins = np.floor((cs + 1.0) * 0.5 * eps).astype(np.int64)
        bins = np.clip(bins, 0, eps - 1)
        counts = np.bincount(bins, minlength=eps)
        probs = counts[counts > 0].astype(np.float64) / float(n_vec - 1)
        de = float(-np.sum(probs * np.log(probs)))
        des.append(de)

    if not des:
        return float("nan")

    agg_mde = float(np.std(np.asarray(des, dtype=np.float64), ddof=0)) + 1e-6
    return ll / agg_mde


def compute_lastde_pp_from_samples(lastde_obs: float, sampled_l: np.ndarray) -> float:
    """Compute Lastde++ z-score from observed Lastde and (K, T) surrogate log-prob sequences."""
    if not math.isfinite(lastde_obs):
        return float("nan")
    samples = np.asarray(sampled_l, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] == 0:
        return float("nan")
    vals = [compute_lastde(samples[j]) for j in range(samples.shape[0])]
    vals = [v for v in vals if math.isfinite(v)]
    if not vals:
        return float("nan")
    arr = np.asarray(vals, dtype=np.float64)
    return float((lastde_obs - np.mean(arr)) / (np.std(arr, ddof=0) + 1e-6))


def compute_pass1_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    lastde_samples: int = 100,
    seed: int = 42,
    sampled_l: Optional[np.ndarray] = None,
) -> dict[str, Optional[float]]:
    """Compute LL, LogRank, LRR, Fast-DetectGPT, Lastde, Lastde++ from (T, V) logits and (T,) targets.

    If `sampled_l` (shape (K, T)) is provided, it is used directly for Lastde++ instead of
    drawing new samples.
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    t_count, vocab_size = logits.shape
    if t_count == 0:
        return {
            "ll": None,
            "log_rank": None,
            "lrr": None,
            "fast_detectgpt": None,
            "lastde": None,
            "lastde_pp": None,
        }

    lp = log_softmax(logits, axis=-1)
    idx = np.arange(t_count)
    l_obs = lp[idx, targets]

    # Exact 1-based rank on raw logits (equivalent to log_softmax order for finite logits)
    target_z = logits[idx, targets][:, None]
    ranks = 1 + np.sum(logits > target_z, axis=-1)
    log_ranks = np.log(ranks.astype(np.float64))

    ll = float(np.mean(l_obs))
    mean_log_r = float(np.mean(log_ranks))
    log_rank = -mean_log_r
    lrr = (-ll) / max(1e-6, mean_log_r)

    # Analytical Fast-DetectGPT (skip zero-probability entries to avoid 0 * -inf = NaN)
    finite_mask = np.isfinite(lp)
    probs = np.where(finite_mask, np.exp(np.where(finite_mask, lp, -np.inf)), 0.0)
    pos_mask = probs > 0.0
    lp_safe = np.where(pos_mask, lp, 0.0)
    mus = np.sum(np.where(pos_mask, probs * lp_safe, 0.0), axis=-1)
    diffs = lp_safe - mus[:, None]
    vars_ = np.sum(np.where(pos_mask, probs * (diffs * diffs), 0.0), axis=-1)
    fast_detectgpt = float(np.sum(l_obs - mus) / math.sqrt(float(np.sum(vars_)) + 1e-12))

    lastde = compute_lastde(l_obs)

    if sampled_l is None and lastde_samples > 0 and vocab_size > 0 and math.isfinite(lastde):
        rng = np.random.default_rng(seed)
        drawn = np.empty((lastde_samples, t_count), dtype=np.float32)
        for t in range(t_count):
            p_row = probs[t]
            pos = p_row > 0.0
            if not np.any(pos):
                drawn[:, t] = 0.0
                continue
            p_pos = p_row[pos]
            p_pos = p_pos / np.sum(p_pos)
            lp_pos = lp[t, pos]
            u = rng.random(lastde_samples)
            cdf = np.cumsum(p_pos)
            cdf[-1] = 1.0
            picks = np.searchsorted(cdf, u, side="right")
            picks = np.clip(picks, 0, lp_pos.shape[0] - 1)
            drawn[:, t] = lp_pos[picks].astype(np.float32)
        sampled_l = drawn

    lastde_pp = (
        compute_lastde_pp_from_samples(lastde, sampled_l)
        if sampled_l is not None and math.isfinite(lastde)
        else float("nan")
    )

    def _clean(val: float) -> Optional[float]:
        return float(val) if math.isfinite(val) else None

    return {
        "ll": _clean(ll),
        "log_rank": _clean(log_rank),
        "lrr": _clean(lrr),
        "fast_detectgpt": _clean(fast_detectgpt),
        "lastde": _clean(lastde),
        "lastde_pp": _clean(lastde_pp),
    }


def compute_cpd_metric(
    log_p: np.ndarray,
    logits_q: np.ndarray,
    targets: np.ndarray,
) -> Optional[float]:
    """Compute CPD (Context Perturbation Discrepancy, BUPT-tyf 2026).

    Inputs:
        log_p: (M, V) full-context log-probabilities (may contain -inf).
        logits_q: (M, V) perturbed/local-context logits (or log-probs).
        targets: (M,) target token IDs.
    """
    log_p = np.asarray(log_p, dtype=np.float64)
    logits_q = np.asarray(logits_q, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    m_count = targets.shape[0]
    if m_count == 0:
        return None

    log_q = log_softmax(logits_q, axis=-1)
    idx = np.arange(m_count)
    g = log_p[idx, targets] - log_q[idx, targets]

    finite_p = np.isfinite(log_p)
    probs = np.where(finite_p, np.exp(np.where(finite_p, log_p, -np.inf)), 0.0)
    pos_mask = probs > 0.0

    # Replace masked entries with 0.0 before arithmetic so 0 * (-inf) never produces NaN
    lp_safe = np.where(pos_mask, log_p, 0.0)
    lq_safe = np.where(pos_mask, log_q, 0.0)
    delta = lp_safe - lq_safe

    mus = np.sum(np.where(pos_mask, probs * delta, 0.0), axis=-1)
    centered_delta = delta - mus[:, None]
    vars_ = np.sum(np.where(pos_mask, probs * (centered_delta * centered_delta), 0.0), axis=-1)

    score = float(np.sum(g - mus) / math.sqrt(float(np.sum(vars_)) + 1e-12))
    return score if math.isfinite(score) else None


def compute_irm(
    logits_instruct: np.ndarray,
    logits_base: np.ndarray,
    targets: np.ndarray,
) -> Optional[float]:
    """Compute Implicit Reward Model (IRM) score: mean(log p_instruct(x_t) - log p_base(x_t)).

    Higher = more AI.
    """
    targets = np.asarray(targets, dtype=np.int64)
    if targets.shape[0] == 0:
        return None
    lp_inst = log_softmax(logits_instruct, axis=-1)
    lp_base = log_softmax(logits_base, axis=-1)
    idx = np.arange(targets.shape[0])
    score = float(np.mean(lp_inst[idx, targets] - lp_base[idx, targets]))
    return score if math.isfinite(score) else None


def compute_binoculars(
    logits_observer: np.ndarray,
    logits_performer: np.ndarray,
    targets: np.ndarray,
) -> Optional[float]:
    """Compute Binoculars score (Hans et al., 2024): PPL(observer) / X-PPL(observer, performer).

    Standard convention: lower = more AI.
    """
    targets = np.asarray(targets, dtype=np.int64)
    if targets.shape[0] == 0:
        return None
    lp_obs = log_softmax(logits_observer, axis=-1)
    lp_perf = log_softmax(logits_performer, axis=-1)
    idx = np.arange(targets.shape[0])

    # Perplexity of performer under targets: mean NLL (Hans et al. uses performer log-probs for PPL,
    # observer probs * performer log-probs for X-PPL). Note: both forms use cross-entropy.
    ppl = float(-np.mean(lp_perf[idx, targets]))
    finite_obs = np.isfinite(lp_obs)
    p_obs = np.where(finite_obs, np.exp(np.where(finite_obs, lp_obs, -np.inf)), 0.0)
    pos_mask = p_obs > 0.0
    lp_perf_safe = np.where(pos_mask, lp_perf, 0.0)
    xppl = float(-np.mean(np.sum(np.where(pos_mask, p_obs * lp_perf_safe, 0.0), axis=-1)))
    if xppl <= 1e-12:
        return None
    score = ppl / xppl
    return float(score) if math.isfinite(score) else None


def compute_fast_detectgpt_cross(
    logits_ref: np.ndarray,
    logits_score: np.ndarray,
    targets: np.ndarray,
) -> Optional[float]:
    """Compute cross-model Fast-DetectGPT curvature (Bao et al., ICLR 2024).

    Uses `logits_ref` (e.g. Base model) as the sampling distribution and
    `logits_score` (e.g. Instruct model) as the scoring distribution.
    Higher = more AI.
    """
    targets = np.asarray(targets, dtype=np.int64)
    if targets.shape[0] == 0:
        return None
    lp_ref = log_softmax(logits_ref, axis=-1)
    lp_score = log_softmax(logits_score, axis=-1)
    idx = np.arange(targets.shape[0])

    finite_ref = np.isfinite(lp_ref)
    p_ref = np.where(finite_ref, np.exp(np.where(finite_ref, lp_ref, -np.inf)), 0.0)
    pos_mask = p_ref > 0.0

    lp_score_safe = np.where(pos_mask, lp_score, 0.0)
    mus = np.sum(np.where(pos_mask, p_ref * lp_score_safe, 0.0), axis=-1)
    diffs = lp_score_safe - mus[:, None]
    vars_ = np.sum(np.where(pos_mask, p_ref * (diffs * diffs), 0.0), axis=-1)
    l_obs = lp_score[idx, targets]

    score = float(np.sum(l_obs - mus) / math.sqrt(float(np.sum(vars_)) + 1e-12))
    return score if math.isfinite(score) else None
