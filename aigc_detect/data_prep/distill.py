"""Leak-free distillation payload preparation and train-only token calibration."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from aigc_detect.data_prep.corpus import load_jsonl

EPS_VAR_DEFAULT = 1e-12
W_FDG_DEFAULT = 0.65
W_LAPD_DEFAULT = 0.35
CLIP_Z_DEFAULT = 3.0
SMOOTH_WIN_DEFAULT = 5


def _sigmoid(x: float) -> float:
    xc = float(np.clip(x, -60.0, 60.0))
    return float(1.0 / (1.0 + np.exp(-xc)))


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def _fit_1d_logreg(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(x.reshape(-1, 1), y)
    a = float(lr.coef_[0, 0])
    b = float(lr.intercept_[0])
    z0 = -b / a if abs(a) > 1e-12 else 0.0
    return a, b, float(z0)


def compute_token_signals(
    raw_npz: Mapping[str, np.ndarray],
    *,
    eps_var: float = EPS_VAR_DEFAULT,
) -> dict[str, np.ndarray]:
    """Compute per-token contrast FDG signals and optional LAPD signal from raw arrays.

    Required keys in ``raw_npz``: ``lp_p``, ``mu_p``, ``var_p``, ``lp_b``, ``mu_b``, ``var_b``.
    Optional LAPD keys: ``s_obs_lapd``, ``mu_lapd``, ``var_lapd``.
    """
    lp_p = np.asarray(raw_npz["lp_p"], dtype=np.float64)
    mu_p = np.asarray(raw_npz["mu_p"], dtype=np.float64)
    var_p = np.maximum(np.asarray(raw_npz["var_p"], dtype=np.float64), 0.0)

    lp_b = np.asarray(raw_npz["lp_b"], dtype=np.float64)
    mu_b = np.asarray(raw_npz["mu_b"], dtype=np.float64)
    var_b = np.maximum(np.asarray(raw_npz["var_b"], dtype=np.float64), 0.0)

    neg_fdg_norm_p = -(lp_p - mu_p) / np.sqrt(var_p + eps_var)
    neg_fdg_norm_b = -(lp_b - mu_b) / np.sqrt(var_b + eps_var)
    delta_neg_fdg_norm = neg_fdg_norm_p - neg_fdg_norm_b

    signals: dict[str, np.ndarray] = {
        "neg_fdg_norm_p": neg_fdg_norm_p,
        "neg_fdg_norm_b": neg_fdg_norm_b,
        "delta_neg_fdg_norm": delta_neg_fdg_norm,
    }

    if all(k in raw_npz for k in ("s_obs_lapd", "mu_lapd", "var_lapd")):
        s_obs = np.asarray(raw_npz["s_obs_lapd"], dtype=np.float64)
        mu_lapd = np.asarray(raw_npz["mu_lapd"], dtype=np.float64)
        var_lapd = np.maximum(np.asarray(raw_npz["var_lapd"], dtype=np.float64), 0.0)
        signals["lapd_tok"] = (s_obs - mu_lapd) / np.sqrt(var_lapd + eps_var)

    return signals


def centered_rolling_mean(x: np.ndarray, window: int = SMOOTH_WIN_DEFAULT) -> np.ndarray:
    """Edge-normalized centered rolling mean preserving input array length."""
    arr = np.asarray(x, dtype=np.float64)
    if window <= 1 or arr.size <= 1:
        return arr.copy()
    half = window // 2
    cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
    n = arr.size
    idx = np.arange(n)
    lo = np.maximum(0, idx - half)
    hi = np.minimum(n, idx + half + 1)
    return (cs[hi] - cs[lo]) / (hi - lo)


def _row_doc_id(row: Mapping[str, Any]) -> str:
    doc_id = row.get("doc_id") or row.get("id")
    if not doc_id:
        raise ValueError(f"Row is missing 'doc_id'/'id': {dict(row)!r}")
    return str(doc_id)


def group_stratified_split(
    rows: Sequence[Mapping[str, Any]],
    *,
    val_frac: float = 0.25,
    seed: int = 42,
    group_key: str = "orig_id",
    label_key: str = "label",
    strata_keys: tuple[str, ...] = ("genre", "humanized"),
) -> tuple[list[str], list[str]]:
    """Split document IDs into train/val grouped by ``group_key`` with label/strata balance.

    Raises ``ValueError`` if any group contains mixed labels or if group leakage occurs.
    """
    if not (0.0 <= val_frac < 1.0):
        raise ValueError(f"val_frac must be in [0, 1), got {val_frac}")

    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    doc_to_group: dict[str, str] = {}

    for row in rows:
        did = _row_doc_id(row)
        raw_gid = row.get(group_key)
        gid = str(raw_gid) if raw_gid not in (None, "") else did
        groups[gid].append(row)
        doc_to_group[did] = gid

    strata: dict[tuple[Any, ...], list[str]] = defaultdict(list)
    for gid, members in groups.items():
        labels = {int(m[label_key]) for m in members}
        if len(labels) != 1:
            raise ValueError(
                f"Group {gid!r} has non-homogeneous labels for key {label_key!r}: {sorted(labels)}"
            )
        lbl = next(iter(labels))
        first = members[0]
        skey = (lbl, *(str(first.get(k, "")) for k in strata_keys))
        strata[skey].append(gid)

    rng = np.random.default_rng(seed)
    train_ids: set[str] = set()
    val_ids: set[str] = set()

    for skey in sorted(strata):
        gids = sorted(strata[skey])
        rng.shuffle(gids)
        if val_frac == 0.0 or len(gids) < 2:
            n_val = 0
        else:
            n_val = max(1, int(round(len(gids) * val_frac)))
            n_val = min(n_val, len(gids) - 1)
        for gid in gids[:n_val]:
            for m in groups[gid]:
                val_ids.add(_row_doc_id(m))
        for gid in gids[n_val:]:
            for m in groups[gid]:
                train_ids.add(_row_doc_id(m))

    train_groups = {doc_to_group[d] for d in train_ids}
    val_groups = {doc_to_group[d] for d in val_ids}
    if not train_groups.isdisjoint(val_groups):
        overlap = sorted(train_groups & val_groups)
        raise ValueError(f"Group leakage detected across train/val: {overlap[:5]}")

    return sorted(train_ids), sorted(val_ids)


def soft_weight_moderate(
    label: int,
    n_tok: int,
    z_chunk: float,
    z0_c: float,
    c_std: float,
    *,
    ref_tokens: float = 400.0,
) -> float:
    """Compute moderate teacher-agreement and length-aware chunk weight."""
    zc = (float(z_chunk) - float(z0_c)) / max(float(c_std), 1e-6)
    sign = 1.0 if int(label) == 1 else -1.0
    margin = sign * zc
    frac = min(1.0, max(0.0, float(n_tok)) / max(float(ref_tokens), 1e-6))
    agree = 0.05 + 0.95 * _sigmoid(2.5 * margin)
    len_w = frac ** (1.0 if margin < 0.0 else 0.5)
    return float(agree * len_w)


def _transform_doc_z(
    sig: Mapping[str, np.ndarray],
    cal: Mapping[str, Any],
    *,
    chunk_idx: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, int]]]:
    fdg = np.asarray(sig["delta_neg_fdg_norm"], dtype=np.float64)
    fc = cal["fdg"]
    zf = (np.clip(fdg, fc["p0.5"], fc["p99.5"]) - fc["mu"]) / fc["std"]

    w_fdg = float(cal["weights"]["delta_neg_fdg_norm"])
    w_lapd = float(cal["weights"]["lapd_norm"])
    clip_z = float(cal["clip_z"])
    smooth_win = int(cal["smooth_win"])

    if cal["lapd"] is not None and "lapd_tok" in sig and w_lapd != 0.0:
        lapd = np.asarray(sig["lapd_tok"], dtype=np.float64)
        lc = cal["lapd"]
        zl = (np.clip(lapd, lc["p0.5"], lc["p99.5"]) - lc["mu"]) / lc["std"]
        z_raw = np.clip(w_fdg * zf + w_lapd * zl, -clip_z, clip_z)
    else:
        z_raw = np.clip(zf, -clip_z, clip_z)

    if chunk_idx is None:
        ci = np.zeros(z_raw.size, dtype=np.int64)
    else:
        ci = np.asarray(chunk_idx)

    z_smooth = np.empty_like(z_raw)
    chunks: list[tuple[float, int]] = []
    for k in np.unique(ci):
        mask = ci == k
        z_smooth[mask] = centered_rolling_mean(z_raw[mask], smooth_win)
        chunks.append((float(z_raw[mask].mean()), int(mask.sum())))

    return z_raw, z_smooth, chunks


def fit_train_only_token_calibration(
    doc_signals: Mapping[str, Mapping[str, np.ndarray]],
    doc_labels: Mapping[str, int],
    train_ids: Sequence[str],
    val_ids: Sequence[str] = (),
    *,
    w_fdg: float = W_FDG_DEFAULT,
    w_lapd: float = W_LAPD_DEFAULT,
    clip_z: float = CLIP_Z_DEFAULT,
    smooth_win: int = SMOOTH_WIN_DEFAULT,
    min_chunk_tokens: int = 400,
    doc_chunk_idx: Optional[Mapping[str, np.ndarray]] = None,
) -> dict[str, Any]:
    """Fit winsorization, robust z-scoring, and 1D LogReg strictly on ``train_ids``.

    Supports both dual-signal (``delta_neg_fdg_norm`` + ``lapd_tok``) and
    single-signal (``delta_neg_fdg_norm`` only) inputs.
    """
    if not train_ids:
        raise ValueError("train_ids must be non-empty")

    has_lapd = all("lapd_tok" in doc_signals[d] for d in train_ids)
    if has_lapd:
        eff_w_fdg = float(w_fdg)
        eff_w_lapd = float(w_lapd)
        mode = "dual_signal"
    else:
        eff_w_fdg = 1.0
        eff_w_lapd = 0.0
        mode = "single_signal"

    tr_fdg = np.concatenate(
        [np.asarray(doc_signals[d]["delta_neg_fdg_norm"], dtype=np.float64) for d in train_ids]
    )
    fdg_lo, fdg_hi = (float(x) for x in np.percentile(tr_fdg, [0.5, 99.5]))
    tr_fdg_w = np.clip(tr_fdg, fdg_lo, fdg_hi)
    fdg_mu = float(tr_fdg_w.mean())
    fdg_std = max(float(tr_fdg_w.std()), 1e-12)

    lapd_cal: Optional[dict[str, float]] = None
    if has_lapd:
        tr_lapd = np.concatenate(
            [np.asarray(doc_signals[d]["lapd_tok"], dtype=np.float64) for d in train_ids]
        )
        lapd_lo, lapd_hi = (float(x) for x in np.percentile(tr_lapd, [0.5, 99.5]))
        tr_lapd_w = np.clip(tr_lapd, lapd_lo, lapd_hi)
        lapd_mu = float(tr_lapd_w.mean())
        lapd_std = max(float(tr_lapd_w.std()), 1e-12)
        lapd_cal = {
            "p0.5": lapd_lo,
            "p99.5": lapd_hi,
            "mu": lapd_mu,
            "std": lapd_std,
        }

    cal: dict[str, Any] = {
        "mode": mode,
        "weights": {"delta_neg_fdg_norm": eff_w_fdg, "lapd_norm": eff_w_lapd},
        "clip_z": float(clip_z),
        "smooth_win": int(smooth_win),
        "min_chunk_tokens": int(min_chunk_tokens),
        "fdg": {
            "p0.5": fdg_lo,
            "p99.5": fdg_hi,
            "mu": fdg_mu,
            "std": fdg_std,
        },
        "lapd": lapd_cal,
    }

    tr_z_list: list[np.ndarray] = []
    tr_y_list: list[np.ndarray] = []
    tr_cz: list[float] = []
    tr_cy: list[int] = []
    tr_cl: list[int] = []

    for did in train_ids:
        lbl = int(doc_labels[did])
        cidx = doc_chunk_idx.get(did) if doc_chunk_idx is not None else None
        _, z_smooth, chunks = _transform_doc_z(doc_signals[did], cal, chunk_idx=cidx)
        tr_z_list.append(z_smooth)
        tr_y_list.append(np.full(z_smooth.size, lbl, dtype=np.int8))
        for zc, ntok in chunks:
            tr_cz.append(zc)
            tr_cy.append(lbl)
            tr_cl.append(ntok)

    tr_z_all = np.concatenate(tr_z_list)
    tr_y_all = np.concatenate(tr_y_list)
    if np.unique(tr_y_all).size < 2:
        raise ValueError("Training split must contain both classes (0 and 1)")

    a_tok, b_tok, z0_tok = _fit_1d_logreg(tr_z_all, tr_y_all)

    tr_cz_arr = np.asarray(tr_cz, dtype=np.float64)
    tr_cy_arr = np.asarray(tr_cy, dtype=np.int8)
    tr_cl_arr = np.asarray(tr_cl, dtype=np.int64)
    fit_mask = tr_cl_arr >= min_chunk_tokens
    if fit_mask.sum() >= 2 and np.unique(tr_cy_arr[fit_mask]).size == 2:
        used_min_tok = int(min_chunk_tokens)
    else:
        fit_mask = np.ones(tr_cz_arr.size, dtype=bool)
        used_min_tok = 0

    a_c, b_c, z0_c = _fit_1d_logreg(tr_cz_arr[fit_mask], tr_cy_arr[fit_mask])
    c_mu = float(tr_cz_arr[fit_mask].mean())
    c_std = max(float(tr_cz_arr[fit_mask].std()), 1e-12)

    cal["token_logreg"] = {"a": a_tok, "b": b_tok, "z0": z0_tok}
    cal["chunk_logreg"] = {
        "a": a_c,
        "b": b_c,
        "z0": z0_c,
        "mu": c_mu,
        "std": c_std,
        "min_tokens": used_min_tok,
    }
    cal["train_summary"] = {
        "n_docs": len(train_ids),
        "n_tokens": int(tr_z_all.size),
        "n_chunks": int(tr_cz_arr.size),
        "tok_smooth_auroc": _safe_auroc(tr_y_all, tr_z_all),
        "chunk_auroc": _safe_auroc(tr_cy_arr, tr_cz_arr),
    }

    if val_ids:
        val_z_list: list[np.ndarray] = []
        val_y_list: list[np.ndarray] = []
        val_cz: list[float] = []
        val_cy: list[int] = []
        for did in val_ids:
            lbl = int(doc_labels[did])
            cidx = doc_chunk_idx.get(did) if doc_chunk_idx is not None else None
            _, z_smooth, chunks = _transform_doc_z(doc_signals[did], cal, chunk_idx=cidx)
            val_z_list.append(z_smooth)
            val_y_list.append(np.full(z_smooth.size, lbl, dtype=np.int8))
            for zc, _ in chunks:
                val_cz.append(zc)
                val_cy.append(lbl)
        val_z_all = np.concatenate(val_z_list)
        val_y_all = np.concatenate(val_y_list)
        val_cz_arr = np.asarray(val_cz, dtype=np.float64)
        val_cy_arr = np.asarray(val_cy, dtype=np.int8)
        val_err = (val_cz_arr >= z0_c).astype(np.int8) != val_cy_arr
        cal["val_teacher"] = {
            "n_docs": len(val_ids),
            "n_tokens": int(val_z_all.size),
            "n_chunks": int(val_cz_arr.size),
            "n_teacher_err_chunks": int(val_err.sum()),
            "tok_smooth_auroc": _safe_auroc(val_y_all, val_z_all),
            "chunk_auroc": _safe_auroc(val_cy_arr, val_cz_arr),
        }

    return cal


def prepare_distillation_payload(
    summary_jsonl: str | Path,
    docs_npz_dir: str | Path,
    output_dir: str | Path,
    *,
    val_frac: float = 0.25,
    seed: int = 42,
    w_fdg: float = W_FDG_DEFAULT,
    w_lapd: float = W_LAPD_DEFAULT,
    clip_z: float = CLIP_Z_DEFAULT,
    smooth_win: int = SMOOTH_WIN_DEFAULT,
    split_file: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Build leak-free ``split.json``, ``calibration_train_only.json``, and ``tokens_smoothed.npz``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_dir = Path(docs_npz_dir)

    rows = load_jsonl(summary_jsonl)
    by_id: dict[str, dict[str, Any]] = {}
    doc_labels: dict[str, int] = {}
    for row in rows:
        did = _row_doc_id(row)
        by_id[did] = row
        doc_labels[did] = int(row["label"])

    if split_file is not None:
        split_data = json.loads(Path(split_file).read_text(encoding="utf-8"))
        train_ids = [str(x) for x in split_data["train_ids"]]
        val_ids = [str(x) for x in split_data["val_ids"]]
        # Validate zero orig_id leakage when provided
        train_groups = {
            str(by_id[d].get("orig_id") or d) for d in train_ids if d in by_id
        }
        val_groups = {
            str(by_id[d].get("orig_id") or d) for d in val_ids if d in by_id
        }
        if not train_groups.isdisjoint(val_groups):
            raise ValueError("Provided split_file contains orig_id overlap between train and val")
    else:
        train_ids, val_ids = group_stratified_split(rows, val_frac=val_frac, seed=seed)

    doc_signals: dict[str, dict[str, np.ndarray]] = {}
    doc_meta_arrays: dict[str, dict[str, np.ndarray]] = {}
    doc_chunk_idx: dict[str, np.ndarray] = {}

    for did in sorted(by_id):
        npz_path = npz_dir / f"{did}.npz"
        with np.load(npz_path) as raw:
            sig = compute_token_signals(raw)
            n = sig["delta_neg_fdg_norm"].size
            cs = np.asarray(raw["char_start"], dtype=np.int32) if "char_start" in raw else np.arange(n, dtype=np.int32)
            ce = np.asarray(raw["char_end"], dtype=np.int32) if "char_end" in raw else (cs + 1).astype(np.int32)
            ci = np.asarray(raw["chunk_idx"], dtype=np.int16) if "chunk_idx" in raw else np.zeros(n, dtype=np.int16)
        doc_signals[did] = sig
        doc_meta_arrays[did] = {"cs": cs, "ce": ce, "chunk_idx": ci}
        doc_chunk_idx[did] = ci

    cal = fit_train_only_token_calibration(
        doc_signals,
        doc_labels,
        train_ids,
        val_ids,
        w_fdg=w_fdg,
        w_lapd=w_lapd,
        clip_z=clip_z,
        smooth_win=smooth_win,
        doc_chunk_idx=doc_chunk_idx,
    )

    packed: dict[str, np.ndarray] = {}
    for did in sorted(by_id):
        meta = doc_meta_arrays[did]
        z_raw, z_smooth, _ = _transform_doc_z(doc_signals[did], cal, chunk_idx=meta["chunk_idx"])
        packed[f"{did}__cs"] = meta["cs"]
        packed[f"{did}__ce"] = meta["ce"]
        packed[f"{did}__chunk_idx"] = meta["chunk_idx"]
        packed[f"{did}__z_raw"] = z_raw.astype(np.float16)
        packed[f"{did}__z_smooth"] = z_smooth.astype(np.float16)

    split_obj = {
        "seed": int(seed),
        "val_frac": float(val_frac),
        "train_ids": train_ids,
        "val_ids": val_ids,
        "train_labels": dict(Counter(doc_labels[d] for d in train_ids)),
        "val_labels": dict(Counter(doc_labels[d] for d in val_ids)),
    }

    split_path = out_dir / "split.json"
    cal_path = out_dir / "calibration_train_only.json"
    tokens_path = out_dir / "tokens_smoothed.npz"

    split_path.write_text(json.dumps(split_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cal_path.write_text(json.dumps(cal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(tokens_path, **packed)

    return {
        "output_dir": str(out_dir),
        "split_path": str(split_path),
        "calibration_path": str(cal_path),
        "tokens_path": str(tokens_path),
        "n_train_docs": len(train_ids),
        "n_val_docs": len(val_ids),
        "mode": cal["mode"],
        "calibration": cal,
    }
