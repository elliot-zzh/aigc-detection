"""Corpus quality auditing for extracted academic and essay texts."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from aigc_detect.data_prep.corpus import load_jsonl


@dataclass
class AuditThresholds:
    """Configurable thresholds used to emit automatic document quality flags."""

    min_chars: int = 1000
    max_chars: int = 50000
    min_cjk_ratio: float = 0.50
    max_pua: int = 50
    max_control: int = 5
    max_replacement: int = 5
    max_repeat_runs: int = 3


# ---------------------------------------------------------------------------
# Encoding, boilerplate, and non-body patterns
# ---------------------------------------------------------------------------

RE_CID = re.compile(r"\(cid:\d+\)")
RE_PUA = re.compile(r"[\uE000-\uF8FF]")
RE_SUPP_PUA = re.compile(r"[\U000F0000-\U0010FFFF]")
RE_FOUNDER_PUA = re.compile(r"[\uE5CC-\uE5E5]")
RE_FULLWIDTH_ALNUM = re.compile(r"[\uFF10-\uFF19\uFF21-\uFF3A\uFF41-\uFF5A]")
RE_REPLACEMENT = re.compile(r"\uFFFD")
RE_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x80-\x9f]")
RE_CJK_COMPAT_IDEO = re.compile(r"[\uF900-\uFAFF]")
RE_KANGXI_RADICAL = re.compile(r"[\u2E80-\u2FDF]")
RE_BROKEN_GLYPH_RUN = re.compile(r"[\ufffd□■◆◇●○△▲▽▼※★☆▪▫▯]{3,}")
RE_REPEAT_CHAR_RUN = re.compile(r"([^\s\d\-_=—–·\.。\*])\1{9,}")
RE_INVISIBLE = re.compile(r"[\ufeff\u200b-\u200d\u2060\u00ad]")

RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_LATIN = re.compile(r"[A-Za-z]")
RE_DIGIT = re.compile(r"\d")
RE_MATH_SYMBOLS = re.compile(r"[=<>≤≥≠≈±×÷∑∏∫√∞∂∇∈∉⊂⊃∪∩→←⇒⇔α-ωΑ-Ω∥⊥]")
RE_TABLE_PIPE = re.compile(r"[|│┃║╠╣╦╩╬┼─━═]{2,}|\|[^|\n]+\|")

BOILERPLATE_PATTERNS: dict[str, re.Pattern[str]] = {
    "academic_watermark": re.compile(r"中国知网|CNKI|www\.cnki\.net|kns\.cnki\.net", re.IGNORECASE),
    "online_first": re.compile(r"网络首发|优先出版|网络出版时间|网络出版地址|网络出版网址"),
    "download_time": re.compile(r"下载时间|下载日期"),
    "received_revised": re.compile(
        r"收稿日期|修回日期|录用日期|修稿日期|定稿日期|接受日期|投稿日期|网络首发日期|收稿时间|修改时间"
    ),
    "funding": re.compile(r"基金项目\s*[:：]|资助项目\s*[:：]|Supported by\b", re.IGNORECASE),
    "author_bio": re.compile(r"作者简介\s*[:：]|第一作者\s*[:：]|作者单位\s*[:：]"),
    "corr_author": re.compile(
        r"通讯作者\s*[:：]|通信作者\s*[:：]|Corresponding author\b|\*\s*通讯作者|\*\s*通信作者",
        re.IGNORECASE,
    ),
    "clc_doc_code": re.compile(
        r"中图分类号|中图法分类号|文献标志码|文献标识码|文章编号|分类号\s*[:：]|标识码\s*[:：]"
    ),
    "doi_line": re.compile(
        r"(?m)^\s*(?:DOI|doi)\s*[:：]?\s*10\.\d+.*$|https?://doi\.org/\S+|10\.\d{4,9}/[-._;()/:A-Za-z0-9]+"
    ),
    "url_line": re.compile(r"https?://\S+|www\.\S+\.\S+"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "copyright": re.compile(
        r"©|\bCopyright\b|版权所有|All rights reserved|未经许可|转载必究|本文刊登于|"
        r"引用格式\s*[:：]|本刊网址|电子邮箱|投稿邮箱|编辑部|责任编辑",
        re.IGNORECASE,
    ),
    "vol_issue": re.compile(
        r"(?:第\s*\d+\s*卷|Vol\.\s*\d+|No\.\s*\d+|\d{4}\s*年\s*第\s*\d+\s*期|\(\d{4}\)\s*\d+[-–]\d+[-–]\d+)",
        re.IGNORECASE,
    ),
    "standalone_page_num": re.compile(
        r"(?m)^\s*(?:[-—–·•]\s*)?\d{1,4}(?:\s*[-—–·•])?\s*$|^\s*第\s*\d+\s*页.*$|^\s*Page\s+\d+(?:\s+of\s+\d+)?\s*$",
        re.IGNORECASE,
    ),
}

NON_BODY_PATTERNS: dict[str, re.Pattern[str]] = {
    "references_heading": re.compile(
        r"(?m)^\s*(?:[\[(【（［〔]?(?:\d+(?:\.\d+)*|[一二三四五六七八九十]+)[\])】）］〕.、.\s]*)?"
        r"[\[(【（［〔]?\s*(?:参[\s\u2002\u2003\u3000]*考[\s\u2002\u2003\u3000]*文[\s\u2002\u2003\u3000]*献|References?|Ｒｅｆｅｒｅｎｃｅｓ?|BIBLIOGRAPHY)\s*[\])】）］〕]?\s*[:：]?\s*$",
        re.IGNORECASE,
    ),
    "references_inline": re.compile(
        r"参[\s\u2002\u2003\u3000]*考[\s\u2002\u2003\u3000]*文[\s\u2002\u2003\u3000]*献"
    ),
    "en_abstract_block": re.compile(
        r"(?m)(?:^|[\s。；）)])(?:Abstract|ABSTRACT|Ａｂｓｔｒａｃｔ|Key\s*words?|KEY\s*WORDS?|Ｋｅｙ\s*ｗｏｒｄｓ?)\s*[:：]"
    ),
    "zh_abstract_keywords": re.compile(r"(?m)^\s*(?:摘\s*要|关\s*键\s*词|关键词)\s*[:：]"),
    "appendix_heading": re.compile(
        r"(?m)^\s*(?:附录|附\s*录|Appendix)\s*(?:[A-Z0-9一二三四五六七八九十]+)?\s*[:：]?\s*.*$",
        re.IGNORECASE,
    ),
    "acknowledgements": re.compile(
        r"(?m)^\s*(?:[\[(【（]?(?:\d+(?:\.\d+)*|[一二三四五六七八九十]+)[\])】）.、.\s]*)?"
        r"(?:致\s*谢|鸣\s*谢|Acknowledgements?|Acknowledgments?)\s*[:：]?\s*$",
        re.IGNORECASE,
    ),
    "author_contrib_competing": re.compile(
        r"Author\s+Contributions?|Competing\s+Interests?|Conflict\s+of\s+Interest|"
        r"利益冲突声明|作者贡献|伦理声明|数据可用性|Data\s+Availability",
        re.IGNORECASE,
    ),
    "editorial_toc": re.compile(
        r"(?m)^\s*(?:目\s*录|目\s*次|编者按|本刊声明|征稿启事|来稿须知|投稿须知)\s*[:：]?\s*$"
    ),
}


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def cjk_ratio(text: str) -> float:
    """Fraction of non-whitespace characters that are CJK unified ideographs."""
    non_ws = sum(1 for ch in text if not ch.isspace())
    return len(RE_CJK.findall(text)) / max(1, non_ws)


def is_math_or_table_line(line: str) -> bool:
    """Heuristic check for lines dominated by table borders, digits, or math symbols."""
    stripped = line.strip()
    if len(stripped) < 6:
        return False
    if RE_TABLE_PIPE.search(stripped):
        return True
    non_ws = re.sub(r"\s+", "", stripped)
    if not non_ws:
        return False
    cjk = len(RE_CJK.findall(non_ws))
    digits = len(RE_DIGIT.findall(non_ws))
    math_sym = len(RE_MATH_SYMBOLS.findall(non_ws))
    if cjk == 0 and (digits + math_sym) / len(non_ws) >= 0.45:
        return True
    if cjk / len(non_ws) < 0.15 and (digits + math_sym) / len(non_ws) >= 0.55 and len(non_ws) >= 12:
        return True
    return False


def find_repeated_lines(
    lines: list[str],
    min_len: int = 8,
    min_count: int = 3,
) -> list[tuple[str, int]]:
    """Return up to 10 normalized lines appearing at least ``min_count`` times."""
    counts: Counter[str] = Counter()
    for ln in lines:
        norm = re.sub(r"\s+", " ", ln.strip())
        if len(norm) >= min_len:
            counts[norm] += 1
    return [(s, c) for s, c in counts.most_common(10) if c >= min_count]


def find_repeated_paragraphs(text: str, min_len: int = 50) -> list[tuple[str, int]]:
    """Return up to 5 duplicate paragraphs with normalized length >= ``min_len``."""
    paras = [re.sub(r"\s+", " ", p.strip()) for p in re.split(r"\n\s*\n", text)]
    counts: Counter[str] = Counter(p for p in paras if len(p) >= min_len)
    return [(p[:120], c) for p, c in counts.most_common(5) if c >= 2]


def find_cross_doc_duplicates(
    texts: Mapping[str, str],
    *,
    shingle_len: int = 80,
    step: int = 200,
    min_hits: int = 3,
    min_ratio: float = 0.05,
) -> list[dict[str, Any]]:
    """Detect near-duplicate document pairs using whitespace-stripped char shingles."""
    if shingle_len <= 0 or step <= 0:
        raise ValueError("shingle_len and step must be positive integers")

    doc_shingles: dict[str, set[str]] = {}
    shingle_to_docs: dict[str, list[str]] = defaultdict(list)

    for doc_id, txt in texts.items():
        norm = re.sub(r"\s+", "", txt)
        if len(norm) < shingle_len:
            continue
        shingles: set[str] = set()
        for i in range(0, len(norm) - shingle_len + 1, step):
            digest = hashlib.md5(norm[i : i + shingle_len].encode("utf-8")).hexdigest()[:12]
            shingles.add(digest)
        doc_shingles[doc_id] = shingles
        for digest in shingles:
            shingle_to_docs[digest].append(doc_id)

    pair_hits: Counter[tuple[str, str]] = Counter()
    for docs in shingle_to_docs.values():
        if 1 < len(docs) <= 10:
            ordered = sorted(docs)
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    pair_hits[(ordered[i], ordered[j])] += 1

    duplicates: list[dict[str, Any]] = []
    for (d1, d2), hits in pair_hits.most_common(50):
        denom = max(1, min(len(doc_shingles[d1]), len(doc_shingles[d2])))
        ratio = hits / denom
        if hits >= min_hits or ratio >= min_ratio:
            duplicates.append(
                {
                    "doc1": d1,
                    "doc2": d2,
                    "shared_chunks": int(hits),
                    "overlap_ratio": round(ratio, 4),
                }
            )
    return duplicates


def audit_document(
    doc_id: str,
    text: str,
    metadata: Optional[dict[str, Any]] = None,
    thresholds: Optional[AuditThresholds] = None,
) -> dict[str, Any]:
    """Audit a single document for encoding anomalies, boilerplate, and structural stats."""
    th = thresholds if thresholds is not None else AuditThresholds()
    meta = dict(metadata) if metadata is not None else {}

    lines = text.split("\n")
    ne_lines = [ln for ln in lines if ln.strip()]
    non_ws = sum(1 for ch in text if not ch.isspace())
    cr = cjk_ratio(text)
    latin_r = len(RE_LATIN.findall(text)) / max(1, non_ws)

    encoding: dict[str, int] = {
        "cid": len(RE_CID.findall(text)),
        "pua_bmp": len(RE_PUA.findall(text)),
        "pua_supp": len(RE_SUPP_PUA.findall(text)),
        "founder_pua": len(RE_FOUNDER_PUA.findall(text)),
        "fullwidth_alnum": len(RE_FULLWIDTH_ALNUM.findall(text)),
        "replacement": len(RE_REPLACEMENT.findall(text)),
        "control": len(RE_CONTROL.findall(text)),
        "cjk_compat": len(RE_CJK_COMPAT_IDEO.findall(text)),
        "kangxi_radical": len(RE_KANGXI_RADICAL.findall(text)),
        "broken_glyph_run": len(RE_BROKEN_GLYPH_RUN.findall(text)),
        "repeat_char_run_ge10": len(RE_REPEAT_CHAR_RUN.findall(text)),
        "invisible": len(RE_INVISIBLE.findall(text)),
    }
    boilerplate = {k: len(p.findall(text)) for k, p in BOILERPLATE_PATTERNS.items() if p.search(text)}
    non_body = {k: len(p.findall(text)) for k, p in NON_BODY_PATTERNS.items() if p.search(text)}

    mt_lines = [ln for ln in ne_lines if is_math_or_table_line(ln)]
    sc_lines = [ln for ln in ne_lines if len(ln.strip()) == 1]
    rep_lines = find_repeated_lines(ne_lines)
    rep_paras = find_repeated_paragraphs(text)

    flags: list[str] = []
    if len(text) < th.min_chars:
        flags.append("too_short")
    if len(text) > th.max_chars:
        flags.append("too_long")
    if cr < th.min_cjk_ratio:
        flags.append("low_cjk_ratio")
    if encoding["pua_bmp"] + encoding["pua_supp"] > th.max_pua:
        flags.append("high_pua")
    if encoding["control"] > th.max_control:
        flags.append("high_control")
    if encoding["replacement"] > th.max_replacement:
        flags.append("high_replacement")
    if encoding["repeat_char_run_ge10"] > th.max_repeat_runs:
        flags.append("high_repeat_runs")
    if encoding["cid"] > 0:
        flags.append("has_cid")
    if encoding["broken_glyph_run"] > 0:
        flags.append("has_broken_glyph_run")
    if non_body.get("references_heading", 0) > 0:
        flags.append("has_references_heading")
    if non_body.get("en_abstract_block", 0) > 0:
        flags.append("has_en_abstract")
    if rep_paras:
        flags.append("has_repeated_paragraphs")

    return {
        "id": doc_id,
        "metadata": meta,
        "char_len": len(text),
        "cjk_ratio": round(cr, 4),
        "latin_ratio": round(latin_r, 4),
        "n_lines": len(ne_lines),
        "avg_line_len": round(sum(len(ln.strip()) for ln in ne_lines) / max(1, len(ne_lines)), 1),
        "math_table_line_frac": round(len(mt_lines) / max(1, len(ne_lines)), 4),
        "single_char_line_frac": round(len(sc_lines) / max(1, len(ne_lines)), 4),
        "repeated_lines_count": len(rep_lines),
        "repeated_paras_count": len(rep_paras),
        "repeated_lines": rep_lines,
        "repeated_paras": rep_paras,
        "encoding": encoding,
        "boilerplate": boilerplate,
        "non_body": non_body,
        "flags": flags,
    }


def _summarize_group(group_docs: list[dict[str, Any]], thresholds: AuditThresholds) -> dict[str, Any]:
    n = len(group_docs)
    if n == 0:
        return {"count": 0}
    enc_c: Counter[str] = Counter()
    boil_c: Counter[str] = Counter()
    nb_c: Counter[str] = Counter()
    flag_c: Counter[str] = Counter()
    for d in group_docs:
        for k, v in d["encoding"].items():
            if v > 0:
                enc_c[k] += 1
        for k, v in d["boilerplate"].items():
            if v > 0:
                boil_c[k] += 1
        for k, v in d["non_body"].items():
            if v > 0:
                nb_c[k] += 1
        for fl in d["flags"]:
            flag_c[fl] += 1
    return {
        "count": n,
        "flagged_count": sum(1 for d in group_docs if d["flags"]),
        "flag_doc_counts": dict(flag_c.most_common()),
        "encoding_doc_counts": dict(enc_c.most_common()),
        "boilerplate_doc_counts": dict(boil_c.most_common()),
        "non_body_doc_counts": dict(nb_c.most_common()),
        "min_char_len": min(d["char_len"] for d in group_docs),
        "avg_char_len": round(sum(d["char_len"] for d in group_docs) / n, 1),
        "max_char_len": max(d["char_len"] for d in group_docs),
        "min_cjk_ratio": min(d["cjk_ratio"] for d in group_docs),
        "avg_cjk_ratio": round(sum(d["cjk_ratio"] for d in group_docs) / n, 4),
        "below_min_cjk_count": sum(1 for d in group_docs if d["cjk_ratio"] < thresholds.min_cjk_ratio),
        "below_min_chars_count": sum(1 for d in group_docs if d["char_len"] < thresholds.min_chars),
        "above_max_chars_count": sum(1 for d in group_docs if d["char_len"] > thresholds.max_chars),
    }


def audit_manifest(
    manifest_path: str | Path,
    *,
    group_by: str = "genre",
    base_dir: Optional[str | Path] = None,
    thresholds: Optional[AuditThresholds] = None,
) -> dict[str, Any]:
    """Audit every document listed in a JSONL manifest with dynamic grouping."""
    mpath = Path(manifest_path)
    root = Path(base_dir) if base_dir is not None else mpath.parent
    th = thresholds if thresholds is not None else AuditThresholds()
    rows = load_jsonl(mpath)

    docs: list[dict[str, Any]] = []
    texts: dict[str, str] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        doc_id = str(row.get("id") or row.get("doc_id") or "")
        grp = str(row.get(group_by, "unknown"))
        rel_or_abs = row.get("path") or row.get("text_path")
        if not rel_or_abs:
            doc_rep = audit_document(doc_id, "", metadata=row, thresholds=th)
            doc_rep["group"] = grp
            doc_rep["flags"].append("missing_path")
        else:
            fpath = Path(str(rel_or_abs))
            resolved = fpath if fpath.is_absolute() else root / fpath
            if not resolved.is_file():
                doc_rep = audit_document(doc_id, "", metadata=row, thresholds=th)
                doc_rep["group"] = grp
                doc_rep["flags"].append("missing_file")
            else:
                text = resolved.read_text(encoding="utf-8")
                texts[doc_id] = text
                doc_rep = audit_document(doc_id, text, metadata=row, thresholds=th)
                doc_rep["group"] = grp
        docs.append(doc_rep)
        grouped[grp].append(doc_rep)

    cross_dups = find_cross_doc_duplicates(texts)
    summary_by_group = {
        grp: _summarize_group(grouped[grp], th) for grp in sorted(grouped)
    }
    flagged_ids = [d["id"] for d in docs if d["flags"]]

    return {
        "manifest": str(mpath.name),
        "group_by": group_by,
        "total_docs": len(docs),
        "flagged_count": len(flagged_ids),
        "flagged_ids": flagged_ids,
        "thresholds": {
            "min_chars": th.min_chars,
            "max_chars": th.max_chars,
            "min_cjk_ratio": th.min_cjk_ratio,
            "max_pua": th.max_pua,
            "max_control": th.max_control,
            "max_replacement": th.max_replacement,
            "max_repeat_runs": th.max_repeat_runs,
        },
        "overall": _summarize_group(docs, th),
        "summary_by_group": summary_by_group,
        "cross_doc_duplicates": cross_dups,
        "docs": docs,
    }


def format_audit_markdown(report: dict[str, Any]) -> str:
    """Format an ``audit_manifest`` report dict as a clean Markdown summary."""
    lines: list[str] = [
        "# Corpus Quality Audit Report",
        "",
        f"- **Manifest**: `{report.get('manifest', 'unknown')}`",
        f"- **Group by**: `{report.get('group_by', 'genre')}`",
        f"- **Total documents**: {report.get('total_docs', 0)}",
        f"- **Flagged documents**: {report.get('flagged_count', 0)}",
        f"- **Cross-doc near-duplicate pairs**: {len(report.get('cross_doc_duplicates', []))}",
        "",
        "## Summary by Group",
        "",
    ]

    groups = report.get("summary_by_group", {})
    if groups:
        lines.append("| Group | Docs | Flagged | Avg Chars | Min Chars | Avg CJK | Min CJK |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for grp, st in groups.items():
            lines.append(
                f"| `{grp}` | {st.get('count', 0)} | {st.get('flagged_count', 0)} | "
                f"{st.get('avg_char_len', 0.0)} | {st.get('min_char_len', 0)} | "
                f"{st.get('avg_cjk_ratio', 0.0):.4f} | {st.get('min_cjk_ratio', 0.0):.4f} |"
            )
    else:
        lines.append("_No documents audited._")

    flagged_docs = [d for d in report.get("docs", []) if d.get("flags")]
    lines.extend(["", "## Flagged Documents", ""])
    if flagged_docs:
        lines.append("| ID | Group | Chars | CJK Ratio | Flags |")
        lines.append("| --- | --- | ---: | ---: | --- |")
        for d in flagged_docs:
            flag_str = ", ".join(f"`{f}`" for f in d["flags"])
            lines.append(
                f"| `{d['id']}` | `{d.get('group', 'unknown')}` | {d['char_len']} | "
                f"{d['cjk_ratio']:.4f} | {flag_str} |"
            )
    else:
        lines.append("_No flagged documents._")

    dups = report.get("cross_doc_duplicates", [])
    lines.extend(["", "## Cross-Document Near-Duplicates", ""])
    if dups:
        lines.append("| Doc 1 | Doc 2 | Shared Chunks | Overlap Ratio |")
        lines.append("| --- | --- | ---: | ---: |")
        for pair in dups:
            lines.append(
                f"| `{pair['doc1']}` | `{pair['doc2']}` | {pair['shared_chunks']} | "
                f"{pair['overlap_ratio']:.4f} |"
            )
    else:
        lines.append("_No near-duplicate pairs detected._")

    return "\n".join(lines) + "\n"
