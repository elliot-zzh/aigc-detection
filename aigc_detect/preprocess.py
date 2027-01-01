"""Domain-aware preprocessing for Chinese academic paper and essay inputs.

Pure Python stdlib implementation (no external dependencies). Preserves natural
Chinese prose punctuation (``——``, ``“”``, ``（）``, CJK-ASCII spaces) and uses
Unicode NFC normalization (never NFKC).
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal, Optional

PreprocessMode = Literal["auto", "paper", "essay", "off"]
VALID_MODES: tuple[str, ...] = ("auto", "paper", "essay", "off")


@dataclass
class PreprocessConfig:
    mode: PreprocessMode = "auto"
    strip_latex: bool = True
    strip_typst: bool = True
    strip_markdown: bool = True
    strip_html: bool = True
    strip_citations: bool = True
    strip_paper_boilerplate: bool = True  # active in auto/paper; disabled in essay
    unwrap_lines: bool = True


@dataclass
class PreprocessReport:
    text: str
    mode: str
    orig_chars: int
    clean_chars: int
    applied: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Compiled patterns
# ---------------------------------------------------------------------------

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_INVISIBLE_RE = re.compile(r"[\ufeff\u200b-\u200d\u2060\u00ad]")
_FOUNDER_PUA_RUN_RE = re.compile(r"[\ue5cc-\ue5e5]{3,}")
_FOUNDER_PUA_RE = re.compile(r"[\ue5cc-\ue5e5]")
_SUPP_PUA_RE = re.compile(r"[\U000F0000-\U0010FFFF]")
_DECORATIVE_RULE_RE = re.compile(
    r"櫒{5,}毃*|[檺檿欟]{10,}|■{10,}|(?:!{10,}\"\s*!{3,}\"\s*)+"
)
_FULLWIDTH_SPACE_RUN_RE = re.compile(r"\u3000{2,}")
_FULLWIDTH_ASCII_TRANS = str.maketrans(
    {cp: cp - 0xFEE0 for cp in range(0xFF01, 0xFF5F)} | {0x3000: ord(" ")}
)

# HTML
_HTML_TAG_HINT_RE = re.compile(r"<!--[\s\S]*?-->|</?[a-zA-Z][a-zA-Z0-9-]*(?:\s+[^<>]*)?\s*/?>")
_HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);")
_HTML_BLOCK_DROP_RE = re.compile(
    r"<(script|style|table|sup)\b[^>]*>[\s\S]*?</\1\s*>", re.IGNORECASE
)
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_HTML_BREAK_RE = re.compile(r"<br\s*/?>|</(?:p|div|li|h[1-6])\s*>", re.IGNORECASE)
_HTML_ANY_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9-]*(?:\s+[^<>]*)?\s*/?>")

# LaTeX
_LATEX_HINT_RE = re.compile(r"\\[a-zA-Z]+|\$\$|\\\[|\\\]|(?<!\\)\$(?!\s)[^$\n]{1,120}(?<!\s)\$")
_LATEX_DOC_BODY_RE = re.compile(r"\\begin\{document\}([\s\S]*?)\\end\{document\}")
_LATEX_DROP_ENVS = (
    "table",
    "table\\*",
    "tabular",
    "tabular\\*",
    "figure",
    "figure\\*",
    "algorithm",
    "algorithmic",
    "lstlisting",
    "minted",
    "thebibliography",
    "equation",
    "equation\\*",
    "align",
    "align\\*",
    "gather",
    "gather\\*",
    "multline",
    "multline\\*",
    "eqnarray",
    "eqnarray\\*",
    "tikzpicture",
    "verbatim",
)
_LATEX_DROP_ENV_RE = re.compile(
    r"\\begin\{(" + "|".join(_LATEX_DROP_ENVS) + r")\}(?:\[[^\]]*\])?[\s\S]*?\\end\{\1\}"
)
_LATEX_DISPLAY_MATH_DOLLAR_RE = re.compile(r"\$\$[\s\S]*?\$\$")
_LATEX_DISPLAY_MATH_BRACKET_RE = re.compile(r"\\\[[\s\S]*?\\\]")
_LATEX_INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]{1,120})(?<!\\)\$")
_LATEX_MATH_OP_RE = re.compile(r"[\\\^_=+*/<>(){}]")
_LATEX_ALGEBRAIC_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,3}$")
_LATEX_PURE_NUM_RE = re.compile(r"^\s*\d+(?:[.,]\d+)?\s*$")
_LATEX_STRUCTURAL_CMDS_RE = re.compile(
    r"\\(?:maketitle|tableofcontents|centering|noindent|hline|newpage|clearpage|pagebreak|quad|qquad)\b"
)
_LATEX_LINEBREAK_RE = re.compile(r"\\\\(?:\s*\[[^\]]*\])?")
_LATEX_UNESCAPE_RE = re.compile(r"\\([%&_#])")

_LATEX_DROP_CMDS = ("cite", "citep", "citet", "ref", "eqref", "label", "caption", "url")
_LATEX_UNWRAP_CMDS = (
    "textbf",
    "textit",
    "emph",
    "underline",
    "text",
    "textrm",
    "mathrm",
    "section",
    "subsection",
    "subsubsection",
    "paragraph",
    "title",
)

# Markdown
_MD_FENCE_BACKTICK_RE = re.compile(r"(?m)^[ \t]*`{3,}[^\n]*\n[\s\S]*?^[ \t]*`{3,}[ \t]*\n?")
_MD_FENCE_TILDE_RE = re.compile(r"(?m)^[ \t]*~{3,}[^\n]*\n[\s\S]*?^[ \t]*~{3,}[ \t]*\n?")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)\n]+\)")
_MD_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\([^)\n]+\)")
_BARE_URL_RE = re.compile(r"https?://[^\s<>\]\[(){}\"'，。；：！？、（）【】《》]+")
_MD_HR_RE = re.compile(r"(?m)^[ \t]*[-*_]{3,}[ \t]*\n?")
_MD_HEADING_RE = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]+([^\n]+)$")
_MD_BLOCKQUOTE_RE = re.compile(r"(?m)^[ \t]*>[ \t]*")
_MD_BULLET_RE = re.compile(r"(?m)^[ \t]*[-*•●▪▸][ \t]+")
_MD_CODE_INLINE_RE = re.compile(r"`([^`\n]+)`")
_MD_BOLD_STAR_RE = re.compile(r"\*\*([^\s*\n](?:[^*\n]*?[^\s*\n])?)\*\*")
_MD_BOLD_UNDER_RE = re.compile(
    r"(?<![A-Za-z0-9_])__(?!_)([^\s_\n](?:[^\n]*?[^\s_\n])?)(?<!_)__(?![A-Za-z0-9_])"
)
_MD_STRIKE_RE = re.compile(r"~~([^\s~\n](?:[^~\n]*?[^\s~\n])?)~~")
_MD_ITALIC_STAR_RE = re.compile(
    r"(?<![*\d])\*([^\s*\n](?:[^*\n]*?[^\s*\n])?)\*(?![*\d])"
)

# Paper boilerplate
_REF_CJK_PATTERN = r"参[\s\u2002\u2003\u3000]*考[\s\u2002\u2003\u3000]*文[\s\u2002\u2003\u3000]*献"
_TERMINAL_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"[\[(【（［]?\s*(?:[0-9]+(?:\.[0-9]+)*|[一二三四五六七八九十]+)\s*[\])】）］.、.\s]*"
    r")?"
    r"[\[(【［]?\s*(?:"
    + _REF_CJK_PATTERN
    + r"(?:\s*[(（/]\s*References?\s*[)）]?)?"
    r"|References?|Bibliography|致\s*谢|鸣\s*谢|Acknowledgements|Acknowledgments"
    r")\s*[\])】］]?\s*[:：]?\s*$",
    re.IGNORECASE,
)
_INLINE_TRAIL_BIB_BILINGUAL_RE = re.compile(
    _REF_CJK_PATTERN + r"\s*[(（/]\s*References?\s*[)）]?\s*[:：]?",
    re.IGNORECASE,
)
_INLINE_TRAIL_BIB_BRACKET_RE = re.compile(
    r"^\s*[\[［]\s*" + _REF_CJK_PATTERN + r"\s*[\]］]\s*[:：]?",
)
_INLINE_BODY_HEADING_RE = re.compile(
    r"(?:^|[\s。；;!！?？])"
    r"((?:(?:\d+(?:\.\d+)*|[一二三四五六七八九十]+)\s*[.、]?\s*)?"
    r"(?:引言|绪论|导言|前言|研究背景|问题提出|概述))"
    r"(?=[\s\u3000:：])"
)
_COVER_BANNER_COMPACT_RE = re.compile(
    r"^(?:本科生?|研究生|硕士|博士)?(?:课程|毕业|学年|期末|学位)(?:论文|报告)$"
)
_COVER_META_KEYS = (
    r"姓名与学号|年级与专业|上课班级|所在学院|所在班级|课程名称|论文题目|"
    r"指导教师|授课教师|任课教师|提交日期|完成日期|姓名|学号|专业|年级|学院|班级"
)
_COVER_META_COLON_RE = re.compile(
    r"^\s*(?:" + _COVER_META_KEYS + r")\s*[:：].*$"
)
_COVER_META_TABLE_RE = re.compile(
    r"^\s*(?:" + _COVER_META_KEYS + r")[\s\u3000]+\S.*$"
)
_SENTENCE_END_ZH_RE = re.compile(r"[。！？]")
_METADATA_LINE_RE = re.compile(
    r"^\s*(?:"
    r"DOI|中图分类号|文献标志码|文献标识码|文章编号|基金项目|作者简介|"
    r"收稿日期|修回日期|通讯作者|通信作者|引用格式|关\s*键\s*词|Keywords?"
    r")\s*[:：].*$",
    re.IGNORECASE,
)
_ABSTRACT_PREFIX_RE = re.compile(r"^\s*(?:摘\s*要|Abstract)\s*[:：]\s*", re.IGNORECASE)
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:[-—–]?\s*\d{1,4}\s*[-—–]?|第\s*\d+\s*页.*|Page\s+\d+(?:\s+of\s+\d+)?|·\s*·(?:\s*\d{1,4})?)\s*$",
    re.IGNORECASE,
)
_CAPTION_LINE_RE = re.compile(
    r"^\s*(?:图|表|Fig\.?|Figure|Table)\s*\d+(?:[.\-]\d+)?(?:\s*[:：.\s].*)?$",
    re.IGNORECASE,
)

# Citations
_CITATIONS_RE = re.compile(
    r"\[\s*\d+(?:\s*[,，\-–—]\s*\d+)*\s*\]"
    r"|［\s*\d+(?:\s*[,，\-–—]\s*\d+)*\s*］"
    r"|[¹²³⁴⁵⁶⁷⁸⁹⁰]+"
)

# Unwrap lines
_EN_HYPHEN_WRAP_RE = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
_TERMINAL_PUNCT = set("。！？.!?;；:：")
_LIST_ITEM_START_RE = re.compile(
    r"^(?:\d+[.、）)]|[一二三四五六七八九十]+[、.]|（[一二三四五六七八九十\d]+）)"
)
_CJK_OR_PUNCT_RE = re.compile(
    r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]"
)
_MULTI_ASCII_SPACE_RE = re.compile(r" {2,}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fold_fullwidth_ascii(text: str) -> str:
    """Fold fullwidth ASCII (U+FF01..U+FF5E) and U+3000 to ASCII for regex matching only."""
    return text.translate(_FULLWIDTH_ASCII_TRANS)


def _is_pure_metadata_line(stripped_folded: str) -> bool:
    """Return True if a folded line matching `_METADATA_LINE_RE` contains no body prose."""
    if len(stripped_folded) > 220:
        return False
    first_stop = stripped_folded.find("。")
    if first_stop != -1:
        tail = stripped_folded[first_stop + 1 :].strip()
        if len(tail) >= 30 and not _METADATA_LINE_RE.match(tail):
            return False
    return True


def _is_cjk_or_punct(ch: str) -> bool:
    return bool(_CJK_OR_PUNCT_RE.match(ch))


def _strip_latex_comments(text: str) -> str:
    """Strip unescaped `% ...` comments to end of line without eating percentages like `1%`."""
    is_full_latex = bool(
        re.search(r"\\(?:documentclass|begin\{document\}|section\*?\{|usepackage)", text)
    )
    out_lines: list[str] = []
    for line in text.split("\n"):
        idx = 0
        cut = None
        while idx < len(line):
            pos = line.find("%", idx)
            if pos == -1:
                break
            # Count preceding backslashes to distinguish \% from \\%
            bs = 0
            j = pos - 1
            while j >= 0 and line[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 0:
                prev_ch = line[pos - 1] if pos > 0 else ""
                # Never treat numeric percentages (e.g. `1%`, `95.5%`) as comments.
                if prev_ch.isdigit():
                    idx = pos + 1
                    continue
                # Outside full LaTeX documents, only treat line-start or whitespace-preceded `%` as comment.
                if not is_full_latex and pos > 0 and prev_ch not in (" ", "\t"):
                    idx = pos + 1
                    continue
                cut = pos
                break
            idx = pos + 1
        out_lines.append(line[:cut] if cut is not None else line)
    return "\n".join(out_lines)


def _read_balanced_group(text: str, pos: int, open_ch: str, close_ch: str) -> Optional[tuple[str, int]]:
    if pos >= len(text) or text[pos] != open_ch:
        return None
    depth = 0
    i = pos
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[pos + 1 : i], i + 1
        i += 1
    return None


def _skip_ws(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t":
        pos += 1
    return pos


def _process_latex_commands(text: str) -> str:
    """Drop non-prose LaTeX commands and unwrap prose-bearing commands with balanced braces."""
    drop_set = set(_LATEX_DROP_CMDS)
    unwrap_set = set(_LATEX_UNWRAP_CMDS)

    def _run_once(src: str) -> tuple[str, bool]:
        out: list[str] = []
        changed = False
        i = 0
        n = len(src)
        while i < n:
            if src[i] == "\\" and i + 1 < n and src[i + 1].isalpha():
                j = i + 1
                while j < n and src[j].isalpha():
                    j += 1
                cmd = src[i + 1 : j]
                k = j
                if k < n and src[k] == "*":
                    k += 1

                if cmd == "href":
                    p1 = _skip_ws(src, k)
                    g1 = _read_balanced_group(src, p1, "{", "}")
                    if g1 is not None:
                        p2 = _skip_ws(src, g1[1])
                        g2 = _read_balanced_group(src, p2, "{", "}")
                        if g2 is not None:
                            out.append(g2[0])
                            i = g2[1]
                            changed = True
                            continue

                if cmd in drop_set:
                    p = _skip_ws(src, k)
                    # Optional bracket args (e.g. \cite[p.~3]{key} or \caption[short]{long})
                    while p < n and src[p] == "[":
                        opt = _read_balanced_group(src, p, "[", "]")
                        if opt is None:
                            break
                        p = _skip_ws(src, opt[1])
                    grp = _read_balanced_group(src, p, "{", "}")
                    if grp is not None:
                        i = grp[1]
                        changed = True
                        continue

                if cmd in unwrap_set:
                    p = _skip_ws(src, k)
                    if p < n and src[p] == "[":
                        opt = _read_balanced_group(src, p, "[", "]")
                        if opt is not None:
                            p = _skip_ws(src, opt[1])
                    grp = _read_balanced_group(src, p, "{", "}")
                    if grp is not None:
                        out.append(grp[0])
                        i = grp[1]
                        changed = True
                        continue

                out.append(src[i:k])
                i = k
            else:
                out.append(src[i])
                i += 1
        return "".join(out), changed

    cur = text
    # Handle nested commands up to 4 levels deep
    for _ in range(4):
        nxt, did_change = _run_once(cur)
        cur = nxt
        if not did_change:
            break
    return cur


def _strip_inline_math(match: re.Match[str]) -> str:
    inner = match.group(1)
    if _LATEX_PURE_NUM_RE.match(inner):
        return match.group(0)
    if _LATEX_MATH_OP_RE.search(inner) or _LATEX_ALGEBRAIC_RE.match(inner.strip()):
        return ""
    return match.group(0)


def _strip_markdown_tables(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        if "|" in lines[i]:
            j = i
            while j < n and "|" in lines[j] and lines[j].strip():
                j += 1
            block = lines[i:j]
            if len(block) >= 2 and any(_MD_TABLE_SEP_RE.match(ln) for ln in block):
                i = j
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def _stage_unicode(text: str) -> str:
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = unicodedata.normalize("NFC", s)
    s = _CONTROL_CHARS_RE.sub("", s)
    s = _INVISIBLE_RE.sub("", s)
    s = _FOUNDER_PUA_RUN_RE.sub("", s)
    s = s.replace("\ue5e5", " ")
    s = _FOUNDER_PUA_RE.sub("", s)
    s = _SUPP_PUA_RE.sub("", s)
    s = _DECORATIVE_RULE_RE.sub("", s)
    s = s.replace("\u00a0", " ")
    lines = [ln.strip("\u3000") for ln in s.split("\n")]
    s = "\n".join(lines)
    s = _FULLWIDTH_SPACE_RUN_RE.sub("\u3000", s)
    return s


def _stage_html(text: str) -> str:
    if not (_HTML_TAG_HINT_RE.search(text) or _HTML_ENTITY_RE.search(text)):
        return text
    s = _HTML_COMMENT_RE.sub("", text)
    s = _HTML_BLOCK_DROP_RE.sub("", s)
    s = _HTML_BREAK_RE.sub("\n", s)
    s = _HTML_ANY_TAG_RE.sub("", s)
    s = html.unescape(s)
    return s


def _stage_latex(text: str) -> str:
    if not _LATEX_HINT_RE.search(text):
        return text
    s = text
    doc_m = _LATEX_DOC_BODY_RE.search(s)
    if doc_m:
        s = doc_m.group(1)
    s = _strip_latex_comments(s)
    s = _LATEX_DROP_ENV_RE.sub("", s)
    s = _LATEX_DISPLAY_MATH_DOLLAR_RE.sub("", s)
    s = _LATEX_DISPLAY_MATH_BRACKET_RE.sub("", s)
    s = _LATEX_INLINE_MATH_RE.sub(_strip_inline_math, s)
    s = _process_latex_commands(s)
    s = _LATEX_STRUCTURAL_CMDS_RE.sub("", s)
    s = _LATEX_LINEBREAK_RE.sub("\n", s)
    s = _LATEX_UNESCAPE_RE.sub(r"\1", s)
    return s


def _stage_markdown(text: str) -> str:
    s = _MD_FENCE_BACKTICK_RE.sub("", text)
    s = _MD_FENCE_TILDE_RE.sub("", s)
    s = _strip_markdown_tables(s)
    s = _MD_IMAGE_RE.sub("", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _BARE_URL_RE.sub("", s)
    s = _MD_HR_RE.sub("", s)
    s = _MD_HEADING_RE.sub(r"\1\n", s)
    s = _MD_BLOCKQUOTE_RE.sub("", s)
    s = _MD_BULLET_RE.sub("", s)
    s = _MD_CODE_INLINE_RE.sub(r"\1", s)
    s = _MD_BOLD_STAR_RE.sub(r"\1", s)
    s = _MD_BOLD_UNDER_RE.sub(r"\1", s)
    s = _MD_STRIKE_RE.sub(r"\1", s)
    s = _MD_ITALIC_STAR_RE.sub(r"\1", s)
    return s


def _stage_paper_boilerplate(text: str) -> str:
    lines = text.split("\n")
    kept: list[str] = []
    acc_chars = 0
    for line in lines:
        stripped = line.strip()
        folded = _fold_fullwidth_ascii(line)
        if _TERMINAL_HEADING_RE.match(folded) and acc_chars >= 100:
            break
        if _METADATA_LINE_RE.match(folded):
            hm = _INLINE_BODY_HEADING_RE.search(folded)
            if hm and hm.start(1) > 0 and len(line[hm.end(1) :].strip()) >= 25:
                line = line[hm.start(1) :]
                stripped = line.strip()
                folded = _fold_fullwidth_ascii(line)
            elif _is_pure_metadata_line(folded.strip()):
                continue
        if _PAGE_NUMBER_LINE_RE.match(folded):
            continue
        if acc_chars >= 500 and _INLINE_TRAIL_BIB_BRACKET_RE.match(folded):
            break
        bib_m = _INLINE_TRAIL_BIB_BILINGUAL_RE.search(folded)
        if bib_m and acc_chars + bib_m.start() >= 500:
            before = line[: bib_m.start()].rstrip()
            if before:
                cleaned_before = _ABSTRACT_PREFIX_RE.sub("", before)
                kept.append(cleaned_before)
            break
        if stripped and not _SENTENCE_END_ZH_RE.search(stripped):
            if acc_chars < 250 and len(stripped) <= 40:
                compact = re.sub(r"[\s\u3000]+", "", stripped)
                if _COVER_BANNER_COMPACT_RE.match(compact):
                    continue
            if acc_chars < 400 and len(stripped) <= 120 and _COVER_META_COLON_RE.match(stripped):
                continue
            if acc_chars < 300 and len(stripped) <= 80 and _COVER_META_TABLE_RE.match(stripped):
                continue
        if stripped and len(stripped) <= 100 and _CAPTION_LINE_RE.match(line):
            continue
        cleaned_line = _ABSTRACT_PREFIX_RE.sub("", line)
        kept.append(cleaned_line)
        acc_chars += len(cleaned_line.strip())
    return "\n".join(kept)


_UNIT_SUFFIX_RE = re.compile(r"(?:^|[/\s\d·•])(?:[kcmdnμµ]?m|ft|in)$", re.IGNORECASE)

# Typst
_TYPST_STRONG_DIRECTIVE_RE = re.compile(
    r"(?m)^\s*#(?:set|show|import|let|include|figure|table|bibliography)\b"
)
_TYPST_HEADING_HINT_RE = re.compile(r"(?m)^\s*={1,4}\s+\S")
_TYPST_INLINE_HINT_RE = re.compile(
    r"#(?:strong|emph|underline|text|cite|ref|footnote)\s*[\[(]"
    r"|(?<![A-Za-z0-9._%+-])@[A-Za-z][A-Za-z0-9_:-]*(?![A-Za-z0-9.-]*\.[A-Za-z]{2,})"
    r"|\$\s+[^$\n]{1,120}\s+\$"
)
_TYPST_BLOCK_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
_TYPST_LINE_COMMENT_RE = re.compile(r"(?m)(^|[^:])//[^\n]*")
_TYPST_HEADING_RE = re.compile(r"(?m)^[ \t]*={1,6}[ \t]+([^\n]+)$")
_TYPST_LABEL_RE = re.compile(r"<[A-Za-z][A-Za-z0-9_.:-]*>")
_TYPST_CITE_REF_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])@[A-Za-z][A-Za-z0-9_:-]*(?![A-Za-z0-9.-]*\.[A-Za-z]{2,})"
)
_TYPST_BULLET_RE = re.compile(r"(?m)^[ \t]*[-+][ \t]+")
_TYPST_BOLD_RE = re.compile(r"(?<![*\d])\*([^\s*\n](?:[^*\n]*?[^\s*\n])?)\*(?![*\d])")
_TYPST_ITALIC_RE = re.compile(
    r"(?<![A-Za-z0-9_])_([^\s_\n](?:[^_\n]*?[^\s_\n])?)_(?![A-Za-z0-9_])"
)
_TYPST_CODE_RE = re.compile(r"`([^`\n]+)`")
_TYPST_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]{1,120})(?<!\\)\$")

_TYPST_DROP_BLOCK_CMDS = ("figure", "table", "bibliography", "pagebreak", "v", "h", "cite", "ref", "label")
_TYPST_LINE_DIRECTIVES = ("set", "show", "import", "include", "let")
_TYPST_UNWRAP_CMDS = ("strong", "emph", "underline", "text", "footnote")


def _read_typst_group(text: str, pos: int, open_ch: str, close_ch: str) -> Optional[tuple[str, int]]:
    """Read balanced `(...)`, `[...]`, or `{...}` ignoring strings and escaped chars."""
    if pos >= len(text) or text[pos] != open_ch:
        return None
    depth = 0
    i = pos
    n = len(text)
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[pos + 1 : i], i + 1
        i += 1
    return None


def _consume_typst_directive_line(text: str, start: int) -> int:
    """Consume a `#set`/`#show`/`#import`/`#include`/`#let` directive, spanning lines while delimiters are open."""
    i = start
    n = len(text)
    paren = bracket = brace = 0
    in_str = False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        elif ch == "{":
            brace += 1
        elif ch == "}" and brace > 0:
            brace -= 1
        elif ch == "\n" and paren == 0 and bracket == 0 and brace == 0:
            return i + 1
        i += 1
    return n


def _process_typst_calls(text: str) -> str:
    drop_cmds = set(_TYPST_DROP_BLOCK_CMDS)
    line_dirs = set(_TYPST_LINE_DIRECTIVES)
    unwrap_cmds = set(_TYPST_UNWRAP_CMDS)

    def _run_once(src: str) -> tuple[str, bool]:
        out: list[str] = []
        changed = False
        i = 0
        n = len(src)
        while i < n:
            if src[i] == "#" and i + 1 < n and src[i + 1].isalpha():
                j = i + 1
                while j < n and (src[j].isalnum() or src[j] in ("-", "_")):
                    j += 1
                cmd = src[i + 1 : j]
                # Check line directives when at line start (ignoring indentation)
                if cmd in line_dirs:
                    line_start = src.rfind("\n", 0, i) + 1
                    if src[line_start:i].strip() == "":
                        i = _consume_typst_directive_line(src, i)
                        changed = True
                        continue

                if cmd in drop_cmds:
                    p = _skip_ws(src, j)
                    consumed = False
                    if p < n and src[p] == "(":
                        grp = _read_typst_group(src, p, "(", ")")
                        if grp is not None:
                            p = grp[1]
                            consumed = True
                    # Optional trailing content block e.g. `#figure(...)[...]`
                    p_ws = _skip_ws(src, p)
                    if consumed and p_ws < n and src[p_ws] == "[":
                        bgrp = _read_typst_group(src, p_ws, "[", "]")
                        if bgrp is not None:
                            p = bgrp[1]
                    elif not consumed and p < n and src[p] == "[":
                        bgrp = _read_typst_group(src, p, "[", "]")
                        if bgrp is not None:
                            p = bgrp[1]
                            consumed = True
                    if consumed:
                        i = p
                        changed = True
                        continue

                if cmd in unwrap_cmds:
                    p = _skip_ws(src, j)
                    if cmd == "text" and p < n and src[p] == "(":
                        args = _read_typst_group(src, p, "(", ")")
                        if args is not None:
                            p = _skip_ws(src, args[1])
                    if p < n and src[p] == "[":
                        bgrp = _read_typst_group(src, p, "[", "]")
                        if bgrp is not None:
                            out.append(bgrp[0])
                            i = bgrp[1]
                            changed = True
                            continue

                out.append(src[i:j])
                i = j
            else:
                out.append(src[i])
                i += 1
        return "".join(out), changed

    cur = text
    for _ in range(4):
        nxt, did_change = _run_once(cur)
        cur = nxt
        if not did_change:
            break
    return cur


def _strip_typst_math(match: re.Match[str]) -> str:
    inner = match.group(1)
    if _LATEX_PURE_NUM_RE.match(inner):
        return match.group(0)
    # Typst display math uses padding spaces `$ ... $`
    if (
        (inner.startswith(" ") and inner.endswith(" ") and len(inner.strip()) > 0)
        or _LATEX_MATH_OP_RE.search(inner)
        or _LATEX_ALGEBRAIC_RE.match(inner.strip())
    ):
        return ""
    return match.group(0)


def _stage_typst(text: str, source_format: Optional[str] = None) -> str:
    is_typst = source_format == "typst" or bool(_TYPST_STRONG_DIRECTIVE_RE.search(text))
    if not is_typst:
        if not (_TYPST_HEADING_HINT_RE.search(text) and _TYPST_INLINE_HINT_RE.search(text)):
            return text
    s = _TYPST_BLOCK_COMMENT_RE.sub("", text)
    s = _TYPST_LINE_COMMENT_RE.sub(r"\1", s)
    s = _process_typst_calls(s)
    s = _TYPST_MATH_RE.sub(_strip_typst_math, s)
    s = _TYPST_LABEL_RE.sub("", s)
    s = _TYPST_CITE_REF_RE.sub("", s)
    s = _TYPST_HEADING_RE.sub(r"\1\n", s)
    s = _TYPST_BULLET_RE.sub("", s)
    s = _TYPST_CODE_RE.sub(r"\1", s)
    s = _TYPST_BOLD_RE.sub(r"\1", s)
    s = _TYPST_ITALIC_RE.sub(r"\1", s)
    return s


def _stage_citations(text: str) -> str:
    def _sub(match: re.Match[str]) -> str:
        tok = match.group(0)
        # Preserve area/volume superscript units such as `mg/m³`, `10 m²`, `3cm²`
        if tok in ("²", "³"):
            before = text[: match.start()]
            if _UNIT_SUFFIX_RE.search(before):
                return tok
        return ""

    return _CITATIONS_RE.sub(_sub, text)


def _stage_unwrap_lines(text: str) -> str:
    # Only touch trailing whitespace, blank runs, soft wraps, and repeated ASCII spaces
    s = _EN_HYPHEN_WRAP_RE.sub("", text)
    s = "\n".join(ln.rstrip(" \t") for ln in s.split("\n"))
    s = re.sub(r"\n{3,}", "\n\n", s)

    paragraphs = re.split(r"\n[ \t]*\n", s)
    joined_paragraphs: list[str] = []
    for para in paragraphs:
        raw_lines = [ln for ln in para.split("\n") if ln.strip() != ""]
        if not raw_lines:
            continue
        acc = raw_lines[0]
        for nxt in raw_lines[1:]:
            prev_r = acc.rstrip()
            nxt_l = nxt.lstrip()
            if (
                prev_r
                and prev_r[-1] not in _TERMINAL_PUNCT
                and not _LIST_ITEM_START_RE.match(nxt_l)
            ):
                sep = "" if (_is_cjk_or_punct(prev_r[-1]) or _is_cjk_or_punct(nxt_l[0])) else " "
                acc = prev_r + sep + nxt_l
            else:
                acc = prev_r + "\n" + nxt_l
        # Collapse multiple consecutive ASCII spaces within each resulting line
        acc = "\n".join(_MULTI_ASCII_SPACE_RE.sub(" ", ln) for ln in acc.split("\n"))
        joined_paragraphs.append(acc)

    return "\n\n".join(joined_paragraphs).strip()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess_with_report(
    text: str,
    mode: str = "auto",
    config: Optional[PreprocessConfig] = None,
    source_format: Optional[str] = None,
) -> PreprocessReport:
    """Clean input text according to mode/config and return a detailed report."""
    if config is not None:
        effective_mode = config.mode if mode == "auto" else mode
        cfg = config
    else:
        effective_mode = mode
        cfg = PreprocessConfig(mode=mode)  # type: ignore[arg-type]

    if effective_mode not in VALID_MODES:
        raise ValueError(f"Invalid preprocess mode {effective_mode!r}; expected one of {VALID_MODES}")

    orig_chars = len(text)
    if effective_mode == "off":
        return PreprocessReport(
            text=text,
            mode=effective_mode,
            orig_chars=orig_chars,
            clean_chars=orig_chars,
            applied=[],
        )

    applied: list[str] = []
    cur = text

    stages: list[tuple[str, bool, object]] = [
        ("unicode", True, _stage_unicode),
        ("html", cfg.strip_html, _stage_html),
        ("latex", cfg.strip_latex, _stage_latex),
        ("typst", cfg.strip_typst, lambda s: _stage_typst(s, source_format=source_format)),
        ("markdown", cfg.strip_markdown, _stage_markdown),
        (
            "paper_boilerplate",
            cfg.strip_paper_boilerplate and effective_mode in ("auto", "paper"),
            _stage_paper_boilerplate,
        ),
        ("citations", cfg.strip_citations, _stage_citations),
        ("unwrap_lines", cfg.unwrap_lines, _stage_unwrap_lines),
    ]

    for name, enabled, fn in stages:
        if not enabled:
            continue
        nxt = fn(cur)  # type: ignore[operator]
        if nxt != cur:
            applied.append(name)
            cur = nxt

    if text.strip() and not cur.strip():
        cur = unicodedata.normalize("NFC", text).strip()
        applied.append("fallback_empty")

    return PreprocessReport(
        text=cur,
        mode=effective_mode,
        orig_chars=orig_chars,
        clean_chars=len(cur),
        applied=applied,
    )


def preprocess_text(
    text: str,
    mode: str = "auto",
    config: Optional[PreprocessConfig] = None,
    source_format: Optional[str] = None,
) -> str:
    """Clean input text according to mode/config and return the cleaned string."""
    return preprocess_with_report(
        text, mode=mode, config=config, source_format=source_format
    ).text
