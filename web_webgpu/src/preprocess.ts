import type {
  DocumentMeta,
  HeatmapSpan,
  PreprocessMeta,
  PreprocessMode,
} from "@shared/types";

export interface ClientPreprocessResult {
  processedText: string;
  preprocess: PreprocessMeta;
  format: DocumentMeta["format"];
}

export interface SegmentedSpan {
  index: number;
  start: number;
  end: number;
  text: string;
  isBreak: boolean;
}

const REFERENCE_HEADING_RE =
  /^\s*(?:#{1,6}\s*)?(?:\d+(?:\.\d+)*\.?\s*)?(?:参考文献|致谢|附录|references|bibliography|acknowledg(?:e)?ments?|appendix)\s*$/i;

const LATEX_CMD_UNWRAP_RE =
  /\\(?:textbf|textit|emph|underline|textrm|textsf|texttt|text|section\*?|subsection\*?|subsubsection\*?|title|caption)\{([^{}]*)\}/g;

const LATEX_DROP_CMD_RE =
  /\\(?:cite[a-z]*|ref|eqref|label|autoref|footnote|pageref|bibliographystyle|bibliography|usepackage|documentclass|maketitle|tableofcontents|centering|noindent)\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?/g;

const LATEX_ENV_DROP_RE =
  /\\begin\{(?:equation\*?|align\*?|gather\*?|figure\*?|table\*?|tabular|thebibliography|verbatim|lstlisting)\}[\s\S]*?\\end\{(?:equation\*?|align\*?|gather\*?|figure\*?|table\*?|tabular|thebibliography|verbatim|lstlisting)\}/g;

const TYPST_BLOCK_RE = /^#(?:set|show|import|include|let)\b.*$/gm;
const TYPST_MATH_RE = /\$\$?[\s\S]*?\$\$?/g;
const HTML_TAG_RE = /<\/?[a-zA-Z][^>]*>/g;
const HTML_COMMENT_RE = /<!--[\s\S]*?-->/g;
const MD_CODE_FENCE_RE = /```[\s\S]*?```/g;
const MD_IMAGE_RE = /!\[[^\]]*\]\([^)]+\)/g;
const MD_LINK_RE = /\[([^\]]+)\]\([^)]+\)/g;
const MD_HEADING_RE = /^\s{0,3}#{1,6}\s+/gm;
const MD_QUOTE_RE = /^\s{0,3}>\s?/gm;
const MD_EMPH_RE = /(\*\*|__|\*|_)(?=\S)(.*?)(?<=\S)\1/g;
const NUMERIC_CITE_RE = /\[\s*\d+(?:\s*[-–,，]\s*\d+)*\s*\]/g;
const ZERO_WIDTH_RE = /[\u200b\u200c\u200d\ufeff]/g;
const CJK_CHAR_RE = /[\u3400-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]/;

function joinWrappedLines(lines: string[]): string {
  let out = "";
  for (const line of lines) {
    if (!out) {
      out = line;
    } else if (CJK_CHAR_RE.test(out[out.length - 1]) && CJK_CHAR_RE.test(line[0])) {
      out += line;
    } else {
      out += ` ${line}`;
    }
  }
  return out;
}

export function inferFormatFromFilename(filename: string): DocumentMeta["format"] {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".md") || lower.endsWith(".markdown")) return "markdown";
  if (lower.endsWith(".tex") || lower.endsWith(".latex")) return "latex";
  if (lower.endsWith(".typ")) return "typst";
  if (lower.endsWith(".pdf")) return "pdf";
  if (lower.endsWith(".docx")) return "docx";
  if (lower.endsWith(".doc")) return "doc";
  return "text";
}

function detectEffectiveMode(
  text: string,
  mode: PreprocessMode,
  format: DocumentMeta["format"],
): "paper" | "essay" | "off" {
  if (mode !== "auto") return mode;
  if (format === "pdf" || format === "latex" || format === "typst") return "paper";
  const paperSignals =
    (text.match(/摘要|关键词|参考文献|引言|abstract|keywords|references|et al\./gi) ?? [])
      .length;
  return paperSignals >= 2 ? "paper" : "essay";
}

/**
 * Lightweight client-side mirror of `aigc_detect/preprocess.py`.
 * Normalizes Unicode, strips markup/boilerplate/references, and unwraps soft line breaks.
 */
export function preprocessText(
  rawText: string,
  mode: PreprocessMode = "auto",
  filename = "pasted.txt",
): ClientPreprocessResult {
  const origChars = rawText.length;
  const format = inferFormatFromFilename(filename);
  const effectiveMode = detectEffectiveMode(rawText, mode, format);
  const applied: string[] = [];

  if (effectiveMode === "off") {
    return {
      processedText: rawText,
      preprocess: {
        mode,
        effective_mode: "off",
        orig_chars: origChars,
        clean_chars: rawText.length,
        applied,
      },
      format,
    };
  }

  let text = rawText.replace(/\r\n?/g, "\n");
  const normalized = text.normalize("NFC").replace(ZERO_WIDTH_RE, "");
  if (normalized !== text) {
    text = normalized;
    applied.push("unicode");
  }

  if (HTML_COMMENT_RE.test(text) || HTML_TAG_RE.test(text)) {
    text = text.replace(HTML_COMMENT_RE, "").replace(HTML_TAG_RE, " ");
    applied.push("html");
  }

  if (format === "latex" || /\\(?:begin|section|cite|textbf)\b/.test(text)) {
    let next = text.replace(LATEX_ENV_DROP_RE, "\n");
    next = next.replace(/(^|[^\\])%.*$/gm, "$1");
    for (let i = 0; i < 3; i += 1) {
      next = next.replace(LATEX_CMD_UNWRAP_RE, "$1");
    }
    next = next.replace(LATEX_DROP_CMD_RE, "");
    next = next.replace(/\\(?:begin|end)\{[^{}]*\}/g, "");
    next = next.replace(/\$\$[\s\S]*?\$\$/g, " ");
    if (next !== text) {
      text = next;
      applied.push("latex");
    }
  }

  if (format === "typst" || /^#(?:set|show|import|let)\b/m.test(text)) {
    let next = text.replace(TYPST_BLOCK_RE, "");
    next = next.replace(TYPST_MATH_RE, " ");
    if (next !== text) {
      text = next;
      applied.push("typst");
    }
  }

  if (
    format === "markdown" ||
    MD_CODE_FENCE_RE.test(text) ||
    MD_HEADING_RE.test(text) ||
    MD_LINK_RE.test(text)
  ) {
    let next = text
      .replace(MD_CODE_FENCE_RE, "\n")
      .replace(MD_IMAGE_RE, "")
      .replace(MD_LINK_RE, "$1")
      .replace(MD_HEADING_RE, "")
      .replace(MD_QUOTE_RE, "");
    for (let i = 0; i < 2; i += 1) {
      next = next.replace(MD_EMPH_RE, "$2");
    }
    if (next !== text) {
      text = next;
      applied.push("markdown");
    }
  }

  if (effectiveMode === "paper") {
    const lines = text.split("\n");
    const kept: string[] = [];
    let truncated = false;
    for (const line of lines) {
      if (kept.length >= 4 && REFERENCE_HEADING_RE.test(line)) {
        truncated = true;
        break;
      }
      kept.push(line);
    }
    if (truncated) {
      text = kept.join("\n");
      applied.push("boilerplate");
    }

    const withoutCites = text.replace(NUMERIC_CITE_RE, "");
    if (withoutCites !== text) {
      text = withoutCites;
      applied.push("citations");
    }
  }

  // Unwrap single hard line breaks within paragraphs while keeping blank-line paragraph splits.
  const paragraphs = text
    .split(/\n{2,}/)
    .map((para) =>
      joinWrappedLines(
        para
          .split("\n")
          .map((line) => line.trim())
          .filter(Boolean),
      )
        .replace(/[ \t]{2,}/g, " ")
        .trim(),
    )
    .filter(Boolean);

  const unwrapped = paragraphs.join("\n\n");
  if (unwrapped !== text) {
    text = unwrapped;
    applied.push("unwrap");
  }

  return {
    processedText: text,
    preprocess: {
      mode,
      effective_mode: effectiveMode,
      orig_chars: origChars,
      clean_chars: text.length,
      applied,
    },
    format,
  };
}

/**
 * Losslessly segment processed text into prose sentence spans and break spans.
 * Guarantees concatenated `span.text === text`.
 */
export function segmentTextToSpans(text: string): SegmentedSpan[] {
  const spans: SegmentedSpan[] = [];
  if (!text) return spans;

  const isBreakChar = (ch: string) => ch === "\n" || ch === "\r";
  const isSentenceEnd = (ch: string) =>
    ch === "。" || ch === "！" || ch === "？" || ch === "；" || ch === "!" || ch === "?";
  const isClosingPunct = (ch: string) =>
    ch === "”" || ch === "’" || ch === '"' || ch === "'" || ch === "）" || ch === ")" || ch === "】" || ch === "]";

  let i = 0;
  let start = 0;
  const n = text.length;

  const pushSpan = (s: number, e: number, isBreak: boolean) => {
    if (e <= s) return;
    spans.push({
      index: spans.length,
      start: s,
      end: e,
      text: text.slice(s, e),
      isBreak,
    });
  };

  while (i < n) {
    const ch = text[i];
    if (isBreakChar(ch)) {
      if (i > start) {
        pushSpan(start, i, false);
      }
      const bStart = i;
      while (i < n && isBreakChar(text[i])) i += 1;
      pushSpan(bStart, i, true);
      start = i;
      continue;
    }

    const isAsciiPeriodEnd =
      ch === "." &&
      i > start &&
      i + 1 < n &&
      /\s/.test(text[i + 1]) &&
      !/\d/.test(text[i - 1]) &&
      i - start >= 12;

    if (isSentenceEnd(ch) || isAsciiPeriodEnd) {
      let end = i + 1;
      while (end < n && isClosingPunct(text[end])) {
        end += 1;
      }
      // Attach trailing horizontal spaces to keep prose layout seamless.
      while (end < n && (text[end] === " " || text[end] === "\t")) {
        end += 1;
      }
      pushSpan(start, end, false);
      i = end;
      start = end;
      continue;
    }

    i += 1;
  }

  if (start < n) {
    pushSpan(start, n, false);
  }

  return spans;
}

export function buildEmptyHeatmapSpan(seg: SegmentedSpan): HeatmapSpan {
  return {
    index: seg.index,
    start: seg.start,
    end: seg.end,
    text: seg.text,
    is_break: seg.isBreak,
    n_tokens: 0,
    lrr: null,
    lrr_raw: null,
    log_rank: null,
    log_rank_raw: null,
    lastde: null,
    lastde_raw: null,
    token_prob: null,
    token_prob_raw: null,
    ai_prob: null,
    human_percentile: null,
    level: "neutral",
  };
}
