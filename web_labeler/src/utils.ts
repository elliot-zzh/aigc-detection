import type {
  DocSummary,
  LabelBundle,
  LabelRecord,
  ParagraphItem,
} from "./types";

export function computeDocSummary(paragraphs: ParagraphItem[]): DocSummary {
  const total_paragraphs = paragraphs.length;
  let labeled_paragraphs = 0;
  let total_clauses = 0;
  let labeled_clauses = 0;

  for (const para of paragraphs) {
    if (para.score !== null && para.score !== undefined) {
      labeled_paragraphs += 1;
    }
    const subs = para.sub_sentences || [];
    total_clauses += subs.length;
    for (const sub of subs) {
      if (sub.score !== null && sub.score !== undefined) {
        labeled_clauses += 1;
      }
    }
  }

  let status: DocSummary["status"] = "unlabeled";
  if (
    total_paragraphs > 0 &&
    labeled_paragraphs === total_paragraphs &&
    labeled_clauses === total_clauses
  ) {
    status = "done";
  } else if (labeled_paragraphs > 0 || labeled_clauses > 0) {
    status = "in_progress";
  }

  return {
    status,
    labeled_paragraphs,
    total_paragraphs,
    labeled_clauses,
    total_clauses,
  };
}

export function stripClientFields(doc: LabelRecord): LabelRecord {
  const { _dirInputDir: _a, _dirOutputDir: _b, ...clean } = doc;
  return {
    ...clean,
    schema: "aigc-human-labels-v1",
    summary: computeDocSummary(clean.paragraphs),
  };
}

export function packBundle(
  docs: LabelRecord[],
  annotator: string
): LabelBundle {
  let done_documents = 0;
  let in_progress_documents = 0;
  let unlabeled_documents = 0;
  let labeled_paragraphs = 0;
  let total_paragraphs = 0;
  let labeled_clauses = 0;
  let total_clauses = 0;

  const cleanedDocs = docs.map((doc) => {
    const rec = stripClientFields(doc);
    if (annotator.trim() && !rec.annotator) {
      rec.annotator = annotator.trim();
    }
    const s = rec.summary;
    if (s.status === "done") done_documents += 1;
    else if (s.status === "in_progress") in_progress_documents += 1;
    else unlabeled_documents += 1;
    labeled_paragraphs += s.labeled_paragraphs;
    total_paragraphs += s.total_paragraphs;
    labeled_clauses += s.labeled_clauses;
    total_clauses += s.total_clauses;
    return rec;
  });

  return {
    schema: "aigc-human-labels-v1",
    exported_at: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
    annotator: annotator.trim(),
    document_count: cleanedDocs.length,
    summary: {
      done_documents,
      in_progress_documents,
      unlabeled_documents,
      labeled_paragraphs,
      total_paragraphs,
      labeled_clauses,
      total_clauses,
    },
    documents: cleanedDocs,
  };
}

export function downloadJson(data: unknown, filename: string): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], {
    type: "application/json;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function timestampSlug(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(
    d.getHours()
  )}${pad(d.getMinutes())}`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Visual color token for a paragraph score (0..10) */
export function paraScoreStyle(score: number): {
  bg: string;
  fg: string;
  border: string;
} {
  // 0 = deep human green, 5 = warm amber, 10 = AI red
  if (score <= 2) {
    return {
      bg: "rgba(29, 122, 86, 0.14)",
      fg: "#166244",
      border: "rgba(29, 122, 86, 0.42)",
    };
  }
  if (score <= 4) {
    return {
      bg: "rgba(86, 148, 66, 0.15)",
      fg: "#3e7029",
      border: "rgba(86, 148, 66, 0.42)",
    };
  }
  if (score === 5) {
    return {
      bg: "rgba(217, 145, 43, 0.19)",
      fg: "#8c520d",
      border: "rgba(217, 145, 43, 0.5)",
    };
  }
  if (score <= 7) {
    return {
      bg: "rgba(214, 102, 42, 0.17)",
      fg: "#994115",
      border: "rgba(214, 102, 42, 0.48)",
    };
  }
  return {
    bg: "rgba(201, 65, 52, 0.17)",
    fg: "#9b261c",
    border: "rgba(201, 65, 52, 0.48)",
  };
}

/** Visual color token for a sub-sentence score (0..5) */
export function clauseScoreStyle(score: number): {
  bg: string;
  fg: string;
  border: string;
} {
  switch (score) {
    case 0:
      return {
        bg: "rgba(29, 122, 86, 0.16)",
        fg: "#155f42",
        border: "rgba(29, 122, 86, 0.45)",
      };
    case 1:
      return {
        bg: "rgba(69, 143, 86, 0.15)",
        fg: "#2d683b",
        border: "rgba(69, 143, 86, 0.4)",
      };
    case 2:
      return {
        bg: "rgba(186, 152, 42, 0.19)",
        fg: "#7a6110",
        border: "rgba(186, 152, 42, 0.46)",
      };
    case 3:
      return {
        bg: "rgba(217, 132, 40, 0.2)",
        fg: "#8d4e0d",
        border: "rgba(217, 132, 40, 0.5)",
      };
    case 4:
      return {
        bg: "rgba(214, 88, 52, 0.2)",
        fg: "#953018",
        border: "rgba(214, 88, 52, 0.5)",
      };
    default:
      return {
        bg: "rgba(194, 52, 43, 0.22)",
        fg: "#8e1f18",
        border: "rgba(194, 52, 43, 0.55)",
      };
  }
}

export function isHiddenRelativePath(relPath: string): boolean {
  return relPath
    .replace(/\\/g, "/")
    .split("/")
    .some((seg) => seg.startsWith("."));
}

export function hasSupportedExt(filename: string, exts: string[]): boolean {
  const lower = filename.toLowerCase();
  return exts.some((ext) => lower.endsWith(ext.toLowerCase()));
}
