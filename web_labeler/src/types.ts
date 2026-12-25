export type PreprocessMode = "auto" | "paper" | "essay" | "off";
export type DocStatus = "unlabeled" | "in_progress" | "done";
export type FilterTab = "all" | "todo" | "done";
export type ViewMode = "focus" | "all";

export interface LabelerConfig {
  input_dir: string;
  output_dir: string;
  supported_extensions: string[];
}

export interface PreprocessMeta {
  mode: PreprocessMode | string;
  orig_chars: number;
  clean_chars: number;
  applied: string[];
}

export interface SubSentence {
  index: number;
  start: number;
  end: number;
  text: string;
  score: number | null;
}

export interface ParagraphItem {
  index: number;
  start: number;
  end: number;
  text: string;
  score: number | null;
  note: string;
  sub_sentences: SubSentence[];
}

export interface DocSummary {
  status: DocStatus;
  labeled_paragraphs: number;
  total_paragraphs: number;
  labeled_clauses: number;
  total_clauses: number;
}

export interface LabelRecord {
  schema: "aigc-human-labels-v1";
  doc_id: string;
  filename: string;
  relative_path: string;
  format: string;
  pages: number | null;
  source: "upload" | "folder" | "directory" | "paste" | "import" | string;
  annotator: string;
  saved_at: string | null;
  preprocess: PreprocessMeta;
  processed_text: string;
  paragraphs: ParagraphItem[];
  summary: DocSummary;
  /** Client-only hint for server-directory auto-save */
  _dirInputDir?: string;
  _dirOutputDir?: string;
}

export interface LabelBundleSummary {
  done_documents: number;
  in_progress_documents: number;
  unlabeled_documents: number;
  labeled_paragraphs: number;
  total_paragraphs: number;
  labeled_clauses: number;
  total_clauses: number;
}

export interface LabelBundle {
  schema: "aigc-human-labels-v1";
  exported_at: string;
  annotator: string;
  document_count: number;
  summary: LabelBundleSummary;
  documents: LabelRecord[];
  skipped_files?: string[];
}

export interface ScannedFileItem {
  doc_id: string;
  filename: string;
  relative_path: string;
  size_bytes: number;
  status: DocStatus;
  labeled_paragraphs: number;
  total_paragraphs: number | null;
  labeled_clauses: number;
  total_clauses: number | null;
  saved_at: string | null;
}

export interface ScanResponse {
  input_dir: string;
  output_dir: string;
  mode: string;
  summary: {
    total: number;
    done: number;
    in_progress: number;
    unlabeled: number;
  };
  files: ScannedFileItem[];
}

export interface LoadResponse {
  document: LabelRecord;
  label_path: string;
  loaded_existing: boolean;
  text_mismatch_warning: boolean;
  warning: string | null;
}

export interface SaveResponse {
  ok: boolean;
  doc_id: string;
  path: string;
  saved_at: string;
  summary: DocSummary;
}
