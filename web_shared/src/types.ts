export interface ModelOption {
  id: string;
  name: string;
  short_name?: string;
  backend: string;
  primary_metric: string;
  available_metrics?: MetricKey[];
  available: boolean;
  unavailable_reason: string | null;
}

export interface HealthResponse {
  status: "ok";
  model_state: "loading" | "ready" | "error" | "unavailable";
  model: string | null;
  model_id: string | null;
  device: string | null;
  error: string | null;
  models: ModelOption[];
}

export type PreprocessMode = "auto" | "paper" | "essay" | "off";
export type BaselineProfile = "general" | "paper";
export type MetricKey =
  | "lrr"
  | "log_rank"
  | "lastde"
  | "neg_fdg_norm"
  | "delta_lrr"
  | "delta_log_rank"
  | "delta_ll"
  | "delta_neg_fdg_norm";
export type MetricChoice = "auto" | MetricKey;

export interface DocumentMeta {
  filename: string;
  format: "pdf" | "docx" | "doc" | "markdown" | "latex" | "typst" | "text";
  pages: number | null;
  orig_chars: number;
  clean_chars: number;
  n_tokens: number;
  n_chunks: number;
  chunk_tokens?: number;
  context_tokens?: number;
  latency_ms: number;
  prompt_genre?: string;
}

export interface PreprocessMeta {
  mode: string;
  effective_mode: string;
  orig_chars: number;
  clean_chars: number;
  applied: string[];
}

export interface MetricBaseline {
  direction: "lower_is_ai" | "higher_is_ai";
  human_median: number;
  ai_median: number;
  human_cutoff: number;
  ai_cutoff: number;
  strict_ai_cutoff?: number;
  scale_human: number;
  scale_ai: number;
  auroc?: number;
  oof_auroc?: number;
  tpr_at_5pct_fpr?: number;
  tpr_at_1pct_fpr?: number;
  n_human?: number;
  n_ai?: number;
  weak?: boolean;
}

export interface CalibrationProfile extends MetricBaseline {
  human_knots: number[];
  tail_scale: number;
  span_knots?: number[] | null;
  span_tail_scale?: number | null;
}

export interface WebGPUSummaryMeta {
  repo_id: string;
  device: "webgpu" | "wasm";
  prompt_enabled: boolean;
  prompt_prefix: string;
  doc_logit: number;
  doc_prob: number;
  token_mean_logit?: number;
  token_mean_prob: number;
  doc_score_mode?: "token_mean_logit" | "doc_head";
  temperature: number;
  doc_logit_offset?: number;
}

export interface SummaryStats {
  lrr: number | null;
  log_rank: number | null;
  lastde: number | null;
  ll: number | null;
  delta_lrr?: number | null;
  delta_log_rank?: number | null;
  delta_ll?: number | null;
  delta_neg_fdg_norm?: number | null;
  neg_fdg_norm?: number | null;
  baseline?: BaselineProfile;
  metric?: MetricKey;
  primary_metric?: MetricKey;
  default_metric?: MetricKey;
  available_metrics?: MetricKey[];
  ai_probability: number | null; // 0..1 calibrated or classifier risk score
  human_percentile?: number | null; // 0..1 empirical human CDF percentile
  estimated_fpr?: number | null; // 0..1 = 1 - human_percentile
  high_risk_rate: number | null; // 0..1
  verdict:
    | "likely_human"
    | "mixed_or_polished"
    | "likely_ai"
    | "low_separation"
    | "insufficient_text";
  model: string;
  model_id?: string;
  baselines?: Partial<Record<MetricKey, MetricBaseline>>;
  calibration_profiles?: Record<BaselineProfile, Partial<Record<MetricKey, CalibrationProfile>>>;
  webgpu?: WebGPUSummaryMeta;
}

export interface HeatmapSpan {
  index: number;
  start: number;
  end: number;
  text: string;
  is_break: boolean;
  n_tokens: number;
  lrr: number | null;
  lrr_raw: number | null;
  log_rank: number | null;
  log_rank_raw: number | null;
  lastde: number | null;
  lastde_raw: number | null;
  delta_lrr?: number | null;
  delta_lrr_raw?: number | null;
  delta_log_rank?: number | null;
  delta_log_rank_raw?: number | null;
  delta_ll?: number | null;
  delta_ll_raw?: number | null;
  delta_neg_fdg_norm?: number | null;
  delta_neg_fdg_norm_raw?: number | null;
  neg_fdg_norm?: number | null;
  neg_fdg_norm_raw?: number | null;
  /** Optional direct token-head AI probability (used by WebGPU dual-signal model). */
  token_prob?: number | null;
  token_prob_raw?: number | null;
  ai_prob: number | null;
  human_percentile?: number | null;
  level: "low" | "medium" | "high" | "neutral";
}

export interface AnalyzeResponse {
  document: DocumentMeta;
  preprocess: PreprocessMeta;
  summary: SummaryStats;
  processed_text: string;
  spans: HeatmapSpan[];
}

export interface StreamStatusEvent {
  stage: string;
  message: string;
}

export interface StreamProgressEvent {
  stage: string;
  chunk: number;
  total_chunks: number;
}

export interface StreamErrorEvent {
  status: number;
  message: string;
}
