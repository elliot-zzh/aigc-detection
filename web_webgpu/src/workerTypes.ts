import type { WebGPUCacheInfo } from "@shared/adapter";
import type { HeatmapSpan, SummaryStats } from "@shared/types";
import type { WorkerMsgCode, WorkerMsgParams } from "./i18n";

// Matches `DEFAULT_PAPER_PROMPT` in `finetune/config.py` and `aigc_detect/backends/hf_transformers.py`.
export const DEFAULT_PAPER_PROMPT =
  "请撰写一篇结构清晰、论证严谨的中文学术论文正文，直接输出正文内容，不要输出开场白或标题。";
export const DEFAULT_PROMPT_SEPARATOR = "\n\n";
export const DEFAULT_MAX_LENGTH = 2048;
// Matches HF's overlap convention (`window.stride` in webgpu_config.json is overlap length).
export const DEFAULT_STRIDE = 512;

export interface WorkerAnalyzeResult {
  n_tokens: number;
  n_chunks: number;
  chunk_tokens: number;
  context_tokens: number;
  device: "webgpu" | "wasm";
  prompt_enabled: boolean;
  prompt_prefix: string;
  doc_logit: number;
  doc_prob: number;
  token_mean_logit: number;
  token_mean_prob: number;
  doc_score_mode: "token_mean_logit" | "doc_head";
  temperature: number;
  doc_logit_offset: number;
  high_risk_rate: number | null;
  verdict: SummaryStats["verdict"];
  spans: HeatmapSpan[];
}

export type WorkerInMessage =
  | { type: "init"; modelUrl: string }
  | { type: "check_cache"; modelUrl: string }
  | { type: "clear_cache"; modelUrl: string }
  | { type: "reset_model"; modelUrl: string }
  | { type: "cancel"; requestId: number }
  | {
      type: "analyze";
      requestId: number;
      modelUrl: string;
      promptEnabled: boolean;
      promptUserOverride: boolean;
      processedText: string;
      chunkTokens: number;
      contextTokens: number;
      temperatureOverride?: number | null;
      docLogitOffsetOverride?: number | null;
    };

export type WorkerOutMessage =
  | { type: "backend"; device: "webgpu" | "wasm" }
  | { type: "device_changed"; device: "webgpu" | "wasm" }
  | { type: "model_loading"; loading: boolean }
  | { type: "cache_info"; modelUrl: string; info: WebGPUCacheInfo }
  | { type: "config_prompt"; requestId: number; promptEnabled: boolean }
  | {
      type: "status";
      requestId: number;
      stage: string;
      message: string;
      msgCode?: WorkerMsgCode;
      msgParams?: WorkerMsgParams;
    }
  | {
      type: "progress";
      requestId: number;
      stage: string;
      chunk: number;
      total_chunks: number;
    }
  | { type: "result"; requestId: number; payload: WorkerAnalyzeResult }
  | { type: "cancelled"; requestId: number }
  | {
      type: "error";
      requestId: number;
      status: number;
      message: string;
      msgCode?: WorkerMsgCode;
      msgParams?: WorkerMsgParams;
      isModelLoadError?: boolean;
    };
