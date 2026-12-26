import type {
  AnalyzeParams,
  AnalyzeStreamCallbacks,
  DetectorAdapter,
  WebGPUCacheInfo,
} from "@shared/adapter";
import type { AnalyzeResponse, HealthResponse } from "@shared/types";
import { extractDocxText } from "./docx";
import { extractPdfText } from "./pdf";
import {
  DEFAULT_HF_MODEL_ID,
  DEFAULT_HF_MODEL_URL,
  parseModelSource,
} from "./modelSource";
import { preprocessText } from "./preprocess";
import {
  DEFAULT_MAX_LENGTH,
  DEFAULT_PAPER_PROMPT,
  DEFAULT_PROMPT_SEPARATOR,
  DEFAULT_STRIDE,
  type WorkerOutMessage,
} from "./workerTypes";

export {
  DEFAULT_HF_MODEL_ID,
  DEFAULT_HF_MODEL_URL,
  DEFAULT_MAX_LENGTH,
  DEFAULT_PAPER_PROMPT,
  DEFAULT_PROMPT_SEPARATOR,
  DEFAULT_STRIDE,
};

const STORAGE_KEY_MODEL_URL = "aigc_detect_webgpu_model_url";

export const WEBGPU_ACCEPTED_EXTENSIONS = [
  ".pdf",
  ".docx",
  ".txt",
  ".md",
  ".markdown",
  ".tex",
  ".latex",
  ".typ",
] as const;

interface PendingRequest {
  modelUrl: string;
  filename: string;
  format: AnalyzeResponse["document"]["format"];
  pages: number | null;
  preprocess: AnalyzeResponse["preprocess"];
  processedText: string;
  startTime: number;
  callbacks: AnalyzeStreamCallbacks;
  resolve: () => void;
  aborted: boolean;
}

function getInitialModelUrl(): string {
  if (typeof window === "undefined") return DEFAULT_HF_MODEL_URL;

  try {
    const params = new URLSearchParams(window.location.search);
    const fromQuery = params.get("model")?.trim();
    if (fromQuery) {
      return parseModelSource(fromQuery).canonicalUrl;
    }
  } catch {
    // ignore malformed query param
  }

  try {
    const stored = window.localStorage.getItem(STORAGE_KEY_MODEL_URL)?.trim();
    if (stored) {
      return parseModelSource(stored).canonicalUrl;
    }
  } catch {
    // ignore blocked storage or malformed entry
  }

  return DEFAULT_HF_MODEL_URL;
}

function persistModelUrl(canonicalUrl: string): void {
  if (typeof window === "undefined") return;

  try {
    if (canonicalUrl === DEFAULT_HF_MODEL_URL) {
      window.localStorage.removeItem(STORAGE_KEY_MODEL_URL);
    } else {
      window.localStorage.setItem(STORAGE_KEY_MODEL_URL, canonicalUrl);
    }
  } catch {
    // ignore storage errors
  }

  const url = new URL(window.location.href);
  if (canonicalUrl === DEFAULT_HF_MODEL_URL) {
    url.searchParams.delete("model");
  } else {
    url.searchParams.set("model", canonicalUrl);
  }
  window.history.replaceState(null, "", url.toString());
}

export function createWebGPUAdapter(): DetectorAdapter {
  let modelUrl = getInitialModelUrl();
  let promptEnabled = false;
  let promptUserOverride = false;
  let detectedBackend: "webgpu" | "wasm" = "wasm";
  let backendKind: "webgpu" | "wasm" | "detecting" = "detecting";
  let loadedModelUrl: string | null = null;
  let lastError: string | null = null;
  let isLoading = false;
  let cacheInfo: WebGPUCacheInfo | null = null;
  let nextRequestId = 1;

  const listeners = new Set<() => void>();
  const pendingRequests = new Map<number, PendingRequest>();

  let resolveBackendReady: ((kind: "webgpu" | "wasm") => void) | null = null;
  const backendPromise = new Promise<"webgpu" | "wasm">((resolve) => {
    resolveBackendReady = resolve;
  });

  const emit = () => {
    for (const listener of listeners) {
      listener();
    }
  };

  const worker = new Worker(
    new URL("./inference.worker.ts", import.meta.url),
    { type: "module" },
  );

  worker.addEventListener("message", (ev: MessageEvent<WorkerOutMessage>) => {
    const msg = ev.data;
    switch (msg.type) {
      case "backend": {
        detectedBackend = msg.device;
        if (loadedModelUrl === null) {
          backendKind = msg.device;
        }
        if (resolveBackendReady) {
          const done = resolveBackendReady;
          resolveBackendReady = null;
          done(msg.device);
        }
        emit();
        break;
      }
      case "device_changed": {
        backendKind = msg.device;
        emit();
        break;
      }
      case "model_loading": {
        isLoading = msg.loading;
        emit();
        break;
      }
      case "cache_info": {
        if (msg.modelUrl === modelUrl) {
          cacheInfo = msg.info;
          emit();
        }
        break;
      }
      case "config_prompt": {
        if (!promptUserOverride) {
          promptEnabled = msg.promptEnabled;
          emit();
        }
        break;
      }
      case "status": {
        const req = pendingRequests.get(msg.requestId);
        if (req && !req.aborted) {
          req.callbacks.onStatus({ stage: msg.stage, message: msg.message });
        }
        break;
      }
      case "progress": {
        const req = pendingRequests.get(msg.requestId);
        if (req && !req.aborted) {
          req.callbacks.onProgress({
            stage: msg.stage,
            chunk: msg.chunk,
            total_chunks: msg.total_chunks,
          });
        }
        break;
      }
      case "result": {
        const req = pendingRequests.get(msg.requestId);
        if (!req) break;
        pendingRequests.delete(msg.requestId);
        loadedModelUrl = req.modelUrl;
        backendKind = msg.payload.device;
        lastError = null;
        emit();
        if (req.aborted) {
          req.resolve();
          break;
        }

        const p = msg.payload;
        const response: AnalyzeResponse = {
          document: {
            filename: req.filename,
            format: req.format,
            pages: req.pages,
            orig_chars: req.preprocess.orig_chars,
            clean_chars: req.preprocess.clean_chars,
            n_tokens: p.n_tokens,
            n_chunks: p.n_chunks,
            chunk_tokens: p.chunk_tokens,
            context_tokens: p.context_tokens,
            latency_ms: Math.round(performance.now() - req.startTime),
            prompt_genre: p.prompt_enabled ? "paper" : "off",
          },
          preprocess: req.preprocess,
          summary: {
            lrr: null,
            log_rank: null,
            lastde: null,
            ll: null,
            ai_probability: p.doc_prob,
            high_risk_rate: p.high_risk_rate,
            verdict: p.verdict,
            model: req.modelUrl,
            model_id: req.modelUrl,
            webgpu: {
              repo_id: req.modelUrl,
              device: p.device,
              prompt_enabled: p.prompt_enabled,
              prompt_prefix: p.prompt_prefix,
              doc_logit: p.doc_logit,
              doc_prob: p.doc_prob,
              token_mean_prob: p.token_mean_prob,
              temperature: p.temperature,
            },
          },
          processed_text: req.processedText,
          spans: p.spans,
        };
        req.callbacks.onResult(response);
        req.resolve();
        break;
      }
      case "cancelled": {
        const req = pendingRequests.get(msg.requestId);
        if (!req) break;
        pendingRequests.delete(msg.requestId);
        req.resolve();
        break;
      }
      case "error": {
        const req = pendingRequests.get(msg.requestId);
        if (msg.isModelLoadError) {
          lastError = msg.message;
          emit();
        }
        if (!req) break;
        pendingRequests.delete(msg.requestId);
        if (!req.aborted) {
          req.callbacks.onError({
            status: msg.status,
            message: msg.message,
          });
        }
        req.resolve();
        break;
      }
    }
  });

  worker.addEventListener("error", (ev) => {
    const message = ev.message || "Inference worker crashed unexpectedly.";
    lastError = message;
    isLoading = false;
    if (resolveBackendReady) {
      const done = resolveBackendReady;
      resolveBackendReady = null;
      done("wasm");
    }
    emit();
    for (const [id, req] of pendingRequests.entries()) {
      pendingRequests.delete(id);
      if (!req.aborted) {
        req.callbacks.onError({ status: 0, message });
      }
      req.resolve();
    }
  });

  worker.postMessage({ type: "init", modelUrl });

  const buildHealth = (): HealthResponse => {
    const modelState: HealthResponse["model_state"] = isLoading
      ? "loading"
      : lastError && loadedModelUrl !== modelUrl
        ? "error"
        : "ready";
    let shortName = modelUrl;
    try {
      shortName = parseModelSource(modelUrl).shortName;
    } catch {
      shortName = modelUrl.split("/").pop() || modelUrl;
    }

    return {
      status: "ok",
      model_state: modelState,
      model: modelUrl,
      model_id: modelUrl,
      device: backendKind === "detecting" ? null : backendKind,
      error: lastError,
      models: [
        {
          id: modelUrl,
          name: modelUrl,
          short_name: shortName,
          backend: "transformers.js-onnx",
          primary_metric: "token_prob",
          available: true,
          unavailable_reason: null,
        },
      ],
    };
  };

  return {
    mode: "webgpu",
    appSubtitle: "WebGPU Local",
    acceptedExtensions: WEBGPU_ACCEPTED_EXTENSIONS,
    fileNote:
      "Runs locally in your browser with ONNX Runtime Web (WebGPU or WASM fallback). Model weights are cached persistently on this device. Supports text-based PDF (OCR excluded), DOCX, TXT, Markdown, LaTeX, and Typst files.",
    subscribe: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    webgpu: {
      get modelRepo() {
        return modelUrl;
      },
      defaultModelRepo: DEFAULT_HF_MODEL_URL,
      defaultModelUrl: DEFAULT_HF_MODEL_URL,
      setModelRepo: (nextInput: string) => {
        const parsed = parseModelSource(nextInput);
        const canonical = parsed.canonicalUrl;
        if (canonical !== modelUrl) {
          modelUrl = canonical;
          loadedModelUrl = null;
          lastError = null;
          cacheInfo = null;
          promptEnabled = false;
          promptUserOverride = false;
          backendKind = detectedBackend;
          persistModelUrl(canonical);
          worker.postMessage({ type: "reset_model", modelUrl: canonical });
          emit();
        } else {
          persistModelUrl(canonical);
          emit();
        }
      },
      get promptEnabled() {
        return promptEnabled;
      },
      defaultPromptPrefix: DEFAULT_PAPER_PROMPT,
      setPromptEnabled: (enabled: boolean) => {
        promptUserOverride = true;
        if (enabled !== promptEnabled) {
          promptEnabled = enabled;
          emit();
        }
      },
      get backendKind() {
        return backendKind;
      },
      get cacheInfo() {
        return cacheInfo;
      },
      clearCache: async () => {
        const target = modelUrl;
        worker.postMessage({ type: "clear_cache", modelUrl: target });
        if (loadedModelUrl === target) {
          loadedModelUrl = null;
        }
      },
    },
    getHealth: async () => {
      await backendPromise;
      return buildHealth();
    },
    analyze: async (params: AnalyzeParams, callbacks, signal) => {
      const startTime = performance.now();

      try {
        callbacks.onStatus({
          stage: "preprocessing",
          message: params.file
            ? `Reading and normalizing ${params.file.name}…`
            : "Normalizing text…",
        });

        const filename = params.file ? params.file.name : "pasted.txt";
        let rawText: string;
        let pages: number | null = null;
        if (params.file && filename.toLowerCase().endsWith(".pdf")) {
          try {
            const extracted = await extractPdfText(params.file);
            rawText = extracted.text;
            pages = extracted.pages;
          } catch (err) {
            const message = err instanceof Error ? err.message : String(err);
            const status = /scanned|image-only|\bocr\b|no extractable text/i.test(
              message,
            )
              ? 422
              : 400;
            callbacks.onError({ status, message });
            return;
          }
        } else if (params.file && filename.toLowerCase().endsWith(".docx")) {
          try {
            rawText = await extractDocxText(params.file);
          } catch (err) {
            callbacks.onError({
              status: 400,
              message: err instanceof Error ? err.message : String(err),
            });
            return;
          }
        } else {
          rawText = params.file ? await params.file.text() : params.text;
        }
        if (signal?.aborted) return;

        if (!rawText.trim()) {
          callbacks.onError({
            status: 400,
            message: "Input document is empty. Provide text or a non-empty file.",
          });
          return;
        }

        const prep = preprocessText(rawText, params.mode, filename);
        if (!prep.processedText.trim()) {
          callbacks.onError({
            status: 400,
            message:
              "No readable prose remained after preprocessing. Try setting Preprocess to Off.",
          });
          return;
        }
        if (signal?.aborted) return;

        const requestId = nextRequestId++;
        lastError = null;

        await new Promise<void>((resolve) => {
          const req: PendingRequest = {
            modelUrl,
            filename,
            format: prep.format,
            pages,
            preprocess: prep.preprocess,
            processedText: prep.processedText,
            startTime,
            callbacks,
            resolve,
            aborted: false,
          };
          pendingRequests.set(requestId, req);

          const onAbort = () => {
            if (req.aborted) return;
            req.aborted = true;
            pendingRequests.delete(requestId);
            worker.postMessage({ type: "cancel", requestId });
            resolve();
          };

          if (signal) {
            if (signal.aborted) {
              onAbort();
              return;
            }
            signal.addEventListener("abort", onAbort, { once: true });
          }

          worker.postMessage({
            type: "analyze",
            requestId,
            modelUrl,
            promptEnabled,
            promptUserOverride,
            processedText: prep.processedText,
            chunkTokens: params.chunkTokens,
            contextTokens: params.contextTokens,
          });
        });
      } catch (err) {
        if (
          signal?.aborted ||
          (err instanceof DOMException && err.name === "AbortError")
        ) {
          return;
        }
        callbacks.onError({
          status: 0,
          message: err instanceof Error ? err.message : String(err),
        });
      }
    },
  };
}
