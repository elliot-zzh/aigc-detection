import {
  AutoModel,
  AutoTokenizer,
  Tensor,
  env,
  type DeviceType,
  type PreTrainedModel,
  type PreTrainedTokenizer,
} from "@huggingface/transformers";
import type { HeatmapSpan, SummaryStats } from "@shared/types";
import { createPersistentModelCache } from "./modelCache";
import {
  detectCalibrationDefaults,
  parseModelSource,
  type ParsedModelSource,
} from "./modelSource";
import {
  formatWorkerMessage,
  type WorkerMsgCode,
  type WorkerMsgParams,
} from "./i18n";
import { buildEmptyHeatmapSpan, segmentTextToSpans } from "./preprocess";
import {
  DEFAULT_MAX_LENGTH,
  DEFAULT_PAPER_PROMPT,
  DEFAULT_PROMPT_SEPARATOR,
  DEFAULT_STRIDE,
  type WorkerAnalyzeResult,
  type WorkerInMessage,
  type WorkerOutMessage,
} from "./workerTypes";

type HfProgressCallback = NonNullable<
  NonNullable<Parameters<typeof AutoTokenizer.from_pretrained>[1]>["progress_callback"]
>;
type HfProgressInfo = Parameters<HfProgressCallback>[0];

interface WebGPUConfigFile {
  schema?: string;
  backbone_name?: string;
  onnx_file?: string;
  quantize?: string;
  prompt?: {
    prompt_mode?: string;
    prefix?: string;
    separator?: string;
  };
  window?: {
    max_length?: number;
    stride?: number;
  };
  calibration?: {
    temperature?: number;
    doc_threshold?: number;
    doc_score_mode?: "token_mean_logit" | "doc_head";
    doc_logit_offset?: number;
    token_scale?: string;
  };
}

interface OnnxSessionOutputTensor {
  data: ArrayLike<number | bigint>;
  dims: readonly number[];
}

interface RawInferenceSession {
  run: (
    feeds: Record<string, unknown>,
  ) => Promise<Record<string, OnnxSessionOutputTensor>>;
}

interface LoadedBundle {
  modelUrl: string;
  device: "webgpu" | "wasm";
  tokenizer: PreTrainedTokenizer;
  model: PreTrainedModel;
  config: WebGPUConfigFile;
}

class CancelledError extends Error {
  constructor() {
    super("Cancelled");
    this.name = "CancelledError";
  }
}

const workerScope = self as unknown as {
  postMessage: (msg: WorkerOutMessage) => void;
  addEventListener: (
    type: "message",
    listener: (ev: MessageEvent<WorkerInMessage>) => void,
  ) => void;
};

const cacheHitUrls = new Set<string>();
const modelCache = createPersistentModelCache({
  onHit: (url) => {
    cacheHitUrls.add(url);
  },
});

function isCacheHitFile(file: string): boolean {
  const normalized = file.replace(/^\/+/, "");
  const suffix = `/${normalized}`;
  for (const hitUrl of cacheHitUrls) {
    if (hitUrl === file || hitUrl.endsWith(suffix)) {
      return true;
    }
  }
  return false;
}

// Always load remote Hugging Face / mirror ONNX assets in browser mode with persistent OPFS caching.
env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = false;
env.useCustomCache = true;
env.customCache = modelCache;

let detectedBackend: "webgpu" | "wasm" = "wasm";
let backendPromise: Promise<"webgpu" | "wasm"> | null = null;
let loaded: LoadedBundle | null = null;
let runChain: Promise<void> = Promise.resolve();
const cancelledRequestIds = new Set<number>();

function post(msg: WorkerOutMessage): void {
  workerScope.postMessage(msg);
}

async function postCacheInfo(modelUrl: string): Promise<void> {
  try {
    const source = parseModelSource(modelUrl);
    const info = await modelCache.getSummary(source.baseResolveUrl);
    post({ type: "cache_info", modelUrl: source.canonicalUrl, info });
  } catch {
    post({
      type: "cache_info",
      modelUrl,
      info: { cached: false, totalBytes: 0, fileCount: 0, backend: "none" },
    });
  }
}

function isCancelled(requestId: number): boolean {
  return cancelledRequestIds.has(requestId);
}

function throwIfCancelled(requestId: number): void {
  if (isCancelled(requestId)) {
    throw new CancelledError();
  }
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

async function detectComputeBackend(): Promise<"webgpu" | "wasm"> {
  if (typeof navigator === "undefined") return "wasm";
  const gpu = (navigator as Navigator & {
    gpu?: { requestAdapter: () => Promise<unknown | null> };
  }).gpu;
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    return "wasm";
  }
  try {
    const adapter = await gpu.requestAdapter();
    return adapter ? "webgpu" : "wasm";
  } catch {
    return "wasm";
  }
}

function ensureBackend(): Promise<"webgpu" | "wasm"> {
  if (!backendPromise) {
    backendPromise = detectComputeBackend().then((kind) => {
      detectedBackend = kind;
      post({ type: "backend", device: kind });
      return kind;
    });
  }
  return backendPromise;
}

class StructuredWorkerError extends Error {
  readonly msgCode: WorkerMsgCode;
  readonly msgParams: WorkerMsgParams;
  readonly isModelLoadError: boolean;

  constructor(
    msgCode: WorkerMsgCode,
    msgParams: WorkerMsgParams,
    isModelLoadError = false,
  ) {
    super(formatWorkerMessage(msgCode, msgParams, "en"));
    this.name = "StructuredWorkerError";
    this.msgCode = msgCode;
    this.msgParams = msgParams;
    this.isModelLoadError = isModelLoadError;
  }
}

function postStatus(
  requestId: number,
  stage: string,
  msgCode: WorkerMsgCode,
  msgParams?: WorkerMsgParams,
): void {
  post({
    type: "status",
    requestId,
    stage,
    message: formatWorkerMessage(msgCode, msgParams, "en"),
    msgCode,
    msgParams,
  });
}

function buildLoadError(
  source: ParsedModelSource,
  err: unknown,
): StructuredWorkerError {
  if (err instanceof StructuredWorkerError) {
    return new StructuredWorkerError(err.msgCode, err.msgParams, true);
  }
  const msg = err instanceof Error ? err.message : String(err);
  const isNotFound =
    /\b404\b|not\s*found|unauthorized|could not locate|entry not found/i.test(msg);

  if (source.isPlaceholder && isNotFound) {
    return new StructuredWorkerError(
      "placeholder_404",
      { url: source.canonicalUrl },
      true,
    );
  }
  if (isNotFound) {
    return new StructuredWorkerError(
      "model_not_found",
      { url: source.canonicalUrl, detail: msg },
      true,
    );
  }
  return new StructuredWorkerError(
    "model_load_failed",
    { url: source.canonicalUrl, detail: msg },
    true,
  );
}

function toNumberArray(tensor: OnnxSessionOutputTensor): number[] {
  const out: number[] = new Array(tensor.data.length);
  for (let i = 0; i < tensor.data.length; i += 1) {
    const v = tensor.data[i];
    out[i] = typeof v === "bigint" ? Number(v) : v;
  }
  return out;
}

function buildInt64Tensor(values: number[]): Tensor {
  const big = BigInt64Array.from(values, (v) => BigInt(v));
  return new Tensor("int64", big, [1, values.length]);
}

function buildFloat32Tensor(values: number[]): Tensor {
  const arr = Float32Array.from(values);
  return new Tensor("float32", arr, [1, values.length]);
}

function extractOrtTensor(t: Tensor): unknown {
  const maybeWithOrt = t as unknown as { ort_tensor?: unknown };
  return maybeWithOrt.ort_tensor ?? t;
}

function extractInferenceSession(model: PreTrainedModel): RawInferenceSession | null {
  const sessions = model.sessions as Record<string, unknown> | undefined;
  if (!sessions) return null;
  const candidate = (sessions.model ?? Object.values(sessions)[0]) as
    | Partial<RawInferenceSession>
    | undefined;
  if (candidate && typeof candidate.run === "function") {
    return candidate as RawInferenceSession;
  }
  return null;
}

async function fetchWebGPUConfig(
  source: ParsedModelSource,
): Promise<WebGPUConfigFile> {
  const url = `${source.baseResolveUrl}webgpu_config.json`;
  const cached = await modelCache.match(url);
  if (cached) {
    try {
      return (await cached.json()) as WebGPUConfigFile;
    } catch {
      // fall through to network fetch
    }
  }

  const res = await fetch(url);
  if (res.status === 404) {
    return {};
  }
  if (!res.ok) {
    throw new StructuredWorkerError("config_http_error", { status: res.status });
  }
  const rawText = await res.text();
  try {
    await modelCache.put(
      url,
      new Response(rawText, {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
  } catch {
    // ignore cache write failure
  }
  return JSON.parse(rawText) as WebGPUConfigFile;
}

function isDynamicInt8Config(cfg: WebGPUConfigFile): boolean {
  if (cfg.quantize?.toLowerCase() === "int8") {
    return true;
  }
  const onnxFile = (cfg.onnx_file ?? "").toLowerCase();
  return /(?:\.|_)(?:int8|q8|quantized)\.onnx$/.test(onnxFile);
}

function isNetworkOrNotFoundError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /\b404\b|\b401\b|\b403\b|not\s*found|unauthorized|could not locate|entry not found|failed to fetch|networkerror/i.test(
    msg,
  );
}

function parseOnnxFileLocation(onnxFile?: string): {
  subfolder?: string;
  modelFileName?: string;
} {
  if (!onnxFile) return {};
  const cleaned = onnxFile.replace(/^\/+/, "").replace(/\.onnx$/i, "");
  const slashIdx = cleaned.lastIndexOf("/");
  if (slashIdx === -1) {
    return { modelFileName: cleaned };
  }
  return {
    subfolder: cleaned.slice(0, slashIdx),
    modelFileName: cleaned.slice(slashIdx + 1),
  };
}

function smoothTokenSpans(spans: HeatmapSpan[]): void {
  const proseIndices: number[] = [];
  for (let i = 0; i < spans.length; i += 1) {
    if (!spans[i].is_break && spans[i].token_prob_raw !== null) {
      proseIndices.push(i);
    }
  }
  if (proseIndices.length === 0) return;

  for (let idx = 0; idx < proseIndices.length; idx += 1) {
    const cur = spans[proseIndices[idx]];
    const raw = cur.token_prob_raw ?? 0;
    const prevRaw =
      idx > 0 ? (spans[proseIndices[idx - 1]].token_prob_raw ?? raw) : raw;
    const nextRaw =
      idx + 1 < proseIndices.length
        ? (spans[proseIndices[idx + 1]].token_prob_raw ?? raw)
        : raw;
    const smoothed = 0.2 * prevRaw + 0.6 * raw + 0.2 * nextRaw;
    cur.token_prob = smoothed;
    cur.ai_prob = smoothed;
    cur.level = smoothed >= 0.65 ? "high" : smoothed >= 0.4 ? "medium" : "low";
  }
}

function mapTokenProbsToSpans(
  tokenizer: PreTrainedTokenizer,
  text: string,
  contentTokenIds: number[],
  contentTokenProbs: number[],
  spans: HeatmapSpan[],
): void {
  if (spans.length === 0 || contentTokenIds.length === 0) return;

  const spanSums = new Array<number>(spans.length).fill(0);
  const spanCounts = new Array<number>(spans.length).fill(0);

  let charCursor = 0;
  let spanIdx = 0;
  const totalLen = Math.max(text.length, 1);

  for (let t = 0; t < contentTokenIds.length; t += 1) {
    const tokenText = tokenizer.decode([contentTokenIds[t]], {
      skip_special_tokens: true,
      clean_up_tokenization_spaces: false,
    });
    const probe = tokenText.trim();
    if (probe.length > 0) {
      const foundAt = text.indexOf(probe, Math.max(0, charCursor - 4));
      if (foundAt !== -1 && foundAt - charCursor <= 64) {
        charCursor = foundAt + probe.length;
      } else {
        charCursor = Math.min(
          totalLen,
          Math.round(((t + 1) / contentTokenIds.length) * totalLen),
        );
      }
    } else {
      charCursor = Math.min(
        totalLen,
        Math.round(((t + 1) / contentTokenIds.length) * totalLen),
      );
    }

    const tokenCenter = Math.max(0, Math.min(totalLen - 1, charCursor - 1));
    while (spanIdx + 1 < spans.length && spans[spanIdx].end <= tokenCenter) {
      spanIdx += 1;
    }
    const targetSpan = spans[spanIdx];
    if (!targetSpan.is_break) {
      spanSums[spanIdx] += contentTokenProbs[t];
      spanCounts[spanIdx] += 1;
    }
  }

  for (let i = 0; i < spans.length; i += 1) {
    if (spans[i].is_break) continue;
    const count = spanCounts[i];
    if (count > 0) {
      const raw = spanSums[i] / count;
      spans[i].n_tokens = count;
      spans[i].token_prob_raw = raw;
      spans[i].token_prob = raw;
      spans[i].ai_prob = raw;
      spans[i].level = raw >= 0.65 ? "high" : raw >= 0.4 ? "medium" : "low";
    }
  }

  smoothTokenSpans(spans);
}

function resolveVerdict(
  prob: number,
  threshold: number,
  nTokens: number,
): SummaryStats["verdict"] {
  if (nTokens < 8) return "insufficient_text";
  if (prob >= Math.max(0.65, threshold + 0.1)) return "likely_ai";
  if (prob < Math.min(0.4, threshold - 0.1)) return "likely_human";
  return "mixed_or_polished";
}

async function ensureLoaded(
  requestId: number,
  modelUrl: string,
  promptUserOverride: boolean,
): Promise<{ bundle: LoadedBundle; configPromptEnabled: boolean | null }> {
  const source = parseModelSource(modelUrl);
  if (loaded && loaded.modelUrl === source.canonicalUrl) {
    return { bundle: loaded, configPromptEnabled: null };
  }

  const detectedDevice = await ensureBackend();
  throwIfCancelled(requestId);

  cacheHitUrls.clear();
  post({ type: "model_loading", loading: true });

  const fileProgress = new Map<string, { loaded: number; total: number }>();
  let lastPct = -1;
  let lastFile = "";
  let lastCacheFile = "";
  let currentInitDevice: "webgpu" | "wasm" = detectedDevice;

  const onProgressCallback = (info: HfProgressInfo) => {
    if (isCancelled(requestId)) return;
    if (info.status === "initiate") {
      if (info.file !== lastFile) {
        lastFile = info.file;
        postStatus(requestId, "loading", "loading_file", { file: info.file });
      }
      return;
    }

    const fromCache = "file" in info && typeof info.file === "string" && isCacheHitFile(info.file);

    if (info.status === "download") {
      if (fromCache && info.file !== lastCacheFile) {
        lastCacheFile = info.file;
        postStatus(requestId, "loading", "loading_cached_file", { file: info.file });
      }
      return;
    }

    if (info.status === "progress") {
      if (fromCache) {
        if (info.file !== lastCacheFile) {
          lastCacheFile = info.file;
          postStatus(requestId, "loading", "loading_cached_file", { file: info.file });
        }
        return;
      }

      fileProgress.set(info.file, { loaded: info.loaded, total: info.total });
      let loadedSum = 0;
      let totalSum = 0;
      for (const entry of fileProgress.values()) {
        loadedSum += entry.loaded;
        totalSum += entry.total;
      }
      const pct =
        totalSum > 0
          ? Math.min(100, Math.round((loadedSum / totalSum) * 100))
          : 0;
      if (pct !== lastPct || info.file !== lastFile) {
        lastPct = pct;
        lastFile = info.file;
        postStatus(requestId, "downloading", "downloading_file", { file: info.file });
        post({
          type: "progress",
          requestId,
          stage: "downloading",
          chunk: pct,
          total_chunks: 100,
        });
      }
    } else if (info.status === "done" && /\.onnx$/i.test(info.file)) {
      postStatus(requestId, "loading", "init_session", {
        device: currentInitDevice.toUpperCase(),
      });
    }
  };

  try {
    postStatus(requestId, "loading", "loading_config", { name: source.shortName });
    const cfg = await fetchWebGPUConfig(source);
    throwIfCancelled(requestId);

    const loc = parseOnnxFileLocation(cfg.onnx_file);
    const forceWasm = isDynamicInt8Config(cfg);
    let effectiveDevice: "webgpu" | "wasm" = forceWasm
      ? "wasm"
      : detectedDevice;
    currentInitDevice = effectiveDevice;

    let configPromptEnabled: boolean | null = null;
    if (!promptUserOverride) {
      configPromptEnabled =
        cfg.prompt?.prompt_mode !== "off" &&
        Boolean(cfg.prompt?.prefix?.trim());
      post({
        type: "config_prompt",
        requestId,
        promptEnabled: configPromptEnabled,
      });
    }

    // Point transformers.js at the selected host/mirror before loading tokenizer/model.
    env.remoteHost = source.remoteHost;
    env.remotePathTemplate = "{model}/resolve/{revision}/";

    const tokenizer = await AutoTokenizer.from_pretrained(source.repoId, {
      revision: source.revision,
      progress_callback: onProgressCallback,
    });
    throwIfCancelled(requestId);

    const loadModelForDevice = async (dev: "webgpu" | "wasm") => {
      const hfDevice: DeviceType = dev === "webgpu" ? "webgpu" : "wasm";
      return AutoModel.from_pretrained(source.repoId, {
        revision: source.revision,
        device: hfDevice,
        // Keep dtype as "fp32" when loading an explicit model_file_name so
        // @huggingface/transformers never rewrites model.int8 -> model.int8_quantized on WASM.
        dtype: loc.modelFileName ? "fp32" : undefined,
        subfolder: loc.subfolder,
        model_file_name: loc.modelFileName,
        progress_callback: onProgressCallback,
      });
    };

    let model: PreTrainedModel;
    try {
      model = await loadModelForDevice(effectiveDevice);
    } catch (err) {
      if (
        effectiveDevice === "webgpu" &&
        !isCancelled(requestId) &&
        !isNetworkOrNotFoundError(err)
      ) {
        effectiveDevice = "wasm";
        currentInitDevice = "wasm";
        postStatus(requestId, "loading", "webgpu_fallback");
        model = await loadModelForDevice("wasm");
      } else {
        throw err;
      }
    }

    loaded = {
      modelUrl: source.canonicalUrl,
      device: effectiveDevice,
      tokenizer,
      model,
      config: cfg,
    };
    post({ type: "device_changed", device: effectiveDevice });
    post({ type: "model_loading", loading: false });
    void postCacheInfo(source.canonicalUrl);
    throwIfCancelled(requestId);

    return { bundle: loaded, configPromptEnabled };
  } catch (err) {
    post({ type: "model_loading", loading: false });
    if (err instanceof CancelledError) {
      throw err;
    }
    throw buildLoadError(source, err);
  }
}

async function runAnalyze(
  msg: Extract<WorkerInMessage, { type: "analyze" }>,
): Promise<void> {
  const { requestId, modelUrl, processedText, chunkTokens, contextTokens } = msg;

  try {
    throwIfCancelled(requestId);

    const { bundle, configPromptEnabled } = await ensureLoaded(
      requestId,
      modelUrl,
      msg.promptUserOverride,
    );
    throwIfCancelled(requestId);

    const promptEnabled =
      configPromptEnabled !== null ? configPromptEnabled : msg.promptEnabled;
    const { tokenizer, model, config, device } = bundle;

    const configMaxLength = Math.max(
      64,
      config.window?.max_length ?? DEFAULT_MAX_LENGTH,
    );
    const requestedWindow =
      Number.isFinite(chunkTokens) && chunkTokens > 0
        ? Math.round(chunkTokens)
        : configMaxLength;
    const maxLength = Math.max(64, Math.min(configMaxLength, requestedWindow));

    const activePrefix = promptEnabled
      ? (config.prompt?.prefix?.trim() || DEFAULT_PAPER_PROMPT) +
        (config.prompt?.separator ?? DEFAULT_PROMPT_SEPARATOR)
      : "";

    const prefixIds = activePrefix
      ? tokenizer.encode(activePrefix, { add_special_tokens: false })
      : [];
    const contentIds = tokenizer.encode(processedText, {
      add_special_tokens: false,
    });

    if (contentIds.length === 0) {
      post({
        type: "error",
        requestId,
        status: 400,
        message: formatWorkerMessage("zero_tokens", undefined, "en"),
        msgCode: "zero_tokens",
      });
      return;
    }

    const tokMeta = tokenizer as unknown as {
      cls_token_id?: number | null;
      bos_token_id?: number | null;
      sep_token_id?: number | null;
      eos_token_id?: number | null;
    };
    const bosId =
      typeof tokMeta.cls_token_id === "number"
        ? tokMeta.cls_token_id
        : typeof tokMeta.bos_token_id === "number"
          ? tokMeta.bos_token_id
          : null;
    const eosId =
      typeof tokMeta.sep_token_id === "number"
        ? tokMeta.sep_token_id
        : typeof tokMeta.eos_token_id === "number"
          ? tokMeta.eos_token_id
          : null;

    const headIds: number[] = [
      ...(bosId !== null ? [bosId] : []),
      ...prefixIds,
    ];
    const tailIds: number[] = eosId !== null ? [eosId] : [];

    const maxContentPerWindow = Math.max(
      32,
      maxLength - headIds.length - tailIds.length,
    );
    const requestedOverlap =
      Number.isFinite(contextTokens) && contextTokens >= 0
        ? Math.round(contextTokens)
        : (config.window?.stride ?? DEFAULT_STRIDE);
    const overlap = Math.max(
      0,
      Math.min(maxContentPerWindow - 16, requestedOverlap),
    );
    const step = Math.max(16, maxContentPerWindow - overlap);

    const windows: Array<{ start: number; end: number }> = [];
    for (let pos = 0; pos < contentIds.length; pos += step) {
      const end = Math.min(contentIds.length, pos + maxContentPerWindow);
      windows.push({ start: pos, end });
      if (end >= contentIds.length) break;
    }

    const logitSums = new Float64Array(contentIds.length);
    const probSums = new Float64Array(contentIds.length);
    const probCounts = new Uint32Array(contentIds.length);
    const docLogits: number[] = [];

    const session = extractInferenceSession(model);
    if (!session) {
      throw new StructuredWorkerError("missing_session", {});
    }

    const detectedDefaults = detectCalibrationDefaults(modelUrl);
    const configTemperature = Number.isFinite(config.calibration?.temperature)
      ? Number(config.calibration?.temperature)
      : detectedDefaults.temperature;
    const temperature = Math.max(
      0.05,
      msg.temperatureOverride !== null &&
        msg.temperatureOverride !== undefined &&
        Number.isFinite(msg.temperatureOverride)
        ? msg.temperatureOverride
        : configTemperature,
    );
    const docThreshold = config.calibration?.doc_threshold ?? 0.5;
    const configOffset = Number.isFinite(config.calibration?.doc_logit_offset)
      ? Number(config.calibration?.doc_logit_offset)
      : detectedDefaults.docLogitOffset;
    const docLogitOffset =
      msg.docLogitOffsetOverride !== null &&
      msg.docLogitOffsetOverride !== undefined &&
      Number.isFinite(msg.docLogitOffsetOverride)
        ? msg.docLogitOffsetOverride
        : configOffset;
    const docScoreMode: "token_mean_logit" | "doc_head" =
      config.calibration?.doc_score_mode === "doc_head"
        ? "doc_head"
        : "token_mean_logit";
    const deviceLabel = device.toUpperCase();

    postStatus(requestId, "scoring", "scoring_chunk", {
      chunk: 1,
      total: windows.length,
      device: deviceLabel,
    });
    post({
      type: "progress",
      requestId,
      stage: "scoring",
      chunk: 0,
      total_chunks: windows.length,
    });

    for (let w = 0; w < windows.length; w += 1) {
      throwIfCancelled(requestId);
      if (w > 0) {
        postStatus(requestId, "scoring", "scoring_chunk", {
          chunk: w + 1,
          total: windows.length,
          device: deviceLabel,
        });
      }

      const win = windows[w];
      const sliceIds = contentIds.slice(win.start, win.end);
      const inputIds = [...headIds, ...sliceIds, ...tailIds];
      const attentionMask = new Array<number>(inputIds.length).fill(1);
      const contentMask = new Array<number>(inputIds.length).fill(0);
      for (
        let k = headIds.length;
        k < headIds.length + sliceIds.length;
        k += 1
      ) {
        contentMask[k] = 1;
      }

      const feeds: Record<string, unknown> = {
        input_ids: extractOrtTensor(buildInt64Tensor(inputIds)),
        attention_mask: extractOrtTensor(buildInt64Tensor(attentionMask)),
        content_mask: extractOrtTensor(buildFloat32Tensor(contentMask)),
      };

      const outputs = await session.run(feeds);
      throwIfCancelled(requestId);

      const docTensor = outputs.doc_logit;
      const tokTensor = outputs.token_logits;
      if (!docTensor || !tokTensor) {
        throw new StructuredWorkerError("missing_outputs", {
          keys: Object.keys(outputs).join(", "),
        });
      }

      const docArr = toNumberArray(docTensor);
      const tokArr = toNumberArray(tokTensor);
      if (docArr.length > 0) {
        docLogits.push(docArr[0]);
      }

      for (let j = 0; j < sliceIds.length; j += 1) {
        const tokPos = headIds.length + j;
        if (tokPos < tokArr.length) {
          const tokLogit = tokArr[tokPos];
          logitSums[win.start + j] += tokLogit;
          probSums[win.start + j] += sigmoid(tokLogit / temperature);
          probCounts[win.start + j] += 1;
        }
      }

      post({
        type: "progress",
        requestId,
        stage: "scoring",
        chunk: w + 1,
        total_chunks: windows.length,
      });
    }

    throwIfCancelled(requestId);
    postStatus(requestId, "analyzing", "mapping_spans");

    const contentTokenProbs = contentIds.map((_, idx) =>
      probCounts[idx] > 0 ? probSums[idx] / probCounts[idx] : 0.5,
    );
    const tokenMeanProb =
      contentTokenProbs.reduce((acc, v) => acc + v, 0) /
      Math.max(contentTokenProbs.length, 1);

    let tokLogitSum = 0;
    let tokLogitCount = 0;
    for (let idx = 0; idx < contentIds.length; idx += 1) {
      if (probCounts[idx] > 0) {
        tokLogitSum += logitSums[idx] / probCounts[idx];
        tokLogitCount += 1;
      }
    }
    const tokenMeanLogit = tokLogitCount > 0 ? tokLogitSum / tokLogitCount : 0;

    const avgDocLogit =
      docLogits.length > 0
        ? docLogits.reduce((acc, v) => acc + v, 0) / docLogits.length
        : 0;
    const docProb =
      docScoreMode === "token_mean_logit"
        ? sigmoid((tokenMeanLogit - docLogitOffset) / temperature)
        : sigmoid((avgDocLogit - docLogitOffset) / temperature);

    const segmented = segmentTextToSpans(processedText);
    const spans = segmented.map(buildEmptyHeatmapSpan);
    mapTokenProbsToSpans(
      tokenizer,
      processedText,
      contentIds,
      contentTokenProbs,
      spans,
    );

    let totalW = 0;
    let highW = 0;
    for (const sp of spans) {
      if (sp.is_break || sp.ai_prob === null) continue;
      const weight = Math.max(sp.n_tokens, 1);
      totalW += weight;
      if (sp.ai_prob >= 0.65) highW += weight;
    }
    const highRiskRate = totalW > 0 ? highW / totalW : null;

    throwIfCancelled(requestId);

    const payload: WorkerAnalyzeResult = {
      n_tokens: contentIds.length,
      n_chunks: windows.length,
      chunk_tokens: maxLength,
      context_tokens: overlap,
      device,
      prompt_enabled: promptEnabled,
      prompt_prefix: activePrefix.trim(),
      doc_logit: avgDocLogit,
      doc_prob: docProb,
      token_mean_logit: tokenMeanLogit,
      token_mean_prob: tokenMeanProb,
      doc_score_mode: docScoreMode,
      temperature,
      doc_logit_offset: docLogitOffset,
      high_risk_rate: highRiskRate,
      verdict: resolveVerdict(docProb, docThreshold, contentIds.length),
      spans,
    };

    post({ type: "result", requestId, payload });
  } catch (err) {
    if (err instanceof CancelledError || isCancelled(requestId)) {
      post({ type: "cancelled", requestId });
      return;
    }
    if (err instanceof StructuredWorkerError) {
      post({
        type: "error",
        requestId,
        status: 0,
        message: err.message,
        msgCode: err.msgCode,
        msgParams: err.msgParams,
        isModelLoadError: err.isModelLoadError,
      });
      return;
    }
    const isModelLoadError =
      err instanceof Error &&
      "isModelLoadError" in err &&
      Boolean((err as { isModelLoadError?: boolean }).isModelLoadError);
    post({
      type: "error",
      requestId,
      status: 0,
      message: err instanceof Error ? err.message : String(err),
      isModelLoadError,
    });
  } finally {
    cancelledRequestIds.delete(requestId);
  }
}

workerScope.addEventListener("message", (ev: MessageEvent<WorkerInMessage>) => {
  const msg = ev.data;
  switch (msg.type) {
    case "init":
      void ensureBackend();
      void postCacheInfo(msg.modelUrl);
      break;
    case "check_cache":
      void postCacheInfo(msg.modelUrl);
      break;
    case "clear_cache":
      runChain = runChain
        .then(async () => {
          const source = parseModelSource(msg.modelUrl);
          await modelCache.clearPrefix(source.baseResolveUrl);
          if (loaded && loaded.modelUrl === source.canonicalUrl) {
            loaded = null;
          }
          await postCacheInfo(source.canonicalUrl);
        })
        .catch(() => postCacheInfo(msg.modelUrl));
      break;
    case "reset_model":
      runChain = runChain
        .then(async () => {
          loaded = null;
          post({ type: "device_changed", device: detectedBackend });
          await postCacheInfo(msg.modelUrl);
        })
        .catch(() => undefined);
      break;
    case "cancel":
      cancelledRequestIds.add(msg.requestId);
      break;
    case "analyze":
      runChain = runChain
        .then(() => runAnalyze(msg))
        .catch(() => undefined);
      break;
  }
});
