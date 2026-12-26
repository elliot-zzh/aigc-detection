import type {
  AnalyzeParams,
  AnalyzeStreamCallbacks,
  DetectorAdapter,
} from "@shared/adapter";
import type {
  AnalyzeResponse,
  HealthResponse,
  MetricKey,
  StreamErrorEvent,
  StreamProgressEvent,
  StreamStatusEvent,
} from "@shared/types";

export const CONTRAST_MODEL_ID = "qwen3.5-4b-contrast";
export const CONTRAST_ONLY_METRICS: MetricKey[] = [
  "delta_neg_fdg_norm",
  "neg_fdg_norm",
  "delta_lrr",
  "delta_log_rank",
  "delta_ll",
];

export const SERVER_ACCEPTED_EXTENSIONS = [
  ".pdf",
  ".doc",
  ".docx",
  ".md",
  ".markdown",
  ".tex",
  ".latex",
  ".typ",
  ".txt",
] as const;

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch("/api/health", { signal });
  if (!res.ok) {
    throw new Error(`Health check failed (HTTP ${res.status})`);
  }
  const data = (await res.json()) as HealthResponse;
  const models = (data.models ?? [])
    .filter((m) => m.id === CONTRAST_MODEL_ID)
    .map((m) => {
      const allowedSet = m.available_metrics ? new Set(m.available_metrics) : null;
      const filtered = allowedSet
        ? CONTRAST_ONLY_METRICS.filter((k) => allowedSet.has(k))
        : [...CONTRAST_ONLY_METRICS];
      return {
        ...m,
        available_metrics:
          filtered.length > 0 ? filtered : [...CONTRAST_ONLY_METRICS],
      };
    });
  return { ...data, models };
}

async function extractErrorMessage(res: Response): Promise<string> {
  const raw = await res.text();
  if (!raw) {
    return `Request failed (HTTP ${res.status}${res.statusText ? ` ${res.statusText}` : ""})`;
  }
  try {
    const parsed = JSON.parse(raw) as {
      detail?: string | Array<{ msg?: string }> | Record<string, unknown>;
      message?: string;
      error?: string;
    };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail;
    }
    if (Array.isArray(parsed.detail) && parsed.detail.length > 0) {
      const joined = parsed.detail
        .map((item) => item.msg)
        .filter((m): m is string => Boolean(m))
        .join("; ");
      if (joined) return joined;
    }
    if (typeof parsed.message === "string" && parsed.message.trim()) {
      return parsed.message;
    }
    if (typeof parsed.error === "string" && parsed.error.trim()) {
      return parsed.error;
    }
  } catch {
    // Plain text error body
  }
  return raw.length > 360 ? `${raw.slice(0, 360)}…` : raw;
}

interface ParsedSSEFrame {
  event: string;
  data: string;
}

function parseSSEFrame(frame: string): ParsedSSEFrame | null {
  const lines = frame.split(/\r?\n/);
  let event = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    const colonIdx = line.indexOf(":");
    let field: string;
    let value: string;
    if (colonIdx === -1) {
      field = line;
      value = "";
    } else {
      field = line.slice(0, colonIdx);
      value = line.slice(colonIdx + 1);
      if (value.startsWith(" ")) {
        value = value.slice(1);
      }
    }
    if (field === "event") {
      event = value;
    } else if (field === "data") {
      dataLines.push(value);
    }
  }

  if (dataLines.length === 0) return null;
  return { event, data: dataLines.join("\n") };
}

export async function analyzeStream(
  formData: FormData,
  callbacks: AnalyzeStreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  let res: Response;
  try {
    res = await fetch("/api/analyze/stream", {
      method: "POST",
      body: formData,
      headers: {
        Accept: "text/event-stream",
      },
      signal,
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
      message:
        err instanceof Error
          ? `Network error: ${err.message}`
          : "Network error while contacting the backend.",
    });
    return;
  }

  if (!res.ok) {
    const message = await extractErrorMessage(res);
    callbacks.onError({ status: res.status, message });
    return;
  }

  if (!res.body) {
    callbacks.onError({
      status: res.status,
      message: "Backend returned an empty stream body.",
    });
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedTerminal = false;

  const handleFrame = (rawFrame: string) => {
    const parsed = parseSSEFrame(rawFrame);
    if (!parsed) return;

    let payload: unknown;
    try {
      payload = JSON.parse(parsed.data);
    } catch {
      callbacks.onError({
        status: 500,
        message: `Malformed SSE payload for event "${parsed.event}".`,
      });
      receivedTerminal = true;
      return;
    }

    switch (parsed.event) {
      case "status":
        callbacks.onStatus(payload as StreamStatusEvent);
        break;
      case "progress":
        callbacks.onProgress(payload as StreamProgressEvent);
        break;
      case "result":
        receivedTerminal = true;
        callbacks.onResult(payload as AnalyzeResponse);
        break;
      case "error":
        receivedTerminal = true;
        callbacks.onError(payload as StreamErrorEvent);
        break;
      default:
        break;
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";
      for (const part of parts) {
        if (part.trim()) {
          handleFrame(part);
        }
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      handleFrame(buffer);
    }
  } catch (err) {
    if (
      signal?.aborted ||
      (err instanceof DOMException && err.name === "AbortError")
    ) {
      return;
    }
    callbacks.onError({
      status: 0,
      message:
        err instanceof Error
          ? `Stream interrupted: ${err.message}`
          : "Analysis stream interrupted unexpectedly.",
    });
    return;
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Ignore if already released
    }
  }

  if (!receivedTerminal && !signal?.aborted) {
    callbacks.onError({
      status: 0,
      message: "Stream ended before returning an analysis result.",
    });
  }
}

export function createServerAdapter(): DetectorAdapter {
  return {
    mode: "server",
    appSubtitle: "Local Server",
    acceptedExtensions: SERVER_ACCEPTED_EXTENSIONS,
    fileNote:
      "Text-based PDF, DOC/DOCX, Markdown, LaTeX, Typst, and TXT. Scanned image-only PDFs (OCR) are excluded.",
    getHealth: fetchHealth,
    analyze: async (params: AnalyzeParams, callbacks, signal) => {
      const formData = new FormData();
      if (params.file) {
        formData.append("file", params.file);
      } else {
        formData.append("text", params.text);
      }
      formData.append("mode", params.mode);
      formData.append("baseline", params.baseline);
      formData.append("metric", params.metric);
      formData.append("chunk_tokens", String(params.chunkTokens));
      formData.append("context_tokens", String(params.contextTokens));
      await analyzeStream(formData, callbacks, signal);
    },
  };
}
