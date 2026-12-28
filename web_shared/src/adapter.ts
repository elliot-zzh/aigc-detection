import type {
  AnalyzeResponse,
  BaselineProfile,
  HealthResponse,
  MetricChoice,
  PreprocessMode,
  StreamErrorEvent,
  StreamProgressEvent,
  StreamStatusEvent,
} from "./types";

export interface AnalyzeParams {
  file: File | null;
  text: string;
  mode: PreprocessMode;
  baseline: BaselineProfile;
  metric: MetricChoice;
  chunkTokens: number;
  contextTokens: number;
}

export interface AnalyzeStreamCallbacks {
  onStatus: (event: StreamStatusEvent) => void;
  onProgress: (event: StreamProgressEvent) => void;
  onResult: (result: AnalyzeResponse) => void;
  onError: (error: StreamErrorEvent) => void;
}

export interface WebGPUCacheInfo {
  cached: boolean;
  totalBytes: number;
  fileCount: number;
  backend: "opfs" | "cache-api" | "none";
}

export interface WebGPUModelPreset {
  id: string;
  label: string;
  repoId: string;
  url: string;
}

export interface WebGPUConfigMetadata {
  modelRepo: string;
  defaultModelRepo: string;
  defaultModelUrl: string;
  presets?: readonly WebGPUModelPreset[];
  setModelRepo: (repoId: string) => void;
  promptEnabled: boolean;
  defaultPromptPrefix: string;
  setPromptEnabled: (enabled: boolean) => void;
  backendKind: "webgpu" | "wasm" | "detecting";
  cacheInfo?: WebGPUCacheInfo | null;
  clearCache?: () => Promise<void>;
  calibrationProfile?: "small" | "base" | "generic";
  temperature?: number;
  defaultTemperature?: number;
  docLogitOffset?: number;
  defaultDocLogitOffset?: number;
  calibrationOverridden?: boolean;
  setTemperature?: (value: number) => void;
  setDocLogitOffset?: (value: number) => void;
  resetCalibration?: () => void;
}

export interface DetectorAdapter {
  mode: "server" | "webgpu";
  appSubtitle: string;
  acceptedExtensions: readonly string[];
  fileNote: string;
  getHealth: (signal?: AbortSignal) => Promise<HealthResponse>;
  selectModel?: (modelId: string) => Promise<HealthResponse>;
  analyze: (
    params: AnalyzeParams,
    callbacks: AnalyzeStreamCallbacks,
    signal?: AbortSignal,
  ) => Promise<void>;
  /** Only provided in WebGPU mode to expose repo override and prompt prefix controls. */
  webgpu?: WebGPUConfigMetadata;
  /** Optional hook allowing UI to force re-read after WebGPU config changes. */
  subscribe?: (listener: () => void) => () => void;
}
