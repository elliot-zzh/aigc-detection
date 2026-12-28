export const DEFAULT_HF_HOST = "https://hf-mirror.com";
export const ALT_HF_HOST = "https://huggingface.co";
export const DEFAULT_HF_SMALL_MODEL_ID = "Ellliottt/aigc-detect-paper-small-onnx";
export const DEFAULT_HF_BASE_MODEL_ID = "Ellliottt/aigc-detect-paper-base-onnx";
export const DEFAULT_HF_MODEL_ID = DEFAULT_HF_SMALL_MODEL_ID;
export const DEFAULT_HF_MODEL_URL = `${DEFAULT_HF_HOST}/${DEFAULT_HF_MODEL_ID}`;

export interface ModelCalibrationDefaults {
  profile: "small" | "base" | "generic";
  temperature: number;
  docLogitOffset: number;
}

export const DEFAULT_CALIBRATION_SMALL: ModelCalibrationDefaults = {
  profile: "small",
  temperature: 0.25,
  docLogitOffset: -0.25,
};

export const DEFAULT_CALIBRATION_BASE: ModelCalibrationDefaults = {
  profile: "base",
  temperature: 0.25,
  docLogitOffset: -0.3,
};

export function detectCalibrationDefaults(
  modelUrlOrRepo: string,
): ModelCalibrationDefaults {
  const lower = modelUrlOrRepo.toLowerCase();
  if (
    lower.includes("aigc-detect-paper-base") ||
    /(?:^|[-_/])base(?:[-_/]|$)/.test(lower)
  ) {
    return DEFAULT_CALIBRATION_BASE;
  }
  if (
    lower.includes("aigc-detect-paper-small") ||
    /(?:^|[-_/])small(?:[-_/]|$)/.test(lower)
  ) {
    return DEFAULT_CALIBRATION_SMALL;
  }
  return {
    profile: "generic",
    temperature: DEFAULT_CALIBRATION_SMALL.temperature,
    docLogitOffset: DEFAULT_CALIBRATION_SMALL.docLogitOffset,
  };
}

export interface ModelPreset {
  id: string;
  label: string;
  repoId: string;
  url: string;
  calibration: ModelCalibrationDefaults;
}

export const WEBGPU_MODEL_PRESETS: readonly ModelPreset[] = [
  {
    id: "small",
    label: "Small (135M)",
    repoId: DEFAULT_HF_SMALL_MODEL_ID,
    url: `${DEFAULT_HF_HOST}/${DEFAULT_HF_SMALL_MODEL_ID}`,
    calibration: DEFAULT_CALIBRATION_SMALL,
  },
  {
    id: "base",
    label: "Base (294M)",
    repoId: DEFAULT_HF_BASE_MODEL_ID,
    url: `${DEFAULT_HF_HOST}/${DEFAULT_HF_BASE_MODEL_ID}`,
    calibration: DEFAULT_CALIBRATION_BASE,
  },
];

export type ModelSourceErrorCode =
  | "invalid_repo"
  | "invalid_url"
  | "unsupported_protocol"
  | "missing_org_repo";

export class ModelSourceError extends Error {
  readonly code: ModelSourceErrorCode;
  readonly value: string;

  constructor(code: ModelSourceErrorCode, value: string, message: string) {
    super(message);
    this.name = "ModelSourceError";
    this.code = code;
    this.value = value;
  }
}

export interface ParsedModelSource {
  canonicalUrl: string;
  remoteHost: string;
  repoId: string;
  revision: string;
  shortName: string;
  baseResolveUrl: string;
  isPlaceholder: boolean;
}

const REPO_ID_REGEX = /^[\w\-.]+\/[\w\-.]{1,96}$/;

function validateRepoId(repoId: string): void {
  if (
    !REPO_ID_REGEX.test(repoId) ||
    repoId.includes("..") ||
    repoId.includes("--") ||
    repoId.endsWith(".git") ||
    repoId.endsWith(".ipynb")
  ) {
    throw new ModelSourceError(
      "invalid_repo",
      repoId,
      `Invalid model repository "${repoId}". Expected "org/repo" or a full URL like "${DEFAULT_HF_HOST}/org/repo".`,
    );
  }
}

export function parseModelSource(raw: string): ParsedModelSource {
  const trimmed = raw.trim();
  const input = trimmed || DEFAULT_HF_MODEL_URL;

  if (!/^https?:\/\//i.test(input)) {
    const cleaned = input.replace(/^\/+|\/+$/g, "");
    validateRepoId(cleaned);
    const remoteHost = `${DEFAULT_HF_HOST}/`;
    const shortName = cleaned.split("/")[1] || cleaned;
    return {
      canonicalUrl: `${remoteHost}${cleaned}`,
      remoteHost,
      repoId: cleaned,
      revision: "main",
      shortName,
      baseResolveUrl: `${remoteHost}${cleaned}/resolve/main/`,
      isPlaceholder: cleaned.startsWith("YOUR_HF_ORG/"),
    };
  }

  let url: URL;
  try {
    url = new URL(input);
  } catch {
    throw new ModelSourceError(
      "invalid_url",
      input,
      `Invalid model URL "${input}". Enter a full URL like "${DEFAULT_HF_HOST}/org/repo" or "${ALT_HF_HOST}/org/repo".`,
    );
  }

  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new ModelSourceError(
      "unsupported_protocol",
      url.protocol,
      `Unsupported URL protocol "${url.protocol}". Use http:// or https://.`,
    );
  }

  const segments = url.pathname
    .split("/")
    .map((s) => s.trim())
    .filter(Boolean);

  if (segments.length < 2) {
    throw new ModelSourceError(
      "missing_org_repo",
      input,
      `Model URL "${input}" must include both org and repo (e.g. "${DEFAULT_HF_HOST}/org/repo").`,
    );
  }

  let repoId: string;
  let revision = "main";
  let prefixSegments: string[];

  const refIdx = segments.findIndex(
    (seg, idx) => idx >= 2 && (seg === "resolve" || seg === "tree"),
  );

  if (refIdx !== -1 && refIdx + 1 < segments.length) {
    repoId = `${segments[refIdx - 2]}/${segments[refIdx - 1]}`;
    revision = decodeURIComponent(segments[refIdx + 1]);
    prefixSegments = segments.slice(0, refIdx - 2);
  } else {
    repoId = `${segments[segments.length - 2]}/${segments[segments.length - 1]}`;
    prefixSegments = segments.slice(0, segments.length - 2);
  }

  validateRepoId(repoId);

  const remoteHost =
    prefixSegments.length > 0
      ? `${url.origin}/${prefixSegments.join("/")}/`
      : `${url.origin}/`;
  const encodedRev = encodeURIComponent(revision);
  const canonicalUrl =
    revision === "main"
      ? `${remoteHost}${repoId}`
      : `${remoteHost}${repoId}/tree/${encodedRev}`;
  const baseResolveUrl = `${remoteHost}${repoId}/resolve/${encodedRev}/`;
  const shortName = repoId.split("/")[1] || repoId;

  return {
    canonicalUrl,
    remoteHost,
    repoId,
    revision,
    shortName,
    baseResolveUrl,
    isPlaceholder: repoId.startsWith("YOUR_HF_ORG/"),
  };
}
