import type { HeatmapSpan, SummaryStats } from "./types";

export type Locale = "zh" | "en";

export interface DetectorMessages {
  pageTitle: string;
  skipToContent: string;
  languageToggleLabel: string;
  topbar: {
    detectionModelLabel: string;
    modelUnavailable: (reason: string) => string;
    waitForAnalysis: string;
    modelLoading: string;
    modelPrimaryTooltip: (name: string, metric: string) => string;
    detecting: string;
    unreachable: string;
    readyPrefix: string;
    unavailable: string;
    error: string;
    loading: string;
    connecting: string;
    modelTitle: (model: string) => string;
    repoBarLabel: string;
    modelUrlLabel: string;
    modelUrlPlaceholder: string;
    modelUrlTitle: string;
    apply: string;
    reset: string;
    cachedLabel: (size: string) => string;
    cachedTitle: (backend: string, fileCount: number) => string;
    clearCache: string;
    paperPromptPrefix: string;
    advanced: string;
    temperatureLabel: string;
    temperatureTitle: string;
    offsetLabel: string;
    offsetTitle: string;
    resetCalibration: string;
    calibrationAuto: (profile: string) => string;
    calibrationCustom: string;
    calibrationLiveHint: string;
    placeholderRepoWarnPrefix: string;
    placeholderRepoWarnMiddle: string;
    placeholderRepoWarnSuffix: string;
  };
  alerts: {
    modelLoadFailed: string;
    noModelsAvailable: string;
    noModelsFallback: string;
    modelSwitchFailed: string;
    dismissError: string;
  };
  upload: {
    documentInputLabel: string;
    reportLabel: string;
    defaultDocName: string;
    newDocument: string;
    sectionLabel: string;
    inputMethodLabel: string;
    tabFile: string;
    tabText: string;
    collapse: string;
    unsupportedFile: (filename: string, accepted: string) => string;
    dropzoneAriaLabel: string;
    clear: string;
    replace: string;
    dropPromptPrefix: string;
    dropPromptStrong: string;
    documentTextLabel: string;
    pastePlaceholder: string;
    pasteNote: string;
    charCount: (formattedCount: string) => string;
    preprocessLabel: string;
    preprocessAuto: string;
    preprocessPaper: string;
    preprocessEssay: string;
    preprocessOff: string;
    baselineLabel: string;
    baselineGeneral: string;
    baselinePaper: string;
    metricLabel: string;
    metricAuto: string;
    chunkLabel: string;
    chunkWebgpuTooltip: string;
    overlapLabel: string;
    contextLabel: string;
    overlapWebgpuTooltip: string;
    cancel: string;
    btnModelLoading: string;
    btnConnecting: string;
    btnUnavailable: string;
    btnModelError: string;
    btnAnalyze: string;
    btnTitleUnavailable: string;
    btnTitleWaiting: string;
    statusScoring: string;
    statusPreprocessing: string;
    statusDownloading: string;
    statusInitializing: string;
    statusFinalizing: string;
    statusPreparing: string;
    progressChunks: (chunk: number, total: number, pct: number) => string;
  };
  summary: {
    sectionLabel: string;
    docHeadRisk: string;
    docAiRisk: string;
    lowSeparationAuroc: (auroc: string) => string;
    humanPctMeta: (hp: string, fpr: string) => string;
    highRiskShare: string;
    highRiskHint: string;
    tokenMeanMeta: (pct: string) => string;
    calibrationLabel: string;
    baselineLabel: string;
    baselineGroupLabel: string;
    baselineGeneral: string;
    baselinePaper: string;
    metricLabel: string;
    metricGroupLabel: string;
    metricAutoOption: (metricName: string) => string;
    lowSeparationBadge: string;
    lowSeparationTitle: string;
    pagesUnit: (pages: number) => string;
    charsUnit: (orig: string, clean: string, diffSuffix: string) => string;
    chunksWebgpu: (n: number, chunk?: number, overlap?: number) => string;
    chunksServer: (n: number, chunk?: number, context?: number) => string;
    lowerIsAi: string;
    higherIsAi: string;
    medianLine: (human: string, ai: string) => string;
    cutoffLine: (hOp: string, hVal: string, aOp: string, aVal: string) => string;
    strictLine: (aOp: string, val: string) => string;
    lowSepInline: string;
  };
  heatmap: {
    sectionLabel: string;
    legendLabel: string;
    legendLow: string;
    legendHigh: string;
    filterGroupLabel: string;
    filterAll: (count: number) => string;
    filterHigh: (count: number) => string;
    copyText: string;
    copied: string;
    exportJson: string;
    minimapLabel: string;
    minimapAriaLabel: string;
    minimapSegTitle: (index: number, riskPct: string, tokens: number) => string;
    minimapSegAriaLabel: (index: number, riskPct: string) => string;
  };
  inspector: {
    sectionLabel: string;
    title: string;
    pinnedTag: (index: number) => string;
    clearPin: string;
    hoverTag: (index: number) => string;
    emptyHint: string;
    proseSpans: string;
    highRiskCount: string;
    previewingHint: (previewIdx: number, pinnedIdx: number) => string;
    spanAiRisk: string;
    signalHeader: string;
    metricHeader: string;
    smoothedHeader: string;
    rawHeader: string;
    smoothShortHeader: string;
    tokenHeadProb: string;
    tokenHeadSubtitle: string;
    tokensLabel: string;
    rangeLabel: string;
    spanLabel: string;
    excerptLabel: string;
    webgpuFootnote: (model: string) => string;
    serverFootnote: (model: string, metric: string) => string;
    lowSeparationBold: string;
    lowSeparationTail: string;
  };
  emptyGuide: {
    sectionLabel: string;
    inputTitle: string;
    inputWebgpu: string;
    inputServer: string;
    processTitle: string;
    processWebgpu: string;
    processServer: string;
    inspectTitle: string;
    inspectWebgpu: string;
    inspectServer: string;
  };
  verdict: Record<SummaryStats["verdict"], string>;
  level: Record<HeatmapSpan["level"], string>;
  webgpu?: {
    subtitle: string;
    fileNote: string;
  };
}

export const EN_MESSAGES: DetectorMessages = {
  pageTitle: "AIGC Detect — WebGPU Local Inference",
  skipToContent: "Skip to content",
  languageToggleLabel: "Interface language",
  topbar: {
    detectionModelLabel: "Detection model",
    modelUnavailable: (reason) => `Not available: ${reason || "Not found locally"}`,
    waitForAnalysis: "Wait for current analysis to finish before switching",
    modelLoading: "Model is currently loading",
    modelPrimaryTooltip: (name, metric) => `${name} (${metric.toUpperCase()} primary)`,
    detecting: "Detecting…",
    unreachable: "Unreachable",
    readyPrefix: "Ready ·",
    unavailable: "Unavailable",
    error: "Error",
    loading: "Loading…",
    connecting: "Connecting…",
    modelTitle: (model) => `Model: ${model}`,
    repoBarLabel: "WebGPU model configuration",
    modelUrlLabel: "Model URL",
    modelUrlPlaceholder: "https://hf-mirror.com/org/repo (or https://huggingface.co/org/repo)…",
    modelUrlTitle:
      "Defaults to mirror https://hf-mirror.com. Accepts org/repo, https://huggingface.co/org/repo, or any custom mirror URL.",
    apply: "Apply",
    reset: "Reset",
    cachedLabel: (size) => `Cached (${size})`,
    cachedTitle: (backend, fileCount) =>
      `Stored locally via ${backend.toUpperCase()} (${fileCount} files)`,
    clearCache: "Clear cache",
    paperPromptPrefix: "Paper prompt prefix",
    advanced: "Advanced",
    temperatureLabel: "Temperature",
    temperatureTitle:
      "Sigmoid scaling temperature applied to token mean logit and token probabilities (lower = sharper).",
    offsetLabel: "Offset",
    offsetTitle:
      "Logit threshold subtracted before dividing by temperature: sigmoid((logit − offset) / temp).",
    resetCalibration: "Reset defaults",
    calibrationAuto: (profile) => `Auto · ${profile}`,
    calibrationCustom: "Custom",
    calibrationLiveHint: "Passage score updates live; re-analyze to refresh sentence heatmap.",
    placeholderRepoWarnPrefix: "Placeholder repo — set",
    placeholderRepoWarnMiddle: "?model=org/repo",
    placeholderRepoWarnSuffix: "or edit above after upload",
  },
  alerts: {
    modelLoadFailed: "Model load failed:",
    noModelsAvailable: "No models available:",
    noModelsFallback: "No supported local detection models found.",
    modelSwitchFailed: "Model switch failed:",
    dismissError: "Dismiss error",
  },
  upload: {
    documentInputLabel: "Document input",
    reportLabel: "Report:",
    defaultDocName: "document",
    newDocument: "New Document",
    sectionLabel: "Upload or paste document",
    inputMethodLabel: "Input method",
    tabFile: "Upload File",
    tabText: "Paste Text",
    collapse: "Collapse",
    unsupportedFile: (filename, accepted) =>
      `Unsupported file type: “${filename}”. Accepted: ${accepted}.`,
    dropzoneAriaLabel: "Select a document file to analyze",
    clear: "Clear",
    replace: "Replace",
    dropPromptPrefix: "Drop file or",
    dropPromptStrong: "browse",
    documentTextLabel: "Document text",
    pastePlaceholder:
      "Paste Chinese or English academic prose here (Ctrl/Cmd + Enter to analyze)…",
    pasteNote: "Supports plain prose, Markdown, LaTeX, or Typst snippets.",
    charCount: (formattedCount) => `${formattedCount} chars`,
    preprocessLabel: "Preprocess",
    preprocessAuto: "Auto",
    preprocessPaper: "Paper",
    preprocessEssay: "Essay",
    preprocessOff: "Off",
    baselineLabel: "Baseline",
    baselineGeneral: "General",
    baselinePaper: "Paper",
    metricLabel: "Metric",
    metricAuto: "Auto",
    chunkLabel: "Chunk",
    chunkWebgpuTooltip:
      "Max tokens per bidirectional encoder window (up to model max 2048)",
    overlapLabel: "Overlap",
    contextLabel: "Context",
    overlapWebgpuTooltip:
      "Shared tokens between adjacent windows; overlapping tokens are scored in both windows and averaged (step = window − overlap)",
    cancel: "Cancel",
    btnModelLoading: "Model Loading…",
    btnConnecting: "Connecting…",
    btnUnavailable: "Unavailable",
    btnModelError: "Model Error",
    btnAnalyze: "Analyze",
    btnTitleUnavailable: "No detection model is available",
    btnTitleWaiting: "Waiting for detection model",
    statusScoring: "Scoring…",
    statusPreprocessing: "Preprocessing…",
    statusDownloading: "Downloading…",
    statusInitializing: "Initializing…",
    statusFinalizing: "Finalizing…",
    statusPreparing: "Preparing…",
    progressChunks: (chunk, total, pct) => `${chunk} / ${total} chunks (${pct}%)`,
  },
  summary: {
    sectionLabel: "Analysis summary",
    docHeadRisk: "Document Head Risk",
    docAiRisk: "Document AI Risk",
    lowSeparationAuroc: (auroc) => `Low separation (AUROC ${auroc})`,
    humanPctMeta: (hp, fpr) => `Human ${hp} · Est. FPR ${fpr}`,
    highRiskShare: "High-Risk Share",
    highRiskHint: "Spans ≥ 65%",
    tokenMeanMeta: (pct) => `Token mean ${pct}`,
    calibrationLabel: "Calibration profile",
    baselineLabel: "Baseline",
    baselineGroupLabel: "Baseline profile",
    baselineGeneral: "General",
    baselinePaper: "Paper",
    metricLabel: "Metric",
    metricGroupLabel: "Scoring metric",
    metricAutoOption: (metricName) => `Auto (${metricName})`,
    lowSeparationBadge: "Low separation",
    lowSeparationTitle: "Weak or inverted separation in benchmark evaluation.",
    pagesUnit: (pages) => `${pages} pg`,
    charsUnit: (orig, clean, diffSuffix) => `${orig}→${clean} chars${diffSuffix}`,
    chunksWebgpu: (n, chunk, overlap) =>
      `${n} ${n === 1 ? "chunk" : "chunks"}${
        chunk !== undefined && overlap !== undefined
          ? ` (${chunk} / ${overlap} overlap)`
          : ""
      }`,
    chunksServer: (n, chunk, context) =>
      `${n} ${n === 1 ? "chunk" : "chunks"}${
        chunk !== undefined && context !== undefined
          ? ` (${chunk}+${context})`
          : ""
      }`,
    lowerIsAi: "lower = more AI",
    higherIsAi: "higher = more AI",
    medianLine: (human, ai) => `Median: Human ${human} | AI ${ai}`,
    cutoffLine: (hOp, hVal, aOp, aVal) =>
      `Human p80: ${hOp}${hVal} | p95: ${aOp}${aVal}`,
    strictLine: (aOp, val) => `Human p99 (1% FPR): ${aOp}${val}`,
    lowSepInline: " (low separation)",
  },
  heatmap: {
    sectionLabel: "Document heatmap",
    legendLabel: "Heatmap risk scale",
    legendLow: "Low",
    legendHigh: "High",
    filterGroupLabel: "Span filter",
    filterAll: (count) => `All (${count})`,
    filterHigh: (count) => `High ≥65% (${count})`,
    copyText: "Copy Text",
    copied: "Copied",
    exportJson: "Export JSON",
    minimapLabel: "Minimap",
    minimapAriaLabel: "Document risk distribution minimap",
    minimapSegTitle: (index, riskPct, tokens) =>
      `Span #${index} · AI Risk ${riskPct} · ${tokens} tok`,
    minimapSegAriaLabel: (index, riskPct) =>
      `Jump to span ${index}, AI risk ${riskPct}`,
  },
  inspector: {
    sectionLabel: "Span inspector",
    title: "Inspector",
    pinnedTag: (index) => `Pinned #${index}`,
    clearPin: "Clear",
    hoverTag: (index) => `Hover #${index}`,
    emptyHint:
      "Hover a sentence or minimap block to inspect scores. Click to pin.",
    proseSpans: "Prose Spans",
    highRiskCount: "High Risk ≥65%",
    previewingHint: (previewIdx, pinnedIdx) =>
      `Previewing #${previewIdx} (pinned #${pinnedIdx})`,
    spanAiRisk: "Span AI Risk",
    signalHeader: "Signal",
    metricHeader: "Metric",
    smoothedHeader: "Smoothed",
    rawHeader: "Raw",
    smoothShortHeader: "Smooth",
    tokenHeadProb: "Token Head Prob",
    tokenHeadSubtitle: "Direct ONNX token_logits sigmoid",
    tokensLabel: "Tokens",
    rangeLabel: "Range",
    spanLabel: "Span",
    excerptLabel: "Excerpt",
    webgpuFootnote: (model) =>
      `${model} runs entirely in-browser via ONNX Runtime Web. Passage probability is computed from the mean content token logit via sigmoid, aligned with sentence-level token scores.`,
    serverFootnote: (model, metric) =>
      `${model} ${metric} drives FPR-calibrated risk (<40% = <p80, 40–65% = p80–p95, ≥65% = ≤5% FPR). Asterisk (*) marks active primary metric.`,
    lowSeparationBold: "Low separation",
    lowSeparationTail: " on benchmark data.",
  },
  emptyGuide: {
    sectionLabel: "Pipeline overview",
    inputTitle: "Input",
    inputWebgpu:
      "Paste Chinese or English academic text, or drop a text-based PDF, DOCX, Markdown, LaTeX, Typst, or plain text file.",
    inputServer:
      "Drop a PDF, DOC, DOCX, Markdown, LaTeX, Typst, or TXT file, or paste text directly.",
    processTitle: "Preprocess & Score",
    processWebgpu:
      "Text normalization runs locally, followed by sliding-window ONNX inference in your browser.",
    processServer:
      "Strips references, markup, and boilerplate before running sliding-window local scoring.",
    inspectTitle: "Inspect",
    inspectWebgpu:
      "Review token-aggregated passage probability alongside sentence-level scores on the minimap and canvas.",
    inspectServer:
      "Jump via the minimap and pin sentences to compare smoothed and raw calibration metrics.",
  },
  verdict: {
    likely_human: "Likely Human",
    mixed_or_polished: "Mixed / Polished",
    likely_ai: "Likely AI",
    low_separation: "Low Separation",
    insufficient_text: "Insufficient Text",
  },
  level: {
    low: "Low Risk",
    medium: "Borderline",
    high: "High Risk",
    neutral: "Neutral",
  },
  webgpu: {
    subtitle: "WebGPU Local",
    fileNote:
      "Runs locally in your browser with ONNX Runtime Web (WebGPU or WASM fallback). Model weights are cached persistently on this device. Supports text-based PDF (OCR excluded), DOCX, TXT, Markdown, LaTeX, and Typst files.",
  },
};
