import { EN_MESSAGES, type DetectorMessages, type Locale } from "@shared/i18n";
import { ALT_HF_HOST, DEFAULT_HF_HOST, ModelSourceError } from "./modelSource";

export type { DetectorMessages, Locale };

export const DEFAULT_LOCALE: Locale = "zh";
export const LOCALE_STORAGE_KEY = "aigc_detect_webgpu_locale";

export function loadStoredLocale(): Locale {
  if (typeof window === "undefined") return DEFAULT_LOCALE;
  try {
    const raw = window.localStorage.getItem(LOCALE_STORAGE_KEY)?.trim();
    if (raw === "en" || raw === "zh") {
      return raw;
    }
  } catch {
    // ignore storage access errors
  }
  return DEFAULT_LOCALE;
}

export function saveLocale(locale: Locale): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(LOCALE_STORAGE_KEY, locale);
  } catch {
    // ignore storage access errors
  }
}

export const ZH_MESSAGES: DetectorMessages = {
  pageTitle: "AIGC Detect — WebGPU 本地检测",
  skipToContent: "跳至正文",
  languageToggleLabel: "界面语言",
  topbar: {
    detectionModelLabel: "检测模型",
    modelUnavailable: (reason) => `不可用：${reason || "本地未找到"}`,
    waitForAnalysis: "请等待当前检测完成后再切换模型",
    modelLoading: "模型正在加载中",
    modelPrimaryTooltip: (name, metric) =>
      `${name}（主指标：${metric.toUpperCase()}）`,
    detecting: "检测中…",
    unreachable: "无法连接",
    readyPrefix: "就绪 ·",
    unavailable: "不可用",
    error: "错误",
    loading: "加载中…",
    connecting: "连接中…",
    modelTitle: (model) => `模型：${model}`,
    repoBarLabel: "WebGPU 模型配置",
    modelUrlLabel: "模型地址",
    modelUrlPlaceholder: `https://hf-mirror.com/org/repo（或 https://huggingface.co/org/repo）…`,
    modelUrlTitle:
      "默认使用国内镜像 https://hf-mirror.com；支持填写 org/repo、https://huggingface.co/org/repo 或其他自定义镜像地址。",
    apply: "应用",
    reset: "重置",
    cachedLabel: (size) => `已缓存（${size}）`,
    cachedTitle: (backend, fileCount) =>
      `已通过 ${backend.toUpperCase()} 缓存在本机（共 ${fileCount} 个文件）`,
    clearCache: "清除缓存",
    paperPromptPrefix: "论文提示词前缀",
    advanced: "高级",
    temperatureLabel: "温度",
    temperatureTitle: "作用于平均词元 Logit 与词元概率的 Sigmoid 温度系数（越小越陡峭）。",
    offsetLabel: "偏移",
    offsetTitle: "除以温度前减去的 Logit 阈值：sigmoid((logit − offset) / temp)。",
    resetCalibration: "恢复默认",
    calibrationAuto: (profile) => `自动 · ${profile}`,
    calibrationCustom: "自定义",
    calibrationLiveHint: "整篇概率即时更新；重新检测可同步刷新逐句热力图。",
    placeholderRepoWarnPrefix: "当前为占位仓库 — 上传后请设置",
    placeholderRepoWarnMiddle: "?model=org/repo",
    placeholderRepoWarnSuffix: "或在上方编辑模型地址",
  },
  alerts: {
    modelLoadFailed: "模型加载失败：",
    noModelsAvailable: "无可用模型：",
    noModelsFallback: "未找到受支持的本地检测模型。",
    modelSwitchFailed: "切换模型失败：",
    dismissError: "关闭错误提示",
  },
  upload: {
    documentInputLabel: "文档输入",
    reportLabel: "当前报告：",
    defaultDocName: "文档",
    newDocument: "新建检测",
    sectionLabel: "上传或粘贴文档",
    inputMethodLabel: "输入方式",
    tabFile: "上传文件",
    tabText: "粘贴文本",
    collapse: "收起",
    unsupportedFile: (filename, accepted) =>
      `不支持的文件类型：“${filename}”。支持格式：${accepted}。`,
    dropzoneAriaLabel: "选择待检测文档",
    clear: "清除",
    replace: "更换",
    dropPromptPrefix: "拖放文件至此，或",
    dropPromptStrong: "点击浏览",
    documentTextLabel: "文档正文",
    pastePlaceholder:
      "在此粘贴中文或英文学术正文（按 Ctrl/Cmd + Enter 开始检测）…",
    pasteNote: "支持纯文本、Markdown、LaTeX 与 Typst 片段。",
    charCount: (formattedCount) => `${formattedCount} 字符`,
    preprocessLabel: "预处理",
    preprocessAuto: "自动",
    preprocessPaper: "论文",
    preprocessEssay: "通用文章",
    preprocessOff: "关闭",
    baselineLabel: "基准",
    baselineGeneral: "通用",
    baselinePaper: "论文",
    metricLabel: "指标",
    metricAuto: "自动",
    chunkLabel: "分块",
    chunkWebgpuTooltip: "双向编码器单窗口最大词元数（模型上限 2048）",
    overlapLabel: "重叠",
    contextLabel: "上下文",
    overlapWebgpuTooltip:
      "相邻窗口共享的词元数；重叠部分将在两个窗口中分别评分后取平均（步长 = 分块 − 重叠）",
    cancel: "取消",
    btnModelLoading: "模型加载中…",
    btnConnecting: "连接中…",
    btnUnavailable: "不可用",
    btnModelError: "模型错误",
    btnAnalyze: "开始检测",
    btnTitleUnavailable: "暂无可用检测模型",
    btnTitleWaiting: "正在等待检测模型就绪",
    statusScoring: "正在评分…",
    statusPreprocessing: "正在预处理…",
    statusDownloading: "正在下载…",
    statusInitializing: "正在初始化…",
    statusFinalizing: "正在整理结果…",
    statusPreparing: "准备中…",
    progressChunks: (chunk, total, pct) => `${chunk} / ${total} 段（${pct}%）`,
  },
  summary: {
    sectionLabel: "检测摘要",
    docHeadRisk: "整篇 AI 风险",
    docAiRisk: "整篇 AI 风险",
    lowSeparationAuroc: (auroc) => `区分度较低（AUROC ${auroc}）`,
    humanPctMeta: (hp, fpr) => `人类分位 ${hp} · 估计误报率 ${fpr}`,
    highRiskShare: "高风险占比",
    highRiskHint: "句段 ≥ 65%",
    tokenMeanMeta: (pct) => `词元均值 ${pct}`,
    calibrationLabel: "校准配置",
    baselineLabel: "基准",
    baselineGroupLabel: "基准分布",
    baselineGeneral: "通用",
    baselinePaper: "论文",
    metricLabel: "指标",
    metricGroupLabel: "评分指标",
    metricAutoOption: (metricName) => `自动（${metricName}）`,
    lowSeparationBadge: "区分度较低",
    lowSeparationTitle: "基准评测中该指标区分度较弱或方向反转。",
    pagesUnit: (pages) => `${pages} 页`,
    charsUnit: (orig, clean, diffSuffix) =>
      `${orig}→${clean} 字符${diffSuffix}`,
    chunksWebgpu: (n, chunk, overlap) =>
      `${n} 段${
        chunk !== undefined && overlap !== undefined
          ? `（窗口 ${chunk} / 重叠 ${overlap}）`
          : ""
      }`,
    chunksServer: (n, chunk, context) =>
      `${n} 段${
        chunk !== undefined && context !== undefined
          ? `（${chunk}+${context}）`
          : ""
      }`,
    lowerIsAi: "越低越像 AI",
    higherIsAi: "越高越像 AI",
    medianLine: (human, ai) => `中位数：人类 ${human} | AI ${ai}`,
    cutoffLine: (hOp, hVal, aOp, aVal) =>
      `人类 p80：${hOp}${hVal} | p95：${aOp}${aVal}`,
    strictLine: (aOp, val) => `人类 p99（1% FPR）：${aOp}${val}`,
    lowSepInline: "（区分度较低）",
  },
  heatmap: {
    sectionLabel: "文档热力图",
    legendLabel: "风险热力图色阶",
    legendLow: "低",
    legendHigh: "高",
    filterGroupLabel: "句段筛选",
    filterAll: (count) => `全部（${count}）`,
    filterHigh: (count) => `高风险 ≥65%（${count}）`,
    copyText: "复制文本",
    copied: "已复制",
    exportJson: "导出 JSON",
    minimapLabel: "缩略图",
    minimapAriaLabel: "文档风险分布缩略图",
    minimapSegTitle: (index, riskPct, tokens) =>
      `第 ${index} 句 · AI 风险 ${riskPct} · ${tokens} tok`,
    minimapSegAriaLabel: (index, riskPct) =>
      `跳至第 ${index} 句，AI 风险 ${riskPct}`,
  },
  inspector: {
    sectionLabel: "句段检视",
    title: "检视面板",
    pinnedTag: (index) => `已固定 #${index}`,
    clearPin: "取消固定",
    hoverTag: (index) => `悬停 #${index}`,
    emptyHint: "悬停正文句段或缩略图色块可查看详情，点击可固定当前句段。",
    proseSpans: "正文句段",
    highRiskCount: "高风险 ≥65%",
    previewingHint: (previewIdx, pinnedIdx) =>
      `正在预览 #${previewIdx}（已固定 #${pinnedIdx}）`,
    spanAiRisk: "句段 AI 风险",
    signalHeader: "信号",
    metricHeader: "指标",
    smoothedHeader: "平滑值",
    rawHeader: "原始值",
    smoothShortHeader: "平滑值",
    tokenHeadProb: "词元头概率",
    tokenHeadSubtitle: "ONNX token_logits 经 sigmoid 映射",
    tokensLabel: "词元数",
    rangeLabel: "字符区间",
    spanLabel: "句段序号",
    excerptLabel: "原文摘录",
    webgpuFootnote: (model) =>
      `${model} 通过 ONNX Runtime Web 完全在浏览器本地运行，整篇概率由正文词元对数几率均值经 sigmoid 聚合得到，并与逐句词元分数一致。`,
    serverFootnote: (model, metric) =>
      `${model} 的 ${metric} 驱动基于 FPR 校准的风险值（<40% = <p80，40–65% = p80–p95，≥65% = ≤5% FPR）。星号（*）表示当前主指标。`,
    lowSeparationBold: "区分度较低",
    lowSeparationTail: "（基准数据）。",
  },
  emptyGuide: {
    sectionLabel: "检测流程概览",
    inputTitle: "输入",
    inputWebgpu:
      "粘贴中文或英文学术正文，或拖放文本型 PDF、DOCX、Markdown、LaTeX、Typst 或 TXT 文件。",
    inputServer:
      "拖放 PDF、DOC、DOCX、Markdown、LaTeX、Typst 或 TXT 文件，或直接粘贴文本。",
    processTitle: "预处理与评分",
    processWebgpu:
      "在浏览器本地完成文本规范化，随后通过滑动窗口执行 ONNX 推理。",
    processServer:
      "自动清理参考文献、排版标记与模板内容后，执行本地滑动窗口评分。",
    inspectTitle: "结果检视",
    inspectWebgpu:
      "结合由词元评分聚合的整篇概率与缩略图、正文画布上的逐句分数进行定位与核查。",
    inspectServer: "通过缩略图快速跳转，固定句段以对比平滑值与原始校准指标。",
  },
  verdict: {
    likely_human: "倾向人类撰写",
    mixed_or_polished: "混合 / AI 润色",
    likely_ai: "倾向 AI 生成",
    low_separation: "区分度较低",
    insufficient_text: "文本过短",
  },
  level: {
    low: "低风险",
    medium: "临界 / 存疑",
    high: "高风险",
    neutral: "中性",
  },
  webgpu: {
    subtitle: "WebGPU 本地",
    fileNote:
      "通过 ONNX Runtime Web 在浏览器本地运行（支持 WebGPU 或 WASM 回退），模型权重将持久缓存至本机。支持文本型 PDF（不含 OCR）、DOCX、TXT、Markdown、LaTeX 与 Typst 文件。",
  },
};

export function getMessages(locale: Locale): DetectorMessages {
  return locale === "zh" ? ZH_MESSAGES : EN_MESSAGES;
}

export function formatModelSourceError(err: unknown, locale: Locale): string {
  if (!(err instanceof ModelSourceError)) {
    return err instanceof Error ? err.message : String(err);
  }
  if (locale === "en") {
    return err.message;
  }
  switch (err.code) {
    case "invalid_repo":
      return `无效的模型仓库名称“${err.value}”。请输入“org/repo”或完整地址（例如“${DEFAULT_HF_HOST}/org/repo”）。`;
    case "invalid_url":
      return `无效的模型地址“${err.value}”。请输入完整地址（例如“${DEFAULT_HF_HOST}/org/repo”或“${ALT_HF_HOST}/org/repo”）。`;
    case "unsupported_protocol":
      return `不支持的 URL 协议“${err.value}”，请使用 http:// 或 https://。`;
    case "missing_org_repo":
      return `模型地址“${err.value}”必须同时包含组织名与仓库名（例如“${DEFAULT_HF_HOST}/org/repo”）。`;
  }
}

export type WorkerMsgCode =
  | "loading_file"
  | "loading_cached_file"
  | "downloading_file"
  | "init_session"
  | "loading_config"
  | "webgpu_fallback"
  | "scoring_chunk"
  | "mapping_spans"
  | "placeholder_404"
  | "model_not_found"
  | "model_load_failed"
  | "zero_tokens"
  | "missing_session"
  | "missing_outputs"
  | "config_http_error"
  | "worker_crash";

export interface WorkerMsgParams {
  file?: string;
  name?: string;
  url?: string;
  device?: string;
  chunk?: number;
  total?: number;
  status?: number;
  detail?: string;
  keys?: string;
}

export function formatWorkerMessage(
  code: WorkerMsgCode,
  params: WorkerMsgParams | undefined,
  locale: Locale,
): string {
  const p = params ?? {};
  if (locale === "en") {
    switch (code) {
      case "loading_file":
        return `Loading ${p.file ?? ""}…`;
      case "loading_cached_file":
        return `Loading ${p.file ?? ""} from local cache…`;
      case "downloading_file":
        return `Downloading ${p.file ?? ""}…`;
      case "init_session":
        return `Initializing ${p.device ?? ""} ONNX session…`;
      case "loading_config":
        return `Loading config from ${p.name ?? ""}…`;
      case "webgpu_fallback":
        return "WebGPU unavailable for this model; switching to WASM SIMD…";
      case "scoring_chunk":
        return `Scoring chunk ${p.chunk ?? 0} / ${p.total ?? 0} (${p.device ?? ""})…`;
      case "mapping_spans":
        return "Mapping token scores to sentences…";
      case "placeholder_404":
        return (
          `Placeholder model repository "${p.url ?? ""}" is not uploaded yet (HTTP 404). ` +
          `Upload your exported ONNX bundle (model.onnx, tokenizer files, webgpu_config.json) ` +
          `to Hugging Face, then set ?model=<url> or edit the Model URL input above.`
        );
      case "model_not_found":
        return (
          `Model "${p.url ?? ""}" could not be loaded (404 / access denied). ` +
          `Verify the URL/mirror is reachable, public, and contains model.onnx, tokenizer files, and config.json. ` +
          `Details: ${p.detail ?? ""}`
        );
      case "model_load_failed":
        return `Failed to load WebGPU model "${p.url ?? ""}": ${p.detail ?? ""}`;
      case "zero_tokens":
        return "Tokenizer produced zero tokens for the input text.";
      case "missing_session":
        return "Loaded ONNX model does not expose an executable InferenceSession.";
      case "missing_outputs":
        return `ONNX model outputs must include "doc_logit" and "token_logits" (received: ${p.keys || "none"}).`;
      case "config_http_error":
        return `HTTP ${p.status ?? 0} while fetching webgpu_config.json`;
      case "worker_crash":
        return p.detail || "Inference worker crashed unexpectedly.";
    }
  }

  switch (code) {
    case "loading_file":
      return `正在加载 ${p.file ?? ""}…`;
    case "loading_cached_file":
      return `正在从本地缓存加载 ${p.file ?? ""}…`;
    case "downloading_file":
      return `正在下载 ${p.file ?? ""}…`;
    case "init_session":
      return `正在初始化 ${p.device ?? ""} ONNX 会话…`;
    case "loading_config":
      return `正在加载 ${p.name ?? ""} 的配置…`;
    case "webgpu_fallback":
      return "当前模型不支持 WebGPU，已自动切换为 WASM SIMD…";
    case "scoring_chunk":
      return `正在评分第 ${p.chunk ?? 0} / ${p.total ?? 0} 段（${p.device ?? ""}）…`;
    case "mapping_spans":
      return "正在将词元分数映射至句子…";
    case "placeholder_404":
      return (
        `占位模型仓库“${p.url ?? ""}”尚未上传（HTTP 404）。` +
        `请先上传导出的 ONNX 文件包（model.onnx、分词器文件、webgpu_config.json），` +
        `然后设置 ?model=<url> 或在上方修改模型地址。`
      );
    case "model_not_found":
      return (
        `无法加载模型“${p.url ?? ""}”（404 或无访问权限）。` +
        `请确认地址/镜像可访问、仓库公开，且包含 model.onnx、分词器文件与 config.json。` +
        `详情：${p.detail ?? ""}`
      );
    case "model_load_failed":
      return `加载 WebGPU 模型“${p.url ?? ""}”失败：${p.detail ?? ""}`;
    case "zero_tokens":
      return "分词结果为空，请检查输入文本。";
    case "missing_session":
      return "已加载的 ONNX 模型未暴露可执行的 InferenceSession。";
    case "missing_outputs":
      return `ONNX 模型输出必须包含“doc_logit”和“token_logits”（实际收到：${p.keys || "无"}）。`;
    case "config_http_error":
      return `获取 webgpu_config.json 失败（HTTP ${p.status ?? 0}）`;
    case "worker_crash":
      return p.detail
        ? `推理工作线程异常退出：${p.detail}`
        : "推理工作线程异常退出。";
  }
}

export type AdapterMsgCode =
  | "reading_file"
  | "normalizing_text"
  | "empty_input"
  | "empty_after_preprocess";

export function formatAdapterMessage(
  code: AdapterMsgCode,
  locale: Locale,
  filename?: string,
): string {
  if (locale === "en") {
    switch (code) {
      case "reading_file":
        return `Reading and normalizing ${filename ?? ""}…`;
      case "normalizing_text":
        return "Normalizing text…";
      case "empty_input":
        return "Input document is empty. Provide text or a non-empty file.";
      case "empty_after_preprocess":
        return "No readable prose remained after preprocessing. Try setting Preprocess to Off.";
    }
  }
  switch (code) {
    case "reading_file":
      return `正在读取并规范化 ${filename ?? ""}…`;
    case "normalizing_text":
      return "正在规范化文本…";
    case "empty_input":
      return "输入内容为空，请粘贴文本或上传非空文件。";
    case "empty_after_preprocess":
      return "预处理后没有剩余可读正文，请尝试将“预处理”切换为“关闭”。";
  }
}

export type PdfErrorCode =
  | "empty"
  | "invalid_header"
  | "password"
  | "corrupt"
  | "parse_failed"
  | "scanned_ocr"
  | "no_text";

export function formatPdfError(
  code: PdfErrorCode,
  filename: string,
  locale: Locale,
  detail?: string,
): string {
  if (locale === "en") {
    switch (code) {
      case "empty":
        return `Could not read "${filename}": the file is empty.`;
      case "invalid_header":
        return `Could not read "${filename}": the file is not a valid PDF (missing %PDF- header) and may be corrupt.`;
      case "password":
        return `Could not read "${filename}": password-protected or encrypted PDF files are not supported in browser mode. Please remove the password and try again.`;
      case "corrupt":
        return `Could not read "${filename}": the file appears to be a corrupt or invalid PDF.`;
      case "parse_failed":
        return `Could not read "${filename}": failed to parse PDF file (${detail ?? ""}).`;
      case "scanned_ocr":
        return `Could not read "${filename}": this PDF appears to be scanned/image-only (no extractable text layer). OCR is excluded; please upload a text-based PDF or another format.`;
      case "no_text":
        return `Could not read "${filename}": no extractable text found in this PDF (it may be empty or scanned/image-only). OCR is excluded; please upload a text-based PDF or another format.`;
    }
  }
  switch (code) {
    case "empty":
      return `无法读取“${filename}”：文件为空。`;
    case "invalid_header":
      return `无法读取“${filename}”：不是有效的 PDF 文件（缺少 %PDF- 文件头），文件可能已损坏。`;
    case "password":
      return `无法读取“${filename}”：浏览器模式暂不支持受密码保护或加密的 PDF 文件，请移除密码后重试。`;
    case "corrupt":
      return `无法读取“${filename}”：PDF 文件似乎已损坏或格式无效。`;
    case "parse_failed":
      return `无法读取“${filename}”：解析 PDF 失败（${detail ?? ""}）。`;
    case "scanned_ocr":
      return `无法读取“${filename}”：该 PDF 疑似扫描件或纯图片（无文本层）。浏览器模式不包含 OCR，请上传文本型 PDF 或其他格式文件。`;
    case "no_text":
      return `无法读取“${filename}”：未在 PDF 中提取到文本（可能为空文件或扫描件）。浏览器模式不包含 OCR，请上传文本型 PDF 或其他格式文件。`;
  }
}

export type DocxErrorCode =
  | "empty"
  | "password"
  | "legacy_doc"
  | "invalid_zip"
  | "corrupt"
  | "parse_failed"
  | "no_text";

export function formatDocxError(
  code: DocxErrorCode,
  filename: string,
  locale: Locale,
  detail?: string,
): string {
  if (locale === "en") {
    switch (code) {
      case "empty":
        return `Could not read "${filename}": the file is empty.`;
      case "password":
        return `Could not read "${filename}": password-protected or encrypted .docx files are not supported in browser mode. Please remove the password and try again.`;
      case "legacy_doc":
        return `Could not read "${filename}": legacy binary .doc (OLE2) files are not supported in browser mode. Please re-save it as a .docx file and upload again.`;
      case "invalid_zip":
        return `Could not read "${filename}": the file is not a valid .docx (ZIP) archive and may be corrupt.`;
      case "corrupt":
        return `Could not read "${filename}": the file appears to be a corrupt or invalid .docx archive.`;
      case "parse_failed":
        return `Could not read "${filename}": failed to parse .docx file (${detail ?? ""}).`;
      case "no_text":
        return `Could not read "${filename}": no extractable text found in the .docx file (it may be empty or contain only images).`;
    }
  }
  switch (code) {
    case "empty":
      return `无法读取“${filename}”：文件为空。`;
    case "password":
      return `无法读取“${filename}”：浏览器模式暂不支持受密码保护或加密的 .docx 文件，请移除密码后重试。`;
    case "legacy_doc":
      return `无法读取“${filename}”：浏览器模式不支持旧版二进制 .doc（OLE2）文件，请另存为 .docx 后重新上传。`;
    case "invalid_zip":
      return `无法读取“${filename}”：不是有效的 .docx（ZIP）文档，文件可能已损坏。`;
    case "corrupt":
      return `无法读取“${filename}”：.docx 文件似乎已损坏或格式无效。`;
    case "parse_failed":
      return `无法读取“${filename}”：解析 .docx 失败（${detail ?? ""}）。`;
    case "no_text":
      return `无法读取“${filename}”：未在 .docx 中提取到文本（可能为空文件或仅含图片）。`;
  }
}
