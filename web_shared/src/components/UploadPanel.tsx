import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import type {
  BaselineProfile,
  HealthResponse,
  MetricChoice,
  MetricKey,
  PreprocessMode,
  StreamErrorEvent,
  StreamProgressEvent,
} from "../types";
import { filterDisplayMetrics, formatFileSize, metricShortLabel } from "../heat";
import { EN_MESSAGES, type DetectorMessages, type Locale } from "../i18n";

const DEFAULT_ACCEPTED_EXTENSIONS = [
  ".pdf",
  ".doc",
  ".docx",
  ".md",
  ".markdown",
  ".tex",
  ".latex",
  ".typ",
  ".txt",
];

const SERVER_CHUNK_OPTIONS = [256, 320, 512, 768, 1024];
const SERVER_CONTEXT_OPTIONS = [64, 128, 256, 512];
const WEBGPU_CHUNK_OPTIONS = [256, 512, 1024, 1536, 2048];
const WEBGPU_OVERLAP_OPTIONS = [0, 64, 128, 256, 512];

interface UploadPanelProps {
  modeKind: "server" | "webgpu";
  acceptedExtensions?: readonly string[];
  fileNote?: string;
  modelState: HealthResponse["model_state"] | "connecting";
  isAnalyzing: boolean;
  hasResult: boolean;
  lastFilename?: string;
  isCollapsed: boolean;
  onToggleCollapse: () => void;
  statusStage: string;
  statusMessage: string;
  progress: StreamProgressEvent | null;
  error: StreamErrorEvent | null;
  onDismissError: () => void;
  onAnalyze: (payload: {
    file: File | null;
    text: string;
    mode: PreprocessMode;
    baseline: BaselineProfile;
    metric: MetricChoice;
    chunkTokens: number;
    contextTokens: number;
  }) => void;
  baseline: BaselineProfile;
  metric: MetricChoice;
  availableMetrics?: MetricKey[];
  onBaselineChange: (baseline: BaselineProfile) => void;
  onMetricChange: (metric: MetricChoice) => void;
  onCancel: () => void;
  messages?: DetectorMessages;
  locale?: Locale;
}

export function UploadPanel({
  modeKind,
  acceptedExtensions = DEFAULT_ACCEPTED_EXTENSIONS,
  fileNote,
  modelState,
  isAnalyzing,
  hasResult,
  lastFilename,
  isCollapsed,
  onToggleCollapse,
  statusStage,
  statusMessage,
  progress,
  error,
  onDismissError,
  onAnalyze,
  baseline,
  metric,
  availableMetrics,
  onBaselineChange,
  onMetricChange,
  onCancel,
  messages = EN_MESSAGES,
  locale = "en",
}: UploadPanelProps) {
  const t = messages.upload;
  const intlLocale = locale === "zh" ? "zh-CN" : "en-US";
  const acceptAttr = acceptedExtensions.join(",");
  const hasContrastMetrics = Boolean(
    availableMetrics?.some((k) => k.startsWith("delta_")),
  );
  const metricOptions = filterDisplayMetrics(availableMetrics, hasContrastMetrics);

  const [inputTab, setInputTab] = useState<"file" | "text">(
    modeKind === "webgpu" ? "text" : "file",
  );
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [pastedText, setPastedText] = useState("");
  const [mode, setMode] = useState<PreprocessMode>("auto");
  const [chunkTokens, setChunkTokens] = useState<number>(
    modeKind === "webgpu" ? 2048 : 320,
  );
  const [contextTokens, setContextTokens] = useState<number>(
    modeKind === "webgpu" ? 512 : 64,
  );
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const isSupportedFile = (file: File): boolean => {
    const lower = file.name.toLowerCase();
    return acceptedExtensions.some((ext) => lower.endsWith(ext));
  };

  const pickFile = (file: File | undefined) => {
    if (!file) return;
    if (!isSupportedFile(file)) {
      setLocalError(
        t.unsupportedFile(file.name, acceptedExtensions.join(", ")),
      );
      return;
    }
    setLocalError(null);
    onDismissError();
    setSelectedFile(file);
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    pickFile(e.target.files?.[0]);
    e.target.value = "";
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    pickFile(e.dataTransfer.files?.[0]);
  };

  const hasInput =
    inputTab === "file" ? selectedFile !== null : pastedText.trim().length > 0;
  const canSubmit = modelState === "ready" && hasInput && !isAnalyzing;

  const handleSubmit = () => {
    if (!canSubmit) return;
    setLocalError(null);
    onAnalyze({
      file: inputTab === "file" ? selectedFile : null,
      text: inputTab === "text" ? pastedText : "",
      mode,
      baseline,
      metric,
      chunkTokens,
      contextTokens,
    });
  };

  const displayedError = localError
    ? localError
    : error
      ? `${error.status > 0 ? `HTTP ${error.status}: ` : ""}${error.message}`
      : null;

  const activeProgress =
    progress && progress.stage === statusStage ? progress : null;

  const progressPct =
    activeProgress && activeProgress.total_chunks > 0
      ? Math.min(
          100,
          Math.round(
            (activeProgress.chunk / activeProgress.total_chunks) * 100,
          ),
        )
      : null;

  const showDeterminate =
    (statusStage === "scoring" || statusStage === "downloading") &&
    progressPct !== null &&
    progressPct > 0;

  const statusBadge =
    statusStage === "downloading" &&
    activeProgress &&
    activeProgress.total_chunks > 0
      ? `${progressPct}%`
      : statusStage === "scoring" &&
          activeProgress &&
          activeProgress.total_chunks > 0
        ? t.progressChunks(
            activeProgress.chunk,
            activeProgress.total_chunks,
            progressPct ?? 0,
          )
        : statusStage === "preprocessing"
          ? t.statusPreprocessing
          : statusStage === "downloading"
            ? t.statusDownloading
            : statusStage === "loading"
              ? t.statusInitializing
              : statusStage === "scoring"
                ? t.statusScoring
                : statusStage === "analyzing"
                  ? t.statusFinalizing
                  : t.statusPreparing;

  if (hasResult && isCollapsed && !isAnalyzing) {
    return (
      <section className="upload-collapsed" aria-label={t.documentInputLabel}>
        <div className="upload-collapsed__info">
          <span className="upload-collapsed__dot" aria-hidden="true" />
          <span className="upload-collapsed__label">
            {t.reportLabel}{" "}
            <strong className="upload-collapsed__name">
              {lastFilename || t.defaultDocName}
            </strong>
          </span>
        </div>
        <button
          type="button"
          className="btn btn--secondary btn--sm"
          onClick={onToggleCollapse}
        >
          {t.newDocument}
        </button>
      </section>
    );
  }

  return (
    <section className="upload-panel" aria-label={t.sectionLabel}>
      <div className="upload-panel__head">
        <div className="segmented" role="tablist" aria-label={t.inputMethodLabel}>
          <button
            type="button"
            role="tab"
            aria-selected={inputTab === "file"}
            className={`segmented__btn ${inputTab === "file" ? "is-active" : ""}`}
            onClick={() => {
              setInputTab("file");
              setLocalError(null);
            }}
            disabled={isAnalyzing}
          >
            {t.tabFile}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={inputTab === "text"}
            className={`segmented__btn ${inputTab === "text" ? "is-active" : ""}`}
            onClick={() => {
              setInputTab("text");
              setLocalError(null);
            }}
            disabled={isAnalyzing}
          >
            {t.tabText}
          </button>
        </div>

        {hasResult && !isAnalyzing && (
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={onToggleCollapse}
          >
            {t.collapse}
          </button>
        )}
      </div>

      {displayedError && (
        <div className="alert alert--error" role="alert" aria-live="polite">
          <div className="alert__body">
            <svg
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <circle cx="12" cy="12" r="10" />
              <line x1="12" y1="8" x2="12" y2="12" />
              <line x1="12" y1="16" x2="12.01" y2="16" />
            </svg>
            <span>{displayedError}</span>
          </div>
          <button
            type="button"
            className="alert__close"
            aria-label={messages.alerts.dismissError}
            onClick={() => {
              setLocalError(null);
              onDismissError();
            }}
          >
            ×
          </button>
        </div>
      )}

      {inputTab === "file" ? (
        <div className="upload-panel__input-area">
          <div
            className={`dropzone ${isDragging ? "is-dragging" : ""} ${selectedFile ? "has-file" : ""} ${isAnalyzing ? "is-disabled" : ""}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => {
              if (!isAnalyzing) fileInputRef.current?.click();
            }}
            role="button"
            tabIndex={0}
            aria-label={t.dropzoneAriaLabel}
            onKeyDown={(e) => {
              if (isAnalyzing) return;
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept={acceptAttr}
              className="sr-only"
              onChange={handleFileChange}
              disabled={isAnalyzing}
            />

            {selectedFile ? (
              <div className="file-row" onClick={(e) => e.stopPropagation()}>
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                  className="file-row__icon"
                >
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <polyline points="14 2 14 8 20 8" />
                </svg>
                <div className="file-row__meta">
                  <span className="file-row__name">{selectedFile.name}</span>
                  <span className="file-row__size mono">
                    {formatFileSize(selectedFile.size)}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  onClick={() => setSelectedFile(null)}
                  disabled={isAnalyzing}
                >
                  {t.clear}
                </button>
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isAnalyzing}
                >
                  {t.replace}
                </button>
              </div>
            ) : (
              <div className="dropzone__empty">
                <svg
                  width="18"
                  height="18"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                  className="dropzone__icon"
                >
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
                <div className="dropzone__copy">
                  <span className="dropzone__prompt">
                    {t.dropPromptPrefix} <strong>{t.dropPromptStrong}</strong>
                  </span>
                  <span className="dropzone__exts mono">
                    {acceptedExtensions.join(" ")}
                  </span>
                </div>
              </div>
            )}
          </div>
          {fileNote && <p className="upload-panel__note">{fileNote}</p>}
        </div>
      ) : (
        <div className="upload-panel__input-area">
          <label htmlFor="paste-input" className="sr-only">
            {t.documentTextLabel}
          </label>
          <textarea
            id="paste-input"
            name="document_text"
            className="paste-area"
            placeholder={t.pastePlaceholder}
            value={pastedText}
            onChange={(e) => setPastedText(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                handleSubmit();
              }
            }}
            disabled={isAnalyzing}
            rows={6}
          />
          <div className="paste-area__footer">
            <span className="upload-panel__note">
              {modeKind === "webgpu" ? "" : t.pasteNote}
            </span>
            <span className="mono paste-area__count">
              {t.charCount(pastedText.length.toLocaleString(intlLocale))}
            </span>
          </div>
        </div>
      )}

      <div className="upload-panel__controls">
        <div className="control-group">
          <label htmlFor="preprocess-mode" className="control-label">
            {t.preprocessLabel}
          </label>
          <select
            id="preprocess-mode"
            className="control-select"
            value={mode}
            onChange={(e) => setMode(e.target.value as PreprocessMode)}
            disabled={isAnalyzing}
          >
            <option value="auto">{t.preprocessAuto}</option>
            <option value="paper">{t.preprocessPaper}</option>
            <option value="essay">{t.preprocessEssay}</option>
            <option value="off">{t.preprocessOff}</option>
          </select>
        </div>

        {modeKind === "server" && (
          <>
            <div className="control-group">
              <label htmlFor="baseline-profile" className="control-label">
                {t.baselineLabel}
              </label>
              <select
                id="baseline-profile"
                className="control-select"
                value={baseline}
                onChange={(e) =>
                  onBaselineChange(e.target.value as BaselineProfile)
                }
                disabled={isAnalyzing}
              >
                <option value="general">{t.baselineGeneral}</option>
                <option value="paper">{t.baselinePaper}</option>
              </select>
            </div>

            <div className="control-group">
              <label htmlFor="metric-choice" className="control-label">
                {t.metricLabel}
              </label>
              <select
                id="metric-choice"
                className="control-select"
                value={metric}
                onChange={(e) => onMetricChange(e.target.value as MetricChoice)}
                disabled={isAnalyzing}
              >
                <option value="auto">{t.metricAuto}</option>
                {metricOptions.map((key) => (
                  <option key={key} value={key}>
                    {metricShortLabel(key)}
                  </option>
                ))}
              </select>
            </div>
          </>
        )}

        <div className="control-group">
          <label
            htmlFor="chunk-size"
            className="control-label"
            title={modeKind === "webgpu" ? t.chunkWebgpuTooltip : undefined}
          >
            {t.chunkLabel}
          </label>
          <select
            id="chunk-size"
            className="control-select mono"
            value={chunkTokens}
            onChange={(e) => {
              const nextChunk = Number(e.target.value);
              setChunkTokens(nextChunk);
              if (modeKind === "webgpu" && nextChunk <= contextTokens) {
                const maxOverlap = Math.floor(nextChunk / 2);
                const clamped =
                  [...WEBGPU_OVERLAP_OPTIONS]
                    .reverse()
                    .find((v) => v <= maxOverlap) ?? 0;
                setContextTokens(clamped);
              }
            }}
            disabled={isAnalyzing}
          >
            {(modeKind === "webgpu"
              ? WEBGPU_CHUNK_OPTIONS
              : SERVER_CHUNK_OPTIONS
            ).map((v) => (
              <option key={v} value={v}>
                {v} tok
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label
            htmlFor="context-prefix"
            className="control-label"
            title={modeKind === "webgpu" ? t.overlapWebgpuTooltip : undefined}
          >
            {modeKind === "webgpu" ? t.overlapLabel : t.contextLabel}
          </label>
          <select
            id="context-prefix"
            className="control-select mono"
            value={contextTokens}
            onChange={(e) => setContextTokens(Number(e.target.value))}
            disabled={isAnalyzing}
          >
            {(modeKind === "webgpu"
              ? WEBGPU_OVERLAP_OPTIONS
              : SERVER_CONTEXT_OPTIONS
            ).map((v) => (
              <option
                key={v}
                value={v}
                disabled={modeKind === "webgpu" && v >= chunkTokens}
              >
                {v} tok
              </option>
            ))}
          </select>
        </div>

        <div className="upload-panel__actions">
          {isAnalyzing ? (
            <button
              type="button"
              className="btn btn--secondary"
              onClick={onCancel}
            >
              {t.cancel}
            </button>
          ) : (
            <button
              type="button"
              className="btn btn--primary"
              disabled={!canSubmit}
              onClick={handleSubmit}
              title={
                modelState === "unavailable"
                  ? t.btnTitleUnavailable
                  : modelState !== "ready"
                    ? t.btnTitleWaiting
                    : undefined
              }
            >
              {modelState === "loading"
                ? t.btnModelLoading
                : modelState === "connecting"
                  ? t.btnConnecting
                  : modelState === "unavailable"
                    ? t.btnUnavailable
                    : modelState === "error"
                      ? t.btnModelError
                      : t.btnAnalyze}
            </button>
          )}
        </div>
      </div>

      {isAnalyzing && (
        <div className="progress-box" aria-live="polite">
          <div className="progress-box__row">
            <span className="progress-box__stage">
              <span className="spinner" aria-hidden="true" />
              {statusMessage ||
                (statusStage === "scoring" ? t.statusScoring : t.statusPreprocessing)}
            </span>
            <span className="mono progress-box__count">{statusBadge}</span>
          </div>
          <div className="progress-track">
            <div
              className={`progress-fill ${!showDeterminate ? "is-indeterminate" : ""}`}
              style={showDeterminate ? { width: `${progressPct}%` } : undefined}
            />
          </div>
        </div>
      )}
    </section>
  );
}
