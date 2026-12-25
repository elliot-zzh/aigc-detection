import { useRef, useState } from "react";
import type { DragEvent, ChangeEvent } from "react";
import type {
  BaselineProfile,
  HealthResponse,
  MetricChoice,
  MetricKey,
  PreprocessMode,
  StreamErrorEvent,
  StreamProgressEvent,
} from "../types";
import { SINGLE_METRIC_KEYS, formatFileSize, metricShortLabel } from "../heat";

const ACCEPTED_EXTENSIONS = [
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
const ACCEPT_ATTR = ACCEPTED_EXTENSIONS.join(",");

interface UploadPanelProps {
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
}

function isSupportedFile(file: File): boolean {
  const lower = file.name.toLowerCase();
  return ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

export function UploadPanel({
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
}: UploadPanelProps) {
  const metricOptions =
    availableMetrics && availableMetrics.length > 0
      ? availableMetrics
      : SINGLE_METRIC_KEYS;
  const [inputTab, setInputTab] = useState<"file" | "text">("file");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [pastedText, setPastedText] = useState("");
  const [mode, setMode] = useState<PreprocessMode>("auto");
  const [chunkTokens, setChunkTokens] = useState<number>(320);
  const [contextTokens, setContextTokens] = useState<number>(64);
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const pickFile = (file: File | undefined) => {
    if (!file) return;
    if (!isSupportedFile(file)) {
      setLocalError(
        `Unsupported file type: "${file.name}". Please choose PDF, DOC, DOCX, Markdown, LaTeX, Typst, or TXT.`,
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
    const file = e.dataTransfer.files?.[0];
    pickFile(file);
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

  const progressPct =
    progress && progress.total_chunks > 0
      ? Math.min(100, Math.round((progress.chunk / progress.total_chunks) * 100))
      : null;

  const showDeterminate = statusStage === "scoring" && progressPct !== null;
  const statusBadge =
    statusStage === "scoring" && progress && progress.total_chunks > 0
      ? `${progress.chunk} / ${progress.total_chunks} chunks (${progressPct}%)`
      : statusStage === "preprocessing"
        ? "Preprocessing…"
        : statusStage === "scoring"
          ? "Scoring…"
          : statusStage === "analyzing"
            ? "Finalizing…"
            : "Preparing…";

  if (hasResult && isCollapsed && !isAnalyzing) {
    return (
      <section className="upload-collapsed card" aria-label="Document input">
        <div className="upload-collapsed__info">
          <span className="upload-collapsed__dot" aria-hidden="true" />
          <span className="upload-collapsed__label">
            Showing report for{" "}
            <strong className="upload-collapsed__name">
              {lastFilename || "document"}
            </strong>
          </span>
        </div>
        <button
          type="button"
          className="btn btn--secondary"
          onClick={onToggleCollapse}
        >
          <svg
            width="15"
            height="15"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <path d="M12 5v14M5 12h14" />
          </svg>
          New Document / Re-analyze
        </button>
      </section>
    );
  }

  return (
    <section className="upload-panel card" aria-label="Upload or paste document">
      <div className="upload-panel__head">
        <div className="segmented" role="tablist" aria-label="Input method">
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
            Upload File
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
            Paste Text
          </button>
        </div>

        {hasResult && !isAnalyzing && (
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={onToggleCollapse}
          >
            Hide Panel
          </button>
        )}
      </div>

      {displayedError && (
        <div className="alert alert--error" role="alert">
          <div className="alert__body">
            <svg
              width="16"
              height="16"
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
            aria-label="Dismiss error"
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
              accept={ACCEPT_ATTR}
              className="sr-only"
              onChange={handleFileChange}
              disabled={isAnalyzing}
            />

            {selectedFile ? (
              <div
                className="file-chip"
                onClick={(e) => e.stopPropagation()}
              >
                <div className="file-chip__icon" aria-hidden="true">
                  <svg
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                    <polyline points="14 2 14 8 20 8" />
                  </svg>
                </div>
                <div className="file-chip__meta">
                  <div className="file-chip__name">{selectedFile.name}</div>
                  <div className="file-chip__size">
                    {formatFileSize(selectedFile.size)}
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  onClick={() => setSelectedFile(null)}
                  disabled={isAnalyzing}
                >
                  Clear
                </button>
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isAnalyzing}
                >
                  Replace
                </button>
              </div>
            ) : (
              <div className="dropzone__empty">
                <div className="dropzone__icon" aria-hidden="true">
                  <svg
                    width="22"
                    height="22"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.75"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  >
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                    <polyline points="17 8 12 3 7 8" />
                    <line x1="12" y1="3" x2="12" y2="15" />
                  </svg>
                </div>
                <p className="dropzone__prompt">
                  Drop a document here, or <span>click to browse</span>
                </p>
                <p className="dropzone__exts">
                  .pdf · .doc · .docx · .md · .tex · .typ · .txt
                </p>
              </div>
            )}
          </div>
          <p className="upload-panel__note">
            Supports text-based PDF, DOC/DOCX, Markdown, LaTeX, Typst, and TXT.
            Image-only scanned PDFs (requiring OCR) are excluded.
          </p>
        </div>
      ) : (
        <div className="upload-panel__input-area">
          <textarea
            className="paste-area"
            placeholder="Paste Chinese or English academic prose here (Ctrl/Cmd + Enter to analyze)…"
            value={pastedText}
            onChange={(e) => setPastedText(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                e.preventDefault();
                handleSubmit();
              }
            }}
            disabled={isAnalyzing}
            rows={7}
          />
          <div className="paste-area__footer">
            <span className="upload-panel__note">
              Supports plain prose, Markdown, LaTeX, or Typst snippets.
            </span>
            <span className="mono paste-area__count">
              {pastedText.length.toLocaleString("en-US")} chars
            </span>
          </div>
        </div>
      )}

      <div className="upload-panel__controls">
        <div className="control-group">
          <label htmlFor="preprocess-mode" className="control-label">
            Preprocess
          </label>
          <select
            id="preprocess-mode"
            className="control-select"
            value={mode}
            onChange={(e) => setMode(e.target.value as PreprocessMode)}
            disabled={isAnalyzing}
          >
            <option value="auto">Auto</option>
            <option value="paper">Paper</option>
            <option value="essay">Essay</option>
            <option value="off">Off</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="baseline-profile" className="control-label">
            Baseline
          </label>
          <select
            id="baseline-profile"
            className="control-select"
            value={baseline}
            onChange={(e) => onBaselineChange(e.target.value as BaselineProfile)}
            disabled={isAnalyzing}
          >
            <option value="general">General</option>
            <option value="paper">Paper</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="metric-choice" className="control-label">
            Metric
          </label>
          <select
            id="metric-choice"
            className="control-select"
            value={metric}
            onChange={(e) => onMetricChange(e.target.value as MetricChoice)}
            disabled={isAnalyzing}
          >
            <option value="auto">Auto</option>
            {metricOptions.map((key) => (
              <option key={key} value={key}>
                {metricShortLabel(key)}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="chunk-size" className="control-label">
            Chunk Tokens
          </label>
          <select
            id="chunk-size"
            className="control-select mono"
            value={chunkTokens}
            onChange={(e) => setChunkTokens(Number(e.target.value))}
            disabled={isAnalyzing}
          >
            <option value={256}>256</option>
            <option value={320}>320 (default)</option>
            <option value={512}>512</option>
            <option value={768}>768</option>
            <option value={1024}>1024</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="context-prefix" className="control-label">
            Context Prefix
          </label>
          <select
            id="context-prefix"
            className="control-select mono"
            value={contextTokens}
            onChange={(e) => setContextTokens(Number(e.target.value))}
            disabled={isAnalyzing}
          >
            <option value={64}>64 (default)</option>
            <option value={128}>128</option>
            <option value={256}>256</option>
            <option value={512}>512</option>
          </select>
        </div>

        <div className="upload-panel__actions">
          {isAnalyzing ? (
            <button
              type="button"
              className="btn btn--secondary"
              onClick={onCancel}
            >
              Cancel
            </button>
          ) : (
            <button
              type="button"
              className="btn btn--primary"
              disabled={!canSubmit}
              onClick={handleSubmit}
              title={
                modelState === "unavailable"
                  ? "No local detection model is available"
                  : modelState !== "ready"
                    ? "Waiting for detection model to be ready"
                    : undefined
              }
            >
              {modelState === "loading"
                ? "Model Loading…"
                : modelState === "connecting"
                  ? "Connecting…"
                  : modelState === "unavailable"
                    ? "Not Available"
                    : modelState === "error"
                      ? "Model Unavailable"
                      : "Analyze Document"}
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
                (statusStage === "scoring" ? "Scoring…" : "Preprocessing…")}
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
