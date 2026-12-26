import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { DetectorAdapter } from "./adapter";
import { formatFileSize, recomputeAnalysis, shortModelName } from "./heat";
import type {
  AnalyzeResponse,
  BaselineProfile,
  HealthResponse,
  MetricChoice,
  PreprocessMode,
  StreamErrorEvent,
  StreamProgressEvent,
} from "./types";
import { UploadPanel } from "./components/UploadPanel";
import { SummaryBar } from "./components/SummaryBar";
import { HeatmapView } from "./components/HeatmapView";
import { SpanInspector } from "./components/SpanInspector";

interface DetectorAppProps {
  adapter: DetectorAdapter;
}

export function DetectorApp({ adapter }: DetectorAppProps) {
  const [, setConfigTick] = useState(0);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthReachable, setHealthReachable] = useState(true);
  const [modelSwitchError, setModelSwitchError] = useState<string | null>(null);

  const [repoDraft, setRepoDraft] = useState(
    adapter.webgpu?.modelRepo ?? "",
  );

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [statusStage, setStatusStage] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const [progress, setProgress] = useState<StreamProgressEvent | null>(null);
  const [error, setError] = useState<StreamErrorEvent | null>(null);
  const [rawResult, setRawResult] = useState<AnalyzeResponse | null>(null);
  const [baseline, setBaseline] = useState<BaselineProfile>("paper");
  const [metricChoice, setMetricChoice] = useState<MetricChoice>("auto");
  const [isUploadCollapsed, setIsUploadCollapsed] = useState(false);

  const result = useMemo(
    () =>
      rawResult ? recomputeAnalysis(rawResult, baseline, metricChoice) : null,
    [rawResult, baseline, metricChoice],
  );

  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [pinnedIndex, setPinnedIndex] = useState<number | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (!adapter.subscribe) return undefined;
    return adapter.subscribe(() => {
      setConfigTick((n) => n + 1);
      if (adapter.webgpu) {
        setRepoDraft(adapter.webgpu.modelRepo);
      }
    });
  }, [adapter]);

  const pollHealth = useCallback(
    async (signal?: AbortSignal) => {
      try {
        const data = await adapter.getHealth(signal);
        setHealth(data);
        setHealthReachable(true);
        return data;
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return null;
        setHealthReachable(false);
        return null;
      }
    },
    [adapter],
  );

  useEffect(() => {
    let active = true;
    const controller = new AbortController();

    const loop = async () => {
      const data = await pollHealth(controller.signal);
      if (!active) return;
      // WebGPU mode doesn't need continuous polling once ready.
      if (adapter.mode === "webgpu" && data && data.model_state !== "loading") {
        return;
      }
      const nextDelay =
        data?.model_state === "loading" ? 1500 : data ? 30000 : 3000;
      pollTimerRef.current = window.setTimeout(loop, nextDelay);
    };

    loop();

    return () => {
      active = false;
      controller.abort();
      if (pollTimerRef.current !== null) window.clearTimeout(pollTimerRef.current);
    };
  }, [adapter.mode, pollHealth]);

  const handleSelectModel = useCallback(
    async (modelId: string) => {
      if (
        !adapter.selectModel ||
        !health ||
        isAnalyzing ||
        health.model_state === "loading"
      ) {
        return;
      }
      if (health.model_id === modelId && health.model_state === "ready") return;
      const target = health.models.find((m) => m.id === modelId);
      if (!target || !target.available) return;

      setModelSwitchError(null);
      setMetricChoice("auto");
      try {
        const updated = await adapter.selectModel(modelId);
        setHealth(updated);
        if (updated.model_state === "loading") {
          if (pollTimerRef.current !== null) {
            window.clearTimeout(pollTimerRef.current);
          }
          const pollSoon = async () => {
            const next = await pollHealth();
            if (next && next.model_state === "loading") {
              pollTimerRef.current = window.setTimeout(pollSoon, 1500);
            } else {
              pollTimerRef.current = window.setTimeout(pollSoon, 30000);
            }
          };
          pollTimerRef.current = window.setTimeout(pollSoon, 1500);
        }
      } catch (err) {
        setModelSwitchError(
          err instanceof Error ? err.message : "Failed to switch model.",
        );
      }
    },
    [adapter, health, isAnalyzing, pollHealth],
  );

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const activeModelMetrics = useMemo(() => {
    if (!health || !health.model_id) return undefined;
    const opt = health.models.find((m) => m.id === health.model_id);
    return opt?.available_metrics;
  }, [health]);

  const modelState: HealthResponse["model_state"] | "connecting" = !health
    ? "connecting"
    : health.model_state;

  const handleAnalyze = useCallback(
    async ({
      file,
      text,
      mode,
      baseline: reqBaseline,
      metric: reqMetric,
      chunkTokens,
      contextTokens,
    }: {
      file: File | null;
      text: string;
      mode: PreprocessMode;
      baseline: BaselineProfile;
      metric: MetricChoice;
      chunkTokens: number;
      contextTokens: number;
    }) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setError(null);
      setIsAnalyzing(true);
      setStatusStage("preprocessing");
      setStatusMessage(
        file ? `Preprocessing ${file.name}…` : "Preprocessing document…",
      );
      setProgress(null);

      await adapter.analyze(
        {
          file,
          text,
          mode,
          baseline: reqBaseline,
          metric: reqMetric,
          chunkTokens,
          contextTokens,
        },
        {
          onStatus: (ev) => {
            setStatusStage(ev.stage);
            setStatusMessage(ev.message || ev.stage);
            setProgress((prev) =>
              ev.stage === "preprocessing" ||
              ev.stage === "loading" ||
              ev.stage === "analyzing"
                ? null
                : prev && prev.stage === ev.stage
                  ? prev
                  : null,
            );
          },
          onProgress: (ev) => {
            setProgress(ev);
            if (ev.stage === "downloading") {
              setStatusStage("downloading");
            } else {
              setStatusStage("scoring");
              setStatusMessage((prev) =>
                !prev ||
                /^uploading|^preprocessing|^download|^loading|^initializing/i.test(
                  prev,
                )
                  ? "Scoring…"
                  : prev,
              );
            }
          },
          onResult: (data) => {
            setRawResult(data);
            setIsAnalyzing(false);
            setStatusStage("");
            setStatusMessage("");
            setProgress(null);
            setHoveredIndex(null);
            setPinnedIndex(null);
            setIsUploadCollapsed(true);
            void pollHealth();
          },
          onError: (err) => {
            setError(err);
            setIsAnalyzing(false);
            setStatusStage("");
            setStatusMessage("");
            setProgress(null);
            setIsUploadCollapsed(false);
            void pollHealth();
          },
        },
        controller.signal,
      );

      if (abortRef.current === controller) {
        abortRef.current = null;
        if (controller.signal.aborted) {
          setIsAnalyzing(false);
          setStatusStage("");
          setStatusMessage("");
          setProgress(null);
        }
      }
    },
    [adapter, pollHealth],
  );

  const handleCancel = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsAnalyzing(false);
    setStatusStage("");
    setStatusMessage("");
    setProgress(null);
  }, []);

  const handleApplyRepo = useCallback(() => {
    if (!adapter.webgpu) return;
    const trimmed = repoDraft.trim() || adapter.webgpu.defaultModelRepo;
    try {
      adapter.webgpu.setModelRepo(trimmed);
      setRepoDraft(adapter.webgpu.modelRepo);
      setError(null);
      void pollHealth();
    } catch (err) {
      setError({
        status: 400,
        message: err instanceof Error ? err.message : "Invalid model URL.",
      });
    }
  }, [adapter, pollHealth, repoDraft]);

  const handleResetRepo = useCallback(() => {
    if (!adapter.webgpu) return;
    adapter.webgpu.setModelRepo(adapter.webgpu.defaultModelRepo);
    setRepoDraft(adapter.webgpu.defaultModelRepo);
    setError(null);
    void pollHealth();
  }, [adapter, pollHealth]);

  const spanMap = useMemo(() => {
    const map = new Map<number, AnalyzeResponse["spans"][number]>();
    if (result) {
      for (const s of result.spans) {
        if (!s.is_break) map.set(s.index, s);
      }
    }
    return map;
  }, [result]);

  const totalProseSpans = spanMap.size;
  const highRiskCount = useMemo(() => {
    let count = 0;
    for (const s of spanMap.values()) {
      if (s.ai_prob !== null && s.ai_prob >= 0.65) count += 1;
    }
    return count;
  }, [spanMap]);

  const hoveredSpan =
    hoveredIndex !== null ? (spanMap.get(hoveredIndex) ?? null) : null;
  const pinnedSpan =
    pinnedIndex !== null ? (spanMap.get(pinnedIndex) ?? null) : null;
  const activeSpan = hoveredSpan ?? pinnedSpan;
  const isPinnedActive =
    activeSpan !== null &&
    pinnedSpan !== null &&
    activeSpan.index === pinnedSpan.index;

  const handleTogglePinSpan = useCallback((index: number) => {
    setPinnedIndex((prev) => (prev === index ? null : index));
  }, []);

  const handlePinAndFocusSpan = useCallback((index: number) => {
    setPinnedIndex(index);
  }, []);

  const webgpu = adapter.webgpu;
  const isPlaceholderRepo = Boolean(
    webgpu &&
      (webgpu.modelRepo.startsWith("YOUR_HF_ORG/") ||
        webgpu.modelRepo.includes("/YOUR_HF_ORG/")),
  );

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>

      <header className="topbar">
        <div className="topbar__inner">
          <div className="brand">
            <div className="brand__mark" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 20 20" fill="none">
                <rect x="2" y="3" width="16" height="2.6" fill="currentColor" opacity="0.28" />
                <rect x="2" y="8.7" width="10" height="2.6" fill="#d98422" />
                <rect x="13" y="8.7" width="5" height="2.6" fill="#b42318" />
                <rect x="2" y="14.4" width="16" height="2.6" fill="currentColor" opacity="0.2" />
              </svg>
            </div>
            <h1 className="brand__title" translate="no">
              AIGC Detect
            </h1>
            <span className="brand__mode">{adapter.appSubtitle}</span>
          </div>

          <div className="topbar__right">
            {adapter.mode === "server" &&
              health &&
              health.models &&
              health.models.length > 1 && (
                <div
                  className="segmented segmented--sm"
                  role="group"
                  aria-label="Detection model"
                >
                  {health.models.map((m) => {
                    const isActive = health.model_id === m.id;
                    const isDisabled =
                      !m.available || isAnalyzing || modelState === "loading";
                    const title = !m.available
                      ? `Not available: ${m.unavailable_reason || "Not found locally"}`
                      : isAnalyzing
                        ? "Wait for current analysis to finish before switching"
                        : modelState === "loading"
                          ? "Model is currently loading"
                          : `${m.name} (${m.primary_metric.toUpperCase()} primary)`;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        className={[
                          "segmented__btn",
                          isActive ? "is-active" : "",
                          !m.available ? "is-unavailable" : "",
                        ]
                          .filter(Boolean)
                          .join(" ")}
                        disabled={isDisabled}
                        onClick={() => handleSelectModel(m.id)}
                        title={title}
                        aria-pressed={isActive}
                      >
                        {m.short_name || shortModelName(m.name)}
                      </button>
                    );
                  })}
                </div>
              )}

            {webgpu && (
              <span className="runtime-tag mono" translate="no">
                {webgpu.backendKind === "webgpu"
                  ? "WebGPU"
                  : webgpu.backendKind === "wasm"
                    ? "WASM SIMD"
                    : "Detecting…"}
              </span>
            )}

            <div
              className={`status-indicator status-indicator--${!healthReachable ? "error" : modelState}`}
              title={
                health?.error ||
                (health?.model ? `Model: ${health.model}` : undefined)
              }
              aria-live="polite"
            >
              <span className="status-indicator__dot" aria-hidden="true" />
              {!healthReachable ? (
                <span>Unreachable</span>
              ) : modelState === "ready" && health && health.model ? (
                <span>
                  Ready ·{" "}
                  <span className="mono">
                    {health.models.find((m) => m.id === health.model_id)
                      ?.short_name || shortModelName(health.model)}
                  </span>
                  {health.device && adapter.mode === "server" ? (
                    <span className="status-indicator__device mono">
                      {" "}
                      ({health.device})
                    </span>
                  ) : null}
                </span>
              ) : modelState === "unavailable" ? (
                <span>Unavailable</span>
              ) : modelState === "error" ? (
                <span>Error</span>
              ) : modelState === "loading" ? (
                <span>Loading…</span>
              ) : (
                <span>Connecting…</span>
              )}
            </div>
          </div>
        </div>

        {webgpu && (
          <div className="repo-bar" role="region" aria-label="WebGPU model configuration">
            <div className="repo-bar__inner">
              <div className="repo-bar__field">
                <label htmlFor="hf-model-repo" className="repo-bar__label">
                  Model URL
                </label>
                <input
                  id="hf-model-repo"
                  name="hf_model_repo"
                  type="text"
                  className="repo-bar__input mono"
                  value={repoDraft}
                  onChange={(e) => setRepoDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      handleApplyRepo();
                    }
                  }}
                  placeholder="https://huggingface.co/org/repo (or mirror URL)…"
                  spellCheck={false}
                  autoComplete="off"
                  disabled={isAnalyzing}
                />
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={handleApplyRepo}
                  disabled={isAnalyzing || repoDraft.trim() === webgpu.modelRepo}
                >
                  Apply
                </button>
                {webgpu.modelRepo !== webgpu.defaultModelRepo && (
                  <button
                    type="button"
                    className="btn btn--ghost btn--sm"
                    onClick={handleResetRepo}
                    disabled={isAnalyzing}
                  >
                    Reset
                  </button>
                )}
              </div>

              {webgpu.cacheInfo?.cached && (
                <div className="repo-bar__cache-group">
                  <span
                    className="repo-bar__cache mono"
                    title={`Stored locally via ${webgpu.cacheInfo.backend.toUpperCase()} (${webgpu.cacheInfo.fileCount} files)`}
                  >
                    Cached ({formatFileSize(webgpu.cacheInfo.totalBytes)})
                  </span>
                  {webgpu.clearCache && (
                    <button
                      type="button"
                      className="btn btn--ghost btn--sm"
                      onClick={() => void webgpu.clearCache?.()}
                      disabled={isAnalyzing}
                    >
                      Clear cache
                    </button>
                  )}
                </div>
              )}

              <label
                className="repo-bar__toggle"
                title={webgpu.defaultPromptPrefix}
              >
                <input
                  type="checkbox"
                  checked={webgpu.promptEnabled}
                  onChange={(e) => webgpu.setPromptEnabled(e.target.checked)}
                  disabled={isAnalyzing}
                />
                <span>Paper prompt prefix</span>
              </label>

              {isPlaceholderRepo && (
                <span className="repo-bar__warn">
                  Placeholder repo — set <code className="mono">?model=org/repo</code> or edit above after upload
                </span>
              )}
            </div>
          </div>
        )}
      </header>

      <main id="main-content" className="main">
        {health?.model_state === "error" && health.error && (
          <div className="alert alert--error" role="alert">
            <div className="alert__body">
              <strong>Model load failed:</strong> {health.error}
            </div>
          </div>
        )}

        {health?.model_state === "unavailable" && (
          <div className="alert alert--error" role="alert">
            <div className="alert__body">
              <strong>No models available:</strong>{" "}
              {health.error || "No supported local detection models found."}
            </div>
          </div>
        )}

        {modelSwitchError && (
          <div className="alert alert--error" role="alert">
            <div className="alert__body">
              <strong>Model switch failed:</strong> {modelSwitchError}
            </div>
            <button
              type="button"
              className="alert__close"
              aria-label="Dismiss error"
              onClick={() => setModelSwitchError(null)}
            >
              ×
            </button>
          </div>
        )}

        <UploadPanel
          modeKind={adapter.mode}
          acceptedExtensions={adapter.acceptedExtensions}
          fileNote={adapter.fileNote}
          modelState={healthReachable ? modelState : "connecting"}
          isAnalyzing={isAnalyzing}
          hasResult={result !== null}
          lastFilename={result?.document.filename}
          isCollapsed={isUploadCollapsed}
          onToggleCollapse={() => setIsUploadCollapsed((prev) => !prev)}
          statusStage={statusStage}
          statusMessage={statusMessage}
          progress={progress}
          error={error}
          onDismissError={() => setError(null)}
          onAnalyze={handleAnalyze}
          baseline={baseline}
          metric={metricChoice}
          availableMetrics={activeModelMetrics}
          onBaselineChange={setBaseline}
          onMetricChange={setMetricChoice}
          onCancel={handleCancel}
        />

        {result ? (
          <>
            <SummaryBar
              data={result}
              baseline={baseline}
              metricChoice={metricChoice}
              onBaselineChange={setBaseline}
              onMetricChange={setMetricChoice}
            />

            <div className="workspace-grid">
              <HeatmapView
                data={result}
                hoveredIndex={hoveredIndex}
                pinnedIndex={pinnedIndex}
                onHoverSpan={setHoveredIndex}
                onTogglePinSpan={handleTogglePinSpan}
                onPinAndFocusSpan={handlePinAndFocusSpan}
              />
              <SpanInspector
                activeSpan={activeSpan}
                isPinnedActive={isPinnedActive}
                pinnedSpan={pinnedSpan}
                totalProseSpans={totalProseSpans}
                highRiskCount={highRiskCount}
                baselines={result.summary.baselines}
                primaryMetric={result.summary.primary_metric}
                modelName={result.summary.model}
                isWebGPU={Boolean(result.summary.webgpu)}
                onUnpin={() => setPinnedIndex(null)}
              />
            </div>
          </>
        ) : (
          !isAnalyzing && (
            <section className="empty-guide" aria-label="Pipeline overview">
              <div className="empty-guide__item">
                <h3>Input</h3>
                <p>
                  {adapter.mode === "webgpu"
                    ? "Paste Chinese or English academic text, or drop a text-based PDF, DOCX, Markdown, LaTeX, Typst, or plain text file."
                    : "Drop a PDF, DOC, DOCX, Markdown, LaTeX, Typst, or TXT file, or paste text directly."}
                </p>
              </div>
              <div className="empty-guide__item">
                <h3>Preprocess &amp; Score</h3>
                <p>
                  {adapter.mode === "webgpu"
                    ? "Text normalization runs locally, followed by sliding-window ONNX inference in your browser."
                    : "Strips references, markup, and boilerplate before running sliding-window local scoring."}
                </p>
              </div>
              <div className="empty-guide__item">
                <h3>Inspect</h3>
                <p>
                  {adapter.mode === "webgpu"
                    ? "Review document probability alongside sentence-level token scores on the minimap and canvas."
                    : "Jump via the minimap and pin sentences to compare smoothed and raw calibration metrics."}
                </p>
              </div>
            </section>
          )
        )}
      </main>
    </div>
  );
}
