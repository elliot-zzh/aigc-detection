import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { analyzeStream, fetchHealth, selectModel } from "./api";
import { recomputeAnalysis, shortModelName } from "./heat";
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

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthReachable, setHealthReachable] = useState(true);
  const [modelSwitchError, setModelSwitchError] = useState<string | null>(null);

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
    () => (rawResult ? recomputeAnalysis(rawResult, baseline, metricChoice) : null),
    [rawResult, baseline, metricChoice],
  );

  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [pinnedIndex, setPinnedIndex] = useState<number | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  const pollHealth = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await fetchHealth(signal);
      setHealth(data);
      setHealthReachable(true);
      return data;
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return null;
      setHealthReachable(false);
      return null;
    }
  }, []);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();

    const loop = async () => {
      const data = await pollHealth(controller.signal);
      if (!active) return;
      const nextDelay = data?.model_state === "loading" ? 1500 : data ? 30000 : 3000;
      pollTimerRef.current = window.setTimeout(loop, nextDelay);
    };

    loop();

    return () => {
      active = false;
      controller.abort();
      if (pollTimerRef.current !== null) window.clearTimeout(pollTimerRef.current);
    };
  }, [pollHealth]);

  const handleSelectModel = useCallback(
    async (modelId: string) => {
      if (!health || isAnalyzing || health.model_state === "loading") return;
      if (health.model_id === modelId && health.model_state === "ready") return;
      const target = health.models.find((m) => m.id === modelId);
      if (!target || !target.available) return;

      setModelSwitchError(null);
      setMetricChoice("auto");
      try {
        const updated = await selectModel(modelId);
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
    [health, isAnalyzing, pollHealth],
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

      const formData = new FormData();
      if (file) {
        formData.append("file", file);
      } else {
        formData.append("text", text);
      }
      formData.append("mode", mode);
      formData.append("baseline", reqBaseline);
      formData.append("metric", reqMetric);
      formData.append("chunk_tokens", String(chunkTokens));
      formData.append("context_tokens", String(contextTokens));

      setError(null);
      setIsAnalyzing(true);
      setStatusStage("preprocessing");
      setStatusMessage(file ? `Preprocessing ${file.name}…` : "Preprocessing document…");
      setProgress(null);

      await analyzeStream(
        formData,
        {
          onStatus: (ev) => {
            setStatusStage(ev.stage);
            setStatusMessage(ev.message || ev.stage);
            if (ev.stage === "preprocessing") {
              setProgress(null);
            }
          },
          onProgress: (ev) => {
            setProgress(ev);
            setStatusStage("scoring");
            setStatusMessage((prev) =>
              !prev || /^uploading|^preprocessing/i.test(prev)
                ? "Scoring…"
                : prev,
            );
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
          },
          onError: (err) => {
            setError(err);
            setIsAnalyzing(false);
            setStatusStage("");
            setStatusMessage("");
            setProgress(null);
            setIsUploadCollapsed(false);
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
    [],
  );

  const handleCancel = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsAnalyzing(false);
    setStatusStage("");
    setStatusMessage("");
    setProgress(null);
  }, []);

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

  const hoveredSpan = hoveredIndex !== null ? spanMap.get(hoveredIndex) ?? null : null;
  const pinnedSpan = pinnedIndex !== null ? spanMap.get(pinnedIndex) ?? null : null;
  const activeSpan = hoveredSpan ?? pinnedSpan;
  const isPinnedActive =
    activeSpan !== null && pinnedSpan !== null && activeSpan.index === pinnedSpan.index;

  const handleTogglePinSpan = useCallback((index: number) => {
    setPinnedIndex((prev) => (prev === index ? null : index));
  }, []);

  const handlePinAndFocusSpan = useCallback((index: number) => {
    setPinnedIndex(index);
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar__inner">
          <div className="brand">
            <div className="brand__mark" aria-hidden="true">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                <rect x="3" y="4" width="18" height="3.2" rx="1.2" fill="currentColor" opacity="0.28" />
                <rect x="3" y="10.4" width="12" height="3.2" rx="1.2" fill="#d9912b" />
                <rect x="16.5" y="10.4" width="4.5" height="3.2" rx="1.2" fill="#c94134" />
                <rect x="3" y="16.8" width="18" height="3.2" rx="1.2" fill="currentColor" opacity="0.22" />
              </svg>
            </div>
            <div>
              <h1 className="brand__title">AIGC Detect</h1>
              <p className="brand__sub">Fine-Grained Heatmap</p>
            </div>
          </div>

          <div className="topbar__right">
            {health && health.models && health.models.length > 0 && (
              <div className="model-switcher" role="group" aria-label="Detection model">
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
                        "model-switcher__btn",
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
                      <span>{m.short_name || shortModelName(m.name)}</span>
                      {!m.available && (
                        <span className="model-switcher__tag">Not available</span>
                      )}
                    </button>
                  );
                })}
              </div>
            )}

            <div
              className={`status-pill status-pill--${!healthReachable ? "error" : modelState}`}
              title={health?.error || (health?.model ? `Model: ${health.model}` : undefined)}
            >
              <span className="status-pill__dot" aria-hidden="true" />
              {!healthReachable ? (
                <span>Backend unreachable</span>
              ) : modelState === "ready" && health && health.model ? (
                <span>
                  Ready · <span className="mono">{shortModelName(health.model)}</span>
                  {health.device ? (
                    <span className="status-pill__device mono"> ({health.device})</span>
                  ) : null}
                </span>
              ) : modelState === "unavailable" ? (
                <span>Not available</span>
              ) : modelState === "error" ? (
                <span>Model error</span>
              ) : modelState === "loading" ? (
                <span>
                  Loading{health?.model ? ` ${shortModelName(health.model)}` : " model"}…
                </span>
              ) : (
                <span>Connecting…</span>
              )}
            </div>
          </div>
        </div>
      </header>

      <main className="main">
        {health?.model_state === "error" && health.error && (
          <div className="alert alert--error" role="alert">
            <div className="alert__body">
              <strong>Model failed to load:</strong> {health.error}
            </div>
          </div>
        )}

        {health?.model_state === "unavailable" && (
          <div className="alert alert--error" role="alert">
            <div className="alert__body">
              <strong>No models available:</strong>{" "}
              {health.error || "No supported local detection models were found in cache."}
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
                onUnpin={() => setPinnedIndex(null)}
              />
            </div>
          </>
        ) : (
          !isAnalyzing && (
            <section className="welcome" aria-label="Getting started">
              <div className="welcome__steps">
                <div className="welcome__step">
                  <span className="welcome__num mono">01</span>
                  <div>
                    <h3>Upload or Paste</h3>
                    <p>Drop a Chinese or English academic paper, essay, or draft.</p>
                  </div>
                </div>
                <div className="welcome__step">
                  <span className="welcome__num mono">02</span>
                  <div>
                    <h3>Auto-Preprocess</h3>
                    <p>
                      Strips references, markup, and boilerplate before sliding-window scoring.
                    </p>
                  </div>
                </div>
                <div className="welcome__step">
                  <span className="welcome__num mono">03</span>
                  <div>
                    <h3>Inspect Heatmap</h3>
                    <p>
                      Jump across the minimap and pin sentences to inspect LRR, Log-Rank &amp; Lastde.
                    </p>
                  </div>
                </div>
              </div>
            </section>
          )
        )}
      </main>
    </div>
  );
}
