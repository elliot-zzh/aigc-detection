import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { DetectorAdapter } from "./adapter";
import { formatFileSize, recomputeAnalysis, shortModelName } from "./heat";
import { EN_MESSAGES, type DetectorMessages, type Locale } from "./i18n";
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
  messages?: DetectorMessages;
  locale?: Locale;
  onLocaleChange?: (locale: Locale) => void;
}

export function DetectorApp({
  adapter,
  messages = EN_MESSAGES,
  locale = "en",
  onLocaleChange,
}: DetectorAppProps) {
  const m = messages;
  const appSubtitle =
    adapter.mode === "webgpu" && m.webgpu ? m.webgpu.subtitle : adapter.appSubtitle;
  const fileNote =
    adapter.mode === "webgpu" && m.webgpu ? m.webgpu.fileNote : adapter.fileNote;
  const [, setConfigTick] = useState(0);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthReachable, setHealthReachable] = useState(true);
  const [modelSwitchError, setModelSwitchError] = useState<string | null>(null);

  const [repoDraft, setRepoDraft] = useState(
    adapter.webgpu?.modelRepo ?? "",
  );
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [tempDraft, setTempDraft] = useState(
    adapter.webgpu?.temperature !== undefined
      ? String(adapter.webgpu.temperature)
      : "0.25",
  );
  const [offsetDraft, setOffsetDraft] = useState(
    adapter.webgpu?.docLogitOffset !== undefined
      ? String(adapter.webgpu.docLogitOffset)
      : "-0.25",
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

  const result = useMemo(() => {
    if (!rawResult) return null;
    const base = recomputeAnalysis(rawResult, baseline, metricChoice);
    const wg = base.summary.webgpu;
    const cfg = adapter.webgpu;
    if (
      adapter.mode === "webgpu" &&
      wg &&
      cfg &&
      cfg.temperature !== undefined &&
      cfg.docLogitOffset !== undefined
    ) {
      const temp = Math.max(0.05, cfg.temperature);
      const offset = cfg.docLogitOffset;
      const logit =
        wg.doc_score_mode === "doc_head"
          ? wg.doc_logit
          : (wg.token_mean_logit ?? wg.doc_logit);
      const z = Math.max(-40, Math.min(40, (logit - offset) / temp));
      const docProb = 1 / (1 + Math.exp(-z));
      const verdict: AnalyzeResponse["summary"]["verdict"] =
        base.document.n_tokens < 8
          ? "insufficient_text"
          : docProb >= 0.65
            ? "likely_ai"
            : docProb < 0.4
              ? "likely_human"
              : "mixed_or_polished";
      return {
        ...base,
        summary: {
          ...base.summary,
          ai_probability: docProb,
          verdict,
          webgpu: {
            ...wg,
            doc_prob: docProb,
            temperature: temp,
            doc_logit_offset: offset,
          },
        },
      };
    }
    return base;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    rawResult,
    baseline,
    metricChoice,
    adapter.mode,
    adapter.webgpu?.temperature,
    adapter.webgpu?.docLogitOffset,
  ]);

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
        if (adapter.webgpu.temperature !== undefined) {
          setTempDraft(String(adapter.webgpu.temperature));
        }
        if (adapter.webgpu.docLogitOffset !== undefined) {
          setOffsetDraft(String(adapter.webgpu.docLogitOffset));
        }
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
    if (adapter.mode === "webgpu") {
      void pollHealth();
    }
  }, [adapter.mode, locale, pollHealth]);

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
      setStatusMessage(m.upload.statusPreprocessing);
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
                /^(?:uploading|preprocessing|download|loading|initializing|正在上传|正在预处理|正在下载|正在加载|正在初始化)/i.test(
                  prev,
                )
                  ? m.upload.statusScoring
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
    [adapter, m.upload.statusPreprocessing, m.upload.statusScoring, pollHealth],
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
        {m.skipToContent}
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
            <span className="brand__mode">{appSubtitle}</span>
          </div>

          <div className="topbar__right">
            {adapter.mode === "server" &&
              health &&
              health.models &&
              health.models.length > 1 && (
                <div
                  className="segmented segmented--sm"
                  role="group"
                  aria-label={m.topbar.detectionModelLabel}
                >
                  {health.models.map((modelOpt) => {
                    const isActive = health.model_id === modelOpt.id;
                    const isDisabled =
                      !modelOpt.available || isAnalyzing || modelState === "loading";
                    const title = !modelOpt.available
                      ? m.topbar.modelUnavailable(modelOpt.unavailable_reason || "")
                      : isAnalyzing
                        ? m.topbar.waitForAnalysis
                        : modelState === "loading"
                          ? m.topbar.modelLoading
                          : m.topbar.modelPrimaryTooltip(modelOpt.name, modelOpt.primary_metric);
                    return (
                      <button
                        key={modelOpt.id}
                        type="button"
                        className={[
                          "segmented__btn",
                          isActive ? "is-active" : "",
                          !modelOpt.available ? "is-unavailable" : "",
                        ]
                          .filter(Boolean)
                          .join(" ")}
                        disabled={isDisabled}
                        onClick={() => handleSelectModel(modelOpt.id)}
                        title={title}
                        aria-pressed={isActive}
                      >
                        {modelOpt.short_name || shortModelName(modelOpt.name)}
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
                    : m.topbar.detecting}
              </span>
            )}

            <div
              className={`status-indicator status-indicator--${!healthReachable ? "error" : modelState}`}
              title={
                health?.error ||
                (health?.model ? m.topbar.modelTitle(health.model) : undefined)
              }
              aria-live="polite"
            >
              <span className="status-indicator__dot" aria-hidden="true" />
              {!healthReachable ? (
                <span>{m.topbar.unreachable}</span>
              ) : modelState === "ready" && health && health.model ? (
                <span>
                  {m.topbar.readyPrefix}{" "}
                  <span className="mono">
                    {health.models.find((opt) => opt.id === health.model_id)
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
                <span>{m.topbar.unavailable}</span>
              ) : modelState === "error" ? (
                <span>{m.topbar.error}</span>
              ) : modelState === "loading" ? (
                <span>{m.topbar.loading}</span>
              ) : (
                <span>{m.topbar.connecting}</span>
              )}
            </div>

            {onLocaleChange && (
              <div
                className="segmented segmented--sm"
                role="group"
                aria-label={m.languageToggleLabel}
              >
                <button
                  type="button"
                  className={`segmented__btn ${locale === "zh" ? "is-active" : ""}`}
                  onClick={() => onLocaleChange("zh")}
                  aria-pressed={locale === "zh"}
                  lang="zh-CN"
                >
                  中文
                </button>
                <button
                  type="button"
                  className={`segmented__btn ${locale === "en" ? "is-active" : ""}`}
                  onClick={() => onLocaleChange("en")}
                  aria-pressed={locale === "en"}
                  lang="en"
                >
                  EN
                </button>
              </div>
            )}
          </div>
        </div>

        {webgpu && (
          <div className="repo-bar" role="region" aria-label={m.topbar.repoBarLabel}>
            <div className="repo-bar__inner">
              {webgpu.presets && webgpu.presets.length > 0 && (
                <div
                  className="segmented segmented--sm"
                  role="group"
                  aria-label={m.topbar.detectionModelLabel}
                >
                  {webgpu.presets.map((preset) => {
                    const isActive =
                      webgpu.modelRepo === preset.url ||
                      webgpu.modelRepo.endsWith(`/${preset.repoId}`);
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        className={`segmented__btn ${isActive ? "is-active" : ""}`}
                        onClick={() => {
                          if (isActive || isAnalyzing) return;
                          try {
                            webgpu.setModelRepo(preset.url);
                            setRepoDraft(webgpu.modelRepo);
                            setError(null);
                            void pollHealth();
                          } catch (err) {
                            setError({
                              status: 400,
                              message:
                                err instanceof Error
                                  ? err.message
                                  : "Invalid model URL.",
                            });
                          }
                        }}
                        disabled={isAnalyzing}
                        aria-pressed={isActive}
                        title={preset.repoId}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                </div>
              )}
              <div className="repo-bar__field">
                <label htmlFor="hf-model-repo" className="repo-bar__label">
                  {m.topbar.modelUrlLabel}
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
                  placeholder={m.topbar.modelUrlPlaceholder}
                  title={m.topbar.modelUrlTitle}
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
                  {m.topbar.apply}
                </button>
                {webgpu.modelRepo !== webgpu.defaultModelRepo && (
                  <button
                    type="button"
                    className="btn btn--ghost btn--sm"
                    onClick={handleResetRepo}
                    disabled={isAnalyzing}
                  >
                    {m.topbar.reset}
                  </button>
                )}
              </div>

              {webgpu.cacheInfo?.cached && (
                <div className="repo-bar__cache-group">
                  <span
                    className="repo-bar__cache mono"
                    title={m.topbar.cachedTitle(
                      webgpu.cacheInfo.backend,
                      webgpu.cacheInfo.fileCount,
                    )}
                  >
                    {m.topbar.cachedLabel(formatFileSize(webgpu.cacheInfo.totalBytes))}
                  </span>
                  {webgpu.clearCache && (
                    <button
                      type="button"
                      className="btn btn--ghost btn--sm"
                      onClick={() => void webgpu.clearCache?.()}
                      disabled={isAnalyzing}
                    >
                      {m.topbar.clearCache}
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
                <span>{m.topbar.paperPromptPrefix}</span>
              </label>

              {webgpu.setTemperature && webgpu.setDocLogitOffset && (
                <button
                  type="button"
                  className={[
                    "btn btn--ghost btn--sm repo-bar__adv-btn",
                    advancedOpen ? "is-open" : "",
                    webgpu.calibrationOverridden ? "is-modified" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  onClick={() => setAdvancedOpen((v) => !v)}
                  aria-expanded={advancedOpen}
                  aria-controls="webgpu-advanced-panel"
                >
                  <span>{m.topbar.advanced}</span>
                  <span className="repo-bar__adv-chevron" aria-hidden="true">
                    ▾
                  </span>
                </button>
              )}

              {isPlaceholderRepo && (
                <span className="repo-bar__warn">
                  {m.topbar.placeholderRepoWarnPrefix}{" "}
                  <code className="mono">{m.topbar.placeholderRepoWarnMiddle}</code>{" "}
                  {m.topbar.placeholderRepoWarnSuffix}
                </span>
              )}
            </div>

            {advancedOpen &&
              webgpu.setTemperature &&
              webgpu.setDocLogitOffset && (
                <div
                  id="webgpu-advanced-panel"
                  className="repo-bar__advanced"
                  role="region"
                  aria-label={m.topbar.advanced}
                >
                  <div className="repo-bar__advanced-inner">
                    <span
                      className={[
                        "repo-bar__adv-tag mono",
                        webgpu.calibrationOverridden ? "is-custom" : "",
                      ]
                        .filter(Boolean)
                        .join(" ")}
                    >
                      {webgpu.calibrationOverridden
                        ? m.topbar.calibrationCustom
                        : m.topbar.calibrationAuto(
                            webgpu.calibrationProfile === "base"
                              ? "Base"
                              : webgpu.calibrationProfile === "small"
                                ? "Small"
                                : "Default",
                          )}
                    </span>

                    <div className="repo-bar__adv-field">
                      <label
                        htmlFor="webgpu-temperature"
                        className="repo-bar__label"
                        title={m.topbar.temperatureTitle}
                      >
                        {m.topbar.temperatureLabel}
                      </label>
                      <input
                        id="webgpu-temperature"
                        type="number"
                        className="repo-bar__num mono"
                        min={0.05}
                        max={5}
                        step={0.01}
                        value={tempDraft}
                        onChange={(e) => {
                          const raw = e.target.value;
                          setTempDraft(raw);
                          const num = Number(raw);
                          if (
                            raw.trim() !== "" &&
                            Number.isFinite(num) &&
                            num >= 0.05 &&
                            num <= 5
                          ) {
                            webgpu.setTemperature?.(num);
                          }
                        }}
                        onBlur={() => {
                          if (webgpu.temperature !== undefined) {
                            setTempDraft(String(webgpu.temperature));
                          }
                        }}
                        disabled={isAnalyzing}
                      />
                    </div>

                    <div className="repo-bar__adv-field">
                      <label
                        htmlFor="webgpu-logit-offset"
                        className="repo-bar__label"
                        title={m.topbar.offsetTitle}
                      >
                        {m.topbar.offsetLabel}
                      </label>
                      <input
                        id="webgpu-logit-offset"
                        type="number"
                        className="repo-bar__num mono"
                        min={-3}
                        max={3}
                        step={0.01}
                        value={offsetDraft}
                        onChange={(e) => {
                          const raw = e.target.value;
                          setOffsetDraft(raw);
                          const num = Number(raw);
                          if (
                            raw.trim() !== "" &&
                            Number.isFinite(num) &&
                            num >= -3 &&
                            num <= 3
                          ) {
                            webgpu.setDocLogitOffset?.(num);
                          }
                        }}
                        onBlur={() => {
                          if (webgpu.docLogitOffset !== undefined) {
                            setOffsetDraft(String(webgpu.docLogitOffset));
                          }
                        }}
                        disabled={isAnalyzing}
                      />
                    </div>

                    {webgpu.resetCalibration && (
                      <button
                        type="button"
                        className="btn btn--ghost btn--sm"
                        onClick={() => {
                          webgpu.resetCalibration?.();
                        }}
                        disabled={isAnalyzing || !webgpu.calibrationOverridden}
                      >
                        {m.topbar.resetCalibration}
                      </button>
                    )}

                    <span className="repo-bar__adv-hint">
                      {m.topbar.calibrationLiveHint}
                    </span>
                  </div>
                </div>
              )}
          </div>
        )}
      </header>

      <main id="main-content" className="main">
        {health?.model_state === "error" && health.error && (
          <div className="alert alert--error" role="alert">
            <div className="alert__body">
              <strong>{m.alerts.modelLoadFailed}</strong> {health.error}
            </div>
          </div>
        )}

        {health?.model_state === "unavailable" && (
          <div className="alert alert--error" role="alert">
            <div className="alert__body">
              <strong>{m.alerts.noModelsAvailable}</strong>{" "}
              {health.error || m.alerts.noModelsFallback}
            </div>
          </div>
        )}

        {modelSwitchError && (
          <div className="alert alert--error" role="alert">
            <div className="alert__body">
              <strong>{m.alerts.modelSwitchFailed}</strong> {modelSwitchError}
            </div>
            <button
              type="button"
              className="alert__close"
              aria-label={m.alerts.dismissError}
              onClick={() => setModelSwitchError(null)}
            >
              ×
            </button>
          </div>
        )}

        <UploadPanel
          modeKind={adapter.mode}
          acceptedExtensions={adapter.acceptedExtensions}
          fileNote={fileNote}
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
          messages={m}
          locale={locale}
        />

        {result ? (
          <>
            <SummaryBar
              data={result}
              baseline={baseline}
              metricChoice={metricChoice}
              onBaselineChange={setBaseline}
              onMetricChange={setMetricChoice}
              messages={m}
              locale={locale}
            />

            <div className="workspace-grid">
              <HeatmapView
                data={result}
                hoveredIndex={hoveredIndex}
                pinnedIndex={pinnedIndex}
                onHoverSpan={setHoveredIndex}
                onTogglePinSpan={handleTogglePinSpan}
                onPinAndFocusSpan={handlePinAndFocusSpan}
                messages={m}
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
                messages={m}
                locale={locale}
              />
            </div>
          </>
        ) : (
          !isAnalyzing && (
            <section className="empty-guide" aria-label={m.emptyGuide.sectionLabel}>
              <div className="empty-guide__item">
                <h3>{m.emptyGuide.inputTitle}</h3>
                <p>
                  {adapter.mode === "webgpu"
                    ? m.emptyGuide.inputWebgpu
                    : m.emptyGuide.inputServer}
                </p>
              </div>
              <div className="empty-guide__item">
                <h3>{m.emptyGuide.processTitle}</h3>
                <p>
                  {adapter.mode === "webgpu"
                    ? m.emptyGuide.processWebgpu
                    : m.emptyGuide.processServer}
                </p>
              </div>
              <div className="empty-guide__item">
                <h3>{m.emptyGuide.inspectTitle}</h3>
                <p>
                  {adapter.mode === "webgpu"
                    ? m.emptyGuide.inspectWebgpu
                    : m.emptyGuide.inspectServer}
                </p>
              </div>
            </section>
          )
        )}
      </main>
    </div>
  );
}
