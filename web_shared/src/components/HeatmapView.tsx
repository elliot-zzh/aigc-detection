import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import type { AnalyzeResponse, HeatmapSpan } from "../types";
import { formatPct, getCanvasBgColor, getMinimapColor } from "../heat";
import { EN_MESSAGES, type DetectorMessages } from "../i18n";

interface HeatmapViewProps {
  data: AnalyzeResponse;
  hoveredIndex: number | null;
  pinnedIndex: number | null;
  onHoverSpan: (index: number | null) => void;
  onTogglePinSpan: (index: number) => void;
  onPinAndFocusSpan: (index: number) => void;
  messages?: DetectorMessages;
}

export function HeatmapView({
  data,
  hoveredIndex,
  pinnedIndex,
  onHoverSpan,
  onTogglePinSpan,
  onPinAndFocusSpan,
  messages = EN_MESSAGES,
}: HeatmapViewProps) {
  const h = messages.heatmap;
  const [filterHighRisk, setFilterHighRisk] = useState(false);
  const [copied, setCopied] = useState(false);
  const [flashIndex, setFlashIndex] = useState<number | null>(null);
  const spanRefs = useRef<Map<number, HTMLElement>>(new Map());
  const copyTimerRef = useRef<number | null>(null);
  const flashTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      if (flashTimerRef.current !== null) window.clearTimeout(flashTimerRef.current);
    };
  }, []);

  const proseSpans = useMemo(
    () => data.spans.filter((s) => !s.is_break),
    [data.spans],
  );

  const highRiskCount = useMemo(
    () =>
      proseSpans.filter((s) => s.ai_prob !== null && s.ai_prob >= 0.65).length,
    [proseSpans],
  );

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(data.processed_text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = data.processed_text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    setCopied(true);
    if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    copyTimerRef.current = window.setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(data, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const base = data.document.filename.replace(/\.[^.]+$/, "") || "analysis";
    a.href = url;
    a.download = `${base}.aigc-report.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const jumpToSpan = (index: number) => {
    onPinAndFocusSpan(index);
    const el = spanRefs.current.get(index);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
    setFlashIndex(index);
    if (flashTimerRef.current !== null) window.clearTimeout(flashTimerRef.current);
    flashTimerRef.current = window.setTimeout(() => setFlashIndex(null), 900);
  };

  const renderBreak = (span: HeatmapSpan) => {
    const newlines = (span.text.match(/\n/g) || []).length;
    if (newlines >= 2) {
      return (
        <span
          key={span.index}
          className={`span-break-para ${newlines >= 3 ? "is-large" : ""}`}
          aria-hidden="true"
        />
      );
    }
    if (newlines === 1) {
      return <br key={span.index} />;
    }
    return <span key={span.index}>{span.text}</span>;
  };

  return (
    <section className="heatmap-panel" aria-label={h.sectionLabel}>
      <div className="heatmap-toolbar">
        <div className="heat-legend" aria-label={h.legendLabel}>
          <span className="heat-legend__label">{h.legendLow}</span>
          <div className="heat-legend__bar" aria-hidden="true" />
          <span className="heat-legend__label">{h.legendHigh}</span>
          <span className="heat-legend__ticks mono">0 / 40 / 65 / 100%</span>
        </div>

        <div className="heatmap-toolbar__actions">
          <div className="segmented segmented--sm" role="group" aria-label={h.filterGroupLabel}>
            <button
              type="button"
              className={`segmented__btn ${!filterHighRisk ? "is-active" : ""}`}
              onClick={() => setFilterHighRisk(false)}
              aria-pressed={!filterHighRisk}
            >
              {h.filterAll(proseSpans.length)}
            </button>
            <button
              type="button"
              className={`segmented__btn ${filterHighRisk ? "is-active" : ""}`}
              onClick={() => setFilterHighRisk(true)}
              aria-pressed={filterHighRisk}
            >
              {h.filterHigh(highRiskCount)}
            </button>
          </div>

          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={handleCopy}
          >
            {copied ? h.copied : h.copyText}
          </button>

          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={handleDownloadJson}
          >
            {h.exportJson}
          </button>
        </div>
      </div>

      <div className="minimap-bar">
        <span className="minimap-bar__label">{h.minimapLabel}</span>
        <div
          className="minimap"
          role="navigation"
          aria-label={h.minimapAriaLabel}
          onMouseLeave={() => onHoverSpan(null)}
        >
          {proseSpans.map((span) => {
            const isPinned = pinnedIndex === span.index;
            const isHovered = hoveredIndex === span.index;
            const isDimmed =
              filterHighRisk && (span.ai_prob === null || span.ai_prob < 0.65);
            return (
              <button
                key={span.index}
                type="button"
                className={`minimap__seg ${isPinned ? "is-pinned" : ""} ${isHovered ? "is-hovered" : ""} ${isDimmed ? "is-dimmed" : ""}`}
                style={{
                  flexGrow: Math.max(span.n_tokens, 1),
                  backgroundColor: getMinimapColor(span.ai_prob),
                }}
                title={h.minimapSegTitle(
                  span.index + 1,
                  formatPct(span.ai_prob),
                  span.n_tokens,
                )}
                aria-label={h.minimapSegAriaLabel(
                  span.index + 1,
                  formatPct(span.ai_prob),
                )}
                onMouseEnter={() => onHoverSpan(span.index)}
                onClick={() => jumpToSpan(span.index)}
              />
            );
          })}
        </div>
      </div>

      <div className="prose-canvas" onMouseLeave={() => onHoverSpan(null)}>
        <div className="prose-canvas__inner">
          {data.spans.map((span) => {
            if (span.is_break) {
              return renderBreak(span);
            }

            const isLow = span.ai_prob === null || span.ai_prob < 0.4;
            const isHighRisk = span.ai_prob !== null && span.ai_prob >= 0.65;
            const isDimmed = filterHighRisk && !isHighRisk;
            const isPinned = pinnedIndex === span.index;
            const isHovered = hoveredIndex === span.index;
            const isFlashing = flashIndex === span.index;

            const style = {
              "--span-bg": isDimmed ? "transparent" : getCanvasBgColor(span.ai_prob),
            } as CSSProperties;

            return (
              <span
                key={span.index}
                ref={(el) => {
                  if (el) {
                    spanRefs.current.set(span.index, el);
                  } else {
                    spanRefs.current.delete(span.index);
                  }
                }}
                role="button"
                tabIndex={0}
                aria-pressed={isPinned}
                className={[
                  "heat-span",
                  isLow ? "heat-span--low" : "",
                  isDimmed ? "is-dimmed" : "",
                  isPinned ? "is-pinned" : "",
                  isHovered ? "is-hovered" : "",
                  isFlashing ? "is-flashing" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                style={style}
                onMouseEnter={() => onHoverSpan(span.index)}
                onFocus={() => onHoverSpan(span.index)}
                onClick={() => onTogglePinSpan(span.index)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onTogglePinSpan(span.index);
                  }
                }}
              >
                {span.text}
              </span>
            );
          })}
        </div>
      </div>
    </section>
  );
}
