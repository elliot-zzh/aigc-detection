import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import type { AnalyzeResponse, HeatmapSpan } from "../types";
import { formatPct, getCanvasBgColor, getMinimapColor } from "../heat";

interface HeatmapViewProps {
  data: AnalyzeResponse;
  hoveredIndex: number | null;
  pinnedIndex: number | null;
  onHoverSpan: (index: number | null) => void;
  onTogglePinSpan: (index: number) => void;
  onPinAndFocusSpan: (index: number) => void;
}

export function HeatmapView({
  data,
  hoveredIndex,
  pinnedIndex,
  onHoverSpan,
  onTogglePinSpan,
  onPinAndFocusSpan,
}: HeatmapViewProps) {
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
      setCopied(true);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback for clipboard restrictions
      const ta = document.createElement("textarea");
      ta.value = data.processed_text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      setCopied(true);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 1800);
    }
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
    flashTimerRef.current = window.setTimeout(() => setFlashIndex(null), 950);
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
    <section className="heatmap-card card" aria-label="Document heatmap">
      <div className="heatmap-toolbar">
        <div className="heat-legend" aria-label="Heatmap color scale">
          <div className="heat-legend__labels">
            <span>Human</span>
            <span>Borderline</span>
            <span>AI-like</span>
          </div>
          <div className="heat-legend__bar" aria-hidden="true" />
          <div className="heat-legend__ticks mono">
            <span>0%</span>
            <span>40%</span>
            <span>65%</span>
            <span>100%</span>
          </div>
        </div>

        <div className="heatmap-toolbar__actions">
          <div className="segmented segmented--sm" role="group" aria-label="Span filter">
            <button
              type="button"
              className={`segmented__btn ${!filterHighRisk ? "is-active" : ""}`}
              onClick={() => setFilterHighRisk(false)}
            >
              All Spans
            </button>
            <button
              type="button"
              className={`segmented__btn ${filterHighRisk ? "is-active" : ""}`}
              onClick={() => setFilterHighRisk(true)}
            >
              High Risk ≥65%
              <span className="count-pill mono">{highRiskCount}</span>
            </button>
          </div>

          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={handleCopy}
          >
            {copied ? (
              <>
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="#1d7a56"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polyline points="20 6 9 17 4 12" />
                </svg>
                Copied
              </>
            ) : (
              <>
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
                  <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                </svg>
                Copy Processed Text
              </>
            )}
          </button>

          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={handleDownloadJson}
          >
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
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="7 10 12 15 17 10" />
              <line x1="12" y1="15" x2="12" y2="3" />
            </svg>
            Download JSON
          </button>
        </div>
      </div>

      <div className="minimap-wrap">
        <div className="minimap-head">
          <span className="minimap-head__title">Document Minimap</span>
          <span className="minimap-head__hint">
            Click any segment to jump &amp; pin
          </span>
        </div>
        <div
          className="minimap"
          role="navigation"
          aria-label="Document risk distribution minimap"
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
                title={`Span #${span.index + 1} · AI Prob ${formatPct(span.ai_prob)} · ${span.n_tokens} tok`}
                aria-label={`Jump to span ${span.index + 1}, AI probability ${formatPct(span.ai_prob)}`}
                onMouseEnter={() => onHoverSpan(span.index)}
                onClick={() => jumpToSpan(span.index)}
              />
            );
          })}
        </div>
      </div>

      <div
        className="prose-canvas"
        onMouseLeave={() => onHoverSpan(null)}
      >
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

          const bgColor = isDimmed ? "transparent" : getCanvasBgColor(span.ai_prob);

          const style = {
            "--span-bg": bgColor,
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
    </section>
  );
}
