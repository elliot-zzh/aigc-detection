import { Fragment, useState } from "react";
import type { ParagraphItem } from "./types";
import { clauseScoreStyle, paraScoreStyle } from "./utils";

interface ParagraphCardProps {
  paragraph: ParagraphItem;
  totalParagraphs: number;
  isActiveParagraph: boolean;
  activeClauseIndex: number;
  onActivateParagraph: (pIdx: number) => void;
  onSelectClause: (pIdx: number, cIdx: number) => void;
  onRateParagraph: (pIdx: number, score: number | null) => void;
  onUpdateNote: (pIdx: number, note: string) => void;
  onRateClause: (pIdx: number, cIdx: number, score: number | null, advance?: boolean) => void;
  onFillClauses: (pIdx: number, score: number, scope: "unlabeled" | "all") => void;
}

const PARA_SCORES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const CLAUSE_SCORES = [0, 1, 2, 3, 4, 5];

export function ParagraphCard({
  paragraph,
  totalParagraphs,
  isActiveParagraph,
  activeClauseIndex,
  onActivateParagraph,
  onSelectClause,
  onRateParagraph,
  onUpdateNote,
  onRateClause,
  onFillClauses,
}: ParagraphCardProps) {
  const [fillScope, setFillScope] = useState<"unlabeled" | "all">("unlabeled");

  const subs = paragraph.sub_sentences;
  const ratedSubsCount = subs.filter((s) => s.score !== null).length;
  const effectiveClauseIdx =
    isActiveParagraph && activeClauseIndex >= 0 && activeClauseIndex < subs.length
      ? activeClauseIndex
      : 0;
  const activeClause = subs[effectiveClauseIdx];

  const renderProse = () => {
    if (subs.length === 0) {
      return <span>{paragraph.text}</span>;
    }

    const nodes: React.ReactNode[] = [];
    let cursor = paragraph.start;

    for (let i = 0; i < subs.length; i++) {
      const sub = subs[i];
      if (sub.start > cursor) {
        const gap = paragraph.text.slice(
          cursor - paragraph.start,
          sub.start - paragraph.start
        );
        nodes.push(<Fragment key={`gap-${i}`}>{gap}</Fragment>);
      }

      const isActive = isActiveParagraph && i === effectiveClauseIdx;
      const isRated = sub.score !== null;
      const style = isRated ? clauseScoreStyle(sub.score as number) : undefined;

      nodes.push(
        <span
          key={`sub-${sub.index}`}
          role="button"
          tabIndex={0}
          className={`clause-chip${isRated ? " is-rated" : ""}${isActive ? " is-active" : ""}`}
          style={
            style
              ? {
                  backgroundColor: style.bg,
                  color: "var(--ink)",
                  borderColor: style.border,
                }
              : undefined
          }
          onClick={(e) => {
            e.stopPropagation();
            onSelectClause(paragraph.index, i);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              onSelectClause(paragraph.index, i);
            }
          }}
          title={`Clause ${i + 1}/${subs.length}${isRated ? ` · AI score ${sub.score}/5` : " · Unlabeled"}`}
        >
          {sub.text}
          {isRated && (
            <span
              className="clause-badge"
              style={{ color: style?.fg, borderColor: style?.border }}
            >
              {sub.score}
            </span>
          )}
        </span>
      );

      cursor = sub.end;
    }

    if (cursor < paragraph.end) {
      const tail = paragraph.text.slice(cursor - paragraph.start);
      nodes.push(<Fragment key="tail">{tail}</Fragment>);
    }

    return nodes;
  };

  return (
    <article
      id={`para-${paragraph.index}`}
      className={`card para-card${isActiveParagraph ? " is-active" : ""}`}
      onClick={() => {
        if (!isActiveParagraph) onActivateParagraph(paragraph.index);
      }}
    >
      <div className="para-card__head">
        <div className="para-card__idx">
          <span>
            Paragraph {paragraph.index + 1} / {totalParagraphs}
          </span>
          {paragraph.score !== null && (
            <span
              className="status-badge mono"
              style={{
                backgroundColor: paraScoreStyle(paragraph.score).bg,
                color: paraScoreStyle(paragraph.score).fg,
                border: `1px solid ${paraScoreStyle(paragraph.score).border}`,
              }}
            >
              ¶ {paragraph.score}/10
            </span>
          )}
        </div>
        <div className="para-card__progress mono">
          {ratedSubsCount}/{subs.length} clauses rated
        </div>
      </div>

      {/* Inline clause-segmented prose */}
      <div className="prose-box">{renderProse()}</div>

      {/* 1. Paragraph overall AI score (0-10) */}
      <div className="rating-section">
        <div className="rating-section__head">
          <span className="rating-section__title">
            1. Paragraph Overall AI Score
            <span className="mono" style={{ fontWeight: 500, color: "var(--ink-muted)" }}>
              0–10
            </span>
          </span>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span className="rating-section__hint">higher = more AI-like</span>
            {paragraph.score !== null && (
              <button
                type="button"
                className="btn-link"
                onClick={(e) => {
                  e.stopPropagation();
                  onRateParagraph(paragraph.index, null);
                }}
              >
                Clear
              </button>
            )}
          </div>
        </div>

        <div className="score-bar" role="group" aria-label={`Paragraph ${paragraph.index + 1} score`}>
          {PARA_SCORES.map((val) => {
            const st = paraScoreStyle(val);
            const selected = paragraph.score === val;
            return (
              <button
                key={val}
                type="button"
                className={`score-btn${selected ? " is-selected" : ""}`}
                style={{
                  backgroundColor: selected ? st.bg : st.bg.replace(/0\.\d+\)$/, "0.06)"),
                  color: st.fg,
                  borderColor: selected ? st.fg : st.border,
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  onRateParagraph(paragraph.index, val);
                }}
              >
                {val}
              </button>
            );
          })}
        </div>
        <div className="scale-end-labels">
          <span>0 Human</span>
          <span>5 Mixed</span>
          <span>10 AI</span>
        </div>

        <input
          type="text"
          className="note-input"
          placeholder="Optional note for this paragraph (e.g., formulaic transition, human anecdote)…"
          value={paragraph.note}
          onChange={(e) => onUpdateNote(paragraph.index, e.target.value)}
          onClick={(e) => e.stopPropagation()}
        />
      </div>

      {/* 2. Sub-sentence (comma-separated) AI score (0-5) */}
      {subs.length > 0 && (
        <div className="rating-section">
          <div className="rating-section__head">
            <span className="rating-section__title">
              2. Sub-sentence AI Score
              <span className="mono" style={{ fontWeight: 500, color: "var(--ink-muted)" }}>
                0–5
              </span>
              {activeClause && (
                <span style={{ fontWeight: 400, color: "var(--ink-muted)", fontSize: 11.5 }}>
                  · Active: Clause {effectiveClauseIdx + 1}/{subs.length}
                </span>
              )}
            </span>
            <span className="rating-section__hint">
              Click any clause above or press 0–5 to rate &amp; advance
            </span>
          </div>

          {isActiveParagraph && activeClause && (
            <div className="active-clause-preview">{activeClause.text}</div>
          )}

          <div className="clause-controls">
            <div className="score-bar" role="group" aria-label="Active clause score">
              {CLAUSE_SCORES.map((val) => {
                const st = clauseScoreStyle(val);
                const selected = isActiveParagraph && activeClause?.score === val;
                return (
                  <button
                    key={val}
                    type="button"
                    className={`score-btn${selected ? " is-selected" : ""}`}
                    style={{
                      backgroundColor: selected ? st.bg : st.bg.replace(/0\.\d+\)$/, "0.07)"),
                      color: st.fg,
                      borderColor: selected ? st.fg : st.border,
                    }}
                    onClick={(e) => {
                      e.stopPropagation();
                      onRateClause(paragraph.index, effectiveClauseIdx, val, true);
                    }}
                    title={`Set clause ${effectiveClauseIdx + 1} score to ${val} (shortcut: ${val})`}
                  >
                    {val}
                  </button>
                );
              })}
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                disabled={!isActiveParagraph || activeClause?.score === null}
                onClick={(e) => {
                  e.stopPropagation();
                  onRateClause(paragraph.index, effectiveClauseIdx, null, false);
                }}
              >
                Clear
              </button>
            </div>

            <div className="fill-helper" onClick={(e) => e.stopPropagation()}>
              <span className="fill-helper__label">Fill paragraph clauses:</span>
              <select
                aria-label="Fill scope"
                value={fillScope}
                onChange={(e) => setFillScope(e.target.value as "unlabeled" | "all")}
              >
                <option value="unlabeled">Unlabeled</option>
                <option value="all">All</option>
              </select>
              {CLAUSE_SCORES.map((val) => {
                const st = clauseScoreStyle(val);
                return (
                  <button
                    key={val}
                    type="button"
                    className="fill-btn"
                    style={{
                      backgroundColor: st.bg,
                      color: st.fg,
                      borderColor: st.border,
                    }}
                    title={`Apply ${val} to ${fillScope} clauses in paragraph ${paragraph.index + 1}`}
                    onClick={() => onFillClauses(paragraph.index, val, fillScope)}
                  >
                    {val}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </article>
  );
}
