import { IconDownload, IconServer } from "./Icons";
import type { PreprocessMode, ScanResponse, ScannedFileItem } from "./types";
import { formatBytes } from "./utils";

interface ServerDirPanelProps {
  inputDir: string;
  outputDir: string;
  mode: PreprocessMode;
  scanResult: ScanResponse | null;
  scanning: boolean;
  loadingPath: string | null;
  exporting: boolean;
  loadedDocIds: Set<string>;
  onChangeInputDir: (val: string) => void;
  onChangeOutputDir: (val: string) => void;
  onScan: () => void;
  onLoadFile: (file: ScannedFileItem) => void;
  onExportDir: () => void;
  onClose: () => void;
}

export function ServerDirPanel({
  inputDir,
  outputDir,
  mode,
  scanResult,
  scanning,
  loadingPath,
  exporting,
  loadedDocIds,
  onChangeInputDir,
  onChangeOutputDir,
  onScan,
  onLoadFile,
  onExportDir,
  onClose,
}: ServerDirPanelProps) {
  return (
    <section className="card panel">
      <div className="panel__head">
        <h2 className="panel__title">
          <IconServer />
          Server Directory
          <span style={{ fontWeight: 400, fontSize: 11.5, color: "var(--ink-muted)" }}>
            ({mode} preprocess · auto-saves each file JSON to disk)
          </span>
        </h2>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button
            type="button"
            className="btn btn--secondary btn--sm"
            onClick={onExportDir}
            disabled={exporting || !outputDir.trim()}
          >
            <IconDownload />
            {exporting ? "Exporting…" : "Export Directory Bundle (.json)"}
          </button>
          <button type="button" className="btn btn--ghost btn--sm" onClick={onClose}>
            Hide
          </button>
        </div>
      </div>

      <div className="dir-grid">
        <div>
          <label className="field-label" htmlFor="dir-input">
            Input Directory (texts to label)
          </label>
          <input
            id="dir-input"
            type="text"
            className="field-input mono"
            placeholder="/path/to/texts"
            value={inputDir}
            onChange={(e) => onChangeInputDir(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && inputDir.trim()) onScan();
            }}
          />
        </div>
        <div>
          <label className="field-label" htmlFor="dir-output">
            Output Directory (saved *.labels.json)
          </label>
          <input
            id="dir-output"
            type="text"
            className="field-input mono"
            placeholder="data/human_labels"
            value={outputDir}
            onChange={(e) => onChangeOutputDir(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && inputDir.trim()) onScan();
            }}
          />
        </div>
        <button
          type="button"
          className="btn btn--primary"
          onClick={onScan}
          disabled={scanning || !inputDir.trim()}
        >
          {scanning ? "Scanning…" : "Scan Folder"}
        </button>
      </div>

      {scanResult && (
        <>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", fontSize: 12 }}>
            <span className="pill">
              <strong className="mono">{scanResult.summary.total}</strong> files
            </span>
            <span className="pill pill--human">
              <strong className="mono">{scanResult.summary.done}</strong> done
            </span>
            <span className="pill pill--mixed">
              <strong className="mono">{scanResult.summary.in_progress}</strong> in progress
            </span>
            <span className="pill">
              <strong className="mono">{scanResult.summary.unlabeled}</strong> unlabeled
            </span>
          </div>

          {scanResult.files.length === 0 ? (
            <div style={{ fontSize: 12.5, color: "var(--ink-muted)", padding: "6px 2px" }}>
              No supported non-hidden files found in this directory.
            </div>
          ) : (
            <div className="dir-table-wrap">
              <table className="dir-table">
                <thead>
                  <tr>
                    <th>File</th>
                    <th>Status</th>
                    <th>Progress</th>
                    <th>Size</th>
                  </tr>
                </thead>
                <tbody>
                  {scanResult.files.map((item) => {
                    const isLoading = loadingPath === item.relative_path;
                    const isLoaded = loadedDocIds.has(item.doc_id);
                    const statusLabel =
                      item.status === "done"
                        ? "Done"
                        : item.status === "in_progress"
                        ? "In progress"
                        : "Unlabeled";
                    return (
                      <tr
                        key={item.doc_id}
                        className={isLoaded ? "is-loaded" : undefined}
                        onClick={() => !isLoading && onLoadFile(item)}
                      >
                        <td>
                          <div style={{ fontWeight: 550 }}>{item.relative_path}</div>
                          {isLoading && (
                            <div style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                              Preprocessing &amp; loading…
                            </div>
                          )}
                        </td>
                        <td>
                          <span className={`status-badge status-badge--${item.status}`}>
                            <span className={`status-dot status-dot--${item.status}`} style={{ marginTop: 0, width: 6, height: 6 }} />
                            {statusLabel}
                          </span>
                        </td>
                        <td className="mono" style={{ fontSize: 11.5, color: "var(--ink-secondary)" }}>
                          {item.total_paragraphs !== null
                            ? `${item.labeled_paragraphs}/${item.total_paragraphs} ¶ · ${item.labeled_clauses}/${item.total_clauses ?? 0}`
                            : "—"}
                        </td>
                        <td className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                          {formatBytes(item.size_bytes)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  );
}
