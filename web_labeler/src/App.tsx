import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  exportDirectoryBundle,
  fetchConfig,
  loadDirectoryFile,
  preprocessFile,
  preprocessPastedText,
  saveDirectoryRecord,
  scanDirectory,
} from "./api";
import {
  IconAlert,
  IconBrand,
  IconCheck,
  IconChevronLeft,
  IconChevronRight,
  IconDownload,
  IconFile,
  IconFolder,
  IconSave,
  IconServer,
  IconText,
  IconTrash,
  IconUpload,
} from "./Icons";
import { ParagraphCard } from "./ParagraphCard";
import { ServerDirPanel } from "./ServerDirPanel";
import type {
  FilterTab,
  LabelBundle,
  LabelRecord,
  PreprocessMode,
  ScanResponse,
  ScannedFileItem,
  ViewMode,
} from "./types";
import {
  computeDocSummary,
  downloadJson,
  hasSupportedExt,
  isHiddenRelativePath,
  packBundle,
  paraScoreStyle,
  stripClientFields,
  timestampSlug,
} from "./utils";

const DRAFT_STORAGE_KEY = "aigc-human-labeler:draft-v1";
const DEFAULT_EXTS = [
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

interface DraftPayload {
  docs: LabelRecord[];
  activeDocId: string | null;
  annotator: string;
  mode: PreprocessMode;
  inputDir: string;
  outputDir: string;
}

interface BatchState {
  current: number;
  total: number;
  filename: string;
}

type SaveState = "idle" | "dirty" | "saving" | "saved" | "error";

interface BannerState {
  kind: "error" | "warn" | "info";
  message: string;
}

function loadDraft(): Partial<DraftPayload> {
  try {
    const raw = localStorage.getItem(DRAFT_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Partial<DraftPayload>;
    if (!parsed || typeof parsed !== "object") return {};
    return parsed;
  } catch {
    return {};
  }
}

export default function App() {
  const initialDraft = useMemo(() => loadDraft(), []);

  const [docs, setDocs] = useState<LabelRecord[]>(() =>
    Array.isArray(initialDraft.docs) ? initialDraft.docs : []
  );
  const [activeDocId, setActiveDocId] = useState<string | null>(
    () => initialDraft.activeDocId ?? null
  );
  const [activeParaIdx, setActiveParaIdx] = useState<number>(0);
  const [activeClauseIdx, setActiveClauseIdx] = useState<number>(0);
  const [viewMode, setViewMode] = useState<ViewMode>("focus");
  const [filterTab, setFilterTab] = useState<FilterTab>("all");

  const [mode, setMode] = useState<PreprocessMode>(
    () => initialDraft.mode ?? "auto"
  );
  const [annotator, setAnnotator] = useState<string>(
    () => initialDraft.annotator ?? ""
  );
  const [supportedExts, setSupportedExts] = useState<string[]>(DEFAULT_EXTS);

  // Server directory state
  const [showServerDir, setShowServerDir] = useState<boolean>(false);
  const [inputDir, setInputDir] = useState<string>(
    () => initialDraft.inputDir ?? ""
  );
  const [outputDir, setOutputDir] = useState<string>(
    () => initialDraft.outputDir ?? "data/human_labels"
  );
  const [scanResult, setScanResult] = useState<ScanResponse | null>(null);
  const [scanning, setScanning] = useState<boolean>(false);
  const [loadingPath, setLoadingPath] = useState<string | null>(null);
  const [exportingDir, setExportingDir] = useState<boolean>(false);
  const [saveStates, setSaveStates] = useState<Record<string, SaveState>>({});

  // Paste panel
  const [showPaste, setShowPaste] = useState<boolean>(false);
  const [pasteTitle, setPasteTitle] = useState<string>("pasted.txt");
  const [pasteText, setPasteText] = useState<string>("");
  const [pasting, setPasting] = useState<boolean>(false);

  // Import / batch state
  const [batch, setBatch] = useState<BatchState | null>(null);
  const [banner, setBanner] = useState<BannerState | null>(null);
  const [isDraggingWindow, setIsDraggingWindow] = useState<boolean>(false);
  const dragCounterRef = useRef<number>(0);

  // Hidden file inputs
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const jsonInputRef = useRef<HTMLInputElement | null>(null);

  // Auto-save timers per doc_id
  const saveTimersRef = useRef<Record<string, number>>({});

  // Fetch backend config on mount
  useEffect(() => {
    let cancelled = false;
    fetchConfig()
      .then((cfg) => {
        if (cancelled) return;
        if (cfg.supported_extensions?.length) {
          setSupportedExts(cfg.supported_extensions);
        }
        setInputDir((prev) => prev || cfg.input_dir || "");
        setOutputDir((prev) =>
          prev && prev !== "data/human_labels"
            ? prev
            : cfg.output_dir || "data/human_labels"
        );
      })
      .catch(() => {
        // Backend may not be running yet; keep defaults
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Persist draft to localStorage (debounced)
  useEffect(() => {
    const timer = window.setTimeout(() => {
      try {
        const payload: DraftPayload = {
          docs,
          activeDocId,
          annotator,
          mode,
          inputDir,
          outputDir,
        };
        localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(payload));
      } catch {
        // Ignore storage quota errors
      }
    }, 300);
    return () => window.clearTimeout(timer);
  }, [docs, activeDocId, annotator, mode, inputDir, outputDir]);

  // Cleanup pending auto-save timers on unmount
  useEffect(() => {
    return () => {
      Object.values(saveTimersRef.current).forEach((t) =>
        window.clearTimeout(t)
      );
    };
  }, []);

  const activeDoc = useMemo(
    () => docs.find((d) => d.doc_id === activeDocId) ?? docs[0] ?? null,
    [docs, activeDocId]
  );

  // Keep activeDocId aligned if docs list shrinks
  useEffect(() => {
    if (docs.length === 0) {
      if (activeDocId !== null) setActiveDocId(null);
      return;
    }
    if (!docs.some((d) => d.doc_id === activeDocId)) {
      setActiveDocId(docs[0].doc_id);
      setActiveParaIdx(0);
      setActiveClauseIdx(0);
    }
  }, [docs, activeDocId]);

  const loadedDocIds = useMemo(() => new Set(docs.map((d) => d.doc_id)), [docs]);

  // Aggregate totals across all loaded documents
  const totals = useMemo(() => {
    let doneDocs = 0;
    let labeledP = 0;
    let totalP = 0;
    let labeledC = 0;
    let totalC = 0;
    for (const d of docs) {
      if (d.summary.status === "done") doneDocs += 1;
      labeledP += d.summary.labeled_paragraphs;
      totalP += d.summary.total_paragraphs;
      labeledC += d.summary.labeled_clauses;
      totalC += d.summary.total_clauses;
    }
    return {
      docs: docs.length,
      doneDocs,
      todoDocs: docs.length - doneDocs,
      labeledP,
      totalP,
      labeledC,
      totalC,
    };
  }, [docs]);

  const filteredDocs = useMemo(() => {
    if (filterTab === "done") {
      return docs.filter((d) => d.summary.status === "done");
    }
    if (filterTab === "todo") {
      return docs.filter((d) => d.summary.status !== "done");
    }
    return docs;
  }, [docs, filterTab]);

  const activeDocIdx = useMemo(
    () => (activeDoc ? docs.findIndex((d) => d.doc_id === activeDoc.doc_id) : -1),
    [docs, activeDoc]
  );

  // Save a single directory-backed record to disk
  const persistToDisk = useCallback(
    async (record: LabelRecord) => {
      const targetOutDir = record._dirOutputDir || outputDir;
      if (!targetOutDir.trim()) return;
      setSaveStates((prev) => ({ ...prev, [record.doc_id]: "saving" }));
      try {
        const clean = stripClientFields({
          ...record,
          annotator: annotator.trim() || record.annotator,
        });
        const res = await saveDirectoryRecord(targetOutDir, clean);
        setDocs((prev) =>
          prev.map((d) =>
            d.doc_id === record.doc_id ? { ...d, saved_at: res.saved_at } : d
          )
        );
        setSaveStates((prev) => ({ ...prev, [record.doc_id]: "saved" }));
        // Update scan table entry live if visible
        setScanResult((prev) => {
          if (!prev) return prev;
          const files = prev.files.map((f) =>
            f.doc_id === record.doc_id
              ? {
                  ...f,
                  status: res.summary.status,
                  labeled_paragraphs: res.summary.labeled_paragraphs,
                  total_paragraphs: res.summary.total_paragraphs,
                  labeled_clauses: res.summary.labeled_clauses,
                  total_clauses: res.summary.total_clauses,
                  saved_at: res.saved_at,
                }
              : f
          );
          let done = 0;
          let in_progress = 0;
          let unlabeled = 0;
          for (const f of files) {
            if (f.status === "done") done += 1;
            else if (f.status === "in_progress") in_progress += 1;
            else unlabeled += 1;
          }
          return {
            ...prev,
            files,
            summary: { total: files.length, done, in_progress, unlabeled },
          };
        });
      } catch (err) {
        setSaveStates((prev) => ({ ...prev, [record.doc_id]: "error" }));
        setBanner({
          kind: "error",
          message: `Failed to save ${record.filename}: ${
            err instanceof Error ? err.message : String(err)
          }`,
        });
      }
    },
    [annotator, outputDir]
  );

  const scheduleAutoSave = useCallback(
    (record: LabelRecord) => {
      if (record.source !== "directory") return;
      setSaveStates((prev) => ({ ...prev, [record.doc_id]: "dirty" }));
      const existing = saveTimersRef.current[record.doc_id];
      if (existing) window.clearTimeout(existing);
      saveTimersRef.current[record.doc_id] = window.setTimeout(() => {
        void persistToDisk(record);
      }, 600);
    },
    [persistToDisk]
  );

  // Helper to update the active document cleanly
  const updateActiveDoc = useCallback(
    (updater: (doc: LabelRecord) => LabelRecord) => {
      if (!activeDoc) return;
      const targetId = activeDoc.doc_id;
      setDocs((prev) =>
        prev.map((d) => {
          if (d.doc_id !== targetId) return d;
          const updated = updater(d);
          updated.summary = computeDocSummary(updated.paragraphs);
          if (annotator.trim()) updated.annotator = annotator.trim();
          scheduleAutoSave(updated);
          return updated;
        })
      );
    },
    [activeDoc, annotator, scheduleAutoSave]
  );

  // Document selection
  const selectDoc = useCallback((docId: string) => {
    setActiveDocId(docId);
    setActiveParaIdx(0);
    setActiveClauseIdx(0);
  }, []);

  const removeDoc = useCallback((docId: string) => {
    const existing = saveTimersRef.current[docId];
    if (existing) window.clearTimeout(existing);
    setDocs((prev) => prev.filter((d) => d.doc_id !== docId));
  }, []);

  // Rating actions
  const handleRateParagraph = useCallback(
    (pIdx: number, score: number | null) => {
      updateActiveDoc((doc) => ({
        ...doc,
        paragraphs: doc.paragraphs.map((p) =>
          p.index === pIdx ? { ...p, score } : p
        ),
      }));
    },
    [updateActiveDoc]
  );

  const handleUpdateNote = useCallback(
    (pIdx: number, note: string) => {
      updateActiveDoc((doc) => ({
        ...doc,
        paragraphs: doc.paragraphs.map((p) =>
          p.index === pIdx ? { ...p, note } : p
        ),
      }));
    },
    [updateActiveDoc]
  );

  const moveClause = useCallback(
    (delta: number) => {
      if (!activeDoc || activeDoc.paragraphs.length === 0) return;
      const curPara = activeDoc.paragraphs[activeParaIdx];
      if (!curPara) return;
      const subLen = curPara.sub_sentences.length;

      if (delta > 0) {
        if (activeClauseIdx + 1 < subLen) {
          setActiveClauseIdx(activeClauseIdx + 1);
        } else if (activeParaIdx + 1 < activeDoc.paragraphs.length) {
          setActiveParaIdx(activeParaIdx + 1);
          setActiveClauseIdx(0);
        }
      } else if (delta < 0) {
        if (activeClauseIdx - 1 >= 0) {
          setActiveClauseIdx(activeClauseIdx - 1);
        } else if (activeParaIdx - 1 >= 0) {
          const prevPara = activeDoc.paragraphs[activeParaIdx - 1];
          setActiveParaIdx(activeParaIdx - 1);
          setActiveClauseIdx(Math.max(0, prevPara.sub_sentences.length - 1));
        }
      }
    },
    [activeDoc, activeParaIdx, activeClauseIdx]
  );

  const moveParagraph = useCallback(
    (delta: number) => {
      if (!activeDoc || activeDoc.paragraphs.length === 0) return;
      const next = Math.max(
        0,
        Math.min(activeDoc.paragraphs.length - 1, activeParaIdx + delta)
      );
      if (next !== activeParaIdx) {
        setActiveParaIdx(next);
        setActiveClauseIdx(0);
      }
    },
    [activeDoc, activeParaIdx]
  );

  const handleRateClause = useCallback(
    (pIdx: number, cIdx: number, score: number | null, advance = false) => {
      updateActiveDoc((doc) => ({
        ...doc,
        paragraphs: doc.paragraphs.map((p) => {
          if (p.index !== pIdx) return p;
          return {
            ...p,
            sub_sentences: p.sub_sentences.map((s, idx) =>
              idx === cIdx ? { ...s, score } : s
            ),
          };
        }),
      }));
      if (advance && score !== null && activeDoc) {
        const para = activeDoc.paragraphs[pIdx];
        if (!para) return;
        if (cIdx + 1 < para.sub_sentences.length) {
          setActiveParaIdx(pIdx);
          setActiveClauseIdx(cIdx + 1);
        } else if (pIdx + 1 < activeDoc.paragraphs.length) {
          setActiveParaIdx(pIdx + 1);
          setActiveClauseIdx(0);
        }
      }
    },
    [activeDoc, updateActiveDoc]
  );

  const handleFillClauses = useCallback(
    (pIdx: number, score: number, scope: "unlabeled" | "all") => {
      updateActiveDoc((doc) => ({
        ...doc,
        paragraphs: doc.paragraphs.map((p) => {
          if (p.index !== pIdx) return p;
          return {
            ...p,
            sub_sentences: p.sub_sentences.map((s) =>
              scope === "all" || s.score === null ? { ...s, score } : s
            ),
          };
        }),
      }));
    },
    [updateActiveDoc]
  );

  // Keyboard shortcuts (disabled when typing inside inputs/textareas/selects)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName;
        if (
          tag === "INPUT" ||
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          target.isContentEditable
        ) {
          return;
        }
      }
      if (!activeDoc || activeDoc.paragraphs.length === 0) return;

      if (e.key >= "0" && e.key <= "5") {
        const para = activeDoc.paragraphs[activeParaIdx];
        if (!para || para.sub_sentences.length === 0) return;
        e.preventDefault();
        handleRateClause(activeParaIdx, activeClauseIdx, Number(e.key), true);
        return;
      }

      if (e.key === "ArrowRight") {
        e.preventDefault();
        moveClause(1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        moveClause(-1);
      } else if (e.key === "]") {
        e.preventDefault();
        moveParagraph(1);
      } else if (e.key === "[") {
        e.preventDefault();
        moveParagraph(-1);
      } else if (e.key === "Backspace" || e.key === "x" || e.key === "X") {
        const para = activeDoc.paragraphs[activeParaIdx];
        if (!para || para.sub_sentences.length === 0) return;
        e.preventDefault();
        handleRateClause(activeParaIdx, activeClauseIdx, null, false);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    activeDoc,
    activeParaIdx,
    activeClauseIdx,
    handleRateClause,
    moveClause,
    moveParagraph,
  ]);

  // Batch upload / preprocess helper
  const ingestFiles = useCallback(
    async (fileList: File[], isFolder: boolean) => {
      const eligible = fileList.filter((f) => {
        const rel =
          (f as File & { webkitRelativePath?: string }).webkitRelativePath ||
          f.name;
        if (isHiddenRelativePath(rel)) return false;
        return hasSupportedExt(f.name, supportedExts);
      });

      if (eligible.length === 0) {
        setBanner({
          kind: "warn",
          message: `No supported non-hidden files found. Supported: ${supportedExts.join(
            ", "
          )}`,
        });
        return;
      }

      eligible.sort((a, b) => {
        const ra =
          (a as File & { webkitRelativePath?: string }).webkitRelativePath ||
          a.name;
        const rb =
          (b as File & { webkitRelativePath?: string }).webkitRelativePath ||
          b.name;
        return ra.localeCompare(rb);
      });

      const added: LabelRecord[] = [];
      const errors: string[] = [];
      setBanner(null);

      for (let i = 0; i < eligible.length; i++) {
        const file = eligible[i];
        const rel =
          (file as File & { webkitRelativePath?: string }).webkitRelativePath ||
          file.name;
        setBatch({ current: i + 1, total: eligible.length, filename: rel });
        try {
          const rec = await preprocessFile(file, mode, rel);
          rec.source = isFolder ? "folder" : "upload";
          if (annotator.trim()) rec.annotator = annotator.trim();
          rec.summary = computeDocSummary(rec.paragraphs);
          added.push(rec);
        } catch (err) {
          errors.push(
            `${rel}: ${err instanceof Error ? err.message : String(err)}`
          );
        }
      }

      setBatch(null);

      if (added.length > 0) {
        setDocs((prev) => {
          const map = new Map(prev.map((d) => [d.doc_id, d]));
          for (const rec of added) {
            map.set(rec.doc_id, rec);
          }
          return Array.from(map.values());
        });
        setActiveDocId(added[0].doc_id);
        setActiveParaIdx(0);
        setActiveClauseIdx(0);
      }

      if (errors.length > 0) {
        setBanner({
          kind: "error",
          message: `Failed to import ${errors.length} file(s): ${errors
            .slice(0, 3)
            .join(" | ")}${errors.length > 3 ? " …" : ""}`,
        });
      } else if (added.length > 0) {
        const skipped = fileList.length - eligible.length;
        setBanner({
          kind: "info",
          message: `Imported ${added.length} file(s)${
            skipped > 0 ? ` (skipped ${skipped} unsupported/hidden)` : ""
          }.`,
        });
      }
    },
    [annotator, mode, supportedExts]
  );

  // Import existing aigc-human-labels-v1 JSON (bundle or single record)
  const handleImportJson = async (file: File) => {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Partial<LabelBundle & LabelRecord>;
      let incoming: LabelRecord[] = [];
      if (Array.isArray(parsed.documents)) {
        incoming = parsed.documents as LabelRecord[];
      } else if (
        typeof parsed.processed_text === "string" &&
        Array.isArray(parsed.paragraphs)
      ) {
        incoming = [parsed as LabelRecord];
      } else {
        throw new Error(
          "Unrecognized JSON format. Expected an aigc-human-labels-v1 bundle or single record."
        );
      }

      const normalized = incoming
        .filter(
          (r) =>
            r &&
            typeof r.processed_text === "string" &&
            Array.isArray(r.paragraphs)
        )
        .map((r) => ({
          ...r,
          schema: "aigc-human-labels-v1" as const,
          source: r.source || "import",
          summary: computeDocSummary(r.paragraphs),
        }));

      if (normalized.length === 0) {
        throw new Error("No valid documents found inside JSON file.");
      }

      if (typeof parsed.annotator === "string" && parsed.annotator.trim() && !annotator.trim()) {
        setAnnotator(parsed.annotator.trim());
      }

      setDocs((prev) => {
        const map = new Map(prev.map((d) => [d.doc_id, d]));
        for (const rec of normalized) {
          map.set(rec.doc_id, rec);
        }
        return Array.from(map.values());
      });
      setActiveDocId(normalized[0].doc_id);
      setActiveParaIdx(0);
      setActiveClauseIdx(0);
      setBanner({
        kind: "info",
        message: `Imported ${normalized.length} document(s) from ${file.name}.`,
      });
    } catch (err) {
      setBanner({
        kind: "error",
        message: `Failed to import JSON: ${
          err instanceof Error ? err.message : String(err)
        }`,
      });
    }
  };

  // Paste submit
  const handlePasteSubmit = async () => {
    if (!pasteText.trim()) return;
    setPasting(true);
    setBanner(null);
    try {
      const rec = await preprocessPastedText(
        pasteText,
        pasteTitle.trim() || "pasted.txt",
        mode
      );
      rec.source = "paste";
      if (annotator.trim()) rec.annotator = annotator.trim();
      rec.summary = computeDocSummary(rec.paragraphs);
      setDocs((prev) => {
        const map = new Map(prev.map((d) => [d.doc_id, d]));
        map.set(rec.doc_id, rec);
        return Array.from(map.values());
      });
      setActiveDocId(rec.doc_id);
      setActiveParaIdx(0);
      setActiveClauseIdx(0);
      setPasteText("");
      setShowPaste(false);
    } catch (err) {
      setBanner({
        kind: "error",
        message: `Preprocess failed: ${
          err instanceof Error ? err.message : String(err)
        }`,
      });
    } finally {
      setPasting(false);
    }
  };

  // Server directory handlers
  const handleScanDir = async () => {
    if (!inputDir.trim()) return;
    setScanning(true);
    setBanner(null);
    try {
      const res = await scanDirectory(inputDir.trim(), outputDir.trim(), mode);
      setScanResult(res);
    } catch (err) {
      setBanner({
        kind: "error",
        message: `Scan failed: ${err instanceof Error ? err.message : String(err)}`,
      });
    } finally {
      setScanning(false);
    }
  };

  const handleLoadDirFile = async (item: ScannedFileItem) => {
    const activeInputDir = scanResult?.input_dir || inputDir.trim();
    const activeOutputDir = scanResult?.output_dir || outputDir.trim();
    if (!activeInputDir) return;
    setLoadingPath(item.relative_path);
    setBanner(null);
    try {
      const res = await loadDirectoryFile(
        activeInputDir,
        item.relative_path,
        activeOutputDir,
        mode
      );
      const doc: LabelRecord = {
        ...res.document,
        source: "directory",
        _dirInputDir: activeInputDir,
        _dirOutputDir: activeOutputDir,
        summary: computeDocSummary(res.document.paragraphs),
      };
      setDocs((prev) => {
        const map = new Map(prev.map((d) => [d.doc_id, d]));
        map.set(doc.doc_id, doc);
        return Array.from(map.values());
      });
      setSaveStates((prev) => ({
        ...prev,
        [doc.doc_id]: res.loaded_existing ? "saved" : "idle",
      }));
      setActiveDocId(doc.doc_id);
      setActiveParaIdx(0);
      setActiveClauseIdx(0);
      if (res.warning) {
        setBanner({ kind: "warn", message: res.warning });
      }
    } catch (err) {
      setBanner({
        kind: "error",
        message: `Failed to load ${item.relative_path}: ${
          err instanceof Error ? err.message : String(err)
        }`,
      });
    } finally {
      setLoadingPath(null);
    }
  };

  const handleExportDirBundle = async () => {
    if (!outputDir.trim()) return;
    setExportingDir(true);
    setBanner(null);
    try {
      const bundle = await exportDirectoryBundle(outputDir.trim(), annotator);
      downloadJson(bundle, `aigc-human-labels-dir-${timestampSlug()}.json`);
      setBanner({
        kind: "info",
        message: `Exported ${bundle.document_count} saved document(s) from ${outputDir}.`,
      });
    } catch (err) {
      setBanner({
        kind: "error",
        message: `Export failed: ${
          err instanceof Error ? err.message : String(err)
        }`,
      });
    } finally {
      setExportingDir(false);
    }
  };

  // Export ALL loaded documents into ONE combined JSON file
  const handleDownloadAll = () => {
    if (docs.length === 0) return;
    const bundle = packBundle(docs, annotator);
    downloadJson(bundle, `aigc-human-labels-${timestampSlug()}.json`);
    setBanner({
      kind: "info",
      message: `Downloaded combined bundle with ${bundle.document_count} document(s) (${bundle.summary.labeled_paragraphs}/${bundle.summary.total_paragraphs} ¶, ${bundle.summary.labeled_clauses}/${bundle.summary.total_clauses} clauses).`,
    });
  };

  const handleDownloadCurrent = () => {
    if (!activeDoc) return;
    const rec = stripClientFields({
      ...activeDoc,
      annotator: annotator.trim() || activeDoc.annotator,
    });
    const safeName = activeDoc.filename.replace(/[^A-Za-z0-9._-]/g, "_");
    downloadJson(rec, `${safeName}.labels.json`);
  };

  const handleClearSession = () => {
    if (
      docs.length > 0 &&
      !window.confirm(
        "Clear all loaded documents from this browser session? (Saved files on disk in the server output directory are not deleted.)"
      )
    ) {
      return;
    }
    Object.values(saveTimersRef.current).forEach((t) =>
      window.clearTimeout(t)
    );
    saveTimersRef.current = {};
    setDocs([]);
    setActiveDocId(null);
    setActiveParaIdx(0);
    setActiveClauseIdx(0);
    setSaveStates({});
    try {
      localStorage.removeItem(DRAFT_STORAGE_KEY);
    } catch {
      // ignore
    }
    setBanner({ kind: "info", message: "Session cleared." });
  };

  // Window-level drag & drop for files
  useEffect(() => {
    const onDragEnter = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes("Files")) return;
      e.preventDefault();
      dragCounterRef.current += 1;
      setIsDraggingWindow(true);
    };
    const onDragOver = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes("Files")) return;
      e.preventDefault();
    };
    const onDragLeave = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes("Files")) return;
      e.preventDefault();
      dragCounterRef.current = Math.max(0, dragCounterRef.current - 1);
      if (dragCounterRef.current === 0) setIsDraggingWindow(false);
    };
    const onDrop = (e: DragEvent) => {
      if (!e.dataTransfer?.files?.length) {
        dragCounterRef.current = 0;
        setIsDraggingWindow(false);
        return;
      }
      e.preventDefault();
      dragCounterRef.current = 0;
      setIsDraggingWindow(false);
      const dropped = Array.from(e.dataTransfer.files);
      void ingestFiles(dropped, false);
    };
    window.addEventListener("dragenter", onDragEnter);
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragenter", onDragEnter);
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [ingestFiles]);

  const activeSaveState: SaveState = activeDoc
    ? saveStates[activeDoc.doc_id] || "idle"
    : "idle";

  const visibleParagraphs = activeDoc
    ? viewMode === "focus"
      ? activeDoc.paragraphs.slice(activeParaIdx, activeParaIdx + 1)
      : activeDoc.paragraphs
    : [];

  return (
    <div className="app-shell">
      {/* Hidden File Inputs */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept={supportedExts.join(",")}
        style={{ display: "none" }}
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.target.value = "";
          if (files.length > 0) void ingestFiles(files, false);
        }}
      />
      <input
        ref={folderInputRef}
        type="file"
        multiple
        {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
        style={{ display: "none" }}
        onChange={(e) => {
          const files = e.target.files ? Array.from(e.target.files) : [];
          e.target.value = "";
          if (files.length > 0) void ingestFiles(files, true);
        }}
      />
      <input
        ref={jsonInputRef}
        type="file"
        accept=".json,application/json"
        style={{ display: "none" }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          if (file) void handleImportJson(file);
        }}
      />

      {isDraggingWindow && (
        <div className="drag-overlay">
          <div className="drag-overlay__box">
            Drop files here to preprocess &amp; label
          </div>
        </div>
      )}

      {/* Topbar */}
      <header className="topbar">
        <div className="topbar__inner">
          <div className="brand">
            <div className="brand__mark">
              <IconBrand />
            </div>
            <div>
              <h1 className="brand__title">AIGC Human Labeler</h1>
              <p className="brand__sub">
                Paragraph (0–10) &amp; clause-level (0–5) AI-likelihood annotation
              </p>
            </div>
          </div>

          <div className="topbar__stats">
            <span className="pill">
              <strong className="mono">{totals.doneDocs}/{totals.docs}</strong> docs done
            </span>
            <span className="pill">
              <strong className="mono">{totals.labeledP}/{totals.totalP}</strong> ¶
            </span>
            <span className="pill">
              <strong className="mono">{totals.labeledC}/{totals.totalC}</strong> clauses
            </span>
            <button
              type="button"
              className={`btn btn--sm ${showServerDir ? "btn--active" : "btn--secondary"}`}
              onClick={() => setShowServerDir((v) => !v)}
            >
              <IconServer />
              Server Directory
            </button>
          </div>
        </div>
      </header>

      {/* Main Split Layout */}
      <main className="layout">
        {/* Left Sidebar */}
        <aside className="sidebar">
          <div className="card sidebar__card">
            <div className="sidebar__actions-grid">
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={() => fileInputRef.current?.click()}
                disabled={batch !== null}
              >
                <IconFile />
                Import File(s)
              </button>
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={() => folderInputRef.current?.click()}
                disabled={batch !== null}
              >
                <IconFolder />
                Import Folder
              </button>
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={() => jsonInputRef.current?.click()}
                disabled={batch !== null}
              >
                <IconUpload />
                Import JSON
              </button>
              <button
                type="button"
                className={`btn btn--sm ${showPaste ? "btn--active" : "btn--secondary"}`}
                onClick={() => setShowPaste((v) => !v)}
              >
                <IconText />
                Paste Text
              </button>
            </div>

            <div className="sidebar__controls-row">
              <div>
                <label className="field-label" htmlFor="prep-mode">
                  Preprocess
                </label>
                <select
                  id="prep-mode"
                  className="field-select"
                  value={mode}
                  onChange={(e) => setMode(e.target.value as PreprocessMode)}
                >
                  <option value="auto">auto</option>
                  <option value="paper">paper</option>
                  <option value="essay">essay</option>
                  <option value="off">off</option>
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="annotator-input">
                  Annotator
                </label>
                <input
                  id="annotator-input"
                  type="text"
                  className="field-input"
                  placeholder="Your name"
                  value={annotator}
                  onChange={(e) => setAnnotator(e.target.value)}
                />
              </div>
            </div>

            {totals.totalP + totals.totalC > 0 && (
              <div>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    fontSize: 11,
                    color: "var(--ink-muted)",
                    marginBottom: 4,
                  }}
                >
                  <span>Session progress</span>
                  <span className="mono">
                    {Math.round(
                      ((totals.labeledP + totals.labeledC) /
                        Math.max(1, totals.totalP + totals.totalC)) *
                        100
                    )}
                    %
                  </span>
                </div>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{
                      width: `${
                        ((totals.labeledP + totals.labeledC) /
                          Math.max(1, totals.totalP + totals.totalC)) *
                        100
                      }%`,
                    }}
                  />
                </div>
              </div>
            )}

            <div className="sidebar__export">
              <button
                type="button"
                className="btn btn--primary"
                onClick={handleDownloadAll}
                disabled={docs.length === 0}
              >
                <IconDownload />
                Download All Results (.json)
              </button>
              <div className="sidebar__export-sub">
                <button
                  type="button"
                  className="btn-link"
                  onClick={handleDownloadCurrent}
                  disabled={!activeDoc}
                >
                  Download current doc
                </button>
                <button
                  type="button"
                  className="btn-link"
                  onClick={handleClearSession}
                  disabled={docs.length === 0}
                >
                  Clear session
                </button>
              </div>
            </div>
          </div>

          {/* Document Queue */}
          <div className="card queue-card">
            <div className="queue-card__head">
              <span className="queue-card__title">
                Queue <span className="mono" style={{ color: "var(--ink-muted)" }}>({docs.length})</span>
              </span>
              <div className="segmented">
                <button
                  type="button"
                  className={`segmented__btn${filterTab === "all" ? " is-active" : ""}`}
                  onClick={() => setFilterTab("all")}
                >
                  All
                </button>
                <button
                  type="button"
                  className={`segmented__btn${filterTab === "todo" ? " is-active" : ""}`}
                  onClick={() => setFilterTab("todo")}
                >
                  Todo
                </button>
                <button
                  type="button"
                  className={`segmented__btn${filterTab === "done" ? " is-active" : ""}`}
                  onClick={() => setFilterTab("done")}
                >
                  Done
                </button>
              </div>
            </div>

            <div className="queue-list">
              {filteredDocs.length === 0 ? (
                <div className="queue-empty">
                  {docs.length === 0
                    ? "No documents yet. Import file(s), a folder, paste text, or open Server Directory."
                    : `No documents in "${filterTab}".`}
                </div>
              ) : (
                filteredDocs.map((doc) => {
                  const isActive = activeDoc?.doc_id === doc.doc_id;
                  const s = doc.summary;
                  const showSubPath =
                    doc.relative_path && doc.relative_path !== doc.filename;
                  return (
                    <div
                      key={doc.doc_id}
                      role="button"
                      tabIndex={0}
                      className={`queue-item${isActive ? " is-active" : ""}`}
                      onClick={() => selectDoc(doc.doc_id)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          selectDoc(doc.doc_id);
                        }
                      }}
                    >
                      <span className={`status-dot status-dot--${s.status}`} />
                      <div className="queue-item__body">
                        <div className="queue-item__name" title={doc.filename}>
                          {doc.filename}
                        </div>
                        {showSubPath && (
                          <div className="queue-item__path" title={doc.relative_path}>
                            {doc.relative_path}
                          </div>
                        )}
                        <div className="queue-item__meta mono">
                          <span>
                            {s.labeled_paragraphs}/{s.total_paragraphs} ¶
                          </span>
                          <span>·</span>
                          <span>
                            {s.labeled_clauses}/{s.total_clauses} cl
                          </span>
                          <span className="source-tag">
                            {doc.source === "directory"
                              ? "dir"
                              : doc.source === "folder"
                              ? "fld"
                              : doc.source === "import"
                              ? "json"
                              : doc.source === "paste"
                              ? "txt"
                              : "file"}
                          </span>
                        </div>
                      </div>
                      <button
                        type="button"
                        className="queue-item__remove"
                        title="Remove from session"
                        onClick={(e) => {
                          e.stopPropagation();
                          removeDoc(doc.doc_id);
                        }}
                      >
                        <IconTrash />
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        </aside>

        {/* Main Workspace */}
        <section className="workspace">
          {banner && (
            <div className={`banner banner--${banner.kind}`} role="status">
              <div className="banner__body">
                <IconAlert />
                <span>{banner.message}</span>
              </div>
              <button
                type="button"
                className="banner__close"
                aria-label="Dismiss"
                onClick={() => setBanner(null)}
              >
                ×
              </button>
            </div>
          )}

          {batch && (
            <div className="card batch-progress">
              <div className="batch-progress__row">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                  <span className="spinner" />
                  <span>
                    Preprocessing <strong>{batch.filename}</strong>
                  </span>
                </span>
                <span className="mono" style={{ color: "var(--ink-muted)" }}>
                  {batch.current} / {batch.total}
                </span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${(batch.current / batch.total) * 100}%` }}
                />
              </div>
            </div>
          )}

          {showServerDir && (
            <ServerDirPanel
              inputDir={inputDir}
              outputDir={outputDir}
              mode={mode}
              scanResult={scanResult}
              scanning={scanning}
              loadingPath={loadingPath}
              exporting={exportingDir}
              loadedDocIds={loadedDocIds}
              onChangeInputDir={setInputDir}
              onChangeOutputDir={setOutputDir}
              onScan={() => void handleScanDir()}
              onLoadFile={(f) => void handleLoadDirFile(f)}
              onExportDir={() => void handleExportDirBundle()}
              onClose={() => setShowServerDir(false)}
            />
          )}

          {showPaste && (
            <section className="card panel">
              <div className="panel__head">
                <h2 className="panel__title">
                  <IconText />
                  Paste Text
                </h2>
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  onClick={() => setShowPaste(false)}
                >
                  Cancel
                </button>
              </div>
              <div style={{ maxWidth: 300 }}>
                <label className="field-label" htmlFor="paste-title">
                  Filename
                </label>
                <input
                  id="paste-title"
                  type="text"
                  className="field-input"
                  value={pasteTitle}
                  onChange={(e) => setPasteTitle(e.target.value)}
                />
              </div>
              <textarea
                className="paste-textarea"
                placeholder="Paste Chinese or English text here…"
                value={pasteText}
                onChange={(e) => setPasteText(e.target.value)}
              />
              <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => void handlePasteSubmit()}
                  disabled={pasting || !pasteText.trim()}
                >
                  {pasting ? "Preprocessing…" : "Preprocess & Add to Queue"}
                </button>
              </div>
            </section>
          )}

          {/* Active Document View */}
          {!activeDoc ? (
            <div className="empty-workspace">
              <h2 className="empty-workspace__title">Start labeling texts</h2>
              <p className="empty-workspace__sub">
                Drop files anywhere in this window, import a whole folder, resume
                from a saved <code className="mono">aigc-human-labels-v1</code>{" "}
                JSON bundle, or scan a local server directory. Work auto-saves
                in your browser.
              </p>
              <div className="empty-workspace__actions">
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <IconFile />
                  Import File(s)
                </button>
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={() => folderInputRef.current?.click()}
                >
                  <IconFolder />
                  Import Folder
                </button>
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={() => setShowServerDir(true)}
                >
                  <IconServer />
                  Server Directory
                </button>
                <button
                  type="button"
                  className="btn btn--secondary"
                  onClick={() => jsonInputRef.current?.click()}
                >
                  <IconUpload />
                  Import Labels JSON
                </button>
              </div>
            </div>
          ) : (
            <>
              {/* Document Header */}
              <div className="card doc-header">
                <div className="doc-header__top">
                  <div style={{ minWidth: 0 }}>
                    <h2 className="doc-header__title">{activeDoc.filename}</h2>
                    <div className="doc-header__meta">
                      {activeDoc.relative_path !== activeDoc.filename && (
                        <span className="mono">{activeDoc.relative_path}</span>
                      )}
                      <span className="source-tag">{activeDoc.format}</span>
                      {activeDoc.pages ? (
                        <span className="mono">{activeDoc.pages}p</span>
                      ) : null}
                      <span>
                        preprocess: <strong className="mono">{activeDoc.preprocess.mode}</strong>
                        {activeDoc.preprocess.applied.length > 0
                          ? ` (${activeDoc.preprocess.applied.join(", ")})`
                          : ""}
                      </span>
                      <span className="mono">
                        {activeDoc.summary.labeled_paragraphs}/
                        {activeDoc.summary.total_paragraphs} ¶ ·{" "}
                        {activeDoc.summary.labeled_clauses}/
                        {activeDoc.summary.total_clauses} clauses
                      </span>
                    </div>
                  </div>

                  <div className="doc-header__nav">
                    {activeDoc.source === "directory" && (
                      <>
                        <span
                          className={`save-indicator${
                            activeSaveState === "saved"
                              ? " save-indicator--saved"
                              : activeSaveState === "error"
                              ? " save-indicator--error"
                              : ""
                          }`}
                        >
                          {activeSaveState === "saving" && "Saving…"}
                          {activeSaveState === "dirty" && "Unsaved"}
                          {activeSaveState === "saved" && (
                            <>
                              <IconCheck /> Saved to disk
                            </>
                          )}
                          {activeSaveState === "error" && "Save error"}
                        </span>
                        <button
                          type="button"
                          className="btn btn--secondary btn--sm"
                          onClick={() => void persistToDisk(activeDoc)}
                          disabled={activeSaveState === "saving"}
                        >
                          <IconSave />
                          Save
                        </button>
                      </>
                    )}

                    <div className="segmented">
                      <button
                        type="button"
                        className={`segmented__btn${viewMode === "focus" ? " is-active" : ""}`}
                        onClick={() => setViewMode("focus")}
                      >
                        Focus
                      </button>
                      <button
                        type="button"
                        className={`segmented__btn${viewMode === "all" ? " is-active" : ""}`}
                        onClick={() => setViewMode("all")}
                      >
                        All ¶
                      </button>
                    </div>

                    <button
                      type="button"
                      className="btn btn--secondary btn--sm"
                      disabled={activeDocIdx <= 0}
                      onClick={() => selectDoc(docs[activeDocIdx - 1].doc_id)}
                      title="Previous document"
                    >
                      <IconChevronLeft />
                      Prev Doc
                    </button>
                    <button
                      type="button"
                      className="btn btn--secondary btn--sm"
                      disabled={activeDocIdx < 0 || activeDocIdx >= docs.length - 1}
                      onClick={() => selectDoc(docs[activeDocIdx + 1].doc_id)}
                      title="Next document"
                    >
                      Next Doc
                      <IconChevronRight />
                    </button>
                  </div>
                </div>

                {/* Paragraph Jump Strip */}
                {activeDoc.paragraphs.length > 0 && (
                  <div className="jump-strip">
                    <span className="jump-strip__label">Paragraphs</span>
                    <button
                      type="button"
                      className="btn btn--ghost btn--xs"
                      disabled={activeParaIdx <= 0}
                      onClick={() => moveParagraph(-1)}
                      title="Previous paragraph ([)"
                    >
                      <IconChevronLeft />
                    </button>
                    {activeDoc.paragraphs.map((p) => {
                      const isCur = p.index === activeParaIdx;
                      const ratedClauses = p.sub_sentences.filter(
                        (s) => s.score !== null
                      ).length;
                      const allClausesDone =
                        ratedClauses === p.sub_sentences.length;
                      const style =
                        p.score !== null ? paraScoreStyle(p.score) : undefined;
                      const partial =
                        !isCur &&
                        ((p.score !== null && !allClausesDone) ||
                          (p.score === null && ratedClauses > 0));
                      return (
                        <button
                          key={p.index}
                          type="button"
                          className={`jump-pill${isCur ? " is-active" : ""}${
                            p.score !== null && allClausesDone ? " is-complete" : ""
                          }`}
                          style={
                            style
                              ? {
                                  backgroundColor: style.bg,
                                  color: style.fg,
                                  borderColor: isCur ? "var(--accent)" : style.border,
                                }
                              : undefined
                          }
                          title={`Paragraph ${p.index + 1}: ${
                            p.score !== null ? `¶ ${p.score}/10` : "unrated"
                          }, ${ratedClauses}/${p.sub_sentences.length} clauses`}
                          onClick={() => {
                            setActiveParaIdx(p.index);
                            setActiveClauseIdx(0);
                            if (viewMode === "all") {
                              document
                                .getElementById(`para-${p.index}`)
                                ?.scrollIntoView({
                                  behavior: "smooth",
                                  block: "center",
                                });
                            }
                          }}
                        >
                          {p.index + 1}
                          {partial && <span className="jump-pill__dot" />}
                        </button>
                      );
                    })}
                    <button
                      type="button"
                      className="btn btn--ghost btn--xs"
                      disabled={activeParaIdx >= activeDoc.paragraphs.length - 1}
                      onClick={() => moveParagraph(1)}
                      title="Next paragraph (])"
                    >
                      <IconChevronRight />
                    </button>
                  </div>
                )}
              </div>

              {/* Paragraph Cards */}
              {activeDoc.paragraphs.length === 0 ? (
                <div className="card panel" style={{ textAlign: "center", color: "var(--ink-muted)" }}>
                  No non-empty paragraphs found after preprocessing.
                </div>
              ) : (
                visibleParagraphs.map((para) => (
                  <ParagraphCard
                    key={`${activeDoc.doc_id}-${para.index}`}
                    paragraph={para}
                    totalParagraphs={activeDoc.paragraphs.length}
                    isActiveParagraph={para.index === activeParaIdx}
                    activeClauseIndex={
                      para.index === activeParaIdx ? activeClauseIdx : 0
                    }
                    onActivateParagraph={(pIdx) => {
                      setActiveParaIdx(pIdx);
                      setActiveClauseIdx(0);
                    }}
                    onSelectClause={(pIdx, cIdx) => {
                      setActiveParaIdx(pIdx);
                      setActiveClauseIdx(cIdx);
                    }}
                    onRateParagraph={handleRateParagraph}
                    onUpdateNote={handleUpdateNote}
                    onRateClause={handleRateClause}
                    onFillClauses={handleFillClauses}
                  />
                ))
              )}

              {/* Focus Mode Prev/Next Footer */}
              {viewMode === "focus" && activeDoc.paragraphs.length > 1 && (
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 12,
                  }}
                >
                  <button
                    type="button"
                    className="btn btn--secondary"
                    disabled={activeParaIdx <= 0}
                    onClick={() => moveParagraph(-1)}
                  >
                    <IconChevronLeft />
                    Previous Paragraph
                  </button>
                  <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                    Paragraph {activeParaIdx + 1} of {activeDoc.paragraphs.length}
                  </span>
                  <button
                    type="button"
                    className="btn btn--primary"
                    disabled={activeParaIdx >= activeDoc.paragraphs.length - 1}
                    onClick={() => moveParagraph(1)}
                  >
                    Next Paragraph
                    <IconChevronRight />
                  </button>
                </div>
              )}

              {/* Shortcut Hint Bar */}
              <div className="card shortcut-bar">
                <div className="shortcut-items">
                  <span>
                    <kbd className="kbd">0</kbd>–<kbd className="kbd">5</kbd> rate clause &amp; advance
                  </span>
                  <span>
                    <kbd className="kbd">←</kbd>
                    <kbd className="kbd">→</kbd> prev / next clause
                  </span>
                  <span>
                    <kbd className="kbd">[</kbd>
                    <kbd className="kbd">]</kbd> prev / next paragraph
                  </span>
                  <span>
                    <kbd className="kbd">Backspace</kbd> / <kbd className="kbd">x</kbd> clear clause
                  </span>
                </div>
                <span style={{ fontSize: 11 }}>
                  Draft auto-saved locally
                </span>
              </div>
            </>
          )}
        </section>
      </main>
    </div>
  );
}
