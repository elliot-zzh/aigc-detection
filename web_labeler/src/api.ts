import type {
  LabelBundle,
  LabelerConfig,
  LabelRecord,
  LoadResponse,
  PreprocessMode,
  SaveResponse,
  ScanResponse,
} from "./types";

async function parseError(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: unknown; message?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (typeof body.message === "string") return body.message;
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed (${res.status})`;
}

export async function fetchConfig(): Promise<LabelerConfig> {
  const res = await fetch("/api/labeler/config");
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as LabelerConfig;
}

export async function preprocessFile(
  file: File,
  mode: PreprocessMode,
  relativePath?: string
): Promise<LabelRecord> {
  const form = new FormData();
  form.append("file", file);
  form.append("mode", mode);
  if (relativePath) {
    form.append("relative_path", relativePath);
  }
  const res = await fetch("/api/labeler/preprocess", {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as LabelRecord;
}

export async function preprocessPastedText(
  text: string,
  filename: string,
  mode: PreprocessMode
): Promise<LabelRecord> {
  const res = await fetch("/api/labeler/preprocess", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, filename, relative_path: filename, mode }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as LabelRecord;
}

export async function scanDirectory(
  inputDir: string,
  outputDir: string,
  mode: PreprocessMode
): Promise<ScanResponse> {
  const res = await fetch("/api/labeler/directory/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      input_dir: inputDir,
      output_dir: outputDir,
      mode,
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as ScanResponse;
}

export async function loadDirectoryFile(
  inputDir: string,
  relativePath: string,
  outputDir: string,
  mode: PreprocessMode
): Promise<LoadResponse> {
  const res = await fetch("/api/labeler/directory/load", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      input_dir: inputDir,
      relative_path: relativePath,
      output_dir: outputDir,
      mode,
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as LoadResponse;
}

export async function saveDirectoryRecord(
  outputDir: string,
  record: LabelRecord
): Promise<SaveResponse> {
  const res = await fetch("/api/labeler/directory/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ output_dir: outputDir, record }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as SaveResponse;
}

export async function exportDirectoryBundle(
  outputDir: string,
  annotator: string
): Promise<LabelBundle> {
  const res = await fetch("/api/labeler/directory/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ output_dir: outputDir, annotator }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as LabelBundle;
}
