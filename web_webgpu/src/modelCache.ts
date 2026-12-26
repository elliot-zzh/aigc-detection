import type { WebGPUCacheInfo } from "@shared/adapter";

const CACHE_NAME = "aigc-detect-model-cache-v1";

interface OpfsCacheMeta {
  url: string;
  size: number;
  contentType: string;
  cachedAt: number;
}

interface SyncAccessHandleLike {
  truncate: (newSize: number) => void;
  write: (
    buffer: ArrayBufferView,
    options?: { at?: number },
  ) => number;
  flush: () => void;
  close: () => void;
}

interface OpfsFileHandleLike extends FileSystemFileHandle {
  createSyncAccessHandle?: () => Promise<SyncAccessHandleLike>;
}

interface OpfsDirHandleLike extends FileSystemDirectoryHandle {
  entries?: () => AsyncIterableIterator<[string, FileSystemHandle]>;
}

function normalizeCacheKey(request: RequestInfo | URL): string {
  if (typeof request === "string") return request;
  if (request instanceof URL) return request.toString();
  return request.url;
}

function isHttpUrl(key: string): boolean {
  return /^https?:\/\//i.test(key);
}

function fnv1aHex(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch ^ (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return (
    (h1 >>> 0).toString(16).padStart(8, "0") +
    (h2 >>> 0).toString(16).padStart(8, "0")
  );
}

async function hashUrl(url: string): Promise<string> {
  if (
    typeof crypto !== "undefined" &&
    crypto.subtle &&
    typeof crypto.subtle.digest === "function"
  ) {
    try {
      const encoded = new TextEncoder().encode(url);
      const digest = await crypto.subtle.digest("SHA-256", encoded);
      const bytes = new Uint8Array(digest);
      let hex = "";
      for (let i = 0; i < bytes.length; i += 1) {
        hex += bytes[i].toString(16).padStart(2, "0");
      }
      return hex;
    } catch {
      // Fallback below
    }
  }
  return `fnv_${fnv1aHex(url)}`;
}

async function openOpfsDir(): Promise<OpfsDirHandleLike | null> {
  if (
    typeof navigator === "undefined" ||
    !navigator.storage ||
    typeof navigator.storage.getDirectory !== "function"
  ) {
    return null;
  }
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle(CACHE_NAME, { create: true });
    return dir as OpfsDirHandleLike;
  } catch {
    return null;
  }
}

async function openCacheApi(): Promise<Cache | null> {
  if (typeof caches === "undefined" || typeof caches.open !== "function") {
    return null;
  }
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

async function writeBytesToFileHandle(
  handle: OpfsFileHandleLike,
  bytes: Uint8Array<ArrayBuffer>,
): Promise<void> {
  if (typeof handle.createSyncAccessHandle === "function") {
    let access: SyncAccessHandleLike | null = null;
    try {
      access = await handle.createSyncAccessHandle();
      access.truncate(0);
      let offset = 0;
      while (offset < bytes.byteLength) {
        const view =
          offset === 0 ? bytes : bytes.subarray(offset);
        const written = access.write(view, { at: offset });
        if (written <= 0) {
          throw new Error("OPFS sync write returned 0 bytes");
        }
        offset += written;
      }
      access.flush();
      return;
    } finally {
      if (access) {
        try {
          access.close();
        } catch {
          // ignore close error
        }
      }
    }
  }

  const writable = await handle.createWritable();
  try {
    await writable.write(bytes);
    await writable.close();
  } catch (err) {
    try {
      await writable.abort();
    } catch {
      // ignore abort error
    }
    throw err;
  }
}

async function writeTextToFileHandle(
  handle: OpfsFileHandleLike,
  text: string,
): Promise<void> {
  const encoded = new TextEncoder().encode(text) as Uint8Array<ArrayBuffer>;
  await writeBytesToFileHandle(handle, encoded);
}

export interface PersistentModelCache {
  match: (request: RequestInfo | URL) => Promise<Response | undefined>;
  put: (request: RequestInfo | URL, response: Response) => Promise<void>;
  getSummary: (baseResolveUrl: string) => Promise<WebGPUCacheInfo>;
  clearPrefix: (baseResolveUrl: string) => Promise<void>;
}

export function createPersistentModelCache(options?: {
  onHit?: (url: string) => void;
}): PersistentModelCache {
  let opfsDirPromise: Promise<OpfsDirHandleLike | null> | null = null;
  let persistRequested = false;

  const getOpfsDir = (): Promise<OpfsDirHandleLike | null> => {
    if (!opfsDirPromise) {
      opfsDirPromise = openOpfsDir();
    }
    return opfsDirPromise;
  };

  const requestPersistOnce = (): void => {
    if (persistRequested) return;
    persistRequested = true;
    if (
      typeof navigator !== "undefined" &&
      navigator.storage &&
      typeof navigator.storage.persist === "function"
    ) {
      void navigator.storage.persist().catch(() => false);
    }
  };

  const matchOpfs = async (url: string): Promise<Response | undefined> => {
    const dir = await getOpfsDir();
    if (!dir) return undefined;

    const hash = await hashUrl(url);
    try {
      const metaHandle = await dir.getFileHandle(`${hash}.meta.json`);
      const metaFile = await metaHandle.getFile();
      const meta = JSON.parse(await metaFile.text()) as Partial<OpfsCacheMeta>;
      if (
        meta.url !== url ||
        typeof meta.size !== "number" ||
        !Number.isFinite(meta.size) ||
        meta.size < 0
      ) {
        return undefined;
      }
      const binHandle = await dir.getFileHandle(`${hash}.bin`);
      const binFile = await binHandle.getFile();
      if (binFile.size !== meta.size) {
        return undefined;
      }
      options?.onHit?.(url);
      return new Response(binFile, {
        status: 200,
        headers: {
          "Content-Type": meta.contentType || "application/octet-stream",
          "Content-Length": String(binFile.size),
        },
      });
    } catch {
      return undefined;
    }
  };

  const putOpfs = async (
    url: string,
    bytes: Uint8Array<ArrayBuffer>,
    contentType: string,
  ): Promise<boolean> => {
    const dir = await getOpfsDir();
    if (!dir) return false;

    requestPersistOnce();
    const hash = await hashUrl(url);
    try {
      // Atomic commit order: write binary payload first, metadata file last.
      const binHandle = (await dir.getFileHandle(`${hash}.bin`, {
        create: true,
      })) as OpfsFileHandleLike;
      await writeBytesToFileHandle(binHandle, bytes);

      const meta: OpfsCacheMeta = {
        url,
        size: bytes.byteLength,
        contentType,
        cachedAt: Date.now(),
      };
      const metaHandle = (await dir.getFileHandle(`${hash}.meta.json`, {
        create: true,
      })) as OpfsFileHandleLike;
      await writeTextToFileHandle(metaHandle, JSON.stringify(meta));
      return true;
    } catch {
      try {
        await dir.removeEntry(`${hash}.meta.json`);
      } catch {
        // ignore
      }
      return false;
    }
  };

  const matchCacheApi = async (url: string): Promise<Response | undefined> => {
    const cache = await openCacheApi();
    if (!cache) return undefined;
    try {
      const hit = await cache.match(url);
      if (hit) {
        options?.onHit?.(url);
        return hit;
      }
    } catch {
      // ignore
    }
    return undefined;
  };

  const putCacheApi = async (
    url: string,
    bytes: Uint8Array<ArrayBuffer>,
    contentType: string,
  ): Promise<void> => {
    const cache = await openCacheApi();
    if (!cache) return;
    requestPersistOnce();
    try {
      await cache.put(
        url,
        new Response(bytes, {
          status: 200,
          headers: {
            "Content-Type": contentType,
            "Content-Length": String(bytes.byteLength),
          },
        }),
      );
    } catch {
      // ignore quota/security errors
    }
  };

  return {
    match: async (request) => {
      const key = normalizeCacheKey(request);
      if (!isHttpUrl(key)) return undefined;
      const opfsHit = await matchOpfs(key);
      if (opfsHit) return opfsHit;
      return matchCacheApi(key);
    },

    put: async (request, response) => {
      const key = normalizeCacheKey(request);
      if (!isHttpUrl(key) || response.status !== 200) return;

      const contentType =
        response.headers.get("Content-Type") || "application/octet-stream";
      const arrayBuf = await response.arrayBuffer();
      const bytes = new Uint8Array(arrayBuf);

      const storedOpfs = await putOpfs(key, bytes, contentType);
      if (!storedOpfs) {
        await putCacheApi(key, bytes, contentType);
      }
    },

    getSummary: async (baseResolveUrl) => {
      const dir = await getOpfsDir();
      if (dir && typeof dir.entries === "function") {
        let totalBytes = 0;
        let fileCount = 0;
        let hasOnnx = false;
        try {
          for await (const [name, handle] of dir.entries()) {
            if (handle.kind !== "file" || !name.endsWith(".meta.json")) {
              continue;
            }
            try {
              const metaFile = await (handle as FileSystemFileHandle).getFile();
              const meta = JSON.parse(
                await metaFile.text(),
              ) as Partial<OpfsCacheMeta>;
              if (
                typeof meta.url !== "string" ||
                !meta.url.startsWith(baseResolveUrl) ||
                typeof meta.size !== "number"
              ) {
                continue;
              }
              const hash = name.slice(0, -".meta.json".length);
              const binHandle = await dir.getFileHandle(`${hash}.bin`);
              const binFile = await binHandle.getFile();
              if (binFile.size !== meta.size) {
                continue;
              }
              totalBytes += binFile.size;
              fileCount += 1;
              if (/\.onnx(?:$|\?)/i.test(meta.url)) {
                hasOnnx = true;
              }
            } catch {
              // skip corrupt/incomplete entry
            }
          }
          if (fileCount > 0) {
            return {
              cached: hasOnnx,
              totalBytes,
              fileCount,
              backend: "opfs",
            };
          }
        } catch {
          // fall through to Cache API check
        }
      }

      const cache = await openCacheApi();
      if (cache) {
        let totalBytes = 0;
        let fileCount = 0;
        let hasOnnx = false;
        try {
          const keys = await cache.keys();
          for (const req of keys) {
            if (!req.url.startsWith(baseResolveUrl)) continue;
            const res = await cache.match(req);
            if (!res) continue;
            const len = Number(res.headers.get("Content-Length") ?? "0");
            const size =
              Number.isFinite(len) && len > 0
                ? len
                : (await res.clone().arrayBuffer()).byteLength;
            totalBytes += size;
            fileCount += 1;
            if (/\.onnx(?:$|\?)/i.test(req.url)) {
              hasOnnx = true;
            }
          }
          if (fileCount > 0) {
            return {
              cached: hasOnnx,
              totalBytes,
              fileCount,
              backend: "cache-api",
            };
          }
        } catch {
          // ignore
        }
      }

      return {
        cached: false,
        totalBytes: 0,
        fileCount: 0,
        backend: dir ? "opfs" : cache ? "cache-api" : "none",
      };
    },

    clearPrefix: async (baseResolveUrl) => {
      const dir = await getOpfsDir();
      if (dir && typeof dir.entries === "function") {
        const toRemove: string[] = [];
        try {
          for await (const [name, handle] of dir.entries()) {
            if (handle.kind !== "file" || !name.endsWith(".meta.json")) {
              continue;
            }
            try {
              const metaFile = await (handle as FileSystemFileHandle).getFile();
              const meta = JSON.parse(
                await metaFile.text(),
              ) as Partial<OpfsCacheMeta>;
              if (
                typeof meta.url === "string" &&
                meta.url.startsWith(baseResolveUrl)
              ) {
                const hash = name.slice(0, -".meta.json".length);
                toRemove.push(`${hash}.meta.json`, `${hash}.bin`);
              }
            } catch {
              // skip unreadable
            }
          }
          for (const entryName of toRemove) {
            try {
              await dir.removeEntry(entryName);
            } catch {
              // ignore
            }
          }
        } catch {
          // ignore
        }
      }

      const cache = await openCacheApi();
      if (cache) {
        try {
          const keys = await cache.keys();
          for (const req of keys) {
            if (req.url.startsWith(baseResolveUrl)) {
              await cache.delete(req);
            }
          }
        } catch {
          // ignore
        }
      }
    },
  };
}
