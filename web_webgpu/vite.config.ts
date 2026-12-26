import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const sharedSrc = path.resolve(__dirname, "../web_shared/src");
const pdfjsDistDir = path.resolve(__dirname, "node_modules/pdfjs-dist");
const PDFJS_ASSET_DIRS = ["cmaps", "standard_fonts"] as const;

function contentTypeForAsset(filePath: string): string {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === ".ttf") return "font/ttf";
  if (ext === ".otf") return "font/otf";
  if (ext === ".woff2") return "font/woff2";
  if (ext === ".wasm") return "application/wasm";
  if (ext === ".js" || ext === ".mjs") return "text/javascript; charset=utf-8";
  return "application/octet-stream";
}

function pdfjsStaticAssetsPlugin(): Plugin {
  let outDir = path.resolve(__dirname, "dist");
  let basePath = "/";

  return {
    name: "pdfjs-static-assets",
    configResolved(config) {
      outDir = path.resolve(config.root, config.build.outDir);
      basePath = config.base.endsWith("/") ? config.base : `${config.base}/`;
    },
    configureServer(server) {
      const prefix = `${basePath}pdfjs/`;
      server.middlewares.use((req, res, next) => {
        const rawUrl = req.url;
        if (!rawUrl) {
          next();
          return;
        }
        const pathname = rawUrl.split("?", 1)[0];
        if (!pathname.startsWith(prefix)) {
          next();
          return;
        }

        const rel = pathname.slice(prefix.length);
        const slashIdx = rel.indexOf("/");
        if (slashIdx <= 0) {
          next();
          return;
        }

        const bucket = rel.slice(0, slashIdx);
        if (!(PDFJS_ASSET_DIRS as readonly string[]).includes(bucket)) {
          next();
          return;
        }

        let decodedRel: string;
        try {
          decodedRel = decodeURIComponent(rel.slice(slashIdx + 1));
        } catch {
          res.statusCode = 400;
          res.end("Bad Request");
          return;
        }
        if (!decodedRel || decodedRel.includes("\0")) {
          res.statusCode = 400;
          res.end("Bad Request");
          return;
        }

        const allowedRoot = path.resolve(pdfjsDistDir, bucket);
        const target = path.resolve(allowedRoot, decodedRel);
        if (!target.startsWith(allowedRoot + path.sep)) {
          res.statusCode = 403;
          res.end("Forbidden");
          return;
        }

        let stat: fs.Stats;
        try {
          stat = fs.statSync(target);
        } catch {
          res.statusCode = 404;
          res.end("Not Found");
          return;
        }
        if (!stat.isFile()) {
          res.statusCode = 404;
          res.end("Not Found");
          return;
        }

        res.setHeader("Content-Type", contentTypeForAsset(target));
        res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
        res.setHeader("Cache-Control", "public, max-age=604800");
        fs.createReadStream(target).pipe(res);
      });
    },
    closeBundle() {
      for (const bucket of PDFJS_ASSET_DIRS) {
        const src = path.join(pdfjsDistDir, bucket);
        if (!fs.existsSync(src)) continue;
        const dest = path.join(outDir, "pdfjs", bucket);
        fs.mkdirSync(dest, { recursive: true });
        fs.cpSync(src, dest, { recursive: true, force: true });
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), pdfjsStaticAssetsPlugin()],
  resolve: {
    alias: {
      "@shared": sharedSrc,
    },
    dedupe: ["react", "react-dom"],
  },
  server: {
    fs: {
      allow: [path.resolve(__dirname, "..")],
    },
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  preview: {
    headers: {
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["@huggingface/transformers"],
  },
  build: {
    target: "es2022",
  },
});
