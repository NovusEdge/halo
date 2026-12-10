import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

const UNUSED_CATALOG = fileURLToPath(new URL("./src/code/unused-catalog.ts", import.meta.url));

// @pierre/diffs imports these lazily, and the bundler would emit a chunk for each of Shiki's ~300 grammars and
// themes (11 MB in a build that is committed). The page registers its own language and theme, so they are never
// loaded and an empty module can stand in for them.
const UNUSED_BY_THE_DIFF = [
  /^shiki\/langs$/,
  /^shiki\/wasm$/,
  /^shiki\/engine\/oniguruma$/,
  /^@pierre\/theming\/themes$/,
  /^@pierre\/highlights\/themes(\/loader)?$/,
  /\/backends\/highlights\.js$/,
];

function dropUnusedDiffCatalogs(): Plugin {
  return {
    name: "drop-unused-diff-catalogs",
    enforce: "pre",
    resolveId(source, importer) {
      const fromTheDiff = importer?.includes("/@pierre/") ?? false;
      return fromTheDiff && UNUSED_BY_THE_DIFF.some((pattern) => pattern.test(source)) ? UNUSED_CATALOG : null;
    },
  };
}

export default defineConfig(({ command }) => ({
  // Relative asset paths: the Space serves the page from a path the build does not know.
  base: "./",
  plugins: [dropUnusedDiffCatalogs(), react(), tailwindcss()],
  // public/ holds dev-only symlinks to a rendered gallery; space.py copies the real one in beside the build.
  publicDir: command === "serve" ? "public" : false,
  // No fallback to index.html in dev: the page asks whether live/ exists and has to get a real 404.
  appType: "mpa",
  build: { outDir: "../space", emptyOutDir: true },
}));
