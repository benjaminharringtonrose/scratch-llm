// Builds assets/editor.html, the playground's code editor: sandbox/editor.ts and CodeMirror bundled
// into one page that works offline. Generated (and gitignored); `npm install` runs it.
//
//   npx tsx scripts/build-editor.ts

import { buildSync } from "esbuild";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { colors } from "../src/theme/colors";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");

const bundle = buildSync({
  entryPoints: [join(root, "sandbox", "editor.ts")],
  bundle: true,
  minify: true,
  format: "iife",
  target: ["safari15", "chrome100"],
  write: false,
  legalComments: "none",
});
const script = bundle.outputFiles[0].text.replace(/<\/script/gi, "<\\/script");

const html = `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
<title>Scratch editor</title>
<style>
html, body { margin: 0; padding: 0; background: ${colors.codeBlock}; overflow: hidden; -webkit-text-size-adjust: 100%; }
body { touch-action: manipulation; -webkit-tap-highlight-color: transparent; }
#editor { min-height: 100vh; }
</style>
</head>
<body>
<div id="editor"></div>
<script>${script}</script>
</body>
</html>
`;

const out = join(root, "assets", "editor.html");
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, html);
console.log(`wrote ${out}: ${(html.length / 1e3).toFixed(0)} KB`);
