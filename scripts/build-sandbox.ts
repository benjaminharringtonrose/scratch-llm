// Builds assets/sandbox.html, the page the app runs code in: sandbox/page.js, plus the checker worker
// (the TypeScript compiler, its library declarations and sandbox/checker.js) and the runner worker
// (sandbox/runner.js) as sources the page starts workers from. Generated (and gitignored), since it
// embeds node_modules/typescript; `npm install` runs it.
//
//   npx tsx scripts/build-sandbox.ts

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const tsLib = join(root, "node_modules", "typescript", "lib");
const read = (path: string) => readFileSync(path, "utf8");

/** The library files the checker's `lib` option names, and every file they reference. */
function libraries(names: string[]): Record<string, string> {
  const files: Record<string, string> = {};
  const queue = [...names];
  while (queue.length > 0) {
    const name = queue.shift()!;
    if (files[name] !== undefined) continue;
    const text = read(join(tsLib, name));
    files[name] = text;
    for (const match of text.matchAll(/\/\/\/\s*<reference\s+lib="([^"]+)"/g)) {
      queue.push(`lib.${match[1].toLowerCase()}.d.ts`);
    }
  }
  return files;
}

const libs = {
  ...libraries([
    "lib.es2024.d.ts",
    "lib.webworker.d.ts",
    "lib.webworker.iterable.d.ts",
    "lib.webworker.asynciterable.d.ts",
  ]),
  "playground.d.ts": read(join(root, "sandbox", "playground.d.ts")),
};

/** A JavaScript string literal that is safe inside an HTML script element. */
const literal = (text: string) => JSON.stringify(text).replace(/</g, "\\u003c");

const checker = `const SANDBOX_LIBS = ${JSON.stringify(libs)};\n${read(join(tsLib, "typescript.js"))}\n${read(join(root, "sandbox", "checker.js"))}`;
const runner = read(join(root, "sandbox", "runner.js"));

const html = `<!doctype html>
<html>
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Scratch sandbox</title></head>
<body>
<script>
const CHECKER_SOURCE = ${literal(checker)};
const RUNNER_SOURCE = ${literal(runner)};
</script>
<script>
${read(join(root, "sandbox", "page.js")).replace(/<\/script/gi, "<\\/script")}
</script>
</body>
</html>
`;

const out = join(root, "assets", "sandbox.html");
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, html);
console.log(`wrote ${out}: ${(html.length / 1e6).toFixed(1)} MB, ${Object.keys(libs).length} library files`);
