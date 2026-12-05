// Type-checks a program with the TypeScript compiler and compiles it to JavaScript the runner can
// eval. Runs in a long-lived worker that starts with typescript.js and the library declarations
// prepended (see scripts/build-sandbox.ts), so the compiler loads once. Input: { id, code, language }.
// Output: { id, js, diagnostics: [{ line, message }] } or { id, error }.
"use strict";

/* global ts, SANDBOX_LIBS */
const LIB_DIR = "/lib/";
const MAIN_TS = "/main.ts";
const MAIN_JS = "/main.js";

const OPTIONS = {
  strict: true,
  target: ts.ScriptTarget.ES2022,
  module: ts.ModuleKind.CommonJS,
  esModuleInterop: true,
  noEmit: true,
  skipLibCheck: true,
  allowJs: true,
  checkJs: false,
  types: [],
  lib: ["lib.es2024.d.ts", "lib.webworker.d.ts", "lib.webworker.iterable.d.ts", "lib.webworker.asynciterable.d.ts", "playground.d.ts"],
};

const libFiles = new Map();
function libFile(name) {
  let file = libFiles.get(name);
  if (!file && Object.prototype.hasOwnProperty.call(SANDBOX_LIBS, name)) {
    file = ts.createSourceFile(LIB_DIR + name, SANDBOX_LIBS[name], ts.ScriptTarget.ES2022, true);
    libFiles.set(name, file);
  }
  return file;
}

let previous;

/** TypeScript suggests installing @types/node for Node's globals and modules; that can't help here. */
function explain(message) {
  const name = /^Cannot find (?:name|module) '([^']+)'/.exec(message);
  if (name && /@types\/node|type definitions for node/.test(message)) {
    return `Cannot find '${name[1]}'. It's part of Node, and the playground runs code like a browser, without Node's modules (only node:assert and node:test work).`;
  }
  return message;
}

function check(code, language) {
  const isJs = language === "javascript";
  const main = isJs ? MAIN_JS : MAIN_TS;
  const host = {
    getSourceFile: (fileName) => {
      if (fileName === main) return ts.createSourceFile(main, code, ts.ScriptTarget.ES2022, true);
      if (fileName.startsWith(LIB_DIR)) return libFile(fileName.slice(LIB_DIR.length));
      return undefined;
    },
    getDefaultLibFileName: () => LIB_DIR + "lib.es2024.d.ts",
    getDefaultLibLocation: () => LIB_DIR.slice(0, -1),
    writeFile: () => {},
    getCurrentDirectory: () => "/",
    getDirectories: () => [],
    fileExists: (fileName) => fileName === main || (fileName.startsWith(LIB_DIR) && Object.prototype.hasOwnProperty.call(SANDBOX_LIBS, fileName.slice(LIB_DIR.length))),
    readFile: (fileName) => (fileName === main ? code : SANDBOX_LIBS[fileName.slice(LIB_DIR.length)]),
    getCanonicalFileName: (fileName) => fileName,
    useCaseSensitiveFileNames: () => true,
    getNewLine: () => "\n",
  };
  const program = ts.createProgram({ rootNames: [main], options: OPTIONS, host, oldProgram: previous });
  previous = program;
  const file = program.getSourceFile(main);
  const found = [...program.getSyntacticDiagnostics(file), ...(isJs ? [] : program.getSemanticDiagnostics(file))];
  const diagnostics = found.slice(0, 20).map((d) => ({
    line: d.file && d.start !== undefined ? d.file.getLineAndCharacterOfPosition(d.start).line + 1 : undefined,
    message: explain(ts.flattenDiagnosticMessageText(d.messageText, "\n")),
  }));
  const js = ts.transpileModule(code, {
    fileName: main,
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
  }).outputText;
  return { js, diagnostics };
}

self.onmessage = (event) => {
  const { id, code, language } = event.data;
  try {
    self.postMessage({ id, ...check(code, language) });
  } catch (error) {
    self.postMessage({ id, error: String(error && error.message ? error.message : error) });
  }
};

self.postMessage({ ready: true });
