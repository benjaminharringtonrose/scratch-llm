/**
 * Runs TypeScript and JavaScript in the sandbox page (assets/sandbox.html, built from sandbox/ by
 * scripts/build-sandbox.ts). The page lives in a hidden WebView (an iframe on web) that
 * `SandboxHost` mounts once at the root of the app; this module is the app's side of the
 * conversation with it. Code is type-checked by the real TypeScript compiler, then run in a fresh
 * Web Worker that is terminated after a time limit, so a bad program can't hang the app.
 */

export type RunLanguage = "typescript" | "javascript";

export type RunStatus = "ok" | "typeError" | "error" | "timeout";

export type LogLine = { level: "log" | "warn" | "error"; text: string };

export type TypeError = { line?: number; message: string };

export type RunResult = {
  status: RunStatus;
  logs: LogLine[];
  /** The value of the last expression, when it has one. */
  value?: string;
  error?: string;
  typeErrors: TypeError[];
  /** How long the program ran, without type checking. */
  ms?: number;
  /** The sandbox itself failed (it didn't answer or crashed), so this says nothing about the code. */
  unavailable?: boolean;
};

const ALIASES: Record<string, RunLanguage> = {
  ts: "typescript",
  typescript: "typescript",
  js: "javascript",
  javascript: "javascript",
  mjs: "javascript",
  cjs: "javascript",
  node: "javascript",
};

/** The language to run a fenced block as, or null for one the playground can't run (tsx, python...). */
export function runnableLanguage(fence: string): RunLanguage | null {
  return ALIASES[fence.trim().toLowerCase()] ?? null;
}

export const passed = (result: RunResult) => result.status === "ok";

/** A one-line description of a result, for badges and the chat's retry status. */
export function summary(result: RunResult): string {
  switch (result.status) {
    case "ok":
      return "Runs";
    case "typeError":
      return result.typeErrors.length === 1 ? "Type error" : `${result.typeErrors.length} type errors`;
    case "timeout":
      return "Timed out";
    default:
      return "Throws an error";
  }
}

/** The problem in a failed result, as the user (or the model) should read it. */
export function problem(result: RunResult): string | null {
  if (result.status === "timeout") return "It didn't finish within the time limit (an infinite loop?).";
  if (result.status === "error") return result.error ?? "It threw an error.";
  if (result.status === "typeError") {
    return result.typeErrors.map((e) => (e.line ? `Line ${e.line}: ${e.message}` : e.message)).join("\n");
  }
  return null;
}

type Request = { id: number; code: string; language: RunLanguage; timeoutMs: number };
type Send = (request: Request) => void;

let send: Send | null = null;
let nextId = 1;
const queued: Request[] = [];
const waiting = new Map<number, { resolve: (result: RunResult) => void; timer: ReturnType<typeof setTimeout> }>();

/** How long a request may take beyond its own time limit: loading the compiler the first time. */
const STARTUP_ALLOWANCE_MS = 30000;

/** Called by `SandboxHost` when its page is ready (and with null when it goes away). */
export function attachSandbox(next: Send | null) {
  send = next;
  if (!send) return;
  while (queued.length > 0) send(queued.shift()!);
}

/** Called by `SandboxHost` for every message from the page. */
export function receiveFromSandbox(message: { id?: number; result?: RunResult }) {
  if (message.id === undefined || !message.result) return;
  const entry = waiting.get(message.id);
  if (!entry) return;
  waiting.delete(message.id);
  clearTimeout(entry.timer);
  entry.resolve(message.result);
}

/** Fails every request in flight, after the page crashed or reloaded. */
export function failPending(reason: string) {
  for (const [id, entry] of waiting) {
    clearTimeout(entry.timer);
    entry.resolve({ status: "error", logs: [], error: reason, typeErrors: [], unavailable: true });
    waiting.delete(id);
  }
}

export function runCode(code: string, language: RunLanguage, timeoutMs = 5000): Promise<RunResult> {
  const request: Request = { id: nextId++, code, language, timeoutMs };
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      waiting.delete(request.id);
      resolve({ status: "error", logs: [], error: "The playground didn't answer. Try again.", typeErrors: [], unavailable: true });
    }, timeoutMs + STARTUP_ALLOWANCE_MS);
    waiting.set(request.id, { resolve, timer });
    if (send) send(request);
    else queued.push(request);
  });
}

/** Badge checks are shorter than playground runs: they only need to know whether the code runs. */
const CHECK_TIMEOUT_MS = 3000;
const checks = new Map<string, Promise<RunResult>>();
const checked = new Map<string, RunResult>();

/** Runs a chat code block once and remembers the result, so every view of it agrees. */
export function checkCode(code: string, language: RunLanguage): Promise<RunResult> {
  const key = `${language}\n${code}`;
  let check = checks.get(key);
  if (!check) {
    check = runCode(code, language, CHECK_TIMEOUT_MS).then((result) => {
      if (result.unavailable) checks.delete(key);
      else checked.set(key, result);
      return result;
    });
    checks.set(key, check);
  }
  return check;
}

/** A finished check's result, if there is one: lets a badge render without a flash of "Checking". */
export function checkedResult(code: string, language: RunLanguage): RunResult | undefined {
  return checked.get(`${language}\n${code}`);
}
