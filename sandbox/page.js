// The sandbox page's own script. The app sends { id, code, language, timeoutMs } (native: through
// injectJavaScript calling window.__sandboxReceive; web: postMessage to this iframe) and gets back
// { id, result }. A program is type-checked and compiled by the checker worker, then run by a fresh
// runner worker, which is terminated if it runs past the time limit (an infinite loop, say).
"use strict";

/* global CHECKER_SOURCE, RUNNER_SOURCE */
(function () {
  function reply(message) {
    const text = JSON.stringify(message);
    if (window.ReactNativeWebView) window.ReactNativeWebView.postMessage(text);
    else window.parent.postMessage(text, "*");
  }

  function workerFrom(source) {
    const url = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
    const worker = new Worker(url);
    URL.revokeObjectURL(url);
    return worker;
  }

  let checker = null;
  const checks = new Map();
  let nextCheck = 1;

  function startChecker() {
    checker = workerFrom(CHECKER_SOURCE);
    checker.onmessage = (event) => {
      const { id } = event.data;
      const waiting = checks.get(id);
      if (!waiting) return;
      checks.delete(id);
      waiting(event.data);
    };
    checker.onerror = (event) => {
      event.preventDefault();
      const message = event.message || "The type checker failed to start.";
      checks.forEach((waiting) => waiting({ error: message }));
      checks.clear();
      checker = null;
    };
  }

  function compile(code, language) {
    if (!checker) startChecker();
    const id = nextCheck++;
    return new Promise((resolve) => {
      checks.set(id, resolve);
      checker.postMessage({ id, code, language });
    });
  }

  function execute(js, timeoutMs) {
    return new Promise((resolve) => {
      const worker = workerFrom(RUNNER_SOURCE);
      const timer = setTimeout(() => {
        worker.terminate();
        resolve({ logs: [], timedOut: true });
      }, timeoutMs);
      worker.onmessage = (event) => {
        if (!event.data.done) return;
        clearTimeout(timer);
        worker.terminate();
        resolve(event.data);
      };
      worker.onerror = (event) => {
        event.preventDefault();
        clearTimeout(timer);
        worker.terminate();
        resolve({ logs: [], error: event.message || "The program crashed." });
      };
      worker.postMessage({ js });
    });
  }

  async function handle({ id, code, language, timeoutMs, run }) {
    const started = performance.now();
    let result;
    try {
      const compiled = await compile(code, language);
      if (compiled.error) {
        result = { status: "error", logs: [], error: `Couldn't check the code: ${compiled.error}`, typeErrors: [] };
      } else if (run === false) {
        result = { status: compiled.diagnostics.length ? "typeError" : "ok", logs: [], typeErrors: compiled.diagnostics };
      } else {
        const ranAt = performance.now();
        const outcome = await execute(compiled.js, timeoutMs || 5000);
        const ms = Math.round(performance.now() - ranAt);
        const typeErrors = compiled.diagnostics;
        const status = outcome.timedOut ? "timeout" : outcome.error ? "error" : typeErrors.length ? "typeError" : "ok";
        result = { status, logs: outcome.logs, value: outcome.value, error: outcome.error, typeErrors, ms };
      }
    } catch (error) {
      result = { status: "error", logs: [], error: String(error && error.message ? error.message : error), typeErrors: [] };
    }
    result.totalMs = Math.round(performance.now() - started);
    reply({ id, result });
  }

  window.__sandboxReceive = (message) => {
    handle(message);
  };
  window.addEventListener("message", (event) => {
    if (typeof event.data !== "string") return;
    try {
      const message = JSON.parse(event.data);
      if (message && message.sandbox) handle(message);
    } catch {
      // Not ours.
    }
  });

  // Load the compiler now, so the first check doesn't wait for it.
  startChecker();
  reply({ ready: true });
})();
