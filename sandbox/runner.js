// Runs one program in a Web Worker and reports what it printed. A fresh worker runs every program,
// so nothing leaks from one run to the next, and the page can terminate it after a time limit.
// Input: { js } (already compiled to CommonJS). Output: one { done, logs, value?, error? } message.
"use strict";

const logs = [];
let pending = 0;
let failed = null;

function describe(value, depth = 0, seen = new Set()) {
  if (typeof value === "string") return depth === 0 ? value : JSON.stringify(value);
  if (typeof value === "bigint") return `${value}n`;
  if (typeof value === "function") return value.name ? `[Function ${value.name}]` : "[Function]";
  if (typeof value === "symbol") return value.toString();
  if (value === null || typeof value !== "object") return String(value);
  if (seen.has(value)) return "[Circular]";
  if (value instanceof Error) return value.stack && depth === 0 ? `${value.name}: ${value.message}` : `[${value.name}: ${value.message}]`;
  if (value instanceof Date) return Number.isNaN(value.getTime()) ? "Invalid Date" : value.toISOString();
  if (value instanceof RegExp) return String(value);
  if (depth > 4) return Array.isArray(value) ? "[Array]" : "[Object]";
  seen.add(value);
  const inner = (item) => describe(item, depth + 1, seen);
  let text;
  if (Array.isArray(value)) {
    const items = value.slice(0, 100).map(inner);
    if (value.length > 100) items.push(`... ${value.length - 100} more items`);
    text = `[${items.join(", ")}]`;
  } else if (value instanceof Map) {
    text = `Map(${value.size}) {${[...value].map(([k, v]) => `${inner(k)} => ${inner(v)}`).join(", ")}}`;
  } else if (value instanceof Set) {
    text = `Set(${value.size}) {${[...value].map(inner).join(", ")}}`;
  } else if (typeof value.then === "function") {
    text = "Promise { <pending> }";
  } else {
    const name = value.constructor && value.constructor !== Object ? `${value.constructor.name} ` : "";
    const entries = Object.entries(value).map(([k, v]) => `${/^[A-Za-z_$][\w$]*$/.test(k) ? k : JSON.stringify(k)}: ${inner(v)}`);
    text = entries.length ? `${name}{ ${entries.join(", ")} }` : `${name}{}`;
  }
  seen.delete(value);
  return text;
}

function format(args) {
  return args.map((arg) => describe(arg)).join(" ");
}

function log(level) {
  return (...args) => {
    if (logs.length < 500) logs.push({ level, text: format(args) });
    else if (logs.length === 500) logs.push({ level: "warn", text: "... output cut after 500 lines" });
  };
}

self.console = {
  log: log("log"),
  info: log("log"),
  debug: log("log"),
  warn: log("warn"),
  error: log("error"),
  table: (data) => log("log")(data),
};

// Timers count as pending work, so the run waits for them (up to the page's time limit).
const realSetTimeout = self.setTimeout.bind(self);
const realClearTimeout = self.clearTimeout.bind(self);
const realSetInterval = self.setInterval.bind(self);
const realClearInterval = self.clearInterval.bind(self);
const timers = new Set();
self.setTimeout = (fn, ms, ...args) => {
  pending++;
  const id = realSetTimeout(() => {
    timers.delete(id);
    pending--;
    if (typeof fn === "function") fn(...args);
  }, ms);
  timers.add(id);
  return id;
};
self.clearTimeout = (id) => {
  if (timers.delete(id)) pending--;
  realClearTimeout(id);
};
self.setInterval = (fn, ms, ...args) => {
  pending++;
  const id = realSetInterval(fn, ms, ...args);
  timers.add(id);
  return id;
};
self.clearInterval = (id) => {
  if (timers.delete(id)) pending--;
  realClearInterval(id);
};

function fail(error) {
  failed ??= error instanceof Error ? `${error.name}: ${error.message}` : `Uncaught ${describe(error, 1)}`;
}

self.addEventListener("unhandledrejection", (event) => {
  event.preventDefault();
  fail(event.reason);
});
self.addEventListener("error", (event) => {
  event.preventDefault();
  fail(event.error ?? event.message);
});

// node:assert, the parts the model's code uses.
class AssertionError extends Error {
  constructor(message) {
    super(message);
    this.name = "AssertionError";
  }
}

function same(a, b, strict) {
  if (strict ? Object.is(a, b) : a == b) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (strict && Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;
  if (a instanceof Date && b instanceof Date) return a.getTime() === b.getTime();
  if (a instanceof Map && b instanceof Map) {
    return a.size === b.size && [...a].every(([k, v]) => b.has(k) && same(v, b.get(k), strict));
  }
  if (a instanceof Set && b instanceof Set) return a.size === b.size && [...a].every((v) => b.has(v));
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  const keys = Object.keys(a);
  if (keys.length !== Object.keys(b).length) return false;
  return keys.every((key) => Object.prototype.hasOwnProperty.call(b, key) && same(a[key], b[key], strict));
}

function check(ok, message, fallback) {
  if (ok) return;
  if (message instanceof Error) throw message;
  throw new AssertionError(message ?? fallback());
}

function matchesError(error, expected) {
  if (expected === undefined) return true;
  if (typeof expected === "function" && expected.prototype !== undefined && error instanceof expected) return true;
  if (expected instanceof RegExp) return expected.test(String(error && error.message !== undefined ? error.message : error)) || expected.test(String(error));
  if (typeof expected === "function") return expected(error) === true;
  if (typeof expected === "object") return Object.keys(expected).every((key) => same(error[key], expected[key], true));
  return false;
}

function makeAssert(strict) {
  const assert = (value, message) => check(value, message, () => `Expected a truthy value, got ${describe(value, 1)}`);
  const show = (value) => describe(value, 1);
  Object.assign(assert, {
    AssertionError,
    ok: assert,
    equal: (a, b, m) => check(strict ? Object.is(a, b) : a == b, m, () => `Expected ${show(a)} to equal ${show(b)}`),
    notEqual: (a, b, m) => check(strict ? !Object.is(a, b) : a != b, m, () => `Expected ${show(a)} not to equal ${show(b)}`),
    strictEqual: (a, b, m) => check(Object.is(a, b), m, () => `Expected ${show(a)} to strictly equal ${show(b)}`),
    notStrictEqual: (a, b, m) => check(!Object.is(a, b), m, () => `Expected ${show(a)} not to strictly equal ${show(b)}`),
    deepEqual: (a, b, m) => check(same(a, b, strict), m, () => `Expected ${show(a)} to deeply equal ${show(b)}`),
    notDeepEqual: (a, b, m) => check(!same(a, b, strict), m, () => `Expected ${show(a)} not to deeply equal ${show(b)}`),
    deepStrictEqual: (a, b, m) => check(same(a, b, true), m, () => `Expected ${show(a)} to deeply and strictly equal ${show(b)}`),
    notDeepStrictEqual: (a, b, m) => check(!same(a, b, true), m, () => `Expected ${show(a)} not to deeply and strictly equal ${show(b)}`),
    match: (s, re, m) => check(re.test(s), m, () => `Expected ${show(s)} to match ${re}`),
    doesNotMatch: (s, re, m) => check(!re.test(s), m, () => `Expected ${show(s)} not to match ${re}`),
    fail: (m) => check(false, m, () => "Failed"),
    throws: (fn, expected, m) => {
      try {
        fn();
      } catch (error) {
        check(matchesError(error, expected), typeof expected === "string" ? expected : m, () => `The error thrown did not match: ${show(error)}`);
        return;
      }
      check(false, typeof expected === "string" ? expected : m, () => "Missing expected exception");
    },
    doesNotThrow: (fn, m) => {
      try {
        fn();
      } catch (error) {
        check(false, m, () => `Got unwanted exception: ${show(error)}`);
      }
    },
    rejects: async (promiseOrFn, expected, m) => {
      try {
        await (typeof promiseOrFn === "function" ? promiseOrFn() : promiseOrFn);
      } catch (error) {
        check(matchesError(error, expected), typeof expected === "string" ? expected : m, () => `The rejection did not match: ${show(error)}`);
        return;
      }
      check(false, typeof expected === "string" ? expected : m, () => "Missing expected rejection");
    },
    doesNotReject: async (promiseOrFn, m) => {
      try {
        await (typeof promiseOrFn === "function" ? promiseOrFn() : promiseOrFn);
      } catch (error) {
        check(false, m, () => `Got unwanted rejection: ${show(error)}`);
      }
    },
  });
  return assert;
}

const assertModule = makeAssert(false);
assertModule.strict = makeAssert(true);
assertModule.strict.strict = assertModule.strict;

// node:test: each test runs in order, after the program's own code, and reports a line.
const tests = [];
const testModule = (name, fn) => {
  tests.push({ name: typeof name === "function" ? name.name || "test" : name, fn: typeof name === "function" ? name : fn });
};
testModule.test = testModule;
testModule.it = testModule;
testModule.describe = (name, fn) => fn();
testModule.before = testModule.beforeEach = testModule.after = testModule.afterEach = () => {};

async function runTests() {
  let passedCount = 0;
  for (const { name, fn } of tests) {
    try {
      await fn({ name });
      passedCount++;
      logs.push({ level: "log", text: `✓ ${name}` });
    } catch (error) {
      logs.push({ level: "error", text: `✗ ${name}: ${error instanceof Error ? error.message : describe(error, 1)}` });
      fail(new Error(`Test failed: ${name}`));
    }
  }
  if (tests.length) logs.push({ level: "log", text: `${passedCount} of ${tests.length} tests passed` });
}

const MODULES = { assert: assertModule, "node:assert": assertModule, "assert/strict": assertModule.strict, "node:assert/strict": assertModule.strict, "node:test": testModule };

self.require = (name) => {
  if (Object.prototype.hasOwnProperty.call(MODULES, name)) return MODULES[name];
  throw new Error(`"${name}" isn't available in the playground. It runs code like a browser, without Node's modules (only node:assert and node:test work).`);
};
self.module = { exports: {} };
self.exports = self.module.exports;

function waitForTimers(then) {
  // A microtask turn first, so promise callbacks that start timers are counted.
  realSetTimeout(() => (pending > 0 ? waitForTimers(then) : then()), 5);
}

self.onmessage = async (event) => {
  const { js } = event.data;
  let value;
  let hasValue = false;
  try {
    // An indirect eval runs the program as a script; its result is the value of the last expression.
    // The compiler's "use strict" directive would be that value for code that only declares
    // things, so `void 0` follows it: the mode stays strict and the value starts out undefined.
    value = (0, eval)(js.replace(/^(\s*(["'])use strict\2;?)/, "$1 void 0;"));
    if (value && typeof value.then === "function") value = await value;
    hasValue = value !== undefined;
  } catch (error) {
    fail(error);
  }
  if (!failed) await runTests();
  waitForTimers(() => {
    self.postMessage({ done: true, logs, value: hasValue && !failed ? describe(value, 1) : undefined, error: failed ?? undefined });
  });
};
