// Types for the modules the playground provides (sandbox/runner.js). Everything else is a browser
// worker: lib.es2024 and lib.webworker.

interface PlaygroundAssert {
  (value: unknown, message?: string | Error): asserts value;
  ok(value: unknown, message?: string | Error): asserts value;
  equal(actual: unknown, expected: unknown, message?: string | Error): void;
  notEqual(actual: unknown, expected: unknown, message?: string | Error): void;
  strictEqual<T>(actual: unknown, expected: T, message?: string | Error): asserts actual is T;
  notStrictEqual(actual: unknown, expected: unknown, message?: string | Error): void;
  deepEqual(actual: unknown, expected: unknown, message?: string | Error): void;
  notDeepEqual(actual: unknown, expected: unknown, message?: string | Error): void;
  deepStrictEqual<T>(actual: unknown, expected: T, message?: string | Error): asserts actual is T;
  notDeepStrictEqual(actual: unknown, expected: unknown, message?: string | Error): void;
  match(value: string, regExp: RegExp, message?: string | Error): void;
  doesNotMatch(value: string, regExp: RegExp, message?: string | Error): void;
  fail(message?: string | Error): never;
  throws(block: () => unknown, error?: RegExp | Function | object | string, message?: string | Error): void;
  doesNotThrow(block: () => unknown, message?: string | Error): void;
  rejects(block: Promise<unknown> | (() => Promise<unknown>), error?: RegExp | Function | object | string, message?: string | Error): Promise<void>;
  doesNotReject(block: Promise<unknown> | (() => Promise<unknown>), message?: string | Error): Promise<void>;
  AssertionError: new (message?: string) => Error;
  strict: PlaygroundAssert;
}

declare module "node:assert" {
  const assert: PlaygroundAssert;
  export = assert;
}

declare module "assert" {
  const assert: PlaygroundAssert;
  export = assert;
}

declare module "node:assert/strict" {
  const assert: PlaygroundAssert;
  export = assert;
}

declare module "assert/strict" {
  const assert: PlaygroundAssert;
  export = assert;
}

declare module "node:test" {
  type TestFn = (context: { name: string }) => void | Promise<void>;
  interface Test {
    (name: string, fn: TestFn): void;
    (fn: TestFn): void;
    test: Test;
    it: Test;
    describe(name: string, fn: () => void): void;
    before(fn: () => void | Promise<void>): void;
    after(fn: () => void | Promise<void>): void;
    beforeEach(fn: () => void | Promise<void>): void;
    afterEach(fn: () => void | Promise<void>): void;
  }
  const test: Test;
  export = test;
}
