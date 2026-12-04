=== async-await-basics
ask: How does async/await work in TypeScript?
ask: Explain promises and async await simply.
ask: what is the difference between a promise and async await
--- answer
A `Promise` is a value that will be ready later, like the result of a network request. `async` and `await` let you write code that waits for promises as if it ran top to bottom:

```typescript
function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function loadGreeting(name: string): Promise<string> {
  await delay(10);
  return `Hello, ${name}`;
}

function loadGreetingWithThen(name: string): Promise<string> {
  return delay(10).then(() => `Hello, ${name}`);
}
```

- An `async` function always returns a `Promise`. Returning a `string` from it gives a `Promise<string>`.
- `await` pauses the function until the promise settles, then gives you its value. It only works inside an `async` function (or at the top level of a module).
- The two functions above do the same thing. `async`/`await` is just easier to read than chaining `.then`, especially with several steps or with `if` statements and loops in between.

Waiting doesn't block the program: while `loadGreeting` waits, other code keeps running.
--- test
(async () => {
  assert.equal(await loadGreeting("Ana"), "Hello, Ana");
  assert.equal(await loadGreetingWithThen("Bo"), "Hello, Bo");
})();

=== fetch-json-typed
ask: How do I fetch JSON from an API in TypeScript with types?
ask: typescript fetch example with error handling
ask: Write a TypeScript function that gets a user from an API.
--- answer
`fetch` returns a `Response`; check `ok` (fetch doesn't throw on 404 or 500), then parse the body. `response.json()` returns `Promise<any>`, so give the result a type:

```typescript
interface User {
  id: number;
  name: string;
  email: string;
}

async function getUser(id: number): Promise<User> {
  const response = await fetch(`https://api.example.com/users/${id}`);
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status} ${response.statusText}`);
  }
  return (await response.json()) as User;
}
```

Calling it:

```typescript
async function showUser(id: number): Promise<string> {
  try {
    const user = await getUser(id);
    return `${user.name} <${user.email}>`;
  } catch (error) {
    return `Could not load user ${id}: ${error instanceof Error ? error.message : String(error)}`;
  }
}
```

The `as User` is a promise to the compiler, not a check: if the API sends something else, TypeScript won't notice. For data you don't control, validate it at runtime, for example with a library like Zod, or with a type guard that checks the fields.
--- test
const realFetch = globalThis.fetch;
globalThis.fetch = (async (url: string) => {
  if (url.endsWith("/1")) return new Response(JSON.stringify({ id: 1, name: "Ana", email: "ana@example.com" }));
  return new Response("missing", { status: 404, statusText: "Not Found" });
}) as typeof fetch;
(async () => {
  assert.equal(await showUser(1), "Ana <ana@example.com>");
  assert.equal(await showUser(2), "Could not load user 2: Request failed: 404 Not Found");
  globalThis.fetch = realFetch;
})();

=== promise-all
ask: How do I run several async calls at the same time in TypeScript?
ask: Promise.all vs await in a loop
ask: my async loop is slow, how do I make the requests run in parallel?
--- answer
`await` inside a loop waits for each call to finish before starting the next. If the calls don't depend on each other, start them all and wait for them together with `Promise.all`:

```typescript
function fetchScore(player: string): Promise<number> {
  return new Promise((resolve) => setTimeout(() => resolve(player.length * 10), 20));
}

async function scoresOneByOne(players: string[]): Promise<number[]> {
  const scores: number[] = [];
  for (const player of players) {
    scores.push(await fetchScore(player));
  }
  return scores;
}

async function scoresTogether(players: string[]): Promise<number[]> {
  return Promise.all(players.map((player) => fetchScore(player)));
}
```

With 10 players at 20 ms each, `scoresOneByOne` takes about 200 ms and `scoresTogether` about 20 ms. `Promise.all` keeps the results in the same order as the input.

If any promise rejects, `Promise.all` rejects right away. When you want every result, even if some fail, use `Promise.allSettled`, which gives you `{ status: "fulfilled", value }` or `{ status: "rejected", reason }` for each one.
--- test
(async () => {
  const players = ["ana", "bo", "cy", "dee", "ed"];
  let start = Date.now();
  const slow = await scoresOneByOne(players);
  const slowTime = Date.now() - start;
  start = Date.now();
  const fast = await scoresTogether(players);
  const fastTime = Date.now() - start;
  assert.deepEqual(slow, [30, 20, 20, 30, 20]);
  assert.deepEqual(fast, slow);
  assert.ok(fastTime < slowTime);
})();

=== promise-allsettled
ask: How do I wait for several promises when some of them might fail?
ask: Promise.allSettled example typescript
--- answer
Use `Promise.allSettled`. It waits for every promise and tells you how each one ended, instead of failing as soon as one rejects:

```typescript
async function loadAll(urls: string[], load: (url: string) => Promise<string>) {
  const results = await Promise.allSettled(urls.map(load));
  const loaded: string[] = [];
  const failed: string[] = [];
  results.forEach((result, i) => {
    if (result.status === "fulfilled") loaded.push(result.value);
    else failed.push(urls[i]);
  });
  return { loaded, failed };
}
```

Each result is either `{ status: "fulfilled", value }` or `{ status: "rejected", reason }`. Checking `status` narrows the type, so `result.value` is only available in the fulfilled branch.
--- test
(async () => {
  const load = async (url: string) => {
    if (url.includes("bad")) throw new Error("nope");
    return url.toUpperCase();
  };
  const { loaded, failed } = await loadAll(["a", "bad", "c"], load);
  assert.deepEqual(loaded, ["A", "C"]);
  assert.deepEqual(failed, ["bad"]);
})();

=== timeout-promise
ask: How do I add a timeout to a promise in TypeScript?
ask: Write a withTimeout function in TypeScript.
--- answer
Race the promise against a timer that rejects. Whichever settles first wins:

```typescript
function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`Timed out after ${ms} ms`)), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}
```

The timeout promise is `Promise<never>` because it never resolves with a value, so the result keeps the type `T`. `finally` clears the timer either way, so a finished promise doesn't leave a timer running. `ReturnType<typeof setTimeout>` works in both Node and browsers, which have different timer types.

Note that the timeout only stops the waiting, not the work itself. To actually cancel a `fetch`, pass `{ signal: AbortSignal.timeout(ms) }` to it.
--- test
(async () => {
  const fast = new Promise<string>((resolve) => setTimeout(() => resolve("done"), 5));
  assert.equal(await withTimeout(fast, 100), "done");
  const slow = new Promise<string>((resolve) => setTimeout(() => resolve("late"), 200));
  await assert.rejects(withTimeout(slow, 20), /Timed out after 20 ms/);
})();

=== retry
ask: Write a retry function in TypeScript that retries an async operation a few times.
ask: retry with exponential backoff typescript
--- answer
Try the operation, and on failure wait and try again, doubling the wait each time (exponential backoff). After the last attempt, rethrow the error:

```typescript
async function retry<T>(operation: () => Promise<T>, attempts = 3, delayMs = 100): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    try {
      return await operation();
    } catch (error) {
      if (attempt >= attempts) throw error;
      const wait = delayMs * 2 ** (attempt - 1);
      await new Promise((resolve) => setTimeout(resolve, wait));
    }
  }
}
```

With the defaults, it waits 100 ms after the first failure and 200 ms after the second, then gives up. The `return await` matters: without `await`, a rejected promise would be returned instead of caught, and no retry would happen.

In real code, only retry errors that might go away (network failures, 503s), not ones that won't (a 404 or a validation error).
--- test
(async () => {
  let calls = 0;
  const flaky = async () => {
    calls++;
    if (calls < 3) throw new Error("flaky");
    return "ok";
  };
  assert.equal(await retry(flaky, 3, 1), "ok");
  assert.equal(calls, 3);
  let failures = 0;
  await assert.rejects(retry(async () => { failures++; throw new Error("always"); }, 2, 1), /always/);
  assert.equal(failures, 2);
})();

=== catch-error-unknown
ask: Why is the error in my catch block of type unknown in TypeScript?
ask: How do I get the message from an error in a TypeScript catch block?
ask: typescript catch error type
--- answer
JavaScript lets you `throw` anything, not just `Error` objects: `throw "oops"` and `throw 42` are legal. So TypeScript (with `strict`, or `useUnknownInCatchVariables`) types the caught value as `unknown`, and makes you check it before reading `.message`:

```typescript
function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (typeof error === "string") return error;
  return "Unknown error";
}

function parseConfig(text: string): { ok: true; value: unknown } | { ok: false; message: string } {
  try {
    return { ok: true, value: JSON.parse(text) };
  } catch (error) {
    return { ok: false, message: errorMessage(error) };
  }
}
```

A small helper like `errorMessage` keeps every `catch` block short. `instanceof Error` also covers subclasses like `TypeError` and `SyntaxError`, which `JSON.parse` throws.
--- test
assert.equal(errorMessage(new TypeError("bad type")), "bad type");
assert.equal(errorMessage("plain"), "plain");
assert.equal(errorMessage(42), "Unknown error");
const good = parseConfig('{"a":1}');
assert.equal(good.ok, true);
const bad = parseConfig("{oops");
assert.equal(bad.ok, false);

=== custom-error
ask: How do I create a custom error class in TypeScript?
ask: custom exception typescript
--- answer
Extend `Error`, set a `name`, and add any extra fields you need:

```typescript
class HttpError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "HttpError";
  }
}

class NotFoundError extends HttpError {
  constructor(resource: string) {
    super(404, `${resource} not found`);
    this.name = "NotFoundError";
  }
}

function describe(error: unknown): string {
  if (error instanceof NotFoundError) return `Missing: ${error.message}`;
  if (error instanceof HttpError) return `HTTP ${error.status}: ${error.message}`;
  return "Something else went wrong";
}
```

`public readonly status` in the constructor is a parameter property: it declares the field and assigns it in one step. Setting `name` makes the error show as `NotFoundError: user not found` in logs. Check the most specific class first, since a `NotFoundError` is also an `HttpError`.
--- test
assert.equal(describe(new NotFoundError("user")), "Missing: user not found");
assert.equal(describe(new HttpError(500, "server down")), "HTTP 500: server down");
assert.equal(describe(new Error("x")), "Something else went wrong");
assert.equal(new NotFoundError("page").status, 404);
assert.ok(new NotFoundError("page") instanceof Error);

=== result-type
ask: How can I return errors without throwing in TypeScript?
ask: Result type in TypeScript like Rust
--- answer
Return a discriminated union that's either a success with a value or a failure with an error. The caller has to check which one it got before using the value:

```typescript
type Result<T, E = string> = { ok: true; value: T } | { ok: false; error: E };

function parseAge(input: string): Result<number> {
  const age = Number(input);
  if (!Number.isInteger(age)) return { ok: false, error: `"${input}" is not a whole number` };
  if (age < 0 || age > 150) return { ok: false, error: `${age} is out of range` };
  return { ok: true, value: age };
}

function describeAge(input: string): string {
  const result = parseAge(input);
  if (!result.ok) return `Invalid: ${result.error}`;
  return `Age ${result.value}`;
}
```

Unlike exceptions, the possible failure is part of the function's type, so callers can't forget it: `result.value` doesn't exist until you've checked `result.ok`. This works well for expected failures like invalid input. Exceptions are still fine for real bugs and unexpected problems.
--- test
assert.equal(describeAge("42"), "Age 42");
assert.equal(describeAge("abc"), 'Invalid: "abc" is not a whole number');
assert.equal(describeAge("200"), "Invalid: 200 is out of range");

=== debounce
ask: Write a debounce function in TypeScript.
ask: How do I debounce a function in TypeScript?
ask: debounce search input typescript
--- answer
A debounced function waits until calls stop for a set time, then runs once with the latest arguments. Each new call cancels the pending one:

```typescript
function debounce<Args extends unknown[]>(fn: (...args: Args) => void, waitMs: number): (...args: Args) => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return (...args: Args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), waitMs);
  };
}
```

`Args extends unknown[]` captures the original function's parameter types, so the debounced version takes the same arguments. A typical use is a search box: `const search = debounce((query: string) => runSearch(query), 300)` sends one request after the user stops typing for 300 ms, instead of one per keystroke.
--- test
(async () => {
  const calls: string[] = [];
  const log = debounce((text: string) => { calls.push(text); }, 20);
  log("a");
  log("ab");
  log("abc");
  await new Promise((resolve) => setTimeout(resolve, 50));
  assert.deepEqual(calls, ["abc"]);
  log("x");
  await new Promise((resolve) => setTimeout(resolve, 50));
  assert.deepEqual(calls, ["abc", "x"]);
})();

=== throttle
ask: What's the difference between debounce and throttle? Show a throttle function in TypeScript.
ask: throttle function typescript
--- answer
- **Debounce** waits for a pause: it runs once after calls stop.
- **Throttle** sets a pace: it runs at most once per time window while calls keep coming.

Use throttle for things like scroll or resize handlers, where you want regular updates during the activity, not just one at the end:

```typescript
function throttle<Args extends unknown[]>(fn: (...args: Args) => void, intervalMs: number): (...args: Args) => void {
  let last = -Infinity;
  return (...args: Args) => {
    const now = Date.now();
    if (now - last >= intervalMs) {
      last = now;
      fn(...args);
    }
  };
}
```

This version runs the first call immediately and ignores calls until `intervalMs` has passed. Some versions also run one last trailing call at the end of a burst; libraries like Lodash offer both options.
--- test
const ticks: number[] = [];
const tick = throttle((n: number) => { ticks.push(n); }, 1000);
tick(1);
tick(2);
tick(3);
assert.deepEqual(ticks, [1]);

=== async-foreach-gotcha
ask: Why doesn't await work inside forEach?
ask: my async forEach finishes before the awaits are done
--- answer
`forEach` calls your callback and ignores what it returns. An `async` callback returns a promise, so `forEach` starts every callback and moves on immediately without waiting for any of them:

```typescript
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function brokenTotal(prices: number[]): Promise<number> {
  let total = 0;
  prices.forEach(async (price) => {
    await wait(5);
    total += price;
  });
  return total;
}

async function sequentialTotal(prices: number[]): Promise<number> {
  let total = 0;
  for (const price of prices) {
    await wait(5);
    total += price;
  }
  return total;
}

async function parallelTotal(prices: number[]): Promise<number> {
  const values = await Promise.all(prices.map(async (price) => {
    await wait(5);
    return price;
  }));
  return values.reduce((sum, v) => sum + v, 0);
}
```

`brokenTotal` returns `0`, because it returns before any callback finishes. Use a `for...of` loop to handle items one at a time, or `map` plus `Promise.all` to handle them in parallel.
--- test
(async () => {
  assert.equal(await brokenTotal([1, 2, 3]), 0);
  assert.equal(await sequentialTotal([1, 2, 3]), 6);
  assert.equal(await parallelTotal([1, 2, 3]), 6);
})();

=== event-emitter-typed
ask: How do I make a type-safe event emitter in TypeScript?
ask: typed event emitter typescript
--- answer
Describe the events as a map from event name to payload type, and use it to type both `on` and `emit`:

```typescript
type Listener<T> = (payload: T) => void;

class Emitter<Events extends Record<string, unknown>> {
  private listeners: { [E in keyof Events]?: Listener<Events[E]>[] } = {};

  on<E extends keyof Events>(event: E, listener: Listener<Events[E]>): () => void {
    (this.listeners[event] ??= []).push(listener);
    return () => {
      this.listeners[event] = this.listeners[event]?.filter((l) => l !== listener);
    };
  }

  emit<E extends keyof Events>(event: E, payload: Events[E]): void {
    this.listeners[event]?.forEach((listener) => listener(payload));
  }
}

type ChatEvents = {
  message: { from: string; text: string };
  typing: { from: string };
};
```

`ChatEvents` is a `type` rather than an `interface` on purpose: an interface doesn't satisfy `Record<string, unknown>` unless you add an index signature, and an index signature would let any event name through. Now `chat.emit("message", { from: "ana", text: "hi" })` is checked: a misspelled event name or a missing `text` is a compile error, and a listener for `"message"` receives a correctly typed payload. `on` returns an unsubscribe function, a common pattern that makes cleanup easy.
--- test
const chat = new Emitter<ChatEvents>();
const got: string[] = [];
const off = chat.on("message", ({ from, text }) => { got.push(`${from}: ${text}`); });
chat.emit("message", { from: "ana", text: "hi" });
off();
chat.emit("message", { from: "bo", text: "ignored" });
// @ts-expect-error: not an event
chat.emit("mesage", { from: "x", text: "typo" });
assert.deepEqual(got, ["ana: hi"]);

=== sleep
ask: How do I sleep or wait in TypeScript?
ask: typescript sleep function
--- answer
There's no built-in `sleep`, but wrapping `setTimeout` in a promise gives you one you can `await`:

```typescript
function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function countdown(from: number, stepMs: number): Promise<number[]> {
  const seen: number[] = [];
  for (let n = from; n > 0; n--) {
    seen.push(n);
    await sleep(stepMs);
  }
  return seen;
}
```

`await sleep(1000)` pauses only the current async function; the rest of the program keeps running. In Node you can also use `import { setTimeout as sleep } from "node:timers/promises"`.
--- test
(async () => {
  const start = Date.now();
  await sleep(20);
  assert.ok(Date.now() - start >= 15);
  assert.deepEqual(await countdown(3, 1), [3, 2, 1]);
})();
