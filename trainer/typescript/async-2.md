=== event-loop-order
ask: |
  In what order does this print?

  ```typescript
  console.log("A");
  setTimeout(() => console.log("B"), 0);
  Promise.resolve().then(() => console.log("C"));
  console.log("D");
  ```
ask: Explain the JavaScript event loop.
--- answer
It prints **A, D, C, B**.

JavaScript runs one thing at a time. The order comes from three places work can wait:

1. **The current code** runs to the end first, without interruption. That prints A and D.
2. **Microtasks** (promise callbacks, `queueMicrotask`, code after an `await`) run as soon as the current code finishes, before anything else. That prints C.
3. **Tasks** (timers, I/O, UI events) run one at a time afterwards, each followed by any microtasks it created. That prints B, even with a 0 ms delay.

```typescript
const order: string[] = [];
order.push("A");
setTimeout(() => order.push("B"), 0);
Promise.resolve().then(() => order.push("C"));
order.push("D");
```

The practical consequences: a long-running loop blocks everything, including timers and clicks, because nothing else can run until it finishes. And `setTimeout(fn, 0)` doesn't mean "now"; it means "after the current code and all pending microtasks".
--- test
setTimeout(() => assert.deepEqual(order, ["A", "D", "C", "B"]), 10);

=== async-iterator
ask: How do I use for await...of in TypeScript?
ask: async generator paginated api typescript
--- answer
`for await...of` loops over an async iterable: each step waits for the next value. An **async generator** (`async function*`) is the easiest way to make one, for example to walk through a paginated API one page at a time:

```typescript
interface Page<T> {
  items: T[];
  nextCursor: string | null;
}

type FetchPage<T> = (cursor: string | null) => Promise<Page<T>>;

async function* allItems<T>(fetchPage: FetchPage<T>): AsyncGenerator<T> {
  let cursor: string | null = null;
  do {
    const page = await fetchPage(cursor);
    yield* page.items;
    cursor = page.nextCursor;
  } while (cursor !== null);
}

async function firstMatching<T>(fetchPage: FetchPage<T>, test: (item: T) => boolean): Promise<T | undefined> {
  for await (const item of allItems(fetchPage)) {
    if (test(item)) return item;
  }
  return undefined;
}
```

`allItems` hides the paging: callers just see a stream of items. `yield*` yields each item of the page in turn. Because generators are lazy, the next page is only fetched when the loop asks for more, so `firstMatching` stops requesting pages as soon as it finds a match.
--- test
const pages: Record<string, Page<number>> = {
  start: { items: [1, 2], nextCursor: "p2" },
  p2: { items: [3, 4], nextCursor: "p3" },
  p3: { items: [5], nextCursor: null },
};
const requested: string[] = [];
const fakeFetch: FetchPage<number> = async (cursor) => {
  requested.push(cursor ?? "start");
  return pages[cursor ?? "start"];
};
(async () => {
  const all: number[] = [];
  for await (const n of allItems(fakeFetch)) all.push(n);
  assert.deepEqual(all, [1, 2, 3, 4, 5]);
  requested.length = 0;
  assert.equal(await firstMatching(fakeFetch, (n) => n > 2), 3);
  assert.deepEqual(requested, ["start", "p2"]);
})();

=== mutex-lock
ask: How do I stop two async functions from running at the same time in TypeScript?
ask: async mutex lock typescript
--- answer
Even though JavaScript is single-threaded, async functions interleave at every `await`, so two calls can both read a value before either writes it. A small lock makes them take turns:

```typescript
class Mutex {
  private last: Promise<void> = Promise.resolve();

  async run<T>(task: () => Promise<T>): Promise<T> {
    const previous = this.last;
    let release!: () => void;
    this.last = new Promise<void>((resolve) => (release = resolve));
    await previous;
    try {
      return await task();
    } finally {
      release();
    }
  }
}

let balance = 100;
const lock = new Mutex();
const delay = () => new Promise((resolve) => setTimeout(resolve, 5));

async function withdraw(amount: number): Promise<boolean> {
  return lock.run(async () => {
    const current = balance;
    await delay();
    if (current < amount) return false;
    balance = current - amount;
    return true;
  });
}
```

Each call waits for the promise left by the call before it, then leaves its own promise for the next one, so tasks run one at a time in the order they arrived. `finally` releases the lock even when the task throws, so one failure can't block everything after it. Without the lock, two `withdraw(80)` calls would both see a balance of 100 and both succeed.
--- test
(async () => {
  const results = await Promise.all([withdraw(80), withdraw(80)]);
  assert.deepEqual(results, [true, false]);
  assert.equal(balance, 20);
  await assert.rejects(lock.run(async () => { throw new Error("boom"); }), /boom/);
  assert.equal(await lock.run(async () => "still works"), "still works");
})();

=== promise-any-race
ask: What's the difference between Promise.all, Promise.race, Promise.any and Promise.allSettled?
--- answer
All four take several promises and return one promise. They differ in when it settles:

| Method | Resolves when | Rejects when |
| --- | --- | --- |
| `Promise.all` | every promise resolves (with all the values, in order) | any one rejects |
| `Promise.allSettled` | every promise has settled, either way (never rejects) | never |
| `Promise.race` | the first one to settle resolves | the first one to settle rejects |
| `Promise.any` | the first one resolves | all of them reject (with an `AggregateError`) |

```typescript
function wait<T>(ms: number, value: T, fail = false): Promise<T> {
  return new Promise((resolve, reject) => setTimeout(() => (fail ? reject(new Error(String(value))) : resolve(value)), ms));
}

async function compare() {
  const all = await Promise.all([wait(20, "a"), wait(10, "b")]);
  const settled = await Promise.allSettled([wait(10, "ok"), wait(5, "bad", true)]);
  const race = await Promise.race([wait(20, "slow"), wait(5, "fast")]);
  const any = await Promise.any([wait(5, "broken", true), wait(15, "mirror")]);
  return { all, statuses: settled.map((r) => r.status), race, any };
}
```

Typical uses: `all` to load several things you need together, `allSettled` to try many things and report each result, `race` for timeouts, and `any` to use whichever of several mirrors answers first.
--- test
(async () => {
  const result = await compare();
  assert.deepEqual(result, { all: ["a", "b"], statuses: ["fulfilled", "rejected"], race: "fast", any: "mirror" });
  await assert.rejects(Promise.any([wait(1, "x", true)]), AggregateError);
})();

=== async-queue-batch
ask: How do I process a list of items in batches with async/await?
--- answer
Split the list into batches, and `await` each batch with `Promise.all` before starting the next:

```typescript
async function inBatches<T, R>(items: T[], size: number, worker: (item: T) => Promise<R>): Promise<R[]> {
  const results: R[] = [];
  for (let i = 0; i < items.length; i += size) {
    const batch = items.slice(i, i + size);
    results.push(...(await Promise.all(batch.map(worker))));
  }
  return results;
}
```

Items within a batch run at the same time, but a new batch starts only when the whole previous batch is done. That's simple, but one slow item holds up its whole batch. If that matters, a worker pool (a fixed number of workers each taking the next item as soon as they're free) keeps exactly `size` tasks running at all times.
--- test
(async () => {
  const started: number[] = [];
  const doubled = await inBatches([1, 2, 3, 4, 5], 2, async (n) => {
    started.push(n);
    await new Promise((resolve) => setTimeout(resolve, 5));
    return n * 2;
  });
  assert.deepEqual(doubled, [2, 4, 6, 8, 10]);
  assert.deepEqual(started, [1, 2, 3, 4, 5]);
  assert.deepEqual(await inBatches([], 3, async (n: number) => n), []);
})();

=== unhandled-rejection
ask: What is an unhandled promise rejection and how do I fix it?
ask: UnhandledPromiseRejection error node
--- answer
It happens when a promise rejects and no code ever handles the error: no `await` inside a `try`/`catch`, and no `.catch()`. Node treats it as a crash and exits, because an ignored error usually means something silently didn't happen.

The most common cause is calling an async function without awaiting it:

```typescript
async function saveSettings(settings: Record<string, string>): Promise<void> {
  if (!settings.theme) throw new Error("theme is required");
}

async function onSaveClicked(settings: Record<string, string>): Promise<string> {
  try {
    await saveSettings(settings);
    return "Saved";
  } catch (error) {
    return `Could not save: ${(error as Error).message}`;
  }
}

function fireAndForget(settings: Record<string, string>): void {
  saveSettings(settings).catch((error) => console.error("Background save failed:", error));
}
```

Fixes, depending on the situation:

- **You need the result or need to know it failed**: `await` it inside `try`/`catch`, as in `onSaveClicked`.
- **You really don't want to wait**: still attach a `.catch()`, as in `fireAndForget`, so the failure is at least logged.

The lint rule `@typescript-eslint/no-floating-promises` reports every promise that's neither awaited nor handled.
--- test
(async () => {
  assert.equal(await onSaveClicked({ theme: "dark" }), "Saved");
  assert.equal(await onSaveClicked({}), "Could not save: theme is required");
})();
