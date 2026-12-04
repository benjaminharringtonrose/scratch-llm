=== explain-group-count
ask: |
  What does this code do?

  ```typescript
  const counts = words.reduce<Record<string, number>>((acc, w) => {
    acc[w] = (acc[w] ?? 0) + 1;
    return acc;
  }, {});
  ```
--- answer
It counts how many times each word appears in the `words` array.

- `reduce` walks the array, carrying an accumulator `acc` from one step to the next. It starts as an empty object `{}`.
- `<Record<string, number>>` tells TypeScript the accumulator is an object mapping strings to numbers. Without it, `{}` would be typed as an empty object and `acc[w]` would be an error.
- For each word, `acc[w] ?? 0` is the current count, or `0` the first time the word is seen. Adding 1 and storing it back increments the count.
- Returning `acc` passes the updated object to the next step.

For example:

```typescript
const words = ["red", "blue", "red", "green", "red"];
const counts = words.reduce<Record<string, number>>((acc, w) => {
  acc[w] = (acc[w] ?? 0) + 1;
  return acc;
}, {});
```

Here `counts` is `{ red: 3, blue: 1, green: 1 }`. A `Map<string, number>` works the same way and avoids clashes with built-in object keys like `"constructor"`.
--- test
assert.deepEqual(counts, { red: 3, blue: 1, green: 1 });

=== explain-promise-race
ask: |
  Can you explain this function?

  ```typescript
  function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
    return Promise.race([
      promise,
      new Promise<never>((_, reject) => setTimeout(() => reject(new Error("timeout")), ms)),
    ]);
  }
  ```
--- answer
It makes a promise fail if it takes longer than `ms` milliseconds.

- `Promise.race` takes several promises and settles the same way as whichever one settles **first**.
- The second promise never resolves; it only rejects with a "timeout" error after `ms` milliseconds. Its type is `Promise<never>`, since it never produces a value, which keeps the overall result a `Promise<T>`.
- So if the real `promise` finishes first, you get its result (or its error). If the timer fires first, you get the timeout error.

```typescript
function withTimeout<T>(promise: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error("timeout")), ms);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}
```

Two things to know. First, the original version leaves its timer running even after the real promise wins, which keeps a Node process alive until it fires; this improved version clears it with `finally`. Second, a timeout doesn't cancel the slow operation, it only stops waiting for it. To actually stop a `fetch`, pass `signal: AbortSignal.timeout(ms)` instead.
--- test
(async () => {
  const fast = await withTimeout(Promise.resolve(5), 50);
  assert.equal(fast, 5);
  const slow = new Promise((resolve) => setTimeout(() => resolve("late"), 200));
  await assert.rejects(withTimeout(slow, 20), /timeout/);
})();

=== explain-generic-signature
ask: |
  How do I read this TypeScript signature?

  ```typescript
  function groupBy<T, K extends PropertyKey>(items: T[], getKey: (item: T) => K): Record<K, T[]>
  ```
--- answer
Piece by piece:

- `groupBy<T, K extends PropertyKey>`: the function has two type parameters. `T` is the type of the items. `K` is the type of the group keys, and `extends PropertyKey` restricts it to types that can be object keys: `string`, `number` or `symbol`.
- `items: T[]`: an array of items.
- `getKey: (item: T) => K`: a function that takes one item and returns its group key.
- `Record<K, T[]>`: the result is an object whose keys are of type `K` and whose values are arrays of items.

TypeScript infers both type parameters from the arguments, so you rarely write them yourself:

```typescript
function groupBy<T, K extends PropertyKey>(items: T[], getKey: (item: T) => K): Record<K, T[]> {
  const groups = {} as Record<K, T[]>;
  for (const item of items) {
    const key = getKey(item);
    (groups[key] ??= []).push(item);
  }
  return groups;
}

const people = [
  { name: "Ana", team: "web" as const },
  { name: "Bo", team: "data" as const },
  { name: "Cy", team: "web" as const },
];
const byTeam = groupBy(people, (p) => p.team);
```

Here `T` is inferred as the person type and `K` as `"web" | "data"`, so `byTeam.web` is typed and `byTeam.mobile` is a compile error. `??=` assigns only when the left side is `null` or `undefined`, creating each group's array the first time its key appears.
--- test
assert.deepEqual(byTeam.web.map((p) => p.name), ["Ana", "Cy"]);
assert.deepEqual(byTeam.data.map((p) => p.name), ["Bo"]);

=== explain-mapped-conditional
ask: |
  What does this type do?

  ```typescript
  type Nullable<T> = { [K in keyof T]: T[K] | null };
  ```
--- answer
It's a **mapped type**: it makes a new object type with the same keys as `T`, where every property also allows `null`.

- `keyof T` is the union of `T`'s property names.
- `[K in keyof T]` loops over those names, like a `for...of` at the type level.
- `T[K] | null` is the original type of property `K`, plus `null`.

```typescript
type Nullable<T> = { [K in keyof T]: T[K] | null };

interface Address {
  street: string;
  zip: number;
}

const unknownAddress: Nullable<Address> = { street: null, zip: 12345 };
```

`Nullable<Address>` is `{ street: string | null; zip: number | null }`. The built-in `Partial<T>` is the same idea with `?` (each property may be missing), and `Readonly<T>` adds `readonly` to each property. Note the difference: `Nullable` still requires every key to be present, just possibly `null`.
--- test
assert.equal(unknownAddress.street, null);
// @ts-expect-error: zip must still be present
const missingZip: Nullable<Address> = { street: "Main St" };

=== explain-debounce-code
ask: |
  What is this function for?

  ```typescript
  function debounce<A extends unknown[]>(fn: (...args: A) => void, ms: number) {
    let timer: ReturnType<typeof setTimeout> | undefined;
    return (...args: A) => {
      clearTimeout(timer);
      timer = setTimeout(() => fn(...args), ms);
    };
  }
  ```
--- answer
It's a **debounce**: it wraps `fn` so that a burst of calls results in only one real call, made `ms` milliseconds after the last call in the burst. A typical use is a search box: you want to search once the user stops typing, not on every keystroke.

How it works:

- `timer` lives in a closure shared by every call to the returned function.
- Each call cancels the pending timer and starts a new one, so as long as calls keep coming within `ms` of each other, `fn` never runs.
- When there's a pause of `ms`, the last timer fires and calls `fn` with the arguments of the **last** call.

The types: `A extends unknown[]` captures `fn`'s parameter list as a tuple, so the debounced function takes exactly the same arguments as `fn`. `ReturnType<typeof setTimeout>` is the timer type in both Node (an object) and browsers (a number).

```typescript
function debounce<A extends unknown[]>(fn: (...args: A) => void, ms: number) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return (...args: A) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

const searches: string[] = [];
const search = debounce((query: string) => searches.push(query), 30);
search("t");
search("ty");
search("typ");
```

Here `searches` ends up as `["typ"]`: only the final query runs. Its cousin **throttle** is different: it runs at most once every `ms`, even while calls keep coming.
--- test
setTimeout(() => assert.deepEqual(searches, ["typ"]), 80);

=== explain-satisfies-code
ask: |
  What does satisfies do here?

  ```typescript
  const routes = {
    home: "/",
    profile: "/users/:id",
  } satisfies Record<string, string>;
  ```
--- answer
`satisfies` checks that the object matches `Record<string, string>` (every value must be a string), **without** changing the type TypeScript infers for `routes`.

Compare it with a type annotation:

```typescript
const annotated: Record<string, string> = {
  home: "/",
  profile: "/users/:id",
};

const routes = {
  home: "/",
  profile: "/users/:id",
} satisfies Record<string, string>;

const profilePath = routes.profile.replace(":id", "42");
```

- With the annotation, `annotated` becomes a `Record<string, string>`: TypeScript forgets which keys exist, so `annotated.hmoe` (a typo) compiles fine and is `undefined` at runtime.
- With `satisfies`, `routes` keeps its exact type `{ home: string; profile: string }`, so `routes.hmoe` is a compile error and autocomplete lists `home` and `profile`. A value that isn't a string, like `settings: 5`, is still caught.

Use `satisfies` when you want both: validation against a broader type, and the precise type of what you actually wrote.
--- test
assert.equal(profilePath, "/users/42");
// @ts-expect-error: no such route
routes.hmoe;
