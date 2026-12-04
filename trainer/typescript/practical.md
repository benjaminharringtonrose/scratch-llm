=== parse-csv
ask: Write a TypeScript function that parses a simple CSV string into objects.
ask: parse csv to array of objects typescript
--- answer
Use the first line as headers, then turn each following line into an object keyed by those headers:

```typescript
function parseCsv(text: string): Record<string, string>[] {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length === 0 || lines[0] === "") return [];
  const headers = lines[0].split(",").map((h) => h.trim());
  return lines.slice(1).map((line) => {
    const values = line.split(",");
    const row: Record<string, string> = {};
    headers.forEach((header, i) => {
      row[header] = (values[i] ?? "").trim();
    });
    return row;
  });
}
```

`\r?\n` handles both Unix and Windows line endings, and a missing value becomes `""`. This handles simple CSV only: it doesn't support commas inside quoted fields like `"Smith, John"`. For real-world files, use a library such as Papa Parse, which handles quoting, escaping and types.
--- test
const rows = parseCsv("name,age\nAna,31\nBo,25\n");
assert.deepEqual(rows, [{ name: "Ana", age: "31" }, { name: "Bo", age: "25" }]);
assert.deepEqual(parseCsv(""), []);
assert.deepEqual(parseCsv("a,b\r\n1"), [{ a: "1", b: "" }]);
--- follow-up
How do I turn the age into a number?
--- answer
Map over the rows and convert the field, checking that the conversion worked:

```typescript
interface Person {
  name: string;
  age: number;
}

function toPeople(rows: Record<string, string>[]): Person[] {
  return rows.map((row, i) => {
    const age = Number(row.age);
    if (row.age === "" || Number.isNaN(age)) {
      throw new Error(`Row ${i + 1}: "${row.age}" is not a number`);
    }
    return { name: row.name, age };
  });
}
```

`Number("31")` is `31`, but `Number("abc")` is `NaN`, and `Number("")` is `0`, which would silently give someone age zero. That's why both cases are checked. The result is typed `Person[]`, so the rest of your code gets real numbers.

=== read-json-file
ask: How do I read and parse a JSON file in Node with TypeScript?
ask: read file node typescript fs promises
run: no
--- answer
Use `readFile` from `node:fs/promises`, then `JSON.parse` the text. Treat the parsed result as `unknown` until you've checked it:

```typescript
import { readFile, writeFile } from "node:fs/promises";

interface Config {
  port: number;
  debug: boolean;
}

function isConfig(value: unknown): value is Config {
  return (
    typeof value === "object" &&
    value !== null &&
    typeof (value as Config).port === "number" &&
    typeof (value as Config).debug === "boolean"
  );
}

async function loadConfig(path: string): Promise<Config> {
  const text = await readFile(path, "utf8");
  const data: unknown = JSON.parse(text);
  if (!isConfig(data)) throw new Error(`${path} is not a valid config`);
  return data;
}

async function saveConfig(path: string, config: Config): Promise<void> {
  await writeFile(path, JSON.stringify(config, null, 2) + "\n", "utf8");
}
```

Passing `"utf8"` makes `readFile` return a string instead of a `Buffer`. `JSON.stringify(config, null, 2)` pretty-prints with two-space indentation. If the file is missing, `readFile` rejects with an error whose `code` is `"ENOENT"`, which you can check in a `catch` to fall back to defaults.
--- test
async function roundTrip() {
  const { mkdtemp } = await import("node:fs/promises");
  const { tmpdir } = await import("node:os");
  const { join } = await import("node:path");
  const dir = await mkdtemp(join(tmpdir(), "cfg-"));
  await saveConfig(join(dir, "c.json"), { port: 8080, debug: true });
  const loaded = await loadConfig(join(dir, "c.json"));
  assert.deepEqual(loaded, { port: 8080, debug: true });
}
roundTrip();

=== query-string
ask: How do I read query parameters from a URL in TypeScript?
ask: parse url query string typescript
--- answer
Use the built-in `URL` and `URLSearchParams`; they handle encoding for you:

```typescript
const url = new URL("https://shop.example.com/search?q=red%20shoes&page=2&tag=sale&tag=new");

const query = url.searchParams.get("q");
const page = Number(url.searchParams.get("page") ?? "1");
const tags = url.searchParams.getAll("tag");
const missing = url.searchParams.get("sort");

const params = new URLSearchParams({ q: "blue hats", page: "1" });
const next = `/search?${params}`;
```

`get` returns the decoded value (`"red shoes"`), or `null` if the parameter is absent, so give a default with `??`. `getAll` returns every value of a repeated parameter. Building a query with `URLSearchParams` encodes spaces and special characters, so `next` is `"/search?q=blue+hats&page=1"`.
--- test
assert.equal(query, "red shoes");
assert.equal(page, 2);
assert.deepEqual(tags, ["sale", "new"]);
assert.equal(missing, null);
assert.equal(next, "/search?q=blue+hats&page=1");

=== validate-email
ask: How do I validate an email address in TypeScript?
ask: email regex typescript
--- answer
A simple check is enough for forms: something, an `@`, something, a dot, something, and no spaces:

```typescript
function isValidEmail(email: string): boolean {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim());
}
```

Perfect email validation by regex isn't practical; the full rules allow strange addresses almost nobody uses. This pattern catches typos like a missing `@` or domain. The only way to know an address really works is to send it a confirmation email.
--- test
assert.equal(isValidEmail("ana@example.com"), true);
assert.equal(isValidEmail("  bo@mail.co.uk "), true);
assert.equal(isValidEmail("no-at-sign.com"), false);
assert.equal(isValidEmail("two@@example.com"), false);
assert.equal(isValidEmail("space in@example.com"), false);
assert.equal(isValidEmail("missing@tld"), false);

=== fix-cannot-find-name
ask: TypeScript says "Cannot find name 'process'". How do I fix it?
ask: cannot find name require typescript
--- answer
TypeScript doesn't know about Node's globals (`process`, `require`, `__dirname`, `Buffer`) until it has Node's type definitions. Install them:

```bash
npm install --save-dev @types/node
```

If you still see the error, check `tsconfig.json`: when it has a `"types"` list, only the packages listed there are loaded, so add `"node"`:

```json
{
  "compilerOptions": {
    "types": ["node"]
  }
}
```

The same pattern applies to other environments: `Cannot find name 'describe'` in tests means you need `@types/jest` (or your test runner's types), and `Cannot find name 'document'` means the `"lib"` setting is missing `"dom"`.

=== fix-implicit-any
ask: Parameter 'x' implicitly has an 'any' type. What does this mean?
ask: typescript error implicitly has an any type
--- answer
With `strict` (or `noImplicitAny`) on, TypeScript refuses to guess `any` for a parameter it can't infer a type for. Add a type annotation:

```typescript
function double(x: number): number {
  return x * 2;
}

const lengths = ["a", "bb"].map((word) => word.length);

const handlers: Record<string, (value: string) => string> = {
  upper: (value) => value.toUpperCase(),
};
```

You don't always need to annotate. In `map((word) => ...)`, TypeScript knows `word` is a `string` from the array, and in `handlers` the annotation on the object gives `value` its type. The error appears for standalone functions, where nothing tells TypeScript what the parameter is.

Don't fix it with `x: any`; that just turns checking off for `x`. If a value really can be anything, use `unknown` and narrow it.
--- test
assert.equal(double(4), 8);
assert.deepEqual(lengths, [1, 2]);
assert.equal(handlers.upper("hi"), "HI");

=== fix-not-assignable
ask: Type 'string | undefined' is not assignable to type 'string'. How do I fix this?
ask: typescript string or undefined not assignable to string
--- answer
The value might be `undefined`, but you're putting it somewhere that requires a `string`. Decide what should happen when it's missing:

```typescript
interface Env {
  API_URL?: string;
}

function apiUrl(env: Env): string {
  return env.API_URL ?? "http://localhost:3000";
}

function requiredApiUrl(env: Env): string {
  const url = env.API_URL;
  if (!url) {
    throw new Error("API_URL is not set");
  }
  return url;
}
```

- **A sensible default:** `?? "http://localhost:3000"`.
- **Fail loudly when it must exist:** check and throw. After the check, TypeScript knows `url` is a `string`.

Both are better than `env.API_URL!` or `as string`, which silence the error but let `undefined` flow into code that will crash on it later, far from the real cause.
--- test
assert.equal(apiUrl({}), "http://localhost:3000");
assert.equal(apiUrl({ API_URL: "https://x.dev" }), "https://x.dev");
assert.throws(() => requiredApiUrl({}), /API_URL is not set/);

=== fix-property-does-not-exist
ask: Property 'name' does not exist on type '{}'. Why?
ask: typescript property does not exist on type object
--- answer
TypeScript only allows properties that the declared type has. `{}` (or `object`) promises nothing about the contents, so it has no `name`. This often happens with an empty object you fill in later, or a value typed as `object`:

```typescript
interface Profile {
  name: string;
  age?: number;
}

const profile: Profile = { name: "" };
profile.name = "Ana";

function describe(value: object): string {
  if ("name" in value && typeof value.name === "string") {
    return value.name;
  }
  return "unnamed";
}
```

Fix it by giving the variable a type that includes the property, as with `Profile`, instead of letting TypeScript infer `{}` from an empty literal. When the value really is unknown, check with `in` first, which narrows the type so `value.name` is allowed.
--- test
assert.equal(profile.name, "Ana");
assert.equal(describe({ name: "Bo" }), "Bo");
assert.equal(describe({}), "unnamed");

=== fix-this-undefined
ask: Why is "this" undefined in my class method when I pass it as a callback?
ask: typescript class method loses this in callback
--- answer
A method doesn't remember its object. When you pass `counter.increment` as a callback, only the function is passed, and when it's called later, `this` is `undefined`:

```typescript
class Counter {
  count = 0;

  increment() {
    this.count++;
  }

  incrementArrow = () => {
    this.count++;
  };
}

const counter = new Counter();
const buttons: (() => void)[] = [];

buttons.push(() => counter.increment());
buttons.push(counter.incrementArrow);
buttons.push(counter.increment.bind(counter));
buttons.forEach((press) => press());
```

Three fixes, all used above:

1. **Wrap it** in an arrow function: `() => counter.increment()` calls the method on `counter`.
2. **Define the method as an arrow-function property** (`incrementArrow`). Arrow functions take `this` from where they're defined, so it always points at the object.
3. **`bind`** the method to the object.

Passing `counter.increment` directly would throw `TypeError: Cannot read properties of undefined`, because class bodies run in strict mode.
--- test
assert.equal(counter.count, 3);
const loose = counter.increment;
assert.throws(() => loose());

=== env-config
ask: How do I read environment variables safely in TypeScript?
ask: process.env typescript type safe config
run: no
--- answer
`process.env` values are all `string | undefined`. Read them in one place, check the required ones at startup, and convert types there, so the rest of the app gets a typed config:

```typescript
function required(name: string): string {
  const value = process.env[name];
  if (value === undefined || value === "") {
    throw new Error(`Missing environment variable ${name}`);
  }
  return value;
}

function numberFrom(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined) return fallback;
  const value = Number(raw);
  if (!Number.isFinite(value)) throw new Error(`${name} must be a number, got "${raw}"`);
  return value;
}

export const config = {
  databaseUrl: required("DATABASE_URL"),
  port: numberFrom("PORT", 3000),
  debug: process.env.DEBUG === "true",
} as const;
```

Failing at startup with a clear message beats crashing later on a request that happens to use the missing value. Note that `"false"` is a non-empty string and therefore truthy, which is why `debug` compares with `"true"` instead of using the value directly.

=== deep-get
ask: How do I safely get a nested value from an object using a path like "a.b.c" in TypeScript?
ask: get nested property by string path typescript
--- answer
Split the path and walk down one key at a time, stopping with `undefined` when a step is missing:

```typescript
function getPath(obj: unknown, path: string): unknown {
  let current: unknown = obj;
  for (const key of path.split(".")) {
    if (current === null || typeof current !== "object") return undefined;
    current = (current as Record<string, unknown>)[key];
  }
  return current;
}

const settings = { user: { profile: { name: "Ana", langs: ["en", "pt"] } } };
```

`getPath(settings, "user.profile.name")` is `"Ana"`, and `getPath(settings, "user.address.city")` is `undefined` instead of throwing. Array indexes work as keys too: `"user.profile.langs.1"` is `"pt"`. The result is `unknown` because a string path can't tell TypeScript what's at the end; when you know the path at compile time, plain optional chaining (`settings.user?.profile?.name`) is better, because it keeps the types.
--- test
assert.equal(getPath(settings, "user.profile.name"), "Ana");
assert.equal(getPath(settings, "user.address.city"), undefined);
assert.equal(getPath(settings, "user.profile.langs.1"), "pt");
assert.equal(getPath(null, "a"), undefined);

=== explain-code-reduce
ask: |
  What does this TypeScript code do?

  const result = words.reduce<Record<string, number>>((acc, w) => {
    acc[w] = (acc[w] ?? 0) + 1;
    return acc;
  }, {});
--- answer
It counts how many times each word appears in the `words` array.

- `reduce` walks through `words`, carrying a value (`acc`) from one step to the next.
- The starting value is `{}`, an empty object, and `<Record<string, number>>` tells TypeScript that `acc` maps strings to numbers.
- For each word `w`, it reads the current count (`acc[w]`), uses `0` if the word hasn't been seen (`?? 0`), adds one, and stores it back.
- Returning `acc` passes the updated object to the next step.

For example:

```typescript
const words = ["a", "b", "a", "c", "a"];
const result = words.reduce<Record<string, number>>((acc, w) => {
  acc[w] = (acc[w] ?? 0) + 1;
  return acc;
}, {});
```

Here `result` is `{ a: 3, b: 1, c: 1 }`. Without the `<Record<string, number>>`, TypeScript would infer `acc` as `{}` from the starting value and reject `acc[w]`.
--- test
assert.deepEqual(result, { a: 3, b: 1, c: 1 });

=== convert-js-to-ts
ask: |
  Can you convert this JavaScript to TypeScript?

  function totalPrice(items, taxRate) {
    return items.reduce((sum, item) => sum + item.price * item.qty, 0) * (1 + taxRate);
  }
--- answer
Describe the shape of an item, then annotate the parameters and the return type:

```typescript
interface LineItem {
  price: number;
  qty: number;
}

function totalPrice(items: LineItem[], taxRate: number): number {
  return items.reduce((sum, item) => sum + item.price * item.qty, 0) * (1 + taxRate);
}
```

The body doesn't change; TypeScript only adds types. Now a call like `totalPrice([{ price: "5", qty: 1 }], 0.1)` is a compile error, instead of depending on JavaScript to turn `"5"` into a number (which `*` happens to do, but `+` would not: `"5" + 1` is `"51"`). Misspelled fields such as `item.quantity` are caught too. The `0` starting value in `reduce` lets TypeScript infer `sum` as a `number`.
--- test
assert.ok(Math.abs(totalPrice([{ price: 10, qty: 2 }, { price: 5, qty: 1 }], 0.1) - 27.5) < 1e-9);
assert.equal(totalPrice([], 0.2), 0);
// @ts-expect-error: price must be a number
totalPrice([{ price: "5", qty: 1 }], 0.1);

=== lru-cache
ask: Write an LRU cache in TypeScript.
ask: least recently used cache typescript
--- answer
A `Map` remembers insertion order, which makes an LRU cache short: on every read, move the key to the end by deleting and re-adding it, and when the cache is full, evict the first key, which is the least recently used:

```typescript
class LruCache<K, V> {
  private entries = new Map<K, V>();

  constructor(private readonly capacity: number) {
    if (capacity < 1) throw new RangeError("capacity must be at least 1");
  }

  get(key: K): V | undefined {
    if (!this.entries.has(key)) return undefined;
    const value = this.entries.get(key)!;
    this.entries.delete(key);
    this.entries.set(key, value);
    return value;
  }

  set(key: K, value: V): void {
    this.entries.delete(key);
    this.entries.set(key, value);
    if (this.entries.size > this.capacity) {
      const oldest = this.entries.keys().next().value as K;
      this.entries.delete(oldest);
    }
  }

  get size(): number {
    return this.entries.size;
  }
}
```

Both `get` and `set` are O(1). `this.entries.keys().next().value` is the first key in insertion order, the one that hasn't been used for the longest time.
--- test
const lru = new LruCache<string, number>(2);
lru.set("a", 1);
lru.set("b", 2);
assert.equal(lru.get("a"), 1);
lru.set("c", 3);
assert.equal(lru.get("b"), undefined);
assert.equal(lru.get("a"), 1);
assert.equal(lru.get("c"), 3);
assert.equal(lru.size, 2);
