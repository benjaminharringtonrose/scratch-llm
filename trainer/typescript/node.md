=== http-server
ask: How do I make a simple HTTP server in TypeScript with Node?
ask: node http server typescript without express
run: no
--- answer
Node's built-in `node:http` module is enough for a small JSON API:

```typescript
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";

interface Note {
  id: number;
  text: string;
}

const notes: Note[] = [];

function sendJson(res: ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(body));
}

async function readBody(req: IncomingMessage): Promise<string> {
  let body = "";
  for await (const chunk of req) body += chunk;
  return body;
}

const server = createServer(async (req, res) => {
  if (req.method === "GET" && req.url === "/notes") {
    return sendJson(res, 200, notes);
  }
  if (req.method === "POST" && req.url === "/notes") {
    try {
      const { text } = JSON.parse(await readBody(req)) as { text?: unknown };
      if (typeof text !== "string" || text.trim() === "") {
        return sendJson(res, 400, { error: "text is required" });
      }
      const note = { id: notes.length + 1, text };
      notes.push(note);
      return sendJson(res, 201, note);
    } catch {
      return sendJson(res, 400, { error: "invalid JSON" });
    }
  }
  sendJson(res, 404, { error: "not found" });
});

server.listen(3000, () => console.log("Listening on http://localhost:3000"));
```

`GET /notes` lists the notes and `POST /notes` with `{"text": "..."}` adds one. The request body arrives in chunks, which `for await` collects. Bad input gets a 400 instead of crashing the server.

For anything bigger (routing with parameters, middleware, validation), a framework such as Express, Fastify or Hono saves a lot of code.

=== cli-args
ask: How do I read command-line arguments in a TypeScript Node script?
ask: process.argv typescript parse flags
--- answer
`process.argv` holds the arguments: the first two are the Node binary and the script path, so your arguments start at index 2. For flags, Node has a built-in parser, `parseArgs`:

```typescript
import { parseArgs } from "node:util";

function parseCli(args: string[]) {
  const { values, positionals } = parseArgs({
    args,
    options: {
      output: { type: "string", short: "o", default: "out.txt" },
      verbose: { type: "boolean", short: "v", default: false },
    },
    allowPositionals: true,
  });
  return { files: positionals, output: values.output, verbose: values.verbose };
}

const parsed = parseCli(["a.txt", "b.txt", "-o", "result.txt", "--verbose"]);
```

In a real script you'd call `parseCli(process.argv.slice(2))`. `parseArgs` types `values` from your options, so `values.verbose` is a `boolean` and `values.output` a `string`. Unknown flags throw an error with a helpful message, so typos don't pass silently.
--- test
assert.deepEqual(parsed, { files: ["a.txt", "b.txt"], output: "result.txt", verbose: true });
assert.equal(parseCli([]).output, "out.txt");
assert.throws(() => parseCli(["--colour"]));

=== node-test-runner
ask: How do I write unit tests in TypeScript?
ask: node test runner typescript example
--- answer
Node has a built-in test runner, so small projects don't need a test library. Put tests in a file such as `math.test.ts`:

```typescript
import { describe, it } from "node:test";
import { strict as assert } from "node:assert";

function slugify(title: string): string {
  return title
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
}

describe("slugify", () => {
  it("lowercases and joins words with dashes", () => {
    assert.equal(slugify("Hello World"), "hello-world");
  });

  it("drops punctuation and extra dashes", () => {
    assert.equal(slugify("  What's new? "), "what-s-new");
  });
});
```

Run it with `node --test`, which finds files named `*.test.ts` (with Node 23.6 or later; older versions need a loader such as `tsx`). `describe` groups tests and `it` defines one; a failing `assert` shows the expected and actual values. Larger projects often use Vitest or Jest, which add watch mode, mocking and coverage, with nearly the same `describe`/`it` style.
--- test
assert.equal(slugify("Hello World"), "hello-world");
assert.equal(slugify("  What's new? "), "what-s-new");

=== read-lines
ask: How do I read a large file line by line in Node with TypeScript?
ask: read file line by line typescript
run: no
--- answer
Use `readline` over a file stream. It reads the file in chunks instead of loading it all into memory, so it works for files of any size:

```typescript
import { createReadStream } from "node:fs";
import { createInterface } from "node:readline";

async function countErrors(path: string): Promise<number> {
  const lines = createInterface({
    input: createReadStream(path, "utf8"),
    crlfDelay: Infinity,
  });
  let errors = 0;
  for await (const line of lines) {
    if (line.includes("ERROR")) errors++;
  }
  return errors;
}
```

`for await` gives you one line at a time as the file is read. `crlfDelay: Infinity` treats Windows `\r\n` line endings as a single line break. For small files, `(await readFile(path, "utf8")).split("\n")` is simpler.

=== path-join
ask: How do I build file paths correctly in Node with TypeScript?
ask: path.join vs string concatenation node
--- answer
Use the `node:path` module instead of gluing strings together. It inserts the right separator and cleans up extra slashes and `..` segments:

```typescript
import { basename, extname, join, resolve } from "node:path";

const reportPath = join("reports", "2024", "summary.csv");
const tidy = join("data/", "/raw", "..", "clean.json");
const file = basename("/home/ana/photos/beach.jpg");
const extension = extname("archive.tar.gz");
const absolute = resolve("logs", "app.log");
```

- `join` combines pieces with the platform's separator (`/` on macOS and Linux, `\` on Windows) and normalizes them, so `tidy` is `data/clean.json` on macOS and Linux.
- `basename` is the last part (`beach.jpg`), and `extname` the extension from the last dot (`.gz`).
- `resolve` gives an absolute path, starting from the current working directory.

In ES modules there's no `__dirname`; use `import.meta.dirname` (Node 20.11 and later) to build paths relative to the current file.
--- test
assert.equal(file, "beach.jpg");
assert.equal(extension, ".gz");
assert.ok(absolute.endsWith(join("logs", "app.log")));
assert.equal(tidy, join("data", "clean.json"));
assert.deepEqual(reportPath.split(/[\\/]/), ["reports", "2024", "summary.csv"]);

=== worker-pool-limit
ask: How do I run async tasks with a concurrency limit in TypeScript?
ask: limit parallel promises typescript
--- answer
`Promise.all` starts everything at once, which can overwhelm a server or hit rate limits. To run at most `limit` tasks at a time, start a few workers that each pull the next task from a shared list:

```typescript
async function mapLimit<T, R>(items: T[], limit: number, fn: (item: T) => Promise<R>): Promise<R[]> {
  const results = new Array<R>(items.length);
  let next = 0;
  async function worker(): Promise<void> {
    while (next < items.length) {
      const index = next++;
      results[index] = await fn(items[index]);
    }
  }
  const workers = Array.from({ length: Math.min(limit, items.length) }, () => worker());
  await Promise.all(workers);
  return results;
}
```

Each worker takes the next index (`next++` runs without interruption, since JavaScript is single-threaded between `await`s), processes it, and loops. Results are stored by index, so they come back in the input order even though tasks finish out of order. If any task throws, `mapLimit` rejects.
--- test
(async () => {
  let running = 0;
  let peak = 0;
  const doubled = await mapLimit([1, 2, 3, 4, 5, 6, 7], 3, async (n) => {
    running++;
    peak = Math.max(peak, running);
    await new Promise((resolve) => setTimeout(resolve, 10 * (n % 3)));
    running--;
    return n * 2;
  });
  assert.deepEqual(doubled, [2, 4, 6, 8, 10, 12, 14]);
  assert.ok(peak <= 3);
  assert.deepEqual(await mapLimit([], 2, async (n: number) => n), []);
})();

=== json-validation-zod-free
ask: How do I validate a JSON request body in TypeScript without a library?
ask: validate object shape at runtime typescript
--- answer
Write a function that checks each field and returns either the typed value or a list of problems. It turns `unknown` input into a trusted type in one place:

```typescript
interface SignupRequest {
  email: string;
  age: number;
  newsletter: boolean;
}

type Validation<T> = { ok: true; value: T } | { ok: false; errors: string[] };

function validateSignup(input: unknown): Validation<SignupRequest> {
  if (typeof input !== "object" || input === null) {
    return { ok: false, errors: ["body must be an object"] };
  }
  const data = input as Record<string, unknown>;
  const errors: string[] = [];
  if (typeof data.email !== "string" || !data.email.includes("@")) errors.push("email must be an email address");
  if (typeof data.age !== "number" || !Number.isInteger(data.age) || data.age < 13) errors.push("age must be a whole number, 13 or more");
  if (data.newsletter !== undefined && typeof data.newsletter !== "boolean") errors.push("newsletter must be true or false");
  if (errors.length > 0) return { ok: false, errors };
  return {
    ok: true,
    value: { email: data.email as string, age: data.age as number, newsletter: (data.newsletter as boolean | undefined) ?? false },
  };
}
```

Collecting every error (instead of stopping at the first) lets you show the user all the problems at once. After checking `result.ok`, TypeScript knows `result.value` is a `SignupRequest`. Libraries like Zod or Valibot do the same with less code, and derive the TypeScript type from the schema so the two can't drift apart.
--- test
const good = validateSignup({ email: "ana@example.com", age: 30 });
assert.equal(good.ok, true);
if (good.ok) assert.equal(good.value.newsletter, false);
const bad = validateSignup({ email: "nope", age: 9.5, newsletter: "yes" });
assert.equal(bad.ok, false);
if (!bad.ok) assert.equal(bad.errors.length, 3);
assert.deepEqual(validateSignup(null), { ok: false, errors: ["body must be an object"] });

=== hash-sha256
ask: How do I hash a string with SHA-256 in TypeScript?
ask: sha256 node typescript
--- answer
In Node, use `createHash` from `node:crypto`:

```typescript
import { createHash, randomUUID } from "node:crypto";

function sha256(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

const digest = sha256("hello");
const id = randomUUID();
```

`digest("hex")` returns the hash as 64 hexadecimal characters; `"base64"` gives a shorter string. The same input always gives the same hash. `randomUUID` is handy for unique ids.

Don't use plain SHA-256 for passwords: it's fast, which makes guessing easy. Use a slow password hash such as `scrypt` (built into `node:crypto`), bcrypt or Argon2. In browsers, the equivalent is `crypto.subtle.digest("SHA-256", data)`, which is async.
--- test
assert.equal(digest, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824");
assert.match(id, /^[0-9a-f-]{36}$/);
