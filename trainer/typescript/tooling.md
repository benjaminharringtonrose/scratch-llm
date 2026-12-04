=== what-is-typescript
ask: What is TypeScript?
ask: What is the difference between TypeScript and JavaScript?
ask: Why should I use TypeScript instead of JavaScript?
--- answer
TypeScript is JavaScript with types added. You write normal JavaScript plus type annotations, and the TypeScript compiler checks that the types line up before your code runs. Then the types are removed, leaving plain JavaScript that runs anywhere JavaScript does.

```typescript
function greet(name: string, times: number): string {
  return `Hello, ${name}! `.repeat(times).trim();
}

const message = greet("Ana", 2);
```

Here `greet(2, "Ana")` or `greet("Ana")` would be a compile error, caught in your editor as you type, instead of a confusing result at runtime.

Why people use it:

- **Fewer bugs**: typos in property names, missing `null` checks and wrong argument types are caught before the code runs.
- **Better editor help**: autocomplete, jump-to-definition and safe renaming all work because the editor knows the types.
- **Easier changes in big codebases**: change a function's parameters, and the compiler lists every call site that needs updating.

The cost is a build step and some extra annotations, though TypeScript infers most types on its own. Every JavaScript program is already valid TypeScript (at its loosest settings), so you can adopt it gradually.
--- test
assert.equal(message, "Hello, Ana! Hello, Ana!");

=== import-export
ask: How do import and export work in TypeScript?
ask: default export vs named export typescript
ask: How do I share a function between two TypeScript files?
check: no
--- answer
Each file is a module. `export` makes something available to other files, and `import` brings it in:

```typescript
// math.ts
export function add(a: number, b: number): number {
  return a + b;
}

export const PI = 3.14159;

export interface Point {
  x: number;
  y: number;
}

export default function distance(p: Point, q: Point): number {
  return Math.hypot(p.x - q.x, p.y - q.y);
}
```

```typescript
// app.ts
import distance, { add, PI, type Point } from "./math";

const origin: Point = { x: 0, y: 0 };
const d = distance(origin, { x: 3, y: 4 });
const total = add(PI, 1);
```

- **Named exports** (`add`, `PI`, `Point`) are imported by their exact names inside braces. You can rename: `import { add as plus }`.
- **A default export** (one per file) is imported without braces, under any name you choose.
- `type Point` marks an import that's only used as a type, so it's removed from the compiled JavaScript.

Many teams prefer named exports only: the names stay consistent across the codebase, and editors auto-import them more reliably.

=== tsconfig-basics
ask: What does tsconfig.json do?
ask: What settings should I use in tsconfig.json?
ask: explain tsconfig strict mode
--- answer
`tsconfig.json` tells the TypeScript compiler which files belong to the project and how strictly to check them. A good starting point for a modern project:

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "strict": true,
    "noUncheckedIndexedAccess": true,
    "skipLibCheck": true,
    "outDir": "dist"
  },
  "include": ["src"]
}
```

- **`strict`**: turns on the important checks, including `strictNullChecks` (no using values that might be `null` or `undefined`) and `noImplicitAny` (no silent `any` parameters). Always turn it on for new projects.
- **`noUncheckedIndexedAccess`**: makes `array[i]` and `record[key]` include `undefined`, since the element might not exist.
- **`target`**: which JavaScript version to output; newer targets keep modern syntax as is.
- **`module`**: how imports are handled. `NodeNext` for Node, `ESNext` with `"moduleResolution": "bundler"` for code built by a bundler such as Vite or Metro.
- **`skipLibCheck`**: skips type-checking `.d.ts` files from your dependencies, which speeds up builds.
- **`outDir`** and **`include`**: where the compiled JavaScript goes, and which files to compile.

Frameworks usually ship a base config to extend, for example `"extends": "expo/tsconfig.base"` in an Expo app.

=== run-typescript
ask: How do I run a TypeScript file?
ask: how to run ts file node
ask: Do I need to compile TypeScript before running it?
--- answer
You have a few options:

1. **Node directly (Node 23.6 and later)**: `node app.ts`. Node strips the type annotations and runs the code. It doesn't type-check, and features that generate code (like `enum`) need `node --experimental-transform-types app.ts`.
2. **tsx**: `npx tsx app.ts`. A fast runner that handles all TypeScript syntax; it also doesn't type-check.
3. **Compile, then run**: `npx tsc` turns your `.ts` files into `.js` in your `outDir`, then `node dist/app.js`. This is the usual way to build for production.

Since the fast runners skip type-checking, run `npx tsc --noEmit` separately (in your editor, a pre-commit hook or CI) to catch type errors without writing any files.

```typescript
const runtime: string = typeof process !== "undefined" ? "node" : "browser";
```

A small file like this runs with any of the three options.
--- test
assert.equal(runtime, "node");

=== typescript-errors-vs-runtime
ask: Why does my TypeScript code have no errors but still crash at runtime?
ask: TypeScript compiled fine but I got undefined at runtime
--- answer
TypeScript only checks what it can see at compile time, and the types are removed before your code runs. The program can still crash when reality differs from what the types claim. Common causes:

1. **Data from outside**: `JSON.parse`, API responses and `localStorage` return whatever they contain. If you write `const user = data as User`, TypeScript believes you even when the server sends something else.
2. **Escape hatches**: `any`, `as` casts and the `!` non-null assertion all tell TypeScript to stop checking.
3. **Index access**: `items[10]` is typed as the element type even when the array has three items, unless `noUncheckedIndexedAccess` is on.

```typescript
interface User {
  name: string;
}

const fromServer: unknown = JSON.parse('{"username": "ana"}');
const trusted = fromServer as User;
const checked =
  typeof fromServer === "object" && fromServer !== null && "name" in fromServer ? (fromServer as User) : null;
```

`trusted.name` compiles fine but is `undefined`, because the server sent `username`. `checked` is `null`, because it was actually verified. The fix is to validate data at the boundaries of your program (by hand or with a library like Zod), avoid `any`, and keep `as` and `!` rare.
--- test
assert.equal(trusted.name, undefined);
assert.equal(checked, null);

=== declaration-files
ask: What is a .d.ts file?
ask: Could not find a declaration file for module. How do I fix it?
check: no
--- answer
A `.d.ts` file describes the types of JavaScript code without containing any code itself. Libraries ship them so TypeScript knows what their functions take and return.

"Could not find a declaration file for module 'some-lib'" means the package has no types. Fixes, in order:

1. **Install community types**: `npm install --save-dev @types/some-lib`. DefinitelyTyped has types for thousands of packages.
2. **Write a small declaration yourself**, in a file such as `src/types/some-lib.d.ts`, covering just what you use:

```typescript
declare module "some-lib" {
  export function slugify(text: string, separator?: string): string;
}
```

3. **As a last resort**, `declare module "some-lib";` on its own makes everything from the package `any`. It silences the error but gives you no checking.

Make sure the `.d.ts` file is inside a folder your `tsconfig.json` `include` covers.

=== npm-typescript-project
ask: How do I set up a new TypeScript project with Node?
ask: start a typescript project from scratch
--- answer
From an empty folder:

```bash
npm init -y
npm install --save-dev typescript @types/node
npx tsc --init
mkdir src
```

Then edit the generated `tsconfig.json` so it contains at least:

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "strict": true,
    "outDir": "dist",
    "rootDir": "src"
  }
}
```

Write your code in `src/index.ts`, and add scripts to `package.json`:

```json
{
  "scripts": {
    "build": "tsc",
    "start": "node dist/index.js",
    "check": "tsc --noEmit"
  }
}
```

`npm run build` compiles to `dist/`, and `npm start` runs the result. During development, `npx tsx watch src/index.ts` reruns the program each time you save.

=== generics-default-constraint
ask: Can generics have default types in TypeScript?
ask: typescript generic default type parameter
--- answer
Yes. Write `<T = DefaultType>`, just like a default parameter value. It's used when the caller doesn't specify `T` and TypeScript can't infer it:

```typescript
interface ApiResponse<T = unknown, E = string> {
  data: T | null;
  error: E | null;
}

function ok<T>(data: T): ApiResponse<T> {
  return { data, error: null };
}

const anything: ApiResponse = { data: 42, error: null };
const users = ok([{ id: 1 }]);
const failed: ApiResponse<string, { code: number }> = { data: null, error: { code: 404 } };
```

`ApiResponse` on its own means `ApiResponse<unknown, string>`. In `ok`, `T` is inferred from the argument, so `users.data` is `{ id: number }[] | null`. Defaults work together with constraints too: `<T extends object = {}>` means `T` must be an object type and is `{}` when not given.
--- test
assert.equal(anything.data, 42);
assert.equal(users.data?.[0].id, 1);
assert.equal(failed.error?.code, 404);

=== conditional-types
ask: What are conditional types in TypeScript?
ask: typescript infer keyword explained
--- answer
A conditional type picks one type or another depending on a condition, written like a ternary: `T extends U ? X : Y`. Inside the condition, `infer` captures part of a type into a new name:

```typescript
type IsString<T> = T extends string ? "yes" : "no";

type ElementOf<T> = T extends (infer Item)[] ? Item : never;

type Unwrap<T> = T extends Promise<infer Value> ? Unwrap<Value> : T;

const a: IsString<"hi"> = "yes";
const b: IsString<42> = "no";
const firstTag: ElementOf<string[]> = "news";
const loaded: Unwrap<Promise<Promise<number>>> = 7;
```

- `IsString<"hi">` is `"yes"` because `"hi"` is a string.
- `ElementOf<string[]>` matches `string[]` against `Item[]`, so `Item` is `string`.
- `Unwrap` peels promises repeatedly, so `Promise<Promise<number>>` becomes `number`. The built-in `Awaited<T>` does the same.

When `T` is a union, conditional types apply to each member separately: `IsString<string | number>` is `"yes" | "no"`. Built-ins such as `Exclude`, `Extract`, `NonNullable` and `ReturnType` are all conditional types.
--- test
assert.equal(a, "yes");
assert.equal(b, "no");
assert.equal(firstTag, "news");
assert.equal(loaded, 7);
// @ts-expect-error: IsString<42> is "no"
const wrong: IsString<42> = "yes";

=== branded-types
ask: How do I stop mixing up two kinds of IDs that are both strings in TypeScript?
ask: branded types typescript
--- answer
TypeScript compares types by shape, so a `UserId` and an `OrderId` that are both `string` are interchangeable, and passing one where the other belongs isn't an error. A "brand" adds a fake property that exists only in the type, making them distinct:

```typescript
type Brand<T, Name extends string> = T & { readonly __brand: Name };

type UserId = Brand<string, "UserId">;
type OrderId = Brand<string, "OrderId">;

function userId(id: string): UserId {
  return id as UserId;
}

function orderId(id: string): OrderId {
  return id as OrderId;
}

function cancelOrder(id: OrderId): string {
  return `cancelled ${id}`;
}

const order = orderId("o-17");
const user = userId("u-3");
const result = cancelOrder(order);
```

`cancelOrder(user)` is now a compile error, and so is passing a plain string. At runtime they're still ordinary strings, since `__brand` never exists. Create branded values only in small functions like `userId`, ideally ones that validate the format, so a value with the brand has been checked.
--- test
assert.equal(result, "cancelled o-17");
// @ts-expect-error: a UserId is not an OrderId
cancelOrder(user);
// @ts-expect-error: a plain string is not an OrderId
cancelOrder("o-1");

=== record-keyof-iterate
ask: How do I loop over the keys of an object with the right key type in TypeScript?
ask: Object.keys returns string[] instead of keyof
--- answer
`Object.keys` is typed `string[]` on purpose: an object can have more properties at runtime than its type lists. When you know the object has exactly its declared keys, narrow the result yourself:

```typescript
const defaults = { theme: "light", fontSize: 14, autosave: true };
type Setting = keyof typeof defaults;

function keysOf<T extends object>(obj: T): (keyof T)[] {
  return Object.keys(obj) as (keyof T)[];
}

const labels: string[] = [];
for (const key of keysOf(defaults)) {
  labels.push(`${key}=${String(defaults[key])}`);
}

function isSetting(key: string): key is Setting {
  return key in defaults;
}
```

With `keysOf`, `key` is `"theme" | "fontSize" | "autosave"`, so `defaults[key]` compiles. For keys that come from outside (like a URL or user input), check them with a guard such as `isSetting` instead of casting.
--- test
assert.deepEqual(labels, ["theme=light", "fontSize=14", "autosave=true"]);
assert.equal(isSetting("theme"), true);
assert.equal(isSetting("color"), false);
