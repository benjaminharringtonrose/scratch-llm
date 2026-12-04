=== interface-vs-type
ask: What's the difference between an interface and a type in TypeScript?
ask: interface vs type alias typescript, which should I use?
ask: When should I use interface instead of type in TypeScript?
--- answer
For describing the shape of an object, they're nearly interchangeable:

```typescript
interface PointA {
  x: number;
  y: number;
}

type PointB = {
  x: number;
  y: number;
};

const a: PointA = { x: 1, y: 2 };
const b: PointB = a;
```

The differences:

- **A `type` can name any type**, not just objects: unions (`type Id = string | number`), tuples, primitives, and mapped or conditional types. An interface can only describe an object shape.
- **Interfaces merge.** Declaring `interface Window { myGlobal: string }` twice adds the fields together, which is how libraries let you extend their types. Declaring the same `type` twice is an error.
- **Extending:** interfaces use `extends`; types use intersections (`type Admin = User & { role: string }`). Both work, but `extends` reports conflicting fields as an error, while an intersection quietly produces `never` for them.

A common rule: use `interface` for object shapes, especially public ones others may extend, and `type` for unions and everything else. Being consistent within a project matters more than which one you pick.
--- test
assert.equal(b.x + b.y, 3);

=== union-narrowing
ask: How do union types work in TypeScript?
ask: What is type narrowing in TypeScript?
ask: how do i handle a parameter that can be a string or a number in typescript
--- answer
A union type `A | B` means a value can be either one. TypeScript only lets you use what's valid for **every** member, until you check which one you have. That check is called narrowing:

```typescript
function formatId(id: string | number): string {
  if (typeof id === "number") {
    return id.toFixed(0).padStart(6, "0");
  }
  return id.toUpperCase();
}
```

Inside the `if`, TypeScript knows `id` is a `number`, so `toFixed` is allowed. After the `return`, the only possibility left is `string`, so `toUpperCase` is allowed too. Calling `id.toUpperCase()` before the check would be an error, because numbers don't have that method.

Besides `typeof`, you can narrow with `instanceof` (classes), `Array.isArray`, the `in` operator (`"email" in user`), equality checks (`if (value === null)`), and checks on a shared tag field.
--- test
assert.equal(formatId(42), "000042");
assert.equal(formatId("ab12"), "AB12");
function beforeCheck(id: string | number) {
  // @ts-expect-error: numbers have no toUpperCase
  return id.toUpperCase();
}

=== discriminated-union
ask: What is a discriminated union in TypeScript?
ask: How do I model different kinds of shapes with their own fields in TypeScript?
ask: tagged union typescript example
--- answer
A discriminated union is a union of object types that all share one literal field, the "tag", whose value tells them apart. Checking the tag narrows the whole object:

```typescript
type Shape =
  | { kind: "circle"; radius: number }
  | { kind: "rectangle"; width: number; height: number }
  | { kind: "triangle"; base: number; height: number };

function area(shape: Shape): number {
  switch (shape.kind) {
    case "circle":
      return Math.PI * shape.radius ** 2;
    case "rectangle":
      return shape.width * shape.height;
    case "triangle":
      return (shape.base * shape.height) / 2;
  }
}
```

In each `case`, TypeScript knows exactly which shape it has, so `shape.radius` is only allowed under `"circle"`. And with `strict` on, if you add a new kind to `Shape` and forget a case, TypeScript reports that `area` doesn't return a number on every path. This pattern is a good fit for API responses, actions in a reducer, and events.
--- test
assert.equal(area({ kind: "rectangle", width: 3, height: 4 }), 12);
assert.equal(area({ kind: "triangle", base: 6, height: 2 }), 6);
assert.ok(Math.abs(area({ kind: "circle", radius: 1 }) - Math.PI) < 1e-12);

=== exhaustive-never
ask: How do I make TypeScript give an error when I forget to handle a case in a switch?
ask: exhaustive switch check typescript never
--- answer
In the `default` branch, assign the value to a variable of type `never`. If every case is handled, the value really is `never` there and it compiles. If a case is missing, the leftover type can't be assigned to `never`, and TypeScript reports an error naming the case you forgot:

```typescript
type Status = "idle" | "loading" | "done";

function assertNever(value: never): never {
  throw new Error(`Unexpected value: ${String(value)}`);
}

function label(status: Status): string {
  switch (status) {
    case "idle":
      return "Waiting";
    case "loading":
      return "Loading…";
    case "done":
      return "Finished";
    default:
      return assertNever(status);
  }
}
```

If you add `"error"` to `Status` later, the `assertNever(status)` line fails to compile with "Argument of type 'string' is not assignable to parameter of type 'never'", pointing you to the switch to update. At runtime, `assertNever` also throws if an unexpected value sneaks in from untyped data.
--- test
assert.equal(label("loading"), "Loading…");
assert.throws(() => label("other" as Status));

=== generics-basics
ask: Explain generics in TypeScript simply.
ask: What does <T> mean in TypeScript?
ask: How do generic functions work in TypeScript?
--- answer
A generic is a type parameter: a placeholder for a type that gets filled in when the function is used. It lets one function work with many types while keeping the connection between them.

Without generics, a "first element" function either works for one type only or loses type information with `any`:

```typescript
function firstAny(items: any[]): any {
  return items[0];
}

function first<T>(items: T[]): T | undefined {
  return items[0];
}

const n = first([10, 20]);
const s = first(["a", "b"]);
```

With `first<T>`, TypeScript infers `T` from the argument: `n` is `number | undefined` and `s` is `string | undefined`. With `firstAny`, the result is `any` and TypeScript stops checking what you do with it.

You can also limit what `T` can be with `extends`:

```typescript
function longest<T extends { length: number }>(a: T, b: T): T {
  return a.length >= b.length ? a : b;
}
```

`longest` accepts anything with a `length` (strings, arrays) and returns the same type it was given.
--- test
assert.equal(n, 10);
assert.equal(s, "a");
assert.equal(longest("abc", "de"), "abc");
assert.deepEqual(longest([1], [1, 2]), [1, 2]);
assert.equal(firstAny([7]), 7);

=== generic-constraint-keyof
ask: How do I write a function that gets a property from an object in a type-safe way in TypeScript?
ask: what does keyof do in typescript
ask: K extends keyof T meaning
--- answer
`keyof T` is the union of `T`'s property names. Combined with generics, it lets a function accept only real keys and return the right type for each:

```typescript
function getProperty<T, K extends keyof T>(obj: T, key: K): T[K] {
  return obj[key];
}

const user = { name: "Ada", age: 36, admin: true };

const name = getProperty(user, "name");
const age = getProperty(user, "age");
```

Here `keyof typeof user` is `"name" | "age" | "admin"`. `K extends keyof T` means the key must be one of those, so `getProperty(user, "email")` is a compile error. The return type `T[K]` is an indexed access type: the type of property `K` on `T`. So `name` is a `string` and `age` is a `number`, not a vague `string | number | boolean`.
--- test
assert.equal(name, "Ada");
assert.equal(age, 36);
assert.equal(getProperty(user, "admin"), true);
// @ts-expect-error: not a key of user
getProperty(user, "email");

=== utility-types
ask: What are Partial, Pick, Omit and Record in TypeScript?
ask: Explain TypeScript utility types with examples.
ask: typescript partial vs pick vs omit
--- answer
They're built-in types that create new types from existing ones:

```typescript
interface User {
  id: number;
  name: string;
  email: string;
  password: string;
}

type UserUpdate = Partial<User>;
type PublicUser = Omit<User, "password">;
type Credentials = Pick<User, "email" | "password">;
type RolesByName = Record<string, "admin" | "member">;

function updateUser(user: User, changes: UserUpdate): User {
  return { ...user, ...changes };
}

function toPublic({ password, ...rest }: User): PublicUser {
  return rest;
}

const roles: RolesByName = { ada: "admin", bo: "member" };
```

- `Partial<User>`: every field becomes optional, which is handy for updates where you only send what changed.
- `Omit<User, "password">`: every field except the ones listed.
- `Pick<User, "email" | "password">`: only the fields listed.
- `Record<K, V>`: an object whose keys are `K` and values are `V`.

Others worth knowing: `Required<T>` (the opposite of `Partial`), `Readonly<T>`, `ReturnType<typeof fn>`, `Parameters<typeof fn>`, `Awaited<T>` (the value a promise resolves to), and `NonNullable<T>` (removes `null` and `undefined`).
--- test
const ada: User = { id: 1, name: "Ada", email: "ada@example.com", password: "secret" };
assert.equal(updateUser(ada, { name: "Ada L." }).name, "Ada L.");
assert.equal(updateUser(ada, { name: "Ada L." }).email, "ada@example.com");
assert.equal("password" in toPublic(ada), false);
assert.equal(roles.ada, "admin");

=== unknown-vs-any
ask: What's the difference between unknown and any in TypeScript?
ask: any vs unknown typescript
ask: Should I use any in TypeScript?
--- answer
Both can hold any value. The difference is what TypeScript lets you do with it:

- **`any` turns type checking off.** You can call methods, read properties, and pass it anywhere, and TypeScript won't complain, even if it crashes at runtime.
- **`unknown` is the safe version.** You can't do anything with it until you narrow it with a check.

```typescript
function lengthOf(value: unknown): number {
  if (typeof value === "string" || Array.isArray(value)) {
    return value.length;
  }
  return 0;
}

const parsed: unknown = JSON.parse('{"count": 3}');
let count = 0;
if (typeof parsed === "object" && parsed !== null && "count" in parsed && typeof parsed.count === "number") {
  count = parsed.count;
}
```

With `any`, `value.length` would compile even when `value` is a number, and you'd get `undefined` at runtime. With `unknown`, TypeScript forces the checks.

Use `unknown` for values from outside your program: `JSON.parse` results, API responses, `catch` errors, user input. Avoid `any`; when you truly need an escape hatch, keep it as small as possible.
--- test
assert.equal(lengthOf("hello"), 5);
assert.equal(lengthOf([1, 2]), 2);
assert.equal(lengthOf(42), 0);
function unchecked(value: unknown) {
  // @ts-expect-error: unknown must be narrowed first
  return value.length;
}
assert.equal(count, 3);

=== type-guard
ask: How do I write a custom type guard in TypeScript?
ask: What does "value is Type" mean in a TypeScript function return type?
ask: user-defined type guard typescript
--- answer
A type guard is a function that returns a boolean and tells TypeScript what the value is when it returns `true`. Its return type is written `value is SomeType`:

```typescript
interface Cat {
  name: string;
  meow(): string;
}

interface Dog {
  name: string;
  bark(): string;
}

function isCat(pet: Cat | Dog): pet is Cat {
  return "meow" in pet;
}

function speak(pet: Cat | Dog): string {
  if (isCat(pet)) {
    return pet.meow();
  }
  return pet.bark();
}
```

After `isCat(pet)` returns true, `pet` is a `Cat`; in the other branch it's a `Dog`. Type guards are also great with `filter`, which can't narrow by itself:

```typescript
const values = ["a", null, "b", undefined];
const strings = values.filter((v): v is string => typeof v === "string");
```

`strings` is typed `string[]` instead of `(string | null | undefined)[]`. Be careful: TypeScript trusts your guard, so if its check is wrong, the types will be wrong too.
--- test
const tom: Cat = { name: "Tom", meow: () => "meow" };
const rex: Dog = { name: "Rex", bark: () => "woof" };
assert.equal(speak(tom), "meow");
assert.equal(speak(rex), "woof");
assert.deepEqual(strings, ["a", "b"]);

=== optional-chaining
ask: What do ?. and ?? do in TypeScript?
ask: optional chaining and nullish coalescing explained
ask: How do I safely read a nested property that might be undefined in TypeScript?
--- answer
`?.` (optional chaining) stops and returns `undefined` if the value on its left is `null` or `undefined`, instead of throwing. `??` (nullish coalescing) gives a fallback when the left side is `null` or `undefined`:

```typescript
interface Order {
  customer?: {
    address?: { city: string };
    nickname?: string | null;
  };
  quantity?: number;
}

function cityOf(order: Order): string {
  return order.customer?.address?.city ?? "Unknown";
}

function quantityOf(order: Order): number {
  return order.quantity ?? 1;
}
```

`order.customer?.address?.city` is `undefined` if the customer or the address is missing, and `?? "Unknown"` replaces that with a default.

Prefer `??` over `||` for defaults: `||` also replaces `0`, `""` and `false`, while `??` only replaces `null` and `undefined`. With `order.quantity || 1`, an order with quantity `0` would wrongly become `1`.

`?.` also works for calls and indexes: `callback?.()` only calls the function if it exists, and `list?.[0]` reads the first item only if the list exists.
--- test
assert.equal(cityOf({}), "Unknown");
assert.equal(cityOf({ customer: { address: { city: "Rome" } } }), "Rome");
assert.equal(quantityOf({ quantity: 0 }), 0);
assert.equal(quantityOf({}), 1);

=== as-const
ask: What does "as const" do in TypeScript?
ask: as const typescript explained
--- answer
`as const` tells TypeScript to infer the narrowest, read-only type for a value instead of widening it:

```typescript
const sizes = ["small", "medium", "large"] as const;
type Size = (typeof sizes)[number];

const config = { retries: 3, mode: "fast" } as const;

function isSize(value: string): value is Size {
  return (sizes as readonly string[]).includes(value);
}
```

Without `as const`, `sizes` is `string[]`. With it, `sizes` is `readonly ["small", "medium", "large"]`, and `(typeof sizes)[number]` turns it into the union `"small" | "medium" | "large"`. This gives you a list of values you can loop over at runtime and a matching type, without writing the names twice.

For objects, `as const` makes every property `readonly` and keeps literal types: `config.mode` has type `"fast"` rather than `string`, and assigning `config.retries = 4` is a compile error.
--- test
assert.equal(sizes.length, 3);
assert.equal(isSize("medium"), true);
assert.equal(isSize("huge"), false);
assert.equal(config.mode, "fast");
// @ts-expect-error: read-only
config.retries = 4;

=== enum-vs-union
ask: Should I use an enum or a union of strings in TypeScript?
ask: typescript enum vs string literal union
ask: How do enums work in TypeScript?
--- answer
Both describe a fixed set of values:

```typescript
enum Direction {
  Up = "UP",
  Down = "DOWN",
}

type Dir = "UP" | "DOWN";

function move(direction: Direction): string {
  return `Moving ${direction}`;
}

function go(dir: Dir): string {
  return `Going ${dir}`;
}
```

Differences:

- **An enum is a real object at runtime.** TypeScript generates code for it, so you can loop over it with `Object.values(Direction)`. A union is types only and disappears when compiled.
- **Calling:** `move(Direction.Up)` needs the enum, and `move("UP")` is an error even though the value is the same. `go("UP")` just takes the string, which is convenient with JSON from an API.
- **Numeric enums** (without `= "UP"`) get values 0, 1, 2…, and any number is accepted where they're expected, which hides mistakes.

Many TypeScript codebases prefer string unions (often with an `as const` array when they need the values at runtime) because they're simpler and are erased completely. Enums are fine too, especially string enums; Node's built-in TypeScript support needs the `--experimental-transform-types` flag for them, since they aren't just types.
--- test
assert.equal(move(Direction.Up), "Moving UP");
assert.equal(go("DOWN"), "Going DOWN");
// @ts-expect-error: a string is not the enum
move("UP");
assert.deepEqual(Object.values(Direction), ["UP", "DOWN"]);

=== readonly
ask: How do I make an object or array read-only in TypeScript?
ask: readonly vs const typescript
--- answer
`const` stops you from reassigning the **variable**, but you can still change what's inside. `readonly` stops changes to **properties** and **arrays**:

```typescript
interface Settings {
  readonly theme: string;
  fontSize: number;
}

const settings: Settings = { theme: "dark", fontSize: 14 };
settings.fontSize = 16;

function total(values: readonly number[]): number {
  let sum = 0;
  for (const v of values) sum += v;
  return sum;
}

const frozen: Readonly<Settings> = { theme: "light", fontSize: 12 };
```

`settings.theme = "light"` would be a compile error, but `fontSize` can change. A `readonly number[]` parameter has no `push`, `pop` or `sort`, which promises callers that `total` won't modify their array. `Readonly<T>` makes every property of `T` read-only.

These checks only exist at compile time. For runtime protection, use `Object.freeze`.
--- test
assert.equal(settings.fontSize, 16);
assert.equal(total([1, 2, 3]), 6);
assert.equal(frozen.theme, "light");
// @ts-expect-error: read-only property
settings.theme = "light";
const numbersRO: readonly number[] = [1];
// @ts-expect-error: no push on readonly arrays
numbersRO.push(2);

=== function-types
ask: How do I type a callback function in TypeScript?
ask: How do I write the type of a function in TypeScript?
ask: typescript function type for a parameter
--- answer
Write the parameters and the return type with an arrow: `(value: number) => string`. You can use it inline or give it a name:

```typescript
type Comparator<T> = (a: T, b: T) => number;

function sortedBy<T>(items: T[], compare: Comparator<T>): T[] {
  return [...items].sort(compare);
}

function onEach(items: string[], callback: (item: string, index: number) => void): void {
  items.forEach((item, index) => callback(item, index));
}

const byLength: Comparator<string> = (a, b) => a.length - b.length;
```

A callback declared with fewer parameters still fits: `onEach(names, (item) => ...)` is fine even though the type lists `index` too. A `void` return type means the caller ignores whatever the callback returns.

For optional callbacks, mark the parameter optional and call it with `?.()`: `onDone?: () => void`, then `onDone?.()`.
--- test
assert.deepEqual(sortedBy(["ccc", "a", "bb"], byLength), ["a", "bb", "ccc"]);
const seen: string[] = [];
onEach(["x", "y"], (item, i) => { seen.push(`${i}:${item}`); });
assert.deepEqual(seen, ["0:x", "1:y"]);

=== optional-default-params
ask: How do optional parameters and default parameters work in TypeScript?
ask: typescript optional parameter question mark
--- answer
Add `?` to make a parameter optional (its type then includes `undefined`), or give it a default value:

```typescript
function greet(name: string, greeting?: string): string {
  return `${greeting ?? "Hello"}, ${name}!`;
}

function repeat(text: string, times = 2, separator = " "): string {
  return Array(times).fill(text).join(separator);
}
```

`greet("Ana")` works because `greeting` is optional, and inside the function it's `string | undefined`. With a default value like `times = 2`, TypeScript infers the type from the default and the parameter is never `undefined` inside the function.

Optional and default parameters must come after required ones. To skip a middle parameter, pass `undefined`: `repeat("hi", undefined, "-")` uses the default `times`.
--- test
assert.equal(greet("Ana"), "Hello, Ana!");
assert.equal(greet("Ana", "Hi"), "Hi, Ana!");
assert.equal(repeat("hi"), "hi hi");
assert.equal(repeat("hi", 3, "-"), "hi-hi-hi");
assert.equal(repeat("hi", undefined, "-"), "hi-hi");

=== tuples
ask: What is a tuple in TypeScript?
ask: How do I return two values from a function in TypeScript?
--- answer
A tuple is an array with a fixed length where each position has its own type. It's a light way to return several values:

```typescript
function minMax(numbers: number[]): [min: number, max: number] {
  return [Math.min(...numbers), Math.max(...numbers)];
}

const [low, high] = minMax([4, 1, 9]);

function useCounter(start: number): [number, () => number] {
  let count = start;
  return [count, () => ++count];
}
```

`[min: number, max: number]` is a tuple with labeled positions; the labels show up in your editor. Destructuring `const [low, high]` picks the values out by position. This is the pattern React's `useState` uses.

When there are more than two or three values, or their meaning isn't obvious from position, return an object instead (`{ min, max }`) so callers use names.
--- test
assert.equal(low, 1);
assert.equal(high, 9);
const [initial, next] = useCounter(5);
assert.equal(initial, 5);
assert.equal(next(), 6);
assert.equal(next(), 7);

=== index-signature
ask: How do I type an object with dynamic keys in TypeScript?
ask: typescript object with any string keys
ask: What is an index signature?
--- answer
Use an index signature, `{ [key: string]: ValueType }`, or the equivalent `Record<string, ValueType>`:

```typescript
interface Scores {
  [player: string]: number;
}

const scores: Scores = { ana: 10, bo: 7 };
scores.cy = 12;

function topPlayer(table: Record<string, number>): string | undefined {
  let best: string | undefined;
  for (const [player, score] of Object.entries(table)) {
    if (best === undefined || score > table[best]) best = player;
  }
  return best;
}
```

Watch out: by default TypeScript types `scores.dan` as `number` even though that key may not exist, so reading it gives `undefined` at runtime. Turning on `noUncheckedIndexedAccess` in `tsconfig.json` makes it `number | undefined`, which forces you to check. If the keys are dynamic and you add and remove them often, a `Map<string, number>` is usually a better fit than an object.
--- test
assert.equal(topPlayer(scores), "cy");
assert.equal(topPlayer({}), undefined);
assert.equal(scores.dan, undefined);

=== satisfies
ask: What does the satisfies operator do in TypeScript?
ask: satisfies vs type annotation typescript
--- answer
`satisfies` checks that a value matches a type **without changing the type TypeScript infers for it**. A type annotation does both: it checks and then widens the value to the annotated type.

```typescript
type Color = string | [number, number, number];

const annotated: Record<string, Color> = {
  red: [255, 0, 0],
  green: "#00ff00",
};

const palette = {
  red: [255, 0, 0],
  green: "#00ff00",
} satisfies Record<string, Color>;

const greenUpper = palette.green.toUpperCase();
const redChannel = palette.red[0];
```

With the annotation, `annotated.green` is `Color`, so calling `.toUpperCase()` on it is an error until you narrow it, and `annotated.blue` is allowed even though it doesn't exist. With `satisfies`, TypeScript still checks every entry is a valid `Color` (a typo like `[255, 0]` is caught), but `palette.green` keeps its precise type `string`, `palette.red` stays a tuple, and `palette.blue` is an error. Use `satisfies` for config objects and lookup tables where you want both checking and precise types.
--- test
assert.equal(greenUpper, "#00FF00");
assert.equal(redChannel, 255);
// @ts-expect-error: palette has no blue
palette.blue;
// @ts-expect-error: annotated.green is a Color, not a string
annotated.green.toUpperCase();
assert.ok(Array.isArray(annotated.red));

=== mapped-types
ask: What are mapped types in TypeScript?
ask: How do I make a type where every property of another type becomes a boolean?
--- answer
A mapped type builds a new object type by going over the keys of another type with `[K in keyof T]`:

```typescript
interface Form {
  name: string;
  email: string;
  age: number;
}

type Touched<T> = { [K in keyof T]: boolean };
type Errors<T> = { [K in keyof T]?: string };
type Getters<T> = { [K in keyof T as `get${Capitalize<string & K>}`]: () => T[K] };

const touched: Touched<Form> = { name: true, email: false, age: false };
const errors: Errors<Form> = { email: "Email is required" };

function makeGetters(form: Form): Getters<Form> {
  return {
    getName: () => form.name,
    getEmail: () => form.email,
    getAge: () => form.age,
  };
}
```

`Touched<Form>` has the same keys as `Form`, each a `boolean`. The `?` in `Errors` makes every key optional, so you only list fields that have errors. `Getters` uses `as` to rename keys with a template literal type, turning `name` into `getName`. Built-ins like `Partial`, `Readonly` and `Record` are mapped types themselves.
--- test
assert.equal(touched.name, true);
assert.equal(errors.email, "Email is required");
assert.equal(errors.name, undefined);
assert.equal(makeGetters({ name: "Al", email: "al@example.com", age: 30 }).getAge(), 30);

=== type-assertion
ask: What does "as" do in TypeScript?
ask: type assertion vs type casting typescript
ask: Is "as" in TypeScript the same as casting?
--- answer
`value as Type` is a **type assertion**: it tells the compiler to treat a value as a certain type. It doesn't convert or check anything at runtime, so it's not like casting in Java or C#:

```typescript
const input = "42" as unknown as number;
const realNumber = Number("42");

interface User {
  name: string;
}

function parseUser(json: string): User {
  const data: unknown = JSON.parse(json);
  if (typeof data === "object" && data !== null && "name" in data && typeof data.name === "string") {
    return { name: data.name };
  }
  throw new Error("Not a user");
}
```

`input` is still the string `"42"` at runtime even though TypeScript now thinks it's a number, so `input + 1` gives `"421"`. To actually convert, use `Number(...)`, `String(...)` and so on.

Assertions are for cases where you know more than the compiler, like `document.getElementById("app") as HTMLDivElement`. For outside data, prefer checking it (as in `parseUser`) over asserting, since a wrong assertion just moves the crash somewhere else.
--- test
assert.equal(typeof input, "string");
assert.equal(realNumber + 1, 43);
assert.equal(parseUser('{"name":"Ivy"}').name, "Ivy");
assert.throws(() => parseUser('{"id":1}'));

=== strict-null
ask: Object is possibly 'undefined'. How do I fix this TypeScript error?
ask: typescript error object is possibly null
ask: Why does TypeScript say "Object is possibly 'undefined'"?
--- answer
With `strictNullChecks` on (part of `strict`), TypeScript tracks values that might be `null` or `undefined`, and stops you from using them as if they were definitely there. Typical sources are `find`, optional properties, and `Map.get`:

```typescript
const users = [{ id: 1, name: "Ana" }, { id: 2, name: "Bo" }];

function nameOf(id: number): string {
  const user = users.find((u) => u.id === id);
  if (!user) {
    return "Unknown";
  }
  return user.name;
}

function nameOrDefault(id: number): string {
  return users.find((u) => u.id === id)?.name ?? "Unknown";
}
```

The fixes, from best to worst:

1. **Check first** (`if (!user) return ...`). After the check, TypeScript knows `user` is defined.
2. **Use `?.` and `??`** to read safely and supply a default.
3. **Throw** when a missing value is a bug: `if (!user) throw new Error(...)`.
4. **The non-null assertion `user!.name`** silences the error, but if you're wrong it crashes at runtime. Use it only when you know something the compiler can't see.

Don't turn off `strictNullChecks` to make the error go away; it catches real bugs.
--- test
assert.equal(nameOf(2), "Bo");
assert.equal(nameOf(9), "Unknown");
assert.equal(nameOrDefault(1), "Ana");
assert.equal(nameOrDefault(9), "Unknown");
function noCheck(id: number) {
  // @ts-expect-error: possibly undefined
  return users.find((u) => u.id === id).name;
}

=== return-type-utility
ask: How do I get the type of what a function returns in TypeScript?
ask: ReturnType typescript example
--- answer
Use `ReturnType<typeof fn>`. For async functions, wrap it in `Awaited` to get the resolved value instead of the `Promise`:

```typescript
function createUser(name: string) {
  return { id: Math.floor(Math.random() * 1000), name, createdAt: new Date() };
}

async function loadSettings() {
  return { theme: "dark", notifications: true };
}

type User = ReturnType<typeof createUser>;
type Settings = Awaited<ReturnType<typeof loadSettings>>;
type CreateArgs = Parameters<typeof createUser>;

const args: CreateArgs = ["Lin"];
const user: User = createUser(...args);
```

`User` is `{ id: number; name: string; createdAt: Date }`, taken straight from the function, so the type updates when the function changes. `typeof createUser` is needed because `ReturnType` takes a type, not a value. `Parameters` gives the parameter types as a tuple.
--- test
assert.equal(user.name, "Lin");
assert.ok(user.createdAt instanceof Date);
loadSettings().then((s: Settings) => assert.equal(s.theme, "dark"));

=== overloads
ask: How do function overloads work in TypeScript?
ask: typescript function overload example
--- answer
Overloads let one function have several call signatures, each with its own return type. You write the signatures first, then one implementation that handles all of them:

```typescript
function parse(input: string): number;
function parse(input: string[]): number[];
function parse(input: string | string[]): number | number[] {
  if (Array.isArray(input)) {
    return input.map(Number);
  }
  return Number(input);
}

const one = parse("7");
const many = parse(["1", "2"]);
```

Callers only see the two overload signatures, so `one` is a `number` and `many` is a `number[]`. With just the union signature, both would be `number | number[]` and callers would have to check. The implementation signature isn't callable directly; it just has to be compatible with every overload.

Often a union parameter or a generic is simpler. Reach for overloads when the return type depends on the argument type in a way those can't express.
--- test
assert.equal(one, 7);
assert.deepEqual(many, [1, 2]);

=== template-literal-types
ask: What are template literal types in TypeScript?
ask: typescript string pattern type
--- answer
Template literal types build string types the way template strings build strings:

```typescript
type Size = "sm" | "md" | "lg";
type Side = "top" | "bottom";
type Spacing = `${Side}-${Size}`;

type EventName<T extends string> = `on${Capitalize<T>}`;
type ClickHandler = EventName<"click">;

function spacing(value: Spacing): string {
  const [side, size] = value.split("-");
  return `${side}:${size}`;
}

const handlerName: ClickHandler = "onClick";
```

`Spacing` is every combination: `"top-sm" | "top-md" | "top-lg" | "bottom-sm" | ...`, six in all, so `spacing("left-sm")` is a compile error. `Capitalize`, `Uppercase`, `Lowercase` and `Uncapitalize` are built-in helpers for transforming string types. This is how libraries type things like CSS class names, event names and route paths.
--- test
assert.equal(spacing("top-lg"), "top:lg");
// @ts-expect-error: not a Spacing
spacing("left-sm");
assert.equal(handlerName, "onClick");
