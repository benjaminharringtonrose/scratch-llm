=== let-const-var
ask: What's the difference between let, const and var?
ask: should I use let or const in typescript
--- answer
All three declare variables; they differ in whether you can reassign and in scope:

```typescript
const limit = 3;
let attempts = 0;
attempts += 1;

const settings = { theme: "dark" };
settings.theme = "light";

const callbacks: (() => number)[] = [];
for (let i = 0; i < 3; i++) {
  callbacks.push(() => i);
}
const captured = callbacks.map((f) => f());
```

- **`const`**: can't be reassigned (`limit = 4` is an error). The value itself can still change if it's an object or array, which is why `settings.theme = "light"` works.
- **`let`**: can be reassigned. Like `const`, it's scoped to the nearest `{ }` block, and each loop iteration gets its own copy, so `captured` is `[0, 1, 2]`.
- **`var`**: the old way. It's scoped to the whole function rather than the block, and with `var i` the loop above would give `[3, 3, 3]`, because every callback shares one variable.

Use `const` by default, `let` when you really need to reassign, and never `var`.
--- test
assert.equal(attempts, 1);
assert.equal(settings.theme, "light");
assert.deepEqual(captured, [0, 1, 2]);
function reassign() {
  // @ts-expect-error: limit is const
  limit = 4;
}

=== equality-operators
ask: What is the difference between == and === in TypeScript?
ask: double equals vs triple equals javascript
--- answer
`===` (strict equality) compares without converting types: values are equal only if they have the same type and value. `==` (loose equality) converts types first, which leads to surprising results:

```typescript
const looseResults = [
  (0 as unknown) == "",
  (0 as unknown) == "0",
  ("" as unknown) == "0",
  (null as unknown) == undefined,
];
const strictResults = [
  (0 as unknown) === "",
  (null as unknown) === undefined,
];
```

With `==`, `0 == ""` and `0 == "0"` are both `true`, yet `"" == "0"` is `false`, so it isn't even consistent. With `===`, all of those are `false`. (TypeScript usually flags comparing a number with a string as an error anyway; the `as unknown` casts here are only there to show what JavaScript does.)

Always use `===` and `!==`. The one common exception is `value == null`, a short way to check for both `null` and `undefined` at once.

Note that neither compares objects by content: `{ a: 1 } === { a: 1 }` is `false`, because they're two different objects. Compare their fields, or use a deep-equality helper.
--- test
assert.deepEqual(looseResults, [true, true, false, true]);
assert.deepEqual(strictResults, [false, false]);

=== closures
ask: What is a closure in TypeScript?
ask: explain closures with an example
--- answer
A closure is a function that remembers the variables from the place where it was created, even after that outer function has returned:

```typescript
function makeCounter(start = 0) {
  let count = start;
  return {
    increment: () => ++count,
    reset: () => {
      count = start;
    },
    get value() {
      return count;
    },
  };
}

const clicks = makeCounter();
clicks.increment();
clicks.increment();
const afterTwo = clicks.value;

const other = makeCounter(10);
other.increment();
```

`makeCounter` has already returned, but `increment`, `reset` and `value` still share the `count` variable it created. Each call to `makeCounter` creates a fresh `count`, so `clicks` and `other` don't affect each other. Code outside can't reach `count` directly, so closures are also a simple way to keep state private.

Closures are everywhere: event handlers, `setTimeout` callbacks, React hooks and helpers like `debounce` all rely on them.
--- test
assert.equal(afterTwo, 2);
assert.equal(other.value, 11);
clicks.reset();
assert.equal(clicks.value, 0);
assert.equal(other.value, 11);

=== arrow-vs-function-this
ask: What's the difference between arrow functions and regular functions?
ask: why is this undefined in my callback
--- answer
The main difference is `this`. A regular function gets its own `this` depending on how it's called; an arrow function doesn't have one and uses the `this` of the code around it:

```typescript
class Timer {
  seconds = 0;

  tickArrow = () => {
    this.seconds++;
  };

  tickMethod() {
    this.seconds++;
  }
}

const timer = new Timer();
const callbacks = [timer.tickArrow];
callbacks.forEach((cb) => cb());

const detached = timer.tickMethod;
let error = "";
try {
  detached();
} catch (e) {
  error = (e as Error).constructor.name;
}
```

`tickArrow` still works when passed around as a callback, because its `this` was fixed when the object was created. `tickMethod`, called on its own as `detached()`, has `this` set to `undefined`, so `this.seconds` throws a `TypeError`. That's the classic "this is undefined" bug with event handlers and `setTimeout`.

Fixes: use arrow functions for callbacks, wrap the call (`() => timer.tickMethod()`), or bind it (`timer.tickMethod.bind(timer)`). Other differences: arrow functions can't be used with `new` and have no `arguments` object, which rarely matters in TypeScript code.
--- test
assert.equal(timer.seconds, 1);
assert.equal(error, "TypeError");

=== for-in-vs-for-of
ask: What's the difference between for...in and for...of?
ask: for in loop gives me strings instead of numbers
--- answer
`for...of` loops over the **values** of something iterable (arrays, strings, Maps, Sets). `for...in` loops over the **keys** of an object, as strings:

```typescript
const scores = [10, 20, 30];

const values: number[] = [];
for (const score of scores) values.push(score);

const keys: string[] = [];
for (const key in scores) keys.push(key);

const user = { name: "Ana", age: 30 };
const fields: string[] = [];
for (const field in user) fields.push(field);

const entries: string[] = [];
for (const [field, value] of Object.entries(user)) entries.push(`${field}: ${value}`);
```

On an array, `for...in` gives the indexes as strings (`"0"`, `"1"`, `"2"`), which is why `key + 1` gives `"01"` instead of `1`. Use `for...of` for arrays, and for objects use `for...of` over `Object.entries`, `Object.keys` or `Object.values`. `for...in` also includes inherited enumerable properties, which is another reason to avoid it.
--- test
assert.deepEqual(values, [10, 20, 30]);
assert.deepEqual(keys, ["0", "1", "2"]);
assert.deepEqual(fields, ["name", "age"]);
assert.deepEqual(entries, ["name: Ana", "age: 30"]);

=== cannot-read-undefined
ask: How do I fix "TypeError: Cannot read properties of undefined (reading 'name')"?
ask: cannot read properties of undefined typescript
--- answer
It means you wrote `something.name`, but `something` was `undefined` at that moment. The error is about the value *before* the dot. Common causes:

1. **Data that hasn't loaded yet**, such as React state that starts as `undefined` and is filled by a fetch.
2. **A lookup that found nothing**: `users.find(...)`, `array[i]` past the end, or `map.get(key)` for a missing key.
3. **A wrong property name or shape**, such as the API returning `data.user` when the code reads `data.profile`.

Find the value that's `undefined` (log it, or set a breakpoint), then handle the missing case on purpose:

```typescript
interface User {
  id: number;
  name: string;
}

const users: User[] = [{ id: 1, name: "Ana" }];

function nameOf(id: number): string {
  const user = users.find((u) => u.id === id);
  if (!user) return "Unknown user";
  return user.name;
}

const shortName = users.find((u) => u.id === 2)?.name ?? "Unknown user";
```

TypeScript helps here: with `strict` on, `find` returns `User | undefined`, and `user.name` without a check is a compile error. If you see this error in TypeScript code, look for a cast (`as`), a `!` or an `any` that hid the problem, or data from outside that didn't match its type.
--- test
assert.equal(nameOf(1), "Ana");
assert.equal(nameOf(2), "Unknown user");
assert.equal(shortName, "Unknown user");

=== regex-basics
ask: How do I use regular expressions in TypeScript?
ask: regex to extract numbers from a string typescript
--- answer
Write a regular expression between slashes, then use it with string and regex methods:

```typescript
const text = "Order 42 shipped on 2024-03-15, order 7 is pending.";

const hasDate = /\d{4}-\d{2}-\d{2}/.test(text);
const numbers = (text.match(/\d+/g) ?? []).map(Number);
const dateMatch = /(\d{4})-(\d{2})-(\d{2})/.exec(text);
const year = dateMatch ? Number(dateMatch[1]) : null;
const orders = [...text.matchAll(/order (\d+)/gi)].map((m) => Number(m[1]));
const masked = text.replace(/\d/g, "#");
```

- `test` returns whether there's a match.
- `match` with the `g` flag returns every match (or `null` when there are none, hence `?? []`).
- `exec` returns the first match with its capture groups: `dateMatch[1]` is what the first `( )` matched.
- `matchAll` gives every match with its groups. The `i` flag ignores case, so it finds both "Order" and "order".
- `replace` with `g` replaces every match.

Common pieces: `\d` a digit, `\w` a letter, digit or underscore, `\s` whitespace, `+` one or more, `*` zero or more, `?` optional, `{4}` exactly four, `^` and `$` the start and end of the string.
--- test
assert.equal(hasDate, true);
assert.deepEqual(numbers, [42, 2024, 3, 15, 7]);
assert.equal(year, 2024);
assert.deepEqual(orders, [42, 7]);
assert.equal(masked, "Order ## shipped on ####-##-##, order # is pending.");

=== named-groups-regex
ask: How do I use named capture groups in a TypeScript regex?
ask: parse a log line with regex typescript
--- answer
Write `(?<name>...)` to name a group, then read it from `match.groups`. It's much easier to read than counting `[1]`, `[2]`, `[3]`:

```typescript
interface LogEntry {
  time: string;
  level: string;
  message: string;
}

const LOG_LINE = /^\[(?<time>[\d:]+)\] (?<level>INFO|WARN|ERROR): (?<message>.*)$/;

function parseLogLine(line: string): LogEntry | null {
  const match = LOG_LINE.exec(line);
  if (!match?.groups) return null;
  const { time, level, message } = match.groups;
  return { time, level, message };
}

const entry = parseLogLine("[12:04:55] ERROR: Disk almost full");
const notALog = parseLogLine("hello");
```

`^` and `$` make the pattern match the whole line, and `(?<level>INFO|WARN|ERROR)` only accepts those three levels. Lines that don't match return `null`, so callers can skip them. The regex is created once at the top level rather than inside the function, so it isn't rebuilt on every call.
--- test
assert.deepEqual(entry, { time: "12:04:55", level: "ERROR", message: "Disk almost full" });
assert.equal(notALog, null);

=== intl-format
ask: How do I format money and numbers in TypeScript?
ask: format currency typescript
ask: add commas to a number in typescript
--- answer
Use the built-in `Intl` formatters. They handle thousands separators, decimals and currency symbols for any locale:

```typescript
const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const euros = new Intl.NumberFormat("de-DE", { style: "currency", currency: "EUR" });
const plain = new Intl.NumberFormat("en-US");
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
const compact = new Intl.NumberFormat("en-US", { notation: "compact" });

const price = usd.format(1234.5);
const priceDe = euros.format(1234.5);
const population = plain.format(8045311);
const rate = percent.format(0.1234);
const followers = compact.format(1530000);
```

`price` is `"$1,234.50"`, `population` is `"8,045,311"`, `rate` is `"12.3%"` and `followers` is `"1.5M"`. In German, the separators swap: `priceDe` is `"1.234,50 €"`. Create a formatter once and reuse it; building a new one for every number is slow in long lists. For money calculations, keep amounts in cents as whole numbers, and only format for display.
--- test
assert.equal(price, "$1,234.50");
assert.equal(population, "8,045,311");
assert.equal(rate, "12.3%");
assert.equal(followers, "1.5M");
assert.match(priceDe, /^1\.234,50\s€$/);

=== recursion-factorial-fib
ask: How does recursion work in TypeScript?
ask: write fibonacci in typescript
--- answer
A recursive function calls itself on a smaller piece of the problem, and stops at a base case that it can answer directly:

```typescript
function factorial(n: number): number {
  if (n <= 1) return 1;
  return n * factorial(n - 1);
}

function fibonacci(n: number, memo = new Map<number, number>()): number {
  if (n < 2) return n;
  const known = memo.get(n);
  if (known !== undefined) return known;
  const value = fibonacci(n - 1, memo) + fibonacci(n - 2, memo);
  memo.set(n, value);
  return value;
}

function fibonacciLoop(n: number): number {
  let [a, b] = [0, 1];
  for (let i = 0; i < n; i++) [a, b] = [b, a + b];
  return a;
}
```

`factorial(4)` is `4 * factorial(3)`, which unwinds down to the base case `factorial(1)`: 4 × 3 × 2 × 1 = 24.

A plain recursive Fibonacci (`fib(n - 1) + fib(n - 2)` with no memo) recomputes the same values over and over and becomes unusably slow around n = 40. Remembering results in a `Map` makes it fast. The loop version is simpler still and can't overflow the call stack, which very deep recursion can (usually somewhere past ten thousand calls).
--- test
assert.equal(factorial(4), 24);
assert.equal(factorial(0), 1);
assert.equal(fibonacci(10), 55);
assert.equal(fibonacci(70), 190392490709135);
assert.equal(fibonacciLoop(10), 55);

=== linked-list
ask: How do I implement a linked list in TypeScript?
ask: linked list class typescript
--- answer
Each node holds a value and a link to the next node. The list keeps the first node (the head), plus the last one (the tail) so adding at the end is fast:

```typescript
class ListNode<T> {
  constructor(public value: T, public next: ListNode<T> | null = null) {}
}

class LinkedList<T> {
  private head: ListNode<T> | null = null;
  private tail: ListNode<T> | null = null;
  size = 0;

  append(value: T): void {
    const node = new ListNode(value);
    if (this.tail) this.tail.next = node;
    else this.head = node;
    this.tail = node;
    this.size++;
  }

  prepend(value: T): void {
    this.head = new ListNode(value, this.head);
    if (!this.tail) this.tail = this.head;
    this.size++;
  }

  remove(value: T): boolean {
    let previous: ListNode<T> | null = null;
    for (let node = this.head; node; previous = node, node = node.next) {
      if (node.value !== value) continue;
      if (previous) previous.next = node.next;
      else this.head = node.next;
      if (node === this.tail) this.tail = previous;
      this.size--;
      return true;
    }
    return false;
  }

  *[Symbol.iterator](): Iterator<T> {
    for (let node = this.head; node; node = node.next) yield node.value;
  }
}
```

`append` and `prepend` are O(1); `remove` walks the list to find the value, so it's O(n). Removing has to fix up the links around the node, and `head` or `tail` when the node is at either end. The `Symbol.iterator` generator makes the list work with `for...of` and spread: `[...list]`.

In everyday TypeScript, an array is almost always the better choice; linked lists mostly show up in interviews and in data structures like LRU caches.
--- test
const list = new LinkedList<number>();
list.append(2);
list.append(3);
list.prepend(1);
assert.deepEqual([...list], [1, 2, 3]);
assert.equal(list.remove(3), true);
list.append(4);
assert.deepEqual([...list], [1, 2, 4]);
assert.equal(list.remove(1), true);
assert.equal(list.remove(9), false);
assert.deepEqual([...list], [2, 4]);
assert.equal(list.size, 2);

=== binary-tree
ask: How do I build a binary search tree in TypeScript?
ask: binary tree traversal typescript
--- answer
In a binary search tree, each node's left subtree holds smaller values and its right subtree larger ones. Inserting and searching follow those rules down from the root:

```typescript
interface TreeNode {
  value: number;
  left: TreeNode | null;
  right: TreeNode | null;
}

function insert(root: TreeNode | null, value: number): TreeNode {
  if (!root) return { value, left: null, right: null };
  if (value < root.value) root.left = insert(root.left, value);
  else if (value > root.value) root.right = insert(root.right, value);
  return root;
}

function contains(root: TreeNode | null, value: number): boolean {
  let node = root;
  while (node) {
    if (value === node.value) return true;
    node = value < node.value ? node.left : node.right;
  }
  return false;
}

function inOrder(root: TreeNode | null, out: number[] = []): number[] {
  if (root) {
    inOrder(root.left, out);
    out.push(root.value);
    inOrder(root.right, out);
  }
  return out;
}

function height(root: TreeNode | null): number {
  return root ? 1 + Math.max(height(root.left), height(root.right)) : 0;
}

let tree: TreeNode | null = null;
for (const n of [8, 3, 10, 1, 6, 14]) tree = insert(tree, n);
```

An in-order traversal (left, node, right) visits the values in sorted order. Search takes O(height) steps, which is about log₂(n) for a balanced tree, but inserting values that are already sorted makes the tree a long chain with O(n) search; self-balancing trees like red-black trees fix that.
--- test
assert.deepEqual(inOrder(tree), [1, 3, 6, 8, 10, 14]);
assert.equal(contains(tree, 6), true);
assert.equal(contains(tree, 7), false);
assert.equal(height(tree), 3);
assert.equal(height(null), 0);

=== bfs-grid
ask: How do I find the shortest path in a grid in TypeScript?
ask: breadth first search typescript
--- answer
Breadth-first search (BFS) explores the grid in rings: first every cell one step away, then two steps, and so on. The first time it reaches the goal is therefore along a shortest path:

```typescript
type Cell = [row: number, col: number];

function shortestPath(grid: string[], start: Cell, goal: Cell): number {
  const rows = grid.length;
  const cols = grid[0].length;
  const distance = new Map<string, number>([[start.join(","), 0]]);
  const queue: Cell[] = [start];
  for (let head = 0; head < queue.length; head++) {
    const [r, c] = queue[head];
    const steps = distance.get(`${r},${c}`)!;
    if (r === goal[0] && c === goal[1]) return steps;
    for (const [dr, dc] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const nr = r + dr;
      const nc = c + dc;
      const key = `${nr},${nc}`;
      if (nr < 0 || nc < 0 || nr >= rows || nc >= cols) continue;
      if (grid[nr][nc] === "#" || distance.has(key)) continue;
      distance.set(key, steps + 1);
      queue.push([nr, nc]);
    }
  }
  return -1;
}

const maze = [
  "..#.",
  "..#.",
  "....",
];
```

`#` marks a wall. The queue holds cells to explore, and `distance` records how far each visited cell is from the start, which also stops cells from being visited twice. Reading the queue with a `head` index instead of `queue.shift()` keeps it O(1) per step. It returns `-1` when the goal can't be reached.

In `maze`, going from the top-left `[0, 0]` to the top-right `[0, 3]` means going around the wall: down two rows, across, and back up, 7 steps.
--- test
assert.equal(shortestPath(maze, [0, 0], [0, 3]), 7);
assert.equal(shortestPath(maze, [0, 0], [0, 0]), 0);
assert.equal(shortestPath([".#."], [0, 0], [0, 2]), -1);

=== generators
ask: What are generator functions in TypeScript?
ask: function* yield typescript example
--- answer
A generator function (`function*`) can pause with `yield` and resume later, producing values one at a time instead of all at once:

```typescript
function* countUp(start: number, end: number): Generator<number> {
  for (let n = start; n <= end; n++) {
    yield n;
  }
}

function* naturals(): Generator<number> {
  let n = 1;
  while (true) yield n++;
}

function* take<T>(items: Iterable<T>, count: number): Generator<T> {
  if (count <= 0) return;
  let taken = 0;
  for (const item of items) {
    yield item;
    if (++taken >= count) return;
  }
}

const small = [...countUp(1, 5)];
const firstSquares = [...take(naturals(), 4)].map((n) => n * n);
```

Calling a generator returns an iterator; nothing runs until you ask for values with `for...of`, spread or `.next()`. That's what makes `naturals()` safe even though it loops forever: `take` stops asking after four values. Generators are handy for lazy sequences, walking trees, and producing items one at a time from a large source without building a big array first.
--- test
assert.deepEqual(small, [1, 2, 3, 4, 5]);
assert.deepEqual(firstSquares, [1, 4, 9, 16]);
const it = countUp(1, 2);
assert.deepEqual(it.next(), { value: 1, done: false });
assert.deepEqual(it.next(), { value: 2, done: false });
assert.equal(it.next().done, true);

=== set-operations
ask: How do I get the union and difference of two sets in TypeScript?
ask: typescript set intersection
--- answer
Recent JavaScript versions have built-in set methods (`a.union(b)`, `a.intersection(b)`, `a.difference(b)`), available in Node 22 and current browsers with `"lib": ["ESNext"]`. Where they aren't available, each is a line or two:

```typescript
function union<T>(a: Set<T>, b: Set<T>): Set<T> {
  return new Set([...a, ...b]);
}

function intersection<T>(a: Set<T>, b: Set<T>): Set<T> {
  return new Set([...a].filter((x) => b.has(x)));
}

function difference<T>(a: Set<T>, b: Set<T>): Set<T> {
  return new Set([...a].filter((x) => !b.has(x)));
}

const frontend = new Set(["ana", "bo", "cy"]);
const backend = new Set(["bo", "dee"]);

const everyone = union(frontend, backend);
const both = intersection(frontend, backend);
const onlyFrontend = difference(frontend, backend);
```

`everyone` is `{ana, bo, cy, dee}`, `both` is `{bo}`, and `onlyFrontend` is `{ana, cy}`. `Set.has` is constant time, so these are O(n) overall, much faster than comparing arrays with `includes` for large inputs.
--- test
assert.deepEqual([...everyone], ["ana", "bo", "cy", "dee"]);
assert.deepEqual([...both], ["bo"]);
assert.deepEqual([...onlyFrontend], ["ana", "cy"]);

=== local-storage-typed
ask: How do I save and load data from localStorage in TypeScript?
ask: typed localStorage helper
--- answer
`localStorage` only stores strings, so save with `JSON.stringify` and load with `JSON.parse`. A small helper keeps the types and handles missing or broken data:

```typescript
interface Store {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function save<T>(store: Store, key: string, value: T): void {
  store.setItem(key, JSON.stringify(value));
}

function load<T>(store: Store, key: string, fallback: T): T {
  const raw = store.getItem(key);
  if (raw === null) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}
```

In a browser, pass `localStorage` itself: `save(localStorage, "settings", { theme: "dark" })` and `load(localStorage, "settings", { theme: "light" })`. Taking the storage as a parameter makes the helpers easy to test with a fake store. The `fallback` covers a first visit and data that got corrupted. The `as T` trusts whatever was stored; if older versions of your app saved a different shape, validate the loaded value before using it.
--- test
const memory = new Map<string, string>();
const fakeStore: Store = {
  getItem: (key) => memory.get(key) ?? null,
  setItem: (key, value) => void memory.set(key, value),
};
save(fakeStore, "settings", { theme: "dark", fontSize: 16 });
assert.deepEqual(load(fakeStore, "settings", { theme: "light", fontSize: 14 }), { theme: "dark", fontSize: 16 });
assert.deepEqual(load(fakeStore, "missing", []), []);
memory.set("broken", "{not json");
assert.equal(load(fakeStore, "broken", 0), 0);
