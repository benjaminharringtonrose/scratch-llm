=== class-basics
ask: How do classes work in TypeScript?
ask: Show me a simple TypeScript class with a constructor and methods.
ask: typescript class example
--- answer
A class bundles data (fields) with the functions that use it (methods). TypeScript adds types and access modifiers to JavaScript classes:

```typescript
class BankAccount {
  private balance = 0;

  constructor(public readonly owner: string) {}

  deposit(amount: number): void {
    if (amount <= 0) throw new RangeError("Deposit must be positive");
    this.balance += amount;
  }

  withdraw(amount: number): boolean {
    if (amount > this.balance) return false;
    this.balance -= amount;
    return true;
  }

  get currentBalance(): number {
    return this.balance;
  }
}

const account = new BankAccount("Ana");
account.deposit(100);
const ok = account.withdraw(30);
```

- `private balance` can only be used inside the class, so outside code has to go through `deposit` and `withdraw`.
- `public readonly owner` in the constructor's parameters declares a field and sets it in one step; `readonly` means it can't change after construction.
- `get currentBalance()` is a getter: it's read like a property (`account.currentBalance`), not called.

`private` is checked only by TypeScript. For privacy that also holds at runtime, use JavaScript's `#balance` syntax.
--- test
assert.equal(ok, true);
assert.equal(account.currentBalance, 70);
assert.equal(account.withdraw(1000), false);
assert.equal(account.owner, "Ana");
assert.throws(() => account.deposit(-5), RangeError);
// @ts-expect-error: private
account.balance;
// @ts-expect-error: read-only
account.owner = "Bo";

=== inheritance
ask: How does inheritance work in TypeScript classes?
ask: extends and super in typescript
--- answer
A class can `extend` another to reuse its fields and methods. The subclass calls `super(...)` in its constructor before using `this`, and can override methods:

```typescript
class Animal {
  constructor(public name: string) {}

  describe(): string {
    return `${this.name} makes a sound`;
  }
}

class Dog extends Animal {
  constructor(name: string, public breed: string) {
    super(name);
  }

  override describe(): string {
    return `${this.name} the ${this.breed} barks`;
  }
}

const pets: Animal[] = [new Animal("Generic"), new Dog("Rex", "beagle")];
const descriptions = pets.map((pet) => pet.describe());
```

Each object uses its own class's `describe`, even when the array is typed `Animal[]`. The `override` keyword is optional by default, but with `noImplicitOverride` turned on TypeScript requires it, which catches typos where you meant to override a method but created a new one instead.

Inheritance works best for real "is a" relationships. For sharing behavior between unrelated classes, composition (giving a class an object that does the work) is usually more flexible.
--- test
assert.deepEqual(descriptions, ["Generic makes a sound", "Rex the beagle barks"]);
assert.ok(pets[1] instanceof Animal);

=== abstract-class
ask: What is an abstract class in TypeScript?
ask: abstract class vs interface typescript
--- answer
An abstract class is a base class that can't be created directly. It can mix finished methods with `abstract` ones that each subclass must write:

```typescript
abstract class Shape {
  abstract area(): number;

  describe(): string {
    return `${this.constructor.name} with area ${this.area().toFixed(2)}`;
  }
}

class Square extends Shape {
  constructor(private side: number) {
    super();
  }

  area(): number {
    return this.side ** 2;
  }
}

class Circle extends Shape {
  constructor(private radius: number) {
    super();
  }

  area(): number {
    return Math.PI * this.radius ** 2;
  }
}
```

`new Shape()` is a compile error, and a subclass that forgets `area` is too. Compared with an interface: an interface only describes a shape and produces no code, while an abstract class can carry shared code (like `describe`) and exists at runtime. A class can implement many interfaces but extend only one class.
--- test
assert.equal(new Square(3).describe(), "Square with area 9.00");
assert.equal(new Circle(1).describe(), "Circle with area 3.14");
// @ts-expect-error: cannot create an abstract class
new Shape();

=== implements-interface
ask: How do I make a class implement an interface in TypeScript?
ask: typescript implements keyword
--- answer
Use `implements`. TypeScript then checks that the class has everything the interface describes:

```typescript
interface Storage {
  get(key: string): string | undefined;
  set(key: string, value: string): void;
}

class MemoryStorage implements Storage {
  private data = new Map<string, string>();

  get(key: string): string | undefined {
    return this.data.get(key);
  }

  set(key: string, value: string): void {
    this.data.set(key, value);
  }
}

function rememberName(storage: Storage, name: string): void {
  storage.set("name", name);
}
```

Code like `rememberName` depends only on the `Storage` interface, so you can pass a `MemoryStorage` in tests and a version backed by a file or a database in production. `implements` doesn't change the class at all; it's only a check. Even without it, any object with matching `get` and `set` methods would be accepted, because TypeScript compares shapes, not names.
--- test
const memory = new MemoryStorage();
rememberName(memory, "Ivy");
assert.equal(memory.get("name"), "Ivy");
assert.equal(memory.get("missing"), undefined);

=== static-members
ask: What does static mean in a TypeScript class?
ask: static method typescript example
--- answer
A `static` member belongs to the class itself, not to each object. You use it through the class name:

```typescript
class Temperature {
  static readonly FREEZING_C = 0;
  private static created = 0;

  private constructor(public readonly celsius: number) {
    Temperature.created++;
  }

  static fromCelsius(c: number): Temperature {
    return new Temperature(c);
  }

  static fromFahrenheit(f: number): Temperature {
    return new Temperature(((f - 32) * 5) / 9);
  }

  static count(): number {
    return Temperature.created;
  }

  isFreezing(): boolean {
    return this.celsius <= Temperature.FREEZING_C;
  }
}
```

Static methods like `fromFahrenheit` are a common way to offer named constructors. Making the real constructor `private` forces callers to use them, so `new Temperature(5)` is an error outside the class. The static `created` counter is shared by every instance.
--- test
const boiling = Temperature.fromFahrenheit(212);
assert.equal(boiling.celsius, 100);
assert.equal(Temperature.fromCelsius(-2).isFreezing(), true);
assert.equal(Temperature.count(), 2);
// @ts-expect-error: the constructor is private
new Temperature(5);

=== object-destructuring
ask: How does destructuring work in TypeScript?
ask: object destructuring with types typescript
ask: how do i pull properties out of an object into variables
--- answer
Destructuring copies properties out of an object (or elements out of an array) into variables in one line:

```typescript
interface Options {
  url: string;
  method?: "GET" | "POST";
  retries?: number;
}

function request({ url, method = "GET", retries = 3 }: Options): string {
  return `${method} ${url} (retries: ${retries})`;
}

const point = { x: 3, y: 4, label: "A" };
const { x, y: vertical, ...rest } = point;

const [first, , third = 0] = [10, 20];
```

- In `request`, the parameter is destructured directly, with defaults for the optional fields. The type annotation goes after the whole pattern (`}: Options`), not inside it.
- `y: vertical` renames: it reads `point.y` into a variable called `vertical`.
- `...rest` collects the remaining properties: here `{ label: "A" }`.
- Array destructuring goes by position; an empty slot skips an element, and `third = 0` is a default used because there's no third element.
--- test
assert.equal(request({ url: "/a" }), "GET /a (retries: 3)");
assert.equal(request({ url: "/b", method: "POST", retries: 1 }), "POST /b (retries: 1)");
assert.equal(x, 3);
assert.equal(vertical, 4);
assert.deepEqual(rest, { label: "A" });
assert.equal(first, 10);
assert.equal(third, 0);

=== spread-copy
ask: How do I copy an object in TypeScript?
ask: shallow copy vs deep copy typescript
ask: spread operator objects typescript
--- answer
The spread operator `{ ...obj }` makes a **shallow** copy: a new top-level object, but nested objects are still shared. `structuredClone` makes a **deep** copy:

```typescript
interface Profile {
  name: string;
  tags: string[];
  address: { city: string };
}

const original: Profile = { name: "Ana", tags: ["admin"], address: { city: "Rome" } };

const shallow = { ...original, name: "Ana B." };
shallow.tags.push("editor");

const deep = structuredClone(original);
deep.address.city = "Milan";
```

Changing `shallow.name` doesn't touch `original`, but `shallow.tags` is the same array as `original.tags`, so pushing to it changes both. `structuredClone` copies everything, so `deep.address.city = "Milan"` leaves `original` in Rome.

Spread is also how you "update" objects immutably, which React state needs: `{ ...user, name: "New" }` creates a new object with one field changed. `structuredClone` works on plain data, dates, maps and sets, but not on functions or class methods.
--- test
assert.equal(original.name, "Ana");
assert.deepEqual(original.tags, ["admin", "editor"]);
assert.equal(original.address.city, "Rome");
assert.equal(deep.address.city, "Milan");

=== object-entries
ask: How do I loop over an object's keys and values in TypeScript?
ask: Object.entries typescript
ask: iterate object typescript
--- answer
`Object.entries` gives you `[key, value]` pairs, and `Object.keys` and `Object.values` give just one side:

```typescript
const prices: Record<string, number> = { apple: 1.2, bread: 3.5, milk: 2 };

const lines: string[] = [];
for (const [item, price] of Object.entries(prices)) {
  lines.push(`${item}: $${price.toFixed(2)}`);
}

const total = Object.values(prices).reduce((sum, p) => sum + p, 0);

const discounted = Object.fromEntries(
  Object.entries(prices).map(([item, price]) => [item, price * 0.9]),
);
```

`Object.fromEntries` turns pairs back into an object, so `entries`, then `map`, then `fromEntries` is the usual way to transform every value.

One TypeScript quirk: `Object.keys(obj)` is typed `string[]`, not `(keyof typeof obj)[]`, because an object can have more properties than its type lists. If you know the object has exactly its declared keys, cast: `Object.keys(obj) as (keyof typeof obj)[]`.
--- test
assert.deepEqual(lines, ["apple: $1.20", "bread: $3.50", "milk: $2.00"]);
assert.ok(Math.abs(total - 6.7) < 1e-9);
assert.ok(Math.abs(discounted.bread - 3.15) < 1e-9);

=== map-vs-object
ask: When should I use a Map instead of an object in TypeScript?
ask: Map vs object typescript
--- answer
Both store key–value pairs. Use a **`Map`** when keys are dynamic, added and removed at runtime; use an **object** for a fixed set of known fields:

```typescript
const visits = new Map<string, number>();
visits.set("home", 1);
visits.set("about", 2);
visits.delete("about");

const byUser = new Map<{ id: number }, string>();
const alice = { id: 1 };
byUser.set(alice, "admin");

const config = { theme: "dark", pageSize: 20 };
```

Why `Map` for dynamic data:

- **Any key type**: objects, numbers and so on, compared by identity. Object keys are always converted to strings.
- **No inherited keys**: a plain object has `"constructor"` and `"toString"` from its prototype, which can collide with your keys.
- **`size`**, insertion order, and fast adding and deleting are built in.

Objects win for records with known fields (like `config`), for JSON (a `Map` doesn't serialize with `JSON.stringify`), and when you want TypeScript to know each field's type.
--- test
assert.equal(visits.size, 1);
assert.equal(visits.get("home"), 1);
assert.equal(byUser.get(alice), "admin");
assert.equal(byUser.get({ id: 1 }), undefined);
assert.equal(JSON.stringify(new Map([["a", 1]])), "{}");

=== date-format
ask: How do I format a date as YYYY-MM-DD in TypeScript?
ask: format date typescript
--- answer
Build it from the date's parts, padding month and day to two digits:

```typescript
function formatDate(date: Date): string {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

const display = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeZone: "UTC" }).format(
  new Date(Date.UTC(2024, 2, 9)),
);
```

`getMonth()` counts from 0, so January is 0 and you add 1. These getters use the computer's local time zone; use `getUTCFullYear`, `getUTCMonth` and `getUTCDate` if you want UTC.

Avoid `date.toISOString().slice(0, 10)` for local dates: it converts to UTC first, so late in the evening in the Americas it gives tomorrow's date. For dates shown to people, `Intl.DateTimeFormat` formats them in the user's language; `display` above is `"Mar 9, 2024"`.
--- test
assert.equal(formatDate(new Date(2024, 0, 5)), "2024-01-05");
assert.equal(formatDate(new Date(2023, 11, 31)), "2023-12-31");
assert.equal(display, "Mar 9, 2024");

=== days-between
ask: How do I calculate the number of days between two dates in TypeScript?
ask: difference between dates in days typescript
--- answer
Subtract the dates to get milliseconds, then divide by the milliseconds in a day. Using UTC dates avoids off-by-one errors from daylight saving time, when a "day" can be 23 or 25 hours long:

```typescript
const MS_PER_DAY = 24 * 60 * 60 * 1000;

function daysBetween(start: Date, end: Date): number {
  const a = Date.UTC(start.getFullYear(), start.getMonth(), start.getDate());
  const b = Date.UTC(end.getFullYear(), end.getMonth(), end.getDate());
  return Math.round((b - a) / MS_PER_DAY);
}
```

`Date.UTC` turns each calendar date into a timestamp at midnight UTC, ignoring the time of day, so the difference is a whole number of days. The result is negative when `end` is before `start`.
--- test
assert.equal(daysBetween(new Date(2024, 0, 1), new Date(2024, 0, 31)), 30);
assert.equal(daysBetween(new Date(2024, 1, 1), new Date(2024, 2, 1)), 29);
assert.equal(daysBetween(new Date(2024, 2, 9, 23, 0), new Date(2024, 2, 11, 1, 0)), 2);
assert.equal(daysBetween(new Date(2024, 0, 10), new Date(2024, 0, 1)), -9);

=== random-int
ask: How do I get a random integer between two numbers in TypeScript?
ask: random number in range typescript
ask: pick a random element from an array typescript
--- answer
`Math.random()` gives a number from 0 (inclusive) to 1 (exclusive). Scale it to the size of the range and round down:

```typescript
function randomInt(min: number, max: number): number {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

function randomItem<T>(items: readonly T[]): T | undefined {
  return items[Math.floor(Math.random() * items.length)];
}

function shuffle<T>(items: readonly T[]): T[] {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}
```

`randomInt(1, 6)` includes both ends, like a die. `shuffle` is the Fisher–Yates shuffle, which gives every order the same chance; the popular `items.sort(() => Math.random() - 0.5)` does not.

`Math.random` isn't safe for passwords, tokens or anything security-related. Use `crypto.getRandomValues` or `crypto.randomUUID()` for those.
--- test
for (let i = 0; i < 200; i++) {
  const n = randomInt(1, 6);
  assert.ok(n >= 1 && n <= 6 && Number.isInteger(n));
}
assert.equal(randomItem([]), undefined);
assert.ok(["a", "b"].includes(randomItem(["a", "b"])!));
assert.deepEqual(shuffle([3, 1, 2]).sort(), [1, 2, 3]);

=== stack-queue
ask: How do I implement a stack and a queue in TypeScript?
ask: Write a generic Stack class in TypeScript.
--- answer
A stack is last in, first out; a queue is first in, first out. An array handles both, wrapped in a generic class for a clear API:

```typescript
class Stack<T> {
  private items: T[] = [];

  push(item: T): void {
    this.items.push(item);
  }

  pop(): T | undefined {
    return this.items.pop();
  }

  peek(): T | undefined {
    return this.items[this.items.length - 1];
  }

  get size(): number {
    return this.items.length;
  }
}

class Queue<T> {
  private items: T[] = [];
  private head = 0;

  enqueue(item: T): void {
    this.items.push(item);
  }

  dequeue(): T | undefined {
    if (this.head >= this.items.length) return undefined;
    const item = this.items[this.head++];
    if (this.head > 1000 && this.head * 2 > this.items.length) {
      this.items = this.items.slice(this.head);
      this.head = 0;
    }
    return item;
  }

  get size(): number {
    return this.items.length - this.head;
  }
}
```

The queue tracks a `head` index instead of calling `shift()`, because `shift()` moves every remaining element and gets slow for big queues. It trims the used part now and then so memory doesn't grow forever.
--- test
const stack = new Stack<number>();
stack.push(1);
stack.push(2);
assert.equal(stack.peek(), 2);
assert.equal(stack.pop(), 2);
assert.equal(stack.size, 1);
const queue = new Queue<string>();
queue.enqueue("a");
queue.enqueue("b");
assert.equal(queue.dequeue(), "a");
assert.equal(queue.size, 1);
assert.equal(queue.dequeue(), "b");
assert.equal(queue.dequeue(), undefined);
for (let i = 0; i < 5000; i++) queue.enqueue(String(i));
for (let i = 0; i < 4999; i++) queue.dequeue();
assert.equal(queue.dequeue(), "4999");

=== binary-search
ask: Write a binary search in TypeScript.
ask: binary search sorted array typescript
--- answer
Binary search finds a value in a **sorted** array by checking the middle and discarding the half that can't contain it, so it takes O(log n) steps:

```typescript
function binarySearch(sorted: readonly number[], target: number): number {
  let low = 0;
  let high = sorted.length - 1;
  while (low <= high) {
    const mid = Math.floor((low + high) / 2);
    if (sorted[mid] === target) return mid;
    if (sorted[mid] < target) low = mid + 1;
    else high = mid - 1;
  }
  return -1;
}
```

It returns the index of `target`, or `-1` if it isn't there. A million-element array needs at most 20 comparisons, compared with up to a million for `indexOf`. The array must be sorted in ascending order; on an unsorted array the result is meaningless.
--- test
const sortedList = [1, 3, 5, 7, 9, 11];
assert.equal(binarySearch(sortedList, 7), 3);
assert.equal(binarySearch(sortedList, 1), 0);
assert.equal(binarySearch(sortedList, 11), 5);
assert.equal(binarySearch(sortedList, 4), -1);
assert.equal(binarySearch([], 1), -1);

=== memoize
ask: Write a memoize function in TypeScript.
ask: How do I cache function results in TypeScript?
--- answer
Memoizing stores each result by its arguments, so calling again with the same arguments returns the stored value instead of recomputing it:

```typescript
function memoize<A extends string | number, R>(fn: (arg: A) => R): (arg: A) => R {
  const cache = new Map<A, R>();
  return (arg: A) => {
    if (cache.has(arg)) return cache.get(arg)!;
    const result = fn(arg);
    cache.set(arg, result);
    return result;
  };
}

const fibonacci: (n: number) => number = memoize((n: number): number =>
  n < 2 ? n : fibonacci(n - 1) + fibonacci(n - 2),
);
```

The recursive `fibonacci` calls the memoized version of itself, so each `n` is computed once: `fibonacci(90)` is instant instead of taking longer than the age of the universe. The `!` after `cache.get(arg)` is safe because `has` just confirmed the key exists (checking `has` rather than whether `get` returned `undefined` also handles functions that return `undefined`).

This version takes one string or number argument, which works as a `Map` key directly. For several arguments, build a key such as `JSON.stringify(args)`. Only memoize pure functions, whose result depends only on their arguments.
--- test
assert.equal(fibonacci(10), 55);
assert.equal(fibonacci(90), 2880067194370816000);
let calls = 0;
const square = memoize((n: number) => { calls++; return n * n; });
square(4);
square(4);
assert.equal(calls, 1);
