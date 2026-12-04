=== bug-float-sum
ask: Why does 0.1 + 0.2 not equal 0.3 in TypeScript?
ask: |
  Why does this test fail?

  ```typescript
  const total = 0.1 + 0.2;
  console.log(total === 0.3); // false
  ```
--- answer
Numbers in JavaScript (and so TypeScript) are binary floating point. Most decimal fractions, including 0.1 and 0.2, can't be stored exactly in binary, so the sum comes out as `0.30000000000000004`.

Compare with a small tolerance instead of `===`, or avoid fractions entirely where exact results matter:

```typescript
const total = 0.1 + 0.2;

function nearlyEqual(a: number, b: number, epsilon = 1e-9): boolean {
  return Math.abs(a - b) < epsilon;
}

const priceCents = 1999 + 1;
const display = (priceCents / 100).toFixed(2);
```

`nearlyEqual(total, 0.3)` is `true`. For money, store whole cents (`1999` instead of `19.99`), do the arithmetic on integers, and only divide by 100 when displaying. Integers are exact up to `Number.MAX_SAFE_INTEGER` (about 9 quadrillion).
--- test
assert.equal(total === 0.3, false);
assert.equal(nearlyEqual(total, 0.3), true);
assert.equal(display, "20.00");

=== bug-parseint-map
ask: |
  Why does this give [1, NaN, NaN]?

  ```typescript
  const numbers = ["1", "2", "3"].map(parseInt);
  ```
--- answer
`map` calls its callback with three arguments: the element, its **index**, and the array. `parseInt` takes two: the string and a **radix** (the number base). So the calls are:

- `parseInt("1", 0)`: radix 0 means "guess", so base 10: `1`
- `parseInt("2", 1)`: base 1 isn't valid: `NaN`
- `parseInt("3", 2)`: base 2 only has the digits 0 and 1: `NaN`

Pass only the element:

```typescript
const numbers = ["1", "2", "3"].map((s) => parseInt(s, 10));
const alsoNumbers = ["1", "2", "3"].map(Number);
```

`Number` takes just one argument, so passing it directly is safe. The difference between them: `parseInt("12px", 10)` is `12` (it stops at the first non-digit), while `Number("12px")` is `NaN`.
--- test
assert.deepEqual(["1", "2", "3"].map(parseInt), [1, NaN, NaN]);
assert.deepEqual(numbers, [1, 2, 3]);
assert.deepEqual(alsoNumbers, [1, 2, 3]);

=== bug-date-month
ask: |
  Why is this date in February instead of January?

  ```typescript
  const newYear = new Date(2024, 1, 1);
  ```
ask: javascript date month off by one
--- answer
In the `Date` constructor, months count from **0**: January is `0`, February is `1`, December is `11`. Days of the month count from 1 as usual, which makes it easy to mix up.

```typescript
const newYear = new Date(2024, 0, 1);
const month = newYear.getMonth() + 1;

const fromString = new Date("2024-01-01T00:00:00");
const monthName = newYear.toLocaleString("en-US", { month: "long" });
```

`getMonth()` is zero-based too, so add 1 when showing a month number. A date string like `"2024-01-01T00:00:00"` uses normal month numbers. Careful with date-only strings: `new Date("2024-01-01")` is read as midnight **UTC**, which can show up as December 31 in time zones west of UTC; adding the time (as here) makes it local time.
--- test
assert.equal(newYear.getMonth(), 0);
assert.equal(month, 1);
assert.equal(fromString.getTime(), newYear.getTime());
assert.equal(monthName, "January");

=== bug-missing-await
ask: |
  Why does this log "Promise { <pending> }" instead of the user?

  ```typescript
  async function getUser(id: number) {
    return { id, name: "Ana" };
  }

  const user = getUser(1);
  console.log(user);
  ```
--- answer
An `async` function always returns a promise. Without `await`, `user` is that promise, not the value inside it. Add `await` (inside an async function, or at the top level of an ES module):

```typescript
async function getUser(id: number) {
  return { id, name: "Ana" };
}

async function main(): Promise<string> {
  const user = await getUser(1);
  return user.name;
}
```

TypeScript usually catches this one: `user` is typed `Promise<{ id: number; name: string }>`, so `user.name` is a compile error. A missing `await` on a call whose result you don't use, such as `saveUser(user);`, is sneakier: errors from it go unhandled, and the code after it runs before the save finishes. The lint rule `@typescript-eslint/no-floating-promises` flags those.
--- test
(async () => {
  assert.ok(getUser(1) instanceof Promise);
  assert.equal(await main(), "Ana");
})();

=== bug-sort-mutates
ask: |
  Why did my original array change?

  ```typescript
  const scores = [30, 10, 20];
  const ranked = scores.sort((a, b) => b - a);
  ```
--- answer
`sort` sorts the array **in place** and returns the same array, so `ranked` and `scores` are one array and both are now `[30, 20, 10]`. `reverse` and `splice` change the array in place too.

Sort a copy instead:

```typescript
const scores = [30, 10, 20];
const ranked = [...scores].sort((a, b) => b - a);
const rankedToo = scores.toSorted((a, b) => b - a);
```

`[...scores]` makes a shallow copy first. `toSorted` (along with `toReversed` and `toSpliced`) returns a new array and leaves the original alone; it's available in Node 20+ and current browsers, with `"lib": ["ES2023"]` or later in `tsconfig.json`.
--- test
assert.deepEqual(scores, [30, 10, 20]);
assert.deepEqual(ranked, [30, 20, 10]);
assert.deepEqual(rankedToo, [30, 20, 10]);

=== bug-shallow-copy
ask: |
  I copied an object with spread, but changing the copy changed the original. Why?

  ```typescript
  const original = { name: "Ana", tags: ["admin"] };
  const copy = { ...original };
  copy.tags.push("editor");
  ```
ask: deep copy object typescript
--- answer
Spread makes a **shallow** copy: the top-level properties are copied, but nested objects and arrays are shared. `copy.tags` and `original.tags` are the same array, so pushing to one changes both.

Either copy the nested parts too, or make a deep copy:

```typescript
const original = { name: "Ana", tags: ["admin"] };

const updated = { ...original, tags: [...original.tags, "editor"] };

const deep = structuredClone(original);
deep.tags.push("viewer");
```

The first way copies just the part you're changing, which is the usual pattern for updating React state. `structuredClone` (built into Node 17+ and browsers) copies everything, nested arrays, objects, Maps, Sets and Dates included. It can't copy functions or class instances' methods. Avoid `JSON.parse(JSON.stringify(x))` as a deep copy: it turns Dates into strings and drops `undefined` values.
--- test
assert.deepEqual(original.tags, ["admin"]);
assert.deepEqual(updated.tags, ["admin", "editor"]);
assert.deepEqual(deep.tags, ["admin", "viewer"]);

=== bug-nan-check
ask: |
  Why is this check never true?

  ```typescript
  const value = Number("abc");
  if (value === NaN) {
    console.log("not a number");
  }
  ```
--- answer
`NaN` is the one value that isn't equal to anything, including itself, so `value === NaN` is always `false`. Use `Number.isNaN`:

```typescript
const value = Number("abc");
const isBad = Number.isNaN(value);

function parseQuantity(text: string): number | null {
  const n = Number(text);
  return Number.isFinite(n) && text.trim() !== "" ? n : null;
}
```

`Number.isFinite` is often the better check for user input, since it also rejects `Infinity`. Avoid the older global `isNaN`, which converts its argument first: `isNaN("hello")` is `true` even though `"hello"` is a string, not `NaN`. TypeScript 5.0 and later reports `value === NaN` as an error ("This condition will always return 'false'").
--- test
assert.equal(isBad, true);
assert.equal(parseQuantity("12"), 12);
assert.equal(parseQuantity("abc"), null);
assert.equal(parseQuantity(""), null);
assert.equal(parseQuantity("1e400"), null);

=== bug-stale-closure
ask: |
  Why does my counter only go up by one when I click this button?

  ```tsx
  const [count, setCount] = useState(0);
  function addThree() {
    setCount(count + 1);
    setCount(count + 1);
    setCount(count + 1);
  }
  ```
check: no
--- answer
`count` is a constant for this render. All three calls compute `0 + 1` and set the count to `1`; none of them sees the others' updates, because React applies state changes on the next render.

Pass a function instead. React calls it with the latest pending value:

```tsx
function addThree() {
  setCount((c) => c + 1);
  setCount((c) => c + 1);
  setCount((c) => c + 1);
}
```

Now each update builds on the previous one, so the count goes up by 3. Use the function form whenever the new state depends on the old one. The same "stale value" issue appears in `setTimeout` callbacks and in effects with missing dependencies, which keep reading the `count` from the render in which they were created.

=== bug-object-key-number
ask: |
  Why are my object keys strings when I used numbers?

  ```typescript
  const counts: Record<number, number> = {};
  counts[1] = 5;
  console.log(Object.keys(counts)); // ["1"]
  ```
--- answer
Object keys are always strings (or symbols). `counts[1]` is stored under the key `"1"`, and `Object.keys` returns it as a string, even though the TypeScript type says `number`. If you then do `key + 1`, you get `"11"`.

Convert when reading the keys, or use a `Map`, which keeps keys as they are:

```typescript
const counts: Record<number, number> = {};
counts[1] = 5;
counts[2] = 3;
const ids = Object.keys(counts).map(Number);

const byId = new Map<number, number>();
byId.set(1, 5);
byId.set(2, 3);
const mapIds = [...byId.keys()];
```

`ids` and `mapIds` are both `[1, 2]`, as numbers. A `Map` is also the better choice when keys come from user data, since a plain object has inherited properties such as `"constructor"`.
--- test
assert.deepEqual(Object.keys(counts), ["1", "2"]);
assert.deepEqual(ids, [1, 2]);
assert.deepEqual(mapIds, [1, 2]);
assert.equal(typeof ids[0], "number");

=== bug-off-by-one
ask: |
  This should return the last 3 items, but it returns 2. What's wrong?

  ```typescript
  function lastThree(items: string[]): string[] {
    return items.slice(items.length - 2);
  }
  ```
--- answer
`slice(start)` returns everything from `start` to the end, so to get the last 3 items, start at `items.length - 3`. With 5 items, `items.length - 2` is index 3, which leaves only indexes 3 and 4.

Even simpler, `slice` accepts a negative start, which counts from the end:

```typescript
function lastThree(items: string[]): string[] {
  return items.slice(-3);
}

function lastN<T>(items: T[], n: number): T[] {
  return n > 0 ? items.slice(-n) : [];
}
```

`slice(-3)` also behaves sensibly for short arrays: with 2 items it returns both instead of failing. The check in `lastN` matters because `slice(-0)` is the same as `slice(0)`, which would return the whole array.
--- test
assert.deepEqual(lastThree(["a", "b", "c", "d", "e"]), ["c", "d", "e"]);
assert.deepEqual(lastThree(["a", "b"]), ["a", "b"]);
assert.deepEqual(lastN([1, 2, 3, 4], 2), [3, 4]);
assert.deepEqual(lastN([1, 2, 3], 0), []);
