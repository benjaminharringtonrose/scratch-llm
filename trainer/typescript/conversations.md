=== todo-list-evolve
ask: Write a TypeScript class for a simple todo list.
ask: Can you make a todo list in TypeScript with add and complete?
check: no
--- answer
Here's a small todo list that can add items, mark them done, and list what's left:

```typescript
interface Todo {
  id: number;
  title: string;
  done: boolean;
}

class TodoList {
  private todos: Todo[] = [];
  private nextId = 1;

  add(title: string): Todo {
    const todo: Todo = { id: this.nextId++, title, done: false };
    this.todos.push(todo);
    return todo;
  }

  complete(id: number): boolean {
    const todo = this.todos.find((t) => t.id === id);
    if (!todo) return false;
    todo.done = true;
    return true;
  }

  remaining(): Todo[] {
    return this.todos.filter((t) => !t.done);
  }
}
```

Each todo gets an increasing `id`, so two todos with the same title can still be told apart. `complete` returns `false` when the id doesn't exist, rather than throwing.
--- follow-up
Can you add a way to remove a todo and to clear all completed ones?
--- answer
Sure. Here's the class with `remove` and `clearCompleted` added; both build a new array with `filter`:

```typescript
class TodoList {
  private todos: Todo[] = [];
  private nextId = 1;

  add(title: string): Todo {
    const todo: Todo = { id: this.nextId++, title, done: false };
    this.todos.push(todo);
    return todo;
  }

  complete(id: number): boolean {
    const todo = this.todos.find((t) => t.id === id);
    if (!todo) return false;
    todo.done = true;
    return true;
  }

  remove(id: number): boolean {
    const before = this.todos.length;
    this.todos = this.todos.filter((t) => t.id !== id);
    return this.todos.length < before;
  }

  clearCompleted(): number {
    const before = this.todos.length;
    this.todos = this.todos.filter((t) => !t.done);
    return before - this.todos.length;
  }

  remaining(): Todo[] {
    return this.todos.filter((t) => !t.done);
  }
}
```

`remove` returns whether anything was removed, and `clearCompleted` returns how many todos it cleared, which is handy for showing a message like "Cleared 3 items".
--- test
const list = new TodoList();
const milk = list.add("Buy milk");
list.add("Walk dog");
const mail = list.add("Send mail");
list.complete(milk.id);
list.complete(mail.id);
assert.equal(list.clearCompleted(), 2);
assert.deepEqual(list.remaining().map((t) => t.title), ["Walk dog"]);
assert.equal(list.remove(99), false);

=== fetch-to-retry-convo
ask: Write a TypeScript function that loads a list of products from an API.
--- answer
Here's a function that fetches products and checks the response:

```typescript
interface Product {
  id: number;
  name: string;
  price: number;
}

async function loadProducts(baseUrl: string): Promise<Product[]> {
  const response = await fetch(`${baseUrl}/products`);
  if (!response.ok) {
    throw new Error(`Failed to load products: HTTP ${response.status}`);
  }
  return (await response.json()) as Product[];
}
```

`fetch` only rejects on network failures, not on HTTP errors like 404 or 500, so the `response.ok` check turns those into an error too.
--- follow-up
Sometimes the server returns 503. Can it retry a couple of times before giving up?
--- answer
Yes. Wrap the request in a loop that retries only on 503 (and on network errors), waiting a bit longer each time:

```typescript
async function loadProductsWithRetry(baseUrl: string, attempts = 3): Promise<Product[]> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= attempts; attempt++) {
    try {
      const response = await fetch(`${baseUrl}/products`);
      if (response.status === 503) {
        throw new Error("Service unavailable");
      }
      if (!response.ok) {
        throw Object.assign(new Error(`HTTP ${response.status}`), { permanent: true });
      }
      return (await response.json()) as Product[];
    } catch (error) {
      if ((error as { permanent?: boolean }).permanent) throw error;
      lastError = error;
      if (attempt < attempts) {
        await new Promise((resolve) => setTimeout(resolve, 100 * 2 ** (attempt - 1)));
      }
    }
  }
  throw lastError;
}
```

A 404 or 400 won't get better by retrying, so those are marked `permanent` and thrown right away. A 503 or a network failure waits 100 ms, then 200 ms, before the next try. After the last attempt, the most recent error is thrown so the caller can show it.
--- test
let calls = 0;
const realFetch = globalThis.fetch;
globalThis.fetch = (async () => {
  calls++;
  if (calls < 3) return new Response("busy", { status: 503 });
  return new Response(JSON.stringify([{ id: 1, name: "Lamp", price: 30 }]));
}) as typeof fetch;
(async () => {
  const products = await loadProductsWithRetry("https://shop.example.com");
  assert.equal(products[0].name, "Lamp");
  assert.equal(calls, 3);
  calls = 0;
  globalThis.fetch = (async () => { calls++; return new Response("no", { status: 404 }); }) as typeof fetch;
  await assert.rejects(loadProductsWithRetry("https://shop.example.com"), /HTTP 404/);
  assert.equal(calls, 1);
  globalThis.fetch = realFetch;
})();

=== debug-sum-strings
ask: |
  Why does this return "0123" instead of 6?

  ```typescript
  const values = ["1", "2", "3"];
  const total = values.reduce((sum, v) => sum + v, 0);
  ```
--- answer
The values are strings, and `+` with a string joins text instead of adding. The first step computes `0 + "1"`, which is the string `"01"`, and every step after that keeps appending.

Convert each value to a number before adding:

```typescript
const values = ["1", "2", "3"];
const total = values.reduce((sum, v) => sum + Number(v), 0);
```

Now `total` is `6`. TypeScript can catch this: if you annotate the accumulator, `values.reduce((sum: number, v) => sum + v, 0)` is a compile error, because `sum + v` produces a string, not a number.
--- test
assert.equal(total, 6);
--- follow-up
What if some of the strings aren't numbers, like "abc"?
--- answer
`Number("abc")` is `NaN`, and anything plus `NaN` is `NaN`, so one bad value spoils the whole total. Decide whether to skip bad values or to fail:

```typescript
function sumNumbers(values: string[]): number {
  return values.reduce((sum, v) => {
    const n = Number(v);
    return Number.isFinite(n) && v.trim() !== "" ? sum + n : sum;
  }, 0);
}

function sumStrict(values: string[]): number {
  return values.reduce((sum, v) => {
    const n = Number(v);
    if (!Number.isFinite(n) || v.trim() === "") throw new Error(`Not a number: "${v}"`);
    return sum + n;
  }, 0);
}
```

`sumNumbers` skips anything that isn't a number (including empty strings, which `Number` would turn into `0`). `sumStrict` throws, naming the bad value, which is better when bad input means a bug somewhere upstream.
--- test
assert.equal(sumNumbers(["1", "abc", "2", ""]), 3);
assert.throws(() => sumStrict(["1", "abc"]), /Not a number: "abc"/);
assert.equal(sumStrict(["4", "5"]), 9);

=== debug-state-mutation
ask: |
  My React list doesn't update when I add an item. What's wrong?

  ```typescript
  const [items, setItems] = useState<string[]>([]);
  function addItem(item: string) {
    items.push(item);
    setItems(items);
  }
  ```
check: no
--- answer
`items.push(item)` changes the existing array, and then `setItems(items)` passes the **same** array back. React compares the old and new state with `Object.is`; since it's the same array object, React decides nothing changed and skips the re-render.

Create a new array instead:

```tsx
function addItem(item: string) {
  setItems((current) => [...current, item]);
}
```

`[...current, item]` is a new array containing the old items plus the new one, so React sees a change. Using the callback form (`current => ...`) also makes it safe to call `addItem` several times in a row, since each call builds on the latest state.

The same rule applies to objects: instead of `user.name = "Ana"; setUser(user)`, write `setUser({ ...user, name: "Ana" })`.
--- follow-up
How do I remove an item then?
--- answer
Use `filter`, which also returns a new array:

```tsx
function removeItem(index: number) {
  setItems((current) => current.filter((_, i) => i !== index));
}

function removeValue(value: string) {
  setItems((current) => current.filter((item) => item !== value));
}
```

Removing by index works for a simple list. If items can repeat or get reordered, give each item an id and remove by id instead; the id is also what you should use as the `key` when rendering the list.

=== explain-then-optimize
ask: |
  Is there a faster way to write this?

  ```typescript
  function hasDuplicate(items: number[]): boolean {
    for (let i = 0; i < items.length; i++) {
      for (let j = i + 1; j < items.length; j++) {
        if (items[i] === items[j]) return true;
      }
    }
    return false;
  }
  ```
--- answer
Yes. The nested loops compare every pair, which is O(n²): 10,000 items means about 50 million comparisons. A `Set` remembers what you've seen, so one pass is enough:

```typescript
function hasDuplicate(items: number[]): boolean {
  const seen = new Set<number>();
  for (const item of items) {
    if (seen.has(item)) return true;
    seen.add(item);
  }
  return false;
}
```

This is O(n), and it still stops at the first duplicate. An even shorter version is `new Set(items).size !== items.length`, which reads nicely but always builds the whole set, even when the duplicate is at the start.
--- test
assert.equal(hasDuplicate([1, 2, 3, 2]), true);
assert.equal(hasDuplicate([1, 2, 3]), false);
assert.equal(hasDuplicate([]), false);
const big = Array.from({ length: 200000 }, (_, i) => i);
assert.equal(hasDuplicate(big), false);
--- follow-up
What if I want to know which values are duplicated?
--- answer
Track what you've seen, and collect values the second time they appear:

```typescript
function duplicates<T>(items: T[]): T[] {
  const seen = new Set<T>();
  const repeated = new Set<T>();
  for (const item of items) {
    if (seen.has(item)) repeated.add(item);
    else seen.add(item);
  }
  return [...repeated];
}
```

Using a second `Set` for the results means a value that appears three times is still listed once. The generic `<T>` makes it work for strings and other values too, not just numbers.
--- test
assert.deepEqual(duplicates([1, 2, 3, 2, 1, 1]), [2, 1]);
assert.deepEqual(duplicates(["a", "b"]), []);

=== type-the-api-convo
ask: |
  How should I type this API response in TypeScript?

  {"id": 7, "title": "Hello", "author": {"id": 2, "name": "Ana"}, "tags": ["intro"], "publishedAt": null}
--- answer
Describe each object as an interface, with a nested one for the author:

```typescript
interface Author {
  id: number;
  name: string;
}

interface Post {
  id: number;
  title: string;
  author: Author;
  tags: string[];
  publishedAt: string | null;
}

const post: Post = JSON.parse(
  '{"id": 7, "title": "Hello", "author": {"id": 2, "name": "Ana"}, "tags": ["intro"], "publishedAt": null}',
);
```

`publishedAt` is `null` in this example, but it's presumably a date string once the post is published, so it's typed `string | null`. JSON has no date type, so dates arrive as strings; convert with `new Date(post.publishedAt)` when you need one.
--- test
assert.equal(post.author.name, "Ana");
assert.equal(post.publishedAt, null);
--- follow-up
The API sometimes leaves out tags entirely. How do I handle that?
--- answer
Make the field optional with `?`, then supply a default where you read it:

```typescript
interface PostWithOptionalTags {
  id: number;
  title: string;
  tags?: string[];
}

function tagLine(post: PostWithOptionalTags): string {
  const tags = post.tags ?? [];
  return tags.length > 0 ? tags.map((t) => `#${t}`).join(" ") : "No tags";
}
```

`tags?: string[]` means the property may be missing, so its type is `string[] | undefined`, and TypeScript makes you handle the missing case before calling array methods on it. `?? []` does that in one place. Optional (`?`) means "may be absent"; `| null` means "present but empty". If the API can do both, type it as `tags?: string[] | null`; `??` covers both.
--- test
assert.equal(tagLine({ id: 1, title: "a", tags: ["ts", "web"] }), "#ts #web");
assert.equal(tagLine({ id: 2, title: "b" }), "No tags");
