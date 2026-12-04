=== merge-sort
ask: How do I implement merge sort in TypeScript?
ask: write merge sort typescript
--- answer
Merge sort splits the array in half, sorts each half recursively, then merges the two sorted halves:

```typescript
function mergeSort<T>(items: T[], compare: (a: T, b: T) => number): T[] {
  if (items.length <= 1) return items.slice();
  const middle = Math.floor(items.length / 2);
  const left = mergeSort(items.slice(0, middle), compare);
  const right = mergeSort(items.slice(middle), compare);
  const merged: T[] = [];
  let i = 0;
  let j = 0;
  while (i < left.length && j < right.length) {
    merged.push(compare(left[i], right[j]) <= 0 ? left[i++] : right[j++]);
  }
  return merged.concat(left.slice(i), right.slice(j));
}

const sorted = mergeSort([5, 2, 9, 1, 5, 6], (a, b) => a - b);
const byLength = mergeSort(["ccc", "a", "bb", "dd"], (a, b) => a.length - b.length);
```

It always takes O(n log n) time: the array is halved log₂(n) times, and each level of merging touches every element once. Taking from the left half on ties (`<= 0`) makes it **stable**: equal items keep their original order, which is why `"bb"` stays before `"dd"`. In real code, use the built-in `sort`, which is also stable and faster; merge sort is worth knowing for interviews and for merging data that's already split into sorted parts.
--- test
assert.deepEqual(sorted, [1, 2, 5, 5, 6, 9]);
assert.deepEqual(byLength, ["a", "bb", "dd", "ccc"]);
assert.deepEqual(mergeSort([], (a: number, b: number) => a - b), []);

=== quicksort
ask: How does quicksort work? Show me in TypeScript.
--- answer
Quicksort picks a **pivot**, puts smaller items before it and larger items after it, then sorts each side the same way. A clear (not in-place) version:

```typescript
function quickSort(numbers: number[]): number[] {
  if (numbers.length <= 1) return numbers.slice();
  const pivot = numbers[Math.floor(numbers.length / 2)];
  const less = numbers.filter((n) => n < pivot);
  const equal = numbers.filter((n) => n === pivot);
  const greater = numbers.filter((n) => n > pivot);
  return [...quickSort(less), ...equal, ...quickSort(greater)];
}

const result = quickSort([3, 6, 1, 8, 1, 9, 2]);
```

Keeping the items equal to the pivot in their own group means arrays with many duplicates don't cause extra work. On average it's O(n log n). The worst case is O(n²), when the pivot is always the smallest or largest item; picking the middle element (or a random one) makes that unlikely. Production versions sort in place, swapping elements inside the array instead of building new arrays, which saves memory.
--- test
assert.deepEqual(result, [1, 1, 2, 3, 6, 8, 9]);
assert.deepEqual(quickSort([]), []);
assert.deepEqual(quickSort([5, 5, 5]), [5, 5, 5]);

=== dijkstra
ask: How do I find the shortest path in a weighted graph in TypeScript?
ask: dijkstra algorithm typescript
--- answer
Use Dijkstra's algorithm: repeatedly take the unvisited node with the smallest known distance, and update its neighbors. It works when all edge weights are zero or positive.

```typescript
type Graph = Record<string, Record<string, number>>;

function shortestPaths(graph: Graph, start: string): { distance: Map<string, number>; previous: Map<string, string> } {
  const distance = new Map<string, number>([[start, 0]]);
  const previous = new Map<string, string>();
  const visited = new Set<string>();

  while (true) {
    let current: string | undefined;
    for (const [node, d] of distance) {
      if (!visited.has(node) && (current === undefined || d < distance.get(current)!)) current = node;
    }
    if (current === undefined) break;
    visited.add(current);
    for (const [neighbor, weight] of Object.entries(graph[current] ?? {})) {
      const candidate = distance.get(current)! + weight;
      if (candidate < (distance.get(neighbor) ?? Infinity)) {
        distance.set(neighbor, candidate);
        previous.set(neighbor, current);
      }
    }
  }
  return { distance, previous };
}

function pathTo(previous: Map<string, string>, start: string, end: string): string[] {
  const path = [end];
  while (path[0] !== start) {
    const step = previous.get(path[0]);
    if (step === undefined) return [];
    path.unshift(step);
  }
  return path;
}

const roads: Graph = {
  A: { B: 4, C: 1 },
  C: { B: 2, D: 7 },
  B: { D: 1 },
  D: {},
};
const { distance, previous } = shortestPaths(roads, "A");
```

`previous` remembers how each node was reached, so `pathTo` can walk back from the end to rebuild the route. Here the shortest route from A to D is A → C → B → D with length 4, beating the direct-looking A → B → D (5). Finding the closest node by scanning is O(n) per step, fine for small graphs; for large ones, use a priority queue (a binary heap) to make it O((V + E) log V).
--- test
assert.equal(distance.get("D"), 4);
assert.equal(distance.get("B"), 3);
assert.deepEqual(pathTo(previous, "A", "D"), ["A", "C", "B", "D"]);
assert.deepEqual(pathTo(previous, "A", "Z"), []);

=== topological-sort
ask: How do I order tasks so each one comes after its dependencies?
ask: topological sort typescript
--- answer
That's a topological sort. Kahn's algorithm repeatedly takes a task with no remaining dependencies, and detects cycles (tasks that depend on each other) along the way:

```typescript
function buildOrder(dependencies: Record<string, string[]>): string[] {
  const remaining = new Map<string, number>();
  const dependents = new Map<string, string[]>();
  for (const [task, needs] of Object.entries(dependencies)) {
    remaining.set(task, needs.length);
    for (const need of needs) {
      if (!remaining.has(need)) remaining.set(need, dependencies[need]?.length ?? 0);
      dependents.set(need, [...(dependents.get(need) ?? []), task]);
    }
  }
  const ready = [...remaining].filter(([, count]) => count === 0).map(([task]) => task);
  const order: string[] = [];
  while (ready.length > 0) {
    const task = ready.shift()!;
    order.push(task);
    for (const next of dependents.get(task) ?? []) {
      const left = remaining.get(next)! - 1;
      remaining.set(next, left);
      if (left === 0) ready.push(next);
    }
  }
  if (order.length !== remaining.size) throw new Error("Dependency cycle detected");
  return order;
}

const order = buildOrder({
  deploy: ["test", "build"],
  test: ["build"],
  build: ["install"],
  install: [],
});
```

`remaining` counts how many unfinished dependencies each task has; when it hits zero, the task is ready. If tasks are left over at the end, they're waiting on each other in a cycle, so it throws instead of returning a partial order. Here the order is `install`, `build`, `test`, `deploy`.
--- test
assert.deepEqual(order, ["install", "build", "test", "deploy"]);
assert.throws(() => buildOrder({ a: ["b"], b: ["a"] }), /cycle/);
assert.deepEqual(buildOrder({ app: ["lib"] }), ["lib", "app"]);

=== min-heap
ask: How do I implement a priority queue in TypeScript?
ask: min heap typescript
--- answer
A binary min-heap keeps the smallest item at the front, with O(log n) inserts and removals. It's stored in a plain array: the children of index `i` are at `2i + 1` and `2i + 2`.

```typescript
class MinHeap<T> {
  private items: T[] = [];

  constructor(private compare: (a: T, b: T) => number) {}

  get size(): number {
    return this.items.length;
  }

  peek(): T | undefined {
    return this.items[0];
  }

  push(item: T): void {
    this.items.push(item);
    let i = this.items.length - 1;
    while (i > 0) {
      const parent = Math.floor((i - 1) / 2);
      if (this.compare(this.items[i], this.items[parent]) >= 0) break;
      [this.items[i], this.items[parent]] = [this.items[parent], this.items[i]];
      i = parent;
    }
  }

  pop(): T | undefined {
    const top = this.items[0];
    const last = this.items.pop();
    if (this.items.length > 0 && last !== undefined) {
      this.items[0] = last;
      let i = 0;
      while (true) {
        const left = 2 * i + 1;
        const right = left + 1;
        let smallest = i;
        if (left < this.items.length && this.compare(this.items[left], this.items[smallest]) < 0) smallest = left;
        if (right < this.items.length && this.compare(this.items[right], this.items[smallest]) < 0) smallest = right;
        if (smallest === i) break;
        [this.items[i], this.items[smallest]] = [this.items[smallest], this.items[i]];
        i = smallest;
      }
    }
    return top;
  }
}

const jobs = new MinHeap<{ name: string; priority: number }>((a, b) => a.priority - b.priority);
jobs.push({ name: "email", priority: 3 });
jobs.push({ name: "backup", priority: 1 });
jobs.push({ name: "report", priority: 2 });
```

`push` adds the item at the end and swaps it up while it's smaller than its parent. `pop` takes the root, moves the last item into its place, and swaps it down past its smaller child. The compare function makes it work for any item type; flip it (`b.priority - a.priority`) for a max-heap.
--- test
assert.equal(jobs.peek()?.name, "backup");
assert.deepEqual([jobs.pop()?.name, jobs.pop()?.name, jobs.pop()?.name], ["backup", "report", "email"]);
assert.equal(jobs.pop(), undefined);
const heap = new MinHeap<number>((a, b) => a - b);
for (const n of [9, 4, 7, 1, 8, 2, 2, 6]) heap.push(n);
const drained: number[] = [];
while (heap.size > 0) drained.push(heap.pop()!);
assert.deepEqual(drained, [1, 2, 2, 4, 6, 7, 8, 9]);

=== sliding-window
ask: How do I find the longest substring without repeating characters in TypeScript?
ask: sliding window technique example
--- answer
Use a sliding window: grow the window to the right one character at a time, and when a character repeats, move the window's left edge just past the earlier copy.

```typescript
function longestUniqueRun(text: string): string {
  const lastSeen = new Map<string, number>();
  let start = 0;
  let bestStart = 0;
  let bestLength = 0;
  for (let end = 0; end < text.length; end++) {
    const ch = text[end];
    const seen = lastSeen.get(ch);
    if (seen !== undefined && seen >= start) start = seen + 1;
    lastSeen.set(ch, end);
    if (end - start + 1 > bestLength) {
      bestStart = start;
      bestLength = end - start + 1;
    }
  }
  return text.slice(bestStart, bestStart + bestLength);
}
```

`lastSeen` stores where each character last appeared. The check `seen >= start` matters: a repeat from before the current window doesn't count. Each character is visited once, so it's O(n), compared with O(n²) or worse for checking every substring. For `"abcabcbb"` the answer is `"abc"`, and for `"pwwkew"` it's `"wke"`.
--- test
assert.equal(longestUniqueRun("abcabcbb"), "abc");
assert.equal(longestUniqueRun("pwwkew"), "wke");
assert.equal(longestUniqueRun("bbbb"), "b");
assert.equal(longestUniqueRun(""), "");
assert.equal(longestUniqueRun("abba"), "ab");

=== permutations
ask: How do I generate all permutations of an array in TypeScript?
--- answer
Build them recursively: for each item, put it first and append every permutation of the remaining items.

```typescript
function permutations<T>(items: T[]): T[][] {
  if (items.length <= 1) return [items.slice()];
  const result: T[][] = [];
  items.forEach((item, i) => {
    const rest = [...items.slice(0, i), ...items.slice(i + 1)];
    for (const perm of permutations(rest)) {
      result.push([item, ...perm]);
    }
  });
  return result;
}

const orders = permutations(["a", "b", "c"]);
```

There are n! permutations (3 items give 6, but 10 items give over 3.6 million), so this is only practical for small arrays. If the array has duplicates, the result will too; remove them afterwards with a `Set` of joined strings, or skip repeated items at each level.
--- test
assert.deepEqual(orders, [["a", "b", "c"], ["a", "c", "b"], ["b", "a", "c"], ["b", "c", "a"], ["c", "a", "b"], ["c", "b", "a"]]);
assert.equal(permutations([1, 2, 3, 4]).length, 24);
assert.deepEqual(permutations([]), [[]]);
