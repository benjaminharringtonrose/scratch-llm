=== fn-count-uppercase
ask: |
  Write this TypeScript function:

  ```typescript
  // Return how many uppercase letters (A-Z) are in the string.
  // >>> count_uppercase("Hello World")
  // 2
  function count_uppercase(text: string): number {
  ```
--- answer
```typescript
function count_uppercase(text: string): number {
  let count = 0;
  for (const ch of text) {
    if (ch >= "A" && ch <= "Z") count++;
  }
  return count;
}
```

It checks each character against the range `"A"` to `"Z"`, so letters with accents and other characters are not counted.
--- test
assert.equal(count_uppercase("Hello World"), 2);
assert.equal(count_uppercase("abc"), 0);
assert.equal(count_uppercase("ABC def GHI"), 6);
assert.equal(count_uppercase(""), 0);

=== fn-digit-sum
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the sum of the digits of a non-negative integer.
  // >>> digit_sum(1234)
  // 10
  function digit_sum(n: number): number {
  ```
ask: Write a TypeScript function that adds up the digits of a number.
--- answer
```typescript
function digit_sum(n: number): number {
  let sum = 0;
  let rest = Math.abs(Math.trunc(n));
  while (rest > 0) {
    sum += rest % 10;
    rest = Math.floor(rest / 10);
  }
  return sum;
}
```

`rest % 10` is the last digit, and dividing by 10 and rounding down removes it. The loop repeats until no digits are left, so `digit_sum(0)` is `0`.
--- test
assert.equal(digit_sum(1234), 10);
assert.equal(digit_sum(0), 0);
assert.equal(digit_sum(9999), 36);
assert.equal(digit_sum(105), 6);

=== fn-run-length
ask: |
  Write this TypeScript function:

  ```typescript
  // Compress a string with run-length encoding: each run of the same
  // character becomes the character followed by the run's length.
  // >>> run_length("aaabcc")
  // "a3b1c2"
  function run_length(text: string): string {
  ```
ask: Write run-length encoding in TypeScript.
--- answer
```typescript
function run_length(text: string): string {
  let result = "";
  let i = 0;
  while (i < text.length) {
    let j = i;
    while (j < text.length && text[j] === text[i]) j++;
    result += text[i] + String(j - i);
    i = j;
  }
  return result;
}
```

The inner loop moves `j` to the end of the current run, so `j - i` is the run's length. Then `i` jumps to where the next run starts.
--- test
assert.equal(run_length("aaabcc"), "a3b1c2");
assert.equal(run_length(""), "");
assert.equal(run_length("z"), "z1");
assert.equal(run_length("aabbaa"), "a2b2a2");

=== fn-pairs-sum
ask: |
  Write this TypeScript function:

  ```typescript
  // Return true if any two different elements of the array add up to target.
  // >>> has_pair_with_sum([3, 8, 1, 5], 9)
  // true
  // >>> has_pair_with_sum([3, 8, 1, 5], 20)
  // false
  function has_pair_with_sum(numbers: number[], target: number): boolean {
  ```
ask: two sum in typescript, just true or false
--- answer
```typescript
function has_pair_with_sum(numbers: number[], target: number): boolean {
  const seen = new Set<number>();
  for (const n of numbers) {
    if (seen.has(target - n)) return true;
    seen.add(n);
  }
  return false;
}
```

For each number, it checks whether the number that would complete the pair has already been seen. That's one pass, O(n), instead of trying every pair. Adding `n` to `seen` after the check means a number can't pair with itself.
--- test
assert.equal(has_pair_with_sum([3, 8, 1, 5], 9), true);
assert.equal(has_pair_with_sum([3, 8, 1, 5], 20), false);
assert.equal(has_pair_with_sum([5], 10), false);
assert.equal(has_pair_with_sum([5, 5], 10), true);
assert.equal(has_pair_with_sum([], 0), false);

=== fn-matching-brackets
ask: |
  Write this TypeScript function:

  ```typescript
  // Return true if every bracket in the string is closed by the right kind
  // of bracket in the right order. Brackets are (), [] and {}. Other
  // characters are ignored.
  // >>> balanced("{[()]}")
  // true
  // >>> balanced("([)]")
  // false
  function balanced(text: string): boolean {
  ```
ask: How do I check if brackets are balanced in TypeScript?
--- answer
```typescript
function balanced(text: string): boolean {
  const closers: Record<string, string> = { ")": "(", "]": "[", "}": "{" };
  const stack: string[] = [];
  for (const ch of text) {
    if (ch === "(" || ch === "[" || ch === "{") {
      stack.push(ch);
    } else if (ch in closers) {
      if (stack.pop() !== closers[ch]) return false;
    }
  }
  return stack.length === 0;
}
```

Opening brackets go on a stack. A closing bracket must match the most recent opener, which is on top of the stack. At the end, the stack must be empty, or some bracket was never closed.
--- test
assert.equal(balanced("{[()]}"), true);
assert.equal(balanced("([)]"), false);
assert.equal(balanced("((("), false);
assert.equal(balanced("a(b)c[d]"), true);
assert.equal(balanced(""), true);
assert.equal(balanced(")("), false);

=== fn-max-subarray
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the largest sum of any non-empty run of consecutive elements.
  // >>> max_run_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4])
  // 6
  function max_run_sum(numbers: number[]): number {
  ```
ask: maximum subarray sum typescript
--- answer
```typescript
function max_run_sum(numbers: number[]): number {
  let best = numbers[0];
  let current = numbers[0];
  for (let i = 1; i < numbers.length; i++) {
    current = Math.max(numbers[i], current + numbers[i]);
    best = Math.max(best, current);
  }
  return best;
}
```

This is Kadane's algorithm. `current` is the best sum of a run that ends at the current element: either the element alone, or the element added to the best run ending just before it. `best` keeps the largest `current` seen. In the example, the best run is `[4, -1, 2, 1]`, which sums to 6. When every number is negative, the answer is the largest single number.
--- test
assert.equal(max_run_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]), 6);
assert.equal(max_run_sum([-3, -1, -2]), -1);
assert.equal(max_run_sum([5]), 5);
assert.equal(max_run_sum([1, 2, 3]), 6);

=== fn-caesar
ask: |
  Write this TypeScript function:

  ```typescript
  // Shift every letter forward in the alphabet by `shift` places, wrapping
  // from z to a. Keep the letter's case. Leave other characters unchanged.
  // >>> caesar("Hello, World!", 3)
  // "Khoor, Zruog!"
  function caesar(text: string, shift: number): string {
  ```
ask: Caesar cipher in TypeScript
--- answer
```typescript
function caesar(text: string, shift: number): string {
  const offset = ((shift % 26) + 26) % 26;
  return text.replace(/[a-z]/gi, (letter) => {
    const base = letter <= "Z" ? 65 : 97;
    return String.fromCharCode(((letter.charCodeAt(0) - base + offset) % 26) + base);
  });
}
```

The regular expression matches each letter. For each one, `base` is the character code of `"A"` (65) or `"a"` (97), so the letter becomes a number from 0 to 25, gets shifted, wraps with `% 26`, and turns back into a letter. Normalizing `shift` first makes negative shifts work, which is how you decode: `caesar(secret, -3)`.
--- test
assert.equal(caesar("Hello, World!", 3), "Khoor, Zruog!");
assert.equal(caesar("xyz", 3), "abc");
assert.equal(caesar(caesar("Round trip", 11), -11), "Round trip");
assert.equal(caesar("ABC", 26), "ABC");

=== fn-merge-sorted
ask: |
  Write this TypeScript function:

  ```typescript
  // Merge two arrays that are each sorted in ascending order into one
  // sorted array.
  // >>> merge_sorted([1, 4, 9], [2, 3, 10])
  // [1, 2, 3, 4, 9, 10]
  function merge_sorted(a: number[], b: number[]): number[] {
  ```
--- answer
```typescript
function merge_sorted(a: number[], b: number[]): number[] {
  const result: number[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] <= b[j]) result.push(a[i++]);
    else result.push(b[j++]);
  }
  while (i < a.length) result.push(a[i++]);
  while (j < b.length) result.push(b[j++]);
  return result;
}
```

Two indexes walk the arrays, and each step takes the smaller front element. When one array runs out, the rest of the other is already in order and is added as is. This is O(n + m), the merge step of merge sort.
--- test
assert.deepEqual(merge_sorted([1, 4, 9], [2, 3, 10]), [1, 2, 3, 4, 9, 10]);
assert.deepEqual(merge_sorted([], [1, 2]), [1, 2]);
assert.deepEqual(merge_sorted([5], []), [5]);
assert.deepEqual(merge_sorted([1, 1], [1]), [1, 1, 1]);

=== fn-word-lengths
ask: |
  Write this TypeScript function:

  ```typescript
  // Return an array with the length of each word in the sentence.
  // Words are separated by one or more spaces.
  // >>> word_lengths("the quick  brown fox")
  // [3, 5, 5, 3]
  function word_lengths(sentence: string): number[] {
  ```
--- answer
```typescript
function word_lengths(sentence: string): number[] {
  return sentence
    .split(" ")
    .filter((word) => word.length > 0)
    .map((word) => word.length);
}
```

Splitting on a single space leaves empty strings where there are several spaces in a row, so `filter` drops those before `map` measures each word.
--- test
assert.deepEqual(word_lengths("the quick  brown fox"), [3, 5, 5, 3]);
assert.deepEqual(word_lengths(""), []);
assert.deepEqual(word_lengths("  hi  "), [2]);

=== fn-transpose
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the transpose of a matrix: rows become columns.
  // >>> transpose([[1, 2, 3], [4, 5, 6]])
  // [[1, 4], [2, 5], [3, 6]]
  function transpose(matrix: number[][]): number[][] {
  ```
ask: How do I transpose a 2D array in TypeScript?
--- answer
```typescript
function transpose(matrix: number[][]): number[][] {
  if (matrix.length === 0) return [];
  return matrix[0].map((_, column) => matrix.map((row) => row[column]));
}
```

For each column index of the first row, it collects that column from every row, which becomes one row of the result. A 2 × 3 matrix becomes 3 × 2.
--- test
assert.deepEqual(transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]]);
assert.deepEqual(transpose([]), []);
assert.deepEqual(transpose([[7]]), [[7]]);

=== fn-roman
ask: |
  Write this TypeScript function:

  ```typescript
  // Convert a positive integer below 4000 to a Roman numeral.
  // >>> to_roman(1994)
  // "MCMXCIV"
  function to_roman(n: number): string {
  ```
ask: Convert a number to Roman numerals in TypeScript.
--- answer
```typescript
function to_roman(n: number): string {
  const numerals: [number, string][] = [
    [1000, "M"], [900, "CM"], [500, "D"], [400, "CD"],
    [100, "C"], [90, "XC"], [50, "L"], [40, "XL"],
    [10, "X"], [9, "IX"], [5, "V"], [4, "IV"], [1, "I"],
  ];
  let result = "";
  let rest = n;
  for (const [value, symbol] of numerals) {
    while (rest >= value) {
      result += symbol;
      rest -= value;
    }
  }
  return result;
}
```

The table lists values from largest to smallest, including the subtractive pairs like 900 (`CM`) and 4 (`IV`). At each value, it adds the symbol as many times as it fits. 1994 is 1000 + 900 + 90 + 4, which gives `M` + `CM` + `XC` + `IV`.
--- test
assert.equal(to_roman(1994), "MCMXCIV");
assert.equal(to_roman(4), "IV");
assert.equal(to_roman(3999), "MMMCMXCIX");
assert.equal(to_roman(58), "LVIII");

=== fn-count-in-range
ask: |
  Write this TypeScript function:

  ```typescript
  // Return how many numbers in the array are between low and high,
  // including low and high themselves.
  // >>> count_between([1, 5, 8, 10, 12], 5, 10)
  // 3
  function count_between(numbers: number[], low: number, high: number): number {
  ```
--- answer
```typescript
function count_between(numbers: number[], low: number, high: number): number {
  return numbers.filter((n) => n >= low && n <= high).length;
}
```

`filter` keeps the numbers inside the range, and `length` counts them. Using `>=` and `<=` includes the ends, as the comment asks.
--- test
assert.equal(count_between([1, 5, 8, 10, 12], 5, 10), 3);
assert.equal(count_between([], 0, 1), 0);
assert.equal(count_between([3, 3, 3], 3, 3), 3);

=== fn-first-repeated
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the first character that appears more than once in the string,
  // or undefined if every character is unique.
  // >>> first_repeated("swiss")
  // "s"
  function first_repeated(text: string): string | undefined {
  ```
--- answer
```typescript
function first_repeated(text: string): string | undefined {
  const seen = new Set<string>();
  for (const ch of text) {
    if (seen.has(ch)) return ch;
    seen.add(ch);
  }
  return undefined;
}
```

It returns the first character whose second appearance comes earliest. In `"swiss"`, the second `s` (position 3) comes before any other repeat. A `Set` makes each check constant time.
--- test
assert.equal(first_repeated("swiss"), "s");
assert.equal(first_repeated("abcdef"), undefined);
assert.equal(first_repeated("abba"), "b");
assert.equal(first_repeated(""), undefined);

=== fn-flatten-object
ask: |
  Write this TypeScript function:

  ```typescript
  // Flatten a nested object into one level, joining keys with dots.
  // Arrays are kept as values.
  // >>> flatten_keys({ a: 1, b: { c: 2, d: { e: 3 } } })
  // { a: 1, "b.c": 2, "b.d.e": 3 }
  function flatten_keys(obj: Record<string, unknown>): Record<string, unknown> {
  ```
--- answer
```typescript
function flatten_keys(obj: Record<string, unknown>, prefix = ""): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(obj)) {
    const path = prefix ? `${prefix}.${key}` : key;
    if (typeof value === "object" && value !== null && !Array.isArray(value)) {
      Object.assign(result, flatten_keys(value as Record<string, unknown>, path));
    } else {
      result[path] = value;
    }
  }
  return result;
}
```

It recurses into plain objects, passing down the path so far, and stores everything else (numbers, strings, arrays, `null`) under the full dotted key. The extra `prefix` parameter has a default, so callers still use it with one argument.
--- test
assert.deepEqual(flatten_keys({ a: 1, b: { c: 2, d: { e: 3 } } }), { a: 1, "b.c": 2, "b.d.e": 3 });
assert.deepEqual(flatten_keys({ list: [1, 2], none: null }), { list: [1, 2], none: null });
assert.deepEqual(flatten_keys({}), {});

=== fn-pascal-row
ask: |
  Write this TypeScript function:

  ```typescript
  // Return row n of Pascal's triangle, where row 0 is [1].
  // >>> pascal_row(4)
  // [1, 4, 6, 4, 1]
  function pascal_row(n: number): number[] {
  ```
--- answer
```typescript
function pascal_row(n: number): number[] {
  let row = [1];
  for (let i = 0; i < n; i++) {
    const next = [1];
    for (let j = 1; j < row.length; j++) {
      next.push(row[j - 1] + row[j]);
    }
    next.push(1);
    row = next;
  }
  return row;
}
```

Each row starts and ends with 1, and every number in between is the sum of the two numbers above it. Building `n` rows from `[1]` gives row `n`.
--- test
assert.deepEqual(pascal_row(4), [1, 4, 6, 4, 1]);
assert.deepEqual(pascal_row(0), [1]);
assert.deepEqual(pascal_row(1), [1, 1]);
assert.deepEqual(pascal_row(6), [1, 6, 15, 20, 15, 6, 1]);

=== fn-binary-string
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the binary representation of a non-negative integer as a string.
  // >>> to_binary(10)
  // "1010"
  function to_binary(n: number): string {
  ```
ask: Convert a number to binary in TypeScript.
--- answer
```typescript
function to_binary(n: number): string {
  return n.toString(2);
}
```

`toString` takes a base, so `toString(2)` gives binary, `toString(16)` hexadecimal, and so on. Going back the other way, `parseInt("1010", 2)` is `10`. To build it by hand: repeatedly take `n % 2` as the next digit (from the right) and divide `n` by 2, rounding down, until it reaches 0.
--- test
assert.equal(to_binary(10), "1010");
assert.equal(to_binary(0), "0");
assert.equal(to_binary(255), "11111111");
assert.equal(parseInt(to_binary(37), 2), 37);
