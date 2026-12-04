=== fn-initials
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the uppercase initials of a full name.
  // >>> initials("ada king lovelace")
  // "AKL"
  function initials(name: string): string {
  ```
--- answer
```typescript
function initials(name: string): string {
  return name
    .split(/\s+/)
    .filter((part) => part.length > 0)
    .map((part) => part[0].toUpperCase())
    .join("");
}
```

It splits the name on whitespace, drops empty pieces from extra spaces, takes the first letter of each part, and uppercases it.
--- test
assert.equal(initials("ada king lovelace"), "AKL");
assert.equal(initials("  grace   hopper "), "GH");
assert.equal(initials(""), "");

=== fn-celsius-table
ask: |
  Write this TypeScript function:

  ```typescript
  // Convert each Celsius temperature to Fahrenheit, rounded to one decimal place.
  // >>> to_fahrenheit([0, 100, 36.6])
  // [32, 212, 97.9]
  function to_fahrenheit(celsius: number[]): number[] {
  ```
--- answer
```typescript
function to_fahrenheit(celsius: number[]): number[] {
  return celsius.map((c) => Math.round((c * 9 / 5 + 32) * 10) / 10);
}
```

The formula is F = C × 9/5 + 32. Multiplying by 10, rounding, and dividing by 10 rounds to one decimal place while keeping the result a number (unlike `toFixed`, which returns a string). 36.6 °C is 97.88 °F, which rounds to 97.9.
--- test
assert.deepEqual(to_fahrenheit([0, 100, 36.6]), [32, 212, 97.9]);
assert.deepEqual(to_fahrenheit([-40]), [-40]);
assert.deepEqual(to_fahrenheit([]), []);

=== fn-every-nth
ask: |
  Write this TypeScript function:

  ```typescript
  // Return every nth element of the array, starting with the first.
  // >>> every_nth(["a", "b", "c", "d", "e"], 2)
  // ["a", "c", "e"]
  function every_nth<T>(items: T[], n: number): T[] {
  ```
--- answer
```typescript
function every_nth<T>(items: T[], n: number): T[] {
  return items.filter((_, index) => index % n === 0);
}
```

Indexes 0, n, 2n and so on are the ones where `index % n` is 0. The generic `T` keeps the element type, so strings in means strings out.
--- test
assert.deepEqual(every_nth(["a", "b", "c", "d", "e"], 2), ["a", "c", "e"]);
assert.deepEqual(every_nth([1, 2, 3, 4, 5, 6, 7], 3), [1, 4, 7]);
assert.deepEqual(every_nth([], 4), []);

=== fn-count-words-starting
ask: |
  Write this TypeScript function:

  ```typescript
  // Count the words in the sentence that start with the given letter,
  // ignoring case.
  // >>> count_starting_with("Sam saw seven Snakes sleeping", "s")
  // 5
  function count_starting_with(sentence: string, letter: string): number {
  ```
--- answer
```typescript
function count_starting_with(sentence: string, letter: string): number {
  const target = letter.toLowerCase();
  return sentence
    .split(/\s+/)
    .filter((word) => word.length > 0 && word[0].toLowerCase() === target).length;
}
```

Lowercasing both the letter and each word's first character makes the comparison ignore case.
--- test
assert.equal(count_starting_with("Sam saw seven Snakes sleeping", "s"), 5);
assert.equal(count_starting_with("apple Banana avocado", "A"), 2);
assert.equal(count_starting_with("", "x"), 0);

=== fn-cumulative
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the running totals of the array.
  // >>> running_totals([3, 1, 4, 1])
  // [3, 4, 8, 9]
  function running_totals(numbers: number[]): number[] {
  ```
ask: cumulative sum of an array in typescript
--- answer
```typescript
function running_totals(numbers: number[]): number[] {
  const totals: number[] = [];
  let sum = 0;
  for (const n of numbers) {
    sum += n;
    totals.push(sum);
  }
  return totals;
}
```

Each position holds the sum of everything up to and including it. Keeping a running `sum` makes it a single pass, instead of re-adding from the start for every position.
--- test
assert.deepEqual(running_totals([3, 1, 4, 1]), [3, 4, 8, 9]);
assert.deepEqual(running_totals([]), []);
assert.deepEqual(running_totals([-1, 1]), [-1, 0]);

=== fn-nearest
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the number in the array closest to target. If two are equally
  // close, return the smaller one. The array is not empty.
  // >>> closest_to([4, 9, 15], 11)
  // 9
  function closest_to(numbers: number[], target: number): number {
  ```
--- answer
```typescript
function closest_to(numbers: number[], target: number): number {
  let best = numbers[0];
  for (const n of numbers) {
    const distance = Math.abs(n - target);
    const bestDistance = Math.abs(best - target);
    if (distance < bestDistance || (distance === bestDistance && n < best)) {
      best = n;
    }
  }
  return best;
}
```

It keeps the closest number seen so far. A tie only replaces it when the new number is smaller, as the comment asks: for a target of 10 with 8 and 12 in the array, the answer is 8.
--- test
assert.equal(closest_to([4, 9, 15], 11), 9);
assert.equal(closest_to([8, 12], 10), 8);
assert.equal(closest_to([12, 8], 10), 8);
assert.equal(closest_to([5], 100), 5);

=== fn-group-anagrams
ask: |
  Write this TypeScript function:

  ```typescript
  // Group words that are anagrams of each other. Groups keep the order in
  // which their first word appears.
  // >>> group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"])
  // [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]
  function group_anagrams(words: string[]): string[][] {
  ```
--- answer
```typescript
function group_anagrams(words: string[]): string[][] {
  const groups = new Map<string, string[]>();
  for (const word of words) {
    const key = [...word].sort().join("");
    const group = groups.get(key);
    if (group) group.push(word);
    else groups.set(key, [word]);
  }
  return [...groups.values()];
}
```

Anagrams have the same letters, so sorting each word's letters gives them the same key: "eat", "tea" and "ate" all become "aet". A `Map` keeps keys in insertion order, which gives the groups in the order their first word appeared.
--- test
assert.deepEqual(group_anagrams(["eat", "tea", "tan", "ate", "nat", "bat"]), [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]]);
assert.deepEqual(group_anagrams([]), []);

=== fn-valid-time
ask: |
  Write this TypeScript function:

  ```typescript
  // Return true if the string is a valid 24-hour time "HH:MM".
  // >>> is_valid_time("23:59")
  // true
  // >>> is_valid_time("24:00")
  // false
  function is_valid_time(text: string): boolean {
  ```
--- answer
```typescript
function is_valid_time(text: string): boolean {
  const match = /^(\d{2}):(\d{2})$/.exec(text);
  if (!match) return false;
  const hours = Number(match[1]);
  const minutes = Number(match[2]);
  return hours <= 23 && minutes <= 59;
}
```

The regular expression checks the shape: exactly two digits, a colon, two digits, nothing else. Then the numbers are checked against their ranges, which the pattern alone can't do neatly.
--- test
assert.equal(is_valid_time("23:59"), true);
assert.equal(is_valid_time("00:00"), true);
assert.equal(is_valid_time("24:00"), false);
assert.equal(is_valid_time("12:60"), false);
assert.equal(is_valid_time("7:30"), false);
assert.equal(is_valid_time("12:30pm"), false);

=== fn-minutes-between
ask: |
  Write this TypeScript function:

  ```typescript
  // Given two times "HH:MM" on the same day, return how many minutes
  // the second is after the first.
  // >>> minutes_between("09:15", "11:00")
  // 105
  function minutes_between(start: string, end: string): number {
  ```
--- answer
```typescript
function minutes_between(start: string, end: string): number {
  const toMinutes = (time: string) => {
    const [hours, minutes] = time.split(":").map(Number);
    return hours * 60 + minutes;
  };
  return toMinutes(end) - toMinutes(start);
}
```

Turning each time into minutes since midnight makes the difference a simple subtraction. `split(":").map(Number)` turns `"09:15"` into `[9, 15]`. If `end` is earlier than `start`, the result is negative.
--- test
assert.equal(minutes_between("09:15", "11:00"), 105);
assert.equal(minutes_between("00:00", "23:59"), 1439);
assert.equal(minutes_between("10:30", "10:30"), 0);

=== fn-unique-sorted-words
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the distinct words of the text, lowercased, in alphabetical order.
  // Punctuation is not part of a word.
  // >>> vocabulary("The cat saw the dog. The dog ran!")
  // ["cat", "dog", "ran", "saw", "the"]
  function vocabulary(text: string): string[] {
  ```
--- answer
```typescript
function vocabulary(text: string): string[] {
  const words = text.toLowerCase().match(/[a-z']+/g) ?? [];
  return [...new Set(words)].sort();
}
```

`match` with the `g` flag pulls out every run of letters (apostrophes included, so "don't" stays one word), which leaves punctuation behind. A `Set` removes repeats, and `sort()` puts strings in alphabetical order.
--- test
assert.deepEqual(vocabulary("The cat saw the dog. The dog ran!"), ["cat", "dog", "ran", "saw", "the"]);
assert.deepEqual(vocabulary("..."), []);
assert.deepEqual(vocabulary("Don't stop"), ["don't", "stop"]);

=== fn-matrix-diagonal
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the sum of both diagonals of a square matrix. When the size is
  // odd, count the center element once.
  // >>> diagonal_sum([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
  // 25
  function diagonal_sum(matrix: number[][]): number {
  ```
--- answer
```typescript
function diagonal_sum(matrix: number[][]): number {
  const n = matrix.length;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += matrix[i][i];
    if (i !== n - 1 - i) sum += matrix[i][n - 1 - i];
  }
  return sum;
}
```

Row `i` contributes `matrix[i][i]` from the main diagonal and `matrix[i][n - 1 - i]` from the other one. They're the same cell only in the middle row of an odd-sized matrix, which the `if` skips. For the example: 1 + 5 + 9 + 3 + 7 = 25.
--- test
assert.equal(diagonal_sum([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 25);
assert.equal(diagonal_sum([[1, 2], [3, 4]]), 10);
assert.equal(diagonal_sum([[5]]), 5);
assert.equal(diagonal_sum([]), 0);

=== fn-compress-ranges
ask: |
  Write this TypeScript function:

  ```typescript
  // Summarize a sorted array of distinct integers as ranges.
  // >>> summarize_ranges([0, 1, 2, 4, 5, 7])
  // ["0-2", "4-5", "7"]
  function summarize_ranges(numbers: number[]): string[] {
  ```
--- answer
```typescript
function summarize_ranges(numbers: number[]): string[] {
  const ranges: string[] = [];
  let i = 0;
  while (i < numbers.length) {
    let j = i;
    while (j + 1 < numbers.length && numbers[j + 1] === numbers[j] + 1) j++;
    ranges.push(i === j ? String(numbers[i]) : `${numbers[i]}-${numbers[j]}`);
    i = j + 1;
  }
  return ranges;
}
```

From each starting point, `j` moves forward while the next number is exactly one more. A run of one number is written alone; a longer run becomes `start-end`.
--- test
assert.deepEqual(summarize_ranges([0, 1, 2, 4, 5, 7]), ["0-2", "4-5", "7"]);
assert.deepEqual(summarize_ranges([]), []);
assert.deepEqual(summarize_ranges([3]), ["3"]);
assert.deepEqual(summarize_ranges([1, 3, 5]), ["1", "3", "5"]);

=== fn-title-score
ask: |
  Write this TypeScript function:

  ```typescript
  // Each letter scores its position in the alphabet (a = 1, z = 26), ignoring
  // case. Return the total score of the word. Non-letters score 0.
  // >>> word_score("Abc")
  // 6
  function word_score(word: string): number {
  ```
--- answer
```typescript
function word_score(word: string): number {
  let score = 0;
  for (const ch of word.toLowerCase()) {
    if (ch >= "a" && ch <= "z") {
      score += ch.charCodeAt(0) - 96;
    }
  }
  return score;
}
```

The character code of `"a"` is 97, so subtracting 96 gives 1 for `a` through 26 for `z`. Lowercasing first makes `"A"` score the same as `"a"`.
--- test
assert.equal(word_score("Abc"), 6);
assert.equal(word_score("z"), 26);
assert.equal(word_score("a-b!"), 3);
assert.equal(word_score(""), 0);

=== fn-split-even-odd
ask: |
  Write this TypeScript function:

  ```typescript
  // Split the numbers into evens and odds, keeping their order.
  // >>> split_parity([1, 2, 3, 4, 5])
  // { even: [2, 4], odd: [1, 3, 5] }
  function split_parity(numbers: number[]): { even: number[]; odd: number[] } {
  ```
--- answer
```typescript
function split_parity(numbers: number[]): { even: number[]; odd: number[] } {
  const result = { even: [] as number[], odd: [] as number[] };
  for (const n of numbers) {
    (n % 2 === 0 ? result.even : result.odd).push(n);
  }
  return result;
}
```

The ternary picks which array to push into. For negative numbers, `-3 % 2` is `-1`, not `1`, which is why the check is `=== 0` for even rather than `=== 1` for odd.
--- test
assert.deepEqual(split_parity([1, 2, 3, 4, 5]), { even: [2, 4], odd: [1, 3, 5] });
assert.deepEqual(split_parity([-3, -2]), { even: [-2], odd: [-3] });
assert.deepEqual(split_parity([]), { even: [], odd: [] });
