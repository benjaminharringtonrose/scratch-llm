=== reverse-words
ask: Write a TypeScript function that reverses the order of the words in a sentence.
ask: how do i reverse the words in a string in typescript
ask: Can you write reverseWords(sentence) in TypeScript? "hello big world" should become "world big hello".
--- answer
Split the sentence into words, reverse the array, and join it back together:

```typescript
function reverseWords(sentence: string): string {
  return sentence.trim().split(/\s+/).reverse().join(" ");
}
```

Splitting on `/\s+/` instead of `" "` means runs of spaces don't produce empty words, and `trim()` drops spaces at the ends.
--- test
assert.equal(reverseWords("hello big world"), "world big hello");
assert.equal(reverseWords("  one   two "), "two one");
assert.equal(reverseWords("single"), "single");

=== sum-array
ask: How do I add up all the numbers in an array in TypeScript?
ask: Write a TypeScript function that returns the sum of a number array.
ask: sum of array typescript
--- answer
Use `reduce`, starting the total at `0`:

```typescript
function sum(numbers: number[]): number {
  return numbers.reduce((total, n) => total + n, 0);
}
```

The `0` at the end is the starting value. Without it, `reduce` throws a `TypeError` on an empty array; with it, `sum([])` is `0`.
--- test
assert.equal(sum([1, 2, 3, 4]), 10);
assert.equal(sum([]), 0);
assert.equal(sum([-5, 5, 2.5]), 2.5);

=== average
ask: Write a function in TypeScript that returns the average of an array of numbers.
ask: how to get the mean of numbers in typescript
--- answer
Add the numbers up and divide by how many there are. An empty array has no average, so return `undefined` for it instead of `NaN`:

```typescript
function average(numbers: number[]): number | undefined {
  if (numbers.length === 0) return undefined;
  const total = numbers.reduce((sum, n) => sum + n, 0);
  return total / numbers.length;
}
```

The return type `number | undefined` makes callers handle the empty case, because TypeScript won't let them use the result as a plain `number` without checking.
--- test
assert.equal(average([2, 4, 6]), 4);
assert.equal(average([1, 2]), 1.5);
assert.equal(average([]), undefined);

=== max-in-array
ask: How can I find the biggest value in a number array in TypeScript?
ask: get max of array ts
ask: Write a TypeScript function `maxOf` that returns the largest number in a list, or undefined if the list is empty.
--- answer
`Math.max` takes any number of arguments, so you can spread the array into it:

```typescript
function maxOf(numbers: number[]): number | undefined {
  if (numbers.length === 0) return undefined;
  return Math.max(...numbers);
}
```

The empty check matters: `Math.max()` with no arguments returns `-Infinity`. For very large arrays (hundreds of thousands of items), spreading can exceed the engine's argument limit; a loop or `reduce` avoids that:

```typescript
function maxOfLarge(numbers: number[]): number | undefined {
  if (numbers.length === 0) return undefined;
  return numbers.reduce((max, n) => (n > max ? n : max));
}
```
--- test
assert.equal(maxOf([3, 9, 2]), 9);
assert.equal(maxOf([-4, -2, -7]), -2);
assert.equal(maxOf([]), undefined);
assert.equal(maxOfLarge([3, 9, 2]), 9);
assert.equal(maxOfLarge([]), undefined);

=== count-occurrences
ask: Write a TypeScript function that counts how many times each word appears in a string.
ask: word frequency counter in typescript
ask: How do I count occurrences of words in TypeScript? I want a map from word to count.
--- answer
Lowercase the text, pull out the words, and count them in a `Map`:

```typescript
function wordCounts(text: string): Map<string, number> {
  const counts = new Map<string, number>();
  for (const word of text.toLowerCase().match(/[a-z']+/g) ?? []) {
    counts.set(word, (counts.get(word) ?? 0) + 1);
  }
  return counts;
}
```

`match` returns `null` when there are no words, so `?? []` turns that into an empty list. `counts.get(word) ?? 0` starts a new word at zero. A `Map` keeps words in the order they first appeared, and unlike a plain object it has no inherited keys like `constructor` to trip over.
--- test
const counts = wordCounts("The cat and the hat. THE end");
assert.equal(counts.get("the"), 3);
assert.equal(counts.get("cat"), 1);
assert.equal(counts.get("dog"), undefined);
assert.equal(wordCounts("").size, 0);
assert.equal(wordCounts("constructor constructor").get("constructor"), 2);

=== remove-duplicates
ask: How do I remove duplicates from an array in TypeScript?
ask: Write a TypeScript function that returns the unique values of an array, keeping the first occurrence order.
ask: dedupe array typescript
--- answer
A `Set` keeps only unique values and remembers insertion order, so convert to a `Set` and back:

```typescript
function unique<T>(items: T[]): T[] {
  return [...new Set(items)];
}
```

The generic `<T>` keeps the type: `unique([1, 1, 2])` is a `number[]` and `unique(["a", "a"])` is a `string[]`.

`Set` compares with `===`, so two different objects with the same contents both stay. To dedupe objects by a field, keep a `Set` of the keys you've seen:

```typescript
function uniqueBy<T, K>(items: T[], key: (item: T) => K): T[] {
  const seen = new Set<K>();
  return items.filter((item) => {
    const k = key(item);
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
}
```
--- test
assert.deepEqual(unique([3, 1, 3, 2, 1]), [3, 1, 2]);
assert.deepEqual(unique(["a", "b", "a"]), ["a", "b"]);
assert.deepEqual(unique([]), []);
const people = [{ id: 1, name: "Ana" }, { id: 2, name: "Bo" }, { id: 1, name: "Ana again" }];
assert.deepEqual(uniqueBy(people, (p) => p.id).map((p) => p.name), ["Ana", "Bo"]);

=== is-palindrome
ask: Write a TypeScript function that checks whether a string is a palindrome, ignoring case, spaces and punctuation.
ask: palindrome check typescript
ask: How do I tell if a phrase like "A man, a plan, a canal: Panama" is a palindrome in TypeScript?
--- answer
Keep only letters and digits, lowercase them, and compare the string with its reverse:

```typescript
function isPalindrome(text: string): boolean {
  const cleaned = text.toLowerCase().replace(/[^a-z0-9]/g, "");
  return cleaned === [...cleaned].reverse().join("");
}
```

`[...cleaned]` turns the string into an array of characters so it can be reversed. An empty string (or one with no letters) counts as a palindrome here, since it reads the same both ways.
--- test
assert.equal(isPalindrome("A man, a plan, a canal: Panama"), true);
assert.equal(isPalindrome("racecar"), true);
assert.equal(isPalindrome("hello"), false);
assert.equal(isPalindrome("No 'x' in Nixon"), true);
assert.equal(isPalindrome(""), true);

=== capitalize-words
ask: How do I capitalize the first letter of every word in TypeScript?
ask: Write a titleCase function in TypeScript.
--- answer
Replace the first letter of each word with its uppercase version:

```typescript
function titleCase(text: string): string {
  return text.toLowerCase().replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
}
```

`\b[a-z]` matches a lowercase letter at the start of a word, and the callback uppercases each match. Lowercasing first turns `"hELLO"` into `"Hello"` rather than `"HELLO"`. Note that `\b` also treats an apostrophe as a word boundary, so `"don't"` becomes `"Don'T"`; if that matters, split on spaces instead:

```typescript
function titleCaseWords(text: string): string {
  return text
    .split(" ")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(" ");
}
```
--- test
assert.equal(titleCase("hello wORLD"), "Hello World");
assert.equal(titleCase(""), "");
assert.equal(titleCaseWords("don't stop"), "Don't Stop");
assert.equal(titleCaseWords("a b"), "A B");

=== chunk-array
ask: Write a TypeScript function that splits an array into chunks of a given size.
ask: chunk array into groups of n typescript
ask: How do I break a list into smaller lists of 3 items each in TypeScript?
--- answer
Step through the array `size` items at a time and `slice` each piece:

```typescript
function chunk<T>(items: T[], size: number): T[][] {
  if (!Number.isInteger(size) || size < 1) {
    throw new RangeError("size must be a positive integer");
  }
  const chunks: T[][] = [];
  for (let i = 0; i < items.length; i += size) {
    chunks.push(items.slice(i, i + size));
  }
  return chunks;
}
```

The last chunk is shorter when the length isn't a multiple of `size`. The size check prevents an infinite loop when `size` is `0`.
--- test
assert.deepEqual(chunk([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]);
assert.deepEqual(chunk(["a", "b", "c"], 3), [["a", "b", "c"]]);
assert.deepEqual(chunk([], 4), []);
assert.throws(() => chunk([1], 0), RangeError);

=== flatten
ask: How do I flatten a nested array in TypeScript?
ask: Write a TypeScript function that flattens an array of arrays of numbers into one array.
--- answer
For one level of nesting, use `flat()`:

```typescript
const nested: number[][] = [[1, 2], [3], [4, 5]];
const flatList: number[] = nested.flat();
```

For any depth, `flat(Infinity)` works, but a recursive function gives you a precise type:

```typescript
type Nested<T> = T | Nested<T>[];

function flattenDeep<T>(items: Nested<T>[]): T[] {
  const result: T[] = [];
  for (const item of items) {
    if (Array.isArray(item)) result.push(...flattenDeep(item));
    else result.push(item);
  }
  return result;
}
```

`flat()` needs `"lib": ["es2019"]` or later in your `tsconfig.json`; if TypeScript says `Property 'flat' does not exist`, that's the setting to change.
--- test
assert.deepEqual(flatList, [1, 2, 3, 4, 5]);
assert.deepEqual(flattenDeep<number>([1, [2, [3, [4]]], 5]), [1, 2, 3, 4, 5]);
assert.deepEqual(flattenDeep<number>([]), []);

=== group-by
ask: Write a groupBy function in TypeScript.
ask: How do I group an array of objects by a property in TypeScript?
ask: group array by key typescript
--- answer
Walk the array once and push each item into the list for its key:

```typescript
function groupBy<T, K extends PropertyKey>(items: T[], keyOf: (item: T) => K): Record<K, T[]> {
  const groups = {} as Record<K, T[]>;
  for (const item of items) {
    const key = keyOf(item);
    (groups[key] ??= []).push(item);
  }
  return groups;
}
```

For example, grouping people by city:

```typescript
interface Person {
  name: string;
  city: string;
}

const people: Person[] = [
  { name: "Ana", city: "Lisbon" },
  { name: "Ben", city: "Oslo" },
  { name: "Cy", city: "Lisbon" },
];

const byCity = groupBy(people, (person) => person.city);
```

`byCity.Lisbon` holds Ana and Cy. `K extends PropertyKey` limits keys to things an object can use (`string`, `number` or `symbol`), and `??=` creates each group the first time its key shows up. Newer runtimes also have `Object.groupBy`, which does the same thing.
--- test
assert.deepEqual(byCity.Lisbon.map((p) => p.name), ["Ana", "Cy"]);
assert.deepEqual(byCity.Oslo.map((p) => p.name), ["Ben"]);
assert.deepEqual(groupBy([1, 2, 3, 4], (n) => (n % 2 === 0 ? "even" : "odd")), { odd: [1, 3], even: [2, 4] });

=== sort-objects
ask: How do I sort an array of objects by a property in TypeScript?
ask: sort array of objects by age typescript
ask: Can you show me how to sort users by name and then by age in TypeScript?
--- answer
Pass a compare function to `sort`. It returns a negative number when `a` should come first, positive when `b` should, and `0` when they're equal:

```typescript
interface User {
  name: string;
  age: number;
}

const users: User[] = [
  { name: "Mia", age: 31 },
  { name: "Ali", age: 25 },
  { name: "Mia", age: 22 },
];

const byAge = [...users].sort((a, b) => a.age - b.age);
const byNameThenAge = [...users].sort((a, b) => a.name.localeCompare(b.name) || a.age - b.age);
```

`a.age - b.age` sorts numbers ascending (swap to `b.age - a.age` for descending). `localeCompare` compares strings properly, and `||` falls through to age only when the names are equal (when `localeCompare` returns `0`). `sort` changes the array in place, so `[...users]` sorts a copy; newer runtimes have `toSorted` for the same thing.
--- test
assert.deepEqual(byAge.map((u) => u.age), [22, 25, 31]);
assert.deepEqual(byNameThenAge.map((u) => `${u.name}${u.age}`), ["Ali25", "Mia22", "Mia31"]);
assert.equal(users[0].name, "Mia");
assert.equal(users[0].age, 31);

=== sort-numbers-gotcha
ask: Why does [10, 1, 3].sort() give [1, 10, 3] in TypeScript?
ask: my number array sorts wrong in javascript, 10 comes before 2
--- answer
Without a compare function, `sort` converts every element to a string and sorts them alphabetically. As strings, `"10"` comes before `"3"` because `"1"` comes before `"3"`, the same way "apple" comes before "banana".

Pass a compare function to sort numbers by value:

```typescript
const numbers = [10, 1, 3];
numbers.sort((a, b) => a - b);
```

Now `numbers` is `[1, 3, 10]`. Use `b - a` for descending order. TypeScript doesn't warn about this, because sorting numbers as strings is valid, just rarely what you want.
--- test
assert.deepEqual(numbers, [1, 3, 10]);
assert.deepEqual([10, 1, 3].sort(), [1, 10, 3]);

=== find-vs-filter
ask: What is the difference between find and filter in TypeScript?
ask: find vs filter typescript
--- answer
`filter` returns a new array with **every** element that passes the test. `find` returns the **first** element that passes, or `undefined` if none does:

```typescript
const scores = [72, 95, 88, 95];

const high = scores.filter((s) => s > 90);
const firstHigh = scores.find((s) => s > 90);
const perfect = scores.find((s) => s === 100);
```

Here `high` is `[95, 95]`, `firstHigh` is `95`, and `perfect` is `undefined`. TypeScript types `find`'s result as `number | undefined`, so you have to handle the missing case before using it as a number. Use `find` when you want one item (like looking up a user by id) and `filter` when you want all matches. `find` also stops at the first match, so it does less work.
--- test
assert.deepEqual(high, [95, 95]);
assert.equal(firstHigh, 95);
assert.equal(perfect, undefined);

=== map-filter-reduce
ask: Explain map, filter and reduce in TypeScript with an example.
ask: how do map filter and reduce work
--- answer
All three walk an array and call your function on each element, without changing the original array:

- `map` transforms every element and returns a new array of the same length.
- `filter` keeps the elements your function returns `true` for.
- `reduce` combines all elements into one value.

They chain nicely. Here's the total price of the in-stock items, with tax:

```typescript
interface Item {
  name: string;
  price: number;
  inStock: boolean;
}

const cart: Item[] = [
  { name: "pen", price: 2, inStock: true },
  { name: "lamp", price: 30, inStock: false },
  { name: "book", price: 12, inStock: true },
];

const total = cart
  .filter((item) => item.inStock)
  .map((item) => item.price * 1.1)
  .reduce((sum, price) => sum + price, 0);
```

`filter` drops the lamp, `map` adds 10% to the pen and the book, and `reduce` adds them up, starting from `0`. The total is about 15.4 (floating point may give 15.400000000000002, so round when displaying money).
--- test
assert.ok(Math.abs(total - 15.4) < 1e-9);
assert.equal(cart.length, 3);

=== string-includes
ask: How do I check if a string contains another string in TypeScript?
ask: string contains substring typescript
--- answer
Use `includes`:

```typescript
const message = "Your order has shipped";
const shipped = message.includes("shipped");
const caseInsensitive = message.toLowerCase().includes("ORDER".toLowerCase());
```

`includes` returns a boolean and is case-sensitive, so lowercase both sides to ignore case. If you need the position, `indexOf` returns the index of the first match or `-1`. `startsWith` and `endsWith` check the ends of the string.
--- test
assert.equal(shipped, true);
assert.equal(caseInsensitive, true);
assert.equal(message.includes("Order"), false);

=== truncate
ask: Write a TypeScript function that shortens text to a maximum length and adds "..." at the end.
ask: truncate string with ellipsis typescript
--- answer
If the text is too long, cut it so that the text plus `"..."` fits the limit:

```typescript
function truncate(text: string, maxLength: number): string {
  if (text.length <= maxLength) return text;
  if (maxLength <= 3) return ".".repeat(Math.max(0, maxLength));
  return text.slice(0, maxLength - 3).trimEnd() + "...";
}
```

The result is never longer than `maxLength`. `trimEnd` avoids ending on a space, as in `"Hello ..."`.
--- test
assert.equal(truncate("Hello world", 20), "Hello world");
assert.equal(truncate("Hello world", 8), "Hello...");
assert.ok(truncate("Hello world, again", 10).length <= 10);
assert.equal(truncate("abcdef", 2), "..");

=== count-vowels
ask: Write a TypeScript function that counts the vowels in a string.
ask: count vowels typescript
--- answer
Match the vowels with a regular expression and count the matches:

```typescript
function countVowels(text: string): number {
  return text.match(/[aeiou]/gi)?.length ?? 0;
}
```

The `g` flag finds every match and `i` ignores case. `match` returns `null` when nothing matches, so `?.length ?? 0` gives `0` in that case.
--- test
assert.equal(countVowels("Hello World"), 3);
assert.equal(countVowels("rhythm"), 0);
assert.equal(countVowels("AEIOU aeiou"), 10);

=== fizzbuzz
ask: Write FizzBuzz in TypeScript.
ask: fizzbuzz typescript
ask: Can you do fizz buzz up to n in TypeScript, returning the lines as an array?
--- answer
For each number from 1 to `n`: multiples of 15 are "FizzBuzz", multiples of 3 are "Fizz", multiples of 5 are "Buzz", and everything else is the number itself:

```typescript
function fizzBuzz(n: number): string[] {
  const lines: string[] = [];
  for (let i = 1; i <= n; i++) {
    if (i % 15 === 0) lines.push("FizzBuzz");
    else if (i % 3 === 0) lines.push("Fizz");
    else if (i % 5 === 0) lines.push("Buzz");
    else lines.push(String(i));
  }
  return lines;
}
```

Checking 15 first matters: a multiple of 15 is also a multiple of 3, so testing 3 first would print "Fizz" for it. To print instead of returning, use `fizzBuzz(100).forEach((line) => console.log(line))`.
--- test
assert.deepEqual(fizzBuzz(5), ["1", "2", "Fizz", "4", "Buzz"]);
assert.equal(fizzBuzz(15)[14], "FizzBuzz");
assert.deepEqual(fizzBuzz(0), []);

=== range
ask: How do I make an array of numbers from 1 to 10 in TypeScript?
ask: Write a range function in TypeScript like Python's range.
--- answer
`Array.from` with a length and a mapping function builds it in one line:

```typescript
const oneToTen = Array.from({ length: 10 }, (_, i) => i + 1);
```

A general version with a start, an end (not included, as in Python) and a step:

```typescript
function range(start: number, end: number, step = 1): number[] {
  if (step === 0) throw new RangeError("step cannot be 0");
  const result: number[] = [];
  for (let i = start; step > 0 ? i < end : i > end; i += step) {
    result.push(i);
  }
  return result;
}
```

A negative step counts down, as in `range(5, 0, -1)`.
--- test
assert.deepEqual(oneToTen, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
assert.deepEqual(range(0, 5), [0, 1, 2, 3, 4]);
assert.deepEqual(range(5, 0, -1), [5, 4, 3, 2, 1]);
assert.deepEqual(range(0, 10, 3), [0, 3, 6, 9]);
assert.deepEqual(range(3, 3), []);
assert.throws(() => range(0, 1, 0));

=== zip-arrays
ask: How do I combine two arrays into pairs in TypeScript, like zip in Python?
ask: zip two arrays typescript
--- answer
Map over the shorter length and pair up the elements at each index:

```typescript
function zip<A, B>(first: A[], second: B[]): [A, B][] {
  const length = Math.min(first.length, second.length);
  return Array.from({ length }, (_, i): [A, B] => [first[i], second[i]]);
}
```

The return type `[A, B][]` is an array of tuples, so `zip(["a", "b"], [1, 2])` has type `[string, number][]`. Like Python's `zip`, it stops at the shorter array.
--- test
assert.deepEqual(zip(["a", "b", "c"], [1, 2, 3]), [["a", 1], ["b", 2], ["c", 3]]);
assert.deepEqual(zip([1, 2, 3], ["x"]), [[1, "x"]]);
assert.deepEqual(zip([], [1]), []);

=== anagram
ask: Write a TypeScript function that checks if two words are anagrams.
ask: anagram check typescript
--- answer
Two words are anagrams when they have the same letters the same number of times. Sorting the letters of each and comparing is the simplest check:

```typescript
function normalize(word: string): string {
  return [...word.toLowerCase().replace(/[^a-z]/g, "")].sort().join("");
}

function isAnagram(a: string, b: string): boolean {
  return normalize(a) === normalize(b);
}
```

This ignores case, spaces and punctuation, so "Dormitory" and "dirty room" match.
--- test
assert.equal(isAnagram("listen", "silent"), true);
assert.equal(isAnagram("Dormitory", "dirty room"), true);
assert.equal(isAnagram("hello", "world"), false);
assert.equal(isAnagram("aab", "abb"), false);

=== camel-to-snake
ask: How do I convert camelCase to snake_case in TypeScript?
ask: Write functions to convert between camelCase and snake_case in TypeScript.
--- answer
Put an underscore before each capital letter and lowercase it, and do the reverse for the other direction:

```typescript
function toSnakeCase(text: string): string {
  return text.replace(/[A-Z]/g, (letter) => "_" + letter.toLowerCase());
}

function toCamelCase(text: string): string {
  return text.replace(/_([a-z])/g, (_, letter: string) => letter.toUpperCase());
}
```

In `toCamelCase`, the parentheses in `/_([a-z])/` capture the letter after the underscore, and the callback receives it as its second argument.
--- test
assert.equal(toSnakeCase("userId"), "user_id");
assert.equal(toSnakeCase("createdAtDate"), "created_at_date");
assert.equal(toCamelCase("user_id"), "userId");
assert.equal(toCamelCase("created_at_date"), "createdAtDate");
assert.equal(toCamelCase(toSnakeCase("someLongName")), "someLongName");

=== array-equal
ask: How do I check if two arrays are equal in TypeScript? == doesn't work.
ask: compare two arrays typescript
--- answer
`==` and `===` compare arrays by reference: they're only equal if they are the same array object, so `[1, 2] === [1, 2]` is `false`. Compare the lengths and then each element:

```typescript
function arraysEqual<T>(a: readonly T[], b: readonly T[]): boolean {
  return a.length === b.length && a.every((value, i) => value === b[i]);
}
```

This is a shallow comparison: nested arrays or objects inside are still compared by reference. For deep comparison in tests, Node's `assert.deepStrictEqual` or a library like Lodash's `isEqual` handles nesting.
--- test
assert.equal(arraysEqual([1, 2, 3], [1, 2, 3]), true);
assert.equal(arraysEqual([1, 2], [1, 2, 3]), false);
assert.equal(arraysEqual(["a"], ["b"]), false);
assert.equal(arraysEqual([], []), true);

=== longest-word
ask: Write a TypeScript function that returns the longest word in a sentence.
ask: find longest word in string typescript
--- answer
Split the sentence into words and keep the longest one seen so far:

```typescript
function longestWord(sentence: string): string {
  const words = sentence.match(/[A-Za-z']+/g) ?? [];
  return words.reduce((longest, word) => (word.length > longest.length ? word : longest), "");
}
```

Matching letters (instead of splitting on spaces) keeps punctuation like the period in "end." out of the words. On a tie, the first word of that length wins because `>` doesn't replace an equal one. An empty sentence returns `""`.
--- test
assert.equal(longestWord("The quick brown fox jumped."), "jumped");
assert.equal(longestWord("a bb cc"), "bb");
assert.equal(longestWord(""), "");

=== second-largest
ask: Write a TypeScript function that finds the second largest number in an array.
ask: second biggest number in array typescript
--- answer
Track the largest and second largest in one pass. Duplicates of the largest shouldn't count as the second largest:

```typescript
function secondLargest(numbers: number[]): number | undefined {
  let first = -Infinity;
  let second = -Infinity;
  for (const n of numbers) {
    if (n > first) {
      second = first;
      first = n;
    } else if (n > second && n < first) {
      second = n;
    }
  }
  return second === -Infinity ? undefined : second;
}
```

It returns `undefined` when there's no distinct second value, as in `[5, 5]` or `[]`. This is O(n), faster than sorting, which is O(n log n).
--- test
assert.equal(secondLargest([4, 9, 2, 9, 7]), 7);
assert.equal(secondLargest([1, 2]), 1);
assert.equal(secondLargest([5, 5]), undefined);
assert.equal(secondLargest([]), undefined);
assert.equal(secondLargest([-3, -1, -2]), -2);

=== template-literals
ask: How do template literals work in TypeScript?
ask: how do i put variables inside a string in typescript
--- answer
Wrap the string in backticks and put expressions inside `${...}`:

```typescript
function cartMessage(name: string, items: number): string {
  return `Hi ${name}, you have ${items} item${items === 1 ? "" : "s"} in your cart.`;
}

const greeting = cartMessage("Sam", 3);
const single = cartMessage("Jo", 1);
const multiline = `Line one
Line two`;
```

Any expression works inside `${}`, including function calls and the ternary above that adds the "s" unless there's exactly one item. Template literals can also span lines, which ordinary quotes can't. `greeting` is `"Hi Sam, you have 3 items in your cart."` and `single` is `"Hi Jo, you have 1 item in your cart."`.
--- test
assert.equal(greeting, "Hi Sam, you have 3 items in your cart.");
assert.equal(single, "Hi Jo, you have 1 item in your cart.");
assert.equal(multiline.split("\n").length, 2);

=== intersection-arrays
ask: How do I get the items that two arrays have in common in TypeScript?
ask: array intersection typescript
ask: Write a function that returns the difference between two arrays in TypeScript.
--- answer
Put one array in a `Set` for fast lookups, then filter the other:

```typescript
function intersection<T>(a: T[], b: T[]): T[] {
  const inB = new Set(b);
  return [...new Set(a)].filter((item) => inB.has(item));
}

function difference<T>(a: T[], b: T[]): T[] {
  const inB = new Set(b);
  return a.filter((item) => !inB.has(item));
}
```

`intersection` gives the items in both arrays (each once), and `difference` gives the items in `a` that aren't in `b`. A `Set` lookup is constant time, so this is O(n + m) instead of the O(n × m) you'd get from `b.includes` inside the filter.
--- test
assert.deepEqual(intersection([1, 2, 3, 2], [2, 3, 4]), [2, 3]);
assert.deepEqual(difference([1, 2, 3, 4], [2, 4]), [1, 3]);
assert.deepEqual(intersection(["a"], []), []);

=== rotate-array
ask: Write a TypeScript function that rotates an array to the right by k steps.
ask: rotate array typescript
--- answer
Rotating right by `k` moves the last `k` elements to the front. Take `k` modulo the length first, so rotating by more than the length wraps around:

```typescript
function rotate<T>(items: T[], k: number): T[] {
  const n = items.length;
  if (n === 0) return [];
  const shift = ((k % n) + n) % n;
  return [...items.slice(n - shift), ...items.slice(0, n - shift)];
}
```

The `((k % n) + n) % n` makes negative `k` work too: rotating by `-1` moves the first element to the end.
--- test
assert.deepEqual(rotate([1, 2, 3, 4, 5], 2), [4, 5, 1, 2, 3]);
assert.deepEqual(rotate([1, 2, 3], 3), [1, 2, 3]);
assert.deepEqual(rotate([1, 2, 3], 4), [3, 1, 2]);
assert.deepEqual(rotate([1, 2, 3], -1), [2, 3, 1]);
assert.deepEqual(rotate([], 5), []);
