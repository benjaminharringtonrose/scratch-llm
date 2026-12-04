=== fn-chunk-string
ask: |
  Write this TypeScript function:

  ```typescript
  // Split the string into pieces of length size. The last piece may be shorter.
  // >>> split_every("abcdefg", 3)
  // ["abc", "def", "g"]
  function split_every(text: string, size: number): string[] {
  ```
--- answer
```typescript
function split_every(text: string, size: number): string[] {
  const pieces: string[] = [];
  for (let i = 0; i < text.length; i += size) {
    pieces.push(text.slice(i, i + size));
  }
  return pieces;
}
```

The loop jumps `size` characters at a time, and `slice` takes the next piece. `slice` stops at the end of the string on its own, which is why the last piece can be shorter.
--- test
assert.deepEqual(split_every("abcdefg", 3), ["abc", "def", "g"]);
assert.deepEqual(split_every("", 2), []);
assert.deepEqual(split_every("abcd", 2), ["ab", "cd"]);

=== fn-most-frequent
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the value that appears most often in the array. If several values
  // tie, return the one that reaches that count first in the array.
  // >>> most_frequent([3, 1, 3, 2, 1, 3])
  // 3
  function most_frequent(values: number[]): number {
  ```
--- answer
```typescript
function most_frequent(values: number[]): number {
  const counts = new Map<number, number>();
  let best = values[0];
  let bestCount = 0;
  for (const value of values) {
    const count = (counts.get(value) ?? 0) + 1;
    counts.set(value, count);
    if (count > bestCount) {
      best = value;
      bestCount = count;
    }
  }
  return best;
}
```

It counts as it goes and updates the answer only when a count becomes strictly larger than the best so far. That handles ties as the comment asks: in `[1, 2, 2, 1]`, the value 2 reaches a count of 2 first, so it wins.
--- test
assert.equal(most_frequent([3, 1, 3, 2, 1, 3]), 3);
assert.equal(most_frequent([1, 2, 2, 1]), 2);
assert.equal(most_frequent([7]), 7);

=== fn-pad-number
ask: |
  Write this TypeScript function:

  ```typescript
  // Format a non-negative integer with leading zeros to the given width.
  // >>> zero_pad(42, 5)
  // "00042"
  function zero_pad(n: number, width: number): string {
  ```
--- answer
```typescript
function zero_pad(n: number, width: number): string {
  return String(n).padStart(width, "0");
}
```

`padStart` adds the fill character at the start until the string reaches `width`. A number that's already wider is returned as is, so `zero_pad(123456, 3)` is `"123456"`.
--- test
assert.equal(zero_pad(42, 5), "00042");
assert.equal(zero_pad(7, 1), "7");
assert.equal(zero_pad(123456, 3), "123456");

=== fn-format-duration
ask: |
  Write this TypeScript function:

  ```typescript
  // Format a number of seconds as "H:MM:SS", or "M:SS" when under an hour.
  // >>> format_duration(3725)
  // "1:02:05"
  // >>> format_duration(65)
  // "1:05"
  function format_duration(seconds: number): string {
  ```
ask: How do I turn seconds into a time like 1:02:05 in TypeScript?
--- answer
```typescript
function format_duration(seconds: number): string {
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const ss = String(s).padStart(2, "0");
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${ss}`;
  return `${m}:${ss}`;
}
```

Dividing by 3600 gives the hours; the remainder, divided by 60, gives the minutes, and what's left are the seconds. Minutes and seconds are padded to two digits, except for the first number shown, which is how timers and video players display durations.
--- test
assert.equal(format_duration(3725), "1:02:05");
assert.equal(format_duration(65), "1:05");
assert.equal(format_duration(0), "0:00");
assert.equal(format_duration(36000), "10:00:00");

=== fn-only-letters
ask: |
  Write this TypeScript function:

  ```typescript
  // Remove everything except letters and spaces, then collapse runs of
  // spaces into one and trim the ends.
  // >>> clean_text("  Hello,   world!! 123 ")
  // "Hello world"
  function clean_text(text: string): string {
  ```
--- answer
```typescript
function clean_text(text: string): string {
  return text
    .replace(/[^a-zA-Z ]/g, "")
    .replace(/ +/g, " ")
    .trim();
}
```

The first `replace` deletes every character that isn't a letter or a space (`[^...]` means "not these"). The second turns runs of spaces into a single space, and `trim` removes the spaces left at the ends. In the example, deleting `123` leaves a double space before the end, which the later steps clean up.
--- test
assert.equal(clean_text("  Hello,   world!! 123 "), "Hello world");
assert.equal(clean_text("!!!"), "");
assert.equal(clean_text("a1b2 c"), "ab c");

=== fn-sum-nested
ask: |
  Write this TypeScript function:

  ```typescript
  // Sum all numbers in an array that may contain nested arrays at any depth.
  // >>> deep_sum([1, [2, [3, 4]], 5])
  // 15
  type Nested = number | Nested[];
  function deep_sum(items: Nested[]): number {
  ```
--- answer
```typescript
type Nested = number | Nested[];

function deep_sum(items: Nested[]): number {
  let total = 0;
  for (const item of items) {
    total += Array.isArray(item) ? deep_sum(item) : item;
  }
  return total;
}
```

`Nested` is a recursive type: a number, or an array of more `Nested` values. The function mirrors it, calling itself on each inner array. `Array.isArray` narrows `item`, so TypeScript knows it's a number in the other branch.
--- test
assert.equal(deep_sum([1, [2, [3, 4]], 5]), 15);
assert.equal(deep_sum([]), 0);
assert.equal(deep_sum([[[]], [[10]]]), 10);

=== fn-chessboard
ask: |
  Write this TypeScript function:

  ```typescript
  // Return true if the two chess squares (like "a1" and "h8") are the same
  // color.
  // >>> same_color("a1", "c3")
  // true
  // >>> same_color("a1", "a2")
  // false
  function same_color(a: string, b: string): boolean {
  ```
--- answer
```typescript
function same_color(a: string, b: string): boolean {
  const parity = (square: string) => (square.charCodeAt(0) - 97 + Number(square[1])) % 2;
  return parity(a) === parity(b);
}
```

Squares alternate color along both rows and columns, so a square's color depends only on whether its column number plus its row number is even or odd. The column letter becomes a number with `charCodeAt(0) - 97` (`a` is 0), and the row is the digit.
--- test
assert.equal(same_color("a1", "c3"), true);
assert.equal(same_color("a1", "a2"), false);
assert.equal(same_color("h8", "a1"), true);
assert.equal(same_color("d4", "e4"), false);

=== fn-letter-histogram
ask: |
  Write this TypeScript function:

  ```typescript
  // Count how many times each letter appears, ignoring case and anything
  // that isn't a letter. Return the counts as an object with keys in
  // alphabetical order.
  // >>> letter_counts("Hello")
  // { e: 1, h: 1, l: 2, o: 1 }
  function letter_counts(text: string): Record<string, number> {
  ```
--- answer
```typescript
function letter_counts(text: string): Record<string, number> {
  const counts: Record<string, number> = {};
  const letters = [...text.toLowerCase()].filter((ch) => ch >= "a" && ch <= "z").sort();
  for (const letter of letters) {
    counts[letter] = (counts[letter] ?? 0) + 1;
  }
  return counts;
}
```

Sorting the letters first means they're added to the object in alphabetical order, and string keys keep their insertion order. Lowercasing makes `H` and `h` count as the same letter.
--- test
assert.deepEqual(letter_counts("Hello"), { e: 1, h: 1, l: 2, o: 1 });
assert.deepEqual(Object.keys(letter_counts("cab")), ["a", "b", "c"]);
assert.deepEqual(letter_counts("123!"), {});

=== fn-rotate-matrix
ask: |
  Write this TypeScript function:

  ```typescript
  // Rotate a square matrix 90 degrees clockwise and return the new matrix.
  // >>> rotate_clockwise([[1, 2], [3, 4]])
  // [[3, 1], [4, 2]]
  function rotate_clockwise(matrix: number[][]): number[][] {
  ```
--- answer
```typescript
function rotate_clockwise(matrix: number[][]): number[][] {
  const n = matrix.length;
  return Array.from({ length: n }, (_, row) =>
    Array.from({ length: n }, (_, col) => matrix[n - 1 - col][row]),
  );
}
```

After a clockwise turn, the first row of the result is the first column read from bottom to top. In general, the cell at `[row][col]` comes from `[n - 1 - col][row]` of the original. It builds a new matrix and leaves the input unchanged.
--- test
assert.deepEqual(rotate_clockwise([[1, 2], [3, 4]]), [[3, 1], [4, 2]]);
assert.deepEqual(rotate_clockwise([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), [[7, 4, 1], [8, 5, 2], [9, 6, 3]]);
assert.deepEqual(rotate_clockwise([]), []);

=== fn-bank-account
ask: |
  Write this TypeScript class:

  ```typescript
  // A bank account with deposit and withdraw. Amounts must be positive.
  // Withdrawing more than the balance throws an error. history() returns
  // every successful transaction in order, as signed numbers.
  class BankAccount {
  ```
--- answer
```typescript
class BankAccount {
  private balanceCents = 0;
  private transactions: number[] = [];

  get balance(): number {
    return this.balanceCents / 100;
  }

  deposit(amount: number): void {
    this.apply(this.toCents(amount));
  }

  withdraw(amount: number): void {
    const cents = this.toCents(amount);
    if (cents > this.balanceCents) {
      throw new Error(`Insufficient funds: balance is ${this.balance}`);
    }
    this.apply(-cents);
  }

  history(): number[] {
    return this.transactions.map((cents) => cents / 100);
  }

  private toCents(amount: number): number {
    if (!Number.isFinite(amount) || amount <= 0) {
      throw new Error("Amount must be a positive number");
    }
    return Math.round(amount * 100);
  }

  private apply(cents: number): void {
    this.balanceCents += cents;
    this.transactions.push(cents);
  }
}
```

The balance is kept in whole cents so that adding amounts like 0.1 and 0.2 stays exact. Both methods validate the amount before changing anything, so a failed withdrawal leaves the balance and the history untouched. `history` returns a new array, so callers can't change the account's records.
--- test
const account = new BankAccount();
account.deposit(100);
account.withdraw(30.5);
account.deposit(0.1);
account.deposit(0.2);
assert.equal(account.balance, 69.8);
assert.throws(() => account.withdraw(1000), /Insufficient funds/);
assert.throws(() => account.deposit(-5), /positive/);
assert.deepEqual(account.history(), [100, -30.5, 0.1, 0.2]);

=== fn-parse-key-values
ask: |
  Write this TypeScript function:

  ```typescript
  // Parse lines like "key=value" into an object. Ignore blank lines and
  // lines starting with "#". Trim spaces around keys and values.
  // >>> parse_config("name = scratch\n# comment\nport=8080")
  // { name: "scratch", port: "8080" }
  function parse_config(text: string): Record<string, string> {
  ```
--- answer
```typescript
function parse_config(text: string): Record<string, string> {
  const config: Record<string, string> = {};
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (line === "" || line.startsWith("#")) continue;
    const eq = line.indexOf("=");
    if (eq === -1) continue;
    config[line.slice(0, eq).trim()] = line.slice(eq + 1).trim();
  }
  return config;
}
```

Splitting at the **first** `=` (with `indexOf`) means values can contain `=` themselves, as in `url=https://x.com/?a=b`. Lines without any `=` are skipped rather than causing an error. Values stay strings; convert them where they're used.
--- test
assert.deepEqual(parse_config("name = scratch\n# comment\nport=8080"), { name: "scratch", port: "8080" });
assert.deepEqual(parse_config("url=https://x.com/?a=b\n\nbroken line"), { url: "https://x.com/?a=b" });
assert.deepEqual(parse_config(""), {});

=== fn-weekday
ask: |
  Write this TypeScript function:

  ```typescript
  // Return the English name of the weekday for a date given as "YYYY-MM-DD".
  // >>> weekday_name("2024-07-04")
  // "Thursday"
  function weekday_name(date: string): string {
  ```
--- answer
```typescript
function weekday_name(date: string): string {
  const names = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
  const [year, month, day] = date.split("-").map(Number);
  return names[new Date(Date.UTC(year, month - 1, day)).getUTCDay()];
}
```

Building the date with `Date.UTC` and reading it with `getUTCDay` avoids time zone surprises: `new Date("2024-07-04")` is midnight UTC, which is still July 3 in the Americas if read with the local `getDay`. `getUTCDay` returns 0 for Sunday through 6 for Saturday, which indexes the names array. Months are zero-based in `Date`, hence `month - 1`.
--- test
assert.equal(weekday_name("2024-07-04"), "Thursday");
assert.equal(weekday_name("2000-01-01"), "Saturday");
assert.equal(weekday_name("2024-02-29"), "Thursday");

=== fn-leap-year
ask: |
  Write this TypeScript function:

  ```typescript
  // Return true if the year is a leap year in the Gregorian calendar.
  // >>> is_leap(2024)
  // true
  // >>> is_leap(1900)
  // false
  function is_leap(year: number): boolean {
  ```
ask: leap year check typescript
--- answer
```typescript
function is_leap(year: number): boolean {
  return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
}
```

A year is a leap year if it's divisible by 4, except century years, which must also be divisible by 400. So 2024 is a leap year, 1900 isn't (divisible by 100 but not 400), and 2000 is (divisible by 400).
--- test
assert.equal(is_leap(2024), true);
assert.equal(is_leap(1900), false);
assert.equal(is_leap(2000), true);
assert.equal(is_leap(2023), false);
