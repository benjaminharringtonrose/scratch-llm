=== private-hash-vs-keyword
ask: What's the difference between private and # in TypeScript classes?
ask: typescript private keyword vs hash private field
--- answer
Both hide a field from code outside the class, but they work differently:

```typescript
class Wallet {
  private pin = "1234";
  #secret = "seed words";

  checkPin(pin: string): boolean {
    return pin === this.pin;
  }

  hasSecret(): boolean {
    return this.#secret.length > 0;
  }
}

const wallet = new Wallet();
const leakedPin = (wallet as unknown as { pin: string }).pin;
const secretVisible = Object.keys(wallet).includes("#secret");
```

- **`private`** is a TypeScript-only check. `wallet.pin` is a compile error, but at runtime it's an ordinary property: casting, `any` or plain JavaScript can still read it, as `leakedPin` shows.
- **`#secret`** is a real JavaScript private field. It's enforced at runtime too: it doesn't show up in `Object.keys` or `JSON.stringify`, and code outside the class can't read it at all.

Use `#` when the privacy has to hold at runtime (libraries, security-sensitive values). `private` is fine for everyday code, and it also works with constructor shorthand like `constructor(private api: Api)`.
--- test
assert.equal(wallet.checkPin("1234"), true);
assert.equal(leakedPin, "1234");
assert.equal(secretVisible, false);
assert.equal(wallet.hasSecret(), true);
assert.equal(JSON.stringify(wallet), '{"pin":"1234"}');

=== getters-setters
ask: How do getters and setters work in TypeScript?
ask: validate a property when it's set typescript class
--- answer
A getter runs code when a property is read, and a setter when it's assigned. From the outside they look like normal properties:

```typescript
class Temperature {
  #celsius = 0;

  get celsius(): number {
    return this.#celsius;
  }

  set celsius(value: number) {
    if (value < -273.15) throw new RangeError("Below absolute zero");
    this.#celsius = value;
  }

  get fahrenheit(): number {
    return this.#celsius * 9 / 5 + 32;
  }

  set fahrenheit(value: number) {
    this.celsius = (value - 32) * 5 / 9;
  }
}

const room = new Temperature();
room.celsius = 21;
const inF = room.fahrenheit;
room.fahrenheit = 212;
```

The setter validates every assignment, so the object can never hold an impossible temperature. `fahrenheit` has no storage of its own; it's computed from `#celsius` in both directions, so the two can't get out of sync. A getter without a setter makes a read-only property: assigning to it is a compile error.
--- test
assert.equal(inF, 69.8);
assert.equal(room.celsius, 100);
assert.throws(() => (room.celsius = -300), RangeError);
assert.equal(room.celsius, 100);

=== generic-repository
ask: How do I write a generic class in TypeScript?
ask: generic repository class typescript
--- answer
Put type parameters after the class name. Constraints let the class rely on what every item has, such as an `id`:

```typescript
interface Entity {
  id: number;
}

class Repository<T extends Entity> {
  private items = new Map<number, T>();
  private nextId = 1;

  create(data: Omit<T, "id">): T {
    const item = { ...data, id: this.nextId++ } as T;
    this.items.set(item.id, item);
    return item;
  }

  get(id: number): T | undefined {
    return this.items.get(id);
  }

  update(id: number, changes: Partial<Omit<T, "id">>): T | undefined {
    const item = this.items.get(id);
    if (!item) return undefined;
    const updated = { ...item, ...changes };
    this.items.set(id, updated);
    return updated;
  }

  where(test: (item: T) => boolean): T[] {
    return [...this.items.values()].filter(test);
  }
}

interface Book extends Entity {
  title: string;
  year: number;
}

const books = new Repository<Book>();
const dune = books.create({ title: "Dune", year: 1965 });
books.create({ title: "Neuromancer", year: 1984 });
books.update(dune.id, { year: 1966 });
const eighties = books.where((b) => b.year >= 1980);
```

`T extends Entity` means any type with a numeric `id` works. `create` takes `Omit<T, "id">`, since the repository assigns ids itself, and `update` takes `Partial<...>` so callers pass only the fields that change. Everything a `Repository<Book>` returns is typed as `Book`.
--- test
assert.equal(dune.id, 1);
assert.equal(books.get(1)?.year, 1966);
assert.deepEqual(eighties.map((b) => b.title), ["Neuromancer"]);
assert.equal(books.update(99, { year: 2000 }), undefined);

=== static-factory
ask: When should I use a static factory method instead of a constructor?
ask: typescript private constructor static create
--- answer
A static factory is a method on the class that creates instances. It's useful when creating an object needs validation that might fail, or async work, neither of which fits well in a constructor:

```typescript
class Email {
  private constructor(readonly address: string) {}

  static parse(input: string): Email | null {
    const address = input.trim().toLowerCase();
    return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(address) ? new Email(address) : null;
  }

  get domain(): string {
    return this.address.split("@")[1];
  }
}

const valid = Email.parse("  Ana@Example.COM ");
const invalid = Email.parse("not-an-email");
```

With a `private` constructor, `new Email("junk")` is a compile error, so every `Email` in the program went through `parse` and is known to be valid. A factory can also return `null` (or a result type) instead of throwing, have a descriptive name, and be `async`: `static async load(id)` can fetch data first, which a constructor can't.
--- test
assert.equal(valid?.address, "ana@example.com");
assert.equal(valid?.domain, "example.com");
assert.equal(invalid, null);

=== dependency-injection
ask: How do I make a TypeScript class easy to test when it calls an API?
ask: dependency injection typescript simple example
--- answer
Pass its dependencies in through the constructor, typed as interfaces, instead of creating them inside the class. Then tests can pass in fakes:

```typescript
interface WeatherApi {
  currentTemp(city: string): Promise<number>;
}

interface Clock {
  now(): Date;
}

class Greeter {
  constructor(private weather: WeatherApi, private clock: Clock) {}

  async greet(city: string): Promise<string> {
    const hour = this.clock.now().getHours();
    const part = hour < 12 ? "morning" : hour < 18 ? "afternoon" : "evening";
    const temp = await this.weather.currentTemp(city);
    return `Good ${part}! It's ${temp}°C in ${city}.`;
  }
}

const fakeWeather: WeatherApi = { currentTemp: async () => 18 };
const morning: Clock = { now: () => new Date(2024, 0, 1, 9, 0) };
const greeter = new Greeter(fakeWeather, morning);
```

The real app passes a `WeatherApi` that calls the network and a clock that returns `new Date()`. Tests pass fakes, so they're fast, need no network, and can pick the time of day. Even the current time is a dependency worth injecting: code that calls `new Date()` directly is hard to test.
--- test
(async () => {
  assert.equal(await greeter.greet("Lisbon"), "Good morning! It's 18°C in Lisbon.");
  const evening = new Greeter(fakeWeather, { now: () => new Date(2024, 0, 1, 20, 0) });
  assert.match(await evening.greet("Oslo"), /^Good evening!/);
})();

=== composition-over-inheritance
ask: Should I use inheritance or composition in TypeScript?
--- answer
Prefer composition (objects that **have** other objects) over inheritance (classes that **are** other classes), unless there's a clear "is a" relationship. Deep inheritance chains are hard to change: every subclass depends on the details of its parents.

With inheritance, adding abilities like caching and logging tends to need a class for every combination (`CachedUserService`, `LoggedCachedUserService`, ...). With composition, you pass in small pieces instead:

```typescript
interface Logger {
  log(message: string): void;
}

interface Cache<T> {
  get(key: string): T | undefined;
  set(key: string, value: T): void;
}

class MemoryCache<T> implements Cache<T> {
  private store = new Map<string, T>();
  get(key: string) {
    return this.store.get(key);
  }
  set(key: string, value: T) {
    this.store.set(key, value);
  }
}

class UserService {
  constructor(
    private load: (id: string) => Promise<string>,
    private cache: Cache<string>,
    private logger: Logger,
  ) {}

  async name(id: string): Promise<string> {
    const cached = this.cache.get(id);
    if (cached !== undefined) {
      this.logger.log(`cache hit ${id}`);
      return cached;
    }
    const name = await this.load(id);
    this.cache.set(id, name);
    return name;
  }
}

const lines: string[] = [];
const service = new UserService(async (id) => `user-${id}`, new MemoryCache(), { log: (m) => lines.push(m) });
```

`UserService` doesn't care which cache or logger it gets: any object with the right methods works, and swapping one (say, a Redis cache) doesn't touch the others. Inheritance still fits when subclasses truly are specialized versions of a base, like UI components extending a shared base, or error classes extending `Error`.
--- test
(async () => {
  assert.equal(await service.name("7"), "user-7");
  assert.equal(await service.name("7"), "user-7");
  assert.deepEqual(lines, ["cache hit 7"]);
})();
