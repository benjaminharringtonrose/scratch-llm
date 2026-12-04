=== react-props
ask: How do I type props for a React component in TypeScript?
ask: react component props typescript
ask: Write a typed Button component in React with TypeScript.
run: no
--- answer
Describe the props with an interface (or a type) and annotate the function's parameter with it:

```tsx
import type { ReactNode } from "react";

interface ButtonProps {
  label: string;
  onPress: () => void;
  variant?: "primary" | "secondary";
  disabled?: boolean;
  icon?: ReactNode;
}

export function Button({ label, onPress, variant = "primary", disabled = false, icon }: ButtonProps) {
  return (
    <button className={`button ${variant}`} onClick={onPress} disabled={disabled}>
      {icon}
      {label}
    </button>
  );
}
```

Optional props get a `?` and usually a default in the destructuring, like `variant = "primary"`. A union such as `"primary" | "secondary"` means a typo like `variant="primay"` is a compile error. `ReactNode` is the type for anything React can render: elements, strings, numbers, `null`.

There's no need for `React.FC`; a plain function with typed props is the usual style now, and its return type is inferred.
--- test
const element = <Button label="Save" onPress={() => {}} />;
// @ts-expect-error: not a variant
const wrong = <Button label="x" onPress={() => {}} variant="primay" />;

=== react-usestate
ask: How do I use useState with TypeScript?
ask: useState type typescript react
ask: How do I type state that starts as null in React?
run: no
--- answer
`useState` infers the type from the initial value, so simple cases need no annotation. When the initial value doesn't show the full type, like `null` that will later hold an object, pass the type explicitly:

```tsx
import { useState } from "react";

interface User {
  id: number;
  name: string;
}

export function Profile() {
  const [count, setCount] = useState(0);
  const [user, setUser] = useState<User | null>(null);
  const [tags, setTags] = useState<string[]>([]);

  return (
    <div>
      <button onClick={() => setCount((c) => c + 1)}>Clicked {count} times</button>
      <button onClick={() => setUser({ id: 1, name: "Ana" })}>Log in</button>
      <button onClick={() => setTags((current) => [...current, "new"])}>Add tag</button>
      <p>{user ? `Hello, ${user.name}` : "Not logged in"}</p>
      <p>{tags.join(", ")}</p>
    </div>
  );
}
```

- `useState(0)` is a `number` state, inferred.
- `useState<User | null>(null)` says it can hold a user later; without the type, TypeScript would infer `null` and refuse `setUser({...})`.
- `useState<string[]>([])` matters too: an empty array alone would be inferred as `never[]`.

Use the callback form, `setCount((c) => c + 1)`, when the new state depends on the old one, so quick repeated updates don't read a stale value.
--- test
const profile = <Profile />;

=== react-useeffect-fetch
ask: How do I fetch data in a React component with TypeScript?
ask: useEffect fetch typescript example
ask: My useEffect fetch sets state after the component unmounts. How do I fix it?
run: no
--- answer
Fetch inside `useEffect`, keep loading and error state, and cancel the request when the component unmounts or the id changes:

```tsx
import { useEffect, useState } from "react";

interface Post {
  id: number;
  title: string;
}

export function PostView({ postId }: { postId: number }) {
  const [post, setPost] = useState<Post | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setPost(null);
    setError(null);
    fetch(`https://api.example.com/posts/${postId}`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json() as Promise<Post>;
      })
      .then(setPost)
      .catch((e: unknown) => {
        if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "Failed to load");
      });
    return () => controller.abort();
  }, [postId]);

  if (error) return <p>Error: {error}</p>;
  if (!post) return <p>Loading…</p>;
  return <h1>{post.title}</h1>;
}
```

The function returned from the effect is its cleanup. React calls it before the effect runs again (when `postId` changes) and when the component unmounts. Aborting there stops a slow, outdated response from overwriting newer data, and the `aborted` check skips the error that aborting causes. Listing `postId` in the dependency array makes the effect refetch when it changes.

For bigger apps, a data library like TanStack Query handles caching, retries and this cleanup for you.
--- test
const view = <PostView postId={1} />;

=== react-custom-hook
ask: How do I write a custom hook in TypeScript?
ask: Write a useToggle hook in TypeScript.
ask: custom react hook typescript example
run: no
--- answer
A custom hook is a function whose name starts with `use` and that calls other hooks. Type its parameters and what it returns:

```tsx
import { useCallback, useState } from "react";

export function useToggle(initial = false): [boolean, () => void, (value: boolean) => void] {
  const [on, setOn] = useState(initial);
  const toggle = useCallback(() => setOn((value) => !value), []);
  return [on, toggle, setOn];
}

export function useCounter(start = 0, step = 1) {
  const [count, setCount] = useState(start);
  const increment = useCallback(() => setCount((c) => c + step), [step]);
  const reset = useCallback(() => setCount(start), [start]);
  return { count, increment, reset };
}

export function Settings() {
  const [darkMode, toggleDarkMode] = useToggle();
  const { count, increment } = useCounter(0, 5);
  return (
    <div>
      <button onClick={toggleDarkMode}>{darkMode ? "Dark" : "Light"}</button>
      <button onClick={increment}>{count}</button>
    </div>
  );
}
```

Return a tuple when callers will usually rename the values (like `useState`), and give it an explicit tuple type; otherwise TypeScript infers an array of a union and destructuring loses the types. Return an object, like `useCounter` does, when there are several values with meaningful names. `useCallback` keeps the functions the same between renders, so components that receive them as props don't re-render needlessly.
--- test
const settings = <Settings />;

=== react-events
ask: How do I type event handlers in React with TypeScript?
ask: onChange event type typescript react input
ask: what is the type of e in onChange in react typescript
run: no
--- answer
React has an event type for each kind of event, generic over the element. The common ones:

```tsx
import { useState, type ChangeEvent, type FormEvent, type MouseEvent } from "react";

export function SignupForm({ onSubmit }: { onSubmit: (email: string) => void }) {
  const [email, setEmail] = useState("");

  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    setEmail(event.target.value);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onSubmit(email);
  }

  function handleClear(event: MouseEvent<HTMLButtonElement>) {
    event.stopPropagation();
    setEmail("");
  }

  return (
    <form onSubmit={handleSubmit}>
      <input value={email} onChange={handleChange} />
      <button type="button" onClick={handleClear}>Clear</button>
      <button type="submit">Sign up</button>
    </form>
  );
}
```

- `ChangeEvent<HTMLInputElement>` for inputs (`HTMLTextAreaElement` and `HTMLSelectElement` for the others); `event.target.value` is then a `string`.
- `FormEvent<HTMLFormElement>` for form submits.
- `MouseEvent<HTMLButtonElement>` for clicks. Import it from `react`, not the DOM's own `MouseEvent`.

If you write the handler inline, `onChange={(e) => setEmail(e.target.value)}`, TypeScript infers the event type for you. You only need the names when the handler is a separate function.
--- test
const form = <SignupForm onSubmit={() => {}} />;

=== react-children
ask: How do I type children in a React component?
ask: react children prop typescript
run: no
--- answer
Use `ReactNode` for the `children` prop, or wrap your props in `PropsWithChildren`:

```tsx
import type { PropsWithChildren, ReactNode } from "react";

interface CardProps {
  title: string;
  children: ReactNode;
}

export function Card({ title, children }: CardProps) {
  return (
    <section className="card">
      <h2>{title}</h2>
      {children}
    </section>
  );
}

export function Panel({ children }: PropsWithChildren<{ padded?: boolean }>) {
  return <div className="panel">{children}</div>;
}

export function Page() {
  return (
    <Card title="Welcome">
      <p>Anything renderable can go here.</p>
      <Panel>Including other components</Panel>
    </Card>
  );
}
```

`ReactNode` covers elements, strings, numbers, arrays of those, `null` and `undefined`. Writing `children: ReactNode` makes children required; `PropsWithChildren` adds them as optional. Use `ReactElement` instead only if you need exactly one element, for example to clone it.
--- test
const page = <Page />;
// @ts-expect-error: Card needs children
const empty = <Card title="x" />;

=== react-generic-list
ask: How do I make a generic component in React with TypeScript?
ask: generic list component typescript react
run: no
--- answer
Components can be generic like functions. A list that renders any kind of item, with the item type inferred from the data:

```tsx
import type { Key, ReactNode } from "react";

interface ListProps<T> {
  items: T[];
  keyOf: (item: T) => Key;
  render: (item: T) => ReactNode;
  empty?: ReactNode;
}

export function List<T>({ items, keyOf, render, empty = "Nothing here" }: ListProps<T>) {
  if (items.length === 0) return <p>{empty}</p>;
  return (
    <ul>
      {items.map((item) => (
        <li key={keyOf(item)}>{render(item)}</li>
      ))}
    </ul>
  );
}

interface Book {
  isbn: string;
  title: string;
}

export function Books({ books }: { books: Book[] }) {
  return <List items={books} keyOf={(book) => book.isbn} render={(book) => <em>{book.title}</em>} />;
}
```

Because `T` is inferred from `items`, `book` in `keyOf` and `render` is a `Book` with no annotation needed, and `book.price` would be an error. In a `.tsx` file, an arrow function needs `<T,>` instead of `<T>` so it isn't read as a JSX tag; a `function` declaration avoids that.
--- test
const books = <Books books={[{ isbn: "1", title: "Dune" }]} />;

=== react-usereducer
ask: How do I use useReducer with TypeScript?
ask: useReducer typescript actions example
run: no
--- answer
Type the state and the actions, with actions as a discriminated union so each one carries the right payload:

```tsx
import { useReducer } from "react";

interface CartItem {
  id: string;
  price: number;
  quantity: number;
}

type CartAction =
  | { type: "add"; item: Omit<CartItem, "quantity"> }
  | { type: "remove"; id: string }
  | { type: "clear" };

function cartReducer(items: CartItem[], action: CartAction): CartItem[] {
  switch (action.type) {
    case "add": {
      const existing = items.find((i) => i.id === action.item.id);
      if (existing) {
        return items.map((i) => (i.id === action.item.id ? { ...i, quantity: i.quantity + 1 } : i));
      }
      return [...items, { ...action.item, quantity: 1 }];
    }
    case "remove":
      return items.filter((i) => i.id !== action.id);
    case "clear":
      return [];
  }
}

export function Cart() {
  const [items, dispatch] = useReducer(cartReducer, []);
  const total = items.reduce((sum, i) => sum + i.price * i.quantity, 0);
  return (
    <div>
      <button onClick={() => dispatch({ type: "add", item: { id: "pen", price: 2 } })}>Add pen</button>
      <button onClick={() => dispatch({ type: "clear" })}>Clear</button>
      <p>Total: ${total.toFixed(2)}</p>
    </div>
  );
}
```

Inside each `case`, TypeScript narrows `action`, so `action.item` only exists for `"add"` and `action.id` only for `"remove"`. Dispatching `{ type: "remove" }` without an `id` is a compile error. The reducer is a plain function, so you can test it without rendering anything.
--- test
const cart = <Cart />;
const added = cartReducer([], { type: "add", item: { id: "a", price: 3 } });
const twice = cartReducer(added, { type: "add", item: { id: "a", price: 3 } });
// @ts-expect-error: remove needs an id
cartReducer(twice, { type: "remove" });

=== react-useref
ask: How do I type useRef in React with TypeScript?
ask: useRef null typescript input focus
run: no
--- answer
For a ref to a DOM element, pass the element type and start with `null`. For a value you keep between renders (like a timer id), pass its type and an initial value:

```tsx
import { useEffect, useRef } from "react";

export function SearchBox() {
  const inputRef = useRef<HTMLInputElement>(null);
  const renders = useRef(0);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  renders.current += 1;

  return <input ref={inputRef} placeholder={`Rendered ${renders.current} times`} />;
}
```

`inputRef.current` is `HTMLInputElement | null`, because the element doesn't exist until React attaches it, so use `?.` to read it. `renders` holds a number; changing `.current` doesn't cause a re-render, which is what makes refs good for values that shouldn't trigger one.
--- test
const box = <SearchBox />;

=== react-native-component
ask: How do I write a React Native component in TypeScript?
ask: typed React Native component with StyleSheet
run: no
--- answer
React Native components are typed the same way as React ones. Props get an interface, and `StyleSheet.create` checks your style properties:

```tsx
import { Pressable, StyleSheet, Text, View } from "react-native";

interface TodoRowProps {
  title: string;
  done: boolean;
  onToggle: () => void;
}

export function TodoRow({ title, done, onToggle }: TodoRowProps) {
  return (
    <Pressable onPress={onToggle} style={({ pressed }) => [styles.row, pressed && styles.pressed]}>
      <View style={[styles.box, done && styles.boxDone]} />
      <Text style={[styles.title, done && styles.titleDone]}>{title}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  row: { flexDirection: "row", alignItems: "center", gap: 12, padding: 12 },
  pressed: { opacity: 0.6 },
  box: { width: 20, height: 20, borderRadius: 4, borderWidth: 2, borderColor: "#888" },
  boxDone: { backgroundColor: "#4caf50", borderColor: "#4caf50" },
  title: { fontSize: 16 },
  titleDone: { textDecorationLine: "line-through", color: "#888" },
});
```

A misspelled style such as `flexDirection: "rows"` is a compile error. A style array can include `false`, so `done && styles.boxDone` is a tidy way to add a style conditionally. `Pressable`'s `style` can be a function of its state, which gives the pressed feedback.
--- test
const row = <TodoRow title="Buy milk" done={false} onToggle={() => {}} />;
