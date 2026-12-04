=== react-context
ask: How do I use React context with TypeScript?
ask: typed createContext and useContext
run: no
--- answer
Create the context with a type, wrap part of the app in its provider, and read it with a small hook that fails clearly when the provider is missing:

```tsx
import { createContext, useContext, useState, type ReactNode } from "react";

type Theme = "light" | "dark";

interface ThemeContextValue {
  theme: Theme;
  toggle: () => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<Theme>("light");
  const toggle = () => setTheme((t) => (t === "light" ? "dark" : "light"));
  return <ThemeContext.Provider value={{ theme, toggle }}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeContextValue {
  const value = useContext(ThemeContext);
  if (!value) throw new Error("useTheme must be used inside a ThemeProvider");
  return value;
}

function ThemeButton() {
  const { theme, toggle } = useTheme();
  return <button onClick={toggle}>Switch from {theme}</button>;
}
```

Starting the context at `null` and checking it in `useTheme` means components get a `ThemeContextValue` (never `null`), and forgetting the provider gives a clear error instead of a confusing crash. Components call `useTheme()` instead of `useContext(ThemeContext)` directly, so the context object itself can stay private to the file.
--- test
const app = (
  <ThemeProvider>
    <ThemeButton />
  </ThemeProvider>
);

=== react-controlled-form
ask: How do I make a form with inputs in React and TypeScript?
ask: controlled input react typescript onChange type
run: no
--- answer
Keep the form's values in state, and update them from each input's `onChange`. One handler can serve every field by using the input's `name`:

```tsx
import { useState, type ChangeEvent, type FormEvent } from "react";

interface SignupForm {
  email: string;
  password: string;
  newsletter: boolean;
}

export function Signup({ onSubmit }: { onSubmit: (form: SignupForm) => void }) {
  const [form, setForm] = useState<SignupForm>({ email: "", password: "", newsletter: false });
  const [error, setError] = useState("");

  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    const { name, type, value, checked } = event.target;
    setForm((current) => ({ ...current, [name]: type === "checkbox" ? checked : value }));
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (form.password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    setError("");
    onSubmit(form);
  }

  return (
    <form onSubmit={handleSubmit}>
      <input name="email" type="email" value={form.email} onChange={handleChange} />
      <input name="password" type="password" value={form.password} onChange={handleChange} />
      <label>
        <input name="newsletter" type="checkbox" checked={form.newsletter} onChange={handleChange} />
        Send me news
      </label>
      {error && <p role="alert">{error}</p>}
      <button type="submit">Sign up</button>
    </form>
  );
}
```

`ChangeEvent<HTMLInputElement>` gives `event.target` the input's properties, and `FormEvent<HTMLFormElement>` types the submit event. `event.preventDefault()` stops the browser from reloading the page. Checkboxes report `checked` rather than `value`, which is why the handler looks at `type`. For big forms with lots of validation, a library such as React Hook Form saves boilerplate.
--- test
const form = <Signup onSubmit={(f) => console.log(f.email)} />;

=== react-usememo-usecallback
ask: When should I use useMemo and useCallback?
ask: useMemo vs useCallback typescript
run: no
--- answer
Both keep a value between renders so it isn't recreated every time. `useMemo` remembers the **result** of a calculation; `useCallback` remembers a **function**:

```tsx
import { memo, useCallback, useMemo, useState } from "react";

interface Product {
  id: number;
  name: string;
  price: number;
}

const ProductRow = memo(function ProductRow({ product, onAdd }: { product: Product; onAdd: (id: number) => void }) {
  return (
    <li>
      {product.name} <button onClick={() => onAdd(product.id)}>Add</button>
    </li>
  );
});

export function ProductList({ products }: { products: Product[] }) {
  const [query, setQuery] = useState("");
  const [cart, setCart] = useState<number[]>([]);

  const visible = useMemo(
    () => products.filter((p) => p.name.toLowerCase().includes(query.toLowerCase())),
    [products, query],
  );

  const addToCart = useCallback((id: number) => setCart((c) => [...c, id]), []);

  return (
    <div>
      <input value={query} onChange={(e) => setQuery(e.target.value)} />
      <p>{cart.length} in cart</p>
      <ul>
        {visible.map((p) => (
          <ProductRow key={p.id} product={p} onAdd={addToCart} />
        ))}
      </ul>
    </div>
  );
}
```

- `visible` is only recomputed when `products` or `query` change, not when the cart changes.
- `addToCart` is the same function on every render, so the `memo`-wrapped `ProductRow` can skip re-rendering when its props haven't changed. Without `useCallback`, a new function each render would defeat `memo`.

Use them when a calculation is actually expensive, or when a value is passed to a memoized child or used in another hook's dependency list. For cheap calculations, plain code is simpler and just as fast. (The React Compiler, where it's enabled, adds this memoization automatically.)
--- test
const list = <ProductList products={[{ id: 1, name: "Lamp", price: 30 }]} />;

=== react-useeffect-cleanup
ask: How do I clean up a timer or subscription in useEffect?
ask: useEffect cleanup function typescript setInterval
run: no
--- answer
Return a function from the effect. React calls it before running the effect again and when the component unmounts:

```tsx
import { useEffect, useState } from "react";

export function Clock({ intervalMs = 1000 }: { intervalMs?: number }) {
  const [now, setNow] = useState(() => new Date());

  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), intervalMs);
    return () => clearInterval(id);
  }, [intervalMs]);

  return <time>{now.toLocaleTimeString()}</time>;
}

export function useWindowWidth(): number {
  const [width, setWidth] = useState(() => window.innerWidth);

  useEffect(() => {
    const onResize = () => setWidth(window.innerWidth);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  return width;
}
```

Without the cleanup, every time `intervalMs` changed (or the component remounted) another interval would start, and the old ones would keep running and updating state for a component that's gone. The same goes for event listeners, WebSocket connections and subscriptions: whatever the effect starts, the cleanup stops. Note `removeEventListener` must get the very same function that was added, which is why `onResize` is a named variable.
--- test
const clock = <Clock intervalMs={500} />;

=== react-list-keys
ask: Why does React need a key on list items?
ask: Each child in a list should have a unique "key" prop warning
run: no
--- answer
React uses `key` to match the items in a list from one render to the next. With a stable key, it knows which item is which when items are added, removed or reordered, so it updates only what changed and keeps each item's state (like the text typed into its input) with the right item.

```tsx
interface Message {
  id: string;
  author: string;
  text: string;
}

export function MessageList({ messages }: { messages: Message[] }) {
  return (
    <ul>
      {messages.map((message) => (
        <li key={message.id}>
          <strong>{message.author}</strong>: {message.text}
        </li>
      ))}
    </ul>
  );
}
```

Use an id from your data, as here. Avoid the array index as a key when the list can change order or have items inserted or removed: the index stays with the position, not the item, so state and focus end up attached to the wrong item. The index is fine for a static list that never changes. Keys only need to be unique among siblings, not across the whole app, and they go on the outermost element returned from `map`.
--- test
const messages = <MessageList messages={[{ id: "m1", author: "Ana", text: "Hi" }]} />;

=== rn-flatlist
ask: How do I show a long list in React Native with TypeScript?
ask: FlatList typescript renderItem example
run: no
--- answer
Use `FlatList`. It only renders the rows near the screen, so it stays fast with thousands of items, unlike mapping over an array inside a `ScrollView`:

```tsx
import { FlatList, StyleSheet, Text, View, type ListRenderItem } from "react-native";

interface Contact {
  id: string;
  name: string;
  phone: string;
}

const renderContact: ListRenderItem<Contact> = ({ item }) => (
  <View style={styles.row}>
    <Text style={styles.name}>{item.name}</Text>
    <Text style={styles.phone}>{item.phone}</Text>
  </View>
);

export function ContactList({ contacts, onRefresh, refreshing }: {
  contacts: Contact[];
  onRefresh: () => void;
  refreshing: boolean;
}) {
  return (
    <FlatList
      data={contacts}
      keyExtractor={(contact) => contact.id}
      renderItem={renderContact}
      ItemSeparatorComponent={() => <View style={styles.separator} />}
      ListEmptyComponent={<Text style={styles.empty}>No contacts yet</Text>}
      onRefresh={onRefresh}
      refreshing={refreshing}
    />
  );
}

const styles = StyleSheet.create({
  row: { paddingHorizontal: 16, paddingVertical: 12 },
  name: { fontSize: 16, fontWeight: "600" },
  phone: { color: "#666", marginTop: 2 },
  separator: { height: StyleSheet.hairlineWidth, backgroundColor: "#ddd" },
  empty: { textAlign: "center", marginTop: 32, color: "#999" },
});
```

`FlatList` infers the item type from `data`, so `item` in `renderItem` is a `Contact`. `keyExtractor` plays the same role as `key` in a web list. Passing `onRefresh` and `refreshing` adds pull-to-refresh. Defining `renderContact` outside the component avoids creating a new function on every render.
--- test
const contacts = <ContactList contacts={[{ id: "1", name: "Ana", phone: "555-0100" }]} onRefresh={() => {}} refreshing={false} />;

=== rn-textinput-keyboard
ask: How do I make a text input in React Native that doesn't get covered by the keyboard?
ask: React Native TextInput with a send button typescript
run: no
--- answer
Use a controlled `TextInput`, and wrap the screen in `KeyboardAvoidingView` so the input moves up when the keyboard opens:

```tsx
import { useState } from "react";
import { KeyboardAvoidingView, Platform, Pressable, StyleSheet, Text, TextInput, View } from "react-native";

export function Composer({ onSend }: { onSend: (text: string) => void }) {
  const [text, setText] = useState("");
  const canSend = text.trim().length > 0;

  function send() {
    if (!canSend) return;
    onSend(text.trim());
    setText("");
  }

  return (
    <KeyboardAvoidingView behavior={Platform.OS === "ios" ? "padding" : undefined} style={styles.screen}>
      <View style={styles.bar}>
        <TextInput
          style={styles.input}
          value={text}
          onChangeText={setText}
          placeholder="Message"
          returnKeyType="send"
          onSubmitEditing={send}
          multiline
        />
        <Pressable onPress={send} disabled={!canSend} style={[styles.button, !canSend && styles.disabled]}>
          <Text style={styles.buttonText}>Send</Text>
        </Pressable>
      </View>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, justifyContent: "flex-end" },
  bar: { flexDirection: "row", alignItems: "flex-end", gap: 8, padding: 8 },
  input: { flex: 1, maxHeight: 120, borderWidth: 1, borderColor: "#ccc", borderRadius: 18, paddingHorizontal: 14, paddingVertical: 8 },
  button: { backgroundColor: "#2f6feb", borderRadius: 18, paddingHorizontal: 16, paddingVertical: 10 },
  disabled: { opacity: 0.4 },
  buttonText: { color: "white", fontWeight: "600" },
});
```

`onChangeText` gives you the new text directly (no event object, unlike the web). On iOS, `behavior="padding"` pushes the content up by the keyboard's height; Android usually resizes the window itself, so no behavior is needed there. The Send button is disabled for empty or whitespace-only text, and the input is cleared after sending.
--- test
const composer = <Composer onSend={(t) => console.log(t)} />;

=== react-error-boundary
ask: How do I catch rendering errors in React with TypeScript?
ask: error boundary typescript class component
run: no
--- answer
An error boundary is a class component that catches errors thrown while rendering its children and shows a fallback instead of a blank screen. There's no hook for this yet, so it has to be a class:

```tsx
import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  fallback: (error: Error, reset: () => void) => ReactNode;
  children: ReactNode;
}

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Render failed:", error, info.componentStack);
  }

  reset = () => this.setState({ error: null });

  render() {
    if (this.state.error) return this.props.fallback(this.state.error, this.reset);
    return this.props.children;
  }
}

function Profile(): ReactNode {
  throw new Error("profile failed to load");
}

const page = (
  <ErrorBoundary fallback={(error, reset) => <button onClick={reset}>{error.message}. Try again</button>}>
    <Profile />
  </ErrorBoundary>
);
```

`getDerivedStateFromError` switches to the fallback, and `componentDidCatch` is the place to log or report the error. `reset` clears it so the children render again. Error boundaries catch errors during rendering only, not in event handlers or async code; handle those with `try`/`catch` as usual. Place them around independent parts of the page so one failing widget doesn't take down everything.
--- test
const shown = page;
