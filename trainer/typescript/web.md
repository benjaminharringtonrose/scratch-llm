=== dom-query-typed
ask: How do I select DOM elements with the right types in TypeScript?
ask: querySelector returns Element | null typescript
run: no
--- answer
`querySelector` with a tag name already returns the specific element type. With a class or id selector, TypeScript can't know the type, so pass it as a type argument, and handle `null` for elements that might be missing:

```typescript
const button = document.querySelector("button");
const email = document.querySelector<HTMLInputElement>("#email");
const items = document.querySelectorAll<HTMLLIElement>(".todo-item");

if (email) {
  email.value = email.value.trim();
}

button?.addEventListener("click", () => {
  console.log(`${items.length} items`);
});

function mustFind<T extends Element>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (!element) throw new Error(`Missing element: ${selector}`);
  return element;
}

const form = mustFind<HTMLFormElement>("#signup");
```

- `querySelector("button")` is typed `HTMLButtonElement | null`, because TypeScript maps tag names to element types.
- `querySelector<HTMLInputElement>("#email")` lets you use `.value`; plain `Element` doesn't have it.
- The result can be `null`, so check it (or use `?.`). For elements the page can't work without, a helper like `mustFind` turns a missing element into a clear error right away.

The `<HTMLInputElement>` type argument is a promise you make, not a check: if `#email` is actually a `<div>`, TypeScript won't notice. Use `instanceof HTMLInputElement` when you need to be sure.

=== fetch-abort
ask: How do I cancel a fetch request in TypeScript?
ask: AbortController fetch example
--- answer
Pass an `AbortSignal` to `fetch`. Calling `abort()` on its controller cancels the request, and the `fetch` promise rejects with an `AbortError`:

```typescript
function createSearch(endpoint: string) {
  let controller: AbortController | null = null;

  return async function search(query: string): Promise<string[] | null> {
    controller?.abort();
    controller = new AbortController();
    try {
      const response = await fetch(`${endpoint}?q=${encodeURIComponent(query)}`, {
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return (await response.json()) as string[];
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") return null;
      throw error;
    }
  };
}
```

Each new search cancels the previous one, so a slow response for an old query can never overwrite the results of a newer one. A cancelled search returns `null`, which callers can ignore. For a simple time limit, use `fetch(url, { signal: AbortSignal.timeout(5000) })`, which aborts after 5 seconds. In React, abort in the `useEffect` cleanup so requests stop when the component unmounts.
--- test
const realFetch = globalThis.fetch;
globalThis.fetch = ((url: string, init?: RequestInit) =>
  new Promise<Response>((resolve, reject) => {
    const timer = setTimeout(() => resolve(new Response(JSON.stringify([String(url)]))), 30);
    init?.signal?.addEventListener("abort", () => {
      clearTimeout(timer);
      reject(new DOMException("aborted", "AbortError"));
    });
  })) as typeof fetch;
(async () => {
  const search = createSearch("https://api.example.com/search");
  const first = search("ty");
  const second = search("type");
  assert.equal(await first, null);
  assert.deepEqual(await second, ["https://api.example.com/search?q=type"]);
  globalThis.fetch = realFetch;
})();

=== url-search-params
ask: How do I build and parse URLs in TypeScript?
ask: URLSearchParams typescript add query parameters
--- answer
Use the built-in `URL` and `URLSearchParams` classes. They handle encoding for you, so spaces and special characters can't break the URL:

```typescript
function buildSearchUrl(base: string, params: Record<string, string | number | undefined>): string {
  const url = new URL(base);
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) url.searchParams.set(key, String(value));
  }
  return url.toString();
}

const searchUrl = buildSearchUrl("https://shop.example.com/search", { q: "red shoes & bags", page: 2, sort: undefined });

const parsed = new URL("https://shop.example.com/products/42?color=red&size=M&size=L#reviews");
const color = parsed.searchParams.get("color");
const sizes = parsed.searchParams.getAll("size");
const missing = parsed.searchParams.get("brand");
```

`searchUrl` is `https://shop.example.com/search?q=red+shoes+%26+bags&page=2`: the `&` in the query is encoded, so it isn't mistaken for a separator, and `undefined` values are skipped. When reading, `get` returns the first value or `null`, and `getAll` returns every value for repeated keys. The `URL` also exposes `pathname` (`/products/42`), `hostname` and `hash` (`#reviews`).
--- test
assert.equal(searchUrl, "https://shop.example.com/search?q=red+shoes+%26+bags&page=2");
assert.equal(color, "red");
assert.deepEqual(sizes, ["M", "L"]);
assert.equal(missing, null);
assert.equal(parsed.pathname, "/products/42");
assert.equal(parsed.hash, "#reviews");

=== websocket-client
ask: How do I use a WebSocket in TypeScript?
ask: typed websocket messages typescript
run: no
--- answer
Create a `WebSocket`, listen for messages, and describe the messages with a discriminated union so each kind is typed:

```typescript
type ServerMessage =
  | { type: "chat"; from: string; text: string }
  | { type: "joined"; user: string }
  | { type: "error"; message: string };

type ClientMessage = { type: "say"; text: string };

function connect(url: string, onMessage: (message: ServerMessage) => void) {
  const socket = new WebSocket(url);

  socket.addEventListener("message", (event) => {
    try {
      onMessage(JSON.parse(String(event.data)) as ServerMessage);
    } catch {
      console.warn("Ignoring a message that isn't JSON");
    }
  });

  socket.addEventListener("close", (event) => {
    console.log(`Closed with code ${event.code}`);
  });

  return {
    send(message: ClientMessage) {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
    },
    close: () => socket.close(),
  };
}

const chat = connect("wss://chat.example.com", (message) => {
  switch (message.type) {
    case "chat":
      console.log(`${message.from}: ${message.text}`);
      break;
    case "joined":
      console.log(`${message.user} joined`);
      break;
    case "error":
      console.error(message.message);
      break;
  }
});
```

WebSocket messages arrive as strings, so they're parsed and cast to `ServerMessage`; in the `switch`, TypeScript narrows each case to the right fields. `send` checks `readyState`, because sending before the connection opens (or after it closes) throws. Real apps also reconnect after unexpected closes, waiting a little longer after each failure.

=== event-delegation
ask: How do I handle clicks on many list items without adding a listener to each one?
ask: event delegation typescript
run: no
--- answer
Add one listener to the parent and find which item was clicked with `closest`. This is called event delegation, and it also works for items added later:

```typescript
const list = document.querySelector<HTMLUListElement>("#todos")!;

list.addEventListener("click", (event) => {
  const target = event.target as HTMLElement;
  const deleteButton = target.closest<HTMLButtonElement>("button.delete");
  if (deleteButton) {
    deleteButton.closest("li")?.remove();
    return;
  }
  const item = target.closest<HTMLLIElement>("li");
  if (item && list.contains(item)) {
    item.classList.toggle("done");
  }
});

function addTodo(text: string) {
  const item = document.createElement("li");
  item.textContent = text;
  const button = document.createElement("button");
  button.className = "delete";
  button.textContent = "×";
  item.append(button);
  list.append(item);
}
```

Clicks bubble up from the clicked element through its ancestors, so the list sees every click inside it. `closest` walks up from the clicked element to the nearest match, which handles clicks on text or icons inside an item. Setting `textContent` (not `innerHTML`) for user-provided text avoids HTML injection.

=== clipboard-copy
ask: How do I copy text to the clipboard in TypeScript?
ask: copy to clipboard button typescript
run: no
--- answer
Use `navigator.clipboard.writeText`. It returns a promise, and it can fail (for example when the page isn't focused or isn't served over HTTPS), so handle the error:

```typescript
async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

const copyButton = document.querySelector<HTMLButtonElement>("#copy");

copyButton?.addEventListener("click", async () => {
  const ok = await copyText("npm install typescript");
  copyButton.textContent = ok ? "Copied!" : "Copy failed";
  setTimeout(() => (copyButton.textContent = "Copy"), 1500);
});
```

Call it from a user action such as a click, since browsers block clipboard access otherwise. Showing "Copied!" briefly tells the user it worked. In React Native, use a library such as `expo-clipboard` (`await Clipboard.setStringAsync(text)`).
