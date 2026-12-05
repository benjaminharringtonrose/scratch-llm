import "expo-sqlite/localStorage/install";
import { useSyncExternalStore } from "react";
import type { RunLanguage, RunStatus } from "@/playground/sandbox";

/** Where a snippet came from, when it was opened from a chat reply. */
export type SnippetOrigin = {
  chatId?: string;
  /** The user's message the reply answered. */
  prompt?: string;
  /** The code as the model wrote it, and how its check went. */
  code: string;
  status?: RunStatus;
  problem?: string;
};

export type Snippet = {
  id: string;
  title: string;
  language: RunLanguage;
  code: string;
  updatedAt: number;
  origin?: SnippetOrigin;
};

const KEY = "scratch.playground.snippets";
const MAX_SNIPPETS = 50;

const listeners = new Set<() => void>();
let snippets: Snippet[] | null = null;

/** Newest first. Returns the same array until something changes, as `useSyncExternalStore` requires. */
export function listSnippets(): Snippet[] {
  if (!snippets) {
    try {
      snippets = JSON.parse(globalThis.localStorage.getItem(KEY) ?? "[]") as Snippet[];
    } catch {
      snippets = [];
    }
  }
  return snippets;
}

function write(next: Snippet[]) {
  snippets = next.slice(0, MAX_SNIPPETS);
  globalThis.localStorage.setItem(KEY, JSON.stringify(snippets));
  listeners.forEach((listener) => listener());
}

/** A name for the list: the first function, class, or variable the code declares, else its first line. */
export function titleFor(code: string): string {
  const declared = /\b(?:function\*?|class|interface|type|const|let|var)\s+([A-Za-z_$][\w$]*)/.exec(code);
  if (declared) return declared[1];
  const line = code.split("\n").find((l) => l.trim())?.trim() ?? "";
  return line ? (line.length > 24 ? `${line.slice(0, 23)}…` : line) : "Untitled";
}

export function newSnippet(code: string, language: RunLanguage, origin?: SnippetOrigin): Snippet {
  // Opening the same reply twice opens the snippet it already made, as does opening code that a
  // snippet already holds word for word.
  const existing = listSnippets().find(
    (s) =>
      (origin && s.origin?.code === origin.code && s.origin.chatId === origin.chatId) ||
      (s.code === code && s.language === language),
  );
  if (existing) return existing;
  const snippet: Snippet = {
    id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`,
    title: titleFor(code),
    language,
    code,
    updatedAt: Date.now(),
    origin,
  };
  write([snippet, ...listSnippets()]);
  return snippet;
}

export function saveSnippet(id: string, change: Partial<Pick<Snippet, "code" | "language">>) {
  const list = listSnippets();
  const snippet = list.find((s) => s.id === id);
  if (!snippet) return;
  const updated = { ...snippet, ...change, updatedAt: Date.now() };
  updated.title = titleFor(updated.code);
  // Edited in place: moving it to the front while typing would make the list jump.
  write(list.map((s) => (s.id === id ? updated : s)));
}

export function deleteSnippet(id: string) {
  write(listSnippets().filter((s) => s.id !== id));
}

const ACTIVE_KEY = "scratch.playground.active";
let activeId: string | null | undefined;
let runRequest: string | null = null;
/** Counts run requests, so opening the snippet that's already showing still runs it (the editor is keyed by it). */
let runCount = 0;

/** The snippet the playground shows: the one last opened, if it still exists. */
export function activeSnippetId(): string | null {
  if (activeId === undefined) activeId = globalThis.localStorage.getItem(ACTIVE_KEY);
  return activeId;
}

/** Shows a snippet in the playground; `run` runs it as soon as the editor opens it. */
export function setActiveSnippet(id: string, options: { run?: boolean } = {}) {
  activeId = id;
  runRequest = options.run ? id : null;
  if (options.run) runCount += 1;
  globalThis.localStorage.setItem(ACTIVE_KEY, id);
  listeners.forEach((listener) => listener());
}

/** True once, for the snippet `setActiveSnippet` was asked to run. */
export function takeRunRequest(id: string): boolean {
  if (runRequest !== id) return false;
  runRequest = null;
  return true;
}

export function useActiveSnippetId(): string | null {
  return useSyncExternalStore(subscribe, activeSnippetId, activeSnippetId);
}

export function useRunCount(): number {
  return useSyncExternalStore(subscribe, () => runCount, () => runCount);
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useSnippets(): Snippet[] {
  return useSyncExternalStore(subscribe, listSnippets, listSnippets);
}
