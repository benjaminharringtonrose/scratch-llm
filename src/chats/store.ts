import "expo-sqlite/localStorage/install";
import { useSyncExternalStore } from "react";

/**
 * `synthetic` marks app-written placeholder text the model must not see as its own reply. `status`
 * is a note shown under a reply while the app works on it ("Checking the code…"); it isn't saved.
 */
export type Message = {
  id: string;
  role: "user" | "bot";
  text: string;
  synthetic?: boolean;
  status?: string;
};

export type ChatSummary = {
  id: string;
  title: string;
  updatedAt: number;
};

const INDEX_KEY = "scratch.chats";
const chatKey = (id: string) => `scratch.chat.${id}`;
const TITLE_LENGTH = 40;

const listeners = new Set<() => void>();
let index: ChatSummary[] | null = null;

function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = globalThis.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch (error) {
    console.error(error);
    return fallback;
  }
}

function writeIndex(next: ChatSummary[]) {
  index = next;
  globalThis.localStorage.setItem(INDEX_KEY, JSON.stringify(next));
  listeners.forEach((listener) => listener());
}

/** Newest first. Returns the same array until something changes, as `useSyncExternalStore` requires. */
export function listChats(): ChatSummary[] {
  index ??= readJson<ChatSummary[]>(INDEX_KEY, []);
  return index;
}

export function loadChat(id: string): Message[] {
  return readJson<Message[]>(chatKey(id), []);
}

export function newChatId(): string {
  return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
}

function titleFor(messages: Message[]): string {
  const first = messages.find((message) => message.role === "user")?.text ?? "";
  const line = first.replace(/\s+/g, " ").trim();
  return line.length > TITLE_LENGTH ? `${line.slice(0, TITLE_LENGTH - 1).trimEnd()}…` : line || "New chat";
}

/** Empty bot bubbles (a reply stopped before its first word) are not saved. */
export function saveChat(id: string, messages: Message[]) {
  const kept = messages.filter((message) => message.text.trim()).map(({ status: _status, ...message }) => message);
  if (kept.length === 0) return;
  globalThis.localStorage.setItem(chatKey(id), JSON.stringify(kept));
  const existing = listChats().find((chat) => chat.id === id);
  const summary: ChatSummary = {
    id,
    title: existing?.title ?? titleFor(kept),
    updatedAt: Date.now(),
  };
  writeIndex([summary, ...listChats().filter((chat) => chat.id !== id)]);
}

export function deleteChat(id: string) {
  globalThis.localStorage.removeItem(chatKey(id));
  writeIndex(listChats().filter((chat) => chat.id !== id));
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useChatList(): ChatSummary[] {
  return useSyncExternalStore(subscribe, listChats, listChats);
}
