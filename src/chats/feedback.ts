import "expo-sqlite/localStorage/install";
import { useSyncExternalStore } from "react";
import type { Message } from "@/chats/store";
import { MODEL_NAME } from "@/chats/transcript";

/**
 * Replies the user marked as bad with the thumbs-down, kept only on this device. The playground's
 * Export shares them as JSON Lines; trainer/reply_feedback.py turns them into dialogue test cases
 * and prompts for writing better replies.
 */
export type FeedbackReason = "wrong" | "nonsense" | "forgot" | "repeated" | "code" | "other";

export const REASONS: { id: FeedbackReason; label: string }[] = [
  { id: "wrong", label: "Wrong fact" },
  { id: "nonsense", label: "Made no sense" },
  { id: "forgot", label: "Forgot what I said" },
  { id: "repeated", label: "Repeated itself" },
  { id: "code", label: "Bad code" },
  { id: "other", label: "Other" },
];

export type ReplyFeedback = {
  messageId: string;
  chatId?: string;
  /** The checkpoint that wrote the reply. */
  model: string;
  at: number;
  reason?: FeedbackReason;
  /** The conversation up to and including the flagged reply, which is last. */
  thread: { role: Message["role"]; text: string }[];
};

const KEY = "scratch.chat.feedback";
const MAX_ENTRIES = 2000;

const listeners = new Set<() => void>();
let entries: ReplyFeedback[] | null = null;

export function listFeedback(): ReplyFeedback[] {
  if (!entries) {
    try {
      entries = JSON.parse(globalThis.localStorage.getItem(KEY) ?? "[]") as ReplyFeedback[];
    } catch {
      entries = [];
    }
  }
  return entries;
}

function write(next: ReplyFeedback[]) {
  entries = next.slice(-MAX_ENTRIES);
  globalThis.localStorage.setItem(KEY, JSON.stringify(entries));
  listeners.forEach((listener) => listener());
}

/** Flags a reply, or unflags it if it is already flagged. */
export function toggleFeedback(messageId: string, chatId: string | undefined, thread: Message[]) {
  if (listFeedback().some((entry) => entry.messageId === messageId)) {
    write(listFeedback().filter((entry) => entry.messageId !== messageId));
    return;
  }
  write([
    ...listFeedback(),
    {
      messageId,
      chatId,
      model: MODEL_NAME,
      at: Date.now(),
      thread: thread.map(({ role, text }) => ({ role, text })),
    },
  ]);
}

export function setReason(messageId: string, reason: FeedbackReason) {
  write(listFeedback().map((entry) => (entry.messageId === messageId ? { ...entry, reason } : entry)));
}

export function clearFeedback() {
  write([]);
}

/** One JSON object per line, oldest first. */
export function exportFeedback(): string {
  return listFeedback()
    .map((entry) => JSON.stringify(entry))
    .join("\n");
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useFeedback(messageId: string): ReplyFeedback | undefined {
  return useSyncExternalStore(
    subscribe,
    () => listFeedback().find((entry) => entry.messageId === messageId),
    () => undefined,
  );
}

export function useFeedbackCount(): number {
  return useSyncExternalStore(subscribe, () => listFeedback().length, () => listFeedback().length);
}
