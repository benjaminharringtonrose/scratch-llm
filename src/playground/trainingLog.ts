import "expo-sqlite/localStorage/install";
import { useSyncExternalStore } from "react";
import { getSettings } from "@/playground/settings";
import type { RunLanguage, RunStatus } from "@/playground/sandbox";

/**
 * Code from the model that failed its check, and the working version when one turned up: a retry
 * that ran, or the user's own fix in the playground. Kept only on this device; the playground's
 * Export button shares it as JSON Lines for the trainer (trainer/feedback.py turns it into
 * fine-tuning conversations). Nothing is recorded while the setting is off.
 */
export type TrainingRecord = {
  kind: "chat-failure" | "retry-fix" | "playground-fix";
  at: number;
  /** The user's message the model was answering. */
  prompt?: string;
  language: RunLanguage;
  /** The model's reply, and the code in it that failed. */
  reply?: string;
  code: string;
  status: RunStatus;
  problem?: string;
  /** For a fix: the reply whose code ran (retry-fix), or the edited code that ran (playground-fix). */
  fixedReply?: string;
  fixedCode?: string;
};

const KEY = "scratch.playground.trainingLog";
const MAX_RECORDS = 1000;

const listeners = new Set<() => void>();
let records: TrainingRecord[] | null = null;

export function listRecords(): TrainingRecord[] {
  if (!records) {
    try {
      records = JSON.parse(globalThis.localStorage.getItem(KEY) ?? "[]") as TrainingRecord[];
    } catch {
      records = [];
    }
  }
  return records;
}

function write(next: TrainingRecord[]) {
  records = next.slice(-MAX_RECORDS);
  globalThis.localStorage.setItem(KEY, JSON.stringify(records));
  listeners.forEach((listener) => listener());
}

export function record(entry: Omit<TrainingRecord, "at">) {
  if (!getSettings().collectFailures) return;
  const last = listRecords().at(-1);
  // The same failure reported twice (a badge and the chat's own check, say) is one record.
  if (last && last.kind === entry.kind && last.code === entry.code && last.fixedCode === entry.fixedCode) return;
  write([...listRecords(), { ...entry, at: Date.now() }]);
}

export function clearRecords() {
  write([]);
}

/** One JSON object per line, oldest first. */
export function exportRecords(): string {
  return listRecords()
    .map((entry) => JSON.stringify(entry))
    .join("\n");
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useRecordCount(): number {
  return useSyncExternalStore(subscribe, () => listRecords().length, () => listRecords().length);
}
