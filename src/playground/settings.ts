import "expo-sqlite/localStorage/install";
import { useSyncExternalStore } from "react";

export type PlaygroundSettings = {
  /** Regenerate a chat reply whose code doesn't run (up to `MAX_ATTEMPTS` tries in all). */
  autoRetry: boolean;
  /** Keep failed code, and the fix when there is one, on this device for training (see trainingLog). */
  collectFailures: boolean;
};

const KEY = "scratch.playground.settings";
const DEFAULTS: PlaygroundSettings = { autoRetry: false, collectFailures: true };

const listeners = new Set<() => void>();
let current: PlaygroundSettings | null = null;

export function getSettings(): PlaygroundSettings {
  if (!current) {
    try {
      current = { ...DEFAULTS, ...JSON.parse(globalThis.localStorage.getItem(KEY) ?? "{}") };
    } catch {
      current = { ...DEFAULTS };
    }
  }
  return current!;
}

export function updateSettings(change: Partial<PlaygroundSettings>) {
  current = { ...getSettings(), ...change };
  globalThis.localStorage.setItem(KEY, JSON.stringify(current));
  listeners.forEach((listener) => listener());
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useSettings(): PlaygroundSettings {
  return useSyncExternalStore(subscribe, getSettings, getSettings);
}
