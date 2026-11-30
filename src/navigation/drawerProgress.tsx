import { useDrawerProgress, useDrawerStatus } from "@react-navigation/drawer";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { Platform } from "react-native";
import {
  useAnimatedReaction,
  useSharedValue,
  withTiming,
  type SharedValue,
} from "react-native-reanimated";

type HeaderDrawerState = {
  /** 0 closed, 1 open; follows the drawer's gesture frame by frame on native. */
  progress: SharedValue<number>;
  open: boolean;
  setOpen: (open: boolean) => void;
};

const HeaderDrawerContext = createContext<HeaderDrawerState | null>(null);

/**
 * The header buttons live on the parent stack, outside the drawer, so they cannot call
 * useDrawerProgress. The drawer mirrors its progress into this provider instead.
 */
export function HeaderDrawerProvider({ children }: { children: ReactNode }) {
  const progress = useSharedValue(0);
  const [open, setOpen] = useState(false);
  return (
    <HeaderDrawerContext.Provider value={{ progress, open, setOpen }}>
      {children}
    </HeaderDrawerContext.Provider>
  );
}

export function useHeaderDrawer(): HeaderDrawerState {
  const state = useContext(HeaderDrawerContext);
  if (!state) throw new Error("useHeaderDrawer needs a HeaderDrawerProvider above it.");
  return state;
}

const isWeb = Platform.OS === "web";

/** Call inside the drawer. On web the drawer animates in CSS and its progress jumps 0 to 1, so time it here. */
export function useMirrorDrawerProgress() {
  const { progress: target, setOpen } = useHeaderDrawer();
  const progress = useDrawerProgress();
  const open = useDrawerStatus() === "open";

  useAnimatedReaction(
    () => progress.value,
    (value) => {
      if (!isWeb) target.set(value);
    },
  );

  useEffect(() => {
    setOpen(open);
    if (isWeb) target.set(withTiming(open ? 1 : 0, { duration: 250 }));
  }, [open, setOpen, target]);
}
