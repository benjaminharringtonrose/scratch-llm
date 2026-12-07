import { useRef, type ComponentRef } from "react";
import { StyleSheet, useWindowDimensions, View } from "react-native";
import { useReanimatedKeyboardAnimation } from "react-native-keyboard-controller";
import Animated, {
  useAnimatedStyle,
  useDerivedValue,
  useSharedValue,
} from "react-native-reanimated";
import { enter } from "@/components/enter";
import { Logo } from "@/components/Logo";
import type { EngineState } from "@/llm/engine";
import { colors } from "@/theme";

/** Space to keep between the intro and the top of the composer while the keyboard is open. */
const GAP = 24;

export function ChatEmptyState({
  engine,
  status,
  error,
  composerSpace,
}: EngineState & {
  /** Height the composer takes above the keyboard while the keyboard is open. */
  composerSpace: number;
}) {
  // The chat list doesn't lift an empty chat, so the intro moves itself: it stays where it is
  // until the keyboard and composer would reach it, then rises only as far as it has to, frame by
  // frame with the keyboard.
  const keyboard = useReanimatedKeyboardAnimation();
  const { height: windowHeight } = useWindowDimensions();
  const group = useRef<ComponentRef<typeof View>>(null);
  /** Bottom edge of the intro in the window, without the rise; -1 until measured. */
  const bottom = useSharedValue(-1);
  const rise = useDerivedValue(() => {
    if (bottom.value < 0) return 0;
    const top = windowHeight + keyboard.height.value - composerSpace - GAP;
    return Math.max(0, bottom.value - top);
  });
  const lifted = useAnimatedStyle(() => ({
    transform: [{ translateY: -rise.value }],
  }));
  const measure = () =>
    group.current?.measureInWindow((_x, y, _width, height) => {
      bottom.value = y + height + rise.value;
    });

  return (
    <View style={styles.empty}>
      <Animated.View
        ref={group}
        onLayout={measure}
        style={[styles.group, lifted]}
      >
        <Animated.View entering={enter(0)} style={styles.logo}>
          <Logo size={48} />
        </Animated.View>
        <Animated.Text entering={enter(1)} style={styles.title}>
          {status === "error"
            ? "The model did not load."
            : "A language model, on this device."}
        </Animated.Text>
        <Animated.Text entering={enter(2)} style={styles.body}>
          {status === "error"
            ? error
            : status === "loading"
              ? "Loading the model…"
              : "Scratch is a transformer trained from scratch in this repository on encyclopedia articles, textbooks, educational web pages, and conversations. It answers on this device, one piece at a time."}
        </Animated.Text>
        {engine ? (
          <Animated.Text entering={enter(3)} style={styles.meta}>
            {`${engine.config.nLayers} layers · ${(engine.paramCount / 1e6).toFixed(0)}M weights · ${engine.config.maxSeq.toLocaleString()}-token context · ${engine.runtime === "executorch" ? "ExecuTorch" : "TypeScript"}`}
          </Animated.Text>
        ) : null}
      </Animated.View>
    </View>
  );
}

const styles = StyleSheet.create({
  empty: {
    flex: 1,
    justifyContent: "center",
    paddingHorizontal: 12,
    paddingVertical: 48,
  },
  group: {
    gap: 10,
  },
  logo: {
    marginBottom: 8,
  },
  title: {
    color: colors.ink,
    fontSize: 28,
    lineHeight: 34,
    fontWeight: "600",
    letterSpacing: -0.6,
  },
  body: {
    color: colors.muted,
    fontSize: 16,
    lineHeight: 23,
  },
  meta: {
    color: colors.muted,
    fontSize: 13,
    lineHeight: 18,
  },
});
