import { StyleSheet, Text, View } from "react-native";
import type { StoryEngineState } from "@/llm/engine";
import { colors } from "@/theme";

export function ChatEmptyState({ engine, status, error }: StoryEngineState) {
  return (
    <View style={styles.empty}>
      <Text style={styles.title}>
        {status === "error"
          ? "The model did not load."
          : "A tiny story model, on this device."}
      </Text>
      <Text style={styles.body}>
        {status === "error"
          ? error
          : status === "loading"
            ? "Loading the story model…"
            : "Scratch is a small transformer trained from scratch on everyday conversations and TinyStories. It answers on this device, one word at a time."}
      </Text>
      {engine ? (
        <Text style={styles.meta}>
          {`${engine.config.nLayers} layers · ${engine.config.nHeads} heads · ${engine.paramCount.toLocaleString()} weights · ${engine.runtime === "executorch" ? "ExecuTorch" : "JavaScript"}`}
        </Text>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  empty: {
    flex: 1,
    justifyContent: "center",
    paddingHorizontal: 12,
    paddingVertical: 48,
    gap: 10,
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
