import { StyleSheet, Text, View } from "react-native";
import type { EngineState } from "@/llm/engine";
import { colors } from "@/theme";

export function ChatEmptyState({ engine, status, error }: EngineState) {
  return (
    <View style={styles.empty}>
      <Text style={styles.title}>
        {status === "error"
          ? "The model did not load."
          : "A language model, on this device."}
      </Text>
      <Text style={styles.body}>
        {status === "error"
          ? error
          : status === "loading"
            ? "Loading the model…"
            : "Scratch is a transformer trained from scratch in this repository on encyclopedia articles, textbooks, educational web pages, and conversations. It answers on this device, one piece at a time."}
      </Text>
      {engine ? (
        <Text style={styles.meta}>
          {`${engine.config.nLayers} layers · ${(engine.paramCount / 1e6).toFixed(0)}M weights · ${engine.config.maxSeq.toLocaleString()}-token context · ${engine.runtime === "executorch" ? "ExecuTorch" : "TypeScript"}`}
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
