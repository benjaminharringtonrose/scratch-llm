import { Pressable, StyleSheet, Text, TextInput, View } from "react-native";
import { colors } from "@/theme";

/** Links the text input to the keyboard gesture area that dismisses the keyboard interactively. */
export const COMPOSER_INPUT_ID = "chat-input";

export function Composer({
  value,
  onChangeText,
  busy,
  ready,
  bottomPadding,
  onSend,
  onStop,
}: {
  value: string;
  onChangeText: (text: string) => void;
  busy: boolean;
  /** False while the model is loading or failed. */
  ready: boolean;
  bottomPadding: number;
  onSend: () => void;
  onStop: () => void;
}) {
  return (
    <View style={[styles.composer, { paddingBottom: bottomPadding }]}>
      <TextInput
        nativeID={COMPOSER_INPUT_ID}
        value={value}
        onChangeText={onChangeText}
        placeholder="Message Scratch"
        placeholderTextColor={colors.placeholder}
        style={styles.input}
        editable={!busy && ready}
        returnKeyType="send"
        onSubmitEditing={onSend}
        accessibilityLabel="Message"
      />
      <Pressable
        style={[
          styles.send,
          (!value.trim() || !ready) && !busy && styles.sendDisabled,
        ]}
        onPress={busy ? onStop : onSend}
        accessibilityRole="button"
        accessibilityLabel={busy ? "Stop generating" : "Send message"}
      >
        <Text style={styles.sendLabel}>{busy ? "■" : "↑"}</Text>
      </Pressable>
    </View>
  );
}

const styles = StyleSheet.create({
  composer: {
    flexDirection: "row",
    alignItems: "flex-end",
    gap: 8,
    paddingHorizontal: 12,
    paddingTop: 8,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: colors.hairline,
  },
  input: {
    flex: 1,
    minHeight: 44,
    maxHeight: 120,
    borderRadius: 22,
    paddingHorizontal: 16,
    paddingVertical: 12,
    backgroundColor: colors.surface,
    color: colors.ink,
    fontSize: 16,
  },
  send: {
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: colors.accent,
    alignItems: "center",
    justifyContent: "center",
  },
  sendDisabled: {
    backgroundColor: colors.accentDisabled,
  },
  sendLabel: {
    color: colors.accentInk,
    fontSize: 18,
    fontWeight: "700",
  },
});
