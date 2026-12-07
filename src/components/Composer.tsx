import { useEffect, useState } from "react";
import {
  AccessibilityInfo,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import {
  GlassContainer,
  GlassView,
  isGlassEffectAPIAvailable,
  isLiquidGlassAvailable,
} from "expo-glass-effect";
import { colors } from "@/theme";

/** Height of the message field (one line) and the send button. */
export const COMPOSER_SIZE = 52;
/** Space above the field, inside the composer. */
export const COMPOSER_PADDING_TOP = 8;
const SIZE = COMPOSER_SIZE;

/** Links the text input to the keyboard gesture area that dismisses the keyboard interactively. */
export const COMPOSER_INPUT_ID = "chat-input";

/**
 * Liquid Glass needs iOS 26 or later with the API present (some iOS 26 betas lack it and crash).
 * Checked once: it can't change while the app runs.
 */
const GLASS_SUPPORTED =
  Platform.OS === "ios" &&
  isLiquidGlassAvailable() &&
  isGlassEffectAPIAvailable();

/** Whether to draw the composer in Liquid Glass: supported, and Reduce Transparency is off. */
function useGlass(): boolean {
  const [reduceTransparency, setReduceTransparency] = useState(false);
  useEffect(() => {
    if (!GLASS_SUPPORTED) return;
    AccessibilityInfo.isReduceTransparencyEnabled().then(setReduceTransparency);
    const subscription = AccessibilityInfo.addEventListener(
      "reduceTransparencyChanged",
      setReduceTransparency,
    );
    return () => subscription.remove();
  }, []);
  return GLASS_SUPPORTED && !reduceTransparency;
}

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
  const glass = useGlass();
  const sendDisabled = (!value.trim() || !ready) && !busy;

  const input = (
    <TextInput
      nativeID={COMPOSER_INPUT_ID}
      value={value}
      onChangeText={onChangeText}
      placeholder="Message Scratch"
      placeholderTextColor={colors.placeholder}
      style={[styles.input, glass && styles.inputOnGlass]}
      editable={!busy && ready}
      returnKeyType="send"
      onSubmitEditing={onSend}
      accessibilityLabel="Message"
    />
  );
  const sendButton = (
    <Pressable
      style={[
        styles.send,
        glass && sendDisabled
          ? styles.sendOnGlass
          : !glass && sendDisabled && styles.sendDisabled,
      ]}
      onPress={busy ? onStop : onSend}
      accessibilityRole="button"
      accessibilityLabel={busy ? "Stop generating" : "Send message"}
      accessibilityState={{ disabled: sendDisabled }}
    >
      <Text
        style={[
          styles.sendLabel,
          glass && sendDisabled && styles.sendLabelDisabled,
        ]}
      >
        {busy ? "■" : "↑"}
      </Text>
    </Pressable>
  );

  if (!glass) {
    return (
      <View
        style={[
          styles.composer,
          styles.composerSolid,
          { paddingBottom: bottomPadding },
        ]}
      >
        {input}
        {sendButton}
      </View>
    );
  }

  return (
    <GlassContainer
      spacing={8}
      style={[styles.composer, { paddingBottom: bottomPadding }]}
    >
      <GlassView
        style={styles.inputGlass}
        glassEffectStyle="clear"
        colorScheme="dark"
        tintColor={colors.glassTint}
        isInteractive
      >
        {input}
      </GlassView>
      <GlassView
        style={styles.sendGlass}
        glassEffectStyle="clear"
        colorScheme="dark"
        // Glass shifts a tint toward burnt orange, so the enabled button is filled with the accent
        // inside the glass instead, keeping the exact color.
        tintColor={colors.glassTint}
        isInteractive
      >
        {sendButton}
      </GlassView>
    </GlassContainer>
  );
}

const styles = StyleSheet.create({
  composer: {
    flexDirection: "row",
    alignItems: "flex-end",
    gap: 8,
    paddingHorizontal: 12,
    paddingTop: COMPOSER_PADDING_TOP,
  },
  composerSolid: {
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: colors.hairline,
  },
  input: {
    flex: 1,
    minHeight: SIZE,
    maxHeight: 140,
    borderRadius: SIZE / 2,
    paddingHorizontal: 20,
    paddingVertical: 14,
    backgroundColor: colors.surface,
    color: colors.ink,
    fontSize: 17,
  },
  inputOnGlass: {
    backgroundColor: "transparent",
  },
  inputGlass: {
    flex: 1,
    borderRadius: SIZE / 2,
  },
  send: {
    width: SIZE,
    height: SIZE,
    borderRadius: SIZE / 2,
    backgroundColor: colors.accent,
    alignItems: "center",
    justifyContent: "center",
  },
  sendOnGlass: {
    backgroundColor: "transparent",
  },
  sendGlass: {
    width: SIZE,
    height: SIZE,
    borderRadius: SIZE / 2,
  },
  sendDisabled: {
    backgroundColor: colors.accentDisabled,
  },
  sendLabel: {
    color: colors.accentInk,
    fontSize: 20,
    fontWeight: "700",
  },
  sendLabelDisabled: {
    color: colors.muted,
  },
});
