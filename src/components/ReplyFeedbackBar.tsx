import { SymbolView } from "expo-symbols";
import { useState } from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";
import Animated, { FadeIn } from "react-native-reanimated";
import { REASONS, setReason, toggleFeedback, useFeedback } from "@/chats/feedback";
import type { Message } from "@/chats/store";
import { colors } from "@/theme";

/**
 * A thumbs-down under a finished reply. Tapping it saves the conversation up to this reply for
 * training; then a row of reasons offers one optional tap. Tapping the thumb again unflags it.
 */
export function ReplyFeedbackBar({
  messageId,
  chatId,
  thread,
}: {
  messageId: string;
  chatId?: string;
  /** The messages up to and including this reply. */
  thread: () => Message[];
}) {
  const feedback = useFeedback(messageId, chatId);
  const flagged = feedback !== undefined;
  // Reasons show right after flagging, and close once one is picked.
  const [asking, setAsking] = useState(false);

  const onThumb = () => {
    toggleFeedback(messageId, chatId, thread());
    setAsking(!flagged);
  };

  return (
    <View style={styles.bar}>
      <Pressable
        onPress={onThumb}
        hitSlop={10}
        style={styles.thumb}
        accessibilityRole="button"
        accessibilityLabel={flagged ? "Remove bad reply flag" : "Bad reply"}
        accessibilityState={{ selected: flagged }}
      >
        <SymbolView
          name={{
            ios: flagged ? "hand.thumbsdown.fill" : "hand.thumbsdown",
            android: "thumb_down",
            web: "thumb_down",
          }}
          tintColor={flagged ? colors.accent : colors.muted}
          size={15}
        />
      </Pressable>
      {flagged && asking ? (
        <Animated.View entering={FadeIn.duration(200)} style={styles.reasons}>
          {REASONS.map((reason) => (
            <Pressable
              key={reason.id}
              onPress={() => {
                setReason(messageId, chatId, reason.id);
                setAsking(false);
              }}
              style={styles.chip}
              accessibilityRole="button"
            >
              <Text style={styles.chipLabel}>{reason.label}</Text>
            </Pressable>
          ))}
        </Animated.View>
      ) : flagged && feedback.reason ? (
        <Text style={styles.saved}>
          {REASONS.find((reason) => reason.id === feedback.reason)?.label}
        </Text>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  bar: {
    flexDirection: "row",
    flexWrap: "wrap",
    alignItems: "center",
    gap: 8,
    // Lines up with the bubble, past the avatar and its gap.
    marginLeft: 34,
    marginTop: 6,
  },
  thumb: {
    padding: 4,
  },
  reasons: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 6,
    flexBasis: "100%",
  },
  chip: {
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.outline,
    borderRadius: 999,
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  chipLabel: {
    color: colors.ink,
    fontSize: 13,
  },
  saved: {
    color: colors.muted,
    fontSize: 13,
  },
});
