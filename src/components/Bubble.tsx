import { StyleSheet, Text, View } from "react-native";
import type { Message } from "@/chats/store";
import { colors } from "@/theme";
import { MessageText, type MessageContext } from "@/components/MessageText";
import { hasCode } from "@/llm/codeBlocks";

export function Bubble({
  message,
  pending,
  context,
}: {
  message: Message;
  pending: boolean;
  context?: MessageContext;
}) {
  const mine = message.role === "user";
  return (
    <View style={[styles.row, mine && styles.rowMine]}>
      {!mine ? (
        <View style={styles.avatar}>
          <Text style={styles.avatarLabel}>S</Text>
        </View>
      ) : null}
      <View
        style={[
          styles.bubble,
          mine ? styles.user : styles.bot,
          !pending && hasCode(message.text) && styles.wide,
        ]}
      >
        {pending ? <Text style={styles.text}>…</Text> : <MessageText text={message.text} context={context} />}
        {message.status ? <Text style={styles.status}>{message.status}</Text> : null}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  row: {
    flexDirection: "row",
    alignItems: "flex-end",
    gap: 8,
  },
  rowMine: {
    justifyContent: "flex-end",
  },
  avatar: {
    width: 26,
    height: 26,
    borderRadius: 6,
    backgroundColor: colors.chip,
    alignItems: "center",
    justifyContent: "center",
  },
  avatarLabel: {
    color: colors.accent,
    fontSize: 13,
    fontWeight: "700",
  },
  bubble: {
    maxWidth: "82%",
    borderRadius: 16,
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  wide: {
    width: "82%",
  },
  user: {
    backgroundColor: colors.userBubble,
    borderBottomRightRadius: 5,
  },
  bot: {
    backgroundColor: colors.botBubble,
    borderBottomLeftRadius: 5,
  },
  text: {
    color: colors.ink,
    fontSize: 16,
    lineHeight: 22,
  },
  status: {
    color: colors.muted,
    fontSize: 13,
    fontStyle: "italic",
    marginTop: 8,
  },
});
