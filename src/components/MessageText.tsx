import { Fragment } from "react";
import { StyleSheet, Text, View } from "react-native";
import { CodeBlock, mono } from "@/components/CodeBlock";
import { colors } from "@/theme";
import { displayText } from "@/llm/calculator";
import { splitCode } from "@/llm/codeBlocks";

/** Prose with `inline code` set in the monospace face. */
function Prose({ text }: { text: string }) {
  const parts = text.split(/(`[^`\n]+`)/g);
  return (
    <Text style={styles.text}>
      {parts.map((part, index) =>
        part.length > 2 && part.startsWith("`") && part.endsWith("`") ? (
          <Text key={index} style={styles.inlineCode}>
            {part.slice(1, -1)}
          </Text>
        ) : (
          <Fragment key={index}>{part}</Fragment>
        ),
      )}
    </Text>
  );
}

export type MessageContext = {
  /** The reply is still being generated. */
  streaming?: boolean;
  chatId?: string;
  /** The user's message this reply answers. */
  prompt?: string;
};

export function MessageText({ text, context }: { text: string; context?: MessageContext }) {
  const segments = splitCode(displayText(text));
  if (segments.length === 1 && segments[0].kind === "text") return <Prose text={segments[0].text} />;
  return (
    <View style={styles.stack}>
      {segments.map((segment, index) =>
        segment.kind === "code" ? (
          <CodeBlock key={index} language={segment.language} code={segment.code} {...context} />
        ) : (
          <Prose key={index} text={segment.text} />
        ),
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  stack: {
    gap: 10,
  },
  text: {
    color: colors.ink,
    fontSize: 16,
    lineHeight: 22,
  },
  inlineCode: {
    fontFamily: mono,
    fontSize: 14,
    color: colors.accent,
    backgroundColor: colors.codeInline,
  },
});
