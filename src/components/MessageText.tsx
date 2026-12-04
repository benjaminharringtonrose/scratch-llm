import { Fragment, useMemo } from "react";
import { Platform, ScrollView, StyleSheet, Text, View } from "react-native";
import { colors } from "@/theme";
import { displayText } from "@/llm/calculator";
import { splitCode } from "@/llm/codeBlocks";
import { highlight, type TokenKind } from "@/llm/highlight";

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

const TOKEN_COLORS: Record<TokenKind, string> = {
  plain: colors.ink,
  keyword: colors.syntaxKeyword,
  string: colors.syntaxString,
  number: colors.syntaxNumber,
  builtin: colors.syntaxBuiltin,
  comment: colors.syntaxComment,
  function: colors.syntaxFunction,
  type: colors.syntaxType,
};

function CodeBlock({ language, code }: { language: string; code: string }) {
  const tokens = useMemo(() => highlight(code, language), [code, language]);
  return (
    <View style={styles.codeBlock}>
      {language ? <Text style={styles.codeLabel}>{language}</Text> : null}
      <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.codeScroll}>
        <Text style={styles.code} selectable>
          {tokens.map((token, index) =>
            token.kind === "plain" ? (
              <Fragment key={index}>{token.text}</Fragment>
            ) : (
              <Text
                key={index}
                style={[{ color: TOKEN_COLORS[token.kind] }, token.kind === "comment" && styles.comment]}
              >
                {token.text}
              </Text>
            ),
          )}
        </Text>
      </ScrollView>
    </View>
  );
}

export function MessageText({ text }: { text: string }) {
  const segments = splitCode(displayText(text));
  if (segments.length === 1 && segments[0].kind === "text") return <Prose text={segments[0].text} />;
  return (
    <View style={styles.stack}>
      {segments.map((segment, index) =>
        segment.kind === "code" ? (
          <CodeBlock key={index} language={segment.language} code={segment.code} />
        ) : (
          <Prose key={index} text={segment.text} />
        ),
      )}
    </View>
  );
}

const mono = Platform.select({ ios: "Menlo", android: "monospace", default: "monospace" });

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
  codeBlock: {
    backgroundColor: colors.codeBlock,
    borderRadius: 10,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.hairline,
    paddingTop: 8,
    paddingBottom: 10,
  },
  codeLabel: {
    color: colors.muted,
    fontSize: 12,
    fontFamily: mono,
    paddingHorizontal: 12,
    paddingBottom: 6,
  },
  codeScroll: {
    paddingHorizontal: 12,
  },
  comment: {
    fontStyle: "italic",
  },
  code: {
    color: colors.ink,
    fontFamily: mono,
    fontSize: 13,
    lineHeight: 19,
  },
});
