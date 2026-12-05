import type { DrawerNavigationProp } from "@react-navigation/drawer";
import { useNavigation } from "@react-navigation/native";
import * as Clipboard from "expo-clipboard";
import { SymbolView } from "expo-symbols";
import { Fragment, useEffect, useMemo, useState, type ComponentProps } from "react";
import { Platform, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { highlight, type TokenKind } from "@/llm/highlight";
import type { RootDrawerParamList } from "@/navigation/RootNavigator";
import {
  checkCode,
  checkedResult,
  passed,
  problem,
  runnableLanguage,
  summary,
  type RunLanguage,
  type RunResult,
} from "@/playground/sandbox";
import { colors } from "@/theme";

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

export const mono = Platform.select({ ios: "Menlo", android: "monospace", default: "monospace" });

/** Highlighted code, for the chat and the playground. */
export function HighlightedCode({ code, language }: { code: string; language: string }) {
  const tokens = useMemo(() => highlight(code, language), [code, language]);
  return (
    <Text style={styles.code} selectable>
      {tokens.map((token, index) =>
        token.kind === "plain" ? (
          <Fragment key={index}>{token.text}</Fragment>
        ) : (
          <Text key={index} style={[{ color: TOKEN_COLORS[token.kind] }, token.kind === "comment" && styles.comment]}>
            {token.text}
          </Text>
        ),
      )}
    </Text>
  );
}

type SymbolName = ComponentProps<typeof SymbolView>["name"];

function IconButton({ icon, label, onPress, tint = colors.muted }: { icon: SymbolName; label: string; onPress: () => void; tint?: string }) {
  return (
    <Pressable onPress={onPress} hitSlop={8} accessibilityRole="button" accessibilityLabel={label} style={styles.iconButton}>
      <SymbolView name={icon} tintColor={tint} size={15} />
    </Pressable>
  );
}

const COPY: SymbolName = { ios: "doc.on.doc", android: "content_copy", web: "content_copy" };
const COPIED: SymbolName = { ios: "checkmark", android: "check", web: "check" };
const PLAY: SymbolName = { ios: "play.fill", android: "play_arrow", web: "play_arrow" };

export function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const timer = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(timer);
  }, [copied]);
  return (
    <IconButton
      icon={copied ? COPIED : COPY}
      label={copied ? "Copied" : "Copy code"}
      tint={copied ? colors.success : colors.muted}
      onPress={() => {
        Clipboard.setStringAsync(text).then(() => setCopied(true));
      }}
    />
  );
}

/** "Runs" or what went wrong, once the code's check is done. */
function Badge({ result }: { result: RunResult | undefined }) {
  if (!result) return <Text style={[styles.badge, styles.badgePending]}>Checking…</Text>;
  if (result.unavailable) return null;
  const ok = passed(result);
  return (
    <Text style={[styles.badge, ok ? styles.badgeOk : styles.badgeFail]} accessibilityLabel={ok ? "The code runs" : `The code fails: ${summary(result)}`}>
      {ok ? "✓ " : "✗ "}
      {summary(result)}
    </Text>
  );
}

/** The code's check, shared with every other view of the same code (see `checkCode`). */
function useCheck(code: string, language: RunLanguage | null, enabled: boolean) {
  const [result, setResult] = useState<RunResult | undefined>(() => (language ? checkedResult(code, language) : undefined));
  useEffect(() => {
    if (!language || !enabled) return;
    let cancelled = false;
    checkCode(code, language).then((next) => {
      if (!cancelled) setResult(next);
    });
    return () => {
      cancelled = true;
    };
  }, [code, language, enabled]);
  return result;
}

export type CodeBlockProps = {
  language: string;
  code: string;
  /** Still being generated: no badge or Run until the reply is done. */
  streaming?: boolean;
  /** The chat it's in and the question it answers, for the playground's "Ask Scratch to fix it". */
  chatId?: string;
  prompt?: string;
};

export function CodeBlock({ language, code, streaming, chatId, prompt }: CodeBlockProps) {
  const navigation = useNavigation<DrawerNavigationProp<RootDrawerParamList>>();
  const runAs = runnableLanguage(language);
  const result = useCheck(code, runAs, !streaming);

  const open = () => {
    if (!runAs) return;
    navigation.navigate("Playground", {
      open: { code, language: runAs, origin: { chatId, prompt, code, status: result?.status, problem: result ? problem(result) ?? undefined : undefined } },
    });
  };

  return (
    <View style={styles.codeBlock}>
      <View style={styles.header}>
        <Text style={styles.codeLabel} numberOfLines={1}>
          {language || "code"}
        </Text>
        {runAs && !streaming ? (
          <Pressable onPress={open} accessibilityRole="button" accessibilityLabel="Open in the playground" hitSlop={6}>
            <Badge result={result} />
          </Pressable>
        ) : null}
        <View style={styles.spacer} />
        {!streaming ? <CopyButton text={code} /> : null}
        {runAs && !streaming ? (
          <Pressable onPress={open} accessibilityRole="button" accessibilityLabel="Run in the playground" hitSlop={6} style={styles.runButton}>
            <SymbolView name={PLAY} tintColor={colors.accent} size={12} />
          </Pressable>
        ) : null}
      </View>
      <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.codeScroll}>
        <HighlightedCode code={code} language={language} />
      </ScrollView>
    </View>
  );
}

const styles = StyleSheet.create({
  codeBlock: {
    backgroundColor: colors.codeBlock,
    borderRadius: 10,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.hairline,
    paddingTop: 6,
    paddingBottom: 10,
  },
  header: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingLeft: 12,
    paddingRight: 8,
    paddingBottom: 6,
    minHeight: 28,
  },
  codeLabel: {
    color: colors.muted,
    fontSize: 12,
    fontFamily: mono,
    flexShrink: 1,
  },
  spacer: {
    flex: 1,
  },
  badge: {
    fontSize: 11,
    fontWeight: "600",
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 8,
    overflow: "hidden",
  },
  badgePending: {
    color: colors.muted,
    backgroundColor: colors.codeInline,
  },
  badgeOk: {
    color: colors.success,
    backgroundColor: colors.successBackground,
  },
  badgeFail: {
    color: colors.danger,
    backgroundColor: colors.dangerBackground,
  },
  iconButton: {
    padding: 4,
  },
  runButton: {
    width: 28,
    height: 26,
    alignItems: "center",
    justifyContent: "center",
    borderRadius: 8,
    backgroundColor: colors.chip,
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
