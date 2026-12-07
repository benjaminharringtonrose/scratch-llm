import type { DrawerScreenProps } from "@react-navigation/drawer";
import { useHeaderHeight } from "@react-navigation/elements";
import * as Clipboard from "expo-clipboard";
import { SymbolView } from "expo-symbols";
import { useCallback, useEffect, useMemo, useRef, useState, type ComponentProps, type RefObject } from "react";
import { Alert, Platform, Pressable, ScrollView, Share, StyleSheet, Switch, Text, useWindowDimensions, View, type ScrollViewInstance } from "react-native";
import { KeyboardStickyView, useKeyboardState } from "react-native-keyboard-controller";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { CopyButton, mono } from "@/components/CodeBlock";
import { CodeEditor, type CodeEditorHandle } from "@/playground/CodeEditor";
import type { EditorCommand, EditorDiagnostic } from "@/playground/editorProtocol";
import type { RootDrawerParamList } from "@/navigation/RootNavigator";
import { failureWords } from "@/playground/chatCode";
import { passed, problem, runCode, summary, type RunLanguage, type RunResult } from "@/playground/sandbox";
import { updateSettings, useSettings } from "@/playground/settings";
import {
  deleteSnippet,
  listSnippets,
  newSnippet,
  saveSnippet,
  setActiveSnippet,
  takeRunRequest,
  useActiveSnippetId,
  useRunCount,
  useSnippets,
  type Snippet,
} from "@/playground/snippets";
import { clearRecords, exportRecords, record, useRecordCount } from "@/playground/trainingLog";
import { clearFeedback, exportFeedback, useFeedbackCount } from "@/chats/feedback";
import { shareFile } from "@/chats/share";
import { colors } from "@/theme";

const STARTER = `function greet(name: string): string {
  return \`Hello, \${name}!\`;
}

console.log(greet("Scratch"));
greet("TypeScript")
`;

const RUN_TIMEOUT_MS = 5000;
const SAVE_DELAY_MS = 400;

type SymbolName = ComponentProps<typeof SymbolView>["name"];
const PLAY: SymbolName = { ios: "play.fill", android: "play_arrow", web: "play_arrow" };
const SHARE: SymbolName = { ios: "square.and.arrow.up", android: "share", web: "share" };
const FIX: SymbolName = { ios: "wand.and.stars", android: "auto_fix_high", web: "auto_fix_high" };
const PLUS: SymbolName = { ios: "plus", android: "add", web: "add" };

/** iOS turns quotes into curly ones as you type, which isn't valid code. */

const languageName = (language: RunLanguage) => (language === "typescript" ? "TypeScript" : "JavaScript");

function confirm(title: string, message: string, action: string, onConfirm: () => void) {
  if (Platform.OS === "web") {
    if (globalThis.confirm(`${title}\n\n${message}`)) onConfirm();
    return;
  }
  Alert.alert(title, message, [
    { text: "Cancel", style: "cancel" },
    { text: action, style: "destructive", onPress: onConfirm },
  ]);
}

/** Shares text through the system share sheet, or copies it where there is none (most desktop browsers). */
async function shareText(text: string, title: string) {
  try {
    await Share.share({ message: text, title });
  } catch {
    await Clipboard.setStringAsync(text);
    if (Platform.OS === "web") globalThis.alert("Copied to the clipboard.");
  }
}

function Output({ result }: { result: RunResult }) {
  const ok = passed(result);
  const timing = result.ms !== undefined ? ` in ${result.ms} ms` : "";
  return (
    <View style={styles.output} accessibilityLiveRegion="polite">
      <Text style={[styles.outputStatus, ok ? styles.ok : styles.fail]}>
        {ok ? `✓ Ran${timing}` : `✗ ${summary(result)}${result.status === "typeError" && result.ms !== undefined ? ` (it still ran${timing})` : ""}`}
      </Text>
      {result.typeErrors.map((error, index) => (
        <Text key={`t${index}`} style={[styles.line, styles.fail]}>
          {error.line ? `Line ${error.line}: ` : ""}
          {error.message}
        </Text>
      ))}
      {result.logs.map((line, index) => (
        <Text key={`l${index}`} style={[styles.line, line.level === "error" ? styles.fail : line.level === "warn" ? styles.warn : null]} selectable>
          {line.text}
        </Text>
      ))}
      {result.value !== undefined ? (
        <Text style={[styles.line, styles.value]} selectable>
          → {result.value}
        </Text>
      ) : null}
      {result.status === "error" || result.status === "timeout" ? (
        <Text style={[styles.line, styles.fail]} selectable>
          {problem(result)}
        </Text>
      ) : null}
      {ok && result.logs.length === 0 && result.value === undefined ? <Text style={[styles.line, styles.muted]}>No output.</Text> : null}
    </View>
  );
}

type EditorProps = {
  snippet: Snippet;
  onAskToFix: (draft: string, chatId: string | undefined) => void;
  /** The key row above the keyboard types into the editor through this. */
  editorRef: RefObject<CodeEditorHandle | null>;
  onEditorFocus: (focused: boolean) => void;
  /** The cursor moved: its top and bottom in the scroll view's content, to keep it in sight. */
  onCaret: (top: number, bottom: number) => void;
};

/** One snippet's editor and output. Keyed by the snippet's id, so it starts fresh for each one. */
function Editor({ snippet, onAskToFix, editorRef, onEditorFocus, onCaret }: EditorProps) {
  const [code, setCode] = useState(snippet.code);
  const [language, setLanguage] = useState<RunLanguage>(snippet.language);
  const [autoRun] = useState(() => takeRunRequest(snippet.id));
  const [result, setResult] = useState<RunResult | null>(null);
  const [running, setRunning] = useState(autoRun);
  const saveTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingSave = useRef<string | null>(null);
  const recordedFix = useRef<string | null>(null);
  // Where the editor sits in the scroll view's content: the card's offset plus the editor's within it.
  const cardTop = useRef(0);
  const editorTop = useRef(0);

  /** Writes an edit still waiting for its save delay. */
  const flushSave = useCallback(() => {
    if (saveTimer.current) clearTimeout(saveTimer.current);
    saveTimer.current = null;
    const pending = pendingSave.current;
    pendingSave.current = null;
    if (pending !== null) saveSnippet(snippet.id, { code: pending });
  }, [snippet.id]);

  useEffect(() => flushSave, [flushSave]);

  const finish = useCallback(
    (ran: string, ranAs: RunLanguage, next: RunResult) => {
      setRunning(false);
      setResult(next);
      // The user fixed code the model got wrong: worth keeping for training.
      const origin = snippet.origin;
      if (passed(next) && origin?.status && origin.status !== "ok" && ran.trim() !== origin.code.trim() && recordedFix.current !== ran) {
        recordedFix.current = ran;
        record({
          kind: "playground-fix",
          prompt: origin.prompt,
          language: ranAs,
          code: origin.code,
          status: origin.status,
          problem: origin.problem,
          fixedCode: ran,
        });
      }
    },
    [snippet.origin],
  );

  // Opened from a chat reply: run it straight away.
  useEffect(() => {
    if (!autoRun) return;
    runCode(snippet.code, snippet.language, RUN_TIMEOUT_MS).then((next) => finish(snippet.code, snippet.language, next));
  }, [autoRun, snippet.code, snippet.language, finish]);

  const edit = (next: string) => {
    setCode(next);
    if (saveTimer.current) clearTimeout(saveTimer.current);
    pendingSave.current = next;
    saveTimer.current = setTimeout(flushSave, SAVE_DELAY_MS);
  };

  const run = () => {
    editorRef.current?.blur();
    flushSave();
    setRunning(true);
    const ran = code;
    runCode(ran, language, RUN_TIMEOUT_MS).then((next) => finish(ran, language, next));
  };

  const switchLanguage = (next: RunLanguage) => {
    setLanguage(next);
    saveSnippet(snippet.id, { language: next });
  };

  const askToFix = () => {
    if (!result) return;
    const draft = `This ${languageName(language)} code ${failureWords(result)}:\n\n\`\`\`${language}\n${code.trimEnd()}\n\`\`\`\n\n${problem(result) ?? ""}\n\nCan you fix it?`;
    onAskToFix(draft, snippet.origin?.chatId);
  };

  const failed = result !== null && !passed(result) && !result.unavailable;

  // Type errors from the last run, underlined in the editor until the code changes.
  const diagnostics = useMemo<EditorDiagnostic[]>(
    () => (result?.typeErrors ?? []).flatMap((error) => (error.line === undefined ? [] : [{ line: error.line, message: error.message }])),
    [result],
  );

  return (
    <>
      <View style={styles.editorCard} onLayout={(event) => (cardTop.current = event.nativeEvent.layout.y)}>
        <View style={styles.editorBar}>
          {(["typescript", "javascript"] as const).map((option) => (
            <Pressable
              key={option}
              onPress={() => switchLanguage(option)}
              style={[styles.segment, language === option && styles.segmentActive]}
              accessibilityRole="button"
              accessibilityState={{ selected: language === option }}
            >
              <Text style={[styles.segmentLabel, language === option && styles.segmentLabelActive]}>{languageName(option)}</Text>
            </Pressable>
          ))}
          <View style={styles.spacer} />
          <CopyButton text={code} />
          <Pressable
            onPress={() => shareText(code, snippet.title)}
            hitSlop={8}
            accessibilityRole="button"
            accessibilityLabel="Share code"
            style={styles.iconButton}
          >
            <SymbolView name={SHARE} tintColor={colors.muted} size={15} />
          </Pressable>
        </View>
        <View onLayout={(event) => (editorTop.current = event.nativeEvent.layout.y)}>
          <CodeEditor
            ref={editorRef}
            initialCode={snippet.code}
            language={language}
            diagnostics={diagnostics}
            onChange={edit}
            onFocusChange={onEditorFocus}
            onCaret={(top, bottom) => onCaret(cardTop.current + editorTop.current + top, cardTop.current + editorTop.current + bottom)}
            onRun={run}
            autoFocus={snippet.code === ""}
          />
        </View>
      </View>

      <View style={styles.actions}>
        <Pressable
          onPress={run}
          disabled={running || !code.trim()}
          style={[styles.runButton, (running || !code.trim()) && styles.disabled]}
          accessibilityRole="button"
          accessibilityLabel="Run code"
        >
          <SymbolView name={PLAY} tintColor={colors.accentInk} size={14} />
          <Text style={styles.runLabel}>{running ? "Running…" : "Run"}</Text>
        </Pressable>
        {failed ? (
          <Pressable onPress={askToFix} style={styles.fixButton} accessibilityRole="button">
            <SymbolView name={FIX} tintColor={colors.accent} size={14} />
            <Text style={styles.fixLabel}>Ask Scratch to fix it</Text>
          </Pressable>
        ) : null}
      </View>

      {result ? <Output result={result} /> : null}
    </>
  );
}

function Settings() {
  const settings = useSettings();
  const recordCount = useRecordCount();
  const feedbackCount = useFeedbackCount();
  return (
    <View style={styles.settings}>
      <Text style={styles.settingsHeading} accessibilityRole="header">
        Settings
      </Text>
      <View style={styles.settingRow}>
        <View style={styles.settingText}>
          <Text style={styles.settingTitle}>Retry chat code that fails</Text>
          <Text style={styles.settingBody}>
            When a reply&apos;s code doesn&apos;t run, Scratch quietly writes another version, up to three tries, and shows the first one that runs. Each try
            takes a few seconds.
          </Text>
        </View>
        <Switch value={settings.autoRetry} onValueChange={(autoRetry) => updateSettings({ autoRetry })} trackColor={{ true: colors.accent }} />
      </View>
      <View style={styles.settingRow}>
        <View style={styles.settingText}>
          <Text style={styles.settingTitle}>Save failed code for training</Text>
          <Text style={styles.settingBody}>
            Keeps code from Scratch that didn&apos;t run, and the version that did when there is one, on this device only. Export it to improve the next model.
          </Text>
        </View>
        <Switch
          value={settings.collectFailures}
          onValueChange={(collectFailures) => updateSettings({ collectFailures })}
          trackColor={{ true: colors.accent }}
        />
      </View>
      <View style={styles.exportRow}>
        <Text style={styles.settingBody}>
          {recordCount === 0 ? "Nothing saved yet." : `${recordCount} saved ${recordCount === 1 ? "example" : "examples"}.`}
        </Text>
        <View style={styles.spacer} />
        <Pressable
          disabled={recordCount === 0}
          onPress={() => shareText(exportRecords(), "scratch-training.jsonl")}
          style={[styles.smallButton, recordCount === 0 && styles.disabled]}
          accessibilityRole="button"
        >
          <Text style={styles.smallButtonLabel}>Export</Text>
        </Pressable>
        <Pressable
          disabled={recordCount === 0}
          onPress={() => confirm("Delete the saved examples?", "This can't be undone.", "Delete", clearRecords)}
          style={[styles.smallButton, recordCount === 0 && styles.disabled]}
          accessibilityRole="button"
        >
          <Text style={styles.smallButtonLabel}>Clear</Text>
        </Pressable>
      </View>
      <View style={styles.settingRow}>
        <View style={styles.settingText}>
          <Text style={styles.settingTitle}>Replies you flagged</Text>
          <Text style={styles.settingBody}>
            Replies you gave a thumbs-down in chat, with the conversation that led to them, on this device only. Export them to turn into tests and training for the next model.
          </Text>
        </View>
      </View>
      <View style={styles.exportRow}>
        <Text style={styles.settingBody}>
          {feedbackCount === 0 ? "Nothing flagged yet." : `${feedbackCount} flagged ${feedbackCount === 1 ? "reply" : "replies"}.`}
        </Text>
        <View style={styles.spacer} />
        <Pressable
          disabled={feedbackCount === 0}
          onPress={() => shareFile(`scratch-feedback-${new Date().toISOString().slice(0, 10)}.jsonl`, exportFeedback())}
          style={[styles.smallButton, feedbackCount === 0 && styles.disabled]}
          accessibilityRole="button"
        >
          <Text style={styles.smallButtonLabel}>Export</Text>
        </Pressable>
        <Pressable
          disabled={feedbackCount === 0}
          onPress={() => confirm("Delete the flagged replies?", "This can't be undone.", "Delete", clearFeedback)}
          style={[styles.smallButton, feedbackCount === 0 && styles.disabled]}
          accessibilityRole="button"
        >
          <Text style={styles.smallButtonLabel}>Clear</Text>
        </Pressable>
      </View>
    </View>
  );
}

export function PlaygroundScreen({ navigation, route }: DrawerScreenProps<RootDrawerParamList, "Playground">) {
  const insets = useSafeAreaInsets();
  // The drawer's screens sit under the root stack's transparent header. From inside the drawer,
  // useHeaderHeight() can report the bar without the status bar above it, so take the larger.
  const headerHeight = Math.max(useHeaderHeight(), insets.top + 44);
  const snippets = useSnippets();
  const activeId = useActiveSnippetId();
  const runCount = useRunCount();
  const active = snippets.find((s) => s.id === activeId) ?? snippets[0];
  const { height: windowHeight } = useWindowDimensions();
  const keyboardHeight = useKeyboardState((state) => (state.isVisible ? state.height : 0));
  const editorRef = useRef<CodeEditorHandle>(null);
  const scrollRef = useRef<ScrollViewInstance>(null);
  const scrollY = useRef(0);
  const caret = useRef<{ top: number; bottom: number } | null>(null);
  const [editorFocused, setEditorFocused] = useState(false);
  const showKeys = editorFocused && keyboardHeight > 0 && Platform.OS !== "web";

  /** Scrolls the least distance that puts the cursor between the header and the keyboard's key row. */
  const revealCaret = useCallback(() => {
    const at = caret.current;
    if (!at) return;
    const visibleTop = scrollY.current + headerHeight + 8;
    const visibleBottom = scrollY.current + windowHeight - keyboardHeight - (keyboardHeight > 0 ? KEY_ROW_HEIGHT : insets.bottom) - 16;
    if (at.bottom > visibleBottom) scrollRef.current?.scrollTo({ y: scrollY.current + at.bottom - visibleBottom, animated: true });
    else if (at.top < visibleTop) scrollRef.current?.scrollTo({ y: Math.max(0, scrollY.current - (visibleTop - at.top)), animated: true });
  }, [headerHeight, windowHeight, keyboardHeight, insets.bottom]);

  // The keyboard came up (or changed size): the cursor may be under it now.
  useEffect(() => {
    if (editorFocused) revealCaret();
  }, [editorFocused, revealCaret]);

  const onCaret = useCallback(
    (top: number, bottom: number) => {
      caret.current = { top, bottom };
      revealCaret();
    },
    [revealCaret],
  );

  // Opened from a chat reply: make (or reopen) its snippet and run it.
  const opened = route.params?.open;
  useEffect(() => {
    if (!opened) return;
    setActiveSnippet(newSnippet(opened.code, opened.language, opened.origin).id, { run: true });
    navigation.setParams({ open: undefined });
  }, [opened, navigation]);

  // Never empty: the first visit (or deleting the last snippet) starts a small example, already run.
  // Reads the store itself, since a chat reply may have just been added in the same pass.
  useEffect(() => {
    if (!opened && listSnippets().length === 0) setActiveSnippet(newSnippet(STARTER, "typescript").id, { run: true });
  }, [opened, snippets.length]);

  const askToFix = useCallback((draft: string, chatId: string | undefined) => navigation.navigate("Chat", { chatId, draft }), [navigation]);

  const remove = (snippet: Snippet) => confirm(`Delete "${snippet.title}"?`, "This can't be undone.", "Delete", () => deleteSnippet(snippet.id));

  return (
    <View style={styles.root}>
      <ScrollView
        ref={scrollRef}
        style={styles.root}
        contentInsetAdjustmentBehavior="never"
        contentContainerStyle={StyleSheet.flatten([
          styles.content,
          {
            paddingTop: headerHeight + 20,
            paddingBottom: insets.bottom + 32 + (keyboardHeight > 0 ? keyboardHeight + KEY_ROW_HEIGHT : 0),
          },
        ])}
        scrollIndicatorInsets={{ top: headerHeight, bottom: keyboardHeight }}
        keyboardShouldPersistTaps="handled"
        onScroll={(event) => (scrollY.current = event.nativeEvent.contentOffset.y)}
        scrollEventThrottle={16}
      >
        <Text style={styles.title} accessibilityRole="header">
          Playground
        </Text>
        <Text style={styles.subtitle}>Run TypeScript and JavaScript on this device. Tap Run on code in a chat to open it here.</Text>

        <View style={styles.chips}>
          {snippets.map((snippet) => (
            <Pressable
              key={snippet.id}
              onPress={() => setActiveSnippet(snippet.id)}
              onLongPress={() => remove(snippet)}
              style={[styles.chip, snippet.id === active?.id && styles.chipActive]}
              accessibilityRole="button"
              accessibilityState={{ selected: snippet.id === active?.id }}
              accessibilityHint="Long press to delete"
            >
              <Text style={[styles.chipLabel, snippet.id === active?.id && styles.chipLabelActive]} numberOfLines={1}>
                {snippet.title}
              </Text>
            </Pressable>
          ))}
          <Pressable
            onPress={() => setActiveSnippet(newSnippet("", active?.language ?? "typescript").id)}
            style={[styles.chip, styles.chipNew]}
            accessibilityRole="button"
            accessibilityLabel="New snippet"
          >
            <SymbolView name={PLUS} tintColor={colors.accent} size={13} />
            <Text style={[styles.chipLabel, styles.chipLabelNew]}>New</Text>
          </Pressable>
        </View>

        {active ? (
          <Editor
            key={`${active.id}:${runCount}`}
            snippet={active}
            onAskToFix={askToFix}
            editorRef={editorRef}
            onEditorFocus={setEditorFocused}
            onCaret={onCaret}
          />
        ) : null}

        <Settings />
      </ScrollView>
      {showKeys ? <KeyRow editor={editorRef} /> : null}
    </View>
  );
}

/** Keys a phone keyboard hides behind its symbol pages, in a row that sits on top of the keyboard. */
const KEYS: ({ label: string; text: string } | { label: string; command: EditorCommand; accessibilityLabel: string })[] = [
  { label: "⇥", command: "indent", accessibilityLabel: "Indent" },
  { label: "⇤", command: "dedent", accessibilityLabel: "Outdent" },
  ...["{", "}", "(", ")", "[", "]", ";", "=", "=>", '"', "'", "`", "<", ">", ":", ".", ",", "!", "&", "|", "+", "-", "*", "/"].map((text) => ({
    label: text,
    text,
  })),
  { label: "↶", command: "undo", accessibilityLabel: "Undo" },
  { label: "↷", command: "redo", accessibilityLabel: "Redo" },
];
const KEY_ROW_HEIGHT = 44;

function KeyRow({ editor }: { editor: RefObject<CodeEditorHandle | null> }) {
  return (
    <KeyboardStickyView style={styles.keyRow}>
      <ScrollView horizontal keyboardShouldPersistTaps="always" showsHorizontalScrollIndicator={false} contentContainerStyle={styles.keys}>
        {KEYS.map((key) => (
          <Pressable
            key={key.label}
            onPress={() => ("text" in key ? editor.current?.insert(key.text) : editor.current?.command(key.command))}
            style={({ pressed }) => [styles.key, pressed && styles.keyPressed]}
            accessibilityRole="button"
            accessibilityLabel={"text" in key ? key.text : key.accessibilityLabel}
          >
            <Text style={styles.keyLabel}>{key.label}</Text>
          </Pressable>
        ))}
      </ScrollView>
      <Pressable onPress={() => editor.current?.blur()} style={styles.keyDone} accessibilityRole="button" accessibilityLabel="Hide keyboard">
        <Text style={styles.keyDoneLabel}>Done</Text>
      </Pressable>
    </KeyboardStickyView>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: colors.canvas,
  },
  content: {
    paddingHorizontal: 16,
    gap: 14,
    maxWidth: 760,
    width: "100%",
    alignSelf: "center",
  },
  title: {
    color: colors.ink,
    fontSize: 28,
    fontWeight: "700",
    letterSpacing: -0.4,
  },
  subtitle: {
    color: colors.body,
    fontSize: 15,
    lineHeight: 21,
    marginTop: -6,
  },
  chips: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  chip: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    maxWidth: 180,
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 16,
    backgroundColor: colors.surface,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.hairline,
  },
  chipActive: {
    backgroundColor: colors.chip,
    borderColor: colors.accent,
  },
  chipNew: {
    borderStyle: "dashed",
    borderColor: colors.outline,
  },
  chipLabel: {
    color: colors.body,
    fontSize: 13,
    fontFamily: mono,
  },
  chipLabelActive: {
    color: colors.ink,
  },
  chipLabelNew: {
    color: colors.accent,
    fontFamily: undefined,
    fontWeight: "600",
  },
  editorCard: {
    backgroundColor: colors.codeBlock,
    borderRadius: 12,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.hairline,
    overflow: "hidden",
  },
  editorBar: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 8,
    paddingVertical: 6,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: colors.hairline,
  },
  segment: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
  },
  segmentActive: {
    backgroundColor: colors.chip,
  },
  segmentLabel: {
    color: colors.muted,
    fontSize: 13,
    fontWeight: "600",
  },
  segmentLabelActive: {
    color: colors.accent,
  },
  spacer: {
    flex: 1,
  },
  iconButton: {
    padding: 4,
  },
  keyRow: {
    position: "absolute",
    left: 0,
    right: 0,
    bottom: 0,
    height: KEY_ROW_HEIGHT,
    flexDirection: "row",
    alignItems: "center",
    backgroundColor: colors.surface,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: colors.hairline,
  },
  keys: {
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 8,
  },
  key: {
    minWidth: 34,
    height: 32,
    paddingHorizontal: 8,
    borderRadius: 7,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: colors.chip,
  },
  keyPressed: {
    backgroundColor: colors.outline,
  },
  keyLabel: {
    color: colors.ink,
    fontFamily: mono,
    fontSize: 16,
  },
  keyDone: {
    height: KEY_ROW_HEIGHT,
    paddingHorizontal: 14,
    justifyContent: "center",
    borderLeftWidth: StyleSheet.hairlineWidth,
    borderLeftColor: colors.hairline,
  },
  keyDoneLabel: {
    color: colors.accent,
    fontSize: 16,
    fontWeight: "600",
  },
  actions: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    flexWrap: "wrap",
  },
  runButton: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 18,
    paddingVertical: 10,
    borderRadius: 12,
    backgroundColor: colors.accent,
  },
  disabled: {
    opacity: 0.45,
  },
  runLabel: {
    color: colors.accentInk,
    fontSize: 15,
    fontWeight: "700",
  },
  fixButton: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 12,
    backgroundColor: colors.chip,
  },
  fixLabel: {
    color: colors.accent,
    fontSize: 15,
    fontWeight: "600",
  },
  output: {
    backgroundColor: colors.surface,
    borderRadius: 12,
    padding: 12,
    gap: 4,
  },
  outputStatus: {
    fontSize: 14,
    fontWeight: "700",
    marginBottom: 4,
  },
  line: {
    color: colors.ink,
    fontFamily: mono,
    fontSize: 13,
    lineHeight: 19,
  },
  ok: {
    color: colors.success,
  },
  fail: {
    color: colors.danger,
  },
  warn: {
    color: colors.syntaxNumber,
  },
  value: {
    color: colors.syntaxBuiltin,
  },
  muted: {
    color: colors.muted,
  },
  settings: {
    marginTop: 12,
    gap: 14,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: colors.hairline,
    paddingTop: 16,
  },
  settingsHeading: {
    color: colors.muted,
    fontSize: 13,
    fontWeight: "600",
  },
  settingRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
  },
  settingText: {
    flex: 1,
    gap: 3,
  },
  settingTitle: {
    color: colors.ink,
    fontSize: 15,
    fontWeight: "600",
  },
  settingBody: {
    color: colors.muted,
    fontSize: 13,
    lineHeight: 18,
  },
  exportRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  smallButton: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 8,
    backgroundColor: colors.chip,
  },
  smallButtonLabel: {
    color: colors.accent,
    fontSize: 13,
    fontWeight: "600",
  },
});
