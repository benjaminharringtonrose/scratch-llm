import { useHeaderHeight } from "@react-navigation/elements";
import { SymbolView } from "expo-symbols";
import { useFocusEffect, useNavigation } from "@react-navigation/native";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  FlatList,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  useWindowDimensions,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { useStoryEngine } from "@/llm/engine";
import { colors } from "@/theme";
import { generateReply, type GenerateOptions } from "@/llm/generate";
import type { ChatTurn } from "@/llm/tokenizer";

/** `synthetic` marks app-written placeholder text the model must not see as its own reply. */
type Message = {
  id: string;
  role: "user" | "bot";
  text: string;
  synthetic?: boolean;
};

const SUGGESTIONS = [
  "Hello",
  "How are you?",
  "What is your name?",
  "Tell me a story about a cat",
];

export function ChatScreen() {
  const navigation = useNavigation();
  const headerHeight = useHeaderHeight();
  const { engine, status, error } = useStoryEngine();
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const listRef = useRef<FlatList<Message>>(null);
  const messageCount = useRef(0);
  const generation = useRef(0);
  const nextId = useRef(1);
  const busyRef = useRef(false);

  const columnWidth = Math.min(width, 760);

  const scrollToLatest = (animated: boolean) => {
    messageCount.current = messages.length;
    requestAnimationFrame(() => {
      if (messageCount.current === 0) return;
      listRef.current?.scrollToEnd({ animated });
    });
  };

  useEffect(() => {
    if (messages.length === 0) return;
    scrollToLatest(true);
  }, [messages.length]);

  const stop = useCallback(() => {
    generation.current += 1;
    busyRef.current = false;
    setBusy(false);
  }, []);

  const clear = useCallback(() => {
    stop();
    setMessages([]);
  }, [stop]);

  useFocusEffect(
    useCallback(() => {
      navigation.getParent()?.setOptions({
        headerRight: () => <NewChatButton onPress={clear} />,
      });
    }, [navigation, clear]),
  );

  const send = async (raw: string) => {
    const text = raw.trim();
    if (!text || !engine || busyRef.current) return;
    const token = generation.current + 1;
    generation.current = token;
    busyRef.current = true;
    const userId = String(nextId.current++);
    const botId = String(nextId.current++);
    const history: ChatTurn[] = [
      ...messages
        .filter((message) => !message.synthetic && message.text.trim())
        .map(({ role, text: prior }) => ({ role, text: prior })),
      { role: "user", text },
    ];
    setMessages((current) => [
      ...current,
      { id: userId, role: "user", text },
      { id: botId, role: "bot", text: "" },
    ]);
    setDraft("");
    setBusy(true);

    const options: GenerateOptions = {
      yieldEach: true,
      shouldStop: () => generation.current !== token,
      onPartial: (partial) => {
        if (generation.current !== token) return;
        setMessages((current) =>
          current.map((message) =>
            message.id === botId ? { ...message, text: partial } : message,
          ),
        );
      },
    };

    try {
      const reply = await generateReply(engine, history, options);
      if (generation.current !== token) return;
      setMessages((current) =>
        current.map((message) =>
          message.id === botId
            ? {
                ...message,
                text: reply || "I do not have a reply for that yet.",
                synthetic: !reply,
              }
            : message,
        ),
      );
    } catch (error) {
      console.error(error);
      if (generation.current !== token) return;
      setMessages((current) =>
        current.map((message) =>
          message.id === botId
            ? {
                ...message,
                text: "Something went wrong while generating that.",
                synthetic: true,
              }
            : message,
        ),
      );
    } finally {
      if (generation.current === token) {
        busyRef.current = false;
        setBusy(false);
      }
    }
  };

  return (
    <View style={styles.root}>
      <KeyboardAvoidingView
        style={[styles.column, { width: columnWidth }]}
        behavior={Platform.OS === "ios" ? "padding" : undefined}
      >
        <FlatList
          ref={listRef}
          data={messages}
          keyExtractor={(item) => item.id}
          keyboardShouldPersistTaps="handled"
          automaticallyAdjustKeyboardInsets
          contentInsetAdjustmentBehavior="never"
          scrollIndicatorInsets={{ top: headerHeight }}
          contentContainerStyle={[
            styles.transcript,
            { paddingTop: headerHeight + 18 },
            messages.length === 0 && styles.transcriptEmpty,
          ]}
          onContentSizeChange={() => scrollToLatest(false)}
          onLayout={() => scrollToLatest(false)}
          ListEmptyComponent={
            <View style={styles.empty}>
              <Text style={styles.emptyTitle}>
                {status === "error"
                  ? "The model did not load."
                  : "A tiny story model, on this device."}
              </Text>
              <Text style={styles.emptyBody}>
                {status === "error"
                  ? error
                  : status === "loading"
                    ? "Loading the story model…"
                    : "Scratch is a small transformer trained from scratch on everyday conversations and TinyStories. It answers on this device, one word at a time."}
              </Text>
              {engine ? (
                <Text style={styles.emptyMeta}>
                  {`${engine.config.nLayers} layers · ${engine.config.nHeads} heads · ${engine.paramCount.toLocaleString()} weights · ${engine.runtime === "executorch" ? "ExecuTorch" : "JavaScript"}`}
                </Text>
              ) : null}
            </View>
          }
          renderItem={({ item }) => (
            <Bubble
              message={item}
              pending={item.role === "bot" && item.text === "" && busy}
            />
          )}
        />

        {messages.length === 0 ? (
          <View style={styles.suggestions}>
            {SUGGESTIONS.map((suggestion) => (
              <Pressable
                key={suggestion}
                style={styles.chip}
                onPress={() => send(suggestion)}
                disabled={busy || !engine}
                accessibilityRole="button"
              >
                <Text style={styles.chipText}>{suggestion}</Text>
              </Pressable>
            ))}
          </View>
        ) : null}

        <View
          style={[
            styles.composer,
            { paddingBottom: Math.max(insets.bottom, 12) },
          ]}
        >
          <TextInput
            value={draft}
            onChangeText={setDraft}
            placeholder="Message Scratch"
            placeholderTextColor={colors.placeholder}
            style={styles.input}
            editable={!busy && !!engine}
            returnKeyType="send"
            onSubmitEditing={() => send(draft)}
            accessibilityLabel="Message"
          />
          <Pressable
            style={[
              styles.send,
              (!draft.trim() || !engine) && !busy && styles.sendDisabled,
            ]}
            onPress={() => (busy ? stop() : send(draft))}
            accessibilityRole="button"
            accessibilityLabel={busy ? "Stop generating" : "Send message"}
          >
            <Text style={styles.sendLabel}>{busy ? "■" : "↑"}</Text>
          </Pressable>
        </View>
      </KeyboardAvoidingView>
    </View>
  );
}

function NewChatButton({ onPress }: { onPress: () => void }) {
  return (
    <Pressable
      onPress={onPress}
      hitSlop={8}
      accessibilityRole="button"
      accessibilityLabel="New chat"
    >
      <SymbolView
        name={{ ios: "plus", android: "add", web: "add" }}
        tintColor={colors.accent}
        size={22}
      />
    </Pressable>
  );
}

function Bubble({ message, pending }: { message: Message; pending: boolean }) {
  const mine = message.role === "user";
  return (
    <View style={[styles.bubbleRow, mine && styles.bubbleRowMine]}>
      {!mine ? (
        <View style={styles.avatar}>
          <Text style={styles.avatarLabel}>S</Text>
        </View>
      ) : null}
      <View
        style={[styles.bubble, mine ? styles.userBubble : styles.botBubble]}
      >
        <Text style={styles.bubbleText}>{pending ? "…" : message.text}</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: colors.canvas,
    alignItems: "center",
  },
  column: {
    flex: 1,
    maxWidth: 760,
  },
  transcript: {
    paddingHorizontal: 16,
    paddingVertical: 18,
    gap: 12,
  },
  transcriptEmpty: {
    flexGrow: 1,
  },
  empty: {
    flex: 1,
    justifyContent: "center",
    paddingHorizontal: 12,
    paddingVertical: 48,
    gap: 10,
  },
  emptyTitle: {
    color: colors.ink,
    fontSize: 28,
    lineHeight: 34,
    fontWeight: "600",
    letterSpacing: -0.6,
  },
  emptyBody: {
    color: colors.muted,
    fontSize: 16,
    lineHeight: 23,
  },
  emptyMeta: {
    color: colors.muted,
    fontSize: 13,
    lineHeight: 18,
  },
  bubbleRow: {
    flexDirection: "row",
    alignItems: "flex-end",
    gap: 8,
  },
  bubbleRowMine: {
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
  userBubble: {
    backgroundColor: colors.userBubble,
    borderBottomRightRadius: 5,
  },
  botBubble: {
    backgroundColor: colors.botBubble,
    borderBottomLeftRadius: 5,
  },
  bubbleText: {
    color: colors.ink,
    fontSize: 16,
    lineHeight: 22,
  },
  suggestions: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
    paddingHorizontal: 16,
    paddingBottom: 10,
  },
  chip: {
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.outline,
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 7,
  },
  chipText: {
    color: colors.ink,
    fontSize: 13,
  },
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
