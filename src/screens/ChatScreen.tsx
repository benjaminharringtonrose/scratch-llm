import { useDrawerStatus, type DrawerScreenProps } from "@react-navigation/drawer";
import { useHeaderHeight } from "@react-navigation/elements";
import { useFocusEffect } from "@react-navigation/native";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  FlatList,
  StyleSheet,
  useWindowDimensions,
  View,
  type ScrollViewProps,
} from "react-native";
import {
  KeyboardGestureArea,
  KeyboardStickyView,
} from "react-native-keyboard-controller";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { loadChat, newChatId, saveChat, type Message } from "@/chats/store";
import { Bubble } from "@/components/Bubble";
import { ChatEmptyState } from "@/components/ChatEmptyState";
import {
  ChatScrollView,
  type KeyboardChatScrollViewRef,
} from "@/components/ChatScrollView";
import { Composer, COMPOSER_INPUT_ID } from "@/components/Composer";
import { NewChatButton } from "@/components/NewChatButton";
import { Suggestions } from "@/components/Suggestions";
import { generateReply, type GenerateOptions } from "@/llm/generate";
import { useEngine } from "@/llm/engine";
import type { ChatTurn } from "@/llm/tokenizer";
import type { RootDrawerParamList } from "@/navigation/RootNavigator";
import { colors } from "@/theme";

const SUGGESTIONS = [
  "Why is the sky blue?",
  "What is a volcano?",
  "What is your name?",
  "Tell me a story about a cat",
];

/** Gap between the composer and the bottom safe area while the keyboard is open. */
const COMPOSER_GAP = 12;
/** Height of the text input plus its top padding: how far above the keyboard a drag may start. */
const COMPOSER_HEIGHT = 52;

export function ChatScreen({
  navigation,
  route,
}: DrawerScreenProps<RootDrawerParamList, "Chat">) {
  const routeChatId = route.params?.chatId;
  const headerHeight = useHeaderHeight();
  const engineState = useEngine();
  const { engine } = engineState;
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const scrollRef = useRef<KeyboardChatScrollViewRef | null>(null);
  const messageCount = useRef(0);
  const generation = useRef(0);
  const nextId = useRef(1);
  const busyRef = useRef(false);
  const chatId = useRef<string | undefined>(undefined);
  const messagesRef = useRef<Message[]>([]);
  const unsaved = useRef(false);

  const columnWidth = Math.min(width, 760);

  const scrollToLatest = (animated: boolean) => {
    messageCount.current = messages.length;
    requestAnimationFrame(() => {
      if (messageCount.current === 0) return;
      scrollRef.current?.scrollToEnd({ animated });
    });
  };

  // The composer sits in the layout above the bottom inset, so while the keyboard is open the
  // list and the composer both move by the keyboard height minus the part the inset already covers.
  const lift = Math.max(insets.bottom - COMPOSER_GAP, 0);
  const stickyOffset = useMemo(() => ({ closed: 0, opened: lift }), [lift]);
  const renderScrollComponent = useCallback(
    (props: ScrollViewProps) => (
      <ChatScrollView {...props} chatScrollViewRef={scrollRef} offset={lift} />
    ),
    [lift],
  );

  useEffect(() => {
    if (messages.length === 0) return;
    scrollToLatest(true);
  }, [messages.length]);

  const stop = useCallback(() => {
    generation.current += 1;
    busyRef.current = false;
    setBusy(false);
  }, []);

  useEffect(() => {
    messagesRef.current = messages;
    if (busy || !unsaved.current || !chatId.current) return;
    unsaved.current = false;
    saveChat(chatId.current, messages);
  }, [messages, busy]);

  useEffect(() => {
    if (routeChatId === chatId.current) return;
    if (unsaved.current && chatId.current) {
      saveChat(chatId.current, messagesRef.current);
    }
    unsaved.current = false;
    stop();
    const loaded = routeChatId ? loadChat(routeChatId) : [];
    chatId.current = routeChatId;
    nextId.current =
      loaded.reduce((max, message) => Math.max(max, Number(message.id) || 0), 0) + 1;
    setMessages(loaded);
  }, [routeChatId, stop]);

  const clear = useCallback(() => {
    navigation.setParams({ chatId: undefined });
  }, [navigation]);

  // iOS draws the glass behind a header item, so fading the button leaves the glass; remove it instead.
  const drawerOpen = useDrawerStatus() === "open";
  useFocusEffect(
    useCallback(() => {
      navigation.getParent()?.setOptions({
        headerRight: drawerOpen ? () => null : () => <NewChatButton onPress={clear} />,
      });
    }, [navigation, clear, drawerOpen]),
  );

  const send = async (raw: string) => {
    const text = raw.trim();
    if (!text || !engine || busyRef.current) return;
    const token = generation.current + 1;
    generation.current = token;
    busyRef.current = true;
    unsaved.current = true;
    if (!chatId.current) {
      chatId.current = newChatId();
      navigation.setParams({ chatId: chatId.current });
    }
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
      <KeyboardGestureArea
        interpolator="ios"
        offset={COMPOSER_HEIGHT}
        textInputNativeID={COMPOSER_INPUT_ID}
        style={[styles.column, { width: columnWidth }]}
      >
        <FlatList
          data={messages}
          keyExtractor={(item) => item.id}
          keyboardShouldPersistTaps="handled"
          renderScrollComponent={renderScrollComponent}
          scrollIndicatorInsets={{ top: headerHeight }}
          contentContainerStyle={[
            styles.transcript,
            { paddingTop: headerHeight + 18 },
            messages.length === 0 && styles.transcriptEmpty,
          ]}
          onContentSizeChange={() => scrollToLatest(false)}
          onLayout={() => scrollToLatest(false)}
          ListEmptyComponent={<ChatEmptyState {...engineState} />}
          renderItem={({ item }) => (
            <Bubble
              message={item}
              pending={item.role === "bot" && item.text === "" && busy}
            />
          )}
        />

        <KeyboardStickyView offset={stickyOffset}>
          {messages.length === 0 ? (
            <Suggestions
              items={SUGGESTIONS}
              disabled={busy || !engine}
              onPick={send}
            />
          ) : null}
          <Composer
            value={draft}
            onChangeText={setDraft}
            busy={busy}
            ready={!!engine}
            bottomPadding={Math.max(insets.bottom, COMPOSER_GAP)}
            onSend={() => send(draft)}
            onStop={stop}
          />
        </KeyboardStickyView>
      </KeyboardGestureArea>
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
});
