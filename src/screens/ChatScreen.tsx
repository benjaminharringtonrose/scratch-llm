import {
  useDrawerStatus,
  type DrawerScreenProps,
} from "@react-navigation/drawer";
import { useHeaderHeight } from "@react-navigation/elements";
import { useFocusEffect } from "@react-navigation/native";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Alert,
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
import { shareChat } from "@/chats/share";
import {
  listChats,
  loadChat,
  newChatId,
  saveChat,
  type Message,
} from "@/chats/store";
import { Bubble } from "@/components/Bubble";
import { ReplyFeedbackBar } from "@/components/ReplyFeedbackBar";
import { ChatEmptyState } from "@/components/ChatEmptyState";
import {
  ChatScrollView,
  type KeyboardChatScrollViewRef,
} from "@/components/ChatScrollView";
import {
  Composer,
  COMPOSER_INPUT_ID,
  COMPOSER_PADDING_TOP,
  COMPOSER_SIZE,
} from "@/components/Composer";
import { NewChatButton } from "@/components/NewChatButton";
import { ShareChatButton } from "@/components/ShareChatButton";
import { generateReply, type GenerateOptions } from "@/llm/generate";
import {
  MAX_ATTEMPTS,
  checkReply,
  failureWords,
  type CodeCheck,
} from "@/playground/chatCode";
import { passed, problem } from "@/playground/sandbox";
import { getSettings } from "@/playground/settings";
import { record } from "@/playground/trainingLog";
import { useEngine } from "@/llm/engine";
import type { ChatTurn } from "@/llm/tokenizer";
import type { RootDrawerParamList } from "@/navigation/RootNavigator";
import { colors } from "@/theme";

/** Gap between the composer and the bottom safe area while the keyboard is open. */
const COMPOSER_GAP = 12;
/** Height of the text input plus its top padding: how far above the keyboard a drag may start. */
const COMPOSER_HEIGHT = 52;

export function ChatScreen({
  navigation,
  route,
}: DrawerScreenProps<RootDrawerParamList, "Chat">) {
  const routeChatId = route.params?.chatId;
  const routeDraft = route.params?.draft;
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
  // An empty chat has nothing to keep above the keyboard; lifting it would push the intro under
  // the header. ChatEmptyState moves itself instead, only as far as it must.
  const empty = messages.length === 0;
  const renderScrollComponent = useCallback(
    (props: ScrollViewProps) => (
      <ChatScrollView
        {...props}
        chatScrollViewRef={scrollRef}
        offset={lift}
        keyboardLiftBehavior={empty ? "never" : "always"}
      />
    ),
    [lift, empty],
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
      loaded.reduce(
        (max, message) => Math.max(max, Number(message.id) || 0),
        0,
      ) + 1;
    setMessages(loaded);
  }, [routeChatId, stop]);

  // "Ask Scratch to fix it" in the playground opens a chat with the question already written. The
  // draft is taken once (state adjusted during render), then cleared from the route.
  const [takenDraft, setTakenDraft] = useState<string | undefined>(undefined);
  if (routeDraft !== takenDraft) {
    setTakenDraft(routeDraft);
    if (routeDraft !== undefined) setDraft(routeDraft);
  }
  useEffect(() => {
    if (routeDraft !== undefined) navigation.setParams({ draft: undefined });
  }, [routeDraft, navigation]);

  const clear = useCallback(() => {
    navigation.setParams({ chatId: undefined });
  }, [navigation]);

  // iOS draws the glass behind a header item, so fading the button leaves the glass; remove it instead.
  const drawerOpen = useDrawerStatus() === "open";
  const shareable = messages.length > 0 && !busy;
  const share = useCallback(() => {
    const id = chatId.current;
    const title =
      listChats().find((chat) => chat.id === id)?.title ?? "Scratch chat";
    shareChat(title, messagesRef.current).catch((error: unknown) => {
      console.error(error);
      Alert.alert("Couldn't share this chat", String(error));
    });
  }, []);
  useFocusEffect(
    useCallback(() => {
      navigation.getParent()?.setOptions({
        headerRight: drawerOpen
          ? () => null
          : () => (
              <View
                style={[
                  styles.headerButtons,
                  messages.length > 0 && styles.headerButtonsPair,
                ]}
              >
                {messages.length > 0 ? (
                  <ShareChatButton onPress={share} disabled={!shareable} />
                ) : null}
                <NewChatButton onPress={clear} />
              </View>
            ),
      });
    }, [navigation, clear, drawerOpen, share, shareable, messages.length]),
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

    const setStatus = (status: string | undefined) => {
      if (generation.current !== token) return;
      setMessages((current) =>
        current.map((message) =>
          message.id === botId ? { ...message, status } : message,
        ),
      );
    };
    const logFailure = (reply: string, check: CodeCheck) => {
      if (passed(check.result) || check.result.unavailable) return;
      record({
        kind: "chat-failure",
        prompt: text,
        reply,
        language: check.language,
        code: check.code,
        status: check.result.status,
        problem: problem(check.result) ?? undefined,
      });
    };

    try {
      let reply = await generateReply(engine, history, options);
      if (generation.current !== token) return;
      if (getSettings().autoRetry) {
        // Check the reply's code, and write another reply while it fails, up to MAX_ATTEMPTS in all.
        setStatus("Checking the code…");
        const first = { reply, check: await checkReply(reply) };
        let check = first.check;
        let attempt = 1;
        while (
          check &&
          !passed(check.result) &&
          !check.result.unavailable &&
          attempt < MAX_ATTEMPTS
        ) {
          if (generation.current !== token) return;
          attempt += 1;
          setStatus(
            `The code ${failureWords(check.result)}. Writing another version (${attempt} of ${MAX_ATTEMPTS})…`,
          );
          const again = await generateReply(engine, history, options);
          if (generation.current !== token) return;
          const againCheck = await checkReply(again);
          if (!againCheck) continue;
          reply = again;
          check = againCheck;
        }
        if (generation.current !== token) return;
        if (first.check) logFailure(first.reply, first.check);
        if (first.check && check && passed(check.result) && attempt > 1) {
          record({
            kind: "retry-fix",
            prompt: text,
            reply: first.reply,
            language: first.check.language,
            code: first.check.code,
            status: first.check.result.status,
            problem: problem(first.check.result) ?? undefined,
            fixedReply: reply,
            fixedCode: check.code,
          });
          setStatus(
            `Rewritten: the first version ${failureWords(first.check.result).replace("has", "had")}.`,
          );
        } else if (
          check &&
          !passed(check.result) &&
          !check.result.unavailable
        ) {
          // None ran: show the first reply, whose badge says what went wrong.
          reply = first.reply;
          setStatus(undefined);
        } else {
          setStatus(undefined);
        }
      } else {
        // Checked in the background anyway, for the training log; the badges reuse the result.
        const answered = reply;
        checkReply(answered).then((check) => {
          if (check) logFailure(answered, check);
        });
      }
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
          ListEmptyComponent={
            <ChatEmptyState
              {...engineState}
              composerSpace={
                COMPOSER_PADDING_TOP + COMPOSER_SIZE + COMPOSER_GAP
              }
            />
          }
          renderItem={({ item, index }) => (
            <View>
              <Bubble
                message={item}
                pending={item.role === "bot" && item.text === "" && busy}
                context={
                  item.role === "bot"
                    ? {
                        streaming: busy && index === messages.length - 1,
                        chatId: chatId.current,
                        prompt:
                          messages[index - 1]?.role === "user"
                            ? messages[index - 1].text
                            : undefined,
                      }
                    : undefined
                }
              />
              {item.role === "bot" &&
              !item.synthetic &&
              item.text !== "" &&
              !(busy && index === messages.length - 1) ? (
                <ReplyFeedbackBar
                  messageId={item.id}
                  chatId={chatId.current}
                  thread={() => messagesRef.current.slice(0, index + 1)}
                />
              ) : null}
            </View>
          )}
        />

        <KeyboardStickyView offset={stickyOffset}>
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
  headerButtons: {
    flexDirection: "row",
    alignItems: "center",
    gap: 20,
  },
  // iOS draws the glass capsule tight around the buttons; give the pair room at both ends.
  headerButtonsPair: {
    paddingHorizontal: 8,
  },
});
