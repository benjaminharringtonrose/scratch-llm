import {
  DrawerContentScrollView,
  DrawerItem,
  type DrawerContentComponentProps,
} from "@react-navigation/drawer";
import { DrawerActions } from "@react-navigation/native";
import { SymbolView } from "expo-symbols";
import { Alert, Platform, Pressable, StyleSheet, Text, View } from "react-native";
import { deleteChat, useChatList, type ChatSummary } from "@/chats/store";
import { setOpenDrawer } from "@/components/MenuButton";
import { colors } from "@/theme";

const itemColors = {
  activeTintColor: colors.ink,
  inactiveTintColor: colors.body,
  activeBackgroundColor: colors.drawerActive,
  labelStyle: { fontSize: 16, fontWeight: "600" as const },
  style: { borderRadius: 10 },
};

function confirmDelete(chat: ChatSummary, onConfirm: () => void) {
  const message = `Delete "${chat.title}"?`;
  if (Platform.OS === "web") {
    if (globalThis.confirm(message)) onConfirm();
    return;
  }
  Alert.alert(message, "This cannot be undone.", [
    { text: "Cancel", style: "cancel" },
    { text: "Delete", style: "destructive", onPress: onConfirm },
  ]);
}

export function ChatDrawer(props: DrawerContentComponentProps) {
  const { navigation, state } = props;
  setOpenDrawer(() => navigation.dispatch(DrawerActions.openDrawer()));
  const chats = useChatList();
  const current = state.routes[state.index];
  const currentChatId =
    current.name === "Chat"
      ? (current.params as { chatId?: string } | undefined)?.chatId
      : undefined;

  const openChat = (chatId?: string) => {
    navigation.navigate("Chat", { chatId });
    navigation.dispatch(DrawerActions.closeDrawer());
  };

  const remove = (chat: ChatSummary) =>
    confirmDelete(chat, () => {
      deleteChat(chat.id);
      if (chat.id === currentChatId) navigation.navigate("Chat", { chatId: undefined });
    });

  return (
    <DrawerContentScrollView {...props}>
      <DrawerItem
        {...itemColors}
        label="New chat"
        focused={current.name === "Chat" && !currentChatId}
        onPress={() => openChat()}
      />
      <DrawerItem
        {...itemColors}
        label="How it works"
        focused={current.name === "HowItWorks"}
        onPress={() => navigation.navigate("HowItWorks")}
      />
      <DrawerItem
        {...itemColors}
        label="Watch it learn"
        focused={current.name === "Learn"}
        onPress={() => navigation.navigate("Learn")}
      />

      {chats.length > 0 ? (
        <Text style={styles.heading} accessibilityRole="header">
          Recent
        </Text>
      ) : null}
      {chats.map((chat) => {
        const active = chat.id === currentChatId;
        return (
          <View key={chat.id} style={[styles.row, active && styles.rowActive]}>
            <Pressable
              style={styles.rowLabel}
              onPress={() => openChat(chat.id)}
              accessibilityRole="button"
              accessibilityState={{ selected: active }}
            >
              <Text
                style={[styles.title, active && styles.titleActive]}
                numberOfLines={1}
              >
                {chat.title}
              </Text>
            </Pressable>
            <Pressable
              style={styles.delete}
              onPress={() => remove(chat)}
              hitSlop={6}
              accessibilityRole="button"
              accessibilityLabel={`Delete ${chat.title}`}
            >
              <SymbolView
                name={{ ios: "xmark", android: "close", web: "close" }}
                tintColor={colors.muted}
                size={13}
              />
            </Pressable>
          </View>
        );
      })}
    </DrawerContentScrollView>
  );
}

const styles = StyleSheet.create({
  heading: {
    color: colors.muted,
    fontSize: 13,
    fontWeight: "600",
    marginTop: 18,
    marginBottom: 4,
    marginHorizontal: 22,
  },
  row: {
    flexDirection: "row",
    alignItems: "center",
    marginHorizontal: 10,
    borderRadius: 10,
  },
  rowActive: {
    backgroundColor: colors.drawerActive,
  },
  rowLabel: {
    flex: 1,
    paddingVertical: 11,
    paddingLeft: 12,
  },
  title: {
    color: colors.body,
    fontSize: 15,
  },
  titleActive: {
    color: colors.ink,
  },
  delete: {
    paddingHorizontal: 12,
    paddingVertical: 11,
  },
});
