import {
  DrawerContentScrollView,
  DrawerItem,
  type DrawerContentComponentProps,
} from "@react-navigation/drawer";
import { DrawerActions } from "@react-navigation/native";
import { SymbolView } from "expo-symbols";
import type { ComponentProps } from "react";
import { Alert, Platform, Pressable, StyleSheet, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { deleteChat, useChatList, type ChatSummary } from "@/chats/store";
import { Logo } from "@/components/Logo";
import { setToggleDrawer } from "@/components/MenuButton";
import { useMirrorDrawerProgress } from "@/navigation/drawerProgress";
import { colors } from "@/theme";

const itemColors = {
  activeTintColor: colors.ink,
  inactiveTintColor: colors.body,
  activeBackgroundColor: colors.drawerActive,
  labelStyle: { fontSize: 16, fontWeight: "600" as const },
  style: { borderRadius: 10 },
};

/** Room for the header's menu button, which sits over the top of the drawer. */
const HEADER_CLEARANCE = 62;

function drawerIcon(name: ComponentProps<typeof SymbolView>["name"]) {
  return function DrawerIcon({ color }: { color: string }) {
    return <SymbolView name={name} tintColor={color} size={20} />;
  };
}

const newChatIcon = drawerIcon({ ios: "square.and.pencil", android: "edit_square", web: "edit_square" });
const howItWorksIcon = drawerIcon({ ios: "lightbulb", android: "lightbulb", web: "lightbulb" });
const learnIcon = drawerIcon({ ios: "chart.line.uptrend.xyaxis", android: "trending_up", web: "trending_up" });
const playgroundIcon = drawerIcon({ ios: "chevron.left.forwardslash.chevron.right", android: "code", web: "code" });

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
  setToggleDrawer(() => navigation.dispatch(DrawerActions.toggleDrawer()));
  useMirrorDrawerProgress();
  const insets = useSafeAreaInsets();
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
    <DrawerContentScrollView
      {...props}
      contentContainerStyle={{ paddingTop: insets.top + HEADER_CLEARANCE }}
    >
      <View style={styles.brand} accessibilityRole="header">
        <Logo size={30} />
        <Text style={styles.brandName}>Scratch</Text>
      </View>
      <DrawerItem
        {...itemColors}
        label="New chat"
        icon={newChatIcon}
        focused={current.name === "Chat" && !currentChatId}
        onPress={() => openChat()}
      />
      <DrawerItem
        {...itemColors}
        label="How it works"
        icon={howItWorksIcon}
        focused={current.name === "HowItWorks"}
        onPress={() => navigation.navigate("HowItWorks")}
      />
      <DrawerItem
        {...itemColors}
        label="Watch it learn"
        icon={learnIcon}
        focused={current.name === "Learn"}
        onPress={() => navigation.navigate("Learn")}
      />
      <DrawerItem
        {...itemColors}
        label="Playground"
        icon={playgroundIcon}
        focused={current.name === "Playground"}
        onPress={() => navigation.navigate("Playground")}
      />

      {chats.length > 0 ? (
        <>
          <View style={styles.divider} />
          <Text style={styles.heading} accessibilityRole="header">
            Recent
          </Text>
        </>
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
              <SymbolView
                name={{ ios: "bubble.left", android: "chat_bubble", web: "chat_bubble" }}
                tintColor={active ? colors.ink : colors.muted}
                size={17}
                style={styles.chatIcon}
              />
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
  brand: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    marginTop: 8,
    marginBottom: 14,
    marginHorizontal: 22,
  },
  brandName: {
    color: colors.ink,
    fontSize: 22,
    fontWeight: "700",
    letterSpacing: -0.3,
  },
  divider: {
    height: StyleSheet.hairlineWidth,
    backgroundColor: colors.hairline,
    marginTop: 12,
    marginHorizontal: 22,
  },
  heading: {
    color: colors.muted,
    fontSize: 13,
    fontWeight: "600",
    marginTop: 14,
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
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
    paddingVertical: 11,
    paddingLeft: 16,
  },
  chatIcon: {
    width: 20,
    height: 20,
  },
  title: {
    flex: 1,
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
