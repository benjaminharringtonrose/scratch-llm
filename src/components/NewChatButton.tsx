import { SymbolView } from "expo-symbols";
import { Pressable } from "react-native";
import { colors } from "@/theme";

export function NewChatButton({ onPress }: { onPress: () => void }) {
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
