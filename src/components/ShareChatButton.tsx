import { SymbolView } from "expo-symbols";
import { Pressable } from "react-native";
import Animated, { useAnimatedStyle } from "react-native-reanimated";
import { useHeaderDrawer } from "@/navigation/drawerProgress";
import { colors } from "@/theme";

/** Shares the open chat as a Markdown file. Fades with the drawer, like NewChatButton. */
export function ShareChatButton({ onPress, disabled }: { onPress: () => void; disabled?: boolean }) {
  const { progress, open } = useHeaderDrawer();
  const style = useAnimatedStyle(() => ({
    opacity: (1 - progress.value) * (disabled ? 0.35 : 1),
    transform: [{ scale: 1 - progress.value * 0.4 }],
  }));

  return (
    <Pressable
      onPress={onPress}
      disabled={open || disabled}
      hitSlop={8}
      accessibilityRole="button"
      accessibilityLabel="Share chat"
      accessibilityState={{ disabled: open || disabled }}
      accessibilityElementsHidden={open}
    >
      <Animated.View style={style}>
        <SymbolView
          name={{ ios: "square.and.arrow.up", android: "share", web: "download" }}
          tintColor={colors.accent}
          size={21}
        />
      </Animated.View>
    </Pressable>
  );
}
