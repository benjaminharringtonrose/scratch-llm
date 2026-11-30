import { SymbolView } from "expo-symbols";
import { Pressable } from "react-native";
import Animated, { useAnimatedStyle } from "react-native-reanimated";
import { useHeaderDrawer } from "@/navigation/drawerProgress";
import { colors } from "@/theme";

/** Fades and shrinks away while the drawer is open, since the drawer has its own New chat. */
export function NewChatButton({ onPress }: { onPress: () => void }) {
  const { progress, open } = useHeaderDrawer();
  const style = useAnimatedStyle(() => ({
    opacity: 1 - progress.value,
    transform: [{ scale: 1 - progress.value * 0.4 }, { rotate: `${progress.value * 90}deg` }],
  }));

  return (
    <Pressable
      onPress={onPress}
      disabled={open}
      hitSlop={8}
      accessibilityRole="button"
      accessibilityLabel="New chat"
      accessibilityElementsHidden={open}
    >
      <Animated.View style={style}>
        <SymbolView
          name={{ ios: "plus", android: "add", web: "add" }}
          tintColor={colors.accent}
          size={22}
        />
      </Animated.View>
    </Pressable>
  );
}
