import { Pressable, StyleSheet } from "react-native";
import Animated, { interpolate, useAnimatedStyle } from "react-native-reanimated";
import { useHeaderDrawer } from "@/navigation/drawerProgress";
import { colors } from "@/theme";

let toggleDrawer: (() => void) | null = null;

/** The menu lives on the parent stack, so the drawer registers its toggle here. */
export function setToggleDrawer(toggle: () => void) {
  toggleDrawer = toggle;
}

const BAR_OFFSET = 6;

/** Three bars that fold into an X as the drawer opens. */
export function MenuButton() {
  const { progress, open } = useHeaderDrawer();

  const top = useAnimatedStyle(() => ({
    transform: [
      { translateY: progress.value * BAR_OFFSET },
      { rotate: `${progress.value * 45}deg` },
    ],
  }));
  const middle = useAnimatedStyle(() => ({
    opacity: interpolate(progress.value, [0, 0.5], [1, 0], "clamp"),
    transform: [{ scaleX: 1 - progress.value }],
  }));
  const bottom = useAnimatedStyle(() => ({
    transform: [
      { translateY: -progress.value * BAR_OFFSET },
      { rotate: `${-progress.value * 45}deg` },
    ],
  }));

  return (
    <Pressable
      onPress={() => toggleDrawer?.()}
      hitSlop={10}
      accessibilityRole="button"
      accessibilityLabel={open ? "Close menu" : "Open menu"}
      style={styles.button}
    >
      <Animated.View style={[styles.bar, top]} />
      <Animated.View style={[styles.bar, middle]} />
      <Animated.View style={[styles.bar, bottom]} />
    </Pressable>
  );
}

const styles = StyleSheet.create({
  button: {
    width: 32,
    height: 32,
    justifyContent: "center",
    alignItems: "center",
    gap: 4,
  },
  bar: {
    height: 2,
    borderRadius: 1,
    backgroundColor: colors.accent,
    width: 20,
  },
});
