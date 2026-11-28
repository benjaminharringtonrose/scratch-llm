import { Pressable, StyleSheet, View } from "react-native";
import { colors } from "@/theme";

let openDrawer: (() => void) | null = null;

/** The menu lives on the parent stack, so the drawer registers the opener here. */
export function setOpenDrawer(opener: () => void) {
  openDrawer = opener;
}

export function MenuButton() {
  return (
    <Pressable
      onPress={() => openDrawer?.()}
      hitSlop={10}
      accessibilityRole="button"
      accessibilityLabel="Open menu"
      style={styles.button}
    >
      <View style={styles.bar} />
      <View style={styles.bar} />
      <View style={styles.bar} />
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
