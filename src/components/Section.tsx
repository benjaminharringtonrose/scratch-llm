import type { ReactNode } from "react";
import { StyleSheet, Text, View } from "react-native";
import { colors } from "@/theme";

export function Section({
  title,
  children,
  id,
  onPlace,
}: {
  title: string;
  children: ReactNode;
  id?: string;
  /** Reports where the section sits in its scroll view, for jumping to it. */
  onPlace?: (id: string, y: number) => void;
}) {
  return (
    <View
      style={styles.section}
      onLayout={id && onPlace ? (event) => onPlace(id, event.nativeEvent.layout.y) : undefined}
    >
      <Text style={styles.sectionTitle} accessibilityRole="header">
        {title}
      </Text>
      {children}
    </View>
  );
}

const styles = StyleSheet.create({
  section: {
    gap: 12,
  },
  sectionTitle: {
    color: colors.ink,
    fontSize: 20,
    fontWeight: "600",
    letterSpacing: -0.3,
  },
});
