import { useEffect, useRef } from "react";
import { Pressable, ScrollView, StyleSheet, Text, type ScrollViewInstance } from "react-native";
import { colors } from "@/theme";

export type SectionLink = { id: string; label: string };

/** A sideways row of chips, one per section; the active one follows the reader. */
export function SectionNav({
  sections,
  active,
  onSelect,
}: {
  sections: SectionLink[];
  active: string;
  onSelect: (id: string) => void;
}) {
  const row = useRef<ScrollViewInstance>(null);
  const chipX = useRef<Record<string, number>>({});

  useEffect(() => {
    const x = chipX.current[active];
    if (x !== undefined) row.current?.scrollTo({ x: Math.max(0, x - 20), animated: true });
  }, [active]);

  return (
    <ScrollView
      ref={row}
      horizontal
      showsHorizontalScrollIndicator={false}
      contentContainerStyle={styles.row}
      accessibilityRole="tablist"
    >
      {sections.map((section) => {
        const selected = section.id === active;
        return (
          <Pressable
            key={section.id}
            onLayout={(event) => {
              chipX.current[section.id] = event.nativeEvent.layout.x;
            }}
            onPress={() => onSelect(section.id)}
            style={({ pressed }) => [styles.chip, selected && styles.chipActive, pressed && styles.chipPressed]}
            accessibilityRole="tab"
            accessibilityState={{ selected }}
          >
            <Text style={[styles.label, selected && styles.labelActive]}>{section.label}</Text>
          </Pressable>
        );
      })}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  row: {
    gap: 8,
    paddingHorizontal: 20,
    paddingVertical: 10,
  },
  chip: {
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 16,
    backgroundColor: colors.surface,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.hairline,
  },
  chipActive: {
    backgroundColor: colors.chip,
    borderColor: colors.accent,
  },
  chipPressed: {
    opacity: 0.7,
  },
  label: {
    color: colors.body,
    fontSize: 13,
    fontWeight: "600",
  },
  labelActive: {
    color: colors.ink,
  },
});
