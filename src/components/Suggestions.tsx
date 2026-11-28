import { Pressable, StyleSheet, Text, View } from "react-native";
import { colors } from "@/theme";

export function Suggestions({
  items,
  disabled,
  onPick,
}: {
  items: string[];
  disabled: boolean;
  onPick: (text: string) => void;
}) {
  return (
    <View style={styles.row}>
      {items.map((item) => (
        <Pressable
          key={item}
          style={styles.chip}
          onPress={() => onPick(item)}
          disabled={disabled}
          accessibilityRole="button"
        >
          <Text style={styles.label}>{item}</Text>
        </Pressable>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  row: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
    paddingHorizontal: 16,
    paddingBottom: 10,
  },
  chip: {
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.outline,
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 7,
  },
  label: {
    color: colors.ink,
    fontSize: 13,
  },
});
