import { StyleSheet, Text, View } from "react-native";
import { colors } from "@/theme";

export function BlockDiagram() {
  return (
    <View style={styles.block}>
      <Text style={styles.label}>One block</Text>
      <View style={styles.row}>
        <Chip label="input" />
        <Arrow />
        <Chip label="norm" />
        <Arrow />
        <Chip label="attention" />
        <Arrow />
        <Chip label="add" />
      </View>
      <View style={styles.row}>
        <Chip label="norm" />
        <Arrow />
        <Chip label="SwiGLU MLP" />
        <Arrow />
        <Chip label="add" />
        <Arrow />
        <Chip label="output" />
      </View>
    </View>
  );
}

function Chip({ label }: { label: string }) {
  return (
    <View style={styles.chip}>
      <Text style={styles.chipText}>{label}</Text>
    </View>
  );
}

function Arrow() {
  return <Text style={styles.arrow}>→</Text>;
}

const styles = StyleSheet.create({
  block: {
    gap: 10,
    backgroundColor: colors.surface,
    borderRadius: 12,
    padding: 12,
  },
  label: {
    color: colors.muted,
    fontSize: 12,
    fontWeight: "600",
    letterSpacing: 0.4,
    textTransform: "uppercase",
  },
  row: {
    flexDirection: "row",
    flexWrap: "wrap",
    alignItems: "center",
    gap: 6,
  },
  chip: {
    backgroundColor: colors.chip,
    borderRadius: 8,
    paddingHorizontal: 8,
    paddingVertical: 6,
  },
  chipText: {
    color: colors.ink,
    fontSize: 13,
    fontWeight: "600",
  },
  arrow: {
    color: colors.accent,
    fontSize: 14,
  },
});
