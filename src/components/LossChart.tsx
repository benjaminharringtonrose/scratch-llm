import { Pressable, StyleSheet, Text, View } from "react-native";
import { colors } from "@/theme";

type Bar = { loss: number; label: string };

const HEIGHT = 120;

/** One bar per evaluation, taller for higher loss. Tapping a bar selects it. */
export function LossChart({
  bars,
  selected,
  onSelect,
  start,
  end,
}: {
  bars: Bar[];
  selected: number;
  onSelect: (index: number) => void;
  start: string;
  end: string;
}) {
  const losses = bars.map((bar) => bar.loss);
  const high = Math.max(...losses);
  const low = Math.min(...losses);
  const span = Math.max(high - low, 1e-6);

  return (
    <View style={styles.chart}>
      <View style={styles.axis}>
        <Text style={styles.tick}>{high.toFixed(2)}</Text>
        <Text style={styles.tick}>{low.toFixed(2)}</Text>
      </View>
      <View style={styles.plot}>
        <View style={styles.bars}>
          {bars.map((bar, index) => (
            <Pressable
              key={index}
              style={styles.slot}
              onPress={() => onSelect(index)}
              accessibilityRole="button"
              accessibilityLabel={bar.label}
              accessibilityState={{ selected: index === selected }}
            >
              <View
                style={[
                  styles.bar,
                  { height: 8 + ((bar.loss - low) / span) * (HEIGHT - 8) },
                  index === selected && styles.barSelected,
                ]}
              />
            </Pressable>
          ))}
        </View>
        <View style={styles.footer}>
          <Text style={styles.tick}>{start}</Text>
          <Text style={styles.tick}>{end}</Text>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  chart: {
    flexDirection: "row",
    gap: 8,
    backgroundColor: colors.surface,
    borderRadius: 12,
    padding: 12,
  },
  axis: {
    height: HEIGHT,
    justifyContent: "space-between",
  },
  plot: {
    flex: 1,
    gap: 6,
  },
  bars: {
    height: HEIGHT,
    flexDirection: "row",
    alignItems: "flex-end",
  },
  slot: {
    flex: 1,
    height: HEIGHT,
    justifyContent: "flex-end",
    paddingHorizontal: 1,
  },
  bar: {
    borderRadius: 2,
    backgroundColor: colors.outline,
  },
  barSelected: {
    backgroundColor: colors.accent,
  },
  footer: {
    flexDirection: "row",
    justifyContent: "space-between",
  },
  tick: {
    color: colors.muted,
    fontSize: 12,
    fontVariant: ["tabular-nums"],
  },
});
