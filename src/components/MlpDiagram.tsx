import { useState } from "react";
import { type LayoutChangeEvent, StyleSheet, Text, View } from "react-native";
import Svg, { Circle, Line, Path } from "react-native-svg";
import type { Manifest } from "@/llm/model";
import { colors } from "@/theme";

type Config = Manifest["config"];

const NETWORK_HEIGHT = 210;
const NODE_RADIUS = 5;
const SHOWN = { narrow: 6, wide: 12 };

/**
 * The MLP in one transformer block: a few circles stand for the shipped
 * model's widths, every line is one learned weight, and the hidden layer is
 * drawn wider because it is (dModel → dFf → dModel). Below it, what one hidden
 * unit computes in SwiGLU, and the SiLU curve that does the gating.
 */
export function MlpDiagram({ config }: { config: Config }) {
  const [width, setWidth] = useState(0);
  const onLayout = (event: LayoutChangeEvent) => setWidth(event.nativeEvent.layout.width);

  return (
    <View style={styles.card} onLayout={onLayout}>
      <Text style={styles.label}>The MLP in each block</Text>
      {width > 0 ? <Network width={width - 28} /> : <View style={{ height: NETWORK_HEIGHT }} />}
      <View style={styles.columns}>
        <ColumnLabel title="In" detail={`${n(config.dModel)} numbers`} />
        <ColumnLabel title="Hidden" detail={`${n(config.dFf)} units`} accent />
        <ColumnLabel title="Out" detail={`${n(config.dModel)} numbers`} />
      </View>
      <Text style={styles.caption}>
        Every line is a learned weight. The real layers are {n(config.dModel)},{" "}
        {n(config.dFf)}, and {n(config.dModel)} wide, so each block&apos;s MLP has{" "}
        {millions(3 * config.dModel * config.dFf)} weights: the In to Hidden lines twice (gate and
        value) and the Hidden to Out lines once.
      </Text>

      <View style={styles.divider} />
      <Text style={styles.label}>One hidden unit</Text>
      <View style={styles.unit}>
        <Chip text="In" />
        <Arrow />
        <View style={styles.branches}>
          <View style={styles.branch}>
            <Chip text="gate" />
            <Arrow />
            <Chip text="SiLU" accent />
          </View>
          <View style={styles.branch}>
            <Chip text="value" />
          </View>
        </View>
        <Arrow />
        <View style={styles.times}>
          <Text style={styles.timesText}>×</Text>
        </View>
        <Arrow />
        <Chip text="Out" />
      </View>
      <Text style={styles.caption}>
        Each hidden unit takes two weighted sums of the input, a gate and a value. The gate goes
        through SiLU and multiplies the value, so the unit can pass its value on, scale it, or
        nearly switch it off depending on the input. The Out layer adds up what all {n(config.dFf)}{" "}
        units passed on.
      </Text>

      {width > 0 ? <SiluPlot width={width - 28} /> : null}
      <Text style={styles.caption}>
        SiLU(x) = x × sigmoid(x). Large positive gates pass through almost unchanged; negative ones
        are squeezed toward zero.
      </Text>
    </View>
  );
}

function Network({ width }: { width: number }) {
  const xs = [width * 0.1, width * 0.5, width * 0.9];
  const column = (count: number, spacing: number) =>
    Array.from({ length: count }, (_, i) => NETWORK_HEIGHT / 2 + (i - (count - 1) / 2) * spacing);
  const narrow = column(SHOWN.narrow, 28);
  const wide = column(SHOWN.wide, 16.5);

  const lines = [];
  for (const [fromX, fromYs, toX, toYs] of [
    [xs[0], narrow, xs[1], wide],
    [xs[1], wide, xs[2], narrow],
  ] as const) {
    for (const y1 of fromYs) {
      for (const y2 of toYs) {
        lines.push(
          <Line
            key={`${fromX}-${y1}-${y2}`}
            x1={fromX}
            y1={y1}
            x2={toX}
            y2={y2}
            stroke={colors.outline}
            strokeWidth={0.75}
            strokeOpacity={0.55}
          />,
        );
      }
    }
  }

  return (
    <Svg width={width} height={NETWORK_HEIGHT}>
      {lines}
      {narrow.map((y) => (
        <Circle key={`in-${y}`} cx={xs[0]} cy={y} r={NODE_RADIUS} fill={colors.body} />
      ))}
      {wide.map((y) => (
        <Circle key={`hidden-${y}`} cx={xs[1]} cy={y} r={NODE_RADIUS} fill={colors.accent} />
      ))}
      {narrow.map((y) => (
        <Circle key={`out-${y}`} cx={xs[2]} cy={y} r={NODE_RADIUS} fill={colors.body} />
      ))}
    </Svg>
  );
}

function SiluPlot({ width }: { width: number }) {
  const height = 96;
  const [minX, maxX, minY, maxY] = [-6, 4, -0.6, 4];
  const px = (x: number) => ((x - minX) / (maxX - minX)) * width;
  const py = (y: number) => height - ((y - minY) / (maxY - minY)) * height;
  const points = Array.from({ length: 81 }, (_, i) => {
    const x = minX + ((maxX - minX) * i) / 80;
    const y = x / (1 + Math.exp(-x));
    return `${i === 0 ? "M" : "L"}${px(x).toFixed(1)},${py(y).toFixed(1)}`;
  });
  return (
    <Svg width={width} height={height} style={styles.plot}>
      <Line x1={0} y1={py(0)} x2={width} y2={py(0)} stroke={colors.hairline} strokeWidth={1} />
      <Line x1={px(0)} y1={0} x2={px(0)} y2={height} stroke={colors.hairline} strokeWidth={1} />
      <Path d={points.join(" ")} stroke={colors.accent} strokeWidth={2.5} fill="none" />
    </Svg>
  );
}

function ColumnLabel({ title, detail, accent }: { title: string; detail: string; accent?: boolean }) {
  return (
    <View style={styles.column}>
      <Text style={[styles.columnTitle, accent && styles.columnTitleAccent]}>{title}</Text>
      <Text style={styles.columnDetail}>{detail}</Text>
    </View>
  );
}

function Chip({ text, accent }: { text: string; accent?: boolean }) {
  return (
    <View style={[styles.chip, accent && styles.chipAccent]}>
      <Text style={[styles.chipText, accent && styles.chipTextAccent]}>{text}</Text>
    </View>
  );
}

function Arrow() {
  return <Text style={styles.arrow}>→</Text>;
}

function n(value: number) {
  return value.toLocaleString();
}

function millions(value: number) {
  return `${(value / 1e6).toFixed(1)} million`;
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderRadius: 14,
    padding: 14,
    gap: 10,
  },
  label: {
    color: colors.muted,
    fontSize: 12,
    fontWeight: "600",
    letterSpacing: 0.4,
    textTransform: "uppercase",
  },
  columns: {
    flexDirection: "row",
    justifyContent: "space-between",
  },
  column: {
    width: "33%",
    alignItems: "center",
  },
  columnTitle: {
    color: colors.ink,
    fontSize: 14,
    fontWeight: "600",
  },
  columnTitleAccent: {
    color: colors.accent,
  },
  columnDetail: {
    color: colors.muted,
    fontSize: 12,
  },
  caption: {
    color: colors.muted,
    fontSize: 13,
    lineHeight: 19,
  },
  divider: {
    height: StyleSheet.hairlineWidth,
    backgroundColor: colors.hairline,
    marginVertical: 4,
  },
  unit: {
    flexDirection: "row",
    alignItems: "center",
    flexWrap: "wrap",
    gap: 6,
  },
  branches: {
    gap: 6,
  },
  branch: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
  },
  chip: {
    backgroundColor: colors.chip,
    borderRadius: 6,
    paddingHorizontal: 8,
    paddingVertical: 4,
  },
  chipAccent: {
    backgroundColor: colors.accent,
  },
  chipText: {
    color: colors.ink,
    fontSize: 13,
    fontWeight: "600",
  },
  chipTextAccent: {
    color: colors.accentInk,
  },
  arrow: {
    color: colors.muted,
    fontSize: 14,
  },
  times: {
    width: 24,
    height: 24,
    borderRadius: 12,
    borderWidth: 1.5,
    borderColor: colors.accent,
    alignItems: "center",
    justifyContent: "center",
  },
  timesText: {
    color: colors.accent,
    fontSize: 15,
    fontWeight: "700",
    lineHeight: 18,
  },
  plot: {
    marginTop: 4,
  },
});
