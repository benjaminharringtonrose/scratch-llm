import type { ReactNode } from "react";
import { StyleSheet, Text, View } from "react-native";
import type { Manifest } from "@/llm/model";
import { colors } from "@/theme";

type Config = Manifest["config"];

const EXAMPLE_PIECES = ["What", " is", " the", " sun", "?"];
const EXAMPLE_NEXT: [string, number][] = [
  [" The", 0.46],
  [" A", 0.21],
  [" It", 0.12],
  [" Our", 0.05],
];

/** The whole model top to bottom, drawn from the shipped manifest. */
export function ModelDiagram({ config }: { config: Config }) {
  const headSize = config.dModel / config.nHeads;
  const kvWidth = config.nKvHeads * headSize;
  const embedding = config.vocabSize * config.dModel;
  const attention = 2 * config.dModel * config.dModel + 2 * config.dModel * kvWidth;
  const mlp = 3 * config.dModel * config.dFf;
  const share = {
    table: embedding,
    attention: attention * config.nLayers,
    mlp: mlp * config.nLayers,
  };
  const total = share.table + share.attention + share.mlp;

  return (
    <View style={styles.card}>
      <Stage label="Your message, as pieces">
        <View style={styles.pieces}>
          {EXAMPLE_PIECES.map((piece, index) => (
            <View key={index} style={styles.piece}>
              <Text style={styles.pieceText}>{piece.replace(" ", "·")}</Text>
            </View>
          ))}
        </View>
      </Stage>
      <Connector label={`each piece becomes ${n(config.dModel)} numbers`} />

      <Box title="Token table" detail={`${n(config.vocabSize)} pieces × ${n(config.dModel)} numbers`} />
      <Connector />

      <View style={styles.stack}>
        <View style={[styles.stackShadow, styles.stackShadowFar]} />
        <View style={[styles.stackShadow, styles.stackShadowNear]} />
        <View style={styles.block}>
          <View style={styles.blockHeader}>
            <Text style={styles.blockTitle}>Transformer block</Text>
            <View style={styles.badge}>
              <Text style={styles.badgeText}>× {config.nLayers}</Text>
            </View>
          </View>

          <Step name="RMSNorm" />
          <View style={styles.inner}>
            <Text style={styles.innerTitle}>Attention</Text>
            <Text style={styles.innerDetail}>
              {config.nHeads} query heads share {config.nKvHeads} key/value heads · rotary positions
            </Text>
            <Heads groups={config.nKvHeads} perGroup={config.nHeads / config.nKvHeads} />
          </View>
          <Residual />

          <Step name="RMSNorm" />
          <View style={styles.inner}>
            <Text style={styles.innerTitle}>SwiGLU MLP</Text>
            <Text style={styles.innerDetail}>
              {n(config.dModel)} → {n(config.dFf)} → {n(config.dModel)} numbers
            </Text>
            <Widths narrow={config.dModel} wide={config.dFf} />
          </View>
          <Residual />
        </View>
      </View>
      <Connector />

      <Box title="RMSNorm, then the token table again" detail={`one score for each of ${n(config.vocabSize)} pieces`} />
      <Connector label="softmax" />

      <Stage label="Next piece (for example)">
        {EXAMPLE_NEXT.map(([piece, p]) => (
          <View key={piece} style={styles.probRow}>
            <Text style={styles.probPiece}>{piece.replace(" ", "·")}</Text>
            <View style={styles.probTrack}>
              <View style={[styles.probFill, { width: `${p * 100}%` }]} />
            </View>
            <Text style={styles.probValue}>{Math.round(p * 100)}%</Text>
          </View>
        ))}
      </Stage>

      <View style={styles.params}>
        <Text style={styles.stageLabel}>Where the {millions(total)} parameters are</Text>
        <View style={styles.paramBar}>
          <View style={[styles.paramPart, { flex: share.table, backgroundColor: colors.muted }]} />
          <View style={[styles.paramPart, { flex: share.attention, backgroundColor: colors.ink }]} />
          <View style={[styles.paramPart, { flex: share.mlp, backgroundColor: colors.accent }]} />
        </View>
        <Legend color={colors.muted} label="Token table" value={share.table} total={total} />
        <Legend color={colors.ink} label="Attention" value={share.attention} total={total} />
        <Legend color={colors.accent} label="MLP" value={share.mlp} total={total} />
      </View>
    </View>
  );
}

function n(value: number) {
  return value.toLocaleString();
}

function millions(value: number) {
  return `${(value / 1e6).toFixed(1)}M`;
}

function Stage({ label, children }: { label: string; children: ReactNode }) {
  return (
    <View style={styles.stage}>
      <Text style={styles.stageLabel}>{label}</Text>
      {children}
    </View>
  );
}

function Box({ title, detail }: { title: string; detail: string }) {
  return (
    <View style={styles.box}>
      <Text style={styles.boxTitle}>{title}</Text>
      <Text style={styles.boxDetail}>{detail}</Text>
    </View>
  );
}

function Connector({ label }: { label?: string }) {
  return (
    <View style={styles.connector}>
      <View style={styles.connectorLine} />
      {label ? <Text style={styles.connectorLabel}>{label}</Text> : null}
    </View>
  );
}

function Step({ name }: { name: string }) {
  return (
    <View style={styles.step}>
      <Text style={styles.stepText}>{name}</Text>
    </View>
  );
}

function Residual() {
  return (
    <View style={styles.residual}>
      <View style={styles.plus}>
        <Text style={styles.plusText}>+</Text>
      </View>
      <Text style={styles.residualText}>added back onto the vector</Text>
    </View>
  );
}

/** Query heads as dots, grouped around the key/value head they share. */
function Heads({ groups, perGroup }: { groups: number; perGroup: number }) {
  return (
    <View style={styles.heads}>
      {Array.from({ length: groups }, (_, group) => (
        <View key={group} style={styles.headGroup}>
          <View style={styles.headDots}>
            {Array.from({ length: perGroup }, (_, head) => (
              <View key={head} style={styles.queryHead} />
            ))}
          </View>
          <View style={styles.kvHead} />
        </View>
      ))}
    </View>
  );
}

function Widths({ narrow, wide }: { narrow: number; wide: number }) {
  const scale = (value: number) => `${(value / wide) * 100}%` as const;
  return (
    <View style={styles.widths}>
      <View style={[styles.widthBar, { width: scale(narrow) }]} />
      <View style={[styles.widthBar, styles.widthWide, { width: scale(wide) }]} />
      <View style={[styles.widthBar, { width: scale(narrow) }]} />
    </View>
  );
}

function Legend({ color, label, value, total }: { color: string; label: string; value: number; total: number }) {
  return (
    <View style={styles.legend}>
      <View style={[styles.legendSwatch, { backgroundColor: color }]} />
      <Text style={styles.legendLabel}>{label}</Text>
      <Text style={styles.legendValue}>
        {millions(value)} · {Math.round((value / total) * 100)}%
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.surface,
    borderRadius: 14,
    padding: 14,
  },
  stage: {
    gap: 8,
  },
  stageLabel: {
    color: colors.muted,
    fontSize: 12,
    fontWeight: "600",
    letterSpacing: 0.4,
    textTransform: "uppercase",
  },
  pieces: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 4,
  },
  piece: {
    backgroundColor: colors.chip,
    borderRadius: 6,
    paddingHorizontal: 7,
    paddingVertical: 4,
  },
  pieceText: {
    color: colors.ink,
    fontSize: 14,
    fontVariant: ["tabular-nums"],
  },
  connector: {
    flexDirection: "row",
    alignItems: "center",
    height: 26,
    paddingLeft: 18,
    gap: 10,
  },
  connectorLine: {
    width: 2,
    height: "100%",
    backgroundColor: colors.accent,
    borderRadius: 1,
  },
  connectorLabel: {
    color: colors.muted,
    fontSize: 12,
  },
  box: {
    backgroundColor: colors.chip,
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    gap: 2,
  },
  boxTitle: {
    color: colors.ink,
    fontSize: 15,
    fontWeight: "600",
  },
  boxDetail: {
    color: colors.muted,
    fontSize: 13,
  },
  stack: {
    paddingTop: 8,
    paddingRight: 8,
  },
  stackShadow: {
    position: "absolute",
    left: 0,
    bottom: 0,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: colors.outline,
  },
  stackShadowFar: {
    top: 0,
    right: 0,
    left: 8,
    bottom: 8,
    opacity: 0.4,
  },
  stackShadowNear: {
    top: 4,
    right: 4,
    left: 4,
    bottom: 4,
    opacity: 0.7,
  },
  block: {
    backgroundColor: colors.canvas,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: colors.outline,
    padding: 12,
    gap: 8,
  },
  blockHeader: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  blockTitle: {
    color: colors.ink,
    fontSize: 15,
    fontWeight: "700",
  },
  badge: {
    backgroundColor: colors.accent,
    borderRadius: 999,
    paddingHorizontal: 9,
    paddingVertical: 3,
  },
  badgeText: {
    color: colors.accentInk,
    fontSize: 13,
    fontWeight: "700",
  },
  step: {
    alignSelf: "flex-start",
    borderRadius: 6,
    borderWidth: 1,
    borderColor: colors.outline,
    paddingHorizontal: 8,
    paddingVertical: 3,
  },
  stepText: {
    color: colors.body,
    fontSize: 12,
    fontWeight: "600",
  },
  inner: {
    backgroundColor: colors.botBubble,
    borderRadius: 10,
    padding: 10,
    gap: 4,
  },
  innerTitle: {
    color: colors.ink,
    fontSize: 14,
    fontWeight: "600",
  },
  innerDetail: {
    color: colors.muted,
    fontSize: 12,
    lineHeight: 17,
  },
  heads: {
    flexDirection: "row",
    justifyContent: "space-between",
    marginTop: 6,
  },
  headGroup: {
    alignItems: "center",
    gap: 5,
  },
  headDots: {
    flexDirection: "row",
    gap: 3,
  },
  queryHead: {
    width: 9,
    height: 9,
    borderRadius: 5,
    backgroundColor: colors.accent,
  },
  kvHead: {
    width: 30,
    height: 7,
    borderRadius: 3,
    backgroundColor: colors.body,
  },
  widths: {
    alignItems: "center",
    gap: 3,
    marginTop: 6,
  },
  widthBar: {
    height: 7,
    borderRadius: 3,
    backgroundColor: colors.body,
  },
  widthWide: {
    backgroundColor: colors.accent,
  },
  residual: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  plus: {
    width: 20,
    height: 20,
    borderRadius: 10,
    borderWidth: 1.5,
    borderColor: colors.accent,
    alignItems: "center",
    justifyContent: "center",
  },
  plusText: {
    color: colors.accent,
    fontSize: 14,
    fontWeight: "700",
    lineHeight: 16,
  },
  residualText: {
    color: colors.muted,
    fontSize: 12,
  },
  probRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  probPiece: {
    width: 48,
    color: colors.ink,
    fontSize: 14,
  },
  probTrack: {
    flex: 1,
    height: 8,
    borderRadius: 4,
    backgroundColor: colors.chip,
    overflow: "hidden",
  },
  probFill: {
    height: "100%",
    borderRadius: 4,
    backgroundColor: colors.accent,
  },
  probValue: {
    width: 36,
    textAlign: "right",
    color: colors.muted,
    fontSize: 12,
    fontVariant: ["tabular-nums"],
  },
  params: {
    marginTop: 18,
    paddingTop: 14,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: colors.hairline,
    gap: 8,
  },
  paramBar: {
    flexDirection: "row",
    height: 12,
    borderRadius: 6,
    overflow: "hidden",
    gap: 2,
  },
  paramPart: {
    height: "100%",
  },
  legend: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  legendSwatch: {
    width: 10,
    height: 10,
    borderRadius: 3,
  },
  legendLabel: {
    flex: 1,
    color: colors.body,
    fontSize: 13,
  },
  legendValue: {
    color: colors.muted,
    fontSize: 13,
    fontVariant: ["tabular-nums"],
  },
});
