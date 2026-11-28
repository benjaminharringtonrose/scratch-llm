import { StyleSheet, Text, View } from "react-native";
import { colors } from "@/theme";

export function Table({ headers, rows }: { headers: string[]; rows: string[][] }) {
  return (
    <View style={styles.table}>
      <View style={[styles.tableRow, styles.tableHead]}>
        {headers.map((header) => (
          <Text
            key={header}
            style={[styles.cell, styles.headCell, { flex: header ? 1 : 0.7 }]}
          >
            {header}
          </Text>
        ))}
      </View>
      {rows.map((row) => (
        <View key={row.join("|")} style={styles.tableRow}>
          {row.map((cell, index) => (
            <Text
              key={`${cell}-${index}`}
              style={[styles.cell, index === 0 && styles.cellStrong]}
            >
              {cell}
            </Text>
          ))}
        </View>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  table: {
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.hairline,
    borderRadius: 12,
    overflow: "hidden",
  },
  tableRow: {
    flexDirection: "row",
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 10,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: colors.hairline,
  },
  tableHead: {
    borderTopWidth: 0,
    backgroundColor: colors.surface,
  },
  cell: {
    flex: 1,
    color: colors.body,
    fontSize: 14,
    lineHeight: 20,
  },
  headCell: {
    color: colors.muted,
    fontSize: 12,
    fontWeight: "700",
    letterSpacing: 0.3,
    textTransform: "uppercase",
  },
  cellStrong: {
    color: colors.ink,
    fontWeight: "600",
  },
});
