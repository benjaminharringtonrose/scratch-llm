import { StyleSheet, Text, View } from "react-native";
import { colors } from "@/theme";

export function Flow({ steps }: { steps: string[] }) {
  return (
    <View style={styles.flow}>
      {steps.map((step, index) => (
        <View key={step}>
          {index > 0 ? <Text style={styles.arrow}>↓</Text> : null}
          <View style={styles.step}>
            <Text style={styles.index}>{index + 1}</Text>
            <Text style={styles.text}>{step}</Text>
          </View>
        </View>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  flow: {
    gap: 0,
  },
  step: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
    backgroundColor: colors.surface,
    borderRadius: 12,
    paddingHorizontal: 12,
    paddingVertical: 12,
  },
  index: {
    width: 22,
    color: colors.accent,
    fontSize: 15,
    fontWeight: "700",
  },
  text: {
    flex: 1,
    color: colors.ink,
    fontSize: 15,
    lineHeight: 21,
  },
  arrow: {
    color: colors.accent,
    textAlign: "center",
    fontSize: 16,
    lineHeight: 22,
  },
});
