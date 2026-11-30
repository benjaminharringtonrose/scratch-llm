import { useHeaderHeight } from "@react-navigation/elements";
import { useFocusEffect, useNavigation } from "@react-navigation/native";
import { useCallback, useEffect, useState } from "react";
import {
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { LossChart } from "@/components/LossChart";
import { Section } from "@/components/Section";
import timelineJson from "@/llm/timeline.json";
import { colors } from "@/theme";

type Timeline = {
  questions: string[];
  phases: { run: string; kind: "pretrain" | "finetune"; steps: number; tokensPerStep: number; startTokens: number }[];
  points: { phase: "pretrain" | "finetune"; step: number; tokens: number; loss: number; answers: string[] }[];
};

const timeline = timelineJson as Timeline;
const PLAY_MS = 700;

function tokenCount(tokens: number): string {
  if (tokens >= 1e9) return `${(tokens / 1e9).toFixed(2)}B`;
  return `${Math.round(tokens / 1e6).toLocaleString()}M`;
}

const PHASE_NAMES = { pretrain: "Pretraining", finetune: "Fine-tuning" } as const;

export function LearnScreen() {
  const navigation = useNavigation();
  const headerHeight = useHeaderHeight();
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const { points, questions } = timeline;
  const [index, setIndex] = useState(points.length - 1);
  const [playing, setPlaying] = useState(false);

  useFocusEffect(
    useCallback(() => {
      navigation.getParent()?.setOptions({ headerRight: () => null });
      return () => setPlaying(false);
    }, [navigation]),
  );

  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => {
      setIndex((current) => {
        if (current >= points.length - 1) {
          setPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, PLAY_MS);
    return () => clearInterval(timer);
  }, [playing, points.length]);

  if (points.length === 0) {
    return (
      <View style={[styles.root, styles.empty]}>
        <Text style={styles.paragraph}>No training log has been exported yet.</Text>
      </View>
    );
  }

  const point = points[index];
  const phase = timeline.phases.find((item) => item.kind === point.phase);
  const last = points[points.length - 1];

  const play = () => {
    if (playing) return setPlaying(false);
    if (index >= points.length - 1) setIndex(0);
    setPlaying(true);
  };
  const move = (by: number) => {
    setPlaying(false);
    setIndex((current) => Math.min(points.length - 1, Math.max(0, current + by)));
  };

  return (
    <View style={styles.root}>
      <View style={[styles.column, { width: Math.min(width, 760) }]}>
        <ScrollView
          contentInsetAdjustmentBehavior="never"
          scrollIndicatorInsets={{ top: headerHeight }}
          contentContainerStyle={[
            styles.body,
            { paddingTop: headerHeight + 20, paddingBottom: Math.max(insets.bottom, 24) },
          ]}
          showsVerticalScrollIndicator={false}
        >
          <Text style={styles.lead}>
            Every few minutes during training, Scratch was asked the same five
            questions. Step through training to watch it go from noise to
            answers.
          </Text>

          <Section title="Held-out loss">
            <LossChart
              bars={points.map((item) => ({
                loss: item.loss,
                label: `Step ${item.step.toLocaleString()}, loss ${item.loss.toFixed(2)}`,
              }))}
              selected={index}
              onSelect={(next) => {
                setPlaying(false);
                setIndex(next);
              }}
              start={`${tokenCount(points[0].tokens)} tokens`}
              end={`${tokenCount(last.tokens)} tokens`}
            />
            <View style={styles.controls}>
              <ControlButton label="‹" accessibilityLabel="Previous" onPress={() => move(-1)} />
              <ControlButton label={playing ? "Pause" : "Play"} onPress={play} wide />
              <ControlButton label="›" accessibilityLabel="Next" onPress={() => move(1)} />
            </View>
            <Text style={styles.stats}>
              {PHASE_NAMES[point.phase]} step {point.step.toLocaleString()}
              {phase ? ` of ${phase.steps.toLocaleString()}` : ""} ·{" "}
              {tokenCount(point.tokens)} tokens read · loss {point.loss.toFixed(2)}
            </Text>
          </Section>

          <Section title="What it answered">
            {questions.map((question, i) => (
              <View key={question} style={styles.card}>
                <Text style={styles.question}>{question}</Text>
                <Text style={point.answers[i] ? styles.answer : styles.noAnswer}>
                  {point.answers[i] || "(stopped without answering)"}
                </Text>
              </View>
            ))}
          </Section>

          <Text style={styles.note}>
            Loss is the average surprise, in nats per token, on text the model
            never trained on; lower is better. Answers are greedy: the single
            most likely piece every time, so they repeat more than replies in
            the chat, which samples.
          </Text>
        </ScrollView>
      </View>
    </View>
  );
}

function ControlButton({
  label,
  accessibilityLabel,
  onPress,
  wide,
}: {
  label: string;
  accessibilityLabel?: string;
  onPress: () => void;
  wide?: boolean;
}) {
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={accessibilityLabel ?? label}
      style={({ pressed }) => [styles.button, wide && styles.buttonWide, pressed && styles.buttonPressed]}
    >
      <Text style={styles.buttonText}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: colors.canvas,
    alignItems: "center",
  },
  empty: {
    justifyContent: "center",
    padding: 24,
  },
  column: {
    flex: 1,
    maxWidth: 760,
  },
  body: {
    paddingHorizontal: 20,
    gap: 28,
  },
  lead: {
    color: colors.ink,
    fontSize: 17,
    lineHeight: 25,
  },
  paragraph: {
    color: colors.body,
    fontSize: 16,
    lineHeight: 24,
  },
  controls: {
    flexDirection: "row",
    justifyContent: "center",
    gap: 10,
  },
  button: {
    minWidth: 48,
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
    backgroundColor: colors.chip,
    alignItems: "center",
  },
  buttonWide: {
    minWidth: 96,
  },
  buttonPressed: {
    backgroundColor: colors.drawerActive,
  },
  buttonText: {
    color: colors.ink,
    fontSize: 16,
    fontWeight: "600",
  },
  stats: {
    color: colors.muted,
    fontSize: 14,
    textAlign: "center",
    fontVariant: ["tabular-nums"],
  },
  card: {
    gap: 6,
    backgroundColor: colors.botBubble,
    borderRadius: 12,
    padding: 14,
  },
  question: {
    color: colors.ink,
    fontSize: 15,
    fontWeight: "600",
  },
  answer: {
    color: colors.body,
    fontSize: 15,
    lineHeight: 22,
  },
  noAnswer: {
    color: colors.placeholder,
    fontSize: 15,
    fontStyle: "italic",
  },
  note: {
    color: colors.muted,
    fontSize: 13,
    lineHeight: 19,
  },
});
