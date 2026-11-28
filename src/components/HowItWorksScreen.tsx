import { useHeaderHeight } from "@react-navigation/elements";
import { useFocusEffect, useNavigation } from "@react-navigation/native";
import { useCallback, type ReactNode } from "react";
import {
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import story from "@/llm/story.json";
import { colors } from "@/theme";

const config = story.config;

export function HowItWorksScreen() {
  const navigation = useNavigation();
  const headerHeight = useHeaderHeight();
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const columnWidth = Math.min(width, 760);

  useFocusEffect(
    useCallback(() => {
      navigation.getParent()?.setOptions({
        headerRight: () => null,
      });
    }, [navigation]),
  );

  return (
    <View style={styles.root}>
      <View style={[styles.column, { width: columnWidth }]}>
        <ScrollView
          contentInsetAdjustmentBehavior="never"
          scrollIndicatorInsets={{ top: headerHeight }}
          contentContainerStyle={[
            styles.body,
            {
              paddingTop: headerHeight + 20,
              paddingBottom: Math.max(insets.bottom, 24),
            },
          ]}
          showsVerticalScrollIndicator={false}
        >
          <Text style={styles.lead}>
            Scratch does not call a chatbot service. A decoder transformer
            written in this repository turns the conversation into numbers, and
            the same math either runs in JavaScript or in a compiled program on
            the phone. A reply is produced one piece at a time.
          </Text>

          <Section title="What happens when you send a message">
            <Text style={styles.paragraph}>
              The visible thread is the whole prompt. Older turns stay in the
              row until it no longer fits. Then the model is asked only for the
              next piece, that piece is appended, and the model is asked again.
            </Text>
            <Flow
              steps={[
                "The thread is encoded into token ids",
                "The row is fitted to the context window",
                "The model scores every piece in the vocabulary",
                "An allowed piece is sampled and appended",
                "Stop, or run the model again",
              ]}
            />
            <Text style={styles.paragraph}>
              Generation stops when the model emits the end token, when it tries
              to emit a banned token, or after 80 new pieces. A reply cut off by
              that limit is trimmed back to its last full sentence. The bubble
              updates after every piece. Capitalization is applied afterward, at
              the start of the reply, after a sentence, and for the word I.
              Placeholder text such as an error message is never sent back to the
              model as something it said.
            </Text>
          </Section>

          <Section title="Text becomes tokens">
            <Text style={styles.paragraph}>
              The vocabulary is installed with the weights. Text is lowercased,
              curly apostrophes become straight apostrophes, and runs of spaces
              collapse to one. The current tokenizer is byte-level BPE: text is
              split into words with their leading space, each word becomes UTF-8
              bytes, and learned merges join frequent byte pairs into larger
              pieces. Any input, including names, typos, and emoji, encodes
              without an unknown id, and decoding is exact. Older exports used a
              word vocabulary instead, where a word outside the list became the
              unknown id.
            </Text>
            <Table
              headers={["Id", "Piece", "Role"]}
              rows={[
                ["0", "pad", "Fills the row after the real tokens"],
                ["1", "bos", "Marks the start of the prompt"],
                ["2", "eos", "Ends a bot reply"],
                ["3", "user", "Starts something you typed"],
                ["4", "bot", "Starts a reply"],
                ["5", "unk", "Unused with BPE. An unknown word in a word vocabulary"],
                ["6+", "pieces", "The learned vocabulary"],
              ]}
            />
            <Text style={styles.paragraph}>
              A new Hello is stored as bos, user, hello, bot. The bot id is the
              cue that a reply should follow. If the row is longer than the
              context window, the oldest ids are dropped. The first id is put
              back to bos, and a prompt that ended on bot still ends on bot.
            </Text>
          </Section>

          <Section title="One forward pass">
            <Text style={styles.paragraph}>
              Each token id looks up a learned vector. A second table adds a
              vector for the position in the row. The sum passes through a stack
              of identical blocks. The vector from the last block, at the chosen
              position, is multiplied by the transpose of the token table, so
              the vectors that read tokens are also the vectors that score them.
            </Text>
            <BlockDiagram />
            <Text style={styles.paragraph}>
              Attention is causal. A score for any future position is replaced
              with a large negative number before the softmax, so a token cannot
              read what comes after it. That is why the row can be padded on the
              right: padding after the index of the last real token does not
              change the result at that position. The phone therefore runs a
              fixed-length program and passes that index separately.
            </Text>
            <Table
              headers={["Piece", "What it does"]}
              rows={[
                [
                  "LayerNorm",
                  "Rescales a vector before attention and again before the MLP. Epsilon is 1e-5.",
                ],
                [
                  "Q, K, V",
                  "Three linear maps of the normalized vector, then split into heads.",
                ],
                [
                  "Attention",
                  "Scores are QKᵀ / √(head size), masked, then softmax, then applied to V.",
                ],
                [
                  "Residual",
                  "The attention output is added back onto the block input.",
                ],
                [
                  "MLP",
                  "A wider linear map, GELU with the tanh approximation, then a map back down.",
                ],
                [
                  "Output",
                  "The final vector times the transposed token table. One score per vocabulary piece.",
                ],
              ]}
            />
            <Text style={styles.paragraph}>
              A linear weight is stored as [inputs, outputs] and applied as x
              times W. That layout is the same in the JavaScript model and in
              the PyTorch trainer. It is not the [outputs, inputs] layout common
              in other PyTorch code.
            </Text>
          </Section>

          <Section title="The model loaded by this app">
            <Text style={styles.paragraph}>
              These figures are read from the weights bundled with the app. A
              training run can use a different shape. The app keeps showing the
              old shape until a new export replaces the weights, the vocabulary,
              and the on-device program together.
            </Text>
            <Table
              headers={["Setting", "Value"]}
              rows={[
                ["Vocabulary", config.vocabSize.toLocaleString()],
                ["Width (dModel)", String(config.dModel)],
                ["Layers", String(config.nLayers)],
                ["Heads", String(config.nHeads)],
                ["MLP width", config.dFf.toLocaleString()],
                ["Context", `${config.maxSeq} tokens`],
                ["Weights", story.paramCount.toLocaleString()],
              ]}
            />
          </Section>

          <Section title="Picking the next piece">
            <Text style={styles.paragraph}>
              The model returns one score per vocabulary piece. Pad, bos, user,
              and unk are set to negative infinity, so the reply cannot start a
              new user turn. A piece already in the reply has its score divided
              by 1.2, and a piece that would repeat a three-piece phrase from
              the reply is banned. The scores are divided by a temperature of
              0.7 and turned into probabilities. Scratch keeps the 40 most
              likely pieces, then the smallest group of those that covers 90% of
              the probability, and samples one. The same message can therefore
              get a different reply each time.
            </Text>
          </Section>

          <Section title="JavaScript and the phone">
            <Text style={styles.paragraph}>
              The chat screen asks one function for the scores of the current
              row. Which function that is depends on the platform. The
              tokenizer, the prompt format, and the sampling loop are shared.
            </Text>
            <Table
              headers={["", "Web", "iPhone and Android"]}
              rows={[
                ["Runtime", "JavaScript", "ExecuTorch"],
                ["Weights", "weights.bin (float16)", "scratch.pte"],
                ["Math", "src/llm/model.ts", "The exported program"],
                ["Output", "Scores for the last real token", "The same scores"],
              ]}
            />
            <Text style={styles.paragraph}>
              The phone program takes two inputs: a row of token ids padded out
              to the context length, and the index of the last real token. It
              returns one vector of scores. The export checks those scores
              against PyTorch and refuses the file if they differ by more than a
              thousandth. The program uses portable CPU kernels. The XNNPACK
              delegate crashes this graph on iOS, so it is left out on purpose.
            </Text>
            <Flow
              steps={[
                "prepare.py trains the tokenizer and packs every source into rows",
                "train.py keeps the checkpoint with the best validation loss",
                "export_pte.py rounds it to float16",
                "It writes the phone program, weights.bin, the vocabulary, and this table",
              ]}
            />
          </Section>

          <Section title="What the loss teaches">
            <Text style={styles.paragraph}>
              Each training row holds several stories or conversations back to
              back, each starting with bos and written with the same special
              tokens the app uses, so almost no position is padding. The model
              still predicts a distribution for every position, but the loss
              ignores your side of the dialogue, the padding, and whatever
              follows an end token. Only the bot reply, including the closing
              end token, receives a gradient. The optimizer is AdamW. The
              learning rate warms up and then follows a cosine curve. Gradients
              are clipped.
            </Text>
            <Text style={styles.paragraph}>
              The training mix is stories for children from TinyStories, split
              at sentence boundaries; everyday exchanges from DailyDialog,
              Empathetic Dialogues, PersonaChat, and Blended Skill Talk; short
              assistant chats; Dolly questions; and the opening sentences of
              Simple English Wikipedia articles. A small identity set is sampled
              often so the bot can answer that its name is Scratch. Duplicates
              are removed, and 1% of documents are held out to measure
              validation loss. Training stops when that loss stops improving.
              Checkpoints do not change the app. The weights you are talking to
              are the last export, which can be an older model while a new run
              is in progress.
            </Text>
          </Section>
        </ScrollView>
      </View>
    </View>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <View style={styles.section}>
      <Text style={styles.sectionTitle}>{title}</Text>
      {children}
    </View>
  );
}

function Flow({ steps }: { steps: string[] }) {
  return (
    <View style={styles.flow}>
      {steps.map((step, index) => (
        <View key={step}>
          {index > 0 ? <Text style={styles.arrow}>↓</Text> : null}
          <View style={styles.flowStep}>
            <Text style={styles.flowIndex}>{index + 1}</Text>
            <Text style={styles.flowText}>{step}</Text>
          </View>
        </View>
      ))}
    </View>
  );
}

function BlockDiagram() {
  return (
    <View style={styles.block}>
      <Text style={styles.blockLabel}>One block</Text>
      <View style={styles.blockRow}>
        <Chip label="input" />
        <Arrow />
        <Chip label="norm" />
        <Arrow />
        <Chip label="attention" />
        <Arrow />
        <Chip label="add" />
      </View>
      <View style={styles.blockRow}>
        <Chip label="norm" />
        <Arrow />
        <Chip label="GELU MLP" />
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
  return <Text style={styles.inlineArrow}>→</Text>;
}

function Table({ headers, rows }: { headers: string[]; rows: string[][] }) {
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
  root: {
    flex: 1,
    backgroundColor: colors.canvas,
    alignItems: "center",
  },
  column: {
    flex: 1,
    maxWidth: 760,
  },
  body: {
    paddingHorizontal: 20,
    paddingTop: 20,
    gap: 28,
  },
  lead: {
    color: colors.ink,
    fontSize: 17,
    lineHeight: 25,
  },
  section: {
    gap: 12,
  },
  sectionTitle: {
    color: colors.ink,
    fontSize: 20,
    fontWeight: "600",
    letterSpacing: -0.3,
  },
  paragraph: {
    color: colors.body,
    fontSize: 16,
    lineHeight: 24,
  },
  flow: {
    gap: 0,
  },
  flowStep: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
    backgroundColor: colors.surface,
    borderRadius: 12,
    paddingHorizontal: 12,
    paddingVertical: 12,
  },
  flowIndex: {
    width: 22,
    color: colors.accent,
    fontSize: 15,
    fontWeight: "700",
  },
  flowText: {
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
  block: {
    gap: 10,
    backgroundColor: colors.surface,
    borderRadius: 12,
    padding: 12,
  },
  blockLabel: {
    color: colors.muted,
    fontSize: 12,
    fontWeight: "600",
    letterSpacing: 0.4,
    textTransform: "uppercase",
  },
  blockRow: {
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
  inlineArrow: {
    color: colors.accent,
    fontSize: 14,
  },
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
