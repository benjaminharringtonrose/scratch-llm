import { useHeaderHeight } from "@react-navigation/elements";
import { useFocusEffect, useNavigation } from "@react-navigation/native";
import { useCallback } from "react";
import {
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { Flow } from "@/components/Flow";
import { MlpDiagram } from "@/components/MlpDiagram";
import { ModelDiagram } from "@/components/ModelDiagram";
import { Section } from "@/components/Section";
import { Table } from "@/components/Table";
import manifestJson from "@/llm/manifest.json";
import type { Manifest } from "@/llm/model";
import { colors } from "@/theme";

const manifest = manifestJson as unknown as Manifest;
const config = manifest.config;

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
            written and trained in this repository turns the conversation into
            numbers, and the same math runs either in TypeScript or in a
            compiled program on the phone. A reply is produced one piece at a
            time.
          </Text>

          <Section title="What happens when you send a message">
            <Text style={styles.paragraph}>
              The visible thread is the whole prompt. The model reads it once,
              keeping what it computed for every token in a cache. Each new
              piece then costs one small step instead of rereading the thread,
              and the next message only adds its own tokens.
            </Text>
            <Flow
              steps={[
                "The thread is encoded into token ids",
                "Tokens the cache has not seen are fed to the model",
                "The model scores every piece in the vocabulary",
                "A piece is sampled, shown, and fed back in",
                "If it closes a calculator call, the app adds the result",
                "Stop at the end token, or run one more step",
              ]}
            />
            <Text style={styles.paragraph}>
              Generation stops when the model emits the end token, when its last
              eight pieces repeat the eight before them (the repeat is dropped),
              or after 256 new pieces. A
              reply cut off by that limit is trimmed back to its last full
              sentence. The model writes its own capital letters and line
              breaks. Placeholder text such as an error message is never sent
              back to the model as something it said.
            </Text>
          </Section>

          <Section title="Text becomes tokens">
            <Text style={styles.paragraph}>
              The tokenizer is byte-level BPE with a vocabulary learned from the
              training text. Text is split into words with their leading space,
              single digits, punctuation, and whitespace; each piece becomes
              UTF-8 bytes; learned merges join frequent byte pairs into larger
              pieces. Case and newlines are kept, curly quotes become straight
              ones, and any input, including names, typos, and emoji, encodes
              without an unknown id.
            </Text>
            <Table
              headers={["Id", "Piece", "Role"]}
              rows={[
                ["0", "pad", "Fills unused space in a fine-tuning row"],
                ["1", "bos", "Marks the start of the conversation"],
                ["2", "eos", "Ends a bot reply, and each document in pretraining"],
                ["3", "user", "Starts something you typed"],
                ["4", "bot", "Starts a reply"],
                ["5", "unk", "Never produced by byte-level BPE"],
                ["6+", "pieces", "The learned vocabulary"],
              ]}
            />
            <Text style={styles.paragraph}>
              A new Hello is stored as bos, user, Hello, bot. The bot id is the
              cue that a reply should follow. If the thread is longer than the
              context window, the oldest turns are dropped and the row still
              starts with bos. Newer turns stay whole, with their user and bot
              markers; the oldest turn that partly fits keeps its marker and the
              end of its text.
            </Text>
          </Section>

          <Section title="One forward pass">
            <Text style={styles.paragraph}>
              Each token id looks up a learned vector. The vector passes through
              a stack of identical blocks, each adding the result of attention
              and then of the MLP back onto the vector. The vector from the last
              block is normalized once more and multiplied by the transpose of
              the token table, so the vectors that read tokens are also the
              vectors that score them.
            </Text>
            <ModelDiagram config={config} />
            <Table
              headers={["Piece", "What it does"]}
              rows={[
                ["RMSNorm", "Divides a vector by its root mean square, then applies a learned gain. Used before attention, before the MLP, and once after the last block."],
                ["Q, K, V", "Linear maps of the normalized vector. Several query heads share each key and value head."],
                ["Rotary positions", "Q and K are rotated by an angle that grows with the position, so attention sees how far apart two tokens are."],
                ["Attention", "Scores are QKᵀ / √(head size) over the current and earlier tokens only, then softmax, then applied to V. The heads are joined and mapped back to the model width."],
                ["SwiGLU MLP", "Two wide linear maps; one passes through SiLU and gates the other. A third map comes back down."],
                ["Output", "The final normalized vector times the transposed token table. One score per vocabulary piece."],
              ]}
            />
            <Text style={styles.paragraph}>
              Attention moves information between tokens. The MLP then works on
              each token&apos;s vector on its own: it widens the vector, decides
              what to keep, and narrows it back. Most of the model&apos;s weights
              are in these MLPs.
            </Text>
            <MlpDiagram config={config} />
            <Text style={styles.paragraph}>
              Keys and values for every earlier token are kept in a cache, so a
              new token attends to the whole thread without recomputing it.
            </Text>
          </Section>

          <Section title="The model loaded by this app">
            <Text style={styles.paragraph}>
              These figures are read from the manifest written with the weights.
              A training run can use a different shape. The app keeps showing the
              old shape until a new export replaces the weights, the vocabulary,
              and the on-device program together.
            </Text>
            <Table
              headers={["Setting", "Value"]}
              rows={[
                ["Vocabulary", config.vocabSize.toLocaleString()],
                ["Width", String(config.dModel)],
                ["Layers", String(config.nLayers)],
                ["Query / key-value heads", `${config.nHeads} / ${config.nKvHeads}`],
                ["MLP width", config.dFf.toLocaleString()],
                ["Context", `${config.maxSeq.toLocaleString()} tokens`],
                ["Parameters", manifest.paramCount.toLocaleString()],
                ...(typeof manifest.trained.step === "number"
                  ? [["Training step", manifest.trained.step.toLocaleString()]]
                  : []),
              ]}
            />
          </Section>

          <Section title="Picking the next piece">
            <Text style={styles.paragraph}>
              The model returns one score per vocabulary piece. Pad, bos, user,
              and unk are set to negative infinity, so the reply cannot start a
              new user turn. A piece already in the reply is made less likely: a
              positive score is divided by 1.1, a negative one multiplied by 1.1.
              The scores are divided by a temperature of 0.7 and turned
              into probabilities. Scratch keeps the 40 most likely pieces, then
              the smallest group of those that covers 90% of the probability,
              and samples one. The same message can therefore get a different
              reply each time.
            </Text>
            <Text style={styles.paragraph}>
              Digits, arithmetic signs, and the calculator markers are not made
              less likely when they repeat. Every digit is its own piece, so an
              answer like 156 + 289 = 445 has to reuse them.
            </Text>
          </Section>

          <Section title="Arithmetic">
            <Text style={styles.paragraph}>
              A model this small cannot reliably add 156 and 289 digit by digit,
              so Scratch does not try. It writes the calculation between two
              markers, as in {"<<156 + 289>>"}. When the closing marker arrives,
              the app works out the answer, adds {'" = 445"'} to the reply, and
              the model carries on from there, so the rest of the reply uses the
              right number. On screen the markers are hidden and the reply reads
              156 + 289 = 445.
            </Text>
            <Table
              headers={["", "Calculator"]}
              rows={[
                ["Handles", "+ − × ÷ (also * and /), parentheses, negative numbers, decimals, and thousands commas"],
                ["Answers", "Whole numbers when exact, otherwise rounded to 4 decimal places"],
                ["Adds nothing for", "Division by zero, results of 10¹⁵ or more, anything that is not arithmetic, calls inside a code block, and a space right after the opening marker (code such as a << 2 >> 1)"],
              ]}
            />
            <Text style={styles.paragraph}>
              Fine-tuning includes 200,000 generated math conversations in which
              every calculation is a call: sums, decimals, percentages, averages,
              word problems, and follow-ups. The results the app would insert are
              not graded, so the model learns which calculation to write, not to
              guess its answer. Training and the evals use a Python copy of the
              calculator, and a check confirms both copies give the same answers.
            </Text>
          </Section>

          <Section title="Code in replies">
            <Text style={styles.paragraph}>
              Text between triple backticks is shown as code: a dark block in a
              monospace font, labeled with its language, that scrolls sideways
              instead of wrapping. JavaScript, TypeScript, Python, and shell code
              are colored: keywords, strings, comments, numbers, built-ins such
              as console and print, function names, and capitalized type names.
              Text in single backticks is shown as inline code. A block still
              being written is shown as code as soon as it opens.
            </Text>
          </Section>

          <Section title="TypeScript and the phone">
            <Text style={styles.paragraph}>
              The chat screen asks one function for the scores after the current
              thread. Which function that is depends on the platform. The
              tokenizer, the prompt format, the cache bookkeeping, and the
              sampling loop are shared.
            </Text>
            <Table
              headers={["", "Web", "iPhone and Android"]}
              rows={[
                ["Runtime", "TypeScript", "ExecuTorch"],
                ["Weights", "weights.bin (float16, read as float32)", "scratch.pte (float32)"],
                ["Math", "src/llm/model.ts", "The exported program"],
                ["Cache", "Float32 arrays", "Buffers inside the program"],
              ]}
            />
            <Text style={styles.paragraph}>
              The phone program takes a run of new token ids and the position of
              the first one, writes their keys and values into its cache, and
              returns the scores after the last one. The export runs it against
              PyTorch on fresh prompts, single steps, and a rewound cache, and
              refuses the file if any score differs by more than 0.002.
            </Text>
            <Flow
              steps={[
                "data.py trains the tokenizer and tokenizes every source",
                "train.py pretrains on the mix; sft.py teaches conversation",
                "export.py rounds the weights to float16 and checks the program",
                "It writes the phone program, weights.bin, the vocabulary, and the manifest",
              ]}
            />
          </Section>

          <Section title="What it learned from">
            <Text style={styles.paragraph}>
              Pretraining reads billions of tokens of educational web pages from
              FineWeb-Edu, English Wikipedia, synthetic textbooks from
              Cosmopedia, TinyStories, and some conversations, predicting every
              next token. That is where its knowledge comes from. Fine-tuning
              then grades only the bot side of conversations: SmolTalk chats,
              with other assistants&apos; names filtered out, and Scratch&apos;s own
              conversations about who it is and what you told it earlier in the
              chat. It also learns from the math conversations above and from
              Python coding answers (SmolTalk&apos;s self-oss-instruct set and
              18,000 Python instructions). Comments in those answers that claim
              what a program prints are removed: Scratch cannot run code, so it
              would only learn to invent the output. A share of plain
              pretraining text is mixed back in so it does not forget what it
              knows.
            </Text>
            <Text style={styles.paragraph}>
              The weights you are talking to are the last export, which can be an
              older model while a new run is in progress.
            </Text>
          </Section>
        </ScrollView>
      </View>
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
  paragraph: {
    color: colors.body,
    fontSize: 16,
    lineHeight: 24,
  },
});
