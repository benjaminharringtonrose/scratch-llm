import { useHeaderHeight } from "@react-navigation/elements";
import { useFocusEffect, useNavigation } from "@react-navigation/native";
import { useCallback, useRef, useState } from "react";
import {
  type NativeScrollEvent,
  type NativeSyntheticEvent,
  ScrollView,
  type ScrollViewInstance,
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
import { SectionNav, type SectionLink } from "@/components/SectionNav";
import { Table } from "@/components/Table";
import manifestJson from "@/llm/manifest.json";
import type { Manifest } from "@/llm/model";
import { colors } from "@/theme";

const manifest = manifestJson as unknown as Manifest;
const config = manifest.config;
/** float32 keys and values for every layer at a full window. */
const cacheBytes = config.nLayers * 2 * config.maxSeq * config.nKvHeads * (config.dModel / config.nHeads) * 4;

const SECTIONS: SectionLink[] = [
  { id: "send", label: "Sending" },
  { id: "tokens", label: "Tokens" },
  { id: "context", label: "Context window" },
  { id: "forward", label: "Forward pass" },
  { id: "model", label: "This model" },
  { id: "sampling", label: "Next piece" },
  { id: "math", label: "Arithmetic" },
  { id: "code", label: "Code" },
  { id: "phone", label: "On the phone" },
  { id: "data", label: "Training data" },
  { id: "distill", label: "Distillation" },
  { id: "evals", label: "Testing" },
];
/** Space left above a section's title after jumping to it. */
const JUMP_MARGIN = 16;

export function HowItWorksScreen() {
  const navigation = useNavigation();
  const headerHeight = useHeaderHeight();
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const columnWidth = Math.min(width, 760);
  const scroll = useRef<ScrollViewInstance>(null);
  const sectionY = useRef<Record<string, number>>({});
  const [active, setActive] = useState(SECTIONS[0].id);

  const place = (id: string, y: number) => {
    sectionY.current[id] = y;
  };

  const jump = (id: string) => {
    const y = sectionY.current[id];
    if (y === undefined) return;
    setActive(id);
    scroll.current?.scrollTo({ y: Math.max(0, y - JUMP_MARGIN), animated: true });
  };

  const onScroll = (event: NativeSyntheticEvent<NativeScrollEvent>) => {
    const { contentOffset, layoutMeasurement, contentSize } = event.nativeEvent;
    const atBottom = contentOffset.y + layoutMeasurement.height >= contentSize.height - 4;
    let current = SECTIONS[0].id;
    for (const section of SECTIONS) {
      const y = sectionY.current[section.id];
      if (y !== undefined && y <= contentOffset.y + JUMP_MARGIN * 2) current = section.id;
    }
    if (atBottom) current = SECTIONS[SECTIONS.length - 1].id;
    setActive((previous) => (previous === current ? previous : current));
  };

  useFocusEffect(
    useCallback(() => {
      navigation.getParent()?.setOptions({
        headerRight: () => null,
      });
    }, [navigation]),
  );

  return (
    <View style={styles.root}>
      <View style={[styles.column, { width: columnWidth, paddingTop: headerHeight }]}>
        <View style={styles.nav}>
          <SectionNav sections={SECTIONS} active={active} onSelect={jump} />
        </View>
        <ScrollView
          ref={scroll}
          onScroll={onScroll}
          scrollEventThrottle={32}
          contentInsetAdjustmentBehavior="never"
          contentContainerStyle={[
            styles.body,
            {
              paddingTop: 20,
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

          <Section title="What happens when you send a message" id="send" onPlace={place}>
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
              or after 512 new pieces. A reply cut off by that limit is trimmed
              back to its last full sentence. Live conversations showed the
              model answering a new question with its previous reply word for
              word, so once a reply has copied the first eight pieces of the
              previous one, the piece that would continue the copy is ruled
              out. Short replies, such as a one-word answer asked for twice,
              may still repeat. The model writes its own capital letters and line
              breaks. Placeholder text such as an error message is never sent
              back to the model as something it said.
            </Text>
          </Section>

          <Section title="Text becomes tokens" id="tokens" onPlace={place}>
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

          <Section title="The context window" id="context" onPlace={place}>
            <Text style={styles.paragraph}>
              The model can look at {config.maxSeq.toLocaleString()} tokens at
              once. Everything it reads for a reply has to fit: the thread, the
              user and bot markers, and the reply as it is written. That limit
              comes from training, where every row was{" "}
              {config.maxSeq.toLocaleString()} tokens long, so the model never
              learned positions past it.
            </Text>
            <Table
              headers={["", "Fits in the window"]}
              rows={[
                ["English", `About ${Math.round((config.maxSeq * 0.79) / 100) * 100} words`],
                ["TypeScript", `About ${Math.round((config.maxSeq * 0.097) / 10) * 10} lines`],
                ["Cache on the phone", `${Math.round(cacheBytes / 1e6)} MB of keys and values when full`],
              ]}
            />
            <Text style={styles.paragraph}>
              Code costs more than prose: about 3.4 characters per token against
              4.6 for English, measured with this tokenizer on the app&apos;s own
              text and code. A long pasted file and a code answer can fill the
              window between them, so code training uses short functions and
              small modules that fit whole.
            </Text>
            <Text style={styles.paragraph}>
              When a chat outgrows the window, its oldest turns are dropped and
              Scratch no longer sees them. A name given at the start of a very
              long chat can be forgotten that way. Large hosted models such as
              Claude read hundreds of thousands of tokens at once; that size
              belongs to those models and does not carry over to Scratch.
              Lengthening Scratch&apos;s window would mean training on longer
              rows and a bigger cache in the phone&apos;s memory.
            </Text>
          </Section>

          <Section title="One forward pass" id="forward" onPlace={place}>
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

          <Section title="The model loaded by this app" id="model" onPlace={place}>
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

          <Section title="Picking the next piece" id="sampling" onPlace={place}>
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

          <Section title="Arithmetic" id="math" onPlace={place}>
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

          <Section title="Code in replies" id="code" onPlace={place}>
            <Text style={styles.paragraph}>
              Text between triple backticks is shown as code: a dark block in a
              monospace font, labeled with its language, that scrolls sideways
              instead of wrapping. JavaScript, TypeScript, Python, and shell code
              are colored: keywords, strings, comments, numbers, built-ins such
              as console and print, function names, and capitalized type names.
              Text in single backticks is shown as inline code. A block still
              being written is shown as code as soon as it opens.
            </Text>
            <Text style={styles.paragraph}>
              With Retry chat code that fails turned on in the Playground (it is
              off by default), the app runs each TypeScript or JavaScript block
              in a reply in a sandbox. If the code fails, Scratch writes the
              whole reply again, up to three tries in all, and keeps the first
              version that runs. Failures can also be saved to a log, which is
              material for later training.
            </Text>
          </Section>

          <Section title="TypeScript and the phone" id="phone" onPlace={place}>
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

          <Section title="What it learned from" id="data" onPlace={place}>
            <Text style={styles.paragraph}>
              Pretraining read 10 billion tokens, predicting every next token:
              educational web pages from FineWeb-Edu (36%), TypeScript and
              JavaScript from Stack-Edu (37%), English Wikipedia and synthetic
              textbooks from Cosmopedia (10% each), and a little TinyStories and
              conversation. That is where its knowledge and its code come from.
            </Text>
            <Text style={styles.paragraph}>
              Fine-tuning then teaches it to chat. Only the bot side of each
              conversation is graded, and 150 million tokens are drawn from a
              mix of sources:
            </Text>
            <Table
              headers={["Source", "What it adds"]}
              rows={[
                ["SmolTalk", "General chat, with other assistants' names filtered out"],
                ["WildChat", "Real people's questions to chatbots, filtered for English, safety, short prompts, and no boilerplate"],
                ["OpenAssistant, everyday chats", "Human-written replies and small talk"],
                ["Claude conversations", "Conversations written for Scratch by a larger model (below)"],
                ["Scratch's own", "Who it is, and generated dialogues about names and facts you gave earlier"],
                ["Math", "200,000 generated conversations that use the calculator"],
                ["Code", "Python (self-oss-instruct, 18,000 instructions) and TypeScript (Magicoder and generated tasks)"],
              ]}
            />
            <Text style={styles.paragraph}>
              Comments in code answers that claim what a program prints are
              removed: Scratch cannot run code, so it would only learn to invent
              the output. One part in eight of every batch is plain pretraining
              text, so it does not forget what it knows.
            </Text>
          </Section>

          <Section title="Learning from a larger model" id="distill" onPlace={place}>
            <Text style={styles.paragraph}>
              Open datasets taught Scratch to answer questions but not to hold a
              conversation: it lost track of names, did not understand “What?”,
              and got stuck after its own mistakes. So part of fine-tuning comes
              from distillation: a much larger model, Claude, writes example
              conversations, and Scratch learns to reply the way they do. Scratch
              learns from the text Claude writes, not from Claude’s internals.
            </Text>
            <Flow
              steps={[
                "A brief picks a situation, a topic, and the kind of user",
                "Claude writes four conversations as structured data",
                "Checks drop any that break the rules",
                "The rest become fine-tuning conversations",
              ]}
            />
            <Text style={styles.paragraph}>
              Each brief combines one of 23 situations with a topic and a style
              of user, from a terse adult typing in lowercase to a curious
              ten-year-old. The situations are the things Scratch was bad at:
              follow-ups that only make sense with earlier answers, remembering
              your name ten turns later, being corrected, being pushed back on
              when it was right, “what?” and “I never said that”, format
              requests like “one word”, and questions it cannot answer. A
              written description of Scratch keeps the replies short and in its
              voice. Scratch has its own feelings and opinions: it picks a
              favorite and says why, keeps it later in the chat, and can
              disagree on matters of taste. Facts stay facts, and on contested
              political or moral questions it lays out the views without taking
              a side. It never invents a human life for itself.
            </Text>
            <Text style={styles.paragraph}>
              Some conversations contain one deliberate mistake by Scratch,
              followed by the user reacting and Scratch recovering. The mistaken
              reply is part of what Scratch reads but is never graded, so it
              learns to recover from a mistake without learning to make it.
            </Text>
            <Table
              headers={["Check", "Why"]}
              rows={[
                ["Other assistants' names, \"as an AI language model\"", "Scratch would learn to claim them"],
                ["Questions, names, and countries from the evals", "Keeps the tests fair"],
                ["Replies saying it has no feelings", "They contradict who Scratch is"],
                ["More than one mistake, ending on a mistake, repeated replies", "Breaks the lesson"],
                ["Calculator results", "Recomputed, so every inserted answer is right"],
                ["Same opening message", "Duplicates are dropped"],
              ]}
            />
            <Text style={styles.paragraph}>
              The requests go through Anthropic’s Message Batches API, which
              costs half as much and returns within a day. The current set is
              about 18,400 conversations, written by Claude Opus and Claude
              Sonnet, and makes up a tenth of the fine-tuning mix.
            </Text>
          </Section>

          <Section title="How it is measured" id="evals" onPlace={place}>
            <Text style={styles.paragraph}>
              Every fine-tuning run is scored on the same fixed tests, answered
              with the single most likely piece at each step so results do not
              vary between runs. None of these questions appear in training.
            </Text>
            <Table
              headers={["Test", "Size", "Checks"]}
              rows={[
                ["Knowledge", "100", "Facts it should know, and made-up things it should not claim"],
                ["Conversation", "18", "Single replies to everyday messages"],
                ["Dialogue", "45", "Multi-turn chats: names, corrections, follow-ups, format, and cases from real chats"],
                ["Math", "40", "Word problems through the calculator"],
                ["Code", "20", "Python functions, run against tests"],
                ["TypeScript", "545", "HumanEval and MBPP problems in TypeScript, run against tests"],
              ]}
            />
            <Text style={styles.paragraph}>
              Conversations that go wrong in the app can be shared from the chat
              screen as a Markdown file. Each one is replayed through new
              checkpoints and its failures become dialogue tests, so a fixed
              mistake stays fixed. A thumbs-down under a reply saves that
              conversation and an optional reason on the device; exported from
              the Playground, flagged replies become tests the same way, and
              material for writing better replies to train on.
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
  nav: {
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: colors.hairline,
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
