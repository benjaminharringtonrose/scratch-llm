import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { trainingSequences } from '../src/llm/corpus';
import { generateReply } from '../src/llm/generate';
import { GPT, type ModelConfig, type WeightsFile } from '../src/llm/model';
import { Adam, clipGradients } from '../src/llm/optim';
import { VOCAB_SIZE } from '../src/llm/tokenizer';
import { mulberry32 } from '../src/llm/tensor';

const CONFIG: ModelConfig = {
  vocabSize: VOCAB_SIZE,
  dModel: 64,
  nLayers: 2,
  nHeads: 4,
  dFf: 128,
  maxSeq: 160,
};

const PROMPTS: { prompt: string; expect: string }[] = [
  { prompt: 'what are you?', expect: 'language model' },
  { prompt: 'how do you work?', expect: 'attention' },
  { prompt: 'what is attention?', expect: 'weigh' },
  { prompt: 'tell me a joke', expect: 'token' },
  { prompt: 'hello', expect: 'scratch' },
  { prompt: 'how big are you?', expect: 'thousands' },
  { prompt: 'where do you run?', expect: 'device' },
];

function shuffle(items: number[][], rand: () => number): void {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const swap = items[i];
    items[i] = items[j];
    items[j] = swap;
  }
}

async function evaluate(model: GPT): Promise<boolean> {
  const infer = GPT.fromJSON(model.toJSON(), false);
  let passed = true;
  for (const item of PROMPTS) {
    const reply = (await generateReply(infer, [{ role: 'user', text: item.prompt }], { temperature: 0 })).toLowerCase();
    const ok = reply.includes(item.expect);
    if (!ok) passed = false;
    console.log(`  ${ok ? 'ok' : 'miss'} "${item.prompt}" -> ${reply}`);
  }
  return passed;
}

async function main(): Promise<void> {
  const sequences = trainingSequences(CONFIG.maxSeq);
  const outPath = resolve('src/llm/weights.chat.json');
  const resuming = existsSync(outPath);
  const model = resuming
    ? GPT.fromJSON(JSON.parse(readFileSync(outPath, 'utf8')) as WeightsFile, true)
    : new GPT(CONFIG, true, mulberry32(1));
  const adam = new Adam(model.params, resuming ? 5e-4 : 3e-3);
  const rand = mulberry32(2);
  console.log(
    `${model.paramCount} parameters, ${sequences.length} dialogues${resuming ? ', resuming' : ''}`,
  );

  const started = Date.now();
  let best = Infinity;

  for (let epoch = 1; epoch <= 160; epoch++) {
    shuffle(sequences, rand);
    let total = 0;
    const epochStarted = Date.now();
    for (const ids of sequences) {
      model.zeroGrad();
      const loss = model.lossOn(ids);
      const value = loss.data[0];
      if (!Number.isFinite(value)) throw new Error(`non-finite loss at epoch ${epoch}`);
      loss.backward();
      clipGradients(model.params, 1);
      adam.step();
      total += value;
    }
    const mean = total / sequences.length;
    const seconds = ((Date.now() - epochStarted) / 1000).toFixed(1);
    console.log(`epoch ${epoch} loss ${mean.toFixed(4)} (${seconds}s)`);
    if (!resuming && mean < best) {
      best = mean;
      writeFileSync(outPath, JSON.stringify(model.toJSON()));
    } else if (mean < best) {
      best = mean;
    }
    if (epoch % 2 === 0 || mean < 0.08) {
      const passed = await evaluate(model);
      if (passed) {
        writeFileSync(outPath, JSON.stringify(model.toJSON()));
        console.log(`trained in ${((Date.now() - started) / 1000).toFixed(0)}s, best loss ${best.toFixed(4)}`);
        return;
      }
    }
  }
  const passed = await evaluate(model);
  if (!passed) throw new Error('model did not learn the demo prompts');
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
