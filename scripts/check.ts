/**
 * TypeScript half of `npm run check`. trainer/check.py runs first and writes trainer/checks/parity.json.
 *
 * - Context fitting against the shared fixtures.
 * - The calculator against Python.
 * - Prompt layout, the generation loop, and the KV-cache session bookkeeping.
 * - The web model against PyTorch: a tiny random model, and the shipped weights when present.
 * - The tokenizer against Python on tricky text.
 */
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { callResult, evaluate } from '../src/llm/calculator';
import { fitContext } from '../src/llm/context';
import { generateReply } from '../src/llm/generate';
import { ScratchModel, weightsFromHalves, type Manifest } from '../src/llm/model';
import { cachedLastLogits } from '../src/llm/session';
import { Bos, Bot, Eos, User, decodeIds, encodePrompt, encodeText, installVocab, type VocabFile } from '../src/llm/tokenizer';

type Fixture = { name: string; maxSeq: number; ids: number[]; expect: number[]; dropped: number };
type LogitCase = { ids: number[]; logits: number[][] };
type Parity = {
  tiny: { manifest: Manifest; cases: LogitCase[] };
  tokenizer?: { text: string; ids: number[] }[];
  shipped?: LogitCase[];
  calculator: {
    expressions: { text: string; value: string | null }[];
    calls: { text: string; insert: string | null }[];
  };
};

const root = resolve(__dirname, '..');
const read = (path: string) => readFileSync(resolve(root, path));

function fail(message: string): never {
  throw new Error(message);
}

function same(actual: number[], expected: number[], label: string): void {
  if (actual.length !== expected.length || actual.some((id, index) => id !== expected[index])) {
    fail(`${label}: got ${actual.join(',')} expected ${expected.join(',')}`);
  }
}

function checkContext(): void {
  const cases = JSON.parse(read('trainer/checks/context_fixtures.json').toString('utf8')).cases as Fixture[];
  for (const item of cases) {
    const input = item.ids.slice();
    const fitted = fitContext(item.ids, item.maxSeq);
    same(fitted.ids, item.expect, item.name);
    if (fitted.dropped !== item.dropped) fail(`${item.name}: dropped ${fitted.dropped}, expected ${item.dropped}`);
    if (input.some((id, index) => id !== item.ids[index])) fail(`${item.name} mutated its input`);
  }
  const short = [Bos, User, 10, Bot];
  if (fitContext(short, 8).ids !== short) fail('a short row should be returned as-is');
  console.log(`context ok (${cases.length} fixtures)`);
}

async function checkGeneration(): Promise<void> {
  const seen: number[][] = [];
  let calls = 0;
  const model = {
    config: { maxSeq: 8 },
    async lastLogits(ids: number[]) {
      if (ids.length > 8) fail(`generator passed ${ids.length} ids`);
      if (ids[0] !== Bos) fail('generator dropped bos');
      seen.push(ids.slice());
      calls += 1;
      const logits = new Float32Array(64).fill(-1);
      logits[calls < 3 ? 40 : Eos] = 5;
      return logits;
    },
  };
  const reply = await generateReply(model, [{ role: 'user', text: 'a long message that will not fit' }], {
    temperature: 0,
    maxNew: 4,
  });
  if (!seen.some((ids) => ids.includes(User))) fail('a long prompt lost the user marker');
  if (reply !== decodeIds([40, 40]).trim()) fail(`expected a two-piece reply, got ${JSON.stringify(reply)}`);
  console.log('generation ok');
}

/** A fake model that spells out a calculator call: the reply must come back with the result inserted. */
async function checkCalculatorGeneration(): Promise<void> {
  const script = [...encodeText('So <<2 × 3>>'), ...encodeText(' apples.')];
  const fed: number[][] = [];
  const model = {
    config: { maxSeq: 256 },
    async lastLogits(ids: number[]) {
      fed.push(ids.slice());
      const written = fed.length - 1;
      const logits = new Float32Array(32768).fill(-1);
      logits[written < script.length ? script[written] : Eos] = 5;
      return logits;
    },
  };
  const reply = await generateReply(model, [{ role: 'user', text: 'What is 2 times 3?' }], { temperature: 0 });
  if (reply !== 'So <<2 × 3>> = 6 apples.') fail(`calculator reply: ${JSON.stringify(reply)}`);
  console.log('calculator generation ok');
}

async function checkSession(): Promise<void> {
  const fed: [number[], number][] = [];
  const step = async (tokens: number[], start: number) => {
    fed.push([tokens.slice(), start]);
    return new Float32Array([start + tokens.length]);
  };
  const last = cachedLastLogits(step, 16, 4);
  await last([1, 2, 3, 4, 5, 6]);
  await last([1, 2, 3, 4, 5, 6, 7]);
  await last([1, 2, 3, 9, 10]);
  await last([1, 2, 3, 9, 10]);
  const expected: [number[], number][] = [
    [[1, 2, 3, 4], 0],
    [[5, 6], 4],
    [[7], 6],
    [[9, 10], 3],
    [[10], 4],
  ];
  if (JSON.stringify(fed) !== JSON.stringify(expected)) fail(`session fed ${JSON.stringify(fed)}`);
  console.log('session ok');
}

function halvesOf(path: string): Uint16Array {
  const bytes = read(path);
  return new Uint16Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
}

async function compareLogits(model: ScratchModel, cases: LogitCase[], label: string, tolerance: number): Promise<void> {
  let worst = 0;
  for (const item of cases) {
    // A fresh session per case, fed one more token at a time through the cache.
    const last = cachedLastLogits(async (tokens, start) => model.step(tokens, start), model.config.maxSeq, 3);
    const first = item.ids.length - item.logits.length;
    for (let offset = 0; offset < item.logits.length; offset++) {
      const actual = await last(item.ids.slice(0, first + offset + 1));
      const expected = item.logits[offset];
      for (let i = 0; i < expected.length; i++) worst = Math.max(worst, Math.abs(actual[i] - expected[i]));
    }
  }
  if (!(worst <= tolerance)) fail(`${label} logits differ from PyTorch by ${worst}`);
  console.log(`${label} model ok (max diff ${worst.toExponential(2)})`);
}

async function main(): Promise<void> {
  checkContext();
  await checkSession();
  const parity = JSON.parse(read('trainer/checks/parity.json').toString('utf8')) as Parity;
  for (const { text, value } of parity.calculator.expressions) {
    if (evaluate(text) !== value) fail(`calculator ${JSON.stringify(text)}: got ${evaluate(text)} expected ${value}`);
  }
  for (const { text, insert } of parity.calculator.calls) {
    if (callResult(text) !== insert) fail(`calculator call ${JSON.stringify(text)}: got ${callResult(text)} expected ${insert}`);
  }
  console.log(`calculator ok (${parity.calculator.expressions.length + parity.calculator.calls.length} cases)`);

  const tiny = parity.tiny.manifest;
  await compareLogits(
    new ScratchModel(tiny.config, weightsFromHalves(tiny, halvesOf('trainer/checks/tiny_weights.bin'))),
    parity.tiny.cases,
    'tiny',
    1e-4,
  );

  if (!parity.tokenizer) {
    console.log('tokenizer skipped (src/llm/vocab.json is from the old model)');
    return;
  }
  installVocab(JSON.parse(read('src/llm/vocab.json').toString('utf8')) as VocabFile);
  for (const { text, ids } of parity.tokenizer) same(encodeText(text), ids, `tokenizer ${JSON.stringify(text)}`);
  same(encodePrompt([]), [Bos, Bot], 'empty prompt');
  const prompt = encodePrompt([
    { role: 'user', text: 'hi' },
    { role: 'bot', text: 'hello' },
    { role: 'user', text: 'and you?' },
  ]);
  same(
    prompt,
    [Bos, User, ...encodeText('hi'), Bot, ...encodeText('hello'), Eos, User, ...encodeText('and you?'), Bot],
    'prompt layout',
  );
  console.log(`tokenizer ok (${parity.tokenizer.length} texts)`);
  await checkGeneration();
  await checkCalculatorGeneration();

  if (parity.shipped && existsSync(resolve(root, 'assets/weights.bin'))) {
    const manifest = JSON.parse(read('src/llm/manifest.json').toString('utf8')) as Manifest;
    const model = new ScratchModel(manifest.config, weightsFromHalves(manifest, halvesOf('assets/weights.bin')));
    await compareLogits(model, parity.shipped, 'shipped', 2e-3);
  }
  console.log('all checks passed');
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
