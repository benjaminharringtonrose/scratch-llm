import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fitContext } from '../src/llm/context';
import { generateReply } from '../src/llm/generate';
import { GPT, type ModelConfig } from '../src/llm/model';
import { mulberry32 } from '../src/llm/tensor';
import {
  Bos,
  Bot,
  Eos,
  User,
  decodeIds,
  encodePrompt,
  installVocab,
  type ChatTurn,
  type VocabFile,
} from '../src/llm/tokenizer';

type Fixture = { name: string; maxSeq: number; ids: number[]; expect: number[]; dropped: number };

function fail(message: string): never {
  throw new Error(message);
}

function same(actual: number[], expected: number[], label: string): void {
  if (actual.length !== expected.length || actual.some((id, index) => id !== expected[index])) {
    fail(`${label}: got ${actual.join(',')} expected ${expected.join(',')}`);
  }
}

/** The previous fit: a raw tail, with bos written over the first kept id. */
function legacyFit(ids: number[], maxSeq: number): number[] {
  const tail = ids.slice(ids.length - maxSeq);
  tail[0] = Bos;
  if (ids[ids.length - 1] === Bot) tail[tail.length - 1] = Bot;
  return tail;
}

function checkFixtures(): void {
  const path = resolve(__dirname, '../trainer/evalset/context_fixtures.json');
  const cases = JSON.parse(readFileSync(path, 'utf8')).cases as Fixture[];
  for (const item of cases) {
    const input = item.ids.slice();
    const fitted = fitContext(item.ids, item.maxSeq);
    same(fitted.ids, item.expect, item.name);
    if (fitted.dropped !== item.dropped) fail(`${item.name}: dropped ${fitted.dropped}, expected ${item.dropped}`);
    if (item.ids.length > item.maxSeq && fitted.ids.length > item.maxSeq) fail(`${item.name} exceeds the window`);
    if (item.ids.length > item.maxSeq && fitted.ids[0] !== Bos) fail(`${item.name} lost bos`);
    if (input.some((id, index) => id !== item.ids[index])) fail(`${item.name} mutated its input`);
  }
  const short = [Bos, User, 10, Bot];
  if (fitContext(short, 8).ids !== short) fail('a short row should be returned as-is');

  const longUser = cases.find((item) => item.name.startsWith('long user'));
  if (!longUser) fail('missing long user fixture');
  const legacy = legacyFit(longUser.ids, longUser.maxSeq);
  if (legacy[1] === User) fail('legacy fit unexpectedly kept the user marker');
  if (longUser.expect[1] !== User) fail('new fit lost the user marker on a long turn');
  console.log(`fixtures ok (${cases.length})`);
}

function checkSerialization(): void {
  same(encodePrompt([]), [Bos, Bot], 'empty history');
  const thread: ChatTurn[] = [
    { role: 'user', text: 'ab' },
    { role: 'bot', text: 'cd' },
    { role: 'user', text: 'ef' },
  ];
  const ids = encodePrompt(thread);
  const expected = [Bos, User, 70, 71, Bot, 72, 73, Eos, User, 74, 75, Bot];
  same(ids, expected, 'multi-turn char layout');
  if (ids.filter((id) => id === User).length !== 2) fail('user marker count');
  if (ids.filter((id) => id === Bot).length !== 2) fail('bot marker count');
  if (ids.filter((id) => id === Eos).length !== 1) fail('eos count');
  console.log('serialization ok');
}

async function checkGeneration(): Promise<void> {
  const seen: number[][] = [];
  let calls = 0;
  const model = {
    config: { maxSeq: 8 },
    lastLogits(ids: number[]): Float64Array {
      if (ids.length > 8) fail(`generator passed ${ids.length} ids`);
      if (ids[0] !== Bos) fail('generator dropped bos');
      seen.push(ids.slice());
      calls += 1;
      const logits = new Float64Array(128);
      logits.fill(-1);
      logits[calls < 3 ? 10 : Eos] = 5;
      return logits;
    },
  };
  const reply = await generateReply(model, [{ role: 'user', text: 'abcdefghij' }], { temperature: 0, maxNew: 4 });
  if (!seen.some((ids) => ids.includes(User))) fail('a long prompt lost the user marker before the forward pass');
  if (reply !== '%%') fail(`expected a two-piece reply, got ${JSON.stringify(reply)}`);

  let again = 0;
  const isolated = {
    config: { maxSeq: 8 },
    lastLogits(): Float64Array {
      again += 1;
      const logits = new Float64Array(128);
      logits.fill(-1);
      logits[again < 2 ? 10 : Eos] = 5;
      return logits;
    },
  };
  const second = await generateReply(isolated, [{ role: 'user', text: 'hi' }], { temperature: 0, maxNew: 4 });
  if (second !== '%') fail(`a later session was affected by the first reply: ${JSON.stringify(second)}`);
  console.log('generation ok');
}

function logitsAt(model: GPT, ids: number[], position: number): Float64Array {
  const tensor = model.forwardLogits(ids);
  const vocab = model.config.vocabSize;
  return tensor.data.slice(position * vocab, (position + 1) * vocab);
}

function assertClose(actual: Float64Array, expected: Float64Array, label: string): void {
  let worst = 0;
  for (let i = 0; i < actual.length; i++) {
    if (!Number.isFinite(actual[i]) || !Number.isFinite(expected[i])) fail(`${label} has a non-finite logit`);
    worst = Math.max(worst, Math.abs(actual[i] - expected[i]));
  }
  if (worst > 1e-6) fail(`${label} diverged by ${worst}`);
}

function checkAttention(): void {
  const config: ModelConfig = { vocabSize: 32, dModel: 16, nLayers: 2, nHeads: 2, dFf: 32, maxSeq: 16 };
  const model = new GPT(config, false, mulberry32(5));
  const ids = [Bos, User, 6, 7, 8, 9, Bot, 10, 11];
  for (let position = 0; position < 6; position++) {
    assertClose(logitsAt(model, ids, position), logitsAt(model, ids.slice(0, position + 1), position), `causal ${position}`);
  }
  const changed = ids.slice();
  changed[changed.length - 1] = 12;
  for (let position = 0; position < ids.length - 1; position++) {
    assertClose(logitsAt(model, ids, position), logitsAt(model, changed, position), `future edit ${position}`);
  }
  const padded = ids.concat([0, 0]);
  assertClose(logitsAt(model, ids, ids.length - 1), logitsAt(model, padded, ids.length - 1), 'right pad');

  const first = logitsAt(model, ids, ids.length - 1);
  logitsAt(model, [Bos, User, 6, Bot], 3);
  assertClose(logitsAt(model, ids, ids.length - 1), first, 'interleaved session');

  let threw = false;
  try {
    model.forwardLogits(Array.from({ length: config.maxSeq + 1 }, () => 6));
  } catch {
    threw = true;
  }
  if (!threw) fail('a row past maxSeq was accepted');
  model.forwardLogits(Array.from({ length: config.maxSeq }, () => 6));
  console.log('attention ok');
}

function checkUnicode(): void {
  const vocab = JSON.parse(readFileSync(resolve(__dirname, '../src/llm/vocab.json'), 'utf8')) as VocabFile;
  installVocab(vocab);
  const text = 'hello 🌈';
  const ids = encodePrompt([{ role: 'user', text }]);
  if (ids[0] !== Bos || ids[1] !== User || ids[ids.length - 1] !== Bot) fail(`unicode prompt shape ${ids.slice(0, 4).join(',')}`);
  if (ids.filter((id) => id === User).length !== 1 || ids.filter((id) => id === Bot).length !== 1) {
    fail('unicode prompt duplicated a role marker');
  }
  const decoded = decodeIds(ids.slice(2, -1));
  if (!decoded.includes('hello') || !decoded.includes('🌈')) fail(`unicode roundtrip was ${JSON.stringify(decoded)}`);
  console.log('unicode ok');
}

async function main(): Promise<void> {
  checkFixtures();
  checkSerialization();
  await checkGeneration();
  checkAttention();
  checkUnicode();
  console.log('context checks passed');
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
