import { readFileSync } from 'node:fs';
import { generateReply } from '../src/llm/generate';
import { GPT, type StoryFile } from '../src/llm/model';
import { installVocab, type VocabFile } from '../src/llm/tokenizer';
import { paramsFromHalves } from '../src/llm/weightsBin';

const story = JSON.parse(readFileSync('src/llm/story.json', 'utf8')) as StoryFile;
installVocab(JSON.parse(readFileSync('src/llm/vocab.json', 'utf8')) as VocabFile);
const bytes = readFileSync('assets/weights.bin');
const halves = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
const model = new GPT(story.config, false, () => 0.5);
model.load(paramsFromHalves(story, halves));

const fixture = JSON.parse(readFileSync('trainer/data/weights_match.json', 'utf8')) as {
  cases: { ids: number[]; logits: number[] }[];
};

async function main(): Promise<void> {
  let worst = 0;
  for (const { ids, logits } of fixture.cases) {
    const got = model.lastLogits(ids);
    for (let i = 0; i < got.length; i++) worst = Math.max(worst, Math.abs(got[i] - logits[i]));
  }
  console.log(`${model.paramCount} parameters, max abs diff ${worst}`);
  const reply = await generateReply(model, [{ role: 'user', text: 'hello' }], { temperature: 0, maxNew: 24 });
  console.log(`greedy reply to "hello": ${reply}`);
  if (worst > 1e-3) process.exit(1);
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
