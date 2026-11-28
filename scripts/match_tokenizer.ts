import { readFileSync } from 'node:fs';
import { decodeIds, encodeText, installVocab, type BpeVocab } from '../src/llm/tokenizer';

const fixture = JSON.parse(readFileSync('trainer/data/tokenizer_match.json', 'utf8')) as {
  vocab: BpeVocab;
  samples: { text: string; ids: number[]; decoded: string }[];
};

installVocab(fixture.vocab);
let failed = 0;
for (const sample of fixture.samples) {
  const ids = encodeText(sample.text);
  const decoded = decodeIds(ids);
  if (ids.join() !== sample.ids.join() || decoded !== sample.decoded) {
    failed += 1;
    console.log(`mismatch: ${JSON.stringify(sample.text)}`);
    console.log(`  python ${sample.ids.join(',')} ${JSON.stringify(sample.decoded)}`);
    console.log(`  ts     ${ids.join(',')} ${JSON.stringify(decoded)}`);
  }
}
console.log(`${fixture.samples.length - failed}/${fixture.samples.length} samples match`);
if (failed) process.exit(1);
