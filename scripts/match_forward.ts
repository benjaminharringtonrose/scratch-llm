import { readFileSync } from 'node:fs';
import { GPT, type WeightsFile } from '../src/llm/model';

const payload = JSON.parse(readFileSync('trainer/data/match.json', 'utf8')) as {
  ids: number[];
  logits: number[];
  weights: WeightsFile;
};

const model = GPT.fromJSON(payload.weights, false);
const logits = model.lastLogits(payload.ids);
let max = 0;
for (let i = 0; i < logits.length; i++) max = Math.max(max, Math.abs(logits[i] - payload.logits[i]));
console.log(`max abs diff ${max}`);
if (max > 1e-4) process.exit(1);
