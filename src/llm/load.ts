import weights from './weights.json';
import { GPT, type WeightsFile } from './model';
import { installVocab } from './tokenizer';

let cached: GPT | null = null;

export function getModel(): GPT {
  if (!cached) {
    const file = weights as WeightsFile;
    if (file.vocab) installVocab(file.vocab);
    cached = GPT.fromJSON(file, false);
  }
  return cached;
}
