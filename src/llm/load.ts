import weights from './weights.json';
import { GPT, type WeightsFile } from './model';

let cached: GPT | null = null;

export function getModel(): GPT {
  if (!cached) cached = GPT.fromJSON(weights as WeightsFile, false);
  return cached;
}
