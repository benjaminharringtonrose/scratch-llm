import { Bos, Bot, Eos, Pad, Unk, User, decodeIds, encodePrompt, hasVocab, type ChatTurn } from './tokenizer';

type LogitModel = {
  config: { maxSeq: number };
  lastLogits(ids: number[]): ArrayLike<number> | Promise<ArrayLike<number>>;
};

export type GenerateOptions = {
  maxNew?: number;
  onPartial?: (text: string) => void;
  shouldStop?: () => boolean;
  yieldEach?: boolean;
  /** 0 picks the most likely piece every time. */
  temperature?: number;
  topK?: number;
  topP?: number;
  /** Divides the logit of a piece already in the reply. */
  repetitionPenalty?: number;
  /** Never repeat an n-gram of reply pieces. 0 turns it off. */
  noRepeatNgram?: number;
  random?: () => number;
};

const DEFAULTS = {
  temperature: 0.7,
  topK: 40,
  topP: 0.9,
  repetitionPenalty: 1.2,
  noRepeatNgram: 3,
};

function fit(ids: number[], maxSeq: number): number[] {
  if (ids.length <= maxSeq) return ids;
  const tail = ids.slice(ids.length - maxSeq);
  tail[0] = Bos;
  if (ids[ids.length - 1] === Bot) tail[tail.length - 1] = Bot;
  return tail;
}

function banNgramRepeats(logits: Float64Array, generated: number[], size: number): void {
  if (size < 1 || generated.length < size - 1) return;
  const prefix = generated.slice(generated.length - (size - 1)).join();
  for (let i = 0; i + size <= generated.length; i++) {
    if (generated.slice(i, i + size - 1).join() === prefix) logits[generated[i + size - 1]] = -Infinity;
  }
}

function pick(logits: Float64Array, temperature: number, topK: number, topP: number, random: () => number): number {
  let best = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
  if (temperature <= 0 || !Number.isFinite(logits[best])) return best;

  const order: number[] = [];
  for (let i = 0; i < logits.length; i++) if (Number.isFinite(logits[i])) order.push(i);
  order.sort((a, b) => logits[b] - logits[a]);
  const candidates = order.slice(0, Math.max(1, topK));
  const top = logits[candidates[0]];
  const weights = candidates.map((id) => Math.exp((logits[id] - top) / temperature));
  const total = weights.reduce((sum, weight) => sum + weight, 0);

  let kept = 0;
  let mass = 0;
  while (kept < candidates.length && (kept === 0 || mass < topP)) mass += weights[kept++] / total;
  let roll = random() * mass * total;
  for (let i = 0; i < kept; i++) {
    roll -= weights[i];
    if (roll <= 0) return candidates[i];
  }
  return candidates[kept - 1];
}

/** Cuts an unfinished last sentence, unless that would leave nothing. */
function lastFullSentence(text: string): string {
  const end = Math.max(text.lastIndexOf('.'), text.lastIndexOf('!'), text.lastIndexOf('?'));
  return end > 0 ? text.slice(0, end + 1) : text;
}

export function presentReply(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return '';
  return trimmed
    .replace(/\bi\b/g, 'I')
    .replace(/(^|[.!?]\s+)([a-z])/g, (_match, lead: string, letter: string) => lead + letter.toUpperCase());
}

export async function generateReply(
  model: LogitModel,
  history: ChatTurn[],
  options: GenerateOptions = {},
): Promise<string> {
  const words = hasVocab();
  const maxNew = options.maxNew ?? (words ? 80 : 96);
  const temperature = options.temperature ?? DEFAULTS.temperature;
  const topK = options.topK ?? DEFAULTS.topK;
  const topP = options.topP ?? DEFAULTS.topP;
  const penalty = options.repetitionPenalty ?? (words ? DEFAULTS.repetitionPenalty : 1);
  const ngram = options.noRepeatNgram ?? (words ? DEFAULTS.noRepeatNgram : 0);
  const random = options.random ?? Math.random;

  let ids = fit(encodePrompt(history), model.config.maxSeq);
  const generated: number[] = [];
  let finished = false;
  for (let step = 0; step < maxNew; step++) {
    if (options.shouldStop?.()) {
      finished = true;
      break;
    }
    if (ids.length > model.config.maxSeq) ids = fit(ids, model.config.maxSeq);
    const logits = Float64Array.from(await model.lastLogits(ids));
    logits[Pad] = -Infinity;
    logits[Bos] = -Infinity;
    logits[User] = -Infinity;
    if (words) logits[Unk] = -Infinity;
    if (penalty !== 1) {
      for (const id of new Set(generated)) logits[id] = logits[id] > 0 ? logits[id] / penalty : logits[id] * penalty;
    }
    banNgramRepeats(logits, generated, ngram);

    const next = pick(logits, temperature, topK, topP, random);
    if (next === Eos || next === Pad || next === Bos || next === User) {
      finished = true;
      break;
    }
    ids.push(next);
    generated.push(next);
    const repeatedWords = generated.length >= 8 && generated.slice(-4).join() === generated.slice(-8, -4).join();
    const raw = decodeIds(generated);
    const repeatedChars = !words && raw.length >= 12 && raw.slice(-6) === raw.slice(-12, -6);
    if (repeatedWords) generated.splice(-4);
    if (repeatedWords || repeatedChars) {
      finished = true;
      break;
    }
    options.onPartial?.(presentReply(raw));
    if (options.yieldEach) await new Promise((resolve) => setTimeout(resolve, 0));
  }
  const raw = decodeIds(generated);
  return presentReply(finished ? raw : lastFullSentence(raw));
}
