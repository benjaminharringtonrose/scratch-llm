import { Bos, Bot, Eos, Pad, Unk, User, appendPiece, encodePrompt, hasVocab, type ChatTurn } from './tokenizer';

type LogitModel = {
  config: { maxSeq: number };
  lastLogits(ids: number[]): ArrayLike<number> | Promise<ArrayLike<number>>;
};

export type GenerateOptions = {
  maxNew?: number;
  onPartial?: (text: string) => void;
  shouldStop?: () => boolean;
  yieldEach?: boolean;
};

function fit(ids: number[], maxSeq: number): number[] {
  if (ids.length <= maxSeq) return ids;
  const tail = ids.slice(ids.length - maxSeq);
  tail[0] = Bos;
  if (ids[ids.length - 1] === Bot) tail[tail.length - 1] = Bot;
  return tail;
}

function argmaxAllowed(logits: Float32Array | Float64Array): number {
  logits[Pad] = -Infinity;
  logits[Bos] = -Infinity;
  logits[User] = -Infinity;
  if (hasVocab()) logits[Unk] = -Infinity;
  let best = 0;
  let bestValue = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > bestValue) {
      bestValue = logits[i];
      best = i;
    }
  }
  return best;
}

export function presentReply(text: string): string {
  const trimmed = text.trimStart();
  if (!trimmed) return '';
  return trimmed.replace(/(^|[.!?]\s+)([a-z])/g, (_match, lead: string, letter: string) => lead + letter.toUpperCase());
}

export async function generateReply(
  model: LogitModel,
  history: ChatTurn[],
  options: GenerateOptions = {},
): Promise<string> {
  const maxNew = options.maxNew ?? (hasVocab() ? 48 : 96);
  let ids = fit(encodePrompt(history), model.config.maxSeq);
  let raw = '';
  const generated: number[] = [];
  for (let step = 0; step < maxNew; step++) {
    if (options.shouldStop?.()) break;
    if (ids.length > model.config.maxSeq) ids = fit(ids, model.config.maxSeq);
    const logits = await model.lastLogits(ids);
    const next = argmaxAllowed(logits instanceof Float32Array ? logits : Float64Array.from(logits));
    if (next === Eos || next === Pad || next === Bos || next === User) break;
    raw = appendPiece(raw, next);
    ids.push(next);
    generated.push(next);
    const repeatedWords = generated.length >= 8 && generated.slice(-4).join() === generated.slice(-8, -4).join();
    const repeatedChars = !hasVocab() && raw.length >= 12 && raw.slice(-6) === raw.slice(-12, -6);
    if (repeatedWords || repeatedChars) break;
    options.onPartial?.(presentReply(raw));
    if (options.yieldEach) await new Promise((resolve) => setTimeout(resolve, 0));
  }
  return presentReply(raw);
}
