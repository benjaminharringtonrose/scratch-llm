import { callResult } from './calculator';
import { fitContext } from './context';
import { Bos, Eos, Pad, Unk, User, decodeIds, encodePrompt, encodeText, type ChatTurn } from './tokenizer';

type LogitModel = {
  config: { maxSeq: number };
  lastLogits(ids: number[]): Promise<ArrayLike<number>>;
};

export type GenerateOptions = {
  maxNew?: number;
  onPartial?: (text: string) => void;
  shouldStop?: () => boolean;
  /** 0 picks the most likely piece every time. */
  temperature?: number;
  topK?: number;
  topP?: number;
  /** Divides the logit of a piece already in the reply (not digits or arithmetic signs). */
  repetitionPenalty?: number;
  random?: () => number;
};

const DEFAULTS = {
  maxNew: 512,
  temperature: 0.7,
  topK: 40,
  topP: 0.9,
  repetitionPenalty: 1.1,
};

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

/**
 * Pieces the repetition penalty leaves alone. Every digit is its own piece, so
 * an answer like "156 + 289 = 445" has to repeat digits and signs; penalizing
 * them pushed the model toward wrong digits.
 */
const UNPENALIZED = /^\s?(?:\d|[+\-×÷*/=]|<<|>>)$/;
const unpenalized = new Map<number, boolean>();

function penalized(id: number): boolean {
  let exempt = unpenalized.get(id);
  if (exempt === undefined) {
    exempt = UNPENALIZED.test(decodeIds([id]));
    unpenalized.set(id, exempt);
  }
  return !exempt;
}

/**
 * Live conversations showed the model answering a new question, or a correction, with its last reply
 * word for word. Once a reply has copied the start of the previous one for COPY_LIMIT pieces, the piece
 * that would continue the copy is ruled out. Short replies may repeat ("Canberra." asked twice).
 */
const COPY_LIMIT = 8;
const SHORT_REPLY = 12;

function previousReply(history: ChatTurn[]): number[] {
  for (let i = history.length - 1; i >= 0; i--) {
    if (history[i].role === 'bot') return encodeText(history[i].text.trim());
  }
  return [];
}

/** The piece that would make `generated` a longer copy of the start of `previous`, if it is one. */
export function copyContinuation(previous: number[], generated: number[]): number | null {
  if (previous.length < SHORT_REPLY || generated.length < COPY_LIMIT || generated.length >= previous.length) return null;
  for (let i = 0; i < generated.length; i++) if (generated[i] !== previous[i]) return null;
  return previous[generated.length];
}

/** Cuts an unfinished last sentence, unless that would leave nothing. */
function lastFullSentence(text: string): string {
  const end = Math.max(text.lastIndexOf('.'), text.lastIndexOf('!'), text.lastIndexOf('?'), text.lastIndexOf('\n'));
  return end > 0 ? text.slice(0, end + 1) : text;
}

export async function generateReply(
  model: LogitModel,
  history: ChatTurn[],
  options: GenerateOptions = {},
): Promise<string> {
  const maxNew = options.maxNew ?? DEFAULTS.maxNew;
  const temperature = options.temperature ?? DEFAULTS.temperature;
  const topK = options.topK ?? DEFAULTS.topK;
  const topP = options.topP ?? DEFAULTS.topP;
  const penalty = options.repetitionPenalty ?? DEFAULTS.repetitionPenalty;
  const random = options.random ?? Math.random;

  let ids = fitContext(encodePrompt(history), model.config.maxSeq).ids;
  const previous = previousReply(history);
  const generated: number[] = [];
  let finished = false;
  for (let step = 0; step < maxNew; step++) {
    if (options.shouldStop?.()) {
      finished = true;
      break;
    }
    if (ids.length > model.config.maxSeq) ids = fitContext(ids, model.config.maxSeq).ids;
    const logits = Float64Array.from(await model.lastLogits(ids));
    logits[Pad] = -Infinity;
    logits[Bos] = -Infinity;
    logits[User] = -Infinity;
    logits[Unk] = -Infinity;
    if (penalty !== 1) {
      for (const id of new Set(generated)) {
        if (penalized(id)) logits[id] = logits[id] > 0 ? logits[id] / penalty : logits[id] * penalty;
      }
    }

    const copying = copyContinuation(previous, generated);
    if (copying !== null) logits[copying] = -Infinity;

    const next = pick(logits, temperature, topK, topP, random);
    if (next === Eos) {
      finished = true;
      break;
    }
    ids.push(next);
    generated.push(next);
    // The model called the calculator ("<<156 + 289>>"): put the result in and let it go on from there.
    if (decodeIds([next]).endsWith('>>')) {
      const inserted = callResult(decodeIds(generated));
      if (inserted !== null) {
        const extra = encodeText(inserted);
        ids.push(...extra);
        generated.push(...extra);
      }
    }
    // A loop of the same few pieces never ends on its own.
    const looping = generated.length >= 16 && generated.slice(-8).join() === generated.slice(-16, -8).join();
    if (looping) {
      generated.splice(-8);
      finished = true;
      break;
    }
    options.onPartial?.(decodeIds(generated).trim());
  }
  const raw = decodeIds(generated).trim();
  return finished ? raw : lastFullSentence(raw);
}
