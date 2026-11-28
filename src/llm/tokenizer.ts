/** Character tokenizer, or a word vocab installed from trained weights. */

export const Pad = 0;
export const Bos = 1;
export const Eos = 2;
export const User = 3;
export const Bot = 4;
export const Unk = 5;
export const CHAR0 = 5;
export const VOCAB_SIZE = CHAR0 + 95;

let pieces: string[] | null = null;
let lookup: Map<string, number> | null = null;

export function installVocab(vocab: string[]): void {
  pieces = vocab;
  lookup = new Map(vocab.map((token, index) => [token, index]));
}

export function hasVocab(): boolean {
  return pieces !== null;
}

export type Turn = { user: string; bot: string };
export type ChatTurn = { role: 'user' | 'bot'; text: string };

export function encodeText(text: string): number[] {
  if (pieces && lookup) return wordTokens(text).map((token) => lookup?.get(token) ?? Unk);
  return encodeChars(text);
}

function encodeChars(text: string): number[] {
  const ids: number[] = [];
  const lower = text.toLowerCase();
  for (let i = 0; i < lower.length; i++) {
    const code = lower.charCodeAt(i);
    if (code >= 32 && code <= 126) ids.push(CHAR0 + (code - 32));
  }
  return ids;
}

function wordTokens(text: string): string[] {
  const normalized = text.toLowerCase().replaceAll('\u2019', "'").replaceAll('\u2018', "'");
  return normalized.match(/[a-z0-9]+(?:'[a-z]+)?|[^\s]/g) ?? [];
}

export function appendPiece(text: string, id: number): string {
  if (!pieces) return text + idToChar(id);
  if (id <= Unk || id >= pieces.length) return text;
  const piece = pieces[id];
  if (!text) return piece;
  if (/^[,.!?;:'"]/.test(piece) || piece.startsWith("'")) return text + piece;
  return `${text} ${piece}`;
}

export function idToChar(id: number): string {
  if (id < CHAR0) return '';
  const code = 32 + (id - CHAR0);
  if (code < 32 || code > 126) return '';
  return String.fromCharCode(code);
}

export function encodeTraining(turns: Turn[]): number[] {
  const ids = [Bos];
  for (const turn of turns) {
    ids.push(User, ...encodeText(turn.user), Bot, ...encodeText(turn.bot), Eos);
  }
  return ids;
}

export function encodePrompt(messages: ChatTurn[]): number[] {
  const ids = [Bos];
  for (const message of messages) {
    if (message.role === 'user') ids.push(User, ...encodeText(message.text));
    else ids.push(Bot, ...encodeText(message.text), Eos);
  }
  ids.push(Bot);
  return ids;
}

/** 1 where the next token is part of a bot reply, including the closing eos. */
export function botTargetMask(ids: number[]): Float64Array {
  const mask = new Float64Array(Math.max(0, ids.length - 1));
  let inBot = false;
  for (let i = 0; i < mask.length; i++) {
    if (ids[i] === Bot) inBot = true;
    else if (ids[i] === User || ids[i] === Bos) inBot = false;
    const target = ids[i + 1];
    if (inBot && target !== User && target !== Bos) mask[i] = 1;
    if (target === Eos) inBot = false;
  }
  return mask;
}
