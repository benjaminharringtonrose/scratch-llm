/** Character tokenizer, or a word or byte-level BPE vocab installed from trained weights. */

export const Pad = 0;
export const Bos = 1;
export const Eos = 2;
export const User = 3;
export const Bot = 4;
export const Unk = 5;
export const CHAR0 = 5;
export const VOCAB_SIZE = CHAR0 + 95;

export type BpeVocab = { kind: 'bpe'; pieces: string[]; merges: string[] };
export type VocabFile = string[] | BpeVocab;

type Bpe = { ranks: Map<string, number>; cache: Map<string, number[]> };

let pieces: string[] | null = null;
let lookup: Map<string, number> | null = null;
let bpe: Bpe | null = null;

// Must match PRETOKEN in trainer/text.py.
const PRETOKEN = / ?[a-z]+| ?[0-9]| ?[^\sa-z0-9]+|\s+/g;

const BYTE_TO_CHAR: string[] = [];
const CHAR_TO_BYTE = new Map<string, number>();
{
  const printable = (byte: number) =>
    (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174 && byte <= 255);
  let extra = 0;
  for (let byte = 0; byte < 256; byte++) {
    const char = String.fromCharCode(printable(byte) ? byte : 256 + extra++);
    BYTE_TO_CHAR[byte] = char;
    CHAR_TO_BYTE.set(char, byte);
  }
}

export function installVocab(vocab: VocabFile): void {
  if (Array.isArray(vocab)) {
    pieces = vocab;
    bpe = null;
  } else {
    pieces = vocab.pieces;
    bpe = { ranks: new Map(vocab.merges.map((merge, rank) => [merge, rank])), cache: new Map() };
  }
  lookup = new Map(pieces.map((token, index) => [token, index]));
}

export function hasVocab(): boolean {
  return pieces !== null;
}

export function usesBpe(): boolean {
  return bpe !== null;
}

export type Turn = { user: string; bot: string };
export type ChatTurn = { role: 'user' | 'bot'; text: string };

export function normalize(text: string): string {
  return text.toLowerCase().replaceAll('\u2019', "'").replaceAll('\u2018', "'").replace(/\s+/g, ' ').trim();
}

export function encodeText(text: string): number[] {
  if (pieces && lookup && bpe) return encodeBpe(normalize(text), lookup, bpe);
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

function utf8Bytes(text: string): number[] {
  const bytes: number[] = [];
  for (const char of text) {
    const code = char.codePointAt(0) ?? 0;
    if (code < 0x80) bytes.push(code);
    else if (code < 0x800) bytes.push(0xc0 | (code >> 6), 0x80 | (code & 63));
    else if (code < 0x10000) bytes.push(0xe0 | (code >> 12), 0x80 | ((code >> 6) & 63), 0x80 | (code & 63));
    else
      bytes.push(0xf0 | (code >> 18), 0x80 | ((code >> 12) & 63), 0x80 | ((code >> 6) & 63), 0x80 | (code & 63));
  }
  return bytes;
}

/** Decodes UTF-8 and drops an incomplete trailing character, which a streamed reply can end with. */
function utf8Text(bytes: number[]): string {
  let text = '';
  let i = 0;
  while (i < bytes.length) {
    const lead = bytes[i];
    const width = lead < 0x80 ? 1 : lead >= 0xf0 ? 4 : lead >= 0xe0 ? 3 : lead >= 0xc0 ? 2 : 0;
    if (width === 0) {
      i += 1;
      continue;
    }
    if (i + width > bytes.length) break;
    let code = width === 1 ? lead : lead & (0xff >> (width + 1));
    let valid = true;
    for (let k = 1; k < width; k++) {
      const next = bytes[i + k];
      if ((next & 0xc0) !== 0x80) valid = false;
      code = (code << 6) | (next & 63);
    }
    text += valid ? String.fromCodePoint(code) : '\uFFFD';
    i += valid ? width : 1;
  }
  return text;
}

function mergeWord(word: string, ranks: Map<string, number>): string[] {
  const parts = Array.from(word);
  while (parts.length > 1) {
    let best = -1;
    let bestRank = Infinity;
    for (let i = 0; i < parts.length - 1; i++) {
      const rank = ranks.get(`${parts[i]} ${parts[i + 1]}`);
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank;
        best = i;
      }
    }
    if (best < 0) break;
    const left = parts[best];
    const right = parts[best + 1];
    const merged: string[] = [];
    for (let i = 0; i < parts.length; i++) {
      if (i < parts.length - 1 && parts[i] === left && parts[i + 1] === right) {
        merged.push(left + right);
        i += 1;
      } else merged.push(parts[i]);
    }
    parts.splice(0, parts.length, ...merged);
  }
  return parts;
}

function encodeBpe(text: string, table: Map<string, number>, model: Bpe): number[] {
  const ids: number[] = [];
  for (const pretoken of text.match(PRETOKEN) ?? []) {
    let cached = model.cache.get(pretoken);
    if (!cached) {
      const word = utf8Bytes(pretoken)
        .map((byte) => BYTE_TO_CHAR[byte])
        .join('');
      cached = mergeWord(word, model.ranks).map((piece) => table.get(piece) ?? Unk);
      model.cache.set(pretoken, cached);
    }
    ids.push(...cached);
  }
  return ids;
}

export function decodeIds(ids: number[]): string {
  if (!pieces) return ids.map(idToChar).join('');
  const vocab = pieces;
  const kept = ids.filter((id) => id > Unk && id < vocab.length);
  if (bpe) {
    const bytes: number[] = [];
    for (const id of kept) for (const char of vocab[id]) bytes.push(CHAR_TO_BYTE.get(char) ?? 63);
    return utf8Text(bytes);
  }
  let text = '';
  for (const id of kept) {
    const piece = vocab[id];
    if (!text) text = piece;
    else if (/^[,.!?;:'"]/.test(piece)) text += piece;
    else text += ` ${piece}`;
  }
  return text;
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
