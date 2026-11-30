/**
 * Byte-level BPE, the same as trainer/text.py. Case and newlines are kept, and the split pattern
 * comes from vocab.json so the app always splits text the way the tokenizer was trained.
 */

export const Pad = 0;
export const Bos = 1;
export const Eos = 2;
export const User = 3;
export const Bot = 4;
export const Unk = 5;

export type VocabFile = { kind: 'bpe'; pretoken: string; pieces: string[]; merges: string[] };
export type ChatTurn = { role: 'user' | 'bot'; text: string };

type Vocab = {
  pieces: string[];
  lookup: Map<string, number>;
  ranks: Map<string, number>;
  pretoken: RegExp;
  cache: Map<string, number[]>;
};

let vocab: Vocab | null = null;

const QUOTES: [string, string][] = [
  ['\u2019', "'"],
  ['\u2018', "'"],
  ['\u201c', '"'],
  ['\u201d', '"'],
  ['\r\n', '\n'],
];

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

export function installVocab(file: VocabFile): void {
  if (file.kind !== 'bpe' || !file.pretoken) throw new Error('vocab.json is from an older model. Run npm run model:export.');
  vocab = {
    pieces: file.pieces,
    lookup: new Map(file.pieces.map((piece, index) => [piece, index])),
    ranks: new Map(file.merges.map((merge, rank) => [merge, rank])),
    pretoken: new RegExp(file.pretoken, 'gu'),
    cache: new Map(),
  };
}

function installed(): Vocab {
  if (!vocab) throw new Error('installVocab has not run');
  return vocab;
}

export function normalize(text: string): string {
  for (const [from, to] of QUOTES) text = text.replaceAll(from, to);
  return text;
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
      text += '\uFFFD';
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
  let parts = Array.from(word);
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
    parts = merged;
  }
  return parts;
}

export function encodeText(text: string): number[] {
  const v = installed();
  const ids: number[] = [];
  for (const pretoken of normalize(text).match(v.pretoken) ?? []) {
    let cached = v.cache.get(pretoken);
    if (!cached) {
      const word = utf8Bytes(pretoken)
        .map((byte) => BYTE_TO_CHAR[byte])
        .join('');
      cached = mergeWord(word, v.ranks).map((piece) => v.lookup.get(piece) ?? Unk);
      if (v.cache.size > 50_000) v.cache.clear();
      v.cache.set(pretoken, cached);
    }
    for (const id of cached) ids.push(id);
  }
  return ids;
}

export function decodeIds(ids: number[]): string {
  const { pieces } = installed();
  const bytes: number[] = [];
  for (const id of ids) {
    if (id <= Unk || id >= pieces.length) continue;
    for (const char of pieces[id]) bytes.push(CHAR_TO_BYTE.get(char) ?? 63);
  }
  return utf8Text(bytes);
}

/** bos, then each user message and finished bot reply, then bot so the model starts a reply. */
export function encodePrompt(messages: ChatTurn[]): number[] {
  const ids = [Bos];
  for (const message of messages) {
    if (message.role === 'user') ids.push(User, ...encodeText(message.text));
    else ids.push(Bot, ...encodeText(message.text), Eos);
  }
  ids.push(Bot);
  return ids;
}
