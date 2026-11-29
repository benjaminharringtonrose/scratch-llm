import { Bos, Bot, Eos, User } from './tokenizer';

export type ContextFit = { ids: number[]; dropped: number };

type Piece = { ids: number[] };

/**
 * Fits a chat row into maxSeq without cutting through a turn when a whole older
 * turn can be dropped instead.
 *
 * The row always starts with bos. Newest user and bot spans are kept whole.
 * The oldest span that does not fit keeps its role marker and the end of its
 * text. An in-progress reply (a bot span that has not emitted eos) is kept
 * ahead of older turns, and if that reply alone is too long the row is
 * bos, bot, and the tail of the reply. `dropped` is how many tokens shorter
 * the row became. A row that already fits is returned unchanged.
 */
export function fitContext(ids: number[], maxSeq: number): ContextFit {
  if (maxSeq < 1) throw new Error(`context length ${maxSeq}`);
  if (ids.length <= maxSeq) return { ids, dropped: 0 };

  const pieces = parsePieces(ids);
  let history = pieces;
  let open: Piece | null = null;
  if (pieces.length > 0 && isOpenReply(pieces[pieces.length - 1])) {
    open = pieces[pieces.length - 1];
    history = pieces.slice(0, -1);
  }

  const budget = maxSeq - 1;
  let openIds: number[];
  if (!open) openIds = [];
  else if (open.ids.length <= budget) openIds = open.ids;
  else {
    const body = open.ids[0] === Bot ? open.ids.slice(1) : open.ids;
    const room = Math.max(0, maxSeq - 2);
    openIds = [Bot, ...body.slice(-room)];
    if (openIds.length > budget) openIds = openIds.slice(0, budget);
    const result = [Bos, ...openIds].slice(0, maxSeq);
    return { ids: result, dropped: ids.length - result.length };
  }

  let remaining = budget - openIds.length;
  const chosen: number[][] = [];
  for (let index = history.length - 1; index >= 0 && remaining > 0; index--) {
    const piece = history[index];
    const marker = piece.ids[0];
    if (marker !== User && marker !== Bot) continue;
    if (piece.ids.length <= remaining) {
      chosen.push(piece.ids);
      remaining -= piece.ids.length;
      continue;
    }
    const cut = partialPiece(piece.ids, remaining);
    if (cut) chosen.push(cut);
    break;
  }
  chosen.reverse();
  const result = [Bos, ...chosen.flat(), ...openIds];
  if (result.length > maxSeq) throw new Error(`fitted context is ${result.length}`);
  return { ids: result, dropped: ids.length - result.length };
}

function parsePieces(ids: number[]): Piece[] {
  let index = ids[0] === Bos ? 1 : 0;
  const pieces: Piece[] = [];
  while (index < ids.length) {
    const start = index;
    if (ids[index] === User || ids[index] === Bot) {
      index += 1;
      while (index < ids.length && ids[index] !== User && ids[index] !== Bot) index += 1;
    } else {
      while (index < ids.length && ids[index] !== User && ids[index] !== Bot) index += 1;
    }
    pieces.push({ ids: ids.slice(start, index) });
  }
  return pieces;
}

function isOpenReply(piece: Piece): boolean {
  const ids = piece.ids;
  return ids[0] === Bot && ids[ids.length - 1] !== Eos;
}

/** Role marker plus the tail of the span. Needs room for the marker and one content id. */
function partialPiece(ids: number[], room: number): number[] | null {
  if (room < 2) return null;
  const marker = ids[0];
  if (marker !== User && marker !== Bot) return null;
  return [marker, ...ids.slice(1).slice(-(room - 1))];
}
