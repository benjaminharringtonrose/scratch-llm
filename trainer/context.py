"""Turn-aware context fitting. Keep this in lockstep with src/llm/context.ts.

A row that already fits is returned as the same list. A longer row is rebuilt so
it still starts with bos, whole newer turns are preferred to a raw token tail,
and an in-progress bot reply (no closing eos) is kept ahead of older turns.
`dropped` is how many tokens shorter the row became.
"""

from __future__ import annotations

from typing import TypedDict

from text import BOS, BOT, EOS, USER


class ContextFit(TypedDict):
    ids: list[int]
    dropped: int


def fit_context(ids: list[int], max_seq: int) -> ContextFit:
    if max_seq < 1:
        raise ValueError(f"context length {max_seq}")
    if len(ids) <= max_seq:
        return {"ids": ids, "dropped": 0}

    pieces = _parse(ids)
    history = pieces
    open_ids: list[int] | None = None
    if pieces and _open(pieces[-1]):
        open_ids = pieces[-1]
        history = pieces[:-1]

    budget = max_seq - 1
    if open_ids is None:
        kept_open: list[int] = []
    elif len(open_ids) <= budget:
        kept_open = open_ids
    else:
        body = open_ids[1:] if open_ids[0] == BOT else open_ids
        room = max(0, max_seq - 2)
        kept_open = [BOT, *body[-room:]]
        if len(kept_open) > budget:
            kept_open = kept_open[:budget]
        result = [BOS, *kept_open][:max_seq]
        return {"ids": result, "dropped": len(ids) - len(result)}

    remaining = budget - len(kept_open)
    chosen: list[list[int]] = []
    for piece in reversed(history):
        if remaining <= 0:
            break
        marker = piece[0]
        if marker not in (USER, BOT):
            continue
        if len(piece) <= remaining:
            chosen.append(piece)
            remaining -= len(piece)
            continue
        cut = _partial(piece, remaining)
        if cut:
            chosen.append(cut)
        break
    chosen.reverse()
    result = [BOS, *[token for piece in chosen for token in piece], *kept_open]
    if len(result) > max_seq:
        raise RuntimeError(f"fitted context is {len(result)}")
    return {"ids": result, "dropped": len(ids) - len(result)}


def _parse(ids: list[int]) -> list[list[int]]:
    index = 1 if ids and ids[0] == BOS else 0
    pieces: list[list[int]] = []
    while index < len(ids):
        start = index
        if ids[index] in (USER, BOT):
            index += 1
            while index < len(ids) and ids[index] not in (USER, BOT):
                index += 1
        else:
            while index < len(ids) and ids[index] not in (USER, BOT):
                index += 1
        pieces.append(ids[start:index])
    return pieces


def _open(piece: list[int]) -> bool:
    return piece[0] == BOT and piece[-1] != EOS


def _partial(ids: list[int], room: int) -> list[int] | None:
    if room < 2 or ids[0] not in (USER, BOT):
        return None
    return [ids[0], *ids[1:][-(room - 1) :]]
