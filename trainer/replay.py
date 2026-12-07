"""Replay a chat shared from the phone (the app's Share button, a Markdown file) through a checkpoint.

    replay.py CHAT.md CHECKPOINT

Greedy decoding, two ways: the checkpoint's own replies stay in the context ("own"), and the phone's
replies stay in the context so only each next reply is new ("phone"), which shows where it would
have gone differently. Shared chats live in evals/shared/.
"""

from __future__ import annotations

import argparse
import re
import sys

from eval import device_name, reply
from export import load_source
from text import BOS, BOT, EOS, USER


def turns(path: str) -> list[tuple[str, str]]:
    blocks = re.findall(r"^## (User|Scratch)[^\n]*\n\n(.*?)(?=\n## |\Z)", open(path, encoding="utf-8").read(), re.S | re.M)
    return [(blocks[i][1].strip(), blocks[i + 1][1].strip()) for i in range(0, len(blocks) - 1, 2)]


def main() -> None:
    path, source = sys.argv[1], sys.argv[2]
    model, tokenizer, _ = load_source(argparse.Namespace(source=source, random=None))
    device = device_name()
    model.to(device).eval()
    for mode in ("own", "phone"):
        print(f"\n=== {mode} replies in context ===")
        ids = [BOS]
        for user, phone in turns(path):
            ids += [USER, *tokenizer.encode(user), BOT]
            out = reply(model, tokenizer, ids, device, 200)
            print(f"USER: {user}\n  {source.split('/')[-2] if '/' in source else source}: {tokenizer.decode(out)}"
                  + (f"\n  phone: {phone}" if mode == "phone" else ""))
            ids += [*(out if mode == "own" else tokenizer.encode(phone)), EOS]


if __name__ == "__main__":
    main()
