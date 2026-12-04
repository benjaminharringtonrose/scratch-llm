"""Build tokenized training data from the Hugging Face Hub.

    data.py tokenizer   train the BPE tokenizer on a sample of every source -> data/tokenizer.json
    data.py build       tokenize every source into shards                     -> data/<source>/...
    data.py all         both

Each source is a list of parquet files on the Hub. One worker process handles one file: it downloads
it, tokenizes every document as bos + text + eos (conversations use the chat layout), and writes
data/<source>/{train,val}_<part>.bin (token ids) and .idx (uint64 start offset of every document).
One document in VAL_EVERY goes to val. A finished part writes a .done file, so an interrupted build
resumes, and the parquet is deleted once its part is done. data/manifest.json totals the build.

Run configs choose how much of each source to train on, so the build only needs enough files.
--files source=N overrides a source's file count; --limit-docs N reads only N documents per file
(and streams instead of downloading), which is how the laptop tests the pipeline. --only a,b builds
just those sources and keeps the rest of data/manifest.json.

The SFT-only sources (math, code, code_alpaca) have no share of the tokenizer sample, so adding them
does not change the tokenizer.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from text import BOS, BOT, EOS, USER, Tokenizer, batched

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VOCAB_SIZE = 32768
VAL_EVERY = 100
# Other assistants' names: a conversation that mentions one would teach Scratch to claim it.
OTHER_ASSISTANTS = re.compile(
    r"\b(?:SmolLM|Hugging ?Face|ChatGPT|OpenAI|GPT-?[345]|Claude|Anthropic|LLaMA|Llama|Meta AI|Gemini|Bard|"
    r"Qwen|Mistral|Alibaba|DeepSeek|Copilot|language model developed by|AI assistant developed by)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Source:
    repo: str
    prefix: str
    files: int
    kind: str  # text, wiki, messages, alpaca, or generated (scratch, math)
    sample_share: float  # of the tokenizer training sample


SOURCES: dict[str, Source] = {
    "fineweb_edu": Source("HuggingFaceFW/fineweb-edu", "sample/10BT/", 5, "text", 0.42),
    "cosmopedia": Source("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/", 4, "text", 0.15),
    "wikipedia": Source("wikimedia/wikipedia", "20231101.en/", 12, "wiki", 0.20),
    "stories": Source("roneneldan/TinyStories", "data/train-", 1, "text", 0.05),
    "chat": Source("HuggingFaceTB/smol-smoltalk", "data/train-", 4, "messages", 0.15),
    "scratch": Source("", "", 1, "scratch", 0.03),
    # SFT only: arithmetic worked step by step (math_chats.py), and Python instructions
    "math": Source("", "", 1, "math", 0.0),
    "code": Source("HuggingFaceTB/smoltalk", "data/self-oss-instruct/train", 1, "messages", 0.0),
    "code_alpaca": Source("iamtarun/python_code_instructions_18k_alpaca", "data/train-", 1, "alpaca", 0.0),
}
# A reply that states what its code prints ("# Output: 55", "// Logs: 55", "This will output: ...") teaches a
# small model to assert results it cannot compute; those claims are cut from every reply, the code is kept.
# A comment marker (# or //) counts only at the start of a line or after a space, so URLs survive.
OUTPUT_COMMENT = re.compile(
    r"[ \t]*(?<![^\s])(?:#|//)\s*(?:(?:Outputs?|Prints?|Logs?|Expected(?: output)?|Result)\b|->|=>|→).*$",
    re.IGNORECASE | re.MULTILINE,
)
OUTPUT_BLOCK = re.compile(r"[^\n]*\b(?:will output|will print|will log|would output|would print|would log|"
                          r"the output (?:is|will be)|Output:|Outputs:|Prints:|Logs:)[^\n]*\n+```[^\n]*\n.*?```",
                          re.IGNORECASE | re.DOTALL)
CODE_INTROS = ["Here is the code:", "Here's a Python solution:", "Sure! Here it is in Python:", "Here is one way to do it:", ""]
MAX_ALPACA_CHARS = 1500


def list_files(source: Source) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(source.repo, repo_type="dataset")
    return sorted(f for f in files if f.startswith(source.prefix) and f.endswith(".parquet"))[: source.files]


def without_claimed_outputs(reply: str) -> str:
    if "```" not in reply:
        return reply
    reply = OUTPUT_BLOCK.sub("", reply)
    parts = reply.split("```")
    parts[1::2] = [OUTPUT_COMMENT.sub("", part) for part in parts[1::2]]
    return re.sub(r"\n{3,}", "\n\n", "```".join(parts)).strip()


def chat_turns(messages: Any) -> list[tuple[str, str]] | None:
    """User and assistant pairs, or None when the conversation does not fit the chat layout."""
    turns: list[tuple[str, str]] = []
    pending: str | None = None
    for message in messages:
        role, content = message["role"], message["content"].strip()
        if role == "system":
            continue
        if role == "user" and pending is None:
            pending = content
        elif role == "assistant" and pending is not None:
            if OTHER_ASSISTANTS.search(content):
                return None
            turns.append((pending, without_claimed_outputs(content)))
            pending = None
        else:
            return None
    return turns or None


def alpaca_turns(row: dict[str, str]) -> list[tuple[str, str]] | None:
    """One instruction and its code, fenced as Python, or None when the code is long."""
    instruction, extra = row["instruction"].strip(), (row.get("input") or "").strip()
    code = row["output"].strip()
    if code.startswith("# Python code"):
        code = code.split("\n", 1)[-1].strip()
    if not instruction or not code or len(code) > MAX_ALPACA_CHARS or "```" in code:
        return None
    if extra and extra.lower() not in ("not applicable", "none", "n/a"):
        instruction = f"{instruction}\n\n{extra}"
    intro = CODE_INTROS[sum(map(ord, instruction)) % len(CODE_INTROS)]
    reply = f"```python\n{code}\n```"
    return [(instruction, f"{intro}\n\n{reply}" if intro else reply)]


def documents(name: str, path: str | None, limit: int | None, stream: bool = False) -> Iterator[Any]:
    """Text strings, or lists of turns for chat sources, from one file of a source.

    A limit, or `stream`, reads row groups over HTTP instead of downloading the whole file.
    """
    source = SOURCES[name]
    if source.kind == "scratch":
        from scratch_chats import scratch_conversations

        yield from scratch_conversations()[:limit]
        return
    if source.kind == "math":
        from math_chats import math_conversations

        yield from math_conversations(limit or 200_000)
        return
    import pyarrow.parquet as pq

    columns = {"text": ["text"], "wiki": ["title", "text"], "messages": ["messages"],
               "alpaca": ["instruction", "input", "output"]}[source.kind]
    download = limit is None and not stream
    if download:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(source.repo, path, repo_type="dataset", local_dir=DATA / "downloads" / name)
        handle = pq.ParquetFile(local)
    else:
        from huggingface_hub import HfFileSystem

        handle = pq.ParquetFile(HfFileSystem().open(f"datasets/{source.repo}/{path}"))
    count = 0
    for group in range(handle.num_row_groups):
        for row in handle.read_row_group(group, columns=columns).to_pylist():
            if source.kind == "text":
                doc = row["text"].strip()
            elif source.kind == "wiki":
                doc = f"{row['title']}\n\n{row['text'].strip()}"
            elif source.kind == "alpaca":
                doc = alpaca_turns(row)
            else:
                doc = chat_turns(row["messages"])
            if not doc:
                continue
            yield doc
            count += 1
            if limit is not None and count >= limit:
                return
    if download:
        os.remove(local)


def encode_docs(tokenizer: Tokenizer, docs: list[Any]) -> list[list[int]]:
    if isinstance(docs[0], str):
        return [[BOS, *ids, EOS] for ids in tokenizer.encode_batch(docs)]
    texts = [text for turns in docs for turn in turns for text in turn]
    encoded = iter(tokenizer.encode_batch(texts))
    rows = []
    for turns in docs:
        ids = [BOS]
        for _ in turns:
            ids += [USER, *next(encoded), BOT, *next(encoded), EOS]
        rows.append(ids)
    return rows


class ShardWriter:
    def __init__(self, path: Path) -> None:
        self.tokens = open(path.with_suffix(".bin.tmp"), "wb")
        self.path = path
        self.starts: list[int] = []
        self.count = 0

    def add(self, ids: list[int]) -> None:
        self.starts.append(self.count)
        self.tokens.write(np.asarray(ids, dtype=np.uint16).tobytes())
        self.count += len(ids)

    def close(self) -> None:
        self.tokens.close()
        os.replace(self.path.with_suffix(".bin.tmp"), self.path.with_suffix(".bin"))
        np.asarray(self.starts, dtype=np.uint64).tofile(self.path.with_suffix(".idx"))


def build_part(task: tuple[str, int, str | None, int | None]) -> dict[str, Any]:
    name, part, path, limit = task
    out = DATA / name
    done = out / f"{part:03d}.done"
    if done.exists():
        return json.loads(done.read_text())
    started = time.time()
    tokenizer = Tokenizer.from_payload(json.loads((DATA / "tokenizer.json").read_text()))
    train = ShardWriter(out / f"train_{part:03d}")
    val = ShardWriter(out / f"val_{part:03d}")
    index = 0
    for batch in batched(documents(name, path, limit), 512):
        for ids in encode_docs(tokenizer, batch):
            (val if index % VAL_EVERY == 0 else train).add(ids)
            index += 1
    train.close()
    val.close()
    stats = {"source": name, "part": part, "file": path, "docs": index, "train": train.count, "val": val.count}
    done.write_text(json.dumps(stats))
    print(f"{name} part {part}: {index:,} docs, {train.count:,} train tokens in {time.time() - started:.0f}s", flush=True)
    return stats


def train_tokenizer(sample_chars: int, limit: int | None) -> None:
    def sample() -> Iterator[str]:
        for name, source in SOURCES.items():
            quota = int(sample_chars * source.sample_share)
            if quota == 0:
                continue
            taken = 0
            files = [None] if not source.repo else list_files(source)
            for path in files:
                for doc in documents(name, path, limit, stream=True):
                    texts = [doc] if isinstance(doc, str) else [text for turn in doc for text in turn]
                    for text in texts:
                        yield text
                        taken += len(text)
                    if taken >= quota:
                        break
                if taken >= quota:
                    break
            print(f"tokenizer sample: {name} {taken:,} chars", flush=True)

    started = time.time()
    tokenizer = Tokenizer.train(sample(), VOCAB_SIZE)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "tokenizer.json").write_text(json.dumps(tokenizer.payload()), encoding="utf-8")
    print(f"tokenizer: {len(tokenizer)} pieces in {time.time() - started:.0f}s", flush=True)


def build(workers: int, limit: int | None, only: list[str] | None = None) -> None:
    tasks = []
    for name, source in SOURCES.items():
        if only and name not in only:
            continue
        (DATA / name).mkdir(parents=True, exist_ok=True)
        files = [None] if not source.repo else list_files(source)
        tasks += [(name, part, path, limit) for part, path in enumerate(files)]
    print(f"{len(tasks)} parts on {workers} workers", flush=True)
    with Pool(workers) as pool:
        results = list(pool.imap_unordered(build_part, tasks))
    sources: dict[str, dict[str, int]] = {}
    for stats in results:
        total = sources.setdefault(stats["source"], {"docs": 0, "train": 0, "val": 0, "parts": 0})
        for key in ("docs", "train", "val"):
            total[key] += stats[key]
        total["parts"] += 1
    if only and (DATA / "manifest.json").exists():
        sources = {**json.loads((DATA / "manifest.json").read_text())["sources"], **sources}
    manifest = {"dtype": "uint16", "vocabSize": VOCAB_SIZE, "valEvery": VAL_EVERY, "sources": sources}
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for name, total in sources.items():
        print(f"{name}: {total['docs']:,} docs, {total['train'] / 1e6:,.1f}M train tokens", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tokenizer", "build", "all"])
    parser.add_argument("--sample-chars", type=float, default=4e8)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--limit-docs", type=int, default=None)
    parser.add_argument("--files", default="", help="source=N,... overrides the number of files per source")
    parser.add_argument("--only", default="", help="source,... builds only these sources")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    for item in filter(None, args.files.split(",")):
        name, count = item.split("=")
        SOURCES[name] = Source(**{**SOURCES[name].__dict__, "files": int(count)})
    if args.stage in ("tokenizer", "all"):
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        train_tokenizer(int(args.sample_chars), args.limit_docs)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.stage in ("build", "all"):
        only = [name for name in args.only.split(",") if name]
        unknown = set(only) - set(SOURCES)
        if unknown:
            raise SystemExit(f"unknown sources: {', '.join(sorted(unknown))}")
        build(args.workers, args.limit_docs, only or None)


if __name__ == "__main__":
    main()
