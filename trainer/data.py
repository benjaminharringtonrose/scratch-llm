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
import itertools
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

from text import BOS, BOT, CONTEXT_ONLY, EOS, SEEN_BOT, USER, Tokenizer, batched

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
    kind: str  # text, wiki, messages, alpaca, stack (code fetched by id), or generated (scratch, math)
    sample_share: float  # of the tokenizer training sample


SOURCES: dict[str, Source] = {
    "fineweb_edu": Source("HuggingFaceFW/fineweb-edu", "sample/10BT/", 6, "text", 0.32),
    "cosmopedia": Source("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/", 4, "text", 0.10),
    "wikipedia": Source("wikimedia/wikipedia", "20231101.en/", 12, "wiki", 0.14),
    "stories": Source("roneneldan/TinyStories", "data/train-", 1, "text", 0.03),
    "chat": Source("HuggingFaceTB/smol-smoltalk", "data/train-", 4, "messages", 0.13),
    "scratch": Source("", "", 1, "scratch", 0.02),
    # SFT only: arithmetic with calculator calls (math_chats.py), and Python instructions
    "math": Source("", "", 1, "math", 0.0),
    "code": Source("HuggingFaceTB/smoltalk", "data/self-oss-instruct/train", 1, "messages", 0.0),
    "code_alpaca": Source("iamtarun/python_code_instructions_18k_alpaca", "data/train-", 1, "alpaca", 0.0),
    # SFT only: TypeScript questions with answers checked by Node and tsc (ts_chats.py, typescript/*.md),
    # and Magicoder's TypeScript problems (4,700, written by another model from GitHub snippets)
    "ts_chat": Source("", "", 1, "ts_tasks", 0.0),
    # SFT only: the model's own answers to MBPP problems in TypeScript that passed their tests (ts_practice.py)
    "ts_practice": Source("", "", 1, "ts_practice", 0.0),
    "magicoder_ts": Source("ise-uiuc/Magicoder-OSS-Instruct-75K", "data-oss_instruct-decontaminated.jsonl", 1, "magicoder", 0.0),
    # SFT only: multi-turn skills from template conversations (dialogue_chats.py): taking corrections,
    # holding ground, two-part questions, not repeating, memory, format requests, and what it can't know
    "dialogue": Source("", "", 1, "dialogue", 0.0),
    # Open multi-turn chat (open_chats.py): small talk, human-written replies, real users' follow-ups.
    "everyday": Source("HuggingFaceTB/everyday-conversations-llama3.1-2k", "data/train_sft-", 1, "messages", 0.0),
    "oasst": Source("OpenAssistant/oasst2", "2023-11-05_oasst2_ready.trees.jsonl.gz", 1, "oasst", 0.0),
    "wildchat": Source("allenai/WildChat-1M", "data/train-", 14, "wildchat", 0.0),
    # Distilled: conversations Claude wrote in Scratch's voice (distill.py), pushed to the pod as a file.
    "claude": Source("", "data/claude/chats.jsonl", 1, "claude", 0.0),
    # SFT only: requests for a short story, answered with a whole one (story_chats.py)
    "story_chat": Source("roneneldan/TinyStoriesInstruct", "TinyStories-Instruct-valid.txt", 1, "story", 0.0),
    # Pretraining code: stack-edu lists GitHub files scored for teaching value; the text is fetched from
    # Software Heritage by blob id. TypeScript is 4.3M files (10 GB); JavaScript is 13.3M in 3 files.
    "typescript": Source("HuggingFaceTB/stack-edu", "TypeScript/", 1, "stack", 0.20),
    "javascript": Source("HuggingFaceTB/stack-edu", "JavaScript/", 1, "stack", 0.06),
}
SOFTWARE_HERITAGE = "https://softwareheritage.s3.amazonaws.com/content/{}"
STACK_GROUPS_PER_PART = 128  # stack-edu parquet row groups (1,000 files each) per build part
STACK_MAX_BYTES = 50_000
STACK_FETCH_THREADS = 32
GENERATED = re.compile(r"auto-?generated|@generated|code generated|do not edit|generated by", re.IGNORECASE)
SKIP_PATHS = re.compile(r"(?:\.min\.js$|(?:^|/)(?:dist|build|vendor|node_modules|bundles?)/|\.bundle\.js$)")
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
    """Parquet paths of a source. A stack source's files are split into row-group ranges, "path#start:end",
    so many workers can fetch one file's code at once."""
    from huggingface_hub import HfApi

    if source.kind in ("magicoder", "story", "oasst", "claude"):
        return [source.prefix]
    files = HfApi().list_repo_files(source.repo, repo_type="dataset")
    paths = sorted(f for f in files if f.startswith(source.prefix) and f.endswith(".parquet"))[: source.files]
    if source.kind != "stack":
        return paths
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    ranges = []
    for path in paths:
        groups = pq.ParquetFile(HfFileSystem().open(f"datasets/{source.repo}/{path}")).num_row_groups
        ranges += [f"{path}#{start}:{min(start + STACK_GROUPS_PER_PART, groups)}"
                   for start in range(0, groups, STACK_GROUPS_PER_PART)]
    return ranges


def fetch_blob(blob_id: str, encoding: str) -> str | None:
    """One file's text from Software Heritage (gzip), or None after three failed tries."""
    import gzip
    import urllib.request

    for attempt in range(3):
        try:
            with urllib.request.urlopen(SOFTWARE_HERITAGE.format(blob_id), timeout=30) as response:
                raw = gzip.decompress(response.read())
            return raw.decode(encoding or "utf-8", errors="replace")
        except LookupError:
            return raw.decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - network errors of every kind get a retry
            time.sleep(1 + attempt * 2)
    return None


def clean_code(path: str, text: str) -> str | None:
    """The file as a training document ("// path" then the code), or None when it is generated, minified,
    bundled, or vendored: common in JavaScript repositories and useless to learn from."""
    if SKIP_PATHS.search(path) or GENERATED.search(text[:600]):
        return None
    lines = text.splitlines()
    if not lines or max(map(len, lines)) > 400 or len(text) / len(lines) > 100:
        return None
    return f"// {path.lstrip('/')}\n{text.strip()}"


def stack_documents(source: Source, path: str, limit: int | None) -> Iterator[str]:
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    file, _, span = path.partition("#")
    handle = pq.ParquetFile(HfFileSystem().open(f"datasets/{source.repo}/{file}"))
    start, end = (int(x) for x in span.split(":")) if span else (0, handle.num_row_groups)
    columns = ["blob_id", "path", "src_encoding", "length_bytes"]
    count = 0
    with ThreadPoolExecutor(STACK_FETCH_THREADS) as pool:
        for group in range(start, end):
            rows = [r for r in handle.read_row_group(group, columns=columns).to_pylist()
                    if r["length_bytes"] <= STACK_MAX_BYTES and not SKIP_PATHS.search(r["path"])]
            texts = pool.map(lambda r: fetch_blob(r["blob_id"], r["src_encoding"]), rows)
            for row, text in zip(rows, texts):
                doc = clean_code(row["path"], text) if text else None
                if doc:
                    yield doc
                    count += 1
                    if limit is not None and count >= limit:
                        return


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


def magicoder_documents(source: Source, language: str) -> Iterator[list[tuple[str, str]]]:
    """Magicoder OSS-Instruct problems in one language, as one-turn conversations."""
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(source.repo, source.prefix, repo_type="dataset", local_dir=DATA / "downloads" / "magicoder")
    with open(local, encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if row["lang"] != language:
                continue
            problem, solution = row["problem"].strip(), row["solution"].strip()
            if not problem or not solution or OTHER_ASSISTANTS.search(problem + solution):
                continue
            yield [(problem, without_claimed_outputs(solution))]


def documents(name: str, path: str | None, limit: int | None, stream: bool = False) -> Iterator[Any]:
    """Text strings, or lists of turns for chat sources, from one file of a source.

    A limit, or `stream`, reads row groups over HTTP instead of downloading the whole file.
    """
    source = SOURCES[name]
    if source.kind == "scratch":
        from scratch_chats import scratch_conversations

        yield from scratch_conversations()[:limit]
        return
    if source.kind == "dialogue":
        from dialogue_chats import dialogue_conversations

        yield from dialogue_conversations()[:limit]
        return
    if source.kind == "math":
        from math_chats import math_conversations

        yield from math_conversations(limit or 200_000)
        return
    if source.kind == "stack":
        yield from stack_documents(source, path, limit)
        return
    if source.kind == "ts_tasks":
        from ts_chats import conversations

        yield from itertools.islice(conversations(), limit)
        return
    if source.kind == "ts_practice":
        from ts_practice import practice_conversations

        yield from practice_conversations()[:limit]
        return
    if source.kind == "magicoder":
        yield from itertools.islice(magicoder_documents(source, "typescript"), limit)
        return
    if source.kind == "claude":
        with open(ROOT / source.prefix, encoding="utf-8") as lines:
            rows = (json.loads(line)["turns"] for line in lines)
            # A deliberate mistake for the user to catch is context only: read, never trained on.
            yield from itertools.islice(
                ([(user, CONTEXT_ONLY + bot if mistake else bot) for user, bot, mistake in turns] for turns in rows), limit)
        return
    if source.kind == "oasst":
        from huggingface_hub import hf_hub_download

        from open_chats import oasst_conversations

        local = hf_hub_download(source.repo, source.prefix, repo_type="dataset", local_dir=DATA / "downloads" / name)
        kept = (t for t in oasst_conversations(local) if not any(OTHER_ASSISTANTS.search(r) for _, r in t))
        yield from itertools.islice(kept, limit)
        return
    if source.kind == "story":
        from story_chats import download, story_conversations

        yield from story_conversations(download(DATA / "downloads" / name), limit)
        return
    import pyarrow.parquet as pq

    columns = {"text": ["text"], "wiki": ["title", "text"], "messages": ["messages"],
               "alpaca": ["instruction", "input", "output"],
               "wildchat": ["conversation", "language", "toxic", "redacted", "openai_moderation"]}[source.kind]
    seen_openings: set[str] = set()  # wildchat: one conversation per opening message in a file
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
            elif source.kind == "wildchat":
                from open_chats import wildchat_turns

                doc = wildchat_turns(row)
                if doc:
                    opening = " ".join(doc[0][0].lower().split())[:60]
                    if opening in seen_openings or any(OTHER_ASSISTANTS.search(r) for _, r in doc):
                        doc = None
                    seen_openings.add(opening)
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
    texts = [text.removeprefix(CONTEXT_ONLY) for turns in docs for turn in turns for text in turn]
    encoded = iter(tokenizer.encode_batch(texts))
    rows = []
    for turns in docs:
        ids = [BOS]
        for _, reply in turns:
            marker = SEEN_BOT if reply.startswith(CONTEXT_ONLY) else BOT
            ids += [USER, *next(encoded), marker, *next(encoded), EOS]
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
