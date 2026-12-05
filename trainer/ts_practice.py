"""Self-distillation for TypeScript: the model answers practice problems many times, and its answers
that pass the problem's tests become fine-tuning conversations (the `ts_practice` source).

    python ts_practice.py build                          MBPP -> typescript/practice-problems.json
    python ts_practice.py sample CKPT --samples 16       answers -> data/ts_practice/samples-<rank>.jsonl
    python ts_practice.py check                          passing answers -> typescript/practice.jsonl

Problems are MBPP's train, validation and prompt splits (474 problems, CC BY 4.0), translated to
TypeScript: the function and parameter names come from the reference solution, the types from the
test values, and each `assert f(x) == y` becomes `assert.deepEqual(f(x), y)`. A problem whose tests
don't translate cleanly (floats compared approximately, sets, classes, setup code) is skipped. The
eval (evalset/typescript.json, from MultiPL-E) draws its MBPP problems from every split, so the build
drops any problem whose task id or function name the eval uses: 272 problems remain.

Each problem is asked two ways: as the eval does (a signature to complete in a code block) and in
plain words with the signature inline, so the gain isn't tied to one prompt format. Sampling runs
on every GPU (torchrun) with temperature 0.8. An answer passes when its first TypeScript block,
with the tests, runs under Node and type-checks under `tsc --strict` (ts_chats.py's check). At most
`--keep` distinct passing answers per problem are kept, so easy problems don't crowd out the rest.
"""

from __future__ import annotations

import argparse
import ast
import json
import keyword
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PROBLEMS = ROOT / "typescript" / "practice-problems.json"
PRACTICE = ROOT / "typescript" / "practice.jsonl"
SAMPLES = ROOT / "data" / "ts_practice"
MBPP = ROOT / "data" / "downloads" / "mbpp"
SPLITS = ("prompt", "train", "validation")
MAX_SAFE = 2**53

TS_RESERVED = {
    "break", "case", "catch", "class", "const", "continue", "debugger", "default", "delete", "do", "else", "enum",
    "export", "extends", "false", "finally", "for", "function", "if", "import", "in", "instanceof", "new", "null",
    "return", "super", "switch", "this", "throw", "true", "try", "typeof", "var", "void", "while", "with", "let",
    "static", "yield", "await", "implements", "interface", "package", "private", "protected", "public", "arguments",
    "eval",
}


class Untranslatable(Exception):
    pass


# --- Python test values to TypeScript types and literals -------------------------------------------

EMPTY_ARRAY, EMPTY_OBJECT = "<empty array>", "<empty object>"


def ts_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        if abs(value) > MAX_SAFE:
            raise Untranslatable("integer too large for a number")
        return "number"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise Untranslatable("nan or infinity")
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        if not value:
            return EMPTY_ARRAY
        inner = unify([ts_type(item) for item in value])
        return f"({inner})[]" if "|" in inner else f"{inner}[]"
    if isinstance(value, tuple):
        return "[" + ", ".join(ts_type(item) for item in value) + "]"
    if isinstance(value, dict):
        if not value:
            return EMPTY_OBJECT
        if all(isinstance(k, str) for k in value):
            key = "string"
        elif all(isinstance(k, int) and not isinstance(k, bool) for k in value):
            key = "number"
        else:
            raise Untranslatable("mixed dict keys")
        return f"{{ [key: {key}]: {unify([ts_type(v) for v in value.values()])} }}"
    raise Untranslatable(f"no TypeScript type for {type(value).__name__}")


def unify(types: list[str]) -> str:
    """One type for several values: the type itself, or a union. Empty arrays and objects take the
    type of a non-empty one."""
    distinct = list(dict.fromkeys(types))
    if len(distinct) > 1:
        distinct = [t for t in distinct if t not in (EMPTY_ARRAY, EMPTY_OBJECT)] or distinct
    if any(t in (EMPTY_ARRAY, EMPTY_OBJECT) for t in distinct):
        raise Untranslatable("only empty containers, so no element type")
    if len(distinct) > 3:
        raise Untranslatable("too many types for one value")
    return " | ".join(distinct)


def ts_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(ts_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(str(k))}: {ts_literal(v)}" for k, v in value.items()) + "}"
    raise Untranslatable(f"no literal for {type(value).__name__}")


# --- MBPP problems -------------------------------------------------------------------------------


def parse_test(line: str) -> tuple[str, list[Any], Any]:
    """`assert f(1, [2]) == 3` -> ("f", [1, [2]], 3). Also `assert f(x)` and `assert not f(x)`."""
    node = ast.parse(line.strip()).body[0]
    if not isinstance(node, ast.Assert):
        raise Untranslatable("not an assert")
    test = node.test
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
        call, expected_node = test.left, test.comparators[0]
    elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        call, expected_node = test.operand, ast.Constant(False)
    else:
        call, expected_node = test, ast.Constant(True)
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)) or call.keywords:
        raise Untranslatable("not a plain call")
    try:
        args = [ast.literal_eval(arg) for arg in call.args]
        expected = ast.literal_eval(expected_node)
    except ValueError as error:
        raise Untranslatable("arguments are not literals") from error
    if any(isinstance(v, (set, frozenset, complex, bytes)) for v in [*args, expected]):
        raise Untranslatable("sets, bytes or complex numbers")
    return call.func.id, args, expected


def translate(row: dict[str, Any]) -> dict[str, Any]:
    if row["test_setup_code"].strip():
        raise Untranslatable("setup code")
    tests = [parse_test(line) for line in row["test_list"]]
    names = {name for name, _, _ in tests}
    if len(names) != 1:
        raise Untranslatable("tests call different functions")
    name = names.pop()
    if not re.fullmatch(r"[A-Za-z_]\w*", name) or name in TS_RESERVED:
        raise Untranslatable("function name")
    definition = next((n for n in ast.walk(ast.parse(row["code"])) if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if definition is None:
        raise Untranslatable("no reference definition")
    params = [arg.arg for arg in definition.args.args]
    if definition.args.vararg or definition.args.kwarg or definition.args.defaults:
        raise Untranslatable("variable or default arguments")
    if any(len(args) != len(params) for _, args, _ in tests):
        raise Untranslatable("argument count differs from the definition")
    params = [f"{p}_" if p in TS_RESERVED or keyword.iskeyword(p) else p for p in params]
    types = [unify([ts_type(args[i]) for _, args, _ in tests]) for i in range(len(params))]
    returns = unify([ts_type(expected) for _, _, expected in tests])
    signature = f"function {name}({', '.join(f'{p}: {t}' for p, t in zip(params, types))}): {returns}"
    text = re.sub(r"\bpython\b", "TypeScript", row["text"].strip(), flags=re.IGNORECASE)
    text = re.sub(r"\b(?:list|tuple)s?\b", lambda m: "array" + ("s" if m.group(0).endswith("s") else ""), text)
    asserts = "\n".join(f"assert.deepEqual({name}({', '.join(ts_literal(a) for a in args)}), {ts_literal(expected)});"
                        for _, args, expected in tests)
    return {"id": f"mbpp-{row['task_id']}", "name": name, "text": text, "signature": signature, "test": asserts}


def build() -> None:
    import warnings

    import pyarrow.parquet as pq

    warnings.filterwarnings("ignore", category=SyntaxWarning)  # old escapes in MBPP's reference code

    eval_tasks = [task["name"].split("_", 2) for task in json.loads((ROOT / "evalset" / "typescript.json").read_text())["tasks"]
                  if task["name"].startswith("mbpp_")]
    eval_ids, eval_names = {int(number) for _, number, _ in eval_tasks}, {name for _, _, name in eval_tasks}
    problems, skipped = [], {}
    for split in SPLITS:
        path = MBPP / "full" / f"{split}-00000-of-00001.parquet"
        if not path.exists():
            from huggingface_hub import hf_hub_download

            hf_hub_download("google-research-datasets/mbpp", f"full/{split}-00000-of-00001.parquet", repo_type="dataset", local_dir=MBPP)
        for row in pq.read_table(path).to_pylist():
            try:
                problem = translate(row)
            except (Untranslatable, SyntaxError) as error:
                reason = str(error).split(":")[0] if isinstance(error, Untranslatable) else "syntax"
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            if row["task_id"] in eval_ids or problem["name"] in eval_names:
                skipped["name used by the eval"] = skipped.get("name used by the eval", 0) + 1
                continue
            problems.append(problem)
    PROBLEMS.write_text(json.dumps({"source": "MBPP (google-research-datasets/mbpp, CC BY 4.0) train, validation and prompt splits, "
                                              "translated to TypeScript by ts_practice.py", "problems": problems}, indent=1) + "\n")
    print(f"{len(problems)} problems in {PROBLEMS.name}; skipped {sum(skipped.values())}: {skipped}")


# --- Asking -----------------------------------------------------------------------------------------


def questions(problem: dict[str, Any]) -> list[str]:
    """The two ways each problem is asked: the eval's format, and plain words."""
    signature = problem["signature"]
    return [
        f"Write this TypeScript function:\n\n```typescript\n//{problem['text']}\n{signature} {{\n```",
        f"{problem['text'].rstrip('.')}. Use this signature: `{signature}`",
    ]


def sample(checkpoint: str, samples: int, max_new: int, temperature: float, limit: int | None = None) -> None:
    import torch
    import torch.nn.functional as F

    from export import load_source
    from text import BOS, BOT, EOS, USER

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if torch.cuda.is_available() else "cpu"
    model, tokenizer, _ = load_source(argparse.Namespace(source=checkpoint, random=None))
    model.to(device).eval()
    if device.startswith("cuda"):
        model.to(torch.bfloat16)
    problems = json.loads(PROBLEMS.read_text())["problems"]
    jobs = [(problem, question) for problem in problems[:limit] for question in questions(problem)][rank::world]
    SAMPLES.mkdir(parents=True, exist_ok=True)
    out = open(SAMPLES / f"samples-{rank}.jsonl", "w")
    generator = torch.Generator(device=device).manual_seed(rank)

    @torch.no_grad()
    def step(tokens: torch.Tensor, cache: list[torch.Tensor], start: int) -> torch.Tensor:
        """model.step for a batch [B, T]: every row is at the same positions."""
        batch, time = tokens.shape
        end = start + time
        cos, sin = model.rope_cos[start:end], model.rope_sin[start:end]
        x = model.tok_embeddings(tokens)
        for index, layer in enumerate(model.layers):
            attn = layer.attention
            q, k, v = attn.project(layer.attention_norm(x), cos, sin)
            cache[2 * index][:, :, start:end] = k
            cache[2 * index + 1][:, :, start:end] = v
            mask = torch.ones(time, end, dtype=torch.bool, device=tokens.device).tril(diagonal=start)
            att = F.scaled_dot_product_attention(q, cache[2 * index][:, :, :end], cache[2 * index + 1][:, :, :end],
                                                 attn_mask=mask, enable_gqa=attn.n_kv_heads != attn.n_heads)
            x = x + attn.wo(att.transpose(1, 2).reshape(batch, time, -1))
            x = x + layer.feed_forward(layer.ffn_norm(x))
        return F.linear(model.norm(x[:, -1]), model.tok_embeddings.weight).float()

    for number, (problem, question) in enumerate(jobs):
        prompt = [BOS, USER, *tokenizer.encode(question), BOT]
        if len(prompt) + max_new > model.config["maxSeq"]:
            continue
        cache = [c.to(next(model.parameters()).dtype) for c in model.new_cache(device)]
        logits = step(torch.tensor([prompt], device=device), cache, 0)
        cache = [c.expand(samples, -1, -1, -1).clone() for c in cache]
        logits = logits.expand(samples, -1)
        outputs = [[] for _ in range(samples)]
        done = torch.zeros(samples, dtype=torch.bool, device=device)
        position = len(prompt)
        for _ in range(max_new):
            probs = torch.softmax(logits / temperature, dim=-1)
            # Nucleus sampling: drop the tail beyond 95% of the probability.
            sorted_probs, order = probs.sort(dim=-1, descending=True)
            keep = sorted_probs.cumsum(dim=-1) - sorted_probs < 0.95
            sorted_probs = sorted_probs * keep
            token = order.gather(-1, torch.multinomial(sorted_probs, 1, generator=generator)).squeeze(-1)
            for row in range(samples):
                if not done[row]:
                    if int(token[row]) == EOS:
                        done[row] = True
                    else:
                        outputs[row].append(int(token[row]))
            if bool(done.all()):
                break
            logits = step(token[:, None], cache, position)
            position += 1
        for row in range(samples):
            out.write(json.dumps({"id": problem["id"], "question": question, "answer": tokenizer.decode(outputs[row]),
                                  "finished": bool(done[row])}) + "\n")
        out.flush()
        if number % 20 == 0:
            print(f"rank {rank}: {number + 1}/{len(jobs)}", flush=True)
    out.close()


# --- Keeping the answers that pass -------------------------------------------------------------------


def check(keep: int) -> None:
    from ts_chats import Task, typecheck
    from ts_chats import check as run_check

    problems = {p["id"]: p for p in json.loads(PROBLEMS.read_text())["problems"]}
    rows = [json.loads(line) for path in sorted(SAMPLES.glob("samples-*.jsonl")) for line in path.read_text().splitlines()]
    candidates, seen = [], set()
    for row in rows:
        code = re.search(r"```(?:typescript|ts)\n(.*?)```", row["answer"], re.DOTALL)
        if not row["finished"] or not code:
            continue
        key = (row["id"], re.sub(r"\s+", " ", code.group(1)).strip())
        if key in seen:
            continue
        seen.add(key)
        task = Task(f"{row['id']}-{len(candidates)}", "practice", asks=[row["question"]], answer=row["answer"],
                    test=problems[row["id"]]["test"])
        candidates.append((row, task))
    print(f"{len(rows)} samples, {len(candidates)} distinct finished answers with code; running them", flush=True)
    with ThreadPoolExecutor(os.cpu_count() or 8) as pool:
        failures = list(pool.map(run_check, [task for _, task in candidates]))
    ran = [(row, task) for (row, task), failure in zip(candidates, failures) if failure is None]
    type_errors: dict[str, str] = {}
    for start in range(0, len(ran), 400):
        type_errors.update(typecheck([task for _, task in ran[start:start + 400]]))
    passing = [(row, task) for row, task in ran if task.name not in type_errors]
    rng = random.Random(0)
    rng.shuffle(passing)
    kept: dict[str, int] = {}
    with open(PRACTICE, "w") as out:
        for row, _ in sorted(passing, key=lambda item: item[0]["id"]):
            if kept.get(row["id"], 0) >= keep:
                continue
            kept[row["id"]] = kept.get(row["id"], 0) + 1
            out.write(json.dumps({"id": row["id"], "turns": [[row["question"], row["answer"].strip()]]}) + "\n")
    solved = len(kept)
    print(f"{len(ran)} ran, {len(passing)} also type-check; kept {sum(kept.values())} answers for {solved} of "
          f"{len(problems)} problems in {PRACTICE.name}")


def practice_conversations() -> list[list[tuple[str, str]]]:
    """The kept answers, for data.py's ts_practice source."""
    return [[tuple(turn) for turn in json.loads(line)["turns"]] for line in PRACTICE.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build")
    sampler = commands.add_parser("sample")
    sampler.add_argument("checkpoint")
    sampler.add_argument("--samples", type=int, default=16)
    sampler.add_argument("--max-new", type=int, default=512)
    sampler.add_argument("--temperature", type=float, default=0.8)
    sampler.add_argument("--limit", type=int, help="only the first N problems (for a quick test)")
    checker = commands.add_parser("check")
    checker.add_argument("--keep", type=int, default=3)
    args = parser.parse_args()
    if args.command == "build":
        build()
    elif args.command == "sample":
        sample(args.checkpoint, args.samples, args.max_new, args.temperature, args.limit)
    else:
        check(args.keep)


if __name__ == "__main__":
    main()
