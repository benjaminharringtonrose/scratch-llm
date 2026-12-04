# Teaching Scratch JavaScript and TypeScript

Scratch writes simple functions that often work, but it learned to program almost entirely during SFT, and mostly in Python. Its 6B pretraining tokens (FineWeb-Edu, Wikipedia, Cosmopedia, TinyStories, chat) contain very little code, and its tokenizer never saw any. SFT can polish a skill the model already has; it cannot create one. This plan makes JavaScript and TypeScript part of what Scratch learns from the start, then trains it on its own tested solutions.

Status of each part is tracked at the bottom.

## Goal

Scratch runs on a phone at about 18 tokens per second with 169M parameters, so "really good" has to mean something a small model can reach:

1. Write correct short JavaScript and TypeScript (functions and small modules up to about 40 lines) from a plain-English request: array and string work, objects, classes, `async`/`await`, `fetch`, and TypeScript types and interfaces.
2. Explain what a short piece of JS or TS does, fix a simple bug in it, and add types to plain JavaScript.
3. Never claim what code logs unless it is sure. Today it writes `console.log(area);  // Outputs: 55` for 10 x 20.
4. Keep everything Scratch does now: knowledge, conversation, identity, arithmetic.

Other languages, whole applications, and framework-specific knowledge beyond what comes with the data (React shows up in JS/TS code naturally) are out of scope.

Two languages instead of one is a good trade: TypeScript is JavaScript plus types, so nearly everything the model learns in one helps the other.

## Where Scratch is now

The only code eval so far is Python (`evalset/code.json`, 20 simple named functions run against asserts): the shipped model passes 17/20, and most answers end with a usage example whose printed output is made up. There is no JavaScript or TypeScript eval yet; step 6 adds them.

The tokenizer handles JS and TS badly. Measured with the shipped 32k tokenizer:

| Text | Characters per token |
| --- | --- |
| English prose | 4.1 |
| A 10-line JavaScript function | 2.9 |
| A 13-line TypeScript module | 3.1 |

`interface`, `export`, `async`, and `Promise` are each split in two (`inter` `face`, `ex` `port`, `as` `ync`, `Prom` `ise`). Code costs about 40% more tokens than it should, which means less code per training step, less code in the 1024-token context, and slower answers on the phone.

## The plan

Steps 1-3 need a new pretraining run; steps 4-6 work on any checkpoint, including the current one.

### 1. JavaScript and TypeScript in pretraining

Add `javascript` and `typescript` pretraining sources and give them about 20-25% of the mix together (roughly 60% JavaScript, 40% TypeScript, since there is three times as much JavaScript).

| Candidate | Contents | Catch |
| --- | --- | --- |
| `HuggingFaceTB/stack-edu`, `JavaScript` and `TypeScript` | 13.3M JavaScript and 4.3M TypeScript files from GitHub, scored for teaching value | Rows hold only file ids. The text is downloaded from Software Heritage's S3 bucket, which needs AWS access; check the dataset card before relying on it. |
| `codeparrot/github-code-clean`, filtered by language | Code included in the parquet | Unfiltered GitHub code: lower quality, needs our own filtering (minified files, bundles, generated code, long lines). |

Preferred: stack-edu, with `github-code-clean` as the fallback if the download is impractical. `data.py` needs a source kind that fetches file contents by id, or one that reads the `code` column and filters by language. Either way, drop minified and generated files (very long lines, `.min.js`, bundler output, lockfiles); they are common in JS repositories and teach nothing.

A 6B-token run at 20-25% gives about 1.2-1.5B tokens of JS and TS, a small part of what is available, so the run can pick the best-scored files.

### 2. Retrain the tokenizer with JS and TS

Give JavaScript and TypeScript a share of the tokenizer sample (`sample_share` in `data.py`) so keywords, common identifiers, indentation, and punctuation like `=>`, `===`, `});`, and `${` become single tokens. Target: JS and TS at 4+ characters per token without making prose worse. Changing the tokenizer invalidates every shard and checkpoint, which is why it goes with the new pretraining run. `npm run check` confirms the TypeScript tokenizer in the app still agrees with Python.

### 3. Model size

Probably keep `medium` (168.8M, about 18 tokens per second on the phone). Concentrating on two closely related languages makes the size go further than four unrelated ones would. `large` (304.1M, 2048 context) holds more and fits bigger files, but its phone speed is not measured; before choosing it, run `bench.py large` on the pod and `export.py --random large` on the iPhone, and keep it only if it stays above about 10 tokens per second.

### 4. SFT on JS and TS

Instruction data for these languages is thinner than for Python, so most of it has to be built and checked:

- **TypeScript from Magicoder.** `ise-uiuc/Magicoder-OSS-Instruct-75K` has 4,700 TypeScript problems with solutions (and no JavaScript).
- **Generated and verified.** `synth.py` can ask a hosted model (needs `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`) for JS and TS tasks, each with a solution and tests; keep only the ones whose tests pass in Node. A few tens of thousands is the target.
- **Translations of tested Python.** The 50k tested Python tasks (`bigcode/self-oss-instruct-sc2-exec-filter-50k`) translated to JS and TS by the same hosted model, again kept only when the tests pass.
- **Explain, fix, and type.** Built from the same tasks: show code and ask what it does; insert a known bug (a flipped comparison, an off-by-one, `==` for `===`, a missing `await`) and ask for the fix; strip the types from TS and ask for them back.
- Keep a little Python and the existing chat, math, and Scratch data so nothing is lost. Made-up output claims (`# Output: 25`, `// Outputs: 55`, "This will log: ...") are already cut from every reply.

### 5. Practice on tested tasks (rejection sampling)

The cheap version of how large labs train coding models: Scratch solves problems, a test runner grades them, and Scratch trains on what passed.

1. Collect tasks with tests: the verified tasks from step 4 and the MultiPL-E training-style tasks that are not in the eval split.
2. For each task, sample about 8 answers at temperature 0.8.
3. Run each answer in Node with its tests (`node:assert`), in an isolated process with a time limit. Node 24 runs `.ts` files directly by stripping types, and `tsc --noEmit` checks the types themselves, so a TypeScript answer must both type-check and pass.
4. Keep one passing answer per task, prefer the shortest, and fine-tune on them.
5. Repeat two or three rounds; each round, the tasks Scratch now solves give new training data.

Needs a new `trainer/practice.py` (sampling, running, collecting), a Node test runner beside `runs_tests` in `eval.py`, and a batched generation path, since `eval.py` generates one greedy answer at a time. The sampling belongs on the pod.

### 6. Measure honestly

| Eval | What it measures |
| --- | --- |
| MultiPL-E `humaneval-js` and `humaneval-ts` (`nuprl/MultiPL-E`) | The standard benchmark translated to JS and TS: write a function from its comment, graded by tests |
| MultiPL-E `mbpp-js` and `mbpp-ts` | Short tasks from plain-English descriptions, graded by tests |
| A Scratch JS/TS eval (`evalset/code-js.json`), about 30 chat-style requests | The way people really ask: "write a function that...", "add types to this", "why doesn't this work?", graded by Node tests and `tsc` |
| Made-up outputs | Share of answers that state a logged result, and how often it is wrong |
| Knowledge, conversation, math | Nothing else gets worse |

None of these are used for training; practice tasks are checked against them for duplicates.

## Budget

Based on the last run (4x A40 at $2.36/hour; `medium` trained 6B tokens in about 7.3 hours, about $19 all in):

| Item | Estimate |
| --- | --- |
| JS/TS download and data build, tokenizer | about $1-2 |
| Pretraining `medium` on 6B tokens with 20-25% JS/TS | about $17 |
| Hosted-model data generation (step 4) | depends on provider and count; a few dollars to a few tens |
| SFT | about $0.50 |
| Rejection sampling, 2-3 rounds | about $2-5 |
| Evaluation | under $1 |

## Order of work

1. JS/TS evals in `eval.py` (MultiPL-E and the Scratch eval, with a Node runner), and score the current model, so every later step has a baseline.
2. Step 4's SFT data on the current model: cheap, useful now, and tests the recipe before the big run.
3. Get JS/TS pretraining data working in `data.py` and measure its token count after filtering.
4. Retrain the tokenizer; check prose, JS, and TS characters per token.
5. Pretrain on the pod, pulling checkpoints to the Mac during the run.
6. SFT, then two or three rounds of practice.
7. Full eval, export, phone test, ship.

## Risks

- **Knowledge drops.** Code takes a share of the pretraining budget from FineWeb-Edu and Wikipedia. The knowledge eval (65/100 now) tracks it; if it falls, lower the code share or raise the token budget.
- **The stack-edu download.** If Software Heritage access is impractical, the fallback data is noisier; plan extra filtering time, especially for minified and generated JavaScript.
- **Thin instruction data.** JS and TS instruction sets are much smaller than Python's; the plan leans on generated data that must pass tests. Check the hosted provider's terms on training with its outputs.
- **Overfitting the evals.** Practice and generated tasks are checked for overlap with MultiPL-E and the Scratch eval.
- **Running generated code.** The test runner executes model output. An isolated Node process in a temporary folder with a time limit is fine for small functions on the Mac; code that touches the network or files (`fetch`, `fs`) needs a real sandbox (a container with no network) or stubbed APIs in the tests.

## Status

| Part | Status |
| --- | --- |
| Plan | written |
| Python code eval with test runner (`evalset/code.json`) | done: 17/20 for the shipped model |
| SFT code sources, made-up outputs removed (`#` and `//` comments) | done; a short math and code SFT run is in progress on the Mac |
| JS/TS evals and Node runner | not started |
| JS/TS SFT data | not started |
| JS/TS pretraining sources | not started |
| Tokenizer with JS/TS | not started |
| Pretraining with JS/TS | not started |
| Practice rounds | not started |
