# Pipeline: data to the app

```
data.py ──> trainer/data/<source>/{train,val}_NNN.bin  (uint16 ids, .idx doc offsets)
train.py runs/medium.json ──> checkpoints/medium/{latest,best,final}.pt
sft.py runs/sft.json    ──> checkpoints/sft/{best,final}.pt
eval.py checkpoints/sft/final.pt --out evals/sft.json
export.py checkpoints/sft/final.pt ──> assets/scratch.pte, assets/weights.bin, src/llm/manifest.json, src/llm/vocab.json
timeline.py medium sft ──> src/llm/timeline.json  (loss and probe answers per eval, for LearnScreen)
npm run check ──> Python and TypeScript agree (model, tokenizer, shipped weights)
```

All Python runs from `trainer/` with `trainer/.venv/bin/python` (or the `npm run model:*` scripts from the repo root).

## Data (`data.py`)

`SOURCES` in `data.py` lists every source: Hugging Face dataset repo, file prefix, how many parquet files to take, and its share of the tokenizer sample.

| Source | Dataset | Kind |
| --- | --- | --- |
| `fineweb_edu` | `HuggingFaceFW/fineweb-edu` sample-10BT | web text, the bulk of knowledge |
| `cosmopedia` | `HuggingFaceTB/smollm-corpus` cosmopedia-v2 | synthetic textbooks |
| `wikipedia` | `wikimedia/wikipedia` 20231101.en | encyclopedia, `title\n\ntext` |
| `stories` | `roneneldan/TinyStories` | simple stories |
| `chat` | `HuggingFaceTB/smol-smoltalk` | conversations; other assistants' names filtered out |
| `scratch` | `scratch_chats.py` (from `scratch_data.json` and `synthetic/*.jsonl`) | Scratch's identity and voice, recased |
| `math` | `math_chats.py` (generated) | SFT only: arithmetic, word problems, and follow-ups, every calculation a calculator call |
| `code` | `HuggingFaceTB/smoltalk` self-oss-instruct | SFT only: Python instructions (also about 10% of `chat`) |
| `code_alpaca` | `iamtarun/python_code_instructions_18k_alpaca` | SFT only: short everyday Python tasks, fenced as code |
| `dialogue` | `dialogue_chats.py` (generated) | SFT only: corrections, holding ground, memory, format requests, small talk, "What?" after an odd reply |
| `everyday` | `HuggingFaceTB/everyday-conversations-llama3.1-2k` | SFT only: 2,258 small-talk chats with an assistant |
| `oasst` | `OpenAssistant/oasst2` ready trees (`open_chats.py`) | SFT only: human-written replies; English, best-ranked reply at each step, one thread per tree (4,753) |
| `wildchat` | `allenai/WildChat-1M`, 14 files (`open_chats.py`) | SFT only: real users' follow-ups; English, not toxic or redacted, every message under 0.1 on OpenAI moderation, user messages under 400 characters, no prompt templates or "as an AI language model", one per opening per file (95,802) |
| `claude` | `data/claude/chats.jsonl` from `distill.py` (Claude writes conversations; Message Batches) | SFT only: distilled multi-turn chats; a reply marked as a deliberate mistake is context only. Run `distill.py pilot`, `submit --conversations N`, `status`, `collect` on the Mac (credentials: `ant auth login` or ANTHROPIC_API_KEY in trainer/.env), then `scripts/pod.sh push data/claude/chats.jsonl` and `data.py build --only claude` |

- Every reply loses any claim about what its code prints (`# Output: 55`, `// Logs: 55`, "This will output: ..."): the model cannot run code, so it learned to state wrong outputs. `math_chats.py` output is verified equation by equation; it never generates questions or operands from `evalset/math.json`.
- `data.py build --only math,code,code_alpaca` builds some sources and keeps the rest of `data/manifest.json`. SFT-only sources have no tokenizer-sample share, so they never change the tokenizer.

- `data.py tokenizer` trains the BPE on a sample of every source (`--sample-chars`, default 4e8; 50 s on a pod). `data.py build` tokenizes; one worker per parquet file. `data.py all` does both. `--files source=N` changes file counts; `--limit-docs N` streams N docs per file for laptop tests.
- Every document is `bos text eos`. A conversation is `bos (user text bot reply eos)*`. One document in 100 goes to val.
- Parts write `.done` markers, so a stopped build resumes. Downloads are deleted after each part.
- Changing the tokenizer invalidates every shard and checkpoint. Rebuild everything after.
- Adding a source: add a `Source` row, give it a kind `documents()` understands, rebuild, then add it to a run config's `mix`.

## Pretraining (`train.py`)

`python train.py runs/medium.json`, or `python -m torch.distributed.run --nproc_per_node=N train.py runs/medium.json` on N GPUs. `runs/medium.json` is the shipped model's recipe; `runs/base.json` is the 100M version; `runs/tiny*.json` are laptop tests.

Run config keys: `preset`, `model` (overrides), `seqLen`, `tokens` (budget), `batchTokens` (per optimizer step; gradient accumulation keeps it fixed across GPU counts), `microBatch` (per GPU), `lr`, `weightDecay`, `warmupSteps`, `decayFraction`, `evalEvery`, `evalSequences`, `logEvery`, `mix`, `decayMix`, `compile`, `optimizer` (`muon` default or `adamw`), `seed`, `gradClip`.

- Muon (`torch.optim.Muon`, `adjust_lr_fn="match_rms_adamw"`) for 2D weights inside layers; AdamW for embeddings and norms. Both use `lr`.
- WSD schedule: warmup, flat, then a linear decay over the last `decayFraction`. The decay phase samples `decayMix`, which adds chat. Lowering `tokens` in the config and resuming moves the decay earlier, which is how a run is cut short without wasting it.
- Batches are random windows from each source's shards, picked by mix weight. Nothing is epoch-based, so a small source with a large weight repeats; keep `scratch` tiny in pretraining.
- `latest.pt` (with optimizer state) every eval, `best.pt` by mean val loss, `final.pt` at the end. Restarting the same command resumes from `latest.pt`.
- Every eval prints val loss per source and greedy answers to five probe questions.
- `bench.py <preset>` measures tokens per second with random data before paying for a run.

## SFT (`sft.py`)

`python sft.py runs/sft.json`. `init` is a checkpoint path under `checkpoints/`. Whole conversations are packed into rows; loss only on bot replies and their eos. A calculator result (" = 445" after `<<156 + 289>>`) is not a target either: the runtime writes it (`calculator.py`, `src/llm/calculator.ts`). `replay` plus `replayFraction` mixes plain pretraining windows into each micro-batch so knowledge is not forgotten. AdamW, warmup then cosine.

A bot reply in a source's data that starts with `text.CONTEXT_ONLY` is context only: the model reads it but takes no loss on it. It is stored after `SEEN_BOT` (the unused `<unk>` id) and shown to the model as an ordinary `<bot>`. `dialogue_chats.py` (the `dialogue` source) uses it for the wrong answer a user corrects, the repeat a user calls out, and the half answer a user asks to finish.

## Eval (`eval.py`)

`python eval.py <checkpoint or ../assets/weights.bin> [--out evals/x.json] [--show]`. Greedy answers to `evalset/knowledge.json` (100 questions, keyword graded) and multi-turn cases in `evalset/conversation.json` (identity, recalling a name or fact, follow-ups), 40 arithmetic and word problems in `evalset/math.json` (pass when the last number is right), and 20 Python tasks in `evalset/code.json` (the first code block runs in an isolated `python -I` subprocess with the task's asserts). `evalset/dialogue.json` (the `dialogue` section: 40 cases from the live conversations in `evals/live/`, and 5 in group `app` from chats shared from the phone with its Share button) checks taking corrections, holding ground, two-part questions, not repeating, memory, format requests, and admitting what it can't know; a turn can fix the bot's reply to set up a mistake. `--only math,code` runs some sections. The 17M model it replaced is recorded in `evals/legacy-17m.json` with its own, older metrics.

`evalset/prompts.json`, `body.json`, `memory.json`, `definitions.json` are what `build_conversations.py` and `synth.py` keep out of the synthetic Scratch conversations.

## Export (`export.py`)

`python export.py checkpoints/sft/final.pt`. Also accepts `../assets/weights.bin` (rebuild the `.pte` from shipped weights) or `--random base` (a speed test before training). Rounds weights to float16, lowers `KVProgram`, runs the program in the Python ExecuTorch runtime against PyTorch (prefill, decode, a rewound prefix; fails above 2e-3), then writes the four app files. Takes under a minute for `medium`.

## Runpod

`scripts/pod.sh` drives a pod over SSH. The pod mounts a network volume at `/workspace`; code, data, and checkpoints live in `/workspace/scratch/trainer`, so a new pod continues where the last stopped.

```bash
export POD="root@HOST -p PORT"          # the pod's direct SSH address
scripts/pod.sh sync                      # upload trainer code, install packages
scripts/pod.sh start data .venv/bin/python data.py all --workers 32
scripts/pod.sh start medium .venv/bin/python -m torch.distributed.run --nproc_per_node=4 train.py runs/medium.json
scripts/pod.sh logs medium               # tail and whether it is still running
scripts/pod.sh pull medium               # best.pt, final.pt, log.jsonl to trainer/checkpoints/medium
```

- Image `runpod/pytorch:2.2.0-cu1320-torch2150-ubuntu2404` (torch 2.15, same as the Mac venv); create the pod with `minCudaVersion` 13.2.
- Measured: `base` trains at 93,600 tokens/s on one A40; `medium` at 230,000 tokens/s on 4x A40 (micro-batch 32, 19.6 GB per GPU). A 1x A40 pod gets about 7.6 CPU cores, too few for a fast data build; a 4x A40 pod gets 32 and builds the 5.66B-token dataset in about 23 minutes.
- Multi-GPU runs need `NCCL_P2P_DISABLE=1` on these pods (`pod.sh start` sets it); without it DDP hangs at start.
- `torchrun` is not on the venv's path; use `.venv/bin/python -m torch.distributed.run`.
- Pull checkpoints to the Mac during long runs. Delete the pod and the volume when done.

## Recipes

- **Train a bigger model:** copy `runs/medium.json`, change `preset` (or add one to `PRESETS`), set `tokens` from `bench.py` throughput and the budget, scale `microBatch` to memory. Check phone speed first with `export.py --random <preset>`; decode cost grows with parameter count (`base` is 28 tokens/s on an iPhone 17; `medium` is about 18).
- **Ship a checkpoint:** `export.py`, `npm run check`, install on the phone, commit `manifest.json` and `vocab.json`, publish the two assets with `gh release create model-<hash> assets/scratch.pte assets/weights.bin`.
- **Laptop test of the whole pipeline:** `data.py all --limit-docs 3000 --files fineweb_edu=2,wikipedia=2`, then `train.py runs/tiny.json`, `sft.py runs/tiny-sft.json`, `eval.py checkpoints/tiny-sft/final.pt`. The tiny build replaces `trainer/data`, so keep a real build elsewhere.
