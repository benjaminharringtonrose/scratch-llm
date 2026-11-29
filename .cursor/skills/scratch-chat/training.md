# Training and data

## Commands

```bash
npm run model:data        # trainer/prepare.py: download, train tokenizer, pack rows (an hour or more at full size; build it on a pod with cloud:train --prepare)
npm run model:train       # trainer/train.py: resumable; stops early on a val plateau
npm run model:finetune    # trainer/finetune.py: best.pt -> finetuned.pt on conversation rows plus replay; refuses to run while train.py is running
npm run model:eval -- trainer/checkpoints/cloud/finetuned.pt   # trainer/eval.py: fixed prompts and held-out text
npm run model:export      # trainer/export_pte.py: best.pt (or --source finetuned.pt) -> all four app files
npm run cloud:train -- root@HOST -p PORT --prepare --finetune  # all of the above on a GPU pod
```

Smoke test the whole pipeline on small data in a separate directory, so `trainer/data/` and `trainer/checkpoints/` are untouched (about 6 minutes on the Mac):

```bash
cd trainer
export SCRATCH_DATA=/tmp/scratch-smoke/data SCRATCH_CHECKPOINTS=/tmp/scratch-smoke/ckpt
STORIES=20000 WIKI=3000 SMOLTALK=20000 SMOLTALK_FULL=5000 WEB_CHARS=4e6 TEXTBOOK_CHARS=2e6 .venv/bin/python prepare.py
MAX_STEPS=300 EVAL_EVERY=150 .venv/bin/python train.py
FT_STEPS=100 .venv/bin/python finetune.py
.venv/bin/python eval.py /tmp/scratch-smoke/ckpt/finetuned.pt --name smoke   # then delete trainer/evals/smoke.json
```

The fingerprint (config, steps, data hash, passes, LR, loss mode, schedule) stops a run from resuming a checkpoint made with different settings.

Python output piped through `grep` is block-buffered. Use `PYTHONUNBUFFERED=1` and `grep --line-buffered`, or the log looks empty for minutes.

## Sources

`prepare.py` builds documents per source. Chat documents are `bos (user … bot … eos)+`: every bot turn closes with eos, the same layout as `encodePrompt` in `src/llm/tokenizer.ts`. Plain-text documents are `bos text`, with eos only where the original document ends. Every document fits in `maxSeq`.

| Source | From | Shape |
| --- | --- | --- |
| `stories` | TinyStories (`STORIES`, default 1.2M) | "tell me a story" / "tell me a story about a {topic}" -> as many whole sentences as fit |
| `continue` | The rest of long stories | "continue this story: {previous ≤80 tokens}" -> next ≤80 tokens, whole sentences |
| `chat` | DailyDialog, EmpatheticDialogues, PersonaChat, BlendedSkillTalk | Both speaker offsets, consecutive turns filling `maxSeq`, windows overlap by one turn |
| `assistant` | everyday-conversations, smol-smoltalk (`SMOLTALK`), smoltalk (`SMOLTALK_FULL` rows scanned), oasst1 rank-0 English | Stops at the first reply over 70 words, with markup, under 97% ASCII, or failing `clean_turn` |
| `qa` | Dolly `open_qa`, `general_qa`, `closed_qa` (context prepended) | Single turn, short answers |
| `wiki` | Simple English Wikipedia 20231101 (`WIKI` articles, default 300k) | "what is {title}?" or "tell me about {title}." -> first two lead sentences. Film-credit answers are left out. |
| `scratch` | `trainer/scratch_data.json` | Hand-written identity (every question × every answer in a group), jokes, knock-knock jokes, riddles, facts, "I don't know" answers |
| `synthetic` | `trainer/synthetic/*.jsonl` from `build_conversations.py` or `synth.py` | Conversations in Scratch's voice. `build_conversations.py` writes them locally and leaves the eval prompts out. `synth.py` can add more with a hosted model. |
| `web` | FineWeb-Edu `sample-10BT` (`WEB_CHARS`, default 1e9) | Plain text, cut at sentence ends |
| `textbook` | Cosmopedia v2 in `smollm-corpus`, audiences young children to general (`TEXTBOOK_CHARS`, default 6e8) | Plain text |
| `wikitext` | The same Simple Wikipedia articles, whole | Plain text. Film-credit sentences are left out of `wikitext`, `web`, and `textbook`; the rest of the article stays. `train.py` removes them from an existing build at startup. |

Cleaning: `clean()` fixes DailyDialog spacing and EmpatheticDialogues `_comma_` placeholders. Human dialogues with leftover placeholders (`[user 1]`, `<name>`, `_word_`) are dropped. In chat, assistant, and qa conversations, a turn whose reply names another assistant or persona ("my name is", ChatGPT, Llama), or opens with "once upon a time", splits the conversation and is dropped. Everything is lowercased by the tokenizer.

Edit `scratch_data.json` to change what Scratch says about itself. Keep its questions different from `trainer/evalset/prompts.json`.

Licenses: Wikipedia and Dolly are CC BY-SA; smol-smoltalk, smoltalk, everyday-conversations, and oasst1 are Apache 2.0; FineWeb-Edu is ODC-By; Cosmopedia is Apache 2.0. Some of the human dialogue sets are non-commercial (DailyDialog is CC BY-NC-SA). Read each dataset card before shipping commercially.

## Split, dedupe, pack

- Validation: `crc32("{group}:{document index}") % 100 < 1`, capped at `VAL_DOCS` (3000) documents per source. `continue` hashes as `stories` so a story never straddles the split. `scratch` is never in val.
- Simple Wikipedia articles with `heldout_title` (crc32 of the title % 500 == 0) are skipped entirely; `build_heldout.py` uses them in `evalset/heldout.json`.
- Exact duplicate documents are dropped, and any train document identical to a val document is removed.
- Each source is packed into its own rows (best-fit decreasing), then all rows are shuffled. A row's sampling weight is exactly its source's `PASSES`.
- `train_mix.npy` stores, per row, how many tokens came from each source.

Outputs in `$SCRATCH_DATA` (default `trainer/data/`, gitignored): `train.npy`, `val.npy` (uint16 rows), `train_mix.npy`, `val_mix.npy`, `tokenizer.json`, `info.json` (per-source counts, pad fraction). `info.json` is the first thing to read when a run looks wrong.

## Training loop

- Row sampling: `torch.multinomial` over `row_weight = mix · PASSES / tokens`. Defaults: stories 1, continue 0.3, chat 2, assistant 3, qa 3, wiki 2, scratch 20, synthetic 3, web 1, textbook 1, wikitext 2. Override with `PASSES='{"web": 0}'`.
- `steps_total = ceil(sum(row_weight) / BATCH)`, capped by `MAX_STEPS`. Warmup-stable-decay: 300 warmup steps, constant `LR` (default 2e-3), then a linear decay to 10% over the last 20% of steps.
- Documents: each packed row is trained as its own document, so positions restart at every bos and attention never crosses into another document. That matches the app, where a conversation starts at position 0 with nothing before it. Rows with a single document (about 90%, and about 85% of the sampling weight) are batched together and use the causal kernel, which matches the document mask on those rows. Mixed rows keep the mask. Export and the app never use this path.
- Loss (`targets`): with `LOSS=all` (default) every token except predicting pad or bos. With `LOSS=reply`, bot replies with their closing eos plus plain-text documents.
- Every `EVAL_EVERY` steps (default about 2% of the run, at least 1000): val loss on up to 4096 val rows, greedy samples for `PROMPTS`, `latest.pt` saved. `best.pt` is saved when val improves. `PATIENCE` (6) evaluations without improvement stops the run.
- Devices: CUDA gets bf16 autocast, `torch.compile`, fused AdamW. MPS and CPU run float32. All use `F.scaled_dot_product_attention` for training only.

## Fine-tuning

`finetune.py` starts from `best.pt` and trains with `LOSS=reply` on rows that are at least `MIN_SHARE` (0.5) conversation tokens, with `PASSES` chat 1, assistant 2, qa 3, wiki 1, scratch 10, synthetic 2. `REPLAY` (0.15) of the sampled rows come from stories, continue, web, textbook, and wikitext, weighted like the main run, so the model does not forget them. Without replay, story loss rose about as much as chat loss fell. Peak LR is 2e-4, warmup 100, the same warmup-stable-decay shape. It writes `checkpoints/finetuned.pt` in the `best.pt` format and never touches `best.pt` or `latest.pt`. It exits if `trainer/train.py` is running (`FORCE=1` overrides; do not).

Every 500 steps (`EVAL_EVERY`) it prints the "conversation" loss (validation rows whose main source is conversational) beside the stories loss. With `CHAT=1` it scores held-out chats on whether the reply answers and asks a fitting question, it scores `evalset/memory.json`, `evalset/body.json`, and the held-out nouns in `evalset/definitions.json`. Those chats stay out of training. It keeps the checkpoint with the fewest definition misses, and only when body and memory have not gotten worse and the conversation probe has not risen by more than 0.10. That save is blocked unless "what is the sun?" says star, without saying it is shining or a song or a movie, and the reply to Harper still contains Harper. A tied definition score is still kept the first time the sun answer becomes acceptable. `OUTPUT` overrides the written checkpoint path. `CHAT=1` sets the synthetic pass to 1 and the dialogue pass to 12 unless `PASSES` already names that source. Dialogue is the repeated question pattern; the other synthetic files stay at one pass. Nothing is reported as saved unless a step actually beat the source. With `PROBE=1` (the default when `CHAT` is off) it scores three held-out name replies and keeps the lowest name-reply loss. `PROBE=0` and `CHAT=0` keep the best conversation loss. It stops after 3 evaluations without improvement, and ends with validation loss per source and the change from the source checkpoint. `finetune.py --eval-only` prints that table for the source checkpoint alone.

## Evaluation

`eval.py CHECKPOINT [--name NAME]` writes `trainer/evals/<name>.json` and prints a table. It samples 3 replies per prompt in `evalset/prompts.json` (about 95 prompts in 8 groups) with the app's sampling settings, and reports per group: `correct` (a reply contains an expected word), `story` (opens with "once upon a time"), words, ends with punctuation, repeated 3-grams. It also reports loss per byte on `evalset/heldout.json` (stories, chat, assistant, wiki from splits training never sees), which is comparable across tokenizers and data builds, unlike validation loss. `eval.py --compare A.json B.json` puts runs side by side. `--judge` adds 1–5 ratings from a hosted model (`JUDGE_MODEL` and an API key, see `llm_api.py`).

`trainer/evals/baseline-shipped.json` is the model the app shipped on Nov 28, 2026: 11% correct overall, 0% identity, 12% facts. Ship a new model only when it beats the current one here, not only on validation loss.

`build_heldout.py` wrote `heldout.json`; do not rerun it unless you mean to reset every comparison.

## Synthetic data

`build_conversations.py` writes `trainer/synthetic/<category>.jsonl` locally, with no API key, and skips `evalset/prompts.json`. `synth.py` can append more by asking a hosted model (`SYNTH_MODEL`, plus `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in the environment or `trainer/.env`). It drops any question that is in the eval prompts. `--dry-run` prints a request without calling anything. `prepare.py` packs these files into the training arrays, which are gitignored.

## Cloud GPU

`npm run cloud:train -- root@HOST -p PORT [--prepare] [--finetune] [--no-eval]` (`scripts/cloud-train.sh`) runs everything over SSH. `--prepare` builds the data on the pod and downloads it to `trainer/data/` (the old build moves to `trainer/data.prev/`); otherwise `trainer/data/` is uploaded. It uploads `trainer/` code and data files, writes settings (`BATCH LR LOSS PASSES REPLAY FT_STEPS MAX_STEPS` and the prepare sizes) to `run.env` on the pod, smoke-tests, trains in `tmux`, optionally fine-tunes, runs `eval.py` on `best.pt` and `finetuned.pt` as `$RUN-best` and `$RUN-finetuned`, and copies checkpoints to `trainer/checkpoints/cloud/` and evaluations to `trainer/evals/`. Rerunning reattaches to running sessions. `docs/cloud-training.md` is the step-by-step guide. `COMPILE=0` turns off `torch.compile` if it fails on a new machine.

## Reading a run

```
17415936 parameters on cuda, 1247316 rows (203773589 real tokens), 4096 val rows, 31864 steps
step 100 loss 6.053 lr 0.00067 42726 tok/s
step 1000 val 3.011 (best)
  [hello] ...
```

- Train loss is printed every 100 steps; val loss at each eval. Val is the number that matters during a run; `eval.py` decides what ships. A train loss far below val means memorization; raise data or lower `PASSES`.
- Greedy samples here are deterministic and blander than the app, which samples.
- Validation losses from different tokenizers, data builds, or `LOSS` modes are not comparable. Use `eval.py` loss per byte across them.

Reference speeds:

| Model | Machine | Tokens/s |
| --- | --- | --- |
| 17.4M | Mac (Apple MPS) | about 12k |
| 17.4M | RTX 4090 (bf16, compiled) | about 380k |

## Changing things

- Model shape: edit `CONFIG` in `trainer/model.py`, then re-run `prepare` (the row length is `maxSeq`) and train. The app follows `story.json` after export; no app code changes for a new shape.
- Tokenizer or vocab size: re-run `prepare`; it retrains the tokenizer. Then `npm run check:tokenizer`.
- Mix: add a loader to `prepare.py`, append the source name to `SOURCES`, and add it to `PASSES` in `train.py` (and to `PASSES` or `REPLAYED` in `finetune.py`).
- Stopping and resuming: Ctrl-C is safe. Re-running `train.py` resumes from `latest.pt` when the fingerprint matches, including `best_val` and the patience counter.
