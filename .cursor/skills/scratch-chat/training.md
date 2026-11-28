# Training and data

## Commands

```bash
npm run model:data        # trainer/prepare.py: download, train tokenizer, pack rows (15-30 min full size)
npm run model:train       # trainer/train.py: hours on MPS; resumable; stops early on a val plateau
npm run model:finetune    # trainer/finetune.py: best.pt -> finetuned.pt on conversation rows (~30 min); refuses to run while train.py is running
npm run model:export      # trainer/export_pte.py: best.pt (or --source finetuned.pt) -> all four app files
```

Smoke test the whole pipeline in about 5 minutes before a long run. Back up the four app files first, because export overwrites them:

```bash
cd trainer
STORIES=5000 WIKI=2000 SMOLTALK=3000 .venv/bin/python prepare.py
MAX_STEPS=300 PYTHONUNBUFFERED=1 .venv/bin/python train.py
```

A smoke `prepare` overwrites `trainer/data/` and a smoke `train` overwrites `checkpoints/best.pt` and `latest.pt`. Re-run full `prepare` before a real run. The fingerprint (config, steps, data hash, passes) stops a full run from resuming a smoke checkpoint.

Python output piped through `grep` is block-buffered. Use `PYTHONUNBUFFERED=1` and `grep --line-buffered`, or the log looks empty for minutes.

## Sources

`prepare.py` builds documents per source. Each document is `bos (user … bot … eos)+` and fits in `maxSeq`.

| Source | From | Shape |
| --- | --- | --- |
| `stories` | TinyStories (`STORIES`, default 600k) | "tell me a story" / "tell me a story about a {topic}" -> as many whole sentences as fit |
| `continue` | The rest of long stories | "continue this story: {previous ≤80 tokens}" -> next ≤80 tokens, whole sentences |
| `chat` | DailyDialog, EmpatheticDialogues, PersonaChat, BlendedSkillTalk | Both speaker offsets, consecutive turns filling `maxSeq`, windows overlap by one turn |
| `assistant` | everyday-conversations, smol-smoltalk (`SMOLTALK` rows scanned), oasst1 rank-0 English | Stops at the first reply over 70 words, with markup, or under 97% ASCII |
| `qa` | Dolly `open_qa`, `general_qa`, `closed_qa` (context prepended) | Single turn, short answers |
| `wiki` | Simple English Wikipedia 20231101 (`WIKI`, default 120k) | "what is {title}?" or "tell me about {title}." -> first two lead sentences, parentheticals removed |
| `identity` | `IDENTITY` in `prepare.py` | The Scratch persona. Edit here to change what it says about itself |

`clean()` fixes DailyDialog spacing (`word , word` -> `word, word`, `it ' s` -> `it's`) and EmpatheticDialogues `_comma_` placeholders. Everything is lowercased by the tokenizer.

Licenses: Wikipedia and Dolly are CC BY-SA; smol-smoltalk, everyday-conversations, and oasst1 are Apache 2.0. Some of the human dialogue sets are non-commercial (DailyDialog is CC BY-NC-SA). Read each dataset card before shipping commercially.

## Split, dedupe, pack

- Validation: `crc32("{group}:{document index}") % 100 < 1`. `continue` hashes as `stories` so a story never straddles the split. Windows are cut after the split, so no conversation leaks. Identity is never in val.
- Exact duplicate documents are dropped, and any train document identical to a val document is removed.
- Best-fit decreasing packing. Every source except identity shares rows; identity rows are packed alone so `PASSES` can weight them without dilution. Padding is about 2%.
- `train_mix.npy` stores, per row, how many tokens came from each source. That is how training weights a mixed row.

Outputs in `trainer/data/` (gitignored): `train.npy`, `val.npy` (uint16 rows), `train_mix.npy`, `val_mix.npy`, `tokenizer.json`, `info.json` (per-source counts, pad fraction). `info.json` is the first thing to read when a run looks wrong.

## Training loop

- Row sampling: `torch.multinomial` over `row_weight = mix · PASSES / tokens`. `PASSES` is the expected number of times a row is seen: stories 1, continue 0.3 (the full build has as many continuation tokens as story tokens), chat 2, assistant 3, qa 3, wiki 2, identity 100.
- `steps_total = ceil(sum(row_weight) / BATCH)`, capped by `MAX_STEPS`. Cosine schedule over that, warmup 300, peak LR 2e-3, floor 10%.
- Loss: bot tokens and their closing eos only (`reply_targets`). The target after an eos, at a bos, user words, and pad are ignored.
- Every `EVAL_EVERY` (1000) steps: val loss on up to 4096 val rows, greedy samples for `PROMPTS`, `latest.pt` saved. `best.pt` is saved when val improves. `PATIENCE` (6) evaluations without improvement stops the run.
- Devices: CUDA gets bf16 autocast, `torch.compile`, fused AdamW. MPS and CPU run float32. All use `F.scaled_dot_product_attention` for training only.

## Fine-tuning

`finetune.py` starts from `best.pt` and trains on rows that are at least `MIN_SHARE` (0.5) chat, assistant, qa, wiki, or identity tokens, with `PASSES` chat 1, assistant 2, qa 3, wiki 1, identity 30, and stories and continue 0. Peak LR is 2e-4 (a tenth of the main run), warmup 100, cosine to 10%. In the full build that is about 98k rows and about 3,900 steps. It writes `checkpoints/finetuned.pt` in the `best.pt` format and never touches `best.pt` or `latest.pt`, so it cannot disturb the main run's resume state. It exits if `trainer/train.py` is running (`FORCE=1` overrides; do not).

Every 500 steps it prints the "conversation" loss (validation rows whose main source is conversational) beside the stories loss, and keeps the checkpoint with the best conversation loss. It stops after 3 evaluations without improvement. It ends with a table of validation loss per source, with the change from `best.pt`. `python trainer/finetune.py --eval-only` prints that table for `best.pt` alone.

Export the result with `npm run model:export -- --source trainer/checkpoints/finetuned.pt`. Read the table before shipping it: conversation loss should fall, and stories loss should rise only a little. Rows are labeled by the source that supplies most of their tokens, so wiki and qa rows are few (their documents mostly share rows with stories).

## Cloud GPU

`npm run cloud:train -- root@HOST -p PORT [--finetune]` (`scripts/cloud-train.sh`) does the whole cloud run over SSH: setup, data upload, smoke test, training in `tmux` on the pod, and copying checkpoints to `trainer/checkpoints/cloud/`. It is safe to rerun: it reattaches to a running session or resumes from the pod's `latest.pt`. An RTX 4090 does about 380k tok/s, a full run in about 9 minutes. `docs/cloud-training.md` is the step-by-step guide: GPU choice (Ampere or newer for bf16), copying `trainer/data/` with `scp`, a smoke test, the run in `tmux`, resuming a Mac run, and bringing checkpoints back to `trainer/checkpoints/cloud/` for export with `--source`. `COMPILE=0` turns off `torch.compile` if it fails on a new machine.

## Reading a run

```
17415936 parameters on mps, 88870 rows (16667249 real tokens), 856 val rows, 300 steps
step 100 loss 6.093 lr 0.00067 13222 tok/s
step 1000 val 3.912 (best)
  [hello] ...
```

- Train loss is printed every 100 steps; val loss at each eval. Val is the number that matters. A train loss far below val means memorization; raise data or lower `PASSES`.
- Greedy samples here are deterministic and blander than the app, which samples.
- Losses from different tokenizers are not comparable. The old word-vocab model's 2.0 and a BPE model's loss measure different units.

Reference numbers on this Mac (Apple MPS):

| Model | Tokens/s |
| --- | --- |
| 6.9M (dModel 256, 6 layers) | about 25k |
| 17.4M (dModel 384, 8 layers) | about 13k |

## Changing things

- Model shape: edit `CONFIG` in `trainer/model.py`, then re-run `prepare` (the row length is `maxSeq`) and train. The app follows `story.json` after export; no app code changes for a new shape.
- Tokenizer or vocab size: re-run `prepare`; it retrains the tokenizer. Then `npm run check:tokenizer`.
- Mix: add a loader to `prepare.py`, add the source name to `SOURCES` (append at the end so labels stay stable) and to `PASSES` in `train.py`.
- Stopping and resuming: Ctrl-C is safe. Re-running `train.py` resumes from `latest.pt` when the fingerprint matches, including `best_val` and the patience counter.
