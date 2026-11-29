# Runbook

Step-by-step recipes. Read [training.md](training.md) for the details behind the training ones.

## Ship a newly trained model

1. Confirm the run finished or stopped and `trainer/checkpoints/best.pt` is the one you want (`model:export` prints its step and val loss).
2. Optional: `npm run model:finetune`, then check its per-source table. To ship the fine-tuned weights, pass `-- --source trainer/checkpoints/finetuned.pt` to the export in step 3.
3. `npm run model:export`
4. `npm run check:weights` and read the greedy reply.
5. Phone: rebuild (`npm run ios` or `npm run ios:release`). A Metro reload alone does not replace `scratch.pte` in an installed Release build.
6. Commit `assets/weights.bin`, `src/llm/story.json`, and `src/llm/vocab.json` together. `assets/scratch.pte` stays local. Rebuild it from `weights.bin` with the command in the next section.

## Retrain from scratch

1. Optional: smoke test (see training.md). Back up the four app files first.
2. `npm run model:data`, then read `trainer/data/info.json` (source counts, pad fraction near 0.02).
3. `npm run model:train` in a background terminal. Do not start a second one.
4. Ship as above.

## Re-export without a checkpoint (fresh clone)

`trainer/.venv/bin/python trainer/export_pte.py --source assets/weights.bin` rebuilds the `.pte` from the committed float16 weights. The values are already float16, so the result is the same model.

## Change the model size

Edit `CONFIG` in `trainer/model.py`, then retrain from scratch. Rough costs at `maxSeq` 192: parameters ≈ `vocab·d + 192·d + layers·(4d² + 2·d·dFf)`; `.pte` ≈ 4 bytes per parameter, `weights.bin` 2 bytes. MPS throughput roughly halves when parameters go from 7M to 17M. The phone gets slower in proportion too. No app code changes; both runtimes read the shape from `story.json`.

## Add a training source

1. Write `load_x()` in `prepare.py` returning `list[list[(user, bot)]]` (or dialogue lines for human chat). Use `clean()`, `short_reply()`, `short_prompt()`.
2. Streaming datasets: `.take(n)` and iterate to the end. Never `break` out of a stream; leftover threads keep the process alive after it has written its files.
3. Append the source name to `SOURCES`, build its docs with `conversation_docs`, add it to `PASSES` in `train.py`.
4. Smoke test, then inspect a packed row containing it (decode `train.npy` rows with `Tokenizer.from_payload(tokenizer.json).decode`, or print pieces to see specials).

## Change what Scratch says about itself

Edit `IDENTITY` in `prepare.py`, re-run `prepare`, retrain. Its weight is `PASSES["identity"]`. Too high and the replies become word-for-word copies; too low and it forgets its name.

## Tune reply style without retraining

Defaults live in `DEFAULTS` in `src/llm/generate.ts` (temperature, topK, topP, repetitionPenalty, noRepeatNgram) and `maxNew`. Lower temperature for safer, blander replies. Keep `temperature: 0` in `scripts/` that assert exact strings. Update the "Picking the next piece" copy in `src/screens/HowItWorksScreen.tsx`, which quotes these numbers.

## Change the tokenizer

Edit `trainer/text.py` and `src/llm/tokenizer.ts` together (pretokenizer regex, normalization, byte table, id offset). Run `npm run check:tokenizer`. Any change means re-running `prepare` and retraining; old checkpoints carry their own tokenizer and still export.

## The phone crashes or replies are wrong on device only

1. `npm run check:weights`. If that is right, the weights and tokenizer are fine.
2. Confirm `story.json` matches the `.pte` (same export). A `.pte` from one export with `story.json` from another gives a tensor size error or garbage.
3. SIGSEGV in `xnn_invoke_runtime`: an XNNPACK delegate got into the `.pte`. Export without a partitioner.
4. Worklet errors (`cannot add a new property`, a stale result on the second token): see [app.md](app.md).

## Run on a cloud GPU

Copy the repo and `trainer/data/` (or run `prepare` there), create the venv with the same `torch` and `executorch` 1.6.0, then `BATCH=128 python trainer/train.py`. CUDA turns on bf16, `torch.compile`, and fused AdamW. Bring back `trainer/checkpoints/best.pt` and export locally. A larger `BATCH` takes fewer steps for the same data; raise `LR` modestly if loss falls slowly.
