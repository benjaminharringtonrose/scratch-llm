# Scratch improvements, round 2

Written Nov 28, 2026, while the first 17.4M BPE run was training (31,864 steps, about 204M unique tokens). Round 1 (BPE, data rebuild, validation, binary weights, sampling) is in git history: `git log -- docs/model-improvements.md`. `docs/smarter-model.md` is the plan for model quality now that cloud training is cheap.

## Summary

1. **The phone does about 2.5× more work per token than before, and most of it is wasted.** The `.pte` always runs all 192 positions, even for a 10-token prompt, and recomputes the whole prompt for every new token. Exporting a few shorter sequence lengths, then a KV cache, would cut per-token work by a large factor. This is the most important item before the 17.4M model feels good on the phone.
2. **The one round 1 item that was not done is the second fine-tuning phase.** A short run on only the best chat data is the cheapest remaining way to improve how replies sound.
3. **Packed rows let documents see each other.** Attention crosses document boundaries, and position ids keep counting across documents. The app always starts at position 0 with nothing before it. A document mask and per-document positions make training match inference.
4. **Measurement is thin.** One validation number and six greedy prompts can't tell whether a change helped chat or just stories. Per-source validation loss is a few lines, because `val_mix.npy` is already written and unused. A small fixed evaluation set is the next step.
5. **The app forgets everything.** Conversations are not saved, there is one thread, and there is no way to regenerate a reply. These are the most visible app gaps.

## Phone speed and size

### 1. Stop computing padding on the phone (high)

`engine.native.ts` sends a `[1, 192]` row every token, and `export_pte.py` exports one fixed shape. Cost per token is constant at the full 192 positions, so a short chat pays for 192 tokens on every step.

Fix, in order of effort:

- **Length buckets.** Export the same model as several methods (`forward_32`, `forward_64`, `forward_128`, `forward_192`) in one `.pte`. ExecuTorch programs can hold multiple methods. The engine picks the smallest bucket that fits `ids.length`. Early in a conversation that is 3–6× less work. Weights are shared between methods, so the file barely grows (check that after export).
- **KV cache.** Export a prefill method and a one-token decode method that read and write per-layer key/value buffers. Per-token work then grows with the number of new tokens, not the whole context. This is the standard fix but a bigger export change; `torch.export` needs the cache as explicit inputs and outputs, and `src/llm/model.ts` needs the same cache for web.

Measure first: add a tokens/second readout (see App item 6) so the gain is a number.

### 2. Shrink the `.pte` (medium)

The `.pte` stores float32, about 70 MB at 17.4M parameters. GitHub warns above 50 MB and rejects above 100 MB, and app download size grows with it. Options:

- **Weight-only int8** (torchao `int8_weight_only` before export). About 4× smaller, often faster on CPU. It needs quantized kernels in the runtime. Confirm `react-native-executorch` 0.11.1 ships the ops the graph uses, and keep the export's logit check (raise its tolerance for quantization and compare reply quality, not just logits).
- **Float16 program.** About 2× smaller with no quality loss (the weights are already float16 values). Depends on portable kernel support for half precision on every op in the graph.
- Either way, keep XNNPACK out (see `.cursor/skills/scratch-chat/decisions.md`).

### 3. Web inference is slow and memory-hungry (medium)

`src/llm/tensor.ts` stores everything in `Float64Array`, so the 17.4M weights take about 140 MB on web, and `lastLogits` recomputes the full sequence every token in plain JavaScript. Use `Float32Array` for inference (half the memory and faster matmuls), and add the same KV cache as above to `GPT.lastLogits`. Keep `Float64Array` for the autodiff self-test if precision matters there.

## Conversation quality

### 4. Second fine-tuning phase (built Nov 28, 2026; run it after the main run finishes)

Built as `trainer/finetune.py` (`npm run model:finetune`); see the Fine-tuning section of `.cursor/skills/scratch-chat/training.md`. It also prints per-source validation loss, which covers most of item 10. Not yet run on real weights. The original note follows.

After the main run, train a few thousand more steps from `best.pt` at about 10% of the learning rate, sampling only `chat`, `assistant`, `qa`, and `identity` (set the story `PASSES` to 0). It shapes the bot toward conversation without forgetting stories. Implementation: `train.py --finetune` that loads `best.pt`, uses its own `PASSES` and step count, and saves `finetuned.pt`; `export_pte.py --source trainer/checkpoints/finetuned.pt`. Compare per-source validation loss (item 8) before and after.

### 5. Document masking and per-document positions (medium)

`prepare.py` packs several documents per row, and `train.py` runs plain causal attention over the whole row. A reply can attend to an unrelated story earlier in the row, and its position ids start wherever the previous document ended. In the app, every conversation starts at position 0 with nothing before it.

Fix: from the bos positions in each row, build per-token document ids, pass a block-diagonal causal mask to `F.scaled_dot_product_attention`, and reset `pos` at each bos. This changes training only; the app already matches the masked case. Expect a small validation gain and replies that pay less attention to unrelated context.

### 6. Fit the context by whole turns (medium)

`fit()` in `src/llm/generate.ts` keeps the last 192 ids and overwrites the first with bos. In a long chat the row can start mid-turn without its user or bot marker. Training windows always start at a turn boundary. Drop whole oldest turns until the row fits instead; keep the newest user turn even if it alone is long.

### 7. More varied identity (low)

`IDENTITY` in `prepare.py` is 16 fixed exchanges sampled 100 times each, so the bot answers its name with the exact same words and only for those phrasings. Write 5–10 paraphrases of each question and two or three answers each, and lower `PASSES["identity"]` so total exposure stays about the same.

## Knowledge

### 8. Accurate source weights (medium)

Rows mix sources, and each row is sampled with the token-weighted average of its sources' `PASSES`. Short documents (wiki, qa) usually share rows with long stories, so their effective weight is close to the stories' 1. In the current build, wiki gets about 3% of training tokens against a target closer to 7%, and qa 0.3%.

Fix: pack each training step's rows on the fly in `train.py` from documents sampled by their own weight (store documents, not rows, in `trainer/data/`). That also removes the 15% padding caused by fixed packing. A smaller alternative: pack each source group separately in `prepare.py`, accepting more padding for exact weights.

### 9. More facts, and retrieval later (low)

Wikipedia leads are the only factual source. Candidates: more of Simple Wikipedia (raise `WIKI`, all about 240k articles), and short-answer Q&A sets. Retrieval (look up a fact table and put it in the prompt) still needs a longer context; revisit after item 1 makes a 256- or 384-token context affordable.

## Training and evaluation

### 10. Per-source validation loss (partly done: `finetune.py` prints it; `train.py` still prints one number)

`val_mix.npy` is saved by `prepare.py` and never read. In `evaluate()`, label each validation row by its largest source and report loss per source alongside the total. A change that helps stories and hurts chat is then visible.

### 11. A fixed evaluation set (medium)

Add `trainer/eval.py` with about 50 fixed prompts across greetings, identity, feelings, simple facts, story requests, and multi-turn follow-ups. For each checkpoint, generate with the app's sampling settings and report simple automatic numbers: does the identity answer contain "scratch", mean reply length, share of replies ending in `.`/`!`/`?`, repeated 3-gram rate, and the answer to each fact prompt. Save outputs to a file so runs can be compared side by side.

### 12. Short hyperparameter sweeps (low)

`LR`, `BATCH`, warmup, and weight decay were set by judgment. With `MAX_STEPS=3000`, compare validation loss for a few learning rates (1e-3, 2e-3, 3e-3) before a long run. Twenty minutes each on this Mac.

### 13. A cloud training script (guide written Nov 28, 2026: `docs/cloud-training.md`)

`train.py` already supports CUDA with bf16 and `torch.compile`, but there is no script to run it. Add a short guide or script: create the venv on the machine, copy `trainer/data/`, run with a larger `BATCH`, and copy back `best.pt`. Makes a larger model or longer context practical.

## App

### 14. Save conversations (done Nov 28, 2026)

Done: `src/chats/store.ts` and `src/components/ChatDrawer.tsx`. The original note follows.

Messages live in `useState` in `ChatScreen`. Leaving the app or tapping new chat loses them. Persist threads locally (for example `expo-sqlite`, installed with `npx expo install`; check the SDK 58 docs first), and list past chats in the drawer under the existing items.

### 15. Regenerate and copy (medium)

Sampling means the same prompt gets different replies. Add a regenerate action on the last bot reply (re-run `generateReply` with the same history) and long-press to copy a message.

### 16. Reply settings (low)

The sampling numbers are constants in `generate.ts` (`DEFAULTS`). A small settings screen with temperature and reply length would let you trade variety for focus. Keep the How It Works copy in sync; it quotes these numbers.

### 17. Show speed and model info (low)

Show tokens/second for the last reply (in the How It Works screen or a debug line). It makes items 1–3 measurable on the device, and it shows when the model is too big for the phone.

## Small issues

- `train.py` `sample()` is plain greedy with no repetition guard, so eval samples loop ("the city of the city…") more than the app would. Use the app's sampling settings (or at least the n-gram ban) so the printed samples reflect what users see.
- The 15% padding in the full build (2% in the smoke build) comes from 100–180-token story documents that cannot share a 192-token row. Item 8 fixes it; until then it is expected.

## Suggested order

1. Measure: tokens/second on the phone (17), per-source validation loss (10).
2. Phone speed: length buckets (1), then decide whether KV cache and int8 (2) are needed.
3. Quality: fine-tuning phase (4) on the finished run, whole-turn fitting (6).
4. Next training run: document masking (5), accurate weights (8), identity variety (7), evaluation set (11).
5. App: saved conversations (14), regenerate and copy (15), then settings (16).
