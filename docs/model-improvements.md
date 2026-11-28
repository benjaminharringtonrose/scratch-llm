# Scratch model review: conversation, knowledge, training speed, bugs

Review of the 6.9M-parameter model trained on Nov 28, 2026 (vocab 8192, `dModel` 256, 6 layers, 8 heads, `dFf` 1024, `maxSeq` 192, final train loss about 2.0 after 33,396 steps). The numbers below come from `trainer/data/blocks.npy`, `trainer/data/meta.json`, and short benchmarks on this Mac's MPS GPU.

## Status (Nov 28, 2026)

Implemented: all eight bugs, every conversation item, data items 1–2 of "More knowledge", the 17.4M config, the BPE tokenizer, binary weights, and every training-speed item that runs locally (CUDA support is in `train.py`, but no cloud GPU is set up). Not implemented: on-device retrieval, which this doc already defers until the context window is longer than 192 tokens.

The shipped app still runs the 6.9M word-vocab model, re-exported in the new format (`assets/weights.bin`). The new pipeline was checked end to end with a 300-step smoke run. A full `prepare` plus training run is still needed before the app gets the better model:

```bash
npm run prepare:stories   # about 15-30 min, downloads the new datasets
npm run train:stories     # about 4-5 h on this Mac, stops early if validation loss plateaus
npm run export:pte        # writes all four app files from trainer/checkpoints/best.pt
```

## Summary

1. The biggest quality bug is in the data. About 67,000 training rows (19% of all rows) end with a forced end-of-reply token in the middle of a sentence. That teaches the model to stop abruptly.
2. The model is limited by data, not size. There are only about 32M unique real tokens, and training passes over them about 4 times, with chat and identity rows duplicated on top. Adding more unique text (TinyStories alone has about 2.1M stories, and we use 120k) will help more than more steps.
3. Faster attention kernels, mixed precision, and bigger batches do not make training faster on this Mac. Every variant measured within about 5% of the current 25k tokens/s. Training gets faster by wasting less compute (37% of every batch is padding, 27% of rows are duplicates) or by moving to a CUDA GPU.
4. Greedy decoding is the main reason replies feel flat and loop. Sampling with temperature, top-p, and a repetition penalty is an app-only change and needs no retraining.

## Data facts

| Measure | Value |
| --- | --- |
| Rows | 356,230 × 192 tokens |
| Story rows / chat rows | 173,956 / 182,274 (chat already duplicated 2×) |
| Padding | 36.6% of all positions |
| Positions with a loss (bot tokens) | 50.4% |
| Unknown-word rate (non-pad) | 0.76% |
| Rows cut at 191 tokens | 77,092 (21.6%) |
| Of those, ending mid-sentence | 67,024, almost all stories |
| Unique rows | 261,119 (95,111 exact duplicates) |
| Training tokens processed | 33,396 steps × 32 × 192 ≈ 205M positions, about 130M real tokens |

## Bugs

Ordered by impact. Each one was confirmed in the code or the data.

### 1. Truncated stories end with a fake end-of-reply token (high)

`trainer/prepare.py` `fit_ids` cuts any row longer than `maxSeq` and then overwrites its last token with `EOS`:

```python
else:
    ids = ids[: MAX_SEQ - 1]
...
ids[-1] = EOS
```

Most TinyStories stories are longer than 191 tokens once wrapped in the chat format, so 67,024 rows teach "stop here" in the middle of a sentence. This probably explains replies that end abruptly.

Fix: don't put `EOS` on a truncated row. Either end the row at the last sentence boundary that fits and add `EOS` there, or leave the row without `EOS`, so the cut-off tail gets no loss. The best fix is to split long stories at sentence boundaries into a "tell me a story" row plus "continue" rows.

### 2. Duplicated rows and no validation split (medium)

Chat rows are multiplied by `copies` (2 in this run), and `IDENTITY` is repeated 80 times before that. Together with the three passes set by `steps_total`, each identity example is seen about 480 times and each chat row about 6 times. The training samples show it: the joke and the greetings are word-for-word copies of `IDENTITY`. There is no held-out set, so the logged loss can't tell real learning apart from memorization.

Fix: hold out about 1–2% of dialogues and stories by source document, *before* duplication. Log validation loss at every checkpoint. Keep the checkpoint with the best validation loss, and export from that one instead of always exporting the final step. Use sampling weights instead of copying arrays.

### 3. Failure messages are fed back to the model as real bot replies (medium)

`ChatScreen.tsx` builds `history` from every message, including the placeholders `"I do not have a reply for that yet."` and `"Something went wrong while generating that."`, and empty replies left by pressing stop. The next prompt then contains a fake bot turn the model never wrote.

Fix: mark fallback and error messages (for example with a `synthetic: true` flag) and skip them, along with empty bot text, when building `history`.

### 4. The web build bundles the 61 MB `weights.json` (medium)

`src/llm/load.ts` imports `weights.json` statically. On web the browser downloads and parses 6.9M JSON numbers, then copies them into `Float64Array`s, which costs hundreds of MB of memory during load. The file is also close to GitHub's 100 MB hard limit. The last push already warned at 61 MB. A model about 1.6× larger won't push at all.

Fix: export a binary weights file (float16 or float32 `.bin` plus a small JSON header) and fetch it at runtime. Or track it with Git LFS.

### 5. The repetition stop keeps the repeated words (low)

`generate.ts` breaks when the last 4 ids equal the previous 4, but only *after* appending them, so the reply ends with the phrase twice ("... the cat the cat"). Drop the last 4 pieces before returning when this stop fires.

### 6. Replies that hit `maxNew` end mid-sentence (low)

When a reply hits 48 pieces it is returned exactly where it stopped. Trim back to the last `.`, `!`, or `?` when the loop ends because of the length limit.

### 7. The loss teaches `USER` after `EOS` (low)

`reply_targets` treats the `EOS` position as still inside the reply, so the next token, which is `USER` when another turn follows, is supervised. In the first 50,000 rows that's 34,009 extra targets. It's harmless, because the app stops at `EOS`, but it spends a little capacity. Mask out the target that comes after `EOS`.

### 8. Stale descriptions (low)

The docstrings for `trainer/export_pte.py` ("TinyStories ScratchGPT") and `trainer/train.py` ("packed TinyStories blocks") describe the old stories-only run.

## Better conversation

Ordered by value for the effort.

1. **Sampling instead of greedy decoding** (app only, `src/llm/generate.ts`). Use temperature about 0.7, top-p 0.9 (or top-k 40), a repetition penalty of about 1.2 on tokens already in the reply, and block any 3-word sequence from repeating. Greedy decoding always picks the single most likely word, which is why answers are generic and loop. Keep a deterministic mode for tests.
2. **Fix bug 1 and remove duplicates (bug 2).** Clean endings plus less memorization of the identity script will help more than any tuning.
3. **Use the context window better.** `TURN_WINDOW = 3` splits a conversation into separate, non-overlapping 3-turn chunks, so the model never learns to answer turn 4 using turns 1–3. Instead, pack as many consecutive turns as fit in 192 tokens, with sliding windows that overlap by one or two turns.
4. **Cut back the "continue the user's sentence" story rows.** `split_prompt` makes about one row per story where the user's message is a story's first sentence and the bot continues it. That teaches the bot to turn ordinary statements ("i went to the park today.") into stories. Keep a smaller share of them and put an explicit prompt in front, such as "continue this story: ...".
5. **Add better chat data.** DailyDialog and PersonaChat are short and generic. Candidates (check the license and dataset ID before adding):
   - `HuggingFaceTB/everyday-conversations-llama3.1-2k`: simple multi-turn chats written for tiny models.
   - `HuggingFaceTB/smol-smoltalk`: a larger, cleaner set of assistant-style chats.
   - `OpenAssistant/oasst1`: human-written answers. Keep only the top-ranked reply.
6. **A second fine-tuning phase.** After the main run, fine-tune for a short time (a few thousand steps at about 10% of the learning rate) on only the highest-quality chat plus a small identity set. That shapes the persona without repeating it 480 times.
7. **Raise `maxNew` to about 80** now that `maxSeq` is 192, and combine it with the sentence trimming from bug 6. The app's `fit` already keeps the newest tokens when the prompt plus reply grows too long.

## More knowledge

A 7M-parameter model can hold very few facts. Knowledge needs both more parameters and more varied text.

1. **More unique data first.** The model has seen about 32M unique tokens about 4 times each. Using 500k–1M TinyStories stories instead of 120k, plus more dialogue, costs nothing extra in model size, and a model this small learns more from new text than from repeats.
2. **Add simple factual text.** Simple English Wikipedia sentences, or short question-and-answer pairs (for example the `closed_qa` and `general_qa` parts of `databricks/databricks-dolly-15k`), put in chat format as user question and bot answer. Keep the answers short so they fit in 192 tokens.
3. **Grow the model when the data grows.** A sensible next size is `dModel` 384, 8 layers, 8 heads, `dFf` 1536, which is about 17M parameters. That needs:
   - about 2.5× the training time,
   - a binary weights export (bug 4), because the JSON would be about 155 MB,
   - a quick check of tokens per second on the phone. The portable ExecuTorch kernels always compute all 192 positions for every token, so speed falls roughly in proportion to size.
4. **Subword tokenizer (bigger change).** The word-level vocabulary works well on this data (0.76% unknown), but real users type names, typos, and rare words, and each of those becomes `<unk>`, which the app then refuses to produce. A byte-level BPE tokenizer with 8k pieces removes unknown words completely. It means changing `trainer/text.py` and `src/llm/tokenizer.ts` together, plus the decode spacing rules.
5. **Retrieval later.** A small on-device table of facts could be searched by keyword and placed in the prompt. With a 192-token context this only works for one or two short facts, so do it after a longer `maxSeq`.

## Faster training

Measured on this Mac (MPS, PyTorch 2.15), 40 steps each, 6.9M model:

| Variant | Tokens/s |
| --- | --- |
| Current loop | 24,962 |
| No `loss.item()` sync every step | 25,645 |
| + `F.scaled_dot_product_attention` | 26,434 |
| + batch 64 | 25,804 |
| + bfloat16 autocast | 24,483 |
| + float16 autocast | 24,851 |
| Logits only at supervised positions | +1% |

On this machine the GPU is the limit, and kernel-level tricks don't help. What does help:

1. **Stop training on padding.** 36.6% of every batch is padding. Pack several short conversations into one 192-token row, each starting with `BOS`, and keep the existing loss mask. That gives about 1.6× more real tokens per second at the same speed.
2. **Stop training on duplicates.** 27% of rows are exact copies. Removing them, and setting the step count from unique tokens instead of `3 * n_blocks // 32`, cuts the run by about a quarter with no loss in quality.
3. **Stop at the best validation loss** (bug 2) instead of a fixed step count. Small models often stop improving before the cosine schedule finishes.
4. **Rent a CUDA GPU for big runs.** On NVIDIA hardware, bfloat16 autocast, `torch.compile`, and `scaled_dot_product_attention` (flash attention) do pay off. A single modern data-center or RTX-class GPU should be many times faster than this Mac for a model this size. That's what makes the 17M model and the larger datasets practical. Keep the default `_attention` math for export, so `src/llm/model.ts` and the `.pte` stay identical.
5. **Smaller fixes**:
   - Move `blocks` to the GPU once instead of copying every batch.
   - Read `loss.item()` only every 100 steps (about 3% faster).
   - Write a small "export from checkpoint" script, so a stopped run can still produce `weights.json` without finishing.

## Suggested order

1. Change only the app's decoding: sampling, repetition penalty, sentence trimming, and skipping fallback messages in history (bugs 3, 5, 6). No retraining.
2. Change only the data: fix the truncation `EOS`, remove duplicates, add a validation split, pack turns into full rows, and use more unique stories and chat (bugs 1, 2, 7). Retrain at the same size and compare validation loss.
3. Switch to a binary weights export (bug 4), then grow to about 17M parameters on a cloud GPU with the larger dataset.
4. Optional: subword tokenizer and retrieval.
