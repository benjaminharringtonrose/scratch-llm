# Multi-turn diagnosis

Run on the shipped weights (`assets/weights.bin`, 17.4M parameters, `maxSeq` 192) with the truncation fix in the working tree. Git HEAD at the time of the run was `a927447`. No GPU was used. The CPU run took 9.0 seconds and cost nothing. `trainer/checkpoints/` and `trainer/data/` are not in this checkout, and no RunPod machine was contacted.

The machine-readable results are `trainer/evals/context-diagnosis.json`. Repeat them with `npm run model:diagnose`. The unit checks are `npm run check:context`.

## What the implementation actually is

Scratch is a decoder with tied embeddings, pre-norm LayerNorm, and a learned position table of length 192. It does not use RoPE. It does not use a KV cache: every token recomputes the whole row. Attention is causal (`-1e9` above the diagonal). The web runtime passes the exact row. The phone pads on the right to 192 and passes the index of the last real token. Training can restart positions at each `bos` inside a packed row. A conversation in the app is one row that starts at position 0.

The chat row is `bos`, then `user …` or `bot … eos` for each finished turn, then a final `bot`. That matches training. Specials are pad 0, bos 1, eos 2, user 3, bot 4, unk 5. Generation bans pad, bos, user, and unk, and stops on eos. Production sampling is temperature 0.7, top-k 40, top-p 0.9, repetition penalty 1.2 on pieces of the current reply only. The diagnostic scores use greedy decoding (`temperature` 0) and a budget of 24 new pieces. One recall prompt was also sampled with the production settings and a fixed seed.

Lengths 256, 512, 1024, 2048, and 4096 are unsupported. The position table and the forward pass both reject a row longer than 192.

## Defect that was fixed

The old fit kept a raw tail and wrote `bos` over the first kept id. On a 218-token user turn, that row no longer contained a `user` marker at all. The model then saw a plain-text fragment that happened to end on `bot`. Training treats unmarked text as a document, not as a question.

`fitContext` (`src/llm/context.ts`, mirrored by `trainer/context.py`) drops the oldest whole turns first. The row still starts with `bos`. Newer turns stay whole, including their markers. A single span that does not fit keeps its marker and the end of its text. The in-progress reply, the `bot` span that has not emitted `eos`, is kept ahead of older turns. The same 218-token turn now starts with `user` and still ends with `bot`, and the fitted text still ends in "what is two plus two?".

Greedy replies from those two rows, same weights:

- Old cut, no user marker: "the word \"big\" is a word that is used to describe a person who is not a person. it is"
- New cut, user marker kept: "the river."

The arithmetic question is still unanswered. The fix makes the prompt a real turn. It does not teach the model the answer. Weights were not changed, and `assets/scratch.pte` was not re-exported. Both runtimes call the same fitter before the forward pass.

## Checks that passed

These ran.

- Serialization. Empty history is `bos bot`. A three-message thread with the character tokenizer is `bos user ab bot cd eos user ef bot`. Each marker appears once. A BPE prompt containing `hello 🌈` round-trips and still has one user marker and one bot marker.
- Generation. A prompt longer than the window is fitted before the forward pass. Every call stays within `maxSeq`, still starts with `bos`, and still contains `user`. A second `generateReply` is not affected by the first reply's repetition penalty. There is no session cache to leak.
- Causality, on a tiny model and on the shipped weights. Changing a future token does not change earlier logits (max absolute error under `1e-4` on the shipped probe). Right-padding does not change the logits at the last real position.
- The forward pass rejects a row of length `maxSeq + 1` and accepts `maxSeq`.
- `npm run check` still overfits the tiny character model and greedy-decodes `cd`.

KV-cache parity, RoPE, and the phone runtime were not run. There is no cache and no RoPE. The phone was not rebuilt. Padding parity was measured in PyTorch, which is the math the exported program uses.

## Quality, after the fix

Fact recall fails before the window is full. The user says "my favorite color is teal." The oracle reply is "your favorite color is teal." The follow-up is "what is my favorite color?" The row is 26 tokens, nothing is dropped, and the greedy reply is "i like blue." The model's own first reply was "i love teal!" and the follow-up was still "i like blue." A single user message that contains both the fact and the question also fails. Sampling (seed 7) replies "i love green." Adding filler turns does not help: at 62 tokens the oracle transcript still says "i like blue.", and at 134 tokens it answers a filler question ("number 5 is a number.") instead. The first failing turn is turn 0. This is not a truncation bug and not a cache bug.

Needle retrieval, exact match of `kq7m`, two seeds per cell:

| Prompt tokens | 0% | 25% | 50% | 75% | 100% |
| --- | --- | --- | --- | --- | --- |
| 48 | 1.00 | 0.50 | 0.50 | 0.50 | 1.00 |
| 96 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 160 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

The short control (the fact and the question, no filler) does contain `kq7m`. Absent-fact controls at 48, 96, and 160 tokens never invent `kq7m`. A prompt with two codes, asked for `bxt4`, replies "the first inventory code is bxt4." The code matches. The label "first" does not. At 160 tokens the misses say things like "nothing is known about the inventory code" unless the fact is at the very end.

Held-out positional loss, 40 documents per group, 160 documents, assistant tokens and all non-pad non-bos targets, bucketed by the position of the predicted token. Long documents are fitted with the same turn policy, so the last bucket is not the same mix as the first.

| Positions | All-token loss (count) | Assistant loss (count) |
| --- | --- | --- |
| 0–31 | 1.92 (4933) | 1.65 (2792) |
| 32–63 | 2.18 (4356) | 2.06 (3547) |
| 64–95 | 2.04 (3185) | 1.97 (2406) |
| 96–127 | 2.02 (2208) | 1.93 (1985) |
| 128–159 | 1.99 (691) | 1.91 (659) |
| 160–191 | 2.32 (140) | 1.99 (118) |

Loss does not cliff the way the 160-token needle does. The last bucket has few tokens. `trainer/data/` is absent, so the training length histogram was not measured. From `prepare.py`: every document is cut to `maxSeq`, and multi-turn windows overlap by one turn and also stop at 192. The deployed limit and the trained limit are the same length. That does not mean every position was trained equally often.

## What was not done

No retraining. The teal failure and the 160-token needle failure remain after the prompt is well formed. A next experiment, if approved, would keep this checkpoint as the baseline and change one thing: a short conversation fine-tune on synthetic rows where an early turn states a rare fact and a later turn asks for it, with facts placed at the start, middle, and end of rows up to 192 tokens, plus replay of the current conversation mix so single-turn loss does not slide. The existing fine-tune peak is `2e-4`. A smaller rate, a few thousand steps, and a stop if the frozen teal prompt and the 160-token needle do not move, or if held-out assistant loss on `trainer/evalset/heldout.json` gets materially worse. On the RTX 4090 path in `docs/cloud-training.md`, a full pretrain is about 9 minutes and about $0.30. This would be a slice of that, still a paid GPU, and it is not started here.

Decoding was not retuned. Greedy and the production sampler both miss the teal follow-up.

## Rollback

The weights, tokenizer, and `assets/scratch.pte` are untouched. Revert this change to restore the raw-tail fit. `npm run check:context` is the regression check for the fitter.
