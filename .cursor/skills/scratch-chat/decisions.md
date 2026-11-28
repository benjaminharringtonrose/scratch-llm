# Decisions and measurements

Why the code is the way it is. Check here before "fixing" something that looks odd.

## Model and runtime

- **Linear weights are `[in, out]`, applied as `x @ W`, in PyTorch too.** The TypeScript model came first and the trainer mirrors its layout so weights copy across without transposes.
- **Tied embeddings and learned positions.** Fewer parameters for a tiny model; the output head is `hidden @ tok.T` in both runtimes.
- **Two attention paths in `trainer/model.py`.** Training uses `F.scaled_dot_product_attention` (`use_fast_attention`). Export and `match.py` use the explicit `_attention` so the traced graph stays the plain ops the TypeScript model mirrors. They are the same math.
- **Portable ExecuTorch kernels, no XNNPACK.** The iOS XNNPACK runtime SIGSEGVs in `xnn_invoke_runtime` on this graph (a null memmove on the worklet thread). Export refuses a file containing `Xnnpack`.
- **The `.pte` always computes all `maxSeq` positions.** Input is a right-padded row plus the index of the last real token; causal attention makes the padding harmless. There is no KV cache, so per-token cost is constant and grows with model size.
- **Float16 `weights.bin` for web, float32 `.pte` for native, same values.** Export rounds weights to float16 first, so both runtimes run identical numbers. The old 61 MB `weights.json` was bundled into the web JavaScript and close to GitHub's 100 MB limit.
- **Export writes all four app files in one step, after verifying.** Earlier, training wrote `weights.json` while `story.json` and the `.pte` came from a separate export, and the two could disagree.

## Tokenizer

- **Byte-level BPE, lowercased.** The word vocab turned names, typos, and rare words into `<unk>` (0.76% of training tokens, more on real input). Lowercasing keeps the 8192 pieces for content; the app capitalizes sentence starts and `I`.
- **Hugging Face `tokenizers` trains and encodes in Python; TypeScript reimplements merges.** Fast training on hundreds of thousands of texts; the app needs no native module. `check:tokenizer` holds them together.
- **BPE ids are offset by the six specials instead of registering them as added tokens.** Text a user types, such as `<user>`, can never become a control token.

## Data

- **No truncation with a forced eos.** The old `fit_ids` cut stories at 191 tokens and overwrote the last token with eos: 67,024 rows (19%) taught the model to stop mid-sentence. Documents are now split at sentence or turn boundaries, or skipped.
- **Weight by sampling, not by copying rows.** The old data copied chat 2× and identity 80×, 27% exact duplicates, and the bot recited identity lines word for word. `PASSES` controls exposure; duplicates are dropped.
- **Validation by source document before windows are cut.** Otherwise overlapping windows of one conversation land on both sides.
- **Packing several documents per row.** 37% of positions used to be padding. Attention crosses document boundaries inside a row; each document starts with bos and the loss ignores what follows an eos. The model sees bos at positions other than 0 in training while the app always starts at 0; this has not caused visible problems.
- **Human dialogue from both speakers' side.** Doubles the conversational data at no download cost.
- **"continue this story:" prefix.** The old data used a story's first sentence as the user turn, which taught the bot to turn statements like "i went to the park" into stories.

## Generation

- **Sampling by default.** Greedy replies were generic and looped. Temperature 0.7, top-k 40, top-p 0.9, repetition penalty 1.2, no repeated 3-gram. Scripts that assert exact replies pass `temperature: 0`.
- **Synthetic bubbles are excluded from history.** The model used to see "Something went wrong…" as its own previous reply.

## Speed measurements (this Mac, MPS, 6.9M model, PyTorch 2.15)

| Variant | Tokens/s |
| --- | --- |
| Original loop | 24,962 |
| No per-step `loss.item()` | 25,645 |
| + SDPA | 26,434 |
| + batch 64 | 25,804 |
| + bf16 autocast | 24,483 |
| + fp16 autocast | 24,851 |
| Logits only at supervised positions | +1% |

MPS is compute-bound for this model; kernel tricks barely move it. Wins came from not computing padding and duplicates. CUDA is where bf16 and `torch.compile` pay off. The 17.4M model runs at about 13k tokens/s on MPS.

## History

- First model: TinyStories only, word vocab 4096, 1.3M parameters.
- 6.9M word-vocab model with dialogue mixed in (final train loss about 2.0). This is what the app ships until a BPE model is trained and exported.
- Nov 28, 2026: the changes in `docs/model-improvements.md` (BPE, data rebuild, validation, binary weights, sampling, 17.4M config).
