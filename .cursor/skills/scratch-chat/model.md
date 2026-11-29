# Model

`trainer/model.py` and `src/llm/model.ts` implement the same decoder. Change both, or the web forward pass and the PyTorch trainer diverge.

## Layout

- Token and position tables are added. The output projection is `hidden @ tok.T` (tied embeddings).
- A linear weight is `[in, out]`. The op is `x @ W`, including in PyTorch. It is not the usual PyTorch `[out, in]` layout.
- Pre-norm LayerNorm, epsilon `1e-5`.
- Attention is causal. Scores above the diagonal are `-1e9`, then softmax.
- MLP activation is GELU with the tanh approximation.
- `dModel` must divide evenly by `nHeads`.

`trainer/model.py` `CONFIG` is the training run. The app's live shape is `src/llm/story.json` until `npm run model:export` rewrites it.

## Tokenizer

`trainer/text.py` and `src/llm/tokenizer.ts` must stay in lockstep.

Specials, in order: pad 0, bos 1, eos 2, user 3, bot 4, unk 5. Pieces start at 6.

`Tokenizer` in `trainer/text.py` has two kinds. `bpe` (current) is byte-level BPE trained by Hugging Face `tokenizers` in `prepare.py` and saved as `{kind, pieces, merges}`; Python encodes through `tokenizers`, TypeScript reimplements the merge loop. See `app.md` for the pretokenizer and the parity check. `word` is the legacy list, regex `[a-z0-9]+(?:'[a-z]+)?|[^\s]`, decoded with a space before a word and none before punctuation. It stays so older checkpoints still export.

`encodePrompt` writes `bos`, then `user …` or `bot … eos` for each turn, then a final `bot`. `fitContext` drops the oldest whole turns when the row exceeds `maxSeq`. The row still starts with `bos`. A span that does not fit keeps its role marker and the end of its text. The open reply, the final `bot` span with no `eos` yet, is kept ahead of older turns.

## Training

`trainer/prepare.py` trains the tokenizer, builds documents per source (stories, continue, chat, assistant, qa, wiki, identity), holds out 1% by source document, drops exact duplicates, and best-fit packs documents into rows of `CONFIG["maxSeq"]`. Each document starts with bos. Never end a truncated row with eos; documents that do not fit are split at sentence or turn boundaries, or skipped. Re-run it when `CONFIG`, the tokenizer, or the mix changes. Do not commit `trainer/data/`. Streaming datasets must use `.take(n)` and be read to the end; breaking out leaves threads that keep the process alive.

`trainer/train.py` samples rows by `PASSES` per source (identity rows are packed separately so their weight is not diluted). It supervises bot tokens only, including the closing eos, and ignores the target after an eos or at a bos. It evaluates validation loss every `EVAL_EVERY` steps, saves `best.pt` on improvement, and stops after `PATIENCE` evaluations without one. A run resumes from `latest.pt` only when its fingerprint `{config, steps, data, passes}` matches. Training uses `F.scaled_dot_product_attention` (`use_fast_attention`), plus bf16 autocast and `torch.compile` on CUDA. Export and the app use the explicit `_attention` math.

On this Mac's MPS the 17.4M model trains at about 13k tokens/s. Kernel tweaks (SDPA, bf16, larger batch) measured within 5% on MPS; padding and duplicates were the real waste.

## ExecuTorch program

`trainer/export_pte.py` loads `best.pt` (or `--source`), rounds every weight to float16, and wraps the model as `LastLogits`:

- inputs: `token_ids` int64 `[1, maxSeq]`, `index` int64 `[1]`
- output: float32 `[vocabSize]`, the logits at `index`

Right-pad with pad. `index` is the last real token. Causal attention means padding after that index does not affect it. `index` is shape `[1]`, not a 0-dim scalar.

The export calls `to_edge_transform_and_lower` with no partitioner and fails if the bytes contain `Xnnpack`. It stages the `.pte`, verifies it with the Python runtime, and only then replaces `assets/scratch.pte` and writes `weights.bin`, `vocab.json`, and `story.json`. It rejects a max absolute logit difference above `1e-3`.

The `.pte` stores float32, so it is about 4 bytes per parameter (70 MB at 17.4M). GitHub warns above 50 MB and rejects above 100 MB; a bigger model needs Git LFS or a float16 program.

Native execution passes the same dtypes. `loadModel` wants an absolute path with no `file://` prefix.
