# Model

`trainer/model.py` and `src/llm/model.ts` implement the same decoder. Change both, or the web forward pass and the PyTorch trainer diverge.

## Layout

- Token and position tables are added. The output projection is `hidden @ tok.T` (tied embeddings).
- A linear weight is `[in, out]`. The op is `x @ W`, including in PyTorch. It is not the usual PyTorch `[out, in]` layout.
- Pre-norm LayerNorm, epsilon `1e-5`.
- Attention is causal. Scores above the diagonal are `-1e9`, then softmax.
- MLP activation is GELU with the tanh approximation.
- `dModel` must divide evenly by `nHeads`.

`trainer/model.py` `CONFIG` is the training run. The app's live shape is `src/llm/story.json` until `export:pte` rewrites it.

## Tokenizer

`trainer/text.py` and `src/llm/tokenizer.ts` must stay in lockstep.

Specials, in order: pad 0, bos 1, eos 2, user 3, bot 4, unk 5. Word pieces start at 6.

Regex: `[a-z0-9]+(?:'[a-z]+)?|[^\s]` after lowercasing and mapping curly apostrophes to `'`. A new `RegExp` is required on every JavaScript call because a shared one keeps `lastIndex`.

Decode puts a space before a word piece. No space before punctuation or a piece that starts with `'`.

`encodePrompt` writes `bos`, then `user …` or `bot … eos` for each turn, then a final `bot`. `fit` keeps the tail when the row exceeds `maxSeq`, forces `ids[0] = bos`, and restores a trailing `bot` if the original row ended with `bot`.

## Training

`trainer/prepare.py` packs TinyStories and dialogue into rows of `CONFIG["maxSeq"]` and writes `trainer/data/`. Re-run it when `CONFIG` or the mix changes. Do not commit `trainer/data/`.

`trainer/train.py` supervises bot tokens only, including the closing eos. User tokens and padding are `ignore_index`. A checkpoint resumes only when its fingerprint `{config, steps}` matches. Anything else prints `checkpoint is from another run, starting over` and discards it.

Weights export to `src/llm/weights.json` (version 2, values rounded to 6 decimals) on the final step only. Checkpoints every 2000 steps do not update the app.

## ExecuTorch program

`trainer/export_pte.py` wraps the loaded weights as `LastLogits`:

- inputs: `token_ids` int64 `[1, maxSeq]`, `index` int64 `[1]`
- output: float32 `[vocabSize]`, the logits at `index`

Right-pad with pad. `index` is the last real token. Causal attention means padding after that index does not affect it. `index` is shape `[1]`, not a 0-dim scalar.

The export calls `to_edge_transform_and_lower` with no partitioner and fails if the bytes contain `Xnnpack`. Verify with the Python runtime. The script already rejects a max absolute logit difference above `1e-3`.

Native execution passes the same dtypes. `loadModel` wants an absolute path with no `file://` prefix.
