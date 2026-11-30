# Decisions and measurements

Why the code is the way it is. Check here before "fixing" something that looks odd.

## Model

- **Llama layout and names** (`tok_embeddings`, `layers.N.attention.wq`, `feed_forward.w1/w2/w3`, `norm`): RMSNorm, rotate-half RoPE, SwiGLU, grouped-query attention, no biases. Open Llama-family checkpoints could load into the same trainer, exporter, and app.
- **Tied input and output embeddings.** At 32k vocabulary the embedding is 25-33M parameters; untying would add that again to every weight file the phone loads.
- **Presets, not hand-edited constants.** A run config names a preset and can override fields. The old trainer had one `CONFIG` dict that every script imported, so a resize touched everything.
- **One KV-cache path for every consumer.** `Scratch.step(tokens, cache, start)` in Python, `ScratchModel.step` in TypeScript, and `KVProgram` in the `.pte` are the same computation. The old model recomputed the whole window every token.

## Tokenizer

- **32,768-piece byte-level BPE that keeps case and newlines.** The old 8k tokenizer lowercased and collapsed whitespace, so the app guessed capitals and could not show a list.
- **Digits are split one per token** by the pretokenizer, which helps arithmetic.
- **Specials are offsets, not added tokens.** Typed `<user>` stays text.

## Data

- **Hub parquet files, one worker per file, uint16 shards on disk.** The old `prepare.py` built one in-memory array, which capped the dataset at RAM. Now the build scales with disk and CPU count, and `.done` markers make it resumable.
- **Sampling by mix weight from random windows.** There are no epochs to manage; a run config changes the recipe. Windows cross document boundaries; every document starts with bos.
- **Chat data is filtered for other assistants' names** so Scratch never claims to be ChatGPT or SmolLM.
- **Scratch's own conversations are tiny (283k tokens)** and nearly memorized at any weight; they are 0.1% of pretraining and 5% of SFT.

## Training

- **Muon for hidden matrices, AdamW for the rest**, with `adjust_lr_fn="match_rms_adamw"` so one `lr` works for both.
- **WSD schedule** so the token budget can be cut during a run on a fixed dollar budget; the decay phase adds chat data.
- **Batch fixed in tokens** through gradient accumulation, so a run behaves the same on 1 or 8 GPUs.
- **`NCCL_P2P_DISABLE=1` on Runpod A40 pods.** With P2P, DDP hung at start with every GPU at 100% and under 1 GB allocated.

## Export and runtime

- **KV cache inside the program** with ExecuTorch's `llama::update_cache` and `custom_sdpa`. The app keeps a record of what is cached and only feeds new tokens.
- **`get_model_schema` constant method.** react-native-executorch 0.11 validates inputs against it and assumes fixed shapes without it.
- **`ConvertToLinearPass`.** Lowering leaves each linear as `permute_copy(weight) + mm`, which copies every weight matrix every call: 288 ms per token on the Mac for `base`, 31 ms with the pass.
- **Portable kernels, float32 `.pte`.** The XNNPACK delegate crashed on iOS with the old graph. Float16 weights round-trip: export rounds to float16 first so web (`weights.bin`, float16) and native (float32 `.pte`) run identical values.
- **Big assets out of git.** `weights.bin` was in git at 35 MB; at 100M+ parameters it is 200-340 MB and the `.pte` 400-680 MB.

## Measurements

| What | Result |
| --- | --- |
| `base` (100.7M) training, 1x A40, micro-batch 32 | 93,600 tok/s, 13.5 GB |
| `base`, 4x A40, sync every micro-step | 266,000 tok/s |
| `medium` (168.8M), 4x A40, sync every micro-step | 170,000 tok/s, 19.6 GB |
| `medium` real run, 4x A40, 4 micro-steps per sync | 230,000 tok/s (6B tokens in about 7.3 hours) |
| `medium` `.pte` decode, Mac | 48.6 ms/token (phone estimate about 18 tokens/s) |
| `base` `.pte` decode, Mac, portable kernels | 31 ms/token |
| `base` `.pte` on iPhone 17 | 105 ms first token, 27.9 tokens/s |
| Data build, 4x A40 pod (32 cores) | about 4M tokens/s |
| Tokenizer training, 389M characters | 50 s |

## History

- First model: TinyStories only, word vocab, 1.3M parameters.
- 6.9M word-vocab model with dialogue.
- Nov 28, 2026: 17.4M, 8k lowercase BPE, 192-token window, no KV cache. Its scores are in `trainer/evals/legacy-17m.json`.
- Nov 29, 2026: the rewrite in `docs/scaling-plan.md`.
