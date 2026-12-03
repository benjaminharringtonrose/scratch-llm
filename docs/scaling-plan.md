# Scaling Scratch

Scratch's previous model was 17.4M parameters with a 192-token window, an 8k lowercase vocabulary, and no KV cache on device. It answered a few trained frames but did not know things, because there was no room in it to store knowledge and its fine-tunes trained on almost no encyclopedic text. This plan replaced it with a model and a pipeline that can grow: the same code trains an 11M model on a laptop and a 645M model on a multi-GPU pod, and only a run config changes.

Status of each part is tracked at the bottom.

## Goals

1. Answer general-knowledge questions ("what is a volcano", "who wrote Hamlet", "why is the sky blue") with mostly correct sentences.
2. Hold a conversation of several turns and remember what the user said earlier in the chat.
3. Keep Scratch's identity: a small model called Scratch that runs on the phone.
4. Run on the iPhone at reading speed (well over 10 tokens per second after the prompt).
5. Make the next scale-up a config change, not a rewrite.

## Budget

The budget started at $14 and became $24 when $10 was added during the run (Runpod balance $23.55 when pretraining started). The pod stops automatically when the balance reaches zero, so about $1 stays unspent and checkpoints are copied to the Mac during training.

| Item | Plan | Actual |
| --- | --- | --- |
| Data build and throughput tests | about $0.60 | about $0.75: 1x A40 for 10 minutes, then 4x A40 for 25 minutes |
| Network volume (70 GB, CA-MTL-1, high-performance) | under $0.50 | deleted at the end |
| Pretraining, `medium`, 6B tokens on 4x A40 ($2.36/hour) | about $17 | 7.3 hours |
| SFT, evaluation, export checks | about $1.50 | |
| Reserve | about $1 | |

Prices read on 29 Nov 2026 (Secure Cloud): A40 $0.59 per GPU-hour, H100 SXM $4.39, A100 SXM $2.19, L40S $1.09. Community Cloud and CPU pods had no stock at CUDA 12.8 or later. Only CA-MTL-1 had both A40 and H100 stock and high-performance network storage.

### Why 4x A40 and the `medium` model

Measured throughput (`trainer/bench.py`, random tokens, micro-batch 32):

| Model | Hardware | Tokens/s |
| --- | --- | --- |
| `base` 100.7M | 1x A40 | 93,600 |
| `base` 100.7M | 4x A40 | 266,000 (sync every micro-step); about 350,000 in training |
| `medium` 168.8M | 4x A40 | 170,000 (sync every micro-step); 230,000 in training |

Four A40s cost about half as much per token as one H100 for these sizes. With $24, `base` could train on about 10B tokens, or `medium` on 6B. The bigger model was chosen: at this budget, more parameters lower the loss more than more tokens (6B tokens is about 36 tokens per parameter, past the compute-optimal 20), and the phone runs `medium` at about 18 tokens per second (estimated from the `base` phone measurement and the Mac speed ratio, 48.6 against 31.0 ms per token).

What this buys, for reference: GPT-2 small (124M) trained on 10B FineWeb-Edu tokens writes fluent English and knows common facts but gets details wrong. Scratch `medium` is in that range.

### The cheaper way to get much smarter

Fine-tuning open weights trained on trillions of tokens (SmolLM2-360M, Qwen2.5-0.5B) would beat anything this budget can pretrain, by a wide margin. The model uses Llama names and shapes (RMSNorm, RoPE, SwiGLU, grouped-query attention, tied embeddings) so those weights could be loaded into the same trainer, exporter, and app later. This plan trains from scratch because that is what Scratch is.

## Model

`trainer/model.py` is a Llama-style decoder:

- `nn.Linear` layers without bias, RMSNorm, rotary position embeddings, SwiGLU feed-forward, grouped-query attention, tied input and output embeddings.
- Attention is `F.scaled_dot_product_attention` (flash attention on the GPU).
- `step(tokens, cache, start)` is the cached inference path that evaluation, export, and the app runtimes mirror.
- Presets live in one table. A run picks a preset and can override any field.

| Preset | Layers | Width | Heads (q/kv) | FFN | Context | Parameters |
| --- | --- | --- | --- | --- | --- | --- |
| `tiny` | 4 | 256 | 4/2 | 704 | 512 | 11.3M (laptop tests) |
| `small` | 8 | 512 | 8/4 | 1408 | 1024 | 40.4M |
| `base` | 12 | 768 | 12/4 | 2048 | 1024 | 100.7M |
| `medium` | 12 | 1024 | 16/4 | 2816 | 1024 | 168.8M (this run) |
| `large` | 24 | 1024 | 16/4 | 2816 | 2048 | 304.1M |
| `xl` | 24 | 1536 | 16/4 | 4096 | 2048 | about 645M |

The 32k vocabulary puts 33.6M of `medium`'s parameters in the shared embedding.

## Tokenizer

A 32,768-piece byte-level BPE trained on 389M characters sampled from every source (50 seconds on the pod).

- Keeps case and newlines. The old tokenizer lowercased everything and collapsed whitespace, so the app had to guess capitals and could not show a list.
- Pretokenizer: `` ?\p{L}+(?:'\p{L}+)?| ?\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+``. Digits split one at a time, which helps arithmetic.
- Specials keep their ids: pad 0, bos 1, eos 2, user 3, bot 4, unk 5.
- Python (`trainer/text.py`, Hugging Face `tokenizers`) and TypeScript (`src/llm/tokenizer.ts`) produce the same ids; `npm run check` compares them.

## Data

`trainer/data.py` downloads each source's parquet files from the Hugging Face Hub, tokenizes one file per worker process, and writes uint16 shards per source: `trainer/data/<source>/<split>_<n>.bin`, an `.idx` of document starts, and `manifest.json` with token counts. Every document is `bos text eos`. Nothing is held in memory, so the build scales with disk and cores, not RAM.

| Source | Dataset | Files | Train tokens |
| --- | --- | --- | --- |
| `fineweb_edu` | `HuggingFaceFW/fineweb-edu`, sample-10BT | 4 of 14 | 3,050M |
| `wikipedia` | `wikimedia/wikipedia`, 20231101.en | 10 of 41 | 1,276M |
| `cosmopedia` | `HuggingFaceTB/smollm-corpus`, cosmopedia-v2 | 3 of 104 | 818M |
| `chat` | `HuggingFaceTB/smol-smoltalk` | 4 | 396M |
| `stories` | `roneneldan/TinyStories` | 1 | 116M |
| `scratch` | Scratch's own conversations (`scratch_chats.py`) | | 0.28M |

The build took 23 minutes on a 4x A40 pod (32 cores, about 4M tokens per second once downloads finish). Other assistants' names (ChatGPT, SmolLM, Claude, and so on) are filtered out of chat data so Scratch never claims to be them. Scratch's hand-written conversations are recased for the case-preserving tokenizer.

The run config sets a mix weight per source for each phase. Pretraining is 45% FineWeb-Edu, 28% Wikipedia, 17% Cosmopedia, 7% chat, 3% stories. The final decay phase raises chat to 25% so the model already follows the user/bot format before SFT. Scratch's own conversations are 0.1% (0.5% in decay) because they are tiny and would otherwise repeat hundreds of times.

## Training

`trainer/train.py` reads a run config (`trainer/runs/<name>.json`) for the preset, data mix, batch, schedule, and token budget.

- One process per GPU through `torchrun`, DistributedDataParallel, bf16 autocast, `torch.compile`, fused AdamW for embeddings and norms, and Muon for the hidden matrices.
- 524,288 tokens per optimizer step through gradient accumulation, so the result does not depend on how many GPUs there are.
- Warmup, stable, decay (WSD) learning rate. The token budget can be changed during the stable phase.
- `latest.pt` every 250 steps (resume after a lost pod) and `best.pt` by held-out loss. Evaluation loss is reported per source, with greedy answers to five knowledge questions.

`trainer/sft.py` fine-tunes on chat: whole conversations packed into rows, loss only on bot replies and the closing eos, with 12.5% replay of pretraining text so knowledge is not forgotten.

`scripts/pod.sh` runs all of this on a Runpod pod over SSH, with code, data, and checkpoints on a network volume.

## Export and the app

`trainer/export.py` writes everything the app loads, from one checkpoint:

- `assets/scratch.pte`: ExecuTorch program with the KV cache inside it. `forward(tokens[1, T], input_pos[1]) -> logits[1, vocab]` for T from 1 to 1023, built on ExecuTorch's `llama::update_cache` and `llama::custom_sdpa` kernels. A prompt is prefilled in chunks and each new token costs one step, instead of recomputing the whole window per token as the old program did.
- `assets/weights.bin`: float16 weights for the web runtime.
- `src/llm/manifest.json` (was `story.json`): config, parameter count, weight layout, sha256 of the weight files, and which checkpoint was exported.
- `src/llm/vocab.json`: tokenizer.

The export runs the program in the Python ExecuTorch runtime and compares it with PyTorch on prefill, decode, and a rewound prefix before writing files.

Two export details were found on the phone:

- **`get_model_schema`.** react-native-executorch 0.11 validates every input against a JSON schema the program provides and otherwise treats every dimension as fixed ("inputs[0] must have shape [1,1023]"). The exporter writes the schema as a constant method.
- **`ConvertToLinearPass`.** Without it each linear layer copied its weight matrix on every call. The first phone build ran at 3.1 tokens per second; with the pass, `base` runs at 27.9 tokens per second with the first token in 105 ms (Mac: 287.6 ms to 31.0 ms per token).

App side:

- `src/llm/session.ts` remembers what is in the cache, reuses the shared prefix, and feeds only new tokens. Both engines use it.
- `src/llm/engine.native.ts` runs the `.pte` through react-native-executorch.
- `src/llm/engine.ts` (web) runs a Float32 TypeScript model with its own KV cache (`src/llm/model.ts`), reading `weights.bin`.
- `generate.ts`: no more auto-capitalization (the model writes its own case), replies up to 256 pieces, a lighter repetition penalty.

## Removed because they block scaling

- The TypeScript autodiff trainer (`src/llm/tensor.ts`, `optim.ts`, `corpus.ts`, `scripts/train.ts`, `scripts/selfcheck.ts`). It trained Float64 toy models in the browser and kept the inference path tied to a training tensor class.
- The word and character tokenizers and their fallbacks, and `storyEngine.ts`.
- `prepare.py` (one in-memory `train.npy`), `finetune.py`, `cloud-train.sh`, and the narrow 17M-specific evals and diagnostics (`build_heldout.py`, `diagnose_context.py`, `conversation_score.py`, the `match_*` scripts). Their findings are in git history and in `trainer/evals/legacy-17m.json`.
- The full-window `.pte` with no cache, which made every token cost a whole 192-token forward pass.
- `weights.bin` in git. At 169M parameters it is 338 MB and the `.pte` 676 MB. Both are gitignored. `manifest.json` records their sha256, and `npm run model:pull` downloads them from a GitHub release.
- Old docs about the 17M model (`cloud-training.md`, `model-improvements.md`, `smarter-model.md`, `multiturn-diagnosis.md`, `conversation-issues.md`) and the skill references that described it; the skill is now `SKILL.md`, `pipeline.md`, `runtime.md`, `decisions.md`.

## Evaluation

`trainer/eval.py` loads any checkpoint or the shipped `weights.bin` and reports:

- Knowledge: 100 short questions across science, geography, history, animals, language, and everyday life, graded by expected keywords in a greedy answer (`trainer/evalset/knowledge.json`).
- Conversation: 12 multi-turn cases: identity, recalling a name, pet, city, or color from earlier turns, a follow-up question, a story, arithmetic, and a list (`trainer/evalset/conversation.json`).

| Model | Knowledge | Conversation |
| --- | --- | --- |
| `tiny` laptop test (11M, 4M tokens) | 2/100 | 1/12 |
| `medium` halfway through pretraining (step 5,000, 2.6B tokens, no SFT) | 45/100 | 7/12 |
| `medium` after pretraining (6B tokens, no SFT) | 51/100 | 9/12 |
| `medium` after pretraining and SFT (shipped) | 65/100 | 10/12 |

Held-out loss at the end of pretraining averaged 1.74 nats per token across sources (Wikipedia 2.38, FineWeb-Edu 2.95, Cosmopedia 1.93, chat 1.52). SFT ran 762 steps (100M tokens) in about 10 minutes and ended at a chat loss of 1.21. Results per question are in `trainer/evals/`.

The old 17M model's numbers, from its own older eval, are in `trainer/evals/legacy-17m.json`; its code no longer runs with the new trainer.

## Order of work

1. Model, tokenizer, data builder, trainer, SFT, exporter, and app engines, all tested on the Mac with the `tiny` preset and a few thousand documents. Done.
2. Export a randomly initialized `base` model and run it on the iPhone to measure speed and memory before paying for training. Done; found the schema and linear-pass fixes above.
3. On Runpod: build the data and measure throughput, pretrain `medium` on 4x A40, then SFT. Checkpoints are copied to the Mac. Pods and the volume are deleted at the end.
4. Evaluate, export, check web and native parity, install on the iPhone.

## Risks

- **Phone size.** The `medium` program is 676 MB in float32. 8-bit weights would cut it to about 170 MB; that needs quantized kernels in the export and is the next step if size matters.
- **Web speed.** A 169M model in plain TypeScript is a few tokens per second. Native is the primary target.
- **Budget overrun.** Throughput was measured before the run; the WSD schedule allows cutting the token budget mid-run.
- **Pod loss.** Checkpoints are on the network volume and copied to the Mac.

## Status

| Part | Status |
| --- | --- |
| Plan | written |
| Model, tokenizer, data, trainer, SFT, eval | done, tested on the Mac |
| KV-cache export, phone test | done (`base` random weights: 27.9 tokens/s on iPhone 17) |
| App engines | done |
| Data build on Runpod | done (5.66B tokens) |
| `medium` pretraining | done (6B tokens, 11,444 steps, 4x A40, about 7.3 hours) |
| SFT, final eval | done (65/100 knowledge, 10/12 conversation) |
| Runpod cleanup | done; pod and volume deleted, about $19 of $24 spent |
| Shipped | `medium` after SFT (`checkpoints/sft/final.pt`); its large files are local only until a GitHub release is published |
