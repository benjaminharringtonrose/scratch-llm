---
name: scratch-chat
description: >-
  Map of the Scratch chatbot: the Llama-style transformer trained from scratch,
  the sharded Hugging Face data pipeline, the PyTorch pretraining and SFT
  trainers, the KV-cache ExecuTorch program, and the app runtimes. Use when
  editing src/llm, trainer, assets/scratch.pte, weights.bin, ChatScreen,
  generation, tokenization, datasets, run configs, or training on Runpod, or
  when the on-device model crashes or disagrees with training.
---

# Scratch

Scratch is an Expo app whose chatbot is a decoder transformer trained in this repo. The same code trains every size: a run config in `trainer/runs/` names a preset from `trainer/model.py` and a data mix, and nothing else changes.

## Find the current state first

```bash
node -e "const m=require('./src/llm/manifest.json');console.log(m.paramCount,m.config,m.trained)"  # what the app ships
ls trainer/checkpoints/*/                              # local runs: best.pt, final.pt, log.jsonl
cat trainer/data/manifest.json                         # what the last data build produced
ps -ax | grep -E "data.py|train.py|sft.py" | grep -v grep   # is anything running locally?
```

Big runs happen on a Runpod pod (see [pipeline.md](pipeline.md)); `scripts/pod.sh logs <run>` shows them.

## Which file is what

| File | Role |
| --- | --- |
| `trainer/model.py` | The model (`Scratch`), presets, the cached `step()` path, weight file helpers |
| `trainer/text.py` | Tokenizer (32k case-preserving byte-level BPE) and special ids |
| `trainer/data.py` | Downloads and tokenizes every source into `trainer/data/<source>/` shards |
| `trainer/train.py` | Pretraining from `trainer/runs/<run>.json` (DDP, bf16, Muon, WSD) |
| `trainer/sft.py` | Chat fine-tuning from a pretrained checkpoint |
| `trainer/eval.py` | Knowledge and conversation scores for any checkpoint or `assets/weights.bin` |
| `trainer/export.py` | Checkpoint to `assets/scratch.pte`, `assets/weights.bin`, `src/llm/manifest.json`, `src/llm/vocab.json` |
| `trainer/kv_program.py` | The module export lowers: KV cache inside the program |
| `plugins/withModelFile.js` | Puts `assets/scratch.pte` in the native app at prebuild (too big for Metro) |
| `trainer/timeline.py` | Run logs to `src/llm/timeline.json` for the "Watch it learn" screen |
| `src/llm/engine.native.ts` | Runs `scratch.pte` with react-native-executorch |
| `src/llm/engine.ts`, `src/llm/model.ts` | Web runtime: TypeScript Float32 model reading `weights.bin` |
| `src/llm/session.ts` | Prefix reuse shared by both engines |
| `src/llm/generate.ts`, `src/llm/context.ts` | Sampling and fitting a chat into the context window |

`manifest.json` describes the model the app ships. `trainer/model.py` may already be ahead of it.

## Large files are not in git

`assets/scratch.pte` (676 MB for `medium`) and `assets/weights.bin` (338 MB) are gitignored. `manifest.json` records their sha256. `npm run model:pull` downloads them from the GitHub release `model-<first 12 of weights.bin sha256>`; `npm run model:export` rebuilds them from a checkpoint. Commit `manifest.json` and `vocab.json` with every export.

## Do not

- Start a second `train.py` or `sft.py` on the same run. Both write the same checkpoints.
- Edit `ios/` or `android/`. They are generated.
- Upgrade `react-native-reanimated` past 4.7.0 or `react-native-worklets` past 0.13.0 (ExecuTorch 0.11 needs worklets below 0.14).
- Drop `get_model_schema` or `ConvertToLinearPass` from `export.py`. Without the schema react-native-executorch treats every input dimension as fixed; without the pass each linear layer copies its weight every call (9x slower).
- Leave a Runpod pod or volume running after a job. They bill until deleted.

## References

- [pipeline.md](pipeline.md): data, pretraining, SFT, eval, export, Runpod, and recipes
- [runtime.md](runtime.md): the `.pte` contract, both app engines, tokenizer parity, checks
- [decisions.md](decisions.md): why things are the way they are, with measurements
