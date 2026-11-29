# Checks

Run the ones that match what changed. Each takes seconds unless noted. Fixture JSON goes to `trainer/data/` (gitignored).

| Command | Proves | Run after changing |
| --- | --- | --- |
| `npx tsc --noEmit` | Types | Any TypeScript |
| `npx expo lint` | Lint. One known warning: `exhaustive-deps` on `scrollToLatest` in `ChatScreen`. Leave it | Any TypeScript |
| `npm run check` | `src/llm/tensor.ts` values and gradients, the bot loss mask, and that a tiny model overfits and greedy-decodes `cd` | `tensor.ts`, `model.ts`, `optim.ts`, `generate.ts`, the char tokenizer |
| `npm run check:context` | Turn-aware truncation matches `trainer/evalset/context_fixtures.json` in TypeScript and Python, generation never hands the model a row past `maxSeq`, and a tiny model is causal | `src/llm/context.ts`, `trainer/context.py`, `generate.ts` |
| `npm run model:diagnose` | Greedy multi-turn and needle probe on `assets/weights.bin`. About 10 seconds on CPU. Writes `trainer/evals/context-diagnosis.json` | After a context or generation change, when the shipped weights are the model under test |
| `npm run check:forward` | `src/llm/model.ts` forward equals `trainer/model.py` on a random tiny model (diff about 1e-8) | Either forward pass, layer layout, init names |
| `npm run check:tokenizer` | TypeScript BPE encode and decode equal Python's on 11 edge cases (unicode, emoji, typed specials, whitespace) | `trainer/text.py`, `src/llm/tokenizer.ts`. Uses `trainer/data/tokenizer.json` when present, else trains a throwaway BPE |
| `npm run check:weights` | The shipped `assets/weights.bin` + `story.json` + `vocab.json` give the same logits in TypeScript as in PyTorch (diff about 1e-5), and prints a greedy reply to "hello" | After every export, `weightsBin.ts`, `load.ts`, `read_binary`/`write_binary` |
| `npm run model:export` | Itself verifies the `.pte` against PyTorch (rejects diff above 1e-3) and rejects an XNNPACK delegate before replacing anything | Every new checkpoint (30 s to a few minutes) |

`check:weights` is the fastest way to answer "what does the shipped model say?" without a device.

## What no script covers

- The web loader's `Asset.loadAsync` + `fetch` path. `check:weights` reads the file from disk. To test it, run `npx expo start --web` and send a message.
- The phone. ExecuTorch runs on a native build only (`npm run ios`, or `npm run ios:release` for a standalone install on the device named `benji`). Expo Go cannot load it. Native per-token latency grows with model size because the portable `.pte` computes all `maxSeq` positions every token.
- Reply quality. Look at the greedy samples `train.py` prints at each eval, and talk to the app; the app samples, so replies vary.
