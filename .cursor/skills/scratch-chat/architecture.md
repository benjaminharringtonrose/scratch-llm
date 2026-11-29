# Architecture

## File map

| Path | Job |
| --- | --- |
| `index.ts`, `App.tsx` | Entry, providers, `NavigationContainer` |
| `src/navigation/RootNavigator.tsx` | Root native stack -> drawer (`Chat`, `HowItWorks`), drawer corner animation |
| `src/screens/ChatScreen.tsx` | Thread state, saving, calls `generateReply`, new-chat header button. Layout only; the pieces below are in `src/components/` |
| `src/components/ChatScrollView.tsx`, `Bubble.tsx`, `Composer.tsx`, `Suggestions.tsx`, `ChatEmptyState.tsx`, `NewChatButton.tsx` | Chat screen pieces: keyboard-aware list scroller, message bubble, input and send/stop button, starter chips, empty state, header button |
| `src/screens/HowItWorksScreen.tsx` | Explanation page. Quotes generation numbers and the pipeline; update it when those change |
| `src/components/Section.tsx`, `Flow.tsx`, `BlockDiagram.tsx`, `Table.tsx` | Building blocks of the explanation page |
| `src/components/ChatDrawer.tsx` | Drawer content: New chat, How it works, saved chats with delete |
| `src/chats/store.ts` | Saved conversations in `localStorage` (SQLite-backed on native) and `useChatList` |
| `src/components/MenuButton.tsx` | Header button that opens the drawer through an opener the drawer registers |
| `src/theme/` | `colors` and the React Navigation theme. The only place colors are defined |
| `src/llm/engine.ts` / `engine.native.ts` | `useStoryEngine()`: web JavaScript runtime / ExecuTorch runtime |
| `src/llm/load.ts`, `weightsBin.ts` | Web: fetch `assets/weights.bin`, decode float16 with the `story.json` layout |
| `src/llm/model.ts`, `tensor.ts`, `optim.ts` | TypeScript transformer with its own autodiff and Adam (used for web inference and `scripts/`) |
| `src/llm/tokenizer.ts` | Char, word, and byte-level BPE tokenizers; prompt encoding |
| `src/llm/generate.ts` | Sampling loop, stops, reply trimming and capitalization |
| `src/llm/story.json`, `vocab.json` | Exported config + weight layout, and tokenizer |
| `src/llm/corpus.ts` | Hand-written demo dialogues for `scripts/train.ts` only |
| `assets/scratch.pte`, `assets/weights.bin` | Exported native program (local, gitignored) and web weights (tracked) |
| `trainer/model.py` | PyTorch model, `CONFIG`, float16 `write_binary`/`read_binary` |
| `trainer/text.py` | Python tokenizers (BPE via Hugging Face `tokenizers`, legacy word) |
| `trainer/prepare.py`, `train.py`, `export_pte.py` | Data, training, export. See [training.md](training.md) |
| `trainer/match*.py` + `scripts/match_*.ts` | Python/TypeScript parity checks. See [checks.md](checks.md) |
| `scripts/selfcheck.ts`, `scripts/train.ts` | Autodiff self-test; a character-level demo trainer unrelated to the shipped model |
| `docs/model-improvements.md` | Model review: bugs found and the improvement plan, with a status section |

## App

`index.ts` is the entry. Its first import is `react-native-gesture-handler`, then it registers `App.tsx`.

`App.tsx` wraps `GestureHandlerRootView`, `SafeAreaProvider`, and `NavigationContainer`. `src/navigation/RootNavigator.tsx` is a native stack with one screen, and that screen is the left drawer. The stack header is transparent, has no title, and leaves `scrollEdgeEffects` at the default `automatic`. Do not put a stack inside each drawer screen, and do not replace the header with a custom bar. `Chat` is the conversation. `HowItWorks` is the explanation screen, labeled "How it works". Do not bring back Expo Router or `src/app/`.

`src/screens/ChatScreen.tsx` renders the thread and calls `useStoryEngine()` from `@/llm/engine`. Metro resolves that import:

- `src/llm/engine.ts` on web. `src/llm/load.ts` fetches the float16 `assets/weights.bin` at runtime, lays it out with `story.json` `params`, and runs `src/llm/model.ts`.
- `src/llm/engine.native.ts` on iOS and Android. Loads `assets/scratch.pte` with `react-native-executorch`.

Both return `{ config, paramCount, runtime, lastLogits }`. `src/llm/generate.ts` only needs `config.maxSeq` and `lastLogits`.

## Train to phone

```
trainer/prepare.py          (STORIES, WIKI, SMOLTALK env caps)
  -> trainer/data/train.npy, val.npy, train_mix.npy, val_mix.npy,
     tokenizer.json, info.json                          (gitignored)
trainer/train.py            (BATCH, MAX_STEPS env)
  -> trainer/checkpoints/latest.pt  (resume, every eval)  (gitignored)
  -> trainer/checkpoints/best.pt    (best val loss)       (gitignored)
npm run model:export        (reads best.pt, or --source a .pt, assets/weights.bin, or legacy weights.json)
  -> assets/scratch.pte, assets/weights.bin, src/llm/vocab.json, src/llm/story.json
```

Training never writes into `src/` or `assets/`. Export writes all four app files in one step, after rounding weights to float16, so web and native run identical weights. Commit those four together. `src/llm/weights.json` is the gitignored legacy format and nothing in the app reads it.

`npm run train` is `scripts/train.ts`. That is a separate character-level model and writes `src/llm/weights.chat.json`. The app never imports that file.

Python lives in `trainer/.venv` (uv, Python 3.12, gitignored). Run trainer scripts with `trainer/.venv/bin/python`. There is no `pip` module. Use `uv pip --python trainer/.venv/bin/python` to add packages. `executorch` must stay 1.6.0 to match `react-native-executorch` 0.11.1.

## Native app constraints

- Expo SDK 58. Install Expo packages with `npx expo install`.
- ExecuTorch is native. The phone needs a native build (`npm run ios` targets the device `benji`). Expo Go cannot load it. `npm run ios:release` installs a Release build on that phone with the JavaScript bundle embedded, so Metro does not need to be running.
- `package.json` `"react-native-executorch": { "backends": ["xnnpack"] }` limits the downloaded backend. The exported program itself must still be portable kernels.
- `metro.config.js` adds `pte` and `bin` to `assetExts`. `src/types/assets.d.ts` declares `*.pte` and `*.bin`.
- `app.json` sets iOS deployment target 17.0 and Android `minSdkVersion` 26. Android predictive back is off because React Navigation does not support it.
