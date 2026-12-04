# App runtime

## The `.pte` contract

`assets/scratch.pte` is `trainer/kv_program.py` lowered by `trainer/export.py`:

- `forward(tokens: int64[1, T], input_pos: int64[1]) -> float32[1, vocab]`, `1 <= T <= maxSeq - 1`. It writes the T tokens into the program's own KV cache at `input_pos` and returns the logits after the last one. Cache contents past `input_pos + T` are ignored, so rewinding to a shorter prefix is just calling with a smaller `input_pos`.
- Built on `llama::update_cache` and `llama::custom_sdpa`, which react-native-executorch includes. Cache layout `[1, maxSeq, nKvHeads, headDim]` per layer, float32.
- Constant methods: `get_max_seq_len`, `get_max_context_len`, `get_vocab_size`, `get_bos_id`, `get_eos_ids`, `use_kv_cache`, `enable_dynamic_shape`, and `get_model_schema`. react-native-executorch 0.11 validates every `execute` against `get_model_schema` (JSON) and treats all dimensions as fixed without it: "inputs[0] must have shape [1,1023]".
- `ConvertToLinearPass` turns `permute_copy + mm` back into `linear`. Without it a decode step was 288 ms on the Mac instead of 31 ms.
- Portable kernels, no XNNPACK delegate (it crashed on iOS with the old graph; `--xnnpack` exists to try again).

Measured on the iPhone 17 with the 100.7M `base` program: 105 ms to the first token, 27.9 tokens/s.

## Engines

Both engines return `EngineState` from `useEngine()` and expose `lastLogits(ids)` through `cachedLastLogits` in `src/llm/session.ts`. That function remembers which ids are in the cache, reuses the longest shared prefix, feeds the rest in chunks, and serializes calls. Generation calls `lastLogits` with the whole growing row; only new tokens cost anything.

- **Native** (`engine.native.ts`): loads the `.pte` with `wrapAsync(loadModel)`. The `.pte` is not a Metro asset: Metro reads assets into a string and Node strings stop at 512 MB. `plugins/withModelFile.js` adds `assets/scratch.pte` to the iOS app bundle and the Android APK assets at prebuild; iOS loads it in place, Android copies it to the document directory once per model hash. After a new export, rebuild the app (`npx expo run:ios`); a Metro reload does not pick up a new model. The web `weights.bin` is still a Metro asset, so it has the same 512 MB cap (about 268M parameters at float16). `step` is a worklet that creates the tensors, calls `execute`, and returns `getData(new Float32Array(vocab))`. A fresh array every call: the worklet runtime caches a returned typed array. Tensors are disposed each call; the model on unmount.
- **Web** (`engine.ts` + `model.ts`): fetches `weights.bin`, decodes float16 halves into Float32 by the manifest's `weights` layout (`[name, shape]` in state_dict order), and runs `ScratchModel.step` with a Float32 KV cache. Yields to the browser between tokens. A 100M model in plain TypeScript is slow; native is the primary target.

## Generation

`src/llm/generate.ts`: temperature 0.7, top-k 40, top-p 0.9, repetition penalty 1.1, up to 256 new pieces. Bans pad, bos, user, unk. Stops on eos, pad, bos, user, or an 8-piece loop. A reply that hits the limit is trimmed to its last full sentence. The model writes its own capitals and newlines; the app does not touch case.

`fitContext` (`src/llm/context.ts`, mirrored by `trainer/context.py`) drops the oldest whole turns when a chat outgrows `maxSeq`, keeping bos and the reply in progress. Trimming changes the prefix, so the next call re-prefills the cache.

`ChatScreen` marks app-written bubbles (`Something went wrong while generating that.`) as `synthetic` and leaves them and empty replies out of the history it sends.

## Tokenizer parity

`src/llm/tokenizer.ts` implements the same BPE as `trainer/text.py` (Hugging Face `tokenizers`): normalize (curly quotes to straight, `\r\n` to `\n`), pretokenize with the regex stored in `vocab.json` (`new RegExp(pretoken, 'gu')`), GPT-2 byte-to-character table, merges by rank. Ids are offset by the six specials (pad 0, bos 1, eos 2, user 3, bot 4, unk 5), so typed `<user>` stays text. Prompts are `bos (user text bot reply eos)* user text bot`.

## Checks

`npm run check` runs `trainer/check.py` then `scripts/check.ts`:

- context fixtures (`trainer/checks/context_fixtures.json`) give the same result in Python and TypeScript;
- a random tiny model gives the same logits in PyTorch and TypeScript (1e-4), cached and uncached;
- tokenizer ids match on a mixed sample;
- the shipped `weights.bin` gives the same logits in both (2e-3);
- the prompt layout and greedy generation behave.

`export.py` separately checks the `.pte` against PyTorch. `npx tsc --noEmit` and `npx expo lint` before finishing an app change. `ChatScreen` has an existing `react-hooks/exhaustive-deps` warning for `scrollToLatest`; adding it to the dependency array would scroll on every render.

## Navigation and storage

Screens are components under `src/screens/`, reusable pieces under `src/components/`. The root navigator is a native stack whose only screen is the left drawer (`Chat`, `HowItWorks`, `Learn`). `Learn` ("Watch it learn") replays `src/llm/timeline.json`; see `docs/app-ideas.md` for it and other ideas. The header sits on the parent stack, outside the drawer, so the drawer registers a toggle for the menu button and mirrors `useDrawerProgress()` into `HeaderDrawerProvider` (`src/navigation/drawerProgress.tsx`); the menu bars fold into an X and the new-chat button fades, both in place. They don't slide with the screen: on iOS 26 their glass backgrounds can't move, and the glass stays on. The drawer opens with the logo (`src/components/Logo.tsx`, react-native-svg) and the name. Chat sets the new-chat button through `navigation.getParent().setOptions` while focused.

Keyboard handling is `react-native-keyboard-controller`: a `KeyboardGestureArea` holds the `FlatList` (rendered through `KeyboardChatScrollView`) and a `KeyboardStickyView` with suggestions and the composer. Scroll to the latest message through the `KeyboardChatScrollView` ref.

`src/chats/store.ts` saves chats in `localStorage` (`expo-sqlite/localStorage/install` on native): `scratch.chats` is the newest-first index, `scratch.chat.<id>` each chat. Colors come from `src/theme/colors.ts`.

## Calculator

Scratch does not compute arithmetic. It writes `<<156 + 289>>`, and when it writes `>>`, `generateReply` (and `eval.py`'s `reply`) evaluates the expression and inserts ` = 445` into the reply; the model continues from there. `src/llm/calculator.ts` and `trainer/calculator.py` are the same evaluator (IEEE doubles, + - × ÷, parentheses, results rounded to 4 decimals), and `npm run check` compares them. Calls inside code blocks, and `<<` followed by a space, are ignored. The stored reply keeps the markers, so the model reads its earlier replies as it was trained; `displayText` hides them on screen. Digits and arithmetic signs are exempt from the repetition penalty, since a correct answer has to repeat them.
