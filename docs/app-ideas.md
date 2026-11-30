# App ideas

Ideas for showing what the model is doing, beyond chatting with it. Scratch is small enough that every number inside it can be shown on the phone, so most of these cost little at runtime.

| # | Idea | Status |
| --- | --- | --- |
| 1 | Watch it learn | Built |
| 2 | Live training dashboard | Idea |
| 3 | Tap a word to see the alternatives | Idea |
| 4 | Pipeline HUD | Idea |
| 5 | Token view | Idea |
| 6 | Logit lens | Idea (web first) |
| 7 | Attention view | Idea (web first) |
| 8 | Before and after fine-tuning | Idea |

## 1. Watch it learn (built)

A drawer screen (`src/screens/LearnScreen.tsx`) that steps through training. It shows a bar chart of held-out loss (`src/components/LossChart.tsx`) and, for the selected step, the model's greedy answers to five fixed probe questions. Play advances one evaluation every 700 ms.

The data is `src/llm/timeline.json`, built from the run logs:

```bash
cd trainer
.venv/bin/python timeline.py medium sft
# if log.jsonl predates probe logging, read answers from the printed log instead
.venv/bin/python timeline.py medium sft --text medium=/path/to/medium.log
```

`train.py` and `sft.py` write the probe answers into `checkpoints/<run>/log.jsonl` at every evaluation, and `tokensPerStep` and `steps` into `run.json`, so future runs need no printed log. Rebuild the timeline whenever new shipped weights are exported, so the last point matches the model in the app.

## 2. Live training dashboard

Show a run in progress: GPU utilization, step, loss, tokens per second, ETA, and phase (data, pretraining, fine-tuning, export). The phone can't reach the pod over SSH, so a small relay on the Mac would poll the pod (`nvidia-smi`, the tail of `logs/<run>.log`, `log.jsonl`) and serve JSON on the local network. The screen polls the relay and falls back to the shipped timeline when it's unreachable. Only useful while a run is going, so keep it a dev-only screen.

## 3. Tap a word to see the alternatives

Tap any word in a reply to see the top 10 pieces the model considered at that position, with their probabilities after temperature and repetition penalty, and which one was sampled. The generator already has the full logits at each step; it only needs to keep the top 10 per piece alongside the message. Shows clearly that replies are sampled, not looked up.

## 4. Pipeline HUD

A thin overlay during generation: prompt pieces prefilled, pieces in the KV cache, context fill out of 1,024, milliseconds per piece, time to first piece, and which backend is running (ExecuTorch on the phone, TypeScript on web). All of these are known in `src/llm/session.ts` and the engines already, so this is mostly UI. The speed test numbers would live here instead of in a debug alert.

## 5. Token view

A toggle that splits a message into its tokenizer pieces with alternating backgrounds and the piece IDs underneath. Shows why "unbelievable" is one piece and a rare name is five, and makes the 1,024-piece context limit concrete. Runs entirely on the TypeScript tokenizer, so it works for user messages as well as replies.

## 6. Logit lens (web first)

For one position, apply the final norm and the output embedding to the residual stream after every layer and show the top guess at each depth. Early layers guess common words; later layers converge on the answer. Needs per-layer activations, which the TypeScript engine can expose easily. The `.pte` would need a second exported program that returns them, so start on web.

## 7. Attention view (web first)

For a selected piece, show how strongly each attention head looks back at every earlier piece, as a heat map over the conversation. Pick a layer and head, or average them. Like the logit lens, the TypeScript engine can return the attention weights directly; the phone would need a separate export.

## 8. Before and after fine-tuning

Send the same message to the pretrained checkpoint and the fine-tuned one and show both replies side by side. The pretrained model continues text like a web page; the fine-tuned one answers like a chat bot. Shipping two 169M models doubles the download, so either ship this on web only, or use `tiny` checkpoints of both stages as a lightweight demo.
