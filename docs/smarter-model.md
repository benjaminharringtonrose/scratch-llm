# Making Scratch smarter

Written Nov 28, 2026, after the first cloud run. An RTX 4090 on Runpod trains the current model about 30 times faster than the Mac: a full run takes about 9 minutes and costs about $0.30 (`npm run cloud:train`, see `docs/cloud-training.md`). Training time is no longer the limit. This doc is about what to do with that.

`docs/model-improvements.md` (round 2) covers phone speed, app features, and smaller training fixes. Several of its items are prerequisites here and are referenced by number.

## Where the model is today

The app ships `trainer/checkpoints/cloud/finetuned.pt`: 17.4M parameters (`dModel` 384, 8 layers, 8 heads), BPE vocabulary of 8192 lowercase tokens, a 192-token context, about 196M training tokens, then a 3,468-step conversation fine-tune.

| Validation loss | After main run | After fine-tune |
| --- | --- | --- |
| stories | 1.615 | 1.830 (+0.215) |
| continue | 1.860 | 2.063 (+0.203) |
| chat | 2.694 | 2.520 (−0.174) |
| assistant | 2.760 | 2.422 (−0.338) |
| qa | 3.576 | 3.412 (−0.164) |
| wiki | 3.344 | 3.236 (−0.108) |

Greedy replies from the fine-tuned checkpoint:

| Prompt | Reply |
| --- | --- |
| hello | hello! how can i help you today? |
| how are you? | i'm doing well, thanks for asking! |
| what is your name? | i am a small language model and love to create my own songs. (500 steps earlier: "my name is [user 1's].") |
| tell me a joke | once upon a time, there was a little girl named lily... |
| what is the sun? | it's a beautiful day outside. |

What this says:

- **It is a story model that learned to chat.** Stories and story continuations are 88% of the 204M training tokens (`trainer/data/info.json`). Chat sources are 9%, wiki 3%, Q&A 0.1%. Anything it doesn't recognize turns into a TinyStories story.
- **It has almost no knowledge.** Wiki and Q&A are the highest losses. Small models can store roughly 2 bits of facts per parameter in the best case (Allen-Zhu and Li, "Physics of Language Models 3.3"). At 17M parameters that is a few megabytes of facts, and most of its capacity goes to stories.
- **Some training data is dirty.** "[user 1's]" is a placeholder from the persona-chat style sources, learned as if it were a name.
- **The fine-tune helped chat by forgetting stories.** Story loss rose as much as chat loss fell, because the fine-tune saw no story data at all.
- **Pretraining text only teaches through bot replies.** `reply_targets` in `train.py` supervises bot turns only. That's right for chat, but stories and wiki articles are also wrapped as bot replies, so prompt tokens give no training signal.

## What a cloud GPU makes cheap

Measured on the RTX 4090: about 380k tokens/s for the 17.4M model at batch 32. Training cost per token grows roughly with parameter count, so for larger models:

| Model | Shape | 4090 speed (estimate) | 1B tokens on a 4090 |
| --- | --- | --- | --- |
| Today | 17.4M, `dModel` 384, 8 layers | 380k tok/s (measured) | about 45 min, about $0.65 |
| Medium | about 42M, `dModel` 512, 12 layers | about 150k tok/s | about 2 hours, about $1.80 |
| Large | about 92M, `dModel` 768, 12 layers | about 65k tok/s | about 4.5 hours, about $4 |

The estimates scale the measured speed by parameter count; measure with the smoke test before a long run. An H100 is likely 2 to 4 times faster than a 4090 at several times the hourly price; check the Runpod console for current prices. Every experiment at the current size costs cents, so the bottleneck becomes knowing whether a change helped (section 1) and having enough good data (section 2).

The phone sets the real limit on model size, not training. Today the iPhone takes about 26 ms per token at 17.4M parameters, because it recomputes all 192 positions for every token (round 2, item 1). The `.pte` is 70 MB in float32, and GitHub rejects files over 100 MB (round 2, item 2). Section 4 covers what has to change before a larger model can ship.

## 1. Measure what "smarter" means (do first)

Validation loss stops being comparable once the data mix or tokenizer changes, and both are about to change. Before changing them, add measurements that stay fixed.

- **A fixed evaluation set** (round 2, item 11): about 100 prompts in `trainer/eval.py`, grouped as greetings, identity, feelings, jokes, simple facts with known answers, story requests, follow-up turns, and instructions ("answer in one sentence"). Generate with the app's sampling settings and save every reply to `trainer/evals/<run>.json` so runs can be compared side by side.
- **Automatic checks** on those replies: identity answers mention "scratch", fact prompts contain the expected word, replies end in punctuation, repeated 3-gram rate, reply length, and how often a non-story prompt starts with "once upon a time".
- **A judge model.** Ask a large hosted model to score each reply 1 to 5 for relevance and correctness against a short rubric, and report the average per group. It is the only automatic measure that tracks "does this answer make sense". Costs well under a dollar per evaluation.
- **Loss per byte on fixed text.** Keep a held-out file of conversations and wiki text that never changes, and report loss divided by its UTF-8 byte count. Unlike validation loss per token, this stays comparable across tokenizers.

`cloud-train.sh` should run the evaluation at the end of every run and copy the results back with the checkpoints.

## 2. Better data (the biggest lever)

With training this cheap, data quality and mix matter far more than anything else in this doc. TinyStories made a 17M model fluent; the same kind of targeted data can teach it to chat and know things.

### 2a. Clean what we have

- Drop or rewrite turns with placeholders (`[user 1]`, `_comma_`, `<name>` style tokens), turns that are only names, and conversations that mention an assistant name other than Scratch.
- Strip TinyStories-style openings from chat replies so "once upon a time" only follows a story request.
- Count how many rows each filter removes in `info.json`.

### 2b. Change the mix

Today stories are 88% of tokens. A better target for a chat model is roughly: 35% educational and general text, 30% chat and instruction data, 25% stories, 10% facts and Q&A. Candidate sources, all on Hugging Face (check each license before use):

| Source | What it adds |
| --- | --- |
| `HuggingFaceTB/smoltalk` (full set, not only `smol-smoltalk`) | About a million assistant conversations, built for small models |
| `HuggingFaceTB/cosmopedia` and the Cosmopedia v2 part of `HuggingFaceTB/smollm-corpus` | Synthetic textbook, how-to, and children's-explanation text; simple vocabulary with real facts |
| `HuggingFaceFW/fineweb-edu` (the `sample-10BT` subset is plenty) | High-quality web text filtered for educational value |
| All of Simple English Wikipedia (raise `WIKI` to about 240k) | Twice today's factual text |
| The full TinyStories set | Keeps story quality while other sources grow |

1 to 2 billion tokens is a reasonable first target. That is 5 to 10 times today's data, and several runs' worth at the medium size.

### 2c. Write data for exactly what Scratch should do

The fastest way to fix specific behavior is synthetic data from a large hosted model, which is how TinyStories and SmolTalk were made. Generate tens of thousands of short conversations in Scratch's voice:

- identity questions in many phrasings, with consistent answers (replaces the 16 fixed exchanges in `IDENTITY`)
- jokes, riddles, and "say something funny"
- short, correct answers to the kind of fact questions a child asks ("what is the sun?", "why is the sky blue?")
- follow-ups that refer to the previous turn
- refusing to make things up ("I'm not sure, I'm a very small model")

A few hundred thousand conversations is likely tens of dollars of API usage. Check the provider's terms on training models with its outputs. Keep the generation prompts in the repo so the data can be rebuilt.

### 2d. Build data on the pod

At 1 to 2 billion tokens, `trainer/data/` would be several gigabytes, and tokenizing it on the Mac would be slow. Add a `--prepare` option to `cloud-train.sh` that runs `prepare.py` on the pod (it has 128 CPU cores) and only downloads `tokenizer.json` and `info.json` back. The tokenizer still has to be trained once and kept fixed for a series of runs, so checkpoints stay compatible.

## 3. A better training recipe

### 3a. Two stages: pretrain on everything, then teach chat

1. **Pretraining:** general text with loss on every token (not only bot replies), so stories, textbooks, and articles all teach. This is most of the tokens.
2. **Chat fine-tuning:** conversations with loss on bot replies only (today's `reply_targets`). Mix in 10 to 20% pretraining rows so it doesn't forget, which fixes the +0.215 story loss seen above. `finetune.py` already has the structure; it needs the replay mix.
3. **Optional preference step** later: generate two replies per prompt, have the judge model pick the better one, and train with DPO. It mostly reduces rambling and off-topic replies. Only worth it once section 1 can show the difference.

### 3b. Train longer than "compute optimal"

The Chinchilla rule of about 20 tokens per parameter minimizes training cost, not model quality at a fixed size. Small models that must run on a phone keep improving far past it; SmolLM2-135M saw trillions of tokens. Today's run is about 11 tokens per parameter. 50 to 100 tokens per parameter (1 to 2 billion tokens at 17M) is a cheap first step, and keeps the phone model the same size.

### 3c. Cheap training improvements

- **Warmup-stable-decay schedule** instead of cosine: a long constant learning rate, then a short decay. Runs can be extended without restarting. The decay phase can also put the best data last ("annealing"), a common trick for small models.
- **Learning rate and batch sweeps** (round 2, item 12): each 3,000-step sweep now takes about a minute on the pod. Larger batches (128 to 256) use the GPU better but need their own learning rate.
- **Document masking and per-document positions** (round 2, item 5), and **packing by document weight** (round 2, item 8). Both matter more as the mix gets more varied.
- **Optional: the Muon optimizer** for weight matrices, which the nanoGPT speedrun community reports reaches the same loss in noticeably fewer tokens. Try it as one experiment, judged by section 1.

## 4. A bigger model

Do sections 1 to 3 at the current size first. They're cheap to iterate on, and they'll show how much is left that only more parameters can fix.

### 4a. Modernize the architecture

These are standard in current small models and each is a modest gain. Every change has to be mirrored in `src/llm/model.ts` (web) and the export. `npm run check:forward` and `check:weights` catch mismatches.

- **Rotary position embeddings (RoPE)** in place of the learned position table: generalizes better and makes a longer context cheap.
- **RMSNorm and SwiGLU** in place of LayerNorm and GELU, and no bias terms.
- Keep tied input and output embeddings (already done; it saves 3.1M parameters today).

### 4b. A longer context

192 tokens is about three short turns. 512 tokens would let it remember a real conversation and makes retrieval possible (4d). Training cost grows modestly; the phone needs a KV cache first.

### 4c. What has to change in the app first

| Blocker | Why | Fix |
| --- | --- | --- |
| Phone speed | Cost per token grows with parameters times positions; today every token recomputes all 192 positions | Length buckets, then a KV cache (round 2, item 1). With a cache, a 42M model should be faster per token than today's model is now |
| File size | 42M params is 168 MB in float32, 92M is 368 MB. GitHub rejects files over 100 MB | Float16 or int8 `.pte` (round 2, item 2). Above about 50M parameters, download the model on first launch (for example from a GitHub release or Hugging Face) instead of keeping it in git; that changes the "keep `scratch.pte` in git" rule |
| Web | The TypeScript runtime uses `Float64Array` and recomputes every position; 92M parameters would need about 740 MB | `Float32Array` and a KV cache (round 2, item 3), or keep shipping a small model on web |
| Tokenizer | 8192 lowercase tokens is right for 17M; a larger model benefits from more | 16k vocabulary, possibly cased. Changes `vocab.json` and the TypeScript tokenizer (`check:tokenizer`) |

### 4d. Facts: retrieval instead of memorization

Even at 92M parameters the model can't memorize much of an encyclopedia. The standard answer is to look facts up: ship a compact index of Simple Wikipedia leads (keyword search on the device), put the best match into the prompt, and train with examples that answer from a provided passage. It needs the 512-token context, and section 2c can generate the training examples.

## Suggested order

| Step | What | Rough cost |
| --- | --- | --- |
| 1 | Evaluation set, judge, loss per byte (section 1) | A day of work; under $1 per evaluation |
| 2 | Clean the data, add the synthetic Scratch conversations, fix the fine-tune replay (2a, 2c, 3a) | Tens of dollars of API usage; $0.30 per run |
| 3 | New mix with 1 to 2B tokens, data built on the pod, two-stage training, schedule and sweeps (2b, 2d, 3a to 3c) | A few dollars of GPU |
| 4 | Phone speed and file size: length buckets, KV cache, float16 `.pte` (round 2, items 1 and 2) | App work, no GPU |
| 5 | Medium model, about 42M, with RoPE, RMSNorm, SwiGLU, and a 512-token context (4a, 4b) | About $2 to $5 per run |
| 6 | Retrieval for facts (4d), then the large model if the evaluation set says size is still the limit | |

Steps 1 to 3 keep the current size, so every result ships to the phone as it is today.
