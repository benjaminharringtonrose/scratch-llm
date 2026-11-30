import type { ModelConfig } from './model';

/** What the chat screen talks to on web and native. */
export type Engine = {
  config: ModelConfig;
  paramCount: number;
  runtime: 'executorch' | 'typescript';
  /** Logits for the token after `ids`. Reuses the cached prefix, so a growing chat costs only the new tokens. */
  lastLogits(ids: number[]): Promise<Float32Array>;
};

export type EngineState = {
  engine: Engine | null;
  status: 'loading' | 'ready' | 'error';
  error: string | null;
};

/** Feeds tokens [start, start + tokens.length) into the model's cache and returns the last position's logits. */
export type CacheStep = (tokens: number[], start: number) => Promise<Float32Array>;

/**
 * Tracks which tokens a model's KV cache holds. Each call feeds only the part of `ids` after the
 * longest prefix already in the cache, in chunks of at most `maxChunk` tokens.
 */
export function cachedLastLogits(step: CacheStep, maxSeq: number, maxChunk: number): (ids: number[]) => Promise<Float32Array> {
  let cached: number[] = [];
  let queue = Promise.resolve();

  const run = async (ids: number[]): Promise<Float32Array> => {
    if (ids.length < 1 || ids.length > maxSeq) throw new Error(`sequence length ${ids.length}`);
    let shared = 0;
    const limit = Math.min(cached.length, ids.length - 1);
    while (shared < limit && cached[shared] === ids[shared]) shared++;
    cached = cached.slice(0, shared);
    let logits: Float32Array | null = null;
    for (let start = shared; start < ids.length; start += maxChunk) {
      const chunk = ids.slice(start, Math.min(ids.length, start + maxChunk));
      logits = await step(chunk, start);
      cached.push(...chunk);
    }
    return logits!;
  };

  // Calls touch one cache, so they run one at a time.
  return (ids) => {
    const result = queue.then(() => run(ids.slice()));
    queue = result.then(
      () => undefined,
      () => {
        cached = [];
      },
    );
    return result;
  };
}
