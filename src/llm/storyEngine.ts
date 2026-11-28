import type { ModelConfig } from './model';

export type StoryEngine = {
  config: ModelConfig;
  paramCount: number;
  runtime: 'javascript' | 'executorch';
  lastLogits(ids: number[]): ArrayLike<number> | Promise<ArrayLike<number>>;
};

export type StoryEngineState = {
  engine: StoryEngine | null;
  status: 'loading' | 'ready' | 'error';
  error: string | null;
};
