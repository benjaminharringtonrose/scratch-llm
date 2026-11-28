import { useMemo } from 'react';
import { getModel } from './load';
import type { StoryEngineState } from './storyEngine';

export type { StoryEngine, StoryEngineState } from './storyEngine';

export function useStoryEngine(): StoryEngineState {
  const model = useMemo(() => getModel(), []);
  return useMemo(
    (): StoryEngineState => ({
      status: 'ready',
      error: null,
      engine: {
        config: model.config,
        paramCount: model.paramCount,
        runtime: 'javascript',
        lastLogits: (ids) => model.lastLogits(ids),
      },
    }),
    [model],
  );
}
