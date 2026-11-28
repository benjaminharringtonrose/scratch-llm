import { useEffect, useState } from 'react';
import { loadModel } from './load';
import type { StoryEngineState } from './storyEngine';

export type { StoryEngine, StoryEngineState } from './storyEngine';

export function useStoryEngine(): StoryEngineState {
  const [state, setState] = useState<StoryEngineState>({ engine: null, status: 'loading', error: null });

  useEffect(() => {
    let disposed = false;
    loadModel().then(
      (model) => {
        if (disposed) return;
        setState({
          status: 'ready',
          error: null,
          engine: {
            config: model.config,
            paramCount: model.paramCount,
            runtime: 'javascript',
            lastLogits: (ids) => model.lastLogits(ids),
          },
        });
      },
      (error: unknown) => {
        if (disposed) return;
        setState({
          engine: null,
          status: 'error',
          error: error instanceof Error ? error.message : 'The model failed to load.',
        });
      },
    );
    return () => {
      disposed = true;
    };
  }, []);

  return state;
}
