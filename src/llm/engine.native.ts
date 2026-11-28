import { useEffect, useState } from 'react';
import { Asset } from 'expo-asset';
import { loadModel, tensor, wrapAsync, type Tensor } from 'react-native-executorch';
import scratchPte from '../../assets/scratch.pte';
import story from './story.json';
import vocab from './vocab.json';
import type { ModelConfig } from './model';
import type { StoryEngineState } from './storyEngine';
import { installVocab, type VocabFile } from './tokenizer';

export type { StoryEngine, StoryEngineState } from './storyEngine';

const config = story.config as ModelConfig;
const paramCount = story.paramCount;

function filesystemPath(uri: string): string {
  const path = uri.startsWith('file://') ? uri.slice('file://'.length) : uri;
  return decodeURI(path);
}

export function useStoryEngine(): StoryEngineState {
  const [state, setState] = useState<StoryEngineState>({
    engine: null,
    status: 'loading',
    error: null,
  });

  useEffect(() => {
    let disposed = false;
    const resources: Tensor[] = [];
    let releaseModel = () => {};

    const release = () => {
      for (const resource of resources) {
        try {
          resource.dispose();
        } catch {
          // A second teardown can run after the model has already been released.
        }
      }
      resources.length = 0;
      try {
        releaseModel();
      } catch {
        // The model dispose is idempotent from the caller's side.
      }
      releaseModel = () => {};
    };

    (async () => {
      try {
        installVocab(vocab as VocabFile);
        const [asset] = await Asset.loadAsync(scratchPte);
        const uri = asset?.localUri;
        if (!uri) throw new Error('The model file is not on this device yet.');
        const model = await wrapAsync(loadModel)(filesystemPath(uri));
        releaseModel = () => model.dispose();
        const tokens = tensor('int64', [1, config.maxSeq]);
        const index = tensor('int64', [1]);
        const logits = tensor('float32', [config.vocabSize]);
        resources.push(tokens, index, logits);

        const score = (ids: number[]): Float32Array => {
          'worklet';
          if (ids.length < 1 || ids.length > config.maxSeq) throw new Error(`sequence length ${ids.length}`);
          // Fresh buffers every call. The worklet runtime caches a returned
          // typed array, so handing back the same logits buffer makes the next
          // token fail when that copy is reused.
          const tokenBuffer = new BigInt64Array(config.maxSeq);
          for (let i = 0; i < ids.length; i++) tokenBuffer[i] = BigInt(ids[i]!);
          tokens.setData(tokenBuffer);
          index.setData(new BigInt64Array([BigInt(ids.length - 1)]));
          model.execute('forward', [tokens, index], [logits]);
          return logits.getData(new Float32Array(config.vocabSize));
        };
        const run = wrapAsync(score);
        if (disposed) {
          release();
          return;
        }
        setState({
          status: 'ready',
          error: null,
          engine: {
            config,
            paramCount,
            runtime: 'executorch',
            // The worklet runtime freezes arrays it is given, so keep the
            // generator's own copy free for the next token.
            lastLogits: (ids) => run(ids.slice()),
          },
        });
      } catch (error) {
        release();
        if (disposed) return;
        setState({
          engine: null,
          status: 'error',
          error: error instanceof Error ? error.message : 'The model failed to load.',
        });
      }
    })();

    return () => {
      disposed = true;
      release();
    };
  }, []);

  return state;
}
