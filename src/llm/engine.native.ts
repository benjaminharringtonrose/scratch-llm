import { useEffect, useState } from 'react';
import { Asset } from 'expo-asset';
import { loadModel, tensor, wrapAsync } from 'react-native-executorch';
import scratchPte from '../../assets/scratch.pte';
import manifestJson from './manifest.json';
import type { Manifest } from './model';
import { cachedLastLogits, type EngineState } from './session';
import { installVocab, type VocabFile } from './tokenizer';
import vocab from './vocab.json';

export type { Engine, EngineState } from './session';

const manifest = manifestJson as unknown as Manifest;
const { config } = manifest;
// The program's token dimension stops one short of the context; see trainer/export.py.
const MAX_CHUNK = config.maxSeq - 1;

function filesystemPath(uri: string): string {
  const path = uri.startsWith('file://') ? uri.slice('file://'.length) : uri;
  return decodeURI(path);
}

export function useEngine(): EngineState {
  const [state, setState] = useState<EngineState>({ engine: null, status: 'loading', error: null });

  useEffect(() => {
    let disposed = false;
    let releaseModel = () => {};

    const release = () => {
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

        const step = (ids: number[], start: number): Float32Array => {
          'worklet';
          const tokens = tensor('int64', [1, ids.length], BigInt64Array.from(ids, (id) => BigInt(id)));
          const position = tensor('int64', [1], BigInt64Array.of(BigInt(start)));
          const logits = tensor('float32', [1, config.vocabSize]);
          try {
            model.execute('forward', [tokens, position], [logits]);
            // A fresh array every call: the worklet runtime caches a returned typed array.
            return logits.getData(new Float32Array(config.vocabSize));
          } finally {
            tokens.dispose();
            position.dispose();
            logits.dispose();
          }
        };
        const runStep = wrapAsync(step);
        if (disposed) {
          release();
          return;
        }
        setState({
          status: 'ready',
          error: null,
          engine: {
            config,
            paramCount: manifest.paramCount,
            runtime: 'executorch',
            // The worklet runtime freezes arrays it is given, so each call gets its own copy.
            lastLogits: cachedLastLogits((ids, start) => runStep(ids.slice(), start), config.maxSeq, MAX_CHUNK),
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
