import { useEffect, useState } from 'react';
import { Platform } from 'react-native';
import { Directory, File, Paths } from 'expo-file-system';
import { loadModel, tensor, wrapAsync } from 'react-native-executorch';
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

/**
 * scratch.pte is a native resource (plugins/withModelFile.js). iOS reads it from the app bundle;
 * Android keeps it inside the APK, so it is copied out once per model version.
 */
function modelFile(): File {
  const bundled = new File(Paths.bundle, 'scratch.pte');
  if (Platform.OS === 'ios') {
    const expected = manifest.files['scratch.pte'].bytes;
    if (bundled.exists && bundled.size !== expected) {
      throw new Error(`The bundled scratch.pte is ${bundled.size} bytes but manifest.json expects ${expected}. Run npm run model:pull, then rebuild.`);
    }
    return bundled;
  }
  const dir = new Directory(Paths.document, 'model');
  const local = new File(dir, `scratch-${manifest.files['scratch.pte'].sha256.slice(0, 12)}.pte`);
  if (local.exists && local.size === manifest.files['scratch.pte'].bytes) return local;
  if (dir.exists) dir.delete();
  dir.create();
  bundled.copy(local);
  return local;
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
        const file = modelFile();
        if (!file.exists) throw new Error('scratch.pte is not in this build. Run npm run model:export, then rebuild.');
        const model = await wrapAsync(loadModel)(filesystemPath(file.uri));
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
