import { useEffect, useState } from 'react';
import { Asset } from 'expo-asset';
import weightsBin from '../../assets/weights.bin';
import manifestJson from './manifest.json';
import { ScratchModel, weightsFromHalves, type Manifest } from './model';
import { cachedLastLogits, type Engine, type EngineState } from './session';
import { installVocab, type VocabFile } from './tokenizer';
import vocab from './vocab.json';

export type { Engine, EngineState } from './session';

const manifest = manifestJson as unknown as Manifest;
let pending: Promise<Engine> | null = null;

async function load(): Promise<Engine> {
  const [asset] = await Asset.loadAsync(weightsBin);
  const uri = asset?.localUri ?? asset?.uri;
  if (!uri) throw new Error('The weights file is missing. Run npm run model:pull.');
  const response = await fetch(uri);
  if (!response.ok) throw new Error(`Could not download the weights (${response.status}).`);
  const model = new ScratchModel(manifest.config, weightsFromHalves(manifest, new Uint16Array(await response.arrayBuffer())));
  installVocab(vocab as VocabFile);
  const step = async (tokens: number[], start: number) => {
    // Lets the page paint between tokens; the model runs on the main thread.
    await new Promise((resolve) => setTimeout(resolve, 0));
    return model.step(tokens, start);
  };
  return {
    config: manifest.config,
    paramCount: manifest.paramCount,
    runtime: 'typescript',
    lastLogits: cachedLastLogits(step, manifest.config.maxSeq, 1),
  };
}

function loadEngine(): Promise<Engine> {
  pending ??= load().catch((error: unknown) => {
    pending = null;
    throw error;
  });
  return pending;
}

export function useEngine(): EngineState {
  const [state, setState] = useState<EngineState>({ engine: null, status: 'loading', error: null });

  useEffect(() => {
    let disposed = false;
    loadEngine().then(
      (engine) => {
        if (!disposed) setState({ status: 'ready', error: null, engine });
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
