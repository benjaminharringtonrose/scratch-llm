import { Asset } from 'expo-asset';
import weightsBin from '../../assets/weights.bin';
import { GPT, type StoryFile } from './model';
import story from './story.json';
import { installVocab, type VocabFile } from './tokenizer';
import vocab from './vocab.json';
import { paramsFromHalves } from './weightsBin';

let pending: Promise<GPT> | null = null;

async function load(): Promise<GPT> {
  const file = story as StoryFile;
  const [asset] = await Asset.loadAsync(weightsBin);
  const uri = asset?.localUri ?? asset?.uri;
  if (!uri) throw new Error('The weights file is missing.');
  const response = await fetch(uri);
  if (!response.ok) throw new Error(`Could not download the weights (${response.status}).`);
  const params = paramsFromHalves(file, new Uint16Array(await response.arrayBuffer()));
  installVocab(vocab as VocabFile);
  const model = new GPT(file.config, false, () => 0.5);
  model.load(params);
  return model;
}

export function loadModel(): Promise<GPT> {
  pending ??= load().catch((error: unknown) => {
    pending = null;
    throw error;
  });
  return pending;
}
