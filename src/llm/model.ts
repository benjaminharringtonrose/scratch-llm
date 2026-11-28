import { botTargetMask } from './tokenizer';
import {
  add,
  crossEntropy,
  embedding,
  fillNormal,
  gelu,
  layerNorm,
  matmul,
  permute,
  reshape,
  scale,
  sliceRows,
  sliceSeq,
  softmax,
  Tensor,
  transpose2,
} from './tensor';

export type ModelConfig = {
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  dFf: number;
  maxSeq: number;
};

export type WeightsFile = {
  version: 1 | 2;
  config: ModelConfig;
  vocab?: string[];
  params: Record<string, number[]>;
};

/** `src/llm/story.json`: the shape and parameter order of `assets/weights.bin`. */
export type StoryFile = {
  config: ModelConfig;
  paramCount: number;
  dtype?: 'float16';
  params?: [string, number][];
};

type Block = {
  ln1g: Tensor;
  ln1b: Tensor;
  wq: Tensor;
  bq: Tensor;
  wk: Tensor;
  bk: Tensor;
  wv: Tensor;
  bv: Tensor;
  wo: Tensor;
  bo: Tensor;
  ln2g: Tensor;
  ln2b: Tensor;
  w1: Tensor;
  b1: Tensor;
  w2: Tensor;
  b2: Tensor;
};

const masks = new Map<number, Tensor>();

function causalMask(length: number): Tensor {
  const cached = masks.get(length);
  if (cached) return cached;
  const data = new Float64Array(length * length);
  for (let row = 0; row < length; row++) {
    for (let col = row + 1; col < length; col++) data[row * length + col] = -1e9;
  }
  const tensor = new Tensor(data, [length, length], false);
  masks.set(length, tensor);
  return tensor;
}

function linear(x: Tensor, weight: Tensor, bias: Tensor): Tensor {
  const input = weight.shape[0];
  const output = weight.shape[1];
  const lead = x.shape.slice(0, -1);
  const rows = x.data.length / input;
  const flat = matmul(reshape(x, [rows, input]), weight);
  return reshape(add(flat, bias), [...lead, output]);
}

function splitHeads(x: Tensor, batch: number, time: number, heads: number, headDim: number): Tensor {
  return permute(reshape(x, [batch, time, heads, headDim]), [0, 2, 1, 3]);
}

function mergeHeads(x: Tensor, batch: number, time: number, heads: number, headDim: number): Tensor {
  return reshape(permute(x, [0, 2, 1, 3]), [batch, time, heads * headDim]);
}

function attention(q: Tensor, k: Tensor, v: Tensor): Tensor {
  const headDim = q.shape[q.shape.length - 1];
  const time = q.shape[q.shape.length - 2];
  const scores = scale(matmul(q, transpose2(k)), 1 / Math.sqrt(headDim));
  return matmul(softmax(add(scores, causalMask(time))), v);
}

/**
 * Decoder-only transformer with tied token embeddings.
 * Training uses the autograd graph. Inference turns grads off.
 */
export class GPT {
  readonly config: ModelConfig;
  readonly params: Tensor[] = [];
  readonly named: Record<string, Tensor> = {};
  readonly blocks: Block[] = [];
  readonly tok: Tensor;
  readonly pos: Tensor;
  readonly lnFg: Tensor;
  readonly lnFb: Tensor;

  constructor(
    config: ModelConfig,
    readonly trainable = false,
    private rand: () => number = Math.random,
  ) {
    if (config.dModel % config.nHeads !== 0) throw new Error('dModel must divide into nHeads');
    this.config = config;
    this.tok = this.param('tok', [config.vocabSize, config.dModel], 'normal');
    this.pos = this.param('pos', [config.maxSeq, config.dModel], 'normal');
    for (let layer = 0; layer < config.nLayers; layer++) {
      const name = `L${layer}`;
      this.blocks.push({
        ln1g: this.param(`${name}_ln1_g`, [config.dModel], 'one'),
        ln1b: this.param(`${name}_ln1_b`, [config.dModel], 'zero'),
        wq: this.param(`${name}_wq`, [config.dModel, config.dModel], 'normal'),
        bq: this.param(`${name}_bq`, [config.dModel], 'zero'),
        wk: this.param(`${name}_wk`, [config.dModel, config.dModel], 'normal'),
        bk: this.param(`${name}_bk`, [config.dModel], 'zero'),
        wv: this.param(`${name}_wv`, [config.dModel, config.dModel], 'normal'),
        bv: this.param(`${name}_bv`, [config.dModel], 'zero'),
        wo: this.param(`${name}_wo`, [config.dModel, config.dModel], 'resid'),
        bo: this.param(`${name}_bo`, [config.dModel], 'zero'),
        ln2g: this.param(`${name}_ln2_g`, [config.dModel], 'one'),
        ln2b: this.param(`${name}_ln2_b`, [config.dModel], 'zero'),
        w1: this.param(`${name}_w1`, [config.dModel, config.dFf], 'normal'),
        b1: this.param(`${name}_b1`, [config.dFf], 'zero'),
        w2: this.param(`${name}_w2`, [config.dFf, config.dModel], 'resid'),
        b2: this.param(`${name}_b2`, [config.dModel], 'zero'),
      });
    }
    this.lnFg = this.param('ln_f_g', [config.dModel], 'one');
    this.lnFb = this.param('ln_f_b', [config.dModel], 'zero');
  }

  get paramCount(): number {
    return this.params.reduce((sum, param) => sum + param.data.length, 0);
  }

  zeroGrad(): void {
    for (const param of this.params) {
      if (param.grad) param.grad.fill(0);
      else param.grad = new Float64Array(param.data.length);
    }
  }

  forwardHidden(ids: number[]): Tensor {
    const time = ids.length;
    if (time < 1 || time > this.config.maxSeq) throw new Error(`sequence length ${time}`);
    const tokens = Int32Array.from(ids);
    let hidden = add(embedding(this.tok, tokens, [1, time]), sliceRows(this.pos, time));
    const heads = this.config.nHeads;
    const headDim = this.config.dModel / heads;
    for (const block of this.blocks) {
      const normed = layerNorm(hidden, block.ln1g, block.ln1b);
      const q = splitHeads(linear(normed, block.wq, block.bq), 1, time, heads, headDim);
      const k = splitHeads(linear(normed, block.wk, block.bk), 1, time, heads, headDim);
      const v = splitHeads(linear(normed, block.wv, block.bv), 1, time, heads, headDim);
      const mixed = mergeHeads(attention(q, k, v), 1, time, heads, headDim);
      hidden = add(hidden, linear(mixed, block.wo, block.bo));
      const mid = layerNorm(hidden, block.ln2g, block.ln2b);
      hidden = add(hidden, linear(gelu(linear(mid, block.w1, block.b1)), block.w2, block.b2));
    }
    return layerNorm(hidden, this.lnFg, this.lnFb);
  }

  forwardLogits(ids: number[]): Tensor {
    const hidden = this.forwardHidden(ids);
    const flat = reshape(hidden, [ids.length, this.config.dModel]);
    return reshape(matmul(flat, transpose2(this.tok)), [1, ids.length, this.config.vocabSize]);
  }

  lossOn(ids: number[]): Tensor {
    if (ids.length < 2) throw new Error('sequence too short');
    const logits = this.forwardLogits(ids);
    const time = ids.length;
    const flat = reshape(sliceSeq(logits, 0, time - 1), [time - 1, this.config.vocabSize]);
    const targets = Int32Array.from(ids.slice(1));
    return crossEntropy(flat, targets, botTargetMask(ids));
  }

  lastLogits(ids: number[]): Float64Array {
    const hidden = this.forwardHidden(ids);
    const width = this.config.dModel;
    const start = (ids.length - 1) * width;
    const last = new Tensor(hidden.data.slice(start, start + width), [1, width], false);
    return matmul(last, transpose2(this.tok)).data.slice();
  }

  toJSON(): WeightsFile {
    const params: Record<string, number[]> = {};
    for (const [name, value] of Object.entries(this.named)) params[name] = Array.from(value.data);
    return { version: 1, config: this.config, params };
  }

  load(params: Record<string, ArrayLike<number>>): void {
    for (const [name, tensor] of Object.entries(this.named)) {
      const values = params[name];
      if (!values) throw new Error(`missing weights for ${name}`);
      if (values.length !== tensor.data.length) throw new Error(`bad size for ${name}`);
      tensor.data.set(values);
    }
  }

  static fromJSON(file: WeightsFile, trainable = false): GPT {
    if (file.version !== 1 && file.version !== 2) throw new Error('unsupported weights version');
    const model = new GPT(file.config, trainable, () => 0.5);
    model.load(file.params);
    return model;
  }

  private param(name: string, shape: number[], init: 'normal' | 'resid' | 'zero' | 'one'): Tensor {
    const size = shape.reduce((product, dim) => product * dim, 1);
    const data = new Float64Array(size);
    if (init === 'one') data.fill(1);
    else if (init === 'normal' || init === 'resid') {
      const std = init === 'resid' ? 0.02 / Math.sqrt(2 * this.config.nLayers) : 0.02;
      fillNormal(data, std, this.rand);
    }
    const tensor = new Tensor(data, shape, this.trainable);
    this.named[name] = tensor;
    this.params.push(tensor);
    return tensor;
  }
}
