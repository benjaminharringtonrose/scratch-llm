/**
 * Inference-only Scratch for the web: the same math as trainer/model.py, in Float32 with a KV cache.
 * Weights are [out, in] row-major, as PyTorch stores nn.Linear.
 */

export type ModelConfig = {
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  dFf: number;
  maxSeq: number;
  ropeTheta: number;
  normEps: number;
};

/** src/llm/manifest.json, written by trainer/export.py. */
export type Manifest = {
  config: ModelConfig;
  paramCount: number;
  dtype: 'float16';
  /** [state_dict name, shape] in the order they appear in weights.bin. */
  weights: [string, number[]][];
  files: Record<string, { bytes: number; sha256: string }>;
  trained: Record<string, unknown>;
};

type Layer = {
  attentionNorm: Float32Array;
  wq: Float32Array;
  wk: Float32Array;
  wv: Float32Array;
  wo: Float32Array;
  ffnNorm: Float32Array;
  w1: Float32Array;
  w3: Float32Array;
  w2: Float32Array;
  keys: Float32Array;
  values: Float32Array;
};

/** y = W x for W [rows, cols]. */
function matvec(w: Float32Array, x: Float32Array, rows: number, cols: number, out: Float32Array): void {
  for (let r = 0; r < rows; r++) {
    let sum = 0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) sum += w[base + c] * x[c];
    out[r] = sum;
  }
}

function rmsNorm(x: Float32Array, weight: Float32Array, eps: number, out: Float32Array): void {
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
  const scale = 1 / Math.sqrt(sum / x.length + eps);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * scale * weight[i];
}

export class ScratchModel {
  readonly config: ModelConfig;
  private readonly embed: Float32Array;
  private readonly norm: Float32Array;
  private readonly layers: Layer[];
  private readonly cos: Float32Array;
  private readonly sin: Float32Array;

  constructor(config: ModelConfig, weights: Map<string, Float32Array>) {
    this.config = config;
    const get = (name: string) => {
      const tensor = weights.get(name);
      if (!tensor) throw new Error(`weights.bin has no ${name}`);
      return tensor;
    };
    const headDim = config.dModel / config.nHeads;
    const cacheSize = config.maxSeq * config.nKvHeads * headDim;
    this.embed = get('tok_embeddings.weight');
    this.norm = get('norm.weight');
    this.layers = Array.from({ length: config.nLayers }, (_, i) => ({
      attentionNorm: get(`layers.${i}.attention_norm.weight`),
      wq: get(`layers.${i}.attention.wq.weight`),
      wk: get(`layers.${i}.attention.wk.weight`),
      wv: get(`layers.${i}.attention.wv.weight`),
      wo: get(`layers.${i}.attention.wo.weight`),
      ffnNorm: get(`layers.${i}.ffn_norm.weight`),
      w1: get(`layers.${i}.feed_forward.w1.weight`),
      w3: get(`layers.${i}.feed_forward.w3.weight`),
      w2: get(`layers.${i}.feed_forward.w2.weight`),
      keys: new Float32Array(cacheSize),
      values: new Float32Array(cacheSize),
    }));
    const half = headDim / 2;
    this.cos = new Float32Array(config.maxSeq * headDim);
    this.sin = new Float32Array(config.maxSeq * headDim);
    for (let pos = 0; pos < config.maxSeq; pos++) {
      for (let i = 0; i < half; i++) {
        const angle = pos / Math.pow(config.ropeTheta, (2 * i) / headDim);
        for (const j of [i, i + half]) {
          this.cos[pos * headDim + j] = Math.cos(angle);
          this.sin[pos * headDim + j] = Math.sin(angle);
        }
      }
    }
  }

  /** Rotate-half rotary positions on each head of x, in place. */
  private rope(x: Float32Array, heads: number, pos: number): void {
    const headDim = this.config.dModel / this.config.nHeads;
    const half = headDim / 2;
    const base = pos * headDim;
    for (let h = 0; h < heads; h++) {
      const o = h * headDim;
      for (let i = 0; i < half; i++) {
        const a = x[o + i];
        const b = x[o + i + half];
        x[o + i] = a * this.cos[base + i] - b * this.sin[base + i];
        x[o + i + half] = b * this.cos[base + i + half] + a * this.sin[base + i + half];
      }
    }
  }

  /** Feeds tokens at positions start.. and returns the logits after the last one. */
  step(tokens: number[], start: number): Float32Array {
    const { dModel, nHeads, nKvHeads, dFf, vocabSize, normEps, maxSeq } = this.config;
    if (start + tokens.length > maxSeq) throw new Error(`position ${start + tokens.length} is over ${maxSeq}`);
    const headDim = dModel / nHeads;
    const kvWidth = nKvHeads * headDim;
    const group = nHeads / nKvHeads;
    const scale = 1 / Math.sqrt(headDim);
    const x = new Float32Array(dModel);
    const h = new Float32Array(dModel);
    const q = new Float32Array(dModel);
    const k = new Float32Array(kvWidth);
    const v = new Float32Array(kvWidth);
    const attended = new Float32Array(dModel);
    const projected = new Float32Array(dModel);
    const gate = new Float32Array(dFf);
    const up = new Float32Array(dFf);
    const scores = new Float32Array(maxSeq);

    for (let t = 0; t < tokens.length; t++) {
      const pos = start + t;
      x.set(this.embed.subarray(tokens[t] * dModel, (tokens[t] + 1) * dModel));
      for (const layer of this.layers) {
        rmsNorm(x, layer.attentionNorm, normEps, h);
        matvec(layer.wq, h, dModel, dModel, q);
        matvec(layer.wk, h, kvWidth, dModel, k);
        matvec(layer.wv, h, kvWidth, dModel, v);
        this.rope(q, nHeads, pos);
        this.rope(k, nKvHeads, pos);
        layer.keys.set(k, pos * kvWidth);
        layer.values.set(v, pos * kvWidth);
        for (let head = 0; head < nHeads; head++) {
          const kvOffset = Math.floor(head / group) * headDim;
          const qOffset = head * headDim;
          let max = -Infinity;
          for (let p = 0; p <= pos; p++) {
            let dot = 0;
            const keyBase = p * kvWidth + kvOffset;
            for (let d = 0; d < headDim; d++) dot += q[qOffset + d] * layer.keys[keyBase + d];
            scores[p] = dot * scale;
            if (scores[p] > max) max = scores[p];
          }
          let total = 0;
          for (let p = 0; p <= pos; p++) {
            scores[p] = Math.exp(scores[p] - max);
            total += scores[p];
          }
          attended.fill(0, qOffset, qOffset + headDim);
          for (let p = 0; p <= pos; p++) {
            const weight = scores[p] / total;
            const valueBase = p * kvWidth + kvOffset;
            for (let d = 0; d < headDim; d++) attended[qOffset + d] += weight * layer.values[valueBase + d];
          }
        }
        matvec(layer.wo, attended, dModel, dModel, projected);
        for (let i = 0; i < dModel; i++) x[i] += projected[i];

        rmsNorm(x, layer.ffnNorm, normEps, h);
        matvec(layer.w1, h, dFf, dModel, gate);
        matvec(layer.w3, h, dFf, dModel, up);
        for (let i = 0; i < dFf; i++) gate[i] = (gate[i] / (1 + Math.exp(-gate[i]))) * up[i];
        matvec(layer.w2, gate, dModel, dFf, projected);
        for (let i = 0; i < dModel; i++) x[i] += projected[i];
      }
    }
    rmsNorm(x, this.norm, normEps, h);
    const logits = new Float32Array(vocabSize);
    matvec(this.embed, h, vocabSize, dModel, logits);
    return logits;
  }
}

/** Splits float16 weights.bin into named Float32 tensors using the manifest layout. */
export function weightsFromHalves(manifest: Manifest, halves: Uint16Array): Map<string, Float32Array> {
  const expected = manifest.weights.reduce((sum, [, shape]) => sum + shape.reduce((a, b) => a * b, 1), 0);
  if (halves.length !== expected) throw new Error(`weights.bin has ${halves.length} values, expected ${expected}`);
  const table = new Float32Array(65536);
  for (let bits = 0; bits < 65536; bits++) table[bits] = halfToFloat(bits);
  const weights = new Map<string, Float32Array>();
  let offset = 0;
  for (const [name, shape] of manifest.weights) {
    const size = shape.reduce((a, b) => a * b, 1);
    const values = new Float32Array(size);
    for (let i = 0; i < size; i++) values[i] = table[halves[offset + i]];
    weights.set(name, values);
    offset += size;
  }
  return weights;
}

function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024);
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}
