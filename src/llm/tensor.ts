/** Minimal reverse-mode autodiff on dense numeric tensors. */

export class Tensor {
  data: Float64Array;
  shape: number[];
  grad: Float64Array | null = null;
  requiresGrad: boolean;
  _backward: () => void = () => {};
  _prev: Tensor[] = [];

  constructor(data: Float64Array, shape: number[], requiresGrad = false) {
    const size = shape.reduce((product, dim) => product * dim, 1);
    if (data.length !== size) {
      throw new Error(`tensor length ${data.length} != shape ${shape.join('x')}`);
    }
    this.data = data;
    this.shape = shape;
    this.requiresGrad = requiresGrad;
  }

  backward(): void {
    const topo: Tensor[] = [];
    const seen = new Set<Tensor>();
    const visit = (tensor: Tensor) => {
      if (seen.has(tensor)) return;
      seen.add(tensor);
      for (const parent of tensor._prev) visit(parent);
      topo.push(tensor);
    };
    visit(this);
    this.grad = new Float64Array(this.data.length);
    this.grad.fill(1);
    for (let i = topo.length - 1; i >= 0; i--) topo[i]._backward();
  }
}

export function tensorFrom(values: number[], shape: number[], requiresGrad = false): Tensor {
  return new Tensor(Float64Array.from(values), shape, requiresGrad);
}

export function fillNormal(out: Float64Array, std: number, rand: () => number = Math.random): void {
  for (let i = 0; i < out.length; i += 2) {
    const u1 = Math.max(rand(), 1e-12);
    const u2 = rand();
    const radius = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    out[i] = std * radius * Math.cos(theta);
    if (i + 1 < out.length) out[i + 1] = std * radius * Math.sin(theta);
  }
}

export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function ensureGrad(tensor: Tensor): void {
  if (!tensor.grad || tensor.grad.length !== tensor.data.length) {
    tensor.grad = new Float64Array(tensor.data.length);
  }
}

function sameShape(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function isSuffixShape(full: number[], part: number[]): boolean {
  if (part.length > full.length) return false;
  for (let i = 0; i < part.length; i++) {
    if (full[full.length - part.length + i] !== part[i]) return false;
  }
  return true;
}

function wire(out: Tensor, inputs: Tensor[], backward: () => void): Tensor {
  if (!out.requiresGrad) return out;
  out._prev = inputs.filter((input) => input.requiresGrad);
  out._backward = backward;
  return out;
}

export function add(a: Tensor, b: Tensor): Tensor {
  if (sameShape(a.shape, b.shape)) return addSame(a, b);
  if (isSuffixShape(a.shape, b.shape)) return addBroadcast(a, b);
  if (isSuffixShape(b.shape, a.shape)) return addBroadcast(b, a);
  throw new Error(`cannot add ${a.shape.join('x')} + ${b.shape.join('x')}`);
}

function addSame(a: Tensor, b: Tensor): Tensor {
  const outData = new Float64Array(a.data.length);
  for (let i = 0; i < a.data.length; i++) outData[i] = a.data[i] + b.data[i];
  const out = new Tensor(outData, a.shape.slice(), a.requiresGrad || b.requiresGrad);
  return wire(out, [a, b], () => {
    const grad = out.grad!;
    if (a.requiresGrad) {
      ensureGrad(a);
      for (let i = 0; i < grad.length; i++) a.grad![i] += grad[i];
    }
    if (b.requiresGrad) {
      ensureGrad(b);
      for (let i = 0; i < grad.length; i++) b.grad![i] += grad[i];
    }
  });
}

/** `part` is a trailing slice of `full`'s shape and is repeated across the leading dims. */
function addBroadcast(full: Tensor, part: Tensor): Tensor {
  const inner = part.data.length;
  const outer = full.data.length / inner;
  const outData = new Float64Array(full.data.length);
  for (let o = 0; o < outer; o++) {
    const base = o * inner;
    for (let i = 0; i < inner; i++) outData[base + i] = full.data[base + i] + part.data[i];
  }
  const out = new Tensor(outData, full.shape.slice(), full.requiresGrad || part.requiresGrad);
  return wire(out, [full, part], () => {
    const grad = out.grad!;
    if (full.requiresGrad) {
      ensureGrad(full);
      for (let i = 0; i < grad.length; i++) full.grad![i] += grad[i];
    }
    if (part.requiresGrad) {
      ensureGrad(part);
      for (let i = 0; i < inner; i++) {
        let sum = 0;
        for (let o = 0; o < outer; o++) sum += grad[o * inner + i];
        part.grad![i] += sum;
      }
    }
  });
}

export function sumAll(a: Tensor): Tensor {
  let total = 0;
  for (let i = 0; i < a.data.length; i++) total += a.data[i];
  const out = new Tensor(Float64Array.of(total), [], a.requiresGrad);
  return wire(out, [a], () => {
    ensureGrad(a);
    const upstream = out.grad![0];
    for (let i = 0; i < a.data.length; i++) a.grad![i] += upstream;
  });
}

export function scale(a: Tensor, factor: number): Tensor {
  const outData = new Float64Array(a.data.length);
  for (let i = 0; i < a.data.length; i++) outData[i] = a.data[i] * factor;
  const out = new Tensor(outData, a.shape.slice(), a.requiresGrad);
  return wire(out, [a], () => {
    ensureGrad(a);
    const grad = out.grad!;
    for (let i = 0; i < grad.length; i++) a.grad![i] += grad[i] * factor;
  });
}

export function reshape(a: Tensor, shape: number[]): Tensor {
  const size = shape.reduce((product, dim) => product * dim, 1);
  if (size !== a.data.length) {
    throw new Error(`reshape ${a.shape.join('x')} -> ${shape.join('x')}`);
  }
  const out = new Tensor(new Float64Array(a.data), shape, a.requiresGrad);
  return wire(out, [a], () => {
    ensureGrad(a);
    const grad = out.grad!;
    for (let i = 0; i < grad.length; i++) a.grad![i] += grad[i];
  });
}

function stridesFor(shape: number[]): number[] {
  const strides = new Array<number>(shape.length);
  let acc = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    strides[i] = acc;
    acc *= shape[i];
  }
  return strides;
}

export function permute(a: Tensor, order: number[]): Tensor {
  if (order.length !== a.shape.length) throw new Error('permute rank');
  const outShape = order.map((dim) => a.shape[dim]);
  const inStride = stridesFor(a.shape);
  const outStride = stridesFor(outShape);
  const outData = new Float64Array(a.data.length);
  const rank = order.length;
  for (let offset = 0; offset < outData.length; offset++) {
    let rem = offset;
    let inOffset = 0;
    for (let dim = 0; dim < rank; dim++) {
      const coord = Math.floor(rem / outStride[dim]);
      rem -= coord * outStride[dim];
      inOffset += coord * inStride[order[dim]];
    }
    outData[offset] = a.data[inOffset];
  }
  const out = new Tensor(outData, outShape, a.requiresGrad);
  return wire(out, [a], () => {
    ensureGrad(a);
    const grad = out.grad!;
    for (let offset = 0; offset < grad.length; offset++) {
      let rem = offset;
      let inOffset = 0;
      for (let dim = 0; dim < rank; dim++) {
        const coord = Math.floor(rem / outStride[dim]);
        rem -= coord * outStride[dim];
        inOffset += coord * inStride[order[dim]];
      }
      a.grad![inOffset] += grad[offset];
    }
  });
}

export function transpose2(a: Tensor): Tensor {
  const order = a.shape.map((_, index) => index);
  const last = order.length - 1;
  const swap = order[last];
  order[last] = order[last - 1];
  order[last - 1] = swap;
  return permute(a, order);
}

export function matmul(a: Tensor, b: Tensor): Tensor {
  if (a.shape.length < 2 || b.shape.length < 2) throw new Error('matmul rank');
  const m = a.shape[a.shape.length - 2];
  const k = a.shape[a.shape.length - 1];
  const k2 = b.shape[b.shape.length - 2];
  const n = b.shape[b.shape.length - 1];
  if (k !== k2) throw new Error(`matmul inner ${k} vs ${k2}`);
  const aBatch = a.shape.slice(0, -2);
  const bBatch = b.shape.slice(0, -2);
  if (aBatch.length !== bBatch.length || aBatch.some((dim, i) => dim !== bBatch[i])) {
    throw new Error(`matmul batch ${a.shape.join('x')} vs ${b.shape.join('x')}`);
  }
  const batch = aBatch.reduce((product, dim) => product * dim, 1) || 1;
  const outData = new Float64Array(batch * m * n);
  const aStride = m * k;
  const bStride = k * n;
  const oStride = m * n;
  for (let batchIndex = 0; batchIndex < batch; batchIndex++) {
    const a0 = batchIndex * aStride;
    const b0 = batchIndex * bStride;
    const o0 = batchIndex * oStride;
    for (let i = 0; i < m; i++) {
      const aRow = a0 + i * k;
      const oRow = o0 + i * n;
      for (let kIndex = 0; kIndex < k; kIndex++) {
        const aik = a.data[aRow + kIndex];
        const bRow = b0 + kIndex * n;
        for (let j = 0; j < n; j++) outData[oRow + j] += aik * b.data[bRow + j];
      }
    }
  }
  const out = new Tensor(outData, [...aBatch, m, n], a.requiresGrad || b.requiresGrad);
  return wire(out, [a, b], () => {
    const grad = out.grad!;
    if (a.requiresGrad) {
      ensureGrad(a);
      for (let batchIndex = 0; batchIndex < batch; batchIndex++) {
        const a0 = batchIndex * aStride;
        const b0 = batchIndex * bStride;
        const g0 = batchIndex * oStride;
        for (let i = 0; i < m; i++) {
          for (let kIndex = 0; kIndex < k; kIndex++) {
            let sum = 0;
            const gRow = g0 + i * n;
            const bRow = b0 + kIndex * n;
            for (let j = 0; j < n; j++) sum += grad[gRow + j] * b.data[bRow + j];
            a.grad![a0 + i * k + kIndex] += sum;
          }
        }
      }
    }
    if (b.requiresGrad) {
      ensureGrad(b);
      for (let batchIndex = 0; batchIndex < batch; batchIndex++) {
        const a0 = batchIndex * aStride;
        const b0 = batchIndex * bStride;
        const g0 = batchIndex * oStride;
        for (let kIndex = 0; kIndex < k; kIndex++) {
          for (let j = 0; j < n; j++) {
            let sum = 0;
            for (let i = 0; i < m; i++) sum += a.data[a0 + i * k + kIndex] * grad[g0 + i * n + j];
            b.grad![b0 + kIndex * n + j] += sum;
          }
        }
      }
    }
  });
}

const GELU_K = 0.7978845608028654;
const GELU_C = 0.044715;

export function gelu(a: Tensor): Tensor {
  const outData = new Float64Array(a.data.length);
  for (let i = 0; i < a.data.length; i++) {
    const value = a.data[i];
    const inner = GELU_K * (value + GELU_C * value * value * value);
    outData[i] = 0.5 * value * (1 + Math.tanh(inner));
  }
  const out = new Tensor(outData, a.shape.slice(), a.requiresGrad);
  return wire(out, [a], () => {
    ensureGrad(a);
    const grad = out.grad!;
    for (let i = 0; i < a.data.length; i++) {
      const value = a.data[i];
      const inner = GELU_K * (value + GELU_C * value * value * value);
      const tanhInner = Math.tanh(inner);
      const sech2 = 1 - tanhInner * tanhInner;
      const dInner = GELU_K * (1 + 3 * GELU_C * value * value);
      const derivative = 0.5 * (1 + tanhInner) + 0.5 * value * sech2 * dInner;
      a.grad![i] += grad[i] * derivative;
    }
  });
}

export function softmax(a: Tensor): Tensor {
  const last = a.shape[a.shape.length - 1];
  const rows = a.data.length / last;
  const outData = new Float64Array(a.data.length);
  for (let row = 0; row < rows; row++) {
    const offset = row * last;
    let max = -Infinity;
    for (let i = 0; i < last; i++) max = Math.max(max, a.data[offset + i]);
    let sum = 0;
    for (let i = 0; i < last; i++) {
      const exp = Math.exp(a.data[offset + i] - max);
      outData[offset + i] = exp;
      sum += exp;
    }
    const inv = 1 / sum;
    for (let i = 0; i < last; i++) outData[offset + i] *= inv;
  }
  const out = new Tensor(outData, a.shape.slice(), a.requiresGrad);
  return wire(out, [a], () => {
    ensureGrad(a);
    const grad = out.grad!;
    for (let row = 0; row < rows; row++) {
      const offset = row * last;
      let dot = 0;
      for (let i = 0; i < last; i++) dot += grad[offset + i] * outData[offset + i];
      for (let i = 0; i < last; i++) {
        a.grad![offset + i] += outData[offset + i] * (grad[offset + i] - dot);
      }
    }
  });
}

export function layerNorm(x: Tensor, gamma: Tensor, beta: Tensor, eps = 1e-5): Tensor {
  const width = x.shape[x.shape.length - 1];
  if (gamma.shape.length !== 1 || gamma.shape[0] !== width || beta.shape[0] !== width) {
    throw new Error('layernorm shape');
  }
  const rows = x.data.length / width;
  const outData = new Float64Array(x.data.length);
  const hat = new Float64Array(x.data.length);
  const invStd = new Float64Array(rows);
  for (let row = 0; row < rows; row++) {
    const offset = row * width;
    let mean = 0;
    for (let i = 0; i < width; i++) mean += x.data[offset + i];
    mean /= width;
    let variance = 0;
    for (let i = 0; i < width; i++) {
      const delta = x.data[offset + i] - mean;
      variance += delta * delta;
    }
    variance /= width;
    const inv = 1 / Math.sqrt(variance + eps);
    invStd[row] = inv;
    for (let i = 0; i < width; i++) {
      const value = (x.data[offset + i] - mean) * inv;
      hat[offset + i] = value;
      outData[offset + i] = gamma.data[i] * value + beta.data[i];
    }
  }
  const out = new Tensor(
    outData,
    x.shape.slice(),
    x.requiresGrad || gamma.requiresGrad || beta.requiresGrad,
  );
  return wire(out, [x, gamma, beta], () => {
    const dy = out.grad!;
    if (x.requiresGrad) ensureGrad(x);
    if (gamma.requiresGrad) ensureGrad(gamma);
    if (beta.requiresGrad) ensureGrad(beta);
    for (let row = 0; row < rows; row++) {
      const offset = row * width;
      const dxhat = new Float64Array(width);
      let sumDxhat = 0;
      let sumDxhatHat = 0;
      for (let i = 0; i < width; i++) {
        const dyi = dy[offset + i];
        if (gamma.requiresGrad) gamma.grad![i] += dyi * hat[offset + i];
        if (beta.requiresGrad) beta.grad![i] += dyi;
        const dh = dyi * gamma.data[i];
        dxhat[i] = dh;
        sumDxhat += dh;
        sumDxhatHat += dh * hat[offset + i];
      }
      if (x.requiresGrad) {
        const inv = invStd[row];
        for (let i = 0; i < width; i++) {
          const dx = inv * (dxhat[i] - sumDxhat / width - hat[offset + i] * (sumDxhatHat / width));
          x.grad![offset + i] += dx;
        }
      }
    }
  });
}

export function embedding(weight: Tensor, ids: Int32Array, batchShape: number[]): Tensor {
  const vocab = weight.shape[0];
  const width = weight.shape[1];
  const count = batchShape.reduce((product, dim) => product * dim, 1);
  if (ids.length !== count) throw new Error('embedding ids');
  const outData = new Float64Array(count * width);
  for (let i = 0; i < count; i++) {
    const id = ids[i];
    if (id < 0 || id >= vocab) throw new Error(`token id ${id}`);
    outData.set(weight.data.subarray(id * width, id * width + width), i * width);
  }
  const out = new Tensor(outData, [...batchShape, width], weight.requiresGrad);
  return wire(out, [weight], () => {
    ensureGrad(weight);
    const grad = out.grad!;
    for (let i = 0; i < count; i++) {
      const id = ids[i];
      const from = i * width;
      const to = id * width;
      for (let d = 0; d < width; d++) weight.grad![to + d] += grad[from + d];
    }
  });
}

export function sliceRows(a: Tensor, rows: number): Tensor {
  if (a.shape.length !== 2) throw new Error('sliceRows');
  const width = a.shape[1];
  if (rows > a.shape[0]) throw new Error('sliceRows range');
  const out = new Tensor(a.data.slice(0, rows * width), [rows, width], a.requiresGrad);
  return wire(out, [a], () => {
    ensureGrad(a);
    const grad = out.grad!;
    for (let i = 0; i < grad.length; i++) a.grad![i] += grad[i];
  });
}

export function sliceSeq(a: Tensor, start: number, end: number): Tensor {
  if (a.shape.length !== 3) throw new Error('sliceSeq');
  const batch = a.shape[0];
  const time = a.shape[1];
  const vocab = a.shape[2];
  if (start < 0 || end > time || end < start) throw new Error('sliceSeq range');
  const len = end - start;
  const outData = new Float64Array(batch * len * vocab);
  for (let b = 0; b < batch; b++) {
    const src = (b * time + start) * vocab;
    outData.set(a.data.subarray(src, src + len * vocab), b * len * vocab);
  }
  const out = new Tensor(outData, [batch, len, vocab], a.requiresGrad);
  return wire(out, [a], () => {
    ensureGrad(a);
    const grad = out.grad!;
    for (let b = 0; b < batch; b++) {
      const src = (b * time + start) * vocab;
      const dst = b * len * vocab;
      for (let i = 0; i < len * vocab; i++) a.grad![src + i] += grad[dst + i];
    }
  });
}

/** Mean next-token loss. `mask` is 1 for supervised target positions. */
export function crossEntropy(logits: Tensor, targets: Int32Array, mask: Float64Array): Tensor {
  if (logits.shape.length !== 2) throw new Error('crossEntropy rank');
  const rows = logits.shape[0];
  const vocab = logits.shape[1];
  if (targets.length !== rows || mask.length !== rows) throw new Error('crossEntropy shape');
  const probs = new Float64Array(rows * vocab);
  let lossSum = 0;
  let count = 0;
  for (let row = 0; row < rows; row++) {
    if (mask[row] === 0) continue;
    const offset = row * vocab;
    const target = targets[row];
    if (target < 0 || target >= vocab) throw new Error(`target ${target}`);
    let max = -Infinity;
    for (let v = 0; v < vocab; v++) max = Math.max(max, logits.data[offset + v]);
    let sum = 0;
    for (let v = 0; v < vocab; v++) {
      const exp = Math.exp(logits.data[offset + v] - max);
      probs[offset + v] = exp;
      sum += exp;
    }
    const inv = 1 / sum;
    for (let v = 0; v < vocab; v++) probs[offset + v] *= inv;
    count++;
    lossSum += -Math.log(Math.max(probs[offset + target], 1e-12));
  }
  const value = count === 0 ? 0 : lossSum / count;
  const out = new Tensor(Float64Array.of(value), [], logits.requiresGrad);
  return wire(out, [logits], () => {
    ensureGrad(logits);
    const upstream = out.grad![0];
    if (count === 0 || upstream === 0) return;
    const scaleBy = upstream / count;
    for (let row = 0; row < rows; row++) {
      if (mask[row] === 0) continue;
      const offset = row * vocab;
      const target = targets[row];
      for (let v = 0; v < vocab; v++) {
        let grad = probs[offset + v];
        if (v === target) grad -= 1;
        logits.grad![offset + v] += grad * scaleBy;
      }
    }
  });
}
