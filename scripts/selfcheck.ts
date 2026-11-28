import { GPT, type ModelConfig } from '../src/llm/model';
import { Adam, clipGradients } from '../src/llm/optim';
import { generateReply } from '../src/llm/generate';
import { Tensor, add, matmul, tensorFrom, mulberry32, gelu, layerNorm, embedding, sumAll } from '../src/llm/tensor';
import { Bos, Bot, Eos, User, VOCAB_SIZE, botTargetMask, encodeTraining } from '../src/llm/tokenizer';

function assertClose(actual: number, expected: number, label: string, tol = 1e-6): void {
  if (Math.abs(actual - expected) > tol) {
    throw new Error(`${label}: got ${actual}, expected ${expected}`);
  }
}

function checkGrad(label: string, lossFn: () => Tensor, params: Tensor[]): void {
  for (const param of params) param.grad?.fill(0);
  const loss = lossFn();
  if (!Number.isFinite(loss.data[0])) throw new Error(`${label} loss is ${loss.data[0]}`);
  loss.backward();
  const snapshots = params.map((param) => Float64Array.from(param.grad ?? []));
  const eps = 1e-4;
  for (let p = 0; p < params.length; p++) {
    const param = params[p];
    const analytical = snapshots[p];
    const picks = [0, param.data.length - 1, Math.floor(param.data.length / 2), Math.floor(param.data.length / 3)];
    for (const index of picks) {
      const original = param.data[index];
      param.data[index] = original + eps;
      const plus = lossFn().data[0];
      param.data[index] = original - eps;
      const minus = lossFn().data[0];
      param.data[index] = original;
      const numeric = (plus - minus) / (2 * eps);
      const backprop = analytical[index] ?? 0;
      const err = Math.abs(numeric - backprop);
      const rel = err / (Math.abs(numeric) + Math.abs(backprop) + 1e-8);
      if (err > 2e-3 && rel > 2e-2) {
        throw new Error(`${label} grad @${index}: numeric ${numeric} backprop ${backprop}`);
      }
    }
  }
}

function checkValues(): void {
  const product = matmul(tensorFrom([1, 2, 3, 4], [2, 2]), tensorFrom([5, 6, 7, 8], [2, 2]));
  assertClose(product.data[0], 19, 'matmul 00');
  assertClose(product.data[1], 22, 'matmul 01');
  assertClose(product.data[2], 43, 'matmul 10');
  assertClose(product.data[3], 50, 'matmul 11');

  const summed = add(tensorFrom([1, 2, 3, 4, 5, 6], [2, 3], true), tensorFrom([10, 20, 30], [3], true));
  assertClose(summed.data[0], 11, 'broadcast 0');
  assertClose(summed.data[4], 25, 'broadcast 4');

  const ids = encodeTraining([{ user: 'ab', bot: 'cd' }]);
  if (ids[0] !== Bos || ids[1] !== User || ids[4] !== Bot || ids[ids.length - 1] !== Eos) {
    throw new Error(`unexpected ids ${ids.join(',')}`);
  }
  const mask = botTargetMask(ids);
  const supervised = Array.from(mask).reduce((sum, value) => sum + value, 0);
  if (supervised !== 3) throw new Error(`expected 3 supervised tokens, got ${supervised}`);
}

function checkGradients(): void {
  const rand = mulberry32(7);
  const a = tensorFrom(Array.from({ length: 6 }, () => rand() - 0.5), [2, 3], true);
  const b = tensorFrom(Array.from({ length: 12 }, () => rand() - 0.5), [3, 4], true);
  checkGrad('matmul', () => sumAll(matmul(a, b)), [a, b]);

  const x = tensorFrom(Array.from({ length: 8 }, () => rand() * 2 - 1), [2, 4], true);
  checkGrad('gelu', () => sumAll(gelu(x)), [x]);

  const gamma = tensorFrom([1, 0.8, 1.2, 0.5], [4], true);
  const beta = tensorFrom([0.1, -0.2, 0, 0.3], [4], true);
  const values = tensorFrom(Array.from({ length: 8 }, () => rand() * 2 - 1), [2, 4], true);
  checkGrad('layernorm', () => sumAll(layerNorm(values, gamma, beta)), [values, gamma, beta]);

  const table = tensorFrom(Array.from({ length: 12 }, () => rand() - 0.5), [4, 3], true);
  const tokenIds = Int32Array.from([1, 3, 1]);
  checkGrad('embedding', () => sumAll(embedding(table, tokenIds, [3])), [table]);
}

async function checkOverfit(): Promise<void> {
  const config: ModelConfig = {
    vocabSize: VOCAB_SIZE,
    dModel: 16,
    nLayers: 1,
    nHeads: 2,
    dFf: 32,
    maxSeq: 32,
  };
  const model = new GPT(config, true, mulberry32(4));
  const ids = encodeTraining([{ user: 'ab', bot: 'cd' }]);
  const adam = new Adam(model.params, 1e-2);
  let loss = Infinity;
  for (let step = 0; step < 400; step++) {
    model.zeroGrad();
    const objective = model.lossOn(ids);
    loss = objective.data[0];
    objective.backward();
    clipGradients(model.params, 1);
    adam.step();
    if (loss < 0.02) break;
  }
  if (!(loss < 0.05)) throw new Error(`overfit loss stayed at ${loss}`);
  const infer = GPT.fromJSON(model.toJSON(), false);
  const reply = await generateReply(infer, [{ role: 'user', text: 'ab' }], { temperature: 0 });
  if (reply.toLowerCase() !== 'cd') throw new Error(`overfit reply was "${reply}"`);
  console.log(`overfit ok (loss ${loss.toFixed(4)})`);
}

async function main(): Promise<void> {
  checkValues();
  console.log('values ok');
  checkGradients();
  console.log('gradients ok');
  await checkOverfit();
  console.log('selfcheck passed');
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
