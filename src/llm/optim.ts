import { Tensor } from './tensor';

export function clipGradients(params: Tensor[], maxNorm: number): void {
  let sumSquares = 0;
  for (const param of params) {
    if (!param.grad) continue;
    for (let i = 0; i < param.grad.length; i++) sumSquares += param.grad[i] * param.grad[i];
  }
  const norm = Math.sqrt(sumSquares);
  if (norm > maxNorm) {
    const factor = maxNorm / (norm + 1e-6);
    for (const param of params) {
      if (!param.grad) continue;
      for (let i = 0; i < param.grad.length; i++) param.grad[i] *= factor;
    }
  }
}

export class Adam {
  private readonly m: Float64Array[];
  private readonly v: Float64Array[];
  private stepCount = 0;

  constructor(
    private readonly params: Tensor[],
    private readonly lr = 3e-3,
    private readonly beta1 = 0.9,
    private readonly beta2 = 0.95,
    private readonly eps = 1e-8,
  ) {
    this.m = params.map((param) => new Float64Array(param.data.length));
    this.v = params.map((param) => new Float64Array(param.data.length));
  }

  step(): void {
    this.stepCount++;
    const bias1 = 1 - this.beta1 ** this.stepCount;
    const bias2 = 1 - this.beta2 ** this.stepCount;
    for (let p = 0; p < this.params.length; p++) {
      const param = this.params[p];
      const grad = param.grad;
      if (!grad) continue;
      const moment = this.m[p];
      const velocity = this.v[p];
      for (let i = 0; i < param.data.length; i++) {
        moment[i] = this.beta1 * moment[i] + (1 - this.beta1) * grad[i];
        velocity[i] = this.beta2 * velocity[i] + (1 - this.beta2) * grad[i] * grad[i];
        const update = (moment[i] / bias1) / (Math.sqrt(velocity[i] / bias2) + this.eps);
        param.data[i] -= this.lr * update;
      }
    }
  }
}
