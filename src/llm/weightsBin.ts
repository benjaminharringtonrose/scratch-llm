import type { StoryFile } from './model';

/** Must match write_binary / read_binary in trainer/model.py: float16 little-endian, story.params order. */
function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 0x1f) return fraction ? NaN : sign * Infinity;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

export function paramsFromHalves(story: StoryFile, halves: Uint16Array): Record<string, Float64Array> {
  if (!story.params || story.dtype !== 'float16') {
    throw new Error('story.json does not describe weights.bin. Run npm run model:export.');
  }
  const expected = story.params.reduce((sum, [, length]) => sum + length, 0);
  if (halves.length !== expected) throw new Error(`weights.bin has ${halves.length} values, expected ${expected}`);
  const params: Record<string, Float64Array> = {};
  let offset = 0;
  for (const [name, length] of story.params) {
    const values = new Float64Array(length);
    for (let i = 0; i < length; i++) values[i] = halfToFloat(halves[offset + i]);
    params[name] = values;
    offset += length;
  }
  return params;
}
