// Precomputed separable Gaussian bloom kernels matching Three.js r187 UnrealBloomPass
// (5 mip levels with bilinear-merged tap pairs, radii [6, 10, 14, 18, 22]).

export const BLOOM_MIP_SCALES = [0.5, 0.25, 0.125, 0.0625, 0.03125] as const;
const BLOOM_KERNEL_RADII = [6, 10, 14, 18, 22] as const;
export const BLOOM_MIP_PAIR_COUNTS = [3, 5, 7, 9, 11] as const;
const BLOOM_BLUR_UBO_FLOATS = 28; // vec4 step_meta + array<vec4<f32>, 6> pairs = 112 bytes

export interface BloomBlurUboBank {
  readonly f32: readonly Float32Array[];
  readonly bytes: readonly Uint8Array[];
}

function fillBloomKernelWeights(out: Float32Array, kernelRadius: number): void {
  const sigma = kernelRadius / 3;
  const invTwoSigmaSq = -0.5 / (sigma * sigma);
  const coeff0 = 0.39894 / sigma;
  const coeffs: number[] = [];
  for (let i = 0; i < kernelRadius; i++) {
    coeffs.push(coeff0 * Math.exp(i * i * invTwoSigmaSq));
  }
  out[2] = coeffs[0] as number;
  let pairCount = 0;
  for (let i = 1; i < kernelRadius; i += 2) {
    const wa = coeffs[i] as number;
    const wb = i + 1 < kernelRadius ? (coeffs[i + 1] as number) : 0;
    const w = wa + wb;
    const offset = (i * wa + (i + 1) * wb) / w;
    out[4 + pairCount * 2] = offset;
    out[5 + pairCount * 2] = w;
    pairCount++;
  }
  out[3] = pairCount;
}

export function createBloomBlurUboBank(): BloomBlurUboBank {
  const f32: Float32Array[] = [];
  const bytes: Uint8Array[] = [];
  for (let i = 0; i < BLOOM_KERNEL_RADII.length; i++) {
    const radius = BLOOM_KERNEL_RADII[i] as number;
    const h = new Float32Array(BLOOM_BLUR_UBO_FLOATS);
    const v = new Float32Array(BLOOM_BLUR_UBO_FLOATS);
    fillBloomKernelWeights(h, radius);
    fillBloomKernelWeights(v, radius);
    f32.push(h, v);
    bytes.push(
      new Uint8Array(h.buffer, h.byteOffset, h.byteLength),
      new Uint8Array(v.buffer, v.byteOffset, v.byteLength),
    );
  }
  return { f32, bytes };
}

export function updateBloomBlurStepSizes(
  bank: BloomBlurUboBank,
  width: number,
  height: number,
): void {
  for (let i = 0; i < BLOOM_MIP_SCALES.length; i++) {
    const scale = BLOOM_MIP_SCALES[i] as number;
    const mw = Math.max(1, Math.round(width * scale));
    const mh = Math.max(1, Math.round(height * scale));
    const h = bank.f32[i * 2] as Float32Array;
    const v = bank.f32[i * 2 + 1] as Float32Array;
    h[0] = 1 / mw;
    h[1] = 0;
    v[0] = 0;
    v[1] = 1 / mh;
  }
}
