import { describe, expect, it } from 'vitest';
import { halfToFloat32, prefilterEnvironmentCubemapRgb32f } from '../pipeline/env-pmrem.js';
import {
  WGSL_KERNEL_4BGL_PBR,
  WGSL_KERNEL_BLOOM_COMPOSITE,
  WGSL_KERNEL_BLOOM_EXTRACT_H,
} from '../pipeline/shaders.js';

describe('bloom normalization, solid skylight reflection, and PMREM tint parity', () => {
  it('normalizes the 5-mip bloom composite weights by 1/3 and honors smoothWidth in bright-pass', () => {
    expect(WGSL_KERNEL_BLOOM_COMPOSITE).toContain('1.0 / 3.0');
    expect(WGSL_KERNEL_BLOOM_EXTRACT_H).toContain('u_bloom.params.w');
    expect(WGSL_KERNEL_BLOOM_EXTRACT_H).toContain('smoothstep(thresh, thresh + sw, lum)');
  });

  it('hemisphere-blends solid skylight specular reflection along r_dir and clearcoat along reflect(-v, n)', () => {
    expect(WGSL_KERNEL_4BGL_PBR).toContain(
      'let solid_r_dir = normalize(mix(n, reflect(-v, n), solid_off_lerp));',
    );
    expect(WGSL_KERNEL_4BGL_PBR).toContain('dot(solid_r_dir, hemi_up) * 0.5 + 0.5');
    expect(WGSL_KERNEL_4BGL_PBR).toContain('let cc_r_dir = reflect(-v, n);');
  });

  it('applies specular and hemisphere diffuse tinting when prefiltering an environment cubemap', () => {
    const faceSize = 8;
    const base = new Float32Array(6 * faceSize * faceSize * 3);
    base.fill(1.0);
    const res = prefilterEnvironmentCubemapRgb32f(base, faceSize, {
      specular: [0.5, 0.25, 0.75],
      diffuseTop: [0.2, 0.6, 1.0],
      diffuseBottom: [0.8, 0.1, 0.05],
    });
    const half = new Uint16Array(res.data.buffer, res.data.byteOffset, res.data.byteLength >>> 1);
    const readHalf = (idx: number) => halfToFloat32(half[idx] ?? 0);
    // Mip 0 texel 0 -> specular tint
    expect(readHalf(0)).toBeCloseTo(0.5, 2);
    expect(readHalf(1)).toBeCloseTo(0.25, 2);
    expect(readHalf(2)).toBeCloseTo(0.75, 2);

    // Find offset of irradiance mip (last mip)
    let irrOffset = 0;
    for (let m = 0; m < res.mipCount - 1; m++) {
      const s = Math.max(1, res.faceSize >> m);
      irrOffset += 6 * s * s * 4;
    }
    const irrSize = Math.max(1, res.faceSize >> (res.mipCount - 1));
    const faceStride = irrSize * irrSize * 4;
    // Face 2 (+Y) should match diffuseTop; Face 3 (-Y) should match diffuseBottom.
    const topIdx = irrOffset + 2 * faceStride;
    const botIdx = irrOffset + 3 * faceStride;
    expect(readHalf(topIdx + 2)).toBeGreaterThan(readHalf(topIdx) * 2);
    expect(readHalf(botIdx)).toBeGreaterThan(readHalf(botIdx + 2) * 4);
  });
});
