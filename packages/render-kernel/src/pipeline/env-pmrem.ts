// Physically based GGX specular PMREM + cosine-weighted Lambertian diffuse irradiance
// cubemap prefilter for KernelStandardSceneRenderer.
//
// Produces a packed multi-mip RGBA16F cubemap (mip-outer, 6 WebGPU faces inner:
// +X, -X, +Y, -Y, +Z, -Z) ready for `RhiPhysicalExecutor.createTexture`:
//   - mips 0 .. specMaxMip: filtered-importance-sampled GGX specular radiance
//     (roughness = mip / specMaxMip, using exact Hammersley + GGX math matching
//     `@forgeax/engine-shader` `ibl-shared.wgsl`).
//   - mip (specMaxMip + 1) = irrMip: solid-angle-weighted cosine diffuse irradiance
//     E(N) / pi integrated over a band-limited cubemap mip (16x16 per face) so HDR
//     sun discs never alias into speckles.

const PI = Math.PI;
const TWO_PI = Math.PI * 2;
const FP16_MAX = 65504;

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

let halfToF32Lut: Float32Array | undefined;

function getHalfToFloat32Lut(): Float32Array {
  if (halfToF32Lut !== undefined) return halfToF32Lut;
  const lut = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) !== 0 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x03ff;
    if (e === 0) {
      lut[h] = m === 0 ? 0 : s * 2 ** -14 * (m / 1024);
    } else if (e === 31) {
      lut[h] = 0;
    } else {
      lut[h] = s * 2 ** (e - 15) * (1 + m / 1024);
    }
  }
  halfToF32Lut = lut;
  return lut;
}

export function halfToFloat32(h: number): number {
  return getHalfToFloat32Lut()[h & 0xffff] as number;
}

export function float32ToHalf(val: number): number {
  if (!Number.isFinite(val)) return 0;
  const clamped = val < -FP16_MAX ? -FP16_MAX : val > FP16_MAX ? FP16_MAX : val;
  f32Scratch[0] = clamped;
  const bits = u32Scratch[0] as number;
  const sign = (bits >>> 16) & 0x8000;
  let exp = ((bits >>> 23) & 0xff) - 127 + 15;
  let mant = bits & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    return sign | ((mant + 0x00001000) >>> 13);
  }
  mant += 0x00001000;
  if ((mant & 0x00800000) !== 0) {
    mant = 0;
    exp += 1;
  }
  if (exp >= 31) return sign | 0x7bff;
  return sign | (exp << 10) | (mant >>> 13);
}

function sanitizeChannel(v: number): number {
  if (!Number.isFinite(v) || v <= 0) return 0;
  return v > FP16_MAX ? FP16_MAX : v;
}

function writeCubemapFaceDir(face: number, u: number, v: number, out: Float64Array): void {
  if (face === 0) {
    out[0] = 1;
    out[1] = -v;
    out[2] = -u;
  } else if (face === 1) {
    out[0] = -1;
    out[1] = -v;
    out[2] = u;
  } else if (face === 2) {
    out[0] = u;
    out[1] = 1;
    out[2] = v;
  } else if (face === 3) {
    out[0] = u;
    out[1] = -1;
    out[2] = -v;
  } else if (face === 4) {
    out[0] = u;
    out[1] = -v;
    out[2] = 1;
  } else {
    out[0] = -u;
    out[1] = -v;
    out[2] = -1;
  }
}

interface CubeMipLevel {
  readonly size: number;
  readonly rgb: Float32Array;
}

interface GgxSampleTable {
  readonly count: number;
  readonly lxLocal: Float32Array;
  readonly lyLocal: Float32Array;
  readonly lzLocal: Float32Array;
  readonly l0: Int32Array;
  readonly l1: Int32Array;
  readonly w0: Float32Array;
  readonly w1: Float32Array;
  readonly invW: number;
}

function decodeBaseCubeRgb(baseRgba16f: Uint16Array, faceSize: number): Float32Array {
  const lut = getHalfToFloat32Lut();
  const totalTexels = 6 * faceSize * faceSize;
  const rgb = new Float32Array(totalTexels * 3);
  const srcLen = baseRgba16f.length;
  for (let i = 0; i < totalTexels; i++) {
    const si = i * 4;
    const di = i * 3;
    const r = si < srcLen ? (lut[baseRgba16f[si] as number] as number) : 0;
    const g = si + 1 < srcLen ? (lut[baseRgba16f[si + 1] as number] as number) : 0;
    const b = si + 2 < srcLen ? (lut[baseRgba16f[si + 2] as number] as number) : 0;
    rgb[di] = sanitizeChannel(r);
    rgb[di + 1] = sanitizeChannel(g);
    rgb[di + 2] = sanitizeChannel(b);
  }
  return rgb;
}

function sanitizeBaseCubeRgb32f(baseRgb32f: Float32Array, faceSize: number): Float32Array {
  const totalFloats = 6 * faceSize * faceSize * 3;
  const rgb = new Float32Array(totalFloats);
  const copyLen = Math.min(totalFloats, baseRgb32f.length);
  for (let i = 0; i < copyLen; i++) {
    const v = baseRgb32f[i] as number;
    rgb[i] = v > 0 && Number.isFinite(v) ? (v > FP16_MAX ? FP16_MAX : v) : 0;
  }
  return rgb;
}

function downsampleCubeMip(src: CubeMipLevel): CubeMipLevel {
  const srcSize = src.size;
  const srcRgb = src.rgb;
  const dstSize = Math.max(1, srcSize >> 1);
  const dst = new Float32Array(6 * dstSize * dstSize * 3);
  const srcFaceStride = srcSize * srcSize * 3;
  const dstFaceStride = dstSize * dstSize * 3;
  const maxSrc = srcSize - 1;
  for (let face = 0; face < 6; face++) {
    const sBase = face * srcFaceStride;
    const dBase = face * dstFaceStride;
    for (let y = 0; y < dstSize; y++) {
      const sy0 = y * 2;
      const sy1 = sy0 < maxSrc ? sy0 + 1 : maxSrc;
      const row0 = sBase + sy0 * srcSize * 3;
      const row1 = sBase + sy1 * srcSize * 3;
      const dstRow = dBase + y * dstSize * 3;
      for (let x = 0; x < dstSize; x++) {
        const sx0 = x * 2;
        const sx1 = sx0 < maxSrc ? sx0 + 1 : maxSrc;
        const i00 = row0 + sx0 * 3;
        const i10 = row0 + sx1 * 3;
        const i01 = row1 + sx0 * 3;
        const i11 = row1 + sx1 * 3;
        const di = dstRow + x * 3;
        dst[di] =
          ((srcRgb[i00] as number) +
            (srcRgb[i10] as number) +
            (srcRgb[i01] as number) +
            (srcRgb[i11] as number)) *
          0.25;
        dst[di + 1] =
          ((srcRgb[i00 + 1] as number) +
            (srcRgb[i10 + 1] as number) +
            (srcRgb[i01 + 1] as number) +
            (srcRgb[i11 + 1] as number)) *
          0.25;
        dst[di + 2] =
          ((srcRgb[i00 + 2] as number) +
            (srcRgb[i10 + 2] as number) +
            (srcRgb[i01 + 2] as number) +
            (srcRgb[i11 + 2] as number)) *
          0.25;
      }
    }
  }
  return { size: dstSize, rgb: dst };
}

function buildBoxPyramid(baseRgb: Float32Array, faceSize: number): readonly CubeMipLevel[] {
  const levels: CubeMipLevel[] = [{ size: faceSize, rgb: baseRgb }];
  let cur = levels[0] as CubeMipLevel;
  while (cur.size > 4) {
    cur = downsampleCubeMip(cur);
    levels.push(cur);
  }
  return levels;
}

function directionToFaceUv(dx: number, dy: number, dz: number, out: Float64Array): void {
  const ax = dx < 0 ? -dx : dx;
  const ay = dy < 0 ? -dy : dy;
  const az = dz < 0 ? -dz : dz;
  if (ax >= ay && ax >= az) {
    const inv = 1 / (ax > 1e-8 ? ax : 1e-8);
    if (dx >= 0) {
      out[0] = 0;
      out[1] = -dz * inv;
      out[2] = -dy * inv;
    } else {
      out[0] = 1;
      out[1] = dz * inv;
      out[2] = -dy * inv;
    }
  } else if (ay >= ax && ay >= az) {
    const inv = 1 / (ay > 1e-8 ? ay : 1e-8);
    if (dy >= 0) {
      out[0] = 2;
      out[1] = dx * inv;
      out[2] = dz * inv;
    } else {
      out[0] = 3;
      out[1] = dx * inv;
      out[2] = -dz * inv;
    }
  } else {
    const inv = 1 / (az > 1e-8 ? az : 1e-8);
    if (dz >= 0) {
      out[0] = 4;
      out[1] = dx * inv;
      out[2] = -dy * inv;
    } else {
      out[0] = 5;
      out[1] = -dx * inv;
      out[2] = -dy * inv;
    }
  }
}

function accumulateLevelBilinear(
  level: CubeMipLevel,
  face: number,
  u: number,
  v: number,
  weight: number,
  acc: Float64Array,
): void {
  const size = level.size;
  const maxIdx = size - 1;
  let fx = (u * 0.5 + 0.5) * size - 0.5;
  let fy = (v * 0.5 + 0.5) * size - 0.5;
  if (fx < 0) fx = 0;
  else if (fx > maxIdx) fx = maxIdx;
  if (fy < 0) fy = 0;
  else if (fy > maxIdx) fy = maxIdx;
  const x0 = fx | 0;
  const y0 = fy | 0;
  const x1 = x0 < maxIdx ? x0 + 1 : maxIdx;
  const y1 = y0 < maxIdx ? y0 + 1 : maxIdx;
  const tx = fx - x0;
  const ty = fy - y0;
  const itx = 1 - tx;
  const ity = 1 - ty;
  const w00 = itx * ity * weight;
  const w10 = tx * ity * weight;
  const w01 = itx * ty * weight;
  const w11 = tx * ty * weight;
  const fBase = face * size * size * 3;
  const r0 = fBase + y0 * size * 3;
  const r1 = fBase + y1 * size * 3;
  const i00 = r0 + x0 * 3;
  const i10 = r0 + x1 * 3;
  const i01 = r1 + x0 * 3;
  const i11 = r1 + x1 * 3;
  const rgb = level.rgb;
  acc[3] =
    (acc[3] as number) +
    (rgb[i00] as number) * w00 +
    (rgb[i10] as number) * w10 +
    (rgb[i01] as number) * w01 +
    (rgb[i11] as number) * w11;
  acc[4] =
    (acc[4] as number) +
    (rgb[i00 + 1] as number) * w00 +
    (rgb[i10 + 1] as number) * w10 +
    (rgb[i01 + 1] as number) * w01 +
    (rgb[i11 + 1] as number) * w11;
  acc[5] =
    (acc[5] as number) +
    (rgb[i00 + 2] as number) * w00 +
    (rgb[i10 + 2] as number) * w10 +
    (rgb[i01 + 2] as number) * w01 +
    (rgb[i11 + 2] as number) * w11;
}

function buildGgxPolarTable(
  roughness: number,
  nRings: number,
  nPhi: number,
  baseSize: number,
  maxLod: number,
): GgxSampleTable {
  // Cauchy-angle polar GGX quadrature (tan(theta_h) = a * tan(psi), psi in (0, atan(1/a))):
  // spans the full [0, 90 deg] upper hemisphere without Hammersley heavy-tail truncation
  // while placing 50% of radial rings inside the core lobe (theta_h <= atan(a)).
  // Analytical GGX Jacobian: D(H) * (N.L) * sin(theta_L) dtheta_L = (2/pi) * sin(2*psi) * (N.L) dpsi.
  const saTexel = (4 * PI) / (6 * baseSize * baseSize);
  const a = Math.max(roughness * roughness, 1e-4);
  const psiMax = Math.atan(1 / a);
  const dPsi = psiMax / nRings;
  const dPhi = TWO_PI / nPhi;
  const totalSamples = nRings * nPhi;
  const lxLocal = new Float32Array(totalSamples);
  const lyLocal = new Float32Array(totalSamples);
  const lzLocal = new Float32Array(totalSamples);
  const l0Arr = new Int32Array(totalSamples);
  const l1Arr = new Int32Array(totalSamples);
  const w0Arr = new Float32Array(totalSamples);
  const w1Arr = new Float32Array(totalSamples);
  let count = 0;
  let wSum = 0;
  for (let r = 0; r < nRings; r++) {
    const psi = (r + 0.5) * dPsi;
    const tanPsi = Math.tan(psi);
    const sec2Psi = 1 + tanPsi * tanPsi;
    const tanH = a * tanPsi;
    const t2 = tanH * tanH;
    const inv = 1 / (1 + t2);
    const nDotL = (1 - t2) * inv;
    if (nDotL <= 1e-6) continue;
    const sinL = 2 * tanH * inv;
    const ringWeight = Math.sin(2 * psi) * nDotL;
    const saSample = Math.max(dPhi * dPsi * (4 * a * a * tanPsi * sec2Psi) * inv * inv, 1e-9);
    const lod = Math.max(0, 0.5 * Math.log2(saSample / saTexel));
    const cLod = lod <= 0 ? 0 : lod >= maxLod ? maxLod : lod;
    const l0 = cLod | 0;
    const l1 = l0 < maxLod ? l0 + 1 : maxLod;
    const frac = cLod - l0;
    const blend = l1 !== l0 && frac > 0.05 && frac < 0.95;
    const pickL = !blend && frac >= 0.95 ? l1 : l0;
    const rl0 = blend ? l0 : pickL;
    const rl1 = blend ? l1 : -1;
    const rw0 = blend ? ringWeight * (1 - frac) : ringWeight;
    const rw1 = blend ? ringWeight * frac : 0;
    const phiOff = (r & 1) !== 0 ? 0.5 * dPhi : 0;
    for (let p = 0; p < nPhi; p++) {
      const phi = p * dPhi + phiOff;
      lxLocal[count] = Math.cos(phi) * sinL;
      lyLocal[count] = Math.sin(phi) * sinL;
      lzLocal[count] = nDotL;
      l0Arr[count] = rl0;
      l1Arr[count] = rl1;
      w0Arr[count] = rw0;
      w1Arr[count] = rw1;
      wSum += ringWeight;
      count++;
    }
  }
  return {
    count,
    lxLocal,
    lyLocal,
    lzLocal,
    l0: l0Arr,
    l1: l1Arr,
    w0: w0Arr,
    w1: w1Arr,
    invW: wSum > 1e-6 ? 1 / wSum : 0,
  };
}

function accumulateGgxTexel(
  pyramid: readonly CubeMipLevel[],
  table: GgxSampleTable,
  nx: number,
  ny: number,
  nz: number,
  scratch: Float64Array,
): void {
  // Duff et al. (2017) branchless orthonormal basis: smooth across +Z without pole flip.
  const sign = nz >= 0 ? 1 : -1;
  const k = -1 / (sign + nz);
  const b = nx * ny * k;
  const tx = 1 + sign * nx * nx * k;
  const ty = sign * b;
  const tz = -sign * nx;
  const bx = b;
  const by = sign + ny * ny * k;
  const bz = -ny;

  scratch[3] = 0;
  scratch[4] = 0;
  scratch[5] = 0;
  const { count, lxLocal, lyLocal, lzLocal, l0, l1, w0, w1 } = table;
  for (let i = 0; i < count; i++) {
    const llx = lxLocal[i] as number;
    const lly = lyLocal[i] as number;
    const llz = lzLocal[i] as number;
    const lx = tx * llx + bx * lly + nx * llz;
    const ly = ty * llx + by * lly + ny * llz;
    const lz = tz * llx + bz * lly + nz * llz;
    directionToFaceUv(lx, ly, lz, scratch);
    const sFace = scratch[0] as number;
    const su = scratch[1] as number;
    const sv = scratch[2] as number;
    accumulateLevelBilinear(
      pyramid[l0[i] as number] as CubeMipLevel,
      sFace,
      su,
      sv,
      w0[i] as number,
      scratch,
    );
    const l1Idx = l1[i] as number;
    if (l1Idx >= 0) {
      accumulateLevelBilinear(
        pyramid[l1Idx] as CubeMipLevel,
        sFace,
        su,
        sv,
        w1[i] as number,
        scratch,
      );
    }
  }
}

function convolveGgxMip(
  pyramid: readonly CubeMipLevel[],
  dstSize: number,
  roughness: number,
  nRings: number,
  nPhi: number,
  dstHalf: Uint16Array,
  dstHalfOffset: number,
): void {
  const baseSize = (pyramid[0] as CubeMipLevel).size;
  const table = buildGgxPolarTable(roughness, nRings, nPhi, baseSize, pyramid.length - 1);
  const invSize = 2 / dstSize;
  const faceHalfStride = dstSize * dstSize * 4;
  const scratch = new Float64Array(6);
  const dirScratch = new Float64Array(3);
  const invW = table.invW;

  for (let face = 0; face < 6; face++) {
    const faceBase = dstHalfOffset + face * faceHalfStride;
    for (let y = 0; y < dstSize; y++) {
      const v = (y + 0.5) * invSize - 1;
      const rowBase = faceBase + y * dstSize * 4;
      for (let x = 0; x < dstSize; x++) {
        const u = (x + 0.5) * invSize - 1;
        writeCubemapFaceDir(face, u, v, dirScratch);
        const rx = dirScratch[0] as number;
        const ry = dirScratch[1] as number;
        const rz = dirScratch[2] as number;
        const invLen = 1 / Math.sqrt(rx * rx + ry * ry + rz * rz);
        accumulateGgxTexel(pyramid, table, rx * invLen, ry * invLen, rz * invLen, scratch);
        const di = rowBase + x * 4;
        dstHalf[di] = float32ToHalf((scratch[3] as number) * invW);
        dstHalf[di + 1] = float32ToHalf((scratch[4] as number) * invW);
        dstHalf[di + 2] = float32ToHalf((scratch[5] as number) * invW);
        dstHalf[di + 3] = 0x3c00;
      }
    }
  }
}

interface PairedCubeSource {
  readonly pairCount: number;
  readonly dx: Float32Array;
  readonly dy: Float32Array;
  readonly dz: Float32Array;
  readonly dw: Float32Array;
  readonly posR: Float32Array;
  readonly posG: Float32Array;
  readonly posB: Float32Array;
  readonly negR: Float32Array;
  readonly negG: Float32Array;
  readonly negB: Float32Array;
}

function buildPairedCubeSource(sourceMip: CubeMipLevel): PairedCubeSource {
  const srcSize = sourceMip.size;
  const srcRgb = sourceMip.rgb;
  const faceStride = srcSize * srcSize * 3;
  const pairCount = 3 * srcSize * srcSize;
  const dx = new Float32Array(pairCount);
  const dy = new Float32Array(pairCount);
  const dz = new Float32Array(pairCount);
  const dw = new Float32Array(pairCount);
  const posR = new Float32Array(pairCount);
  const posG = new Float32Array(pairCount);
  const posB = new Float32Array(pairCount);
  const negR = new Float32Array(pairCount);
  const negG = new Float32Array(pairCount);
  const negB = new Float32Array(pairCount);
  const dirScratch = new Float64Array(3);
  const invSrcSize = 2 / srcSize;
  let k = 0;
  // Pair (+X/-X), (+Y/-Y), (+Z/-Z) antipodal texels so only the positive-hemisphere entry runs.
  for (let p = 0; p < 3; p++) {
    const posFace = p * 2;
    const negFace = posFace + 1;
    const posBase = posFace * faceStride;
    const negBase = negFace * faceStride;
    for (let y = 0; y < srcSize; y++) {
      const v = (y + 0.5) * invSrcSize - 1;
      const negY = p === 1 ? y : srcSize - 1 - y;
      for (let x = 0; x < srcSize; x++) {
        const u = (x + 0.5) * invSrcSize - 1;
        const negX = p === 1 ? srcSize - 1 - x : x;
        writeCubemapFaceDir(posFace, u, v, dirScratch);
        const rx = dirScratch[0] as number;
        const ry = dirScratch[1] as number;
        const rz = dirScratch[2] as number;
        const r2 = rx * rx + ry * ry + rz * rz;
        const invLen = 1 / Math.sqrt(r2);
        const solidAngle = invLen / r2;
        const pi = posBase + (y * srcSize + x) * 3;
        const ni = negBase + (negY * srcSize + negX) * 3;
        dx[k] = rx * invLen;
        dy[k] = ry * invLen;
        dz[k] = rz * invLen;
        dw[k] = solidAngle;
        posR[k] = (srcRgb[pi] as number) * solidAngle;
        posG[k] = (srcRgb[pi + 1] as number) * solidAngle;
        posB[k] = (srcRgb[pi + 2] as number) * solidAngle;
        negR[k] = (srcRgb[ni] as number) * solidAngle;
        negG[k] = (srcRgb[ni + 1] as number) * solidAngle;
        negB[k] = (srcRgb[ni + 2] as number) * solidAngle;
        k++;
      }
    }
  }
  return { pairCount, dx, dy, dz, dw, posR, posG, posB, negR, negG, negB };
}

function convolveGgxSolidAngleMip(
  source: PairedCubeSource,
  dstSize: number,
  roughness: number,
  dstHalf: Uint16Array,
  dstHalfOffset: number,
): void {
  const { pairCount, dx, dy, dz, dw, posR, posG, posB, negR, negG, negB } = source;
  const a = roughness * roughness;
  const a2 = a * a;
  const isCosineOnly = a2 >= 0.999;
  const k0 = a2 + 1;
  const k1 = a2 - 1;
  const invDstSize = 2 / dstSize;
  const faceHalfStride = dstSize * dstSize * 4;
  const dirScratch = new Float64Array(3);

  for (let face = 0; face < 6; face++) {
    const faceBase = dstHalfOffset + face * faceHalfStride;
    for (let y = 0; y < dstSize; y++) {
      const v = (y + 0.5) * invDstSize - 1;
      const rowBase = faceBase + y * dstSize * 4;
      for (let x = 0; x < dstSize; x++) {
        const u = (x + 0.5) * invDstSize - 1;
        writeCubemapFaceDir(face, u, v, dirScratch);
        const rx = dirScratch[0] as number;
        const ry = dirScratch[1] as number;
        const rz = dirScratch[2] as number;
        const invLen = 1 / Math.sqrt(rx * rx + ry * ry + rz * rz);
        const nx = rx * invLen;
        const ny = ry * invLen;
        const nz = rz * invLen;

        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let normW = 0;
        if (isCosineOnly) {
          for (let i = 0; i < pairCount; i++) {
            const dot = nx * (dx[i] as number) + ny * (dy[i] as number) + nz * (dz[i] as number);
            if (dot >= 0) {
              sumR += (posR[i] as number) * dot;
              sumG += (posG[i] as number) * dot;
              sumB += (posB[i] as number) * dot;
              normW += (dw[i] as number) * dot;
            } else {
              const nd = -dot;
              sumR += (negR[i] as number) * nd;
              sumG += (negG[i] as number) * nd;
              sumB += (negB[i] as number) * nd;
              normW += (dw[i] as number) * nd;
            }
          }
        } else {
          for (let i = 0; i < pairCount; i++) {
            const dot = nx * (dx[i] as number) + ny * (dy[i] as number) + nz * (dz[i] as number);
            if (dot >= 0) {
              const d = k0 + k1 * dot;
              const w = dot / (d * d);
              sumR += (posR[i] as number) * w;
              sumG += (posG[i] as number) * w;
              sumB += (posB[i] as number) * w;
              normW += (dw[i] as number) * w;
            } else {
              const nd = -dot;
              const d = k0 + k1 * nd;
              const w = nd / (d * d);
              sumR += (negR[i] as number) * w;
              sumG += (negG[i] as number) * w;
              sumB += (negB[i] as number) * w;
              normW += (dw[i] as number) * w;
            }
          }
        }
        const invNorm = normW > 1e-6 ? 1 / normW : 0;
        const di = rowBase + x * 4;
        dstHalf[di] = float32ToHalf(sumR * invNorm);
        dstHalf[di + 1] = float32ToHalf(sumG * invNorm);
        dstHalf[di + 2] = float32ToHalf(sumB * invNorm);
        dstHalf[di + 3] = 0x3c00;
      }
    }
  }
}

export interface PrefilteredEnvCubemapResult {
  readonly faceSize: number;
  readonly mipCount: number;
  readonly data: Uint8Array;
}

export interface EnvironmentCubemapTint {
  readonly specular: readonly [number, number, number];
  readonly diffuseTop: readonly [number, number, number];
  readonly diffuseBottom: readonly [number, number, number];
}

function applySpecularTintToHalfRange(
  half: Uint16Array,
  start: number,
  end: number,
  tint: readonly [number, number, number],
): void {
  const tr = tint[0];
  const tg = tint[1];
  const tb = tint[2];
  if (tr === 1 && tg === 1 && tb === 1) return;
  for (let i = start; i < end; i += 4) {
    half[i] = float32ToHalf(halfToFloat32(half[i] as number) * tr);
    half[i + 1] = float32ToHalf(halfToFloat32(half[i + 1] as number) * tg);
    half[i + 2] = float32ToHalf(halfToFloat32(half[i + 2] as number) * tb);
  }
}

function applyHemisphereTintToIrradianceMip(
  half: Uint16Array,
  mipOffset: number,
  size: number,
  top: readonly [number, number, number],
  bottom: readonly [number, number, number],
): void {
  const isUniformWhite =
    top[0] === 1 &&
    top[1] === 1 &&
    top[2] === 1 &&
    bottom[0] === 1 &&
    bottom[1] === 1 &&
    bottom[2] === 1;
  if (isUniformWhite) return;
  const invSize = 2 / size;
  const faceStride = size * size * 4;
  const dir = new Float64Array(3);
  for (let face = 0; face < 6; face++) {
    const faceBase = mipOffset + face * faceStride;
    for (let y = 0; y < size; y++) {
      const v = (y + 0.5) * invSize - 1;
      const rowBase = faceBase + y * size * 4;
      for (let x = 0; x < size; x++) {
        const u = (x + 0.5) * invSize - 1;
        writeCubemapFaceDir(face, u, v, dir);
        const rx = dir[0] as number;
        const ry = dir[1] as number;
        const rz = dir[2] as number;
        const ny = ry / Math.sqrt(rx * rx + ry * ry + rz * rz);
        const t = ny * 0.5 + 0.5;
        const tr = bottom[0] + (top[0] - bottom[0]) * t;
        const tg = bottom[1] + (top[1] - bottom[1]) * t;
        const tb = bottom[2] + (top[2] - bottom[2]) * t;
        const di = rowBase + x * 4;
        half[di] = float32ToHalf(halfToFloat32(half[di] as number) * tr);
        half[di + 1] = float32ToHalf(halfToFloat32(half[di + 1] as number) * tg);
        half[di + 2] = float32ToHalf(halfToFloat32(half[di + 2] as number) * tb);
      }
    }
  }
}

function prefilterSanitizedCubemapRgb(
  baseRgb: Float32Array,
  dim: number,
  tint?: EnvironmentCubemapTint,
): PrefilteredEnvCubemapResult {
  const pyramid = buildBoxPyramid(baseRgb, dim);

  // Stop at 4x4 for the coarsest mip (diffuse irradiance) when dim >= 16,
  // or allow 2x2 for tiny test cubemaps. Keeping irrMip >= 4x4 prevents
  // hemisphere over-smoothing on diffuse surfaces.
  const maxFullMips = Math.floor(Math.log2(dim)) + 1;
  const mipCount = dim >= 16 ? Math.max(3, maxFullMips - 2) : Math.max(2, maxFullMips);
  const specMaxMip = mipCount - 2;
  const irrMip = mipCount - 1;

  let totalHalfCount = 0;
  const mipOffsets = new Int32Array(mipCount);
  const mipSizes = new Int32Array(mipCount);
  for (let m = 0; m < mipCount; m++) {
    const s = Math.max(1, dim >> m);
    mipSizes[m] = s;
    mipOffsets[m] = totalHalfCount;
    totalHalfCount += 6 * s * s * 4;
  }

  const outU16 = new Uint16Array(totalHalfCount);

  // Mip 0: mirror reflection (sanitized copy of base cubemap).
  const baseTexels = 6 * dim * dim;
  for (let i = 0; i < baseTexels; i++) {
    const si = i * 3;
    const di = i * 4;
    outU16[di] = float32ToHalf(baseRgb[si] as number);
    outU16[di + 1] = float32ToHalf(baseRgb[si + 1] as number);
    outU16[di + 2] = float32ToHalf(baseRgb[si + 2] as number);
    outU16[di + 3] = 0x3c00;
  }

  // Band-limited ~16x16 paired source shared by rough specular mips (r >= 0.45) and diffuse irradiance.
  let pairedSrcMip = pyramid[pyramid.length - 1] as CubeMipLevel;
  for (let i = 0; i < pyramid.length; i++) {
    const lvl = pyramid[i] as CubeMipLevel;
    if (lvl.size <= 16) {
      pairedSrcMip = lvl;
      break;
    }
  }
  const pairedSource = buildPairedCubeSource(pairedSrcMip);

  // Specular GGX mips 1 .. specMaxMip:
  // Exact inverse of cubic mip mapping t = 1 - (1 - r)^3 used in shaders.ts:
  //   r(t) = 1 - cbrt(1 - t)
  // Compresses low-roughness mip 0->1 span (r_mip1 = 0.091 at dim=128, 0.072 at dim=256)
  // without extra cubemap VRAM.
  // - Sharp mips (r < 0.30): Cauchy-angle polar GGX quadrature covering full [0, 90 deg] tail.
  // - Mid/rough mips (r >= 0.30): deterministic paired solid-angle GGX integration over 16x16 source.
  for (let m = 1; m <= specMaxMip; m++) {
    const mSize = mipSizes[m] as number;
    const t = specMaxMip > 0 ? m / specMaxMip : 1;
    // Exact inverse of UE 5.8.1 ComputeReflectionCaptureMipFromRoughness t = r * (1.7 - 0.7 * r):
    //   r(t) = (1.7 - sqrt(2.89 - 2.8 * t)) / 1.4
    // At dim=128 (specMaxMip=4): r_mip = [0.000, 0.157, 0.343, 0.579, 1.000].
    // At dim=256 (specMaxMip=5): r_mip = [0.000, 0.124, 0.264, 0.427, 0.635, 1.000].
    const roughness = t >= 1 ? 1 : (1.7 - Math.sqrt(Math.max(2.89 - 2.8 * t, 0))) / 1.4;
    if (roughness >= 0.3) {
      convolveGgxSolidAngleMip(pairedSource, mSize, roughness, outU16, mipOffsets[m] as number);
    } else {
      const nRings = roughness < 0.15 ? 10 : 12;
      const nPhi = 12;
      convolveGgxMip(pyramid, mSize, roughness, nRings, nPhi, outU16, mipOffsets[m] as number);
    }
  }

  // Diffuse irradiance mip (irrMip): cosine-weighted hemisphere integral (roughness = 1.0).
  const irrOffset = mipOffsets[irrMip] as number;
  const irrSize = mipSizes[irrMip] as number;
  convolveGgxSolidAngleMip(pairedSource, irrSize, 1.0, outU16, irrOffset);
  if (tint !== undefined) {
    applySpecularTintToHalfRange(outU16, 0, irrOffset, tint.specular);
    applyHemisphereTintToIrradianceMip(
      outU16,
      irrOffset,
      irrSize,
      tint.diffuseTop,
      tint.diffuseBottom,
    );
  }

  return {
    faceSize: dim,
    mipCount,
    data: new Uint8Array(outU16.buffer, outU16.byteOffset, outU16.byteLength),
  };
}

/**
 * Prefilters a base 6-face linear RGB Float32 cubemap (3 floats/texel, `+X, -X, +Y, -Y, +Z, -Z`)
 * directly into a packed multi-mip RGBA16F PMREM cubemap without an intermediate FP16 round-trip.
 */
export function prefilterEnvironmentCubemapRgb32f(
  baseRgb32f: Float32Array,
  faceSize: number,
  tint?: EnvironmentCubemapTint,
): PrefilteredEnvCubemapResult {
  const dim = Math.max(4, 1 << Math.floor(Math.log2(Math.max(4, Math.floor(faceSize)))));
  return prefilterSanitizedCubemapRgb(sanitizeBaseCubeRgb32f(baseRgb32f, dim), dim, tint);
}

/**
 * Prefilters a base 6-face RGBA16F cubemap into a packed multi-mip PMREM cubemap:
 *   - mip 0 .. (mipCount - 2): GGX specular radiance for roughness 0.0 .. 1.0
 *   - mip (mipCount - 1): cosine-weighted Lambertian diffuse irradiance E(N) / pi
 *
 * Output bytes are ordered mip-outer, 6 WebGPU faces inner (`+X, -X, +Y, -Y, +Z, -Z`),
 * matching `RhiPhysicalExecutor.createTexture(..., initialBytes)` with `generateMips: false`.
 */
export function prefilterEnvironmentCubemapRgba16f(
  baseRgba16fBytes: Uint8Array | Uint16Array,
  faceSize: number,
): PrefilteredEnvCubemapResult {
  const dim = Math.max(4, 1 << Math.floor(Math.log2(Math.max(4, Math.floor(faceSize)))));
  const baseU16 =
    baseRgba16fBytes instanceof Uint16Array
      ? baseRgba16fBytes
      : new Uint16Array(
          baseRgba16fBytes.buffer,
          baseRgba16fBytes.byteOffset,
          baseRgba16fBytes.byteLength >>> 1,
        );
  return prefilterSanitizedCubemapRgb(decodeBaseCubeRgb(baseU16, dim), dim);
}
