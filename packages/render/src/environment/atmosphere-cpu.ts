// CPU spherical Rayleigh + Mie + Ozone physical atmosphere optics for KernelRenderHost:
//   - Direct solar ground transmittance attenuation on the primary DirectionalLight
//   - Medium-cached Transmittance (128x32) + Multiple-Scattering (16x16) LUTs matching dev.3
//   - Distant isotropic sky light (64 Fibonacci directions) & ground solar in-scattering for Fog
//   - Procedural Atmosphere Sky cubemap synthesis feeding PMREM IBL when Skylight omits `equirect`
// Formulas match `@forgeax/engine-shader` `atmosphere-optics.wgsl`, `atmosphere-table-kernels.wgsl`,
// `atmosphere-compose.wgsl`, and `fog.wgsl`.

import type { World } from '@forgeax/engine-ecs';
import type {
  KernelStandardFogInput,
  KernelStandardLightInput,
} from '@forgeax/engine-render-kernel';
import { GlobalTransform, Transform } from '@forgeax/engine-scene';
import { Atmosphere } from '../components/atmosphere';
import { DirectionalLight } from '../components/directional-light';
import type { AtmosphereParameters } from '../extract/environment';
import { groundSolarTransmittance } from './ground-solar';

const PI = Math.PI;
const INV_PI = 1 / PI;
const INV_4_PI = 1 / (4 * PI);
const GOLDEN_ANGLE = 2.399963229728653;

const TRANS_W = 128;
const TRANS_H = 32;
const TRANS_STEPS = 64;
const MULTI_W = 16;
const MULTI_H = 16;
const MULTI_DIRS = 32;
const MULTI_STEPS = 16;
const SKY_CUBE_STEPS = 32;
const DISTANT_DIRS = 64;
const DISTANT_STEPS = 32;
const ATMOSPHERE_NIGHT_SHADOW_EXTINCTION_SIN = Math.sin((-3 * Math.PI) / 180);

export interface ExtractedAtmosphereState {
  readonly params: AtmosphereParameters;
  readonly hasSun: boolean;
  /** Unit vector pointing TOWARD the sun (`-normalize(DirectionalLight.direction)`). */
  readonly towardSun: readonly [number, number, number];
  /** Authored unattenuated primary directional light color (linear RGB). */
  readonly sunColor: readonly [number, number, number];
  /** Authored unattenuated primary directional light intensity. */
  readonly sunIntensity: number;
}

interface MediumKm {
  readonly r0: number;
  readonly atmoH: number;
  readonly topR: number;
  readonly hSpan: number;
  readonly rayleighR: number;
  readonly rayleighG: number;
  readonly rayleighB: number;
  readonly invRayleighH: number;
  readonly mieScat: number;
  readonly mieExt: number;
  readonly invMieH: number;
  readonly mieG: number;
  readonly absR: number;
  readonly absG: number;
  readonly absB: number;
  readonly absPeak: number;
  readonly invAbsHalfW: number;
  readonly groundR: number;
  readonly groundG: number;
  readonly groundB: number;
  readonly msScale: number;
  readonly originX: number;
  readonly originY: number;
  readonly originZ: number;
}

interface CpuAtmosphereTables {
  readonly key: string;
  readonly trans: Float32Array;
  readonly multi: Float32Array;
}

function clampFinite(
  value: number | undefined,
  min: number,
  max: number,
  fallback: number,
): number {
  if (value === undefined || !Number.isFinite(value)) return fallback;
  return value < min ? min : value > max ? max : value;
}

function readTuple3(
  src: ArrayLike<number> | undefined,
  min: number,
  max: number,
  fb: readonly [number, number, number],
): [number, number, number] {
  return [
    clampFinite(src?.[0], min, max, fb[0]),
    clampFinite(src?.[1], min, max, fb[1]),
    clampFinite(src?.[2], min, max, fb[2]),
  ];
}

function isIdentityMat4(m: ArrayLike<number>): boolean {
  return (
    m[0] === 1 &&
    m[5] === 1 &&
    m[10] === 1 &&
    m[15] === 1 &&
    m[12] === 0 &&
    m[13] === 0 &&
    m[14] === 0 &&
    m[1] === 0 &&
    m[2] === 0 &&
    m[4] === 0 &&
    m[6] === 0 &&
    m[8] === 0 &&
    m[9] === 0
  );
}

function resolveObserverAtOrigin(
  r0: number,
  groundOrigin: readonly [number, number, number],
): readonly [number, number, number] {
  const px = -groundOrigin[0] * 0.001;
  const py = r0 - groundOrigin[1] * 0.001;
  const pz = -groundOrigin[2] * 0.001;
  const radius = Math.hypot(px, py, pz);
  if (radius <= 0.0001) return [0, r0 + 0.001, 0];
  const scale = Math.max(radius, r0 + 0.001) / radius;
  return [px * scale, py * scale, pz * scale];
}

function toMediumKm(p: AtmosphereParameters): MediumKm {
  const r0 = Math.max(1e-3, p.planetRadius * 0.001);
  const atmoH = Math.max(1e-3, p.atmosphereHeight * 0.001);
  const topR = r0 + atmoH;
  const mieScat = Math.max(0, p.mieScattering * 1000);
  const mieAbs = Math.max(0, p.mieAbsorption * 1000);
  const obs = resolveObserverAtOrigin(r0, p.groundOrigin);
  return {
    r0,
    atmoH,
    topR,
    hSpan: Math.sqrt((topR - r0) * (topR + r0)),
    rayleighR: Math.max(0, p.rayleighScattering[0] * 1000),
    rayleighG: Math.max(0, p.rayleighScattering[1] * 1000),
    rayleighB: Math.max(0, p.rayleighScattering[2] * 1000),
    invRayleighH: 1 / Math.max(1e-3, p.rayleighScaleHeight * 0.001),
    mieScat,
    mieExt: mieScat + mieAbs,
    invMieH: 1 / Math.max(1e-3, p.mieScaleHeight * 0.001),
    mieG: clampFinite(p.mieAnisotropy, -0.99, 0.99, 0.8),
    absR: Math.max(0, p.absorption[0] * 1000),
    absG: Math.max(0, p.absorption[1] * 1000),
    absB: Math.max(0, p.absorption[2] * 1000),
    absPeak: Math.max(0, p.absorptionPeakHeight * 0.001),
    invAbsHalfW: 1 / Math.max(1e-3, p.absorptionHalfWidth * 0.001),
    groundR: clampFinite(p.groundAlbedo[0], 0, 1, 0.4),
    groundG: clampFinite(p.groundAlbedo[1], 0, 1, 0.4),
    groundB: clampFinite(p.groundAlbedo[2], 0, 1, 0.4),
    msScale: Math.max(0, p.multipleScattering),
    originX: obs[0],
    originY: obs[1],
    originZ: obs[2],
  };
}

function mediumCacheKey(m: MediumKm): string {
  return [
    m.r0,
    m.atmoH,
    m.rayleighR,
    m.rayleighG,
    m.rayleighB,
    m.invRayleighH,
    m.mieScat,
    m.mieExt,
    m.invMieH,
    m.absR,
    m.absG,
    m.absB,
    m.absPeak,
    m.invAbsHalfW,
    m.groundR,
    m.groundG,
    m.groundB,
  ].join('|');
}

/** Scattered sky light uses sun luminance (preserving neutral hues verbatim). */
export function atmosphereSunLuminance(
  light: readonly [number, number, number],
): [number, number, number] {
  const r = Math.max(0, light[0]);
  const g = Math.max(0, light[1]);
  const b = Math.max(0, light[2]);
  if (r === g && g === b) return [r, g, b];
  const lum = r * 0.2126 + g * 0.7152 + b * 0.0722;
  return [lum, lum, lum];
}

function readPrimarySun(world: World): {
  readonly hasSun: boolean;
  readonly towardSun: readonly [number, number, number];
  readonly sunColor: readonly [number, number, number];
  readonly sunIntensity: number;
} {
  let found = false;
  let foundShadow = false;
  let dx = 0;
  let dy = -1;
  let dz = 0;
  let cr = 1;
  let cg = 1;
  let cb = 1;
  let intensity = 0;
  const q = world.query({ read: [DirectionalLight] });
  if (q.ok) {
    q.value.forEach((row) => {
      const l = row.get(DirectionalLight);
      const isShadow = l.castShadow === true;
      if (found && (foundShadow || !isShadow)) return;
      found = true;
      foundShadow = isShadow;
      dx = l.direction[0] ?? 0;
      dy = l.direction[1] ?? -1;
      dz = l.direction[2] ?? 0;
      cr = clampFinite(l.color[0], 0, 1e6, 1);
      cg = clampFinite(l.color[1], 0, 1e6, 1);
      cb = clampFinite(l.color[2], 0, 1e6, 1);
      intensity = clampFinite(l.intensity, 0, 1e6, 1);
    });
  }
  const len = Math.hypot(dx, dy, dz);
  const towardSun: [number, number, number] =
    len > 1e-6 ? [-dx / len || 0, -dy / len || 0, -dz / len || 0] : [0, 1, 0];
  return { hasSun: found, towardSun, sunColor: [cr, cg, cb], sunIntensity: intensity };
}

function resolveGroundOrigin(
  gt: { readonly world?: ArrayLike<number> | undefined } | undefined,
  tr: { readonly pos?: ArrayLike<number> | undefined } | undefined,
): [number, number, number] {
  if (gt?.world !== undefined && gt.world.length >= 15 && !isIdentityMat4(gt.world)) {
    return [gt.world[12] ?? 0, gt.world[13] ?? 0, gt.world[14] ?? 0];
  }
  if (tr?.pos !== undefined) {
    return [tr.pos[0] ?? 0, tr.pos[1] ?? 0, tr.pos[2] ?? 0];
  }
  if (gt?.world !== undefined && gt.world.length >= 15) {
    return [gt.world[12] ?? 0, gt.world[13] ?? 0, gt.world[14] ?? 0];
  }
  return [0, 0, 0];
}

/** Extracts the active ECS `Atmosphere` and its driving primary `DirectionalLight`. */
export function extractAtmosphereState(world: World): ExtractedAtmosphereState | undefined {
  let params: AtmosphereParameters | undefined;
  const q = world.query({ read: [Atmosphere], optional: [GlobalTransform, Transform] });
  if (q.ok) {
    q.value.forEach((row) => {
      if (params !== undefined) return;
      const a = row.get(Atmosphere);
      params = {
        backgroundOnly: a.backgroundOnly === true,
        planetRadius: clampFinite(a.planetRadius, 1, 1e9, 6_360_000),
        atmosphereHeight: clampFinite(a.atmosphereHeight, 1, 1e8, 60_000),
        groundOrigin: resolveGroundOrigin(row.get(GlobalTransform), row.get(Transform)),
        capturePosition: [0, 0, 0],
        rayleighScattering: readTuple3(a.rayleighScattering, 0, 1, [5.802e-6, 13.558e-6, 33.1e-6]),
        rayleighScaleHeight: clampFinite(a.rayleighScaleHeight, 1, 1e8, 8_000),
        mieScattering: clampFinite(a.mieScattering, 0, 1, 3.996e-6),
        mieAbsorption: clampFinite(a.mieAbsorption, 0, 1, 0.444e-6),
        mieScaleHeight: clampFinite(a.mieScaleHeight, 1, 1e8, 1_200),
        mieAnisotropy: clampFinite(a.mieAnisotropy, -0.99, 0.99, 0.8),
        absorption: readTuple3(a.absorption, 0, 1, [0.65e-6, 1.881e-6, 0.085e-6]),
        absorptionPeakHeight: clampFinite(a.absorptionPeakHeight, 0, 1e8, 25_000),
        absorptionHalfWidth: clampFinite(a.absorptionHalfWidth, 1, 1e8, 15_000),
        groundAlbedo: readTuple3(a.groundAlbedo, 0, 1, [0.4, 0.4, 0.4]),
        multipleScattering: clampFinite(a.multipleScattering, 0, 2, 1),
        transmittanceMinLightElevationDegrees: clampFinite(
          a.transmittanceMinLightElevationDegrees,
          -90,
          90,
          -90,
        ),
        sunAngularRadius: clampFinite(a.sunAngularRadius, 0, 0.1, 0.004675),
        aerialPerspectiveStart: clampFinite(a.aerialPerspectiveStart, 0, 1e8, 0),
        aerialPerspectiveDistanceScale: clampFinite(a.aerialPerspectiveDistanceScale, 0, 10, 1),
        ...(a.aerialPerspectiveShadows === false ? { aerialPerspectiveShadows: false } : {}),
        ...(a.aerialPerspectiveFarShadowOnly === true
          ? { aerialPerspectiveFarShadowOnly: true }
          : {}),
        ...(typeof a.skyCaptureMinAngleDeg === 'number' &&
        Number.isFinite(a.skyCaptureMinAngleDeg) &&
        a.skyCaptureMinAngleDeg > 0
          ? { skyCaptureMinAngleDeg: clampFinite(a.skyCaptureMinAngleDeg, 0, 180, 0) }
          : {}),
        ...(typeof a.skyCaptureMaxDeferSeconds === 'number' &&
        Number.isFinite(a.skyCaptureMaxDeferSeconds) &&
        a.skyCaptureMaxDeferSeconds > 0
          ? { skyCaptureMaxDeferSeconds: clampFinite(a.skyCaptureMaxDeferSeconds, 0, 3600, 0) }
          : {}),
        ...(a.cullSunShadowBelowHorizon === true ? { cullSunShadowBelowHorizon: true } : {}),
      };
    });
  }
  if (params === undefined) return undefined;
  return { params, ...readPrimarySun(world) };
}

function intersectSphereDist(
  px: number,
  py: number,
  pz: number,
  dx: number,
  dy: number,
  dz: number,
  radius: number,
  out: Float64Array,
): boolean {
  const b = px * dx + py * dy + pz * dz;
  const lenP = Math.hypot(px, py, pz);
  const c = (lenP - radius) * (lenP + radius);
  const disc = b * b - c;
  if (disc < 0) return false;
  const root = Math.sqrt(disc);
  out[0] = -b - root;
  out[1] = -b + root;
  return true;
}

function segmentIntegral(ext: number, dist: number): number {
  const x = ext * dist;
  if (x < 0.001) return dist * (1 - x * 0.5 + (x * x) / 6);
  return (1 - Math.exp(-x)) / Math.max(ext, 1e-20);
}

function sampleBilinearRgb(
  table: Float32Array,
  w: number,
  h: number,
  u: number,
  v: number,
  outRgb: Float64Array,
): void {
  const cu = u < 0 ? 0 : u > 1 ? 1 : u;
  const cv = v < 0 ? 0 : v > 1 ? 1 : v;
  const fx = cu * (w - 1);
  const fy = cv * (h - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = x0 + 1 < w ? x0 + 1 : w - 1;
  const y1 = y0 + 1 < h ? y0 + 1 : h - 1;
  const tx = fx - x0;
  const ty = fy - y0;
  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;
  const i00 = (y0 * w + x0) * 3;
  const i10 = (y0 * w + x1) * 3;
  const i01 = (y1 * w + x0) * 3;
  const i11 = (y1 * w + x1) * 3;
  outRgb[0] =
    (table[i00] as number) * w00 +
    (table[i10] as number) * w10 +
    (table[i01] as number) * w01 +
    (table[i11] as number) * w11;
  outRgb[1] =
    (table[i00 + 1] as number) * w00 +
    (table[i10 + 1] as number) * w10 +
    (table[i01 + 1] as number) * w01 +
    (table[i11 + 1] as number) * w11;
  outRgb[2] =
    (table[i00 + 2] as number) * w00 +
    (table[i10 + 2] as number) * w10 +
    (table[i01 + 2] as number) * w01 +
    (table[i11 + 2] as number) * w11;
}

function buildTransmittanceTable(m: MediumKm): Float32Array {
  const table = new Float32Array(TRANS_W * TRANS_H * 3);
  const sphere = new Float64Array(2);
  const invW = 1 / (TRANS_W - 1);
  const invH = 1 / (TRANS_H - 1);
  const invSteps = 1 / TRANS_STEPS;
  for (let y = 0; y < TRANS_H; y++) {
    const rho = m.hSpan * (y * invH);
    const radius = Math.sqrt(rho * rho + m.r0 * m.r0);
    const dMin = m.topR - radius;
    const dMax = rho + m.hSpan;
    const topDiffSq = (m.topR - radius) * (m.topR + radius);
    const rowBase = y * TRANS_W * 3;
    for (let x = 0; x < TRANS_W; x++) {
      const u = x * invW;
      const dist = dMin + (dMax - dMin) * u;
      let mu = 1;
      if (dist > 1e-5) {
        const raw = (topDiffSq - dist * dist) / Math.max(2 * radius * dist, 1e-8);
        mu = raw < -1 ? -1 : raw > 1 ? 1 : raw;
      }
      const dx = Math.sqrt(Math.max(1 - mu * mu, 0));
      const dy = mu;
      let step = 0;
      if (intersectSphereDist(0, radius, 0, dx, dy, 0, m.topR, sphere)) {
        step = Math.max(sphere[1] as number, 0) * invSteps;
      }
      let tauR = 0;
      let tauG = 0;
      let tauB = 0;
      for (let i = 0; i < TRANS_STEPS; i++) {
        const t = (i + 0.5) * step;
        const h = Math.max(0, Math.hypot(dx * t, radius + dy * t) - m.r0);
        const dr = Math.exp(-h * m.invRayleighH);
        const dm = Math.exp(-h * m.invMieH);
        const da = Math.max(0, 1 - Math.abs(h - m.absPeak) * m.invAbsHalfW);
        const mieE = m.mieExt * dm;
        tauR += (m.rayleighR * dr + mieE + m.absR * da) * step;
        tauG += (m.rayleighG * dr + mieE + m.absG * da) * step;
        tauB += (m.rayleighB * dr + mieE + m.absB * da) * step;
      }
      const idx = rowBase + x * 3;
      table[idx] = Math.exp(-tauR);
      table[idx + 1] = Math.exp(-tauG);
      table[idx + 2] = Math.exp(-tauB);
    }
  }
  return table;
}

function sampleSolarTransmittanceLut(
  transTable: Float32Array,
  m: MediumKm,
  px: number,
  py: number,
  pz: number,
  sx: number,
  sy: number,
  sz: number,
  sphere: Float64Array,
  outRgb: Float64Array,
): void {
  const rad = Math.hypot(px, py, pz);
  if (rad <= m.r0) {
    if (rad < m.r0 || px * sx + py * sy + pz * sz < 0) {
      outRgb[0] = outRgb[1] = outRgb[2] = 0;
      return;
    }
  } else if (
    intersectSphereDist(px, py, pz, sx, sy, sz, m.r0, sphere) &&
    ((sphere[0] as number) > 0 || (sphere[1] as number) > 0)
  ) {
    outRgb[0] = outRgb[1] = outRgb[2] = 0;
    return;
  }
  let qx = px;
  let qy = py;
  let qz = pz;
  let qRad = rad;
  if (qRad > m.topR) {
    if (!intersectSphereDist(qx, qy, qz, sx, sy, sz, m.topR, sphere) || (sphere[0] as number) < 0) {
      outRgb[0] = outRgb[1] = outRgb[2] = 1;
      return;
    }
    const enter = sphere[0] as number;
    qx += sx * enter;
    qy += sy * enter;
    qz += sz * enter;
    qRad = Math.hypot(qx, qy, qz);
  }
  const clampedR = qRad < m.r0 ? m.r0 : qRad > m.topR ? m.topR : qRad;
  const mu = (qx * sx + qy * sy + qz * sz) / Math.max(qRad, 0.0001);
  const rho = Math.sqrt(Math.max((clampedR - m.r0) * (clampedR + m.r0), 0));
  const dist = Math.max(
    -clampedR * mu +
      Math.sqrt(
        Math.max(clampedR * clampedR * mu * mu + (m.topR - clampedR) * (m.topR + clampedR), 0),
      ),
    0,
  );
  const dMin = m.topR - clampedR;
  const dMax = rho + m.hSpan;
  const u = (dist - dMin) / Math.max(dMax - dMin, 1e-5);
  const v = rho / Math.max(m.hSpan, 1e-5);
  sampleBilinearRgb(transTable, TRANS_W, TRANS_H, u, v, outRgb);
}

function accumulateMultiScatteringRay(
  m: MediumKm,
  transTable: Float32Array,
  oy: number,
  dx: number,
  dy: number,
  dz: number,
  sx: number,
  sy: number,
  sphere: Float64Array,
  solar: Float64Array,
  outAccum: Float64Array,
): void {
  if (!intersectSphereDist(0, oy, 0, dx, dy, dz, m.topR, sphere)) return;
  const topFar = sphere[1] as number;
  if (topFar <= 0) return;
  const start = Math.max(0, sphere[0] as number);
  let end = topFar;
  if (intersectSphereDist(0, oy, 0, dx, dy, dz, m.r0, sphere) && (sphere[0] as number) >= 0) {
    end = Math.min(end, sphere[0] as number);
  }
  const step = Math.max(0, end - start) / MULTI_STEPS;
  if (step <= 0) return;

  let thrR = 1;
  let thrG = 1;
  let thrB = 1;
  let rLightR = 0;
  let rLightG = 0;
  let rLightB = 0;
  let rFbR = 0;
  let rFbG = 0;
  let rFbB = 0;
  for (let i = 0; i < MULTI_STEPS; i++) {
    const t = start + (i + 0.5) * step;
    const px = dx * t;
    const py = oy + dy * t;
    const pz = dz * t;
    const h = Math.max(0, Math.hypot(px, py, pz) - m.r0);
    const dr = Math.exp(-h * m.invRayleighH);
    const dm = Math.exp(-h * m.invMieH);
    const da = Math.max(0, 1 - Math.abs(h - m.absPeak) * m.invAbsHalfW);
    const mS = m.mieScat * dm;
    const mE = m.mieExt * dm;
    const scR = m.rayleighR * dr + mS;
    const scG = m.rayleighG * dr + mS;
    const scB = m.rayleighB * dr + mS;
    const extR = m.rayleighR * dr + mE + m.absR * da;
    const extG = m.rayleighG * dr + mE + m.absG * da;
    const extB = m.rayleighB * dr + mE + m.absB * da;
    const wR = thrR * segmentIntegral(extR, step) * scR;
    const wG = thrG * segmentIntegral(extG, step) * scG;
    const wB = thrB * segmentIntegral(extB, step) * scB;
    sampleSolarTransmittanceLut(transTable, m, px, py, pz, sx, sy, 0, sphere, solar);
    rLightR += wR * (solar[0] as number) * INV_4_PI;
    rLightG += wG * (solar[1] as number) * INV_4_PI;
    rLightB += wB * (solar[2] as number) * INV_4_PI;
    rFbR += wR;
    rFbG += wG;
    rFbB += wB;
    thrR *= Math.exp(-extR * step);
    thrG *= Math.exp(-extG * step);
    thrB *= Math.exp(-extB * step);
  }
  const hx = dx * end;
  const hy = oy + dy * end;
  const hz = dz * end;
  const hLen = Math.hypot(hx, hy, hz);
  if (hLen <= m.r0 + 0.005 && hLen > 1e-6) {
    const invH = 1 / hLen;
    const nx = hx * invH;
    const ny = hy * invH;
    const nz = hz * invH;
    const nDotS = Math.max(0, nx * sx + ny * sy);
    if (nDotS > 0) {
      const rSurf = m.r0 + 0.001;
      sampleSolarTransmittanceLut(
        transTable,
        m,
        nx * rSurf,
        ny * rSurf,
        nz * rSurf,
        sx,
        sy,
        0,
        sphere,
        solar,
      );
      const k = nDotS * INV_PI;
      rLightR += thrR * m.groundR * k * (solar[0] as number);
      rLightG += thrG * m.groundG * k * (solar[1] as number);
      rLightB += thrB * m.groundB * k * (solar[2] as number);
    }
  }
  outAccum[0] = (outAccum[0] as number) + rLightR;
  outAccum[1] = (outAccum[1] as number) + rLightG;
  outAccum[2] = (outAccum[2] as number) + rLightB;
  outAccum[3] = (outAccum[3] as number) + rFbR;
  outAccum[4] = (outAccum[4] as number) + rFbG;
  outAccum[5] = (outAccum[5] as number) + rFbB;
}

function buildMultipleScatteringTable(m: MediumKm, transTable: Float32Array): Float32Array {
  const table = new Float32Array(MULTI_W * MULTI_H * 3);
  const sphere = new Float64Array(2);
  const solar = new Float64Array(3);
  const accum = new Float64Array(6);
  const invW = 1 / (MULTI_W - 1);
  const invH = 1 / (MULTI_H - 1);
  const invDirs = 1 / MULTI_DIRS;
  for (let y = 0; y < MULTI_H; y++) {
    const oy = m.r0 + Math.max(0.001, y * invH * m.atmoH);
    const rowBase = y * MULTI_W * 3;
    for (let x = 0; x < MULTI_W; x++) {
      const mu = x * invW * 2 - 1;
      const sx = Math.sqrt(Math.max(1 - mu * mu, 0));
      const sy = mu;
      accum.fill(0);
      for (let a = 0; a < MULTI_DIRS; a++) {
        const dy = 1 - 2 * (a + 0.5) * invDirs;
        const phi = a * GOLDEN_ANGLE;
        const rad = Math.sqrt(Math.max(1 - dy * dy, 0));
        accumulateMultiScatteringRay(
          m,
          transTable,
          oy,
          rad * Math.cos(phi),
          dy,
          rad * Math.sin(phi),
          sx,
          sy,
          sphere,
          solar,
          accum,
        );
      }
      const idx = rowBase + x * 3;
      for (let c = 0; c < 3; c++) {
        const lum = (accum[c] as number) * invDirs;
        const rawFb = (accum[3 + c] as number) * invDirs;
        const r = rawFb < 0 ? 0 : rawFb > 1 ? 1 : rawFb;
        const r2 = r * r;
        table[idx + c] = lum * (1 + r + r2 + r2 * r + r2 * r2);
      }
    }
  }
  return table;
}

let cachedTables: CpuAtmosphereTables | undefined;

function getCpuAtmosphereTables(m: MediumKm): CpuAtmosphereTables {
  const key = mediumCacheKey(m);
  if (cachedTables !== undefined && cachedTables.key === key) return cachedTables;
  const trans = buildTransmittanceTable(m);
  const multi = buildMultipleScatteringTable(m, trans);
  cachedTables = { key, trans, multi };
  return cachedTables;
}

function integrateAtmosphereRayCpu(
  tables: CpuAtmosphereTables,
  m: MediumKm,
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  sx: number,
  sy: number,
  sz: number,
  phaseR: number,
  phaseM: number,
  steps: number,
  sphereScratch: Float64Array,
  solarScratch: Float64Array,
  multiScratch: Float64Array,
  outRgb: Float64Array,
): void {
  outRgb[0] = outRgb[1] = outRgb[2] = 0;
  if (!intersectSphereDist(ox, oy, oz, dx, dy, dz, m.topR, sphereScratch)) return;
  const topFar = sphereScratch[1] as number;
  if (topFar <= 0) return;
  const start = Math.max(0, sphereScratch[0] as number);
  let end = topFar;
  if (
    intersectSphereDist(ox, oy, oz, dx, dy, dz, m.r0, sphereScratch) &&
    (sphereScratch[0] as number) >= 0
  ) {
    end = Math.min(end, sphereScratch[0] as number);
  }
  const segLen = end - start;
  if (segLen <= 0) return;

  let lumR = 0;
  let lumG = 0;
  let lumB = 0;
  let thrR = 1;
  let thrG = 1;
  let thrB = 1;
  const invSteps = 1 / steps;
  const invAtmoH = 1 / m.atmoH;
  for (let i = 0; i < steps; i++) {
    const t0 = i * invSteps;
    const t1 = (i + 1) * invSteps;
    const b0 = t0 * t0 * segLen;
    const b1 = t1 * t1 * segLen;
    const step = b1 - b0;
    const dist = start + b0 + step * 0.5;
    const px = ox + dx * dist;
    const py = oy + dy * dist;
    const pz = oz + dz * dist;
    const lenP = Math.hypot(px, py, pz);
    const h = Math.max(0, lenP - m.r0);
    const dr = Math.exp(-h * m.invRayleighH);
    const dm = Math.exp(-h * m.invMieH);
    const da = Math.max(0, 1 - Math.abs(h - m.absPeak) * m.invAbsHalfW);
    const rR = m.rayleighR * dr;
    const rG = m.rayleighG * dr;
    const rB = m.rayleighB * dr;
    const mS = m.mieScat * dm;
    const mE = m.mieExt * dm;
    const extR = rR + mE + m.absR * da;
    const extG = rG + mE + m.absG * da;
    const extB = rB + mE + m.absB * da;

    sampleSolarTransmittanceLut(
      tables.trans,
      m,
      px,
      py,
      pz,
      sx,
      sy,
      sz,
      sphereScratch,
      solarScratch,
    );
    const muS = lenP > 1e-6 ? (px * sx + py * sy + pz * sz) / lenP : 0;
    sampleBilinearRgb(tables.multi, MULTI_W, MULTI_H, muS * 0.5 + 0.5, h * invAtmoH, multiScratch);
    const msR = (multiScratch[0] as number) * m.msScale;
    const msG = (multiScratch[1] as number) * m.msScale;
    const msB = (multiScratch[2] as number) * m.msScale;
    const srcR = (solarScratch[0] as number) * (rR * phaseR + mS * phaseM) + msR * (rR + mS);
    const srcG = (solarScratch[1] as number) * (rG * phaseR + mS * phaseM) + msG * (rG + mS);
    const srcB = (solarScratch[2] as number) * (rB * phaseR + mS * phaseM) + msB * (rB + mS);
    lumR += thrR * srcR * segmentIntegral(extR, step);
    lumG += thrG * srcG * segmentIntegral(extG, step);
    lumB += thrB * srcB * segmentIntegral(extB, step);
    thrR *= Math.exp(-extR * step);
    thrG *= Math.exp(-extG * step);
    thrB *= Math.exp(-extB * step);
  }
  outRgb[0] = lumR;
  outRgb[1] = lumG;
  outRgb[2] = lumB;
}

function writeCubeFaceDir(face: number, u: number, v: number, out: Float64Array): void {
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

/**
 * Evaluates a 6-face linear RGB Float32 Atmosphere sky cubemap (without the solar disc)
 * ready for `prefilterEnvironmentCubemapRgb32f`.
 */
export function evaluateAtmosphereSkyCubemapRgb32f(
  params: AtmosphereParameters,
  towardSun: readonly [number, number, number],
  skyLightRgb: readonly [number, number, number],
  faceSize = 32,
): Float32Array {
  const out = new Float32Array(6 * faceSize * faceSize * 3);
  const lr = Math.max(0, skyLightRgb[0]);
  const lg = Math.max(0, skyLightRgb[1]);
  const lb = Math.max(0, skyLightRgb[2]);
  if (lr <= 0 && lg <= 0 && lb <= 0) return out;

  const m = toMediumKm(params);
  const tables = getCpuAtmosphereTables(m);
  const sLen = Math.hypot(towardSun[0], towardSun[1], towardSun[2]);
  const sx = sLen > 1e-6 ? towardSun[0] / sLen : 0;
  const sy = sLen > 1e-6 ? towardSun[1] / sLen : 1;
  const sz = sLen > 1e-6 ? towardSun[2] / sLen : 0;
  const g = m.mieG;
  const g2 = g * g;
  const mieNum = (1 - g2) * INV_4_PI;
  const rayK = 3 / (16 * PI);

  const invSize = 2 / faceSize;
  const dir = new Float64Array(3);
  const sphereScratch = new Float64Array(2);
  const solarScratch = new Float64Array(3);
  const multiScratch = new Float64Array(3);
  const rayRgb = new Float64Array(3);

  for (let face = 0; face < 6; face++) {
    const faceBase = face * faceSize * faceSize * 3;
    for (let y = 0; y < faceSize; y++) {
      const v = (y + 0.5) * invSize - 1;
      const rowBase = faceBase + y * faceSize * 3;
      for (let x = 0; x < faceSize; x++) {
        const u = (x + 0.5) * invSize - 1;
        writeCubeFaceDir(face, u, v, dir);
        const rx = dir[0] as number;
        const ry = dir[1] as number;
        const rz = dir[2] as number;
        const invLen = 1 / Math.hypot(rx, ry, rz);
        const dx = rx * invLen;
        const dy = ry * invLen;
        const dz = rz * invLen;
        const mu = dx * sx + dy * sy + dz * sz;
        const phaseR = rayK * (1 + mu * mu);
        const denom = Math.max(1 + g2 - 2 * g * mu, 1e-4);
        const phaseM = mieNum / (denom * Math.sqrt(denom));
        integrateAtmosphereRayCpu(
          tables,
          m,
          m.originX,
          m.originY,
          m.originZ,
          dx,
          dy,
          dz,
          sx,
          sy,
          sz,
          phaseR,
          phaseM,
          SKY_CUBE_STEPS,
          sphereScratch,
          solarScratch,
          multiScratch,
          rayRgb,
        );
        const di = rowBase + x * 3;
        out[di] = (rayRgb[0] as number) * lr;
        out[di + 1] = (rayRgb[1] as number) * lg;
        out[di + 2] = (rayRgb[2] as number) * lb;
      }
    }
  }
  return out;
}

let cachedDistantKey = '';
let cachedDistantRgb: readonly [number, number, number] = [0, 0, 0];

/** Quantized medium-only key for Atmosphere sky-capture coalescing. */
export function atmosphereMediumKey(params: AtmosphereParameters): string {
  return [
    Math.round(params.planetRadius),
    Math.round(params.atmosphereHeight),
    Math.round(params.groundOrigin[0]),
    Math.round(params.groundOrigin[1]),
    Math.round(params.groundOrigin[2]),
    params.rayleighScattering.map((v) => v.toExponential(2)).join(','),
    Math.round(params.rayleighScaleHeight),
    params.mieScattering.toExponential(2),
    params.mieAbsorption.toExponential(2),
    Math.round(params.mieScaleHeight),
    Math.round(params.mieAnisotropy * 100),
    params.absorption.map((v) => v.toExponential(2)).join(','),
    Math.round(params.absorptionPeakHeight),
    Math.round(params.absorptionHalfWidth),
    params.groundAlbedo.map((v) => Math.round(v * 100)).join(','),
    Math.round(params.multipleScattering * 100),
  ].join('|');
}

/** Quantized cache key for Atmosphere + Sun + Skylight IBL / distant-sky memoization. */
export function atmosphereQuantizedKey(
  params: AtmosphereParameters,
  towardSun: readonly [number, number, number],
  skyLightRgb: readonly [number, number, number],
): string {
  const qDir = (v: number) => Math.round(v * 40);
  const qLum = (v: number) => Math.round(v * 25);
  return [
    atmosphereMediumKey(params),
    qDir(towardSun[0]),
    qDir(towardSun[1]),
    qDir(towardSun[2]),
    qLum(skyLightRgb[0]),
    qLum(skyLightRgb[1]),
    qLum(skyLightRgb[2]),
  ].join('|');
}

/**
 * Evaluates the isotropic distant sky light (averaged over 64 Fibonacci sphere directions)
 * added to analytic height fog when an Atmosphere is active.
 */
export function computeAtmosphereDistantSkyLight(
  params: AtmosphereParameters,
  towardSun: readonly [number, number, number],
  skyLightRgb: readonly [number, number, number],
): readonly [number, number, number] {
  const lr = Math.max(0, skyLightRgb[0]);
  const lg = Math.max(0, skyLightRgb[1]);
  const lb = Math.max(0, skyLightRgb[2]);
  if (lr <= 0 && lg <= 0 && lb <= 0) return [0, 0, 0];
  const key = atmosphereQuantizedKey(params, towardSun, skyLightRgb);
  if (key === cachedDistantKey) return cachedDistantRgb;

  const m = toMediumKm(params);
  const tables = getCpuAtmosphereTables(m);
  const sLen = Math.hypot(towardSun[0], towardSun[1], towardSun[2]);
  const sx = sLen > 1e-6 ? towardSun[0] / sLen : 0;
  const sy = sLen > 1e-6 ? towardSun[1] / sLen : 1;
  const sz = sLen > 1e-6 ? towardSun[2] / sLen : 0;
  const oy = m.r0 + 0.001;
  const sphereScratch = new Float64Array(2);
  const solarScratch = new Float64Array(3);
  const multiScratch = new Float64Array(3);
  const rayRgb = new Float64Array(3);
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  const invN = 1 / DISTANT_DIRS;
  for (let i = 0; i < DISTANT_DIRS; i++) {
    const y = 1 - 2 * (i + 0.5) * invN;
    const phi = i * GOLDEN_ANGLE;
    const rad = Math.sqrt(Math.max(0, 1 - y * y));
    integrateAtmosphereRayCpu(
      tables,
      m,
      0,
      oy,
      0,
      rad * Math.cos(phi),
      y,
      rad * Math.sin(phi),
      sx,
      sy,
      sz,
      INV_4_PI,
      INV_4_PI,
      DISTANT_STEPS,
      sphereScratch,
      solarScratch,
      multiScratch,
      rayRgb,
    );
    sumR += rayRgb[0] as number;
    sumG += rayRgb[1] as number;
    sumB += rayRgb[2] as number;
  }
  cachedDistantKey = key;
  cachedDistantRgb = [sumR * invN * lr, sumG * invN * lg, sumB * invN * lb];
  return cachedDistantRgb;
}

/**
 * Attenuates the primary directional light by physical ground solar transmittance when
 * an Atmosphere is active and `backgroundOnly === false`.
 */
export function applyAtmosphereDirectSolarToLights(
  lights: readonly KernelStandardLightInput[],
  atmo: ExtractedAtmosphereState | undefined,
): readonly KernelStandardLightInput[] {
  if (atmo === undefined || atmo.params.backgroundOnly || lights.length === 0) return lights;
  let primaryIdx = -1;
  for (let i = 0; i < lights.length; i++) {
    const l = lights[i];
    if (l?.kind !== 'directional' || l.direction === undefined) continue;
    if (l.castShadow === true) {
      primaryIdx = i;
      break;
    }
    if (primaryIdx < 0) primaryIdx = i;
  }
  if (primaryIdx < 0) return lights;
  const primary = lights[primaryIdx] as KernelStandardLightInput;
  if (primary.direction === undefined) return lights;
  const trans = groundSolarTransmittance(atmo.params, primary.direction, true);
  let castShadow = primary.castShadow;
  if (castShadow === true && atmo.params.cullSunShadowBelowHorizon === true) {
    const dir = primary.direction;
    const len = Math.hypot(dir[0] ?? 0, dir[1] ?? 0, dir[2] ?? 0);
    if (len > 1e-6) {
      const minDeg = atmo.params.transmittanceMinLightElevationDegrees ?? -90;
      const minSin = Math.sin((minDeg * PI) / 180);
      const sunElevSin = Math.max(-(dir[1] ?? 0) / len, minSin);
      if (sunElevSin < ATMOSPHERE_NIGHT_SHADOW_EXTINCTION_SIN) {
        castShadow = false;
      }
    }
  }
  const out = lights.slice();
  out[primaryIdx] = {
    ...primary,
    castShadow,
    color: [primary.color[0] * trans[0], primary.color[1] * trans[1], primary.color[2] * trans[2]],
  };
  return out;
}

/**
 * Adds physical Atmosphere distant sky light + ground solar in-scattering to analytic height
 * fog when an Atmosphere is active and `backgroundOnly === false`.
 */
export function applyAtmosphereInscatterToFog(
  fog: KernelStandardFogInput | undefined,
  atmo: ExtractedAtmosphereState | undefined,
): KernelStandardFogInput | undefined {
  if (
    fog === undefined ||
    fog.mode === 'none' ||
    atmo === undefined ||
    atmo.params.backgroundOnly ||
    !atmo.hasSun ||
    atmo.sunIntensity <= 0
  ) {
    return fog;
  }
  const sunRad: [number, number, number] = [
    atmo.sunColor[0] * atmo.sunIntensity,
    atmo.sunColor[1] * atmo.sunIntensity,
    atmo.sunColor[2] * atmo.sunIntensity,
  ];
  const skyLight = atmosphereSunLuminance(sunRad);
  const distant = computeAtmosphereDistantSkyLight(atmo.params, atmo.towardSun, skyLight);
  const m = toMediumKm(atmo.params);
  const tables = getCpuAtmosphereTables(m);
  const sLen = Math.hypot(atmo.towardSun[0], atmo.towardSun[1], atmo.towardSun[2]);
  const sx = sLen > 1e-6 ? atmo.towardSun[0] / sLen : 0;
  const sy = sLen > 1e-6 ? atmo.towardSun[1] / sLen : 1;
  const sz = sLen > 1e-6 ? atmo.towardSun[2] / sLen : 0;
  const sphere = new Float64Array(2);
  const solar = new Float64Array(3);
  sampleSolarTransmittanceLut(tables.trans, m, 0, m.r0 + 0.001, 0, sx, sy, sz, sphere, solar);
  return {
    ...fog,
    color: [
      fog.color[0] + distant[0] + (solar[0] as number) * sunRad[0] * INV_4_PI,
      fog.color[1] + distant[1] + (solar[1] as number) * sunRad[1] * INV_4_PI,
      fog.color[2] + distant[2] + (solar[2] as number) * sunRad[2] * INV_4_PI,
    ],
  };
}
