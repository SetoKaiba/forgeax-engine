// Automatic ECS component -> RenderKernel SRP feature synchronization.
// Drives already-built RenderKernel features (`atmosphere-sky`, `gtao`, `ssr`, `taa` / TSR,
// `smaa`, `volumetric-media`, `volumetric-fog`, and `lumen-hwrt` environment params)
// directly from canonical ECS components without boilerplate in application code.

import type { EntityHandle, World } from '@forgeax/engine-ecs';
import {
  type AtmosphereSkyKernelFeatureHandle,
  type AtmosphereSkyKernelFeatureOptions,
  type BoundedVolumetricLightKind,
  type BoundedVolumetricMediaFeatureHandle,
  type BoundedVolumetricMediumInput,
  type GtaoKernelFeatureHandle,
  type GtaoKernelFeatureOptions,
  type KernelError,
  type KernelStandardFogInput,
  type LumenHwrtKernelFeatureHandle,
  type LumenHwrtKernelFeatureOptions,
  type LumenHwrtRuntimeParams,
  MAX_BOUNDED_VOLUMETRIC_MEDIA,
  type Result,
  type SmaaKernelFeatureHandle,
  type SmaaKernelFeatureOptions,
  type SsrKernelFeatureHandle,
  type SsrKernelFeatureOptions,
  type TaaKernelFeatureHandle,
  type TaaKernelFeatureOptions,
  type TextureId,
  type VolumetricFogKernelFeatureHandle,
  type VolumetricFogKernelFeatureOptions,
} from '@forgeax/engine-render-kernel';
import { GlobalTransform, Transform } from '@forgeax/engine-scene';
import { AMBIENT_OCCLUSION_INHERIT, AmbientOcclusion } from '../components/ambient-occlusion';
import { ANTIALIAS_SMAA, ANTIALIAS_TAA, ANTIALIAS_TSR, Camera } from '../components/camera';
import { DirectionalLight } from '../components/directional-light';
import { PointLight } from '../components/point-light';
import { ScreenSpaceReflection } from '../components/screen-space-reflection';
import { Skylight } from '../components/skylight';
import { SpotLight } from '../components/spot-light';
import {
  type ExtractedAtmosphereState,
  extractAtmosphereState,
} from '../environment/atmosphere-cpu';
import {
  type GiDiagnostics,
  type GiFallbackReason,
  LUMEN_HWRT_FEATURE_IDENTITY,
} from '../inspection-types';
import { VolumetricFog, VolumetricFogSamplingValue } from '../volume/component';
import { writePoseMatrixAt } from './ecs-extract';

const FEATURE_ATMOSPHERE = 'kernel.atmosphere-sky';
const FEATURE_GTAO = 'kernel.gtao';
const FEATURE_SSR = 'kernel.ssr';
const FEATURE_TAA = 'kernel.taa';
const FEATURE_SMAA = 'kernel.smaa';
const FEATURE_VOLUMETRIC_FOG = 'kernel.volumetric-fog';
const FEATURE_LUMEN_HWRT = LUMEN_HWRT_FEATURE_IDENTITY;

function classifyLumenFailureReason(error: KernelError): GiFallbackReason {
  const detail = `${error.hint} ${error.message}`;
  if (detail.includes('backend-has-no-ray-query')) return 'backend-has-no-ray-query';
  if (detail.includes('adapter-lacks-feature')) return 'adapter-lacks-feature';
  if (detail.includes('native-tlas-unavailable')) return 'native-tlas-unavailable';
  if (error.code === 'kernel-capability-unsupported') return 'backend-has-no-ray-query';
  return 'feature-init-failed';
}

const TAA_DEFAULT_BLEND = 0.85;
const TSR_DEFAULT_BLEND = 0.9;
const TSR_VARIANCE_GAMMA = 1.35;

export type EcsLumenAutowireConfig =
  | boolean
  | (Omit<LumenHwrtKernelFeatureOptions, 'historyPool'> & {
      readonly enabled?: boolean | undefined;
    });

export interface EcsAutowireHostAdapter {
  readonly outputFormat: GPUTextureFormat;
  enableAtmosphereSky(
    options?: AtmosphereSkyKernelFeatureOptions,
  ): Result<AtmosphereSkyKernelFeatureHandle, KernelError>;
  enableGtao(options?: GtaoKernelFeatureOptions): Result<GtaoKernelFeatureHandle, KernelError>;
  enableSsr(options?: SsrKernelFeatureOptions): Result<SsrKernelFeatureHandle, KernelError>;
  enableTaa(options?: TaaKernelFeatureOptions): Result<TaaKernelFeatureHandle, KernelError>;
  enableSmaa(options?: SmaaKernelFeatureOptions): Result<SmaaKernelFeatureHandle, KernelError>;
  enableVolumetricFog(
    options?: VolumetricFogKernelFeatureOptions,
  ): Result<VolumetricFogKernelFeatureHandle, KernelError>;
  enableBoundedVolumetricMedia(options?: {
    readonly enabled?: boolean | undefined;
  }): Result<BoundedVolumetricMediaFeatureHandle, KernelError>;
  enableLumenHwrt(
    options?: Omit<LumenHwrtKernelFeatureOptions, 'historyPool'>,
  ): Result<LumenHwrtKernelFeatureHandle, KernelError>;
  setFeatureEnabled(name: string, enabled: boolean): boolean;
  resolveVolumeTextureId?(world: World, handle: number): TextureId | undefined;
}

interface PrimarySunState {
  found: boolean;
  castShadow: boolean;
  readonly towardSun: [number, number, number];
  readonly color: [number, number, number];
  intensity: number;
}

interface PrimarySkyState {
  found: boolean;
  readonly color: [number, number, number];
  intensity: number;
}

interface AutowireDesiredState {
  hasAtmosphere: boolean;
  mieAnisotropy: number;
  turbidity: number;
  sunAngularRadius: number;
  planetRadius: number;
  atmosphereHeight: number;
  readonly rayleighScattering: [number, number, number];
  rayleighScaleHeight: number;
  mieScattering: number;
  mieAbsorption: number;
  mieScaleHeight: number;
  readonly absorption: [number, number, number];
  absorptionPeakHeight: number;
  absorptionHalfWidth: number;
  multipleScattering: number;
  readonly groundColor: [number, number, number];
  hasAo: boolean;
  aoRadius: number;
  aoIntensity: number;
  hasSsr: boolean;
  ssrMaxDistance: number;
  ssrThickness: number;
  ssrMaxRoughness: number;
  ssrComponentScale: number;
  temporalMode: 'none' | 'taa' | 'tsr';
  wantSmaa: boolean;
  hasGlobalVolFog: boolean;
  volFogDensity: number;
  readonly volFogAlbedo: [number, number, number];
  volFogAnisotropy: number;
  volFogFar: number;
  readonly boundedMedia: BoundedVolumetricMediumInput[];
  readonly sun: PrimarySunState;
  readonly sky: PrimarySkyState;
}

function clampNum(v: number, min: number, max: number, fallback: number): number {
  if (!Number.isFinite(v)) return fallback;
  return Math.max(min, Math.min(max, v));
}

function readVec3Clamped(
  arr: ArrayLike<number> | undefined,
  d0: number,
  d1: number,
  d2: number,
  min = 0,
): readonly [number, number, number] {
  const x = arr?.[0];
  const y = arr?.[1];
  const z = arr?.[2];
  return [
    Number.isFinite(x) ? Math.max(min, x as number) : d0,
    Number.isFinite(y) ? Math.max(min, y as number) : d1,
    Number.isFinite(z) ? Math.max(min, z as number) : d2,
  ];
}

function hasValidBounds(min: ArrayLike<number>, max: ArrayLike<number>): boolean {
  for (let i = 0; i < 3; i++) {
    const lo = min[i];
    const hi = max[i];
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || (hi as number) <= (lo as number)) {
      return false;
    }
  }
  return true;
}

function readEntityWorldPos(
  world: World,
  entity: EntityHandle,
  scratch: Float32Array,
): readonly [number, number, number] {
  const gt = world.get(entity, GlobalTransform);
  const tr = world.get(entity, Transform);
  writePoseMatrixAt(gt.ok ? gt.value : undefined, tr.ok ? tr.value : undefined, scratch, 0);
  return [scratch[12] ?? 0, scratch[13] ?? 0, scratch[14] ?? 0];
}

interface ResolvedVolumeLight {
  readonly lightKind: BoundedVolumetricLightKind;
  readonly lightPosition: readonly [number, number, number];
  readonly lightDirection: readonly [number, number, number];
  readonly lightColor: readonly [number, number, number];
  readonly lightIntensity: number;
  readonly lightRange: number;
  readonly lightDecay: number;
  readonly lightOuterCos: number;
  readonly lightInnerCos: number;
  readonly castShadow?: boolean | undefined;
}

function resolveSpotLightForVolume(
  world: World,
  entity: EntityHandle,
  scratch: Float32Array,
): ResolvedVolumeLight | undefined {
  const spotRes = world.get(entity, SpotLight);
  if (!spotRes.ok) return undefined;
  const sl = spotRes.value;
  const outerDeg = Number.isFinite(sl.outerConeDeg) ? sl.outerConeDeg : 45;
  const innerDeg = Number.isFinite(sl.innerConeDeg) ? Math.min(sl.innerConeDeg, outerDeg) : 0;
  return {
    lightKind: 'spot',
    lightPosition: readEntityWorldPos(world, entity, scratch),
    lightDirection: [sl.direction[0] ?? 0, sl.direction[1] ?? -1, sl.direction[2] ?? 0],
    lightColor: readVec3Clamped(sl.color, 1, 1, 1, 0),
    lightIntensity: Number.isFinite(sl.intensity) ? Math.max(0, sl.intensity) : 1,
    lightRange: Number.isFinite(sl.range) && sl.range > 0 ? sl.range : 50,
    lightDecay: Number.isFinite(sl.decay) ? Math.max(0, sl.decay) : 2,
    lightOuterCos: Math.cos((outerDeg * Math.PI) / 180),
    lightInnerCos: Math.cos((innerDeg * Math.PI) / 180),
  };
}

const NULL_ENTITY_HANDLE = 0xffff_ffff;

function resolveDirectionalLightForVolume(
  world: World,
  entity: EntityHandle,
): ResolvedVolumeLight | undefined {
  const dirRes = world.get(entity, DirectionalLight);
  if (!dirRes.ok) return undefined;
  const dl = dirRes.value;
  return {
    lightKind: 'directional',
    lightPosition: [0, 0, 0],
    lightDirection: [dl.direction[0] ?? 0, dl.direction[1] ?? -1, dl.direction[2] ?? 0],
    lightColor: readVec3Clamped(dl.color, 1, 1, 1, 0),
    lightIntensity: Number.isFinite(dl.intensity) ? Math.max(0, dl.intensity) : 1,
    lightRange: 1e6,
    lightDecay: 0,
    lightOuterCos: 0,
    lightInnerCos: 1,
    castShadow: dl.castShadow === true,
  };
}

function resolvePointLightForVolume(
  world: World,
  entity: EntityHandle,
  scratch: Float32Array,
): ResolvedVolumeLight | undefined {
  const ptRes = world.get(entity, PointLight);
  if (!ptRes.ok) return undefined;
  const pl = ptRes.value;
  return {
    lightKind: 'point',
    lightPosition: readEntityWorldPos(world, entity, scratch),
    lightDirection: [0, -1, 0],
    lightColor: readVec3Clamped(pl.color, 1, 1, 1, 0),
    lightIntensity: Number.isFinite(pl.intensity) ? Math.max(0, pl.intensity) : 1,
    lightRange: Number.isFinite(pl.range) && pl.range > 0 ? pl.range : 50,
    lightDecay: Number.isFinite(pl.decay) ? Math.max(0, pl.decay) : 2,
    lightOuterCos: 0,
    lightInnerCos: 1,
  };
}

function resolveVolumeDensityScale(world: World, densityHandle: number, sampling: number): number {
  if (sampling === VolumetricFogSamplingValue.uniform || !(densityHandle > 0)) return 1;
  const registry = (
    world as World & {
      readonly assets?: { readonly read?: (handle: unknown) => { ok: boolean; value?: unknown } };
    }
  ).assets;
  if (typeof registry?.read !== 'function') return 1;
  const readRes = registry.read(densityHandle);
  if (!readRes.ok || readRes.value === null || typeof readRes.value !== 'object') return 1;
  const asset = readRes.value as {
    readonly kind?: unknown;
    readonly data?: ArrayLike<number> | undefined;
  };
  if (asset.kind !== 'texture' || asset.data === undefined || asset.data.length === 0) return 1;
  const data = asset.data;
  const isFloat = data instanceof Float32Array;
  const stride = data.length > 4096 ? Math.max(1, Math.floor(data.length / 256)) : 1;
  let sum = 0;
  let samples = 0;
  for (let i = 0; i < data.length; i += stride) {
    const raw = data[i] ?? 0;
    sum += isFloat ? Math.max(0, raw) : Math.max(0, raw) / 255;
    samples += 1;
  }
  return samples > 0 ? sum / samples : 1;
}

function resolveLightForVolume(
  world: World,
  lightEntity: EntityHandle | null,
  spotEntity: EntityHandle | null,
  fallbackSun: PrimarySunState,
  scratch: Float32Array,
): ResolvedVolumeLight {
  if (spotEntity !== null && Number(spotEntity) !== NULL_ENTITY_HANDLE) {
    const resolvedSpot = resolveSpotLightForVolume(world, spotEntity, scratch);
    if (resolvedSpot !== undefined) return resolvedSpot;
  }
  if (lightEntity !== null && Number(lightEntity) !== NULL_ENTITY_HANDLE) {
    const dir = resolveDirectionalLightForVolume(world, lightEntity);
    if (dir !== undefined) return dir;
    const spot = resolveSpotLightForVolume(world, lightEntity, scratch);
    if (spot !== undefined) return spot;
    const pt = resolvePointLightForVolume(world, lightEntity, scratch);
    if (pt !== undefined) return pt;
  }
  return {
    lightKind: 'directional',
    lightPosition: [0, 0, 0],
    lightDirection: [
      -fallbackSun.towardSun[0] || 0,
      -fallbackSun.towardSun[1] || 0,
      -fallbackSun.towardSun[2] || 0,
    ],
    lightColor: [fallbackSun.color[0], fallbackSun.color[1], fallbackSun.color[2]],
    lightIntensity: fallbackSun.found ? fallbackSun.intensity : 1,
    lightRange: 1e6,
    lightDecay: 0,
    lightOuterCos: 0,
    lightInnerCos: 1,
    castShadow: fallbackSun.castShadow,
  };
}

function normalizeVolumeSamplingLane(sampling: number): 0 | 1 | 2 | 3 {
  if (
    sampling === VolumetricFogSamplingValue.density ||
    sampling === VolumetricFogSamplingValue.densityAlbedo ||
    sampling === VolumetricFogSamplingValue.uniform
  ) {
    return sampling;
  }
  return VolumetricFogSamplingValue.noise;
}

function buildBoundedVolumetricMedium(
  world: World,
  host: EcsAutowireHostAdapter,
  v: {
    readonly light: EntityHandle | null;
    readonly spotLight: EntityHandle | null;
    readonly density?: unknown;
    readonly generatedDensity?: unknown;
    readonly sampling: number;
    readonly boundsMin: ArrayLike<number>;
    readonly boundsMax: ArrayLike<number>;
    readonly extinction: ArrayLike<number>;
    readonly albedo: ArrayLike<number>;
    readonly emission: ArrayLike<number>;
    readonly anisotropy: number;
    readonly maxDistance: number;
  },
  fallbackSun: PrimarySunState,
  scratch: Float32Array,
): BoundedVolumetricMediumInput {
  const resolved = resolveLightForVolume(world, v.light, v.spotLight, fallbackSun, scratch);
  const rawExt = readVec3Clamped(v.extinction, 0.04, 0.04, 0.04, 0);
  const genH = Number(v.generatedDensity ?? 0);
  const densityHandle = genH > 0 ? genH : Number(v.density ?? 0);
  const samp = normalizeVolumeSamplingLane(v.sampling);
  const densityTextureId =
    samp === VolumetricFogSamplingValue.uniform || densityHandle <= 0
      ? undefined
      : host.resolveVolumeTextureId?.(world, densityHandle);
  const densityScale =
    densityTextureId !== undefined ? 1 : resolveVolumeDensityScale(world, densityHandle, samp);
  return {
    boundsMin: [v.boundsMin[0] ?? 0, v.boundsMin[1] ?? 0, v.boundsMin[2] ?? 0],
    boundsMax: [v.boundsMax[0] ?? 1, v.boundsMax[1] ?? 1, v.boundsMax[2] ?? 1],
    extinction: [rawExt[0] * densityScale, rawExt[1] * densityScale, rawExt[2] * densityScale],
    albedo: readVec3Clamped(v.albedo, 0.85, 0.85, 0.85, 0),
    emission: readVec3Clamped(v.emission, 0, 0, 0, 0),
    anisotropy: clampNum(v.anisotropy, -0.95, 0.95, 0),
    maxDistance: clampNum(v.maxDistance, 0.5, 10_000, 100),
    animatedDensity: densityTextureId === undefined && densityHandle > 0,
    ...(densityTextureId === undefined ? {} : { densityTextureId }),
    samplingMode: samp,
    ...resolved,
  };
}

function recordGlobalVolumetricFogState(
  s: AutowireDesiredState,
  v: {
    readonly extinction: ArrayLike<number>;
    readonly albedo: ArrayLike<number>;
    readonly anisotropy: number;
    readonly maxDistance: number;
  },
): void {
  s.hasGlobalVolFog = true;
  const ext = ((v.extinction[0] ?? 0) + (v.extinction[1] ?? 0) + (v.extinction[2] ?? 0)) / 3;
  s.volFogDensity = clampNum(ext > 0 ? ext : 0.04, 0.001, 4, 0.04);
  s.volFogAlbedo[0] = clampNum(v.albedo[0] ?? 0.85, 0, 1, 0.85);
  s.volFogAlbedo[1] = clampNum(v.albedo[1] ?? 0.88, 0, 1, 0.88);
  s.volFogAlbedo[2] = clampNum(v.albedo[2] ?? 0.92, 0, 1, 0.92);
  s.volFogAnisotropy = clampNum(v.anisotropy, -0.95, 0.95, 0.5);
  s.volFogFar = clampNum(v.maxDistance, 1, 10_000, 100);
}

/**
 * Inspects canonical ECS rendering components on a `World` and automatically installs,
 * toggles, and updates the matching built-in `render-kernel` SRP features on `KernelRenderHost`.
 */
export interface EcsAutowireSyncContext {
  readonly atmosphere?: ExtractedAtmosphereState | undefined;
  readonly fog?: KernelStandardFogInput | undefined;
}

export interface EcsAutowireProfileOptIns {
  readonly shaderFloat16?: boolean | undefined;
  readonly tsrFastMode?: boolean | undefined;
  readonly atmosphere?:
    | {
        readonly aerialPerspectiveQuality?: 'standard' | 'fast' | undefined;
        readonly skyViewVariableSteps?: boolean | undefined;
        readonly skyViewPositionQuantizationM?: number | undefined;
      }
    | undefined;
  readonly gtaoResolutionScale?: number | undefined;
  readonly ssrResolutionScale?: number | undefined;
}

function buildAtmosphereSkyOptions(
  atmo: ExtractedAtmosphereState,
  fog: KernelStandardFogInput | undefined,
  optIns: EcsAutowireProfileOptIns,
): AtmosphereSkyKernelFeatureOptions {
  const p = atmo.params;
  return {
    physical: true,
    backgroundOnly: p.backgroundOnly,
    planetRadius: p.planetRadius,
    atmosphereHeight: p.atmosphereHeight,
    groundOrigin: p.groundOrigin,
    rayleighScattering: p.rayleighScattering,
    rayleighScaleHeight: p.rayleighScaleHeight,
    mieScattering: p.mieScattering,
    mieAbsorption: p.mieAbsorption,
    mieScaleHeight: p.mieScaleHeight,
    mieAnisotropy: p.mieAnisotropy,
    absorption: p.absorption,
    absorptionPeakHeight: p.absorptionPeakHeight,
    absorptionHalfWidth: p.absorptionHalfWidth,
    groundColor: p.groundAlbedo,
    groundAlbedo: p.groundAlbedo,
    multipleScattering: p.multipleScattering,
    sunAngularRadius: p.sunAngularRadius,
    aerialPerspectiveStart: p.aerialPerspectiveStart,
    aerialPerspectiveDistanceScale: p.aerialPerspectiveDistanceScale,
    aerialPerspectiveQuality: optIns.atmosphere?.aerialPerspectiveQuality,
    skyViewVariableSteps: optIns.atmosphere?.skyViewVariableSteps,
    skyViewPositionQuantizationM: optIns.atmosphere?.skyViewPositionQuantizationM,
    shaderFloat16: optIns.shaderFloat16,
    fog,
    fogSunScatter: fog?.sunScatter ?? 0,
    ...(atmo.hasSun
      ? {
          sunDirection: atmo.towardSun,
          sunColor: atmo.sunColor,
          sunIntensity: atmo.sunIntensity,
        }
      : {
          sunDirection: undefined,
          sunColor: undefined,
          sunIntensity: 0,
        }),
  };
}

export class EcsAutowireSync {
  private atmosphereHandle: AtmosphereSkyKernelFeatureHandle | undefined;
  private atmosphereEnabled = false;
  private gtaoHandle: GtaoKernelFeatureHandle | undefined;
  private gtaoInstalled = false;
  private gtaoEnabled = false;
  private ssrHandle: SsrKernelFeatureHandle | undefined;
  private ssrInstalled = false;
  private ssrEnabled = false;
  private taaHandle: TaaKernelFeatureHandle | undefined;
  private taaEnabled = false;
  private taaBlend = TAA_DEFAULT_BLEND;
  private smaaInstalled = false;
  private smaaEnabled = false;
  private volFogInstalled = false;
  private volFogEnabled = false;
  private volMediaHandle: BoundedVolumetricMediaFeatureHandle | undefined;
  private volMediaEnabled = false;
  private lumenHandle: LumenHwrtKernelFeatureHandle | undefined;
  private lumenEnabled = false;
  private lumenAttempted = false;
  private lumenConfig: EcsLumenAutowireConfig | undefined;
  private lumenFallbackReason: GiFallbackReason | null = 'disabled-by-config';
  private lumenLastError: string | undefined;
  private profileOptIns: EcsAutowireProfileOptIns = {};

  private readonly matScratch = new Float32Array(16);
  private readonly state: AutowireDesiredState = {
    hasAtmosphere: false,
    mieAnisotropy: 0.76,
    turbidity: 2.2,
    sunAngularRadius: 0.004675,
    planetRadius: 6_360_000,
    atmosphereHeight: 60_000,
    rayleighScattering: [5.802e-6, 13.558e-6, 33.1e-6],
    rayleighScaleHeight: 8_000,
    mieScattering: 3.996e-6,
    mieAbsorption: 0.444e-6,
    mieScaleHeight: 1_200,
    absorption: [0.65e-6, 1.881e-6, 0.085e-6],
    absorptionPeakHeight: 25_000,
    absorptionHalfWidth: 15_000,
    multipleScattering: 1,
    groundColor: [0.4, 0.4, 0.4],
    hasAo: false,
    aoRadius: 0.75,
    aoIntensity: 1.25,
    hasSsr: false,
    ssrMaxDistance: 16,
    ssrThickness: 0.1,
    ssrMaxRoughness: 0.6,
    ssrComponentScale: 0,
    temporalMode: 'none',
    wantSmaa: false,
    hasGlobalVolFog: false,
    volFogDensity: 0.04,
    volFogAlbedo: [0.85, 0.88, 0.92],
    volFogAnisotropy: 0.5,
    volFogFar: 100,
    boundedMedia: [],
    sun: {
      found: false,
      castShadow: false,
      towardSun: [0.4, 0.75, -0.5],
      color: [1, 0.98, 0.95],
      intensity: 1,
    },
    sky: {
      found: false,
      color: [0.5, 0.65, 0.85],
      intensity: 1,
    },
  };

  constructor(lumenConfig?: EcsLumenAutowireConfig) {
    this.lumenConfig = lumenConfig;
  }

  /** Attaches an externally created `LumenHwrtKernelFeatureHandle` for dynamic ECS Skylight sync. */
  attachLumenHandle(handle: LumenHwrtKernelFeatureHandle, enabled = true): void {
    this.lumenHandle = handle;
    this.lumenEnabled = enabled;
    this.lumenAttempted = true;
    this.lumenFallbackReason = enabled ? null : 'disabled-by-config';
    this.lumenLastError = undefined;
  }

  /** Detaches any externally attached Lumen handle (e.g. after feature uninstall). */
  detachLumenHandle(): void {
    this.lumenHandle = undefined;
    this.lumenEnabled = false;
  }

  /** Updates declarative Lumen HWRT auto-wire configuration. */
  setLumenConfig(config: EcsLumenAutowireConfig | undefined): void {
    this.lumenConfig = config;
    if (config !== undefined && config !== false) {
      this.lumenAttempted = false;
      this.lumenLastError = undefined;
    } else {
      this.lumenFallbackReason = 'disabled-by-config';
      this.lumenLastError = undefined;
    }
  }

  /** Returns structured GI autowire diagnostics without swallowing `enableLumenHwrt` failures. */
  getLumenDiagnostics(): GiDiagnostics {
    const cfg = this.lumenConfig;
    const wantConfigured =
      cfg === true || (typeof cfg === 'object' && cfg !== null && cfg.enabled !== false);
    const requestedMode = wantConfigured || this.lumenEnabled ? 'lumen-hwrt' : 'off';
    const gather =
      requestedMode === 'off'
        ? null
        : typeof cfg === 'object' && cfg !== null && cfg.mode === 'irradiance-field'
          ? 'irradiance-field'
          : 'screen-probe';
    const active = this.lumenHandle !== undefined && this.lumenEnabled;
    return Object.freeze({
      requestedMode,
      effectiveMode: active ? 'lumen-hwrt' : 'off',
      gather,
      fallbackReason: active ? null : (this.lumenFallbackReason ?? 'disabled-by-config'),
      active,
      activePasses: Object.freeze([]),
      ...(this.lumenLastError === undefined ? {} : { error: this.lumenLastError }),
    });
  }

  /** Updates opt-in profile quality/precision flags forwarded to autowired SRP features. */
  setProfileOptIns(optIns: EcsAutowireProfileOptIns, host?: EcsAutowireHostAdapter): void {
    this.profileOptIns = optIns;
    if (this.taaHandle !== undefined) {
      this.taaHandle.setFastMode?.(optIns.tsrFastMode === true);
      this.taaHandle.setShaderFloat16?.(optIns.shaderFloat16 === true);
    }
    if (this.atmosphereHandle !== undefined) {
      const patch = {
        aerialPerspectiveQuality: optIns.atmosphere?.aerialPerspectiveQuality,
        skyViewVariableSteps: optIns.atmosphere?.skyViewVariableSteps,
        skyViewPositionQuantizationM: optIns.atmosphere?.skyViewPositionQuantizationM,
        shaderFloat16: optIns.shaderFloat16,
      };
      if (typeof this.atmosphereHandle.update === 'function') {
        this.atmosphereHandle.update(patch);
      } else if (typeof this.atmosphereHandle.setParams === 'function') {
        this.atmosphereHandle.setParams(patch);
      }
    }
    if (this.gtaoHandle !== undefined && optIns.gtaoResolutionScale !== undefined) {
      if (this.gtaoHandle.setScale?.(optIns.gtaoResolutionScale) === true && host !== undefined) {
        host.setFeatureEnabled(FEATURE_GTAO, this.gtaoEnabled);
      }
    }
    if (this.ssrHandle !== undefined) {
      const targetScale =
        this.state.ssrComponentScale > 0
          ? this.state.ssrComponentScale
          : (optIns.ssrResolutionScale ?? 1);
      if (this.ssrHandle.setScale?.(targetScale) === true && host !== undefined) {
        host.setFeatureEnabled(FEATURE_SSR, this.ssrEnabled);
      }
    }
  }

  sync(
    world: World,
    host: EcsAutowireHostAdapter,
    cameraSelection?: import('@forgeax/engine-ecs').EntityHandle | 'composite-only',
    context?: EcsAutowireSyncContext,
  ): void {
    const atmosphere =
      context !== undefined && 'atmosphere' in context
        ? context.atmosphere
        : extractAtmosphereState(world);
    this.collectLightAndSkyState(world);
    this.collectSurfaceEffectState(world, atmosphere !== undefined);
    this.collectCameraAndVolumeState(world, host, cameraSelection);
    this.applyAtmosphere(host, atmosphere, context?.fog);
    this.applyGtao(host);
    this.applySsr(host);
    this.applyTemporalAndSmaa(host, cameraSelection);
    this.applyVolumetrics(host);
    this.applyLumenHwrt(host);
  }

  private collectLightAndSkyState(world: World): void {
    const sun = this.state.sun;
    sun.found = false;
    sun.castShadow = false;
    const dirQ = world.query({ read: [DirectionalLight] });
    if (dirQ.ok) {
      dirQ.value.forEach((row) => {
        const dl = row.get(DirectionalLight);
        if (sun.found && (sun.castShadow || !dl.castShadow)) return;
        const dx = dl.direction[0] ?? 0;
        const dy = dl.direction[1] ?? -1;
        const dz = dl.direction[2] ?? 0;
        const len = Math.hypot(dx, dy, dz) || 1;
        sun.found = true;
        sun.castShadow = dl.castShadow === true;
        sun.towardSun[0] = -dx / len || 0;
        sun.towardSun[1] = -dy / len || 0;
        sun.towardSun[2] = -dz / len || 0;
        sun.color[0] = dl.color[0] ?? 1;
        sun.color[1] = dl.color[1] ?? 1;
        sun.color[2] = dl.color[2] ?? 1;
        sun.intensity = Number.isFinite(dl.intensity) ? Math.max(0, dl.intensity) : 1;
      });
    }

    const sky = this.state.sky;
    sky.found = false;
    const skyQ = world.query({ read: [Skylight] });
    if (skyQ.ok) {
      skyQ.value.forEach((row) => {
        if (sky.found) return;
        const s = row.get(Skylight);
        sky.found = true;
        sky.color[0] = s.color[0] ?? 0.5;
        sky.color[1] = s.color[1] ?? 0.65;
        sky.color[2] = s.color[2] ?? 0.85;
        sky.intensity = Number.isFinite(s.intensity) ? Math.max(0, s.intensity) : 1;
      });
    }
  }

  private collectSurfaceEffectState(world: World, hasAtmosphere: boolean): void {
    const s = this.state;
    s.hasAtmosphere = hasAtmosphere;
    s.hasAo = false;
    s.hasSsr = false;

    const aoQ = world.query({ read: [AmbientOcclusion] });
    if (aoQ.ok) {
      aoQ.value.forEach((row) => {
        if (s.hasAo) return;
        const ao = row.get(AmbientOcclusion);
        if (!ao.enabled) return;
        s.hasAo = true;
        s.aoRadius =
          ao.radius === AMBIENT_OCCLUSION_INHERIT ? 0.75 : clampNum(ao.radius, 0.05, 32, 0.75);
        s.aoIntensity =
          ao.intensity === AMBIENT_OCCLUSION_INHERIT ? 1.25 : clampNum(ao.intensity, 0, 8, 1.25);
      });
    }

    const ssrQ = world.query({ read: [ScreenSpaceReflection] });
    s.ssrComponentScale = 0;
    if (ssrQ.ok) {
      ssrQ.value.forEach((row) => {
        if (s.hasSsr) return;
        const ssr = row.get(ScreenSpaceReflection);
        s.hasSsr = true;
        s.ssrMaxDistance = clampNum(ssr.maxDistance, 0.5, 500, 16);
        s.ssrThickness = clampNum(ssr.thickness, 0.005, 10, 0.1);
        s.ssrMaxRoughness = clampNum(ssr.maxRoughness, 0.05, 1, 0.6);
        s.ssrComponentScale =
          typeof ssr.resolutionScale === 'number' &&
          Number.isFinite(ssr.resolutionScale) &&
          ssr.resolutionScale > 0 &&
          ssr.resolutionScale <= 1
            ? ssr.resolutionScale
            : 0;
      });
    }
  }

  private collectCameraAndVolumeState(
    world: World,
    host: EcsAutowireHostAdapter,
    cameraSelection?: import('@forgeax/engine-ecs').EntityHandle | 'composite-only',
  ): void {
    const s = this.state;
    s.temporalMode = 'none';
    s.wantSmaa = false;
    s.hasGlobalVolFog = false;
    s.boundedMedia.length = 0;

    if (cameraSelection !== 'composite-only') {
      const camQ = world.query({ read: [Camera] });
      if (camQ.ok) {
        camQ.value.forEach((row) => {
          if (cameraSelection !== undefined && row.entity !== cameraSelection) return;
          const cam = row.get(Camera);
          if (cameraSelection === undefined && (cam.target ?? 0) !== 0) return;
          if (cam.postProcessing === false) return;
          if (cam.antialias === ANTIALIAS_TSR) s.temporalMode = 'tsr';
          else if (cam.antialias === ANTIALIAS_TAA && s.temporalMode === 'none') {
            s.temporalMode = 'taa';
          }
          if (cam.antialias === ANTIALIAS_SMAA) s.wantSmaa = true;
        });
      }
    }

    const volQ = world.query({ read: [VolumetricFog] });
    if (!volQ.ok) return;
    volQ.value.forEach((row) => {
      const v = row.get(VolumetricFog);
      if (hasValidBounds(v.boundsMin, v.boundsMax)) {
        if (s.boundedMedia.length < MAX_BOUNDED_VOLUMETRIC_MEDIA) {
          s.boundedMedia.push(buildBoundedVolumetricMedium(world, host, v, s.sun, this.matScratch));
        }
        return;
      }
      if (!s.hasGlobalVolFog) {
        recordGlobalVolumetricFogState(s, v);
      }
    });
  }

  private applyAtmosphere(
    host: EcsAutowireHostAdapter,
    atmo: ExtractedAtmosphereState | undefined,
    fog: KernelStandardFogInput | undefined,
  ): void {
    const hasAtmo = atmo !== undefined;
    if (hasAtmo && this.atmosphereHandle === undefined) {
      const res = host.enableAtmosphereSky(
        buildAtmosphereSkyOptions(atmo, fog, this.profileOptIns),
      );
      if (res.ok) {
        this.atmosphereHandle = res.value;
        this.atmosphereEnabled = true;
      }
      return;
    }
    if (this.atmosphereHandle === undefined) return;
    if (hasAtmo) {
      if (typeof this.atmosphereHandle.update === 'function') {
        this.atmosphereHandle.update(buildAtmosphereSkyOptions(atmo, fog, this.profileOptIns));
      } else if (typeof this.atmosphereHandle.setParams === 'function') {
        this.atmosphereHandle.setParams(buildAtmosphereSkyOptions(atmo, fog, this.profileOptIns));
      } else if (atmo.hasSun) {
        this.atmosphereHandle.setSunDirection(atmo.towardSun);
      }
    }
    if (this.atmosphereEnabled !== hasAtmo) {
      host.setFeatureEnabled(FEATURE_ATMOSPHERE, hasAtmo);
      this.atmosphereEnabled = hasAtmo;
    }
  }

  private applyGtao(host: EcsAutowireHostAdapter): void {
    const want = this.state.hasAo;
    const scale = this.profileOptIns.gtaoResolutionScale ?? 1;
    if (want && !this.gtaoInstalled) {
      const res = host.enableGtao({
        radius: this.state.aoRadius,
        intensity: this.state.aoIntensity,
        ...(scale < 0.999 ? { scale } : {}),
      });
      if (res.ok) {
        this.gtaoHandle = res.value;
        this.gtaoInstalled = true;
        this.gtaoEnabled = true;
      }
      return;
    }
    if (this.gtaoInstalled) {
      if (want && this.gtaoHandle !== undefined) {
        this.gtaoHandle.setTuning?.(this.state.aoRadius, this.state.aoIntensity);
        if (this.gtaoHandle.setScale?.(scale) === true) {
          host.setFeatureEnabled(FEATURE_GTAO, want);
          this.gtaoEnabled = want;
          return;
        }
      }
      if (this.gtaoEnabled !== want) {
        host.setFeatureEnabled(FEATURE_GTAO, want);
        this.gtaoEnabled = want;
      }
    }
  }

  private applySsr(host: EcsAutowireHostAdapter): void {
    const want = this.state.hasSsr;
    const targetScale =
      this.state.ssrComponentScale > 0
        ? this.state.ssrComponentScale
        : (this.profileOptIns.ssrResolutionScale ?? 1);
    if (want && !this.ssrInstalled) {
      const res = host.enableSsr({
        maxDistance: this.state.ssrMaxDistance,
        thickness: this.state.ssrThickness,
        maxRoughness: this.state.ssrMaxRoughness,
        ...(targetScale < 0.999 ? { scale: targetScale } : {}),
      });
      if (res.ok) {
        this.ssrHandle = res.value;
        this.ssrInstalled = true;
        this.ssrEnabled = true;
      }
      return;
    }
    if (this.ssrInstalled) {
      if (want && this.ssrHandle?.setScale?.(targetScale) === true) {
        host.setFeatureEnabled(FEATURE_SSR, want);
        this.ssrEnabled = want;
        return;
      }
      if (this.ssrEnabled !== want) {
        host.setFeatureEnabled(FEATURE_SSR, want);
        this.ssrEnabled = want;
      }
    }
  }

  private applyTemporalAndSmaa(
    host: EcsAutowireHostAdapter,
    cameraSelection?: import('@forgeax/engine-ecs').EntityHandle | 'composite-only',
  ): void {
    const mode = this.state.temporalMode;
    const wantTaa = mode !== 'none';
    const targetBlend = mode === 'tsr' ? TSR_DEFAULT_BLEND : TAA_DEFAULT_BLEND;
    if (wantTaa && this.taaHandle === undefined) {
      const res = host.enableTaa({
        blendFactor: targetBlend,
        ...(mode === 'tsr' ? { varianceClipGamma: TSR_VARIANCE_GAMMA } : {}),
        fastMode: this.profileOptIns.tsrFastMode === true,
        shaderFloat16: this.profileOptIns.shaderFloat16 === true,
      });
      if (res.ok) {
        this.taaHandle = res.value;
        this.taaEnabled = true;
        this.taaBlend = targetBlend;
      }
    } else if (this.taaHandle !== undefined) {
      this.taaHandle.setFastMode?.(this.profileOptIns.tsrFastMode === true);
      this.taaHandle.setShaderFloat16?.(this.profileOptIns.shaderFloat16 === true);
      if (wantTaa && Math.abs(this.taaBlend - targetBlend) > 1e-4) {
        this.taaHandle.setBlendFactor(targetBlend);
        this.taaBlend = targetBlend;
      }
      if (this.taaEnabled !== wantTaa) {
        if (wantTaa && cameraSelection === undefined) this.taaHandle.resetHistory();
        host.setFeatureEnabled(FEATURE_TAA, wantTaa);
        this.taaEnabled = wantTaa;
      }
    }

    const wantSmaa = this.state.wantSmaa;
    if (wantSmaa && !this.smaaInstalled) {
      const res = host.enableSmaa({ outputFormat: host.outputFormat });
      if (res.ok) {
        this.smaaInstalled = true;
        this.smaaEnabled = true;
      }
    } else if (this.smaaInstalled && this.smaaEnabled !== wantSmaa) {
      host.setFeatureEnabled(FEATURE_SMAA, wantSmaa);
      this.smaaEnabled = wantSmaa;
    }
  }

  private applyVolumetrics(host: EcsAutowireHostAdapter): void {
    const media = this.state.boundedMedia;
    const wantMedia = media.length > 0;
    if (wantMedia && this.volMediaHandle === undefined) {
      const res = host.enableBoundedVolumetricMedia({ enabled: true });
      if (res.ok) {
        this.volMediaHandle = res.value;
        this.volMediaHandle.setMedia(media);
        host.setFeatureEnabled(this.volMediaHandle.featureName, true);
        this.volMediaEnabled = true;
      }
    } else if (this.volMediaHandle !== undefined) {
      this.volMediaHandle.setMedia(wantMedia ? media : []);
      if (this.volMediaEnabled !== wantMedia) {
        host.setFeatureEnabled(this.volMediaHandle.featureName, wantMedia);
        this.volMediaEnabled = wantMedia;
      }
    }

    const wantGlobal = this.state.hasGlobalVolFog;
    if (wantGlobal && !this.volFogInstalled) {
      const res = host.enableVolumetricFog({
        density: this.state.volFogDensity,
        far: this.state.volFogFar,
        albedo: [
          this.state.volFogAlbedo[0],
          this.state.volFogAlbedo[1],
          this.state.volFogAlbedo[2],
        ],
        anisotropy: this.state.volFogAnisotropy,
      });
      if (res.ok) {
        this.volFogInstalled = true;
        this.volFogEnabled = true;
      }
      return;
    }
    if (this.volFogInstalled && this.volFogEnabled !== wantGlobal) {
      host.setFeatureEnabled(FEATURE_VOLUMETRIC_FOG, wantGlobal);
      this.volFogEnabled = wantGlobal;
    }
  }

  private installLumenHwrt(host: EcsAutowireHostAdapter, cfg: EcsLumenAutowireConfig): void {
    this.lumenAttempted = true;
    const opts = typeof cfg === 'object' && cfg !== null ? cfg : {};
    const sky = this.state.sky;
    const res = host.enableLumenHwrt({
      ...opts,
      ...(sky.found && opts.skyColor === undefined
        ? {
            skyColor: [sky.color[0], sky.color[1], sky.color[2]],
            skyIntensity: opts.skyIntensity ?? sky.intensity,
          }
        : {}),
    });
    if (res.ok) {
      this.lumenHandle = res.value;
      this.lumenEnabled = true;
      this.lumenFallbackReason = null;
      this.lumenLastError = undefined;
      return;
    }
    this.lumenEnabled = false;
    this.lumenFallbackReason = classifyLumenFailureReason(res.error);
    this.lumenLastError = res.error.message;
  }

  private applyLumenHwrt(host: EcsAutowireHostAdapter): void {
    const cfg = this.lumenConfig;
    const wantConfigured =
      cfg === true || (typeof cfg === 'object' && cfg !== null && cfg.enabled !== false);
    if (!wantConfigured && cfg !== undefined && this.lumenHandle === undefined) {
      this.lumenFallbackReason = 'disabled-by-config';
      this.lumenLastError = undefined;
    }
    if (
      wantConfigured &&
      cfg !== undefined &&
      this.lumenHandle === undefined &&
      !this.lumenAttempted
    ) {
      this.installLumenHwrt(host, cfg);
    }
    if (this.lumenHandle === undefined) return;
    if (cfg !== undefined && this.lumenEnabled !== wantConfigured) {
      host.setFeatureEnabled(FEATURE_LUMEN_HWRT, wantConfigured);
      this.lumenEnabled = wantConfigured;
      this.lumenFallbackReason = wantConfigured ? null : 'disabled-by-config';
    }
    if (this.lumenEnabled && this.state.sky.found) {
      const params: LumenHwrtRuntimeParams = {
        skyColor: [this.state.sky.color[0], this.state.sky.color[1], this.state.sky.color[2]],
        skyIntensity: this.state.sky.intensity,
      };
      this.lumenHandle.setParams(params);
    }
  }

  notifyTopologyChanged(): void {
    this.taaHandle?.resetHistory();
  }

  reset(): void {
    this.atmosphereHandle = undefined;
    this.atmosphereEnabled = false;
    this.gtaoHandle = undefined;
    this.gtaoInstalled = false;
    this.gtaoEnabled = false;
    this.ssrHandle = undefined;
    this.ssrInstalled = false;
    this.ssrEnabled = false;
    this.taaHandle = undefined;
    this.taaEnabled = false;
    this.taaBlend = TAA_DEFAULT_BLEND;
    this.smaaInstalled = false;
    this.smaaEnabled = false;
    this.volFogInstalled = false;
    this.volFogEnabled = false;
    this.volMediaHandle = undefined;
    this.volMediaEnabled = false;
    this.lumenHandle = undefined;
    this.lumenEnabled = false;
    this.lumenAttempted = false;
    this.lumenFallbackReason = 'disabled-by-config';
    this.lumenLastError = undefined;
  }
}
