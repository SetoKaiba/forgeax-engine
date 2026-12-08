// Physical LUT-based Atmosphere Sky KernelRenderFeature on KernelRenderGraph:
//   - Aligns 1:1 with `@forgeax/engine-shader` Atmosphere LUT passes:
//     1) Transmittance LUT (256x64, 128 steps, medium-cached)
//     2) Multiple-Scattering LUT (32x32, 64x32 Fibonacci sphere integral, medium-cached)
//     3) Sky-View LUT (192x208, 64 quadratic steps, view/sun-cached)
//     4) Distant Sky Light LUT (1x1, 64x64 isotropic sphere integral, sun-cached)
//     5) Fullscreen Background + Sky Fog + Distant Aerial Perspective composite
// Executes identically across Dawn WebGPU, Browser WebGPU, and Native Rust wgpu.

import type { KernelAssetApi } from '../../contract.js';
import { TEXTURE_FORMAT_RGBA16_FLOAT } from '../../dynamic-texture.js';
import { type KernelError, ok, type Result } from '../../errors.js';
import type {
  KernelGraphTextureHandle,
  KernelRenderFeature,
  KernelRenderFeatureStage,
} from '../../graph/types.js';
import type { BindingSetId, SamplerId, ShaderProgramId, TextureId } from '../../handles.js';
import { kernelMat4Invert } from '../math.js';
import { fogModeToCode } from '../shared-shaders.js';
import type { KernelStandardFogInput, KernelStandardPipelineFrame } from '../types.js';
import {
  buildAtmosphereBackgroundWgsl,
  buildAtmosphereDistantSkyComputeWgsl,
  buildAtmosphereDistantSkyWgsl,
  buildAtmosphereMultipleScatteringWgsl,
  buildAtmosphereSkyViewWgsl,
  buildAtmosphereTransmittanceWgsl,
} from './atmosphere-sky-shaders.js';

const DEFAULT_PLANET_RADIUS_M = 6_360_000;
const DEFAULT_ATMOSPHERE_HEIGHT_M = 60_000;
const DEFAULT_RAYLEIGH_SCATTERING: readonly [number, number, number] = [
  5.802e-6, 13.558e-6, 33.1e-6,
];
const DEFAULT_RAYLEIGH_SCALE_HEIGHT_M = 8_000;
const DEFAULT_MIE_SCATTERING = 3.996e-6;
const DEFAULT_MIE_ABSORPTION = 0.444e-6;
const DEFAULT_MIE_SCALE_HEIGHT_M = 1_200;
const DEFAULT_MIE_ANISOTROPY = 0.8;
const DEFAULT_ABSORPTION: readonly [number, number, number] = [0.65e-6, 1.881e-6, 0.085e-6];
const DEFAULT_ABSORPTION_PEAK_HEIGHT_M = 25_000;
const DEFAULT_ABSORPTION_HALF_WIDTH_M = 15_000;
const DEFAULT_GROUND_ALBEDO: readonly [number, number, number] = [0.4, 0.4, 0.4];
const DEFAULT_SUN_ANGULAR_RADIUS = 0.004675;
const LUT_USAGE_SAMPLE_RENDER = 0x04 | 0x10;
const LUT_USAGE_SAMPLE_STORAGE = 0x04 | 0x08 | 0x10;
const ATMO_UBO_FLOATS = 68;

export interface AtmosphereSkyKernelFeatureOptions {
  readonly name?: string | undefined;
  readonly stage?: KernelRenderFeatureStage | undefined;
  readonly hdrFormat?: GPUTextureFormat | undefined;
  /** Direction pointing TOWARD the sun. Defaults to the primary directional light in `frame.lights`. */
  readonly sunDirection?: readonly [number, number, number] | undefined;
  readonly sunColor?: readonly [number, number, number] | undefined;
  readonly sunIntensity?: number | undefined;
  readonly turbidity?: number | undefined;
  readonly physical?: boolean | undefined;
  readonly backgroundOnly?: boolean | undefined;
  readonly planetRadius?: number | undefined;
  readonly atmosphereHeight?: number | undefined;
  readonly groundOrigin?: readonly [number, number, number] | undefined;
  readonly rayleighScattering?: readonly [number, number, number] | undefined;
  readonly rayleighScaleHeight?: number | undefined;
  readonly mieScattering?: number | undefined;
  readonly mieAbsorption?: number | undefined;
  readonly mieScaleHeight?: number | undefined;
  readonly mieAnisotropy?: number | undefined;
  readonly absorption?: readonly [number, number, number] | undefined;
  readonly absorptionPeakHeight?: number | undefined;
  readonly absorptionHalfWidth?: number | undefined;
  readonly groundColor?: readonly [number, number, number] | undefined;
  readonly groundAlbedo?: readonly [number, number, number] | undefined;
  readonly multipleScattering?: number | undefined;
  readonly sunAngularRadius?: number | undefined;
  readonly aerialPerspectiveStart?: number | undefined;
  readonly aerialPerspectiveDistanceScale?: number | undefined;
  readonly exposureScale?: number | undefined;
  readonly fog?: KernelStandardFogInput | undefined;
  readonly fogSunScatter?: number | undefined;
  /** Opt-in Class 3 aerial perspective integration quality (`'standard'` = 16 steps, `'fast'` = 6 steps). */
  readonly aerialPerspectiveQuality?: 'standard' | 'fast' | undefined;
  /** Opt-in Class 3 variable step count (4..32) in the Sky-View LUT instead of fixed 64 steps. */
  readonly skyViewVariableSteps?: boolean | undefined;
  /** Opt-in Class 3 observer position quantization in meters for Sky-View LUT caching (default 0). */
  readonly skyViewPositionQuantizationM?: number | undefined;
  /** Opt-in Class 2 half-precision (`enable f16;`) scatter accumulation when device enabled `shader-f16`. */
  readonly shaderFloat16?: boolean | undefined;
  readonly enabled?: boolean | undefined;
}

export type AtmosphereSkyRuntimeParams = Partial<
  Omit<AtmosphereSkyKernelFeatureOptions, 'name' | 'stage' | 'hdrFormat' | 'enabled'>
>;

export interface AtmosphereSkyKernelFeatureHandle {
  readonly feature: KernelRenderFeature<KernelStandardPipelineFrame>;
  setSunDirection(dir: readonly [number, number, number]): void;
  setParams(params: AtmosphereSkyRuntimeParams): void;
  update(patch: Partial<AtmosphereSkyKernelFeatureOptions>): void;
  dispose(): void;
}

interface MutableAtmoState {
  sunDirection: readonly [number, number, number] | undefined;
  sunColor: readonly [number, number, number] | undefined;
  sunIntensity: number | undefined;
  turbidity: number | undefined;
  backgroundOnly: boolean;
  planetRadius: number;
  atmosphereHeight: number;
  groundOrigin: readonly [number, number, number];
  rayleighScattering: readonly [number, number, number];
  rayleighScaleHeight: number;
  mieScattering: number | undefined;
  mieAbsorption: number;
  mieScaleHeight: number;
  mieAnisotropy: number;
  absorption: readonly [number, number, number];
  absorptionPeakHeight: number;
  absorptionHalfWidth: number;
  groundAlbedo: readonly [number, number, number];
  multipleScattering: number;
  sunAngularRadius: number;
  aerialPerspectiveStart: number;
  aerialPerspectiveDistanceScale: number;
  exposureScale: number;
  fog: KernelStandardFogInput | undefined;
  fogSunScatter: number;
  aerialPerspectiveQuality: 'standard' | 'fast';
  skyViewVariableSteps: boolean;
  skyViewPositionQuantizationM: number;
  shaderFloat16: boolean;
}

interface AtmoGpuResources {
  readonly transShader: ShaderProgramId;
  readonly multiShader: ShaderProgramId;
  readonly skyViewShader: ShaderProgramId;
  readonly distantShader: ShaderProgramId;
  readonly bgShader: ShaderProgramId;
  readonly bgMsaaShader: ShaderProgramId;
  readonly transTex: TextureId;
  readonly multiTex: TextureId;
  readonly skyViewTex: TextureId;
  readonly distantTex: TextureId;
  readonly lutSampler: SamplerId;
}

interface AtmoFrameSync {
  preparedThisFrame: boolean;
  submittedMediumKey: string;
  submittedSkyKey: string;
  submittedDistantKey: string;
  currentMediumKey: string;
  currentSkyKey: string;
  currentDistantKey: string;
  mediumDirty: boolean;
  skyDirty: boolean;
  distantDirty: boolean;
  skyFogActive: boolean;
}

function sanitizeQuantizationMeters(value: number | undefined): number {
  return value !== undefined && Number.isFinite(value) && value > 0 ? value : 0;
}

function createInitialAtmoMedium(options: AtmosphereSkyKernelFeatureOptions) {
  return {
    planetRadius: options.planetRadius ?? DEFAULT_PLANET_RADIUS_M,
    atmosphereHeight: options.atmosphereHeight ?? DEFAULT_ATMOSPHERE_HEIGHT_M,
    groundOrigin: options.groundOrigin ?? ([0, 0, 0] as readonly [number, number, number]),
    rayleighScattering: options.rayleighScattering ?? DEFAULT_RAYLEIGH_SCATTERING,
    rayleighScaleHeight: options.rayleighScaleHeight ?? DEFAULT_RAYLEIGH_SCALE_HEIGHT_M,
    mieScattering: options.mieScattering,
    mieAbsorption: options.mieAbsorption ?? DEFAULT_MIE_ABSORPTION,
    mieScaleHeight: options.mieScaleHeight ?? DEFAULT_MIE_SCALE_HEIGHT_M,
    mieAnisotropy: options.mieAnisotropy ?? DEFAULT_MIE_ANISOTROPY,
    absorption: options.absorption ?? DEFAULT_ABSORPTION,
    absorptionPeakHeight: options.absorptionPeakHeight ?? DEFAULT_ABSORPTION_PEAK_HEIGHT_M,
    absorptionHalfWidth: options.absorptionHalfWidth ?? DEFAULT_ABSORPTION_HALF_WIDTH_M,
  };
}

function createInitialAtmoState(options: AtmosphereSkyKernelFeatureOptions): MutableAtmoState {
  return {
    sunDirection: options.sunDirection,
    sunColor: options.sunColor,
    sunIntensity: options.sunIntensity,
    turbidity: options.turbidity,
    backgroundOnly: options.backgroundOnly === true,
    ...createInitialAtmoMedium(options),
    groundAlbedo: options.groundAlbedo ?? options.groundColor ?? DEFAULT_GROUND_ALBEDO,
    multipleScattering: options.multipleScattering ?? 1.0,
    sunAngularRadius: options.sunAngularRadius ?? DEFAULT_SUN_ANGULAR_RADIUS,
    aerialPerspectiveStart: options.aerialPerspectiveStart ?? 0,
    aerialPerspectiveDistanceScale: options.aerialPerspectiveDistanceScale ?? 1,
    exposureScale: options.exposureScale ?? 1.0,
    fog: options.fog,
    fogSunScatter: options.fogSunScatter ?? 0,
    aerialPerspectiveQuality: options.aerialPerspectiveQuality ?? 'standard',
    skyViewVariableSteps: options.skyViewVariableSteps === true,
    skyViewPositionQuantizationM: sanitizeQuantizationMeters(options.skyViewPositionQuantizationM),
    shaderFloat16: options.shaderFloat16 === true,
  };
}

function applyAtmoSunAndFogPatch(
  state: MutableAtmoState,
  patch: Partial<AtmosphereSkyKernelFeatureOptions>,
): void {
  if ('sunDirection' in patch) state.sunDirection = patch.sunDirection;
  if ('sunColor' in patch) state.sunColor = patch.sunColor;
  if ('sunIntensity' in patch) state.sunIntensity = patch.sunIntensity;
  if ('turbidity' in patch) state.turbidity = patch.turbidity;
  if (patch.backgroundOnly !== undefined) state.backgroundOnly = patch.backgroundOnly;
  if (patch.sunAngularRadius !== undefined) state.sunAngularRadius = patch.sunAngularRadius;
  if (patch.exposureScale !== undefined) state.exposureScale = patch.exposureScale;
  if ('fog' in patch) state.fog = patch.fog;
  if (patch.fogSunScatter !== undefined) state.fogSunScatter = patch.fogSunScatter;
}

function applyAtmoOpticalPatch(
  state: MutableAtmoState,
  patch: Partial<AtmosphereSkyKernelFeatureOptions>,
): void {
  if (patch.planetRadius !== undefined) state.planetRadius = patch.planetRadius;
  if (patch.atmosphereHeight !== undefined) state.atmosphereHeight = patch.atmosphereHeight;
  if (patch.groundOrigin !== undefined) state.groundOrigin = patch.groundOrigin;
  if (patch.rayleighScattering !== undefined) state.rayleighScattering = patch.rayleighScattering;
  if (patch.rayleighScaleHeight !== undefined) {
    state.rayleighScaleHeight = patch.rayleighScaleHeight;
  }
  if ('mieScattering' in patch) state.mieScattering = patch.mieScattering;
  if (patch.mieAbsorption !== undefined) state.mieAbsorption = patch.mieAbsorption;
  if (patch.mieScaleHeight !== undefined) state.mieScaleHeight = patch.mieScaleHeight;
  if (patch.mieAnisotropy !== undefined) state.mieAnisotropy = patch.mieAnisotropy;
}

function applyAtmoPatch(
  state: MutableAtmoState,
  patch: Partial<AtmosphereSkyKernelFeatureOptions>,
): void {
  applyAtmoSunAndFogPatch(state, patch);
  applyAtmoOpticalPatch(state, patch);
  if (patch.absorption !== undefined) state.absorption = patch.absorption;
  if (patch.absorptionPeakHeight !== undefined) {
    state.absorptionPeakHeight = patch.absorptionPeakHeight;
  }
  if (patch.absorptionHalfWidth !== undefined) {
    state.absorptionHalfWidth = patch.absorptionHalfWidth;
  }
  if (patch.groundAlbedo !== undefined) state.groundAlbedo = patch.groundAlbedo;
  else if (patch.groundColor !== undefined) state.groundAlbedo = patch.groundColor;
  if (patch.multipleScattering !== undefined) state.multipleScattering = patch.multipleScattering;
  if (patch.aerialPerspectiveStart !== undefined) {
    state.aerialPerspectiveStart = patch.aerialPerspectiveStart;
  }
  if (patch.aerialPerspectiveDistanceScale !== undefined) {
    state.aerialPerspectiveDistanceScale = patch.aerialPerspectiveDistanceScale;
  }
  if (patch.aerialPerspectiveQuality !== undefined) {
    state.aerialPerspectiveQuality = patch.aerialPerspectiveQuality;
  }
  if (patch.skyViewVariableSteps !== undefined) {
    state.skyViewVariableSteps = patch.skyViewVariableSteps === true;
  }
  if (patch.skyViewPositionQuantizationM !== undefined) {
    state.skyViewPositionQuantizationM =
      Number.isFinite(patch.skyViewPositionQuantizationM) && patch.skyViewPositionQuantizationM > 0
        ? patch.skyViewPositionQuantizationM
        : 0;
  }
  if (patch.shaderFloat16 !== undefined) {
    state.shaderFloat16 = patch.shaderFloat16 === true;
  }
}

function resolveEffectiveMieScattering(state: MutableAtmoState): number {
  if (state.mieScattering !== undefined) return Math.max(0, state.mieScattering);
  return (
    DEFAULT_MIE_SCATTERING *
    (state.turbidity !== undefined ? Math.max(0.1, state.turbidity) / 2.2 : 1)
  );
}

function computeMediumKey(state: MutableAtmoState): string {
  const mieScat = resolveEffectiveMieScattering(state);
  return [
    state.planetRadius,
    state.atmosphereHeight,
    state.rayleighScattering[0],
    state.rayleighScattering[1],
    state.rayleighScattering[2],
    state.rayleighScaleHeight,
    mieScat,
    state.mieAbsorption,
    state.mieScaleHeight,
    state.absorption[0],
    state.absorption[1],
    state.absorption[2],
    state.absorptionPeakHeight,
    state.absorptionHalfWidth,
    state.groundAlbedo[0],
    state.groundAlbedo[1],
    state.groundAlbedo[2],
  ].join('|');
}

function resolveSunFromFrame(
  frame: KernelStandardPipelineFrame,
  state: MutableAtmoState,
  outDir: [number, number, number],
  outColor: [number, number, number],
): number {
  const lights = frame.lights;
  let primary:
    | {
        readonly direction?: readonly [number, number, number] | undefined;
        readonly color: readonly [number, number, number];
        readonly intensity: number;
      }
    | undefined;
  if (lights !== undefined) {
    for (let i = 0; i < lights.length; i++) {
      const l = lights[i];
      if (l?.kind === 'directional' && l.direction !== undefined) {
        if (l.castShadow === true) {
          primary = l;
          break;
        }
        primary ??= l;
      }
    }
  }
  if (state.sunDirection !== undefined) {
    outDir[0] = state.sunDirection[0];
    outDir[1] = state.sunDirection[1];
    outDir[2] = state.sunDirection[2];
  } else if (primary?.direction !== undefined) {
    outDir[0] = -primary.direction[0];
    outDir[1] = -primary.direction[1];
    outDir[2] = -primary.direction[2];
  } else {
    outDir[0] = 0.45;
    outDir[1] = 0.65;
    outDir[2] = 0.6;
  }
  const len = Math.hypot(outDir[0], outDir[1], outDir[2]);
  if (len > 1e-6) {
    outDir[0] /= len;
    outDir[1] /= len;
    outDir[2] /= len;
  } else {
    outDir[0] = 0;
    outDir[1] = 1;
    outDir[2] = 0;
  }
  const color = state.sunColor ?? primary?.color ?? [1.0, 1.0, 1.0];
  outColor[0] = color[0];
  outColor[1] = color[1];
  outColor[2] = color[2];
  return state.sunIntensity ?? primary?.intensity ?? 1.8;
}

function packAtmosphereUniforms(
  uboF32: Float32Array,
  invVp: Float32Array,
  frame: KernelStandardPipelineFrame,
  state: MutableAtmoState,
  sunDir: [number, number, number],
  sunColor: [number, number, number],
): void {
  const sunIntensity = resolveSunFromFrame(frame, state, sunDir, sunColor);
  const mieScat = resolveEffectiveMieScattering(state);

  uboF32.set(invVp, 0);
  uboF32[16] = frame.camera.position[0];
  uboF32[17] = frame.camera.position[1];
  uboF32[18] = frame.camera.position[2];
  uboF32[19] = frame.camera.projection === 'orthographic' ? 1 : 0;

  uboF32[20] = state.groundOrigin[0] * 0.001;
  uboF32[21] = state.groundOrigin[1] * 0.001;
  uboF32[22] = state.groundOrigin[2] * 0.001;
  uboF32[23] = Math.max(1e-3, state.planetRadius * 0.001);

  uboF32[24] = state.rayleighScattering[0] * 1000;
  uboF32[25] = state.rayleighScattering[1] * 1000;
  uboF32[26] = state.rayleighScattering[2] * 1000;
  uboF32[27] = Math.max(1e-3, state.rayleighScaleHeight * 0.001);

  uboF32[28] = mieScat * 1000;
  uboF32[29] = Math.max(0, state.mieAbsorption * 1000);
  uboF32[30] = Math.max(1e-3, state.mieScaleHeight * 0.001);
  uboF32[31] = Math.max(-0.99, Math.min(0.99, state.mieAnisotropy));

  uboF32[32] = state.absorption[0] * 1000;
  uboF32[33] = state.absorption[1] * 1000;
  uboF32[34] = state.absorption[2] * 1000;
  uboF32[35] = Math.max(0, state.absorptionPeakHeight * 0.001);

  uboF32[36] = state.groundAlbedo[0];
  uboF32[37] = state.groundAlbedo[1];
  uboF32[38] = state.groundAlbedo[2];
  uboF32[39] = Math.max(1e-3, state.absorptionHalfWidth * 0.001);

  uboF32[40] = Math.max(1e-3, state.atmosphereHeight * 0.001);
  uboF32[41] = Math.max(0, state.multipleScattering);
  uboF32[42] = Math.max(0, state.aerialPerspectiveStart * 0.001);
  uboF32[43] = Math.max(0, state.aerialPerspectiveDistanceScale);

  uboF32[44] = Math.max(0, state.sunAngularRadius);
  uboF32[45] = Math.max(0, state.exposureScale);
  uboF32[46] = state.backgroundOnly ? 1 : 0;
  uboF32[47] = Math.max(0.01, frame.camera.near ?? 0.1);

  uboF32[48] = sunDir[0];
  uboF32[49] = sunDir[1];
  uboF32[50] = sunDir[2];
  uboF32[51] = Math.max(0, sunIntensity);

  uboF32[52] = sunColor[0];
  uboF32[53] = sunColor[1];
  uboF32[54] = sunColor[2];
  uboF32[55] = Math.max(1, frame.camera.far ?? 1000);

  const fog = state.fog;
  uboF32[56] = fog?.color[0] ?? 0;
  uboF32[57] = fog?.color[1] ?? 0;
  uboF32[58] = fog?.color[2] ?? 0;
  uboF32[59] = fogModeToCode(fog?.mode);
  uboF32[60] = fog?.density ?? 0;
  uboF32[61] = fog?.heightFalloff ?? 0;
  uboF32[62] = fog?.near ?? 10;
  uboF32[63] = fog?.far ?? 100;
  uboF32[64] = fog?.maxOpacity ?? 0;
  uboF32[65] = fog?.skyOpacity ?? 1;
  uboF32[66] = Math.max(0, state.fogSunScatter);
  uboF32[67] = 0;
}

function createLutTexture(
  assets: KernelAssetApi,
  width: number,
  height: number,
  label: string,
): Result<TextureId, KernelError> {
  return assets.createTexture({
    width,
    height,
    format: TEXTURE_FORMAT_RGBA16_FLOAT,
    usage: LUT_USAGE_SAMPLE_RENDER,
    mipLevelCount: 1,
    arrayLayerCount: 1,
    label,
  });
}

function createAtmosphereGpuResources(
  assets: KernelAssetApi,
  prefix: string,
  hdrFormat: GPUTextureFormat,
): Result<AtmoGpuResources, KernelError> {
  const regShader = (
    code: string,
    fragmentEntryPoint: string,
    format: GPUTextureFormat,
    label: string,
  ) =>
    assets.registerShaderProgram({
      code,
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint,
      layoutFamilyId: 0,
      colorFormats: [format],
      label,
    });

  const transShader = regShader(
    buildAtmosphereTransmittanceWgsl(),
    'fs_main',
    'rgba16float',
    `${prefix}.transmittance`,
  );
  if (!transShader.ok) return transShader;
  const multiShader = regShader(
    buildAtmosphereMultipleScatteringWgsl(),
    'fs_main',
    'rgba16float',
    `${prefix}.multiple-scattering`,
  );
  if (!multiShader.ok) return multiShader;
  const skyViewShader = regShader(
    buildAtmosphereSkyViewWgsl(),
    'fs_main',
    'rgba16float',
    `${prefix}.sky-view`,
  );
  if (!skyViewShader.ok) return skyViewShader;
  const distantShader = regShader(
    buildAtmosphereDistantSkyWgsl(),
    'fs_main',
    'rgba16float',
    `${prefix}.distant-sky`,
  );
  if (!distantShader.ok) return distantShader;
  const bgShader = regShader(
    buildAtmosphereBackgroundWgsl(false),
    'atmosphere_background_fs',
    hdrFormat,
    `${prefix}.sky`,
  );
  if (!bgShader.ok) return bgShader;
  const bgMsaaShader = regShader(
    buildAtmosphereBackgroundWgsl(true),
    'atmosphere_background_fs',
    hdrFormat,
    `${prefix}.sky.msaa`,
  );

  const samplerRes = assets.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    label: `${prefix}.lut-sampler`,
  });
  if (!samplerRes.ok) return samplerRes;

  const createdTextures: TextureId[] = [];
  const cleanup = () => {
    for (const id of createdTextures) assets.destroyTexture(id);
  };
  const transTex = createLutTexture(assets, 256, 64, `${prefix}.transmittance.tex`);
  if (!transTex.ok) return transTex;
  createdTextures.push(transTex.value);
  const multiTex = createLutTexture(assets, 32, 32, `${prefix}.multiple-scattering.tex`);
  if (!multiTex.ok) {
    cleanup();
    return multiTex;
  }
  createdTextures.push(multiTex.value);
  const skyViewTex = createLutTexture(assets, 192, 208, `${prefix}.sky-view.tex`);
  if (!skyViewTex.ok) {
    cleanup();
    return skyViewTex;
  }
  createdTextures.push(skyViewTex.value);
  const distantTex = createLutTexture(assets, 1, 1, `${prefix}.distant-sky.tex`);
  if (!distantTex.ok) {
    cleanup();
    return distantTex;
  }

  return ok({
    transShader: transShader.value,
    multiShader: multiShader.value,
    skyViewShader: skyViewShader.value,
    distantShader: distantShader.value,
    bgShader: bgShader.value,
    bgMsaaShader: bgMsaaShader.ok ? bgMsaaShader.value : bgShader.value,
    transTex: transTex.value,
    multiTex: multiTex.value,
    skyViewTex: skyViewTex.value,
    distantTex: distantTex.value,
    lutSampler: samplerRes.value,
  });
}

function updateFrameDirtyKeys(
  sync: AtmoFrameSync,
  frame: KernelStandardPipelineFrame,
  state: MutableAtmoState,
  uboF32: Float32Array,
  invVpScratch: Float32Array,
  sunDirScratch: [number, number, number],
  sunColScratch: [number, number, number],
): void {
  if (sync.preparedThisFrame) return;
  sync.preparedThisFrame = true;
  kernelMat4Invert(frame.camera.viewProj, invVpScratch);
  packAtmosphereUniforms(uboF32, invVpScratch, frame, state, sunDirScratch, sunColScratch);

  const medKey = computeMediumKey(state);
  const sDirKey = `${Math.round(sunDirScratch[0] * 1000)},${Math.round(sunDirScratch[1] * 1000)},${Math.round(sunDirScratch[2] * 1000)}`;
  const relX = frame.camera.position[0] - state.groundOrigin[0];
  const relY = frame.camera.position[1] - state.groundOrigin[1];
  const relZ = frame.camera.position[2] - state.groundOrigin[2];
  const quantM = state.skyViewPositionQuantizationM;
  const camX = quantM > 0 ? Math.round(relX / quantM) : Math.round(relX * 0.1);
  const camY = quantM > 0 ? Math.round(relY / quantM) : Math.round(relY * 10);
  const camZ = quantM > 0 ? Math.round(relZ / quantM) : Math.round(relZ * 0.1);
  const skyKey = `${medKey}#${state.mieAnisotropy}|${state.multipleScattering}|${Number(state.skyViewVariableSteps)}|${Number(state.shaderFloat16)}|${sDirKey}|${camX},${camY},${camZ}`;
  const distantKey = `${medKey}#${state.multipleScattering}|${sDirKey}`;

  sync.currentMediumKey = medKey;
  sync.currentSkyKey = skyKey;
  sync.currentDistantKey = distantKey;
  sync.mediumDirty = sync.submittedMediumKey !== medKey;
  sync.skyDirty = sync.mediumDirty || sync.submittedSkyKey !== skyKey;
  sync.distantDirty = sync.mediumDirty || sync.submittedDistantKey !== distantKey;
  const fog = state.fog;
  sync.skyFogActive =
    !state.backgroundOnly &&
    fog !== undefined &&
    fogModeToCode(fog.mode) > 0 &&
    (fog.maxOpacity ?? 0) > 0 &&
    (fog.skyOpacity ?? 1) > 0;
}

interface ImportedLutHandles {
  readonly trans: KernelGraphTextureHandle;
  readonly multi: KernelGraphTextureHandle;
  readonly skyView: KernelGraphTextureHandle;
  readonly distant: KernelGraphTextureHandle;
}

function importAtmosphereLutHandles(
  builder: Parameters<KernelRenderFeature<KernelStandardPipelineFrame>['install']>[0],
  prefix: string,
  gpu: AtmoGpuResources,
  distantTexId: TextureId,
): Result<ImportedLutHandles, KernelError> {
  const trans = builder.importTexture(
    `${prefix}.transmittance`,
    { format: 'rgba16float', width: 256, height: 64 },
    () => gpu.transTex,
  );
  if (!trans.ok) return trans;
  const multi = builder.importTexture(
    `${prefix}.multiple-scattering`,
    { format: 'rgba16float', width: 32, height: 32 },
    () => gpu.multiTex,
  );
  if (!multi.ok) return multi;
  const skyView = builder.importTexture(
    `${prefix}.sky-view`,
    { format: 'rgba16float', width: 192, height: 208 },
    () => gpu.skyViewTex,
  );
  if (!skyView.ok) return skyView;
  const distant = builder.importTexture(
    `${prefix}.distant-sky`,
    { format: 'rgba16float', width: 1, height: 1 },
    () => distantTexId,
  );
  if (!distant.ok) return distant;
  return ok({
    trans: trans.value,
    multi: multi.value,
    skyView: skyView.value,
    distant: distant.value,
  });
}

function addAtmosphereLutPasses(
  builder: Parameters<KernelRenderFeature<KernelStandardPipelineFrame>['install']>[0],
  prefix: string,
  gpu: AtmoGpuResources,
  luts: ImportedLutHandles,
  uboBytes: Uint8Array,
  sync: AtmoFrameSync,
  prepareFrame: (frame: KernelStandardPipelineFrame) => void,
  resolveSkyViewShader: () => ShaderProgramId,
  distantComputeShader: ShaderProgramId | undefined,
): Result<void, KernelError> {
  let transBg = 0;
  const pTrans = builder.addRasterPass(`${prefix}.lut.transmittance`, {
    colorAttachments: [
      { target: luts.trans, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
    ],
    when: (frame) => {
      prepareFrame(frame);
      return sync.mediumDirty;
    },
    prepare: (_frame, res) => {
      const slice = res.writeUniform(uboBytes);
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, slice.offset, slice.length);
      transBg = b.finish();
    },
    encode: (pass) => {
      if (transBg !== 0) pass.drawFullscreen(gpu.transShader, transBg as BindingSetId);
    },
  });
  if (!pTrans.ok) return pTrans;

  let multiBg = 0;
  const pMulti = builder.addRasterPass(`${prefix}.lut.multiple-scattering`, {
    reads: [luts.trans],
    colorAttachments: [
      { target: luts.multi, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
    ],
    when: (frame) => {
      prepareFrame(frame);
      return sync.mediumDirty;
    },
    prepare: (_frame, res) => {
      const slice = res.writeUniform(uboBytes);
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, slice.offset, slice.length);
      res.bindTexture(b, 1, luts.trans);
      b.bindSampler(2, gpu.lutSampler);
      multiBg = b.finish();
    },
    encode: (pass) => {
      if (multiBg !== 0) {
        pass.drawFullscreen(gpu.multiShader, multiBg as BindingSetId);
        sync.submittedMediumKey = sync.currentMediumKey;
      }
    },
  });
  if (!pMulti.ok) return pMulti;

  let skyViewBg = 0;
  const pSkyView = builder.addRasterPass(`${prefix}.lut.sky-view`, {
    reads: [luts.trans, luts.multi],
    colorAttachments: [
      { target: luts.skyView, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
    ],
    when: (frame) => {
      prepareFrame(frame);
      return sync.skyDirty;
    },
    prepare: (_frame, res) => {
      const slice = res.writeUniform(uboBytes);
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, slice.offset, slice.length);
      res.bindTexture(b, 1, luts.trans);
      res.bindTexture(b, 2, luts.multi);
      b.bindSampler(3, gpu.lutSampler);
      skyViewBg = b.finish();
    },
    encode: (pass) => {
      if (skyViewBg !== 0) {
        pass.drawFullscreen(resolveSkyViewShader(), skyViewBg as BindingSetId);
        sync.submittedSkyKey = sync.currentSkyKey;
      }
    },
  });
  if (!pSkyView.ok) return pSkyView;

  let distantBg = 0;
  const pDistant =
    distantComputeShader !== undefined
      ? builder.addComputePass(`${prefix}.lut.distant-sky`, {
          textureReads: [luts.trans, luts.multi],
          textureWrites: [luts.distant],
          when: (frame) => {
            prepareFrame(frame);
            return sync.distantDirty && sync.skyFogActive;
          },
          prepare: (_frame, res) => {
            const slice = res.writeUniform(uboBytes);
            const b = res.beginBindingSet();
            b.bindUniformSlice(0, slice.offset, slice.length);
            res.bindTexture(b, 1, luts.trans);
            res.bindTexture(b, 2, luts.multi);
            b.bindSampler(3, gpu.lutSampler);
            res.bindTexture(b, 4, luts.distant);
            distantBg = b.finish();
          },
          encode: (pass) => {
            if (distantBg !== 0) {
              pass.dispatch(distantComputeShader, distantBg as BindingSetId, 0, 0, 1, 1, 1);
              sync.submittedDistantKey = sync.currentDistantKey;
            }
          },
        })
      : builder.addRasterPass(`${prefix}.lut.distant-sky`, {
          reads: [luts.trans, luts.multi],
          colorAttachments: [
            { target: luts.distant, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
          ],
          when: (frame) => {
            prepareFrame(frame);
            return sync.distantDirty && sync.skyFogActive;
          },
          prepare: (_frame, res) => {
            const slice = res.writeUniform(uboBytes);
            const b = res.beginBindingSet();
            b.bindUniformSlice(0, slice.offset, slice.length);
            res.bindTexture(b, 1, luts.trans);
            res.bindTexture(b, 2, luts.multi);
            b.bindSampler(3, gpu.lutSampler);
            distantBg = b.finish();
          },
          encode: (pass) => {
            if (distantBg !== 0) {
              pass.drawFullscreen(gpu.distantShader, distantBg as BindingSetId);
              sync.submittedDistantKey = sync.currentDistantKey;
            }
          },
        });
  if (!pDistant.ok) return pDistant;
  return ok(undefined);
}

/**
 * Creates a physical LUT-based Rayleigh + Mie + Ozone atmosphere sky `KernelRenderFeature`
 * aligned 1:1 with `@forgeax/engine-shader` Atmosphere passes.
 */
export function createAtmosphereSkyKernelFeature(
  assets: KernelAssetApi,
  options: AtmosphereSkyKernelFeatureOptions = {},
): Result<AtmosphereSkyKernelFeatureHandle, KernelError> {
  const hdrFormat = options.hdrFormat ?? 'rgba16float';
  const prefix = options.name ?? 'kernel.atmosphere-sky';
  const gpuRes = createAtmosphereGpuResources(assets, prefix, hdrFormat);
  if (!gpuRes.ok) return gpuRes;
  const gpu = gpuRes.value;

  const uboF32 = new Float32Array(ATMO_UBO_FLOATS);
  const uboBytes = new Uint8Array(uboF32.buffer);
  const invVpScratch = new Float32Array(16);
  const sunDirScratch: [number, number, number] = [0.45, 0.65, 0.6];
  const sunColScratch: [number, number, number] = [1, 1, 1];
  const state = createInitialAtmoState(options);
  const skyViewShaderVariants = new Map<string, ShaderProgramId>();
  skyViewShaderVariants.set('0:0', gpu.skyViewShader);
  const bgShaderVariants = new Map<string, ShaderProgramId>();
  bgShaderVariants.set('0:0:1:16:0', gpu.bgShader);
  bgShaderVariants.set('1:0:1:16:0', gpu.bgMsaaShader);

  const resolveSkyViewShader = (): ShaderProgramId => {
    const key = `${Number(state.skyViewVariableSteps)}:${Number(state.shaderFloat16)}`;
    const existing = skyViewShaderVariants.get(key);
    if (existing !== undefined) return existing;
    const res = assets.registerShaderProgram({
      code: buildAtmosphereSkyViewWgsl(state.skyViewVariableSteps, state.shaderFloat16),
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: 0,
      colorFormats: ['rgba16float'],
      label: `${prefix}.sky-view.${key}`,
    });
    if (!res.ok) return gpu.skyViewShader;
    skyViewShaderVariants.set(key, res.value);
    return res.value;
  };

  const resolveBgShader = (frame: KernelStandardPipelineFrame): ShaderProgramId => {
    const msaaDepth = frame.sampleCount === 4;
    const isOrtho = frame.camera.projection === 'orthographic';
    const px = (frame.camera.position[0] - state.groundOrigin[0]) * 0.001;
    const py =
      (frame.camera.position[1] - state.groundOrigin[1]) * 0.001 + state.planetRadius * 0.001;
    const pz = (frame.camera.position[2] - state.groundOrigin[2]) * 0.001;
    const rObs = Math.hypot(px, py, pz);
    const rTop = (state.planetRadius + state.atmosphereHeight) * 0.001;
    const lutOnly = !isOrtho && rObs < rTop * 0.9999;
    const apEnabled = !state.backgroundOnly && state.aerialPerspectiveDistanceScale > 0;
    const apSteps = state.aerialPerspectiveQuality === 'fast' ? 6 : 16;
    const useF16 = state.shaderFloat16;
    const key = `${Number(msaaDepth)}:${Number(lutOnly)}:${Number(apEnabled)}:${apSteps}:${Number(useF16)}`;
    const existing = bgShaderVariants.get(key);
    if (existing !== undefined) return existing;
    const res = assets.registerShaderProgram({
      code: buildAtmosphereBackgroundWgsl({
        msaaDepth,
        lutOnly,
        aerialPerspectiveEnabled: apEnabled,
        aerialPerspectiveSteps: apSteps,
        useF16,
      }),
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'atmosphere_background_fs',
      layoutFamilyId: 0,
      colorFormats: [hdrFormat],
      label: `${prefix}.sky.${key}`,
    });
    if (!res.ok) return msaaDepth ? gpu.bgMsaaShader : gpu.bgShader;
    bgShaderVariants.set(key, res.value);
    return res.value;
  };
  const sync: AtmoFrameSync = {
    preparedThisFrame: false,
    submittedMediumKey: '',
    submittedSkyKey: '',
    submittedDistantKey: '',
    currentMediumKey: '',
    currentSkyKey: '',
    currentDistantKey: '',
    mediumDirty: true,
    skyDirty: true,
    distantDirty: true,
    skyFogActive: false,
  };
  let distantComputeShader: ShaderProgramId | undefined;
  let distantComputeTex: TextureId | undefined;
  let distantComputeAttempted = false;
  const ensureDistantCompute = ():
    | {
        readonly shader: ShaderProgramId;
        readonly tex: TextureId;
      }
    | undefined => {
    if (!distantComputeAttempted) {
      distantComputeAttempted = true;
      const csRes = assets.registerShaderProgram({
        code: buildAtmosphereDistantSkyComputeWgsl(),
        computeEntryPoint: 'cs_main',
        layoutFamilyId: 0,
        label: `${prefix}.distant-sky.cs`,
      });
      if (csRes.ok) {
        const texRes = assets.createTexture({
          width: 1,
          height: 1,
          format: TEXTURE_FORMAT_RGBA16_FLOAT,
          usage: LUT_USAGE_SAMPLE_STORAGE,
          mipLevelCount: 1,
          arrayLayerCount: 1,
          label: `${prefix}.distant-sky.cs.tex`,
        });
        if (texRes.ok) {
          distantComputeShader = csRes.value;
          distantComputeTex = texRes.value;
        } else {
          assets.destroyShaderProgram(csRes.value);
        }
      }
    }
    return distantComputeShader !== undefined && distantComputeTex !== undefined
      ? { shader: distantComputeShader, tex: distantComputeTex }
      : undefined;
  };
  let disposed = false;

  const prepareFrame = (frame: KernelStandardPipelineFrame) => {
    updateFrameDirtyKeys(sync, frame, state, uboF32, invVpScratch, sunDirScratch, sunColScratch);
  };

  const feature: KernelRenderFeature<KernelStandardPipelineFrame> = {
    name: prefix,
    stage: options.stage ?? 'after-opaque',
    enabled: options.enabled ?? true,
    install(builder, targets) {
      if (targets.sceneDepth === undefined) return ok(undefined);
      const srcColor = targets.currentColor ?? targets.sceneColor;
      const depthView = builder.view(targets.sceneDepth, { aspect: 'depth-only' });
      const distantCompute = targets.supportsCompute === true ? ensureDistantCompute() : undefined;
      const lutsRes = importAtmosphereLutHandles(
        builder,
        prefix,
        gpu,
        distantCompute?.tex ?? gpu.distantTex,
      );
      if (!lutsRes.ok) return lutsRes;
      const luts = lutsRes.value;

      const outRes = builder.createTexture(`${prefix}.output`, {
        format: hdrFormat,
        ...(targets.sceneScale !== undefined && targets.sceneScale < 0.999
          ? { scale: targets.sceneScale }
          : {}),
      });
      if (!outRes.ok) return outRes;

      const lutPasses = addAtmosphereLutPasses(
        builder,
        prefix,
        gpu,
        luts,
        uboBytes,
        sync,
        prepareFrame,
        resolveSkyViewShader,
        distantCompute?.shader,
      );
      if (!lutPasses.ok) return lutPasses;

      let bgId = 0;
      const pBg = builder.addRasterPass(`${prefix}.sky`, {
        reads: [srcColor, depthView, luts.skyView, luts.trans, luts.multi, luts.distant],
        colorAttachments: [
          { target: outRes.value, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
        ],
        prepare: (frame, res) => {
          prepareFrame(frame);
          const slice = res.writeUniform(uboBytes);
          const b = res.beginBindingSet();
          b.bindUniformSlice(0, slice.offset, slice.length);
          res.bindTexture(b, 1, srcColor);
          res.bindTexture(b, 2, depthView);
          res.bindTexture(b, 3, luts.skyView);
          res.bindTexture(b, 4, luts.trans);
          res.bindTexture(b, 5, luts.multi);
          res.bindTexture(b, 6, luts.distant);
          b.bindSampler(7, gpu.lutSampler);
          bgId = b.finish();
        },
        encode: (pass, frame) => {
          sync.preparedThisFrame = false;
          if (bgId === 0) return;
          pass.drawFullscreen(resolveBgShader(frame), bgId as BindingSetId);
        },
      });
      if (!pBg.ok) return pBg;

      targets.setCurrentColor?.(outRes.value);
      return ok(undefined);
    },
  };

  return ok({
    feature,
    setSunDirection(dir) {
      state.sunDirection = dir;
    },
    setParams(params) {
      applyAtmoPatch(state, params);
    },
    update(patch) {
      applyAtmoPatch(state, patch);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      const destroyed = new Set<ShaderProgramId>();
      const destroyOnce = (id: ShaderProgramId) => {
        if (destroyed.has(id)) return;
        destroyed.add(id);
        assets.destroyShaderProgram(id);
      };
      destroyOnce(gpu.transShader);
      destroyOnce(gpu.multiShader);
      destroyOnce(gpu.distantShader);
      if (distantComputeShader !== undefined) destroyOnce(distantComputeShader);
      for (const s of skyViewShaderVariants.values()) destroyOnce(s);
      for (const s of bgShaderVariants.values()) destroyOnce(s);
      skyViewShaderVariants.clear();
      bgShaderVariants.clear();
      assets.destroySampler(gpu.lutSampler);
      assets.destroyTexture(gpu.transTex);
      assets.destroyTexture(gpu.multiTex);
      assets.destroyTexture(gpu.skyViewTex);
      assets.destroyTexture(gpu.distantTex);
      if (distantComputeTex !== undefined) assets.destroyTexture(distantComputeTex);
    },
  });
}
