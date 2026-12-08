import { VIDEO_SOURCE_PROVIDER_KEY } from '@forgeax/engine-graphics-extras';
import { MorphWeights } from '@forgeax/engine-scene';
import { Skin } from '@forgeax/engine-skinning';
import { Instances } from '../components/instances';
import { Tilemap } from '../components/tilemap';
// Unified `@forgeax/engine-render` ECS + RenderFeature host executing directly on RenderKernel.
// Drives an ECS World through `KernelStandardSceneRenderer` + `KernelRenderGraph`, supporting
// both native `KernelRenderFeature`s and standard `@forgeax/engine-render` `RenderFeature`s
// identically across Desktop Native (Metal/DX12/Vulkan), WebGPU/Dawn, and Browser WebGL2 WASM.

import { runtimeAssetReference } from '@forgeax/engine-assets-runtime/internal';
import type { EntityHandle, World } from '@forgeax/engine-ecs';
import {
  type AtmosphereSkyKernelFeatureHandle,
  type AtmosphereSkyKernelFeatureOptions,
  type AutoExposureKernelFeatureHandle,
  type AutoExposureKernelFeatureOptions,
  applyTsrJitterToCamera,
  type BoundedVolumetricMediaFeatureHandle,
  type BoundedVolumetricMediaFeatureOptions,
  type CompiledKernelGraphInfo,
  createAtmosphereSkyKernelFeature,
  createAutoExposureKernelFeature,
  createBoundedVolumetricMediaFeature,
  createDebugDrawKernelFeature,
  createEditorAssistanceKernelFeature,
  createGtaoKernelFeature,
  createLightShaftsKernelFeature,
  createLumenHwrtKernelFeature,
  createOitCompositeKernelFeature,
  createPcssContactShadowKernelFeature,
  createPlanarReflectionKernelFeature,
  createRenderKernel,
  createSmaaKernelFeature,
  createSsrKernelFeature,
  createStereoCompositeKernelFeature,
  createSubsurfaceScatterKernelFeature,
  createTaaKernelFeature,
  createTsrKernelFeature,
  createVfxKernelFeature,
  createVolumetricFogKernelFeature,
  createWaterAdvancedKernelFeature,
  type DebugDrawBatchSource,
  type DebugDrawKernelFeatureHandle,
  type DebugDrawKernelFeatureOptions,
  type EditorAssistanceKernelFeatureHandle,
  type EditorAssistanceKernelFeatureOptions,
  type FrameSubmitReceipt,
  type GtaoKernelFeatureHandle,
  type GtaoKernelFeatureOptions,
  type KernelAssetApi,
  type KernelCreateShaderModuleImmediate,
  type KernelError,
  type KernelOwnedAssetApi,
  type KernelReadbackResult,
  type KernelRenderFeature,
  type KernelResourceKey,
  type KernelStandardCameraInput,
  type KernelStandardCustomShaderOptions,
  type KernelStandardMaterialInput,
  type KernelStandardMeshInput,
  type KernelStandardPipelineFrame,
  type KernelStandardRendererOptions,
  KernelStandardSceneRenderer,
  type KernelStandardSceneStats,
  type KernelStandardSkyboxInput,
  type KernelStandardSkylightInput,
  type KernelStandardTextureInput,
  kernelErr,
  type LightShaftsKernelFeatureHandle,
  type LightShaftsKernelFeatureOptions,
  type LumenHwrtKernelFeatureHandle,
  type LumenHwrtKernelFeatureOptions,
  type OitCompositeKernelFeatureHandle,
  type OitCompositeKernelFeatureOptions,
  ok,
  type PcssContactShadowKernelFeatureHandle,
  type PcssContactShadowKernelFeatureOptions,
  type PlanarReflectionKernelFeatureHandle,
  type PlanarReflectionKernelFeatureOptions,
  type RenderKernel,
  type RenderKernelExecutionTarget,
  type Result,
  type SmaaKernelFeatureHandle,
  type SmaaKernelFeatureOptions,
  type SsrKernelFeatureHandle,
  type SsrKernelFeatureOptions,
  type StereoCompositeKernelFeatureHandle,
  type StereoCompositeKernelFeatureOptions,
  type SubsurfaceScatterKernelFeatureHandle,
  type SubsurfaceScatterKernelFeatureOptions,
  type SurfaceId,
  type TaaKernelFeatureHandle,
  type TaaKernelFeatureOptions,
  TEXTURE_FORMAT_BGRA8_UNORM,
  TEXTURE_FORMAT_BGRA8_UNORM_SRGB,
  TEXTURE_FORMAT_DEPTH24_PLUS,
  TEXTURE_FORMAT_DEPTH24_PLUS_STENCIL8,
  TEXTURE_FORMAT_DEPTH32_FLOAT,
  TEXTURE_FORMAT_R8_UNORM,
  TEXTURE_FORMAT_R16_FLOAT,
  TEXTURE_FORMAT_R32_FLOAT,
  TEXTURE_FORMAT_RG8_UNORM,
  TEXTURE_FORMAT_RG11B10_UFLOAT,
  TEXTURE_FORMAT_RG16_FLOAT,
  TEXTURE_FORMAT_RG32_FLOAT,
  TEXTURE_FORMAT_RGB10A2_UNORM,
  TEXTURE_FORMAT_RGBA8_UNORM,
  TEXTURE_FORMAT_RGBA8_UNORM_SRGB,
  TEXTURE_FORMAT_RGBA16_FLOAT,
  TEXTURE_FORMAT_RGBA32_FLOAT,
  TemporalHistoryPool,
  type TextureFormatCode,
  type TextureId,
  type TextureOrTempId,
  type TsrKernelFeatureHandle,
  type TsrKernelFeatureOptions,
  type VfxKernelFeatureHandle,
  type VfxKernelFeatureOptions,
  type VolumetricFogKernelFeatureHandle,
  type VolumetricFogKernelFeatureOptions,
  type WasmWgpuKernelModule,
  type WaterAdvancedKernelFeatureHandle,
  type WaterAdvancedKernelFeatureOptions,
} from '@forgeax/engine-render-kernel';
import type { RhiDevice, Texture, TextureView } from '@forgeax/engine-rhi';
import {
  LIGHT_FUNCTION_PROJECTION_WGSL,
  LIGHT_MODIFIER_PROJECTION_WGSL,
} from '@forgeax/engine-shader';
import type { AssetHandle, RenderTextureSourceToken } from '@forgeax/engine-types';
import { createBarrelDistortionMapping } from '../barrel-distortion';
import {
  CLOUD_KERNEL_FEATURE,
  type CloudKernelFeatureHandle,
  createCloudKernelFeature,
} from '../cloud/kernel-feature';
import { BarrelDistortion } from '../components/barrel-distortion';
import { CAMERA_PROJECTION_ORTHOGRAPHIC, Camera } from '../components/camera';
import {
  applyAtmosphereDirectSolarToLights,
  applyAtmosphereInscatterToFog,
  extractAtmosphereState,
} from '../environment/atmosphere-cpu';
import type { SubmittedEditorAssistanceFrame } from '../features/editor-assistance/picking';
import type { RenderFeature, RenderFeatureDiagnostics } from '../features/types';
import { type GiDiagnostics, LUMEN_HWRT_FEATURE_IDENTITY } from '../inspection-types';
import type { StandardGiProfile } from '../pipeline/standard-profile';
import type { FrameReceipt } from '../render-contract';
import { createTerrainReceiptOwner } from '../terrain/submitted';
import type { ViewportOutputInspection, ViewportOutputMode } from '../viewport-output-contract';
import {
  createWaterFluidKernelFeature,
  WATER_FLUID_FEATURE_IDENTITY,
  type WaterFluidField,
  type WaterFluidKernelFeatureHandle,
} from '../water/fluid-kernel-feature';
import {
  createWaterOceanFftKernelFeature,
  WATER_OCEAN_FEATURE_IDENTITY,
  type WaterOceanFftKernelFeatureHandle,
  type WaterOceanFftOutput,
} from '../water/ocean-fft-kernel-feature';
import {
  createWaterInfoKernelFeature,
  type WaterInfoKernelFeatureHandle,
  type WaterInfoPublished,
} from '../water/water-info-kernel-feature';
import { WATER_INFO_FEATURE_IDENTITY } from '../water/water-info-publication-work';
import { type KernelDisplayCameraView, KernelDisplayCameraViews } from './display-camera-views';
import {
  type EcsAutowireHostAdapter,
  type EcsAutowireProfileOptIns,
  EcsAutowireSync,
  type EcsLumenAutowireConfig,
} from './ecs-autowire-sync';
import {
  type CameraPostEffectsHostAdapter,
  EcsCameraPostEffectsSync,
} from './ecs-camera-post-effects-sync';
import type { ShaderSourceProviderLike } from './ecs-custom-surface-sync';
import {
  EcsEditorAssistanceSync,
  type EditorAssistanceHostAdapter,
} from './ecs-editor-assistance-sync';
import { EcsEnvSync } from './ecs-env-sync';
import type { KernelExternalTextureResolver } from './ecs-external-texture-sync';
import { type ExtractedKernelWorldView, extractWorldViewToKernel } from './ecs-extract';
import { EcsMotionBlurSync } from './ecs-motion-blur-sync';
import {
  EcsReflectionSync,
  type ReflectionHostAdapter,
  type ReflectionSyncStatus,
} from './ecs-reflection-sync';
import { EcsSceneSource, type EcsSceneSourceOptions } from './ecs-scene-source';
import {
  collectOitClaimedEntities,
  EcsSubsystemsSync,
  resolveDirectionalShadowTargets,
  type SubsystemsHostAdapter,
  type SubsystemsSyncStatus,
} from './ecs-subsystems-sync';
import { collectSubmittedTerrainSectionsWithLod } from './ecs-terrain-lod-sync';
import {
  EcsWaterFluidSync,
  type WaterFluidSyncHostAdapter,
  type WaterFluidSyncStatus,
} from './ecs-water-fluid-sync';
import {
  EcsWaterInfoSync,
  type WaterInfoSyncHostAdapter,
  type WaterInfoSyncStatus,
} from './ecs-water-info-sync';
import {
  EcsWaterOceanSync,
  type WaterOceanSyncHostAdapter,
  type WaterOceanSyncStatus,
} from './ecs-water-ocean-sync';
import { type AdaptedRenderFeatureRuntime, adaptRenderFeatureToKernel } from './feature-bridge';
import { resolveShaderFromRegistry } from './feature-bridge-predicates';
import {
  KernelGiController,
  type KernelGiHostAdapter,
  standardGiFromLumenConfig,
} from './gi-controller';
import { KernelLightFunctionAtlas } from './light-function-atlas';
import { KernelLightModifiers } from './light-modifiers';
import { FEATURE_VIEWPORT_OUTPUT, KernelViewportOutputController } from './viewport-output-feature';

/**
 * Minimal structural binding enabling `KernelRenderHost` to present directly onto a
 * browser/native swapchain canvas (e.g. `@forgeax/engine-rhi` `RhiCanvasContext` + `RhiDevice`).
 */
export interface KernelRenderCanvasBinding {
  readonly outputFormat: GPUTextureFormat;
  getCurrentTexture(): { readonly ok: true; readonly value: Texture } | { readonly ok: false };
  createTextureView(
    texture: Texture,
    desc: Record<string, unknown>,
  ): { readonly ok: true; readonly value: TextureView } | { readonly ok: false };
}

const GPU_TO_KERNEL_TEXTURE_FORMAT: Readonly<Record<string, TextureFormatCode>> = {
  rgba8unorm: TEXTURE_FORMAT_RGBA8_UNORM,
  'rgba8unorm-srgb': TEXTURE_FORMAT_RGBA8_UNORM_SRGB,
  bgra8unorm: TEXTURE_FORMAT_BGRA8_UNORM,
  'bgra8unorm-srgb': TEXTURE_FORMAT_BGRA8_UNORM_SRGB,
  rgba16float: TEXTURE_FORMAT_RGBA16_FLOAT,
  rgba32float: TEXTURE_FORMAT_RGBA32_FLOAT,
  rg11b10ufloat: TEXTURE_FORMAT_RG11B10_UFLOAT,
  rgb10a2unorm: TEXTURE_FORMAT_RGB10A2_UNORM,
  r8unorm: TEXTURE_FORMAT_R8_UNORM,
  rg8unorm: TEXTURE_FORMAT_RG8_UNORM,
  r16float: TEXTURE_FORMAT_R16_FLOAT,
  rg16float: TEXTURE_FORMAT_RG16_FLOAT,
  r32float: TEXTURE_FORMAT_R32_FLOAT,
  rg32float: TEXTURE_FORMAT_RG32_FLOAT,
  depth24plus: TEXTURE_FORMAT_DEPTH24_PLUS,
  'depth24plus-stencil8': TEXTURE_FORMAT_DEPTH24_PLUS_STENCIL8,
  depth32float: TEXTURE_FORMAT_DEPTH32_FLOAT,
};

export type KernelRenderHostProfileOptIns = EcsAutowireProfileOptIns;

export interface KernelRenderHostOptions extends KernelStandardRendererOptions {
  readonly sceneSourceNamespace?: string | undefined;
  readonly resolveSkin?: EcsSceneSourceOptions['resolveSkin'];
  /** Automatically sync `MeshAsset`/`MaterialAsset`/`TextureAsset` from `world.assets` (default `true`). */
  readonly autoSyncAssets?: boolean | undefined;
  /** Automatically drive AtmosphereSky/GTAO/SSR/TAA/TSR/SMAA/VolumetricFog/VolumetricMedia/LumenHwrt from ECS components (default `true`). */
  readonly autoSyncEcsFeatures?: boolean | undefined;
  /** Optional declarative auto-wiring for native Hardware Ray-Traced Lumen GI & Reflections. */
  readonly lumenHwrt?: EcsLumenAutowireConfig | undefined;
  /** Unified Global Illumination configuration (`StandardProfile.gi`). Takes precedence over `lumenHwrt`. */
  readonly gi?: StandardGiProfile | undefined;
  /** Optional canvas swapchain binding for direct presentation on `renderWorld()`. */
  readonly canvasBinding?: KernelRenderCanvasBinding | undefined;
}

export interface KernelRenderHostAttachOptions {
  readonly namespace?: string | undefined;
  readonly resolveSkin?: EcsSceneSourceOptions['resolveSkin'];
  readonly hdrFormat?: GPUTextureFormat | undefined;
  readonly outputFormat?: GPUTextureFormat | undefined;
  readonly autoSyncAssets?: boolean | undefined;
  readonly autoSyncEcsFeatures?: boolean | undefined;
  readonly lumenHwrt?: EcsLumenAutowireConfig | undefined;
  readonly gi?: StandardGiProfile | undefined;
  readonly canvasBinding?: KernelRenderCanvasBinding | undefined;
}

export interface KernelRenderWorldOptions {
  readonly width: number;
  readonly height: number;
  readonly skybox?: KernelStandardSkyboxInput | undefined;
  readonly readbackTicketId?: number | undefined;
  readonly hdrReadbackTicketId?: number | undefined;
  readonly ldrReadbackTicketId?: number | undefined;
  readonly outputTextureId?: TextureOrTempId | undefined;
  readonly outputTextureFormats?: readonly GPUTextureFormat[] | undefined;
  readonly outputColorLayer?: number | undefined;
  readonly excludedEntities?: ReadonlySet<import('@forgeax/engine-ecs').EntityHandle> | undefined;
  readonly cameraEntity?: import('@forgeax/engine-ecs').EntityHandle | undefined;
  readonly snapshotCopies?:
    | import('@forgeax/engine-render-kernel').KernelStandardFrameInput['snapshotCopies']
    | undefined;
  readonly extraReadbacks?:
    | import('@forgeax/engine-render-kernel').KernelStandardFrameInput['extraReadbacks']
    | undefined;
  readonly userData?: unknown;
  readonly deviceGeneration?: number | undefined;
  readonly deltaSeconds?: number | undefined;
  readonly elapsedSeconds?: number | undefined;
  /** Name of the display view, as the water system names views. Defaults to `main`. */
  readonly viewIdentity?: string | undefined;
  /** Shared by the display and offscreen views submitted for one renderer frame. */
  readonly frameId?: number | undefined;
  readonly lightFunctionCameraPositions?:
    | readonly (readonly [number, number, number])[]
    | undefined;
  readonly displayCameraViews?: readonly KernelDisplayCameraView[] | undefined;
  readonly renderPath?: 'auto' | 'forward' | 'deferred' | undefined;
  readonly mrtGBuffer?: boolean | undefined;
  readonly gbufferNormalMode?: 'view' | 'view-packed' | 'world' | undefined;
  /** Optional scene-domain render scale in `[0.5, 1.0]` (defaults to active TSR render scale or `1.0`). */
  readonly renderScale?: number | undefined;
  /** Effective display output gamut for the tonemap/output pass (default `'srgb'`). */
  readonly outputColorSpace?: 'srgb' | 'display-p3' | undefined;
  /** When true, routes LensFlare optical glare consumer through `standard-output-v1` portable contract. */
  readonly portableOutputContract?: boolean | undefined;
  /** Optional RenderProfile veto for screen-space contact shadows (`false` disables). */
  readonly contactShadows?: boolean | undefined;
  /** Optional extra lights (e.g. from a peer `ThreeSceneSource`) merged with ECS lights. */
  readonly extraLights?:
    | readonly import('@forgeax/engine-render-kernel').KernelStandardLightInput[]
    | undefined;
}

const INV_PI = 1 / Math.PI;

function resolveEffectiveSkylight(
  skylight: KernelStandardSkylightInput | undefined,
  hasEnvCube: boolean,
): KernelStandardSkylightInput | undefined {
  if (skylight === undefined) return undefined;
  const amb = skylight.ambientIrradiance;
  const hasAmb = amb !== undefined && (amb[0] > 0 || amb[1] > 0 || amb[2] > 0);
  if (hasEnvCube) {
    if (!hasAmb) return { skyColor: [0, 0, 0], intensity: 0 };
    const ambRad: [number, number, number] = [amb[0] * INV_PI, amb[1] * INV_PI, amb[2] * INV_PI];
    return { skyColor: ambRad, groundColor: ambRad, intensity: 1.0 };
  }
  if (!hasAmb) return skylight;
  const baseI = skylight.intensity ?? 1;
  if (baseI <= 0) {
    const ambRad: [number, number, number] = [amb[0] * INV_PI, amb[1] * INV_PI, amb[2] * INV_PI];
    return { skyColor: ambRad, groundColor: ambRad, intensity: 1.0 };
  }
  const invBase = INV_PI / baseI;
  const gc = skylight.groundColor ?? skylight.skyColor;
  return {
    ...skylight,
    skyColor: [
      skylight.skyColor[0] + amb[0] * invBase,
      skylight.skyColor[1] + amb[1] * invBase,
      skylight.skyColor[2] + amb[2] * invBase,
    ],
    groundColor: [gc[0] + amb[0] * invBase, gc[1] + amb[1] * invBase, gc[2] + amb[2] * invBase],
  };
}

const FRUSTUM_PLANE_SIGNS: readonly (readonly [number, number])[] = [
  [0, 1],
  [0, -1],
  [1, 1],
  [1, -1],
  [2, 1],
  [2, -1],
];

function extractNormalizedFrustumPlanes(
  vp: ArrayLike<number> | undefined,
  out: Float64Array,
): boolean {
  if (vp === undefined || vp.length < 16) return false;
  for (let p = 0; p < 6; p++) {
    const [row, sign] = FRUSTUM_PLANE_SIGNS[p] as readonly [number, number];
    const a = (vp[3] as number) + sign * (vp[row] as number);
    const b = (vp[7] as number) + sign * (vp[4 + row] as number);
    const c = (vp[11] as number) + sign * (vp[8 + row] as number);
    const d = (vp[15] as number) + sign * (vp[12 + row] as number);
    const len = Math.hypot(a, b, c);
    if (!Number.isFinite(len) || len < 1e-8) return false;
    const inv = 1 / len;
    const base = p * 4;
    out[base] = a * inv;
    out[base + 1] = b * inv;
    out[base + 2] = c * inv;
    out[base + 3] = d * inv;
  }
  return true;
}

function sphereIntersectsPlanes(
  planes: Float64Array,
  cx: number,
  cy: number,
  cz: number,
  radius: number,
): boolean {
  for (let p = 0; p < 24; p += 4) {
    const dist =
      (planes[p] as number) * cx +
      (planes[p + 1] as number) * cy +
      (planes[p + 2] as number) * cz +
      (planes[p + 3] as number);
    if (dist < -radius) return false;
  }
  return true;
}

function punctualLightIntersectsFrustum(
  l: import('@forgeax/engine-render-kernel').KernelStandardLightInput,
  planes: Float64Array,
): boolean {
  if (l.castShadow === true || (l.kind !== 'point' && l.kind !== 'spot')) return true;
  const pos = l.position;
  const range = l.range;
  if (pos === undefined || range === undefined || !(range > 0 && range < 1e7)) return true;
  let cx = pos[0];
  let cy = pos[1];
  let cz = pos[2];
  const ha = l.sourceHalfAxis;
  const ext = (l.sourceRadius ?? 0) + (ha === undefined ? 0 : Math.hypot(ha[0], ha[1], ha[2]));
  let radius = range + ext;
  if (l.kind === 'spot' && ext === 0 && l.direction !== undefined && (l.outerConeCos ?? 0) > 0.71) {
    const [dx, dy, dz] = l.direction;
    const dLen = Math.hypot(dx, dy, dz);
    if (dLen > 1e-6) {
      const s = range / (2 * Math.min(1, l.outerConeCos as number));
      cx += (dx / dLen) * s;
      cy += (dy / dLen) * s;
      cz += (dz / dLen) * s;
      radius = s;
    }
  }
  return sphereIntersectsPlanes(planes, cx, cy, cz, radius);
}

function cullFinitePunctualLightsByFrustum(
  lights: readonly import('@forgeax/engine-render-kernel').KernelStandardLightInput[],
  viewProj: ArrayLike<number> | undefined,
  planesScratch: Float64Array,
): readonly import('@forgeax/engine-render-kernel').KernelStandardLightInput[] {
  if (lights.length <= 8 || !extractNormalizedFrustumPlanes(viewProj, planesScratch)) {
    return lights;
  }
  let culled: import('@forgeax/engine-render-kernel').KernelStandardLightInput[] | undefined;
  for (let i = 0; i < lights.length; i++) {
    const l = lights[i] as import('@forgeax/engine-render-kernel').KernelStandardLightInput;
    const keep = punctualLightIntersectsFrustum(l, planesScratch);
    if (!keep && culled === undefined) {
      culled = lights.slice(0, i);
    } else if (keep && culled !== undefined) {
      culled.push(l);
    }
  }
  return culled ?? lights;
}

function mergeExcludedEntities(
  a: ReadonlySet<import('@forgeax/engine-ecs').EntityHandle> | undefined,
  b: ReadonlySet<import('@forgeax/engine-ecs').EntityHandle> | undefined,
): ReadonlySet<import('@forgeax/engine-ecs').EntityHandle> | undefined {
  if (b === undefined || b.size === 0) return a;
  if (a === undefined || a.size === 0) return b;
  const combined = new Set(a);
  for (const e of b) combined.add(e);
  return combined;
}

/** How the water Scene plugin names a water body entity in fluid plans. */
const SCENE_BODY_PREFIX = 'scene-entity:';

export class KernelRenderHost {
  readonly renderer: KernelStandardSceneRenderer;
  readonly ecsSource: EcsSceneSource;
  private readonly assets: KernelAssetApi & KernelOwnedAssetApi;
  private readonly lightFunctionAtlas: KernelLightFunctionAtlas;
  private readonly lightModifiers: KernelLightModifiers | undefined;
  private readonly displayCameraViews: KernelDisplayCameraViews;
  private readonly hdrFormat: GPUTextureFormat;
  private readonly outputFormat: GPUTextureFormat;
  private readonly ownsRenderer: boolean;
  private readonly autoSyncEcsFeatures: boolean;
  private readonly autowireSync: EcsAutowireSync;
  private readonly autowireAdapter: EcsAutowireHostAdapter;
  private readonly envSync: EcsEnvSync;
  private readonly reflectionSync = new EcsReflectionSync();
  private readonly reflectionAdapter: ReflectionHostAdapter;
  private readonly subsystemsSync = new EcsSubsystemsSync();
  private readonly subsystemsAdapter: SubsystemsHostAdapter;
  private readonly editorAssistanceSync = new EcsEditorAssistanceSync();
  private readonly editorAssistanceAdapter: EditorAssistanceHostAdapter;
  private readonly cameraPostEffectsSync = new EcsCameraPostEffectsSync();
  private readonly cameraPostEffectsAdapter: CameraPostEffectsHostAdapter;
  private readonly motionBlurSync = new EcsMotionBlurSync();
  private readonly viewportOutput: KernelViewportOutputController;
  private canvasBinding: KernelRenderCanvasBinding | undefined;
  private canvasSurfaceId: SurfaceId | undefined;
  private readonly adaptedFeatures = new Map<string, AdaptedRenderFeatureRuntime>();
  private fallbackShaderRegistry: unknown;
  private featureErrorListener: ((error: unknown) => void) | undefined;
  private readonly ownedFeatureDisposers = new Map<string, () => void>();
  private historyPool: TemporalHistoryPool | undefined;
  private debugDrawHandle: DebugDrawKernelFeatureHandle | undefined;
  private gtaoHandle: GtaoKernelFeatureHandle | undefined;
  private taaHandle: TaaKernelFeatureHandle | undefined;
  private ssrHandle: SsrKernelFeatureHandle | undefined;
  private atmosphereHandle: AtmosphereSkyKernelFeatureHandle | undefined;
  private profileOptIns: KernelRenderHostProfileOptIns = {};
  private tsrHandle: TsrKernelFeatureHandle | undefined;
  private readonly waterOceanSync = new EcsWaterOceanSync();
  private readonly waterOceanAdapter: WaterOceanSyncHostAdapter = {
    enableWaterOceanFft: (name) => this.enableWaterOceanFft(name),
    setFeatureEnabled: (name, enabled) => this.setFeatureEnabled(name, enabled),
    waterOceanNoise: (world, guid) => {
      const owner = (world as { readonly assets?: Parameters<typeof runtimeAssetReference>[0] })
        .assets;
      const handle = owner === undefined ? undefined : runtimeAssetReference(owner, guid);
      return handle === undefined
        ? undefined
        : this.ecsSource.resolveTextureAssetId(world, this.renderer, handle);
    },
    readbackTicket: (ticketId) => this.readbackTicket(ticketId),
  };
  private readonly waterInfoSync = new EcsWaterInfoSync();
  private readonly waterInfoAdapter: WaterInfoSyncHostAdapter = {
    enableWaterInfo: () => this.enableWaterInfo(),
    setFeatureEnabled: (name, enabled) => this.setFeatureEnabled(name, enabled),
  };
  private readonly waterFluidSync = new EcsWaterFluidSync();
  private readonly waterFluidAdapter: WaterFluidSyncHostAdapter = {
    enableWaterFluid: () => this.enableWaterFluid(),
    waterFluidBed: (bodyGuid) =>
      bodyGuid.startsWith(SCENE_BODY_PREFIX)
        ? this.ecsSource.waterFluidBed(
            this.renderer,
            Number(bodyGuid.slice(SCENE_BODY_PREFIX.length)),
          )
        : undefined,
    readbackTicket: (ticketId) => this.readbackTicket(ticketId),
    setFeatureEnabled: (name, enabled) => this.setFeatureEnabled(name, enabled),
  };
  private autoExposureHandle: AutoExposureKernelFeatureHandle | undefined;
  private terrainReceiptOwner: ReturnType<typeof createTerrainReceiptOwner> | undefined;
  private cachedColorLut:
    | {
        readonly handle: number;
        readonly dataRef: Uint8Array;
        readonly size: number;
        readonly textureId: TextureId;
      }
    | undefined;
  private lastCameraPosition: readonly [number, number, number] = [0, 0, 0];
  private requiresGBuffer = false;
  private frameNumber = 0;
  private frameBatchDepth = 0;
  private lumenActive = false;
  private readonly giController = new KernelGiController();
  private readonly giAdapter: KernelGiHostAdapter;
  private readonly frustumPlanesScratch = new Float64Array(24);

  private constructor(
    renderer: KernelStandardSceneRenderer,
    ecsSource: EcsSceneSource,
    assets: KernelAssetApi & KernelOwnedAssetApi,
    hdrFormat: GPUTextureFormat,
    outputFormat: GPUTextureFormat,
    ownsRenderer: boolean,
    autoSyncEcsFeatures: boolean,
    lumenHwrt: EcsLumenAutowireConfig | undefined,
    gi: StandardGiProfile | undefined,
    canvasBinding: KernelRenderCanvasBinding | undefined,
  ) {
    this.renderer = renderer;
    this.displayCameraViews = new KernelDisplayCameraViews(renderer);
    this.ecsSource = ecsSource;
    // Water bodies are named by the fluid plans as `scene-entity:<entity>`.
    ecsSource.setWaterFluidFields((body) => this.waterFluidField(body));
    ecsSource.setWaterOceanField((name) => this.waterOceanSync.published(name));
    ecsSource.setWaterZoneBed((zoneGuid) => this.waterInfoSync.bed(zoneGuid));
    this.assets = assets;
    this.lightFunctionAtlas = new KernelLightFunctionAtlas(assets, renderer);
    this.lightModifiers =
      assets.sceneLightFunctions === undefined
        ? undefined
        : new KernelLightModifiers(assets.sceneLightFunctions);
    this.hdrFormat = hdrFormat;
    this.outputFormat = outputFormat;
    this.ownsRenderer = ownsRenderer;
    this.autoSyncEcsFeatures = autoSyncEcsFeatures;
    this.autowireSync = new EcsAutowireSync();
    const hostSelf = this;
    this.autowireAdapter = {
      get outputFormat() {
        return hostSelf.canvasBinding?.outputFormat ?? hostSelf.outputFormat;
      },
      enableAtmosphereSky: (opts) => this.enableAtmosphereSky(opts),
      enableGtao: (opts) => this.enableGtao(opts),
      enableSsr: (opts) => this.enableSsr(opts),
      enableTaa: (opts) => this.enableTaa(opts),
      enableSmaa: (opts) => this.enableSmaa(opts),
      enableVolumetricFog: (opts) => this.enableVolumetricFog(opts),
      enableBoundedVolumetricMedia: (opts) => this.enableBoundedVolumetricMedia(opts),
      resolveVolumeTextureId: (world, handle) =>
        this.ecsSource.resolveMaterialTextureId(
          world,
          this.renderer,
          { texture: handle as AssetHandle<'texture'> },
          handle,
        ),
      enableLumenHwrt: (opts) => this.enableLumenHwrt(opts),
      setFeatureEnabled: (name, enabled) => this.setFeatureEnabled(name, enabled),
    };
    this.envSync = new EcsEnvSync(hdrFormat);
    this.reflectionAdapter = {
      hdrFormat,
      enablePlanarReflection: (opts) => this.enablePlanarReflection(opts),
      setFeatureEnabled: (name, enabled) => this.setFeatureEnabled(name, enabled),
      renderCaptureView: (cap) =>
        this.renderer.renderCompositeFrame({
          width: cap.width,
          height: cap.height,
          camera: cap.camera,
          lights:
            this.frameBatchDepth > 0
              ? cap.lights
              : cullFinitePunctualLightsByFrustum(
                  cap.lights,
                  cap.camera.viewProj,
                  this.frustumPlanesScratch,
                ),
          ...(cap.skylight === undefined ? {} : { skylight: cap.skylight }),
          ...(cap.fog === undefined ? {} : { fog: cap.fog }),
          ...(cap.skybox === undefined ? {} : { skybox: cap.skybox }),
          ...cap.envBinding,
          ...(cap.outputTextureId === undefined ? {} : { outputTextureId: cap.outputTextureId }),
          ...(cap.outputTextureFormats === undefined
            ? {}
            : { outputTextureFormats: cap.outputTextureFormats }),
          ...(cap.postMipGenTextureIds === undefined
            ? {}
            : { postMipGenTextureIds: cap.postMipGenTextureIds }),
          ...(cap.readbackTicketId === undefined ? {} : { readbackTicketId: cap.readbackTicketId }),
          mrtGBuffer: false,
          deltaSeconds: cap.deltaSeconds,
          elapsedSeconds: cap.elapsedSeconds,
        }),
      readbackTicket: (ticketId) => this.readbackTicket(ticketId),
    };
    this.subsystemsAdapter = {
      get outputFormat() {
        return hostSelf.canvasBinding?.outputFormat ?? hostSelf.outputFormat;
      },
      enableWaterAdvanced: (opts) => this.enableWaterAdvanced(opts),
      waterBodyWaves: (entity) => this.ecsSource.waterBodyWaves(entity),
      enableCloudLayer: () => this.enableCloudLayer(),
      resolveCloudTexture: (world, handle) => this.resolveCloudTexture(world, handle),
      enableSubsurfaceScatter: (opts) => this.enableSubsurfaceScatter(opts),
      enableOit: (opts) => this.enableOit(opts),
      enableStereoComposite: (opts) => this.enableStereoComposite(opts),
      enablePcssContactShadow: (opts) => this.enablePcssContactShadow(opts),
      enableLightShafts: (opts) => this.enableLightShafts(opts),
      setFeatureEnabled: (name, enabled) => this.setFeatureEnabled(name, enabled),
      renderLeftEyeCapture: (cap) =>
        this.renderer.renderCompositeFrame({
          width: cap.width,
          height: cap.height,
          camera: cap.camera,
          lights: cap.lights,
          ...(cap.skylight === undefined ? {} : { skylight: cap.skylight }),
          ...(cap.fog === undefined ? {} : { fog: cap.fog }),
          ...(cap.skybox === undefined ? {} : { skybox: cap.skybox }),
          ...cap.envBinding,
          outputTextureId: cap.outputTextureId,
          mrtGBuffer: false,
          deltaSeconds: cap.deltaSeconds,
          elapsedSeconds: cap.elapsedSeconds,
        }),
    };
    this.editorAssistanceAdapter = {
      enableEditorAssistance: (opts) => this.enableEditorAssistance(opts),
      setFeatureEnabled: (name, enabled) => this.setFeatureEnabled(name, enabled),
    };
    this.cameraPostEffectsAdapter = {
      hdrFormat,
      registerFeature: (feature) => this.renderer.registerFeature(feature),
      unregisterFeature: (name) => this.renderer.unregisterFeature(name),
    };
    this.viewportOutput = new KernelViewportOutputController(hdrFormat);
    this.canvasBinding = canvasBinding;
    this.giAdapter = {
      kernel: renderer.kernel,
      installLumenFeature: (opts) =>
        this.registerOwnedFeature(
          createLumenHwrtKernelFeature(this.assets, {
            hdrFormat: this.hdrFormat,
            historyPool: this.ensureHistoryPool(),
            ...opts,
          }),
          true,
        ),
      setFeatureEnabled: (name, enabled) => this.renderer.setFeatureEnabled(name, enabled),
      inspectGraph: () => this.renderer.inspectGraph(),
    };
    const initialGi = gi ?? standardGiFromLumenConfig(lumenHwrt);
    if (initialGi !== undefined) {
      this.setGiConfig(initialGi);
    }
  }

  static create(
    kernel: RenderKernelExecutionTarget,
    options: KernelRenderHostOptions = {},
  ): Result<KernelRenderHost, KernelError> {
    const assets = kernel.assets as (KernelAssetApi & KernelOwnedAssetApi) | undefined;
    assets?.sceneLightFunctions?.setProjectionSource(
      `${LIGHT_FUNCTION_PROJECTION_WGSL}\n${LIGHT_MODIFIER_PROJECTION_WGSL}`,
    );
    const rendererRes = KernelStandardSceneRenderer.create(kernel, {
      ...options,
      defaultAmbientColor: options.defaultAmbientColor ?? [0, 0, 0],
    });
    if (!rendererRes.ok) return rendererRes;
    if (assets === undefined) {
      rendererRes.value.dispose();
      return kernelErr(
        'kernel-capability-unsupported',
        'KernelRenderHost.create',
        'RenderKernelExecutionTarget with assets API',
        'missing kernel.assets',
      );
    }
    const ecsSourceRes = EcsSceneSource.create(rendererRes.value, {
      namespace: options.sceneSourceNamespace ?? 'ecs',
      resolveSkin: options.resolveSkin,
      autoSyncAssets: options.autoSyncAssets,
    });
    if (!ecsSourceRes.ok) {
      rendererRes.value.dispose();
      return ecsSourceRes;
    }
    const hdrFormat: GPUTextureFormat =
      options.hdrFormat ?? (rendererRes.value.supportsScene4Bgl ? 'rgba16float' : 'rgba8unorm');
    const outputFormat: GPUTextureFormat =
      options.canvasBinding?.outputFormat ?? options.outputFormat ?? 'rgba8unorm';
    return ok(
      new KernelRenderHost(
        rendererRes.value,
        ecsSourceRes.value,
        assets,
        hdrFormat,
        outputFormat,
        true,
        options.autoSyncEcsFeatures !== false,
        options.lumenHwrt,
        options.gi,
        options.canvasBinding,
      ),
    );
  }

  /**
   * Attaches a Native ECS host onto an existing shared `KernelStandardSceneRenderer`
   * (e.g. owned by `WebGPURenderer` or a composite `App`). Disposing the host cleans up
   * only this ECS partition and its adapted features without disposing the shared renderer.
   */
  static fromRenderer(
    renderer: KernelStandardSceneRenderer,
    options: KernelRenderHostAttachOptions = {},
  ): Result<KernelRenderHost, KernelError> {
    const assets = renderer.kernel.assets as (KernelAssetApi & KernelOwnedAssetApi) | undefined;
    if (assets === undefined) {
      return kernelErr(
        'kernel-capability-unsupported',
        'KernelRenderHost.fromRenderer',
        'RenderKernelExecutionTarget with assets API',
        'missing kernel.assets',
      );
    }
    const ecsSourceRes = EcsSceneSource.create(renderer, {
      namespace: options.namespace ?? 'ecs',
      resolveSkin: options.resolveSkin,
      autoSyncAssets: options.autoSyncAssets,
    });
    if (!ecsSourceRes.ok) return ecsSourceRes;
    const hdrFormat: GPUTextureFormat =
      options.hdrFormat ?? (renderer.supportsScene4Bgl ? 'rgba16float' : 'rgba8unorm');
    const outputFormat: GPUTextureFormat =
      options.canvasBinding?.outputFormat ?? options.outputFormat ?? 'rgba8unorm';
    return ok(
      new KernelRenderHost(
        renderer,
        ecsSourceRes.value,
        assets,
        hdrFormat,
        outputFormat,
        false,
        options.autoSyncEcsFeatures !== false,
        options.lumenHwrt,
        options.gi,
        options.canvasBinding,
      ),
    );
  }

  attachCanvas(binding: KernelRenderCanvasBinding): void {
    this.canvasBinding = binding;
  }

  detachCanvas(): void {
    this.canvasBinding = undefined;
    this.canvasSurfaceId = undefined;
  }

  private acquireCanvasSurfaceId(width: number, height: number): SurfaceId | undefined {
    const binding = this.canvasBinding;
    if (binding === undefined) return undefined;
    const texRes = binding.getCurrentTexture();
    if (!texRes.ok) return undefined;
    const viewRes = binding.createTextureView(texRes.value, {});
    if (!viewRes.ok) return undefined;
    const assetsWithSurface = this.assets as KernelAssetApi & {
      registerExternalSurface?(
        tex: Texture,
        view: TextureView,
        w: number,
        h: number,
        format: GPUTextureFormat,
      ): SurfaceId;
      updateExternalSurface?(
        id: SurfaceId,
        tex: Texture,
        view: TextureView,
        w: number,
        h: number,
        format: GPUTextureFormat,
      ): void;
    };
    if (
      this.canvasSurfaceId !== undefined &&
      assetsWithSurface.updateExternalSurface !== undefined
    ) {
      assetsWithSurface.updateExternalSurface(
        this.canvasSurfaceId,
        texRes.value,
        viewRes.value,
        width,
        height,
        binding.outputFormat,
      );
      return this.canvasSurfaceId;
    }
    if (assetsWithSurface.registerExternalSurface !== undefined) {
      this.canvasSurfaceId = assetsWithSurface.registerExternalSurface(
        texRes.value,
        viewRes.value,
        width,
        height,
        binding.outputFormat,
      );
      return this.canvasSurfaceId;
    }
    return undefined;
  }

  registerMesh(input: KernelStandardMeshInput) {
    return this.ecsSource.registerMesh(input);
  }

  registerTexture(input: KernelStandardTextureInput) {
    return this.ecsSource.registerTexture(input);
  }

  registerMaterial(input: KernelStandardMaterialInput) {
    return this.ecsSource.registerMaterial(input);
  }

  registerCustomShader(
    key: KernelResourceKey,
    code: string,
    options?: KernelStandardCustomShaderOptions,
  ) {
    return this.ecsSource.registerCustomShader(key, code, options);
  }

  setRenderTargetTextureResolver(
    resolver: ((target: object) => KernelResourceKey | undefined) | undefined,
  ): void {
    this.ecsSource.setRenderTargetTextureResolver(resolver);
  }

  private readonly publishedVideoFrames = new Map<number, unknown>();
  private readonly publishedVideoWorldRegistered = new WeakSet<object>();

  syncPublishedVideoFrames(
    world: World,
    frames: readonly { readonly clip: number; readonly frame: unknown }[],
  ): void {
    if (!this.publishedVideoWorldRegistered.has(world)) {
      this.publishedVideoWorldRegistered.add(world);
      world.insertResource(VIDEO_SOURCE_PROVIDER_KEY, {
        getSource: (_entity, clip) => this.publishedVideoFrames.get(Number(clip)) as never,
      });
    }
    for (const row of frames) {
      const prev = this.publishedVideoFrames.get(row.clip);
      if (prev !== undefined && prev !== row.frame) {
        (prev as { close?: () => void }).close?.();
      }
      this.publishedVideoFrames.set(row.clip, row.frame);
    }
  }

  clearPublishedVideoFrames(): void {
    for (const prev of this.publishedVideoFrames.values()) {
      (prev as { close?: () => void }).close?.();
    }
    this.publishedVideoFrames.clear();
  }

  syncPublishedEntityExtras(
    world: World,
    entity: EntityHandle,
    extras: {
      readonly tilemap?: Record<string, unknown> | undefined;
      readonly instances?: { readonly transforms: Float32Array } | undefined;
      readonly morph?: { readonly weights: Float32Array } | undefined;
      readonly skin?: { readonly skeleton: unknown; readonly joints: Uint32Array } | undefined;
    },
  ): void {
    if (extras.tilemap !== undefined) {
      if (world.hasComponent(entity, Tilemap)) world.set(entity, Tilemap, extras.tilemap as never);
      else world.addComponent(entity, { component: Tilemap, data: extras.tilemap as never });
    }
    if (extras.instances !== undefined) {
      const data = { transforms: extras.instances.transforms };
      if (world.hasComponent(entity, Instances)) world.set(entity, Instances, data as never);
      else world.addComponent(entity, { component: Instances, data: data as never });
    }
    if (extras.morph !== undefined) {
      const data = { weights: extras.morph.weights };
      if (world.hasComponent(entity, MorphWeights)) world.set(entity, MorphWeights, data as never);
      else world.addComponent(entity, { component: MorphWeights, data: data as never });
    }
    if (extras.skin !== undefined) {
      const data = { skeleton: extras.skin.skeleton, joints: extras.skin.joints };
      if (world.hasComponent(entity, Skin)) world.set(entity, Skin, data as never);
      else world.addComponent(entity, { component: Skin, data: data as never });
    }
  }

  setFallbackShaderRegistry(registry: ShaderSourceProviderLike | undefined): void {
    this.fallbackShaderRegistry = registry;
    this.ecsSource.setFallbackShaderRegistry(registry);
  }

  setFeatureErrorListener(listener: ((error: unknown) => void) | undefined): void {
    this.featureErrorListener = listener;
  }

  /** Structured Global Illumination status (`LumenHwrt` or `'off'`). */
  getGiDiagnostics(): GiDiagnostics {
    return this.giController.getDiagnostics(this.giAdapter);
  }

  /**
   * Configures or toggles Global Illumination (`LumenHwrt` vs `'off'`) on the same scene.
   * Performs an explicit HWRT + scene-TLAS capability check before mounting shaders;
   * unsupported backends fall back honestly to `effectiveMode: 'off'`.
   */
  setGiConfig(
    gi: StandardGiProfile | undefined,
  ): Result<LumenHwrtKernelFeatureHandle | undefined, KernelError> {
    const res = this.giController.applyConfig(gi, this.giAdapter);
    this.lumenActive = this.giController.isActive;
    if (this.giController.currentHandle !== undefined) {
      this.autowireSync.attachLumenHandle(this.giController.currentHandle, this.lumenActive);
    } else if (gi === undefined || gi.mode === 'off') {
      this.autowireSync.setLumenConfig(false);
    }
    return res;
  }

  /** Built-in water, cloud, and GI features first, then features adapted onto the host. */
  getFeatureDiagnostics(): readonly RenderFeatureDiagnostics[] & { readonly gi: GiDiagnostics } {
    const fluid = this.inspectWaterFluid();
    const ocean = this.inspectWaterOcean();
    const info = this.inspectWaterInfo();
    const cloud = this.getSubsystemsStatus().volumetricCloud;
    const gi = this.getGiDiagnostics();
    const out: RenderFeatureDiagnostics[] = [
      {
        identity: WATER_FLUID_FEATURE_IDENTITY,
        order: 0,
        status: fluid.active ? 'active' : fluid.issues.length > 0 ? 'failed' : 'disabled',
        latestError: undefined,
        inspection: fluid,
      },
      {
        identity: WATER_OCEAN_FEATURE_IDENTITY,
        order: 1,
        status: ocean.active ? 'active' : ocean.issues.length > 0 ? 'failed' : 'disabled',
        latestError: undefined,
        inspection: ocean,
      },
      {
        identity: WATER_INFO_FEATURE_IDENTITY,
        order: 2,
        status: info.active
          ? 'active'
          : info.issues.some((issue) => issue.kind !== 'source-retry')
            ? 'failed'
            : 'disabled',
        latestError: undefined,
        inspection: info,
      },
      {
        // The layer's medium, trace facts and, when it cannot render, the reason.
        identity: CLOUD_KERNEL_FEATURE,
        order: 3,
        status: cloud.active ? 'active' : cloud.issue !== undefined ? 'failed' : 'disabled',
        latestError: undefined,
        inspection: cloud,
      },
      {
        identity: LUMEN_HWRT_FEATURE_IDENTITY,
        order: 4,
        status: gi.active
          ? 'active'
          : gi.fallbackReason === 'feature-init-failed'
            ? 'failed'
            : 'disabled',
        latestError: undefined,
        inspection: gi,
      },
    ];
    let order = out.length;
    for (const adapted of this.adaptedFeatures.values()) {
      out.push(adapted.getDiagnostics(order++));
    }
    Object.defineProperty(out, 'gi', {
      value: gi,
      enumerable: false,
      configurable: false,
      writable: false,
    });
    return Object.freeze(out) as readonly RenderFeatureDiagnostics[] & {
      readonly gi: GiDiagnostics;
    };
  }

  createOwnedTexture(
    desc: Omit<Parameters<KernelOwnedAssetApi['createTexture']>[0], 'format'> & {
      readonly format: TextureFormatCode | GPUTextureFormat;
    },
  ): ReturnType<KernelOwnedAssetApi['createTexture']> {
    const format: TextureFormatCode =
      typeof desc.format === 'number'
        ? desc.format
        : (GPU_TO_KERNEL_TEXTURE_FORMAT[desc.format] ?? TEXTURE_FORMAT_RGBA8_UNORM);
    return this.assets.createTexture({ ...desc, format });
  }

  destroyOwnedTexture(id: TextureId): boolean {
    return this.assets.destroyTexture(id).ok;
  }

  registerExternalTexture(key: KernelResourceKey, textureId: TextureId): void {
    this.renderer.registerExternalTexture(key, textureId);
  }

  unregisterExternalTexture(key: KernelResourceKey): boolean {
    return this.renderer.unregisterExternalTexture(key);
  }

  setSkinPalette(skinKey: KernelResourceKey, matrices: Float32Array, jointCount?: number): number {
    return this.ecsSource.setSkinPalette(skinKey, matrices, jointCount);
  }

  setSkinJoints(slotOffset: number, jointMatrices: Float32Array) {
    return this.renderer.setSkinJoints(slotOffset, jointMatrices);
  }

  setExternalTextureResolver(resolver: KernelExternalTextureResolver | undefined): void {
    this.ecsSource.setExternalTextureResolver(resolver);
  }

  setUiOverlayRgba(width: number, height: number, rgbaBytes: Uint8Array) {
    return this.renderer.setUiOverlayRgba(width, height, rgbaBytes);
  }

  clearUiOverlay(): void {
    this.renderer.clearUiOverlay();
  }

  setDebugLines(vertices: Float32Array | null) {
    return this.renderer.setDebugLines(vertices);
  }

  clearDebugLines(): void {
    this.renderer.clearDebugLines();
  }

  /** Installs a native `KernelRenderFeature` directly onto the compiled `KernelRenderGraph`. */
  installKernelFeature(
    feature: KernelRenderFeature<KernelStandardPipelineFrame>,
  ): Result<void, KernelError> {
    return this.renderer.registerFeature(feature);
  }

  private ensureHistoryPool(): TemporalHistoryPool {
    if (this.historyPool === undefined) {
      this.historyPool = new TemporalHistoryPool(this.assets);
    }
    return this.historyPool;
  }

  private registerOwnedFeature<
    T extends {
      readonly feature: KernelRenderFeature<KernelStandardPipelineFrame>;
      dispose(): void;
    },
  >(created: Result<T, KernelError>, needsGBuffer = false): Result<T, KernelError> {
    if (!created.ok) return created;
    const handle = created.value;
    const reg = this.renderer.registerFeature(handle.feature);
    if (!reg.ok) {
      handle.dispose();
      return reg;
    }
    this.ownedFeatureDisposers.set(handle.feature.name, () => handle.dispose());
    if (needsGBuffer) this.requiresGBuffer = true;
    return created;
  }

  /**
   * Binds an overlay line batch source directly onto a shared overlay line feature on
   * `KernelRenderGraph`.
   */
  bindOverlayLineSource(
    source: DebugDrawBatchSource | null,
    options?: Omit<DebugDrawKernelFeatureOptions, 'source'>,
  ): Result<DebugDrawKernelFeatureHandle | undefined, KernelError> {
    if (this.debugDrawHandle !== undefined) {
      this.debugDrawHandle.bindSource(source);
      return ok(this.debugDrawHandle);
    }
    if (source === null) return ok(undefined);
    const created = this.registerOwnedFeature(
      createDebugDrawKernelFeature(this.assets, {
        hdrFormat: this.hdrFormat,
        ...options,
        source,
      }),
    );
    if (!created.ok) return created;
    this.debugDrawHandle = created.value;
    return created;
  }

  enableVfx(options?: VfxKernelFeatureOptions): Result<VfxKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createVfxKernelFeature(this.assets, { hdrFormat: this.hdrFormat, ...options }),
    );
  }

  /** Applies opt-in precision and quality overrides from `RenderProfile`. */
  setProfileOptIns(optIns: KernelRenderHostProfileOptIns): void {
    const effectiveF16 = optIns.shaderFloat16 === true && this.renderer.supportsShaderF16;
    const normalized: KernelRenderHostProfileOptIns = {
      ...optIns,
      shaderFloat16: effectiveF16,
    };
    this.profileOptIns = normalized;
    this.renderer.setShaderFloat16(effectiveF16);
    this.autowireSync.setProfileOptIns(normalized, this.autowireAdapter);
    if (this.taaHandle !== undefined) {
      this.taaHandle.setFastMode?.(normalized.tsrFastMode === true);
      this.taaHandle.setShaderFloat16?.(effectiveF16);
    }
    if (this.atmosphereHandle !== undefined && typeof this.atmosphereHandle.update === 'function') {
      this.atmosphereHandle.update({
        aerialPerspectiveQuality: normalized.atmosphere?.aerialPerspectiveQuality,
        skyViewVariableSteps: normalized.atmosphere?.skyViewVariableSteps,
        skyViewPositionQuantizationM: normalized.atmosphere?.skyViewPositionQuantizationM,
        shaderFloat16: effectiveF16,
      });
    }
    if (this.gtaoHandle !== undefined && normalized.gtaoResolutionScale !== undefined) {
      if (this.gtaoHandle.setScale?.(normalized.gtaoResolutionScale) === true) {
        const entry = this.renderer
          .listFeatures()
          .find((f) => f.name === this.gtaoHandle?.feature.name);
        if (entry !== undefined) {
          this.renderer.setFeatureEnabled(entry.name, entry.enabled);
        }
      }
    }
    if (this.ssrHandle !== undefined && normalized.ssrResolutionScale !== undefined) {
      if (this.ssrHandle.setScale?.(normalized.ssrResolutionScale) === true) {
        const entry = this.renderer
          .listFeatures()
          .find((f) => f.name === this.ssrHandle?.feature.name);
        if (entry !== undefined) {
          this.renderer.setFeatureEnabled(entry.name, entry.enabled);
        }
      }
    }
  }

  enableAtmosphereSky(
    options?: AtmosphereSkyKernelFeatureOptions,
  ): Result<AtmosphereSkyKernelFeatureHandle, KernelError> {
    const effectiveF16 =
      (options?.shaderFloat16 ?? this.profileOptIns.shaderFloat16) === true &&
      this.renderer.supportsShaderF16;
    const res = this.registerOwnedFeature(
      createAtmosphereSkyKernelFeature(this.assets, {
        hdrFormat: this.hdrFormat,
        aerialPerspectiveQuality: this.profileOptIns.atmosphere?.aerialPerspectiveQuality,
        skyViewVariableSteps: this.profileOptIns.atmosphere?.skyViewVariableSteps,
        skyViewPositionQuantizationM: this.profileOptIns.atmosphere?.skyViewPositionQuantizationM,
        ...options,
        shaderFloat16: effectiveF16,
      }),
    );
    if (res.ok) this.atmosphereHandle = res.value;
    return res;
  }

  enableSsr(options?: SsrKernelFeatureOptions): Result<SsrKernelFeatureHandle, KernelError> {
    const res = this.registerOwnedFeature(
      createSsrKernelFeature(this.assets, {
        hdrFormat: this.hdrFormat,
        scale: this.profileOptIns.ssrResolutionScale,
        ...options,
      }),
      true,
    );
    if (res.ok) this.ssrHandle = res.value;
    return res;
  }

  enablePlanarReflection(
    options?: PlanarReflectionKernelFeatureOptions,
  ): Result<PlanarReflectionKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createPlanarReflectionKernelFeature(this.assets, { hdrFormat: this.hdrFormat, ...options }),
      true,
    );
  }

  getReflectionStatus(): ReflectionSyncStatus {
    return this.reflectionSync.getStatus();
  }

  enableWaterAdvanced(
    options?: WaterAdvancedKernelFeatureOptions,
  ): Result<WaterAdvancedKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createWaterAdvancedKernelFeature(this.assets, { hdrFormat: this.hdrFormat, ...options }),
    );
  }

  /** Registers the WaterInfo capture passes; they start disabled. */
  enableWaterInfo(): Result<WaterInfoKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(createWaterInfoKernelFeature(this.assets));
  }

  /** Registers the spectral ocean field passes; they start disabled. */
  enableWaterOceanFft(name?: string): Result<WaterOceanFftKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(createWaterOceanFftKernelFeature(this.assets, name));
  }

  /** Registers the water fluid simulation passes; they start disabled. */
  enableWaterFluid(): Result<WaterFluidKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(createWaterFluidKernelFeature(this.assets));
  }

  /** The fluid simulation field a water body entity samples, when one is running. */
  waterFluidField(bodyEntity: number): WaterFluidField | undefined {
    return this.waterFluidSync.field(`${SCENE_BODY_PREFIX}${bodyEntity}`);
  }

  /** Water fluid simulations running for this host's World, and why any is not. */
  /** The World ocean patch's spectral field, once the device holds a transform of it. */
  waterOceanField(): WaterOceanFftOutput | undefined {
    return this.waterOceanSync.output();
  }

  /** The WaterInfo picture of a Zone in the rendered view, once it has been rasterised. */
  waterInfo(zoneGuid: string): WaterInfoPublished | undefined {
    return this.waterInfoSync.published(zoneGuid);
  }

  inspectWaterInfo(): WaterInfoSyncStatus {
    return this.waterInfoSync.status();
  }

  inspectWaterOcean(): WaterOceanSyncStatus {
    return this.waterOceanSync.status();
  }

  inspectWaterFluid(): WaterFluidSyncStatus {
    return this.waterFluidSync.status();
  }

  /** Registers the cloud layer passes and its Beer shadow map passes; both start disabled. */
  enableCloudLayer(): Result<CloudKernelFeatureHandle, KernelError> {
    const created = createCloudKernelFeature(this.assets, {
      hdrFormat: this.hdrFormat,
      historyPool: this.ensureHistoryPool(),
    });
    if (!created.ok) return created;
    const handle = created.value;
    const shadow = this.renderer.registerFeature(handle.shadowFeature);
    if (!shadow.ok) {
      handle.dispose();
      return shadow;
    }
    const main = this.renderer.registerFeature(handle.feature);
    if (!main.ok) {
      this.renderer.unregisterFeature(handle.shadowFeature.name);
      handle.dispose();
      return main;
    }
    this.ownedFeatureDisposers.set(handle.feature.name, () => handle.dispose());
    return created;
  }

  resolveCloudTexture(world: World, handle: AssetHandle<'texture'>): TextureId | undefined {
    return this.ecsSource.resolveTextureAssetId(world, this.renderer, handle);
  }

  enableSubsurfaceScatter(
    options?: SubsurfaceScatterKernelFeatureOptions,
  ): Result<SubsurfaceScatterKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createSubsurfaceScatterKernelFeature(this.assets, { hdrFormat: this.hdrFormat, ...options }),
      true,
    );
  }

  enableOit(
    options?: OitCompositeKernelFeatureOptions,
  ): Result<OitCompositeKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createOitCompositeKernelFeature(this.assets, { hdrFormat: this.hdrFormat, ...options }),
    );
  }

  enableStereoComposite(
    options?: StereoCompositeKernelFeatureOptions,
  ): Result<StereoCompositeKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createStereoCompositeKernelFeature(this.assets, {
        outputFormat: this.canvasBinding?.outputFormat ?? this.outputFormat,
        ...options,
      }),
    );
  }

  enablePcssContactShadow(
    options?: PcssContactShadowKernelFeatureOptions,
  ): Result<PcssContactShadowKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createPcssContactShadowKernelFeature(this.assets, { hdrFormat: this.hdrFormat, ...options }),
    );
  }

  enableLightShafts(
    options?: LightShaftsKernelFeatureOptions,
  ): Result<LightShaftsKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createLightShaftsKernelFeature(this.assets, { hdrFormat: this.hdrFormat, ...options }),
    );
  }

  enableEditorAssistance(
    options?: EditorAssistanceKernelFeatureOptions,
  ): Result<EditorAssistanceKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createEditorAssistanceKernelFeature(this.assets, {
        outputFormat: this.canvasBinding?.outputFormat ?? this.outputFormat,
        ...options,
      }),
    );
  }

  getLastEditorAssistance(): SubmittedEditorAssistanceFrame | undefined {
    return this.editorAssistanceSync.getLastSubmitted();
  }

  setPublishedEditorAssistance(
    source: unknown,
    resolveAsset?: (
      handle: number,
      revision?: number,
    ) => import('@forgeax/engine-types').MeshAsset | undefined,
  ): void {
    this.editorAssistanceSync.setPublishedSource(source as never, resolveAsset);
  }

  getSubsystemsStatus(): SubsystemsSyncStatus {
    return this.subsystemsSync.getStatus();
  }

  enableTaa(options?: TaaKernelFeatureOptions): Result<TaaKernelFeatureHandle, KernelError> {
    const effectiveF16 =
      (options?.shaderFloat16 ?? this.profileOptIns.shaderFloat16) === true &&
      this.renderer.supportsShaderF16;
    const res = this.registerOwnedFeature(
      createTaaKernelFeature(this.assets, {
        hdrFormat: this.hdrFormat,
        historyPool: options?.historyPool ?? this.ensureHistoryPool(),
        fastMode: this.profileOptIns.tsrFastMode === true,
        ...options,
        shaderFloat16: effectiveF16,
      }),
    );
    if (res.ok) this.taaHandle = res.value;
    return res;
  }

  enableSmaa(options?: SmaaKernelFeatureOptions): Result<SmaaKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(createSmaaKernelFeature(this.assets, options));
  }

  enableGtao(options?: GtaoKernelFeatureOptions): Result<GtaoKernelFeatureHandle, KernelError> {
    const res = this.registerOwnedFeature(
      createGtaoKernelFeature(this.assets, {
        hdrFormat: this.hdrFormat,
        historyPool: options?.historyPool ?? this.ensureHistoryPool(),
        scale: this.profileOptIns.gtaoResolutionScale,
        ...options,
      }),
      true,
    );
    if (res.ok) this.gtaoHandle = res.value;
    return res;
  }

  /**
   * Enables native Hardware Ray-Traced Screen-Probe GI & Hit-Lighting Reflections on
   * `KernelRenderGraph` (consumes `kernel-wgpu::SceneAccelerationState` TLAS/instances/triangles).
   */
  enableLumenHwrt(
    options?: Omit<LumenHwrtKernelFeatureOptions, 'historyPool'> & {
      readonly historyPool?: TemporalHistoryPool;
    },
  ): Result<LumenHwrtKernelFeatureHandle, KernelError> {
    const adapter: KernelGiHostAdapter =
      options?.historyPool === undefined
        ? this.giAdapter
        : {
            ...this.giAdapter,
            installLumenFeature: (opts) =>
              this.registerOwnedFeature(
                createLumenHwrtKernelFeature(this.assets, {
                  hdrFormat: this.hdrFormat,
                  historyPool: options.historyPool as TemporalHistoryPool,
                  ...opts,
                }),
                true,
              ),
          };
    const { historyPool: _pool, ...featureOpts } = options ?? {};
    const res = this.giController.enableDirect(featureOpts, adapter);
    this.lumenActive = this.giController.isActive;
    if (res.ok) {
      this.autowireSync.attachLumenHandle(res.value, this.lumenActive);
    }
    return res;
  }

  enableAutoExposure(
    options?: AutoExposureKernelFeatureOptions,
  ): Result<AutoExposureKernelFeatureHandle, KernelError> {
    const res = this.registerOwnedFeature(
      createAutoExposureKernelFeature(this.assets, { hdrFormat: this.hdrFormat, ...options }),
    );
    if (res.ok) {
      this.autoExposureHandle = res.value;
      // When AutoExposure runs after TSR, expose its GPU EyeAdaptationBuffer to TSR so SMCS and
      // Karis weighting operate at display-referred exposure (UE 5.8.1 TSRRejectShading.usf:683).
      this.tsrHandle?.setEyeAdaptationSource(() => this.autoExposureHandle?.getReadStateBuffer());
    }
    return res;
  }

  enableTsr(
    options?: Omit<TsrKernelFeatureOptions, 'historyPool'> & {
      readonly historyPool?: TemporalHistoryPool | undefined;
    },
  ): Result<TsrKernelFeatureHandle, KernelError> {
    const res = this.registerOwnedFeature(
      createTsrKernelFeature(this.assets, {
        hdrFormat: this.hdrFormat,
        historyPool: options?.historyPool ?? this.ensureHistoryPool(),
        ...options,
      }),
    );
    if (!res.ok) return res;
    const opaque = this.renderer.registerFeature(res.value.opaqueFeature);
    if (!opaque.ok) {
      this.uninstallFeature(res.value.feature.name);
      return opaque;
    }
    this.tsrHandle = res.value;
    return res;
  }

  enableVolumetricFog(
    options?: VolumetricFogKernelFeatureOptions,
  ): Result<VolumetricFogKernelFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createVolumetricFogKernelFeature(this.assets, {
        hdrFormat: this.hdrFormat,
        historyPool: options?.historyPool ?? this.ensureHistoryPool(),
        ...options,
      }),
    );
  }

  enableBoundedVolumetricMedia(
    options?: BoundedVolumetricMediaFeatureOptions,
  ): Result<BoundedVolumetricMediaFeatureHandle, KernelError> {
    return this.registerOwnedFeature(
      createBoundedVolumetricMediaFeature(this.assets, { hdrFormat: this.hdrFormat, ...options }),
    );
  }

  /**
   * Adapts and installs a declarative `@forgeax/engine-render` `RenderFeature<FrameData>`
   * so it participates in the same `KernelRenderGraph` ping-pong chain and runs on every backend.
   */
  installRenderFeature<FrameData>(feature: RenderFeature<FrameData>): Result<void, KernelError> {
    if (this.adaptedFeatures.has(feature.identity)) {
      return kernelErr(
        'kernel-handle-invalid',
        'KernelRenderHost.installRenderFeature',
        'unique feature identity',
        `feature '${feature.identity}' is already installed`,
      );
    }
    const adapted = adaptRenderFeatureToKernel(feature, this.assets, this.hdrFormat, {
      outputFormat: this.outputFormat,
      resolveShaderSource: (id) =>
        resolveShaderFromRegistry(this.fallbackShaderRegistry as never, id),
      onError: (errObj: unknown) => this.featureErrorListener?.(errObj),
    });
    const reg = this.renderer.registerFeature(adapted.kernelFeature);
    if (!reg.ok) {
      adapted.dispose();
      return reg;
    }
    this.adaptedFeatures.set(feature.identity, adapted);
    return ok(undefined);
  }

  uninstallFeature(name: string): boolean {
    const adapted = this.adaptedFeatures.get(name);
    if (adapted !== undefined) {
      adapted.dispose();
      this.adaptedFeatures.delete(name);
    }
    const ownedDispose = this.ownedFeatureDisposers.get(name);
    if (ownedDispose !== undefined) {
      ownedDispose();
      this.ownedFeatureDisposers.delete(name);
      if (this.debugDrawHandle?.feature.name === name) {
        this.debugDrawHandle = undefined;
      }
      if (this.gtaoHandle?.feature.name === name) {
        this.gtaoHandle = undefined;
      }
      if (this.taaHandle?.feature.name === name) {
        this.taaHandle = undefined;
      }
      if (this.ssrHandle?.feature.name === name) {
        this.ssrHandle = undefined;
      }
      if (this.atmosphereHandle?.feature.name === name) {
        this.atmosphereHandle = undefined;
      }
      if (this.tsrHandle?.feature.name === name) {
        this.renderer.unregisterFeature(this.tsrHandle.opaqueFeature.name);
        this.tsrHandle = undefined;
      }
      if (this.autoExposureHandle?.feature.name === name) {
        this.autoExposureHandle = undefined;
        this.tsrHandle?.setEyeAdaptationSource(undefined);
      }
    }
    this.giController.onFeatureUninstalled(name);
    if (name === LUMEN_HWRT_FEATURE_IDENTITY) {
      this.lumenActive = false;
      this.autowireSync.detachLumenHandle();
    }
    return this.renderer.unregisterFeature(name);
  }

  setFeatureEnabled(name: string, enabled: boolean): boolean {
    const changed = this.renderer.setFeatureEnabled(name, enabled);
    this.giController.onFeatureEnabledChanged(name, enabled);
    this.lumenActive = this.giController.isActive;
    return changed;
  }

  getViewportOutputMode(): ViewportOutputMode {
    return this.viewportOutput.getMode();
  }

  getViewportOutputInspection(): ViewportOutputInspection {
    return this.viewportOutput.getInspection();
  }

  setViewportOutputMode(mode: ViewportOutputMode): ViewportOutputInspection {
    return this.viewportOutput.setMode(mode, this.assets, this);
  }

  private prepareAdaptedFeatures(world: World, width: number, height: number): void {
    let topologyChanged = false;
    for (const adapted of this.adaptedFeatures.values()) {
      if (adapted.prepareForFrame(world, this.frameNumber, width, height)) {
        topologyChanged = true;
      }
    }
    if (topologyChanged) {
      for (const adapted of this.adaptedFeatures.values()) {
        this.renderer.setFeatureEnabled(adapted.identity, !adapted.isFailed());
      }
    }
  }

  private resolveLightFunctionFeatureTexture(
    source: RenderTextureSourceToken,
  ): TextureId | undefined {
    // The environment stage runs before the atlas bake. Later features cannot supply this frame.
    if (source.name !== undefined) {
      const feature = this.adaptedFeatures.get(source.owner);
      return feature?.stage === 'environment'
        ? feature.getMaterialTextureId?.(source.name)
        : undefined;
    }
    let found: TextureId | undefined;
    for (const feature of this.adaptedFeatures.values()) {
      if (feature.stage !== 'environment') continue;
      const id = feature.getMaterialTextureId?.(source.owner);
      if (id === undefined) continue;
      if (found !== undefined) return undefined;
      found = id;
    }
    return found;
  }

  private resolveOutputTextureId(
    options: KernelRenderWorldOptions,
  ): KernelRenderWorldOptions['outputTextureId'] {
    if (options.outputTextureId !== undefined) return options.outputTextureId;
    if (options.readbackTicketId !== undefined) return undefined;
    return this.acquireCanvasSurfaceId(options.width, options.height);
  }

  private applyHostCameraOverrides(
    world: World,
    baseCamera: KernelStandardCameraInput,
    options: KernelRenderWorldOptions,
    visActive: boolean,
  ): KernelStandardCameraInput {
    const hasLodTransition = this.ecsSource.lastLodStats.hasActiveTransition;
    const skipAmbientOcclusion = this.ecsSource.hasUnlitOnlyMaterials;
    const lensWithFrame =
      baseCamera.lensEffects === undefined
        ? undefined
        : { ...baseCamera.lensEffects, frameIndex: this.frameNumber };
    const flareWithContract =
      baseCamera.lensFlare === undefined
        ? undefined
        : { ...baseCamera.lensFlare, portable: options.portableOutputContract === true };
    const baseCameraWithMotionBlur = this.motionBlurSync.augmentCamera(
      world,
      this.ecsSource,
      baseCamera,
      options.deltaSeconds,
    );
    const camera =
      this.ecsSource.hasTransmissiveMaterials ||
      hasLodTransition ||
      skipAmbientOcclusion ||
      lensWithFrame !== undefined ||
      flareWithContract !== undefined
        ? {
            ...baseCameraWithMotionBlur,
            ...(this.ecsSource.hasTransmissiveMaterials ? { hasTransmission: true } : {}),
            ...(hasLodTransition ? { hasLodTransition: true } : {}),
            ...(skipAmbientOcclusion ? { skipAmbientOcclusion: true } : {}),
            ...(lensWithFrame === undefined ? {} : { lensEffects: lensWithFrame }),
            ...(flareWithContract === undefined ? {} : { lensFlare: flareWithContract }),
          }
        : baseCameraWithMotionBlur;
    if (visActive) {
      this.syncViewportOutputCameraMeta(world, options.width, options.height, camera.exposure ?? 1);
      return {
        ...camera,
        tonemap: 'none',
        exposure: 1,
        bloom: undefined,
        vignette: undefined,
        outputEffects: undefined,
        outputColorSpace: options.outputColorSpace,
      };
    }
    const barrelAndLut = this.resolveCameraBarrelAndLut(
      world,
      options.width,
      options.height,
      options.cameraEntity,
    );
    return {
      ...camera,
      outputColorSpace: options.outputColorSpace,
      ...(barrelAndLut.lutTextureId === undefined
        ? {}
        : { colorLutTextureId: barrelAndLut.lutTextureId }),
      outputEffects: {
        ...camera.outputEffects,
        straightAlphaOutput: true,
        ...(barrelAndLut.barrel === undefined ? {} : { barrelDistortion: barrelAndLut.barrel }),
        ...(barrelAndLut.lutStrength === undefined
          ? {}
          : {
              colorLutStrength: barrelAndLut.lutStrength,
              colorLutSize: barrelAndLut.lutSize,
            }),
      },
    };
  }

  private syncHostEcsSubsystems(
    world: World,
    view: ExtractedKernelWorldView,
    lights: ReturnType<typeof resolveDirectionalShadowTargets>,
    envBinding: ReturnType<EcsEnvSync['sync']>,
    oitExcluded: ReadonlySet<EntityHandle> | undefined,
    options: KernelRenderWorldOptions,
    effectiveFog: ExtractedKernelWorldView['fog'],
  ): {
    readonly finalEnvBinding: ReturnType<EcsEnvSync['sync']>;
    readonly effectiveSkylight: KernelStandardSkylightInput | undefined;
    readonly baseCamera: ExtractedKernelWorldView['camera'];
  } {
    const envSkylight = resolveEffectiveSkylight(
      view.skylight,
      envBinding.envCubeTextureId !== undefined,
    );
    if (!this.autoSyncEcsFeatures) {
      return {
        finalEnvBinding: envBinding,
        effectiveSkylight: envSkylight,
        baseCamera: view.camera,
      };
    }
    if (this.ecsSource.lastSyncStats.fullScan) {
      this.autowireSync.notifyTopologyChanged();
    }
    const probeEnvBinding = this.reflectionSync.sync(world, this.assets, this.reflectionAdapter, {
      width: options.width,
      height: options.height,
      camera: view.camera,
      lights,
      skylight: envSkylight,
      fog: effectiveFog,
      skybox: view.skybox,
      envBinding,
      frameNumber: this.frameNumber,
      deltaSeconds: options.deltaSeconds,
      elapsedSeconds: options.elapsedSeconds,
    });
    const finalEnvBinding =
      probeEnvBinding.envCubeTextureId !== undefined ? probeEnvBinding : envBinding;
    const effectiveSkylight = resolveEffectiveSkylight(
      view.skylight,
      finalEnvBinding.envCubeTextureId !== undefined,
    );
    const baseCamera = this.subsystemsSync.sync(world, this.assets, this.subsystemsAdapter, {
      width: options.width,
      height: options.height,
      camera: view.camera,
      lights,
      skylight: effectiveSkylight,
      fog: effectiveFog,
      skybox: view.skybox,
      envBinding: finalEnvBinding,
      materialUse: this.ecsSource.materialUse,
      oitClaimedEntities: oitExcluded,
      renderPath: options.renderPath === 'auto' ? undefined : options.renderPath,
      deltaSeconds: options.deltaSeconds,
      elapsedSeconds: options.elapsedSeconds,
    });
    this.editorAssistanceSync.sync(world, this.editorAssistanceAdapter, {
      width: options.width,
      height: options.height,
      camera: baseCamera,
      frameId: this.frameNumber,
      deviceGeneration: options.deviceGeneration,
    });
    this.cameraPostEffectsSync.sync(world, this.assets, this.cameraPostEffectsAdapter);
    return { finalEnvBinding, effectiveSkylight, baseCamera };
  }

  /** WaterInfo, then the fluid solver and the ocean patch that read the beds it holds. */
  private syncWaterFeatures(
    world: World,
    options: KernelRenderWorldOptions,
    cameraPosition: readonly [number, number, number],
  ): void {
    if (!this.autoSyncEcsFeatures) return;
    // WaterInfo follows the display view; a render into a texture leaves it alone. It runs
    // first: the fluid solver and the water surfaces read the beds it holds this frame.
    if (options.outputTextureId === undefined)
      this.waterInfoSync.sync(
        world,
        this.waterInfoAdapter,
        this.frameNumber,
        options.viewIdentity ?? 'main',
        cameraPosition,
      );
    this.waterFluidSync.sync(
      world,
      this.waterFluidAdapter,
      this.frameNumber,
      options.elapsedSeconds,
      options.deltaSeconds,
    );
    this.waterOceanSync.sync(world, this.waterOceanAdapter, this.frameNumber);
  }

  /** Finite punctual lights outside the view are dropped when one view owns the frame. */
  private cullViewLights<L extends Parameters<typeof cullFinitePunctualLightsByFrustum>[0]>(
    lights: L,
    options: KernelRenderWorldOptions,
    isCompositeOnly: boolean,
    viewProj: Float32Array,
  ) {
    const canCullViewLights =
      this.frameBatchDepth === 0 &&
      !isCompositeOnly &&
      (options.displayCameraViews === undefined || options.displayCameraViews.length === 0) &&
      !this.lumenActive;
    return canCullViewLights
      ? cullFinitePunctualLightsByFrustum(lights, viewProj, this.frustumPlanesScratch)
      : lights;
  }

  /**
   * Extracts the ECS `World`, refreshes any adapted `RenderFeature` plans, executes the compiled
   * `KernelRenderGraph` in one `submitFrame`, and notifies submitted features.
   */
  renderWorld(
    world: World,
    options: KernelRenderWorldOptions,
  ): Result<FrameSubmitReceipt, KernelError> {
    this.frameNumber += 1;
    this.prepareAdaptedFeatures(world, options.width, options.height);
    const view = extractWorldViewToKernel(world, {
      width: options.width,
      height: options.height,
      skybox: options.skybox,
      readbackTicketId: options.readbackTicketId,
      userData: options.userData,
      cameraEntity: options.cameraEntity,
      contactShadows: options.contactShadows,
    });
    const rawLights =
      options.extraLights !== undefined && options.extraLights.length > 0
        ? [...view.lights, ...options.extraLights]
        : view.lights;
    const atmoState = extractAtmosphereState(world);
    const lights = applyAtmosphereDirectSolarToLights(
      resolveDirectionalShadowTargets(rawLights, view.camera.position),
      atmoState,
    );
    const effectiveFog = applyAtmosphereInscatterToFog(view.fog, atmoState);
    const isCompositeOnly =
      options.displayCameraViews !== undefined &&
      options.displayCameraViews.length > 0 &&
      options.cameraEntity === undefined;
    if (this.autoSyncEcsFeatures) {
      this.autowireSync.sync(
        world,
        this.autowireAdapter,
        isCompositeOnly ? 'composite-only' : options.cameraEntity,
        { atmosphere: atmoState, fog: view.fog },
      );
    }
    const envBinding = this.envSync.sync(
      world,
      this.assets,
      this,
      atmoState,
      options.elapsedSeconds,
    );
    const oitExcluded = this.autoSyncEcsFeatures ? collectOitClaimedEntities(world) : undefined;
    this.syncWaterFeatures(world, options, view.camera.position);
    const syncRes = this.ecsSource.sync(world, {
      deltaSeconds: options.deltaSeconds,
      elapsedSeconds: options.elapsedSeconds,
      excludedEntities: mergeExcludedEntities(oitExcluded, options.excludedEntities),
    });
    if (!syncRes.ok) return syncRes;
    this.lastCameraPosition = view.camera.position;
    const { finalEnvBinding, effectiveSkylight, baseCamera } = this.syncHostEcsSubsystems(
      world,
      view,
      lights,
      envBinding,
      oitExcluded,
      options,
      effectiveFog,
    );
    const outputTextureId = this.resolveOutputTextureId(options);
    const visActive = this.viewportOutput.isActive();
    const { mrtGBuffer, gbufferNormalMode } = this.resolveHostGbufferConfig(
      options,
      view,
      visActive,
    );
    const { camera: mergedCamera, renderScale } = this.resolveHostCameraAndRenderScale(
      world,
      baseCamera,
      options,
      visActive,
    );
    const stencilRef = this.ecsSource.activeStencilRef;
    const viewLights = this.cullViewLights(lights, options, isCompositeOnly, mergedCamera.viewProj);
    const atlas = this.prepareSceneLights(world, view, viewLights, mergedCamera.position, options);
    if (!atlas.ok) return atlas;
    const display = this.displayCameraViews.configure(options.displayCameraViews);
    if (!display.ok) return display;
    this.ecsSource.prepareTextureBakes();
    const effectiveCamera = isCompositeOnly ? { ...mergedCamera, cullMask: 0 } : mergedCamera;
    const receipt = this.renderer.renderCompositeFrame({
      ...view,
      skylight: effectiveSkylight,
      fog: effectiveFog,
      camera: effectiveCamera,
      ...finalEnvBinding,
      lights: atlas.value,
      outputTextureId,
      outputTextureFormats: options.outputTextureFormats,
      outputColorLayer: options.outputColorLayer,
      hdrReadbackTicketId: options.hdrReadbackTicketId,
      ldrReadbackTicketId: options.ldrReadbackTicketId,
      snapshotCopies: options.snapshotCopies,
      extraReadbacks:
        this.waterFluidSync.readbacks().length + this.waterOceanSync.readbacks().length === 0
          ? options.extraReadbacks
          : [
              ...(options.extraReadbacks ?? []),
              ...this.waterFluidSync.readbacks(),
              ...this.waterOceanSync.readbacks(),
            ],
      mrtGBuffer,
      gbufferNormalMode,
      ...(renderScale < 0.999 ? { renderScale } : {}),
      stencilRef,
      deltaSeconds: options.deltaSeconds,
      elapsedSeconds: options.elapsedSeconds,
    });
    if (receipt.ok) {
      this.waterFluidSync.submitted();
      this.waterOceanSync.submitted();
      if (options.outputTextureId === undefined) this.waterInfoSync.submitted(this.frameNumber);
      this.notifyWorldSubmitted(receipt.value.status);
    }
    return receipt;
  }

  private resolveHostGbufferConfig(
    options: KernelRenderWorldOptions,
    view: ExtractedKernelWorldView,
    visActive: boolean,
  ): {
    readonly mrtGBuffer: boolean;
    readonly gbufferNormalMode: KernelRenderWorldOptions['gbufferNormalMode'];
  } {
    const deferredLightFunctions =
      options.renderPath === 'deferred' && view.lightFunctionCandidates !== undefined;
    const mrtGBuffer =
      visActive ||
      options.renderPath === 'deferred' ||
      (options.mrtGBuffer ?? (this.requiresGBuffer || deferredLightFunctions));
    const gbufferNormalMode = visActive ? 'world' : options.gbufferNormalMode;
    return { mrtGBuffer, gbufferNormalMode };
  }

  private notifyWorldSubmitted(status: FrameSubmitReceipt['status']): void {
    this.lightFunctionAtlas.submitted();
    this.ecsSource.notifyFrameReceipt(status);
    this.historyPool?.advanceFrame();
    for (const adapted of this.adaptedFeatures.values()) {
      adapted.notifySubmitted();
    }
  }

  private prepareSceneLights(
    world: World,
    view: ExtractedKernelWorldView,
    lights: ExtractedKernelWorldView['lights'],
    cameraPosition: KernelStandardCameraInput['position'],
    options: KernelRenderWorldOptions,
  ): Result<ExtractedKernelWorldView['lights'], KernelError> {
    const atlas = this.lightFunctionAtlas.prepare(
      world,
      lights,
      view.lightFunctionCandidates,
      cameraPosition,
      options.frameId ?? this.frameNumber,
      options.elapsedSeconds ?? 0,
      options.lightFunctionCameraPositions,
      (texture, type, entity, materialHandle) => {
        if ('texture' in texture && typeof texture.texture === 'number') {
          const video = this.lightFunctionAtlas.videoBinding(world, entity, texture.texture, type);
          if (video !== undefined) return video;
        }
        const id =
          texture.source?.source === 'feature' && (type === 'texture' || type === 'texture2d')
            ? this.resolveLightFunctionFeatureTexture(texture.source)
            : this.ecsSource.resolveMaterialTextureId(
                world,
                this.renderer,
                texture,
                materialHandle,
              );
        if (id === undefined) return undefined;
        const viewDim =
          type === 'texture_cube'
            ? 'cube'
            : type === 'texture3d' || type === 'texture_3d'
              ? '3d'
              : type === 'texture2d_array' || type === 'texture_2d_array'
                ? '2d-array'
                : '2d';
        const textureView = this.assets.sceneLightFunctions?.textureView(id, viewDim);
        return textureView === undefined ? undefined : { kind: 'textureView', value: textureView };
      },
      options.outputTextureId === undefined && options.cameraEntity === undefined
        ? {
            width: options.width,
            height: options.height,
            format: this.canvasBinding?.outputFormat ?? this.outputFormat,
          }
        : undefined,
    );
    if (!atlas.ok) return atlas;
    this.lightModifiers?.prepare(world, lights, view.lightModifiers, (handle) => {
      const id = this.ecsSource.resolveMaterialTextureId(
        world,
        this.renderer,
        { texture: handle as AssetHandle<'texture'> },
        handle,
      );
      return id === undefined ? undefined : this.assets.sceneLightFunctions?.textureView(id, false);
    });
    return atlas;
  }

  private resolveHostCameraAndRenderScale(
    world: World,
    baseCamera: KernelStandardCameraInput,
    options: KernelRenderWorldOptions,
    visActive: boolean,
  ): {
    readonly camera: KernelStandardCameraInput;
    readonly renderScale: number;
  } {
    const tsrActive =
      !visActive && this.tsrHandle !== undefined && this.tsrHandle.feature.enabled !== false;
    const renderScale =
      options.renderScale ??
      (tsrActive && this.tsrHandle !== undefined ? this.tsrHandle.getRenderScale() : 1.0);
    let camera = this.applyHostCameraOverrides(world, baseCamera, options, visActive);
    if (tsrActive) {
      const rw = Math.max(1, Math.round(options.width * renderScale));
      const rh = Math.max(1, Math.round(options.height * renderScale));
      camera = applyTsrJitterToCamera(camera, this.frameNumber, rw, rh, renderScale);
    }
    return { camera, renderScale };
  }

  private resolveCameraBarrelAndLut(
    world: World,
    width: number,
    height: number,
    cameraEntity?: KernelRenderWorldOptions['cameraEntity'],
  ): {
    readonly barrel?:
      | {
          readonly strength: number;
          readonly centerX: number;
          readonly centerY: number;
          readonly aspect: number;
          readonly radiusSquared: number;
        }
      | undefined;
    readonly lutTextureId?: TextureId | undefined;
    readonly lutStrength?: number | undefined;
    readonly lutSize?: number | undefined;
  } {
    let barrel:
      | {
          readonly strength: number;
          readonly centerX: number;
          readonly centerY: number;
          readonly aspect: number;
          readonly radiusSquared: number;
        }
      | undefined;
    let lutHandle = 0;
    let lutStrength = 0;
    const q = world.query({ read: [Camera], optional: [BarrelDistortion] });
    if (q.ok) {
      let matched = false;
      q.value.forEach((row) => {
        if (matched) return;
        const cam = row.get(Camera);
        const isTarget =
          cameraEntity !== undefined ? row.entity === cameraEntity : (cam.target ?? 0) === 0;
        if (!isTarget) return;
        matched = true;
        const bd = row.get(BarrelDistortion);
        if (bd !== undefined) {
          const mapRes = createBarrelDistortionMapping(width, height, bd);
          if (mapRes.ok && mapRes.value.strength !== 0) {
            barrel = {
              strength: mapRes.value.strength,
              centerX: mapRes.value.centerX,
              centerY: mapRes.value.centerY,
              aspect: mapRes.value.aspect,
              radiusSquared: mapRes.value.radiusSquared,
            };
          }
        }
        const rawLut = typeof cam.colorLut === 'number' ? cam.colorLut : 0;
        const rawStr = Number.isFinite(cam.colorLutStrength) ? cam.colorLutStrength : 1;
        if (rawLut > 0 && rawStr > 0) {
          lutHandle = rawLut;
          lutStrength = rawStr;
        }
      });
    }
    const lut = this.ensureCameraColorLutTexture(world, lutHandle);
    return {
      ...(barrel === undefined ? {} : { barrel }),
      ...(lut === undefined ? {} : { lutTextureId: lut.textureId, lutStrength, lutSize: lut.size }),
    };
  }

  private ensureCameraColorLutTexture(
    world: World,
    handle: number,
  ): { readonly textureId: TextureId; readonly size: number } | undefined {
    if (handle <= 0) return undefined;
    const assetsObj = world.assets as
      | {
          readonly read?: (h: number) => {
            readonly ok: boolean;
            readonly value?: {
              readonly kind?: string;
              readonly format?: GPUTextureFormat;
              readonly shape?: {
                readonly viewDimension?: string;
                readonly extent?: {
                  readonly width: number;
                  readonly height: number;
                  readonly depth?: number;
                };
              };
              readonly data?: Uint8Array;
            };
          };
        }
      | undefined;
    const res = assetsObj?.read?.(handle);
    const asset = res?.ok ? res.value : undefined;
    if (
      asset?.kind !== 'texture' ||
      asset.shape?.viewDimension !== '3d' ||
      asset.data === undefined ||
      asset.format === undefined
    ) {
      return undefined;
    }
    const n = asset.shape.extent?.width ?? 0;
    if (n < 2 || asset.shape.extent?.height !== n || asset.shape.extent?.depth !== n) {
      return undefined;
    }
    if (
      this.cachedColorLut !== undefined &&
      this.cachedColorLut.handle === handle &&
      this.cachedColorLut.dataRef === asset.data
    ) {
      return { textureId: this.cachedColorLut.textureId, size: this.cachedColorLut.size };
    }
    if (this.cachedColorLut !== undefined) {
      this.assets.destroyTexture(this.cachedColorLut.textureId);
      this.cachedColorLut = undefined;
    }
    const format = GPU_TO_KERNEL_TEXTURE_FORMAT[asset.format] ?? TEXTURE_FORMAT_RGBA8_UNORM;
    const created = this.assets.createTexture(
      {
        width: n,
        height: n,
        arrayLayerCount: n,
        dimension: '3d',
        format,
        label: `kernel.camera-color-lut.${handle}`,
      },
      asset.data,
    );
    if (!created.ok) return undefined;
    this.cachedColorLut = { handle, dataRef: asset.data, size: n, textureId: created.value };
    return { textureId: created.value, size: n };
  }

  private syncViewportOutputCameraMeta(
    world: World,
    width: number,
    height: number,
    exposure: number,
  ): void {
    let near = 0.1;
    let far = 1000;
    let isOrtho = false;
    const q = world.query({ read: [Camera] });
    if (q.ok) {
      let found = false;
      q.value.forEach((row) => {
        if (found) return;
        const cam = row.get(Camera);
        near = Number.isFinite(cam.near) && cam.near > 0 ? cam.near : 0.1;
        far = Number.isFinite(cam.far) && cam.far > near ? cam.far : 1000;
        isOrtho = cam.projection === CAMERA_PROJECTION_ORTHOGRAPHIC;
        found = true;
      });
    }
    this.viewportOutput.setFrameParams({ width, height, near, far, isOrtho, exposure });
  }

  readbackTicket(ticketId: number): Promise<Result<KernelReadbackResult, KernelError>> {
    return this.renderer.readbackTicket(ticketId);
  }

  get extendedLightingResourceCount(): number {
    return 2 + (this.lightModifiers?.resourceCount ?? 0);
  }

  beginFrameBatch(): void {
    this.frameBatchDepth += 1;
    this.renderer.beginFrameBatch();
  }

  endFrameBatch(): Result<void, KernelError> {
    this.frameBatchDepth = Math.max(0, this.frameBatchDepth - 1);
    return this.renderer.endFrameBatch();
  }

  abortFrameBatch(): void {
    this.frameBatchDepth = 0;
    this.renderer.abortFrameBatch();
  }

  inspectGraph(): CompiledKernelGraphInfo | undefined {
    return this.renderer.inspectGraph();
  }

  stats(): KernelStandardSceneStats {
    return this.renderer.stats();
  }

  /** Register submitted terrain sections on `receipt` for `querySubmittedTerrainHeight`. */
  registerSubmittedTerrainReceipt(
    world: World,
    receipt: FrameReceipt,
    isCurrent: (receipt: FrameReceipt) => boolean,
  ): void {
    const sections = collectSubmittedTerrainSectionsWithLod(world, this.lastCameraPosition);
    if (sections.length === 0) return;
    if (this.terrainReceiptOwner === undefined) {
      this.terrainReceiptOwner = createTerrainReceiptOwner(isCurrent);
    }
    this.terrainReceiptOwner.register(receipt, [{ view: 'main', sections }]);
  }

  /** Clear all terrain receipts owned by this host (called on recovery/disposal). */
  clearSubmittedTerrainReceipts(): void {
    if (this.cachedColorLut !== undefined) {
      this.assets.destroyTexture(this.cachedColorLut.textureId);
      this.cachedColorLut = undefined;
    }
    this.terrainReceiptOwner?.clear();
  }

  dispose(): void {
    this.displayCameraViews.dispose();
    this.lightFunctionAtlas.dispose();
    this.lightModifiers?.dispose();
    for (const adapted of this.adaptedFeatures.values()) {
      this.renderer.unregisterFeature(adapted.identity);
      adapted.dispose();
    }
    this.adaptedFeatures.clear();
    for (const [name, disposeFn] of this.ownedFeatureDisposers) {
      this.renderer.unregisterFeature(name);
      disposeFn();
    }
    this.ownedFeatureDisposers.clear();
    this.debugDrawHandle = undefined;
    this.gtaoHandle = undefined;
    this.taaHandle = undefined;
    this.ssrHandle = undefined;
    this.atmosphereHandle = undefined;
    this.tsrHandle = undefined;
    this.autoExposureHandle = undefined;
    if (this.cachedColorLut !== undefined) {
      this.assets.destroyTexture(this.cachedColorLut.textureId);
      this.cachedColorLut = undefined;
    }
    this.clearPublishedVideoFrames();
    this.terrainReceiptOwner?.clear();
    this.terrainReceiptOwner = undefined;
    this.canvasBinding = undefined;
    this.canvasSurfaceId = undefined;
    this.giController.reset();
    this.lumenActive = false;
    this.autowireSync.reset();
    this.reflectionSync.dispose(this.assets);
    this.subsystemsSync.dispose(this.assets);
    this.editorAssistanceSync.reset();
    this.motionBlurSync.reset();
    this.cameraPostEffectsSync.dispose(this.cameraPostEffectsAdapter);
    this.renderer.unregisterFeature('kernel.cubemap-skybox');
    this.renderer.unregisterFeature('kernel.atmosphere-ibl');
    this.envSync.dispose(this.assets);
    this.renderer.unregisterFeature(FEATURE_VIEWPORT_OUTPUT);
    this.viewportOutput.dispose();
    if (this.historyPool !== undefined) {
      this.historyPool.dispose();
      this.historyPool = undefined;
    }
    this.ecsSource.dispose();
    if (this.ownsRenderer) {
      this.renderer.dispose();
    }
  }
}

export function createKernelRenderHost(
  kernel: RenderKernelExecutionTarget,
  options?: KernelRenderHostOptions,
): Result<KernelRenderHost, KernelError> {
  return KernelRenderHost.create(kernel, options);
}

export function createKernelRenderHostFromRenderer(
  renderer: KernelStandardSceneRenderer,
  options?: KernelRenderHostAttachOptions,
): Result<KernelRenderHost, KernelError> {
  return KernelRenderHost.fromRenderer(renderer, options);
}

export interface CreateKernelRenderHostFromDeviceOptions extends KernelRenderHostOptions {
  readonly createShaderModuleImmediate?: KernelCreateShaderModuleImmediate | undefined;
  readonly backend?: 'auto' | 'wasm' | undefined;
  readonly wgpuWasmModule?: WasmWgpuKernelModule | undefined;
}

export interface OwnedKernelRenderHost {
  readonly host: KernelRenderHost;
  readonly kernel: RenderKernel;
  dispose(): void;
}

/**
 * Bootstraps a `RenderKernel` + `KernelRenderHost` from an existing `@forgeax/engine-rhi`
 * `RhiDevice` (Dawn, Browser WebGPU, or WebGL2 WASM) with deterministic teardown ownership.
 */
export async function createKernelRenderHostFromDevice(
  device: RhiDevice,
  options: CreateKernelRenderHostFromDeviceOptions = {},
): Promise<Result<OwnedKernelRenderHost, KernelError>> {
  const kernelRes = await createRenderKernel({
    device,
    ...(options.createShaderModuleImmediate === undefined
      ? {}
      : { createShaderModuleImmediate: options.createShaderModuleImmediate }),
    backend: options.backend ?? 'auto',
  });
  if (!kernelRes.ok) return kernelRes;
  const effectiveHdrFormat =
    options.hdrFormat ?? (device.caps.rgba16floatRenderable === true ? 'rgba16float' : undefined);
  const hostRes = KernelRenderHost.create(kernelRes.value, {
    ...options,
    ...(effectiveHdrFormat === undefined ? {} : { hdrFormat: effectiveHdrFormat }),
  });
  if (!hostRes.ok) {
    kernelRes.value.dispose();
    return hostRes;
  }
  let disposed = false;
  return ok({
    host: hostRes.value,
    kernel: kernelRes.value,
    dispose() {
      if (disposed) return;
      disposed = true;
      hostRes.value.dispose();
      kernelRes.value.dispose();
    },
  });
}
