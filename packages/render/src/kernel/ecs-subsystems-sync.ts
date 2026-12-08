// Automatic ECS -> KernelRenderFeature synchronization for Wave M2B-3 advanced subsystems:
//   - Advanced Water (SLW underwater optics, waterline meniscus, Gerstner caustics, foam)
//   - Volumetric Cloud Layer (`VolumetricCloudLayer`)
//   - Subsurface Scattering (materials with `shadingModel: 'subsurface'` or `subsurfaceOpacity > 0`)
//   - Weighted Blended OIT (`Camera.transparency === TRANSPARENCY_WEIGHTED_BLENDED`)
//   - Stereo Output (`StereoCamera`: off-axis eye projection + side-by-side/top-bottom/anaglyph)
//   - PCSS Contact Shadows (`DirectionalLight.shadowFilter` pcssMedium / pcssHigh + `sourceAngle`)

import type { EntityHandle, World } from '@forgeax/engine-ecs';
import { meshAttributeWindow } from '@forgeax/engine-geometry';
import {
  type KernelAssetApi,
  type KernelError,
  type KernelOwnedAssetApi,
  type KernelStandardCameraInput,
  type KernelStandardFogInput,
  type KernelStandardLightInput,
  type KernelStandardSkyboxInput,
  type KernelStandardSkylightInput,
  kernelMat4Invert,
  kernelMat4Multiply,
  type LightShaftsKernelFeatureHandle,
  type LightShaftsKernelFeatureOptions,
  MAX_WATER_ADVANCED_BODIES,
  MAX_WATER_ADVANCED_WAVES,
  type OitCompositeKernelFeatureHandle,
  type OitCompositeKernelFeatureOptions,
  type PcssContactShadowKernelFeatureHandle,
  type PcssContactShadowKernelFeatureOptions,
  type Result,
  type StereoCompositeKernelFeatureHandle,
  type StereoCompositeKernelFeatureOptions,
  type SubsurfaceScatterKernelFeatureHandle,
  type SubsurfaceScatterKernelFeatureOptions,
  TEXTURE_FORMAT_RGBA8_UNORM,
  type TextureId,
  type WaterAdvancedKernelFeatureHandle,
  type WaterAdvancedKernelFeatureOptions,
} from '@forgeax/engine-render-kernel';
import {
  GlobalTransform,
  Transform,
  WaterBodyInstance,
  WaterZoneInstance,
} from '@forgeax/engine-scene';
import type {
  AssetHandle,
  MaterialAsset,
  MeshAsset,
  WaterBodyAsset,
  WaterZoneAsset,
} from '@forgeax/engine-types';
import {
  ANTIALIAS_MSAA,
  ANTIALIAS_MSAA_FXAA,
  CAMERA_PROJECTION_PERSPECTIVE,
  Camera,
  TRANSPARENCY_WEIGHTED_BLENDED,
} from '../components/camera';
import { DirectionalLight } from '../components/directional-light';
import { DirectionalShadowFilterValue } from '../components/directional-shadow-filter';
import { LightShafts, resolveLightShafts } from '../components/light-shafts';
import { MeshFilter } from '../components/mesh-filter';
import { MeshRenderer } from '../components/mesh-renderer';
import { StereoCamera, StereoLayoutValue, stereoFrustumShift } from '../components/stereo-camera';
import { sunSourceRadiusOf } from '../components/sun-source-radius';
import { Visibility, VisibilityStateValue } from '../components/visibility';
import { type CloudSyncHostAdapter, type CloudSyncStatus, EcsCloudSync } from './ecs-cloud-sync';
import type { EcsEnvFrameBinding } from './ecs-env-sync';
import { writePoseMatrixAt } from './ecs-extract';
import type { MaterialUseIndex } from './material-use-index';

const GPU_TEX_USAGE_RENDER_SAMPLE = 0x10 | 0x04 | 0x02 | 0x01;
const OIT_VERTEX_FLOATS = 7;

interface AssetSnapshotLike {
  read<T>(handle: number): { readonly ok: true; readonly value: T } | { readonly ok: false };
  dispose(): void;
}

interface AssetRegistryLike {
  revision?(
    handle: AssetHandle,
  ): { readonly ok: true; readonly value: number } | { readonly ok: false };
  snapshot(
    handle: AssetHandle,
  ): { readonly ok: true; readonly value: AssetSnapshotLike } | { readonly ok: false };
}

interface CachedMaterialSubsystemInfo {
  readonly revision: number;
  readonly subsurface:
    | {
        readonly radiusPx: number;
        readonly profileRgb: readonly [number, number, number];
        readonly strength: number;
      }
    | undefined;
  readonly translucentColor: readonly [number, number, number, number] | undefined;
  readonly additiveOrSpecialBlend: boolean;
}

const MAX_CACHED_SUBSYSTEM_MATERIALS = 4096;

function getWorldRegistry(world: World): AssetRegistryLike | undefined {
  const candidate = (world as { readonly assets?: unknown }).assets;
  if (candidate === null || candidate === undefined || typeof candidate !== 'object') {
    return undefined;
  }
  const reg = candidate as Partial<AssetRegistryLike>;
  return typeof reg.snapshot === 'function' ? (reg as AssetRegistryLike) : undefined;
}

function hasCustomSnapshotOverride(registry: AssetRegistryLike): boolean {
  const proto = Object.getPrototypeOf(registry) as { readonly snapshot?: unknown } | null;
  if (proto === null) return true;
  if (proto.snapshot === registry.snapshot) return false;
  const spy = registry.snapshot as { readonly getMockImplementation?: () => unknown };
  return (
    typeof spy.getMockImplementation !== 'function' || spy.getMockImplementation() !== undefined
  );
}

function readAsset<T>(registry: AssetRegistryLike, handle: AssetHandle): T | undefined {
  const snap = registry.snapshot(handle);
  if (!snap.ok) return undefined;
  try {
    const res = snap.value.read<T>(Number(handle));
    return res.ok ? res.value : undefined;
  } finally {
    snap.value.dispose();
  }
}

/** Mean sky radiance of the frame's skylight, as the cloud lighting environment defines it. */
function skylightRadiance(
  sky: KernelStandardSkylightInput | undefined,
): readonly [number, number, number] | undefined {
  if (sky === undefined) return undefined;
  const intensity = sky.intensity ?? 1;
  const ground = sky.groundColor;
  const hemisphere = ground?.some((value) => value !== 0) ?? false;
  const channel = (index: 0 | 1 | 2) =>
    (hemisphere ? (sky.skyColor[index] + (ground?.[index] ?? 0)) * 0.5 : sky.skyColor[index]) *
    intensity;
  return [channel(0), channel(1), channel(2)];
}

interface SyncedWaterBody {
  priority: number;
  ocean: boolean;
  level: number;
  waveAmplitude: number;
  /** Five numbers a wave, as `WaterAdvancedBody.waves`. */
  waves: Float32Array;
  waveCount: number;
  flowX: number;
  flowZ: number;
  minX: number;
  minZ: number;
  maxX: number;
  maxZ: number;
}

const EMPTY_WATER_BODY: Omit<SyncedWaterBody, 'waves'> = {
  priority: 0,
  ocean: false,
  level: 0,
  waveAmplitude: 0,
  waveCount: 0,
  flowX: 0,
  flowZ: 0,
  minX: 0,
  minZ: 0,
  maxX: 0,
  maxZ: 0,
};

export interface SubsystemsFrameContext {
  readonly width: number;
  readonly height: number;
  readonly camera: KernelStandardCameraInput;
  readonly lights: readonly KernelStandardLightInput[];
  readonly skylight?: KernelStandardSkylightInput | undefined;
  readonly fog?: KernelStandardFogInput | undefined;
  readonly skybox?: KernelStandardSkyboxInput | undefined;
  readonly envBinding: EcsEnvFrameBinding;
  /** Materials of the entities the scene source renders this frame. */
  readonly materialUse: MaterialUseIndex;
  /** Entities `collectOitClaimedEntities` moved from the sorted pass to weighted blending. */
  readonly oitClaimedEntities?: ReadonlySet<EntityHandle> | undefined;
  readonly renderPath?: 'forward' | 'deferred' | undefined;
  readonly deltaSeconds?: number | undefined;
  readonly elapsedSeconds?: number | undefined;
}

export interface SubsystemsHostAdapter extends CloudSyncHostAdapter {
  readonly outputFormat: GPUTextureFormat;
  enableWaterAdvanced(
    options?: WaterAdvancedKernelFeatureOptions,
  ): Result<WaterAdvancedKernelFeatureHandle, KernelError>;
  /** The waves a water body entity's surface is drawn with, when the host draws that surface. */
  waterBodyWaves?(entity: number):
    | readonly {
        readonly directionXZ: readonly [number, number];
        readonly amplitudeM: number;
        readonly kPerM: number;
        readonly omegaPerSec: number;
      }[]
    | undefined;
  enableSubsurfaceScatter(
    options?: SubsurfaceScatterKernelFeatureOptions,
  ): Result<SubsurfaceScatterKernelFeatureHandle, KernelError>;
  enableOit(
    options?: OitCompositeKernelFeatureOptions,
  ): Result<OitCompositeKernelFeatureHandle, KernelError>;
  enableStereoComposite(
    options?: StereoCompositeKernelFeatureOptions,
  ): Result<StereoCompositeKernelFeatureHandle, KernelError>;
  enablePcssContactShadow(
    options?: PcssContactShadowKernelFeatureOptions,
  ): Result<PcssContactShadowKernelFeatureHandle, KernelError>;
  enableLightShafts?(
    options?: LightShaftsKernelFeatureOptions,
  ): Result<LightShaftsKernelFeatureHandle, KernelError>;
  setFeatureEnabled(name: string, enabled: boolean): boolean;
  renderLeftEyeCapture(input: {
    readonly width: number;
    readonly height: number;
    readonly camera: KernelStandardCameraInput;
    readonly lights: readonly KernelStandardLightInput[];
    readonly skylight?: KernelStandardSkylightInput | undefined;
    readonly fog?: KernelStandardFogInput | undefined;
    readonly skybox?: KernelStandardSkyboxInput | undefined;
    readonly envBinding: EcsEnvFrameBinding;
    readonly outputTextureId: TextureId;
    readonly deltaSeconds?: number | undefined;
    readonly elapsedSeconds?: number | undefined;
  }): Result<unknown, KernelError>;
}

export interface SubsystemsSyncStatus {
  readonly waterAdvancedActive: boolean;
  /** Level of the body first in overlap order. */
  readonly waterLevel: number;
  readonly waterBodies: number;
  /** Visible bodies beyond the per-frame limit of the water optics pass. */
  readonly waterBodiesDropped: number;
  readonly volumetricCloudActive: boolean;
  readonly volumetricCloud: CloudSyncStatus;
  readonly subsurfaceActive: boolean;
  readonly oitActive: boolean;
  readonly oitTriangleCount: number;
  readonly oitRequestedMode: 'sorted' | 'weighted-blended';
  readonly oitAccumulatedDrawCount: number;
  readonly oitSortedDrawCount: number;
  readonly stereoActive: boolean;
  readonly stereoLayout: 0 | 1 | 2;
  readonly pcssActive: boolean;
  readonly lightShaftsActive: boolean;
  readonly msaaSampleCount: 1 | 4;
}

/**
 * Populates a 2 m grid-snapped `shadowTarget` anchored around the camera position on directional
 * shadow-casting lights that do not specify an explicit `shadowTarget`, keeping offscreen casters
 * behind the camera inside the cascade frustum regardless of world translation.
 */
export function resolveDirectionalShadowTargets(
  lights: readonly KernelStandardLightInput[],
  cameraPosition: readonly [number, number, number],
): readonly KernelStandardLightInput[] {
  let needsPatch = false;
  for (let i = 0; i < lights.length; i++) {
    const l = lights[i];
    if (l?.kind === 'directional' && l.castShadow === true && l.shadowTarget === undefined) {
      needsPatch = true;
      break;
    }
  }
  if (!needsPatch) return lights;
  const target: readonly [number, number, number] = [
    Math.round(cameraPosition[0] * 0.5) * 2,
    Math.round(cameraPosition[1] * 0.5) * 2,
    Math.round(cameraPosition[2] * 0.5) * 2,
  ];
  return lights.map((l) =>
    l.kind === 'directional' && l.castShadow === true && l.shadowTarget === undefined
      ? { ...l, shadowTarget: target }
      : l,
  );
}

function resolveCameraMsaaSampleCount(world: World): 1 | 4 {
  let count: 1 | 4 = 1;
  const q = world.query({ read: [Camera] });
  if (q.ok) {
    let found = false;
    q.value.forEach((row) => {
      if (found) return;
      found = true;
      const aa = row.get(Camera).antialias;
      if (aa === ANTIALIAS_MSAA || aa === ANTIALIAS_MSAA_FXAA) {
        count = 4;
      }
    });
  }
  return count;
}

function extractPrimarySun(world: World): {
  readonly found: boolean;
  readonly towardSun: readonly [number, number, number];
  readonly color: readonly [number, number, number];
  readonly intensity: number;
  readonly shadowFilter: number;
  readonly sourceAngle: number;
  readonly shadowIntensity: number;
  readonly castShadow: boolean;
} {
  let found = false;
  let castShadow = false;
  let tx = 0.35;
  let ty = 0.8;
  let tz = 0.45;
  let cr = 1;
  let cg = 0.97;
  let cb = 0.92;
  let intensity = 2.2;
  let shadowFilter = 0;
  let sourceAngle = 0.5357;
  let shadowIntensity = 1;

  const q = world.query({ read: [DirectionalLight] });
  if (q.ok) {
    q.value.forEach((row) => {
      const dl = row.get(DirectionalLight);
      if (found && (castShadow || !dl.castShadow)) return;
      const dx = Number(dl.direction[0]);
      const dy = Number(dl.direction[1]);
      const dz = Number(dl.direction[2]);
      const len = Math.hypot(dx, dy, dz) || 1;
      found = true;
      castShadow = dl.castShadow === true;
      tx = -dx / len || 0;
      ty = -dy / len || 0;
      tz = -dz / len || 0;
      cr = Number(dl.color[0]);
      cg = Number(dl.color[1]);
      cb = Number(dl.color[2]);
      intensity = Number.isFinite(dl.intensity) ? Math.max(0, dl.intensity) : 1;
      shadowFilter = dl.shadowFilter;
      sourceAngle = dl.sourceAngle;
      shadowIntensity = Number.isFinite(dl.shadowIntensity) ? dl.shadowIntensity : 1;
    });
  }
  return {
    found,
    towardSun: [tx, ty, tz],
    color: [cr, cg, cb],
    intensity,
    shadowFilter,
    sourceAngle,
    shadowIntensity,
    castShadow,
  };
}

function buildStereoEyeCamera(
  baseCamera: KernelStandardCameraInput,
  camWorld: Float32Array,
  eye: 'left' | 'right',
  eyeSeparation: number,
  convergence: number,
  fov: number,
  aspect: number,
): KernelStandardCameraInput {
  const baseProj = baseCamera.proj;
  if (baseProj === undefined || baseProj.length < 16) return baseCamera;
  const halfOffset = (eye === 'left' ? -0.5 : 0.5) * eyeSeparation;
  const rx = Number(camWorld[0]);
  const ry = Number(camWorld[1]);
  const rz = Number(camWorld[2]);
  const shiftedWorld = new Float32Array(camWorld);
  shiftedWorld[12] = Number(camWorld[12]) + rx * halfOffset;
  shiftedWorld[13] = Number(camWorld[13]) + ry * halfOffset;
  shiftedWorld[14] = Number(camWorld[14]) + rz * halfOffset;
  const view = kernelMat4Invert(shiftedWorld, new Float32Array(16));
  const proj = new Float32Array(baseProj);
  const shift = stereoFrustumShift({ eyeSeparation, convergence }, eye, fov, aspect);
  proj[8] = Number(proj[8]) - shift;
  const viewProj = kernelMat4Multiply(proj, view, new Float32Array(16));
  return {
    ...baseCamera,
    view,
    proj,
    viewProj,
    position: [shiftedWorld[12] as number, shiftedWorld[13] as number, shiftedWorld[14] as number],
  };
}

function appendWorldTrianglesForOit(
  mesh: MeshAsset,
  worldMat: Float32Array,
  rgba: readonly [number, number, number, number],
  out: number[],
): void {
  const posWin = meshAttributeWindow(mesh, 'position');
  if (posWin === undefined || posWin.count < 3) return;
  const { data: pos, offset, stride } = posWin;
  const indices = mesh.indices;
  const triCount =
    indices !== undefined ? Math.floor(indices.length / 3) : Math.floor(posWin.count / 3);
  const m0 = Number(worldMat[0]);
  const m1 = Number(worldMat[1]);
  const m2 = Number(worldMat[2]);
  const m4 = Number(worldMat[4]);
  const m5 = Number(worldMat[5]);
  const m6 = Number(worldMat[6]);
  const m8 = Number(worldMat[8]);
  const m9 = Number(worldMat[9]);
  const m10 = Number(worldMat[10]);
  const m12 = Number(worldMat[12]);
  const m13 = Number(worldMat[13]);
  const m14 = Number(worldMat[14]);

  for (let t = 0; t < triCount; t++) {
    for (let k = 0; k < 3; k++) {
      const vi = indices !== undefined ? Number(indices[t * 3 + k]) : t * 3 + k;
      const base = offset + vi * stride;
      const lx = Number(pos[base]);
      const ly = Number(pos[base + 1]);
      const lz = Number(pos[base + 2]);
      out.push(
        m0 * lx + m4 * ly + m8 * lz + m12,
        m1 * lx + m5 * ly + m9 * lz + m13,
        m2 * lx + m6 * ly + m10 * lz + m14,
        rgba[0],
        rgba[1],
        rgba[2],
        rgba[3],
      );
    }
  }
}

function isAdditiveOrSpecialBlend(mat: MaterialAsset): boolean {
  const passes = 'passes' in mat ? mat.passes : undefined;
  const blend = passes?.[0]?.renderState?.blend as
    | { readonly color?: { readonly dstFactor?: string } }
    | null
    | undefined;
  if (blend === undefined || blend === null) return false;
  const dst = blend.color?.dstFactor;
  return dst !== undefined && dst !== 'one-minus-src-alpha';
}

function readMaterialTranslucentColor(
  mat: MaterialAsset,
): readonly [number, number, number, number] | undefined {
  const vals = mat.values as Record<string, unknown> | undefined;
  const passes = 'passes' in mat ? mat.passes : undefined;
  const hasBlend = passes?.some((p) => p.renderState?.blend !== undefined) === true;
  const alphaMode = (mat as { readonly alphaMode?: string }).alphaMode ?? vals?.alphaMode;
  const bc = vals?.baseColor as ArrayLike<number> | undefined;
  const opacity = typeof vals?.opacity === 'number' ? vals.opacity : undefined;
  const a = opacity ?? (bc !== undefined && bc.length >= 4 ? Number(bc[3]) : 1);
  if (!hasBlend && alphaMode !== 'blend' && !(a < 0.99)) return undefined;
  if (a <= 1e-3) return undefined;
  return [
    bc !== undefined ? Number(bc[0]) : 1,
    bc !== undefined ? Number(bc[1]) : 1,
    bc !== undefined ? Number(bc[2]) : 1,
    Math.min(1, Math.max(0, a)),
  ];
}

/**
 * Returns the set of visible translucent `MeshRenderer` entities claimed by Weighted Blended OIT
 * for the current frame so `EcsSceneSource` skips them from the standard sorted transparent pass
 * (preventing double-blending). Additive/special-blend materials stay in the sorted pass.
 */
export function collectOitClaimedEntities(world: World): ReadonlySet<EntityHandle> | undefined {
  let wantOit = false;
  const camQ = world.query({ read: [Camera] });
  if (camQ.ok) {
    camQ.value.forEach((row) => {
      if (row.get(Camera).transparency === TRANSPARENCY_WEIGHTED_BLENDED) {
        wantOit = true;
      }
    });
  }
  if (!wantOit) return undefined;
  const registry = getWorldRegistry(world);
  if (registry === undefined) return undefined;
  const claimed = new Set<EntityHandle>();
  const claimableByMat = new Map<number, boolean>();
  const meshQ = world.query({
    read: [MeshFilter, MeshRenderer, Transform],
    optional: [Visibility],
  });
  if (meshQ.ok) {
    meshQ.value.forEach((row) => {
      const vis = row.get(Visibility);
      if (vis !== undefined && vis.state === VisibilityStateValue.hidden) return;
      const matHandle = row.get(MeshRenderer).materials[0];
      if (matHandle === undefined || Number(matHandle) === 0) return;
      const matKey = Number(matHandle);
      let isClaimable = claimableByMat.get(matKey);
      if (isClaimable === undefined) {
        const mat = readAsset<MaterialAsset>(registry, matHandle as unknown as AssetHandle);
        isClaimable =
          mat !== undefined &&
          !isAdditiveOrSpecialBlend(mat) &&
          readMaterialTranslucentColor(mat) !== undefined;
        claimableByMat.set(matKey, isClaimable);
      }
      if (isClaimable) {
        claimed.add(row.entity);
      }
    });
  }
  return claimed.size > 0 ? claimed : undefined;
}

function readSubsurfaceMaterialParams(mat: MaterialAsset):
  | {
      readonly radiusPx: number;
      readonly profileRgb: readonly [number, number, number];
      readonly strength: number;
    }
  | undefined {
  const raw = mat as unknown as {
    readonly shadingModel?: string;
    readonly values?: Record<string, unknown>;
  };
  const vals = raw.values;
  const sssOpacity = typeof vals?.subsurfaceOpacity === 'number' ? vals.subsurfaceOpacity : 0;
  const scatterMask = typeof vals?.scatterMask === 'number' ? vals.scatterMask : 0;
  const shape = vals?.profileShapeMm as ArrayLike<number> | undefined;
  const sr = shape !== undefined && shape.length >= 3 ? Number(shape[0]) : 0;
  const sg = shape !== undefined && shape.length >= 3 ? Number(shape[1]) : 0;
  const sb = shape !== undefined && shape.length >= 3 ? Number(shape[2]) : 0;
  const maxShape = Math.max(sr, sg, sb);
  const hasShape = maxShape > 0;

  if (
    raw.shadingModel !== 'subsurface' &&
    sssOpacity <= 0.01 &&
    !(scatterMask > 0.1 && (shape === undefined || hasShape))
  ) {
    return undefined;
  }
  const radiusPx = hasShape ? Math.min(12, Math.max(1, maxShape * 1.5)) : 4.0;
  const profileRgb: readonly [number, number, number] = hasShape
    ? [sr / maxShape, sg / maxShape, sb / maxShape]
    : [1.0, 0.45, 0.25];
  const strength = Math.min(
    1,
    Math.max(0.15, scatterMask > 0.1 ? scatterMask : sssOpacity || 0.45),
  );
  return { radiusPx, profileRgb, strength };
}

type WaterBodyWaves = NonNullable<ReturnType<NonNullable<SubsystemsHostAdapter['waterBodyWaves']>>>;

/** The largest waves of those the surface is drawn with, largest first. */
function writeLargestWaves(body: SyncedWaterBody, waves: WaterBodyWaves): void {
  body.waveCount = Math.min(MAX_WATER_ADVANCED_WAVES, waves.length);
  let below = Number.POSITIVE_INFINITY;
  let belowIndex = -1;
  for (let slot = 0; slot < body.waveCount; slot++) {
    let pick = -1;
    for (let index = 0; index < waves.length; index++) {
      const amplitude = (waves[index] as (typeof waves)[number]).amplitudeM;
      // Equal amplitudes are taken in list order.
      if (amplitude > below || (amplitude === below && index <= belowIndex)) continue;
      if (pick < 0 || amplitude > (waves[pick] as (typeof waves)[number]).amplitudeM) pick = index;
    }
    const wave = waves[pick] as (typeof waves)[number];
    below = wave.amplitudeM;
    belowIndex = pick;
    body.waves[slot * 5] = wave.directionXZ[0];
    body.waves[slot * 5 + 1] = wave.directionXZ[1];
    body.waves[slot * 5 + 2] = wave.amplitudeM;
    body.waves[slot * 5 + 3] = wave.kPerM;
    body.waves[slot * 5 + 4] = wave.omegaPerSec;
  }
}

function writeWaterBodyFlow(body: SyncedWaterBody, asset: WaterBodyAsset): void {
  // A river flows along its course at the mean of its authored speeds.
  body.flowX = 0;
  body.flowZ = 0;
  const points = asset.spline.points;
  const first = points[0];
  const last = points[points.length - 1];
  if (asset.type === 'river' && first !== undefined && last !== undefined) {
    const dx = last.positionM[0] - first.positionM[0];
    const dz = last.positionM[2] - first.positionM[2];
    const length = Math.hypot(dx, dz);
    let speed = 0;
    for (const point of points) speed += point.velocityMPerSec;
    if (length > 0) {
      body.flowX = (dx / length) * (speed / points.length);
      body.flowZ = (dz / length) * (speed / points.length);
    }
  }
}

/** World-space XZ bounds: the body's own footprint, or its ocean square around (x, z). */
function writeWaterBodyBounds(
  body: SyncedWaterBody,
  asset: WaterBodyAsset,
  x: number,
  z: number,
): void {
  const extent = asset.oceanExtentM;
  if (extent === undefined && asset.queryFootprint.length > 0) {
    // A lake or river covers its own footprint, not a default ocean square.
    let minX = Number.POSITIVE_INFINITY;
    let minZ = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxZ = Number.NEGATIVE_INFINITY;
    for (const point of asset.queryFootprint) {
      minX = Math.min(minX, point[0]);
      maxX = Math.max(maxX, point[0]);
      minZ = Math.min(minZ, point[1]);
      maxZ = Math.max(maxZ, point[1]);
    }
    body.minX = minX + x;
    body.maxX = maxX + x;
    body.minZ = minZ + z;
    body.maxZ = maxZ + z;
  } else {
    const halfX = (extent?.[0] ?? 512) * 0.5;
    const halfZ = (extent?.[1] ?? 512) * 0.5;
    const cx = (asset.oceanCenterM?.[0] ?? 0) + x;
    const cz = (asset.oceanCenterM?.[1] ?? 0) + z;
    body.minX = cx - halfX;
    body.maxX = cx + halfX;
    body.minZ = cz - halfZ;
    body.maxZ = cz + halfZ;
  }
}

/**
 * Coordinates Wave M2B-3 advanced render subsystems on `KernelRenderHost`:
 * WaterAdvanced, VolumetricCloud, SubsurfaceScatter, OIT, StereoComposite, and PCSS.
 */
export class EcsSubsystemsSync {
  private waterHandle: WaterAdvancedKernelFeatureHandle | undefined;
  private waterEnabled = false;
  private waterLevel = 0;
  private waterBodyCount = 0;
  private waterBodiesDropped = 0;
  private readonly waterBodies: SyncedWaterBody[] = [];
  private readonly publishedWaterBodies: Array<{
    level: number;
    waveAmplitude: number;
    waves: Float32Array;
    waveCount: number;
    flowXZ: [number, number];
    boundsMinXZ: [number, number];
    boundsMaxXZ: [number, number];
  }> = [];

  private cloudSync = new EcsCloudSync();

  private sssHandle: SubsurfaceScatterKernelFeatureHandle | undefined;
  private sssEnabled = false;

  private oitHandle: OitCompositeKernelFeatureHandle | undefined;
  private oitEnabled = false;
  private oitTriangleCount = 0;
  private oitRequestedMode: 'sorted' | 'weighted-blended' = 'sorted';
  private oitAccumulatedDrawCount = 0;
  private oitSortedDrawCount = 0;

  private stereoHandle: StereoCompositeKernelFeatureHandle | undefined;
  private stereoEnabled = false;
  private stereoLayout: 0 | 1 | 2 = 0;
  private stereoLeftTexId: TextureId | undefined;
  private stereoLeftW = 0;
  private stereoLeftH = 0;

  private pcssHandle: PcssContactShadowKernelFeatureHandle | undefined;
  private pcssEnabled = false;

  private lightShaftsHandle: LightShaftsKernelFeatureHandle | undefined;
  private lightShaftsEnabled = false;

  private msaaSampleCount: 1 | 4 = 1;

  private readonly matScratch = new Float32Array(16);
  private cachedMaterialRegistry: AssetRegistryLike | undefined;
  private readonly materialInfoCache = new Map<number, CachedMaterialSubsystemInfo>();
  private readonly fallbackFrameMaterialInfoCache = new Map<
    number,
    CachedMaterialSubsystemInfo | undefined
  >();

  private readMaterialSubsystemInfo(
    registry: AssetRegistryLike,
    handle: AssetHandle,
  ): CachedMaterialSubsystemInfo | undefined {
    const key = Number(handle);
    if (typeof registry.revision === 'function' && !hasCustomSnapshotOverride(registry)) {
      if (this.cachedMaterialRegistry !== registry) {
        this.cachedMaterialRegistry = registry;
        this.materialInfoCache.clear();
      }
      const revRes = registry.revision(handle);
      if (!revRes.ok) {
        this.materialInfoCache.delete(key);
        return undefined;
      }
      const cached = this.materialInfoCache.get(key);
      if (cached !== undefined && cached.revision === revRes.value) {
        return cached;
      }
      const mat = readAsset<MaterialAsset>(registry, handle);
      if (mat === undefined) {
        this.materialInfoCache.delete(key);
        return undefined;
      }
      const info: CachedMaterialSubsystemInfo = {
        revision: revRes.value,
        subsurface: readSubsurfaceMaterialParams(mat),
        translucentColor: readMaterialTranslucentColor(mat),
        additiveOrSpecialBlend: isAdditiveOrSpecialBlend(mat),
      };
      if (this.materialInfoCache.size >= MAX_CACHED_SUBSYSTEM_MATERIALS) {
        this.materialInfoCache.clear();
      }
      this.materialInfoCache.set(key, info);
      return info;
    }
    if (this.fallbackFrameMaterialInfoCache.has(key)) {
      return this.fallbackFrameMaterialInfoCache.get(key);
    }
    const mat = readAsset<MaterialAsset>(registry, handle);
    const info =
      mat === undefined
        ? undefined
        : {
            revision: 0,
            subsurface: readSubsurfaceMaterialParams(mat),
            translucentColor: readMaterialTranslucentColor(mat),
            additiveOrSpecialBlend: isAdditiveOrSpecialBlend(mat),
          };
    this.fallbackFrameMaterialInfoCache.set(key, info);
    return info;
  }

  /**
   * Synchronizes all Wave M2B-3/M2B-4 subsystems for the current frame.
   * Returns an optionally adjusted main-display camera (4x MSAA sampleCount and/or StereoCamera right-eye offset).
   */
  sync(
    world: World,
    assets: KernelAssetApi & KernelOwnedAssetApi,
    host: SubsystemsHostAdapter,
    ctx: SubsystemsFrameContext,
  ): KernelStandardCameraInput {
    this.fallbackFrameMaterialInfoCache.clear();
    try {
      const registry = getWorldRegistry(world);
      const sun = extractPrimarySun(world);
      this.syncWaterAdvanced(world, registry, host, sun.towardSun);
      this.cloudSync.sync(world, host, sun, skylightRadiance(ctx.skylight));
      this.syncSubsurface(registry, host, ctx.materialUse, ctx.renderPath);
      this.syncOit(world, registry, host, ctx);
      this.syncPcss(host, sun);
      this.syncLightShafts(world, host, sun);
      this.msaaSampleCount = resolveCameraMsaaSampleCount(world);
      const camWithMsaa =
        this.msaaSampleCount === 4 && ctx.camera.sampleCount === undefined
          ? { ...ctx.camera, sampleCount: 4 as const }
          : ctx.camera;
      return this.syncStereo(world, assets, host, { ...ctx, camera: camWithMsaa });
    } finally {
      this.fallbackFrameMaterialInfoCache.clear();
    }
  }

  private syncWaterAdvanced(
    world: World,
    registry: AssetRegistryLike | undefined,
    host: SubsystemsHostAdapter,
    towardSun: readonly [number, number, number],
  ): void {
    const bodies = this.waterBodies;
    let count = 0;
    let visible = 0;
    const q = world.query({ read: [WaterBodyInstance], optional: [Transform, GlobalTransform] });
    if (q.ok && registry !== undefined) {
      q.value.forEach((row) => {
        const asset = readAsset<WaterBodyAsset>(registry, row.get(WaterBodyInstance).body);
        if (asset === undefined || asset.renderOptions?.visible === false) return;
        visible++;
        if (count === MAX_WATER_ADVANCED_BODIES) return;
        writePoseMatrixAt(row.get(GlobalTransform), row.get(Transform), this.matScratch, 0);
        const x = Number(this.matScratch[12]);
        const z = Number(this.matScratch[14]);
        const body = bodies[count] ?? {
          ...EMPTY_WATER_BODY,
          waves: new Float32Array(MAX_WATER_ADVANCED_WAVES * 5),
        };
        bodies[count] = body;
        count++;
        body.priority = asset.overlapPriority;
        body.ocean = asset.type === 'ocean';
        body.level = asset.baseHeightM + (asset.heightOffsetM ?? 0) + Number(this.matScratch[13]);
        body.waveAmplitude = Math.max(0.02, Math.min(1.5, asset.maxWaveHeightM ?? 0.2)) * 0.35;
        const waves = host.waterBodyWaves?.(Number(row.entity)) ?? [];
        writeLargestWaves(body, waves);
        writeWaterBodyFlow(body, asset);
        writeWaterBodyBounds(body, asset, x, z);
      });
    }
    const found = count > 0;

    if (found && registry !== undefined) {
      // An ocean fills its water zone, and so does a body that is alone in the scene.
      const zq = world.query({ read: [WaterZoneInstance] });
      if (zq.ok) {
        zq.value.forEach((row) => {
          const z = readAsset<WaterZoneAsset>(registry, row.get(WaterZoneInstance).zone);
          if (z === undefined) return;
          for (let index = 0; index < count; index++) {
            const body = bodies[index] as SyncedWaterBody;
            if (!body.ocean && count > 1) continue;
            body.minX = Math.min(body.minX, -z.extentM.spanXM * 0.5);
            body.maxX = Math.max(body.maxX, z.extentM.spanXM * 0.5);
            body.minZ = Math.min(body.minZ, -z.extentM.spanZM * 0.5);
            body.maxZ = Math.max(body.maxZ, z.extentM.spanZM * 0.5);
          }
        });
      }
    }
    // Overlap order: higher priority first, then the higher surface, so a lake above sea level
    // wins inside an ocean's bounds. Insertion sort over at most eight rows.
    for (let index = 1; index < count; index++) {
      const body = bodies[index] as SyncedWaterBody;
      let at = index;
      while (at > 0) {
        const before = bodies[at - 1] as SyncedWaterBody;
        if (
          before.priority > body.priority ||
          (before.priority === body.priority && before.level >= body.level)
        )
          break;
        bodies[at] = before;
        at--;
      }
      bodies[at] = body;
    }
    const published = this.publishedWaterBodies;
    published.length = count;
    for (let index = 0; index < count; index++) {
      const body = bodies[index] as SyncedWaterBody;
      const row = published[index] ?? {
        level: 0,
        waveAmplitude: 0,
        waves: body.waves,
        waveCount: 0,
        flowXZ: [0, 0],
        boundsMinXZ: [0, 0],
        boundsMaxXZ: [0, 0],
      };
      published[index] = row;
      row.level = body.level;
      row.waveAmplitude = body.waveAmplitude;
      row.waves = body.waves;
      row.waveCount = body.waveCount;
      row.flowXZ[0] = body.flowX;
      row.flowXZ[1] = body.flowZ;
      row.boundsMinXZ[0] = body.minX;
      row.boundsMinXZ[1] = body.minZ;
      row.boundsMaxXZ[0] = body.maxX;
      row.boundsMaxXZ[1] = body.maxZ;
    }

    this.waterLevel = found ? (bodies[0] as SyncedWaterBody).level : 0;
    this.waterBodyCount = count;
    this.waterBodiesDropped = visible - count;
    if (found && this.waterHandle === undefined) {
      const created = host.enableWaterAdvanced({ enabled: true });
      if (created.ok) {
        this.waterHandle = created.value;
        this.waterEnabled = true;
      }
    }
    if (this.waterHandle === undefined) return;
    this.waterHandle.setParams({
      active: found,
      bodies: published,
      sunDirection: towardSun,
      aboveWaterSurfaceHandled: true,
    });
    if (this.waterEnabled !== found) {
      host.setFeatureEnabled(this.waterHandle.featureName, found);
      this.waterEnabled = found;
    }
  }

  private syncSubsurface(
    registry: AssetRegistryLike | undefined,
    host: SubsystemsHostAdapter,
    materialUse: MaterialUseIndex,
    renderPath?: 'forward' | 'deferred',
  ): void {
    let found:
      | {
          readonly radiusPx: number;
          readonly profileRgb: readonly [number, number, number];
          readonly strength: number;
        }
      | undefined;
    if (registry !== undefined && renderPath !== 'forward') {
      // The first rendered material with a subsurface profile drives the shared pass.
      for (const key of materialUse.materials()) {
        const info = this.readMaterialSubsystemInfo(registry, key as unknown as AssetHandle);
        if (info?.subsurface !== undefined) {
          found = info.subsurface;
          break;
        }
      }
    }

    const active = found !== undefined;
    if (active && this.sssHandle === undefined) {
      const created = host.enableSubsurfaceScatter({ enabled: true });
      if (created.ok) {
        this.sssHandle = created.value;
        this.sssEnabled = true;
      }
    }
    if (this.sssHandle === undefined) return;
    this.sssHandle.setParams(
      found !== undefined
        ? {
            active: true,
            radiusPx: found.radiusPx,
            profileRgb: found.profileRgb,
            strength: found.strength,
          }
        : { active: false },
    );
    if (this.sssEnabled !== active) {
      host.setFeatureEnabled(this.sssHandle.featureName, active);
      this.sssEnabled = active;
    }
  }

  /**
   * Translucent entities left in the sorted pass: every one when no camera asks for weighted
   * blending, otherwise those with additive or special blending.
   */
  private countSortedTranslucent(
    registry: AssetRegistryLike,
    materialUse: MaterialUseIndex,
    wantOit: boolean,
  ): number {
    let sortedDraws = 0;
    for (const key of materialUse.materials()) {
      const users = materialUse.usersOfFirstSlot(key);
      if (users.size === 0) continue;
      const info = this.readMaterialSubsystemInfo(registry, key as unknown as AssetHandle);
      if (info?.translucentColor === undefined) continue;
      if (!wantOit || info.additiveOrSpecialBlend) sortedDraws += users.size;
    }
    return sortedDraws;
  }

  /** Weighted blending draws exactly the entities claimed away from the sorted pass. */
  private accumulateClaimedTriangles(
    world: World,
    registry: AssetRegistryLike,
    claimed: ReadonlySet<EntityHandle> | undefined,
    packed: number[],
  ): number {
    if (claimed === undefined) return 0;
    let accumulatedDraws = 0;
    for (const entity of claimed) {
      const renderer = world.get(entity, MeshRenderer);
      const filter = world.get(entity, MeshFilter);
      const local = world.get(entity, Transform);
      if (!renderer.ok || !filter.ok || !local.ok) continue;
      const matHandle = renderer.value.materials[0];
      if (matHandle === undefined) continue;
      const info = this.readMaterialSubsystemInfo(registry, matHandle as unknown as AssetHandle);
      const rgba = info?.translucentColor;
      const mesh = readAsset<MeshAsset>(registry, filter.value.assetHandle);
      if (rgba === undefined || mesh === undefined) continue;
      accumulatedDraws += 1;
      const global = world.get(entity, GlobalTransform);
      writePoseMatrixAt(global.ok ? global.value : undefined, local.value, this.matScratch, 0);
      appendWorldTrianglesForOit(mesh, this.matScratch, rgba, packed);
    }
    return accumulatedDraws;
  }

  private syncOit(
    world: World,
    registry: AssetRegistryLike | undefined,
    host: SubsystemsHostAdapter,
    ctx: SubsystemsFrameContext,
  ): void {
    let wantOit = false;
    const camQ = world.query({ read: [Camera] });
    if (camQ.ok) {
      camQ.value.forEach((row) => {
        if (row.get(Camera).transparency === TRANSPARENCY_WEIGHTED_BLENDED) {
          wantOit = true;
        }
      });
    }
    this.oitRequestedMode = wantOit ? 'weighted-blended' : 'sorted';

    const packed: number[] = [];
    let accumulatedDraws = 0;
    let sortedDraws = 0;
    if (registry !== undefined) {
      sortedDraws = this.countSortedTranslucent(registry, ctx.materialUse, wantOit);
      accumulatedDraws = this.accumulateClaimedTriangles(
        world,
        registry,
        ctx.oitClaimedEntities,
        packed,
      );
    }

    this.oitAccumulatedDrawCount = accumulatedDraws;
    this.oitSortedDrawCount = sortedDraws;

    const vertexCount = Math.floor(packed.length / OIT_VERTEX_FLOATS);
    this.oitTriangleCount = Math.floor(vertexCount / 3);
    const active = wantOit && vertexCount >= 3;
    if (active && this.oitHandle === undefined) {
      const created = host.enableOit({ enabled: true });
      if (created.ok) {
        this.oitHandle = created.value;
        this.oitEnabled = true;
      }
    }
    if (this.oitHandle === undefined) return;
    if (active) {
      this.oitHandle.setTriangles(new Float32Array(packed), vertexCount, {
        fog: ctx.fog,
        exposure: ctx.camera.exposure ?? 1.0,
      });
    } else {
      this.oitHandle.clear();
    }
    if (this.oitEnabled !== active) {
      host.setFeatureEnabled(this.oitHandle.featureName, active);
      this.oitEnabled = active;
    }
  }

  private syncPcss(host: SubsystemsHostAdapter, sun: ReturnType<typeof extractPrimarySun>): void {
    const isMedium = sun.shadowFilter === DirectionalShadowFilterValue.pcssMedium;
    const isHigh = sun.shadowFilter === DirectionalShadowFilterValue.pcssHigh;
    const want = sun.found && sun.castShadow && (isMedium || isHigh);

    if (want && this.pcssHandle === undefined) {
      const created = host.enablePcssContactShadow({ enabled: true });
      if (created.ok) {
        this.pcssHandle = created.value;
        this.pcssEnabled = true;
      }
    }
    if (this.pcssHandle === undefined) return;
    this.pcssHandle.setParams({
      active: want,
      sunDirection: sun.towardSun,
      sunSourceRadius: sunSourceRadiusOf(sun.sourceAngle),
      intensity: Math.min(0.75, Math.max(0.15, sun.shadowIntensity * 0.55)),
      qualityPreset: isHigh ? 'high' : 'medium',
    });
    if (this.pcssEnabled !== want) {
      host.setFeatureEnabled(this.pcssHandle.featureName, want);
      this.pcssEnabled = want;
    }
  }

  private ensureStereoLeftTexture(
    assets: KernelAssetApi & KernelOwnedAssetApi,
    width: number,
    height: number,
  ): TextureId | undefined {
    if (
      this.stereoLeftTexId !== undefined &&
      this.stereoLeftW === width &&
      this.stereoLeftH === height
    ) {
      return this.stereoLeftTexId;
    }
    if (this.stereoLeftTexId !== undefined) {
      assets.destroyTexture(this.stereoLeftTexId);
      this.stereoLeftTexId = undefined;
    }
    const created = assets.createTexture({
      width,
      height,
      format: TEXTURE_FORMAT_RGBA8_UNORM,
      usage: GPU_TEX_USAGE_RENDER_SAMPLE,
      label: 'ecs.stereo.left-eye',
    });
    if (!created.ok) return undefined;
    this.stereoLeftTexId = created.value;
    this.stereoLeftW = width;
    this.stereoLeftH = height;
    return created.value;
  }

  private syncStereo(
    world: World,
    assets: KernelAssetApi & KernelOwnedAssetApi,
    host: SubsystemsHostAdapter,
    ctx: SubsystemsFrameContext,
  ): KernelStandardCameraInput {
    let found = false;
    let outCamera = ctx.camera;

    const q = world.query({
      read: [Camera, StereoCamera],
      optional: [Transform, GlobalTransform],
    });
    if (q.ok) {
      q.value.forEach((row) => {
        if (found) return;
        const cam = row.get(Camera);
        const stereo = row.get(StereoCamera);
        if (cam.projection !== CAMERA_PROJECTION_PERSPECTIVE) return;
        if (!(stereo.eyeSeparation >= 0) || !(stereo.convergence > cam.near)) return;
        found = true;

        const layout: 0 | 1 | 2 =
          stereo.layout === StereoLayoutValue['top-bottom']
            ? 1
            : stereo.layout === StereoLayoutValue.anaglyph
              ? 2
              : 0;
        this.stereoLayout = layout;
        const eyeW = layout === 0 ? Math.max(1, ctx.width >>> 1) : ctx.width;
        const eyeH = layout === 1 ? Math.max(1, ctx.height >>> 1) : ctx.height;
        const leftTexId = this.ensureStereoLeftTexture(assets, eyeW, eyeH);
        if (leftTexId === undefined) return;

        writePoseMatrixAt(row.get(GlobalTransform), row.get(Transform), this.matScratch, 0);
        const fov = cam.fov > 0 ? cam.fov : Math.PI / 3;
        const aspect = eyeW / Math.max(eyeH, 1);
        const leftCam = buildStereoEyeCamera(
          ctx.camera,
          this.matScratch,
          'left',
          stereo.eyeSeparation,
          stereo.convergence,
          fov,
          aspect,
        );
        const rightCam = buildStereoEyeCamera(
          ctx.camera,
          this.matScratch,
          'right',
          stereo.eyeSeparation,
          stereo.convergence,
          fov,
          aspect,
        );

        if (this.stereoHandle !== undefined && this.stereoEnabled) {
          host.setFeatureEnabled(this.stereoHandle.featureName, false);
          this.stereoEnabled = false;
        }
        host.renderLeftEyeCapture({
          width: eyeW,
          height: eyeH,
          camera: leftCam,
          lights: ctx.lights,
          skylight: ctx.skylight,
          fog: ctx.fog,
          skybox: ctx.skybox,
          envBinding: ctx.envBinding,
          outputTextureId: leftTexId,
          deltaSeconds: ctx.deltaSeconds,
          elapsedSeconds: ctx.elapsedSeconds,
        });

        if (this.stereoHandle === undefined) {
          const created = host.enableStereoComposite({
            outputFormat: host.outputFormat,
            enabled: true,
          });
          if (created.ok) {
            this.stereoHandle = created.value;
            this.stereoEnabled = true;
          }
        }
        if (this.stereoHandle !== undefined) {
          this.stereoHandle.setParams({
            active: true,
            leftEyeTextureId: leftTexId,
            layout,
            swapEyes: stereo.swapEyes === true,
          });
          if (!this.stereoEnabled) {
            host.setFeatureEnabled(this.stereoHandle.featureName, true);
            this.stereoEnabled = true;
          }
        }
        outCamera = rightCam;
      });
    }

    if (!found && this.stereoHandle !== undefined && this.stereoEnabled) {
      this.stereoHandle.setParams({
        active: false,
        leftEyeTextureId: undefined,
        layout: 0,
        swapEyes: false,
      });
      host.setFeatureEnabled(this.stereoHandle.featureName, false);
      this.stereoEnabled = false;
    }
    return outCamera;
  }

  private syncLightShafts(
    world: World,
    host: SubsystemsHostAdapter,
    sun: ReturnType<typeof extractPrimarySun>,
  ): void {
    let resolved:
      | {
          readonly intensity: number;
          readonly threshold: number;
          readonly maxBrightness: number;
          readonly falloffRadius: number;
          readonly occlusionDepthRange: number;
          readonly samples: number;
          readonly tint: readonly [number, number, number];
        }
      | undefined;

    if (sun.found) {
      const q = world.query({ read: [Camera, LightShafts] });
      if (q.ok) {
        q.value.forEach((row) => {
          if (resolved !== undefined) return;
          const res = resolveLightShafts(row.get(LightShafts));
          if (res.ok && res.value !== undefined) {
            resolved = res.value;
          }
        });
      }
    }

    const active = resolved !== undefined;
    if (active && this.lightShaftsHandle === undefined && host.enableLightShafts !== undefined) {
      const created = host.enableLightShafts({ enabled: true });
      if (created.ok) {
        this.lightShaftsHandle = created.value;
        this.lightShaftsEnabled = true;
      }
    }
    if (this.lightShaftsHandle === undefined) return;
    this.lightShaftsHandle.setParams(
      resolved !== undefined
        ? {
            active: true,
            towardSun: sun.towardSun,
            intensity: resolved.intensity,
            threshold: resolved.threshold,
            maxBrightness: resolved.maxBrightness,
            falloffRadius: resolved.falloffRadius,
            occlusionDepthRange: resolved.occlusionDepthRange,
            samples: resolved.samples,
            tint: resolved.tint,
          }
        : { active: false },
    );
    if (this.lightShaftsEnabled !== active) {
      host.setFeatureEnabled(this.lightShaftsHandle.featureName, active);
      this.lightShaftsEnabled = active;
    }
  }

  getStatus(): SubsystemsSyncStatus {
    return {
      waterAdvancedActive: this.waterEnabled,
      waterLevel: this.waterLevel,
      waterBodies: this.waterBodyCount,
      waterBodiesDropped: this.waterBodiesDropped,
      volumetricCloudActive: this.cloudSync.status().active,
      volumetricCloud: this.cloudSync.status(),
      subsurfaceActive: this.sssEnabled,
      oitActive: this.oitEnabled,
      oitTriangleCount: this.oitTriangleCount,
      oitRequestedMode: this.oitRequestedMode,
      oitAccumulatedDrawCount: this.oitAccumulatedDrawCount,
      oitSortedDrawCount: this.oitSortedDrawCount,
      stereoActive: this.stereoEnabled,
      stereoLayout: this.stereoLayout,
      pcssActive: this.pcssEnabled,
      lightShaftsActive: this.lightShaftsEnabled,
      msaaSampleCount: this.msaaSampleCount,
    };
  }

  dispose(assets: KernelAssetApi & KernelOwnedAssetApi): void {
    if (this.stereoLeftTexId !== undefined) {
      assets.destroyTexture(this.stereoLeftTexId);
      this.stereoLeftTexId = undefined;
    }
    this.stereoLeftW = 0;
    this.stereoLeftH = 0;
    this.waterHandle = undefined;
    this.waterEnabled = false;
    this.cloudSync = new EcsCloudSync();
    this.sssHandle = undefined;
    this.sssEnabled = false;
    this.oitHandle = undefined;
    this.oitEnabled = false;
    this.oitTriangleCount = 0;
    this.oitRequestedMode = 'sorted';
    this.oitAccumulatedDrawCount = 0;
    this.oitSortedDrawCount = 0;
    this.stereoHandle = undefined;
    this.stereoEnabled = false;
    this.pcssHandle = undefined;
    this.pcssEnabled = false;
    this.lightShaftsHandle = undefined;
    this.lightShaftsEnabled = false;
    this.msaaSampleCount = 1;
    this.cachedMaterialRegistry = undefined;
    this.materialInfoCache.clear();
    this.fallbackFrameMaterialInfoCache.clear();
  }
}
