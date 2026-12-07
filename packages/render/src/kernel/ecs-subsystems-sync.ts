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
  type VolumetricCloudKernelFeatureHandle,
  type VolumetricCloudKernelFeatureOptions,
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
import { VolumetricCloudLayer } from '../components/volumetric-cloud-layer';
import type { EcsEnvFrameBinding } from './ecs-env-sync';
import { writePoseMatrixAt } from './ecs-extract';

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

export interface SubsystemsFrameContext {
  readonly width: number;
  readonly height: number;
  readonly camera: KernelStandardCameraInput;
  readonly lights: readonly KernelStandardLightInput[];
  readonly skylight?: KernelStandardSkylightInput | undefined;
  readonly fog?: KernelStandardFogInput | undefined;
  readonly skybox?: KernelStandardSkyboxInput | undefined;
  readonly envBinding: EcsEnvFrameBinding;
  readonly deltaSeconds?: number | undefined;
  readonly elapsedSeconds?: number | undefined;
}

export interface SubsystemsHostAdapter {
  readonly outputFormat: GPUTextureFormat;
  enableWaterAdvanced(
    options?: WaterAdvancedKernelFeatureOptions,
  ): Result<WaterAdvancedKernelFeatureHandle, KernelError>;
  enableVolumetricCloud(
    options?: VolumetricCloudKernelFeatureOptions,
  ): Result<VolumetricCloudKernelFeatureHandle, KernelError>;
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
  readonly waterLevel: number;
  readonly volumetricCloudActive: boolean;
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

/**
 * Coordinates Wave M2B-3 advanced render subsystems on `KernelRenderHost`:
 * WaterAdvanced, VolumetricCloud, SubsurfaceScatter, OIT, StereoComposite, and PCSS.
 */
export class EcsSubsystemsSync {
  private waterHandle: WaterAdvancedKernelFeatureHandle | undefined;
  private waterEnabled = false;
  private waterLevel = 0;

  private cloudHandle: VolumetricCloudKernelFeatureHandle | undefined;
  private cloudEnabled = false;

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
      const rev = revRes.value;
      const cached = this.materialInfoCache.get(key);
      if (cached !== undefined && cached.revision === rev) {
        return cached;
      }
      const mat = readAsset<MaterialAsset>(registry, handle);
      const info: CachedMaterialSubsystemInfo =
        mat === undefined
          ? {
              revision: rev,
              subsurface: undefined,
              translucentColor: undefined,
              additiveOrSpecialBlend: false,
            }
          : {
              revision: rev,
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
    const info: CachedMaterialSubsystemInfo | undefined =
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
      this.syncVolumetricCloud(world, host, sun);
      this.syncSubsurface(world, registry, host);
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
    let found = false;
    let levelY = 0;
    let maxWave = 0.2;
    let minX = -256;
    let minZ = -256;
    let maxX = 256;
    let maxZ = 256;

    const q = world.query({ read: [WaterBodyInstance], optional: [Transform, GlobalTransform] });
    if (q.ok && registry !== undefined) {
      q.value.forEach((row) => {
        if (found) return;
        const asset = readAsset<WaterBodyAsset>(registry, row.get(WaterBodyInstance).body);
        if (asset === undefined || asset.renderOptions?.visible === false) return;
        writePoseMatrixAt(row.get(GlobalTransform), row.get(Transform), this.matScratch, 0);
        found = true;
        levelY = asset.baseHeightM + (asset.heightOffsetM ?? 0) + Number(this.matScratch[13]);
        maxWave = Math.max(0.02, Math.min(1.5, asset.maxWaveHeightM ?? 0.2));
        const halfX = (asset.oceanExtentM?.[0] ?? 512) * 0.5;
        const halfZ = (asset.oceanExtentM?.[1] ?? 512) * 0.5;
        const cx = (asset.oceanCenterM?.[0] ?? 0) + Number(this.matScratch[12]);
        const cz = (asset.oceanCenterM?.[1] ?? 0) + Number(this.matScratch[14]);
        minX = cx - halfX;
        maxX = cx + halfX;
        minZ = cz - halfZ;
        maxZ = cz + halfZ;
      });
    }

    if (found && registry !== undefined) {
      const zq = world.query({ read: [WaterZoneInstance] });
      if (zq.ok) {
        zq.value.forEach((row) => {
          const z = readAsset<WaterZoneAsset>(registry, row.get(WaterZoneInstance).zone);
          if (z === undefined) return;
          minX = Math.min(minX, -z.extentM.spanXM * 0.5);
          maxX = Math.max(maxX, z.extentM.spanXM * 0.5);
          minZ = Math.min(minZ, -z.extentM.spanZM * 0.5);
          maxZ = Math.max(maxZ, z.extentM.spanZM * 0.5);
        });
      }
    }

    this.waterLevel = levelY;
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
      waterLevel: levelY,
      waveAmplitude: maxWave * 0.35,
      boundsMinXZ: [minX, minZ],
      boundsMaxXZ: [maxX, maxZ],
      sunDirection: towardSun,
      aboveWaterSurfaceHandled: true,
    });
    if (this.waterEnabled !== found) {
      host.setFeatureEnabled(this.waterHandle.featureName, found);
      this.waterEnabled = found;
    }
  }

  private syncVolumetricCloud(
    world: World,
    host: SubsystemsHostAdapter,
    sun: ReturnType<typeof extractPrimarySun>,
  ): void {
    let found = false;
    let bottom = 5000;
    let thickness = 10000;
    let extinction = 0.0012;
    let coverage = 0.15;
    let stopT = 0.005;
    let wind: readonly [number, number, number] = [0, 0, 0];
    let phaseG = 0.15;
    let phaseG2 = -0.2;
    let phaseBlend = 0;
    let msContrib = 0.5;
    let msOcc = 0.5;

    const q = world.query({ read: [VolumetricCloudLayer] });
    if (q.ok) {
      q.value.forEach((row) => {
        if (found) return;
        const c = row.get(VolumetricCloudLayer);
        if (!c.enabled) return;
        found = true;
        bottom = c.bottomMeters;
        thickness = c.thicknessMeters;
        extinction = c.extinctionOverridePerMeter > 0 ? c.extinctionOverridePerMeter : 0.0012;
        coverage = c.coverageBias >= -1 && c.coverageBias <= 1 ? c.coverageBias : 0.15;
        stopT = c.stopTransmittance;
        wind = [
          Number(c.windOffsetMeters[0]),
          Number(c.windOffsetMeters[1]),
          Number(c.windOffsetMeters[2]),
        ];
        phaseG = c.phaseG;
        phaseG2 = c.phaseG2;
        phaseBlend = c.phaseBlend;
        msContrib = c.msContribution;
        msOcc = c.msOcclusion;
      });
    }

    if (found && this.cloudHandle === undefined) {
      const created = host.enableVolumetricCloud({ enabled: true });
      if (created.ok) {
        this.cloudHandle = created.value;
        this.cloudEnabled = true;
      }
    }
    if (this.cloudHandle === undefined) return;
    this.cloudHandle.setParams({
      active: found,
      bottomMeters: bottom,
      thicknessMeters: thickness,
      extinction,
      coverageBias: coverage,
      stopTransmittance: stopT,
      windOffsetMeters: wind,
      phaseG,
      phaseG2,
      phaseBlend,
      msContribution: msContrib,
      msOcclusion: msOcc,
      sunDirection: sun.towardSun,
      sunColor: sun.color,
      sunIntensity: sun.intensity,
    });
    if (this.cloudEnabled !== found) {
      host.setFeatureEnabled(this.cloudHandle.featureName, found);
      this.cloudEnabled = found;
    }
  }

  private syncSubsurface(
    world: World,
    registry: AssetRegistryLike | undefined,
    host: SubsystemsHostAdapter,
  ): void {
    let found:
      | {
          readonly radiusPx: number;
          readonly profileRgb: readonly [number, number, number];
          readonly strength: number;
        }
      | undefined;
    if (registry !== undefined) {
      const q = world.query({ read: [MeshRenderer], optional: [Visibility] });
      if (q.ok) {
        q.value.forEach((row) => {
          if (found !== undefined) return;
          const vis = row.get(Visibility);
          if (vis !== undefined && vis.state === VisibilityStateValue.hidden) return;
          const mats = row.get(MeshRenderer).materials;
          for (let i = 0; i < mats.length; i++) {
            const mh = mats[i];
            if (mh === undefined || Number(mh) === 0) continue;
            const info = this.readMaterialSubsystemInfo(registry, mh as unknown as AssetHandle);
            if (info?.subsurface !== undefined) {
              found = info.subsurface;
              return;
            }
          }
        });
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

    let sortedDraws = 0;
    if (!wantOit) {
      if (registry !== undefined) {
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
            const info = this.readMaterialSubsystemInfo(
              registry,
              matHandle as unknown as AssetHandle,
            );
            if (info?.translucentColor === undefined) return;
            if (Number(row.get(MeshFilter).assetHandle) === 0) return;
            sortedDraws += 1;
          });
        }
      }
      this.oitAccumulatedDrawCount = 0;
      this.oitSortedDrawCount = sortedDraws;
      this.oitTriangleCount = 0;
      if (this.oitHandle === undefined) return;
      this.oitHandle.clear();
      if (this.oitEnabled) {
        host.setFeatureEnabled(this.oitHandle.featureName, false);
        this.oitEnabled = false;
      }
      return;
    }

    const packed: number[] = [];
    let accumulatedDraws = 0;
    if (registry !== undefined) {
      const meshQ = world.query({
        read: [MeshFilter, MeshRenderer, Transform],
        optional: [GlobalTransform, Visibility],
      });
      if (meshQ.ok) {
        meshQ.value.forEach((row) => {
          const vis = row.get(Visibility);
          if (vis !== undefined && vis.state === VisibilityStateValue.hidden) return;
          const matHandle = row.get(MeshRenderer).materials[0];
          if (matHandle === undefined || Number(matHandle) === 0) return;
          const info = this.readMaterialSubsystemInfo(
            registry,
            matHandle as unknown as AssetHandle,
          );
          if (info?.translucentColor === undefined) return;
          const meshHandle = row.get(MeshFilter).assetHandle;
          if (Number(meshHandle) === 0) return;
          if (info.additiveOrSpecialBlend) {
            sortedDraws += 1;
            return;
          }
          const mesh = readAsset<MeshAsset>(registry, meshHandle);
          if (mesh === undefined) return;
          accumulatedDraws += 1;
          writePoseMatrixAt(row.get(GlobalTransform), row.get(Transform), this.matScratch, 0);
          appendWorldTrianglesForOit(mesh, this.matScratch, info.translucentColor, packed);
        });
      }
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
      volumetricCloudActive: this.cloudEnabled,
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
    this.cloudHandle = undefined;
    this.cloudEnabled = false;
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
