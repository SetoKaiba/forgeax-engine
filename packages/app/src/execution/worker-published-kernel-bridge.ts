// Bridges split Render Worker `RenderPublicationMessage` frames, mesh residency,
// and closed-level row preparation onto unified `KernelRenderHost` via a
// worker-local mirror `World` bound to `createKernelCompatRenderer`'s assets.

import type { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { type EntityHandle, World } from '@forgeax/engine-ecs';
import { syncMirroredWorldTime } from '@forgeax/engine-ecs/internal';
import { meshAttributeWindow } from '@forgeax/engine-geometry';
import {
  ANTIALIAS_FXAA,
  ANTIALIAS_MSAA,
  ANTIALIAS_MSAA_FXAA,
  ANTIALIAS_NONE,
  ANTIALIAS_SMAA,
  ANTIALIAS_TAA,
  ANTIALIAS_TSR,
  BLOOM_DISABLED,
  BLOOM_ENABLED,
  CAMERA_PROJECTION_ORTHOGRAPHIC,
  CAMERA_PROJECTION_PERSPECTIVE,
  Camera,
  DynamicGeometryError,
  type FrameReceipt,
  Instances,
  Materials,
  MeshFilter,
  MeshRenderer,
  type PreparedPublishedMeshResidency,
  type PublishedMeshPreparation,
  type PublishedMeshPreparationOptions,
  type PublishedMeshTransferReservation,
  type PublishedRenderFrameInput,
  type RenderError,
  type Renderer,
  type RenderFeature,
  type RenderFrameInput,
  RenderPublicationError,
  type RenderPublicationIdentity,
  type RenderSceneBounds,
  type RenderWorldLease,
  setLightFunctionAtlasSettings,
  TONEMAP_ACES_FILMIC,
  TONEMAP_AGX,
  TONEMAP_CINEON,
  TONEMAP_LINEAR,
  TONEMAP_NEUTRAL,
  TONEMAP_NONE,
  TONEMAP_REINHARD,
  TONEMAP_REINHARD_EXTENDED,
  TONEMAP_UE_FILMIC,
  type ViewportHitRequest,
  Visibility,
  VisibilityStateValue,
} from '@forgeax/engine-render';
import {
  type ClosedLevelAssetHold,
  type ClosedLevelAssetPublication,
  decodeRenderPublication,
  INSTANCE_TRANSFORM_FLOATS,
  InstanceTransformReceiverStore,
  installPublicationPrograms,
  markWorldTransformsPrePropagated,
  type PublishedLevelMeshInput,
  type PublishedLevelPreparation,
  prepareAssetPatch,
  type RenderPublication,
  type StagedInstanceTransforms,
  StagedMeshSourceError,
  stagePublishedInstanceTransforms,
} from '@forgeax/engine-render/internal';
import { GlobalTransform, Transform } from '@forgeax/engine-scene';
import {
  type Asset,
  type AssetHandle,
  err,
  type MaterialAsset,
  type MeshAsset,
  ok,
  type Result,
} from '@forgeax/engine-types';
import {
  createWorkerGpuViewportHitController,
  type WorkerGpuHitMeshEntry,
} from './worker-gpu-viewport-hit';
import {
  buildPublishedMeshRendererData,
  extractPublishedEntityMaterialIds,
  hasUnmappedEmissiveTexture,
  type LocalTextureResolver,
  resolvePublishedEntityMaterials,
  resolvePublishedMaterialAsset,
  type SkinBindingResolver,
  sanitizePublishedMaterialForMirror,
  syncPublishedCameraEffects,
  syncPublishedEntityAuxComponents,
} from './worker-published-entity-sync';
import {
  publishedLightsSignature,
  remapPublishedMaterialHandles,
  replacePublishedLights,
} from './worker-published-env-sync';

type RenderPublicationMetadata = RenderPublication['metadata'];

const DEFAULT_DYNAMIC_GEOMETRY_BUDGET_BYTES = 256 * 1024 * 1024;
const IDENTITY_MAT4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/** Receiver-side level sync seam decoupled from legacy WeakMap access. */
export interface PublishedLevelHost {
  retainAsset(
    identity: RenderPublicationIdentity,
    asset: ClosedLevelAssetPublication,
  ): Result<ClosedLevelAssetHold, RenderPublicationError>;
  installPrograms(programs: RenderPublication['programs']): void;
  prepareLevel(input: PublishedLevelMeshInput): PublishedLevelPreparation;
}

export interface KernelPublishedRendererAdapterParams {
  readonly baseRenderer: Renderer;
  readonly assets: AssetRegistry;
  readonly identity: RenderPublicationIdentity;
  readonly dynamicGeometryMeshBudgetBytes?: number | undefined;
  readonly gpuDevice?: GPUDevice | undefined;
  readonly features?: readonly RenderFeature<unknown>[] | undefined;
}

export interface KernelPublishedRendererAdapter {
  readonly renderer: Renderer;
  readonly levelHost: PublishedLevelHost;
}

interface MirroredEntity {
  entity: EntityHandle | undefined;
  meshSourceHandle: number | undefined;
  publishedMaterialIds?: readonly number[] | undefined;
  localAabb: Float32Array | undefined;
  readonly worldMatrix: Float32Array;
  instances?:
    | NonNullable<RenderPublication['templates'][number]['snapshot']['instances']>
    | undefined;
}

interface PreparedMeshRecord {
  readonly key: string;
  readonly meshHandle: number;
  readonly revision: number;
  readonly bytes: number;
  readonly mesh: MeshAsset;
  readonly deviceGeneration: number;
  released: boolean;
}

function makeKernelPublicationError(
  reason: RenderPublicationError['detail']['reason'],
  subject: string,
): RenderError {
  return new RenderPublicationError({ reason, subject }) as unknown as RenderError;
}

function estimateMeshBytes(mesh: MeshAsset): number {
  let bytes = 0;
  const attrs = mesh.attributes as
    | Record<string, { readonly byteLength?: number } | undefined>
    | undefined;
  if (attrs !== undefined) {
    for (const attr of Object.values(attrs)) {
      if (attr !== undefined && typeof attr.byteLength === 'number') bytes += attr.byteLength;
    }
  }
  if (mesh.indices !== undefined && typeof mesh.indices.byteLength === 'number') {
    bytes += mesh.indices.byteLength;
  }
  return Math.max(1, bytes);
}

function readExplicitMeshAabb(mesh: MeshAsset): Float32Array | undefined {
  const bounds = (
    mesh as {
      readonly bounds?: {
        readonly min?: readonly [number, number, number];
        readonly max?: readonly [number, number, number];
      };
    }
  ).bounds;
  if (bounds?.min === undefined || bounds.max === undefined) return undefined;
  const out = new Float32Array([
    bounds.min[0],
    bounds.min[1],
    bounds.min[2],
    bounds.max[0],
    bounds.max[1],
    bounds.max[2],
  ]);
  for (let i = 0; i < 6; i++) {
    if (!Number.isFinite(out[i])) return undefined;
  }
  return bounds.min[0] <= bounds.max[0] &&
    bounds.min[1] <= bounds.max[1] &&
    bounds.min[2] <= bounds.max[2]
    ? out
    : undefined;
}

function computeLocalAabbFromMesh(mesh: MeshAsset): Float32Array | undefined {
  const explicit = readExplicitMeshAabb(mesh);
  if (explicit !== undefined) return explicit;
  const posWin = meshAttributeWindow(mesh, 'position');
  if (posWin === undefined || posWin.count < 1) return undefined;
  const { data, offset, stride, count } = posWin;
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < count; i++) {
    const base = offset + i * stride;
    const x = data[base] ?? 0;
    const y = data[base + 1] ?? 0;
    const z = data[base + 2] ?? 0;
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    minZ = Math.min(minZ, z);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
    maxZ = Math.max(maxZ, z);
  }
  if (!Number.isFinite(minX)) return undefined;
  return new Float32Array([minX, minY, minZ, maxX, maxY, maxZ]);
}

function numAt(values: ArrayLike<number>, index: number): number {
  return values[index] ?? 0;
}

function transformAabb(local: Float32Array, m: Float32Array): RenderSceneBounds {
  const min: [number, number, number] = [numAt(m, 12), numAt(m, 13), numAt(m, 14)];
  const max: [number, number, number] = [min[0], min[1], min[2]];
  for (let col = 0; col < 3; col++) {
    const cMin = numAt(local, col);
    const cMax = numAt(local, col + 3);
    for (let row = 0; row < 3; row++) {
      const basis = numAt(m, col * 4 + row);
      const a = basis * cMin;
      const b = basis * cMax;
      min[row] = numAt(min, row) + Math.min(a, b);
      max[row] = numAt(max, row) + Math.max(a, b);
    }
  }
  return { min, max } as unknown as RenderSceneBounds;
}

function sanitizePublishedMeshForMirror(mesh: MeshAsset): MeshAsset {
  const hasForeignDefault = mesh.materialSlots.some((slot) => slot.defaultMaterial !== undefined);
  const hasForeignLods = mesh.lods !== undefined && mesh.lods.length > 0;
  if (!hasForeignDefault && !hasForeignLods) return mesh;
  const materialSlots = hasForeignDefault
    ? mesh.materialSlots.map((slot) =>
        slot.defaultMaterial === undefined
          ? slot
          : {
              slotName: slot.slotName,
              ...(slot.sourceKey === undefined ? {} : { sourceKey: slot.sourceKey }),
            },
      )
    : mesh.materialSlots;
  if (!hasForeignLods) return { ...mesh, materialSlots };
  const { lods: _droppedLods, ...rest } = mesh;
  return { ...rest, materialSlots };
}

function sanitizePublishedAssetForMirror(value: Asset): Asset {
  const kind = (value as { readonly kind?: string }).kind;
  if (kind === 'mesh') {
    return sanitizePublishedMeshForMirror(value as MeshAsset);
  }
  if (kind === 'material') {
    return sanitizePublishedMaterialForMirror(value as MaterialAsset);
  }
  return value;
}

const PUBLISHED_TONEMAP_CODES: Readonly<Record<string, number>> = {
  none: TONEMAP_NONE,
  'reinhard-extended': TONEMAP_REINHARD_EXTENDED,
  reinhard: TONEMAP_REINHARD,
  linear: TONEMAP_LINEAR,
  cineon: TONEMAP_CINEON,
  'aces-filmic': TONEMAP_ACES_FILMIC,
  agx: TONEMAP_AGX,
  neutral: TONEMAP_NEUTRAL,
  'ue-filmic': TONEMAP_UE_FILMIC,
};

const PUBLISHED_ANTIALIAS_CODES: Readonly<Record<string, number>> = {
  none: ANTIALIAS_NONE,
  fxaa: ANTIALIAS_FXAA,
  msaa: ANTIALIAS_MSAA,
  taa: ANTIALIAS_TAA,
  smaa: ANTIALIAS_SMAA,
  tsr: ANTIALIAS_TSR,
  'msaa-fxaa': ANTIALIAS_MSAA_FXAA,
};

function encodePublishedTonemap(value: unknown): number | undefined {
  if (typeof value === 'number') return value;
  if (typeof value === 'string') return PUBLISHED_TONEMAP_CODES[value];
  return undefined;
}

function encodePublishedAntialias(value: unknown): number | undefined {
  if (typeof value === 'number') return value;
  if (typeof value === 'string') return PUBLISHED_ANTIALIAS_CODES[value];
  return undefined;
}

function encodePublishedBloom(value: unknown): number | undefined {
  if (typeof value === 'number') return value;
  if (value === 'on') return BLOOM_ENABLED;
  if (value === 'off') return BLOOM_DISABLED;
  return undefined;
}

function registerPublishedAsset(assets: AssetRegistry, value: Asset): AssetHandle | undefined {
  const created = assets.create(sanitizePublishedAssetForMirror(value) as never);
  return created.ok ? created.value : undefined;
}

function syncCameraEntity(
  world: World,
  existing: EntityHandle | undefined,
  metadata: RenderPublicationMetadata,
): EntityHandle | undefined {
  const cam = metadata.cameras[0];
  if (cam === undefined) {
    if (existing !== undefined) world.despawn(existing);
    return undefined;
  }
  const projection =
    cam.projection === 'orthographic'
      ? CAMERA_PROJECTION_ORTHOGRAPHIC
      : CAMERA_PROJECTION_PERSPECTIVE;
  const tonemap = encodePublishedTonemap(cam.tonemap);
  const bloom = encodePublishedBloom(cam.bloom);
  const antialias = encodePublishedAntialias(cam.antialias);
  const cameraData = {
    projection,
    fov: cam.fov,
    aspect: cam.aspect,
    near: cam.near,
    far: cam.far,
    left: cam.orthoLeft,
    right: cam.orthoRight,
    bottom: cam.orthoBottom,
    top: cam.orthoTop,
    clearColor: cam.clearColor,
    exposure: cam.exposure,
    whitePoint: cam.whitePoint,
    ...(typeof cam.autoAspect === 'boolean' ? { autoAspect: cam.autoAspect } : {}),
    ...(typeof cam.postProcessing === 'boolean' ? { postProcessing: cam.postProcessing } : {}),
    ...(tonemap !== undefined ? { tonemap } : {}),
    ...(bloom !== undefined ? { bloom } : {}),
    bloomThreshold: cam.bloomThreshold,
    bloomIntensity: cam.bloomIntensity,
    bloomSmoothWidth: cam.bloomSmoothWidth,
    bloomRadius: cam.bloomRadius,
    ...(antialias !== undefined ? { antialias } : {}),
    ...(typeof cam.cullMask === 'number' ? { cullMask: cam.cullMask } : {}),
    ...(typeof cam.output?.temperature === 'number' ? { temperature: cam.output.temperature } : {}),
    ...(typeof cam.output?.tint === 'number' ? { tint: cam.output.tint } : {}),
  };
  const camWorld =
    cam.world ??
    new Float32Array([
      1,
      0,
      0,
      0,
      0,
      1,
      0,
      0,
      0,
      0,
      1,
      0,
      cam.position[0] ?? 0,
      cam.position[1] ?? 0,
      cam.position[2] ?? 0,
      1,
    ]);
  const globalData = { world: camWorld, presentation: camWorld };
  if (existing !== undefined && world.hasComponent(existing, Camera)) {
    world.set(existing, Camera, cameraData as never);
    world.set(existing, GlobalTransform, globalData as never);
    syncPublishedCameraEffects(world, existing, cam);
    return existing;
  }
  const spawned = world.spawn(
    { component: Transform, data: {} as never },
    { component: GlobalTransform, data: globalData as never },
    { component: Camera, data: cameraData as never },
  );
  if (!spawned.ok) return undefined;
  syncPublishedCameraEffects(world, spawned.value, cam);
  return spawned.value;
}

function evaluatePublishedFeatureFeedback(
  packet: RenderPublication,
  features: ReadonlyMap<string, RenderFeature<unknown>>,
  frameNumber: number,
): readonly { readonly identity: string; readonly feedback: unknown }[] {
  if (packet.features.length === 0 || features.size === 0) return [];
  const results: { readonly identity: string; readonly feedback: unknown }[] = [];
  const planContext = {
    views: [
      {
        identity: 'main',
        render: true,
        width: 1,
        height: 1,
        frame: { frameNumber, width: 1, height: 1 },
        targets: [
          { name: 'color', kind: 'color', format: 'rgba16float', width: 1, height: 1 },
          { name: 'depth', kind: 'depth', format: 'depth32float', width: 1, height: 1 },
          { name: 'swapchain', kind: 'swapchain', format: 'bgra8unorm', width: 1, height: 1 },
        ],
      },
    ],
  };
  for (const row of packet.features) {
    if (row.failure !== undefined) continue;
    const feature = features.get(row.identity);
    if (feature === undefined || typeof feature.plan !== 'function') continue;
    try {
      const planned = feature.plan(row.data, planContext as never);
      if (planned.ok) {
        results.push({ identity: row.identity, feedback: planned.value.sourceFeedback });
      }
    } catch {
      // Feature plan exceptions are isolated from unrelated publication frames.
    }
  }
  return results;
}

/**
 * Wraps a `KernelCompatRendererHost`'s `Renderer` so split Render Worker
 * `PublishedRenderFrameInput` draws, mesh residency transfers, entity bounds,
 * and closed-level row staging execute on `KernelRenderHost`.
 */
export function createKernelPublishedRendererAdapter(
  params: KernelPublishedRendererAdapterParams,
): KernelPublishedRendererAdapter {
  const { baseRenderer, assets, identity } = params;
  const activeFeatures = new Map<string, RenderFeature<unknown>>(
    (params.features ?? []).map((feature) => [feature.identity, feature]),
  );
  const budgetBytes =
    params.dynamicGeometryMeshBudgetBytes ?? DEFAULT_DYNAMIC_GEOMETRY_BUDGET_BYTES;
  const mirrorWorld = new World();
  mirrorWorld.bindAssets(assets);
  markWorldTransformsPrePropagated(mirrorWorld);
  const attachRes = baseRenderer.attach(mirrorWorld);
  const mirrorLease: RenderWorldLease | undefined = attachRes.ok ? attachRes.value : undefined;

  let disposed = false;
  let acceptedRevision = 0;
  let lastDrawnFrameId = 0;
  let acceptedMetadata: RenderPublicationMetadata | undefined;
  let cameraEntity: EntityHandle | undefined;
  let lightEntities: EntityHandle[] = [];
  let lastLightSignature: string | undefined;
  let reservedBytes = 0;
  let preparedBytes = 0;

  const sourceAssetHandles = new Map<number, AssetHandle>();
  const sourceAssetValues = new Map<number, Asset>();
  const guidToSourceHandle = new Map<string, number>();
  const findByGuidHost = assets as unknown as {
    findByGuid?: (guid: string) => AssetHandle | undefined;
  };
  const prevFindByGuid = findByGuidHost.findByGuid?.bind(assets);
  findByGuidHost.findByGuid = (guid: string) => {
    const sh = guidToSourceHandle.get(guid.toLowerCase());
    if (sh !== undefined) {
      const mapped = sourceAssetHandles.get(sh);
      if (mapped !== undefined) return mapped;
    }
    return prevFindByGuid?.(guid);
  };
  const sourceAssetAabbs = new Map<number, Float32Array>();
  const publishedMaterialHandles = new Map<number, AssetHandle>();
  const publishedMaterialSourceHandles = new Map<number, number>();
  const aliasedMaterialIds = new Set<number>();
  const unmappedEmissiveMaterialIds = new Set<number>();
  const dedicatedMaterialsBySource = new Map<number, Set<number>>();
  const mirrorHandleRefCounts = new Map<AssetHandle, number>();

  const retainMirrorHandle = (handle: AssetHandle): void => {
    mirrorHandleRefCounts.set(handle, (mirrorHandleRefCounts.get(handle) ?? 0) + 1);
  };

  const releaseMirrorHandle = (handle: AssetHandle): void => {
    const prev = mirrorHandleRefCounts.get(handle) ?? 1;
    if (prev <= 1) {
      mirrorHandleRefCounts.delete(handle);
      assets.release(handle);
    } else {
      mirrorHandleRefCounts.set(handle, prev - 1);
    }
  };

  const trackDedicatedMaterial = (sourceHandle: number, matId: number): void => {
    let set = dedicatedMaterialsBySource.get(sourceHandle);
    if (set === undefined) {
      set = new Set<number>();
      dedicatedMaterialsBySource.set(sourceHandle, set);
    }
    set.add(matId);
  };

  const untrackDedicatedMaterial = (sourceHandle: number | undefined, matId: number): void => {
    if (sourceHandle === undefined) return;
    const set = dedicatedMaterialsBySource.get(sourceHandle);
    if (set === undefined) return;
    set.delete(matId);
    if (set.size === 0) dedicatedMaterialsBySource.delete(sourceHandle);
  };
  const mirroredEntities = new Map<number, MirroredEntity>();
  const mirroredJoints = new Map<
    number,
    { readonly entity: EntityHandle; readonly worldMatrix: Float32Array }
  >();
  const preparedMeshes = new Map<string, PreparedMeshRecord>();
  const latestPreparedByHandle = new Map<number, PreparedMeshRecord>();
  const drawnMeshByFrame = new Map<number, ReadonlyMap<number, number>>();
  const levelAssets = new Map<string, { readonly value: Asset; current: boolean }>();
  const levelAssetsByHandle = new Map<number, Asset>();
  const stagedEntityBounds = new Map<
    number,
    { readonly localAabb: Float32Array; readonly worldMatrix: Float32Array; visible: boolean }
  >();
  let fallbackMaterialHandle: AssetHandle | undefined;

  const ensureFallbackMaterial = (): AssetHandle | undefined => {
    if (fallbackMaterialHandle !== undefined) return fallbackMaterialHandle;
    fallbackMaterialHandle = registerPublishedAsset(
      assets,
      Materials.standard({ baseColor: [0.8, 0.8, 0.8, 1] }) as unknown as MaterialAsset,
    );
    return fallbackMaterialHandle;
  };

  const currentDeviceGeneration = (): number =>
    baseRenderer.currentDeviceGeneration?.() ??
    baseRenderer.inspect({ fields: ['frame'] }).frame.deviceGeneration;

  const collectGpuHitMeshes = (): WorkerGpuHitMeshEntry[] => {
    const entries: WorkerGpuHitMeshEntry[] = [];
    for (const [entityKey, record] of mirroredEntities) {
      if (record.meshSourceHandle === undefined) continue;
      const asset = sourceAssetValues.get(record.meshSourceHandle);
      if (asset === undefined || (asset as { readonly kind?: string }).kind !== 'mesh') continue;
      entries.push({
        entityKey,
        meshSourceHandle: record.meshSourceHandle,
        mesh: asset as MeshAsset,
        worldMatrix: record.worldMatrix,
      });
    }
    return entries;
  };

  const gpuHit =
    params.gpuDevice !== undefined
      ? createWorkerGpuViewportHitController(params.gpuDevice, () => ({
          metadata: acceptedMetadata,
          meshes: collectGpuHitMeshes(),
          frameId: lastDrawnFrameId,
          publicationRevision: acceptedRevision,
          deviceGeneration: currentDeviceGeneration(),
        }))
      : undefined;

  const releaseSourceAsset = (sourceHandle: number): void => {
    gpuHit?.invalidateMesh(sourceHandle);
    const local = sourceAssetHandles.get(sourceHandle);
    if (local !== undefined) {
      sourceAssetHandles.delete(sourceHandle);
      releaseMirrorHandle(local);
    }
    sourceAssetValues.delete(sourceHandle);
    sourceAssetAabbs.delete(sourceHandle);
  };

  const syncMirroredMeshBindings = (
    sourceHandle: number,
    mesh: MeshAsset,
    local: AssetHandle | undefined,
  ): void => {
    const aabb = computeLocalAabbFromMesh(mesh);
    if (aabb !== undefined) sourceAssetAabbs.set(sourceHandle, aabb);
    else sourceAssetAabbs.delete(sourceHandle);
    if (local === undefined) return;
    for (const record of mirroredEntities.values()) {
      if (record.meshSourceHandle !== sourceHandle) continue;
      if (aabb !== undefined) record.localAabb = aabb;
      if (record.entity !== undefined && mirrorWorld.hasComponent(record.entity, MeshFilter)) {
        mirrorWorld.set(record.entity, MeshFilter, { assetHandle: local } as never);
      }
    }
  };

  const resolveLocalMaterialsByIds = (ids: readonly number[]): AssetHandle[] => {
    const localMaterials: AssetHandle[] = [];
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      const handle = id === undefined ? undefined : publishedMaterialHandles.get(id);
      if (handle !== undefined) localMaterials.push(handle);
    }
    if (localMaterials.length === 0) {
      const fallback = ensureFallbackMaterial();
      if (fallback !== undefined) localMaterials.push(fallback);
    }
    return localMaterials;
  };

  const rebindMirroredEntitiesForMaterials = (changedMatIds: ReadonlySet<number>): void => {
    if (changedMatIds.size === 0) return;
    for (const record of mirroredEntities.values()) {
      const ids = record.publishedMaterialIds;
      if (record.entity === undefined || ids === undefined) continue;
      if (!ids.some((id) => changedMatIds.has(id))) continue;
      if (!mirrorWorld.hasComponent(record.entity, MeshRenderer)) continue;
      const localMaterials = resolveLocalMaterialsByIds(ids);
      if (localMaterials.length === 0) continue;
      const existingMr = mirrorWorld.get(record.entity, MeshRenderer);
      const prevMr = existingMr.ok ? existingMr.value : undefined;
      mirrorWorld.set(record.entity, MeshRenderer, {
        materials: localMaterials,
        ...(prevMr?.renderLayers === undefined ? {} : { renderLayers: prevMr.renderLayers }),
        ...(prevMr?.lightingChannels === undefined
          ? {}
          : { lightingChannels: prevMr.lightingChannels }),
      } as never);
    }
  };

  const rebindAliasedSourceMaterial = (
    sourceHandle: number,
    oldLocal: AssetHandle,
    newLocal: AssetHandle,
  ): void => {
    const rebound = new Set<number>();
    for (const matId of aliasedMaterialIds) {
      if (publishedMaterialSourceHandles.get(matId) !== sourceHandle) continue;
      if (publishedMaterialHandles.get(matId) !== oldLocal) continue;
      publishedMaterialHandles.set(matId, newLocal);
      retainMirrorHandle(newLocal);
      releaseMirrorHandle(oldLocal);
      rebound.add(matId);
    }
    rebindMirroredEntitiesForMaterials(rebound);
  };

  const propagateDedicatedSourceMaterial = (
    sourceHandle: number,
    local: AssetHandle,
    sanitized: Asset,
    skipMaterialIds?: ReadonlySet<number>,
  ): void => {
    const dedicated = dedicatedMaterialsBySource.get(sourceHandle);
    if (dedicated === undefined) return;
    for (const matId of dedicated) {
      if (skipMaterialIds?.has(matId) === true) continue;
      const localMat = publishedMaterialHandles.get(matId);
      if (localMat === undefined || localMat === local) continue;
      const matValues = (sanitized as { readonly values?: Record<string, unknown> }).values;
      const payload =
        unmappedEmissiveMaterialIds.has(matId) && matValues !== undefined
          ? ({ ...sanitized, values: { ...matValues, emissive: [0, 0, 0] } } as unknown as Asset)
          : sanitized;
      assets.replace(localMat as never, payload as never);
    }
  };

  const upsertSourceAsset = (
    sourceHandle: number,
    rawValue: Asset,
    skipMaterialIds?: ReadonlySet<number>,
  ): void => {
    const value = remapPublishedMaterialHandles(rawValue, sourceAssetHandles);
    const kind = (value as { readonly kind?: string }).kind;
    const sanitized = sanitizePublishedAssetForMirror(value);
    gpuHit?.invalidateMesh(sourceHandle);
    const existingLocal = sourceAssetHandles.get(sourceHandle);
    let local: AssetHandle | undefined;
    if (existingLocal !== undefined) {
      const replaced = assets.replace(existingLocal, sanitized as never);
      if (replaced.ok) local = existingLocal;
      else releaseSourceAsset(sourceHandle);
    }
    if (local === undefined) {
      const created = assets.create(sanitized as never);
      local = created.ok ? created.value : undefined;
      if (local !== undefined) {
        sourceAssetHandles.set(sourceHandle, local);
        retainMirrorHandle(local);
      }
    }
    sourceAssetValues.set(sourceHandle, value);
    if (kind === 'mesh') {
      syncMirroredMeshBindings(sourceHandle, value as MeshAsset, local);
    } else if (local !== undefined && kind === 'material') {
      if (existingLocal !== undefined && existingLocal !== local) {
        rebindAliasedSourceMaterial(sourceHandle, existingLocal, local);
      }
      propagateDedicatedSourceMaterial(sourceHandle, local, sanitized, skipMaterialIds);
    }
  };

  const resolveLocalTexture: LocalTextureResolver = (sourceHandle) => {
    if (typeof sourceHandle !== 'number' || sourceHandle <= 0) return undefined;
    const kind = (sourceAssetValues.get(sourceHandle) as { readonly kind?: string } | undefined)
      ?.kind;
    return kind === 'texture' || kind === 'gpu-texture'
      ? sourceAssetHandles.get(sourceHandle)
      : undefined;
  };

  const syncUnmappedEmissiveFlag = (matId: number, snapshot: unknown): void => {
    if (
      typeof snapshot === 'object' &&
      snapshot !== null &&
      hasUnmappedEmissiveTexture(snapshot as Record<string, unknown>, resolveLocalTexture)
    ) {
      unmappedEmissiveMaterialIds.add(matId);
    } else {
      unmappedEmissiveMaterialIds.delete(matId);
    }
  };

  const tryAliasPublishedMaterial = (
    matId: number,
    snapshot: unknown,
    prev: AssetHandle | undefined,
    prevSrc: number | undefined,
    reboundMaterialIds: Set<number>,
  ): boolean => {
    if (typeof snapshot !== 'object' || snapshot === null) return false;
    const s = snapshot as unknown as Record<string, unknown>;
    const sourceHandle = typeof s.materialHandle === 'number' ? s.materialHandle : undefined;
    if (sourceHandle === undefined) return false;
    const sourceLocal = sourceAssetHandles.get(sourceHandle);
    const sourceAsset = sourceAssetValues.get(sourceHandle);
    if (
      sourceLocal === undefined ||
      sourceAsset === undefined ||
      sourceAsset.kind !== 'material' ||
      hasUnmappedEmissiveTexture(s, resolveLocalTexture)
    ) {
      return false;
    }
    if (prev === sourceLocal) {
      aliasedMaterialIds.add(matId);
      unmappedEmissiveMaterialIds.delete(matId);
      if (prevSrc !== sourceHandle) {
        untrackDedicatedMaterial(prevSrc, matId);
        publishedMaterialSourceHandles.set(matId, sourceHandle);
      }
      return true;
    }
    untrackDedicatedMaterial(prevSrc, matId);
    publishedMaterialHandles.set(matId, sourceLocal);
    publishedMaterialSourceHandles.set(matId, sourceHandle);
    aliasedMaterialIds.add(matId);
    unmappedEmissiveMaterialIds.delete(matId);
    retainMirrorHandle(sourceLocal);
    if (prev !== undefined) {
      releaseMirrorHandle(prev);
      reboundMaterialIds.add(matId);
    }
    return true;
  };

  const syncSinglePublishedMaterial = (
    mat: RenderPublication['materials'][number],
    reboundMaterialIds: Set<number>,
  ): void => {
    const prev = publishedMaterialHandles.get(mat.id);
    const prevSrc = publishedMaterialSourceHandles.get(mat.id);
    // Fast path: alias the resident mirror source material handle directly so material
    // patches perform a single `assets.replace()` instead of 2-3 redundant deep clones.
    if (tryAliasPublishedMaterial(mat.id, mat.value, prev, prevSrc, reboundMaterialIds)) return;
    const resolved = resolvePublishedMaterialAsset(
      mat.value,
      sourceAssetValues,
      resolveLocalTexture,
    );
    if (resolved === undefined) return;
    syncUnmappedEmissiveFlag(mat.id, mat.value);
    if (prevSrc !== resolved.sourceHandle) {
      untrackDedicatedMaterial(prevSrc, mat.id);
    }
    if (resolved.sourceHandle !== undefined) {
      publishedMaterialSourceHandles.set(mat.id, resolved.sourceHandle);
    } else {
      publishedMaterialSourceHandles.delete(mat.id);
    }
    if (prev !== undefined) {
      if (
        !aliasedMaterialIds.has(mat.id) &&
        assets.replace(prev as never, resolved.asset as never).ok
      ) {
        if (resolved.sourceHandle !== undefined) {
          trackDedicatedMaterial(resolved.sourceHandle, mat.id);
        }
        return;
      }
      aliasedMaterialIds.delete(mat.id);
      publishedMaterialHandles.delete(mat.id);
      releaseMirrorHandle(prev);
    }
    const local = registerPublishedAsset(assets, resolved.asset);
    if (local !== undefined) {
      aliasedMaterialIds.delete(mat.id);
      publishedMaterialHandles.set(mat.id, local);
      retainMirrorHandle(local);
      if (resolved.sourceHandle !== undefined) {
        trackDedicatedMaterial(resolved.sourceHandle, mat.id);
      }
    }
    if (prev !== undefined && prev !== local) {
      reboundMaterialIds.add(mat.id);
    }
  };

  const syncPacketMaterials = (packet: RenderPublication): void => {
    for (const retiredMat of packet.retiredMaterials) {
      const local = publishedMaterialHandles.get(retiredMat);
      const prevSrc = publishedMaterialSourceHandles.get(retiredMat);
      untrackDedicatedMaterial(prevSrc, retiredMat);
      publishedMaterialSourceHandles.delete(retiredMat);
      aliasedMaterialIds.delete(retiredMat);
      unmappedEmissiveMaterialIds.delete(retiredMat);
      if (local !== undefined) {
        publishedMaterialHandles.delete(retiredMat);
        releaseMirrorHandle(local);
      }
    }
    if (packet.materials.length === 0) return;
    const reboundMaterialIds = new Set<number>();
    for (const mat of packet.materials) {
      syncSinglePublishedMaterial(mat, reboundMaterialIds);
    }
    rebindMirroredEntitiesForMaterials(reboundMaterialIds);
  };

  const registerPublishedTemplateModules = (row: RenderPublication['assets'][number]): void => {
    const projectModules = row.materialProjection?.sourceTemplate?.sources?.project;
    if (projectModules !== undefined) {
      assets.shaderRegistry.registerProjectSourceModules(projectModules);
    }
  };

  const applyPacketAssetPatches = (
    packet: RenderPublication,
    skipMaterialIds: ReadonlySet<number> | undefined,
  ): void => {
    const patches = packet.assetPatches;
    if (patches === undefined || patches.length === 0) return;
    const dirtyPatchedHandles = new Map<number, Asset>();
    for (const patch of patches) {
      const current = dirtyPatchedHandles.get(patch.handle) ?? sourceAssetValues.get(patch.handle);
      if (current === undefined) continue;
      try {
        const prepared = prepareAssetPatch(current, patch, true);
        prepared.commit();
        dirtyPatchedHandles.set(patch.handle, prepared.value);
      } catch {
        // Malformed incremental patch falls back to the last accepted asset snapshot.
      }
    }
    for (const [handle, value] of dirtyPatchedHandles) {
      upsertSourceAsset(handle, value, skipMaterialIds);
    }
  };

  const syncPacketSourceRows = (
    packet: RenderPublication,
    skipMaterialIds: ReadonlySet<number> | undefined,
  ): void => {
    const deferredMaterials: { readonly handle: number; readonly value: Asset }[] = [];
    for (const row of packet.assets) {
      registerPublishedTemplateModules(row);
      if (typeof row.guid === 'string' && row.guid.length > 0) {
        guidToSourceHandle.set(row.guid.toLowerCase(), row.handle);
      }
      if ((row.value as { readonly kind?: string }).kind === 'material') {
        deferredMaterials.push({ handle: row.handle, value: row.value });
      } else {
        upsertSourceAsset(row.handle, row.value, skipMaterialIds);
      }
    }
    for (const prepared of packet.preparedAssets ?? []) {
      const record = preparedMeshes.get(`${prepared.handle}:${prepared.revision}`);
      if (record !== undefined && !record.released) {
        upsertSourceAsset(prepared.handle, record.mesh, skipMaterialIds);
      }
    }
    for (const versionRow of packet.assetVersions ?? []) {
      if (
        !('value' in versionRow) ||
        versionRow.value === undefined ||
        sourceAssetHandles.has(versionRow.handle)
      ) {
        continue;
      }
      if ((versionRow.value as { readonly kind?: string }).kind === 'material') {
        deferredMaterials.push({ handle: versionRow.handle, value: versionRow.value });
      } else {
        upsertSourceAsset(versionRow.handle, versionRow.value, skipMaterialIds);
      }
    }
    for (const row of deferredMaterials) {
      upsertSourceAsset(row.handle, row.value, skipMaterialIds);
    }
    applyPacketAssetPatches(packet, skipMaterialIds);
  };

  const syncPacketAssets = (packet: RenderPublication): void => {
    if (packet.programs.length > 0) installPublicationPrograms(assets, packet.programs);
    for (const retired of packet.retiredAssets) releaseSourceAsset(retired);
    let packetMaterialIds: Set<number> | undefined;
    if (packet.materials.length > 0 && dedicatedMaterialsBySource.size > 0) {
      packetMaterialIds = new Set<number>();
      for (const mat of packet.materials) packetMaterialIds.add(mat.id);
    }
    syncPacketSourceRows(packet, packetMaterialIds);
    syncPacketMaterials(packet);
  };

  const resolvePublishedMesh = (meshSourceHandle: number | undefined): AssetHandle | undefined => {
    if (meshSourceHandle === undefined) return undefined;
    const direct = sourceAssetHandles.get(meshSourceHandle);
    if (direct !== undefined) return direct;
    const staged = levelAssetsByHandle.get(meshSourceHandle);
    if (staged !== undefined) {
      upsertSourceAsset(meshSourceHandle, staged);
      return sourceAssetHandles.get(meshSourceHandle);
    }
    return undefined;
  };

  const ensureMirroredJoint = (sourceJointKey: number): EntityHandle | undefined => {
    const existing = mirroredJoints.get(sourceJointKey);
    if (existing !== undefined) return existing.entity;
    const spawned = mirrorWorld.spawn(
      { component: Transform, data: {} as never },
      {
        component: GlobalTransform,
        data: { world: IDENTITY_MAT4, presentation: IDENTITY_MAT4 } as never,
      },
    );
    if (!spawned.ok) return undefined;
    mirroredJoints.set(sourceJointKey, {
      entity: spawned.value,
      worldMatrix: new Float32Array(IDENTITY_MAT4),
    });
    return spawned.value;
  };

  const resolveSkinBinding: SkinBindingResolver = (binding) => {
    let localSkeleton = sourceAssetHandles.get(binding.skeleton);
    if (localSkeleton === undefined) {
      const staged = levelAssetsByHandle.get(binding.skeleton);
      if (staged !== undefined) {
        upsertSourceAsset(binding.skeleton, staged);
        localSkeleton = sourceAssetHandles.get(binding.skeleton);
      }
    }
    if (localSkeleton === undefined || binding.joints.length === 0) return undefined;
    const joints: EntityHandle[] = [];
    for (let i = 0; i < binding.joints.length; i++) {
      const jointKey = binding.joints[i];
      if (jointKey === undefined) return undefined;
      const jointEntity = ensureMirroredJoint(jointKey);
      if (jointEntity === undefined) return undefined;
      joints.push(jointEntity);
    }
    return {
      skeleton: localSkeleton,
      joints,
      affinePoint: binding.affinePoint === true,
    };
  };

  const instanceTransformStore = new InstanceTransformReceiverStore();

  const resolveUpsertedInstances = (
    entityKey: number,
    snapshot: RenderPublication['templates'][number]['snapshot'],
    existing: MirroredEntity | undefined,
    stagedTransforms: StagedInstanceTransforms | undefined,
  ): RenderPublication['templates'][number]['snapshot']['instances'] => {
    const inst = snapshot.instances;
    if (inst === undefined) return undefined;
    const expectedFloats = inst.instanceCount * INSTANCE_TRANSFORM_FLOATS;
    if (inst.transforms.length === expectedFloats) return inst;
    if (inst.transforms.length !== 0) return inst;
    const reconstructed = instanceTransformStore.reconstructForUpsert(
      inst.instanceCount,
      stagedTransforms?.byEntity.get(entityKey),
      stagedTransforms?.floats,
      existing?.instances,
    );
    return reconstructed === undefined ? inst : { ...inst, transforms: reconstructed };
  };

  const syncEntityRow = (
    entityKey: number,
    template: RenderPublication['templates'][number],
    stagedTransforms: StagedInstanceTransforms | undefined,
  ): boolean => {
    const meshSourceHandle = template.snapshot.assetHandle;
    const localMesh = resolvePublishedMesh(meshSourceHandle);
    const publishedMaterialIds = extractPublishedEntityMaterialIds(template.snapshot);
    const localMaterials = resolvePublishedEntityMaterials(
      template.snapshot,
      publishedMaterialHandles,
      ensureFallbackMaterial,
    );
    const existing = mirroredEntities.get(entityKey);
    const resolvedInstances = resolveUpsertedInstances(
      entityKey,
      template.snapshot,
      existing,
      stagedTransforms,
    );
    const localAabb =
      template.snapshot.localAabb ??
      (meshSourceHandle === undefined ? undefined : sourceAssetAabbs.get(meshSourceHandle));
    if (existing !== undefined) {
      existing.meshSourceHandle = meshSourceHandle;
      existing.publishedMaterialIds = publishedMaterialIds;
      existing.instances = resolvedInstances;
      if (localAabb !== undefined) existing.localAabb = localAabb;
      if (existing.entity !== undefined && mirrorWorld.hasComponent(existing.entity, Transform)) {
        if (localMesh !== undefined) {
          mirrorWorld.set(existing.entity, MeshFilter, { assetHandle: localMesh } as never);
        }
        if (localMaterials.length > 0) {
          mirrorWorld.set(
            existing.entity,
            MeshRenderer,
            buildPublishedMeshRendererData(template.snapshot, localMaterials) as never,
          );
        }
        syncPublishedEntityAuxComponents(
          mirrorWorld,
          existing.entity,
          template.snapshot,
          resolveSkinBinding,
          resolvedInstances,
        );
        return false;
      }
    }
    if (localMesh === undefined || localMaterials.length === 0) {
      if (localAabb !== undefined && existing === undefined) {
        mirroredEntities.set(entityKey, {
          entity: undefined,
          meshSourceHandle,
          publishedMaterialIds,
          localAabb,
          worldMatrix: new Float32Array(IDENTITY_MAT4),
          instances: resolvedInstances,
        });
      }
      return false;
    }
    const worldMatrix = existing?.worldMatrix ?? new Float32Array(IDENTITY_MAT4);
    const spawned = mirrorWorld.spawn(
      { component: Transform, data: {} as never },
      {
        component: GlobalTransform,
        data: { world: worldMatrix, presentation: worldMatrix } as never,
      },
      { component: MeshFilter, data: { assetHandle: localMesh } as never },
      {
        component: MeshRenderer,
        data: buildPublishedMeshRendererData(template.snapshot, localMaterials) as never,
      },
      {
        component: Visibility,
        data: {
          state:
            template.snapshot.authorVisible === false
              ? VisibilityStateValue.hidden
              : VisibilityStateValue.visible,
        } as never,
      },
    );
    if (!spawned.ok) return false;
    syncPublishedEntityAuxComponents(
      mirrorWorld,
      spawned.value,
      template.snapshot,
      resolveSkinBinding,
      resolvedInstances,
    );
    mirroredEntities.set(entityKey, {
      entity: spawned.value,
      meshSourceHandle,
      publishedMaterialIds,
      localAabb,
      worldMatrix,
      instances: resolvedInstances,
    });
    return true;
  };

  const applyEntityWorldMatrix = (
    entity: EntityHandle | undefined,
    worldMatrix: Float32Array,
    slice: Float32Array,
  ): void => {
    worldMatrix.set(slice);
    if (entity === undefined) return;
    if (mirrorWorld.hasComponent(entity, GlobalTransform)) {
      mirrorWorld.set(entity, GlobalTransform, {
        world: worldMatrix,
        presentation: worldMatrix,
      } as never);
    }
  };

  const clearMirroredScene = (): void => {
    for (const record of mirroredEntities.values()) {
      if (record.entity !== undefined) mirrorWorld.despawn(record.entity);
    }
    mirroredEntities.clear();
    instanceTransformStore.clear();
    for (const joint of mirroredJoints.values()) {
      mirrorWorld.despawn(joint.entity);
    }
    mirroredJoints.clear();
  };

  const applyPublishedSceneTransforms = (packet: RenderPublication): void => {
    for (let i = 0; i < packet.transformEntities.length; i++) {
      const entityKey = packet.transformEntities[i];
      if (entityKey === undefined) continue;
      const slice = packet.transforms.subarray(i * 16, i * 16 + 16);
      const record = mirroredEntities.get(entityKey);
      if (record !== undefined) applyEntityWorldMatrix(record.entity, record.worldMatrix, slice);
      const joint = mirroredJoints.get(entityKey);
      if (joint !== undefined) applyEntityWorldMatrix(joint.entity, joint.worldMatrix, slice);
    }
  };

  const applyStagedInstanceDeltas = (
    stagedTransforms: StagedInstanceTransforms | undefined,
    upsertedKeys: ReadonlySet<number>,
  ): void => {
    if (stagedTransforms === undefined) return;
    for (const [entityKey, entry] of stagedTransforms.byEntity) {
      if (upsertedKeys.has(entityKey)) continue;
      const record = mirroredEntities.get(entityKey);
      if (record?.instances === undefined || record.instances.instanceCount !== entry.totalCount) {
        continue;
      }
      const nextInstances = instanceTransformStore.applyDelta(
        entityKey,
        record.instances,
        entry,
        stagedTransforms.floats,
      );
      record.instances = nextInstances;
      if (record.entity === undefined || nextInstances.transforms.length < 16) continue;
      if (mirrorWorld.hasComponent(record.entity, Instances)) {
        mirrorWorld.set(record.entity, Instances, {
          transforms: nextInstances.transforms,
        } as never);
      } else {
        mirrorWorld.addComponent(record.entity, {
          component: Instances,
          data: { transforms: nextInstances.transforms } as never,
        });
      }
    }
  };

  const syncPacketScene = (packet: RenderPublication): void => {
    const stagedTransforms =
      packet.instanceTransforms === undefined
        ? undefined
        : stagePublishedInstanceTransforms(packet.instanceTransforms);
    if (packet.baseline) clearMirroredScene();
    for (let i = 0; i < packet.removed.length; i++) {
      const key = packet.removed[i];
      const existing = key === undefined ? undefined : mirroredEntities.get(key);
      if (existing !== undefined) {
        if (existing.entity !== undefined) mirrorWorld.despawn(existing.entity);
        mirroredEntities.delete(key as number);
      }
      if (key !== undefined) instanceTransformStore.delete(key);
    }
    for (let i = 0; i < packet.retiredJoints.length; i++) {
      const jointKey = packet.retiredJoints[i];
      const joint = jointKey === undefined ? undefined : mirroredJoints.get(jointKey);
      if (joint !== undefined) {
        mirrorWorld.despawn(joint.entity);
        mirroredJoints.delete(jointKey as number);
      }
    }
    const upsertedKeys = new Set<number>();
    for (let i = 0; i + 1 < packet.upserts.length; i += 2) {
      const entityKey = packet.upserts[i];
      const tplIndex = packet.upserts[i + 1];
      const tpl = tplIndex === undefined ? undefined : packet.templates[tplIndex];
      if (entityKey !== undefined && tpl !== undefined) {
        upsertedKeys.add(entityKey);
        instanceTransformStore.delete(entityKey);
        syncEntityRow(entityKey, tpl, stagedTransforms);
      }
    }
    applyStagedInstanceDeltas(stagedTransforms, upsertedKeys);
    applyPublishedSceneTransforms(packet);
    if (packet.metadata.lightFunctionAtlasSettings !== undefined) {
      setLightFunctionAtlasSettings(mirrorWorld, packet.metadata.lightFunctionAtlasSettings);
    }
    cameraEntity = syncCameraEntity(mirrorWorld, cameraEntity, packet.metadata);
    const nextLightSig = publishedLightsSignature(packet.metadata, sourceAssetHandles);
    if (nextLightSig !== lastLightSignature) {
      lastLightSignature = nextLightSig;
      lightEntities = replacePublishedLights(
        mirrorWorld,
        lightEntities,
        packet.metadata,
        sourceAssetHandles,
      );
    }
  };

  const recordDrawnMeshes = (frameId: number): void => {
    if (preparedMeshes.size === 0) return;
    const drawn = new Map<number, number>();
    for (const [entityKey, record] of mirroredEntities) {
      if (record.meshSourceHandle !== undefined) drawn.set(entityKey, record.meshSourceHandle);
    }
    drawnMeshByFrame.set(frameId, drawn);
    while (drawnMeshByFrame.size > 8) {
      const oldest = drawnMeshByFrame.keys().next().value;
      if (oldest === undefined) break;
      drawnMeshByFrame.delete(oldest);
    }
  };

  const drawPublished = (input: PublishedRenderFrameInput): ReturnType<Renderer['draw']> => {
    if (disposed || mirrorLease === undefined) {
      return err(makeKernelPublicationError('disposed', 'kernel published bridge is disposed'));
    }
    const decoded = decodeRenderPublication(input.publication, acceptedMetadata);
    if (!decoded.ok) return err(decoded.error as unknown as RenderError);
    const packet = decoded.value;
    if (packet.source !== identity.source || packet.epoch !== identity.epoch) {
      return err(makeKernelPublicationError('identity', 'publication identity mismatch'));
    }
    if (!packet.baseline && packet.base !== acceptedRevision) {
      return err(makeKernelPublicationError('base', 'publication base revision mismatch'));
    }
    if (packet.revision <= acceptedRevision && !packet.baseline) {
      return err(makeKernelPublicationError('revision', 'non-monotonic publication revision'));
    }
    acceptedRevision = packet.revision;
    acceptedMetadata = packet.metadata;
    syncPacketAssets(packet);
    syncPacketScene(packet);
    input.onPublicationAccepted?.({
      source: packet.source,
      epoch: packet.epoch,
      revision: packet.revision,
    });
    const featureFeedback = evaluatePublishedFeatureFeedback(
      packet,
      activeFeatures,
      lastDrawnFrameId + 1,
    );
    if (packet.time !== undefined) {
      syncMirroredWorldTime(mirrorWorld, packet.time);
    }
    const sampleTimeSeconds =
      typeof packet.time?.elapsed === 'number' && Number.isFinite(packet.time.elapsed)
        ? packet.time.elapsed
        : packet.sampleTimeSeconds;
    const drawn = baseRenderer.draw({
      source: mirrorLease,
      sampleTimeSeconds,
      ...(packet.temporalReset ? { temporalReset: true } : {}),
    });
    if (drawn.ok) {
      const displayFrameId = input.displayFrameId ?? drawn.value.frameId;
      lastDrawnFrameId = displayFrameId;
      recordDrawnMeshes(drawn.value.frameId);
      gpuHit?.notifyFrameDrawn(displayFrameId);
      for (const row of featureFeedback) {
        input.onFeatureSourceSubmitted?.(row.identity, row.feedback);
      }
      if (featureFeedback.length > 0) {
        input.onFeatureSourceCompleted?.(
          {
            frameId: drawn.value.frameId,
            deviceGeneration: drawn.value.deviceGeneration,
            ...(drawn.value.graphGeneration === undefined
              ? {}
              : { graphGeneration: drawn.value.graphGeneration }),
          },
          Promise.resolve(ok([])),
          () => {},
        );
      }
    }
    return drawn;
  };

  const levelHost: PublishedLevelHost = {
    retainAsset(reqIdentity, asset) {
      if (reqIdentity.source !== identity.source || reqIdentity.epoch !== identity.epoch) {
        return err(
          new RenderPublicationError({
            reason: 'identity',
            subject: 'closed-level asset identity mismatch',
          }),
        );
      }
      const key = `${asset.handle}:${asset.revision}`;
      const value =
        'value' in asset
          ? asset.value
          : (levelAssets.get(key)?.value ??
            preparedMeshes.get(key)?.mesh ??
            sourceAssetValues.get(asset.handle));
      if (value === undefined) {
        return err(
          new RenderPublicationError({
            reason: 'shape',
            subject: `closed-level asset ${key} payload is unavailable`,
          }),
        );
      }
      const entry = { value, current: true };
      levelAssets.set(key, entry);
      levelAssetsByHandle.set(asset.handle, value);
      return ok({
        value,
        isCurrent: () => !disposed && entry.current,
        release: () => {
          entry.current = false;
          if (levelAssets.get(key) === entry) levelAssets.delete(key);
          if (levelAssetsByHandle.get(asset.handle) === value) {
            levelAssetsByHandle.delete(asset.handle);
          }
        },
      } as unknown as ClosedLevelAssetHold);
    },
    installPrograms(programs) {
      installPublicationPrograms(assets, programs);
    },
    prepareLevel(input: PublishedLevelMeshInput): PublishedLevelPreparation {
      if (disposed) throw new StagedMeshSourceError({ reason: 'session' });
      const stagedEntities: EntityHandle[] = [];
      const stagedKeys: number[] = [];
      let prepared = false;
      let retired = false;
      const setEntitiesVisible = (visible: boolean): void => {
        const state = visible ? VisibilityStateValue.visible : VisibilityStateValue.hidden;
        for (const entity of stagedEntities) {
          if (mirrorWorld.hasComponent(entity, Visibility))
            mirrorWorld.set(entity, Visibility, { state } as never);
        }
        for (const key of stagedKeys) {
          const rec = stagedEntityBounds.get(key);
          if (rec !== undefined) rec.visible = visible;
        }
      };
      const stageRows = (): void => {
        for (const chunk of input.chunks) {
          for (const row of chunk) {
            const meshHandle = row.assetHandle;
            if (meshHandle === undefined) continue;
            const assetRes = input.content.read<Asset>(meshHandle);
            if (!assetRes.ok) continue;
            const localAabb =
              row.localAabb ??
              ((assetRes.value as { readonly kind?: string }).kind === 'mesh'
                ? computeLocalAabbFromMesh(assetRes.value as MeshAsset)
                : undefined);
            const worldMat = new Float32Array(row.transform.world);
            if (localAabb !== undefined) {
              stagedEntityBounds.set(row.entityKey, {
                localAabb,
                worldMatrix: worldMat,
                visible: false,
              });
              stagedKeys.push(row.entityKey);
            }
            const localMesh = registerPublishedAsset(assets, assetRes.value);
            if (localMesh === undefined) continue;
            const matAsset = resolvePublishedMaterialAsset(
              row.materials[0]?.snapshot,
              sourceAssetValues,
            )?.asset;
            const localMat =
              matAsset === undefined
                ? ensureFallbackMaterial()
                : registerPublishedAsset(assets, matAsset);
            if (localMat === undefined) {
              assets.release(localMesh);
              continue;
            }
            const spawned = mirrorWorld.spawn(
              {
                component: Transform,
                data: { pos: [worldMat[12] ?? 0, worldMat[13] ?? 0, worldMat[14] ?? 0] } as never,
              },
              {
                component: GlobalTransform,
                data: { world: worldMat, presentation: worldMat } as never,
              },
              { component: MeshFilter, data: { assetHandle: localMesh } as never },
              { component: MeshRenderer, data: { materials: [localMat] } as never },
              { component: Visibility, data: { state: VisibilityStateValue.hidden } as never },
            );
            assets.release(localMesh);
            if (matAsset !== undefined) assets.release(localMat);
            if (spawned.ok) stagedEntities.push(spawned.value);
          }
        }
      };
      return {
        isCurrent: () =>
          !disposed && !retired && input.isCurrent() && input.content.matchesCurrent(),
        step() {
          if (!prepared) {
            stageRows();
            prepared = true;
          }
          return true;
        },
        retireStep() {
          retired = true;
          for (const entity of stagedEntities) {
            mirrorWorld.despawn(entity);
          }
          stagedEntities.length = 0;
          for (const key of stagedKeys) {
            stagedEntityBounds.delete(key);
          }
          stagedKeys.length = 0;
          return true;
        },
        select(active: boolean) {
          if (retired || !input.isCurrent()) {
            throw new StagedMeshSourceError({ reason: 'view-obsolete' });
          }
          setEntitiesVisible(active);
          return () => setEntitiesVisible(!active);
        },
      } as unknown as PublishedLevelPreparation;
    },
  };

  const reservePublishedMeshTransfer = (
    bytes: number,
  ): Result<PublishedMeshTransferReservation, DynamicGeometryError> => {
    if (!Number.isSafeInteger(bytes) || bytes < 0) {
      return err(
        new DynamicGeometryError(
          'dynamic-geometry-invalid',
          'mesh transfer reservation is a non-negative byte count',
          'pass a valid byte count',
        ),
      );
    }
    const used = reservedBytes + preparedBytes;
    if (used + bytes > budgetBytes) {
      return err(
        new DynamicGeometryError(
          'dynamic-geometry-budget-exceeded',
          'mesh transfer fits within dynamic geometry budget',
          'release existing meshes before reserving more bytes',
          {
            reason: 'mesh-bytes',
            used,
            requested: bytes,
            limit: budgetBytes,
            actual: used + bytes,
          },
        ),
      );
    }
    reservedBytes += bytes;
    let released = false;
    return ok({
      bytes,
      release() {
        if (released) return;
        released = true;
        reservedBytes = Math.max(0, reservedBytes - bytes);
      },
    });
  };

  const preparePublishedMeshResidency = async (
    input: PublishedMeshPreparation,
    _ownership: 'received' | 'shared',
    options?: PublishedMeshPreparationOptions,
  ): Promise<Result<PreparedPublishedMeshResidency, DynamicGeometryError>> => {
    if (
      disposed ||
      input.source !== identity.source ||
      input.epoch !== identity.epoch ||
      options?.signal?.aborted
    ) {
      return err(
        new DynamicGeometryError(
          'dynamic-geometry-gpu-not-ready',
          'mesh preparation targets an active publication session',
          'retry on the active session',
        ),
      );
    }
    const bytes = estimateMeshBytes(input.mesh);
    const generation = currentDeviceGeneration();
    const key = `${input.meshHandle}:${input.revision}`;
    const record: PreparedMeshRecord = {
      key,
      meshHandle: input.meshHandle,
      revision: input.revision,
      bytes,
      mesh: input.mesh,
      deviceGeneration: generation,
      released: false,
    };
    preparedBytes += bytes;
    preparedMeshes.set(key, record);
    latestPreparedByHandle.set(input.meshHandle, record);
    let consumed = false;
    const lease: PreparedPublishedMeshResidency = {
      deviceGeneration: generation,
      isCurrent: () => !disposed && !record.released && currentDeviceGeneration() === generation,
      release(evict = true) {
        if (record.released) return;
        record.released = true;
        preparedBytes = Math.max(0, preparedBytes - record.bytes);
        if (evict) {
          if (preparedMeshes.get(key) === record) preparedMeshes.delete(key);
          if (latestPreparedByHandle.get(record.meshHandle) === record) {
            latestPreparedByHandle.delete(record.meshHandle);
          }
        }
      },
      consumeRecordStage(frame: FrameReceipt, entity: number) {
        if (consumed || record.released || frame.deviceGeneration !== generation) return undefined;
        const drawn = drawnMeshByFrame.get(frame.frameId);
        if (drawn?.get(entity) !== record.meshHandle) return undefined;
        consumed = true;
        return 'cpu';
      },
      recordStageLane(frame: FrameReceipt, entity: number) {
        if (record.released || frame.deviceGeneration !== generation) return ok(undefined);
        const drawn = drawnMeshByFrame.get(frame.frameId);
        return ok(drawn?.get(entity) === record.meshHandle ? 'cpu' : undefined);
      },
    };
    return ok(lease);
  };

  const wrappedRenderer = new Proxy(baseRenderer, {
    get(target, prop, receiver) {
      if (prop === 'draw') {
        return (input: RenderFrameInput | PublishedRenderFrameInput) =>
          'publication' in input ? drawPublished(input) : target.draw(input);
      }
      if (prop === 'drawScheduled') {
        return async (
          input: PublishedRenderFrameInput,
          schedule: {
            readonly signal?: AbortSignal;
            readonly isCurrent?: () => boolean;
            checkpoint(): Promise<void>;
          },
        ) => {
          await schedule.checkpoint();
          if (schedule.signal?.aborted || schedule.isCurrent?.() === false) {
            return err(makeKernelPublicationError('disposed', 'scheduled draw aborted'));
          }
          return drawPublished(input);
        };
      }
      if (prop === 'bounds') {
        return (reqIdentity: RenderPublicationIdentity, entity: number) => {
          if (reqIdentity.source !== identity.source || reqIdentity.epoch !== identity.epoch) {
            return undefined;
          }
          const record = mirroredEntities.get(entity);
          if (record?.localAabb !== undefined) {
            return transformAabb(record.localAabb, record.worldMatrix);
          }
          const staged = stagedEntityBounds.get(entity);
          if (staged?.visible) {
            return transformAabb(staged.localAabb, staged.worldMatrix);
          }
          return undefined;
        };
      }
      if (prop === 'requestViewportHit' && gpuHit !== undefined) {
        return (request: ViewportHitRequest, signal?: AbortSignal) => gpuHit.pick(request, signal);
      }
      if (prop === 'reservePublishedMeshTransfer') return reservePublishedMeshTransfer;
      if (prop === 'preparePublishedMeshResidency') return preparePublishedMeshResidency;
      if (prop === 'inspect') {
        return (options?: Parameters<Renderer['inspect']>[0]) => {
          const snapshot = target.inspect(options);
          const caps = snapshot.capabilities as
            | { readonly backendKind?: string; readonly compute?: boolean }
            | undefined;
          if (caps !== undefined && caps.compute === undefined) {
            return {
              ...snapshot,
              capabilities: {
                ...caps,
                compute: caps.backendKind === 'webgpu',
              },
            };
          }
          return snapshot;
        };
      }
      if (prop === 'dispose') {
        return async () => {
          if (!disposed) {
            disposed = true;
            gpuHit?.dispose();
            mirrorLease?.dispose();
            for (const sourceHandle of [...sourceAssetHandles.keys()]) {
              releaseSourceAsset(sourceHandle);
            }
            for (const localMat of publishedMaterialHandles.values()) {
              releaseMirrorHandle(localMat);
            }
            publishedMaterialHandles.clear();
            publishedMaterialSourceHandles.clear();
            aliasedMaterialIds.clear();
            unmappedEmissiveMaterialIds.clear();
            dedicatedMaterialsBySource.clear();
            mirrorHandleRefCounts.clear();
            if (fallbackMaterialHandle !== undefined) {
              assets.release(fallbackMaterialHandle);
              fallbackMaterialHandle = undefined;
            }
            preparedMeshes.clear();
            latestPreparedByHandle.clear();
            drawnMeshByFrame.clear();
            for (const entry of levelAssets.values()) entry.current = false;
            levelAssets.clear();
            levelAssetsByHandle.clear();
            stagedEntityBounds.clear();
            mirroredEntities.clear();
            instanceTransformStore.clear();
            mirroredJoints.clear();
          }
          return target.dispose();
        };
      }
      const value = Reflect.get(target, prop, receiver);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });

  return { renderer: wrappedRenderer, levelHost };
}
