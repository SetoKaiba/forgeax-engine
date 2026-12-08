// Bridges split Render Worker `RenderPublicationMessage` frames, mesh residency,
// and closed-level row preparation onto unified `KernelRenderHost` via a
// worker-local replica `World` of the render components, bound to the renderer's assets.

import {
  type AssetRegistry,
  defineAssetKind,
  type MaterialRenderProjection,
} from '@forgeax/engine-assets-runtime';
import { Disabled, type EntityHandle, World } from '@forgeax/engine-ecs';
import { syncMirroredWorldTime } from '@forgeax/engine-ecs/internal';
import { createWorldReplica } from '@forgeax/engine-ecs/replica';
import { meshAttributeWindow } from '@forgeax/engine-geometry';
import {
  Camera,
  DynamicGeometryError,
  type FrameReceipt,
  MeshFilter,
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
  type RenderTarget,
  type RenderTargetDescriptor,
  type RenderTargetTextureSource,
  type RenderWorldLease,
  setLightFunctionAtlasSettings,
  type ViewportHitRequest,
} from '@forgeax/engine-render';
import {
  applyReceivedActiveCamera,
  applyReceivedAssetPatch,
  type ClosedLevelAssetHold,
  type ClosedLevelAssetPublication,
  decodeRenderPublication,
  InstanceTransformReceiverStore,
  installPublicationPrograms,
  markWorldTransformsPrePropagated,
  type PublishedLevelMeshInput,
  type PublishedLevelPreparation,
  RENDER_WORLD_COMPONENTS,
  type RenderPublication,
  ReplicaInstanceTransformRehydrator,
  receivedAssetRank,
  remapReceivedAsset,
  StagedMeshSourceError,
  samplesReceivedTarget,
} from '@forgeax/engine-render/internal';
import { installWaterRenderWorld } from '@forgeax/engine-runtime/internal/water-render-world';
import { GlobalTransform } from '@forgeax/engine-scene';
import {
  type Asset,
  type AssetHandle,
  err,
  isBuiltinAssetKind,
  type MeshAsset,
  ok,
  type Result,
} from '@forgeax/engine-types';
import {
  createWorkerGpuViewportHitController,
  type WorkerGpuHitMeshEntry,
} from './worker-gpu-viewport-hit';

type RenderPublicationMetadata = RenderPublication['metadata'];

const DEFAULT_DYNAMIC_GEOMETRY_BUDGET_BYTES = 256 * 1024 * 1024;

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

interface PreparedMeshRecord {
  readonly key: string;
  readonly meshHandle: number;
  readonly revision: number;
  readonly bytes: number;
  readonly mesh: MeshAsset;
  readonly deviceGeneration: number;
  readonly onRetired?: ((deviceGeneration: number) => void) | undefined;
  retiredNotified: boolean;
  released: boolean;
}

/** A render target of the publisher, created again on this side's renderer. */
interface ReceivedTarget {
  readonly target: RenderTarget;
  descriptor: RenderTargetDescriptor;
  /** This side's texture sources of the target, by their options. */
  readonly sources: Map<string, RenderTargetTextureSource>;
}

function targetSourceKey(token: unknown): string | undefined {
  const source = token as { owner?: unknown; id?: unknown } | null;
  return typeof source?.owner === 'string' && typeof source.id === 'number'
    ? `${source.owner}:${source.id}`
    : undefined;
}

/** Hooks of the kernel compat renderer that take received frames for this side's World. */
interface PublishedRendererHooks {
  syncPublishedVideoFrames?: (
    world: World,
    frames: readonly { readonly clip: number; readonly frame: unknown }[],
  ) => void;
  setPublishedEditorAssistance?: (
    source: unknown,
    resolveAsset?: (handle: number, revision?: number) => MeshAsset | undefined,
  ) => void;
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
/** A registry origin written for a received asset; `received` tells it from a loaded one. */
interface ReceivedAssetOrigin {
  readonly guid: string;
  readonly kind: string;
  readonly revision: number;
  readonly source: undefined;
  readonly publication: undefined;
  readonly contentKey: undefined;
  readonly received?: boolean;
}

export function createKernelPublishedRendererAdapter(
  params: KernelPublishedRendererAdapterParams,
): KernelPublishedRendererAdapter {
  const { baseRenderer, assets, identity } = params;
  const activeFeatures = new Map<string, RenderFeature<unknown>>(
    (params.features ?? []).map((feature) => [feature.identity, feature]),
  );
  const budgetBytes =
    params.dynamicGeometryMeshBudgetBytes ?? DEFAULT_DYNAMIC_GEOMETRY_BUDGET_BYTES;
  const replicaWorld = new World();
  replicaWorld.bindAssets(assets);
  markWorldTransformsPrePropagated(replicaWorld);
  // Authored water rows arrive by replication; this World reconciles its own water system.
  const waterWorld = installWaterRenderWorld(replicaWorld, assets);
  const attachRes = baseRenderer.attach(replicaWorld);
  const replicaLease: RenderWorldLease | undefined = attachRes.ok ? attachRes.value : undefined;
  const instanceRehydrator = new ReplicaInstanceTransformRehydrator(
    new InstanceTransformReceiverStore(),
  );

  let disposed = false;
  let acceptedRevision = 0;
  let lastDrawnFrameId = 0;
  let acceptedMetadata: RenderPublicationMetadata | undefined;
  let reservedBytes = 0;
  let preparedBytes = 0;

  const sourceAssetHandles = new Map<number, AssetHandle>();
  const sourceAssetValues = new Map<number, Asset>();
  // A received asset keeps the GUID it has at its source, so an asset that names another by
  // GUID (a generated texture and its generator) resolves it in this registry.
  const sourceAssetGuids = new Map<number, string>();
  const guidToLocalHandle = new Map<string, AssetHandle>();
  const findByGuidHost = assets as unknown as {
    findByGuid?: (guid: string) => AssetHandle | undefined;
  };
  const prevFindByGuid = findByGuidHost.findByGuid?.bind(assets);
  findByGuidHost.findByGuid = (guid: string) =>
    guidToLocalHandle.get(guid.toLowerCase()) ?? prevFindByGuid?.(guid);
  const runtimeRecord = (
    globalThis as unknown as Record<
      symbol,
      | WeakMap<
          object,
          {
            readonly sources?: Map<string, AssetHandle>;
            readonly origins?: Map<number, ReceivedAssetOrigin>;
          }
        >
      | undefined
    >
  )[Symbol.for('forgeax.assets.runtime-records')]?.get(assets);
  const runtimeSources = runtimeRecord?.sources;
  // The other direction of the same identity: a consumer that holds a received handle (the
  // water reconcile, keyed by asset GUID) reads the GUID the asset has at its source.
  const runtimeOrigins = runtimeRecord?.origins;
  /** Published asset versions an editor-assistance frame may still name, by `handle:revision`. */
  const versionedAssets = new Map<string, Asset>();
  const rawBaseDraw = baseRenderer.draw.bind(baseRenderer);
  const rawBaseDispose = baseRenderer.dispose.bind(baseRenderer);
  const hooks = baseRenderer as unknown as PublishedRendererHooks;
  const sourceAssetAabbs = new Map<number, Float32Array>();
  const sourceAssetOfLocal = new Map<number, number>();
  // Render targets belong to a renderer: the publisher's are created again here, and what named
  // them at the source (a camera's output, a material's texture source) is bound to these.
  const receivedTargets = new Map<number, ReceivedTarget>();
  const receivedTargetSources = new Map<string, RenderTargetTextureSource>();
  const cameraTargets = new Map<number, RenderTarget>();
  /** Received materials that sample a target, as published, to bind again when a target changes. */
  const targetMaterials = new Map<number, Asset>();
  const localTargetSource = (key: string): unknown => receivedTargetSources.get(key);
  // The render World: a replica of the source World's render components.
  const replica = createWorldReplica(replicaWorld, RENDER_WORLD_COMPONENTS, {
    remapAsset: (handle) => (localAssetOf(handle) as number | undefined) ?? 0,
    bindLocal: (component, source) => {
      const target = component === (Camera as unknown) ? cameraTargets.get(source) : undefined;
      return target === undefined
        ? undefined
        : { target: replicaWorld.internSharedRef('RenderTarget', target) };
    },
  });
  let assetMappingChanged = false;
  const preparedMeshes = new Map<string, PreparedMeshRecord>();
  const latestPreparedByHandle = new Map<number, PreparedMeshRecord>();
  const drawnMeshByFrame = new Map<number, ReadonlyMap<number, number>>();
  /** Assets a closed Level keeps for its members, by source handle, while any hold is current. */
  const levelAssets = new Map<
    number,
    { readonly value: Asset; readonly revision: number; holds: number; registered: boolean }
  >();

  const currentDeviceGeneration = (): number =>
    baseRenderer.currentDeviceGeneration?.() ??
    baseRenderer.inspect({ fields: ['frame'] }).frame.deviceGeneration;

  const meshSourceOf = (entity: EntityHandle): number | undefined => {
    if (!replicaWorld.hasComponent(entity, MeshFilter)) return undefined;
    const filter = replicaWorld.get(entity, MeshFilter);
    return filter.ok ? sourceAssetOfLocal.get(filter.value.assetHandle as number) : undefined;
  };

  const worldMatrixOf = (entity: EntityHandle): Float32Array | undefined => {
    if (!replicaWorld.hasComponent(entity, GlobalTransform)) return undefined;
    const global = replicaWorld.get(entity, GlobalTransform);
    return global.ok ? (global.value.world as Float32Array) : undefined;
  };

  const collectGpuHitMeshes = (): WorkerGpuHitMeshEntry[] => {
    const entries: WorkerGpuHitMeshEntry[] = [];
    replica.forEach((source, entity) => {
      const meshSourceHandle = meshSourceOf(entity);
      if (meshSourceHandle === undefined) return;
      const asset = sourceAssetValues.get(meshSourceHandle);
      const worldMatrix = worldMatrixOf(entity);
      if (worldMatrix === undefined || (asset as { readonly kind?: string })?.kind !== 'mesh')
        return;
      entries.push({
        entityKey: source,
        meshSourceHandle,
        mesh: asset as MeshAsset,
        worldMatrix: new Float32Array(worldMatrix),
      });
    });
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

  const forgetSourceGuid = (sourceHandle: number, local: AssetHandle | undefined): void => {
    const guid = sourceAssetGuids.get(sourceHandle)?.toLowerCase();
    sourceAssetGuids.delete(sourceHandle);
    if (guid === undefined || local === undefined) return;
    if (runtimeSources?.get(guid) === local) runtimeSources.delete(guid);
    if (runtimeOrigins?.get(local as number)?.received === true)
      runtimeOrigins.delete(local as number);
    if (guidToLocalHandle.get(guid) === local) guidToLocalHandle.delete(guid);
  };

  /** The program contract accepted for each source material; a row that omits it keeps it. */
  const sourceMaterialProjections = new Map<number, MaterialRenderProjection>();
  const acceptMaterialProjection = (row: RenderPublication['assets'][number]): void => {
    const holder = row.materialProjectionSource;
    const projection =
      holder === undefined ? row.materialProjection : sourceMaterialProjections.get(holder);
    if (projection === undefined && holder === undefined) return;
    if (projection == null) sourceMaterialProjections.delete(row.handle);
    else sourceMaterialProjections.set(row.handle, projection);
  };

  const releaseSourceAsset = (sourceHandle: number): void => {
    sourceMaterialProjections.delete(sourceHandle);
    gpuHit?.invalidateMesh(sourceHandle);
    const local = sourceAssetHandles.get(sourceHandle);
    if (local !== undefined) {
      assets.release(local);
      sourceAssetHandles.delete(sourceHandle);
      sourceAssetOfLocal.delete(local as number);
    }
    forgetSourceGuid(sourceHandle, local);
    targetMaterials.delete(sourceHandle);
    sourceAssetValues.delete(sourceHandle);
    sourceAssetAabbs.delete(sourceHandle);
  };

  const upsertSourceAsset = (sourceHandle: number, rawValue: Asset, guid?: string): void => {
    const value = remapReceivedAsset(assets, rawValue, sourceAssetHandles, localTargetSource);
    if (samplesReceivedTarget(rawValue)) targetMaterials.set(sourceHandle, rawValue);
    else targetMaterials.delete(sourceHandle);
    gpuHit?.invalidateMesh(sourceHandle);
    // The registry reads a material's program contract from the payload it is given.
    const projection = sourceMaterialProjections.get(sourceHandle);
    if (projection !== undefined && (value as { readonly kind?: string }).kind === 'material') {
      assets.bindReceivedMaterialTemplate(projection);
      assets.materialPayloadProjections.set(value, projection);
    }
    const existingLocal = sourceAssetHandles.get(sourceHandle);
    let local: AssetHandle | undefined;
    if (existingLocal !== undefined) {
      // A generated texture keeps the resource this side already baked for it.
      if ((value as { readonly kind?: string }).kind === 'gpu-texture') local = existingLocal;
      else if (assets.replace(existingLocal, value as never).ok) local = existingLocal;
      else releaseSourceAsset(sourceHandle);
    }
    if (local === undefined) {
      // A kind contributed by a decoder is created through its kind token.
      const kind = (value as { readonly kind?: unknown }).kind;
      const created =
        typeof kind === 'string' && !isBuiltinAssetKind(kind)
          ? assets.create(defineAssetKind(kind), value)
          : assets.create(value as never);
      local = created.ok ? created.value : undefined;
      if (local !== undefined) {
        sourceAssetHandles.set(sourceHandle, local);
        sourceAssetOfLocal.set(local as number, sourceHandle);
        assetMappingChanged = true;
      }
    }
    sourceAssetValues.set(sourceHandle, value);
    const effectiveGuid = guid ?? sourceAssetGuids.get(sourceHandle);
    if (effectiveGuid !== undefined) {
      sourceAssetGuids.set(sourceHandle, effectiveGuid);
      if (local !== undefined) {
        guidToLocalHandle.set(effectiveGuid.toLowerCase(), local);
        runtimeSources?.set(effectiveGuid.toLowerCase(), local);
        const origin = runtimeOrigins?.get(local as number);
        // A handle this registry loaded itself keeps the origin it was loaded with.
        if (runtimeOrigins !== undefined && (origin === undefined || origin.received === true))
          runtimeOrigins.set(local as number, {
            guid: effectiveGuid.toLowerCase(),
            kind: (value as { readonly kind: string }).kind,
            revision: 0,
            source: undefined,
            publication: undefined,
            contentKey: undefined,
            received: true,
          });
      }
    }
    let aabb: Float32Array | undefined;
    if ((value as { readonly kind?: string }).kind === 'mesh') {
      aabb = computeLocalAabbFromMesh(value as MeshAsset);
      if (aabb !== undefined) sourceAssetAabbs.set(sourceHandle, aabb);
      else sourceAssetAabbs.delete(sourceHandle);
    }
  };

  // A closed Level retains its assets before any row references them; register on first use.
  /** A closed Level asset is registered when a member row first names it, dependencies first. */
  const registerLevelAsset = (sourceHandle: number): void => {
    const held = levelAssets.get(sourceHandle);
    if (held === undefined || held.registered || sourceAssetHandles.has(sourceHandle)) return;
    held.registered = true;
    const rank = receivedAssetRank(held.value);
    for (const [handle, other] of levelAssets) {
      if (receivedAssetRank(other.value) < rank) registerLevelAsset(handle);
    }
    upsertSourceAsset(sourceHandle, held.value);
  };
  const localAssetOf = (sourceHandle: number): AssetHandle | undefined => {
    registerLevelAsset(sourceHandle);
    return sourceAssetHandles.get(sourceHandle);
  };

  /** A prepared mesh revision that took over its handle retires the older prepared revisions. */
  const retireSupersededPreparedMeshes = (meshHandle: number, revision: number): void => {
    const generation = currentDeviceGeneration();
    for (const record of preparedMeshes.values()) {
      if (
        record.meshHandle === meshHandle &&
        record.revision < revision &&
        !record.released &&
        !record.retiredNotified
      ) {
        record.retiredNotified = true;
        record.onRetired?.(generation);
      }
    }
  };

  const registerPublishedTemplateModules = (
    projection:
      | {
          readonly sourceTemplate?:
            | {
                readonly sources?:
                  | { readonly project?: Readonly<Record<string, string>> | undefined }
                  | undefined;
              }
            | undefined;
        }
      | null
      | undefined,
  ): void => {
    const projectModules = projection?.sourceTemplate?.sources?.project;
    if (projectModules !== undefined) {
      assets.shaderRegistry.registerProjectSourceModules(projectModules);
    }
  };

  const syncPacketSourceRows = (packet: RenderPublication): void => {
    const rows: {
      readonly handle: number;
      readonly value: Asset;
      readonly guid?: string | undefined;
    }[] = [];
    for (const row of packet.assets) {
      acceptMaterialProjection(row);
      registerPublishedTemplateModules(row.materialProjection);
      rows.push(row);
    }
    for (const versionRow of packet.assetVersions ?? []) {
      const value =
        versionRow.value ??
        (versionRow.preparedRevision === undefined
          ? undefined
          : (preparedMeshes.get(`${versionRow.handle}:${versionRow.preparedRevision}`)?.mesh as
              | Asset
              | undefined));
      if (value === undefined) continue;
      versionedAssets.set(`${versionRow.handle}:${versionRow.revision}`, value);
      if (!sourceAssetHandles.has(versionRow.handle)) {
        rows.push({ handle: versionRow.handle, value });
      }
    }
    for (const prepared of packet.preparedAssets ?? []) {
      const key = `${prepared.handle}:${prepared.revision}`;
      const record = preparedMeshes.get(key);
      if (record === undefined || record.released) continue;
      versionedAssets.set(key, record.mesh as unknown as Asset);
      rows.push({ handle: prepared.handle, value: record.mesh as unknown as Asset });
      retireSupersededPreparedMeshes(prepared.handle, prepared.revision);
    }
    // Dependencies first; rows of one rank keep their published order.
    rows.sort((a, b) => receivedAssetRank(a.value) - receivedAssetRank(b.value));
    for (const row of rows) upsertSourceAsset(row.handle, row.value, row.guid);
  };

  const resolvePublishedMeshVersion = (
    handle: number,
    revision?: number,
  ): MeshAsset | undefined => {
    if (revision !== undefined) {
      const key = `${handle}:${revision}`;
      const version = versionedAssets.get(key);
      if (version !== undefined && version.kind === 'mesh') return version;
      const prepared = preparedMeshes.get(key);
      if (prepared !== undefined && !prepared.released) return prepared.mesh;
    }
    const current = sourceAssetValues.get(handle);
    return current !== undefined && current.kind === 'mesh' ? current : undefined;
  };

  /** Destroy this side's copies of targets the publisher no longer lists. */
  const retireReceivedTargets = (packet: RenderPublication): boolean => {
    if (packet.targets.length === 0 && !packet.baseline) return false;
    const live = new Set(packet.targets.map((row) => row.id));
    let retired = false;
    for (const [id, record] of receivedTargets) {
      if (live.has(id)) continue;
      baseRenderer.destroyRenderTarget(record.target);
      receivedTargets.delete(id);
      const sources = new Set(record.sources.values());
      for (const [key, source] of receivedTargetSources) {
        if (sources.has(source)) receivedTargetSources.delete(key);
      }
      retired = true;
    }
    return retired;
  };

  /** Create or resize this side's copy of each published target, by the publisher's token. */
  const adoptReceivedTargets = (
    packet: RenderPublication,
    byToken: Map<RenderTarget, ReceivedTarget>,
  ): boolean => {
    let resized = false;
    for (const row of packet.targets) {
      let record = receivedTargets.get(row.id);
      if (record === undefined) {
        const created = baseRenderer.createRenderTarget(row.descriptor);
        if (!created.ok) continue;
        record = { target: created.value, descriptor: row.descriptor, sources: new Map() };
        receivedTargets.set(row.id, record);
      } else if (JSON.stringify(record.descriptor) !== JSON.stringify(row.descriptor)) {
        if (!baseRenderer.resizeRenderTarget(record.target, row.descriptor).ok) continue;
        record.descriptor = row.descriptor;
        record.sources.clear();
        resized = true;
      }
      byToken.set(row.token, record);
    }
    return resized;
  };

  /** This side's texture source for each published target source. */
  const adoptReceivedTargetSources = (
    packet: RenderPublication,
    byToken: ReadonlyMap<RenderTarget, ReceivedTarget>,
  ): boolean => {
    let changed = false;
    for (const row of packet.targetSources) {
      const record = byToken.get(row.target);
      const key = targetSourceKey(row.token);
      if (record === undefined || key === undefined) continue;
      const options = JSON.stringify(row.options);
      let source = record.sources.get(options);
      if (source === undefined) {
        const created = baseRenderer.createRenderTargetTextureSource(record.target, row.options);
        if (!created.ok) continue;
        source = created.value;
        record.sources.set(options, source);
      }
      if (receivedTargetSources.get(key) === source) continue;
      receivedTargetSources.set(key, source);
      changed = true;
    }
    return changed;
  };

  /** A camera names its output by the publisher's target; rows carrying targets say which is which. */
  const bindCameraTargets = (
    packet: RenderPublication,
    byToken: ReadonlyMap<RenderTarget, ReceivedTarget>,
  ): void => {
    for (const camera of [
      ...packet.metadata.cameras,
      ...(packet.metadata.auxiliaryCameras ?? []),
    ]) {
      const key = camera.entityKey;
      if (key === undefined) continue;
      const target = camera.target === undefined ? undefined : byToken.get(camera.target)?.target;
      if (camera.target === undefined) cameraTargets.delete(key);
      else if (target !== undefined) cameraTargets.set(key, target);
    }
  };

  /** Create, resize and retire this side's copies of the published targets. */
  const syncPacketTargets = (packet: RenderPublication): void => {
    if (
      packet.targets.length === 0 &&
      packet.targetSources.length === 0 &&
      receivedTargets.size === 0
    ) {
      cameraTargets.clear();
      return;
    }
    const byToken = new Map<RenderTarget, ReceivedTarget>();
    const retired = retireReceivedTargets(packet);
    const resized = adoptReceivedTargets(packet, byToken);
    const rebound = adoptReceivedTargetSources(packet, byToken);
    bindCameraTargets(packet, byToken);
    // Materials that sample a target bind this side's source again when it changed.
    if (retired || resized || rebound) {
      for (const [handle, value] of [...targetMaterials]) upsertSourceAsset(handle, value);
    }
  };

  /** The view layout a Level preparation was made for; a changed layout makes it obsolete. */
  const currentViewSignature = (): string =>
    (acceptedMetadata?.cameras ?? [])
      .map((camera, index) => {
        const viewport = (camera as unknown as { readonly viewport?: readonly number[] }).viewport;
        return `${index}:${viewport === undefined ? 'full' : viewport.join(',')}`;
      })
      .join('|');

  const syncPacketVideoFrames = (packet: RenderPublication): void => {
    if (packet.videoFrames.length === 0) return;
    const frames: { readonly clip: number; readonly frame: unknown }[] = [];
    for (const row of packet.videoFrames) {
      const clip = sourceAssetHandles.get(row.clip);
      if (clip === undefined) continue;
      const frame = row.frame as { clone?: () => unknown };
      frames.push({
        clip: clip as number,
        frame: typeof frame.clone === 'function' ? frame.clone() : row.frame,
      });
    }
    if (frames.length > 0) hooks.syncPublishedVideoFrames?.(replicaWorld, frames);
  };

  const syncPacketEditorAssistance = (packet: RenderPublication): void => {
    const row = packet.features.find((feature) => feature.identity === 'forgeax.editor-assistance');
    hooks.setPublishedEditorAssistance?.(
      row !== undefined && row.failure === undefined ? row.data : undefined,
      resolvePublishedMeshVersion,
    );
  };

  const syncPacketAssets = (packet: RenderPublication): Result<void, RenderError> => {
    if (packet.programs.length > 0) installPublicationPrograms(assets, packet.programs);
    for (const retired of packet.retiredAssets) releaseSourceAsset(retired);
    for (const retired of packet.retiredAssetVersions ?? []) {
      versionedAssets.delete(`${retired.handle}:${retired.revision}`);
    }
    syncPacketSourceRows(packet);
    for (const patch of packet.assetPatches) {
      const patched = applyReceivedAssetPatch(assets, patch, sourceAssetHandles, localTargetSource);
      if (!patched.ok) return err(patched.error as unknown as RenderError);
    }
    return ok(undefined);
  };

  const syncPacketScene = (packet: RenderPublication): Result<void, RenderError> => {
    if (packet.replica === undefined) {
      return err(makeKernelPublicationError('shape', 'publication carries no render World delta'));
    }
    const rehydrated = instanceRehydrator.rehydrate(packet.replica, packet.instanceTransforms);
    if (!rehydrated.ok) return err(rehydrated.error as unknown as RenderError);
    const applied = replica.apply(packet.replica);
    if (!applied.ok) return err(makeKernelPublicationError('shape', applied.error.message));
    if (assetMappingChanged) {
      assetMappingChanged = false;
      const resolved = replica.resolveReferences();
      if (!resolved.ok) return err(makeKernelPublicationError('shape', resolved.error.message));
    }
    if (packet.metadata.lightFunctionAtlasSettings !== undefined) {
      setLightFunctionAtlasSettings(replicaWorld, packet.metadata.lightFunctionAtlasSettings);
    }
    applyReceivedActiveCamera(replicaWorld, packet.metadata.activeCamera, (source) =>
      replica.entity(source),
    );
    waterWorld.reconcile();
    return ok(undefined);
  };

  const recordDrawnMeshes = (frameId: number): void => {
    if (preparedMeshes.size === 0) return;
    const drawn = new Map<number, number>();
    replica.forEach((source, entity) => {
      const meshSourceHandle = meshSourceOf(entity);
      if (meshSourceHandle !== undefined) drawn.set(source, meshSourceHandle);
    });
    drawnMeshByFrame.set(frameId, drawn);
    while (drawnMeshByFrame.size > 8) {
      const oldest = drawnMeshByFrame.keys().next().value;
      if (oldest === undefined) break;
      drawnMeshByFrame.delete(oldest);
    }
  };

  const drawPublished = (input: PublishedRenderFrameInput): ReturnType<Renderer['draw']> => {
    if (disposed || replicaLease === undefined) {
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
    syncPacketTargets(packet);
    const assetsSynced = syncPacketAssets(packet);
    if (!assetsSynced.ok) return assetsSynced;
    syncPacketVideoFrames(packet);
    const synced = syncPacketScene(packet);
    if (!synced.ok) return synced;
    syncPacketEditorAssistance(packet);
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
      syncMirroredWorldTime(replicaWorld, packet.time);
    }
    const drawn = rawBaseDraw({
      source: replicaLease,
      sampleTimeSeconds: packet.sampleTimeSeconds,
      ...(packet.temporalReset ? { temporalReset: true } : {}),
    });
    if (drawn.ok) {
      const receipt = drawn.value;
      const displayFrameId = input.displayFrameId ?? receipt.frameId;
      lastDrawnFrameId = displayFrameId;
      recordDrawnMeshes(receipt.frameId);
      gpuHit?.notifyFrameDrawn(displayFrameId);
      // Every accepted feature row is acknowledged, with its feedback when it planned any.
      const feedbackByIdentity = new Map(
        featureFeedback.map((row) => [row.identity, row.feedback] as const),
      );
      for (const row of packet.features) {
        if (row.failure !== undefined) continue;
        input.onFeatureSourceSubmitted?.(row.identity, feedbackByIdentity.get(row.identity), {
          works: [],
        });
      }
      input.onFeatureSourceCompleted?.(
        {
          frameId: receipt.frameId,
          deviceGeneration: receipt.deviceGeneration,
          ...(receipt.graphGeneration === undefined
            ? {}
            : { graphGeneration: receipt.graphGeneration }),
        },
        receipt.completed.then((result) => (result.ok ? ok([]) : result)),
        () => {},
      );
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
      const held = levelAssets.get(asset.handle);
      if ('materialProjection' in asset) {
        registerPublishedTemplateModules(
          (
            asset as {
              readonly materialProjection?:
                | {
                    readonly sourceTemplate?:
                      | {
                          readonly sources?:
                            | { readonly project?: Readonly<Record<string, string>> | undefined }
                            | undefined;
                        }
                      | undefined;
                  }
                | null
                | undefined;
            }
          ).materialProjection,
        );
      }
      const value =
        'value' in asset
          ? asset.value
          : ((held?.revision === asset.revision ? held.value : undefined) ??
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
      let entry = held;
      if (entry === undefined || entry.revision !== asset.revision) {
        if (entry?.registered === true) releaseSourceAsset(asset.handle);
        entry = { value, revision: asset.revision, holds: 0, registered: false };
        levelAssets.set(asset.handle, entry);
        // Member rows that arrived before their assets resolve on the next publication.
        assetMappingChanged = true;
      }
      const current = entry;
      current.holds++;
      let released = false;
      return ok({
        value: current.value,
        isCurrent: () => !disposed && !released && levelAssets.get(asset.handle) === current,
        release: () => {
          if (released) return;
          released = true;
          current.holds--;
          if (current.holds > 0 || levelAssets.get(asset.handle) !== current) return;
          levelAssets.delete(asset.handle);
          if (current.registered) releaseSourceAsset(asset.handle);
        },
      } as unknown as ClosedLevelAssetHold);
    },
    installPrograms(programs) {
      installPublicationPrograms(assets, programs);
    },
    prepareLevel(input: PublishedLevelMeshInput): PublishedLevelPreparation {
      if (disposed) throw new StagedMeshSourceError({ reason: 'session' });
      // Level members are entities of the source World: the replica carries them, disabled until
      // their group is selected, and their assets arrive through `retainAsset`.
      let retired = false;
      let preparedViews: string | undefined;
      const viewsMatch = (): boolean =>
        preparedViews === undefined || preparedViews === currentViewSignature();
      return {
        isCurrent: () =>
          !disposed &&
          !retired &&
          input.isCurrent() &&
          input.content.matchesCurrent() &&
          viewsMatch(),
        step() {
          preparedViews = currentViewSignature();
          return true;
        },
        retireStep() {
          retired = true;
          return true;
        },
        select(_active: boolean) {
          if (retired || !input.isCurrent() || !viewsMatch()) {
            throw new StagedMeshSourceError({ reason: 'view-obsolete' });
          }
          return () => {};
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
      onRetired: options?.onRetired,
      retiredNotified: false,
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

  // The Render Worker session wraps `draw` by assignment; scheduled draws go through its wrapper.
  const proxyOverrides = new Map<PropertyKey, unknown>();
  const wrappedRenderer = new Proxy(baseRenderer, {
    set(_target, prop, value) {
      proxyOverrides.set(prop, value);
      return true;
    },
    get(target, prop, receiver) {
      if (proxyOverrides.has(prop)) return proxyOverrides.get(prop);
      if (prop === 'draw') {
        return (input: RenderFrameInput | PublishedRenderFrameInput) =>
          'publication' in input ? drawPublished(input) : rawBaseDraw(input);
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
          const draw = proxyOverrides.get('draw') as
            | ((frame: PublishedRenderFrameInput) => ReturnType<Renderer['draw']>)
            | undefined;
          return draw === undefined ? drawPublished(input) : draw(input);
        };
      }
      if (prop === 'bounds') {
        return (reqIdentity: RenderPublicationIdentity, entity: number) => {
          if (reqIdentity.source !== identity.source || reqIdentity.epoch !== identity.epoch) {
            return undefined;
          }
          const local = replica.entity(entity);
          if (local === undefined || replicaWorld.hasComponent(local, Disabled)) return undefined;
          const meshSourceHandle = meshSourceOf(local);
          const localAabb =
            meshSourceHandle === undefined ? undefined : sourceAssetAabbs.get(meshSourceHandle);
          const worldMatrix = worldMatrixOf(local);
          return localAabb === undefined || worldMatrix === undefined
            ? undefined
            : transformAabb(localAabb, worldMatrix);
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
            await waterWorld.dispose();
            replicaLease?.dispose();
            for (const sourceHandle of [...sourceAssetHandles.keys()]) {
              releaseSourceAsset(sourceHandle);
            }
            preparedMeshes.clear();
            latestPreparedByHandle.clear();
            drawnMeshByFrame.clear();
            levelAssets.clear();
            for (const record of receivedTargets.values()) {
              baseRenderer.destroyRenderTarget(record.target);
            }
            receivedTargets.clear();
            receivedTargetSources.clear();
            cameraTargets.clear();
            targetMaterials.clear();
            guidToLocalHandle.clear();
            sourceAssetGuids.clear();
            versionedAssets.clear();
            instanceRehydrator.clear();
            replica.clear();
          }
          return rawBaseDispose();
        };
      }
      const value = Reflect.get(target, prop, receiver);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });

  return { renderer: wrappedRenderer, levelHost };
}
