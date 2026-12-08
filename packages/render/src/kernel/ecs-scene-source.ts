// Incremental, zero-O(N)-allocation ECS SceneSource for KernelStandardSceneRenderer.
// Uses `@forgeax/engine-ecs` chunk-filtered change queries (`changed`) and `getStructureEpoch()`
// to publish only spawned, despawned, metadata-changed, or moved entities as FXK1 SceneDeltas
// into an isolated `KernelSceneSource` partition.

import { runtimeAssetRegistry } from '@forgeax/engine-assets-runtime/internal';
import type { EntityHandle, Query, World } from '@forgeax/engine-ecs';
import { routeWorldError } from '@forgeax/engine-ecs/projection';
import type {
  FrameSubmitReceipt,
  KernelAssetApi,
  KernelError,
  KernelOwnedAssetApi,
  KernelResourceKey,
  KernelSceneSource,
  KernelSceneSourceSyncMeta,
  KernelStandardCustomShaderOptions,
  KernelStandardLightInput,
  KernelStandardMaterialInput,
  KernelStandardMeshInput,
  KernelStandardRenderObjectInput,
  KernelStandardSceneRenderer,
  KernelStandardTextureInput,
  Result,
  TextureId,
} from '@forgeax/engine-render-kernel';
import { kernelErr } from '@forgeax/engine-render-kernel';
import { GlobalTransform, propagateTransforms, Transform } from '@forgeax/engine-scene';
import { type AssetHandle, type MaterialTextureValue, ok } from '@forgeax/engine-types';
import { Instances } from '../components/instances';
import { Layer } from '../components/layer';
import { MeshFilter } from '../components/mesh-filter';
import { MeshRenderer } from '../components/mesh-renderer';
import { Points } from '../components/points';
import { ShadowParticipation } from '../components/shadow-participation';
import { SpriteInstances } from '../components/sprite-instances';
import { SpriteRegionOverride } from '../components/sprite-region-override';
import { Visibility } from '../components/visibility';
import { MaterialDomainMismatchError } from '../errors/render';
import { resolveVisibility, type VisibilitySnapshot } from '../extract/visibility';
import type { WaterFluidBed } from '../water/fluid-kernel-feature';
import { EcsAssetSync } from './ecs-asset-sync';
import type { ShaderSourceProviderLike } from './ecs-custom-surface-sync';
import { EcsDeformationSync } from './ecs-deformation-sync';
import { EcsDerivedGeometrySync } from './ecs-derived-geometry-sync';
import {
  EcsExternalTextureSync,
  type KernelExternalTextureResolver,
} from './ecs-external-texture-sync';
import {
  type ExtractedKernelWorldView,
  type ExtractWorldToKernelOptions,
  extractWorldViewToKernel,
  isIdentityMat4At,
  writePoseMatrixAt,
} from './ecs-extract';
import { EcsGpuTextureSync } from './ecs-gpu-texture-sync';
import { EcsLodSync, type EcsLodSyncStats } from './ecs-lod-sync';
import { EcsMorphSync } from './ecs-morph-sync';
import { EcsPointsSync } from './ecs-points-sync';
import { EcsSkinSync } from './ecs-skin-sync';
import { EcsTerrainSync } from './ecs-terrain-sync';
import { EcsWaterSync } from './ecs-water-sync';
import { EntitySlotTable } from './entity-slot-table';
import { KernelObjectIdRanges, objectIdRangeClass } from './kernel-object-id-ranges';
import { MaterialUseIndex } from './material-use-index';
import { isWorldTransformsPrePropagated } from './pre-propagated-worlds';

export interface EcsSceneSourceSkinBinding {
  readonly skinKey?: KernelResourceKey | undefined;
  readonly skinSlot?: number | undefined;
  readonly skinInLocalSpace?: boolean | undefined;
}

export interface EcsSceneSourceOptions {
  readonly namespace?: string | undefined;
  /** Optional hook mapping an ECS entity to its GPU skinning palette slot/key. */
  readonly resolveSkin?:
    | ((entity: EntityHandle, world: World) => EcsSceneSourceSkinBinding | undefined)
    | undefined;
  /** Automatically resolve and upload MeshAsset/MaterialAsset/TextureAsset from `world.assets` (default `true`). */
  readonly autoSyncAssets?: boolean | undefined;
  /** Automatically propagate `Transform` -> `GlobalTransform` hierarchies before extraction (default `true`). */
  readonly autoPropagateTransforms?: boolean | undefined;
}

export interface EcsSceneSourceSyncOptions {
  readonly lights?: readonly KernelStandardLightInput[] | undefined;
  readonly elapsedSeconds?: number | undefined;
  readonly deltaSeconds?: number | undefined;
  /** Optional entity handles suppressed from standard passes (e.g. claimed by WBOIT). */
  readonly excludedEntities?: ReadonlySet<EntityHandle> | undefined;
}

export interface EcsSceneSourceSyncStats {
  readonly upserts: number;
  readonly dirtyTransforms: number;
  readonly removed: number;
  readonly trackedEntities: number;
  readonly fullScan: boolean;
  readonly trackedMaterials?: number | undefined;
  readonly dirtyMaterials?: number | undefined;
}

type RenderableQuery = Query<
  readonly [typeof MeshFilter, typeof MeshRenderer, typeof Transform],
  readonly [],
  readonly [
    typeof GlobalTransform,
    typeof Visibility,
    typeof ShadowParticipation,
    typeof Instances,
    typeof SpriteRegionOverride,
    typeof SpriteInstances,
    typeof Layer,
  ]
>;

type GlobalTransformQuery = Query<
  readonly [typeof MeshFilter, typeof MeshRenderer, typeof Transform, typeof GlobalTransform]
>;

interface CompiledWorldQueries {
  readonly world: World;
  readonly all: RenderableQuery;
  readonly metaChanged: readonly RenderableQuery[];
  /** Changed Transform rows; a row already published this frame is skipped by its entity alone. */
  readonly transformChanged: Query<
    readonly [typeof MeshFilter, typeof MeshRenderer, typeof Transform]
  >;
  /** Changed GlobalTransform rows as contiguous column ranges. */
  readonly globalTransformChanged: GlobalTransformQuery;
}

const DEFAULT_KERNEL_MATERIAL_KEY = '__forgeax_ecs_default_standard__';

// Mesh, instance and LOD objects share one id space below the derived-geometry bases.
const OBJECT_ID_LIMIT = 0x2000_0000;
// A mesh entity's range is stored as `base * 64 + sizeClass`.
const MESH_RANGE_CLASS_RADIX = 64;

function isIdentityMat4(m: Float32Array): boolean {
  for (let i = 0; i < 16; i++) {
    const expected = i % 5 === 0 ? 1 : 0;
    if (m[i] !== expected) return false;
  }
  return true;
}

function multiplyMat4Into(
  a: Float32Array,
  b: Float32Array,
  bOffset: number,
  out: Float32Array,
  outOffset: number,
): void {
  const a00 = a[0] as number;
  const a01 = a[1] as number;
  const a02 = a[2] as number;
  const a03 = a[3] as number;
  const a10 = a[4] as number;
  const a11 = a[5] as number;
  const a12 = a[6] as number;
  const a13 = a[7] as number;
  const a20 = a[8] as number;
  const a21 = a[9] as number;
  const a22 = a[10] as number;
  const a23 = a[11] as number;
  const a30 = a[12] as number;
  const a31 = a[13] as number;
  const a32 = a[14] as number;
  const a33 = a[15] as number;
  for (let col = 0; col < 4; col++) {
    const bi = bOffset + col * 4;
    const b0 = b[bi] as number;
    const b1 = b[bi + 1] as number;
    const b2 = b[bi + 2] as number;
    const b3 = b[bi + 3] as number;
    const oi = outOffset + col * 4;
    out[oi] = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
    out[oi + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
    out[oi + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
    out[oi + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
  }
}

function applyLocalPivotOffset(
  matrix: Float32Array,
  offset: number,
  pivotX: number,
  pivotY: number,
): void {
  const dx = 0.5 - pivotX;
  const dy = 0.5 - pivotY;
  if (Math.abs(dx) < 1e-6 && Math.abs(dy) < 1e-6) return;
  const m0 = matrix[offset] as number;
  const m1 = matrix[offset + 1] as number;
  const m2 = matrix[offset + 2] as number;
  const m4 = matrix[offset + 4] as number;
  const m5 = matrix[offset + 5] as number;
  const m6 = matrix[offset + 6] as number;
  matrix[offset + 12] = (matrix[offset + 12] as number) + m0 * dx + m4 * dy;
  matrix[offset + 13] = (matrix[offset + 13] as number) + m1 * dx + m5 * dy;
  matrix[offset + 14] = (matrix[offset + 14] as number) + m2 * dx + m6 * dy;
}

function applySpriteLayerZBias(matrix: Float32Array, offset: number, layerValue: number): void {
  if (layerValue === 0) return;
  matrix[offset + 14] = (matrix[offset + 14] as number) + layerValue * 1e-4;
}

interface TrackedInstanceRange {
  readonly baseId: number;
  readonly count: number;
  readonly subCount: number;
  readonly spriteInstanced: boolean;
  readonly meshKey: KernelResourceKey;
  readonly materialKeys: readonly KernelResourceKey[];
  readonly submeshIndices: readonly number[];
  readonly castShadow: boolean;
  readonly receiveShadow: boolean;
  readonly frustumCulled: boolean;
  readonly layerMask: number;
  readonly lightingChannels: number;
}

/**
 * Incremental ECS frontend backed by an isolated `KernelSceneSource` partition.
 * Steady-state frames touch only chunk-filtered changed entities and reuse flat TypedArray buffers
 * for packed transform publication (zero per-entity JS heap allocations).
 */
export class EcsSceneSource {
  readonly source: KernelSceneSource;
  private readonly resolveSkin: EcsSceneSourceOptions['resolveSkin'];
  private readonly autoSyncAssets: boolean;
  private readonly autoPropagateTransforms: boolean;
  private readonly assetSync: EcsAssetSync;
  private readonly derivedGeometrySync: EcsDerivedGeometrySync;
  private readonly pointsSync: EcsPointsSync;
  private readonly terrainSync: EcsTerrainSync;
  private readonly waterSync: EcsWaterSync;
  private readonly gpuTextureSync: EcsGpuTextureSync | undefined;
  private readonly externalTextureSync: EcsExternalTextureSync;
  private readonly objectIds = new KernelObjectIdRanges(1, OBJECT_ID_LIMIT);
  private readonly lodSync = new EcsLodSync(this.objectIds);
  private readonly skinSync = new EcsSkinSync();
  private readonly morphSync = new EcsMorphSync();
  private readonly deformationSync = new EcsDeformationSync();

  /** Cloth and flesh pose sync state, for inspection and diagnostics. */
  get deformation(): EcsDeformationSync {
    return this.deformationSync;
  }
  private compiled: CompiledWorldQueries | undefined;
  private lastStructureEpoch = -1;
  private readonly trackedSubmeshCounts = new Map<EntityHandle, number>();
  /** Material slots of every entity this source currently renders. */
  readonly materialUse = new MaterialUseIndex();
  private readonly despawnedScratch: EntityHandle[] = [];
  private readonly meshIdRanges = new Map<EntityHandle, number>();
  private readonly trackedSpriteTransformMeta = new Map<
    EntityHandle,
    {
      readonly pivotX: number;
      readonly pivotY: number;
      readonly layerValue: number;
      readonly bakePivotInMesh: boolean;
    }
  >();
  private readonly hiddenEntities = new Set<EntityHandle>();
  private activeVisibility: VisibilitySnapshot | undefined;
  private activeExcludedEntities: ReadonlySet<EntityHandle> | undefined;
  private readonly trackedInstanceRanges = new Map<EntityHandle, TrackedInstanceRange>();
  private defaultMaterialRegistered = false;
  /** Entities that published a row this frame, and the plain meshes whose transform path is direct. */
  private readonly slots = new EntitySlotTable();
  private readonly reboundThisFrame = new Set<EntityHandle>();
  private readonly upsertScratch: KernelStandardRenderObjectInput[] = [];
  private readonly removedScratch: number[] = [];
  private dirtyIds = new Int32Array(256);
  private dirtyMatrices = new Float32Array(256 * 16);
  private dirtyCount = 0;
  private readonly worldMatScratch = new Float32Array(16);
  private syncStats: EcsSceneSourceSyncStats = {
    upserts: 0,
    dirtyTransforms: 0,
    removed: 0,
    trackedEntities: 0,
    fullScan: false,
  };

  private constructor(
    source: KernelSceneSource,
    renderer: KernelStandardSceneRenderer,
    options?: EcsSceneSourceOptions,
  ) {
    this.source = source;
    this.resolveSkin = options?.resolveSkin;
    this.autoSyncAssets = options?.autoSyncAssets !== false;
    this.autoPropagateTransforms = options?.autoPropagateTransforms !== false;
    const kernelAssets = (
      renderer as { readonly kernel?: { readonly assets?: unknown } } | undefined
    )?.kernel?.assets as (KernelAssetApi & KernelOwnedAssetApi) | undefined;
    this.gpuTextureSync =
      kernelAssets === undefined
        ? undefined
        : new EcsGpuTextureSync({
            assets: kernelAssets,
            registerExternalTexture: (key, textureId) =>
              renderer.registerExternalTexture(key, textureId),
            unregisterExternalTexture: (key) => renderer.unregisterExternalTexture(key),
            installKernelFeature: (feature) => renderer.registerFeature(feature),
            uninstallKernelFeature: (name) => renderer.unregisterFeature(name),
          });
    this.externalTextureSync = new EcsExternalTextureSync(
      source,
      kernelAssets === undefined
        ? undefined
        : {
            assets: kernelAssets,
            registerExternalTexture: (key, textureId) =>
              renderer.registerExternalTexture(key, textureId),
            unregisterExternalTexture: (key) => renderer.unregisterExternalTexture(key),
          },
    );
    this.assetSync = new EcsAssetSync(source, this.gpuTextureSync, this.externalTextureSync);
    this.derivedGeometrySync = new EcsDerivedGeometrySync(source, this.assetSync);
    this.pointsSync = new EcsPointsSync(
      source,
      this.assetSync,
      () => (renderer as unknown as { readonly height?: number }).height ?? 600,
    );
    this.terrainSync = new EcsTerrainSync(source);
    this.waterSync = new EcsWaterSync(source);
  }

  static create(
    renderer: KernelStandardSceneRenderer,
    options?: EcsSceneSourceOptions,
  ): Result<EcsSceneSource, KernelError> {
    const res = renderer.createSceneSource(options?.namespace ?? 'ecs');
    if (!res.ok) return res;
    return ok(new EcsSceneSource(res.value, renderer, options));
  }

  prepareTextureBakes(): void {
    this.gpuTextureSync?.prepareFrame();
  }

  notifyFrameReceipt(status: FrameSubmitReceipt['status']): void {
    if (status === 'ready') this.gpuTextureSync?.notifyFrameSubmitted();
  }

  setExternalTextureResolver(resolver: KernelExternalTextureResolver | undefined): void {
    this.externalTextureSync.setResolver(resolver);
  }

  get namespace(): string {
    return this.source.namespace;
  }

  get disposed(): boolean {
    return this.source.disposed;
  }

  get hasTransmissiveMaterials(): boolean {
    return this.assetSync.hasTransmissiveMaterials() || this.waterSync.hasActiveWater;
  }

  get hasUnlitOnlyMaterials(): boolean {
    return this.assetSync.hasUnlitOnlyMaterials();
  }

  get activeStencilRef(): number | undefined {
    return this.assetSync.getActiveStencilRef();
  }

  get lastSyncStats(): EcsSceneSourceSyncStats {
    return this.syncStats;
  }

  get lastLodStats(): EcsLodSyncStats {
    return this.lodSync.lastStats;
  }

  getMeshLocalAabb(meshKey: number): Float32Array | undefined {
    return this.assetSync.getMeshLocalAabb(meshKey);
  }

  registerMesh(input: KernelStandardMeshInput) {
    const res = this.source.ensureMesh(input);
    if (res.ok) this.assetSync.markManualMesh(input.key);
    return res;
  }

  registerTexture(input: KernelStandardTextureInput) {
    const res = this.source.ensureTexture(input);
    if (res.ok) this.assetSync.markManualTexture(input.key);
    return res;
  }

  registerMaterial(input: KernelStandardMaterialInput) {
    const res = this.source.ensureMaterial(input);
    if (res.ok) this.assetSync.markManualMaterial(input.key);
    return res;
  }

  registerCustomShader(
    key: KernelResourceKey,
    code: string,
    options?: KernelStandardCustomShaderOptions,
  ) {
    return this.source.registerCustomShader(key, code, options);
  }

  setRenderTargetTextureResolver(
    resolver: ((target: object) => KernelResourceKey | undefined) | undefined,
  ): void {
    this.assetSync.setRenderTargetTextureResolver(resolver);
  }

  /** Uploads a texture asset when needed and returns its kernel texture. */
  resolveTextureAssetId(
    world: World,
    renderer: KernelStandardSceneRenderer,
    handle: AssetHandle,
  ): TextureId | undefined {
    const key = this.assetSync.ensureTextureHandle(world, handle);
    if (key === undefined) return undefined;
    return renderer.getTextureId(this.source.scopeKey(key)) ?? renderer.getTextureId(key);
  }

  resolveMaterialTextureId(
    world: World,
    renderer: KernelStandardSceneRenderer,
    texture: MaterialTextureValue,
    materialHandle: number,
  ): TextureId | undefined {
    if (world.assets === undefined) return undefined;
    const key = this.assetSync.resolveMaterialTexture(
      runtimeAssetRegistry(world.assets),
      texture,
      materialHandle,
    );
    if (key === undefined) return undefined;
    return renderer.getTextureId(this.source.scopeKey(key)) ?? renderer.getTextureId(key);
  }

  setFallbackShaderRegistry(registry: ShaderSourceProviderLike | undefined): void {
    this.assetSync.setFallbackShaderRegistry(registry);
  }

  setSkinPalette(skinKey: KernelResourceKey, matrices: Float32Array, jointCount?: number): number {
    return this.source.setSkinPalette(skinKey, matrices, jointCount);
  }

  extractView(world: World, options: ExtractWorldToKernelOptions): ExtractedKernelWorldView {
    return extractWorldViewToKernel(world, options);
  }

  /**
   * Synchronizes only dirty/spawned/despawned ECS renderables into the shared Rust `RenderKernel`.
   * Does not trigger presentation; compose with `renderer.renderCompositeFrame(...)` or another host.
   */
  sync(
    world: World,
    options?: EcsSceneSourceSyncOptions,
  ): Result<KernelSceneSourceSyncMeta, KernelError> {
    if (this.autoPropagateTransforms && !isWorldTransformsPrePropagated(world)) {
      propagateTransforms(world);
    }
    this.upsertScratch.length = 0;
    this.removedScratch.length = 0;
    this.slots.beginFrame();
    this.reboundThisFrame.clear();
    this.dirtyCount = 0;
    this.assetSync.beginFrame();
    this.objectIds.takeExhausted();

    const fullScan = this.ensureQueriesForWorld(world);
    const queries = this.compiled;
    if (queries === undefined) {
      return this.source.syncIncremental({
        lights: options?.lights,
        elapsedSeconds: options?.elapsedSeconds,
        deltaSeconds: options?.deltaSeconds,
      });
    }

    this.activeVisibility = resolveVisibility(world);
    this.activeExcludedEntities = options?.excludedEntities;
    this.assetSync.setFrameElapsedSeconds(options?.elapsedSeconds);
    const newlySkinned = this.skinSync.sync(world, this.source);
    const morphChanged = this.autoSyncAssets
      ? this.morphSync.sync(world, this.assetSync)
      : undefined;
    const deformChanged = this.autoSyncAssets
      ? this.deformationSync.sync(world, this.assetSync)
      : undefined;
    if (fullScan) {
      this.syncFullInitial(world, queries);
    } else {
      this.syncIncrementalDelta(world, queries);
      this.syncVisibilityInheritanceChanges(world, queries);
    }
    this.upsertChangedGeometry(world, queries, newlySkinned, morphChanged, deformChanged);
    if (this.autoSyncAssets) {
      this.republishReplacedAssets(world, queries);
      this.syncDerivedGeometry(world, options?.elapsedSeconds ?? 0);
      this.lodSync.syncFrame(world, this.assetSync, this.upsertScratch, this.removedScratch);
    }

    const res = this.source.syncIncremental({
      upserts: this.upsertScratch.length > 0 ? this.upsertScratch : undefined,
      removedEntityIds: this.removedScratch.length > 0 ? this.removedScratch : undefined,
      dirtyTransformEntityIds: this.dirtyCount > 0 ? this.dirtyIds : undefined,
      dirtyTransformMatrices: this.dirtyCount > 0 ? this.dirtyMatrices : undefined,
      dirtyTransformCount: this.dirtyCount,
      lights: options?.lights,
      elapsedSeconds: options?.elapsedSeconds,
      deltaSeconds: options?.deltaSeconds,
    });
    if (res.ok && this.objectIds.takeExhausted()) {
      return kernelErr(
        'kernel-budget-exceeded',
        'EcsSceneSource',
        `at most ${OBJECT_ID_LIMIT - 1} live mesh, instance and LOD object ids`,
        'Reduce live instanced or LOD objects; objects without an id were not published this frame.',
      );
    }
    if (res.ok) {
      const matStats = this.assetSync.getMaterialSyncStats();
      this.syncStats = {
        upserts: this.upsertScratch.length,
        dirtyTransforms: this.dirtyCount,
        removed: this.removedScratch.length,
        trackedEntities:
          this.trackedSubmeshCounts.size +
          this.trackedInstanceRanges.size +
          this.lodSync.trackedCount,
        fullScan,
        trackedMaterials: matStats.trackedMaterials,
        dirtyMaterials: matStats.dirtyMaterials,
      };
    }
    return res;
  }

  /** Re-publishes every entity whose mesh or material asset was replaced since the last sync. */
  private republishReplacedAssets(world: World, queries: CompiledWorldQueries): void {
    const replacedMeshKeys = this.assetSync.syncTrackedRevisions(world);
    const replacedMatKeys = this.assetSync.consumeReplacedMaterialKeys();
    const meshes = replacedMeshKeys !== undefined && replacedMeshKeys.size > 0;
    const materials = replacedMatKeys !== undefined && replacedMatKeys.size > 0;
    if (!meshes && !materials) return;
    queries.all.forEach((row) => {
      const meshMatch = replacedMeshKeys?.has(Number(row.get(MeshFilter).assetHandle)) === true;
      const matMatch =
        replacedMatKeys !== undefined &&
        row.get(MeshRenderer).materials.some((m) => replacedMatKeys.has(Number(m)));
      if (meshMatch || matMatch) this.visitUpsertRow(world, row, true);
    });
  }

  /** Upserts again every row whose skin, morph or deformed mesh changed this frame. */
  private upsertChangedGeometry(
    world: World,
    queries: CompiledWorldQueries,
    newlySkinned: ReadonlySet<EntityHandle> | undefined,
    morphChanged: ReadonlySet<EntityHandle> | undefined,
    deformChanged: ReadonlySet<EntityHandle> | undefined,
  ): void {
    if (!newlySkinned?.size && !morphChanged?.size && !deformChanged?.size) return;
    queries.all.forEach((row) => {
      if (
        newlySkinned?.has(row.entity) ||
        morphChanged?.has(row.entity) ||
        deformChanged?.has(row.entity)
      ) {
        this.visitUpsertRow(world, row, true);
      }
    });
  }

  private syncDerivedGeometry(world: World, elapsedSeconds: number): void {
    const derived = this.derivedGeometrySync.sync(world);
    for (const obj of derived.upserts) this.upsertScratch.push(obj);
    for (const id of derived.removedIds) this.removedScratch.push(id);
    this.pointsSync.sync(
      world,
      this.upsertScratch,
      this.removedScratch,
      this.activeVisibility,
      this.activeExcludedEntities,
    );
    this.terrainSync.sync(world, this.upsertScratch, this.removedScratch);
    this.waterSync.sync(world, elapsedSeconds, this.upsertScratch, this.removedScratch);
  }

  /** Lets water bodies sample the fluid simulation fields the host runs for them. */
  setWaterFluidFields(provider: EcsWaterSync['fluidField']): void {
    this.waterSync.fluidField = provider;
  }

  /** The waves a water body entity's surface was last drawn with. */
  waterBodyWaves(bodyEntity: number): ReturnType<EcsWaterSync['bodyWaves']> {
    return this.waterSync.bodyWaves(bodyEntity);
  }

  /** Lets water bodies read the bed of their Zone's WaterInfo capture. */
  setWaterZoneBed(provider: EcsWaterSync['zoneBed']): void {
    this.waterSync.zoneBed = provider;
  }

  /** Lets water bodies whose material names the World ocean patch output sample its field. */
  setWaterOceanField(provider: EcsWaterSync['oceanField']): void {
    this.waterSync.oceanField = provider;
  }

  /** The terrain bed under a water body entity, as the shallow fluid solver reads it. */
  waterFluidBed(
    renderer: KernelStandardSceneRenderer,
    bodyEntity: number,
  ): WaterFluidBed | undefined {
    const baked = this.waterSync.bathymetry(bodyEntity);
    if (baked === undefined) return undefined;
    if ('captured' in baked) return baked.captured;
    const key = baked.bathy.textureKey;
    const texture = renderer.getTextureId(this.source.scopeKey(key)) ?? renderer.getTextureId(key);
    if (texture === undefined) return undefined;
    const { minX, minZ, invSpanX, invSpanZ } = baked.bathy;
    return { texture, minX, minZ, invSpanX, invSpanZ, levelY: baked.levelY };
  }

  dispose(): void {
    this.compiled = undefined;
    this.lastStructureEpoch = -1;
    this.trackedSubmeshCounts.clear();
    this.materialUse.clear();
    this.meshIdRanges.clear();
    this.objectIds.clear();
    this.trackedSpriteTransformMeta.clear();
    this.trackedInstanceRanges.clear();
    this.hiddenEntities.clear();
    this.activeVisibility = undefined;
    this.activeExcludedEntities = undefined;
    this.slots.clear();
    this.reboundThisFrame.clear();
    this.upsertScratch.length = 0;
    this.removedScratch.length = 0;
    this.dirtyCount = 0;
    this.derivedGeometrySync.clear();
    this.pointsSync.clear();
    this.terrainSync.clear();
    this.waterSync.clear();
    this.lodSync.clear();
    this.assetSync.clear();
    this.skinSync.clear();
    this.morphSync.clear();
    this.deformationSync.clear();
    this.defaultMaterialRegistered = false;
    this.source.dispose();
  }

  private ensureQueriesForWorld(world: World): boolean {
    if (this.compiled !== undefined && this.compiled.world === world) {
      return false;
    }
    for (const entity of [...this.meshIdRanges.keys()]) this.releaseMeshIds(entity);
    for (const range of this.trackedInstanceRanges.values()) {
      for (let i = 0; i < range.count; i++) {
        this.removedScratch.push(range.baseId + i);
      }
    }
    this.lodSync.removeAll(this.removedScratch);
    this.trackedSubmeshCounts.clear();
    this.materialUse.clear();
    this.objectIds.clear();
    this.trackedSpriteTransformMeta.clear();
    this.trackedInstanceRanges.clear();
    this.hiddenEntities.clear();
    this.activeVisibility = undefined;
    this.activeExcludedEntities = undefined;
    const baseRead = [MeshFilter, MeshRenderer, Transform] as const;
    const baseOptional = [
      GlobalTransform,
      Visibility,
      ShadowParticipation,
      Instances,
      SpriteRegionOverride,
      SpriteInstances,
      Layer,
    ] as const;
    const allRes = world.query({ read: baseRead, optional: baseOptional });
    // Each `changed` array in `@forgeax/engine-ecs` is conjunctive and implies component presence,
    // so compile one chunk-filtered single-component query per tracked component.
    const metaSpecs = [
      MeshFilter,
      MeshRenderer,
      Visibility,
      ShadowParticipation,
      Instances,
      SpriteRegionOverride,
      SpriteInstances,
      Layer,
    ] as const;
    const transformRes = world.query({ read: baseRead, changed: [Transform] });
    const metaChanged: RenderableQuery[] = [];
    for (const comp of metaSpecs) {
      const res = world.query({ read: baseRead, optional: baseOptional, changed: [comp] });
      if (!res.ok) {
        this.compiled = undefined;
        return false;
      }
      metaChanged.push(res.value);
    }
    // A changed GlobalTransform implies its presence, so this query needs no optional data
    // and can lend whole column ranges.
    const globalRes = world.query({
      read: [MeshFilter, MeshRenderer, Transform, GlobalTransform],
      changed: [GlobalTransform],
    });
    if (!allRes.ok || !globalRes.ok || !transformRes.ok) {
      this.compiled = undefined;
      return false;
    }
    this.compiled = {
      world,
      all: allRes.value,
      metaChanged,
      transformChanged: transformRes.value,
      globalTransformChanged: globalRes.value,
    };
    return true;
  }

  private syncFullInitial(world: World, queries: CompiledWorldQueries): void {
    queries.all.forEach((row) => {
      this.visitUpsertRow(world, row);
    });
    for (const q of queries.metaChanged) q.markObserved();
    queries.transformChanged.markObserved();
    queries.globalTransformChanged.markObserved();
    this.lastStructureEpoch = world.getStructureEpoch();
  }

  private syncIncrementalDelta(world: World, queries: CompiledWorldQueries): void {
    const structEpoch = world.getStructureEpoch();
    if (structEpoch !== this.lastStructureEpoch) {
      this.collectDespawnedEntities(queries.all);
      this.collectUntrackedEnabledEntities(world, queries.all);
      this.lastStructureEpoch = structEpoch;
    }
    for (const q of queries.metaChanged) {
      q.forEach((row) => {
        this.visitUpsertRow(world, row);
      });
    }
    this.syncChangedGlobalTransforms(queries);
    this.syncChangedTransforms(queries);
  }

  /** A changed Transform publishes only where no GlobalTransform row already did this frame. */
  private syncChangedTransforms(queries: CompiledWorldQueries): void {
    const spans = queries.transformChanged.spans();
    if (!spans.ok) {
      queries.transformChanged.forEach((row) => {
        this.visitTransformEntity(queries, row.entity);
      });
      return;
    }
    for (const span of spans.value) {
      const entities = span.entities;
      for (let i = 0; i < span.length; i++) {
        const entity = entities[i] as EntityHandle;
        if (!this.slots.isTransformHandled(entity)) this.visitTransformEntity(queries, entity);
      }
    }
  }

  /**
   * Publishes changed world matrices straight from the GlobalTransform column. A remembered plain
   * mesh costs one indexed classification and one matrix copy; every other entity, and any row
   * whose result could differ (hidden intent present, identity world matrix), takes
   * `visitTransformRow`.
   */
  private syncChangedGlobalTransforms(queries: CompiledWorldQueries): void {
    const spans = queries.globalTransformChanged.spans();
    if (!spans.ok) {
      queries.globalTransformChanged.forEach((row) => {
        this.visitTransformEntity(queries, row.entity);
      });
      return;
    }
    const direct = this.activeVisibility === undefined || !this.activeVisibility.hasAnyHiddenIntent;
    for (const span of spans.value) {
      this.publishGlobalTransformSpan(
        queries,
        span.entities,
        span.get(GlobalTransform).world as Float32Array,
        span.length,
        direct,
      );
    }
  }

  /**
   * One column range of changed world matrices. Consecutive single-object plain meshes form a
   * block whose matrices are copied together when the block ends.
   */
  private publishGlobalTransformSpan(
    queries: CompiledWorldQueries,
    entities: Readonly<Uint32Array>,
    worlds: Float32Array,
    length: number,
    direct: boolean,
  ): void {
    let blockStart = -1;
    for (let i = 0; i < length; i++) {
      const entity = entities[i] as EntityHandle;
      const marked = this.slots.isTransformHandled(entity);
      const baseId =
        marked || !direct || isIdentityMat4At(worlds, i * 16) ? 0 : this.slots.plainBaseId(entity);
      const count = baseId === 0 ? 0 : this.slots.plainSpanOf(entity);
      if (count === 1) {
        if (blockStart < 0) blockStart = i;
        const pending = i - blockStart;
        this.ensureDirtyCapacity(this.dirtyCount + pending + 1);
        this.dirtyIds[this.dirtyCount + pending] = baseId;
        this.slots.markTransform(entity);
        continue;
      }
      if (blockStart >= 0) {
        this.copyTransformBlock(worlds, blockStart, i);
        blockStart = -1;
      }
      if (marked) continue;
      if (baseId === 0) this.visitTransformEntity(queries, entity);
      else this.writeSubmeshTransforms(entity, baseId, count, worlds, i * 16);
    }
    if (blockStart >= 0) this.copyTransformBlock(worlds, blockStart, length);
  }

  /** Rows `[start, end)` already have their ids written from `dirtyCount`. */
  private copyTransformBlock(worlds: Float32Array, start: number, end: number): void {
    this.dirtyMatrices.set(worlds.subarray(start * 16, end * 16), this.dirtyCount * 16);
    this.dirtyCount += end - start;
  }

  private writeSubmeshTransforms(
    entity: EntityHandle,
    baseId: number,
    count: number,
    worlds: Float32Array,
    source: number,
  ): void {
    this.ensureDirtyCapacity(this.dirtyCount + count);
    for (let s = 0; s < count; s++) {
      const target = (this.dirtyCount + s) * 16;
      for (let k = 0; k < 16; k++) this.dirtyMatrices[target + k] = worlds[source + k] as number;
      this.dirtyIds[this.dirtyCount + s] = baseId + s;
    }
    this.dirtyCount += count;
    this.slots.markTransform(entity);
  }

  private visitTransformEntity(queries: CompiledWorldQueries, entity: EntityHandle): void {
    const row = queries.all.at(entity);
    if (row !== undefined) this.visitTransformRow(row);
  }

  private isEntitySuppressed(entity: EntityHandle): boolean {
    return (
      this.activeVisibility?.effective(entity) === 'hidden' ||
      this.activeExcludedEntities?.has(entity) === true
    );
  }

  private syncVisibilityInheritanceChanges(world: World, queries: CompiledWorldQueries): void {
    const vis = this.activeVisibility;
    if (vis === undefined) return;
    const hasExcluded =
      this.activeExcludedEntities !== undefined && this.activeExcludedEntities.size > 0;
    if (!vis.hasAnyHiddenIntent && !hasExcluded && this.hiddenEntities.size === 0) return;
    for (const entity of this.trackedSubmeshCounts.keys()) {
      if (this.isEntitySuppressed(entity)) {
        this.removeTrackedEntity(entity);
        this.hiddenEntities.add(entity);
      }
    }
    for (const entity of this.trackedInstanceRanges.keys()) {
      if (this.isEntitySuppressed(entity)) {
        this.removeTrackedEntity(entity);
        this.hiddenEntities.add(entity);
      }
    }
    for (const entity of [...this.lodSync.getTrackedEntityKeys()]) {
      if (this.isEntitySuppressed(entity)) {
        this.removeTrackedEntity(entity);
        this.hiddenEntities.add(entity);
      }
    }
    if (this.hiddenEntities.size > 0) {
      for (const entity of [...this.hiddenEntities]) {
        if (this.isEntitySuppressed(entity)) continue;
        this.hiddenEntities.delete(entity);
        const row = queries.all.at(entity);
        if (row !== undefined) {
          this.visitUpsertRow(world, row);
        }
      }
    }
  }

  /** Queue removal of every object of a mesh entity and return its id range. */
  private releaseMeshIds(entity: EntityHandle): void {
    this.slots.forgetPlain(entity);
    const packed = this.meshIdRanges.get(entity);
    if (packed === undefined) return;
    const base = Math.floor(packed / MESH_RANGE_CLASS_RADIX);
    const span = this.trackedSubmeshCounts.get(entity) ?? 0;
    for (let i = 0; i < span; i++) this.removedScratch.push(base + i);
    this.objectIds.release(base, 2 ** (packed % MESH_RANGE_CLASS_RADIX));
    this.meshIdRanges.delete(entity);
    this.trackedSubmeshCounts.delete(entity);
  }

  /** Base id of a range that holds `span` submesh objects, growing the entity's range if needed. */
  private meshIdBase(entity: EntityHandle, span: number): number | undefined {
    const packed = this.meshIdRanges.get(entity);
    if (packed !== undefined) {
      if (span <= 2 ** (packed % MESH_RANGE_CLASS_RADIX)) {
        return Math.floor(packed / MESH_RANGE_CLASS_RADIX);
      }
      this.releaseMeshIds(entity);
    }
    const base = this.objectIds.allocate(span);
    if (base === undefined) return undefined;
    this.meshIdRanges.set(entity, base * MESH_RANGE_CLASS_RADIX + objectIdRangeClass(span));
    return base;
  }

  private releaseInstanceRange(entity: EntityHandle): void {
    this.slots.forgetPlain(entity);
    const range = this.trackedInstanceRanges.get(entity);
    if (range === undefined) return;
    for (let i = 0; i < range.count; i++) this.removedScratch.push(range.baseId + i);
    this.objectIds.release(range.baseId, range.count);
    this.trackedInstanceRanges.delete(entity);
  }

  private collectUntrackedEnabledEntities(world: World, allQuery: RenderableQuery): void {
    allQuery.forEach((row) => {
      const entity = row.entity;
      if (
        !this.trackedSubmeshCounts.has(entity) &&
        !this.trackedInstanceRanges.has(entity) &&
        !this.lodSync.hasEntity(entity) &&
        !this.hiddenEntities.has(entity)
      ) {
        this.visitUpsertRow(world, row);
      }
    });
  }

  private collectDespawnedEntities(allQuery: RenderableQuery): void {
    for (const entity of [...this.hiddenEntities]) {
      if (allQuery.at(entity) === undefined) this.hiddenEntities.delete(entity);
    }
    for (const entity of this.materialUse.entities()) {
      if (allQuery.at(entity) === undefined) this.despawnedScratch.push(entity);
    }
    for (const entity of this.despawnedScratch) this.materialUse.remove(entity);
    this.despawnedScratch.length = 0;
    for (const entity of this.trackedSubmeshCounts.keys()) {
      if (allQuery.at(entity) === undefined) {
        this.releaseMeshIds(entity);
        this.trackedSpriteTransformMeta.delete(entity);
      }
    }
    for (const entity of this.trackedInstanceRanges.keys()) {
      if (allQuery.at(entity) === undefined) this.releaseInstanceRange(entity);
    }
    for (const entity of [...this.lodSync.getTrackedEntityKeys()]) {
      if (allQuery.at(entity) === undefined) {
        this.lodSync.removeEntity(entity, this.removedScratch);
      }
    }
  }

  private removeTrackedEntity(entity: EntityHandle): void {
    this.materialUse.remove(entity);
    this.releaseMeshIds(entity);
    this.trackedSpriteTransformMeta.delete(entity);
    this.releaseInstanceRange(entity);
    this.lodSync.removeEntity(entity, this.removedScratch);
  }

  private tryEmitLodOrInstanced(
    world: World,
    entity: EntityHandle,
    meshKey: number,
    effectiveMeshKey: KernelResourceKey,
    matHandles: readonly (import('@forgeax/engine-types').AssetHandle | undefined)[],
    worldMatrix: Float32Array,
    instances: { readonly transforms: Float32Array } | undefined,
    hasSkin: boolean,
    castShadow: boolean,
    receiveShadow: boolean,
    frustumCulled: boolean,
    layerMask: number,
    lightingChannels: number,
    forceRebind = false,
  ): boolean {
    const instTransforms =
      instances !== undefined && instances.transforms.length >= 16
        ? instances.transforms
        : undefined;
    const hasLodChain =
      this.autoSyncAssets &&
      !hasSkin &&
      effectiveMeshKey === meshKey &&
      this.assetSync.getMeshLodChain(meshKey) !== undefined;
    if (hasLodChain) {
      this.emitLodUpsert(
        world,
        entity,
        meshKey,
        matHandles,
        worldMatrix,
        instTransforms,
        castShadow,
        receiveShadow,
        frustumCulled,
        layerMask,
        lightingChannels,
      );
      this.reboundThisFrame.add(entity);
      return true;
    }
    this.lodSync.removeEntity(entity, this.removedScratch);
    if (instTransforms !== undefined) {
      this.emitInstancedUpserts(
        world,
        entity,
        meshKey,
        effectiveMeshKey,
        matHandles,
        worldMatrix,
        instTransforms,
        castShadow,
        receiveShadow,
        frustumCulled,
        layerMask,
        lightingChannels,
        forceRebind,
      );
      return true;
    }
    return false;
  }

  private admitStandardUpsert(
    world: World,
    entity: EntityHandle,
    meshKey: number,
    forceRebind = false,
  ): boolean {
    if (this.slots.isMarked(entity) && (!forceRebind || this.reboundThisFrame.has(entity))) {
      return false;
    }
    if (world.hasComponent(entity, Points) || meshKey === 0) {
      this.removeTrackedEntity(entity);
      this.slots.mark(entity);
      this.reboundThisFrame.add(entity);
      return false;
    }
    if (this.isEntitySuppressed(entity)) {
      this.removeTrackedEntity(entity);
      this.hiddenEntities.add(entity);
      this.slots.mark(entity);
      this.reboundThisFrame.add(entity);
      return false;
    }
    this.hiddenEntities.delete(entity);
    return true;
  }

  private visitUpsertRow(
    world: World,
    row: Parameters<Parameters<RenderableQuery['forEach']>[0]>[0],
    forceRebind = false,
  ): void {
    const entity = row.entity;
    this.slots.forgetPlain(entity);
    const filter = row.get(MeshFilter);
    const meshKey = Number(filter.assetHandle);
    if (!this.admitStandardUpsert(world, entity, meshKey, forceRebind)) return;
    const renderer = row.get(MeshRenderer);
    const matHandles = renderer.materials;
    this.materialUse.set(entity, matHandles);
    const effectiveRebind =
      forceRebind || (this.autoSyncAssets && this.assetSync.ensureMesh(world, filter.assetHandle));
    const shadowPart = row.get(ShadowParticipation);
    const castShadow = shadowPart === undefined ? true : shadowPart.cast !== false;
    const receiveShadow = shadowPart === undefined ? true : shadowPart.receive !== false;
    const layerMask = renderer.renderLayers >>> 0 || 1;
    const lightingChannels =
      renderer.lightingChannels === undefined ? 0xffff_ffff : renderer.lightingChannels >>> 0;
    const skin =
      this.resolveSkin?.(entity, world) ??
      (this.skinSync.hasActiveSkin(entity)
        ? { skinKey: entity, skinInLocalSpace: false }
        : undefined);
    const spriteInst = row.get(SpriteInstances);
    const layerComp = row.get(Layer);
    const layerValue = layerComp === undefined ? 0 : layerComp.value;
    if (
      spriteInst !== undefined &&
      spriteInst.transforms.length >= 16 &&
      spriteInst.regions.length >= 4
    ) {
      writePoseMatrixAt(row.get(GlobalTransform), row.get(Transform), this.worldMatScratch, 0);
      this.emitSpriteInstancedUpserts(
        world,
        entity,
        meshKey,
        matHandles,
        this.worldMatScratch,
        spriteInst.transforms,
        spriteInst.regions,
        layerValue,
        renderer.frustumCulled !== false,
        layerMask,
        lightingChannels,
      );
      this.slots.mark(entity);
      this.reboundThisFrame.add(entity);
      return;
    }
    const effectiveMeshKey =
      this.deformationSync.getDeformedMeshKey(entity) ??
      this.morphSync.getMorphedMeshKey(entity) ??
      meshKey;
    const instances = row.get(Instances);
    const isInstanced = instances !== undefined && instances.transforms.length >= 16;
    const poseMat = isInstanced ? this.worldMatScratch : new Float32Array(16);
    writePoseMatrixAt(row.get(GlobalTransform), row.get(Transform), poseMat, 0);
    if (
      this.tryEmitLodOrInstanced(
        world,
        entity,
        meshKey,
        effectiveMeshKey,
        matHandles,
        poseMat,
        instances,
        skin !== undefined,
        castShadow,
        receiveShadow,
        renderer.frustumCulled !== false,
        layerMask,
        lightingChannels,
        effectiveRebind,
      )
    ) {
      this.slots.mark(entity);
      return;
    }
    const worldMatrix = isInstanced ? new Float32Array(poseMat) : poseMat;
    // Entity switched from instanced back to regular: clear old synthetic IDs.
    this.releaseInstanceRange(entity);
    const regionOverride = row.get(SpriteRegionOverride)?.region;
    this.emitRegularUpserts(
      world,
      entity,
      meshKey,
      effectiveMeshKey,
      matHandles,
      worldMatrix,
      castShadow,
      receiveShadow,
      renderer.frustumCulled !== false,
      layerMask,
      skin,
      regionOverride,
      layerValue,
      lightingChannels,
    );
    this.slots.mark(entity);
    this.reboundThisFrame.add(entity);
  }

  private resolveSubmeshMaterials(
    world: World,
    entity: EntityHandle,
    meshKey: number,
    matHandles: readonly (import('@forgeax/engine-types').AssetHandle | undefined)[],
    regionOverride?: ArrayLike<number> | undefined,
  ): readonly {
    readonly subIdx: number;
    readonly matKey: KernelResourceKey;
    readonly rawMatKey: number;
  }[] {
    const meshDefaults = this.assetSync.getMeshDefaultMaterials(meshKey);
    const subCount = Math.max(
      1,
      matHandles.length,
      this.assetSync.getMeshSubmeshCount(meshKey),
      meshDefaults?.length ?? 0,
    );
    const resolved: {
      readonly subIdx: number;
      readonly matKey: KernelResourceKey;
      readonly rawMatKey: number;
    }[] = [];
    for (let subIdx = 0; subIdx < subCount; subIdx++) {
      const explicitHandle = matHandles[subIdx];
      const explicitKey = explicitHandle === undefined ? 0 : Number(explicitHandle);
      const fallbackHandle = explicitKey > 0 ? explicitHandle : meshDefaults?.[subIdx];
      const rawKey = fallbackHandle === undefined ? 0 : Number(fallbackHandle);
      if (rawKey > 0 && Number.isFinite(rawKey)) {
        if (this.autoSyncAssets && fallbackHandle !== undefined) {
          this.assetSync.ensureMaterial(world, fallbackHandle);
        }
        if (this.assetSync.isLightFunctionMaterial(rawKey)) {
          routeWorldError(
            world,
            new MaterialDomainMismatchError({
              entity,
              materialHandle: rawKey,
              consumer: 'MeshRenderer',
              expectedDomains: ['surface'],
              actualDomain: 'light-function',
            }),
            { systemName: 'KernelRenderHost.material-admission' },
          );
          continue;
        }
        const overridden =
          regionOverride !== undefined
            ? this.assetSync.ensureSpriteRegionMaterial(rawKey, regionOverride)
            : this.assetSync.ensureTopologyMaterial(rawKey, meshKey);
        resolved.push({ subIdx, matKey: overridden ?? rawKey, rawMatKey: rawKey });
      } else {
        this.ensureDefaultMaterial();
        resolved.push({ subIdx, matKey: DEFAULT_KERNEL_MATERIAL_KEY, rawMatKey: 0 });
      }
    }
    return resolved;
  }

  private emitLodUpsert(
    world: World,
    entity: EntityHandle,
    meshKey: number,
    matHandles: readonly (import('@forgeax/engine-types').AssetHandle | undefined)[],
    worldMatrix: Float32Array,
    instanceTransforms: Float32Array | undefined,
    castShadow: boolean,
    receiveShadow: boolean,
    frustumCulled: boolean,
    layerMask: number,
    lightingChannels: number,
  ): void {
    this.removeTrackedEntity(entity);
    const resolved = this.resolveSubmeshMaterials(world, entity, meshKey, matHandles);
    if (resolved.length === 0) return;
    this.lodSync.upsertEntity(
      {
        entity,
        meshKey,
        materials: resolved,
        worldMatrix,
        instanceTransforms,
        castShadow,
        receiveShadow,
        frustumCulled,
        layerMask,
        lightingChannels,
      },
      this.removedScratch,
    );
  }

  private emitRegularUpserts(
    world: World,
    entity: EntityHandle,
    meshKey: number,
    renderMeshKey: KernelResourceKey,
    matHandles: readonly (import('@forgeax/engine-types').AssetHandle | undefined)[],
    worldMatrix: Float32Array,
    castShadow: boolean,
    receiveShadow: boolean,
    frustumCulled: boolean,
    layerMask: number,
    skin: EcsSceneSourceSkinBinding | undefined,
    regionOverride: ArrayLike<number> | undefined,
    layerValue: number,
    lightingChannels: number,
  ): void {
    const prevCount = this.trackedSubmeshCounts.get(entity) ?? 0;
    const skinFields =
      skin === undefined
        ? {}
        : {
            skinKey: skin.skinKey,
            skinSlot: skin.skinSlot,
            skinInLocalSpace: skin.skinInLocalSpace,
          };
    const resolved = this.resolveSubmeshMaterials(
      world,
      entity,
      meshKey,
      matHandles,
      regionOverride,
    );
    const firstRawKey = resolved[0]?.rawMatKey ?? 0;
    const spritePivot = firstRawKey > 0 ? this.assetSync.getSpritePivot(firstRawKey) : undefined;
    const nineSliceMeshKey =
      firstRawKey > 0 ? this.assetSync.getSpriteNineSliceMeshKey(firstRawKey) : undefined;
    const effectiveMeshKey: KernelResourceKey = nineSliceMeshKey ?? renderMeshKey;
    if (spritePivot !== undefined) {
      if (nineSliceMeshKey === undefined) {
        applyLocalPivotOffset(worldMatrix, 0, spritePivot[0], spritePivot[1]);
      }
      applySpriteLayerZBias(worldMatrix, 0, layerValue);
      this.trackedSpriteTransformMeta.set(entity, {
        pivotX: spritePivot[0],
        pivotY: spritePivot[1],
        layerValue,
        bakePivotInMesh: nineSliceMeshKey !== undefined,
      });
    } else {
      this.trackedSpriteTransformMeta.delete(entity);
    }
    const isSprite = spritePivot !== undefined;
    const span = resolved.length === 0 ? 0 : (resolved[resolved.length - 1]?.subIdx ?? 0) + 1;
    if (span === 0) {
      this.releaseMeshIds(entity);
      return;
    }
    const previousPacked = this.meshIdRanges.get(entity);
    const baseId = this.meshIdBase(entity, span);
    if (baseId === undefined) return;
    // A grown range was released as a whole; a kept range retires the slots no longer published.
    if (previousPacked !== undefined && this.meshIdRanges.get(entity) === previousPacked) {
      let next = 0;
      for (let i = 0; i < prevCount; i++) {
        if (resolved[next]?.subIdx === i) next += 1;
        else this.removedScratch.push(baseId + i);
      }
    }
    this.trackedSubmeshCounts.set(entity, span);
    for (let i = 0; i < resolved.length; i++) {
      const entry = resolved[i] as {
        readonly subIdx: number;
        readonly matKey: KernelResourceKey;
      };
      this.upsertScratch.push({
        entityId: baseId + entry.subIdx,
        meshKey: effectiveMeshKey,
        submeshIndex: entry.subIdx,
        materialKey: entry.matKey,
        worldMatrix,
        visible: true,
        castShadow: isSprite ? false : castShadow,
        receiveShadow: isSprite ? false : receiveShadow,
        frustumCulled,
        layerMask,
        lightingChannels,
        ...skinFields,
      });
    }
  }

  private emitSpriteInstancedUpserts(
    world: World,
    entity: EntityHandle,
    meshKey: number,
    matHandles: readonly (import('@forgeax/engine-types').AssetHandle | undefined)[],
    entityWorld: Float32Array,
    transforms: Float32Array,
    regions: Float32Array,
    layerValue: number,
    frustumCulled: boolean,
    layerMask: number,
    lightingChannels: number,
  ): void {
    this.removeTrackedEntity(entity);
    const tCount = Math.floor(transforms.length / 16);
    const rCount = Math.floor(regions.length / 4);
    const instanceCount = Math.min(tCount, rCount);
    if (instanceCount <= 0) return;
    const baseMats = this.resolveSubmeshMaterials(world, entity, meshKey, matHandles);
    const primary = baseMats[0];
    if (primary === undefined) return;
    const pivot = this.assetSync.getSpritePivot(primary.rawMatKey);
    const baseId = this.objectIds.allocate(instanceCount);
    if (baseId === undefined) return;
    const identityEntity = isIdentityMat4(entityWorld);
    const regionScratch = new Float32Array(4);
    for (let i = 0; i < instanceCount; i++) {
      const mat = new Float32Array(16);
      if (identityEntity) {
        mat.set(transforms.subarray(i * 16, i * 16 + 16));
      } else {
        multiplyMat4Into(entityWorld, transforms, i * 16, mat, 0);
      }
      if (pivot !== undefined) {
        applyLocalPivotOffset(mat, 0, pivot[0], pivot[1]);
      }
      applySpriteLayerZBias(mat, 0, layerValue);
      regionScratch[0] = regions[i * 4] ?? 0;
      regionScratch[1] = regions[i * 4 + 1] ?? 0;
      regionScratch[2] = regions[i * 4 + 2] ?? 1;
      regionScratch[3] = regions[i * 4 + 3] ?? 1;
      const matKey =
        this.assetSync.ensureSpriteRegionMaterial(primary.rawMatKey, regionScratch) ??
        primary.matKey;
      this.upsertScratch.push({
        entityId: baseId + i,
        meshKey,
        submeshIndex: primary.subIdx,
        materialKey: matKey,
        worldMatrix: mat,
        visible: true,
        castShadow: false,
        receiveShadow: false,
        frustumCulled,
        layerMask,
        lightingChannels,
      });
    }
    this.trackedInstanceRanges.set(entity, {
      baseId,
      count: instanceCount,
      subCount: 1,
      spriteInstanced: true,
      meshKey,
      materialKeys: [primary.matKey],
      submeshIndices: [primary.subIdx],
      castShadow: false,
      receiveShadow: false,
      frustumCulled,
      layerMask,
      lightingChannels,
    });
  }

  private ensureDefaultMaterial(): void {
    if (this.defaultMaterialRegistered) return;
    const res = this.source.ensureMaterial({
      key: DEFAULT_KERNEL_MATERIAL_KEY,
      baseColor: [0.5, 0.5, 0.5, 1],
      metallic: 0,
      roughness: 1,
      unlit: true,
    });
    if (res.ok) this.defaultMaterialRegistered = true;
  }

  private canUpdateInstancedInPlace(
    prev: TrackedInstanceRange,
    instanceCount: number,
    renderMeshKey: KernelResourceKey,
    validMats: readonly {
      readonly subIdx: number;
      readonly matKey: KernelResourceKey;
      readonly rawMatKey: number;
    }[],
    castShadow: boolean,
    receiveShadow: boolean,
    frustumCulled: boolean,
    layerMask: number,
    lightingChannels: number,
  ): boolean {
    if (
      prev.spriteInstanced ||
      prev.subCount !== validMats.length ||
      prev.count !== instanceCount * validMats.length ||
      prev.meshKey !== renderMeshKey ||
      prev.castShadow !== castShadow ||
      prev.receiveShadow !== receiveShadow ||
      prev.frustumCulled !== frustumCulled ||
      prev.layerMask !== layerMask ||
      prev.lightingChannels !== lightingChannels
    ) {
      return false;
    }
    for (let m = 0; m < validMats.length; m++) {
      const entry = validMats[m];
      if (
        entry === undefined ||
        prev.materialKeys[m] !== entry.matKey ||
        prev.submeshIndices[m] !== entry.subIdx ||
        (entry.rawMatKey > 0 && this.assetSync.isMaterialReplaced(entry.rawMatKey))
      ) {
        return false;
      }
    }
    return true;
  }

  private writeInstancedDirtyTransforms(
    range: TrackedInstanceRange,
    entityWorld: Float32Array,
    transforms: Float32Array,
  ): void {
    const instanceCount = Math.floor(range.count / range.subCount);
    if (instanceCount <= 0 || transforms.length < instanceCount * 16) return;
    this.ensureDirtyCapacity(this.dirtyCount + range.count);
    const identityEntity = isIdentityMat4(entityWorld);
    if (identityEntity && range.subCount === 1) {
      this.dirtyMatrices.set(transforms.subarray(0, range.count * 16), this.dirtyCount * 16);
      const baseDirty = this.dirtyCount;
      const baseId = range.baseId;
      for (let i = 0; i < range.count; i++) {
        this.dirtyIds[baseDirty + i] = baseId + i;
      }
      this.dirtyCount += range.count;
      return;
    }
    for (let i = 0; i < instanceCount; i++) {
      const baseSlot = this.dirtyCount + i * range.subCount;
      const baseOffset = baseSlot * 16;
      if (identityEntity) {
        this.dirtyMatrices.set(transforms.subarray(i * 16, i * 16 + 16), baseOffset);
      } else {
        multiplyMat4Into(entityWorld, transforms, i * 16, this.dirtyMatrices, baseOffset);
      }
      this.dirtyIds[baseSlot] = range.baseId + i * range.subCount;
      for (let s = 1; s < range.subCount; s++) {
        const dst = (baseSlot + s) * 16;
        this.dirtyMatrices.copyWithin(dst, baseOffset, baseOffset + 16);
        this.dirtyIds[baseSlot + s] = range.baseId + i * range.subCount + s;
      }
    }
    this.dirtyCount += range.count;
  }

  private emitInstancedUpserts(
    world: World,
    entity: EntityHandle,
    meshKey: number,
    renderMeshKey: KernelResourceKey,
    matHandles: readonly (import('@forgeax/engine-types').AssetHandle | undefined)[],
    entityWorld: Float32Array,
    transforms: Float32Array,
    castShadow: boolean,
    receiveShadow: boolean,
    frustumCulled: boolean,
    layerMask: number,
    lightingChannels: number,
    forceRebind = false,
  ): void {
    const instanceCount = Math.floor(transforms.length / 16);
    if (instanceCount <= 0) {
      this.removeTrackedEntity(entity);
      return;
    }
    const validMats = this.resolveSubmeshMaterials(world, entity, meshKey, matHandles);
    if (validMats.length === 0) {
      this.removeTrackedEntity(entity);
      return;
    }
    const prevRange = this.trackedInstanceRanges.get(entity);
    if (
      !forceRebind &&
      prevRange !== undefined &&
      this.canUpdateInstancedInPlace(
        prevRange,
        instanceCount,
        renderMeshKey,
        validMats,
        castShadow,
        receiveShadow,
        frustumCulled,
        layerMask,
        lightingChannels,
      )
    ) {
      this.writeInstancedDirtyTransforms(prevRange, entityWorld, transforms);
      return;
    }
    this.removeTrackedEntity(entity);
    const totalObjects = instanceCount * validMats.length;
    const baseId = this.objectIds.allocate(totalObjects);
    if (baseId === undefined) return;
    const identityEntity = isIdentityMat4(entityWorld);
    let cursor = 0;
    for (let i = 0; i < instanceCount; i++) {
      let mat: Float32Array;
      if (identityEntity) {
        mat = transforms.subarray(i * 16, i * 16 + 16);
      } else {
        mat = new Float32Array(16);
        multiplyMat4Into(entityWorld, transforms, i * 16, mat, 0);
      }
      for (let m = 0; m < validMats.length; m++) {
        const entry = validMats[m] as {
          readonly subIdx: number;
          readonly matKey: KernelResourceKey;
        };
        this.upsertScratch.push({
          entityId: baseId + cursor,
          meshKey: renderMeshKey,
          submeshIndex: entry.subIdx,
          materialKey: entry.matKey,
          worldMatrix: mat,
          visible: true,
          castShadow,
          receiveShadow,
          frustumCulled,
          layerMask,
          lightingChannels,
        });
        cursor += 1;
      }
    }
    this.trackedInstanceRanges.set(entity, {
      baseId,
      count: totalObjects,
      subCount: validMats.length,
      spriteInstanced: false,
      meshKey: renderMeshKey,
      materialKeys: validMats.map((entry) => entry.matKey),
      submeshIndices: validMats.map((entry) => entry.subIdx),
      castShadow,
      receiveShadow,
      frustumCulled,
      layerMask,
      lightingChannels,
    });
    this.reboundThisFrame.add(entity);
  }

  private ensureDirtyCapacity(needed: number): void {
    if (needed <= this.dirtyIds.length) return;
    let cap = this.dirtyIds.length;
    while (cap < needed) cap *= 2;
    const nextIds = new Int32Array(cap);
    nextIds.set(this.dirtyIds);
    this.dirtyIds = nextIds;
    const nextMats = new Float32Array(cap * 16);
    nextMats.set(this.dirtyMatrices);
    this.dirtyMatrices = nextMats;
  }

  private visitTransformRow(row: Parameters<Parameters<RenderableQuery['forEach']>[0]>[0]): void {
    const entity = row.entity;
    if (this.slots.isTransformHandled(entity)) return;
    if (
      this.activeVisibility !== undefined &&
      this.activeVisibility.effective(entity) === 'hidden'
    ) {
      return;
    }
    if (this.lodSync.hasEntity(entity)) {
      const entityWorld = new Float32Array(16);
      writePoseMatrixAt(row.get(GlobalTransform), row.get(Transform), entityWorld, 0);
      this.lodSync.updateEntityWorld(entity, entityWorld);
      this.slots.markTransform(entity);
      return;
    }
    const instRange = this.trackedInstanceRanges.get(entity);
    if (instRange !== undefined) {
      const instances = row.get(Instances);
      if (
        !instRange.spriteInstanced &&
        instances !== undefined &&
        instances.transforms.length >= 16
      ) {
        writePoseMatrixAt(row.get(GlobalTransform), row.get(Transform), this.worldMatScratch, 0);
        this.writeInstancedDirtyTransforms(instRange, this.worldMatScratch, instances.transforms);
        this.slots.markTransform(entity);
      }
      return;
    }
    const subCount = this.trackedSubmeshCounts.get(entity);
    if (subCount === undefined || subCount <= 0) return;
    this.ensureDirtyCapacity(this.dirtyCount + subCount);
    const baseOffset = this.dirtyCount * 16;
    writePoseMatrixAt(row.get(GlobalTransform), row.get(Transform), this.dirtyMatrices, baseOffset);
    const spriteMeta = this.trackedSpriteTransformMeta.get(entity);
    if (spriteMeta !== undefined) {
      if (!spriteMeta.bakePivotInMesh) {
        applyLocalPivotOffset(this.dirtyMatrices, baseOffset, spriteMeta.pivotX, spriteMeta.pivotY);
      }
      applySpriteLayerZBias(this.dirtyMatrices, baseOffset, spriteMeta.layerValue);
    }
    const packed = this.meshIdRanges.get(entity);
    if (packed === undefined) return;
    const baseId = Math.floor(packed / MESH_RANGE_CLASS_RADIX);
    this.dirtyIds[this.dirtyCount] = baseId;
    for (let s = 1; s < subCount; s++) {
      const dst = (this.dirtyCount + s) * 16;
      this.dirtyMatrices.copyWithin(dst, baseOffset, baseOffset + 16);
      this.dirtyIds[this.dirtyCount + s] = baseId + s;
    }
    this.dirtyCount += subCount;
    this.slots.markTransform(entity);
    if (spriteMeta === undefined) this.slots.rememberPlain(entity, baseId, subCount);
  }
}

export function createEcsSceneSource(
  renderer: KernelStandardSceneRenderer,
  options?: EcsSceneSourceOptions,
): Result<EcsSceneSource, KernelError> {
  return EcsSceneSource.create(renderer, options);
}
