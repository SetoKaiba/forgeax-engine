// Partitioned SceneSource primitive for multi-frontend convergence on KernelStandardSceneRenderer.
// Allows peer frontends (e.g. Native ECS and Three.js Direct) to publish incremental FXK1 SceneDeltas
// into the same Rust RenderKernel 4-BGL scene store without colliding on RenderObjectId, resource keys,
// skin joint palettes, or ScenePublication revisions, and without ever deleting another source's objects.

import type { KernelSamplerDesc } from '../contract.js';
import { type KernelError, kernelErr, ok, type Result } from '../errors.js';
import type {
  MaterialId,
  MeshId,
  RenderObjectId,
  SamplerId,
  ShaderProgramId,
  TextureId,
} from '../handles.js';
import type { SceneDeltaWriter } from '../scene-delta.js';
import { KernelSceneObjects, sceneObjectFlags } from '../scene-objects.js';
import type {
  KernelResourceKey,
  KernelStandardCustomShaderOptions,
  KernelStandardLightInput,
  KernelStandardMaterialInput,
  KernelStandardMeshInput,
  KernelStandardRenderObjectInput,
  KernelStandardTextureInput,
  KernelUniformFallbackDraw,
} from './types.js';

function encodeIncrementalParamZ(obj: KernelStandardRenderObjectInput): number {
  const skinLocal = obj.skinInLocalSpace === true || obj.skinAffinePoint === true;
  const noRecvShadow = obj.receiveShadow === false;
  const base = noRecvShadow ? (skinLocal ? 2 : -1) : skinLocal ? 1 : 0;
  if (obj.drawParams === undefined || noRecvShadow || skinLocal) return base;
  return obj.drawParams[6] ?? base;
}

export interface KernelSceneSourceSyncMeta {
  readonly hasTransparent: boolean;
  readonly skinnedObjectCount?: number | undefined;
  readonly fallbackDraws?: readonly KernelUniformFallbackDraw[] | undefined;
  readonly shadowCastersChanged?: boolean | undefined;
  readonly upserts?: number | undefined;
  readonly dirtyTransforms?: number | undefined;
  readonly removed?: number | undefined;
}

export interface KernelSceneSourceCommitOptions {
  readonly elapsedSeconds?: number | undefined;
  readonly deltaSeconds?: number | undefined;
  readonly lights?: readonly KernelStandardLightInput[] | undefined;
  readonly meta?: KernelSceneSourceSyncMeta | undefined;
  /**
   * When true and the backing kernel supports non-blocking pipelined submission, stages the
   * encoded `SceneDelta` in memory for coalescing into the immediately following
   * `submitExternalSceneFrameAsync` call instead of performing a synchronous `commitSceneDelta` RPC.
   */
  readonly deferCommit?: boolean | undefined;
}

export interface KernelSceneSourceIncrementalInput {
  readonly upserts?: readonly KernelStandardRenderObjectInput[] | undefined;
  readonly removedEntityIds?: readonly number[] | undefined;
  readonly dirtyTransformEntityIds?: ArrayLike<number> | undefined;
  readonly dirtyTransformMatrices?: Float32Array | undefined;
  readonly dirtyTransformCount?: number | undefined;
  readonly lights?: readonly KernelStandardLightInput[] | undefined;
  readonly elapsedSeconds?: number | undefined;
  readonly deltaSeconds?: number | undefined;
}

export interface KernelSceneSourceHost {
  readonly supportsScene4Bgl: boolean;
  allocateRenderObjectId(): RenderObjectId;
  allocateSkinRange(jointCount: number): number;
  releaseSkinRange(offset: number, jointCount: number): void;
  getSceneRevision(): number;
  bumpShadowCastersRevision(): void;
  markLodFadeUsed?(): void;
  commitPartitionedDelta(
    write: (writer: SceneDeltaWriter) => void,
    options?: {
      readonly elapsedSeconds?: number | undefined;
      readonly deltaSeconds?: number | undefined;
      readonly lights?: readonly KernelStandardLightInput[] | undefined;
      readonly shadowCastersChanged?: boolean | undefined;
      readonly deferCommit?: boolean | undefined;
    },
  ): Result<boolean, KernelError>;
  resolveObjectBinding(
    meshKey: KernelResourceKey,
    materialKey: KernelResourceKey,
    skinKey: KernelResourceKey | undefined,
  ):
    | {
        readonly meshId: MeshId;
        readonly materialId: MaterialId;
        readonly skinned: boolean;
        readonly transparent: boolean;
        readonly masked: boolean;
        readonly queue: number;
        readonly boundsMin: readonly [number, number, number];
        readonly boundsMax: readonly [number, number, number];
        readonly skinSlotFromKey: number;
      }
    | undefined;
  collectFallbackDrawForObject(
    obj: KernelStandardRenderObjectInput,
    meshKey: KernelResourceKey,
    materialKey: KernelResourceKey,
  ): KernelUniformFallbackDraw | undefined;
  ensureMesh(input: KernelStandardMeshInput): Result<MeshId, KernelError>;
  ensureTexture(input: KernelStandardTextureInput): Result<TextureId, KernelError>;
  ensureSampler(key: KernelResourceKey, desc: KernelSamplerDesc): Result<SamplerId, KernelError>;
  ensureMaterial(input: KernelStandardMaterialInput): Result<MaterialId, KernelError>;
  ensureMaterialWithParams(
    input: KernelStandardMaterialInput,
    params: Float32Array,
  ): Result<MaterialId, KernelError>;
  registerCustomShader(
    key: KernelResourceKey,
    code: string,
    options?: KernelStandardCustomShaderOptions,
  ): Result<ShaderProgramId, KernelError>;
  setSkinPalette(skinKey: KernelResourceKey, matrices: Float32Array, jointCount?: number): number;
  removeMesh(key: KernelResourceKey): void;
  /** Rewrite an existing mesh's vertex bytes in place; `ok(false)` when the mesh or backend path is absent. */
  updateMeshVertices(
    key: KernelResourceKey,
    vertices: Float32Array,
    bounds?: {
      readonly boundsMin: readonly [number, number, number];
      readonly boundsMax: readonly [number, number, number];
    },
  ): Result<boolean, KernelError>;
  removeMaterial(key: KernelResourceKey): void;
  removeTexture(key: KernelResourceKey): void;
  removeSampler(key: KernelResourceKey): void;
  unregisterSceneSource(namespace: string): void;
}

function resolveIncrementalQueue(
  skinned: boolean,
  masked: boolean,
  baseQueue: number,
  transparent: boolean,
): number {
  if (!skinned || transparent) return baseQueue;
  if (baseQueue >= 2471 && baseQueue <= 2490) return baseQueue;
  return masked ? 2470 : Math.max(2451, Math.min(2469, baseQueue));
}

function resolveIncrementalObjectDrawParams(
  obj: KernelStandardRenderObjectInput,
  skinSlot: number,
): { readonly params: readonly number[] | undefined; readonly slot: number } {
  return obj.drawParams !== undefined
    ? { params: obj.drawParams, slot: skinSlot || (obj.drawParams[7] ?? 0) }
    : { params: obj.tint, slot: skinSlot };
}

/**
 * Isolated scene partition bound to a shared `KernelStandardSceneRenderer`.
 * Owns its own `RenderObjectId` subset, scoped resource keys, and incremental `SceneDelta` commits.
 */
export class KernelSceneSource {
  readonly namespace: string;
  private readonly host: KernelSceneSourceHost;
  private readonly ownedObjectIds = new Set<RenderObjectId>();
  private readonly ownedMeshKeys = new Set<KernelResourceKey>();
  private readonly ownedMaterialKeys = new Set<KernelResourceKey>();
  private readonly ownedTextureKeys = new Set<KernelResourceKey>();
  private readonly ownedSamplerKeys = new Set<KernelResourceKey>();
  private readonly ownedShaderKeys = new Set<KernelResourceKey>();
  private readonly ownedSkinRanges: { readonly offset: number; readonly jointCount: number }[] = [];
  private readonly objects: KernelSceneObjects;
  private readonly fallbackDrawsByEntity = new Map<number, KernelUniformFallbackDraw>();
  private isDisposed = false;
  private hasTransparentObjects = false;
  private skinnedObjectsCount = 0;
  private currentFallbackDraws: readonly KernelUniformFallbackDraw[] = [];

  constructor(namespace: string, host: KernelSceneSourceHost) {
    this.namespace = namespace;
    this.host = host;
    this.objects = new KernelSceneObjects(
      () => this.allocateObjectId(),
      (id) => this.releaseObjectId(id),
    );
  }

  get disposed(): boolean {
    return this.isDisposed;
  }

  get ownedObjectCount(): number {
    return this.ownedObjectIds.size;
  }

  get hasTransparent(): boolean {
    return this.hasTransparentObjects;
  }

  get skinnedObjectCount(): number {
    return this.skinnedObjectsCount;
  }

  get fallbackDraws(): readonly KernelUniformFallbackDraw[] {
    return this.currentFallbackDraws;
  }

  get sceneRevision(): number {
    return this.host.getSceneRevision();
  }

  /** Re-resolves material IDs for tracked objects whose materials were rebound on the host. */
  rebindMaterials(keys: ReadonlySet<KernelResourceKey>, writer: SceneDeltaWriter): void {
    if (this.isDisposed || !this.host.supportsScene4Bgl || keys.size === 0) return;
    this.objects.begin();
    for (const row of this.objects.rows.values()) {
      const matKey = this.resolveResourceKey(row.materialKey, this.ownedMaterialKeys);
      if (!keys.has(matKey)) continue;
      const meshKey = this.resolveResourceKey(row.meshKey, this.ownedMeshKeys);
      const binding = this.host.resolveObjectBinding(meshKey, matKey, undefined);
      if (binding === undefined || row.materialId === binding.materialId) continue;
      row.materialId = binding.materialId;
      this.objects.upserts.push(row);
    }
    if (this.objects.upserts.length > 0) this.objects.write(writer);
  }

  scopeKey(localKey: KernelResourceKey): string {
    return `${this.namespace}:${String(localKey)}`;
  }

  allocateObjectId(): RenderObjectId {
    const id = this.host.allocateRenderObjectId();
    this.ownedObjectIds.add(id);
    return id;
  }

  releaseObjectId(id: RenderObjectId): void {
    this.ownedObjectIds.delete(id);
  }

  /**
   * Reserves a non-overlapping joint palette range in the shared kernel skin buffer for this source.
   * Returned value is the 0-based joint offset (pass `offset + 1` as 1-based `skinSlot`).
   */
  allocateSkinRange(jointCount: number): number {
    const count = Math.max(1, jointCount | 0);
    const offset = this.host.allocateSkinRange(count);
    this.ownedSkinRanges.push({ offset, jointCount: count });
    return offset;
  }

  ensureMesh(input: KernelStandardMeshInput): Result<MeshId, KernelError> {
    if (this.isDisposed) return this.disposedError('ensureMesh');
    const scoped = this.scopeKey(input.key);
    const res = this.host.ensureMesh({ ...input, key: scoped });
    if (res.ok) this.ownedMeshKeys.add(scoped);
    return res;
  }

  ensureTexture(input: KernelStandardTextureInput): Result<TextureId, KernelError> {
    if (this.isDisposed) return this.disposedError('ensureTexture');
    const scoped = this.scopeKey(input.key);
    const res = this.host.ensureTexture({ ...input, key: scoped });
    if (res.ok) this.ownedTextureKeys.add(scoped);
    return res;
  }

  ensureSampler(key: KernelResourceKey, desc: KernelSamplerDesc): Result<SamplerId, KernelError> {
    if (this.isDisposed) return this.disposedError('ensureSampler');
    const scoped = this.scopeKey(key);
    const res = this.host.ensureSampler(scoped, desc);
    if (res.ok) this.ownedSamplerKeys.add(scoped);
    return res;
  }

  ensureMaterial(input: KernelStandardMaterialInput): Result<MaterialId, KernelError> {
    if (this.isDisposed) return this.disposedError('ensureMaterial');
    const scoped = this.scopeKey(input.key);
    const res = this.host.ensureMaterial(this.scopeMaterialInput(input, scoped));
    if (res.ok) this.ownedMaterialKeys.add(scoped);
    return res;
  }

  ensureMaterialWithParams(
    input: KernelStandardMaterialInput,
    params: Float32Array,
  ): Result<MaterialId, KernelError> {
    if (this.isDisposed) return this.disposedError('ensureMaterialWithParams');
    const scoped = this.scopeKey(input.key);
    const res = this.host.ensureMaterialWithParams(this.scopeMaterialInput(input, scoped), params);
    if (res.ok) this.ownedMaterialKeys.add(scoped);
    return res;
  }

  registerCustomShader(
    key: KernelResourceKey,
    code: string,
    options?: KernelStandardCustomShaderOptions,
  ): Result<ShaderProgramId, KernelError> {
    if (this.isDisposed) return this.disposedError('registerCustomShader');
    const scoped = this.scopeKey(key);
    const res = this.host.registerCustomShader(scoped, code, options);
    if (res.ok) this.ownedShaderKeys.add(scoped);
    return res;
  }

  setSkinPalette(skinKey: KernelResourceKey, matrices: Float32Array, jointCount?: number): number {
    if (this.isDisposed) return 0;
    return this.host.setSkinPalette(this.scopeKey(skinKey), matrices, jointCount);
  }

  /**
   * Rewrite the vertices of a mesh this source owns without replacing its GPU identity.
   * The byte length must match the mesh created by `ensureMesh`.
   */
  updateMeshVertices(
    key: KernelResourceKey,
    vertices: Float32Array,
    bounds?: {
      readonly boundsMin: readonly [number, number, number];
      readonly boundsMax: readonly [number, number, number];
    },
  ): Result<boolean, KernelError> {
    if (this.isDisposed) return this.disposedError('updateMeshVertices');
    const scoped = this.scopeKey(key);
    if (!this.ownedMeshKeys.has(scoped)) return ok(false);
    return this.host.updateMeshVertices(scoped, vertices, bounds);
  }

  removeMesh(key: KernelResourceKey): void {
    const scoped = this.scopeKey(key);
    this.ownedMeshKeys.delete(scoped);
    this.host.removeMesh(scoped);
  }

  removeMaterial(key: KernelResourceKey): void {
    const scoped = this.scopeKey(key);
    this.ownedMaterialKeys.delete(scoped);
    this.host.removeMaterial(scoped);
  }

  removeTexture(key: KernelResourceKey): void {
    const scoped = this.scopeKey(key);
    this.ownedTextureKeys.delete(scoped);
    this.host.removeTexture(scoped);
  }

  removeSampler(key: KernelResourceKey): void {
    const scoped = this.scopeKey(key);
    this.ownedSamplerKeys.delete(scoped);
    this.host.removeSampler(scoped);
  }

  updateSyncMeta(meta: KernelSceneSourceSyncMeta): void {
    this.hasTransparentObjects = meta.hasTransparent;
    this.skinnedObjectsCount = meta.skinnedObjectCount ?? 0;
    this.currentFallbackDraws = meta.fallbackDraws ?? [];
    if (meta.shadowCastersChanged === true) {
      this.host.bumpShadowCastersRevision();
    }
  }

  commitSceneDelta(
    write: (writer: SceneDeltaWriter) => void,
    options?: KernelSceneSourceCommitOptions,
  ): Result<boolean, KernelError> {
    if (this.isDisposed) return this.disposedError('commitSceneDelta');
    const res = this.host.commitPartitionedDelta(write, {
      elapsedSeconds: options?.elapsedSeconds,
      deltaSeconds: options?.deltaSeconds,
      lights: options?.lights,
      shadowCastersChanged: options?.meta?.shadowCastersChanged,
      deferCommit: options?.deferCommit,
    });
    if (res.ok && options?.meta !== undefined) {
      this.hasTransparentObjects = options.meta.hasTransparent;
      this.skinnedObjectsCount = options.meta.skinnedObjectCount ?? 0;
      this.currentFallbackDraws = options.meta.fallbackDraws ?? [];
    }
    return res;
  }

  syncIncremental(
    input: KernelSceneSourceIncrementalInput,
  ): Result<KernelSceneSourceSyncMeta, KernelError> {
    if (this.isDisposed) return this.disposedError('syncIncremental');
    if (!this.host.supportsScene4Bgl) {
      return ok(this.syncIncrementalFallback(input));
    }
    const scene = this.objects;
    scene.begin();
    if (input.removedEntityIds !== undefined) {
      for (let i = 0; i < input.removedEntityIds.length; i++) {
        scene.remove(input.removedEntityIds[i] as number);
      }
    }
    if (input.upserts !== undefined) {
      for (let i = 0; i < input.upserts.length; i++) {
        this.upsertIncrementalObject(input.upserts[i] as KernelStandardRenderObjectInput);
      }
    }
    const ids = input.dirtyTransformEntityIds;
    const mats = input.dirtyTransformMatrices;
    const count = input.dirtyTransformCount ?? 0;
    if (ids !== undefined && mats !== undefined && count > 0) {
      scene.moveBatch(ids, mats, count);
    }
    const shadowCastersChanged =
      scene.upserts.length > 0 ||
      scene.removed.length > 0 ||
      scene.transforms.length > 0 ||
      scene.skinned > 0;
    const meta: KernelSceneSourceSyncMeta = {
      hasTransparent: scene.transparent > 0,
      skinnedObjectCount: scene.skinned,
      shadowCastersChanged,
      upserts: scene.upserts.length,
      dirtyTransforms: scene.transforms.length,
      removed: scene.removed.length,
    };
    const commitRes = this.commitSceneDelta((writer) => scene.write(writer), {
      elapsedSeconds: input.elapsedSeconds,
      deltaSeconds: input.deltaSeconds,
      lights: input.lights,
      meta,
    });
    if (!commitRes.ok) return commitRes;
    return ok(meta);
  }

  dispose(): void {
    if (this.isDisposed) return;
    this.isDisposed = true;
    const toRemove = Array.from(this.ownedObjectIds);
    this.ownedObjectIds.clear();
    this.objects.clear();
    this.fallbackDrawsByEntity.clear();
    this.hasTransparentObjects = false;
    this.skinnedObjectsCount = 0;
    this.currentFallbackDraws = [];
    if (toRemove.length > 0 && this.host.supportsScene4Bgl) {
      this.host.commitPartitionedDelta((writer) => writer.removeObjects(toRemove), {
        shadowCastersChanged: true,
      });
    }
    for (const key of this.ownedMaterialKeys) this.host.removeMaterial(key);
    for (const key of this.ownedMeshKeys) this.host.removeMesh(key);
    for (const key of this.ownedTextureKeys) this.host.removeTexture(key);
    for (const key of this.ownedSamplerKeys) this.host.removeSampler(key);
    for (const range of this.ownedSkinRanges) {
      this.host.releaseSkinRange(range.offset, range.jointCount);
    }
    this.ownedSkinRanges.length = 0;
    this.ownedMaterialKeys.clear();
    this.ownedMeshKeys.clear();
    this.ownedTextureKeys.clear();
    this.ownedSamplerKeys.clear();
    this.ownedShaderKeys.clear();
    this.host.unregisterSceneSource(this.namespace);
  }

  private resolveResourceKey(
    key: KernelResourceKey,
    ownedSet: ReadonlySet<KernelResourceKey>,
  ): KernelResourceKey {
    const scoped = this.scopeKey(key);
    return ownedSet.has(scoped) ? scoped : key;
  }

  private scopeMaterialInput(
    input: KernelStandardMaterialInput,
    scopedKey: string,
  ): KernelStandardMaterialInput {
    const resolveTex = (k: KernelResourceKey | undefined): KernelResourceKey | undefined =>
      k === undefined ? undefined : this.resolveResourceKey(k, this.ownedTextureKeys);
    const resolveShader = (k: KernelResourceKey | undefined): KernelResourceKey | undefined =>
      k === undefined ? undefined : this.resolveResourceKey(k, this.ownedShaderKeys);
    const resolveSampler = (k: KernelResourceKey | undefined): KernelResourceKey | undefined =>
      k === undefined ? undefined : this.resolveResourceKey(k, this.ownedSamplerKeys);
    const scopedCustomBindings =
      input.customBindings === undefined
        ? undefined
        : input.customBindings.map((b) => {
            if (b.kind === 'texture' && b.textureKey !== undefined) {
              return { ...b, textureKey: resolveTex(b.textureKey) };
            }
            if (b.kind === 'sampler' && b.samplerKey !== undefined) {
              return { ...b, samplerKey: resolveSampler(b.samplerKey) };
            }
            return b;
          });
    return {
      ...input,
      key: scopedKey,
      ...(scopedCustomBindings === undefined ? {} : { customBindings: scopedCustomBindings }),
      ...(input.customShaderKey === undefined
        ? {}
        : { customShaderKey: resolveShader(input.customShaderKey) }),
      ...(input.customShadowShaderKey === undefined
        ? {}
        : { customShadowShaderKey: resolveShader(input.customShadowShaderKey) }),
      ...(input.samplerKey === undefined ? {} : { samplerKey: resolveSampler(input.samplerKey) }),
      baseColorTextureKey: resolveTex(input.baseColorTextureKey),
      normalTextureKey: resolveTex(input.normalTextureKey),
      metallicRoughnessTextureKey: resolveTex(input.metallicRoughnessTextureKey),
      emissiveTextureKey: resolveTex(input.emissiveTextureKey),
      occlusionTextureKey: resolveTex(input.occlusionTextureKey),
    };
  }

  private upsertIncrementalObject(obj: KernelStandardRenderObjectInput): void {
    const meshKey = this.resolveResourceKey(obj.meshKey, this.ownedMeshKeys);
    const matKey = this.resolveResourceKey(obj.materialKey, this.ownedMaterialKeys);
    const skinKey = obj.skinKey !== undefined ? this.scopeKey(obj.skinKey) : undefined;
    const binding =
      this.host.resolveObjectBinding(meshKey, matKey, skinKey) ??
      this.host.resolveObjectBinding(meshKey, matKey, obj.skinKey);
    if (binding === undefined) return;
    const skinSlot = obj.skinSlot ?? binding.skinSlotFromKey;
    const baseQueue = obj.queue ?? binding.queue;
    const transparent = binding.transparent || baseQueue > 2500;
    const queue = resolveIncrementalQueue(binding.skinned, binding.masked, baseQueue, transparent);
    const row = this.objects.update(
      obj,
      binding.meshId,
      binding.materialId,
      binding,
      sceneObjectFlags(obj, transparent, binding.masked, obj.castShadow !== false && !transparent),
      queue,
      skinSlot,
      binding.skinned && (skinSlot > 0 || queue === 2460),
    );
    const paramZ = encodeIncrementalParamZ(obj);
    const invChannels =
      obj.lightingChannels === undefined ? 0 : ~(obj.lightingChannels >>> 0) >>> 0;
    const paramX = obj.lodFade ?? 0;
    if (paramX !== 0) this.host.markLodFadeUsed?.();
    const { params, slot } = resolveIncrementalObjectDrawParams(obj, skinSlot);
    this.objects.updateParams(row, params, paramZ, slot, invChannels, paramX);
  }

  private syncIncrementalFallback(
    input: KernelSceneSourceIncrementalInput,
  ): KernelSceneSourceSyncMeta {
    if (input.removedEntityIds !== undefined) {
      for (const id of input.removedEntityIds) this.fallbackDrawsByEntity.delete(id);
    }
    if (input.upserts !== undefined) {
      for (const obj of input.upserts) {
        const meshKey = this.resolveResourceKey(obj.meshKey, this.ownedMeshKeys);
        const matKey = this.resolveResourceKey(obj.materialKey, this.ownedMaterialKeys);
        const draw = this.host.collectFallbackDrawForObject(obj, meshKey, matKey);
        if (draw !== undefined) this.fallbackDrawsByEntity.set(obj.entityId, draw);
        else this.fallbackDrawsByEntity.delete(obj.entityId);
      }
    }
    const ids = input.dirtyTransformEntityIds;
    const mats = input.dirtyTransformMatrices;
    const count = input.dirtyTransformCount ?? 0;
    if (ids !== undefined && mats !== undefined && count > 0) {
      for (let i = 0; i < count; i++) {
        const draw = this.fallbackDrawsByEntity.get(ids[i] as number);
        if (draw !== undefined) {
          draw.worldMatrix.set(mats.subarray(i * 16, i * 16 + 16));
        }
      }
    }
    const draws = Array.from(this.fallbackDrawsByEntity.values());
    const hasTransparent = draws.some((d) => d.transparent);
    const meta: KernelSceneSourceSyncMeta = {
      hasTransparent,
      skinnedObjectCount: 0,
      fallbackDraws: draws,
      shadowCastersChanged: true,
    };
    this.updateSyncMeta(meta);
    return meta;
  }

  private disposedError(method: string): Result<never, KernelError> {
    return kernelErr(
      'kernel-disposed',
      `KernelSceneSource.${method}`,
      'live scene source',
      `scene source '${this.namespace}' has been disposed`,
    );
  }
}
