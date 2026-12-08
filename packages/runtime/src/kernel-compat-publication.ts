// `RenderPublicationMessage` receiver for `createKernelCompatRenderer.draw({ publication })`.
// Holds a replica World of the source's render components and the received assets, so a
// publication frame runs the same `KernelRenderHost` frontend as an attached World frame.

import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { World } from '@forgeax/engine-ecs';
import { syncMirroredWorldTime } from '@forgeax/engine-ecs/internal';
import { createWorldReplica, type WorldReplica } from '@forgeax/engine-ecs/replica';
import {
  MeshFilter,
  type RenderError,
  RenderPublicationError,
  type RenderPublicationMessage,
  type RenderSceneBounds,
  setLightFunctionAtlasSettings,
} from '@forgeax/engine-render';
import {
  applyReceivedActiveCamera,
  applyReceivedAssetPatch,
  decodeRenderPublication,
  InstanceTransformReceiverStore,
  installPublicationPrograms,
  markWorldTransformsPrePropagated,
  RENDER_WORLD_COMPONENTS,
  type RenderPublication,
  ReplicaInstanceTransformRehydrator,
  receivedAssetRank,
  remapReceivedAsset,
} from '@forgeax/engine-render/internal';
import {
  type Asset,
  type AssetHandle,
  err,
  type MeshAsset,
  ok,
  type Result,
} from '@forgeax/engine-types';
import { computeEntityWorldBounds } from './kernel-compat-surface-helpers';

type RenderPublicationMetadata = RenderPublication['metadata'];

function shapeError(subject: string): RenderError {
  return new RenderPublicationError({ reason: 'shape', subject }) as unknown as RenderError;
}

export class KernelCompatPublicationReceiver {
  private readonly assets: AssetRegistry;
  private readonly world: World;
  private readonly replica: WorldReplica;
  private readonly instanceRehydrator = new ReplicaInstanceTransformRehydrator(
    new InstanceTransformReceiverStore(),
  );
  private acceptedMetadata: RenderPublicationMetadata | undefined;
  private lastIdentity: { readonly source: string; readonly epoch: number } | undefined;
  private lastPacket: RenderPublication | undefined;
  private readonly resolvePreparedMesh:
    | ((handle: number, revision: number) => MeshAsset | undefined)
    | undefined;
  private readonly onPreparedMeshAdopted: ((handle: number, revision: number) => void) | undefined;
  private readonly sourceAssets = new Map<number, AssetHandle>();
  private readonly sourceOfLocal = new Map<number, number>();
  private readonly sourceValues = new Map<number, Asset>();
  private readonly guidToLocal = new Map<string, AssetHandle>();
  /** Published asset versions an editor-assistance frame may still name, by `handle:revision`. */
  private readonly versionedAssets = new Map<string, Asset>();
  private lastEditorAssistance: unknown;
  private assetMappingChanged = false;

  constructor(options?: {
    readonly resolvePreparedMesh?:
      | ((handle: number, revision: number) => MeshAsset | undefined)
      | undefined;
    readonly onPreparedMeshAdopted?: ((handle: number, revision: number) => void) | undefined;
    readonly shaderRegistry?: AssetRegistry['shaderRegistry'];
  }) {
    this.assets = new AssetRegistry(
      options?.shaderRegistry === undefined ? {} : { shaderRegistry: options.shaderRegistry },
    );
    Object.assign(this.assets, {
      findByGuid: (guid: string) => this.guidToLocal.get(guid.toLowerCase()),
    });
    this.resolvePreparedMesh = options?.resolvePreparedMesh;
    this.onPreparedMeshAdopted = options?.onPreparedMeshAdopted;
    this.world = new World({ assets: this.assets });
    markWorldTransformsPrePropagated(this.world);
    this.replica = createWorldReplica(this.world, RENDER_WORLD_COMPONENTS, {
      remapAsset: (handle) => (this.sourceAssets.get(handle) as number | undefined) ?? 0,
    });
  }

  private forgetLocal(sourceHandle: number): void {
    const local = this.sourceAssets.get(sourceHandle);
    if (local === undefined) return;
    this.assets.release(local);
    this.sourceAssets.delete(sourceHandle);
    this.sourceOfLocal.delete(local as number);
    for (const [guid, handle] of this.guidToLocal) {
      if (handle === local) this.guidToLocal.delete(guid);
    }
  }

  private upsertSourceRow(sourceHandle: number, rawValue: Asset, guid?: string): void {
    const value = remapReceivedAsset(this.assets, rawValue, this.sourceAssets);
    this.sourceValues.set(sourceHandle, rawValue);
    let local = this.sourceAssets.get(sourceHandle);
    if (local === undefined || !this.assets.replace(local, value as never).ok) {
      this.forgetLocal(sourceHandle);
      const created = this.assets.create(value as never);
      if (!created.ok) return;
      local = created.value;
      this.sourceAssets.set(sourceHandle, local);
      this.sourceOfLocal.set(local as number, sourceHandle);
      this.assetMappingChanged = true;
    }
    if (guid !== undefined && guid.length > 0) this.guidToLocal.set(guid.toLowerCase(), local);
  }

  private syncAssets(packet: RenderPublication): Result<void, RenderError> {
    for (const retired of packet.retiredAssets) {
      this.forgetLocal(retired);
      this.sourceValues.delete(retired);
    }
    for (const retired of packet.retiredAssetVersions ?? []) {
      this.versionedAssets.delete(`${retired.handle}:${retired.revision}`);
    }
    if (packet.programs.length > 0) installPublicationPrograms(this.assets, packet.programs);
    const rows: {
      readonly handle: number;
      readonly value: Asset;
      readonly guid?: string | undefined;
    }[] = [];
    for (const versionRow of packet.assetVersions ?? []) {
      const value =
        versionRow.value ??
        (versionRow.preparedRevision === undefined
          ? undefined
          : (this.resolvePreparedMesh?.(versionRow.handle, versionRow.preparedRevision) as
              | Asset
              | undefined));
      if (value === undefined) continue;
      this.versionedAssets.set(`${versionRow.handle}:${versionRow.revision}`, value);
      if (!this.sourceAssets.has(versionRow.handle)) {
        rows.push({ handle: versionRow.handle, value });
      }
    }
    for (const row of packet.assets) rows.push(row);
    for (const prepared of packet.preparedAssets ?? []) {
      const mesh = this.resolvePreparedMesh?.(prepared.handle, prepared.revision);
      if (mesh === undefined) continue;
      this.versionedAssets.set(`${prepared.handle}:${prepared.revision}`, mesh as unknown as Asset);
      rows.push({ handle: prepared.handle, value: mesh as unknown as Asset });
      this.onPreparedMeshAdopted?.(prepared.handle, prepared.revision);
    }
    // Dependencies first; rows of one rank keep their published order.
    rows.sort((a, b) => receivedAssetRank(a.value) - receivedAssetRank(b.value));
    for (const row of rows) this.upsertSourceRow(row.handle, row.value, row.guid);
    for (const patch of packet.assetPatches) {
      const patched = applyReceivedAssetPatch(this.assets, patch, this.sourceAssets);
      if (!patched.ok) return err(patched.error as unknown as RenderError);
    }
    return ok(undefined);
  }

  hasPublishedEntity(entityKey: number): boolean {
    return this.replica.entity(entityKey) !== undefined;
  }

  lastAcceptedPacket(): RenderPublication | undefined {
    return this.lastPacket;
  }

  bounds(
    identity: { readonly source: string; readonly epoch: number },
    entityKey: number,
  ): RenderSceneBounds | undefined {
    if (
      this.lastIdentity === undefined ||
      this.lastIdentity.source !== identity.source ||
      this.lastIdentity.epoch !== identity.epoch
    ) {
      return undefined;
    }
    const entity = this.replica.entity(entityKey);
    return entity === undefined
      ? undefined
      : computeEntityWorldBounds(this.world, entity, this.assets);
  }

  /** Source mesh handle of every published entity that holds a mesh, by source entity. */
  drawnEntityMeshes(): ReadonlyMap<number, number> {
    const out = new Map<number, number>();
    this.replica.forEach((source, entity) => {
      if (!this.world.hasComponent(entity, MeshFilter)) return;
      const filter = this.world.get(entity, MeshFilter);
      if (!filter.ok) return;
      out.set(source, this.sourceOfLocal.get(filter.value.assetHandle as number) ?? 0);
    });
    return out;
  }

  getEditorAssistance(): unknown {
    return this.lastEditorAssistance;
  }

  resolvePublishedMesh = (handle: number, revision?: number): MeshAsset | undefined => {
    if (revision !== undefined) {
      const version = this.versionedAssets.get(`${handle}:${revision}`);
      if (version !== undefined && version.kind === 'mesh') return version;
      const prepared = this.resolvePreparedMesh?.(handle, revision);
      if (prepared !== undefined) return prepared;
    }
    const current = this.sourceValues.get(handle);
    return current !== undefined && current.kind === 'mesh' ? current : undefined;
  };

  accept(message: RenderPublicationMessage): Result<World, RenderError> {
    const decoded = decodeRenderPublication(message, this.acceptedMetadata);
    if (!decoded.ok) return err(decoded.error as unknown as RenderError);
    const packet = decoded.value;
    this.acceptedMetadata = packet.metadata;
    this.lastIdentity = { source: packet.source, epoch: packet.epoch };
    this.lastPacket = packet;
    const assetsSynced = this.syncAssets(packet);
    if (!assetsSynced.ok) return assetsSynced;
    if (packet.replica === undefined) {
      return err(shapeError('publication carries no render World delta'));
    }
    const rehydrated = this.instanceRehydrator.rehydrate(packet.replica, packet.instanceTransforms);
    if (!rehydrated.ok) return err(rehydrated.error as unknown as RenderError);
    const applied = this.replica.apply(packet.replica);
    if (!applied.ok) return err(shapeError(applied.error.message));
    if (this.assetMappingChanged) {
      this.assetMappingChanged = false;
      const resolved = this.replica.resolveReferences();
      if (!resolved.ok) return err(shapeError(resolved.error.message));
    }
    if (packet.time !== undefined) {
      syncMirroredWorldTime(this.world, packet.time);
    }
    if (packet.metadata.lightFunctionAtlasSettings !== undefined) {
      setLightFunctionAtlasSettings(this.world, packet.metadata.lightFunctionAtlasSettings);
    }
    applyReceivedActiveCamera(this.world, packet.metadata.activeCamera, (source) =>
      this.replica.entity(source),
    );
    const editor = packet.features.find((row) => row.identity === 'forgeax.editor-assistance');
    this.lastEditorAssistance =
      editor !== undefined && editor.failure === undefined ? editor.data : undefined;
    return ok(this.world);
  }

  dispose(): void {
    this.instanceRehydrator.clear();
    this.replica.clear();
    for (const h of this.sourceAssets.values()) this.assets.release(h);
    this.sourceAssets.clear();
    this.sourceOfLocal.clear();
    this.sourceValues.clear();
    this.guidToLocal.clear();
    this.versionedAssets.clear();
    this.lastEditorAssistance = undefined;
    this.acceptedMetadata = undefined;
    this.lastIdentity = undefined;
    this.lastPacket = undefined;
    this.assets.dispose();
  }
}
