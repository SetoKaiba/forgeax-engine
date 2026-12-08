import type { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { runtimeAssetReference, runtimeAssets } from '@forgeax/engine-assets-runtime/internal';
import type { World } from '@forgeax/engine-ecs';
import type { WorldReplicaDelta } from '@forgeax/engine-ecs/replica';
import { type Asset, err, type MaterialAsset, ok, type Result } from '@forgeax/engine-types';
import { Instances } from '../components/instances';
import { MeshRenderer } from '../components/mesh-renderer';
import { assetReferenceText, type RenderableSnapshot } from '../render-system-extract';
import type { RenderTargetTextureSource } from '../targets/contracts';
import { resolveRenderTargetMaterialSource } from '../targets/material-source';
import { isRenderTextureSourceToken, renderTextureSourceKey } from '../textures/source-token';
import { RenderPublicationError } from './contract';
import {
  EMPTY_INSTANCE_TRANSFORMS,
  type InstanceTransformReceiverStore,
  type PublishedInstanceTransforms,
  stagePublishedInstanceTransforms,
} from './instance-transforms';
import { RENDER_WORLD_COMPONENTS } from './render-world-components';
import type { PublishedRenderTargetSource } from './targets';

const SLOT_MASK = 0x00ff_ffff;
const INSTANCES_COMPONENT_INDEX = RENDER_WORLD_COMPONENTS.indexOf(Instances);

interface ReplicaMaterialMediaEntry {
  readonly targetSources: readonly PublishedRenderTargetSource[];
  readonly videoClips: readonly number[];
}

function resolveVideoClipHandle(
  value: unknown,
  assets: AssetRegistry,
  records: ReturnType<typeof runtimeAssets>,
): number | undefined {
  let handle: number | undefined;
  if (typeof value === 'number') {
    handle = value > 0 ? value : undefined;
  } else {
    const guid = assetReferenceText(value);
    if (guid !== undefined) handle = runtimeAssetReference(assets, guid);
  }
  if (handle === undefined || handle <= 0) return undefined;
  const kind = records.kind(handle);
  return kind.ok && kind.value === 'video' ? handle : undefined;
}

function extractMaterialTargetSource(source: unknown): PublishedRenderTargetSource | undefined {
  if (!isRenderTextureSourceToken(source) || source.source !== 'target') return undefined;
  const targetSource = source as RenderTargetTextureSource;
  const binding = resolveRenderTargetMaterialSource(targetSource);
  if (binding === undefined) {
    throw new RenderPublicationError({
      reason: 'shape',
      subject: 'unknown material target source',
    });
  }
  return {
    token: targetSource,
    target: binding.target,
    options: {
      aspect: 'color',
      dimension: binding.view.dimension,
      mipLevel: binding.view.mipLevel,
      ...(binding.view.mipChain ? { mipLevels: 'chain' as const } : {}),
    },
  };
}

function extractMaterialMediaEntry(
  material: MaterialAsset,
  assets: AssetRegistry,
): ReplicaMaterialMediaEntry | undefined {
  const values = material.values as Record<string, unknown> | undefined;
  if (values === undefined || values === null) return undefined;
  const records = runtimeAssets(assets);
  let targetSources: Map<string, PublishedRenderTargetSource> | undefined;
  let videoClips: Set<number> | undefined;
  for (const raw of Object.values(values)) {
    const directVideo = resolveVideoClipHandle(raw, assets, records);
    if (directVideo !== undefined) {
      videoClips ??= new Set();
      videoClips.add(directVideo);
      continue;
    }
    if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) continue;
    const rec = raw as Record<string, unknown>;
    const texVideo = resolveVideoClipHandle(rec.texture, assets, records);
    if (texVideo !== undefined) {
      videoClips ??= new Set();
      videoClips.add(texVideo);
    }
    const targetSrc = extractMaterialTargetSource(rec.source);
    if (targetSrc === undefined) continue;
    const key = renderTextureSourceKey(targetSrc.token);
    if (targetSources?.has(key)) continue;
    targetSources ??= new Map();
    targetSources.set(key, targetSrc);
  }
  if (targetSources === undefined && videoClips === undefined) return undefined;
  return {
    targetSources: targetSources === undefined ? [] : [...targetSources.values()],
    videoClips: videoClips === undefined ? [] : [...videoClips],
  };
}

/**
 * Incrementally tracks render-target texture sources and video clip handles referenced by
 * materials inside the publication asset closure. Zero per-frame work when materials are steady.
 */
export class ReplicaMaterialMediaTracker {
  private readonly entries = new Map<number, ReplicaMaterialMediaEntry>();
  private videoMaterialCount = 0;

  stage(
    assetRows: readonly (readonly [number, Asset, number])[],
    retired: readonly number[],
    assets: AssetRegistry,
  ): {
    readonly targetSources: readonly PublishedRenderTargetSource[];
    readonly hasVideoMaterials: boolean;
    readonly videoClipsByMaterial: ReadonlyMap<number, readonly number[]>;
    commit(): void;
  } {
    const staged = new Map<number, ReplicaMaterialMediaEntry | null>();
    for (const handle of retired) {
      if (this.entries.has(handle)) staged.set(handle, null);
    }
    for (const [handle, value] of assetRows) {
      if (value.kind !== 'material') {
        if (this.entries.has(handle)) staged.set(handle, null);
        continue;
      }
      staged.set(handle, extractMaterialMediaEntry(value, assets) ?? null);
    }
    const mergedTargets = new Map<string, PublishedRenderTargetSource>();
    let videoMap: Map<number, readonly number[]> | undefined;
    const visit = (handle: number, entry: ReplicaMaterialMediaEntry | undefined): void => {
      if (entry === undefined) return;
      for (const src of entry.targetSources) {
        const key = renderTextureSourceKey(src.token);
        if (!mergedTargets.has(key)) mergedTargets.set(key, src);
      }
      if (entry.videoClips.length > 0) {
        videoMap ??= new Map();
        videoMap.set(handle, entry.videoClips);
      }
    };
    for (const [handle, entry] of this.entries) {
      if (staged.has(handle)) continue;
      visit(handle, entry);
    }
    for (const [handle, entry] of staged) {
      visit(handle, entry ?? undefined);
    }
    return {
      targetSources: mergedTargets.size === 0 ? [] : [...mergedTargets.values()],
      hasVideoMaterials: videoMap !== undefined && videoMap.size > 0,
      videoClipsByMaterial: videoMap ?? EMPTY_VIDEO_MAP,
      commit: () => {
        for (const [handle, entry] of staged) {
          const prev = this.entries.get(handle);
          if (prev !== undefined && prev.videoClips.length > 0) this.videoMaterialCount--;
          if (entry === null) {
            this.entries.delete(handle);
          } else {
            this.entries.set(handle, entry);
            if (entry.videoClips.length > 0) this.videoMaterialCount++;
          }
        }
      },
    };
  }

  hasKnownVideoMaterials(): boolean {
    return this.videoMaterialCount > 0;
  }

  clear(): void {
    this.entries.clear();
    this.videoMaterialCount = 0;
  }
}

const EMPTY_VIDEO_MAP: ReadonlyMap<number, readonly number[]> = new Map();

/** Collects `(entity -> videoClips)` only for scenes that actually hold video-backed materials. */
export function collectReplicaVideoConsumers(
  world: World,
  videoClipsByMaterial: ReadonlyMap<number, readonly number[]>,
): Map<number, readonly number[]> {
  const out = new Map<number, readonly number[]>();
  if (videoClipsByMaterial.size === 0) return out;
  const query = world.query({ read: [MeshRenderer] });
  if (!query.ok) return out;
  query.value.forEach((row) => {
    const mats = row.get(MeshRenderer).materials;
    let clips: Set<number> | undefined;
    for (let i = 0; i < mats.length; i++) {
      const handle = Number(mats[i]);
      const found = videoClipsByMaterial.get(handle);
      if (found === undefined) continue;
      clips ??= new Set();
      for (const clip of found) clips.add(clip);
    }
    if (clips !== undefined) out.set(row.entity as number, [...clips]);
  });
  return out;
}

type InstancesSnapshot = NonNullable<RenderableSnapshot['instances']>;

/** Receiver-side out-of-band `Instances.transforms` rehydration for `WorldReplicaDelta`. */
export class ReplicaInstanceTransformRehydrator {
  private readonly slotToEntity = new Map<number, number>();
  private readonly latest = new Map<number, InstancesSnapshot>();

  constructor(private readonly store: InstanceTransformReceiverStore) {}

  private forgetEntity(entity: number): void {
    this.store.delete(entity);
    this.latest.delete(entity);
    const slot = entity & SLOT_MASK;
    if (this.slotToEntity.get(slot) === entity) this.slotToEntity.delete(slot);
  }

  rehydrate(
    delta: WorldReplicaDelta,
    instanceTransforms: PublishedInstanceTransforms | undefined,
  ): Result<WorldReplicaDelta, RenderPublicationError> {
    if (delta.baseline) {
      this.store.clear();
      this.latest.clear();
      this.slotToEntity.clear();
    }
    for (const slot of delta.removed) {
      const prev = this.slotToEntity.get(slot);
      if (prev !== undefined) this.forgetEntity(prev);
    }
    if (instanceTransforms !== undefined) {
      const staged = stagePublishedInstanceTransforms(instanceTransforms);
      if (staged === undefined) {
        return err(
          new RenderPublicationError({
            reason: 'shape',
            subject: 'invalid published instance transforms',
          }),
        );
      }
      for (const [entityKey, entry] of staged.byEntity) {
        const existing = this.latest.get(entityKey);
        if (existing !== undefined && existing.instanceCount === entry.totalCount) {
          this.latest.set(
            entityKey,
            this.store.applyDelta(entityKey, existing, entry, staged.floats),
          );
        } else {
          this.store.delete(entityKey);
          const reconstructed = this.store.reconstructForUpsert(
            entry.totalCount,
            entry,
            staged.floats,
            existing,
          );
          if (reconstructed === undefined) {
            return err(
              new RenderPublicationError({
                reason: 'shape',
                subject: 'incomplete published instance transforms',
              }),
            );
          }
          this.latest.set(entityKey, {
            cacheKey: entityKey,
            archVersion: 0,
            instanceCount: entry.totalCount,
            transforms: reconstructed,
          });
        }
        this.slotToEntity.set(entityKey & SLOT_MASK, entityKey);
      }
    }
    if (INSTANCES_COMPONENT_INDEX < 0) return ok(delta);
    for (const section of delta.sections) {
      if (section.component !== INSTANCES_COMPONENT_INDEX) continue;
      for (const absentEntity of section.absent) {
        this.forgetEntity(absentEntity);
      }
      for (let i = 0; i < section.entities.length; i++) {
        const entity = section.entities[i] as number;
        const value = section.values[i];
        if (value === undefined) continue;
        if (value.transforms === null) {
          value.transforms = this.latest.get(entity)?.transforms ?? EMPTY_INSTANCE_TRANSFORMS;
        } else {
          this.forgetEntity(entity);
        }
      }
    }
    return ok(delta);
  }

  clear(): void {
    this.store.clear();
    this.latest.clear();
    this.slotToEntity.clear();
  }
}
