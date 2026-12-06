import type { RenderReadLease } from '@forgeax/engine-ecs/projection';
import type { DirectionalShadowQuality } from '../components/directional-shadow-filter';
import { type MeshChange, type MeshChanges, ShadowMeshReads } from '../device/mesh-changes';
import { viewFeaturesOf } from '../features/view-feature-work';
import type {
  DirectionalShadowCacheInspection,
  DirectionalShadowCacheInvalidationDetail,
  ShadowViewInvalidationReason,
} from '../inspection-types';
import type { RenderResourceScope } from '../publication/resource-scope';
import type { MaterialSnapshot, RenderableSnapshot } from '../render-system-extract';
import { CapturedSceneTransform } from '../scene/captured-transform';
import { sparseRowsOf } from '../scene/frame-list';
import type { MaterialFrame } from '../scene/material-dispatch';
import { type ShadowMaterialContent, sameShadowMaterial } from '../scene/material-shadow-content';
import type {
  PersistentShadowCasterProjection,
  ShadowPublicationSource,
} from '../scene/render-scene';
import { terrainDrawSection } from '../terrain/source';
import type { ViewLights } from '../world/render-lights';
import {
  captureDirectionalMatrices,
  currentDirectionalShadowPublication,
  directionalShadowSourceChanged,
  sameDirectionalShadowMaterials,
} from './directional-cascade-cadence';
import type {
  DirectionalShadowCache,
  DirectionalShadowWorldState,
  RenderFrameState,
} from './frame-snapshot';

export interface ShadowMeshInput {
  readonly reads: ShadowMeshReads;
  readonly epoch: number;
  readonly change: MeshChange;
}

export function shadowMeshInputCurrent(input: ShadowMeshInput): boolean {
  return input.reads.fixed && input.reads.changes.epoch === input.epoch;
}

/** One result of the real shadow query; quiet frames borrow its leases as a root. */
export function shadowMeshReadsForQuery(
  cached: DirectionalShadowCache | null,
  sourceScope: RenderResourceScope,
  casters: PersistentShadowCasterProjection,
  changes: MeshChanges,
  directMeshDomain?: object | null,
): ShadowMeshInput {
  const old = cached?.meshReads;
  if (
    old?.fixed &&
    old.changes === changes &&
    directMeshDomain !== null &&
    old.directMeshDomain === directMeshDomain &&
    cached?.casterContent?.owner === casters.content.owner &&
    cached.casterContent.dispatchRevision === casters.content.dispatchRevision &&
    cached.casterContent.publicationSource?.resources ===
      casters.content.publicationSource?.resources &&
    cached.sourceScope === sourceScope
  ) {
    const change = changes.query(cached.meshEpoch, old.generation, old.tokens);
    if (change !== 'invalidated') return { reads: old.retain(), epoch: changes.epoch, change };
  }
  return {
    reads: new ShadowMeshReads(changes, directMeshDomain),
    epoch: changes.epoch,
    change: 'invalidated',
  };
}

export interface DirectionalShadowCacheDecision {
  /** Why the retained directional layers cannot be reused; undefined on reuse. */
  readonly miss: ShadowViewInvalidationReason | undefined;
  readonly next: DirectionalShadowCache | null;
}

interface MutableDirectionalShadowCacheStats {
  hits: number;
  misses: number;
  lastInvalidationDetail: DirectionalShadowCacheInvalidationDetail | undefined;
}

const directionalShadowCacheStats = new WeakMap<
  RenderFrameState,
  MutableDirectionalShadowCacheStats
>();

const EMPTY_CACHE_INSPECTION: DirectionalShadowCacheInspection = Object.freeze({
  hits: 0,
  misses: 0,
});

/** Cumulative directional shadow cache hit/miss counters and latest invalidation detail. */
export function inspectDirectionalShadowCache(
  frameState: RenderFrameState,
): DirectionalShadowCacheInspection {
  const stats = directionalShadowCacheStats.get(frameState);
  if (stats === undefined) return EMPTY_CACHE_INSPECTION;
  return Object.freeze({
    hits: stats.hits,
    misses: stats.misses,
    ...(stats.lastInvalidationDetail === undefined
      ? {}
      : { lastInvalidationDetail: stats.lastInvalidationDetail }),
  });
}

function recordCacheOutcome(
  frameState: RenderFrameState,
  invalidation: DirectionalShadowCacheInvalidationDetail | undefined,
): void {
  let stats = directionalShadowCacheStats.get(frameState);
  if (stats === undefined) {
    stats = { hits: 0, misses: 0, lastInvalidationDetail: undefined };
    directionalShadowCacheStats.set(frameState, stats);
  }
  if (invalidation === undefined) {
    stats.hits += 1;
    return;
  }
  stats.misses += 1;
  stats.lastInvalidationDetail = Object.freeze(invalidation);
}

function formatMaterialDetail(snapshot: MaterialSnapshot | undefined): string | undefined {
  if (snapshot === undefined) return undefined;
  return snapshot.materialHandle !== undefined
    ? `${snapshot.materialShaderId}#${snapshot.materialHandle}`
    : snapshot.materialShaderId;
}

function firstChangedShadowMaterialDetail(
  previousMaterials: MaterialFrame | undefined,
  nextMaterials: MaterialFrame | undefined,
): string {
  if (previousMaterials === undefined || nextMaterials === undefined)
    return 'material-frame-missing';
  if (previousMaterials === nextMaterials) return 'shadow-material-content';
  let shadowDiff: string | undefined;
  let anyDiff: string | undefined;
  nextMaterials.changesSince(previousMaterials, (before, after) => {
    if (shadowDiff !== undefined) return;
    const label = formatMaterialDetail(after?.snapshot ?? before?.snapshot);
    if (anyDiff === undefined && label !== undefined) anyDiff = label;
    if (!sameShadowMaterial(before?.snapshot, after?.snapshot)) shadowDiff = label;
  });
  return shadowDiff ?? anyDiff ?? 'shadow-material-content';
}

function readWorldState(lease: RenderReadLease): DirectionalShadowWorldState {
  return {
    worldIdentity: lease.worldIdentity,
    version: lease.captureVersion(),
  };
}

function sameWorldState(
  cached: DirectionalShadowCache,
  sourceScope: RenderResourceScope,
  lease: RenderReadLease | undefined,
): boolean {
  const state = cached.worldStateToken;
  if (
    lease === undefined ||
    state === undefined ||
    cached.sourceScope !== sourceScope ||
    state.worldIdentity !== lease.worldIdentity
  )
    return false;
  try {
    const changes = lease.readChanges(state.version);
    return (
      changes.version.structureEpoch === state.version.structureEpoch &&
      changes.world.changedComponentIds.length === 0
    );
  } catch {
    return false;
  }
}

// Joint poses can change without a renderable mutation. Borrow the fixed scene's
// membership, or inspect this frame's actual sources where no owner can prove it.
function hasDeformingCaster(casters: PersistentShadowCasterProjection): boolean {
  const deforming = casters.hasDeformingCaster;
  if (deforming !== undefined) return deforming;
  for (const source of sparseRowsOf(casters.renderables, 'skin'))
    if (source.skinBinding !== undefined) return true;
  return false;
}

/**
 * The same proof the GPU-driven shadow views use: unchanged persistent caster
 * content keeps the atlas even when the ECS changed elsewhere, such as a
 * camera Transform.
 */
function sameCasterContent(
  cached: DirectionalShadowCache,
  sourceScope: RenderResourceScope,
  lease: RenderReadLease | undefined,
  casters: PersistentShadowCasterProjection | undefined,
  publicationSource: ShadowPublicationSource | undefined,
  materialsMatch: boolean,
): boolean {
  const previous = cached.casterContent;
  if (
    casters === undefined ||
    previous === undefined ||
    previous.owner !== casters.content.owner ||
    previous.sceneRevision !== casters.content.sceneRevision ||
    previous.dispatchRevision !== casters.content.dispatchRevision ||
    !materialsMatch ||
    cached.sourceScope !== sourceScope
  )
    return false;
  if (publicationSource !== undefined) {
    if (previous.publicationSource?.resources !== publicationSource.resources) return false;
  } else if (lease === undefined || cached.worldStateToken?.worldIdentity !== lease.worldIdentity)
    return false;
  return !hasDeformingCaster(casters);
}

function sameTerrainShadowContent(
  previous: PersistentShadowCasterProjection['content'] | undefined,
  current: PersistentShadowCasterProjection['content'] | undefined,
): boolean {
  const before = previous?.viewDraws,
    now = current?.viewDraws;
  let i = 0,
    j = 0;
  for (;;) {
    let a: RenderableSnapshot | undefined, b: RenderableSnapshot | undefined;
    while (i < (before?.length ?? 0)) {
      a = before?.at(i++);
      if (a?.terrainSection !== undefined) break;
    }
    while (j < (now?.length ?? 0)) {
      b = now?.at(j++);
      if (b?.terrainSection !== undefined) break;
    }
    const section = a?.terrainSection,
      next = b?.terrainSection;
    if (a === undefined || b === undefined || section === undefined || next === undefined)
      return section === undefined && next === undefined;
    if (
      a.entityKey !== b.entityKey ||
      section.index !== next.index ||
      a.assetHandle !== b.assetHandle ||
      section.source.asset.columns !== next.source.asset.columns ||
      section.source.asset.rows !== next.source.asset.rows ||
      section.source.asset.spacing !== next.source.asset.spacing ||
      section.source.asset.subsectionVertices !== next.source.asset.subsectionVertices ||
      terrainDrawSection(section.source, section.index).heights !==
        terrainDrawSection(next.source, next.index).heights ||
      section.lod !== next.lod ||
      section.neighbors.length !== next.neighbors.length
    )
      return false;
    for (let edge = 0; edge < section.neighbors.length; edge++)
      if (section.neighbors[edge] !== next.neighbors[edge]) return false;
    // Terrain admits translation-only transforms.
    const pose = CapturedSceneTransform.storage(a.transform);
    const nextPose = CapturedSceneTransform.storage(b.transform);
    for (let axis = 12; axis <= 14; axis++)
      if (CapturedSceneTransform.lane(pose, axis) !== CapturedSceneTransform.lane(nextPose, axis))
        return false;
  }
}

function sameDirectionalShadowQuality(
  previous: DirectionalShadowQuality,
  next: DirectionalShadowQuality,
): boolean {
  if (previous.kind !== next.kind) return false;
  if (previous.kind === 'pcf-vogel' || previous.kind === 'pcf-soft') return true;
  if (previous.kind === 'pcf' && next.kind === 'pcf') return previous.kernel === next.kernel;
  if (previous.kind !== 'pcss' || next.kind !== 'pcss') return false;
  return (
    previous.preset === next.preset &&
    previous.angularRadiusRadians === next.angularRadiusRadians &&
    previous.maxPenumbraTexels === next.maxPenumbraTexels
  );
}

function sameDirectionalShadowConfig(
  cached: DirectionalShadowCache,
  shadowMapSize: number,
  cascadeCount: number,
  quality: DirectionalShadowQuality,
  pipelineHandle: number,
  target: DirectionalShadowCache['depthTarget'],
): boolean {
  return (
    cached.shadowMapSize === shadowMapSize &&
    cached.cascadeCount === cascadeCount &&
    sameDirectionalShadowQuality(cached.directionalShadowQuality, quality) &&
    cached.pipelineHandle === pipelineHandle &&
    target !== undefined &&
    cached.depthTarget === target
  );
}

interface DirectionalShadowMissContext {
  readonly cached: DirectionalShadowCache | null;
  readonly sourceScope: RenderResourceScope;
  readonly lease: RenderReadLease | undefined;
  readonly shadowMapSize: number;
  readonly cascadeCount: number;
  readonly quality: DirectionalShadowQuality;
  readonly pipelineHandle: number;
  readonly target: DirectionalShadowCache['depthTarget'];
  readonly mesh: ShadowMeshInput;
  readonly casters: PersistentShadowCasterProjection | undefined;
  readonly publicationSource: ShadowPublicationSource | undefined;
  readonly shadowMaterials: readonly ShadowMaterialContent[] | undefined;
  readonly lodSelection: object | undefined;
  readonly cadenceSource: Parameters<typeof directionalShadowSourceChanged>[1] | undefined;
  readonly matrices: readonly Float32Array[];
}

function classifyDirectionalShadowMiss(
  input: DirectionalShadowMissContext,
): DirectionalShadowCacheInvalidationDetail | undefined {
  const { cached, mesh, casters, cadenceSource } = input;
  if (cached === null) return { reason: 'first-publication', cause: 'first-publication' };
  if (
    !sameDirectionalShadowConfig(
      cached,
      input.shadowMapSize,
      input.cascadeCount,
      input.quality,
      input.pipelineHandle,
      input.target,
    )
  )
    return { reason: 'configuration-changed', cause: 'configuration' };
  const prevMaterials = cached.casterContent?.materials;
  const nextMaterials = casters?.content.materials;
  const materialsMatch = sameDirectionalShadowMaterials(
    prevMaterials,
    nextMaterials,
    cached.shadowMaterials,
    input.shadowMaterials,
  );
  if (cadenceSource !== undefined) {
    if (mesh.change !== 'quiet') return { reason: 'source-changed', cause: 'mesh' };
    if (!materialsMatch)
      return {
        reason: 'source-changed',
        cause: 'material',
        detail: firstChangedShadowMaterialDetail(prevMaterials, nextMaterials),
      };
    if (!sameTerrainShadowContent(cached.casterContent, casters?.content))
      return { reason: 'source-changed', cause: 'terrain' };
    if (directionalShadowSourceChanged(cached, cadenceSource))
      return { reason: 'source-changed', cause: 'source' };
  }
  if (!materialsMatch)
    return {
      reason: 'content-changed',
      cause: 'material',
      detail: firstChangedShadowMaterialDetail(prevMaterials, nextMaterials),
    };
  if (
    mesh.change !== 'quiet' ||
    cached.meshReads !== mesh.reads ||
    cached.lodSelection !== input.lodSelection
  )
    return { reason: 'content-changed', cause: 'mesh' };
  if (
    cadenceSource === undefined &&
    !sameTerrainShadowContent(cached.casterContent, casters?.content)
  )
    return { reason: 'content-changed', cause: 'terrain' };
  if (
    !(
      sameWorldState(cached, input.sourceScope, input.lease) ||
      sameCasterContent(
        cached,
        input.sourceScope,
        input.lease,
        casters,
        input.publicationSource,
        materialsMatch,
      )
    )
  )
    return { reason: 'content-changed', cause: 'world-state' };
  if (input.matrices !== cached.lightViewProj)
    return { reason: 'view-changed', cause: 'view-matrix' };
  return undefined;
}

export function prepareDirectionalShadowCache(
  frameState: RenderFrameState,
  sourceScope: RenderResourceScope,
  lease: RenderReadLease | undefined,
  lights: ViewLights,
  shadowMapSize: number | undefined,
  mesh: ShadowMeshInput | undefined,
  casters: PersistentShadowCasterProjection | undefined,
  shadowMaterials?: readonly ShadowMaterialContent[],
  lodSelection?: object,
): DirectionalShadowCacheDecision {
  const cascadeCount = lights.cascades?.cascadeCount;
  const lightViewProj = lights.cascades?.lightViewProj;
  const quality = lights.cascades?.directionalShadowQuality;
  // GPU feature buffers can change without an ECS mesh mutation. Until a
  // producer provides a stable content revision, never reuse their shadow atlas.
  if (
    viewFeaturesOf(frameState).work.plans.some(({ plan }) =>
      plan.passes.some((pass) => pass.kind === 'shadow-caster'),
    )
  ) {
    recordCacheOutcome(frameState, {
      reason: 'feature-draws',
      cause: 'source',
      detail: 'feature-draws',
    });
    return { miss: 'feature-draws', next: null };
  }
  if (
    frameState.compiledFrameGraph === null ||
    shadowMapSize === undefined ||
    shadowMapSize <= 0 ||
    cascadeCount === undefined ||
    cascadeCount <= 0 ||
    lightViewProj === undefined ||
    quality === undefined ||
    mesh === undefined ||
    !shadowMeshInputCurrent(mesh) ||
    mesh.reads.tokens.size === 0
  ) {
    recordCacheOutcome(frameState, {
      reason: 'uncached',
      cause: 'configuration',
      detail: 'uncached',
    });
    return { miss: 'uncached', next: null };
  }

  const cached = frameState.directionalShadowCache;
  const hasReadLease = lease !== undefined;
  const publicationSource =
    lights.directionalCsmConfig?.staggerCascades === true
      ? currentDirectionalShadowPublication(sourceScope, casters, cached)
      : undefined;
  if (!hasReadLease && publicationSource === undefined) {
    // No current source witness: avoid preparing a token that cannot be retained.
    recordCacheOutcome(frameState, {
      reason: 'uncached',
      cause: 'configuration',
      detail: 'uncached',
    });
    return { miss: 'uncached', next: null };
  }
  const meshReads = mesh.reads;
  const cadenceSource =
    lights.directionalCsmConfig?.staggerCascades === true &&
    (hasReadLease || publicationSource !== undefined)
      ? {
          sourceScope,
          worldStateToken: lease === undefined ? undefined : readWorldState(lease),
          shadowMaterials,
          meshReads,
          lodSelection,
          casterContent: casters?.content,
        }
      : undefined;
  const matrices = captureDirectionalMatrices(lightViewProj, cached?.lightViewProj);
  const graph = frameState.compiledFrameGraph;
  const target =
    graph.directionalShadowViewCount === 'current'
      ? frameState.shadowDepthLayers?.allocation('directional-shadow-depth')
      : graph.topologyKey;
  const invalidation = classifyDirectionalShadowMiss({
    cached,
    sourceScope,
    lease,
    shadowMapSize,
    cascadeCount,
    quality,
    pipelineHandle: frameState.installedPipelineHandle,
    target,
    mesh,
    casters,
    publicationSource,
    shadowMaterials,
    lodSelection,
    cadenceSource,
    matrices,
  });
  recordCacheOutcome(frameState, invalidation);
  const miss = invalidation?.reason;
  if (miss === undefined)
    return {
      miss: undefined,
      // Unrelated publications advance only after this hit actually submits.
      next:
        cached !== null && cached.meshEpoch !== mesh.epoch
          ? { ...cached, meshEpoch: mesh.epoch }
          : null,
    };

  const worldStateToken =
    cadenceSource?.worldStateToken ?? (lease === undefined ? undefined : readWorldState(lease));

  return {
    miss,
    next: {
      sourceScope,
      worldStateToken,
      shadowMaterials,
      pipelineHandle: frameState.installedPipelineHandle,
      depthTarget: target,
      shadowMapSize,
      cascadeCount,
      directionalShadowQuality: quality,
      lightViewProj: matrices,
      meshReads,
      meshEpoch: mesh.epoch,
      lodSelection,
      casterContent: casters?.content,
    },
  };
}
