import type { ShadowViewInvalidationReason } from '../inspection-types';
import type { RenderResourceScope } from '../publication/resource-scope';
import type { DirectionalCsmConfig } from '../render-system-extract';
import type { MaterialFrame } from '../scene/material-dispatch';
import {
  type ShadowMaterialContent,
  sameShadowMaterialFrames,
} from '../scene/material-shadow-content';
import type {
  PersistentShadowCasterProjection,
  ShadowPublicationSource,
} from '../scene/render-scene';
import type { DirectionalCascades } from '../world/render-lights';
import type { DirectionalShadowCache } from './frame-snapshot';

type DirectionalCascadeCadenceLights = {
  readonly cascades?: Pick<DirectionalCascades, 'cascadeCount' | 'lightViewProj'> | undefined;
  readonly directionalCsmConfig?: Pick<DirectionalCsmConfig, 'staggerCascades'> | undefined;
};

export interface DirectionalCascadeCadenceState {
  readonly lightViewProj: readonly Float32Array[];
  readonly stale: readonly boolean[];
  /** Advances only when the caller promotes a successfully submitted candidate. */
  readonly frame: number;
}

/** Cascade zero plus at most one far cascade is due on a content-miss frame. */
export function directionalCascadeDue(cascade: number, frame: number): boolean {
  if (cascade <= 0) return true;
  const period = 2 ** cascade;
  return frame % period === period / 2;
}

function sameMatrix(a: Float32Array | undefined, b: Float32Array | undefined): boolean {
  if (a === undefined || b === undefined || a.length !== b.length) return false;
  for (let index = 0; index < a.length; index += 1) {
    if (a[index] !== b[index]) return false;
  }
  return true;
}

/** Publish fitted values independently of mutable light scratch. Only changed splits need storage. */
export function captureDirectionalMatrices(
  current: readonly Float32Array[],
  previous: readonly Float32Array[] | undefined,
): readonly Float32Array[] {
  let rows: Float32Array[] | undefined;
  for (let index = 0; index < current.length; index++) {
    const value = current[index] as Float32Array;
    const prior = previous?.[index];
    if (prior !== undefined && sameMatrix(prior, value)) {
      rows?.push(prior);
    } else {
      rows ??= previous?.slice(0, index) ?? [];
      rows.push(new Float32Array(value));
    }
  }
  return (
    rows ??
    (previous?.length === current.length ? previous : (previous?.slice(0, current.length) ?? []))
  );
}

/** Only a current receiver/scene witness can replace local ECS read leases. */
export function currentDirectionalShadowPublication(
  sourceScope: RenderResourceScope,
  casters: PersistentShadowCasterProjection | undefined,
  previous: DirectionalShadowCache | null,
): ShadowPublicationSource | undefined {
  const source = casters?.content.publicationSource;
  const oldSource = previous?.casterContent?.publicationSource;
  if (
    source === undefined ||
    sourceScope !== source.resources ||
    !Number.isSafeInteger(source.revision) ||
    source.revision <= 0 ||
    source.resources.revision !== source.revision ||
    (oldSource?.resources === source.resources && oldSource.revision > source.revision)
  ) {
    return undefined;
  }
  try {
    return source.isCurrent() ? source : undefined;
  } catch {
    return undefined;
  }
}

type DirectionalShadowSource = Pick<
  DirectionalShadowCache,
  | 'sourceScope'
  | 'worldStateToken'
  | 'shadowMaterials'
  | 'meshReads'
  | 'lodSelection'
  | 'casterContent'
>;

/**
 * Compare directional shadow material state across frames. When per-caster
 * `ShadowMaterialContent` witnesses exist, compare through those witnesses
 * (respecting `observed` and captured caster membership so `castShadow: false`
 * material updates do not invalidate the atlas). Fall back to the whole
 * material frame only when no `ShadowMaterialContent` witness is available.
 */
export function sameDirectionalShadowMaterials(
  previousMaterials: MaterialFrame | undefined,
  nextMaterials: MaterialFrame | undefined,
  previousShadowMaterials: readonly ShadowMaterialContent[] | undefined,
  nextShadowMaterials: readonly ShadowMaterialContent[] | undefined,
): boolean {
  if (nextShadowMaterials === undefined) {
    return (
      previousShadowMaterials === undefined &&
      sameShadowMaterialFrames(previousMaterials, nextMaterials)
    );
  }
  if (
    previousShadowMaterials === undefined ||
    nextShadowMaterials.length !== previousShadowMaterials.length
  ) {
    return false;
  }
  if (nextShadowMaterials.length === 0) {
    return sameShadowMaterialFrames(previousMaterials, nextMaterials);
  }
  for (let index = 0; index < nextShadowMaterials.length; index += 1) {
    const next = nextShadowMaterials[index];
    const previous = previousShadowMaterials[index];
    if (next === undefined || previous === undefined) return false;
    if (next === previous) {
      if (!next.sameMaterialFrames(previousMaterials, nextMaterials)) return false;
      continue;
    }
    if (!next.same(previous)) return false;
  }
  return true;
}

/** Source/asset replacement cannot be traded for bounded dynamic-caster lag. */
export function directionalShadowSourceChanged(
  previous: DirectionalShadowSource,
  next: DirectionalShadowSource,
): boolean {
  return (
    !sameDirectionalShadowMaterials(
      previous.casterContent?.materials,
      next.casterContent?.materials,
      previous.shadowMaterials,
      next.shadowMaterials,
    ) ||
    previous.meshReads !== next.meshReads ||
    previous.lodSelection !== next.lodSelection ||
    previous.casterContent?.owner !== next.casterContent?.owner ||
    previous.casterContent?.dispatchRevision !== next.casterContent?.dispatchRevision ||
    previous.casterContent?.publicationSource?.resources !==
      next.casterContent?.publicationSource?.resources ||
    previous.sourceScope !== next.sourceScope ||
    previous.worldStateToken?.worldIdentity !== next.worldStateToken?.worldIdentity ||
    previous.worldStateToken?.version.structureEpoch !==
      next.worldStateToken?.version.structureEpoch
  );
}

/**
 * CPU-only candidate. Retain a layer only with its exact raster projection;
 * hard cache invalidations refresh all layers. This does not relax missing
 * read-lease evidence or replace the typed graph's retained-target protection.
 */
export function prepareDirectionalCascadeCadence(
  lights: DirectionalCascadeCadenceLights,
  previous: DirectionalCascadeCadenceState | undefined,
  mapMiss: ShadowViewInvalidationReason | undefined,
  captured?: readonly Float32Array[],
): {
  readonly cascadeMiss: readonly (ShadowViewInvalidationReason | undefined)[] | undefined;
  readonly next: DirectionalCascadeCadenceState | null;
} {
  const current = lights.cascades?.lightViewProj;
  const count = lights.cascades?.cascadeCount ?? 0;
  if (
    lights.directionalCsmConfig?.staggerCascades !== true ||
    current === undefined ||
    count <= 1 ||
    current.length < count ||
    mapMiss === 'uncached'
  ) {
    return { cascadeMiss: undefined, next: null };
  }
  const matrices = captured ?? captureDirectionalMatrices(current, previous?.lightViewProj);
  const frame = previous === undefined ? 0 : previous.frame + 1;
  const retained =
    previous !== undefined &&
    previous.lightViewProj.length === current.length &&
    previous.stale.length === count;
  const hardMiss =
    mapMiss !== undefined && mapMiss !== 'content-changed' && mapMiss !== 'view-changed';
  const cascadeMiss: (ShadowViewInvalidationReason | undefined)[] = [];
  const stale: boolean[] = [];
  for (let cascade = 0; cascade < count; cascade += 1) {
    if (!retained || hardMiss) {
      cascadeMiss.push(mapMiss ?? 'first-publication');
      stale.push(false);
    } else if (
      previous.lightViewProj[cascade] !== matrices[cascade] &&
      !sameMatrix(previous.lightViewProj[cascade], matrices[cascade])
    ) {
      cascadeMiss.push(mapMiss ?? 'view-changed');
      stale.push(false);
    } else if (mapMiss === undefined) {
      cascadeMiss.push(previous.stale[cascade] ? 'content-changed' : undefined);
      stale.push(false);
    } else {
      const keep = !directionalCascadeDue(cascade, frame);
      cascadeMiss.push(keep ? undefined : mapMiss);
      stale.push(keep);
    }
  }
  return {
    cascadeMiss,
    next: {
      lightViewProj: matrices,
      stale,
      frame,
    },
  };
}
