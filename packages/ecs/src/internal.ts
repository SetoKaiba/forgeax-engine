// @forgeax/engine-ecs/internal — package-owner seams that are intentionally
// absent from the public ECS barrel.
//
// This entry keeps the existing component-owner imports stable and adds the
// typed symbol used by scene propagation. A symbol avoids putting a derived
// writer method on the discoverable Query contract while still letting the
// owning package share the exact query implementation without a private path
// import or an untyped cast at each consumer.

// Keep this entry limited to owner metadata, Query and producer-lifetime capabilities.
// Raw World storage stays source-private; semantic World reads live behind the
// separate `./world-read` entry.
export {
  componentDefinition,
  componentId,
  componentSchema,
  parseManagedArraySchema,
} from './component';

import { err, type Handle, type Result } from '@forgeax/engine-types';
import { type Component, componentId as componentIdOf } from './component';
import type { EntityHandle } from './entity-handle';
import { type QuerySpanUnavailableError, worldPoisonedError } from './errors';
import type { DerivedRangeWriter } from './query/derived-range-writer';
import type { Query } from './query/query';
import type { TimeResource } from './time';
import type { EcsError, World } from './world';
import { worldInternal } from './world-internal';

/** Capture one fixed Scene roster for ordinary table-tag transitions. */
export function prepareDisabledBatch(world: World, members: readonly EntityHandle[]) {
  const entities = new Set(members);
  return (disabled: boolean) => world[worldInternal].setDisabledBatch(entities, disabled);
}

/** Internal identity for the ECS-owned derived range writer accessor. */
export const DERIVED_WRITER: unique symbol = Symbol.for(
  'forgeax.ecs.query.derivedWriter',
) as unknown as typeof DERIVED_WRITER;

/** Read-only owner observation; the Query remains the cursor authority. */
export const QUERY_ITERATING: unique symbol = Symbol.for(
  'forgeax.ecs.query.iterating',
) as unknown as typeof QUERY_ITERATING;

export function isQueryIterating<
  R extends readonly Component[],
  W extends readonly Component[],
  O extends readonly Component[],
>(query: Query<R, W, O>): boolean {
  return (query as Query<R, W, O> & { [QUERY_ITERATING](): boolean })[QUERY_ITERATING]();
}

type DerivedWriterQuery<
  R extends readonly Component[],
  W extends readonly Component[],
  O extends readonly Component[],
> = Query<R, W, O> & {
  readonly [DERIVED_WRITER]: <C extends W[number]>(
    component: C,
  ) => Result<DerivedRangeWriter<R[number], C>, QuerySpanUnavailableError>;
};

/**
 * Resolve the ECS-owned derived writer through its internal symbol seam.
 * Consumers of this module retain the component/query type relationship while
 * the public Query and QuerySpan surfaces remain read/write-only contracts.
 */
export function getDerivedWriter<
  R extends readonly Component[],
  W extends readonly Component[],
  O extends readonly Component[],
  C extends W[number],
>(
  query: Query<R, W, O>,
  component: C,
): Result<DerivedRangeWriter<R[number], C>, QuerySpanUnavailableError> {
  const internalQuery = query as DerivedWriterQuery<R, W, O>;
  return internalQuery[DERIVED_WRITER](component);
}

/**
 * Flag one entity's component as changed without writing its value, so
 * `changed` queries and change epochs observe it. Returns false, writing
 * nothing, when the entity does not have the component.
 */
export function markComponentChanged(
  world: World,
  entity: EntityHandle,
  component: Component,
): boolean {
  return world[worldInternal].markComponentChanged(entity, componentIdOf(component));
}

/**
 * Producer-only cancellation after an allocation was never adopted by a component.
 * The caller proves no successful component write owns the handle; a read borrow
 * never grants this capability. Ordinary adopted release remains component-owned.
 */
export function releaseUnadoptedUniqueRef(
  world: World,
  handle: Handle<string, 'unique'>,
): Result<void, EcsError> {
  const poisoned = worldPoisonedError(world.execution);
  return poisoned === undefined
    ? world[worldInternal].releaseUnadoptedUniqueRef(handle)
    : err(poisoned);
}
/** Synchronizes a publication-mirror World's Time snapshot from the authoritative source realm. */
export function syncMirroredWorldTime(
  world: World,
  snapshot: Partial<
    Pick<TimeResource, 'delta' | 'elapsed' | 'unscaledDelta' | 'unscaledElapsed' | 'scale'>
  >,
): void {
  const t = world[worldInternal].clockWriter.time;
  if (typeof snapshot.delta === 'number' && Number.isFinite(snapshot.delta))
    t.delta = snapshot.delta;
  if (typeof snapshot.elapsed === 'number' && Number.isFinite(snapshot.elapsed)) {
    t.elapsed = snapshot.elapsed;
  }
  if (typeof snapshot.unscaledDelta === 'number' && Number.isFinite(snapshot.unscaledDelta)) {
    t.unscaledDelta = snapshot.unscaledDelta;
  }
  if (typeof snapshot.unscaledElapsed === 'number' && Number.isFinite(snapshot.unscaledElapsed)) {
    t.unscaledElapsed = snapshot.unscaledElapsed;
  }
  if (typeof snapshot.scale === 'number' && Number.isFinite(snapshot.scale))
    t.scale = snapshot.scale;
}

export type {
  DerivedColumnBinding,
  DerivedRangeCursor,
  DerivedRangeWriter,
} from './query/derived-range-writer';
export type { EntityLookup, EntityLookupColumns } from './query/entity-lookup';
export { createEntityLookup } from './query/entity-lookup';
export type { ArrayStore } from './storage/array-store';
