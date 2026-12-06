import {
  defineComponent,
  defineSystem,
  ENTITY_NULL_RAW,
  type EntityHandle,
  FixedTime,
  FixedUpdate,
  type Query,
  Time,
  type World,
} from '@forgeax/engine-ecs';
import { createEntityLookup } from '@forgeax/engine-ecs/internal';
import {
  createStateProjection,
  readMutationEpoch,
  readRenderArrayView,
  type StateProjection,
} from '@forgeax/engine-ecs/projection';
import { worldRead } from '@forgeax/engine-ecs/world-read';
import { type Mat4, mat4, quat } from '@forgeax/engine-math';
import { ChildOf, Children } from './components/children';
import { GlobalTransform, Transform } from './components/transform';

/** Fixed-step local TRS whose presentation is sampled between the last two ticks. */
export const TransformInterpolation = defineComponent(
  'TransformInterpolation',
  {},
  { transient: true },
);

interface Pose {
  pos: Float32Array;
  rotation: Float32Array;
  scale: Float32Array;
}
interface History {
  previous: Pose;
  current: Pose;
  parent: number | undefined;
  tick: number;
}
interface CachedPose {
  visited: number;
  matrix: Mat4;
  local: Mat4;
  version: number;
}
interface Presentation extends Pose {
  history: Map<EntityHandle, History>;
  cache: Map<EntityHandle, CachedPose>;
  source: StateProjection;
  members: Map<number, EntityHandle>;
  moving: Set<EntityHandle>;
  captures: Set<number>;
  active: Set<EntityHandle>;
  next: Set<EntityHandle>;
  pending: Set<EntityHandle>;
  path: EntityHandle[];
  visited: Set<EntityHandle>;
  visit: number;
  rotation: ReturnType<typeof quat.create>;
  published: Mat4;
  version: number;
  prepared: number;
  time: number;
  epoch: number;
  structure: number;
  dropped: number;
}
const presentations = new WeakMap<World, Presentation>();

function pose(): Pose {
  return {
    pos: new Float32Array(3),
    rotation: new Float32Array(4),
    scale: new Float32Array(3),
  };
}
function readPose(world: World, entity: EntityHandle, target: Pose): boolean {
  const read = world[worldRead];
  return (
    read.copyArray(entity, Transform, 'pos', target.pos) === 3 &&
    read.copyArray(entity, Transform, 'quat', target.rotation) === 4 &&
    read.copyArray(entity, Transform, 'scale', target.scale) === 3
  );
}
function copyPose(from: Pose, to: Pose): void {
  to.pos.set(from.pos);
  to.rotation.set(from.rotation);
  to.scale.set(from.scale);
}
function equal(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let index = 0; index < a.length; index += 1) if (a[index] !== b[index]) return false;
  return true;
}
function samePose(a: Pose, b: Pose): boolean {
  return equal(a.pos, b.pos) && equal(a.rotation, b.rotation) && equal(a.scale, b.scale);
}
function parent(world: World, entity: EntityHandle): number | undefined {
  const value = world[worldRead].getFieldValue(entity, ChildOf, 'parent');
  return value === ENTITY_NULL_RAW ? undefined : value;
}
function validHistory(
  world: World,
  entity: EntityHandle,
  history: History,
  scratch: Pose,
): boolean {
  if (
    !world.hasComponent(entity, Transform) ||
    history.tick !== world.getResource(FixedTime).tick ||
    history.parent !== parent(world, entity)
  )
    return false;
  return readPose(world, entity, scratch) && samePose(history.current, scratch);
}

function refresh(world: World, state: Presentation): void {
  const time = world.getResource(Time).elapsed;
  const epoch = readMutationEpoch(world);
  const structure = world.getStructureEpoch();
  if (state.time === time && state.epoch === epoch && state.structure === structure) return;
  if (state.structure !== structure) {
    // Numeric path capacity follows the current structure, not every read.
    state.path.length = 0;
    for (const entity of state.cache.keys())
      if (!world.hasComponent(entity, Transform)) state.cache.delete(entity);
  }
  state.time = time;
  state.epoch = epoch;
  state.structure = structure;
  state.version += 1;
  const dropped = world.getResource(FixedTime).droppedUpdates;
  if (state.dropped !== dropped) {
    for (const history of state.history.values()) copyPose(history.current, history.previous);
    state.dropped = dropped;
  }
}

function refreshedState(world: World): Presentation | undefined {
  const state = presentations.get(world);
  if (state !== undefined) refresh(world, state);
  return state;
}

function dropHistoryEntry(state: Presentation, entity: EntityHandle, index?: number): void {
  state.history.delete(entity);
  state.moving.delete(entity);
  if (index !== undefined) state.members.delete(index);
}

/** Build one ancestor path; hot entries already own the invocation's visit mark. */
function buildPresentationPath(world: World, entity: EntityHandle, state: Presentation): number {
  const { path, visited } = state;
  let length = 0;
  visited.clear();
  const visit = ++state.visit;
  let cursor: EntityHandle | undefined = entity;
  while (cursor !== undefined) {
    if (!world.hasComponent(cursor, Transform)) return -1;
    const cached = state.cache.get(cursor);
    if (cached === undefined) {
      if (visited.has(cursor)) return -1;
      visited.add(cursor);
    } else {
      if (cached.visited === visit) return -1;
      cached.visited = visit;
    }
    path[length++] = cursor;
    if (cached?.version === state.version) return length;
    cursor = parent(world, cursor) as EntityHandle | undefined;
  }
  return length;
}

function sample(world: World, entity: EntityHandle, state: Presentation): Mat4 | undefined {
  const pathLength = buildPresentationPath(world, entity, state);
  if (pathLength < 0) return undefined;
  const path = state.path;
  let resolved: Mat4 | undefined;
  const fixed = world.getResource(FixedTime);
  // Render one base step behind simulation. A merged catch-up spans
  // stepDelta between the captured poses, so offset into that wider interval.
  const span = Math.max(fixed.delta, fixed.stepDelta ?? fixed.delta);
  const alpha = Math.max(0, Math.min(1, (fixed.overstep + span - fixed.delta) / span));
  for (let index = pathLength - 1; index >= 0; index -= 1) {
    const node = path[index];
    if (node === undefined) continue;
    let cached = state.cache.get(node);
    if (cached?.version === state.version) {
      resolved = cached.matrix;
      continue;
    }
    if (cached === undefined) {
      cached = { matrix: mat4.create(), local: mat4.create(), version: -1, visited: state.visit };
      state.cache.set(node, cached);
    }
    const history = state.history.get(node);
    if (
      history !== undefined &&
      world.hasComponent(node, TransformInterpolation) &&
      validHistory(world, node, history, state)
    ) {
      for (let axis = 0; axis < 3; axis += 1) {
        state.pos[axis] =
          (history.previous.pos[axis] ?? 0) +
          ((history.current.pos[axis] ?? 0) - (history.previous.pos[axis] ?? 0)) * alpha;
        state.scale[axis] =
          (history.previous.scale[axis] ?? 1) +
          ((history.current.scale[axis] ?? 1) - (history.previous.scale[axis] ?? 1)) * alpha;
      }
      quat.slerp(state.rotation, history.previous.rotation, history.current.rotation, alpha);
      mat4.compose(cached.local, state.pos, state.rotation, state.scale);
    } else {
      if (readPose(world, node, state)) {
        mat4.compose(cached.local, state.pos, state.rotation, state.scale);
      } else {
        const local = world.get(node, Transform).unwrap();
        mat4.compose(cached.local, local.pos, local.quat, local.scale);
      }
    }
    if (resolved === undefined) cached.matrix.set(cached.local);
    else mat4.multiply(cached.matrix, resolved, cached.local);
    cached.version = state.version;
    resolved = cached.matrix;
  }
  return resolved;
}

/** Borrowed presentation matrix; consume it before the next World mutation. */
export function readPresentationWorldMatrix(
  world: World,
  entity: EntityHandle,
): ArrayLike<number> | undefined {
  const source = selectedPresentationSource(world, entity, refreshedState(world));
  return typeof source === 'string'
    ? readRenderArrayView(world, entity, GlobalTransform, source)
    : source;
}

function selectedPresentationSource(
  world: World,
  entity: EntityHandle,
  state: Presentation | undefined,
  interpolates?: boolean,
): 'world' | 'presentation' | Mat4 | undefined {
  if (state === undefined) return 'world';
  if (state.prepared === state.version) return state.active.has(entity) ? 'presentation' : 'world';
  if (
    !world.hasComponent(entity, Transform) &&
    !(interpolates ?? world.hasComponent(entity, TransformInterpolation))
  )
    return 'world';
  return sample(world, entity, state);
}

/** Copy the presentation matrix into caller-owned storage without a transient view. */
export function copyPresentationWorldMatrix(
  world: World,
  entity: EntityHandle,
  target: Float32Array | number[],
): boolean {
  if (target.length < 16) return false;
  const source = selectedPresentationSource(world, entity, refreshedState(world));
  if (source === undefined) return false;
  if (typeof source === 'string')
    return world[worldRead].copyArray(entity, GlobalTransform, source, target) === 16;
  for (let lane = 0; lane < 16; lane++) target[lane] = source[lane] as number;
  return true;
}

/** Borrow the selected F32 column and offset until the next lookup or World mutation. */
export function createPresentationMatrixReader(world: World) {
  const lookup = createEntityLookup(
    world,
    [GlobalTransform, TransformInterpolation],
    [
      [0, 'world'],
      [0, 'presentation'],
    ],
  );
  function locate(entity: EntityHandle, state: Presentation | undefined): boolean {
    if (!lookup.get(entity)) return false;
    const source = selectedPresentationSource(
      world,
      entity,
      state,
      lookup.columns.added[1] !== undefined,
    );
    if (source === undefined) return false;
    if (typeof source !== 'string') {
      reader.values = source;
      reader.offset = 0;
    } else {
      const column = lookup.columns.fields[source === 'world' ? 0 : 1];
      if (column === undefined) return false;
      reader.values = column.view as Float32Array;
      reader.offset = lookup.row * 16;
    }
    return true;
  }
  const reader = {
    values: new Float32Array(0) as Float32Array,
    offset: 0,
    locate(entity: EntityHandle): boolean {
      return locate(entity, refreshedState(world));
    },
    /** Synchronous numeric projection. The consumers must leave the source World untouched. */
    visit(
      entities: Iterable<number>,
      accepts: (entity: number) => boolean,
      write: (entity: number, values: Float32Array | undefined, offset: number) => void,
    ): void {
      const state = refreshedState(world);
      for (const entity of entities) {
        if (!accepts(entity)) continue;
        if (locate(entity as EntityHandle, state)) write(entity, reader.values, reader.offset);
        else write(entity, undefined, 0);
      }
    },
  };
  return reader;
}

export interface PresentationSpan {
  readonly entities: Readonly<Uint32Array>;
  readonly worlds: Readonly<Float32Array>;
}

/** Append borrowed runs in query order. The observer sees every changed identity,
 * with its matrix row relative to this append, or undefined for unavailable poses. */
export function collectPresentationTransformSpans(
  world: World,
  query: Query<readonly [typeof GlobalTransform]>,
  out: PresentationSpan[],
  changedEntities?: (entities: Readonly<Uint32Array>, firstMatrix: number | undefined) => void,
): void {
  const state = refreshedState(world);
  let nextMatrix = 0;
  const append = (entities: Readonly<Uint32Array>, worlds: Readonly<Float32Array>) => {
    out.push({ entities, worlds });
    changedEntities?.(entities, nextMatrix);
    nextMatrix += entities.length;
  };
  let tableId = -1;
  let tableInterpolates = false;
  for (const span of query.spans().unwrap()) {
    const entities = span.entities;
    const columns = span.get(GlobalTransform);
    if (state === undefined || (state.prepared === state.version && state.active.size === 0)) {
      append(entities, columns.world);
      continue;
    }
    if (state.prepared !== state.version) {
      // Interpolation membership is table-stored. All rows in this span have the same component set.
      if (state.history.size === 0) {
        if (tableId !== span.tableId) {
          tableId = span.tableId;
          tableInterpolates = world.hasComponent(
            entities[0] as EntityHandle,
            TransformInterpolation,
          );
        }
        if (!tableInterpolates) {
          append(entities, columns.world);
          continue;
        }
      }
      for (let index = 0; index < entities.length; index++) {
        const matrix = sample(world, entities[index] as EntityHandle, state);
        if (matrix !== undefined) append(entities.subarray(index, index + 1), matrix);
        else changedEntities?.(entities.subarray(index, index + 1), undefined);
      }
      continue;
    }
    let start = 0;
    let selected = state.active.has(entities[0] as EntityHandle);
    for (let end = 1; end <= entities.length; end++) {
      const next = end < entities.length && state.active.has(entities[end] as EntityHandle);
      if (next === selected && end < entities.length) continue;
      const worlds = selected ? columns.presentation : columns.world;
      if (start === 0 && end === entities.length) append(entities, worlds);
      else append(entities.subarray(start, end), worlds.subarray(start * 16, end * 16));
      start = end;
      selected = next;
    }
  }
}

/** Explicit discontinuity: the next sampled pose starts at the new author value. */
export function resetTransformInterpolation(world: World, entity: EntityHandle): void {
  const state = presentations.get(world);
  if (state === undefined) return;
  dropHistoryEntry(state, entity);
  state.source.invalidate();
  state.version += 1;
}

function capture(world: World, state: Presentation, before: boolean): void {
  const tick = world.getResource(FixedTime).tick;
  if (before) {
    // A stopped writer still owes one final settlement of its previous pose.
    for (const entity of state.moving) {
      const history = state.history.get(entity);
      if (history !== undefined) copyPose(history.current, history.previous);
    }
    state.moving.clear();
    state.captures.clear();
  }
  const batch = state.source.read();
  // Indexed and callback iteration: capture runs once per tick, where a for-of
  // over the mixed Array/Set source would allocate an iterator result per index.
  const indices = batch.indices;
  for (let cursor = 0; cursor < indices.length; cursor++)
    state.captures.add(indices[cursor] as number);
  if (before)
    for (let cursor = 0; cursor < indices.length; cursor++)
      captureMember(world, state, indices[cursor] as number, before, tick);
  else
    state.captures.forEach((index) => {
      captureMember(world, state, index, before, tick);
    });
  batch.accept();
  if (!before) state.captures.clear();
  state.version += 1;
}

/** Capture one projected source index into its interpolation history. */
function captureMember(
  world: World,
  state: Presentation,
  index: number,
  before: boolean,
  tick: number,
): void {
  const entity = state.source.entity(index);
  const previous = state.members.get(index);
  if (previous !== undefined && previous !== entity) dropHistoryEntry(state, previous, index);
  if (entity === undefined) return;
  if (
    !world.hasComponent(entity, TransformInterpolation) ||
    !world.hasComponent(entity, Transform)
  ) {
    dropHistoryEntry(state, entity, index);
    return;
  }
  let history = state.history.get(entity);
  const fresh = history === undefined;
  history ??= { previous: pose(), current: pose(), parent: undefined, tick };
  // Before-capture already settled the accepted current pose into previous.
  // Preserve that snapshot while reading the fixed writer's final pose.
  if (before || fresh || state.source.changed(entity, Transform))
    readPose(world, entity, history.current);
  const nextParent = parent(world, entity);
  // Writes between fixed ticks and reparenting are author discontinuities,
  // not a blend from an obsolete local frame. New fixed writers retain the
  // accepted prior pose even after many entirely stationary ticks.
  if (before || fresh || nextParent !== history.parent) copyPose(history.current, history.previous);
  if (!before || fresh) history.parent = nextParent;
  history.tick = tick;
  state.history.set(entity, history);
  state.members.set(index, entity);
  if (!before && !samePose(history.previous, history.current)) state.moving.add(entity);
}

/** Called by the existing Update propagation owner, after simulation matrices settle. */
export function publishPresentationTransforms(world: World): void {
  const state = refreshedState(world);
  if (state === undefined) return;
  const { pending, next } = state;
  pending.clear();
  next.clear();
  for (const entity of state.active) pending.add(entity);
  for (const entity of state.moving) {
    const history = state.history.get(entity);
    if (
      history === undefined ||
      !world.hasComponent(entity, TransformInterpolation) ||
      samePose(history.previous, history.current) ||
      !validHistory(world, entity, history, state)
    )
      continue;
    const path = state.path;
    let length = 1;
    path[0] = entity;
    while (length > 0) {
      const node = path[--length];
      if (node === undefined) break;
      if (next.has(node)) continue;
      next.add(node);
      pending.add(node);
      const read = world[worldRead];
      const childCount = read.getArrayLength(node, Children, 'entities');
      if (childCount !== undefined)
        for (let index = 0; index < childCount; index += 1) {
          const child = read.getArrayElement(node, Children, 'entities', index);
          if (child !== undefined) path[length++] = child as EntityHandle;
        }
    }
  }
  for (const entity of pending) {
    if (world[worldRead].copyArray(entity, GlobalTransform, 'presentation', state.published) !== 16)
      continue;
    const candidate = next.has(entity)
      ? sample(world, entity, state)
      : readRenderArrayView(world, entity, GlobalTransform, 'world');
    if (candidate !== undefined && !equal(state.published, candidate))
      world.setArrayRange(entity, GlobalTransform, 'presentation', 0, candidate).unwrap();
  }
  const previous = state.active;
  state.active = next;
  state.next = previous;
  state.epoch = readMutationEpoch(world);
  state.prepared = state.version;
}

export function registerTransformInterpolation(world: World): () => void {
  const state: Presentation = {
    history: new Map(),
    cache: new Map(),
    source: createStateProjection(
      world,
      [Transform, ChildOf, TransformInterpolation],
      [TransformInterpolation],
    ),
    members: new Map(),
    moving: new Set(),
    captures: new Set(),
    active: new Set(),
    next: new Set(),
    pending: new Set(),
    path: [],
    visited: new Set(),
    visit: 0,
    pos: new Float32Array(3),
    rotation: quat.create(),
    scale: new Float32Array(3),
    published: mat4.create(),
    version: 0,
    prepared: -1,
    time: -1,
    epoch: -1,
    structure: -1,
    dropped: 0,
  };
  presentations.set(world, state);
  const systemToken1 = defineSystem({
    name: 'captureTransformPrevious',
    before: [FixedUpdate],
    queries: [],
    fn: () => capture(world, state, true),
  });
  world.addSystem(FixedUpdate, systemToken1).unwrap();
  const systemToken2 = defineSystem({
    name: 'captureTransformCurrent',
    after: [FixedUpdate],
    queries: [],
    fn: () => capture(world, state, false),
  });
  world.addSystem(FixedUpdate, systemToken2).unwrap();
  return () => {
    world.removeSystem(FixedUpdate, systemToken1).unwrap();
    world.removeSystem(FixedUpdate, systemToken2).unwrap();
    presentations.delete(world);
  };
}
