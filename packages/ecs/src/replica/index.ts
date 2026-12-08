// @forgeax/engine-ecs/replica — keep a declared component set of one World current in another.
//
// A source reads the World's own change evidence (`StateProjection`), so a delta costs the rows
// that changed. A replica applies deltas with ordinary World writes. Entity and asset references
// are translated by field plan; no consumer-specific shaping happens on either side.
//
// The delta is plain data (numbers, arrays, typed arrays, strings) and survives structured clone.

import { err, ok, type Result } from '@forgeax/engine-types';
import { type Component, componentDefinition } from '../component';
import type { EntityHandle } from '../entity-handle';
import {
  createStateProjection,
  type StateProjection,
  type StateProjectionBatch,
} from '../projection/state-projection';
import { isRelationshipTarget } from '../relationship-index';
import type { EcsError, World } from '../world';

const SLOT_MASK = 0x00ff_ffff;
const NONE = -1;
// A deferred-reference key is `slot * COMPONENT_RADIX + declared component index`.
const COMPONENT_RADIX = 4096;

/** Values of one declared component for the entities whose value or membership changed. */
export interface WorldReplicaSection {
  /** Index into the declared component list. */
  readonly component: number;
  /** Source entity handles that carry a new value, parallel to `values`. */
  readonly entities: number[];
  readonly values: Record<string, unknown>[];
  /** Source entity handles whose membership changed and that do not hold this component. */
  readonly absent: number[];
  /**
   * Positions in `entities` of rows that bind a process-local reference at the source. Their
   * values carry the other fields; the receiver binds its own reference or leaves the component out.
   */
  local?: number[];
}

export interface WorldReplicaDelta {
  /** The receiver discards everything it holds before applying this delta. */
  readonly baseline: boolean;
  /** Names of the declared components; sent with a baseline so both sides prove the same set. */
  readonly components?: readonly string[];
  /** Source entity slots whose entity was despawned or replaced. */
  readonly removed: number[];
  readonly sections: WorldReplicaSection[];
}

export interface WorldReplicaRead {
  readonly delta: WorldReplicaDelta;
  /** Entity slots the World reported as changed for this read. */
  readonly visitedRows: number;
  /** Advance the source after the delta was handed over successfully. */
  accept(): void;
}

export interface WorldReplicaSource {
  /** Changes since the last accepted read; a baseline after creation or `invalidate()`. */
  read(): WorldReplicaRead;
  /** Make the next read a baseline, for a receiver that lost its state. */
  invalidate(): void;
}

/**
 * Process-local fields cannot leave their World: unique and shared references, and arrays of
 * shared references. A row that binds one (a camera drawing into a render target, for example)
 * means something only its own World can honour: it is sent without those fields and marked, and
 * the replica holds the component only when its owner binds a counterpart (`bindLocal`).
 */
function processLocalFields(component: Component): readonly string[] {
  const definition = componentDefinition(component);
  return definition.fieldNames.filter((name) => {
    const plan = definition.plan.fields[name];
    return (
      plan !== undefined &&
      (plan.kind === 'unique' || plan.kind === 'shared' || plan.reference === 'shared')
    );
  });
}

function replicableFields(component: Component): readonly string[] {
  const local = new Set(processLocalFields(component));
  return componentDefinition(component).fieldNames.filter((name) => !local.has(name));
}

function isBound(value: unknown): boolean {
  if (value === null || value === undefined || value === 0) return false;
  if (Array.isArray(value) || ArrayBuffer.isView(value)) {
    return Array.from(value as unknown as ArrayLike<unknown>).some(isBound);
  }
  return true;
}

function copyFieldValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.slice();
  if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
    return (value as unknown as { slice(): unknown }).slice();
  }
  return value;
}

/** Relationship targets are derived from their source component and never written directly. */
function declaredComponents(components: readonly Component[]): readonly Component[] {
  return components.filter((component) => !isRelationshipTarget(component));
}

/** One read in progress: the delta being built and what `accept` will record. */
class ReplicaReadWork {
  readonly sections: WorldReplicaSection[] = [];
  readonly removed: number[] = [];
  readonly slots: number[] = [];
  readonly handles: number[] = [];
  readonly emptied: boolean[] = [];
  private readonly bySection: (WorldReplicaSection | undefined)[];

  constructor(componentCount: number) {
    this.bySection = new Array(componentCount);
  }

  section(component: number): WorldReplicaSection {
    let section = this.bySection[component];
    if (section === undefined) {
      section = { component, entities: [], values: [], absent: [] };
      this.bySection[component] = section;
      this.sections.push(section);
    }
    return section;
  }

  /** Record the handle the replica holds for a slot once this read is accepted. */
  publish(slot: number, handle: number, emptied: boolean): void {
    this.slots.push(slot);
    this.handles.push(handle);
    this.emptied.push(emptied);
  }

  retire(slot: number, previous: number): void {
    if (previous !== NONE) this.removed.push(slot);
    this.publish(slot, NONE, false);
  }
}

class ReplicaSource implements WorldReplicaSource {
  private readonly declared: readonly Component[];
  private readonly fields: readonly (readonly string[])[];
  private readonly localFields: readonly (readonly string[])[];
  private readonly indexOf: Map<Component, number>;
  private readonly projection: StateProjection;
  // Source handle last published per entity slot; NONE when the replica holds nothing for it.
  // Handle 0 is a real entity, so the column is wider than a handle.
  private published = new Float64Array(256).fill(NONE);
  // Published slots whose live entity holds no declared component. The projection stops
  // reporting such a slot, so its despawn is checked here on each read.
  private readonly emptied = new Set<number>();
  private invalid = true;

  private readonly copyField:
    | ((
        component: Component,
        entity: EntityHandle,
        field: string,
        value: unknown,
        baseline: boolean,
      ) => { readonly handled: true; readonly value: unknown } | undefined)
    | undefined;

  constructor(
    private readonly world: World,
    components: readonly Component[],
    options?: {
      readonly copyField?: (
        component: Component,
        entity: EntityHandle,
        field: string,
        value: unknown,
        baseline: boolean,
      ) => { readonly handled: true; readonly value: unknown } | undefined;
    },
  ) {
    this.declared = declaredComponents(components);
    this.fields = this.declared.map(replicableFields);
    this.localFields = this.declared.map(processLocalFields);
    this.indexOf = new Map(this.declared.map((component, index) => [component, index]));
    this.projection = createStateProjection(world, this.declared);
    this.copyField = options?.copyField;
  }

  invalidate(): void {
    this.invalid = true;
    this.projection.invalidate();
  }

  read(): WorldReplicaRead {
    const baseline = this.invalid;
    const batch = this.projection.read();
    const work = new ReplicaReadWork(this.declared.length);
    for (let cursor = 0; cursor < batch.indices.length; cursor++) {
      this.readSlot(batch.indices[cursor] as number, batch, baseline, work);
    }
    if (!baseline) this.retireDespawnedEmpties(work);
    const delta: WorldReplicaDelta = baseline
      ? {
          baseline,
          components: this.declared.map((component) => component.name),
          removed: work.removed,
          sections: work.sections,
        }
      : { baseline, removed: work.removed, sections: work.sections };
    return {
      delta,
      visitedRows: batch.indices.length,
      accept: () => {
        batch.accept();
        this.commit(work, baseline);
      },
    };
  }

  private readSlot(
    slot: number,
    batch: StateProjectionBatch,
    baseline: boolean,
    work: ReplicaReadWork,
  ): void {
    const entity = this.projection.entity(slot);
    const previous = baseline ? NONE : (this.published[slot] ?? NONE);
    if (entity === undefined) {
      work.retire(slot, previous);
      return;
    }
    if (previous !== entity || batch.hasStructuralChange(slot)) {
      this.readMembership(slot, entity, previous, baseline, work);
      return;
    }
    for (const component of batch.changedComponents) {
      if (!this.projection.changed(entity, component)) continue;
      const index = this.indexOf.get(component) as number;
      this.pushValue(entity, index, baseline, work);
    }
    work.publish(slot, entity, false);
  }

  /** A new occupant or a component set change: send every held component, name the absent ones. */
  private readMembership(
    slot: number,
    entity: EntityHandle,
    previous: number,
    baseline: boolean,
    work: ReplicaReadWork,
  ): void {
    let present = 0;
    for (let component = 0; component < this.declared.length; component++) {
      if (this.world.hasComponent(entity, this.declared[component] as Component)) {
        this.pushValue(entity, component, baseline, work);
        present++;
      } else if (previous === entity) {
        work.section(component).absent.push(entity);
      }
    }
    if (present === 0 && previous !== entity) {
      work.retire(slot, previous);
      return;
    }
    // A reused slot retires the previous occupant before the new one is created.
    if (previous !== NONE && previous !== entity) work.removed.push(slot);
    // A live entity that lost its last declared component stays in the replica as an empty
    // entity, so references to it remain valid if it gains one again.
    work.publish(slot, entity, present === 0);
  }

  private retireDespawnedEmpties(work: ReplicaReadWork): void {
    if (this.emptied.size === 0) return;
    const visited = new Set(work.slots);
    for (const slot of this.emptied) {
      if (visited.has(slot) || this.projection.entity(slot) === this.published[slot]) continue;
      work.retire(slot, this.published[slot] as number);
    }
  }

  private pushValue(
    entity: EntityHandle,
    component: number,
    baseline: boolean,
    work: ReplicaReadWork,
  ): void {
    const comp = this.declared[component] as Component;
    const row = this.world.get(entity, comp);
    if (!row.ok) throw row.error;
    const source = row.value as Record<string, unknown>;
    const value: Record<string, unknown> = {};
    for (const name of this.fields[component] as readonly string[]) {
      const override = this.copyField?.(comp, entity, name, source[name], baseline);
      value[name] = override !== undefined ? override.value : copyFieldValue(source[name]);
    }
    const section = work.section(component);
    for (const name of this.localFields[component] as readonly string[]) {
      if (!isBound(source[name])) continue;
      section.local ??= [];
      section.local.push(section.entities.length);
      break;
    }
    section.entities.push(entity);
    section.values.push(value);
  }

  private commit(work: ReplicaReadWork, baseline: boolean): void {
    if (baseline) {
      this.published.fill(NONE);
      this.emptied.clear();
    }
    for (let cursor = 0; cursor < work.slots.length; cursor++) {
      const slot = work.slots[cursor] as number;
      if (slot >= this.published.length) {
        let size = this.published.length;
        while (size <= slot) size *= 2;
        const next = new Float64Array(size).fill(NONE);
        next.set(this.published);
        this.published = next;
      }
      this.published[slot] = work.handles[cursor] as number;
      if (work.emptied[cursor] === true) this.emptied.add(slot);
      else this.emptied.delete(slot);
    }
    this.invalid = false;
  }
}

export function createWorldReplicaSource(
  world: World,
  components: readonly Component[],
  options?: {
    readonly copyField?: (
      component: Component,
      entity: EntityHandle,
      field: string,
      value: unknown,
      baseline: boolean,
    ) => { readonly handled: true; readonly value: unknown } | undefined;
  },
): WorldReplicaSource {
  return new ReplicaSource(world, components, options);
}

export type WorldReplicaErrorCode = 'replica-component-set-mismatch' | 'replica-write-failed';

export class WorldReplicaError extends Error {
  readonly expected: string;
  readonly hint = 'Invalidate the source and apply its next baseline delta.';

  constructor(
    readonly code: WorldReplicaErrorCode,
    expected: string,
    readonly detail: { readonly component?: string; readonly cause?: EcsError },
  ) {
    super(`[${code}] expected ${expected}`);
    this.name = 'WorldReplicaError';
    this.expected = expected;
  }
}

export interface WorldReplicaOptions {
  /**
   * Translate a source asset handle of the given target kind into this World's handle. Return 0
   * for an asset this side does not hold yet; the row keeps a null reference until
   * `resolveReferences()` finds it.
   */
  readonly remapAsset?: (handle: number, target: string) => number;
  /**
   * Bind this World's counterparts for a row whose process-local references are bound at the
   * source. Return the fields to write with the row, or `undefined` when this side has no
   * counterpart: the replica then does not hold that component for the entity.
   */
  readonly bindLocal?: (
    component: Component,
    source: number,
    value: Readonly<Record<string, unknown>>,
  ) => Record<string, unknown> | undefined;
}

export interface WorldReplicaApplyStats {
  readonly spawned: number;
  readonly despawned: number;
  readonly written: number;
  /** Rows holding a null reference until its entity or asset arrives. */
  readonly pendingReferences: number;
}

export interface WorldReplica {
  apply(delta: WorldReplicaDelta): Result<WorldReplicaApplyStats, WorldReplicaError>;
  /** This World's entity for a source entity handle, while that exact source entity is held. */
  entity(source: number): EntityHandle | undefined;
  /** The source entity handle a replicated entity of this World stands for. */
  source(entity: EntityHandle): number | undefined;
  /** Visit each held source entity handle with its entity in this World. */
  forEach(visit: (source: number, entity: EntityHandle) => void): void;
  /**
   * Translate again the references that had no counterpart when their row was written. Entity
   * references are retried by `apply`; call this after assets this side was missing arrived.
   * Returns the rows still waiting.
   */
  resolveReferences(): Result<number, WorldReplicaError>;
  readonly size: number;
  /** Despawn every replicated entity. */
  clear(): void;
}

interface DeferredReferences {
  readonly source: number;
  readonly component: number;
  /** Original source handles of the row's reference fields, by position in its field list. */
  readonly originals: unknown[];
}

interface ReferenceField {
  readonly name: string;
  readonly kind: 'entity' | 'asset';
  readonly target: string;
}

function referenceFields(
  component: Component,
  names: readonly string[],
): readonly ReferenceField[] {
  const plans = componentDefinition(component).plan.fields;
  const out: ReferenceField[] = [];
  for (const name of names) {
    const plan = plans[name];
    if (plan === undefined) continue;
    const element = plan.array?.elementType;
    if (plan.kind === 'entity' || element === 'entity') {
      out.push({ name, kind: 'entity', target: '' });
    } else if (plan.kind === 'asset' || plan.reference === 'asset') {
      out.push({ name, kind: 'asset', target: plan.target ?? '' });
    }
  }
  return out;
}

function writeFailed(
  expected: string,
  cause: EcsError,
  component?: Component,
): Result<never, WorldReplicaError> {
  return err(
    new WorldReplicaError('replica-write-failed', expected, {
      ...(component === undefined ? {} : { component: component.name }),
      cause,
    }),
  );
}

class Replica implements WorldReplica {
  private readonly declared: readonly Component[];
  private readonly names: readonly string[];
  private readonly references: readonly (readonly ReferenceField[])[];
  private readonly localBySlot = new Map<number, EntityHandle>();
  private readonly sourceBySlot = new Map<number, number>();
  private readonly sourceByLocal = new Map<EntityHandle, number>();
  // References to a source entity or asset this replica does not hold yet. The source does not
  // resend the referring row when the target appears, so the original references are kept
  // until they resolve or the row is written again.
  private readonly deferred = new Map<number, DeferredReferences>();
  private unresolved = false;
  private readonly remapAsset: ((handle: number, target: string) => number) | undefined;
  private readonly bindLocal: WorldReplicaOptions['bindLocal'];

  constructor(
    private readonly world: World,
    components: readonly Component[],
    options: WorldReplicaOptions,
  ) {
    this.declared = declaredComponents(components);
    this.names = this.declared.map((component) => component.name);
    this.references = this.declared.map((component) =>
      referenceFields(component, replicableFields(component)),
    );
    this.remapAsset = options.remapAsset;
    this.bindLocal = options.bindLocal;
  }

  get size(): number {
    return this.localBySlot.size;
  }

  entity = (source: number): EntityHandle | undefined => {
    const slot = source & SLOT_MASK;
    return this.sourceBySlot.get(slot) === source ? this.localBySlot.get(slot) : undefined;
  };

  source(entity: EntityHandle): number | undefined {
    return this.sourceByLocal.get(entity);
  }

  forEach(visit: (source: number, entity: EntityHandle) => void): void {
    for (const [local, source] of this.sourceByLocal) visit(source, local);
  }

  clear(): void {
    this.deferred.clear();
    for (const slot of [...this.localBySlot.keys()]) this.forget(slot);
  }

  apply(delta: WorldReplicaDelta): Result<WorldReplicaApplyStats, WorldReplicaError> {
    let despawned = 0;
    if (delta.baseline) {
      const sent = delta.components ?? [];
      if (
        sent.length !== this.names.length ||
        sent.some((name, index) => name !== this.names[index])
      ) {
        return err(
          new WorldReplicaError(
            'replica-component-set-mismatch',
            'the source and the replica to declare the same components in the same order',
            {},
          ),
        );
      }
      for (const slot of [...this.localBySlot.keys()]) if (this.forget(slot)) despawned++;
    }
    for (const slot of delta.removed) if (this.forget(slot)) despawned++;
    // Entities exist before any value is written, so references resolve in one pass.
    const created = this.createEntities(delta);
    if (!created.ok) return created;
    let written = 0;
    for (const section of delta.sections) {
      const rows = this.applySection(section);
      if (!rows.ok) return rows;
      written += rows.value;
    }
    if (created.value.spawned > 0) {
      const resolved = this.resolveReferences();
      if (!resolved.ok) return resolved;
    }
    return ok({
      spawned: created.value.spawned,
      despawned: despawned + created.value.replaced,
      written,
      pendingReferences: this.deferred.size,
    });
  }

  resolveReferences(): Result<number, WorldReplicaError> {
    for (const [key, entry] of this.deferred) {
      const local = this.entity(entry.source);
      const component = this.declared[entry.component];
      const fields = this.references[entry.component];
      if (
        local === undefined ||
        component === undefined ||
        fields === undefined ||
        !this.world.hasComponent(local, component)
      ) {
        this.deferred.delete(key);
        continue;
      }
      this.unresolved = false;
      const patch: Record<string, unknown> = {};
      for (let index = 0; index < fields.length; index++) {
        const field = fields[index] as ReferenceField;
        patch[field.name] = this.translateField(field, entry.originals[index]);
      }
      const written = this.world.set(local, component as never, patch as never);
      if (!written.ok) return writeFailed('a deferred reference write', written.error, component);
      if (!this.unresolved) this.deferred.delete(key);
    }
    return ok(this.deferred.size);
  }

  private forget(slot: number): boolean {
    const local = this.localBySlot.get(slot);
    if (local === undefined) return false;
    this.world.despawn(local);
    this.localBySlot.delete(slot);
    this.sourceBySlot.delete(slot);
    this.sourceByLocal.delete(local);
    return true;
  }

  private createEntities(
    delta: WorldReplicaDelta,
  ): Result<{ spawned: number; replaced: number }, WorldReplicaError> {
    let spawned = 0;
    let replaced = 0;
    for (const section of delta.sections) {
      for (const source of section.entities) {
        const slot = source & SLOT_MASK;
        if (this.sourceBySlot.get(slot) === source) continue;
        if (this.forget(slot)) replaced++;
        const created = this.world.spawn();
        if (!created.ok) return writeFailed('an entity for a replicated row', created.error);
        this.localBySlot.set(slot, created.value);
        this.sourceBySlot.set(slot, source);
        this.sourceByLocal.set(created.value, source);
        spawned++;
      }
    }
    return ok({ spawned, replaced });
  }

  private applySection(section: WorldReplicaSection): Result<number, WorldReplicaError> {
    const component = this.declared[section.component];
    const fields = this.references[section.component];
    if (component === undefined || fields === undefined) {
      return err(
        new WorldReplicaError(
          'replica-component-set-mismatch',
          'a section for a declared component',
          {},
        ),
      );
    }
    let written = 0;
    let localCursor = 0;
    for (let row = 0; row < section.entities.length; row++) {
      const source = section.entities[row] as number;
      const local = this.entity(source);
      const value = section.values[row];
      const bindsLocal = section.local?.[localCursor] === row;
      if (bindsLocal) localCursor++;
      if (local === undefined || value === undefined) continue;
      if (bindsLocal) {
        const bound = this.bindLocal?.(component, source, value);
        if (bound === undefined) {
          if (this.world.hasComponent(local, component)) {
            const removed = this.world.removeComponent(local, component as never);
            if (!removed.ok) {
              return writeFailed('a replicated component removal', removed.error, component);
            }
          }
          continue;
        }
        Object.assign(value, bound);
      }
      if (fields.length > 0) this.translate(source, section.component, value, fields);
      const result = this.world.hasComponent(local, component)
        ? this.world.set(local, component as never, value as never)
        : this.world.addComponent(local, { component, data: value } as never);
      if (!result.ok) return writeFailed('a replicated component write', result.error, component);
      written++;
    }
    for (const source of section.absent) {
      const local = this.entity(source);
      if (local === undefined || !this.world.hasComponent(local, component)) continue;
      const result = this.world.removeComponent(local, component as never);
      if (!result.ok) return writeFailed('a replicated component removal', result.error, component);
    }
    return ok(written);
  }

  private translateEntity = (value: unknown): unknown => {
    if (typeof value !== 'number') return null;
    const local = this.entity(value);
    if (local === undefined) this.unresolved = true;
    return local ?? null;
  };

  private translateAsset(value: unknown, target: string): number {
    if (typeof value !== 'number' || value === 0) return 0;
    const local = this.remapAsset === undefined ? value : this.remapAsset(value, target);
    if (local === 0) this.unresolved = true;
    return local;
  }

  private translateField(field: ReferenceField, original: unknown): unknown {
    const one =
      field.kind === 'entity'
        ? this.translateEntity
        : (item: unknown) => this.translateAsset(item, field.target);
    return Array.isArray(original) ? original.map(one) : one(original);
  }

  private translate(
    source: number,
    component: number,
    value: Record<string, unknown>,
    fields: readonly ReferenceField[],
  ): void {
    const key = (source & SLOT_MASK) * COMPONENT_RADIX + component;
    this.deferred.delete(key);
    this.unresolved = false;
    const originals: unknown[] = [];
    for (const field of fields) {
      const current = value[field.name];
      const original =
        Array.isArray(current) || ArrayBuffer.isView(current)
          ? Array.from(current as unknown as ArrayLike<unknown>)
          : current;
      originals.push(original);
      value[field.name] = this.translateField(field, original);
    }
    if (this.unresolved) this.deferred.set(key, { source, component, originals });
  }
}

export function createWorldReplica(
  world: World,
  components: readonly Component[],
  options: WorldReplicaOptions = {},
): WorldReplica {
  return new Replica(world, components, options);
}
