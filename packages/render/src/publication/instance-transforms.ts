import type { InstancesSnapshot } from '../render-system-extract';

/** Sixteen Float32 values per column-major 4x4 instance transform matrix. */
export const INSTANCE_TRANSFORM_FLOATS = 16;

/** Five Uint32 header words per packed range: entityKey, totalCount, rangeStart, rangeCount, floatOffset. */
export const INSTANCE_TRANSFORM_ENTRY_WORDS = 5;
const INSTANCE_TRANSFORM_ENTRY_BYTES = INSTANCE_TRANSFORM_ENTRY_WORDS * 4;
const MIN_POOL_BUCKET_BYTES = 256;
const MAX_POOL_BUFFERS_PER_BUCKET = 4;
const MAX_TOTAL_POOLED_BUFFERS = 16;

/** Zero-length marker placed in structural templates whose floats travel in the binary payload. */
export const EMPTY_INSTANCE_TRANSFORMS = new Float32Array(0);

/**
 * Packed, transferable binary payload of per-frame instance matrix updates.
 * Plain object shape survives structured cloning across Worker MessagePorts.
 */
export interface PublishedInstanceTransforms {
  readonly buffer: ArrayBuffer;
  readonly entryCount: number;
  readonly floatCount: number;
}

/** Half-open matrix index range `[start, end)`. */
export interface InstanceTransformRange {
  readonly start: number;
  readonly end: number;
}

/** Source write request for one instanced entity in a candidate publication. */
export interface InstanceTransformWriteEntry {
  readonly entityKey: number;
  readonly totalCount: number;
  readonly source: ArrayLike<number>;
  readonly ranges: readonly InstanceTransformRange[];
}

/** Validated range slice inside a received `PublishedInstanceTransforms` buffer. */
export interface StagedInstanceTransformRange {
  readonly rangeStart: number;
  readonly rangeCount: number;
  readonly floatOffset: number;
}

/** Validated per-entity transform ranges from a received binary payload. */
export interface StagedEntityInstanceTransforms {
  readonly entityKey: number;
  readonly totalCount: number;
  readonly ranges: StagedInstanceTransformRange[];
}

/** Receiver-validated view over a received `PublishedInstanceTransforms` payload. */
export interface StagedInstanceTransforms {
  readonly floats: Float32Array;
  readonly byEntity: Map<number, StagedEntityInstanceTransforms>;
}

/** Logical byte length of the header table plus tightly packed matrix floats. */
export function instanceTransformsByteLength(entryCount: number, floatCount: number): number {
  return entryCount * INSTANCE_TRANSFORM_ENTRY_BYTES + floatCount * 4;
}

function isPositiveU32(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0 && value <= 0xffffffff;
}

function isNonNegativeU32(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= 0xffffffff;
}

function nextPowerOfTwo(bytes: number): number {
  let capacity = MIN_POOL_BUCKET_BYTES;
  while (capacity < bytes) capacity *= 2;
  return capacity;
}

function isPowerOfTwo(bytes: number): boolean {
  return bytes >= MIN_POOL_BUCKET_BYTES && (bytes & (bytes - 1)) === 0;
}

/** Convert ECS float-element change ranges into sorted, coalesced matrix ranges. */
export function coalesceInstanceTransformRanges(
  change: 'whole' | readonly { readonly start: number; readonly end: number }[],
  totalCount: number,
): InstanceTransformRange[] {
  if (totalCount <= 0) return [];
  if (change === 'whole') return [{ start: 0, end: totalCount }];
  if (change.length === 0) return [];
  const raw: InstanceTransformRange[] = [];
  for (let i = 0; i < change.length; i++) {
    const entry = change[i] as { readonly start: number; readonly end: number };
    const start = Math.max(0, Math.floor(entry.start / INSTANCE_TRANSFORM_FLOATS));
    const end = Math.min(totalCount, Math.ceil(entry.end / INSTANCE_TRANSFORM_FLOATS));
    if (start < end) raw.push({ start, end });
  }
  if (raw.length <= 1) return raw;
  raw.sort((a, b) => a.start - b.start || a.end - b.end);
  const merged: InstanceTransformRange[] = [];
  let current = raw[0] as InstanceTransformRange;
  for (let i = 1; i < raw.length; i++) {
    const next = raw[i] as InstanceTransformRange;
    if (next.start <= current.end) {
      if (next.end > current.end) current = { start: current.start, end: next.end };
    } else {
      merged.push(current);
      current = next;
    }
  }
  merged.push(current);
  return merged;
}

/** Validate only the dirty matrix floats that will be packed for this frame. */
export function areInstanceTransformRangesFinite(
  source: ArrayLike<number>,
  ranges: readonly InstanceTransformRange[],
): boolean {
  for (let i = 0; i < ranges.length; i++) {
    const range = ranges[i] as InstanceTransformRange;
    const start = range.start * INSTANCE_TRANSFORM_FLOATS;
    const end = range.end * INSTANCE_TRANSFORM_FLOATS;
    for (let j = start; j < end; j++) {
      if (!Number.isFinite(source[j])) return false;
    }
  }
  return true;
}

/** Power-of-two capacity bucket pool for transferable instance-transform buffers. */
export class InstanceTransformBufferPool {
  private readonly buckets = new Map<number, ArrayBuffer[]>();
  private pooled = 0;
  private allocations = 0;

  acquire(requiredBytes: number): ArrayBuffer {
    const capacity = nextPowerOfTwo(Math.max(MIN_POOL_BUCKET_BYTES, requiredBytes));
    const bucket = this.buckets.get(capacity);
    if (bucket !== undefined) {
      while (bucket.length > 0) {
        const buffer = bucket.pop() as ArrayBuffer;
        this.pooled--;
        if (buffer.byteLength === capacity) return buffer;
      }
      this.buckets.delete(capacity);
    }
    this.allocations++;
    return new ArrayBuffer(capacity);
  }

  recycle(buffer: ArrayBuffer): void {
    const length = buffer.byteLength;
    if (!isPowerOfTwo(length) || this.pooled >= MAX_TOTAL_POOLED_BUFFERS) return;
    let bucket = this.buckets.get(length);
    if (bucket !== undefined && bucket.length >= MAX_POOL_BUFFERS_PER_BUCKET) return;
    if (bucket === undefined) {
      bucket = [];
      this.buckets.set(length, bucket);
    }
    bucket.push(buffer);
    this.pooled++;
  }

  clear(): void {
    this.buckets.clear();
    this.pooled = 0;
  }

  inspect(): { readonly allocations: number; readonly pooledBuffers: number } {
    return { allocations: this.allocations, pooledBuffers: this.pooled };
  }
}

/** Pack all dirty instance matrix ranges for one frame into a single pooled ArrayBuffer. */
export function packInstanceTransforms(
  entries: readonly InstanceTransformWriteEntry[],
  pool: InstanceTransformBufferPool,
): PublishedInstanceTransforms | undefined {
  let entryCount = 0;
  let floatCount = 0;
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i] as InstanceTransformWriteEntry;
    for (let r = 0; r < entry.ranges.length; r++) {
      const range = entry.ranges[r] as InstanceTransformRange;
      const count = range.end - range.start;
      if (count <= 0) continue;
      entryCount++;
      floatCount += count * INSTANCE_TRANSFORM_FLOATS;
    }
  }
  if (entryCount === 0) return undefined;
  const buffer = pool.acquire(instanceTransformsByteLength(entryCount, floatCount));
  const header = new Uint32Array(buffer, 0, entryCount * INSTANCE_TRANSFORM_ENTRY_WORDS);
  const floats = new Float32Array(buffer, entryCount * INSTANCE_TRANSFORM_ENTRY_BYTES, floatCount);
  let headerOffset = 0;
  let floatOffset = 0;
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i] as InstanceTransformWriteEntry;
    const typed = entry.source instanceof Float32Array ? entry.source : undefined;
    for (let r = 0; r < entry.ranges.length; r++) {
      const range = entry.ranges[r] as InstanceTransformRange;
      const rangeCount = range.end - range.start;
      if (rangeCount <= 0) continue;
      header[headerOffset] = entry.entityKey;
      header[headerOffset + 1] = entry.totalCount;
      header[headerOffset + 2] = range.start;
      header[headerOffset + 3] = rangeCount;
      header[headerOffset + 4] = floatOffset;
      headerOffset += INSTANCE_TRANSFORM_ENTRY_WORDS;
      const srcStart = range.start * INSTANCE_TRANSFORM_FLOATS;
      const srcFloats = rangeCount * INSTANCE_TRANSFORM_FLOATS;
      if (typed !== undefined) {
        floats.set(typed.subarray(srcStart, srcStart + srcFloats), floatOffset);
      } else {
        for (let k = 0; k < srcFloats; k++)
          floats[floatOffset + k] = entry.source[srcStart + k] ?? 0;
      }
      floatOffset += srcFloats;
    }
  }
  return { buffer, entryCount, floatCount };
}

function validEntryBounds(
  entityKey: number,
  totalCount: number,
  rangeStart: number,
  rangeCount: number,
  floatOffset: number,
  floatCount: number,
): boolean {
  return (
    entityKey >= 0 &&
    totalCount > 0 &&
    rangeCount > 0 &&
    rangeStart + rangeCount <= totalCount &&
    floatOffset % INSTANCE_TRANSFORM_FLOATS === 0 &&
    floatOffset + rangeCount * INSTANCE_TRANSFORM_FLOATS <= floatCount
  );
}

function finiteFloatSlice(floats: Float32Array, start: number, count: number): boolean {
  for (let i = start, end = start + count; i < end; i++) {
    if (!Number.isFinite(floats[i])) return false;
  }
  return true;
}

/** Validate a received binary payload without mutating any receiver state. */
export function stagePublishedInstanceTransforms(
  published: PublishedInstanceTransforms,
): StagedInstanceTransforms | undefined {
  if (
    published === null ||
    typeof published !== 'object' ||
    !(published.buffer instanceof ArrayBuffer) ||
    !isPositiveU32(published.entryCount) ||
    !isNonNegativeU32(published.floatCount) ||
    published.floatCount % INSTANCE_TRANSFORM_FLOATS !== 0
  )
    return undefined;
  const required = instanceTransformsByteLength(published.entryCount, published.floatCount);
  if (required > published.buffer.byteLength) return undefined;
  const header = new Uint32Array(
    published.buffer,
    0,
    published.entryCount * INSTANCE_TRANSFORM_ENTRY_WORDS,
  );
  const floats = new Float32Array(
    published.buffer,
    published.entryCount * INSTANCE_TRANSFORM_ENTRY_BYTES,
    published.floatCount,
  );
  const byEntity = new Map<number, StagedEntityInstanceTransforms>();
  for (let i = 0; i < published.entryCount; i++) {
    const base = i * INSTANCE_TRANSFORM_ENTRY_WORDS;
    const entityKey = header[base] as number;
    const totalCount = header[base + 1] as number;
    const rangeStart = header[base + 2] as number;
    const rangeCount = header[base + 3] as number;
    const floatOffset = header[base + 4] as number;
    if (
      !validEntryBounds(
        entityKey,
        totalCount,
        rangeStart,
        rangeCount,
        floatOffset,
        published.floatCount,
      )
    )
      return undefined;
    if (!finiteFloatSlice(floats, floatOffset, rangeCount * INSTANCE_TRANSFORM_FLOATS))
      return undefined;
    let entity = byEntity.get(entityKey);
    if (entity === undefined) {
      entity = { entityKey, totalCount, ranges: [] };
      byEntity.set(entityKey, entity);
    } else if (entity.totalCount !== totalCount) {
      return undefined;
    }
    entity.ranges.push({ rangeStart, rangeCount, floatOffset });
  }
  return { floats, byEntity };
}

function coversFullRange(
  ranges: readonly StagedInstanceTransformRange[],
  totalCount: number,
): boolean {
  if (ranges.length === 1) {
    const single = ranges[0] as StagedInstanceTransformRange;
    return single.rangeStart === 0 && single.rangeCount === totalCount;
  }
  const sorted = ranges.map((r) => ({ start: r.rangeStart, end: r.rangeStart + r.rangeCount }));
  sorted.sort((a, b) => a.start - b.start || a.end - b.end);
  let covered = 0;
  for (let i = 0; i < sorted.length; i++) {
    const item = sorted[i] as InstanceTransformRange;
    if (item.start > covered) return false;
    if (item.end > covered) covered = item.end;
  }
  return covered >= totalCount;
}

function applyStagedRanges(
  target: Float32Array,
  floats: Float32Array,
  ranges: readonly StagedInstanceTransformRange[],
): InstanceTransformRange[] {
  const dirty: InstanceTransformRange[] = [];
  for (let i = 0; i < ranges.length; i++) {
    const r = ranges[i] as StagedInstanceTransformRange;
    const dstStart = r.rangeStart * INSTANCE_TRANSFORM_FLOATS;
    const len = r.rangeCount * INSTANCE_TRANSFORM_FLOATS;
    target.set(floats.subarray(r.floatOffset, r.floatOffset + len), dstStart);
    dirty.push({ start: r.rangeStart, end: r.rangeStart + r.rangeCount });
  }
  if (dirty.length <= 1) return dirty;
  dirty.sort((a, b) => a.start - b.start || a.end - b.end);
  const merged: InstanceTransformRange[] = [];
  let current = dirty[0] as InstanceTransformRange;
  for (let i = 1; i < dirty.length; i++) {
    const next = dirty[i] as InstanceTransformRange;
    if (next.start <= current.end) {
      if (next.end > current.end) current = { start: current.start, end: next.end };
    } else {
      merged.push(current);
      current = next;
    }
  }
  merged.push(current);
  return merged;
}

interface PingPongTransformEntry {
  readonly count: number;
  readonly buffers: [Float32Array, Float32Array];
  front: 0 | 1;
  pendingBackRanges: InstanceTransformRange[];
}

/**
 * Receiver-private ping-pong transform storage for zero-allocation delta updates.
 * Never mutates external projection buffers or the prior submitted frame's buffer.
 */
export class InstanceTransformReceiverStore {
  private readonly entries = new Map<number, PingPongTransformEntry>();

  delete(entityKey: number): void {
    this.entries.delete(entityKey);
  }

  clear(): void {
    this.entries.clear();
  }

  /** Reconstruct complete instance transforms for a structural upsert whose template stripped floats. */
  reconstructForUpsert(
    totalCount: number,
    staged: StagedEntityInstanceTransforms | undefined,
    floats: Float32Array | undefined,
    existing: InstancesSnapshot | undefined,
  ): Float32Array | undefined {
    if (totalCount === 0) return EMPTY_INSTANCE_TRANSFORMS;
    const expectedFloats = totalCount * INSTANCE_TRANSFORM_FLOATS;
    if (staged === undefined) {
      if (
        existing !== undefined &&
        existing.instanceCount === totalCount &&
        existing.transforms.length === expectedFloats
      )
        return existing.transforms;
      return undefined;
    }
    if (staged.totalCount !== totalCount || floats === undefined) return undefined;
    let target: Float32Array;
    if (coversFullRange(staged.ranges, totalCount)) {
      target = new Float32Array(expectedFloats);
    } else if (
      existing !== undefined &&
      existing.instanceCount === totalCount &&
      existing.transforms.length === expectedFloats
    ) {
      target = new Float32Array(existing.transforms);
    } else {
      return undefined;
    }
    applyStagedRanges(target, floats, staged.ranges);
    return target;
  }

  /** Apply delta matrix ranges into the back ping-pong buffer, preserving prior frame history. */
  applyDelta(
    entityKey: number,
    existing: InstancesSnapshot,
    staged: StagedEntityInstanceTransforms,
    floats: Float32Array,
  ): InstancesSnapshot {
    let entry = this.entries.get(entityKey);
    if (
      entry === undefined ||
      entry.count !== existing.instanceCount ||
      entry.buffers[entry.front] !== existing.transforms
    ) {
      entry = {
        count: existing.instanceCount,
        buffers: [new Float32Array(existing.transforms), new Float32Array(existing.transforms)],
        front: 0,
        pendingBackRanges: [],
      };
      this.entries.set(entityKey, entry);
    }
    const prevBuffer = entry.buffers[entry.front];
    const nextIndex: 0 | 1 = entry.front === 0 ? 1 : 0;
    const nextBuffer = entry.buffers[nextIndex];
    for (let i = 0; i < entry.pendingBackRanges.length; i++) {
      const range = entry.pendingBackRanges[i] as InstanceTransformRange;
      const start = range.start * INSTANCE_TRANSFORM_FLOATS;
      const end = range.end * INSTANCE_TRANSFORM_FLOATS;
      nextBuffer.set(prevBuffer.subarray(start, end), start);
    }
    const dirtyRanges = applyStagedRanges(nextBuffer, floats, staged.ranges);
    entry.front = nextIndex;
    entry.pendingBackRanges = dirtyRanges;
    return {
      ...existing,
      transforms: nextBuffer,
      ...(existing.revision === undefined ? {} : { revision: existing.revision + 1 }),
      dirtyRanges,
    };
  }
}
