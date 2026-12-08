import { f32ToBits } from './command-stream.js';
import type { MaterialId, MeshId, RenderObjectId } from './handles.js';
import {
  OBJ_FLAG_CAST_SHADOW,
  OBJ_FLAG_FRUSTUM_CULLED,
  OBJ_FLAG_MASKED,
  OBJ_FLAG_RECEIVE_SHADOW,
  OBJ_FLAG_TRANSPARENT,
  OBJ_FLAG_VISIBLE,
  type SceneDeltaWriter,
  type SceneTransformRow,
  type UpsertObjectInput,
} from './scene-delta.js';

export function quantizeDistSqU16(dx: number, dy: number, dz: number): number {
  return (f32ToBits(dx * dx + dy * dy + dz * dz) >>> 15) & 0xffff;
}

export interface KernelSceneObjectInput {
  readonly entityId: number;
  readonly meshKey: string | number;
  readonly materialKey: string | number;
  /** Column-major 4x4 world matrix. */
  readonly worldMatrix: ArrayLike<number>;
  readonly submeshIndex?: number | undefined;
  readonly layerMask?: number | undefined;
  readonly visible?: boolean | undefined;
  readonly castShadow?: boolean | undefined;
  readonly receiveShadow?: boolean | undefined;
  readonly frustumCulled?: boolean | undefined;
}

export function sceneObjectFlags(
  obj: KernelSceneObjectInput,
  transparent: boolean,
  masked: boolean,
  castShadow: boolean,
): number {
  return (
    (obj.visible !== false ? OBJ_FLAG_VISIBLE : 0) |
    (castShadow ? OBJ_FLAG_CAST_SHADOW : 0) |
    (obj.receiveShadow !== false ? OBJ_FLAG_RECEIVE_SHADOW : 0) |
    (obj.frustumCulled !== false ? OBJ_FLAG_FRUSTUM_CULLED : 0) |
    (transparent ? OBJ_FLAG_TRANSPARENT : 0) |
    (masked ? OBJ_FLAG_MASKED : 0)
  );
}

export interface KernelSceneMatrixSlot<T extends Float32Array | Float64Array>
  extends SceneTransformRow<T> {
  slot: number;
}

/** Dense, bounded matrix pages. The scene adapter owns row identity and source precision. */
export class KernelSceneMatrixPages<T extends Float32Array | Float64Array> {
  private readonly slots: KernelSceneMatrixSlot<T>[] = [];
  readonly empty: T;
  constructor(private readonly arrayType: new (length: number) => T) {
    this.empty = new arrayType(0);
  }

  add<R extends KernelSceneMatrixSlot<T>>(row: R): R {
    const slot = this.slots.length;
    const last = this.slots[slot - 1];
    const hasRoom = last !== undefined && last.offset + 16 < last.world.length;
    row.slot = slot;
    row.world = hasRoom ? last.world : new this.arrayType(Math.min(slot + 1, 64) * 16);
    row.offset = hasRoom ? last.offset + 16 : 0;
    this.slots.push(row);
    return row;
  }

  remove(row: KernelSceneMatrixSlot<T>): void {
    const last = this.slots.pop() as KernelSceneMatrixSlot<T>;
    if (last !== row) {
      // Fill the hole with the last live row so an emptied tail page becomes collectible.
      for (let k = 0; k < 16; k++)
        row.world[row.offset + k] = last.world[last.offset + k] as number;
      last.slot = row.slot;
      last.world = row.world;
      last.offset = row.offset;
      this.slots[row.slot] = last;
    }
  }

  clear(): void {
    this.slots.length = 0;
  }
}

type SceneObjectRecord = {
  -readonly [K in Exclude<
    keyof Required<UpsertObjectInput>,
    'submeshCount'
  >]: Required<UpsertObjectInput>[K];
} & KernelSceneMatrixSlot<Float32Array> & {
    meshKey: string | number;
    materialKey: string | number;
    stamp: number;
    skinned: boolean;
    params: Float32Array;
    paramsU32: Uint32Array;
  };

const NO_DRAW_PARAMS = new Float32Array(8);
const NO_DRAW_PARAMS_U32 = new Uint32Array(NO_DRAW_PARAMS.buffer, NO_DRAW_PARAMS.byteOffset, 8);
const VISIBLE_TRANSPARENT = OBJ_FLAG_VISIBLE | OBJ_FLAG_TRANSPARENT;

function copyWorldIfChanged(row: SceneTransformRow, src: ArrayLike<number>): boolean {
  const { world, offset } = row;
  for (let i = 0; i < 16; ++i) {
    const next = src[i] as number;
    if (world[offset + i] !== next && world[offset + i] !== Math.fround(next)) {
      for (; i < 16; ++i) world[offset + i] = src[i] as number;
      return true;
    }
  }
  return false;
}

/** Tracks the admitted entity rows for both full and incremental kernel scene publication. */
// Source ids below this bound are also indexed by position; larger ids stay in the Map only.
const DENSE_ROW_LIMIT = 1 << 20;

export class KernelSceneObjects {
  readonly rows = new Map<number, SceneObjectRecord>();
  /** Rows whose source id is a small integer, for the per-row lookups of a transform batch. */
  private readonly denseRows: (SceneObjectRecord | undefined)[] = [];
  readonly upserts: UpsertObjectInput[] = [];
  readonly removed: RenderObjectId[] = [];
  private readonly matrices = new KernelSceneMatrixPages<Float32Array>(Float32Array);
  readonly transforms: SceneTransformRow[] = [];
  private packedMatrices: Float32Array | undefined;
  private packedCount = 0;
  private packedStart = 0;
  readonly drawParams: SceneObjectRecord[] = [];
  private stamp = 0;
  private seen = 0;
  private nextId = 1;
  private readonly allocateIdFn: (() => RenderObjectId) | undefined;
  private readonly onRemoveFn: ((id: RenderObjectId) => void) | undefined;
  transparent = 0;
  skinned = 0;

  constructor(allocateId?: () => RenderObjectId, onRemove?: (id: RenderObjectId) => void) {
    this.allocateIdFn = allocateId;
    this.onRemoveFn = onRemove;
  }

  private allocObjectId(): RenderObjectId {
    return this.allocateIdFn !== undefined
      ? this.allocateIdFn()
      : (this.nextId++ as RenderObjectId);
  }

  begin(): void {
    this.stamp++;
    this.seen = 0;
    this.packedStart = this.packedCount = 0;
    this.packedMatrices = undefined;
    this.upserts.length = this.removed.length = this.transforms.length = this.drawParams.length = 0;
  }

  write(writer: SceneDeltaWriter): void {
    writer.removeObjects(this.removed);
    writer.upsertObjects(this.upserts);
    writer.setTransformRows(
      this.transforms,
      this.packedMatrices,
      this.packedStart,
      this.packedCount,
    );
    writer.setDrawParamRows(this.drawParams);
    this.packedMatrices = undefined;
    this.packedStart = this.packedCount = 0;
  }

  clear(): void {
    this.begin();
    this.rows.clear();
    this.denseRows.length = 0;
    this.matrices.clear();
    this.nextId = 1;
    this.transparent = this.skinned = 0;
  }

  update(
    obj: KernelSceneObjectInput,
    meshId: MeshId,
    materialId: MaterialId,
    bounds: {
      readonly boundsMin: UpsertObjectInput['localBoundsMin'];
      readonly boundsMax: UpsertObjectInput['localBoundsMax'];
    },
    flags: number,
    queue: number,
    skinSlot: number,
    skinned: boolean,
  ): SceneObjectRecord {
    const { entityId, meshKey, materialKey } = obj;
    const submeshStart = obj.submeshIndex ?? 0;
    const layerMask = (obj.layerMask ?? 0xffff_ffff) >>> 0;
    let row = this.rows.get(entityId);
    if (row === undefined) {
      row = this.matrices.add({
        world: this.matrices.empty,
        offset: 0,
        slot: 0,
        objectId: this.allocObjectId(),
        meshId,
        materialId,
        meshKey,
        materialKey,
        localBoundsMin: bounds.boundsMin,
        localBoundsMax: bounds.boundsMax,
        entityOrder: entityId,
        submeshStart,
        layerMask,
        objFlags: flags,
        queue,
        skinSlot,
        skinned,
        stamp: this.stamp,
        params: NO_DRAW_PARAMS,
        paramsU32: NO_DRAW_PARAMS_U32,
      });
      this.seen++;
      this.rows.set(entityId, row);
      if (entityId >= 0 && entityId < DENSE_ROW_LIMIT) this.denseRows[entityId] = row;
      this.upserts.push(row);
      copyWorldIfChanged(row, obj.worldMatrix);
      this.transforms.push(row);
      this.count(row, 1);
      return row;
    }
    if (row.stamp !== this.stamp) {
      row.stamp = this.stamp;
      this.seen++;
    }
    if (row.meshKey !== meshKey) row.meshKey = meshKey;
    if (row.materialKey !== materialKey) row.materialKey = materialKey;
    if (
      row.meshId !== meshId ||
      row.materialId !== materialId ||
      row.queue !== queue ||
      row.objFlags !== flags ||
      row.skinSlot !== skinSlot ||
      row.submeshStart !== submeshStart ||
      row.layerMask !== layerMask ||
      row.skinned !== skinned
    ) {
      this.count(row, -1);
      row.meshId = meshId;
      row.materialId = materialId;
      row.submeshStart = submeshStart;
      row.layerMask = layerMask;
      row.objFlags = flags;
      row.queue = queue;
      row.skinSlot = skinSlot;
      row.skinned = skinned;
      row.localBoundsMin = bounds.boundsMin;
      row.localBoundsMax = bounds.boundsMax;
      this.upserts.push(row);
      this.count(row, 1);
    }
    if (copyWorldIfChanged(row, obj.worldMatrix)) this.transforms.push(row);
    return row;
  }

  private readonly paramScratchF32 = new Float32Array(8);
  private readonly paramScratchU32 = new Uint32Array(this.paramScratchF32.buffer);

  private packParamScratch(
    values: readonly number[] | undefined,
    affine: number,
    slot: number,
    invMask: number,
    paramX: number,
  ): void {
    const nextF = this.paramScratchF32;
    const nextU = this.paramScratchU32;
    for (let i = 0; i < 6; i++) {
      nextF[i] = values?.[i] ?? 0;
    }
    nextF[6] = affine;
    nextF[7] = slot;
    if (paramX !== 0 && nextF[4] === 0) nextF[4] = paramX;
    if (invMask !== 0 && nextF[5] === 0) nextU[5] = invMask;
  }

  updateParams(
    row: SceneObjectRecord,
    values: readonly number[] | undefined,
    affine: number,
    slot: number,
    rawParamYU32 = 0,
    paramX = 0,
  ): void {
    const last = row.params;
    const invMask = rawParamYU32 >>> 0;
    if (values === undefined && affine === 0 && slot === 0 && invMask === 0 && paramX === 0) {
      if (last !== NO_DRAW_PARAMS) {
        row.params = NO_DRAW_PARAMS;
        row.paramsU32 = NO_DRAW_PARAMS_U32;
        this.drawParams.push(row);
      }
      return;
    }
    this.packParamScratch(values, affine, slot, invMask, paramX);
    const nextU = this.paramScratchU32;
    const lastU = row.paramsU32;
    let changed = false;
    for (let i = 0; i < 8; i++) {
      if (lastU[i] !== nextU[i]) {
        changed = true;
        break;
      }
    }
    if (!changed) return;
    if (last === NO_DRAW_PARAMS) {
      const owned = new Float32Array(8);
      row.params = owned;
      row.paramsU32 = new Uint32Array(owned.buffer, owned.byteOffset, 8);
    }
    row.paramsU32.set(nextU);
    this.drawParams.push(row);
  }

  private count(row: SceneObjectRecord, sign: number): void {
    if ((row.objFlags & VISIBLE_TRANSPARENT) === VISIBLE_TRANSPARENT) this.transparent += sign;
    if (row.skinned) this.skinned += sign;
  }

  remove(entityId: number): void {
    const row = this.rows.get(entityId);
    if (row === undefined) return;
    this.count(row, -1);
    this.removed.push(row.objectId);
    this.onRemoveFn?.(row.objectId);
    this.rows.delete(entityId);
    if (entityId >= 0 && entityId < DENSE_ROW_LIMIT) this.denseRows[entityId] = undefined;
    this.matrices.remove(row);
  }

  removeAll(): void {
    for (const row of this.rows.values()) {
      this.removed.push(row.objectId);
      this.onRemoveFn?.(row.objectId);
    }
    this.rows.clear();
    this.denseRows.length = 0;
    this.matrices.clear();
    this.transparent = 0;
    this.skinned = 0;
  }

  finishSnapshot(): void {
    if (this.seen === this.rows.size) return;
    for (const row of this.rows.values()) {
      if (row.stamp !== this.stamp) this.remove(row.entityOrder);
    }
  }

  moveBatch(ids: ArrayLike<number>, matrices: Float32Array, count: number): void {
    const start = this.transforms.length;
    for (let i = 0; i < count; i++) {
      const id = ids[i] as number;
      const row = id >= 0 && id < DENSE_ROW_LIMIT ? this.denseRows[id] : this.rows.get(id);
      if (row === undefined) continue;
      const offset = i * 16;
      for (let k = 0; k < 16; k++) row.world[row.offset + k] = matrices[offset + k] as number;
      this.transforms.push(row);
    }
    if (count > 0 && this.transforms.length - start === count && matrices.length >= count * 16) {
      this.packedStart = start;
      this.packedCount = count;
      this.packedMatrices = matrices;
    }
  }
}
