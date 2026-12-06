import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { World } from '@forgeax/engine-ecs';
import { createPrimitiveMesh } from '@forgeax/engine-geometry';
import { Transform } from '@forgeax/engine-scene';
import { ShaderRegistry } from '@forgeax/engine-shader';
import { expect, it } from 'vitest';
import { snapshot as makeSnapshot } from '../../__tests__/gpu-driven-production-fixture';
import { samplerContribution } from '../../assets/asset-decoders';
import { Instances, MeshFilter, MeshRenderer } from '../../components';
import { InstanceProjectionStore } from '../../instances';
import { captureMaterialSnapshot, MaterialResource } from '../../material-resource';
import { Materials } from '../../materials';
import type { RenderableSnapshot } from '../../render-system-extract';
import { setSceneRow } from '../../scene/__tests__/scene-row-writes';
import { PersistentRenderScene } from '../../scene/render-scene';
import { SceneSlots } from '../../scene/scene-slots';
import { preparePublicationGeometry } from '../prepare-geometry';
import { createRenderPublisher } from '../publisher';
import { RenderPublicationReceiver } from '../receiver';
import {
  encodeRenderPublication,
  renderPublicationBytes,
  renderPublicationTransfers,
} from '../record';

function makeIdentityMatrices(count: number): Float32Array {
  const out = new Float32Array(count * 16);
  for (let i = 0; i < count; i++) {
    const base = i * 16;
    out[base] = 1;
    out[base + 5] = 1;
    out[base + 10] = 1;
    out[base + 15] = 1;
  }
  return out;
}

function makeTranslatedMatrix(x: number, y: number, z: number): Float32Array {
  const m = makeIdentityMatrices(1);
  m[12] = x;
  m[13] = y;
  m[14] = z;
  return m;
}

function createFixture() {
  const assets = new AssetRegistry({
    shaderRegistry: new ShaderRegistry({ manifestUrl: undefined }),
  });
  assets.installDecoder(samplerContribution.kind, samplerContribution.decoder);
  const world = new World({ assets });
  const cube = assets.create(createPrimitiveMesh('cube').unwrap()).unwrap();
  const material = assets.create(Materials.standard({ baseColor: [1, 1, 1, 1] })).unwrap();
  const altMaterial = assets.create(Materials.standard({ baseColor: [0.2, 0.5, 0.9, 1] })).unwrap();
  const identity = { source: 'instance-transforms-test', epoch: 1 };
  const publisher = createRenderPublisher(world, assets, identity);
  const instanceStore = new InstanceProjectionStore();
  const receiver = new RenderPublicationReceiver(identity, undefined, (prepared) =>
    preparePublicationGeometry(prepared, assets, instanceStore),
  );
  const scene = new PersistentRenderScene({ assets });

  const publish = () => {
    world.update(1 / 60).unwrap();
    const candidate = publisher.prepare(1 / 60).unwrap();
    const sendTransfers = renderPublicationTransfers(candidate.message);
    const hadInstanceBuffer = candidate.packet.instanceTransforms !== undefined;
    const sourceInstanceBuffer = candidate.packet.instanceTransforms?.buffer;
    const packet = structuredClone(candidate.packet, { transfer: sendTransfers });
    if (hadInstanceBuffer && sourceInstanceBuffer !== undefined) {
      expect(sourceInstanceBuffer.byteLength).toBe(0);
    }
    candidate.accept();
    const saved = structuredClone(packet);
    const encoded = encodeRenderPublication(packet);
    const bytes = renderPublicationBytes(encoded);
    const accepted = receiver.accept(encoded).unwrap();
    const frame = scene.consumePublication(accepted);
    const returnEncoded = encodeRenderPublication(packet);
    const returnTransfers = renderPublicationTransfers(returnEncoded);
    const returned = structuredClone(returnTransfers, { transfer: returnTransfers });
    publisher.recycle(packet.revision, returned).unwrap();
    return { packet: saved, accepted, frame, bytes, sendTransferCount: sendTransfers.length };
  };

  const spawn = (matrices: Float32Array) =>
    world
      .spawn(
        { component: Transform, data: {} },
        { component: MeshFilter, data: { assetHandle: cube } },
        { component: MeshRenderer, data: { materials: [material] } },
        { component: Instances, data: { transforms: matrices } },
      )
      .unwrap();

  return {
    world,
    assets,
    cube,
    material,
    altMaterial,
    publisher,
    receiver,
    scene,
    publish,
    spawn,
  };
}

it('publishes 250 consecutive setArrayRange frames with 0 templates, recycled transfers, 0 leaks, and preserved contentEpoch', () => {
  const f = createFixture();
  try {
    const count = 64;
    const expected = makeIdentityMatrices(count);
    const entity = f.spawn(new Float32Array(expected));

    const baseline = f.publish();
    expect(baseline.packet.templates).toHaveLength(1);
    expect(baseline.packet.templates[0]?.snapshot.instances?.transforms.length).toBe(0);
    expect(baseline.packet.instanceTransforms?.entryCount).toBe(1);
    expect(baseline.packet.instanceTransforms?.floatCount).toBe(count * 16);
    expect(baseline.sendTransferCount).toBe(2);
    expect(baseline.bytes.columns).toBeGreaterThanOrEqual(20 + count * 64);

    const initialRow = baseline.frame.renderables.find((r) => r.entityKey === entity);
    const initialInstances = initialRow?.instances;
    if (initialInstances === undefined) throw new Error('Missing baseline instances');
    expect(initialInstances.transforms).toEqual(expected);

    const initialEpoch = f.scene.compositionSlots().contentEpoch;
    expect(initialEpoch).toBeDefined();
    const initialCollectionId = initialInstances.collectionId;
    const initialGenerations = initialInstances.generations;
    const initialRevision = initialInstances.revision ?? 0;

    for (let frame = 1; frame <= 250; frame++) {
      const start = (frame * 3) % (count - 3);
      const rangeCount = 3;
      const patch = makeIdentityMatrices(rangeCount);
      for (let i = 0; i < rangeCount; i++) {
        const x = frame * 0.25 + i;
        const y = -frame * 0.125;
        const z = i * 2 + 1;
        patch[i * 16 + 12] = x;
        patch[i * 16 + 13] = y;
        patch[i * 16 + 14] = z;
      }
      expected.set(patch, start * 16);
      f.world.setArrayRange(entity, Instances, 'transforms', start * 16, patch).unwrap();

      const published = f.publish();
      expect(published.packet.templates).toHaveLength(0);
      expect(published.packet.upserts).toHaveLength(0);
      expect(published.sendTransferCount).toBe(2);
      expect(published.packet.instanceTransforms?.entryCount).toBe(1);
      expect(published.packet.instanceTransforms?.floatCount).toBe(rangeCount * 16);
      expect(f.scene.compositionSlots().contentEpoch).toBe(initialEpoch);
      expect(published.accepted.scene.delta?.contentUpdatedSlots).toHaveLength(0);
      expect(published.accepted.scene.delta?.instanceUpdatedSlots).toHaveLength(1);

      const row = published.frame.renderables.find((r) => r.entityKey === entity);
      const nextInstances = row?.instances;
      if (nextInstances === undefined) throw new Error(`Missing instances at frame ${frame}`);
      expect(nextInstances.collectionId).toBe(initialCollectionId);
      expect(nextInstances.generations).toBe(initialGenerations);
      expect(nextInstances.revision).toBe(initialRevision + frame);
      expect(nextInstances.dirtyRanges).toEqual([{ start, end: start + rangeCount }]);
      expect(nextInstances.transforms).toEqual(expected);
    }

    const inspection = f.publisher.inspect();
    expect(inspection.inFlightCount).toBe(0);
    expect(inspection.instanceTransformAllocations).toBeLessThanOrEqual(4);
    expect(inspection.instanceTransformPooledBuffers).toBeGreaterThanOrEqual(1);
    expect(inspection.instanceTransformPooledBuffers).toBeLessThanOrEqual(4);
  } finally {
    f.publisher.dispose();
    f.receiver.dispose();
    f.scene.dispose();
  }
});

it('handles multi-range deltas, simultaneous root pose moves, discard retry, structural edits, and resize cleanly', () => {
  const f = createFixture();
  try {
    const expected = makeIdentityMatrices(8);
    const entity = f.spawn(new Float32Array(expected));
    f.publish();

    // Multi-range delta + simultaneous root Transform move in the same frame.
    const m1 = makeTranslatedMatrix(1, 2, 3);
    const m5 = makeTranslatedMatrix(5, 6, 7);
    const m6 = makeTranslatedMatrix(8, 9, 10);
    expected.set(m1, 1 * 16);
    expected.set(m5, 5 * 16);
    expected.set(m6, 6 * 16);
    f.world.setArrayRange(entity, Instances, 'transforms', 1 * 16, m1).unwrap();
    f.world.setArrayRange(entity, Instances, 'transforms', 5 * 16, m5).unwrap();
    f.world.setArrayRange(entity, Instances, 'transforms', 6 * 16, m6).unwrap();
    f.world.set(entity, Transform, { pos: [11, 12, 13] }).unwrap();

    const multi = f.publish();
    expect(multi.packet.templates).toHaveLength(0);
    expect(multi.packet.upserts).toHaveLength(0);
    // Adjacent ranges [5, 6) and [6, 7) coalesce into [5, 7), giving 2 packed entries total.
    expect(multi.packet.instanceTransforms?.entryCount).toBe(2);
    const multiRow = multi.frame.renderables.find((r) => r.entityKey === entity);
    expect(multiRow?.instances?.transforms).toEqual(expected);
    expect(multiRow?.transform.world[12]).toBe(11);
    expect(multiRow?.transform.world[13]).toBe(12);
    expect(multiRow?.transform.world[14]).toBe(13);

    // Discarded candidate recycles its buffer and retries both discarded and subsequent deltas.
    const m2 = makeTranslatedMatrix(-2, 0, 4);
    expected.set(m2, 2 * 16);
    f.world.setArrayRange(entity, Instances, 'transforms', 2 * 16, m2).unwrap();
    f.world.update(1 / 60).unwrap();
    const pooledBefore = f.publisher.inspect().instanceTransformPooledBuffers;
    const discarded = f.publisher.prepare(1 / 60).unwrap();
    expect(discarded.packet.templates).toHaveLength(0);
    expect(discarded.packet.instanceTransforms).toBeDefined();
    discarded.discard();
    expect(f.publisher.inspect().instanceTransformPooledBuffers).toBeGreaterThanOrEqual(
      pooledBefore,
    );

    const m3 = makeTranslatedMatrix(0, -3, 6);
    expected.set(m3, 3 * 16);
    f.world.setArrayRange(entity, Instances, 'transforms', 3 * 16, m3).unwrap();
    const retried = f.publish();
    expect(retried.packet.templates).toHaveLength(0);
    expect(
      retried.frame.renderables.find((r) => r.entityKey === entity)?.instances?.transforms,
    ).toEqual(expected);

    // Structural material change with unchanged Instances omits instanceTransforms completely.
    f.world.set(entity, MeshRenderer, { materials: [f.altMaterial] }).unwrap();
    const materialChange = f.publish();
    expect(materialChange.packet.templates).toHaveLength(1);
    expect(materialChange.packet.templates[0]?.snapshot.instances?.transforms.length).toBe(0);
    expect(materialChange.packet.instanceTransforms).toBeUndefined();
    expect(
      materialChange.frame.renderables.find((r) => r.entityKey === entity)?.instances?.transforms,
    ).toEqual(expected);

    // Count resize falls back to structural upsert + full binary transfer.
    const grown = makeIdentityMatrices(12);
    grown[11 * 16 + 12] = 99;
    f.world.set(entity, Instances, { transforms: grown }).unwrap();
    const resized = f.publish();
    expect(resized.packet.templates).toHaveLength(1);
    expect(resized.packet.instanceTransforms?.floatCount).toBe(12 * 16);
    expect(
      resized.frame.renderables.find((r) => r.entityKey === entity)?.instances?.transforms,
    ).toEqual(grown);

    // Shrink to 0 instances and grow back to 2.
    f.world.set(entity, Instances, { transforms: new Float32Array(0) }).unwrap();
    const empty = f.publish();
    expect(empty.packet.instanceTransforms).toBeUndefined();
    expect(
      empty.frame.renderables.find((r) => r.entityKey === entity)?.instances?.instanceCount,
    ).toBe(0);

    const restored = makeIdentityMatrices(2);
    restored[16 + 12] = 42;
    f.world.set(entity, Instances, { transforms: restored }).unwrap();
    const regrown = f.publish();
    expect(
      regrown.frame.renderables.find((r) => r.entityKey === entity)?.instances?.transforms,
    ).toEqual(restored);
  } finally {
    f.publisher.dispose();
    f.receiver.dispose();
    f.scene.dispose();
  }
});

it('rejects malformed instanceTransforms payloads and enforces returned buffer shape on recycle', () => {
  const f = createFixture();
  try {
    const matrices = makeIdentityMatrices(4);
    const entity = f.spawn(new Float32Array(matrices));
    f.publish();

    // Prepare a real delta frame, then validate recycle rejects wrong buffer count.
    f.world
      .setArrayRange(entity, Instances, 'transforms', 0, makeTranslatedMatrix(4, 0, 0))
      .unwrap();
    f.world.update(1 / 60).unwrap();
    const candidate = f.publisher.prepare(1 / 60).unwrap();
    const packet = structuredClone(candidate.packet, {
      transfer: renderPublicationTransfers(candidate.message),
    });
    candidate.accept();

    // Missing instanceTransforms buffer in recycle must fail with shape error.
    const encoded = encodeRenderPublication(packet);
    const transfers = renderPublicationTransfers(encoded);
    expect(transfers).toHaveLength(2);
    const badRecycle = f.publisher.recycle(packet.revision, [transfers[0] as ArrayBuffer]);
    expect(badRecycle.ok).toBe(false);
    if (!badRecycle.ok) expect(badRecycle.error.detail.reason).toBe('shape');

    // Corrupted payload with NaN float must be rejected by receiver without corrupting revision.
    const nanPacket = structuredClone(packet);
    if (nanPacket.instanceTransforms === undefined)
      throw new Error('Expected instanceTransforms payload');
    new Float32Array(nanPacket.instanceTransforms.buffer, 20, 16)[0] = Number.NaN;
    const nanResult = f.receiver.accept(encodeRenderPublication(nanPacket));
    expect(nanResult.ok).toBe(false);
    if (!nanResult.ok) expect(nanResult.error.detail.reason).toBe('shape');

    // Out-of-bounds range must also be rejected cleanly.
    const oobPacket = structuredClone(packet);
    if (oobPacket.instanceTransforms === undefined)
      throw new Error('Expected instanceTransforms payload');
    new Uint32Array(oobPacket.instanceTransforms.buffer, 0, 5)[2] = 4;
    const oobResult = f.receiver.accept(encodeRenderPublication(oobPacket));
    expect(oobResult.ok).toBe(false);
    if (!oobResult.ok) expect(oobResult.error.detail.reason).toBe('shape');

    // Original valid packet still adopts cleanly after failed attempts.
    const accepted = f.receiver.accept(encoded);
    expect(accepted.ok).toBe(true);
    const returned = structuredClone(transfers, { transfer: transfers });
    expect(f.publisher.recycle(packet.revision, returned).ok).toBe(true);
  } finally {
    f.publisher.dispose();
    f.receiver.dispose();
    f.scene.dispose();
  }
});

it('SceneSlots.writeInstanceTransforms updates slices in place and preserves contentEpoch', () => {
  const slots = new SceneSlots();
  const base = makeSnapshot(1, 1);
  const material = new MaterialResource(captureMaterialSnapshot(base.material.snapshot));
  const transforms = makeIdentityMatrices(4);
  const row: RenderableSnapshot = {
    ...base,
    material,
    materials: [material],
    instances: {
      transforms,
      instanceCount: 4,
      cacheKey: 1,
      archVersion: 0,
    },
  };
  setSceneRow(slots, 0, { entityKey: 1, generation: 1, snapshot: row });
  const before = slots.capture();
  const initialVersion = before.slotAt(0)?.version;

  const patch = makeIdentityMatrices(2);
  patch[12] = 7;
  patch[16 + 13] = -9;
  const updated = slots.writeInstanceTransforms(0, patch, 1, 2);
  const after = slots.capture();

  expect(after.contentEpoch).toBe(before.contentEpoch);
  expect(updated.version).toBeGreaterThan(initialVersion ?? 0);
  expect(transforms[12]).toBe(0);
  expect(transforms[16 + 12]).toBe(7);
  expect(transforms[32 + 13]).toBe(-9);
  expect(transforms[48 + 12]).toBe(0);
  expect(() => slots.writeInstanceTransforms(0, patch, 3, 2)).toThrow(RangeError);
});
