import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { World } from '@forgeax/engine-ecs';
import { createWorldReplica } from '@forgeax/engine-ecs/replica';
import { createPrimitiveMesh } from '@forgeax/engine-geometry';
import { AssetGuid } from '@forgeax/engine-pack/guid';
import { Transform } from '@forgeax/engine-scene';
import { ShaderRegistry } from '@forgeax/engine-shader';
import { type MaterialAsset, ok, type VideoAsset } from '@forgeax/engine-types';
import { describe, expect, it } from 'vitest';
import { publishRuntimeAssets } from '../../../../assets-runtime/src/__tests__/fixtures/runtime-publication';
import { samplerContribution } from '../../assets/asset-decoders';
import { Instances, MeshFilter, MeshRenderer } from '../../components';
import { Materials } from '../../materials';
import type { RenderableSnapshot } from '../../render-system-extract';
import {
  INSTANCE_TRANSFORM_FLOATS,
  InstanceTransformReceiverStore,
  stagePublishedInstanceTransforms,
} from '../instance-transforms';
import { createRenderPublisher } from '../publisher';
import {
  decodeRenderPublication,
  encodeRenderPublication,
  renderPublicationBytes,
  renderPublicationTransfers,
} from '../record';
import { RENDER_WORLD_COMPONENTS } from '../render-world-components';
import { ReplicaInstanceTransformRehydrator, ReplicaMaterialMediaTracker } from '../replica-media';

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
  const store = new InstanceTransformReceiverStore();
  const acceptedInstances = new Map<number, NonNullable<RenderableSnapshot['instances']>>();
  let acceptedMetadata: ReturnType<typeof decodeRenderPublication> extends {
    readonly ok: true;
    readonly value: infer P;
  }
    ? P extends { readonly metadata: infer M }
      ? M
      : never
    : never | undefined;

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
    const decoded = decodeRenderPublication(encoded, acceptedMetadata).unwrap();
    acceptedMetadata = decoded.metadata;

    const staged =
      decoded.instanceTransforms === undefined
        ? undefined
        : stagePublishedInstanceTransforms(decoded.instanceTransforms);
    if (decoded.instanceTransforms !== undefined) {
      expect(staged).toBeDefined();
    }
    if (decoded.baseline) {
      acceptedInstances.clear();
      store.clear();
    }
    for (const removed of decoded.removed) {
      acceptedInstances.delete(removed);
      store.delete(removed);
    }
    const upserted = new Set<number>();
    for (let i = 0; i + 1 < decoded.upserts.length; i += 2) {
      const entityKey = decoded.upserts[i] as number;
      const tpl = decoded.templates[decoded.upserts[i + 1] as number];
      upserted.add(entityKey);
      store.delete(entityKey);
      const inst = tpl?.snapshot.instances;
      if (inst === undefined) {
        acceptedInstances.delete(entityKey);
        continue;
      }
      const expected = inst.instanceCount * INSTANCE_TRANSFORM_FLOATS;
      if (inst.transforms.length === expected) {
        acceptedInstances.set(entityKey, inst);
      } else {
        const reconstructed = store.reconstructForUpsert(
          inst.instanceCount,
          staged?.byEntity.get(entityKey),
          staged?.floats,
          acceptedInstances.get(entityKey),
        );
        expect(reconstructed).toBeDefined();
        acceptedInstances.set(entityKey, { ...inst, transforms: reconstructed as Float32Array });
      }
    }
    if (staged !== undefined) {
      for (const [entityKey, entry] of staged.byEntity) {
        if (upserted.has(entityKey)) continue;
        const existing = acceptedInstances.get(entityKey);
        expect(existing).toBeDefined();
        const next = store.applyDelta(
          entityKey,
          existing as NonNullable<RenderableSnapshot['instances']>,
          entry,
          staged.floats,
        );
        acceptedInstances.set(entityKey, next);
      }
    }

    const returnEncoded = encodeRenderPublication(packet);
    const returnTransfers = renderPublicationTransfers(returnEncoded);
    const returned = structuredClone(returnTransfers, { transfer: returnTransfers });
    publisher.recycle(packet.revision, returned).unwrap();
    return {
      packet: saved,
      decoded,
      bytes,
      sendTransferCount: sendTransfers.length,
    };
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
    acceptedInstances,
    publish,
    spawn,
  };
}

describe('Zero-clone transferable PublishedInstanceTransforms', () => {
  it('transfers baseline and partial delta instance transforms cleanly without cloning template floats', () => {
    const f = createFixture();
    const matrices = makeIdentityMatrices(8);
    matrices[12] = 1;
    matrices[7 * 16 + 12] = 8;
    const entity = f.spawn(matrices);

    const baseline = f.publish();
    expect(baseline.packet.instanceTransforms).toBeDefined();
    expect(baseline.packet.templates[0]?.snapshot.instances?.transforms.length).toBe(0);
    expect(baseline.sendTransferCount).toBeGreaterThanOrEqual(2);
    const accepted0 = f.acceptedInstances.get(Number(entity));
    expect(accepted0?.instanceCount).toBe(8);
    expect(accepted0?.transforms[12]).toBe(1);
    expect(accepted0?.transforms[7 * 16 + 12]).toBe(8);

    // Idle frame emits no instance transform buffer.
    const idle = f.publish();
    expect(idle.packet.instanceTransforms).toBeUndefined();
    expect(idle.packet.upserts.length).toBe(0);

    // Partial instance transform edit sends only dirty range delta (no structural upsert!).
    const updated = makeTranslatedMatrix(42, 0, 0);
    f.world.setArrayRange(entity, Instances, 'transforms', 3 * 16, updated).unwrap();
    const delta = f.publish();
    expect(delta.packet.upserts.length).toBe(0);
    expect(delta.packet.instanceTransforms).toBeDefined();
    expect(delta.packet.instanceTransforms?.floatCount).toBe(16);
    const accepted1 = f.acceptedInstances.get(Number(entity));
    expect(accepted1?.transforms[12]).toBe(1);
    expect(accepted1?.transforms[3 * 16 + 12]).toBe(42);
    expect(accepted1?.transforms[7 * 16 + 12]).toBe(8);

    // Material change triggers structural upsert while reusing unchanged receiver transforms!
    f.world.set(entity, MeshRenderer, { materials: [f.altMaterial] }).unwrap();
    const matChange = f.publish();
    expect(matChange.packet.upserts.length).toBe(2);
    expect(matChange.packet.instanceTransforms).toBeUndefined();
    const accepted2 = f.acceptedInstances.get(Number(entity));
    expect(accepted2?.transforms[3 * 16 + 12]).toBe(42);
  });

  it('skips legacy extraction in replicaOnly mode and rehydrates WorldReplica Instances via transferable buffers (including empty shrink & despawn)', () => {
    const assets = new AssetRegistry({
      shaderRegistry: new ShaderRegistry({ manifestUrl: undefined }),
    });
    assets.installDecoder(samplerContribution.kind, samplerContribution.decoder);
    const sourceWorld = new World({ assets });
    const mirrorWorld = new World();
    const replica = createWorldReplica(mirrorWorld, RENDER_WORLD_COMPONENTS, {
      remapAsset: () => 0,
    });
    const cube = assets.create(createPrimitiveMesh('cube').unwrap()).unwrap();
    const material = assets.create(Materials.standard({ baseColor: [1, 1, 1, 1] })).unwrap();
    const publisher = createRenderPublisher(
      sourceWorld,
      assets,
      { source: 'replica-only-test', epoch: 1 },
      undefined,
      [],
      undefined,
      undefined,
      2,
      undefined,
      undefined,
      undefined,
      undefined,
      true,
    );
    const rehydrator = new ReplicaInstanceTransformRehydrator(new InstanceTransformReceiverStore());
    let acceptedMeta:
      | (ReturnType<typeof decodeRenderPublication> extends {
          readonly ok: true;
          readonly value: infer P;
        }
          ? P extends { readonly metadata: infer M }
            ? M
            : never
          : never)
      | undefined;

    const roundTrip = () => {
      sourceWorld.update(1 / 60).unwrap();
      const candidate = publisher.prepare(1 / 60).unwrap();
      const transfers = renderPublicationTransfers(candidate.message);
      const packet = structuredClone(candidate.packet, { transfer: transfers });
      candidate.accept();
      const encoded = encodeRenderPublication(packet);
      const decoded = decodeRenderPublication(encoded, acceptedMeta).unwrap();
      acceptedMeta = decoded.metadata;

      expect(decoded.templates.length).toBe(0);
      expect(decoded.upserts.length).toBe(0);
      expect(decoded.removed.length).toBe(0);
      expect(decoded.transforms.byteLength).toBe(0);
      expect(decoded.replica).toBeDefined();
      if (decoded.replica === undefined) {
        throw new Error('expected decoded.replica in replicaOnly mode');
      }

      const rehydrated = rehydrator.rehydrate(decoded.replica, decoded.instanceTransforms).unwrap();
      replica.apply(rehydrated).unwrap();

      const retTransfers = renderPublicationTransfers(encoded);
      const returned = structuredClone(retTransfers, { transfer: retTransfers });
      publisher.recycle(packet.revision, returned).unwrap();
      return { decoded };
    };

    const matrices = makeIdentityMatrices(6);
    matrices[12] = 3;
    matrices[5 * 16 + 12] = 15;
    const entity = sourceWorld
      .spawn(
        { component: Transform, data: {} },
        { component: MeshFilter, data: { assetHandle: cube } },
        { component: MeshRenderer, data: { materials: [material] } },
        { component: Instances, data: { transforms: matrices } },
      )
      .unwrap();

    // Baseline transfers full 6*16 floats out-of-band and rehydrates mirrorWorld identically.
    const r0 = roundTrip();
    expect(r0.decoded.instanceTransforms?.floatCount).toBe(6 * 16);
    const mirrorEnt0 = replica.entity(Number(entity));
    expect(mirrorEnt0).toBeDefined();
    if (mirrorEnt0 === undefined) {
      throw new Error('expected mirrored entity in replica');
    }
    const inst0 = mirrorWorld.get(mirrorEnt0, Instances).unwrap();
    expect(inst0?.transforms.length).toBe(6 * 16);
    expect(inst0?.transforms[12]).toBe(3);
    expect(inst0?.transforms[5 * 16 + 12]).toBe(15);

    // Idle frame emits no instanceTransforms buffer and keeps mirrorWorld intact.
    const r1 = roundTrip();
    expect(r1.decoded.instanceTransforms).toBeUndefined();
    const inst1 = mirrorWorld.get(mirrorEnt0, Instances).unwrap();
    expect(inst1?.transforms[5 * 16 + 12]).toBe(15);

    // Partial dirty range transfers only 16 floats and updates mirrorWorld accurately.
    sourceWorld
      .setArrayRange(entity, Instances, 'transforms', 2 * 16, makeTranslatedMatrix(99, 0, 0))
      .unwrap();
    const r2 = roundTrip();
    expect(r2.decoded.instanceTransforms?.floatCount).toBe(16);
    const inst2 = mirrorWorld.get(mirrorEnt0, Instances).unwrap();
    expect(inst2?.transforms[12]).toBe(3);
    expect(inst2?.transforms[2 * 16 + 12]).toBe(99);
    expect(inst2?.transforms[5 * 16 + 12]).toBe(15);

    // Explicit shrink to empty Float32Array(0) must NOT be confused with out-of-band sentinel.
    sourceWorld.set(entity, Instances, { transforms: new Float32Array(0) }).unwrap();
    roundTrip();
    const inst3 = mirrorWorld.get(mirrorEnt0, Instances).unwrap();
    expect(inst3?.transforms.length).toBe(0);

    // Despawn removes entity cleanly.
    sourceWorld.despawn(entity).unwrap();
    roundTrip();
    expect(replica.entity(Number(entity))).toBeUndefined();
  });

  it('prunes acceptedInstances on replica component removal & empty shrink for non-renderable entities in default mode', () => {
    const assets = new AssetRegistry({
      shaderRegistry: new ShaderRegistry({ manifestUrl: undefined }),
    });
    assets.installDecoder(samplerContribution.kind, samplerContribution.decoder);
    const sourceWorld = new World({ assets });
    const mirrorWorld = new World();
    const replica = createWorldReplica(mirrorWorld, RENDER_WORLD_COMPONENTS, {
      remapAsset: () => 0,
    });
    const publisher = createRenderPublisher(sourceWorld, assets, {
      source: 'default-replica-prune-test',
      epoch: 1,
    });
    const rehydrator = new ReplicaInstanceTransformRehydrator(new InstanceTransformReceiverStore());
    let acceptedMeta:
      | (ReturnType<typeof decodeRenderPublication> extends {
          readonly ok: true;
          readonly value: infer P;
        }
          ? P extends { readonly metadata: infer M }
            ? M
            : never
          : never)
      | undefined;

    const roundTrip = () => {
      sourceWorld.update(1 / 60).unwrap();
      const candidate = publisher.prepare(1 / 60).unwrap();
      const transfers = renderPublicationTransfers(candidate.message);
      const packet = structuredClone(candidate.packet, { transfer: transfers });
      candidate.accept();
      const encoded = encodeRenderPublication(packet);
      const decoded = decodeRenderPublication(encoded, acceptedMeta).unwrap();
      acceptedMeta = decoded.metadata;
      if (decoded.replica === undefined) {
        throw new Error('expected decoded.replica in default mode');
      }
      const rehydrated = rehydrator.rehydrate(decoded.replica, decoded.instanceTransforms).unwrap();
      replica.apply(rehydrated).unwrap();
      const retTransfers = renderPublicationTransfers(encoded);
      const returned = structuredClone(retTransfers, { transfer: retTransfers });
      publisher.recycle(packet.revision, returned).unwrap();
      return decoded;
    };

    // Non-renderable entity (no MeshFilter/MeshRenderer): tracked only via replica copyField.
    const initial = makeIdentityMatrices(3);
    initial[12] = 7;
    const entity = sourceWorld
      .spawn(
        { component: Transform, data: {} },
        { component: Instances, data: { transforms: initial } },
      )
      .unwrap();

    roundTrip();
    const mirrorEnt = replica.entity(Number(entity));
    if (mirrorEnt === undefined) {
      throw new Error('expected mirrored entity in replica');
    }
    expect(mirrorWorld.get(mirrorEnt, Instances).unwrap()?.transforms[12]).toBe(7);

    // Remove Instances completely, then re-add with the SAME count (3): publisher must emit full
    // baseline range instead of assuming receiver still caches the removed entry.
    sourceWorld.removeComponent(entity, Instances).unwrap();
    roundTrip();
    expect(mirrorWorld.hasComponent(mirrorEnt, Instances)).toBe(false);

    const readded = makeIdentityMatrices(3);
    readded[12] = 55;
    readded[2 * 16 + 12] = 88;
    sourceWorld
      .addComponent(entity, { component: Instances, data: { transforms: readded } })
      .unwrap();
    const afterReadd = roundTrip();
    expect(afterReadd.instanceTransforms?.floatCount).toBe(3 * 16);
    const inst = mirrorWorld.get(mirrorEnt, Instances).unwrap();
    expect(inst?.transforms[12]).toBe(55);
    expect(inst?.transforms[2 * 16 + 12]).toBe(88);

    // Shrink to empty Float32Array(0), then expand back to same count (3).
    sourceWorld.set(entity, Instances, { transforms: new Float32Array(0) }).unwrap();
    roundTrip();
    expect(mirrorWorld.get(mirrorEnt, Instances).unwrap()?.transforms.length).toBe(0);

    const reexpanded = makeIdentityMatrices(3);
    reexpanded[12] = 123;
    sourceWorld.set(entity, Instances, { transforms: reexpanded }).unwrap();
    roundTrip();
    expect(mirrorWorld.get(mirrorEnt, Instances).unwrap()?.transforms[12]).toBe(123);
  });

  it('resolves numeric, GUID-string, and 16-byte GUID video references in ReplicaMaterialMediaTracker', async () => {
    const assets = new AssetRegistry({
      shaderRegistry: new ShaderRegistry({ manifestUrl: undefined }),
    });
    assets.installDecoder(
      { kind: 'video' },
      {
        decode: async ({ envelope }) => ok(envelope.payload as VideoAsset),
        prepare: (value) => ok(value),
      },
    );
    const numVideo = assets
      .create({ kind: 'video', url: 'https://example.invalid/numeric.mp4' })
      .unwrap() as unknown as number;
    const parsedStr = AssetGuid.parse('019d0000-0000-7000-8000-000000000101');
    const parsedBytes = AssetGuid.parse('019d0000-0000-7000-8000-000000000102');
    if (!parsedStr.ok || !parsedBytes.ok) throw new Error('invalid fixture GUID');
    const strGuid = parsedStr.value;
    const bytesGuid = parsedBytes.value;
    publishRuntimeAssets(assets, [
      {
        guid: AssetGuid.format(strGuid),
        asset: { kind: 'video', url: 'https://example.invalid/str.mp4' },
      },
      {
        guid: AssetGuid.format(bytesGuid),
        asset: { kind: 'video', url: 'https://example.invalid/bytes.mp4' },
      },
    ]);
    const strVideo = (
      await assets.load(AssetGuid.format(strGuid), 'video')
    ).unwrap() as unknown as number;
    const bytesVideo = (
      await assets.load(AssetGuid.format(bytesGuid), 'video')
    ).unwrap() as unknown as number;

    const matAsset: MaterialAsset = {
      kind: 'material',
      parameters: [],
      values: {
        directNum: numVideo,
        nestedStr: { texture: AssetGuid.format(strGuid) },
        nestedBytes: { texture: bytesGuid },
      },
    };
    const tracker = new ReplicaMaterialMediaTracker();
    const staged = tracker.stage([[101, matAsset, 1]], [], assets);
    expect(staged.hasVideoMaterials).toBe(true);
    const clips = new Set(staged.videoClipsByMaterial.get(101) ?? []);
    expect(clips.has(numVideo)).toBe(true);
    expect(clips.has(strVideo)).toBe(true);
    expect(clips.has(bytesVideo)).toBe(true);
    staged.commit();
    expect(tracker.hasKnownVideoMaterials()).toBe(true);
  });
});
