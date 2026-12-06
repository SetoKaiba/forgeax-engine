import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { World } from '@forgeax/engine-ecs';
import { createPrimitiveMesh } from '@forgeax/engine-geometry';
import { Transform } from '@forgeax/engine-scene';
import { ShaderRegistry } from '@forgeax/engine-shader';
import { expect, it, vi } from 'vitest';
import { snapshot as makeSnapshot } from '../../__tests__/gpu-driven-production-fixture';
import { compareAscii } from '../../ascii-sort';
import { samplerContribution } from '../../assets/asset-decoders';
import { MeshFilter, MeshRenderer } from '../../components';
import { captureMaterialSnapshot, MaterialResource } from '../../material-resource';
import { Materials } from '../../materials';
import { createRenderPublisher } from '../../publication/publisher';
import { adoptWorkerPublicationMaterials } from '../../publication/received-materials';
import { RenderPublicationReceiver } from '../../publication/receiver';
import { renderPublicationTransfers } from '../../publication/record';
import { MaterialDispatch } from '../../scene/material-dispatch';
import { RenderScene, sceneSurfaceRowsOf } from '../../scene/render-scene-view';
import { SceneSlotFrame } from '../../scene/scene-slots';
import { walkSceneDataContributors } from '../../world/feature-view-systems';
import { createStandardSceneSurfaceAdmission } from '../standard-scene-data-admission';

function makeOwnedMaterial(overrides: Partial<MaterialResource['snapshot']> = {}) {
  const seed = makeSnapshot(1, 1).material.snapshot;
  return new MaterialResource(
    captureMaterialSnapshot({
      ...seed,
      materialHandle: 11,
      passes: [
        {
          name: 'forward',
          program: { module: 'forgeax::default-standard-pbr' },
          renderState: { tags: { LightMode: 'Forward' } },
        },
        {
          name: 'deferred',
          program: { module: 'forgeax::default-standard-pbr' },
          renderState: { tags: { LightMode: 'Deferred' } },
        },
      ],
      materialProgramInputs: {
        forward: {
          entryPoints: [{ name: 'fs_depth_masked', stage: 'fragment' }],
        },
        deferred: {
          entryPoints: [{ name: 'fs_gbuffer', stage: 'fragment' }],
          gbuffer: 'standard-gbuffer/2',
        },
      },
      ...overrides,
    }),
  );
}

it('reuses repeatsSceneDataWalk across unchanged, pose-only, instance-only, and scalar uniform updates', () => {
  const material = makeOwnedMaterial();
  const scene = new RenderScene();
  const dispatchOwner = new MaterialDispatch();
  const baseTransforms = new Float32Array(32);
  for (let i = 0; i < 2; i++) for (const j of [0, 5, 10, 15]) baseTransforms[i * 16 + j] = 1;

  scene.rebuild(
    Array.from({ length: 16 }, (_, index) => ({
      ...makeSnapshot(index + 1, 1),
      material,
      materials: [material],
      ...(index === 0
        ? {
            instances: {
              transforms: new Float32Array(baseTransforms),
              instanceCount: 2,
              cacheKey: 1,
              archVersion: 0,
            },
          }
        : {}),
    })),
  );
  for (const slot of scene.slotsSnapshot()) dispatchOwner.bind(slot.slot, slot.snapshot);

  const header = {
    viewIdentity: 'main-camera',
    generation: 1,
    deviceGeneration: 1,
    standardPipeline: true,
    cameraAvailable: true,
    lane: 'clustered' as const,
    renderPath: 'deferred' as const,
  };

  const runWalk = (previous: ReturnType<typeof walkSceneDataContributors> | undefined) => {
    const slots = scene.slotsSnapshot();
    const dispatch = dispatchOwner.query(slots);
    const renderables = scene.materialize(undefined, dispatchOwner.materials());
    const rows = sceneSurfaceRowsOf(renderables, renderables.at);
    if (rows === undefined) throw new Error('Expected captured scene surface rows');
    return walkSceneDataContributors(header, 'deferred', renderables, dispatch, rows, previous, 1);
  };

  const readSlot = vi.spyOn(SceneSlotFrame.prototype, 'readContentSlot');
  try {
    const initial = runWalk(undefined);
    expect(initial.status).toBe('available');
    // Material carries both Forward and Deferred passes, so Deferred lane visits 16 slots x 2 passes = 32.
    expect(readSlot).toHaveBeenCalledTimes(32);

    // 1. Unchanged frame hits repeatsSceneDataWalk without reading any slots.
    readSlot.mockClear();
    const unchanged = runWalk(initial);
    expect(unchanged).toBe(initial);
    expect(readSlot).not.toHaveBeenCalled();

    // 2. Pose-only update preserves contentEpoch and hits repeatsSceneDataWalk.
    const moved = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 0, 0, 1]);
    scene.apply([{ kind: 'update', entityKey: 2, world: moved }]);
    readSlot.mockClear();
    const poseUpdated = runWalk(initial);
    expect(poseUpdated).toBe(initial);
    expect(readSlot).not.toHaveBeenCalled();

    // 3. Same-count instance transform update preserves contentEpoch and hits repeatsSceneDataWalk.
    const movedInstances = new Float32Array(baseTransforms);
    movedInstances[12] = 9;
    scene.apply([
      {
        kind: 'update',
        entityKey: 1,
        instances: {
          transforms: movedInstances,
          instanceCount: 2,
          cacheKey: 1,
          archVersion: 0,
        },
      },
    ]);
    readSlot.mockClear();
    const instanceUpdated = runWalk(initial);
    expect(instanceUpdated).toBe(initial);
    expect(readSlot).not.toHaveBeenCalled();

    // 4. Pure scalar UBO uniform update keeps repeatsSceneDataWalk hitting.
    const prevSnapshot = material.snapshot;
    material.adopt(
      captureMaterialSnapshot({
        ...prevSnapshot,
        roughness: 0.72,
        paramSnapshot: { ...(prevSnapshot.paramSnapshot ?? {}), audioDrive: 0.9 },
      }),
    );
    dispatchOwner.adopt(material);
    readSlot.mockClear();
    const uniformUpdated = runWalk(initial);
    expect(uniformUpdated).toBe(initial);
    expect(readSlot).not.toHaveBeenCalled();

    // 5. Structural material change (transparent flips true) invalidates and re-walks.
    material.adopt(
      captureMaterialSnapshot({
        ...material.snapshot,
        transparent: true,
      }),
    );
    dispatchOwner.adopt(material);
    readSlot.mockClear();
    const structuralUpdated = runWalk(initial);
    expect(structuralUpdated).not.toBe(initial);
    expect(readSlot).toHaveBeenCalledTimes(32);
  } finally {
    readSlot.mockRestore();
  }
});

it('preserves received MaterialResource passes identity across worker uniform-only material updates', () => {
  const assets = new AssetRegistry({
    shaderRegistry: new ShaderRegistry({ manifestUrl: undefined }),
  });
  assets.installDecoder(samplerContribution.kind, samplerContribution.decoder);
  const world = new World({ assets });
  const cube = assets.create(createPrimitiveMesh('cube').unwrap()).unwrap();
  const mat = assets
    .create(Materials.standard({ baseColor: [1, 0.5, 0.25, 1], roughness: 0.4 }))
    .unwrap();
  world
    .spawn(
      { component: Transform, data: {} },
      { component: MeshFilter, data: { assetHandle: cube } },
      { component: MeshRenderer, data: { materials: [mat] } },
    )
    .unwrap();
  const identity = { source: 'worker-uniform-reuse', epoch: 1 };
  const publisher = createRenderPublisher(world, assets, identity);
  const receiver = new RenderPublicationReceiver(identity);
  try {
    const roundtrip = () => {
      world.update(1 / 60).unwrap();
      const candidate = publisher.prepare(1 / 60).unwrap();
      const cloned = structuredClone(candidate.message, {
        transfer: renderPublicationTransfers(candidate.message),
      });
      candidate.accept();
      const received = adoptWorkerPublicationMaterials(cloned);
      const accepted = receiver.accept(received).unwrap();
      const returns = renderPublicationTransfers(received);
      publisher
        .recycle(accepted.packet.revision, structuredClone(returns, { transfer: returns }))
        .unwrap();
      return accepted;
    };

    const first = roundtrip();
    const resident = first.materialUpdates[0];
    if (resident === undefined) throw new Error('Expected published material');
    const initialPasses = resident.snapshot.passes;

    assets.update(mat, { values: { roughness: 0.85 } }).unwrap();
    const second = roundtrip();
    expect(second.materialUpdates[0]).toBe(resident);
    expect(resident.snapshot.roughness).toBeCloseTo(0.85, 5);
    expect(resident.snapshot.passes).toBe(initialPasses);
  } finally {
    publisher.dispose();
    receiver.dispose();
  }
});

it('orders ASCII keys deterministically and builds multi-row SurfaceCoverageIdentity without JSON.stringify or localeCompare', () => {
  expect(compareAscii('a', 'b')).toBe(-1);
  expect(compareAscii('b', 'a')).toBe(1);
  expect(compareAscii('same', 'same')).toBe(0);
  expect(['z', 'B', 'a', 'A', '10', '2'].sort(compareAscii)).toEqual([
    '10',
    '2',
    'A',
    'B',
    'a',
    'z',
  ]);

  const admission = createStandardSceneSurfaceAdmission({
    viewIdentity: 'view-"main"',
    generation: 2,
    deviceGeneration: 3,
    standardPipeline: true,
    cameraAvailable: true,
    lane: 'clustered',
    renderPath: 'forward',
    contributors: [
      {
        id: '[2,10,0]',
        publication: 'pub-"\\\n-b',
        materialShaderId: 'forgeax::default-standard-pbr',
        geometry: 'mesh',
        deformation: 'rigid',
        entryPoint: 'fs_depth_masked',
        selectedProgram: '{"hash":"b"}',
      },
      {
        id: '[1,10,0]',
        publication: 'pub-a',
        materialShaderId: 'forgeax::default-standard-pbr',
        geometry: 'mesh',
        deformation: 'rigid',
        entryPoint: 'fs_depth_masked',
        selectedProgram: '{"hash":"a"}',
      },
    ],
  });

  const stringifySpy = vi.spyOn(JSON, 'stringify');
  const localeSpy = vi.spyOn(String.prototype, 'localeCompare');
  try {
    const identity = admission.identity;
    expect(stringifySpy).not.toHaveBeenCalled();
    expect(localeSpy).not.toHaveBeenCalled();
    const parsed = JSON.parse(identity) as unknown[];
    expect(parsed[0]).toBe('view-"main"');
    const contributors = parsed[8] as unknown[][];
    expect(contributors).toHaveLength(2);
    expect(contributors[0]?.[0]).toBe('[1,10,0]');
    expect(contributors[1]?.[0]).toBe('[2,10,0]');
    expect(contributors[1]?.[1]).toBe('pub-"\\\n-b');
  } finally {
    stringifySpy.mockRestore();
    localeSpy.mockRestore();
  }
});
