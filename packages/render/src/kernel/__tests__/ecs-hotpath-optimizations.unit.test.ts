import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { World } from '@forgeax/engine-ecs';
import { createBoxGeometry } from '@forgeax/engine-geometry';
import {
  type KernelAssetApi,
  type KernelOwnedAssetApi,
  type KernelStandardMaterialInput,
  type KernelStandardSceneRenderer,
  type MaterialId,
  ok,
} from '@forgeax/engine-render-kernel';
import { Transform } from '@forgeax/engine-scene';
import { ShaderRegistry } from '@forgeax/engine-shader';
import { describe, expect, it, vi } from 'vitest';
import {
  Camera,
  perspective,
  TRANSPARENCY_SORTED,
  TRANSPARENCY_WEIGHTED_BLENDED,
} from '../../components/camera';
import { Instances } from '../../components/instances';
import { MeshFilter } from '../../components/mesh-filter';
import { MeshRenderer } from '../../components/mesh-renderer';
import { Visibility, VisibilityStateValue } from '../../components/visibility';
import { Materials } from '../../materials';
import { EcsSceneSource } from '../ecs-scene-source';
import {
  EcsSubsystemsSync,
  type SubsystemsFrameContext,
  type SubsystemsHostAdapter,
} from '../ecs-subsystems-sync';

function makeFrameCtx(): SubsystemsFrameContext {
  return {
    width: 64,
    height: 64,
    camera: {
      viewProj: new Float32Array(16),
      view: new Float32Array(16),
      proj: new Float32Array(16),
      position: [0, 0, 5],
      near: 0.1,
      far: 100,
    },
    lights: [],
    envBinding: {},
  };
}

function createMockSubsystemsHost(): SubsystemsHostAdapter {
  return {
    outputFormat: 'rgba8unorm',
    enableWaterAdvanced: vi.fn(() => ok({ featureName: 'water', setParams: vi.fn() } as never)),
    enableVolumetricCloud: vi.fn(() => ok({ featureName: 'cloud', setParams: vi.fn() } as never)),
    enableSubsurfaceScatter: vi.fn(() => ok({ featureName: 'sss', setParams: vi.fn() } as never)),
    enableOit: vi.fn(() =>
      ok({ featureName: 'oit', setTriangles: vi.fn(), clear: vi.fn() } as never),
    ),
    enableStereoComposite: vi.fn(() => ok({ featureName: 'stereo', setParams: vi.fn() } as never)),
    enablePcssContactShadow: vi.fn(() => ok({ featureName: 'pcss', setParams: vi.fn() } as never)),
    setFeatureEnabled: vi.fn(() => true),
    renderLeftEyeCapture: vi.fn(() => ok(undefined)),
  };
}

function createMockSceneRenderer() {
  let nextMatId = 1;
  const matRecords = new Map<
    string,
    {
      id: number;
      transparent: boolean;
      alphaMode: string | undefined;
      shaderKey: string | undefined;
    }
  >();
  const syncCalls: Array<{
    upserts: number;
    removed: number;
    dirtyCount: number;
    dirtyIds: number[];
    dirtyMatrices: number[];
    upsertEntityIds: number[];
  }> = [];
  const ensureMaterialInputs: KernelStandardMaterialInput[] = [];

  const source = {
    namespace: 'ecs',
    disposed: false,
    scopeKey: (k: string | number) => `ecs:${String(k)}`,
    ensureMesh: vi.fn(() => ok(1)),
    removeMesh: vi.fn(() => true),
    ensureTexture: vi.fn(() => ok(1)),
    removeTexture: vi.fn(() => true),
    ensureSampler: vi.fn(() => ok(1)),
    registerCustomShader: vi.fn(() => ok(1)),
    setSkinPalette: vi.fn(() => 0),
    removeMaterial: vi.fn((key: string | number) => {
      matRecords.delete(String(key));
      return true;
    }),
    ensureMaterial: vi.fn((input: KernelStandardMaterialInput) => {
      ensureMaterialInputs.push(input);
      const k = String(input.key);
      const existing = matRecords.get(k);
      const trans = input.transparent === true;
      const shaderKey =
        input.customShaderKey === undefined ? undefined : String(input.customShaderKey);
      if (
        existing !== undefined &&
        existing.transparent === trans &&
        existing.alphaMode === input.alphaMode &&
        existing.shaderKey === shaderKey
      ) {
        return ok(existing.id as MaterialId);
      }
      const id = nextMatId++;
      matRecords.set(k, { id, transparent: trans, alphaMode: input.alphaMode, shaderKey });
      return ok(id as MaterialId);
    }),
    syncIncremental: vi.fn(
      (input: {
        upserts?: readonly { entityId: number }[];
        removedEntityIds?: readonly number[];
        dirtyTransformEntityIds?: Int32Array;
        dirtyTransformMatrices?: Float32Array;
        dirtyTransformCount?: number;
      }) => {
        const count = input.dirtyTransformCount ?? 0;
        syncCalls.push({
          upserts: input.upserts?.length ?? 0,
          removed: input.removedEntityIds?.length ?? 0,
          dirtyCount: count,
          dirtyIds:
            input.dirtyTransformEntityIds === undefined
              ? []
              : Array.from(input.dirtyTransformEntityIds.subarray(0, count)),
          dirtyMatrices:
            input.dirtyTransformMatrices === undefined
              ? []
              : Array.from(input.dirtyTransformMatrices.subarray(0, count * 16)),
          upsertEntityIds: (input.upserts ?? []).map((u) => u.entityId),
        });
        return ok({
          objects: 0,
          upserts: input.upserts?.length ?? 0,
          removed: input.removedEntityIds?.length ?? 0,
          dirtyTransforms: count,
        });
      },
    ),
    dispose: vi.fn(),
  };

  const renderer = {
    createSceneSource: vi.fn(() => ok(source)),
    registerExternalTexture: vi.fn(),
    unregisterExternalTexture: vi.fn(),
    registerFeature: vi.fn(() => ok(undefined)),
    unregisterFeature: vi.fn(() => true),
  } as unknown as KernelStandardSceneRenderer;

  return { renderer, source, syncCalls, ensureMaterialInputs };
}

describe('ECS hot-path optimizations (P0 + P1)', () => {
  it('P0: caches material subsystem flags by revision, skips hidden SSS materials, and avoids steady-frame snapshot clones', () => {
    const assets = new AssetRegistry();
    const world = new World({ assets });
    const box = assets.create(createBoxGeometry(1, 1, 1).unwrap()).unwrap();
    const visibleOpaque = assets
      .create(Materials.standard({ baseColor: [0.8, 0.2, 0.2, 1] }))
      .unwrap();
    const visibleTrans = assets
      .create(Materials.unlit([0.2, 0.6, 1.0, 0.5], { transparent: true }))
      .unwrap();
    const stripStaticSwitches = (mat: ReturnType<typeof Materials.surface>) => {
      const { staticSwitches: _switches, ...rest } = mat as unknown as Record<string, unknown>;
      return rest as never;
    };
    const hiddenSss = assets
      .create(
        stripStaticSwitches(
          Materials.surface({
            shadingModel: 'subsurface',
            baseColor: [1, 0.8, 0.7, 1],
            subsurfaceOpacity: 0.75,
          }),
        ),
      )
      .unwrap();

    world.spawn({
      component: Camera,
      data: {
        ...perspective({ fov: Math.PI / 3, aspect: 1, near: 0.1, far: 100 }),
        transparency: TRANSPARENCY_SORTED,
      },
    });
    for (let i = 0; i < 10; i++) {
      world.spawn(
        { component: Transform, data: { pos: new Float32Array([i, 0, 0]) } },
        { component: MeshFilter, data: { assetHandle: box } },
        {
          component: MeshRenderer,
          data: { materials: [i % 2 === 0 ? visibleOpaque : visibleTrans] },
        },
      );
    }
    const hiddenEnt = world
      .spawn(
        { component: Transform, data: { pos: new Float32Array([0, 2, 0]) } },
        { component: MeshFilter, data: { assetHandle: box } },
        { component: MeshRenderer, data: { materials: [hiddenSss] } },
        { component: Visibility, data: { state: VisibilityStateValue.hidden } },
      )
      .unwrap();

    const snapshotSpy = vi.spyOn(assets, 'snapshot');
    const sync = new EcsSubsystemsSync();
    const host = createMockSubsystemsHost();
    const mockAssets = {
      createTexture: vi.fn(),
      destroyTexture: vi.fn(),
    } as unknown as KernelAssetApi & KernelOwnedAssetApi;

    // Frame 1: reads visibleOpaque and visibleTrans ONCE each; hiddenSss is never cloned.
    sync.sync(world, mockAssets, host, makeFrameCtx());
    expect(sync.getStatus().subsurfaceActive).toBe(false);
    expect(sync.getStatus().oitSortedDrawCount).toBe(5);
    expect(snapshotSpy).toHaveBeenCalledTimes(2);

    // Steady frames 2..6 in sorted mode: ZERO snapshot clones.
    snapshotSpy.mockClear();
    for (let f = 0; f < 5; f++) {
      sync.sync(world, mockAssets, host, makeFrameCtx());
    }
    expect(snapshotSpy).toHaveBeenCalledTimes(0);
    expect(sync.getStatus().oitSortedDrawCount).toBe(5);

    // Unhiding the SSS entity activates subsurface scattering with exactly 1 snapshot read.
    world.set(hiddenEnt, Visibility, { state: VisibilityStateValue.visible }).unwrap();
    sync.sync(world, mockAssets, host, makeFrameCtx());
    expect(sync.getStatus().subsurfaceActive).toBe(true);
    expect(snapshotSpy).toHaveBeenCalledTimes(1);

    // Subsequent steady frame with SSS active: ZERO snapshot clones.
    snapshotSpy.mockClear();
    sync.sync(world, mockAssets, host, makeFrameCtx());
    expect(snapshotSpy).toHaveBeenCalledTimes(0);

    // Editing a material bumps revision and invalidates ONLY that handle.
    assets.replace(visibleOpaque, Materials.standard({ baseColor: [0.1, 0.9, 0.1, 1] })).unwrap();
    sync.sync(world, mockAssets, host, makeFrameCtx());
    expect(snapshotSpy).toHaveBeenCalledTimes(1);

    // Switching camera to WBOIT still reuses cached material flags (only mesh snapshots are read).
    snapshotSpy.mockClear();
    const camEnt = [...world.query({ read: [Camera] }).unwrap()][0]?.entity;
    expect(camEnt).toBeDefined();
    if (camEnt !== undefined) {
      world
        .set(camEnt, Camera, {
          ...perspective({ fov: Math.PI / 3, aspect: 1, near: 0.1, far: 100 }),
          transparency: TRANSPARENCY_WEIGHTED_BLENDED,
        })
        .unwrap();
    }
    sync.sync(world, mockAssets, host, makeFrameCtx());
    expect(sync.getStatus().oitActive).toBe(true);
    expect(sync.getStatus().oitAccumulatedDrawCount).toBe(5);
    // Snapshot was only called for the MeshAsset (5 draws), NOT for materials!
    for (const call of snapshotSpy.mock.calls) {
      expect(Number(call[0])).toBe(Number(box));
    }

    sync.dispose(mockAssets);
    assets.dispose();
  });

  it('P0: updates custom surfaceModule frameTime without cloning unchanged MaterialAssets every frame', () => {
    const shaderRegistry = new ShaderRegistry({ manifestUrl: undefined });
    shaderRegistry.registerProjectSourceModules({
      'test::static_custom': `
#define_import_path test::static_custom
#import forgeax_material::parameters::{material}
#import forgeax_material::surface_v1::{SurfaceData, SurfaceInput}
fn evaluate_surface(input: SurfaceInput) -> SurfaceData {
  return surfaceEmissionOnly(input, material.tint.rgb);
}`,
      'test::animated_custom': `
#define_import_path test::animated_custom
#import forgeax_material::parameters::{material}
#import forgeax_material::surface_v1::{SurfaceData, SurfaceInput}
fn evaluate_surface(input: SurfaceInput) -> SurfaceData {
  return surfaceEmissionOnly(input, material.tint.rgb * sin(input.frameTime));
}`,
    });
    const assets = new AssetRegistry();
    const world = new World({ assets });
    const box = assets.create(createBoxGeometry(1, 1, 1).unwrap()).unwrap();
    const staticMatAsset = Materials.standard({
      surfaceModule: 'test::static_custom',
      parameters: [{ name: 'tint', type: 'color' }],
      values: { tint: [1, 0.2, 0.3, 1] },
    });
    const animMatAsset = Materials.standard({
      surfaceModule: 'test::animated_custom',
      parameters: [{ name: 'tint', type: 'color' }],
      values: { tint: [0.2, 0.8, 1, 1] },
    });
    const stripStaticSwitches = (mat: ReturnType<typeof Materials.standard>) => {
      const { staticSwitches: _switches, ...rest } = mat as unknown as Record<string, unknown>;
      return rest as never;
    };
    const staticMat = assets.create(stripStaticSwitches(staticMatAsset)).unwrap();
    const animMat = assets.create(stripStaticSwitches(animMatAsset)).unwrap();

    world.spawn(
      { component: Transform, data: {} },
      { component: MeshFilter, data: { assetHandle: box } },
      { component: MeshRenderer, data: { materials: [staticMat] } },
    );
    world.spawn(
      { component: Transform, data: {} },
      { component: MeshFilter, data: { assetHandle: box } },
      { component: MeshRenderer, data: { materials: [animMat] } },
    );

    const { renderer, ensureMaterialInputs } = createMockSceneRenderer();
    const ecsSource = EcsSceneSource.create(renderer).unwrap();
    ecsSource.setFallbackShaderRegistry(shaderRegistry);

    const snapshotSpy = vi.spyOn(AssetRegistry.prototype, 'snapshot');
    try {
      ecsSource.sync(world, { elapsedSeconds: 1.0 }).unwrap();
      snapshotSpy.mockClear();
      ensureMaterialInputs.length = 0;

      // Steady frame with advancing elapsedSeconds: ZERO registry snapshots, ONLY animMat updated with new frameTime!
      ecsSource.sync(world, { elapsedSeconds: 2.5 }).unwrap();
      expect(snapshotSpy).toHaveBeenCalledTimes(0);
      expect(ensureMaterialInputs).toHaveLength(1);
      expect(ensureMaterialInputs[0]?.key).toBe(Number(animMat));
      const extra = ensureMaterialInputs[0]?.extraParams;
      expect(extra).toBeDefined();
      expect(extra?.[extra.length - 4]).toBeCloseTo(2.5);
    } finally {
      snapshotSpy.mockRestore();
      ecsSource.dispose();
      assets.dispose();
    }
  });

  it('P1: updates Instances in-place without synthetic ID churn and skips object rebind on in-place material uniform edits', () => {
    const assets = new AssetRegistry();
    const world = new World({ assets });
    const box = assets.create(createBoxGeometry(1, 1, 1).unwrap()).unwrap();
    const matA = assets
      .create(Materials.standard({ baseColor: [0.8, 0.2, 0.2, 1], roughness: 0.4 }))
      .unwrap();
    const matB = assets
      .create(Materials.standard({ baseColor: [0.2, 0.8, 0.2, 1], roughness: 0.4 }))
      .unwrap();

    const makeMatrices = (offsetX: number, count: number) => {
      const out = new Float32Array(count * 16);
      for (let i = 0; i < count; i++) {
        const b = i * 16;
        out[b] = 1;
        out[b + 5] = 1;
        out[b + 10] = 1;
        out[b + 15] = 1;
        out[b + 12] = offsetX + i * 2;
      }
      return out;
    };

    const instEntity = world
      .spawn(
        { component: Transform, data: {} },
        { component: MeshFilter, data: { assetHandle: box } },
        { component: MeshRenderer, data: { materials: [matA] } },
        { component: Instances, data: { transforms: makeMatrices(0, 4) } },
      )
      .unwrap();

    const { renderer, syncCalls } = createMockSceneRenderer();
    const ecsSource = EcsSceneSource.create(renderer).unwrap();

    // Frame 1: initial full scan upserts 4 synthetic instance objects.
    ecsSource.sync(world).unwrap();
    expect(syncCalls[0]?.upserts).toBe(4);
    expect(syncCalls[0]?.removed).toBe(0);
    const initialIds = syncCalls[0]?.upsertEntityIds ?? [];
    expect(initialIds).toHaveLength(4);

    // Frame 2: animate Instances transforms with same instanceCount -> IN-PLACE dirty transform update!
    world.set(instEntity, Instances, { transforms: makeMatrices(10, 4) }).unwrap();
    ecsSource.sync(world).unwrap();
    expect(syncCalls[1]?.upserts).toBe(0);
    expect(syncCalls[1]?.removed).toBe(0);
    expect(syncCalls[1]?.dirtyCount).toBe(4);
    expect(syncCalls[1]?.dirtyIds).toEqual(initialIds);
    expect(syncCalls[1]?.dirtyMatrices[12]).toBeCloseTo(10);
    expect(syncCalls[1]?.dirtyMatrices[16 + 12]).toBeCloseTo(12);

    // Frame 3: in-place material uniform edit (baseColor) -> ZERO upserts / ZERO removals!
    assets
      .replace(matA, Materials.standard({ baseColor: [0.1, 0.4, 0.9, 1], roughness: 0.4 }))
      .unwrap();
    ecsSource.sync(world).unwrap();
    expect(syncCalls[2]?.upserts).toBe(0);
    expect(syncCalls[2]?.removed).toBe(0);
    expect(syncCalls[2]?.dirtyCount).toBe(0);
    expect(ecsSource.lastSyncStats.dirtyMaterials).toBe(1);

    // Frame 4: structural material edit (opaque -> transparent changes MaterialId) -> rebinds!
    assets
      .replace(
        matA,
        Materials.standard({ baseColor: [0.1, 0.4, 0.9, 0.5], roughness: 0.4, transparent: true }),
      )
      .unwrap();
    ecsSource.sync(world).unwrap();
    expect(syncCalls[3]?.removed).toBe(4);
    expect(syncCalls[3]?.upserts).toBe(4);
    const reboundIds = syncCalls[3]?.upsertEntityIds ?? [];

    // Frame 5: changing instanceCount (4 -> 6) falls back to remove old + upsert new cleanly.
    world.set(instEntity, Instances, { transforms: makeMatrices(20, 6) }).unwrap();
    ecsSource.sync(world).unwrap();
    expect(syncCalls[4]?.removed).toBe(4);
    expect(syncCalls[4]?.upserts).toBe(6);
    expect(syncCalls[4]?.upsertEntityIds[0]).not.toBe(reboundIds[0]);

    // Frame 6: switching MeshRenderer material (matA -> matB) rebinds cleanly.
    world.set(instEntity, MeshRenderer, { materials: [matB] }).unwrap();
    ecsSource.sync(world).unwrap();
    expect(syncCalls[5]?.removed).toBe(6);
    expect(syncCalls[5]?.upserts).toBe(6);

    ecsSource.dispose();
    assets.dispose();
  });

  it('P1 regression: rebinds Instances and regular entities when structural material replacement occurs in the same frame as Instances/Transform edits', () => {
    const assets = new AssetRegistry();
    const world = new World({ assets });
    const box = assets.create(createBoxGeometry(1, 1, 1).unwrap()).unwrap();
    const matInst = assets
      .create(Materials.standard({ baseColor: [0.8, 0.2, 0.2, 1], roughness: 0.4 }))
      .unwrap();
    const matReg = assets
      .create(Materials.standard({ baseColor: [0.2, 0.2, 0.8, 1], roughness: 0.4 }))
      .unwrap();

    const makeMatrices = (offsetX: number, count: number) => {
      const out = new Float32Array(count * 16);
      for (let i = 0; i < count; i++) {
        const b = i * 16;
        out[b] = 1;
        out[b + 5] = 1;
        out[b + 10] = 1;
        out[b + 15] = 1;
        out[b + 12] = offsetX + i * 2;
      }
      return out;
    };

    const instEntity = world
      .spawn(
        { component: Transform, data: {} },
        { component: MeshFilter, data: { assetHandle: box } },
        { component: MeshRenderer, data: { materials: [matInst] } },
        { component: Instances, data: { transforms: makeMatrices(0, 3) } },
      )
      .unwrap();
    const regEntity = world
      .spawn(
        { component: Transform, data: { pos: new Float32Array([0, 0, 0]) } },
        { component: MeshFilter, data: { assetHandle: box } },
        { component: MeshRenderer, data: { materials: [matReg] } },
      )
      .unwrap();

    const { renderer, syncCalls } = createMockSceneRenderer();
    const ecsSource = EcsSceneSource.create(renderer).unwrap();

    // Frame 1: initial upload.
    ecsSource.sync(world).unwrap();
    expect(syncCalls[0]?.upserts).toBe(4);
    const frame1InstIds = (syncCalls[0]?.upsertEntityIds ?? []).slice(0, 3);

    // Frame 2: BOTH Instances.transforms updates AND matInst switches opaque -> transparent in the SAME frame.
    // Must force a full rebind (remove old 3 synthetic IDs + upsert 3 new synthetic IDs), NOT silently skip rebind!
    world.set(instEntity, Instances, { transforms: makeMatrices(5, 3) }).unwrap();
    assets
      .replace(
        matInst,
        Materials.standard({ baseColor: [0.8, 0.2, 0.2, 0.5], roughness: 0.4, transparent: true }),
      )
      .unwrap();
    // Simultaneously move regEntity AND switch matReg opaque -> transparent in the SAME frame.
    world.set(regEntity, Transform, { pos: new Float32Array([3, 0, 0]) }).unwrap();
    assets
      .replace(
        matReg,
        Materials.standard({ baseColor: [0.2, 0.2, 0.8, 0.5], roughness: 0.4, transparent: true }),
      )
      .unwrap();

    ecsSource.sync(world).unwrap();
    expect(syncCalls[1]?.removed).toBe(3);
    expect(syncCalls[1]?.upserts).toBe(4);
    const frame2InstIds = (syncCalls[1]?.upsertEntityIds ?? []).filter(
      (id) => !frame1InstIds.includes(id),
    );
    expect(frame2InstIds.length).toBeGreaterThanOrEqual(3);

    // Frame 3: Transform-only dirty on Instances entity + structural material change back to opaque in SAME frame.
    world.set(instEntity, Transform, { pos: new Float32Array([1, 2, 3]) }).unwrap();
    assets
      .replace(
        matInst,
        Materials.standard({ baseColor: [0.9, 0.4, 0.1, 1.0], roughness: 0.4, transparent: false }),
      )
      .unwrap();
    ecsSource.sync(world).unwrap();
    expect(syncCalls[2]?.removed).toBe(3);
    expect(syncCalls[2]?.upserts).toBe(3);

    ecsSource.dispose();
    assets.dispose();
  });

  it('P1 regression: rebinds entities when a tracked material transitions from light-function to surface material', () => {
    const assets = new AssetRegistry();
    const world = new World({ assets });
    const box = assets.create(createBoxGeometry(1, 1, 1).unwrap()).unwrap();
    const lightFnMat = Materials.lightFunction({ module: 'test::lf_demo' });
    const matHandle = assets.create(lightFnMat as never).unwrap();

    world.spawn(
      { component: Transform, data: {} },
      { component: MeshFilter, data: { assetHandle: box } },
      { component: MeshRenderer, data: { materials: [matHandle] } },
    );

    const { renderer, syncCalls } = createMockSceneRenderer();
    const ecsSource = EcsSceneSource.create(renderer).unwrap();

    // Frame 1: light-function material is rejected on MeshRenderer -> 0 upserts.
    ecsSource.sync(world).unwrap();
    expect(syncCalls[0]?.upserts).toBe(0);

    // Frame 2: replace light-function with valid surface material -> must emit the entity!
    assets.replace(matHandle, Materials.standard({ baseColor: [0.2, 0.8, 0.3, 1] })).unwrap();
    ecsSource.sync(world).unwrap();
    expect(syncCalls[1]?.upserts).toBe(1);

    ecsSource.dispose();
    assets.dispose();
  });

  it('P0 regression: EcsSubsystemsSync respects custom registry.snapshot overrides without revision bumps', () => {
    const assets = new AssetRegistry();
    const world = new World({ assets });
    const box = assets.create(createBoxGeometry(1, 1, 1).unwrap()).unwrap();
    const matHandle = assets.create(Materials.standard({ baseColor: [0.5, 0.5, 0.5, 1] })).unwrap();

    world.spawn({
      component: Camera,
      data: {
        ...perspective({ fov: Math.PI / 3, aspect: 1, near: 0.1, far: 100 }),
        transparency: TRANSPARENCY_SORTED,
      },
    });
    world.spawn(
      { component: Transform, data: {} },
      { component: MeshFilter, data: { assetHandle: box } },
      { component: MeshRenderer, data: { materials: [matHandle] } },
    );

    const stripStaticSwitches = (mat: ReturnType<typeof Materials.surface>) => {
      const { staticSwitches: _switches, ...rest } = mat as unknown as Record<string, unknown>;
      return rest as never;
    };
    let liveMat: unknown = Materials.standard({ baseColor: [0.5, 0.5, 0.5, 1] });
    const origSnapshot = assets.snapshot.bind(assets);
    // Host overrides registry.snapshot directly on the instance without bumping revision().
    assets.snapshot = ((handle: Parameters<typeof assets.snapshot>[0]) => {
      if (Number(handle) === Number(matHandle)) {
        return ok({
          read: () => ok(liveMat),
          dispose: () => {},
        }) as ReturnType<typeof assets.snapshot>;
      }
      return origSnapshot(handle);
    }) as typeof assets.snapshot;

    const sync = new EcsSubsystemsSync();
    const host = createMockSubsystemsHost();
    const mockAssets = {
      createTexture: vi.fn(),
      destroyTexture: vi.fn(),
    } as unknown as KernelAssetApi & KernelOwnedAssetApi;

    sync.sync(world, mockAssets, host, makeFrameCtx());
    expect(sync.getStatus().subsurfaceActive).toBe(false);

    // Mutate liveMat returned by custom snapshot override without bumping revision().
    liveMat = stripStaticSwitches(
      Materials.surface({
        shadingModel: 'subsurface',
        baseColor: [1, 0.8, 0.7, 1],
        subsurfaceOpacity: 0.8,
      }),
    );
    sync.sync(world, mockAssets, host, makeFrameCtx());
    expect(sync.getStatus().subsurfaceActive).toBe(true);

    sync.dispose(mockAssets);
    assets.dispose();
  });
});
