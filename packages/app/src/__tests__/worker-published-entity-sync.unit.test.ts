import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import type { World } from '@forgeax/engine-ecs';
import { createPrimitiveMesh } from '@forgeax/engine-geometry';
import {
  AmbientOcclusion,
  Camera,
  type FrameReceipt,
  Instances,
  Layer,
  Materials,
  MeshRenderer,
  PointLight,
  RectAreaLight,
  type Renderer,
  type RenderWorldLease,
  ScreenSpaceReflection,
  ShadowParticipation,
  Skylight,
  SpotLight,
  Visibility,
  VisibilityStateValue,
} from '@forgeax/engine-render';
import { encodeRenderPublication, type RenderPublication } from '@forgeax/engine-render/internal';
import { GlobalTransform, Transform } from '@forgeax/engine-scene';
import { Skin } from '@forgeax/engine-skinning';
import { ok } from '@forgeax/engine-types';
import { describe, expect, it, vi } from 'vitest';
import { createKernelPublishedRendererAdapter } from '../execution/worker-published-kernel-bridge';

function createStubBaseRenderer() {
  let attachedWorld: World | undefined;
  const baseRenderer = {
    state: () => 'alive' as const,
    currentDeviceGeneration: () => 1,
    attach: vi.fn((world: World) => {
      attachedWorld = world;
      return ok({ world, dispose() {} } as unknown as RenderWorldLease);
    }),
    draw: vi.fn(() =>
      ok({
        frameId: 1,
        deviceGeneration: 1,
        presentation: 'ready',
        completed: Promise.resolve(ok(undefined)),
      } as unknown as FrameReceipt),
    ),
    inspect: vi.fn(() => ({
      renderArchitecture: 'kernel',
      frame: { frameId: 1, deviceGeneration: 1, width: 64, height: 64 },
      capabilities: { backendKind: 'webgpu', storageBuffer: true },
    })),
    dispose: vi.fn(async () => ok(undefined)),
  } as unknown as Renderer;
  return { baseRenderer, getWorld: () => attachedWorld };
}

function makePacket(overrides: Partial<RenderPublication>): RenderPublication {
  return {
    source: 'entity-sync-test',
    epoch: 1,
    revision: 1,
    base: 0,
    baseline: true,
    time: {
      delta: 1 / 60,
      elapsed: 1 / 60,
      maxDeltaSeconds: 0.1,
      unscaledDelta: 1 / 60,
      unscaledElapsed: 1 / 60,
      scale: 1,
    },
    sampleTimeSeconds: 1 / 60,
    temporalReset: false,
    transparentSort: { mode: 0, yzAlpha: 0 } as never,
    metadata: {
      cameras: [
        {
          projection: 'perspective',
          fov: 60,
          aspect: 1,
          near: 0.1,
          far: 100,
          position: [0, 2, 5],
          viewProj: new Float32Array(16),
          clearColor: [0, 0, 0, 1],
          ambientOcclusion: { enabled: true, radius: 0.5, intensity: 1.5 },
          screenSpaceReflection: { maxDistance: 24, thickness: 0.08, maxRoughness: 0.5 },
        },
      ],
      auxiliaryCameras: [],
      cubeCameras: [],
      lights: { directional: undefined, point: [], spot: [] },
      environment: undefined,
      environmentReady: true,
      skylight: undefined,
      skylightCount: 0,
      skybox: undefined,
      skyboxCount: 0,
      fog: undefined,
      frustumStats: { culled: 0, total: 1 },
      visibilityStats: { explicitlyHidden: 0 },
    } as never,
    materials: [],
    retiredMaterials: [],
    templates: [],
    videoFrames: [],
    targets: [],
    targetSources: [],
    features: [],
    programs: [],
    upserts: new Uint32Array(0),
    removed: new Uint32Array(0),
    retiredJoints: new Uint32Array(0),
    transformEntities: new Uint32Array(0),
    transforms: new Float32Array(0),
    assets: [],
    assetPatches: [],
    retiredAssets: [],
    ...overrides,
  };
}

describe('worker-published-kernel-bridge full entity & material sync', () => {
  it('mirrors Instances, Skin joints, custom surfaceModule MaterialAssets, visibility, and camera effects', async () => {
    const assets = new AssetRegistry();
    const { baseRenderer, getWorld } = createStubBaseRenderer();
    const identity = { source: 'entity-sync-test', epoch: 1 };
    const { renderer } = createKernelPublishedRendererAdapter({ baseRenderer, assets, identity });

    const box = createPrimitiveMesh('cube').unwrap();
    const customMat = Materials.standard({
      surfaceModule: 'test::custom_surface',
      parameters: [
        { name: 'biomeMode', type: 'f32' },
        { name: 'audioDrive', type: 'vec4' },
      ],
      values: { biomeMode: 1, audioDrive: [0.25, 0.5, 0.75, 1] },
    });
    const skeleton = {
      kind: 'skeleton' as const,
      jointCount: 2,
      jointNames: ['root', 'arm'],
      parents: new Int32Array([-1, 0]),
      inverseBindMatrices: new Float32Array([
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1,
        0, 1,
      ]),
    };

    const instTransforms = new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 3, 0, 0,
      1,
    ]);
    const joint0Mat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const joint1Mat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 2, 0, 1]);
    const identityMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

    const frame1 = makePacket({
      revision: 1,
      base: 0,
      baseline: true,
      assets: [
        // Deliberately use source handle 1 so scalar `biomeMode: 1` verifies no false handle remapping!
        { handle: 1, revision: 1, value: box as never },
        { handle: 2, revision: 1, value: skeleton as never },
        { handle: 3, revision: 1, value: customMat as never },
      ],
      materials: [
        {
          id: 10,
          value: {
            materialHandle: 3,
            baseColor: [1, 1, 1],
            metallic: 0,
            roughness: 0.5,
            passes: [],
          } as never,
        },
      ],
      templates: [
        {
          snapshot: {
            assetHandle: 1,
            material: 10,
            materials: [10],
            authorVisible: true,
            shadowCaster: false,
            layer: 4,
            instances: {
              transforms: instTransforms,
              instanceCount: 2,
              cacheKey: 101,
              archVersion: 1,
            },
          } as never,
          dispatch: [],
        },
        {
          snapshot: {
            assetHandle: 1,
            material: 10,
            materials: [10],
            authorVisible: true,
            skinBinding: { skeleton: 2, joints: [901, 902] },
          } as never,
          dispatch: [],
        },
      ],
      upserts: new Uint32Array([101, 0, 102, 1]),
      transformEntities: new Uint32Array([101, 102, 901, 902]),
      transforms: new Float32Array([...identityMat, ...identityMat, ...joint0Mat, ...joint1Mat]),
    });

    expect(
      renderer.draw({ publication: encodeRenderPublication(frame1), displayFrameId: 1 }).ok,
    ).toBe(true);

    const world = getWorld();
    expect(world).toBeDefined();
    if (world === undefined) return;

    // 1. Instances + ShadowParticipation + Layer mirrored cleanly.
    const instRows = [
      ...world.query({ read: [Instances, ShadowParticipation, Layer, MeshRenderer] }).unwrap(),
    ];
    expect(instRows).toHaveLength(1);
    const instRow = instRows[0];
    if (instRow === undefined) return;
    expect(Array.from(instRow.get(Instances).transforms)).toEqual(Array.from(instTransforms));
    expect(instRow.get(ShadowParticipation).cast).toBe(false);
    expect(instRow.get(Layer).value).toBe(4);

    // 2. Full custom MaterialAsset preserved AND scalar `biomeMode: 1` NOT corrupted into asset handle!
    const matHandle = instRow.get(MeshRenderer).materials[0];
    expect(matHandle).toBeDefined();
    if (matHandle === undefined) return;
    const mirroredMat = assets.read(matHandle as never).unwrap() as {
      readonly passes?: readonly {
        readonly program?: { readonly moduleSlots?: { readonly surface?: string } };
      }[];
      readonly values?: Record<string, unknown>;
    };
    expect(mirroredMat.passes?.[0]?.program?.moduleSlots?.surface).toBe('test::custom_surface');
    expect(mirroredMat.values?.biomeMode).toBe(1);
    expect(mirroredMat.values?.audioDrive).toEqual([0.25, 0.5, 0.75, 1]);

    // 3. Skin + mirrored joint entities + frame-1 joint transforms mirrored cleanly.
    const skinRows = [...world.query({ read: [Skin] }).unwrap()];
    expect(skinRows).toHaveLength(1);
    const skinRow = skinRows[0];
    if (skinRow === undefined) return;
    const mirroredSkin = skinRow.get(Skin);
    expect(mirroredSkin.joints).toHaveLength(2);
    const j1World = world.get(mirroredSkin.joints[1] as never, GlobalTransform).unwrap().world;
    expect(j1World[13]).toBeCloseTo(2);

    // 4. Camera AmbientOcclusion & ScreenSpaceReflection mirrored cleanly.
    const camRows = [
      ...world.query({ read: [Camera, AmbientOcclusion, ScreenSpaceReflection] }).unwrap(),
    ];
    expect(camRows).toHaveLength(1);
    const camRow = camRows[0];
    if (camRow === undefined) return;
    expect(camRow.get(AmbientOcclusion).radius).toBeCloseTo(0.5);
    expect(camRow.get(ScreenSpaceReflection).maxDistance).toBeCloseTo(24);

    // Frame 2: hide instanced entity, move joint 902, live-replace customMat values via packet.assets.
    const movedJoint1 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 5, 0, 1]);
    const updatedMat = Materials.standard({
      surfaceModule: 'test::custom_surface',
      parameters: [
        { name: 'biomeMode', type: 'f32' },
        { name: 'audioDrive', type: 'vec4' },
      ],
      values: { biomeMode: 2, audioDrive: [0.9, 0.8, 0.7, 1] },
    });
    const frame2 = makePacket({
      revision: 2,
      base: 1,
      baseline: false,
      assets: [{ handle: 3, revision: 2, value: updatedMat as never }],
      templates: [
        {
          snapshot: {
            assetHandle: 1,
            material: 10,
            materials: [10],
            authorVisible: false,
          } as never,
          dispatch: [],
        },
      ],
      upserts: new Uint32Array([101, 0]),
      transformEntities: new Uint32Array([902]),
      transforms: movedJoint1,
      retiredJoints: new Uint32Array([901]),
    });

    expect(
      renderer.draw({ publication: encodeRenderPublication(frame2), displayFrameId: 2 }).ok,
    ).toBe(true);

    // Visibility updated + Instances removed when cleared.
    expect(world.get(instRow.entity, Visibility).unwrap().state).toBe(VisibilityStateValue.hidden);
    expect(world.hasComponent(instRow.entity, Instances)).toBe(false);
    // Live material edit propagated in place without needing packet.materials re-emission.
    const updatedMirroredMat = assets.read(matHandle as never).unwrap() as {
      readonly values?: Record<string, unknown>;
    };
    expect(updatedMirroredMat.values?.biomeMode).toBe(2);
    expect(updatedMirroredMat.values?.audioDrive).toEqual([0.9, 0.8, 0.7, 1]);
    // Joint 902 moved to y=5; retired joint 901 despawned.
    const j1World2 = world.get(mirroredSkin.joints[1] as never, GlobalTransform).unwrap().world;
    expect(j1World2[13]).toBeCloseTo(5);
    expect(world.hasComponent(mirroredSkin.joints[0] as never, GlobalTransform)).toBe(false);

    await renderer.dispose();
    assets.dispose();
  });

  it('registers material-template project WGSL, applies assetPatches, unscales punctual light radiance, and forwards elapsed time', async () => {
    const assets = new AssetRegistry();
    const { baseRenderer, getWorld } = createStubBaseRenderer();
    const identity = { source: 'entity-sync-test', epoch: 1 };
    const { renderer } = createKernelPublishedRendererAdapter({ baseRenderer, assets, identity });

    const box = createPrimitiveMesh('cube').unwrap();
    const customMat = Materials.standard({
      surfaceModule: 'game::lava_surface',
      parameters: [{ name: 'heat', type: 'f32' }],
      values: { heat: 0.25 },
    });
    const projectWgsl =
      '#define_import_path game::lava_surface\nfn evaluate_surface(input: SurfaceInput) -> SurfaceData { return surfaceEmissionOnly(input, vec3<f32>(material.heat)); }';

    const frame1 = makePacket({
      revision: 1,
      base: 0,
      baseline: true,
      time: {
        delta: 1 / 60,
        elapsed: 3.5,
        maxDeltaSeconds: 0.1,
        unscaledDelta: 1 / 60,
        unscaledElapsed: 3.5,
        scale: 1,
      },
      sampleTimeSeconds: 999.0,
      metadata: {
        cameras: [
          {
            projection: 'perspective',
            fov: 60,
            aspect: 1,
            near: 0.1,
            far: 100,
            position: [0, 2, 5],
            viewProj: new Float32Array(16),
            clearColor: [0, 0, 0, 1],
            cullMask: 0x0f,
            output: {
              exposure: { mode: 'manual' },
              temperature: 5200,
              tint: 0.12,
              colorLut: 0,
              colorLutStrength: 0,
            },
          },
        ],
        auxiliaryCameras: [],
        cubeCameras: [],
        lights: {
          directional: undefined,
          point: [
            {
              kind: 'point',
              position: [1, 2, 3],
              // Pre-multiplied radiance (color [1, 0.5, 0.25] * intensity 20)
              color: [20, 10, 5],
              intensity: 20,
              invRangeSquared: 0.01,
              decay: 2,
            },
          ],
          spot: [
            {
              kind: 'spot',
              position: [0, 4, 0],
              direction: [0, -1, 0],
              // Pre-multiplied radiance (color [0.5, 1, 0.5] * intensity 10)
              color: [5, 10, 5],
              intensity: 10,
              invRangeSquared: 0.01,
              cosInner: 0.9,
              cosOuter: 0.8,
              castShadow: false,
              lightViewProj: undefined,
              shadowAtlasTile: 0,
            },
          ],
          rect: [
            {
              kind: 'rect-area',
              position: [0, 3, -2],
              axisX: [1, 0, 0],
              axisY: [0, 1, 0],
              halfWidth: 1,
              halfHeight: 0.5,
              // Pre-multiplied radiance (color [1, 0.25, 0.5] * intensity 8)
              color: [8, 2, 4],
              intensity: 8,
              invRangeSquared: 0.01,
            },
          ],
        },
        environment: undefined,
        environmentReady: true,
        skylight: {
          equirectHandle: 0,
          rotation: [0, 0, 0, 1],
          entityHandle: 1,
          color: [0.4, 0.5, 0.6],
          groundColor: [0.2, 0.15, 0.1],
          ambientIrradiance: [0.05, 0.06, 0.07],
          intensity: 0.8,
        },
        skylightCount: 1,
        skybox: undefined,
        skyboxCount: 0,
        fog: undefined,
        frustumStats: { culled: 0, total: 1 },
        visibilityStats: { explicitlyHidden: 0 },
      } as never,
      assets: [
        { handle: 1, revision: 1, value: box as never },
        {
          handle: 3,
          revision: 1,
          value: customMat as never,
          materialProjection: {
            materialGuid: '00000000-0000-0000-0000-000000000001',
            publicationGeneration: 1,
            specializationKey: 'spec-1',
            artifactHash: 'sha256:0',
            passes: [],
            runtimeValues: {},
            staticSelection: [],
            sourceTemplate: {
              publication: { schemaVersion: 'material-template/1' },
              sources: { engine: {}, project: { 'game::lava_surface': projectWgsl } },
            },
          } as never,
        },
      ],
      materials: [
        {
          id: 10,
          value: { materialHandle: 3, baseColor: [1, 1, 1], metallic: 0, roughness: 0.5 } as never,
        },
      ],
      templates: [
        {
          snapshot: { assetHandle: 1, material: 10, materials: [10], authorVisible: true } as never,
          dispatch: [],
        },
      ],
      upserts: new Uint32Array([201, 0]),
      transformEntities: new Uint32Array([201]),
      transforms: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    });

    expect(
      renderer.draw({ publication: encodeRenderPublication(frame1), displayFrameId: 1 }).ok,
    ).toBe(true);
    expect(assets.shaderRegistry.projectSourceModule('game::lava_surface')).toBe(projectWgsl);
    expect(baseRenderer.draw).toHaveBeenLastCalledWith(
      expect.objectContaining({ sampleTimeSeconds: 3.5 }),
    );

    const world = getWorld();
    expect(world).toBeDefined();
    if (world === undefined) return;

    // Punctual lights unscaled cleanly so intensity is not squared.
    const point = [...world.query({ read: [PointLight] }).unwrap()][0]?.get(PointLight);
    expect(point?.intensity).toBe(20);
    expect(Array.from(point?.color ?? [])).toEqual([1, 0.5, 0.25]);

    const spot = [...world.query({ read: [SpotLight] }).unwrap()][0]?.get(SpotLight);
    expect(spot?.intensity).toBe(10);
    expect(Array.from(spot?.color ?? [])).toEqual([0.5, 1, 0.5]);

    const rect = [...world.query({ read: [RectAreaLight] }).unwrap()][0]?.get(RectAreaLight);
    expect(rect?.intensity).toBe(8);
    expect(Array.from(rect?.color ?? [])).toEqual([1, 0.25, 0.5]);

    // Skylight groundColor & ambientIrradiance + Camera temperature/tint/cullMask mirrored.
    const sky = [...world.query({ read: [Skylight] }).unwrap()][0]?.get(Skylight);
    expect(Array.from(sky?.groundColor ?? []).map((v) => Number(v.toFixed(2)))).toEqual([
      0.2, 0.15, 0.1,
    ]);
    expect(Array.from(sky?.ambientIrradiance ?? []).map((v) => Number(v.toFixed(2)))).toEqual([
      0.05, 0.06, 0.07,
    ]);
    const cam = [...world.query({ read: [Camera] }).unwrap()][0]?.get(Camera);
    expect(cam?.temperature).toBe(5200);
    expect(cam?.tint).toBeCloseTo(0.12);
    expect(cam?.cullMask).toBe(0x0f);

    // Frame 2: incremental assetPatch updates material values in place.
    const matHandle = [...world.query({ read: [MeshRenderer] }).unwrap()][0]?.get(MeshRenderer)
      .materials[0];
    expect(matHandle).toBeDefined();
    if (matHandle === undefined) return;

    const frame2 = makePacket({
      revision: 2,
      base: 1,
      baseline: false,
      assetPatches: [
        {
          handle: 3,
          base: 1,
          revision: 2,
          fields: { values: { heat: 1.75 } },
          removed: [],
          ranges: [],
        },
      ],
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame2), displayFrameId: 2 }).ok,
    ).toBe(true);

    const patched = assets.read(matHandle as never).unwrap() as {
      readonly values?: Record<string, unknown>;
    };
    expect(patched.values?.heat).toBe(1.75);

    await renderer.dispose();
    assets.dispose();
  });

  it('deduplicates assets.replace to 1x per patched material and updates GlobalTransform directly without decomposeWorldMat4', async () => {
    const assets = new AssetRegistry();
    const { baseRenderer, getWorld } = createStubBaseRenderer();
    const identity = { source: 'entity-sync-test', epoch: 1 };
    const { renderer } = createKernelPublishedRendererAdapter({ baseRenderer, assets, identity });

    const box = createPrimitiveMesh('cube').unwrap();
    const mat = Materials.standard({
      baseColor: [1, 0.2, 0.2, 1],
      roughness: 0.4,
    });
    const movedMat4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 7, 3, -2, 1]);
    const identityMat4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

    const frame1 = makePacket({
      revision: 1,
      base: 0,
      baseline: true,
      assets: [
        { handle: 1, revision: 1, value: box as never },
        { handle: 2, revision: 1, value: mat as never },
      ],
      materials: [
        {
          id: 10,
          value: {
            materialHandle: 2,
            baseColor: [1, 0.2, 0.2],
            metallic: 0,
            roughness: 0.4,
          } as never,
        },
      ],
      templates: [
        {
          snapshot: { assetHandle: 1, material: 10, materials: [10], authorVisible: true } as never,
          dispatch: [],
        },
      ],
      upserts: new Uint32Array([301, 0]),
      transformEntities: new Uint32Array([301]),
      transforms: movedMat4,
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame1), displayFrameId: 1 }).ok,
    ).toBe(true);

    const world = getWorld();
    expect(world).toBeDefined();
    if (world === undefined) return;
    const entity = [...world.query({ read: [MeshRenderer] }).unwrap()][0]?.entity;
    expect(entity).toBeDefined();
    if (entity === undefined) return;
    const matHandle = world.get(entity, MeshRenderer).unwrap().materials[0];
    expect(matHandle).toBeDefined();
    if (matHandle === undefined) return;
    expect(world.get(entity, GlobalTransform).unwrap().world[12]).toBeCloseTo(7);

    // Frame 2: patch material in BOTH packet.assetPatches AND packet.materials -> ONLY 1 assets.replace() call!
    const replaceSpy = vi.spyOn(assets, 'replace');
    const frame2 = makePacket({
      revision: 2,
      base: 1,
      baseline: false,
      assetPatches: [
        {
          handle: 2,
          base: 1,
          revision: 2,
          fields: { values: { baseColor: [0.1, 0.9, 0.2, 1] } },
          removed: [],
          ranges: [],
        },
      ],
      materials: [
        {
          id: 10,
          value: {
            materialHandle: 2,
            baseColor: [0.1, 0.9, 0.2],
            metallic: 0,
            roughness: 0.4,
          } as never,
        },
      ],
      transformEntities: new Uint32Array([301]),
      transforms: identityMat4,
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame2), displayFrameId: 2 }).ok,
    ).toBe(true);

    expect(replaceSpy).toHaveBeenCalledTimes(1);
    const updated = assets.read(matHandle as never).unwrap() as {
      readonly values?: { readonly baseColor?: readonly number[] };
    };
    expect(updated.values?.baseColor).toEqual([0.1, 0.9, 0.2, 1]);
    // Moving back from non-identity (7,3,-2) to identity (0,0,0) reflects cleanly on GlobalTransform!
    expect(world.get(entity, GlobalTransform).unwrap().world[12]).toBeCloseTo(0);

    await renderer.dispose();
    assets.dispose();
  });

  it('rebinds mirrored entity MeshRenderer when an aliased published material transitions to dedicated or another source handle', async () => {
    const assets = new AssetRegistry();
    const { baseRenderer, getWorld } = createStubBaseRenderer();
    const identity = { source: 'entity-sync-test', epoch: 1 };
    const { renderer } = createKernelPublishedRendererAdapter({ baseRenderer, assets, identity });

    const box = createPrimitiveMesh('cube').unwrap();
    const mat1 = Materials.standard({ baseColor: [1, 0, 0, 1], roughness: 0.4 });
    const mat2 = Materials.standard({ baseColor: [0, 0, 1, 1], roughness: 0.2 });

    // Frame 1: M10 and M11 BOTH alias source handle 2; E1 uses M10, E2 uses M11.
    const frame1 = makePacket({
      revision: 1,
      base: 0,
      baseline: true,
      assets: [
        { handle: 1, revision: 1, value: box as never },
        { handle: 2, revision: 1, value: mat1 as never },
        { handle: 3, revision: 1, value: mat2 as never },
      ],
      materials: [
        {
          id: 10,
          value: { materialHandle: 2, baseColor: [1, 0, 0], metallic: 0, roughness: 0.4 } as never,
        },
        {
          id: 11,
          value: { materialHandle: 2, baseColor: [1, 0, 0], metallic: 0, roughness: 0.4 } as never,
        },
      ],
      templates: [
        {
          snapshot: { assetHandle: 1, material: 10, materials: [10], authorVisible: true } as never,
          dispatch: [],
        },
        {
          snapshot: { assetHandle: 1, material: 11, materials: [11], authorVisible: true } as never,
          dispatch: [],
        },
      ],
      upserts: new Uint32Array([401, 0, 402, 1]),
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame1), displayFrameId: 1 }).ok,
    ).toBe(true);

    const world = getWorld();
    expect(world).toBeDefined();
    if (world === undefined) return;
    const entityHandles: number[] = [];
    world
      .query({ read: [MeshRenderer] })
      .unwrap()
      .forEach((row) => {
        entityHandles.push(row.entity);
      });
    expect(entityHandles).toHaveLength(2);
    const e1 = entityHandles[0];
    const e2 = entityHandles[1];
    expect(e1).toBeDefined();
    expect(e2).toBeDefined();
    if (e1 === undefined || e2 === undefined) return;
    expect(e1).not.toBe(e2);
    const initialSharedHandle = world.get(e1 as never, MeshRenderer).unwrap().materials[0];
    expect(world.get(e2 as never, MeshRenderer).unwrap().materials[0]).toBe(initialSharedHandle);

    // Frame 2: M10 switches to source handle 3 WITHOUT re-upserting E1, while M11 stays on handle 2.
    const frame2 = makePacket({
      revision: 2,
      base: 1,
      baseline: false,
      materials: [
        {
          id: 10,
          value: { materialHandle: 3, baseColor: [0, 0, 1], metallic: 0, roughness: 0.2 } as never,
        },
      ],
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame2), displayFrameId: 2 }).ok,
    ).toBe(true);

    const e1HandleAfterSwitch = world.get(e1 as never, MeshRenderer).unwrap().materials[0];
    const e2HandleAfterSwitch = world.get(e2 as never, MeshRenderer).unwrap().materials[0];
    expect(e1HandleAfterSwitch).not.toBe(initialSharedHandle);
    expect(e2HandleAfterSwitch).toBe(initialSharedHandle);
    const e1MatAfterSwitch = assets.read(e1HandleAfterSwitch as never).unwrap() as {
      readonly values?: { readonly baseColor?: readonly number[] };
    };
    expect(e1MatAfterSwitch.values?.baseColor).toEqual([0, 0, 1, 1]);

    // Frame 3: Retire source handle 2 AND update M11 to fallback snapshot (aliased -> dedicated) WITHOUT re-upserting E2!
    const frame3 = makePacket({
      revision: 3,
      base: 2,
      baseline: false,
      retiredAssets: [2],
      materials: [
        {
          id: 11,
          value: { baseColor: [0.2, 0.9, 0.4], metallic: 0.1, roughness: 0.6 } as never,
        },
      ],
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame3), displayFrameId: 3 }).ok,
    ).toBe(true);

    const e2HandleAfterRetire = world.get(e2 as never, MeshRenderer).unwrap().materials[0];
    expect(e2HandleAfterRetire).not.toBe(initialSharedHandle);
    const e2Read = assets.read(e2HandleAfterRetire as never);
    expect(e2Read.ok).toBe(true);
    if (e2Read.ok) {
      const matVal = e2Read.value as {
        readonly values?: { readonly baseColor?: readonly number[] };
      };
      expect(matVal.values?.baseColor).toEqual([0.2, 0.9, 0.4, 1]);
    }

    // Frame 4: Unmapped emissive texture forces dedicated copy on M10; subsequent source assetPatch
    // on handle 3 must propagate baseColor while preserving emissive: [0, 0, 0] suppression!
    const frame4 = makePacket({
      revision: 4,
      base: 3,
      baseline: false,
      materials: [
        {
          id: 10,
          value: {
            materialHandle: 3,
            baseColor: [0, 0, 1],
            emissive: [1, 0.5, 0.2],
            emissiveTexture: 9999,
            metallic: 0,
            roughness: 0.2,
          } as never,
        },
      ],
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame4), displayFrameId: 4 }).ok,
    ).toBe(true);
    const e1DedicatedHandle = world.get(e1 as never, MeshRenderer).unwrap().materials[0];
    expect(e1DedicatedHandle).not.toBe(e1HandleAfterSwitch);

    const frame5 = makePacket({
      revision: 5,
      base: 4,
      baseline: false,
      assetPatches: [
        {
          handle: 3,
          base: 1,
          revision: 2,
          fields: { values: { baseColor: [0.3, 0.7, 0.9, 1], emissive: [1, 0.8, 0.4] } },
          removed: [],
          ranges: [],
        },
      ],
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame5), displayFrameId: 5 }).ok,
    ).toBe(true);
    const e1PatchedMat = assets.read(e1DedicatedHandle as never).unwrap() as {
      readonly values?: {
        readonly baseColor?: readonly number[];
        readonly emissive?: readonly number[];
      };
    };
    expect(e1PatchedMat.values?.baseColor).toEqual([0.3, 0.7, 0.9, 1]);
    expect(e1PatchedMat.values?.emissive).toEqual([0, 0, 0]);

    await renderer.dispose();
    assets.dispose();
  });

  it('keeps camera GlobalTransform authoritative when cam.world is undefined and when transitioning to identity', async () => {
    const assets = new AssetRegistry();
    const { baseRenderer, getWorld } = createStubBaseRenderer();
    const identity = { source: 'entity-sync-test', epoch: 1 };
    const { renderer } = createKernelPublishedRendererAdapter({ baseRenderer, assets, identity });

    // Frame 1: cam.world is undefined, position is [4, 5, 6].
    const frame1 = makePacket({
      revision: 1,
      base: 0,
      baseline: true,
      metadata: {
        ...makePacket({}).metadata,
        cameras: [
          {
            projection: 'perspective',
            fov: 60,
            aspect: 1,
            near: 0.1,
            far: 100,
            position: [4, 5, 6],
            viewProj: new Float32Array(16),
            clearColor: [0, 0, 0, 1],
          },
        ],
      } as never,
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame1), displayFrameId: 1 }).ok,
    ).toBe(true);

    const world = getWorld();
    expect(world).toBeDefined();
    if (world === undefined) return;
    const camEntity = [...world.query({ read: [Camera] }).unwrap()][0]?.entity;
    expect(camEntity).toBeDefined();
    if (camEntity === undefined) return;
    const gt1 = world.get(camEntity, GlobalTransform).unwrap().world;
    expect(gt1[12]).toBeCloseTo(4);
    expect(gt1[13]).toBeCloseTo(5);
    expect(gt1[14]).toBeCloseTo(6);

    // Frame 2: cam.world becomes IDENTITY_MAT4 (camera at origin). Transform must NOT leak stale [4,5,6]!
    const identityMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const frame2 = makePacket({
      revision: 2,
      base: 1,
      baseline: false,
      metadata: {
        ...makePacket({}).metadata,
        cameras: [
          {
            projection: 'perspective',
            fov: 60,
            aspect: 1,
            near: 0.1,
            far: 100,
            position: [0, 0, 0],
            world: identityMat,
            viewProj: new Float32Array(16),
            clearColor: [0, 0, 0, 1],
          },
        ],
      } as never,
    });
    expect(
      renderer.draw({ publication: encodeRenderPublication(frame2), displayFrameId: 2 }).ok,
    ).toBe(true);

    const gt2 = world.get(camEntity, GlobalTransform).unwrap().world;
    const tr2 = world.get(camEntity, Transform).unwrap().pos;
    expect(gt2[12]).toBeCloseTo(0);
    expect(gt2[13]).toBeCloseTo(0);
    expect(gt2[14]).toBeCloseTo(0);
    expect(tr2[0]).toBeCloseTo(0);
    expect(tr2[1]).toBeCloseTo(0);
    expect(tr2[2]).toBeCloseTo(0);

    await renderer.dispose();
    assets.dispose();
  });
});
