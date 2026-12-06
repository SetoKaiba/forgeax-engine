import { World } from '@forgeax/engine-ecs';
import { createRenderReadLease } from '@forgeax/engine-ecs/projection';
import { Transform } from '@forgeax/engine-scene';
import { describe, expect, it } from 'vitest';
import { MeshChanges, ShadowMeshReads } from '../../device/mesh-changes';
import { MaterialResource } from '../../material-resource';
import { worldRenderResources } from '../../publication/resource-scope';
import { defaultMaterialSnapshot, type MaterialSnapshot } from '../../render-system-extract';
import { MaterialFrame } from '../../scene/material-dispatch';
import {
  ShadowMaterialContent,
  sameShadowMaterialFrames,
} from '../../scene/material-shadow-content';
import { MeshFrame } from '../../scene/mesh-frame';
import { type PersistentShadowCasterProjection, RenderScene } from '../../scene/render-scene';
import { viewDirectionalShadow, viewRenderScene } from '../../view-inspection';
import type { ViewLights } from '../../world/render-lights';
import { createRenderWorld } from '../../world/render-world';
import type { ViewSettlementOwner } from '../../world/view-settlement';
import { directionalShadowSourceChanged } from '../directional-cascade-cadence';
import {
  inspectDirectionalShadowCache,
  prepareDirectionalShadowCache,
} from '../directional-shadow-cache';
import type { RenderFrameState } from '../frame-snapshot';

function shadowReadingSnapshot(
  shaderId: string,
  materialHandle: number,
  alphaCutoff: number,
): MaterialSnapshot {
  return {
    ...defaultMaterialSnapshot(materialHandle),
    materialShaderId: shaderId,
    immutableValues: true,
    passes: [
      {
        name: 'shadow',
        program: { module: `${shaderId}:shadow` },
        renderState: { tags: { LightMode: 'ShadowCaster' } },
      },
    ],
    materialProgramInputs: {
      shadow: {
        entryPoints: [
          { stage: 'vertex', name: 'vs_main', bindings: [] },
          {
            stage: 'fragment',
            name: 'fs_main',
            bindings: [{ group: 1, binding: 0, fields: ['alphaCutoff'] }],
          },
        ],
      },
    },
    paramSnapshot: { alphaCutoff },
  };
}

function makeLights(staggerCascades = false): ViewLights {
  return {
    cascades: {
      cascadeCount: 2,
      lightViewProj: [new Float32Array(16), new Float32Array(16)],
      directionalShadowQuality: { kind: 'pcf', kernel: 3 },
    },
    directionalCsmConfig: {
      cascadeCount: 2,
      splitLambda: 0.5,
      cascadeBlend: 0.1,
      mapSize: 1024,
      shadowDistance: 90,
      shadowFilter: 0,
      shadowAngularRadius: 0,
      maxPenumbraTexels: 0,
      staggerCascades,
    },
  } as unknown as ViewLights;
}

function makeProjection(owner: object, materials: MaterialFrame): PersistentShadowCasterProjection {
  return {
    meshDraws: new RenderScene(),
    content: {
      owner,
      materials,
      meshes: new MeshFrame(),
      sceneRevision: 1,
      dispatchRevision: 1,
      subsurface: { source: 0, authorVisible: 0, admitted: 0 },
    },
    renderables: [],
    dispatch: [],
    worldBoundsOf: () => false,
  };
}

describe('directional shadow cache observed material filtering and inspection', () => {
  it('achieves 100% cache hit when a non-casting (cast: false) material updates via assets.update', () => {
    const world = new World();
    const lease = createRenderReadLease(world);
    const scope = worldRenderResources(world);
    const entity = world.spawn({ component: Transform, data: {} }).unwrap();
    const state = {
      compiledFrameGraph: { topologyKey: 'stable' },
      installedPipelineHandle: 1,
      directionalShadowCache: null,
    } as unknown as RenderFrameState;
    const owner = {};
    const changes = new MeshChanges();
    const reads = new ShadowMeshReads(changes);
    reads.add(changes.create());

    const caster = new MaterialResource(shadowReadingSnapshot('game::caster-pbr', 101, 0.5));
    const floor = new MaterialResource(shadowReadingSnapshot('game::floor-audio', 202, 0.25));
    let materials = new MaterialFrame(undefined).with(caster).with(floor);
    const captureCasterWitness = (frame: MaterialFrame): readonly ShadowMaterialContent[] => {
      const content = new ShadowMaterialContent(frame, 'whole-atlas');
      // Only castShadow: true materials are captured into ShadowMaterialContent.
      content.addFromFrame(caster, frame, scope, undefined, 0);
      return [content];
    };

    try {
      const firstWitness = captureCasterWitness(materials);
      const first = prepareDirectionalShadowCache(
        state,
        scope,
        lease,
        makeLights(false),
        1024,
        { reads, epoch: changes.epoch, change: 'quiet' },
        makeProjection(owner, materials),
        firstWitness,
      );
      expect(first.miss).toBe('first-publication');
      state.directionalShadowCache = first.next;
      expect(inspectDirectionalShadowCache(state)).toEqual({
        hits: 0,
        misses: 1,
        lastInvalidationDetail: {
          reason: 'first-publication',
          cause: 'first-publication',
        },
      });

      // Mutate both the non-casting floor material and an unrelated ECS transform so
      // `sameCasterContent` (not `sameWorldState`) must validate the cache hit.
      for (let frame = 1; frame <= 10; frame += 1) {
        const previousMaterials = materials;
        floor.adopt(shadowReadingSnapshot('game::floor-audio', 202, 0.25 + frame * 0.05));
        materials = materials.with(floor);
        expect(sameShadowMaterialFrames(previousMaterials, materials)).toBe(false);
        world.set(entity, Transform, { pos: [frame, 0, 0] }).unwrap();

        const nextWitness = captureCasterWitness(materials);
        const decision = prepareDirectionalShadowCache(
          state,
          scope,
          lease,
          makeLights(frame % 2 === 0),
          1024,
          { reads, epoch: changes.epoch, change: 'quiet' },
          makeProjection(owner, materials),
          nextWitness,
        );
        expect(decision.miss).toBeUndefined();
      }

      expect(inspectDirectionalShadowCache(state)).toEqual({
        hits: 10,
        misses: 1,
        lastInvalidationDetail: {
          reason: 'first-publication',
          cause: 'first-publication',
        },
      });

      // Updating an actual shadow-casting material invalidates and names the material.
      caster.adopt(shadowReadingSnapshot('game::caster-pbr', 101, 0.85));
      materials = materials.with(caster);
      const casterEdit = prepareDirectionalShadowCache(
        state,
        scope,
        lease,
        makeLights(false),
        1024,
        { reads, epoch: changes.epoch, change: 'quiet' },
        makeProjection(owner, materials),
        captureCasterWitness(materials),
      );
      expect(casterEdit.miss).toBe('content-changed');
      expect(inspectDirectionalShadowCache(state)).toEqual({
        hits: 10,
        misses: 2,
        lastInvalidationDetail: {
          reason: 'content-changed',
          cause: 'material',
          detail: 'game::caster-pbr#101',
        },
      });
    } finally {
      reads.release();
      changes.reset();
      lease.dispose();
    }
  });

  it('keeps directionalShadowSourceChanged false for non-caster edits and falls back when shadowMaterials is omitted', () => {
    const world = new World();
    const scope = worldRenderResources(world);
    const caster = new MaterialResource(shadowReadingSnapshot('game::caster', 11, 0.5));
    const floor = new MaterialResource(shadowReadingSnapshot('game::floor', 22, 0.1));
    const beforeFrame = new MaterialFrame(undefined).with(caster).with(floor);
    const beforeWitness = new ShadowMaterialContent(beforeFrame, 'whole-atlas');
    beforeWitness.addFromFrame(caster, beforeFrame, scope, undefined, 0);

    floor.adopt(shadowReadingSnapshot('game::floor', 22, 0.9));
    const afterFrame = beforeFrame.with(floor);
    const afterWitness = new ShadowMaterialContent(afterFrame, 'whole-atlas');
    afterWitness.addFromFrame(caster, afterFrame, scope, undefined, 0);

    const meshReads = {} as ShadowMeshReads;
    const owner = {};
    const makeSource = (
      materials: MaterialFrame,
      shadowMaterials: readonly ShadowMaterialContent[] | undefined,
    ) => ({
      sourceScope: scope,
      worldStateToken: undefined,
      shadowMaterials,
      meshReads,
      lodSelection: undefined,
      casterContent: {
        owner,
        sceneRevision: 1,
        dispatchRevision: 1,
        materials,
        meshes: new MeshFrame(),
        subsurface: { source: 0, authorVisible: 0, admitted: 0 } as const,
      },
    });

    expect(
      directionalShadowSourceChanged(
        makeSource(beforeFrame, [beforeWitness]),
        makeSource(afterFrame, [afterWitness]),
      ),
    ).toBe(false);
    // Without shadowMaterials witnesses, fallback compares the full material frame.
    expect(
      directionalShadowSourceChanged(
        makeSource(beforeFrame, undefined),
        makeSource(afterFrame, undefined),
      ),
    ).toBe(true);
  });

  it('tracks sub-reason invalidation details and exposes counters through view inspection', () => {
    const world = new World();
    const lease = createRenderReadLease(world);
    const scope = worldRenderResources(world);
    const state = {
      compiledFrameGraph: { topologyKey: 'stable', targets: { graphGeneration: 1 } },
      installedPipelineHandle: 1,
      directionalShadowCache: null,
      frameOutputs: { directionalShadowView: null },
      graphGeneration: 1,
    } as unknown as RenderFrameState;
    const ownerObj = {};
    const changes = new MeshChanges();
    const token = changes.create();
    const reads = new ShadowMeshReads(changes);
    reads.add(token);
    const materials = new MaterialFrame(undefined);
    const lights = makeLights(false);

    try {
      const first = prepareDirectionalShadowCache(
        state,
        scope,
        lease,
        lights,
        1024,
        { reads, epoch: changes.epoch, change: 'quiet' },
        makeProjection(ownerObj, materials),
      );
      state.directionalShadowCache = first.next;

      // Configuration miss (mapSize changed)
      expect(
        prepareDirectionalShadowCache(
          state,
          scope,
          lease,
          lights,
          2048,
          { reads, epoch: changes.epoch, change: 'quiet' },
          makeProjection(ownerObj, materials),
        ).miss,
      ).toBe('configuration-changed');
      expect(inspectDirectionalShadowCache(state).lastInvalidationDetail).toEqual({
        reason: 'configuration-changed',
        cause: 'configuration',
      });

      // View matrix miss
      const movedLights = makeLights(false);
      (movedLights.cascades?.lightViewProj?.[0] as Float32Array)[12] = 4;
      expect(
        prepareDirectionalShadowCache(
          state,
          scope,
          lease,
          movedLights,
          1024,
          { reads, epoch: changes.epoch, change: 'quiet' },
          makeProjection(ownerObj, materials),
        ).miss,
      ).toBe('view-changed');
      expect(inspectDirectionalShadowCache(state).lastInvalidationDetail).toEqual({
        reason: 'view-changed',
        cause: 'view-matrix',
      });

      // Mesh miss
      changes.publish(token);
      expect(
        prepareDirectionalShadowCache(
          state,
          scope,
          lease,
          lights,
          1024,
          { reads, epoch: changes.epoch, change: 'content' },
          makeProjection(ownerObj, materials),
        ).miss,
      ).toBe('content-changed');
      expect(inspectDirectionalShadowCache(state).lastInvalidationDetail).toEqual({
        reason: 'content-changed',
        cause: 'mesh',
      });

      // Verify renderer inspection projections surface the exact counters & detail.
      const renderWorld = createRenderWorld();
      const viewOwner = {
        frameState: state,
        internals: {
          renderWorld,
          deviceScope: { generation: 1 },
          getPipelineState: () => null,
        },
        scene: {
          inspect: () => ({}),
          visibilityProjectionCacheInspection: () => ({ hits: 0, misses: 0 }),
          temporalSnapshotCacheInspection: () => ({ hits: 0, misses: 0 }),
        },
        surfaceSubmission: { inspect: () => undefined },
        gpuDriven: { inspect: () => ({}) },
        skin: { paletteUploadBytes: 0 },
      } as unknown as ViewSettlementOwner;

      const sceneInspection = viewRenderScene(viewOwner);
      expect(sceneInspection.frameCaches.directionalShadowCache).toEqual({
        hits: 0,
        misses: 4,
        lastInvalidationDetail: {
          reason: 'content-changed',
          cause: 'mesh',
        },
      });
      expect(viewDirectionalShadow(viewOwner).cache).toEqual(
        sceneInspection.frameCaches.directionalShadowCache,
      );
    } finally {
      reads.release();
      changes.reset();
      lease.dispose();
    }
  });
});
