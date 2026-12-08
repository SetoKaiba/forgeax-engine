// Wave M2B-1 Dawn Metal GPU parity tests for ECS feature auto-wiring on KernelRenderHost:
// Verifies real GPU execution and pixel output when ECS components automatically drive
// AtmosphereSky, GTAO, SSR, TAA/TSR/SMAA, BoundedVolumetricMedia, and Froxel VolumetricFog.

import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { World } from '@forgeax/engine-ecs';
import { createBoxGeometry } from '@forgeax/engine-geometry';
import { createRenderKernel } from '@forgeax/engine-render-kernel';
import { createShaderModuleImmediate, rhi as webgpuRhi } from '@forgeax/engine-rhi-webgpu';
import { Transform } from '@forgeax/engine-scene';
import { describe, expect, it, vi } from 'vitest';
import { AmbientOcclusion } from '../../components/ambient-occlusion';
import { Atmosphere } from '../../components/atmosphere';
import {
  ANTIALIAS_SMAA,
  ANTIALIAS_TAA,
  ANTIALIAS_TSR,
  Camera,
  perspective,
} from '../../components/camera';
import { DirectionalLight } from '../../components/directional-light';
import { MeshFilter } from '../../components/mesh-filter';
import { MeshRenderer } from '../../components/mesh-renderer';
import { ScreenSpaceReflection } from '../../components/screen-space-reflection';
import { Materials } from '../../materials';
import { VolumetricFog } from '../../volume/component';
import { EcsAutowireSync } from '../ecs-autowire-sync';
import { KernelRenderHost } from '../kernel-render-host';

async function createDawnKernel() {
  const adapter = (await webgpuRhi.requestAdapter()).unwrap();
  const device = (await adapter.requestDevice()).unwrap();
  const kernel = (
    await createRenderKernel({
      device,
      createShaderModuleImmediate: (d, desc) => createShaderModuleImmediate(d, desc),
    })
  ).unwrap();
  return kernel;
}

function meanLuma(pixels: Uint8Array): number {
  let sum = 0;
  const count = pixels.length >>> 2;
  for (let i = 0; i < pixels.length; i += 4) {
    sum +=
      (pixels[i] ?? 0) * 0.2126 + (pixels[i + 1] ?? 0) * 0.7152 + (pixels[i + 2] ?? 0) * 0.0722;
  }
  return count > 0 ? sum / count : 0;
}

describe('KernelRenderHost Wave M2B-1 ECS auto-wiring [dawn-metal-gpu]', () => {
  it('auto-wires Atmosphere + GTAO + SSR + BoundedVolumetricMedia + TSR/SMAA from ECS components', async () => {
    const kernel = await createDawnKernel();
    const host = KernelRenderHost.create(kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
      shadowMapSize: 256,
    }).unwrap();
    const assets = new AssetRegistry();
    const world = new World({ assets });

    try {
      const box = assets.create(createBoxGeometry(1, 1, 1).unwrap()).unwrap();
      const floorMat = assets
        .create(
          Materials.standard({
            baseColor: [0.35, 0.4, 0.48, 1],
            roughness: 0.14,
            metallic: 0.1,
          }),
        )
        .unwrap();
      const heroMat = assets
        .create(
          Materials.standard({
            baseColor: [0.85, 0.2, 0.18, 1],
            roughness: 0.3,
            metallic: 0.05,
          }),
        )
        .unwrap();

      const sunEntity = world
        .spawn({
          component: DirectionalLight,
          data: {
            direction: new Float32Array([-0.35, -0.75, 0.55]),
            color: new Float32Array([1, 0.96, 0.9]),
            intensity: 2.5,
            castShadow: true,
            cascadeCount: 1,
            mapSize: 256,
            shadowDistance: 16,
          },
        })
        .unwrap();
      world
        .spawn({
          component: Atmosphere,
          data: { mieAnisotropy: 0.78, groundAlbedo: new Float32Array([0.25, 0.28, 0.22]) },
        })
        .unwrap();
      world
        .spawn({
          component: AmbientOcclusion,
          data: { enabled: true, radius: 0.65, intensity: 1.1 },
        })
        .unwrap();
      world
        .spawn({
          component: ScreenSpaceReflection,
          data: { maxDistance: 14, thickness: 0.15, maxRoughness: 0.5 },
        })
        .unwrap();
      world
        .spawn({
          component: VolumetricFog,
          data: {
            light: sunEntity,
            boundsMin: new Float32Array([-3, -0.5, -3]),
            boundsMax: new Float32Array([3, 2.5, 3]),
            extinction: new Float32Array([0.1, 0.1, 0.1]),
            albedo: new Float32Array([0.9, 0.85, 0.75]),
            emission: new Float32Array([0.08, 0.06, 0.03]),
            anisotropy: 0.55,
            maxDistance: 40,
          },
        })
        .unwrap();
      world
        .spawn(
          {
            component: Transform,
            data: {
              pos: new Float32Array([0, -0.25, 0]),
              scale: new Float32Array([8, 0.5, 8]),
            },
          },
          { component: MeshFilter, data: { assetHandle: box } },
          { component: MeshRenderer, data: { materials: [floorMat] } },
        )
        .unwrap();
      world
        .spawn(
          { component: Transform, data: { pos: new Float32Array([0, 0.5, 0]) } },
          { component: MeshFilter, data: { assetHandle: box } },
          { component: MeshRenderer, data: { materials: [heroMat] } },
        )
        .unwrap();
      const camEntity = world
        .spawn(
          { component: Transform, data: { pos: new Float32Array([0, 1.6, 5.0]) } },
          {
            component: Camera,
            data: {
              ...perspective({ fov: (50 * Math.PI) / 180, aspect: 1, near: 0.1, far: 100 }),
              antialias: ANTIALIAS_TSR,
              clearColor: new Float32Array([0.02, 0.03, 0.05, 1]),
            },
          },
        )
        .unwrap();

      for (let f = 0; f < 3; f++) {
        host
          .renderWorld(world, {
            width: 96,
            height: 96,
            deltaSeconds: 1 / 60,
            elapsedSeconds: f / 60,
            ...(f === 2 ? { readbackTicketId: 4101 } : {}),
          })
          .unwrap();
      }
      const graphTsr = host.inspectGraph();
      const tsrNames = graphTsr?.installedFeatures.map((f) => f.name) ?? [];
      expect(tsrNames).toContain('kernel.atmosphere-sky');
      expect(tsrNames).toContain('kernel.gtao');
      expect(tsrNames).toContain('kernel.ssr');
      expect(tsrNames).toContain('kernel.taa');
      expect(tsrNames).toContain('kernel.volumetric-media');

      const rbTsr = (await host.readbackTicket(4101)).unwrap();
      expect(meanLuma(rbTsr.pixels)).toBeGreaterThan(20);

      // Dynamically switch Camera.antialias to SMAA and add unbounded froxel VolumetricFog.
      const cam0 = world.get(camEntity, Camera).unwrap();
      world.set(camEntity, Camera, { ...cam0, antialias: ANTIALIAS_SMAA }).unwrap();
      world
        .spawn({
          component: VolumetricFog,
          data: {
            boundsMin: new Float32Array([0, 0, 0]),
            boundsMax: new Float32Array([0, 0, 0]),
            extinction: new Float32Array([0.03, 0.03, 0.03]),
            albedo: new Float32Array([0.8, 0.85, 0.9]),
            anisotropy: 0.5,
            maxDistance: 60,
          },
        })
        .unwrap();

      host
        .renderWorld(world, {
          width: 96,
          height: 96,
          deltaSeconds: 1 / 60,
          elapsedSeconds: 4 / 60,
          readbackTicketId: 4102,
        })
        .unwrap();
      const graphSmaa = host.inspectGraph();
      const smaaNames = graphSmaa?.installedFeatures.map((f) => f.name) ?? [];
      expect(smaaNames).toContain('kernel.smaa');
      expect(smaaNames).toContain('kernel.volumetric-fog');

      const rbSmaa = (await host.readbackTicket(4102)).unwrap();
      expect(meanLuma(rbSmaa.pixels)).toBeGreaterThan(15);

      // Switch back to TAA to verify clean history reset & re-enable.
      const cam1 = world.get(camEntity, Camera).unwrap();
      world.set(camEntity, Camera, { ...cam1, antialias: ANTIALIAS_TAA }).unwrap();
      host
        .renderWorld(world, {
          width: 96,
          height: 96,
          deltaSeconds: 1 / 60,
          elapsedSeconds: 5 / 60,
          readbackTicketId: 4103,
        })
        .unwrap();
      const rbTaa = (await host.readbackTicket(4103)).unwrap();
      expect(meanLuma(rbTaa.pixels)).toBeGreaterThan(15);
    } finally {
      host.dispose();
      kernel.dispose();
    }
  });

  it('preserves TAA history across incremental entity upserts and removals (resets only on fullScan)', async () => {
    const kernel = await createDawnKernel();
    const host = KernelRenderHost.create(kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
      shadowMapSize: 256,
    }).unwrap();
    const assets = new AssetRegistry();
    const world = new World({ assets });
    const notifySpy = vi.spyOn(EcsAutowireSync.prototype, 'notifyTopologyChanged');
    try {
      const box = assets.create(createBoxGeometry(1, 1, 1).unwrap()).unwrap();
      const mat = assets.create(Materials.standard({ baseColor: [0.8, 0.7, 0.6, 1] })).unwrap();
      world
        .spawn({
          component: DirectionalLight,
          data: { direction: new Float32Array([0.3, -1, 0.2]), intensity: 2 },
        })
        .unwrap();
      const firstBox = world
        .spawn(
          { component: Transform, data: { pos: new Float32Array([-0.8, 0, 0]) } },
          { component: MeshFilter, data: { assetHandle: box } },
          { component: MeshRenderer, data: { materials: [mat] } },
        )
        .unwrap();
      world
        .spawn(
          { component: Transform, data: { pos: new Float32Array([0, 1, 4]) } },
          {
            component: Camera,
            data: {
              ...perspective({ fov: Math.PI / 3, aspect: 1, near: 0.1, far: 100 }),
              antialias: ANTIALIAS_TAA,
            },
          },
        )
        .unwrap();

      // Frame 1: initial fullScan resets topology once.
      host
        .renderWorld(world, { width: 64, height: 64, deltaSeconds: 1 / 60, elapsedSeconds: 0 })
        .unwrap();
      expect(notifySpy).toHaveBeenCalledTimes(1);

      // Frame 2: steady frame does not reset TAA history.
      notifySpy.mockClear();
      host
        .renderWorld(world, { width: 64, height: 64, deltaSeconds: 1 / 60, elapsedSeconds: 1 / 60 })
        .unwrap();
      expect(notifySpy).toHaveBeenCalledTimes(0);

      // Frame 3: incremental spawn + despawn (upserts > 0 && removed > 0, fullScan === false)
      // must NOT call notifyTopologyChanged and wipe TAA history every frame.
      world.despawn(firstBox).unwrap();
      world
        .spawn(
          { component: Transform, data: { pos: new Float32Array([0.8, 0, 0]) } },
          { component: MeshFilter, data: { assetHandle: box } },
          { component: MeshRenderer, data: { materials: [mat] } },
        )
        .unwrap();
      host
        .renderWorld(world, {
          width: 64,
          height: 64,
          deltaSeconds: 1 / 60,
          elapsedSeconds: 2 / 60,
          readbackTicketId: 4104,
        })
        .unwrap();
      expect(notifySpy).toHaveBeenCalledTimes(0);
      const rb = (await host.readbackTicket(4104)).unwrap();
      expect(rb.pixels.length).toBe(64 * 64 * 4);
    } finally {
      notifySpy.mockRestore();
      host.dispose();
      kernel.dispose();
      assets.dispose();
    }
  });
});
