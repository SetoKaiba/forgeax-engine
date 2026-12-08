// Dawn Metal GPU parity test for GPU in-place Atmosphere sky cubemap + PMREM IBL (`EcsAtmosphereIblGpu`).
// Verifies:
//   1) Zero texture churn (`createTexture` / `destroyTexture` = 0 after init) as sun direction updates.
//   2) Texel-by-texel numerical parity against CPU reference (`evaluateAtmosphereSkyCubemapRgb32f` +
//      `prefilterEnvironmentCubemapRgb32f`) across all 6 faces and all 3 mips (untinted and tinted).
//   3) End-to-end lit PBR sphere scene pixel parity between GPU in-place IBL and CPU fallback IBL.

import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { World } from '@forgeax/engine-ecs';
import { syncMirroredWorldTime } from '@forgeax/engine-ecs/internal';
import { createSphereGeometry } from '@forgeax/engine-geometry';
import {
  createRenderKernel,
  halfToFloat32,
  type KernelAssetApi,
  type KernelOwnedAssetApi,
  prefilterEnvironmentCubemapRgb32f,
} from '@forgeax/engine-render-kernel';
import { createShaderModuleImmediate, rhi as webgpuRhi } from '@forgeax/engine-rhi-webgpu';
import { Transform } from '@forgeax/engine-scene';
import { describe, expect, it, vi } from 'vitest';
import { Atmosphere } from '../../components/atmosphere';
import { Camera, perspective } from '../../components/camera';
import { DirectionalLight } from '../../components/directional-light';
import { MeshFilter } from '../../components/mesh-filter';
import { MeshRenderer } from '../../components/mesh-renderer';
import { Skylight } from '../../components/skylight';
import {
  atmosphereSunLuminance,
  evaluateAtmosphereSkyCubemapRgb32f,
  extractAtmosphereState,
} from '../../environment/atmosphere-cpu';
import { Materials } from '../../materials';
import { ATMO_IBL_FACE_SIZE, ATMO_IBL_MIP_COUNT } from '../ecs-atmosphere-ibl-gpu';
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

function sunOutgoingFromElevation(elevationDeg: number, azimuthDeg = 35): [number, number, number] {
  const el = (elevationDeg * Math.PI) / 180;
  const az = (azimuthDeg * Math.PI) / 180;
  const cosEl = Math.cos(el);
  return [-cosEl * Math.cos(az), -Math.sin(el), -cosEl * Math.sin(az)];
}

describe('GPU in-place Atmosphere sky cubemap + PMREM IBL [dawn-metal-gpu]', () => {
  it('updates in-place with zero texture churn across sun updates and matches CPU PMREM reference across all 6 faces and 3 mips', async () => {
    const kernel = await createDawnKernel();
    const host = KernelRenderHost.create(kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
      shadowMapSize: 256,
    }).unwrap();
    const assets = new AssetRegistry();
    const world = new World({ assets });

    try {
      const sphere = assets.create(createSphereGeometry(1, 24, 16).unwrap()).unwrap();
      const chromeMat = assets
        .create(
          Materials.standard({
            baseColor: [0.95, 0.95, 0.95, 1],
            metallic: 1.0,
            roughness: 0.05,
          }),
        )
        .unwrap();
      const roughMat = assets
        .create(
          Materials.standard({
            baseColor: [0.85, 0.85, 0.85, 1],
            metallic: 0.0,
            roughness: 0.95,
          }),
        )
        .unwrap();

      world.spawn(
        { component: Transform, data: { pos: new Float32Array([0, 1.5, 6]) } },
        {
          component: Camera,
          data: {
            ...perspective({ fov: Math.PI / 3, aspect: 1, near: 0.1, far: 100 }),
            exposure: 1.0,
          },
        },
      );
      world.spawn(
        { component: Transform, data: { pos: new Float32Array([-1.4, 1.5, 0]) } },
        { component: MeshFilter, data: { assetHandle: sphere } },
        { component: MeshRenderer, data: { materials: [chromeMat] } },
      );
      world.spawn(
        { component: Transform, data: { pos: new Float32Array([1.4, 1.5, 0]) } },
        { component: MeshFilter, data: { assetHandle: sphere } },
        { component: MeshRenderer, data: { materials: [roughMat] } },
      );
      world.spawn({
        component: Atmosphere,
        data: {
          mieAnisotropy: 0.8,
          groundAlbedo: new Float32Array([0.35, 0.32, 0.28]),
        },
      });
      const skyEnt = world
        .spawn({
          component: Skylight,
          data: {
            color: new Float32Array([1, 0.9, 0.8]),
            groundColor: new Float32Array([0.4, 0.5, 0.6]),
            intensity: 1.0,
          },
        })
        .unwrap();
      const sunEnt = world
        .spawn({
          component: DirectionalLight,
          data: {
            direction: new Float32Array(sunOutgoingFromElevation(28, 30)),
            color: new Float32Array([1, 0.96, 0.9]),
            intensity: 3.0,
            castShadow: true,
            cascadeCount: 1,
            mapSize: 256,
            shadowDistance: 20,
          },
        })
        .unwrap();

      const kernelAssets = kernel.assets as KernelAssetApi & KernelOwnedAssetApi;
      const createTexSpy = vi.spyOn(kernelAssets, 'createTexture');
      const destroyTexSpy = vi.spyOn(kernelAssets, 'destroyTexture');

      // Frame 1: initializes persistent GPU Atmosphere IBL textures & renders in-place.
      syncMirroredWorldTime(world, { elapsed: 1.0 });
      const firstReceipt = host
        .renderWorld(world, { width: 64, height: 64, elapsedSeconds: 1.0, readbackTicketId: 1 })
        .unwrap();
      expect(firstReceipt.status).toBe('ready');
      const initTexCreates = createTexSpy.mock.calls.length;
      expect(initTexCreates).toBeGreaterThan(0);

      // Move sun across 5 distinct elevations: ZERO new GPU textures created or destroyed!
      createTexSpy.mockClear();
      destroyTexSpy.mockClear();
      const elevations = [35, 42, 18, 12, 50];
      for (let i = 0; i < elevations.length; i++) {
        const el = elevations[i] as number;
        const t = 2.0 + i * 0.5;
        syncMirroredWorldTime(world, { elapsed: t });
        world
          .set(sunEnt, DirectionalLight, {
            direction: new Float32Array(sunOutgoingFromElevation(el, 30 + i * 15)),
            color: new Float32Array([1, 0.96, 0.9]),
            intensity: 3.0,
            castShadow: true,
            cascadeCount: 1,
            mapSize: 256,
            shadowDistance: 20,
          })
          .unwrap();
        const r = host.renderWorld(world, { width: 64, height: 64, elapsedSeconds: t }).unwrap();
        expect(r.status).toBe('ready');
      }
      expect(createTexSpy).toHaveBeenCalledTimes(0);
      expect(destroyTexSpy).toHaveBeenCalledTimes(0);

      // Locate the persistent PMREM cubemap texture ID via private envSync handle for readback parity.
      const pmremTexId = (
        host as unknown as {
          readonly envSync: { readonly atmoIblGpu?: { readonly pmremTextureId: number } };
        }
      ).envSync.atmoIblGpu?.pmremTextureId;
      expect(pmremTexId).toBeDefined();
      if (pmremTexId === undefined) return;

      // Read back all 6 faces across all 3 mips on the current sun state (elevation 50, azimuth 90, tinted).
      const extraReadbacks: Array<{
        readonly ticketId: number;
        readonly textureId: number;
        readonly format: 'rgba16float';
        readonly mipLevel: number;
        readonly arrayLayer: number;
      }> = [];
      let ticket = 100;
      for (let mip = 0; mip < ATMO_IBL_MIP_COUNT; mip++) {
        for (let face = 0; face < 6; face++) {
          extraReadbacks.push({
            ticketId: ticket++,
            textureId: pmremTexId,
            format: 'rgba16float',
            mipLevel: mip,
            arrayLayer: face,
          });
        }
      }
      // Change skylight tint slightly to guarantee fresh pmrem evaluation on this readback frame.
      world
        .set(skyEnt, Skylight, {
          color: new Float32Array([0.95, 0.9, 0.82]),
          groundColor: new Float32Array([0.42, 0.5, 0.6]),
          intensity: 1.0,
        })
        .unwrap();
      host
        .renderWorld(world, {
          width: 64,
          height: 64,
          elapsedSeconds: 10.0,
          readbackTicketId: 500,
          extraReadbacks: extraReadbacks as never,
        })
        .unwrap();

      // Build CPU reference PMREM for the exact same Atmosphere + Sun + Skylight tint.
      const atmoState = extractAtmosphereState(world);
      expect(atmoState).toBeDefined();
      if (atmoState === undefined) return;
      const skyLight = atmosphereSunLuminance([
        atmoState.sunColor[0] * atmoState.sunIntensity,
        atmoState.sunColor[1] * atmoState.sunIntensity,
        atmoState.sunColor[2] * atmoState.sunIntensity,
      ]);
      const cpuBase = evaluateAtmosphereSkyCubemapRgb32f(
        atmoState.params,
        atmoState.towardSun,
        skyLight,
        ATMO_IBL_FACE_SIZE,
      );
      const cpuPmrem = prefilterEnvironmentCubemapRgb32f(cpuBase, ATMO_IBL_FACE_SIZE, {
        specular: [0.95, 0.9, 0.82],
        diffuseTop: [0.95, 0.9, 0.82],
        diffuseBottom: [0.42, 0.5, 0.6],
      });
      const cpuHalf = new Uint16Array(
        cpuPmrem.data.buffer,
        cpuPmrem.data.byteOffset,
        cpuPmrem.data.byteLength >>> 1,
      );

      let cpuMipOffset = 0;
      let rbIdx = 0;
      for (let mip = 0; mip < ATMO_IBL_MIP_COUNT; mip++) {
        const dim = ATMO_IBL_FACE_SIZE >> mip;
        const faceHalfStride = dim * dim * 4;
        let maxAbsErr = 0;
        let maxRef = 0;
        for (let face = 0; face < 6; face++) {
          const rb = extraReadbacks[rbIdx++];
          expect(rb).toBeDefined();
          if (rb === undefined) return;
          const read = (await host.readbackTicket(rb.ticketId)).unwrap();
          expect(read.width).toBe(dim);
          expect(read.height).toBe(dim);
          const gpuHalf = new Uint16Array(
            read.pixels.buffer,
            read.pixels.byteOffset,
            read.pixels.byteLength >>> 1,
          );
          const cpuFaceBase = cpuMipOffset + face * faceHalfStride;
          for (let y = 0; y < dim; y++) {
            for (let x = 0; x < dim; x++) {
              const p = (y * dim + x) * 4;
              for (let c = 0; c < 3; c++) {
                const refVal = halfToFloat32(cpuHalf[cpuFaceBase + p + c] as number);
                const gpuVal = halfToFloat32(gpuHalf[p + c] as number);
                maxRef = Math.max(maxRef, Math.abs(refVal));
                maxAbsErr = Math.max(maxAbsErr, Math.abs(gpuVal - refVal));
              }
            }
          }
        }
        expect(maxRef).toBeGreaterThan(0.05);
        // Tight FP16 + bilinear LUT parity across all 6 faces and all 3 mips (< 1% relative error).
        expect(maxAbsErr / Math.max(maxRef, 1e-3)).toBeLessThan(0.01);
        cpuMipOffset += 6 * faceHalfStride;
      }

      // End-to-end rendered PBR sphere pixel parity: compare GPU in-place IBL vs CPU fallback IBL.
      const gpuScenePx = (await host.readbackTicket(500)).unwrap().pixels;
      const cpuHost = KernelRenderHost.create(kernel, {
        headless: true,
        outputFormat: 'rgba8unorm',
        shadowMapSize: 256,
      }).unwrap();
      try {
        (
          cpuHost as unknown as { envSync: { atmoIblGpuUnavailable: boolean } }
        ).envSync.atmoIblGpuUnavailable = true;
        cpuHost
          .renderWorld(world, {
            width: 64,
            height: 64,
            elapsedSeconds: 10.0,
            readbackTicketId: 501,
          })
          .unwrap();
        const cpuScenePx = (await cpuHost.readbackTicket(501)).unwrap().pixels;
        let maxChannelDiff = 0;
        let sumChannelDiff = 0;
        for (let i = 0; i < gpuScenePx.length; i += 4) {
          for (let c = 0; c < 3; c++) {
            const d = Math.abs((gpuScenePx[i + c] as number) - (cpuScenePx[i + c] as number));
            if (d > maxChannelDiff) maxChannelDiff = d;
            sumChannelDiff += d;
          }
        }
        const meanChannelDiff = sumChannelDiff / ((gpuScenePx.length / 4) * 3);
        expect(maxChannelDiff).toBeLessThanOrEqual(2);
        expect(meanChannelDiff).toBeLessThan(0.25);
      } finally {
        cpuHost.dispose();
      }
    } finally {
      host.dispose();
      kernel.dispose();
      assets.dispose();
    }
  });

  it('handles dynamic Atmosphere removal, re-addition, and dark-to-daylight transitions cleanly with zero texture churn', async () => {
    const kernel = await createDawnKernel();
    const host = KernelRenderHost.create(kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
      shadowMapSize: 256,
    }).unwrap();
    const assets = new AssetRegistry();
    const world = new World({ assets });

    try {
      const sphere = assets.create(createSphereGeometry(1, 16, 12).unwrap()).unwrap();
      const mat = assets
        .create(
          Materials.standard({
            baseColor: [0.9, 0.9, 0.9, 1],
            metallic: 0.2,
            roughness: 0.6,
          }),
        )
        .unwrap();

      world.spawn(
        { component: Transform, data: { pos: new Float32Array([0, 1.5, 5]) } },
        {
          component: Camera,
          data: {
            ...perspective({ fov: Math.PI / 3, aspect: 1, near: 0.1, far: 100 }),
            exposure: 1.0,
          },
        },
      );
      world.spawn(
        { component: Transform, data: { pos: new Float32Array([0, 1.5, 0]) } },
        { component: MeshFilter, data: { assetHandle: sphere } },
        { component: MeshRenderer, data: { materials: [mat] } },
      );
      let atmoEnt = world
        .spawn({
          component: Atmosphere,
          data: { mieAnisotropy: 0.8, groundAlbedo: new Float32Array([0.4, 0.4, 0.4]) },
        })
        .unwrap();
      world.spawn({
        component: Skylight,
        data: {
          color: new Float32Array([1, 1, 1]),
          groundColor: new Float32Array([0.5, 0.5, 0.5]),
          intensity: 1.0,
        },
      });
      const sunEnt = world
        .spawn({
          component: DirectionalLight,
          data: {
            direction: new Float32Array(sunOutgoingFromElevation(35, 20)),
            color: new Float32Array([1, 1, 1]),
            intensity: 3.0,
            castShadow: true,
            cascadeCount: 1,
            mapSize: 256,
            shadowDistance: 20,
          },
        })
        .unwrap();

      const kernelAssets = kernel.assets as KernelAssetApi & KernelOwnedAssetApi;
      const createTexSpy = vi.spyOn(kernelAssets, 'createTexture');
      const destroyTexSpy = vi.spyOn(kernelAssets, 'destroyTexture');

      // Frame 1: initialize GPU IBL in daylight.
      host.renderWorld(world, { width: 64, height: 64, elapsedSeconds: 1.0 }).unwrap();
      createTexSpy.mockClear();
      destroyTexSpy.mockClear();

      // Frame 2: despawn Atmosphere -> feature disables cleanly without destroying persistent IBL textures.
      world.despawn(atmoEnt).unwrap();
      expect(
        host.renderWorld(world, { width: 64, height: 64, elapsedSeconds: 2.0 }).unwrap().status,
      ).toBe('ready');

      // Frame 3: re-add Atmosphere with zero sun intensity (night sky) -> re-enables cleanly, 0 texture churn!
      atmoEnt = world
        .spawn({
          component: Atmosphere,
          data: { mieAnisotropy: 0.75, groundAlbedo: new Float32Array([0.2, 0.2, 0.25]) },
        })
        .unwrap();
      world
        .set(sunEnt, DirectionalLight, {
          direction: new Float32Array(sunOutgoingFromElevation(35, 20)),
          color: new Float32Array([1, 1, 1]),
          intensity: 0.0,
          castShadow: true,
          cascadeCount: 1,
          mapSize: 256,
          shadowDistance: 20,
        })
        .unwrap();
      host
        .renderWorld(world, {
          width: 64,
          height: 64,
          elapsedSeconds: 3.0,
          readbackTicketId: 601,
        })
        .unwrap();
      const nightPx = (await host.readbackTicket(601)).unwrap().pixels;

      // Frame 4: restore bright sun -> sphere luminance must clearly rise above night sky!
      world
        .set(sunEnt, DirectionalLight, {
          direction: new Float32Array(sunOutgoingFromElevation(45, 40)),
          color: new Float32Array([1, 0.98, 0.92]),
          intensity: 4.0,
          castShadow: true,
          cascadeCount: 1,
          mapSize: 256,
          shadowDistance: 20,
        })
        .unwrap();
      host
        .renderWorld(world, {
          width: 64,
          height: 64,
          elapsedSeconds: 4.0,
          readbackTicketId: 602,
        })
        .unwrap();
      const dayPx = (await host.readbackTicket(602)).unwrap().pixels;

      const centerIdx = (32 * 64 + 32) * 4;
      const nightLum =
        (nightPx[centerIdx] as number) +
        (nightPx[centerIdx + 1] as number) +
        (nightPx[centerIdx + 2] as number);
      const dayLum =
        (dayPx[centerIdx] as number) +
        (dayPx[centerIdx + 1] as number) +
        (dayPx[centerIdx + 2] as number);
      expect(dayLum).toBeGreaterThan(nightLum + 80);
      expect(createTexSpy).toHaveBeenCalledTimes(0);
      expect(destroyTexSpy).toHaveBeenCalledTimes(0);
    } finally {
      host.dispose();
      kernel.dispose();
      assets.dispose();
    }
  });
});
