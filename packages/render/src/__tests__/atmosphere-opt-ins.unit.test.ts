import { World } from '@forgeax/engine-ecs';
import { syncMirroredWorldTime } from '@forgeax/engine-ecs/internal';
import type { KernelAssetApi, KernelOwnedAssetApi, TextureId } from '@forgeax/engine-render-kernel';
import { ok } from '@forgeax/engine-types';
import { describe, expect, it, vi } from 'vitest';
import { Atmosphere } from '../components/atmosphere';
import { DirectionalLight } from '../components/directional-light';
import { Skylight } from '../components/skylight';
import {
  applyAtmosphereDirectSolarToLights,
  extractAtmosphereState,
} from '../environment/atmosphere-cpu';
import { EcsEnvSync } from '../kernel/ecs-env-sync';

function sunOutgoingFromElevation(elevationDeg: number): [number, number, number] {
  const rad = (elevationDeg * Math.PI) / 180;
  return [-Math.cos(rad), -Math.sin(rad), 0];
}

describe('Atmosphere opt-ins: below-horizon shadow culling & sky capture coalescing', () => {
  it('culls primary directional shadow below -3 deg only when cullSunShadowBelowHorizon is opted in', () => {
    const world = new World();
    const atmoEnt = world
      .spawn({
        component: Atmosphere,
        data: {
          cullSunShadowBelowHorizon: false,
        } as never,
      })
      .unwrap();
    const sunDir = sunOutgoingFromElevation(-5);
    world.spawn({
      component: DirectionalLight,
      data: {
        direction: sunDir,
        color: [1, 1, 1],
        intensity: 100_000,
        castShadow: true,
      } as never,
    });

    const baseLights = [
      {
        kind: 'directional' as const,
        direction: sunDir,
        color: [1, 1, 1] as const,
        intensity: 100_000,
        castShadow: true,
      },
    ];

    // Default (cullSunShadowBelowHorizon = false): castShadow preserved.
    const defaultAtmo = extractAtmosphereState(world);
    const defaultResult = applyAtmosphereDirectSolarToLights(baseLights, defaultAtmo);
    expect(defaultResult[0]?.castShadow).toBe(true);

    // Opt-in (cullSunShadowBelowHorizon = true): castShadow culled below -3 deg.
    world.set(atmoEnt, Atmosphere, { cullSunShadowBelowHorizon: true } as never).unwrap();
    const optInAtmo = extractAtmosphereState(world);
    expect(optInAtmo?.params.cullSunShadowBelowHorizon).toBe(true);
    const nightResult = applyAtmosphereDirectSolarToLights(baseLights, optInAtmo);
    expect(nightResult[0]?.castShadow).toBe(false);

    // Above horizon (+10 deg): castShadow stays enabled even when opted in.
    const dayLights = [
      {
        kind: 'directional' as const,
        direction: sunOutgoingFromElevation(10),
        color: [1, 1, 1] as const,
        intensity: 100_000,
        castShadow: true,
      },
    ];
    const dayResult = applyAtmosphereDirectSolarToLights(dayLights, optInAtmo);
    expect(dayResult[0]?.castShadow).toBe(true);
  });

  it('coalesces atmosphere IBL PMREM rebuilds when skyCaptureMinAngleDeg and skyCaptureMaxDeferSeconds are set', () => {
    const world = new World();
    world.spawn({
      component: Atmosphere,
      data: {
        skyCaptureMinAngleDeg: 2.0,
        skyCaptureMaxDeferSeconds: 0.5,
      } as never,
    });
    world.spawn({
      component: Skylight,
      data: { color: [1, 1, 1], intensity: 1 } as never,
    });
    const sunEnt = world
      .spawn({
        component: DirectionalLight,
        data: {
          direction: sunOutgoingFromElevation(30),
          color: [1, 1, 1],
          intensity: 100_000,
          castShadow: true,
        } as never,
      })
      .unwrap();

    let nextTexId = 1;
    const createTexture = vi.fn(() => ok(nextTexId++ as TextureId));
    const destroyTexture = vi.fn(() => ok(undefined));
    const assets = { createTexture, destroyTexture } as unknown as KernelAssetApi &
      KernelOwnedAssetApi;
    const host = {
      installKernelFeature: vi.fn(() => ok(undefined)),
      setFeatureEnabled: vi.fn(() => true),
    };
    const envSync = new EcsEnvSync('rgba16float');

    syncMirroredWorldTime(world, { elapsed: 1.0 });
    envSync.sync(world, assets, host);
    expect(createTexture).toHaveBeenCalledTimes(1);

    // Tiny sun move (0.4 deg < 2.0 deg) after 0.1s (< 0.5s): deferred!
    syncMirroredWorldTime(world, { elapsed: 1.1 });
    world
      .set(sunEnt, DirectionalLight, { direction: sunOutgoingFromElevation(30.4) } as never)
      .unwrap();
    envSync.sync(world, assets, host);
    expect(createTexture).toHaveBeenCalledTimes(1);

    // Exceeding maxDeferSeconds (0.6s >= 0.5s): triggers rebuild!
    syncMirroredWorldTime(world, { elapsed: 1.65 });
    world
      .set(sunEnt, DirectionalLight, { direction: sunOutgoingFromElevation(31.8) } as never)
      .unwrap();
    envSync.sync(world, assets, host);
    expect(createTexture).toHaveBeenCalledTimes(2);

    // Large angular move (5 deg >= 2.0 deg) immediately triggers rebuild even within 0.05s!
    syncMirroredWorldTime(world, { elapsed: 1.7 });
    world
      .set(sunEnt, DirectionalLight, { direction: sunOutgoingFromElevation(37.0) } as never)
      .unwrap();
    envSync.sync(world, assets, host);
    expect(createTexture).toHaveBeenCalledTimes(3);

    envSync.dispose(assets);
  });
});
