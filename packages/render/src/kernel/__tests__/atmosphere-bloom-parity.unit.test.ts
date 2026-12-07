import { World } from '@forgeax/engine-ecs';
import { Transform } from '@forgeax/engine-scene';
import { describe, expect, it } from 'vitest';
import { Atmosphere } from '../../components/atmosphere';
import { BLOOM_ENABLED, Camera } from '../../components/camera';
import { DirectionalLight } from '../../components/directional-light';
import { Fog, FogModeValue } from '../../components/fog';
import { Skylight } from '../../components/skylight';
import {
  applyAtmosphereDirectSolarToLights,
  applyAtmosphereInscatterToFog,
  atmosphereSunLuminance,
  evaluateAtmosphereSkyCubemapRgb32f,
  extractAtmosphereState,
} from '../../environment/atmosphere-cpu';
import { extractWorldViewToKernel } from '../ecs-extract';

describe('Atmosphere, Skylight, Fog, and Bloom kernel extraction parity', () => {
  it('forwards bloomRadius, bloomSmoothWidth, Skylight.ambientIrradiance, and Fog.skyOpacity', () => {
    const world = new World();
    world
      .spawn(
        { component: Transform, data: { pos: [0, 2, 5] } as never },
        {
          component: Camera,
          data: {
            bloom: BLOOM_ENABLED,
            bloomThreshold: 1.2,
            bloomIntensity: 0.25,
            bloomRadius: 0.15,
            bloomSmoothWidth: 0.04,
          } as never,
        },
      )
      .unwrap();
    world
      .spawn({
        component: Skylight,
        data: {
          color: [0.5, 0.7, 1.0],
          groundColor: [0.1, 0.12, 0.2],
          ambientIrradiance: [0.05, 0.08, 0.15],
          intensity: 0.4,
        } as never,
      })
      .unwrap();
    world
      .spawn({
        component: Fog,
        data: {
          mode: FogModeValue.exp,
          color: [0, 0, 0],
          density: 0.0024,
          heightFalloff: 0.13,
          maxOpacity: 0.48,
          skyOpacity: 0.15,
        } as never,
      })
      .unwrap();

    const view = extractWorldViewToKernel(world, { width: 800, height: 600 });
    expect(view.camera.bloom).toEqual({
      enabled: true,
      threshold: expect.closeTo(1.2, 5),
      intensity: expect.closeTo(0.25, 5),
      radius: expect.closeTo(0.15, 5),
      smoothWidth: expect.closeTo(0.04, 5),
    });
    expect(view.skylight?.ambientIrradiance?.[0]).toBeCloseTo(0.05, 5);
    expect(view.skylight?.ambientIrradiance?.[1]).toBeCloseTo(0.08, 5);
    expect(view.skylight?.ambientIrradiance?.[2]).toBeCloseTo(0.15, 5);
    expect(view.fog?.skyOpacity).toBeCloseTo(0.15, 5);
  });

  it('attenuates direct solar light and illuminates sky/fog physically from day to night', () => {
    const makeWorld = (outgoingSunDir: [number, number, number], backgroundOnly = false) => {
      const world = new World();
      world
        .spawn(
          { component: Transform, data: { pos: [0, 0, 0] } as never },
          { component: Atmosphere, data: { backgroundOnly } as never },
        )
        .unwrap();
      world
        .spawn({
          component: DirectionalLight,
          data: {
            direction: outgoingSunDir,
            color: [1, 1, 1],
            intensity: 3.0,
            castShadow: true,
          } as never,
        })
        .unwrap();
      return world;
    };

    const dayAtmo = extractAtmosphereState(makeWorld([0, -0.8, -0.6]));
    const nightAtmo = extractAtmosphereState(makeWorld([0, 0.5, -0.866]));
    const bgOnlyAtmo = extractAtmosphereState(makeWorld([0, 0.5, -0.866], true));
    expect(dayAtmo).toBeDefined();
    expect(nightAtmo).toBeDefined();
    expect(bgOnlyAtmo).toBeDefined();

    const dayLights = applyAtmosphereDirectSolarToLights(
      [
        {
          kind: 'directional',
          direction: [0, -0.8, -0.6],
          color: [1, 1, 1],
          intensity: 3,
          castShadow: true,
        },
      ],
      dayAtmo,
    );
    const nightLights = applyAtmosphereDirectSolarToLights(
      [
        {
          kind: 'directional',
          direction: [0, 0.5, -0.866],
          color: [1, 1, 1],
          intensity: 3,
          castShadow: true,
        },
      ],
      nightAtmo,
    );
    const bgOnlyLights = applyAtmosphereDirectSolarToLights(
      [
        {
          kind: 'directional',
          direction: [0, 0.5, -0.866],
          color: [1, 1, 1],
          intensity: 3,
          castShadow: true,
        },
      ],
      bgOnlyAtmo,
    );

    expect(dayLights[0]?.color[0]).toBeGreaterThan(0.5);
    expect(nightLights[0]?.color[0]).toBeLessThan(1e-4);
    expect(nightLights[0]?.color[1]).toBeLessThan(1e-4);
    expect(nightLights[0]?.color[2]).toBeLessThan(1e-4);
    expect(bgOnlyLights[0]?.color[0]).toBe(1);

    const baseFog = {
      mode: 'exp' as const,
      color: [0, 0, 0] as const,
      density: 0.002,
      maxOpacity: 0.5,
    };
    const dayFog = applyAtmosphereInscatterToFog(baseFog, dayAtmo);
    const nightFog = applyAtmosphereInscatterToFog(baseFog, nightAtmo);
    expect(dayFog?.color[2]).toBeGreaterThan(0.05);
    expect(nightFog?.color[2]).toBeLessThan(1e-4);

    if (dayAtmo === undefined || nightAtmo === undefined) {
      throw new Error('Expected day and night atmosphere states');
    }
    // Day zenith (+Y face = index 2) is blue-dominant; midnight sky cubemap is dark.
    const dayCube = evaluateAtmosphereSkyCubemapRgb32f(
      dayAtmo.params,
      dayAtmo.towardSun,
      atmosphereSunLuminance([3, 3, 3]),
      8,
    );
    const nightCube = evaluateAtmosphereSkyCubemapRgb32f(
      nightAtmo.params,
      nightAtmo.towardSun,
      atmosphereSunLuminance([3, 3, 3]),
      8,
    );
    const zenithOffset = (2 * 8 * 8 + 4 * 8 + 4) * 3;
    expect(dayCube[zenithOffset + 2] ?? 0).toBeGreaterThan(dayCube[zenithOffset] ?? 0);
    expect(dayCube[zenithOffset + 2] ?? 0).toBeGreaterThan(0.05);
    expect(nightCube[zenithOffset] ?? 1).toBeLessThan(1e-4);
    expect(nightCube[zenithOffset + 2] ?? 1).toBeLessThan(1e-4);
  });
});
