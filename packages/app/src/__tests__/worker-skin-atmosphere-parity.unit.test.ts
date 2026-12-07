import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { World } from '@forgeax/engine-ecs';
import { Atmosphere, Fog } from '@forgeax/engine-render';
import type { RenderPublication } from '@forgeax/engine-render/internal';
import { Transform } from '@forgeax/engine-scene';
import { describe, expect, it } from 'vitest';
import { spawnPublishedEnvironmentEntities } from '../execution/worker-published-env-sync';

const pkgRoot = join(dirname(fileURLToPath(import.meta.url)), '..', '..');

describe('worker skinning externalization and atmosphere publication parity', () => {
  it('externalizes @forgeax/engine-skinning in built @forgeax/engine-app dist bundles', () => {
    const distDir = join(pkgRoot, 'dist');
    const mjsFiles = readdirSync(distDir).filter((f) => f.endsWith('.mjs'));
    expect(mjsFiles.length).toBeGreaterThan(0);
    for (const file of mjsFiles) {
      const content = readFileSync(join(distDir, file), 'utf8');
      expect(content).not.toMatch(/defineComponent\(\s*['"`]Skin['"`]/);
    }
  });

  it('preserves Atmosphere groundOrigin Transform, transmittanceMinLightElevationDegrees, and Fog.skyOpacity', () => {
    const world = new World();
    const out: number[] = [];
    const metadata = {
      lights: { point: [], spot: [] },
      environment: {
        environmentSignature: 'test-atmo',
        source: {
          kind: 'atmosphere',
          entityKey: 1,
          sourceKey: 'atmo',
          atmosphere: {
            backgroundOnly: false,
            planetRadius: 180_000,
            atmosphereHeight: 60_000,
            groundOrigin: [0, -12_000, 0],
            capturePosition: [0, 0, 0],
            rayleighScattering: [5.802e-6, 13.558e-6, 33.1e-6],
            rayleighScaleHeight: 8_000,
            mieScattering: 3.996e-6,
            mieAbsorption: 0.444e-6,
            mieScaleHeight: 1_200,
            mieAnisotropy: 0.8,
            absorption: [0.65e-6, 1.881e-6, 0.085e-6],
            absorptionPeakHeight: 25_000,
            absorptionHalfWidth: 15_000,
            groundAlbedo: [0.25, 0.25, 0.3],
            multipleScattering: 1,
            transmittanceMinLightElevationDegrees: -6,
            sunAngularRadius: 0,
            aerialPerspectiveStart: 0,
            aerialPerspectiveDistanceScale: 1,
          },
        },
      },
      fog: {
        entityKey: 2,
        mode: 'exp',
        color: [0, 0, 0],
        density: 0.0024,
        heightFalloff: 0.13,
        maxOpacity: 0.48,
        near: 0,
        far: 100,
        skyOpacity: 0.15,
      },
    } as unknown as RenderPublication['metadata'];

    spawnPublishedEnvironmentEntities(world, metadata, new Map(), out as never);
    expect(out.length).toBe(2);

    let groundY = Number.NaN;
    let minElev = Number.NaN;
    let sunRadius = Number.NaN;
    const atmoQ = world.query({ read: [Atmosphere, Transform] }).unwrap();
    atmoQ.forEach((row) => {
      groundY = row.get(Transform).pos[1] ?? Number.NaN;
      const a = row.get(Atmosphere);
      minElev = a.transmittanceMinLightElevationDegrees;
      sunRadius = a.sunAngularRadius;
    });
    expect(groundY).toBe(-12_000);
    expect(minElev).toBe(-6);
    expect(sunRadius).toBe(0);

    let skyOpacity = Number.NaN;
    const fogQ = world.query({ read: [Fog] }).unwrap();
    fogQ.forEach((row) => {
      skyOpacity = row.get(Fog).skyOpacity;
    });
    expect(skyOpacity).toBeCloseTo(0.15, 5);
  });
});
