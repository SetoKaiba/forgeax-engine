import { World } from '@forgeax/engine-ecs';
import { createPrimitiveMesh } from '@forgeax/engine-geometry';
import {
  BLOOM_ENABLED,
  Camera,
  DirectionalLight,
  MeshFilter,
  MeshRenderer,
  perspective,
  TONEMAP_REINHARD_EXTENDED,
} from '@forgeax/engine-render';
import { registerPropagateTransforms, Transform } from '@forgeax/engine-scene';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { createKernelCompatRenderer } from '../createKernelCompatRenderer';

const EXPECTED_BLOOM_TIMING_PASSES = Object.freeze([
  'bloom-prefilter',
  'bloom-horizontal-4',
  'bloom-vertical-4',
  'bloom-horizontal-3',
  'bloom-vertical-3',
  'bloom-horizontal-2',
  'bloom-vertical-2',
  'bloom-horizontal-1',
  'bloom-vertical-1',
  'bloom-horizontal-0',
  'bloom-vertical-0',
]);

let originalNavigatorGpu: unknown;
let hadNavigator = false;
let dawnAvailable = false;

beforeAll(async () => {
  try {
    const { create, globals } = await import('@forgeax/engine-dawn-node');
    Object.assign(globalThis, globals);
    hadNavigator = 'navigator' in globalThis && globalThis.navigator !== undefined;
    if (!hadNavigator) {
      Object.defineProperty(globalThis, 'navigator', {
        value: {},
        configurable: true,
        writable: true,
      });
    }
    const nav = globalThis.navigator as { gpu?: unknown };
    originalNavigatorGpu = nav.gpu;
    const gpu = create([]);
    gpu.getPreferredCanvasFormat = () => 'rgba8unorm';
    Object.defineProperty(nav, 'gpu', { value: gpu, configurable: true, writable: true });
    dawnAvailable = true;
  } catch {
    dawnAvailable = false;
  }
});

afterAll(() => {
  if (dawnAvailable) {
    const nav = globalThis.navigator as { gpu?: unknown };
    if (originalNavigatorGpu === undefined) {
      delete nav.gpu;
    } else {
      Object.defineProperty(nav, 'gpu', {
        value: originalNavigatorGpu,
        configurable: true,
        writable: true,
      });
    }
  }
});

describe('Module 1 Wave M1-A: real Dawn GPU pass timing on KernelCompatRenderer', () => {
  it('measures real hardware GPU pass durations for Bloom and scene passes via observe({ include: [timings] })', async () => {
    if (!dawnAvailable) return;

    const created = await createKernelCompatRenderer(null, {
      width: 128,
      height: 96,
      gpuPassTiming: { maxPassesPerFrame: 64, maxFramesInFlight: 4, retentionFrames: 4 },
    });
    expect(created.ok).toBe(true);
    if (!created.ok) return;

    const { renderer, assets } = created.value;
    try {
      const world = new World({ assets });
      registerPropagateTransforms(world);

      const sphereMesh = assets.create(createPrimitiveMesh('sphere').unwrap()).unwrap();
      const emissiveMat = assets
        .create({
          kind: 'material',
          passes: [
            {
              name: 'Forward',
              program: { module: 'forgeax::default-standard-pbr' },
              renderState: { tags: { LightMode: 'Forward' }, queue: 2000 },
            },
          ],
          values: {
            baseColor: [1.0, 0.85, 0.55],
            metallic: 0.0,
            roughness: 0.3,
            emissive: [1.0, 0.7, 0.3],
            emissiveIntensity: 2.0,
          },
        })
        .unwrap();

      world.spawn(
        { component: Transform, data: { pos: [0, 0, 0], scale: [0.6, 0.6, 0.6] } },
        { component: MeshFilter, data: { assetHandle: sphereMesh } },
        { component: MeshRenderer, data: { materials: [emissiveMat] } },
      );
      world.spawn({
        component: DirectionalLight,
        data: { direction: [-0.4, -0.6, -0.7], color: [1, 1, 1], intensity: 1.5 },
      });
      world.spawn(
        { component: Transform, data: { pos: [0, 0, 4] } },
        {
          component: Camera,
          data: {
            ...perspective({ fov: Math.PI / 4, aspect: 128 / 96 }),
            tonemap: TONEMAP_REINHARD_EXTENDED,
            bloom: BLOOM_ENABLED,
            bloomThreshold: 1.0,
            bloomIntensity: 1.0,
          },
        },
      );
      world.update(1 / 60);

      const lease = renderer.attach(world).unwrap();
      const receipts = [];
      for (let i = 0; i < 6; i++) {
        const receipt = renderer.draw({ source: lease, sampleTimeSeconds: (i + 1) / 60 }).unwrap();
        const done = await receipt.completed;
        expect(done.ok).toBe(true);
        receipts.push(receipt);
      }

      const caps = renderer.inspect().capabilities;
      const latestReceipt = receipts[receipts.length - 1];
      const firstReceipt = receipts[0];
      expect(latestReceipt).toBeDefined();
      expect(firstReceipt).toBeDefined();
      if (latestReceipt === undefined || firstReceipt === undefined) return;
      const latestObs = (await renderer.observe(latestReceipt, { include: ['timings'] })).unwrap();
      expect(latestObs.timings).toBeDefined();

      if (caps.timestampQuery) {
        expect(latestObs.timings?.status).toBe('complete');
        if (latestObs.timings?.status === 'complete') {
          const frame = latestObs.timings.frame;
          expect(frame.measuredPassCount).toBeGreaterThan(0);
          expect(Number.isFinite(frame.measuredPassNanoseconds)).toBe(true);
          expect(frame.measuredPassNanoseconds).toBeGreaterThanOrEqual(0);
          const measuredNames = frame.passes
            .filter((p) => p.status === 'measured')
            .map((p) => p.passName);
          const bloomNames = measuredNames.filter((name) => name.startsWith('bloom-'));
          for (const expectedName of EXPECTED_BLOOM_TIMING_PASSES) {
            expect(bloomNames).toContain(expectedName);
          }
          // When no post-tonemap LDR pass exists, bloom composite is folded into standard-tonemap.
          expect(measuredNames).toContain('standard-tonemap');
        }
        // Receipt 0 was evicted by retentionFrames: 4 after 6 frames.
        const evictedObs = (
          await renderer.observe(firstReceipt, { include: ['timings'] })
        ).unwrap();
        expect(evictedObs.timings?.status).toBe('failed');
        if (evictedObs.timings?.status === 'failed') {
          expect(evictedObs.timings.error.code).toBe('timing-retention-expired');
          expect(evictedObs.timings.latestKnownGood?.frameId).toBe(latestReceipt.frameId);
        }
      } else {
        expect(latestObs.timings?.status).toBe('unavailable');
      }
    } finally {
      await renderer.dispose();
    }
  });
});
