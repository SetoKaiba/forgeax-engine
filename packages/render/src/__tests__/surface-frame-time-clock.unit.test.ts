import { World } from '@forgeax/engine-ecs';
import { createBoxGeometry } from '@forgeax/engine-geometry';
import { RhiNullQueue, rhi } from '@forgeax/engine-rhi-null';
import { registerPropagateTransforms, Transform } from '@forgeax/engine-scene';
import { describe, expect, it, vi } from 'vitest';
import { prepareRuntimeMaterialTemplate } from '../../../assets-runtime/src/__tests__/fixtures/runtime-material';
import { prepareShaderProgramCompiler } from '../../../shader-compiler/src/program';
import { createRenderer } from '../assembly/factory';
import { validateRenderProfile } from '../assembly/renderer-profile';
import {
  ANTIALIAS_TAA,
  Camera,
  DirectionalLight,
  MeshFilter,
  MeshRenderer,
  MotionBlur,
} from '../components';
import { Materials } from '../materials';
import { DEFAULT_STANDARD_PROFILE } from '../pipeline/standard-profile';
import { VIEW_UNIFORM_BYTES } from '../record/view-ubo';
import { renderLifecycleManifestUrl } from './shader-manifest-fixture';

describe('SurfaceInput.frameTime clock authority (#10)', () => {
  it('validates surfaceFrameTimeClock profile values and leaves default omitted (sample)', () => {
    expect(DEFAULT_STANDARD_PROFILE.surfaceFrameTimeClock).toBeUndefined();
    expect(validateRenderProfile(DEFAULT_STANDARD_PROFILE)).toBeUndefined();
    expect(
      validateRenderProfile({ ...DEFAULT_STANDARD_PROFILE, surfaceFrameTimeClock: 'sample' }),
    ).toBeUndefined();
    expect(
      validateRenderProfile({
        ...DEFAULT_STANDARD_PROFILE,
        surfaceFrameTimeClock: 'world-elapsed',
      }),
    ).toBeUndefined();
    expect(
      validateRenderProfile({
        ...DEFAULT_STANDARD_PROFILE,
        surfaceFrameTimeClock: 'invalid' as unknown as 'sample',
      }),
    ).toContain('surfaceFrameTimeClock');
  });

  it('uses host sampleTimeSeconds by default and switches to ECS Time.elapsed when surfaceFrameTimeClock is world-elapsed', async () => {
    const guid = '019f0000-0000-7000-8000-0000000009a1';
    const installMaterial = await prepareRuntimeMaterialTemplate(
      guid,
      Materials.standard({ baseColor: [0.5, 0.6, 0.7, 1] }),
    );
    const renderer = await createRenderer(
      { width: 32, height: 32, getContext: () => null },
      undefined,
      { shaderManifestUrl: renderLifecycleManifestUrl(), prepareShaderProgramCompiler },
      {
        rhi,
        createShaderModule: rhi.createShaderModule,
        createShaderModuleImmediate: rhi.createShaderModuleImmediate,
      },
    );
    const viewFrameTimes: number[] = [];
    const originalWriteBuffer = RhiNullQueue.prototype.writeBuffer;
    const writeSpy = vi.spyOn(RhiNullQueue.prototype, 'writeBuffer').mockImplementation(function (
      this: RhiNullQueue,
      buffer,
      offset,
      data,
      dataOffset,
      size,
    ) {
      if (data instanceof Float32Array && data.byteLength === VIEW_UNIFORM_BYTES && offset === 0) {
        viewFrameTimes.push(data[291] ?? Number.NaN);
      }
      return originalWriteBuffer.call(this, buffer, offset, data, dataOffset, size);
    });
    const assets = renderer.assetRegistry;
    const world = new World({ assets });
    try {
      expect((await renderer.initialization).ok).toBe(true);
      const lease = renderer.attach(world).unwrap();
      installMaterial(assets);
      const material = (await assets.load(guid, 'material')).unwrap();
      const mesh = assets.create(createBoxGeometry(1, 1, 1).unwrap()).unwrap();
      registerPropagateTransforms(world);
      world
        .spawn(
          { component: Transform, data: { pos: [0, 0, 5] } },
          {
            component: Camera,
            data: { fov: 1, aspect: 1, near: 0.1, far: 30, antialias: ANTIALIAS_TAA },
          },
          {
            component: MotionBlur,
            data: { shutterAngle: 180, maxRadiusPixels: 16, sampleCount: 8 },
          },
        )
        .unwrap();
      world
        .spawn({
          component: DirectionalLight,
          data: { direction: [0, -1, 0], intensity: 1 },
        })
        .unwrap();
      world
        .spawn(
          { component: Transform, data: { pos: [0, 0, 0] } },
          { component: MeshFilter, data: { assetHandle: mesh } },
          { component: MeshRenderer, data: { materials: [material] } },
        )
        .unwrap();

      const drawReady = async (sampleTimeSeconds?: number) => {
        for (let attempt = 0; attempt < 20; attempt++) {
          viewFrameTimes.length = 0;
          const receipt = renderer
            .draw(
              sampleTimeSeconds === undefined
                ? { source: lease }
                : { source: lease, sampleTimeSeconds },
            )
            .unwrap();
          if (receipt.presentation === 'ready') return receipt;
          await new Promise((resolve) => setTimeout(resolve, 10));
        }
        throw new Error('renderer frame remained pending');
      };

      // Default profile (surfaceFrameTimeClock omitted / 'sample'): writes host sampleTimeSeconds into viewPayload[291].
      for (let step = 0; step < 5; step++) world.update(0.05).unwrap();
      const defaultSample = await drawReady(12_345.678);
      expect(defaultSample.presentation).toBe('ready');
      expect(viewFrameTimes.length).toBeGreaterThan(0);
      expect(viewFrameTimes.at(-1)).toBeCloseTo(Math.fround(12_345.678), 2);

      // Explicit 'sample' matches default baseline behavior.
      const baseProfile = renderer.inspect().profile;
      renderer.setProfile({ ...baseProfile, surfaceFrameTimeClock: 'sample' }).unwrap();
      world.update(0.05).unwrap();
      const explicitSample = await drawReady(12_345.678 + 1 / 60);
      expect(explicitSample.presentation).toBe('ready');
      expect(viewFrameTimes.at(-1)).toBeCloseTo(Math.fround(12_345.678 + 1 / 60), 2);

      // Opt-in ('world-elapsed'): writes ECS Time.elapsed into viewPayload[291] while keeping sampleTimeSeconds for temporal.
      renderer.setProfile({ ...baseProfile, surfaceFrameTimeClock: 'world-elapsed' }).unwrap();
      world.update(0.05).unwrap();
      const worldElapsedFirst = await drawReady(12_345.678 + 2 / 60);
      expect(worldElapsedFirst.presentation).toBe('ready');
      expect(viewFrameTimes.at(-1)).toBeCloseTo(0.35, 5);

      world.update(0.05).unwrap();
      const worldElapsedSecond = await drawReady(12_345.678 + 3 / 60);
      expect(worldElapsedSecond.presentation).toBe('ready');
      expect(viewFrameTimes.at(-1)).toBeCloseTo(0.4, 5);
      expect(renderer.inspect({ fields: ['temporal'] }).temporal?.resetReason).toBeUndefined();

      // Temporal (MotionBlur) still reacts to a real host sampleTimeSeconds hitch without polluting viewPayload[291].
      world.update(1 / 60).unwrap();
      const hitched = await drawReady(12_350.0);
      expect(hitched.presentation).toBe('ready');
      expect(viewFrameTimes.at(-1)).toBeCloseTo(0.4 + 1 / 60, 5);
      expect(renderer.inspect({ fields: ['temporal'] }).temporal?.resetReason).toBe(
        'time-discontinuity',
      );

      // Manual step mode (no sampleTimeSeconds): viewPayload[291] uses the exact same ECS Time.elapsed.
      world.update(0.05).unwrap();
      const manual = await drawReady();
      expect(manual.presentation).toBe('ready');
      expect(viewFrameTimes.at(-1)).toBeCloseTo(0.45 + 1 / 60, 5);

      lease.dispose();
    } finally {
      writeSpy.mockRestore();
      await renderer.dispose();
    }
  });
});
