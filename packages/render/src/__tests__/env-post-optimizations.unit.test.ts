import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { mat4, vec3 } from '@forgeax/engine-math';
import { RenderGraphBuilder } from '@forgeax/engine-render-graph';
import type { RhiDevice } from '@forgeax/engine-rhi';
import { rhi } from '@forgeax/engine-rhi-null';
import { ok } from '@forgeax/engine-types';
import { beforeAll, describe, expect, it } from 'vitest';
import { DeviceScope } from '../device/device-scope';
import { selectEnvironment } from '../environment/frame';
import {
  atmosphereViewKey,
  releaseAtmosphere,
  retainAtmosphere,
  settleAtmospherePublish,
} from '../environment/storage';
import {
  type AtmosphereVisibility,
  atmosphereCloudVisibilityKey,
  atmosphereVisibilityDirty,
  stageAtmosphereCloudVisibility,
} from '../environment/visibility';
import { bloomFilterComputeSource, writeBloomComputeParams } from '../pipeline/bloom-compute';
import {
  deviceSupportsShaderFloat16,
  promoteSsaoWgslToFloat16,
  promoteStandardOutputV2WgslToFloat16,
} from '../pipeline/shader-f16';
import { prepareStandardLighting } from '../pipeline/standard-lighting/prepare';
import { deriveStandardTopologyInput } from '../pipeline/standard-lighting/topology';
import { standardPipeline } from '../pipeline/standard-pipeline';
import { DEFAULT_STANDARD_PROFILE, STANDARD_PIPELINE_ID } from '../pipeline/standard-profile';
import { ssaoHalfResolutionRequested } from '../pipeline/standard-screen-ssao';
import { resolveRenderQualityBudgets } from '../quality';
import { SkyPass } from '../record/gpu-pass-timing/sky-pass-names';
import type { RenderPipelineFrame, RenderPipelineTopology } from '../render-pipeline';
import { earthAtmosphere } from './atmosphere-fixture';
import { selectTestStandardClusterTransport } from './cluster-test-abi';

let nullDevice: RhiDevice;

beforeAll(async () => {
  const adapter = await rhi.requestAdapter();
  if (!adapter.ok) throw adapter.error;
  const device = await adapter.value.requestDevice();
  if (!device.ok) throw device.error;
  nullDevice = device.value;
});

function buildTopology(overrides: Partial<RenderPipelineTopology> = {}): RenderPipelineTopology {
  return {
    pipelineId: STANDARD_PIPELINE_ID,
    standardProfile: DEFAULT_STANDARD_PROFILE,
    config: { ambientOcclusion: { enabled: true, method: 'ssao' } },
    surface: {
      width: 640,
      height: 360,
      storageFormat: 'bgra8unorm',
      viewFormat: 'bgra8unorm-srgb',
    },
    temporal: { taa: false, motionBlur: false },
    camera: {
      tonemap: 'aces-filmic',
      antialias: 'none',
      bloom: 'on',
      bloomIntensity: 0.5,
    },
    shadow: {
      directional: { mapSize: 64, cascadeCount: 1 },
      spotMapSize: 64,
      pointCount: 0,
      pointFaceSize: 64,
      spotCount: 0,
    },
    lane: {
      compute: true,
      storageBuffer: true,
      storageTexture: true,
      multisample: true,
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 64,
    },
    featureTopologySignature: 'none',
    gpuDrivenTopologySignature: '',
    opaque: { lane: 'forward', lateOcclusion: false },
    ...overrides,
  };
}

function compileStandardGraph(topology: RenderPipelineTopology) {
  const prepared = prepareStandardLighting({
    directional: undefined,
    local: [{ kind: 'point' as const, shadowed: false, position: vec3.create(0, 0, -4), range: 2 }],
    view: mat4.lookAt(mat4.create(), [0, 0, 0], [0, 0, -1], [0, 1, 0]),
    projection: mat4.perspective(mat4.create(), Math.PI / 3, 1, 0.1, 100),
    near: 0.1,
    far: 100,
    grid: { x: 4, y: 3, z: 4 },
    lightCount: DEFAULT_STANDARD_PROFILE.lightCount,
    renderPath: 'forward',
  });
  if (!prepared.ok) throw prepared.error;
  const transport = selectTestStandardClusterTransport(
    { compute: true, storageBuffer: true, membershipPipelineReady: true },
    prepared.value,
  );
  if (!transport.ok) throw transport.error;
  const standardLighting = deriveStandardTopologyInput({
    kind: 'clustered',
    prepared: prepared.value,
    transport: transport.value,
  });
  if (!standardLighting.ok) throw standardLighting.error;
  const graph = new RenderGraphBuilder<RenderPipelineFrame>();
  const built = standardPipeline.build(
    {
      graph,
      standardLighting: standardLighting.value,
      contributeFeatures: () => ok(undefined),
      projectGpuDriven: () => ok(undefined),
    },
    topology,
  );
  if (!built.ok) throw built.error;
  return graph.compile({ device: nullDevice, surfaceSize: { width: 640, height: 360 } }).unwrap();
}

describe('Atmosphere cloud visibility dirty tracking (Tier 1)', () => {
  function cloudFrame(frameParams: Uint8Array, generation = 1) {
    const cloudView = { id: 'cloud-shadow-view' } as unknown as NonNullable<
      AtmosphereVisibility['cloud']
    >;
    const visibility: AtmosphereVisibility = {
      cloud: cloudView,
    };
    const frameState = {
      pendingAtmospherePublish: undefined as (() => void) | undefined,
      viewFeatures: {
        work: {
          plans: [
            {
              featureIdentity: 'forgeax.cloud-layer',
              generation,
              signature: 'sig-1',
              plan: {
                passes: [
                  {
                    kind: 'raster',
                    name: SkyPass.cloudShadow,
                    draws: [{ program: 'cloud-shadow-prog' }],
                  },
                ],
                resources: [
                  {
                    kind: 'fullscreen-program',
                    name: 'cloud-shadow-prog',
                    source: 'fn fs() {}',
                    frameParams,
                  },
                ],
              },
            },
          ],
        },
      },
    };
    const frame = { frameState } as unknown as RenderPipelineFrame;
    return {
      frame,
      visibility,
      settle: (submitted: boolean) => settleAtmospherePublish(frameState, submitted),
    };
  }

  it('skips redundant atmosphere LUT updates when cloud shadow inputs stay constant after submit', () => {
    const bytes = new Uint8Array([1, 2, 3, 4]);
    const { frame, visibility, settle } = cloudFrame(bytes);
    const key1 = atmosphereCloudVisibilityKey(frame, visibility);
    expect(key1).toBeDefined();
    expect(atmosphereVisibilityDirty(frame, visibility)).toBe(true);

    // Aborted submit drops staged publication so the next frame retries cleanly.
    stageAtmosphereCloudVisibility(frame, visibility);
    settle(false);
    expect(atmosphereVisibilityDirty(frame, visibility)).toBe(true);

    // Accepted submit commits the cloud shadow key.
    stageAtmosphereCloudVisibility(frame, visibility);
    settle(true);
    expect(atmosphereVisibilityDirty(frame, visibility)).toBe(false);

    // Mutating cloud shadow parameters immediately marks it dirty again.
    bytes[2] = 99;
    expect(atmosphereCloudVisibilityKey(frame, visibility)).not.toBe(key1);
    expect(atmosphereVisibilityDirty(frame, visibility)).toBe(true);
  });
});

describe('Atmosphere sky-view observer position quantization (Tier 3)', () => {
  it('preserves exact position by default (0 m) and quantizes only sky table when > 0', () => {
    const scope = DeviceScope.create(99, 'atmo-quant-test');
    const runtime = { device: nullDevice, deviceScope: scope };
    const env = selectEnvironment({
      environments: [
        { kind: 'atmosphere', entityKey: 1, sourceKey: 'sky', atmosphere: earthAtmosphere },
      ],
      fogs: [],
      suns: [{ entityKey: 2, direction: [0, 1, 0], color: [1, 1, 1], intensity: 100000 }],
    }).unwrap();
    const retained = retainAtmosphere(runtime, env);
    try {
      const frameAt = (x: number, y: number, z: number) => {
        const world = mat4.fromTranslation(mat4.create(), [x, y, z]);
        return {
          runtime,
          camera: {
            position: [x, y, z],
            world,
            projection: 'perspective',
            fov: Math.PI / 3,
            aspect: 16 / 9,
            near: 0.1,
            far: 1000,
          },
          frameState: { environmentFrame: env },
        } as unknown as RenderPipelineFrame;
      };
      const a = frameAt(10.1, 2.0, -4.1);
      const b = frameAt(10.3, 2.1, -3.9);
      const c = frameAt(16.0, 2.0, -4.1);

      // Default (quantization = 0) distinguishes sub-meter motion.
      expect(atmosphereViewKey(a, 'sky', 0)).not.toBe(atmosphereViewKey(b, 'sky', 0));
      expect(atmosphereViewKey(a, 'sky')).toBe(atmosphereViewKey(a, 'sky', 0));

      // Quantized sky-view (step = 4 m) collapses sub-step jitter and invalidates across step boundary.
      expect(atmosphereViewKey(a, 'sky', 4)).toBe(atmosphereViewKey(b, 'sky', 4));
      expect(atmosphereViewKey(a, 'sky', 4)).not.toBe(atmosphereViewKey(c, 'sky', 4));

      // Aerial LUT remains unquantized regardless of sky quantization setting.
      expect(atmosphereViewKey(a, 'aerial', 4)).not.toBe(atmosphereViewKey(b, 'aerial', 4));
    } finally {
      releaseAtmosphere(runtime);
      retained.release();
      scope.dispose();
    }
  });
});

describe('Half-resolution SSAO graph topology (Tier 3)', () => {
  it('keeps full-res SSAO by default and emits ssao-half + bilateral upsample when resolutionScale <= 0.5', async () => {
    const defaultTopology = buildTopology();
    expect(ssaoHalfResolutionRequested(defaultTopology)).toBe(false);

    const mediumQuality = resolveRenderQualityBudgets({
      resolution: 'high',
      shadows: 'high',
      ambientOcclusion: 'medium',
      reflections: 'high',
      volumetrics: 'high',
      shading: 'high',
    });
    expect(mediumQuality.ambientOcclusion.resolutionScale).toBe(0.5);

    const halfTopology = buildTopology({
      standardProfile: { ...DEFAULT_STANDARD_PROFILE, quality: mediumQuality },
      forwardDirectionalShadow: {
        mode: 'screen',
        ambientOcclusion: true,
        directional: true,
        contact: false,
      },
    });
    expect(ssaoHalfResolutionRequested(halfTopology)).toBe(true);

    const compiled = compileStandardGraph(halfTopology);
    try {
      const info = compiled.inspect();
      const names = info.passes.map((p) => p.name);
      expect(names).toContain('ssao-half');
      expect(names).toContain('ssao-calc');
      expect(names.indexOf('ssao-half')).toBeLessThan(names.indexOf('ssao-calc'));
      expect(info.resources.find((r) => r.label === 'ssao-half')?.descriptor).toMatchObject({
        format: 'rgba16float',
        width: 320,
        height: 180,
      });
      expect(info.resources.find((r) => r.label === 'ssao-calc')?.descriptor).toMatchObject({
        format: 'r8unorm',
        width: 640,
        height: 360,
      });
    } finally {
      (await compiled.retire()).unwrap();
    }
  });
});

describe('Bloom shared-memory compute weight parity and Tier 2 f16 helpers', () => {
  it('matches BloomDraw.writeWeights across level counts and radii with unit total gain', () => {
    for (const levelCount of [3, 4, 5]) {
      for (const radius of [0, 0.25, 0.5, 0.85, 1]) {
        const staging = new Float32Array(levelCount * 64);
        writeBloomComputeParams(staging, levelCount, radius);
        let weightSum = 0;
        const scale = 1 - 2 * radius;
        const sum = levelCount * (1 - 0.1 * (levelCount - 1));
        for (let level = 0; level < levelCount; level++) {
          const base = level * 64;
          const expectedWeight =
            ((1 - 0.2 * level) * scale + 1.2 * radius) / (sum * scale + 1.2 * levelCount * radius);
          expect(staging[base]).toBe(level);
          expect(staging[base + 1]).toBeCloseTo(expectedWeight, 6);
          expect(staging[base + 2]).toBe(level + 1 < levelCount ? 1 : 0);
          weightSum += staging[base + 1] ?? 0;
        }
        expect(weightSum).toBeCloseTo(1, 5);
      }
    }
  });

  it('emits f32 bloom compute by default and enable f16 only when requested', () => {
    const f32 = bloomFilterComputeSource(false);
    const f16 = bloomFilterComputeSource(true);
    expect(f32).not.toContain('enable f16;');
    expect(f32).toContain('array<vec4<f32>, 108>');
    expect(f16).toContain('enable f16;');
    expect(f16).toContain('array<vec4<f16>, 108>');
    expect(f16).toContain('array<vec4<f16>, 608>');
  });

  it('promotes real SSAO and Standard Output V2 WGSL while ignoring stub shaders', () => {
    expect(deviceSupportsShaderFloat16(nullDevice)).toBe(false);
    expect(
      deviceSupportsShaderFloat16({
        features: new Set(['shader-f16']) as unknown as RhiDevice['features'],
      }),
    ).toBe(true);

    const stub = '@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }';
    expect(promoteSsaoWgslToFloat16(stub)).toBe(stub);
    expect(promoteStandardOutputV2WgslToFloat16(stub)).toBe(stub);

    const ssaoRaw = readFileSync(resolve('packages/shader/src/hdrp-ssao.wgsl'), 'utf8');
    const ssaoF16 = promoteSsaoWgslToFloat16(ssaoRaw);
    expect(ssaoF16.startsWith('enable f16;\n')).toBe(true);
    expect(ssaoF16).toContain('vec3<f16>');

    const outputRaw = readFileSync(resolve('packages/shader/src/standard-output-v2.wgsl'), 'utf8');
    const outputF16 = promoteStandardOutputV2WgslToFloat16(outputRaw);
    expect(outputF16.startsWith('enable f16;\n')).toBe(true);
    expect(outputF16).toContain('vec3<f16>');
  });
});
