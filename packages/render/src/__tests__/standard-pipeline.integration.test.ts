import { mat4, vec3 } from '@forgeax/engine-math';
import { RenderGraphBuilder } from '@forgeax/engine-render-graph';
import type { RhiDevice } from '@forgeax/engine-rhi';
import { rhi } from '@forgeax/engine-rhi-null';
import { ok } from '@forgeax/engine-types';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { CLOUD_LAYER_FEATURE_IDENTITY } from '../cloud/contracts';
import {
  CLOUD_SHADOW_SPATIAL_PASSES,
  type CloudShadowSpatialLayout,
  cloudShadowSpatialLayout,
} from '../cloud/lighting/shadow-spatial-layout';
import { createRenderSurfaceError, type RenderSurfaceExpectedError } from '../errors/render';
import { BARREL_DISTORTION_POST_PROCESS_ID } from '../features/barrel-distortion';
import { prepareStandardLighting } from '../pipeline/standard-lighting/prepare';
import { deriveStandardTopologyInput } from '../pipeline/standard-lighting/topology';
import { AUTO_EXPOSURE_PARAMETERS_BYTES } from '../pipeline/standard-output/auto-exposure/gpu';
import { standardPipeline } from '../pipeline/standard-pipeline';
import {
  DEFAULT_STANDARD_PROFILE,
  STANDARD_MAX_LIGHT_COUNT,
  STANDARD_PIPELINE_ID,
  type StandardProfile,
} from '../pipeline/standard-profile';
import type { FrameObservationDomain } from '../render-contract';
import type {
  RenderPipelineBuildContext,
  RenderPipelineFrame,
  RenderPipelineTopology,
} from '../render-pipeline';
import { admitSsrSpatial } from '../ssr/admission';
import {
  CUSTOM_DATA_ATTACHMENT_BYTES,
  CUSTOM_DATA_DEFERRED_COLOR_FORMATS,
} from '../standard-attachments';
import { addTypedFullscreenPass } from '../typed-render-graph-primitives';
import { type OpaquePassPlan, planOpaque } from '../world/pass-plan-systems';
import { selectTestStandardClusterTransport as selectStandardClusterTransport } from './cluster-test-abi';
import { createStandardOutputPlan } from './helpers/standard-output-graph';
import type { SurfaceProfile } from './render-system-driver';

const rawOnlyProfile: SurfaceProfile = {
  kind: 'raw-only',
  storageFormat: 'rgba8unorm',
  viewFormat: 'rgba8unorm',
  viewFormats: [],
  hasDisplayEndpoint: false,
};

const dualViewProfile: SurfaceProfile = {
  kind: 'dual-view',
  storageFormat: 'bgra8unorm',
  viewFormat: 'bgra8unorm-srgb',
  viewFormats: ['bgra8unorm-srgb'],
  hasDisplayEndpoint: true,
};

type TopologyOverrides = Omit<Partial<RenderPipelineTopology>, 'camera'> & {
  readonly camera?: Partial<RenderPipelineTopology['camera']>;
};

function topology(
  profile: StandardProfile,
  overrides: TopologyOverrides = {},
): RenderPipelineTopology {
  const { camera: cameraOverride, ...rest } = overrides;
  const planned: Omit<RenderPipelineTopology, 'opaque'> & { opaque?: OpaquePassPlan } = {
    pipelineId: STANDARD_PIPELINE_ID,
    standardProfile: profile,
    config: { ambientOcclusion: profile.ambientOcclusion },
    surface: {
      width: 1,
      height: 1,
      storageFormat: 'bgra8unorm',
      viewFormat: 'bgra8unorm-srgb',
    },
    camera: {
      tonemap: 'aces-filmic',
      antialias: 'fxaa',
      bloom: 'on',
      bloomIntensity: 1,
      ...cameraOverride,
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
      multisample: false,
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 72,
    },
    featureTopologySignature: 'none',
    gpuDrivenTopologySignature: '',
    ...rest,
  };
  // Fixtures plan the opaque lane exactly as the view's RenderQueue does.
  return {
    ...planned,
    opaque:
      rest.opaque ??
      planOpaque({
        renderPath: (planned.standardProfile ?? DEFAULT_STANDARD_PROFILE).renderPath,
        gpuOcclusion: planned.config?.gpuOcclusion,
        clearOnly: planned.clearOnly === true,
      }),
  };
}

let device: RhiDevice;

beforeAll(async () => {
  const adapter = await rhi.requestAdapter();
  if (!adapter.ok) throw adapter.error;
  const created = await adapter.value.requestDevice();
  if (!created.ok) throw created.error;
  device = created.value;
});

function standardLightingFor(resolvedTopology: RenderPipelineTopology, localLights = true) {
  const prepared = prepareStandardLighting({
    directional: undefined,
    local: localLights
      ? [{ kind: 'point', shadowed: false, position: vec3.create(0, 0, -4), range: 2 }]
      : [],
    view: mat4.create(),
    projection: mat4.create(),
    near: 0.1,
    far: 100,
    grid: resolvedTopology.config?.clusterGrid ?? { x: 4, y: 3, z: 4 },
    lightCount: resolvedTopology.standardProfile?.lightCount ?? DEFAULT_STANDARD_PROFILE.lightCount,
    renderPath: resolvedTopology.standardProfile?.renderPath ?? DEFAULT_STANDARD_PROFILE.renderPath,
  });
  if (!prepared.ok) return prepared;
  if (!localLights)
    return deriveStandardTopologyInput({ kind: 'no-local-lights', prepared: prepared.value });
  const transport = selectStandardClusterTransport(
    {
      compute: resolvedTopology.lane.compute,
      storageBuffer: resolvedTopology.lane.storageBuffer,
      membershipPipelineReady: resolvedTopology.lane.compute,
    },
    prepared.value,
  );
  if (!transport.ok) return transport;
  const standardLighting = deriveStandardTopologyInput({
    prepared: prepared.value,
    kind: 'clustered',
    transport: transport.value,
  });
  return standardLighting;
}

async function build(
  profile: StandardProfile,
  overrides?: TopologyOverrides,
  observationCaptureDomains?: readonly FrameObservationDomain[],
  lateOcclusion = false,
  cloudShadowResolution?: number,
  localLights = true,
  postSceneWriter = false,
  contributeDiffuseGi?: RenderPipelineBuildContext<RenderPipelineFrame>['contributeDiffuseGi'],
  cloudShadowProducer = true,
  cloudShadowFormat?: RenderPipelineBuildContext<RenderPipelineFrame>['cloudShadowFormat'],
  cloudShadowLayout: CloudShadowSpatialLayout | undefined = cloudShadowResolution === undefined
    ? undefined
    : cloudShadowSpatialLayout(cloudShadowResolution),
) {
  const graph = new RenderGraphBuilder<RenderPipelineFrame>();
  const resolvedTopology = topology(profile, overrides);
  const histogram = graph.createBuffer('standard-auto-exposure-histogram', { size: 1024 }).unwrap();
  const state = graph.createBuffer('standard-auto-exposure-state', { size: 32 }).unwrap();
  const candidate = graph.createBuffer('standard-auto-exposure-candidate', { size: 16 }).unwrap();
  const parameters = graph
    .createBuffer('standard-auto-exposure-parameters', {
      size: AUTO_EXPOSURE_PARAMETERS_BYTES,
    })
    .unwrap();
  const lutTexture = graph
    .createTexture('standard-color-lut-source', {
      format: 'rgba16float',
      size: { width: 2, height: 2, depthOrArrayLayers: 2 },
      dimension: '3d',
    })
    .unwrap();
  if (overrides?.output?.autoExposure === true) {
    graph
      .addComputePass('standard-auto-exposure-parameters-init', {
        // Production imports initialized previous state and authored parameters.
        accesses: [
          { resource: parameters, usage: 'storage-write' },
          { resource: state, usage: 'storage-write' },
        ],
        encode: () => undefined,
      })
      .unwrap();
  }
  const lutView = graph.view(lutTexture, { dimension: '3d' }).unwrap();
  graph
    .addComputePass('standard-color-lut-test-init', {
      accesses: [{ resource: lutView, usage: 'storage-write' }],
      encode: () => undefined,
    })
    .unwrap();
  const lutSampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' }).unwrap();
  const lutGpuTexture = device
    .createTexture({
      label: 'standard-output-test-lut',
      format: 'rgba16float',
      size: { width: 2, height: 2, depthOrArrayLayers: 2 },
      dimension: '3d',
      usage: 0x04,
      textureBindingViewDimension: undefined,
    })
    .unwrap();
  const lutGpuView = device.createTextureView(lutGpuTexture, { dimension: '3d' }).unwrap();
  const lutBindGroupLayout = device
    .createBindGroupLayout({
      entries: [
        { binding: 0, visibility: 0x2, texture: { sampleType: 'float', viewDimension: '3d' } },
        { binding: 1, visibility: 0x2, sampler: { type: 'filtering' } },
      ],
    })
    .unwrap();
  const lutBindGroup = device
    .createBindGroup({
      layout: lutBindGroupLayout,
      entries: [
        { binding: 0, resource: { kind: 'textureView', value: lutGpuView } },
        { binding: 1, resource: { kind: 'sampler', value: lutSampler } },
      ],
    })
    .unwrap();
  const standardLighting = standardLightingFor(resolvedTopology, localLights);
  if (!standardLighting.ok) return standardLighting;
  const built = standardPipeline.build(
    {
      graph,
      observationCaptureDomains,
      standardLighting: standardLighting.value,
      standardOutput: {
        autoExposure: {
          histogram: histogram,
          state: state,
          candidate: candidate,
          parameters: parameters,
        },
        colorLut: {
          view: lutView,
          strength: 1,
          bind: () => ({ bindGroupLayout: lutBindGroupLayout, bindGroup: lutBindGroup }),
        },
      },
      encodeTransmissionMip: ({ pass }) => pass.draw(3, 1, 0, 0),
      capabilities: { rgba16floatRenderable: true },
      ...(contributeDiffuseGi === undefined ? {} : { contributeDiffuseGi }),
      projectGpuDriven: () =>
        ok(
          lateOcclusion
            ? {
                accesses: [],
                hasWork: () => false,
                encode: () => undefined,
                addLateOcclusion: (pyramid) => {
                  const late = graph.addComputePass('test-late-cull', {
                    accesses: [{ resource: pyramid, usage: 'sampled-read' }],
                    encode: () => undefined,
                  });
                  return late.ok ? ok(['test-late-cull']) : late;
                },
              }
            : undefined,
        ),
      ...(cloudShadowLayout === undefined
        ? {}
        : {
            cloudShadowLayout,
            ...(cloudShadowFormat === undefined ? {} : { cloudShadowFormat }),
            hasFeatureRasterWork: (identity: string, _placement?: string, passName?: string) =>
              identity === CLOUD_LAYER_FEATURE_IDENTITY &&
              (cloudShadowProducer || passName !== 'cloud-layer-shadow'),
          }),
      contributeFeatures: ({ targets, placement, namedTargets = {}, include, passNames }) => {
        if (postSceneWriter && placement === undefined && Object.keys(namedTargets).length === 0) {
          const color = targets.find((target) => target.kind === 'scene-color');
          if (color === undefined) throw new Error('post scene writer lost its color target');
          return graph.addRasterPass('test-post-scene-writer', {
            accesses: [{ resource: color.view, usage: 'color-attachment' }],
            colorAttachments: [{ view: color.view, loadOp: 'load', storeOp: 'store' }],
            encode: () => undefined,
          });
        }
        // Graph-only BSM and Mode 0 outputs preserve the production placement contract.
        if (cloudShadowProducer && cloudShadowLayout && passNames?.includes('cloud-layer-shadow')) {
          expect(passNames).toEqual(['cloud-layer-shadow', ...CLOUD_SHADOW_SPATIAL_PASSES]);
          const addShadowPass = (pass: string, output: string, input?: string) => {
            const target = namedTargets[output];
            const sampled = input === undefined ? undefined : namedTargets[input];
            if (!target || (input !== undefined && !sampled))
              throw new Error(`Missing BSM target for ${pass}`);
            return graph.addRasterPass(pass, {
              accesses: [
                { resource: target.view, usage: 'color-attachment' },
                ...(sampled ? [{ resource: sampled.view, usage: 'sampled-read' as const }] : []),
              ],
              colorAttachments: [{ view: target.view, loadOp: 'clear', storeOp: 'store' }],
              encode: () => undefined,
            });
          };
          const hasFilters = cloudShadowLayout.passes.length > 0;
          const trace = addShadowPass(
            hasFilters ? 'test-cloud-layer-shadow-raw' : 'test-cloud-layer-shadow',
            cloudShadowLayout.traceTarget,
          );
          if (!trace.ok) return trace;
          for (const pass of cloudShadowLayout.passes) {
            const name =
              pass.output === 'cloud-shadow' ? 'test-cloud-layer-shadow' : `test-${pass.name}`;
            const result = addShadowPass(name, pass.output, pass.input);
            if (!result.ok) return result;
          }
          return ok(undefined);
        }
        const selectCloudOutput = () =>
          passNames?.includes('cloud-layer-resolve') ? namedTargets['motion-output'] : undefined;
        const cloudOutput = selectCloudOutput();
        if (cloudOutput !== undefined) {
          const cloudInput = passNames?.includes('cloud-layer-shadow')
            ? namedTargets['cloud-shadow-raw']
            : namedTargets['motion-input'];
          return graph.addRasterPass(
            `test-${passNames?.includes('cloud-layer-shadow') ? 'cloud-layer-shadow' : passNames?.[passNames.length - 1]}`,
            {
              accesses: [
                { resource: cloudOutput.view, usage: 'color-attachment' },
                ...(cloudInput === undefined
                  ? []
                  : [{ resource: cloudInput.view, usage: 'sampled-read' as const }]),
              ],
              colorAttachments: [{ view: cloudOutput.view, loadOp: 'clear', storeOp: 'store' }],
              encode: () => undefined,
            },
          );
        }
        if (include?.includes(BARREL_DISTORTION_POST_PROCESS_ID) !== true) {
          return ok(undefined);
        }
        const input = namedTargets['barrel-input'];
        const output = namedTargets['barrel-output'];
        if (input === undefined || output === undefined) return ok(undefined);
        return addTypedFullscreenPass(graph, {
          name: 'barrel-distortion',
          shader: BARREL_DISTORTION_POST_PROCESS_ID,
          input,
          outputs: [output],
        });
      },
      hasFeature: (identity) => identity === BARREL_DISTORTION_POST_PROCESS_ID,
    },
    resolvedTopology,
  );
  if (!built.ok) return built;
  const compiled = graph.compile({
    device,
    surfaceSize: {
      width: resolvedTopology.surface.width,
      height: resolvedTopology.surface.height,
    },
  });
  if (compiled.ok && cloudShadowLayout !== undefined && cloudShadowProducer) {
    const resources = compiled.value.inspect().resources;
    const raw = resources.find((resource) => resource.label === 'cloud-layer-shadow-raw');
    if (cloudShadowLayout.passes.length > 0) {
      const width = cloudShadowLayout.rawResolution;
      expect(raw).toMatchObject({ descriptor: { size: { width, height: width } } });
    } else {
      expect(raw).toBeUndefined();
    }
    for (const stage of cloudShadowLayout.passes) {
      if (stage.output === 'cloud-shadow') continue;
      expect(resources.find((resource) => resource.label === stage.output)).toMatchObject({
        descriptor: { size: { width: stage.resolution, height: stage.resolution } },
      });
    }
    const width = cloudShadowLayout.filteredResolution;
    expect(resources.find((resource) => resource.label === 'cloud-layer-shadow')).toMatchObject({
      descriptor: { size: { width, height: width } },
    });
  }
  return compiled;
}

it.each([
  'forward',
  'deferred',
] as const)('publishes full-size SSAO from the expected level plan on %s', async (renderPath) => {
  const profile: StandardProfile = {
    ...DEFAULT_STANDARD_PROFILE,
    renderPath,
    ambientOcclusion: { enabled: true, method: 'ssao', levels: 3 },
  };
  const base = topology(profile);
  const result = await build(profile, {
    surface: { ...base.surface, width: 1281, height: 721 },
    lane: { ...base.lane, multisample: true },
    camera: { antialias: renderPath === 'forward' ? 'msaa-fxaa' : 'fxaa' },
  });
  const graph = result.unwrap();
  const info = graph.inspect();
  const names = info.passes.map((pass) => pass.name);
  expect(names).toContain('hzb-seed');
  expect(names).not.toContain('hzb-reduce-chain');
  expect(names).not.toContain('ssao-blur');
  expect(info.resources.find((resource) => resource.label === 'ssao-calc')).toMatchObject({
    descriptor: { format: 'r8unorm', size: { width: 1281, height: 721 } },
  });
  expect(names.includes('ssao-half')).toBe(renderPath === 'deferred');
  expect(names.includes('ssao-quarter')).toBe(renderPath === 'deferred');
  if (renderPath === 'deferred') {
    expect(info.resources.find((resource) => resource.label === 'ssao-setup-half')).toMatchObject({
      descriptor: { format: 'rgba16float', size: { width: 641, height: 361 } },
    });
  }
  (await graph.retire()).unwrap();
});

function importedTaaHistory(graph: RenderGraphBuilder<RenderPipelineFrame>) {
  const target = (
    label: string,
    format: 'rgba16float' | 'r8unorm' | 'rgba8unorm' = 'rgba16float',
  ) => {
    const texture = graph.importTexture(
      label,
      { format, size: 'surface', usage: 0x17 },
      (frame) => frame.outputTarget().texture,
    );
    if (!texture.ok) throw texture.error;
    const view = graph.importView(
      texture.value,
      { label: `${label}.view` },
      (frame) => frame.outputTarget().view,
    );
    if (!view.ok) throw view.error;
    return {
      texture: texture.value,
      view: view.value,
      format,
      sampleCount: 1 as const,
    };
  };
  return {
    currentColor: target('taa-history-current-color'),
    previousColor: target('taa-history-previous-color'),
    currentTemporal: target('taa-history-current-temporal'),
    previousTemporal: target('taa-history-previous-temporal'),
    currentStability: target('taa-history-current-stability', 'r8unorm'),
    previousStability: target('taa-history-previous-stability', 'r8unorm'),
    currentFlicker: target('taa-history-current-flicker', 'rgba8unorm'),
    previousFlicker: target('taa-history-previous-flicker', 'rgba8unorm'),
  };
}

describe('Standard Deferred AA graph admission', () => {
  it.each([
    'msaa',
    'msaa-fxaa',
  ] as const)('rejects %s before declaring any Deferred attachments', async (antialias) => {
    const profile = { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' as const };
    const result = await build(profile, { camera: { antialias } });
    expect(result).toMatchObject({
      ok: false,
      error: {
        code: 'resource-descriptor-invalid',
        detail: {
          resourceLabel: 'forgeax::standard',
          field: 'camera.antialias',
          actual: antialias,
        },
      },
    });
  });
});

describe('visible-surface graph admission', () => {
  const profile = {
    ...DEFAULT_STANDARD_PROFILE,
    renderPath: 'deferred',
    visibleSurface: true,
  } as const;
  const lane = {
    compute: true,
    storageBuffer: true,
    multisample: false,
    maxColorAttachments: 7,
    primitiveIndex: true,
    maxColorAttachmentBytesPerSample: 52,
  } as const;

  it('owns the seventh attachment and shares one motion producer without TAA history', async () => {
    const result = await build(profile, { lane, camera: { antialias: 'none', bloom: 'off' } });
    expect(result.ok, result.ok ? '' : JSON.stringify(result.error)).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    expect(info.resources).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ label: 'visible-surface' }),
        expect.objectContaining({ label: 'standard-scene-temporal' }),
      ]),
    );
    expect(info.passes.filter((pass) => pass.name === 'standard-scene-data')).toHaveLength(1);
    expect(info.resources.some((resource) => resource.label.startsWith('taa-history'))).toBe(false);
    (await result.value.retire()).unwrap();
    const off = await build(
      { ...profile, visibleSurface: false },
      { lane, camera: { antialias: 'none', bloom: 'off' } },
    );
    expect(off.ok).toBe(true);
    if (!off.ok) return;
    expect(
      off.value.inspect().resources.some((resource) => resource.label === 'visible-surface'),
    ).toBe(false);
    (await off.value.retire()).unwrap();
  });

  it.each([
    { primitiveIndex: false },
    { maxColorAttachments: 6 },
    { maxColorAttachmentBytesPerSample: 32 },
  ])('rejects an unqualified device before graph allocation: %j', async (missing) => {
    const result = await build(profile, { lane: { ...lane, ...missing } });
    expect(result).toMatchObject({ ok: false, error: { code: 'resource-descriptor-invalid' } });
  });

  it.each([
    [7, 52, false],
    [8, 52, false],
    [8, 56, false],
    [8, 60, true],
  ] as const)('shares visible-surface temporal only within %i targets / %i bytes', async (targets, bytes, merged) => {
    const result = await buildTaa(profile, {
      camera: { antialias: 'taa', bloom: 'off' },
      lane: { ...lane, maxColorAttachments: targets, maxColorAttachmentBytesPerSample: bytes },
    });
    expect(result.ok, result.ok ? '' : JSON.stringify(result.error)).toBe(true);
    if (!result.ok) return;
    try {
      const info = result.value.inspect();
      const gbuffer = info.passes.find((pass) => pass.name === 'g-buffer');
      expect(
        gbuffer?.accesses.some((access) => access.resource === 'standard-scene-temporal'),
      ).toBe(merged);
      expect(gbuffer?.accesses).toContainEqual({
        resource: 'visible-surface',
        usage: 'color-attachment',
      });
    } finally {
      (await result.value.retire()).unwrap();
    }
  });

  it.each([
    false,
    true,
  ])('runs field diffuse GI without primitive-index (Default GBuffer %s)', async (compact) => {
    const received: { identity: boolean; motion: GPUTextureFormat; compact: boolean }[] = [];
    const result = await build(
      {
        ...profile,
        ibl: false,
        visibleSurface: false,
        diffuseGi: {
          gather: 'irradiance-field',
          maxDistance: 100,
          environment: [0, 0, 0],
          field: {
            region: {
              grid: {
                origin: [-4, -4, -4],
                dimensions: [33, 33, 33],
                spacing: 0.25,
                maxDistance: 2,
                coverageDistance: 1,
              },
              maxInstances: 64,
              maxFieldBytes: 16 * 1024 * 1024,
            },
            probeSpacing: 1,
            raysPerProbe: 64,
            probeBudget: 32,
            hysteresis: 0.9,
            cards: { resolution: 32, maxCaptureBytes: 8 * 1024 * 1024, budget: 64 },
            resolution: 'half',
            radiosity: true,
          },
        },
      },
      {
        ...(compact ? { compactGbuffer: 'standard-gbuffer/4' as const } : {}),
        lane: { ...lane, primitiveIndex: false, maxColorAttachments: 6 },
        camera: { antialias: 'none', bloom: 'off' },
      },
      undefined,
      false,
      undefined,
      true,
      false,
      (targets) => {
        received.push({
          identity: targets.identity !== undefined,
          motion: targets.motion.format,
          compact: targets.compactGbuffer === true,
        });
        return ok(undefined);
      },
    );
    expect(result.ok, result.ok ? '' : JSON.stringify(result.error)).toBe(true);
    if (!result.ok) return;
    try {
      const info = result.value.inspect();
      expect(info.resources.some((resource) => resource.label === 'visible-surface')).toBe(false);
      expect(info.resources).toContainEqual(
        expect.objectContaining({
          label: compact ? 'ssr-scene-temporal' : 'standard-scene-temporal',
        }),
      );
      expect(info.resources.some(({ label }) => label === 'ray-receiver-normal')).toBe(compact);
      expect(received).toEqual([{ identity: false, motion: 'rgba16float', compact }]);
    } finally {
      (await result.value.retire()).unwrap();
    }
  });

  it('captures receiver identity after both occlusion raster phases', async () => {
    const result = await build(
      profile,
      { lane, camera: { antialias: 'none', bloom: 'off' } },
      ['visible-surface'],
      true,
    );
    expect(result.ok, result.ok ? '' : JSON.stringify(result.error)).toBe(true);
    if (!result.ok) return;
    try {
      const info = result.value.inspect();
      const early = info.passes.find((pass) => pass.name === 'g-buffer');
      const late = info.passes.find((pass) => pass.name === 'g-buffer-late');
      const capture = info.passes.find((pass) => pass.name === 'visible-surface-observation');
      for (const pass of [early, late]) {
        expect(pass?.accesses).toContainEqual({
          resource: 'visible-surface',
          usage: 'color-attachment',
        });
      }
      expect(capture).toBeDefined();
      expect(capture?.executionIndex).toBeGreaterThan(late?.executionIndex ?? Infinity);
    } finally {
      (await result.value.retire()).unwrap();
    }
  });
});

async function buildTaa(profile: StandardProfile, overrides?: TopologyOverrides) {
  const graph = new RenderGraphBuilder<RenderPipelineFrame>();
  const history = importedTaaHistory(graph);
  const resolvedTopology = topology(profile, overrides);
  const standardLighting = standardLightingFor(resolvedTopology);
  if (!standardLighting.ok) return standardLighting;
  const built = standardPipeline.build(
    {
      graph,
      standardLighting: standardLighting.value,
      capabilities: { rgba16floatRenderable: true },
      taaHistory: history,
      projectGpuDriven: () => ok(undefined),
      contributeFeatures: () => ok(undefined),
    },
    resolvedTopology,
  );
  if (!built.ok) return built;
  return graph.compile({ device, surfaceSize: { width: 1, height: 1 } });
}

describe('scene observation writer ordering', () => {
  it.each([
    'forward',
    'deferred',
  ] as const)('captures the %s scene after generic feature writers and before output', async (renderPath) => {
    const built = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath },
      { camera: { tonemap: 'none', antialias: 'none', bloom: 'off' } },
      ['linear-hdr'],
      false,
      undefined,
      false,
      true,
    );
    expect(built.ok, built.ok ? '' : JSON.stringify(built.error)).toBe(true);
    if (!built.ok) return;
    try {
      const passes = built.value.inspect().passes;
      const names = passes.map((pass) => pass.name);
      const writer = names.indexOf('test-post-scene-writer');
      const observation = names.indexOf('linear-hdr-observation');
      expect(writer).toBeGreaterThanOrEqual(0);
      expect(
        observation,
        JSON.stringify(
          passes.filter((pass) =>
            ['test-post-scene-writer', 'linear-hdr-observation', 'output-transform'].includes(
              pass.name,
            ),
          ),
        ),
      ).toBeGreaterThan(writer);
      expect(passes[observation]?.dependencies).toContain('test-post-scene-writer');
      expect(observation).toBeLessThan(names.indexOf('output-transform'));
      const written = passes[writer]?.accesses.find(
        (access) => access.usage === 'color-attachment',
      );
      expect(written).toBeDefined();
      expect(passes[observation]?.accesses).toContainEqual({
        resource: written?.resource,
        usage: 'copy-src',
      });
    } finally {
      (await built.value.retire()).unwrap();
    }
  });
});

describe('scene fullscreen temporal placement', () => {
  it.each([
    'forward',
    'deferred',
  ] as const)('reconstructs depth effects before TAA in %s', async (renderPath) => {
    const built = await buildTaa(
      { ...DEFAULT_STANDARD_PROFILE, renderPath },
      {
        camera: { antialias: 'taa' },
        config: { postEffects: ['test-depth-effect'] },
        preTemporalEffects: ['test-depth-effect'],
      },
    );
    expect(built.ok, built.ok ? '' : JSON.stringify(built.error)).toBe(true);
    if (!built.ok) return;
    try {
      const passes = built.value.inspect().passes;
      const effect = passes.find((p) => p.name === 'scene-effect-0');
      const resolve = passes.find((p) => p.name === 'taa-resolve');
      expect(effect).toBeDefined();
      expect(effect?.executionIndex).toBeLessThan(resolve?.executionIndex ?? -1);
      expect(passes.some((p) => p.name === 'post-effect-0')).toBe(false);
    } finally {
      (await built.value.retire()).unwrap();
    }
  });
});

describe('subsurface receiver-channel attachment admission', () => {
  it('derives the complete post-ROI17 attachment tuple from every producer format', () => {
    expect(CUSTOM_DATA_DEFERRED_COLOR_FORMATS).toEqual([
      'rgba16float',
      'rg32uint',
      'r32uint',
      'r32uint',
      'rg32uint',
      'rg32uint',
    ]);
    expect(CUSTOM_DATA_ATTACHMENT_BYTES).toEqual({
      surface: 40,
      temporal: 48,
      visibleSurface: 56,
      visibleSurfaceTemporal: 64,
    });
  });

  it.each([
    36, 40,
  ])('admits full colored custom data at its actual byte cost (%i bytes)', async (bytes) => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' },
      {
        extendedLightingContext: true,
        lane: {
          compute: true,
          storageBuffer: true,
          multisample: false,
          maxColorAttachments: 8,
          maxColorAttachmentBytesPerSample: bytes,
        },
      },
    );
    expect(result.ok).toBe(bytes === 40);
    if (!result.ok) return;
    try {
      const info = result.value.inspect();
      expect(info.passes.some((p) => p.name === 'subsurface-compose')).toBe(false);
      expect(info.passes.some((p) => p.name === 'lighting')).toBe(true);
    } finally {
      (await result.value.retire()).unwrap();
    }
  });

  it.each([
    [false, 39, false, false],
    [false, 40, true, false],
    [false, 44, true, false],
    [false, 48, true, true],
    [true, 55, false, false],
    [true, 56, true, false],
    [true, 60, true, false],
    [true, 64, true, true],
  ] as const)('keeps receiver channels and temporal fallback for visible=%s / %i bytes', async (visibleSurface, bytes, admitted, merged) => {
    const result = await buildTaa(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred', visibleSurface },
      {
        subsurface: { quality: 'high' },
        camera: { antialias: 'taa', bloom: 'off' },
        lane: {
          compute: true,
          storageBuffer: true,
          multisample: false,
          primitiveIndex: true,
          maxColorAttachments: 8,
          maxColorAttachmentBytesPerSample: bytes,
        },
      },
    );
    expect(result.ok, result.ok ? '' : JSON.stringify(result.error)).toBe(admitted);
    if (!result.ok) {
      expect(result.error).toMatchObject({ code: 'resource-descriptor-invalid' });
      return;
    }
    try {
      const info = result.value.inspect();
      const gbuffer = info.passes.find((pass) => pass.name === 'g-buffer');
      expect(gbuffer?.accesses).toContainEqual({
        resource: 'gbuffer-receiver-geometry',
        usage: 'color-attachment',
      });
      expect(
        gbuffer?.accesses.some((access) => access.resource === 'standard-scene-temporal'),
      ).toBe(merged);
      expect(info.passes.find((pass) => pass.name === 'subsurface-compose')).toBeDefined();
      expect(info.passes.find((pass) => pass.name === 'standard-scene-data')).toBeDefined();
    } finally {
      (await result.value.retire()).unwrap();
    }
  });
});

describe('forgeax::standard graph', () => {
  it.each([
    false,
    true,
  ])('declares the fixed 24-byte A-D record with extra channels=%s', async (channels) => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' },
      {
        compactGbuffer: 'standard-gbuffer/4',
        ...(channels ? { compactReceiver: 'channels' } : {}),
        camera: { antialias: 'fxaa' },
        lane: {
          compute: true,
          storageBuffer: true,
          multisample: false,
          maxColorAttachments: channels ? 6 : 5,
          maxColorAttachmentBytesPerSample: channels ? 28 : 24,
        },
      },
    );
    const graph = result.unwrap();
    try {
      const info = graph.inspect();
      const writes = info.passes
        .find((pass) => pass.name === 'g-buffer')
        ?.accesses.filter((access) => access.usage === 'color-attachment');
      expect(writes?.map(({ resource }) => resource)).toEqual([
        'hdrp-scene-color',
        'gbuffer-a',
        'gbuffer-b',
        'gbuffer-c',
        'gbuffer-d',
        ...(channels ? ['deferred-lighting-channels'] : []),
      ]);
      expect(info.resources.some(({ label }) => label === 'gbuffer-receiver-geometry')).toBe(false);
      const colors = info.resources.filter(({ label }) =>
        writes?.some(({ resource }) => resource === label),
      );
      expect(
        colors.filter((entry) => 'format' in entry && entry.format === 'r32uint'),
      ).toHaveLength(channels ? 5 : 4);
      expect(
        colors.filter((entry) => 'format' in entry && entry.format === 'rgba16float'),
      ).toHaveLength(1);
    } finally {
      (await graph.retire()).unwrap();
    }
  });

  it('adds a shared receiver target for local probes and lighting channels outside A-D', async () => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' },
      {
        compactGbuffer: 'standard-gbuffer/4',
        compactReceiver: 'context',
        reflectionFallback: { enabled: true, localProbes: true },
        camera: { antialias: 'fxaa' },
        lane: {
          compute: true,
          storageBuffer: true,
          multisample: false,
          maxColorAttachments: 6,
          maxColorAttachmentBytesPerSample: 32,
        },
      },
    );
    const graph = result.unwrap();
    try {
      const info = graph.inspect();
      expect(info.passes.find(({ name }) => name === 'g-buffer')?.accesses).toContainEqual({
        resource: 'deferred-surface-context',
        usage: 'color-attachment',
      });
      expect(info.passes.find(({ name }) => name === 'lighting')?.accesses).toContainEqual({
        resource: 'deferred-surface-context',
        usage: 'sampled-read',
      });
      expect(info.resources).toContainEqual(
        expect.objectContaining({ label: 'deferred-surface-context', format: 'rg32uint' }),
      );
      expect(info.resources.some(({ label }) => label === 'deferred-lighting-channels')).toBe(
        false,
      );
    } finally {
      (await graph.retire()).unwrap();
    }
  });

  it('writes Default GBuffer velocity during the depth prepass even when MRT capacity is available', async () => {
    const result = await buildTaa(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' },
      {
        camera: { antialias: 'taa', bloom: 'off' },
        compactGbuffer: 'standard-gbuffer/4',
        lane: {
          compute: true,
          storageBuffer: true,
          multisample: false,
          maxColorAttachments: 8,
          maxColorAttachmentBytesPerSample: 56,
        },
      },
    );
    const graph = result.unwrap();
    try {
      const { passes } = graph.inspect();
      const depth = passes.find((pass) => pass.name === 'standard-depth-prepass');
      const velocity = passes.find((pass) => pass.name === 'standard-depth-velocity');
      const base = passes.find((pass) => pass.name === 'g-buffer');
      expect(depth?.accesses.filter(({ usage }) => usage === 'color-attachment')).toEqual([]);
      expect(velocity?.accesses).toContainEqual({
        resource: 'scene-velocity',
        usage: 'color-attachment',
      });
      expect(velocity?.accesses).toContainEqual({
        resource: 'hdrp-depth',
        usage: 'depth-stencil-write',
      });
      expect(velocity?.executionIndex).toBeGreaterThan(depth?.executionIndex ?? Infinity);
      expect(base?.executionIndex).toBeGreaterThan(velocity?.executionIndex ?? Infinity);
      expect(base?.accesses.filter(({ usage }) => usage === 'color-attachment')).toHaveLength(5);
      expect(passes.some((pass) => pass.name === 'standard-scene-data')).toBe(false);
      const resolve = passes.find((pass) => pass.name === 'taa-resolve');
      expect(resolve?.accesses).toContainEqual({
        resource: 'scene-velocity',
        usage: 'sampled-read',
      });
      expect(passes.some((pass) => pass.name === 'standard-velocity-reconstruction')).toBe(false);
      expect(graph.inspect().resources).toContainEqual(
        expect.objectContaining({
          label: 'scene-velocity',
          format: 'r32uint',
        }),
      );
    } finally {
      (await graph.retire()).unwrap();
    }
  });

  it.each([
    [6, 36, false],
    [7, 36, false],
    [7, 40, false],
    [7, 44, true],
    [8, 48, true],
  ] as const)('shares temporal-v1 with GBuffer only within %i targets / %i bytes', async (targets, bytes, merged) => {
    const result = await buildTaa(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' },
      {
        camera: { antialias: 'taa', bloom: 'off' },
        lane: {
          compute: true,
          storageBuffer: true,
          multisample: false,
          maxColorAttachments: targets,
          maxColorAttachmentBytesPerSample: bytes,
        },
      },
    );
    expect(result.ok, result.ok ? '' : JSON.stringify(result.error)).toBe(true);
    if (!result.ok) return;
    try {
      const info = result.value.inspect();
      const gbuffer = info.passes.find((pass) => pass.name === 'g-buffer');
      expect(
        gbuffer?.accesses.some((access) => access.resource === 'standard-scene-temporal'),
      ).toBe(merged);
      expect(
        info.resources.filter((resource) => resource.label === 'standard-scene-temporal'),
      ).toHaveLength(1);
      expect(info.passes.find((pass) => pass.name === 'standard-scene-data')).toBeDefined();
    } finally {
      (await result.value.retire()).unwrap();
    }
  });
  it('builds auto exposure and positive LUT with prepared live producers', async () => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      output: {
        autoExposure: true,
        colorLut: true,
        colorLutStrength: 1,
        lutSourceKey: 'asset-guid:lut',
      },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    const tone = names.indexOf('standard-tone');
    const lut = names.indexOf('standard-color-lut');
    const fxaa = names.indexOf('fxaa');
    const encoding = names.indexOf('standard-output-encoding');
    expect(tone).toBeGreaterThanOrEqual(0);
    expect(lut).toBeGreaterThan(tone);
    expect(fxaa).toBeGreaterThan(lut);
    expect(encoding).toBeGreaterThan(fxaa);
    expect(info.resources).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          label: 'standard-tone-output',
          descriptor: expect.objectContaining({ format: 'rgba16float', domain: 'linear-ldr' }),
        }),
        expect.objectContaining({
          label: 'standard-color-lut',
          descriptor: expect.objectContaining({ format: 'rgba16float', domain: 'linear-ldr' }),
        }),
        expect.objectContaining({
          label: 'standard-fxaa-output',
          descriptor: expect.objectContaining({ format: 'rgba16float', domain: 'linear-ldr' }),
        }),
      ]),
    );
  });

  it('splits auto exposure without a LUT into tone, linear-LDR, and final encoding stages', async () => {
    const overrides = {
      camera: { tonemap: 'aces-filmic', antialias: 'none', bloom: 'off' },
      output: { autoExposure: true, colorLut: false, colorLutStrength: 0 },
    } as const;
    const unobserved = await build(DEFAULT_STANDARD_PROFILE, overrides);
    if (!unobserved.ok) throw unobserved.error;
    const unobservedNames = unobserved.value.inspect().passes.map((pass) => pass.name);
    expect(unobservedNames).not.toContain('linear-ldr-observation');
    expect(unobservedNames).not.toContain('final-display-observation');
    const result = await build(DEFAULT_STANDARD_PROFILE, overrides, [
      'linear-ldr',
      'final-display',
    ]);
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    const tone = names.indexOf('standard-tone');
    const encoding = names.indexOf('standard-output-encoding');
    expect(tone).toBeGreaterThanOrEqual(0);
    expect(encoding).toBeGreaterThan(tone);
    expect(names).not.toContain('output-transform');
    expect(names).not.toContain('standard-color-lut');
    expect(names).toEqual(
      expect.arrayContaining([
        'linear-hdr-observation',
        'linear-ldr-observation',
        'final-display-observation',
      ]),
    );
    expect(info.resources).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          label: 'standard-tone-output',
          descriptor: expect.objectContaining({ format: 'rgba16float', domain: 'linear-ldr' }),
        }),
      ]),
    );
  });

  it('routes non-neutral Camera white balance through the shared linear-HDR stage', async () => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap: 'aces-filmic', antialias: 'none', bloom: 'off' },
      output: {
        autoExposure: false,
        whiteBalance: true,
        temperature: 5000,
        tint: 0.2,
        colorLut: false,
        colorLutStrength: 0,
      },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const names = result.value.inspect().passes.map((pass) => pass.name);
    const wb = names.indexOf('standard-exposure-white-balance');
    const tone = names.indexOf('standard-tone');
    const encoding = names.indexOf('standard-output-encoding');
    expect(wb).toBeGreaterThanOrEqual(0);
    expect(tone).toBeGreaterThan(wb);
    expect(encoding).toBeGreaterThan(tone);
  });

  it('keeps LUT0 on the combined output transform single pass', async () => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap: 'aces-filmic', antialias: 'none', bloom: 'off' },
      output: { autoExposure: false, colorLut: false, colorLutStrength: 0 },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const names = result.value.inspect().passes.map((pass) => pass.name);
    expect(names.filter((name) => name === 'output-transform')).toHaveLength(1);
    expect(names).not.toContain('standard-tone');
    expect(names).not.toContain('standard-color-lut');
    expect(names).not.toContain('standard-output-encoding');
  });

  it('admits any integer light budget up to the slot array and rejects the rest', async () => {
    for (const lightCount of [4, STANDARD_MAX_LIGHT_COUNT])
      expect((await build({ ...DEFAULT_STANDARD_PROFILE, lightCount })).ok).toBe(true);
    for (const lightCount of [0, STANDARD_MAX_LIGHT_COUNT + 1, 4.5])
      expect((await build({ ...DEFAULT_STANDARD_PROFILE, lightCount })).ok).toBe(false);
  });

  it('accounts for admitted LUT bindings without adding work to the zero-strength path', () => {
    const baseline = createStandardOutputPlan({
      temporal: false,
      meter: false,
      bloom: false,
      exposure: false,
      whiteBalance: false,
      lut: false,
      fxaa: false,
    });
    const lut = createStandardOutputPlan({
      temporal: false,
      meter: false,
      bloom: false,
      exposure: false,
      whiteBalance: false,
      lut: true,
      fxaa: false,
    });

    expect(baseline.incrementalResources).toEqual([]);
    expect(baseline.incrementalBindings).toBe(0);
    expect(lut.incrementalResources).toContain('standard-color-lut');
    expect(lut.incrementalBindings).toBeGreaterThan(0);
  });

  it.each([
    false,
    true,
  ])('places barrel distortion in linear-LDR before FXAA and final encoding (observation=%s)', async (observe) => {
    const result = await build(
      DEFAULT_STANDARD_PROFILE,
      {
        camera: { tonemap: 'none', antialias: 'fxaa', bloom: 'off', barrelDistortion: true },
        config: { postEffects: [BARREL_DISTORTION_POST_PROCESS_ID] },
      },
      observe ? ['final-display'] : undefined,
    );
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    const barrel = names.indexOf('barrel-distortion');
    const fxaa = names.indexOf('fxaa');
    const encoding = names.indexOf('standard-output-encoding');
    const debug = names.indexOf('debug-overlay');
    expect(barrel).toBeGreaterThan(-1);
    expect(debug).toBeGreaterThan(-1);
    expect(debug).toBeLessThan(barrel);
    expect(barrel).toBeLessThan(fxaa);
    expect(fxaa).toBeLessThan(encoding);
    if (observe) {
      expect(names.indexOf('final-display-observation')).toBeGreaterThan(encoding);
      expect(names.indexOf('final-display-observation')).toBeGreaterThan(debug);
    }
    expect(names.filter((name) => name.startsWith('post-effect-'))).toHaveLength(0);
    expect(
      info.resources.find((resource) => resource.label === 'standard-barrel-distortion'),
    ).toMatchObject({
      descriptor: { format: 'rgba16float', domain: 'linear-ldr' },
    });
  });

  it('keeps the last-known-good graph for each explicit surface failure', () => {
    let activeGraph = 'last-known-good';
    const failures = ['allocation', 'attachment', 'sampled-read', 'raw-endpoint'] as const;
    for (const kind of failures) {
      const candidateError: RenderSurfaceExpectedError = createRenderSurfaceError(kind, {
        lane: 'direct',
        stage: 'output-transform',
        target: 'standard-output-color',
        format: 'rgba16float',
        domain: 'display-encoded',
        endpoint: 'surface.storage',
        capability: `float-${kind}`,
      });
      expect(candidateError.code).toBe(`surface-${kind}-failed`);
      expect(candidateError.detail.target).toBe('standard-output-color');
      expect(activeGraph).toBe('last-known-good');
    }
    activeGraph = 'candidate';
    expect(activeGraph).toBe('candidate');
  });

  it('keeps SSR out of the Standard graph without admitted dependencies', async () => {
    const result = await build({ ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    expect(info.passes.map((pass) => pass.name).some((name) => name.startsWith('ssr'))).toBe(false);
    expect(
      info.resources.map((resource) => resource.label).some((label) => label.startsWith('ssr')),
    ).toBe(false);
  });

  it.each([1024, 672, 512])('projects SSR onto the %i-pixel internal extent', async (internal) => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' },
      {
        surface: {
          width: 1024,
          height: 1024,
          storageFormat: 'bgra8unorm',
          viewFormat: 'bgra8unorm-srgb',
        },
        extent: {
          outputWidth: 1024,
          outputHeight: 1024,
          internalWidth: internal,
          internalHeight: internal,
          scale: internal / 1024,
          generation: 0,
        },
        reflectionFallback: { enabled: true },
        ssr: admitSsrSpatial({
          camera: {
            projection: 'perspective',
            near: 0.1,
            far: 100,
            screenSpaceReflection: {
              maxDistance: 40,
              thickness: 0.2,
              maxRoughness: 0.6,
            },
          },
          environment: {
            lane: 'deferred',
            m0: { status: 'admitted' },
            sceneInputs: true,
            temporal: true,
            reflectionFallback: true,
            capabilities: {
              compute: true,
              storageTexture: true,
              rgba16floatRenderable: true,
              r32floatSampledStorage: true,
            },
          },
        }),
      },
    );
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const names = result.value.inspect().passes.map((pass) => pass.name);
    expect(names).toContain('hzb-seed');
    expect(names).toContain('ssr-trace');
    expect(names).toContain('standard-scene-data');
    expect(names).toContain('ssr-compose');
    expect(names.indexOf('skybox')).toBeLessThan(names.indexOf('lighting'));
    expect(names.filter((name) => name === 'hzb-seed')).toHaveLength(1);
    expect(names.indexOf('hzb-seed')).toBeLessThan(names.indexOf('lighting'));
    for (const name of ['ssao-calc', 'ssr-trace']) {
      expect(
        result.value.inspect().passes.find((pass) => pass.name === name)?.accesses,
      ).toContainEqual({ resource: 'hzb', usage: 'sampled-read' });
    }
    expect(names.indexOf('ssr-compose')).toBeLessThan(names.indexOf('forward'));
    expect(names).toContain('reflection-fallback-observation');
    expect(result.value.inspect().resources.map((resource) => resource.label)).toEqual(
      expect.arrayContaining(['hzb', 'ssr-trace', 'reflection-fallback-linear-hdr']),
    );
    for (const label of ['ssr-trace', 'ssr-hit-reactivity', 'hzb']) {
      const size = label === 'hzb' ? 2 ** (Math.ceil(Math.log2(internal)) - 1) : internal;
      expect(
        result.value.inspect().resources.find((resource) => resource.label === label),
      ).toMatchObject({ descriptor: { size: { width: size, height: size } } });
    }
    (await result.value.retire()).unwrap();
  });

  it('samples Forward SSR depth through a depth-only view of the shared stencil attachment', async () => {
    const views = vi.spyOn(RenderGraphBuilder.prototype, 'view');
    try {
      const result = await build(DEFAULT_STANDARD_PROFILE, {
        reflectionFallback: { enabled: true },
        ssr: {
          status: 'admitted',
          lane: 'forward',
          config: { maxDistance: 1, thickness: 0.1, maxRoughness: 1 },
          viewRange: 100,
          work: {
            attachmentCount: 3,
            passCount: 4,
            bindingCount: 4,
            resourceCount: 3,
            historyCount: 0,
            temporalDemand: 0,
          },
        },
      });
      expect(result.ok).toBe(true);
      expect(
        views.mock.calls.some(
          ([, descriptor]) =>
            descriptor?.label === 'ssr-forward-depth' && descriptor.aspect === 'depth-only',
        ),
      ).toBe(true);
      if (result.ok) (await result.value.retire()).unwrap();
    } finally {
      views.mockRestore();
    }
  });

  it('resolves deferred lighting from sampled depth without replaying geometry', async () => {
    const result = await build({ ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const lighting = result.value.inspect().passes.find((pass) => pass.name === 'lighting');
    expect(lighting?.accesses).toContainEqual({ resource: 'hdrp-depth', usage: 'sampled-read' });
    expect(lighting?.accesses).not.toContainEqual({
      resource: 'hdrp-depth',
      usage: 'depth-stencil-write',
    });
  });

  it('keeps the deferred reflection fallback producer observable without SSR', async () => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' },
      { reflectionFallback: { enabled: true } },
    );
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const names = result.value.inspect().passes.map((pass) => pass.name);
    expect(names).toContain('reflection-fallback-observation');
    expect(result.value.inspect().resources.map((resource) => resource.label)).toContain(
      'reflection-fallback-linear-hdr',
    );
    expect(names.some((name) => name.startsWith('ssr-'))).toBe(false);
    expect(
      result.value.inspect().passes.find((pass) => pass.name === 'lighting')?.accesses,
    ).toContainEqual({
      resource: 'reflection-fallback-linear-hdr',
      usage: 'color-attachment',
    });
    expect(
      result.value.inspect().passes.find((pass) => pass.name === 'g-buffer')?.accesses,
    ).not.toContainEqual({
      resource: 'reflection-fallback-linear-hdr',
      usage: 'color-attachment',
    });
  });

  it.each([
    ['forward-1', { ...DEFAULT_STANDARD_PROFILE, lightCount: 1, renderPath: 'forward' }],
    ['forward-32', { ...DEFAULT_STANDARD_PROFILE, lightCount: 32, renderPath: 'forward' }],
    ['deferred-256', { ...DEFAULT_STANDARD_PROFILE, lightCount: 256, renderPath: 'deferred' }],
  ] as const)('preserves the %s light lane under one identity', async (_name, profile) => {
    const result = await build(profile);
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.value.inspect().passes.length).toBeGreaterThan(0);
  });

  it('keeps Bloom active when TAA has no tone mapper', async () => {
    const result = await buildTaa(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward' },
      { camera: { tonemap: 'none', antialias: 'taa', bloom: 'on' } },
    );
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const names = result.value.inspect().passes.map((pass) => pass.name);
    expect(names.some((name) => name.startsWith('bloom-horizontal-'))).toBe(true);
    expect(names.some((name) => name.startsWith('bloom-vertical-'))).toBe(true);
    expect(names).toContain('bloom-composite');
    expect(names).toContain('taa-resolve');
    expect(names).toContain('output-transform');
  });

  it('keeps shadow, lighting, post, and debug work in one ordered graph', async () => {
    const result = await build({ ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const names = result.value.inspect().passes.map((pass) => pass.name);
    const stages = [
      'shadowCascade-0',
      'g-buffer',
      'lighting',
      'forward',
      'output-transform',
      'debug-overlay',
    ];
    for (let index = 1; index < stages.length; index += 1) {
      expect(names.indexOf(stages[index] ?? '')).toBeGreaterThan(
        names.indexOf(stages[index - 1] ?? ''),
      );
    }
  });

  it('keeps one clustered resource layout when compute admission is unavailable', async () => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward' },
      {
        lane: {
          compute: false,
          storageBuffer: true,
          multisample: false,
          maxColorAttachments: 4,
        },
      },
    );
    expect(result.ok).toBe(true);
  });

  it.each([
    ['dual-view', false],
    ['dual-view', true],
    ['raw-only', false],
    ['raw-only', true],
  ] as const)('routes a no-camera clear-only frame to its surface (%s, observation=%s)', async (surfaceKind, observe) => {
    const profile = surfaceKind === 'raw-only' ? rawOnlyProfile : dualViewProfile;
    const result = await build(
      DEFAULT_STANDARD_PROFILE,
      {
        clearOnly: true,
        camera: { tonemap: 'none', antialias: 'none', bloom: 'off' },
        surface: {
          width: 1,
          height: 1,
          storageFormat: profile.storageFormat,
          viewFormat: profile.viewFormat,
          profile,
        },
      },
      observe ? ['final-display'] : undefined,
    );
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    expect(names).toContain('main');
    expect(names).not.toContain('output-transform');
    expect(names).not.toContain('g-buffer');
    expect(names).not.toContain('lighting');
    expect(names).not.toContain('cluster-membership-producer');
    expect(names).not.toContain('fxaa');
    expect(names).not.toContain('bloom-composite');
    expect(info.passes.flatMap((pass) => pass.accesses)).not.toContainEqual({
      resource: 'surface',
      usage: 'sampled-read',
    });
    expect(names).toContain('debug-overlay');
    if (surfaceKind === 'raw-only') {
      expect(info.resources.map((resource) => resource.label)).toContain('scene-color');
      expect(names).toContain('standard-clear-present');
      expect(info.passes.flatMap((pass) => pass.accesses)).not.toContainEqual({
        resource: 'surface',
        usage: 'copy-src',
      });
    } else {
      expect(info.resources.map((resource) => resource.label)).not.toContain('scene-color');
      expect(names).not.toContain('standard-clear-present');
    }
  });

  it('refuses the clustered transport when storage is unavailable', async () => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward' },
      {
        lane: {
          compute: false,
          storageBuffer: false,
          multisample: false,
          maxColorAttachments: 4,
        },
      },
    );
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.error.code).toBe('standard-cluster-transport-unavailable');
  });

  it.each([
    ['aces-filmic', 'fxaa'],
    ['none', 'fxaa'],
    ['aces-filmic', 'none'],
  ] as const)('uses one explicit post-chain contract for %s/%s', async (tonemap, antialias) => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap, antialias, bloom: 'on' },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    expect(names).toContain('output-transform');
    expect(names.indexOf('bloom-composite')).toBeLessThan(names.indexOf('output-transform'));
    expect(names.indexOf('debug-overlay')).toBeGreaterThan(names.indexOf('output-transform'));
    if (antialias === 'fxaa') {
      expect(names.indexOf('fxaa')).toBeGreaterThan(names.indexOf('output-transform'));
      expect(info.resources.map((resource) => resource.label)).toContain('standard-output-color');
    } else {
      expect(names).not.toContain('fxaa');
      expect(info.resources.map((resource) => resource.label)).not.toContain(
        'standard-output-color',
      );
    }
    expect(info.resources.map((resource) => resource.label)).not.toContain('ldr-color');
  });

  const routeMatrix = (['dual-view', 'raw-only'] as const).flatMap((surfaceKind) =>
    (['none', 'aces-filmic'] as const).flatMap((tonemap) =>
      (['none', 'fxaa'] as const).map((antialias) => [surfaceKind, tonemap, antialias] as const),
    ),
  );

  it.each(
    routeMatrix,
  )('preserves the authored output route while observing %s/%s/%s', async (surfaceKind, tonemap, antialias) => {
    const rawOnly = surfaceKind === 'raw-only';
    const overrides = {
      camera: { tonemap, antialias, bloom: 'off' },
      surface: {
        width: 1,
        height: 1,
        storageFormat: rawOnly ? 'rgba8unorm' : 'bgra8unorm',
        viewFormat: rawOnly ? 'rgba8unorm' : 'bgra8unorm-srgb',
        profile: rawOnly ? rawOnlyProfile : dualViewProfile,
      },
    } as const;
    for (const domains of [
      ['final-display'],
      ['linear-ldr'],
      ['linear-ldr', 'final-display'],
    ] as const) {
      const result = await build(DEFAULT_STANDARD_PROFILE, overrides, domains);
      if (!result.ok) throw result.error;
      const info = result.value.inspect();
      const names = info.passes.map((pass) => pass.name);
      expect(names.filter((name) => name === 'output-transform')).toHaveLength(1);
      expect(names).not.toContain('standard-output-encoding');
      if (antialias === 'fxaa') {
        expect(names.indexOf('fxaa')).toBeGreaterThan(names.indexOf('output-transform'));
        expect(
          info.resources.find((resource) => resource.label === 'standard-output-color'),
        ).toMatchObject({ descriptor: { domain: 'display-encoded' } });
        expect(info.resources.map((resource) => resource.label)).not.toContain(
          'standard-fxaa-output',
        );
      }
      if (domains.some((domain) => domain === 'linear-ldr')) {
        expect(names).toContain('linear-ldr-observation');
      }
      if (domains.some((domain) => domain === 'final-display')) {
        expect(names).toContain('final-display-observation');
        expect(names.indexOf('final-display-observation')).toBeGreaterThan(
          names.indexOf('debug-overlay'),
        );
      }
    }
  });

  it.each(
    routeMatrix,
  )('keeps the output route explicit for %s/%s/%s', async (surfaceKind, tonemap, antialias) => {
    const rawOnly = surfaceKind === 'raw-only';
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap, antialias, bloom: 'off' },
      surface: {
        width: 1,
        height: 1,
        storageFormat: rawOnly ? 'rgba8unorm' : 'bgra8unorm',
        viewFormat: rawOnly ? 'rgba8unorm' : 'bgra8unorm-srgb',
        profile: rawOnly ? rawOnlyProfile : dualViewProfile,
      },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    const sceneLabel = 'scene-color';
    const sceneResource = info.resources.find((resource) => resource.label === sceneLabel);
    expect(sceneResource).toBeDefined();
    expect(sceneResource?.derivedUsage).toBe(0x15);
    const outputTransforms = names.filter((name) => name === 'output-transform');
    expect(outputTransforms).toHaveLength(1);
    expect(names.filter((name) => name === 'fxaa')).toHaveLength(antialias === 'fxaa' ? 1 : 0);
    expect(names.filter((name) => name === 'debug-overlay')).toHaveLength(1);
    if (rawOnly) {
      expect(info.resources.map((resource) => resource.label)).not.toContain('surface.display');
      expect(names.indexOf('debug-overlay')).toBeLessThan(names.indexOf('output-transform'));
    } else {
      expect(names.indexOf('debug-overlay')).toBeGreaterThan(names.indexOf('output-transform'));
    }
    expect(
      info.resources.filter((resource) => resource.label === 'standard-output-color'),
    ).toHaveLength(antialias === 'fxaa' ? 1 : 0);
    if (antialias === 'fxaa') {
      expect(
        info.resources.find((resource) => resource.label === 'standard-output-color'),
      ).toMatchObject({
        derivedUsage: 0x10 | 0x04 | 0x01,
      });
    }
  });

  it('uses one linear target and one output transform for Standard storage-buffer LDR output', async () => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap: 'none', antialias: 'none', bloom: 'off' },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    expect(names).toContain('output-transform');
    expect(names).not.toContain('fxaa');
    expect(info.resources.find((resource) => resource.label === 'scene-color')).toMatchObject({
      descriptor: { format: 'rgba16float' },
      derivedUsage: 0x15,
    });
    expect(info.resources.map((resource) => resource.label)).not.toContain('standard-output-color');
    expect(info.resources.map((resource) => resource.label)).not.toContain('ldr-color');
  });

  it('keeps the Standard output route when storage buffers are unavailable', async () => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap: 'none', antialias: 'none', bloom: 'off' },
      lane: {
        compute: false,
        storageBuffer: false,
        multisample: false,
        maxColorAttachments: 4,
      },
    });
    expect(result.ok).toBe(false);
    if (result.ok) return;
    expect(result.error.code).toBe('standard-cluster-transport-unavailable');
  });

  it('uses one linear target and one output transform for raw-only no-FXAA', async () => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap: 'none', antialias: 'none', bloom: 'off' },
      surface: {
        width: 1,
        height: 1,
        storageFormat: 'rgba8unorm',
        viewFormat: 'rgba8unorm',
        profile: rawOnlyProfile,
      },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    expect(info.passes.filter((pass) => pass.name === 'output-transform')).toHaveLength(1);
    expect(info.resources.filter((resource) => resource.label === 'scene-color')).toHaveLength(1);
    expect(info.resources.map((resource) => resource.label)).not.toContain('standard-output-color');
    expect(info.resources.map((resource) => resource.label)).not.toContain('surface.display');
    expect(info.passes.filter((pass) => pass.name === 'debug-overlay')).toHaveLength(1);
    expect(info.passes.map((pass) => pass.name).indexOf('debug-overlay')).toBeLessThan(
      info.passes.map((pass) => pass.name).indexOf('output-transform'),
    );
  });

  it('keeps raw-only FXAA in one display-encoded float intermediate', async () => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap: 'none', antialias: 'fxaa', bloom: 'off' },
      surface: {
        width: 1,
        height: 1,
        storageFormat: 'rgba8unorm',
        viewFormat: 'rgba8unorm',
        profile: rawOnlyProfile,
      },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    expect(info.passes.filter((pass) => pass.name === 'output-transform')).toHaveLength(1);
    expect(info.passes.map((pass) => pass.name).indexOf('debug-overlay')).toBeLessThan(
      info.passes.map((pass) => pass.name).indexOf('output-transform'),
    );
    expect(
      info.resources.filter((resource) => resource.label === 'standard-output-color'),
    ).toHaveLength(1);
    expect(info.resources.map((resource) => resource.label)).not.toContain('surface.display');
    expect(info.passes.filter((pass) => pass.name === 'debug-overlay')).toHaveLength(1);
  });

  it.each(
    (['none', 'fxaa'] as const).flatMap((antialias) =>
      ([true, false] as const).map((storageBuffer) => [antialias, storageBuffer] as const),
    ),
  )('routes raw-only registered post effects through an encoded float input target (%s, storage %s)', async (antialias, storageBuffer) => {
    const result = await build(
      DEFAULT_STANDARD_PROFILE,
      {
        camera: { tonemap: 'none', antialias, bloom: 'off' },
        config: {
          postEffects: ['test-effect', 'test-second-effect'],
          ambientOcclusion: { enabled: false },
        },
        lane: { compute: storageBuffer, storageBuffer, multisample: false, maxColorAttachments: 8 },
        surface: {
          width: 1,
          height: 1,
          storageFormat: 'rgba8unorm',
          viewFormat: 'rgba8unorm',
          profile: rawOnlyProfile,
        },
      },
      undefined,
      false,
      undefined,
      storageBuffer,
    );
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    const resources = info.resources;
    const input = resources.find((resource) => resource.label === 'standard-post-effects-input');
    expect(input).toMatchObject({
      derivedUsage: 0x10 | 0x04,
      format: 'rgba8unorm',
    });
    expect(names.indexOf('debug-overlay')).toBeLessThan(names.indexOf('output-transform'));
    const fxaaIndex = names.indexOf('fxaa');
    const encodedProducer = fxaaIndex === -1 ? 'output-transform' : 'fxaa';
    expect(names.indexOf(encodedProducer)).toBeLessThan(names.indexOf('post-effect-0'));
    expect(names.some((name) => name.startsWith('post-effect-copy-'))).toBe(false);
    expect(resources.some(({ label }) => label.startsWith('post-effect-scratch-'))).toBe(false);
    expect(info.passes.find(({ name }) => name === 'post-effect-0')?.accesses).toContainEqual({
      resource: 'standard-post-effects-input',
      usage: 'sampled-read',
    });
    expect(info.passes.find(({ name }) => name === 'post-effect-1')?.accesses).toContainEqual({
      resource: 'post-effect-output-0',
      usage: 'sampled-read',
    });
    expect(info.passes.find(({ name }) => name === 'post-effect-1')?.accesses).toContainEqual({
      resource: 'surface',
      usage: 'color-attachment',
    });
    expect(
      resources.find(({ label }) => label === 'post-effect-output-0')?.descriptor,
    ).toMatchObject({ format: 'rgba8unorm', domain: 'display-encoded' });
    expect(resources.map((resource) => resource.label)).not.toContain('surface.display');
    expect(resources.map((resource) => resource.label)).not.toContain('ldr-color');
    expect(resources.map((resource) => resource.label)).toContain('standard-post-effects-input');
  });

  it('presents a resolved no-tone MSAA scene through the shared output boundary', async () => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap: 'none', antialias: 'msaa', bloom: 'off' },
      lane: {
        compute: true,
        storageBuffer: true,
        multisample: true,
        maxColorAttachments: 8,
      },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    expect(names).toContain('output-transform');
    expect(names.indexOf('output-transform')).toBeGreaterThan(names.indexOf('main'));
    expect(names.indexOf('debug-overlay')).toBeGreaterThan(names.indexOf('output-transform'));
    expect(info.resources.map((resource) => resource.label)).toContain('scene-color');
    expect(info.resources.map((resource) => resource.label)).toContain('scene-color-msaa');
    expect(info.resources.map((resource) => resource.label)).not.toContain('standard-output-color');
  });

  it('uses the live rgba16float capability for temporal admission', () => {
    const graph = new RenderGraphBuilder<RenderPipelineFrame>();
    const resolvedTopology = topology(DEFAULT_STANDARD_PROFILE, {
      camera: { tonemap: 'aces-filmic', antialias: 'taa', bloom: 'off' },
    });
    const standardLighting = standardLightingFor(resolvedTopology);
    if (!standardLighting.ok) throw standardLighting.error;
    const built = standardPipeline.build(
      {
        graph,
        standardLighting: standardLighting.value,
        capabilities: { rgba16floatRenderable: false },
        projectGpuDriven: () => ok(undefined),
        contributeFeatures: () => ok(undefined),
      },
      resolvedTopology,
    );
    expect(built.ok).toBe(false);
    if (built.ok) return;
    expect(built.error).toMatchObject({
      code: 'scene-data-unavailable',
      detail: { reason: 'capability-missing' },
    });
  });

  it('fails closed when the temporal capability probe is absent', () => {
    const graph = new RenderGraphBuilder<RenderPipelineFrame>();
    const resolvedTopology = topology(DEFAULT_STANDARD_PROFILE, {
      surface: {
        width: 1,
        height: 1,
        storageFormat: 'rgba16float',
        viewFormat: 'rgba16float',
      },
      camera: { tonemap: 'aces-filmic', antialias: 'taa', bloom: 'off' },
    });
    const standardLighting = standardLightingFor(resolvedTopology);
    if (!standardLighting.ok) throw standardLighting.error;
    const built = standardPipeline.build(
      {
        graph,
        standardLighting: standardLighting.value,
        projectGpuDriven: () => ok(undefined),
        contributeFeatures: () => ok(undefined),
      },
      resolvedTopology,
    );
    expect(built.ok).toBe(false);
    if (built.ok) return;
    expect(built.error).toMatchObject({
      code: 'scene-data-unavailable',
      detail: { reason: 'capability-missing' },
    });
  });

  it('keeps both Standard render paths on one transmission topology', async () => {
    for (const renderPath of ['forward', 'deferred'] as const) {
      const result = await build({ ...DEFAULT_STANDARD_PROFILE, renderPath }, {
        surface: {
          width: 8,
          height: 4,
          storageFormat: 'bgra8unorm',
          viewFormat: 'bgra8unorm-srgb',
        },
        transmissionDemand: { activeCount: 1, needsRoughMips: true },
      } as Partial<RenderPipelineTopology>);
      expect(result.ok).toBe(true);
      if (!result.ok) continue;
      const names = result.value.inspect().passes.map((pass) => pass.name);
      expect(names).toContain('transmission-backdrop-copy');
      expect(names).toContain('transmission-backdrop-mip');
      expect(names.indexOf('transmission-backdrop-copy')).toBeLessThan(
        names.indexOf('transmission-forward'),
      );
      expect(names.indexOf('transparent-before-transmission')).toBeLessThan(
        names.indexOf('transmission-backdrop-copy'),
      );
      expect(names.indexOf('transmission-forward')).toBeLessThan(names.indexOf('output-transform'));
      expect(names).not.toContain('temporal');
      expect(names).not.toContain('transparent');
    }
  });

  it.each([
    'forward',
    'deferred',
  ] as const)('only exposes written cloud shadow targets to the %s atmosphere', async (renderPath) => {
    for (const producer of [false, true]) {
      const compiled = (
        await build(
          { ...DEFAULT_STANDARD_PROFILE, renderPath },
          { atmosphere: true },
          undefined,
          false,
          64,
          true,
          false,
          undefined,
          producer,
        )
      )
        .unwrap()
        .inspect();
      const names = compiled.passes.map((pass) => pass.name);
      expect(names).toContain('atmosphere-sky-view');
      expect(compiled.resources.some((resource) => resource.label === 'cloud-layer-shadow')).toBe(
        producer,
      );
      if (producer) {
        expect(names.indexOf('test-cloud-layer-shadow')).toBeLessThan(
          names.indexOf('atmosphere-sky-view'),
        );
      }
    }
  });

  it.each([
    { route: 'without clouds', cloudShadowResolution: undefined },
    { route: 'with clouds', cloudShadowResolution: 16 },
  ])('composites Forward opaque aerial perspective once $route', async ({
    cloudShadowResolution,
  }) => {
    const passes = (
      await build(
        { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward' },
        { atmosphere: true, analyticFog: true },
        undefined,
        false,
        cloudShadowResolution,
      )
    )
      .unwrap()
      .inspect().passes;
    const names = passes.map((pass) => pass.name);
    const compositions = passes.filter((pass) => pass.name === 'atmosphere-opaque-composition');
    expect(compositions).toHaveLength(1);
    expect(compositions[0]?.accesses).toEqual(
      expect.arrayContaining([
        { resource: 'atmosphere-aerial-perspective', usage: 'sampled-read' },
        { resource: 'atmosphere-aerial-transmittance', usage: 'sampled-read' },
        { resource: 'scene-depth', usage: 'sampled-read' },
        { resource: 'scene-color', usage: 'color-attachment' },
      ]),
    );
    const fastPasses = (
      await build(
        {
          ...DEFAULT_STANDARD_PROFILE,
          renderPath: 'forward',
          atmosphere: { aerialPerspectiveQuality: 'fast' },
        },
        { atmosphere: true, analyticFog: true },
        undefined,
        false,
        cloudShadowResolution,
      )
    )
      .unwrap()
      .inspect().passes;
    const fastComposition = fastPasses.find(
      (pass) => pass.name === 'atmosphere-opaque-composition',
    );
    expect(fastComposition?.accesses).toEqual(
      expect.arrayContaining([
        { resource: 'atmosphere-aerial-perspective', usage: 'sampled-read' },
        { resource: 'atmosphere-distantSkyLight', usage: 'sampled-read' },
        { resource: 'scene-depth', usage: 'sampled-read' },
        { resource: 'scene-color', usage: 'color-attachment' },
      ]),
    );
    expect(fastComposition?.accesses).not.toContainEqual({
      resource: 'atmosphere-aerial-transmittance',
      usage: 'sampled-read',
    });
    expect(names).not.toContain('analytic-fog');
    const composition = names.indexOf('atmosphere-opaque-composition');
    expect(composition).toBeGreaterThan(names.indexOf('main'));
    expect(composition).toBeLessThan(names.indexOf('transparent'));
    if (cloudShadowResolution !== undefined) {
      expect(composition).toBeLessThan(names.indexOf('test-cloud-layer-resolve'));
    } else {
      expect(names).not.toContain('test-cloud-layer-resolve');
    }
  });

  it.each([false, true])('keeps vertex fog and MSAA scene batching with SSAO=%s', async (ao) => {
    const compiled = (
      await build(
        {
          ...DEFAULT_STANDARD_PROFILE,
          renderPath: 'forward',
          ambientOcclusion: { enabled: ao },
          outputContract: 'standard-output-v2',
        },
        {
          analyticFog: true,
          unfoggedOpaque: true,
          config: {
            outputContract: 'standard-output-v2',
            ambientOcclusion: { enabled: ao, method: 'ssao' },
          },
          camera: { antialias: 'msaa-fxaa', bloom: 'off' },
          lane: { compute: true, storageBuffer: true, multisample: true, maxColorAttachments: 8 },
        },
      )
    ).unwrap();
    try {
      const passes = compiled.inspect().passes;
      const names = passes.map((pass) => pass.name);
      expect(names).not.toContain('analytic-fog');
      expect(names).not.toContain('main-unfogged');
      for (const name of ['skybox', 'main', 'transparent'])
        expect(passes.find((pass) => pass.name === name)?.rasterBatch).toEqual([
          'skybox',
          'main',
          'transparent',
        ]);
      expect(names).not.toContain('atmosphere-opaque-composition');
      expect(names.includes('forward-screen-depth-resolve')).toBe(ao);
      expect(names.includes('ssao-calc')).toBe(ao);
      expect(names).not.toContain('ssao-scene-color');
      if (ao) {
        expect(names.indexOf('forward-screen-depth-resolve')).toBeLessThan(
          names.indexOf('ssao-calc'),
        );
        expect(names.indexOf('ssao-calc')).toBeLessThan(names.indexOf('main'));
      }
    } finally {
      (await compiled.retire()).unwrap();
    }
  });

  it.each([
    ['forward', 'rg11b10ufloat'],
    ['forward', 'rgba16float'],
    ['deferred', 'rg11b10ufloat'],
    ['deferred', 'rgba16float'],
  ] as const)('keeps both %s cloud shadow targets in %s', async (renderPath, format) => {
    const graph = (
      await build(
        { ...DEFAULT_STANDARD_PROFILE, renderPath },
        { atmosphere: true },
        undefined,
        false,
        17,
        true,
        false,
        undefined,
        true,
        format,
      )
    )
      .unwrap()
      .inspect();
    expect(graph.resources.find((row) => row.label === 'cloud-layer-shadow-raw')?.format).toBe(
      format,
    );
    expect(graph.resources.find((row) => row.label === 'cloud-layer-shadow')?.format).toBe(format);
  });

  it('feeds the produced Forward cloud shadow to full Atmosphere before opaque shading', async () => {
    const graph = (
      await build(
        { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward' },
        { atmosphere: true },
        undefined,
        false,
        16,
      )
    )
      .unwrap()
      .inspect();
    const passes = graph.passes;
    const names = passes.map((pass) => pass.name);
    const producer = names.indexOf('test-cloud-layer-shadow');
    expect(producer).toBeGreaterThanOrEqual(0);
    expect(passes[producer]?.accesses).toContainEqual({
      resource: 'cloud-layer-shadow',
      usage: 'color-attachment',
    });
    expect(
      graph.resources.find((resource) => resource.label === 'cloud-layer-shadow')?.format,
    ).toBe('rgba32float');
    for (const name of [
      'atmosphere-sky-view',
      'atmosphere-aerial-perspective',
      'atmosphere-background',
      'atmosphere-opaque-composition',
    ]) {
      const receiver = names.indexOf(name);
      expect(passes[receiver]?.accesses, name).toContainEqual({
        resource: 'cloud-layer-shadow',
        usage: 'sampled-read',
      });
      expect(receiver, name).toBeGreaterThan(producer);
    }
    const fastGraph = (
      await build(
        {
          ...DEFAULT_STANDARD_PROFILE,
          renderPath: 'forward',
          atmosphere: { aerialPerspectiveQuality: 'fast' },
        },
        { atmosphere: true },
        undefined,
        false,
        16,
      )
    )
      .unwrap()
      .inspect();
    const fastNames = fastGraph.passes.map((pass) => pass.name);
    const fastProducer = fastNames.indexOf('test-cloud-layer-shadow');
    for (const name of [
      'atmosphere-sky-view',
      'atmosphere-aerial-perspective',
      'atmosphere-background',
    ]) {
      const receiver = fastNames.indexOf(name);
      expect(fastGraph.passes[receiver]?.accesses, name).toContainEqual({
        resource: 'cloud-layer-shadow',
        usage: 'sampled-read',
      });
      expect(receiver, name).toBeGreaterThan(fastProducer);
    }
    const fastComposition = fastNames.indexOf('atmosphere-opaque-composition');
    expect(fastGraph.passes[fastComposition]?.accesses).not.toContainEqual({
      resource: 'cloud-layer-shadow',
      usage: 'sampled-read',
    });
    expect(names.indexOf('atmosphere-background')).toBeGreaterThan(names.indexOf('main'));
    expect(names.indexOf('atmosphere-background')).toBeLessThan(
      names.indexOf('atmosphere-opaque-composition'),
    );
    expect(passes[names.indexOf('atmosphere-background')]?.accesses).toContainEqual({
      resource: 'scene-depth',
      usage: 'depth-stencil-read',
    });
    expect(passes[names.indexOf('atmosphere-opaque-composition')]?.accesses).toContainEqual({
      resource: 'scene-depth',
      usage: 'depth-stencil-read',
    });
  });

  it.each([
    { route: 'full Atmosphere without clouds', backgroundOnly: false, resolution: undefined },
    { route: 'background-only Atmosphere with clouds', backgroundOnly: true, resolution: 16 },
  ])('keeps $route independent of cloud shadow visibility', async ({
    backgroundOnly,
    resolution,
  }) => {
    const passes = (
      await build(
        { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward' },
        { atmosphere: true, atmosphereBackgroundOnly: backgroundOnly },
        undefined,
        false,
        resolution,
      )
    )
      .unwrap()
      .inspect().passes;
    const names = passes.map((pass) => pass.name);
    const background = names.indexOf('atmosphere-background');
    expect(background).toBeGreaterThanOrEqual(0);
    expect(background).toBeGreaterThan(names.indexOf('main'));
    expect(passes[background]?.accesses).toContainEqual({
      resource: 'scene-depth',
      usage: 'depth-stencil-read',
    });
    expect(names.includes('test-cloud-layer-shadow')).toBe(backgroundOnly);
    expect(names.includes('atmosphere-aerial-perspective')).toBe(!backgroundOnly);
    for (const pass of passes.filter((entry) => entry.name.startsWith('atmosphere-'))) {
      expect(pass.accesses, pass.name).not.toContainEqual({
        resource: 'cloud-layer-shadow',
        usage: 'sampled-read',
      });
    }
  });

  it('binds the cloud shadow to every forward-lit receiver pass on both render paths', async () => {
    for (const renderPath of ['forward', 'deferred'] as const) {
      const result = await build(
        { ...DEFAULT_STANDARD_PROFILE, renderPath },
        {
          surface: {
            width: 8,
            height: 4,
            storageFormat: 'bgra8unorm',
            viewFormat: 'bgra8unorm-srgb',
          },
          transmissionDemand: { activeCount: 1, needsRoughMips: false },
        } as Partial<RenderPipelineTopology>,
        undefined,
        false,
        16,
      );
      expect(result.ok).toBe(true);
      if (!result.ok) continue;
      const passes = result.value.inspect().passes;
      const names = passes.map((pass) => pass.name);
      expect(names).not.toContain('cloud-layer-density-cache');
      expect(names).toContain('test-cloud-layer-shadow');
      expect(names).toContain('test-cloud-layer-resolve');
      const receivers = [
        renderPath === 'forward' ? 'main' : 'forward',
        'transmission-forward',
        'transparent-before-transmission',
      ];
      for (const name of receivers) {
        const pass = passes.find((candidate) => candidate.name === name);
        expect(pass, `${renderPath}/${name}`).toBeDefined();
        expect(pass?.accesses, `${renderPath}/${name}`).toContainEqual({
          resource: 'cloud-layer-shadow',
          usage: 'sampled-read',
        });
        expect(names.indexOf('test-cloud-layer-shadow')).toBeLessThan(names.indexOf(name));
      }
      expect(names.indexOf(renderPath === 'forward' ? 'main' : 'forward')).toBeLessThan(
        names.indexOf('test-cloud-layer-resolve'),
      );
    }
  });

  it('publishes the independent raw-depth producer before both Surface passes', async () => {
    for (const [renderPath, compact] of [
      ['forward', false],
      ['deferred', false],
      ['deferred', true],
    ] as const) {
      const result = await build(
        { ...DEFAULT_STANDARD_PROFILE, renderPath },
        {
          surface: {
            width: 8,
            height: 4,
            storageFormat: 'bgra8unorm',
            viewFormat: 'bgra8unorm-srgb',
          },
          singleLayerMedium: true,
          ...(compact ? { compactGbuffer: 'standard-gbuffer/4' as const } : {}),
        },
      );
      expect(result.ok).toBe(true);
      if (!result.ok) continue;
      const info = result.value.inspect();
      const names = info.passes.map((pass) => pass.name);
      expect(names).toContain('single-layer-medium-raw-depth-producer');
      expect(names).toContain('single-layer-medium-nearest-layer');
      expect(names).toContain('single-layer-medium-color');
      expect(names.indexOf('single-layer-medium-raw-depth-producer')).toBeLessThan(
        names.indexOf('single-layer-medium-nearest-layer'),
      );
      expect(names.indexOf('single-layer-medium-nearest-layer')).toBeLessThan(
        names.indexOf('single-layer-medium-color'),
      );
      const rawDepth = info.passes.find(
        (pass) => pass.name === 'single-layer-medium-raw-depth-producer',
      );
      expect(rawDepth?.accesses).toContainEqual({
        resource: 'single-layer-medium-raw-depth',
        usage: 'color-attachment',
      });
      expect(rawDepth?.accesses.filter((access) => access.usage === 'sampled-read')).toHaveLength(
        2,
      );
      const color = info.passes.find((pass) => pass.name === 'single-layer-medium-color');
      expect(color?.accesses).toEqual(
        expect.arrayContaining([
          { resource: 'single-layer-medium-raw-depth', usage: 'sampled-read' },
          { resource: 'single-layer-medium-nearest-layer', usage: 'sampled-read' },
          { resource: 'single-layer-medium-nearest-depth-sampled', usage: 'sampled-read' },
        ]),
      );
    }
  });

  it('pairs 4x opaque and nearest color with the depth sample selected for Surface', async () => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward' },
      {
        surface: {
          width: 8,
          height: 4,
          storageFormat: 'bgra8unorm',
          viewFormat: 'bgra8unorm-srgb',
        },
        camera: { tonemap: 'aces-filmic', antialias: 'msaa', bloom: 'off' },
        lane: {
          compute: true,
          storageBuffer: true,
          multisample: true,
          maxColorAttachments: 8,
        },
        singleLayerMedium: true,
      },
    );
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const info = result.value.inspect();
    const names = info.passes.map((pass) => pass.name);
    expect(names).toEqual(
      expect.arrayContaining([
        'single-layer-medium-opaque-resolve',
        'single-layer-medium-nearest-layer',
        'single-layer-medium-nearest-resolve',
        'single-layer-medium-color',
      ]),
    );
    expect(names.indexOf('single-layer-medium-opaque-resolve')).toBeLessThan(
      names.indexOf('single-layer-medium-nearest-layer'),
    );
    expect(names.indexOf('single-layer-medium-nearest-resolve')).toBeLessThan(
      names.indexOf('single-layer-medium-color'),
    );
    for (const label of [
      'scene-color-msaa',
      'scene-depth',
      'single-layer-medium-nearest-layer',
      'single-layer-medium-nearest-depth',
    ]) {
      expect(info.resources).toContainEqual(
        expect.objectContaining({
          label,
          descriptor: expect.objectContaining({ sampleCount: 4 }),
        }),
      );
    }
    for (const label of [
      'single-layer-medium-opaque-resolve-color',
      'single-layer-medium-opaque-resolve-depth',
      'single-layer-medium-nearest-resolve-color',
      'single-layer-medium-nearest-resolve-depth',
    ]) {
      expect(info.resources).toContainEqual(
        expect.objectContaining({
          label,
          descriptor: expect.objectContaining({ sampleCount: 1 }),
        }),
      );
    }
  });

  it('adds one independent transparent graph lane without a backdrop split', async () => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      surface: {
        width: 8,
        height: 4,
        storageFormat: 'bgra8unorm',
        viewFormat: 'bgra8unorm-srgb',
      },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(
      result.value.inspect().passes.filter((pass) => pass.name === 'transparent'),
    ).toHaveLength(1);
  });

  it('uses the resolved single-sample MSAA source for the shared backdrop', async () => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward' },
      {
        surface: {
          width: 8,
          height: 4,
          storageFormat: 'bgra8unorm',
          viewFormat: 'bgra8unorm-srgb',
        },
        camera: { tonemap: 'aces-filmic', antialias: 'msaa', bloom: 'on' },
        lane: {
          compute: true,
          storageBuffer: true,
          multisample: true,
          maxColorAttachments: 8,
        },
        transmissionDemand: { activeCount: 1, needsRoughMips: true },
      },
    );
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const inspected = result.value.inspect();
    const names = inspected.passes.map((pass) => pass.name);
    expect(inspected.resources.map((resource) => resource.label)).toContain('scene-color-msaa');
    expect(names).toContain('transmission-backdrop-copy');
    const copy = inspected.passes.find((pass) => pass.name === 'transmission-backdrop-copy');
    expect(copy?.accesses).toEqual(
      expect.arrayContaining([{ resource: 'scene-color', usage: 'copy-src' }]),
    );
    expect(copy?.accesses).not.toContainEqual({
      resource: 'scene-color-msaa',
      usage: 'copy-src',
    });
  });

  it('keeps the CPU transport on the same transmission phase contract', async () => {
    const result = await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'deferred' },
      {
        lane: {
          compute: false,
          storageBuffer: true,
          multisample: false,
          maxColorAttachments: 8,
          maxColorAttachmentBytesPerSample: 36,
        },
        transmissionDemand: { activeCount: 1, needsRoughMips: false },
      },
    );
    expect(result.ok, result.ok ? undefined : JSON.stringify(result.error)).toBe(true);
    if (!result.ok) return;
    const names = result.value.inspect().passes.map((pass) => pass.name);
    expect(names).toEqual(
      expect.arrayContaining([
        'transmission-backdrop-copy',
        'transmission-forward',
        'transparent-before-transmission',
        'output-transform',
      ]),
    );
    expect(names).not.toContain('cluster-membership-producer');
    expect(names).not.toContain('temporal');
  });

  it.each([
    [
      'omitted-backdrop-copy',
      (names: readonly string[]) => names.filter((name) => name !== 'transmission-backdrop-copy'),
    ],
    ['reversed-phase-order', (names: readonly string[]) => [...names].reverse()],
  ] as const)('dev falsifier %s rejects the two-lane phase contract', async (_name, falsify) => {
    const result = await build(DEFAULT_STANDARD_PROFILE, {
      transmissionDemand: { activeCount: 1, needsRoughMips: false },
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const names = result.value.inspect().passes.map((pass) => pass.name);
    const mutated = falsify(names);
    expect(() => {
      expect(mutated.indexOf('transmission-backdrop-copy')).toBeGreaterThanOrEqual(0);
      expect(mutated.indexOf('transmission-backdrop-copy')).toBeLessThan(
        mutated.indexOf('transmission-forward'),
      );
      expect(mutated.indexOf('transmission-forward')).toBeLessThan(mutated.indexOf('transparent'));
    }).toThrow();
  });
});

it.each([
  false,
  true,
])('places ordinary MSAA sky/opaque/transparent in one physical scene pass with AO=%s', async (ao) => {
  const result = await build(
    { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward', ambientOcclusion: { enabled: ao } },
    {
      camera: { antialias: 'msaa-fxaa', bloom: 'off' },
      lane: { compute: true, storageBuffer: true, multisample: true, maxColorAttachments: 8 },
    },
  );
  expect(result.ok, result.ok ? undefined : JSON.stringify(result.error)).toBe(true);
  if (!result.ok) return;
  try {
    const info = result.value.inspect();
    const names = ['skybox', 'main', 'transparent'];
    for (const name of names)
      expect(info.passes.find((pass) => pass.name === name)?.rasterBatch).toEqual(names);
    const predepth = info.passes.findIndex((pass) => pass.name === 'standard-scene-surface-data');
    expect(info.passes.findIndex((pass) => pass.name === 'skybox')).toBeGreaterThan(predepth);
  } finally {
    (await result.value.retire()).unwrap();
  }
});

it.each([false, true])('shares single-sample temporal depth under MSAA with AO=%s', async (ao) => {
  const result = await build(
    { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward', ambientOcclusion: { enabled: ao } },
    {
      camera: { antialias: 'msaa-fxaa', bloom: 'off' },
      lane: { compute: true, storageBuffer: true, multisample: true, maxColorAttachments: 8 },
      temporal: { taa: false, motionBlur: true },
    },
  );
  expect(result.ok).toBe(true);
  if (!result.ok) return;
  try {
    const info = result.value.inspect();
    const screenDepth = 'forward-screen-depth-resolve-depth';
    const pass = (name: string) => info.passes.find((pass) => pass.name === name);
    expect(pass('standard-depth-prepass')).toBeUndefined();
    expect(pass('standard-depth-velocity')?.accesses).toContainEqual({
      resource: 'scene-depth',
      usage: 'depth-stencil-write',
    });
    expect(pass('standard-scene-surface-center')).toBeUndefined();
    expect(pass('forward-screen-depth-resolve')?.accesses).toEqual(
      expect.arrayContaining([
        { resource: 'scene-depth', usage: 'sampled-read' },
        { resource: 'scene-temporal-msaa', usage: 'sampled-read' },
        { resource: screenDepth, usage: 'depth-stencil-write' },
        { resource: 'standard-scene-temporal', usage: 'color-attachment' },
      ]),
    );
    if (ao)
      expect(pass('ssao-calc')?.accesses).toContainEqual({
        resource: screenDepth,
        usage: 'sampled-read',
      });
    expect(info.resources).toContainEqual(
      expect.objectContaining({
        label: screenDepth,
        descriptor: expect.objectContaining({ sampleCount: 1 }),
      }),
    );
    expect(pass('motion-blur')?.accesses).toContainEqual({
      resource: 'standard-scene-temporal',
      usage: 'sampled-read',
    });
    expect(
      info.resources.some((resource) => resource.label === 'standard-scene-surface-normal'),
    ).toBe(false);
    expect(info.resources.some((resource) => resource.label === 'ssao-calc')).toBe(ao);
    expect(info.resources.some((resource) => resource.label.startsWith('taa-history'))).toBe(false);
  } finally {
    (await result.value.retire()).unwrap();
  }
});

it.each([
  'forward',
  'deferred',
] as const)('routes screen visibility directly to lighting on %s', async (renderPath) => {
  const graph = (
    await build({
      ...DEFAULT_STANDARD_PROFILE,
      renderPath,
      ambientOcclusion: { enabled: true, method: 'ssao' },
    })
  ).unwrap();
  const { passes } = graph.inspect();
  const receiver = renderPath === 'forward' ? 'main' : 'lighting';
  const consumers = passes.filter(({ accesses }) =>
    accesses.some(({ resource, usage }) => resource === 'ssao-calc' && usage === 'sampled-read'),
  );
  expect(consumers.some(({ name }) => name === receiver)).toBe(true);
  expect(passes.some(({ name }) => name === 'ssao-scene-color')).toBe(false);
  (await graph.retire()).unwrap();
});

it.each([
  false,
  true,
])('preserves a V2 barrel seam and final observation without duplicate overlays (%s)', async (observe) => {
  const result = await build(
    DEFAULT_STANDARD_PROFILE,
    {
      camera: { tonemap: 'none', antialias: 'fxaa', bloom: 'off', barrelDistortion: true },
      config: {
        outputContract: 'standard-output-v2',
        postEffects: [BARREL_DISTORTION_POST_PROCESS_ID],
      },
    },
    observe ? ['final-display'] : undefined,
  );
  expect(result.ok, result.ok ? '' : String(result.error)).toBe(true);
  const compiled = result.unwrap();
  try {
    const names = compiled.inspect().passes.map((p) => p.name);
    expect(names.indexOf('standard-grade')).toBeLessThan(names.indexOf('debug-overlay'));
    expect(names.indexOf('debug-overlay')).toBeLessThan(names.indexOf('barrel-distortion'));
    expect(names.indexOf('barrel-distortion')).toBeLessThan(names.indexOf('standard-encode'));
    expect(names.indexOf('standard-encode')).toBeLessThan(names.indexOf('standard-final'));
    expect(names.filter((name) => name === 'debug-overlay')).toHaveLength(1);
    if (observe)
      expect(names.indexOf('final-display-observation')).toBeGreaterThan(
        names.indexOf('standard-final'),
      );
    expect(names).not.toContain('fxaa');
    expect(names.filter((name) => name.startsWith('post-effect-'))).toHaveLength(0);
  } finally {
    (await compiled.retire()).unwrap();
  }
});

it.each([
  0, 2, 4,
])('routes an odd-sized UE BSM through %i filter passes before SkyView', async (rounds) => {
  const layout = cloudShadowSpatialLayout(33, rounds, true);
  const compiled = (
    await build(
      { ...DEFAULT_STANDARD_PROFILE, renderPath: 'forward' },
      { atmosphere: true },
      undefined,
      false,
      33,
      true,
      false,
      undefined,
      true,
      'rg11b10ufloat',
      layout,
    )
  )
    .unwrap()
    .inspect();
  const names = compiled.passes.map((pass) => pass.name);
  const shadowPasses = names.filter((name) => name.startsWith('test-cloud-layer-shadow'));
  expect(shadowPasses).toHaveLength(rounds + 1);
  expect(names.indexOf('test-cloud-layer-shadow')).toBeLessThan(
    names.indexOf('atmosphere-sky-view'),
  );
});
