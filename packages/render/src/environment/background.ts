import {
  type GraphBuffer,
  type RenderGraphBuilder,
  RenderGraphError,
} from '@forgeax/engine-render-graph';
import type {
  BindGroup,
  BindGroupLayout,
  Buffer,
  RenderPipeline,
  RhiDevice,
  Sampler,
  TextureView,
} from '@forgeax/engine-rhi';
import { RhiError } from '@forgeax/engine-rhi';
import { err, ok, type Result, shaderSourceDescriptor } from '@forgeax/engine-types';
import {
  bgBuf,
  bglBuf,
  bglSamp,
  bglTex,
  bgSamp,
  bgView,
  createFullscreenRenderPipeline,
  STAGE_F,
} from '../assembly/bgl-helpers';
import type { AtmosphereParameters } from '../extract/environment';
import { tryResult } from '../gpu-resource';
import type { AtmosphereTextureContent } from '../hdrp-buffers';
import type { StandardClusterGraphBuffers } from '../pipeline/standard-lighting/graph';
import {
  ATMOSPHERE_SKY_FACES,
  atmosphereSkyCubePass,
  SkyPass,
} from '../record/gpu-pass-timing/sky-pass-names';
import type { _InternalRenderPipelineContext } from '../record/render-context';
import { VIEW_UNIFORM_BYTES } from '../record/view-ubo';
import type {
  RenderPipelineFrame,
  RenderPipelineTarget,
  RenderPipelineTopology,
} from '../render-pipeline';
import type { SelectedEnvironmentFrame, SunCandidate } from './frame';
import { addAtmosphereIbl, type GraphEnvironment } from './ibl';
import {
  type AtmosphereSkyLutOptions,
  addAtmosphereLuts,
  addAtmosphereRasterPass,
  addAtmosphereSkyLuts,
  atmosphereRasterWriter,
  type GraphAtmosphere,
  importAtmosphere2dTable,
  importAtmosphereViewUniform,
  requireAtmosphereShader,
} from './luts';
import {
  type AtmosphereCaptureBaseline,
  type AtmosphereOptInParameters,
  atmosphereStorage,
  atmosphereViewKey,
  sameAtmosphereParameters,
  stageAtmospherePublish,
} from './storage';
import { writeAtmosphereUniform } from './uniform';
import {
  type AtmosphereVisibility,
  atmosphereVisibilityAccesses,
  atmosphereVisibilityDirty,
  atmosphereVisibilityLayout,
  bindAtmosphereVisibility,
  stageAtmosphereCloudVisibility,
} from './visibility';

const CUBE_SIZE = 128;
const SKY_CAPTURE_COLOR_REL_TOLERANCE = 0.02;

function skyCaptureCoalescingConfig(
  atmosphere: AtmosphereParameters,
): { readonly minSunCos: number; readonly maxDeferSeconds: number } | undefined {
  const opt = atmosphere as AtmosphereOptInParameters;
  const minAngleDeg = opt.skyCaptureMinAngleDeg ?? 0;
  const maxDeferSeconds = opt.skyCaptureMaxDeferSeconds ?? 0;
  if (
    !Number.isFinite(minAngleDeg) ||
    !Number.isFinite(maxDeferSeconds) ||
    minAngleDeg <= 0 ||
    maxDeferSeconds <= 0
  ) {
    return undefined;
  }
  return {
    minSunCos: Math.cos((Math.min(minAngleDeg, 180) * Math.PI) / 180),
    maxDeferSeconds,
  };
}

function readCaptureTimeSeconds(context: _InternalRenderPipelineContext): number | undefined {
  try {
    const elapsed = context.world?.time?.elapsed;
    return typeof elapsed === 'number' && Number.isFinite(elapsed) ? elapsed : undefined;
  } catch {
    return undefined;
  }
}

function captureBaselineOf(
  environment: SelectedEnvironmentFrame | undefined,
  timeSeconds: number | undefined,
): AtmosphereCaptureBaseline | undefined {
  if (environment?.source.kind !== 'atmosphere' || environment.sun === undefined) return undefined;
  return {
    entityKey: environment.source.entityKey,
    sourceKey: environment.source.sourceKey,
    atmosphere: environment.source.atmosphere,
    sun: environment.sun,
    timeSeconds,
  };
}

function sunDirectionCos(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): number {
  const al = Math.hypot(a[0], a[1], a[2]);
  const bl = Math.hypot(b[0], b[1], b[2]);
  if (al <= 1e-6 || bl <= 1e-6) return -1;
  return (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (al * bl);
}

function sameEffectiveSunColor(previous: SunCandidate, next: SunCandidate): boolean {
  let prevMax = 0;
  let nextMax = 0;
  let maxDiff = 0;
  for (let axis = 0; axis < 3; axis++) {
    const prev = (previous.color[axis] ?? 0) * previous.intensity;
    const curr = (next.color[axis] ?? 0) * next.intensity;
    prevMax = Math.max(prevMax, Math.abs(prev));
    nextMax = Math.max(nextMax, Math.abs(curr));
    maxDiff = Math.max(maxDiff, Math.abs(curr - prev));
  }
  const scale = Math.max(prevMax, nextMax);
  if (scale <= 1e-6) return maxDiff <= 1e-6;
  return maxDiff / scale < SKY_CAPTURE_COLOR_REL_TOLERANCE;
}

function canDeferAtmosphereCapture(
  baseline: AtmosphereCaptureBaseline,
  environment: SelectedEnvironmentFrame,
  timeSeconds: number | undefined,
): boolean {
  if (environment.source.kind !== 'atmosphere' || environment.sun === undefined) return false;
  const coalescing = skyCaptureCoalescingConfig(environment.source.atmosphere);
  if (coalescing === undefined) return false;
  if (
    timeSeconds === undefined ||
    baseline.timeSeconds === undefined ||
    timeSeconds < baseline.timeSeconds ||
    timeSeconds - baseline.timeSeconds >= coalescing.maxDeferSeconds
  ) {
    return false;
  }
  const source = environment.source;
  if (source.entityKey !== baseline.entityKey || source.sourceKey !== baseline.sourceKey) {
    return false;
  }
  if (!sameAtmosphereParameters(baseline.atmosphere, source.atmosphere)) return false;
  if (environment.sun.entityKey !== baseline.sun.entityKey) return false;
  if (sunDirectionCos(baseline.sun.direction, environment.sun.direction) < coalescing.minSunCos) {
    return false;
  }
  return sameEffectiveSunColor(baseline.sun, environment.sun);
}

/** Rebuilds synchronously on every environmentSignature change by default; coalesces micro-steps when opted in. */
export function atmosphereCaptureDirty(frame: RenderPipelineFrame, mode: 'full' | 'sky'): boolean {
  const context = frame as _InternalRenderPipelineContext;
  if (mode !== 'full' && context.skylight === undefined) return false;
  const storage = atmosphereStorage(frame);
  if (storage.recordedEncoder === frame.encoder) return false;
  const environment = context.frameState.environmentFrame;
  if (
    environment === undefined ||
    environment.environmentSignature === storage.submittedSignature
  ) {
    return false;
  }
  if (
    context.capturedAtmosphere !== undefined ||
    storage.submittedSignature === undefined ||
    storage.submittedCapture === undefined
  ) {
    return true;
  }
  return !canDeferAtmosphereCapture(
    storage.submittedCapture,
    environment,
    readCaptureTimeSeconds(context),
  );
}

/** Group 0 of the `atmosphere_background` program, shared by scene and capture backgrounds. */
export function createAtmosphereBackgroundLayout(device: RhiDevice): BindGroupLayout {
  return device
    .createBindGroupLayout({
      entries: [
        bglTex(0, STAGE_F),
        bglSamp(1, STAGE_F),
        bglBuf(2, STAGE_F, 'uniform', undefined, VIEW_UNIFORM_BYTES),
        bglTex(3, STAGE_F),
        bglTex(4, STAGE_F),
      ],
    })
    .unwrap();
}

export function createAtmosphereBackgroundGroup(
  device: RhiDevice,
  layout: BindGroupLayout,
  input: {
    readonly sky: TextureView;
    readonly sampler: Sampler;
    readonly viewBuffer: Buffer;
    readonly viewOffset: number;
    readonly transmittance: TextureView;
    readonly multiple: TextureView;
  },
): BindGroup {
  return device
    .createBindGroup({
      layout,
      entries: [
        bgView(0, input.sky),
        bgSamp(1, input.sampler),
        bgBuf(2, input.viewBuffer, input.viewOffset, VIEW_UNIFORM_BYTES),
        bgView(3, input.transmittance),
        bgView(4, input.multiple),
      ],
    })
    .unwrap();
}

export interface DeferredAtmosphereBackground {
  readonly addBackgroundPass: (
    depth: RenderPipelineTarget,
    resolve?: RenderPipelineTarget,
  ) => Result<void, RenderGraphError>;
}

export type StandardAtmosphereResult = GraphEnvironment & {
  readonly deferredBackground?: DeferredAtmosphereBackground | undefined;
};

type AtmosphereBackgroundOptions =
  | {
      readonly mode: 'full';
      readonly computeSkySh?: boolean;
      readonly fastAerialPerspective?: boolean | undefined;
      readonly clusters?: StandardClusterGraphBuffers | null | undefined;
      readonly ue5?: boolean;
      readonly realtimeSkyCapture?: boolean;
      readonly skyOptions?: AtmosphereSkyLutOptions | undefined;
      readonly deferBackground?: boolean | undefined;
    }
  | {
      readonly mode: 'sky';
      readonly computeSkySh?: boolean;
      readonly skyOptions?: AtmosphereSkyLutOptions | undefined;
      readonly deferBackground?: boolean | undefined;
    };

function canUseAtmosphereSkyLut(frame: RenderPipelineFrame): boolean {
  const context = frame as _InternalRenderPipelineContext;
  if (context.capturedAtmosphere !== undefined) return false;
  if (context.runtime.viewContext?.captureView !== undefined) return false;
  if (frame.camera.projection === 'orthographic') return false;
  const env = context.frameState?.environmentFrame;
  if (env?.source.kind !== 'atmosphere') return false;
  const atmo = env.source.atmosphere;
  const px = (frame.camera.position[0] ?? 0) * 0.001 - (atmo.groundOrigin[0] ?? 0) * 0.001;
  const py =
    (frame.camera.position[1] ?? 0) * 0.001 -
    (atmo.groundOrigin[1] ?? 0) * 0.001 +
    atmo.planetRadius * 0.001;
  const pz = (frame.camera.position[2] ?? 0) * 0.001 - (atmo.groundOrigin[2] ?? 0) * 0.001;
  const topKm = (atmo.planetRadius + atmo.atmosphereHeight) * 0.001;
  return Math.hypot(px, py, pz) < topKm - 0.01;
}

function addFullAtmosphereTables(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  options: AtmosphereBackgroundOptions,
  parameters: GraphBuffer,
  dirty: (frame: RenderPipelineFrame) => boolean,
  visibility: AtmosphereVisibility,
) {
  if (options.mode !== 'full') return undefined;
  if (options.clusters?.kind === 'texture' && options.ue5 !== true)
    return addAtmospherePackedLuts(
      graph,
      options.clusters,
      parameters,
      dirty,
      visibility,
      options.fastAerialPerspective,
      options.skyOptions,
    );
  return addAtmosphereLuts(
    graph,
    parameters,
    dirty,
    visibility,
    options.fastAerialPerspective,
    options.ue5,
    options.realtimeSkyCapture,
    options.skyOptions,
  );
}

function atmosphereBackgroundCapture(options: AtmosphereBackgroundOptions) {
  const ue5 = options.mode === 'full' && options.ue5 === true;
  const directCapture = options.mode === 'full' && ue5 && options.realtimeSkyCapture !== true;
  return { ue5, directCapture };
}

/** One device-owned sky cube feeds the graph background; the sun disc is added only there. */
export function addStandardAtmosphere(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  color: RenderPipelineTarget,
  visibility: AtmosphereVisibility,
  clusters?: StandardClusterGraphBuffers | null,
  options?: { readonly deferBackground?: boolean | undefined },
): Result<StandardAtmosphereResult | undefined, RenderGraphError> {
  if (topology.atmosphere !== true) return ok(undefined);
  const computeSkySh = topology.lane.compute && topology.lane.storageBuffer;
  const skyOptions: AtmosphereSkyLutOptions = {
    variableSteps: topology.standardProfile?.atmosphere?.skyViewVariableSteps === true,
    positionQuantizationM: topology.standardProfile?.atmosphere?.skyViewPositionQuantizationM ?? 0,
  };
  const deferBackground = options?.deferBackground === true;
  if (topology.atmosphereBackgroundOnly === true)
    return addAtmosphereBackground(
      graph,
      color,
      {},
      { mode: 'sky', computeSkySh, skyOptions, deferBackground },
    );
  return addAtmosphereBackground(graph, color, visibility, {
    mode: 'full',
    clusters,
    computeSkySh,
    fastAerialPerspective:
      topology.standardProfile?.atmosphere?.aerialPerspectiveQuality === 'fast',
    ue5: topology.standardProfile?.atmosphereLutModel === 'ue5-desktop',
    realtimeSkyCapture: topology.standardProfile?.realtimeSkyCapture === true,
    skyOptions,
    deferBackground,
  });
}

interface BackgroundRenderState {
  cubePipeline: RenderPipeline;
  cubeLayout: BindGroupLayout;
  backgroundPipeline: RenderPipeline;
  backgroundLutPipeline: RenderPipeline;
  backgroundDepthPipeline?: RenderPipeline;
  backgroundDepthLutPipeline?: RenderPipeline;
  backgroundDepthFormat?: GPUTextureFormat;
  backgroundLayout: BindGroupLayout;
  backgroundPipelineLayout: import('@forgeax/engine-rhi').PipelineLayout;
  backgroundModule: import('@forgeax/engine-rhi').ShaderModule;
  sampler: Sampler;
  cubeBinding?: {
    readonly params: Buffer;
    readonly sky: TextureView;
    readonly group: BindGroup;
  };
}

function createBackgroundPipelinePair(
  device: RhiDevice,
  state: Pick<BackgroundRenderState, 'backgroundPipelineLayout' | 'backgroundModule'>,
  color: RenderPipelineTarget,
  depthFormat?: GPUTextureFormat,
) {
  const depthStencil =
    depthFormat === undefined
      ? undefined
      : {
          format: depthFormat,
          depthWriteEnabled: false,
          depthCompare: 'equal' as const,
        };
  const make = (label: string, fragmentEntry: string) =>
    createFullscreenRenderPipeline(device, {
      label,
      layout: state.backgroundPipelineLayout,
      module: state.backgroundModule,
      vertexEntry: 'atmosphere_background_vs',
      fragmentEntry,
      targets: [{ format: color.format }],
      sampleCount: color.sampleCount,
      ...(depthStencil === undefined ? {} : { depthStencil }),
    }).unwrap();
  return {
    full: make(
      depthFormat === undefined ? 'atmosphere_background' : 'atmosphere_background_depth',
      'atmosphere_background_fs',
    ),
    lut: make(
      depthFormat === undefined ? 'atmosphere_background_lut' : 'atmosphere_background_depth_lut',
      'atmosphere_background_lut_fs',
    ),
  };
}

export function addAtmosphereBackground(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  color: RenderPipelineTarget,
  visibility: AtmosphereVisibility = {},
  options: AtmosphereBackgroundOptions = { mode: 'full' },
): Result<StandardAtmosphereResult, RenderGraphError> {
  return tryResult<StandardAtmosphereResult, RenderGraphError>((u) => {
    const mode = options.mode;
    const { ue5, directCapture } = atmosphereBackgroundCapture(options);
    const cube = u(
      graph.importTexture(
        'atmosphere-sky',
        {
          format: 'rgba16float',
          size: { width: CUBE_SIZE, height: CUBE_SIZE, depthOrArrayLayers: 6 },
          usage: 0x14,
        },
        (frame) => atmosphereStorage(frame).sky,
      ),
    );
    const cubeView = u(graph.view(cube, { dimension: 'cube', arrayLayerCount: 6 }));
    const params = u(
      graph.importBuffer(
        'atmosphere-params',
        { size: VIEW_UNIFORM_BYTES, usage: 0x48 },
        (frame) => atmosphereStorage(frame).params,
      ),
    );
    const vertices = u(
      graph.importBuffer(
        'atmosphere-face-vertices',
        { size: 6 * 3 * 3 * 4, usage: 0x28 },
        (frame) => atmosphereStorage(frame).vertices,
      ),
    );
    const view = u(importAtmosphereViewUniform(graph, 'atmosphere-view'));
    let state: BackgroundRenderState | undefined;
    const frameOf = (frame: RenderPipelineFrame) => frame as _InternalRenderPipelineContext;
    const dirty = (frame: RenderPipelineFrame) => atmosphereCaptureDirty(frame, mode);
    const values = new Float32Array(VIEW_UNIFORM_BYTES / Float32Array.BYTES_PER_ELEMENT);
    u(
      graph.addCopyPass('atmosphere-prepare', {
        accesses: [{ resource: params, usage: 'copy-dst' }],
        executeIf: dirty,
        encodeDirect: (_graphencoder, frame, resources) => {
          const environment = frameOf(frame).frameState.environmentFrame;
          const sun = environment?.sun;
          if (environment?.source.kind !== 'atmosphere' || sun === undefined) {
            throw RhiError.runtimeFailure(
              'selected Atmosphere frame carries its directional sun',
              'publish the validated resource-owner environment frame before graph recording',
            );
          }
          const settings = environment.source.atmosphere;
          for (let axis = 0; axis < 3; axis++) {
            values[16 + axis] = -(sun.direction[axis] ?? 0);
            values[20 + axis] = (sun.color[axis] ?? 0) * sun.intensity;
          }
          values.set(settings.capturePosition, 24);
          writeAtmosphereUniform(values, 292, settings, 0, ue5 ? 0 : undefined);
          frame.runtime.device.queue
            .writeBuffer(resources.buffer(params).unwrap(), 0, values)
            .unwrap();
        },
      }),
    );
    const full = addFullAtmosphereTables(graph, options, params, dirty, visibility);
    const fullValue = full === undefined ? undefined : u(full);
    const tables =
      fullValue ??
      u(addAtmosphereSkyLuts(graph, { parameters: params, dirty }, {}, options.skyOptions));
    const ensureState = (frame: RenderPipelineFrame) => {
      if (state !== undefined) return state;
      const { source: sources, factory } = requireAtmosphereShader(
        frame.runtime,
        frame.atmosphereShaders,
        'shader manifest includes the Atmosphere cube and background programs',
        'rebuild the Engine shader manifest with the package-owned Atmosphere entries',
      );
      const device = frame.runtime.device;
      const cubeModule = factory
        .createShaderModule(shaderSourceDescriptor(sources.cube, 'atmosphere_cube'))
        .unwrap();
      const backgroundModule = factory
        .createShaderModule(shaderSourceDescriptor(sources.background, 'atmosphere_background'))
        .unwrap();
      const cubeLayout = device
        .createBindGroupLayout({
          entries: [
            bglBuf(0, STAGE_F, 'uniform', undefined, VIEW_UNIFORM_BYTES),
            ...(directCapture ? [bglTex(4, STAGE_F), bglTex(5, STAGE_F)] : [bglTex(1, STAGE_F)]),
            bglSamp(3, STAGE_F),
          ],
        })
        .unwrap();
      const backgroundLayout = createAtmosphereBackgroundLayout(device);
      const backgroundPipelineLayout = device
        .createPipelineLayout({
          bindGroupLayouts: [backgroundLayout, atmosphereVisibilityLayout(device)],
        })
        .unwrap();
      const cubePipeline = device
        .createRenderPipeline({
          label: 'atmosphere_cube',
          layout: device.createPipelineLayout({ bindGroupLayouts: [cubeLayout] }).unwrap(),
          vertex: {
            module: cubeModule,
            entryPoint: 'atmosphere_cubemap_vs',
            buffers: [
              {
                arrayStride: 12,
                attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
              },
            ],
          },
          fragment: {
            module: cubeModule,
            entryPoint: directCapture ? 'atmosphere_cubemap_ue5_fs' : 'atmosphere_cubemap_fs',
            targets: [{ format: 'rgba16float' }],
          },
          primitive: { topology: 'triangle-list', cullMode: 'none' },
        })
        .unwrap();
      const pair = createBackgroundPipelinePair(
        device,
        { backgroundPipelineLayout, backgroundModule },
        color,
      );
      const sampler = device
        .createSampler({ minFilter: 'linear', magFilter: 'linear', mipmapFilter: 'linear' })
        .unwrap();
      state = {
        cubePipeline,
        cubeLayout,
        backgroundPipeline: pair.full,
        backgroundLutPipeline: pair.lut,
        backgroundLayout,
        backgroundPipelineLayout,
        backgroundModule,
        sampler,
      };
      return state;
    };
    for (let face = 0; face < ATMOSPHERE_SKY_FACES; face += 1) {
      const faceView = u(
        graph.view(cube, { dimension: '2d', baseArrayLayer: face, arrayLayerCount: 1 }),
      );
      u(
        graph.addRasterPass(atmosphereSkyCubePass(face), {
          accesses: [
            { resource: faceView, usage: 'color-attachment' },
            { resource: params, usage: 'uniform-read' },
            { resource: vertices, usage: 'vertex-read' },
            ...(directCapture
              ? [tables.transmittance, tables.multipleScattering]
              : [tables.captureSky]
            ).map((resource) => ({ resource, usage: 'sampled-read' as const })),
          ],
          colorAttachments: [{ view: faceView, loadOp: 'clear', storeOp: 'store' }],
          executeIf: dirty,
          encodeDirect: (pass, frame, resources) => {
            const current = ensureState(frame);
            const uniform = resources.buffer(params).unwrap();
            const sky = resources.textureView(tables.captureSky).unwrap();
            if (current.cubeBinding?.params !== uniform || current.cubeBinding.sky !== sky) {
              const captureBindings = directCapture
                ? [
                    bgView(4, resources.textureView(tables.transmittance).unwrap()),
                    bgView(5, resources.textureView(tables.multipleScattering).unwrap()),
                  ]
                : [bgView(1, sky)];
              const group = frame.runtime.device
                .createBindGroup({
                  layout: current.cubeLayout,
                  entries: [
                    bgBuf(0, uniform, undefined, VIEW_UNIFORM_BYTES),
                    ...captureBindings,
                    bgSamp(3, current.sampler),
                  ],
                })
                .unwrap();
              current.cubeBinding = { params: uniform, sky, group };
            }
            pass.setPipeline(current.cubePipeline);
            pass.setBindGroup(0, current.cubeBinding.group);
            pass.setVertexBuffer(0, resources.buffer(vertices).unwrap());
            pass.draw(3, 1, face * 3, 0);
            if (face === 5) {
              const context = frameOf(frame);
              const environment = context.frameState.environmentFrame;
              const signature = environment?.environmentSignature;
              const baseline = captureBaselineOf(environment, readCaptureTimeSeconds(context));
              const storage = atmosphereStorage(frame);
              stageAtmospherePublish(context.frameState, () => {
                storage.submittedSignature = signature;
                storage.submittedCapture = baseline;
              });
            }
          },
        }),
      );
    }
    const ibl = u(addAtmosphereIbl(graph, cubeView, options.computeSkySh === true, dirty));
    const addSkyPass = (
      depth?: RenderPipelineTarget,
      resolve?: RenderPipelineTarget,
    ): Result<void, RenderGraphError> =>
      graph.addRasterPass(SkyPass.atmosphereBackground, {
        accesses: [
          ...atmosphereVisibilityAccesses(visibility),
          { resource: tables.skyView, usage: 'sampled-read' },
          { resource: tables.transmittance, usage: 'sampled-read' },
          { resource: tables.multipleScattering, usage: 'sampled-read' },
          { resource: view, usage: 'uniform-read' },
          { resource: color.view, usage: 'color-attachment' },
          ...(resolve === undefined
            ? []
            : [{ resource: resolve.view, usage: 'color-attachment' as const }]),
          ...(depth === undefined
            ? []
            : [{ resource: depth.view, usage: 'depth-stencil-read' as const }]),
        ],
        colorAttachments: [
          {
            view: color.view,
            ...(resolve === undefined ? {} : { resolveTarget: resolve.view }),
            loadOp: depth === undefined ? 'clear' : 'load',
            storeOp: 'store',
          },
        ],
        ...(depth === undefined
          ? {}
          : {
              depthStencilAttachment: {
                view: depth.view,
                depthReadOnly: true,
                ...(depth.format.includes('stencil') ? { stencilReadOnly: true } : {}),
              },
            }),
        encodeDirect: (pass, frame, resources) => {
          const current = ensureState(frame);
          const lutOnly = canUseAtmosphereSkyLut(frame);
          let pipeline: RenderPipeline;
          if (depth !== undefined) {
            if (
              current.backgroundDepthPipeline === undefined ||
              current.backgroundDepthFormat !== depth.format
            ) {
              const pair = createBackgroundPipelinePair(
                frame.runtime.device,
                current,
                color,
                depth.format,
              );
              current.backgroundDepthPipeline = pair.full;
              current.backgroundDepthLutPipeline = pair.lut;
              current.backgroundDepthFormat = depth.format;
            }
            pipeline =
              lutOnly && current.backgroundDepthLutPipeline !== undefined
                ? current.backgroundDepthLutPipeline
                : current.backgroundDepthPipeline;
          } else {
            pipeline = lutOnly ? current.backgroundLutPipeline : current.backgroundPipeline;
          }
          const backgroundGroup = createAtmosphereBackgroundGroup(
            frame.runtime.device,
            current.backgroundLayout,
            {
              sky: resources.textureView(tables.skyView).unwrap(),
              sampler: current.sampler,
              viewBuffer: resources.buffer(view).unwrap(),
              viewOffset: 0,
              transmittance: resources.textureView(tables.transmittance).unwrap(),
              multiple: resources.textureView(tables.multipleScattering).unwrap(),
            },
          );
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, backgroundGroup);
          bindAtmosphereVisibility(pass, frame, resources, view, visibility);
          pass.draw(3);
        },
      });
    if (options.deferBackground === true) {
      return {
        ...ibl,
        ...(fullValue === undefined ? {} : { atmosphere: fullValue }),
        deferredBackground: { addBackgroundPass: (depth, resolve) => addSkyPass(depth, resolve) },
      };
    }
    u(addSkyPass());
    return { ...ibl, ...(fullValue === undefined ? {} : { atmosphere: fullValue }) };
  });
}

type PackedCluster = Extract<StandardClusterGraphBuffers, { kind: 'texture' }>;

function packedContentDirty(
  content: AtmosphereTextureContent,
  key: string,
  frame: RenderPipelineFrame,
): boolean {
  return content.recordedEncoder === frame.encoder
    ? content.recordedKey !== key
    : content.submittedKey !== key;
}

/** Full no-storage atmosphere uses the existing integer Cluster transport, without another material texture slot. */
export function addAtmospherePackedLuts(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  clusters: PackedCluster,
  captureParameters: GraphBuffer,
  captureDirty: (frame: RenderPipelineFrame) => boolean,
  visibility: AtmosphereVisibility,
  fastAerialPerspective = false,
  skyOptions?: AtmosphereSkyLutOptions,
): Result<GraphAtmosphere, RenderGraphError> {
  const region = clusters.textureLayout.atmosphere;
  if (region === undefined)
    return err(
      new RenderGraphError({
        code: 'resource-descriptor-invalid',
        expected: 'a disjoint 50-row atmosphere Cluster footer',
        hint: 'reserve the full atmosphere region in the selected Cluster texture',
        detail: {
          resourceLabel: 'standard-cluster-tables',
          field: 'atmosphere-region',
          expected: '50 rows',
          actual: 'missing',
        },
      }),
    );
  return tryResult<GraphAtmosphere, RenderGraphError>((u) => {
    const tables = u(
      addAtmosphereSkyLuts(
        graph,
        { parameters: captureParameters, dirty: captureDirty },
        visibility,
        skyOptions,
      ),
    );
    const distantView = u(
      importAtmosphere2dTable(
        graph,
        'atmosphere-distant-sky-light-fragment',
        1,
        1,
        (frame) => atmosphereStorage(frame).distantSkyLight,
      ),
    );
    const view = u(importAtmosphereViewUniform(graph, 'atmosphere-packed-view'));
    const mediumKey = (frame: RenderPipelineFrame) =>
      atmosphereStorage(frame).environment.environmentSignature;
    const { transmittance, multipleScattering } = tables;
    for (const stage of [
      {
        name: 'distant_sky_light',
        target: distantView,
        inputs: [transmittance, multipleScattering],
        parameters: captureParameters,
        packed: false,
        aerial: false,
      },
      {
        name: 'packed_medium',
        target: clusters.texture,
        inputs: [transmittance, multipleScattering, distantView],
        parameters: captureParameters,
        packed: true,
        aerial: false,
      },
      {
        name: 'packed_aerial',
        target: clusters.texture,
        inputs: [transmittance, multipleScattering],
        parameters: view,
        packed: true,
        aerial: true,
      },
    ] as const) {
      const localVisibility = stage.aerial ? visibility : {};
      const content = (frame: RenderPipelineFrame) =>
        clusters.resolve(frame).atmosphereContent[stage.aerial ? 'aerial' : 'medium'];
      const key = stage.aerial
        ? (frame: RenderPipelineFrame) =>
            `${Number(fastAerialPerspective)}:${atmosphereViewKey(frame, 'aerial')}`
        : mediumKey;
      const writer = atmosphereRasterWriter(stage.parameters, stage.inputs, {
        entry: `atmosphere_${stage.name}_fragment`,
        format: stage.packed ? 'rgba32uint' : 'rgba16float',
        sampler: stage.name !== 'packed_medium',
        visibility: stage.name === 'packed_medium' ? undefined : visibility,
        expected: 'published full atmosphere fragment kernels',
      });
      u(
        addAtmosphereRasterPass(
          graph,
          `atmosphere-${stage.name.replaceAll('_', '-')}-fragment`,
          stage.target,
          writer,
          localVisibility,
          {
            loadOp: stage.packed ? 'load' : 'clear',
            executeIf:
              stage.name === 'distant_sky_light'
                ? captureDirty
                : (frame) =>
                    (!stage.aerial ||
                      (frame as _InternalRenderPipelineContext).capturedAtmosphere === undefined) &&
                    (atmosphereVisibilityDirty(frame, localVisibility) ||
                      packedContentDirty(content(frame), key(frame), frame)),
            afterBind: stage.packed
              ? (pass) => {
                  const sliceCount = fastAerialPerspective ? 16 : 32;
                  const y = region.originY + (stage.aerial ? region.writeHeight - sliceCount : 0);
                  const height = stage.aerial ? sliceCount : 18;
                  pass.setViewport(0, y, 1024, height, 0, 1);
                  pass.setScissorRect(0, y, 1024, height);
                }
              : undefined,
            afterDraw: stage.packed
              ? (frame) => {
                  const target = content(frame);
                  const next = key(frame);
                  target.recordedEncoder = frame.encoder;
                  target.recordedKey = next;
                  if (stage.aerial) stageAtmosphereCloudVisibility(frame, localVisibility);
                  stageAtmospherePublish(
                    (frame as _InternalRenderPipelineContext).frameState,
                    () => {
                      target.submittedKey = next;
                    },
                  );
                }
              : undefined,
          },
        ),
      );
    }
    return {
      ...tables,
      execution: 'fragment-cluster',
      fastAerialPerspective,
      visibility,
      distantSkyLight: distantView,
      packed: clusters.texture,
    };
  });
}
