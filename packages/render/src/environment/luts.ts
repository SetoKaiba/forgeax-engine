import type {
  GraphAccess,
  GraphBuffer,
  GraphResourceResolver,
  GraphTexture,
  GraphTextureView,
  RenderGraphBuilder,
  RenderGraphError,
} from '@forgeax/engine-render-graph';
import {
  type BindGroupLayout,
  type ComputePipeline,
  RhiError,
  type RhiRenderPassEncoder,
  type Sampler,
} from '@forgeax/engine-rhi';
import { type Result, shaderSourceDescriptor } from '@forgeax/engine-types';
import { createFullscreenRenderPipeline } from '../assembly/bgl-helpers';
import { stockUtilityShaderFactory } from '../assembly/utility-shader-prewarm';
import { GraphPassBindings } from '../compute-graph-state';
import { tryResult } from '../gpu-resource';
import type { PipelineBuilderShaderModuleFactory } from '../pipeline-builder';
import type { RasterState } from '../raster-graph-state';
import {
  AtmosphereLutPass,
  AtmosphereRasterLutPass,
} from '../record/gpu-pass-timing/sky-pass-names';
import type { _InternalRenderPipelineContext } from '../record/render-context';
import { VIEW_UNIFORM_BYTES } from '../record/view-ubo';
import type { RenderPipelineFrame } from '../render-pipeline';
import {
  atmosphereMediumDirty,
  atmosphereStorage,
  atmosphereViewKey,
  stageAtmosphereMedium,
  stageAtmospherePublish,
} from './storage';
import {
  type AtmosphereVisibility,
  atmosphereVisibilityAccesses,
  atmosphereVisibilityDirty,
  atmosphereVisibilityLayout,
  bindAtmosphereVisibility,
  stageAtmosphereCloudVisibility,
} from './visibility';

export function requireAtmosphereShader<T>(
  runtime: RenderPipelineFrame['runtime'],
  source: T | undefined,
  expected: string,
  hint = 'rebuild the engine shader manifest',
): { readonly source: T; readonly factory: PipelineBuilderShaderModuleFactory } {
  const factory = stockUtilityShaderFactory(runtime);
  if (source === undefined || factory === undefined)
    throw new RhiError({ code: 'shader-compile-failed', expected, hint });
  return { source, factory };
}

export function importAtmosphereViewUniform(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  label: string,
): Result<GraphBuffer, RenderGraphError> {
  return graph.importBuffer(
    label,
    { size: VIEW_UNIFORM_BYTES, usage: 0x48 },
    (frame) => frame.pipelineState.viewUniformBuffer,
  );
}

export function importAtmosphere2dTable(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  label: string,
  width: number,
  height: number,
  resolve: (frame: RenderPipelineFrame) => import('@forgeax/engine-rhi').Texture,
): Result<GraphTextureView, RenderGraphError> {
  const texture = graph.importTexture(
    label,
    { format: 'rgba16float', size: { width, height }, usage: 0x14 },
    resolve,
  );
  return texture.ok ? graph.view(texture.value, { dimension: '2d' }) : texture;
}

/** One graph stage owns the physical raster pipeline and bindings for a table writer. */
export function atmosphereRasterWriter(
  parameters: GraphBuffer,
  inputs: readonly GraphTextureView[],
  options: {
    readonly entry: string;
    readonly label?: string;
    readonly format: GPUTextureFormat;
    readonly sampler: boolean;
    readonly visibility?: AtmosphereVisibility | undefined;
    readonly expected: string;
    readonly hint?: string;
  },
) {
  const bindings = new GraphPassBindings([
    {
      binding: 0,
      buffer: parameters,
      size: VIEW_UNIFORM_BYTES,
      minBindingSize: VIEW_UNIFORM_BYTES,
    },
    ...inputs.map((view, i) => ({
      binding: i === 2 ? 4 : i + 1,
      view,
      sampleType: 'float' as const,
    })),
    ...(options.sampler ? [{ binding: 3, sampler: true as const }] : []),
  ]);
  let state: (RasterState & { readonly sampler?: Sampler | undefined }) | undefined;
  return {
    accesses: bindings.accesses(),
    bind(pass: RhiRenderPassEncoder, frame: RenderPipelineFrame, resources: GraphResourceResolver) {
      const device = frame.runtime.device;
      if (state === undefined) {
        const { source, factory } = requireAtmosphereShader(
          frame.runtime,
          frame.atmosphereShaders?.lutsFragment,
          options.expected,
          options.hint,
        );
        const module = factory
          .createShaderModule(shaderSourceDescriptor(source, 'atmosphere_luts_fragment'))
          .unwrap();
        const layout = device.createBindGroupLayout({ entries: bindings.layout(2) }).unwrap();
        const label = options.label ?? options.entry;
        const pipeline = createFullscreenRenderPipeline(device, {
          label,
          layout: device
            .createPipelineLayout({
              bindGroupLayouts: options.visibility
                ? [layout, atmosphereVisibilityLayout(device)]
                : [layout],
            })
            .unwrap(),
          module,
          vertexEntry: 'atmosphere_tables_vs',
          fragmentEntry: options.entry,
          targets: [{ format: options.format }],
        }).unwrap();
        const sampler = options.sampler
          ? device.createSampler({ minFilter: 'linear', magFilter: 'linear' }).unwrap()
          : undefined;
        state = { label, layout, pipeline, sampler, bindGroups: new WeakMap() };
      }
      pass.setPipeline(state.pipeline);
      pass.setBindGroup(0, bindings.bind(frame, resources, state, state.sampler));
      if (options.visibility)
        bindAtmosphereVisibility(pass, frame, resources, parameters, options.visibility);
    },
  };
}

export function addAtmosphereRasterPass(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  name: string,
  target: GraphTextureView,
  writer: ReturnType<typeof atmosphereRasterWriter>,
  localVisibility: AtmosphereVisibility,
  options: {
    readonly loadOp?: 'clear' | 'load' | undefined;
    readonly executeIf: (frame: RenderPipelineFrame) => boolean;
    readonly afterBind?:
      | ((pass: RhiRenderPassEncoder, frame: RenderPipelineFrame) => void)
      | undefined;
    readonly afterDraw?: ((frame: RenderPipelineFrame) => void) | undefined;
  },
): Result<void, RenderGraphError> {
  return graph.addRasterPass(name, {
    accesses: [
      ...atmosphereVisibilityAccesses(localVisibility),
      ...writer.accesses,
      { resource: target, usage: 'color-attachment' },
    ],
    colorAttachments: [{ view: target, loadOp: options.loadOp ?? 'clear', storeOp: 'store' }],
    executeIf: options.executeIf,
    encodeDirect: (pass, frame, resources) => {
      writer.bind(pass, frame, resources);
      options.afterBind?.(pass, frame);
      pass.draw(3);
      options.afterDraw?.(frame);
    },
  });
}

export interface AtmosphereSkyLutOptions {
  readonly variableSteps?: boolean | undefined;
  readonly positionQuantizationM?: number | undefined;
}

/** Two-dimensional atmosphere tables share the optical kernels and generation owner. */
export function addAtmosphereSkyLuts(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  captureInput?: {
    readonly parameters: GraphBuffer;
    readonly dirty: (frame: RenderPipelineFrame) => boolean;
  },
  visibility: AtmosphereVisibility = {},
  skyOptions?: AtmosphereSkyLutOptions,
): Result<GraphAtmosphereTables, RenderGraphError> {
  return tryResult<GraphAtmosphereTables, RenderGraphError>((u) => {
    const view = u(importAtmosphereViewUniform(graph, 'atmosphere-sky-view-parameters'));
    const transView = u(
      importAtmosphere2dTable(
        graph,
        'atmosphere-sky-transmittance',
        256,
        64,
        (frame) => atmosphereStorage(frame).transmittance,
      ),
    );
    const multiView = u(
      importAtmosphere2dTable(
        graph,
        'atmosphere-sky-multiple-scattering',
        32,
        32,
        (frame) => atmosphereStorage(frame).multipleScattering,
      ),
    );
    const sky = u(
      graph.createTexture('atmosphere-sky-background-table', {
        format: 'rgba16float',
        size: { width: 192, height: 208 },
        usage: 0x14,
      }),
    );
    const skyView = u(graph.view(sky, { dimension: '2d' }));
    const captureView =
      captureInput === undefined
        ? undefined
        : u(
            importAtmosphere2dTable(
              graph,
              'atmosphere-capture-sky',
              192,
              208,
              (frame) => atmosphereStorage(frame).captureSky,
            ),
          );
    const stages = [
      { name: 'transmittance' as const, target: transView, inputs: [], captured: false, vis: {} },
      {
        name: 'multiple_scattering' as const,
        target: multiView,
        inputs: [transView],
        captured: false,
        vis: {},
      },
      {
        name: 'sky_view' as const,
        target: skyView,
        inputs: [transView, multiView],
        captured: false,
        vis: visibility,
      },
      ...(captureView === undefined
        ? []
        : [
            {
              name: 'sky_view' as const,
              target: captureView,
              inputs: [transView, multiView],
              captured: true,
              vis: {},
            },
          ]),
    ];
    const skyVariableSteps = skyOptions?.variableSteps === true;
    const skyQuantizeM = skyOptions?.positionQuantizationM ?? 0;
    for (const stage of stages) {
      let submittedSkyKey: string | undefined;
      const parameters =
        stage.captured && captureInput !== undefined ? captureInput.parameters : view;
      const passName = AtmosphereRasterLutPass[stage.captured ? 'capture_sky_view' : stage.name];
      const entry =
        stage.name === 'sky_view' && !stage.captured && skyVariableSteps
          ? 'atmosphere_sky_view_variable_fragment'
          : `atmosphere_${stage.name}_fragment`;
      const writer = atmosphereRasterWriter(parameters, stage.inputs, {
        entry,
        format: 'rgba16float',
        sampler: stage.inputs.length > 0,
        visibility: stage.name === 'sky_view' ? stage.vis : undefined,
        expected: 'published atmosphere fragment tables',
      });
      u(
        addAtmosphereRasterPass(graph, passName, stage.target, writer, stage.vis, {
          executeIf:
            stage.captured && captureInput !== undefined
              ? captureInput.dirty
              : stage.name === 'sky_view'
                ? (frame) =>
                    atmosphereVisibilityDirty(frame, stage.vis) ||
                    submittedSkyKey !== atmosphereViewKey(frame, 'sky', skyQuantizeM)
                : atmosphereMediumDirty,
          afterDraw: (frame) => {
            if (stage.name === 'sky_view' && !stage.captured) {
              const key = atmosphereViewKey(frame, 'sky', skyQuantizeM);
              stageAtmosphereCloudVisibility(frame, stage.vis);
              stageAtmospherePublish((frame as _InternalRenderPipelineContext).frameState, () => {
                submittedSkyKey = key;
              });
            }
            if (stage.name === 'multiple_scattering') stageAtmosphereMedium(frame);
          },
        }),
      );
    }
    return {
      transmittance: transView,
      multipleScattering: multiView,
      skyView,
      captureSky: captureView ?? skyView,
    };
  });
}

export interface GraphAtmosphereTables {
  readonly transmittance: GraphTextureView;
  readonly multipleScattering: GraphTextureView;
  readonly skyView: GraphTextureView;
  readonly captureSky: GraphTextureView;
}
interface GraphAtmosphereCommon extends GraphAtmosphereTables {
  readonly cloudSources?: {
    readonly transmittance: { readonly texture: GraphTexture; readonly view: GraphTextureView };
    readonly distantSkyLight: { readonly texture: GraphTexture; readonly view: GraphTextureView };
  };
  readonly visibility: AtmosphereVisibility;
  readonly distantSkyLight: GraphTextureView;
  readonly fastAerialPerspective?: boolean;
  readonly distantSkyBuffer?: GraphBuffer;
  readonly ue5?: true;
}
export type GraphAtmosphere = GraphAtmosphereCommon &
  (
    | {
        readonly execution: 'compute-volume';
        readonly aerialPerspective: GraphTextureView;
        readonly aerialTransmittance?: GraphTextureView;
      }
    | { readonly execution: 'fragment-cluster'; readonly packed: GraphTextureView }
  );

export type RasterAtmosphereReads = 'none' | 'solar';

export function atmosphereTextures(
  atmosphere: GraphAtmosphere,
  reads?: RasterAtmosphereReads,
): GraphTextureView[] {
  if (reads === 'none') return [];
  if (reads === 'solar') return [atmosphere.transmittance];
  return [
    atmosphere.transmittance,
    atmosphere.multipleScattering,
    atmosphere.skyView,
    atmosphere.captureSky,
    atmosphere.distantSkyLight,
    ...(atmosphere.execution === 'compute-volume'
      ? [
          atmosphere.aerialPerspective,
          ...(atmosphere.aerialTransmittance === undefined ? [] : [atmosphere.aerialTransmittance]),
        ]
      : [atmosphere.packed]),
    ...atmosphereVisibilityAccesses(atmosphere.visibility).map(({ resource }) => resource),
  ];
}

export function atmosphereAccesses(
  atmosphere: GraphAtmosphere,
  reads?: RasterAtmosphereReads,
): GraphAccess[] {
  return [
    ...Array.from(new Set(atmosphereTextures(atmosphere, reads)), (resource) => ({
      resource,
      usage: 'sampled-read' as const,
    })),
    ...(reads !== undefined || atmosphere.distantSkyBuffer === undefined
      ? []
      : [{ resource: atmosphere.distantSkyBuffer, usage: 'storage-read' as const }]),
  ];
}

/** Packed materials read group 2; only the native layout extends View with five textures. */
export function atmosphereVolumeViews(
  resources: Pick<import('@forgeax/engine-render-graph').GraphResourceResolver, 'textureView'> &
    Partial<Pick<import('@forgeax/engine-render-graph').GraphResourceResolver, 'buffer'>>,
  atmosphere: GraphAtmosphere | undefined,
  reads?: RasterAtmosphereReads,
): import('./bindings').AtmosphereViews | undefined {
  if (atmosphere?.execution !== 'compute-volume' || reads === 'none') return undefined;
  if (reads === 'solar')
    return { transmittance: resources.textureView(atmosphere.transmittance).unwrap() };
  return {
    transmittance: resources.textureView(atmosphere.transmittance).unwrap(),
    multipleScattering: resources.textureView(atmosphere.multipleScattering).unwrap(),
    distantSkyLight: resources.textureView(atmosphere.distantSkyLight).unwrap(),
    ...(atmosphere.distantSkyBuffer === undefined
      ? {}
      : {
          distantSkyBuffer: resources.buffer?.(atmosphere.distantSkyBuffer).unwrap(),
        }),
    aerialPerspective: resources.textureView(atmosphere.aerialPerspective).unwrap(),
    ...(atmosphere.aerialTransmittance === undefined
      ? {}
      : {
          aerialTransmittance: resources.textureView(atmosphere.aerialTransmittance).unwrap(),
        }),
  };
}

function addAerialLutTargets(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  fast: boolean,
  ue5: boolean,
) {
  return tryResult<
    { aerialView: GraphTextureView; extinctionView?: GraphTextureView; aerialDepth: number },
    RenderGraphError
  >((u) => {
    const aerialDepth = fast || ue5 ? 16 : 32;
    const addVolume = (name: string) =>
      u(
        graph.view(
          u(
            graph.createTexture(name, {
              format: 'rgba16float',
              size: { width: 32, height: 32, depthOrArrayLayers: aerialDepth },
              dimension: '3d',
              usage: ue5 ? 0x0d : 0x0c,
            }),
          ),
          { dimension: '3d' },
        ),
      );
    const aerialView = addVolume('atmosphere-aerial-perspective');
    return fast || ue5
      ? { aerialView, aerialDepth }
      : {
          aerialView,
          extinctionView: addVolume('atmosphere-aerial-transmittance'),
          aerialDepth,
        };
  });
}

function atmosphereLutEntryPoint(
  name: keyof typeof AtmosphereLutPass,
  fast: boolean,
  skyViewVariableSteps = false,
): string {
  if (name === 'aerial_perspective' && fast) return 'atmosphere_aerial_perspective_fast';
  if (name === 'sky_view' && skyViewVariableSteps) return 'atmosphere_sky_view_variable';
  return `atmosphere_${name === 'capture_sky_view' ? 'sky_view' : name}`;
}

const UE5_LUT_KEYS = {
  transmittance: 'ue5Transmittance',
  multipleScattering: 'ue5MultipleScattering',
  captureSky: 'ue5CaptureSky',
} as const;

function declareAtmosphereLutTargets(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  fastAerialPerspective: boolean,
  ue5: boolean,
  realtimeSkyCapture: boolean,
) {
  return tryResult((u: <V>(result: Result<V, RenderGraphError>) => V) => {
    const lutFormat = ue5 ? 'rg11b10ufloat' : 'rgba16float';
    const lutUsage = ue5 ? 0x15 : 0x0c;
    const skyHeight = ue5 ? 104 : 208;
    const table = (
      name: 'transmittance' | 'multipleScattering' | 'captureSky' | 'distantSkyLight',
      width: number,
      height: number,
    ) => {
      const texture = u(
        graph.importTexture(
          `atmosphere-${name}`,
          { format: lutFormat, size: { width, height }, usage: lutUsage },
          (frame) => {
            const storage = atmosphereStorage(frame);
            if (!ue5) return storage[name];
            if (name === 'distantSkyLight') throw new Error('UE distant sky is a buffer');
            return storage[UE5_LUT_KEYS[name]];
          },
        ),
      );
      return { texture, view: u(graph.view(texture, { dimension: '2d' })) };
    };
    const transmittance = table('transmittance', 256, 64);
    const multiple = table('multipleScattering', 32, 32);
    // Legacy bindings use an already available typed view in UE mode. The UE
    // shader selects its buffer and never reads this view as distant skylight.
    const distant = ue5 ? transmittance : table('distantSkyLight', 1, 1);
    const distantBuffer = ue5
      ? u(
          graph.importBuffer(
            'atmosphere-distant-sky-light',
            { size: 16, usage: 0x84 },
            (frame) => atmosphereStorage(frame).distantSkyBuffer,
          ),
        )
      : undefined;
    const captureSky = !ue5 || realtimeSkyCapture ? table('captureSky', 192, skyHeight) : undefined;
    const sky = u(
      graph.createTexture('atmosphere-sky-view', {
        format: lutFormat,
        size: { width: 192, height: skyHeight },
        usage: lutUsage,
      }),
    );
    const skyView = u(graph.view(sky, { dimension: '2d' }));
    const { aerialView, extinctionView, aerialDepth } = u(
      addAerialLutTargets(graph, fastAerialPerspective, ue5),
    );
    const view = u(importAtmosphereViewUniform(graph, 'atmosphere-lut-view'));
    return {
      transmittance,
      multiple,
      distant,
      distantBuffer,
      captureSky: captureSky?.view,
      skyView,
      view,
      aerialView,
      extinctionView,
      aerialDepth,
    };
  });
}

/** Medium tables persist; camera-dependent tables belong to this camera graph. */
export function addAtmosphereLuts(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  captureParameters: GraphBuffer,
  captureDirty: (frame: RenderPipelineFrame) => boolean,
  visibility: AtmosphereVisibility = {},
  fastAerialPerspective = false,
  ue5 = false,
  realtimeSkyCapture = false,
  skyOptions?: AtmosphereSkyLutOptions,
): Result<GraphAtmosphere, RenderGraphError> {
  return tryResult<GraphAtmosphere, RenderGraphError>((u) => {
    const {
      transmittance,
      multiple,
      distant,
      distantBuffer,
      skyView,
      captureSky,
      view,
      aerialView,
      extinctionView,
      aerialDepth,
    } = u(declareAtmosphereLutTargets(graph, fastAerialPerspective, ue5, realtimeSkyCapture));
    const stages: readonly AtmosphereLutStage[] = [
      {
        name: 'transmittance',
        target: transmittance.view,
        inputs: [],
        groups: [32, 8, 1],
        shared: true,
      },
      {
        name: 'multiple_scattering',
        target: multiple.view,
        inputs: [transmittance.view],
        groups: [4, 4, 1],
        shared: true,
      },
      {
        name: 'distant_sky_light',
        target: distant.view,
        inputs: [transmittance.view, multiple.view],
        groups: [1, 1, 1],
        shared: false,
      },
      {
        name: 'capture_sky_view',
        target: captureSky ?? skyView,
        inputs: [transmittance.view, multiple.view],
        groups: [24, 26, 1],
        shared: false,
      },
      {
        name: 'sky_view',
        target: skyView,
        inputs: [transmittance.view, multiple.view],
        groups: [24, 26, 1],
        shared: false,
      },
      {
        name: 'aerial_perspective',
        target: aerialView,
        inputs: [transmittance.view, multiple.view],
        groups: [8, 8, aerialDepth / 4],
        shared: false,
      },
    ];
    const skyViewVariableSteps = skyOptions?.variableSteps === true;
    const skyViewPositionQuantizationM = skyOptions?.positionQuantizationM ?? 0;
    for (const stage of stages) {
      if (stage.name === 'capture_sky_view' && captureSky === undefined) continue;
      u(
        ue5 && !isVolumeOrDistantLut(stage.name)
          ? addUeAtmosphereRasterLut(
              graph,
              stage,
              view,
              captureParameters,
              captureDirty,
              visibility,
              skyViewPositionQuantizationM,
            )
          : addAtmosphereComputeLut(graph, stage, {
              view,
              captureParameters,
              captureDirty,
              visibility,
              extinctionView,
              distantBuffer,
              fastAerialPerspective,
              ue5,
              skyViewVariableSteps,
              skyViewPositionQuantizationM,
            }),
      );
    }
    return {
      execution: 'compute-volume',
      cloudSources: { transmittance, distantSkyLight: distant },
      ...(distantBuffer === undefined
        ? {}
        : { ue5: true as const, distantSkyBuffer: distantBuffer }),
      visibility,
      transmittance: transmittance.view,
      multipleScattering: multiple.view,
      skyView,
      captureSky: captureSky ?? skyView,
      distantSkyLight: distant.view,
      aerialPerspective: aerialView,
      fastAerialPerspective: fastAerialPerspective && !ue5,
      ...(ue5
        ? { aerialTransmittance: aerialView }
        : extinctionView === undefined
          ? {}
          : { aerialTransmittance: extinctionView }),
    };
  });
}

interface AtmosphereLutStage {
  readonly name: keyof typeof AtmosphereLutPass;
  readonly target: GraphTextureView;
  readonly inputs: readonly GraphTextureView[];
  readonly groups: readonly [number, number, number];
  readonly shared: boolean;
}

function isVolumeOrDistantLut(name: AtmosphereLutStage['name']): boolean {
  return name === 'aerial_perspective' || name === 'distant_sky_light';
}

function captureMediumKey(frame: RenderPipelineFrame): string {
  return String(atmosphereStorage(frame).mediumRevision);
}

function addUeAtmosphereRasterLut(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  stage: AtmosphereLutStage,
  view: GraphBuffer,
  captureParameters: GraphBuffer,
  captureDirty: (frame: RenderPipelineFrame) => boolean,
  visibility: AtmosphereVisibility,
  skyViewPositionQuantizationM = 0,
) {
  const isCapture = stage.name === 'capture_sky_view';
  const skyStage = stage.name === 'sky_view';
  const localVisibility = skyStage ? visibility : {};
  const params = isCapture ? captureParameters : view;
  const name = isCapture ? 'sky_view' : stage.name;
  const writer = atmosphereRasterWriter(params, stage.inputs, {
    entry: `atmosphere_ue5_${name}_fragment`,
    label: `atmosphere-ue5-${stage.name}`,
    format: 'rg11b10ufloat',
    sampler: stage.inputs.length > 0,
    visibility: stage.shared ? undefined : localVisibility,
    expected: 'UE atmosphere raster LUT writers',
    hint: 'rebuild the Engine shader manifest',
  });
  let submittedSky: string | undefined;
  const key = (frame: RenderPipelineFrame) => {
    const env = atmosphereStorage(frame).environment;
    return stage.shared
      ? JSON.stringify([
          captureMediumKey(frame),
          env.source.kind === 'atmosphere' ? env.source.atmosphere.multipleScattering : 0,
        ])
      : atmosphereViewKey(frame, 'sky', skyViewPositionQuantizationM);
  };
  return addAtmosphereRasterPass(
    graph,
    AtmosphereLutPass[stage.name],
    stage.target,
    writer,
    localVisibility,
    {
      executeIf: (frame) => {
        const storage = atmosphereStorage(frame);
        if (stage.shared)
          return (
            storage.ue5SubmittedMedium !== key(frame) &&
            storage.ue5RecordedMediumEncoder !== frame.encoder
          );
        if (isCapture) return captureDirty(frame);
        return atmosphereVisibilityDirty(frame, localVisibility) || submittedSky !== key(frame);
      },
      afterDraw: (frame) => {
        const identity = key(frame);
        const storage = atmosphereStorage(frame);
        if (stage.name === 'multiple_scattering') storage.ue5RecordedMediumEncoder = frame.encoder;
        if (skyStage) stageAtmosphereCloudVisibility(frame, localVisibility);
        stageAtmospherePublish((frame as _InternalRenderPipelineContext).frameState, () => {
          if (stage.name === 'multiple_scattering') storage.ue5SubmittedMedium = identity;
          if (skyStage) submittedSky = identity;
        });
      },
    },
  );
}

interface AtmosphereComputeInputs {
  readonly view: GraphBuffer;
  readonly captureParameters: GraphBuffer;
  readonly captureDirty: (frame: RenderPipelineFrame) => boolean;
  readonly visibility: AtmosphereVisibility;
  readonly extinctionView: GraphTextureView | undefined;
  readonly distantBuffer: GraphBuffer | undefined;
  readonly fastAerialPerspective: boolean;
  readonly ue5: boolean;
  readonly skyViewVariableSteps: boolean;
  readonly skyViewPositionQuantizationM: number;
}

function addAtmosphereComputeLut(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  stage: AtmosphereLutStage,
  inputs: AtmosphereComputeInputs,
) {
  const {
    view,
    captureParameters,
    captureDirty,
    visibility,
    extinctionView,
    distantBuffer,
    fastAerialPerspective,
    ue5,
    skyViewVariableSteps,
    skyViewPositionQuantizationM,
  } = inputs;
  let state: { layout: BindGroupLayout; pipeline: ComputePipeline; sampler: Sampler } | undefined;
  let submittedViewKey: string | undefined;
  const volume = stage.name === 'aerial_perspective';
  const viewKey = (frame: RenderPipelineFrame) =>
    atmosphereViewKey(frame, volume ? 'aerial' : 'sky', volume ? 0 : skyViewPositionQuantizationM);
  const extinctionOutput = volume ? extinctionView : undefined;
  const entryPoint = ue5
    ? `atmosphere_ue5_${stage.name === 'capture_sky_view' ? 'sky_view' : stage.name}`
    : atmosphereLutEntryPoint(stage.name, fastAerialPerspective, skyViewVariableSteps);
  const bufferTarget = stage.name === 'distant_sky_light' ? distantBuffer : undefined;
  const usesVisibility = !stage.shared;
  const localVisibility = stage.name === 'sky_view' || volume ? visibility : {};
  const parameters =
    stage.name === 'capture_sky_view' || stage.name === 'distant_sky_light'
      ? captureParameters
      : view;
  const bindings = new GraphPassBindings([
    {
      binding: 0,
      buffer: parameters,
      size: VIEW_UNIFORM_BYTES,
      minBindingSize: VIEW_UNIFORM_BYTES,
    },
    ...stage.inputs.map((view, i) => ({ binding: i + 1, view, sampleType: 'float' as const })),
    ...(stage.inputs.length ? [{ binding: 3, sampler: true as const }] : []),
    bufferTarget === undefined
      ? {
          binding: volume ? 5 : 4,
          view: stage.target,
          storageFormat: 'rgba16float',
          dimension: volume ? '3d' : '2d',
        }
      : {
          binding: 7,
          buffer: bufferTarget,
          size: 16,
          minBindingSize: 16,
          storageAccess: 'storage-write',
        },
    ...(extinctionOutput === undefined
      ? []
      : [
          {
            binding: 6,
            view: extinctionOutput,
            storageFormat: 'rgba16float' as const,
            dimension: '3d' as const,
          },
        ]),
  ]);
  const recordSubmission = (frame: RenderPipelineFrame) => {
    if (bufferTarget !== undefined) {
      const storage = atmosphereStorage(frame);
      const key = storage.environment.environmentSignature;
      stageAtmospherePublish((frame as _InternalRenderPipelineContext).frameState, () => {
        storage.ue5SubmittedDistant = key;
      });
    }
    if (stage.name === 'sky_view' || stage.name === 'aerial_perspective') {
      const key = viewKey(frame);
      stageAtmosphereCloudVisibility(frame, localVisibility);
      stageAtmospherePublish((frame as _InternalRenderPipelineContext).frameState, () => {
        submittedViewKey = key;
      });
    }
    if (stage.name === 'multiple_scattering') stageAtmosphereMedium(frame);
  };
  return graph.addComputePass(AtmosphereLutPass[stage.name], {
    accesses: [...atmosphereVisibilityAccesses(localVisibility), ...bindings.accesses()],
    ...(stage.shared
      ? {
          executeIf: atmosphereMediumDirty,
        }
      : stage.name === 'capture_sky_view' || stage.name === 'distant_sky_light'
        ? {
            executeIf: (frame: RenderPipelineFrame) =>
              bufferTarget === undefined
                ? captureDirty(frame)
                : atmosphereStorage(frame).ue5SubmittedDistant !==
                  atmosphereStorage(frame).environment.environmentSignature,
          }
        : {
            executeIf: (frame: RenderPipelineFrame) =>
              (frame as _InternalRenderPipelineContext).capturedAtmosphere === undefined &&
              (atmosphereVisibilityDirty(frame, localVisibility) ||
                submittedViewKey !== viewKey(frame)),
          }),
    encodeDirect: (pass, frame, resources) => {
      if (state === undefined) {
        const { source, factory } = requireAtmosphereShader(
          frame.runtime,
          frame.atmosphereShaders?.luts,
          'compiled atmosphere LUT kernels',
        );
        const device = frame.runtime.device;
        const module = factory
          .createShaderModule(shaderSourceDescriptor(source, 'atmosphere_luts'))
          .unwrap();
        const layout = device.createBindGroupLayout({ entries: bindings.layout(4) }).unwrap();
        const pipeline = device
          .createComputePipeline({
            label: `atmosphere_${stage.name}`,
            layout: device
              .createPipelineLayout({
                bindGroupLayouts: [
                  layout,
                  ...(usesVisibility ? [atmosphereVisibilityLayout(device)] : []),
                ],
              })
              .unwrap(),
            compute: { module, entryPoint },
          })
          .unwrap();
        state = {
          layout,
          pipeline,
          sampler: device.createSampler({ minFilter: 'linear', magFilter: 'linear' }).unwrap(),
        };
      }
      const group = frame.runtime.device
        .createBindGroup({
          layout: state.layout,
          entries: bindings.entries(resources, entryPoint, state.sampler),
        })
        .unwrap();
      pass.setPipeline(state.pipeline);
      pass.setBindGroup(0, group);
      if (usesVisibility)
        bindAtmosphereVisibility(pass, frame, resources, parameters, localVisibility);
      pass.dispatchWorkgroups(stage.groups[0], stage.groups[1], stage.groups[2]);
      recordSubmission(frame);
    },
  });
}
