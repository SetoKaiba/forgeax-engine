import {
  type GraphTextureView,
  type RenderGraphBuilder,
  RenderGraphError,
} from '@forgeax/engine-render-graph';
import type {
  BindGroup,
  BindGroupLayout,
  Buffer,
  RenderPipeline,
  ShaderModule,
  TextureView,
} from '@forgeax/engine-rhi';
import { RhiError } from '@forgeax/engine-rhi';
import { err, ok, type Result } from '@forgeax/engine-types';
import {
  bgBuf,
  bglBuf,
  bglTex,
  bgView,
  createFullscreenRenderPipeline,
  STAGE_F,
} from '../assembly/bgl-helpers';
import { addAtmosphereComposition } from '../environment/compose';
import type { GraphAtmosphere } from '../environment/luts';
import { postProcessShaderModuleLabel } from '../fullscreen-post-process-pass';
import {
  GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
  GPU_TEXTURE_USAGE_TEXTURE_BINDING,
} from '../gpu-texture-usage';
import { GPU_BUFFER_USAGE_COPY_DST, GPU_BUFFER_USAGE_UNIFORM } from '../gpu-usage';
import { SkyPass } from '../record/gpu-pass-timing/sky-pass-names';
import { registerScenePipelinePreparation } from '../record/scene-pipeline-preparation';
import { VIEW_UNIFORM_BYTES } from '../record/view-ubo';
import type {
  RenderPipelineFrame,
  RenderPipelineTarget,
  RenderPipelineTopology,
} from '../render-pipeline';
import { createRenderPipelineTarget } from '../render-pipeline';
import { markPipelinePreparationPending } from '../render-system-presentation';
import { addAuthoredVolumetricFogPasses } from '../volume/passes';
import { renderInternalCopySize } from './render-extent';
import type { StandardClusterGraphBuffers } from './standard-lighting/graph';

export const forwardOpaqueFogSplit = (topology: RenderPipelineTopology): boolean =>
  topology.opaque.lane === 'forward' &&
  topology.atmosphere === true &&
  topology.atmosphereBackgroundOnly !== true &&
  topology.unfoggedOpaque === true &&
  topology.analyticFog === true;

export const ANALYTIC_FOG_POST_PROCESS_ID = 'forgeax.analytic-fog';

export const analyticFogSampleCountError = (): RenderGraphError =>
  new RenderGraphError({
    code: 'resource-resolution-failed',
    expected: 'full atmosphere composition receives single-sample scene depth',
    hint: 'select single-sample rendering for full Atmosphere; standalone Fog supports native MSAA',
    detail: { resourceLabel: 'scene-depth' },
  });

function analyticFogModule(frame: RenderPipelineFrame): Result<ShaderModule, RhiError> {
  const source = frame.runtime.lookupPostProcess?.(ANALYTIC_FOG_POST_PROCESS_ID)?.source;
  const factory = frame.runtime.immediateShaderModuleFactory ?? frame.runtime.shaderModuleFactory;
  if (source === undefined || factory === undefined) {
    throw new RenderGraphError({
      code: 'resource-resolution-failed',
      expected: 'the registered forgeax.analytic-fog shader and a shader module factory',
      hint: 'include forgeax::analytic-fog in the engine shader manifest',
      detail: { resourceLabel: 'analytic-fog' },
    });
  }
  return factory.createShaderModule({ code: source, label: postProcessShaderModuleLabel(source) });
}

export function addAnalyticFogPass(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  input: {
    readonly color: RenderPipelineTarget;
    readonly resolve?: RenderPipelineTarget | undefined;
    readonly depth: GraphTextureView;
  },
): Result<void, RenderGraphError> {
  const multisampled = input.color.sampleCount === 4;
  const view = graph.importBuffer(
    'analytic-fog-view',
    { size: VIEW_UNIFORM_BYTES, usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST },
    (frame) => frame.pipelineState.viewUniformBuffer,
  );
  if (!view.ok) return view;
  let state: { readonly pipeline: RenderPipeline; readonly layout: BindGroupLayout } | undefined;
  let bindings:
    | { readonly depth: TextureView; readonly uniform: Buffer; readonly group: BindGroup }
    | undefined;
  const prepare = (frame: RenderPipelineFrame) => {
    if (state === undefined) {
      const result = analyticFogModule(frame);
      if (!result.ok) {
        if (result.error.code !== 'rhi-not-available') throw result.error;
        return undefined;
      }
      const device = frame.runtime.device;
      const layout = device
        .createBindGroupLayout({
          label: 'analytic-fog.bind-group-layout',
          entries: [
            bglBuf(0, STAGE_F),
            bglTex(multisampled ? 2 : 1, STAGE_F, 'depth', '2d', multisampled),
          ],
        })
        .unwrap();
      const pipelineLayout = device
        .createPipelineLayout({ label: 'analytic-fog.layout', bindGroupLayouts: [layout] })
        .unwrap();
      state = {
        layout,
        pipeline: createFullscreenRenderPipeline(device, {
          label: 'analytic-fog',
          layout: pipelineLayout,
          module: result.value,
          fragmentEntry: multisampled ? 'fs_msaa' : 'fs_main',
          targets: [
            {
              format: input.color.format,
              blend: {
                color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
              },
            },
          ],
          sampleCount: input.color.sampleCount,
        }).unwrap(),
      };
    }
    return state;
  };
  registerScenePipelinePreparation(
    graph,
    (context) => {
      if (prepare(context) === undefined)
        markPipelinePreparationPending(context.frameState, { code: 'scene-pipeline-preparation' });
      return false;
    },
    'utility',
  );
  const pass = graph.addRasterPass(SkyPass.analyticFog, {
    accesses: [
      { resource: input.depth, usage: 'sampled-read' },
      { resource: view.value, usage: 'uniform-read' },
      { resource: input.color.view, usage: 'color-attachment' },
      ...(input.resolve === undefined
        ? []
        : [{ resource: input.resolve.view, usage: 'color-attachment' as const }]),
    ],
    colorAttachments: [
      {
        view: input.color.view,
        ...(input.resolve === undefined ? {} : { resolveTarget: input.resolve.view }),
        loadOp: 'load',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      },
    ],
    encodeDirect: (pass, frame, resources) => {
      const prepared = prepare(frame);
      if (prepared === undefined)
        throw RhiError.unavailable(
          'the graph-owned analytic fog pipeline is prepared before encoding',
          'complete scene pipeline preparation before submitting this graph',
        );
      const depth = resources.textureView(input.depth).unwrap();
      const uniform = resources.buffer(view.value).unwrap();
      if (bindings?.depth !== depth || bindings.uniform !== uniform) {
        bindings = {
          depth,
          uniform,
          group: frame.runtime.device
            .createBindGroup({
              label: 'analytic-fog.bind-group',
              layout: prepared.layout,
              entries: [
                bgBuf(0, uniform, undefined, VIEW_UNIFORM_BYTES),
                bgView(multisampled ? 2 : 1, depth),
              ],
            })
            .unwrap(),
        };
      }
      pass.setPipeline(prepared.pipeline);
      pass.setBindGroup(0, bindings.group);
      pass.draw(3);
    },
  });
  return pass.ok ? ok(undefined) : pass;
}

interface StandardFogPassInputs {
  readonly topology: RenderPipelineTopology;
  readonly atmosphere?: GraphAtmosphere | undefined;
  readonly color: RenderPipelineTarget;
  readonly resolve?: RenderPipelineTarget | undefined;
  readonly depth: RenderPipelineTarget;
}

function sceneDepthSample(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  depth: RenderPipelineTarget,
  label: string,
): Result<GraphTextureView, RenderGraphError> {
  if (depth.sampleCount !== 1) return err(analyticFogSampleCountError());
  return graph.view(depth.texture, { label, dimension: '2d', aspect: 'depth-only' });
}

export function addMultisampleDepthResolve(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  depth: RenderPipelineTarget,
  target: RenderPipelineTarget,
  label: string,
  executeIf?: (frame: RenderPipelineFrame) => boolean,
): Result<GraphTextureView, RenderGraphError> {
  const source = graph.view(depth.texture, {
    label: `${label}.source`,
    dimension: '2d',
    aspect: 'depth-only',
  });
  if (!source.ok) return source;
  const attachment = graph.view(target.texture, { label: `${label}.attachment` });
  if (!attachment.ok) return attachment;
  let state: { pipeline: RenderPipeline; layout: BindGroupLayout } | undefined;
  let binding: { depth: TextureView; group: BindGroup } | undefined;
  const resolved = graph.addRasterPass(label, {
    ...(executeIf === undefined ? {} : { executeIf }),
    accesses: [
      { resource: source.value, usage: 'sampled-read' },
      { resource: attachment.value, usage: 'depth-stencil-write' },
    ],
    colorAttachments: [],
    depthStencilAttachment: {
      view: attachment.value,
      depthClearValue: 0,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
      ...(target.format.includes('stencil')
        ? {
            stencilLoadOp: 'clear' as const,
            stencilStoreOp: 'store' as const,
            stencilClearValue: 0,
          }
        : {}),
    },
    encodeDirect(pass, frame, resources) {
      const device = frame.runtime.device;
      if (state === undefined) {
        const result = analyticFogModule(frame);
        if (!result.ok) {
          if (result.error.code !== 'rhi-not-available') throw result.error;
          return undefined;
        }
        const layout = device
          .createBindGroupLayout({ entries: [bglTex(2, STAGE_F, 'depth', '2d', true)] })
          .unwrap();
        state = {
          layout,
          pipeline: createFullscreenRenderPipeline(device, {
            label: 'fog-depth-resolve',
            layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }).unwrap(),
            module: result.value,
            fragmentEntry: 'fs_resolve_depth',
            targets: [],
            depthStencil: {
              format: target.format,
              depthWriteEnabled: true,
              depthCompare: 'always',
            },
          }).unwrap(),
        };
      }
      const texture = resources.textureView(source.value).unwrap();
      if (binding?.depth !== texture) {
        binding = {
          depth: texture,
          group: device
            .createBindGroup({ layout: state.layout, entries: [bgView(2, texture)] })
            .unwrap(),
        };
      }
      pass.setPipeline(state.pipeline);
      pass.setBindGroup(0, binding.group);
      pass.draw(3);
    },
  });
  return resolved.ok ? ok(target.view) : resolved;
}

export function addOpaqueFogPasses(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  input: StandardFogPassInputs,
): Result<void, RenderGraphError> {
  const analytic = input.topology.analyticFog === true;
  if (!analytic && input.atmosphere === undefined) return ok(undefined);
  const depthSample =
    input.atmosphere === undefined
      ? graph.view(input.depth.texture, {
          label: 'scene-depth.sample',
          dimension: '2d',
          aspect: 'depth-only',
        })
      : sceneDepthSample(graph, input.depth, 'scene-depth.sample');
  if (!depthSample.ok) return depthSample;
  if (input.atmosphere !== undefined) {
    const composed = addAtmosphereComposition(
      graph,
      input.color,
      depthSample.value,
      input.atmosphere,
      input.depth,
    );
    if (!composed.ok) return composed;
  }
  if (analytic && input.atmosphere === undefined) {
    const fog = addAnalyticFogPass(graph, {
      color: input.color,
      resolve: input.resolve,
      depth: depthSample.value,
    });
    if (!fog.ok) return fog;
  }
  return ok(undefined);
}

export function addTranslucencyVolumetricFogPasses(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  input: StandardFogPassInputs & {
    readonly directionalShadow: GraphTextureView | undefined;
    readonly spotShadow: GraphTextureView | undefined;
    readonly clusterBuffers: StandardClusterGraphBuffers | null;
    readonly cloudShadow: GraphTextureView | undefined;
  },
): Result<void, RenderGraphError> {
  if (input.topology.volumetricFog?.enabled !== true) return ok(undefined);
  let depthSample: Result<GraphTextureView, RenderGraphError>;
  if (input.depth.sampleCount === 4) {
    const target = createRenderPipelineTarget(graph, 'fog-resolved-depth', {
      format: 'depth32float',
      size: renderInternalCopySize(input.topology),
      usage: GPU_TEXTURE_USAGE_RENDER_ATTACHMENT | GPU_TEXTURE_USAGE_TEXTURE_BINDING,
    });
    if (!target.ok) return target;
    depthSample = addMultisampleDepthResolve(graph, input.depth, target.value, 'fog-depth-resolve');
  } else {
    depthSample = sceneDepthSample(graph, input.depth, 'local-volume-scene-depth');
  }
  if (!depthSample.ok) return depthSample;
  return addAuthoredVolumetricFogPasses(
    graph,
    input.topology,
    input.color,
    depthSample.value,
    input.directionalShadow,
    input.spotShadow,
    input.clusterBuffers,
    input.cloudShadow,
    input.atmosphere?.transmittance,
  );
}
