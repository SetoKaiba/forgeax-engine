import type { GraphBuffer, RenderGraphBuilder } from '@forgeax/engine-render-graph';
import type {
  BindGroup,
  BindGroupLayout,
  Buffer,
  ComputePipeline,
  RhiDevice,
} from '@forgeax/engine-rhi';
import { TSR_OPAQUE_FRAGMENT_WGSL, TSR_OPAQUE_WGSL } from '@forgeax/engine-shader';
import { ok } from '@forgeax/engine-types';
import { GPU_BUFFER_USAGE_COPY_DST, GPU_BUFFER_USAGE_UNIFORM } from '../gpu-usage';
import { renderInternalCopySize, renderInternalSize } from '../pipeline/render-extent';
import { hasValidAutoExposureState } from '../pipeline/standard-output/auto-exposure/gpu';
import { createRasterState, type RasterState } from '../raster-graph-state';
import type { _InternalRenderPipelineContext } from '../record/render-context';
import {
  createRenderPipelineTarget,
  type RenderPipelineFrame,
  type RenderPipelineTarget,
  type RenderPipelineTopology,
} from '../render-pipeline';
import { usesTsrCompute } from './capabilities';
import { TSR_ANALYSIS_FORMATS } from './layout';

interface OpaqueParamsUniform {
  buffer: Buffer | undefined;
  lastExposure: number;
  readonly scratch: Float32Array;
  readonly bytes: Uint8Array;
}

function createOpaqueParamsState(): OpaqueParamsUniform {
  const scratch = new Float32Array(4);
  return {
    buffer: undefined,
    lastExposure: Number.NaN,
    scratch,
    bytes: new Uint8Array(scratch.buffer),
  };
}

function syncOpaqueParams(device: RhiDevice, state: OpaqueParamsUniform, exposure: number): Buffer {
  if (state.buffer === undefined) {
    state.buffer = device
      .createBuffer({
        label: 'tsr-measure-opaque.params',
        size: 16,
        usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
        mappedAtCreation: false,
      })
      .unwrap();
  }
  if (state.lastExposure !== exposure) {
    state.scratch[0] = exposure;
    device.queue.writeBuffer(state.buffer, 0, state.bytes).unwrap();
    state.lastExposure = exposure;
  }
  return state.buffer;
}

/** Capture pre-fog exposed GLuma (UE MeasureFlickeringLuma) before fog and transparency mutate scene. */
export function addTsrOpaqueGuide(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  scene: RenderPipelineTarget,
  autoExposureState?: GraphBuffer,
) {
  if (topology.camera.antialias !== 'tsr' || topology.standardProfile?.tsrQuality === 'fast')
    return ok(undefined);
  const target = createRenderPipelineTarget(graph, 'tsr-opaque-guide', {
    format: TSR_ANALYSIS_FORMATS.opaque,
    size: renderInternalSize(topology),
  });
  if (!target.ok) return target;
  const paramsState = createOpaqueParamsState();
  let paramsGraphBuffer: GraphBuffer | undefined;
  if (autoExposureState !== undefined) {
    const imported = graph.importBuffer(
      'tsr-measure-opaque-params',
      { size: 16, usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST },
      (frame) => syncOpaqueParams(frame.runtime.device, paramsState, frame.camera.exposure),
    );
    if (!imported.ok) return imported;
    const importedParams = imported.value;
    paramsGraphBuffer = importedParams;
    const synced = graph.addCopyPass('tsr-opaque-exposure-sync', {
      accesses: [
        { resource: autoExposureState, usage: 'copy-src' },
        { resource: importedParams, usage: 'copy-dst' },
      ],
      encodeDirect(encoder, frame, resources) {
        const frameState = (frame as _InternalRenderPipelineContext).frameState;
        const auto =
          frameState.pendingAutoExposureGpuResources ?? frameState.autoExposureGpuResources;
        const dst = resources.buffer(importedParams).unwrap();
        if (!hasValidAutoExposureState(auto)) return;
        encoder.copyBufferToBuffer(resources.buffer(autoExposureState).unwrap(), 0, dst, 0, 4);
        paramsState.lastExposure = Number.NaN;
      },
    });
    if (!synced.ok) return synced;
  }
  if (!usesTsrCompute(topology.lane)) {
    let state: RasterState | undefined;
    const bindings: { source: unknown; group: BindGroup }[] = [];
    const added = graph.addRasterPass('tsr-measure-opaque', {
      accesses: [
        { resource: scene.view, usage: 'sampled-read' },
        { resource: target.value.view, usage: 'color-attachment' },
        ...(paramsGraphBuffer === undefined
          ? []
          : [{ resource: paramsGraphBuffer, usage: 'uniform-read' as const }]),
      ],
      colorAttachments: [{ view: target.value.view, loadOp: 'clear', storeOp: 'store' }],
      encodeDirect(pass, frame, resources) {
        state ??= createRasterState(
          frame,
          TSR_OPAQUE_FRAGMENT_WGSL,
          'tsr-measure-opaque',
          [
            { binding: 0, visibility: 2, texture: { sampleType: 'float', viewDimension: '2d' } },
            { binding: 1, visibility: 2, buffer: { type: 'uniform' } },
          ],
          'tsr_fullscreen',
          'tsr_measure_opaque_fragment',
          [TSR_ANALYSIS_FORMATS.opaque],
        );
        const paramsBuffer = syncOpaqueParams(
          frame.runtime.device,
          paramsState,
          frame.camera.exposure,
        );
        const source = resources.textureView(scene.view).unwrap();
        let group = bindings.find((row) => row.source === source)?.group;
        if (!group) {
          group = frame.runtime.device
            .createBindGroup({
              layout: state.layout,
              entries: [
                { binding: 0, resource: { kind: 'textureView', value: source } },
                { binding: 1, resource: { kind: 'buffer', value: { buffer: paramsBuffer } } },
              ],
            })
            .unwrap();
          if (bindings.length === 2) bindings.shift();
          bindings.push({ source, group });
        }
        pass.setPipeline(state.pipeline);
        pass.setBindGroup(0, group);
        const extent = renderInternalCopySize(topology);
        pass.setViewport(0, 0, extent.width, extent.height, 0, 1);
        pass.draw(3);
      },
    });
    return added.ok ? ok(target.value) : added;
  }
  let program: { readonly layout: BindGroupLayout; readonly pipeline: ComputePipeline } | undefined;
  const cached: {
    readonly source: unknown;
    readonly output: unknown;
    readonly group: BindGroup;
  }[] = [];
  const added = graph.addComputePass('tsr-measure-opaque', {
    accesses: [
      { resource: scene.view, usage: 'sampled-read' },
      { resource: target.value.view, usage: 'storage-write' },
      ...(paramsGraphBuffer === undefined
        ? []
        : [{ resource: paramsGraphBuffer, usage: 'uniform-read' as const }]),
    ],
    encodeDirect(pass, frame, resources) {
      const device = frame.runtime.device;
      if (!program) {
        const factory =
          frame.runtime.immediateShaderModuleFactory ?? frame.runtime.shaderModuleFactory;
        if (!factory) throw new Error('TSR requires a shader module factory');
        const module = factory
          .createShaderModule({ label: 'tsr-measure-opaque', code: TSR_OPAQUE_WGSL })
          .unwrap();
        const layout = device
          .createBindGroupLayout({
            entries: [
              { binding: 0, visibility: 4, texture: { sampleType: 'float', viewDimension: '2d' } },
              {
                binding: 1,
                visibility: 4,
                storageTexture: {
                  access: 'write-only',
                  format: TSR_ANALYSIS_FORMATS.opaque,
                  viewDimension: '2d',
                },
              },
              { binding: 2, visibility: 4, buffer: { type: 'uniform' } },
            ],
          })
          .unwrap();
        const pipeline = device
          .createComputePipeline({
            label: 'tsr-measure-opaque',
            layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }).unwrap(),
            compute: { module, entryPoint: 'tsr_measure_opaque' },
          })
          .unwrap();
        program = { layout, pipeline };
      }
      const paramsBuffer = syncOpaqueParams(device, paramsState, frame.camera.exposure);
      const source = resources.textureView(scene.view).unwrap(),
        output = resources.textureView(target.value.view).unwrap();
      let group = cached.find((c) => c.source === source && c.output === output)?.group;
      if (!group) {
        group = device
          .createBindGroup({
            label: 'tsr-measure-opaque',
            layout: program.layout,
            entries: [
              { binding: 0, resource: { kind: 'textureView', value: source } },
              { binding: 1, resource: { kind: 'textureView', value: output } },
              { binding: 2, resource: { kind: 'buffer', value: { buffer: paramsBuffer } } },
            ],
          })
          .unwrap();
        if (cached.length === 2) cached.shift();
        cached.push({ source, output, group });
      }
      pass.setPipeline(program.pipeline);
      pass.setBindGroup(0, group);
      const input = frame.camera.temporal?.input;
      pass.dispatchWorkgroups(
        Math.ceil((input?.internalWidth ?? frame.targetW) / 8),
        Math.ceil((input?.internalHeight ?? frame.targetH) / 8),
        1,
      );
    },
  });
  if (!added.ok) return added;
  return ok(target.value);
}
