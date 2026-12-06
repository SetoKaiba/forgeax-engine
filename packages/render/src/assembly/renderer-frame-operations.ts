import type { World } from '@forgeax/engine-ecs';
import {
  type BindGroupLayout,
  ok,
  type PipelineLayout,
  type RhiDevice,
  RhiError,
  type TextureView,
} from '@forgeax/engine-rhi';
import type { MaterialShaderEntry } from '@forgeax/engine-shader';
import {
  isStripTopology,
  type MaterialRenderState,
  type ShaderSource,
} from '@forgeax/engine-types';
import { type RenderError, RendererContractFailureError } from '../errors/render';
import { materialVertexConstants } from '../material-stage-constants';
import { buildPipelineForMaterialShader } from '../pipeline-builder';
import { type PublishedRenderFrameInput, RenderPublicationError } from '../publication/contract';
import type { RenderPublicationReceiver } from '../publication/receiver';
import type {
  FrameReceipt,
  RenderFrameInput,
  RenderPipelineObservationCaptureOwner,
  RenderResult,
} from '../render-contract';
import type { WaterInfoFramePublication } from '../water/water-info-publication-work';
import type { SurfaceUiState } from '../world/surface-ui';
import {
  displayCompositionError,
  sceneFreeFrameInputError,
  unattachedFrameLeaseError,
} from './draw-frame-input';
import type { DynamicGeometryHostImplementation } from './dynamic-geometry-host';
import type { PreparedRenderPipelineOwner } from './material/prepared-pipeline-owner';
import {
  buildPipelineColorFormats,
  type ShaderDeviceAdapterInternal,
} from './material-shader-policy';
import { HDR_COLOR_ATTACHMENT_FORMAT } from './webgpu-ready-contract';
import type { WebGPURendererInternals } from './webgpu-renderer-contract';
import { derivedPhysicsFrameError, dynamicGeometryFrameError } from './webgpu-renderer-guards';
import { projectReceiptColorObservations } from './webgpu-renderer-observation';
import type { ObservationCaptureRead } from './webgpu-renderer-observation-owner';

export function runCompileMaterialPipeline(
  cacheKey: string,
  entry: MaterialShaderEntry,
  prepared: PreparedRenderPipelineOwner | undefined,
  preparedSource: ShaderSource,
  isHdr: boolean,
  ldrColorFormat: GPUTextureFormat,
  attachments: {
    readonly colorFormats: readonly GPUTextureFormat[];
    readonly depthFormat: GPUTextureFormat | undefined;
    readonly sampleCount: 1 | 4;
  },
  renderState: MaterialRenderState | undefined,
  coverageOnly: boolean,
  constants: Readonly<Record<string, number>> | undefined,
  label: string,
  moduleLabel: string,
  topology: GPUPrimitiveTopology | undefined,
  stripIndexFormat: 'uint16' | 'uint32' | undefined,
  resolvedVertexEntry: string | undefined,
  fragmentEntry: string | null | undefined,
  passKind: string,
  ctx: {
    stockStandardVertexProgram?: boolean;
    projectSurfaceResources?: boolean;
    shaderFloat16?: boolean;
    layoutKind?: 'pbr-skin' | 'gpu-driven-skin' | 'gpu-driven-cluster-skin';
    vertexBuffers: readonly GPUVertexBufferLayout[];
    waterGroup2Layout?: BindGroupLayout;
    device: RhiDevice;
    shaderModuleFactory: ShaderDeviceAdapterInternal;
    pipelineLayout: PipelineLayout;
  },
) {
  const primaryColorFormat =
    attachments.colorFormats[0] ?? (isHdr ? HDR_COLOR_ATTACHMENT_FORMAT : ldrColorFormat);
  return buildPipelineForMaterialShader(
    cacheKey,
    entry,
    {
      ...ctx,
      ...(prepared === undefined
        ? {}
        : {
            createRenderPipelineRecipeState: (state, dependencies, materialize) =>
              prepared.requestState(cacheKey, preparedSource, state, dependencies, materialize),
          }),
      createRenderPipeline:
        prepared === undefined
          ? undefined
          : (descriptor) => prepared.request(cacheKey, preparedSource, descriptor),
      colorFormat: primaryColorFormat,
      colorFormats: buildPipelineColorFormats(
        attachments.colorFormats.length === 0,
        attachments.colorFormats.slice(1),
        renderState?.outputs?.[0]?.format ?? primaryColorFormat,
      ),
      depthFormat: attachments.depthFormat,
      coverageOnly,
      ...(constants === undefined
        ? {}
        : { constants, vertexConstants: materialVertexConstants(constants) }),
      label,
      moduleLabel,
    },
    renderState,
    topology !== undefined
      ? {
          topology,
          ...(isStripTopology(topology)
            ? { stripIndexFormat: stripIndexFormat ?? ('uint32' as const) }
            : {}),
        }
      : undefined,
    resolvedVertexEntry,
    fragmentEntry,
    undefined,
    passKind,
    attachments.sampleCount,
  );
}

export function runMeshBodyPublished(
  publication: WaterInfoFramePublication,
  publishedBodyKeys: Set<string>,
  waterInfoTextureViews: Map<string, TextureView>,
  bodyKey: string,
): boolean {
  const row = publication.rows.get(bodyKey);
  return (
    publishedBodyKeys.has(bodyKey) &&
    row !== undefined &&
    waterInfoTextureViews.has(row.targetName) &&
    publication.targets.some(
      (target) => target.targetName === row.targetName && target.targetFormat === row.targetFormat,
    )
  );
}

export function runDrawRequestError(
  ui: SurfaceUiState | undefined,
  publicationReceiver: RenderPublicationReceiver | undefined,
  frameRequest: RenderFrameInput | undefined,
  publicationRequest: PublishedRenderFrameInput | undefined,
): RenderError | undefined {
  const sceneAbsent = frameRequest?.source === null;
  if (sceneAbsent && (frameRequest.camera !== undefined || ui === undefined)) {
    return sceneFreeFrameInputError();
  }
  const display = displayCompositionError(frameRequest);
  if (display !== undefined) return display;
  if (publicationRequest !== undefined) {
    if (publicationReceiver === undefined)
      return new RenderPublicationError({
        reason: 'identity',
        subject: 'RendererOptions.publicationSource',
      });
  } else if (publicationReceiver !== undefined && !sceneAbsent) {
    return new RenderPublicationError({
      reason: 'identity',
      subject: 'a publication-bound renderer cannot consume local World leases',
    });
  }
  return undefined;
}

export function runDrawWorldError(
  dynamicGeometryHost: DynamicGeometryHostImplementation,
  world: World | undefined,
  request: RenderFrameInput | undefined,
): RenderError | undefined {
  if (request !== undefined && request.source !== null && world === undefined)
    return unattachedFrameLeaseError();
  if (world === undefined) return undefined;
  return (
    derivedPhysicsFrameError(world) ??
    dynamicGeometryFrameError(world, dynamicGeometryHost.dynamicGeometryFault)
  );
}

export function runDrawHealthError(internals: WebGPURendererInternals): RhiError | undefined {
  const health = internals.healthRegistry.getLastSnapshot();
  if (health.reason === 'alive') return undefined;
  return RhiError.unavailable(
    'renderer generation is healthy before submitting another frame',
    health.reason === 'device-lost'
      ? 'call renderer.recover() after a host-chosen delay; camera holds previous frame'
      : 'dispose and recreate the faulted Renderer; submitted GPU completion is unknown',
  );
}

export function runDeliverFeatureSourceCompletion(
  onFeatureSourceCompleted: PublishedRenderFrameInput['onFeatureSourceCompleted'],
  observationCaptureOwner: RenderPipelineObservationCaptureOwner,
  receipt: FrameReceipt,
  completed: Promise<RenderResult<void, RenderError>>,
  readCaptures: ObservationCaptureRead | undefined,
  internals: WebGPURendererInternals,
) {
  if (onFeatureSourceCompleted === undefined) {
    if (readCaptures === undefined)
      observationCaptureOwner.completeFeatureTextureReadbackObservation?.(receipt.frameId);
    return;
  }
  const settleReadbackFlight =
    observationCaptureOwner.retainFeatureTextureReadbacks?.(receipt.frameId) ?? (() => {});
  const featureTextureObservations = async () => {
    try {
      const completionResult = await completed;
      if (!completionResult.ok) return completionResult;
      if (readCaptures === undefined) return ok([]);
      const read = await readCaptures();
      if (!read.ok) return read;
      const featureCaptures = read.value.captures.filter(
        ({ capture }) => capture.featureTexture !== undefined,
      );
      if (featureCaptures.length === 0) return ok([]);
      return projectReceiptColorObservations(
        receipt,
        featureCaptures,
        ['feature-texture'],
        internals.device.caps.backendKind,
        read.value.graphGenerations,
      );
    } finally {
      observationCaptureOwner.completeFeatureTextureReadbackObservation?.(receipt.frameId);
    }
  };
  try {
    onFeatureSourceCompleted(
      {
        frameId: receipt.frameId,
        deviceGeneration: receipt.deviceGeneration,
        ...(receipt.graphGeneration === undefined
          ? {}
          : { graphGeneration: receipt.graphGeneration }),
      },
      featureTextureObservations(),
      settleReadbackFlight,
    );
  } catch (cause) {
    settleReadbackFlight();
    internals.errorRegistry.fire(
      new RendererContractFailureError(
        'observe',
        `the source-frame feature-texture completion callback threw: ${
          cause instanceof Error ? cause.message : String(cause)
        }`,
      ),
    );
  }
}
