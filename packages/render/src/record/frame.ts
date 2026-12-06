import { createViewportHitCapture } from '../assembly/viewport-hit-proxy';
import { viewFeaturesOf } from '../features/view-feature-work';
import { directOutputViewControl, encodeDirectOutputColor } from '../pipeline/direct-output';
import {
  currentForwardShadowReceiver,
  inspectForwardShadow,
} from '../pipeline/forward-shadow-admission';
import { recordedGtaoHistoryLength } from '../pipeline/gtao-history';
import { standardViewRecording } from '../pipeline/standard-forward-output';
import { forwardDirectOutputActive, forwardPrepassDisabled } from '../pipeline/standard-profile';
import { cameraAdmitsLayers } from '../render-layers';
import { type DrawRows, viewGraphDeviceIsCurrent } from './frame-snapshot';
import { capturePresentation } from './target-capture-graph';
// @forgeax/engine-runtime - RendererState record stage: frame.
// Extracted from render-system-record.ts (feat-20260704 M3/w17, pure move).

import type { RenderReadLease } from '@forgeax/engine-ecs/projection';
import { halfFloat, mat4 } from '@forgeax/engine-math';
import {
  type CurrentFrameObservationLease,
  createCurrentFrameObservationLease,
} from '@forgeax/engine-render-graph';
import {
  err,
  ok,
  type Result,
  type TextureFormat,
  textureReadbackLayout,
} from '@forgeax/engine-rhi';
import type { MaterialShaderArtifact } from '@forgeax/engine-shader';
import { capsuleConeHalfAngle } from '../capsule-shadow/frame';
import { hasCapsuleShadowDemand, inspectCapsuleShadow } from '../capsule-shadow/inspection';
import { targetCaptureWork } from '../capture/faces';
import { PlanarCaptureState } from '../capture/planar-state';
import { planarReflectionLevels } from '../capture/planar-target';
import { encodePlanarReflectionUniform } from '../capture/planar-uniform';
import type { ExtractedCloudLayer } from '../cloud/extract';
import { isMultisampleAntialias, isTemporalAntialias } from '../components/camera';
import { PlanarReflectionInvalidError } from '../components/planar-reflection';
import type { ProjectedDecalInvalidError } from '../decals/component';
import type { MeshGpuHandles } from '../device/gpu-residency';
import { directMorphGeometry } from '../device/morph-geometry';
import { forwardVertexFogIsActive, viewFogIsActive } from '../environment/frame';
import {
  ObservationUnavailableError,
  type ObservationUnavailableReason,
  RendererOperationError,
} from '../errors/render';
import type { FogFrame } from '../extract/environment';
import { EMPTY_GPU_DRAW_SELECTION, type GpuDrawSelection } from '../gpu-driven/draw-selection';
import { EMPTY_MATERIAL_BINDINGS } from '../gpu-driven/material-bindings';
import type { GpuDrivenProduction, PreparedGpuDrivenFrame } from '../gpu-driven/production-raster';
import { type GpuDrivenLodSubmitIdentity, selectGpuLodLane } from '../gpu-driven/view-gpu';
import { GPU_TEXTURE_USAGE_COPY_SRC } from '../gpu-texture-usage';
import { GPU_BUFFER_USAGE_COPY_DST, GPU_BUFFER_USAGE_MAP_READ } from '../gpu-usage';
import type { TransparencyInspection } from '../oit/view';
import { pbrShaderFloat16Active } from '../pbr-shader-f16';
import { captureStandardLighting } from '../pipeline/standard-lighting/inspection';
import {
  matchesStandardLightingDeclaration,
  standardLightingDeclaration,
} from '../pipeline/standard-lighting/topology';
import { standardPipeline } from '../pipeline/standard-pipeline';
import { inspectPointShadow } from '../point-shadow-inspection';
import { type RenderResourceScope, renderTime } from '../publication/resource-scope';
import type { CameraSnapshot, VolumetricFogFrameContext } from '../render-contract';
import type {
  DispatchList,
  ExtractedVolumetricFog,
  GpuOwnedFrame,
  MaterialSnapshot,
  RenderableSnapshot,
  SkyboxSnapshot,
  SkylightSnapshot,
} from '../render-system-extract';
import { markPipelinePreparationPending } from '../render-system-presentation';
import { prepareGeneratedDrawTextures } from '../render-system-residency';
import type { FrameList } from '../scene/frame-list';
import { FrameSet } from '../scene/frame-set';
import type { MaterialFrame } from '../scene/material-dispatch';
import type {
  GpuRasterOwnership,
  PersistentGpuDrivenState,
  PersistentShadowCasterProjection,
} from '../scene/render-scene';
import { SHADOW_ATLAS_DEFAULT_LAYERS } from '../shadow-atlas';
import type { SubsurfaceDemand } from '../subsurface/selection';
import type { SurfaceDynamicInputFrame } from '../surface/dynamic-input';
import type { VolumeTemporalSignature } from '../volume/temporal';
import {
  type DisplaySubmission,
  stageDisplaySubmission,
} from '../world/display-submission-systems';
import {
  admitVolumeHistory,
  consumeViewHistoryAdmission,
} from '../world/history-admission-systems';
import type { ViewLights } from '../world/render-lights';
import { viewTemporalStageOf } from '../world/temporal-systems';
import { recordContext } from '../world/view-record-context';
import { consumeViewTopology } from '../world/view-topology-systems';
import { beginClusterWorkConformanceFrame } from './cluster-work-conformance';
import { cpuLaneLodRows } from './cpu-lod';
import { ViewDrawPhases } from './direct-draw-phase';
import {
  currentDirectionalShadowPublication,
  prepareDirectionalCascadeCadence,
} from './directional-cascade-cadence';
import {
  prepareDirectionalShadowCache,
  type ShadowMeshInput,
  shadowMeshInputCurrent,
  shadowMeshReadsForQuery,
} from './directional-shadow-cache';
import {
  directionalShadowSimple,
  latchForwardLightingSpecialization,
  leanLightingFrame,
} from './directional-shadow-simple';
import { drawSourceAt } from './draw-row-pages';
import {
  buildDispatchPlan,
  cleanPerFrameCaches,
  computeFoldBuckets,
  validateRenderables,
} from './fold-buckets';
import { retainedFoldInstanceKeys } from './fold-instance-buffer';
import {
  buildPerFrameBindGroups,
  prepareFrameLighting,
  resolveSkyboxActive,
  writeHdrpClusterAndSsaoBuffers,
} from './frame-lighting';
import {
  type BindGroupCounts,
  type DispatchCounts,
  type FrameObservationSource,
  getTextureIdentity,
  type InstalledFrameGraph,
  type ReflectionFallbackReadbackRequest,
  type RenderFrameState,
  validateGraphTargetCaptureReadback,
} from './frame-snapshot';
import {
  emitGpuDrivenDrawReceipts,
  type RenderableDrawRecorder,
  summarizeGpuDrivenDraws,
} from './gpu-draw-receipts';
import { canRetainMaterialBindings, type MaterialRelationFrame } from './material-binding-index';
import { materialGeometry } from './material-geometry';
import {
  type CaptureRecording,
  captureRecordingRequests,
  NativeCaptureRecording,
} from './native-target-capture';
import {
  type _InternalRenderPipelineContext,
  type PipelineState,
  type RecordProfileRunner,
  type RenderSystemInternals,
  runRecordProfilePhase,
} from './render-context';
import { prepareScenePasses, scenePassWaterDraws } from './scene-pass-work';
import { shadowViewPlanesByView } from './shadow-culling';
import { createShadowPipelineSelectionOwner, prepareShadowMaterialPipelines } from './shadow-pass';
import { disposeTargetCaptureLighting } from './target-capture-lighting';
import { type FrameVolumetricFog, planViewTopology } from './view-topology';
import { PLANAR_REFLECTION_UNIFORM_OFFSET } from './view-ubo';

export {
  buildDispatchPlan,
  buildMaterialSlotPlan,
  findRenderablePrefixForSlotCapacity,
  materialSlotCountForPrefix,
  validateRenderables,
} from './fold-buckets';
export type { FrameObservationSource } from './frame-snapshot';

import type { Texture } from '@forgeax/engine-rhi';
import type { ShadowViewIdentity } from '../gpu-driven/shadow-views';
import type { PointShadowSnapshot } from '../render-system-extract';

export function shadowUpdatePolicy(
  identity: ShadowViewIdentity,
  lights: ViewLights,
  sourceScope: RenderResourceScope,
  effectiveShadowMapSize: number | undefined,
  effectiveSpotShadowMapSize: number | undefined,
  pointShadowTarget: Texture | undefined,
): ReturnType<NonNullable<_InternalRenderPipelineContext['shadowUpdatePolicy']>> {
  const light =
    identity.kind === 'directional'
      ? lights.directional
      : identity.kind === 'point'
        ? lights.pointShadow.find((l) => l.shadowAtlasLayer === identity.index)
        : lights.spot.find((l) => l.shadowAtlasTile === identity.index);
  const policy =
    identity.kind === 'directional'
      ? lights.directionalCsmConfig
      : (light as PointShadowSnapshot | undefined);
  if (policy === undefined || sourceScope === undefined) return undefined;
  const aspect = 'shadowMapAspect' in policy ? (policy.shadowMapAspect ?? 1) : 1;
  const size =
    (identity.kind === 'directional' ? effectiveShadowMapSize : effectiveSpotShadowMapSize) ?? 1;
  return {
    constantBias: policy.shadowBiasMode === 1,
    channels: policy.shadowCasterChannels ?? 0xffffffff,
    auto: policy.shadowAutoUpdate !== false,
    revision: {
      source: sourceScope,
      entity: Number(light?.entity ?? 0),
      revision: policy.shadowRevision ?? 0,
      ...(identity.kind === 'point' ? { target: pointShadowTarget } : {}),
    },
    ...(identity.kind === 'point'
      ? {}
      : {
          viewport: [
            Math.round(size * Math.min(1, aspect)),
            Math.round(size * Math.min(1, 1 / aspect)),
          ] as const,
        }),
  };
}

/** One recording's light facts are shared by every cascade, face and layer. */
export function createShadowUpdatePolicy(
  lights: ViewLights,
  sourceScope: RenderResourceScope,
  effectiveShadowMapSize: number | undefined,
  effectiveSpotShadowMapSize: number | undefined,
  pointShadowTarget: () => Texture | undefined,
): NonNullable<_InternalRenderPipelineContext['shadowUpdatePolicy']> {
  type Policy = ReturnType<typeof shadowUpdatePolicy>;
  let directional: Policy;
  let directionalRead = false;
  let point: Map<number, Policy> | undefined;
  let spot: Map<number, Policy> | undefined;
  const read = (identity: ShadowViewIdentity): Policy =>
    shadowUpdatePolicy(
      identity,
      lights,
      sourceScope,
      effectiveShadowMapSize,
      effectiveSpotShadowMapSize,
      pointShadowTarget(),
    );
  return (identity) => {
    if (identity.kind === 'directional') {
      if (!directionalRead) {
        directional = read(identity);
        directionalRead = true;
      }
      return directional;
    }
    let cache = identity.kind === 'point' ? point : spot;
    if (cache === undefined) {
      cache = new Map();
      if (identity.kind === 'point') point = cache;
      else spot = cache;
    }
    if (!cache.has(identity.index)) cache.set(identity.index, read(identity));
    return cache.get(identity.index);
  };
}

export type FrameObservationReadback = (
  lease: CurrentFrameObservationLease,
) => Promise<Result<Uint8Array, Error>>;

export interface FrameObservationOptions {
  readonly semantic: 'linear-hdr';
  readonly readback: FrameObservationReadback;
}

export interface FrameObservationMetadata {
  readonly format: TextureFormat;
  readonly size: { readonly width: number; readonly height: number };
  readonly usage: number;
  readonly sample: number;
  readonly frameId: number;
  readonly lifetime: { readonly frameId: number; readonly state: 'active' | 'retired' };
  readonly pipelineId: 'forgeax::standard';
  readonly backendId: string;
}

export interface FrameObservation {
  readonly bytes: Uint8Array;
  readonly metadata: FrameObservationMetadata;
}

const LEASE_FAILURE_REASONS: Record<string, ObservationUnavailableReason> = {
  'observation-stale': 'stale',
  'observation-invalid-format': 'format',
  'observation-missing-copy-src': 'copy-src',
};

const unavailable = (reason: ObservationUnavailableReason, hint: string) =>
  err(new ObservationUnavailableError(reason, hint));

export async function observeCurrentFrame(
  options: FrameObservationOptions,
  source: FrameObservationSource | undefined,
  currentFrameId: number,
): Promise<Result<FrameObservation, ObservationUnavailableError>> {
  if (options.semantic !== 'linear-hdr')
    return unavailable('identity', 'request the producer-owned linear-hdr semantic');
  if (source === undefined)
    return unavailable(
      'no-frame',
      'draw a frame through the Standard producer before requesting observation',
    );
  if (source.pipelineId !== 'forgeax::standard' || source.backendId.length === 0)
    return unavailable(
      'identity',
      'observe a producer with explicit pipeline and backend identity',
    );
  const leaseResult = createCurrentFrameObservationLease(
    { ...source.descriptor, texture: source.texture, frameId: source.frameId },
    currentFrameId,
  );
  if (!leaseResult.ok)
    return unavailable(
      LEASE_FAILURE_REASONS[leaseResult.error.code] ?? 'resource',
      leaseResult.error.hint,
    );
  let bytesResult: Result<Uint8Array, Error>;
  try {
    bytesResult = await options.readback(leaseResult.value);
  } catch (cause) {
    return unavailable(
      'readback-failed',
      `retry the current-frame readback after: ${cause instanceof Error ? cause.message : String(cause)}`,
    );
  }
  if (!bytesResult.ok) return unavailable('readback-failed', bytesResult.error.message);
  const activeResult = leaseResult.value.beginReadback();
  if (!activeResult.ok)
    return unavailable(
      LEASE_FAILURE_REASONS[activeResult.error.code] ?? 'resource',
      activeResult.error.hint,
    );
  const { descriptor, lifetime } = leaseResult.value;
  return ok({
    bytes: bytesResult.value,
    metadata: {
      format: descriptor.format,
      size: descriptor.size,
      usage: descriptor.usage,
      sample: source.descriptor.sample,
      frameId: source.frameId,
      lifetime,
      pipelineId: source.pipelineId,
      backendId: source.backendId,
    },
  });
}

import type { RenderExtent } from '../pipeline/render-extent';
import type { StandardTopologyInputValue } from '../pipeline/standard-lighting/topology';
import { admitsInlineSsr } from '../ssr/admission';
import { finalizeWaterMaterialAdmissionDraws } from '../water/mesh-source-admission';
import {
  markCaptureGraphsEncoded,
  markCaptureGraphsIncomplete,
} from '../world/capture-graph-systems';
import {
  consumeViewFeaturePlan,
  type FeaturePlanMissing,
  type ViewFeaturePlan,
} from '../world/feature-plan-systems';
import { consumeViewGpuDrivenRaster } from '../world/gpu-driven-raster-systems';
import { consumeRecordingGpuDriven } from '../world/gpu-driven-systems';
import {
  consumeViewPassPlan,
  type PassPlanMissing,
  type ViewPassPlan,
} from '../world/pass-plan-systems';
import { frameEncoder } from '../world/record-systems';
import { renderSubmission, renderWorldFor } from '../world/render-world';
import {
  consumeViewSsrAdmission,
  reflectionFallbackDemandOf,
} from '../world/ssr-admission-systems';
import { consumeViewStandardLighting } from '../world/standard-lighting-systems';
import {
  consumeViewSubsurface,
  subsurfaceAdmissionInput,
} from '../world/subsurface-admission-systems';
import { consumeViewPointsLines } from '../world/view-points-lines';
import { resolveSubmittedBarrelMapping } from './barrel-distortion-frame';
import {
  admitFramePipeline,
  admitRecordScene,
  assertProbePlacementSingleView,
  hasCubeCaptureViews,
  isFixedShadowDomain,
  resetFrameAttemptOutputs,
  resolveFrameMaterials,
  shouldDeferImageDisplay,
} from './frame-admission';
import {
  type CaptureExecutionInput,
  type CaptureGraphBatch,
  type CaptureGraphCompileInput,
  type CaptureGraphOutcome,
  captureGraphFrames,
  executeCaptureFrames,
  planarCaptureRecorder,
  requestProbeCapturePipelines,
} from './frame-capture';
import { consumeViewDiffuseGi, reprojectDiffuseGiHistory } from './frame-diffuse-gi';
import {
  captureViewsCastShadows,
  type DirectShadowInputs,
  directionalAtlasMaterialReads,
  gpuLaneDirectShadowRows,
  updateGpuDrivenShadowViews,
  validateDirectShadowRows,
} from './frame-gpu-driven';
import {
  capturePassContext,
  encodeCaptureOnlyFrame,
  frameSubmissionHooks,
  gpuDrivenPassContext,
  scenePassInputs,
  settleCaptureOnlyFrame,
  shaderSourcePassContext,
  shadowPassContext,
  stageGpuDrivenCommit,
  stageShadowMeshLease,
  stageSubmittedShadows,
  volumetricFogPassContext,
} from './frame-submission';
import {
  acquireSwapChainTarget,
  frameTargetExtent,
  hasShadowViewDemand,
  requireFrameTarget,
} from './frame-targets';
import {
  buildFramePostProcessParams,
  frameClockSample,
  resolveFrameTemporal,
} from './frame-temporal';
import { GpuTimingCapture } from './gpu-timing';
import {
  adoptOrderedDisplay,
  adoptViewGraph,
  type OrderedDisplayOutcome,
  type ViewGraphCompileOutcome,
} from './graph-adoption';
import { computeViewProjectionMatrix, unwrapRhi, warnSsrFallbackOnly } from './helpers';
import { createMainPassMaterialSelectionOwner } from './main-pass';
import { computeSplitLdrSprite } from './main-pass-sprite-draws';
import { writeShadowCasterUniforms } from './shadow-caster-uniforms';
import {
  type CubeCaptureGraphState,
  compileViewGraph,
  ensureShadowDepthLayers,
  recordCompiledFrameGraph,
  settleEncodedFrameGraph,
} from './typed-frame-graph';
import { indirectSpecularMode, writeViewUbo } from './view-ubo';
import { updateVolumetricFogInspection } from './volumetric-fog-commit';

export type { RecordProfileRunner };

export interface CubeCaptureFrameInput {
  readonly sceneInputs?: readonly import('./target-capture-graph').CubeCaptureGraphWork[];
  readonly captureOnly?: boolean;
  readonly captureDispatch?: DispatchList;
  readonly subsurfaceDemand?: SubsurfaceDemand;
  readonly scheduledWork: readonly import('../capture/scheduler').CubeCaptureWork[];
  readonly auxiliaryCameras: readonly CameraSnapshot[];
  /** Every non-probe face `render-capture-schedule` built, in capture order. */
  readonly faces: readonly import('../capture/faces').CaptureFace[];
  readonly state: CubeCaptureGraphState;
  readonly reflectionProbes?: import('./render-context').ReflectionProbeRecordState;
  /** Each face work's cascade-fitted lights, from `render-capture-fit` in RenderPrepare. */
  readonly fits: ReadonlyMap<object, ViewLights>;
}

/** A capture view's single target write, published to its capture graph's live state. */
function prepareCaptureView(
  internals: RenderSystemInternals,
  camera: CameraSnapshot,
): readonly import('./typed-frame-graph').CubeCaptureGraphWork[] | undefined {
  const capture = recordContext(internals).captureView;
  if (capture === undefined) return [];
  const work = targetCaptureWork(
    camera,
    camera.target === undefined ? undefined : internals.getRenderTargetPhysical?.(camera.target),
  );
  capture.state.work = work === undefined ? [] : [work];
  return work === undefined ? undefined : capture.state.work;
}

/**
 * Select this frame's planar mirror capture among `auxiliaryCameras`;
 * `render-capture-schedule` calls it in RenderPrepare. Throws
 * {@link PlanarReflectionInvalidError} for a target that cannot hold a mirror.
 */
export function preparePlanarCapture(
  internals: RenderSystemInternals,
  state: CubeCaptureGraphState,
  auxiliaryCameras: readonly CameraSnapshot[],
  frameNumber: number,
): import('../capture/planar-state').PlanarCapture | undefined {
  state.planar ??= new PlanarCaptureState();
  const planarCamera = auxiliaryCameras.find((camera) => camera.planarReflection !== undefined);
  const planarPhysical =
    planarCamera?.target === undefined
      ? undefined
      : internals.getRenderTargetPhysical?.(planarCamera.target);
  if (
    planarPhysical !== undefined &&
    (planarPhysical.descriptor.shape !== '2d' ||
      !planarPhysical.descriptor.sampled ||
      planarPhysical.descriptor.format.endsWith('-srgb'))
  )
    throw new PlanarReflectionInvalidError('target');
  return state.planar.prepare(planarCamera, planarPhysical, frameNumber);
}

const EMPTY_CUBE_CAPTURE_WORK: CaptureGraphCompileInput['work'] = Object.freeze([]);
const EMPTY_RECORD_CAPTURES = Object.freeze({
  cubeCaptureWork: EMPTY_CUBE_CAPTURE_WORK,
  captureGraph: undefined,
});

/** Publish capture state for the display planner, and request recording only for actual faces. */
function prepareCubeCapture(
  capture: CubeCaptureFrameInput | undefined,
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  pipelineState: PipelineState,
  cameraEntityKey: number | undefined,
  shadowMapSize: number | undefined,
  terrainReceivers: CaptureGraphCompileInput['terrainReceivers'],
): {
  readonly cubeCaptureWork: CaptureGraphCompileInput['work'];
  readonly captureGraph: CaptureGraphCompileInput | undefined;
} {
  if (capture === undefined) return EMPTY_RECORD_CAPTURES;
  const probes = capture.reflectionProbes?.graph;
  if (probes === undefined) delete capture.state.reflectionProbes;
  else capture.state.reflectionProbes = probes;
  const work =
    capture.faces.length === 0 ? EMPTY_CUBE_CAPTURE_WORK : capture.faces.map((face) => face.work);
  capture.state.work = work;
  if (
    work.length === 0 &&
    !probes?.work.some(
      (entry) => entry.rawCaptureFace !== undefined && entry.faceCamera !== undefined,
    )
  ) {
    disposeTargetCaptureLighting(capture.state);
    return EMPTY_RECORD_CAPTURES;
  }
  return {
    cubeCaptureWork: work,
    captureGraph: {
      internals,
      cameraEntityKey,
      frameState,
      pipelineState,
      capture,
      work,
      shadowMapSize,
      terrainReceivers,
    },
  };
}

const EMPTY_ENTITY_KEYS: ReadonlySet<number> = new Set<number>();

/** Unknown graphs retain all four padded matrix slots, including recovery/LKG. */
export function directionalShadowPreparationLimit(
  cascadeCount: number | undefined,
  installed: RenderFrameState['compiledFrameGraph'],
  previous: RenderFrameState['compiledFrameGraph'] | undefined,
): number | undefined {
  if (
    !Number.isInteger(cascadeCount) ||
    cascadeCount === undefined ||
    cascadeCount < 1 ||
    cascadeCount > 4
  )
    return undefined;
  const demand = installed?.directionalShadowViewCount;
  const count = demand === 'current' ? cascadeCount : demand;
  if (count === undefined || !Number.isInteger(count) || count < 0 || count > 4) return undefined;
  if (previous !== undefined) {
    const oldDemand = previous?.directionalShadowViewCount;
    const old = oldDemand === 'current' ? cascadeCount : oldDemand;
    if (old === undefined || !Number.isInteger(old) || old < 0 || old > 4) return undefined;
    return Math.max(cascadeCount, count, old);
  }
  return Math.max(cascadeCount, count);
}

function createReflectionFallbackReadbackRequest(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
): ReflectionFallbackReadbackRequest | undefined {
  if (
    !reflectionFallbackDemandOf(internals) ||
    frameState.reflectionFallbackReadback !== undefined
  ) {
    return undefined;
  }
  const graph = frameState.compiledFrameGraph?.targets;
  if (graph === undefined) return undefined;
  const descriptor = graph.getColorTargetDescriptor('reflection-fallback-linear-hdr');
  const texture = graph.getColorTargetTexture('reflection-fallback-linear-hdr');
  if (
    descriptor === undefined ||
    texture === undefined ||
    descriptor.format !== 'rgba16float' ||
    descriptor.sample !== 1
  ) {
    return undefined;
  }
  const { bytesPerRow, byteLength } = textureReadbackLayout(
    descriptor.size.width,
    descriptor.size.height,
    { blockWidth: 1, blockHeight: 1, bytesPerBlock: 8 },
  );
  const created = internals.device.createBuffer({
    label: 'reflection-fallback-linear-hdr.readback',
    size: byteLength,
    usage: GPU_BUFFER_USAGE_COPY_DST | GPU_BUFFER_USAGE_MAP_READ,
    mappedAtCreation: false,
  });
  if (!created.ok) {
    internals.errorRegistry.fire(created.error);
    return undefined;
  }
  return {
    name: 'reflection-fallback-linear-hdr',
    buffer: created.value,
    bytesPerRow,
    width: descriptor.size.width,
    height: descriptor.size.height,
    expected: {
      format: descriptor.format,
      width: descriptor.size.width,
      height: descriptor.size.height,
      usage: GPU_TEXTURE_USAGE_COPY_SRC,
      graphGeneration: graph.graphGeneration,
      frameId: frameState.frameNumber,
      textureIdentity: getTextureIdentity(texture),
    },
    encoded: false,
  };
}

async function mapReflectionFallbackReadback(
  internals: RenderSystemInternals,
  request: ReflectionFallbackReadbackRequest,
  allowZero: boolean,
): Promise<{
  readonly linearHdr: readonly [number, number, number, number];
  readonly hash: string;
  readonly graphGeneration: number;
  readonly textureIdentity: number;
}> {
  try {
    if (!request.encoded) throw new Error('reflection fallback copy was not encoded');
    const mapped = unwrapRhi(await request.buffer.mapAsync(GPU_BUFFER_USAGE_MAP_READ));
    const bytes = new Uint8Array(unwrapRhi(mapped.getMappedRange()).slice(0));
    mapped.unmap();
    const validation = validateGraphTargetCaptureReadback({
      format: 'rgba16float',
      bytes,
      expectedByteLength: request.bytesPerRow * request.height,
      allowZero,
    });
    if (!validation.ok) throw new Error(validation.code);
    let linearHdr: readonly [number, number, number, number] = [0, 0, 0, 0];
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let y = 0; y < request.height; y += 1) {
      for (let x = 0; x < request.width; x += 1) {
        const offset = y * request.bytesPerRow + x * 8;
        // Validation above already rejects non-finite half floats. Scan the
        // raw RGB magnitudes (both signed zero encodings are empty) without
        // allocating/decoding millions of background pixels each frame.
        const red = view.getUint16(offset, true);
        const green = view.getUint16(offset + 2, true);
        const blue = view.getUint16(offset + 4, true);
        if ((red & 0x7fff) !== 0 || (green & 0x7fff) !== 0 || (blue & 0x7fff) !== 0) {
          linearHdr = [
            halfFloat.f16ToF32(red),
            halfFloat.f16ToF32(green),
            halfFloat.f16ToF32(blue),
            halfFloat.f16ToF32(view.getUint16(offset + 6, true)),
          ];
          y = request.height;
          break;
        }
      }
    }
    // A cleared attachment has a non-zero alpha lane, so byte-level
    // validation alone can incorrectly admit an otherwise empty MRT.  When
    // the selected producer is non-neutral, require an actual finite RGB
    // sample before publishing a complete receipt; neutral rows explicitly
    // retain the zero quartet through allowZero=true.
    if (
      !allowZero &&
      !linearHdr.slice(0, 3).some((value) => Number.isFinite(value) && value !== 0)
    ) {
      throw new Error('capture-readback-empty');
    }
    const subtle = globalThis.crypto?.subtle;
    if (subtle === undefined) throw new Error('Web Crypto SHA-256 is unavailable');
    const digest = await subtle.digest('SHA-256', bytes);
    const hash = Array.from(new Uint8Array(digest), (value) =>
      value.toString(16).padStart(2, '0'),
    ).join('');
    return {
      linearHdr,
      hash: `sha256:${hash}`,
      graphGeneration: request.expected.graphGeneration,
      textureIdentity: request.expected.textureIdentity,
    };
  } finally {
    internals.device.destroyBuffer(request.buffer);
  }
}

/**
 * Resolve the history slot of an available volume from its admission and
 * write its adjacent UBO lanes: validity, scope time and elapsed time since
 * the accepted history. The slot is read only when this frame reuses the
 * accepted graph. A capture-only extent the admission did not sign is
 * admitted here through the same rule. False when the upload fails.
 */
function prepareVolumetricFogHistory(
  prepared: PreparedFrameGraph,
  queued: ResolvedFrameTemporal,
  display: InstalledFrameGraph | undefined,
  captureRecording: CaptureRecording | undefined,
):
  | false
  | { readonly context: VolumetricFogFrameContext; readonly signature: VolumeTemporalSignature }
  | undefined {
  const { volume } = prepared;
  if (volume.graphFog?.status !== 'available' || volume.baseContext === undefined) return undefined;
  const { internals, frameState, history, camera, lights } = prepared;
  const { targetW: width, targetH: height } = queued;
  const admission = history.fog;
  const admitted =
    admission !== undefined &&
    admission.signature.width === width &&
    admission.signature.height === height
      ? admission
      : admitVolumeHistory(
          frameState,
          volume.graphFog,
          volume.baseContext,
          camera,
          lights,
          width,
          height,
        );
  const graph = display?.graph ?? captureRecording;
  const historyReadSlot =
    graph !== undefined && frameState.volumetricFogHistoryGraph === graph
      ? admitted.readSlot
      : null;
  const context: VolumetricFogFrameContext = {
    ...volume.baseContext,
    historyReadSlot,
    historyWriteSlot: historyReadSlot === 0 ? 1 : 0,
    historyValid: historyReadSlot !== null,
  };
  const pending = frameState.volumetricFogParams.pending;
  if (pending === null || pending.buffer !== context.paramsBuffer) return false;
  const params = pending.params;
  const historyOffset = 31;
  params[historyOffset] = Number(context.historyValid);
  params[historyOffset + 1] = admitted.signature.worldTimeSeconds ?? 0;
  params[historyOffset + 2] = admitted.elapsedSeconds;
  const historyParamsWritten = internals.device.queue.writeBuffer(
    pending.buffer,
    historyOffset * Float32Array.BYTES_PER_ELEMENT,
    params,
    historyOffset,
    3,
  );
  if (!historyParamsWritten.ok) {
    internals.errorRegistry.fire(historyParamsWritten.error);
    return false;
  }
  return { context, signature: admitted.signature };
}

/** The renderer-owned `gpuDriven` input of one display recording. */
export interface GpuDrivenRecordInput {
  readonly owner: GpuDrivenProduction;
  readonly scene: PersistentGpuDrivenState | undefined;
  /** Texture-backed GPU Scene rows that direct draws read without storage buffers. */
  readonly sceneTextureTables?: import('../scene/render-scene').SceneTextureTables;
  /** Only direct recorders publish through this positional callback. View lanes are Queue-owned. */
  readonly onRasterLane?: (owned: GpuRasterOwnership | undefined) => void;
  readonly activeEntityKeys?: ReadonlySet<number>;
  readonly activeEntityRevision?: number;
  /** Extraction culling count; GPU-owned candidates can stay in residency rows. */
  /** Evaluated only by a dynamic-resolution owner; the count is lazy. */
  readonly visibleRasterRows: number | (() => number);
  readonly cameraVisible?: (source: RenderableSnapshot) => boolean;
  readonly cameraAdmission?: import('../render-system-extract').CameraAdmission;
  readonly telemetryCandidateCount?: number;
  readonly telemetrySubmit?: GpuDrivenLodSubmitIdentity;
  readonly frameTime?: number;
  readonly deviceGeneration?: number;
  readonly surfaceDynamicInput?: SurfaceDynamicInputFrame;
  readonly geometryLane?: 'automatic' | 'direct';
  /** Uncompacted frame whose selection leaves only residual work on the CPU. */
  readonly gpuOwned?: GpuOwnedFrame;
  /** Exact encoded selection, usable even before extraction enters the uncompacted route. */
  readonly onSubmittedSelection?: (selection: GpuDrawSelection) => void;
}

/**
 * Per-attempt state that the recording's `finally` settles on every exit
 * path (camera missing, pipeline pending, swap-chain unavailable, thrown
 * setup, capture-only or display submission).
 */
export interface FrameRecordingAttempt {
  /** Whether the shared frame encoder reached queue submission. */
  submitted: boolean;
  readonly lightTextureResamples: import('../prepare/extended-lighting/light-texture-resample').ScheduledLightTextureResample[];
  /** Fixed face eligibility from this attempt, independent of queue and view retirement. */
  captureAdmits?: (row: RenderableSnapshot, material: RenderableSnapshot['material']) => boolean;
  captureSettled: boolean;
  ownsCaptureGraphs: boolean;
  preparedGpuDriven: PreparedGpuDrivenFrame | undefined;
  shadowMeshLease: ShadowMeshInput | undefined;
  captureBatch: CaptureGraphBatch | undefined;
  completion: Promise<unknown> | undefined;
  fallbackReadback:
    | Promise<{
        readonly linearHdr: readonly [number, number, number, number];
        readonly hash: string;
        readonly graphGeneration: number;
        readonly textureIdentity: number;
      }>
    | undefined;
  captureCompletion: Promise<unknown> | undefined;
  resolutionTiming: GpuTimingCapture | undefined;
  volumeInspectionReady: boolean;
  volumeSubmissionAttempted: boolean;
  preparedVolumetricFog: VolumetricFogFrameContext | undefined;
  volumeCapability: boolean;
  viewVolumetricFog: ExtractedVolumetricFog | undefined;
}

export function createFrameRecordingAttempt(
  volumetricFog: ExtractedVolumetricFog | undefined,
): FrameRecordingAttempt {
  return {
    submitted: false,
    lightTextureResamples: [],
    captureSettled: false,
    ownsCaptureGraphs: false,
    preparedGpuDriven: undefined,
    shadowMeshLease: undefined,
    captureBatch: undefined,
    completion: undefined,
    fallbackReadback: undefined,
    captureCompletion: undefined,
    resolutionTiming: undefined,
    volumeInspectionReady: false,
    volumeSubmissionAttempted: false,
    preparedVolumetricFog: undefined,
    volumeCapability: false,
    viewVolumetricFog: volumetricFog,
  };
}

/** Probe tickets belong to this recording attempt, including preparation barriers. */
function completeReflectionProbeSubmission(
  _internals: RenderSystemInternals,
  frameState: RenderFrameState,
  attempt: FrameRecordingAttempt,
  cubeCapture: CubeCaptureFrameInput | undefined,
  submission: { readonly accepted: boolean; readonly fallbackRequested: boolean },
): void {
  const fallbackSource = frameState.reflectionFallbackObservationSource;
  const targets = frameState.compiledFrameGraph?.targets;
  frameState.reflectionFallbackCompletion = cubeCapture?.reflectionProbes?.completeSubmission(
    submission.accepted,
    attempt.completion ?? attempt.captureCompletion,
    fallbackSource === undefined || targets === undefined
      ? undefined
      : {
          format: fallbackSource.descriptor.format,
          size: fallbackSource.descriptor.size,
          frameId: fallbackSource.frameId,
          graphGeneration: targets.graphGeneration,
          textureIdentity: getTextureIdentity(fallbackSource.texture),
          ...(attempt.fallbackReadback === undefined ? {} : { readback: attempt.fallbackReadback }),
        },
    submission.fallbackRequested,
  );
  frameState.reflectionFallbackObservationSource = undefined;
}

/** Consume the installed display roster directly and append actual capture contributions in order. */
function frameScenePassRequests(
  graph: CaptureRecording | undefined,
  installed: InstalledFrameGraph | undefined,
  batch: CaptureGraphBatch | undefined,
) {
  const display =
    installed?.scenePasses ?? (graph === undefined ? [] : captureRecordingRequests(graph));
  if (batch === undefined) return display;
  let combined: Set<(typeof display)[number]> | undefined;
  for (const capture of captureGraphFrames(batch)) {
    if (capture.recording === graph || capture.recording === installed?.graph) continue;
    const requests = captureRecordingRequests(capture.recording);
    if (requests.length === 0) continue;
    combined ??= new Set(display);
    for (const request of requests) combined.add(request);
  }
  return combined ?? display;
}

function retireCaptureGraphs(attempt: FrameRecordingAttempt): void {
  const { captureBatch, captureCompletion: completion } = attempt;
  if (captureBatch === undefined) return;
  for (const { recording } of captureGraphFrames(captureBatch)) {
    if (recording instanceof NativeCaptureRecording) continue;
    if (completion === undefined) void recording.retire();
    else
      void completion.then(
        () => recording.retire(),
        () => recording.retire(),
      );
  }
}

/** Transfer per-attempt leases to their Commit/Cleanup owners before any history settles. */
export function stageFrameRecordingResources(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  attempt: FrameRecordingAttempt,
): void {
  stageShadowMeshLease(frameState, attempt.shadowMeshLease);
  attempt.shadowMeshLease = undefined;
  const prepared = attempt.preparedGpuDriven;
  if (
    internals.viewEntity === undefined &&
    prepared !== undefined &&
    frameState.gpuDrivenFrame?.prepared !== prepared
  )
    frameState.gpuDrivenFrame = { prepared };
}

/** Stage physical capture completion once; history acceptance remains the World's authority. */
export function stageFrameCaptureCompletion(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  attempt: FrameRecordingAttempt,
  cubeCapture: CubeCaptureFrameInput | undefined,
  graphEncoded: boolean,
): void {
  if (attempt.captureSettled) return;
  attempt.captureSettled = true;
  try {
    const physical = (attempt.completion ?? attempt.captureCompletion) !== undefined;
    completeReflectionProbeSubmission(internals, frameState, attempt, cubeCapture, {
      accepted:
        graphEncoded &&
        attempt.submitted &&
        physical &&
        renderSubmission(renderWorldFor(internals)).accepted,
      fallbackRequested: graphEncoded && reflectionFallbackDemandOf(internals),
    });
  } finally {
    cubeCapture?.state.planar?.stage(attempt.submitted, attempt.captureCompletion);
  }
}

/** Cleanup owns transient retirement, discarded timing and once-per-frame inspection state. */
export function releaseFrameRecordingAttempt(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  attempt: FrameRecordingAttempt,
  lights: ViewLights,
  cubeCapture: CubeCaptureFrameInput | undefined,
): void {
  const submitted = attempt.submitted;
  for (const pending of attempt.lightTextureResamples) pending.work.discard();
  attempt.lightTextureResamples.length = 0;
  if (attempt.captureBatch !== undefined)
    for (const capture of captureGraphFrames(attempt.captureBatch)) {
      for (const pending of capture.frameState.pendingLightTextureResamples ?? [])
        pending.work.discard();
      delete capture.frameState.pendingLightTextureResamples;
    }
  if (!attempt.captureSettled) {
    attempt.captureSettled = true;
    completeReflectionProbeSubmission(internals, frameState, attempt, cubeCapture, {
      accepted: false,
      fallbackRequested: false,
    });
  }
  attempt.shadowMeshLease?.reads.release();
  attempt.shadowMeshLease = undefined;
  frameState.probePlacementFrame = undefined;
  if (attempt.ownsCaptureGraphs) retireCaptureGraphs(attempt);
  if (!submitted) attempt.resolutionTiming?.discard();
  // `render-graph-settle` promotes or rolls back the adopted graph candidate.
  // A submitted attempt's inspection updates with its fog commit, after promotion.
  if (attempt.volumeInspectionReady && !submitted && attempt.volumeSubmissionAttempted) {
    updateVolumetricFogInspection(
      frameState,
      attempt.viewVolumetricFog,
      lights,
      attempt.preparedVolumetricFog,
      submitted,
      attempt.volumeCapability,
      attempt.volumeSubmissionAttempted,
    );
  }
  // feat-20260608-cluster-lighting M5 / w22: clear Standard once-per-frame fired
  // set so the next frame re-fires if the condition persists.
  frameState.standardOncePerFrameFired.clear();
}

/** Direct recorders prepare in place; view recordings consume the Queue system's product. */
function prepareGpuDrivenRecordingShadows(
  internals: RenderSystemInternals,
  input: import('./frame-gpu-driven-input').FrameGpuDrivenInput,
  frame: GpuDrivenRecordInput,
  attempt: FrameRecordingAttempt,
  profile: RecordProfileRunner | undefined,
  lights: ViewLights,
  targetSize: number | undefined,
  graphGeneration: number,
  directionalLimit: number | undefined,
): boolean {
  const request = input.request;
  if (internals.viewEntity === undefined && request !== undefined) {
    const prepared = runRecordProfilePhase(profile, 'record/gpu-driven-prepare', () =>
      frame.owner.prepare(request),
    );
    if (!prepared.ok) {
      internals.errorRegistry.fire(prepared.error);
      return false;
    }
    attempt.preparedGpuDriven = prepared.value;
  }
  return updateGpuDrivenShadowViews(
    internals,
    attempt.preparedGpuDriven,
    profile,
    input.shadowViews,
    lights,
    targetSize,
    graphGeneration,
    directionalLimit,
  );
}

function publishSubmittedDrawEvidence(
  renderables: FrameList<RenderableSnapshot>,
  selection: PreparedGpuDrivenFrame['selection'],
  onRenderableDraw: Parameters<typeof emitGpuDrivenDrawReceipts>[2] | undefined,
  frameGpuDriven: GpuDrivenRecordInput | undefined,
): void {
  if (frameGpuDriven === undefined) return;
  const owned = frameGpuDriven.gpuOwned;
  const publish = frameGpuDriven.onSubmittedSelection;
  if (publish !== undefined) publish(selection);
  else {
    if (onRenderableDraw === undefined) return;
    if (selection !== EMPTY_GPU_DRAW_SELECTION)
      emitGpuDrivenDrawReceipts(renderables, selection, onRenderableDraw);
  }
  frameGpuDriven.owner.recordDrawSummary(() => {
    if (owned === undefined) return summarizeGpuDrivenDraws(renderables, selection);
    const residual = owned.residualSet(selection);
    return summarizeGpuDrivenDraws(renderables, selection, (row) => {
      const slot = owned.slots.identitySlot(row.entityKey);
      return slot !== undefined && residual.has(slot);
    });
  });
}

/** A published atlas needs either a local read lease or a cascade cadence witness.
 * This admits observation only. Frame settlement still validates the witness. */
function canObserveDirectionalShadowAtlas(
  fixedDomain: boolean,
  lease: RenderReadLease | undefined,
  lights: ViewLights,
  casters: PersistentShadowCasterProjection | undefined,
): boolean {
  return (
    fixedDomain &&
    (lease !== undefined ||
      (lights.directionalCsmConfig?.staggerCascades === true &&
        casters?.content.publicationSource !== undefined))
  );
}

const collectsShadowMeshReads = (
  frameState: RenderFrameState,
  lease: ShadowMeshInput | undefined,
) =>
  lease !== undefined && lease.reads !== frameState.directionalShadowCache?.meshReads
    ? lease
    : undefined;

function selectDirectionalShadowLod(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  fixedShadowDomain: boolean,
): RenderFrameState['directionalShadowLod'] {
  if (fixedShadowDomain && selectGpuLodLane(internals.device.caps) === 'cpu') {
    frameState.directionalShadowLod ??= { values: [], token: {} };
  } else {
    frameState.directionalShadowLod = undefined;
  }
  return frameState.directionalShadowLod;
}

/** A retained barrel-distortion graph must still match the requested extent. */
function retainedGraphExtentMismatch(
  frameState: RenderFrameState,
  acceptedExtent: RenderExtent | undefined,
  renderExtent: RenderExtent | undefined,
): boolean {
  if (frameState.barrelDistortionGraphResolution !== 'retained') return false;
  if (renderExtent === undefined) return acceptedExtent !== undefined;
  return (
    acceptedExtent?.internalWidth !== renderExtent.internalWidth ||
    acceptedExtent?.internalHeight !== renderExtent.internalHeight ||
    acceptedExtent?.outputWidth !== renderExtent.outputWidth ||
    acceptedExtent?.outputHeight !== renderExtent.outputHeight
  );
}

/** Release the unpublished resources of a plan whose recording will not use its candidate. */
export function rejectFeaturePlan(plan: ViewFeaturePlan): void {
  plan.candidate?.onRejected?.();
}

/**
 * The Feature and pass plans RenderQueue wrote for this recording's view. A
 * plan RenderQueue did not write is fired and rejects the Feature candidate.
 */
function consumeViewPlans(
  internals: RenderSystemInternals,
): Result<
  { featurePlan: ViewFeaturePlan; passPlan: ViewPassPlan },
  RendererOperationError<'graph-build-failed'>
> {
  const feature = consumeViewFeaturePlan(internals);
  if (!feature.ok) {
    return err(planMissingError(feature.error));
  }
  const pass = consumeViewPassPlan(internals);
  if (!pass.ok) {
    rejectFeaturePlan(feature.value);
    return err(planMissingError(pass.error));
  }
  return ok({ featurePlan: feature.value, passPlan: pass.value });
}

/** A plan RenderQueue did not write fails this view's draw as data; the world stays healthy. */
export function planMissingError(
  missing: FeaturePlanMissing | PassPlanMissing,
): RendererOperationError<'graph-build-failed'> {
  return new RendererOperationError('graph-build-failed', {
    operation: 'draw',
    cause: {
      code: missing.code,
      expected: `${missing.system} plans the recorded view in RenderQueue`,
      hint: 'keep the RenderQueue plan systems registered',
      detail: { system: missing.system },
    },
  });
}

/**
 * Fixed lighting bindings belong to the selected graph. Ordered Forward
 * storage reads the current preparation and admits its physical ports separately.
 */
function uploadAcceptedStandardLighting(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  installed: InstalledFrameGraph | undefined,
  pipelineState: PipelineState,
  camera: CameraSnapshot,
  standard: StandardTopologyInputValue,
  profilePhase: RecordProfileRunner | undefined,
  projectorLightSlot: number | undefined,
  attempt: FrameRecordingAttempt,
): boolean {
  if (installed === undefined) return true;
  if (
    installed.standardLighting !== 'current' &&
    !matchesStandardLightingDeclaration(installed.standardLighting, standard)
  ) {
    internals.errorRegistry.fire(
      new RendererOperationError('device-operation-failed', {
        operation: 'draw',
        cause: {
          code: 'standard-graph-generation-mismatch',
          expected: 'the selected graph admits the prepared Standard lighting bindings',
          hint: 'retry the frame after the Standard graph candidate is accepted',
          detail: {
            expected: standardLightingDeclaration(standard),
            actual: installed.standardLighting,
          },
        },
      }),
    );
    return false;
  }
  if (standard.kind !== 'clustered') return true;
  // The clustered HDRP payload owns the direct-light slot upload, so it must
  // also drive the shared IES/light-texture resource upload from the
  // authoritative extracted-light corpus. The prepared local carrier can omit
  // the source payload on this path, leaving the shader bound to its white
  // Cookie fallback even though the authored handle is valid.
  const clusterWrite = runRecordProfilePhase(profilePhase, 'record/scene-state/hdrp-cluster', () =>
    writeHdrpClusterAndSsaoBuffers(
      internals,
      frameState,
      camera,
      standard.prepared,
      standard.transport,
      profilePhase,
      pipelineState.hdrpClusterMembershipPipeline !== null,
      pipelineState.hdrpClusterMembershipBindGroupLayout,
      projectorLightSlot,
      pipelineState,
    ),
  );
  const pendingResamples = frameState.pendingLightTextureResamples;
  if (pendingResamples !== undefined) {
    attempt.lightTextureResamples.push(...pendingResamples);
    delete frameState.pendingLightTextureResamples;
  }
  if (!clusterWrite.ok) {
    internals.errorRegistry.fire(clusterWrite.error);
    return false;
  }
  return true;
}

/**
 * Only the installed stock graph's capable Shadow lane can release its unused
 * legacy mesh slots. Every material row is kept: alpha/custom Shadow groups
 * still bind that table, and its getters/diagnostics remain observed.
 */
function gpuOwnsShadowGeometryFor(
  rendererRecording: boolean,
  attempt: FrameRecordingAttempt,
  cubeCapture: CubeCaptureFrameInput | undefined,
  display: InstalledFrameGraph | undefined,
  raster: PreparedGpuDrivenFrame | undefined,
): boolean {
  return (
    rendererRecording &&
    attempt.captureBatch === undefined &&
    !hasCubeCaptureViews(cubeCapture) &&
    display?.directionalShadowViewCount !== undefined &&
    raster?.shadowDirectRequired === false &&
    raster.shadowViewPool !== undefined
  );
}

/** Cleanup consumes rows only when a per-entity resource owner needs them. */
function* cacheRows(groups: readonly DrawRows[]) {
  let entry: { source: RenderableSnapshot } | undefined;
  for (const rows of groups)
    for (let index = 0; index < rows.length; index++) {
      const source = drawSourceAt(rows, index);
      if (source === undefined) continue;
      entry ??= { source };
      entry.source = source;
      yield entry;
    }
}

function pipelinePreparationSources(
  nativeScene: PersistentGpuDrivenState | undefined,
  sourceRenderables: FrameList<RenderableSnapshot>,
): RenderableSnapshot[] {
  const sources: RenderableSnapshot[] = [];
  if (nativeScene === undefined) {
    for (const source of sourceRenderables)
      if (source.pipelinePreparation !== undefined) sources.push(source);
    return sources;
  }
  const slots = nativeScene.pipelinePreparationSlots;
  if (slots === undefined) return sources;
  const keys = FrameSet.isFixed(slots) ? slots.borrowKeys() : slots;
  for (const slot of keys) {
    const source = nativeScene.drawSnapshotAt?.(slot);
    if (source !== undefined) sources.push(source);
  }
  return sources;
}

function forwardViewShadowReception(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  lights: ViewLights,
  renderPath: 'forward' | 'deferred',
  contactShadow: boolean,
  cloudShadow: boolean,
  capsuleShadow: boolean,
): boolean | undefined {
  if (internals.device.caps.backendKind !== 'wgpu-webgl2' || renderPath !== 'forward')
    return undefined;
  const profile = frameState.cameraStandardProfile ?? internals.standardProfile;
  return (
    lights.shadowViews.length > 0 ||
    (contactShadow && !forwardPrepassDisabled(profile)) ||
    cloudShadow ||
    capsuleShadow
  );
}

function capsuleShadowLightFor(
  capsuleShadowDirectional: boolean,
  lights: ViewLights,
  renderables: FrameList<RenderableSnapshot>,
) {
  if (
    !capsuleShadowDirectional ||
    lights.directional === undefined ||
    lights.cascades?.directionalShadowQuality === undefined
  ) {
    return undefined;
  }
  return {
    direction: lights.directional.direction,
    coneHalfAngle: capsuleConeHalfAngle(lights.cascades?.directionalShadowQuality),
    renderables,
  };
}

/**
 * View / mesh uniform uploads are needed when geometry or a feature consumes
 * View, or when a skybox, gradient sky, atmosphere or volume reads the View UBO. The
 * clear-pass-only path skips the writeBuffer round-trips.
 */
function frameNeedsViewUploads(
  frameState: RenderFrameState,
  meshRows: boolean,
  raster: PreparedGpuDrivenFrame | undefined,
  materialSlotCount: number,
  skyboxActive: boolean,
  activeVolume: VolumetricFogFrameContext | undefined,
  preparedVolume: VolumetricFogFrameContext | undefined,
): boolean {
  return (
    meshRows ||
    (raster !== undefined && materialSlotCount > 0) ||
    viewFeaturesOf(frameState).work.plans.some(({ plan }) => plan.passes.length > 0) ||
    skyboxActive ||
    frameState.environmentFrame?.source.kind === 'atmosphere' ||
    activeVolume !== undefined ||
    preparedVolume !== undefined
  );
}

const currentShadowMeshInput = (fixed: boolean, lease: ShadowMeshInput | undefined) =>
  fixed && lease !== undefined && shadowMeshInputCurrent(lease) ? lease : undefined;

function sealPreparedResourceReads(
  internals: RenderSystemInternals,
  attempt: FrameRecordingAttempt,
): boolean {
  const sealedReads = attempt.preparedGpuDriven?._sealResourceReads();
  if (sealedReads === undefined || sealedReads.ok) return true;
  internals.errorRegistry.fire(sealedReads.error);
  return false;
}

/** Staggered cascades without a GPU shadow pool publish one cascade cadence. */
function prepareCascadeStagger(
  frameState: RenderFrameState,
  lights: ViewLights,
  sourceScope: RenderResourceScope,
  projection: PersistentShadowCasterProjection | undefined,
  raster: PreparedGpuDrivenFrame | undefined,
  cache: ReturnType<typeof prepareDirectionalShadowCache>,
) {
  if (
    lights.directionalCsmConfig?.staggerCascades !== true ||
    raster?.shadowViewPool !== undefined
  ) {
    return { shadowPublication: undefined, cascadeCadence: undefined };
  }
  return {
    shadowPublication: currentDirectionalShadowPublication(
      sourceScope,
      projection,
      frameState.directionalShadowCache,
    ),
    cascadeCadence: prepareDirectionalCascadeCadence(
      lights,
      frameState.directionalShadowCache === null ? undefined : frameState.directionalCascadeCadence,
      cache.miss,
      cache.next?.lightViewProj ??
        (cache.miss === undefined ? frameState.directionalShadowCache?.lightViewProj : undefined),
    ),
  };
}

function writePlanarReflectionUniform(
  internals: RenderSystemInternals,
  pipelineState: PipelineState,
  planarCapture: ReturnType<PlanarCaptureState['current']>,
): void {
  const planarUniform = encodePlanarReflectionUniform(
    planarCapture?.camera,
    planarCapture === undefined
      ? 1
      : planarReflectionLevels(
          internals.device,
          planarCapture.camera.planarReflection,
          planarCapture.physical.descriptor,
        ),
  );
  unwrapRhi(
    internals.device.queue.writeBuffer(
      pipelineState.viewUniformBuffer,
      PLANAR_REFLECTION_UNIFORM_OFFSET,
      planarUniform,
    ),
  );
}

/** Prepare the compiled graph's scene and shadow pipelines; pending work defers the picture. */
function prepareFramePipelines(
  frameState: RenderFrameState,
  display: InstalledFrameGraph | undefined,
  passCtx: _InternalRenderPipelineContext,
  hasShadowViews: boolean,
  rendererRecording: boolean,
  materialArtifacts: ReadonlyMap<string, MaterialShaderArtifact> | undefined,
  materials: MaterialFrame,
): void {
  // The current compiled graph owns material and utility PSO demand together.
  // Registering work never records a detached graph or acquires a surface.
  if (display !== undefined) {
    const prepare = () => {
      for (const prepare of display.scenePipelinePreparations ?? []) {
        // The typed owner requests its selected material and geometry PSOs
        // without attachments. Waiting for raster recording serializes hidden
        // material preparation behind unrelated capture/resource readiness.
        prepare(passCtx, materialArtifacts ?? new Map());
      }
    };
    const pending = () =>
      markPipelinePreparationPending(frameState, { code: 'scene-pipeline-preparation' });
    if (passCtx.runtime.withPipelinePreparationErrors === undefined) prepare();
    else passCtx.runtime.withPipelinePreparationErrors(prepare, pending);
  }
  frameState.candidatePipelinePreparations?.process(passCtx, hasShadowViews);
  if (
    display?.prepareGpuDrivenPipelines?.(
      passCtx.pipelinePreparationEntries,
      materialArtifacts,
      (reason) => {
        frameState.pipelinePreparationPendingReason ??= Object.freeze(reason);
      },
      materials,
    ) === false
  ) {
    markPipelinePreparationPending(frameState, { code: 'scene-pipeline-preparation' });
  }
  if (hasShadowViews)
    prepareShadowMaterialPipelines(
      passCtx,
      rendererRecording,
      display?.requiresShadowPipelinePreparation,
    );
  if (passCtx.assets.shaderRegistry.hasPendingMaterialPreparations())
    markPipelinePreparationPending(frameState, { code: 'scene-pipeline-preparation' });
  // A pending native pipeline prevents material binding from reaching the
  // generators. Start the selected draw textures while the pipeline runs.
  if (frameState.pipelinePreparationPending)
    prepareGeneratedDrawTextures(
      passCtx.validatedOrdered,
      materials,
      passCtx.resourceScopes ?? passCtx.world,
      passCtx.store,
    );
}

/** Reuse an existing timing owner, or allocate one for this ready frame. */
function allocateResolutionTiming(
  internals: RenderSystemInternals,
  sampleResolution: boolean,
  timingCapture: GpuTimingCapture | undefined,
): GpuTimingCapture | undefined {
  if (
    !sampleResolution ||
    timingCapture !== undefined ||
    (internals.gpuPassTimingSession !== undefined &&
      internals.gpuPassTimingDeviceGeneration !== undefined)
  )
    return undefined;
  const created = GpuTimingCapture.create(internals.device);
  return created.ok ? created.value : undefined;
}

function submittedFrameInspection(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  camera: CameraSnapshot,
  standard: StandardTopologyInputValue,
  lights: ViewLights,
  transparency: TransparencyInspection,
  renderables: FrameList<RenderableSnapshot>,
  materials: MaterialFrame,
  capsuleShadowDirectional: boolean,
): NonNullable<RenderFrameState['submittedInspection']> {
  const profile = frameState.cameraStandardProfile ?? internals.standardProfile;
  const submittedBinding = frameState.compiledFrameGraph;
  const receiver = currentForwardShadowReceiver(frameState);
  const readStandardLighting = captureStandardLighting(standard, {
    config: frameState.installedPipelineConfig?.ambientOcclusion,
    graph: submittedBinding?.ambientOcclusion,
    installedGraphGeneration: submittedBinding?.targets.graphGeneration,
    deviceGeneration: recordContext(internals).deviceScope.generation,
    forwardPrepass: profile?.forwardPrepass,
    directOutput: profile?.directOutput,
    gtaoHistoryFrames: recordedGtaoHistoryLength(frameState),
  });
  const effectiveAntialias = forwardDirectOutputActive(profile)
    ? isMultisampleAntialias(camera.antialias)
      ? ('msaa' as const)
      : ('none' as const)
    : camera.antialias;
  return {
    ...(receiver === undefined ? {} : { forwardShadow: inspectForwardShadow(receiver, standard) }),
    ...(profile === undefined
      ? {}
      : {
          viewConfiguration: {
            requested: {
              renderPath: internals.requestedStandardProfile?.renderPath ?? profile.renderPath,
              antialias: camera.antialias,
            },
            effective: {
              renderPath: profile.renderPath,
              antialias: effectiveAntialias,
              geometrySampleCount:
                frameState.compiledFrameGraph?.targets.getColorTargetTexture('scene-color-msaa') ===
                undefined
                  ? 1
                  : 4,
            },
          },
        }),
    get standardLighting() {
      return readStandardLighting();
    },
    pointShadow: inspectPointShadow(lights.pointShadow, SHADOW_ATLAS_DEFAULT_LAYERS),
    transparency,
    capsuleShadow: inspectCapsuleShadow(
      renderables,
      materials,
      forwardDirectOutputActive(profile)
        ? 'forward-direct-output'
        : forwardPrepassDisabled(profile)
          ? 'forward-prepass-disabled'
          : capsuleShadowDirectional,
      lights.cascades?.directionalShadowQuality !== undefined,
      frameState.capsuleShadowSubmission,
      internals.demandCapsuleShadow ?? (() => undefined),
    ),
  };
}

/** Publish the reflection-fallback readback once its submission completes. */
function observeReflectionFallbackReadback(
  internals: RenderSystemInternals,
  attempt: FrameRecordingAttempt,
  request: ReflectionFallbackReadbackRequest | undefined,
  cubeCapture: CubeCaptureFrameInput | undefined,
  done: Promise<unknown>,
): void {
  if (request === undefined) return;
  attempt.fallbackReadback = done.then(
    () =>
      mapReflectionFallbackReadback(
        internals,
        request,
        cubeCapture?.reflectionProbes?.fallbackHasNonNeutral !== true,
      ),
    (cause) => {
      internals.device.destroyBuffer(request.buffer);
      throw cause;
    },
  );
}

/** Direct harness: one submission whose RenderRecord opens the frame encoder. */

export interface FrameRecordingInput {
  readonly internals: RenderSystemInternals;
  readonly world: RenderResourceScope;
  readonly cameras: CameraSnapshot[];
  readonly lights: ViewLights;
  readonly renderables: FrameList<RenderableSnapshot>;
  readonly transparentDispatch: DispatchList;
  readonly frameState: RenderFrameState;
  readonly dispatchCounts: DispatchCounts;
  readonly bindGroupCounts: BindGroupCounts;
  readonly skylight: SkylightSnapshot | undefined;
  readonly skylightCount: number;
  readonly skybox: SkyboxSnapshot | undefined;
  readonly postProcessParams: ReadonlyMap<string, Uint8Array>;
  readonly sourceScope: RenderResourceScope | undefined;
  readonly profilePhase: RecordProfileRunner | undefined;
  readonly gpuDriven: GpuDrivenRecordInput | undefined;
  readonly renderReadLease: RenderReadLease | undefined;
  readonly cubeCapture: CubeCaptureFrameInput | undefined;
  readonly environmentSignature: string | undefined;
  readonly fogSignature: string | undefined;
  readonly environmentReady: boolean | undefined;
  readonly volumetricFog: ExtractedVolumetricFog | undefined;
  readonly timingCapture: GpuTimingCapture | undefined;
  readonly shadowCasterProjection: PersistentShadowCasterProjection | undefined;
  readonly onRenderableDraw: RenderableDrawRecorder | undefined;
  readonly analyticFog: FogFrame | undefined;
  readonly sampleTimeSeconds: number | undefined;
  readonly temporalReset: boolean | undefined;
  readonly cloudLayer: ExtractedCloudLayer | undefined;
  readonly directionalShadowCascadeCount: number | undefined;
  readonly rendererRecording: boolean | undefined;
}

/** Prepare the immutable material read domain and its actual direct-geometry resolvers. */
function prepareFrameMaterialReads(input: {
  readonly internals: RenderSystemInternals;
  readonly world: RenderResourceScope;
  readonly sourceScope: RenderResourceScope;
  readonly pipelineState: PipelineState;
  readonly frameState: RenderFrameState;
  readonly renderables: FrameList<RenderableSnapshot>;
  readonly transparentDispatch: DispatchList;
  readonly nativeScene: PersistentGpuDrivenState | undefined;
  readonly shadowCasterProjection: PersistentShadowCasterProjection | undefined;
  readonly profilePhase: RecordProfileRunner | undefined;
  readonly camera: CameraSnapshot;
  readonly captureOnly: boolean | undefined;
}) {
  const { internals, sourceScope, shadowCasterProjection, camera } = input;
  const sourceRenderables = shadowCasterProjection?.renderables ?? input.renderables;
  const { materials: fixedMaterials, manualSubsurface } = resolveFrameMaterials(
    shadowCasterProjection,
    sourceRenderables,
  );
  if (!input.captureOnly && shadowCasterProjection !== undefined)
    input.frameState.materialBgAssemblyCache.adoptMaterials(fixedMaterials);
  const prepareSources = (sources: FrameList<RenderableSnapshot>, dispatch: DispatchList = []) =>
    runRecordProfilePhase(input.profilePhase, 'record/validation', () =>
      validateRenderables(
        internals,
        input.world,
        sourceScope,
        input.pipelineState,
        input.frameState,
        sources,
        dispatch,
        EMPTY_ENTITY_KEYS,
        input.profilePhase,
        undefined,
        fixedMaterials,
        shadowCasterProjection?.content.meshes,
        shadowCasterProjection?.content.rows,
      ),
    );
  const prepareGeometry = (
    mesh: MeshGpuHandles,
    material: MaterialSnapshot,
    source?: RenderableSnapshot,
  ) => {
    const effective = materialGeometry(mesh, material, () =>
      internals.gpuStore.ensureNineSliceGeometry().unwrap(),
    );
    // Direct draws of a shared morph batch deform each member's own stream.
    return source?.morph === undefined
      ? effective
      : directMorphGeometry(internals, sourceScope, source, effective);
  };
  const lodRows = cpuLaneLodRows(internals.device.caps, camera);
  // Only the manual recorder path lacks native source bindings. Here these
  // rows are actual Direct draw inputs, not a GPU-side validation mirror.
  const manualDraws =
    input.nativeScene === undefined
      ? lodRows(prepareSources(input.renderables, input.transparentDispatch)).filter((row) =>
          cameraAdmitsLayers(camera, row.source),
        )
      : [];
  return {
    sourceRenderables,
    fixedMaterials,
    manualSubsurface,
    prepareSources,
    prepareGeometry,
    manualDraws,
  };
}

/** Caster suppression and Forward topology derive from the same cooked consumer. */
function capsuleShadowPolicy(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  standard: StandardTopologyInputValue,
  lights: ViewLights,
  renderables: FrameList<RenderableSnapshot>,
) {
  const shaders = internals.standardSceneShaders;
  const capsuleShadowDirectional =
    standard.prepared.renderPath === 'deferred' ||
    (!forwardPrepassDisabled(frameState.cameraStandardProfile ?? internals.standardProfile) &&
      shaders !== undefined &&
      'forwardContact' in shaders &&
      'forwardScreenCompose' in shaders);
  const capsuleShadows =
    capsuleShadowDirectional &&
    lights.cascades?.directionalShadowQuality !== undefined &&
    hasCapsuleShadowDemand(renderables);
  return { capsuleShadowDirectional, capsuleShadows };
}

function stageVolumePreparation(
  frameState: RenderFrameState,
  attempt: FrameRecordingAttempt,
  volume: FrameVolumetricFog,
): void {
  if (volume.preparingPrograms) {
    markPipelinePreparationPending(frameState, {
      code: 'scene-pipeline-preparation',
      pass: 'volumetric-fog',
    });
    return;
  }
  attempt.volumeInspectionReady = true;
  attempt.volumeCapability = volume.capability;
  attempt.viewVolumetricFog = volume.viewFog;
  attempt.preparedVolumetricFog = volume.prepared;
}

/** CPU preparation before graph compilation; its product lives on the recording view. */
export function prepareFrameGraphInputs(
  input: FrameRecordingInput,
  attempt: FrameRecordingAttempt,
) {
  beginClusterWorkConformanceFrame(
    input.frameState.standardClusterWorkConformance,
    input.frameState.frameNumber,
    input.internals.observationFrameId,
  );
  let {
    internals,
    world,
    cameras,
    lights,
    renderables,
    transparentDispatch,
    frameState,
    skylight,
    skybox,
    sourceScope = world,
    profilePhase,
    gpuDriven,
    renderReadLease,
    cubeCapture,
    environmentSignature = '',
    fogSignature = '',
    environmentReady = true,
    volumetricFog,
    shadowCasterProjection,
    analyticFog,
    temporalReset = false,
    cloudLayer,
    directionalShadowCascadeCount,
    rendererRecording = false,
  } = input;

  frameState.reflectionFallbackObservationSource = undefined;
  frameState.reflectionFallbackCompletion = undefined;
  // `render-graph-settle` advances `frameState.frameNumber` exactly once per
  // recorded attempt regardless of which early-return branch is taken. The
  // boolean result reports whether the shared frame encoder reached queue
  // submission; prepared graphics uses it to distinguish in-flight from
  // unsubmitted buffer leases.
  // No Camera is a valid scene state. The internal snapshot supplies only
  // stable clear/UI frame parameters; it never becomes an authored view.
  const admitted = admitRecordScene(input);
  renderables = admitted.renderables;
  transparentDispatch = admitted.transparentDispatch;
  gpuDriven = admitted.gpuDriven;
  const captureOnly = cubeCapture?.captureOnly === true;
  const { camera } = admitted;
  if (camera === undefined) return { kind: 'rejected' as const };
  assertProbePlacementSingleView(
    internals,
    frameState,
    camera,
    cameras.length,
    cubeCapture,
    captureOnly,
  );
  frameState.ssrRequested = camera.screenSpaceReflection !== undefined;
  const pipelineState = admitFramePipeline(internals, frameState);
  if (pipelineState === null) return { kind: 'rejected' as const };
  resetFrameAttemptOutputs(internals, frameState);

  const lightingPreparation = runRecordProfilePhase(profilePhase, 'record/scene-state', () => {
    const shadowRenderables = shadowCasterProjection?.renderables ?? renderables;
    const foldBuckets = runRecordProfilePhase(
      profilePhase,
      'record/scene-state/fold-buckets',
      () =>
        gpuDriven?.scene !== undefined && shadowCasterProjection !== undefined
          ? []
          : computeFoldBuckets(world, frameState, transparentDispatch, (index) =>
              renderables.at(index),
            ),
    );

    // `render-standard-lighting` prepared the view's lighting in RenderPrepare.
    const lighting = consumeViewStandardLighting(internals, frameState, pipelineState, () =>
      prepareFrameLighting(
        internals,
        frameState,
        lights,
        cameras[0],
        pipelineState,
        shadowRenderables,
      ),
    );
    if (!lighting.ok) return lighting;
    const { light, standard } = lighting.value;
    // RenderQueue planned this view's Feature composite/post candidate and pass families.
    const plans = consumeViewPlans(internals);
    if (!plans.ok) return plans;
    const { featurePlan, passPlan } = plans.value;

    return {
      ok: true as const,
      value: { foldBuckets, light, standard, featurePlan, passPlan, shadowRenderables },
    };
  });
  if (!lightingPreparation.ok) {
    internals.errorRegistry.fire(lightingPreparation.error);
    return { kind: 'rejected' as const };
  }
  const { foldBuckets, light, standard, featurePlan, passPlan, shadowRenderables } =
    lightingPreparation.value;
  const featureGraphCandidate = featurePlan.candidate;
  // Retain the picture and use the ordinary barrier while an authored image
  // prepares; no scene graph, history or draw receipt is promoted by it.
  if (
    shouldDeferImageDisplay(
      internals,
      world,
      frameState,
      camera,
      cameras.length,
      captureOnly,
      skylight,
      skybox,
      featureGraphCandidate,
      cubeCapture,
    )
  ) {
    return { kind: 'pending' as const, featurePlan };
  }

  const { capsuleShadowDirectional, capsuleShadows } = capsuleShadowPolicy(
    internals,
    frameState,
    standard,
    lights,
    shadowRenderables,
  );

  // 0 renderables is a legitimate scene: the frame falls through to encode
  // and submit a clear-pass-only render pass so the canvas is painted with
  // `clearColor`. Geometry submission is conditional on validated rows.
  // Per-spot perspective `lightViewProj` matrices fold into the View UBO
  // tail and are written with the per-frame view payload below.
  // `render-view-topology` planned this view's shadow size, terrain receivers,
  // cloud shadow, analytic fog and volumetric fog in RenderPrepare.
  const {
    directionalShadowMapSize: effectiveShadowMapSize,
    spotShadowMapSize: effectiveSpotShadowMapSize,
    shadowMapSize: graphShadowMapSize,
    terrainReceivers,
    cloudShadow: cloudShadowProjection,
    analyticFog: analyticFogActive,
    volume,
  } = consumeViewTopology(internals, () =>
    planViewTopology({
      internals,
      frameState,
      world,
      sourceScope,
      camera,
      lights,
      sourceRenderables: shadowRenderables,
      volumetricFog,
      cloudLayer,
      analyticFog,
    }),
  );
  stageVolumePreparation(frameState, attempt, volume);
  const directionalPreparationLimit = directionalShadowPreparationLimit(
    directionalShadowCascadeCount,
    frameState.compiledFrameGraph,
    frameState.compiledFrameGraphCandidate?.previous.installed,
  );
  const hasShadowViews = hasShadowViewDemand(lights);

  let acceptedMaterialArtifacts: ReadonlyMap<string, MaterialShaderArtifact> | undefined;
  let acceptedShadowMaterialArtifacts: ReadonlyMap<string, MaterialShaderArtifact> | undefined;
  let materialBindingClasses: ReadonlyMap<string, string> | undefined;
  let directShadowValidated: DrawRows | undefined;
  let directShadowMaterials: MaterialRelationFrame | undefined;
  const { cubeCaptureWork, captureGraph } = prepareCubeCapture(
    cubeCapture,
    internals,
    frameState,
    pipelineState,
    camera.entityKey,
    graphShadowMapSize,
    terrainReceivers,
  );
  const captureViewWork = prepareCaptureView(internals, camera);
  if (captureViewWork === undefined) return { kind: 'rejected' as const };
  // `render-ssr-admission` admitted this view's SSR in RenderQueue.
  const ssr = consumeViewSsrAdmission(internals, camera);
  warnSsrFallbackOnly(frameState, internals, ssr.admission);
  // `render-history-admission` admitted this view's fog and SSR history in RenderQueue.
  const history = consumeViewHistoryAdmission(internals);
  // `render-gpu-driven-prepare` queried this view's GPU Scene and selected its lane in RenderQueue.
  const consumedGpuDriven = consumeRecordingGpuDriven(
    {
      internals,
      frameState,
      sourceScope,
      camera,
      lights,
      renderables,
      shadowCasterProjection,
      materialBindingClasses:
        cubeCapture?.reflectionProbes?.bindingClasses ?? EMPTY_MATERIAL_BINDINGS,
      profilePhase,
    },
    gpuDriven,
    standard,
    pipelineState,
  );
  if (consumedGpuDriven.kind !== 'ready') return { ...consumedGpuDriven, featurePlan };
  gpuDriven = consumedGpuDriven.input;
  const frameGpuDriven = consumedGpuDriven.frame;
  const gpuInput = consumedGpuDriven.gpuInput;
  const gpuDrivenMeshes = gpuInput.meshes;
  attempt.preparedGpuDriven = consumedGpuDriven.prepared;
  const nativeScene = gpuDriven?.scene;
  const {
    sourceRenderables,
    fixedMaterials,
    manualSubsurface,
    prepareSources,
    prepareGeometry,
    manualDraws,
  } = prepareFrameMaterialReads({
    internals,
    world,
    sourceScope,
    pipelineState,
    frameState,
    renderables,
    transparentDispatch,
    nativeScene,
    shadowCasterProjection,
    profilePhase,
    camera,
    captureOnly,
  });
  const fixedShadowDomain = isFixedShadowDomain(
    rendererRecording,
    captureOnly,
    nativeScene,
    shadowCasterProjection,
    lights,
    effectiveShadowMapSize,
  );
  // Capture the physical epoch before preparing any direct caster rows.
  const meshChanges = canObserveDirectionalShadowAtlas(
    fixedShadowDomain,
    renderReadLease,
    lights,
    shadowCasterProjection,
  )
    ? internals.gpuStore.meshChanges
    : undefined;
  const meshEpoch = meshChanges?.epoch;
  const meshGeneration = meshChanges?.generation;
  let directMeshDomain: object | null = null;
  // CPU material-derived selection has no fixed source witness yet.
  let shadowGeometryFixed = fixedShadowDomain;
  const shadowLodSelection = selectDirectionalShadowLod(internals, frameState, fixedShadowDomain);
  const shadowLodRows = cpuLaneLodRows(internals.device.caps, camera, shadowLodSelection);
  frameState.drawPhases ??= new ViewDrawPhases();
  const drawPhases = frameState.drawPhases;
  const directShadowInputs = (scene: PersistentGpuDrivenState): DirectShadowInputs => ({
    scene,
    phases: drawPhases,
    retainMaterialBindings: canRetainMaterialBindings(materialBindingClasses),
    meshes: gpuDrivenMeshes,
    sourceScope,
    materials: fixedMaterials,
    prepareSources,
    viewDraws: shadowCasterProjection?.content.viewDraws,
    prepareGeometry,
    meshResidency: internals.gpuStore.meshChanges,
    lodRows: shadowLodRows,
    retainMeshDomain: meshChanges !== undefined && !gpuInput.shadowViews,
  });
  // `render-subsurface-admission` admitted this view's diffusion lane in RenderQueue.
  const subsurface = consumeViewSubsurface(internals, cubeCapture, captureOnly, () =>
    subsurfaceAdmissionInput(
      internals,
      frameState,
      camera,
      renderables.length,
      shadowCasterProjection,
      manualSubsurface,
      captureOnly,
    ),
  );
  if (!subsurface.ok) {
    internals.errorRegistry.fire(subsurface.error);
    return { kind: 'rejected' as const };
  }
  const ssrAdmission = ssr.admission;
  frameState.ssrSpatialAdmission = ssrAdmission;
  frameState.compactSubsurfaceProfiles = subsurface.value?.compactProfiles;
  const { visibleSurface } = gpuInput;
  if (frameGpuDriven !== undefined) {
    const gpuShadowViews = gpuInput.shadowViews;
    const artifacts = gpuInput.artifacts;
    if (artifacts === undefined)
      throw new Error('GPU-driven preparation requires its material artifacts');
    materialBindingClasses = gpuInput.materialBindingClasses;
    acceptedMaterialArtifacts = artifacts.materialArtifacts;
    acceptedShadowMaterialArtifacts = artifacts.shadowMaterialArtifacts;
    if (
      !prepareGpuDrivenRecordingShadows(
        internals,
        gpuInput,
        frameGpuDriven,
        attempt,
        profilePhase,
        lights,
        graphShadowMapSize,
        frameState.graphGeneration,
        directionalPreparationLimit,
      )
    )
      return { kind: 'rejected' as const };
    if (frameGpuDriven.scene !== undefined) {
      const shadows = gpuLaneDirectShadowRows(
        attempt.preparedGpuDriven,
        gpuShadowViews,
        artifacts.batchExecutions,
        cubeCaptureWork.length,
        cubeCapture,
        directShadowInputs(frameGpuDriven.scene),
      );
      if (shadows?.derived === true) shadowGeometryFixed = false;
      directShadowValidated = shadows?.rows;
      directShadowMaterials = shadows?.materialRows;
    }
  }

  // Direct acceptance keeps main preparation/residency and Surface
  // page/frame/shared-time validation on the same submit hooks. Its CPU
  // shadows need no GPU shadow plan; the empty view list above retires any
  // prior GPU shadow state through the ordinary submission transaction.
  const { raster: rasterGpuDriven, selection: gpuSelection } = consumeViewGpuDrivenRaster(
    internals,
    gpuDriven,
    frameGpuDriven,
    attempt.preparedGpuDriven,
    captureViewsCastShadows(cubeCaptureWork.length, cubeCapture),
    shadowCasterProjection?.materialPrograms,
  );
  if (hasShadowViews && directShadowValidated === undefined) {
    if (nativeScene === undefined)
      directShadowValidated = shadowLodRows(
        prepareSources(sourceRenderables, shadowCasterProjection?.dispatch ?? transparentDispatch),
      );
    else {
      const shadows = validateDirectShadowRows(directShadowInputs(nativeScene));
      if (shadows.derived) shadowGeometryFixed = false;
      directMeshDomain = shadows.meshDomain;
      directShadowValidated = shadows.rows;
      directShadowMaterials = shadows.materialRows;
    }
  }
  // Only a fixed mesh lease can carry a directional atlas into another frame.
  // Dynamic caster rows still render; they have no atlas material reads to retain.
  let shadowAtlasMaterials: ReturnType<typeof directionalAtlasMaterialReads> | undefined;
  if (
    shadowGeometryFixed &&
    shadowCasterProjection !== undefined &&
    meshChanges !== undefined &&
    meshChanges.epoch === meshEpoch &&
    meshChanges.generation === meshGeneration
  ) {
    attempt.shadowMeshLease = shadowMeshReadsForQuery(
      frameState.directionalShadowCache,
      sourceScope,
      shadowCasterProjection,
      meshChanges,
      gpuInput.shadowViews ? undefined : directMeshDomain,
    );
    const shadowMeshReads = collectsShadowMeshReads(frameState, attempt.shadowMeshLease);
    // GPU shadow views consume queued physical bindings. Direct passes contribute
    // their resolved mesh rows below, including offscreen and capture casters.
    if (shadowMeshReads !== undefined && gpuInput.shadowViews) {
      gpuInput.artifacts?.batchExecutions.forEach((execution, binding) => {
        if (execution.shadow.route !== 'none')
          shadowMeshReads.reads.add(gpuInput.meshes.get(binding)?.changeToken);
      });
    }
    shadowAtlasMaterials = directionalAtlasMaterialReads(
      internals,
      sourceScope,
      directShadowValidated,
      fixedMaterials,
      gpuInput,
      shadowCasterProjection,
      shadowMeshReads,
      directShadowMaterials !== undefined,
    );
  }

  // Compilation and encoding both consume the projected view of this attempt.
  // `view-diffuse-gi` prepared this view's resolution and GI in RenderPrepare.
  const { resolution, renderExtent, gi } = consumeViewDiffuseGi(
    internals,
    frameState,
    world,
    sourceScope,
    camera,
  );
  frameState.probePlacementFrame = gi.probePlacement;
  // `view-points-lines` prepared this view's Points/Lines rows in RenderPrepare.
  const pointsLines = consumeViewPointsLines(internals);

  return {
    ...input,
    kind: 'prepared' as const,
    sourceScope,
    environmentSignature,
    fogSignature,
    environmentReady,
    temporalReset,
    rendererRecording,
    renderables,
    transparentDispatch,
    gpuDriven,
    pipelineState,
    cubeCaptureWork,
    captureGraph,
    graphShadowMapSize,
    terrainReceivers,
    captureOnly,
    attempt,
    camera,
    rasterGpuDriven,
    featurePlan,
    passPlan,
    volume,
    standard,
    ssrAdmission,
    renderExtent,
    analyticFogActive,
    cloudShadowProjection,
    subsurface,
    resolution,
    visibleSurface,
    gi,
    history,
    nativeScene,
    gpuSelection,
    gpuDrivenMeshes,
    prepareSources,
    prepareGeometry,
    drawPhases,
    manualDraws,
    foldBuckets,
    directShadowValidated,
    directShadowMaterials,
    materialBindingClasses,
    fixedMaterials,
    sourceRenderables,
    capsuleShadowDirectional,
    capsuleShadows,
    light,
    shadowGeometryFixed,
    shadowLodSelection,
    effectiveShadowMapSize,
    shadowAtlasMaterials,
    ssr,
    frameGpuDriven,
    acceptedShadowMaterialArtifacts,
    directionalPreparationLimit,
    pointsLines,
    effectiveSpotShadowMapSize,
    hasShadowViews,
    acceptedMaterialArtifacts,
    featureGraphCandidate,
    captureViewWork,
  };
}

export type PreparedFrameGraph = Extract<
  ReturnType<typeof prepareFrameGraphInputs>,
  { kind: 'prepared' }
>;

/** Stage this graph's temporal resources against its accepted history and fitted extent. */
/** Queue resolves temporal resources and writes their parameters before any encoder opens. */
export function resolveQueuedFrameTemporal(prepared: PreparedFrameGraph) {
  const { internals, camera } = prepared;
  const { targetW, targetH } = frameTargetExtent(
    internals,
    prepared.captureOnly,
    prepared.cubeCaptureWork[0]?.physical.descriptor,
  );
  const staged = viewTemporalStageOf(renderWorldFor(internals), internals.viewEntity);
  const display =
    prepared.rendererRecording && !prepared.captureOnly && prepared.cameras.length > 0;
  if (display && staged?.kind !== 'staged') return { kind: 'rejected' as const };
  const currentViewProjection =
    display && staged?.kind === 'staged'
      ? staged.currentViewProjection
      : computeViewProjectionMatrix(camera, mat4.create());
  const clock = frameClockSample(prepared.sourceScope, prepared.sampleTimeSeconds);
  const temporal = resolveFrameTemporal(
    internals,
    prepared.frameState,
    camera,
    prepared.cameras.length,
    targetW,
    targetH,
    prepared.renderExtent,
    prepared.visibleSurface !== undefined,
    clock,
    prepared.environmentSignature,
    prepared.fogSignature,
    prepared.environmentReady,
    prepared.temporalReset,
    currentViewProjection,
  );
  const temporalView = temporal.view;
  reprojectDiffuseGiHistory(
    prepared.gi,
    camera,
    temporalView,
    temporal.previous,
    temporal.continuousGeometry,
  );
  return { kind: 'resolved' as const, clock, temporal, temporalView, targetW, targetH };
}
export type QueuedFrameTemporalOutcome =
  | ReturnType<typeof resolveQueuedFrameTemporal>
  | { readonly kind: 'failed'; readonly cause: unknown };
type ResolvedFrameTemporal = Extract<QueuedFrameTemporalOutcome, { kind: 'resolved' }>;

/** Seal selected graph resources, upload its view, resolve bindings and prepare native pipelines. */
function standardClusterTextureExtentForGraph(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  display: InstalledFrameGraph | undefined,
): RenderFrameState['standardClusterTextureExtent'] {
  const environment = frameState.environmentFrame?.source;
  const atmosphere =
    !internals.device.caps.storageBuffer &&
    environment?.kind === 'atmosphere' &&
    !environment.atmosphere.backgroundOnly;
  if (display === undefined) return atmosphere ? { atmosphere: true } : undefined;
  const receiver = currentForwardShadowReceiver(frameState);
  if (receiver?.mode === 'screen' && receiver.ambientOcclusion)
    return { screen: { width: receiver.width, height: receiver.height } };
  // The uploader and the pass sample the same physical Cluster generation.
  if (display.displayPorts !== undefined) return display.displayPorts.clusterTextureExtent;
  const atlas = display.targets.getColorTargetDescriptor('forward-screen-data');
  const screen =
    atlas === undefined
      ? undefined
      : { width: atlas.size.width / 2, height: atlas.size.height / 2 };
  if (screen === undefined && !atmosphere) return undefined;
  return {
    ...(screen === undefined ? {} : { screen }),
    ...(atmosphere ? { atmosphere: true } : {}),
  };
}

function frameUsesVertexHeightFog(prepared: PreparedFrameGraph): boolean {
  const { frameState, analyticFog, standard, internals } = prepared;
  return (
    'identity' in frameState.activePipeline &&
    frameState.activePipeline.identity === standardPipeline.identity &&
    forwardVertexFogIsActive(
      analyticFog,
      frameState.environmentFrame,
      standard.prepared.renderPath,
      recordContext(internals).captureView !== undefined,
    )
  );
}

function viewportHitCaptureFields(
  hits: RenderSystemInternals['viewportHits'],
  camera: CameraSnapshot,
  recordCamera: CameraSnapshot,
  captureOnly: boolean,
  hasDisplayMapping: boolean,
  renderableCount: number,
): Pick<_InternalRenderPipelineContext, 'viewportHit'> {
  if (!hits?.collecting || captureOnly || camera.target !== undefined || !hasDisplayMapping)
    return {};
  const collectingDraws = hits.collectingDraws;
  return collectingDraws || renderableCount > 0
    ? { viewportHit: createViewportHitCapture(recordCamera, !collectingDraws) }
    : {};
}

export function usesUe5Atmosphere(
  frame: RenderFrameState,
  defaultProfile: RenderSystemInternals['standardProfile'],
  captureOnly: boolean,
): boolean {
  const profile = frame.cameraStandardProfile ?? defaultProfile;
  const source = frame.environmentFrame?.source;
  return (
    !captureOnly &&
    profile?.renderPath === 'forward' &&
    profile.atmosphereLutModel === 'ue5-desktop' &&
    source?.kind === 'atmosphere' &&
    !source.atmosphere.backgroundOnly
  );
}

function resolveDirectOutputFrame(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  camera: CameraSnapshot,
  captureOnly: boolean,
) {
  const activeProfile = frameState.cameraStandardProfile ?? internals.standardProfile;
  if (captureOnly || !forwardDirectOutputActive(activeProfile)) {
    return { control: undefined, clear: camera.clearColor };
  }
  const control = directOutputViewControl(
    camera,
    recordContext(internals).outputColorSpace?.report.effective,
  );
  return { control, clear: encodeDirectOutputColor(camera.clearColor, control) };
}

function surfaceFrameTimeSeconds(
  internals: RenderSystemInternals,
  sourceScope: RenderResourceScope,
  sampleElapsedSeconds: number | undefined,
): number | undefined {
  if (internals.standardProfile?.surfaceFrameTimeClock !== 'world-elapsed') {
    return sampleElapsedSeconds;
  }
  try {
    const elapsed = renderTime(sourceScope).elapsed;
    return Number.isFinite(elapsed) ? elapsed : 0;
  } catch {
    return 0;
  }
}

function prepareViewCommands(
  prepared: PreparedFrameGraph,
  display: InstalledFrameGraph | undefined,
  queued: ResolvedFrameTemporal,
  captureRecording: CaptureRecording | undefined,
) {
  const {
    internals,
    frameState,
    pipelineState,
    camera,
    lights,
    standard,
    profilePhase,
    volume,
    captureOnly,
    world,
    sourceScope,
    attempt,
    rasterGpuDriven,
    nativeScene,
    shadowCasterProjection,
    fixedMaterials,
    effectiveShadowMapSize,
    hasShadowViews,
  } = prepared;
  frameState.standardClusterTextureExtent = standardClusterTextureExtentForGraph(
    internals,
    frameState,
    display,
  );
  if (
    !uploadAcceptedStandardLighting(
      internals,
      frameState,
      display,
      pipelineState,
      camera,
      standard,
      profilePhase,
      volume.spotLightProjector?.lightSlotIndex,
      attempt,
    )
  ) {
    return { kind: 'rejected' as const };
  }

  // Acquiring a canvas texture can replace its displayed picture even when
  // no raster work follows. Preparation needs only the target extent; keep
  // the surface untouched until the scene's native pipelines are ready.
  const target: { current: ReturnType<typeof acquireSwapChainTarget> | undefined } = {
    current: undefined,
  };
  const { clock, temporal, temporalView, targetW, targetH } = queued;
  const submittedBarrelMapping =
    display === undefined
      ? undefined
      : resolveSubmittedBarrelMapping(
          frameState,
          display.hasBarrelDistortionPass,
          camera,
          targetW,
          targetH,
        );

  const volumeHistory = prepareVolumetricFogHistory(prepared, queued, display, captureRecording);
  if (volumeHistory === false) return { kind: 'rejected' as const };
  const activeVolumetricFogContext = volumeHistory?.context;
  const { control: directOutputControl, clear } = resolveDirectOutputFrame(
    internals,
    frameState,
    camera,
    captureOnly,
  );
  const { tonemapActive, skyboxActive } = resolveSkyboxActive(
    internals,
    frameState,
    temporal.recordCamera,
    prepared.skybox,
    world,
  );
  const msaaActive =
    isMultisampleAntialias(camera.antialias) && internals.device.caps.backendKind !== 'wgpu-webgl2';
  const gpuOwnsShadowGeometry = gpuOwnsShadowGeometryFor(
    prepared.rendererRecording,
    attempt,
    prepared.cubeCapture,
    display,
    rasterGpuDriven,
  );
  const capture = capturePresentation(
    captureOnly ? prepared.cubeCaptureWork : prepared.captureViewWork,
  );
  if (capture) attempt.captureAdmits = capture.admits;
  const sceneWork = (() =>
    nativeScene === undefined || shadowCasterProjection === undefined
      ? undefined
      : prepareScenePasses(
          frameScenePassRequests(captureRecording, display, attempt.captureBatch),
          {
            scene: nativeScene,
            currentTransparency: prepared.passPlan.transparent.topology,
            currentTransmissionDemand: prepared.passPlan.transmission.demand,
            retainMaterialBindings: canRetainMaterialBindings(prepared.materialBindingClasses),
            materials: shadowCasterProjection.content.materials,
            gpu: prepared.gpuSelection,
            meshes: prepared.gpuDrivenMeshes,
            sourceScope,
            prepareUnbatched: prepared.prepareSources,
            viewDraws: shadowCasterProjection.content.viewDraws ?? [],
            prepareGeometry: prepared.prepareGeometry,
            fold: (dispatch, read, materials) =>
              computeFoldBuckets(world, frameState, dispatch, read, materials),
            lod: selectGpuLodLane(internals.device.caps),
            world,
            camera,
            boundsOf: shadowCasterProjection.worldBoundsOf,
            captureVisibility: capture?.observe,
            cameraVisible: prepared.gpuDriven?.cameraVisible,
            cameraAdmission: prepared.gpuDriven?.cameraAdmission,
            meshResidency: internals.gpuStore.meshChanges,
            phases: prepared.drawPhases,
          },
        ))();
  const sceneDispatch = sceneWork?.dispatch ?? prepared.transparentDispatch;
  const dispatchPlan = runRecordProfilePhase(profilePhase, 'record/dispatch-plan', () =>
    buildDispatchPlan(
      internals,
      sceneWork?.rows ?? prepared.manualDraws,
      sceneDispatch,
      sceneWork?.buckets ?? prepared.foldBuckets,
      prepared.directShadowValidated ?? [],
      prepared.materialBindingClasses,
      gpuOwnsShadowGeometry,
      { bindings: rasterGpuDriven?.materialBindings ?? [], sourceScope, frame: fixedMaterials },
      shadowCasterProjection?.meshDraws,
      // The phase proves immutable source rows only for native-owned relations.
      sceneWork?.materialRows !== undefined,
      sceneWork === undefined
        ? undefined
        : {
            owner: prepared.drawPhases.materialBindings,
            renderables: sceneWork.rows,
            rows: sceneWork.materialRows,
            shadow: prepared.directShadowMaterials,
          },
      sceneWork,
    ),
  );
  const {
    validatedOrdered,
    shadowValidatedOrdered,
    materialSlotIndices,
    materialSlots,
    materialSlotCount,
  } = dispatchPlan;
  for (const prepare of display?.scenePipelinePreparations ?? [])
    prepare.prepareSource?.({ frameState, runtime: internals, validatedOrdered });
  const waterMaterialDrawClosure = finalizeWaterMaterialAdmissionDraws(
    validatedOrdered,
    sceneWork === undefined ? undefined : nativeScene?.drawSnapshotAt,
    shadowCasterProjection?.content.viewDraws?.length ?? 0,
  );
  const scenePassWork = sceneWork?.finish(dispatchPlan);
  const pipelinePreparationEntries = prepared.prepareSources(
    pipelinePreparationSources(nativeScene, prepared.sourceRenderables),
  );
  cleanPerFrameCaches(
    internals,
    frameState,
    cacheRows([validatedOrdered, shadowValidatedOrdered, pipelinePreparationEntries]),
    undefined,
    retainedFoldInstanceKeys(dispatchPlan.foldDispatchPlan, validatedOrdered),
  );

  const capsuleShadowLight = capsuleShadowLightFor(
    prepared.capsuleShadowDirectional,
    lights,
    prepared.sourceRenderables,
  );
  frameState.capsuleShadowSubmission = undefined;
  frameState.hwrtDirectionalShadowActive = false;
  const splitLdrSprite = computeSplitLdrSprite(validatedOrdered, tonemapActive, sceneDispatch);
  const meshRows = validatedOrdered.length + shadowValidatedOrdered.length > 0;
  const vertexHeightFog = frameUsesVertexHeightFog(prepared);
  const forwardReceiver = currentForwardShadowReceiver(frameState);
  if (
    frameNeedsViewUploads(
      frameState,
      meshRows,
      rasterGpuDriven,
      materialSlotCount,
      skyboxActive,
      activeVolumetricFogContext,
      volume.prepared,
    )
  ) {
    runRecordProfilePhase(profilePhase, 'record/uploads', () => {
      writeViewUbo(
        internals.device.queue,
        pipelineState.viewUniformBuffer,
        camera,
        prepared.light,
        lights,
        frameState.spotShadowSnapshots,
        temporalView,
        volume.spotLightProjector?.spotIndex,
        prepared.cloudShadowProjection,
        vertexHeightFog && prepared.analyticFog !== undefined
          ? { ...prepared.analyticFog, vertexHeight: true }
          : prepared.analyticFog,
        frameState.environmentFrame?.source.kind === 'atmosphere'
          ? frameState.environmentFrame.source.atmosphere
          : undefined,
        recordContext(internals).captureView !== undefined,
        surfaceFrameTimeSeconds(internals, sourceScope, clock.elapsedSeconds),
        {
          width: captureOnly ? targetW : (prepared.renderExtent?.internalWidth ?? targetW),
          height: captureOnly ? targetH : (prepared.renderExtent?.internalHeight ?? targetH),
          outputWidth: targetW,
          outputHeight: targetH,
        },
        internals.standardProfile?.quality?.ssr,
        captureOnly ? 0 : standard.prepared.deferredChannelProjection,
        frameState.compactSubsurfaceProfiles,
        indirectSpecularMode(
          frameState.cameraStandardProfile ?? internals.standardProfile,
          camera.screenSpaceReflection !== undefined,
        ),
        (frameState.cameraStandardProfile ?? internals.standardProfile)?.atmosphere,
        forwardReceiver?.mode === 'screen' && forwardReceiver.directional !== false,
        admitsInlineSsr(prepared.ssrAdmission),
        !captureOnly &&
          temporalView.resetReason === undefined &&
          frameState.activeTemporalGpuState?.valid === true &&
          frameState.activeTemporalGpuState.width === targetW &&
          frameState.activeTemporalGpuState.height === targetH,
        usesUe5Atmosphere(frameState, internals.standardProfile, captureOnly),
        temporal.currentUnjitteredViewProjection,
        directOutputControl,
      );
      writeShadowCasterUniforms(
        internals.device.queue,
        pipelineState.shadowCasterCascadeBuffer,
        lights,
      );
    });
  }

  if (!sealPreparedResourceReads(internals, attempt)) return { kind: 'rejected' as const };
  const shadowMeshInput = currentShadowMeshInput(
    prepared.shadowGeometryFixed,
    attempt.shadowMeshLease,
  );
  const shadowLodToken = prepared.shadowLodSelection?.token;
  const directionalShadowCache = runRecordProfilePhase(
    profilePhase,
    'record/scene-state/directional-shadow-cache',
    () =>
      prepareDirectionalShadowCache(
        frameState,
        sourceScope,
        prepared.renderReadLease,
        lights,
        effectiveShadowMapSize,
        shadowMeshInput,
        shadowCasterProjection,
        prepared.shadowAtlasMaterials,
        shadowLodToken,
      ),
  );
  frameState.directionalShadowCacheRecorded = false;
  const { shadowPublication, cascadeCadence } = prepareCascadeStagger(
    frameState,
    lights,
    sourceScope,
    shadowCasterProjection,
    rasterGpuDriven,
    directionalShadowCache,
  );
  const encoder = frameEncoder(renderWorldFor(internals));
  const { viewBindGroup, meshBindGroup, clusterViewReady, hdrpClusterMembershipBindGroup } =
    runRecordProfilePhase(profilePhase, 'record/bind-groups', () =>
      buildPerFrameBindGroups(
        internals,
        frameState,
        pipelineState,
        meshRows || rasterGpuDriven !== undefined,
        prepared.bindGroupCounts,
        undefined,
        true,
        standard,
      ),
    );
  const planarCapture = prepared.cubeCapture?.state.planar?.current();
  writePlanarReflectionUniform(internals, pipelineState, planarCapture);
  const framePostProcessParams = buildFramePostProcessParams(
    internals,
    frameState,
    camera,
    prepared.postProcessParams,
    temporal.motionBlurDemand,
    temporal.deltaSeconds,
    temporalView,
    targetH,
    submittedBarrelMapping,
    viewFeaturesOf(frameState).fullscreenEffects,
    display?.displayPorts?.standardPost?.nativeGrade === true,
    prepared.light,
    temporal.currentUnjitteredViewProjection,
  );
  if (attempt.preparedGpuDriven !== undefined)
    frameState.surfaceSubmissionObservation?.setResourceGeneration(
      attempt.preparedGpuDriven.standardPbrFrameResources.resourceGeneration,
    );
  const publishShadowRows =
    shadowValidatedOrdered.length > 0 ||
    gpuOwnsShadowGeometry ||
    prepared.directShadowValidated !== undefined;
  const shadowDispatch = shadowCasterProjection?.dispatch;
  const passCtx = ((): _InternalRenderPipelineContext => ({
    currentTransparency: prepared.passPlan.transparent.topology,
    currentTransmissionDemand: prepared.passPlan.transmission.demand,
    currentMaterialDepthDemand: prepared.passPlan.materialSceneDepth === true,
    ...viewportHitCaptureFields(
      internals.viewportHits,
      camera,
      temporal.recordCamera,
      captureOnly,
      submittedBarrelMapping !== undefined,
      validatedOrdered.length,
    ),
    // A fixed first field avoids growing this frame's object storage.
    pipelinePreparationEntries,
    ...scenePassInputs(scenePassWork, prepared.visibleSurface, prepared.gi.probePlacement),
    bakedField: prepared.gi.bakedField,
    mainPassMaterialSelection: createMainPassMaterialSelectionOwner({
      dispatch: sceneDispatch,
      validatedOrdered,
      materialSlotIndices,
      materialSlots,
      ...(publishShadowRows ? { shadowValidatedOrdered } : {}),
      ...(shadowDispatch === undefined ? {} : { shadowDispatch }),
    }),
    resourceScopes: sourceScope,
    assets: internals.assets,
    world,
    store: internals.gpuStore,
    pipelineState,
    bloomResources: pipelineState.perPassResources.getBloomResources?.() ?? null,
    runtime: internals,
    encoder,
    outputTarget: () => requireFrameTarget(target.current),
    clear,
    targetW,
    targetH,
    ...(prepared.renderExtent === undefined ? {} : { extent: prepared.renderExtent }),
    camera: temporal.recordCamera,
    ...(forwardReceiver?.mode === 'screen' ? { forwardShadowCascades: lights.cascades } : {}),
    tonemapActive,
    geometryDepthKey: null,
    validatedOrdered,
    viewBindGroup,
    meshBindGroup,
    frameState,
    dispatchCounts: prepared.dispatchCounts,
    bindGroupCounts: prepared.bindGroupCounts,
    skylight: prepared.skylight,
    skylightCount: prepared.skylightCount,
    skyboxActive,
    skybox: prepared.skybox,
    splitLdrSprite,
    viewFog: viewFogIsActive(prepared.analyticFog, frameState.environmentFrame),
    vertexHeightFog,
    viewShadows: forwardViewShadowReception(
      internals,
      frameState,
      lights,
      standard.prepared.renderPath,
      prepared.light.contactShadowLength > 0,
      prepared.cloudShadowProjection !== undefined,
      capsuleShadowLight !== undefined,
    ),
    msaaActive,
    postProcessParams: framePostProcessParams,
    ...shaderSourcePassContext(internals),
    ...volumetricFogPassContext(
      camera,
      activeVolumetricFogContext,
      volume.graphFog,
      temporal.currentUnjitteredViewProjection,
    ),
    ...(volume.spotLightProjector === undefined
      ? {}
      : { spotLightProjector: volume.spotLightProjector }),
    dispatch: sceneDispatch,
    clusterViewReady,
    hdrpClusterMembershipBindGroup,
    standardLighting: standard,
    directionalShadowSimple: directionalShadowSimple(lights),
    leanLighting: leanLightingFrame(
      lights,
      frameState.environmentFrame?.source.kind,
      prepared.cloudShadowProjection,
    ),
    standardLightingSpecialization: latchForwardLightingSpecialization(
      frameState,
      lights,
      leanLightingFrame(
        lights,
        frameState.environmentFrame?.source.kind,
        prepared.cloudShadowProjection,
      ),
      pbrShaderFloat16Active(
        frameState.cameraStandardProfile ?? internals.standardProfile,
        internals.device,
      ),
    ),
    reflectionFallbackDemand: prepared.ssr.reflectionFallbackDemand,
    foldDispatchPlan: dispatchPlan.foldDispatchPlan,
    materialSlotIndices,
    materialSlots,
    materialBindings: dispatchPlan.materialBindings,
    materialBindingSlots: dispatchPlan.materialBindingSlots,
    materialSlotCount,
    ...gpuDrivenPassContext(
      frameState,
      prepared.frameGpuDriven,
      attempt.preparedGpuDriven,
      rasterGpuDriven,
      prepared.gpuSelection,
      prepared.acceptedShadowMaterialArtifacts,
    ),
    shadowViewPlanesByView: shadowViewPlanesByView(
      lights.shadowViews,
      prepared.directionalPreparationLimit,
    ),
    materialFrame: fixedMaterials,
    waterMaterialRecordCache: {
      validatedOrdered,
      frameGeneration: internals.rendererFrameNumber ?? 0,
      drawClosure: waterMaterialDrawClosure,
      passes: scenePassWork,
      waterByPass: scenePassWaterDraws(scenePassWork, waterMaterialDrawClosure),
      candidate: undefined,
    },
    ...(prepared.rendererRecording && hasShadowViews && publishShadowRows
      ? {
          shadowPipelineSelectionOwner: createShadowPipelineSelectionOwner({
            runtime: internals,
            pipelineState,
            world,
            resourceScopes: world,
            materialFrame: fixedMaterials,
          }),
        }
      : {}),
    ...capturePassContext(prepared.cubeCapture, planarCapture),
    probeFilterWork: (recordContext(internals).captureView?.state ?? prepared.cubeCapture?.state)
      ?.reflectionProbes,
    pointsLines: prepared.pointsLines,
    materialBgAssemblyCache: frameState.materialBgAssemblyCache,
    ...(prepared.onRenderableDraw === undefined
      ? {}
      : { onRenderableDraw: prepared.onRenderableDraw }),
    shadowUpdatePolicy: createShadowUpdatePolicy(
      lights,
      sourceScope,
      effectiveShadowMapSize,
      prepared.effectiveSpotShadowMapSize,
      () => frameState.pointShadowAtlas?.getTexture() ?? undefined,
    ),
    directionalShadowCacheMiss: directionalShadowCache.miss,
    directionalDepthSize: effectiveShadowMapSize ?? 0,
    directionalDepthViews: lights.cascades?.cascadeCount ?? 0,
    capsuleShadowDirectional: prepared.capsuleShadowDirectional,
    ...shadowPassContext(
      shadowCasterProjection,
      cascadeCadence,
      capsuleShadowLight,
      publishShadowRows,
      shadowValidatedOrdered,
      validatedOrdered.length,
    ),
    ...(profilePhase !== undefined ? { profilePhase } : {}),
  }))();
  prepareFramePipelines(
    frameState,
    display,
    passCtx,
    hasShadowViews,
    prepared.rendererRecording,
    prepared.acceptedMaterialArtifacts,
    fixedMaterials,
  );
  return {
    kind: 'sealed' as const,
    target,
    passCtx,
    clock,
    meshRows,
    encoder,
    activeVolumetricFogContext,
    shadowPublication,
    shadowMeshInput,
    shadowLodToken,
    submittedBarrelMapping,
    cascadeCadence,
    directionalShadowCache,
    volumeHistory,
  };
}

type PreparedViewCommands = Extract<ReturnType<typeof prepareViewCommands>, { kind: 'sealed' }>;

/** Plan the passes from the exact inputs already admitted by this record attempt. */
export function compilePreparedViewGraph(prepared: PreparedFrameGraph): ViewGraphCompileOutcome {
  const { internals, frameState, passPlan, volume } = prepared;
  return compileViewGraph({
    internals,
    frameState,
    pipelineState: prepared.pipelineState,
    camera: prepared.camera,
    lights: prepared.lights,
    surface: recordContext(internals).canvas,
    shadowMapSize: prepared.graphShadowMapSize,
    gpuDriven: prepared.rasterGpuDriven,
    currentGpuCamera:
      prepared.gpuDriven !== undefined && prepared.gpuDriven.geometryLane !== 'direct',
    featurePlan: prepared.featurePlan,
    cubeCaptureState: recordContext(internals).captureView?.state ?? prepared.cubeCapture?.state,
    clearOnly: prepared.cameras.length === 0,
    passPlan,
    unfoggedOpaque:
      internals.viewEntity === undefined
        ? prepared.fixedMaterials.hasUnfoggedOpaque
        : passPlan.unfoggedOpaque,
    deferredDiffuseTransmission:
      internals.viewEntity === undefined
        ? prepared.fixedMaterials.hasDeferredDiffuseTransmission
        : passPlan.deferredDiffuseTransmission === true,
    capsuleShadows: prepared.capsuleShadows,
    volumetricFog: volume.graphFog,
    volumeTopologyCandidate: volume.topologyCandidate,
    standardLighting: prepared.standard,
    ssr: prepared.ssrAdmission,
    renderExtent: prepared.renderExtent,
    analyticFog: prepared.analyticFogActive,
    cloudShadowLayout: prepared.cloudShadowProjection?.spatialLayout,
    terrainReceivers: prepared.terrainReceivers,
    subsurface: prepared.subsurface.value,
    rendererRecording: prepared.rendererRecording,
    shadowDepthLayers: ensureShadowDepthLayers(frameState, internals.device),
  });
}

export type ViewGraphSealOutcome =
  | { readonly kind: 'pending' }
  | {
      readonly kind: 'sealed';
      readonly configurationRevision?: number | undefined;
      readonly display: InstalledFrameGraph | undefined;
      readonly value: PreparedViewCommands;
    }
  | {
      readonly kind: 'rejected';
      readonly code:
        | 'capture-compile'
        | 'view-compile'
        | 'graph-unavailable'
        | 'extent-mismatch'
        | 'resource-seal';
    }
  | {
      readonly kind: 'failed';
      readonly error: RendererOperationError<'graph-build-failed'> | ProjectedDecalInvalidError;
    };

function prepareViewCommandOutcome(
  prepared: PreparedFrameGraph,
  display: InstalledFrameGraph | undefined,
  temporal: QueuedFrameTemporalOutcome | undefined,
  configurationRevision: number | undefined,
  captureRecording?: CaptureRecording,
): ViewGraphSealOutcome {
  if (temporal === undefined || temporal.kind === 'failed')
    return {
      kind: 'failed',
      error: new RendererOperationError('graph-build-failed', {
        operation: 'draw',
        cause: {
          code: 'temporal-resolve-unavailable',
          expected:
            'render-temporal-resolve produces the current view temporal resources in RenderQueue',
          hint: 'keep the temporal resolve system registered and retry after preparation',
          detail: temporal?.cause,
        },
      }),
    };
  if (temporal.kind === 'rejected') return { kind: 'rejected', code: 'resource-seal' };
  const sealed = prepareViewCommands(prepared, display, temporal, captureRecording);
  if (sealed.kind === 'rejected') return { kind: 'rejected', code: 'resource-seal' };
  return { kind: 'sealed', display, value: sealed, configurationRevision };
}

function captureBatchForRecording(batch: CaptureGraphBatch): CaptureGraphBatch | undefined {
  return batch.cube.length !== 0 || batch.probes.length !== 0 || batch.planar !== undefined
    ? batch
    : undefined;
}

/** Admit current ordered display work directly from its physical binding. */
export function prepareOrderedDisplayRecording(
  prepared: PreparedFrameGraph,
  ordered: OrderedDisplayOutcome,
  temporal: QueuedFrameTemporalOutcome | undefined,
  captures?: CaptureGraphBatch,
): ViewGraphSealOutcome {
  const { internals, frameState, profilePhase, attempt } = prepared;
  if (captures !== undefined) attempt.captureBatch = captureBatchForRecording(captures);
  const binding = runRecordProfilePhase(profilePhase, 'record/render-graph', () =>
    adoptOrderedDisplay(internals, frameState, ordered),
  );
  return prepareViewCommandOutcome(prepared, binding, temporal, ordered.configurationRevision);
}

/** Consume compiler products, adopt the selected graph and seal its actual resource domain. */
export function sealCompiledViewGraph(
  prepared: PreparedFrameGraph,
  compiled: Exclude<ViewGraphCompileOutcome, OrderedDisplayOutcome> | undefined,
  captures: CaptureGraphOutcome,
  temporal: QueuedFrameTemporalOutcome | undefined,
): ViewGraphSealOutcome {
  const { internals, frameState, attempt, captureOnly, profilePhase, resolution, renderExtent } =
    prepared;
  if (!captures.ok) {
    internals.errorRegistry.fire(captures.error);
    return { kind: 'rejected', code: 'capture-compile' };
  }
  attempt.captureBatch = captureBatchForRecording(captures.value);
  if (!captureOnly && compiled === undefined) return { kind: 'rejected', code: 'view-compile' };
  const display =
    compiled === undefined
      ? undefined
      : (runRecordProfilePhase(profilePhase, 'record/render-graph', () =>
          adoptViewGraph(internals, frameState, compiled),
        ) ?? undefined);
  const graph = compiled === undefined ? captures.value.cube[0]?.recording : display?.graph;
  if (graph === undefined) {
    if (compiled?.kind === 'rejected' && compiled.code === 'post-chain-pending') {
      markPipelinePreparationPending(frameState, { code: 'pipeline-preparation' });
      return { kind: 'pending' };
    }
    return { kind: 'rejected', code: 'graph-unavailable' };
  }
  if (retainedGraphExtentMismatch(frameState, resolution.submittedExtent, renderExtent))
    return { kind: 'rejected', code: 'extent-mismatch' };
  // A retained graph draws the last admitted request. Accepted plans capture the
  // request at compile, even if it uses the same physical graph as the preceding scene.
  const configurationRevision =
    compiled?.kind === 'retained'
      ? display?.configurationRevision
      : compiled?.kind === 'compiled' ||
          compiled?.kind === 'promoted' ||
          compiled?.kind === 'reused'
        ? compiled.effects.configurationRevision
        : undefined;
  return prepareViewCommandOutcome(
    prepared,
    display,
    temporal,
    configurationRevision,
    display === undefined ? graph : undefined,
  );
}

export type FrameCaptureEncodeOutcome =
  | { readonly kind: 'ready' }
  | { readonly kind: 'pending' }
  | { readonly kind: 'rejected' };

const FRAME_CAPTURE_READY: FrameCaptureEncodeOutcome = Object.freeze({ kind: 'ready' });

export function encodePreparedFrameCaptures(
  prepared: PreparedFrameGraph,
  sealed: PreparedViewCommands,
): FrameCaptureEncodeOutcome {
  const { frameState, attempt } = prepared;
  const batch = attempt.captureBatch;
  // Forward display and probe-capture PSO requests are independent of shadow/capture
  // completion. Start them together on WebGPU while normal encoding retains readiness.
  if (!prepared.captureOnly && prepared.internals.device.caps.backendKind === 'webgpu') {
    const hasCaptureWork =
      batch !== undefined &&
      (batch.cube.length !== 0 || batch.probes.length !== 0 || batch.planar !== undefined);
    if (hasCaptureWork || frameState.pipelinePreparationPending) {
      for (const prepare of frameState.compiledFrameGraph?.scenePipelinePreparations ?? [])
        prepare.prepareVisible?.(sealed.passCtx);
    }
    if (frameState.pipelinePreparationPending && batch !== undefined && batch.probes.length !== 0)
      requestProbeCapturePipelines(sealed.passCtx, batch.probes);
  }
  if (frameState.pipelinePreparationPending) return { kind: 'pending' };
  if (batch === undefined) return FRAME_CAPTURE_READY;

  const { internals, volume, cloudShadowProjection, light, bindGroupCounts } = prepared;
  const { passCtx, clock, meshRows } = sealed;
  const { cube, probes, planar } = batch;
  const captureExec: CaptureExecutionInput = {
    internals,
    frameState,
    passCtx,
    light,
    projectorSpotIndex: volume.spotLightProjector?.spotIndex,
    cloudShadowProjection,
    elapsedSeconds: surfaceFrameTimeSeconds(internals, prepared.sourceScope, clock.elapsedSeconds),
    hasValidated: meshRows,
    bindGroupCounts,
    lightTextureResamples: attempt.lightTextureResamples,
  };
  markCaptureGraphsEncoded(internals);
  try {
    executeCaptureFrames(captureExec, captureGraphFrames({ cube, probes }));
  } catch (cause) {
    markCaptureGraphsIncomplete(internals);
    throw cause;
  }
  passCtx.planarReflectionCapture =
    planar === undefined ? undefined : planarCaptureRecorder(captureExec, planar);

  return frameState.pipelinePreparationPending ? { kind: 'pending' } : FRAME_CAPTURE_READY;
}

export type PreparedViewEncoding =
  | { readonly kind: 'capture'; readonly work: import('../assembly/frame-recording').RecordedView }
  | {
      readonly kind: 'display';
      readonly encoded: import('./typed-frame-graph').EncodedFrameGraph;
      readonly fallbackReadbackRequest: ReflectionFallbackReadbackRequest | undefined;
      readonly sampleResolution: boolean;
      readonly frameTiming: GpuTimingCapture | undefined;
    };
export type ViewFrameEncodeOutcome =
  | { readonly kind: 'encoded'; readonly value: PreparedViewEncoding }
  | { readonly kind: 'pending' }
  | { readonly kind: 'rejected' }
  | { readonly kind: 'failed'; readonly cause: unknown };

/** Encode the current sealed view graph; physical submission belongs to the frame. */
export function encodePreparedViewGraph(
  prepared: PreparedFrameGraph,
  seal: Extract<ViewGraphSealOutcome, { kind: 'sealed' }>,
): ViewFrameEncodeOutcome {
  const { display } = seal;
  const captureOnly = display === undefined;
  const sealed = seal.value;
  const { internals, frameState, attempt, profilePhase, timingCapture } = prepared;
  const { target, passCtx, encoder, activeVolumetricFogContext } = sealed;
  if (frameState.pipelinePreparationPending) return { kind: 'pending' };
  if (
    display !== undefined &&
    (frameState.compiledFrameGraph !== display ||
      !viewGraphDeviceIsCurrent(display, recordContext(internals).deviceScope))
  ) {
    internals.errorRegistry.fire(
      new RendererOperationError('frame-submit-rejected', {
        operation: 'draw',
        stage: 'submit',
        accepted: false,
      }),
    );
    return { kind: 'rejected' };
  }
  target.current = runRecordProfilePhase(profilePhase, 'record/swapchain', () => {
    if (!captureOnly && prepared.captureViewWork.length === 0)
      return acquireSwapChainTarget(internals, prepared.pipelineState);
    const capture = (captureOnly ? prepared.cubeCaptureWork : prepared.captureViewWork)[0];
    return capture === undefined
      ? null
      : {
          texture: capture.physical.texture,
          view: capture.physical.view,
          targetW: capture.physical.descriptor.width,
          targetH: capture.physical.descriptor.height,
        };
  });
  if (target.current === null) return { kind: 'rejected' };

  if (captureOnly)
    return {
      kind: 'encoded',
      value: {
        kind: 'capture',
        work: encodeCaptureOnlyFrame(internals, attempt, encoder, prepared.nativeScene),
      },
    };
  const fallbackReadbackRequest =
    internals.captureReflectionFallbackReadback === true
      ? createReflectionFallbackReadbackRequest(internals, frameState)
      : undefined;
  if (fallbackReadbackRequest !== undefined)
    frameState.reflectionFallbackReadback = fallbackReadbackRequest;
  attempt.volumeSubmissionAttempted =
    prepared.volume.topologyCandidate || activeVolumetricFogContext !== undefined;
  stageGpuDrivenCommit(
    frameState,
    attempt,
    prepared.rendererRecording && standardViewRecording(frameState.activePipeline)
      ? frameState.graphGeneration
      : undefined,
  );
  for (const pending of attempt.lightTextureResamples) {
    const encoded = pending.work.execute(encoder, recordContext(internals).framePassNames);
    if (!encoded.ok) {
      internals.errorRegistry.fire(encoded.error);
      return { kind: 'rejected' };
    }
  }
  const frameHooks = frameSubmissionHooks(
    internals,
    frameState,
    attempt,
    prepared.gi,
    sealed.shadowPublication,
    prepared.nativeScene,
    sealed.shadowMeshInput,
    sealed.shadowLodToken,
  );
  const sampleResolution = prepared.resolution.needsSample;
  attempt.resolutionTiming = allocateResolutionTiming(internals, sampleResolution, timingCapture);
  const frameTiming = timingCapture ?? attempt.resolutionTiming;
  if (internals.shadowWorkload === true && internals.observationFrameId !== undefined) {
    prepared.rasterGpuDriven?.shadowViewPool?._setTelemetrySubmit({
      frameId: internals.observationFrameId,
      deviceGeneration: recordContext(internals).deviceScope.generation,
      graphGeneration: frameState.graphGeneration,
    });
  }
  frameState.shadowRaster.begin(internals.shadowWorkload === true, internals.observationFrameId);
  const encoded = runRecordProfilePhase(profilePhase, 'record/graph-execute', () =>
    recordCompiledFrameGraph(
      internals,
      frameState,
      display,
      passCtx,
      encoder,
      undefined,
      frameHooks,
      (done) => {
        attempt.completion = done;
        frameState.surfaceSubmissionObservation?.submit(done, frameState.graphGeneration);
        observeReflectionFallbackReadback(
          internals,
          attempt,
          fallbackReadbackRequest,
          prepared.cubeCapture,
          done,
        );
      },
      frameTiming,
    ),
  );
  if (encoded.kind === 'rejected') {
    if (fallbackReadbackRequest !== undefined)
      internals.device.destroyBuffer(fallbackReadbackRequest.buffer);
    return { kind: 'rejected' };
  }

  return {
    kind: 'encoded',
    value: {
      kind: 'display',
      encoded: encoded.value,
      fallbackReadbackRequest,
      sampleResolution,
      frameTiming,
    },
  };
}

/** Stage only the products of work accepted by the one frame submission. */
export function settlePreparedViewGraph(
  prepared: PreparedFrameGraph,
  seal: Extract<ViewGraphSealOutcome, { kind: 'sealed' }>,
  encoding: PreparedViewEncoding,
  result: import('../assembly/renderer-frame-transaction').RendererFrameStageResult<void>,
): boolean {
  const { internals, attempt } = prepared;
  if (encoding.kind === 'capture')
    return settleCaptureOnlyFrame(internals, prepared.frameState, attempt, result);
  const { fallbackReadbackRequest, sampleResolution, frameTiming } = encoding;
  const displayRecording = seal.display;
  if (displayRecording === undefined)
    throw new Error('Display submission requires its selected display recording');
  const sealed = seal.value;
  const { frameState, lights, renderExtent, gpuSelection, renderables } = prepared;
  const { submittedBarrelMapping } = sealed;

  attempt.submitted = settleEncodedFrameGraph(encoding.encoded, result);
  if (!attempt.submitted) {
    if (fallbackReadbackRequest !== undefined)
      internals.device.destroyBuffer(fallbackReadbackRequest.buffer);
    return false;
  }
  // Queue acceptance alone commits no history: a Feature scene input that was
  // not ready leaves the frame unaccepted (the RenderSubmission authority).
  // Queue submission is a fact; only RenderCommit promotes the display's history.
  const display: DisplaySubmission = {
    frame: renderSubmission(renderWorldFor(internals)).frame,
    attempt,
    resolution: prepared.resolution,
    extent: renderExtent,
    rasterRows: prepared.gpuDriven?.visibleRasterRows,
    renderableCount: renderables.length,
    sampleResolution,
    timing: frameTiming,
    barrelMapping: submittedBarrelMapping,
  };
  stageDisplaySubmission(internals, frameState, display);
  const viewportHits = internals.viewportHits;
  if (
    viewportHits?.collecting &&
    submittedBarrelMapping !== undefined &&
    prepared.camera.target === undefined
  ) {
    viewportHits.capture({
      state: frameState,
      capture: sealed.passCtx.viewportHit,
      mapping: submittedBarrelMapping,
      width: renderExtent?.internalWidth ?? submittedBarrelMapping.width,
      height: renderExtent?.internalHeight ?? submittedBarrelMapping.height,
      gpuDriven: !gpuSelection.empty,
      unsupportedView:
        prepared.camera.view !== undefined ||
        prepared.camera.eye !== undefined ||
        (prepared.camera.clipping?.planes.length ?? 0) > 0 ||
        isTemporalAntialias(prepared.camera.antialias),
    });
  }
  publishSubmittedDrawEvidence(
    renderables,
    gpuSelection,
    prepared.onRenderableDraw,
    prepared.frameGpuDriven,
  );
  stageSubmittedShadows(frameState, sealed.cascadeCadence, sealed.directionalShadowCache);
  frameState.volumetricFogCandidate = {
    volumetricFog: prepared.volumetricFog,
    volume: prepared.volume,
    context: sealed.activeVolumetricFogContext,
    signature: sealed.volumeHistory?.signature,
    graph: displayRecording.graph,
    inspection: attempt.volumeInspectionReady
      ? {
          fog: attempt.viewVolumetricFog,
          lights,
          prepared: attempt.preparedVolumetricFog,
          capability: attempt.volumeCapability,
          attempted: attempt.volumeSubmissionAttempted,
        }
      : undefined,
  };
  frameState.submittedInspection = submittedFrameInspection(
    internals,
    frameState,
    prepared.camera,
    prepared.standard,
    lights,
    prepared.passPlan.transparent.inspection,
    prepared.sourceRenderables,
    prepared.fixedMaterials,
    prepared.capsuleShadowDirectional,
  );
  return true;
}
