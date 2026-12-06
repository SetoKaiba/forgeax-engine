// Per-view recording kernels read the view owner directly; no constructor-captured frame state.

import type { EntityHandle, World } from '@forgeax/engine-ecs';
import type { RecorderSession } from '@forgeax/engine-profiler';
import type { AssetHandle } from '@forgeax/engine-types';
import { standardBloomAdmitted } from './bloom-admission';
import { ProjectedDecalInvalidError } from './decals/component';
import { RenderFeatureInputUnavailableError } from './errors/render';
import { reportPendingRenderFeatureErrors } from './features/error-reporting';
import { EMPTY_GPU_DRAW_SELECTION, type GpuDrawSelection } from './gpu-driven/draw-selection';
import { definedProps } from './gpu-resource';
import { materialUsesLitSceneInputs } from './pbr-pipeline';
import { pbrShaderFloat16Active } from './pbr-shader-f16';
import { hasForwardShadowCoverage } from './pipeline/forward-shadow-admission';
import { discardStandardOutputStates } from './pipeline/standard-output/resources';
import { DEFAULT_STANDARD_PROFILE } from './pipeline/standard-profile';
import { type RenderResourceScope, renderTime } from './publication/resource-scope';
import {
  latchForwardLightingSpecialization,
  leanLightingFrame,
} from './record/directional-shadow-simple';
import { createDrawObservation } from './record/draw-observation';
import {
  type CubeCaptureFrameInput,
  type FrameRecordingInput,
  type GpuDrivenRecordInput,
  planMissingError,
} from './record/frame';
import { resolveFrameMaterials } from './record/frame-admission';
import { buildPerFrameBindGroups } from './record/frame-lighting';
import { makeZeroCameraFallbackSnapshot, type ValidatedRenderable } from './record/frame-snapshot';
import type { RenderableDrawReceipt, RenderableDrawRecorder } from './record/gpu-draw-receipts';
import {
  type PipelineState,
  type RenderSystemInternals,
  recordProfileRunner,
  runProfiledRenderPhase,
} from './record/render-context';
import { cloudShadowProjectionFor } from './record/view-topology';
import type { CameraSnapshot, RenderPhase, RenderPhaseSkipReason } from './render-contract';
import type {
  DispatchEntry,
  DispatchList,
  ExtractedFrame,
  GpuOwnedFrame,
  MaterialSnapshot,
} from './render-system-extract';
import {
  createPresentationDraws,
  initialFramePresentation,
  markPipelinePreparationPending,
  type PresentationDrawEvidence,
  submittedDrawEvidence,
  submittedDrawRows,
} from './render-system-presentation';
import {
  featurePreparationPendingReason,
  type RecordAttempt,
  recordFailureError,
} from './render-system-record-attempt';
import { FrameProjection } from './scene/frame-list';
import { culledViewDemand, someCapturedMaterialPass } from './scene/material-dispatch';
import type { PersistentGpuDrivenState } from './scene/render-scene';
import {
  RENDER_CAPTURE_SCHEDULE_SYSTEM,
  recordsViewWork,
  type ViewCaptureFrame,
  viewCaptureWorkOf,
} from './world/capture-systems';
import { consumeViewEnvironment } from './world/environment-systems';
import {
  RENDER_FEATURE_PLAN_SYSTEM,
  type ViewFeaturePlan,
  viewFeaturePlanOf,
} from './world/feature-plan-systems';
import {
  featureFrameOutcome,
  type ViewFeatureFrameInput,
  viewFeatureInputOf,
} from './world/feature-systems';
import { featureViewIdentity } from './world/feature-view-systems';
import { stageViewGpuDrivenPrepareInput, viewGpuDrivenOf } from './world/gpu-driven-systems';
import { viewPassPlanQueue } from './world/pass-plan-systems';
import { postSubmissionsOf } from './world/post-systems';
import { viewPhaseQueue } from './world/queue-systems';
import { viewRecordHistory } from './world/record-history';
import { consumeViewReflectionProbes, viewCaptureFitsOf } from './world/reflection-systems';
import { type ViewLights, viewLightsOf } from './world/render-lights';
import { renderWorldFor, surfaceDynamicInputOf } from './world/render-world';
import { admitViewStandardLighting } from './world/standard-lighting-systems';
import { subsurfaceAdmissionInput } from './world/subsurface-admission-systems';
import { consumeViewStandardOutput } from './world/temporal-systems';
import { consumeViewTransmission } from './world/transmission-systems';
import { viewDrawReceipt } from './world/view-draw-receipt';
import { stagedViewInputs, viewFrameOf } from './world/view-frame-systems';
import { recordContext } from './world/view-record-context';
import type { ViewSettlementOwner } from './world/view-settlement';

/** A view `render-capture-fit` did not run for fits no face. */
const NO_CAPTURE_FITS: ReadonlyMap<object, ViewLights> = new Map();

export type RecordView = NonNullable<ReturnType<typeof selectRecordView>>;
export type RecordScene = NonNullable<ReturnType<typeof prepareRecordScene>>;
export type RecordQueue = {
  readonly gpuDriven: GpuDrivenRecordInput;
  readonly records: boolean;
  /** The view's dispatch in phase order. */
  readonly dispatch: DispatchList;
};

export function recordProfileSkip(
  session: RecorderSession | undefined,
  phase: RenderPhase,
  reason: RenderPhaseSkipReason,
): void {
  if (session === undefined) return;
  try {
    session.recordSkip({ source: 'render', phase, reason });
  } catch {
    // Profiler failures never alter rendering.
  }
}

/**
 * Geometry observation identifies each draw's source World, revision and
 * mesh asset; a publication reports its source-realm World identity.
 */
export function beginGeometryObservation(owner: ViewSettlementOwner, attempt: RecordAttempt): void {
  const { sourceScope, opts, publication } = attempt;
  owner.gpuDriven.beginGeometryObservation(
    opts.geometryObservation === true && attempt.mode === true
      ? (slot) => {
          const scope = sourceScope;
          const worldIdentity =
            publication === undefined
              ? (attempt.readLease?.worldIdentity ?? attempt.sourceWorld?.identity)
              : opts.geometryObservationSourceWorldIdentity;
          if (!worldIdentity || scope === undefined) throw Error('geometry-source-unavailable');
          const handle = slot.snapshot.assetHandle as AssetHandle<'mesh'>;
          const source = 'sourceForAsset' in scope ? scope.sourceForAsset(handle) : undefined;
          return {
            worldIdentity,
            sourceRevision: publication?.packet.revision ?? slot.generation,
            ...(source === undefined
              ? {}
              : {
                  meshGuid: source.guid,
                  ...(source.sourceKey === undefined ? {} : { sourceKey: source.sourceKey }),
                }),
          };
        }
      : undefined,
  );
}

/** Reset per-attempt publication facts; returns whether this call owns the profiler frame. */
export function beginRecordAttempt(
  owner: Pick<ViewSettlementOwner, 'internals'>,
  attempt: RecordAttempt,
): boolean {
  // A failed draw cannot publish a startup completion fact. Reset the
  // projection before extraction so a later receipt never reuses an old
  // scene's readiness.
  if (attempt.mode === true) {
    viewRecordHistory(
      renderWorldFor(owner.internals),
      owner.internals.viewEntity,
    )?.resetPresentation();
  }
  const profileSession = attempt.profileSession;
  if (profileSession === undefined || attempt.opts.profileFrame !== undefined) return false;
  try {
    return profileSession.beginFrame().ok;
  } catch {
    return false;
  }
}

/**
 * Extraction, view selection, scene/feature preparation, submission and
 * publication of one record attempt. A rejected phase returns false and
 * leaves the last accepted frame published.
 */

/** Pending assets submit the preparation barrier; invalid motion blur rejects the frame. */

export function resourceScope(attempt: RecordAttempt): RenderResourceScope {
  return attempt.sourceScope as RenderResourceScope;
}

/** The selected display camera, its fitted lights and the Standard configuration it implies. */
export function selectRecordView(owner: ViewSettlementOwner):
  | {
      readonly cameras: CameraSnapshot[];
      readonly lights: ViewLights;
    }
  | undefined {
  const { cameras } = stagedViewScopes(owner);
  // A recording reads its view entity's `render-cascade-fit` lights.
  const lights = viewLightsOf(renderWorldFor(owner.internals), owner.internals.viewEntity);
  if (lights === undefined) return undefined;
  // `render-standard-lighting` admitted the camera configuration in RenderPrepare.
  if (!admitViewStandardLighting(owner.internals)) return undefined;
  recordContext(owner.internals).gpuPassTimingViewId = cameras[0]?.entityKey;
  // `render-standard-output-stage` prepared the output resources and staged
  // the auto-exposure/LUT candidates in RenderPrepare.
  const stagedOutput = consumeViewStandardOutput(owner.internals);
  if (stagedOutput.kind === 'rejected') {
    owner.internals.errorRegistry.fire(stagedOutput.error);
    return undefined;
  }
  return { cameras, lights };
}

/**
 * Scene-side preparation for the selected view: shadow/probe/SSR state,
 * visibility projection, presentation candidate, LOD inspection and the
 * environment and transmission admission gates.
 */
export function prepareRecordScene(
  owner: ViewSettlementOwner,
  attempt: RecordAttempt,
  frame: ExtractedFrame,
  view: RecordView,
) {
  const { cameras } = view;
  const shadowCasterProjection = owner.scene.shadowCasterProjection();
  // `view-reflection-probes` prepared this view's probes and SSR dependencies in RenderPrepare.
  const { probes: reflectionProbes, ssr: ssrDependencies } = consumeViewReflectionProbes(
    renderWorldFor(owner.internals),
    owner.internals.viewEntity,
  );
  owner.recorded.camera = cameras[0];
  owner.frameState.pipelinePreparationPending = false;
  delete owner.frameState.pipelinePreparationPendingReason;
  const presentation = initialFramePresentation(
    cameras.length,
    frame.environmentReady && frame.environment !== undefined,
  );
  const lodFrameId = observationFrameId(owner);
  const lodCandidateCount = owner.lod.inspectFrame(
    owner.recorded.camera,
    frame,
    { projection: frame },
    attempt.sourceScope,
    lodFrameId,
  );
  owner.scene.prepareTemporalFrame(frame.renderables, frame.gpuOwned?.slots);
  if (
    consumeViewEnvironment(renderWorldFor(owner.internals), owner.internals.viewEntity) !==
    'admitted'
  )
    return undefined;
  // The candidate gate runs before bind-group preparation, graph
  // construction, and record/submit. A missing capability therefore
  // cannot publish or execute a transmission graph.
  if (
    consumeViewTransmission(renderWorldFor(owner.internals), owner.internals.viewEntity) !==
    'admitted'
  )
    return undefined;
  return {
    shadowCasterProjection,
    reflectionProbes,
    ssrDependencies,
    presentation,
    lodFrameId,
    lodCandidateCount,
  };
}

/** The RenderPrepare view of this recording's staged, resolved frame. */
export function stagedViewScopes(owner: ViewSettlementOwner) {
  const renderWorld = renderWorldFor(owner.internals);
  const staged = viewFrameOf(renderWorld, owner.internals.viewEntity);
  if (staged === undefined)
    throw new Error('A view prepares only the frame render-view-frame resolved this frame');
  return stagedViewInputs(renderWorld, staged);
}

/**
 * The public frame receipt is allocated by WebGPURenderer immediately
 * before this draw (`observationFrameId`). RenderSystem's private
 * frameNumber is an internal generation that also advances on failed record
 * attempts, so it is only the fallback identity.
 */
export function observationFrameId(owner: ViewSettlementOwner): number {
  return (
    (
      owner.internals as RenderSystemInternals & {
        readonly observationFrameId?: number;
      }
    ).observationFrameId ?? owner.frameState.frameNumber
  );
}

/**
 * Bind groups, then the feature host frame over the Feature input
 * `render-feature-views` prepared, and the plan `render-feature-plan`
 * planned from it. A rejected Feature input stops the attempt.
 */
export function admitRecordFeatures(
  owner: ViewSettlementOwner,
  attempt: RecordAttempt,
  frame: ExtractedFrame,
  view: RecordView,
): boolean {
  owner.recorded.bindGroups.createBindGroup = 0;
  owner.recorded.bindGroups.keys = [];
  const runtime = recordContext(owner.internals);
  buildFrameBindGroups(
    owner,
    attempt.profileSession,
    runtime.getPipelineState(),
    frame.cameras.length,
  );
  retainFrameInspection(owner, frame);
  const prepared = consumeViewFeatureInput(owner, attempt.mode, view.cameras[0]);
  if (prepared === undefined) return false;
  const usesHost = runtime.featureHost !== undefined && prepared.input !== undefined;
  const featureFrame = usesHost
    ? sealedViewFeatureResult(owner, prepared.input.identity)
    : undefined;
  if (usesHost && featureFrame === undefined) return false;
  return (
    runProfiledRenderPhase(attempt.profileSession, 'features', () =>
      admitViewFeaturePlan(owner, featureFrame),
    ) !== undefined
  );
}

type RenderRegistryError = Parameters<ViewSettlementOwner['internals']['errorRegistry']['fire']>[0];

function consumePreparedOutcome<
  T extends
    | { readonly kind: 'failed'; readonly cause: unknown }
    | {
        readonly kind: 'unavailable' | 'incomplete' | 'rejected';
        readonly error: RenderRegistryError;
      }
    | { readonly kind: string },
>(
  owner: ViewSettlementOwner,
  outcome: T | undefined,
  onMissing: () => RenderRegistryError,
): Exclude<T, { readonly kind: 'failed' | 'unavailable' | 'incomplete' | 'rejected' }> | undefined {
  if (outcome === undefined) {
    owner.internals.errorRegistry.fire(onMissing());
    return undefined;
  }
  if (outcome.kind === 'failed') throw (outcome as { readonly cause: unknown }).cause;
  if (
    outcome.kind === 'unavailable' ||
    outcome.kind === 'incomplete' ||
    outcome.kind === 'rejected'
  ) {
    owner.internals.errorRegistry.fire((outcome as { readonly error: RenderRegistryError }).error);
    return undefined;
  }
  return outcome as Exclude<
    T,
    { readonly kind: 'failed' | 'unavailable' | 'incomplete' | 'rejected' }
  >;
}

/**
 * The Feature frame input `render-feature-views` prepared for this view. An
 * unavailable input is reported and rejects the recording; a failure
 * rethrows inside the recording's own recovery.
 */
export function consumeViewFeatureInput(
  owner: ViewSettlementOwner,
  mode: RecordAttempt['mode'],
  camera: CameraSnapshot | undefined,
): ViewFeatureFrameInput | undefined {
  const outcome = consumePreparedOutcome(
    owner,
    viewFeatureInputOf(renderWorldFor(owner.internals), owner.internals.viewEntity),
    () =>
      new RenderFeatureInputUnavailableError({
        view: featureViewIdentity(mode, camera),
        reason: 'not-prepared',
      }),
  );
  return outcome?.value;
}

export function buildFrameBindGroups(
  owner: ViewSettlementOwner,
  profileSession: RecorderSession | undefined,
  pipelineState: PipelineState | null,
  cameraCount: number,
): void {
  const host = recordContext(owner.internals).featureHost;
  const skipReason: RenderPhaseSkipReason | undefined =
    host === undefined
      ? 'feature-host-unavailable'
      : host.size === 0
        ? 'feature-host-empty'
        : pipelineState === null
          ? 'pipeline-state-unavailable'
          : cameraCount === 0
            ? 'camera-unavailable'
            : undefined;
  if (skipReason !== undefined || pipelineState === null) {
    recordProfileSkip(profileSession, 'bind-groups', skipReason ?? 'pipeline-state-unavailable');
    return;
  }
  runProfiledRenderPhase(profileSession, 'bind-groups', () =>
    buildPerFrameBindGroups(
      owner.internals,
      owner.frameState,
      pipelineState,
      true,
      owner.recorded.bindGroups,
      undefined,
      false,
    ),
  );
}

export function retainFrameInspection(owner: ViewSettlementOwner, frame: ExtractedFrame): void {
  owner.recorded.frustum = frame.frustumStats;
  owner.recorded.visibility.explicitlyHidden = frame.visibilityStats.explicitlyHidden;
  if (frame.materialTextureSources === undefined) return;
  owner.recorded.materialTextureSources = Object.freeze({
    sourceFieldsVisited: frame.materialTextureSources.sourceFieldsVisited,
    producerRoutes: Object.freeze({ ...frame.materialTextureSources.producerRoutes }),
  });
}

/**
 * This view's result in the Feature batch RenderPrepare sealed. An
 * incomplete batch is reported and rejects the recording; a failed one
 * rethrows inside the recording's own recovery.
 */
export function sealedViewFeatureResult(
  owner: ViewSettlementOwner,
  view: string,
): import('./features/host').RenderFeatureFrameResult | undefined {
  const outcome = consumePreparedOutcome(
    owner,
    featureFrameOutcome(renderWorldFor(owner.internals)),
    () => new RenderFeatureInputUnavailableError({ view, reason: 'not-prepared' }),
  );
  if (outcome === undefined) return undefined;
  const result = outcome.batch.views.get(view);
  if (result === undefined) throw new Error('Renderer Feature batch omitted a prepared view');
  return result;
}

/**
 * Admit this view's sealed Feature result into the recording and read the
 * plan `render-feature-plan` planned from it in RenderQueue. A rejected plan
 * is reported and rejects the recording; a failed one rethrows inside the
 * recording's own recovery.
 */
export function admitViewFeaturePlan(
  owner: ViewSettlementOwner,
  featureFrame: import('./features/host').RenderFeatureFrameResult | undefined,
): ViewFeaturePlan | undefined {
  const outcome = consumePreparedOutcome(
    owner,
    viewFeaturePlanOf(renderWorldFor(owner.internals), owner.internals.viewEntity),
    () => planMissingError({ code: 'feature-plan-missing', system: RENDER_FEATURE_PLAN_SYSTEM }),
  );
  if (outcome === undefined) return undefined;
  if (recordContext(owner.internals).featureHost === undefined || featureFrame === undefined)
    return outcome.plan;
  if (featureFrame.preparationPending)
    markPipelinePreparationPending(owner.frameState, featurePreparationPendingReason(featureFrame));
  owner.recorded.visibility.explicitlyHidden = featureFrame.hiddenEntityReports.length;
  reportPendingRenderFeatureErrors(
    featureFrame.errors,
    owner.frameState.frameNumber,
    owner.recording.pendingFeatureErrors,
    owner.internals.errorRegistry,
  );
  return featureFrame.preparationPending ? undefined : outcome.plan;
}

/**
 * Stage this view's culled dispatch for `render-phase-sort`, then wait at the
 * frame's RenderQueue barrier. Native Scene Passes own their ordering, so a
 * GPU-driven view stages nothing; CPU-only and manual recording order
 * queue-selected or blended work without touching opaque slots.
 */
export function stageRecordQueue(
  owner: ViewSettlementOwner,
  attempt: RecordAttempt,
  frame: ExtractedFrame,
  view: RecordView,
  scene: RecordScene,
): {
  readonly gpuDriven: GpuDrivenRecordInput;
  readonly records: boolean;
  readonly sorted: boolean;
  readonly captures: ViewCaptureFrame;
} {
  const world = renderWorldFor(owner.internals);
  const gpuDrivenScene = owner.scene.compositionGpuDrivenState();
  const sorted = scene.shadowCasterProjection === undefined || gpuDrivenScene === undefined;
  // selectRecordView admitted this view through its entity's ViewLights.
  const entity = owner.internals.viewEntity;
  if (entity === undefined) throw new Error('A queued recording requires its view entity');
  const phases = viewPhaseQueue(world, entity);
  if (sorted)
    phases.stage({
      dispatch: frame.dispatch,
      scope: resourceScope(attempt),
      cameras: view.cameras,
      rows: new FrameProjection(frame.renderables, (source) => ({
        transform: source.transform,
        material: source.material.snapshot,
      })),
      profile: attempt.profileSession,
    });
  const captureOutcome = viewCaptureWorkOf(world, entity);
  if (captureOutcome === undefined)
    throw new Error(`${RENDER_CAPTURE_SCHEDULE_SYSTEM} did not plan the recorded view`);
  if (captureOutcome.kind === 'failed') throw captureOutcome.cause;
  const captures = captureOutcome.value;
  const records = recordsViewWork(attempt.mode, captures);
  stageViewPassPlan(
    owner,
    world,
    entity,
    view,
    frame,
    scene,
    sorted,
    attempt.mode !== true,
    records ? gpuDrivenScene : undefined,
  );
  const gpuDriven = recordingGpuDrivenInput(owner, attempt, frame, scene, gpuDrivenScene);
  const camera = view.cameras[0];
  if (records && camera !== undefined)
    stageViewGpuDrivenPrepareInput(world, entity, {
      internals: owner.internals,
      frameState: owner.frameState,
      sourceScope: attempt.sourceScope,
      camera,
      lights: view.lights,
      renderables: frame.renderables,
      hasLightProbes: (frame.lightProbes?.length ?? 0) > 0,
      shadowCasterProjection: scene.shadowCasterProjection,
      materialBindingClasses: scene.reflectionProbes.bindingClasses,
      gpuDriven,
      onSourceSceneIndexDemand: attempt.opts.onSourceSceneIndexDemand,
      captureShadows:
        captures.faces.length > 0 ||
        scene.reflectionProbes.graph.work.some((work) => work.rawCaptureFace !== undefined),
      profilePhase: recordProfileRunner(attempt.profileSession),
      leanLighting: leanLightingFrame(
        view.lights,
        frame.environment?.source.kind,
        cloudShadowProjectionFor(frame.cloudLayer),
      ),
      standardLightingSpecialization: latchForwardLightingSpecialization(
        owner.frameState,
        view.lights,
        leanLightingFrame(
          view.lights,
          frame.environment?.source.kind,
          cloudShadowProjectionFor(frame.cloudLayer),
        ),
        pbrShaderFloat16Active(
          owner.frameState.cameraStandardProfile ?? owner.internals.standardProfile,
          owner.internals.device,
        ),
      ),
    });
  return { gpuDriven, records, sorted, captures };
}

/** Scene depth belongs to the selected shader, even if several occupied materials use it. */
function dispatchUsesSceneDepth(
  dispatch: DispatchList,
  registry: NonNullable<RenderSystemInternals['shaderRegistry']>,
): boolean {
  const demand = culledViewDemand(dispatch);
  if (demand !== undefined) {
    for (const program of demand.programs)
      if (materialUsesLitSceneInputs(registry, program)) return true;
    return false;
  }
  const checked = new Set<string>();
  const usesDepth = ({ materialShaderId }: Pick<DispatchEntry, 'materialShaderId'>): boolean => {
    if (materialShaderId === undefined || checked.has(materialShaderId)) return false;
    checked.add(materialShaderId);
    return materialUsesLitSceneInputs(registry, materialShaderId);
  };
  return someCapturedMaterialPass(dispatch, usesDepth) ?? dispatch.some(usesDepth);
}

/**
 * Keep a prepared resident Source's receiver graph across its inactive frames.
 * The full topology and native ownership still have to match during graph selection.
 */
function retainEmptyForwardShadowGraph(
  frame: ViewSettlementOwner['frameState'],
  scene: PersistentGpuDrivenState | undefined,
): boolean {
  return (
    scene !== undefined &&
    scene.slots.length > 0 &&
    (frame.compiledFrameGraph?.forwardShadowCoverage === true ||
      frame.unsubmittedCompiledFrameGraph?.forwardShadowCoverage === true)
  );
}

/**
 * Stage what the pass-family RenderQueue systems plan this view from. A
 * Camera-less view is a clear-only frame without draws.
 */
export function stageViewPassPlan(
  owner: ViewSettlementOwner,
  world: World,
  entity: EntityHandle,
  view: RecordView,
  frame: ExtractedFrame,
  scene: RecordScene,
  phaseSorted: boolean,
  captureOnly: boolean,
  gpuDrivenScene: PersistentGpuDrivenState | undefined,
): void {
  const cameraless = view.cameras.length === 0;
  const renderables = cameraless ? [] : frame.renderables;
  const dispatch = cameraless ? [] : frame.dispatch;
  const shaderRegistry = owner.internals.shaderRegistry;
  const materialSceneDepth =
    shaderRegistry !== undefined && dispatchUsesSceneDepth(dispatch, shaderRegistry);
  const shadowCasterProjection = scene.shadowCasterProjection;
  const { materials, manualSubsurface } = resolveFrameMaterials(
    shadowCasterProjection,
    shadowCasterProjection?.renderables ?? renderables,
  );
  const camera = view.cameras[0] ?? makeZeroCameraFallbackSnapshot();
  const profile =
    owner.frameState.cameraStandardProfile ??
    owner.internals.standardProfile ??
    DEFAULT_STANDARD_PROFILE;
  const forwardShadowCoverage =
    profile.renderPath === 'forward' &&
    hasForwardShadowCoverage(
      dispatch,
      retainEmptyForwardShadowGraph(owner.frameState, gpuDrivenScene),
    );
  viewPassPlanQueue(world, entity).stage({
    requested: view.cameras[0]?.transparency ?? 'sorted',
    rgba16floatRenderable: owner.internals.device.caps.rgba16floatRenderable,
    ...(profile.renderPath === 'forward' && profile.directOutput === true
      ? { directOutput: true }
      : {}),
    renderables,
    dispatch,
    ...(materialSceneDepth ? { materialSceneDepth: true } : {}),
    ...(forwardShadowCoverage ? { forwardShadowCoverage: true } : {}),
    phaseSorted: phaseSorted && !cameraless,
    materials,
    sceneTransmission: owner.scene.transmissionTopologyDemand(),
    roughRefraction: profile.roughRefraction === true,
    preparation: owner.frameState.candidatePipelinePreparations?.materials,
    renderPath: profile.renderPath,
    gpuOcclusion: owner.frameState.installedPipelineConfig?.gpuOcclusion,
    clearOnly: cameraless,
    ssr: {
      forwardPrepass: profile.forwardPrepass,
      directOutput: profile.directOutput,
      camera,
      dependencies: scene.ssrDependencies,
      probeFallbackDemand: scene.reflectionProbes.fallbackDemand === true,
      capabilities: owner.internals.device.caps,
      extendedLightingAvailable:
        recordContext(owner.internals).getPipelineState()?.extendedLightingAvailable === true,
      sampledTextureLimit: owner.internals.device.limits.maxSampledTexturesPerShaderStage,
    },
    subsurface: subsurfaceAdmissionInput(
      owner.internals,
      owner.frameState,
      camera,
      renderables.length,
      shadowCasterProjection,
      manualSubsurface,
      captureOnly,
    ),
    ...(gpuDrivenScene === undefined || cameraless ? {} : { gpuDrivenScene }),
  });
}

/** The same frame input is staged before Queue and consumed after it. */
export function recordingGpuDrivenInput(
  owner: ViewSettlementOwner,
  attempt: RecordAttempt,
  frame: ExtractedFrame,
  scene: RecordScene,
  gpuDrivenScene: PersistentGpuDrivenState | undefined,
): GpuDrivenRecordInput {
  const projection =
    gpuDrivenScene === undefined
      ? undefined
      : owner.scene.projectVisibility(
          attempt.sourceScope,
          frame.renderables,
          frame.dispatch,
          frame.gpuOwned?.slots,
        );
  const frustumStats = frame.frustumStats;
  const captureOnly = attempt.mode === 'capture';
  const surfaceDynamicInput = surfaceDynamicInputOf(renderWorldFor(owner.internals));
  const sceneTextureTables = owner.scene.compositionSceneTextureTables();
  return {
    owner: owner.gpuDriven,
    scene: gpuDrivenScene,
    ...definedProps({
      sceneTextureTables,
      activeEntityKeys: projection?.activeEntityKeys,
      activeEntityRevision: projection?.activeEntityRevision,
      visibleRasterRows: () => Math.max(0, frustumStats.total - frustumStats.culled),
      cameraVisible: captureOnly ? undefined : frame.cameraVisible,
      cameraAdmission: captureOnly ? undefined : frame.cameraAdmission,
      telemetryCandidateCount: scene.lodCandidateCount,
      telemetrySubmit: {
        frameId: scene.lodFrameId,
        deviceGeneration: recordContext(owner.internals).deviceScope.generation,
      },
      frameTime: cameraFrameTime(attempt),
      deviceGeneration: recordContext(owner.internals).deviceScope.generation,
      surfaceDynamicInput,
      geometryLane: attempt.opts.geometryLane,
    }),
  };
}

export function cameraFrameTime(attempt: RecordAttempt): number {
  const elapsed = renderTime(resourceScope(attempt)).elapsed;
  return Number.isFinite(elapsed) ? elapsed : 0;
}

/** Track actual draws so a clear/submit cannot claim visible geometry was presented. */
export function presentedRenderableRecorder(
  owner: ViewSettlementOwner,
  attempt: RecordAttempt,
  gpuRows: Pick<GpuOwnedFrame, 'row'> | undefined,
) {
  const cpuDraws = createPresentationDraws();
  let presentedDraws: PresentationDrawEvidence = cpuDraws;
  const drawObservation = createDrawObservation(owner.internals);
  const viewReceipt = viewDrawReceipt(renderWorldFor(owner.internals), owner.internals.viewEntity);
  const consumeDynamicGeometry = viewReceipt?.dynamicGeometry.onRenderableDraw(attempt.sourceScope);
  let gpuSelection = EMPTY_GPU_DRAW_SELECTION;
  // GPU execution publishes its selection once; each consumer addresses only its required row.
  const publishGpuSelection =
    gpuRows === undefined
      ? undefined
      : (selection: GpuDrawSelection): void => {
          gpuSelection = selection;
          if (selection.empty) {
            presentedDraws = cpuDraws;
            return;
          }
          presentedDraws = submittedDrawEvidence(cpuDraws, gpuRows, selection);
          drawObservation.recordGpuLane();
          viewReceipt?.dynamicGeometry.onGpuOwnedDraws(attempt.sourceScope, (entity, mesh) => {
            const row = gpuRows.row(entity);
            return row?.assetHandle === mesh && selection.ownsAny(row);
          });
        };
  const sourceWorld = attempt.sourceWorld;
  const markPresentedRenderable = (
    entry: Pick<ValidatedRenderable, 'source'> & Partial<Pick<ValidatedRenderable, 'mesh'>>,
    submeshIndex?: number,
    receipt?: RenderableDrawReceipt,
  ): void => {
    const source = entry.source;
    const entityKey = source.entityKey;
    if (receipt?.ready !== false) {
      cpuDraws.record(
        entityKey,
        submeshIndex,
        submeshIndex === undefined ? undefined : source.terrainSection?.index,
      );
      if (viewReceipt !== undefined && receipt?.waterBaked !== undefined) {
        const materialWorldIdentity = sourceWorld?.identity;
        const viewIdentity = source.waterOwner?.viewIdentity ?? source.waterMeshTiles?.viewIdentity;
        const deviceGeneration = owner.internals.deviceGeneration;
        const graphGeneration = owner.internals.observationGraphGeneration;
        viewReceipt.stageWaterBakedDraw(
          observationFrameId(owner),
          definedProps({ ...receipt.waterBaked, materialWorldIdentity }),
          definedProps({ viewIdentity, deviceGeneration, graphGeneration }),
        );
      }
      const materialHandle = receipt?.material?.materialHandle;
      const sourceRevision = receipt?.material?.sourceAssets?.revision;
      if (
        viewReceipt !== undefined &&
        submeshIndex !== undefined &&
        sourceRevision !== undefined &&
        materialHandle !== undefined
      ) {
        const materialSlot = entry.mesh?.submeshes[submeshIndex]?.materialSlot;
        const worldIdentity = sourceWorld?.identity;
        const { deviceGeneration, observationGraphGeneration } = owner.internals;
        if (
          materialSlot !== undefined &&
          worldIdentity !== undefined &&
          deviceGeneration !== undefined &&
          observationGraphGeneration !== undefined
        )
          viewReceipt.materials.record(
            observationFrameId(owner),
            worldIdentity,
            entityKey,
            submeshIndex,
            materialSlot,
            materialHandle,
            sourceRevision,
            deviceGeneration,
            observationGraphGeneration,
          );
      }
    }
    drawObservation.record(entry, submeshIndex, receipt, sourceWorld);
    consumeDynamicGeometry?.(entry, receipt?.lane ?? 'cpu');
  };
  const drawRecorder: RenderableDrawRecorder = Object.assign(markPresentedRenderable, {
    borrowsRows: true as const,
    readsCurrentPose: false as const,
    needsMaterialReceipt: (material: MaterialSnapshot): boolean =>
      drawObservation.collecting ||
      (viewReceipt !== undefined &&
        material.materialHandle !== undefined &&
        material.sourceAssets?.revision !== undefined),
  });
  return {
    get presentedDraws() {
      return presentedDraws;
    },
    drawObservation,
    markPresentedRenderable: drawRecorder,
    publishGpuSelection,
    readGpuSelection: () => gpuSelection,
  };
}
/**
 * Record the accepted scene using its single captured resource domain.
 */
export function prepareViewFrameInput(
  owner: ViewSettlementOwner,
  attempt: RecordAttempt,
  frame: ExtractedFrame,
  view: RecordView,
  scene: RecordScene,
  captures: ViewCaptureFrame,
  queued: RecordQueue,
) {
  const { cameras, lights } = view;
  const captureOnly = attempt.mode === 'capture';
  // Display media (volumes, cloud layers) never enter a capture view's raw scene.
  const displayMedia = !captureOnly && recordContext(owner.internals).captureView === undefined;
  const environment = frame.environment;
  const { dispatch: orderedDispatch } = queued;
  const bloomAdmitted = standardBloomAdmitted(cameras[0]);
  if (bloomAdmitted)
    recordContext(owner.internals).getPipelineState()?.perPassResources.ensureBloomResources?.();
  // RenderCommit adopts this view's AA/DoF/bloom when its submission is accepted.
  postSubmissionsOf(renderWorldFor(owner.internals)).staged.push({
    entity: owner.internals.viewEntity,
    frameState: owner.frameState,
    internals: owner.internals,
    camera: cameras[0],
    bloomAdmitted,
  });
  const surfaceSubmissionCandidate = owner.surfaceSubmission.begin({
    frameId: observationFrameId(owner),
    requestedLane: attempt.opts.geometryLane === 'direct' ? 'direct' : 'gpu-driven',
    deviceGeneration: recordContext(owner.internals).deviceScope.generation,
    resourceGeneration: (() => {
      const gpu = viewGpuDrivenOf(renderWorldFor(owner.internals), owner.internals.viewEntity);
      return gpu?.kind === 'selected' && gpu.preparation !== undefined
        ? gpu.preparation.resourceGeneration
        : owner.gpuDriven.resourceGeneration;
    })(),
  });
  owner.frameState.surfaceSubmissionObservation = surfaceSubmissionCandidate;
  const draws = presentedRenderableRecorder(owner, attempt, submittedDrawRows(frame));
  const input: FrameRecordingInput = {
    internals: owner.internals,
    world: resourceScope(attempt),
    cameras: cameras,
    lights: lights,
    renderables: frame.renderables,
    transparentDispatch: orderedDispatch,
    frameState: owner.frameState,
    dispatchCounts: owner.recording.dispatchCounts,
    bindGroupCounts: owner.recorded.bindGroups,
    skylight: frame.skylight,
    skylightCount: frame.skylightCount,
    skybox: frame.skybox,
    postProcessParams: frame.postProcessParams,
    sourceScope: attempt.sourceScope,
    profilePhase: recordProfileRunner(attempt.profileSession),
    gpuDriven: {
      ...queued.gpuDriven,
      ...definedProps({
        gpuOwned: frame.gpuOwned,
        onSubmittedSelection: draws.publishGpuSelection,
      }),
    },
    renderReadLease: attempt.readLease,
    cubeCapture: cubeCaptureFrameInput(owner, attempt, scene, captures),
    environmentSignature: environment?.environmentSignature ?? '',
    fogSignature: environment?.fogSignature ?? '',
    environmentReady: frame.environmentReady && environment !== undefined,
    volumetricFog: displayMedia ? frame.volumetricFog : undefined,
    timingCapture: attempt.timingCapture,
    shadowCasterProjection: scene.shadowCasterProjection,
    onRenderableDraw: draws.markPresentedRenderable,
    analyticFog: environment?.fog,
    sampleTimeSeconds: attempt.opts.sampleTimeSeconds,
    temporalReset: attempt.opts.temporalReset === true,
    cloudLayer: displayMedia ? frame.cloudLayer : undefined,
    directionalShadowCascadeCount: lights.cascades?.cascadeCount,
    rendererRecording: true,
  };
  return { input, draws, surfaceSubmissionCandidate };
}

/** Retained-scene captures recorded beside this view: Cube faces, planar mirrors, probes, scene inputs. */
function hasCaptureConsumers(scene: RecordScene, captures: ViewCaptureFrame): boolean {
  return (
    captures.auxiliaryCameras.length > 0 ||
    captures.sceneInputs.length > 0 ||
    captures.cube.length > 0 ||
    scene.reflectionProbes.graph.work.some((work) => work.rawCaptureFace !== undefined)
  );
}

export function cubeCaptureFrameInput(
  owner: ViewSettlementOwner,
  attempt: RecordAttempt,
  scene: RecordScene,
  captures: ViewCaptureFrame,
): CubeCaptureFrameInput {
  const shadowCasterProjection = scene.shadowCasterProjection;
  return {
    scheduledWork: captures.cube,
    captureOnly: attempt.mode !== true,
    sceneInputs: captures.sceneInputs,
    auxiliaryCameras: captures.auxiliaryCameras,
    faces: captures.faces,
    state: owner.captures,
    reflectionProbes: scene.reflectionProbes,
    fits:
      viewCaptureFitsOf(renderWorldFor(owner.internals), owner.internals.viewEntity) ??
      NO_CAPTURE_FITS,
    ...(shadowCasterProjection === undefined || !hasCaptureConsumers(scene, captures)
      ? {}
      : { subsurfaceDemand: shadowCasterProjection.content.subsurface.authorVisible }),
  };
}

export function reportRecordFailure(owner: ViewSettlementOwner, cause: unknown): void {
  discardStandardOutputStates(owner.frameState);
  if (cause instanceof ProjectedDecalInvalidError) throw cause;
  owner.internals.errorRegistry.fire(recordFailureError(cause));
}
