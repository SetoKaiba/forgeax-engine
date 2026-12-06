// @forgeax/engine-render — WebGPU renderer lifecycle/frame interpreter.
// Runtime selects the backend; structured RHI errors and browser isolation stay intact.
import {
  AssetRegistry,
  adaptDynamicTextureDevice,
  DynamicTextureStore,
} from '@forgeax/engine-assets-runtime';
import type { World } from '@forgeax/engine-ecs';
import { createRenderReadLease, type RenderReadLease } from '@forgeax/engine-ecs/projection';
import type { ProfileFrameToken } from '@forgeax/engine-profiler';
import type {
  BindGroupLayout,
  RenderPipeline,
  Result,
  RhiCanvasTarget,
  RhiDevice,
  Sampler,
  ShaderModule,
  TextureView,
} from '@forgeax/engine-rhi';
import { err, ok, probeMultisampleRenderCapability, RhiError } from '@forgeax/engine-rhi';
import {
  type MaterialShaderEntry,
  type MaterialShaderManifestEntry,
  type RegisteredMaterialShaderEntry,
  ShaderCatalog,
} from '@forgeax/engine-shader';
import { type MaterialRenderState, shaderSourceForDescriptor } from '@forgeax/engine-types';
import { CloudAdoptionReceipts } from '../cloud/reconstruction/adoption-receipts';
import { ProjectedDecalInvalidError } from '../decals/component';
import { adoptBackendDevice, DeviceScope } from '../device/device-scope';
import { GpuResidencyCache } from '../device/gpu-residency';
import { createEngineMetrics } from '../engine-metrics';
import { retainPipelineView } from '../environment/bindings';
import { RecoverError, type RecoverFailure } from '../errors/recover';
import {
  CameraViewInvalidError,
  FrameReceiptStaleError,
  type RenderError,
  RendererContractFailureError,
  type RendererOperationCause,
  RendererOperationError,
  RenderFeatureCapabilityMissingError,
  RenderFeatureStageFailedError,
} from '../errors/render';
import { withBuiltinRenderFeatures } from '../features/builtins';
import { registerDepthOfFieldBuiltins } from '../features/depth-of-field/depth-of-field-assembly';
import { editorAssistancePresentation } from '../features/editor-assistance/feature';
import { createRenderFeatureHost } from '../features/host';
import type { RenderFeature } from '../features/types';
import {
  type PostProcessShaderEntry,
  postProcessShaderModuleLabel,
} from '../fullscreen-post-process-pass';
import { retainPipelineRasterWindow } from '../gpu-driven/raster-window-layout';
import { InstanceProjectionStore } from '../instances';
import { materialColorTarget } from '../material-render-state';
import {
  isOutputColorSpace,
  OUTPUT_COLOR_SPACES,
  type OutputColorSpace,
} from '../output-color-space';
import { retainStandardPipelineMaterialLayout, SKIN_MATERIAL_SHADER_ID } from '../pbr-pipeline';
import { pbrShaderFloat16Active } from '../pbr-shader-f16';
import { createRenderProfileSelection } from '../pipeline/render-profile-selection';
import { resolvePremultipliedForwardPipeline } from '../pipeline/standard-forward-output';
import { standardPipeline } from '../pipeline/standard-pipeline';
import { DEFAULT_STANDARD_PROFILE, type StandardProfile } from '../pipeline/standard-profile';
import {
  defaultMaterialFragmentEntry,
  defaultMaterialVertexEntry,
  type PipelineBuilderShaderModuleFactory,
  positionOnlyMaterialBuffer,
} from '../pipeline-builder';
import { PipelineSpecError } from '../pipeline-spec';
import { projectPointShadowInspection } from '../point-shadow-inspection';
import {
  createExtendedLightingState,
  projectExtendedLightingInspection,
  promoteExtendedLightingCandidate,
} from '../prepare/extended-lighting/state';
import { type PublishedRenderFrameInput, RenderPublicationError } from '../publication/contract';
import { SurfaceDynamicInputReceiver } from '../publication/dynamic-input';
import { captureMeshPipelinePreparation } from '../publication/mesh-pipeline-preparation';
import { preparePublicationGeometry } from '../publication/prepare-geometry';
import { type PreparedRenderPublication, RenderPublicationReceiver } from '../publication/receiver';
import { candidateMaterialPipelineRequests } from '../record/candidate-pipeline-preparation';
import type { FrameObservationOptions } from '../record/frame';
import { finalizeRenderPassCpuIdentityCapture } from '../record/frame-targets';
import type { GpuPassTimingError } from '../record/gpu-pass-timing/errors.js';
import {
  DEFAULT_GPU_PASS_TIMING_OPTIONS,
  type GpuPassTimingObservation,
  type GpuPassTimingSession,
  prepareGpuPassTimingSession,
} from '../record/gpu-pass-timing/index.js';
import { GpuTimingCapture, type VolumeTimingObservation } from '../record/gpu-timing';
import { activeRenderProfileSession } from '../record/profile-session';
import {
  configureSurface,
  type MaterialShaderPipelineEntry,
  type PipelinePreparationCompletion,
  type RenderSystemInternals,
  runProfiledRenderPhase,
  selectSwapChainFormat,
} from '../record/render-context';
import { createRenderKernelBridge } from '../record/render-kernel-bridge';
import type { RecoveryPostProcessResources, RecoveryRootBundle } from '../recovery/types';
import { retainPipelinePrimitiveReflection } from '../reflection/primitive-bindings';
import {
  type AtmosphereShaderSources,
  type DepthPyramidShaderSources,
  type DrawOptions,
  type FrameObservationDomain,
  type FrameReceipt,
  FXAA_POST_PROCESS_ID,
  type HealthSnapshot,
  isFrameObservationDomain,
  type RendererErrorListener,
  type RendererLostListener,
  type RendererOptions,
  type RenderFrameInput,
  type RenderInspection,
  type RenderProfile,
  type RenderResult,
  type RenderWorldLease,
  type SsrShaderSources,
  type VolumetricFogShaderSources,
} from '../render-contract';
import {
  attachGpuPassTimingSession,
  createRendererState,
  type PipelineState,
  type RendererState,
} from '../render-system';
import { recordFailureError } from '../render-system-record-attempt';
import { createGpuPassTimingObservationStore, observeGpuPassTimingDisabled } from '../renderer.js';
import { registerRenderSourceSystems } from '../scene/source-systems';
import { postSpawnResolveJoints } from '../scene-instances/post-spawn-resolve-joints';
import { captureSurfaceDynamicInput, surfaceDynamicInputOf } from '../surface/frame-source';
import type { RenderTarget } from '../targets/contracts';
import {
  prepareTargetEnvironment,
  type RenderTargetEnvironmentLease,
} from '../targets/environment';
import { createTerrainReceiptOwner } from '../terrain/submitted.js';
import {
  observeViewFrame,
  viewAutoExposure,
  viewBarrelDistortion,
  viewGraphGeneration,
  viewGraphInfo,
  viewGraphTarget,
  viewMeshMaterialBindings,
  viewRenderScene,
  viewStandardLut,
} from '../view-inspection';
import {
  defaultViewportOutputInspection,
  isViewportOutputMode,
  VIEWPORT_OUTPUT_MODES,
  type ViewportOutputExtension,
  type ViewportOutputInspection,
  type ViewportOutputMode,
  type ViewportOutputResolution,
} from '../viewport-output-contract';
import { prepareVolumePrograms } from '../volume/programs';
import { isOwnedWaterMeshAdmissionUploadClosure } from '../water/mesh-source-admission';
import {
  WATER_INFO_FEATURE_IDENTITY,
  waterInfoFramePublicationForRenderer,
} from '../water/water-info-feature';
import {
  selectWaterMaterialFrameTargets,
  waterMaterialEntryPointsUseWaterInfo,
} from '../water/wave-material';
import { debugOverlayHolderOf, debugOverlayInspectionField } from '../world/debug-overlay-systems';
import {
  createRenderWorld,
  pinRenderProfileSession,
  publishSurfaceDynamicInput,
  renderSubmission,
} from '../world/render-world';
import { retireAfterSubmission } from '../world/submission-systems';
import { installSurfaceUi, RenderSurfaceUiInput, type SurfaceUiInput } from '../world/surface-ui';
import { viewOwnerOf } from '../world/view-settlement';
import type { RhiBackendPack } from './backend-contract';
import { getOrInit } from './bgl-helpers';
import type { RendererHostBundlerOptions } from './bundler-contract';
import { createCameraViews } from './camera-views';
import { inspectDeviceCapabilities } from './device-feature-admission';
import {
  captureDrawOwnerProfileFrame,
  type DrawRequest,
  frameDrawOptions,
  frameDrawRequest,
  publicationDrawOptions,
  publicationDrawRequest,
  withFeatureSourceFeedback,
} from './draw-frame-input';
import { captureMaterialDraws } from './draw-observation';
import { createRendererDynamicGeometryController } from './dynamic-geometry-host';
import { extendedLightingFallbackCandidate } from './extended-lighting-fallback';
import { createExternalTextureHost } from './external-texture-host';
import { drainFramePreparation, type FramePreparation } from './frame-recording';
import type { RendererAssemblyImplementation } from './host-contract';
import { createLevelSourceAccess } from './level-source-access';
import type { LodObservationCaptureValidity } from './lod-observation';
import { createMaterialLayoutCache } from './material/layout-cache';
import {
  hasPackedTangentFrame,
  resolveCompiledMaterialGroup2Contract,
  resolveMaterialPipelineVertexEntry,
  resolveRendererMaterialShaderArtifact,
} from './material/pipeline-helpers';
import type {
  MaterialPipelineRequestCache,
  PendingMaterialPipelineRequest,
} from './material/pipeline-request-cache';
import {
  type PreparedRenderPipelineOwner,
  preparedRenderPipelineOwner,
} from './material/prepared-pipeline-owner';
import { materialFragmentEntry } from './material-fragment-entry';
import {
  createMaterialPipelineBuilder,
  type MaterialPipelineCompiler,
  type MaterialPipelineSelection,
  materialLayoutProjections,
  materialPipelineSelection,
  runBuildPipelineContext,
  runGetMaterialShaderPipelineEntryFor,
} from './material-pipeline-requests';
import {
  invokeDeviceCreateShaderModule,
  makeShaderDeviceAdapter,
  prepareMaterialShaders,
  resolveCachedMaterialShaderVariant,
  resolveFeatureShaderSource,
  type ShaderDeviceAdapterInternal,
  viewAndSceneDepthLayoutEntries,
} from './material-shader-policy';
import { recoveryMaterialShaders } from './material-shader-prewarm';
import {
  createPublishedMeshResidencyHost,
  inspectPublishedMeshResidency,
  reservePublishedMeshTransfer,
} from './published-mesh-residency';
import {
  createRecoveryFailureLocation,
  type RecoveryFailureLocation,
  recoveryAttemptFailure,
} from './recovery/failure-location';
import { type GenerationPublication, publishGeneration } from './recovery/generation';
import {
  createRendererPipelineCacheState,
  createRendererRecovery,
  type RendererCandidateState,
  type RendererGeneration,
  type RendererPipelineCacheState,
  type RendererRecovery,
  type RendererShaderState,
} from './recovery/renderer-recover';
import {
  collectRequiredFullscreenPostProcesses,
  registerAnalyticFogPostProcess,
  registerFxaaPostProcess,
  registerStandardOutputPrograms,
  registerStandardPostProcessBuiltins,
  registerTemporalPrograms,
} from './render-feature-post-processes';
import { prepareRenderFrame } from './render-frame';
import { createRenderTargetHost } from './render-target-host';
import { freezeRenderProfile, structuredRendererCause } from './renderer-facade';
import { projectRendererFeatureInspection } from './renderer-feature-inspection';
import {
  runCompileMaterialPipeline,
  runDeliverFeatureSourceCompletion,
  runDrawHealthError,
  runDrawRequestError,
  runDrawWorldError,
  runMeshBodyPublished,
} from './renderer-frame-operations';
import {
  type ContinuationTerminator,
  completeFrameFailure,
  createContinuationTerminator,
  inspectFrameCompletionContinuations,
  observeFrameCompletionStages,
  type PendingFrameCompletion,
  raceFrameContinuation,
  settleFrameCompletion,
} from './renderer-frame-transaction';
import {
  ensureContextConfigured,
  initializationDeviceLoss,
  rendererInitializationError,
  rendererInitializationPipelineError,
  wrapDisposeError,
} from './renderer-helpers';
import {
  createPipelineLibraryCollection,
  exportPipelineLibraryForInspection,
  inspectionSelects,
  projectRecoveryEvidenceInspection,
  projectRendererInspectionState,
  projectRendererOutputFields,
  projectRendererOutputInspectionFromSurface,
  projectRendererPipelineLibraryInspection,
  projectRenderViewInspection,
} from './renderer-inspection';
import {
  createRecoveryContinuation,
  createRecoveryDeadline,
  createSingleFlight,
  type RecoveryPhase,
} from './renderer-lifecycle';
import { ADMIT_EVERY_VARIANT } from './shader-prewarm-policy';
import { captureShadowWorkload } from './shadow-workload';
import { createTextureResidencyPreparer } from './texture-residency';
import { createUiCompositor } from './ui-compositor';
import { createViewportHitRequests } from './viewport-hit-requests';
import {
  destroyWaterMaterialFrameEntry,
  prepareWaterFrameBindingCohorts,
  retirePreviousWaterFrames,
  type WaterMaterialFrameEntry,
} from './water-frame-cohorts';
import {
  createWaterFrameLayouts,
  runSameWaterMeshDraw as sameWaterMeshDraw,
  runWaterMaterialFrameTargetsMatch as waterMaterialFrameTargetsMatch,
} from './water-frame-layouts';
import {
  buildReadyWebGPU,
  prepareBackgroundPipelineLibrary,
  prepareDevicePipelineLibrary,
} from './webgpu-ready';
import { HDR_COLOR_ATTACHMENT_FORMAT } from './webgpu-ready-contract';
import {
  tryCreateRendererFromBackend as tryCreateRendererFromBackendBootstrap,
  type WebGPURendererInternals,
} from './webgpu-renderer-bootstrap';
import type { WebGPUOutcome } from './webgpu-renderer-contract';
import {
  createRendererReceiptObservers,
  projectReceiptColorObservations,
  type RendererReceiptLodCaptureState,
} from './webgpu-renderer-observation';
import {
  beginObservationFrame,
  createRendererObservationCaptureOwner,
  submittedFramePresentation,
} from './webgpu-renderer-observation-owner';
import { projectGpuPassTimingCapture } from './webgpu-renderer-pass-timing';
import { CLIP_POSITION_COLOR_VERTEX_BUFFERS } from './webgpu-vertex-layouts';

export type { MaterialShaderManifestEntry } from '@forgeax/engine-shader';
export type { BundlerOptions } from './bundler-contract';
export type {
  LayoutKind,
  MaterialShaderBindingContract,
  MaterialShaderVertexInputContract,
} from './material-shader-policy';
export {
  allowsUnlitPreparedFallback,
  isSharedMaterialUserRegionCompatible,
  normalizeMaterialShaderVariantSet,
  requiresPreparedMaterialShader,
  resolveMaterialShaderBackendArtifactKey,
  resolveMaterialShaderBindingContract,
  resolveMaterialShaderUvSetCount,
  resolveMaterialShaderVariantSet,
  resolveMaterialShaderVertexInputContract,
  selectNoColorPbrVariant,
  selectPipelineLayoutForVariant,
  stripCloudShadowBindingsForLowLimit,
} from './material-shader-policy';
export {
  createMeshSsboGrowController,
  deriveStorageBufferCeiling,
  INITIAL_MESH_SSBO_SLOT_COUNT,
  requireMeshSsboBuffer,
} from './mesh-ssbo-grow';
export type { RecoveryFailureLocation } from './recovery/failure-location';
export { exposeRenderer } from './renderer-facade';
export {
  selectGpuDrivenSceneIndexVariant,
  selectHdrpPbrPrewarmVariants,
  selectProbePrewarmVariants,
  selectSkinPrewarmVariants,
  selectStandardPbrTransmissionPrewarmVariants,
} from './shader-prewarm-policy';
export { disposeObservationCaptureSet } from './webgpu-renderer-observation';

function forwardInternalsProps<T extends object>(
  target: Partial<T>,
  source: Record<string, unknown>,
  readonlyKeys: readonly (keyof T & string)[],
  readwriteKeys: readonly (keyof T & string)[],
): T {
  const descriptors: PropertyDescriptorMap = {};
  for (const key of readonlyKeys)
    descriptors[key] = { enumerable: true, configurable: true, get: () => source[key] };
  for (const key of readwriteKeys)
    descriptors[key] = {
      enumerable: true,
      configurable: true,
      get: () => source[key],
      set: (value: unknown) => {
        source[key] = value;
      },
    };
  return Object.defineProperties(target, descriptors) as T;
}

/** Bundler injection and construction from the selected backend pack. */
export async function tryCreateRendererFromBackend(
  canvas: RhiCanvasTarget,
  options: RendererOptions | undefined,
  pack: RhiBackendPack,
  bundler: RendererHostBundlerOptions | undefined,
): Promise<WebGPUOutcome> {
  return tryCreateRendererFromBackendBootstrap(canvas, options, pack, bundler, makeWebGPURenderer);
}

function isDirectOutputOption(
  profile: { readonly renderPath?: string; readonly directOutput?: boolean } | undefined,
): boolean {
  return profile?.renderPath !== 'deferred' && profile?.directOutput === true;
}

async function makeWebGPURenderer(
  internals: WebGPURendererInternals,
): Promise<RendererAssemblyImplementation> {
  let disposed = false;
  const observeTiming = observeGpuPassTimingDisabled;
  const frameContinuations = new Map<ContinuationTerminator, PendingFrameCompletion>();
  type RecoveryInspection = RenderInspection['recovery'];
  let recoveryAttempt = 0;
  let recoveryStaleLossEvents = 0;
  let recoveryInspection: RecoveryInspection = Object.freeze({
    phase: null,
    fromGeneration: 0,
    candidateGeneration: 0,
    attempt: 0,
    elapsedMs: 0,
    lastOutcome: 'none',
    rehydratedRoots: 0,
    staleLossEvents: 0,
  });
  const updateRecoveryInspection = (
    patch: Partial<RecoveryInspection>,
    clearFailureLocation = false,
  ): void => {
    const next = { ...recoveryInspection, ...patch, staleLossEvents: recoveryStaleLossEvents };
    if (clearFailureLocation) {
      delete next.failedOwner;
      delete next.failedResourceKind;
    }
    recoveryInspection = Object.freeze(next);
  };
  internals.generationState.onStaleLoss = () => {
    recoveryStaleLossEvents = Math.min(Number.MAX_SAFE_INTEGER, recoveryStaleLossEvents + 1);
    updateRecoveryInspection({});
  };
  let renderTargetDevice = internals.device;
  let renderTargetGeneration = 0;
  let cameraViewsForTargetPromotion: ReturnType<typeof createCameraViews> | undefined;
  // One Render World per Renderer: its view entities share every scene row,
  // and each installed Feature prepares there as its own system.
  const renderWorld = createRenderWorld();
  const cloudAdoption = new CloudAdoptionReceipts(
    (generation) =>
      !disposed &&
      generation === activeDeviceScope.generation &&
      internals.healthRegistry.getLastSnapshot().reason === 'alive',
  );
  const featureHostResult = createRenderFeatureHost(
    withBuiltinRenderFeatures(internals.options?.features ?? [], (frame, view, adoption) =>
      cloudAdoption.record(frame, view, adoption),
    ),
    renderWorld,
    internals.errorRegistry.fire.bind(internals.errorRegistry),
  );
  if (!featureHostResult.ok) throw featureHostResult.error;
  internals.featureHost = featureHostResult.value;
  let rendererRecovery: RendererRecovery | undefined;
  const recoveryFlight = createSingleFlight<Result<void, RecoverFailure>>(async () => {
    if (disposed) return err(new RecoverError('recover-not-needed'));
    if (internals.healthRegistry.getLastSnapshot().reason !== 'device-lost') {
      return err(new RecoverError('recover-not-needed'));
    }
    const attempt = ++recoveryAttempt;
    const deadline = createRecoveryDeadline(Date.now());
    const fromGeneration = activeDeviceScope.generation;
    const candidateGeneration = fromGeneration + 1;
    let recoveryFailurePhase: RecoveryPhase = 'quiesce';
    updateRecoveryInspection(
      {
        phase: 'quiesce',
        fromGeneration,
        candidateGeneration,
        attempt,
        elapsedMs: 0,
        lastOutcome: 'none',
        rehydratedRoots: 0,
      },
      true,
    );
    const setRecoveryPhase = (phase: RecoveryPhase): void => {
      if (phase !== 'cleanup') recoveryFailurePhase = phase;
      updateRecoveryInspection({ phase, elapsedMs: deadline.elapsed(Date.now()) });
    };
    let candidateCleanup = (): void => undefined;
    const continuation = createRecoveryContinuation(deadline, () => candidateCleanup());
    const deadlineExpired = (phase: RecoveryPhase): boolean => {
      if (continuation.isValid(phase, Date.now())) return false;
      continuation.abandon(Date.now());
      continuation.cleanupOnce();
      return true;
    };
    let recoveryFailureLocation: RecoveryFailureLocation | undefined;
    let result: Result<void, RecoverFailure>;
    try {
      const recovery = rendererRecovery;
      if (recovery === undefined) {
        return err(new RecoverError('recover-device-unavailable'));
      }
      result = await recovery.recoverOnce(
        deadline,
        deadlineExpired,
        (cleanup) => {
          candidateCleanup = cleanup;
        },
        continuation,
        setRecoveryPhase,
        (count) => updateRecoveryInspection({ rehydratedRoots: count }),
        (failure) => {
          recoveryFailureLocation = failure;
        },
      );
      if (result.ok && ui !== undefined) await ui.owner.recover(internals.device);
    } catch (cause) {
      recoveryFailureLocation ??= createRecoveryFailureLocation('compile-graph', cause);
      candidateCleanup();
      result = err(new RecoverError('recover-device-unavailable'));
    }
    if (result.ok) {
      updateRecoveryInspection(
        {
          phase: null,
          fromGeneration,
          candidateGeneration: activeDeviceScope.generation,
          elapsedMs: deadline.elapsed(Date.now()),
          lastOutcome: 'succeeded',
        },
        true,
      );
      startBackgroundPipelineLibrary();
      return result;
    }
    if (result.error.code === 'recover-not-needed' && !disposed) {
      updateRecoveryInspection(
        { phase: null, elapsedMs: deadline.elapsed(Date.now()), lastOutcome: 'none' },
        true,
      );
      return result;
    }
    const outcome = disposed ? 'disposed' : 'failed';
    const failureLocation = outcome === 'disposed' ? undefined : recoveryFailureLocation;
    const failurePhase =
      outcome === 'disposed' ? 'cleanup' : (failureLocation?.phase ?? recoveryFailurePhase);
    const failure = recoveryAttemptFailure({
      outcome,
      failureLocation,
      failurePhase,
      fromGeneration,
      candidateGeneration,
      attempt,
      elapsedMs: deadline.elapsed(Date.now()),
      rehydratedRoots: recoveryInspection.rehydratedRoots,
      staleLossEvents: recoveryStaleLossEvents,
      error: result.error,
      receipt: activeDeviceScope._receipt(),
    });
    updateRecoveryInspection(
      {
        phase: null,
        elapsedMs: failure.detail.elapsedMs,
        lastOutcome: outcome,
        rehydratedRoots: 0,
      },
      false,
    );
    return err(failure);
  });
  // Keep producer-declared shader identities live across the renderer
  // lifetime. Features can be installed after boot (the public late-install
  // seam used by asset-driven hosts), so a recovery rebuild must include their
  // modules in the same prewarm set as boot. A boot-only snapshot would let the
  // first recovered frame observe a cold async shader adapter and emit a
  // spurious prepared-pipeline failure before the next-frame retry succeeds.
  const requiredMaterialShaderSet = new Set(
    featureHostResult.value.features.flatMap((feature) => feature.requiredMaterialShaders ?? []),
  );
  let requiredMaterialShaders = Object.freeze([...requiredMaterialShaderSet]);
  let requiredFullscreenPostProcesses = Object.freeze(
    collectRequiredFullscreenPostProcesses(featureHostResult.value.features),
  );
  // Lazy ShaderCatalog instance (plan-strategy section S-10 / D-R10 / OQ-5
  // close): constructed on first access; subsequent accesses return the
  // same instance. Recovery owns a second, candidate-only state object while
  // the active state continues serving frames. The two states are swapped
  // only by the synchronous generation publication boundary below; no
  // recovery await can expose a partially rebuilt adapter or catalog.
  let activeDeviceScope = DeviceScope.create(0, 'renderer');
  adoptBackendDevice(activeDeviceScope, internals.device, internals.pack.disposeDevice);
  let candidateBuildState: RendererCandidateState | undefined;
  let activeShaderState: RendererShaderState = {
    device: internals.device,
    shaderInstance: null,
    sharedShaderModuleAdapter: null,
    sharedImmediateShaderModuleAdapter: null,
  };
  const currentShaderState = (): RendererShaderState =>
    candidateBuildState?.shaderState ?? activeShaderState;
  const getShaderModuleAdapter = (
    mode: 'validated' | 'immediate' = 'validated',
  ): ShaderDeviceAdapterInternal => {
    const state = currentShaderState();
    const slot =
      mode === 'validated' ? 'sharedShaderModuleAdapter' : 'sharedImmediateShaderModuleAdapter';
    let adapter = state[slot];
    if (adapter === null) {
      adapter = makeShaderDeviceAdapter(
        state.device,
        internals.errorRegistry,
        internals.pack.createShaderModule,
        internals.pack.createShaderModuleImmediate,
        mode,
        mode === 'immediate'
          ? (key, source) => state.sharedShaderModuleAdapter?.completedModule(key, source)
          : undefined,
      );
      state[slot] = adapter;
      (candidateBuildState?.scope ?? activeDeviceScope)._adopt('shader', adapter, (value) =>
        value.dispose(),
      );
    }
    return adapter;
  };
  const createShaderModuleFactory = (mode: 'validated' | 'immediate') => {
    const slot =
      mode === 'validated' ? 'sharedShaderModuleAdapter' : 'sharedImmediateShaderModuleAdapter';
    return {
      createShaderModule: (
        descriptor: Parameters<ShaderDeviceAdapterInternal['createShaderModule']>[0],
      ) => getShaderModuleAdapter(mode).createShaderModule(descriptor),
      isPending: (error: Parameters<ShaderDeviceAdapterInternal['isPending']>[0]) =>
        getShaderModuleAdapter(mode).isPending(error),
      peekShaderModule: (
        descriptor: Parameters<ShaderDeviceAdapterInternal['createShaderModule']>[0],
      ) =>
        descriptor.label === undefined
          ? undefined
          : currentShaderState()[slot]?.completedModule(
              descriptor.label,
              shaderSourceForDescriptor(descriptor) ?? descriptor.code,
            ),
      pendingShaderModuleCompletion: (signal: RhiError) =>
        currentShaderState()[slot]?.pendingCompletion(signal),
    };
  };
  const renderShaderModuleFactory = createShaderModuleFactory('validated');
  const immediateShaderModuleFactory = createShaderModuleFactory('immediate');
  const featureShaderScopes = new WeakMap<RenderFeature<unknown>, DeviceScope>();
  const getShader = (): ShaderCatalog => {
    const state = currentShaderState();
    if (state.shaderInstance === null) {
      const activeCatalog =
        activeShaderState.shaderInstance ?? internals.bundler?.admittedShaderCatalog;
      state.shaderInstance =
        activeCatalog !== undefined
          ? activeCatalog.forkForDevice(getShaderModuleAdapter())
          : new ShaderCatalog({
              device: getShaderModuleAdapter(),
              ...(internals.bundler?.prepareShaderProgramCompiler === undefined
                ? {}
                : {
                    prepareProgramCompiler: internals.bundler.prepareShaderProgramCompiler,
                  }),
              ...(internals.bundler?.readShaderManifest === undefined
                ? {}
                : {
                    readText: internals.bundler.readShaderManifest,
                  }),
              manifestUrl:
                internals.bundler !== undefined && 'shaderManifestUrl' in internals.bundler
                  ? internals.bundler.shaderManifestUrl
                  : '/shaders/manifest.json',
            });
    }
    return state.shaderInstance;
  };
  const shaderCatalog = getShader();
  const assets = new AssetRegistry({
    shaderRegistry: shaderCatalog,
    importTransport: internals.importTransport,
    postSpawnHook: postSpawnResolveJoints,
    ...(internals.options?.assetBudgetBytes === undefined
      ? {}
      : { limits: { maxBytes: internals.options.assetBudgetBytes } }),
  });
  let gpuStore = new GpuResidencyCache(internals.options?.tasks, {
    textureMipSkip: internals.options?.textureMipSkip,
  });
  let dynamicTextureStore = new DynamicTextureStore();
  const targetEnvironments = new Set<RenderTargetEnvironmentLease>();
  const releaseTargetEnvironments = () => {
    for (const environment of targetEnvironments) environment.release();
  };
  let hasFramebufferSnapshotTarget = false;
  const renderTargetHost = createRenderTargetHost({
    onError: (error) => internals.errorRegistry.fire(error),
    rendererId: Symbol('renderer'),
    getGeneration: () => renderTargetGeneration,
    getDevice: () => renderTargetDevice,
    canPromoteTarget: (target: RenderTarget) =>
      cameraViewsForTargetPromotion?.isCubeCapturePending(target) !== true,
  });
  const externalTextureHost = createExternalTextureHost({
    getDevice: () => internals.device,
    getGeneration: () => activeDeviceScope.generation,
    isDeviceLost: () => internals.healthRegistry.getLastSnapshot().reason === 'device-lost',
    getDynamicTextureStore: () => dynamicTextureStore,
    onError: (error) => internals.errorRegistry.fire(error),
  });
  // Published rows are prepared once at acceptance, for every view.
  const publicationInstances =
    internals.options?.publicationSource === undefined ? undefined : new InstanceProjectionStore();
  const surfaceInputReceiver = new SurfaceDynamicInputReceiver();
  const publicationReceiver =
    internals.options?.publicationSource === undefined || publicationInstances === undefined
      ? undefined
      : new RenderPublicationReceiver(
          internals.options.publicationSource,
          renderTargetHost,
          (prepared) =>
            preparePublicationGeometry(
              prepared,
              renderInternals.assets,
              publicationInstances,
              renderInternals.device.caps.storageBuffer
                ? renderInternals.getMaterialShaderArtifact
                : undefined,
            ),
          internals.options.dynamicGeometryMeshBudgetBytes,
        );
  const metrics = createEngineMetrics();
  let extendedLightingState = createExtendedLightingState(activeDeviceScope.generation);
  const gpuPassTimingOptions = internals.options?.gpuPassTiming;
  const timingRetentionFrames =
    gpuPassTimingOptions?.retentionFrames !== undefined &&
    Number.isInteger(gpuPassTimingOptions.retentionFrames) &&
    gpuPassTimingOptions.retentionFrames >= 1 &&
    gpuPassTimingOptions.retentionFrames <= 8
      ? gpuPassTimingOptions.retentionFrames
      : DEFAULT_GPU_PASS_TIMING_OPTIONS.retentionFrames;
  let gpuPassTimingSession: GpuPassTimingSession | undefined;
  let gpuPassTimingUnavailable: GpuPassTimingObservation | undefined;
  const timingObservationStore =
    gpuPassTimingOptions === undefined
      ? undefined
      : createGpuPassTimingObservationStore({
          retentionFrames: timingRetentionFrames,
          currentDeviceGeneration: () => activeDeviceScope.generation,
        });
  const retireGpuPassTimingSession = (): void => {
    const retired = gpuPassTimingSession;
    gpuPassTimingSession = undefined;
    retired?.dispose();
  };
  const failedGpuPassTimingObservation = (error: GpuPassTimingError): GpuPassTimingObservation => {
    const latestKnownGood = timingObservationStore?.inspect().latestKnownGood;
    return {
      status: 'failed',
      error,
      ...(latestKnownGood === undefined ? {} : { latestKnownGood }),
    };
  };
  const prepareGpuPassTimingState = (device: RhiDevice) =>
    prepareGpuPassTimingSession(
      device,
      gpuPassTimingOptions,
      gpuPassTimingOptions === undefined ? undefined : getShaderModuleAdapter('immediate'),
    );
  ({ gpuPassTimingSession, gpuPassTimingUnavailable } = prepareGpuPassTimingState(
    internals.device,
  ));
  let materialShaderUvSetCounts = new Map<string, number>();
  assets.setMetrics(metrics);
  assets.setTranscodeCaps({
    bc: internals.device.caps.textureCompressionBc,
    etc2: internals.device.caps.textureCompressionEtc2,
    astc: internals.device.caps.textureCompressionAstc,
  });
  const uiFormats = selectSwapChainFormat(
    internals.device.caps.storageBuffer,
    (internals.device as unknown as { readonly surfaceViewFormats?: boolean }).surfaceViewFormats ??
      internals.device.caps.backendKind !== 'wgpu-webgl2',
  );
  const ui =
    internals.options?.ui === undefined
      ? undefined
      : installSurfaceUi(
          renderWorld,
          await createUiCompositor({
            source: internals.options.ui,
            device: internals.device,
            format: uiFormats.storage,
            // UI textures retire through the Renderer's one submission lifecycle.
            retire: (owner, release) =>
              retireAfterSubmission(renderWorld, {
                generation: activeDeviceScope.generation,
                queue: owner.queue,
                release,
              }),
            createShaderModule: async (device, source) => {
              const module = await (
                internals.pack.createShaderModule ?? invokeDeviceCreateShaderModule
              )(device, {
                code: source,
                label: 'screen-ui-composite',
              });
              if (!module.ok) throw module.error;
              return module.value;
            },
          }),
          uiFormats.storage,
        );
  if (ui !== undefined) {
    const configured = configureSurface(
      internals.context,
      internals.device,
      uiFormats.storage,
      uiFormats.view,
      internals.outputColorSpace.requested,
      internals.outputColorSpace.alphaMode,
      isDirectOutputOption(internals.options?.standardProfile),
    );
    if (!configured.ok) {
      ui.owner.dispose();
      throw configured.error;
    }
    internals.outputColorSpace.report = configured.value;
  }
  const packShaderFactory = internals.pack.createShaderModule;
  gpuStore.configureGpuDevice(internals.device, packShaderFactory, internals.device.caps);
  gpuStore.configureIblDevice(internals.device, packShaderFactory);
  gpuStore.bindDeviceScope(activeDeviceScope);
  dynamicTextureStore.configureGpuDevice(adaptDynamicTextureDevice(internals.device));
  let pipelineState: PipelineState | null = null;
  const generationPublication: GenerationPublication<RendererGeneration | undefined> = {
    current: undefined,
  };
  const publishRendererGeneration = (candidate: RendererGeneration): void => {
    publishGeneration(generationPublication, candidate, (value) => value.scope.isAlive());
    activeDeviceScope = candidate.scope;
    dynamicGeometry.invalidateGeneration(activeDeviceScope.generation);
    internals.generationState.current = activeDeviceScope.generation;
    pipelineState = candidate.pipeline;
    const bindings = candidate.producerBindings;
    const previousTimingSession = gpuPassTimingSession;
    gpuPassTimingSession = bindings.gpuPassTimingSession;
    gpuPassTimingUnavailable = bindings.gpuPassTimingUnavailable;
    attachGpuPassTimingSession(internals, gpuPassTimingSession);
    internals.gpuPassTimingCapture = undefined;
    internals.gpuPassTimingSubmittedWork = undefined;
    internals.gpuPassTimingBeginReason = undefined;
    internals.gpuPassTimingDeviceGeneration = undefined;
    previousTimingSession?.dispose();
    gpuStore = bindings.gpuStore;
    dynamicTextureStore = bindings.dynamicTextureStore;
    activeShaderState = bindings.shaderState;
    activePipelineCacheState = bindings.pipelineCacheState;
    materialShaderUvSetCounts = bindings.materialShaderUvSetCounts;
    emptyPostProcessBgl = bindings.emptyPostProcessBgl;
    if (bindings.growMeshSsbo === undefined) delete internals.growMeshSsbo;
    else internals.growMeshSsbo = bindings.growMeshSsbo;
    if (bindings.meshSsboState === undefined) delete internals.meshSsboState;
    else internals.meshSsboState = bindings.meshSsboState;
    gpuStore.bindDeviceScope(activeDeviceScope);
  };
  let readySettled = false;
  let activePipelineCacheState = createRendererPipelineCacheState();
  const materialShaderPipelineSelections = new WeakMap<object, MaterialPipelineSelection>();
  // Variant keys include device capability axes; this manifest-identity cache
  // remains shared across the renderer's recovery candidates.
  const materialShaderVariantResolutionCache =
    activePipelineCacheState.materialShaderVariantResolutionCache;
  let emptyPostProcessBgl: BindGroupLayout | null = null;
  const currentPipelineCacheState = (): RendererPipelineCacheState =>
    candidateBuildState?.pipelineCacheState ?? activePipelineCacheState;
  const currentPipelineState = (): PipelineState | null =>
    candidateBuildState === undefined ? pipelineState : candidateBuildState.pipelineState;
  const currentBuildDevice = (): RhiDevice => candidateBuildState?.device ?? internals.device;
  const currentMaterialShaderUvSetCounts = (): Map<string, number> =>
    candidateBuildState?.materialShaderUvSetCounts ?? materialShaderUvSetCounts;
  const currentEmptyPostProcessBgl = (): BindGroupLayout | null =>
    candidateBuildState === undefined
      ? emptyPostProcessBgl
      : candidateBuildState.emptyPostProcessBgl;
  const materialLayouts = createMaterialLayoutCache({
    currentPipelineCacheState,
    currentPipelineState,
    currentBuildDevice,
    getShader,
    viewAndSceneDepthLayoutEntries: () =>
      viewAndSceneDepthLayoutEntries(currentPipelineState()?.atmosphereAvailable === true),
    reportError: (error) => internals.errorRegistry.fire(error),
  });
  const {
    getMaterialShaderBindingContract,
    getOrBuildPreparedStoragePipelineLayout,
    getParamSchema,
    getMaterialBindGroupLayout,
    lookupMaterialBindGroupLayout,
  } = materialLayouts;
  const resolveCachedMaterialShaderVariantSet = (
    requestedVariantSet: string | undefined,
    manifestEntry: MaterialShaderManifestEntry | undefined,
  ): string | undefined => {
    // Keep lazy PSO resolution aligned with buildReadyWebGPU's sampled-texture gate.
    const device = currentBuildDevice();
    return resolveCachedMaterialShaderVariant(
      materialShaderVariantResolutionCache,
      requestedVariantSet,
      manifestEntry,
      device,
    );
  };
  const promotePipelineExtendedLighting = (state: PipelineState, scope: DeviceScope): void => {
    const candidate = extendedLightingFallbackCandidate(state, scope);
    extendedLightingState = promoteExtendedLightingCandidate(extendedLightingState, candidate);
  };
  let tonemapRegistered = false,
    fxaaRegistered = false;
  let temporalPostProcessesRegistered = false,
    depthOfFieldRegistered = false;
  // Boot warms every device-reachable variant; a recovery candidate rebuilds
  // only modules the lost generation drew with, inside the recovery deadline.
  const drewWithModule = (label: string): boolean =>
    activeShaderState.sharedShaderModuleAdapter?.hasModule(label) === true ||
    activeShaderState.sharedImmediateShaderModuleAdapter?.hasModule(label) === true;
  const volumePreparation = createDeferredVolumePreparation({
    device: () => internals.device,
    isCurrent: (scope) =>
      !disposed &&
      scope.isAlive() &&
      scope === activeDeviceScope &&
      candidateBuildState === undefined &&
      internals.healthRegistry.getLastSnapshot().reason === 'alive',
    shaderModuleFactory: (dev) =>
      dev.caps.backendKind === 'webgpu' ? immediateShaderModuleFactory : renderShaderModuleFactory,
    compositeFormat: (dev) =>
      (internals.options?.standardProfile ?? DEFAULT_STANDARD_PROFILE).renderPath === 'forward' &&
      dev.caps.rg11b10ufloatRenderable &&
      internals.outputColorSpace.alphaMode === 'opaque'
        ? 'rg11b10ufloat'
        : 'rgba16float',
  });
  const buildPipeline = async (
    scope: DeviceScope = activeDeviceScope,
    device: RhiDevice = currentBuildDevice(),
    residencyStore: GpuResidencyCache = gpuStore,
  ): Promise<PipelineState> => {
    const buildState = candidateBuildState;
    const registry = getShader();
    const pipelineCache = currentPipelineCacheState().materialShaderPipelineCache;
    const shaderAdapter = getShaderModuleAdapter();
    const immediateAdapter = getShaderModuleAdapter('immediate');
    const buildIsCurrent = () => scope.isAlive() && candidateBuildState === buildState;
    const ensureBuildAlive = () => {
      if (!buildIsCurrent())
        throw RhiError.unavailable(
          'pipeline preparation keeps its device generation',
          'discard the retired preparation and retry on the current Renderer',
        );
    };
    if (internals.options?.pipelineLibrary !== undefined)
      await prepareDevicePipelineLibrary(
        device,
        internals.options.pipelineLibrary,
        registry,
        scope.ref('pipeline', {}).value,
      );
    ensureBuildAlive();
    const seededModules = new Map<string, ShaderModule>();
    scope._adopt('shader', seededModules, (modules) => modules.clear());
    return buildReadyWebGPU(
      device,
      scope,
      () => {
        ensureBuildAlive();
        return registry;
      },
      residencyStore,
      internals.pack.createShaderModule,
      internals.pack.createShaderModuleImmediate,
      internals.errorRegistry,
      buildState === undefined
        ? requiredMaterialShaders
        : recoveryMaterialShaders(requiredMaterialShaders, registry, drewWithModule),
      materialShaderUvSetCounts.get('forgeax::default-standard-pbr') ?? 0,
      requiredFullscreenPostProcesses,
      (hook, state) => {
        ensureBuildAlive();
        if (buildState !== undefined) {
          buildState.growMeshSsbo = hook;
          buildState.meshSsboState = state;
        } else {
          internals.growMeshSsbo = hook;
          internals.meshSsboState = state;
        }
      },
      (label, module, source) => {
        // Native passes may first publish a module after this generation is installed.
        if (scope !== activeDeviceScope || !scope.isAlive()) ensureBuildAlive();
        seededModules.set(label, module);
        shaderAdapter.seedModule(label, module, source);
        immediateAdapter.seedModule(label, module, source);
      },
      (key, pso, group2Contract) => {
        ensureBuildAlive();
        if (!pipelineCache.has(key)) {
          pipelineCache.set(key, pso);
        }
        materialShaderPipelineSelections.set(pso as object, { contract: group2Contract });
      },
      (source: () => string, nativeSource?: () => string) => {
        ensureBuildAlive();
        if (buildState !== undefined || tonemapRegistered) return;
        registerStandardOutputPrograms(renderSystem, source, nativeSource);
        tonemapRegistered = true;
      },
      (source: string) => {
        ensureBuildAlive();
        fxaaRegistered = registerFxaaPostProcess(renderSystem, source, fxaaRegistered);
      },
      (source: string | (() => string)) => {
        ensureBuildAlive();
        registerAnalyticFogPostProcess(renderSystem, source, buildState !== undefined);
      },
      (entries: { readonly motionBlur?: () => string; readonly taaResolve?: () => string }) => {
        ensureBuildAlive();
        if (buildState !== undefined || temporalPostProcessesRegistered) return;
        registerTemporalPrograms(renderSystem, entries);
        temporalPostProcessesRegistered = true;
      },
      (entries: {
        readonly singleSample?: string | (() => string);
        readonly multisampled?: string | (() => string);
      }) => {
        ensureBuildAlive();
        if (buildState !== undefined || depthOfFieldRegistered) return;
        registerDepthOfFieldBuiltins(renderSystem, entries);
        depthOfFieldRegistered = true;
      },
      async (sources: VolumetricFogShaderSources, preparePipelines: boolean) => {
        const restorePreparedPrograms =
          buildState !== undefined && volumePreparation.sources(activeDeviceScope) !== undefined;
        await volumePreparation.installFromBuild(
          scope,
          device,
          sources,
          preparePipelines || restorePreparedPrograms,
          buildIsCurrent,
          ensureBuildAlive,
        );
      },
      (sources: SsrShaderSources | undefined, pyramid: DepthPyramidShaderSources) => {
        ensureBuildAlive();
        internals.ssrShaders = sources;
        internals.depthPyramidShaders = pyramid;
      },
      (sources: AtmosphereShaderSources) => {
        ensureBuildAlive();
        internals.atmosphereShaders = sources;
      },
      (sources) => {
        ensureBuildAlive();
        internals.standardSceneShaders = sources;
      },
      buildState === undefined ? ADMIT_EVERY_VARIANT : drewWithModule,
      activeProfile.outputContract,
    ).then(async (state) => {
      // draw() is synchronous. Complete the opt-in capability probe before
      // publishing readiness, including when rebuilding a lost device.
      ensureBuildAlive();
      await renderSystem.initializeSsr(device);
      if (device.caps.backendKind === 'wgpu-webgl2')
        await probeMultisampleRenderCapability(
          device,
          (descriptor) => getShaderModuleAdapter('immediate').createShaderModule(descriptor),
          activeDeviceScope.generation,
        );
      ensureBuildAlive();
      return state;
    });
  };
  const pipelineLibraryCollection = createPipelineLibraryCollection(currentBuildDevice);
  let backgroundPipelineLibraryState: RenderInspection['backgroundPipelineLibraryState'];
  let backgroundPipelineLibraryRun = 0;
  // Started after first readiness and again on each recovered device, never
  // awaited. A replaced device starts with an empty library, so the same
  // manifest is replayed on the same background lane; only the latest run
  // publishes its state.
  const startBackgroundPipelineLibrary = (): void => {
    const manifest = internals.options?.backgroundPipelineLibrary;
    if (manifest === undefined || internals.device.pipelineLibrary === undefined) return;
    const device = internals.device;
    const run = ++backgroundPipelineLibraryRun;
    backgroundPipelineLibraryState = 'running';
    void prepareBackgroundPipelineLibrary(
      device,
      manifest,
      getShader,
      () => !disposed && internals.device === device,
      (cause) => {
        if (run !== backgroundPipelineLibraryRun) return;
        backgroundPipelineLibraryState = 'failed';
        console.warn(
          '[forgeax/render] background pipeline library preparation failed; affected pipelines compile on first use',
          cause,
        );
      },
      activeDeviceScope.ref('pipeline', {}).value,
      internals.options?.backgroundPipelineLibraryConcurrency,
    ).then(() => {
      if (run === backgroundPipelineLibraryRun && backgroundPipelineLibraryState === 'running')
        backgroundPipelineLibraryState =
          !disposed && internals.device === device ? 'done' : 'failed';
    });
  };
  const ready: Promise<Result<void, RhiError>> = Promise.resolve()
    .then(async () => {
      await prepareMaterialShaders(internals.device, getShader, materialShaderUvSetCounts);
      if (disposed) throw new Error('Renderer disposed during scene preparation');
      materialShaderUvSetCounts.set('forgeax::default-standard-pbr', 8);
      materialShaderUvSetCounts.set(SKIN_MATERIAL_SHADER_ID, 8);
      return buildPipeline();
    })
    .then(
      (state): Result<void, RhiError> => {
        if (disposed)
          return err(
            rendererInitializationError(new Error('Renderer disposed during scene preparation')),
          );
        pipelineState = state;
        promotePipelineExtendedLighting(state, activeDeviceScope);
        readySettled = true;
        startBackgroundPipelineLibrary();
        return ok(undefined);
      },
      (e: unknown): Result<void, RhiError> => {
        readySettled = true;
        // A device lost during preparation settles in-flight work with whatever
        // the interrupted step reports. The device loss is the cause.
        const lost = initializationDeviceLoss(
          e,
          internals.healthRegistry.getLastSnapshot(),
          disposed,
        );
        if (lost !== undefined) return err(lost);
        if (e instanceof RhiError && e.code !== 'device-lost') return err(e);
        if (e instanceof PipelineSpecError) return err(rendererInitializationPipelineError(e));
        return err(rendererInitializationError(e));
      },
    );
  const waterMaterialFrameEntries = new Map<object, Map<string, WaterMaterialFrameEntry>>();
  const waterMaterialFrameSamplers = new WeakMap<object, Sampler>();
  const waterInfoFeature = (): object | undefined =>
    internals.featureHost?.features.find(
      (feature) => feature.identity === WATER_INFO_FEATURE_IDENTITY,
    );
  const destroyWaterMaterialFrameEntries = (device: RhiDevice): void => {
    const entries = waterMaterialFrameEntries.get(device as object);
    if (entries === undefined) return;
    for (const entry of entries.values()) destroyWaterMaterialFrameEntry(internals, device, entry);
    entries.clear();
    waterMaterialFrameEntries.delete(device as object);
  };
  const { waterMaterialFrameLayout, waterWavesPipelineLayout } = createWaterFrameLayouts(
    internals,
    currentBuildDevice,
  );
  /**
   * Builds a pipeline for the given entry, caches it keyed by cacheKey,
   * and returns it. Returns null on build failure (firing errorRegistry
   * for non-transient errors).
   */
  const preparedPipelineOwners = new WeakMap<
    RendererPipelineCacheState,
    PreparedRenderPipelineOwner
  >();
  const resolvePipelineEntryProgram = (entry: MaterialShaderEntry) =>
    (entry as Partial<RegisteredMaterialShaderEntry>).program ??
    getShader().materialProgram(entry.sourceReference ?? entry.source);
  const prepareCompiledPipeline = (device: RhiDevice) => {
    if (device.createRenderPipelineAsync === undefined) return undefined;
    const cache = currentPipelineCacheState();
    return preparedRenderPipelineOwner(
      preparedPipelineOwners,
      cache,
      device,
      candidateBuildState?.scope ?? activeDeviceScope,
      () => pipelineRequests.delete(cache),
    );
  };
  const buildAndCachePipeline: MaterialPipelineCompiler = (
    cacheKey,
    entry,
    label,
    moduleLabel,
    isHdr,
    attachments,
    renderState,
    topology,
    stripIndexFormat,
    variantSet,
    passKind = 'forward',
    materialShaderId,
    meshAttributes,
    vertexLayout,
    vertexLayoutProjection,
    shaderModuleMode,
    layoutKindOverride,
    vertexEntryPoint,
    vertexEntry,
    authoredFragmentEntry,
    particleInputLanes,
    coverageOnly = false,
    constants,
    pipelinePreparation = false,
    waterInfoFormat,
    preparedStorageBindings = false,
    projectSurfaceResources = false,
  ) => {
    const program = resolvePipelineEntryProgram(entry);
    const usesWaterResources = entry.receipt?.systemInputs?.water === 'water-frame/3';
    const requiresWaterInfo =
      usesWaterResources && waterMaterialEntryPointsUseWaterInfo(program.entryPoints);
    if (usesWaterResources && requiresWaterInfo && waterInfoFormat === undefined) {
      reportMaterialPipelineFailure(
        cacheKey,
        RhiError.invalidDescriptor(
          'the selected Water program has a prepared WaterInfo texture format',
          'prepare the generation-qualified Water frame before requesting its pipeline',
        ),
      );
      return null;
    }
    const group2Contract = resolveCompiledMaterialGroup2Contract(
      program.group2,
      layoutKindOverride,
      materialShaderId,
      variantSet,
    );
    const resolvedVertexEntry = resolveMaterialPipelineVertexEntry(
      layoutKindOverride,
      vertexEntryPoint,
      vertexEntry,
      hasPackedTangentFrame(vertexLayoutProjection),
    );
    const fragmentEntry = materialFragmentEntry(
      authoredFragmentEntry,
      isHdr,
      passKind,
      materialShaderId,
    );
    const reflectedVertex = resolvedVertexEntry ?? defaultMaterialVertexEntry(passKind);
    const reflectedFragment =
      fragmentEntry === undefined ? defaultMaterialFragmentEntry(passKind) : fragmentEntry;
    const projectSurface =
      projectSurfaceResources || passKind === 'deferred' || fragmentEntry === null;
    const projections = materialLayoutProjections(
      program.entryPoints,
      reflectedVertex,
      reflectedFragment,
      projectSurface,
    );
    const stockStandardVertexProgram = materialShaderId === 'forgeax::default-standard-pbr';
    const selectPositionOnly = (vertexBuffers: readonly GPUVertexBufferLayout[]) =>
      positionOnlyMaterialBuffer(
        entry,
        { device: currentBuildDevice(), vertexBuffers, constants, stockStandardVertexProgram },
        renderState,
        resolvedVertexEntry,
        fragmentEntry,
        passKind,
        attachments.colorFormats.length,
      ) === undefined
        ? undefined
        : materialLayoutProjections(program.entryPoints, 'vs_position_only', null, true);
    const ctx = runBuildPipelineContext(
      getShader,
      currentPipelineState,
      waterWavesPipelineLayout,
      currentMaterialShaderUvSetCounts,
      currentBuildDevice,
      internals,
      getShaderModuleAdapter,
      materialLayouts,
      variantSet,
      materialShaderId,
      group2Contract,
      meshAttributes,
      vertexLayout,
      vertexLayoutProjection,
      shaderModuleMode,
      layoutKindOverride,
      particleInputLanes,
      usesWaterResources ? waterInfoFormat : undefined,
      program.identity,
      program.entryPoints,
      usesWaterResources,
      preparedStorageBindings,
      projections.opaqueStandard === true,
      projections,
      selectPositionOnly,
    );
    if (ctx === null) return null;
    const prepared = pipelinePreparation ? prepareCompiledPipeline(ctx.device) : undefined;
    const currentState = currentPipelineState();
    if (currentState === null) return null;
    const ldrColorFormat = attachments.colorFormats[0] ?? currentState.colorAttachmentFormat;
    // Public view clipping is dynamic coverage even on opaque casters, so the
    // caller decides: `null` arrives only when no coverage source can discard
    // (see shadowCasterDepthOnly); otherwise the producer's fragment stage stays.
    const preparedSource = program.sourceReference;
    const built = runCompileMaterialPipeline(
      cacheKey,
      entry,
      prepared,
      preparedSource,
      isHdr,
      ldrColorFormat,
      attachments,
      renderState,
      coverageOnly,
      constants,
      label,
      moduleLabel,
      topology,
      stripIndexFormat,
      resolvedVertexEntry,
      fragmentEntry,
      passKind,
      {
        ...ctx,
        stockStandardVertexProgram,
        projectSurfaceResources,
        shaderFloat16: pbrShaderFloat16Active(activeProfile, currentBuildDevice()),
      },
    );
    const handleCompileFailure = (error: RhiError): null => {
      const shaderState = currentShaderState();
      const isPending =
        prepared?.isPending(built) === true ||
        shaderState.sharedShaderModuleAdapter?.isPending(error) === true ||
        shaderState.sharedImmediateShaderModuleAdapter?.isPending(error) === true;
      if (isPending) {
        candidatePipelinePending?.(
          prepared?.pendingCompletion(cacheKey) ??
            shaderState.sharedShaderModuleAdapter?.pendingCompletion(error) ??
            shaderState.sharedImmediateShaderModuleAdapter?.pendingCompletion(error),
        );
      } else if (candidatePipelineErrorScope) throw error;
      reportMaterialPipelineFailure(cacheKey, error);
      return null;
    };
    if (!built.ok) return handleCompileFailure(built.error);
    retainStandardPipelineMaterialLayout(built.value, ctx.standardMaterialLayoutIndex);
    retainPipelineView(built.value, ctx.standardViewLayout);
    retainPipelineRasterWindow(built.value, ctx.rasterWindowLayout);
    retainPipelinePrimitiveReflection(built.value, ctx.primitiveReflectionLayout);
    currentPipelineCacheState().materialShaderPipelineCache.set(cacheKey, built.value);
    materialShaderPipelineSelections.set(
      built.value as object,
      materialPipelineSelection(
        group2Contract,
        ctx,
        passKind,
        {
          entryPoints: program.entryPoints,
          vertex: ctx.reflectedPositionOnly ? 'vs_position_only' : resolvedVertexEntry,
          fragment: reflectedFragment,
        },
        entry.receipt === undefined || materialShaderId === undefined
          ? undefined
          : { material: materialShaderId, program, receipt: entry.receipt },
      ),
    );
    return built.value;
  };
  // A descriptor rejection (e.g. the mesh layout lacks a vertex input the
  // material reads) is a fact of this (material, mesh layout) key: report it
  // once and skip its draws without rebuilding every frame.
  const reportMaterialPipelineFailure = (cacheKey: string, error: RhiError): void => {
    if (error.code === 'rhi-descriptor-invalid')
      currentPipelineCacheState().rejectedMaterialPipelineKeys.add(cacheKey);
    if (error.code !== 'rhi-not-available') internals.errorRegistry.fire(error);
  };
  const materialPipelineBuildable = (cacheKey: string): boolean =>
    pipelineState !== null &&
    !currentPipelineCacheState().rejectedMaterialPipelineKeys.has(cacheKey);
  let candidatePipelineErrorScope = false;
  let candidatePipelinePending:
    | ((completion: PipelinePreparationCompletion | undefined) => void)
    | undefined;
  const withPipelinePreparationErrors = (
    action: () => void,
    onPending?: (completion: PipelinePreparationCompletion | undefined) => void,
  ): void => {
    const previous = candidatePipelineErrorScope;
    const previousPending = candidatePipelinePending;
    candidatePipelineErrorScope = true;
    candidatePipelinePending = onPending ?? previousPending;
    try {
      action();
    } finally {
      candidatePipelineErrorScope = previous;
      candidatePipelinePending = previousPending;
    }
  };
  const prepareMaterialProgram = (id: string): boolean => {
    const ready = getShader().prepareMaterialArtifact(id, candidatePipelinePending);
    if (!ready.ok) throw ready.error;
    return ready.value;
  };
  const pipelineRequests = new WeakMap<
    RendererPipelineCacheState,
    MaterialPipelineRequestCache<RenderPipeline | PendingMaterialPipelineRequest>
  >();
  const getMaterialShaderPipelineFor = createMaterialPipelineBuilder(
    {
      currentPipelineState,
      internals,
      assets,
      getShader,
      currentMaterialShaderUvSetCounts,
      pipelineRequests,
      currentPipelineCacheState,
      currentBuildDevice,
      currentStandardProfile: () => activeProfile,
      preparedPipelineOwners,
    },
    resolveCachedMaterialShaderVariantSet,
    materialPipelineBuildable,
    prepareMaterialProgram,
    () => candidatePipelinePending,
    buildAndCachePipeline,
    getOrBuildPreparedStoragePipelineLayout,
    () => pipelineLibraryCollection.recordForCurrentDevice(),
  );
  const getMaterialShaderPipeline = (
    ...args: Parameters<typeof getMaterialShaderPipelineFor>[0]
  ): RenderPipeline | null => getMaterialShaderPipelineFor(args);
  let activeProfile = freezeRenderProfile(
    internals.options?.standardProfile ?? DEFAULT_STANDARD_PROFILE,
  );
  const selectProfile = createRenderProfileSelection();
  const selectedProfile = (device = internals.device) =>
    selectProfile.select(activeProfile, device);
  // Recovery prewarm and live draws must select the same material ABI.
  const getMaterialShaderArtifact: NonNullable<
    RenderSystemInternals['getMaterialShaderArtifact']
  > = (materialShaderId, options = {}) =>
    resolveRendererMaterialShaderArtifact(
      materialShaderId,
      getShader(),
      pipelineState?.gpuDrivenPbrPrograms,
      typeof options === 'boolean' || activeProfile.visibleSurface !== true
        ? options
        : { ...options, visibleSurface: options.pass !== 'shadow' && options.pass !== 'depth' },
      prepareMaterialProgram,
    );
  const pipelineEntries = new WeakMap<object, MaterialShaderPipelineEntry[]>();
  const getMaterialShaderPipelineEntryFor = (
    args: Parameters<typeof getMaterialShaderPipelineFor>[0],
    lookupOnly = false,
  ) => {
    return runGetMaterialShaderPipelineEntryFor(
      getMaterialShaderPipelineFor,
      getMaterialShaderArtifact,
      materialShaderPipelineSelections,
      pipelineEntries,
      args,
      lookupOnly,
    );
  };
  const getMaterialShaderPipelineEntry = (...args: Parameters<typeof getMaterialShaderPipeline>) =>
    getMaterialShaderPipelineEntryFor(args);
  const {
    prepareMaterialShaderPipeline,
    prepareMaterialShaderPipelineEntry,
    lookupMaterialShaderPipeline,
    lookupMaterialShaderPipelineEntry,
  } = candidateMaterialPipelineRequests(
    getMaterialShaderPipelineFor,
    getMaterialShaderPipelineEntryFor,
  );
  const buildPostProcessPipeline = createFullscreenPipelineBuilder({
    device: currentBuildDevice,
    adapter: getShaderModuleAdapter,
    nativeImmediate: internals.pack.createShaderModuleImmediate !== undefined,
    errorRegistry: internals.errorRegistry,
    viewLayout: () => currentPipelineState()?.viewBindGroupLayout,
    emptyLayout: currentEmptyPostProcessBgl,
    publishEmptyLayout: (layout) => {
      if (candidateBuildState !== undefined) candidateBuildState.emptyPostProcessBgl = layout;
      else emptyPostProcessBgl = layout;
    },
  });
  const viewportHits = createViewportHitRequests({
    warmup: internals.options?.viewportHitWarmup === true,
    device: () => internals.device,
    generation: () => activeDeviceScope.generation,
    shader: async (device, code) =>
      (
        await (internals.pack.createShaderModule ?? invokeDeviceCreateShaderModule)(device, {
          label: 'viewport-hit-proxy',
          code,
        })
      ).unwrap(),
    trackMeshes: (completion) => gpuStore.trackMeshSubmission(completion),
  });
  const renderKernel = createRenderKernelBridge(internals.options?.renderKernel);
  const baseRenderInternals: Partial<RenderSystemInternals> = {
    viewportHits,
    renderKernel,
    options: internals.options,
    get presentationOutput() {
      return ui?.owner.output;
    },
    renderWorld,
    ...(publicationInstances === undefined ? {} : { instanceCollections: publicationInstances }),
    get shaderRegistry() {
      return getShader();
    },
    get build() {
      return internals.bundler?.build;
    },
    ssrIdentity: internals.options?.ssrIdentity,
    captureReflectionFallbackReadback: internals.options?.captureReflectionFallbackReadback,
    shadowWorkload: internals.options?.shadowWorkload,
    get requestedStandardProfile() {
      return activeProfile;
    },
    get standardProfile() {
      return selectedProfile(currentBuildDevice());
    },
    standardPipeline:
      internals.options?.pipeline !== undefined
        ? resolvePremultipliedForwardPipeline(internals.options.pipeline)
        : standardPipeline,
    get featureHost() {
      return internals.featureHost;
    },
    setFeatureHost: (host) => {
      internals.featureHost = host;
    },
    shaderModuleFactory: renderShaderModuleFactory,
    immediateShaderModuleFactory,
    profiler: internals.options?.profiler,
    get resolvePipelineReference() {
      return internals.pack.instrumentation?.resolvePipelineReference;
    },
    get beforeSubmit() {
      return internals.pack.instrumentation?.beforeSubmit;
    },
    createShaderModule: (device, descriptor) =>
      internals.pack.createShaderModule === undefined
        ? Promise.resolve(invokeDeviceCreateShaderModule(device, descriptor))
        : internals.pack.createShaderModule(device, descriptor),
    get deviceScope() {
      return activeDeviceScope;
    },
    prepareSceneAddressCapacity: (scene, extent, current, capture) =>
      cameraViews.prepareAddressCapacity(scene, extent, current, capture),
    prepareSceneInputBindings: (scene, input, tables) =>
      cameraViews.prepareInputBindings(scene, input, tables),
    ...(internals.pack.instrumentation?.resolveSurfaceDevice === undefined
      ? {}
      : { resolveSurfaceDevice: internals.pack.instrumentation.resolveSurfaceDevice }),
    outputColorSpace: internals.outputColorSpace,
    get deviceGeneration() {
      return activeDeviceScope.generation;
    },
    getWaterMaterialFramePublication: (viewIdentity, frameGeneration, deviceGeneration) => {
      const feature = waterInfoFeature();
      return feature === undefined
        ? undefined
        : waterInfoFramePublicationForRenderer(
            feature,
            viewIdentity,
            frameGeneration,
            deviceGeneration,
          );
    },
    getWaterMaterialFrameBindings: (input) => {
      const device = internals.device;
      const feature = waterInfoFeature();
      if (feature === undefined) return undefined;
      const publication =
        input.waterInfoPublication ??
        waterInfoFramePublicationForRenderer(
          feature,
          input.viewIdentity,
          input.frameGeneration,
          input.deviceGeneration,
        );
      if (publication === undefined || pipelineState === null) return undefined;
      const waterInfoTextureViews = new Map<string, TextureView>();
      for (const target of publication.targets) {
        const view = input.waterInfoTextureViews.get(target.targetName);
        if (view !== undefined) waterInfoTextureViews.set(target.targetName, view);
      }
      const entries = getOrInit(waterMaterialFrameEntries, device as object, () => new Map());
      const key = JSON.stringify([
        input.viewIdentity,
        input.deviceGeneration,
        input.frameGeneration,
      ]);
      retirePreviousWaterFrames(
        key,
        input.frameGeneration,
        renderWorld,
        device,
        internals,
        entries,
      );
      const cached = entries.get(key);
      const reuseOwnedWaterFrameBindings = () =>
        cached !== undefined &&
        input.waterMeshDrawsOwned === true &&
        isOwnedWaterMeshAdmissionUploadClosure(input.waterMeshDraws) &&
        cached.publication === publication &&
        cached.waterMeshDrawUploads === input.waterMeshDraws &&
        cached.pipelineState === pipelineState &&
        cached.viewOriginM[0] === input.viewOriginM[0] &&
        cached.viewOriginM[1] === input.viewOriginM[1] &&
        cached.viewOriginM[2] === input.viewOriginM[2] &&
        waterMaterialFrameTargetsMatch(cached.bindings, waterInfoTextureViews)
          ? cached.bindings
          : undefined;
      const ownedBindings = reuseOwnedWaterFrameBindings();
      if (ownedBindings !== undefined) return ownedBindings;
      const mergeWaterMeshDraws = () => {
        const map = new Map<string, (typeof input.waterMeshDraws)[number]>(cached?.waterMeshDraws);
        const publishedBodyKeys = new Set(publication.waveUploadPlan.bodyIndices.keys());
        const meshBodyPublished = (bodyKey: string) =>
          runMeshBodyPublished(publication, publishedBodyKeys, waterInfoTextureViews, bodyKey);
        const admitted: (typeof input.waterMeshDraws)[number][] = [];
        for (const draw of input.waterMeshDraws) {
          if (
            !meshBodyPublished(draw.bodyGuid) ||
            !draw.transitionTargets.every((target) => meshBodyPublished(target.bodyGuid))
          )
            continue;
          admitted.push(draw);
          const previous = map.get(draw.drawKey);
          if (previous !== undefined && !sameWaterMeshDraw(previous, draw))
            throw new RangeError(
              `WaterMesh draw ${draw.drawKey} changed contents within one view frame`,
            );
          map.set(draw.drawKey, draw);
        }
        return { map, admitted };
      };
      let waterMeshDraws: Map<string, (typeof input.waterMeshDraws)[number]>;
      let admittedWaterMeshDraws: (typeof input.waterMeshDraws)[number][];
      try {
        ({ map: waterMeshDraws, admitted: admittedWaterMeshDraws } = mergeWaterMeshDraws());
      } catch (cause) {
        internals.errorRegistry.fire(
          RhiError.runtimeFailure(
            'stable WaterMesh draw records for one view frame',
            'publish the complete immutable owner/bucket draw set before recording the first pass',
            {
              error: {
                code: 'water-material-frame-draw-set-invalid',
                message: cause instanceof Error ? cause.message : String(cause),
              },
            },
          ),
        );
        return undefined;
      }
      const drawSetComplete =
        cached !== undefined &&
        cached.publication === publication &&
        cached.pipelineState === pipelineState &&
        cached.viewOriginM[0] === input.viewOriginM[0] &&
        cached.viewOriginM[1] === input.viewOriginM[1] &&
        cached.viewOriginM[2] === input.viewOriginM[2] &&
        admittedWaterMeshDraws.every((draw) => cached.waterMeshDraws.has(draw.drawKey));
      const cachedBindings =
        cached === undefined
          ? undefined
          : selectWaterMaterialFrameTargets(cached.bindings, waterInfoTextureViews);
      if (drawSetComplete && cachedBindings !== undefined)
        return cachedBindings.size === 0 ? undefined : cachedBindings;
      return prepareWaterFrameBindingCohorts(
        publication,
        internals,
        waterMaterialFrameSamplers,
        device,
        waterInfoTextureViews,
        waterMeshDraws,
        input,
        waterMaterialFrameLayout,
        key,
        cached,
        entries,
        pipelineState,
      );
    },
    invalidateShaderModule: (label: string) => {
      if (
        requiredFullscreenPostProcesses.some(
          (entry) => postProcessShaderModuleLabel(entry) === label,
        )
      )
        return;
      activeShaderState.sharedShaderModuleAdapter?.invalidateModule(label);
    },
    get viewportOutput() {
      return internals.viewportOutput ?? internals.options?.viewportOutput;
    },
    getPipelineState: () => pipelineState,
    get standardClusterAbi() {
      return pipelineState?.standardClusterAbi;
    },
    assets,
    get gpuStore() {
      return gpuStore;
    },
    get dynamicTextureStore() {
      return dynamicTextureStore;
    },
    errorRegistry: internals.errorRegistry,
    healthRegistry: internals.healthRegistry,
    getMaterialPipelineRequestInspection: () => {
      const requests = pipelineRequests.get(currentPipelineCacheState());
      return {
        hits: requests?.hits ?? 0,
        misses: requests?.misses ?? 0,
        keyCharacters: requests?.keyCharacters ?? 0,
      };
    },
    getMaterialShaderPipeline,
    getMaterialShaderPipelineEntry,
    prepareMaterialShaderPipeline,
    prepareMaterialShaderPipelineEntry,
    lookupMaterialShaderPipeline,
    lookupMaterialShaderPipelineEntry,
    withPipelinePreparationErrors,
    getMaterialShaderBindingContract,
    getFeatureShaderSource: (identifier) =>
      resolveFeatureShaderSource(getShader(), internals.device, identifier),
    getMaterialShaderArtifact,
    getParamSchema,
    getMaterialBindGroupLayout,
    lookupMaterialBindGroupLayout,
    metrics,
    buildPostProcessPipeline,
    getRenderTargetPhysical: renderTargetHost.getPhysicalTarget,
    ownedRenderTargets: renderTargetHost,
    markRenderTargetSubmitted: renderTargetHost.markTargetSubmitted,
    stageRenderTargetWrite: renderTargetHost.stageRenderTargetWrite,
    resolveRenderTargetTextureSource: renderTargetHost.resolveRenderTargetTextureSource,
    externalTextures: externalTextureHost,
    encodeRenderTargetReadbacks: renderTargetHost.encodePendingReadbacks,
    get hasFramebufferSnapshotTarget() {
      return hasFramebufferSnapshotTarget;
    },
    encodeFramebufferSnapshots: renderTargetHost.encodeFramebufferSnapshots,
    get volumetricFogShaders() {
      return volumePreparation.sources(activeDeviceScope);
    },
    requestVolumetricFogPrograms: () => volumePreparation.request(activeDeviceScope),
  };
  const renderInternals = forwardInternalsProps<RenderSystemInternals>(
    baseRenderInternals,
    internals as unknown as Record<string, unknown>,
    [
      'canvas',
      'featureHost',
      'device',
      'observationFrameId',
      'observationCaptureOwner',
      'observationCaptureDomains',
      'lodSelectionReadbackDemanded',
      'linearObservationDemanded',
      'context',
      'debugOverlay',
      'growMeshSsbo',
      'meshSsboState',
      'ssrShaders',
      'depthPyramidShaders',
      'standardSceneShaders',
      'atmosphereShaders',
    ],
    [
      'observationGraphGeneration',
      'gpuPassTimingSession',
      'gpuPassTimingCapture',
      'renderPassCpuIdentityCapture',
      'gpuPassTimingSubmittedWork',
      'gpuPassTimingDeviceGeneration',
      'gpuPassTimingBeginReason',
    ],
  );
  const renderSystem: RendererState = createRendererState(renderInternals);
  const primaryOwner = viewOwnerOf(renderInternals);
  let uiOnlyFrame = false;
  if (ui !== undefined) renderInternals.deferFinalDisplayObservation = true;
  const cameraViews = createCameraViews(
    renderInternals,
    internals.options?.maxRenderShortSide,
    () => publicationReceiver?.borrowAcceptedDemand(),
  );
  cameraViewsForTargetPromotion = cameraViews;
  attachGpuPassTimingSession(internals, gpuPassTimingSession);
  registerStandardPostProcessBuiltins(renderSystem);
  // The Standard pipeline is the sole built-in graph owner. Feature plans are
  // projected into that graph directly; no second post-process registry is
  // installed for fullscreen producers.
  cameraViews.configureStandard(undefined);
  renderSystem.restorePostProcessResources();
  const attachedWorlds = new Set<World>();
  const attachedLeases = new Map<RenderReadLease, World>();
  const { lifecycle: dynamicGeometry, host: dynamicGeometryHost } =
    createRendererDynamicGeometryController(
      {
        attachedWorlds,
        getGpuStore: () => gpuStore,
        currentGeneration: () => activeDeviceScope.generation,
        renderSystem: cameraViews,
        capturePipelinePreparation: (input) =>
          captureMeshPipelinePreparation({
            ...input,
            assets,
            capabilities: internals.device.caps,
            limits: internals.device.limits,
          }),
        prepareCandidatePipelines: (input, signal) =>
          cameraViews.prepareCandidatePipelines(input, signal),
      },
      internals.options?.dynamicGeometryMeshBudgetBytes,
    );
  const transformReleases = new Map<World, () => void>();
  let frameId = 0;
  let latestPublicationRevision = 0;
  // Caller-owned receipts remain observable; Renderer does not retain every submitted receipt.
  const issuedReceipts = new WeakSet<FrameReceipt>();
  const receiptTimings = new WeakMap<FrameReceipt, Promise<VolumeTimingObservation>>();
  let latestReceipt: FrameReceipt | undefined;
  let latestLodObservation: RendererReceiptLodCaptureState | undefined;
  let pendingObservationDomains: readonly FrameObservationDomain[] | undefined;
  let linearObservationFormatTransitionArmed = false;
  const observationOwner = createRendererObservationCaptureOwner((error) => {
    internals.errorRegistry.fire(error);
  }, internals.options?.featureTextureReadbackBudgetBytes);
  const {
    observationCaptureOwner,
    stats: observationStats,
    receiptObservationBuffers,
    disposeOwnedObservationCaptures,
    disposeReceiptObservationCaptures,
  } = observationOwner;
  internals.lossObserver.current = (detail) => {
    renderInternals.submittedPassNames = [];
    for (const continuation of frameContinuations.keys())
      continuation.terminate({ code: 'device-lost', detail });
    renderTargetHost.onDeviceLost();
    viewportHits.invalidate('device-generation');
    pendingObservationDomains = undefined;
    linearObservationFormatTransitionArmed = false;
    internals.lodSelectionReadbackDemanded = undefined;
    disposeReceiptObservationCaptures();
  };
  Object.assign(internals, { observationCaptureOwner });
  const staleObservationReceipt = (receipt: FrameReceipt): FrameReceiptStaleError | undefined =>
    disposed ||
    !issuedReceipts.has(receipt) ||
    internals.healthRegistry.getLastSnapshot().reason === 'device-lost' ||
    receipt.deviceGeneration !== activeDeviceScope.generation ||
    receipt.backendId !== internals.device.caps.backendKind
      ? new FrameReceiptStaleError({
          frameId: receipt.frameId,
          receiptGeneration: receipt.deviceGeneration,
          currentGeneration: activeDeviceScope.generation,
        })
      : undefined;
  const lodObservationValidity = (
    captureState: NonNullable<typeof latestLodObservation>,
    receipt: FrameReceipt,
  ): LodObservationCaptureValidity => ({
    isLatest: () =>
      latestLodObservation === captureState &&
      latestReceipt === receipt &&
      staleObservationReceipt(receipt) === undefined,
    isViewCurrent: (view) =>
      captureState.capture !== undefined &&
      cameraViews.isLodObservationViewCurrent(captureState.capture, view),
    isSourceAttached: (lease) => {
      if (lease.kind === 'publication')
        return (
          !disposed &&
          publicationReceiver?.acceptedRevision === lease.revision &&
          lease.resources.revision === lease.revision
        );
      const world = attachedLeases.get(lease.lease);
      return (
        world !== undefined &&
        world.identity === lease.worldIdentity &&
        lease.lease.worldIdentity === lease.worldIdentity &&
        lease.lease.generation === lease.generation
      );
    },
  });
  const terrainReceipts = createTerrainReceiptOwner(
    (receipt) => staleObservationReceipt(receipt) === undefined,
  );
  Object.defineProperty(internals, 'observationGraphGeneration', {
    configurable: true,
    get: () => observationOwner.expectedGraphGeneration,
    set: (generation: number | undefined) => {
      observationOwner.expectedGraphGeneration = generation;
    },
  });
  let surfaceReleased = false;
  let preparationActive = false;
  const preparationRejected = () =>
    err(
      new RendererContractFailureError(
        'draw',
        'one active Renderer preparation operation without interleaved resource mutation',
      ),
    );
  const fireUnavailable = (expected: string, hint: string): RhiError => {
    const error = RhiError.unavailable(expected, hint);
    internals.errorRegistry.fire(error);
    return error;
  };
  const drawReadinessError = (): RhiError | undefined => {
    if (ui !== undefined) return undefined;
    if (!readySettled)
      return fireUnavailable(
        'await renderer.initialization before calling renderer.draw(input)',
        'await renderer.initialization resolves once the manifest / pipeline / asset upload chain completes',
      );
    if (pipelineState !== null) return undefined;
    return fireUnavailable(
      'pipelineState built during Renderer.initialization',
      'await renderer.initialization resolved successfully; rebuild renderer or fix the upstream RhiError',
    );
  };
  const drawLifecycleError = (): RhiError | undefined => {
    if (disposed)
      return fireUnavailable(
        'renderer not disposed before calling renderer.draw(input)',
        'renderer.dispose() flipped the lifecycle latch; rebuild via createRenderer / Engine.create',
      );
    if (surfaceReleased)
      return RhiError.unavailable(
        'renderer surface restored before drawing',
        'call renderer.restoreSurface() after the temporary surface owner stops',
      );
    if (!(internals.canvas.width > 0 && internals.canvas.height > 0))
      return RhiError.unavailable(
        'canvas drawing buffer has positive width and height before drawing',
        'restore a positive canvas width and height before retrying renderer.draw',
      );
    return runDrawHealthError(internals) ?? drawReadinessError();
  };
  function* prepareDraw(
    request: DrawRequest,
    isCurrent?: () => boolean,
  ): FramePreparation<Result<void | FrameReceipt, RhiError | RenderError>> {
    const publicationRequest = publicationDrawRequest(request);
    const frameRequest = frameDrawRequest(request);
    const requestError = runDrawRequestError(
      ui,
      publicationReceiver,
      frameRequest,
      publicationRequest,
    );
    if (requestError !== undefined) return err(requestError);
    const world =
      frameRequest === undefined || frameRequest.source === null
        ? undefined
        : attachedLeases.get(frameRequest.source);
    const readLease = frameRequest?.source ?? undefined;
    const worldError = runDrawWorldError(dynamicGeometryHost, world, frameRequest);
    if (worldError !== undefined) return err(worldError);
    const drawOptions =
      frameRequest === undefined
        ? publicationDrawOptions(publicationRequest as PublishedRenderFrameInput)
        : frameDrawOptions(frameRequest);
    const requestedProfileFrame = captureDrawOwnerProfileFrame(drawOptions);
    const activeProfileSession = activeRenderProfileSession(
      undefined,
      renderWorld,
      internals.options?.profiler,
    );
    const profileFrame =
      requestedProfileFrame !== undefined &&
      activeProfileSession?.captureId === requestedProfileFrame.captureId
        ? requestedProfileFrame
        : undefined;
    const lifecycleError = drawLifecycleError();
    if (lifecycleError !== undefined) return err(lifecycleError);
    // Configure context lazily on first draw (D-S1 single-point exemption)
    // through the RHI device scope.
    const contextConfigured =
      pipelineState === null
        ? ok(undefined)
        : ensureContextConfigured(internals, pipelineState, internals.errorRegistry);
    if (!contextConfigured.ok) return contextConfigured;
    // w24 — facade-level try/catch produces Result.err on unexpected throw
    // (D-P6 dual-channel preserved: per-stage RhiError continues to fan out
    // through onError separately; the facade Result is the synchronous
    // summary AI users can ignore or branch on).
    try {
      return yield* submitDrawFrame(
        world,
        readLease,
        drawOptions,
        profileFrame,
        frameRequest,
        publicationRequest,
        isCurrent,
      );
    } catch (cause) {
      internals.renderPassCpuIdentityCapture = undefined;
      return drawFailure(cause);
    } finally {
      // Native video pixels have been consumed by synchronous queue copy calls.
      // Release them on every success/failure path, including direct publication users.
      publicationReceiver?.releaseVideoFrames();
    }
  }
  function submitViewportHitFrame(
    receipt: FrameReceipt,
    world: World | undefined,
    publicationRequest: PublishedRenderFrameInput | undefined,
  ): void {
    if (viewportHits.collecting) {
      const owner = cameraViews.currentOwner;
      viewportHits.submit(
        receipt,
        owner.frameState,
        world?.identity,
        publicationRequest?.publication.revision,
        publicationRequest?.displayFrameId,
      );
    }
  }

  function* submitDrawFrame(
    world: World | undefined,
    readLease: RenderReadLease | undefined,
    drawOptions: DrawOptions,
    profileFrame: ProfileFrameToken | undefined,
    frameRequest: RenderFrameInput | undefined,
    publicationRequest: PublishedRenderFrameInput | undefined,
    isCurrent: (() => boolean) | undefined,
  ): FramePreparation<Result<void | FrameReceipt, RhiError | RenderError>> {
    const frameInputPresent = () => frameRequest !== undefined || publicationRequest !== undefined;
    const isFrameRequest = frameInputPresent();
    let publication:
      | {
          readonly publication: PreparedRenderPublication;
          readonly receiver: RenderPublicationReceiver;
        }
      | undefined;
    if (publicationRequest !== undefined && publicationReceiver !== undefined) {
      const accepted = publicationReceiver.accept(publicationRequest.publication, assets);
      if (!accepted.ok) return accepted;
      publication = {
        publication: withFeatureSourceFeedback(accepted.value, publicationRequest),
        receiver: publicationReceiver,
      };
    }
    const restoreFrameSurfaceInput = () => {
      const directSurfaceInput = world === undefined ? undefined : surfaceDynamicInputOf(world);
      const capturedSurfaceInput =
        directSurfaceInput === undefined
          ? undefined
          : captureSurfaceDynamicInput(directSurfaceInput, world?.identity);
      if (capturedSurfaceInput !== undefined && !capturedSurfaceInput.ok)
        return err(
          new RenderPublicationError({
            reason: 'shape',
            subject: capturedSurfaceInput.error.message,
          }),
        );
      if (
        publication !== undefined ||
        directSurfaceInput !== undefined ||
        surfaceInputReceiver.active
      ) {
        const restored = surfaceInputReceiver.restore(
          publication === undefined
            ? capturedSurfaceInput?.value
            : publication.publication.packet.surfaceDynamicInputs?.[0],
          activeDeviceScope.generation,
          publication?.publication.resources.identity,
        );
        if (!restored.ok)
          return err(
            new RenderPublicationError({ reason: 'shape', subject: restored.error.message }),
          );
        publishSurfaceDynamicInput(renderWorld, restored.value);
        if (publication !== undefined)
          publicationRequest?.onPublicationAccepted?.(publication.publication.packet);
      }

      return undefined;
    };
    const surfaceFailure = restoreFrameSurfaceInput();
    if (surfaceFailure !== undefined) return surfaceFailure;
    hasFramebufferSnapshotTarget = renderTargetHost.beginFrame();
    externalTextureHost.beginFrame();
    const selectFrameTimingRequest = () => {
      const timingRequested =
        isFrameRequest &&
        (profileFrame !== undefined || internals.options?.captureGpuTimings === true);
      return timingRequested;
    };
    const timingRequested = selectFrameTimingRequest();
    const volumeTimingCapture = createVolumeTimingCapture(timingRequested);
    if (isFrameRequest)
      beginObservationFrame(
        internals,
        renderWorld,
        frameId + 1,
        activeDeviceScope.generation,
        pendingObservationDomains,
        profileFrame,
      );
    const profileSession = activeRenderProfileSession(
      undefined,
      renderWorld,
      internals.options?.profiler,
    );
    const uiFrameId =
      profileSession === undefined
        ? stageScreenUi(frameRequest?.source === null, drawOptions)
        : runProfiledRenderPhase(profileSession, 'stage-inputs', () =>
            stageScreenUi(frameRequest?.source === null, drawOptions),
          );
    viewportHits.discardFrame();
    const submitted = uiOnlyFrame
      ? yield* prepareRenderFrame({
          world: renderWorld,
          device: internals.device,
          frameId: uiFrameId,
          rendererInternals: renderInternals,
          isCurrent,
          shared: true,
        })
      : yield* cameraViews.prepareSubmission(
          world,
          drawOptions,
          readLease,
          volumeTimingCapture,
          publication,
          isCurrent,
        );
    const observationFrameNumber = internals.observationFrameId;
    internals.observationFrameId = undefined;
    internals.observationCaptureDomains = undefined;
    internals.gpuPassTimingDeviceGeneration = undefined;
    if (!submitted) {
      cloudAdoption.discard();
      return err(unsubmittedFrameError(volumeTimingCapture, observationFrameNumber));
    }
    internals.gpuPassTimingSubmittedWork = undefined;
    const reflectionFallbackCompletion = uiOnlyFrame
      ? undefined
      : cameraViews.currentOwner.frameState.reflectionFallbackCompletion;
    const receiptFrameId = isFrameRequest ? ++frameId : undefined;
    // The receipt, frame credit and generation fence read the one published submission.
    const {
      completion: queueCompletion,
      creditCompletion: unheldQueueCompletion,
      generation: receiptGeneration,
    } = renderSubmission(renderWorld);
    if (queueCompletion === undefined)
      throw new Error('A submitted frame publishes its GPU completion to its Render World');
    watchQueueCompletion(queueCompletion, receiptFrameId, receiptGeneration);
    gpuStore.trackMeshSubmission(queueCompletion);
    internals.pack.instrumentation?.onFrameBoundary?.();
    if (receiptFrameId === undefined) {
      cloudAdoption.reset();
      const cleanupFailure = disposeOwnedObservationCaptures(
        observationOwner.discardFrame(uiFrameId),
      );
      renderTargetHost.onFrameSubmitted(
        queueCompletion.then(() => ({ ok: true, value: undefined }) as const),
      );
      if (cleanupFailure !== undefined) return err(cleanupFailure);
      return ok(undefined);
    }
    const issue = () =>
      issueFrameReceipt(
        receiptFrameId,
        receiptGeneration,
        queueCompletion,
        reflectionFallbackCompletion,
        unheldQueueCompletion,
        profileFrame,
        publicationRequest?.onFeatureSourceCompleted,
      );
    const receipt =
      profileSession === undefined
        ? issue()
        : runProfiledRenderPhase(profileSession, 'submission/receipt-issue', issue);
    submitViewportHitFrame(receipt, world, publicationRequest);
    if (timingRequested && gpuPassTimingOptions === undefined) {
      receiptTimings.set(
        receipt,
        volumeTimingCapture?.observation() ??
          Promise.resolve({
            status: 'unavailable',
            reason: 'timestamp capture is unavailable on this device',
          }),
      );
    }
    issuedReceipts.add(receipt);
    terrainReceipts.register(receipt, uiOnlyFrame ? [] : cameraViews.terrainSections());
    if (!uiOnlyFrame)
      dynamicGeometryHost.publishDynamicGeometry(receipt, world, frameRequest?.fixedStep);
    cameraViews.recordClusterWorkReceiptForConformance({
      observationFrameId: receipt.frameId,
      publicReceiptFrameId: receipt.frameId,
      deviceGeneration: receipt.deviceGeneration,
      presentation: receipt.presentation,
      completed: receipt.completed,
    });
    return ok(receipt);
  }
  const createVolumeTimingCapture = (timingRequested: boolean): GpuTimingCapture | undefined => {
    if (!timingRequested || gpuPassTimingOptions !== undefined) return undefined;
    const createdTiming = GpuTimingCapture.create(internals.device);
    return createdTiming.ok ? createdTiming.value : undefined;
  };
  /** Select a UI-only frame when no scene can draw, then publish its immutable preparation inputs. */
  const stageScreenUi = (sceneAbsent: boolean, drawOptions: DrawOptions): number => {
    const frame = internals.observationFrameId ?? 0;
    uiOnlyFrame = ui !== undefined && (sceneAbsent || !readySettled || pipelineState === null);
    if (ui === undefined) return frame;
    renderWorld.insertResource<SurfaceUiInput>(RenderSurfaceUiInput, {
      frame,
      sampleTimeMs: (drawOptions.sampleTimeSeconds ?? 0) * 1000,
      width: internals.canvas.width,
      height: internals.canvas.height,
      colorSpace: internals.outputColorSpace.report.effective,
      captureEncodedOutput:
        uiFormats.storage === uiFormats.view &&
        pendingObservationDomains?.includes('final-display') === true,
    });
    return frame;
  };
  const unsubmittedFrameError = (
    volumeTimingCapture: GpuTimingCapture | undefined,
    frameNumber: number | undefined,
  ): RhiError | RenderError => {
    internals.renderPassCpuIdentityCapture = undefined;
    const cleanupFailure = disposeOwnedObservationCaptures(
      observationOwner.discardFrame(frameNumber),
    );
    volumeTimingCapture?.discard();
    if (cleanupFailure !== undefined) return cleanupFailure;
    const invalidMotionBlur = cameraViews.currentOwner.recorded.motionBlurInvalidParams;
    if (invalidMotionBlur !== undefined) return invalidMotionBlur;
    return new RendererContractFailureError(
      'draw',
      'the Standard render owner did not submit a command buffer; inspect Renderer error events and recover the owning frame path',
    );
  };
  // Submission succeeded, so a rejected completion leaves this generation's
  // GPU work unconfirmed. Do not retire the device scope here: a completion
  // failure is not proof of device loss. Health and continuations own admission.
  const watchQueueCompletion = (
    queueCompletion: Promise<unknown>,
    receiptFrameId: number | undefined,
    receiptGeneration: number,
  ): void => {
    void Promise.resolve(queueCompletion).catch((cause: unknown) => {
      if (
        disposed ||
        receiptGeneration !== activeDeviceScope.generation ||
        internals.healthRegistry.getLastSnapshot().reason !== 'alive'
      )
        return;
      const failure = completeFrameFailure(receiptFrameId, receiptGeneration, cause, { cause });
      // Seal the first cause before a health listener can dispose/rebuild.
      for (const [continuation, pending] of frameContinuations) {
        if (pending.deviceGeneration === receiptGeneration)
          continuation.terminate({ code: 'internal-fault', detail: failure });
      }
      internals.healthRegistry.fire({
        reason: 'internal-fault',
        recoverable: false,
        detail: {
          message: 'submitted queue completion failed; dispose and recreate this Renderer',
        },
      });
      internals.errorRegistry.fire(failure);
    });
  };
  const receiptEditorAssistance = (
    presentation: FrameReceipt['presentation'],
    frameId: number,
    deviceGeneration: number,
  ) => {
    return presentation !== 'ready' || uiOnlyFrame
      ? undefined
      : editorAssistancePresentation(featureHostResult.value)?.bindReceipt(
          renderSubmission(renderWorld).frame,
          { frameId, deviceGeneration },
        );
  };
  const pendingFramePreparations = () => {
    const shaderState = currentShaderState();
    // Optional GI can prepare behind a ready direct picture. Its completion is
    // observable without delaying draw or changing that submitted presentation.
    const pending = [
      internals.device.pipelineLibrary?.pendingRuntimeCompilation?.(),
      gpuStore.pendingCubemapCompletion(),
      volumePreparation.pendingCompletion(activeDeviceScope),
      preparedPipelineOwners.get(currentPipelineCacheState())?.pendingCompletion(),
      shaderState.shaderInstance?.pendingTemplatePreparations(),
      shaderState.shaderInstance?.pendingMaterialPreparations(),
      shaderState.sharedShaderModuleAdapter?.pendingCompletion(),
      shaderState.sharedImmediateShaderModuleAdapter?.pendingCompletion(),
    ].filter((value) => value !== undefined);
    cameraViews.collectFieldPreparations(pending);
    return pending;
  };
  /** Publish the receipt of a submitted frame with its completion and observations. */
  const issueFrameReceipt = (
    receiptFrameId: number,
    receiptGeneration: number,
    queueCompletion: Promise<unknown>,
    reflectionFallbackCompletion: Promise<unknown> | undefined,
    unheldQueueCompletion?: Promise<unknown>,
    profileFrame?: ProfileFrameToken,
    onFeatureSourceCompleted?: PublishedRenderFrameInput['onFeatureSourceCompleted'],
  ): FrameReceipt => {
    const passIdentityCapture = internals.renderPassCpuIdentityCapture;
    finalizeRenderPassCpuIdentityCapture({
      identityCapture: passIdentityCapture,
      passTimingCapture: internals.gpuPassTimingCapture,
      receiptFrameId,
    });
    internals.renderPassCpuIdentityCapture = undefined;
    const completion = settleFrameCompletion(
      receiptFrameId,
      receiptGeneration,
      queueCompletion,
      reflectionFallbackCompletion,
    );
    const continuation = createContinuationTerminator();
    const { presentation, presentationPendingReason } = submittedFramePresentation(
      uiOnlyFrame,
      cameraViews,
    );
    frameContinuations.set(continuation, {
      frameId: receiptFrameId,
      deviceGeneration: receiptGeneration,
      presentation,
      stages: observeFrameCompletionStages(queueCompletion, reflectionFallbackCompletion),
    });
    let gpuSettled = false;
    let preparationSettled = false;
    let preparationCompleted: FrameReceipt['preparationCompleted'];
    const completed: FrameReceipt['completed'] = raceFrameContinuation(
      completion,
      continuation,
      receiptFrameId,
      receiptGeneration,
    ).finally(() => {
      gpuSettled = true;
      if (preparationCompleted === undefined || preparationSettled)
        frameContinuations.delete(continuation);
    });
    const preparations = pendingFramePreparations();
    preparationCompleted =
      preparations.length === 0 && !presentationPendingReason?.code.includes('pipeline-preparation')
        ? undefined
        : raceFrameContinuation(
            Promise.all(preparations).then(
              (results) => {
                const failed = results.find((result) => !result.ok);
                return failed !== undefined && !failed.ok
                  ? err(completeFrameFailure(receiptFrameId, receiptGeneration, failed.error))
                  : ok(undefined);
              },
              (cause: unknown) =>
                err(completeFrameFailure(receiptFrameId, receiptGeneration, cause)),
            ),
            continuation,
            receiptFrameId,
            receiptGeneration,
          ).finally(() => {
            preparationSettled = true;
            if (gpuSettled) frameContinuations.delete(continuation);
          });
    const creditCompleted: FrameReceipt['creditCompleted'] =
      unheldQueueCompletion === undefined
        ? undefined
        : raceFrameContinuation(
            // Reflection fallback settlement consumes the held queue fence and
            // belongs to `completed`; credit follows the GPU work alone.
            settleFrameCompletion(
              receiptFrameId,
              receiptGeneration,
              unheldQueueCompletion,
              undefined,
            ),
            continuation,
            receiptFrameId,
            receiptGeneration,
          );
    const captureFrameReceiptObservations = () => {
      const captureFrame = observationCaptureOwner.consume(receiptFrameId);
      const { captures } = captureFrame;
      const receiptGraphGeneration =
        internals.observationGraphGeneration ??
        (uiOnlyFrame ? 0 : viewGraphGeneration(cameraViews.currentOwner));
      if (linearObservationFormatTransitionArmed && presentation === 'pending') {
        if (captures.length > 0) {
          void completed.finally(() => {
            disposeOwnedObservationCaptures(captures);
          });
        }
        return {
          captureFrame,
          captures: [] as typeof captures,
          observationDomains: Object.freeze([]) as readonly FrameObservationDomain[],
          receiptGraphGeneration,
        };
      }
      linearObservationFormatTransitionArmed = false;
      const observationDomains =
        pendingObservationDomains === undefined && captures.length === 0
          ? undefined
          : Object.freeze([...new Set(captures.map((capture) => capture.domain))]);
      if (presentation !== 'pending' || captures.length > 0) {
        pendingObservationDomains = undefined;
      }
      return { captureFrame, captures, observationDomains, receiptGraphGeneration };
    };
    const { captureFrame, captures, observationDomains, receiptGraphGeneration } =
      captureFrameReceiptObservations();
    const editorAssistance = receiptEditorAssistance(
      presentation,
      receiptFrameId,
      receiptGeneration,
    );
    const configurationRevision = uiOnlyFrame ? undefined : cameraViews.configurationRevision;
    const createSubmittedFrameReceipt = () => {
      const receipt = Object.freeze({
        ...(editorAssistance === undefined ? {} : { editorAssistance }),
        frameId: receiptFrameId,
        ...(configurationRevision === undefined ? {} : { configurationRevision }),
        ...(profileFrame === undefined ? {} : { profileFrame }),
        ...(profileFrame === undefined || passIdentityCapture === undefined
          ? {}
          : {
              renderPassCpuIdentities: Object.freeze([...passIdentityCapture.entries]),
              renderPassCpuIdentitiesComplete: passIdentityCapture.complete,
            }),
        deviceGeneration: receiptGeneration,
        presentation,
        ...(presentationPendingReason === undefined ? {} : { presentationPendingReason }),
        ...(observationDomains === undefined ? {} : { observationDomains }),
        backendId: internals.device.caps.backendKind,
        graphGeneration: receiptGraphGeneration,
        ...(uiOnlyFrame ||
        cameraViews.active ||
        primaryOwner.frameState.lastSuccessfulBarrelDistortion === undefined
          ? {}
          : { barrelDistortion: primaryOwner.frameState.lastSuccessfulBarrelDistortion }),
        completed,
        ...(preparationCompleted === undefined ? {} : { preparationCompleted }),
        ...(creditCompleted === undefined ? {} : { creditCompleted }),
        ...(internals.options?.shadowWorkload !== true
          ? {}
          : {
              shadowWorkload: captureShadowWorkload(
                {
                  frameId: receiptFrameId,
                  deviceGeneration: receiptGeneration,
                  graphGeneration: receiptGraphGeneration,
                },
                cameraViews.lastLodObservationCapture,
                uiOnlyFrame,
              ),
            }),
      });
      return receipt;
    };
    const receipt = createSubmittedFrameReceipt();
    cloudAdoption.observe(
      uiOnlyFrame ? undefined : renderInternals.rendererFrameNumber,
      renderSubmission(renderWorld).accepted,
      receipt,
    );
    renderTargetHost.onFrameSubmitted(completed, receipt, renderSubmission(renderWorld).accepted);
    latestReceipt = receipt;
    latestPublicationRevision = publicationReceiver?.acceptedRevision ?? 0;
    latestLodObservation = {
      receipt,
      capture: cameraViews.lastLodObservationCapture,
      draws: captureMaterialDraws(cameraViews.lastLodObservationCapture),
    };
    const readCaptures =
      captures.length > 0
        ? observationOwner.registerReceiptReads(receipt, captureFrame)
        : undefined;
    runDeliverFeatureSourceCompletion(
      onFeatureSourceCompleted,
      observationCaptureOwner,
      receipt,
      completed,
      readCaptures,
      internals,
    );
    internals.featureHost?.deliverFrameReceipt(receipt, (identity) =>
      (async () => {
        const completion = await completed;
        if (!completion.ok) return completion;
        if (readCaptures === undefined) return ok([]);
        const read = await readCaptures();
        if (!read.ok) return read;
        const own = read.value.captures.filter(
          ({ capture }) => capture.featureTexture?.featureIdentity === identity,
        );
        if (own.length === 0) return ok([]);
        return projectReceiptColorObservations(
          receipt,
          own,
          ['feature-texture'],
          internals.device.caps.backendKind,
          read.value.graphGenerations,
        );
      })(),
    );
    timingObservationStore?.register(receipt, gpuPassTimingSource());
    return receipt;
  };

  const gpuPassTimingSource = (): (() => Promise<GpuPassTimingObservation>) | undefined => {
    const passTimingCapture = uiOnlyFrame ? undefined : internals.gpuPassTimingCapture;
    if (passTimingCapture !== undefined)
      return () => projectGpuPassTimingCapture(passTimingCapture, failedGpuPassTimingObservation);
    const timingBeginReason = uiOnlyFrame ? undefined : internals.gpuPassTimingBeginReason;
    if (gpuPassTimingUnavailable === undefined && timingBeginReason === undefined) return undefined;
    return async (): Promise<GpuPassTimingObservation> =>
      gpuPassTimingUnavailable ??
      failedGpuPassTimingObservation(timingBeginReason as GpuPassTimingError);
  };
  const drawFailure = (cause: unknown): Result<never, RhiError | RenderError> => {
    const frameNumber = internals.observationFrameId;
    internals.observationFrameId = undefined;
    internals.observationCaptureDomains = undefined;
    internals.gpuPassTimingDeviceGeneration = undefined;
    const cleanupFailure = disposeOwnedObservationCaptures(
      observationOwner.discardFrame(frameNumber),
    );
    if (cleanupFailure !== undefined) return err(cleanupFailure);
    if (cause instanceof RendererOperationError) return err(cause);
    if (cause instanceof CameraViewInvalidError) return err(cause);
    if (cause instanceof ProjectedDecalInvalidError) return err(cause);
    const e = recordFailureError(cause);
    internals.errorRegistry.fire(e);
    return err(e);
  };
  const receiptObservers = createRendererReceiptObservers(
    {
      staleObservationReceipt,
      gpuPassTimingOptions,
      timingObservationStore,
      observeTiming,
      currentGeneration: () => activeDeviceScope.generation,
      backendKind: () => internals.device.caps.backendKind,
      observationOwner,
      latestLodObservation: () => latestLodObservation,
      latestReceipt: () => latestReceipt,
      lodObservationValidity,
      renderTargetHost,
      receiptTimings,
      isCaptureGenerationCurrent: () => internals.pack.instrumentation?.isCaptureGenerationCurrent,
      onLodOcclusionObserved: (included) => {
        if (included) internals.lodSelectionReadbackDemanded = true;
      },
    },
    () => cameraViews.currentOwner,
  );
  const renderer: RendererAssemblyImplementation = {
    setSurfaceDynamicInput(frame) {
      publishSurfaceDynamicInput(renderWorld, frame);
    },
    attach(world: World): RenderResult<RenderWorldLease, RenderError> {
      if (publicationReceiver !== undefined)
        return err(
          new RenderPublicationError({
            reason: 'identity',
            subject: 'publication Renderer has no World attachment',
          }),
        );
      const attached = this.attachScene(world);
      if (!attached.ok) {
        return err(new RendererContractFailureError('attach', attached.error.hint));
      }
      const lease = createRenderReadLease(world);
      const disposeRead = lease.dispose;
      lease.dispose = () => {
        disposeRead();
        if (attachedLeases.delete(lease) && ![...attachedLeases.values()].includes(world))
          this.detachScene(world);
      };
      attachedLeases.set(lease, world);
      return ok(lease);
    },
    ...dynamicGeometryHost,
    prepareTextureResidency: createTextureResidencyPreparer(
      attachedWorlds,
      () => gpuStore,
      () => internals.device,
    ),
    reservePublishedMeshTransfer: (bytes) =>
      reservePublishedMeshTransfer(publicationReceiver, bytes),
    preparePublishedMeshResidency: createPublishedMeshResidencyHost({
      assets,
      prepareCandidatePipelines: (input, signal) =>
        cameraViews.prepareCandidatePipelines(input, signal),
      receiver: publicationReceiver,
      getGpuStore: () => gpuStore,
      currentGeneration: () => activeDeviceScope.generation,
      completeUploads: () => {
        const failure = runDrawHealthError(internals);
        if (failure !== undefined) throw failure;
        const generation = activeDeviceScope.generation;
        const completed = internals.device.queue.onSubmittedWorkDone();
        watchQueueCompletion(completed, undefined, generation);
        return completed;
      },
      isCurrentFrame: (receipt) =>
        !uiOnlyFrame &&
        latestReceipt === receipt &&
        publicationReceiver?.acceptedRevision === latestPublicationRevision,
      recordStageLane: (resources, entity, handle) =>
        cameraViews.dynamicGeometryRecordStageLane(resources, entity, handle),
    }),
    prepareRenderTargetEnvironment: (target, faces, blurSigma) =>
      prepareTargetEnvironment({
        target,
        faces,
        blurSigma,
        targets: renderTargetHost,
        device: internals.device,
        scope: activeDeviceScope,
        factory: internals.pack.createShaderModule,
        environments: targetEnvironments,
      }),
    createRenderTarget: renderTargetHost.createRenderTarget,
    resizeRenderTarget: renderTargetHost.resizeRenderTarget,
    createRenderTargetTextureSource: renderTargetHost.createRenderTargetTextureSource,
    requestTargetReadback: renderTargetHost.requestTargetReadback,
    requestFramebufferSnapshot: renderTargetHost.requestFramebufferSnapshot,
    destroyRenderTarget: renderTargetHost.destroyRenderTarget,
    importTexture: externalTextureHost.importTexture,
    requestViewportHit(request, signal) {
      if (disposed || surfaceReleased)
        return Promise.resolve({ kind: 'unavailable', reason: 'renderer' });
      if (internals.healthRegistry.getLastSnapshot().reason === 'device-lost')
        return Promise.resolve({ kind: 'stale', reason: 'device-generation' });
      if (publicationReceiver !== undefined) return viewportHits.request(request, signal);
      for (const world of attachedWorlds)
        if (world.identity === request.worldIdentity) return viewportHits.request(request, signal);
      return Promise.resolve({ kind: 'stale', reason: 'world-or-request' });
    },
    nativeDevice: externalTextureHost.nativeDevice,
    setProfile: (profile: RenderProfile): RenderResult<void, RenderError> =>
      setRendererProfile(
        internals,
        cameraViews,
        selectProfile,
        () => activeProfile,
        (next) => {
          activeProfile = next;
        },
        profile,
      ),
    setOutputColorSpace: (colorSpace: OutputColorSpace): RenderResult<void, RenderError> =>
      setRendererOutputColorSpace(internals, pipelineState, colorSpace),
    setViewportOutput: (mode) =>
      setRendererViewportOutput(internals, cameraViews, selectedProfile, mode),
    getViewportOutput: () => getRendererViewportOutput(internals, cameraViews, selectedProfile),
    inspectLodOcclusion() {
      internals.lodSelectionReadbackDemanded = true;
      const inspected = cameraViews.currentOwner;
      return {
        lodOcclusion: inspected.lod.cell?.value(),
        gpuDriven: inspected.gpuDriven.inspect(inspected.skin.paletteUploadBytes),
      };
    },
    bounds: (world, entity) => (disposed ? undefined : cameraViews.bounds(world, entity)),
    currentDeviceGeneration: () => activeDeviceScope.generation,
    inspect(options): RenderInspection {
      const library = internals.device.pipelineLibrary;
      pipelineLibraryCollection.update(
        options?.pipelineLibraryCollection,
        internals.device,
        activeDeviceScope,
      );
      const exported = exportPipelineLibraryForInspection(library, options);
      const inspected = cameraViews.currentOwner;
      const fields = options?.fields;
      const want = (...names: readonly (keyof RenderInspection)[]) =>
        inspectionSelects(fields, ...names);
      const health = internals.healthRegistry.getLastSnapshot();
      const deviceLost = health.reason === 'device-lost';
      const state = projectRendererInspectionState(
        disposed,
        deviceLost,
        health.reason === 'internal-fault' || (!readySettled && ui === undefined),
      );
      const pointShadow = want('pointShadow')
        ? projectPointShadowInspection(
            inspected.frameState.submittedInspection,
            getShader().materialShaderManifestEntries(),
          )
        : undefined;
      const generation = activeDeviceScope.generation;
      const inspectDeviceFields = () => ({
        ...(want('profile') ? { profile: selectedProfile() } : {}),
        ...(want('capabilities', 'limits', 'deviceInfo')
          ? inspectDeviceCapabilities(internals.device, generation, want('deviceInfo'))
          : {}),
        ...(want('frame')
          ? {
              frame: inspectFrameCompletionContinuations(frameId, generation, frameContinuations),
            }
          : {}),
        ...(want('barrelDistortion')
          ? {
              barrelDistortion: viewBarrelDistortion(
                disposed || deviceLost || surfaceReleased ? undefined : inspected,
                frameId,
                generation,
              ),
            }
          : {}),
        ...(want('features', 'featureDiagnostics', 'featureHost', 'cloudLayer')
          ? projectRendererFeatureInspection(
              internals.featureHost,
              health.reason === 'alive' && !disposed
                ? (view) => cloudAdoption.read(view, generation)
                : undefined,
              fields,
            )
          : {}),
        ...projectRenderViewInspection(inspected, deviceLost, fields),
        ...(want('dynamicGeometry') ? { dynamicGeometry: dynamicGeometry.inspect() } : {}),
        ...(want('meshResidency')
          ? { meshResidency: inspectPublishedMeshResidency(publicationReceiver, gpuStore) }
          : {}),
        ...(want('textureGeneration')
          ? { textureGeneration: gpuStore.inspectTextureGenerators() }
          : {}),
        ...(want('extendedLighting')
          ? { extendedLighting: projectExtendedLightingInspection(extendedLightingState) }
          : {}),
      });
      const inspection = {
        ...(want('debugOverlay') ? debugOverlayInspectionField(renderWorld) : {}),
        ...projectViewportOutputInspectionField(
          internals,
          cameraViews,
          selectedProfile,
          want('viewportOutput'),
          (fields as readonly string[] | undefined)?.includes('viewportOutput') === true,
        ),
        ...(fields?.some((field) => field === 'shaderTemplates') === true
          ? { shaderTemplates: getShader().programTemplateInspection({ includePrograms: true }) }
          : {}),
        ...pipelineLibraryCollection.inspect(fields, internals.device, generation),
        ...projectRendererPipelineLibraryInspection(
          library,
          options,
          () => pipelineLibraryCollection.active(internals.device),
          backgroundPipelineLibraryState,
          exported,
        ),
        state,
        ...(want('views') ? { views: cameraViews.inspect() } : {}),
        ...(want('recovery') ? { recovery: recoveryInspection } : {}),
        ...(want('surface') ? { surface: surfaceReleased ? 'released' : 'available' } : {}),
        ...inspectDeviceFields(),
        ...(pointShadow === undefined ? {} : { pointShadow: Object.freeze({ ...pointShadow }) }),
        ...(want('perFramePassNames')
          ? { perFramePassNames: Object.freeze([...cameraViews.perFramePassNames]) }
          : {}),
        ...(want('recoveryEvidence')
          ? {
              recoveryEvidence: projectRecoveryEvidenceInspection(
                inspected,
                deviceLost,
                frameId,
                latestReceipt?.deviceGeneration,
              ),
            }
          : {}),
        ...(want('output', 'observation')
          ? projectRendererOutputFields({
              outputInspection: projectRendererOutputInspectionFromSurface({
                graph: deviceLost ? undefined : viewGraphInfo(inspected),
                surfaceReleased,
                pipelineState,
                rgba16floatRenderable: internals.device.caps.rgba16floatRenderable,
                colorSpace: internals.outputColorSpace.report,
                autoExposure: viewAutoExposure(inspected),
                standardLut: viewStandardLut(inspected),
                presentationProof: internals.context?.presentationProof,
              }),
              rgba16floatRenderable: internals.device.caps.rgba16floatRenderable,
              frameId,
              antialias: inspected.frameState.lastSuccessfulCameraAntialias,
              resourceStats: observationStats,
            })
          : {}),
      } as RenderInspection;
      return Object.freeze(
        options?.fields === undefined
          ? inspection
          : Object.fromEntries(options.fields.map((field) => [field, inspection[field]])),
      ) as RenderInspection;
    },
    get device(): RhiDevice {
      return internals.device;
    },
    // Keep engine-owned shader consumers on the exact backend pack selected
    // for this renderer. Importing a backend adapter again from a
    // feature glue module can produce a second bundled module instance whose
    // RAW_DEVICE_MAP does not contain this opaque RhiDevice handle.
    _internal_createShaderModule:
      internals.pack.createShaderModule ??
      ((device, desc) => invokeDeviceCreateShaderModule(device, desc)),
    _internal_setRenderOverlay(overlay) {
      if (overlay === undefined) {
        delete internals.debugOverlay;
      } else {
        internals.debugOverlay = overlay;
      }
    },
    assetRegistry: assets,
    initialization: ready,
    attachScene(world: World): Result<void, RhiError> {
      if (disposed) {
        return err(
          RhiError.unavailable(
            'renderer not disposed before attaching a World',
            'rebuild the renderer before attaching another World',
          ),
        );
      }
      if (attachedWorlds.has(world)) return ok(undefined);
      if (attachedWorlds.size !== 0)
        return err(
          RhiError.invalidDescriptor(
            'one active source World per Renderer',
            'Release the current source leases before attaching another World.',
          ),
        );
      try {
        transformReleases.set(world, registerRenderSourceSystems(world));
        attachedWorlds.add(world);
        return ok(undefined);
      } catch (cause) {
        const error = RhiError.runtimeFailure(
          'renderer.attach(world) installs derived-state systems once',
          'inspect the World schedule registration or derived-state system failure',
          {
            error: {
              code: 'unknown',
              message: cause instanceof Error ? cause.message : String(cause),
              ...(cause instanceof Error ? { name: cause.name } : {}),
            },
          },
        );
        internals.errorRegistry.fire(error);
        return err(error);
      }
    },
    levelSourceAccess: createLevelSourceAccess({
      assets,
      publicationReceiver,
      composition: () => renderInternals.sceneComposition,
      available: (world, lease) =>
        !disposed && attachedLeases.get(lease) === world && attachedWorlds.has(world),
      prepareViews: (group, current) => cameraViews.prepareInitialSourceViews(group, current),
    }),
    detachScene(world: World): void {
      if (!attachedWorlds.delete(world)) return;
      viewportHits.detachWorld(world.identity);
      dynamicGeometryHost.invalidateDynamicGeometryWorld(world);
      for (const [lease, leaseWorld] of attachedLeases) {
        if (leaseWorld === world) lease.dispose();
      }
      renderSystem.detachScene(world);
      cameraViews.detach(world);
      transformReleases.get(world)?.();
      transformReleases.delete(world);
    },
    observeCurrentFrame(options: FrameObservationOptions) {
      return observeViewFrame(cameraViews.currentOwner, options);
    },
    requestObservation(
      domains: readonly FrameObservationDomain[],
    ): RenderResult<void, RenderError> {
      const state = disposed ? 'disposed' : internals.healthRegistry.getLastSnapshot().reason;
      if (state === 'disposed' || state === 'device-lost') {
        return err(
          new RendererOperationError('renderer-state-invalid', {
            operation: 'request-observation',
            state,
          }),
        );
      }
      if (
        !Array.isArray(domains) ||
        domains.length === 0 ||
        domains.some((domain) => !isFrameObservationDomain(domain)) ||
        new Set(domains).size !== domains.length
      ) {
        return err(
          new RendererOperationError('frame-input-invalid', {
            operation: 'request-observation',
            cause: new RendererContractFailureError(
              'request-observation',
              'domains must be a non-empty set of supported observation domains',
            ),
          }),
        );
      }
      if (domains.includes('visible-surface') && activeProfile.visibleSurface !== true) {
        return err(
          new RendererContractFailureError(
            'request-observation',
            'enable the Standard visibleSurface profile before arming its observation',
          ),
        );
      }
      if (receiptObservationBuffers.size >= 4) {
        return err(
          new RendererContractFailureError(
            'request-observation',
            'four unread frame observations are retained; observe their receipts before requesting another',
          ),
        );
      }
      pendingObservationDomains = Object.freeze([...domains]);
      if (domains.includes('linear-hdr')) {
        if (
          !internals.linearObservationDemanded &&
          internals.device.caps.rg11b10ufloatRenderable &&
          internals.outputColorSpace?.alphaMode === 'opaque'
        ) {
          linearObservationFormatTransitionArmed = true;
        }
        internals.linearObservationDemanded = true;
      }
      return ok(undefined);
    },
    getCurrentGraphTarget: (name) => viewGraphTarget(cameraViews.currentOwner, name),
    requestGraphTargetCapture(request) {
      cameraViews.currentOwner.frameState.graphTargetCapture = request;
    },
    cancelGraphTargetCapture: cameraViews.cancelGraphTargetCapture,
    setGtaoExecutionOverrideForConformance: cameraViews.setGtaoExecutionOverride,
    armGtaoCandidatePreparationFailureForConformance:
      cameraViews.armGtaoCandidatePreparationFailureForConformance,
    setClusterWorkObservationForConformance: cameraViews.setClusterWorkObservationForConformance,
    clusterWorkObservationForConformance: cameraViews.clusterWorkObservationForConformance,
    clusterWorkFrameTraceForConformance: cameraViews.clusterWorkFrameTraceForConformance,
    setFeatureGraphTraceForConformance: cameraViews.setFeatureGraphTraceForConformance,
    featureGraphTraceForConformance: cameraViews.featureGraphTraceForConformance,
    get frustumStats() {
      return cameraViews.currentOwner.recorded.frustum;
    },
    get visibilityStats() {
      return cameraViews.currentOwner.recorded.visibility;
    },
    get renderScene() {
      return viewRenderScene(cameraViews.currentOwner);
    },
    get meshMaterialBindings() {
      return viewMeshMaterialBindings(cameraViews.currentOwner);
    },
    get perFramePassNames() {
      return cameraViews.perFramePassNames;
    },
    get bindGroupCounts() {
      return cameraViews.currentOwner.recorded.bindGroups;
    },
    configureStandard(config) {
      cameraViews.configureStandard(config);
    },
    renderFeatureDiagnostics() {
      return internals.featureHost?.diagnostics() ?? [];
    },
    async installRenderFeature(
      feature: RenderFeature<unknown>,
    ): Promise<RenderResult<void, RenderError>> {
      const failFeature = (stage: 'extract' | 'prepare') =>
        err(new RenderFeatureStageFailedError(feature.identity, -1, stage, 'registration'));
      const host = internals.featureHost;
      if (disposed || candidateBuildState !== undefined || host === undefined)
        return failFeature('extract');
      const missingCapability = feature.requiredCapabilities?.find(
        (capability) => internals.device.caps[capability] !== true,
      );
      if (missingCapability !== undefined)
        return err(
          new RenderFeatureCapabilityMissingError(feature.identity, host.size, missingCapability),
        );
      let nextRequiredFullscreenPostProcesses: typeof requiredFullscreenPostProcesses;
      try {
        nextRequiredFullscreenPostProcesses = collectRequiredFullscreenPostProcesses([
          ...host.features,
          feature,
        ]);
      } catch (cause) {
        internals.errorRegistry.fire(
          cause instanceof RhiError
            ? cause
            : new RhiError({
                code: 'internal-error',
                expected: 'fullscreen feature declarations are internally consistent',
                hint: 'repair the conflicting fullscreen identity/source declarations',
              }),
        );
        return failFeature('prepare');
      }
      const featureScope = activeDeviceScope;
      const featureDevice = internals.device;
      const featureCatalog = getShader();
      const featureAdapter = getShaderModuleAdapter();
      const generationIsCurrent = () =>
        !disposed &&
        featureScope.isAlive() &&
        featureScope === activeDeviceScope &&
        candidateBuildState === undefined;
      const warmupScope = featureScope.createChild('render-feature-shaders');
      const modules = new Map<string, ShaderModule>();
      warmupScope._adopt('shader', modules, (retained) => retained.clear());
      const retain = (label: string, module: ShaderModule) => {
        if (warmupScope.isAlive()) modules.set(label, module);
      };
      let committed = false;
      try {
        const fullscreenPrewarm = await prewarmFullscreenFeatureModules(
          internals,
          feature,
          featureDevice,
          featureAdapter,
          retain,
          generationIsCurrent,
        );
        if (!fullscreenPrewarm.ok || !generationIsCurrent()) return failFeature('prepare');
        for (const materialShaderId of feature.requiredMaterialShaders ?? []) {
          const lookup = featureCatalog.findMaterialArtifact(materialShaderId);
          if (!lookup.ok) {
            internals.errorRegistry.fire(
              new RhiError({
                code: 'shader-compile-failed',
                expected: `declared render feature material shader '${materialShaderId}' is present in the loaded manifest`,
                hint: `add material shader '${materialShaderId}' to the shader manifest or remove it from the feature declaration`,
              }),
            );
            return failFeature('prepare');
          }
          const label = `module-${materialShaderId}`;
          const descriptor = lookup.value.program.sourceReference.descriptor(label);
          const moduleResult = await (
            internals.pack.createShaderModule ?? invokeDeviceCreateShaderModule
          )(featureDevice, descriptor);
          if (!moduleResult.ok) {
            internals.errorRegistry.fire(moduleResult.error);
            return failFeature('prepare');
          }
          if (!generationIsCurrent()) return failFeature('prepare');
          retain(label, moduleResult.value);
          featureAdapter.seedModule(
            label,
            moduleResult.value,
            lookup.value.program.sourceReference,
          );
        }
        const installed = host.install(feature);
        if (!installed.ok) return installed;
        featureShaderScopes.get(feature)?.dispose();
        featureShaderScopes.set(feature, warmupScope);
        committed = true;
        for (const materialShaderId of feature.requiredMaterialShaders ?? [])
          requiredMaterialShaderSet.add(materialShaderId);
        requiredMaterialShaders = Object.freeze([...requiredMaterialShaderSet]);
        requiredFullscreenPostProcesses = nextRequiredFullscreenPostProcesses;
        cameraViews.reset();
        return installed;
      } finally {
        if (!committed) warmupScope.dispose();
      }
    },
    async uninstallRenderFeature(
      feature: RenderFeature<unknown>,
    ): Promise<RenderResult<void, RenderError>> {
      const failDispose = () =>
        err(new RenderFeatureStageFailedError(feature.identity, -1, 'dispose', 'registration'));
      const host = internals.featureHost;
      if (disposed || host === undefined) return failDispose();
      try {
        await internals.device.queue.onSubmittedWorkDone();
      } catch {
        return failDispose();
      }
      const removed = host.uninstall(feature);
      if (removed.ok) {
        featureShaderScopes.get(feature)?.dispose();
        featureShaderScopes.delete(feature);
        requiredMaterialShaderSet.clear();
        for (const remaining of host.features)
          for (const materialShaderId of remaining.requiredMaterialShaders ?? [])
            requiredMaterialShaderSet.add(materialShaderId);
        requiredMaterialShaders = Object.freeze([...requiredMaterialShaderSet]);
        requiredFullscreenPostProcesses = collectRequiredFullscreenPostProcesses(host.features);
        cameraViews.reset();
      }
      return removed;
    },
    drawFrame(request: RenderFrameInput): RenderResult<FrameReceipt, RhiError | RenderError> {
      const result = this.draw(request);
      if (!result.ok) return result;
      return result.value === undefined
        ? err(
            new RendererContractFailureError(
              'draw',
              'the lease-bound draw path must return a FrameReceipt after submit',
            ),
          )
        : ok(result.value);
    },
    draw(
      request: RenderFrameInput | PublishedRenderFrameInput,
    ): Result<void | FrameReceipt, RhiError | RenderError> {
      if (preparationActive) return preparationRejected();
      preparationActive = true;
      let restoreProfileSessionPin: (() => void) | undefined;
      try {
        const profiler = internals.options?.profiler;
        if (profiler !== undefined)
          restoreProfileSessionPin = pinRenderProfileSession(renderWorld, profiler.activeSession());
        return drainFramePreparation(prepareDraw(request));
      } finally {
        restoreProfileSessionPin?.();
        preparationActive = false;
      }
    },
    async drawFrameScheduled(request, schedule) {
      if (preparationActive) return preparationRejected();
      preparationActive = true;
      let ownsProfileSessionPin = false;
      let restoreProfileSessionPin: (() => void) | undefined;
      try {
        const scope = activeDeviceScope;
        const device = internals.device;
        const generation = scope.generation;
        const width = internals.canvas.width;
        const height = internals.canvas.height;
        const { source, epoch, revision } = request.publication;
        const current = () =>
          !disposed &&
          !surfaceReleased &&
          !schedule.signal?.aborted &&
          activeDeviceScope === scope &&
          internals.device === device &&
          scope.generation === generation &&
          internals.healthRegistry.getLastSnapshot().reason === 'alive' &&
          internals.canvas.width === width &&
          internals.canvas.height === height &&
          request.publication.source === source &&
          request.publication.epoch === epoch &&
          request.publication.revision === revision &&
          (publicationReceiver?.acceptedRevision ?? revision) === revision &&
          (schedule.isCurrent?.() ?? true);
        // A pre-cancelled operation must not even admit its publication.
        if (schedule.signal?.aborted || schedule.isCurrent?.() === false)
          return preparationRejected();
        const profiler = internals.options?.profiler;
        if (profiler !== undefined) {
          restoreProfileSessionPin = pinRenderProfileSession(renderWorld, profiler.activeSession());
          ownsProfileSessionPin = true;
        }
        const operation = prepareDraw(request, current);
        let settled = false;
        try {
          let next = operation.next();
          while (!next.done) {
            try {
              if (!schedule.signal?.aborted) {
                let cancel = () => {};
                try {
                  const cancelled = new Promise<void>((resolve) => {
                    cancel = resolve;
                  });
                  schedule.signal?.addEventListener('abort', cancel, { once: true });
                  await Promise.race([schedule.checkpoint(), cancelled]);
                } finally {
                  schedule.signal?.removeEventListener('abort', cancel);
                }
              }
              next = operation.next();
            } catch (cause) {
              next = operation.throw(cause);
            }
          }
          settled = true;
          const result = next.value;
          if (!result.ok) return result;
          return result.value === undefined ? preparationRejected() : ok(result.value);
        } finally {
          // Abnormal driver exit must enter the existing catch/abort cleanup,
          // including receipt-bound timing and observation candidates.
          if (!settled) {
            try {
              operation.throw(
                new RendererContractFailureError('draw', 'scheduled preparation cancelled'),
              );
            } catch {
              /* The original failure remains the caller's authority. */
            }
          }
        }
      } finally {
        if (ownsProfileSessionPin) {
          restoreProfileSessionPin?.();
        }
        preparationActive = false;
      }
    },
    ...receiptObservers,
    releaseSurface(): Result<void, RhiError> {
      if (surfaceReleased) return ok(undefined);
      if (disposed) {
        return err(
          RhiError.unavailable(
            'live renderer before releasing its surface',
            'create a new Renderer; disposed renderers are terminal',
          ),
        );
      }
      try {
        internals.context.unconfigure();
        if (pipelineState !== null) pipelineState.perPassResources.configured = false;
        surfaceReleased = true;
        viewportHits.invalidate();
        return ok(undefined);
      } catch (cause) {
        return err(wrapDisposeError(cause, 'context.unconfigure'));
      }
    },
    restoreSurface(): Result<void, RhiError> {
      if (!surfaceReleased) return ok(undefined);
      if (disposed) {
        return err(
          RhiError.unavailable(
            'live renderer before restoring its surface',
            'create a new Renderer; disposed renderers are terminal',
          ),
        );
      }
      surfaceReleased = false;
      return ok(undefined);
    },
    /**
     * Terminal, best-effort retirement of renderer-owned resources and listeners.
     * Latch disposal before releasing anything so re-entrant calls short-circuit.
     * Each guarded failure reaches error listeners without halting later cleanup;
     * the executable order below owns the cascade. Backend lifetime owns raw-device
     * destruction. See Renderer.dispose in the package contract.
     */
    dispose(): RenderResult<void, RenderError> {
      if (preparationActive) return preparationRejected();
      if (disposed) return ok(undefined);
      disposed = true;
      viewportHits.invalidate();
      renderKernel.dispose();
      terrainReceipts.clear();
      // A live backend's unresolved loss promise must not retain this renderer.
      internals.lossObserver.current = null;
      delete internals.generationState.onStaleLoss;
      cameraViews.dispose();
      debugOverlayHolderOf(renderWorld)?.residency.dispose();
      retireGpuPassTimingSession();
      internals.gpuPassTimingCapture = undefined;
      internals.gpuPassTimingSubmittedWork = undefined;
      for (const world of attachedWorlds) dynamicGeometryHost.invalidateDynamicGeometryWorld(world);
      dynamicGeometry.dispose();
      publicationReceiver?.dispose();
      surfaceInputReceiver.dispose();
      publicationInstances?.dispose();
      for (const continuation of frameContinuations.keys()) {
        continuation.terminate({ code: 'disposed' });
      }
      const cleanupFailures: RendererOperationCause[] = [];
      const runDisposeStep = (label: string, action: () => void): void => {
        try {
          action();
        } catch (cause) {
          const error = wrapDisposeError(cause, label);
          cleanupFailures.push(error);
          internals.errorRegistry.fire(error);
        }
      };
      runDisposeStep('ui.dispose', () => ui?.owner.dispose());
      const observationCleanupFailure = disposeReceiptObservationCaptures();
      if (observationCleanupFailure !== undefined) cleanupFailures.push(observationCleanupFailure);
      for (const world of attachedWorlds) {
        runDisposeStep('world.removeSystem(renderDerived)', () => {
          transformReleases.get(world)?.();
          transformReleases.delete(world);
        });
      }
      attachedWorlds.clear();
      for (const lease of attachedLeases.keys()) {
        runDisposeStep('read-lease.dispose', () => lease.dispose());
      }
      attachedLeases.clear();
      if (!surfaceReleased)
        runDisposeStep('context.unconfigure', () => internals.context.unconfigure());
      externalTextureHost.dispose();
      runDisposeStep('renderTargetHost.dispose', () => {
        releaseTargetEnvironments();
        renderTargetHost.dispose();
      });
      for (const [owner, store] of Object.entries({ dynamicTextureStore, gpuStore })) {
        runDisposeStep(`${owner}.destroyAll`, () => store.destroyAll());
      }
      runDisposeStep('viewOwner.disposeFrameState', () => primaryOwner.disposeFrameState());
      runDisposeStep('renderSystem.releaseProfilerCatalog', () =>
        renderSystem.releaseProfilerCatalog(),
      );
      runDisposeStep('featureHost.dispose', () => {
        const featureDispose = internals.featureHost?.dispose();
        if (featureDispose !== undefined && !featureDispose.ok) {
          cleanupFailures.push(featureDispose.error);
          internals.errorRegistry.fire(featureDispose.error);
        }
      });
      runDisposeStep('assets.dispose', () => assets.dispose());
      runDisposeStep('activeDeviceScope.dispose', () => {
        destroyWaterMaterialFrameEntries(internals.device);
        activeDeviceScope.dispose();
      });
      try {
        internals.lostRegistry.clear();
        internals.errorRegistry.clear();
        internals.healthRegistry.clear();
      } catch (cause) {
        cleanupFailures.push(structuredRendererCause(cause, 'listenerRegistry.clear'));
      }
      return cleanupFailures.length === 0
        ? ok(undefined)
        : err(
            new RendererOperationError('cleanup-failed', {
              operation: 'dispose',
              causes: Object.freeze(cleanupFailures),
            }),
          );
    },
    onError(listener: RendererErrorListener): () => void {
      return internals.errorRegistry.add(listener);
    },
    subscribeHostEvents(listener) {
      const offError = internals.errorRegistry.add((error) => {
        listener(Object.freeze({ kind: 'error', error }));
      });
      const offHealth = internals.healthRegistry.add((health) => {
        listener(Object.freeze({ kind: 'health', health }));
      });
      let subscribed = true;
      return () => {
        if (!subscribed) return;
        subscribed = false;
        offError();
        offHealth();
      };
    },
    onLost(listener: RendererLostListener): () => void {
      return internals.lostRegistry.add(listener);
    },
    health(): HealthSnapshot {
      return internals.healthRegistry.getLastSnapshot();
    },
    recover(): Promise<Result<void, RecoverFailure>> {
      if (preparationActive)
        return Promise.resolve(err(new RecoverError('recover-device-unavailable')));
      const observationCleanupFailure = disposeReceiptObservationCaptures();
      if (observationCleanupFailure !== undefined) {
        return Promise.resolve(err(new RecoverError('recover-device-unavailable')));
      }
      return recoveryFlight.run();
    },
  };
  /** Publish a prepared generation synchronously and retire the previous owners. */
  const publishAndRetireRendererGeneration = (
    candidate: RendererGeneration,
    candidatePostProcessResources: RecoveryPostProcessResources,
    recoveryRootBundle: RecoveryRootBundle,
    canvas: RhiCanvasTarget,
  ): void => {
    if (!candidate.scope.isAlive()) {
      throw new Error('Renderer generation candidate is not publishable.');
    }
    const previous = generationPublication.current;
    const previousBindings = previous?.producerBindings;
    const previousGpuStore = previousBindings?.gpuStore ?? gpuStore;
    const previousDynamicTextureStore =
      previousBindings?.dynamicTextureStore ?? dynamicTextureStore;
    const previousScope = previous?.scope ?? activeDeviceScope;
    renderSystem.resetForRecover(previous?.pipeline, candidate.device);
    renderTargetGeneration = candidate.scope.generation;
    renderTargetHost.recover();
    externalTextureHost.recover();
    const previousContext = previous?.context ?? internals.context;
    candidate.pipeline.perPassResources.configured = false;
    previousContext.unconfigure();
    const configured = ensureContextConfigured(
      internals,
      candidate.pipeline,
      internals.errorRegistry,
      candidate.context,
      candidate.device,
    );
    if (!configured.ok) throw configured.error;
    internals.canvas = canvas;
    internals.device = candidate.device;
    internals.context = candidate.context;
    viewportHits.invalidate();
    publishRendererGeneration(candidate);
    renderTargetDevice = candidate.device;
    renderSystem.publishRecoveryPostProcessResources(candidatePostProcessResources);
    candidate.pipeline.perPassResources.commitBloomResources?.();
    recoveryRootBundle.publish();
    previousGpuStore.destroyAll();
    previousDynamicTextureStore.destroyAll();
    destroyWaterMaterialFrameEntries(previous?.device ?? internals.device);
    previousScope.retire();
  };
  rendererRecovery = createRendererRecovery({
    isDisposed: () => disposed,
    internals,
    getActiveDeviceScope: () => activeDeviceScope,
    getActiveShaderState: () => activeShaderState,
    getMaterialShaderUvSetCounts: () => materialShaderUvSetCounts,
    prepareGpuPassTimingState,
    getCandidateBuildState: () => candidateBuildState,
    setCandidateBuildState(state) {
      candidateBuildState = state;
    },
    getShader,
    buildPipeline,
    renderSystem,
    createRecoveryFailureLocation,
    publishAndRetireRendererGeneration,
  });
  return renderer;
}

type VolumeEntry =
  | { readonly kind: 'idle'; readonly sources: VolumetricFogShaderSources }
  | {
      readonly kind: 'pending';
      readonly sources: VolumetricFogShaderSources;
      readonly completed: PipelinePreparationCompletion;
    }
  | { readonly kind: 'prepared'; readonly sources: VolumetricFogShaderSources }
  | { readonly kind: 'failed'; readonly error: RhiError };

function createDeferredVolumePreparation(deps: {
  readonly device: () => RhiDevice;
  readonly isCurrent: (scope: DeviceScope) => boolean;
  readonly shaderModuleFactory: (device: RhiDevice) => PipelineBuilderShaderModuleFactory;
  readonly compositeFormat?: (device: RhiDevice) => 'rg11b10ufloat' | 'rgba16float';
}) {
  const entries = new WeakMap<DeviceScope, VolumeEntry>();
  const staleErr = () =>
    RhiError.unavailable(
      'volumetric fog preparation owns the current device generation',
      'prepare the effect again on the replacement Renderer device',
    );
  const preparePrograms = (
    scope: DeviceScope,
    device: RhiDevice,
    targetSources: VolumetricFogShaderSources,
    isCurrent: () => boolean,
  ) =>
    prepareVolumePrograms(
      {
        device,
        deviceScope: scope,
        shaderModuleFactory: deps.shaderModuleFactory(device),
        isCurrent,
      },
      targetSources,
      deps.compositeFormat?.(device) ?? HDR_COLOR_ATTACHMENT_FORMAT,
    );
  return {
    async installFromBuild(
      scope: DeviceScope,
      device: RhiDevice,
      sources: VolumetricFogShaderSources,
      preparePipelines: boolean,
      isCurrent: () => boolean,
      ensureAlive: () => void,
    ): Promise<VolumetricFogShaderSources | undefined> {
      ensureAlive();
      if (preparePipelines) {
        await preparePrograms(scope, device, sources, isCurrent);
        ensureAlive();
      }
      entries.set(scope, { kind: preparePipelines ? 'prepared' : 'idle', sources });
      return preparePipelines ? sources : undefined;
    },
    sources(scope: DeviceScope): VolumetricFogShaderSources | undefined {
      const entry = entries.get(scope);
      return entry?.kind === 'prepared' ? entry.sources : undefined;
    },
    pendingCompletion(scope: DeviceScope): PipelinePreparationCompletion | undefined {
      const entry = entries.get(scope);
      return entry?.kind === 'pending' ? entry.completed : undefined;
    },
    request(scope: DeviceScope): boolean {
      const entry = entries.get(scope);
      if (entry === undefined || entry.kind === 'prepared') return false;
      if (entry.kind === 'failed') throw entry.error;
      if (entry.kind === 'pending') return true;
      const targetSources = entry.sources;
      const device = deps.device();
      const isCurrent = (): boolean => deps.isCurrent(scope);
      const completed: PipelinePreparationCompletion = Promise.resolve()
        .then(async () => {
          if (!isCurrent()) throw staleErr();
          await preparePrograms(scope, device, targetSources, isCurrent);
          if (!isCurrent()) throw staleErr();
          entries.set(scope, { kind: 'prepared', sources: targetSources });
          return ok(undefined);
        })
        .catch((cause: unknown) => {
          const failure =
            cause instanceof RhiError
              ? cause
              : new RhiError({
                  code: 'shader-compile-failed',
                  expected: 'volumetric fog prepares its shaders and pipelines',
                  hint: `inspect the volumetric fog preparation cause: ${String(cause)}`,
                });
          if (isCurrent()) entries.set(scope, { kind: 'failed', error: failure });
          return err(failure);
        });
      entries.set(scope, { kind: 'pending', sources: targetSources, completed });
      return true;
    },
  };
}

// forgeax-async-whitelist: dom-native - prepare the declared native shader modules.
async function prewarmFullscreenFeatureModules(
  internals: Pick<WebGPURendererInternals, 'pack' | 'errorRegistry'>,
  feature: RenderFeature<unknown>,
  device: RhiDevice,
  adapter: ShaderDeviceAdapterInternal,
  retain: (label: string, module: ShaderModule) => void,
  generationIsCurrent: () => boolean,
): Promise<Result<void, RhiError>> {
  for (const postProcess of feature.requiredFullscreenPostProcesses ?? []) {
    const label = postProcessShaderModuleLabel(postProcess);
    const shaderResult = await (
      internals.pack.createShaderModule ?? invokeDeviceCreateShaderModule
    )(device, { code: postProcess.source, label });
    if (!shaderResult.ok) {
      internals.errorRegistry.fire(shaderResult.error);
      return err(shaderResult.error);
    }
    if (!generationIsCurrent())
      return err(
        RhiError.unavailable(
          'the installing Feature keeps its device generation',
          'retry Feature installation after Renderer recovery',
        ),
      );
    retain(label, shaderResult.value);
    adapter.seedModule(label, shaderResult.value, postProcess.source);
  }
  return ok(undefined);
}

const VERTEX_ALPHA_BLEND: GPUBlendState = {
  color: { operation: 'add', srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
  alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
};

function fullscreenDepthStencil(entry: PostProcessShaderEntry): GPUDepthStencilState | undefined {
  if (entry.stencilMask === undefined)
    return entry.depthOutput === undefined
      ? undefined
      : { format: entry.depthOutput, depthWriteEnabled: true, depthCompare: 'always' };
  const write = entry.stencilMask === 'write';
  const face: GPUStencilFaceState = write
    ? { compare: 'always', passOp: 'replace' }
    : { compare: 'equal' };
  return {
    format: 'depth24plus-stencil8',
    depthWriteEnabled: false,
    depthCompare: 'always',
    stencilFront: face,
    stencilBack: face,
    stencilReadMask: 1,
    stencilWriteMask: write ? 1 : 0,
  };
}

/** Only the renderer's own deferred sources can bypass the async module wait. */
function createFullscreenPipelineBuilder(input: {
  readonly device: () => RhiDevice;
  readonly adapter: (mode?: 'validated' | 'immediate') => ShaderDeviceAdapterInternal;
  readonly nativeImmediate: boolean;
  readonly errorRegistry: { fire(error: RhiError): void };
  readonly viewLayout: () => BindGroupLayout | undefined;
  readonly emptyLayout: () => BindGroupLayout | null;
  readonly publishEmptyLayout: (layout: BindGroupLayout) => void;
}) {
  return (
    entry: PostProcessShaderEntry,
    bgl: BindGroupLayout,
    colorFormats: readonly GPUTextureFormat[],
    label: string,
    colorState?: MaterialRenderState,
    rendererOwnedSource = false,
  ): RenderPipeline | null => {
    const device = input.device();
    const fail = (error: RhiError): null => {
      input.errorRegistry.fire(error);
      return null;
    };
    const immediate =
      rendererOwnedSource && input.nativeImmediate && device.caps.backendKind === 'webgpu';
    const moduleResult = input
      .adapter(immediate ? 'immediate' : 'validated')
      .createShaderModule({ code: entry.source, label: postProcessShaderModuleLabel(entry) });
    if (!moduleResult.ok)
      return moduleResult.error.code === 'rhi-not-available' ? null : fail(moduleResult.error);
    let emptyLayout = input.emptyLayout();
    const isFxaaPipeline = label.startsWith(`post-process-${FXAA_POST_PROCESS_ID}-pso-`);
    if (!isFxaaPipeline && entry.usesView !== true && emptyLayout === null) {
      const bglRes = device.createBindGroupLayout({ entries: [] });
      if (!bglRes.ok) return fail(bglRes.error);
      emptyLayout = bglRes.value;
      input.publishEmptyLayout(bglRes.value);
    }
    const group0Layout = (entry.usesView === true ? input.viewLayout() : undefined) ?? emptyLayout;
    if (group0Layout === null || group0Layout === undefined)
      return fail(new Error('fullscreen post-process View layout is unavailable') as never);
    const layoutRes = device.createPipelineLayout({
      label: `${label}-layout`,
      bindGroupLayouts: isFxaaPipeline ? [bgl] : [group0Layout, bgl],
    });
    if (!layoutRes.ok) return fail(layoutRes.error);
    const pipelineRes = device.createRenderPipeline({
      label,
      layout: layoutRes.value,
      vertex: {
        module: moduleResult.value,
        entryPoint: 'vs_main',
        buffers:
          entry.vertexLayout === 'clip-position-color'
            ? [...CLIP_POSITION_COLOR_VERTEX_BUFFERS]
            : [],
      },
      fragment: {
        module: moduleResult.value,
        entryPoint: entry.fragmentEntryPoint ?? 'fs_main',
        targets: colorFormats.map((format, index) =>
          colorState === undefined
            ? entry.vertexLayout === undefined
              ? { format }
              : { format, blend: VERTEX_ALPHA_BLEND }
            : materialColorTarget(format, colorState, index),
        ),
      },
      primitive: { topology: 'triangle-list', cullMode: 'none', frontFace: 'ccw' },
      depthStencil: fullscreenDepthStencil(entry),
      multisample: undefined,
    });
    return pipelineRes.ok ? pipelineRes.value : fail(pipelineRes.error);
  };
}

type CameraViewsHandle = ReturnType<typeof createCameraViews>;
type ProfileSelector = ReturnType<typeof createRenderProfileSelection>;

function freezeViewportOutputResolution(
  resolved: Pick<
    ViewportOutputResolution,
    'enabled' | 'requestedMode' | 'effectiveMode' | 'activePath' | 'unavailableReason' | 'caveats'
  >,
): ViewportOutputInspection {
  return Object.freeze({
    enabled: resolved.enabled,
    requestedMode: resolved.requestedMode,
    effectiveMode: resolved.effectiveMode,
    activePath: resolved.activePath,
    ...(resolved.unavailableReason === undefined
      ? {}
      : { unavailableReason: resolved.unavailableReason }),
    caveats: Object.freeze([...resolved.caveats]),
  });
}

const viewportExtensionOf = (
  internals: Pick<WebGPURendererInternals, 'viewportOutput' | 'options'>,
): ViewportOutputExtension | undefined =>
  internals.viewportOutput ?? internals.options?.viewportOutput;

const invalidOp = (
  operation: 'set-profile' | 'set-output-color-space' | 'set-viewport-output',
  cause: RendererOperationCause,
) => err(new RendererOperationError('frame-input-invalid', { operation, cause }));

function resolveViewportOutput(
  internals: WebGPURendererInternals,
  cameraViews: CameraViewsHandle,
  selectedProfile: () => StandardProfile,
  ext: ViewportOutputExtension,
): ViewportOutputInspection {
  const inspected = cameraViews.currentOwner;
  const profile = selectedProfile();
  return freezeViewportOutputResolution(
    ext.resolveView({
      deviceCaps: internals.device.caps,
      deviceLimits: internals.device.limits,
      antialias: inspected.frameState.lastSuccessfulCameraAntialias,
      profile,
      ambientOcclusionEnabled: profile.ambientOcclusion?.enabled ?? false,
      compactGbuffer: profile.gbufferFormat === 'default',
      hasReceiverGeometry: profile.gbufferFormat !== 'default',
    }),
  );
}

function setRendererProfile(
  internals: WebGPURendererInternals,
  cameraViews: CameraViewsHandle,
  selectProfile: ProfileSelector,
  getActiveProfile: () => RenderProfile,
  setActiveProfile: (profile: RenderProfile) => void,
  profile: RenderProfile,
): RenderResult<void, RenderError> {
  const activeProfile = getActiveProfile();
  if (
    activeProfile.configurationRevision !== undefined &&
    profile?.configurationRevision === undefined
  )
    return invalidOp(
      'set-profile',
      new RendererContractFailureError(
        'draw',
        'Use App.configuration for a managed Renderer; constructor policy cannot bypass its revision',
      ),
    );
  const invalid = selectProfile.validate(profile, internals.device);
  if (invalid !== undefined)
    return invalidOp('set-profile', new RendererContractFailureError('draw', invalid));
  const previous = activeProfile;
  setActiveProfile(freezeRenderProfile(profile));
  try {
    cameraViews.configureStandard(undefined);
    return ok(undefined);
  } catch (cause) {
    setActiveProfile(previous);
    try {
      cameraViews.configureStandard(undefined);
    } catch {
      /* Preserve original failure. */
    }
    return err(
      new RendererOperationError('graph-build-failed', {
        operation: 'set-profile',
        cause: structuredRendererCause(cause, 'set-profile'),
      }),
    );
  }
}

function setRendererOutputColorSpace(
  internals: WebGPURendererInternals,
  pipelineState: PipelineState | null,
  colorSpace: OutputColorSpace,
): RenderResult<void, RenderError> {
  if (!isOutputColorSpace(colorSpace))
    return invalidOp('set-output-color-space', {
      code: 'output-color-space-invalid',
      expected: `one of ${OUTPUT_COLOR_SPACES.join(' | ')}`,
      hint: "pass 'srgb' or 'display-p3'",
      detail: { received: String(colorSpace) },
    });
  const state = internals.outputColorSpace;
  if (state === undefined || state.requested === colorSpace) return ok(undefined);
  state.requested = colorSpace;
  if (pipelineState !== null) pipelineState.perPassResources.configured = false;
  return ok(undefined);
}

function setRendererViewportOutput(
  internals: WebGPURendererInternals,
  cameraViews: CameraViewsHandle,
  selectedProfile: () => StandardProfile,
  mode: ViewportOutputMode,
): RenderResult<ViewportOutputInspection, RenderError> {
  if (!isViewportOutputMode(mode))
    return invalidOp('set-viewport-output', {
      code: 'viewport-output-mode-invalid',
      expected: `one of ${VIEWPORT_OUTPUT_MODES.join(' | ')}`,
      hint: "pass a supported ViewportOutputMode such as 'lit' or 'base-color'",
      detail: { received: String(mode) },
    });
  const ext = viewportExtensionOf(internals);
  if (ext === undefined) {
    if (mode === 'lit') return ok(defaultViewportOutputInspection(false));
    return invalidOp('set-viewport-output', {
      code: 'viewport-output-unavailable',
      expected: 'a renderer created with the optional debug-view extension',
      hint: 'enable viewportDebugView or pass viewportOutput: createViewportOutputExtension()',
      detail: { requestedMode: mode },
    });
  }
  ext.setMode(mode);
  return ok(resolveViewportOutput(internals, cameraViews, selectedProfile, ext));
}

function getRendererViewportOutput(
  internals: WebGPURendererInternals,
  cameraViews: CameraViewsHandle,
  selectedProfile: () => StandardProfile,
): ViewportOutputInspection {
  const ext = viewportExtensionOf(internals);
  if (ext === undefined) return defaultViewportOutputInspection(false);
  const last = cameraViews.currentOwner.frameState.viewportOutputResolution;
  if (last !== undefined && last.requestedMode === ext.getMode())
    return freezeViewportOutputResolution(last);
  return resolveViewportOutput(internals, cameraViews, selectedProfile, ext);
}

function projectViewportOutputInspectionField(
  internals: WebGPURendererInternals,
  cameraViews: CameraViewsHandle,
  selectedProfile: () => StandardProfile,
  wantViewportOutput: boolean,
  explicitlyRequested: boolean,
): { readonly viewportOutput?: ViewportOutputInspection } {
  if (!wantViewportOutput || (viewportExtensionOf(internals) === undefined && !explicitlyRequested))
    return {};
  return { viewportOutput: getRendererViewportOutput(internals, cameraViews, selectedProfile) };
}
