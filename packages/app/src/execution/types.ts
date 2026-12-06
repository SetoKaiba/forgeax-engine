import type { AudioState } from '@forgeax/engine-audio';
import type { WorldExecutionHealth } from '@forgeax/engine-ecs/shared';
import type {
  GpuPassTimingOptions,
  RenderFrameInput,
  RenderInspection,
  RenderInspectionOptions,
} from '@forgeax/engine-render';
import type { RhiCaps } from '@forgeax/engine-rhi';
import type { Result, RuntimeAssetBinding } from '@forgeax/engine-types';
import type { AppError } from '../errors';
import type { ExecutionBootstrapEntry } from './bootstrap-entry';

export const EXECUTION_WORKERS = ['engine', 'render', 'kernels'] as const;
export type ExecutionWorker = (typeof EXECUTION_WORKERS)[number];
/** Auto enables each supported worker; true requires it; false disables it. */
export type ExecutionWorkerPolicy = 'auto' | boolean;
export type ExecutionWorkersOptions = Readonly<
  Partial<Record<ExecutionWorker, ExecutionWorkerPolicy>>
>;
export type ExecutionWorkerDecision = {
  readonly requested: ExecutionWorkerPolicy;
  readonly enabled: boolean;
  readonly reason: 'enabled' | 'disabled' | 'engine-disabled' | 'capability-unavailable';
  readonly missingCapabilities: readonly ExecutionCapabilityName[];
};
export type ExecutionSelection = Readonly<Record<ExecutionWorker, ExecutionWorkerDecision>>;

export const EXECUTION_CAPABILITY_NAMES = [
  'worker',
  'offscreenCanvas',
  'workerAnimationFrame',
  'workerWebGpu',
  'crossOriginIsolated',
  'sharedArrayBuffer',
  'atomicsWait',
] as const;
export type ExecutionCapabilityName = (typeof EXECUTION_CAPABILITY_NAMES)[number];

export interface ExecutionCapabilityFact {
  readonly available: boolean;
  readonly reason: string;
}

export type ExecutionCapabilities = Readonly<
  Record<ExecutionCapabilityName, ExecutionCapabilityFact>
>;

export type ExecutionEngineHealth = 'idle' | 'starting' | 'running' | 'stopped' | 'faulted';

export type KernelDispatchReason =
  | 'no-eligible-kernel'
  | 'zero-work'
  | 'small-span'
  | 'forced-inline'
  | 'shared'
  | 'poisoned';

export interface ExecutionMeasurement {
  readonly samples: number;
  readonly p50: number;
  readonly p95: number;
  readonly p99: number;
  readonly jitter: number;
}

export interface ExecutionFault {
  readonly source: 'bootstrap' | 'handshake' | 'runtime' | 'kernel' | 'world' | 'rebuild';
  readonly code: string;
  readonly expected: string;
  readonly hint: string;
  readonly detail: unknown;
  readonly systemName?: string;
  readonly kernelName?: string;
  readonly partialWrite: boolean;
  readonly retryable: boolean;
}

export interface ExecutionAudioReport extends Omit<AudioState, 'lastError'> {
  readonly owner: 'host';
  readonly lastError: {
    readonly code: NonNullable<AudioState['lastError']>['code'];
    readonly expected: string;
    readonly hint: string;
    readonly detail: NonNullable<AudioState['lastError']>['detail'];
  } | null;
}

/**
 * Renderer-independent frame pacing facts owned by the active host loop.
 * `inFlight` is always `submitted - completed`; `highWater` records the
 * greatest observed depth of admitted, unfinished frames (with a Render Worker
 * this includes pictures still in preparation or on the GPU, bounded by
 * `renderPipelineCapacity`) and `throttledTicks` counts frame-loop ticks that
 * could not acquire the selected owner's frame credit, even if completion
 * resumes their coalesced frame before the next Host callback.
 */
export interface ExecutionFrameInspection {
  readonly submitted: number;
  readonly completed: number;
  readonly inFlight: number;
  readonly highWater: number;
  readonly throttledTicks: number;
}

/**
 * Serializable asset-catalog configuration copied into the selected Engine
 * realm. The URL is resolved by that realm, so a Worker never closes over a
 * Host-side CatalogSource or Registry instance.
 */
export interface ExecutionAssetCatalog {
  readonly url: string;
  readonly expectedScope?: Pick<RuntimeAssetBinding, 'scopeId' | 'generation'>;
  /** Optional dev binding used by the Worker to lazy-import a missing pack. */
  readonly runtimeBinding?: RuntimeAssetBinding;
}

/** Actual device facts copied from the Render Worker's existing ready message. */
export type ExecutionRenderCapabilities = Pick<
  RhiCaps,
  'backendKind' | 'compute' | 'storageBuffer'
>;
export type ExecutionRenderLimits = Readonly<{
  maxStorageBuffersPerShaderStage: number;
}>;

export interface ExecutionReport {
  readonly schemaVersion: 4;
  readonly workers: ExecutionSelection;
  readonly capabilities: ExecutionCapabilities;
  readonly engine: {
    readonly realm: 'host' | 'worker';
    readonly health: ExecutionEngineHealth;
  };
  readonly world: {
    readonly identity: string | null;
    readonly health: WorldExecutionHealth;
    readonly partialWrite: boolean;
    readonly retryable: boolean;
  };
  readonly kernelDispatch: {
    readonly eligible: boolean;
    readonly usedShared: boolean;
    readonly reason: KernelDispatchReason;
    readonly dispatched: number;
    readonly completed: number;
  };
  readonly frame: ExecutionFrameInspection;
  readonly performance: {
    readonly hostFrameMs: ExecutionMeasurement | null;
    readonly engineUpdateMs: ExecutionMeasurement | null;
    readonly kernelWaitMs: ExecutionMeasurement | null;
    readonly hostAudioMs: ExecutionMeasurement | null;
  };
  readonly audio: ExecutionAudioReport;
  readonly render?: {
    readonly epoch: number;
    readonly state: 'alive' | 'rebuilding' | 'failed' | 'stopped';
    readonly submittedFrame: number;
    readonly completedFrame: number;
    /** Capabilities from the actual Render Worker device, not Host feature detection. */
    readonly capabilities?: ExecutionRenderCapabilities;
    readonly limits?: ExecutionRenderLimits;
    /** The most recent recoverable Renderer loss: the epoch it started and its serialized cause. */
    readonly lastLoss?: { readonly epoch: number; readonly cause: string };
  };
  readonly fault: ExecutionFault | null;
}

export interface ExecutionOptions {
  /** @deprecated Use AppHostAdapter.createHostAudio. Removed in 0.7. */
  readonly createHostAudio?: import('../types').AppHostAdapter['createHostAudio'];
  /** Each omitted worker policy defaults to auto, including render plus kernels. */
  readonly workers?: ExecutionWorkersOptions;
  /**
   * Opt in to autonomous Worker-side rAF pacing when the Worker supports it.
   * Defaults to `false` (Host-driven rAF frame scheduling).
   */
  readonly autonomousPacing?: boolean;
  /** Absolute or import.meta.url-relative URL of an ExecutionBootstrapEntry module. */
  readonly bootstrap: string | URL;
  /** Host-only entry from the same native module graph; used only when the Engine Worker is disabled. Never transferred. */
  readonly localBootstrap?: ExecutionBootstrapEntry;
  /** Structured-cloneable input supplied identically to main and Worker realms. */
  readonly bootstrapData?: ExecutionBootstrapValue;
  /**
   * Realm side of an optional typed host/game channel. The engine transfers it
   * to a Worker when needed and otherwise preserves the same port contract.
   */
  readonly bootstrapPort?: MessagePort;
  /**
   * Serializable CatalogSource configuration constructed inside the selected
   * execution realm. This is the asset delivery seam for Worker execution;
   * `CreateAppOptions.assetCatalog` remains realm-bound and is rejected when
   * execution is requested.
   */
  readonly assetCatalog?: ExecutionAssetCatalog;
  /** Opt-in diagnostics created inside the selected execution realm. */
  readonly diagnostics?: ExecutionDiagnosticsOptions;
  /** Explicit aggregate in-flight cap for Worker feature-texture readbacks. */
  readonly featureTextureReadbackBudgetBytes?: number;
  /** Bounds initialization and the first source frame; null waits until completion or cancellation. */
  readonly startupTimeoutMs?: number | null;
  /** Bounds source frame admission after the first source completion. */
  /** Subsequent frame admission deadline; omit for 2 seconds, null waits for completion or disposal. */
  readonly frameTimeoutMs?: number | null;
}

/** Structured-cloneable diagnostics switches shared by main and Worker hosts. */
export interface ExecutionDiagnosticsOptions {
  /** Startup-only, default-off native view read-only depth raster batching experiment. */
  readonly featureReadOnlyDepthBatchDiagnostic?: boolean;
  /** Startup-only, explicit audited GBuffer ordering experiment. */
  readonly gbufferBatchOrderDiagnostic?: import('@forgeax/engine-render').RenderProfile['gbufferBatchOrderDiagnostic'];
  /** Allow one task turn before a successor draw while a real GPU receipt is pending. */
  readonly renderTaskYield?: 'none' | 'completion' | 'features';
  /** Opt in to a page-owned Render Worker and native Canvas presentation turns. */
  readonly browserRenderPresentation?: boolean;
  /**
   * Bound sealed publications across simulation, preparation and GPU completion.
   * Default 3: one per stage, so the GPU stays fed; 2 trades throughput for one
   * frame less queueing, 4 absorbs uneven stages.
   */
  readonly renderPipelineCapacity?: 2 | 3 | 4;
  /** Compare geometry submission lanes with the same scene and Worker topology. */
  readonly geometryLane?: RenderFrameInput['geometryLane'];
  /** Create the existing Profiler in the selected realm. */
  readonly profiler?: boolean;
  /** Attach the existing RHI recorder in the selected realm. */
  readonly rhiCapture?: boolean;
  /** Construct bounded GPU pass timing inside the Renderer-owning realm. */
  readonly gpuPassTiming?: GpuPassTimingOptions;
  /** Default-off receipt-owned CPU shadow workload, without additional GPU operations. */
  readonly shadowWorkload?: boolean;
}

export type ExecutionBootstrapValue =
  | null
  | boolean
  | number
  | string
  | readonly ExecutionBootstrapValue[]
  | { readonly [key: string]: ExecutionBootstrapValue };

export interface ExecutionControl {
  report(): ExecutionReport;
  rebuild(): Promise<Result<ExecutionReport, AppError>>;
  /**
   * Limit admitted frames to at most `framesPerSecond`; `null` admits every
   * display callback (the default). Admissions stay on display callbacks with
   * an even cadence, and World time remains the measured elapsed time.
   * Throws `RangeError` unless the value is `null` or finite and positive.
   */
  setFrameRateLimit(framesPerSecond: number | null): void;
}

/** Detached facts from the actual selected Renderer; fields may be selected before transport. */
export type ExecutionRendererInspectionResult<T = RenderInspection> =
  | { readonly ok: true; readonly value: T }
  | {
      readonly ok: false;
      readonly error: Pick<
        Extract<AppError, { readonly code: 'app-renderer-inspection-unavailable' }>,
        'code' | 'expected' | 'hint' | 'detail'
      >;
    };

export type ExecutionGeometryObservationResult =
  | { readonly ok: true; readonly value: import('@forgeax/engine-render').GeometryObservation }
  | Extract<ExecutionRendererInspectionResult, { readonly ok: false }>;

/**
 * Detached pre-exposure scene color of one submitted frame. `bytes` are the
 * padded `rgba16float` rows of the `linear-hdr` observation domain (scene
 * color before exposure, tonemap and anti-aliasing). `barrelDistortion` is the
 * frame's display mapping; absent means the frame had no accepted camera.
 */
export interface ExecutionHdrFrameObservation {
  readonly frameId: number;
  readonly width: number;
  readonly height: number;
  readonly bytesPerRow: number;
  readonly format: import('@forgeax/engine-rhi').TextureFormat;
  readonly bytes: Uint8Array;
  readonly barrelDistortion?: import('@forgeax/engine-render').BarrelDistortionMapping;
}

export type ExecutionHdrObservationResult =
  | { readonly ok: true; readonly value: ExecutionHdrFrameObservation }
  | Extract<ExecutionRendererInspectionResult, { readonly ok: false }>;

export interface ExecutionRendererInspectionOptions<
  K extends keyof RenderInspection = keyof RenderInspection,
> extends RenderInspectionOptions<K> {
  readonly signal?: AbortSignal;
}

/** Public `execution` root injected into App.remoteEval/executeScript in the Engine realm. */
export interface ExecutionRendererInspectionContext {
  /** One intrusive diagnostic frame; not ordinary FPS acceptance. */
  observeNextGeometry(options?: {
    readonly signal?: AbortSignal;
  }): Promise<ExecutionGeometryObservationResult>;
  /** One intrusive diagnostic frame that also copies its linear-HDR scene color. */
  observeNextHdrFrame(options?: {
    readonly signal?: AbortSignal;
  }): Promise<ExecutionHdrObservationResult>;
  inspectRenderer<K extends keyof RenderInspection = keyof RenderInspection>(
    options?: ExecutionRendererInspectionOptions<K>,
  ): Promise<ExecutionRendererInspectionResult<Pick<RenderInspection, K>>>;
}
