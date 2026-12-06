import type { AudioIntent } from '@forgeax/engine-audio';
import type { GamepadFeedbackIntent, InputBackendSample } from '@forgeax/engine-input';
import type { FrameReceipt, RenderError, RenderPublicationIdentity } from '@forgeax/engine-render';
import type { BrowserFrameSubmitted, FrameReceiptEvidence } from '../browser-frame-signal';
import type { AppError } from '../errors';
import type { CanvasDrawingBufferSize } from '../types';
import type {
  ExecutionAssetCatalog,
  ExecutionDiagnosticsOptions,
  ExecutionFault,
  ExecutionFrameInspection,
  ExecutionRenderCapabilities,
  ExecutionRenderLimits,
} from './types';

export interface ExecutionFrameMessage {
  readonly kind: 'frame';
  readonly audioState?: import('./types').ExecutionAudioReport;
  readonly rejectedAudioPublications?: readonly import('@forgeax/engine-audio').AudioClipIdentity[];
  readonly worldIdentity: string;
  readonly frameId: number;
  readonly deltaSeconds: number;
  /** Host render-sample time before ECS applies its simulation clamp. */
  readonly sampleTimeSeconds?: number;
  /** Explicit pause/resume or replay lifecycle boundary for temporal owners. */
  readonly temporalReset?: boolean;
  /**
   * `false`: a paused update-only step. The Engine updates the World, publishes
   * and draws nothing, and settles credit with `simulation-complete`.
   */
  readonly render?: false;
  readonly inputSample: InputBackendSample;
  readonly canvasWidth: number;
  readonly canvasHeight: number;
}

/** Attach only portable, present receipt fields to the event being built for this frame. */
export function withFrameReceiptEvidence<T extends object>(
  event: T,
  receipt: FrameReceiptEvidence,
): T & FrameReceiptEvidence {
  const target: T & { -readonly [K in keyof FrameReceiptEvidence]: FrameReceiptEvidence[K] } =
    event;
  if (receipt.shadowWorkload !== undefined) target.shadowWorkload = receipt.shadowWorkload;
  if (receipt.configurationRevision !== undefined)
    target.configurationRevision = receipt.configurationRevision;
  if (receipt.graphGeneration !== undefined) target.graphGeneration = receipt.graphGeneration;
  if (receipt.barrelDistortion !== undefined) target.barrelDistortion = receipt.barrelDistortion;
  return target;
}

export function withCompletedFrameEvidence<T extends object>(
  event: T,
  receipt: FrameReceiptEvidence &
    Partial<Pick<FrameReceipt, 'presentation' | 'presentationPendingReason'>>,
) {
  const complete: T & {
    presentationPendingReason?: NonNullable<FrameReceipt['presentationPendingReason']>;
  } = event;
  if (receipt.presentation === 'pending' && receipt.presentationPendingReason !== undefined)
    complete.presentationPendingReason = receipt.presentationPendingReason;
  return withFrameReceiptEvidence(complete, receipt);
}

export interface ExecutionFrameCompletion extends FrameReceiptEvidence {
  readonly kind: 'frame-complete';
  readonly worldIdentity: string;
  readonly frameId: number;
  /** Renderer queue-submit generation for the browser compositor witness. */
  readonly deviceGeneration?: number;
  /** Render Worker milliseconds from queue submission to completion. */
  readonly renderSubmitToCompleteMs?: number;
  /** Renderer presentation readiness from the completed FrameReceipt. */
  readonly presentation?: import('@forgeax/engine-render').FramePresentation;
  readonly presentationPendingReason?: import('@forgeax/engine-render').FramePresentationPendingReason;
  readonly engineUpdateMs: number;
  readonly kernelWaitMs: number;
  readonly audioIntents?: readonly AudioIntent[];
  readonly feedbackIntents?: readonly GamepadFeedbackIntent[];
  readonly kernelDispatch?: {
    readonly eligible: boolean;
    readonly usedShared: boolean;
    readonly reason: import('./types').KernelDispatchReason;
    readonly dispatched: number;
    readonly completed: number;
  };
}

export interface ExecutionFrameSubmitted
  extends Omit<BrowserFrameSubmitted, 'receipt' | 'worldIdentity'> {
  readonly kind: 'frame-submitted';
  readonly worldIdentity: string;
  readonly frameId: number;
  readonly deviceGeneration: number;
}

export type FrameCompletionDisposition = 'accepted' | 'duplicate' | 'stale-world' | 'late';

/**
 * Split rendering is a three-stage pipeline: Engine Worker simulation, Render
 * Worker preparation and GPU execution. One sealed publication per stage keeps
 * every stage fed; two leave the GPU idle while the next picture is simulated
 * and prepared. Host, Source publisher and Render Worker share this bound.
 */
export const DEFAULT_RENDER_PIPELINE_CAPACITY = 3;

const PIPELINE_LIBRARIES = ['pipelineLibrary', 'backgroundPipelineLibrary'] as const;
const PIPELINE_POLICY = ['viewportHitWarmup', 'backgroundPipelineLibraryConcurrency'] as const;
const DISPLAY_POLICY = ['outputColorSpace', 'renderBackend'] as const;
const STREAMING_BUDGETS = [
  'dynamicGeometryMeshBudgetBytes',
  'assetBudgetBytes',
  'textureMipSkip',
] as const;

export const PIPELINE_PREPARATION_FIELDS = [...PIPELINE_LIBRARIES, ...PIPELINE_POLICY] as const;
export const RENDER_HOST_FIELDS = [
  ...PIPELINE_PREPARATION_FIELDS,
  ...DISPLAY_POLICY,
  'staticShadowBudgetBytes',
  ...STREAMING_BUDGETS,
] as const;
/** The split source transfers pipeline libraries separately, once per receiver session. */
export const SPLIT_SOURCE_RENDER_FIELDS = [
  ...PIPELINE_POLICY,
  ...DISPLAY_POLICY,
  ...STREAMING_BUDGETS,
  'featureTextureReadbackBudgetBytes',
] as const;
export const REALM_RENDER_FIELDS = [
  ...SPLIT_SOURCE_RENDER_FIELDS,
  'staticShadowBudgetBytes',
] as const;

/** Project only admitted startup fields. Omitted options keep the receiver's defaults. */
export function rendererStartupFields<Options extends object, K extends keyof Options>(
  options: Options | undefined,
  keys: readonly K[],
): { [P in K]?: Exclude<Options[P], undefined> } {
  const fields: { [P in K]?: Exclude<Options[P], undefined> } = {};
  if (options === undefined) return fields;
  for (const key of keys) {
    const value = options[key];
    if (
      value === undefined ||
      ((key === 'viewportHitWarmup' || key === 'shadowWorkload') && value !== true)
    )
      continue;
    // TypeScript cannot distribute Exclude over an indexed generic after the presence check.
    fields[key] = value as Exclude<Options[K], undefined>;
  }
  return fields;
}

export function renderPipelineCapacityOf(
  capacity: ExecutionDiagnosticsOptions['renderPipelineCapacity'],
): 2 | 3 | 4 {
  return capacity === 2 || capacity === 4 ? capacity : DEFAULT_RENDER_PIPELINE_CAPACITY;
}

/** Shared bundler option projection for local, Engine Worker and Render Worker realms. */
export function createWorkerBundlerOptions(
  source: {
    readonly shaderManifestUrl?: string | undefined;
    readonly build?:
      | import('@forgeax/engine-runtime/internal/renderer-host').BundlerOptions['build']
      | undefined;
  },
  importTransport?: import('@forgeax/engine-runtime/internal/renderer-host').BundlerOptions['importTransport'],
): import('@forgeax/engine-runtime/internal/renderer-host').BundlerOptions | undefined {
  if (
    source.shaderManifestUrl === undefined &&
    source.build === undefined &&
    importTransport === undefined
  )
    return undefined;
  return {
    ...(source.shaderManifestUrl === undefined
      ? {}
      : { shaderManifestUrl: source.shaderManifestUrl }),
    ...(source.build === undefined ? {} : { build: source.build }),
    ...(importTransport === undefined ? {} : { importTransport }),
  };
}

/** Shared bounded RPC request harness with timeout, AbortSignal and finish-once settlement. */
export function dispatchWorkerRpc<T>(options: {
  readonly timeoutMs: number;
  readonly signal?: AbortSignal | undefined;
  readonly register: (finish: (value: T) => void) => () => boolean;
  readonly send: () => void;
  readonly onTimeout: () => T;
  readonly onAbort?: () => T;
  readonly onSendError: (cause: unknown) => T;
}): Promise<T> {
  return new Promise<T>((resolve) => {
    let unregister: (() => boolean) | undefined;
    const finish = (value: T) => {
      if (unregister === undefined || !unregister()) return;
      unregister = undefined;
      clearTimeout(timer);
      options.signal?.removeEventListener('abort', onAbort);
      resolve(value);
    };
    const onAbort = () => finish((options.onAbort ?? options.onTimeout)());
    const timer = setTimeout(() => finish(options.onTimeout()), options.timeoutMs);
    unregister = options.register(finish);
    options.signal?.addEventListener('abort', onAbort, { once: true });
    try {
      options.send();
    } catch (cause) {
      finish(options.onSendError(cause));
    }
  });
}

export class FrameCreditLedger {
  private completed = 0;
  private submitted = 0;
  private highWater = 0;
  private throttledTicks = 0;

  constructor(readonly worldIdentity: string) {}

  issue(
    deltaSeconds: number,
    sampleInput: () => InputBackendSample,
    canvasSize: CanvasDrawingBufferSize = { width: 0, height: 0 },
    sampleTimeSeconds?: number,
    temporalReset = false,
    render = true,
  ): ExecutionFrameMessage | undefined {
    if (this.hasCreditInFlight) {
      this.throttledTicks += 1;
      return undefined;
    }
    const frameId = ++this.submitted;
    this.highWater = Math.max(this.highWater, 1);
    return {
      kind: 'frame',
      worldIdentity: this.worldIdentity,
      frameId,
      deltaSeconds,
      ...(sampleTimeSeconds === undefined ? {} : { sampleTimeSeconds }),
      ...(temporalReset ? { temporalReset: true } : {}),
      ...(render ? {} : { render: false as const }),
      inputSample: sampleInput(),
      canvasWidth: canvasSize.width,
      canvasHeight: canvasSize.height,
    };
  }

  complete(
    message: ExecutionFrameCompletion | ExecutionSimulationCompletion,
  ): FrameCompletionDisposition {
    if (message.worldIdentity !== this.worldIdentity) return 'stale-world';
    if (message.frameId <= this.completed) return 'duplicate';
    if (message.frameId !== this.submitted) return 'late';
    this.completed = message.frameId;
    return 'accepted';
  }

  /** Accepts a completion driven autonomously by the Engine Worker without Host credit issuance. */
  completeAutonomous(
    message: ExecutionFrameCompletion | ExecutionSimulationCompletion,
  ): FrameCompletionDisposition {
    if (message.worldIdentity !== this.worldIdentity) return 'stale-world';
    if (message.frameId <= this.completed) return 'duplicate';
    if (message.frameId <= this.submitted) return 'late';
    this.submitted = message.frameId;
    this.completed = message.frameId;
    this.highWater = Math.max(this.highWater, 1);
    return 'accepted';
  }

  /** Advances the monotonic frame floor when a post-autonomous manual step was renumbered. */
  advanceFloor(frameId: number): void {
    const idle = !this.hasCreditInFlight;
    if (frameId > this.submitted) this.submitted = frameId;
    if (idle && frameId > this.completed) this.completed = frameId;
  }

  inspect(): ExecutionFrameInspection {
    return {
      submitted: this.submitted,
      completed: this.completed,
      inFlight: Number(this.hasCreditInFlight),
      highWater: this.highWater,
      throttledTicks: this.throttledTicks,
    };
  }

  get hasCreditInFlight(): boolean {
    return this.submitted !== this.completed;
  }

  /** A due Host tick waited for simulation or render-pipeline credit. */
  recordThrottledTick(): void {
    this.throttledTicks += 1;
  }

  /**
   * Admitted frames still owned by any stage, including split-render pictures
   * whose simulation credit has already returned. Never below `inFlight`.
   */
  observeDepth(depth: number): void {
    this.highWater = Math.max(this.highWater, depth);
  }
}

export interface ExecutionInitMessage {
  /** Already resolved Host construction intent; receivers never rematch devices. */
  readonly startup?: import('../configuration-types').EngineStartupPlan;
  readonly kind: 'init';
  /** App-owned startup policy also bounds Renderer realm creation and replacement. */
  readonly startupTimeoutMs: number | null;
  /**
   * App frame deadline (omitted: the App's 2 s default; null: none). The Render Worker's
   * GPU completion watchdog never fires before it, nor before 30 s.
   */
  readonly frameTimeoutMs?: number | null;
  readonly canvas: OffscreenCanvas;
  readonly bootstrapUrl: string;
  readonly bootstrapData?: import('./types').ExecutionBootstrapValue;
  readonly bootstrapPort?: MessagePort;
  /**
   * Worker end of the page video bridge. The page keeps the other end and
   * serves `<video>` frames for VideoAsset materials (graphics-extras
   * `createVideoFrameHost` / `installWorkerVideoSourceProvider`).
   */
  readonly videoPort?: MessagePort;
  /** Realm-serializable asset catalog configuration. */
  readonly assetCatalog?: ExecutionAssetCatalog;
  readonly shaderManifestUrl?: string;
  /** Exact checkout revision emitted by the host build-tool adapter. */
  readonly build?: string;
  readonly time?: import('@forgeax/engine-ecs').TimePolicy;
  readonly animation?: import('@forgeax/engine-animation').AnimationPlaybackOptions;
  readonly diagnostics?: import('./types').ExecutionDiagnosticsOptions;
  /** Installed in the Engine Worker and forwarded to the Render Worker realm. */
  readonly gpuStub?: import('@forgeax/engine-rhi-webgpu').WebGpuStubProfile;
  /** Renderer-realm display output color space; the Renderer owns negotiation. */
  readonly outputColorSpace?: import('@forgeax/engine-render').OutputColorSpace;
  /** Renderer backend preference, applied in whichever realm owns the Renderer. */
  readonly renderBackend?: import('@forgeax/engine-render').RendererOptions['renderBackend'];
  /**
   * Captured exact pipeline recipes, prepared before renderer initialization completes.
   * The Host supplies them with every message that starts a Renderer realm (`init`,
   * `rebuild`, `render-replace`); startup records drop them after handing them
   * to the active Renderer owner.
   */
  readonly pipelineLibrary?: import('@forgeax/engine-rhi').PipelineLibraryManifest;
  /** Captured recipes compiled after renderer readiness without blocking it. */
  readonly backgroundPipelineLibrary?: import('@forgeax/engine-rhi').PipelineLibraryManifest;
  readonly viewportHitWarmup?: boolean;
  readonly backgroundPipelineLibraryConcurrency?: number;
  readonly dynamicGeometryMeshBudgetBytes?: number;
  readonly staticShadowBudgetBytes?: number;
  readonly assetBudgetBytes?: number;
  /** Explicit aggregate in-flight cap for Worker feature-texture readbacks. */
  readonly featureTextureReadbackBudgetBytes?: number;
  readonly textureMipSkip?: number;
  /** Page load progress scope; Worker realms report load work to it. */
  readonly loadProgressScope?: string;
  readonly workers: import('./types').ExecutionSelection;
}

/** Realm-retained startup facts. Startup-only payloads are supplied by each starting message. */
export type RetainedExecutionInit = Omit<ExecutionInitMessage, 'pipelineLibrary'>;

export interface ExecutionHostControlMessage {
  readonly kind: 'host-control';
  readonly command: 'set-pointer-lock-allowed';
  readonly allowed: boolean;
}

export interface ExecutionReadyMessage {
  readonly kind: 'ready';
  readonly worldIdentity: string;
  readonly realm: 'worker';
  readonly workerWebGpu: boolean;
  /** True when the Engine Worker can pace split-render frames on its own native rAF loop. */
  readonly autonomousPacing?: boolean;
}

export interface ExecutionFaultMessage extends ExecutionFault {
  readonly kind: 'fault';
  readonly worldIdentity: string | null;
}

export interface ExecutionRebuildMessage {
  readonly kind: 'rebuild';
  readonly canvas?: OffscreenCanvas;
  readonly worldIdentity: string;
  readonly pipelineLibrary?: ExecutionInitMessage['pipelineLibrary'];
}

export interface ExecutionRenderReplaceMessage {
  readonly kind: 'render-replace';
  readonly epoch: number;
  readonly canvas: OffscreenCanvas;
  readonly pipelineLibrary?: ExecutionInitMessage['pipelineLibrary'];
  readonly backgroundPipelineLibrary?: ExecutionInitMessage['backgroundPipelineLibrary'];
}

export interface ExecutionRebuiltMessage {
  readonly kind: 'rebuilt';
  readonly previousWorldIdentity: string;
  readonly worldIdentity: string;
}

/** A serialized inspection request executed by the selected Engine realm. */
export interface ExecutionInspectMessage {
  readonly kind: 'inspect';
  readonly requestId: number;
  readonly code: string;
  /** World identity observed by the caller before the request was queued. */
  readonly worldIdentity: string;
}

export interface ExecutionInspectCancelMessage {
  readonly kind: 'inspect-cancel';
  readonly requestId: number;
  readonly worldIdentity: string;
}

export interface ExecutionInspectStartedMessage {
  readonly kind: 'inspect-started';
  readonly requestId: number;
  readonly worldIdentity: string;
}

/** Worker-side cancellation admission witness. `admitted` means execution may continue. */
export interface ExecutionInspectCanceledMessage {
  readonly kind: 'inspect-canceled';
  readonly requestId: number;
  readonly worldIdentity: string;
  readonly admitted: boolean;
}

export interface ExecutionInspectResultMessage {
  readonly kind: 'inspect-result';
  readonly requestId: number;
  readonly worldIdentity: string;
  readonly result:
    | { readonly ok: true; readonly value: unknown }
    | { readonly ok: false; readonly error: unknown };
}

/** Out-of-band profiler cleanup fenced to the capture's owning World. */
export interface ExecutionProfileFinishMessage {
  readonly kind: 'profile-finish';
  readonly worldIdentity?: string;
  readonly captureId?: string;
}

/** Simulation completion releases source credit; it is never a presentation witness. */
export interface ExecutionSimulationCompletion extends Omit<ExecutionFrameCompletion, 'kind'> {
  readonly kind: 'simulation-complete';
  readonly renderRejection?: Pick<ExecutionFaultMessage, 'code' | 'expected' | 'hint' | 'detail'>;
  /** True when paced autonomously by the Engine Worker's own native rAF loop. */
  readonly autonomous?: true;
  /** True when an autonomous simulation frame also published a render picture. */
  readonly rendered?: boolean;
  /** Measured Worker rAF interval in milliseconds for autonomous frames. */
  readonly frameIntervalMs?: number;
  /** Effective monotonic Render frame ID when a manual step followed an in-flight autonomous frame. */
  readonly resolvedFrameId?: number;
}

/** Enables, updates or disables autonomous Engine Worker frame pacing. */
export interface ExecutionAutonomousPacingMessage {
  readonly kind: 'autonomous-pacing';
  readonly active: boolean;
  readonly worldIdentity: string;
  readonly stopId?: number;
  readonly startFrameId?: number;
  readonly temporalReset?: boolean;
  readonly frameRateLimit?: number | null;
  readonly canvasWidth?: number;
  readonly canvasHeight?: number;
  readonly inputSample?: InputBackendSample;
  readonly audioState?: import('./types').ExecutionAudioReport;
  readonly rejectedAudioPublications?: readonly import('@forgeax/engine-audio').AudioClipIdentity[];
}

/** Asynchronous Host input, canvas and audio snapshot pushed during autonomous Worker pacing. */
export interface ExecutionHostStateMessage {
  readonly kind: 'host-state';
  readonly worldIdentity: string;
  readonly inputSample?: InputBackendSample;
  readonly canvasWidth?: number;
  readonly canvasHeight?: number;
  readonly audioState?: import('./types').ExecutionAudioReport;
  readonly rejectedAudioPublications?: readonly import('@forgeax/engine-audio').AudioClipIdentity[];
  readonly frameRateLimit?: number | null;
}

/** Host-owned surface transfer; both identities fence delayed recovery replies. */
export interface ExecutionSurfaceResultMessage {
  readonly kind: 'surface-result';
  readonly worldIdentity: string;
  readonly requestId: number;
  readonly result:
    | { readonly ok: true; readonly value: OffscreenCanvas }
    | {
        readonly ok: false;
        readonly error: Pick<AppError, 'code' | 'expected' | 'hint' | 'detail'>;
      };
}

export type HostToEngineMessage =
  | import('../configuration-apply').ConfigurationApplyRequest
  | ExecutionSurfaceResultMessage
  | ExecutionRenderReplaceMessage
  | ExecutionInitMessage
  | ExecutionFrameMessage
  | ExecutionAutonomousPacingMessage
  | ExecutionHostStateMessage
  | ExecutionRebuildMessage
  | ExecutionInspectMessage
  | ExecutionInspectCancelMessage
  | { readonly kind: 'input-clear' }
  | { readonly kind: 'input-lease-open' }
  /** The host is short of memory; the realm drops completed read caches. */
  | { readonly kind: 'memory-pressure' }
  | ExecutionProfileFinishMessage
  /** A page-owned pool Worker failed; the dispatcher replaces it. */
  | { readonly kind: 'task-worker-error'; readonly workerId: number; readonly message: string }
  | { readonly kind: 'browser-render-error'; readonly workerId: number; readonly message: string }
  | { readonly kind: 'dispose' };
/** Plain public error data; native Error cloning drops producer guidance. */
export interface SerializedRenderError {
  readonly code: RenderError['code'];
  readonly expected: string;
  readonly hint: string;
  readonly detail: unknown;
}

/** Actual Render Worker device facts copied with an asynchronous Renderer error. */
export interface RenderWorkerDiagnostics {
  readonly state?: import('@forgeax/engine-render').RendererState;
  readonly frameId?: number;
  readonly capabilities?: Pick<
    import('@forgeax/engine-rhi').RhiCaps,
    'backendKind' | 'compute' | 'storageBuffer'
  >;
  readonly limits?: Readonly<Record<string, number>>;
  readonly inspectionError?: string;
}

export interface ExecutionRenderErrorMessage {
  readonly kind: 'render-error';
  readonly identity: RenderPublicationIdentity;
  readonly worldIdentity: string;
  readonly error: SerializedRenderError;
  readonly renderer?: RenderWorkerDiagnostics;
  /** Only the first error is retained during the ready-to-listen handoff. */
  readonly omittedBeforeListenerCount?: number;
}

export type EngineToHostMessage =
  | import('../configuration-apply').ConfigurationApplyResponse
  /** A pool Worker for the Engine Worker's task dispatcher; the page creates it. */
  | { readonly kind: 'task-worker'; readonly workerId: number; readonly port: MessagePort }
  | { readonly kind: 'task-retire'; readonly workerId: number }
  | { readonly kind: 'browser-render-open'; readonly workerId: number; readonly port: MessagePort }
  | { readonly kind: 'browser-render-retire'; readonly workerId: number }
  /**
   * The Render Worker session posts its render-submitted / render-complete
   * notices on this port, so Host credit never queues behind an Engine World tick.
   */
  | { readonly kind: 'render-host-port'; readonly epoch: number; readonly port: MessagePort }
  | { readonly kind: 'surface-request'; readonly worldIdentity: string; readonly requestId: number }
  | { readonly kind: 'disposed'; readonly error?: unknown }
  | ExecutionSimulationCompletion
  | {
      readonly kind: 'render-ready';
      readonly epoch: number;
      readonly capabilities?: ExecutionRenderCapabilities;
      readonly limits?: ExecutionRenderLimits;
      /** Device texture bound for Host canvas sizing; not part of the report limits. */
      readonly maxTextureDimension2D?: number;
    }
  | ExecutionRenderErrorMessage
  | { readonly kind: 'render-lost'; readonly epoch: number; readonly detail: string }
  | {
      readonly kind: 'render-submitted';
      readonly epoch: number;
      readonly frame: ExecutionFrameSubmitted;
    }
  | {
      readonly kind: 'render-complete';
      readonly epoch: number;
      readonly frame: ExecutionFrameCompletion;
    }
  | {
      readonly kind: 'frame-admission';
      readonly worldIdentity: string;
      readonly frameId: number;
      readonly phase: 'render-wait' | 'render-preparation' | 'source';
    }
  | ExecutionReadyMessage
  | ExecutionFrameSubmitted
  | ExecutionFrameCompletion
  | ExecutionFaultMessage
  | ExecutionRebuiltMessage
  | ExecutionInspectStartedMessage
  | ExecutionInspectCanceledMessage
  | ExecutionInspectResultMessage
  | {
      readonly kind: 'autonomous-pacing-stopped';
      readonly worldIdentity: string;
      readonly stopId: number;
    }
  | ExecutionHostControlMessage;

export interface TaskWorkerConnectMessage {
  readonly kind: 'task-connect';
  readonly port: MessagePort;
}
