import type { HostAudioConsumer } from '@forgeax/engine-audio-webaudio';
import { attachBrowserInputBackend, type InputBackend } from '@forgeax/engine-input';
import {
  type DisplayFacts,
  type PlatformEvent,
  type PlatformRelease,
  releasePlatformResources,
} from '@forgeax/engine-platform';
import { createBrowserPlatform } from '@forgeax/engine-platform-browser';
import { beginLoadTimeline, err, ok, type Result } from '@forgeax/engine-types';
import {
  publishBrowserFrameCompleted,
  publishBrowserFrameSubmitted,
  resetBrowserFrameProgress,
} from '../browser-frame-signal';
import type { ConfiguredExecutionControl } from '../configuration-apply';
import { ConfigurationRequests, staleConfiguration } from '../configuration-apply';
import type { ConfiguredAppOptions } from '../configuration-core';
import {
  APP_ERROR_HINTS,
  APP_EXPECTED,
  AppError,
  type AppError as AppErrorType,
  makeAppError,
} from '../errors';
import { createAppHostAudio } from '../host-audio';
import { ErrorFanoutRegistry } from '../internal/error-fanout';
import { createFramePacer } from '../internal/frame-pacer';
import { browserInputOptions } from '../internal/input-attach';
import type { AppHostAdapter, AppStepFrameOptions, CanvasDrawingBufferSize } from '../types';
import { APP_PHASE_CATALOG, type AppDispatchError, type ExecutionApp } from '../types';
import { normalizeExecutionBootstrapUrl } from './bootstrap-url';
import { cloneExecutionReport } from './control';
import { emitExecutionDiagnostic, executionDiagnosticSink } from './diagnostic-events';
import { type EngineWorkerSession, startEngineWorker } from './engine-worker';
import { forwardGpuStub } from './gpu-stub';
import {
  type EngineToHostMessage,
  type ExecutionFaultMessage,
  type ExecutionFrameMessage,
  FrameCreditLedger,
  PIPELINE_PREPARATION_FIELDS,
  RENDER_HOST_FIELDS,
  rendererStartupFields,
  renderPipelineCapacityOf,
  withCompletedFrameEvidence,
} from './protocol';
import { createExecutionReport, executionAudioReport } from './report';
import type {
  ExecutionCapabilities,
  ExecutionMeasurement,
  ExecutionReport,
  ExecutionSelection,
} from './types';

function percentile(sorted: ArrayLike<number>, fraction: number): number {
  return (
    sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * fraction) - 1))] ?? 0
  );
}

function lowerBound(sorted: Float64Array, value: number): number {
  let first = 0;
  let end = sorted.length;
  while (first < end) {
    const mid = (first + end) >>> 1;
    if ((sorted[mid] as number) < value) first = mid + 1;
    else end = mid;
  }
  return first;
}

export function createMeasurementSeries(capacity = 240) {
  const values: number[] = [];
  let samples = 0;
  let sortedWindow: Float64Array | undefined;
  let sortedAt = 0;
  let expired: number | undefined;
  let measurement: ExecutionMeasurement | null = null;
  const isPlainNumber = (value: number) => Number.isFinite(value) && !Object.is(value, -0);
  return {
    add(value: number) {
      samples += 1;
      measurement = null;
      values.push(value);
      expired = values.length > capacity ? values.shift() : undefined;
    },
    inspect(): ExecutionMeasurement | null {
      if (measurement || samples === 0) return measurement;
      const added = values[values.length - 1] ?? 0;
      let sorted: ArrayLike<number>;
      if (
        sortedWindow &&
        sortedAt === samples - 1 &&
        expired !== undefined &&
        isPlainNumber(added)
      ) {
        if (added !== expired) {
          const from = lowerBound(sortedWindow, expired);
          const to = lowerBound(sortedWindow, added) - Number(added > expired);
          if (from < to) sortedWindow.copyWithin(from, from + 1, to + 1);
          else if (to < from) sortedWindow.copyWithin(to + 1, to, from);
          sortedWindow[to] = added;
        }
        sorted = sortedWindow;
      } else if (values.every(isPlainNumber)) {
        if (sortedWindow?.length !== values.length) sortedWindow = new Float64Array(values.length);
        sortedWindow.set(values);
        sorted = sortedWindow.sort();
      } else {
        sortedWindow = undefined;
        sorted = [...values].sort((a, b) => a - b);
      }
      sortedAt = samples;
      let jitter = 0;
      for (let i = 1; i < values.length; i += 1)
        jitter += Math.abs((values[i] ?? 0) - (values[i - 1] ?? 0));
      measurement = {
        samples,
        p50: percentile(sorted, 0.5),
        p95: percentile(sorted, 0.95),
        p99: percentile(sorted, 0.99),
        jitter: values.length < 2 ? 0 : jitter / (values.length - 1),
      };
      return measurement;
    },
    clear() {
      values.length = 0;
      sortedWindow = undefined;
      samples = 0;
      measurement = null;
    },
  };
}

export interface CreateWorkerExecutionAppOptions {
  readonly canvas: HTMLCanvasElement;
  readonly appOptions: ConfiguredAppOptions;
  /** Host-owned resize policy applied before each frame sent to the worker. */
  readonly syncCanvas?: (
    canvas: HTMLCanvasElement,
    display: DisplayFacts | undefined,
  ) => CanvasDrawingBufferSize;
  /**
   * Receives the Render Worker device's texture bound once it is ready, so
   * `syncCanvas` can leave the conservative startup budget. A replaced canvas
   * after device loss starts from that budget again.
   */
  readonly renderDeviceLimit?: (canvas: HTMLCanvasElement, maxTextureDimension2D: number) => void;
  readonly bundler?: AppHostAdapter;
  readonly capabilities: ExecutionCapabilities;
  readonly selection: ExecutionSelection;
  /**
   * Opt in to autonomous Worker-side rAF pacing when the Worker supports it.
   * Defaults to `false` (Host-driven rAF frame scheduling).
   */
  readonly autonomousPacing?: boolean;
}

/** One Engine Worker reply variant, selected by its closed `kind`. */
type HostMessage<K extends EngineToHostMessage['kind']> = Extract<
  EngineToHostMessage,
  { readonly kind: K }
>;

function lifecycleError(code: 'app-not-started' | 'app-already-running'): AppErrorType {
  return makeAppError(code, {});
}

function runtimeError(message: ExecutionFaultMessage): AppErrorType {
  if (message.code === 'shared-kernel-failed' && message.worldIdentity !== null)
    return makeAppError('app-execution-kernel-failed', {
      kernelName: message.kernelName ?? 'unknown',
      worldIdentity: message.worldIdentity,
      cause: message.detail,
    });
  return makeAppError('app-system-update-failed', {
    cause: message.detail,
    systemName: message.systemName,
  });
}

function platformError(cause: unknown): AppErrorType {
  return new AppError({
    code: 'app-system-update-failed',
    expected: 'native browser host facts and frame scheduling remain available',
    hint: 'inspect detail.cause and restore the canvas Window before recreating the App',
    detail: { cause },
  });
}

function releaseAfterFailure(cause: unknown, release: () => void): void {
  try {
    release();
  } catch (cleanupCause) {
    throw new AggregateError([cause, cleanupCause], 'Worker Host operation and cleanup failed', {
      cause,
    });
  }
}

function supportsAutonomousPacing(
  options: CreateWorkerExecutionAppOptions,
  executionOptions: NonNullable<ConfiguredAppOptions['execution']>,
  ready: EngineWorkerSession['ready'],
): boolean {
  const requested = options.autonomousPacing ?? executionOptions.autonomousPacing === true;
  return requested === true && options.selection.render.enabled && ready.autonomousPacing === true;
}

export async function createWorkerExecutionApp(
  options: CreateWorkerExecutionAppOptions,
): Promise<Result<ExecutionApp, AppErrorType>> {
  const executionOptions = options.appOptions.execution;
  if (executionOptions === undefined) throw new Error('execution options are required');
  const normalizedBootstrap = normalizeExecutionBootstrapUrl(executionOptions.bootstrap);
  if (!normalizedBootstrap.ok) return normalizedBootstrap;
  const bootstrapUrl = normalizedBootstrap.value;
  const binding = options.appOptions.assetRuntimeBinding;
  const assetCatalog =
    executionOptions.assetCatalog ??
    (binding === undefined
      ? undefined
      : {
          url: binding.catalogUrl,
          expectedScope: { scopeId: binding.scopeId, generation: binding.generation },
          runtimeBinding: binding,
        });
  const startupTimeoutMs =
    executionOptions.startupTimeoutMs === undefined ? 10_000 : executionOptions.startupTimeoutMs;
  const frameTimeoutMs =
    executionOptions.frameTimeoutMs === undefined ? 2_000 : executionOptions.frameTimeoutMs;
  const syncCanvas = options.syncCanvas;
  let canvas = options.canvas;
  const initialPlatform = createBrowserPlatform(canvas);
  if (!initialPlatform.ok) return err(platformError(initialPlatform.error));
  let platform = initialPlatform.value;
  let releasePlatformEvents: PlatformRelease | undefined;
  let display: DisplayFacts | undefined;
  let renderEpoch = 1;
  let lastSurfaceRequestId = 0;
  let started: Awaited<ReturnType<typeof startEngineWorker>>;
  // Main-realm view of Worker boot: spawn, module load, realm creation and ready.
  const endWorkerBoot = beginLoadTimeline('boot', 'engine-worker');
  try {
    resetBrowserFrameProgress(canvas);
    const workerStartOptions = () => ({
      canvas,
      bootstrapUrl,
      ...rendererStartupFields(executionOptions, [
        'bootstrapData',
        'bootstrapPort',
        'diagnostics',
        'featureTextureReadbackBudgetBytes',
      ]),
      ...(assetCatalog === undefined ? {} : { assetCatalog }),
      ...rendererStartupFields(options.bundler, ['shaderManifestUrl', 'build']),
      ...rendererStartupFields(options.appOptions, [
        'time',
        'animation',
        'startup',
        ...RENDER_HOST_FIELDS,
      ]),
      ...forwardGpuStub(options.appOptions),
      timeoutMs: startupTimeoutMs,
      frameTimeoutMs,
      workers: options.selection,
    });
    started = await startEngineWorker(workerStartOptions());
  } catch (cause) {
    releaseAfterFailure(cause, () => platform.dispose());
    throw cause;
  }
  endWorkerBoot(undefined, { ok: started.ok });
  if (!started.ok) {
    releaseAfterFailure(started.error, () => platform.dispose());
    return started;
  }

  const session: EngineWorkerSession = started.value;
  const configurationRequests = new ConfigurationRequests();
  const profiler = options.appOptions.profiler;
  const phaseCatalogRegistration = profiler?.registerPhaseCatalog('app', APP_PHASE_CATALOG);
  let releasePhaseCatalog =
    phaseCatalogRegistration?.ok === true ? phaseCatalogRegistration.value : undefined;
  const fanout = new ErrorFanoutRegistry(
    options.appOptions.silenceUnhandledErrors === undefined
      ? {}
      : { silenceUnhandledErrors: options.appOptions.silenceUnhandledErrors },
  );
  const attachInput = () =>
    options.appOptions.input === undefined
      ? attachBrowserInputBackend(canvas, {
          ...browserInputOptions(options.appOptions),
          onLockError: (detail) => fanout.fire(makeAppError('app-pointer-lock-failed', detail)),
        })
      : undefined;
  // The game commands the pointer-lock gate once and the startup owner the
  // input gate; a replacement canvas gets a fresh backend whose gates default
  // to open, so both commands must survive it.
  let pointerLockAllowed = true;
  let inputAllowed = true;
  const attachGatedInput = () => {
    const handle = attachInput();
    if (!pointerLockAllowed) handle?.backend.setPointerLockAllowed?.(false);
    if (!inputAllowed) handle?.backend.setInputAllowed?.(false);
    return handle;
  };
  let inputHandle = attachGatedInput();
  const physicalInput: InputBackend = {
    sample: () => {
      if (inputHandle === undefined) throw new Error('Host input was detached');
      return inputHandle.backend.sample();
    },
    clear: () => inputHandle?.backend.clear?.(),
    setPointerLockAllowed: (allowed) => {
      pointerLockAllowed = allowed;
      inputHandle?.backend.setPointerLockAllowed?.(allowed);
    },
    setInputAllowed: (allowed) => {
      inputAllowed = allowed;
      inputHandle?.backend.setInputAllowed?.(allowed);
    },
    detach: () => inputHandle?.backend.detach(),
  };
  // Resolve the decorator lazily so lightweight test hosts that provide only
  // the physical browser backend remain valid; production input exports it.
  let compositeFactory: typeof import('@forgeax/engine-input').makeCompositeBackend | undefined;
  try {
    const inputModule = (await import(
      '@forgeax/engine-input'
    )) as typeof import('@forgeax/engine-input');
    compositeFactory = inputModule.makeCompositeBackend;
  } catch {
    // Minimal test hosts may intentionally expose only the physical backend.
  }
  const resolveHostInput = () => {
    const input: InputBackend = options.appOptions.input ??
      (inputHandle === undefined
        ? undefined
        : typeof compositeFactory === 'function'
          ? compositeFactory(physicalInput)
          : physicalInput) ?? {
        sample: () => ({
          downKeys: new Set(),
          upKeys: new Set(),
          buttons: [false, false, false],
          movementX: 0,
          movementY: 0,
          wheelDelta: 0,
          focused: true,
          pointerLocked: false,
        }),
        detach: () => {},
      };
    return input;
  };
  const input = resolveHostInput();

  const postBestEffort = (message: Parameters<EngineWorkerSession['post']>[0]): boolean => {
    try {
      session.post(message);
      return true;
    } catch {
      // Terminal session or diagnostic cleanup never changes App lifecycle.
      return false;
    }
  };
  const clearWorkerInput = (): void => {
    postBestEffort({ kind: 'input-clear' });
  };
  const beginWorkerInputLease = (): void => {
    postBestEffort({ kind: 'input-lease-open' });
  };
  const finishWorkerProfiler = (expected?: {
    readonly worldIdentity?: string;
    readonly captureId?: string;
  }) => postBestEffort({ kind: 'profile-finish', ...(expected ?? {}) });
  const clearHostInjectedInput = (): void => {
    if (inputHandle === undefined) return;
    const value = input as {
      revokeInjectedLease?: () => void;
      clearInjected?: () => void;
    };
    value.revokeInjectedLease?.();
    if (value.revokeInjectedLease === undefined) value.clearInjected?.();
  };

  const initialReport = createExecutionReport(options.capabilities, options.selection);
  let report: ExecutionReport = {
    ...initialReport,
    ...(options.selection.render.enabled
      ? { render: { epoch: 1, state: 'alive' as const, submittedFrame: 0, completedFrame: 0 } }
      : {}),
    world: { ...initialReport.world, identity: session.ready.worldIdentity },
  };
  let state: 'idle' | 'running' | 'paused' | 'stopped' | 'faulted' = 'idle';
  let ledger = new FrameCreditLedger(session.ready.worldIdentity);
  const autonomousSupported = supportsAutonomousPacing(options, executionOptions, session.ready);
  let autonomousActive = false;
  let autonomousStopId = 0;
  let autonomousStopPending: number | undefined;
  let frameRateLimit: number | null = null;
  let hostStateSyncCancel: PlatformRelease | undefined;
  let cancelHostFrame: PlatformRelease | undefined;
  // One due browser tick can wait for Worker credit without another refresh wait.
  let frameDue = false;
  // Display callback time that made the pending frame due; a limited cadence
  // stays on that callback grid even when credit releases the frame later.
  let frameDueAt: number | undefined;
  const pacer = createFramePacer();
  let lastTimestamp: number | undefined;
  // A pre-pause completion cannot acknowledge the next frame's history reset.
  let temporalResetAfterFrame: number | undefined;
  let resumeAfterHostShow = false;
  let frameDeadline: ReturnType<typeof setTimeout> | undefined;
  type FrameAdmission = {
    readonly phase: HostMessage<'frame-admission'>['phase'];
    readonly session: EngineWorkerSession;
    readonly worldIdentity: string;
    readonly frameId: number;
  };
  let frameAdmission: FrameAdmission | undefined;
  let lastError: AppDispatchError | undefined;
  let rebuildResolve: ((result: Result<ExecutionReport, AppErrorType>) => void) | undefined;
  let rebuildInFlight: Promise<Result<ExecutionReport, AppErrorType>> | undefined;
  const hostFrameMeasurements = createMeasurementSeries();
  const engineMeasurements = createMeasurementSeries();
  const kernelMeasurements = createMeasurementSeries();
  const audioMeasurements = createMeasurementSeries();
  let musicFeedbackMs = 0;
  let audio: HostAudioConsumer;
  const rejectedAudioPublications = new Map<
    string,
    import('@forgeax/engine-audio').AudioClipIdentity
  >();
  try {
    audio = createAppHostAudio(options.appOptions, options.bundler);
  } catch (cause) {
    let failureCause = cause;
    try {
      releaseAfterFailure(cause, () =>
        releasePlatformResources([
          () => inputHandle?.(),
          () => releasePhaseCatalog?.(),
          () => platform.dispose(),
        ]),
      );
    } catch (failure) {
      failureCause = failure;
    }
    const disposed = await session.dispose();
    if (!disposed.ok)
      failureCause = new AggregateError(
        [failureCause, disposed.error],
        'Worker Host startup and cleanup failed',
        { cause: failureCause },
      );
    return err(makeAppError('app-plugin-activation-failed', { cause: failureCause }));
  }
  let frameSentAt = 0;
  let frameProfile = profiler?.activeSession();
  let profileFrameOpen = false;
  let hostFrameOpen = false;
  let nextInspectionId = 1;
  // Promise settlement is idempotent, so a request keeps no settled flag.
  interface PendingInspection {
    readonly resolve: (value: unknown) => void;
    readonly reject: (error: unknown) => void;
    readonly startedResolve: () => void;
    readonly startedReject: (error: unknown) => void;
    readonly worldIdentity: string;
    cancelResolve: ((admitted: boolean) => void) | undefined;
  }
  const pendingInspections = new Map<number, PendingInspection>();

  const rejectPendingInspections = (error: unknown): void => {
    for (const pending of pendingInspections.values()) {
      pending.reject(error);
      pending.startedReject(error);
      pending.cancelResolve?.(false);
    }
    pendingInspections.clear();
  };

  const setEngineHealth = (health: ExecutionReport['engine']['health']): void => {
    report = {
      ...report,
      engine: { ...report.engine, health },
      ...(health === 'stopped' && report.render !== undefined
        ? { render: { ...report.render, state: 'stopped' as const } }
        : {}),
    };
  };

  const finishProfile = (): void => {
    if (hostFrameOpen) frameProfile?.endPhase();
    if (profileFrameOpen) frameProfile?.endFrame();
    frameProfile = undefined;
    profileFrameOpen = false;
    hostFrameOpen = false;
    try {
      profiler?.activeSession()?.finish();
    } catch {}
    releasePhaseCatalog?.();
    releasePhaseCatalog = undefined;
  };

  const clearFrameAdmissionWatchdog = (expected?: Omit<FrameAdmission, 'phase'>): void => {
    if (
      expected !== undefined &&
      (frameAdmission === undefined ||
        frameAdmission.session !== expected.session ||
        frameAdmission.worldIdentity !== expected.worldIdentity ||
        frameAdmission.frameId !== expected.frameId)
    )
      return;
    if (frameDeadline !== undefined) clearTimeout(frameDeadline);
    frameDeadline = undefined;
    frameAdmission = undefined;
  };

  const cancelHostStateSync = (): void => {
    const release = hostStateSyncCancel;
    hostStateSyncCancel = undefined;
    release?.();
  };
  const cancelFrame = (): void => {
    frameDue = false;
    frameDueAt = undefined;
    cancelHostStateSync();
    const release = cancelHostFrame;
    cancelHostFrame = undefined;
    release?.();
  };
  const releasePlatform = (): void => {
    const release = releasePlatformEvents;
    releasePlatformEvents = undefined;
    releasePlatformResources([cancelFrame, () => release?.(), () => platform.dispose()]);
  };

  let disposal: ReturnType<EngineWorkerSession['dispose']> | undefined;
  const disposeSession = () => {
    configurationRequests.dispose();
    resetBrowserFrameProgress(canvas);
    rebuildResolve?.(err(lifecycleError('app-not-started')));
    rebuildResolve = undefined;
    rebuildInFlight = undefined;
    if (disposal === undefined) {
      let cleanupError: AppErrorType | undefined;
      try {
        releasePlatform();
      } catch (cause) {
        cleanupError = platformError(cause);
      }
      disposal = session.dispose().then((result) => {
        if (cleanupError === undefined) return result;
        return err(
          result.ok
            ? cleanupError
            : platformError(
                new AggregateError([cleanupError, result.error], 'Worker Host cleanup failed'),
              ),
        );
      });
    }
    return disposal;
  };

  const terminalFault = (message: ExecutionFaultMessage): void => {
    autonomousActive = false;
    autonomousStopPending = undefined;
    cancelFrame();
    if (message.partialWrite) resetBrowserFrameProgress(canvas);
    resumeAfterHostShow = false;
    clearFrameAdmissionWatchdog();
    const error = runtimeError(message);
    lastError = error;
    rejectPendingInspections(error);
    state = message.partialWrite ? 'faulted' : 'stopped';
    report = {
      ...report,
      engine: { ...report.engine, health: 'faulted' },
      ...(report.render === undefined
        ? {}
        : { render: { ...report.render, state: 'failed' as const } }),
      world: {
        identity: message.partialWrite ? message.worldIdentity : null,
        health: message.partialWrite ? 'poisoned' : report.world.health,
        partialWrite: message.partialWrite,
        retryable: message.retryable,
      },
      kernelDispatch: {
        ...report.kernelDispatch,
        reason: message.partialWrite ? 'poisoned' : report.kernelDispatch.reason,
      },
      fault: {
        source: message.source,
        code: message.code,
        expected: message.expected,
        hint: message.hint,
        detail: message.detail,
        ...(message.systemName === undefined ? {} : { systemName: message.systemName }),
        ...(message.kernelName === undefined ? {} : { kernelName: message.kernelName }),
        partialWrite: message.partialWrite,
        retryable: message.retryable,
      },
    };
    fanout.fire(error);
    if (!message.partialWrite) {
      audio.dispose();
      disposeSession();
    }
    finishProfile();
  };

  const armFrameAdmission = (
    worldIdentity: string,
    frameId: number,
    phase: FrameAdmission['phase'] = 'source',
  ): void => {
    const admission = {
      phase,
      session,
      worldIdentity,
      frameId,
    } as const;
    frameAdmission = admission;
    if (state !== 'running') return;
    // Render-credit waits can include GPU loss and replacement startup. An
    // explicit material demand expansion also prepares a new render closure.
    // Ordinary source execution retains its steady deadline.
    const timeoutMs =
      frameId === 1
        ? startupTimeoutMs
        : frameTimeoutMs === null || phase === 'source'
          ? frameTimeoutMs
          : startupTimeoutMs;
    if (timeoutMs === null) return;
    frameDeadline = setTimeout(() => {
      // The callback can remain queued after a matching submitted message
      // clears the timer. Keep the identity fence so it cannot fault a
      // later frame if the runtime delivers that stale callback.
      if (state !== 'running' || frameAdmission !== admission) return;
      terminalFault({
        kind: 'fault',
        worldIdentity: admission.worldIdentity,
        source: 'runtime',
        code: 'app-execution-deadline-exceeded',
        expected: APP_EXPECTED['app-execution-deadline-exceeded'],
        hint: APP_ERROR_HINTS['app-execution-deadline-exceeded'],
        detail: { phase: 'frame', timeoutMs },
        partialWrite: false,
        retryable: false,
      });
    }, timeoutMs);
  };

  // Source frame IDs are monotonic across renderer replacement. A lost epoch
  // retires its outstanding frames; a new baseline starts at this floor.
  let renderRecoveryFloor = 0;
  // Only issued pictures own Render Worker capacity. Simulation-only ticks
  // never enter this bounded roster, even if the GPU stops returning credit.
  const pendingRenderFrames: number[] = [];
  const renderPipelineCapacity = renderPipelineCapacityOf(
    options.appOptions.startup?.settings.execution?.renderPipelineCapacity ??
      executionOptions.diagnostics?.renderPipelineCapacity,
  );
  type AdmissionMessage =
    | Extract<
        EngineToHostMessage,
        { kind: 'render-complete' | 'simulation-complete' | 'frame-complete' }
      >
    | ExecutionFrameMessage;
  const traceAdmission = (
    event: 'host-tick-due' | 'host-admission' | 'host-ack-entry' | 'host-ack-accepted',
    outcome: string,
    message?: AdmissionMessage,
  ): void => {
    const sink = executionDiagnosticSink();
    if (sink === undefined) return;
    const frame = message === undefined ? undefined : 'frame' in message ? message.frame : message;
    emitExecutionDiagnostic(sink, {
      event,
      outcome:
        outcome === 'render-blocked'
          ? report.render?.state === 'rebuilding'
            ? 'render-rebuilding'
            : 'render-credit'
          : outcome,
      worldIdentity: report.world.identity,
      frameId: frame?.frameId ?? null,
      messageWorldIdentity: frame?.worldIdentity ?? null,
      deviceGeneration:
        frame !== undefined && 'deviceGeneration' in frame
          ? (frame.deviceGeneration ?? null)
          : null,
      messageKind: message?.kind ?? null,
      messageRenderEpoch: message !== undefined && 'epoch' in message ? message.epoch : null,
      renderEpoch: report.render?.epoch ?? null,
      state,
      frameDue,
      ledger: ledger.inspect(),
      renderCompletedFrame: report.render?.completedFrame ?? null,
      renderRecoveryFloor,
      renderState: report.render?.state ?? null,
      capacity: renderPipelineCapacity,
    });
  };
  // Admitted pictures not yet GPU-complete; without split rendering only the
  // simulation credit is in flight.
  const pipelineDepth = (): number =>
    Math.max(Number(ledger.hasCreditInFlight), pendingRenderFrames.length);
  const retireRenderFrames = (completedFrame: number): void => {
    while (pendingRenderFrames[0] !== undefined && pendingRenderFrames[0] <= completedFrame)
      pendingRenderFrames.shift();
  };
  const renderBlocked = (): boolean => {
    if (report.render === undefined) return false;
    if (report.render.state === 'rebuilding') return true;
    return pipelineDepth() >= renderPipelineCapacity;
  };
  /** True when the due frame was issued or cannot be issued in this state. */
  const admitFrame = (): boolean => {
    if (state !== 'running') {
      traceAdmission('host-admission', 'not-running');
      return true;
    }
    if (ledger.hasCreditInFlight) {
      traceAdmission('host-admission', 'simulation-in-flight');
      return false;
    }
    if (report.render?.state === 'rebuilding') {
      traceAdmission('host-admission', 'render-blocked');
      return false;
    }
    // A healthy but full Render Worker only limits picture publication.
    const render = !renderBlocked();
    // Sample input and native platform time at admission, including when an
    // ACK releases a tick that became due while a Worker still owned credit.
    const time = platform.now();
    if (!time.ok) {
      failPlatform(time.error);
      return true;
    }
    frameDue = false;
    const timestamp = time.value;
    const deltaSeconds = lastTimestamp === undefined ? 0 : (timestamp - lastTimestamp) / 1_000;
    lastTimestamp = timestamp;
    pacer.admitted(frameDueAt ?? timestamp);
    frameDueAt = undefined;
    // Lease the next tick ahead of the frame. The Engine Worker serves both on
    // one ordered channel and updates the World synchronously, so a lease that
    // followed the frame would be registered only after that update and a
    // display tick falling inside a long update would be lost.
    scheduleFrame();
    // A lease the platform refused has already faulted the session.
    if (state === 'running') postFrame(deltaSeconds, timestamp / 1_000, render);
    return true;
  };
  const currentCanvasSize = (): CanvasDrawingBufferSize =>
    syncCanvas?.(canvas, display) ?? {
      width: canvas.width,
      height: canvas.height,
    };
  const pushHostState = (): void => {
    if (!autonomousActive || state !== 'running' || report.world.identity === null) return;
    const canvasSize = currentCanvasSize();
    const audioState = executionAudioReport(audio.state());
    postBestEffort({
      kind: 'host-state',
      worldIdentity: report.world.identity,
      inputSample: input.sample(),
      canvasWidth: canvasSize.width,
      canvasHeight: canvasSize.height,
      audioState,
      ...(rejectedAudioPublications.size
        ? { rejectedAudioPublications: [...rejectedAudioPublications.values()] }
        : {}),
    });
    rejectedAudioPublications.clear();
  };
  const scheduleHostStateSync = (): void => {
    if (!autonomousActive || state !== 'running' || !platform.visible()) return;
    if (hostStateSyncCancel !== undefined) return;
    const requested = platform.requestFrame(() => {
      hostStateSyncCancel = undefined;
      if (!autonomousActive || state !== 'running' || !platform.visible()) return;
      pushHostState();
      scheduleHostStateSync();
    });
    if (requested.ok) hostStateSyncCancel = requested.value;
  };
  const enableAutonomousPacing = (temporalReset: boolean): void => {
    if (
      !autonomousSupported ||
      autonomousActive ||
      state !== 'running' ||
      !platform.visible() ||
      report.world.identity === null ||
      report.render?.state === 'rebuilding' ||
      ledger.hasCreditInFlight
    )
      return;
    autonomousActive = true;
    autonomousStopPending = undefined;
    clearFrameAdmissionWatchdog();
    const canvasSize = currentCanvasSize();
    const audioState = executionAudioReport(audio.state());
    session.post({
      kind: 'autonomous-pacing',
      active: true,
      worldIdentity: report.world.identity,
      startFrameId: ledger.inspect().submitted,
      ...(temporalReset ? { temporalReset: true } : {}),
      frameRateLimit,
      canvasWidth: canvasSize.width,
      canvasHeight: canvasSize.height,
      inputSample: input.sample(),
      audioState,
      ...(rejectedAudioPublications.size
        ? { rejectedAudioPublications: [...rejectedAudioPublications.values()] }
        : {}),
    });
    rejectedAudioPublications.clear();
    scheduleHostStateSync();
  };
  const disableAutonomousPacing = (): void => {
    cancelHostStateSync();
    if (!autonomousActive) return;
    autonomousActive = false;
    if (report.world.identity === null) return;
    const stopId = ++autonomousStopId;
    if (
      postBestEffort({
        kind: 'autonomous-pacing',
        active: false,
        worldIdentity: report.world.identity,
        stopId,
      })
    )
      autonomousStopPending = stopId;
  };
  /**
   * Issues one frame with credit; an omitted sample time lets the Worker
   * advance its render-sample clock by the delta, as manual steps require.
   */
  const postFrame = (deltaSeconds: number, sampleTimeSeconds?: number, render = true): boolean => {
    const canvasSize = currentCanvasSize();
    const frame = ledger.issue(
      deltaSeconds,
      () => input.sample(),
      canvasSize,
      sampleTimeSeconds,
      temporalResetAfterFrame !== undefined,
      render,
    );
    if (frame === undefined) {
      traceAdmission('host-admission', 'not-issued');
      return false;
    }
    if (!render) temporalResetAfterFrame = frame.frameId;
    else if (report.render !== undefined) pendingRenderFrames.push(frame.frameId);
    ledger.observeDepth(pipelineDepth());
    traceAdmission('host-admission', render ? 'issued' : 'simulation-only', frame);
    frameProfile = profiler?.activeSession();
    profileFrameOpen = frameProfile?.beginFrame().ok ?? false;
    hostFrameOpen = profileFrameOpen
      ? (frameProfile?.beginPhase('app', 'host-frame').ok ?? false)
      : false;
    frameSentAt = performance.now();
    armFrameAdmission(frame.worldIdentity, frame.frameId);
    const musicFeedbackStarted = performance.now();
    const audioState = executionAudioReport(audio.state());
    session.post({
      ...frame,
      audioState,
      ...(rejectedAudioPublications.size
        ? { rejectedAudioPublications: [...rejectedAudioPublications.values()] }
        : {}),
    });
    rejectedAudioPublications.clear();
    // Charge snapshot creation and synchronous publication as well as consumption.
    musicFeedbackMs = performance.now() - musicFeedbackStarted;
    return true;
  };
  const stepFrame = (
    deltaSeconds: number,
    options?: AppStepFrameOptions,
  ): Result<void, AppErrorType> => {
    const render = options?.render ?? true;
    const reason =
      state !== 'paused'
        ? 'state'
        : !Number.isFinite(deltaSeconds) || deltaSeconds < 0
          ? 'delta'
          : ledger.hasCreditInFlight || (render && renderBlocked())
            ? 'credit'
            : undefined;
    if (reason === undefined && postFrame(deltaSeconds, undefined, render)) return ok(undefined);
    return err(
      makeAppError('app-frame-step-invalid', {
        state: state === 'faulted' ? 'stopped' : state,
        deltaSeconds,
        reason: reason ?? 'credit',
      }),
    );
  };
  const onNativeFrame = (): void => {
    cancelHostFrame = undefined;
    if (state !== 'running' || !platform.visible()) return;
    const time = platform.now();
    if (!time.ok) {
      failPlatform(time.error);
      return;
    }
    if (!pacer.due(time.value)) {
      traceAdmission('host-tick-due', 'frame-rate-limit');
      scheduleFrame();
      return;
    }
    frameDue = true;
    frameDueAt = time.value;
    traceAdmission('host-tick-due', 'callback');
    if (admitFrame()) return;
    // Completion resumes this coalesced tick; count the wait once, as the
    // single-realm frame loop does. report() reads the live ledger.
    ledger.recordThrottledTick();
  };
  const rescheduleNativeFrame = (): void => {
    cancelHostFrame = undefined;
    scheduleFrame();
  };
  const scheduleFrame = (): void => {
    if (state !== 'running' || !platform.visible()) return;
    if (frameDue) {
      admitFrame();
      return;
    }
    if (cancelHostFrame !== undefined) return;
    // A supported Worker rAF can lag the Host display callback. Keep
    // one admission demand, fulfilled by the first native display callback;
    // neither clock may admit another frame after its sibling wins.
    let pending = true;
    let hostLease: (() => void) | undefined;
    let workerLease: (() => void) | undefined;
    const cancel = () => {
      if (!pending) return;
      pending = false;
      hostLease?.();
      workerLease?.();
    };
    const ready = () => {
      if (!pending) return;
      cancel();
      onNativeFrame();
    };
    const requested = platform.requestFrame(ready);
    if (requested.ok) {
      hostLease = requested.value;
      if (!pending) {
        hostLease();
        return;
      }
      cancelHostFrame = cancel;
      const nativeLease = session.requestFrame?.(ready, () => {});
      if (pending) workerLease = nativeLease;
      else nativeLease?.();
    } else {
      // Preserve a working Worker provider when the Host has no native clock.
      const nativeLease = session.requestFrame?.(onNativeFrame, rescheduleNativeFrame);
      if (nativeLease !== undefined) cancelHostFrame = nativeLease;
      else failPlatform(requested.error);
    }
  };

  const failPlatform = (cause: unknown): void => {
    const error = platformError(cause);
    terminalFault({
      kind: 'fault',
      worldIdentity: report.world.identity,
      source: 'runtime',
      code: error.code,
      expected: error.expected,
      hint: error.hint,
      detail: error.detail,
      partialWrite: false,
      retryable: false,
    });
  };
  const pauseFrames = (): void => {
    state = 'paused';
    setEngineHealth('idle');
    disableAutonomousPacing();
    cancelFrame();
    if (frameDeadline !== undefined) clearTimeout(frameDeadline);
    frameDeadline = undefined;
  };
  const resumeFrames = (): void => {
    lastTimestamp = undefined;
    temporalResetAfterFrame = ledger.inspect().submitted;
    resumeAfterHostShow = !platform.visible();
    if (resumeAfterHostShow) return;
    state = 'running';
    setEngineHealth('running');
    if (autonomousSupported) {
      enableAutonomousPacing(true);
      return;
    }
    if (frameAdmission !== undefined)
      armFrameAdmission(frameAdmission.worldIdentity, frameAdmission.frameId, frameAdmission.phase);
    scheduleFrame();
  };
  const onPlatformEvent = (event: PlatformEvent): void => {
    if (state === 'stopped' || state === 'faulted') return;
    if (event.kind === 'visibility') {
      if (!event.visible) {
        input.clear?.();
        clearHostInjectedInput();
        clearWorkerInput();
        if (state === 'running') {
          resumeAfterHostShow = true;
          pauseFrames();
        }
      } else if (resumeAfterHostShow && state === 'paused') resumeFrames();
    } else if (event.kind === 'display') {
      display = event.display;
      if (autonomousActive && report.world.identity !== null) {
        const canvasSize = currentCanvasSize();
        postBestEffort({
          kind: 'host-state',
          worldIdentity: report.world.identity,
          canvasWidth: canvasSize.width,
          canvasHeight: canvasSize.height,
        });
      }
    } else if (event.kind === 'surface-lost') failPlatform(event.cause);
    else if (event.kind === 'memory-pressure') postBestEffort({ kind: 'memory-pressure' });
  };
  const subscribePlatform = (): void => {
    if (syncCanvas !== undefined) {
      const current = platform.display();
      if (!current.ok) throw platformError(current.error);
      display = current.value;
    }
    const subscribed = platform.subscribe(onPlatformEvent);
    if (!subscribed.ok) throw platformError(subscribed.error);
    releasePlatformEvents = subscribed.value;
  };

  const replaceCanvas = (): OffscreenCanvas => {
    const replacement = canvas.cloneNode(false) as HTMLCanvasElement;
    clearHostInjectedInput();
    inputHandle?.();
    canvas.replaceWith(replacement);
    resetBrowserFrameProgress(canvas);
    canvas = replacement;
    const nextPlatform = createBrowserPlatform(canvas).unwrap();
    try {
      releasePlatform();
      platform = nextPlatform;
      subscribePlatform();
    } catch (cause) {
      releaseAfterFailure(cause, () => nextPlatform.dispose());
      throw cause;
    }
    inputHandle = attachGatedInput();
    return canvas.transferControlToOffscreen();
  };
  // Every Worker reply for a request is fenced to the World the request was
  // admitted against; a reply from any other World ends the request as stale.
  const liveInspection = (
    message: Extract<EngineToHostMessage, { readonly requestId: number }>,
  ): PendingInspection | undefined => {
    const pending = pendingInspections.get(message.requestId);
    if (pending === undefined || message.worldIdentity === pending.worldIdentity) return pending;
    pendingInspections.delete(message.requestId);
    const stale = Object.assign(new Error('The inspection crossed a World rebuild'), {
      code: 'live-world-stale',
    });
    pending.reject(stale);
    pending.startedReject(stale);
    pending.cancelResolve?.(true);
    return undefined;
  };
  const postSurfaceFailure = (
    message: HostMessage<'surface-request'>,
    error: AppErrorType,
  ): void => {
    session.post({
      kind: 'surface-result',
      worldIdentity: message.worldIdentity,
      requestId: message.requestId,
      result: err({
        code: error.code,
        expected: error.expected,
        hint: error.hint,
        detail: error.detail,
      }),
    });
  };
  const onRenderError = (message: HostMessage<'render-error'>): void => {
    if (
      message.identity.epoch !== renderEpoch ||
      message.worldIdentity !== report.world.identity ||
      state === 'stopped' ||
      state === 'faulted'
    )
      return;
    const error = makeAppError('app-system-update-failed', {
      cause: {
        ...message.error,
        renderIdentity: message.identity,
        worldIdentity: message.worldIdentity,
        ...(message.renderer === undefined ? {} : { renderer: message.renderer }),
        ...(message.omittedBeforeListenerCount === undefined
          ? {}
          : { omittedBeforeListenerCount: message.omittedBeforeListenerCount }),
      },
    });
    lastError = error;
    fanout.fire(error);
  };
  const onSurfaceRequest = (message: HostMessage<'surface-request'>): void => {
    if (
      options.selection.render.enabled ||
      message.worldIdentity !== report.world.identity ||
      message.requestId <= lastSurfaceRequestId ||
      state === 'stopped' ||
      state === 'faulted'
    ) {
      postSurfaceFailure(message, lifecycleError('app-not-started'));
      return;
    }
    lastSurfaceRequestId = message.requestId;
    try {
      options.appOptions.input?.clear?.();
      const offscreen = replaceCanvas();
      session.post(
        {
          kind: 'surface-result',
          worldIdentity: message.worldIdentity,
          requestId: message.requestId,
          result: ok(offscreen),
        },
        [offscreen],
      );
    } catch (cause) {
      postSurfaceFailure(message, makeAppError('app-system-update-failed', { cause }));
    }
  };
  const onRenderReady = (message: HostMessage<'render-ready'>): void => {
    if (message.epoch !== renderEpoch || state === 'stopped' || state === 'faulted') return;
    const recovered = report.render?.state === 'rebuilding';
    if (report.render !== undefined)
      report = {
        ...report,
        render: {
          ...report.render,
          state: 'alive',
          ...(message.capabilities === undefined ? {} : { capabilities: message.capabilities }),
          ...(message.limits === undefined ? {} : { limits: message.limits }),
        },
      };
    if (message.maxTextureDimension2D !== undefined)
      options.renderDeviceLimit?.(canvas, message.maxTextureDimension2D);
    if (recovered && ledger.hasCreditInFlight && report.world.identity !== null)
      armFrameAdmission(report.world.identity, ledger.inspect().submitted);
    if (state === 'running') {
      if (autonomousSupported) enableAutonomousPacing(recovered);
      else scheduleFrame();
    }
  };
  const onRenderLost = (message: HostMessage<'render-lost'>): void => {
    if (message.epoch <= renderEpoch || state === 'stopped' || state === 'faulted') return;
    disableAutonomousPacing();
    renderEpoch = message.epoch;
    renderRecoveryFloor = ledger.inspect().completed;
    retireRenderFrames(renderRecoveryFloor);
    clearFrameAdmissionWatchdog();
    report = {
      ...report,
      render: {
        epoch: renderEpoch,
        state: 'rebuilding',
        submittedFrame: 0,
        completedFrame: 0,
        lastLoss: { epoch: renderEpoch, cause: message.detail },
      },
    };
    const offscreen = replaceCanvas();
    session.post(
      {
        kind: 'render-replace',
        epoch: renderEpoch,
        canvas: offscreen,
        ...rendererStartupFields(options.appOptions, PIPELINE_PREPARATION_FIELDS),
      },
      [offscreen],
    );
  };
  // Render Worker frame facts belong to the current render epoch and World.
  const acceptsRenderFrame = (
    message: HostMessage<'render-submitted' | 'render-complete'>,
  ): boolean =>
    message.epoch === renderEpoch &&
    message.frame.worldIdentity === report.world.identity &&
    report.render?.state !== 'rebuilding' &&
    state !== 'stopped' &&
    state !== 'faulted';
  const updateRenderProgress = (kind: 'submitted' | 'completed', frameId: number): void => {
    report = {
      ...report,
      render: {
        ...report.render,
        epoch: renderEpoch,
        state: 'alive',
        submittedFrame: kind === 'submitted' ? frameId : (report.render?.submittedFrame ?? frameId),
        completedFrame: kind === 'completed' ? frameId : (report.render?.completedFrame ?? 0),
      },
    };
  };
  const onRenderSubmitted = (message: HostMessage<'render-submitted'>): void => {
    if (
      !acceptsRenderFrame(message) ||
      message.frame.frameId <= (report.render?.submittedFrame ?? 0)
    )
      return;
    updateRenderProgress('submitted', message.frame.frameId);
    options.appOptions.configurationObserver?.('submitted', message.frame);
    publishBrowserFrameSubmitted(canvas, message.frame);
  };
  const onRenderComplete = (message: HostMessage<'render-complete'>): void => {
    traceAdmission('host-ack-entry', 'callback', message);
    if (
      !acceptsRenderFrame(message) ||
      message.frame.frameId <= (report.render?.completedFrame ?? 0)
    )
      return;
    retireRenderFrames(message.frame.frameId);
    updateRenderProgress('completed', message.frame.frameId);
    traceAdmission('host-ack-accepted', 'render-complete', message);
    options.appOptions.configurationObserver?.('completed', message.frame);
    publishBrowserFrameCompleted(canvas, {
      ...message.frame,
      deviceGeneration: message.frame.deviceGeneration ?? 0,
      presentation: message.frame.presentation ?? 'pending',
    });
    if (state === 'running' && !autonomousActive) scheduleFrame();
  };
  const onFrameAdmission = (message: HostMessage<'frame-admission'>): void => {
    const admission = frameAdmission;
    if (
      (state !== 'running' && state !== 'paused') ||
      report.render?.state !== 'alive' ||
      admission === undefined ||
      admission.session !== session ||
      admission.worldIdentity !== message.worldIdentity ||
      admission.frameId !== message.frameId ||
      admission.phase === message.phase
    )
      return;
    clearFrameAdmissionWatchdog(admission);
    armFrameAdmission(message.worldIdentity, message.frameId, message.phase);
  };
  const onFrameSubmitted = (message: HostMessage<'frame-submitted'>): void => {
    const admission = frameAdmission;
    if (
      admission === undefined ||
      admission.session !== session ||
      admission.worldIdentity !== report.world.identity ||
      admission.worldIdentity !== message.worldIdentity ||
      admission.frameId !== message.frameId
    )
      return;
    clearFrameAdmissionWatchdog(admission);
    options.appOptions.configurationObserver?.('submitted', message);
    publishBrowserFrameSubmitted(canvas, message);
  };
  const recordRenderRejection = (
    message: HostMessage<'frame-complete' | 'simulation-complete'>,
  ): AppErrorType | undefined => {
    if (message.kind !== 'simulation-complete' || message.renderRejection === undefined)
      return undefined;
    const rejection = new AppError({
      code: 'app-system-update-failed',
      expected: 'a frame reaches Renderer queue acceptance',
      hint: 'the World completed but this frame was aborted; retain gameplay isolation while the next frame retries',
      detail: { cause: message.renderRejection },
    });
    lastError = rejection;
    return rejection;
  };
  // Engine-only rejection settles simulation credit without accepting a
  // picture. Keep the reset for its retry. Split rendering has already
  // accepted this reset into its publication; replacement seeds a new baseline.
  const settleTemporalReset = (
    message: HostMessage<'frame-complete' | 'simulation-complete'>,
  ): void => {
    if (
      temporalResetAfterFrame !== undefined &&
      message.frameId > temporalResetAfterFrame &&
      (message.kind !== 'simulation-complete' || message.renderRejection === undefined)
    )
      temporalResetAfterFrame = undefined;
  };
  const publishWorkerFrameCompleted = (message: HostMessage<'frame-complete'>): void => {
    options.appOptions.configurationObserver?.('completed', message);
    publishBrowserFrameCompleted(
      canvas,
      withCompletedFrameEvidence(
        {
          frameId: message.frameId,
          deviceGeneration: message.deviceGeneration ?? 0,
          worldIdentity: message.worldIdentity,
          // Completion without the Render receipt's explicit presentation fact
          // is not evidence that the active scene is visible. Fail closed so a
          // protocol omission cannot dismiss the startup screen.
          presentation: message.presentation ?? 'pending',
        },
        message,
      ),
    );
  };
  const closeWorkerReportedPhases = (
    message: HostMessage<'frame-complete' | 'simulation-complete'>,
  ): void => {
    if (hostFrameOpen) frameProfile?.endPhase();
    if (!profileFrameOpen) return;
    frameProfile?.recordSkip({
      source: 'app',
      phase: 'engine-update',
      reason: `worker-report:${message.engineUpdateMs.toFixed(3)}ms`,
    });
    frameProfile?.recordSkip({
      source: 'app',
      phase: 'kernel-wait',
      reason: `worker-report:${message.kernelWaitMs.toFixed(3)}ms`,
    });
  };
  // Host-owned audio and gamepad feedback consume the Worker's frame intents.
  const consumeWorkerFrameIntents = (
    message: HostMessage<'frame-complete' | 'simulation-complete'>,
  ): number => {
    const audioStarted = performance.now();
    const audioProfileOpen = profileFrameOpen
      ? (frameProfile?.beginPhase('app', 'host-audio').ok ?? false)
      : false;
    for (const intent of message.audioIntents ?? []) {
      const rejected = audio.consume(intent);
      if (rejected) rejectedAudioPublications.set(`${rejected.owner}:${rejected.handle}`, rejected);
    }
    (options.appOptions.input ?? inputHandle?.backend)?.dispatchFeedback?.(
      message.feedbackIntents ?? [],
    );
    if (audioProfileOpen) frameProfile?.endPhase();
    return performance.now() - audioStarted;
  };
  const recordWorkerFramePerformance = (
    message: HostMessage<'frame-complete' | 'simulation-complete'>,
    audioMs: number,
  ): void => {
    hostFrameMeasurements.add(performance.now() - frameSentAt);
    engineMeasurements.add(message.engineUpdateMs);
    kernelMeasurements.add(message.kernelWaitMs);
    audioMeasurements.add(audioMs + musicFeedbackMs);
    if (message.kernelDispatch !== undefined)
      report = { ...report, kernelDispatch: message.kernelDispatch };
  };
  const finishHostFrameProfile = (): void => {
    if (profileFrameOpen) frameProfile?.endFrame();
    frameProfile = undefined;
    profileFrameOpen = false;
    hostFrameOpen = false;
  };
  const trackAutonomousRenderFrame = (message: HostMessage<'simulation-complete'>): void => {
    if (message.rendered === true && report.render !== undefined) {
      if (message.frameId > (report.render.completedFrame ?? 0)) {
        pendingRenderFrames.push(message.frameId);
        while (pendingRenderFrames.length > renderPipelineCapacity) pendingRenderFrames.shift();
      }
      ledger.observeDepth(Math.max(1, pipelineDepth()));
      settleTemporalReset(message);
      return;
    }
    temporalResetAfterFrame = message.frameId;
  };
  const onAutonomousSimulationComplete = (message: HostMessage<'simulation-complete'>): void => {
    if (message.worldIdentity !== report.world.identity) return;
    if (!ledger.hasCreditInFlight) {
      if (ledger.completeAutonomous(message) !== 'accepted') return;
      trackAutonomousRenderFrame(message);
    }
    const audioMs = consumeWorkerFrameIntents(message);
    hostFrameMeasurements.add(message.frameIntervalMs ?? message.engineUpdateMs);
    engineMeasurements.add(message.engineUpdateMs);
    kernelMeasurements.add(message.kernelWaitMs);
    audioMeasurements.add(audioMs);
    if (message.kernelDispatch !== undefined)
      report = { ...report, kernelDispatch: message.kernelDispatch };
  };
  const onWorkerFrameCompletion = (
    message: HostMessage<'frame-complete' | 'simulation-complete'>,
  ): void => {
    if (message.kind === 'simulation-complete' && message.autonomous === true) {
      onAutonomousSimulationComplete(message);
      return;
    }
    traceAdmission('host-ack-entry', 'callback', message);
    if (ledger.complete(message) !== 'accepted') return;
    autonomousStopPending = undefined;
    if (message.kind === 'simulation-complete' && message.resolvedFrameId !== undefined)
      ledger.advanceFloor(message.resolvedFrameId);
    traceAdmission('host-ack-accepted', 'simulation-credit', message);
    const renderRejectionError = recordRenderRejection(message);
    settleTemporalReset(message);
    if (message.kind === 'frame-complete') publishWorkerFrameCompleted(message);
    clearFrameAdmissionWatchdog({
      session,
      worldIdentity: message.worldIdentity,
      frameId: message.frameId,
    });
    closeWorkerReportedPhases(message);
    const audioMs = consumeWorkerFrameIntents(message);
    recordWorkerFramePerformance(message, audioMs);
    finishHostFrameProfile();
    if (state === 'running') {
      if (autonomousSupported) enableAutonomousPacing(temporalResetAfterFrame !== undefined);
      else scheduleFrame();
    }
    if (renderRejectionError !== undefined) fanout.fire(renderRejectionError);
  };
  // A failed replacement audio consumer faults the rebuild terminally.
  const replaceHostAudio = (message: HostMessage<'rebuilt'>): boolean => {
    audio.dispose();
    rejectedAudioPublications.clear();
    try {
      audio = createAppHostAudio(options.appOptions, options.bundler);
      return true;
    } catch (cause) {
      const error = makeAppError('app-plugin-activation-failed', { cause });
      rebuildResolve?.(err(error));
      rebuildResolve = undefined;
      terminalFault({
        kind: 'fault',
        source: 'rebuild',
        code: error.code,
        expected: error.expected,
        hint: error.hint,
        detail: error.detail,
        worldIdentity: message.worldIdentity,
        partialWrite: false,
        retryable: true,
      });
      return false;
    }
  };
  const onRebuilt = (message: HostMessage<'rebuilt'>): void => {
    autonomousActive = false;
    autonomousStopPending = undefined;
    cancelHostStateSync();
    clearFrameAdmissionWatchdog();
    rejectPendingInspections(
      new Error('The previous World was replaced before inspection execution.'),
    );
    if (!replaceHostAudio(message)) return;
    ledger = new FrameCreditLedger(message.worldIdentity);
    renderRecoveryFloor = 0;
    pendingRenderFrames.length = 0;
    hostFrameMeasurements.clear();
    engineMeasurements.clear();
    kernelMeasurements.clear();
    audioMeasurements.clear();
    state = 'idle';
    frameDue = false;
    frameDueAt = undefined;
    resumeAfterHostShow = false;
    temporalResetAfterFrame = undefined;
    const freshReport = createExecutionReport(report.capabilities, report.workers);
    report = {
      ...report,
      ...freshReport,
      audio: report.audio,
      // The rebuilt ACK follows complete source, kernel and renderer startup.
      // Its earlier render-ready event was ignored while the old World was faulted.
      ...(report.render === undefined
        ? {}
        : {
            render: {
              epoch: renderEpoch,
              state: 'alive' as const,
              submittedFrame: 0,
              completedFrame: 0,
            },
          }),
      world: { ...freshReport.world, identity: message.worldIdentity },
      frame: ledger.inspect(),
    };
    rebuildResolve?.(ok(cloneExecutionReport(report)));
    rebuildResolve = undefined;
    rebuildInFlight = undefined;
  };
  const onHostControl = (message: HostMessage<'host-control'>): void => {
    if (message.command === 'set-pointer-lock-allowed')
      input.setPointerLockAllowed?.(message.allowed);
  };
  const onInspectResult = (message: HostMessage<'inspect-result'>): void => {
    const pending = liveInspection(message);
    if (pending === undefined) return;
    pendingInspections.delete(message.requestId);
    pending.startedResolve();
    pending.cancelResolve?.(true);
    if (message.result.ok) pending.resolve(message.result.value);
    else pending.reject(message.result.error);
  };
  const onInspectCanceled = (message: HostMessage<'inspect-canceled'>): void => {
    const pending = liveInspection(message);
    if (pending === undefined) return;
    pending.cancelResolve?.(message.admitted);
    pending.cancelResolve = undefined;
    if (message.admitted) {
      // Admission is authoritative. The cancel() witness lets the caller
      // stop waiting, while the result Promise remains pending until the
      // Worker posts inspect-result and closes the execution.
      pending.startedResolve();
      return;
    }
    pendingInspections.delete(message.requestId);
    const cancelled = Object.assign(
      new Error('The inspection was cancelled before Worker admission'),
      { code: 'live-eval-cancelled-before-execution' },
    );
    pending.reject(cancelled);
    pending.startedReject(cancelled);
  };
  function receiveHostControl(message: EngineToHostMessage): boolean {
    switch (message.kind) {
      case 'configuration-result':
        configurationRequests.receive(message);
        return true;
      case 'surface-request':
        onSurfaceRequest(message);
        return true;
      case 'autonomous-pacing-stopped':
        if (
          message.worldIdentity === report.world.identity &&
          message.stopId === autonomousStopPending
        )
          autonomousStopPending = undefined;
        return true;
      default:
        return false;
    }
  }
  session.listen((message: EngineToHostMessage) => {
    if (disposal !== undefined || receiveHostControl(message)) return;
    switch (message.kind) {
      // Startup readiness and the disposal ACK belong to the Worker session.
      case 'ready':
      case 'disposed':
        return;
      case 'render-error':
        onRenderError(message);
        return;
      case 'render-ready':
        onRenderReady(message);
        return;
      case 'render-lost':
        onRenderLost(message);
        return;
      case 'render-submitted':
        onRenderSubmitted(message);
        return;
      case 'render-complete':
        onRenderComplete(message);
        return;
      case 'frame-admission':
        onFrameAdmission(message);
        return;
      case 'frame-submitted':
        onFrameSubmitted(message);
        return;
      case 'frame-complete':
      case 'simulation-complete':
        onWorkerFrameCompletion(message);
        return;
      case 'fault':
        terminalFault(message);
        return;
      case 'rebuilt':
        onRebuilt(message);
        return;
      case 'host-control':
        onHostControl(message);
        return;
      case 'inspect-started':
        liveInspection(message)?.startedResolve();
        return;
      case 'inspect-result':
        onInspectResult(message);
        return;
      case 'inspect-canceled':
        onInspectCanceled(message);
        return;
    }
  });

  const remoteEval = (
    code: string,
    expectedWorldIdentity = report.world.identity ?? session.ready.worldIdentity,
  ): Promise<unknown> & {
    readonly started: Promise<void>;
    readonly cancel: () => Promise<boolean>;
  } => {
    const requestId = nextInspectionId++;
    let resolveStarted!: () => void;
    let rejectStarted!: (error: unknown) => void;
    const started = new Promise<void>((resolve, reject) => {
      resolveStarted = resolve;
      rejectStarted = reject;
    });
    // `started` is optional metadata. The main result remains the failure owner
    // when a caller does not subscribe to admission separately.
    void started.catch(() => undefined);
    let resolveResult!: (value: unknown) => void;
    let rejectResult!: (error: unknown) => void;
    const result = new Promise<unknown>((resolve, reject) => {
      resolveResult = resolve;
      rejectResult = reject;
    });
    if (state === 'stopped') {
      const error = lastError ?? lifecycleError('app-not-started');
      rejectResult(error);
      rejectStarted(error);
    } else {
      pendingInspections.set(requestId, {
        resolve: resolveResult,
        reject: rejectResult,
        startedResolve: resolveStarted,
        startedReject: rejectStarted,
        worldIdentity: expectedWorldIdentity,
        cancelResolve: undefined,
      });
      session.post({ kind: 'inspect', requestId, code, worldIdentity: expectedWorldIdentity });
    }
    let cancelPromise: Promise<boolean> | undefined;
    const cancel = (): Promise<boolean> => {
      const pending = pendingInspections.get(requestId);
      if (pending === undefined) return Promise.resolve(true);
      if (cancelPromise !== undefined) return cancelPromise;
      cancelPromise = new Promise<boolean>((resolve) => {
        pending.cancelResolve = resolve;
      });
      try {
        session.post({ kind: 'inspect-cancel', requestId, worldIdentity: expectedWorldIdentity });
      } catch {
        pending.cancelResolve?.(true);
        pending.cancelResolve = undefined;
      }
      return cancelPromise;
    };
    return Object.assign(result, { started, cancel });
  };

  const execution: ConfiguredExecutionControl = {
    applyConfiguration: async (plan, previousRevision) => {
      const world = report.world.identity;
      if (world === null || disposal !== undefined)
        return err(staleConfiguration('the Engine Worker is unavailable'));
      const result = await configurationRequests.request(plan, previousRevision, world, (message) =>
        session.post(message),
      );
      return report.world.identity === world
        ? result
        : err(staleConfiguration('the World was replaced during configuration'));
    },
    setFrameRateLimit: (framesPerSecond) => {
      pacer.setLimit(framesPerSecond);
      frameRateLimit = framesPerSecond;
      if (autonomousActive && report.world.identity !== null)
        postBestEffort({
          kind: 'host-state',
          worldIdentity: report.world.identity,
          frameRateLimit,
        });
    },
    report: () => {
      const frame = ledger.inspect();
      const reportedFrame =
        autonomousStopPending === undefined || frame.inFlight > 0
          ? frame
          : { ...frame, inFlight: 1 };
      return cloneExecutionReport({
        ...report,
        frame: reportedFrame,
        performance: {
          hostFrameMs: hostFrameMeasurements.inspect(),
          engineUpdateMs: engineMeasurements.inspect(),
          kernelWaitMs: kernelMeasurements.inspect(),
          hostAudioMs: audioMeasurements.inspect(),
        },
        audio: executionAudioReport(audio.state()),
      });
    },
    rebuild: () => {
      configurationRequests.invalidate('the World is rebuilding');
      if (rebuildInFlight !== undefined) return rebuildInFlight;
      if (state !== 'faulted' || report.world.identity === null)
        return Promise.resolve(
          err(
            makeAppError('app-execution-rebuild-failed', {
              worldIdentity: report.world.identity,
              cause: new Error('World is not in a rebuildable poisoned state.'),
            }),
          ),
        );
      rebuildInFlight = new Promise((resolve) => {
        rebuildResolve = resolve;
        options.appOptions.input?.clear?.();
        const offscreen = replaceCanvas();
        if (options.selection.render.enabled) {
          renderEpoch = 1;
          report = {
            ...report,
            render: { epoch: 1, state: 'rebuilding', submittedFrame: 0, completedFrame: 0 },
          };
        }
        session.post(
          {
            kind: 'rebuild',
            worldIdentity: report.world.identity as string,
            canvas: offscreen,
            ...(options.appOptions.pipelineLibrary === undefined
              ? {}
              : { pipelineLibrary: options.appOptions.pipelineLibrary }),
          },
          [offscreen],
        );
        if (startupTimeoutMs !== null)
          setTimeout(() => {
            if (rebuildResolve !== resolve) return;
            rebuildResolve = undefined;
            rebuildInFlight = undefined;
            resolve(
              err(
                makeAppError('app-execution-deadline-exceeded', {
                  phase: 'handshake',
                  timeoutMs: startupTimeoutMs,
                }),
              ),
            );
          }, startupTimeoutMs);
      });
      return rebuildInFlight;
    },
  };

  const teardownRuntime = (cancelPendingFrames: boolean): void => {
    if (cancelPendingFrames) {
      disableAutonomousPacing();
      cancelFrame();
      resumeAfterHostShow = false;
    } else {
      autonomousActive = false;
      cancelHostStateSync();
    }
    autonomousStopPending = undefined;
    clearFrameAdmissionWatchdog();
    clearHostInjectedInput();
    inputHandle?.();
    clearWorkerInput();
    audio.dispose();
    state = 'stopped';
    setEngineHealth('stopped');
    finishProfile();
  };

  const app: ExecutionApp = {
    get canvas() {
      return canvas;
    },
    execution,
    remoteEval,
    input,
    start: () => {
      if (state === 'running') return err(lifecycleError('app-already-running'));
      if (state === 'stopped' || state === 'faulted') return err(lifecycleError('app-not-started'));
      if (state === 'paused' || !platform.visible()) {
        state = 'paused';
        resumeFrames();
        return ok(undefined);
      }
      state = 'running';
      setEngineHealth('running');
      lastTimestamp = undefined;
      temporalResetAfterFrame = undefined;
      if (autonomousSupported) enableAutonomousPacing(false);
      else scheduleFrame();
      return ok(undefined);
    },
    stop: () => {
      if (state !== 'running' && state !== 'paused') return err(lifecycleError('app-not-started'));
      teardownRuntime(true);
      rejectPendingInspections(new Error('App stopped before inspection completed.'));
      void disposeSession();
      return ok(undefined);
    },
    dispose: async () => {
      if (state !== 'stopped') teardownRuntime(state === 'running' || state === 'paused');
      rejectPendingInspections(new Error('App disposed before inspection completed.'));
      return await disposeSession();
    },
    pause: () => {
      if (state === 'paused' && resumeAfterHostShow) {
        resumeAfterHostShow = false;
        return ok(undefined);
      }
      if (state !== 'running') return err(lifecycleError('app-not-started'));
      resumeAfterHostShow = false;
      pauseFrames();
      return ok(undefined);
    },
    resume: () => {
      if (state !== 'paused') return err(lifecycleError('app-not-started'));
      resumeFrames();
      return ok(undefined);
    },
    stepFrame,
    onError: (listener) => fanout.add(listener),
    get lastError() {
      return lastError;
    },
    clearInput: clearWorkerInput,
    beginInputLease: beginWorkerInputLease,
    finishProfiler: finishWorkerProfiler,
  };
  try {
    subscribePlatform();
  } catch (cause) {
    await app.dispose();
    return err(platformError(cause));
  }
  return ok(app);
}
