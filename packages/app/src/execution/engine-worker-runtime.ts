import { createCatalogSource } from '@forgeax/engine-assets-runtime';
import { stepRetainedBytes } from '@forgeax/engine-assets-runtime/internal';
import { type AudioIntent, createAudioIntentBackend } from '@forgeax/engine-audio';
import {
  createWorldContext,
  SHARED_KERNEL_EXECUTOR_RESOURCE_KEY,
  World,
} from '@forgeax/engine-ecs';
import type { KernelDispatchResult } from '@forgeax/engine-ecs/shared';
import {
  createVideoFrameEndpoint,
  installWorkerVideoSourceProvider,
  type VideoFrameEndpoint,
} from '@forgeax/engine-graphics-extras';
import {
  type CompositeInputLease,
  createGamepadFeedback,
  type InputBackend,
  type InputBackendSample,
  makeCompositeBackend,
} from '@forgeax/engine-input';
import { PHYSICS_STARTUP_OPTIONS } from '@forgeax/engine-physics';
import {
  createTaskPool,
  type TaskPool,
  type TaskWorkerFactory,
  type TaskWorkerListener,
} from '@forgeax/engine-platform';
import { type Context, Inject, type Plugin } from '@forgeax/engine-plugin';
import {
  createProfiler,
  type ProfileFrameToken,
  type Profiler,
  type RecorderSession,
} from '@forgeax/engine-profiler';
import {
  type FrameReceipt,
  type RenderError,
  type Renderer,
  type RendererOptions,
  type RenderFeature,
  type RenderInspection,
  RenderPublicationError,
  RenderPublicationTargetOwner,
  type RenderWorldLease,
} from '@forgeax/engine-render';
import {
  createWaterInfoSourceFeature,
  createWaterUnderwaterFeature,
  fullscreenRenderFeatureDeclaration,
  WATER_INFO_FEATURE_IDENTITY,
  WATER_UNDERWATER_FEATURE_IDENTITY,
} from '@forgeax/engine-render/internal';
import { ownPipelineLibrary } from '@forgeax/engine-rhi';
import type { RecorderAttachment } from '@forgeax/engine-rhi-debug';
import { createDevImportTransport } from '@forgeax/engine-runtime/internal/dev-import-transport';
import {
  type AssetRegistry,
  type BundlerOptions,
  constructRuntimeRendererHost,
  type RendererHostAssembly,
  stagePublicationAssets,
} from '@forgeax/engine-runtime/internal/renderer-host';
import { stagePublicationShaders } from '@forgeax/engine-runtime/internal/shader-publication';
import {
  AudioError,
  addLoadWork,
  beginLoadTimeline,
  beginLoadWork,
  bindLoadProgressScope,
  err,
} from '@forgeax/engine-types';
import { type AssetRuntimeAssembly, createAssetRuntimeAssembly } from '../assets-runtime-assembly';
import { syncCameraAspect } from '../canvas-policy';
import {
  applyRenderConfiguration,
  type ConfigurationApplyRequest,
  configurationApplyResponse,
  staleConfiguration,
} from '../configuration-apply';
import { freezeConfiguration } from '../configuration-data';
import { makeAppError } from '../errors';
import {
  createRhiCapture,
  createRhiInstrumentation,
  type RhiCapture,
} from '../internal/rhi-capture';
import { workerEngineProfile } from '../internal/worker-engine-profile';
import { attachWorkerRhiRecorder } from '../internal/worker-rhi-capture';
import { AppLevelOwner } from '../levels/app-level-owner';
import { levelServicePlugin } from '../levels/level-service';
import { createLocalLevelOwner } from '../levels/local-app-levels';
import { type AppObservation, createAppObservation } from '../observation';
import { createRenderFeatureHost, type RenderFeatureHost } from '../renderer-plugin';
import { APP_PHASE_CATALOG, type CanvasDrawingBufferSize } from '../types';
import {
  activateExecutionRoot,
  type ExecutionBootstrapHost,
  executionBootstrapHostPlugin,
  type PreparedExecutionBootstrap,
  prepareBootstrapEntry,
} from './bootstrap-entry';

export class SerializedRebuildQueue {
  private tail: Promise<void> = Promise.resolve();
  enqueue(action: () => Promise<void>): Promise<void> {
    const current = this.tail.then(action, action);
    this.tail = current.catch(() => undefined);
    return current;
  }
}

export async function commitAttachedWorld(
  renderer: Pick<Renderer, 'attach'>,
  nextWorld: World,
  initializeCandidate: (source: RenderWorldLease) => Promise<boolean>,
): Promise<boolean> {
  const attached = renderer.attach(nextWorld);
  if (!attached.ok) throw attached.error;
  try {
    if (!(await initializeCandidate(attached.value))) {
      attached.value.dispose();
      return false;
    }
  } catch (cause) {
    attached.value.dispose();
    throw cause;
  }
  return true;
}

export class AudioIntentQueue {
  private intents: AudioIntent[] = [];
  private bytes = 0;

  constructor(
    private readonly maxBytes = 64 * 1024 * 1024,
    private readonly maxIntents = 4096,
  ) {}

  push(intent: AudioIntent): void {
    if (intent.kind === 'destroy') {
      this.clear();
      this.intents.push(intent);
      return;
    }
    let bytes = 0;
    const metadata = JSON.stringify(intent, (_key, value: unknown) => {
      if (value instanceof Uint8Array) {
        bytes += value.byteLength;
        return null;
      }
      return value;
    });
    bytes += metadata.length * 2;
    if (this.intents.length >= this.maxIntents || this.bytes + bytes > this.maxBytes)
      throw new AudioError({
        code: 'control-failed',
        expected: 'bounded pending audio commands and bytes',
        hint: 'reduce commands in one simulation frame or send them after the current frame completes',
        detail: {
          code: 'control-failed',
          reason: 'audio frame publication queue capacity exceeded',
        },
      });
    this.intents.push(intent);
    this.bytes += bytes;
  }

  drain(): AudioIntent[] {
    const intents = this.intents;
    this.intents = [];
    this.bytes = 0;
    return intents;
  }

  clear(): void {
    this.intents = [];
    this.bytes = 0;
  }
}

import { executionTaskKinds } from './browser-task-worker';
import { installCarriedGpuStub } from './gpu-stub';
import { createLocalHdrFrameObserver } from './hdr-frame-observation';
import type {
  EngineToHostMessage,
  ExecutionAutonomousPacingMessage,
  ExecutionFaultMessage,
  ExecutionFrameCompletion,
  ExecutionFrameMessage,
  ExecutionHostStateMessage,
  ExecutionInitMessage,
  ExecutionInspectMessage,
  ExecutionRebuildMessage,
  ExecutionSimulationCompletion,
  ExecutionSurfaceResultMessage,
  HostToEngineMessage,
  RetainedExecutionInit,
} from './protocol';
import {
  createWorkerBundlerOptions,
  REALM_RENDER_FIELDS,
  rendererStartupFields,
  withCompletedFrameEvidence,
  withFrameReceiptEvidence,
} from './protocol';
import { browserRenderWorkerSource } from './render-worker-browser-channel';
import type { RenderWorkerPreload } from './render-worker-preload';
import { readRendererInspection, rendererInspectionFailure } from './renderer-inspection';
import { applyRendererOrderDiagnostic } from './renderer-order-diagnostic';
import {
  createSharedKernelSliceExecutor,
  type SharedKernelSliceExecutor,
} from './shared-kernel-slices';
import { SourceRenderWorker } from './source-render-worker';
import type {
  ExecutionRendererInspectionOptions,
  ExecutionRendererInspectionResult,
} from './types';
import { serializableDetail } from './worker-error';
import {
  type AutonomousTick,
  AutonomousWorkerPacer,
  createWorkerFrameResponder,
  type FrameNotice,
  type FrameRequest,
  holdInputSampleForNextFrame,
  mergeInputSamples,
} from './worker-frame-source';

const scope = globalThis as unknown as {
  postMessage(message: EngineToHostMessage | FrameNotice, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<HostToEngineMessage | FrameRequest>) => void) | null;
  close(): void;
};

let nativeFrames: ReturnType<typeof createWorkerFrameResponder> | undefined;
const autonomous = {
  pacer: undefined as AutonomousWorkerPacer | undefined,
  generation: 0,
  hasRun: false,
  frameFloor: 0,
  renderRebuilding: false,
  pendingTemporalReset: false,
  inFlight: undefined as Promise<void> | undefined,
  pendingInput: undefined as InputBackendSample | undefined,
  canvasSize: { width: 0, height: 0 } as CanvasDrawingBufferSize,
  audioState: undefined as import('./types').ExecutionAudioReport | undefined,
  rejectedAudio: [] as import('@forgeax/engine-audio').AudioClipIdentity[],
};
let renderer: Renderer | undefined;
let currentSample: InputBackendSample = {
  downKeys: new Set(),
  upKeys: new Set(),
  buttons: [false, false, false],
  movementX: 0,
  movementY: 0,
  wheelDelta: 0,
  focused: true,
  pointerLocked: false,
};
let lastFrameId = 0;
let renderSampleTimeSeconds = 0;
let surfaceRequestId = 0;
let nextTaskWorkerId = 0;
/** Live pool Workers by id, so page-reported failures reach their dispatcher. */
const taskWorkerListeners = new Map<number, TaskWorkerListener>();
interface WorkerRealm {
  readonly world: World;
  canvas: OffscreenCanvas | undefined;
  drawingBufferSize: CanvasDrawingBufferSize;
  pendingSurface?: {
    readonly requestId: number;
    readonly complete: (result: ExecutionSurfaceResultMessage['result']) => void;
    readonly cancel: () => void;
  };
  renderWorker?: SourceRenderWorker;
  sourceLease?: RenderWorldLease;
  levels?: AppLevelOwner;
  stoppingLevels?: true;
  publicationTargets?: RenderPublicationTargetOwner;
  init: RetainedExecutionInit;
  assetAssembly: AssetRuntimeAssembly | undefined;
  readonly pendingAudioIntents: AudioIntentQueue;
  audioBackend: ReturnType<typeof createAudioIntentBackend> | undefined;
  audioState?: import('@forgeax/engine-audio').AudioState;
  feedback: ReturnType<typeof createGamepadFeedback>;
  kernelSlices: SharedKernelSliceExecutor | undefined;
  /** Realm-owned task dispatcher; its Workers spawn on first use. */
  taskPool: TaskPool | undefined;
  pluginContext: Context | undefined;
  observation: AppObservation | undefined;
  profiler: Profiler | undefined;
  releaseProfilerCatalog: (() => void) | undefined;
  rhiCapture: RhiCapture | undefined;
  rhiAttachment: RecorderAttachment | undefined;
}

const browserRenderWorkers = browserRenderWorkerSource((message, transfer) =>
  scope.postMessage(message, transfer ?? []),
);

let realm: WorkerRealm | undefined;
const rebuildQueue = new SerializedRebuildQueue();
const inspectionQueue: ExecutionInspectMessage[] = [];
let realmTransitions = 0;
/** One-shot linear-HDR request when the Renderer shares this Worker. */
const localHdr = createLocalHdrFrameObserver();
let inspectionsClosed = false;
/** Requests admitted against a stable World that may still run asynchronously. */
const activeInspectionIds = new Set<number>();

let executeScriptPromise: Promise<typeof import('@forgeax/engine-remote/execute')> | undefined;

function serializableEvalError(error: unknown): { readonly code: string; readonly hint: string } {
  if (error !== null && typeof error === 'object') {
    const candidate = error as { readonly code?: unknown; readonly message?: unknown };
    return {
      code: typeof candidate.code === 'string' ? candidate.code : 'worker-eval-error',
      hint: typeof candidate.message === 'string' ? candidate.message : String(error),
    };
  }
  return { code: 'worker-eval-error', hint: String(error) };
}

function profilePhase<T>(session: RecorderSession | undefined, phase: string, action: () => T): T {
  const opened = session?.beginPhase('app', phase).ok ?? false;
  try {
    return action();
  } finally {
    if (opened) {
      try {
        session?.endPhase();
      } catch {
        // Profiling is observational and never changes frame ownership.
      }
    }
  }
}

function rejectStaleInspection(job: ExecutionInspectMessage, actualWorldIdentity: string): void {
  scope.postMessage({
    kind: 'inspect-result',
    requestId: job.requestId,
    worldIdentity: actualWorldIdentity,
    result: {
      ok: false,
      error: {
        code: 'live-world-stale',
        hint: 'The inspection belongs to an older World; fetch status and retry.',
        detail: { expected: job.worldIdentity, actual: actualWorldIdentity },
      },
    },
  });
}

function admitInspections(): void {
  const target = realm;
  if (target === undefined || realmTransitions > 0 || inspectionsClosed) return;
  // Worker messages run between synchronous World updates. A GPU completion
  // wait does not own this World boundary or prevent an inspection response.
  const jobs = inspectionQueue.splice(0, inspectionQueue.length);
  for (const job of jobs) void executeInspection(job, target);
}

async function withRealmTransition(action: () => Promise<void>): Promise<void> {
  ++realmTransitions;
  localHdr.close();
  try {
    await action();
  } finally {
    --realmTransitions;
    admitInspections();
  }
}

async function executeInspection(job: ExecutionInspectMessage, target: WorkerRealm): Promise<void> {
  if (job.worldIdentity !== target.world.identity) {
    rejectStaleInspection(job, target.world.identity);
    return;
  }
  activeInspectionIds.add(job.requestId);
  let inputLease: CompositeInputLease | undefined;
  try {
    // This is the authoritative admission witness consumed by the browser
    // relay for queued versus already-running cancellation semantics.
    scope.postMessage({
      kind: 'inspect-started',
      requestId: job.requestId,
      worldIdentity: target.world.identity,
    });
    executeScriptPromise ??= import('@forgeax/engine-remote/execute');
    const module = await executeScriptPromise;
    // Loading the evaluator yields to rebuild/dispose messages. Do not create
    // an input lease or run code against a World retired during that await.
    if (realm !== target || realmTransitions > 0 || inspectionsClosed) {
      rejectStaleInspection(job, realm?.world.identity ?? '');
      return;
    }
    const importModule = async (specifier: string) => {
      // A Worker cannot resolve a bare package specifier from the browser
      // document. Vite's dev module endpoint is the same resolver used by the
      // main-realm bridge and resolves to the realm's canonical module graph.
      const browserSpecifier = specifier.startsWith('@') ? `/@id/${specifier}` : specifier;
      return import(/* @vite-ignore */ browserSpecifier);
    };
    inputLease = inputBackend.createInjectedLease();
    const simulation = {
      pluginContext: target.pluginContext,
      world: target.world,
      renderer,
      assets: target.assetAssembly?.registry,
      input: inputLease,
      rhiCapture: target.rhiCapture,
      profiler: target.profiler,
      execution: {
        report: () => ({
          workers: target.init.workers,
          engine: { realm: 'worker' },
          world: { identity: target.world.identity },
        }),
        requestViewportHit: async (
          request: import('@forgeax/engine-render').ViewportHitRequest,
          signal?: AbortSignal,
        ): Promise<import('@forgeax/engine-render').ViewportHitResult> => {
          if (
            realm !== target ||
            realmTransitions > 0 ||
            inspectionsClosed ||
            request.worldIdentity !== target.world.identity
          )
            return { kind: 'stale', reason: 'world-or-request' };
          const result = await (target.renderWorker === undefined
            ? renderer?.requestViewportHit?.(request, signal)
            : target.renderWorker.requestViewportHit(request, signal));
          return realm !== target || realmTransitions > 0 || inspectionsClosed
            ? { kind: 'stale', reason: 'render-session' }
            : (result ?? { kind: 'unavailable', reason: 'backend' });
        },
        observeNextGeometry: async (options?: { readonly signal?: AbortSignal }) => {
          if (
            realm !== target ||
            realmTransitions > 0 ||
            inspectionsClosed ||
            target.renderWorker === undefined
          )
            return rendererInspectionFailure('not-ready');
          const result = await target.renderWorker.observeNextGeometry(options);
          return realm === target && realmTransitions === 0 && !inspectionsClosed
            ? result
            : rendererInspectionFailure('stale-session');
        },
        observeNextHdrFrame: async (options?: { readonly signal?: AbortSignal }) => {
          if (realm !== target || realmTransitions > 0 || inspectionsClosed)
            return rendererInspectionFailure('not-ready');
          const result =
            target.renderWorker === undefined
              ? renderer === undefined
                ? rendererInspectionFailure('not-ready')
                : await localHdr.request(options)
              : await target.renderWorker.observeNextHdrFrame(options);
          return realm === target && realmTransitions === 0 && !inspectionsClosed
            ? result
            : rendererInspectionFailure('stale-session');
        },
        inspectRenderer: async <K extends keyof RenderInspection = keyof RenderInspection>(
          options?: ExecutionRendererInspectionOptions<K>,
        ): Promise<ExecutionRendererInspectionResult<Pick<RenderInspection, K>>> => {
          if (realm !== target || realmTransitions > 0 || inspectionsClosed)
            return rendererInspectionFailure('stale-session');
          const result =
            target.renderWorker === undefined
              ? readRendererInspection(renderer, options?.signal, options)
              : await target.renderWorker.inspectRenderer(options);
          return realm === target && realmTransitions === 0 && !inspectionsClosed
            ? result
            : rendererInspectionFailure('stale-session');
        },
        gpuPassTiming: () => target.renderWorker?.inspectGpuPassTiming(),
        querySubmittedTerrainHeight: (
          frameId: number,
          request: import('@forgeax/engine-render').SubmittedTerrainHeightRequest,
        ) => {
          if (target.renderWorker === undefined)
            return Promise.resolve(
              err({
                code: 'terrain-query-unavailable',
                expected: 'an active Render Worker',
                hint: 'use the local Renderer receipt in local render mode',
                detail: { field: 'Worker' },
              }),
            );
          return target.renderWorker.querySubmittedTerrainHeight(frameId, request);
        },
      },
    };
    target.observation ??= createAppObservation(
      target.world,
      renderer ?? {
        bounds: (_world, entity) => {
          if (target.renderWorker === undefined) throw new Error('Render Worker session ended');
          return target.renderWorker.bounds(entity);
        },
      },
      simulation.execution,
      target.assetAssembly?.registry,
    );
    const observation = target.observation;
    const result = await module.executeScript(job.code, {
      world: target.world,
      renderer,
      assets: target.assetAssembly?.registry,
      simulation: { ...simulation, observation },
      rhiCapture: target.rhiCapture,
      profiler: target.profiler,
      execution: simulation.execution,
      importModule,
    });
    scope.postMessage({
      kind: 'inspect-result',
      requestId: job.requestId,
      worldIdentity: target.world.identity,
      result,
    });
  } catch (error) {
    scope.postMessage({
      kind: 'inspect-result',
      requestId: job.requestId,
      worldIdentity: target.world.identity,
      result: { ok: false, error: serializableEvalError(error) },
    });
  } finally {
    // The lease is lexical to this admitted execution. A later job may already
    // own the backend; the lease's generation fence makes this revoke a no-op
    // in that case, so an old async script cannot clear newer input.
    inputLease?.revokeInjectedLease();
    activeInspectionIds.delete(job.requestId);
  }
}

const inputBackendBase: InputBackend = {
  sample: () => currentSample,
  detach: () => {},
};
const inputBackend = makeCompositeBackend(inputBackendBase);

function sharedKernelPlugin(target: WorkerRealm): Plugin {
  return {
    name: 'shared-kernel-executor',
    inject: ['world'],
    apply(ctx) {
      const executor = createSharedKernelSliceExecutor({
        pool: () => realmTaskPool(target),
        startupTimeoutMs: target.init.startupTimeoutMs,
      });
      target.kernelSlices = executor;
      ctx.effect(() => {
        ctx.world.insertResource(SHARED_KERNEL_EXECUTOR_RESOURCE_KEY, executor);
        return () => {
          ctx.world.removeResource(SHARED_KERNEL_EXECUTOR_RESOURCE_KEY);
          executor.dispose();
          if (target.kernelSlices === executor) target.kernelSlices = undefined;
        };
      }, 'execution/shared-kernel');
    },
  };
}

// Pool Workers are page-owned; this realm dispatches to them.
const taskWorkerFactory: TaskWorkerFactory = (listener) => {
  const workerId = nextTaskWorkerId++;
  const channel = new MessageChannel();
  channel.port1.onmessage = (event) => listener.message(event.data);
  taskWorkerListeners.set(workerId, listener);
  scope.postMessage({ kind: 'task-worker', workerId, port: channel.port2 }, [channel.port2]);
  return {
    postMessage(message, transfer): void {
      channel.port1.postMessage(message, transfer ?? []);
    },
    terminate(): void {
      if (!taskWorkerListeners.delete(workerId)) return;
      channel.port1.onmessage = null;
      channel.port1.close();
      scope.postMessage({ kind: 'task-retire', workerId });
    },
  };
};

function realmTaskPool(target: WorkerRealm): TaskPool {
  // A host that never adopts pool Workers leaves the pool running inline.
  const startup = target.init.startupTimeoutMs;
  target.taskPool ??= createTaskPool({
    kinds: executionTaskKinds,
    ...(target.init.startup?.settings.execution?.taskWorkers === undefined
      ? {}
      : { workers: target.init.startup.settings.execution.taskWorkers }),
    workerFactory: taskWorkerFactory,
    ...(startup === null ? {} : { startupTimeoutMs: startup }),
  });
  return target.taskPool;
}

function postFault(
  source: 'bootstrap' | 'runtime' | 'world' | 'rebuild',
  code: string,
  expected: string,
  hint: string,
  cause: unknown,
  partialWrite = false,
  owner?: Pick<ExecutionFaultMessage, 'systemName' | 'kernelName'>,
): void {
  scope.postMessage({
    kind: 'fault',
    worldIdentity: realm?.world.identity ?? null,
    source,
    code,
    expected,
    hint,
    detail: serializableDetail(cause),
    ...owner,
    partialWrite,
    retryable: false,
  });
}

function requestRecoveryCanvas(target: WorkerRealm, signal: AbortSignal): Promise<OffscreenCanvas> {
  if (realm !== target || realmTransitions > 0 || target.canvas === undefined || signal.aborted)
    return Promise.reject(makeAppError('app-not-started', {}));
  return new Promise((resolve, reject) => {
    const requestId = ++surfaceRequestId;
    const finish = (result: ExecutionSurfaceResultMessage['result']): void => {
      if (target.pendingSurface?.requestId !== requestId) return;
      delete target.pendingSurface;
      signal.removeEventListener('abort', cancel);
      if (!result.ok) {
        reject(result.error);
        return;
      }
      if (realm !== target || realmTransitions > 0) {
        reject(makeAppError('app-not-started', {}));
        return;
      }
      target.canvas = result.value;
      resolve(result.value);
    };
    const cancel = (): void => finish(err(makeAppError('app-not-started', {})));
    // Renderer owns recovery single-flight; this slot only owns the native reply.
    target.pendingSurface?.cancel();
    target.pendingSurface = { requestId, complete: finish, cancel };
    signal.addEventListener('abort', cancel, { once: true });
    try {
      scope.postMessage({
        kind: 'surface-request',
        worldIdentity: target.world.identity,
        requestId,
      });
    } catch (cause) {
      delete target.pendingSurface;
      signal.removeEventListener('abort', cancel);
      reject(cause);
    }
  });
}

async function disposeRealm(target: WorkerRealm): Promise<void> {
  target.pendingSurface?.cancel();
  let renderFailure: unknown;
  target.stoppingLevels = true;
  try {
    await target.levels?.closeStopped();
  } catch (cause) {
    renderFailure = cause;
  }
  try {
    await target.renderWorker?.dispose();
    target.sourceLease?.dispose();
    delete target.sourceLease;
  } catch (cause) {
    renderFailure =
      renderFailure === undefined ? cause : new AggregateError([renderFailure, cause]);
  }
  target.observation?.release();
  target.observation = undefined;
  try {
    target.profiler?.activeSession()?.finish();
  } catch {
    // Diagnostics never turn realm disposal into a second failure.
  }
  target.releaseProfilerCatalog?.();
  target.releaseProfilerCatalog = undefined;
  try {
    await target.pluginContext?.fiber.dispose();
  } finally {
    target.pluginContext = undefined;
    target.publicationTargets?.dispose();
    target.assetAssembly?.dispose();
    // A split source realm creates its CPU Registry without a Renderer host.
    if (target.init.workers.render.enabled) target.assetAssembly?.registry.dispose();
    target.assetAssembly = undefined;
    await target.rhiAttachment?.dispose();
    target.rhiAttachment = undefined;
    target.rhiCapture = undefined;
    target.pendingAudioIntents.clear();
    target.feedback.dispose();
    // After the Renderers that submit to it, so their tasks settle as cancelled.
    target.taskPool?.dispose();
    target.taskPool = undefined;
  }
  if (renderFailure !== undefined) throw renderFailure;
}

function postBootstrapFault(error: {
  readonly code: string;
  readonly expected: string;
  readonly hint: string;
  readonly detail: unknown;
}): void {
  postFault('bootstrap', error.code, error.expected, error.hint, error.detail);
}

function createRealmWorld(init: ExecutionInitMessage): World {
  const world = new World({
    ...(init.time !== undefined ? { time: init.time } : {}),
    storage: init.workers.kernels.enabled ? 'shared' : 'local',
  });
  const physics = init.startup?.settings.simulation?.physics;
  if (physics !== undefined) world.insertResource(PHYSICS_STARTUP_OPTIONS, physics);
  return world;
}

function createRealmCandidate(init: RetainedExecutionInit, world: World): WorkerRealm {
  const profiler = init.diagnostics?.profiler === true ? createProfiler() : undefined;
  const profilerCatalog = profiler?.registerPhaseCatalog('app', APP_PHASE_CATALOG);
  return {
    world,
    canvas: init.workers.render.enabled ? undefined : init.canvas,
    drawingBufferSize: { width: init.canvas.width, height: init.canvas.height },
    init,
    assetAssembly: undefined,
    pendingAudioIntents: new AudioIntentQueue(),
    audioBackend: undefined,
    feedback: createGamepadFeedback(),
    kernelSlices: undefined,
    taskPool: undefined,
    pluginContext: undefined,
    observation: undefined,
    profiler,
    releaseProfilerCatalog: profilerCatalog?.ok === true ? profilerCatalog.value : undefined,
    rhiCapture: undefined,
    rhiAttachment: undefined,
  };
}

function createRealmAudioBackend(
  candidate: WorkerRealm,
): ReturnType<typeof createAudioIntentBackend> {
  return createAudioIntentBackend({
    ...candidate.init.startup?.settings.audio?.publication,
    emit: (intent) => {
      candidate.pendingAudioIntents.push(intent);
    },
    state: () => candidate.audioState,
  });
}

function releasePreviousSurface(previousRenderer: Renderer | undefined): boolean {
  if (previousRenderer === undefined) return false;
  const released = previousRenderer.releaseSurface();
  if (!released.ok) throw released.error;
  return true;
}

function realmBundlerOptions(init: ExecutionInitMessage): BundlerOptions | undefined {
  const runtimeBinding = init.assetCatalog?.runtimeBinding;
  return createWorkerBundlerOptions(
    init,
    runtimeBinding === undefined ? undefined : createDevImportTransport(runtimeBinding),
  );
}

function realmRendererOptions(
  candidate: WorkerRealm,
  prepared: PreparedExecutionBootstrap,
  pipelineLibrary: ExecutionInitMessage['pipelineLibrary'],
  backgroundPipelineLibrary: ExecutionInitMessage['backgroundPipelineLibrary'],
): RendererOptions {
  const { init, profiler } = candidate;
  return {
    ...(init.workers.render.enabled
      ? {}
      : {
          resolveRecoveryCanvas: (signal: AbortSignal) => requestRecoveryCanvas(candidate, signal),
        }),
    ...(init.startup?.settings.rendering?.view?.maxRenderShortSide === undefined
      ? {}
      : { maxRenderShortSide: init.startup.settings.rendering.view.maxRenderShortSide }),
    ...(prepared.features === undefined ? {} : { features: prepared.features }),
    ...(prepared.ssrIdentity === undefined ? {} : { ssrIdentity: prepared.ssrIdentity }),
    ...(profiler === undefined ? {} : { profiler }),
    ...rendererStartupFields(init.diagnostics, ['shadowWorkload', 'gpuPassTiming']),
    ...(pipelineLibrary === undefined ? {} : { pipelineLibrary }),
    ...(backgroundPipelineLibrary === undefined ? {} : { backgroundPipelineLibrary }),
    ...rendererStartupFields(init, REALM_RENDER_FIELDS),
    ...(init.startup === undefined
      ? {}
      : {
          standardProfile: init.startup.rendering.profile,
        }),
    ...(init.workers.render.enabled ? {} : { tasks: realmTaskPool(candidate) }),
  };
}

// RHI capture in a merged realm records the realm-local Renderer device.
async function attachRealmRhiRecorder(
  candidate: WorkerRealm,
  rendererOptions: RendererOptions,
): Promise<void> {
  const { init } = candidate;
  if (init.diagnostics?.rhiCapture !== true || init.workers.render.enabled) return;
  const attachment = await attachWorkerRhiRecorder();
  candidate.rhiAttachment = attachment;
  candidate.rhiCapture = createRhiCapture(attachment);
  Object.assign(rendererOptions, {
    rhi: attachment.backend.rhi,
    rhiInstrumentation: createRhiInstrumentation(attachment),
  });
}

function prepareSplitSource(candidate: WorkerRealm, prepared: PreparedExecutionBootstrap): void {
  candidate.publicationTargets = new RenderPublicationTargetOwner();
  for (const plugin of prepared.plugins ?? []) {
    if ('renderer' in Inject.resolve(plugin.inject))
      throw new RenderPublicationError({
        reason: 'unsupported',
        subject: `source plugin ${plugin.name ?? 'anonymous'} requires the child Renderer`,
      });
  }
}

async function constructRealmRendererHost(
  init: ExecutionInitMessage,
  rendererOptions: RendererOptions,
  bundler: BundlerOptions | undefined,
): Promise<RendererHostAssembly | undefined> {
  if (init.workers.render.enabled) return undefined;
  const constructed = await constructRuntimeRendererHost(init.canvas, rendererOptions, bundler);
  if (!constructed.ok) throw constructed.error;
  return constructed.value;
}

function realmCatalogSource(
  init: ExecutionInitMessage,
): ReturnType<typeof createCatalogSource> | undefined {
  if (init.assetCatalog === undefined) return undefined;
  return createCatalogSource({
    url: init.assetCatalog.url,
    ...(init.assetCatalog.expectedScope === undefined
      ? {}
      : { expectedScope: init.assetCatalog.expectedScope }),
  });
}

function stageRealmAssets(
  init: ExecutionInitMessage,
  host: RendererHostAssembly | undefined,
  bundler: BundlerOptions | undefined,
  shaderPublication: ReturnType<typeof stagePublicationShaders> | undefined,
) {
  if (host !== undefined) return { assets: host.assets, ready: undefined };
  return stagePublicationAssets(bundler, {
    ...(init.assetBudgetBytes === undefined ? {} : { assetBudgetBytes: init.assetBudgetBytes }),
    ...(shaderPublication === undefined ? {} : { shaderPublication }),
  });
}

function stageProjectSourceShaders(init: ExecutionInitMessage) {
  if (!init.workers.render.enabled || init.startup === undefined || init.assetCatalog === undefined)
    return undefined;
  const { shaderManifestUrl } = init;
  return stagePublicationShaders(
    shaderManifestUrl === undefined ? undefined : { shaderManifestUrl },
  );
}

function admitRealmAssetAssembly(
  init: ExecutionInitMessage,
  assets: AssetRegistry,
  catalogSource: ReturnType<typeof createCatalogSource> | undefined,
  runtimePacks: PreparedExecutionBootstrap['runtimePacks'],
): AssetRuntimeAssembly {
  const runtimeBinding = init.assetCatalog?.runtimeBinding;
  try {
    const assembly = createAssetRuntimeAssembly(assets, {
      ...(catalogSource === undefined ? {} : { catalogSource }),
      ...(runtimeBinding === undefined ? {} : { runtimeBinding }),
      ...(runtimePacks === undefined ? {} : { catalogOwner: 'runtime-packs' }),
    });
    if (!assembly.ok) throw assembly.error;
    return assembly.value;
  } catch (cause) {
    // Before assembly admission, the split source has no other lifecycle owner.
    if (init.workers.render.enabled) assets.dispose();
    throw cause;
  }
}

// A split source realm has no Renderer: it admits only features the child
// Render Worker will construct, and records them for source publication.
function sourceRenderFeatureHost(
  prepared: PreparedExecutionBootstrap,
  sourceFeatures: RenderFeature<unknown>[],
): RenderFeatureHost {
  return {
    async installFeature(feature) {
      if (
        prepared.features?.includes(feature) ||
        fullscreenRenderFeatureDeclaration(feature) !== undefined
      ) {
        if (!sourceFeatures.includes(feature)) sourceFeatures.push(feature);
        let released = false;
        return {
          ok: true,
          value: {
            async release() {
              if (!released) {
                released = true;
                const index = sourceFeatures.indexOf(feature);
                if (index >= 0) sourceFeatures.splice(index, 1);
              }
              return { ok: true, value: undefined };
            },
          },
        };
      }
      return {
        ok: false,
        error: new RenderPublicationError({
          reason: 'unsupported',
          subject: `RenderFeature ${feature.identity}`,
        }),
      };
    },
  };
}

function realmBootstrapHost(
  candidate: WorkerRealm,
  stagedRenderWorker: SourceRenderWorker | undefined,
  renderer: Renderer | undefined,
): ExecutionBootstrapHost {
  const renderTargets = candidate.publicationTargets?.authoring ?? renderer;
  const port = candidate.init.bootstrapPort;
  return {
    ...(stagedRenderWorker === undefined
      ? {}
      : { dynamicGeometry: stagedRenderWorker.dynamicGeometry }),
    ...(candidate.levels === undefined ? {} : { levelCandidates: candidate.levels }),
    ...(renderTargets === undefined ? {} : { renderTargets }),
    get canvas() {
      return candidate.canvas;
    },
    drawingBufferSize: () => candidate.drawingBufferSize,
    ...(port === undefined ? {} : { port }),
    querySubmittedTerrainHeight: (request) => {
      if (candidate.renderWorker === undefined)
        return Promise.resolve(
          err({
            code: 'terrain-query-unavailable',
            expected: 'an active Render Worker',
            hint: 'wait for renderer readiness',
            detail: { field: 'Worker' },
          }),
        );
      return candidate.renderWorker.queryLatestSubmittedTerrainHeight(request);
    },
    setPointerLockAllowed(allowed): void {
      scope.postMessage({
        kind: 'host-control',
        command: 'set-pointer-lock-allowed',
        allowed,
      });
    },
  };
}

/** Lazily wraps `init.videoPort`; one endpoint serves every realm of this Worker. */
let videoEndpoint: VideoFrameEndpoint | undefined;

/**
 * Feed page-owned `<video>` frames into VideoAsset materials. A realm without
 * WebCodecs `VideoFrame` keeps no provider and reports why once.
 */
function videoFrameBridgePlugin(port: MessagePort): Plugin {
  return {
    name: 'video-frame-bridge',
    inject: ['world'],
    apply(ctx) {
      ctx.effect(() => {
        videoEndpoint ??= createVideoFrameEndpoint(port);
        const installed = installWorkerVideoSourceProvider(ctx.world, videoEndpoint);
        if (!installed.ok) {
          console.warn(`[forgeax] ${installed.error.code}: ${installed.error.hint}`);
          return () => {};
        }
        const provider = installed.value;
        return () => provider.dispose();
      }, 'execution/video-frame-bridge');
    },
  };
}

function realmExtensionPlugins(
  candidate: WorkerRealm,
  prepared: PreparedExecutionBootstrap,
  stagedRenderWorker: SourceRenderWorker | undefined,
  renderer: Renderer | undefined,
): Plugin[] {
  return [
    ...(candidate.init.workers.kernels.enabled ? [sharedKernelPlugin(candidate)] : []),
    ...(candidate.init.videoPort === undefined
      ? []
      : [videoFrameBridgePlugin(candidate.init.videoPort)]),
    executionBootstrapHostPlugin(
      realmBootstrapHost(candidate, stagedRenderWorker, renderer),
      renderer,
    ),
    ...(candidate.levels === undefined ? [] : [levelServicePlugin(candidate.levels.service)]),
    ...(prepared.plugins ?? []),
  ];
}

function bootstrapProgramOptions(
  candidate: WorkerRealm,
  prepared: PreparedExecutionBootstrap,
): Pick<
  Parameters<typeof workerEngineProfile>[0],
  'pluginPrograms' | 'runtimePacks' | 'animation'
> {
  const { animation } = candidate.init;
  return {
    ...(prepared.pluginPrograms === undefined ? {} : { pluginPrograms: prepared.pluginPrograms }),
    ...(prepared.runtimePacks === undefined
      ? {}
      : { runtimePacks: { ...prepared.runtimePacks, tasks: realmTaskPool(candidate) } }),
    ...(animation === undefined ? {} : { animation }),
  };
}

// Construct the source service before plugin apply; physical initialization
// still waits for the existing root/World commit boundary.
function stageSourceRenderWorker(
  candidate: WorkerRealm,
  assets: AssetRegistry,
  sourceFeatures: RenderFeature<unknown>[],
  renderer: Renderer | undefined,
): SourceRenderWorker | undefined {
  if (!candidate.init.workers.render.enabled) {
    if (renderer !== undefined)
      candidate.levels = createLocalLevelOwner(
        candidate.world,
        assets,
        renderer,
        () => performance.now(),
        () => candidate.stoppingLevels === true,
      );
    return undefined;
  }
  const worker = new SourceRenderWorker(
    candidate.world,
    assets,
    candidate.init,
    (message, transfer) => forwardRenderWorkerMessage(message, transfer),
    sourceFeatures,
    candidate.publicationTargets,
    realmTaskPool(candidate),
    candidate.init.diagnostics?.browserRenderPresentation === true
      ? browserRenderWorkers.open
      : undefined,
  );
  candidate.levels = new AppLevelOwner({
    world: candidate.world,
    assets,
    render: () => worker.levelRenderHost(),
    now: () => performance.now(),
    physics: () => candidate.pluginContext?.get('physics'),
    stopped: () => candidate.stoppingLevels === true,
  });
  return worker;
}

// Retain the original root/commit failure order before the start boundary.
function preloadStagedRenderWorker(
  stagedRenderWorker: SourceRenderWorker | undefined,
  takePreload: (() => RenderWorkerPreload | undefined) | undefined,
): { readonly cause: unknown } | undefined {
  try {
    stagedRenderWorker?.preloadModule(takePreload?.());
  } catch (cause) {
    return { cause };
  }
  return undefined;
}

function adoptStagedRenderWorker(
  candidate: WorkerRealm,
  stagedRenderWorker: SourceRenderWorker | undefined,
  stagedRenderFailure: { readonly cause: unknown } | undefined,
): SourceRenderWorker {
  if (stagedRenderFailure !== undefined) throw stagedRenderFailure.cause;
  if (stagedRenderWorker === undefined)
    throw new Error('Split renderer reached its start boundary without a staged Render Worker');
  candidate.renderWorker = stagedRenderWorker;
  return stagedRenderWorker;
}

async function startAdoptedRenderWorker(
  candidate: WorkerRealm,
  renderWorker: SourceRenderWorker,
  pipelineLibrary: ExecutionInitMessage['pipelineLibrary'],
  backgroundPipelineLibrary: ExecutionInitMessage['backgroundPipelineLibrary'],
): Promise<void> {
  await renderWorker.start(candidate.init.canvas, pipelineLibrary, backgroundPipelineLibrary);
  if (candidate.init.diagnostics?.rhiCapture === true) candidate.rhiCapture = renderWorker;
}

function ownRealmPipelineInputs(startup: ExecutionInitMessage): ExecutionInitMessage {
  return {
    ...startup,
    ...(startup.pipelineLibrary === undefined
      ? {}
      : { pipelineLibrary: ownPipelineLibrary(startup.pipelineLibrary) }),
    ...(startup.backgroundPipelineLibrary === undefined
      ? {}
      : { backgroundPipelineLibrary: ownPipelineLibrary(startup.backgroundPipelineLibrary) }),
  };
}

async function createRealm(
  startup: ExecutionInitMessage,
  takePreload?: () => RenderWorkerPreload | undefined,
): Promise<boolean> {
  startup = ownRealmPipelineInputs(startup);
  // Realm-owned facts exclude the library forwarded to the renderer for this start.
  const { pipelineLibrary, backgroundPipelineLibrary, ...init } = startup;
  const endImport = beginLoadTimeline('boot', 'bootstrap-import');
  const bootstrap = prepareBootstrapEntry(
    init.bootstrapUrl,
    init.bootstrapData,
    undefined,
    init.startup,
  );
  const shaderPublication = stageProjectSourceShaders(init);
  const preparedResult = await bootstrap;
  endImport();
  if (!preparedResult.ok) {
    postBootstrapFault(preparedResult.error);
    return false;
  }
  const prepared: PreparedExecutionBootstrap = preparedResult.value;
  const sourceFeatures = [...(prepared.features ?? [])];
  const appendRealmSourceFeatures = () => {
    if (
      init.workers.render.enabled &&
      !sourceFeatures.some((feature) => feature.identity === WATER_INFO_FEATURE_IDENTITY)
    )
      sourceFeatures.push(createWaterInfoSourceFeature());
    if (
      init.workers.render.enabled &&
      !sourceFeatures.some((feature) => feature.identity === WATER_UNDERWATER_FEATURE_IDENTITY)
    )
      sourceFeatures.push(createWaterUnderwaterFeature());
  };
  appendRealmSourceFeatures();
  const nextWorld = createRealmWorld(init);
  const candidate = createRealmCandidate(init, nextWorld);
  const realmInput = { ...inputBackend, feedback: candidate.feedback };
  const audioBackend = createRealmAudioBackend(candidate);
  candidate.audioBackend = audioBackend;
  let candidateRenderer: Renderer | undefined;
  let rendererLifecycleTransferred = false;
  let rhiLifecycleTransferred = false;
  const previousRenderer = renderer;
  let previousSurfaceReleased = false;
  let stagedRenderWorker: SourceRenderWorker | undefined;
  // Load progress: Renderer creation belongs to starting workers; plugin
  // bootstrap through World commit builds the scene.
  const rendererWork = beginLoadWork('workers');
  let sceneWork: (() => void) | undefined;
  try {
    previousSurfaceReleased = releasePreviousSurface(previousRenderer);
    const bundler = realmBundlerOptions(init);
    const rendererOptions = realmRendererOptions(
      candidate,
      prepared,
      pipelineLibrary,
      backgroundPipelineLibrary,
    );
    await attachRealmRhiRecorder(candidate, rendererOptions);
    const split = init.workers.render.enabled;
    if (split) prepareSplitSource(candidate, prepared);
    const endRenderer = beginLoadTimeline('boot', 'renderer');
    const host = await constructRealmRendererHost(init, rendererOptions, bundler);
    candidateRenderer = host?.renderer;
    if (candidateRenderer !== undefined && init.startup === undefined)
      await prepared.configureRenderer?.(candidateRenderer);
    rendererWork();
    endRenderer();
    sceneWork = beginLoadWork('scene');
    const catalogSource = realmCatalogSource(init);
    const { assets, ready: assetReadiness } = stageRealmAssets(
      init,
      host,
      bundler,
      shaderPublication,
    );
    candidate.assetAssembly = admitRealmAssetAssembly(
      init,
      assets,
      catalogSource,
      prepared.runtimePacks,
    );
    stagedRenderWorker = stageSourceRenderWorker(
      candidate,
      assets,
      sourceFeatures,
      candidateRenderer,
    );
    const stagedRenderFailure = preloadStagedRenderWorker(stagedRenderWorker, takePreload);
    if (assetReadiness !== undefined) await assetReadiness;
    const endPlugins = beginLoadTimeline('boot', 'plugin-bootstrap');
    const pluginContext = await createWorldContext(
      nextWorld,
      workerEngineProfile({
        ...(candidateRenderer === undefined ? {} : { renderer: candidateRenderer }),
        rendererFeatureHost:
          host === undefined
            ? sourceRenderFeatureHost(prepared, sourceFeatures)
            : createRenderFeatureHost(host.featureHost),
        assets,
        input: realmInput,
        audio: audioBackend,
        assetAssembly: candidate.assetAssembly,
        ...bootstrapProgramOptions(candidate, prepared),
        extensions: realmExtensionPlugins(
          candidate,
          prepared,
          stagedRenderWorker,
          candidateRenderer,
        ),
      }),
    );
    endPlugins();
    candidate.pluginContext = pluginContext;
    rendererLifecycleTransferred = true;
    if (prepared.root) {
      const endRoot = beginLoadTimeline('boot', 'root-activation');
      await activateExecutionRoot(pluginContext, prepared.root, {
        timeoutMs: init.startupTimeoutMs,
      });
      endRoot();
    }
    if (candidateRenderer !== undefined)
      applyRendererOrderDiagnostic(
        candidateRenderer,
        init.diagnostics?.gbufferBatchOrderDiagnostic,
        init.diagnostics?.featureReadOnlyDepthBatchDiagnostic,
      );
    const activeRenderer = candidateRenderer;
    const previousRealm = realm;
    const endCommit = beginLoadTimeline('boot', 'world-commit');
    await candidate.kernelSlices?.ready();
    const committed =
      candidateRenderer === undefined
        ? true
        : await commitAttachedWorld(candidateRenderer, nextWorld, async (source) => {
            candidate.sourceLease = source;
            return true;
          });
    if (!committed) {
      await disposeRealm(candidate);
      if (previousSurfaceReleased) previousRenderer?.restoreSurface();
      return false;
    }
    // A successful World replacement is a lease boundary too. Revoke only
    // after the candidate is committed so a failed rebuild cannot clear input
    // still owned by the live previous World; the generation fence then makes
    // every old async inspection handle permanently read-only.
    if (split) {
      const adopted = adoptStagedRenderWorker(candidate, stagedRenderWorker, stagedRenderFailure);
      stagedRenderWorker = undefined;
      const renderWorkerWork = beginLoadWork('workers');
      await startAdoptedRenderWorker(
        candidate,
        adopted,
        pipelineLibrary,
        backgroundPipelineLibrary,
      );
      renderWorkerWork();
    }
    sceneWork?.();
    endCommit();
    inputBackend.revokeInjectedLease();
    realm = candidate;
    renderer = activeRenderer;
    rhiLifecycleTransferred = candidate.rhiAttachment !== undefined;
    lastFrameId = 0;
    renderSampleTimeSeconds = 0;
    submitRejectionsWithoutFrame = 0;
    resetAutonomousState(candidate.drawingBufferSize);
    if (previousRealm !== undefined) await disposeRealm(previousRealm);
    return true;
  } catch (cause) {
    await disposeRealm(candidate);
    if (!rendererLifecycleTransferred) candidateRenderer?.dispose();
    if (!rhiLifecycleTransferred) candidate.rhiAttachment = undefined;
    if (previousSurfaceReleased) previousRenderer?.restoreSurface();
    throw cause;
  } finally {
    // A failed or superseded realm settles its load work too.
    rendererWork();
    sceneWork?.();
    await stagedRenderWorker?.dispose();
  }
}

async function initialize(
  message: ExecutionInitMessage,
  takePreload?: () => RenderWorkerPreload | undefined,
): Promise<void> {
  try {
    if (message.loadProgressScope !== undefined) bindLoadProgressScope(message.loadProgressScope);
    addLoadWork('workers', { done: 1 });
    installCarriedGpuStub(message);
    if (!(await createRealm(message, takePreload))) return;
    const autonomousPacing = message.workers.render.enabled && autonomous.pacer?.supported === true;
    scope.postMessage({
      kind: 'ready',
      worldIdentity: realm?.world.identity ?? '',
      realm: 'worker',
      workerWebGpu: typeof navigator === 'object' && navigator.gpu !== undefined,
      ...(autonomousPacing ? { autonomousPacing: true } : {}),
    });
  } catch (cause) {
    postFault(
      'bootstrap',
      'app-execution-bootstrap-failed',
      'Engine Worker creates a realm-local World, Renderer and GPU owner',
      'inspect the worker bootstrap cause and module URL',
      cause,
    );
  } finally {
    // A project bootstrap failure can occur before the source service takes ownership.
    takePreload?.()?.worker?.terminate();
  }
}

function waitUntilRendererAlive(activeRenderer: Renderer): Promise<boolean> {
  return new Promise((resolve) => {
    let stop = () => {};
    const inspect = () => {
      const state = activeRenderer.state();
      if (state === 'device-lost' || state === 'recovering') return;
      stop();
      resolve(state === 'alive');
    };
    stop = activeRenderer.subscribe((event) => {
      if (event.kind === 'state-changed') inspect();
    });
    inspect();
  });
}

let submitRejectionsWithoutFrame = 0;

type FrameSimulationTiming = Pick<
  ExecutionFrameCompletion,
  'engineUpdateMs' | 'kernelWaitMs' | 'kernelDispatch'
>;

// Reject an invalid request before even input/camera writes can advance its World.
function admitSourcePublication(activeRealm: WorkerRealm, message: ExecutionFrameMessage): boolean {
  if (activeRealm.renderWorker?.hasPublicationCapacity !== false) return true;
  postFault(
    'runtime',
    'app-frame-step-invalid',
    'source publication capacity before a World update',
    'wait for a current Render Worker completion before admitting another frame',
    { state: 'running', deltaSeconds: message.deltaSeconds, reason: 'credit' },
  );
  return false;
}

function applyHostFrameState(activeRealm: WorkerRealm, message: ExecutionFrameMessage): void {
  if (message.audioState) {
    const { owner: _owner, lastError, ...state } = message.audioState;
    activeRealm.audioState = {
      ...state,
      lastError: lastError
        ? new AudioError({
            code: lastError.code,
            expected: lastError.expected,
            hint: lastError.hint,
            ...(lastError.detail === undefined ? {} : { detail: lastError.detail }),
          })
        : null,
    };
  } else delete activeRealm.audioState;
  for (const asset of message.rejectedAudioPublications ?? [])
    activeRealm.audioBackend?.rejectPublication(asset);
  currentSample = message.inputSample;
}

function frameSampleTimeSeconds(message: ExecutionFrameMessage): number {
  return message.sampleTimeSeconds === undefined
    ? renderSampleTimeSeconds + message.deltaSeconds
    : message.sampleTimeSeconds;
}

function drawingBufferExtent(extent: number): number | undefined {
  return Number.isFinite(extent) && extent > 0 ? Math.max(1, Math.floor(extent)) : undefined;
}

function applyDrawingBufferSize(activeRealm: WorkerRealm, message: ExecutionFrameMessage): void {
  const canvasWidth = drawingBufferExtent(message.canvasWidth);
  const canvasHeight = drawingBufferExtent(message.canvasHeight);
  activeRealm.drawingBufferSize = { width: canvasWidth ?? 0, height: canvasHeight ?? 0 };
  if (canvasWidth === undefined || canvasHeight === undefined) return;
  if (activeRealm.canvas !== undefined) {
    if (activeRealm.canvas.width !== canvasWidth) activeRealm.canvas.width = canvasWidth;
    if (activeRealm.canvas.height !== canvasHeight) activeRealm.canvas.height = canvasHeight;
  }
  syncCameraAspect(activeRealm.world, canvasWidth, canvasHeight);
}

function beginProfileFrame(
  profileSession: RecorderSession | undefined,
): ProfileFrameToken | undefined {
  if (profileSession === undefined) return undefined;
  const frame = profileSession.beginFrame();
  return frame.ok ? frame.value : undefined;
}

function endProfileFrame(
  profileSession: RecorderSession | undefined,
  profileFrame: ProfileFrameToken | undefined,
): void {
  if (profileFrame === undefined) return;
  try {
    profileSession?.endFrame();
  } catch {
    // Profiling is observational and never changes Worker frame ownership.
  }
}

function postWorldPoisoned(world: World): boolean {
  if (world.execution.health !== 'poisoned') return false;
  const fault = world.execution.fault;
  const owner =
    fault?.code === 'system-failed'
      ? { systemName: `${fault.schedule}/${fault.systemName}` }
      : fault?.code === 'shared-kernel-failed'
        ? { kernelName: fault.kernelName }
        : undefined;
  postFault(
    'world',
    fault?.code ?? 'world-poisoned',
    'World remains healthy through update',
    'rebuild the poisoned World explicitly',
    fault?.cause,
    fault?.partialWrite ?? true,
    owner,
  );
  return true;
}

function postFrameFault(world: World, cause: unknown): void {
  if (postWorldPoisoned(world)) return;
  postFault(
    'runtime',
    'app-system-update-failed',
    'World update completes before Renderer draw',
    'inspect the runtime cause',
    cause,
  );
}

function frameSimulationTiming(
  engineUpdateMs: number,
  kernelDispatch: KernelDispatchResult | null,
): FrameSimulationTiming {
  if (kernelDispatch === null) return { engineUpdateMs, kernelWaitMs: 0 };
  return {
    engineUpdateMs,
    kernelWaitMs: kernelDispatch.waitMs,
    kernelDispatch: {
      eligible: true,
      usedShared: kernelDispatch.mode === 'shared',
      reason: kernelDispatch.mode === 'shared' ? 'shared' : 'forced-inline',
      dispatched: kernelDispatch.dispatched,
      completed: kernelDispatch.completed,
    },
  };
}

type SimulationCompletionExtra = Pick<
  ExecutionSimulationCompletion,
  'autonomous' | 'rendered' | 'frameIntervalMs' | 'resolvedFrameId'
>;

function postSimulationComplete(
  activeRealm: WorkerRealm,
  frameId: number,
  simulation: FrameSimulationTiming,
  renderRejection?: ExecutionSimulationCompletion['renderRejection'],
  extra?: SimulationCompletionExtra,
): void {
  const audioIntents = activeRealm.pendingAudioIntents.drain();
  scope.postMessage({
    kind: 'simulation-complete',
    worldIdentity: activeRealm.world.identity,
    frameId,
    ...simulation,
    ...(audioIntents.length ? { audioIntents } : {}),
    feedbackIntents: activeRealm.feedback.drainIntents(),
    ...(renderRejection === undefined ? {} : { renderRejection }),
    ...(extra ?? {}),
  });
}

async function publishSourceFrame(
  activeRealm: WorkerRealm,
  renderWorker: SourceRenderWorker,
  message: ExecutionFrameMessage,
  sampleTimeSeconds: number,
  simulation: FrameSimulationTiming,
  creditWaitMs: number,
  publishFrameId = message.frameId,
  extra?: SimulationCompletionExtra,
): Promise<void> {
  const publishMessage =
    publishFrameId === message.frameId ? message : { ...message, frameId: publishFrameId };
  await renderWorker.publish(
    publishMessage,
    sampleTimeSeconds,
    simulation.engineUpdateMs,
    creditWaitMs,
  );
  renderSampleTimeSeconds = sampleTimeSeconds;
  lastFrameId = publishFrameId;
  postSimulationComplete(activeRealm, message.frameId, simulation, undefined, {
    ...(extra ?? {}),
    ...(extra?.autonomous ? { rendered: true } : {}),
    ...(publishFrameId === message.frameId ? {} : { resolvedFrameId: publishFrameId }),
  });
}

function drawFrame(
  activeRealm: WorkerRealm,
  activeRenderer: Renderer,
  message: ExecutionFrameMessage,
  sampleTimeSeconds: number,
  profileSession: RecorderSession | undefined,
  profileFrame: ProfileFrameToken | undefined,
): ReturnType<Renderer['draw']> {
  const source = activeRealm.sourceLease;
  if (source === undefined) throw Error('The Engine Worker World has no committed Render lease');
  localHdr.beforeDraw(activeRenderer);
  const geometryLane = activeRealm.init.diagnostics?.geometryLane;
  return profilePhase(profileSession, 'renderer-draw', () =>
    activeRenderer.draw({
      source,
      sampleTimeSeconds,
      ...(message.temporalReset ? { temporalReset: true } : {}),
      ...(profileFrame === undefined ? {} : { profileFrame }),
      ...(geometryLane === undefined ? {} : { geometryLane }),
    }),
  );
}

function isDeviceLostCompletion(failure: RenderError): boolean {
  return (
    failure.code === 'device-operation-failed' &&
    failure.detail.operation === 'complete-frame' &&
    failure.detail.cause.code === 'device-lost'
  );
}

function postFrameSubmitted(world: World, frameId: number, receipt: FrameReceipt): void {
  scope.postMessage(
    withFrameReceiptEvidence(
      {
        kind: 'frame-submitted',
        worldIdentity: world.identity,
        frameId,
        deviceGeneration: receipt.deviceGeneration,
        presentation: receipt.presentation,
        ...(receipt.editorAssistance === undefined
          ? {}
          : { editorAssistance: { ...receipt.editorAssistance, frameId: frameId } }),
      },
      receipt,
    ),
  );
}

function postFrameComplete(
  activeRealm: WorkerRealm,
  frameId: number,
  receipt: FrameReceipt,
  simulation: FrameSimulationTiming,
): void {
  const audioIntents = activeRealm.pendingAudioIntents.drain();
  scope.postMessage(
    withCompletedFrameEvidence(
      {
        kind: 'frame-complete',
        worldIdentity: activeRealm.world.identity,
        frameId,
        deviceGeneration: receipt.deviceGeneration,

        presentation: receipt.presentation,
        ...simulation,
        ...(audioIntents.length > 0 ? { audioIntents } : {}),
        feedbackIntents: activeRealm.feedback.drainIntents(),
      },
      receipt,
    ),
  );
}

async function renderFrame(
  activeRealm: WorkerRealm,
  activeRenderer: Renderer,
  message: ExecutionFrameMessage,
  sampleTimeSeconds: number,
  simulation: FrameSimulationTiming,
  profileSession: RecorderSession | undefined,
  profileFrame: ProfileFrameToken | undefined,
): Promise<void> {
  while (true) {
    const draw = drawFrame(
      activeRealm,
      activeRenderer,
      message,
      sampleTimeSeconds,
      profileSession,
      profileFrame,
    );
    if (!draw.ok) {
      // An unaccepted submit while the Renderer stays alive settles simulation
      // credit once; a repeated rejection without a frame escalates.
      if (
        draw.error.code === 'frame-submit-rejected' &&
        draw.error.detail.accepted === false &&
        activeRenderer.state() === 'alive' &&
        ++submitRejectionsWithoutFrame === 1
      ) {
        lastFrameId = message.frameId;
        postSimulationComplete(activeRealm, message.frameId, simulation, {
          code: draw.error.code,
          expected: draw.error.expected,
          hint: draw.error.hint,
          detail: draw.error.detail,
        });
        return;
      }
      throw draw.error;
    }
    submitRejectionsWithoutFrame = 0;
    // Publish the fallback worker clock only after the renderer accepted this
    // frame. A rejected submit must leave the temporal sample pair and the
    // next implicit timestamp unchanged.
    if (Number.isFinite(sampleTimeSeconds)) renderSampleTimeSeconds = sampleTimeSeconds;
    postFrameSubmitted(activeRealm.world, message.frameId, draw.value);
    localHdr.submitted(activeRenderer, draw.value);
    const completed = await draw.value.completed;
    if (!completed.ok) {
      const failure = completed.error;
      if (!isDeviceLostCompletion(failure)) throw failure;
      // The World has already advanced. Wait for its caller's explicit
      // Renderer recovery, then retry only rendering with the same sample.
      const recovered = await waitUntilRendererAlive(activeRenderer);
      if (realm !== activeRealm) return;
      if (!recovered) throw failure;
      continue;
    }
    lastFrameId = message.frameId;
    postFrameComplete(activeRealm, message.frameId, draw.value, simulation);
    return;
  }
}

function forwardRenderWorkerMessage(message: EngineToHostMessage, transfer?: Transferable[]): void {
  if (message.kind === 'render-lost') {
    autonomous.renderRebuilding = true;
    autonomous.generation += 1;
    autonomous.pacer?.stop();
  } else if (message.kind === 'render-ready') {
    autonomous.renderRebuilding = false;
  }
  scope.postMessage(message, transfer ?? []);
}

function resetAutonomousState(canvasSize: CanvasDrawingBufferSize = { width: 0, height: 0 }): void {
  autonomous.generation += 1;
  autonomous.pacer?.stop();
  autonomous.hasRun = false;
  autonomous.frameFloor = 0;
  autonomous.renderRebuilding = false;
  autonomous.pendingTemporalReset = false;
  autonomous.pendingInput = undefined;
  autonomous.canvasSize = canvasSize;
  autonomous.audioState = undefined;
  autonomous.rejectedAudio.length = 0;
}

function applyAutonomousHostPatch(
  patch: Pick<
    ExecutionHostStateMessage,
    | 'inputSample'
    | 'canvasWidth'
    | 'canvasHeight'
    | 'audioState'
    | 'rejectedAudioPublications'
    | 'frameRateLimit'
  >,
): void {
  if (patch.inputSample !== undefined)
    autonomous.pendingInput = mergeInputSamples(autonomous.pendingInput, patch.inputSample);
  if (patch.canvasWidth !== undefined && patch.canvasHeight !== undefined)
    autonomous.canvasSize = { width: patch.canvasWidth, height: patch.canvasHeight };
  if (patch.audioState !== undefined) autonomous.audioState = patch.audioState;
  if (patch.rejectedAudioPublications !== undefined && patch.rejectedAudioPublications.length > 0)
    autonomous.rejectedAudio.push(...patch.rejectedAudioPublications);
  if (patch.frameRateLimit !== undefined) autonomous.pacer?.setFrameRateLimit(patch.frameRateLimit);
}

function stopAutonomousPacing(worldIdentity: string, stopId?: number): void {
  autonomous.generation += 1;
  autonomous.pacer?.stop();
  if (stopId === undefined) return;
  const acknowledge = () =>
    scope.postMessage({ kind: 'autonomous-pacing-stopped', worldIdentity, stopId });
  if (autonomous.inFlight === undefined) acknowledge();
  else void autonomous.inFlight.finally(acknowledge);
}

function receiveAutonomousPacing(message: ExecutionAutonomousPacingMessage): void {
  const target = realm;
  if (target === undefined || target.world.identity !== message.worldIdentity) return;
  if (!message.active) {
    stopAutonomousPacing(target.world.identity, message.stopId);
    return;
  }
  if (
    target.renderWorker === undefined ||
    !autonomous.pacer?.supported ||
    autonomous.renderRebuilding
  )
    return;
  if (message.startFrameId !== undefined && message.startFrameId > autonomous.frameFloor)
    autonomous.frameFloor = message.startFrameId;
  if (message.temporalReset) autonomous.pendingTemporalReset = true;
  applyAutonomousHostPatch(message);
  if (autonomous.canvasSize.width === 0 && autonomous.canvasSize.height === 0)
    autonomous.canvasSize = target.drawingBufferSize;
  autonomous.generation += 1;
  autonomous.pacer.start({
    ...(message.temporalReset ? { temporalReset: true } : {}),
    ...(message.frameRateLimit === undefined ? {} : { frameRateLimit: message.frameRateLimit }),
  });
}

function receiveHostState(message: ExecutionHostStateMessage): void {
  if (realm === undefined || realm.world.identity !== message.worldIdentity) return;
  applyAutonomousHostPatch(message);
}

function takeAutonomousInputSample(): InputBackendSample {
  const sample = autonomous.pendingInput ?? currentSample;
  autonomous.pendingInput = undefined;
  return sample;
}

function buildAutonomousFrameMessage(
  worldIdentity: string,
  frameId: number,
  tick: AutonomousTick,
  render: boolean,
  temporalReset: boolean,
): ExecutionFrameMessage {
  return {
    kind: 'frame',
    worldIdentity,
    frameId,
    deltaSeconds: tick.deltaSeconds,
    sampleTimeSeconds: tick.sampleTimeSeconds,
    ...(render ? {} : { render: false as const }),
    ...(render && temporalReset ? { temporalReset: true } : {}),
    inputSample: takeAutonomousInputSample(),
    canvasWidth: autonomous.canvasSize.width,
    canvasHeight: autonomous.canvasSize.height,
    ...(autonomous.audioState === undefined ? {} : { audioState: autonomous.audioState }),
    ...(autonomous.rejectedAudio.length === 0
      ? {}
      : { rejectedAudioPublications: autonomous.rejectedAudio.splice(0) }),
  };
}

function runAutonomousTick(tick: AutonomousTick): Promise<boolean> {
  const run = executeAutonomousTick(tick);
  const tracked = run.then(
    () => undefined,
    () => undefined,
  );
  autonomous.inFlight = tracked;
  return run.finally(() => {
    if (autonomous.inFlight === tracked) autonomous.inFlight = undefined;
  });
}

async function executeAutonomousTick(tick: AutonomousTick): Promise<boolean> {
  const activeRealm = realm;
  const renderWorker = activeRealm?.renderWorker;
  if (
    activeRealm === undefined ||
    renderWorker === undefined ||
    realmTransitions > 0 ||
    autonomous.renderRebuilding
  ) {
    autonomous.pacer?.stop();
    return false;
  }
  stepRetainedBytes();
  // A healthy but full Render Worker only limits picture publication; keep
  // simulation ticks advancing at display cadence so the app stays responsive.
  const render = renderWorker.hasPublicationCapacity;
  const temporalReset = tick.temporalReset || autonomous.pendingTemporalReset;
  if (!render) autonomous.pendingTemporalReset = true;
  const frameId = Math.max(lastFrameId, autonomous.frameFloor) + 1;
  const frameMessage = buildAutonomousFrameMessage(
    activeRealm.world.identity,
    frameId,
    tick,
    render,
    temporalReset,
  );
  autonomous.hasRun = true;
  await advanceFrame(activeRealm, undefined, frameMessage, 0, frameId, {
    autonomous: true,
    rendered: render,
    frameIntervalMs: tick.frameIntervalMs,
  });
  if (render) autonomous.pendingTemporalReset = false;
  currentSample = holdInputSampleForNextFrame(currentSample);
  return true;
}

function isStaleHostFrame(message: ExecutionFrameMessage): boolean {
  return !autonomous.hasRun && message.frameId <= lastFrameId;
}

function resolvedHostPublishFrameId(message: ExecutionFrameMessage): number {
  return autonomous.hasRun && message.frameId <= lastFrameId ? lastFrameId + 1 : message.frameId;
}

function canRunHostFrame(
  activeRealm: WorkerRealm | undefined,
  activeRenderer: Renderer | undefined,
  message: ExecutionFrameMessage,
): activeRealm is WorkerRealm {
  return (
    activeRealm !== undefined &&
    (activeRenderer !== undefined || activeRealm.renderWorker !== undefined) &&
    message.worldIdentity === activeRealm.world.identity &&
    !isStaleHostFrame(message)
  );
}

function isRendererBlocked(activeRenderer: Renderer | undefined): activeRenderer is Renderer {
  return activeRenderer !== undefined && activeRenderer.state() !== 'alive';
}

function isFrameActive(activeRealm: WorkerRealm, message: ExecutionFrameMessage): boolean {
  return realm === activeRealm && !isStaleHostFrame(message);
}

function needsSourcePublication(
  activeRealm: WorkerRealm,
  message: ExecutionFrameMessage,
): SourceRenderWorker | undefined {
  return message.render === false ? undefined : activeRealm.renderWorker;
}

function postFrameAdmission(
  worldIdentity: string,
  frameId: number,
  phase: 'render-wait' | 'source',
): void {
  scope.postMessage({
    kind: 'frame-admission',
    worldIdentity,
    frameId,
    phase,
  });
}

function createRenderWaitNotifier(
  worldIdentity: string,
  frameId: number,
): { readonly onWait: () => void; finish(): void } {
  let waiting = false;
  return {
    onWait: () => {
      if (waiting) return;
      waiting = true;
      postFrameAdmission(worldIdentity, frameId, 'render-wait');
    },
    finish: () => {
      if (waiting) postFrameAdmission(worldIdentity, frameId, 'source');
    },
  };
}

async function runFrame(message: ExecutionFrameMessage): Promise<void> {
  if (autonomous.inFlight !== undefined) await autonomous.inFlight;
  const activeRealm = realm;
  const activeRenderer = renderer;
  if (!canRunHostFrame(activeRealm, activeRenderer, message)) return;
  const publishFrameId = resolvedHostPublishFrameId(message);
  stepRetainedBytes();
  // A frame dispatched before native loss still owns Host credit. Keep it
  // pending without advancing the World until explicit recovery is complete.
  if (isRendererBlocked(activeRenderer) && !(await waitUntilRendererAlive(activeRenderer))) return;
  // Host credit returns from the Render Worker directly; its completion may still be
  // queued here. Recheck current readiness and capacity together after every await:
  // loss can release an old queue while its replacement is not ready yet.
  // The time spent here is this frame's publication-credit wait (engineCreditWaitMs).
  // An update-only step (render: false) publishes nothing to the Render Worker, so it
  // needs neither a publication slot nor admission and never reaches frame-submitted
  // stall/counter accounting.
  let creditWaitMs = 0;
  const renderWorker = needsSourcePublication(activeRealm, message);
  if (renderWorker !== undefined) {
    const waitStarted = performance.now();
    const waitNotice = createRenderWaitNotifier(activeRealm.world.identity, message.frameId);
    do {
      if (!(await renderWorker.waitForPublicationCapacity(waitNotice.onWait))) return;
      if (!isFrameActive(activeRealm, message)) return;
    } while (!renderWorker.hasPublicationCapacity);
    waitNotice.finish();
    creditWaitMs = performance.now() - waitStarted;
  }
  if (!isFrameActive(activeRealm, message)) return;
  if (renderWorker !== undefined && !admitSourcePublication(activeRealm, message)) return;
  // Advance synchronously from admission: no tick may separate the stale-frame check above
  // from the World update that claims this frame.
  await advanceFrame(activeRealm, activeRenderer, message, creditWaitMs, publishFrameId);
}

/** Updates the admitted frame's World, then publishes or renders it. */
async function advanceFrame(
  activeRealm: WorkerRealm,
  activeRenderer: Renderer | undefined,
  message: ExecutionFrameMessage,
  creditWaitMs = 0,
  publishFrameId = message.frameId,
  extra?: SimulationCompletionExtra,
): Promise<void> {
  const { world } = activeRealm;
  applyHostFrameState(activeRealm, message);
  const sampleTimeSeconds = frameSampleTimeSeconds(message);
  applyDrawingBufferSize(activeRealm, message);
  admitInspections();
  const started = performance.now();
  const profileSession = activeRealm.profiler?.activeSession();
  const profileFrame = beginProfileFrame(profileSession);
  try {
    activeRealm.levels?.beginFrame(message.render !== false);
    const update = profilePhase(profileSession, 'world-update-primary', () =>
      world.update(message.deltaSeconds),
    );
    if (!update.ok) throw update.error;
    if (postWorldPoisoned(world)) {
      autonomous.pacer?.stop();
      activeRealm.levels?.stopRequests();
      return;
    }
    const updateFinished = performance.now();
    const simulation = frameSimulationTiming(
      updateFinished - started,
      activeRealm.kernelSlices?.takeLastDispatch() ?? null,
    );
    activeRealm.levels?.step();
    activeRealm.observation?.prepareFrame();
    if (message.render === false) {
      // The skipped picture still advances the implicit render-sample clock.
      renderSampleTimeSeconds = sampleTimeSeconds;
      lastFrameId = publishFrameId;
      postSimulationComplete(activeRealm, message.frameId, simulation, undefined, {
        ...(extra ?? {}),
        ...(publishFrameId === message.frameId ? {} : { resolvedFrameId: publishFrameId }),
      });
      return;
    }
    if (activeRealm.renderWorker !== undefined) {
      await publishSourceFrame(
        activeRealm,
        activeRealm.renderWorker,
        message,
        sampleTimeSeconds,
        simulation,
        creditWaitMs,
        publishFrameId,
        extra,
      );
      return;
    }
    if (activeRenderer === undefined) return;
    await renderFrame(
      activeRealm,
      activeRenderer,
      message,
      sampleTimeSeconds,
      simulation,
      profileSession,
      profileFrame,
    );
  } catch (cause) {
    autonomous.pacer?.stop();
    if (world.execution.health === 'poisoned') activeRealm.levels?.stopRequests();
    postFrameFault(world, cause);
  } finally {
    endProfileFrame(profileSession, profileFrame);
  }
}

async function rebuild(message: ExecutionRebuildMessage): Promise<void> {
  const activeRealm = realm;
  if (
    activeRealm === undefined ||
    (renderer === undefined && activeRealm.renderWorker === undefined) ||
    message.worldIdentity !== activeRealm.world.identity
  )
    return;
  const previousWorldIdentity = activeRealm.world.identity;
  autonomous.generation += 1;
  autonomous.pacer?.stop();
  if (autonomous.inFlight !== undefined) await autonomous.inFlight;
  try {
    const cancelled = inspectionQueue.splice(0, inspectionQueue.length);
    for (const job of cancelled)
      scope.postMessage({
        kind: 'inspect-result',
        requestId: job.requestId,
        worldIdentity: previousWorldIdentity,
        result: {
          ok: false,
          error: {
            code: 'live-world-stale',
            hint: 'The World was rebuilt before inspection admission.',
            detail: { worldIdentity: previousWorldIdentity },
          },
        },
      });
    const canvas = message.canvas ?? activeRealm.canvas;
    if (canvas === undefined) throw new Error('World rebuild requires a fresh rendering canvas');
    activeRealm.stoppingLevels = true;
    await activeRealm.levels?.closeStopped('replace-world');
    await activeRealm.renderWorker?.dispose();
    const init: ExecutionInitMessage = {
      ...activeRealm.init,
      canvas,
      ...(message.pipelineLibrary === undefined
        ? {}
        : { pipelineLibrary: message.pipelineLibrary }),
    };
    if (!(await createRealm(init))) return;
    scope.postMessage({
      kind: 'rebuilt',
      previousWorldIdentity,
      worldIdentity: realm?.world.identity ?? '',
    });
  } catch (cause) {
    postFault(
      'rebuild',
      'app-execution-rebuild-failed',
      'bootstrap creates a fresh World identity',
      'inspect the bootstrap cause or create a new App',
      cause,
    );
  }
}

function receiveWorkerLifecycle(
  message: HostToEngineMessage | FrameRequest,
  takePreload: (() => RenderWorkerPreload | undefined) | undefined,
): boolean {
  switch (message.kind) {
    case 'browser-render-error':
      browserRenderWorkers.failed(message.workerId, message.message);
      return true;
    case 'native-frame-request':
      nativeFrames?.receive(message);
      return true;
    case 'init':
      if (message.workers.render.enabled) {
        nativeFrames = createWorkerFrameResponder(scope);
        autonomous.pacer = new AutonomousWorkerPacer(runAutonomousTick);
      }
      void withRealmTransition(() => initialize(message, takePreload));
      return true;
    case 'dispose':
      autonomous.pacer?.dispose();
      autonomous.pacer = undefined;
      resetAutonomousState();
      nativeFrames?.dispose();
      nativeFrames = undefined;
      inspectionsClosed = true;
      void withRealmTransition(async () => {
        const target = realm;
        realm = undefined;
        inspectionQueue.length = 0;
        try {
          if (target !== undefined) await disposeRealm(target);
          scope.postMessage({ kind: 'disposed' });
        } catch (cause) {
          scope.postMessage({ kind: 'disposed', error: serializableDetail(cause) });
        } finally {
          target?.init.bootstrapPort?.close();
          videoEndpoint?.close();
          scope.close();
        }
      });
      return true;
    default:
      return receiveTaskWorkerFailure(message);
  }
}

/** A page-owned pool Worker failed; its dispatcher rejects the running task and replaces it. */
function receiveTaskWorkerFailure(message: HostToEngineMessage | FrameRequest): boolean {
  if (message.kind !== 'task-worker-error') return false;
  taskWorkerListeners.get(message.workerId)?.error(new Error(message.message));
  return true;
}

async function applyRealmConfiguration(message: ConfigurationApplyRequest): Promise<void> {
  freezeConfiguration(message.plan);
  const target = realm;
  const currentRenderer = renderer;
  const result =
    target === undefined ||
    realmTransitions > 0 ||
    target.world.identity !== message.worldIdentity ||
    target.init.startup?.revision !== message.previousRevision ||
    message.plan.revision <= message.previousRevision
      ? {
          ok: false as const,
          error: staleConfiguration('the Engine realm or configuration revision changed'),
        }
      : target.renderWorker !== undefined
        ? await target.renderWorker.applyConfiguration(message.plan, message.previousRevision)
        : currentRenderer === undefined
          ? { ok: false as const, error: staleConfiguration('the Renderer is unavailable') }
          : applyRenderConfiguration(currentRenderer, message.plan);
  if (result.ok && realm === target && target !== undefined)
    target.init = { ...target.init, startup: message.plan };
  scope.postMessage(
    configurationApplyResponse(
      message,
      realm === target
        ? result
        : { ok: false, error: staleConfiguration('the World was replaced during configuration') },
    ),
  );
}

export function receiveEngineWorkerInput(
  event: MessageEvent<HostToEngineMessage | FrameRequest>,
  takePreload?: () => RenderWorkerPreload | undefined,
): void {
  const message = event.data;
  if (receiveWorkerLifecycle(message, takePreload)) return;
  switch (message.kind) {
    case 'surface-result': {
      const target = realm;
      if (
        target?.world.identity !== message.worldIdentity ||
        target.pendingSurface?.requestId !== message.requestId
      )
        return;
      target.pendingSurface.complete(message.result);
      return;
    }
    case 'render-replace':
      void realm?.renderWorker
        ?.replace(
          message.epoch,
          message.canvas,
          message.pipelineLibrary,
          message.backgroundPipelineLibrary,
        )
        .catch((cause) =>
          postFault(
            'runtime',
            'render-worker-recovery-failed',
            'replacement Renderer starts',
            'inspect replacement failure',
            cause,
          ),
        );
      return;
    case 'configuration-apply':
      void applyRealmConfiguration(message);
      return;
    case 'frame':
      void runFrame(message);
      return;
    case 'autonomous-pacing':
      receiveAutonomousPacing(message);
      return;
    case 'host-state':
      receiveHostState(message);
      return;
    case 'inspect':
      inspectionQueue.push(message);
      admitInspections();
      return;
    case 'inspect-cancel': {
      // A request absent from the queue has either started or already posted
      // its terminal result. Keep the caller attached to that execution rather
      // than falsely claiming it was cancelled before admission.
      const index = inspectionQueue.findIndex((job) => job.requestId === message.requestId);
      if (index >= 0) inspectionQueue.splice(index, 1);
      scope.postMessage({
        kind: 'inspect-canceled',
        requestId: message.requestId,
        worldIdentity: realm?.world.identity ?? message.worldIdentity,
        admitted: index < 0,
      });
      return;
    }
    case 'rebuild':
      void withRealmTransition(() => rebuildQueue.enqueue(() => rebuild(message)));
      return;
    case 'input-clear':
      inputBackend.revokeInjectedLease();
      return;
    case 'input-lease-open':
      inputBackend.beginInjectedLease();
      return;
    case 'memory-pressure':
      receiveMemoryPressure();
      return;
    case 'profile-finish':
      receiveProfileFinish(message);
      return;
  }
}

scope.onmessage = receiveEngineWorkerInput;

function receiveMemoryPressure(): void {
  realm?.assetAssembly?.registry.trimReadCache();
  try {
    realm?.renderWorker?.trimReadCache();
  } catch {
    // A terminated Render Worker holds no read caches.
  }
}

function receiveProfileFinish(
  message: Extract<HostToEngineMessage, { kind: 'profile-finish' }>,
): void {
  try {
    const current = realm;
    const active = current?.profiler?.activeSession();
    if (
      active !== undefined &&
      (message.worldIdentity === undefined || current?.world.identity === message.worldIdentity) &&
      (message.captureId === undefined || active.captureId === message.captureId)
    )
      active.finish();
  } catch {
    // Diagnostic cleanup is best effort and never changes the Worker state.
  }
}
