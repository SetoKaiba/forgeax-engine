// Unified RenderKernel runtime renderer entry point (`createKernelRenderer`).
// Selects WebGPU (with automatic WebGL2 WASM fallback) via Runtime's backend policy,
// wires browser/canvas swapchain presentation + AssetRegistry with default decoders,
// and exposes a single-authority `KernelRenderHost` for ECS scenes without touching
// legacy `packages/render/src/world/*` or `packages/render-graph`.

import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import type { World } from '@forgeax/engine-ecs';
import {
  appliedOutputColorSpace,
  type OutputColorSpace,
  type OutputColorSpaceFallbackObservation,
  type OutputColorSpaceReport,
  type RendererOptions,
} from '@forgeax/engine-render';
import {
  EngineEnvironmentError,
  EXTENDED_LIGHTING_REQUIRED_SAMPLED_TEXTURES,
} from '@forgeax/engine-render/internal/backend-contract';
import {
  createKernelRenderHost,
  createKernelRenderHostFromDevice,
  type KernelRenderCanvasBinding,
  type KernelRenderHost,
  type KernelRenderWorldOptions,
  type OwnedKernelRenderHost,
} from '@forgeax/engine-render/kernel';
import type {
  RhiCanvasContext,
  RhiCanvasTarget,
  RhiCaps,
  RhiDevice,
  RhiError,
  RhiErrorCode,
  RhiInstance,
  TextureFormat,
} from '@forgeax/engine-rhi';
import { err, ok, type Result } from '@forgeax/engine-types';
import { installDefaultAssetDecoders } from './asset-contributions';
import {
  type BackendPackSelection,
  loadBackendPack,
  type RendererBackendKind,
} from './backend-selection';

const GPU_TEX_COPY_SRC = 0x01;
const GPU_TEX_COPY_DST = 0x02;
const GPU_TEX_RENDER_ATTACHMENT = 0x10;
const RHI_REPLAY_HOOKS_SYMBOL = Symbol.for('forgeax.render-kernel.rhi-replay-hooks');

const FALLBACK_ERROR_CODES = new Set<RhiErrorCode>([
  'adapter-unavailable',
  'feature-not-enabled',
  'limit-exceeded',
  'rhi-not-available',
  'device-lost',
  'oom',
]);

export interface KernelFramePassTimingSample {
  readonly labelId: number;
  readonly passKind: 'raster' | 'compute';
  readonly executionIndex: number;
  readonly beginningTick: bigint;
  readonly endTick: bigint;
  readonly durationNanoseconds: number;
  readonly equalTicks: boolean;
  readonly invertedTicks: boolean;
}

export interface KernelFrameTimingData {
  readonly timestampPeriodNanoseconds: number;
  readonly passCapacity: number;
  readonly droppedPassCount: number;
  readonly passes: readonly KernelFramePassTimingSample[];
}

export interface KernelFrameTimingHandle {
  readonly resolve: () => Promise<
    Result<KernelFrameTimingData, { readonly message: string; readonly code?: string }>
  >;
  readonly release: () => void;
}

interface ReplayDeviceHooksEntry {
  readonly beforeSubmit?: ((device: RhiDevice) => RhiError | undefined) | undefined;
  readonly onFrameBoundary?: (() => void) | undefined;
  readonly gpuPassTiming?:
    | {
        readonly maxPassesPerFrame: number;
        readonly maxFramesInFlight: number;
        readonly onFrameTimingCapture?: ((handle: KernelFrameTimingHandle) => void) | undefined;
      }
    | undefined;
  readonly resolvePassLabel?:
    | ((labelId: number, kind: 'raster' | 'compute') => string | undefined)
    | undefined;
}

function getReplayHooksRegistry(): WeakMap<object, ReplayDeviceHooksEntry> {
  const host = globalThis as Record<symbol, WeakMap<object, ReplayDeviceHooksEntry> | undefined>;
  let registry = host[RHI_REPLAY_HOOKS_SYMBOL];
  if (registry === undefined) {
    registry = new WeakMap<object, ReplayDeviceHooksEntry>();
    host[RHI_REPLAY_HOOKS_SYMBOL] = registry;
  }
  return registry;
}

function isFallbackEligibleRhiError(cause: unknown): boolean {
  if (cause === null || typeof cause !== 'object') return false;
  const candidate = cause as { readonly code?: unknown; readonly detail?: unknown };
  if (typeof candidate.code !== 'string') return false;
  if (FALLBACK_ERROR_CODES.has(candidate.code as RhiErrorCode)) return true;
  if (candidate.code !== 'webgpu-runtime-error') return false;
  const detail = candidate.detail as { readonly error?: { readonly code?: unknown } } | undefined;
  const nestedCode = detail?.error?.code;
  return nestedCode === 'request-adapter-threw' || nestedCode === 'request-device-threw';
}

function normalizeTimingPoolLimits(
  opts: RendererOptions['gpuPassTiming'],
):
  | { readonly ok: true; readonly maxPassesPerFrame: number; readonly maxFramesInFlight: number }
  | { readonly ok: false } {
  const maxPassesPerFrame = opts?.maxPassesPerFrame ?? 256;
  const maxFramesInFlight = opts?.maxFramesInFlight ?? 3;
  const retentionFrames = opts?.retentionFrames ?? 8;
  const valid =
    Number.isInteger(maxPassesPerFrame) &&
    maxPassesPerFrame >= 1 &&
    maxPassesPerFrame <= 2048 &&
    Number.isInteger(maxFramesInFlight) &&
    maxFramesInFlight >= 1 &&
    maxFramesInFlight <= 8 &&
    Number.isInteger(retentionFrames) &&
    retentionFrames >= 1 &&
    retentionFrames <= 8;
  return valid ? { ok: true, maxPassesPerFrame, maxFramesInFlight } : { ok: false };
}

async function resolveWgpuWasmModule(): Promise<unknown> {
  try {
    const mod = (await import('@forgeax/engine-rhi-wgpu')) as {
      ensureReady?: () => Promise<unknown>;
    };
    const ns = (await mod.ensureReady?.()) as
      | { WasmWgpuRenderKernel?: unknown; kernelWasmMemory?: unknown }
      | undefined;
    if (
      ns !== undefined &&
      typeof ns.WasmWgpuRenderKernel === 'function' &&
      typeof ns.kernelWasmMemory === 'function'
    ) {
      return ns;
    }
  } catch {
    // Non-WASM or test mocks without wgpu-wasm fall back to RhiPhysicalExecutor.
  }
  return undefined;
}

export interface CreateKernelRendererOptions {
  /** Optional explicit RHI instance (e.g. Dawn or custom test backend). */
  readonly rhi?: RhiInstance | undefined;
  /** Optional RHI lifecycle instrumentation (`beforeSubmit`, `deviceLost`, frame boundary). */
  readonly rhiInstrumentation?: RendererOptions['rhiInstrumentation'];
  /** Optional bounded GPU pass timing configuration (`timestamp-query`). */
  readonly gpuPassTiming?: RendererOptions['gpuPassTiming'];
  /** Optional pre-created RenderKernel execution target (e.g. `NativeRenderKernel`). */
  readonly kernel?: Parameters<typeof createKernelRenderHost>[0] | undefined;
  /** Backend preference (`'auto'` default: WebGPU with WebGL2 WASM fallback). */
  readonly renderBackend?: RendererOptions['renderBackend'];
  readonly androidBackendPolicy?: RendererOptions['androidBackendPolicy'];
  /** Optional pre-existing `AssetRegistry` (creates one with default decoders when omitted). */
  readonly assets?: AssetRegistry | undefined;
  readonly width?: number | undefined;
  readonly height?: number | undefined;
  readonly alpha?: boolean | undefined;
  readonly surfaceAlphaMode?: RendererOptions['surfaceAlphaMode'];
  readonly outputColorSpace?: OutputColorSpace | undefined;
  readonly shadowMapSize?: number | undefined;
  readonly outputFormat?: GPUTextureFormat | undefined;
  readonly autoSyncAssets?: boolean | undefined;
  readonly autoSyncEcsFeatures?: boolean | undefined;
}

export interface KernelRuntimeRenderer {
  readonly host: KernelRenderHost;
  readonly assets: AssetRegistry;
  readonly backendKind: RendererBackendKind | 'native-kernel';
  readonly device?: RhiDevice | undefined;
  readonly deviceCaps?: Readonly<RhiCaps> | undefined;
  readonly outputFormat: GPUTextureFormat;
  readonly outputColorSpaceReport?: OutputColorSpaceReport | undefined;
  readonly setOutputColorSpace?:
    | ((colorSpace: OutputColorSpace) => Result<OutputColorSpaceReport, RhiError>)
    | undefined;
  readonly headless: boolean;
  readonly width: number;
  readonly height: number;
  resize(width: number, height: number): void;
  render(
    world: World,
    options?: Partial<KernelRenderWorldOptions>,
  ): ReturnType<KernelRenderHost['renderWorld']>;
  readback(
    world: World,
    options?: Partial<KernelRenderWorldOptions>,
  ): ReturnType<KernelRenderHost['readbackTicket']>;
  /** Consumes the hardware GPU pass timing handle captured during the most recent submit. */
  readonly consumeLastFrameTimingHandle?: (() => KernelFrameTimingHandle | undefined) | undefined;
  /** Resolves when all GPU commands submitted so far on this renderer's queue complete. */
  readonly onSubmittedWorkDone?: (() => Promise<void>) | undefined;
  /** Resolves if the underlying GPU device is lost. */
  readonly deviceLost?: Promise<unknown> | undefined;
  /** Subscribes to asynchronous GPU uncaptured errors translated to `RhiError`. */
  readonly onDeviceError?: ((listener: (error: RhiError) => void) => () => void) | undefined;
  dispose(): void;
}

function resolveCanvasDimensions(
  canvas: RhiCanvasTarget | null | undefined,
  optWidth: number | undefined,
  optHeight: number | undefined,
): { readonly width: number; readonly height: number } {
  const c = canvas as { readonly width?: number; readonly height?: number } | null | undefined;
  const w = Math.max(1, (optWidth ?? c?.width ?? 640) | 0);
  const h = Math.max(1, (optHeight ?? c?.height ?? 360) | 0);
  return { width: w, height: h };
}

function makeOutputColorSpaceFallback(
  observed: OutputColorSpaceFallbackObservation,
  reported?: string,
): OutputColorSpaceReport {
  return {
    status: 'fallback',
    requested: 'display-p3',
    effective: 'srgb',
    fallback: {
      code: 'canvas-color-space-unsupported',
      expected:
        "a canvas context whose getConfiguration().colorSpace is 'display-p3' after configure",
      hint:
        observed === 'configure-rejected'
          ? 'the backend rejected colorSpace display-p3; output stays sRGB-encoded and sRGB-presented'
          : 'this backend or host cannot present Display P3; output stays sRGB-encoded and sRGB-presented',
      detail: {
        requested: 'display-p3',
        observed,
        ...(reported === undefined ? {} : { reported }),
      },
    },
  };
}

function observeDisplayP3SurfaceConfig(
  configuration: { readonly colorSpace?: string | undefined } | undefined,
): OutputColorSpaceReport {
  if (configuration === undefined) return makeOutputColorSpaceFallback('configuration-absent');
  if (!('colorSpace' in configuration) || configuration.colorSpace === undefined) {
    return makeOutputColorSpaceFallback('color-space-absent');
  }
  if (configuration.colorSpace !== 'display-p3') {
    return makeOutputColorSpaceFallback('color-space-mismatch', String(configuration.colorSpace));
  }
  return appliedOutputColorSpace('display-p3');
}

function resolveSurfaceFormat(
  requestedFormat: GPUTextureFormat | undefined,
  backendWithCanvas: { readonly getPreferredCanvasFormat?: () => GPUTextureFormat },
  rhiWithCanvas: { readonly getPreferredCanvasFormat?: () => GPUTextureFormat },
  isWebGl2: boolean,
): GPUTextureFormat {
  if (requestedFormat !== undefined) return requestedFormat;
  if (isWebGl2) return 'rgba8unorm';
  const navGpu = (
    globalThis as {
      navigator?: { gpu?: { getPreferredCanvasFormat?: () => GPUTextureFormat } };
    }
  ).navigator?.gpu;
  return (
    navGpu?.getPreferredCanvasFormat?.() ??
    backendWithCanvas.getPreferredCanvasFormat?.() ??
    rhiWithCanvas.getPreferredCanvasFormat?.() ??
    'bgra8unorm'
  );
}

function resolveSurfaceViewFormats(format: GPUTextureFormat, isWebGl2: boolean): TextureFormat[] {
  if (isWebGl2) return [];
  if (format === 'bgra8unorm') return ['bgra8unorm-srgb'];
  if (format === 'rgba8unorm') return ['rgba8unorm-srgb'];
  return [];
}

function resolveSurfaceAlphaMode(
  ctx: RhiCanvasContext,
  alpha: boolean,
  isWebGl2: boolean,
): 'premultiplied' | 'opaque' {
  const requested = alpha ? 'premultiplied' : 'opaque';
  const modes = ctx.supportedAlphaModes;
  if (modes === undefined) return isWebGl2 ? 'opaque' : requested;
  if (modes.includes(requested)) return requested;
  if (requested === 'premultiplied' && modes.includes('opaque')) return 'opaque';
  return requested;
}

function resolveSurfaceUsage(ctx: RhiCanvasContext, isWebGl2: boolean): number {
  if (isWebGl2) return GPU_TEX_RENDER_ATTACHMENT;
  const supported = ctx.supportedTextureUsages;
  if (supported === undefined) {
    return GPU_TEX_RENDER_ATTACHMENT | GPU_TEX_COPY_SRC | GPU_TEX_COPY_DST;
  }
  return (
    GPU_TEX_RENDER_ATTACHMENT |
    ((supported & GPU_TEX_COPY_SRC) !== 0 ? GPU_TEX_COPY_SRC : 0) |
    ((supported & GPU_TEX_COPY_DST) !== 0 ? GPU_TEX_COPY_DST : 0)
  );
}

function negotiateSurfaceColorSpace(
  ctx: RhiCanvasContext,
  baseDescriptor: {
    readonly device: RhiDevice;
    readonly format: TextureFormat;
    readonly alphaMode: 'premultiplied' | 'opaque';
    readonly usage: number;
    readonly viewFormats: TextureFormat[];
  },
  requested: OutputColorSpace,
): Result<OutputColorSpaceReport, RhiError> {
  if (requested === 'display-p3') {
    const wide = ctx.configure({ ...baseDescriptor, colorSpace: 'display-p3' });
    const report = wide.ok
      ? observeDisplayP3SurfaceConfig(ctx.getConfiguration?.())
      : makeOutputColorSpaceFallback('configure-rejected', wide.error.code);
    if (report.effective === 'display-p3') {
      return ok(report);
    }
    const fallbackCfg = ctx.configure(baseDescriptor);
    return fallbackCfg.ok ? ok(report) : err(fallbackCfg.error);
  }
  const srgbCfg = ctx.configure(baseDescriptor);
  return srgbCfg.ok ? ok(appliedOutputColorSpace('srgb')) : err(srgbCfg.error);
}

function headlessCanvasResult(
  outputFormat: GPUTextureFormat,
  requestedColorSpace: OutputColorSpace,
): {
  readonly binding: undefined;
  readonly context: undefined;
  readonly outputFormat: GPUTextureFormat;
  readonly headless: true;
  readonly outputColorSpaceReport: OutputColorSpaceReport;
  readonly reconfigureColorSpace: (
    requested: OutputColorSpace,
  ) => Result<OutputColorSpaceReport, RhiError>;
} {
  const reportFor = (space: OutputColorSpace): OutputColorSpaceReport =>
    space === 'display-p3'
      ? makeOutputColorSpaceFallback('configuration-absent')
      : appliedOutputColorSpace('srgb');
  return {
    binding: undefined,
    context: undefined,
    outputFormat,
    headless: true,
    outputColorSpaceReport: reportFor(requestedColorSpace),
    reconfigureColorSpace: (space) => ok(reportFor(space)),
  };
}

function tryBindCanvas(
  backend: Extract<BackendPackSelection, { readonly ok: true }>['value'],
  device: RhiDevice,
  canvas: RhiCanvasTarget | null | undefined,
  alpha: boolean,
  requestedFormat: GPUTextureFormat | undefined,
  requestedColorSpace: OutputColorSpace = 'srgb',
): {
  readonly binding: KernelRenderCanvasBinding | undefined;
  readonly context: RhiCanvasContext | undefined;
  readonly outputFormat: GPUTextureFormat;
  readonly headless: boolean;
  readonly outputColorSpaceReport: OutputColorSpaceReport;
  readonly reconfigureColorSpace: (
    requested: OutputColorSpace,
  ) => Result<OutputColorSpaceReport, RhiError>;
} {
  const isWebGl2 = device.caps?.backendKind === 'wgpu-webgl2';
  const fallbackFormat: GPUTextureFormat = requestedFormat ?? 'rgba8unorm';
  if (canvas === null || canvas === undefined) {
    return headlessCanvasResult(fallbackFormat, requestedColorSpace);
  }
  const backendWithCanvas = backend as typeof backend & {
    readonly acquireCanvasContext?: (target: RhiCanvasTarget) => Result<RhiCanvasContext, unknown>;
    readonly getPreferredCanvasFormat?: () => GPUTextureFormat;
  };
  const rhiWithCanvas = backend.rhi as RhiInstance & {
    acquireCanvasContext?: (target: RhiCanvasTarget) => Result<RhiCanvasContext, unknown>;
    getPreferredCanvasFormat?: () => GPUTextureFormat;
  };
  const acquireCanvasContext =
    typeof backendWithCanvas.acquireCanvasContext === 'function'
      ? backendWithCanvas.acquireCanvasContext.bind(backendWithCanvas)
      : typeof rhiWithCanvas.acquireCanvasContext === 'function'
        ? rhiWithCanvas.acquireCanvasContext.bind(rhiWithCanvas)
        : undefined;
  if (acquireCanvasContext === undefined) {
    return headlessCanvasResult(fallbackFormat, requestedColorSpace);
  }
  const ctxRes = acquireCanvasContext(canvas);
  if (!ctxRes.ok) {
    return headlessCanvasResult(fallbackFormat, requestedColorSpace);
  }
  const ctx = ctxRes.value;
  const format = resolveSurfaceFormat(requestedFormat, backendWithCanvas, rhiWithCanvas, isWebGl2);
  const viewFormats = resolveSurfaceViewFormats(format, isWebGl2);
  const resolvedSurfaceRes = backend.instrumentation?.resolveSurfaceDevice?.(device);
  if (resolvedSurfaceRes !== undefined && !resolvedSurfaceRes.ok) {
    return headlessCanvasResult(fallbackFormat, requestedColorSpace);
  }
  const surfaceDevice = resolvedSurfaceRes !== undefined ? resolvedSurfaceRes.value : device;
  const baseDescriptor = {
    device: surfaceDevice,
    format: format as TextureFormat,
    alphaMode: resolveSurfaceAlphaMode(ctx, alpha, isWebGl2),
    usage: resolveSurfaceUsage(ctx, isWebGl2),
    viewFormats,
  };
  const negotiated = negotiateSurfaceColorSpace(ctx, baseDescriptor, requestedColorSpace);
  if (!negotiated.ok) {
    return headlessCanvasResult(fallbackFormat, requestedColorSpace);
  }
  return {
    binding: {
      outputFormat: format,
      getCurrentTexture: () => ctx.getCurrentTexture(),
      createTextureView: (tex, desc) => device.createTextureView(tex, desc),
    },
    context: ctx,
    outputFormat: format,
    headless: false,
    outputColorSpaceReport: negotiated.value,
    reconfigureColorSpace: (nextSpace) =>
      negotiateSurfaceColorSpace(ctx, baseDescriptor, nextSpace),
  };
}

function wrapKernelRuntimeRenderer(params: {
  readonly host: KernelRenderHost;
  readonly assets: AssetRegistry;
  readonly backendKind: KernelRuntimeRenderer['backendKind'];
  readonly device?: RhiDevice | undefined;
  readonly deviceCaps?: Readonly<RhiCaps> | undefined;
  readonly outputFormat: GPUTextureFormat;
  readonly outputColorSpaceReport?: OutputColorSpaceReport | undefined;
  readonly reconfigureColorSpace?:
    | ((requested: OutputColorSpace) => Result<OutputColorSpaceReport, RhiError>)
    | undefined;
  readonly headless: boolean;
  readonly initialWidth: number;
  readonly initialHeight: number;
  readonly consumeLastFrameTimingHandle?: (() => KernelFrameTimingHandle | undefined) | undefined;
  readonly onSubmittedWorkDone?: (() => Promise<void>) | undefined;
  readonly deviceLost?: Promise<unknown> | undefined;
  readonly onDeviceError?: ((listener: (error: RhiError) => void) => () => void) | undefined;
  readonly onDispose: () => void;
}): KernelRuntimeRenderer {
  let width = params.initialWidth;
  let height = params.initialHeight;
  let nextReadbackTicket = 90_000;
  let disposed = false;
  let outputColorSpaceReport: OutputColorSpaceReport =
    params.outputColorSpaceReport ?? appliedOutputColorSpace('srgb');

  return {
    host: params.host,
    assets: params.assets,
    backendKind: params.backendKind,
    ...(params.device === undefined ? {} : { device: params.device }),
    ...(params.deviceCaps === undefined ? {} : { deviceCaps: params.deviceCaps }),
    outputFormat: params.outputFormat,
    get outputColorSpaceReport() {
      return outputColorSpaceReport;
    },
    setOutputColorSpace(requested: OutputColorSpace): Result<OutputColorSpaceReport, RhiError> {
      if (params.reconfigureColorSpace === undefined) {
        outputColorSpaceReport =
          requested === 'display-p3'
            ? makeOutputColorSpaceFallback('configuration-absent')
            : appliedOutputColorSpace('srgb');
        return ok(outputColorSpaceReport);
      }
      const next = params.reconfigureColorSpace(requested);
      if (!next.ok) return next;
      outputColorSpaceReport = next.value;
      return ok(outputColorSpaceReport);
    },
    headless: params.headless,
    get width() {
      return width;
    },
    get height() {
      return height;
    },
    resize(w, h) {
      width = Math.max(1, w | 0);
      height = Math.max(1, h | 0);
    },
    render(world, options) {
      return params.host.renderWorld(world, {
        width: options?.width ?? width,
        height: options?.height ?? height,
        ...options,
      });
    },
    async readback(world, options) {
      const ticketId = options?.readbackTicketId ?? ++nextReadbackTicket;
      const submitRes = params.host.renderWorld(world, {
        width: options?.width ?? width,
        height: options?.height ?? height,
        ...options,
        readbackTicketId: ticketId,
      });
      if (!submitRes.ok) return err(submitRes.error);
      return params.host.readbackTicket(ticketId);
    },
    ...(params.consumeLastFrameTimingHandle === undefined
      ? {}
      : { consumeLastFrameTimingHandle: params.consumeLastFrameTimingHandle }),
    ...(params.onSubmittedWorkDone === undefined
      ? {}
      : { onSubmittedWorkDone: params.onSubmittedWorkDone }),
    ...(params.deviceLost === undefined ? {} : { deviceLost: params.deviceLost }),
    ...(params.onDeviceError === undefined ? {} : { onDeviceError: params.onDeviceError }),
    dispose() {
      if (disposed) return;
      disposed = true;
      params.onDispose();
    },
  };
}

function createExplicitKernelRenderer(
  assets: AssetRegistry,
  dims: { readonly width: number; readonly height: number },
  options: CreateKernelRendererOptions & {
    readonly kernel: NonNullable<CreateKernelRendererOptions['kernel']>;
  },
): Result<KernelRuntimeRenderer, EngineEnvironmentError> {
  const format: GPUTextureFormat = options.outputFormat ?? 'rgba8unorm';
  const hostRes = createKernelRenderHost(options.kernel, {
    headless: true,
    outputFormat: format,
    shadowMapSize: options.shadowMapSize,
    autoSyncAssets: options.autoSyncAssets,
    autoSyncEcsFeatures: options.autoSyncEcsFeatures,
  });
  if (!hostRes.ok) {
    return err(new EngineEnvironmentError(hostRes.error.message));
  }
  return ok(
    wrapKernelRuntimeRenderer({
      host: hostRes.value,
      assets,
      backendKind: 'native-kernel',
      outputFormat: format,
      headless: true,
      initialWidth: dims.width,
      initialHeight: dims.height,
      onDispose: () => hostRes.value.dispose(),
    }),
  );
}

function buildBackendPackOptions(options: CreateKernelRendererOptions) {
  return {
    ...(options.rhi === undefined ? {} : { rhi: options.rhi }),
    ...(options.rhiInstrumentation === undefined
      ? {}
      : { rhiInstrumentation: options.rhiInstrumentation }),
    ...(options.renderBackend === undefined ? {} : { renderBackend: options.renderBackend }),
    ...(options.androidBackendPolicy === undefined
      ? {}
      : { androidBackendPolicy: options.androidBackendPolicy }),
  };
}

async function acquireBackendDevice(
  backend: BackendPackSelection,
  canvas: RhiCanvasTarget | null | undefined,
  wantsTimestampQuery: boolean,
): Promise<
  Result<
    {
      readonly backend: Extract<BackendPackSelection, { readonly ok: true }>;
      readonly device: RhiDevice;
    },
    EngineEnvironmentError
  >
> {
  if (!backend.ok) {
    return err(
      new EngineEnvironmentError('kernel renderer backend initialization failed', {
        wgpuError: backend.error,
      }),
    );
  }
  const rhi = backend.value.rhi;
  const adapterRes =
    canvas !== null && canvas !== undefined
      ? await rhi.requestAdapter(undefined, canvas)
      : await rhi.requestAdapter();
  if (!adapterRes.ok) {
    return err(
      new EngineEnvironmentError(
        'GPU adapter unavailable for kernel renderer',
        backend.kind === 'wgpu-webgl2'
          ? { wgpuError: adapterRes.error }
          : { webgpuError: adapterRes.error },
      ),
    );
  }
  const requiredFeatures: GPUFeatureName[] = [];
  for (const feature of [
    'texture-compression-bc',
    'texture-compression-etc2',
    'texture-compression-astc',
    'shader-f16',
    'texture-formats-tier1',
  ] as const) {
    if (adapterRes.value.features?.has(feature) === true) requiredFeatures.push(feature);
  }
  if (wantsTimestampQuery && adapterRes.value.features?.has('timestamp-query') === true) {
    requiredFeatures.push('timestamp-query');
  }
  const requestedLightingLimit =
    (adapterRes.value.limits?.maxSampledTexturesPerShaderStage ?? 0) >=
    EXTENDED_LIGHTING_REQUIRED_SAMPLED_TEXTURES;
  const deviceRes =
    requiredFeatures.length > 0 || requestedLightingLimit
      ? await adapterRes.value.requestDevice({
          ...(requiredFeatures.length > 0 ? { requiredFeatures } : {}),
          ...(requestedLightingLimit
            ? {
                requiredLimits: {
                  maxSampledTexturesPerShaderStage: EXTENDED_LIGHTING_REQUIRED_SAMPLED_TEXTURES,
                },
              }
            : {}),
        })
      : await adapterRes.value.requestDevice();
  if (!deviceRes.ok) {
    return err(
      new EngineEnvironmentError(
        'GPU device creation failed for kernel renderer',
        backend.kind === 'wgpu-webgl2'
          ? { wgpuError: deviceRes.error }
          : { webgpuError: deviceRes.error },
      ),
    );
  }
  return ok({ backend, device: deviceRes.value });
}

function wireReplayHooksAndTiming(
  device: RhiDevice,
  backend: Extract<BackendPackSelection, { readonly ok: true }>,
  gpuPassTiming: RendererOptions['gpuPassTiming'],
): {
  readonly consumeLastFrameTimingHandle: (() => KernelFrameTimingHandle | undefined) | undefined;
  readonly bindHost: (host: KernelRenderHost) => void;
  readonly cleanup: () => void;
} {
  let lastTimingHandle: KernelFrameTimingHandle | undefined;
  let boundHost: KernelRenderHost | undefined;
  const timingLimits =
    gpuPassTiming !== undefined ? normalizeTimingPoolLimits(gpuPassTiming) : undefined;
  const timingEnabled = timingLimits?.ok === true && device.caps.timestampQuery === true;
  const instrumentation = backend.value.instrumentation;
  const resolvePassLabel = (labelId: number): string | undefined => {
    const passName = labelId > 0 ? boundHost?.inspectGraph()?.passes[labelId - 1]?.name : undefined;
    if (passName === 'standard-forward-transparent') return 'transparent';
    return passName;
  };
  getReplayHooksRegistry().set(device as unknown as object, {
    ...(instrumentation?.beforeSubmit === undefined
      ? {}
      : { beforeSubmit: instrumentation.beforeSubmit }),
    ...(instrumentation?.onFrameBoundary === undefined
      ? {}
      : { onFrameBoundary: instrumentation.onFrameBoundary }),
    resolvePassLabel,
    ...(timingEnabled && timingLimits.ok
      ? {
          gpuPassTiming: {
            maxPassesPerFrame: timingLimits.maxPassesPerFrame,
            maxFramesInFlight: timingLimits.maxFramesInFlight,
            onFrameTimingCapture: (handle) => {
              if (lastTimingHandle !== undefined) {
                lastTimingHandle.release();
              }
              lastTimingHandle = handle;
            },
          },
        }
      : {}),
  });
  const consumeLastFrameTimingHandle = timingEnabled
    ? () => {
        const handle = lastTimingHandle;
        lastTimingHandle = undefined;
        return handle;
      }
    : undefined;
  return {
    consumeLastFrameTimingHandle,
    bindHost: (host) => {
      boundHost = host;
    },
    cleanup: () => {
      boundHost = undefined;
      if (lastTimingHandle !== undefined) {
        lastTimingHandle.release();
        lastTimingHandle = undefined;
      }
      getReplayHooksRegistry().delete(device as unknown as object);
    },
  };
}

function preventDefaultIfSupported(event: unknown): void {
  if (
    typeof event === 'object' &&
    event !== null &&
    typeof (event as { preventDefault?: unknown }).preventDefault === 'function'
  ) {
    (event as { preventDefault(): void }).preventDefault();
  }
}

function attachUncapturedErrorFanout(
  device: RhiDevice,
  pack: Extract<BackendPackSelection, { readonly ok: true }>['value'],
): {
  readonly onDeviceError: (listener: (error: RhiError) => void) => () => void;
  readonly cleanup: () => void;
} {
  const listeners = new Set<(error: RhiError) => void>();
  let detachRaw: (() => void) | undefined;
  const raw = pack._internal_getRawDevice?.(device);
  const translate = pack.translateErrorEventToRhiError;
  if (raw !== undefined && raw !== null && typeof raw === 'object' && translate !== undefined) {
    const target = raw as {
      addEventListener?: (type: string, listener: (event: unknown) => void) => void;
      removeEventListener?: (type: string, listener: (event: unknown) => void) => void;
      onuncapturederror?: ((event: unknown) => void) | null;
    };
    const handleEvent = (event: unknown): void => {
      if (listeners.size === 0) return;
      preventDefaultIfSupported(event);
      const translated = translate(event);
      if (translated && !translated.ok) {
        for (const cb of listeners) cb(translated.error);
      }
    };
    if (
      typeof target.addEventListener === 'function' &&
      typeof target.removeEventListener === 'function'
    ) {
      target.addEventListener('uncapturederror', handleEvent);
      detachRaw = () => target.removeEventListener?.('uncapturederror', handleEvent);
    } else {
      target.onuncapturederror = handleEvent;
      detachRaw = () => {
        if (target.onuncapturederror === handleEvent) target.onuncapturederror = null;
      };
    }
  }
  return {
    onDeviceError: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    cleanup: () => {
      detachRaw?.();
      detachRaw = undefined;
      listeners.clear();
    },
  };
}

function resolveDeviceLostSignal(
  device: RhiDevice,
  instrumentation: Extract<BackendPackSelection, { readonly ok: true }>['value']['instrumentation'],
): Promise<unknown> | undefined {
  const baseLost = instrumentation?.deviceLost?.(device) ?? device.lost;
  if (baseLost === undefined || instrumentation?.onDeviceLost === undefined) {
    return baseLost;
  }
  const onDeviceLost = instrumentation.onDeviceLost;
  let notified = false;
  return baseLost.then((info) => {
    if (!notified) {
      notified = true;
      onDeviceLost();
    }
    return info;
  });
}

function shouldUseWgpuWasmKernel(
  effectiveBackendKind: RendererBackendKind,
  backend: {
    readonly value: {
      readonly instrumentation?: {
        readonly beforeSubmit?: unknown;
        readonly onFrameBoundary?: unknown;
      };
    };
  },
  options: CreateKernelRendererOptions,
): boolean {
  if (effectiveBackendKind !== 'wgpu-webgl2') return false;
  if (options.gpuPassTiming !== undefined) return false;
  if (backend.value.instrumentation?.beforeSubmit !== undefined) return false;
  if (backend.value.instrumentation?.onFrameBoundary !== undefined) return false;
  return true;
}

/**
 * Assembles a unified RenderKernel-backed runtime renderer for ECS scenes, supporting
 * live browser/canvas presentation, headless Dawn/Node readback, and Native Metal/DX12/Vulkan.
 */
export async function createKernelRenderer(
  canvas: RhiCanvasTarget | null | undefined,
  options: CreateKernelRendererOptions = {},
): Promise<Result<KernelRuntimeRenderer, EngineEnvironmentError>> {
  const assets = options.assets ?? new AssetRegistry();
  if (options.assets === undefined) {
    installDefaultAssetDecoders(assets);
  }
  const dims = resolveCanvasDimensions(canvas, options.width, options.height);

  if (options.kernel !== undefined) {
    return createExplicitKernelRenderer(assets, dims, { ...options, kernel: options.kernel });
  }

  const packOptions = buildBackendPackOptions(options);
  const primaryPack = await loadBackendPack(packOptions);
  const wantsTimestampQuery = options.gpuPassTiming !== undefined;
  let acquired = await acquireBackendDevice(primaryPack, canvas, wantsTimestampQuery);
  if (
    !acquired.ok &&
    primaryPack.ok &&
    primaryPack.kind === 'webgpu' &&
    (options.renderBackend ?? 'auto') === 'auto' &&
    isFallbackEligibleRhiError(acquired.error.detail.webgpuError)
  ) {
    const primaryError = acquired.error.detail.webgpuError;
    const fallbackPack = await loadBackendPack(packOptions, 'wgpu-webgl2');
    const fallbackAcquired = await acquireBackendDevice(fallbackPack, canvas, wantsTimestampQuery);
    acquired = fallbackAcquired.ok
      ? fallbackAcquired
      : err(
          new EngineEnvironmentError(fallbackAcquired.error.reason, {
            webgpuError: primaryError,
            wgpuError: fallbackAcquired.error.detail.wgpuError,
          }),
        );
  }
  if (!acquired.ok) return acquired;

  const { backend, device } = acquired.value;
  const effectiveBackendKind: RendererBackendKind =
    device.caps.backendKind === 'wgpu-webgl2' ? 'wgpu-webgl2' : backend.kind;
  const effectiveAlpha =
    options.surfaceAlphaMode !== undefined
      ? options.surfaceAlphaMode === 'premultiplied'
      : options.alpha !== false;
  const canvasSetup = tryBindCanvas(
    backend.value,
    device,
    canvas,
    effectiveAlpha,
    options.outputFormat,
    options.outputColorSpace ?? 'srgb',
  );
  const replayHooks = wireReplayHooksAndTiming(device, backend, options.gpuPassTiming);
  const wgpuWasmModule = shouldUseWgpuWasmKernel(effectiveBackendKind, backend, options)
    ? await resolveWgpuWasmModule()
    : undefined;
  const hostOptions = {
    headless: canvasSetup.headless,
    outputFormat: canvasSetup.outputFormat,
    canvasBinding: canvasSetup.binding,
    shadowMapSize: options.shadowMapSize,
    autoSyncAssets: options.autoSyncAssets,
    autoSyncEcsFeatures: options.autoSyncEcsFeatures,
    createShaderModuleImmediate: backend.value.createShaderModuleImmediate,
    ...(wgpuWasmModule === undefined ? {} : { wgpuWasmModule }),
  };
  const ownedRes: Result<OwnedKernelRenderHost, unknown> = await createKernelRenderHostFromDevice(
    device,
    hostOptions as Parameters<typeof createKernelRenderHostFromDevice>[1],
  );
  if (!ownedRes.ok) {
    replayHooks.cleanup();
    backend.value.disposeDevice?.(device);
    return err(
      new EngineEnvironmentError(`kernel host creation failed: ${String(ownedRes.error)}`),
    );
  }

  const owned = ownedRes.value;
  replayHooks.bindHost(owned.host);
  const deviceLost = resolveDeviceLostSignal(device, backend.value.instrumentation);
  const deviceErrors = attachUncapturedErrorFanout(device, backend.value);
  return ok(
    wrapKernelRuntimeRenderer({
      host: owned.host,
      assets,
      backendKind: effectiveBackendKind,
      device,
      deviceCaps: device.caps,
      outputFormat: canvasSetup.outputFormat,
      outputColorSpaceReport: canvasSetup.outputColorSpaceReport,
      reconfigureColorSpace: canvasSetup.reconfigureColorSpace,
      headless: canvasSetup.headless,
      initialWidth: dims.width,
      initialHeight: dims.height,
      consumeLastFrameTimingHandle: replayHooks.consumeLastFrameTimingHandle,
      onSubmittedWorkDone: () => device.queue.onSubmittedWorkDone().then(() => undefined),
      deviceLost,
      onDeviceError: deviceErrors.onDeviceError,
      onDispose: () => {
        deviceErrors.cleanup();
        replayHooks.cleanup();
        owned.dispose();
        canvasSetup.context?.unconfigure?.();
        backend.value.disposeDevice?.(device);
      },
    }),
  );
}
