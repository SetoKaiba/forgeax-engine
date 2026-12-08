import type {
  AndroidBackendPolicy,
  FrameReceipt,
  FrameReceiptObservation,
  Renderer,
  RendererOptions,
} from '@forgeax/engine-render';
import type {
  KernelReadbackResult,
  KernelRenderFeature,
  KernelStandardOutputEffectsInput,
  KernelStandardPipelineFrame,
  KernelStandardSceneRenderer,
  RenderKernelExecutionTarget,
} from '@forgeax/engine-render-kernel';
import type {
  CaptureFrameOptions,
  EncodedTape,
  RecordableBackend,
  RecorderAttachment,
} from '@forgeax/engine-rhi-debug';
import * as webgpu from '@forgeax/engine-rhi-webgpu';
import CanvasTarget from 'three/src/renderers/common/CanvasTarget.js';
import type Color4 from 'three/src/renderers/common/Color4.js';
import type { RenderItem } from 'three/src/renderers/common/Renderer.js';
import type { WebGPURendererParameters as UpstreamParameters } from 'three/src/renderers/webgpu/WebGPURenderer.js';
import {
  type BufferGeometry,
  type Camera,
  Color,
  type ColorRepresentation,
  type CoordinateSystem,
  type CubeCamera,
  CubeTexture,
  FloatType,
  HalfFloatType,
  NoToneMapping,
  type Object3D,
  PCFShadowMap,
  type RenderTarget,
  Scene,
  type ShadowMapType,
  SRGBColorSpace,
  type Texture,
  type ToneMapping,
  UnsignedByteType,
  Vector2,
  Vector4,
  WebGPUCoordinateSystem,
} from 'three/src/Three.Core.js';
import type { DirectCompatibilityLedger } from './direct/direct-compat-ledger';
import { captureDirectCubeEnvironment } from './direct/direct-cube-capture';
import {
  type DirectKernelHostOptions,
  type DirectKernelInspectResult,
  type DirectPlanarCaptureSpec,
  ThreeDirectKernelHost,
} from './direct/direct-renderer-host';
import type { DirectTslPostGraphPlan } from './direct/direct-tsl-post-compiler';
import { filteredEnvironmentTexture } from './environment-source';
import { invalid, ThreeCompatibilityError, unsupported } from './errors';
import type { ThreeGpuAdapterInfo } from './host/contract';
import { formatRhiAdapterInfo, THREE_HOST_ADAPTER_INFO } from './host/internal';
import {
  resolveThreeOutputEffects,
  type ThreeOutputEffects,
  type ThreeOutputEffectsOptions,
} from './output-effects';
import {
  disposeThreePostProcessing,
  getDirectCompatibilityLedger,
  renderThreePostProcessing,
  type ThreePostProcessing,
} from './post-processing';
import type { RendererCallbacks } from './renderer-events';
import {
  copyAndValidateThreeVolumetricFog,
  type ThreeVolumetricFogOptions,
} from './volumetric-fog-validate';
import { captureThreeCubeCamera, filterThreeEnvironment } from './webgl-environment';

export type ThreeExecutionMode = 'direct-kernel';

export interface WebGPURendererParameters extends Omit<UpstreamParameters, 'canvas'> {
  readonly canvas?: HTMLCanvasElement | OffscreenCanvas;
  readonly forgeax?: {
    /** Execution path (single authority: 'direct-kernel'). */
    readonly mode?: ThreeExecutionMode;
    /** Receives a sampled output texture for a canvas hosted outside the browser. */
    readonly presentCanvas?: DirectKernelHostOptions['presentCanvas'];
    /** Creates an independently owned execution target for a hosted canvas. */
    readonly createCanvasTarget?: DirectKernelHostOptions['createCanvasTarget'];
    /** Optional pre-created RenderKernelExecutionTarget (Native/WASM/WebGL2). */
    readonly kernel?: RenderKernelExecutionTarget;
    /** Optional scriptable pipeline features installed on KernelStandardSceneRenderer. */
    readonly kernelFeatures?: readonly KernelRenderFeature<KernelStandardPipelineFrame>[];
    /** Prepares external display layers before the default framebuffer is rendered. */
    readonly prepareDisplayFrame?: () => void;
    /** Optional headless target override. */
    readonly headless?: boolean;
    /** Optional swapchain/output surface format (e.g. 'bgra8unorm' on Metal/DX12). */
    readonly outputFormat?: GPUTextureFormat;
    /** Optional shadow map resolution. */
    readonly shadowMapSize?: number;
    /** Opt-in RHI debug recorder attachment (defaults to false for zero per-frame overhead). */
    readonly rhiDebug?: boolean;
    /** Default: the browser WebGPU backend. An explicit backend is never silently replaced. */
    readonly backend?: RecordableBackend;
    /**
     * Android-only backend admission policy when `backend` is omitted (ignored on non-Android).
     * `WebGPURenderer` defaults to `'permissive'`; `WebGLRenderer` defaults to `'conservative'`.
     */
    readonly androidBackendPolicy?: AndroidBackendPolicy;
    readonly renderer?: Pick<
      RendererOptions,
      'renderBackend' | 'androidBackendPolicy' | 'profiler'
    >;
  };
}

interface ThreeFrameSource {
  readonly uuid: string;
  readonly name: string;
  readonly type: string;
  readonly entityKey: string;
}

export interface ThreeFrameCapture {
  readonly tape: EncodedTape;
  readonly receipt: FrameReceipt;
  readonly sources: readonly ThreeFrameSource[];
  readonly observation: FrameReceiptObservation;
}

const configureOutputEffects = Symbol('configureOutputEffects');
const configureVolumetricFog = Symbol('configureVolumetricFog');
const readFrame = Symbol('readFrame');
const readFrameReceipt = Symbol('readFrameReceipt');

export interface ThreeFrameObservation {
  readonly receipt: FrameReceipt;
  readonly observe: (
    request: Parameters<Renderer['observe']>[1],
  ) => ReturnType<Renderer['observe']>;
}

/** Snapshot the latest submission without gathering scene diagnostics or redrawing. */
export function readThreeFrame(renderer: WebGPURenderer): ThreeFrameObservation | undefined {
  return renderer[readFrame]();
}

export interface ThreeFramePacingOptions {
  /** Maximum outstanding display receipts. Defaults to two. */
  readonly maxFramesInFlight?: number;
}

/** Admit a synchronous display draw on a host tick when a frame credit is available. */
export function paceThreeDisplayFrames<Args extends unknown[]>(
  renderer: WebGPURenderer,
  draw: (...args: Args) => void,
  { maxFramesInFlight = 2 }: ThreeFramePacingOptions = {},
): (...args: Args) => boolean {
  if (!Number.isSafeInteger(maxFramesInFlight) || maxFramesInFlight < 1)
    invalid('maxFramesInFlight must be a positive safe integer').unwrap();
  let pending = 0;
  let submitting = false;
  const release = () => {
    pending -= 1;
  };
  return (...args) => {
    if (submitting || pending >= maxFramesInFlight) return false;
    const previous = renderer[readFrameReceipt]();
    let receipt: FrameReceipt | undefined;
    submitting = true;
    try {
      draw(...args);
    } finally {
      submitting = false;
      receipt = renderer[readFrameReceipt]();
      if (receipt !== undefined && receipt !== previous) {
        pending += 1;
        void (receipt.creditCompleted ?? receipt.completed).then(release, release);
      }
    }
    return receipt !== previous && receipt?.presentation === 'ready';
  };
}

/** Select native display effects for a Three camera in Standard output order. */
export function setThreeOutputEffects(
  renderer: WebGPURenderer,
  camera: Camera,
  options: ThreeOutputEffectsOptions | null,
): void {
  renderer[configureOutputEffects](camera, options);
}

/** Replace the bounded native uniform media owned by this Three scene. */
export function setThreeVolumetricFog(
  renderer: WebGPURenderer,
  scene: Scene,
  options: readonly ThreeVolumetricFogOptions[],
): void {
  renderer[configureVolumetricFog](scene, options);
}

const ALLOWED_RENDERER_PARAMS = new Set([
  'canvas',
  'antialias',
  'alpha',
  'depth',
  'stencil',
  'reversedDepthBuffer',
  'logarithmicDepthBuffer',
  'samples',
  'outputBufferType',
  'forgeax',
  'powerPreference',
  'forceWebGL',
  'requiredLimits',
  'trackTimestamp',
]);

function notReady(subject: string, hint: string): ThreeCompatibilityError {
  return new ThreeCompatibilityError('renderer-not-ready', subject, hint);
}

type SyncableCamera = Camera & {
  readonly isPerspectiveCamera?: boolean;
  readonly isOrthographicCamera?: boolean;
  readonly isArrayCamera?: boolean;
  readonly near?: number;
  readonly far?: number;
  readonly cameras?: readonly Camera[];
  updateProjectionMatrix?: () => void;
};

function isCopiedWebGLPerspectiveDepthRow(
  near: number,
  far: number,
  invDepth: number,
  m10: number,
  m11: number,
  m14: number,
  m15: number,
): boolean {
  if (near <= 0 || Math.abs(m11 + 1) > 1e-6 || Math.abs(m15) > 1e-6) return false;
  const gl10 = -(far + near) * invDepth;
  const gl14 = -(2 * far * near) * invDepth;
  return (
    Math.abs(m14 - gl14) <= 1e-4 * Math.abs(gl14) &&
    Math.abs(m10 - gl10) <= 1e-4 * (1 + Math.abs(gl10))
  );
}

function isCopiedWebGLOrthoDepthRow(
  near: number,
  far: number,
  invDepth: number,
  m10: number,
  m11: number,
  m14: number,
  m15: number,
): boolean {
  if (Math.abs(m11) > 1e-6 || Math.abs(m15 - 1) > 1e-6) return false;
  const gl10 = -2 * invDepth;
  const gl14 = -(far + near) * invDepth;
  return (
    Math.abs(m10 - gl10) <= 1e-4 * Math.abs(gl10) &&
    Math.abs(m14 - gl14) <= 1e-4 * (1 + Math.abs(gl14))
  );
}

/**
 * Remaps a standard WebGL `[-1, 1]` NDC-Z projection matrix in place to WebGPU `[0, 1]`
 * when a camera already tagged with `WebGPUCoordinateSystem` had its `projectionMatrix`
 * overwritten from an unrendered WebGL camera (e.g. `artCam.projectionMatrix.copy(gameCam.projectionMatrix)`).
 * Strictly validates both Z-row entries (`m[10]`, `m[14]`) and excludes oblique/custom projections
 * so valid WebGPU, reversed-Z, infinite-far, and Reflector oblique matrices are never modified.
 */
function remapCopiedWebGLProjectionToWebGPU(camera: SyncableCamera): void {
  const near = camera.near;
  const far = camera.far;
  if (
    typeof near !== 'number' ||
    typeof far !== 'number' ||
    !Number.isFinite(near) ||
    !Number.isFinite(far) ||
    far <= near
  ) {
    return;
  }
  const m = camera.projectionMatrix.elements;
  const m2 = m[2] as number;
  const m3 = m[3] as number;
  const m6 = m[6] as number;
  const m7 = m[7] as number;
  if (Math.abs(m2) > 1e-6 || Math.abs(m6) > 1e-6 || Math.abs(m3) > 1e-6 || Math.abs(m7) > 1e-6) {
    return;
  }
  const m10 = m[10] as number;
  const m11 = m[11] as number;
  const m14 = m[14] as number;
  const m15 = m[15] as number;
  const invDepth = 1 / (far - near);
  const isWebGLDepthRow =
    camera.isPerspectiveCamera === true
      ? isCopiedWebGLPerspectiveDepthRow(near, far, invDepth, m10, m11, m14, m15)
      : camera.isOrthographicCamera === true
        ? isCopiedWebGLOrthoDepthRow(near, far, invDepth, m10, m11, m14, m15)
        : false;
  if (!isWebGLDepthRow) return;
  m[2] = 0.5 * (m2 + m3);
  m[6] = 0.5 * (m6 + m7);
  m[10] = 0.5 * (m10 + m11);
  m[14] = 0.5 * (m14 + m15);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

function syncCameraProjectionForCoordinateSystem(
  camera: SyncableCamera,
  coord: CoordinateSystem,
): void {
  if (camera.coordinateSystem !== coord) {
    camera.coordinateSystem = coord;
    if (typeof camera.updateProjectionMatrix === 'function') {
      camera.updateProjectionMatrix();
    }
  } else if (coord === WebGPUCoordinateSystem) {
    remapCopiedWebGLProjectionToWebGPU(camera);
  }
  if (camera.isArrayCamera === true && camera.cameras !== undefined) {
    for (const sub of camera.cameras) {
      syncCameraProjectionForCoordinateSystem(sub as SyncableCamera, coord);
    }
  }
}

function resolveRendererDomElement(
  parameters: WebGPURendererParameters,
): HTMLCanvasElement | OffscreenCanvas {
  if (parameters.canvas !== undefined) return parameters.canvas;
  const directHeadless =
    parameters.forgeax?.kernel !== undefined || parameters.forgeax?.headless === true;
  if (directHeadless) return { width: 300, height: 150 } as unknown as OffscreenCanvas;
  if (typeof document === 'undefined') {
    unsupported('WebGPURenderer requires canvas outside a browser').unwrap();
  }
  return document.createElement('canvas');
}

function isAndroidHost(): boolean {
  const nav = (
    globalThis as {
      navigator?: {
        userAgent?: string;
        userAgentData?: { platform?: string };
      };
    }
  ).navigator;
  if (typeof nav?.userAgentData?.platform === 'string') {
    if (nav.userAgentData.platform.toLowerCase() === 'android') return true;
  }
  return typeof nav?.userAgent === 'string' && /\bandroid\b/i.test(nav.userAgent);
}

function resolveNativeGraphicsApi(backendName: string | undefined): string | undefined {
  if (backendName === undefined || backendName.length === 0) return undefined;
  switch (backendName) {
    case 'Vulkan':
      return 'Vulkan';
    case 'Metal':
      return 'Metal';
    case 'Dx12':
      return 'DX12';
    case 'Gl':
      return isAndroidHost() ? 'OpenGL ES' : 'OpenGL';
    case 'BrowserWebGpu':
      return 'WebGPU';
    default:
      return backendName;
  }
}

function mergeDirectOutputEffects(
  camFx: ThreeOutputEffects | undefined,
  postFx: KernelStandardOutputEffectsInput | undefined,
  elapsedSeconds: number,
): KernelStandardOutputEffectsInput | undefined {
  if (camFx === undefined && postFx === undefined) return undefined;
  const lens = camFx?.lens;
  const vCol = lens?.vignetteColor;
  const vignetteColor: readonly [number, number, number] | undefined =
    postFx?.vignetteColor ??
    (vCol !== undefined ? [vCol[0] ?? 0, vCol[1] ?? 0, vCol[2] ?? 0] : undefined);
  return {
    ...(camFx?.temperature !== undefined ? { temperature: camFx.temperature } : {}),
    ...(camFx?.tint !== undefined ? { tint: camFx.tint } : {}),
    ...(lens !== undefined
      ? {
          vignetteIntensity: lens.vignetteIntensity,
          vignetteRadius: lens.vignetteRadius,
          vignetteSoftness: lens.vignetteSoftness,
          grainIntensity: lens.grainIntensity,
          grainSize: lens.grainSize,
        }
      : {}),
    ...postFx,
    ...(vignetteColor === undefined ? {} : { vignetteColor }),
    elapsedSeconds: postFx?.elapsedSeconds ?? elapsedSeconds,
  };
}

/** Three.js r187 `WebGPURenderer` facade running directly on ForgeAX `RenderKernel`. */
export class WebGPURenderer {
  private outputEffects?: WeakMap<Camera, ThreeOutputEffects>;
  private directVolumetricFog?: WeakMap<Scene, readonly ThreeVolumetricFogOptions[]>;
  private inDirectReflectorPass = false;
  private activeDirectReflectorScene: Object3D | null = null;
  private activeDirectReflectorBounces = false;
  private pendingPlanarCaptures: DirectPlanarCaptureSpec[] = [];

  [configureOutputEffects](camera: Camera, options: ThreeOutputEffectsOptions | null): void {
    const next = options === null ? undefined : resolveThreeOutputEffects(options);
    if (next === undefined) this.outputEffects?.delete(camera);
    else {
      this.outputEffects ??= new WeakMap();
      this.outputEffects.set(camera, next);
    }
  }

  [configureVolumetricFog](scene: Scene, options: readonly ThreeVolumetricFogOptions[]): void {
    const copied = copyAndValidateThreeVolumetricFog(options);
    if (copied.length === 0) this.directVolumetricFog?.delete(scene);
    else {
      this.directVolumetricFog ??= new WeakMap();
      this.directVolumetricFog.set(scene, copied);
    }
  }

  readonly domElement: HTMLCanvasElement | OffscreenCanvas;
  onDeviceLost: RendererCallbacks['onDeviceLost'] = (info) => {
    console.error(`THREE.WebGPURenderer: ${info.message}`, info);
  };
  onError: RendererCallbacks['onError'] = (info) => {
    console.error(`THREE.WebGPURenderer: Uncaptured ${info.api} ${info.type}: ${info.message}`);
  };
  autoClear = true;
  autoClearColor = true;
  autoClearDepth = true;
  autoClearStencil = true;
  sortObjects = true;
  transparent = true;
  opaque = true;
  readonly shadowMap: {
    enabled: boolean;
    autoUpdate: boolean;
    needsUpdate: boolean;
    transmitted: boolean;
    type: ShadowMapType;
  } = {
    enabled: false,
    autoUpdate: true,
    needsUpdate: false,
    transmitted: false,
    type: PCFShadowMap,
  };
  readonly coordinateSystem: CoordinateSystem = WebGPUCoordinateSystem;
  readonly isWebGPURenderer = true;
  readonly isRenderer = true;
  readonly depth: boolean;
  readonly stencil: boolean;
  readonly reversedDepthBuffer: boolean;
  readonly logarithmicDepthBuffer = false;
  readonly alpha: boolean;
  private sampleCount = 0;
  private renderTarget: RenderTarget | null = null;
  private activeMRT: Parameters<
    import('three/src/renderers/common/Renderer.js').default['setMRT']
  >[0] = null;
  private activeRenderObjectFunction: Parameters<
    import('three/src/renderers/common/Renderer.js').default['setRenderObjectFunction']
  >[0] = null;
  private asyncTargetOperation = false;
  private readonly capturedCubeTargets = new WeakSet<Texture>();
  private pendingEnvironmentOps = 0;
  private environmentOperations: Promise<void> = Promise.resolve();
  private readonly waitingEnvironmentOps: {
    readonly operation: () => Promise<void>;
    readonly attempts: number;
  }[] = [];
  private environmentFailure: unknown;
  private activeCubeFace = 0;
  private activeMipmapLevel = 0;
  private readonly outputType: typeof HalfFloatType | typeof UnsignedByteType;
  toneMapping: ToneMapping = NoToneMapping;
  toneMappingExposure = 1;
  outputColorSpace: string = SRGBColorSpace;
  readonly executionMode: ThreeExecutionMode = 'direct-kernel';
  readonly androidBackendPolicy: AndroidBackendPolicy;
  /** Lightweight backend descriptor for r187 `three/webgpu` callers inspecting `renderer.backend`. */
  readonly backend: {
    readonly isWebGPUBackend: boolean;
    readonly isWebGLBackend: boolean;
    readonly isForgeaxDirectBackend: boolean;
    readonly graphicsApi: string;
    readonly device?:
      | {
          readonly limits: { readonly maxTextureArrayLayers: number };
          readonly queue: { onSubmittedWorkDone(): Promise<void> };
        }
      | undefined;
    has(): boolean;
    get(): undefined;
    updateBinding(): void;
  };
  private backendIsWebGPU = true;
  private backendGraphicsApi: string | undefined;
  private recorder: RecorderAttachment | undefined;
  private readonly initializing: Promise<void>;
  private directHost: ThreeDirectKernelHost | undefined;
  private readonly prepareDisplayFrame: (() => void) | undefined;
  private preparingDisplayFrame = false;
  private disposed = false;
  private disposing: Promise<void> | undefined;
  private captureAbort: AbortController | undefined;
  private canvasTarget: CanvasTarget;
  private readonly canvasSize = new Vector2();
  private readonly canvasRectangle = new Vector4();
  private readonly clearColorValue = new Color(0);
  private clearAlpha = 1;
  private loop: ((time: number) => void) | null = null;
  private animationRequest: number | undefined;
  private directReceipt: FrameReceipt | undefined;

  readonly info = {
    autoReset: true,
    frame: 0,
    calls: 0,
    render: { frame: 0, calls: 0, frameCalls: 0, drawCalls: 0, triangles: 0, points: 0, lines: 0 },
    compute: { calls: 0, frameCalls: 0 },
    memory: {
      geometries: 0,
      textures: 0,
      programs: 0,
      renderTargets: 0,
      total: 0,
    },
    programs: [] as unknown[],
    reset(): void {
      // Per Three.js WebGPURenderer Info.js, reset() clears per-frame counters only;
      // monotonic lifetime counters (`calls`, `render.calls`, `compute.calls`) persist.
      this.render.frameCalls = 0;
      this.render.drawCalls = 0;
      this.render.triangles = 0;
      this.render.points = 0;
      this.render.lines = 0;
      this.compute.frameCalls = 0;
    },
  };

  protected recordRenderCallInfo(): void {
    if (this.info.autoReset) this.info.reset();
    this.info.frame += 1;
    this.info.calls += 1;
    this.info.render.frame += 1;
    this.info.render.calls += 1;
    this.info.render.frameCalls += 1;
    const counts = this.directRenderCounts();
    if (counts !== undefined) {
      this.info.render.drawCalls += counts.calls;
      this.info.render.triangles += counts.triangles;
    }
  }

  private validateConstructorParameters(parameters: WebGPURendererParameters): void {
    for (const key of Object.keys(parameters)) {
      if (
        !ALLOWED_RENDERER_PARAMS.has(key) &&
        parameters[key as keyof WebGPURendererParameters] !== undefined
      ) {
        unsupported(`WebGPURenderer parameter ${key}`).unwrap();
      }
    }
    if (parameters.logarithmicDepthBuffer) {
      unsupported('logarithmicDepthBuffer requires native logarithmic depth writers').unwrap();
    }
  }

  constructor(parameters: WebGPURendererParameters = {}) {
    this.validateConstructorParameters(parameters);
    this.prepareDisplayFrame = parameters.forgeax?.prepareDisplayFrame;
    this.alpha = parameters.alpha ?? true;
    this.clearAlpha = this.alpha ? 0 : 1;
    this.depth = parameters.depth ?? true;
    this.stencil = parameters.stencil ?? false;
    this.reversedDepthBuffer = parameters.reversedDepthBuffer ?? false;
    this.samples = parameters.samples || (parameters.antialias ? 4 : 0);
    if (![0, 1, 4].includes(this.samples)) {
      unsupported('WebGPURenderer samples outside 0/1/4').unwrap();
    }
    const output = parameters.outputBufferType ?? HalfFloatType;
    if (output !== HalfFloatType && output !== UnsignedByteType) {
      unsupported('WebGPURenderer outputBufferType').unwrap();
    }
    this.outputType = output as typeof HalfFloatType | typeof UnsignedByteType;
    this.androidBackendPolicy =
      parameters.forgeax?.androidBackendPolicy ??
      parameters.forgeax?.renderer?.androidBackendPolicy ??
      'permissive';
    const owner = this;
    Object.defineProperties(this.info.memory, {
      geometries: {
        enumerable: true,
        get: () => owner.directHost?.memoryStats().geometries ?? 0,
      },
      textures: {
        enumerable: true,
        get: () => owner.directHost?.memoryStats().textures ?? 0,
      },
      programs: {
        enumerable: true,
        get: () => owner.directHost?.memoryStats().programs ?? 0,
      },
      renderTargets: {
        enumerable: true,
        get: () => owner.directHost?.memoryStats().renderTargets ?? 0,
      },
      total: {
        enumerable: true,
        get: () => owner.directHost?.memoryStats().total ?? 0,
      },
    });
    this.backend = {
      get isWebGPUBackend(): boolean {
        return owner.backendIsWebGPU;
      },
      get isWebGLBackend(): boolean {
        return !owner.backendIsWebGPU;
      },
      get graphicsApi(): string {
        return owner.backendGraphicsApi ?? (owner.backendIsWebGPU ? 'WebGPU' : 'WebGL 2');
      },
      get device():
        | {
            readonly limits: { readonly maxTextureArrayLayers: number };
            readonly queue: { onSubmittedWorkDone(): Promise<void> };
          }
        | undefined {
        const limits = owner.directHost?.gpuDeviceLimits;
        if (limits === undefined) return undefined;
        return {
          limits,
          queue: {
            onSubmittedWorkDone: () => Promise.resolve(),
          },
        };
      },
      isForgeaxDirectBackend: true,
      has: () => false,
      get: () => undefined,
      updateBinding: () => undefined,
    };
    this.domElement = resolveRendererDomElement(parameters);
    this.canvasTarget = new CanvasTarget(this.domElement);
    const format = output === HalfFloatType ? 'rgba16float' : 'rgba8unorm';
    this.initializing = this.initializeDirectKernel(parameters.forgeax, parameters.canvas, format);
    void this.initializing.catch(() => undefined);
  }

  private async resolveDirectBackendForInit(
    options: WebGPURendererParameters['forgeax'],
    forceWgpuFallback = false,
  ): Promise<{
    readonly rhi: RecordableBackend['rhi'];
    readonly kind: 'injected' | 'webgpu' | 'wgpu-webgl2';
  }> {
    let rawPack: RecordableBackend;
    let kind: 'injected' | 'webgpu' | 'wgpu-webgl2';
    if (!forceWgpuFallback && options?.backend !== undefined) {
      rawPack = options.backend;
      kind = 'injected';
    } else if (
      forceWgpuFallback ||
      isAndroidHost() ||
      (options?.renderer?.renderBackend ?? 'auto') !== 'auto'
    ) {
      const { loadBackendPack } = await import(
        '@forgeax/engine-runtime/internal/backend-selection'
      );
      const selection = await loadBackendPack(
        {
          ...(options?.renderer?.renderBackend === undefined
            ? {}
            : { renderBackend: options.renderer.renderBackend }),
          androidBackendPolicy: this.androidBackendPolicy,
        },
        forceWgpuFallback ? 'wgpu-webgl2' : undefined,
      );
      if (!selection.ok) throw selection.error;
      rawPack = selection.value as unknown as RecordableBackend;
      kind = selection.kind;
      this.backendIsWebGPU = kind !== 'wgpu-webgl2';
      this.backendGraphicsApi = kind === 'wgpu-webgl2' ? 'WebGL 2' : 'WebGPU';
    } else {
      rawPack = webgpu;
      kind = 'webgpu';
      this.backendIsWebGPU = true;
      this.backendGraphicsApi = 'WebGPU';
    }
    if (options?.rhiDebug !== false) {
      const { attachRecorder } = await import('@forgeax/engine-rhi-debug');
      const attached = attachRecorder(rawPack).unwrap();
      if (this.recorder !== undefined) {
        await this.recorder.dispose();
      }
      this.recorder = attached;
      return { rhi: attached.backend.rhi, kind };
    }
    return { rhi: rawPack.rhi, kind };
  }

  private async initializeDirectKernel(
    options: WebGPURendererParameters['forgeax'],
    explicitCanvas: HTMLCanvasElement | OffscreenCanvas | undefined,
    format: 'rgba16float' | 'rgba8unorm',
  ): Promise<void> {
    let selectedKind: 'injected' | 'webgpu' | 'wgpu-webgl2' = 'webgpu';
    let directRhi: RecordableBackend['rhi'] | undefined;
    if (options?.kernel === undefined && options?.createCanvasTarget === undefined) {
      const resolved = await this.resolveDirectBackendForInit(options);
      selectedKind = resolved.kind;
      directRhi = resolved.rhi;
    }
    const makeHost = () =>
      new ThreeDirectKernelHost({
        kernel: options?.kernel,
        rhi: directRhi,
        recorder: this.recorder,
        canvas: explicitCanvas,
        presentCanvas: options?.presentCanvas,
        createCanvasTarget: options?.createCanvasTarget,
        alpha: this.alpha,
        headless: options?.headless ?? explicitCanvas === undefined,
        flipYRenderTargetBaseColor: this.coordinateSystem !== WebGPUCoordinateSystem,
        outputFormat: options?.outputFormat ?? (format === 'rgba16float' ? 'rgba8unorm' : format),
        shadowMapSize: options?.shadowMapSize,
        features: options?.kernelFeatures,
        onDeviceLost: (info) =>
          this.onDeviceLost(info as Parameters<RendererCallbacks['onDeviceLost']>[0]),
        onError: (info) => this.onError(info as Parameters<RendererCallbacks['onError']>[0]),
      });
    let host = makeHost();
    try {
      await host.init();
    } catch (error) {
      host.dispose();
      const canFallback =
        options?.kernel === undefined &&
        options?.createCanvasTarget === undefined &&
        options?.backend === undefined &&
        selectedKind === 'webgpu' &&
        (options?.renderer?.renderBackend ?? 'auto') === 'auto' &&
        isAndroidHost();
      if (!canFallback) {
        if (this.recorder !== undefined) {
          (await this.recorder.dispose()).unwrap();
        }
        throw error;
      }
      const fallback = await this.resolveDirectBackendForInit(options, true);
      directRhi = fallback.rhi;
      host = makeHost();
      try {
        await host.init();
      } catch (fallbackError) {
        host.dispose();
        if (this.recorder !== undefined) {
          (await this.recorder.dispose()).unwrap();
        }
        throw fallbackError;
      }
    }
    if (this.disposed) {
      host.dispose();
      return;
    }
    if (host.nativeBackendName !== undefined) {
      this.backendIsWebGPU = host.nativeBackendName !== 'Gl';
      this.backendGraphicsApi = resolveNativeGraphicsApi(host.nativeBackendName);
    }
    this.directHost = host;
  }

  async init(): Promise<this> {
    this.assertAlive();
    await this.initializing;
    this.readyDirect();
    return this;
  }

  async [THREE_HOST_ADAPTER_INFO](): Promise<ThreeGpuAdapterInfo> {
    if (this.disposed) return formatRhiAdapterInfo(undefined, undefined);
    try {
      await this.initializing;
    } catch {
      return formatRhiAdapterInfo(undefined, undefined);
    }
    return formatRhiAdapterInfo(this.directHost?.gpuBackendKind, this.directHost?.gpuAdapterInfo);
  }

  get samples(): number {
    return this.sampleCount;
  }
  set samples(value: number) {
    this.assertNotCapturing();
    if (![0, 1, 4].includes(value)) unsupported('WebGPURenderer samples outside 0/1/4').unwrap();
    this.sampleCount = value;
  }
  get initialized(): boolean {
    return !this.disposed && (this.directHost?.isReady ?? false);
  }
  hasInitialized(): boolean {
    return this.initialized;
  }
  getOutputBufferType(): typeof HalfFloatType | typeof UnsignedByteType {
    return this.outputType;
  }
  getColorBufferType(): typeof HalfFloatType | typeof UnsignedByteType {
    return this.getOutputBufferType();
  }
  get currentToneMapping(): ToneMapping {
    return this.renderTarget === null ? this.toneMapping : NoToneMapping;
  }
  get currentColorSpace(): string {
    return (
      this.renderTarget?.texture.colorSpace ||
      (this.renderTarget === null ? this.outputColorSpace : 'srgb-linear')
    );
  }
  get isOutputTarget(): boolean {
    return this.renderTarget === null;
  }
  get needsFrameBufferTarget(): boolean {
    return true;
  }
  get currentSamples(): number {
    return this.renderTarget?.samples ?? this.samples;
  }
  getActiveCubeFace(): number {
    return this.activeCubeFace;
  }
  getActiveMipmapLevel(): number {
    return this.activeMipmapLevel;
  }

  getCanvasTarget(): CanvasTarget {
    return this.canvasTarget;
  }

  setCanvasTarget(target: CanvasTarget): void {
    this.assertNotCapturing();
    this.validateCanvasTarget(target);
    this.applyCanvasExtent(target);
    this.canvasTarget = target;
  }

  private validateCanvasTarget(target: CanvasTarget): void {
    if (target.domElement !== this.domElement) {
      unsupported(
        'CanvasTarget switching to another canvas requires native surface rebinding',
      ).unwrap();
    }
    const size = target.getSize(this.canvasSize);
    const ratio = target.getPixelRatio();
    if (
      !Number.isFinite(size.x) ||
      !Number.isFinite(size.y) ||
      !Number.isFinite(ratio) ||
      size.x <= 0 ||
      size.y <= 0 ||
      ratio <= 0
    ) {
      invalid('CanvasTarget size/pixelRatio').unwrap();
    }
    this.validateCanvasViewport(target, size.x, size.y);
    if (
      target.getScissorTest() &&
      !this.withinCanvas(target.getScissor(this.canvasRectangle), target)
    ) {
      invalid('Renderer scissor: a positive rectangle within the canvas').unwrap();
    }
  }

  private withinCanvas(rectangle: Vector4, target = this.canvasTarget): boolean {
    const size = target.getSize(this.canvasSize);
    return (
      rectangle.toArray().every(Number.isFinite) &&
      rectangle.x >= 0 &&
      rectangle.y >= 0 &&
      rectangle.z > 0 &&
      rectangle.w > 0 &&
      rectangle.x + rectangle.z <= size.x &&
      rectangle.y + rectangle.w <= size.y
    );
  }

  private validateCanvasViewport(target: CanvasTarget, width: number, height: number): void {
    const viewport = (
      target as CanvasTarget & {
        _viewport: Vector4 & { minDepth?: number; maxDepth?: number };
      }
    )._viewport;
    if ((viewport.minDepth ?? 0) !== 0 || (viewport.maxDepth ?? 1) !== 1) {
      unsupported('Viewport depth ranges require native per-draw depth state').unwrap();
    }
    if (!this.withinCanvas(viewport, target) || width <= 0 || height <= 0) {
      invalid('Renderer viewport: a positive rectangle within the canvas').unwrap();
    }
  }

  private applyCanvasExtent(target: CanvasTarget): void {
    const size = target.getDrawingBufferSize(this.canvasSize);
    if (this.domElement.width !== size.x) this.domElement.width = size.x;
    if (this.domElement.height !== size.y) this.domElement.height = size.y;
  }

  setSize(width: number, height: number, updateStyle = true): void {
    this.assertNotCapturing();
    if (![width, height].every((dimension) => Number.isFinite(dimension) && dimension > 0)) {
      invalid('Renderer.setSize').unwrap();
    }
    this.canvasTarget.setSize(width, height, updateStyle && 'style' in this.domElement);
  }

  getViewport(target: Vector4): Vector4 {
    return this.canvasTarget.getViewport(target);
  }
  setViewport(
    x: number | Vector4,
    y?: number,
    width?: number,
    height?: number,
    minDepth = 0,
    maxDepth = 1,
  ): void {
    this.assertNotCapturing();
    const rectangle = typeof x === 'number' ? new Vector4(x, y, width, height) : x;
    if (minDepth !== 0 || maxDepth !== 1) {
      unsupported('Viewport depth ranges require native per-draw depth state').unwrap();
    }
    this.canvasTarget.setViewport(rectangle);
  }
  getScissor(target: Vector4): Vector4 {
    return this.canvasTarget.getScissor(target);
  }
  setScissor(x: number | Vector4, y?: number, width?: number, height?: number): void {
    this.assertNotCapturing();
    const rectangle = typeof x === 'number' ? new Vector4(x, y, width, height) : x;
    if (!rectangle.toArray().every(Number.isFinite)) invalid('Renderer.setScissor').unwrap();
    this.canvasTarget.setScissor(rectangle);
  }
  getScissorTest(): boolean {
    return this.canvasTarget.getScissorTest();
  }
  setScissorTest(enabled: boolean): void {
    this.assertNotCapturing();
    this.canvasTarget.setScissorTest(enabled);
  }

  getSize(target: Vector2): Vector2 {
    return this.canvasTarget.getSize(target);
  }
  getDrawingBufferSize(target: Vector2): Vector2 {
    return this.canvasTarget.getDrawingBufferSize(target);
  }
  setDrawingBufferSize(width: number, height: number, pixelRatio: number): void {
    this.assertNotCapturing();
    if (![width, height, pixelRatio].every((value) => Number.isFinite(value) && value > 0)) {
      invalid('Renderer.setDrawingBufferSize').unwrap();
    }
    this.canvasTarget.setDrawingBufferSize(width, height, pixelRatio);
  }
  getPixelRatio(): number {
    return this.canvasTarget.getPixelRatio();
  }
  setPixelRatio(ratio = 1): void {
    this.assertNotCapturing();
    if (!Number.isFinite(ratio) || ratio <= 0) invalid('Renderer.setPixelRatio').unwrap();
    this.canvasTarget.setPixelRatio(ratio);
  }
  setClearColor(color: ColorRepresentation, alpha = 1): void {
    this.assertAlive();
    this.clearColorValue.set(color);
    this.setClearAlpha(alpha);
  }
  getClearColor(target: Color4): Color4;
  getClearColor<T extends Color>(target: T): T;
  getClearColor(target: Color): Color;
  getClearColor<T extends Color>(target: T): T {
    target.copy(this.clearColorValue);
    if ('a' in target) target.a = this.clearAlpha;
    return target;
  }
  setClearAlpha(alpha: number): void {
    this.assertAlive();
    if (!Number.isFinite(alpha) || alpha < 0 || alpha > 1) {
      invalid('Renderer.setClearAlpha').unwrap();
    }
    this.clearAlpha = alpha;
  }
  getClearAlpha(): number {
    return this.clearAlpha;
  }

  getClearDepth(): number {
    return this.reversedDepthBuffer ? 0 : 1;
  }
  setClearDepth(depth: number): void {
    this.assertAlive();
    if (depth !== 1) {
      unsupported('Custom depth clears require native attachment clear values').unwrap();
    }
  }
  getClearStencil(): number {
    return 0;
  }
  setClearStencil(stencil: number): void {
    this.assertAlive();
    if (stencil !== 0) {
      unsupported('Custom stencil clears require native attachment clear values').unwrap();
    }
  }
  clearColor(): void {
    this.clear(true, false, false);
  }
  clearDepth(): void {
    this.clear(false, true, false);
  }
  clearStencil(): void {
    this.clear(false, false, true);
  }
  async clearColorAsync(): Promise<void> {
    await this.init();
    this.clearColor();
  }
  async clearDepthAsync(): Promise<void> {
    await this.init();
    this.clearDepth();
  }
  async clearStencilAsync(): Promise<void> {
    await this.init();
    this.clearStencil();
  }

  clear(color = true, depth = true, stencil = true): void {
    this.clearSelected(color, depth, stencil);
  }

  private ensureDisplayCanvas(): void {
    if (this.renderTarget !== null) return;
    this.validateCanvasTarget(this.canvasTarget);
    this.applyCanvasExtent(this.canvasTarget);
  }

  private async beginAsyncTargetOperation(): Promise<void> {
    await this.init();
    this.assertNotCapturing();
    if (this.asyncTargetOperation) invalid('Concurrent target operations').unwrap();
  }

  private clearSelected(color: boolean, depth: boolean, stencil: boolean, immediate = false): void {
    this.assertNotCapturing();
    if (this.environmentFailure !== undefined) throw this.environmentFailure;
    if (this.pendingEnvironmentOps > 0 && !immediate) return;
    if (this.asyncTargetOperation) {
      invalid('Await the active target operation before clearing').unwrap();
    }
    this.ensureDisplayCanvas();
    if (!(color || (this.depth && depth) || (this.stencil && stencil))) return;
    const host = this.readyDirect();
    const size = this.canvasTarget.getDrawingBufferSize(this.canvasSize);
    host.clear({
      width: size.x,
      height: size.y,
      clearColor: this.clearColorValue,
      clearAlpha: this.clearAlpha,
      color,
      depth,
      stencil,
      renderTarget: this.renderTarget,
    });
  }

  async clearAsync(color = true, depth = true, stencil = true): Promise<void> {
    await this.init();
    this.clearSelected(color, depth, stencil, true);
  }

  render(scene: Object3D, camera: Camera): void {
    if (this.environmentFailure !== undefined) throw this.environmentFailure;
    if (this.pendingEnvironmentOps > 0) return;
    this.renderScene(scene, camera);
    this.flushWaitingEnvironmentOps();
  }

  [getDirectCompatibilityLedger](): DirectCompatibilityLedger | undefined {
    return this.directHost?.compatibilityLedger;
  }

  /** Clears accumulated direct-kernel compatibility diagnostic buckets. */
  clearCompatibilityDiagnostics(): void {
    this.directHost?.clearCompatibilityDiagnostics();
  }

  [disposeThreePostProcessing](plan: DirectTslPostGraphPlan): void {
    this.directHost?.evictTslPostPlan(plan);
  }

  [renderThreePostProcessing](scene: Object3D, camera: Camera, post: ThreePostProcessing): void {
    if (this.environmentFailure !== undefined) throw this.environmentFailure;
    if (this.pendingEnvironmentOps > 0) return;
    if (this.renderTarget !== null) {
      unsupported('EffectComposer requires the renderer display target').unwrap();
    }
    this.renderScene(scene, camera, post);
    this.flushWaitingEnvironmentOps();
  }

  private renderScene(scene: Object3D, camera: Camera, post?: ThreePostProcessing): void {
    this.assertNotCapturing();
    if (this.asyncTargetOperation) {
      invalid('Await the active target operation before rendering').unwrap();
    }
    this.renderDirectScene(scene, camera, post);
  }

  private resolveRenderTargetViewRectangles(rt: RenderTarget): {
    readonly viewport?: readonly [number, number, number, number] | undefined;
    readonly scissor?: readonly [number, number, number, number] | undefined;
  } {
    const w = Math.max(1, Math.floor(rt.width));
    const h = Math.max(1, Math.floor(rt.height));
    const vp = rt.viewport;
    const sc = rt.scissor;
    const fullVp = vp.x === 0 && vp.y === 0 && vp.z === w && vp.w === h;
    const fullSc = sc.x === 0 && sc.y === 0 && sc.z === w && sc.w === h;
    return {
      ...(fullVp ? {} : { viewport: [vp.x, h - vp.y - vp.w, vp.z, vp.w] as const }),
      ...(rt.scissorTest && !fullSc
        ? { scissor: [sc.x, h - sc.y - sc.w, sc.z, sc.w] as const }
        : {}),
    };
  }

  private resolveCanvasScissorRectangle(
    width: number,
    height: number,
    ratio: number,
    cssSize: Vector2,
    vp: Vector4,
  ): readonly [number, number, number, number] | undefined {
    if (!this.canvasTarget.getScissorTest()) return undefined;
    const sc = this.canvasTarget.getScissor(new Vector4());
    if (sc.x < vp.x || sc.y < vp.y || sc.x + sc.z > vp.x + vp.z || sc.y + sc.w > vp.y + vp.w) {
      unsupported('Clearing with a scissor box outside the viewport is unsupported').unwrap();
    }
    const fullSc = sc.x === 0 && sc.y === 0 && sc.z === cssSize.x && sc.w === cssSize.y;
    if (fullSc) return undefined;
    return [
      Math.max(0, Math.round(sc.x * ratio)),
      Math.max(0, Math.round((cssSize.y - sc.y - sc.w) * ratio)),
      Math.max(1, Math.min(width, Math.round(sc.z * ratio))),
      Math.max(1, Math.min(height, Math.round(sc.w * ratio))),
    ];
  }

  private resolveDirectViewRectangles(
    width: number,
    height: number,
  ): {
    readonly viewport?: readonly [number, number, number, number] | undefined;
    readonly scissor?: readonly [number, number, number, number] | undefined;
  } {
    if (this.renderTarget !== null) {
      return this.resolveRenderTargetViewRectangles(this.renderTarget);
    }
    const ratio = this.canvasTarget.getPixelRatio();
    const cssSize = this.canvasTarget.getSize(this.canvasSize);
    const vp = this.canvasTarget.getViewport(this.canvasRectangle);
    const fullVp = vp.x === 0 && vp.y === 0 && vp.z === cssSize.x && vp.w === cssSize.y;
    const viewport: readonly [number, number, number, number] | undefined = fullVp
      ? undefined
      : [
          Math.round(vp.x * ratio),
          Math.round((cssSize.y - vp.y - vp.w) * ratio),
          Math.max(1, Math.round(vp.z * ratio)),
          Math.max(1, Math.round(vp.w * ratio)),
        ];
    const scissor = this.resolveCanvasScissorRectangle(width, height, ratio, cssSize, vp);
    return { viewport, scissor };
  }

  private resolveDirectClippingPlane(): readonly [number, number, number, number] | undefined {
    const planes = (
      this as unknown as {
        readonly clippingPlanes?: readonly {
          readonly normal: { readonly x: number; readonly y: number; readonly z: number };
          readonly constant: number;
        }[];
      }
    ).clippingPlanes;
    const first = planes?.[0];
    return first === undefined
      ? undefined
      : [first.normal.x, first.normal.y, first.normal.z, first.constant];
  }

  private updateDirectReflectors(
    host: ThreeDirectKernelHost,
    scene: Object3D,
    camera: Camera,
  ): readonly DirectPlanarCaptureSpec[] | undefined {
    if (this.renderTarget !== null || this.inDirectReflectorPass) return undefined;
    const reflectors = host.resolveSceneReflectors(scene);
    if (reflectors.size === 0) return undefined;
    this.syncCameraCoordinateSystem(camera);
    if (camera.parent === null) camera.updateMatrixWorld();
    this.pendingPlanarCaptures = [];
    this.inDirectReflectorPass = true;
    this.activeDirectReflectorScene = scene;
    this.activeDirectReflectorBounces = false;
    try {
      for (const [reflectorBase, material] of reflectors) {
        this.activeDirectReflectorBounces =
          (reflectorBase as { readonly bounces?: boolean }).bounces === true;
        reflectorBase.target.updateWorldMatrix(true, false);
        reflectorBase.updateBefore({ scene, camera, renderer: this, material });
      }
      return this.pendingPlanarCaptures.length > 0 ? this.pendingPlanarCaptures : undefined;
    } finally {
      this.inDirectReflectorPass = false;
      this.activeDirectReflectorScene = null;
      this.activeDirectReflectorBounces = false;
      this.pendingPlanarCaptures = [];
    }
  }

  private validateDirectRenderTarget(rt: RenderTarget): void {
    const targetTextures = rt.textures.length > 0 ? rt.textures : [rt.texture];
    if (
      targetTextures.some((tex) => tex.type === FloatType) &&
      (!this.hasFeature('float32-filterable') || !this.hasFeature('float32-blendable'))
    ) {
      unsupported(
        'FloatType render targets require float32-filterable and float32-blendable',
      ).unwrap();
    }
    if (
      rt.scissorTest &&
      this.autoClear &&
      (this.autoClearColor || this.autoClearDepth || this.autoClearStencil)
    ) {
      unsupported('Clearing inside a scissor box is unsupported').unwrap();
    }
  }

  private resolveDirectSampleCount(): 1 | 4 {
    if (this.renderTarget !== null) {
      return this.renderTarget.samples > 1 ? 4 : 1;
    }
    return this.samples === 4 ? 4 : 1;
  }

  private buildDirectPostFields(post?: ThreePostProcessing) {
    if (post === undefined) return {};
    return {
      ao: post.ao && {
        enabled: true,
        radius: post.ao.radius,
        ...(post.ao.thickness === undefined ? {} : { thickness: post.ao.thickness }),
        intensity: post.ao.intensity,
        samples: post.ao.samples,
      },
      tslPostGraph: post.tslPostGraph,
      bloom: post.bloom && {
        enabled: true,
        threshold: post.bloom.threshold,
        intensity: post.bloom.intensity,
        radius: post.bloom.radius,
      },
    };
  }

  private buildDirectRenderOptions(
    host: { readonly framesSubmitted: number },
    scene: Object3D,
    camera: Camera,
    post?: ThreePostProcessing,
    planarCaptures?: readonly DirectPlanarCaptureSpec[],
  ) {
    const size = this.canvasTarget.getDrawingBufferSize(this.canvasSize);
    const width = size.x;
    const height = size.y;
    const rects = this.resolveDirectViewRectangles(width, height);
    if (this.renderTarget !== null) {
      this.validateDirectRenderTarget(this.renderTarget);
    }
    const camFx = this.outputEffects?.get(camera);
    return {
      width,
      height,
      pixelRatio: this.canvasTarget.getPixelRatio(),
      clearColor: this.clearColorValue,
      clearAlpha: this.clearAlpha,
      clearColorOp: (this.autoClear && this.autoClearColor ? 'clear' : 'load') as 'clear' | 'load',
      clearDepthOp: (this.autoClear && this.autoClearDepth ? 'clear' : 'load') as 'clear' | 'load',
      viewport: rects.viewport,
      scissor: rects.scissor,
      clippingPlane: this.resolveDirectClippingPlane(),
      toneMapping: post?.toneMapping ?? this.toneMapping,
      toneMappingExposure: post?.toneMappingExposure ?? this.toneMappingExposure,
      shadowMapEnabled: this.shadowMap.enabled,
      shadowMapAutoUpdate: this.shadowMap.autoUpdate || this.shadowMap.needsUpdate,
      shadowMapType: this.shadowMap.type,
      updateMatrices: true,
      renderTarget: this.renderTarget,
      activeCubeFace: this.activeCubeFace,
      activeMipmapLevel: this.activeMipmapLevel,
      sortObjects: this.sortObjects,
      isReflectorPass: this.inDirectReflectorPass,
      ...(planarCaptures !== undefined && planarCaptures.length > 0 ? { planarCaptures } : {}),
      transparentSort: this.transparentSort as
        | ((
            a: { id: number; z: number; renderOrder: number; groupOrder: number },
            b: { id: number; z: number; renderOrder: number; groupOrder: number },
          ) => number)
        | null,
      sampleCount: this.resolveDirectSampleCount(),
      fxaa: post?.fxaa ?? camFx?.fxaa,
      outputEffects: mergeDirectOutputEffects(
        camFx,
        post?.outputEffects,
        host.framesSubmitted * 0.016,
      ),
      volumetricFog: scene instanceof Scene ? this.directVolumetricFog?.get(scene) : undefined,
      ...this.buildDirectPostFields(post),
    };
  }

  private syncCameraCoordinateSystem(camera: Camera): void {
    const coord = this.coordinateSystem;
    syncCameraProjectionForCoordinateSystem(camera as SyncableCamera, coord);
  }

  private renderDirectScene(scene: Object3D, camera: Camera, post?: ThreePostProcessing): void {
    const host = this.readyDirect();
    this.ensureDisplayCanvas();
    this.syncCameraCoordinateSystem(camera);
    this.sceneCallback(scene, camera, 'onBeforeRender');
    this.syncCameraCoordinateSystem(camera);
    if (
      this.inDirectReflectorPass &&
      scene === this.activeDirectReflectorScene &&
      !this.activeDirectReflectorBounces &&
      this.renderTarget !== null &&
      host.canQueueSameFramePlanarCapture(this.renderTarget, this.activeMipmapLevel)
    ) {
      const cap = host.preparePlanarCapture(
        scene,
        camera,
        this.buildDirectRenderOptions(host, scene, camera, post),
        this.pendingPlanarCaptures.length,
      );
      if (cap !== undefined) {
        this.pendingPlanarCaptures.push(cap);
        this.sceneCallback(scene, camera, 'onAfterRender');
        return;
      }
    }
    if (
      this.prepareDisplayFrame !== undefined &&
      this.renderTarget === null &&
      !this.inDirectReflectorPass &&
      !this.preparingDisplayFrame
    ) {
      this.preparingDisplayFrame = true;
      try {
        this.prepareDisplayFrame();
      } finally {
        this.preparingDisplayFrame = false;
      }
    }
    const planarCaptures = this.updateDirectReflectors(host, scene, camera);
    const submitted = host.render(
      scene,
      camera,
      this.buildDirectRenderOptions(host, scene, camera, post, planarCaptures),
    );
    if (this.shadowMap.needsUpdate) this.shadowMap.needsUpdate = false;
    this.recordRenderCallInfo();
    const frameId = host.framesSubmitted;
    let completedPromise:
      | Promise<
          | { readonly ok: true; readonly value: undefined }
          | { readonly ok: false; readonly error: unknown }
        >
      | undefined;
    this.directReceipt = {
      frameId,
      deviceGeneration: 1,
      // Producer-derived: a submission still waiting on pipelines has not drawn the scene.
      presentation: submitted.receipt.status === 'ready' ? 'ready' : 'pending',
      get completed() {
        completedPromise ??= host.waitForGPU().then(
          () => ({ ok: true as const, value: undefined }),
          (error: unknown) => ({ ok: false as const, error }),
        );
        return completedPromise;
      },
    } as unknown as FrameReceipt;
    this.sceneCallback(scene, camera, 'onAfterRender');
  }

  /** Renders a scene and returns GPU readback RGBA8 pixels directly from RenderKernel. */
  async renderAndReadbackDirect(scene: Object3D, camera: Camera): Promise<KernelReadbackResult> {
    await this.init();
    const host = this.readyDirect();
    this.ensureDisplayCanvas();
    this.syncCameraCoordinateSystem(camera);
    this.sceneCallback(scene, camera, 'onBeforeRender');
    this.syncCameraCoordinateSystem(camera);
    const planarCaptures = this.updateDirectReflectors(host, scene, camera);
    const opts = this.buildDirectRenderOptions(host, scene, camera, undefined, planarCaptures);
    const res = await host.renderAndReadback(scene, camera, opts);
    this.recordRenderCallInfo();
    this.sceneCallback(scene, camera, 'onAfterRender');
    return res;
  }

  /** Registers a scriptable KernelRenderFeature on the direct RenderKernel pipeline. */
  registerKernelFeature(feature: KernelRenderFeature<KernelStandardPipelineFrame>): void {
    this.readyDirect().registerFeature(feature);
  }

  /** Unregisters a scriptable KernelRenderFeature from the direct RenderKernel pipeline. */
  unregisterKernelFeature(name: string): boolean {
    return this.readyDirect().unregisterFeature(name);
  }

  /** Returns RenderKernel-direct inspection state. */
  inspectDirectKernel(): DirectKernelInspectResult {
    return this.readyDirect().inspect();
  }

  async setAnimationLoop(
    callback: ((time: number, frame?: XRFrame) => void) | null,
  ): Promise<void> {
    this.assertAlive();
    if (this.animationRequest !== undefined) cancelAnimationFrame(this.animationRequest);
    this.animationRequest = undefined;
    this.loop = callback;
    if (callback === null) return;
    if (typeof requestAnimationFrame !== 'function') {
      unsupported('setAnimationLoop requires requestAnimationFrame').unwrap();
    }
    await this.initializing;
    if (!this.disposed && this.loop === callback && this.animationRequest === undefined) {
      this.schedule();
    }
  }
  getAnimationLoop(): ((time: number, frame?: XRFrame) => void) | null {
    return this.loop;
  }

  private schedule(): void {
    this.animationRequest = requestAnimationFrame((time) => {
      this.animationRequest = undefined;
      if (this.disposed || this.loop === null) return;
      try {
        if (this.captureAbort === undefined) this.loop(time);
      } finally {
        if (!this.disposed && this.loop !== null && this.animationRequest === undefined) {
          this.schedule();
        }
      }
    });
  }

  inspect(): {
    renderer: DirectKernelInspectResult & { readonly frame: number };
    sourceWork: { readonly sync: number };
    sources: readonly never[];
    receipt: FrameReceipt | undefined;
  } {
    const info = this.readyDirect().inspect();
    return {
      renderer: {
        ...info,
        frame: info.renderer.framesSubmitted,
      },
      sourceWork: {
        sync: info.lastSync?.sceneRevision ?? 0,
      },
      sources: [],
      receipt: this.directReceipt,
    };
  }

  [readFrameReceipt](): FrameReceipt | undefined {
    return this.disposed ? undefined : this.directReceipt;
  }

  [readFrame](): ThreeFrameObservation | undefined {
    const receipt = this[readFrameReceipt]();
    if (receipt === undefined) return undefined;
    const host = this.directHost;
    return {
      receipt,
      observe: async (request) => {
        const wantDisplay = request?.include?.includes('final-display') === true;
        if (wantDisplay && host?.isReady) {
          const rb = await host.readbackLastDisplay();
          if (rb !== undefined) {
            return {
              ok: true as const,
              value: {
                observations: [
                  {
                    domain: 'final-display',
                    colorSpace: 'srgb',
                    bytes: rb.pixels,
                    metadata: {
                      frameId: receipt.frameId,
                      deviceGeneration: 1,
                      format: rb.format,
                      graphGeneration: 1,
                      textureIdentity: 'direct-kernel-output',
                      readbackIdentity: 'direct-kernel-readback',
                      width: rb.width,
                      height: rb.height,
                      bytesPerRow: rb.width * 4,
                      footprint: { resourceCount: 1, bindGroupCount: 0 },
                    },
                  },
                ],
              },
            } as unknown as ReturnType<ThreeFrameObservation['observe']>;
          }
        }
        return {
          ok: true as const,
          value: { observations: [] },
        } as unknown as ReturnType<ThreeFrameObservation['observe']>;
      },
    };
  }

  private async withRecorderCapture(
    options: CaptureFrameOptions,
    run: (
      recorder: RecorderAttachment | undefined,
      pending: ReturnType<RecorderAttachment['captureFrame']> | undefined,
    ) => Promise<ThreeFrameCapture>,
  ): Promise<ThreeFrameCapture> {
    const abort = new AbortController();
    this.captureAbort = abort;
    const signal =
      options.signal === undefined ? abort.signal : AbortSignal.any([abort.signal, options.signal]);
    const recorder = this.recorder;
    const pending = recorder?.captureFrame({ ...options, signal });
    try {
      if (recorder !== undefined) (await recorder.frameBoundary()).unwrap();
      this.assertAlive();
      signal.throwIfAborted();
      return await run(recorder, pending);
    } finally {
      abort.abort();
      await pending;
      if (this.captureAbort === abort) this.captureAbort = undefined;
    }
  }

  private async resolveCaptureTape(
    pending: ReturnType<RecorderAttachment['captureFrame']> | undefined,
  ): Promise<EncodedTape> {
    return pending !== undefined
      ? (await pending).unwrap()
      : ({
          tape: new Uint8Array(0),
          digest: '',
          bytes: 0,
          chunks: 0,
        } as unknown as EncodedTape);
  }

  /** Capture one already prepared scene through the RHI recorder and RenderKernel readback. */
  async captureFrame(
    scene: Object3D,
    camera: Camera,
    options: CaptureFrameOptions = {},
  ): Promise<ThreeFrameCapture> {
    this.assertNotCapturing();
    if (this.asyncTargetOperation) invalid('Concurrent target operations').unwrap();
    const host = this.readyDirect();
    return this.withRecorderCapture(options, async (recorder, pending) => {
      const rb = await this.renderAndReadbackDirect(scene, camera);
      if (recorder !== undefined) (await recorder.frameBoundary()).unwrap();
      const receipt =
        this.directReceipt ??
        ({
          frameId: host.inspect().renderer.framesSubmitted,
          deviceGeneration: 1,
          presentation: 'ready',
          completed: Promise.resolve({ ok: true as const, value: undefined }),
        } as unknown as FrameReceipt);
      const tape = await this.resolveCaptureTape(pending);
      const observation = {
        observations: [
          {
            domain: 'final-display',
            colorSpace: 'srgb',
            bytes: rb.pixels,
            metadata: {
              frameId: receipt.frameId,
              deviceGeneration: 1,
              format: rb.format,
              graphGeneration: 1,
              textureIdentity: 'direct-kernel-output',
              readbackIdentity: 'direct-kernel-readback',
              width: rb.width,
              height: rb.height,
              bytesPerRow: rb.width * 4,
              footprint: { resourceCount: 1, bindGroupCount: 0 },
            },
          },
        ],
      } as unknown as FrameReceiptObservation;
      const sources: ThreeFrameSource[] = [
        {
          uuid: camera.uuid,
          name: camera.name,
          type: camera.type,
          entityKey: `three:camera:${camera.id}`,
        },
      ];
      scene.traverseVisible((obj) => {
        const rec = obj as {
          isMesh?: boolean;
          isLine?: boolean;
          isPoints?: boolean;
          isSprite?: boolean;
          isLight?: boolean;
        };
        if (rec.isMesh || rec.isLine || rec.isPoints || rec.isSprite || rec.isLight) {
          sources.push({
            uuid: obj.uuid,
            name: obj.name,
            type: obj.type,
            entityKey: `three:${obj.id}`,
          });
        }
      });
      return { tape, receipt, sources, observation };
    });
  }

  dispose(): Promise<void> {
    if (this.disposing !== undefined) return this.disposing;
    this.disposed = true;
    this.loop = null;
    if (this.animationRequest !== undefined) cancelAnimationFrame(this.animationRequest);
    this.captureAbort?.abort();
    this.disposing = (async () => {
      await this.initializing.catch(() => undefined);
      const directHost = this.directHost;
      this.directHost = undefined;
      directHost?.dispose();
      try {
        if (this.recorder !== undefined) (await this.recorder.dispose()).unwrap();
      } finally {
        this.canvasTarget.dispose();
      }
    })();
    return this.disposing;
  }

  getContext(): GPUCanvasContext {
    const host = this.readyDirect();
    const context = this.domElement.getContext('webgpu');
    if (context === null) {
      if (host.nativeBackendName !== undefined) return null as unknown as GPUCanvasContext;
      return unsupported('Renderer.getContext requires a WebGPU canvas').unwrap();
    }
    return context as GPUCanvasContext;
  }

  async renderAsync(scene: Object3D, camera: Camera): Promise<void> {
    const expectedTarget = this.renderTarget;
    const expectedFace = this.activeCubeFace;
    const expectedMip = this.activeMipmapLevel;
    await this.init();
    if (
      this.renderTarget !== expectedTarget ||
      this.activeCubeFace !== expectedFace ||
      this.activeMipmapLevel !== expectedMip
    ) {
      invalid('RenderTarget binding changed while renderAsync was pending').unwrap();
    }
    const host = this.readyDirect();
    this.renderDirectScene(scene, camera);
    await host.waitForGPU();
  }

  async readRenderTargetPixelsAsync(
    target: RenderTarget,
    x: number,
    y: number,
    width: number,
    height: number,
    textureIndex = 0,
    activeCubeFace = 0,
  ): Promise<Uint8Array | Uint16Array | Float32Array> {
    await this.beginAsyncTargetOperation();
    return this.readyDirect().readRenderTargetPixelsAsync(
      target,
      x,
      y,
      width,
      height,
      textureIndex,
      activeCubeFace,
    );
  }

  private validateCubeCaptureInput(
    camera: CubeCamera,
    options?: { readonly sigma?: number | undefined },
  ): number {
    if (camera.activeMipmapLevel !== 0) {
      unsupported(
        'Cube environment capture requires mip 0; use explicit target writes for other mips',
        camera.uuid,
      ).unwrap();
    }
    const sigma = options?.sigma ?? 0;
    if (!Number.isFinite(sigma) || sigma < 0) {
      invalid('Cube environment capture sigma must be a finite non-negative number').unwrap();
    }
    return sigma;
  }

  /** Six ordered face captures followed by native GGX PMREM filtering. */
  async captureCubeAsync(
    camera: CubeCamera,
    scene: Scene,
    options?: { readonly sigma?: number | undefined },
  ): Promise<void> {
    const sigma = this.validateCubeCaptureInput(camera, options);
    await this.beginAsyncTargetOperation();
    await captureDirectCubeEnvironment(
      this.readyDirect(),
      camera,
      scene,
      this.clearColorValue,
      this.clearAlpha,
      this.shadowMap.enabled,
      sigma,
    );
  }

  async prepareEnvironment(_texture: Texture): Promise<void> {
    await this.beginAsyncTargetOperation();
  }

  async initTextureAsync(texture: Texture): Promise<void> {
    await this.init();
    await this.readyDirect().initTextureAsync(texture);
  }

  initTexture(_texture: Texture): void {
    this.assertNotCapturing();
    this.readyDirect();
  }

  hasFeature(name: string): boolean {
    return this.directHost?.isReady === true ? this.directHost.hasFeature(name) : false;
  }
  async hasFeatureAsync(name: string): Promise<boolean> {
    await this.init();
    return this.hasFeature(name);
  }

  private enqueueEnvironmentOperation(operation: () => Promise<void>, attempts = 0): void {
    this.pendingEnvironmentOps++;
    this.environmentOperations = this.environmentOperations
      .then(() =>
        this.environmentFailure === undefined && !this.disposed ? operation() : undefined,
      )
      .catch((error: unknown) => {
        if (this.disposed) return;
        if (
          error instanceof ThreeCompatibilityError &&
          error.code === 'renderer-not-ready' &&
          attempts < 240
        ) {
          this.waitingEnvironmentOps.push({ operation, attempts: attempts + 1 });
        } else {
          this.environmentFailure ??= error;
        }
      })
      .finally(() => {
        this.pendingEnvironmentOps--;
      });
  }

  private flushWaitingEnvironmentOps(): void {
    if (this.waitingEnvironmentOps.length === 0 || this.renderTarget !== null) return;
    for (const { operation, attempts } of this.waitingEnvironmentOps.splice(0)) {
      this.enqueueEnvironmentOperation(operation, attempts);
    }
  }

  /** r187 `CubeCamera.update` / `PMREMGenerator.fromScene` on `WebGPURenderer`. */
  [captureThreeCubeCamera](camera: CubeCamera, scene: Scene, sigma = 0): void {
    this.capturedCubeTargets.add(camera.renderTarget.texture);
    this.enqueueEnvironmentOperation(() => this.captureCubeAsync(camera, scene, { sigma }));
  }

  /** r187 `PMREMGenerator.fromCubemap` on `WebGPURenderer`. */
  [filterThreeEnvironment](texture: Texture): Texture {
    if (!(texture instanceof CubeTexture) || !texture.isRenderTargetTexture) {
      unsupported(
        'PMREMGenerator.fromCubemap requires the texture of a cube render target',
        texture.uuid,
      ).unwrap();
    }
    if (!this.capturedCubeTargets.has(texture)) {
      this.enqueueEnvironmentOperation(() => this.prepareEnvironment(texture));
    }
    return filteredEnvironmentTexture(texture);
  }

  async waitForGPU(): Promise<void> {
    await this.environmentOperations;
    if (this.environmentFailure !== undefined) throw this.environmentFailure;
    await this.readyDirect().waitForGPU();
  }

  compile(scene: Object3D, camera: Camera, targetScene: Scene | null = null): void {
    this.assertNotCapturing();
    const size = this.canvasTarget.getDrawingBufferSize(this.canvasSize);
    this.directHost?.compileScene(scene, camera, size.x, size.y, targetScene);
  }

  async compileAsync(
    scene: Object3D,
    camera: Camera,
    targetScene: Scene | null = null,
  ): Promise<void> {
    this.assertNotCapturing();
    await this.init();
    const host = this.readyDirect();
    const size = this.canvasTarget.getDrawingBufferSize(this.canvasSize);
    const syncedFullScene = host.compileScene(scene, camera, size.x, size.y, targetScene);
    if (syncedFullScene) {
      await host.waitForGPU();
    } else {
      await host.waitForPendingShaders();
    }
  }

  compute(computeNodes: unknown, _dispatchSize: number | readonly number[] | null = null): void {
    this.assertNotCapturing();
    this.readyDirect();
    const count = Array.isArray(computeNodes) ? computeNodes.length : computeNodes == null ? 0 : 1;
    this.info.compute.calls += count;
    this.info.compute.frameCalls += count;
  }

  async computeAsync(
    computeNodes: unknown,
    dispatchSize: number | readonly number[] | null = null,
  ): Promise<void> {
    this.assertNotCapturing();
    await this.init();
    this.compute(computeNodes, dispatchSize);
  }

  async getArrayBufferAsync(
    attribute: { readonly array?: ArrayBufferView } | null | undefined,
    _target: unknown = null,
    offset = 0,
    count = -1,
  ): Promise<ArrayBuffer> {
    this.assertNotCapturing();
    await this.init();
    const view = attribute?.array;
    if (view === undefined || view === null) return new ArrayBuffer(0);
    const start = Math.max(0, Math.min(offset, view.byteLength));
    const end =
      count < 0 ? view.byteLength : Math.max(start, Math.min(start + count, view.byteLength));
    return new Uint8Array(view.buffer, view.byteOffset + start, end - start).slice().buffer;
  }

  hasCompatibility(name: string): boolean {
    this.readyDirect();
    return name === 'texture-compare';
  }

  hasUploadedTexture(texture: Texture | null | undefined): boolean {
    return this.directHost?.hasUploadedTexture(texture) ?? false;
  }

  hasUploadedGeometry(geometry: BufferGeometry | null | undefined): boolean {
    return this.directHost?.hasUploadedGeometry(geometry) ?? false;
  }

  setOpaqueSort(_method: ((a: RenderItem, b: RenderItem) => number) | null): void {
    this.assertNotCapturing();
  }

  private transparentSort: ((a: RenderItem, b: RenderItem) => number) | null = null;
  setTransparentSort(method: ((a: RenderItem, b: RenderItem) => number) | null): void {
    this.assertNotCapturing();
    this.transparentSort = method;
  }

  resetState(): void {
    this.readyDirect();
  }

  getMaxAnisotropy(): number {
    this.readyDirect();
    return 16;
  }

  getMRT(): Parameters<import('three/src/renderers/common/Renderer.js').default['setMRT']>[0] {
    return this.activeMRT;
  }
  setMRT(
    value: Parameters<import('three/src/renderers/common/Renderer.js').default['setMRT']>[0],
  ): this {
    this.activeMRT = value;
    return this;
  }
  getRenderObjectFunction(): Parameters<
    import('three/src/renderers/common/Renderer.js').default['setRenderObjectFunction']
  >[0] {
    return this.activeRenderObjectFunction;
  }
  setRenderObjectFunction(
    value: Parameters<
      import('three/src/renderers/common/Renderer.js').default['setRenderObjectFunction']
    >[0],
  ): void {
    this.activeRenderObjectFunction = value;
  }

  setRenderTarget(
    target: import('three/src/Three.Core.js').RenderTarget | null,
    activeCubeFace = 0,
    activeMipmapLevel = 0,
  ): void {
    this.assertNotCapturing();
    if (this.environmentFailure !== undefined) throw this.environmentFailure;
    if (this.pendingEnvironmentOps > 0) return;
    if (this.asyncTargetOperation) {
      invalid('Await the active target operation before switching targets').unwrap();
    }
    if (
      !Number.isInteger(activeCubeFace) ||
      activeCubeFace < 0 ||
      activeCubeFace > 5 ||
      !Number.isSafeInteger(activeMipmapLevel) ||
      activeMipmapLevel < 0
    ) {
      invalid('Renderer.setRenderTarget face/mip selectors').unwrap();
    }
    if (target !== null && (target.samples ?? 0) > 1) {
      const textures = target.textures.length > 0 ? target.textures : [target.texture];
      if (textures.some((tex) => tex.type === FloatType)) {
        unsupported('FloatType render targets cannot be multisampled in WebGPU').unwrap();
      }
    }
    this.renderTarget = target;
    this.activeCubeFace = activeCubeFace;
    this.activeMipmapLevel = activeMipmapLevel;
  }
  getRenderTarget(): RenderTarget | null {
    return this.renderTarget;
  }

  private sceneCallback(
    scene: Object3D,
    camera: Camera,
    event: 'onBeforeRender' | 'onAfterRender',
  ): void {
    if (scene instanceof Scene) {
      Reflect.apply(scene[event], scene, [this, scene, camera, this.renderTarget]);
    }
  }

  protected directRenderCounts():
    | { readonly calls: number; readonly triangles: number }
    | undefined {
    if (this.directHost === undefined || !this.directHost.isReady) return undefined;
    return this.directHost.lastFrameCounts();
  }

  private assertAlive(): void {
    if (this.disposed) {
      throw new ThreeCompatibilityError(
        'renderer-disposed',
        'WebGPURenderer',
        'Create a new renderer.',
      );
    }
  }

  /**
   * Returns the shared `KernelStandardSceneRenderer` backing this `WebGPURenderer`,
   * allowing Native ECS (`createEcsSceneSource` / `createKernelRenderHostFromRenderer`)
   * and native `KernelRenderFeature`s to converge into the same 4-BGL scene and frame.
   */
  getKernelSceneRenderer(): KernelStandardSceneRenderer | undefined {
    return this.directHost?.pipelineRenderer;
  }

  private assertNotCapturing(): void {
    this.assertAlive();
    if (this.captureAbort !== undefined) {
      throw new ThreeCompatibilityError(
        'renderer-capture-busy',
        'WebGPURenderer',
        'Await the current capture before rendering or capturing again.',
      );
    }
  }

  private readyDirect(): ThreeDirectKernelHost {
    this.assertAlive();
    if (this.directHost === undefined || !this.directHost.isReady) {
      throw notReady('WebGPURenderer(direct-kernel)', 'Await renderer.init() before rendering.');
    }
    return this.directHost;
  }
}
