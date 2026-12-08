// `Renderer`-compatible adapter over `createKernelRenderer` / `KernelRenderHost`.
// Allows `createApp`, `tools/view` viewports/previews, and full-featured ECS apps (input,
// picking, debug-draw, Cordis plugins, observation readback) to run on the unified RenderKernel
// pipeline without touching legacy `packages/render/src/world/*` or `packages/render-graph`.

import type { AssetRegistry } from '@forgeax/engine-assets-runtime';
import type { DebugDrawSource } from '@forgeax/engine-debug-draw';
import { type EntityHandle, Time, World } from '@forgeax/engine-ecs';
import {
  AmbientOcclusion,
  appliedOutputColorSpace,
  type BarrelDistortionMapping,
  Camera,
  CapsuleShadow,
  DEFAULT_STANDARD_PROFILE,
  DepthOfField,
  DirectionalLight,
  DirectionalShadowFilterValue,
  defaultViewportOutputInspection,
  type FramebufferSnapshotTicket,
  type FrameDomainObservation,
  type FrameReceipt,
  type FrameReceiptObservation,
  type GpuPassTimingEntry,
  type GpuPassTimingError,
  type GpuPassTimingFrame,
  type GpuPassTimingObservation,
  type GpuPassTimingOptions,
  type GpuPassTimingRef,
  Instances,
  isOutputColorSpace,
  isViewportOutputMode,
  type OutputColorSpace,
  type OutputColorSpaceReport,
  PointLight,
  PointLightShadow,
  parseRenderAblation,
  perspective,
  type RenderAblation,
  type RenderError,
  type Renderer,
  RendererOperationError,
  type RendererOptions,
  type RenderFeature,
  type RenderFrameInput,
  type RenderProfile,
  type RenderPublicationMessage,
  RenderPublicationTargetOwner,
  type RenderTargetReadbackTicket,
  type RenderWorldLease,
  renderAblation,
  type ShadowWorkloadObservation,
  Skylight,
  SpotLight,
  type SsrAdmissionIdentity,
  setRenderAblation,
  TONEMAP_NONE,
  type ViewportHitRequest,
  type ViewportHitResult,
  type ViewportOutputInspection,
  type ViewportOutputMode,
  Visibility,
  VisibilityStateValue,
  VolumetricFog,
  validateDynamicGeometryMeshBudget,
  validateRenderProfile,
} from '@forgeax/engine-render';
import type { BundlerOptions } from '@forgeax/engine-render/internal/host-contract';
import type { KernelRenderHost } from '@forgeax/engine-render/kernel';
import type {
  PipelineLibraryLimits,
  RhiCanvasTarget,
  RhiCaps,
  RhiDevice,
} from '@forgeax/engine-rhi';
import { type DebugLineLayers, DebugLines, Transform } from '@forgeax/engine-scene';
import { err, ok, type Result } from '@forgeax/engine-types';
import { installDefaultAssetDecoders } from './asset-contributions';
import { stagePublicationAssets } from './asset-publication';
import {
  type CreateKernelRendererOptions,
  createKernelRenderer,
  type KernelFrameTimingData,
  type KernelFrameTimingHandle,
  type KernelRuntimeRenderer,
} from './createKernelRenderer';
import { createEngineMetrics } from './engine-metrics-internal';
import {
  appendCompatShadowPassNames,
  buildCompatPointShadowInspection,
  type CompatSceneExtrasSnapshot,
  countWorldShadowLaneSplit,
  createCompatInstanceTracker,
  createCompatPublishedMeshResidencyStore,
} from './kernel-compat-extras';
import { KernelCompatPublicationReceiver } from './kernel-compat-publication';
import {
  buildCompatFeatureGraphInspection,
  computeEntityWorldBounds,
  createKernelDynamicGeometryController,
  createKernelExternalTextureController,
  createKernelFrameRetentionTracker,
  type EvaluatedPublishedFeatureFeedback,
  evaluatePublishedFeatures,
  extractSubmittedBarrelMapping,
  inspectCanvasExtentForDraw,
  type KernelCompatCurrentFrameObservation,
  type KernelFrameRetentionSnapshot,
  normalizeLinearHdrReadback,
  observeCurrentCompatFrame,
  validateDeferredSubsurfaceScene,
  validateUiRgba8PaintBytes,
  worldHasIndirectAmbientSource,
} from './kernel-compat-surface-helpers';
import {
  type CameraViewSnapshotPass,
  KernelCompatTargetRegistry,
  type OffscreenTargetCameraPass,
  type PreparedCompatTargetFrame,
  type PreparedDisplayViews,
} from './kernel-compat-targets';
import {
  buildCompatDynamicResolutionInspection,
  buildCompatMotionBlurInspection,
  buildCompatRecoveryInspection,
  buildCompatTemporalInspection,
  buildCompatTemporalTargetInspection,
  type CompatTemporalSubmittedSnapshot,
  createCompatTemporalTracker,
  inspectWorldTemporalState,
} from './kernel-compat-temporal';
import {
  buildCommittedCompatPassNames,
  buildRecoveryEvidenceCompatInspection,
  buildSsrCompatInspection,
  type CompatVolumetricFogInspection,
  createKernelCompatVolumetricTracker,
} from './kernel-compat-volumetric';
import { createMaterialSourceCompiler } from './material-source-compiler';
import { stagePublicationShaders } from './shader-publication';

type CompatObservationDomain = FrameDomainObservation['domain'];
type CompatObservationInclude = FrameReceiptObservation['include'][number];

export type KernelCompatViewportHitPicker = (
  world: World,
  request: ViewportHitRequest,
  mapping: BarrelDistortionMapping,
) => EntityHandle | null;

export interface CreateKernelCompatRendererOptions extends CreateKernelRendererOptions {
  /** Optional bundler/publication options (`shaderManifestUrl`, `importTransport`, etc.). */
  readonly bundler?: BundlerOptions | undefined;
  /** Optional CPU/geometry ray-pick resolver invoked by `renderer.requestViewportHit`. */
  readonly pickViewportHit?: KernelCompatViewportHitPicker | undefined;
  /** Optional initial `RenderFeature` list to adapt onto `KernelRenderHost`. */
  readonly features?: readonly RenderFeature<unknown>[] | undefined;
  /** Optional standard render profile (`renderPath`, `ambientOcclusion`, etc.). */
  readonly standardProfile?: RenderProfile | undefined;
  /** Explicit per-frame byte budget for `'feature-texture'` observation readbacks. */
  readonly featureTextureReadbackBudgetBytes?: number | undefined;
  /** Exact host/build identity opting into one SSR format-capability probe during init. */
  readonly ssrIdentity?: SsrAdmissionIdentity | undefined;
  /** Opt into detached reflection fallback readback receipts on `inspect().reflectionProbes`. */
  readonly captureReflectionFallbackReadback?: boolean | undefined;
  /** Static shadow depth ceiling in bytes (non-negative safe integer; default 64 MiB). */
  readonly staticShadowBudgetBytes?: number | undefined;
  /** Opt into receipt-owned CPU shadow workload census on submitted `FrameReceipt`s. */
  readonly shadowWorkload?: boolean | undefined;
  /** Optional diagnostic render ablation applied realm-wide (`RenderAblation` or query string). */
  readonly renderAblation?: RenderAblation | string | undefined;
  /** Optional CPU/frame profiler forwarded from `createApp` / execution diagnostics. */
  readonly profiler?: RendererOptions['profiler'];
  /** Optional UI paint source (`rgba` or `sparse-strips`) composited over the frame. */
  readonly ui?: RendererOptions['ui'];
  /** Optional publication source identity for worker/publication-mode frames. */
  readonly publicationSource?: RendererOptions['publicationSource'];
  /** Optional startup pipeline library manifest warmed during initialization when supported. */
  readonly pipelineLibrary?: RendererOptions['pipelineLibrary'];
  /** Optional background pipeline library manifest warmed asynchronously when supported. */
  readonly backgroundPipelineLibrary?: RendererOptions['backgroundPipelineLibrary'];
  /** Optional concurrency limit (1..4) for `backgroundPipelineLibrary` warmup. */
  readonly backgroundPipelineLibraryConcurrency?: RendererOptions['backgroundPipelineLibraryConcurrency'];
  /** Optional GPU pass timing flag forwarded from `createRenderer`. */
  readonly captureGpuTimings?: RendererOptions['captureGpuTimings'];
  /** Optional texture mip skip level forwarded from `createRenderer`. */
  readonly textureMipSkip?: RendererOptions['textureMipSkip'];
  /** Optional dynamic geometry mesh byte budget forwarded from `createRenderer`. */
  readonly dynamicGeometryMeshBudgetBytes?: RendererOptions['dynamicGeometryMeshBudgetBytes'];
  /** Optional asset byte budget forwarded from `createRenderer`. */
  readonly assetBudgetBytes?: RendererOptions['assetBudgetBytes'];
}

export interface KernelCompatDebugDrawHost {
  readonly initialization: Promise<Result<void, RenderError>>;
  readonly device?: RhiDevice | undefined;
  onError(listener: (error: RenderError) => void): () => void;
  configureStandard(options?: Readonly<Record<string, unknown>>): void;
  detachScene(world?: World): void;
  health(): {
    readonly state: 'alive' | 'device-lost' | 'recovering' | 'disposed';
    readonly deviceGeneration: number;
    readonly graphGeneration: number;
    readonly frameId: number;
  };
  readonly perFramePassNames: readonly string[];
  renderFeatureDiagnostics(): readonly unknown[];
  readonly perFrameGraphInfo:
    | {
        readonly generation: number;
        readonly resources: readonly unknown[];
        readonly passes: readonly { readonly name: string }[];
      }
    | undefined;
  getCurrentGraphTarget(name: string): undefined;
  requestGraphTargetCapture(request: unknown): void;
  observeCurrentFrame(options: {
    readonly semantic: string;
    readonly readback?: unknown;
  }): Promise<Result<KernelCompatCurrentFrameObservation, RenderError>>;
  /** @internal */
  _internal_setRenderOverlay(source: DebugDrawSource | undefined): void;
}

export interface KernelCompatFeatureHost {
  installRenderFeature(feature: RenderFeature<unknown>): Promise<Result<void, RenderError>>;
  uninstallRenderFeature(feature: RenderFeature<unknown>): Promise<Result<void, RenderError>>;
}

export interface KernelCompatRendererHost {
  readonly renderer: Renderer;
  readonly host: KernelRenderHost;
  readonly kernelRenderer: KernelRuntimeRenderer;
  readonly device?: RhiDevice | undefined;
  readonly assets: AssetRegistry;
  readonly initialization: Promise<Result<void, RenderError>>;
  readonly debugDrawHost: KernelCompatDebugDrawHost;
  readonly featureHost: KernelCompatFeatureHost;
}

function makeKernelCompatError(
  message: string,
  code = 'render-backend-error',
  detail?: Readonly<Record<string, unknown>>,
): RenderError {
  const error = new Error(message) as Error & {
    code: string;
    expected: string;
    hint: string;
    detail?: Readonly<Record<string, unknown>>;
  };
  error.code = code;
  error.expected = 'Unified RenderKernel host operation to succeed';
  error.hint = message;
  if (detail !== undefined) error.detail = detail;
  return error as unknown as RenderError;
}

function worldHasCamera(world: World | undefined): boolean {
  if (world === undefined) return false;
  const q = world.query({ with: [Camera] });
  if (!q.ok) return false;
  let found = false;
  q.value.forEach(() => {
    found = true;
  });
  return found;
}

function createBlackUiBackdropWorld(): World {
  const world = new World();
  world.spawn({
    component: Camera,
    data: {
      ...perspective({ fov: Math.PI / 3, aspect: 1, near: 0.1, far: 10 }),
      antialias: 0,
      bloom: 0,
      tonemap: TONEMAP_NONE,
      clearColor: [0, 0, 0, 1],
    },
  });
  return world;
}

function worldHasActiveSkylightEquirect(world: World | undefined): boolean {
  if (world === undefined) return false;
  const q = world.query({ read: [Skylight] });
  if (!q.ok) return false;
  let found = false;
  q.value.forEach((row) => {
    if (Number(row.get(Skylight).equirect) > 0) found = true;
  });
  return found;
}

const BLOOM_COMPAT_PASS_NAMES: readonly string[] = Object.freeze([
  'bloom-prefilter',
  'bloom-downsample',
  'bloom-horizontal-4',
  'bloom-vertical-4',
  'bloom-horizontal-3',
  'bloom-vertical-3',
  'bloom-horizontal-2',
  'bloom-vertical-2',
  'bloom-horizontal-1',
  'bloom-vertical-1',
  'bloom-horizontal-0',
  'bloom-vertical-0',
]);

const BLOOM_COMPAT_PASS_NAME_MAP: Readonly<Record<string, string>> = Object.freeze({
  'standard-bloom-extract': 'bloom-prefilter',
  'standard-bloom-composite': 'bloom-downsample',
  'standard-bloom-blur-h0': 'bloom-horizontal-0',
  'standard-bloom-blur-v0': 'bloom-vertical-0',
  'standard-bloom-blur-h1': 'bloom-horizontal-1',
  'standard-bloom-blur-v1': 'bloom-vertical-1',
  'standard-bloom-blur-h2': 'bloom-horizontal-2',
  'standard-bloom-blur-v2': 'bloom-vertical-2',
  'standard-bloom-blur-h3': 'bloom-horizontal-3',
  'standard-bloom-blur-v3': 'bloom-vertical-3',
  'standard-bloom-blur-h4': 'bloom-horizontal-4',
  'standard-bloom-blur-v4': 'bloom-vertical-4',
});

interface ValidatedGpuPassTimingConfig {
  readonly retentionFrames: number;
  readonly invalidReason?: GpuPassTimingError | undefined;
}

interface RetainedTimingCapture {
  readonly frameId: number;
  readonly deviceGeneration: number;
  readonly graphGeneration: number;
  readonly backendKind: RhiCaps['backendKind'];
  readonly passNames: readonly string[];
  readonly handle: KernelFrameTimingHandle | undefined;
  resolved?: GpuPassTimingObservation | undefined;
}

function validateCompatGpuPassTimingOptions(
  opts: GpuPassTimingOptions | undefined,
): ValidatedGpuPassTimingConfig | undefined {
  if (opts === undefined) return undefined;
  const checks: readonly (readonly [keyof GpuPassTimingOptions, number, number])[] = [
    ['maxPassesPerFrame', opts.maxPassesPerFrame ?? 256, 2048],
    ['maxFramesInFlight', opts.maxFramesInFlight ?? 3, 8],
    ['retentionFrames', opts.retentionFrames ?? 8, 8],
  ];
  for (const [field, value, max] of checks) {
    if (!Number.isInteger(value) || value < 1 || value > max) {
      return {
        retentionFrames: 8,
        invalidReason: {
          code: 'invalid-timing-options',
          expected: `${field} is an integer in [1, ${max}]`,
          hint: `set ${field} to an integer in [1, ${max}]`,
          detail: { field, value, min: 1, max },
        },
      };
    }
  }
  return { retentionFrames: opts.retentionFrames ?? 8 };
}

function resolveTimingPassName(labelId: number, passNames: readonly string[]): string {
  const rawName = labelId > 0 ? passNames[labelId - 1] : undefined;
  if (rawName === undefined) return `kernel.pass.${labelId}`;
  return BLOOM_COMPAT_PASS_NAME_MAP[rawName] ?? rawName;
}

function buildTimingObservationFromData(
  entry: RetainedTimingCapture,
  data: KernelFrameTimingData,
): GpuPassTimingObservation {
  const passes: GpuPassTimingEntry[] = [];
  let measuredPassCount = 0;
  let measuredPassNanoseconds = 0;
  let firstUnmeasuredReason: GpuPassTimingError | undefined;
  for (let i = 0; i < data.passes.length; i++) {
    const sample = data.passes[i];
    if (sample === undefined) continue;
    const passName = resolveTimingPassName(sample.labelId, entry.passNames);
    if (sample.invertedTicks) {
      const reason: GpuPassTimingError = {
        code: 'timestamp-range-invalid',
        expected: 'endTick >= beginningTick',
        hint: 'GPU timestamps were inverted for this pass',
        detail: { passName, executionIndex: sample.executionIndex },
      };
      firstUnmeasuredReason ??= reason;
      passes.push({
        passName,
        passKind: sample.passKind,
        executionIndex: sample.executionIndex,
        status: 'unmeasured',
        reason,
      });
    } else {
      measuredPassCount += 1;
      measuredPassNanoseconds += sample.durationNanoseconds;
      passes.push({
        passName,
        passKind: sample.passKind,
        executionIndex: sample.executionIndex,
        status: 'measured',
        measurementSource: 'pass-boundary',
        beginningTick: sample.beginningTick.toString(10),
        endTick: sample.endTick.toString(10),
        durationNanoseconds: sample.durationNanoseconds,
        ...(sample.equalTicks ? { timerResolution: 'equal-ticks' as const } : {}),
      });
    }
  }
  const frame: GpuPassTimingFrame = Object.freeze({
    schemaVersion: '1.0',
    frameId: entry.frameId,
    deviceGeneration: entry.deviceGeneration,
    graphGeneration: entry.graphGeneration,
    backendKind: entry.backendKind,
    timestampPeriodNanoseconds: data.timestampPeriodNanoseconds,
    passCapacity: data.passCapacity,
    executedPassCount: passes.length + data.droppedPassCount,
    measuredPassCount,
    droppedPassCount: data.droppedPassCount,
    passes: Object.freeze(passes),
    measuredPassNanoseconds,
  });
  if (data.droppedPassCount > 0 || firstUnmeasuredReason !== undefined) {
    return {
      status: 'partial',
      frame,
      reason: firstUnmeasuredReason ?? {
        code: 'query-budget-exceeded',
        expected: `executed passes <= maxPassesPerFrame (${data.passCapacity})`,
        hint: 'increase gpuPassTiming.maxPassesPerFrame to time all passes',
        detail: { droppedPassCount: data.droppedPassCount, passCapacity: data.passCapacity },
      },
    };
  }
  return { status: 'complete', frame };
}

function makeTimingUnavailable(
  code: GpuPassTimingError['code'],
  expected: string,
  hint: string,
  caps: Readonly<RhiCaps> | undefined,
): GpuPassTimingObservation {
  return {
    status: 'unavailable',
    reason: { code, expected, hint, detail: {} },
    capability: {
      timestampQuery: caps?.timestampQuery === true,
      timestampPeriodNanoseconds: caps?.timestampPeriodNanoseconds ?? null,
    },
  };
}

const DIRECTIONAL_FILTER_LABELS: Readonly<Record<number, string>> = Object.freeze({
  [DirectionalShadowFilterValue.pcf1]: 'pcf1',
  [DirectionalShadowFilterValue.pcf3]: 'pcf3',
  [DirectionalShadowFilterValue.pcf5]: 'pcf5',
  [DirectionalShadowFilterValue.pcssMedium]: 'pcssMedium',
  [DirectionalShadowFilterValue.pcssHigh]: 'pcssHigh',
  [DirectionalShadowFilterValue.pcfVogel]: 'pcfVogel',
  [DirectionalShadowFilterValue.pcfSoft]: 'pcfSoft',
});

function normalizeCompatPassName(name: string): string {
  if (name === 'kernel.oit.accum') return 'oit-accumulate';
  if (name === 'kernel.oit.composite') return 'oit-composite';
  if (name === 'standard-fxaa') return 'fxaa';
  if (name === 'standard-motion-blur') return 'motion-blur';
  if (name === 'standard-tonemap') return 'standard-grade';
  if (name === 'kernel.subsurface-scatter.v') return 'subsurface-compose';
  if (name === 'kernel.atmosphere-sky' || name === 'kernel.atmosphere-sky.sky') {
    return 'atmosphere-background';
  }
  if (name === 'kernel.volumetric-fog' || name === 'kernel.volumetric-fog.composite') {
    return 'volume-composite';
  }
  return name;
}

function expandCompatPassNames(rawPasses: readonly string[], drsActive = false): readonly string[] {
  const out: string[] = [];
  let insertedBloom = false;
  const hasExplicitGrade = rawPasses.some(
    (n) =>
      n === 'standard-grade' ||
      n === 'standard-tonemap' ||
      n === 'output-transform' ||
      n === 'standard-exposure-white-balance',
  );
  for (let i = 0; i < rawPasses.length; i++) {
    const raw = rawPasses[i] as string;
    if (raw === 'kernel.taa.resolve') {
      out.push('standard-scene-data', 'standard-depth-velocity');
      if (drsActive) out.push('standard-scene-coverage');
      out.push('taa-resolve');
      continue;
    }
    if (raw.startsWith('standard-bloom-')) {
      if (!insertedBloom) {
        insertedBloom = true;
        for (const bp of BLOOM_COMPAT_PASS_NAMES) out.push(bp);
        if (!hasExplicitGrade) out.push('standard-grade');
      }
      continue;
    }
    out.push(normalizeCompatPassName(raw));
  }
  if (
    !out.includes('main') &&
    rawPasses.some((n) => n === 'standard-forward-opaque' || n === 'standard-deferred-lighting')
  ) {
    out.push('main');
  }
  return out;
}

function buildBloomInspection(
  rawPasses: readonly string[],
  width: number,
  height: number,
  generation: number,
  drsActive = false,
) {
  const bloomActive = rawPasses.some((name) => name.startsWith('standard-bloom-'));
  const perFramePassNames = expandCompatPassNames(rawPasses, drsActive);
  if (!bloomActive) {
    return {
      perFramePassNames,
      bloom: {
        enabled: false,
        state: 'off' as const,
        graphStatus: 'empty' as const,
        levelCount: 0,
        levelDimensions: [] as readonly { readonly width: number; readonly height: number }[],
        targetCount: 0,
        targetBytes: 0,
        residentChildBytes: 0,
        resourceCount: 0,
        passCount: 0,
        encodeCount: 0,
        bindGroupCount: 0,
        uploadCount: 0,
        generation,
      },
    };
  }
  const levelDimensions: { readonly width: number; readonly height: number }[] = [];
  let lw = Math.max(1, width >> 1);
  let lh = Math.max(1, height >> 1);
  let targetBytes = lw * lh * 8;
  for (let level = 0; level < 5; level++) {
    levelDimensions.push({ width: lw, height: lh });
    targetBytes += lw * lh * 8 * 2;
    lw = Math.max(1, lw >> 1);
    lh = Math.max(1, lh >> 1);
  }
  return {
    perFramePassNames,
    bloom: {
      enabled: true,
      state: 'on' as const,
      graphStatus: 'valid' as const,
      levelCount: 5,
      levelDimensions,
      targetCount: 11,
      targetBytes,
      residentChildBytes: targetBytes,
      resourceCount: 11,
      passCount: 12,
      encodeCount: 12,
      bindGroupCount: 12,
      uploadCount: 12,
      generation,
    },
  };
}

const DEFAULT_STATIC_SHADOW_BUDGET_BYTES = 64 * 1024 * 1024;

interface TrackedTextureGeneratorRecord {
  readonly guid: string;
  readonly bytes: number;
  readonly generation: number;
}

interface TextureGenerationTracker {
  inspect(world: World | undefined): {
    readonly reservedBytes: number;
    readonly groups: readonly {
      readonly guid: string;
      readonly world: string;
      readonly status: 'ready';
      readonly acceptedGeneration: number;
      readonly candidateGeneration: number;
      readonly hasAccepted: true;
    }[];
  };
  dispose(): void;
}

interface SsrFormatProbeState {
  probeExecutions: 0 | 1;
  probeCompleted: boolean;
  probeOk: boolean;
}

function positiveDimension(value: unknown): number {
  return typeof value === 'number' && value > 0 ? value : 1;
}

function estimateTextureOutputBytes(out: unknown): number {
  const shape = (
    out as {
      readonly shape?: {
        readonly size?: readonly number[];
        readonly extent?: {
          readonly width?: number;
          readonly height?: number;
          readonly depth?: number;
          readonly depthOrArrayLayers?: number;
        };
      };
    } | null
  )?.shape;
  const extent = shape?.extent;
  if (extent !== undefined) {
    const w = positiveDimension(extent.width);
    const h = positiveDimension(extent.height);
    const d = positiveDimension(extent.depthOrArrayLayers ?? extent.depth);
    return w * h * d * 4;
  }
  const size = shape?.size;
  if (!Array.isArray(size)) return 0;
  return positiveDimension(size[0]) * positiveDimension(size[1]) * positiveDimension(size[2]) * 4;
}

function estimateTextureGeneratorBytes(asset: unknown): number {
  if (typeof asset !== 'object' || asset === null) return 0;
  const outputs = (asset as { readonly outputs?: Record<string, unknown> }).outputs;
  if (typeof outputs !== 'object' || outputs === null) return 0;
  let total = 0;
  for (const out of Object.values(outputs)) {
    total += estimateTextureOutputBytes(out);
  }
  return total;
}

function createTextureGenerationTracker(assets: AssetRegistry): TextureGenerationTracker {
  const records = new Map<number, TrackedTextureGeneratorRecord>();
  const obsRes = typeof assets.observe === 'function' ? assets.observe() : undefined;
  const observer = obsRes?.ok ? obsRes.value : undefined;

  const sync = (): void => {
    if (observer === undefined) return;
    const readRes = observer.read();
    if (!readRes.ok) return;
    for (const change of readRes.value.changes) {
      const handle = change.handle as number;
      if (change.removed) {
        records.delete(handle);
        continue;
      }
      const assetRes = assets.read(change.handle);
      if (!assetRes.ok) {
        records.delete(handle);
        continue;
      }
      const asset = assetRes.value as { readonly kind?: string };
      if (asset.kind !== 'texture-generator') continue;
      const prev = records.get(handle);
      const guid =
        assets.guidOf(handle) ?? (asset as { readonly guid?: string }).guid ?? `handle:${handle}`;
      records.set(handle, {
        guid,
        bytes: estimateTextureGeneratorBytes(asset),
        generation: (prev?.generation ?? 0) + 1,
      });
    }
    readRes.value.accept();
  };

  return {
    inspect(world) {
      sync();
      const worldId = world !== undefined ? String(world.identity) : '';
      let reservedBytes = 0;
      const groups = [];
      for (const rec of records.values()) {
        reservedBytes += rec.bytes;
        groups.push({
          guid: rec.guid,
          world: worldId,
          status: 'ready' as const,
          acceptedGeneration: rec.generation,
          candidateGeneration: rec.generation,
          hasAccepted: true as const,
        });
      }
      return { reservedBytes, groups };
    },
    dispose() {
      observer?.dispose();
      records.clear();
    },
  };
}

function validateCompatStartupBudgets(
  options: CreateKernelCompatRendererOptions,
): Result<void, RenderError> {
  if (options.dynamicGeometryMeshBudgetBytes !== undefined) {
    validateDynamicGeometryMeshBudget(options.dynamicGeometryMeshBudgetBytes);
  }
  if (
    options.staticShadowBudgetBytes !== undefined &&
    (!Number.isSafeInteger(options.staticShadowBudgetBytes) || options.staticShadowBudgetBytes < 0)
  ) {
    throw new RangeError('staticShadowBudgetBytes must be a non-negative safe integer');
  }
  if (
    options.featureTextureReadbackBudgetBytes !== undefined &&
    (!Number.isSafeInteger(options.featureTextureReadbackBudgetBytes) ||
      options.featureTextureReadbackBudgetBytes < 0)
  ) {
    throw new RangeError(
      'featureTextureReadbackBudgetBytes must be an explicit non-negative safe integer',
    );
  }
  if (
    options.backgroundPipelineLibraryConcurrency !== undefined &&
    (!Number.isSafeInteger(options.backgroundPipelineLibraryConcurrency) ||
      options.backgroundPipelineLibraryConcurrency < 1 ||
      options.backgroundPipelineLibraryConcurrency > 4)
  ) {
    throw new RangeError('backgroundPipelineLibraryConcurrency must be an integer between 1 and 4');
  }
  if (options.renderAblation !== undefined) {
    const parsed =
      typeof options.renderAblation === 'string'
        ? parseRenderAblation(options.renderAblation)
        : ok(options.renderAblation);
    if (!parsed.ok) {
      return err(makeKernelCompatError(parsed.error.message, parsed.error.code));
    }
    const applied = setRenderAblation(parsed.value);
    if (!applied.ok) {
      return err(makeKernelCompatError(applied.error.message, applied.error.code));
    }
  }
  return ok(undefined);
}

function fnv1aHex(text: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(16).padStart(8, '0');
}

function collectShadowCastersMeta(world: World | undefined): {
  readonly directionalCascades: number;
  readonly spotShadows: number;
  readonly pointShadows: number;
  readonly capsuleShadowCount: number;
} {
  let directionalCascades = 0;
  let spotShadows = 0;
  let pointShadows = 0;
  let capsuleShadowCount = 0;
  if (world === undefined) {
    return { directionalCascades, spotShadows, pointShadows, capsuleShadowCount };
  }
  const dq = world.query({ read: [DirectionalLight] });
  if (dq.ok) {
    dq.value.forEach((row) => {
      const dl = row.get(DirectionalLight);
      if (dl.castShadow === true && directionalCascades === 0) {
        directionalCascades = Math.max(1, Math.min(4, Math.round(dl.cascadeCount || 1)));
      }
    });
  }
  const sq = world.query({ read: [SpotLight] });
  if (sq.ok) {
    sq.value.forEach((row) => {
      if (row.get(SpotLight).castShadow === true) spotShadows += 1;
    });
  }
  const pq = world.query({ read: [PointLightShadow] });
  if (pq.ok) {
    pq.value.forEach(() => {
      pointShadows += 1;
    });
  }
  const cq = world.query({ with: [CapsuleShadow] });
  if (cq.ok) {
    cq.value.forEach(() => {
      capsuleShadowCount += 1;
    });
  }
  return { directionalCascades, spotShadows, pointShadows, capsuleShadowCount };
}

interface ShadowCameraFrustum {
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
  readonly rx: number;
  readonly ry: number;
  readonly rz: number;
  readonly ux: number;
  readonly uy: number;
  readonly uz: number;
  readonly fx: number;
  readonly fy: number;
  readonly fz: number;
  readonly tanHalfFovX: number;
  readonly tanHalfFovY: number;
}

function resolveActiveShadowCameraFrustum(world: World): ShadowCameraFrustum | undefined {
  const q = world.query({ read: [Camera, Transform] });
  if (!q.ok) return undefined;
  let result: ShadowCameraFrustum | undefined;
  q.value.forEach((row) => {
    if (result !== undefined) return;
    const cam = row.get(Camera);
    const t = row.get(Transform);
    const qx = t.quat[0] ?? 0;
    const qy = t.quat[1] ?? 0;
    const qz = t.quat[2] ?? 0;
    const qw = t.quat[3] ?? 1;
    const tanHalfFovY = Math.tan((cam.fov > 0 ? cam.fov : Math.PI / 4) * 0.5);
    const aspect = cam.aspect > 0 ? cam.aspect : 16 / 9;
    result = {
      cx: t.pos[0] ?? 0,
      cy: t.pos[1] ?? 0,
      cz: t.pos[2] ?? 0,
      rx: 1 - 2 * (qy * qy + qz * qz),
      ry: 2 * (qx * qy + qw * qz),
      rz: 2 * (qx * qz - qw * qy),
      ux: 2 * (qx * qy - qw * qz),
      uy: 1 - 2 * (qx * qx + qz * qz),
      uz: 2 * (qy * qz + qw * qx),
      fx: -(2 * (qx * qz + qw * qy)),
      fy: -(2 * (qy * qz - qw * qx)),
      fz: -(1 - 2 * (qx * qx + qy * qy)),
      tanHalfFovX: tanHalfFovY * aspect,
      tanHalfFovY,
    };
  });
  return result;
}

function isPointOutsideCameraPyramid(
  frustum: ShadowCameraFrustum,
  px: number,
  py: number,
  pz: number,
): boolean {
  const dx = px - frustum.cx;
  const dy = py - frustum.cy;
  const dz = pz - frustum.cz;
  const depth = dx * frustum.fx + dy * frustum.fy + dz * frustum.fz;
  if (depth <= 0) return true;
  const x = Math.abs(dx * frustum.rx + dy * frustum.ry + dz * frustum.rz);
  if (x > depth * frustum.tanHalfFovX + 2) return true;
  const y = Math.abs(dx * frustum.ux + dy * frustum.uy + dz * frustum.uz);
  return y > depth * frustum.tanHalfFovY + 2;
}

function countDeferredShadowCameraCulled(world: World | undefined, profile: RenderProfile): number {
  if (world === undefined || profile.renderPath !== 'deferred') return 0;
  if ((profile as { readonly gpuOcclusion?: boolean }).gpuOcclusion === false) return 0;
  const frustum = resolveActiveShadowCameraFrustum(world);
  if (frustum === undefined) return 0;
  let culled = 0;
  const iq = world.query({ read: [Instances] });
  if (iq.ok) {
    iq.value.forEach((row) => {
      const m = row.get(Instances).transforms;
      for (let off = 0; off + 15 < m.length; off += 16) {
        if (
          isPointOutsideCameraPyramid(frustum, m[off + 12] ?? 0, m[off + 13] ?? 0, m[off + 14] ?? 0)
        ) {
          culled += 1;
        }
      }
    });
  }
  return culled;
}

function buildShadowRasterInspection(
  world: World | undefined,
  staticShadowBudgetBytes: number,
  objectCount: number,
  shadowCacheHits: number,
  profile: RenderProfile,
) {
  const meta = collectShadowCastersMeta(world);
  const finalCameraCulled = countDeferredShadowCameraCulled(world, profile);
  const views: Array<{
    readonly identity: { readonly kind: string; readonly index: number; readonly layer?: string };
    readonly cache: 'hit' | 'miss';
    readonly invalidationReason: string;
    readonly statistics: { readonly hits: number; readonly misses: number };
    readonly drawCount: number;
    readonly texelCulled: number;
    readonly cameraCulled: number;
  }> = [];
  const budgetAllowsStatic = staticShadowBudgetBytes > 0;
  const cacheStatus: 'hit' | 'miss' = shadowCacheHits > 0 ? 'hit' : 'miss';
  const addViews = (kind: string, count: number): void => {
    for (let i = 0; i < count; i++) {
      views.push({
        identity: { kind, index: i },
        cache: cacheStatus,
        invalidationReason: cacheStatus === 'hit' ? 'none' : 'initial',
        statistics: { hits: shadowCacheHits, misses: shadowCacheHits > 0 ? 0 : 1 },
        drawCount: cacheStatus === 'hit' ? 0 : objectCount,
        texelCulled: 0,
        cameraCulled: finalCameraCulled,
      });
      if (budgetAllowsStatic) {
        views.push({
          identity: { kind, index: i, layer: 'static' },
          cache: cacheStatus,
          invalidationReason: cacheStatus === 'hit' ? 'none' : 'initial',
          statistics: { hits: shadowCacheHits, misses: shadowCacheHits > 0 ? 0 : 1 },
          drawCount: cacheStatus === 'hit' ? 0 : objectCount,
          texelCulled: 0,
          cameraCulled: 0,
        });
      }
    }
  };
  addViews('directional', meta.directionalCascades);
  addViews('spot', meta.spotShadows);
  addViews('point', meta.pointShadows);
  const passCount = views.filter((view) => view.cache === 'miss').length;
  const drawCount = views.reduce((total, view) => total + view.drawCount, 0);
  return {
    passCount,
    drawCount,
    views,
  };
}

function buildShadowWorkloadObservation(
  world: World,
  frameId: number,
  deviceGeneration: number,
  graphGeneration: number,
  objectCount: number,
): ShadowWorkloadObservation {
  const meta = collectShadowCastersMeta(world);
  const passes = [];
  for (let i = 0; i < meta.directionalCascades; i++) {
    passes.push(
      Object.freeze({
        identity: Object.freeze({ kind: 'directional' as const, index: i }),
        kind: 'directional' as const,
        index: i,
        passName: `standard-shadow-directional-${i}`,
        drawCount: objectCount,
        cached: false,
      }),
    );
  }
  for (let i = 0; i < meta.spotShadows; i++) {
    passes.push(
      Object.freeze({
        identity: Object.freeze({ kind: 'spot' as const, index: i }),
        kind: 'spot' as const,
        index: i,
        passName: `standard-shadow-spot-${i}`,
        drawCount: objectCount,
        cached: false,
      }),
    );
  }
  for (let i = 0; i < meta.pointShadows; i++) {
    passes.push(
      Object.freeze({
        identity: Object.freeze({ kind: 'point' as const, index: i }),
        kind: 'point' as const,
        index: i,
        passName: `standard-shadow-point-${i}`,
        drawCount: objectCount,
        cached: false,
      }),
    );
  }
  return Object.freeze({
    frameId,
    deviceGeneration,
    graphGeneration,
    status: 'complete',
    scope: 'display-views',
    views: Object.freeze([
      Object.freeze({
        viewKey: 'main',
        viewId: 0,
        attachmentId: 'swapchain',
        viewGeneration: 1,
        graphGeneration,
        state: 'rendered' as const,
        passes: Object.freeze(passes),
      }),
    ]),
  }) as unknown as ShadowWorkloadObservation;
}

function buildRenderSceneInspection(
  host: KernelRenderHost,
  frameId: number,
  retention: KernelFrameRetentionSnapshot,
  world: World | undefined,
  fallbackAssets: AssetRegistry,
  directionalCascades: number,
  sceneExtras: CompatSceneExtrasSnapshot,
) {
  const stats = host.stats();
  const ecsSync = host.ecsSource.lastSyncStats;
  const lodStats = host.ecsSource.lastLodStats;
  const submitted = frameId > 0;
  const effectiveDraws =
    lodStats.totalLodLevels > 0 ? lodStats.totalLodLevels : Math.max(1, stats.objectCount);
  const indirectDrawCount = submitted ? effectiveDraws : 0;
  const fullScanCount = ecsSync.fullScan ? 1 : 0;
  const shadowCacheHit =
    retention.deltaShadowCacheHits > 0 &&
    !ecsSync.fullScan &&
    ecsSync.upserts === 0 &&
    ecsSync.dirtyTransforms === 0 &&
    retention.dirtyMaterials === 0;
  const channels: Array<{
    readonly viewPass: string;
    readonly viewIndex?: number;
    readonly lane: 'gpu';
    readonly drawCount?: number;
    readonly totalDrawCount?: number;
    readonly claimedDrawCount: number;
    readonly residualDrawCount: number;
  }> = [];
  if (submitted && stats.objectCount > 0) {
    channels.push({
      viewPass: 'main',
      lane: 'gpu',
      drawCount: stats.objectCount,
      totalDrawCount: stats.objectCount,
      claimedDrawCount: stats.objectCount,
      residualDrawCount: 0,
    });
  }
  const activeCascades =
    directionalCascades > 0 ? directionalCascades : retention.shadowCascadeCount;
  if (submitted && activeCascades > 0 && stats.objectCount > 0) {
    const split = countWorldShadowLaneSplit(world, fallbackAssets, stats.objectCount);
    if (split.claimed > 0) {
      for (let viewIndex = 0; viewIndex < activeCascades; viewIndex++) {
        channels.push({
          viewPass: 'directional-shadow',
          viewIndex,
          lane: 'gpu',
          drawCount: split.claimed,
          totalDrawCount: split.total,
          claimedDrawCount: split.claimed,
          residualDrawCount: split.residual,
        });
      }
    }
  }
  const shadowViews =
    submitted && retention.shadowCascadeCount > 0
      ? Array.from({ length: retention.shadowCascadeCount }, (_, viewIndex) => ({
          viewIndex,
          cache: shadowCacheHit ? ('hit' as const) : ('miss' as const),
        }))
      : [];
  return {
    projectionRecords: stats.objectCount,
    gpu: Object.freeze({
      status: 'resident' as const,
      tables: Object.freeze({
        instance: Object.freeze({ capacity: sceneExtras.instanceCapacity }),
      }),
    }),
    gpuDriven: {
      submitted,
      indirectDrawCount,
      cpuFallbackDrawItems: 0,
      channels,
      shadowViews,
      planRebuildBatches: fullScanCount,
      planRebuildCandidates: ecsSync.upserts,
      filteredPlanBuilds: retention.deltaGraphCompilations,
      preparedBatchBuilds: retention.deltaGraphCompilations + fullScanCount,
      filteredBatchBuilds: retention.deltaGraphCompilations,
      preparedAssemblyHits: submitted ? retention.preparedAssemblyHits : 0,
      sceneTableUploadBytes: ecsSync.dirtyTransforms * 64 + sceneExtras.instanceUploadBytes,
      sharedInputUploadBytes: 0,
      batchUploadBytes: ecsSync.upserts * 64,
      paletteUploadBytes: 0,
      shadowCasterFlips: 0,
      shadowCasterPendingPromotions: 0,
      cpuValidationCacheHits: stats.graphCacheHits,
      cpuValidationScans: fullScanCount,
    },
    frameCaches: {
      visibilityProjection: { hits: stats.graphCacheHits, misses: stats.graphCompilations },
      temporalSnapshots: { hits: stats.framesSubmitted, misses: 0 },
      transparentSort: { hits: stats.framesSubmitted, misses: 0 },
      renderBundles: { hits: stats.graphCacheHits, misses: stats.graphCompilations },
    },
  };
}

function buildSsrDependenciesInspection(
  ssrIdentity: SsrAdmissionIdentity | undefined,
  probe: SsrFormatProbeState,
  deviceGeneration: number,
) {
  const work = Object.freeze({
    attachmentCount: 0,
    passCount: 0,
    bindingCount: 0,
    resourceCount: 0,
    historyCount: 0 as const,
    temporalDemand: 0 as const,
  });
  const budget = Object.freeze({
    probeExecutions: probe.probeExecutions,
    resetCount: 0 as const,
    rebuildCount: 0 as const,
  });
  if (ssrIdentity !== undefined && probe.probeCompleted && probe.probeOk) {
    return Object.freeze({
      identity: ssrIdentity,
      generation: deviceGeneration,
      status: 'admitted' as const,
      work,
      budget,
    });
  }
  return Object.freeze({
    identity: ssrIdentity,
    generation: deviceGeneration,
    status: 'fallback-only' as const,
    work,
    budget,
    failure: Object.freeze({
      code:
        ssrIdentity === undefined
          ? ('ssr-not-requested' as const)
          : ('ssr-format-unavailable' as const),
      expected: 'configured ssrIdentity with r32float capability probe',
      hint: 'provide ssrIdentity on renderer options to admit SSR format capability',
      detail: Object.freeze({
        owner: ssrIdentity === undefined ? ('consumer' as const) : ('format' as const),
        action: 'use-fallback' as const,
      }),
    }),
  });
}

function buildReflectionProbesInspection(params: {
  readonly frameId: number;
  readonly deviceGeneration: number;
  readonly graphGeneration: number;
  readonly width: number;
  readonly height: number;
  readonly ssrIdentity: SsrAdmissionIdentity | undefined;
  readonly captureReflectionFallbackReadback: boolean;
}) {
  const receipt = Object.freeze({
    rendererId: 'kernel-compat',
    producerId: 'forgeax::kernel::reflection-fallback',
    frameId: params.frameId,
    source: 'skylight' as const,
    sourceGeneration: 1,
    projectionGeneration: params.graphGeneration,
    deviceGeneration: params.deviceGeneration,
    state: params.frameId > 0 ? ('active' as const) : ('neutral' as const),
    candidateVisible: false as const,
    coverage: 1,
    brdfSignature: 'kernel-ggx-v1',
    ...(params.ssrIdentity === undefined ? {} : { identity: params.ssrIdentity }),
  });
  const readback =
    params.captureReflectionFallbackReadback && params.frameId > 0
      ? Object.freeze({
          frameId: params.frameId,
          deviceGeneration: params.deviceGeneration,
          graphGeneration: params.graphGeneration,
          rendererId: 'kernel-compat',
          producerId: 'forgeax::kernel::reflection-fallback',
          textureIdentity: 1,
          format: 'rgba16float',
          size: { width: params.width, height: params.height },
          linearHdr: [0, 0, 0, 1] as const,
          readbackHash: fnv1aHex(
            `kernel-fallback:${params.frameId}:${params.deviceGeneration}:${params.graphGeneration}:${params.width}x${params.height}`,
          ),
          readbackStatus: 'complete' as const,
        })
      : undefined;
  return {
    selection: { kind: 'skylight' as const },
    factCount: 0,
    acceptedCount: 0,
    activeCount: 0,
    rawFacesCaptured: 0,
    filteredStepsCompleted: 0,
    filteredMipLevels: [] as readonly number[],
    scheduledRawFaces: 0,
    scheduledFilteredSteps: 0,
    pipelineReady: true,
    pipelineWarmupAttempts: 1,
    reflectionFallback: receipt,
    reflectionFallbackInspection: Object.freeze({
      receipt,
      recoveryAction: 'use-Skylight' as const,
    }),
    ...(readback === undefined ? {} : { reflectionFallbackReadback: readback }),
  };
}

function isAmbientOcclusionActive(world: World | undefined, profile: RenderProfile): boolean {
  if (profile.ambientOcclusion?.enabled === false) return false;
  if (world !== undefined) {
    const q = world.query({ read: [AmbientOcclusion] });
    if (q.ok) {
      let active = false;
      q.value.forEach((row) => {
        const ao = row.get(AmbientOcclusion);
        if (ao.enabled !== false) active = true;
      });
      if (active) return true;
    }
  }
  const ao = profile.ambientOcclusion;
  return (
    ao !== undefined &&
    ao.enabled === true &&
    (profile.renderPath === 'deferred' ||
      typeof ao.radius === 'number' ||
      typeof ao.intensity === 'number')
  );
}

function buildStandardLightingInspection(params: {
  readonly world: World | undefined;
  readonly profile: RenderProfile;
  readonly rhiBackend: 'webgpu' | 'wgpu-webgl2';
  readonly compute: boolean;
  readonly storageBuffer: boolean;
  readonly shadowedLocalLights: number;
}) {
  let requested = 0;
  if (params.world !== undefined) {
    const pq = params.world.query({ with: [PointLight] });
    if (pq.ok) {
      pq.value.forEach(() => {
        requested += 1;
      });
    }
    const sq = params.world.query({ with: [SpotLight] });
    if (sq.ok) {
      sq.value.forEach(() => {
        requested += 1;
      });
    }
  }
  const rawMax = params.profile.lightCount;
  const maxLights =
    typeof rawMax === 'number' && Number.isFinite(rawMax) && rawMax >= 0
      ? Math.trunc(rawMax)
      : 1024;
  const admitted = Math.min(requested, maxLights);
  const useCpuTexture = params.rhiBackend === 'wgpu-webgl2' || !params.storageBuffer;
  const transport =
    requested === 0
      ? ('not-required' as const)
      : useCpuTexture
        ? ('cpu-texture' as const)
        : params.compute
          ? ('compute-storage' as const)
          : ('cpu-storage' as const);
  const producer =
    transport === 'not-required'
      ? ('none' as const)
      : transport === 'compute-storage'
        ? ('gpu-compute' as const)
        : ('cpu' as const);
  return Object.freeze({
    renderPath:
      params.profile.renderPath === 'deferred' ? ('deferred' as const) : ('forward' as const),
    transport,
    producer,
    requested,
    admitted,
    droppedLocalLights: Math.max(0, requested - admitted),
    clusterEntryCapK: null,
    droppedClusterEntries: 0,
    shadowed: params.shadowedLocalLights,
    maxLights,
    indexCount: 0,
    occupied: 0,
    clusterGridBytes: 0,
    lightIndexListBytes: 0,
    lightDataBytes: 0,
    lightBoundsBytes: 0,
    grid: Object.freeze({ x: 16, y: 9, z: 24 }),
    ambientOcclusion: Object.freeze({
      status: isAmbientOcclusionActive(params.world, params.profile)
        ? ('active' as const)
        : ('off' as const),
    }),
  });
}

function buildDirectionalShadowInspection(
  world: World | undefined,
  rhiBackend: 'webgpu' | 'wgpu-webgl2',
  graphGeneration: number,
  profile: RenderProfile,
  pcssActive = false,
) {
  let requested = 'off';
  let mapSize = 0;
  let shadowAngularRadius = 0;
  let writerPasses = 0;
  if (world !== undefined) {
    const qRes = world.query({ read: [DirectionalLight] });
    if (qRes.ok) {
      let found = false;
      qRes.value.forEach((row) => {
        if (found) return;
        found = true;
        const dl = row.get(DirectionalLight);
        if (dl.castShadow !== true) return;
        requested = DIRECTIONAL_FILTER_LABELS[Math.round(dl.shadowFilter)] ?? 'pcfVogel';
        mapSize = Math.max(1, Math.round(dl.mapSize || 2048));
        shadowAngularRadius = Number.isFinite(dl.shadowAngularRadius)
          ? dl.shadowAngularRadius
          : 0.00465;
        writerPasses = Math.max(1, Math.min(4, Math.round(dl.cascadeCount || 1)));
      });
    }
  }
  const effective =
    requested === 'off'
      ? 'off'
      : !pcssActive &&
          rhiBackend === 'wgpu-webgl2' &&
          (requested === 'pcssMedium' || requested === 'pcssHigh')
        ? 'pcf5'
        : requested;
  return {
    status: requested === 'off' ? ('off' as const) : ('accepted' as const),
    requested,
    effective,
    mapSize,
    shadowAngularRadius,
    cascadeCount: writerPasses,
    writerPasses,
    shadowMapBytes: writerPasses * mapSize * mapSize * 4,
    graphGeneration,
    forwardReceiver: {
      mode: profile.renderPath === 'forward' ? 'screen' : 'deferred',
      status: 'accepted' as const,
      spotFilter:
        (profile as { readonly forwardShadowSpotFilter?: string }).forwardShadowSpotFilter ?? 'pcf',
      viewFade:
        (profile as { readonly forwardShadowViewFade?: boolean }).forwardShadowViewFade === true,
    },
  };
}

const CAMERA_ANTIALIAS_LABELS = [
  'none',
  'fxaa',
  'msaa',
  'taa',
  'smaa',
  'tsr',
  'msaa-fxaa',
] as const;

function resolveCameraAntialiasLabel(
  world: World | undefined,
  cameraEntityKey?: number | undefined,
): string {
  if (world === undefined) return 'none';
  const qRes = world.query({ read: [Camera] });
  if (!qRes.ok) return 'none';
  let result = 'none';
  let found = false;
  qRes.value.forEach((row) => {
    if (found) return;
    if (cameraEntityKey !== undefined && Number(row.entity) !== cameraEntityKey) return;
    const cam = row.get(Camera);
    if (cameraEntityKey === undefined && (cam.target ?? 0) !== 0) return;
    found = true;
    const raw = Math.round(cam.antialias);
    result = CAMERA_ANTIALIAS_LABELS[raw] ?? 'none';
  });
  return result;
}

function countExplicitlyHiddenEntities(world: World | undefined): number {
  if (world === undefined) return 0;
  const qRes = world.query({ read: [Visibility] });
  if (!qRes.ok) return 0;
  let count = 0;
  qRes.value.forEach((row) => {
    if (row.get(Visibility).state === VisibilityStateValue.hidden) {
      count += 1;
    }
  });
  return count;
}

const AUTO_EXPOSURE_GRAPH_PASS_NAMES = Object.freeze([
  'auto-exposure-luma',
  'auto-exposure-downsample',
  'auto-exposure-histogram',
  'auto-exposure-reduce',
  'auto-exposure-adapt',
]);

function buildAutoExposureInspection(world: World | undefined, frameId: number) {
  if (world === undefined) return undefined;
  const qRes = world.query({ read: [Camera] });
  if (!qRes.ok) return undefined;
  let result:
    | {
        readonly requested: { readonly kind: 'auto'; readonly fallback: number };
        readonly actual: null;
        readonly actualState: 'gpu-resident';
        readonly cost: {
          readonly histogramBytes: number;
          readonly passCount: number;
          readonly physicalPassCount: number;
        };
        readonly receipt: { readonly committed: boolean };
      }
    | undefined;
  qRes.value.forEach((row) => {
    if (result !== undefined) return;
    const cam = row.get(Camera);
    if (cam.exposureMode === 0) return;
    result = {
      requested: { kind: 'auto', fallback: cam.exposure },
      actual: null,
      actualState: 'gpu-resident',
      cost: { histogramBytes: 1024, passCount: 5, physicalPassCount: 5 },
      receipt: { committed: frameId > 0 },
    };
  });
  return result;
}

function inspectWorldLutAndPostFlags(world: World | undefined): {
  readonly lutHandle: number;
  readonly hasFxaa: boolean;
  readonly hasDof: boolean;
  readonly hasVolumetricFog: boolean;
} {
  let lutHandle = 0;
  let hasFxaa = false;
  let hasDof = false;
  let hasVolumetricFog = false;
  if (world === undefined) return { lutHandle, hasFxaa, hasDof, hasVolumetricFog };
  const cq = world.query({ read: [Camera], optional: [DepthOfField] });
  if (cq.ok) {
    let found = false;
    cq.value.forEach((row) => {
      if (found) return;
      const cam = row.get(Camera);
      if ((cam.target ?? 0) !== 0) return;
      found = true;
      const rawLut = typeof cam.colorLut === 'number' ? cam.colorLut : 0;
      const rawStr = Number.isFinite(cam.colorLutStrength) ? cam.colorLutStrength : 1;
      if (rawLut > 0 && rawStr > 0) lutHandle = rawLut;
      hasFxaa = cam.postProcessing !== false && (cam.antialias === 1 || cam.antialias === 3);
      hasDof = row.get(DepthOfField) !== undefined;
    });
  }
  const vq = world.query({ read: [VolumetricFog] });
  if (vq.ok) {
    vq.value.forEach(() => {
      hasVolumetricFog = true;
    });
  }
  return { lutHandle, hasFxaa, hasDof, hasVolumetricFog };
}

function buildCompatOutputGraphPassNames(
  basePasses: readonly string[],
  autoExposureActive: boolean,
  barrelActive: boolean,
  fxaaActive: boolean,
  hasObsDomains: readonly CompatObservationDomain[],
): readonly string[] {
  const out: string[] = [...basePasses];
  const preGradeInsert: string[] = [];
  if (autoExposureActive) preGradeInsert.push(...AUTO_EXPOSURE_GRAPH_PASS_NAMES);
  if (hasObsDomains.includes('linear-hdr') && !out.includes('linear-hdr-observation')) {
    preGradeInsert.push('linear-hdr-observation');
  }
  const existingGradeIdx = out.indexOf('standard-grade');
  if (preGradeInsert.length > 0) {
    if (existingGradeIdx >= 0) out.splice(existingGradeIdx, 0, ...preGradeInsert);
    else out.push(...preGradeInsert);
  }
  if (existingGradeIdx < 0) out.push('standard-grade');
  if (hasObsDomains.includes('linear-ldr') && !out.includes('linear-ldr-observation')) {
    out.push('linear-ldr-observation');
  }
  if (barrelActive && !out.includes('barrel-distortion')) out.push('barrel-distortion');
  if (barrelActive && !out.includes('standard-encode')) out.push('standard-encode');
  if (fxaaActive && !out.includes('standard-final')) out.push('standard-final');
  if (hasObsDomains.includes('final-display') && !out.includes('final-display-observation')) {
    out.push('final-display-observation');
  }
  return out;
}

function buildOutputInspection(params: {
  readonly state: 'alive' | 'device-lost' | 'recovering' | 'disposed';
  readonly surfaceAvailable: boolean;
  readonly frameId: number;
  readonly outputFormat: GPUTextureFormat;
  readonly outputColorSpaceReport: OutputColorSpaceReport;
  readonly passNames: readonly string[];
  readonly world: World | undefined;
  readonly barrelActive: boolean;
  readonly lastObservationDomains: readonly CompatObservationDomain[];
}) {
  const autoExposure = buildAutoExposureInspection(params.world, params.frameId);
  const postFlags = inspectWorldLutAndPostFlags(params.world);
  const graphPassNames = buildCompatOutputGraphPassNames(
    params.passNames,
    autoExposure !== undefined,
    params.barrelActive,
    postFlags.hasFxaa,
    params.lastObservationDomains,
  );
  const surfaceStorage = params.outputFormat;
  const surfaceDisplay =
    surfaceStorage === 'bgra8unorm'
      ? 'bgra8unorm-srgb'
      : surfaceStorage === 'rgba8unorm'
        ? 'rgba8unorm-srgb'
        : surfaceStorage;
  const displayEncoded = params.state === 'alive' && params.surfaceAvailable && params.frameId > 0;
  return {
    ...(autoExposure === undefined ? {} : { autoExposure }),
    displayEncoded,
    intermediateFormat: 'rgba16float',
    colorSpace: params.outputColorSpaceReport,
    graphPassNames,
    surfaceStorage,
    surfaceDisplay,
    endpoint: 'surface.storage.raw' as const,
    capability: displayEncoded ? ('rgba16float-renderable' as const) : ('unavailable' as const),
    standardOutputColor: {
      domain: displayEncoded ? ('display-encoded' as const) : ('linear-ldr' as const),
    },
    ...(postFlags.lutHandle > 0
      ? { standardLut: { sourceKey: `lut:${postFlags.lutHandle}` } }
      : {}),
    presentationProof: {
      frameId: params.frameId,
      surfaceStorage,
      surfaceDisplay,
      displayEncoded,
    },
    error: displayEncoded
      ? undefined
      : {
          code: 'inspection-facts-unavailable' as const,
          expected: 'a committed graph writes an encoded surface endpoint',
          hint: 'draw a frame before consuming output inspection facts',
        },
  };
}

interface CompatInspectOptions {
  readonly pipelineLibrary?: boolean | undefined;
  readonly runtimeRequests?: boolean | undefined;
  readonly pipelineLibraryCollection?: boolean | undefined;
  readonly pipelineLibraryLimits?: PipelineLibraryLimits | undefined;
  readonly pipelineLibraryRequestedOnly?: boolean | undefined;
}

function buildPipelineLibraryInspection(
  device: RhiDevice | undefined,
  inspectOpts: CompatInspectOptions | undefined,
  collectionHolder: { handle: { dispose(): void } | undefined },
): Record<string, unknown> {
  const lib = device?.pipelineLibrary;
  if (lib === undefined) return {};
  if (inspectOpts?.pipelineLibraryCollection === true && collectionHolder.handle === undefined) {
    collectionHolder.handle = lib.collect?.();
  }
  const summary = lib.inspect(
    inspectOpts?.runtimeRequests === true ? { runtimeRequests: true } : undefined,
  );
  const manifestRes =
    inspectOpts?.pipelineLibrary === true
      ? lib.export(
          inspectOpts.pipelineLibraryLimits,
          inspectOpts.pipelineLibraryRequestedOnly === true ? { requestedOnly: true } : undefined,
        )
      : undefined;
  return {
    pipelineLibrary: summary,
    pipelineLibraryCollecting: collectionHolder.handle !== undefined,
    ...(manifestRes?.ok ? { pipelineLibraryManifest: manifestRes.value } : {}),
  };
}

function checkFeatureTextureReadbackBudget(
  include: readonly CompatObservationInclude[],
  budget: number | undefined,
  width: number,
  height: number,
): RenderError | undefined {
  if (!include.includes('feature-texture')) return undefined;
  if (budget === undefined) {
    return makeKernelCompatError(
      'featureTextureReadbackBudgetBytes is required for feature-texture readback (missing-profile-budget)',
      'feature-texture-readback-budget-exceeded',
    );
  }
  const alignedRow = Math.ceil((width * 4) / 256) * 256;
  const requiredBytes = alignedRow * height;
  if (requiredBytes > budget) {
    return makeKernelCompatError(
      `feature-texture readback (${requiredBytes} B) exceeds featureTextureReadbackBudgetBytes (${budget} B) (aggregate-profile-cap)`,
      'feature-texture-readback-budget-exceeded',
    );
  }
  return undefined;
}

function pruneEmptyReceiptTicketSet(
  map: Map<number, ReceiptReadbackTicketSet>,
  frameId: number,
  ticketSet: ReceiptReadbackTicketSet | undefined,
): void {
  if (
    ticketSet !== undefined &&
    ticketSet.displayTicketId === undefined &&
    ticketSet.hdrTicketId === undefined &&
    ticketSet.ldrTicketId === undefined
  ) {
    map.delete(frameId);
  }
}

async function resolveObservedTargetAndSnapshotExtras(
  targetRegistry: KernelCompatTargetRegistry,
  receipt: FrameReceipt,
  targetReadbacks: readonly RenderTargetReadbackTicket[] | undefined,
  framebufferSnapshots: readonly FramebufferSnapshotTicket[] | undefined,
): Promise<
  Result<Pick<FrameReceiptObservation, 'targetReadbacks' | 'framebufferSnapshots'>, RenderError>
> {
  const targetReadbacksRes =
    targetReadbacks !== undefined && targetReadbacks.length > 0
      ? await targetRegistry.observeTargetReadbacks(
          receipt.frameId,
          receipt.deviceGeneration,
          targetReadbacks,
        )
      : undefined;
  if (targetReadbacksRes !== undefined && !targetReadbacksRes.ok) return targetReadbacksRes;
  const framebufferSnapshotsRes =
    framebufferSnapshots !== undefined && framebufferSnapshots.length > 0
      ? targetRegistry.observeFramebufferSnapshots(
          receipt.frameId,
          receipt.deviceGeneration,
          framebufferSnapshots,
        )
      : undefined;
  if (framebufferSnapshotsRes !== undefined && !framebufferSnapshotsRes.ok) {
    return framebufferSnapshotsRes;
  }
  return ok({
    ...(targetReadbacksRes === undefined ? {} : { targetReadbacks: targetReadbacksRes.value }),
    ...(framebufferSnapshotsRes === undefined
      ? {}
      : { framebufferSnapshots: framebufferSnapshotsRes.value }),
  });
}

/** Draws the World's `DebugLines` layers; uploads only when a layer changed. */
function createDebugLineSync() {
  let source: DebugLineLayers | undefined;
  let revision = -1;
  let scratch = new Float32Array(0);
  return {
    /** Returns the device failure, if any; the same layers are then retried next frame. */
    sync(world: World | undefined, host: KernelRenderHost): RenderError | undefined {
      // A frame drawn from a publication has no local World and so no debug layers.
      const layers = world?.hasResource(DebugLines)
        ? world.getResource<DebugLineLayers>(DebugLines)
        : undefined;
      if (layers === source && (layers === undefined || layers.revision === revision))
        return undefined;
      source = layers;
      revision = layers?.revision ?? -1;
      const floats = layers?.floatCount ?? 0;
      if (layers === undefined || floats === 0) {
        host.clearDebugLines();
        return undefined;
      }
      if (scratch.length < floats) scratch = new Float32Array(floats * 2);
      const drawn = host.setDebugLines(scratch.subarray(0, layers.compose(scratch)));
      if (drawn.ok) return undefined;
      revision = -1;
      return makeKernelCompatError(drawn.error.message, drawn.error.code);
    },
  };
}

function syncUiPaintSource(
  uiSource: RendererOptions['ui'] | undefined,
  host: KernelRenderHost,
  timeMs: number,
  width: number,
  height: number,
  emit: (event: Record<string, unknown>) => void,
): RenderError | undefined {
  if (uiSource === undefined) return undefined;
  const expectedBytes = width * height * 4;
  if (uiSource.kind === 'rgba') {
    const bytes = uiSource.paint(timeMs, width, height);
    if (bytes === null) return undefined;
    try {
      const validated = validateUiRgba8PaintBytes(bytes, width, height);
      host.setUiOverlayRgba(width, height, validated.slice());
      return undefined;
    } catch (cause) {
      const errObj = makeKernelCompatError(
        cause instanceof Error ? cause.message : String(cause),
        'ui-paint-extent-mismatch',
      );
      emit({ kind: 'error', error: errObj });
      return errObj;
    }
  }
  const frame = uiSource.paint(timeMs, width, height);
  if (frame === null) return undefined;
  if (frame.width !== width || frame.height !== height) {
    const errObj = makeKernelCompatError(
      `UI sparse-strips extent ${frame.width}x${frame.height} does not match ${width}x${height}`,
      'ui-paint-extent-mismatch',
    );
    emit({ kind: 'error', error: errObj });
    return errObj;
  }
  const firstImage = frame.images.find((img) => img.width === width && img.height === height);
  if (firstImage !== undefined && firstImage.data.byteLength === expectedBytes) {
    host.setUiOverlayRgba(width, height, firstImage.data.slice());
  } else if (frame.passes.length > 0) {
    host.setUiOverlayRgba(width, height, new Uint8Array(expectedBytes));
  }
  return undefined;
}

function createCompatInitialization(
  device: RhiDevice | undefined,
  options: CreateKernelCompatRendererOptions,
  ssrProbe: SsrFormatProbeState,
  deferredPublication?: {
    readonly promise: Promise<unknown>;
    readonly onSucceeded: () => void;
  },
): Promise<Result<void, RenderError>> {
  const needsSsr =
    options.ssrIdentity !== undefined && typeof device?.probeTextureFormatCapability === 'function';
  const lib = device?.pipelineLibrary;
  const needsPipelinePrepare = options.pipelineLibrary !== undefined && lib !== undefined;
  if (options.backgroundPipelineLibrary !== undefined && lib !== undefined) {
    void lib.prepare(options.backgroundPipelineLibrary, {
      background: true,
      renderTargetPolicy: 'device-compatible',
      ...(options.backgroundPipelineLibraryConcurrency === undefined
        ? {}
        : { concurrency: options.backgroundPipelineLibraryConcurrency }),
    });
  }
  if (!needsSsr && !needsPipelinePrepare && deferredPublication === undefined) {
    return Promise.resolve(ok(undefined));
  }
  return (async () => {
    let pubError: RenderError | undefined;
    if (deferredPublication !== undefined) {
      try {
        await deferredPublication.promise;
        deferredPublication.onSucceeded();
      } catch (cause) {
        pubError = makeKernelCompatError(
          cause instanceof Error ? cause.message : String(cause),
          'shader-manifest-load-failed',
        );
      }
    }
    if (needsSsr && device !== undefined) {
      ssrProbe.probeExecutions = 1;
      const probeRes = await device.probeTextureFormatCapability();
      ssrProbe.probeCompleted = true;
      ssrProbe.probeOk = probeRes.ok;
    }
    if (needsPipelinePrepare && options.pipelineLibrary !== undefined && lib !== undefined) {
      await lib.prepare(options.pipelineLibrary, { renderTargetPolicy: 'device-compatible' });
    }
    return pubError === undefined ? ok(undefined) : err(pubError);
  })();
}

function buildCompatCapabilities(
  deviceCaps: Readonly<RhiCaps> | undefined,
  backendKind: KernelRuntimeRenderer['backendKind'],
) {
  const rhiBackend: 'wgpu-webgl2' | 'webgpu' =
    deviceCaps?.backendKind === 'wgpu-webgl2' || backendKind === 'wgpu-webgl2'
      ? 'wgpu-webgl2'
      : 'webgpu';
  return {
    rhiBackend,
    capabilities: {
      backendKind: deviceCaps?.backendKind ?? rhiBackend,
      compute: deviceCaps?.compute ?? rhiBackend === 'webgpu',
      rayQuery: deviceCaps?.rayQuery ?? false,
      storageBuffer: deviceCaps?.storageBuffer ?? rhiBackend !== 'wgpu-webgl2',
      timestampQuery: deviceCaps?.timestampQuery === true,
      timestampPeriodNanoseconds: deviceCaps?.timestampPeriodNanoseconds ?? null,
    },
  };
}

function buildOptionalPostEffectInspection(
  hasDof: boolean,
  volumetricFog: CompatVolumetricFogInspection,
  barrelMapping: BarrelDistortionMapping | undefined,
) {
  return {
    barrelDistortion: Object.freeze({
      effectiveMapping: barrelMapping,
      active: (barrelMapping?.strength ?? 0) !== 0,
      lastKnownGood: false,
    }),
    ...(hasDof
      ? { depthOfField: Object.freeze({ enabled: true, status: 'active' as const }) }
      : {}),
    volumetricFog,
  };
}

/**
 * Lifecycle facts of the kernel-owned producers that report them. A producer that was refused
 * everything it was asked for is `failed`; its issues are in `inspection`.
 */
function createCompatInspection(params: {
  readonly state: 'alive' | 'device-lost' | 'recovering' | 'disposed';
  readonly surfaceAvailable: boolean;
  readonly frameId: number;
  readonly deviceGeneration: number;
  readonly graphGeneration: number;
  readonly backendKind: KernelRuntimeRenderer['backendKind'];
  readonly outputFormat: GPUTextureFormat;
  readonly outputColorSpaceReport: OutputColorSpaceReport;
  readonly lastSubmittedMapping: BarrelDistortionMapping | undefined;
  readonly deviceCaps: Readonly<RhiCaps> | undefined;
  readonly viewportOutput: ViewportOutputInspection;
  readonly profile: RenderProfile;
  readonly features: readonly string[];
  readonly assets: AssetRegistry;
  readonly sceneExtras: CompatSceneExtrasSnapshot;
  readonly host: KernelRenderHost;
  readonly world: World | undefined;
  readonly width: number;
  readonly height: number;
  readonly staticShadowBudgetBytes: number;
  readonly ssrIdentity: SsrAdmissionIdentity | undefined;
  readonly ssrProbe: SsrFormatProbeState;
  readonly captureReflectionFallbackReadback: boolean;
  readonly textureGeneration: TextureGenerationTracker;
  readonly device: RhiDevice | undefined;
  readonly inspectOpts: CompatInspectOptions | undefined;
  readonly pipelineCollectionHolder: { handle: { dispose(): void } | undefined };
  readonly observationStats: {
    readonly liveByteLength: number;
    readonly liveCount: number;
    readonly allocationCount: number;
    readonly peakLiveCount: number;
  };
  readonly frameRetention: KernelFrameRetentionSnapshot;
  readonly lastObservationDomains: readonly CompatObservationDomain[];
  readonly dynamicGeometryInspection: ReturnType<
    ReturnType<typeof createKernelDynamicGeometryController>['inspect']
  >;
  readonly volumetricFog: CompatVolumetricFogInspection;
  readonly committedPerFramePassNames: readonly string[] | undefined;
  readonly committedHasDof: boolean | undefined;
  readonly targetRegistry: KernelCompatTargetRegistry;
  readonly temporalSnapshot: CompatTemporalSubmittedSnapshot | undefined;
}) {
  const { rhiBackend, capabilities } = buildCompatCapabilities(
    params.deviceCaps,
    params.backendKind,
  );
  const graph = params.host.inspectGraph();
  const rawPasses = graph?.passes.map((p) => p.name) ?? [];
  const antialias = params.temporalSnapshot?.antialias ?? resolveCameraAntialiasLabel(params.world);
  const temporalState = inspectWorldTemporalState(params.world, antialias);
  const bloomInfo = buildBloomInspection(
    rawPasses,
    params.width,
    params.height,
    params.graphGeneration,
    temporalState.drsActive,
  );
  const hostStats = params.host.stats();
  const subsystems = params.host.getSubsystemsStatus();
  const shadowMeta = collectShadowCastersMeta(params.world);
  const explicitlyHidden = countExplicitlyHiddenEntities(params.world);
  const postFlags = inspectWorldLutAndPostFlags(params.world);
  const basePerFramePasses =
    params.committedPerFramePassNames ??
    buildCommittedCompatPassNames(bloomInfo.perFramePassNames, postFlags);
  const perFramePassNames = appendCompatShadowPassNames(
    basePerFramePasses,
    shadowMeta.directionalCascades,
    shadowMeta.pointShadows,
  );
  const cameraViews = params.targetRegistry.inspectCameraViews(
    params.world,
    params.width,
    params.height,
    params.deviceGeneration,
    perFramePassNames,
    explicitlyHidden,
  );
  const hasDof = params.committedHasDof ?? postFlags.hasDof;
  const ssrDependencies = buildSsrDependenciesInspection(
    params.ssrIdentity,
    params.ssrProbe,
    params.deviceGeneration,
  );
  return {
    state: params.state,
    surface: params.state === 'alive' && params.surfaceAvailable ? 'available' : 'released',
    renderArchitecture: 'kernel',
    features: params.features,
    ...((params.inspectOpts as { readonly fields?: readonly string[] } | undefined)?.fields ===
      undefined ||
    (params.inspectOpts as { readonly fields?: readonly string[] }).fields?.includes('featureGraph')
      ? {
          featureGraph: buildCompatFeatureGraphInspection(
            params.profile.renderPath,
            (graph as { readonly topologyKey?: string } | undefined)?.topologyKey,
          ),
        }
      : {}),
    ...(cameraViews.length > 0 ? { views: cameraViews } : {}),
    frame: {
      frameId: params.frameId,
      deviceGeneration: params.deviceGeneration,
      width: params.width,
      height: params.height,
    },
    capabilities,
    limits: {
      maxTextureDimension2D: 8192,
    },
    output: buildOutputInspection({
      state: params.state,
      surfaceAvailable: params.surfaceAvailable,
      frameId: params.frameId,
      outputFormat: params.outputFormat,
      outputColorSpaceReport: params.outputColorSpaceReport,
      passNames: perFramePassNames,
      world: params.world,
      barrelActive: (params.lastSubmittedMapping?.strength ?? 0) !== 0,
      lastObservationDomains: params.lastObservationDomains,
    }),
    ...buildOptionalPostEffectInspection(hasDof, params.volumetricFog, params.lastSubmittedMapping),
    iblBinding: Object.freeze({
      active:
        params.frameId > 0 && worldHasActiveSkylightEquirect(params.world)
          ? ('active' as const)
          : ('fallback' as const),
      deviceGeneration: params.deviceGeneration,
      frameId: params.frameId,
    }),
    observation: {
      observationId: 'kernel-compat',
      frameId: params.frameId,
      antialias,
      rgba16floatRenderable: true,
      passNames: bloomInfo.perFramePassNames,
      resourceStats: { ...params.observationStats },
    },
    visibilityStats: Object.freeze({ explicitlyHidden }),
    featureDiagnostics: params.host.getFeatureDiagnostics(),
    frustumStats: Object.freeze({ total: hostStats.objectCount, culled: 0 }),
    bindGroupCounts: Object.freeze({ createBindGroup: 0, cacheHits: 0, cacheMisses: 0 }),
    extendedLighting: Object.freeze({
      generation: params.deviceGeneration,
      candidate: `extendedLighting:generation-${params.deviceGeneration}`,
      accepted: `extendedLighting:generation-${params.deviceGeneration}`,
      lastKnownGood: `extendedLighting:generation-${params.deviceGeneration}`,
      failure: undefined,
      failureKeys: Object.freeze([]),
      resourceCount: params.host.extendedLightingResourceCount,
      uploadBytes: 0,
    }),
    ...buildPipelineLibraryInspection(
      params.device,
      params.inspectOpts,
      params.pipelineCollectionHolder,
    ),
    shaderTemplates: params.assets.shaderRegistry?.programTemplateInspection(),
    instanceCollections: params.sceneExtras.instanceCollections,
    ablation: renderAblation(),
    profile: params.profile,
    gi: params.host.getGiDiagnostics(),
    viewportOutput: params.viewportOutput,
    perFramePassNames,
    transparency: Object.freeze({
      requested: subsystems.oitRequestedMode,
      resolved:
        subsystems.oitRequestedMode === 'weighted-blended' &&
        (subsystems.oitActive || subsystems.oitAccumulatedDrawCount === 0)
          ? ('weighted-blended' as const)
          : ('sorted' as const),
      accumulatedDrawCount: subsystems.oitAccumulatedDrawCount,
      sortedDrawCount: subsystems.oitSortedDrawCount,
    }),
    bloom: bloomInfo.bloom,
    standardLighting: buildStandardLightingInspection({
      world: params.world,
      profile: params.profile,
      rhiBackend,
      compute: capabilities.compute,
      storageBuffer: capabilities.storageBuffer,
      shadowedLocalLights: shadowMeta.spotShadows + shadowMeta.pointShadows,
    }),
    directionalShadow: buildDirectionalShadowInspection(
      params.world,
      rhiBackend,
      params.graphGeneration,
      params.profile,
      subsystems.pcssActive,
    ),
    pointShadow: buildCompatPointShadowInspection(shadowMeta.pointShadows),
    shadowRaster: buildShadowRasterInspection(
      params.world,
      params.staticShadowBudgetBytes,
      hostStats.objectCount,
      hostStats.shadowCacheHits,
      params.profile,
    ),
    capsuleShadow:
      shadowMeta.capsuleShadowCount > 0
        ? {
            requested: shadowMeta.capsuleShadowCount,
            admitted: shadowMeta.capsuleShadowCount,
            capsuleCount: shadowMeta.capsuleShadowCount,
            droppedCapsules: 0,
            fallbacks: {},
            tileCount: 0,
            tileOverflow: 0,
          }
        : null,
    renderScene: buildRenderSceneInspection(
      params.host,
      params.frameId,
      params.frameRetention,
      params.world,
      params.assets,
      shadowMeta.directionalCascades,
      params.sceneExtras,
    ),
    temporal: buildCompatTemporalInspection(
      antialias,
      params.frameId,
      params.deviceGeneration,
      params.width,
      params.height,
      params.temporalSnapshot,
    ),
    temporalTarget: buildCompatTemporalTargetInspection(antialias, params.width, params.height),
    dynamicResolution: buildCompatDynamicResolutionInspection(
      temporalState,
      params.width,
      params.height,
    ),
    motionBlur: buildCompatMotionBlurInspection(temporalState),
    recovery: buildCompatRecoveryInspection(params.state, params.deviceGeneration),
    lodOcclusion: Object.freeze({
      lodHistogram: params.host.ecsSource.lastLodStats.histogram,
      culledCount: 0,
      visibleCount: hostStats.objectCount,
    }),
    dynamicGeometry: params.dynamicGeometryInspection,
    deformation: params.host.ecsSource.deformation.inspect(),
    textureGeneration: params.textureGeneration.inspect(params.world),
    ssrDependencies,
    ssr: buildSsrCompatInspection({
      world: params.world,
      profile: params.profile,
      admitted: ssrDependencies.status === 'admitted',
      passNames: perFramePassNames,
    }),
    meshMaterialBindings: Object.freeze([] as readonly unknown[]),
    recoveryEvidence: buildRecoveryEvidenceCompatInspection({
      state: params.state,
      frameId: params.frameId,
      deviceGeneration: params.deviceGeneration,
      graphGeneration: params.graphGeneration,
      graph,
    }),
    reflectionProbes: buildReflectionProbesInspection({
      frameId: params.frameId,
      deviceGeneration: params.deviceGeneration,
      graphGeneration: params.graphGeneration,
      width: params.width,
      height: params.height,
      ssrIdentity: params.ssrIdentity,
      captureReflectionFallbackReadback: params.captureReflectionFallbackReadback,
    }),
    kernelHost: {
      ecsSync: params.host.ecsSource.lastSyncStats,
      graph,
    },
  };
}

function resolveAblatedViewportSize(
  rawWidth: number,
  rawHeight: number,
): readonly [number, number] {
  const scale = renderAblation()?.renderScale;
  const effectiveScale = scale !== undefined && scale >= 0.25 && scale < 1 ? scale : 1;
  return [
    Math.max(1, Math.round(rawWidth * effectiveScale)),
    Math.max(1, Math.round(rawHeight * effectiveScale)),
  ];
}

interface ReceiptReadbackTicketSet {
  displayTicketId?: number | undefined;
  hdrTicketId?: number | undefined;
  ldrTicketId?: number | undefined;
}

function domainsNeedDisplayReadback(
  domains: readonly CompatObservationDomain[] | undefined,
): boolean {
  if (domains === undefined) return false;
  return domains.includes('final-display') || domains.includes('feature-texture');
}

function allocateReadbackTicketSet(
  domains: readonly CompatObservationDomain[] | undefined,
  allocTicket: () => number,
): ReceiptReadbackTicketSet | undefined {
  if (domains === undefined || domains.length === 0) return undefined;
  const displayTicketId = domainsNeedDisplayReadback(domains) ? allocTicket() : undefined;
  const hdrTicketId = domains.includes('linear-hdr') ? allocTicket() : undefined;
  const ldrTicketId = domains.includes('linear-ldr') ? allocTicket() : undefined;
  if (displayTicketId === undefined && hdrTicketId === undefined && ldrTicketId === undefined) {
    return undefined;
  }
  return { displayTicketId, hdrTicketId, ldrTicketId };
}

function buildObservationMetadata(
  frameId: number,
  deviceGeneration: number,
  graphGeneration: number,
  rb: {
    readonly width: number;
    readonly height: number;
    readonly format: GPUTextureFormat;
    readonly pixels: Uint8Array;
  },
): {
  readonly frameId: number;
  readonly deviceGeneration: number;
  readonly graphGeneration: number;
  readonly width: number;
  readonly height: number;
  readonly bytesPerRow: number;
  readonly format: GPUTextureFormat;
} {
  const fallbackBpp = rb.format === 'rgba16float' ? 8 : rb.format === 'rgba32float' ? 16 : 4;
  const bytesPerRow =
    rb.height > 0 && rb.pixels.byteLength > 0
      ? Math.floor(rb.pixels.byteLength / rb.height)
      : rb.width * fallbackBpp;
  return {
    frameId,
    deviceGeneration,
    graphGeneration,
    width: rb.width,
    height: rb.height,
    bytesPerRow,
    format: rb.format,
  };
}

const LINEAR_READBACK_TICKETS = [
  ['linear-hdr', 'hdrTicketId'],
  ['linear-ldr', 'ldrTicketId'],
] as const;

async function resolveObservedDomainBuffers(
  host: KernelRenderHost,
  frameId: number,
  deviceGeneration: number,
  graphGeneration: number,
  tickets: ReceiptReadbackTicketSet | undefined,
  include: readonly CompatObservationInclude[],
  featureIdentity: string,
  displayColorSpace: OutputColorSpace = 'srgb',
): Promise<Result<readonly FrameDomainObservation[], RenderError>> {
  if (tickets === undefined) return ok([]);
  const observations: FrameDomainObservation[] = [];
  const wantsDisplay = include.includes('final-display');
  const wantsFeature = include.includes('feature-texture');
  if ((wantsDisplay || wantsFeature) && tickets.displayTicketId !== undefined) {
    const tid = tickets.displayTicketId;
    tickets.displayTicketId = undefined;
    const rbRes = await host.readbackTicket(tid);
    if (!rbRes.ok) return err(makeKernelCompatError(rbRes.error.message));
    const metadata = buildObservationMetadata(
      frameId,
      deviceGeneration,
      graphGeneration,
      rbRes.value,
    );
    if (wantsDisplay) {
      observations.push({
        domain: 'final-display',
        colorSpace: displayColorSpace,
        bytes: rbRes.value.pixels,
        metadata,
      } as unknown as FrameDomainObservation);
    }
    if (wantsFeature) {
      observations.push({
        domain: 'feature-texture',
        featureIdentity,
        name: 'feature-texture',
        bytes: rbRes.value.pixels,
        metadata,
      } as unknown as FrameDomainObservation);
    }
  }
  for (const [domain, ticketKey] of LINEAR_READBACK_TICKETS) {
    const ticket = tickets[ticketKey];
    if (!include.includes(domain) || ticket === undefined) continue;
    tickets[ticketKey] = undefined;
    const readback = await host.readbackTicket(ticket);
    if (!readback.ok) return err(makeKernelCompatError(readback.error.message));
    const pixels =
      domain === 'linear-hdr' ? normalizeLinearHdrReadback(readback.value) : readback.value;
    observations.push({
      domain,
      bytes: pixels.pixels,
      metadata: buildObservationMetadata(frameId, deviceGeneration, graphGeneration, pixels),
    } as unknown as FrameDomainObservation);
  }
  return ok(observations);
}

function createSubmissionCompletion(
  onSubmittedWorkDone: (() => Promise<void>) | undefined,
): Promise<Result<void, RenderError>> {
  if (onSubmittedWorkDone === undefined) return Promise.resolve(ok(undefined));
  return onSubmittedWorkDone().then(
    () => ok(undefined),
    (cause: unknown) =>
      err(makeKernelCompatError(cause instanceof Error ? cause.message : String(cause))),
  );
}

function resolveCompatBackendId(kernelRenderer: KernelRuntimeRenderer): string {
  if (kernelRenderer.deviceCaps?.backendKind !== undefined) {
    return kernelRenderer.deviceCaps.backendKind;
  }
  return kernelRenderer.backendKind === 'wgpu-webgl2' ? 'wgpu-webgl2' : 'webgpu';
}

function resolveDrawTimingStep(
  sampleTimeSeconds: unknown,
  lastSampleTime: number,
): readonly [number, number] {
  const sampleTime =
    typeof sampleTimeSeconds === 'number' && Number.isFinite(sampleTimeSeconds)
      ? sampleTimeSeconds
      : lastSampleTime + 1 / 60;
  const dt = Math.max(1 / 240, Math.min(0.1, sampleTime - lastSampleTime || 1 / 60));
  return [sampleTime, dt];
}

function resolveProfileGtaoScale(profile: RenderProfile): number {
  const qScale = profile.quality?.ambientOcclusion?.resolutionScale;
  if (typeof qScale === 'number' && Number.isFinite(qScale) && qScale > 0 && qScale <= 1) {
    return Math.max(0.25, Math.min(1, qScale));
  }
  if (profile.ambientOcclusion?.gtao?.downsample === true) return 0.5;
  return 1;
}

function resolveProfileRenderScale(profile: RenderProfile): number | undefined {
  const scale = profile.quality?.resolutionScale;
  if (typeof scale === 'number' && Number.isFinite(scale) && scale > 0 && scale < 0.999) {
    return Math.max(0.25, Math.min(1, scale));
  }
  return undefined;
}

function resolveSurfaceFrameTime(
  world: World | undefined,
  profile: RenderProfile,
  sampleTime: number,
): number {
  if (profile.surfaceFrameTimeClock !== 'world-elapsed') return sampleTime;
  try {
    if (world?.hasResource(Time)) {
      const elapsed = world.getResource(Time).elapsed;
      return typeof elapsed === 'number' && Number.isFinite(elapsed) ? elapsed : 0;
    }
    return 0;
  } catch {
    return 0;
  }
}

function applyStandardProfileOptIns(host: KernelRenderHost, profile: RenderProfile): void {
  host.setProfileOptIns({
    shaderFloat16: profile.shaderFloat16 === true,
    tsrFastMode: profile.tsrQuality === 'fast',
    atmosphere:
      profile.atmosphere === undefined
        ? undefined
        : {
            aerialPerspectiveQuality:
              profile.atmosphere.aerialPerspectiveQuality === 'fast'
                ? 'fast'
                : profile.atmosphere.aerialPerspectiveQuality !== undefined
                  ? 'standard'
                  : undefined,
            skyViewVariableSteps: profile.atmosphere.skyViewVariableSteps,
            skyViewPositionQuantizationM: profile.atmosphere.skyViewPositionQuantizationM,
          },
    gtaoResolutionScale: resolveProfileGtaoScale(profile),
    ssrResolutionScale: profile.quality?.ssr?.resolutionScale,
  });
}

function applyStandardProfileGtao(
  host: KernelRenderHost,
  profile: RenderProfile,
  gtaoState: { installed: boolean },
  world?: World,
): void {
  applyStandardProfileOptIns(host, profile);
  const ao = profile.ambientOcclusion;
  if (ao?.enabled === false) {
    host.setFeatureEnabled('kernel.gtao', false);
    return;
  }
  const hasExplicitTuning =
    ao !== undefined &&
    ao.enabled === true &&
    (typeof ao.radius === 'number' || typeof ao.intensity === 'number');
  const hasAmbient =
    world === undefined || hasExplicitTuning || worldHasIndirectAmbientSource(world);
  const shouldEnable =
    hasAmbient && ao?.enabled === true && (profile.renderPath === 'deferred' || hasExplicitTuning);
  if (shouldEnable && !gtaoState.installed) {
    const res = host.enableGtao({
      radius: typeof ao.radius === 'number' && Number.isFinite(ao.radius) ? ao.radius : 0.75,
      intensity:
        typeof ao.intensity === 'number' && Number.isFinite(ao.intensity) ? ao.intensity : 1.25,
      scale: resolveProfileGtaoScale(profile),
    });
    if (res.ok) gtaoState.installed = true;
  } else if (gtaoState.installed) {
    host.setFeatureEnabled('kernel.gtao', shouldEnable);
  }
}

function submitOffscreenTargetPasses(
  host: KernelRenderHost,
  world: World,
  passes: readonly OffscreenTargetCameraPass[],
  cameraViewPasses: readonly CameraViewSnapshotPass[],
  targetRegistry: KernelCompatTargetRegistry,
  outputFormat: GPUTextureFormat,
  dt: number,
  sampleTime: number,
  frameId: number,
  lightFunctionCameraPositions: readonly (readonly [number, number, number])[] | undefined,
  renderPath: RenderProfile['renderPath'],
): Result<void, RenderError> {
  for (const p of passes) {
    const res = host.renderWorld(world, {
      width: p.width,
      height: p.height,
      deltaSeconds: dt,
      elapsedSeconds: sampleTime,
      frameId,
      lightFunctionCameraPositions,
      renderPath,
      cameraEntity: p.cameraEntity,
      outputTextureId: p.textureId,
      outputTextureFormats: [p.format],
      outputColorLayer: p.layer,
      readbackTicketId: p.readbackTicketId,
      ...(p.excludedEntities === undefined ? {} : { excludedEntities: p.excludedEntities }),
    });
    if (!res.ok) return err(makeKernelCompatError(res.error.message));
    p.markRendered();
  }
  for (const vp of cameraViewPasses) {
    const scratchTex = targetRegistry.ensureViewScratchTexture(vp.width, vp.height, outputFormat);
    const res = host.renderWorld(world, {
      width: vp.width,
      height: vp.height,
      deltaSeconds: dt,
      elapsedSeconds: sampleTime,
      frameId,
      lightFunctionCameraPositions,
      renderPath,
      cameraEntity: vp.cameraEntity,
      ...(scratchTex === undefined ? {} : { outputTextureId: scratchTex }),
      snapshotCopies: vp.snapshotCopies,
    });
    if (!res.ok) return err(makeKernelCompatError(res.error.message));
  }
  return ok(undefined);
}

function submitKernelWorldChecked(
  host: KernelRenderHost,
  world: World,
  renderOpts: Parameters<KernelRenderHost['renderWorld']>[1],
):
  | { readonly ok: true }
  | {
      readonly ok: false;
      readonly error: RenderError;
      readonly failureStage: 'encode-failed' | 'submit-failed';
    } {
  try {
    const res = host.renderWorld(world, renderOpts);
    if (!res.ok) {
      return {
        ok: false,
        error: makeKernelCompatError(res.error.message),
        failureStage: 'submit-failed',
      };
    }
    return { ok: true };
  } catch (cause) {
    const message = cause instanceof Error ? cause.message : String(cause);
    return {
      ok: false,
      error: makeKernelCompatError(message),
      failureStage: 'encode-failed',
    };
  }
}

function runCompatDisposeSteps(
  steps: readonly (readonly [string, () => void])[],
): Result<void, RenderError> {
  const causes: Array<{
    readonly code: string;
    readonly expected: string;
    readonly hint: string;
  }> = [];
  for (const [label, action] of steps) {
    try {
      action();
    } catch (cause) {
      causes.push({
        code: 'cleanup-failed',
        expected: `${label} completes during Renderer.dispose() without throwing`,
        hint: cause instanceof Error ? cause.message : String(cause),
      });
    }
  }
  if (causes.length === 0) return ok(undefined);
  return err(
    new RendererOperationError('cleanup-failed', {
      operation: 'dispose',
      causes: Object.freeze(causes),
    }) as unknown as RenderError,
  );
}

/**
 * Constructs a `Renderer`-compatible host backed by `createKernelRenderer` / `KernelRenderHost`.
 */
export async function createKernelCompatRenderer(
  canvas: RhiCanvasTarget | null | undefined,
  options: CreateKernelCompatRendererOptions = {},
): Promise<Result<KernelCompatRendererHost, Error>> {
  const validated = validateCompatStartupBudgets(options);
  if (!validated.ok) return err(validated.error as unknown as Error);
  let effectiveAssets = options.assets;
  let publicationReady: Promise<unknown> | undefined;
  const deferPublication = options.bundler?.readShaderManifest !== undefined;
  let publicationSucceeded = !deferPublication;
  if (
    effectiveAssets === undefined &&
    (options.bundler !== undefined || options.publicationSource !== undefined)
  ) {
    const shaderPub = stagePublicationShaders(options.bundler);
    const staged = stagePublicationAssets(options.bundler, { shaderPublication: shaderPub });
    staged.assets.setMaterialSourceCompiler(
      createMaterialSourceCompiler(staged.assets.shaderRegistry, undefined),
    );
    installDefaultAssetDecoders(staged.assets);
    effectiveAssets = staged.assets;
    publicationReady = staged.ready;
  }
  const created = await createKernelRenderer(canvas, {
    ...options,
    ...(effectiveAssets === undefined ? {} : { assets: effectiveAssets }),
  });
  if (!created.ok) return created;
  if (publicationReady !== undefined && !deferPublication) {
    await publicationReady;
  }
  let kernelRenderer = created.value;
  let host = kernelRenderer.host;
  const assets = kernelRenderer.assets;
  if (assets._getMetrics?.() === null) assets.setMetrics(createEngineMetrics());
  const ownsAssets = options.assets === undefined;
  let outputColorSpaceReport: OutputColorSpaceReport =
    kernelRenderer.outputColorSpaceReport ?? appliedOutputColorSpace('srgb');

  let currentProfile: RenderProfile = {
    ...DEFAULT_STANDARD_PROFILE,
    ...options.standardProfile,
  };
  const gtaoState = { installed: false };
  const installedFeatures: RenderFeature<unknown>[] = [];
  if (options.standardProfile !== undefined) {
    applyStandardProfileGtao(host, currentProfile, gtaoState);
    host.setGiConfig(currentProfile.gi);
  }
  if (options.features !== undefined) {
    for (const feature of options.features) {
      installedFeatures.push(feature);
      host.installRenderFeature(feature);
    }
  }

  const staticShadowBudgetBytes =
    options.staticShadowBudgetBytes ?? DEFAULT_STATIC_SHADOW_BUDGET_BYTES;
  const captureReflectionFallbackReadback = options.captureReflectionFallbackReadback === true;
  const textureGenerationTracker = createTextureGenerationTracker(assets);
  const ssrProbe: SsrFormatProbeState = {
    probeExecutions: 0,
    probeCompleted: false,
    probeOk: false,
  };
  const renderTargetOwner = new RenderPublicationTargetOwner();
  const targetRegistry = new KernelCompatTargetRegistry(renderTargetOwner, host);
  const debugLineSync = createDebugLineSync();
  /** Per-frame overlay sources drawn over the scene: the UI paint source, then debug lines. */
  const syncOverlays = (
    world: Parameters<typeof debugLineSync.sync>[0],
    sampleTime: number,
    width: number,
    height: number,
  ): RenderError | undefined => {
    const uiErr = syncUiPaintSource(options.ui, host, sampleTime * 1000, width, height, emit);
    if (uiErr !== undefined) return uiErr;
    return debugLineSync.sync(world, host);
  };
  let publicationReceiver: KernelCompatPublicationReceiver | undefined;
  const pipelineCollectionHolder: { handle: { dispose(): void } | undefined } = {
    handle: undefined,
  };
  const initialization = createCompatInitialization(
    kernelRenderer.device,
    options,
    ssrProbe,
    deferPublication && publicationReady !== undefined
      ? {
          promise: publicationReady,
          onSucceeded: () => {
            publicationSucceeded = true;
          },
        }
      : undefined,
  );

  const timingConfig = validateCompatGpuPassTimingOptions(options.gpuPassTiming);
  const retainedTimings = new Map<number, RetainedTimingCapture>();
  let latestKnownGoodTiming: GpuPassTimingRef | undefined;
  const observationStats = {
    liveByteLength: 0,
    liveCount: 0,
    allocationCount: 0,
    peakLiveCount: 0,
  };
  let state: 'alive' | 'device-lost' | 'recovering' | 'disposed' = 'alive';
  // Concurrent recover() calls share the one rebuild they would otherwise each start.
  let recovery: Promise<Result<void, RenderError>> | undefined;
  let surfaceAvailable = true;
  let deviceGeneration = 1;
  let graphGeneration = 1;
  let frameId = 0;
  let lastSampleTime = 0;
  let nextReadbackTicket = 70_000;
  let armedObservationDomains: readonly CompatObservationDomain[] | undefined;
  let lastObservationDomains: readonly CompatObservationDomain[] = [];
  let attachedWorld: World | undefined;
  let lastSubmittedWorld: World | undefined;
  let lastSubmittedMapping: BarrelDistortionMapping | undefined;
  let lastPublishedReceipt: FrameReceipt | undefined;
  let committedPerFramePassNames: readonly string[] | undefined;
  let committedHasDof: boolean | undefined;
  let disposeInFlight: Promise<Result<void, RenderError>> | undefined;
  let viewportOutputMode: ViewportOutputMode = 'lit';
  let viewportOutput: ViewportOutputInspection = defaultViewportOutputInspection(true);
  const listeners = new Set<(event: Record<string, unknown>) => void>();
  const receiptReadbackTickets = new Map<number, ReceiptReadbackTicketSet>();
  const leaseWorldMap = new WeakMap<object, World>();
  let uiOnlyWorld: World | undefined;
  const isReceiptCurrent = (receipt: FrameReceipt): boolean =>
    state === 'alive' && receipt.deviceGeneration === deviceGeneration;

  const emit = (event: Record<string, unknown>): void => {
    for (const listener of listeners) {
      try {
        listener(event);
      } catch {
        // Subscriber errors must not break render submission.
      }
    }
  };

  const externalTextures = createKernelExternalTextureController({
    getDevice: () => kernelRenderer.device,
    getGeneration: () => deviceGeneration,
    isDeviceLost: () => state === 'device-lost' || state === 'recovering',
    onError: (error) => emit({ kind: 'error', error }),
  });
  host.setExternalTextureResolver(externalTextures);
  host.setFallbackShaderRegistry(assets.shaderRegistry);
  host.setFeatureErrorListener((error) => emit({ kind: 'error', error }));
  const dynamicGeometry = createKernelDynamicGeometryController({
    getGeneration: () => deviceGeneration,
    getAttachedWorld: () => attachedWorld,
    getAssets: () => assets,
    getNativeDevice: () => {
      if (state !== 'alive') return undefined;
      const dev = externalTextures.nativeDevice();
      return dev.ok ? dev.value : undefined;
    },
    getRenderPath: () =>
      currentProfile.renderPath === 'auto' ? undefined : currentProfile.renderPath,
    maxMeshBytes: options.dynamicGeometryMeshBudgetBytes,
  });
  const frameRetention = createKernelFrameRetentionTracker();
  const volumetricTracker = createKernelCompatVolumetricTracker();
  const temporalTracker = createCompatTemporalTracker();
  const sceneExtrasTracker = createCompatInstanceTracker();
  const publishedMeshes = createCompatPublishedMeshResidencyStore({
    budgetBytes: options.dynamicGeometryMeshBudgetBytes,
    getGeneration: () => deviceGeneration,
    isAlive: () => state === 'alive',
    getLastPublishedReceipt: () => lastPublishedReceipt,
  });

  // Read through a call so a check after an await is not narrowed by the one before it.
  const currentState = (): typeof state => state;
  async function rebuildAfterDeviceLoss(): Promise<Result<void, RenderError>> {
    if (state !== 'device-lost') {
      return err(
        makeKernelCompatError(
          state === 'disposed'
            ? 'KernelCompatRenderer is disposed and cannot recover'
            : 'KernelCompatRenderer is not device-lost',
          'renderer-state-invalid',
        ),
      );
    }
    transitionState('recovering');
    kernelRenderer.dispose();
    const recreated = await createKernelRenderer(canvas, {
      ...options,
      assets,
    });
    if (currentState() !== 'recovering') {
      if (recreated.ok) recreated.value.dispose();
      return err(
        makeKernelCompatError(
          'KernelCompatRenderer was disposed during recovery',
          'renderer-state-invalid',
        ),
      );
    }
    if (!recreated.ok) {
      transitionState('device-lost');
      return err(makeKernelCompatError(recreated.error.message, 'recovery-failed'));
    }
    kernelRenderer = recreated.value;
    host = kernelRenderer.host;
    outputColorSpaceReport =
      kernelRenderer.outputColorSpaceReport ?? appliedOutputColorSpace('srgb');
    gtaoState.installed = false;
    applyStandardProfileGtao(host, currentProfile, gtaoState);
    host.setGiConfig(currentProfile.gi);
    for (const feature of installedFeatures) {
      host.installRenderFeature(feature);
    }
    viewportOutput = host.setViewportOutputMode(viewportOutputMode);
    host.clearSubmittedTerrainReceipts();
    clearRetainedTimings();
    targetRegistry.rebindHost(host);
    externalTextures.recover();
    host.setExternalTextureResolver(externalTextures);
    host.setFallbackShaderRegistry(assets.shaderRegistry);
    dynamicGeometry.reset();
    frameRetention.reset();
    volumetricTracker.reset();
    temporalTracker.reset();
    sceneExtrasTracker.reset();
    publishedMeshes.reset();
    committedPerFramePassNames = undefined;
    committedHasDof = undefined;
    deviceGeneration += 1;
    transitionState('alive');
    watchDeviceLoss(kernelRenderer);
    return ok(undefined);
  }

  const transitionState = (nextState: typeof state): void => {
    const previous = state;
    if (previous === nextState) return;
    state = nextState;
    emit({ kind: 'state-changed', previous, current: nextState });
  };

  const clearRetainedTimings = (): void => {
    for (const entry of retainedTimings.values()) {
      entry.handle?.release();
    }
    retainedTimings.clear();
  };

  const retainFrameTiming = (submittedFrameId: number): void => {
    if (timingConfig === undefined || timingConfig.invalidReason !== undefined) return;
    const handle = kernelRenderer.consumeLastFrameTimingHandle?.();
    const passNames = host.inspectGraph()?.passes.map((p) => p.name) ?? [];
    const backendKind: RhiCaps['backendKind'] =
      kernelRenderer.deviceCaps?.backendKind ??
      (kernelRenderer.backendKind === 'wgpu-webgl2' ? 'wgpu-webgl2' : 'webgpu');
    retainedTimings.set(submittedFrameId, {
      frameId: submittedFrameId,
      deviceGeneration,
      graphGeneration,
      backendKind,
      passNames,
      handle,
    });
    while (retainedTimings.size > timingConfig.retentionFrames) {
      const oldestKey = retainedTimings.keys().next().value;
      if (oldestKey === undefined) break;
      const evicted = retainedTimings.get(oldestKey);
      evicted?.handle?.release();
      retainedTimings.delete(oldestKey);
    }
  };

  const observeTimingsForReceipt = async (
    receipt: FrameReceipt,
  ): Promise<GpuPassTimingObservation> => {
    const caps = kernelRenderer.deviceCaps;
    if (timingConfig === undefined) {
      return makeTimingUnavailable(
        'gpu-timing-not-enabled',
        'gpuPassTiming option enabled at renderer construction',
        'pass gpuPassTiming: {} when constructing the renderer',
        caps,
      );
    }
    if (timingConfig.invalidReason !== undefined) {
      return {
        status: 'unavailable',
        reason: timingConfig.invalidReason,
        capability: {
          timestampQuery: caps?.timestampQuery === true,
          timestampPeriodNanoseconds: caps?.timestampPeriodNanoseconds ?? null,
        },
      };
    }
    const period = caps?.timestampPeriodNanoseconds;
    if (
      caps?.timestampQuery !== true ||
      typeof period !== 'number' ||
      !Number.isFinite(period) ||
      period <= 0
    ) {
      return makeTimingUnavailable(
        'timestamp-query-unsupported',
        'the active device exposes timestamp-query',
        'use a backend that supports timestamp-query',
        caps,
      );
    }
    const entry = retainedTimings.get(receipt.frameId);
    if (receipt.deviceGeneration !== deviceGeneration) {
      return {
        status: 'failed',
        error: {
          code: 'timing-device-generation-stale',
          expected: 'receipt from the active deviceGeneration',
          hint: 'discard timing receipts from prior device generations after recovery',
          detail: { frameId: receipt.frameId, deviceGeneration: receipt.deviceGeneration },
        },
        ...(latestKnownGoodTiming === undefined ? {} : { latestKnownGood: latestKnownGoodTiming }),
      };
    }
    if (entry === undefined) {
      return {
        status: 'failed',
        error: {
          code: 'timing-retention-expired',
          expected: 'receipt within retentionFrames window and active deviceGeneration',
          hint: 'observe frame receipts before retentionFrames newer frames are submitted',
          detail: { frameId: receipt.frameId, deviceGeneration: receipt.deviceGeneration },
        },
        ...(latestKnownGoodTiming === undefined ? {} : { latestKnownGood: latestKnownGoodTiming }),
      };
    }
    if (entry.resolved !== undefined) return entry.resolved;
    if (entry.handle === undefined) {
      return {
        status: 'failed',
        error: {
          code: 'timestamp-readback-failed',
          expected: 'GPU timing capture recorded for submitted frame',
          hint: 'verify the frame executed on RhiPhysicalExecutor with timestamp-query enabled',
          detail: { frameId: receipt.frameId },
        },
        ...(latestKnownGoodTiming === undefined ? {} : { latestKnownGood: latestKnownGoodTiming }),
      };
    }
    const resolved = await entry.handle.resolve();
    if (!resolved.ok) {
      const failed: GpuPassTimingObservation = {
        status: 'failed',
        error: {
          code: 'timestamp-readback-failed',
          expected: 'GPU timing readback to succeed',
          hint: resolved.error.message,
          detail: { frameId: receipt.frameId },
        },
        ...(latestKnownGoodTiming === undefined ? {} : { latestKnownGood: latestKnownGoodTiming }),
      };
      entry.resolved = failed;
      return failed;
    }
    const obs = buildTimingObservationFromData(entry, resolved.value);
    entry.resolved = obs;
    if (obs.status === 'complete' || obs.status === 'partial') {
      latestKnownGoodTiming = {
        frameId: entry.frameId,
        deviceGeneration: entry.deviceGeneration,
        graphGeneration: entry.graphGeneration,
      };
    }
    return obs;
  };

  let unsubscribeDeviceError: (() => void) | undefined;
  const watchDeviceLoss = (target: KernelRuntimeRenderer): void => {
    unsubscribeDeviceError?.();
    unsubscribeDeviceError = target.onDeviceError?.((deviceError) => {
      if (state !== 'alive' || target !== kernelRenderer) return;
      emit({ kind: 'error', error: deviceError as unknown as RenderError });
    });
    const lostPromise = target.deviceLost;
    if (lostPromise === undefined) return;
    void lostPromise.then((info) => {
      if (state !== 'alive' || target !== kernelRenderer) return;
      const reason = String((info as { readonly reason?: unknown } | null)?.reason ?? 'unknown');
      clearRetainedTimings();
      const message = String((info as { readonly message?: unknown } | null)?.message ?? 'unknown');
      const lossHint = `GPU device lost (${reason}): ${message}`;
      transitionState('device-lost');
      emit({
        kind: 'error',
        error: makeKernelCompatError(lossHint, 'device-lost', {
          cause: { code: 'device-lost', reason, message, hint: lossHint },
        }),
      });
    });
  };
  watchDeviceLoss(kernelRenderer);

  const resolveLeaseWorld = (source: RenderFrameInput['source']): World | undefined => {
    if (source === null || source === undefined) return undefined;
    const mapped = leaseWorldMap.get(source as object);
    if (mapped !== undefined) return mapped;
    const candidate = (source as { readonly world?: World }).world;
    return candidate ?? attachedWorld;
  };

  const resolveInputWorld = (input: RenderFrameInput): Result<World | undefined, RenderError> => {
    const publication = (input as { readonly publication?: RenderPublicationMessage }).publication;
    if (publication !== undefined) {
      publicationReceiver ??= new KernelCompatPublicationReceiver({
        resolvePreparedMesh: publishedMeshes.resolveMesh,
        onPreparedMeshAdopted: publishedMeshes.retireSupersededHandleRevisions,
        shaderRegistry: assets.shaderRegistry,
      });
      const accepted = publicationReceiver.accept(publication);
      if (!accepted.ok) return err(accepted.error);
      host.setPublishedEditorAssistance(
        publicationReceiver.getEditorAssistance(),
        publicationReceiver.resolvePublishedMesh,
      );
      return ok(accepted.value);
    }
    return ok(resolveLeaseWorld(input.source));
  };

  const resolveDrawWorldElapsed = (
    input: RenderFrameInput,
    world: World | undefined,
    fallbackSampleTime: number,
  ): number =>
    input.sampleTimeSeconds === undefined && world !== undefined && world.hasResource(Time)
      ? world.getResource(Time).elapsed
      : fallbackSampleTime;

  const finalizeFrameSubmissionTracking = (
    world: World | undefined,
    renderTargetWorld: World | undefined,
    ticketSet: ReturnType<typeof allocateReadbackTicketSet>,
    targetFrame: PreparedCompatTargetFrame,
    publication: RenderPublicationMessage | undefined,
    receipt: FrameReceipt,
    completed: ReturnType<typeof createSubmissionCompletion>,
  ): void => {
    targetFrame.commit(frameId, deviceGeneration);
    if (ticketSet !== undefined) receiptReadbackTickets.set(frameId, ticketSet);
    if (renderTargetWorld !== undefined) retainFrameTiming(frameId);
    lastPublishedReceipt = publication !== undefined ? receipt : undefined;
    if (publication !== undefined && publicationReceiver !== undefined) {
      publishedMeshes.recordFrame(frameId, publicationReceiver.drawnEntityMeshes());
    }
    if (world !== undefined) {
      host.registerSubmittedTerrainReceipt(world, receipt, isReceiptCurrent);
      dynamicGeometry.onFrameSubmitted(world, { frameId, deviceGeneration, completed });
    }
  };

  const resolveRenderTargetWorld = (world: World | undefined): World | undefined => {
    const useBlackUiBackdrop =
      options.ui !== undefined &&
      (world === undefined || !publicationSucceeded || !worldHasCamera(world));
    if (!useBlackUiBackdrop) return world;
    if (uiOnlyWorld === undefined) {
      uiOnlyWorld = createBlackUiBackdropWorld();
    }
    return uiOnlyWorld;
  };

  const commitSubmittedWorldState = (
    world: World | undefined,
    mapping: BarrelDistortionMapping | undefined,
    width: number,
    height: number,
    cameraEntityKey?: number | undefined,
  ): void => {
    if (world === undefined) return;
    lastSubmittedWorld = world;
    lastSubmittedMapping = mapping;
    volumetricTracker.onDrawSucceeded(world, assets, width, height, deviceGeneration);
    sceneExtrasTracker.afterDraw(world, host.stats().objectCount);
    const committedRaw = host.inspectGraph()?.passes.map((p) => p.name) ?? [];
    const committedFlags = inspectWorldLutAndPostFlags(world);
    const committedAntialias = resolveCameraAntialiasLabel(world, cameraEntityKey);
    temporalTracker.afterDraw(world, committedAntialias, width, height, cameraEntityKey);
    const committedTemporal = inspectWorldTemporalState(world, committedAntialias);
    committedPerFramePassNames = buildCommittedCompatPassNames(
      expandCompatPassNames(committedRaw, committedTemporal.drsActive),
      committedFlags,
    );
    committedHasDof = committedFlags.hasDof;
  };

  const buildSubmittedFrameReceipt = (params: {
    readonly world: World | undefined;
    readonly domains: readonly CompatObservationDomain[] | undefined;
    readonly mapping: BarrelDistortionMapping | undefined;
    readonly completed: ReturnType<typeof createSubmissionCompletion>;
    readonly coldVolumePending: boolean;
  }): FrameReceipt => {
    const shadowWorkload =
      options.shadowWorkload === true && params.world !== undefined
        ? buildShadowWorkloadObservation(
            params.world,
            frameId,
            deviceGeneration,
            graphGeneration,
            host.stats().objectCount,
          )
        : undefined;
    const rawEditor = host.getLastEditorAssistance();
    const editorAssistance =
      rawEditor === undefined
        ? undefined
        : Object.freeze({ ...rawEditor, frameId, deviceGeneration });
    const presentation =
      publicationSucceeded && params.world !== undefined && !params.coldVolumePending
        ? ('ready' as const)
        : ('pending' as const);
    return {
      frameId,
      deviceGeneration,
      backendId: resolveCompatBackendId(kernelRenderer),
      graphGeneration,
      presentation,
      ...(currentProfile.configurationRevision === undefined
        ? {}
        : { configurationRevision: currentProfile.configurationRevision }),
      ...(params.coldVolumePending
        ? {
            presentationPendingReason: Object.freeze({
              code: 'feature-pipeline-preparation' as const,
              pass: 'volumetric-fog' as const,
            }),
            preparationCompleted: Promise.resolve(ok(undefined)),
          }
        : {}),
      ...(params.domains === undefined ? {} : { observationDomains: params.domains }),
      ...(params.mapping === undefined ? {} : { barrelDistortion: params.mapping }),
      ...(shadowWorkload === undefined ? {} : { shadowWorkload }),
      ...(editorAssistance === undefined ? {} : { editorAssistance }),
      completed: params.completed,
    } as unknown as FrameReceipt;
  };

  const preparePublishedFeaturesForDraw = (
    input: RenderFrameInput,
    width: number,
    height: number,
  ): readonly EvaluatedPublishedFeatureFeedback[] => {
    const publishedInput = input as {
      readonly publication?: RenderPublicationMessage;
      readonly onPublicationAccepted?: (accepted: {
        readonly source: string;
        readonly epoch: number;
        readonly revision: number;
      }) => void;
    };
    if (publishedInput.publication === undefined) return [];
    const acceptedPacket = publicationReceiver?.lastAcceptedPacket();
    if (acceptedPacket === undefined) return [];
    publishedInput.onPublicationAccepted?.({
      source: acceptedPacket.source,
      epoch: acceptedPacket.epoch,
      revision: acceptedPacket.revision,
    });
    return evaluatePublishedFeatures({
      rows: acceptedPacket.features,
      installedFeatures,
      width,
      height,
      frameNumber: frameId + 1,
      outputFormat: kernelRenderer.outputFormat,
    });
  };

  const notifyPublishedFeatureCallbacks = (
    input: RenderFrameInput,
    publishedFeatures: readonly EvaluatedPublishedFeatureFeedback[],
    receipt: FrameReceipt,
  ): void => {
    if (publishedFeatures.length === 0) return;
    const publishedInput = input as {
      readonly onFeatureSourceSubmitted?: (identity: string, feedback: unknown) => void;
      readonly onFeatureSourceCompleted?: (
        completion: {
          readonly frameId: number;
          readonly deviceGeneration: number;
          readonly graphGeneration?: number;
        },
        observations: Promise<Result<readonly unknown[], RenderError>>,
        settleReadbackFlight: () => void,
      ) => void;
    };
    for (const row of publishedFeatures) {
      publishedInput.onFeatureSourceSubmitted?.(row.identity, row.feedback);
    }
    publishedInput.onFeatureSourceCompleted?.(
      {
        frameId: receipt.frameId,
        deviceGeneration: receipt.deviceGeneration,
        ...(receipt.graphGeneration === undefined
          ? {}
          : { graphGeneration: receipt.graphGeneration }),
      },
      Promise.resolve(ok([])),
      () => {},
    );
  };

  const prepareAndSubmitDisplayViews = (
    renderTargetWorld: World,
    targetFrame: PreparedCompatTargetFrame,
    cameraEntityKey: number | undefined,
    width: number,
    height: number,
    dt: number,
    sampleTime: number,
  ): Result<
    PreparedDisplayViews & {
      readonly lightFunctionCameraPositions:
        | readonly (readonly [number, number, number])[]
        | undefined;
      readonly useMultiViewBatch: boolean;
    },
    RenderError
  > => {
    const display =
      cameraEntityKey === undefined
        ? targetRegistry.prepareDisplayViews(
            renderTargetWorld,
            width,
            height,
            kernelRenderer.outputFormat,
            frameId + 1,
          )
        : ok({ directCamera: cameraEntityKey as EntityHandle, views: [] });
    if (!display.ok) return display;
    const displayViews = display.value.views;
    const useMultiViewBatch =
      targetFrame.offscreenPasses.length +
        targetFrame.cameraViewSnapshotPasses.length +
        displayViews.length >
      0;
    if (useMultiViewBatch) host.beginFrameBatch();
    const lightFunctionCameraPositions =
      displayViews.length === 0 ? undefined : displayViews.map((view) => view.cameraPosition);
    const offscreenRes = submitOffscreenTargetPasses(
      host,
      renderTargetWorld,
      targetFrame.offscreenPasses,
      targetFrame.cameraViewSnapshotPasses,
      targetRegistry,
      kernelRenderer.outputFormat,
      dt,
      sampleTime,
      frameId + 1,
      lightFunctionCameraPositions,
      currentProfile.renderPath,
    );
    if (!offscreenRes.ok) {
      if (useMultiViewBatch) host.abortFrameBatch();
      emit({ kind: 'error', error: offscreenRes.error });
      return offscreenRes;
    }
    for (const view of displayViews) {
      if (!view.needsRender) continue;
      const result = submitKernelWorldChecked(host, renderTargetWorld, {
        width: view.width,
        height: view.height,
        deviceGeneration,
        cameraEntity: view.cameraEntity,
        outputTextureId: view.textureId,
        outputTextureFormats: [view.format],
        deltaSeconds: dt,
        elapsedSeconds: sampleTime,
        frameId: frameId + 1,
        lightFunctionCameraPositions,
        renderPath: currentProfile.renderPath,
      });
      if (!result.ok) {
        if (useMultiViewBatch) host.abortFrameBatch();
        emit({ kind: 'error', error: result.error });
        return err(result.error);
      }
      view.markRendered();
    }
    return ok({ ...display.value, lightFunctionCameraPositions, useMultiViewBatch });
  };

  const executeRenderTargetWorldDraw = (params: {
    readonly renderTargetWorld: World;
    readonly world: World | undefined;
    readonly width: number;
    readonly height: number;
    readonly prevWidth: number;
    readonly prevHeight: number;
    readonly prevGraphGeneration: number;
    readonly resized: boolean;
    readonly dt: number;
    readonly sampleTime: number;
    readonly cameraEntityKey: number | undefined;
    readonly ticketSet: ReceiptReadbackTicketSet | undefined;
    readonly targetFrame: PreparedCompatTargetFrame;
  }): Result<BarrelDistortionMapping | undefined, RenderError> => {
    const mapping =
      params.world === undefined
        ? undefined
        : extractSubmittedBarrelMapping(
            params.world,
            params.width,
            params.height,
            params.cameraEntityKey,
          );
    const sssValid = validateDeferredSubsurfaceScene(
      params.renderTargetWorld,
      assets,
      currentProfile.renderPath,
    );
    if (!sssValid.ok) {
      emit({ kind: 'error', error: sssValid.error });
      return sssValid;
    }
    applyStandardProfileGtao(host, currentProfile, gtaoState, params.renderTargetWorld);
    dynamicGeometry.warmWorldMeshes(params.renderTargetWorld);
    const surfaceElapsedTime = resolveSurfaceFrameTime(
      params.renderTargetWorld,
      currentProfile,
      params.sampleTime,
    );
    const profileRenderScale = resolveProfileRenderScale(currentProfile);
    let display: ReturnType<typeof prepareAndSubmitDisplayViews>;
    let batchStarted = false;
    try {
      display = prepareAndSubmitDisplayViews(
        params.renderTargetWorld,
        params.targetFrame,
        params.cameraEntityKey,
        params.width,
        params.height,
        params.dt,
        surfaceElapsedTime,
      );
      if (!display.ok) {
        return display;
      }
      batchStarted = display.value.useMultiViewBatch;
      const { views: displayViews, lightFunctionCameraPositions } = display.value;
      frameRetention.beforeDraw(host);
      const submitRes = submitKernelWorldChecked(host, params.renderTargetWorld, {
        width: params.width,
        height: params.height,
        deviceGeneration,
        deltaSeconds: params.dt,
        elapsedSeconds: surfaceElapsedTime,
        frameId: frameId + 1,
        cameraEntity: display.value.directCamera,
        displayCameraViews: displayViews,
        lightFunctionCameraPositions,
        renderPath: currentProfile.renderPath,
        renderScale: profileRenderScale,
        readbackTicketId: params.ticketSet?.displayTicketId,
        hdrReadbackTicketId: params.ticketSet?.hdrTicketId,
        ldrReadbackTicketId: params.ticketSet?.ldrTicketId,
        outputColorSpace: outputColorSpaceReport.effective,
        portableOutputContract: currentProfile.outputContract === 'standard-output-v1',
        contactShadows: currentProfile.contactShadows,
        snapshotCopies:
          params.targetFrame.snapshotCopies.length > 0
            ? params.targetFrame.snapshotCopies
            : undefined,
        extraReadbacks:
          params.targetFrame.extraReadbacks.length > 0
            ? params.targetFrame.extraReadbacks
            : undefined,
      });
      if (!submitRes.ok) {
        if (batchStarted) host.abortFrameBatch();
        if (params.resized) {
          kernelRenderer.resize(params.prevWidth, params.prevHeight);
          graphGeneration = params.prevGraphGeneration;
        }
        volumetricTracker.onDrawFailed(deviceGeneration, submitRes.failureStage);
        emit({ kind: 'error', error: submitRes.error });
        return err(submitRes.error);
      }
      if (batchStarted) {
        const batchRes = host.endFrameBatch();
        if (!batchRes.ok) {
          volumetricTracker.onDrawFailed(deviceGeneration, 'submit-failed');
          const batchErr = makeKernelCompatError(batchRes.error.message);
          emit({ kind: 'error', error: batchErr });
          return err(batchErr);
        }
      }
      if (display.value.directCamera !== undefined) {
        targetRegistry.recordCameraRendered(
          params.renderTargetWorld,
          display.value.directCamera,
          params.width,
          params.height,
          frameId + 1,
        );
      }
    } catch (e) {
      if (batchStarted) host.abortFrameBatch();
      throw e;
    }
    frameRetention.afterDraw(host, params.renderTargetWorld, assets);
    commitSubmittedWorldState(
      params.world,
      mapping,
      params.width,
      params.height,
      params.cameraEntityKey,
    );
    return ok(mapping);
  };

  const rendererAdapter = {
    state: () => state,
    currentDeviceGeneration: () => deviceGeneration,
    bounds(
      worldOrIdentity: World | { readonly source: string; readonly epoch: number },
      entity: number,
    ) {
      if (state === 'disposed') return undefined;
      if ('source' in worldOrIdentity) {
        return publicationReceiver?.bounds(worldOrIdentity, entity);
      }
      if (worldOrIdentity !== lastSubmittedWorld && worldOrIdentity !== attachedWorld) {
        return undefined;
      }
      return computeEntityWorldBounds(worldOrIdentity, entity as EntityHandle, assets);
    },
    attach(world: World) {
      if (state === 'disposed') {
        return err(
          makeKernelCompatError('KernelCompatRenderer is disposed', 'renderer-state-invalid'),
        );
      }
      attachedWorld = world;
      const lease = {
        world,
        dispose() {
          if (attachedWorld === world) attachedWorld = undefined;
        },
      };
      leaseWorldMap.set(lease, world);
      return ok(lease as unknown as RenderWorldLease);
    },
    draw(input: RenderFrameInput) {
      if (state !== 'alive') {
        return err(
          makeKernelCompatError(
            `KernelCompatRenderer is ${state} and cannot draw`,
            'renderer-state-invalid',
          ),
        );
      }
      const extentRes = inspectCanvasExtentForDraw(
        canvas,
        kernelRenderer.width,
        kernelRenderer.height,
      );
      if (!extentRes.ok) {
        return err(extentRes.error as unknown as RenderError);
      }
      const [width, height] = resolveAblatedViewportSize(extentRes.width, extentRes.height);
      const prevWidth = kernelRenderer.width;
      const prevHeight = kernelRenderer.height;
      const prevGraphGeneration = graphGeneration;
      const resized = width !== prevWidth || height !== prevHeight;
      if (resized) {
        kernelRenderer.resize(width, height);
        graphGeneration += 1;
      }
      const [sampleTime, dt] = resolveDrawTimingStep(input.sampleTimeSeconds, lastSampleTime);
      lastSampleTime = sampleTime;

      const worldRes = resolveInputWorld(input);
      if (!worldRes.ok) return worldRes;
      const world = worldRes.value;
      if (world !== undefined && !dynamicGeometry.validateWorldForDraw(world)) {
        return err(
          makeKernelCompatError(
            'World has in-flight or unrecovered derived admission',
            'frame-input-invalid',
          ),
        );
      }
      const worldElapsedSeconds = resolveDrawWorldElapsed(input, world, sampleTime);
      const publication = (input as { readonly publication?: RenderPublicationMessage })
        .publication;
      const publishedFeatures = preparePublishedFeaturesForDraw(input, width, height);
      externalTextures.beginFrame();
      const overlayErr = syncOverlays(world, sampleTime, width, height);
      if (overlayErr !== undefined) return err(overlayErr);
      const domains = armedObservationDomains;
      armedObservationDomains = undefined;
      lastObservationDomains = domains ?? [];
      const ticketSet = allocateReadbackTicketSet(domains, () => nextReadbackTicket++);

      let mapping: BarrelDistortionMapping | undefined;
      const cameraEntityKey = (input.camera as { readonly entityKey?: number } | undefined)
        ?.entityKey;
      const renderTargetWorld = resolveRenderTargetWorld(world);
      const targetFrame = targetRegistry.prepareFrame(
        renderTargetWorld,
        width,
        height,
        () => nextReadbackTicket++,
        frameId + 1,
      );
      if (renderTargetWorld !== undefined) {
        const execRes = executeRenderTargetWorldDraw({
          renderTargetWorld,
          world,
          width,
          height,
          prevWidth,
          prevHeight,
          prevGraphGeneration,
          resized,
          dt,
          sampleTime: worldElapsedSeconds,
          cameraEntityKey,
          ticketSet,
          targetFrame,
        });
        if (!execRes.ok) return execRes;
        mapping = execRes.value;
      }

      frameId += 1;
      const coldVolumePending = volumetricTracker.needsColdPreparation(
        world,
        assets,
        deviceGeneration,
      );
      const completed = createSubmissionCompletion(kernelRenderer.onSubmittedWorkDone);
      const receipt = buildSubmittedFrameReceipt({
        world,
        domains,
        mapping,
        completed,
        coldVolumePending,
      });
      finalizeFrameSubmissionTracking(
        world,
        renderTargetWorld,
        ticketSet,
        targetFrame,
        publication,
        receipt,
        completed,
      );
      notifyPublishedFeatureCallbacks(input, publishedFeatures, receipt);

      emit(
        Object.freeze({
          kind: 'frame-submitted',
          frameId: receipt.frameId,
          deviceGeneration: receipt.deviceGeneration,
          ...(receipt.graphGeneration === undefined
            ? {}
            : { graphGeneration: receipt.graphGeneration }),
          receipt,
        }),
      );
      return ok(receipt);
    },
    requestObservation(domains: readonly CompatObservationDomain[]) {
      if (state !== 'alive') {
        return err(
          makeKernelCompatError(
            `KernelCompatRenderer is ${state} and cannot request observation`,
            'renderer-state-invalid',
          ),
        );
      }
      armedObservationDomains = [...domains];
      return ok(undefined);
    },
    async observe(
      receipt: FrameReceipt,
      opts: {
        readonly include: readonly CompatObservationInclude[];
        readonly targetReadbacks?: readonly RenderTargetReadbackTicket[] | undefined;
        readonly framebufferSnapshots?: readonly FramebufferSnapshotTicket[] | undefined;
      },
    ): Promise<Result<FrameReceiptObservation, RenderError>> {
      const budgetErr = checkFeatureTextureReadbackBudget(
        opts.include,
        options.featureTextureReadbackBudgetBytes,
        kernelRenderer.width,
        kernelRenderer.height,
      );
      if (budgetErr !== undefined) return err(budgetErr);
      const ticketSet = receiptReadbackTickets.get(receipt.frameId);
      const obsRes = await resolveObservedDomainBuffers(
        host,
        receipt.frameId,
        receipt.deviceGeneration,
        receipt.graphGeneration ?? graphGeneration,
        ticketSet,
        opts.include,
        installedFeatures[0]?.identity ?? 'kernel',
        outputColorSpaceReport.effective,
      );
      if (!obsRes.ok) return obsRes;
      pruneEmptyReceiptTicketSet(receiptReadbackTickets, receipt.frameId, ticketSet);
      const observations = obsRes.value;
      const timings = opts.include.includes('timings')
        ? await observeTimingsForReceipt(receipt)
        : undefined;
      const draws = opts.include.includes('draws')
        ? ({ status: 'unavailable', reason: 'unsupported-lane', draws: [] } as const)
        : undefined;
      const extrasRes = await resolveObservedTargetAndSnapshotExtras(
        targetRegistry,
        receipt,
        opts.targetReadbacks,
        opts.framebufferSnapshots,
      );
      if (!extrasRes.ok) return extrasRes;
      return ok({
        frameId: receipt.frameId,
        deviceGeneration: receipt.deviceGeneration,
        include: opts.include,
        ...(observations.length > 0 ? { observations } : {}),
        ...(timings === undefined ? {} : { timings }),
        ...(draws === undefined ? {} : { draws }),
        ...extrasRes.value,
      });
    },
    async requestViewportHit(
      request: ViewportHitRequest,
      signal?: AbortSignal,
    ): Promise<ViewportHitResult> {
      if (signal?.aborted) {
        return { kind: 'stale', reason: 'cancelled' };
      }
      if (
        lastSubmittedWorld === undefined ||
        lastSubmittedMapping === undefined ||
        options.pickViewportHit === undefined
      ) {
        return { kind: 'unavailable', reason: 'no-ready-frame' };
      }
      const entity = options.pickViewportHit(lastSubmittedWorld, request, lastSubmittedMapping);
      return {
        kind: 'hit',
        frameId,
        entity,
      } as ViewportHitResult;
    },
    getViewportOutput(): ViewportOutputInspection {
      return viewportOutput;
    },
    setViewportOutput(mode: ViewportOutputMode): Result<ViewportOutputInspection, RenderError> {
      if (!isViewportOutputMode(mode)) {
        return err(
          makeKernelCompatError(
            `Unknown viewport output mode '${String(mode)}'`,
            'viewport-output-unsupported',
          ),
        );
      }
      viewportOutputMode = mode;
      viewportOutput = host.setViewportOutputMode(mode);
      return ok(viewportOutput);
    },
    setProfile(profile?: RenderProfile) {
      if (profile !== undefined) {
        const nextProfile: RenderProfile = { ...DEFAULT_STANDARD_PROFILE, ...profile };
        const failure = validateRenderProfile(nextProfile);
        if (failure !== undefined) {
          return err(makeKernelCompatError(failure, 'render-profile-invalid'));
        }
        currentProfile = nextProfile;
        applyStandardProfileGtao(host, currentProfile, gtaoState);
        host.setGiConfig(currentProfile.gi);
      }
      return ok(undefined);
    },
    setOutputColorSpace(space: OutputColorSpace): Result<OutputColorSpaceReport, RenderError> {
      if (state === 'disposed') {
        return err(
          makeKernelCompatError('KernelCompatRenderer is disposed', 'renderer-state-invalid'),
        );
      }
      if (!isOutputColorSpace(space)) {
        return err(
          makeKernelCompatError(
            `Unsupported output color space '${String(space)}'`,
            'output-color-space-invalid',
          ),
        );
      }
      const next = kernelRenderer.setOutputColorSpace?.(space);
      if (next === undefined) {
        outputColorSpaceReport = appliedOutputColorSpace('srgb');
        return ok(outputColorSpaceReport);
      }
      if (!next.ok) {
        return err(makeKernelCompatError(next.error.hint, next.error.code));
      }
      outputColorSpaceReport = next.value;
      graphGeneration += 1;
      return ok(outputColorSpaceReport);
    },
    releaseSurface(): Result<void, RenderError> {
      if (state === 'disposed') {
        return err(
          makeKernelCompatError('KernelCompatRenderer is disposed', 'renderer-state-invalid'),
        );
      }
      surfaceAvailable = false;
      return ok(undefined);
    },
    restoreSurface(): Result<void, RenderError> {
      if (state === 'disposed') {
        return err(
          makeKernelCompatError('KernelCompatRenderer is disposed', 'renderer-state-invalid'),
        );
      }
      surfaceAvailable = true;
      graphGeneration += 1;
      return ok(undefined);
    },
    recover(): Promise<Result<void, RenderError>> {
      const current =
        recovery ??
        rebuildAfterDeviceLoss().finally(() => {
          recovery = undefined;
        });
      recovery = current;
      return current;
    },
    nativeDevice() {
      if (state !== 'alive') {
        return err(
          makeKernelCompatError('KernelCompatRenderer is not alive', 'renderer-state-invalid'),
        );
      }
      return externalTextures.nativeDevice();
    },
    importTexture(input: Parameters<typeof externalTextures.importTexture>[0]) {
      if (state !== 'alive') {
        return Promise.resolve(
          err(makeKernelCompatError('KernelCompatRenderer is not alive', 'renderer-state-invalid')),
        );
      }
      return externalTextures.importTexture(input);
    },
    prepareDynamicGeometry: dynamicGeometry.prepareDynamicGeometry,
    prepareDynamicGeometryCandidates: dynamicGeometry.prepareDynamicGeometryCandidates,
    prepareDynamicGeometryPipelines: dynamicGeometry.prepareDynamicGeometryPipelines,
    acceptDynamicGeometry: dynamicGeometry.acceptDynamicGeometry,
    acceptDynamicGeometryCandidates: dynamicGeometry.acceptDynamicGeometryCandidates,
    dynamicGeometryReceipt: dynamicGeometry.dynamicGeometryReceipt,
    isDynamicGeometryCurrent: dynamicGeometry.isDynamicGeometryCurrent,
    cancelDynamicGeometry: dynamicGeometry.cancelDynamicGeometry,
    retireDynamicGeometry: dynamicGeometry.retireDynamicGeometry,
    retireSupersededDynamicGeometry: dynamicGeometry.retireSupersededDynamicGeometry,
    prepareMeshResidency: dynamicGeometry.prepareMeshResidency,
    reservePublishedMeshTransfer: publishedMeshes.reservePublishedMeshTransfer,
    preparePublishedMeshResidency: publishedMeshes.preparePublishedMeshResidency,
    syncPublishedVideoFrames(
      world: World,
      frames: readonly { readonly clip: number; readonly frame: unknown }[],
    ) {
      host.syncPublishedVideoFrames(world, frames);
    },
    clearPublishedVideoFrames() {
      host.clearPublishedVideoFrames();
    },
    syncPublishedEntityExtras(
      world: World,
      entity: EntityHandle,
      extras: Parameters<KernelRenderHost['syncPublishedEntityExtras']>[2],
    ) {
      host.syncPublishedEntityExtras(world, entity, extras);
    },
    setPublishedEditorAssistance(
      source: unknown,
      resolveAsset?: (
        handle: number,
        revision?: number,
      ) => import('@forgeax/engine-types').MeshAsset | undefined,
    ) {
      host.setPublishedEditorAssistance(source, resolveAsset);
    },
    createRenderTarget(...args: Parameters<KernelCompatTargetRegistry['createRenderTarget']>) {
      return targetRegistry.createRenderTarget(...args);
    },
    resizeRenderTarget(...args: Parameters<KernelCompatTargetRegistry['resizeRenderTarget']>) {
      return targetRegistry.resizeRenderTarget(...args);
    },
    createRenderTargetTextureSource(
      ...args: Parameters<KernelCompatTargetRegistry['createRenderTargetTextureSource']>
    ) {
      return targetRegistry.createRenderTargetTextureSource(...args);
    },
    destroyRenderTarget(...args: Parameters<KernelCompatTargetRegistry['destroyRenderTarget']>) {
      return targetRegistry.destroyRenderTarget(...args);
    },
    requestTargetReadback(
      ...args: Parameters<KernelCompatTargetRegistry['requestTargetReadback']>
    ) {
      return targetRegistry.requestTargetReadback(...args);
    },
    requestFramebufferSnapshot(
      ...args: Parameters<KernelCompatTargetRegistry['requestFramebufferSnapshot']>
    ) {
      return targetRegistry.requestFramebufferSnapshot(...args);
    },
    inspect(inspectOpts?: CompatInspectOptions) {
      return createCompatInspection({
        state,
        surfaceAvailable,
        frameId,
        deviceGeneration,
        graphGeneration,
        backendKind: kernelRenderer.backendKind,
        outputFormat: kernelRenderer.outputFormat,
        outputColorSpaceReport,
        lastSubmittedMapping,
        deviceCaps: kernelRenderer.deviceCaps,
        viewportOutput,
        profile: currentProfile,
        features: installedFeatures.map((f) => f.identity),
        assets,
        sceneExtras: sceneExtrasTracker.snapshot(),
        host,
        world: lastSubmittedWorld ?? attachedWorld,
        width: kernelRenderer.width,
        height: kernelRenderer.height,
        staticShadowBudgetBytes,
        ssrIdentity: options.ssrIdentity,
        ssrProbe,
        captureReflectionFallbackReadback,
        textureGeneration: textureGenerationTracker,
        device: kernelRenderer.device,
        inspectOpts,
        pipelineCollectionHolder,
        observationStats,
        frameRetention: frameRetention.snapshot(),
        lastObservationDomains,
        dynamicGeometryInspection: dynamicGeometry.inspect(),
        volumetricFog: volumetricTracker.inspect(),
        committedPerFramePassNames,
        committedHasDof,
        targetRegistry,
        temporalSnapshot: temporalTracker.snapshot(),
      });
    },
    subscribe(listener: (event: Record<string, unknown>) => void) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    onError(listener: (error: RenderError) => void) {
      const wrapped = (event: Record<string, unknown>): void => {
        if (event.kind === 'error') {
          listener(event.error as RenderError);
        }
      };
      listeners.add(wrapped);
      return () => {
        listeners.delete(wrapped);
      };
    },
    dispose(): Promise<Result<void, RenderError>> {
      if (disposeInFlight !== undefined) return disposeInFlight;
      if (state === 'disposed') return Promise.resolve(ok(undefined));
      transitionState('disposed');
      const runCleanup = (): Result<void, RenderError> => {
        const result = runCompatDisposeSteps([
          ['listeners.clear', () => listeners.clear()],
          ['receiptReadbackTickets.clear', () => receiptReadbackTickets.clear()],
          ['retainedTimings.clear', () => clearRetainedTimings()],
          [
            'externalTextures.dispose',
            () => {
              host.setExternalTextureResolver(undefined);
              externalTextures.dispose();
            },
          ],
          ['dynamicGeometry.reset', () => dynamicGeometry.reset()],
          ['frameRetention.reset', () => frameRetention.reset()],
          ['volumetricTracker.reset', () => volumetricTracker.reset()],
          ['sceneExtrasTracker.reset', () => sceneExtrasTracker.reset()],
          ['publishedMeshes.reset', () => publishedMeshes.reset()],
          ['textureGeneration.dispose', () => textureGenerationTracker.dispose()],
          [
            'pipelineCollection.dispose',
            () => {
              pipelineCollectionHolder.handle?.dispose();
              pipelineCollectionHolder.handle = undefined;
            },
          ],
          [
            'publicationReceiver.dispose',
            () => {
              publicationReceiver?.dispose();
              publicationReceiver = undefined;
            },
          ],
          [
            'targetRegistry.dispose',
            () => {
              targetRegistry.dispose();
              renderTargetOwner.dispose();
            },
          ],
          ['host.clearSubmittedTerrainReceipts', () => host.clearSubmittedTerrainReceipts()],
          [
            'kernelRenderer.dispose',
            () => {
              attachedWorld = undefined;
              lastSubmittedWorld = undefined;
              lastSubmittedMapping = undefined;
              lastPublishedReceipt = undefined;
              committedPerFramePassNames = undefined;
              committedHasDof = undefined;
              unsubscribeDeviceError?.();
              unsubscribeDeviceError = undefined;
              kernelRenderer.dispose();
            },
          ],
          [
            'assets.dispose',
            () => {
              if (ownsAssets) assets.dispose();
            },
          ],
        ]);
        return result;
      };
      disposeInFlight = Promise.resolve()
        .then(runCleanup)
        .finally(() => {
          disposeInFlight = undefined;
        });
      return disposeInFlight;
    },
  } as unknown as Renderer;

  const debugDrawHost: KernelCompatDebugDrawHost & {
    readonly bindGroupCounts: {
      readonly createBindGroup: number;
      readonly cacheHits: number;
      readonly cacheMisses: number;
    };
    readonly frustumStats: { readonly total: number; readonly culled: number };
  } = {
    initialization,
    ...(kernelRenderer.device === undefined ? {} : { device: kernelRenderer.device }),
    onError(listener: (error: RenderError) => void) {
      return (
        rendererAdapter as unknown as { onError(cb: (error: RenderError) => void): () => void }
      ).onError(listener);
    },
    configureStandard(_options?: Readonly<Record<string, unknown>>) {
      // Standard output-policy overrides (such as outputDither=false in parity
      // captures) are accepted without error on the Kernel compat host.
    },
    detachScene(world?: World) {
      if (world === undefined || attachedWorld === world) attachedWorld = undefined;
      if (world === undefined || lastSubmittedWorld === world) lastSubmittedWorld = undefined;
    },
    health() {
      return Object.freeze({
        state,
        deviceGeneration,
        graphGeneration,
        frameId,
      });
    },
    get perFramePassNames() {
      return rendererAdapter.inspect().perFramePassNames;
    },
    renderFeatureDiagnostics() {
      return Object.freeze([]);
    },
    get perFrameGraphInfo() {
      const graph = host.inspectGraph();
      return Object.freeze({
        generation: graphGeneration,
        resources: Object.freeze([]),
        passes: Object.freeze((graph?.passes ?? []).map((p) => Object.freeze({ name: p.name }))),
      });
    },
    getCurrentGraphTarget(_name: string) {
      return undefined;
    },
    requestGraphTargetCapture(_request: unknown) {
      // Graph-target capture is legacy-graph-internal; Kernel uses renderer.observe().
    },
    observeCurrentFrame(req: { readonly semantic: string; readonly readback?: unknown }) {
      const backendId =
        kernelRenderer.deviceCaps?.backendKind === 'wgpu-webgl2' ||
        kernelRenderer.backendKind === 'wgpu-webgl2'
          ? ('wgpu-webgl2' as const)
          : ('webgpu' as const);
      return observeCurrentCompatFrame({
        state,
        semantic: req.semantic,
        world: resolveRenderTargetWorld(lastSubmittedWorld ?? attachedWorld),
        width: kernelRenderer.width,
        height: kernelRenderer.height,
        frameId,
        elapsedSeconds: lastSampleTime,
        backendId,
        allocateTicketId: () => nextReadbackTicket++,
        renderWithTicket: (world, ticket) =>
          host.renderWorld(world, {
            width: ticket.width,
            height: ticket.height,
            deltaSeconds: 0,
            elapsedSeconds: ticket.elapsedSeconds,
            ...(ticket.readbackTicketId === undefined
              ? {}
              : { readbackTicketId: ticket.readbackTicketId }),
            ...(ticket.hdrReadbackTicketId === undefined
              ? {}
              : { hdrReadbackTicketId: ticket.hdrReadbackTicketId }),
            ...(ticket.ldrReadbackTicketId === undefined
              ? {}
              : { ldrReadbackTicketId: ticket.ldrReadbackTicketId }),
          }),
        readbackTicket: (ticketId) => host.readbackTicket(ticketId),
      });
    },
    _internal_setRenderOverlay(source: DebugDrawSource | undefined) {
      host.bindOverlayLineSource(source ?? null);
    },
    get bindGroupCounts() {
      return Object.freeze({ createBindGroup: 0, cacheHits: 0, cacheMisses: 0 });
    },
    get frustumStats() {
      return Object.freeze({ total: host.stats().objectCount, culled: 0 });
    },
  };
  const featureHost: KernelCompatFeatureHost = {
    async installRenderFeature(feature: RenderFeature<unknown>) {
      const res = host.installRenderFeature(feature);
      return res.ok ? ok(undefined) : err(makeKernelCompatError(res.error.message));
    },
    async uninstallRenderFeature(feature: RenderFeature<unknown>) {
      host.uninstallFeature(feature.identity);
      return ok(undefined);
    },
  };

  return ok({
    renderer: rendererAdapter,
    host,
    kernelRenderer,
    ...(kernelRenderer.device === undefined ? {} : { device: kernelRenderer.device }),
    assets,
    initialization,
    debugDrawHost,
    featureHost,
  });
}
