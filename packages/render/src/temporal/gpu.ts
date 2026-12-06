import { type Mat4, mat4 } from '@forgeax/engine-math';
import type {
  BindGroupLayout,
  Buffer,
  RhiDevice,
  RhiQueue,
  Sampler,
  Texture,
  TextureFormat,
  TextureView,
} from '@forgeax/engine-rhi';
import { bglBuf, bglSamp, bglTex, STAGE_F } from '../assembly/bgl-helpers';
import type { CloudTransportFormat } from '../cloud/reconstruction/history';
import { cloudHistoryExtent, cloudMode0DepthFormat } from '../cloud/reconstruction/history';
import type { DeviceScope } from '../device/device-scope';
import { samplerDescriptor, textureView2dDescriptor } from '../gpu-resource';
import {
  GPU_TEXTURE_USAGE_COPY_DST,
  GPU_TEXTURE_USAGE_COPY_SRC,
  GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
  GPU_TEXTURE_USAGE_STORAGE_BINDING,
  GPU_TEXTURE_USAGE_TEXTURE_BINDING,
} from '../gpu-texture-usage';
import {
  GPU_BUFFER_USAGE_COPY_DST,
  GPU_BUFFER_USAGE_COPY_SRC,
  GPU_BUFFER_USAGE_UNIFORM,
} from '../gpu-usage';
import { temporalAnalysisCapacity } from '../pipeline/render-extent';
import type { RenderFrameState } from '../record/frame-snapshot';
import type { CameraSnapshot } from '../render-contract';
import { ssrColorExtent } from '../ssr/scene-color-input';
import { requireTsrCapabilities, usesTsrCompute } from '../tsr/capabilities';
import { TSR_ANALYSIS_FORMATS, TSR_PARAMS_BYTES } from '../tsr/layout';
import {
  abortResurrection,
  commitResurrection,
  type TsrResurrection,
  type TsrResurrectionSlot,
} from '../tsr/resurrection';

export const TEMPORAL_HISTORY_FORMATS = Object.freeze({
  color: 'rgba16float',
  temporal: 'rgba16float',
  stability: 'r8unorm',
  /** UE TSR flickering history: GCS luma, gradient, total variation, count. */
  flicker: 'rgba8unorm',
} as const);

/** UE `r.TSR.ShadingRejection.Flickering.Period` default (frames). */
export const TAA_FLICKER_PERIOD = 2;
/** UE `r.TSR.ShadingRejection.Flickering.FrameRateCap` default (Hz). */
export const TAA_FLICKER_FRAME_RATE_CAP = 60;
/** UE `r.TSR.ShadingRejection.Flickering.MaxParallaxVelocity` default (px at 1080p). */
export const TAA_FLICKER_MAX_PARALLAX_VELOCITY = 10;
/** UE `MinBlendFinal` in TSRShadingAnalysis.ush ComputeMoireError. */
export const TAA_FLICKER_MIN_BLEND = 0.05;

/**
 * Frame-rate dependent flickering terms (TemporalSuperResolution.cpp ~1929-1942, 3012-3014,
 * 2528-2529). `deltaSeconds` is zero when the frame time is unknown.
 */
export function flickerTerms(
  deltaSeconds: number,
  width: number,
): { invThreshold: number; invMaxParallax: number } {
  // AdjustToFrameRate: below FrameRateCap (60 Hz) the period shrinks so that a
  // slower frame rate does not stretch the tolerated flicker window.
  const refreshToCap = deltaSeconds > 0 ? deltaSeconds * TAA_FLICKER_FRAME_RATE_CAP : 1;
  const period = TAA_FLICKER_PERIOD / Math.max(refreshToCap, 1);
  return {
    invThreshold: 1 - (1 - TAA_FLICKER_MIN_BLEND) ** period,
    invMaxParallax: 1 / (refreshToCap * TAA_FLICKER_MAX_PARALLAX_VELOCITY * (width / 1920)),
  };
}

/** Uniform bytes of `TaaResolveParams` in taa-resolve.wgsl. */
export const TEMPORAL_PARAMS_BYTES = 48;

/** Cloud transport history shares the renderer temporal owner and ping-pong fence. */
export const CLOUD_HISTORY_FORMATS = Object.freeze({
  radiance: 'rgba16float',
  transmittance: 'rgba16float',
  depth: 'rgba32float',
} as const);

export interface TemporalSurface {
  readonly texture: Texture;
  readonly view: TextureView;
}

export interface TsrParamsScratch {
  readonly bytes: ArrayBuffer;
  readonly floats: Float32Array;
  readonly words: Uint32Array;
  readonly u8: Uint8Array;
  readonly matA: Mat4;
  readonly matB: Mat4;
  readonly matC: Mat4;
  readonly matD: Mat4;
  uploadedFrame: object | undefined;
  uploadedWidth: number;
  uploadedHeight: number;
}

export interface TsrGpuAnalysis {
  readonly width: number;
  readonly height: number;
  readonly guide: [TemporalSurface, TemporalSurface];
  readonly moire: [TemporalSurface, TemporalSurface];
  readonly dilated: [TemporalSurface, TemporalSurface] | undefined;
  readonly resurrection: TsrResurrection;
  readonly paramsScratch: TsrParamsScratch;
  /** 4x f32 GPU exposure slots: [guide0, guide1, resurrection0, resurrection1]. */
  readonly exposureHistory: Buffer;
  /** CPU mirror for manual-exposure frames (auto-exposure overwrites on GPU). */
  readonly guideExposure: [number, number];
  pendingExposure: number | undefined;
  inputWidth: number;
  inputHeight: number;
  pendingInput: readonly [number, number] | undefined;
}

interface TemporalGpuStateBase {
  readonly algorithm: TemporalGpuMode;
  readonly tsr: TsrGpuAnalysis | undefined;
  readonly device: RhiDevice;
  readonly scope: DeviceScope;
  readonly childScope: DeviceScope;
  width: number;
  height: number;
  valid: boolean;
  readIndex: 0 | 1;
  pendingIndex: 0 | 1 | undefined;
  readonly color: [TemporalSurface, TemporalSurface];
  /** TAA only: TSR runs its own shading analysis and never reads this history. */
  readonly flicker: [TemporalSurface, TemporalSurface] | undefined;
  /** Whether this candidate owns the optional cloud transport history MRT. */
  readonly cloudHistoryEnabled: boolean;
  readonly cloudHistoryFormat: CloudTransportFormat;
  readonly cloudHistoryDepthFormat: CloudTransportFormat;
  /** Previous/current cloud radiance, transmittance and representative depth. */
  readonly cloudRadiance: [TemporalSurface, TemporalSurface] | undefined;
  readonly cloudTransmittance: [TemporalSurface, TemporalSurface] | undefined;
  readonly cloudDepth: [TemporalSurface, TemporalSurface] | undefined;
  bindGroupLayout: BindGroupLayout | undefined;
  sceneVelocityLayout?: BindGroupLayout | undefined;
  sampler: Sampler | undefined;
  temporalSampler: Sampler | undefined;
  paramsBuffer: Buffer | undefined;
  committed: boolean;
}

export type TemporalGpuMode = 'taa' | 'tsr' | 'scene-color';
export type TemporalGpuState = TemporalGpuStateBase &
  (
    | {
        readonly mode: 'taa' | 'tsr';
        readonly temporal: [TemporalSurface, TemporalSurface];
        readonly stability: [TemporalSurface, TemporalSurface];
      }
    | { readonly mode: 'scene-color'; readonly temporal?: never; readonly stability?: never }
  );

function createSurface(
  device: RhiDevice,
  childScope: DeviceScope,
  label: string,
  width: number,
  height: number,
  format: TextureFormat = TEMPORAL_HISTORY_FORMATS.color,
  storage = false,
  mipLevelCount = 1,
  copyDestination = false,
): TemporalSurface {
  const texture = device.createTexture({
    label,
    size: { width, height, depthOrArrayLayers: 1 },
    format,
    textureBindingViewDimension: undefined,
    mipLevelCount,
    usage:
      GPU_TEXTURE_USAGE_COPY_SRC |
      GPU_TEXTURE_USAGE_RENDER_ATTACHMENT |
      GPU_TEXTURE_USAGE_TEXTURE_BINDING |
      (copyDestination ? GPU_TEXTURE_USAGE_COPY_DST : 0) |
      (storage ? GPU_TEXTURE_USAGE_STORAGE_BINDING : 0),
  });
  if (!texture.ok) throw texture.error;
  childScope._adopt('texture', texture.value, (value) => {
    device.destroyTexture(value);
  });
  const view = device.createTextureView(texture.value, textureView2dDescriptor(`${label}.view`));
  if (!view.ok) throw view.error;
  return { texture: texture.value, view: view.value };
}

function createState(
  device: RhiDevice,
  scope: DeviceScope,
  width: number,
  height: number,
  cloudHistoryEnabled: boolean,
  cloudHistoryFormat: CloudTransportFormat,
  cloudHistoryDepthFormat: CloudTransportFormat,
  algorithm: TemporalGpuMode,
  guideWidth: number,
  guideHeight: number,
): TemporalGpuState {
  const childScope = scope.createChild(`${scope.owner}:temporal`);
  const cloudExtent = cloudHistoryExtent(width, height);
  try {
    const isTsr = algorithm === 'tsr';
    const storage = isTsr && usesTsrCompute(device.caps);
    const surfacePair = (
      prefix: string,
      w: number,
      h: number,
      format: TextureFormat,
      useStorage = false,
    ): [TemporalSurface, TemporalSurface] => [
      createSurface(device, childScope, `${prefix}-a`, w, h, format, useStorage),
      createSurface(device, childScope, `${prefix}-b`, w, h, format, useStorage),
    ];
    const colorSize =
      algorithm === 'scene-color' ? ssrColorExtent({ width, height }) : { width, height };
    // Persistent snapshot slots participate in zero-copy ring-buffer swaps with the active history pair.
    const resurrectionSlot = (slot: string): TsrResurrectionSlot => {
      const alloc = (label: string, w: number, h: number, format: TextureFormat) =>
        createSurface(
          device,
          childScope,
          `tsr-resurrection-${label}-${slot}`,
          w,
          h,
          format,
          storage,
          1,
          false,
        );
      return {
        guide: alloc('guide', guideWidth, guideHeight, TSR_ANALYSIS_FORMATS.guide),
        color: alloc('color', width, height, TEMPORAL_HISTORY_FORMATS.color),
        stability: alloc('stability', width, height, 'rgba8unorm'),
        viewProjection: new Float32Array(16),
        storedAt: undefined,
        inputWidth: 0,
        inputHeight: 0,
        exposure: 1,
      };
    };
    const tsr: TsrGpuAnalysis | undefined = isTsr
      ? (() => {
          const bytes = new ArrayBuffer(TSR_PARAMS_BYTES);
          const exposureHistory = device.createBuffer({
            label: 'tsr-exposure-history',
            size: 16,
            usage: GPU_BUFFER_USAGE_COPY_SRC | GPU_BUFFER_USAGE_COPY_DST,
            mappedAtCreation: false,
          });
          if (!exposureHistory.ok) throw exposureHistory.error;
          childScope._adopt('buffer', exposureHistory.value, (value) => {
            device.destroyBuffer(value);
          });
          const initExposure = device.queue.writeBuffer(
            exposureHistory.value,
            0,
            new Float32Array([1, 1, 1, 1]),
          );
          if (!initExposure.ok) throw initExposure.error;
          return {
            width: guideWidth,
            height: guideHeight,
            guide: surfacePair(
              'tsr-guide',
              guideWidth,
              guideHeight,
              TSR_ANALYSIS_FORMATS.guide,
              storage,
            ),
            moire: surfacePair(
              'tsr-moire',
              guideWidth,
              guideHeight,
              TSR_ANALYSIS_FORMATS.moire,
              storage,
            ),
            dilated: storage
              ? surfacePair(
                  'tsr-history-dilated',
                  guideWidth,
                  guideHeight,
                  TSR_ANALYSIS_FORMATS.dilated,
                  storage,
                )
              : undefined,
            resurrection: {
              slots: [resurrectionSlot('a'), resurrectionSlot('b')],
              frame: 0,
              pending: undefined,
            },
            paramsScratch: {
              bytes,
              floats: new Float32Array(bytes),
              words: new Uint32Array(bytes),
              u8: new Uint8Array(bytes),
              matA: mat4.create(),
              matB: mat4.create(),
              matC: mat4.create(),
              matD: mat4.create(),
              uploadedFrame: undefined,
              uploadedWidth: 0,
              uploadedHeight: 0,
            },
            exposureHistory: exposureHistory.value,
            guideExposure: [1, 1] as [number, number],
            pendingExposure: undefined,
            inputWidth: 0,
            inputHeight: 0,
            pendingInput: undefined,
          };
        })()
      : undefined;
    const cloudPair = (name: string, format: TextureFormat) =>
      cloudHistoryEnabled
        ? surfacePair(`cloud-history-${name}`, cloudExtent.width, cloudExtent.height, format)
        : undefined;
    return {
      algorithm,
      tsr,
      device,
      scope,
      childScope,
      width,
      height,
      valid: false,
      readIndex: 0,
      pendingIndex: undefined,
      color: surfacePair(
        `${algorithm}-history-color`,
        colorSize.width,
        colorSize.height,
        TEMPORAL_HISTORY_FORMATS.color,
        storage,
      ),
      ...(algorithm === 'scene-color'
        ? { mode: algorithm }
        : {
            mode: algorithm,
            temporal: surfacePair(
              `${algorithm}-history-temporal`,
              width,
              height,
              TEMPORAL_HISTORY_FORMATS.temporal,
              storage,
            ),
            stability: surfacePair(
              `${algorithm}-history-stability`,
              width,
              height,
              isTsr ? 'rgba8unorm' : TEMPORAL_HISTORY_FORMATS.stability,
              storage,
            ),
          }),
      flicker:
        isTsr || algorithm === 'scene-color'
          ? undefined
          : surfacePair(
              'taa-history-flicker',
              width,
              height,
              TEMPORAL_HISTORY_FORMATS.flicker,
              storage,
            ),
      cloudHistoryEnabled,
      cloudHistoryFormat,
      cloudHistoryDepthFormat,
      cloudRadiance: cloudPair('radiance', cloudHistoryFormat),
      cloudTransmittance: cloudPair('transmittance', cloudHistoryFormat),
      cloudDepth: cloudPair('depth', cloudHistoryDepthFormat),
      bindGroupLayout: undefined,
      sampler: undefined,
      temporalSampler: undefined,
      paramsBuffer: undefined,
      committed: false,
    };
  } catch (cause) {
    childScope.abandon();
    throw cause;
  }
}

export function getTemporalParamsBuffer(state: TemporalGpuState): Buffer {
  if (state.paramsBuffer !== undefined) return state.paramsBuffer;
  const size = state.algorithm === 'tsr' ? TSR_PARAMS_BYTES : TEMPORAL_PARAMS_BYTES;
  try {
    const buffer = state.device
      .createBuffer({
        label: `${state.algorithm}-resolve-params`,
        size,
        usage:
          GPU_BUFFER_USAGE_UNIFORM |
          GPU_BUFFER_USAGE_COPY_DST |
          (state.algorithm === 'tsr' ? GPU_BUFFER_USAGE_COPY_SRC : 0),
        mappedAtCreation: false,
      })
      .unwrap();
    state.childScope._adopt('buffer', buffer, (value) => {
      state.device.destroyBuffer(value);
    });
    state.device.queue.writeBuffer(buffer, 0, new Uint8Array(size)).unwrap();
    state.paramsBuffer = buffer;
    return buffer;
  } catch (cause) {
    if (!state.committed) state.childScope.abandon();
    throw cause;
  }
}

export function getTemporalGpuState(
  frameState: RenderFrameState,
  device: RhiDevice,
  scope: DeviceScope,
  width: number,
  height: number,
  cloudHistoryRequested = false,
  camera?: CameraSnapshot,
  mode: TemporalGpuMode = camera?.antialias === 'tsr' ? 'tsr' : 'taa',
): TemporalGpuState {
  // Graph preparation publishes this demand before any imported target is
  // resolved. That makes the first TAA and cloud pass share one candidate,
  // while a plain TAA frame allocates only its six TAA surfaces.
  const wantsCloudHistory =
    cloudHistoryRequested ||
    frameState.pendingCloudHistoryActive === true ||
    frameState.cloudHistoryActive === true;
  const algorithm = mode;
  if (algorithm === 'tsr') requireTsrCapabilities(device);
  const upper = temporalAnalysisCapacity(width, height, camera?.dynamicResolution?.maxScale);
  const cloudHistoryFormat =
    frameState.pendingCloudHistoryActive === true
      ? (frameState.pendingCloudHistoryFormat ?? CLOUD_HISTORY_FORMATS.radiance)
      : (frameState.cloudHistoryFormat ?? CLOUD_HISTORY_FORMATS.radiance);
  const cloudHistoryDepthFormat = cloudMode0DepthFormat(frameState.cameraStandardProfile);
  const matches = (state: TemporalGpuState | undefined): state is TemporalGpuState =>
    state !== undefined &&
    state.scope === scope &&
    state.algorithm === algorithm &&
    (state.tsr === undefined ||
      (state.tsr.width === upper.width && state.tsr.height === upper.height)) &&
    state.width === width &&
    state.height === height &&
    state.mode === mode &&
    // Cloud history is a demand-shaped part of the temporal allocation. Keep
    // the two shapes distinct so turning CloudLayer off retires its six HDR
    // surfaces instead of retaining them on an otherwise TAA-only frame.
    state.cloudHistoryEnabled === wantsCloudHistory &&
    (!wantsCloudHistory ||
      (state.cloudHistoryFormat === cloudHistoryFormat &&
        state.cloudHistoryDepthFormat === cloudHistoryDepthFormat));
  const staged = frameState.temporalGpuState;
  if (matches(staged)) return staged;
  const existing = frameState.activeTemporalGpuState;
  if (matches(existing)) return existing;
  const next = createState(
    device,
    scope,
    width,
    height,
    wantsCloudHistory,
    cloudHistoryFormat,
    cloudHistoryDepthFormat,
    algorithm,
    upper.width,
    upper.height,
  );
  frameState.temporalGpuState = next;
  return next;
}

export function getTemporalBindGroupResources(
  state: TemporalGpuState,
  sceneVelocity = false,
): {
  readonly layout: BindGroupLayout;
  readonly sampler: Sampler | null;
  readonly temporalSampler: Sampler | null;
} {
  const existingLayout = sceneVelocity ? state.sceneVelocityLayout : state.bindGroupLayout;
  if (existingLayout !== undefined) {
    return {
      layout: existingLayout,
      sampler: state.sampler ?? null,
      temporalSampler: state.temporalSampler ?? null,
    };
  }
  try {
    const layout = state.device
      .createBindGroupLayout({
        label: 'taa-resolve-bind-group',
        entries: [
          bglTex(0, STAGE_F, 'float'),
          bglSamp(1, STAGE_F, 'filtering'),
          bglTex(2, STAGE_F, 'float'),
          bglSamp(3, STAGE_F, 'filtering'),
          bglTex(4, STAGE_F, 'unfilterable-float'),
          bglSamp(5, STAGE_F, 'non-filtering'),
          bglTex(6, STAGE_F, sceneVelocity ? 'uint' : 'unfilterable-float'),
          bglSamp(7, STAGE_F, 'non-filtering'),
          bglBuf(8, STAGE_F, 'uniform'),
          bglTex(9, STAGE_F, 'float'),
          bglTex(10, STAGE_F, 'unfilterable-float'),
          bglTex(11, STAGE_F, 'unfilterable-float'),
          bglTex(12, STAGE_F, 'unfilterable-float'),
          bglTex(13, STAGE_F, 'float'),
          ...(sceneVelocity ? [bglTex(14, STAGE_F, 'depth'), bglBuf(15, STAGE_F, 'uniform')] : []),
        ],
      })
      .unwrap();
    state.childScope._adopt('binding', layout, () => undefined);
    const makeSampler = (filter: 'linear' | 'nearest') => {
      const s = state.device.createSampler(samplerDescriptor(undefined, filter)).unwrap();
      state.childScope._adopt('binding', s, () => undefined);
      return s;
    };
    const sampler = makeSampler('linear');
    const temporalSampler = makeSampler('nearest');
    if (sceneVelocity) state.sceneVelocityLayout = layout;
    else state.bindGroupLayout = layout;
    state.sampler = sampler;
    state.temporalSampler = temporalSampler;
    return { layout, sampler, temporalSampler };
  } catch (cause) {
    if (!state.committed) {
      state.childScope.abandon();
      state.bindGroupLayout = undefined;
      state.sceneVelocityLayout = undefined;
      state.sampler = undefined;
      state.temporalSampler = undefined;
    }
    throw cause;
  }
}

export function temporalReadIndex(state: TemporalGpuState): 0 | 1 {
  return state.readIndex;
}

export function temporalWriteIndex(state: TemporalGpuState): 0 | 1 {
  return state.readIndex === 0 ? 1 : 0;
}

export function stageTemporalGpuSubmit(state: TemporalGpuState): void {
  state.pendingIndex = state.readIndex === 0 ? 1 : 0;
}

export function hasPendingTemporalGpuSubmit(state: TemporalGpuState): boolean {
  return state.pendingIndex !== undefined;
}

export function commitTemporalGpuSubmit(state: TemporalGpuState): boolean {
  if (state.pendingIndex === undefined) return false;
  if (state.tsr?.pendingInput !== undefined) {
    [state.tsr.inputWidth, state.tsr.inputHeight] = state.tsr.pendingInput;
    state.tsr.pendingInput = undefined;
  }
  if (state.tsr?.pendingExposure !== undefined) {
    state.tsr.guideExposure[state.pendingIndex] = state.tsr.pendingExposure;
    state.tsr.pendingExposure = undefined;
  }
  if (state.tsr !== undefined) {
    commitResurrection(
      state.tsr.resurrection,
      state.mode === 'tsr'
        ? {
            guide: state.tsr.guide,
            color: state.color,
            stability: state.stability,
            writeIndex: state.pendingIndex,
          }
        : undefined,
    );
  }
  state.readIndex = state.pendingIndex;
  state.pendingIndex = undefined;
  state.valid = true;
  state.committed = true;
  return true;
}

function abortTemporalGpuSubmit(state: TemporalGpuState): void {
  if (state.tsr !== undefined) {
    state.tsr.pendingInput = undefined;
    state.tsr.pendingExposure = undefined;
    abortResurrection(state.tsr.resurrection);
  }
  state.pendingIndex = undefined;
}

export function retireTemporalGpuState(state: TemporalGpuState): void {
  state.pendingIndex = undefined;
  state.childScope.retire();
  state.valid = false;
  state.committed = false;
  state.bindGroupLayout = undefined;
  state.sampler = undefined;
  state.temporalSampler = undefined;
  state.paramsBuffer = undefined;
}

export function retireTemporalGpuStateAfterFence(
  state: TemporalGpuState,
  queue: RhiQueue,
  retiring: Set<TemporalGpuState>,
  onFailure: (cause: unknown) => void,
): void {
  if (state.childScope.state === 'retired' || state.childScope.state === 'abandoned') return;
  state.childScope.beginRetire();
  retiring.add(state);
  void queue.onSubmittedWorkDone().then(
    () => {
      retiring.delete(state);
      retireTemporalGpuState(state);
    },
    (cause) => {
      retiring.delete(state);
      onFailure(cause);
      retireTemporalGpuState(state);
    },
  );
}

/*
 * Frame-level lifecycle of the TAA/CloudLayer ping-pong state. `temporalGpuState`
 * is the staged writer, `activeTemporalGpuState` the last accepted one, and
 * `retiringTemporalGpuStates` the generations waiting on their queue fence.
 */

/** Stage `state` as this frame's temporal history writer. */
export function stageTemporalGpuWrite(frameState: RenderFrameState, state: TemporalGpuState): void {
  stageTemporalGpuSubmit(state);
  frameState.temporalGpuState = state;
}

/** Promote the staged writer after an accepted submit; the replaced generation retires after its fence. */
export function commitStagedTemporalGpuState(
  frameState: RenderFrameState,
  queue: RhiQueue,
  hooks: { readonly onReplaced: () => void; readonly onRetireFailure: (cause: unknown) => void },
): void {
  const staged = frameState.temporalGpuState;
  if (staged === undefined || !commitTemporalGpuSubmit(staged)) return;
  const previous = frameState.activeTemporalGpuState;
  frameState.activeTemporalGpuState = staged;
  if (previous !== undefined && previous !== staged) {
    hooks.onReplaced();
    retireTemporalGpuStateAfterFence(
      previous,
      queue,
      frameState.retiringTemporalGpuStates,
      hooks.onRetireFailure,
    );
  }
  frameState.temporalGpuState = undefined;
}

/** Retire the accepted state after its fence once no temporal producer remains. */
export function retireActiveTemporalGpuState(
  frameState: RenderFrameState,
  queue: RhiQueue,
  onRetireFailure: (cause: unknown) => void,
): void {
  const active = frameState.activeTemporalGpuState;
  if (active === undefined) return;
  retireTemporalGpuStateAfterFence(
    active,
    queue,
    frameState.retiringTemporalGpuStates,
    onRetireFailure,
  );
  frameState.activeTemporalGpuState = undefined;
}

/** Drop the staged write of a failed frame; an unaccepted fresh allocation retires now. */
export function abortStagedTemporalGpuState(frameState: RenderFrameState): void {
  const staged = frameState.temporalGpuState;
  if (staged === undefined) return;
  abortTemporalGpuSubmit(staged);
  if (staged !== frameState.activeTemporalGpuState) retireTemporalGpuState(staged);
  frameState.temporalGpuState = undefined;
}

/** Retire every temporal generation immediately at disposal or device recovery. */
export function releaseTemporalGpuStates(frameState: RenderFrameState): void {
  if (frameState.temporalGpuState !== undefined) {
    retireTemporalGpuState(frameState.temporalGpuState);
    frameState.temporalGpuState = undefined;
  }
  if (frameState.activeTemporalGpuState !== undefined) {
    retireTemporalGpuState(frameState.activeTemporalGpuState);
    frameState.activeTemporalGpuState = undefined;
  }
  for (const retiring of frameState.retiringTemporalGpuStates) retireTemporalGpuState(retiring);
  frameState.retiringTemporalGpuStates.clear();
}
