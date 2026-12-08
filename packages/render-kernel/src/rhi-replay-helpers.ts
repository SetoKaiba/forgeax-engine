// Internal record types, WGSL layout parsers, GPU pass timing helpers, and pipeline descriptor builders for rhi-replay.ts.

import type {
  BindGroup,
  BindGroupLayout,
  BindGroupLayoutEntry,
  Buffer,
  ComputePipeline,
  PipelineLayout,
  QuerySet,
  RenderPipeline,
  RhiDevice,
  ShaderModule,
  Texture,
  TextureView,
} from '@forgeax/engine-rhi';
import type { BufferRange } from './buffer-range-pool.js';
import type {
  KernelBlendMode,
  KernelMaterialDesc,
  KernelMeshDesc,
  KernelShaderProgramDesc,
} from './contract.js';
import { type KernelError, kernelErr, ok, type Result } from './errors.js';
import {
  PASS_TAG_DEPTH_PREPASS,
  PASS_TAG_SHADOW_DEPTH,
  RENDER_STATE_ADDITIVE_BLEND,
  RENDER_STATE_ALPHA_BLEND,
} from './pso-key.js';

export interface RhiMeshRecord {
  /** Vertex range: a shared geometry pool page sub-range or a dedicated buffer. */
  vb: BufferRange;
  /** Bytes per vertex inferred at creation; aligns pooled offsets to whole vertices. */
  readonly vertexStrideBytes: number;
  ib?: BufferRange;
  readonly isUint32Index: boolean;
  readonly desc: KernelMeshDesc;
}

export interface RhiTexRecord {
  texture: Texture;
  view: TextureView;
  cubeView?: TextureView;
  arrayView?: TextureView;
  depthView?: TextureView;
  width: number;
  height: number;
  format: GPUTextureFormat;
  samples: number;
  mipLevelCount: number;
  arrayLayerCount: number;
  is3d?: boolean;
  borrowed?: boolean;
}

export interface RhiShaderRecord {
  module: ShaderModule;
  readonly desc: KernelShaderProgramDesc;
  fullscreenPipeline?: RenderPipeline;
  fullscreenPipelineMsaa?: RenderPipeline;
  directPipeline?: RenderPipeline;
  computePipeline?: ComputePipeline;
  computePipelinesBySlots?: Map<string, ComputePipeline>;
}

export interface RhiMaterialRecord {
  readonly desc: KernelMaterialDesc;
  /** Parameter block: a shared uniform page sub-range bound through a dynamic offset. */
  uniform: BufferRange;
  /** Standard-layout group, shared by every material with the same page and textures. */
  bindGroup?: BindGroup | undefined;
  customBindGroup?: BindGroup | undefined;
}

export interface RhiPsoCacheEntry {
  readonly pipeline: RenderPipeline;
  /**
   * Slot-0 vertex stride when pooled meshes may be addressed by base vertex under this
   * pipeline, or 0 when its shader reads `vertex_index` and needs an exact buffer offset.
   */
  readonly poolVertexStride: number;
  readonly is4Bgl: boolean;
  readonly hasCustomMatLayout: boolean;
  readonly colorFormatKey: string;
  readonly shader?: RhiShaderRecord | undefined;
}

export interface RhiPoolTexRecord {
  texture: Texture;
  view: TextureView;
  depthView?: TextureView | undefined;
  width: number;
  height: number;
  format: GPUTextureFormat;
  samples: number;
  mipLevelCount: number;
  arrayLayerCount: number;
  is3d?: boolean;
}

export interface PendingRhiReadback {
  readonly staging: Buffer;
  readonly width: number;
  readonly height: number;
  readonly unpaddedRow: number;
  readonly paddedRow: number;
  readonly format: GPUTextureFormat;
}

export const MIPGEN_WGSL = /* wgsl */ `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_smp: sampler;
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  var uv = array<vec2<f32>, 3>(vec2(0.0, 1.0), vec2(2.0, 1.0), vec2(0.0, -1.0));
  var o: VsOut;
  o.pos = vec4<f32>(p[idx], 0.0, 1.0);
  o.uv = uv[idx];
  return o;
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return textureSample(src_tex, src_smp, in.uv);
}
`;

export const GPU_SHADER_STAGE_VERTEX = 0x1;
export const GPU_SHADER_STAGE_FRAGMENT = 0x2;
export const GPU_SHADER_STAGE_COMPUTE = 0x4;

function resolveTextureSampleType(
  wgsl: string,
  varName: string | undefined,
  typeExpr: string,
): GPUTextureSampleType {
  if (typeExpr.includes('<u32>')) return 'uint';
  if (typeExpr.includes('<i32>')) return 'sint';
  if (varName === undefined || varName.length === 0) return 'float';
  const identRe = new RegExp(`\\b${varName}\\b`, 'g');
  let sawLoad = false;
  let sawOtherUse = false;
  let declarationSkipped = false;
  for (let m = identRe.exec(wgsl); m !== null; m = identRe.exec(wgsl)) {
    const idx = m.index;
    const prefix = wgsl.slice(Math.max(0, idx - 32), idx);
    if (!declarationSkipped && /\bvar\s+$/.test(prefix)) {
      declarationSkipped = true;
      continue;
    }
    if (/\btextureLoad\s*\(\s*$/.test(prefix)) {
      sawLoad = true;
      continue;
    }
    if (/\btexture(?:Dimensions|NumLevels|NumLayers)\s*\(\s*$/.test(prefix)) {
      continue;
    }
    sawOtherUse = true;
    break;
  }
  return sawLoad && !sawOtherUse ? 'unfilterable-float' : 'float';
}

export function parseWgslGroup0Entry(
  binding: number,
  addrSpace: string | undefined,
  typeExpr: string,
  visibility: number,
  sampleType: GPUTextureSampleType = 'float',
): BindGroupLayoutEntry | undefined {
  if (addrSpace !== undefined) {
    if (addrSpace.startsWith('uniform')) {
      return { binding, visibility, buffer: { type: 'uniform' } };
    }
    if (addrSpace.startsWith('storage')) {
      const readWrite = addrSpace.includes('read_write');
      return { binding, visibility, buffer: { type: readWrite ? 'storage' : 'read-only-storage' } };
    }
  }
  if (typeExpr.startsWith('sampler_comparison')) {
    return { binding, visibility, sampler: { type: 'comparison' } };
  }
  if (typeExpr.startsWith('sampler')) {
    return { binding, visibility, sampler: { type: 'filtering' } };
  }
  if (typeExpr.startsWith('texture_depth_2d_array')) {
    return { binding, visibility, texture: { sampleType: 'depth', viewDimension: '2d-array' } };
  }
  if (typeExpr.startsWith('texture_depth_cube')) {
    return { binding, visibility, texture: { sampleType: 'depth', viewDimension: 'cube' } };
  }
  if (typeExpr.startsWith('texture_depth_2d')) {
    return { binding, visibility, texture: { sampleType: 'depth', viewDimension: '2d' } };
  }
  if (typeExpr.startsWith('texture_cube')) {
    return { binding, visibility, texture: { sampleType, viewDimension: 'cube' } };
  }
  if (typeExpr.startsWith('texture_3d')) {
    return { binding, visibility, texture: { sampleType, viewDimension: '3d' } };
  }
  if (typeExpr.startsWith('texture_2d_array')) {
    return { binding, visibility, texture: { sampleType, viewDimension: '2d-array' } };
  }
  if (typeExpr.startsWith('texture_2d')) {
    return { binding, visibility, texture: { sampleType, viewDimension: '2d' } };
  }
  return undefined;
}

export const WGSL_GROUP_RE =
  /@group\s*\(\s*(\d+)\s*\)\s*@binding\s*\(\s*(\d+)\s*\)\s*var(?:\s*<\s*([^>]+)\s*>)?\s+([A-Za-z_]\w*)\s*:\s*([^;]+);/g;

export function collectFrameSetBindingSlots(
  words: Uint32Array,
  start: number,
): { readonly slots: ReadonlySet<number>; readonly key: string } {
  const slots = new Set<number>();
  const end = start + ((words[start] as number) >>> 16);
  for (let cursor = start + 3; cursor < end; cursor += 3) {
    slots.add((words[cursor] as number) & 0xffff);
  }
  const sorted = [...slots].sort((a, b) => a - b);
  return { slots, key: sorted.join(',') };
}

export function parseGroupBindGroupLayoutEntries(
  wgsl: string,
  groupIndex: number,
  isCompute: boolean,
  allowedBindings?: ReadonlySet<number>,
): BindGroupLayoutEntry[] {
  const visibility = isCompute
    ? GPU_SHADER_STAGE_COMPUTE
    : GPU_SHADER_STAGE_VERTEX | GPU_SHADER_STAGE_FRAGMENT;
  const entries: BindGroupLayoutEntry[] = [];
  const seen = new Set<number>();
  WGSL_GROUP_RE.lastIndex = 0;
  for (let match = WGSL_GROUP_RE.exec(wgsl); match !== null; match = WGSL_GROUP_RE.exec(wgsl)) {
    const group = Number.parseInt(match[1] ?? '', 10);
    if (group !== groupIndex) continue;
    const binding = Number.parseInt(match[2] ?? '', 10);
    if (!Number.isInteger(binding) || seen.has(binding)) continue;
    if (allowedBindings !== undefined && !allowedBindings.has(binding)) continue;
    const typeExpr = (match[5] ?? '').trim();
    const entry = parseWgslGroup0Entry(
      binding,
      match[3]?.trim(),
      typeExpr,
      visibility,
      resolveTextureSampleType(wgsl, match[4]?.trim(), typeExpr),
    );
    if (entry !== undefined) {
      seen.add(binding);
      entries.push(entry);
    }
  }
  return entries;
}

export const GPU_USAGE_MAP_READ = 0x0001;
export const GPU_USAGE_COPY_SRC = 0x0004;
export const GPU_USAGE_COPY_DST = 0x0008;
export const GPU_USAGE_INDEX = 0x0010;
export const GPU_USAGE_VERTEX = 0x0020;
export const GPU_USAGE_UNIFORM = 0x0040;
export const GPU_USAGE_QUERY_RESOLVE = 0x0200;
export const GPU_MAP_MODE_READ = 0x0001;
export const TIMING_QUERY_RESOLVE_ALIGN = 256;
export const TIMING_QUERY_RESULT_BYTES = 8;
export const GPU_TEX_COPY_SRC = 0x01;
export const GPU_TEX_COPY_DST = 0x02;
export const GPU_TEX_TEXTURE_BINDING = 0x04;
export const GPU_TEX_RENDER_ATTACHMENT = 0x10;

export const RHI_REPLAY_HOOKS_SYMBOL = Symbol.for('forgeax.render-kernel.rhi-replay-hooks');

export interface RhiReplaySubmitFault {
  readonly code?: string | undefined;
  readonly expected?: string | undefined;
  readonly hint?: string | undefined;
  readonly message?: string | undefined;
}

export interface RhiReplayPassTimingSample {
  readonly labelId: number;
  readonly passKind: 'raster' | 'compute';
  readonly executionIndex: number;
  readonly beginningTick: bigint;
  readonly endTick: bigint;
  readonly durationNanoseconds: number;
  readonly equalTicks: boolean;
  readonly invertedTicks: boolean;
}

export interface RhiReplayFrameTimingData {
  readonly timestampPeriodNanoseconds: number;
  readonly passCapacity: number;
  readonly droppedPassCount: number;
  readonly passes: readonly RhiReplayPassTimingSample[];
}

export interface RhiReplayFrameTimingHandle {
  readonly resolve: () => Promise<Result<RhiReplayFrameTimingData, KernelError>>;
  readonly release: () => void;
}

export interface RhiReplayGpuPassTimingHooks {
  readonly maxPassesPerFrame: number;
  readonly maxFramesInFlight: number;
  readonly onFrameTimingCapture?: ((handle: RhiReplayFrameTimingHandle) => void) | undefined;
}

export interface RhiReplayDeviceHooks {
  readonly beforeSubmit?: ((device: RhiDevice) => RhiReplaySubmitFault | undefined) | undefined;
  readonly onFrameBoundary?: (() => void) | undefined;
  readonly gpuPassTiming?: RhiReplayGpuPassTimingHooks | undefined;
  readonly resolvePassLabel?:
    | ((labelId: number, kind: 'raster' | 'compute') => string | undefined)
    | undefined;
}

export function getRhiReplayHookRegistry(): WeakMap<object, RhiReplayDeviceHooks> {
  const host = globalThis as Record<symbol, WeakMap<object, RhiReplayDeviceHooks> | undefined>;
  let registry = host[RHI_REPLAY_HOOKS_SYMBOL];
  if (registry === undefined) {
    registry = new WeakMap<object, RhiReplayDeviceHooks>();
    host[RHI_REPLAY_HOOKS_SYMBOL] = registry;
  }
  return registry;
}

export function registerRhiReplayHooks(device: RhiDevice, hooks: RhiReplayDeviceHooks): void {
  getRhiReplayHookRegistry().set(device as unknown as object, hooks);
}

export function unregisterRhiReplayHooks(device: RhiDevice): void {
  getRhiReplayHookRegistry().delete(device as unknown as object);
}

export function getRhiReplayHooks(device: RhiDevice): RhiReplayDeviceHooks | undefined {
  return getRhiReplayHookRegistry().get(device as unknown as object);
}

export interface RhiReplayRecordedPass {
  readonly labelId: number;
  readonly passKind: 'raster' | 'compute';
  readonly executionIndex: number;
  readonly beginQueryIndex: number;
  readonly endQueryIndex: number;
}

export interface RhiReplayTimingSlot {
  readonly queryCount: number;
  readonly passCapacity: number;
  readonly querySet: QuerySet;
  readonly resolveBuffer: Buffer;
  readonly readbackBuffer: Buffer;
  inUse: boolean;
  generation: number;
  nextQueryIndex: number;
  droppedPassCount: number;
  readonly passes: RhiReplayRecordedPass[];
}

export function destroyTimingSlot(device: RhiDevice, slot: RhiReplayTimingSlot): void {
  device.destroyBuffer(slot.resolveBuffer);
  device.destroyBuffer(slot.readbackBuffer);
  device.destroyQuerySet(slot.querySet);
}

export function createTimingSlot(
  device: RhiDevice,
  passCapacity: number,
  slotIndex: number,
): RhiReplayTimingSlot | undefined {
  const queryCount = passCapacity * 2;
  const qsRes = device.createQuerySet({
    label: `kernel.timing.qs.${slotIndex}`,
    type: 'timestamp',
    count: queryCount,
  });
  if (!qsRes.ok) return undefined;
  const rawBytes = queryCount * TIMING_QUERY_RESULT_BYTES;
  const alignedBytes =
    Math.ceil(rawBytes / TIMING_QUERY_RESOLVE_ALIGN) * TIMING_QUERY_RESOLVE_ALIGN;
  const resolveRes = device.createBuffer({
    label: `kernel.timing.resolve.${slotIndex}`,
    size: alignedBytes,
    usage: GPU_USAGE_QUERY_RESOLVE | GPU_USAGE_COPY_SRC,
  });
  if (!resolveRes.ok) {
    device.destroyQuerySet(qsRes.value);
    return undefined;
  }
  const readbackRes = device.createBuffer({
    label: `kernel.timing.readback.${slotIndex}`,
    size: alignedBytes,
    usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ,
  });
  if (!readbackRes.ok) {
    device.destroyBuffer(resolveRes.value);
    device.destroyQuerySet(qsRes.value);
    return undefined;
  }
  return {
    queryCount,
    passCapacity,
    querySet: qsRes.value,
    resolveBuffer: resolveRes.value,
    readbackBuffer: readbackRes.value,
    inUse: false,
    generation: 0,
    nextQueryIndex: 0,
    droppedPassCount: 0,
    passes: [],
  };
}

export function decodeTimingSamplesFromBytes(
  bytes: ArrayBuffer,
  recordedPasses: readonly RhiReplayRecordedPass[],
  timestampPeriodNanoseconds: number,
): RhiReplayPassTimingSample[] {
  const view = new DataView(bytes);
  const out: RhiReplayPassTimingSample[] = [];
  for (let i = 0; i < recordedPasses.length; i++) {
    const rec = recordedPasses[i] as RhiReplayRecordedPass;
    const beginningTick = view.getBigUint64(rec.beginQueryIndex * TIMING_QUERY_RESULT_BYTES, true);
    const endTick = view.getBigUint64(rec.endQueryIndex * TIMING_QUERY_RESULT_BYTES, true);
    const invertedTicks = endTick < beginningTick;
    const equalTicks = endTick === beginningTick;
    const deltaTicks = invertedTicks ? 0n : endTick - beginningTick;
    out.push({
      labelId: rec.labelId,
      passKind: rec.passKind,
      executionIndex: rec.executionIndex,
      beginningTick,
      endTick,
      durationNanoseconds: Number(deltaTicks) * timestampPeriodNanoseconds,
      equalTicks,
      invertedTicks,
    });
  }
  return out;
}

export async function mapAndDecodeTimingSlot(
  slot: RhiReplayTimingSlot,
  recordedPasses: readonly RhiReplayRecordedPass[],
  queryCountUsed: number,
  timestampPeriodNanoseconds: number,
  droppedPassCount: number,
  isAlive: () => boolean,
  releaseSlot: () => void,
): Promise<Result<RhiReplayFrameTimingData, KernelError>> {
  if (!isAlive()) {
    releaseSlot();
    return kernelErr(
      'kernel-disposed',
      'RhiPhysicalExecutor.gpuPassTiming',
      'timing-session-disposed',
      'timing pool was disposed before readback',
    );
  }
  if (queryCountUsed === 0 || recordedPasses.length === 0) {
    releaseSlot();
    return ok({
      timestampPeriodNanoseconds,
      passCapacity: slot.passCapacity,
      droppedPassCount,
      passes: [],
    });
  }
  const byteLength = queryCountUsed * TIMING_QUERY_RESULT_BYTES;
  if (typeof slot.readbackBuffer.mapAsync !== 'function') {
    releaseSlot();
    return kernelErr(
      'kernel-capability-unsupported',
      'RhiPhysicalExecutor.gpuPassTiming',
      'timestamp-readback-failed',
      'timing readback buffer does not implement mapAsync',
    );
  }
  try {
    const mapped = await slot.readbackBuffer.mapAsync(GPU_MAP_MODE_READ, 0, byteLength);
    if (!mapped.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor.gpuPassTiming',
        'timestamp-readback-failed',
        mapped.error.hint,
      );
    }
    try {
      const range = mapped.value.getMappedRange(0, byteLength);
      if (!range.ok) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor.gpuPassTiming',
          'timestamp-readback-failed',
          range.error.hint,
        );
      }
      const copy = range.value.slice(0);
      const passes = decodeTimingSamplesFromBytes(copy, recordedPasses, timestampPeriodNanoseconds);
      return ok({
        timestampPeriodNanoseconds,
        passCapacity: slot.passCapacity,
        droppedPassCount,
        passes,
      });
    } finally {
      mapped.value.unmap();
    }
  } finally {
    releaseSlot();
  }
}

export interface CopyTextureOriginOverride {
  readonly srcX: number;
  readonly srcY: number;
  readonly dstX: number;
  readonly dstY: number;
}

export const copyTextureOriginOverrides = new Map<number, CopyTextureOriginOverride>();

/** Internal hook allowing StandardRenderer snapshot passes to specify sub-region copy origins without altering WASM opcode layout. */
export function setKernelCopyTextureOrigin(
  dstTextureId: number,
  srcX: number,
  srcY: number,
  dstX = 0,
  dstY = 0,
): void {
  copyTextureOriginOverrides.set(dstTextureId >>> 0, { srcX, srcY, dstX, dstY });
}

export function consumeKernelCopyTextureOrigin(
  dstTextureId: number,
): CopyTextureOriginOverride | undefined {
  const key = dstTextureId >>> 0;
  const found = copyTextureOriginOverrides.get(key);
  if (found !== undefined) copyTextureOriginOverrides.delete(key);
  return found;
}

export function toGpuBlendState(mode?: KernelBlendMode): GPUBlendState | undefined {
  if (mode === 'alpha') {
    return {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
  }
  if (mode === 'premultiplied') {
    return {
      color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };
  }
  if (mode === 'additive') {
    return {
      color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    };
  }
  if (mode === 'multiply') {
    return {
      color: { srcFactor: 'zero', dstFactor: 'src', operation: 'add' },
      alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
    };
  }
  if (mode === 'subtractive') {
    return {
      color: { srcFactor: 'zero', dstFactor: 'one-minus-src', operation: 'add' },
      alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
    };
  }
  return undefined;
}

function fragmentWritesLocation(code: string, entryPoint: string, location: number): boolean {
  if (location <= 0) return true;
  const locToken = `@location(${location})`;
  if (!code.includes(locToken)) return false;
  const escaped = entryPoint.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const fnRe = new RegExp(`fn\\s+${escaped}\\s*\\([\\s\\S]*?\\)\\s*->\\s*([^\\{\\s]+)`);
  const fnMatch = fnRe.exec(code);
  if (fnMatch === null) return false;
  const ret = (fnMatch[1] ?? '').trim();
  if (ret.startsWith('@location')) return ret.startsWith(locToken);
  const structRe = new RegExp(`struct\\s+${ret}\\s*\\{([^}]*)\\}`);
  const structMatch = structRe.exec(code);
  return structMatch !== null && (structMatch[1] ?? '').includes(locToken);
}

export function buildRhiColorTargets(
  desc: KernelShaderProgramDesc,
  colorFormatsOverride?: readonly GPUTextureFormat[],
): GPUColorTargetState[] {
  const defaultBlend = desc.blendState ?? toGpuBlendState(desc.blendMode);
  if (desc.colorTargets !== undefined && desc.colorTargets.length > 0) {
    return desc.colorTargets.map((ct, idx) => {
      const blend =
        ct.blendState ??
        (ct.blendMode === 'none' ? undefined : (toGpuBlendState(ct.blendMode) ?? defaultBlend));
      const fmt =
        colorFormatsOverride !== undefined && colorFormatsOverride[idx] !== undefined
          ? (colorFormatsOverride[idx] as GPUTextureFormat)
          : ct.format;
      return {
        format: fmt,
        ...(blend === undefined ? {} : { blend }),
        ...(ct.writeMask === undefined ? {} : { writeMask: ct.writeMask }),
      };
    });
  }
  const formats =
    colorFormatsOverride !== undefined && colorFormatsOverride.length > 0
      ? colorFormatsOverride
      : (desc.colorFormats ?? ['rgba8unorm']);
  const fragEntry = desc.fragmentEntryPoint ?? 'fs_main';
  return formats.map((format, index) => ({
    format,
    ...(defaultBlend === undefined ? {} : { blend: defaultBlend }),
    ...(index > 0 && !fragmentWritesLocation(desc.code, fragEntry, index) ? { writeMask: 0 } : {}),
  }));
}

export function buildRhiDepthStencil(
  desc: KernelShaderProgramDesc,
  defaultWrite: boolean,
  defaultCompare: GPUCompareFunction,
  depthFormatOverride?: GPUTextureFormat,
): GPUDepthStencilState | undefined {
  if (desc.depthStencil !== undefined) {
    const ds = desc.depthStencil;
    return {
      format: depthFormatOverride ?? ds.format,
      depthWriteEnabled: ds.depthWriteEnabled ?? defaultWrite,
      depthCompare: ds.depthCompare ?? defaultCompare,
      ...(ds.depthBias === undefined ? {} : { depthBias: ds.depthBias }),
      ...(ds.depthBiasSlopeScale === undefined
        ? {}
        : { depthBiasSlopeScale: ds.depthBiasSlopeScale }),
      ...(ds.depthBiasClamp === undefined ? {} : { depthBiasClamp: ds.depthBiasClamp }),
      ...(ds.stencilFront === undefined ? {} : { stencilFront: ds.stencilFront }),
      ...(ds.stencilBack === undefined ? {} : { stencilBack: ds.stencilBack }),
      ...(ds.stencilReadMask === undefined ? {} : { stencilReadMask: ds.stencilReadMask }),
      ...(ds.stencilWriteMask === undefined ? {} : { stencilWriteMask: ds.stencilWriteMask }),
    };
  }
  if (desc.depthFormat === undefined) return undefined;
  return {
    format: depthFormatOverride ?? desc.depthFormat,
    depthWriteEnabled: defaultWrite,
    depthCompare: defaultCompare,
  };
}

export function formatHasStencilAspect(format: GPUTextureFormat | undefined): boolean {
  return (
    format === 'depth24plus-stencil8' || format === 'depth32float-stencil8' || format === 'stencil8'
  );
}

export function isDepthOnlyShaderDesc(desc: KernelShaderProgramDesc): boolean {
  if (desc.fragmentEntryPoint !== undefined) return false;
  if (desc.colorFormats !== undefined && desc.colorFormats.length > 0) return false;
  if (desc.colorTargets !== undefined && desc.colorTargets.length > 0) return false;
  return desc.depthFormat !== undefined || desc.depthStencil !== undefined;
}

export function decodeRenderStateDepthCompare(renderStateBits: number): GPUCompareFunction {
  const code = (renderStateBits >>> 1) & 0x3;
  if (code === 1) return 'greater-equal';
  if (code === 2) return 'less';
  if (code === 3) return 'always';
  return 'less-equal';
}

export function decodeRenderStateCullMode(renderStateBits: number): GPUCullMode | undefined {
  const code = (renderStateBits >>> 3) & 0x3;
  if (code === 1) return 'back';
  if (code === 2) return 'front';
  return undefined;
}

export function buildRhiPrimitiveState(
  desc: KernelShaderProgramDesc,
  renderStateBits: number,
): GPUPrimitiveState {
  const cullMode = desc.cullMode ?? decodeRenderStateCullMode(renderStateBits);
  return {
    topology: desc.primitiveTopology ?? 'triangle-list',
    ...(cullMode === undefined ? {} : { cullMode }),
    ...(desc.frontFace === undefined ? {} : { frontFace: desc.frontFace }),
  };
}

export function resolveAlphaBlendDesc(
  desc: KernelShaderProgramDesc,
  renderStateBits: number,
): KernelShaderProgramDesc {
  if (desc.blendMode !== undefined || desc.blendState !== undefined) return desc;
  if ((renderStateBits & RENDER_STATE_ADDITIVE_BLEND) !== 0) {
    return { ...desc, blendMode: 'additive' as const };
  }
  if ((renderStateBits & RENDER_STATE_ALPHA_BLEND) !== 0) {
    return { ...desc, blendMode: 'alpha' as const };
  }
  return desc;
}

export function buildRhiMultisampleState(
  desc: KernelShaderProgramDesc,
  sampleCountOverride?: 1 | 4,
): GPUMultisampleState {
  const count = desc.sampleCount ?? sampleCountOverride ?? 1;
  return {
    count,
    ...(count > 1 && desc.alphaToCoverage === true ? { alphaToCoverageEnabled: true } : {}),
  };
}

/** Slot-0 stride usable for base-vertex addressing of pooled meshes; 0 disables it. */
export function poolVertexStrideOf(shader: RhiShaderRecord): number {
  const layout = shader.desc.vertexBufferLayouts?.[0];
  if (layout === undefined || layout.stepMode === 'instance') return 0;
  // A base vertex advances every per-vertex slot, but only slot 0 stays bound at the page start.
  const layouts = shader.desc.vertexBufferLayouts ?? [];
  if (layouts.some((other, slot) => slot > 0 && other.stepMode !== 'instance')) return 0;
  if (shader.desc.code.includes('vertex_index')) return 0;
  return layout.arrayStride > 0 ? layout.arrayStride : 0;
}

export function buildRhiRenderPipelineDesc(
  shader: { desc: KernelShaderProgramDesc; module: ShaderModule },
  slotId: number,
  passTag: number,
  renderStateBits: number,
  pipelineLayout: import('@forgeax/engine-rhi').PipelineLayout | 'auto',
  sampleCountOverride?: 1 | 4,
  colorFormatsOverride?: readonly GPUTextureFormat[],
  depthFormatOverride?: GPUTextureFormat,
): Parameters<RhiDevice['createRenderPipeline']>[0] {
  const { desc, module } = shader;
  const depthOnly =
    passTag === PASS_TAG_SHADOW_DEPTH ||
    passTag === PASS_TAG_DEPTH_PREPASS ||
    isDepthOnlyShaderDesc(desc);
  const depthWrite =
    passTag === PASS_TAG_SHADOW_DEPTH || renderStateBits === 0 || (renderStateBits & 1) !== 0;
  const depthCompare = decodeRenderStateDepthCompare(renderStateBits);
  const rawDepthStencil = buildRhiDepthStencil(desc, depthWrite, depthCompare, depthFormatOverride);
  const depthStencil = rawDepthStencil;
  const alphaBlendDesc = resolveAlphaBlendDesc(desc, renderStateBits);
  const label = desc.label ? `${desc.label}.pso.${slotId}` : `kernel.pso.${slotId}`;
  return {
    label,
    layout: pipelineLayout,
    vertex: {
      module,
      entryPoint: desc.vertexEntryPoint ?? 'vs_main',
      buffers: [...(desc.vertexBufferLayouts ?? [])],
    },
    ...(depthOnly
      ? desc.fragmentEntryPoint !== undefined
        ? {
            fragment: {
              module,
              entryPoint: desc.fragmentEntryPoint,
              targets: [],
            },
          }
        : {}
      : {
          fragment: {
            module,
            entryPoint: desc.fragmentEntryPoint ?? 'fs_main',
            targets: buildRhiColorTargets(alphaBlendDesc, colorFormatsOverride),
          },
        }),
    primitive: buildRhiPrimitiveState(desc, renderStateBits),
    ...(depthStencil === undefined ? {} : { depthStencil }),
    multisample: buildRhiMultisampleState(desc, sampleCountOverride),
  };
}

export function alignBufferBytes4(bytes: Uint8Array): Uint8Array {
  const alignedLen = (bytes.byteLength + 3) & ~3;
  if (alignedLen === bytes.byteLength) return bytes;
  const padded = new Uint8Array(alignedLen);
  padded.set(bytes);
  return padded;
}

export interface ExplicitShaderGroupLayout {
  readonly bgl0: BindGroupLayout;
  readonly bgl1?: BindGroupLayout | undefined;
  readonly pipelineLayout: PipelineLayout;
}

export function createExplicitShaderGroupLayout(
  device: RhiDevice,
  cacheKey: string,
  wgsl: string,
  isCompute: boolean,
  allowedGroup0Bindings?: ReadonlySet<number>,
): ExplicitShaderGroupLayout | undefined {
  const entries0 = parseGroupBindGroupLayoutEntries(wgsl, 0, isCompute, allowedGroup0Bindings);
  const entries1 = parseGroupBindGroupLayoutEntries(wgsl, 1, isCompute);
  if (entries0.length === 0 && entries1.length === 0) return undefined;
  const bgl0Res = device.createBindGroupLayout({
    label: `kernel.explicit.bgl0.${cacheKey}`,
    entries: entries0,
  });
  if (!bgl0Res.ok) return undefined;
  let bgl1: BindGroupLayout | undefined;
  const layouts: BindGroupLayout[] = [bgl0Res.value];
  if (entries1.length > 0) {
    const bgl1Res = device.createBindGroupLayout({
      label: `kernel.explicit.bgl1.${cacheKey}`,
      entries: entries1,
    });
    if (!bgl1Res.ok) return undefined;
    bgl1 = bgl1Res.value;
    layouts.push(bgl1);
  }
  const plRes = device.createPipelineLayout({
    label: `kernel.explicit.pl.${cacheKey}`,
    bindGroupLayouts: layouts,
  });
  if (!plRes.ok) return undefined;
  return {
    bgl0: bgl0Res.value,
    ...(bgl1 === undefined ? {} : { bgl1 }),
    pipelineLayout: plRes.value,
  };
}
