// Zero-allocation linear physical command stream executor onto any @forgeax/engine-rhi device.
// Because every GPU command executes through RhiDevice/RhiCommandEncoder, @forgeax/engine-rhi-debug
// captures, decodes, inspects, and replays both TS Kernel and Rust WASM Kernel frames natively.

import type {
  BindGroup,
  BindGroupEntry,
  BindGroupLayout,
  Buffer,
  CommandBuffer,
  ComputePipeline,
  PipelineLayout,
  RenderPassColorAttachment,
  RenderPassDepthStencilAttachment,
  RenderPassTimestampWrites,
  RenderPipeline,
  RhiCommandEncoder,
  RhiComputePassEncoder,
  RhiComputePipelineOps,
  RhiDevice,
  RhiRenderPassEncoder,
  RhiRenderPipelineOps,
  Sampler,
  ShaderModule,
  Texture,
  TextureView,
} from '@forgeax/engine-rhi';
import {
  type BufferRange,
  BufferRangePool,
  type BufferRangePoolStats,
  rangeAlignment,
} from './buffer-range-pool.js';
import {
  BINDING_KIND_BUFFER,
  BINDING_KIND_DYNAMIC_TEXTURE,
  BINDING_KIND_SAMPLER,
  BINDING_KIND_SCENE_RT_INSTANCES,
  BINDING_KIND_SCENE_RT_TRIANGLES,
  BINDING_KIND_SCENE_TLAS,
  BINDING_KIND_TEMP_TEXTURE,
  BINDING_KIND_TEXTURE,
  BINDING_KIND_UNIFORM_SLICE,
  BINDING_TEX_CUBE_VIEW_FLAG,
  BINDING_TEX_SUBRESOURCE_FLAG,
  bitsToF32,
  LOAD_OP_LOAD,
  PHYS_BEGIN_COMPUTE_PASS,
  PHYS_BEGIN_RENDER_PASS,
  PHYS_COPY_BUFFER,
  PHYS_COPY_TEXTURE,
  PHYS_DEF_BINDING_SET,
  PHYS_DISPATCH,
  PHYS_DISPATCH_INDIRECT,
  PHYS_DRAW,
  PHYS_DRAW_FULLSCREEN,
  PHYS_DRAW_INDEXED,
  PHYS_DRAW_INDIRECT,
  PHYS_END_COMPUTE_PASS,
  PHYS_END_RENDER_PASS,
  PHYS_ENSURE_POOL_TEX,
  PHYS_GENERATE_MIPS,
  PHYS_REQUEST_READBACK,
  PHYS_RETIRE_POOL_TEX,
  PHYS_SET_BIND_GROUP,
  PHYS_SET_IB,
  PHYS_SET_PSO,
  PHYS_SET_SCISSOR,
  PHYS_SET_STENCIL_REF,
  PHYS_SET_VB,
  PHYS_SET_VIEWPORT,
  STORE_OP_DISCARD,
} from './command-stream.js';
import type {
  KernelBufferDesc,
  KernelCreateShaderModuleImmediate,
  KernelDirectClearDesc,
  KernelDirectCustomDrawDesc,
  KernelMaterialDesc,
  KernelMeshDesc,
  KernelReadbackResult,
  KernelSamplerDesc,
  KernelSceneLightFunctions,
  KernelShaderProgramDesc,
  KernelTextureDesc,
} from './contract.js';
import {
  type DynamicTextureDesc,
  type DynamicTextureUploadSource,
  isByteDynamicSource,
  textureFormatBlockLayout,
  textureFormatBytesPerPixel,
  textureFormatCodeToGPUTextureFormat,
} from './dynamic-texture.js';
import { type KernelError, kernelErr, ok, type Result } from './errors.js';
import { INVALID_HANDLE, TEMP_TEXTURE_TAG_BIT } from './handles.js';
import { KERNEL_LIGHT_FUNCTION_FALLBACK_WGSL } from './pipeline/shared-shaders.js';
import {
  BGL_SLOT_INSTANCES,
  BGL_SLOT_MATERIAL,
  BGL_SLOT_MESH_SCENE,
  BGL_SLOT_VIEW,
  LAYOUT_FAMILY_SCENE_4BGL,
  psoKeyBigInt,
  VIEW_UNIFORM_SLOT_STRIDE,
} from './pso-key.js';
import {
  alignBufferBytes4,
  buildRhiColorTargets,
  buildRhiDepthStencil,
  buildRhiRenderPipelineDesc,
  collectFrameSetBindingSlots,
  consumeKernelCopyTextureOrigin,
  createExplicitShaderGroupLayout,
  createTimingSlot,
  destroyTimingSlot,
  type ExplicitShaderGroupLayout,
  formatHasStencilAspect,
  GPU_TEX_COPY_DST,
  GPU_TEX_COPY_SRC,
  GPU_TEX_RENDER_ATTACHMENT,
  GPU_TEX_TEXTURE_BINDING,
  GPU_USAGE_COPY_DST,
  GPU_USAGE_INDEX,
  GPU_USAGE_MAP_READ,
  GPU_USAGE_UNIFORM,
  GPU_USAGE_VERTEX,
  getRhiReplayHooks,
  MIPGEN_WGSL,
  mapAndDecodeTimingSlot,
  type PendingRhiReadback,
  poolVertexStrideOf,
  type RhiMaterialRecord,
  type RhiMeshRecord,
  type RhiPoolTexRecord,
  type RhiPsoCacheEntry,
  type RhiReplayDeviceHooks,
  type RhiReplayFrameTimingData,
  type RhiReplayFrameTimingHandle,
  type RhiReplayGpuPassTimingHooks,
  type RhiReplayPassTimingSample,
  type RhiReplaySubmitFault,
  type RhiReplayTimingSlot,
  type RhiShaderRecord,
  type RhiTexRecord,
  registerRhiReplayHooks,
  setKernelCopyTextureOrigin,
  TIMING_QUERY_RESULT_BYTES,
  unregisterRhiReplayHooks,
} from './rhi-replay-helpers.js';
import {
  FrameBindGroupCache,
  RhiScene4BglState,
  supportsSceneLightFunctionAtlas,
} from './rhi-scene-4bgl.js';

export {
  getRhiReplayHooks,
  type RhiReplayDeviceHooks,
  type RhiReplayFrameTimingData,
  type RhiReplayFrameTimingHandle,
  type RhiReplayGpuPassTimingHooks,
  type RhiReplayPassTimingSample,
  type RhiReplaySubmitFault,
  registerRhiReplayHooks,
  setKernelCopyTextureOrigin,
  unregisterRhiReplayHooks,
};

const MAX_DENSE_HANDLE_SLOT = 65_536;
/** One uniform page holds 1,024 minimum-size material parameter blocks. */
const MATERIAL_UNIFORM_PAGE_BYTES = 256 * 1024;
/** WebGPU's default `minUniformBufferOffsetAlignment`; dynamic offsets must be multiples. */
const MATERIAL_UNIFORM_OFFSET_ALIGNMENT = 256;
const HANDLE_SLOT_MASK = 0xfffff;

/**
 * Owns physical `@forgeax/engine-rhi` handles indexed by kernel `u32` IDs and executes
 * resolved `PHYS_*` streams from `WasmRenderKernel`.
 */
export class RhiPhysicalExecutor {
  readonly device: RhiDevice;
  private readonly createShaderModuleImmediateFn: KernelCreateShaderModuleImmediate | undefined;
  private readonly meshes = new Map<number, RhiMeshRecord>();
  private readonly meshBySlot: (RhiMeshRecord | undefined)[] = [];
  private readonly meshIdBySlot: number[] = [];
  private readonly textures = new Map<number, RhiTexRecord>();
  private readonly dynamicTextures = new Map<number, RhiTexRecord>();
  private readonly buffers = new Map<number, Buffer>();
  private readonly samplers = new Map<number, Sampler>();
  private readonly shaders = new Map<number, RhiShaderRecord>();
  private readonly shadersByLow24 = new Map<number, RhiShaderRecord>();
  private readonly materials = new Map<number, RhiMaterialRecord>();
  private readonly matBgBySlot: (BindGroup | undefined)[] = [];
  private readonly matIdBySlot: number[] = [];
  private readonly customMatBgBySlot: (BindGroup | undefined)[] = [];
  private readonly customMatIdBySlot: number[] = [];
  private readonly poolTextures = new Map<number, RhiPoolTexRecord>();
  private readonly externalSurfaces = new Map<
    number,
    { texture: Texture; view: TextureView; width: number; height: number; format: GPUTextureFormat }
  >();
  private readonly externalPipelines = new Map<number, RenderPipeline>();
  private readonly psoByKey = new Map<bigint, RhiPsoCacheEntry>();
  private readonly psoBySlot = new Map<number, RhiPsoCacheEntry>();
  private readonly psoBySlotArr: (RhiPsoCacheEntry | undefined)[] = [];
  private readonly psoBySlotMsaa = new Map<number, RhiPsoCacheEntry>();
  private readonly frameBgCache = new FrameBindGroupCache();
  private readonly bgKeyScratch = new Int32Array(128);
  private readonly viewOffsetScratch = [0];
  private readonly frameBindingOffsets = new Map<number, number>();
  private readonly frameExternalMatBgs = new Map<number, BindGroup>();
  private readonly scene4Bgl: RhiScene4BglState | undefined;
  private sceneLightFunctionWgsl: string | undefined;
  private pendingSceneLightFunctionWgsl: string | undefined;
  private sceneLightFunctionsActivated = false;
  private readonly sceneLightFunctionFrameGroups = new Map<number, BindGroup>();
  private readonly sceneLightFunctionOffsets: number[] = [];
  private frameUniformBuffer: Buffer | undefined;
  private frameUniformCapacity = 0;
  private batchEncoder: RhiCommandEncoder | undefined;
  private batchUniformBuf: Buffer | undefined;
  private batchUniformCapacity = 0;
  private batchUniformOffset = 0;
  private activeRenderPass: RhiRenderPassEncoder | undefined;
  private activePassSampleCount: 1 | 4 = 1;
  private activePassColorFormats: GPUTextureFormat[] = [];
  private activePassColorFormatKey = '';
  private activePassDepthFormat: GPUTextureFormat | undefined = undefined;
  private activePassLayeredClear = false;
  private activePassDrewWork = false;
  private readonly psoByKeyByFmt = new Map<string, RhiPsoCacheEntry>();
  private activeRenderPipeline: RenderPipeline | undefined;
  private activePsoIs4Bgl = false;
  private activePsoHasCustomMatLayout = false;
  /** Slot-0 stride of the active pipeline when base-vertex pooling applies, else 0. */
  private activePsoPoolStride = 0;
  // Physical slot-0 vertex and index bindings of the active render pass, and the pooled
  // offsets of the logically bound mesh that draws still apply as base vertex / first index.
  private boundVb: Buffer | undefined;
  private boundVbOffset = 0;
  private pendingVbOffset = 0;
  private boundIb: Buffer | undefined;
  private boundIbOffset = 0;
  private boundIbUint32 = false;
  private indexBase = 0;
  /** Material parameter blocks; one bind group serves every block on a page. */
  private readonly uniformPool: BufferRangePool;
  private readonly sharedMaterialBgs = new Map<string, BindGroup>();
  private readonly matOffsetBySlot: number[] = [];
  private readonly matOffsetScratch: number[] = [0];
  private readonly vertexPool: BufferRangePool;
  private readonly indexPool: BufferRangePool;
  private readonly poolGeometry: boolean;
  private boundScene4BglGroups = false;
  private currentViewOffset = 0;
  private currentStreamUniformBase = 0;
  private multiViewBatchActive = false;
  private multiViewEncoder: RhiCommandEncoder | undefined;
  private multiViewUniformCursor = 0;
  private readonly multiViewRetiredTextures: Texture[] = [];
  private readonly multiViewRetiredBuffers: Buffer[] = [];
  private readonly multiViewSubmitWaiters: (() => void)[] = [];
  private currentExtraBindings = 0;
  private activeComputePass: RhiComputePassEncoder | undefined;
  private mipgenShader: ShaderModule | undefined;
  private mipgenSampler: Sampler | undefined;
  private readonly mipgenPipelines = new Map<GPUTextureFormat, RenderPipeline>();
  private readonly explicitPsoBgl0 = new WeakMap<object, BindGroupLayout>();
  private readonly explicitPsoBgl1 = new WeakMap<object, BindGroupLayout>();
  private readonly explicitShaderLayouts = new Map<string, ExplicitShaderGroupLayout>();
  private readonly pendingReadbacks = new Map<number, PendingRhiReadback>();
  private timingSlots: RhiReplayTimingSlot[] = [];
  private timingConfigPassCapacity = 0;
  private timingConfigMaxInFlight = 0;
  private activeTimingSlot: RhiReplayTimingSlot | undefined;
  private timingDisposed = false;
  private nextSurfaceId = 1;
  private nextExternalPsoId = 100_000;
  private nextBorrowedTexId = 0x4000_0000;

  constructor(device: RhiDevice, createShaderModuleImmediate?: KernelCreateShaderModuleImmediate) {
    this.device = device;
    this.createShaderModuleImmediateFn = createShaderModuleImmediate;
    this.scene4Bgl = RhiScene4BglState.create(device);
    this.vertexPool = new BufferRangePool(
      device,
      GPU_USAGE_VERTEX | GPU_USAGE_COPY_DST,
      'kernel.mesh.vb',
    );
    this.indexPool = new BufferRangePool(
      device,
      GPU_USAGE_INDEX | GPU_USAGE_COPY_DST,
      'kernel.mesh.ib',
    );
    this.uniformPool = new BufferRangePool(
      device,
      GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
      'kernel.material.ubo',
      MATERIAL_UNIFORM_PAGE_BYTES,
    );
    // The WebGL2 compatibility backend has no base-vertex draw, so its meshes stay dedicated.
    this.poolGeometry = device.caps.backendKind !== 'wgpu-webgl2';
  }

  /** Shared geometry page occupancy for inspection and byte budgets. */
  bufferPoolStats(): {
    readonly vertex: BufferRangePoolStats;
    readonly index: BufferRangePoolStats;
    readonly materialUniform: BufferRangePoolStats;
  } {
    return {
      vertex: this.vertexPool.stats(),
      index: this.indexPool.stats(),
      materialUniform: this.uniformPool.stats(),
    };
  }

  private allocateVertexRange(
    byteLength: number,
    strideBytes: number,
    label: string | undefined,
  ): BufferRange | undefined {
    const name = label ? `${label}.vb` : 'kernel.mesh.vb';
    return this.poolGeometry && strideBytes > 0
      ? this.vertexPool.allocate(byteLength, rangeAlignment(strideBytes), name)
      : this.vertexPool.allocate(byteLength, 4, name, true);
  }

  private allocateIndexRange(
    byteLength: number,
    label: string | undefined,
  ): BufferRange | undefined {
    return this.indexPool.allocate(
      byteLength,
      4,
      label ? `${label}.ib` : 'kernel.mesh.ib',
      !this.poolGeometry,
    );
  }

  private resetPassGeometryBindings(): void {
    this.boundVb = undefined;
    this.boundVbOffset = 0;
    this.pendingVbOffset = 0;
    this.boundIb = undefined;
    this.boundIbOffset = 0;
    this.indexBase = 0;
  }

  /**
   * Base vertex for the logically bound pooled mesh. When the active pipeline cannot take a
   * base vertex, rebind slot 0 at the exact byte offset instead and return 0.
   */
  private resolveVertexBase(pass: RhiRenderPassEncoder): number {
    const offset = this.pendingVbOffset;
    const stride = this.activePsoPoolStride;
    if (stride > 0 && offset % stride === 0) return offset / stride;
    this.bindPendingVertexOffset(pass);
    return 0;
  }

  /** Rebind slot 0 at the logically bound mesh's exact byte offset. */
  private bindPendingVertexOffset(pass: RhiRenderPassEncoder): void {
    if (this.boundVb !== undefined) pass.setVertexBuffer(0, this.boundVb, this.pendingVbOffset);
    this.boundVbOffset = this.pendingVbOffset;
    this.pendingVbOffset = 0;
  }

  private resolvePipelineLayout(layout: PipelineLayout | 'auto'): PipelineLayout | 'auto' {
    if (layout === 'auto' && this.device.caps.backendKind === 'wgpu-webgl2') {
      return undefined as unknown as 'auto';
    }
    return layout;
  }

  private getOrCreateExplicitGroup0Layout(
    cacheKey: string,
    wgsl: string,
    isCompute: boolean,
    allowedGroup0Bindings?: ReadonlySet<number>,
  ): ExplicitShaderGroupLayout | undefined {
    const existing = this.explicitShaderLayouts.get(cacheKey);
    if (existing !== undefined) return existing;
    const created = createExplicitShaderGroupLayout(
      this.device,
      cacheKey,
      wgsl,
      isCompute,
      allowedGroup0Bindings,
    );
    if (created !== undefined) this.explicitShaderLayouts.set(cacheKey, created);
    return created;
  }

  private resolvePipelineGroupLayout(
    pso: RenderPipeline | ComputePipeline,
    groupIndex: number,
  ): BindGroupLayout | undefined {
    if (groupIndex === 0) {
      const explicit = this.explicitPsoBgl0.get(pso as unknown as object);
      if (explicit !== undefined) return explicit;
    } else if (groupIndex === 1) {
      const explicit = this.explicitPsoBgl1.get(pso as unknown as object);
      if (explicit !== undefined) return explicit;
    }
    const ops = pso as typeof pso & Partial<RhiRenderPipelineOps | RhiComputePipelineOps>;
    if (typeof ops.getBindGroupLayout !== 'function') return undefined;
    return this.frameBgCache.getOrCreateLayout(
      pso as unknown as object,
      groupIndex,
      ops as { getBindGroupLayout(index: number): BindGroupLayout },
    );
  }

  private submitCommandBuffer(cmdBuf: CommandBuffer, context: string): Result<void, KernelError> {
    const hooks = getRhiReplayHooks(this.device);
    const fault = hooks?.beforeSubmit?.(this.device);
    if (fault !== undefined) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        fault.code ?? 'beforeSubmit',
        fault.hint ?? fault.message ?? fault.code ?? 'beforeSubmit rejected submission',
      );
    }
    const subRes = this.device.queue.submit([cmdBuf]);
    if (!subRes.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        context,
        subRes.error.hint,
      );
    }
    hooks?.onFrameBoundary?.();
    return ok(undefined);
  }

  private disposeTimingPool(): void {
    this.timingDisposed = true;
    this.activeTimingSlot = undefined;
    for (let i = 0; i < this.timingSlots.length; i++) {
      destroyTimingSlot(this.device, this.timingSlots[i] as RhiReplayTimingSlot);
    }
    this.timingSlots.length = 0;
    this.timingConfigPassCapacity = 0;
    this.timingConfigMaxInFlight = 0;
  }

  private ensureTimingPool(cfg: RhiReplayGpuPassTimingHooks): boolean {
    if (this.timingDisposed) return false;
    const period = this.device.caps.timestampPeriodNanoseconds;
    if (
      this.device.caps.timestampQuery !== true ||
      typeof period !== 'number' ||
      !Number.isFinite(period) ||
      period <= 0
    ) {
      return false;
    }
    const passCapacity = Math.max(1, Math.min(2048, Math.floor(cfg.maxPassesPerFrame)));
    const maxInFlight = Math.max(1, Math.min(8, Math.floor(cfg.maxFramesInFlight)));
    if (
      this.timingSlots.length === maxInFlight &&
      this.timingConfigPassCapacity === passCapacity &&
      this.timingConfigMaxInFlight === maxInFlight
    ) {
      return true;
    }
    for (let i = 0; i < this.timingSlots.length; i++) {
      destroyTimingSlot(this.device, this.timingSlots[i] as RhiReplayTimingSlot);
    }
    this.timingSlots.length = 0;
    for (let i = 0; i < maxInFlight; i++) {
      const slot = createTimingSlot(this.device, passCapacity, i);
      if (slot === undefined) {
        for (let j = 0; j < this.timingSlots.length; j++) {
          destroyTimingSlot(this.device, this.timingSlots[j] as RhiReplayTimingSlot);
        }
        this.timingSlots.length = 0;
        return false;
      }
      this.timingSlots.push(slot);
    }
    this.timingConfigPassCapacity = passCapacity;
    this.timingConfigMaxInFlight = maxInFlight;
    return true;
  }

  private prepareFrameTiming(
    cfg: RhiReplayGpuPassTimingHooks | undefined,
  ): RhiReplayTimingSlot | 'exhausted' | undefined {
    if (cfg === undefined) return undefined;
    if (!this.ensureTimingPool(cfg)) return undefined;
    for (let i = 0; i < this.timingSlots.length; i++) {
      const slot = this.timingSlots[i] as RhiReplayTimingSlot;
      if (!slot.inUse) {
        slot.passes.length = 0;
        slot.nextQueryIndex = 0;
        slot.droppedPassCount = 0;
        return slot;
      }
    }
    return 'exhausted';
  }

  private allocatePassTimestampWrites(
    labelId: number,
    passKind: 'raster' | 'compute',
  ): RenderPassTimestampWrites | undefined {
    const slot = this.activeTimingSlot;
    if (slot === undefined) return undefined;
    if (slot.nextQueryIndex + 2 > slot.queryCount) {
      slot.droppedPassCount += 1;
      return undefined;
    }
    const beginQueryIndex = slot.nextQueryIndex;
    const endQueryIndex = beginQueryIndex + 1;
    slot.nextQueryIndex += 2;
    slot.passes.push({
      labelId,
      passKind,
      executionIndex: slot.passes.length,
      beginQueryIndex,
      endQueryIndex,
    });
    return {
      querySet: slot.querySet,
      beginningOfPassWriteIndex: beginQueryIndex,
      endOfPassWriteIndex: endQueryIndex,
    };
  }

  private resolveFrameTimingQueries(encoder: RhiCommandEncoder, slot: RhiReplayTimingSlot): void {
    if (slot.nextQueryIndex === 0) return;
    const resolveRes = encoder.resolveQuerySet(
      slot.querySet,
      0,
      slot.nextQueryIndex,
      slot.resolveBuffer,
      0,
    );
    if (!resolveRes.ok) return;
    encoder.copyBufferToBuffer(
      slot.resolveBuffer,
      0,
      slot.readbackBuffer,
      0,
      slot.nextQueryIndex * TIMING_QUERY_RESULT_BYTES,
    );
  }

  private deliverFrameTimingHandle(
    cfg: RhiReplayGpuPassTimingHooks,
    state: RhiReplayTimingSlot | 'exhausted',
  ): void {
    if (state === 'exhausted') {
      const exhaustedResult: Result<RhiReplayFrameTimingData, KernelError> = kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor.gpuPassTiming',
        'timing-slot-exhausted',
        'all in-flight GPU pass timing slots are currently in use',
      );
      cfg.onFrameTimingCapture?.({
        resolve: () => Promise.resolve(exhaustedResult),
        release: () => undefined,
      });
      return;
    }
    const slot = state;
    slot.inUse = true;
    slot.generation += 1;
    const capturedGen = slot.generation;
    const recordedPasses = slot.passes.slice();
    const queryCountUsed = slot.nextQueryIndex;
    const droppedPassCount = slot.droppedPassCount;
    const timestampPeriodNanoseconds = this.device.caps.timestampPeriodNanoseconds ?? 1;
    let released = false;
    let cachedPromise: Promise<Result<RhiReplayFrameTimingData, KernelError>> | undefined;
    const releaseSlot = (): void => {
      if (released) return;
      released = true;
      if (!this.timingDisposed && slot.generation === capturedGen) {
        slot.inUse = false;
      }
    };
    cfg.onFrameTimingCapture?.({
      resolve: () => {
        cachedPromise ??= mapAndDecodeTimingSlot(
          slot,
          recordedPasses,
          queryCountUsed,
          timestampPeriodNanoseconds,
          droppedPassCount,
          () => !this.timingDisposed && slot.generation === capturedGen,
          releaseSlot,
        );
        return cachedPromise;
      },
      release: () => {
        if (released || cachedPromise !== undefined) return;
        void this.device.queue.onSubmittedWorkDone().then(releaseSlot, releaseSlot);
      },
    });
  }

  get supportsScene4Bgl(): boolean {
    return this.scene4Bgl !== undefined;
  }

  get supportsCompute(): boolean {
    return (
      this.device.caps.compute === true &&
      this.device.caps.storageTexture === true &&
      this.device.caps.rgba16floatStorage !== false &&
      this.device.caps.backendKind !== 'wgpu-webgl2'
    );
  }

  get supportsShaderF16(): boolean {
    return this.device.features?.has('shader-f16') === true;
  }

  private compileRegisteredShaderModule(
    id: number,
    shaderDesc: { readonly label: string; readonly code: string },
  ): Result<ShaderModule, KernelError> {
    let modRes: Result<ShaderModule, import('@forgeax/engine-rhi').RhiError>;
    if (this.createShaderModuleImmediateFn !== undefined) {
      modRes = this.createShaderModuleImmediateFn(this.device, shaderDesc);
    } else {
      const duck = this.device as RhiDevice & {
        createShaderModule?: (d: {
          label?: string | undefined;
          code: string;
        }) => Result<ShaderModule, import('@forgeax/engine-rhi').RhiError>;
      };
      if (typeof duck.createShaderModule !== 'function') {
        return kernelErr(
          'kernel-shader-compile-failed',
          'RhiPhysicalExecutor',
          'createShaderModuleImmediate backend factory',
          'pass createShaderModuleImmediate (e.g. from @forgeax/engine-rhi-webgpu, @forgeax/engine-rhi-null, or attachRecorder)',
          id,
        );
      }
      modRes = duck.createShaderModule(shaderDesc);
    }
    if (!modRes.ok) {
      return kernelErr(
        'kernel-shader-compile-failed',
        'RhiPhysicalExecutor',
        'valid WGSL module',
        modRes.error.hint,
        id,
      );
    }
    return ok(modRes.value);
  }

  private activateSceneLightFunctions(): void {
    const projectionWgsl = this.pendingSceneLightFunctionWgsl;
    if (this.sceneLightFunctionsActivated || projectionWgsl === undefined) return;
    this.sceneLightFunctionsActivated = true;
    this.sceneLightFunctionWgsl = projectionWgsl;
    for (const [id, rec] of this.shaders) {
      if (!rec.desc.code.includes(KERNEL_LIGHT_FUNCTION_FALLBACK_WGSL)) continue;
      const shaderDesc = {
        label: rec.desc.label ?? `kernel.shader.${id}`,
        code: rec.desc.code.replace(KERNEL_LIGHT_FUNCTION_FALLBACK_WGSL, () => projectionWgsl),
      };
      const modRes = this.compileRegisteredShaderModule(id, shaderDesc);
      if (!modRes.ok) continue;
      rec.module = modRes.value;
      delete rec.directPipeline;
      delete rec.fullscreenPipeline;
      delete rec.fullscreenPipelineMsaa;
      delete rec.computePipeline;
      delete rec.computePipelinesBySlots;
      this.evictShaderPsoCaches(rec);
    }
  }

  createSceneLightFunctions(): KernelSceneLightFunctions | undefined {
    const scene = this.scene4Bgl;
    const createShaderModule = this.createShaderModuleImmediateFn;
    if (
      scene === undefined ||
      createShaderModule === undefined ||
      !supportsSceneLightFunctionAtlas(this.device)
    ) {
      return undefined;
    }
    return {
      device: this.device,
      createShaderModule,
      setProjectionSource: (wgsl) => {
        const composed = `${wgsl}
@group(2) @binding(8) var t_light_function_atlas: texture_2d<f32>;
@group(2) @binding(9) var<storage, read> s_light_function_info: array<LightFunctionAtlasLightInfo>;
struct SceneLightModifier {
  axis_x: vec4<f32>,
  axis_y: vec4<f32>,
  projection: vec4<f32>,
  slices: vec4<u32>,
};
@group(2) @binding(10) var t_light_ies: texture_2d_array<f32>;
@group(2) @binding(11) var t_light_cookie: texture_2d_array<f32>;
@group(2) @binding(12) var<storage, read> s_light_modifiers: array<SceneLightModifier>;
@group(2) @binding(13) var s_light_modifier: sampler;
fn kernel_light_function(light_index: u32, world_pos: vec3<f32>) -> vec3<f32> {
  let index = light_index + 1u;
  if (index >= arrayLength(&s_light_function_info)) {
    return vec3<f32>(1.0);
  }
  let info = s_light_function_info[index];
  if (info.worldToLight[3].w == 0.0) {
    return vec3<f32>(1.0);
  }
  let atlas = s_light_function_info[0].params;
  return evaluateLightFunctionInfo(
    info, world_pos, u_view.camera_pos_exposure.xyz,
    t_light_function_atlas, s_env_cube, atlas.x, u32(atlas.y),
  );
}
fn kernel_light_modulation(light_index: u32, light: SceneLightGpu, world_pos: vec3<f32>) -> vec3<f32> {
  let color = kernel_light_function(light_index, world_pos);
  let index = light_index + 1u;
  if (index >= arrayLength(&s_light_modifiers)) { return color; }
  let modifier = s_light_modifiers[index];
  let ies_slice = modifier.slices.x;
  let cookie_slice = modifier.slices.y;
  if (ies_slice == 0u && cookie_slice == 0u && modifier.projection.z == 0.0) { return color; }
  let outgoing = world_pos - light.position_range.xyz;
  if (dot(outgoing, outgoing) <= 1e-12) { return color; }
  let kind = light.flags_meta.x;
  var ies = 1.0;
  var cookie = vec3<f32>(1.0);
  if (kind == 2u) {
    let direction = spotModifierLocalDirection(outgoing, light.direction_intensity.xyz, modifier.projection.x);
    if (ies_slice > 0u) {
      ies = sampleIesTexture(t_light_ies, s_light_modifier, direction, ies_slice - 1u);
    }
    if (cookie_slice > 0u) {
      cookie = sampleSpotCookieTexture(t_light_cookie, s_light_modifier, direction, light.color_outer_cos.w, modifier.projection.y, cookie_slice - 1u);
    }
  } else {
    let direction = lightModifierLocalDirection(outgoing, modifier.axis_x.xyz, modifier.axis_y.xyz);
    if (ies_slice > 0u) {
      ies = sampleIesTexture(t_light_ies, s_light_modifier, direction, ies_slice - 1u);
    }
    if (kind == 3u && cookie_slice > 0u) {
      let emitter_extent = max(vec2<f32>(modifier.axis_x.w, modifier.axis_y.w), vec2<f32>(1e-6));
      let uv = clamp(vec2<f32>(0.5) + vec2<f32>(direction.x, -direction.y) / (2.0 * emitter_extent), vec2<f32>(1e-5), vec2<f32>(1.0 - 1e-5));
      cookie = textureSampleLevel(t_light_cookie, s_light_modifier, uv, cookie_slice - 1u, 0.0).rgb;
    }
  }
  let range_term = dot(outgoing, outgoing) * modifier.projection.z;
  let range_factor = clamp(1.0 - range_term * range_term, 0.0, 1.0);
  return color * ies * cookie * range_factor * range_factor;
}`;
        this.pendingSceneLightFunctionWgsl = composed;
        if (this.sceneLightFunctionsActivated) {
          this.sceneLightFunctionsActivated = false;
          this.activateSceneLightFunctions();
        }
      },
      setBindings: (bindings) => {
        if (bindings !== undefined) this.activateSceneLightFunctions();
        scene.setLightFunctionAtlas(bindings);
      },
      setModifiers: (bindings) => {
        if (bindings !== undefined) this.activateSceneLightFunctions();
        scene.setLightModifiers(bindings);
      },
      bindGroupForFrame: (id, group) => {
        this.sceneLightFunctionFrameGroups.set(id, group);
      },
      textureView: (id, dimension) => {
        if (dimension === true || dimension === 'cube') return this.resolveEnvCubeTextureView(id);
        if (dimension === '3d') return this.resolve3dTextureView(id);
        if (dimension === '2d-array') return this.resolveArrayTextureView(id);
        const tex = this.textures.get(id);
        return tex !== undefined && !tex.is3d && tex.cubeView === undefined ? tex.view : undefined;
      },
      flush: () => {
        this.flushDeferredCommands();
      },
    };
  }

  endLightFunctionFrame(): void {
    this.sceneLightFunctionFrameGroups.clear();
  }

  ensureSceneObjectsCapacity(totalBytes: number): boolean {
    return this.scene4Bgl?.ensureSceneObjectsCapacity(totalBytes) ?? false;
  }

  uploadSceneObjectsRange(byteOffset: number, packedBytes: Uint8Array): void {
    this.scene4Bgl?.uploadSceneObjectsRange(byteOffset, packedBytes);
  }

  uploadSceneObjects(packedBytes: Uint8Array): void {
    this.scene4Bgl?.uploadSceneObjects(packedBytes);
  }

  uploadSceneLights(rowBytes: Uint8Array, treeBytes: Uint8Array): void {
    this.scene4Bgl?.uploadSceneLights(rowBytes, treeBytes);
  }

  uploadSkinJoints(slotOffset: number, jointMatrices: Float32Array): Result<void, KernelError> {
    this.scene4Bgl?.uploadSkinJoints(slotOffset, jointMatrices);
    return ok(undefined);
  }

  uploadInstanceRows(rows: Uint32Array): void {
    this.scene4Bgl?.uploadInstanceRows(rows);
  }

  updateMaterialParams(id: number, paramBytes: Uint8Array): Result<void, KernelError> {
    this.flushDeferredCommands();
    const rec = this.materials.get(id);
    if (rec === undefined) {
      return kernelErr(
        'kernel-handle-invalid',
        'RhiPhysicalExecutor.updateMaterialParams',
        'live MaterialId',
        'create material first',
        id,
      );
    }
    if (paramBytes.byteLength > rec.uniform.capacityBytes) {
      const next = this.allocateMaterialUniform(paramBytes.byteLength, rec.desc.label, id);
      if (next === undefined) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor.updateMaterialParams',
          'material UBO grow',
          'material uniform allocation failed',
          id,
        );
      }
      this.releaseMaterialUniform(rec.uniform);
      rec.uniform = next;
      this.forgetMaterialBindGroups(id, rec);
    }
    if (paramBytes.byteLength > 0) {
      const w = this.device.queue.writeBuffer(
        rec.uniform.buffer,
        rec.uniform.offsetBytes,
        alignBufferBytes4(paramBytes),
      );
      if (!w.ok) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor.updateMaterialParams',
          'material UBO write',
          w.error.hint,
          id,
        );
      }
    }
    return ok(undefined);
  }

  registerExternalSurface(
    texture: Texture,
    view: TextureView,
    width: number,
    height: number,
    format?: GPUTextureFormat,
  ): number {
    const id = this.nextSurfaceId++;
    const resolvedFormat =
      format ?? (texture as { readonly format?: GPUTextureFormat }).format ?? 'rgba8unorm';
    this.externalSurfaces.set(id, { texture, view, width, height, format: resolvedFormat });
    return id;
  }

  updateExternalSurface(
    id: number,
    texture: Texture,
    view: TextureView,
    width: number,
    height: number,
    format?: GPUTextureFormat,
  ): void {
    const resolvedFormat =
      format ?? (texture as { readonly format?: GPUTextureFormat }).format ?? 'rgba8unorm';
    this.externalSurfaces.set(id, { texture, view, width, height, format: resolvedFormat });
  }

  registerExternalPipeline(pipeline: RenderPipeline): number {
    const id = this.nextExternalPsoId++;
    this.externalPipelines.set(id, pipeline);
    return id;
  }

  private invalidateMaterialsUsingTexture(textureId: number): void {
    for (const [matId, mat] of this.materials) {
      const d = mat.desc;
      const usesStd =
        d.baseColorTextureId === textureId ||
        d.normalTextureId === textureId ||
        d.metallicRoughnessTextureId === textureId ||
        d.emissiveTextureId === textureId ||
        d.occlusionTextureId === textureId;
      const usesCustom =
        d.customBindings?.some((b) => b.kind === 'texture' && b.textureId === textureId) === true;
      if (!usesStd && !usesCustom) continue;
      // Shared groups are keyed by texture id, so every group naming this texture is stale.
      if (usesStd) this.sharedMaterialBgs.clear();
      this.forgetMaterialBindGroups(matId, mat);
    }
  }

  private forgetMaterialBindGroups(matId: number, mat: RhiMaterialRecord): void {
    mat.bindGroup = undefined;
    mat.customBindGroup = undefined;
    const slot = matId & HANDLE_SLOT_MASK;
    if (slot >= MAX_DENSE_HANDLE_SLOT) return;
    if (this.matIdBySlot[slot] === matId) {
      this.matBgBySlot[slot] = undefined;
      this.matIdBySlot[slot] = 0;
    }
    if (this.customMatIdBySlot[slot] === matId) {
      this.customMatBgBySlot[slot] = undefined;
      this.customMatIdBySlot[slot] = 0;
    }
  }

  private allocateMaterialUniform(
    byteLength: number,
    label: string | undefined,
    id: number,
  ): BufferRange | undefined {
    return this.uniformPool.allocate(
      Math.max(16, (byteLength + 15) & ~15),
      MATERIAL_UNIFORM_OFFSET_ALIGNMENT,
      label ? `${label}.ubo` : `kernel.material.${id}.ubo`,
    );
  }

  /** Release a parameter block and drop shared groups bound to a page it retires. */
  private releaseMaterialUniform(range: BufferRange): void {
    const retired = this.uniformPool.release(range);
    if (retired === undefined) return;
    const prefix = `${retired.id}|`;
    for (const key of this.sharedMaterialBgs.keys()) {
      if (key.startsWith(prefix)) this.sharedMaterialBgs.delete(key);
    }
  }

  registerBorrowedTexture(
    texture: Texture,
    view: TextureView,
    width: number,
    height: number,
    format?: GPUTextureFormat,
  ): number {
    const id = this.nextBorrowedTexId++;
    const resolvedFormat =
      format ?? (texture as { readonly format?: GPUTextureFormat }).format ?? 'rgba8unorm';
    this.textures.set(id, {
      texture,
      view,
      width: Math.max(1, width),
      height: Math.max(1, height),
      format: resolvedFormat,
      samples: 1,
      mipLevelCount: 1,
      arrayLayerCount: 1,
      borrowed: true,
    });
    return id;
  }

  updateBorrowedTexture(
    id: number,
    texture: Texture,
    view: TextureView,
    width: number,
    height: number,
    format?: GPUTextureFormat,
  ): void {
    const resolvedFormat =
      format ?? (texture as { readonly format?: GPUTextureFormat }).format ?? 'rgba8unorm';
    this.textures.set(id, {
      texture,
      view,
      width: Math.max(1, width),
      height: Math.max(1, height),
      format: resolvedFormat,
      samples: 1,
      mipLevelCount: 1,
      arrayLayerCount: 1,
      borrowed: true,
    });
    this.invalidateMaterialsUsingTexture(id);
  }

  unregisterBorrowedTexture(id: number): void {
    if (!this.textures.delete(id)) return;
    this.invalidateMaterialsUsingTexture(id);
  }

  getPoolTexture(poolSlotId: number): Texture | undefined {
    return this.poolTextures.get(poolSlotId)?.texture;
  }

  getDynamicTextureView(id: number): TextureView | undefined {
    return this.dynamicTextures.get(id)?.view;
  }

  createMesh(
    id: number,
    desc: KernelMeshDesc,
    vertexBytes: Uint8Array,
    indexBytes?: Uint8Array,
  ): Result<void, KernelError> {
    const vertexStrideBytes =
      desc.vertexCount > 0 && vertexBytes.byteLength % desc.vertexCount === 0
        ? vertexBytes.byteLength / desc.vertexCount
        : 0;
    const vb = this.allocateVertexRange(vertexBytes.byteLength, vertexStrideBytes, desc.label);
    if (vb === undefined) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'vertex buffer creation',
        'vertex buffer allocation failed',
        id,
      );
    }
    if (vertexBytes.byteLength > 0) {
      const wVb = this.device.queue.writeBuffer(
        vb.buffer,
        vb.offsetBytes,
        alignBufferBytes4(vertexBytes),
      );
      if (!wVb.ok) {
        this.vertexPool.release(vb);
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'vertex buffer write',
          wVb.error.hint,
          id,
        );
      }
    }
    let ib: BufferRange | undefined;
    if (indexBytes !== undefined && indexBytes.byteLength > 0) {
      ib = this.allocateIndexRange(indexBytes.byteLength, desc.label);
      if (ib === undefined) {
        this.vertexPool.release(vb);
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'index buffer creation',
          'index buffer allocation failed',
          id,
        );
      }
      const wIb = this.device.queue.writeBuffer(
        ib.buffer,
        ib.offsetBytes,
        alignBufferBytes4(indexBytes),
      );
      if (!wIb.ok) {
        this.vertexPool.release(vb);
        this.indexPool.release(ib);
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'index buffer write',
          wIb.error.hint,
          id,
        );
      }
    }
    const rec: RhiMeshRecord = {
      vb,
      vertexStrideBytes,
      ...(ib === undefined ? {} : { ib }),
      isUint32Index: desc.isUint32Index === true,
      desc,
    };
    this.meshes.set(id, rec);
    const slot = id & HANDLE_SLOT_MASK;
    if (slot < MAX_DENSE_HANDLE_SLOT) {
      this.meshBySlot[slot] = rec;
      this.meshIdBySlot[slot] = id;
    }
    return ok(undefined);
  }

  updateMeshVertices(id: number, vertexBytes: Uint8Array): Result<void, KernelError> {
    this.flushDeferredCommands();
    const rec = this.meshes.get(id);
    if (rec === undefined) {
      return kernelErr(
        'kernel-handle-invalid',
        'RhiPhysicalExecutor.updateMeshVertices',
        'live mesh handle',
        `mesh ${id} not found`,
        id,
      );
    }
    const alignedLen = Math.max(4, (vertexBytes.byteLength + 3) & ~3);
    if (alignedLen > rec.vb.capacityBytes) {
      const nextVb = this.allocateVertexRange(alignedLen, rec.vertexStrideBytes, rec.desc.label);
      if (nextVb === undefined) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor.updateMeshVertices',
          'vertex buffer grow',
          'vertex buffer allocation failed',
          id,
        );
      }
      this.vertexPool.release(rec.vb);
      rec.vb = nextVb;
    }
    if (vertexBytes.byteLength > 0) {
      const wVb = this.device.queue.writeBuffer(
        rec.vb.buffer,
        rec.vb.offsetBytes,
        alignBufferBytes4(vertexBytes),
      );
      if (!wVb.ok) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor.updateMeshVertices',
          'vertex buffer write',
          wVb.error.hint,
          id,
        );
      }
    }
    return ok(undefined);
  }

  updateMeshIndices(id: number, indexBytes: Uint8Array, byteOffset = 0): Result<void, KernelError> {
    this.flushDeferredCommands();
    const rec = this.meshes.get(id);
    if (rec === undefined) {
      return kernelErr(
        'kernel-handle-invalid',
        'RhiPhysicalExecutor.updateMeshIndices',
        'live mesh handle',
        `mesh ${id} not found`,
        id,
      );
    }
    const alignedOffset = byteOffset >>> 0;
    const alignedLen = (indexBytes.byteLength + 3) & ~3;
    if (alignedLen === 0) return ok(undefined);
    if ((alignedOffset & 3) !== 0) {
      return kernelErr(
        'kernel-delta-malformed',
        'RhiPhysicalExecutor.updateMeshIndices',
        '4-byte aligned index byteOffset',
        `byteOffset=${alignedOffset}`,
        id,
      );
    }
    if (rec.ib === undefined || alignedOffset + alignedLen > rec.ib.capacityBytes) {
      if (alignedOffset !== 0) {
        return kernelErr(
          'kernel-delta-malformed',
          'RhiPhysicalExecutor.updateMeshIndices',
          'partial write within allocated index buffer',
          `offset=${alignedOffset} len=${alignedLen} cap=${rec.ib?.capacityBytes ?? 0}`,
          id,
        );
      }
      const nextIb = this.allocateIndexRange(alignedLen, rec.desc.label);
      if (nextIb === undefined) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor.updateMeshIndices',
          'index buffer grow',
          'index buffer allocation failed',
          id,
        );
      }
      if (rec.ib !== undefined) this.indexPool.release(rec.ib);
      rec.ib = nextIb;
    }
    const wIb = this.device.queue.writeBuffer(
      rec.ib.buffer,
      rec.ib.offsetBytes + alignedOffset,
      alignBufferBytes4(indexBytes),
    );
    if (!wIb.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor.updateMeshIndices',
        'index buffer write',
        wIb.error.hint,
        id,
      );
    }
    return ok(undefined);
  }

  destroyMesh(id: number): void {
    this.flushDeferredCommands();
    const rec = this.meshes.get(id);
    if (rec === undefined) return;
    this.vertexPool.release(rec.vb);
    if (rec.ib !== undefined) this.indexPool.release(rec.ib);
    this.meshes.delete(id);
    const slot = id & HANDLE_SLOT_MASK;
    if (slot < MAX_DENSE_HANDLE_SLOT && this.meshIdBySlot[slot] === id) {
      this.meshBySlot[slot] = undefined;
      this.meshIdBySlot[slot] = 0;
    }
  }

  createTexture(
    id: number,
    desc: KernelTextureDesc,
    initialBytes?: Uint8Array,
  ): Result<void, KernelError> {
    const format = textureFormatCodeToGPUTextureFormat(desc.format);
    const layout = textureFormatBlockLayout(format);
    const rawW = Math.max(1, desc.width);
    const rawH = Math.max(1, desc.height);
    // WebGPU requires block-compressed textures to have physical dimensions divisible by block size.
    const width = Math.ceil(rawW / layout.blockWidth) * layout.blockWidth;
    const height = Math.ceil(rawH / layout.blockHeight) * layout.blockHeight;
    const requestedLayers = Math.max(1, desc.arrayLayerCount ?? 1);
    const is3d = desc.dimension === '3d';
    const maxMips = Math.floor(Math.log2(Math.max(width, height, is3d ? requestedLayers : 1))) + 1;
    const mips = Math.min(Math.max(1, desc.mipLevelCount ?? 1), maxMips);
    const usage =
      (desc.usage ?? GPU_TEX_TEXTURE_BINDING | GPU_TEX_COPY_DST | GPU_TEX_COPY_SRC) |
      GPU_TEX_COPY_DST;
    const texRes = this.device.createTexture({
      label: desc.label ?? 'kernel.texture',
      size: {
        width,
        height,
        depthOrArrayLayers: requestedLayers,
      },
      mipLevelCount: mips,
      sampleCount: is3d ? 1 : (desc.sampleCount ?? 1),
      ...(is3d ? { dimension: '3d' as const } : {}),
      ...(desc.textureBindingViewDimension === undefined
        ? {}
        : { textureBindingViewDimension: desc.textureBindingViewDimension }),
      format,
      usage,
    });
    if (!texRes.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'texture creation',
        texRes.error.hint,
        id,
      );
    }
    const cube = desc.textureBindingViewDimension === 'cube';
    const viewRes = this.device.createTextureView(texRes.value, cube ? { dimension: 'cube' } : {});
    if (!viewRes.ok) {
      this.device.destroyTexture(texRes.value);
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'texture view creation',
        viewRes.error.hint,
        id,
      );
    }
    if (initialBytes !== undefined && initialBytes.byteLength > 0) {
      this.uploadInitialTextureData(
        texRes.value,
        initialBytes,
        rawW,
        rawH,
        requestedLayers,
        mips,
        layout,
      );
    }
    this.textures.set(id, {
      texture: texRes.value,
      view: viewRes.value,
      ...(cube ? { cubeView: viewRes.value } : {}),
      width,
      height,
      format,
      samples: desc.sampleCount ?? 1,
      mipLevelCount: mips,
      arrayLayerCount: requestedLayers,
      is3d,
    });
    return ok(undefined);
  }

  private uploadInitialTextureData(
    texture: Texture,
    data: Uint8Array,
    width: number,
    height: number,
    layers: number,
    mipLevels: number,
    { blockWidth, blockHeight, bytesPerBlock }: ReturnType<typeof textureFormatBlockLayout>,
  ): void {
    let offset = 0;
    for (let mip = 0; mip < mipLevels; mip++) {
      const blocksX = Math.ceil(Math.max(1, width >> mip) / blockWidth);
      const blocksY = Math.ceil(Math.max(1, height >> mip) / blockHeight);
      const rowBytes = blocksX * bytesPerBlock;
      const sliceBytes = rowBytes * blocksY;
      if (sliceBytes === 0 || offset + sliceBytes > data.byteLength) break;
      const uploadLayers =
        layers > 1 && offset + sliceBytes * layers <= data.byteLength ? layers : 1;
      const totalMipBytes = sliceBytes * uploadLayers;
      const mipSlice =
        offset === 0 && totalMipBytes === data.byteLength
          ? data
          : data.subarray(offset, offset + totalMipBytes);
      this.device.queue.writeTexture(
        { texture, mipLevel: mip },
        mipSlice,
        { offset: 0, bytesPerRow: rowBytes, rowsPerImage: blocksY },
        {
          width: blocksX * blockWidth,
          height: blocksY * blockHeight,
          depthOrArrayLayers: uploadLayers,
        },
      );
      offset += totalMipBytes;
    }
  }

  private retireOrDestroyTexture(tex: Texture): void {
    if (this.multiViewBatchActive) this.multiViewRetiredTextures.push(tex);
    else this.device.destroyTexture(tex);
  }

  private retireOrDestroyBuffer(buf: Buffer): void {
    if (this.multiViewBatchActive) this.multiViewRetiredBuffers.push(buf);
    else this.device.destroyBuffer(buf);
  }

  destroyTexture(id: number): void {
    this.flushDeferredCommands();
    const rec = this.textures.get(id);
    if (rec === undefined) return;
    if (rec.borrowed !== true) {
      this.retireOrDestroyTexture(rec.texture);
    }
    this.textures.delete(id);
  }

  createDynamicTexture(id: number, desc: DynamicTextureDesc): Result<void, KernelError> {
    const format = textureFormatCodeToGPUTextureFormat(desc.format);
    const isFloat32 = format === 'rgba32float' || format === 'rg32float' || format === 'r32float';
    const texRes = this.device.createTexture({
      label: desc.label ?? 'kernel.dynamic-texture',
      size: {
        width: Math.max(1, desc.width),
        height: Math.max(1, desc.height),
        depthOrArrayLayers: 1,
      },
      format,
      usage: isFloat32
        ? GPU_TEX_TEXTURE_BINDING | GPU_TEX_COPY_DST | GPU_TEX_COPY_SRC
        : GPU_TEX_TEXTURE_BINDING | GPU_TEX_COPY_DST | GPU_TEX_COPY_SRC | GPU_TEX_RENDER_ATTACHMENT,
    });
    if (!texRes.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'dynamic texture creation',
        texRes.error.hint,
        id,
      );
    }
    const viewRes = this.device.createTextureView(texRes.value, {});
    if (!viewRes.ok) {
      this.device.destroyTexture(texRes.value);
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'dynamic texture view',
        viewRes.error.hint,
        id,
      );
    }
    this.dynamicTextures.set(id, {
      texture: texRes.value,
      view: viewRes.value,
      width: Math.max(1, desc.width),
      height: Math.max(1, desc.height),
      format,
      samples: 1,
      mipLevelCount: 1,
      arrayLayerCount: 1,
    });
    return ok(undefined);
  }

  uploadDynamicTexture(
    id: number,
    reallocated: boolean,
    width: number,
    height: number,
    source: DynamicTextureUploadSource,
  ): Result<void, KernelError> {
    this.flushDeferredCommands();
    const rec = this.dynamicTextures.get(id);
    if (rec === undefined) {
      return kernelErr(
        'kernel-handle-invalid',
        'RhiPhysicalExecutor',
        'live DynamicTextureId',
        'create dynamic texture first',
        id,
      );
    }
    if (reallocated) {
      const isFloat32 =
        rec.format === 'rgba32float' || rec.format === 'rg32float' || rec.format === 'r32float';
      const nextRes = this.device.createTexture({
        label: 'kernel.dynamic-texture.resized',
        size: { width: Math.max(1, width), height: Math.max(1, height), depthOrArrayLayers: 1 },
        format: rec.format,
        usage: isFloat32
          ? GPU_TEX_TEXTURE_BINDING | GPU_TEX_COPY_DST | GPU_TEX_COPY_SRC
          : GPU_TEX_TEXTURE_BINDING |
            GPU_TEX_COPY_DST |
            GPU_TEX_COPY_SRC |
            GPU_TEX_RENDER_ATTACHMENT,
      });
      if (!nextRes.ok) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'dynamic texture resize',
          nextRes.error.hint,
          id,
        );
      }
      const nextView = this.device.createTextureView(nextRes.value, {});
      if (!nextView.ok) {
        this.device.destroyTexture(nextRes.value);
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'dynamic texture view',
          nextView.error.hint,
          id,
        );
      }
      this.device.destroyTexture(rec.texture);
      rec.texture = nextRes.value;
      rec.view = nextView.value;
      rec.width = width;
      rec.height = height;
    }

    if (isByteDynamicSource(source)) {
      if (source.byteLength > 0) {
        this.device.queue.writeTexture(
          { texture: rec.texture },
          source,
          { bytesPerRow: Math.max(1, width) * 4, rowsPerImage: Math.max(1, height) },
          { width: Math.max(1, width), height: Math.max(1, height), depthOrArrayLayers: 1 },
        );
      }
    } else {
      const copyRes = this.device.queue.copyExternalImageToTexture(
        { source: source as GPUCopyExternalImageSource },
        { texture: rec.texture },
        { width: Math.max(1, width), height: Math.max(1, height) },
      );
      if (!copyRes.ok) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'external image copy',
          copyRes.error.hint,
          id,
        );
      }
    }
    return ok(undefined);
  }

  destroyDynamicTexture(id: number): void {
    this.flushDeferredCommands();
    const rec = this.dynamicTextures.get(id);
    if (rec === undefined) return;
    this.device.destroyTexture(rec.texture);
    this.dynamicTextures.delete(id);
  }

  createBuffer(
    id: number,
    desc: KernelBufferDesc,
    initialBytes?: Uint8Array,
  ): Result<void, KernelError> {
    const size = Math.max(4, (desc.size + 3) & ~3);
    const res = this.device.createBuffer({
      label: desc.label ?? 'kernel.buffer',
      size,
      usage: desc.usage | GPU_USAGE_COPY_DST,
    });
    if (!res.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'buffer creation',
        res.error.hint,
        id,
      );
    }
    if (initialBytes !== undefined && initialBytes.byteLength > 0) {
      const w = this.device.queue.writeBuffer(res.value, 0, alignBufferBytes4(initialBytes));
      if (!w.ok) {
        this.device.destroyBuffer(res.value);
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'buffer write',
          w.error.hint,
          id,
        );
      }
    }
    this.buffers.set(id, res.value);
    return ok(undefined);
  }

  writeBuffer(id: number, offset: number, bytes: Uint8Array): Result<void, KernelError> {
    this.flushDeferredCommands();
    const buf = this.buffers.get(id);
    if (buf === undefined) {
      return kernelErr(
        'kernel-handle-invalid',
        'RhiPhysicalExecutor',
        'live BufferId',
        'create buffer first',
        id,
      );
    }
    const res = this.device.queue.writeBuffer(buf, offset, alignBufferBytes4(bytes));
    if (!res.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'writeBuffer',
        res.error.hint,
        id,
      );
    }
    return ok(undefined);
  }

  destroyBuffer(id: number): void {
    this.flushDeferredCommands();
    const buf = this.buffers.get(id);
    if (buf === undefined) return;
    this.retireOrDestroyBuffer(buf);
    this.buffers.delete(id);
  }

  createSampler(id: number, desc: KernelSamplerDesc): Result<void, KernelError> {
    const canAniso =
      desc.maxAnisotropy !== undefined &&
      desc.maxAnisotropy > 1 &&
      desc.magFilter === 'linear' &&
      desc.minFilter === 'linear' &&
      desc.mipmapFilter === 'linear';
    const maxAnisotropy = canAniso
      ? Math.max(1, Math.min(16, Math.floor(desc.maxAnisotropy as number)))
      : undefined;
    const res = this.device.createSampler({
      label: desc.label ?? 'kernel.sampler',
      ...(desc.magFilter === undefined ? {} : { magFilter: desc.magFilter }),
      ...(desc.minFilter === undefined ? {} : { minFilter: desc.minFilter }),
      ...(desc.mipmapFilter === undefined ? {} : { mipmapFilter: desc.mipmapFilter }),
      ...(desc.addressModeU === undefined ? {} : { addressModeU: desc.addressModeU }),
      ...(desc.addressModeV === undefined ? {} : { addressModeV: desc.addressModeV }),
      ...(desc.addressModeW === undefined ? {} : { addressModeW: desc.addressModeW }),
      ...(desc.compare === undefined ? {} : { compare: desc.compare }),
      ...(maxAnisotropy === undefined ? {} : { maxAnisotropy }),
    });
    if (!res.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'sampler creation',
        res.error.hint,
        id,
      );
    }
    this.samplers.set(id, res.value);
    return ok(undefined);
  }

  destroySampler(id: number): void {
    this.flushDeferredCommands();
    this.samplers.delete(id);
  }

  registerShaderProgram(id: number, desc: KernelShaderProgramDesc): Result<void, KernelError> {
    const projectionWgsl = this.sceneLightFunctionWgsl;
    const shaderDesc = {
      label: desc.label ?? `kernel.shader.${id}`,
      code:
        projectionWgsl === undefined
          ? desc.code
          : desc.code.replace(KERNEL_LIGHT_FUNCTION_FALLBACK_WGSL, () => projectionWgsl),
    };
    const modRes = this.compileRegisteredShaderModule(id, shaderDesc);
    if (!modRes.ok) return modRes;
    const rec: RhiShaderRecord = { module: modRes.value, desc };
    this.shaders.set(id, rec);
    this.shadersByLow24.set(id & 0x00ff_ffff, rec);
    return ok(undefined);
  }

  destroyShaderProgram(id: number): void {
    this.flushDeferredCommands();
    const rec = this.shaders.get(id);
    this.shaders.delete(id);
    if (rec === undefined) return;
    if (this.shadersByLow24.get(id & 0x00ff_ffff) === rec) {
      this.shadersByLow24.delete(id & 0x00ff_ffff);
    }
    this.evictShaderPsoCaches(rec);
  }

  private evictShaderPsoCaches(rec: RhiShaderRecord): void {
    for (const [k, v] of this.psoByKey) {
      if (v.shader === rec) this.psoByKey.delete(k);
    }
    for (const [k, v] of this.psoByKeyByFmt) {
      if (v.shader === rec) this.psoByKeyByFmt.delete(k);
    }
    for (const [k, v] of this.psoBySlot) {
      if (v.shader === rec) this.psoBySlot.delete(k);
    }
    for (const [k, v] of this.psoBySlotMsaa) {
      if (v.shader === rec) this.psoBySlotMsaa.delete(k);
    }
    for (let i = 0; i < this.psoBySlotArr.length; i++) {
      if (this.psoBySlotArr[i]?.shader === rec) this.psoBySlotArr[i] = undefined;
    }
  }

  createMaterial(
    id: number,
    desc: KernelMaterialDesc,
    initialParamBytes: Uint8Array,
  ): Result<void, KernelError> {
    const uniform = this.allocateMaterialUniform(initialParamBytes.byteLength, desc.label, id);
    if (uniform === undefined) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'material UBO',
        'material uniform allocation failed',
        id,
      );
    }
    if (initialParamBytes.byteLength > 0) {
      const w = this.device.queue.writeBuffer(
        uniform.buffer,
        uniform.offsetBytes,
        alignBufferBytes4(initialParamBytes),
      );
      if (!w.ok) {
        this.releaseMaterialUniform(uniform);
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'material UBO write',
          w.error.hint,
          id,
        );
      }
    }
    this.materials.set(id, { desc, uniform });
    return ok(undefined);
  }

  destroyMaterial(id: number): void {
    this.flushDeferredCommands();
    const rec = this.materials.get(id);
    if (rec === undefined) return;
    this.materials.delete(id);
    this.forgetMaterialBindGroups(id, rec);
    this.releaseMaterialUniform(rec.uniform);
  }

  private resolveTextureMeta(handle: number):
    | {
        texture: Texture;
        view: TextureView;
        depthView?: TextureView | undefined;
        width: number;
        height: number;
        format: GPUTextureFormat;
        mipLevelCount: number;
        arrayLayerCount: number;
        is3d?: boolean;
      }
    | undefined {
    if (handle === INVALID_HANDLE) return undefined;
    if ((handle & TEMP_TEXTURE_TAG_BIT) !== 0) {
      const slot = handle & ~TEMP_TEXTURE_TAG_BIT;
      const pool = this.poolTextures.get(slot);
      return pool;
    }
    const ext = this.externalSurfaces.get(handle);
    if (ext !== undefined) {
      return {
        texture: ext.texture,
        view: ext.view,
        width: ext.width,
        height: ext.height,
        format: ext.format,
        mipLevelCount: 1,
        arrayLayerCount: 1,
      };
    }
    return this.textures.get(handle) ?? this.dynamicTextures.get(handle);
  }

  private resolveAttachmentView(
    handle: number,
    mipLevel: number,
    arrayLayer: number,
  ): TextureView | undefined {
    const meta = this.resolveTextureMeta(handle);
    if (meta === undefined) return undefined;
    if (meta.is3d === true) {
      if (mipLevel === 0 && meta.mipLevelCount <= 1) return meta.view;
      const viewRes = this.device.createTextureView(meta.texture, {
        dimension: '3d',
        baseMipLevel: Math.min(mipLevel, Math.max(0, meta.mipLevelCount - 1)),
        mipLevelCount: 1,
      });
      return viewRes.ok ? viewRes.value : meta.view;
    }
    if (
      mipLevel === 0 &&
      arrayLayer === 0 &&
      meta.mipLevelCount <= 1 &&
      meta.arrayLayerCount <= 1
    ) {
      return meta.view;
    }
    const viewRes = this.device.createTextureView(meta.texture, {
      dimension: '2d',
      baseMipLevel: Math.min(mipLevel, Math.max(0, meta.mipLevelCount - 1)),
      mipLevelCount: 1,
      baseArrayLayer: Math.min(arrayLayer, Math.max(0, meta.arrayLayerCount - 1)),
      arrayLayerCount: 1,
    });
    return viewRes.ok ? viewRes.value : meta.view;
  }

  private resolveBindingTextureView(
    handle: number,
    packedSubresource: number,
  ): TextureView | undefined {
    const meta = this.resolveTextureMeta(handle);
    if (meta === undefined) return undefined;
    if ((packedSubresource & BINDING_TEX_CUBE_VIEW_FLAG) !== 0) {
      return this.resolveEnvCubeTextureView(handle) ?? meta.view;
    }
    if ((packedSubresource & BINDING_TEX_SUBRESOURCE_FLAG) === 0) return meta.view;
    const baseMipLevel = Math.min(packedSubresource & 0xff, Math.max(0, meta.mipLevelCount - 1));
    const rawMipCount = (packedSubresource >>> 8) & 0xff;
    const mipLevelCount =
      rawMipCount === 0
        ? undefined
        : Math.min(rawMipCount, Math.max(1, meta.mipLevelCount - baseMipLevel));
    const baseArrayLayer = Math.min(
      (packedSubresource >>> 16) & 0xfff,
      Math.max(0, meta.arrayLayerCount - 1),
    );
    const aspectCode = (packedSubresource >>> 28) & 0x3;
    if (aspectCode === 1 && baseMipLevel === 0 && rawMipCount === 0 && baseArrayLayer === 0) {
      if (meta.depthView !== undefined) return meta.depthView;
      const dRes = this.device.createTextureView(meta.texture, { aspect: 'depth-only' });
      if (dRes.ok) {
        meta.depthView = dRes.value;
        return dRes.value;
      }
    }
    const aspect: GPUTextureAspect =
      aspectCode === 1 ? 'depth-only' : aspectCode === 2 ? 'stencil-only' : 'all';
    const viewRes = this.device.createTextureView(meta.texture, {
      aspect,
      baseMipLevel,
      ...(mipLevelCount === undefined ? {} : { mipLevelCount }),
      baseArrayLayer,
      ...(meta.arrayLayerCount > 1 ? { dimension: '2d', arrayLayerCount: 1 } : {}),
    });
    return viewRes.ok ? viewRes.value : meta.view;
  }

  private resolveAttachmentSampleCount(handle: number): 1 | 4 {
    if (handle === INVALID_HANDLE) return 1;
    if ((handle & TEMP_TEXTURE_TAG_BIT) !== 0) {
      return this.poolTextures.get(handle & ~TEMP_TEXTURE_TAG_BIT)?.samples === 4 ? 4 : 1;
    }
    return this.textures.get(handle)?.samples === 4 ? 4 : 1;
  }

  private resolveAttachmentFormat(handle: number): GPUTextureFormat | undefined {
    if (handle === INVALID_HANDLE) return undefined;
    if ((handle & TEMP_TEXTURE_TAG_BIT) !== 0) {
      return this.poolTextures.get(handle & ~TEMP_TEXTURE_TAG_BIT)?.format;
    }
    return this.textures.get(handle)?.format;
  }

  private createRenderPipelineEntry(
    shader: RhiShaderRecord,
    slotId: number,
    passTag: number,
    renderStateBits: number,
    layoutFamilyId: number,
    colorFormatsOverride: readonly GPUTextureFormat[] | undefined,
    colorFormatKey: string,
    depthFormatOverride?: GPUTextureFormat,
  ): RhiPsoCacheEntry | undefined {
    const is4Bgl =
      layoutFamilyId === LAYOUT_FAMILY_SCENE_4BGL ||
      shader.desc.layoutFamilyId === LAYOUT_FAMILY_SCENE_4BGL;
    if (is4Bgl && this.scene4Bgl === undefined) return undefined;
    let layout: PipelineLayout | 'auto' = 'auto';
    let hasCustomMatLayout = false;
    if (is4Bgl && this.scene4Bgl !== undefined) {
      if (shader.desc.customMaterialLayout !== undefined) {
        const custom = this.scene4Bgl.getOrCreateCustomMaterialLayout(
          shader.desc.customMaterialLayout,
        );
        if (custom === undefined) return undefined;
        layout = custom.pipelineLayout;
        hasCustomMatLayout = true;
      } else {
        layout = this.scene4Bgl.pipelineLayout;
      }
    }
    let explicitBgl0: BindGroupLayout | undefined;
    let explicitBgl1: BindGroupLayout | undefined;
    let resolvedLayout: PipelineLayout | 'auto' = layout;
    if (layout === 'auto' && this.device.caps.backendKind === 'wgpu-webgl2') {
      const explicit = this.getOrCreateExplicitGroup0Layout(
        `slot:${slotId}:${passTag}`,
        shader.desc.code,
        false,
      );
      if (explicit !== undefined) {
        resolvedLayout = explicit.pipelineLayout;
        explicitBgl0 = explicit.bgl0;
        explicitBgl1 = explicit.bgl1;
      } else {
        resolvedLayout = this.resolvePipelineLayout('auto');
      }
    }
    const psoRes = this.device.createRenderPipeline(
      buildRhiRenderPipelineDesc(
        shader,
        slotId,
        passTag,
        renderStateBits,
        resolvedLayout,
        this.activePassSampleCount,
        colorFormatsOverride,
        depthFormatOverride,
      ),
    );
    if (!psoRes.ok) return undefined;
    if (explicitBgl0 !== undefined) {
      this.explicitPsoBgl0.set(psoRes.value as unknown as object, explicitBgl0);
    }
    if (explicitBgl1 !== undefined) {
      this.explicitPsoBgl1.set(psoRes.value as unknown as object, explicitBgl1);
    }
    return {
      pipeline: psoRes.value,
      poolVertexStride: poolVertexStrideOf(shader),
      is4Bgl,
      hasCustomMatLayout,
      colorFormatKey,
      shader,
    };
  }

  private lookupSlotPipeline(
    slotId: number,
    useMsaa: boolean,
    fmtKey: string,
  ): RhiPsoCacheEntry | undefined {
    const bySlot = useMsaa
      ? this.psoBySlotMsaa.get(slotId)
      : slotId < 65536
        ? this.psoBySlotArr[slotId]
        : this.psoBySlot.get(slotId);
    if (bySlot !== undefined && (fmtKey.length === 0 || bySlot.colorFormatKey === fmtKey)) {
      return bySlot;
    }
    return undefined;
  }

  private storeSlotPipeline(slotId: number, useMsaa: boolean, entry: RhiPsoCacheEntry): void {
    if (useMsaa) {
      this.psoBySlotMsaa.set(slotId, entry);
    } else if (slotId < 65536) {
      this.psoBySlotArr[slotId] = entry;
    } else {
      this.psoBySlot.set(slotId, entry);
    }
  }

  private getOrCreateFormatOverridePipeline(
    shader: RhiShaderRecord,
    key: bigint,
    w0: number,
    w2: number,
    w3: number,
    slotId: number,
    fmtKey: string,
    hasBaseColor: boolean,
    useDepthOverride: boolean,
  ): RhiPsoCacheEntry | undefined {
    const fullKey = `${key}:${fmtKey}`;
    let fmtEntry = this.psoByKeyByFmt.get(fullKey);
    if (fmtEntry !== undefined) return fmtEntry;
    const passTag = w0 & 0xff;
    const renderStateBits = (((w3 & 0xffff) << 16) | ((w2 >>> 16) & 0xffff)) >>> 0;
    const layoutFamilyId = (w3 >>> 16) & 0xffff;
    fmtEntry = this.createRenderPipelineEntry(
      shader,
      slotId,
      passTag,
      renderStateBits,
      layoutFamilyId,
      hasBaseColor ? this.activePassColorFormats : undefined,
      fmtKey,
      useDepthOverride ? this.activePassDepthFormat : undefined,
    );
    if (fmtEntry !== undefined) this.psoByKeyByFmt.set(fullKey, fmtEntry);
    return fmtEntry;
  }

  private getOrCreateRenderPipeline(
    w0: number,
    w1: number,
    w2: number,
    w3: number,
    slotId: number,
  ): RhiPsoCacheEntry | undefined {
    const useMsaa = this.activePassSampleCount === 4;
    const fmtKey = this.activePassColorFormatKey;
    const slotHit = this.lookupSlotPipeline(slotId, useMsaa, fmtKey);
    if (slotHit !== undefined) return slotHit;
    const ext = this.externalPipelines.get(slotId);
    if (ext !== undefined) {
      return {
        pipeline: ext,
        poolVertexStride: 0,
        is4Bgl: false,
        hasCustomMatLayout: false,
        colorFormatKey: fmtKey,
      };
    }
    const baseKey = psoKeyBigInt(w0, w1, w2, w3);
    const key = useMsaa ? baseKey | (4n << 128n) : baseKey;
    const shaderId24 = (w1 >>> 8) & 0x00ff_ffff;
    const shader = this.shaders.get(shaderId24) ?? this.shadersByLow24.get(shaderId24);
    if (shader === undefined) return undefined;
    const shaderFmtKey =
      shader.desc.colorTargets !== undefined
        ? shader.desc.colorTargets.map((ct) => ct.format).join('+')
        : (shader.desc.colorFormats ?? ['rgba8unorm']).join('+');
    const shaderDepthFmt = shader.desc.depthStencil?.format ?? shader.desc.depthFormat;
    const useDepthOverride =
      this.activePassDepthFormat !== undefined &&
      shaderDepthFmt !== undefined &&
      this.activePassDepthFormat !== shaderDepthFmt;
    const baseColorKey =
      this.activePassColorFormats.length > 0 ? this.activePassColorFormats.join('+') : '';
    if ((baseColorKey.length > 0 && baseColorKey !== shaderFmtKey) || useDepthOverride) {
      return this.getOrCreateFormatOverridePipeline(
        shader,
        key,
        w0,
        w2,
        w3,
        slotId,
        fmtKey,
        baseColorKey.length > 0,
        useDepthOverride,
      );
    }
    let entry = this.psoByKey.get(key);
    if (entry === undefined) {
      const passTag = w0 & 0xff;
      const renderStateBits = (((w3 & 0xffff) << 16) | ((w2 >>> 16) & 0xffff)) >>> 0;
      const layoutFamilyId = (w3 >>> 16) & 0xffff;
      entry = this.createRenderPipelineEntry(
        shader,
        slotId,
        passTag,
        renderStateBits,
        layoutFamilyId,
        undefined,
        shaderFmtKey,
      );
      if (entry === undefined) return undefined;
      this.psoByKey.set(key, entry);
    }
    this.storeSlotPipeline(slotId, useMsaa, entry);
    return entry;
  }

  private getOrCreateFullscreenPipeline(shaderId: number): RenderPipeline | undefined {
    const shader = this.shaders.get(shaderId);
    if (shader === undefined) return undefined;
    const useMsaa = this.activePassSampleCount === 4 && shader.desc.sampleCount === undefined;
    const cached = useMsaa ? shader.fullscreenPipelineMsaa : shader.fullscreenPipeline;
    if (cached !== undefined) return cached;
    const colorTargets = buildRhiColorTargets(shader.desc);
    const depthStencil = buildRhiDepthStencil(shader.desc, false, 'always');
    const explicit =
      this.device.caps.backendKind === 'wgpu-webgl2'
        ? this.getOrCreateExplicitGroup0Layout(`fs:${shaderId}`, shader.desc.code, false)
        : undefined;
    const res = this.device.createRenderPipeline({
      label: shader.desc.label ? `${shader.desc.label}.fullscreen` : `kernel.fs.${shaderId}`,
      layout: explicit !== undefined ? explicit.pipelineLayout : this.resolvePipelineLayout('auto'),
      vertex: {
        module: shader.module,
        entryPoint: shader.desc.vertexEntryPoint ?? 'vs_main',
        buffers: [],
      },
      fragment: {
        module: shader.module,
        entryPoint: shader.desc.fragmentEntryPoint ?? 'fs_main',
        targets: colorTargets,
      },
      ...(depthStencil === undefined ? {} : { depthStencil }),
      multisample: { count: useMsaa ? 4 : (shader.desc.sampleCount ?? 1) },
    });
    if (!res.ok) return undefined;
    if (explicit !== undefined) {
      this.explicitPsoBgl0.set(res.value as unknown as object, explicit.bgl0);
    }
    if (useMsaa) {
      shader.fullscreenPipelineMsaa = res.value;
    } else {
      shader.fullscreenPipeline = res.value;
    }
    return res.value;
  }

  private getOrCreateMultiEntryComputePipeline(
    shaderId: number,
    shader: RhiShaderRecord,
    words: Uint32Array,
    bindingSetId: number,
  ): ComputePipeline | undefined {
    const start =
      bindingSetId === INVALID_HANDLE ? undefined : this.frameBindingOffsets.get(bindingSetId);
    const bound = start === undefined ? undefined : collectFrameSetBindingSlots(words, start);
    const slotKey = bound === undefined || bound.slots.size === 0 ? 'auto' : bound.key;
    const cached = shader.computePipelinesBySlots?.get(slotKey);
    if (cached !== undefined) return cached;
    const explicit =
      bound !== undefined && bound.slots.size > 0
        ? this.getOrCreateExplicitGroup0Layout(
            `cs:${shaderId}:${slotKey}`,
            shader.desc.code,
            true,
            bound.slots,
          )
        : this.device.caps.backendKind === 'wgpu-webgl2'
          ? this.getOrCreateExplicitGroup0Layout(`cs:${shaderId}`, shader.desc.code, true)
          : undefined;
    const res = this.device.createComputePipeline({
      label: shader.desc.label ? `${shader.desc.label}.compute` : `kernel.cs.${shaderId}`,
      layout: explicit !== undefined ? explicit.pipelineLayout : this.resolvePipelineLayout('auto'),
      compute: {
        module: shader.module,
        entryPoint: shader.desc.computeEntryPoint ?? 'cs_main',
      },
    });
    if (!res.ok) return undefined;
    if (explicit !== undefined) {
      this.explicitPsoBgl0.set(res.value as unknown as object, explicit.bgl0);
    }
    shader.computePipelinesBySlots ??= new Map();
    shader.computePipelinesBySlots.set(slotKey, res.value);
    return res.value;
  }

  private getOrCreateComputePipeline(
    shaderId: number,
    words: Uint32Array,
    bindingSetId: number,
  ): ComputePipeline | undefined {
    const shader = this.shaders.get(shaderId);
    if (shader === undefined) return undefined;
    const isMultiEntry =
      shader.desc.code.indexOf('@compute') !== shader.desc.code.lastIndexOf('@compute');
    if (isMultiEntry) {
      return this.getOrCreateMultiEntryComputePipeline(shaderId, shader, words, bindingSetId);
    }
    if (shader.computePipeline !== undefined) return shader.computePipeline;
    const explicit =
      this.device.caps.backendKind === 'wgpu-webgl2'
        ? this.getOrCreateExplicitGroup0Layout(`cs:${shaderId}`, shader.desc.code, true)
        : undefined;
    const res = this.device.createComputePipeline({
      label: shader.desc.label ? `${shader.desc.label}.compute` : `kernel.cs.${shaderId}`,
      layout: explicit !== undefined ? explicit.pipelineLayout : this.resolvePipelineLayout('auto'),
      compute: {
        module: shader.module,
        entryPoint: shader.desc.computeEntryPoint ?? 'cs_main',
      },
    });
    if (!res.ok) return undefined;
    if (explicit !== undefined) {
      this.explicitPsoBgl0.set(res.value as unknown as object, explicit.bgl0);
    }
    shader.computePipeline = res.value;
    return res.value;
  }

  private uploadFrameUniforms(uniformData: Uint8Array): Result<void, KernelError> | undefined {
    if (uniformData.byteLength === 0) {
      this.currentStreamUniformBase = 0;
      return undefined;
    }
    let offset = this.multiViewBatchActive ? (this.multiViewUniformCursor + 255) & ~255 : 0;
    const alignedSpan = (uniformData.byteLength + 255) & ~255;
    const needed = offset + alignedSpan + VIEW_UNIFORM_SLOT_STRIDE;
    if (this.frameUniformBuffer === undefined || this.frameUniformCapacity < needed) {
      if (this.frameUniformBuffer !== undefined) {
        this.retireOrDestroyBuffer(this.frameUniformBuffer);
      }
      const cap = Math.max(65_536, needed * 2);
      const bufRes = this.device.createBuffer({
        label: 'kernel.frame-uniform-ring',
        size: cap,
        usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
      });
      if (!bufRes.ok) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'frame uniform ring',
          bufRes.error.hint,
        );
      }
      this.frameUniformBuffer = bufRes.value;
      this.frameUniformCapacity = cap;
      offset = 0;
    }
    this.currentStreamUniformBase = offset;
    if (this.multiViewBatchActive)
      this.multiViewUniformCursor = offset + Math.max(256, alignedSpan);
    const w = this.device.queue.writeBuffer(
      this.frameUniformBuffer,
      offset,
      alignBufferBytes4(uniformData),
    );
    if (!w.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'frame uniform write',
        w.error.hint,
      );
    }
    return undefined;
  }

  private execEnsurePoolTexture(
    physCmds: Uint32Array,
    cursor: number,
  ): Result<void, KernelError> | undefined {
    const slotId = physCmds[cursor + 1] as number;
    const fsd = physCmds[cursor + 2] as number;
    const format = textureFormatCodeToGPUTextureFormat(fsd & 0xff);
    const is3d = ((fsd >>> 24) & 1) !== 0;
    const samples = is3d ? 1 : Math.max(1, (fsd >>> 8) & 0xff);
    const width = Math.max(1, physCmds[cursor + 3] as number);
    const height = Math.max(1, physCmds[cursor + 4] as number);
    const lm = physCmds[cursor + 5] as number;
    const layers = Math.max(1, lm & 0xffff);
    const mips = Math.max(1, (lm >>> 16) & 0xffff);
    const rawUsage = physCmds[cursor + 6] as number;
    const usage = is3d
      ? (rawUsage | GPU_TEX_COPY_SRC | GPU_TEX_TEXTURE_BINDING) >>> 0
      : (rawUsage | GPU_TEX_COPY_SRC | GPU_TEX_RENDER_ATTACHMENT) >>> 0;
    const existing = this.poolTextures.get(slotId);
    if (
      existing === undefined ||
      existing.width !== width ||
      existing.height !== height ||
      existing.format !== format ||
      existing.samples !== samples ||
      existing.mipLevelCount !== mips ||
      existing.arrayLayerCount !== layers ||
      Boolean(existing.is3d) !== is3d
    ) {
      if (existing !== undefined) this.retireOrDestroyTexture(existing.texture);
      const texRes = this.device.createTexture({
        label: `kernel.pool.${slotId}`,
        size: { width, height, depthOrArrayLayers: layers },
        mipLevelCount: mips,
        sampleCount: samples,
        ...(is3d ? { dimension: '3d' as const } : {}),
        format,
        usage,
      });
      if (!texRes.ok) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'pool texture',
          texRes.error.hint,
          slotId,
        );
      }
      const viewRes = this.device.createTextureView(texRes.value, {});
      if (!viewRes.ok) {
        this.device.destroyTexture(texRes.value);
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'pool view',
          viewRes.error.hint,
          slotId,
        );
      }
      this.poolTextures.set(slotId, {
        texture: texRes.value,
        view: viewRes.value,
        width,
        height,
        format,
        samples,
        mipLevelCount: mips,
        arrayLayerCount: layers,
        is3d,
      });
    }
    return undefined;
  }

  private buildDepthStencilAttachment(
    physCmds: Uint32Array,
    base: number,
  ): RenderPassDepthStencilAttachment | undefined {
    const depthHandle = physCmds[base] as number;
    const mipLayer = physCmds[base + 1] as number;
    const view = this.resolveAttachmentView(
      depthHandle,
      mipLayer & 0xffff,
      (mipLayer >>> 16) & 0xffff,
    );
    if (view === undefined) return undefined;
    const lsr = physCmds[base + 2] as number;
    const readOnly = ((lsr >>> 16) & 1) !== 0;
    const hasStencilFmt = formatHasStencilAspect(this.resolveAttachmentFormat(depthHandle));
    const hasStencilBits = ((lsr >>> 17) & 1) !== 0;
    const stencilReadOnly = ((lsr >>> 20) & 1) !== 0;
    return {
      view,
      ...(readOnly
        ? { depthReadOnly: true }
        : {
            depthLoadOp: (lsr & 0xff) === LOAD_OP_LOAD ? 'load' : 'clear',
            depthStoreOp: ((lsr >>> 8) & 0xff) === STORE_OP_DISCARD ? 'discard' : 'store',
            depthClearValue: bitsToF32(physCmds[base + 3] as number),
          }),
      ...(hasStencilFmt
        ? stencilReadOnly
          ? { stencilReadOnly: true }
          : {
              stencilLoadOp: hasStencilBits && ((lsr >>> 18) & 1) !== 0 ? 'load' : 'clear',
              stencilStoreOp: hasStencilBits && ((lsr >>> 19) & 1) !== 0 ? 'discard' : 'store',
              stencilClearValue: hasStencilBits ? (lsr >>> 24) & 0xff : 0,
            }
        : {}),
    };
  }

  private buildColorAttachment(
    physCmds: Uint32Array,
    b: number,
    slot: number,
  ): RenderPassColorAttachment | undefined {
    const mipLayer = physCmds[b + 2] as number;
    const mip = mipLayer & 0xffff;
    const layer = (mipLayer >>> 16) & 0xffff;
    const attHandle = physCmds[b] as number;
    const attMeta = this.resolveTextureMeta(attHandle);
    const view = this.resolveAttachmentView(attHandle, mip, layer);
    if (view === undefined) return undefined;
    const resolveView = this.resolveAttachmentView(physCmds[b + 1] as number, mip, layer);
    const ls = physCmds[b + 3] as number;
    const loadOp = (ls & 0xff) === LOAD_OP_LOAD ? 'load' : 'clear';
    const storeOp = ((ls >>> 8) & 0xff) === STORE_OP_DISCARD ? 'discard' : 'store';
    const attFmt = this.resolveAttachmentFormat(attHandle);
    if (attFmt !== undefined) this.activePassColorFormats.push(attFmt);
    const isLayered = attMeta?.is3d === true || (attMeta?.arrayLayerCount ?? 1) > 1;
    if (slot === 0 && loadOp === 'clear' && isLayered) {
      this.activePassLayeredClear = true;
    }
    const depthSlice =
      attMeta?.is3d === true
        ? Math.min(layer, Math.max(0, attMeta.arrayLayerCount - 1))
        : undefined;
    return {
      view,
      ...(depthSlice === undefined ? {} : { depthSlice }),
      ...(resolveView === undefined ? {} : { resolveTarget: resolveView }),
      loadOp,
      storeOp,
      clearValue: {
        r: bitsToF32(physCmds[b + 4] as number),
        g: bitsToF32(physCmds[b + 5] as number),
        b: bitsToF32(physCmds[b + 6] as number),
        a: bitsToF32(physCmds[b + 7] as number),
      },
    };
  }

  private beginRenderPass(
    encoder: RhiCommandEncoder,
    physCmds: Uint32Array,
    cursor: number,
  ): RhiRenderPassEncoder {
    const labelId = physCmds[cursor + 1] as number;
    const meta = physCmds[cursor + 2] as number;
    const colorCount = meta & 0xff;
    const hasDepth = ((meta >>> 8) & 1) !== 0;
    this.activePassSampleCount =
      colorCount > 0
        ? this.resolveAttachmentSampleCount(physCmds[cursor + 3] as number)
        : hasDepth
          ? this.resolveAttachmentSampleCount(physCmds[cursor + 3 + colorCount * 8] as number)
          : 1;
    this.activePassColorFormats.length = 0;
    this.activePassLayeredClear = false;
    this.activePassDrewWork = false;
    const colorAttachments: RenderPassColorAttachment[] = [];
    for (let c = 0; c < colorCount; c++) {
      const att = this.buildColorAttachment(physCmds, cursor + 3 + c * 8, c);
      if (att !== undefined) colorAttachments.push(att);
    }
    const depthFormat = hasDepth
      ? this.resolveAttachmentFormat(physCmds[cursor + 3 + colorCount * 8] as number)
      : undefined;
    this.activePassDepthFormat = depthFormat;
    const baseColorKey =
      this.activePassColorFormats.length === colorAttachments.length &&
      this.activePassColorFormats.length > 0
        ? this.activePassColorFormats.join('+')
        : '';
    this.activePassColorFormatKey =
      depthFormat !== undefined && depthFormat !== 'depth32float'
        ? `${baseColorKey}@${depthFormat}`
        : baseColorKey;
    const depthAttachment = hasDepth
      ? this.buildDepthStencilAttachment(physCmds, cursor + 3 + colorCount * 8)
      : undefined;
    const timestampWrites = this.allocatePassTimestampWrites(labelId, 'raster');
    const passLabel =
      getRhiReplayHooks(this.device)?.resolvePassLabel?.(labelId, 'raster') ??
      `kernel.pass.${labelId}`;
    return encoder.beginRenderPass({
      label: passLabel,
      colorAttachments,
      ...(depthAttachment === undefined ? {} : { depthStencilAttachment: depthAttachment }),
      ...(timestampWrites === undefined ? {} : { timestampWrites }),
    });
  }

  private execPassLifecycleOp(
    encoder: RhiCommandEncoder,
    opcode: number,
    physCmds: Uint32Array,
    cursor: number,
  ): boolean {
    switch (opcode) {
      case PHYS_BEGIN_RENDER_PASS: {
        this.activeRenderPipeline = undefined;
        this.activePsoIs4Bgl = false;
        this.activePsoHasCustomMatLayout = false;
        this.boundScene4BglGroups = false;
        this.activePsoPoolStride = 0;
        this.resetPassGeometryBindings();
        this.currentViewOffset = 0;
        this.currentExtraBindings = 0;
        this.activeRenderPass = this.beginRenderPass(encoder, physCmds, cursor);
        return true;
      }
      case PHYS_END_RENDER_PASS: {
        if (this.activeRenderPass !== undefined) {
          if (this.activePassLayeredClear && !this.activePassDrewWork) {
            const fmt = this.activePassColorFormats[0];
            const noop =
              fmt === undefined
                ? undefined
                : this.scene4Bgl?.getOrCreateLayeredNoopPipeline(
                    fmt,
                    this.activePassDepthFormat,
                    (label, code) => {
                      const res = this.compileShaderModule({ label, code });
                      return res?.ok ? res.value : undefined;
                    },
                  );
            if (noop !== undefined) {
              this.activeRenderPass.setPipeline(noop);
              this.activeRenderPass.draw(0, 1, 0, 0);
            }
          }
          this.activeRenderPass.end();
          this.activeRenderPass = undefined;
        }
        this.activePassLayeredClear = false;
        this.activePassDrewWork = false;
        this.activeRenderPipeline = undefined;
        this.activePsoIs4Bgl = false;
        this.activePsoHasCustomMatLayout = false;
        this.boundScene4BglGroups = false;
        return true;
      }
      case PHYS_BEGIN_COMPUTE_PASS: {
        const labelId = physCmds[cursor + 1] as number;
        const timestampWrites = this.allocatePassTimestampWrites(labelId, 'compute');
        const passLabel =
          getRhiReplayHooks(this.device)?.resolvePassLabel?.(labelId, 'compute') ??
          `kernel.compute.${labelId}`;
        this.activeComputePass = encoder.beginComputePass({
          label: passLabel,
          ...(timestampWrites === undefined ? {} : { timestampWrites }),
        });
        return true;
      }
      case PHYS_END_COMPUTE_PASS: {
        if (this.activeComputePass !== undefined) {
          this.activeComputePass.end();
          this.activeComputePass = undefined;
        }
        return true;
      }
      default:
        return false;
    }
  }

  private execRenderStateOp(
    pass: RhiRenderPassEncoder,
    opcode: number,
    physCmds: Uint32Array,
    cursor: number,
  ): boolean {
    switch (opcode) {
      case PHYS_SET_PSO: {
        const entry = this.getOrCreateRenderPipeline(
          physCmds[cursor + 1] as number,
          physCmds[cursor + 2] as number,
          physCmds[cursor + 3] as number,
          physCmds[cursor + 4] as number,
          physCmds[cursor + 5] as number,
        );
        if (entry !== undefined) {
          pass.setPipeline(entry.pipeline);
          this.activeRenderPipeline = entry.pipeline;
          this.activePsoIs4Bgl = entry.is4Bgl;
          this.activePsoHasCustomMatLayout = entry.hasCustomMatLayout;
          this.activePsoPoolStride = entry.poolVertexStride;
          if (!entry.is4Bgl) {
            this.boundScene4BglGroups = false;
          } else if (!this.boundScene4BglGroups) {
            this.bindScene4BglPassGroups(pass, physCmds);
          }
        }
        return true;
      }
      case PHYS_SET_BIND_GROUP: {
        this.execRenderBindGroup(pass, physCmds, cursor);
        return true;
      }
      case PHYS_SET_VIEWPORT: {
        pass.setViewport?.(
          bitsToF32(physCmds[cursor + 1] as number),
          bitsToF32(physCmds[cursor + 2] as number),
          bitsToF32(physCmds[cursor + 3] as number),
          bitsToF32(physCmds[cursor + 4] as number),
          bitsToF32(physCmds[cursor + 5] as number),
          bitsToF32(physCmds[cursor + 6] as number),
        );
        return true;
      }
      case PHYS_SET_SCISSOR: {
        pass.setScissorRect?.(
          physCmds[cursor + 1] as number,
          physCmds[cursor + 2] as number,
          physCmds[cursor + 3] as number,
          physCmds[cursor + 4] as number,
        );
        return true;
      }
      case PHYS_SET_STENCIL_REF: {
        pass.setStencilReference?.(physCmds[cursor + 1] as number);
        return true;
      }
      default:
        return false;
    }
  }

  private execRenderDrawOp(
    pass: RhiRenderPassEncoder,
    opcode: number,
    physCmds: Uint32Array,
    cursor: number,
  ): boolean {
    switch (opcode) {
      case PHYS_DRAW: {
        this.activePassDrewWork = true;
        const vertexBase = this.pendingVbOffset === 0 ? 0 : this.resolveVertexBase(pass);
        pass.draw(
          physCmds[cursor + 1] as number,
          physCmds[cursor + 2] as number,
          (physCmds[cursor + 3] as number) + vertexBase,
          physCmds[cursor + 4] as number,
        );
        return true;
      }
      case PHYS_DRAW_INDIRECT: {
        const buf = this.buffers.get(physCmds[cursor + 1] as number);
        if (buf !== undefined) {
          this.activePassDrewWork = true;
          // Indirect arguments live on the GPU and cannot take a pooled base vertex.
          if (this.pendingVbOffset !== 0) this.bindPendingVertexOffset(pass);
          pass.drawIndirect(buf, physCmds[cursor + 2] as number);
        }
        return true;
      }
      case PHYS_DRAW_FULLSCREEN: {
        const shaderId = physCmds[cursor + 1] as number;
        const bindingSetId = physCmds[cursor + 2] as number;
        const pso = this.getOrCreateFullscreenPipeline(shaderId);
        if (pso !== undefined) {
          this.activePassDrewWork = true;
          this.activePsoIs4Bgl = false;
          this.activePsoHasCustomMatLayout = false;
          this.activePsoPoolStride = 0;
          this.boundScene4BglGroups = false;
          this.activeRenderPipeline = pso;
          pass.setPipeline(pso);
          this.bindFrameSet(pass, pso, physCmds, bindingSetId);
          pass.draw(3, 1, 0, 0);
        }
        return true;
      }
      default:
        return false;
    }
  }

  private execComputeAndCopyOp(
    encoder: RhiCommandEncoder,
    opcode: number,
    physCmds: Uint32Array,
    cursor: number,
  ): void {
    switch (opcode) {
      case PHYS_DISPATCH: {
        if (this.activeComputePass !== undefined) {
          const shaderId = physCmds[cursor + 1] as number;
          const bindingSetId = physCmds[cursor + 2] as number;
          const pso = this.getOrCreateComputePipeline(shaderId, physCmds, bindingSetId);
          if (pso !== undefined) {
            this.activeComputePass.setPipeline(pso);
            this.bindFrameSet(this.activeComputePass, pso, physCmds, bindingSetId);
            this.activeComputePass.dispatchWorkgroups(
              physCmds[cursor + 5] as number,
              physCmds[cursor + 6] as number,
              physCmds[cursor + 7] as number,
            );
          }
        }
        break;
      }
      case PHYS_DISPATCH_INDIRECT: {
        if (this.activeComputePass !== undefined) {
          const shaderId = physCmds[cursor + 1] as number;
          const bindingSetId = physCmds[cursor + 2] as number;
          const buf = this.buffers.get(physCmds[cursor + 3] as number);
          const pso = this.getOrCreateComputePipeline(shaderId, physCmds, bindingSetId);
          if (pso !== undefined && buf !== undefined) {
            this.activeComputePass.setPipeline(pso);
            this.bindFrameSet(this.activeComputePass, pso, physCmds, bindingSetId);
            this.activeComputePass.dispatchWorkgroupsIndirect(buf, physCmds[cursor + 4] as number);
          }
        }
        break;
      }
      case PHYS_COPY_TEXTURE: {
        const src = this.resolveTextureMeta(physCmds[cursor + 1] as number);
        const dstHandle = physCmds[cursor + 3] as number;
        const dst = this.resolveTextureMeta(dstHandle);
        if (src !== undefined && dst !== undefined) {
          const srcMeta = physCmds[cursor + 2] as number;
          const dstMeta = physCmds[cursor + 4] as number;
          const origin = consumeKernelCopyTextureOrigin(dstHandle);
          encoder.copyTextureToTexture(
            {
              texture: src.texture,
              mipLevel: srcMeta & 0xffff,
              origin: {
                x: origin?.srcX ?? 0,
                y: origin?.srcY ?? 0,
                z: (srcMeta >>> 16) & 0xffff,
              },
            },
            {
              texture: dst.texture,
              mipLevel: dstMeta & 0xffff,
              origin: {
                x: origin?.dstX ?? 0,
                y: origin?.dstY ?? 0,
                z: (dstMeta >>> 16) & 0xffff,
              },
            },
            {
              width: Math.max(1, physCmds[cursor + 5] as number),
              height: Math.max(1, physCmds[cursor + 6] as number),
              depthOrArrayLayers: Math.max(1, physCmds[cursor + 7] as number),
            },
          );
        }
        break;
      }
      case PHYS_COPY_BUFFER: {
        const src = this.buffers.get(physCmds[cursor + 1] as number);
        const dst = this.buffers.get(physCmds[cursor + 3] as number);
        if (src !== undefined && dst !== undefined) {
          encoder.copyBufferToBuffer(
            src,
            physCmds[cursor + 2] as number,
            dst,
            physCmds[cursor + 4] as number,
            physCmds[cursor + 5] as number,
          );
        }
        break;
      }
      case PHYS_GENERATE_MIPS: {
        this.execGenerateMips(encoder, physCmds[cursor + 1] as number);
        break;
      }
      case PHYS_REQUEST_READBACK: {
        this.execRequestReadback(
          encoder,
          physCmds[cursor + 1] as number,
          physCmds[cursor + 2] as number,
          physCmds[cursor + 3] as number,
        );
        break;
      }
      default:
        break;
    }
  }

  private ensureMipgenPipeline(format: GPUTextureFormat): RenderPipeline | undefined {
    const cached = this.mipgenPipelines.get(format);
    if (cached !== undefined) return cached;
    if (this.mipgenShader === undefined) {
      const modRes = this.compileShaderModule({ label: 'kernel.mipgen.shader', code: MIPGEN_WGSL });
      if (modRes === undefined || !modRes.ok) return undefined;
      this.mipgenShader = modRes.value;
    }
    if (this.mipgenSampler === undefined) {
      const smpRes = this.device.createSampler({
        label: 'kernel.mipgen.sampler',
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });
      if (!smpRes.ok) return undefined;
      this.mipgenSampler = smpRes.value;
    }
    const explicit =
      this.device.caps.backendKind === 'wgpu-webgl2'
        ? this.getOrCreateExplicitGroup0Layout('mipgen', MIPGEN_WGSL, false)
        : undefined;
    const psoRes = this.device.createRenderPipeline({
      label: `kernel.mipgen.${format}`,
      layout: explicit !== undefined ? explicit.pipelineLayout : this.resolvePipelineLayout('auto'),
      vertex: { module: this.mipgenShader, entryPoint: 'vs_main', buffers: [] },
      fragment: { module: this.mipgenShader, entryPoint: 'fs_main', targets: [{ format }] },
      multisample: { count: 1 },
    });
    if (!psoRes.ok) return undefined;
    if (explicit !== undefined) {
      this.explicitPsoBgl0.set(psoRes.value as unknown as object, explicit.bgl0);
    }
    this.mipgenPipelines.set(format, psoRes.value);
    return psoRes.value;
  }

  private compileShaderModule(desc: {
    label?: string | undefined;
    code: string;
  }): Result<ShaderModule, import('@forgeax/engine-rhi').RhiError> | undefined {
    if (this.createShaderModuleImmediateFn !== undefined) {
      return this.createShaderModuleImmediateFn(this.device, desc);
    }
    const duck = this.device as RhiDevice & {
      createShaderModule?: (d: {
        label?: string | undefined;
        code: string;
      }) => Result<ShaderModule, import('@forgeax/engine-rhi').RhiError>;
    };
    return duck.createShaderModule?.(desc);
  }

  private execGenerateMips(encoder: RhiCommandEncoder, texHandle: number): void {
    const meta = this.resolveTextureMeta(texHandle);
    if (meta === undefined || meta.mipLevelCount <= 1) return;
    const pso = this.ensureMipgenPipeline(meta.format);
    if (pso === undefined || this.mipgenSampler === undefined) return;
    const layout = this.resolvePipelineGroupLayout(pso, 0);
    if (layout === undefined) return;
    for (let layer = 0; layer < meta.arrayLayerCount; layer++) {
      for (let mip = 1; mip < meta.mipLevelCount; mip++) {
        const srcViewRes = this.device.createTextureView(meta.texture, {
          dimension: '2d',
          baseMipLevel: mip - 1,
          mipLevelCount: 1,
          baseArrayLayer: layer,
          arrayLayerCount: 1,
        });
        const dstViewRes = this.device.createTextureView(meta.texture, {
          dimension: '2d',
          baseMipLevel: mip,
          mipLevelCount: 1,
          baseArrayLayer: layer,
          arrayLayerCount: 1,
        });
        if (!srcViewRes.ok || !dstViewRes.ok) continue;
        const bgRes = this.device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: { kind: 'textureView', value: srcViewRes.value } },
            { binding: 1, resource: { kind: 'sampler', value: this.mipgenSampler } },
          ],
        });
        if (!bgRes.ok) continue;
        const pass = encoder.beginRenderPass({
          label: `kernel.mipgen.${layer}.${mip}`,
          colorAttachments: [
            {
              view: dstViewRes.value,
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0, g: 0, b: 0, a: 0 },
            },
          ],
        });
        pass.setPipeline(pso);
        pass.setBindGroup(0, bgRes.value);
        pass.draw(3, 1, 0, 0);
        pass.end();
      }
    }
  }

  private execRequestReadback(
    encoder: RhiCommandEncoder,
    texHandle: number,
    ticketId: number,
    layerMip: number,
  ): void {
    const meta = this.resolveTextureMeta(texHandle);
    if (meta === undefined) return;
    const mip = layerMip & 0xffff;
    const layer = (layerMip >>> 16) & 0xffff;
    const width = Math.max(1, meta.width >>> mip);
    const height = Math.max(1, meta.height >>> mip);
    const bpp = textureFormatBytesPerPixel(meta.format);
    const unpaddedRow = width * bpp;
    const paddedRow = (unpaddedRow + 255) & ~255;
    const size = Math.max(4, paddedRow * height);
    const old = this.pendingReadbacks.get(ticketId);
    if (old !== undefined) {
      this.retireOrDestroyBuffer(old.staging);
      this.pendingReadbacks.delete(ticketId);
    }
    const bufRes = this.device.createBuffer({
      label: `kernel.readback.${ticketId}`,
      size,
      usage: GPU_USAGE_COPY_DST | GPU_USAGE_MAP_READ,
    });
    if (!bufRes.ok) return;
    encoder.copyTextureToBuffer(
      { texture: meta.texture, mipLevel: mip, origin: { x: 0, y: 0, z: layer } },
      { buffer: bufRes.value, offset: 0, bytesPerRow: paddedRow, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
    this.pendingReadbacks.set(ticketId, {
      staging: bufRes.value,
      width,
      height,
      unpaddedRow,
      paddedRow,
      format: meta.format,
    });
  }

  async readbackTicket(ticketId: number): Promise<Result<KernelReadbackResult, KernelError>> {
    if (this.multiViewBatchActive) {
      await new Promise<void>((resolve) => this.multiViewSubmitWaiters.push(resolve));
    }
    this.flushDeferredCommands();
    const pending = this.pendingReadbacks.get(ticketId);
    if (pending === undefined) {
      return kernelErr(
        'kernel-handle-invalid',
        'RhiPhysicalExecutor.readbackTicket',
        'queued readback ticket',
        'call requestReadback in frame before reading ticket',
        ticketId,
      );
    }
    this.pendingReadbacks.delete(ticketId);
    const totalBytes = pending.paddedRow * pending.height;
    try {
      if (typeof pending.staging.mapAsync !== 'function') {
        if (this.device.caps.backendKind === 'null') {
          return ok({
            width: pending.width,
            height: pending.height,
            format: pending.format,
            pixels: new Uint8Array(pending.unpaddedRow * pending.height),
          });
        }
        return kernelErr(
          'kernel-capability-unsupported',
          'RhiPhysicalExecutor.readbackTicket',
          'Buffer.mapAsync',
          'staging buffer does not implement mapAsync',
          ticketId,
        );
      }
      const mapped = await pending.staging.mapAsync(1 /* GPUMapMode.READ */, 0, totalBytes);
      if (!mapped.ok) {
        return kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor.readbackTicket',
          'buffer readback mapAsync',
          mapped.error.hint,
          ticketId,
        );
      }
      try {
        const range = mapped.value.getMappedRange(0, totalBytes);
        if (!range.ok) {
          return kernelErr(
            'kernel-backend-runtime-error',
            'RhiPhysicalExecutor.readbackTicket',
            'buffer readback getMappedRange',
            range.error.hint,
            ticketId,
          );
        }
        const src = new Uint8Array(range.value);
        const out = new Uint8Array(pending.unpaddedRow * pending.height);
        for (let row = 0; row < pending.height; row++) {
          out.set(
            src.subarray(row * pending.paddedRow, row * pending.paddedRow + pending.unpaddedRow),
            row * pending.unpaddedRow,
          );
        }
        return ok({
          width: pending.width,
          height: pending.height,
          format: pending.format,
          pixels: out,
        });
      } finally {
        mapped.value.unmap();
      }
    } finally {
      this.device.destroyBuffer(pending.staging);
    }
  }

  private executeCommand(
    encoder: RhiCommandEncoder,
    opcode: number,
    physCmds: Uint32Array,
    cursor: number,
  ): Result<void, KernelError> | undefined {
    switch (opcode) {
      case PHYS_ENSURE_POOL_TEX:
        return this.execEnsurePoolTexture(physCmds, cursor);
      case PHYS_RETIRE_POOL_TEX: {
        const slotId = physCmds[cursor + 1] as number;
        const existing = this.poolTextures.get(slotId);
        if (existing !== undefined) {
          this.retireOrDestroyTexture(existing.texture);
          this.poolTextures.delete(slotId);
        }
        return undefined;
      }
      case PHYS_DEF_BINDING_SET:
        return this.execDefBindingSet(physCmds, cursor);
    }
    if (this.execPassLifecycleOp(encoder, opcode, physCmds, cursor)) return undefined;
    if (this.activeRenderPass !== undefined) {
      if (this.execRenderStateOp(this.activeRenderPass, opcode, physCmds, cursor)) return undefined;
      if (this.execRenderDrawOp(this.activeRenderPass, opcode, physCmds, cursor)) return undefined;
    }
    this.execComputeAndCopyOp(encoder, opcode, physCmds, cursor);
    return undefined;
  }

  private execDefBindingSet(
    physCmds: Uint32Array,
    cursor: number,
  ): Result<void, KernelError> | undefined {
    const setId = physCmds[cursor + 1] as number;
    const wordLen = (physCmds[cursor] as number) >>> 16;
    const count = physCmds[cursor + 2] as number;
    if (wordLen !== 3 + 3 * count)
      return kernelErr(
        'kernel-command-stream-malformed',
        'RhiPhysicalExecutor',
        'complete binding set',
        'entry count does not match its command length',
      );
    const end = cursor + wordLen;
    for (let off = cursor + 3; off < end; off += 3) {
      const kind = (physCmds[off] as number) >>> 16;
      if (
        kind === BINDING_KIND_SCENE_TLAS ||
        kind === BINDING_KIND_SCENE_RT_INSTANCES ||
        kind === BINDING_KIND_SCENE_RT_TRIANGLES
      ) {
        return kernelErr(
          'kernel-capability-unsupported',
          'RhiPhysicalExecutor',
          'native Rust wgpu backend with EXPERIMENTAL_RAY_QUERY',
          'scene acceleration structure bindings (TLAS / RT instances) require the native render-kernel backend',
        );
      }
    }
    this.frameBindingOffsets.set(setId, cursor);
    return undefined;
  }

  private bindHotMaterialGroup(pass: RhiRenderPassEncoder, matId: number): void {
    const slot = matId & HANDLE_SLOT_MASK;
    if (this.activePsoHasCustomMatLayout) {
      const customBg =
        this.customMatIdBySlot[slot] === matId
          ? this.customMatBgBySlot[slot]
          : this.getOrCreateMaterialBindGroup(matId, true);
      if (customBg !== undefined) pass.setBindGroup(BGL_SLOT_MATERIAL, customBg);
      return;
    }
    // Standard layout: the group is shared per page; the block is a dynamic offset.
    let matBg: BindGroup | undefined;
    let offset: number;
    if (this.matIdBySlot[slot] === matId) {
      matBg = this.matBgBySlot[slot];
      offset = this.matOffsetBySlot[slot] as number;
    } else {
      matBg = this.getOrCreateMaterialBindGroup(matId, false);
      offset = this.materials.get(matId)?.uniform.offsetBytes ?? 0;
    }
    if (matBg === undefined) return;
    this.matOffsetScratch[0] = offset;
    pass.setBindGroup(BGL_SLOT_MATERIAL, matBg, this.matOffsetScratch);
  }

  private execHotRenderPassOp(
    pass: RhiRenderPassEncoder,
    opcode: number,
    physCmds: Uint32Array,
    cursor: number,
  ): boolean {
    if (opcode === PHYS_DRAW_INDEXED) {
      this.activePassDrewWork = true;
      const vertexBase = this.pendingVbOffset === 0 ? 0 : this.resolveVertexBase(pass);
      pass.drawIndexed(
        physCmds[cursor + 1] as number,
        physCmds[cursor + 2] as number,
        (physCmds[cursor + 3] as number) + this.indexBase,
        ((physCmds[cursor + 4] as number) | 0) + vertexBase,
        physCmds[cursor + 5] as number,
      );
      return true;
    }
    if (opcode === PHYS_SET_BIND_GROUP) {
      if ((physCmds[cursor + 1] as number) !== BGL_SLOT_MATERIAL || !this.activePsoIs4Bgl) {
        return false;
      }
      this.bindHotMaterialGroup(pass, physCmds[cursor + 2] as number);
      return true;
    }
    if (opcode === PHYS_SET_VB) {
      this.bindVertexBufferOp(
        pass,
        physCmds[cursor + 1] as number,
        physCmds[cursor + 2] as number,
        physCmds[cursor + 3] as number,
      );
      return true;
    }
    if (opcode === PHYS_SET_IB) {
      this.bindIndexBufferOp(
        pass,
        physCmds[cursor + 1] as number,
        (physCmds[cursor + 2] as number) !== 0,
        physCmds[cursor + 3] as number,
      );
      return true;
    }
    return false;
  }

  private lookupMesh(meshId: number): RhiMeshRecord | undefined {
    const slot = meshId & HANDLE_SLOT_MASK;
    return (
      (this.meshIdBySlot[slot] === meshId ? this.meshBySlot[slot] : undefined) ??
      this.meshes.get(meshId)
    );
  }

  private bindVertexBufferOp(
    pass: RhiRenderPassEncoder,
    rawSlot: number,
    meshOrBuf: number,
    offset: number,
  ): void {
    const vbSlot = rawSlot & 0x7fff_ffff;
    const mesh = (rawSlot & 0x8000_0000) !== 0 ? undefined : this.lookupMesh(meshOrBuf);
    if (mesh === undefined) {
      const buf = this.buffers.get(meshOrBuf);
      if (buf === undefined) return;
      pass.setVertexBuffer(vbSlot, buf, offset);
      if (vbSlot === 0) this.noteVertexBinding(buf, offset, 0);
      return;
    }
    const range = mesh.vb;
    if (vbSlot !== 0) {
      pass.setVertexBuffer(vbSlot, range.buffer, range.offsetBytes + offset);
    } else if (offset !== 0) {
      pass.setVertexBuffer(0, range.buffer, range.offsetBytes + offset);
      this.noteVertexBinding(range.buffer, range.offsetBytes + offset, 0);
    } else {
      // Keep the shared page bound; draws address this mesh by base vertex.
      if (this.boundVb !== range.buffer || this.boundVbOffset !== 0) {
        pass.setVertexBuffer(0, range.buffer, 0);
      }
      this.noteVertexBinding(range.buffer, 0, range.offsetBytes);
    }
  }

  private noteVertexBinding(buffer: Buffer, boundOffset: number, pendingOffset: number): void {
    this.boundVb = buffer;
    this.boundVbOffset = boundOffset;
    this.pendingVbOffset = pendingOffset;
  }

  private bindIndexBufferOp(
    pass: RhiRenderPassEncoder,
    meshOrBuf: number,
    isUint32: boolean,
    offset: number,
  ): void {
    const mesh = this.lookupMesh(meshOrBuf);
    const range = mesh?.ib;
    const buffer = mesh === undefined ? this.buffers.get(meshOrBuf) : range?.buffer;
    if (buffer === undefined) return;
    // A mesh bound at offset 0 keeps its shared page bound and is addressed by first index.
    const pooled = range !== undefined && offset === 0;
    const bindOffset = pooled ? 0 : (range?.offsetBytes ?? 0) + offset;
    if (
      !pooled ||
      this.boundIb !== buffer ||
      this.boundIbOffset !== 0 ||
      this.boundIbUint32 !== isUint32
    ) {
      pass.setIndexBuffer(buffer, isUint32 ? 'uint32' : 'uint16', bindOffset);
      this.boundIb = buffer;
      this.boundIbOffset = bindOffset;
      this.boundIbUint32 = isUint32;
    }
    this.indexBase = pooled ? (range?.offsetBytes ?? 0) / (isUint32 ? 4 : 2) : 0;
  }

  private ensureMultiViewEncoder(): Result<RhiCommandEncoder, KernelError> {
    if (this.multiViewEncoder !== undefined) return ok(this.multiViewEncoder);
    if (this.batchEncoder !== undefined) {
      this.multiViewEncoder = this.batchEncoder;
      this.batchEncoder = undefined;
      this.batchUniformOffset = 0;
      return ok(this.multiViewEncoder);
    }
    const encRes = this.device.createCommandEncoder({ label: 'render-frame' });
    if (!encRes.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'command encoder',
        encRes.error.hint,
      );
    }
    this.multiViewEncoder = encRes.value;
    return ok(encRes.value);
  }

  private ensureBatchEncoder(): Result<RhiCommandEncoder, KernelError> {
    if (this.multiViewBatchActive) return this.ensureMultiViewEncoder();
    if (this.batchEncoder !== undefined) return ok(this.batchEncoder);
    const encRes = this.device.createCommandEncoder({ label: 'kernel.direct-batch' });
    if (!encRes.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'batch command encoder',
        encRes.error.hint,
      );
    }
    this.batchEncoder = encRes.value;
    return ok(encRes.value);
  }

  private ensureBatchUniformSlice(
    bytes: Uint8Array,
  ): Result<
    { readonly buffer: Buffer; readonly offset: number; readonly size: number },
    KernelError
  > {
    const aligned = (bytes.byteLength + 255) & ~255;
    if (
      this.batchUniformBuf === undefined ||
      this.batchUniformOffset + aligned > this.batchUniformCapacity
    ) {
      if (this.batchEncoder !== undefined) {
        const flushRes = this.flushDeferredCommands();
        if (!flushRes.ok) return flushRes;
      }
      if (this.batchUniformBuf === undefined || aligned > this.batchUniformCapacity) {
        if (this.batchUniformBuf !== undefined) {
          this.device.destroyBuffer(this.batchUniformBuf);
        }
        const cap = Math.max(65_536, this.batchUniformCapacity * 2, aligned * 2);
        const bufRes = this.device.createBuffer({
          label: 'kernel.direct-batch-uniforms',
          size: cap,
          usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
        });
        if (!bufRes.ok) {
          return kernelErr(
            'kernel-backend-runtime-error',
            'RhiPhysicalExecutor',
            'batch uniform ring',
            bufRes.error.hint,
          );
        }
        this.batchUniformBuf = bufRes.value;
        this.batchUniformCapacity = cap;
      }
    }
    const offset = this.batchUniformOffset;
    this.batchUniformOffset += aligned;
    const w = this.device.queue.writeBuffer(this.batchUniformBuf, offset, alignBufferBytes4(bytes));
    if (!w.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'batch uniform write',
        w.error.hint,
      );
    }
    return ok({ buffer: this.batchUniformBuf, offset, size: bytes.byteLength });
  }

  private getOrCreateDirectPipeline(shaderId: number): RenderPipeline | undefined {
    const shader = this.shaders.get(shaderId);
    if (shader === undefined) return undefined;
    if (shader.directPipeline !== undefined) return shader.directPipeline;
    const explicit =
      this.device.caps.backendKind === 'wgpu-webgl2'
        ? this.getOrCreateExplicitGroup0Layout(`direct:${shaderId}`, shader.desc.code, false)
        : undefined;
    const res = this.device.createRenderPipeline(
      buildRhiRenderPipelineDesc(
        shader,
        shaderId,
        0,
        0,
        explicit !== undefined ? explicit.pipelineLayout : this.resolvePipelineLayout('auto'),
        1,
      ),
    );
    if (!res.ok) return undefined;
    if (explicit !== undefined) {
      this.explicitPsoBgl0.set(res.value as unknown as object, explicit.bgl0);
    }
    shader.directPipeline = res.value;
    return res.value;
  }

  private resolveDirectTexView(
    texId: number,
    depthAspect: boolean,
    cubeView: boolean,
  ): TextureView | undefined {
    if (cubeView) {
      return this.resolveEnvCubeTextureView(texId);
    }
    const rec = this.textures.get(texId) ?? this.dynamicTextures.get(texId);
    if (rec === undefined) return undefined;
    if (!depthAspect) return rec.view;
    if (rec.depthView !== undefined) return rec.depthView;
    const viewRes = this.device.createTextureView(rec.texture, { aspect: 'depth-only' });
    if (!viewRes.ok) return rec.view;
    rec.depthView = viewRes.value;
    return viewRes.value;
  }

  private fillDirectCustomKey(
    pso: object,
    desc: KernelDirectCustomDrawDesc,
    uniformSlice:
      | { readonly buffer: Buffer; readonly offset: number; readonly size: number }
      | undefined,
  ): number {
    const key = this.bgKeyScratch;
    const cache = this.frameBgCache;
    key[0] = cache.idOf(pso);
    key[1] = 0;
    let k = 2;
    if (uniformSlice !== undefined && desc.uniformSlot !== undefined) {
      key[k++] = (BINDING_KIND_UNIFORM_SLICE << 16) | desc.uniformSlot;
      key[k++] = cache.idOf(uniformSlice.buffer as unknown as object);
      key[k++] = uniformSlice.offset;
      key[k++] = uniformSlice.size;
    }
    for (let i = 0; i < desc.textures.length; i++) {
      if (k + 4 > key.length) return -1;
      const t = desc.textures[i] as KernelDirectCustomDrawDesc['textures'][number];
      const view = this.resolveDirectTexView(
        t.textureId,
        t.depthAspect === true,
        t.cubeView === true,
      );
      if (view !== undefined) {
        key[k++] = (BINDING_KIND_TEXTURE << 16) | t.slot;
        key[k++] = cache.idOf(view as unknown as object);
      }
      if (t.samplerSlot !== undefined && t.samplerId !== undefined) {
        const smp = this.samplers.get(t.samplerId);
        if (smp !== undefined) {
          key[k++] = (BINDING_KIND_SAMPLER << 16) | t.samplerSlot;
          key[k++] = cache.idOf(smp as unknown as object);
        }
      }
    }
    return k;
  }

  private buildDirectCustomBindGroup(
    pso: RenderPipeline,
    desc: KernelDirectCustomDrawDesc,
    uniformSlice:
      | { readonly buffer: Buffer; readonly offset: number; readonly size: number }
      | undefined,
  ): BindGroup | undefined {
    const layout = this.resolvePipelineGroupLayout(pso, 0);
    if (layout === undefined) return undefined;
    const cache = this.frameBgCache;
    const k = this.fillDirectCustomKey(pso as unknown as object, desc, uniformSlice);
    if (k === 2) return undefined;
    if (k > 2) {
      const hit = cache.lookupFlat(this.bgKeyScratch, k);
      if (hit !== undefined) return hit;
    }
    const entries: BindGroupEntry[] = [];
    if (uniformSlice !== undefined && desc.uniformSlot !== undefined) {
      entries.push({
        binding: desc.uniformSlot,
        resource: {
          kind: 'buffer',
          value: {
            buffer: uniformSlice.buffer,
            offset: uniformSlice.offset,
            size: uniformSlice.size,
          },
        },
      });
    }
    for (let i = 0; i < desc.textures.length; i++) {
      const t = desc.textures[i] as KernelDirectCustomDrawDesc['textures'][number];
      const view = this.resolveDirectTexView(
        t.textureId,
        t.depthAspect === true,
        t.cubeView === true,
      );
      if (view !== undefined) {
        entries.push({ binding: t.slot, resource: { kind: 'textureView', value: view } });
      }
      if (t.samplerSlot !== undefined && t.samplerId !== undefined) {
        const smp = this.samplers.get(t.samplerId);
        if (smp !== undefined) {
          entries.push({ binding: t.samplerSlot, resource: { kind: 'sampler', value: smp } });
        }
      }
    }
    if (entries.length === 0) return undefined;
    const bgRes = this.device.createBindGroup({ layout, entries });
    if (!bgRes.ok) return undefined;
    if (k > 2) cache.storeFlat(this.bgKeyScratch, k, bgRes.value);
    return bgRes.value;
  }

  private drainMultiViewRetiredResources(): void {
    for (const tex of this.multiViewRetiredTextures) this.device.destroyTexture(tex);
    this.multiViewRetiredTextures.length = 0;
    for (const buf of this.multiViewRetiredBuffers) this.device.destroyBuffer(buf);
    this.multiViewRetiredBuffers.length = 0;
    if (this.multiViewSubmitWaiters.length > 0) {
      const waiters = this.multiViewSubmitWaiters.splice(0);
      for (const w of waiters) w();
    }
  }

  beginFrameBatch(): void {
    if (this.multiViewBatchActive) return;
    this.multiViewBatchActive = true;
    this.multiViewUniformCursor = 0;
    this.currentStreamUniformBase = 0;
    this.scene4Bgl?.beginBatch();
  }

  abortFrameBatch(): void {
    if (!this.multiViewBatchActive) return;
    this.multiViewBatchActive = false;
    this.multiViewEncoder = undefined;
    this.multiViewUniformCursor = 0;
    this.currentStreamUniformBase = 0;
    this.batchUniformOffset = 0;
    this.scene4Bgl?.endBatch();
    this.drainMultiViewRetiredResources();
  }

  endFrameBatch(): Result<void, KernelError> {
    if (!this.multiViewBatchActive) return ok(undefined);
    const encoder = this.multiViewEncoder;
    this.multiViewBatchActive = false;
    this.multiViewEncoder = undefined;
    this.multiViewUniformCursor = 0;
    this.currentStreamUniformBase = 0;
    this.batchUniformOffset = 0;
    let res: Result<void, KernelError> = ok(undefined);
    if (encoder !== undefined) {
      const finRes = encoder.finish();
      if (!finRes.ok) {
        res = kernelErr(
          'kernel-backend-runtime-error',
          'RhiPhysicalExecutor',
          'encoder.finish',
          finRes.error.hint,
        );
      } else {
        res = this.submitCommandBuffer(finRes.value, 'queue.submit');
      }
    }
    this.scene4Bgl?.endBatch();
    this.drainMultiViewRetiredResources();
    return res;
  }

  /** Flushes any deferred batched direct commands to the GPU queue in a single submit. */
  flushDeferredCommands(): Result<void, KernelError> {
    if (this.multiViewBatchActive) return ok(undefined);
    const encoder = this.batchEncoder;
    if (encoder === undefined) return ok(undefined);
    this.batchEncoder = undefined;
    this.batchUniformOffset = 0;
    const finRes = encoder.finish();
    if (!finRes.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'batch encoder.finish',
        finRes.error.hint,
      );
    }
    return this.submitCommandBuffer(finRes.value, 'batch queue.submit');
  }

  private buildDirectColorAttachments(
    targets: readonly number[],
    loadOp: 'clear' | 'load',
    clearColor: readonly [number, number, number, number],
  ): RenderPassColorAttachment[] {
    const out: RenderPassColorAttachment[] = [];
    for (let i = 0; i < targets.length; i++) {
      const view = this.resolveAttachmentView(targets[i] as number, 0, 0);
      if (view !== undefined) {
        out.push({
          view,
          loadOp,
          storeOp: 'store',
          clearValue: {
            r: clearColor[0],
            g: clearColor[1],
            b: clearColor[2],
            a: clearColor[3],
          },
        });
      }
    }
    return out;
  }

  private buildDirectDepthAttachment(
    depthTarget: number | undefined,
    loadOp: 'clear' | 'load',
  ): RenderPassDepthStencilAttachment | undefined {
    if (depthTarget === undefined) return undefined;
    const view = this.resolveAttachmentView(depthTarget, 0, 0);
    if (view === undefined) return undefined;
    return {
      view,
      depthLoadOp: loadOp,
      depthStoreOp: 'store',
      depthClearValue: 1.0,
    };
  }

  /** Records a batched render-target clear pass without FrameRecorder or WASM planning overhead. */
  executeDirectClear(desc: KernelDirectClearDesc): Result<void, KernelError> {
    const colorAttachments = this.buildDirectColorAttachments(
      desc.colorTargets,
      desc.clearColor ? 'clear' : 'load',
      desc.clearValue,
    );
    if (colorAttachments.length === 0) return ok(undefined);
    const depthStencilAttachment = this.buildDirectDepthAttachment(
      desc.depthTarget,
      desc.clearDepth ? 'clear' : 'load',
    );
    const encRes = this.ensureBatchEncoder();
    if (!encRes.ok) return encRes;
    const pass = encRes.value.beginRenderPass({
      label: 'kernel.direct-clear',
      colorAttachments,
      ...(depthStencilAttachment === undefined ? {} : { depthStencilAttachment }),
    });
    pass.end();
    return desc.flush === true ? this.flushDeferredCommands() : ok(undefined);
  }

  /**
   * Records a batched single-draw custom GLSL pass (e.g. EffectComposer FullScreenQuad)
   * directly into the deferred command encoder, skipping FrameRecorder & RenderGraph.
   */
  executeDirectCustomDraw(desc: KernelDirectCustomDrawDesc): Result<void, KernelError> {
    const pso = this.getOrCreateDirectPipeline(desc.shaderId);
    const mesh = this.meshes.get(desc.meshId);
    if (pso === undefined || mesh === undefined) return ok(undefined);
    let uniformSlice:
      | { readonly buffer: Buffer; readonly offset: number; readonly size: number }
      | undefined;
    if (desc.uniformBytes !== undefined && desc.uniformBytes.byteLength > 0) {
      const uRes = this.ensureBatchUniformSlice(desc.uniformBytes);
      if (!uRes.ok) return uRes;
      uniformSlice = uRes.value;
    }
    const colorAttachments = this.buildDirectColorAttachments(
      desc.colorTargets,
      desc.clearColorOp,
      desc.clearColor,
    );
    if (colorAttachments.length === 0) return ok(undefined);
    const depthStencilAttachment = this.buildDirectDepthAttachment(
      desc.depthTarget,
      desc.clearDepthOp ?? 'load',
    );
    const encRes = this.ensureBatchEncoder();
    if (!encRes.ok) return encRes;
    const pass = encRes.value.beginRenderPass({
      label: 'kernel.direct-custom',
      colorAttachments,
      ...(depthStencilAttachment === undefined ? {} : { depthStencilAttachment }),
    });
    if (desc.viewport !== undefined) {
      pass.setViewport(
        desc.viewport[0],
        desc.viewport[1],
        desc.viewport[2],
        desc.viewport[3],
        0,
        1,
      );
    }
    if (desc.scissor !== undefined) {
      pass.setScissorRect(desc.scissor[0], desc.scissor[1], desc.scissor[2], desc.scissor[3]);
    }
    pass.setPipeline(pso);
    const bg = this.buildDirectCustomBindGroup(pso, desc, uniformSlice);
    if (bg !== undefined) pass.setBindGroup(0, bg);
    pass.setVertexBuffer(0, mesh.vb.buffer, mesh.vb.offsetBytes);
    if (desc.indexCount > 0 && mesh.ib !== undefined) {
      pass.setIndexBuffer(
        mesh.ib.buffer,
        desc.isUint32Index ? 'uint32' : 'uint16',
        mesh.ib.offsetBytes,
      );
      pass.drawIndexed(desc.indexCount, 1, desc.firstIndex, desc.baseVertex, 0);
    } else if (desc.vertexCount > 0) {
      pass.draw(desc.vertexCount, 1, desc.firstVertex, 0);
    }
    pass.end();
    if (desc.generateMips === true) {
      for (let i = 0; i < desc.colorTargets.length; i++) {
        this.execGenerateMips(encRes.value, desc.colorTargets[i] as number);
      }
    }
    return desc.flush === true ? this.flushDeferredCommands() : ok(undefined);
  }

  /**
   * Replays one resolved physical command stream (`PHYS_*`) onto `this.device`
   * and submits a single command buffer (coalescing any prior deferred direct passes).
   */
  private acquireStreamEncoder(): Result<RhiCommandEncoder, KernelError> {
    if (this.multiViewBatchActive) return this.ensureMultiViewEncoder();
    if (this.batchEncoder !== undefined) {
      const encoder = this.batchEncoder;
      this.batchEncoder = undefined;
      this.batchUniformOffset = 0;
      return ok(encoder);
    }
    const encRes = this.device.createCommandEncoder({ label: 'render-frame' });
    if (!encRes.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'command encoder',
        encRes.error.hint,
      );
    }
    return ok(encRes.value);
  }

  executePhysicalStream(physCmds: Uint32Array, uniformData: Uint8Array): Result<void, KernelError> {
    const uniformErr = this.uploadFrameUniforms(uniformData);
    if (uniformErr !== undefined) return uniformErr;
    if (this.frameUniformBuffer !== undefined && uniformData.byteLength > 0) {
      this.scene4Bgl?.bindSharedViewUniformBuffer(
        this.frameUniformBuffer,
        this.currentStreamUniformBase,
      );
    } else {
      this.scene4Bgl?.uploadViewUniforms(uniformData);
    }

    this.frameBindingOffsets.clear();
    this.frameExternalMatBgs.clear();
    const encRes = this.acquireStreamEncoder();
    if (!encRes.ok) return encRes;
    const encoder = encRes.value;

    const timingCfg = this.multiViewBatchActive
      ? undefined
      : getRhiReplayHooks(this.device)?.gpuPassTiming;
    const timingState = this.prepareFrameTiming(timingCfg);
    this.activeTimingSlot =
      timingState !== undefined && timingState !== 'exhausted' ? timingState : undefined;
    this.activeRenderPass = undefined;
    this.activeComputePass = undefined;
    try {
      const physLen = physCmds.length;
      let cursor = 0;
      let pass: RhiRenderPassEncoder | undefined;
      while (cursor < physLen) {
        const hdr = physCmds[cursor] as number;
        const opcode = hdr & 0xffff;
        const wordLen = hdr >>> 16;
        if (wordLen === 0 || cursor + wordLen > physLen) {
          return kernelErr(
            'kernel-command-stream-malformed',
            'RhiPhysicalExecutor',
            'valid physical command',
            'word length out of bounds',
          );
        }
        if (pass === undefined || !this.execHotRenderPassOp(pass, opcode, physCmds, cursor)) {
          const cmdErr = this.executeCommand(encoder, opcode, physCmds, cursor);
          if (cmdErr !== undefined) return cmdErr;
          pass = this.activeRenderPass;
        }
        cursor += wordLen;
      }
      if (this.activeTimingSlot !== undefined) {
        this.resolveFrameTimingQueries(encoder, this.activeTimingSlot);
      }
    } finally {
      this.activeTimingSlot = undefined;
      this.activeRenderPass = undefined;
      this.activePassSampleCount = 1;
      this.activePassColorFormats.length = 0;
      this.activePassColorFormatKey = '';
      this.activePassDepthFormat = undefined;
      this.activeComputePass = undefined;
      this.frameExternalMatBgs.clear();
    }

    if (this.multiViewBatchActive) return ok(undefined);
    const finRes = encoder.finish();
    if (!finRes.ok) {
      return kernelErr(
        'kernel-backend-runtime-error',
        'RhiPhysicalExecutor',
        'encoder.finish',
        finRes.error.hint,
      );
    }
    const subRes = this.submitCommandBuffer(finRes.value, 'queue.submit');
    if (!subRes.ok) return subRes;
    if (timingCfg !== undefined && timingState !== undefined) {
      this.deliverFrameTimingHandle(timingCfg, timingState);
    }
    return ok(undefined);
  }

  private buildBindGroupEntries(words: Uint32Array, setId: number): BindGroupEntry[] | undefined {
    if (setId === INVALID_HANDLE) return undefined;
    const start = this.frameBindingOffsets.get(setId);
    if (start === undefined) return undefined;
    const entries: BindGroupEntry[] = [];
    const end = start + ((words[start] as number) >>> 16);
    for (let cursor = start + 3; cursor < end; cursor += 3) {
      const binding = words[cursor] as number;
      const slot = binding & 0xffff;
      const kind = binding >>> 16;
      const handle = words[cursor + 1] as number;
      const offset = words[cursor + 2] as number;
      if (kind === BINDING_KIND_DYNAMIC_TEXTURE) {
        const dyn = this.dynamicTextures.get(handle);
        if (dyn !== undefined)
          entries.push({ binding: slot, resource: { kind: 'textureView', value: dyn.view } });
      } else if (kind === BINDING_KIND_TEXTURE || kind === BINDING_KIND_TEMP_TEXTURE) {
        const view = this.resolveBindingTextureView(handle, offset);
        if (view !== undefined)
          entries.push({ binding: slot, resource: { kind: 'textureView', value: view } });
      } else if (kind === BINDING_KIND_BUFFER) {
        const buf = this.buffers.get(handle);
        if (buf !== undefined)
          entries.push({
            binding: slot,
            resource: { kind: 'buffer', value: { buffer: buf, offset } },
          });
      } else if (kind === BINDING_KIND_UNIFORM_SLICE) {
        if (this.frameUniformBuffer !== undefined) {
          entries.push({
            binding: slot,
            resource: {
              kind: 'buffer',
              value: {
                buffer: this.frameUniformBuffer,
                offset: handle + this.currentStreamUniformBase,
                ...(offset > 0 ? { size: offset } : {}),
              },
            },
          });
        }
      } else if (kind === BINDING_KIND_SAMPLER) {
        const s = this.samplers.get(handle);
        if (s !== undefined)
          entries.push({ binding: slot, resource: { kind: 'sampler', value: s } });
      }
    }
    return entries.length > 0 ? entries : undefined;
  }

  private resolveEnvCubeTextureView(handle: number): TextureView | undefined {
    const tex = this.textures.get(handle);
    if (tex === undefined || tex.arrayLayerCount < 6) return undefined;
    if (tex.cubeView !== undefined) return tex.cubeView;
    const viewRes = this.device.createTextureView(tex.texture, {
      dimension: 'cube',
      baseArrayLayer: 0,
      arrayLayerCount: 6,
      baseMipLevel: 0,
      mipLevelCount: tex.mipLevelCount,
    });
    if (!viewRes.ok) return undefined;
    tex.cubeView = viewRes.value;
    return viewRes.value;
  }

  private resolve3dTextureView(handle: number): TextureView | undefined {
    const tex = this.textures.get(handle);
    return tex?.is3d === true ? tex.view : undefined;
  }

  private resolveArrayTextureView(handle: number): TextureView | undefined {
    const tex = this.textures.get(handle);
    if (tex === undefined || tex.samples > 1) return undefined;
    if (tex.arrayView !== undefined) return tex.arrayView;
    const viewRes = this.device.createTextureView(tex.texture, {
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: tex.arrayLayerCount,
      baseMipLevel: 0,
      mipLevelCount: tex.mipLevelCount,
    });
    if (!viewRes.ok) return undefined;
    tex.arrayView = viewRes.value;
    return viewRes.value;
  }

  private bindScene4BglPassGroups(pass: RhiRenderPassEncoder, words: Uint32Array): void {
    const s4 = this.scene4Bgl;
    if (s4 === undefined) return;
    this.viewOffsetScratch[0] = this.currentViewOffset + s4.currentViewUniformBase;
    pass.setBindGroup(BGL_SLOT_VIEW, s4.viewBindGroup, this.viewOffsetScratch);
    let shadowView: TextureView | undefined;
    let envCubeView: TextureView | undefined;
    let backdropView: TextureView | undefined;
    const start = this.frameBindingOffsets.get(this.currentExtraBindings);
    if (start !== undefined && this.currentExtraBindings !== INVALID_HANDLE) {
      const end = start + ((words[start] as number) >>> 16);
      for (let cursor = start + 3; cursor < end; cursor += 3) {
        const binding = words[cursor] as number;
        const kind = binding >>> 16;
        if (kind !== BINDING_KIND_TEXTURE && kind !== BINDING_KIND_TEMP_TEXTURE) continue;
        const slot = binding & 0xffff;
        const handle = words[cursor + 1] as number;
        if (slot === 0)
          shadowView = this.resolveBindingTextureView(handle, words[cursor + 2] as number);
        else if (slot === 1) envCubeView = this.resolveEnvCubeTextureView(handle);
        else if (slot === 2)
          backdropView = this.resolveBindingTextureView(handle, words[cursor + 2] as number);
      }
    }
    const sceneBg = s4.createMeshSceneBindGroup(shadowView, envCubeView, backdropView);
    if (sceneBg !== undefined) pass.setBindGroup(BGL_SLOT_MESH_SCENE, sceneBg);
    pass.setBindGroup(BGL_SLOT_INSTANCES, s4.instancesBindGroup);
    this.boundScene4BglGroups = true;
  }

  private getOrCreateCustomMaterialBindGroup(
    s4: RhiScene4BglState,
    matId: number,
    mat: RhiMaterialRecord,
    customLayout: NonNullable<KernelShaderProgramDesc['customMaterialLayout']>,
  ): BindGroup | undefined {
    const d = mat.desc;
    const hasExternal = customLayout.some((e) => e.kind === 'texture-external');
    if (hasExternal) {
      const frameCached = this.frameExternalMatBgs.get(matId);
      if (frameCached !== undefined) return frameCached;
    } else if (mat.customBindGroup !== undefined) {
      return mat.customBindGroup;
    }
    const bg = s4.createCustomMaterialBindGroup(
      customLayout,
      {
        buffer: mat.uniform.buffer,
        offset: mat.uniform.offsetBytes,
        size: mat.uniform.capacityBytes,
      },
      d.customBindings,
      {
        resolveTexture: (texId) => this.textures.get(texId)?.view,
        resolve3dTexture: (texId) => this.resolve3dTextureView(texId),
        resolveCubeTexture: (texId) => this.resolveEnvCubeTextureView(texId),
        resolveArrayTexture: (texId) => this.resolveArrayTextureView(texId),
        resolveSampler: (smpId) => this.samplers.get(smpId),
        resolveBuffer: (bufId) => this.buffers.get(bufId),
      },
    );
    if (bg !== undefined) {
      if (hasExternal) {
        this.frameExternalMatBgs.set(matId, bg);
      } else {
        mat.customBindGroup = bg;
        const slot = matId & HANDLE_SLOT_MASK;
        if (slot < MAX_DENSE_HANDLE_SLOT) {
          this.customMatBgBySlot[slot] = bg;
          this.customMatIdBySlot[slot] = matId;
        }
      }
    }
    return bg;
  }

  private getOrCreateMaterialBindGroup(
    matId: number,
    useCustomLayout: boolean,
  ): BindGroup | undefined {
    const s4 = this.scene4Bgl;
    const mat = this.materials.get(matId);
    if (s4 === undefined || mat === undefined) return undefined;
    const d = mat.desc;
    const customLayout = useCustomLayout
      ? this.shaders.get(d.shaderProgramId)?.desc.customMaterialLayout
      : undefined;
    if (customLayout !== undefined) {
      return this.getOrCreateCustomMaterialBindGroup(s4, matId, mat, customLayout);
    }
    if (mat.bindGroup !== undefined) return mat.bindGroup;
    const range = mat.uniform;
    const key = `${range.page?.id ?? -matId}|${range.capacityBytes}|${d.baseColorTextureId}|${d.normalTextureId}|${d.metallicRoughnessTextureId}|${d.emissiveTextureId}|${d.occlusionTextureId}|${d.samplerId}`;
    const shared = this.sharedMaterialBgs.get(key);
    if (shared !== undefined) {
      this.rememberStandardMaterialGroup(matId, mat, shared);
      return shared;
    }
    const bg = s4.createMaterialBindGroup({
      uniformBuffer: range.buffer,
      uniformSize: range.capacityBytes,
      baseColor:
        d.baseColorTextureId === undefined
          ? undefined
          : this.textures.get(d.baseColorTextureId)?.view,
      normal:
        d.normalTextureId === undefined ? undefined : this.textures.get(d.normalTextureId)?.view,
      metallicRoughness:
        d.metallicRoughnessTextureId === undefined
          ? undefined
          : this.textures.get(d.metallicRoughnessTextureId)?.view,
      emissive:
        d.emissiveTextureId === undefined
          ? undefined
          : this.textures.get(d.emissiveTextureId)?.view,
      occlusion:
        d.occlusionTextureId === undefined
          ? undefined
          : this.textures.get(d.occlusionTextureId)?.view,
      sampler: d.samplerId === undefined ? undefined : this.samplers.get(d.samplerId),
    });
    if (bg !== undefined) {
      // A dedicated block is released with its material, so only pooled groups are shared.
      if (range.page !== undefined) this.sharedMaterialBgs.set(key, bg);
      this.rememberStandardMaterialGroup(matId, mat, bg);
    }
    return bg;
  }

  private rememberStandardMaterialGroup(
    matId: number,
    mat: RhiMaterialRecord,
    bg: BindGroup,
  ): void {
    mat.bindGroup = bg;
    const slot = matId & HANDLE_SLOT_MASK;
    if (slot < MAX_DENSE_HANDLE_SLOT) {
      this.matBgBySlot[slot] = bg;
      this.matOffsetBySlot[slot] = mat.uniform.offsetBytes;
      this.matIdBySlot[slot] = matId;
    }
  }

  private execRenderBindGroup(
    pass: RhiRenderPassEncoder,
    physCmds: Uint32Array,
    cursor: number,
  ): void {
    const slot = physCmds[cursor + 1] as number;
    const setId = physCmds[cursor + 2] as number;
    const dynCount = physCmds[cursor + 3] as number;
    const lightFunctionGroup = this.sceneLightFunctionFrameGroups.get(setId);
    if (lightFunctionGroup !== undefined) {
      this.sceneLightFunctionOffsets.length = dynCount;
      for (let index = 0; index < dynCount; index++) {
        this.sceneLightFunctionOffsets[index] = physCmds[cursor + 4 + index] ?? 0;
      }
      pass.setBindGroup(slot, lightFunctionGroup, this.sceneLightFunctionOffsets);
      return;
    }
    if (
      slot === BGL_SLOT_VIEW &&
      (dynCount > 0 || this.activeRenderPipeline === undefined || this.activePsoIs4Bgl)
    ) {
      this.currentExtraBindings = setId;
      this.currentViewOffset = dynCount > 0 ? (physCmds[cursor + 4] as number) : 0;
      this.boundScene4BglGroups = false;
      if (this.activePsoIs4Bgl) {
        this.bindScene4BglPassGroups(pass, physCmds);
      }
      return;
    }
    if (slot === BGL_SLOT_MATERIAL && this.activePsoIs4Bgl) {
      this.bindHotMaterialGroup(pass, setId);
      return;
    }
    if (this.activeRenderPipeline !== undefined && setId !== INVALID_HANDLE) {
      this.bindFrameSet(pass, this.activeRenderPipeline, physCmds, setId, slot);
    }
  }

  private fillFrameSetKey(
    pso: object,
    groupIndex: number,
    words: Uint32Array,
    start: number,
  ): number {
    const key = this.bgKeyScratch;
    const cache = this.frameBgCache;
    key[0] = cache.idOf(pso);
    key[1] = groupIndex;
    let k = 2;
    const end = start + ((words[start] as number) >>> 16);
    for (let cursor = start + 3; cursor < end; cursor += 3) {
      if (k + 4 > key.length) return -1;
      const binding = words[cursor] as number;
      const kind = binding >>> 16;
      const handle = words[cursor + 1] as number;
      const offset = words[cursor + 2] as number;
      if (kind === BINDING_KIND_UNIFORM_SLICE) {
        const buf = this.frameUniformBuffer;
        if (buf === undefined) continue;
        key[k++] = binding;
        key[k++] = cache.idOf(buf as unknown as object);
        key[k++] = handle + this.currentStreamUniformBase;
        key[k++] = offset > 0 ? offset : -1;
      } else if (kind === BINDING_KIND_TEXTURE || kind === BINDING_KIND_TEMP_TEXTURE) {
        const view = this.resolveBindingTextureView(handle, offset);
        if (view === undefined) continue;
        key[k++] = binding;
        key[k++] = cache.idOf(view as unknown as object);
      } else if (kind === BINDING_KIND_SAMPLER) {
        const s = this.samplers.get(handle);
        if (s === undefined) continue;
        key[k++] = binding;
        key[k++] = cache.idOf(s as unknown as object);
      } else if (kind === BINDING_KIND_DYNAMIC_TEXTURE) {
        const dyn = this.dynamicTextures.get(handle);
        if (dyn === undefined) continue;
        key[k++] = binding;
        key[k++] = cache.idOf(dyn.view as unknown as object);
      } else if (kind === BINDING_KIND_BUFFER) {
        const buf = this.buffers.get(handle);
        if (buf === undefined) continue;
        key[k++] = binding;
        key[k++] = cache.idOf(buf as unknown as object);
        key[k++] = offset;
        key[k++] = -1;
      }
    }
    return k;
  }

  private bindFrameSet(
    pass: RhiRenderPassEncoder | RhiComputePassEncoder,
    pso: RenderPipeline | ComputePipeline,
    words: Uint32Array,
    setId: number,
    groupIndex = 0,
  ): void {
    if (setId === INVALID_HANDLE) return;
    const layout = this.resolvePipelineGroupLayout(pso, groupIndex);
    if (layout === undefined) return;
    const start = this.frameBindingOffsets.get(setId);
    if (start === undefined) return;
    const kLen = this.fillFrameSetKey(pso as unknown as object, groupIndex, words, start);
    if (kLen === 2) return;
    if (kLen > 2) {
      const hit = this.frameBgCache.lookupFlat(this.bgKeyScratch, kLen);
      if (hit !== undefined) {
        pass.setBindGroup(groupIndex, hit);
        return;
      }
    }
    const entries = this.buildBindGroupEntries(words, setId);
    if (entries === undefined) return;
    const bgRes = this.device.createBindGroup({ layout, entries });
    if (!bgRes.ok) return;
    if (kLen > 2) {
      this.frameBgCache.storeFlat(this.bgKeyScratch, kLen, bgRes.value);
    }
    pass.setBindGroup(groupIndex, bgRes.value);
  }

  dispose(): void {
    for (const m of this.meshes.values()) {
      if (m.vb.page === undefined) this.device.destroyBuffer(m.vb.buffer);
      if (m.ib !== undefined && m.ib.page === undefined) this.device.destroyBuffer(m.ib.buffer);
    }
    this.vertexPool.dispose();
    this.indexPool.dispose();
    for (const t of this.textures.values()) {
      if (t.borrowed !== true) this.device.destroyTexture(t.texture);
    }
    for (const t of this.dynamicTextures.values()) this.device.destroyTexture(t.texture);
    for (const b of this.buffers.values()) this.device.destroyBuffer(b);
    for (const m of this.materials.values()) {
      if (m.uniform.page === undefined) this.device.destroyBuffer(m.uniform.buffer);
    }
    this.uniformPool.dispose();
    this.sharedMaterialBgs.clear();
    this.matOffsetBySlot.length = 0;
    for (const p of this.poolTextures.values()) this.device.destroyTexture(p.texture);
    for (const rb of this.pendingReadbacks.values()) this.device.destroyBuffer(rb.staging);
    if (this.frameUniformBuffer !== undefined) {
      this.device.destroyBuffer(this.frameUniformBuffer);
      this.frameUniformBuffer = undefined;
    }
    if (this.batchUniformBuf !== undefined) {
      this.device.destroyBuffer(this.batchUniformBuf);
      this.batchUniformBuf = undefined;
    }
    this.batchEncoder = undefined;
    this.batchUniformCapacity = 0;
    this.batchUniformOffset = 0;
    this.disposeTimingPool();
    this.scene4Bgl?.dispose();
    this.pendingReadbacks.clear();
    this.mipgenPipelines.clear();
    this.mipgenShader = undefined;
    this.mipgenSampler = undefined;
    this.meshes.clear();
    this.meshBySlot.length = 0;
    this.meshIdBySlot.length = 0;
    this.textures.clear();
    this.dynamicTextures.clear();
    this.buffers.clear();
    this.samplers.clear();
    this.shaders.clear();
    this.shadersByLow24.clear();
    this.materials.clear();
    this.matBgBySlot.length = 0;
    this.matIdBySlot.length = 0;
    this.customMatBgBySlot.length = 0;
    this.customMatIdBySlot.length = 0;
    this.poolTextures.clear();
    this.psoByKey.clear();
    this.psoBySlot.clear();
    this.psoBySlotArr.length = 0;
    this.psoBySlotMsaa.clear();
    this.frameBgCache.clear();
    this.frameBindingOffsets.clear();
    this.frameExternalMatBgs.clear();
    this.externalSurfaces.clear();
    this.externalPipelines.clear();
    this.explicitShaderLayouts.clear();
    this.activeRenderPipeline = undefined;
  }
}
