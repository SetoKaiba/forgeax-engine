// Rust WASM RenderKernel backed by pure-compute `forgeax-render-kernel-wasm` + linear RHI replay.
// Zero-copy linear memory sharing for SceneDelta, CullParams, FrameCommandStream, and resolved PHYS_* stream.

import type { RhiCaps, RhiDevice, Texture, TextureView } from '@forgeax/engine-rhi';
import { decodeBase64 } from '@forgeax/engine-types';
import initWasm, * as wasmExports from '../wasm/forgeax_render_kernel_wasm.js';
import { bitsToF32, FrameRecorder } from './command-stream.js';
import {
  CULL_FLAG_COMPUTE_VISIBLE_BOUNDS,
  CULL_FLAG_CULL_LIGHTS,
  type FrameSubmitReceipt,
  type KernelAssetApi,
  type KernelBufferDesc,
  type KernelCreateShaderModuleImmediate,
  type KernelCullParams,
  type KernelCullSummary,
  type KernelMaterialDesc,
  type KernelMeshDesc,
  type KernelSamplerDesc,
  type KernelShaderProgramDesc,
  type KernelSubmeshDesc,
  type KernelTextureDesc,
  type KernelVisibleLightSummary,
  type RenderKernel,
} from './contract.js';
import type { DynamicTextureDesc, DynamicTextureUploadSource } from './dynamic-texture.js';
import { type KernelError, kernelErr, ok, parseKernelErrorCode, type Result } from './errors.js';
import type {
  BufferId,
  CullId,
  DynamicTextureId,
  LightId,
  MaterialId,
  MeshId,
  PipelineId,
  RenderObjectId,
  SamplerId,
  ShaderProgramId,
  SurfaceId,
  TextureId,
} from './handles.js';
import { RhiPhysicalExecutor } from './rhi-replay.js';
import { SceneDeltaWriter } from './scene-delta.js';

function packKernelSubmeshes(submeshes: readonly KernelSubmeshDesc[]): Uint32Array {
  const packed = new Uint32Array(submeshes.length * 5);
  for (let i = 0; i < submeshes.length; i++) {
    const s = submeshes[i];
    if (s === undefined) continue;
    packed[i * 5] = (s.firstIndex ?? 0) >>> 0;
    packed[i * 5 + 1] = (s.indexCount ?? 0) >>> 0;
    packed[i * 5 + 2] = (s.baseVertex ?? 0) | 0;
    packed[i * 5 + 3] = (s.firstVertex ?? 0) >>> 0;
    packed[i * 5 + 4] = (s.vertexCount ?? 0) >>> 0;
  }
  return packed;
}

export interface WasmKernelModule {
  default: (
    moduleOrPath?:
      | { module_or_path?: BufferSource | WebAssembly.Module | RequestInfo | URL }
      | BufferSource
      | WebAssembly.Module
      | RequestInfo
      | URL,
  ) => Promise<unknown>;
  WasmRenderKernel: new () => RawWasmKernel;
  WasmHotPathAccel: new (initialCapacity: number) => RawWasmHotPathAccel;
  wasm_memory: () => WebAssembly.Memory;
}

export type RawWasmKernel = Omit<wasmExports.WasmRenderKernel, typeof Symbol.dispose>;
export type RawWasmHotPathAccel = Omit<wasmExports.WasmHotPathAccel, typeof Symbol.dispose>;

let cachedWasmModule: WasmKernelModule | undefined;
let cachedWasmPromise: Promise<Result<WasmKernelModule, KernelError>> | undefined;

interface NodeProcessLike {
  readonly versions?: { readonly node?: string };
}
interface NodeFsLike {
  readFile(path: URL): Promise<Uint8Array<ArrayBuffer>>;
}

function decodeDataUrlBytes(url: URL): Uint8Array<ArrayBuffer> {
  const comma = url.href.indexOf(',');
  if (comma < 0) throw new Error('render-kernel wasm data URL is malformed');
  const payload = decodeURIComponent(url.href.slice(comma + 1));
  return url.href.slice(0, comma).toLowerCase().endsWith(';base64')
    ? decodeBase64(payload)
    : new TextEncoder().encode(payload);
}

/** Loads and initializes the lightweight pure-compute Rust WASM module (Node + Browser + Worker safe). */
export async function loadRenderKernelWasm(
  wasmBytes?: BufferSource,
): Promise<Result<WasmKernelModule, KernelError>> {
  if (cachedWasmModule !== undefined) return ok(cachedWasmModule);
  if (cachedWasmPromise !== undefined) return cachedWasmPromise;

  cachedWasmPromise = (async (): Promise<Result<WasmKernelModule, KernelError>> => {
    try {
      const mod: WasmKernelModule = {
        default: initWasm as unknown as WasmKernelModule['default'],
        WasmRenderKernel:
          wasmExports.WasmRenderKernel as unknown as WasmKernelModule['WasmRenderKernel'],
        WasmHotPathAccel:
          wasmExports.WasmHotPathAccel as unknown as WasmKernelModule['WasmHotPathAccel'],
        wasm_memory: wasmExports.wasm_memory as unknown as WasmKernelModule['wasm_memory'],
      };
      let input: BufferSource | URL | undefined = wasmBytes;
      if (input === undefined) {
        // Use a static string literal in `new URL(...)` so Vite's `asset-import-meta-url`
        // plugin bundles `forgeax_render_kernel_wasm_bg.wasm` into consumer app `dist/assets/`.
        const wasmUrl = import.meta.url.endsWith('/src/wasm-kernel.ts')
          ? new URL('../dist/forgeax_render_kernel_wasm_bg.wasm', import.meta.url)
          : new URL('./forgeax_render_kernel_wasm_bg.wasm', import.meta.url);
        const proc = (globalThis as unknown as { process?: NodeProcessLike }).process;
        if (wasmUrl.protocol === 'data:') {
          input = decodeDataUrlBytes(wasmUrl);
        } else if (typeof proc?.versions?.node === 'string') {
          const fsModuleId = 'node:fs/promises';
          const fs = (await import(/* @vite-ignore */ fsModuleId)) as unknown as NodeFsLike;
          // Keep Node fallback paths dynamic so Vite/DevKit static `new URL('...', import.meta.url)`
          // scanners do not resolve dev-only `../wasm/` paths absent from built `dist/` artifacts.
          const candidateRels = [
            './forgeax_render_kernel_wasm_bg.wasm',
            '../dist/forgeax_render_kernel_wasm_bg.wasm',
            '../wasm/forgeax_render_kernel_wasm_bg.wasm',
          ];
          const candidateUrls: URL[] = [
            wasmUrl,
            ...candidateRels.map((rel) => new URL(rel, import.meta.url)),
          ];
          let lastError: unknown;
          for (const candidate of candidateUrls) {
            if (candidate.protocol !== 'file:') continue;
            try {
              input = await fs.readFile(candidate);
              break;
            } catch (error) {
              lastError = error;
            }
          }
          if (input === undefined)
            throw lastError ?? new Error(`cannot read WASM at ${wasmUrl.href}`);
        } else if (
          wasmUrl.protocol === 'http:' ||
          wasmUrl.protocol === 'https:' ||
          wasmUrl.protocol === 'forgeax-resource:' ||
          wasmUrl.protocol === 'blob:'
        ) {
          input = wasmUrl;
        } else {
          // Unsupported non-fetchable URL schemes (`file:` outside Node, etc.)
          // decline cleanly without issuing an invalid resource fetch.
          cachedWasmPromise = undefined;
          return kernelErr(
            'kernel-capability-unsupported',
            'loadRenderKernelWasm',
            'http/https/data/blob/forgeax-resource URL or explicit wasmBytes',
            `unsupported protocol ${wasmUrl.protocol}`,
          );
        }
      }
      await mod.default({ module_or_path: input });
      cachedWasmModule = mod;
      return ok(mod);
    } catch (cause) {
      cachedWasmPromise = undefined;
      return kernelErr(
        'kernel-backend-runtime-error',
        'loadRenderKernelWasm',
        'initialized forgeax_render_kernel_wasm',
        cause instanceof Error ? cause.message : String(cause),
      );
    }
  })();
  return cachedWasmPromise;
}

export function wrapWasmCall<T>(
  owner: string,
  fn: () => T,
  handle?: number,
): Result<T, KernelError> {
  try {
    return ok(fn());
  } catch (cause) {
    return kernelErr(
      parseKernelErrorCode(cause),
      owner,
      'valid kernel operation',
      typeof cause === 'string' ? cause : cause instanceof Error ? cause.message : String(cause),
      handle,
    );
  }
}

type FrameAbi = Pick<
  RawWasmKernel,
  | 'ensure_delta_buffer'
  | 'delta_buffer_capacity'
  | 'begin_frame'
  | 'ensure_cmd_buffer'
  | 'cmd_buffer_capacity'
  | 'cull_vp_ptr'
  | 'cull'
  | 'cull_summary_ptr'
  | 'cull_lights_ptr'
>;

/** Linear-memory staging and cull-result layout shared by both WASM executors. */
export abstract class WasmFrameStaging<Raw extends FrameAbi> {
  protected abstract readonly raw: Raw;
  protected abstract mem(): ArrayBuffer;
  private readonly deltaWriter = new SceneDeltaWriter(64 * 1024);
  private readonly recorder = new FrameRecorder();
  protected activeFrameId: number | undefined;
  protected disposed = false;

  beginSceneDelta(minBytes = 64 * 1024): SceneDeltaWriter {
    const ptr = this.raw.ensure_delta_buffer(minBytes);
    const cap = this.raw.delta_buffer_capacity();
    this.deltaWriter.bindExternal(new Uint8Array(this.mem(), ptr, cap), (needed) => {
      const nextPtr = this.raw.ensure_delta_buffer(needed);
      const nextCap = this.raw.delta_buffer_capacity();
      return new Uint8Array(this.mem(), nextPtr, nextCap);
    });
    return this.deltaWriter;
  }

  protected beginWasmFrame(
    owner: string,
    operation: string,
    frameId: number,
    surfaceWidth: number,
    surfaceHeight: number,
  ): Result<FrameRecorder, KernelError> {
    if (this.disposed) return kernelErr('kernel-disposed', owner, 'live kernel', 'disposed');
    const res = wrapWasmCall(operation, () =>
      this.raw.begin_frame(frameId, surfaceWidth, surfaceHeight),
    );
    if (!res.ok) return res;
    this.activeFrameId = frameId;
    const ptr = this.raw.ensure_cmd_buffer(8192);
    const cap = this.raw.cmd_buffer_capacity();
    this.recorder.bindExternalCmds(new Uint32Array(this.mem(), ptr, cap), (needed) => {
      const nextPtr = this.raw.ensure_cmd_buffer(needed);
      const nextCap = this.raw.cmd_buffer_capacity();
      return new Uint32Array(this.mem(), nextPtr, nextCap);
    });
    this.recorder.reset();
    return ok(this.recorder);
  }

  protected cullWasm(
    params: KernelCullParams,
    operation: string,
    reuseLights?: KernelVisibleLightSummary[],
  ): Result<KernelCullSummary, KernelError> {
    if (this.disposed) {
      return kernelErr('kernel-disposed', operation, 'live kernel', 'disposed');
    }
    const vpPtr = this.raw.cull_vp_ptr();
    new Float32Array(this.mem(), vpPtr, 16).set(params.viewProj.subarray(0, 16));
    const layerMask = (params.layerMask ?? 0xffff_ffff) >>> 0;
    const flags = (params.flags ?? CULL_FLAG_CULL_LIGHTS | CULL_FLAG_COMPUTE_VISIBLE_BOUNDS) >>> 0;
    const res = wrapWasmCall(operation, () =>
      this.raw.cull(
        params.cameraPos[0],
        params.cameraPos[1],
        params.cameraPos[2],
        layerMask,
        flags,
        params.lodBias ?? 0,
      ),
    );
    if (!res.ok) return res;

    const sumPtr = this.raw.cull_summary_ptr();
    const sum = new Uint32Array(this.mem(), sumPtr, 14);
    const lightCount = sum[12] as number;
    const visibleLights = reuseLights ?? [];
    if (reuseLights !== undefined) reuseLights.length = 0;
    if (lightCount > 0) {
      const lPtr = this.raw.cull_lights_ptr();
      const lWords = new Uint32Array(this.mem(), lPtr, lightCount * 3);
      for (let i = 0; i < lightCount; i++) {
        const b = i * 3;
        const meta = lWords[b + 1] as number;
        visibleLights.push({
          lightId: lWords[b] as number as LightId,
          kind: (meta & 0xff) as 0 | 1 | 2,
          castShadow: ((meta >>> 8) & 1) !== 0,
          cascadeCount: (meta >>> 16) & 0xff,
          screenCoverage: bitsToF32(lWords[b + 2] as number),
        });
      }
    }

    return ok({
      cullId: sum[0] as number as CullId,
      candidateCount: sum[1] as number,
      visibleOpaqueCount: sum[2] as number,
      visibleMaskedCount: sum[3] as number,
      visibleTransparentCount: sum[4] as number,
      visibleShadowCasterCount: sum[5] as number,
      visibleBoundsMin: [
        bitsToF32(sum[6] as number),
        bitsToF32(sum[7] as number),
        bitsToF32(sum[8] as number),
      ],
      visibleBoundsMax: [
        bitsToF32(sum[9] as number),
        bitsToF32(sum[10] as number),
        bitsToF32(sum[11] as number),
      ],
      visibleLights,
    });
  }
}

export class WasmRenderKernel extends WasmFrameStaging<RawWasmKernel> implements RenderKernel {
  readonly backendKind = 'rust-wasm-rhi' as const;
  readonly mode = 'wasm' as const;
  readonly supportsSceneAccel = false;
  readonly caps: Readonly<RhiCaps>;
  readonly device: RhiDevice;
  readonly assets: KernelAssetApi;

  private readonly mod: WasmKernelModule;
  protected readonly raw: RawWasmKernel;
  private readonly executor: RhiPhysicalExecutor;
  private lastRevision = 0;
  private sceneObjectsGpuInitialized = false;

  constructor(
    device: RhiDevice,
    mod: WasmKernelModule,
    createShaderModuleImmediate?: KernelCreateShaderModuleImmediate,
  ) {
    super();
    this.device = device;
    this.caps = device.caps;
    this.mod = mod;
    this.raw = new mod.WasmRenderKernel();
    this.executor = new RhiPhysicalExecutor(device, createShaderModuleImmediate);
    this.assets = this.createAssetApi();
  }

  get supportsScene4Bgl(): boolean {
    return this.executor.supportsScene4Bgl;
  }

  get supportsCompute(): boolean {
    return this.executor.supportsCompute;
  }

  get supportsShaderF16(): boolean {
    return this.executor.supportsShaderF16;
  }

  protected mem(): ArrayBuffer {
    return this.mod.wasm_memory().buffer;
  }

  private createAssetApi(): KernelAssetApi {
    const disposedErr = () =>
      kernelErr('kernel-disposed', 'WasmRenderKernel', 'live kernel', 'disposed');
    const sceneLightFunctions = this.executor.createSceneLightFunctions();
    return {
      ...(sceneLightFunctions === undefined ? {} : { sceneLightFunctions }),
      createMesh: (desc: KernelMeshDesc, vertexBytes: Uint8Array, indexBytes?: Uint8Array) => {
        if (this.disposed) return disposedErr();
        const idRes = wrapWasmCall('WasmRenderKernel.createMesh', () =>
          this.raw.register_mesh(
            desc.vertexLayoutId,
            desc.indexCount,
            desc.vertexCount,
            desc.isUint32Index === true,
            desc.topology ?? 0,
          ),
        );
        if (!idRes.ok) return idRes;
        if (desc.submeshes !== undefined && desc.submeshes.length > 0) {
          this.raw.set_mesh_submeshes(idRes.value, packKernelSubmeshes(desc.submeshes));
        }
        const r = this.executor.createMesh(idRes.value, desc, vertexBytes, indexBytes);
        if (!r.ok) {
          this.raw.destroy_mesh(idRes.value);
          return r;
        }
        return ok(idRes.value as MeshId);
      },
      updateMeshVertices: (id: MeshId, vertexBytes: Uint8Array) => {
        if (this.disposed) return disposedErr();
        return this.executor.updateMeshVertices(id, vertexBytes);
      },
      updateMeshIndices: (id: MeshId, indexBytes: Uint8Array, byteOffset = 0) => {
        if (this.disposed) return disposedErr();
        return this.executor.updateMeshIndices(id, indexBytes, byteOffset);
      },
      updateMeshSubmeshes: (id: MeshId, submeshes: readonly KernelSubmeshDesc[]) => {
        if (this.disposed) return disposedErr();
        return wrapWasmCall(
          'WasmRenderKernel.updateMeshSubmeshes',
          () => this.raw.set_mesh_submeshes(id, packKernelSubmeshes(submeshes)),
          id,
        );
      },
      destroyMesh: (id: MeshId) => {
        if (this.disposed) return disposedErr();
        const res = wrapWasmCall(
          'WasmRenderKernel.destroyMesh',
          () => this.raw.destroy_mesh(id),
          id,
        );
        if (!res.ok) return res;
        this.executor.destroyMesh(id);
        return ok(undefined);
      },
      createTexture: (desc: KernelTextureDesc, initialBytes?: Uint8Array) => {
        if (this.disposed) return disposedErr();
        const idRes = wrapWasmCall('WasmRenderKernel.createTexture', () =>
          this.raw.register_texture(desc.width, desc.height, desc.format),
        );
        if (!idRes.ok) return idRes;
        const r = this.executor.createTexture(idRes.value, desc, initialBytes);
        if (!r.ok) {
          this.raw.destroy_texture(idRes.value);
          return r;
        }
        return ok(idRes.value as TextureId);
      },
      destroyTexture: (id: TextureId) => {
        if (this.disposed) return disposedErr();
        const res = wrapWasmCall(
          'WasmRenderKernel.destroyTexture',
          () => this.raw.destroy_texture(id),
          id,
        );
        if (!res.ok) return res;
        this.executor.destroyTexture(id);
        return ok(undefined);
      },
      createDynamicTexture: (desc: DynamicTextureDesc) => {
        if (this.disposed) return disposedErr();
        const idRes = wrapWasmCall('WasmRenderKernel.createDynamicTexture', () =>
          this.raw.register_dynamic_texture(desc.width, desc.height, desc.format),
        );
        if (!idRes.ok) return idRes;
        const r = this.executor.createDynamicTexture(idRes.value, desc);
        if (!r.ok) {
          this.raw.destroy_dynamic_texture(idRes.value);
          return r;
        }
        return ok(idRes.value as DynamicTextureId);
      },
      uploadDynamicTexture: (
        id: DynamicTextureId,
        revision: number,
        width: number,
        height: number,
        source: DynamicTextureUploadSource,
      ) => {
        if (this.disposed) return disposedErr();
        const statusRes = wrapWasmCall(
          'WasmRenderKernel.uploadDynamicTexture',
          () => this.raw.update_dynamic_texture_status(id, revision, width, height),
          id,
        );
        if (!statusRes.ok) return statusRes;
        // 0 = unchanged revision (skip GPU write), 1 = same-size in-place, 2 = reallocated.
        if (statusRes.value === 0) return ok(false);
        const reallocated = statusRes.value === 2;
        const up = this.executor.uploadDynamicTexture(id, reallocated, width, height, source);
        if (!up.ok) return up;
        return ok(reallocated);
      },
      destroyDynamicTexture: (id: DynamicTextureId) => {
        if (this.disposed) return disposedErr();
        const res = wrapWasmCall(
          'WasmRenderKernel.destroyDynamicTexture',
          () => this.raw.destroy_dynamic_texture(id),
          id,
        );
        if (!res.ok) return res;
        this.executor.destroyDynamicTexture(id);
        return ok(undefined);
      },
      createBuffer: (desc: KernelBufferDesc, initialBytes?: Uint8Array) => {
        if (this.disposed) return disposedErr();
        const idRes = wrapWasmCall('WasmRenderKernel.createBuffer', () =>
          this.raw.register_buffer(desc.size),
        );
        if (!idRes.ok) return idRes;
        const r = this.executor.createBuffer(idRes.value, desc, initialBytes);
        if (!r.ok) {
          this.raw.destroy_buffer(idRes.value);
          return r;
        }
        return ok(idRes.value as BufferId);
      },
      writeBuffer: (id: BufferId, offset: number, bytes: Uint8Array) => {
        if (this.disposed) return disposedErr();
        const valid = wrapWasmCall(
          'WasmRenderKernel.writeBuffer',
          () => this.raw.validate_buffer(id),
          id,
        );
        if (!valid.ok) return valid;
        return this.executor.writeBuffer(id, offset, bytes);
      },
      destroyBuffer: (id: BufferId) => {
        if (this.disposed) return disposedErr();
        const res = wrapWasmCall(
          'WasmRenderKernel.destroyBuffer',
          () => this.raw.destroy_buffer(id),
          id,
        );
        if (!res.ok) return res;
        this.executor.destroyBuffer(id);
        return ok(undefined);
      },
      createSampler: (desc: KernelSamplerDesc) => {
        if (this.disposed) return disposedErr();
        const idRes = wrapWasmCall('WasmRenderKernel.createSampler', () =>
          this.raw.register_sampler(1),
        );
        if (!idRes.ok) return idRes;
        const r = this.executor.createSampler(idRes.value, desc);
        if (!r.ok) {
          this.raw.destroy_sampler(idRes.value);
          return r;
        }
        return ok(idRes.value as SamplerId);
      },
      destroySampler: (id: SamplerId) => {
        if (this.disposed) return disposedErr();
        const res = wrapWasmCall(
          'WasmRenderKernel.destroySampler',
          () => this.raw.destroy_sampler(id),
          id,
        );
        if (!res.ok) return res;
        this.executor.destroySampler(id);
        return ok(undefined);
      },
      registerShaderProgram: (desc: KernelShaderProgramDesc) => {
        if (this.disposed) return disposedErr();
        const idRes = wrapWasmCall('WasmRenderKernel.registerShaderProgram', () =>
          this.raw.register_shader(desc.layoutFamilyId),
        );
        if (!idRes.ok) return idRes;
        const r = this.executor.registerShaderProgram(idRes.value, desc);
        if (!r.ok) {
          this.raw.destroy_shader(idRes.value);
          return r;
        }
        return ok(idRes.value as ShaderProgramId);
      },
      destroyShaderProgram: (id: ShaderProgramId) => {
        if (this.disposed) return disposedErr();
        const res = wrapWasmCall(
          'WasmRenderKernel.destroyShaderProgram',
          () => this.raw.destroy_shader(id),
          id,
        );
        if (!res.ok) return res;
        this.executor.destroyShaderProgram(id);
        return ok(undefined);
      },
      createMaterial: (desc: KernelMaterialDesc, initialParamBytes: Uint8Array) => {
        if (this.disposed) return disposedErr();
        const idRes = wrapWasmCall('WasmRenderKernel.createMaterial', () =>
          this.raw.register_material(
            desc.shaderProgramId,
            desc.layoutFamilyId,
            desc.renderStateBits,
            desc.variantFlags ?? 0,
            desc.queue ?? 1000,
            initialParamBytes.byteLength,
          ),
        );
        if (!idRes.ok) return idRes;
        const r = this.executor.createMaterial(idRes.value, desc, initialParamBytes);
        if (!r.ok) {
          this.raw.destroy_material(idRes.value);
          return r;
        }
        return ok(idRes.value as MaterialId);
      },
      updateMaterialParams: (id: MaterialId, paramBytes: Uint8Array) => {
        if (this.disposed) return disposedErr();
        return this.executor.updateMaterialParams(id, paramBytes);
      },
      destroyMaterial: (id: MaterialId) => {
        if (this.disposed) return disposedErr();
        const res = wrapWasmCall(
          'WasmRenderKernel.destroyMaterial',
          () => this.raw.destroy_material(id),
          id,
        );
        if (!res.ok) return res;
        this.executor.destroyMaterial(id);
        return ok(undefined);
      },
      setSkinJoints: (slotOffset: number, jointMatrices: Float32Array) => {
        if (this.disposed) return disposedErr();
        return this.executor.uploadSkinJoints(slotOffset, jointMatrices);
      },
      registerExternalSurface: (
        texture: Texture,
        view: TextureView,
        width: number,
        height: number,
        format?: GPUTextureFormat,
      ) => this.executor.registerExternalSurface(texture, view, width, height, format) as SurfaceId,
      updateExternalSurface: (
        id: SurfaceId,
        texture: Texture,
        view: TextureView,
        width: number,
        height: number,
        format?: GPUTextureFormat,
      ) => {
        this.executor.updateExternalSurface(id, texture, view, width, height, format);
      },
      registerBorrowedTexture: (
        texture: Texture,
        view: TextureView,
        width: number,
        height: number,
        format?: GPUTextureFormat,
      ) => this.executor.registerBorrowedTexture(texture, view, width, height, format) as TextureId,
      updateBorrowedTexture: (
        id: TextureId,
        texture: Texture,
        view: TextureView,
        width: number,
        height: number,
        format?: GPUTextureFormat,
      ) => {
        this.executor.updateBorrowedTexture(id, texture, view, width, height, format);
      },
      unregisterBorrowedTexture: (id: TextureId) => {
        this.executor.unregisterBorrowedTexture(id);
      },
      registerExternalPipeline: (pipeline) =>
        this.executor.registerExternalPipeline(pipeline) as PipelineId,
    };
  }

  commitSceneDelta(writer: SceneDeltaWriter): Result<number, KernelError> {
    if (this.disposed)
      return kernelErr('kernel-disposed', 'WasmRenderKernel', 'live kernel', 'disposed');
    const slice = writer.finish();
    // If the caller wrote into a standalone writer, copy into WASM staging buffer.
    if (slice.buffer !== this.mem()) {
      const ptr = this.raw.ensure_delta_buffer(slice.byteLength);
      new Uint8Array(this.mem(), ptr, slice.byteLength).set(slice);
    }
    const res = wrapWasmCall('WasmRenderKernel.commitSceneDelta', () =>
      this.raw.commit_scene_delta_len(slice.byteLength),
    );
    if (res.ok) {
      this.lastRevision = res.value;
      if (this.executor.supportsScene4Bgl) {
        this.syncSceneObjectsGpuToExecutor();
        this.syncSceneLightsGpuToExecutor();
      }
    }
    return res;
  }

  private syncSceneObjectsGpuToExecutor(): void {
    const raw = this.raw;
    const totalBytes = raw.scene_objects_total_bytes();
    if (totalBytes === 0) {
      this.sceneObjectsGpuInitialized = false;
      return;
    }
    const reallocated = this.executor.ensureSceneObjectsCapacity(totalBytes);
    if (!this.sceneObjectsGpuInitialized || reallocated) {
      const objBytes = raw.pack_scene_objects_gpu();
      if (objBytes > 0) {
        this.executor.uploadSceneObjects(
          new Uint8Array(this.mem(), raw.scene_objects_gpu_ptr(), objBytes),
        );
      }
      this.sceneObjectsGpuInitialized = true;
      return;
    }
    const rangeCount = raw.pack_dirty_scene_objects_gpu();
    if (rangeCount <= 0) return;
    const mem = this.mem();
    const ranges = new Uint32Array(mem, raw.dirty_ranges_ptr(), rangeCount * 3);
    const dirtyPtr = raw.scene_objects_gpu_dirty_ptr();
    for (let i = 0; i < rangeCount; i++) {
      const b = i * 3;
      const dstOff = ranges[b] as number;
      const byteLen = ranges[b + 1] as number;
      const srcOff = ranges[b + 2] as number;
      this.executor.uploadSceneObjectsRange(
        dstOff,
        new Uint8Array(mem, dirtyPtr + srcOff, byteLen),
      );
    }
  }

  private syncSceneLightsGpuToExecutor(): void {
    const raw = this.raw;
    if (!raw.lights_dirty()) return;
    const rowBytes = raw.pack_scene_lights_gpu();
    const mem = this.mem();
    this.executor.uploadSceneLights(
      new Uint8Array(mem, raw.scene_lights_gpu_ptr(), rowBytes),
      new Uint8Array(mem, raw.scene_light_tree_gpu_ptr(), raw.scene_light_tree_gpu_len()),
    );
  }

  beginFrame(
    frameId: number,
    surfaceWidth: number,
    surfaceHeight: number,
  ): Result<FrameRecorder, KernelError> {
    return this.beginWasmFrame(
      'WasmRenderKernel',
      'WasmRenderKernel.beginFrame',
      frameId,
      surfaceWidth,
      surfaceHeight,
    );
  }

  cull(params: KernelCullParams): Result<KernelCullSummary, KernelError> {
    return this.cullWasm(params, 'WasmRenderKernel.cull');
  }

  submitFrame(recorder: FrameRecorder): Result<FrameSubmitReceipt, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'WasmRenderKernel.submitFrame',
        'live kernel',
        'disposed',
      );
    }
    if (this.activeFrameId === undefined) {
      return kernelErr(
        'kernel-command-stream-malformed',
        'WasmRenderKernel.submitFrame',
        'active frame',
        'call beginFrame first',
      );
    }
    const frameId = this.activeFrameId;
    this.activeFrameId = undefined;

    const slice = recorder.commandSlice;
    if (slice.buffer !== this.mem()) {
      const ptr = this.raw.ensure_cmd_buffer(slice.length);
      new Uint32Array(this.mem(), ptr, slice.length).set(slice);
    }

    const lenRes = wrapWasmCall('WasmRenderKernel.submitFrame', () =>
      this.raw.submit_frame_words(slice.length),
    );
    if (!lenRes.ok) return lenRes;

    if (this.executor.supportsScene4Bgl) {
      const instLen = this.raw.instance_rows_len();
      if (instLen > 0) {
        this.executor.uploadInstanceRows(
          new Uint32Array(this.mem(), this.raw.instance_rows_ptr(), instLen),
        );
      }
    }

    const physPtr = this.raw.resolved_cmds_ptr();
    const physLen = this.raw.resolved_cmds_len();
    const physView = new Uint32Array(this.mem(), physPtr, physLen);
    const execRes = this.executor.executePhysicalStream(physView, recorder.uniformDataSlice);
    this.executor.endLightFunctionFrame();
    if (!execRes.ok) return execRes;

    const rPtr = this.raw.receipt_ptr();
    const r = new Uint32Array(this.mem(), rPtr, 10);
    const bPtr = this.raw.submitted_bitmap_ptr();
    const bLen = this.raw.submitted_bitmap_len();

    return ok({
      frameId,
      sceneRevision: this.lastRevision,
      status: (r[4] as number) > 0 ? 'pending-pipelines' : 'ready',
      submittedPassCount: r[0] as number,
      mergedPassCount: r[1] as number,
      submittedDrawCount: r[2] as number,
      submittedIndirectCount: r[3] as number,
      pendingPipelineCount: r[4] as number,
      firstMissingObjectId: r[5] as number as RenderObjectId | 0,
      firstMissingSubmesh: r[6] as number,
      poolTextureCount: r[7] as number,
      poolAllocations: r[8] as number,
      poolReuses: r[9] as number,
      resolvedPhysicalCommands: new Uint32Array(physView),
      submittedBitmap: new Uint32Array(new Uint32Array(this.mem(), bPtr, bLen)),
    });
  }

  getPoolTexture(poolSlotId: number): Texture | undefined {
    return this.executor.getPoolTexture(poolSlotId);
  }

  readbackTicket(
    ticketId: number,
  ): Promise<Result<import('./contract.js').KernelReadbackResult, KernelError>> {
    return this.executor.readbackTicket(ticketId);
  }

  executeDirectCustomDraw(
    desc: import('./contract.js').KernelDirectCustomDrawDesc,
  ): Result<void, KernelError> {
    return this.executor.executeDirectCustomDraw(desc);
  }

  executeDirectClear(
    desc: import('./contract.js').KernelDirectClearDesc,
  ): Result<void, KernelError> {
    return this.executor.executeDirectClear(desc);
  }

  flushDeferredCommands(): Result<void, KernelError> {
    return this.executor.flushDeferredCommands();
  }

  beginFrameBatch(): void {
    this.executor.beginFrameBatch();
  }

  endFrameBatch(): Result<void, KernelError> {
    return this.executor.endFrameBatch();
  }

  abortFrameBatch(): void {
    this.executor.abortFrameBatch();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.activeFrameId = undefined;
    this.executor.dispose();
    this.raw.free();
  }
}
