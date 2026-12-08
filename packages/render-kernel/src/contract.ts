// Complete public RenderKernel V1 contract backed by the unified Rust `kernel-core` state machine.

import type {
  BindGroup as RhiBindGroup,
  Buffer as RhiBuffer,
  RhiCaps,
  RhiDevice,
  RhiError,
  ExternalTexture as RhiExternalTexture,
  ShaderModule,
  Texture,
  TextureView,
} from '@forgeax/engine-rhi';
import type { FrameRecorder } from './command-stream.js';

/** Required sampled-texture limit for the extended lighting scene layout. */
export const EXTENDED_LIGHTING_REQUIRED_SAMPLED_TEXTURES = 28;

export type KernelCreateShaderModuleImmediate = (
  device: RhiDevice,
  desc: { label?: string | undefined; code: string },
) => Result<ShaderModule, RhiError>;

import type {
  DynamicTextureDesc,
  DynamicTextureUploadSource,
  TextureFormatCode,
} from './dynamic-texture.js';
import type { KernelError, Result } from './errors.js';
import type {
  BindingSetId,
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
  TextureOrTempId,
} from './handles.js';
import type { SceneDeltaWriter } from './scene-delta.js';

export type KernelBackendMode = 'wasm';
export type KernelBackendKind = 'rust-wasm-rhi' | 'rust-wgpu-wasm' | 'rust-wgpu-native';

export const CULL_FLAG_CULL_LIGHTS = 1 << 0;
export const CULL_FLAG_COMPUTE_VISIBLE_BOUNDS = 1 << 1;
export const CULL_FLAG_INCLUDE_SHADOW_ONLY = 1 << 2;

export interface KernelSubmeshDesc {
  readonly firstIndex?: number;
  readonly indexCount?: number;
  readonly baseVertex?: number;
  readonly firstVertex?: number;
  readonly vertexCount?: number;
}

export interface KernelMeshDesc {
  readonly vertexLayoutId: number;
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly isUint32Index?: boolean;
  readonly topology?: number;
  readonly submeshes?: readonly KernelSubmeshDesc[];
  readonly label?: string;
}

export interface KernelTextureDesc {
  readonly width: number;
  readonly height: number;
  readonly format: TextureFormatCode;
  readonly usage?: number;
  readonly mipLevelCount?: number;
  readonly arrayLayerCount?: number;
  readonly sampleCount?: 1 | 4;
  /** Texture dimensionality (defaults to `'2d'`; `'3d'` uses `arrayLayerCount` as depth slices). */
  readonly dimension?: '2d' | '3d';
  /** Cube sampling on the RHI compatibility profile requires a cube binding view. */
  readonly textureBindingViewDimension?: 'cube';
  readonly label?: string;
}

export interface KernelBufferDesc {
  readonly size: number;
  readonly usage: number;
  readonly label?: string;
}

export interface KernelSamplerDesc {
  readonly magFilter?: GPUFilterMode;
  readonly minFilter?: GPUFilterMode;
  readonly mipmapFilter?: GPUMipmapFilterMode;
  readonly addressModeU?: GPUAddressMode;
  readonly addressModeV?: GPUAddressMode;
  readonly addressModeW?: GPUAddressMode;
  readonly compare?: GPUCompareFunction;
  readonly maxAnisotropy?: number;
  readonly label?: string;
}

export type KernelBlendMode =
  | 'none'
  | 'alpha'
  | 'premultiplied'
  | 'additive'
  | 'multiply'
  | 'subtractive';

export interface KernelColorTargetDesc {
  readonly format: GPUTextureFormat;
  readonly blendMode?: KernelBlendMode;
  readonly blendState?: GPUBlendState;
  readonly writeMask?: number;
}

export interface KernelStencilFaceState {
  readonly compare?: GPUCompareFunction;
  readonly failOp?: GPUStencilOperation;
  readonly depthFailOp?: GPUStencilOperation;
  readonly passOp?: GPUStencilOperation;
}

export interface KernelDepthStencilDesc {
  readonly format: GPUTextureFormat;
  readonly depthWriteEnabled?: boolean;
  readonly depthCompare?: GPUCompareFunction;
  readonly depthBias?: number;
  readonly depthBiasSlopeScale?: number;
  readonly depthBiasClamp?: number;
  readonly stencilFront?: KernelStencilFaceState;
  readonly stencilBack?: KernelStencilFaceState;
  readonly stencilReadMask?: number;
  readonly stencilWriteMask?: number;
}

export interface KernelCustomMaterialLayoutEntry {
  readonly binding: number;
  readonly visibility: 'vertex' | 'fragment' | 'vertex-fragment';
  readonly kind:
    | 'uniform-buffer'
    | 'read-only-storage-buffer'
    | 'texture-2d'
    | 'texture-3d'
    | 'texture-cube'
    | 'texture-2d-array'
    | 'texture-depth-2d'
    | 'texture-external'
    | 'sampler-filtering'
    | 'sampler-non-filtering'
    | 'sampler-comparison';
}

export type KernelExternalTextureBindingResource =
  | { readonly kind: 'externalTexture'; readonly value: RhiExternalTexture }
  | { readonly kind: 'textureView'; readonly value: TextureView };

export type KernelCustomMaterialBinding =
  | {
      readonly binding: number;
      readonly kind: 'texture';
      readonly textureId?: TextureId | undefined;
      readonly cubeView?: boolean | undefined;
    }
  | {
      readonly binding: number;
      readonly kind: 'external-texture';
      /** Per-frame resolver returning a zero-copy RHI `ExternalTexture` or a fallback 2D `TextureView`. */
      readonly resolve?: (() => KernelExternalTextureBindingResource | undefined) | undefined;
    }
  | {
      readonly binding: number;
      readonly kind: 'sampler';
      readonly samplerId?: SamplerId | undefined;
    }
  | {
      readonly binding: number;
      readonly kind: 'buffer';
      readonly bufferId?: BufferId | undefined;
      readonly offset?: number | undefined;
      readonly size?: number | undefined;
    };

export interface KernelShaderProgramDesc {
  readonly code: string;
  readonly vertexEntryPoint?: string;
  readonly fragmentEntryPoint?: string;
  readonly computeEntryPoint?: string;
  readonly layoutFamilyId: number;
  /**
   * Optional extra `@group(1)` bindings (`binding >= 1`) for `LAYOUT_FAMILY_SCENE_4BGL` shaders.
   * `@group(1) @binding(0)` remains the per-material uniform buffer; `@group(0/2/3)` stay shared
   * with standard 4-BGL pipelines.
   */
  readonly customMaterialLayout?: readonly KernelCustomMaterialLayoutEntry[];
  readonly vertexBufferLayouts?: readonly GPUVertexBufferLayout[];
  readonly colorFormats?: readonly GPUTextureFormat[];
  /** Per-target MRT color state descriptors (overrides `colorFormats` when present). */
  readonly colorTargets?: readonly KernelColorTargetDesc[];
  readonly depthFormat?: GPUTextureFormat;
  /** Explicit depth-stencil pipeline state (overrides `depthFormat` defaults when present). */
  readonly depthStencil?: KernelDepthStencilDesc;
  readonly sampleCount?: 1 | 4;
  readonly alphaToCoverage?: boolean;
  readonly blendMode?: KernelBlendMode;
  readonly blendState?: GPUBlendState;
  readonly cullMode?: GPUCullMode;
  readonly frontFace?: GPUFrontFace;
  readonly primitiveTopology?:
    | 'triangle-list'
    | 'triangle-strip'
    | 'line-list'
    | 'line-strip'
    | 'point-list';
  readonly label?: string;
}

export interface KernelReadbackResult {
  readonly width: number;
  readonly height: number;
  readonly format: GPUTextureFormat;
  readonly pixels: Uint8Array;
}

export interface KernelMaterialDesc {
  readonly shaderProgramId: ShaderProgramId;
  readonly layoutFamilyId: number;
  readonly renderStateBits: number;
  readonly variantFlags?: number;
  readonly queue?: number;
  readonly baseColorTextureId?: TextureId;
  readonly normalTextureId?: TextureId;
  readonly metallicRoughnessTextureId?: TextureId;
  readonly emissiveTextureId?: TextureId;
  readonly occlusionTextureId?: TextureId;
  readonly samplerId?: SamplerId;
  readonly dynamicTextureIds?: readonly DynamicTextureId[];
  /** Custom `@group(1)` bindings matching the shader's `customMaterialLayout` (`binding >= 1`). */
  readonly customBindings?: readonly KernelCustomMaterialBinding[];
  readonly label?: string;
}

export interface KernelCullParams {
  readonly viewProj: Float32Array;
  readonly cameraPos: readonly [number, number, number];
  readonly layerMask?: number;
  readonly flags?: number;
  readonly lodBias?: number;
}

export interface KernelVisibleLightSummary {
  readonly lightId: LightId;
  readonly kind: 0 | 1 | 2;
  readonly castShadow: boolean;
  readonly cascadeCount: number;
  readonly screenCoverage: number;
}

export interface KernelCullSummary {
  readonly cullId: CullId;
  readonly candidateCount: number;
  readonly visibleOpaqueCount: number;
  readonly visibleMaskedCount: number;
  readonly visibleTransparentCount: number;
  readonly visibleShadowCasterCount: number;
  readonly visibleBoundsMin: readonly [number, number, number];
  readonly visibleBoundsMax: readonly [number, number, number];
  readonly visibleLights: readonly KernelVisibleLightSummary[];
}

export interface FrameSubmitReceipt {
  readonly frameId: number;
  readonly sceneRevision: number;
  readonly status: 'ready' | 'pending-pipelines' | 'failed';
  readonly submittedPassCount: number;
  readonly mergedPassCount: number;
  readonly executedPasses?: number | undefined;
  readonly submittedDrawCount: number;
  readonly submittedIndirectCount: number;
  readonly pendingPipelineCount: number;
  readonly firstMissingObjectId: RenderObjectId | 0;
  readonly firstMissingSubmesh: number;
  readonly poolTextureCount: number;
  readonly poolAllocations: number;
  readonly poolReuses: number;
  /** Exact resolved physical command stream words emitted for this frame (for RHI replay & parity). */
  readonly resolvedPhysicalCommands: Uint32Array;
  /** Compact submission coverage bitmap (1 bit per scene row). */
  readonly submittedBitmap: Uint32Array;
}

/** Resources created and owned by the kernel, including native desktop devices. */
export interface KernelOwnedAssetApi {
  createMesh(
    desc: KernelMeshDesc,
    vertexBytes: Uint8Array,
    indexBytes?: Uint8Array,
  ): Result<MeshId, KernelError>;
  updateMeshVertices?(id: MeshId, vertexBytes: Uint8Array): Result<void, KernelError>;
  updateMeshIndices?(
    id: MeshId,
    indexBytes: Uint8Array,
    byteOffset?: number,
  ): Result<void, KernelError>;
  updateMeshSubmeshes?(
    id: MeshId,
    submeshes: readonly KernelSubmeshDesc[],
  ): Result<void, KernelError>;
  destroyMesh(id: MeshId): Result<void, KernelError>;

  createTexture(desc: KernelTextureDesc, initialBytes?: Uint8Array): Result<TextureId, KernelError>;
  destroyTexture(id: TextureId): Result<void, KernelError>;

  createDynamicTexture(desc: DynamicTextureDesc): Result<DynamicTextureId, KernelError>;
  /**
   * Returns `ok(true)` if dimensions changed and physical TextureView was reallocated,
   * or `ok(false)` for zero-rebuild same-size in-place update / unchanged revision.
   */
  uploadDynamicTexture(
    id: DynamicTextureId,
    revision: number,
    width: number,
    height: number,
    source: DynamicTextureUploadSource,
  ): Result<boolean, KernelError>;
  destroyDynamicTexture(id: DynamicTextureId): Result<void, KernelError>;

  createBuffer(desc: KernelBufferDesc, initialBytes?: Uint8Array): Result<BufferId, KernelError>;
  writeBuffer(id: BufferId, offset: number, bytes: Uint8Array): Result<void, KernelError>;
  destroyBuffer(id: BufferId): Result<void, KernelError>;

  createSampler(desc: KernelSamplerDesc): Result<SamplerId, KernelError>;
  destroySampler(id: SamplerId): Result<void, KernelError>;

  registerShaderProgram(desc: KernelShaderProgramDesc): Result<ShaderProgramId, KernelError>;
  destroyShaderProgram(id: ShaderProgramId): Result<void, KernelError>;

  createMaterial(
    desc: KernelMaterialDesc,
    initialParamBytes: Uint8Array,
  ): Result<MaterialId, KernelError>;
  destroyMaterial(id: MaterialId): Result<void, KernelError>;
}

export interface KernelAssetApi extends KernelOwnedAssetApi {
  readonly sceneLightFunctions?: KernelSceneLightFunctions;
  updateMaterialParams?(id: MaterialId, paramBytes: Uint8Array): Result<void, KernelError>;

  /** Uploads GPU skeletal joint palette matrices (64B mat4 per slot) for skinned 4-BGL meshes. */
  setSkinJoints?(slotOffset: number, jointMatrices: Float32Array): Result<void, KernelError>;

  registerExternalSurface(
    texture: Texture,
    view: TextureView,
    width: number,
    height: number,
    format?: GPUTextureFormat,
  ): SurfaceId;
  /** Replaces the backing texture/view of an existing external surface handle in-place (zero growth). */
  updateExternalSurface?(
    id: SurfaceId,
    texture: Texture,
    view: TextureView,
    width: number,
    height: number,
    format?: GPUTextureFormat,
  ): void;
  /** Registers a caller-owned or borrowed RHI texture/view without taking GPU destruction ownership. */
  registerBorrowedTexture?(
    texture: Texture,
    view: TextureView,
    width: number,
    height: number,
    format?: GPUTextureFormat,
  ): TextureId;
  /** Updates a borrowed texture's backing RHI texture/view in place and invalidates referencing bind groups. */
  updateBorrowedTexture?(
    id: TextureId,
    texture: Texture,
    view: TextureView,
    width: number,
    height: number,
    format?: GPUTextureFormat,
  ): void;
  /** Removes a borrowed texture handle without destroying its underlying GPU texture. */
  unregisterBorrowedTexture?(id: TextureId): void;
  registerExternalPipeline(pipeline: import('@forgeax/engine-rhi').RenderPipeline): PipelineId;
}

export interface KernelLightFunctionAtlasBindings {
  readonly atlasView: TextureView;
  readonly infoBuffer: RhiBuffer;
  readonly infoBufferByteSize: number;
}

export interface KernelLightModifierBindings {
  readonly iesView: TextureView | undefined;
  readonly cookieView: TextureView | undefined;
  readonly sampler: import('@forgeax/engine-rhi').Sampler;
  readonly infoBuffer: RhiBuffer;
  readonly infoBufferByteSize: number;
}

/** Light-function resources borrowed by the RHI-backed scene for the current view. */
export interface KernelSceneLightFunctions {
  readonly device: RhiDevice;
  readonly createShaderModule: KernelCreateShaderModuleImmediate;
  setProjectionSource(wgsl: string): void;
  setBindings(bindings: KernelLightFunctionAtlasBindings | undefined): void;
  setModifiers(bindings: KernelLightModifierBindings | undefined): void;
  bindGroupForFrame(id: BindingSetId, group: RhiBindGroup): void;
  textureView(
    id: TextureId,
    dimension?: boolean | '2d' | '2d-array' | '3d' | 'cube',
  ): TextureView | undefined;
  flush(): void;
}

export interface KernelDirectCustomDrawTexture {
  readonly slot: number;
  readonly textureId: TextureOrTempId;
  readonly depthAspect?: boolean | undefined;
  readonly cubeView?: boolean | undefined;
  readonly samplerSlot?: number | undefined;
  readonly samplerId?: SamplerId | undefined;
}

export interface KernelDirectCustomDrawDesc {
  readonly colorTargets: readonly TextureOrTempId[];
  readonly depthTarget?: TextureId | undefined;
  readonly clearColorOp: 'clear' | 'load';
  readonly clearDepthOp?: 'clear' | 'load' | undefined;
  readonly clearColor: readonly [number, number, number, number];
  readonly viewport?: readonly [number, number, number, number] | undefined;
  readonly scissor?: readonly [number, number, number, number] | undefined;
  readonly shaderId: ShaderProgramId;
  readonly meshId: MeshId;
  readonly indexCount: number;
  readonly vertexCount: number;
  readonly isUint32Index: boolean;
  readonly firstIndex: number;
  readonly baseVertex: number;
  readonly firstVertex: number;
  readonly uniformSlot?: number | undefined;
  readonly uniformBytes?: Uint8Array | undefined;
  readonly textures: readonly KernelDirectCustomDrawTexture[];
  /** When true, generates GPU mipmaps for any `colorTargets` allocated with `mipLevelCount > 1`. */
  readonly generateMips?: boolean | undefined;
  readonly flush?: boolean | undefined;
}

export interface KernelDirectClearDesc {
  readonly colorTargets: readonly TextureOrTempId[];
  readonly depthTarget?: TextureId | undefined;
  readonly clearColor: boolean;
  readonly clearDepth: boolean;
  readonly clearValue: readonly [number, number, number, number];
  readonly flush?: boolean | undefined;
}

/**
 * Minimal cross-backend kernel execution surface shared by WebGPU/Dawn (`WasmRenderKernel`),
 * Browser WebGL2 WASM closure (`WasmWgpuRenderKernel`), and Desktop Native
 * (`NativeRenderKernel`). Declarative `CompiledKernelGraph` executes identically on any target
 * implementing this interface without requiring a TS `RhiDevice`.
 */
export interface RenderKernelExecutionTarget {
  readonly backendKind: KernelBackendKind;
  readonly assets?: Partial<KernelAssetApi>;
  /** Whether this backend supports the fixed 4-BGL storage-buffer scene layout (`LAYOUT_FAMILY_SCENE_4BGL`). */
  readonly supportsScene4Bgl?: boolean | (() => boolean);
  /** Whether this backend maintains a hardware-ray-traced scene TLAS (`BINDING_KIND_SCENE_TLAS`). */
  readonly supportsSceneAccel?: boolean | (() => boolean);
  /** Optional device capabilities when backed by an `RhiDevice`. */
  readonly caps?: Readonly<RhiCaps> | undefined;
  /** Whether this backend supports compute passes with `rgba16float` storage textures. */
  readonly supportsCompute?: boolean | (() => boolean);
  /** Whether the underlying GPU device has the WGSL `shader-f16` feature enabled. */
  readonly supportsShaderF16?: boolean | (() => boolean);
  /** Physical extent of a backend-owned window, independent of the scene render extent. */
  getWindowPhysicalSize?(): Result<readonly [number, number], KernelError>;
  beginSceneDelta?(minBytes?: number): SceneDeltaWriter;
  commitSceneDelta?(writer: SceneDeltaWriter): Result<number, KernelError>;
  beginFrame(
    frameId: number,
    surfaceWidth: number,
    surfaceHeight: number,
  ): Result<FrameRecorder, KernelError>;
  cull(params: KernelCullParams): Result<KernelCullSummary, KernelError>;
  submitFrame(recorder: FrameRecorder): Result<FrameSubmitReceipt, KernelError>;
  preparePipelinedRecorder?(
    frameId: number,
    surfaceWidth: number,
    surfaceHeight: number,
  ): FrameRecorder;
  submitPipelinedFrameAsync?(
    recorder: FrameRecorder,
    payload?: {
      readonly delta?: SceneDeltaWriter | undefined;
      readonly culls?: readonly KernelCullParams[] | undefined;
    },
  ): Result<number, KernelError>;
  readbackTicket?(ticketId: number): Promise<Result<KernelReadbackResult, KernelError>>;
  readbackTicketSync?(ticketId: number): Result<KernelReadbackResult, KernelError>;
  recoverDevice?(): Result<number, KernelError>;
  flush?(): Result<void, KernelError>;
  trimPoolTextures?(): Result<number, KernelError>;
  /** Registers a listener invoked before `trimPoolTextures()` reclaims kernel pool resources. */
  registerTrimListener?(listener: () => void): () => void;
  /** Fast batched single-draw custom GLSL pass bypassing FrameRecorder & RenderGraph. */
  executeDirectCustomDraw?(desc: KernelDirectCustomDrawDesc): Result<void, KernelError>;
  /** Fast batched render-target clear pass bypassing FrameRecorder & RenderGraph. */
  executeDirectClear?(desc: KernelDirectClearDesc): Result<void, KernelError>;
  /** Flushes any deferred batched direct commands to the GPU queue. */
  flushDeferredCommands?(): Result<void, KernelError>;
  /** Begins a multi-view frame batch sharing one CommandEncoder and single queue.submit. */
  beginFrameBatch?(): void;
  /** Finishes and submits the active multi-view frame batch CommandEncoder. */
  endFrameBatch?(): Result<void, KernelError>;
  /** Aborts an open multi-view frame batch without submitting on error. */
  abortFrameBatch?(): void;
}

export interface RenderKernel extends RenderKernelExecutionTarget {
  readonly backendKind: KernelBackendKind;
  readonly mode: KernelBackendMode;
  readonly caps: Readonly<RhiCaps>;
  readonly device: RhiDevice;
  readonly assets: KernelAssetApi;

  beginSceneDelta(minBytes?: number): SceneDeltaWriter;
  commitSceneDelta(writer: SceneDeltaWriter): Result<number, KernelError>;

  /** Returns the physical RHI Texture backing a transient pool slot (useful for readback/tests). */
  getPoolTexture(poolSlotId: number): Texture | undefined;
  dispose(): void;
}
