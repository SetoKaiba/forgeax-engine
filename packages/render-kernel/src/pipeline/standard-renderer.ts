// Device-agnostic Standard 3D PBR Scene Renderer built directly on RenderKernel + KernelRenderGraph.
// Runs identically on Desktop Native (Metal/DX12/Vulkan), WebGPU/Dawn (RhiPhysicalExecutor),
// and Browser WebGL2 WASM closure (WasmWgpuRenderKernel) with hot-pluggable KernelRenderFeatures.

import {
  DRAW_FLAG_INSTANCING,
  type FrameRecorder,
  SORT_BACK_TO_FRONT,
  SORT_MATERIAL_PSO,
} from '../command-stream.js';
import {
  CULL_FLAG_INCLUDE_SHADOW_ONLY,
  type FrameSubmitReceipt,
  type KernelAssetApi,
  type KernelCullParams,
  type KernelReadbackResult,
  type KernelSamplerDesc,
  type RenderKernelExecutionTarget,
} from '../contract.js';
import {
  TEXTURE_FORMAT_DEPTH32_FLOAT,
  TEXTURE_FORMAT_RGBA8_UNORM,
  TEXTURE_FORMAT_RGBA32_FLOAT,
  type TextureFormatCode,
} from '../dynamic-texture.js';
import { type KernelError, kernelErr, ok, type Result } from '../errors.js';
import { KernelGraphCache } from '../graph/cache.js';
import { TemporalHistoryPool } from '../graph/temporal-history.js';
import type { CompiledKernelGraphInfo, KernelRenderFeature } from '../graph/types.js';
import type {
  BindingSetId,
  BufferId,
  CullId,
  DynamicTextureId,
  MaterialId,
  MeshId,
  RenderObjectId,
  SamplerId,
  ShaderProgramId,
  TextureId,
  TextureOrTempId,
} from '../handles.js';
import {
  LAYOUT_FAMILY_SCENE_4BGL,
  PASS_TAG_FORWARD_OPAQUE,
  PASS_TAG_FORWARD_TRANSPARENT,
} from '../pso-key.js';
import { setKernelCopyTextureOrigin } from '../rhi-replay.js';
import {
  KernelScenePublication,
  SCENE_DELTA_HEADER_BYTES,
  type SceneDeltaWriter,
} from '../scene-delta.js';
import { KernelSceneObjects, quantizeDistSqU16, sceneObjectFlags } from '../scene-objects.js';
import {
  type BloomBlurUboBank,
  createBloomBlurUboBank,
  updateBloomBlurStepSizes,
} from './bloom-kernels.js';
import {
  computeTexelSnappedCascades,
  createCsmRetainedState,
  createTexelSnappedCsmScratch,
} from './csm-math.js';
import {
  EMPTY_LENS_POST_HANDLES,
  type LensPostFrameHandles,
  LensPostResources,
} from './lens-post.js';
import {
  computeInterleavedBounds,
  kernelMat4Invert,
  kernelMat4LookAt,
  kernelMat4Multiply,
  kernelMat4Ortho,
  kernelMat4Perspective,
} from './math.js';
import {
  EMPTY_MOTION_BLUR_HANDLES,
  type MotionBlurFrameHandles,
  MotionBlurResources,
} from './motion-blur.js';
import { packTonemapOutputUbo, TONEMAP_OUTPUT_UBO_FLOATS } from './output-effects.js';
import { KernelSceneSource, type KernelSceneSourceHost } from './scene-source.js';
import {
  buildKernel4BglCustomSurfaceWgsl,
  KERNEL_VERTEX_LAYOUT_SKINNED,
  KERNEL_VERTEX_LAYOUT_STANDARD,
  WGSL_KERNEL_4BGL_DEPTH,
  WGSL_KERNEL_4BGL_NORMAL,
  WGSL_KERNEL_4BGL_PBR,
  WGSL_KERNEL_ENV_BACKGROUND,
  WGSL_KERNEL_FXAA,
  WGSL_KERNEL_PRESENT_BLIT,
  WGSL_KERNEL_SKYBOX,
  WGSL_KERNEL_TONEMAP_LINEAR_LDR_LUT,
  WGSL_KERNEL_TONEMAP_OUTPUT_LUT,
  WGSL_KERNEL_UI_OVERLAY,
  WGSL_KERNEL_UI_OVERLAY_STRAIGHT,
} from './shaders.js';
import { KernelViewUniform } from './shared-shaders.js';
import {
  buildAsyncExternalReceipt,
  buildFallbackLightingPayload,
  CONTACT_SHADOW_UBO_FLOATS,
  collectUniformFallbackDraws,
  FALLBACK_SCENE_UBO_FLOATS,
  packContactShadowUniform,
  packFallbackSceneUniform,
  resolveContactShadowLight,
} from './standard-fallback-uniforms.js';
import {
  createKernelStandardPipeline,
  type KernelStandardGraphTopology,
} from './standard-graph.js';
import { KernelStandardRecoveryStore } from './standard-recovery.js';
import {
  buildSnappedCascadeOrthoVp,
  buildStandardTopologyKey,
  computeCascadeSplitBounds,
  extractCameraFrustumRays,
  fitFrustumSliceBoundingSphere,
  floatArraysEqual,
  GPU_TEX_RENDER_ATTACHMENT,
  GPU_TEX_TEXTURE_BINDING,
  MATERIAL_UBO_FLOATS,
  packMaterialParams,
  packStandardViewTailUniforms,
  resolveTextureUploadConfig,
  runStandardFrameCulls,
  shadowMatricesEqual,
} from './standard-renderer-helpers.js';
import {
  type CachedCustomShaderRecord,
  type CachedMaterialRecord,
  type CachedMeshRecord,
  computeShadowAtlasLayout,
  createStandardResources,
  customBindingsEqual,
  DEFAULT_GROUND,
  DEFAULT_SKY,
  encodeInvertedChannelMask,
  isCameraClipCapsActive,
  isClipCapCandidate,
  MAX_SHADOW_SLOTS,
  POINT_CUBE_FACES,
  resolveNewMaterialSetup,
  resolveSupportsCompute,
  resolveSupportsScene4Bgl,
  resolveSupportsShaderF16,
  type ShadowAtlasLayout,
  type StandardResources,
  tonemapModeToCode,
  topologyToMeshCode,
  updateCachedMaterialRecord,
} from './standard-renderer-resources.js';
import {
  lightHasNonZeroColor,
  StandardShaderSpecializationCache,
} from './standard-shader-specialization.js';
import type {
  KernelResourceKey,
  KernelStandardCameraInput,
  KernelStandardCompositeFrameInput,
  KernelStandardCustomShaderOptions,
  KernelStandardExternalSceneFrameInput,
  KernelStandardFrameInput,
  KernelStandardIncrementalFrameInput,
  KernelStandardLightInput,
  KernelStandardMaterialInput,
  KernelStandardMeshInput,
  KernelStandardPipelineFrame,
  KernelStandardPlanarCaptureInput,
  KernelStandardPointShadowState,
  KernelStandardRendererOptions,
  KernelStandardRenderObjectInput,
  KernelStandardSceneStats,
  KernelStandardShadowAtlasState,
  KernelStandardSubmeshInput,
  KernelStandardTextureInput,
  KernelStandardWitnessFrameResult,
  KernelUniformFallbackDraw,
} from './types.js';

export const MAX_KERNEL_LIGHTS = 48;
const VIEW_UBO_BYTES = 1536;
const SHADOW_VIEW_UBO_BYTES = 128;
const GPU_USAGE_VERTEX = 0x20;
const GPU_USAGE_COPY_DST = 0x08;

function materialRenderStateChanged(
  prev: KernelStandardMaterialInput,
  input: KernelStandardMaterialInput,
): boolean {
  return (
    prev.transparent !== input.transparent ||
    prev.alphaMode !== input.alphaMode ||
    prev.additive !== input.additive ||
    prev.queue !== input.queue ||
    prev.doubleSided !== input.doubleSided ||
    prev.cullMode !== input.cullMode ||
    prev.depthWrite !== input.depthWrite ||
    prev.depthTest !== input.depthTest ||
    prev.premultipliedAlpha !== input.premultipliedAlpha ||
    prev.noBlending !== input.noBlending ||
    prev.primitiveTopology !== input.primitiveTopology
  );
}

function materialBindingsChanged(
  existing: CachedMaterialRecord,
  input: KernelStandardMaterialInput,
  params: Float32Array,
  nextSpecKey: string,
): boolean {
  const prev = existing.input;
  return (
    prev.customShaderKey !== input.customShaderKey ||
    prev.customShadowShaderKey !== input.customShadowShaderKey ||
    existing.shaderSpecKey !== nextSpecKey ||
    materialRenderStateChanged(prev, input) ||
    prev.baseColorTextureKey !== input.baseColorTextureKey ||
    prev.normalTextureKey !== input.normalTextureKey ||
    prev.metallicRoughnessTextureKey !== input.metallicRoughnessTextureKey ||
    prev.emissiveTextureKey !== input.emissiveTextureKey ||
    prev.occlusionTextureKey !== input.occlusionTextureKey ||
    prev.samplerKey !== input.samplerKey ||
    existing.params.length !== params.length ||
    !customBindingsEqual(prev.customBindings, input.customBindings)
  );
}

export class KernelStandardSceneRenderer {
  readonly kernel: RenderKernelExecutionTarget;
  readonly supportsScene4Bgl: boolean;
  readonly supportsCompute: boolean;
  readonly supportsShaderF16: boolean;
  readonly headless: boolean;
  /** Shared double-buffered temporal history pool for SRP features (GTAO, TAA, Volumetric Fog, SSR). */
  readonly historyPool: TemporalHistoryPool;
  private readonly assets: KernelAssetApi;
  private readonly shadowMapSize: number;
  private readonly hdrFormat: GPUTextureFormat;
  private readonly outputFormat: GPUTextureFormat;
  private readonly uiOverlayStraight: boolean;
  private readonly defaultClearColor: readonly [number, number, number, number];
  private readonly defaultAmbientColor: readonly [number, number, number] | undefined;
  private shaderFloat16Requested: boolean;
  private readonly shaderSpec: StandardShaderSpecializationCache;

  private resources: StandardResources;

  private readonly meshes = new Map<KernelResourceKey, CachedMeshRecord>();
  private readonly textures = new Map<KernelResourceKey, TextureId>();
  private readonly externalTextureKeys = new Set<KernelResourceKey>();
  private readonly samplers = new Map<KernelResourceKey, SamplerId>();
  private readonly materials = new Map<KernelResourceKey, CachedMaterialRecord>();
  private readonly customShaders = new Map<KernelResourceKey, CachedCustomShaderRecord>();
  private readonly customShadowQueueByShader = new Map<number, number>();
  private customShadowQueueList: { readonly queue: number; readonly shaderId: ShaderProgramId }[] =
    [];
  private readonly pendingMaterialRebinds = new Set<KernelResourceKey>();
  private activeClipCaps = false;
  private readonly skinPalettes = new Map<
    KernelResourceKey,
    { offset: number; jointCount: number }
  >();
  private nextSkinJointOffset = 0;
  private readonly freeSkinRanges: { offset: number; jointCount: number }[] = [];
  private readonly recovery: KernelStandardRecoveryStore;
  readonly retainsForRecovery: boolean;
  private readonly formatMatchedShaders = new Map<string, ShaderProgramId>();
  private readonly pendingMipGenTextures: TextureId[] = [];
  private readonly visibleFallbackDraws: KernelUniformFallbackDraw[] = [];
  private readonly transparentFallbackDraws: KernelUniformFallbackDraw[] = [];
  private nextRenderObjectId = 1;
  private readonly sceneSources = new Map<string, KernelSceneSource>();
  private readonly objects = new KernelSceneObjects(() => this.allocateRenderObjectId());
  private readonly features: KernelRenderFeature<KernelStandardPipelineFrame>[] = [];
  private readonly graphCache = new KernelGraphCache<KernelStandardPipelineFrame>();

  private cachedShadowTextureId: TextureId | undefined;
  private cachedShadowAtlasDim = 0;
  private cachedShadowAtlasHeight = 0;
  private shadowCacheValid = false;
  private shadowAtlasRenderedOnce = false;
  private materialParamScratch = new Float32Array(MATERIAL_UBO_FLOATS + 64);
  private lastShadowCastersRevision = -1;
  private lastShadowCascadeCount = 0;
  private stagedPartitionDelta: SceneDeltaWriter | undefined;
  private stagedPartitionShadowChanged = false;
  private lastShadowLightIdx = -1;
  private readonly lastShadowVps: readonly Float32Array[] = Array.from(
    { length: MAX_SHADOW_SLOTS },
    () => new Float32Array(16),
  );
  private readonly lastShadowLayerMasks = new Uint32Array(MAX_SHADOW_SLOTS).fill(0xffff_ffff);
  private readonly lastShadowCascadeSplits = new Float32Array(4);
  private readonly cascadeLayerMasks = new Uint32Array(MAX_SHADOW_SLOTS).fill(0xffff_ffff);
  private shadowCacheHits = 0;
  private shadowCacheMisses = 0;
  private internalShadowCastersRevision = 0;
  private lastDirtyTransformCount = 0;
  private lastUpsertCount = 0;
  private lastRemoveCount = 0;
  private nextWitnessTicketId = 0x7fff_0001;

  private uiDynamicTexId: DynamicTextureId | undefined;
  private uiRevision = 0;
  private uiOverlayActive = false;
  private debugLineBuffer: BufferId | undefined;
  private debugLineCapacityBytes = 0;
  private debugLineVertexCount = 0;

  private framesSubmitted = 0;
  private readonly publication = new KernelScenePublication();
  private disposed = false;

  // Persistent zero-alloc UBO scratch views
  private readonly viewUniform = new KernelViewUniform(VIEW_UBO_BYTES);
  private readonly planarViewUniform = new KernelViewUniform(VIEW_UBO_BYTES);
  private readonly prevPlanarShadowVps: readonly Float32Array[] = Array.from(
    { length: MAX_SHADOW_SLOTS },
    () => new Float32Array(16),
  );
  private readonly prevPlanarShadowSplits = new Float32Array(4);
  private readonly planarSkyboxUboF32 = new Float32Array(28);
  private readonly planarSkyboxUboBytes: Uint8Array;
  private readonly cascadeVps: readonly Float32Array[] = Array.from(
    { length: MAX_SHADOW_SLOTS },
    () => new Float32Array(16),
  );
  private readonly cascadeCamPositions: readonly [number, number, number][] = Array.from(
    { length: MAX_SHADOW_SLOTS },
    () => [0, 10, 0] as [number, number, number],
  );
  private readonly cascadeViewUboF32: readonly Float32Array[] = Array.from(
    { length: MAX_SHADOW_SLOTS },
    () => new Float32Array(SHADOW_VIEW_UBO_BYTES / 4),
  );
  private readonly cascadeViewUboBytes: readonly Uint8Array[];
  private readonly shadowViewScratch = new Float32Array(16);
  private readonly shadowOrthoScratch = new Float32Array(16);
  private readonly csmRetained = createCsmRetainedState();
  private readonly csmScratch = createTexelSnappedCsmScratch();
  private readonly invViewProjScratch = new Float32Array(16);
  private readonly skyboxUboF32 = new Float32Array(28);
  private readonly skyboxUboBytes: Uint8Array;
  private readonly backgroundUboF32 = new Float32Array(4);
  private readonly backgroundUboBytes: Uint8Array;
  private readonly aoUboF32 = new Float32Array(24);
  private readonly aoUboBytes: Uint8Array;
  private readonly bloomUboF32 = new Float32Array(4);
  private readonly bloomUboBytes: Uint8Array;
  private readonly bloomBlurBank: BloomBlurUboBank = createBloomBlurUboBank();
  private readonly tonemapUboF32 = new Float32Array(TONEMAP_OUTPUT_UBO_FLOATS);
  private readonly tonemapUboBytes: Uint8Array;
  private readonly fxaaUboF32 = new Float32Array(4);
  private readonly fxaaUboBytes: Uint8Array;
  private readonly lensPost: LensPostResources;
  private activeLensPost: LensPostFrameHandles = EMPTY_LENS_POST_HANDLES;
  private readonly motionBlur: MotionBlurResources;
  private activeMotionBlur: MotionBlurFrameHandles = EMPTY_MOTION_BLUR_HANDLES;
  private readonly fallbackSceneUboF32 = new Float32Array(FALLBACK_SCENE_UBO_FLOATS);
  private readonly fallbackSceneUboBytes: Uint8Array;
  private readonly contactShadowUboF32 = new Float32Array(CONTACT_SHADOW_UBO_FLOATS);
  private readonly contactShadowUboBytes: Uint8Array;
  private fallbackSkinTexId: DynamicTextureId | undefined;
  private fallbackSkinTexRows = 0;
  private fallbackSkinRevision = 0;
  private fallbackSkinF32 = new Float32Array(64 * 16 * 16);
  private readonly fallbackSkinOffsets: number[] = [];
  private readonly fallbackSkinDedup = new Map<Float32Array, number>();

  private constructor(
    kernel: RenderKernelExecutionTarget,
    assets: KernelAssetApi,
    options: KernelStandardRendererOptions,
    resources: StandardResources,
    hdrFormat: GPUTextureFormat,
    outputFormat: GPUTextureFormat,
  ) {
    this.kernel = kernel;
    this.assets = assets;
    this.supportsScene4Bgl = resolveSupportsScene4Bgl(kernel);
    this.supportsCompute = resolveSupportsCompute(kernel);
    this.supportsShaderF16 = resolveSupportsShaderF16(kernel);
    this.shaderFloat16Requested = options.shaderFloat16 === true;
    this.shaderSpec = new StandardShaderSpecializationCache(
      assets,
      this.supportsScene4Bgl,
      hdrFormat,
      outputFormat,
      this.shaderFloat16Requested && this.supportsShaderF16,
    );
    this.shadowMapSize = Math.max(256, options.shadowMapSize ?? 1024);
    this.hdrFormat = hdrFormat;
    this.outputFormat = outputFormat;
    this.historyPool = new TemporalHistoryPool(assets);
    this.headless = options.headless === true;
    this.uiOverlayStraight = options.uiOverlayAlphaMode === 'straight';
    this.defaultClearColor = options.defaultClearColor ?? [0.05, 0.06, 0.08, 1];
    this.defaultAmbientColor = options.defaultAmbientColor;
    this.recovery = new KernelStandardRecoveryStore(options.retainForRecovery === true);
    this.retainsForRecovery = this.recovery.enabled;
    this.lensPost = new LensPostResources(assets, hdrFormat);
    this.motionBlur = new MotionBlurResources(assets, hdrFormat);

    this.resources = resources;

    this.cascadeViewUboBytes = this.cascadeViewUboF32.map(
      (f) => new Uint8Array(f.buffer, f.byteOffset, f.byteLength),
    );
    this.skyboxUboBytes = new Uint8Array(
      this.skyboxUboF32.buffer,
      this.skyboxUboF32.byteOffset,
      this.skyboxUboF32.byteLength,
    );
    this.planarSkyboxUboBytes = new Uint8Array(
      this.planarSkyboxUboF32.buffer,
      this.planarSkyboxUboF32.byteOffset,
      this.planarSkyboxUboF32.byteLength,
    );
    this.backgroundUboF32[0] = 1.0;
    this.backgroundUboBytes = new Uint8Array(
      this.backgroundUboF32.buffer,
      this.backgroundUboF32.byteOffset,
      this.backgroundUboF32.byteLength,
    );
    this.aoUboBytes = new Uint8Array(
      this.aoUboF32.buffer,
      this.aoUboF32.byteOffset,
      this.aoUboF32.byteLength,
    );
    this.bloomUboBytes = new Uint8Array(
      this.bloomUboF32.buffer,
      this.bloomUboF32.byteOffset,
      this.bloomUboF32.byteLength,
    );
    this.tonemapUboBytes = new Uint8Array(
      this.tonemapUboF32.buffer,
      this.tonemapUboF32.byteOffset,
      this.tonemapUboF32.byteLength,
    );
    this.fxaaUboBytes = new Uint8Array(
      this.fxaaUboF32.buffer,
      this.fxaaUboF32.byteOffset,
      this.fxaaUboF32.byteLength,
    );
    this.fallbackSceneUboBytes = new Uint8Array(
      this.fallbackSceneUboF32.buffer,
      this.fallbackSceneUboF32.byteOffset,
      this.fallbackSceneUboF32.byteLength,
    );
    this.contactShadowUboBytes = new Uint8Array(
      this.contactShadowUboF32.buffer,
      this.contactShadowUboF32.byteOffset,
      this.contactShadowUboF32.byteLength,
    );
  }

  static create(
    kernel: RenderKernelExecutionTarget,
    options: KernelStandardRendererOptions = {},
  ): Result<KernelStandardSceneRenderer, KernelError> {
    const assets = kernel.assets as KernelAssetApi | undefined;
    if (assets === undefined) {
      return kernelErr(
        'kernel-capability-unsupported',
        'KernelStandardSceneRenderer.create',
        'RenderKernelExecutionTarget with assets API',
        'pass a NativeRenderKernel, WasmRenderKernel, or WasmWgpuRenderKernel',
      );
    }
    const supports4Bgl = resolveSupportsScene4Bgl(kernel);
    const hdrFormat: GPUTextureFormat =
      options.hdrFormat ?? (supports4Bgl ? 'rgba16float' : 'rgba8unorm');
    const outputFormat: GPUTextureFormat = options.outputFormat ?? 'rgba8unorm';
    const uiStraight = options.uiOverlayAlphaMode === 'straight';
    const res = createStandardResources(assets, supports4Bgl, hdrFormat, outputFormat, uiStraight);
    if (!res.ok) return res;
    return ok(
      new KernelStandardSceneRenderer(kernel, assets, options, res.value, hdrFormat, outputFormat),
    );
  }

  allocateRenderObjectId(): RenderObjectId {
    return this.nextRenderObjectId++ as RenderObjectId;
  }

  /** True when the opt-in Class 2 half-precision shader path is enabled and backed by device `shader-f16`. */
  get useShaderF16(): boolean {
    return this.shaderFloat16Requested && this.supportsShaderF16;
  }

  /** Toggles the opt-in Class 2 half-precision shader path at runtime (re-specializing scene shaders on change). */
  setShaderFloat16(enabled: boolean): void {
    const nextReq = enabled === true;
    if (nextReq === this.shaderFloat16Requested) return;
    this.shaderFloat16Requested = nextReq;
    if (this.shaderSpec.setShaderFloat16(this.useShaderF16)) {
      this.rebuildSpecializedSceneMaterials();
    }
  }

  /** True when the backing kernel can execute SceneDelta + culls + frame encoding asynchronously. */
  get supportsPipelinedAsync(): boolean {
    return (
      this.supportsScene4Bgl &&
      typeof this.kernel.preparePipelinedRecorder === 'function' &&
      typeof this.kernel.submitPipelinedFrameAsync === 'function'
    );
  }

  /**
   * Commits any deferred partition `SceneDelta` synchronously to preserve strict FIFO ordering
   * before synchronous rendering, readback, clear, or a subsequent partitioned delta.
   */
  flushStagedSceneDelta(): Result<void, KernelError> {
    const staged = this.stagedPartitionDelta;
    if (staged === undefined) return ok(undefined);
    const shadowChanged = this.stagedPartitionShadowChanged;
    this.stagedPartitionDelta = undefined;
    this.stagedPartitionShadowChanged = false;
    if (!this.kernel.commitSceneDelta) return ok(undefined);
    const committed = this.kernel.commitSceneDelta(staged);
    if (!committed.ok) {
      this.publication.reject(staged);
      return committed;
    }
    this.publication.accept(staged);
    if (shadowChanged) {
      this.internalShadowCastersRevision++;
    }
    return ok(undefined);
  }

  /**
   * Creates an isolated `KernelSceneSource` partition sharing this renderer's Rust 4-BGL scene
   * store, `RenderObjectId` allocator, and monotonic `ScenePublication` revision sequence.
   */
  createSceneSource(namespace: string): Result<KernelSceneSource, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'KernelStandardSceneRenderer.createSceneSource',
        'live renderer',
        'renderer has been disposed',
      );
    }
    const clean = namespace.trim();
    if (clean.length === 0) {
      return kernelErr(
        'kernel-handle-invalid',
        'KernelStandardSceneRenderer.createSceneSource',
        'non-empty scene source namespace',
        'namespace must not be empty',
      );
    }
    if (this.sceneSources.has(clean)) {
      return kernelErr(
        'kernel-handle-invalid',
        'KernelStandardSceneRenderer.createSceneSource',
        'unique scene source namespace',
        `scene source '${clean}' already exists`,
      );
    }
    const source = new KernelSceneSource(clean, this.createSceneSourceHost());
    this.sceneSources.set(clean, source);
    return ok(source);
  }

  getSceneSource(namespace: string): KernelSceneSource | undefined {
    return this.sceneSources.get(namespace);
  }

  listSceneSources(): readonly string[] {
    return Array.from(this.sceneSources.keys());
  }

  allocateSkinRange(jointCount: number): number {
    const count = Math.max(1, jointCount | 0);
    for (let i = 0; i < this.freeSkinRanges.length; i++) {
      const range = this.freeSkinRanges[i];
      if (range !== undefined && range.jointCount >= count) {
        const offset = range.offset;
        if (range.jointCount === count) {
          this.freeSkinRanges.splice(i, 1);
        } else {
          range.offset += count;
          range.jointCount -= count;
        }
        return offset;
      }
    }
    const offset = this.nextSkinJointOffset;
    this.nextSkinJointOffset += count;
    return offset;
  }

  releaseSkinRange(offset: number, jointCount: number): void {
    const count = Math.max(1, jointCount | 0);
    if (offset < 0) return;
    if (offset + count === this.nextSkinJointOffset) {
      this.nextSkinJointOffset = offset;
      return;
    }
    this.freeSkinRanges.push({ offset, jointCount: count });
  }

  private createSceneSourceHost(): KernelSceneSourceHost {
    return {
      supportsScene4Bgl: this.supportsScene4Bgl,
      allocateRenderObjectId: () => this.allocateRenderObjectId(),
      allocateSkinRange: (jointCount) => this.allocateSkinRange(jointCount),
      releaseSkinRange: (offset, jointCount) => this.releaseSkinRange(offset, jointCount),
      getSceneRevision: () => this.publication.revision,
      bumpShadowCastersRevision: () => {
        this.internalShadowCastersRevision++;
      },
      markLodFadeUsed: () => {
        this.shaderSpec.markLodFadeUsed();
      },
      commitPartitionedDelta: (write, opts) => this.commitPartitionedDelta(write, opts),
      resolveObjectBinding: (meshKey, materialKey, skinKey) => {
        const mesh = this.meshes.get(meshKey);
        const mat = this.materials.get(materialKey);
        if (mesh === undefined || mat === undefined) return undefined;
        const namedSkin = skinKey !== undefined ? this.skinPalettes.get(skinKey) : undefined;
        return {
          meshId: mesh.meshId,
          materialId: this.resolveMaterialIdForMesh(mat, mesh.skinned),
          skinned: mesh.skinned,
          transparent: mat.transparent,
          masked: mat.masked,
          queue: mat.queue,
          boundsMin: mesh.boundsMin,
          boundsMax: mesh.boundsMax,
          skinSlotFromKey: namedSkin === undefined ? 0 : namedSkin.offset + 1,
        };
      },
      collectFallbackDrawForObject: (obj, meshKey, materialKey) =>
        collectUniformFallbackDraws(
          [{ ...obj, meshKey, materialKey }],
          this.meshes,
          this.materials,
          this.activeClipCaps,
        ).fallbackDraws[0],
      ensureMesh: (input) => this.ensureMesh(input),
      ensureTexture: (input) => this.ensureTexture(input),
      ensureSampler: (key, desc) => this.ensureSampler(key, desc),
      ensureMaterial: (input) => this.ensureMaterial(input),
      ensureMaterialWithParams: (input, params) => this.ensureMaterialWithParams(input, params),
      registerCustomShader: (key, code, opts) => this.registerCustomShader(key, code, opts),
      setSkinPalette: (skinKey, matrices, jointCount) =>
        this.setSkinPalette(skinKey, matrices, jointCount),
      removeMesh: (key) => this.removeMesh(key),
      removeMaterial: (key) => this.removeMaterial(key),
      removeTexture: (key) => this.removeTexture(key),
      removeSampler: (key) => {
        this.removeSampler(key);
      },
      unregisterSceneSource: (ns) => {
        this.sceneSources.delete(ns);
      },
    };
  }

  private commitPartitionedDelta(
    write: (writer: SceneDeltaWriter) => void,
    options?: {
      readonly elapsedSeconds?: number | undefined;
      readonly deltaSeconds?: number | undefined;
      readonly lights?: readonly KernelStandardLightInput[] | undefined;
      readonly shadowCastersChanged?: boolean | undefined;
      readonly deferCommit?: boolean | undefined;
    },
  ): Result<boolean, KernelError> {
    if (!this.supportsScene4Bgl) return ok(false);
    const kernel = this.kernel;
    if (!kernel.beginSceneDelta || !kernel.commitSceneDelta) return ok(false);
    const flushed = this.flushStagedSceneDelta();
    if (!flushed.ok) return flushed;
    const retry = this.publication.retry(kernel);
    if (retry) {
      if (!retry.ok) return retry;
      this.internalShadowCastersRevision++;
    }
    const writer = kernel.beginSceneDelta();
    this.publication.begin(writer, options?.elapsedSeconds, options?.deltaSeconds);
    write(writer);
    if (options?.lights !== undefined) {
      this.publication.lights(writer, options.lights);
    }
    if (writer.byteLength <= SCENE_DELTA_HEADER_BYTES) {
      return ok(false);
    }
    if (options?.deferCommit === true && this.supportsPipelinedAsync) {
      this.stagedPartitionDelta = writer;
      this.stagedPartitionShadowChanged = options.shadowCastersChanged === true;
      return ok(true);
    }
    const committed = kernel.commitSceneDelta(writer);
    if (!committed.ok) {
      this.publication.reject(writer);
      return committed;
    }
    this.publication.accept(writer);
    if (options?.shadowCastersChanged === true) {
      this.internalShadowCastersRevision++;
    }
    return ok(true);
  }

  registerFeature(
    feature: KernelRenderFeature<KernelStandardPipelineFrame>,
  ): Result<void, KernelError> {
    if (this.features.some((f) => f.name === feature.name)) {
      return kernelErr(
        'kernel-handle-invalid',
        'KernelStandardSceneRenderer.registerFeature',
        'unique feature name',
        `feature '${feature.name}' is already registered`,
      );
    }
    this.features.push(feature);
    this.graphCache.invalidate();
    return ok(undefined);
  }

  unregisterFeature(name: string): boolean {
    const idx = this.features.findIndex((f) => f.name === name);
    if (idx < 0) return false;
    this.features.splice(idx, 1);
    this.graphCache.invalidate();
    return true;
  }

  setFeatureEnabled(name: string, enabled: boolean): boolean {
    const idx = this.features.findIndex((f) => f.name === name);
    if (idx < 0) return false;
    const prev = this.features[idx];
    if (prev === undefined) return false;
    this.features[idx] = { ...prev, enabled };
    this.graphCache.invalidate();
    return true;
  }

  listFeatures(): readonly {
    readonly name: string;
    readonly stage: string;
    readonly enabled: boolean;
  }[] {
    return this.features.map((f) => ({
      name: f.name,
      stage: f.stage,
      enabled: f.enabled !== false,
    }));
  }

  ensureMesh(input: KernelStandardMeshInput): Result<MeshId, KernelError> {
    const existing = this.meshes.get(input.key);
    if (existing !== undefined) return ok(existing.meshId);
    const skinned = input.skinned === true;
    const stride = input.vertexStrideFloats ?? (skinned ? 20 : 12);
    const vertexCount = Math.floor(input.vertices.length / stride);
    const indexCount = input.indices?.length ?? 0;
    const isUint32Index = input.indices instanceof Uint32Array;
    const submeshes = (
      input.submeshes && input.submeshes.length > 0
        ? input.submeshes
        : [{ firstIndex: 0, indexCount, baseVertex: 0, firstVertex: 0, vertexCount }]
    ).map((s) => ({
      firstIndex: s.firstIndex ?? 0,
      indexCount: s.indexCount ?? indexCount,
      baseVertex: s.baseVertex ?? 0,
      firstVertex: s.firstVertex ?? 0,
      vertexCount: s.vertexCount ?? vertexCount,
    }));
    const vBytes = new Uint8Array(
      input.vertices.buffer,
      input.vertices.byteOffset,
      input.vertices.byteLength,
    );
    const iBytes =
      input.indices !== undefined
        ? new Uint8Array(input.indices.buffer, input.indices.byteOffset, input.indices.byteLength)
        : undefined;
    const res = this.assets.createMesh(
      {
        vertexLayoutId: skinned ? 2 : 1,
        vertexCount,
        indexCount,
        isUint32Index,
        topology: topologyToMeshCode(input.topology),
        submeshes,
        ...(input.label === undefined ? {} : { label: input.label }),
      },
      vBytes,
      iBytes,
    );
    if (!res.ok) return res;
    const bounds =
      input.boundsMin !== undefined && input.boundsMax !== undefined
        ? { min: input.boundsMin, max: input.boundsMax }
        : computeInterleavedBounds(input.vertices, stride);
    this.meshes.set(input.key, {
      meshId: res.value,
      skinned,
      indexCount,
      vertexCount,
      isUint32Index,
      submeshes,
      boundsMin: bounds.min,
      boundsMax: bounds.max,
    });
    this.recovery.saveMesh(input);
    return res;
  }

  ensureTexture(input: KernelStandardTextureInput): Result<TextureId, KernelError> {
    const existing = this.textures.get(input.key);
    if (existing !== undefined) return ok(existing);
    const cfg = resolveTextureUploadConfig(input);
    const res = this.assets.createTexture(
      {
        width: cfg.width,
        height: cfg.height,
        format: cfg.format,
        mipLevelCount: cfg.mipLevelCount,
        arrayLayerCount: cfg.arrayLayerCount,
        ...(input.dimension === undefined ? {} : { dimension: input.dimension }),
        ...(input.textureBindingViewDimension === undefined
          ? {}
          : { textureBindingViewDimension: input.textureBindingViewDimension }),
        usage: cfg.usage,
        ...(input.label === undefined ? {} : { label: input.label }),
      },
      cfg.payload,
    );
    if (!res.ok) return res;
    this.textures.set(input.key, res.value);
    this.recovery.saveTexture(input);
    if (cfg.shouldGenerateMips) {
      this.pendingMipGenTextures.push(res.value);
    }
    return res;
  }

  getSamplerId(key: KernelResourceKey): SamplerId | undefined {
    return this.samplers.get(key);
  }

  ensureSampler(key: KernelResourceKey, desc: KernelSamplerDesc): Result<SamplerId, KernelError> {
    const existing = this.samplers.get(key);
    if (existing !== undefined) return ok(existing);
    const res = this.assets.createSampler(desc);
    if (!res.ok) return res;
    this.samplers.set(key, res.value);
    this.recovery.saveSampler(key, desc);
    return res;
  }

  removeSampler(key: KernelResourceKey): boolean {
    const id = this.samplers.get(key);
    if (id === undefined) return false;
    this.assets.destroySampler(id);
    this.samplers.delete(key);
    this.recovery.deleteSampler(key);
    return true;
  }

  invalidateShadowCache(): void {
    this.shadowCacheValid = false;
    this.shadowAtlasRenderedOnce = false;
  }

  private buildCustomShaderPipelineOptions(
    options: KernelStandardCustomShaderOptions,
  ): Partial<Parameters<KernelAssetApi['registerShaderProgram']>[0]> {
    return {
      ...(options.depthStencil === undefined ? {} : { depthStencil: options.depthStencil }),
      ...(options.primitiveTopology === undefined
        ? {}
        : { primitiveTopology: options.primitiveTopology }),
      ...(options.blendMode === undefined ? {} : { blendMode: options.blendMode }),
      ...(options.blendState === undefined ? {} : { blendState: options.blendState }),
      ...(options.alphaToCoverage === undefined
        ? {}
        : { alphaToCoverage: options.alphaToCoverage }),
      ...(options.cullMode === undefined ? {} : { cullMode: options.cullMode }),
      ...(options.customMaterialLayout === undefined
        ? {}
        : { customMaterialLayout: options.customMaterialLayout }),
    };
  }

  private compileCustomShader(
    key: KernelResourceKey,
    code: string,
    options: KernelStandardCustomShaderOptions,
  ): Result<ShaderProgramId, KernelError> {
    const skinned = options.skinned === true;
    const isDepthOnly = options.colorFormats !== undefined && options.colorFormats.length === 0;
    const fragEntry = options.fragmentEntryPoint ?? (isDepthOnly ? undefined : 'fs_main');
    const colorFormats = options.colorFormats ?? [this.hdrFormat];
    const colorTargets =
      options.colorWrite === false && !isDepthOnly
        ? colorFormats.map((format) => ({ format, writeMask: 0 }))
        : undefined;
    const resolvedCode =
      options.customSurface !== undefined
        ? buildKernel4BglCustomSurfaceWgsl(options.customSurface, this.shaderSpec.sceneShaderCaps)
        : code;
    return this.assets.registerShaderProgram({
      code: resolvedCode,
      vertexEntryPoint: options.vertexEntryPoint ?? (isDepthOnly ? 'vs_shadow' : 'vs_main'),
      ...(fragEntry === undefined ? {} : { fragmentEntryPoint: fragEntry }),
      layoutFamilyId: LAYOUT_FAMILY_SCENE_4BGL,
      vertexBufferLayouts: skinned ? KERNEL_VERTEX_LAYOUT_SKINNED : KERNEL_VERTEX_LAYOUT_STANDARD,
      ...(colorTargets !== undefined ? { colorTargets } : { colorFormats }),
      depthFormat: options.depthStencil?.format ?? 'depth32float',
      ...this.buildCustomShaderPipelineOptions(options),
      label: options.label ?? `standard.custom.${String(key)}`,
    });
  }

  private assignCustomShadowQueue(
    customShadowShaderKey: KernelResourceKey | undefined,
    transparent = false,
  ): number | undefined {
    if (customShadowShaderKey === undefined) return undefined;
    const rec = this.customShaders.get(customShadowShaderKey);
    if (rec === undefined) return undefined;
    const mapKey = transparent ? -(rec.shaderId + 1) : rec.shaderId;
    const existing = this.customShadowQueueByShader.get(mapKey);
    if (existing !== undefined) return existing;
    const existingCount = this.customShadowQueueList.filter((e) =>
      transparent ? e.queue >= 3990 : e.queue < 3000,
    ).length;
    const nextQueue = (transparent ? 3990 : 2491) + existingCount;
    if (transparent ? nextQueue > 3999 : nextQueue > 2500) return undefined;
    this.customShadowQueueByShader.set(mapKey, nextQueue);
    this.customShadowQueueList = [
      ...this.customShadowQueueList,
      { queue: nextQueue, shaderId: rec.shaderId },
    ];
    return nextQueue;
  }

  registerCustomShader(
    key: KernelResourceKey,
    code: string,
    options: KernelStandardCustomShaderOptions = {},
  ): Result<ShaderProgramId, KernelError> {
    const existing = this.customShaders.get(key);
    if (existing !== undefined) {
      if (existing.code === code) return ok(existing.shaderId);
      return this.reloadCustomShader(key, code, options);
    }
    const res = this.compileCustomShader(key, code, options);
    if (!res.ok) return res;
    this.customShaders.set(key, {
      shaderId: res.value,
      skinned: options.skinned === true,
      code,
      options,
    });
    return res;
  }

  reloadCustomShader(
    key: KernelResourceKey,
    code: string,
    options?: KernelStandardCustomShaderOptions,
  ): Result<ShaderProgramId, KernelError> {
    const existing = this.customShaders.get(key);
    const mergedOpts = options ?? existing?.options ?? {};
    const res = this.compileCustomShader(key, code, mergedOpts);
    if (!res.ok) return res;
    const oldShaderId = existing?.shaderId;
    this.customShaders.set(key, {
      shaderId: res.value,
      skinned: mergedOpts.skinned === true,
      code,
      options: mergedOpts,
    });
    for (const [matKey, matRec] of this.materials) {
      if (matRec.input.customShaderKey !== key) continue;
      this.rebuildMaterialRecord(matKey, matRec, matRec.input, matRec.params);
    }
    if (oldShaderId !== undefined) {
      this.assets.destroyShaderProgram(oldShaderId);
    }
    return res;
  }

  private uploadExistingMaterialParams(materialId: MaterialId, paramBytes: Uint8Array): void {
    if (this.assets.updateMaterialParams !== undefined) {
      this.assets.updateMaterialParams(materialId, paramBytes);
      return;
    }
    if (
      this.supportsScene4Bgl &&
      this.kernel.beginSceneDelta !== undefined &&
      this.kernel.commitSceneDelta !== undefined
    ) {
      const writer = this.kernel.beginSceneDelta();
      writer.updateMaterialParams(materialId, 0, paramBytes);
      this.kernel.commitSceneDelta(writer);
    }
  }

  private resolveStandardPbrShader = (
    input: KernelStandardMaterialInput,
  ): ShaderProgramId | undefined => this.shaderSpec.resolveStandardPbrShader(input);

  private rebuildSpecializedSceneMaterials(): void {
    if (!this.supportsScene4Bgl) return;
    for (const [key, cs] of Array.from(this.customShaders.entries())) {
      if (cs.options.customSurface === undefined) continue;
      this.reloadCustomShader(key, cs.code, cs.options);
    }
    for (const [matKey, matRec] of this.materials) {
      if (matRec.input.customShaderKey !== undefined) continue;
      if (matRec.input.primitiveTopology !== undefined) continue;
      const nextKey = this.shaderSpec.computeMaterialSpecKey(matRec.input);
      if (matRec.shaderSpecKey === nextKey) continue;
      this.rebuildMaterialRecord(matKey, matRec, matRec.input, matRec.params);
    }
  }

  private syncSceneShaderSpecialization(
    input: {
      readonly camera: KernelStandardCameraInput;
      readonly lights?: readonly KernelStandardLightInput[] | undefined;
      readonly fog?: KernelStandardFrameInput['fog'] | undefined;
    },
    objects?: readonly KernelStandardRenderObjectInput[],
  ): void {
    if (this.shaderSpec.syncSceneCaps(input, objects, this.useShaderF16)) {
      this.rebuildSpecializedSceneMaterials();
    }
  }

  private rebuildMaterialRecord(
    key: KernelResourceKey,
    existing: CachedMaterialRecord,
    input: KernelStandardMaterialInput,
    params: Float32Array,
  ): Result<MaterialId, KernelError> {
    const isTrans =
      input.transparent === true || input.alphaMode === 'blend' || input.additive === true;
    const customShadowQueue = this.assignCustomShadowQueue(input.customShadowShaderKey, isTrans);
    const effectiveInput =
      customShadowQueue !== undefined && input.queue === undefined
        ? { ...input, queue: customShadowQueue }
        : input;
    const resolved = resolveNewMaterialSetup(
      effectiveInput,
      this.customShaders,
      this.textures,
      this.samplers,
      this.resources.materialPrograms,
      this.resolveStandardPbrShader,
    );
    const paramBytes = new Uint8Array(params.buffer, params.byteOffset, params.byteLength);
    const rebuilt = this.supportsScene4Bgl
      ? this.assets.createMaterial(resolved.desc, paramBytes)
      : ok(existing.materialId);
    if (!rebuilt.ok) return rebuilt;
    const prevId = existing.materialId;
    const prevSkinnedId = existing.skinnedMaterialId;
    const prevClipCapId = existing.clipCapMaterialId;
    const prevClipCapSkinnedId = existing.clipCapSkinnedMaterialId;
    existing.materialId = rebuilt.value;
    existing.skinnedMaterialId = undefined;
    existing.clipCapMaterialId = undefined;
    existing.clipCapSkinnedMaterialId = undefined;
    existing.shaderSpecKey = this.shaderSpec.computeMaterialSpecKey(input);
    existing.input = input;
    if (existing.params.length === params.length) {
      existing.params.set(params);
    } else {
      existing.params = new Float32Array(params);
    }
    updateCachedMaterialRecord(existing, input);
    this.recovery.updateMaterial(input, existing.params);
    if (this.supportsScene4Bgl) {
      if (prevId !== rebuilt.value) this.assets.destroyMaterial(prevId);
      if (prevSkinnedId !== undefined) this.assets.destroyMaterial(prevSkinnedId);
      if (prevClipCapId !== undefined) this.assets.destroyMaterial(prevClipCapId);
      if (prevClipCapSkinnedId !== undefined) this.assets.destroyMaterial(prevClipCapSkinnedId);
    }
    this.pendingMaterialRebinds.add(key);
    return rebuilt;
  }

  private createMaterialVariant(
    mat: CachedMaterialRecord,
    variantInput: KernelStandardMaterialInput,
  ): MaterialId | undefined {
    const resolved = resolveNewMaterialSetup(
      variantInput,
      this.customShaders,
      this.textures,
      this.samplers,
      this.resources.materialPrograms,
      this.resolveStandardPbrShader,
    );
    const bytes = new Uint8Array(mat.params.buffer, mat.params.byteOffset, mat.params.byteLength);
    const created = this.assets.createMaterial(resolved.desc, bytes);
    return created.ok ? created.value : undefined;
  }

  private resolveMaterialIdForMesh(mat: CachedMaterialRecord, meshSkinned: boolean): MaterialId {
    if (!this.supportsScene4Bgl) return mat.materialId;
    const needSkinned = meshSkinned && !mat.skinned;
    const needClipCap = this.activeClipCaps && isClipCapCandidate(mat);
    if (!needSkinned && !needClipCap) return mat.materialId;
    if (needSkinned && needClipCap) {
      if (mat.clipCapSkinnedMaterialId !== undefined) return mat.clipCapSkinnedMaterialId;
      const created = this.createMaterialVariant(mat, {
        ...mat.input,
        skinned: true,
        customShaderKey: undefined,
        cullMode: 'none',
        queue: mat.transparent ? mat.queue : 2460,
      });
      if (created !== undefined) mat.clipCapSkinnedMaterialId = created;
      return created ?? mat.materialId;
    }
    if (needClipCap) {
      if (mat.clipCapMaterialId !== undefined) return mat.clipCapMaterialId;
      const created = this.createMaterialVariant(mat, { ...mat.input, cullMode: 'none' });
      if (created !== undefined) mat.clipCapMaterialId = created;
      return created ?? mat.materialId;
    }
    if (mat.skinnedMaterialId !== undefined) return mat.skinnedMaterialId;
    const created = this.createMaterialVariant(mat, {
      ...mat.input,
      skinned: true,
      customShaderKey: undefined,
      queue: mat.transparent ? mat.queue : 2460,
    });
    if (created !== undefined) mat.skinnedMaterialId = created;
    return created ?? mat.materialId;
  }

  private syncClipCapsState(camera: KernelStandardCameraInput): void {
    const nextClipCaps = isCameraClipCapsActive(camera);
    if (nextClipCaps === this.activeClipCaps) return;
    this.activeClipCaps = nextClipCaps;
    for (const [key, mat] of this.materials) {
      if (isClipCapCandidate(mat)) this.pendingMaterialRebinds.add(key);
    }
  }

  private uploadAllMaterialVariantParams(mat: CachedMaterialRecord, bytes: Uint8Array): void {
    this.uploadExistingMaterialParams(mat.materialId, bytes);
    if (mat.skinnedMaterialId !== undefined) {
      this.uploadExistingMaterialParams(mat.skinnedMaterialId, bytes);
    }
    if (mat.clipCapMaterialId !== undefined) {
      this.uploadExistingMaterialParams(mat.clipCapMaterialId, bytes);
    }
    if (mat.clipCapSkinnedMaterialId !== undefined) {
      this.uploadExistingMaterialParams(mat.clipCapSkinnedMaterialId, bytes);
    }
  }

  ensureMaterial(input: KernelStandardMaterialInput): Result<MaterialId, KernelError> {
    const extraLen =
      input.extraParams !== undefined ? Math.ceil(input.extraParams.length / 4) * 4 : 0;
    const totalFloats = MATERIAL_UBO_FLOATS + extraLen;
    if (this.materialParamScratch.length < totalFloats) {
      this.materialParamScratch = new Float32Array(totalFloats);
    }
    const params = this.materialParamScratch.subarray(0, totalFloats);
    params.fill(0);
    packMaterialParams(input, params);
    return this.ensureMaterialWithParams(input, params);
  }

  /**
   * Fast path for per-frame TSL extra-parameter updates when standard PBR scalars and bindings
   * are unchanged, avoiding full material input construction and binding comparison.
   */
  updateMaterialExtraParams(key: KernelResourceKey, extraParams: Float32Array): boolean {
    const existing = this.materials.get(key);
    if (existing === undefined) return false;
    const dst = existing.params;
    const len = extraParams.length;
    if (MATERIAL_UBO_FLOATS + len > dst.length) return false;
    let changed = false;
    for (let i = 0; i < len; i++) {
      const next = extraParams[i] as number;
      if (dst[MATERIAL_UBO_FLOATS + i] !== next) {
        dst[MATERIAL_UBO_FLOATS + i] = next;
        changed = true;
      }
    }
    if (!changed) return true;
    this.recovery.updateMaterial(existing.input, dst);
    const bytes = new Uint8Array(dst.buffer, dst.byteOffset, dst.byteLength);
    this.uploadAllMaterialVariantParams(existing, bytes);
    return true;
  }

  ensureMaterialWithParams(
    input: KernelStandardMaterialInput,
    params: Float32Array,
  ): Result<MaterialId, KernelError> {
    const existing = this.materials.get(input.key);
    if (existing !== undefined) {
      const nextSpecKey = this.shaderSpec.computeMaterialSpecKey(input);
      if (materialBindingsChanged(existing, input, params, nextSpecKey)) {
        return this.rebuildMaterialRecord(input.key, existing, input, params);
      }
      if (!floatArraysEqual(existing.params, params)) {
        existing.params.set(params);
        existing.input = input;
        updateCachedMaterialRecord(existing, input);
        this.recovery.updateMaterial(input, existing.params);
        const bytes = new Uint8Array(
          existing.params.buffer,
          existing.params.byteOffset,
          existing.params.byteLength,
        );
        this.uploadAllMaterialVariantParams(existing, bytes);
      }
      return ok(existing.materialId);
    }

    const isTrans =
      input.transparent === true || input.alphaMode === 'blend' || input.additive === true;
    const customShadowQueue = this.assignCustomShadowQueue(input.customShadowShaderKey, isTrans);
    const effectiveInput =
      customShadowQueue !== undefined && input.queue === undefined
        ? { ...input, queue: customShadowQueue }
        : input;
    const resolved = resolveNewMaterialSetup(
      effectiveInput,
      this.customShaders,
      this.textures,
      this.samplers,
      this.resources.materialPrograms,
      this.resolveStandardPbrShader,
    );
    const paramCopy = new Float32Array(params.length);
    paramCopy.set(params);
    const paramBytes = new Uint8Array(paramCopy.buffer, paramCopy.byteOffset, paramCopy.byteLength);
    const matIdRes = this.supportsScene4Bgl
      ? this.assets.createMaterial(resolved.desc, paramBytes)
      : ok((this.materials.size + 1) as MaterialId);
    if (!matIdRes.ok) return matIdRes;

    this.materials.set(input.key, {
      materialId: matIdRes.value,
      shaderSpecKey: this.shaderSpec.computeMaterialSpecKey(input),
      input,
      params: paramCopy,
      transparent: resolved.transparent,
      masked: resolved.masked,
      unlit: resolved.unlit,
      skinned: resolved.skinned,
      queue: resolved.queue,
      baseColor: [input.baseColor[0], input.baseColor[1], input.baseColor[2], input.baseColor[3]],
      emissive: [input.emissive?.[0] ?? 0, input.emissive?.[1] ?? 0, input.emissive?.[2] ?? 0],
      roughness: input.roughness ?? 0.5,
      metallic: input.metallic ?? 0.0,
      baseColorTexId: resolved.baseColorTexId,
      normalTexId: resolved.normalTexId,
      metallicRoughnessTexId: resolved.metallicRoughnessTexId,
      emissiveTexId: resolved.emissiveTexId,
      occlusionTexId: resolved.occlusionTexId,
      samplerId: resolved.samplerId,
    });
    this.recovery.saveMaterial(input, paramCopy);
    return matIdRes;
  }

  get defaultWhiteTexture(): TextureId {
    return this.resources.defaultWhiteTexture;
  }

  get postSampler(): SamplerId {
    return this.resources.postSampler;
  }

  getMeshRecord(key: KernelResourceKey): Readonly<CachedMeshRecord> | undefined {
    return this.meshes.get(key);
  }

  getMaterialRecord(key: KernelResourceKey): Readonly<CachedMaterialRecord> | undefined {
    return this.materials.get(key);
  }

  getTextureId(key: KernelResourceKey): TextureId | undefined {
    return this.textures.get(key);
  }

  updateMeshVertices(
    key: KernelResourceKey,
    vertices: Float32Array,
    bounds?: Pick<CachedMeshRecord, 'boundsMin' | 'boundsMax'>,
    invalidateShadow = true,
  ): Result<boolean, KernelError> {
    const rec = this.meshes.get(key);
    if (rec === undefined || this.assets.updateMeshVertices === undefined) return ok(false);
    const bytes = new Uint8Array(vertices.buffer, vertices.byteOffset, vertices.byteLength);
    const res = this.assets.updateMeshVertices(rec.meshId, bytes);
    if (!res.ok) return res;
    if (bounds !== undefined) {
      rec.boundsMin = bounds.boundsMin;
      rec.boundsMax = bounds.boundsMax;
    }
    if (invalidateShadow) this.shadowCacheValid = false;
    return ok(true);
  }

  updateMeshIndices(
    key: KernelResourceKey,
    indexBytes: Uint8Array,
    byteOffset = 0,
  ): Result<boolean, KernelError> {
    const rec = this.meshes.get(key);
    if (rec === undefined || this.assets.updateMeshIndices === undefined) return ok(false);
    const res = this.assets.updateMeshIndices(rec.meshId, indexBytes, byteOffset);
    if (!res.ok) return res;
    this.shadowCacheValid = false;
    return ok(true);
  }

  updateMeshSubmeshes(
    key: KernelResourceKey,
    submeshes: readonly KernelStandardSubmeshInput[],
  ): Result<boolean, KernelError> {
    const rec = this.meshes.get(key);
    if (rec === undefined || this.assets.updateMeshSubmeshes === undefined) return ok(false);
    const normalized = submeshes.map((s) => ({
      firstIndex: s.firstIndex ?? 0,
      indexCount: s.indexCount ?? 0,
      baseVertex: s.baseVertex ?? 0,
      firstVertex: s.firstVertex ?? 0,
      vertexCount: s.vertexCount ?? rec.vertexCount,
    }));
    const res = this.assets.updateMeshSubmeshes(rec.meshId, normalized);
    if (!res.ok) return res;
    rec.submeshes = normalized;
    this.shadowCacheValid = false;
    return ok(true);
  }

  removeMesh(key: KernelResourceKey): boolean {
    const rec = this.meshes.get(key);
    if (rec === undefined) return false;
    this.assets.destroyMesh(rec.meshId);
    this.meshes.delete(key);
    this.recovery.deleteMesh(key);
    return true;
  }

  removeTexture(key: KernelResourceKey): boolean {
    const id = this.textures.get(key);
    if (id === undefined) return false;
    if (!this.externalTextureKeys.delete(key)) {
      this.assets.destroyTexture(id);
    }
    this.textures.delete(key);
    this.recovery.deleteTexture(key);
    return true;
  }

  /** Associates an externally owned GPU `TextureId` (such as an offscreen render target) with `key`. */
  registerExternalTexture(key: KernelResourceKey, textureId: TextureId): void {
    this.textures.set(key, textureId);
    this.externalTextureKeys.add(key);
  }

  /** Detaches an externally owned texture key without destroying the underlying GPU texture. */
  unregisterExternalTexture(key: KernelResourceKey): boolean {
    if (!this.externalTextureKeys.delete(key)) return false;
    return this.textures.delete(key);
  }

  private destroyMaterialVariants(mat: CachedMaterialRecord): void {
    this.assets.destroyMaterial(mat.materialId);
    if (mat.skinnedMaterialId !== undefined) this.assets.destroyMaterial(mat.skinnedMaterialId);
    if (mat.clipCapMaterialId !== undefined) this.assets.destroyMaterial(mat.clipCapMaterialId);
    if (mat.clipCapSkinnedMaterialId !== undefined) {
      this.assets.destroyMaterial(mat.clipCapSkinnedMaterialId);
    }
  }

  removeMaterial(key: KernelResourceKey): boolean {
    const rec = this.materials.get(key);
    if (rec === undefined) return false;
    if (this.supportsScene4Bgl) {
      this.destroyMaterialVariants(rec);
    }
    this.materials.delete(key);
    this.recovery.deleteMaterial(key);
    return true;
  }

  private hasAnySkinnedObject(): boolean {
    if (this.objects.skinned > 0) return true;
    for (const source of this.sceneSources.values()) {
      if (source.skinnedObjectCount > 0) return true;
    }
    // External scene owners manage objects outside `objects` / `sceneSources`.
    return this.objects.rows.size === 0 && this.sceneSources.size === 0;
  }

  setSkinJoints(slotOffset: number, jointMatrices: Float32Array): Result<void, KernelError> {
    if (this.hasAnySkinnedObject()) {
      this.shadowCacheValid = false;
    }
    if (this.assets.setSkinJoints === undefined) return ok(undefined);
    return this.assets.setSkinJoints(slotOffset, jointMatrices);
  }

  /**
   * Allocates or updates a named GPU skinning joint palette and returns its 1-based slot index
   * (`0` means unskinned), usable via `obj.skinKey` or `obj.skinSlot`.
   */
  setSkinPalette(
    skinKey: KernelResourceKey,
    matrices: Float32Array,
    jointCount = Math.floor(matrices.length / 16),
  ): number {
    if (jointCount <= 0) return 0;
    let entry = this.skinPalettes.get(skinKey);
    if (entry === undefined || entry.jointCount < jointCount) {
      entry = { offset: this.nextSkinJointOffset, jointCount };
      this.nextSkinJointOffset += jointCount;
      this.skinPalettes.set(skinKey, entry);
    }
    this.setSkinJoints(entry.offset, matrices.subarray(0, jointCount * 16));
    return entry.offset + 1;
  }

  setUiOverlayRgba(
    width: number,
    height: number,
    rgbaBytes: Uint8Array,
    revision?: number,
  ): Result<boolean, KernelError> {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (this.uiDynamicTexId === undefined) {
      const created = this.assets.createDynamicTexture({
        width: w,
        height: h,
        format: TEXTURE_FORMAT_RGBA8_UNORM as TextureFormatCode,
        label: 'standard.ui-overlay',
      });
      if (!created.ok) return created;
      this.uiDynamicTexId = created.value;
    }
    const rev = revision ?? this.uiRevision + 1;
    this.uiRevision = rev;
    const up = this.assets.uploadDynamicTexture(this.uiDynamicTexId, rev, w, h, rgbaBytes);
    if (!up.ok) return up;
    this.recovery.saveUiOverlay(w, h, rgbaBytes, rev);
    if (!this.uiOverlayActive) {
      this.uiOverlayActive = true;
      this.graphCache.invalidate();
    }
    return up;
  }

  clearUiOverlay(): void {
    this.recovery.clearUiOverlay();
    if (this.uiOverlayActive) {
      this.uiOverlayActive = false;
      this.graphCache.invalidate();
    }
  }

  setDebugLines(vertices: Float32Array | null): Result<void, KernelError> {
    if (vertices === null || vertices.length < 7) {
      this.recovery.saveDebugLines(null);
      if (this.debugLineVertexCount > 0) {
        this.debugLineVertexCount = 0;
        this.graphCache.invalidate();
      }
      return ok(undefined);
    }
    const bytes = new Uint8Array(vertices.buffer, vertices.byteOffset, vertices.byteLength);
    if (this.debugLineBuffer === undefined || bytes.byteLength > this.debugLineCapacityBytes) {
      if (this.debugLineBuffer !== undefined) this.assets.destroyBuffer(this.debugLineBuffer);
      const cap = Math.max(4096, bytes.byteLength * 2);
      const created = this.assets.createBuffer(
        { size: cap, usage: GPU_USAGE_VERTEX | GPU_USAGE_COPY_DST, label: 'standard.debug-lines' },
        bytes,
      );
      if (!created.ok) return created;
      this.debugLineBuffer = created.value;
      this.debugLineCapacityBytes = cap;
    } else {
      const w = this.assets.writeBuffer(this.debugLineBuffer, 0, bytes);
      if (!w.ok) return w;
    }
    this.recovery.saveDebugLines(vertices);
    const hadLines = this.debugLineVertexCount > 0;
    this.debugLineVertexCount = Math.floor(vertices.length / 7);
    if (!hadLines && this.debugLineVertexCount > 0) this.graphCache.invalidate();
    return ok(undefined);
  }

  clearDebugLines(): void {
    this.recovery.saveDebugLines(null);
    if (this.debugLineVertexCount > 0) {
      this.debugLineVertexCount = 0;
      this.graphCache.invalidate();
    }
  }

  private computeSingleCascadeMatrix(
    c: number,
    cascadeCount: number,
    light: KernelStandardLightInput,
    dir: readonly [number, number, number],
    up: readonly [number, number, number],
    target: readonly [number, number, number],
    baseDist: number,
    frustumRays: ReturnType<typeof extractCameraFrustumRays>,
    splits: readonly number[],
  ): Float32Array {
    const vpOut = this.cascadeVps[c] as Float32Array;
    const explicitVp = light.shadowCascadeVps?.[c] ?? (c === 0 ? light.shadowViewProj : undefined);
    const camPosOut = this.cascadeCamPositions[c] as [number, number, number];
    if (explicitVp !== undefined) {
      vpOut.set(explicitVp.subarray(0, 16), 0);
      const eye = light.shadowCascadePositions?.[c] ??
        light.position ?? [
          target[0] - dir[0] * baseDist,
          target[1] - dir[1] * baseDist,
          target[2] - dir[2] * baseDist,
        ];
      camPosOut[0] = eye[0];
      camPosOut[1] = eye[1];
      camPosOut[2] = eye[2];
      return vpOut;
    }
    if (frustumRays !== undefined) {
      const sliceNear = c === 0 ? 0.1 : (splits[c - 1] ?? 0.1);
      const sliceFar = splits[c] ?? baseDist;
      const sphere = fitFrustumSliceBoundingSphere(frustumRays, sliceNear, sliceFar);
      const pullback = Math.max(sphere.radius * 2.5, baseDist * 0.75);
      buildSnappedCascadeOrthoVp(
        [sphere.cx, sphere.cy, sphere.cz],
        sphere.radius,
        dir,
        up,
        pullback,
        this.shadowMapSize,
        this.shadowViewScratch,
        this.shadowOrthoScratch,
        vpOut,
        camPosOut,
      );
      return vpOut;
    }
    const scale = cascadeCount === 1 ? 1 : (c + 1) / cascadeCount;
    const halfExtent = baseDist * 0.5 * scale;
    camPosOut[0] = target[0] - dir[0] * baseDist;
    camPosOut[1] = target[1] - dir[1] * baseDist;
    camPosOut[2] = target[2] - dir[2] * baseDist;
    kernelMat4Ortho(
      -halfExtent,
      halfExtent,
      -halfExtent,
      halfExtent,
      0.5,
      baseDist * 2.5,
      this.shadowOrthoScratch,
    );
    kernelMat4LookAt(camPosOut, target, up, this.shadowViewScratch);
    kernelMat4Multiply(this.shadowOrthoScratch, this.shadowViewScratch, vpOut);
    return vpOut;
  }

  private computeCascadeShadowMatrices(
    camera: KernelStandardCameraInput,
    light: KernelStandardLightInput,
    tileDim: number,
  ): number {
    const cascadeCount = Math.max(1, Math.min(4, light.cascadeCount ?? 1));
    const rawDir = light.direction ?? [-0.5, -1.0, -0.3];
    const len = Math.hypot(rawDir[0], rawDir[1], rawDir[2]);
    const dx = len > 1e-5 ? rawDir[0] / len : 0;
    const dy = len > 1e-5 ? rawDir[1] / len : -1;
    const dz = len > 1e-5 ? rawDir[2] / len : 0;
    const hasExplicitVp =
      light.shadowViewProj !== undefined ||
      (light.shadowCascadeVps !== undefined && light.shadowCascadeVps.length > 0);
    if (
      !hasExplicitVp &&
      computeTexelSnappedCascades(
        camera,
        light,
        dx,
        dy,
        dz,
        tileDim,
        cascadeCount,
        this.cascadeVps,
        this.cascadeCamPositions,
        this.cascadeLayerMasks,
        this.cascadeViewUboF32,
        this.csmRetained,
        this.csmScratch,
      )
    ) {
      return cascadeCount;
    }
    const dir: readonly [number, number, number] = [dx, dy, dz];
    const target = light.shadowTarget ?? [0, 0, 0];
    const baseDist = Math.max(2, light.shadowDistance ?? 24);
    const up: readonly [number, number, number] = Math.abs(dir[1]) > 0.95 ? [0, 0, 1] : [0, 1, 0];
    const frustumRays =
      light.shadowTarget === undefined || cascadeCount > 1
        ? extractCameraFrustumRays(camera.viewProj, this.invViewProjScratch, camera.position)
        : undefined;
    const splits = computeCascadeSplitBounds(cascadeCount, baseDist, light.splitLambda);

    for (let c = 0; c < cascadeCount; c++) {
      this.cascadeLayerMasks[c] =
        (light.shadowCascadeLayerMasks?.[c] ?? light.shadowLayerMask ?? 0xffff_ffff) >>> 0;
      const vpOut = this.computeSingleCascadeMatrix(
        c,
        cascadeCount,
        light,
        dir,
        up,
        target,
        baseDist,
        frustumRays,
        splits,
      );
      const cUbo = this.cascadeViewUboF32[c] as Float32Array;
      cUbo.set(camera.viewProj, 0);
      cUbo.set(vpOut, 16);
    }
    return cascadeCount;
  }

  private computeSpotOrPointShadowMatrix(
    slot: number,
    camera: KernelStandardCameraInput,
    light: KernelStandardLightInput,
  ): void {
    this.cascadeLayerMasks[slot] = (light.shadowLayerMask ?? 0xffff_ffff) >>> 0;
    const vpOut = this.cascadeVps[slot] as Float32Array;
    const pos = light.position ?? [0, 5, 0];
    const camPos = this.cascadeCamPositions[slot] as [number, number, number];
    camPos[0] = pos[0];
    camPos[1] = pos[1];
    camPos[2] = pos[2];
    if (light.shadowViewProj !== undefined) {
      vpOut.set(light.shadowViewProj.subarray(0, 16), 0);
    } else {
      const dir = light.direction ?? [0, -1, 0];
      const dLen = Math.hypot(dir[0], dir[1], dir[2]);
      const dx = dLen > 1e-5 ? dir[0] / dLen : 0;
      const dy = dLen > 1e-5 ? dir[1] / dLen : -1;
      const dz = dLen > 1e-5 ? dir[2] / dLen : 0;
      const target: readonly [number, number, number] = light.shadowTarget ?? [
        pos[0] + dx,
        pos[1] + dy,
        pos[2] + dz,
      ];
      const up: readonly [number, number, number] = Math.abs(dy) > 0.95 ? [0, 0, 1] : [0, 1, 0];
      const outerCos = Math.max(-0.99, Math.min(0.99, light.outerConeCos ?? 0.5));
      const fov =
        light.kind === 'spot'
          ? Math.max(0.15, Math.min(Math.PI * 0.92, Math.acos(outerCos) * 2))
          : Math.PI * 0.65;
      const far = Math.max(
        2,
        light.shadowDistance ?? (light.range && light.range < 1e7 ? light.range : 40),
      );
      const near = Math.max(0.05, Math.min(far * 0.9, light.shadowNear ?? 0.25));
      kernelMat4Perspective(fov, 1.0, near, far, this.shadowOrthoScratch);
      kernelMat4LookAt(pos, target, up, this.shadowViewScratch);
      kernelMat4Multiply(this.shadowOrthoScratch, this.shadowViewScratch, vpOut);
    }
    const cUbo = this.cascadeViewUboF32[slot] as Float32Array;
    cUbo.set(camera.viewProj, 0);
    cUbo.set(vpOut, 16);
  }

  private computePointShadowFaces(
    baseSlot: number,
    camera: KernelStandardCameraInput,
    light: KernelStandardLightInput,
  ): {
    readonly near: number;
    readonly far: number;
    readonly pos: readonly [number, number, number];
  } {
    const pos = light.position ?? [0, 2, 0];
    const far = Math.max(
      1,
      light.shadowDistance ?? (light.range !== undefined && light.range < 1e7 ? light.range : 30),
    );
    const near = Math.max(0.05, Math.min(far * 0.5, light.shadowNear ?? 0.1));
    kernelMat4Perspective(Math.PI * 0.5, 1.0, near, far, this.shadowOrthoScratch);
    for (let f = 0; f < 6; f++) {
      const slot = baseSlot + f;
      this.cascadeLayerMasks[slot] = (light.shadowLayerMask ?? 0xffff_ffff) >>> 0;
      const face = POINT_CUBE_FACES[f] as (typeof POINT_CUBE_FACES)[number];
      const vpOut = this.cascadeVps[slot] as Float32Array;
      const camPos = this.cascadeCamPositions[slot] as [number, number, number];
      camPos[0] = pos[0];
      camPos[1] = pos[1];
      camPos[2] = pos[2];
      const target: readonly [number, number, number] = [
        pos[0] + face.dir[0],
        pos[1] + face.dir[1],
        pos[2] + face.dir[2],
      ];
      kernelMat4LookAt(pos, target, face.up, this.shadowViewScratch);
      kernelMat4Multiply(this.shadowOrthoScratch, this.shadowViewScratch, vpOut);
      const cUbo = this.cascadeViewUboF32[slot] as Float32Array;
      cUbo.set(camera.viewProj, 0);
      cUbo.set(vpOut, 16);
    }
    return { near, far, pos };
  }

  private computeShadowSlots(
    camera: KernelStandardCameraInput,
    lights: readonly KernelStandardLightInput[],
  ): {
    readonly dirIdx: number;
    readonly dirCascadeCount: number;
    readonly totalSlots: number;
    readonly atlas: ShadowAtlasLayout;
    readonly pointShadow: KernelStandardPointShadowState | undefined;
  } {
    if (!this.supportsScene4Bgl) {
      const dirIdx = lights.findIndex(
        (l) => l.kind === 'directional' && l.castShadow === true && lightHasNonZeroColor(l),
      );
      if (dirIdx < 0) {
        return {
          dirIdx: -1,
          dirCascadeCount: 1,
          totalSlots: 0,
          atlas: computeShadowAtlasLayout(1, false, this.shadowMapSize),
          pointShadow: undefined,
        };
      }
      const dirLight = lights[dirIdx] as KernelStandardLightInput;
      this.computeCascadeShadowMatrices(
        camera,
        { ...dirLight, cascadeCount: 1 },
        this.shadowMapSize,
      );
      return {
        dirIdx,
        dirCascadeCount: 1,
        totalSlots: 1,
        atlas: computeShadowAtlasLayout(1, false, this.shadowMapSize),
        pointShadow: undefined,
      };
    }
    const dirIdx = lights.findIndex(
      (l) => l.kind === 'directional' && l.castShadow === true && lightHasNonZeroColor(l),
    );
    let nonPointSlots = 0;
    let dirCascadeCount = 1;
    if (dirIdx >= 0) {
      const dirLight = lights[dirIdx] as KernelStandardLightInput;
      const approxSlots = Math.max(1, Math.min(4, dirLight.cascadeCount ?? 1));
      const tileDim =
        approxSlots > 1 ? Math.max(64, Math.floor(this.shadowMapSize / 2)) : this.shadowMapSize;
      nonPointSlots = this.computeCascadeShadowMatrices(camera, dirLight, tileDim);
      dirCascadeCount = nonPointSlots;
    }
    for (let i = 0; i < lights.length && nonPointSlots < 4; i++) {
      const l = lights[i] as KernelStandardLightInput;
      if (l.castShadow !== true || l.kind !== 'spot' || !lightHasNonZeroColor(l)) continue;
      const slot =
        l.cascadeCount !== undefined && l.cascadeCount >= 1 && l.cascadeCount <= 4
          ? l.cascadeCount - 1
          : nonPointSlots;
      if (slot < 4) {
        this.computeSpotOrPointShadowMatrix(slot, camera, l);
        if (slot + 1 > nonPointSlots) nonPointSlots = slot + 1;
      }
    }
    let totalSlots = nonPointSlots;
    let pointShadow: KernelStandardPointShadowState | undefined;
    for (let i = 0; i < lights.length; i++) {
      const l = lights[i] as KernelStandardLightInput;
      if (l.castShadow !== true || l.kind !== 'point' || !lightHasNonZeroColor(l)) continue;
      const baseSlot = totalSlots;
      const { near, far, pos } = this.computePointShadowFaces(baseSlot, camera, l);
      pointShadow = { lightIndex: i, baseSlot, position: pos, near, far };
      totalSlots += 6;
      break;
    }
    const atlas = computeShadowAtlasLayout(
      Math.max(1, totalSlots),
      pointShadow !== undefined,
      this.shadowMapSize,
    );
    return { dirIdx, dirCascadeCount, totalSlots, atlas, pointShadow };
  }

  private applyExplicitCascadeSplits(
    f: Float32Array,
    explicitSplits: readonly number[],
    maxDist: number,
    isMainView: boolean,
    useCachedShadowVps: boolean,
    cachedSplits: Float32Array,
  ): void {
    for (let c = 0; c < 3; c++) {
      const raw = explicitSplits[Math.min(c, explicitSplits.length - 1)] ?? maxDist;
      const val = Number.isFinite(raw) && raw > 0 ? raw : maxDist;
      if (isMainView && (!useCachedShadowVps || (this.lastShadowCascadeSplits[c] ?? 0) <= 0)) {
        this.lastShadowCascadeSplits[c] = val;
      }
      const cached = cachedSplits[c] ?? 0;
      f[80 + c] = useCachedShadowVps && cached > 0 ? cached : val;
    }
  }

  private packCascadeSplitsInto(
    view: KernelViewUniform,
    f: Float32Array,
    shadowLight: KernelStandardLightInput | undefined,
    camera: KernelStandardCameraInput,
    useCachedShadowVps: boolean,
    cachedSplitsOverride?: Float32Array,
  ): void {
    view.cascadeSplits(shadowLight, camera);
    const maxDist = Math.max(2, shadowLight?.shadowDistance ?? 24);
    const explicitSplits = shadowLight?.shadowCascadeSplits;
    const cachedSplits = cachedSplitsOverride ?? this.lastShadowCascadeSplits;
    const isMainView = view === this.viewUniform;
    if (explicitSplits !== undefined && explicitSplits.length > 0) {
      this.applyExplicitCascadeSplits(
        f,
        explicitSplits,
        maxDist,
        isMainView,
        useCachedShadowVps,
        cachedSplits,
      );
      return;
    }
    for (let c = 0; c < 3; c++) {
      if (isMainView) {
        this.lastShadowCascadeSplits[c] = f[80 + c] ?? maxDist * ((c + 1) * 0.25);
      } else if (useCachedShadowVps && (cachedSplits[c] ?? 0) > 0) {
        f[80 + c] = cachedSplits[c] as number;
      }
    }
  }

  private resolveShadowBiases(shadowLight: KernelStandardLightInput | undefined): {
    readonly shadowBias: number;
    readonly shadowNormalBias: number;
  } {
    const shadowBias =
      shadowLight?.shadowBias !== undefined && Number.isFinite(shadowLight.shadowBias)
        ? shadowLight.shadowBias
        : 0.0025;
    const shadowNormalBias =
      shadowLight?.shadowNormalBias !== undefined && Number.isFinite(shadowLight.shadowNormalBias)
        ? Math.max(0, shadowLight.shadowNormalBias)
        : 0.04;
    return { shadowBias, shadowNormalBias };
  }

  private packViewUniformsInto(
    view: KernelViewUniform,
    input: Omit<KernelStandardFrameInput, 'objects'>,
    hasShadowLight: boolean,
    shadowLightIdx: number,
    dirCascadeCount: number,
    atlas: ShadowAtlasLayout,
    pointShadow: KernelStandardPointShadowState | undefined,
    directTargetOutput: boolean,
    useCachedShadowVps = false,
    hasContactShadow = false,
    cachedVpsOverride?: readonly Float32Array[],
    cachedSplitsOverride?: Float32Array,
  ): void {
    const f = view.f32;
    view.begin(input.camera);
    f[103] = directTargetOutput ? (input.camera.exposure ?? 1.0) : 1.0;
    const activeCascadeVps = useCachedShadowVps
      ? (cachedVpsOverride ?? this.lastShadowVps)
      : this.cascadeVps;
    for (let c = 0; c < 4; c++) view.cascade(c, activeCascadeVps[c]);
    const shadowLight = shadowLightIdx >= 0 ? input.lights?.[shadowLightIdx] : undefined;
    this.packCascadeSplitsInto(
      view,
      f,
      shadowLight,
      input.camera,
      useCachedShadowVps,
      cachedSplitsOverride,
    );
    view.atlasGrid(atlas.cols, atlas.rows, 1 / atlas.width, 1 / atlas.height);
    const sky = input.skylight;
    const ambient = input.ambientColor ?? this.defaultAmbientColor;
    const { shadowBias, shadowNormalBias } = this.resolveShadowBiases(shadowLight);
    view.skylight(
      sky?.skyColor ?? ambient ?? DEFAULT_SKY,
      sky?.intensity ?? (ambient !== undefined ? 1.0 : 0.35),
      sky?.groundColor ?? sky?.skyColor ?? ambient ?? DEFAULT_GROUND,
      shadowBias,
      sky?.direction ?? [0, 1, 0],
    );
    view.lights(
      Math.min(input.lights.length, MAX_KERNEL_LIGHTS),
      hasShadowLight,
      shadowLightIdx >= 0 ? shadowLightIdx : 0xffff_ffff,
      dirCascadeCount,
    );
    view.fog(input.fog);
    packStandardViewTailUniforms(
      f,
      input,
      pointShadow,
      shadowNormalBias,
      shadowLight,
      hasContactShadow,
    );
  }

  private packViewUniforms(
    input: Omit<KernelStandardFrameInput, 'objects'>,
    hasShadowLight: boolean,
    shadowLightIdx: number,
    dirCascadeCount: number,
    atlas: ShadowAtlasLayout,
    pointShadow: KernelStandardPointShadowState | undefined,
    directTargetOutput: boolean,
    useCachedShadowVps = false,
    hasContactShadow = false,
  ): void {
    this.packViewUniformsInto(
      this.viewUniform,
      input,
      hasShadowLight,
      shadowLightIdx,
      dirCascadeCount,
      atlas,
      pointShadow,
      directTargetOutput,
      useCachedShadowVps,
      hasContactShadow,
    );
  }

  private packPostUniforms(
    input: Omit<KernelStandardFrameInput, 'objects'>,
    width: number,
    height: number,
  ): void {
    this.backgroundUboF32[0] =
      input.backgroundIntensity !== undefined && Number.isFinite(input.backgroundIntensity)
        ? Math.max(0, input.backgroundIntensity)
        : 1.0;
    if (input.skybox !== undefined) {
      kernelMat4Invert(input.camera.viewProj, this.invViewProjScratch);
      this.skyboxUboF32.set(this.invViewProjScratch, 0);
      this.skyboxUboF32[16] = input.skybox.zenithColor[0];
      this.skyboxUboF32[17] = input.skybox.zenithColor[1];
      this.skyboxUboF32[18] = input.skybox.zenithColor[2];
      this.skyboxUboF32[19] = input.skybox.intensity ?? 1.0;
      this.skyboxUboF32[20] = input.skybox.horizonColor[0];
      this.skyboxUboF32[21] = input.skybox.horizonColor[1];
      this.skyboxUboF32[22] = input.skybox.horizonColor[2];
      this.skyboxUboF32[23] = 0;
      const g = input.skybox.groundColor ?? input.skybox.horizonColor;
      this.skyboxUboF32[24] = g[0];
      this.skyboxUboF32[25] = g[1];
      this.skyboxUboF32[26] = g[2];
      this.skyboxUboF32[27] = 0;
    }
    if (input.camera.ao?.enabled === true) {
      const proj = input.camera.proj ?? input.camera.viewProj;
      kernelMat4Invert(proj, this.invViewProjScratch);
      this.aoUboF32.set(this.invViewProjScratch, 0);
      this.aoUboF32[16] = input.camera.ao.radius ?? 0.5;
      this.aoUboF32[17] = input.camera.ao.intensity ?? 1.0;
      this.aoUboF32[18] = 1 / Math.max(1, width);
      this.aoUboF32[19] = 1 / Math.max(1, height);
      this.aoUboF32[20] = Math.max(4, Math.min(16, input.camera.ao.samples ?? 8));
      this.aoUboF32[21] = 0.02;
      this.aoUboF32[22] = width;
      this.aoUboF32[23] = height;
    }
    this.bloomUboF32[0] = input.camera.bloom?.threshold ?? 1.0;
    this.bloomUboF32[1] = input.camera.bloom?.intensity ?? 0.65;
    this.bloomUboF32[2] = input.camera.bloom?.radius ?? 0.4;
    this.bloomUboF32[3] = Math.max(0, input.camera.bloom?.smoothWidth ?? 0.01);
    if (input.camera.bloom?.enabled === true) {
      updateBloomBlurStepSizes(this.bloomBlurBank, width, height);
    }

    packTonemapOutputUbo(
      this.tonemapUboF32,
      input.camera,
      tonemapModeToCode(input.camera.tonemap),
      input.camera.tonemap,
    );

    this.fxaaUboF32[0] = 1 / Math.max(1, width);
    this.fxaaUboF32[1] = 1 / Math.max(1, height);
    this.fxaaUboF32[2] = width;
    this.fxaaUboF32[3] = height;
  }

  private flushPendingMaterialRebinds(): void {
    if (this.pendingMaterialRebinds.size === 0) return;
    for (const tracked of this.objects.rows.values()) {
      if (!this.pendingMaterialRebinds.has(tracked.materialKey)) continue;
      const meshRec = this.meshes.get(tracked.meshKey);
      const matRec = this.materials.get(tracked.materialKey);
      if (meshRec === undefined || matRec === undefined) continue;
      const nextMatId = this.resolveMaterialIdForMesh(matRec, meshRec.skinned);
      if (tracked.materialId !== nextMatId) {
        tracked.materialId = nextMatId;
        this.objects.upserts.push(tracked);
      }
    }
    this.pendingMaterialRebinds.clear();
  }

  private encodeSnapshotDelta(input: KernelStandardFrameInput) {
    this.syncClipCapsState(input.camera);
    this.syncSceneShaderSpecialization(input, input.objects);
    const scene = this.objects;
    scene.begin();
    for (const obj of input.objects) this.syncObject(obj);
    scene.finishSnapshot();
    this.pendingMaterialRebinds.clear();
    return this.finishEncodedDelta(input);
  }

  private encodeIncrementalDelta(input: KernelStandardIncrementalFrameInput) {
    this.syncClipCapsState(input.camera);
    this.syncSceneShaderSpecialization(input, input.upserts);
    const scene = this.objects;
    scene.begin();
    if (input.removedEntityIds !== undefined) {
      for (const id of input.removedEntityIds) scene.remove(id);
    }
    if (input.upserts !== undefined) {
      for (const obj of input.upserts) this.syncObject(obj);
    }
    const {
      dirtyTransformEntityIds: ids,
      dirtyTransformMatrices: mats,
      dirtyTransformCount = 0,
    } = input;
    if (ids && mats) scene.moveBatch(ids, mats, dirtyTransformCount);
    this.flushPendingMaterialRebinds();
    return this.finishEncodedDelta(input);
  }

  private finishEncodedDelta(input: Omit<KernelStandardFrameInput, 'objects'>) {
    const scene = this.objects;
    this.lastDirtyTransformCount = scene.transforms.length;
    this.lastUpsertCount = scene.upserts.length;
    this.lastRemoveCount = scene.removed.length;
    const writer = this.kernel.beginSceneDelta?.();
    if (writer !== undefined) {
      this.publication.begin(writer, input.elapsedSeconds, input.deltaSeconds);
      scene.write(writer);
      this.publication.lights(writer, input.lights);
    }
    return {
      writer,
      hasDelta: writer !== undefined && writer.byteLength > SCENE_DELTA_HEADER_BYTES,
      hasTransparent: scene.transparent > 0,
      skinnedCount: scene.skinned,
      hasSceneEdits:
        scene.upserts.length > 0 ||
        scene.removed.length > 0 ||
        scene.transforms.length > 0 ||
        scene.skinned > 0,
    };
  }

  private syncSceneDelta(input: KernelStandardFrameInput): Result<
    {
      readonly hasTransparent: boolean;
      readonly skinnedCount: number;
      readonly fallbackDraws: readonly KernelUniformFallbackDraw[];
    },
    KernelError
  > {
    if (!this.supportsScene4Bgl) {
      return ok(
        collectUniformFallbackDraws(
          input.objects,
          this.meshes,
          this.materials,
          isCameraClipCapsActive(input.camera),
        ),
      );
    }

    const kernel = this.kernel;
    if (!kernel.beginSceneDelta || !kernel.commitSceneDelta) {
      return ok({ hasTransparent: false, skinnedCount: 0, fallbackDraws: [] });
    }
    const retry = this.publication.retry(kernel);
    if (retry) {
      if (!retry.ok) return retry;
      this.acceptObjectChanges();
    }
    const encoded = this.encodeSnapshotDelta(input);
    if (encoded.writer !== undefined && encoded.hasDelta) {
      const committed = kernel.commitSceneDelta(encoded.writer);
      if (!committed.ok) {
        this.publication.reject(encoded.writer);
        return committed;
      }
      this.publication.accept(encoded.writer);
    }
    this.acceptObjectChanges();
    return ok({
      hasTransparent: encoded.hasTransparent,
      skinnedCount: encoded.skinnedCount,
      fallbackDraws: [],
    });
  }

  private acceptObjectChanges(): void {
    const scene = this.objects;
    if (scene.upserts.length || scene.removed.length || scene.transforms.length || scene.skinned) {
      this.internalShadowCastersRevision++;
    }
  }

  private syncObjectDrawParams(
    row: ReturnType<KernelSceneObjects['update']>,
    obj: KernelStandardRenderObjectInput,
    skinSlot: number,
  ): void {
    const skinLocal = obj.skinInLocalSpace === true || obj.skinAffinePoint === true;
    const invChannels = encodeInvertedChannelMask(obj.lightingChannels);
    const paramX = obj.lodFade ?? 0;
    if (obj.drawParams !== undefined) {
      this.objects.updateParams(
        row,
        obj.drawParams,
        skinLocal ? 1 : (obj.drawParams[6] ?? 0),
        skinSlot || (obj.drawParams[7] ?? 0),
        invChannels,
        paramX,
      );
      return;
    }
    this.objects.updateParams(row, obj.tint, skinLocal ? 1 : 0, skinSlot, invChannels, paramX);
  }

  private syncObject(obj: KernelStandardRenderObjectInput): void {
    const mesh = this.meshes.get(obj.meshKey);
    const mat = this.materials.get(obj.materialKey);
    if (!mesh || !mat) return;
    const namedSkin = obj.skinKey !== undefined ? this.skinPalettes.get(obj.skinKey) : undefined;
    const skinSlot = obj.skinSlot ?? (namedSkin === undefined ? 0 : namedSkin.offset + 1);
    const baseQueue = obj.queue ?? mat.queue;
    const transparent = mat.transparent || baseQueue > 2500;
    const queue =
      mesh.skinned && !transparent
        ? mat.masked
          ? 2490
          : Math.max(2451, Math.min(2489, baseQueue))
        : baseQueue;
    const materialId = this.resolveMaterialIdForMesh(mat, mesh.skinned);
    const row = this.objects.update(
      obj,
      mesh.meshId,
      materialId,
      mesh,
      sceneObjectFlags(obj, transparent, mat.masked, obj.castShadow !== false && !transparent),
      queue,
      skinSlot,
      mesh.skinned && (skinSlot > 0 || queue === 2460),
    );
    this.syncObjectDrawParams(row, obj, skinSlot);
  }

  private ensurePersistentShadowTexture(
    atlasWidth: number,
    atlasHeight: number,
  ): Result<TextureId, KernelError> {
    if (
      this.cachedShadowTextureId !== undefined &&
      this.cachedShadowAtlasDim === atlasWidth &&
      this.cachedShadowAtlasHeight === atlasHeight
    ) {
      return ok(this.cachedShadowTextureId);
    }
    if (this.cachedShadowTextureId !== undefined) {
      this.assets.destroyTexture(this.cachedShadowTextureId);
      this.cachedShadowTextureId = undefined;
      this.shadowCacheValid = false;
      this.shadowAtlasRenderedOnce = false;
    }
    const created = this.assets.createTexture({
      width: atlasWidth,
      height: atlasHeight,
      format: TEXTURE_FORMAT_DEPTH32_FLOAT as TextureFormatCode,
      usage: GPU_TEX_TEXTURE_BINDING | GPU_TEX_RENDER_ATTACHMENT,
      label: 'standard.persistent-shadow-atlas',
    });
    if (!created.ok) return created;
    this.cachedShadowTextureId = created.value;
    this.cachedShadowAtlasDim = atlasWidth;
    this.cachedShadowAtlasHeight = atlasHeight;
    this.shadowCacheValid = false;
    this.shadowAtlasRenderedOnce = false;
    return created;
  }

  private hasValidShadowAtlasCache(shadowAtlasWidth: number, shadowAtlasHeight: number): boolean {
    return (
      this.shadowCacheValid &&
      this.cachedShadowTextureId !== undefined &&
      this.cachedShadowAtlasDim === shadowAtlasWidth &&
      this.cachedShadowAtlasHeight === shadowAtlasHeight
    );
  }

  private shadowCascadeMasksEqual(cascadeCount: number): boolean {
    for (let c = 0; c < cascadeCount; c++) {
      if (this.lastShadowLayerMasks[c] !== this.cascadeLayerMasks[c]) return false;
    }
    return true;
  }

  private shadowCascadeMasksCover(cascadeCount: number): boolean {
    for (let c = 0; c < cascadeCount; c++) {
      const req = (this.cascadeLayerMasks[c] ?? 0xffff_ffff) >>> 0;
      const cached = (this.lastShadowLayerMasks[c] ?? 0) >>> 0;
      if ((cached & req) !== req) return false;
    }
    return true;
  }

  private evaluateShadowCache(
    hasShadowLight: boolean,
    shadowLightIdx: number,
    cascadeCount: number,
    shadowAtlasWidth: number,
    shadowAtlasHeight: number,
    externalRev: number | undefined,
    skipShadowRender?: boolean,
  ): boolean {
    if (!hasShadowLight) return false;
    const atlasValid = this.hasValidShadowAtlasCache(shadowAtlasWidth, shadowAtlasHeight);
    const atlasRendered =
      this.shadowAtlasRenderedOnce &&
      this.cachedShadowTextureId !== undefined &&
      this.cachedShadowAtlasDim === shadowAtlasWidth &&
      this.cachedShadowAtlasHeight === shadowAtlasHeight &&
      this.lastShadowCascadeCount === cascadeCount;
    if (skipShadowRender === true && atlasRendered && this.shadowCascadeMasksCover(cascadeCount)) {
      this.shadowCacheHits += 1;
      return false;
    }
    const effectiveRev =
      externalRev === undefined
        ? this.internalShadowCastersRevision
        : (Math.imul(externalRev, 2654435761) ^ this.internalShadowCastersRevision) | 0;
    const isHit =
      atlasValid &&
      this.lastShadowLightIdx === shadowLightIdx &&
      this.lastShadowCascadeCount === cascadeCount &&
      this.lastShadowCastersRevision === effectiveRev &&
      this.shadowCascadeMasksEqual(cascadeCount) &&
      shadowMatricesEqual(this.lastShadowVps, this.cascadeVps, cascadeCount);
    if (isHit) {
      this.shadowCacheHits += 1;
      return false;
    }
    this.lastShadowLightIdx = shadowLightIdx;
    this.lastShadowCascadeCount = cascadeCount;
    this.lastShadowCastersRevision = effectiveRev;
    for (let c = 0; c < cascadeCount; c++) {
      (this.lastShadowVps[c] as Float32Array).set(this.cascadeVps[c] as Float32Array, 0);
      this.lastShadowLayerMasks[c] = this.cascadeLayerMasks[c] ?? 0xffff_ffff;
    }
    this.shadowCacheValid = true;
    this.shadowAtlasRenderedOnce = true;
    this.shadowCacheMisses += 1;
    return true;
  }

  private resolveFormatShaderSource(
    kind:
      | 'pbr'
      | 'normal'
      | 'depth'
      | 'envBg'
      | 'skybox'
      | 'fxaa'
      | 'presentBlit'
      | 'uiOverlay'
      | 'tonemapLut'
      | 'tonemapLinearLut',
  ): string {
    switch (kind) {
      case 'normal':
        return WGSL_KERNEL_4BGL_NORMAL;
      case 'depth':
        return WGSL_KERNEL_4BGL_DEPTH;
      case 'envBg':
        return WGSL_KERNEL_ENV_BACKGROUND;
      case 'skybox':
        return WGSL_KERNEL_SKYBOX;
      case 'fxaa':
        return WGSL_KERNEL_FXAA;
      case 'presentBlit':
        return WGSL_KERNEL_PRESENT_BLIT;
      case 'tonemapLut':
        return WGSL_KERNEL_TONEMAP_OUTPUT_LUT;
      case 'tonemapLinearLut':
        return WGSL_KERNEL_TONEMAP_LINEAR_LDR_LUT;
      case 'uiOverlay':
        return this.uiOverlayStraight ? WGSL_KERNEL_UI_OVERLAY_STRAIGHT : WGSL_KERNEL_UI_OVERLAY;
      default:
        return WGSL_KERNEL_4BGL_PBR;
    }
  }

  private getOrRegisterFormatShader(
    kind:
      | 'pbr'
      | 'normal'
      | 'depth'
      | 'envBg'
      | 'skybox'
      | 'fxaa'
      | 'presentBlit'
      | 'uiOverlay'
      | 'tonemapLut'
      | 'tonemapLinearLut',
    colorFormats: readonly GPUTextureFormat[],
  ): ShaderProgramId {
    const key = `${kind}:${colorFormats.join('+')}`;
    const existing = this.formatMatchedShaders.get(key);
    if (existing !== undefined) return existing;
    const code = this.resolveFormatShaderSource(kind);
    const isScene4Bgl = kind === 'pbr' || kind === 'normal' || kind === 'depth';
    const res = this.assets.registerShaderProgram({
      code,
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: isScene4Bgl ? LAYOUT_FAMILY_SCENE_4BGL : 0,
      ...(isScene4Bgl
        ? { vertexBufferLayouts: KERNEL_VERTEX_LAYOUT_STANDARD, depthFormat: 'depth32float' }
        : {}),
      ...(kind === 'uiOverlay' ? { blendMode: 'alpha' as const } : {}),
      colorFormats: [...colorFormats],
      label: `standard.fmt.${key}`,
    });
    if (!res.ok) return 0 as ShaderProgramId;
    this.formatMatchedShaders.set(key, res.value);
    return res.value;
  }

  private resolveOverrideShaderId(
    overrideMode: KernelStandardFrameInput['overrideMode'],
    directTargetOutput: boolean,
    colorFormats: readonly GPUTextureFormat[],
  ): ShaderProgramId | 0 {
    if (!this.supportsScene4Bgl) return 0;
    const matchesHdr = colorFormats.length === 1 && colorFormats[0] === this.hdrFormat;
    if (overrideMode === 'normal') {
      return matchesHdr
        ? this.resources.shaders.normalOverride
        : this.getOrRegisterFormatShader('normal', colorFormats);
    }
    if (overrideMode === 'depth') {
      return matchesHdr
        ? this.resources.shaders.depthOverride
        : this.getOrRegisterFormatShader('depth', colorFormats);
    }
    if (directTargetOutput && !matchesHdr && this.kernel.backendKind !== 'rust-wasm-rhi') {
      return this.getOrRegisterFormatShader('pbr', colorFormats);
    }
    return 0;
  }

  private resolveOutputTextureIds(
    input: Omit<KernelStandardFrameInput, 'objects'>,
  ): readonly TextureOrTempId[] {
    if (input.outputTextureIds !== undefined && input.outputTextureIds.length > 0) {
      return input.outputTextureIds;
    }
    return input.outputTextureId !== undefined ? [input.outputTextureId] : [];
  }

  private hasPostProcessingEnabled(input: Omit<KernelStandardFrameInput, 'objects'>): boolean {
    return (
      input.camera.ao?.enabled === true ||
      input.camera.sampleCount === 4 ||
      input.camera.bloom?.enabled === true ||
      input.camera.fxaa === true ||
      input.camera.outputEffects !== undefined ||
      input.skybox !== undefined
    );
  }

  private resolveDirectOutputConfig(input: Omit<KernelStandardFrameInput, 'objects'>): {
    readonly outputTextureIds: readonly TextureOrTempId[];
    readonly hasExternalOutputTarget: boolean;
    readonly directTargetOutput: boolean;
    readonly outputColorFormats: readonly GPUTextureFormat[];
  } {
    const outputTextureIds = this.resolveOutputTextureIds(input);
    const hasExternalOutputTarget = outputTextureIds.length > 0;
    const isSwapchainPreserve =
      !hasExternalOutputTarget &&
      !this.headless &&
      !this.hasPostProcessingEnabled(input) &&
      input.camera.clearColorOp === 'load';
    const isMultiOrDirectExternal =
      hasExternalOutputTarget &&
      (outputTextureIds.length > 1 ||
        input.outputDepthTextureId !== undefined ||
        input.outputTextureFormats !== undefined ||
        input.camera.clearColorOp === 'load' ||
        input.camera.clearDepthOp === 'load');
    const directTargetOutput = isMultiOrDirectExternal || isSwapchainPreserve;
    const outputColorFormats: readonly GPUTextureFormat[] =
      input.outputTextureFormats !== undefined && input.outputTextureFormats.length > 0
        ? input.outputTextureFormats
        : directTargetOutput && !hasExternalOutputTarget
          ? [this.outputFormat]
          : outputTextureIds.map(() => this.outputFormat);
    return { outputTextureIds, hasExternalOutputTarget, directTargetOutput, outputColorFormats };
  }

  renderFrame(input: KernelStandardFrameInput): Result<FrameSubmitReceipt, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'KernelStandardSceneRenderer.renderFrame',
        'live renderer',
        'renderer has been disposed',
      );
    }
    const syncRes = this.syncSceneDelta(input);
    if (!syncRes.ok) return syncRes;
    return this.renderPreparedFrame(
      input,
      syncRes.value.hasTransparent,
      syncRes.value.skinnedCount,
      syncRes.value.fallbackDraws,
    );
  }

  private aggregateSceneSourceState(
    baseHasTransparent: boolean,
    baseSkinnedCount: number,
    baseFallbackDraws: readonly KernelUniformFallbackDraw[] | undefined,
  ): {
    readonly hasTransparent: boolean;
    readonly skinnedCount: number;
    readonly fallbackDraws: readonly KernelUniformFallbackDraw[];
  } {
    let hasTransparent = baseHasTransparent || this.objects.transparent > 0;
    let skinnedCount = baseSkinnedCount + this.objects.skinned;
    let fallbackDraws: KernelUniformFallbackDraw[] | readonly KernelUniformFallbackDraw[] =
      baseFallbackDraws ?? [];
    for (const source of this.sceneSources.values()) {
      if (source.hasTransparent) hasTransparent = true;
      skinnedCount += source.skinnedObjectCount;
      if (!this.supportsScene4Bgl && source.fallbackDraws.length > 0) {
        if (fallbackDraws === baseFallbackDraws || fallbackDraws.length === 0) {
          fallbackDraws = [...fallbackDraws, ...source.fallbackDraws];
        } else {
          (fallbackDraws as KernelUniformFallbackDraw[]).push(...source.fallbackDraws);
        }
      }
    }
    return { hasTransparent, skinnedCount, fallbackDraws };
  }

  /**
   * Renders a frame whose `FXK1 SceneDelta` was already committed directly to `kernel`
   * by an external scene owner (such as `ThreeDirectSceneSink`), avoiding redundant object diffing.
   * Automatically aggregates any attached `KernelSceneSource` partitions into the same frame.
   */
  renderExternalSceneFrame(
    input: KernelStandardExternalSceneFrameInput,
  ): Result<FrameSubmitReceipt, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'KernelStandardSceneRenderer.renderExternalSceneFrame',
        'live renderer',
        'renderer has been disposed',
      );
    }
    this.syncSceneShaderSpecialization(input);
    const agg = this.aggregateSceneSourceState(
      input.hasTransparent,
      input.skinnedObjectCount ?? 0,
      input.fallbackDraws,
    );
    return this.renderPreparedFrame(input, agg.hasTransparent, agg.skinnedCount, agg.fallbackDraws);
  }

  /**
   * Non-blocking pipelined counterpart of `renderExternalSceneFrame`. Coalesces any staged
   * partition `SceneDelta` with frustum/shadow culls and recorded frame commands into a single
   * `submitPipelinedFrameAsync` FIFO handoff to the dedicated render thread.
   * Falls back to synchronous `renderPreparedFrame` whenever async pipelining is unsupported,
   * readback is requested, or uniform fallback draws are present.
   */
  private canUsePipelinedExternalAsync(
    input: KernelStandardExternalSceneFrameInput,
    fallbackDrawCount: number,
  ): boolean {
    if (!this.supportsPipelinedAsync || fallbackDrawCount > 0) return false;
    if (
      input.readbackTicketId !== undefined ||
      input.hdrReadbackTicketId !== undefined ||
      input.ldrReadbackTicketId !== undefined
    ) {
      return false;
    }
    const hasExtraWork =
      (input.snapshotCopies !== undefined && input.snapshotCopies.length > 0) ||
      (input.extraReadbacks !== undefined && input.extraReadbacks.length > 0);
    if (hasExtraWork) return false;
    return (
      this.kernel.preparePipelinedRecorder !== undefined &&
      this.kernel.submitPipelinedFrameAsync !== undefined
    );
  }

  private registerSnapshotCopyOrigins(copies: KernelStandardFrameInput['snapshotCopies']): void {
    if (copies === undefined) return;
    for (const c of copies) {
      setKernelCopyTextureOrigin(c.dstTextureId, c.srcX, c.srcY, c.dstX ?? 0, c.dstY ?? 0);
    }
  }

  submitExternalSceneFrameAsync(
    input: KernelStandardExternalSceneFrameInput,
  ): Result<FrameSubmitReceipt, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'KernelStandardSceneRenderer.submitExternalSceneFrameAsync',
        'live renderer',
        'renderer has been disposed',
      );
    }
    this.syncSceneShaderSpecialization(input);
    const agg = this.aggregateSceneSourceState(
      input.hasTransparent,
      input.skinnedObjectCount ?? 0,
      input.fallbackDraws,
    );
    const kernel = this.kernel;
    if (
      !this.canUsePipelinedExternalAsync(input, agg.fallbackDraws.length) ||
      kernel.preparePipelinedRecorder === undefined ||
      kernel.submitPipelinedFrameAsync === undefined
    ) {
      return this.renderPreparedFrame(
        input,
        agg.hasTransparent,
        agg.skinnedCount,
        agg.fallbackDraws,
      );
    }

    const stagedDelta = this.stagedPartitionDelta;
    const stagedShadow = this.stagedPartitionShadowChanged;
    this.stagedPartitionDelta = undefined;
    this.stagedPartitionShadowChanged = false;

    const width = Math.max(1, input.width | 0);
    const height = Math.max(1, input.height | 0);
    const hadShadowAtlasBeforeFrame = this.snapshotPrevShadowStateForPlanar(input.planarCaptures);
    const shadowRev = this.internalShadowCastersRevision + (stagedShadow ? 1 : 0);
    const prepRes = this.prepareFrameGraph(
      input,
      width,
      height,
      agg.hasTransparent,
      shadowRev,
      false,
    );
    if (!prepRes.ok) {
      if (stagedDelta !== undefined) this.publication.reject(stagedDelta);
      return prepRes;
    }
    const prepared = prepRes.value;
    const frameId = ++this.framesSubmitted;
    const rec = kernel.preparePipelinedRecorder(frameId, width, height);
    this.flushPendingMipGens(rec);

    const { culls, mainCullId, shadowCullIds, planarCullIds } = this.buildPipelinedCulls(
      prepared.sh.renderShadowPass,
      prepared.sh.cascadeCount,
      input.camera,
      input.skipScene4BglDraw === true,
      input.planarCaptures,
    );
    this.recordPlanarCapturePasses(rec, input, prepared, planarCullIds, hadShadowAtlasBeforeFrame);
    this.registerSnapshotCopyOrigins(input.snapshotCopies);
    const framePayload = this.buildPipelineFramePayload(
      input,
      rec,
      width,
      height,
      prepared,
      mainCullId,
      shadowCullIds,
      agg.skinnedCount,
      [],
    );
    prepared.graph.record(rec, framePayload);
    this.emitPostMipGens(rec, input.postMipGenTextureIds);

    const submitted = kernel.submitPipelinedFrameAsync(rec, {
      ...(stagedDelta !== undefined ? { delta: stagedDelta } : {}),
      culls,
    });
    if (!submitted.ok) {
      if (stagedDelta !== undefined) this.publication.reject(stagedDelta);
      return submitted;
    }
    if (stagedDelta !== undefined) this.publication.accept(stagedDelta);
    if (stagedShadow) this.internalShadowCastersRevision++;
    this.historyPool.advanceFrame();
    return ok(buildAsyncExternalReceipt(submitted.value, this.publication.revision));
  }

  /**
   * Renders a single unified frame across all committed `KernelSceneSource` partitions
   * (e.g. Native ECS + Three.js Direct) using one explicit camera/environment/post authority.
   */
  renderCompositeFrame(
    input: KernelStandardCompositeFrameInput,
  ): Result<FrameSubmitReceipt, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'KernelStandardSceneRenderer.renderCompositeFrame',
        'live renderer',
        'renderer has been disposed',
      );
    }
    this.syncClipCapsState(input.camera);
    this.syncSceneShaderSpecialization(input);
    const lightsCommit = this.commitPartitionedDelta(
      (writer) => {
        if (this.pendingMaterialRebinds.size === 0) return;
        for (const source of this.sceneSources.values()) {
          source.rebindMaterials(this.pendingMaterialRebinds, writer);
        }
        this.pendingMaterialRebinds.clear();
      },
      {
        elapsedSeconds: input.elapsedSeconds,
        deltaSeconds: input.deltaSeconds,
        lights: input.lights,
      },
    );
    if (!lightsCommit.ok) return lightsCommit;
    const normalizedInput = input.lights === undefined ? { ...input, lights: [] } : input;
    const agg = this.aggregateSceneSourceState(
      normalizedInput.hasTransparent === true,
      normalizedInput.skinnedObjectCount ?? 0,
      normalizedInput.fallbackDraws,
    );
    return this.renderPreparedFrame(
      normalizedInput,
      agg.hasTransparent,
      agg.skinnedCount,
      agg.fallbackDraws,
    );
  }

  private flushPendingMipGens(
    rec: ReturnType<RenderKernelExecutionTarget['beginFrame']> extends Result<infer R, KernelError>
      ? R
      : never,
  ): void {
    if (this.pendingMipGenTextures.length === 0) return;
    for (let i = 0; i < this.pendingMipGenTextures.length; i++) {
      rec.generateMips(this.pendingMipGenTextures[i] as TextureId);
    }
    this.pendingMipGenTextures.length = 0;
  }

  private emitPostMipGens(
    rec: ReturnType<RenderKernelExecutionTarget['beginFrame']> extends Result<infer R, KernelError>
      ? R
      : never,
    ids: readonly TextureId[] | undefined,
  ): void {
    if (ids === undefined || ids.length === 0) return;
    for (let i = 0; i < ids.length; i++) {
      rec.generateMips(ids[i] as TextureId);
    }
  }

  /**
   * Computes current-frame shadow matrices and ensures the persistent shadow atlas texture exists
   * so custom GLSL / hooked materials drawn in `standard-forward-opaque` can sample the same atlas.
   */
  prepareShadowAtlas(
    camera: KernelStandardCameraInput,
    lights: readonly KernelStandardLightInput[],
  ): KernelStandardShadowAtlasState | undefined {
    if (!this.supportsScene4Bgl) return undefined;
    const plan = this.computeShadowSlots(camera, lights);
    if (plan.totalSlots === 0) return undefined;
    const shTex = this.ensurePersistentShadowTexture(plan.atlas.width, plan.atlas.height);
    if (!shTex.ok) return undefined;
    return {
      textureId: shTex.value,
      cascadeCount: plan.totalSlots,
      atlasDim: plan.atlas.width,
      atlasWidth: plan.atlas.width,
      atlasHeight: plan.atlas.height,
      atlasCols: plan.atlas.cols,
      atlasRows: plan.atlas.rows,
      vps: this.cascadeVps,
      pointShadow: plan.pointShadow,
    };
  }

  private resolveShadowFrameSetup(input: Omit<KernelStandardFrameInput, 'objects'>): Result<
    {
      readonly shadowLightIdx: number;
      readonly dirCascadeCount: number;
      readonly hasShadowLight: boolean;
      readonly cascadeCount: number;
      readonly atlas: ShadowAtlasLayout;
      readonly pointShadow: KernelStandardPointShadowState | undefined;
      readonly cachedShadowTextureId: TextureId | undefined;
      readonly renderShadowPass: boolean;
    },
    KernelError
  > {
    const defaultAtlas = computeShadowAtlasLayout(1, false, this.shadowMapSize);
    if (this.supportsScene4Bgl && input.skipScene4BglDraw === true) {
      return ok({
        shadowLightIdx: -1,
        dirCascadeCount: 1,
        hasShadowLight: false,
        cascadeCount: 1,
        atlas: defaultAtlas,
        pointShadow: undefined,
        cachedShadowTextureId: undefined,
        renderShadowPass: false,
      });
    }
    const plan = this.computeShadowSlots(input.camera, input.lights ?? []);
    const hasShadowLight = plan.totalSlots > 0;
    const cascadeCount = Math.max(1, plan.totalSlots);
    let cachedShadowTextureId: TextureId | undefined;
    if (hasShadowLight) {
      const shTex = this.ensurePersistentShadowTexture(plan.atlas.width, plan.atlas.height);
      if (!shTex.ok) return shTex;
      cachedShadowTextureId = shTex.value;
    }
    const renderShadowPass = this.supportsScene4Bgl
      ? this.evaluateShadowCache(
          hasShadowLight,
          plan.dirIdx,
          cascadeCount,
          plan.atlas.width,
          plan.atlas.height,
          input.shadowCastersRevision,
          input.skipShadowRender,
        )
      : hasShadowLight && input.skipShadowRender !== true;
    return ok({
      shadowLightIdx: plan.dirIdx,
      dirCascadeCount: plan.dirCascadeCount,
      hasShadowLight,
      cascadeCount,
      atlas: plan.atlas,
      pointShadow: plan.pointShadow,
      cachedShadowTextureId,
      renderShadowPass,
    });
  }

  private selectFallbackDraws(
    draws: readonly KernelUniformFallbackDraw[],
    camera: KernelStandardCameraInput,
  ): void {
    const visible = this.visibleFallbackDraws;
    const transparent = this.transparentFallbackDraws;
    visible.length = 0;
    transparent.length = 0;
    const mask = camera.cullMask ?? 0xffff_ffff;
    for (const draw of draws) {
      if (((draw.layerMask ?? 0xffff_ffff) & mask) === 0) continue;
      (draw.transparent ? transparent : visible).push(draw);
    }
    const [x, y, z] = camera.position;
    const depth = (draw: KernelUniformFallbackDraw) =>
      quantizeDistSqU16(
        (draw.worldMatrix[12] as number) - x,
        (draw.worldMatrix[13] as number) - y,
        (draw.worldMatrix[14] as number) - z,
      );
    transparent.sort((a, b) => depth(b) - depth(a) || (a.entityOrder ?? 0) - (b.entityOrder ?? 0));
    for (const draw of transparent) visible.push(draw);
  }

  private resolveFrameShaders(
    input: Omit<KernelStandardFrameInput, 'objects'>,
    topology: KernelStandardGraphTopology,
    directTargetOutput: boolean,
    activeSceneFormats: readonly GPUTextureFormat[],
    forceWitnessRgba8: boolean,
    hasColorLut: boolean,
  ): KernelStandardPipelineFrame['shaders'] {
    let shaders: KernelStandardPipelineFrame['shaders'] = this.resources.shaders;
    if (directTargetOutput && activeSceneFormats[0] !== this.hdrFormat) {
      shaders = {
        ...shaders,
        envBackground: this.getOrRegisterFormatShader('envBg', [
          activeSceneFormats[0] ?? this.outputFormat,
        ]),
      };
    }
    if (forceWitnessRgba8 && this.outputFormat !== 'rgba8unorm') {
      shaders = {
        ...shaders,
        tonemapOutput: shaders.tonemapLdr,
        fxaaOutput: this.getOrRegisterFormatShader('fxaa', ['rgba8unorm']),
        presentBlitOutput: this.getOrRegisterFormatShader('presentBlit', ['rgba8unorm']),
        uiOverlayOutput: this.getOrRegisterFormatShader('uiOverlay', ['rgba8unorm']),
      };
    }
    if (directTargetOutput) return shaders;
    const hasLdrIntermediate =
      topology.fxaaEnabled ||
      this.features.some(
        (f) => f.enabled !== false && (f.stage === 'after-tonemap' || f.stage === 'post'),
      );
    return this.shaderSpec.resolvePostShaders(
      input,
      topology,
      shaders,
      this.tonemapUboF32,
      hasLdrIntermediate,
      forceWitnessRgba8,
      hasColorLut,
      this.useShaderF16,
    );
  }

  private prepareFrameGraph(
    input: Omit<KernelStandardFrameInput, 'objects'>,
    width: number,
    height: number,
    hasTransparent: boolean,
    shadowRevOverride: number | undefined,
    forceWitnessRgba8: boolean,
  ) {
    const shadowInput =
      shadowRevOverride !== undefined && input.shadowCastersRevision === undefined
        ? { ...input, shadowCastersRevision: shadowRevOverride }
        : input;
    const shadowSetupRes = this.resolveShadowFrameSetup(shadowInput);
    if (!shadowSetupRes.ok) return shadowSetupRes;
    const sh = shadowSetupRes.value;

    const directCfg = this.resolveDirectOutputConfig(input);
    const customOpaqueDraws = input.customOpaqueDraws ?? [];
    const customTransparentDraws = input.customTransparentDraws ?? [];
    const effectiveHasTransparent = hasTransparent || customTransparentDraws.length > 0;
    const activeSceneFormats = directCfg.directTargetOutput
      ? directCfg.outputColorFormats
      : [this.hdrFormat];
    const overrideShaderId = this.resolveOverrideShaderId(
      input.overrideMode,
      directCfg.directTargetOutput,
      activeSceneFormats,
    );

    const contactLight = directCfg.directTargetOutput
      ? undefined
      : resolveContactShadowLight(input);
    const hasContactShadow = contactLight !== undefined;
    if (hasContactShadow) {
      packContactShadowUniform(
        this.contactShadowUboF32,
        this.invViewProjScratch,
        input,
        contactLight,
      );
    }

    this.packViewUniforms(
      input,
      sh.hasShadowLight,
      sh.shadowLightIdx,
      sh.dirCascadeCount,
      sh.atlas,
      sh.pointShadow,
      directCfg.directTargetOutput,
      !sh.renderShadowPass && this.shadowAtlasRenderedOnce,
      hasContactShadow,
    );
    this.packPostUniforms(input, width, height);

    const effectiveOutputFormat: GPUTextureFormat = forceWitnessRgba8
      ? 'rgba8unorm'
      : this.outputFormat;
    const effectiveHeadless = forceWitnessRgba8 || this.headless;
    const { topology, topoKey } = buildStandardTopologyKey(
      input,
      {
        hdrFormat: this.hdrFormat,
        outputFormat: effectiveOutputFormat,
        headless: effectiveHeadless,
        supportsScene4Bgl: this.supportsScene4Bgl,
        supportsCompute: this.supportsCompute && this.hdrFormat === 'rgba16float',
        hasShadowLight: sh.hasShadowLight,
        shadowAtlasDim: sh.atlas.width,
        shadowAtlasHeight: sh.atlas.height,
        hasTransparent: effectiveHasTransparent,
        hasDebugLines: this.debugLineVertexCount > 0 && this.debugLineBuffer !== undefined,
        hasUiOverlay:
          !(directCfg.directTargetOutput && directCfg.hasExternalOutputTarget) &&
          this.uiOverlayActive &&
          this.uiDynamicTexId !== undefined,
        directTargetOutput: directCfg.directTargetOutput,
        outputColorFormats: directCfg.outputColorFormats,
        hasExternalOutputTarget: directCfg.hasExternalOutputTarget,
        hasExternalDepthTarget: input.outputDepthTextureId !== undefined,
        hasBackgroundTexture: input.backgroundTextureId !== undefined,
        hasStencil: input.stencilRef !== undefined,
        hasTransmission: input.camera.hasTransmission === true,
        hasContactShadow,
      },
      this.features,
    );
    const shaders = this.resolveFrameShaders(
      input,
      topology,
      directCfg.directTargetOutput,
      activeSceneFormats,
      forceWitnessRgba8,
      input.camera.colorLutTextureId !== undefined,
    );

    const graphRes = this.graphCache.getOrCompileLazy(
      'forgeax::kernel-standard',
      () => createKernelStandardPipeline(topology),
      this.features,
      width,
      height,
      topoKey,
    );
    if (!graphRes.ok) return graphRes;

    this.activeLensPost = this.lensPost.prepareFrame(
      input.camera,
      effectiveOutputFormat,
      topology.lensFlareConsumerKind ?? 'grade',
      topology.lensFlarePortable === true,
    );
    this.activeMotionBlur = this.motionBlur.prepareFrame(
      input.camera,
      width,
      height,
      topology.sampleCount === 4,
    );

    return ok({
      sh,
      directCfg,
      customOpaqueDraws,
      customTransparentDraws,
      effectiveHasTransparent,
      hasContactShadow,
      overrideShaderId,
      shaders,
      topology,
      graph: graphRes.value,
    });
  }

  private uploadFallbackSkinPalette(draws: readonly KernelUniformFallbackDraw[]): void {
    const offsets = this.fallbackSkinOffsets;
    offsets.length = draws.length;
    const dedup = this.fallbackSkinDedup;
    dedup.clear();
    let totalBones = 0;
    let hasSkinned = false;
    for (let i = 0; i < draws.length; i++) {
      const draw = draws[i] as KernelUniformFallbackDraw;
      if (draw.skinned !== true) {
        offsets[i] = 0;
        continue;
      }
      hasSkinned = true;
      const joints = draw.skinJoints;
      if (joints === undefined || joints.length < 16) {
        offsets[i] = 0;
        continue;
      }
      const existing = dedup.get(joints);
      if (existing !== undefined) {
        offsets[i] = existing;
        continue;
      }
      const boneCount = (joints.length / 16) | 0;
      const slot = totalBones + 1;
      dedup.set(joints, slot);
      offsets[i] = slot;
      const neededFloats = (totalBones + boneCount) * 16;
      if (this.fallbackSkinF32.length < neededFloats) {
        let nextBones = Math.max(1024, (this.fallbackSkinF32.length / 16) | 0);
        while (nextBones < totalBones + boneCount) nextBones *= 2;
        const nextBuf = new Float32Array(nextBones * 16);
        nextBuf.set(this.fallbackSkinF32.subarray(0, totalBones * 16), 0);
        this.fallbackSkinF32 = nextBuf;
      }
      this.fallbackSkinF32.set(joints.subarray(0, boneCount * 16), totalBones * 16);
      totalBones += boneCount;
    }
    if (!hasSkinned) return;
    // 256 texels wide = 64 mat4x4 bones per row (4 RGBA32F texels per bone).
    const rows = Math.max(16, Math.ceil(Math.max(1, totalBones) / 64 / 16) * 16);
    const totalTexFloats = rows * 64 * 16;
    if (this.fallbackSkinF32.length < totalTexFloats) {
      const nextBuf = new Float32Array(totalTexFloats);
      nextBuf.set(this.fallbackSkinF32.subarray(0, totalBones * 16), 0);
      this.fallbackSkinF32 = nextBuf;
    }
    if (this.fallbackSkinTexId === undefined) {
      const created = this.assets.createDynamicTexture({
        width: 256,
        height: rows,
        format: TEXTURE_FORMAT_RGBA32_FLOAT as TextureFormatCode,
        label: 'standard.fallback-skin-palette',
      });
      if (!created.ok) return;
      this.fallbackSkinTexId = created.value;
      this.fallbackSkinTexRows = rows;
    }
    if (totalBones > 0 || rows !== this.fallbackSkinTexRows) {
      this.fallbackSkinTexRows = rows;
      const rev = ++this.fallbackSkinRevision;
      const bytes = new Uint8Array(
        this.fallbackSkinF32.buffer,
        this.fallbackSkinF32.byteOffset,
        totalTexFloats * 4,
      );
      this.assets.uploadDynamicTexture(this.fallbackSkinTexId, rev, 256, rows, bytes);
    }
  }

  private buildPipelineFramePayload(
    input: Omit<KernelStandardFrameInput, 'objects'>,
    rec: import('../command-stream.js').FrameRecorder,
    width: number,
    height: number,
    prepared: Extract<
      ReturnType<KernelStandardSceneRenderer['prepareFrameGraph']>,
      { ok: true }
    >['value'],
    mainCullId: CullId,
    shadowCullIds: readonly CullId[],
    skinnedObjectCount: number,
    fallbackDraws: readonly KernelUniformFallbackDraw[],
  ): KernelStandardPipelineFrame {
    const vSlice = rec.writeUniform(this.viewUniform.bytes);
    const fallbackLighting = buildFallbackLightingPayload(input);
    if (!this.supportsScene4Bgl) {
      const shLight =
        prepared.sh.shadowLightIdx >= 0 ? input.lights?.[prepared.sh.shadowLightIdx] : undefined;
      packFallbackSceneUniform(this.fallbackSceneUboF32, input, this.defaultAmbientColor, {
        hasShadow: prepared.sh.hasShadowLight,
        shadowVp: this.cascadeVps[0],
        shadowMapSize: prepared.sh.atlas.width,
        shadowLight: shLight,
        hasContactMask: prepared.hasContactShadow,
      });
      this.uploadFallbackSkinPalette(fallbackDraws);
    }
    return {
      width,
      height,
      camera: input.camera,
      skybox: input.skybox,
      clearColor: input.camera.clearColor ?? this.defaultClearColor,
      clearColorOp: input.camera.clearColorOp ?? 'clear',
      clearDepthOp: input.camera.clearDepthOp ?? 'clear',
      viewUniformOffset: vSlice.offset,
      viewUniformLength: vSlice.length,
      mainCullId,
      shadowCullIds,
      cascadeCount: prepared.sh.cascadeCount,
      shadowMapSize: this.shadowMapSize,
      shadowAtlasCols: prepared.sh.atlas.cols,
      shadowAtlasRows: prepared.sh.atlas.rows,
      shadowTileDim: prepared.sh.atlas.tileDim,
      hasShadowLight: prepared.sh.hasShadowLight,
      renderShadowPass: prepared.sh.renderShadowPass,
      cachedShadowTextureId: prepared.sh.cachedShadowTextureId,
      backgroundTextureId: input.backgroundTextureId,
      backgroundUboBytes: this.backgroundUboBytes,
      envCubeTextureId: input.envCubeTextureId,
      skipScene4BglDraw: input.skipScene4BglDraw === true,
      stencilRef: input.stencilRef,
      sampleCount: prepared.topology.sampleCount ?? 1,
      hasTransparent: prepared.effectiveHasTransparent,
      skinnedObjectCount,
      supportsScene4Bgl: this.supportsScene4Bgl,
      postSampler: this.resources.postSampler,
      defaultMaterialSampler: this.resources.defaultMaterialSampler,
      defaultShadowSampler: this.resources.defaultShadowSampler,
      overrideShaderId: prepared.overrideShaderId,
      customOpaqueDraws: prepared.customOpaqueDraws,
      customTransparentDraws: prepared.customTransparentDraws,
      customShadowDraws: input.customShadowDraws ?? [],
      customShadowQueues: this.customShadowQueueList,
      shaders: prepared.shaders,
      defaultWhiteTexture: this.resources.defaultWhiteTexture,
      defaultFlatNormalTexture: this.resources.defaultFlatNormalTexture,
      defaultShadowTexture: this.resources.defaultShadowTexture,
      hasContactShadow: prepared.hasContactShadow,
      contactShadowUboBytes: this.contactShadowUboBytes,
      colorLutTextureId: input.camera.colorLutTextureId ?? (0 as TextureId),
      fallbackSceneUboBytes: this.fallbackSceneUboBytes,
      fallbackSkinTexId: this.fallbackSkinTexId,
      fallbackSkinOffsets: this.fallbackSkinOffsets,
      uiOverlayTexId: this.uiDynamicTexId,
      uiOverlayActive:
        !(prepared.directCfg.directTargetOutput && prepared.directCfg.hasExternalOutputTarget) &&
        this.uiOverlayActive,
      debugLineBuffer: this.debugLineBuffer,
      debugLineVertexCount: this.debugLineVertexCount,
      readbackTicketId: input.readbackTicketId,
      hdrReadbackTicketId: input.hdrReadbackTicketId,
      ldrReadbackTicketId: input.ldrReadbackTicketId,
      snapshotCopies: input.snapshotCopies,
      extraReadbacks: input.extraReadbacks,
      outputTextureId: prepared.directCfg.outputTextureIds[0],
      outputTextureIds: prepared.directCfg.outputTextureIds,
      outputColorLayer: input.outputColorLayer ?? 0,
      outputColorMipLevel: input.outputColorMipLevel ?? 0,
      outputDepthTextureId: input.outputDepthTextureId,
      fallbackDraws,
      ...fallbackLighting,
      cascadeVps: this.cascadeVps,
      cascadeViewUboBytes: this.cascadeViewUboBytes,
      skyboxUboBytes: this.skyboxUboBytes,
      aoUboBytes: this.aoUboBytes,
      bloomUboBytes: this.bloomUboBytes,
      bloomBlurUboBytes: this.bloomBlurBank.bytes,
      tonemapUboBytes: this.tonemapUboBytes,
      fxaaUboBytes: this.fxaaUboBytes,
      lensPost: this.activeLensPost,
      motionBlur: this.activeMotionBlur,
      shadowBindSet: 0,
      lights: input.lights,
      gbufferNormalMode: input.gbufferNormalMode,
      renderScale: prepared.topology.renderScale,
      deltaSeconds: input.deltaSeconds,
      elapsedSeconds: input.elapsedSeconds,
      userData: input.userData,
      recorder: rec,
    };
  }

  private renderPreparedFrame(
    input: Omit<KernelStandardFrameInput, 'objects'>,
    hasTransparent: boolean,
    skinnedObjectCount: number,
    fallbackDraws: readonly KernelUniformFallbackDraw[],
    forceWitnessRgba8 = false,
  ): Result<FrameSubmitReceipt, KernelError> {
    const flushed = this.flushStagedSceneDelta();
    if (!flushed.ok) return flushed;
    const width = Math.max(1, input.width | 0);
    const height = Math.max(1, input.height | 0);

    if (!this.supportsScene4Bgl) {
      this.selectFallbackDraws(fallbackDraws, input.camera);
      fallbackDraws = this.visibleFallbackDraws;
      hasTransparent = this.transparentFallbackDraws.length > 0;
    }

    const hadShadowAtlasBeforeFrame = this.snapshotPrevShadowStateForPlanar(input.planarCaptures);
    const prepRes = this.prepareFrameGraph(
      input,
      width,
      height,
      hasTransparent,
      undefined,
      forceWitnessRgba8,
    );
    if (!prepRes.ok) return prepRes;
    const prepared = prepRes.value;

    const frameId = ++this.framesSubmitted;
    const recRes = this.kernel.beginFrame(frameId, width, height);
    if (!recRes.ok) return recRes;
    const rec = recRes.value;
    this.flushPendingMipGens(rec);

    const skip4Bgl = input.skipScene4BglDraw === true;
    const cullsRes = skip4Bgl
      ? ok({
          mainCullId: 1 as CullId,
          shadowCullIds: [] as readonly CullId[],
          planarCullIds: [] as readonly CullId[],
        })
      : runStandardFrameCulls(
          this.kernel,
          this.supportsScene4Bgl,
          prepared.sh.renderShadowPass,
          prepared.sh.cascadeCount,
          this.cascadeVps,
          this.cascadeCamPositions,
          this.cascadeLayerMasks,
          input.camera,
          input.planarCaptures,
        );
    if (!cullsRes.ok) return cullsRes;

    this.recordPlanarCapturePasses(
      rec,
      input,
      prepared,
      cullsRes.value.planarCullIds,
      hadShadowAtlasBeforeFrame,
    );
    if (input.snapshotCopies !== undefined) {
      for (const c of input.snapshotCopies) {
        setKernelCopyTextureOrigin(c.dstTextureId, c.srcX, c.srcY, c.dstX ?? 0, c.dstY ?? 0);
      }
    }
    const framePayload = this.buildPipelineFramePayload(
      input,
      rec,
      width,
      height,
      prepared,
      cullsRes.value.mainCullId,
      cullsRes.value.shadowCullIds,
      skinnedObjectCount,
      fallbackDraws,
    );
    prepared.graph.record(rec, framePayload);
    this.emitPostMipGens(rec, input.postMipGenTextureIds);
    const receipt = this.kernel.submitFrame(rec);
    if (receipt.ok) {
      this.historyPool.advanceFrame();
    }
    return receipt;
  }

  private snapshotPrevShadowStateForPlanar(
    planarCaptures: readonly KernelStandardPlanarCaptureInput[] | undefined,
  ): boolean {
    const hadShadow = this.shadowAtlasRenderedOnce;
    if (hadShadow && planarCaptures !== undefined && planarCaptures.length > 0) {
      for (let c = 0; c < 4; c++) {
        (this.prevPlanarShadowVps[c] as Float32Array).set(this.lastShadowVps[c] as Float32Array, 0);
        this.prevPlanarShadowSplits[c] = this.lastShadowCascadeSplits[c] ?? 0;
      }
    }
    return hadShadow;
  }

  private recordPlanarCaptureBackground(
    rec: FrameRecorder,
    input: Omit<KernelStandardFrameInput, 'objects'>,
    cap: KernelStandardPlanarCaptureInput,
    capW: number,
    capH: number,
  ): 'clear' | 'load' {
    if (input.backgroundTextureId !== undefined) {
      const bgShader =
        cap.outputFormat === this.hdrFormat
          ? this.resources.shaders.envBackground
          : this.getOrRegisterFormatShader('envBg', [cap.outputFormat]);
      const bgU = rec.writeUniform(this.backgroundUboBytes);
      const bgSet = rec
        .beginBindingSet()
        .bindTexture(0, input.backgroundTextureId)
        .bindSampler(1, this.resources.postSampler)
        .bindUniformSlice(2, bgU.offset, bgU.length)
        .finish();
      rec.beginRenderPass({
        colorAttachments: [
          {
            texture: cap.outputTextureId,
            loadOp: 'clear',
            storeOp: 'store',
            clearColor: [0, 0, 0, 1],
          },
        ],
      });
      rec.setViewport(0, 0, capW, capH, 0, 1);
      rec.setScissor(0, 0, capW, capH);
      rec.drawFullscreen(bgShader, bgSet);
      rec.endRenderPass();
      return 'load';
    }
    if (input.skybox !== undefined) {
      kernelMat4Invert(cap.camera.viewProj, this.invViewProjScratch);
      this.planarSkyboxUboF32.set(this.invViewProjScratch, 0);
      this.planarSkyboxUboF32[16] = input.skybox.zenithColor[0];
      this.planarSkyboxUboF32[17] = input.skybox.zenithColor[1];
      this.planarSkyboxUboF32[18] = input.skybox.zenithColor[2];
      this.planarSkyboxUboF32[19] = input.skybox.intensity ?? 1.0;
      this.planarSkyboxUboF32[20] = input.skybox.horizonColor[0];
      this.planarSkyboxUboF32[21] = input.skybox.horizonColor[1];
      this.planarSkyboxUboF32[22] = input.skybox.horizonColor[2];
      this.planarSkyboxUboF32[23] = 0;
      const g = input.skybox.groundColor ?? input.skybox.horizonColor;
      this.planarSkyboxUboF32[24] = g[0];
      this.planarSkyboxUboF32[25] = g[1];
      this.planarSkyboxUboF32[26] = g[2];
      this.planarSkyboxUboF32[27] = 0;
      const skyShader =
        cap.outputFormat === this.hdrFormat
          ? this.resources.shaders.skybox
          : this.getOrRegisterFormatShader('skybox', [cap.outputFormat]);
      const skySlice = rec.writeUniform(this.planarSkyboxUboBytes);
      const skySet = rec
        .beginBindingSet()
        .bindUniformSlice(0, skySlice.offset, skySlice.length)
        .finish();
      rec.beginRenderPass({
        colorAttachments: [
          {
            texture: cap.outputTextureId,
            loadOp: 'clear',
            storeOp: 'store',
            clearColor: [0, 0, 0, 1],
          },
        ],
      });
      rec.setViewport(0, 0, capW, capH, 0, 1);
      rec.setScissor(0, 0, capW, capH);
      rec.drawFullscreen(skyShader, skySet);
      rec.endRenderPass();
      return 'load';
    }
    return cap.clearColorOp ?? cap.camera.clearColorOp ?? 'clear';
  }

  private buildPlanarExtraBindings(
    rec: FrameRecorder,
    capHasShadow: boolean,
    cachedShadowTextureId: TextureOrTempId | undefined,
    envCubeTextureId: TextureOrTempId | undefined,
  ): BindingSetId | 0 {
    if (!capHasShadow && envCubeTextureId === undefined) return 0;
    const b = rec.beginBindingSet();
    if (capHasShadow && cachedShadowTextureId !== undefined) {
      b.bindTexture(0, cachedShadowTextureId);
    }
    if (envCubeTextureId !== undefined) {
      b.bindTexture(1, envCubeTextureId);
    }
    return b.finish();
  }

  private recordSinglePlanarCapture(
    rec: FrameRecorder,
    input: Omit<KernelStandardFrameInput, 'objects'>,
    prepared: Extract<
      ReturnType<KernelStandardSceneRenderer['prepareFrameGraph']>,
      { ok: true }
    >['value'],
    cap: KernelStandardPlanarCaptureInput,
    cullId: CullId,
    hadShadowAtlasBeforeFrame: boolean,
    customBuckets: number,
  ): void {
    const DRAW_FLAG_SORT_BY_QUEUE = 1 << 3;
    const capW = Math.max(1, cap.width | 0);
    const capH = Math.max(1, cap.height | 0);
    const capHasShadow =
      prepared.sh.hasShadowLight &&
      hadShadowAtlasBeforeFrame &&
      prepared.sh.cachedShadowTextureId !== undefined;
    const capFrameInput: Omit<KernelStandardFrameInput, 'objects'> = {
      ...input,
      width: capW,
      height: capH,
      camera: cap.camera,
    };
    this.packViewUniformsInto(
      this.planarViewUniform,
      capFrameInput,
      capHasShadow,
      prepared.sh.shadowLightIdx,
      prepared.sh.dirCascadeCount,
      prepared.sh.atlas,
      prepared.sh.pointShadow,
      true,
      true,
      false,
      this.prevPlanarShadowVps,
      this.prevPlanarShadowSplits,
    );
    const vSlice = rec.writeUniform(this.planarViewUniform.bytes);
    const extraBindings = this.buildPlanarExtraBindings(
      rec,
      capHasShadow,
      prepared.sh.cachedShadowTextureId,
      input.envCubeTextureId,
    );
    const capDepth = rec.acquireTempTexture(
      TEXTURE_FORMAT_DEPTH32_FLOAT,
      capW,
      capH,
      1,
      1,
      1,
      0x10,
    );
    const colorLoadOp = this.recordPlanarCaptureBackground(rec, input, cap, capW, capH);
    const clearColor = cap.clearColor ?? cap.camera.clearColor ?? this.defaultClearColor;
    const depthLoadOp = cap.clearDepthOp ?? cap.camera.clearDepthOp ?? 'clear';
    const overrideShaderId = this.resolveOverrideShaderId(input.overrideMode, true, [
      cap.outputFormat,
    ]);
    const overrideField = overrideShaderId !== 0 ? { overrideShader: overrideShaderId } : {};
    const layerMask = cap.camera.cullMask ?? 0xffff_ffff;
    rec.beginRenderPass({
      colorAttachments: [
        {
          texture: cap.outputTextureId,
          loadOp: colorLoadOp,
          storeOp: 'store',
          clearColor,
        },
      ],
      depthAttachment: {
        texture: capDepth,
        loadOp: depthLoadOp,
        storeOp: 'discard',
        clearDepth: 1.0,
      },
    });
    rec.setViewport(0, 0, capW, capH, 0, 1);
    rec.setScissor(0, 0, capW, capH);
    rec.drawRenderers({
      cullId,
      passTag: PASS_TAG_FORWARD_OPAQUE,
      sortMode: SORT_MATERIAL_PSO,
      drawFlags: DRAW_FLAG_INSTANCING,
      queueMin: 0,
      queueMax: 2500,
      layerMask,
      viewUniformOffset: vSlice.offset,
      viewUniformLength: vSlice.length,
      extraBindings,
      ...overrideField,
      passAttachmentId: 2,
    });
    if (cap.hasTransparent !== false && prepared.effectiveHasTransparent) {
      rec.drawRenderers({
        cullId,
        passTag: PASS_TAG_FORWARD_TRANSPARENT,
        sortMode: SORT_BACK_TO_FRONT,
        drawFlags:
          customBuckets > 0 ? DRAW_FLAG_SORT_BY_QUEUE | DRAW_FLAG_INSTANCING : DRAW_FLAG_INSTANCING,
        queueMin: customBuckets > 0 ? 3000 : 2501,
        queueMax: customBuckets > 0 ? 3000 + customBuckets - 1 : 5000,
        layerMask,
        viewUniformOffset: vSlice.offset,
        viewUniformLength: vSlice.length,
        extraBindings,
        ...overrideField,
        passAttachmentId: 2,
      });
    }
    rec.endRenderPass();
    if (cap.generateMipmaps === true) {
      rec.generateMips(cap.outputTextureId);
    }
  }

  private recordPlanarCapturePasses(
    rec: FrameRecorder,
    input: Omit<KernelStandardFrameInput, 'objects'>,
    prepared: Extract<
      ReturnType<KernelStandardSceneRenderer['prepareFrameGraph']>,
      { ok: true }
    >['value'],
    planarCullIds: readonly CullId[],
    hadShadowAtlasBeforeFrame: boolean,
  ): void {
    const captures = input.planarCaptures;
    if (
      !this.supportsScene4Bgl ||
      input.skipScene4BglDraw === true ||
      captures === undefined ||
      captures.length === 0 ||
      planarCullIds.length === 0
    ) {
      return;
    }
    const customBuckets =
      input.camera.transparentQueueCount !== undefined && input.camera.transparentQueueCount > 1
        ? input.camera.transparentQueueCount
        : 0;
    for (let i = 0; i < captures.length; i++) {
      const cullId = planarCullIds[i];
      if (cullId === undefined) continue;
      this.recordSinglePlanarCapture(
        rec,
        input,
        prepared,
        captures[i] as KernelStandardPlanarCaptureInput,
        cullId,
        hadShadowAtlasBeforeFrame,
        customBuckets,
      );
    }
  }

  private buildPipelinedCulls(
    renderShadowPass: boolean,
    cascadeCount: number,
    camera: KernelStandardCameraInput,
    skip4Bgl: boolean,
    planarCaptures?: readonly KernelStandardPlanarCaptureInput[],
  ): {
    readonly culls: readonly KernelCullParams[];
    readonly mainCullId: CullId;
    readonly shadowCullIds: readonly CullId[];
    readonly planarCullIds: readonly CullId[];
  } {
    if (!this.supportsScene4Bgl || skip4Bgl) {
      return { culls: [], mainCullId: 1 as CullId, shadowCullIds: [], planarCullIds: [] };
    }
    const culls: KernelCullParams[] = [];
    const shadowCullIds: CullId[] = [];
    if (renderShadowPass) {
      for (let c = 0; c < cascadeCount; c++) {
        culls.push({
          viewProj: this.cascadeVps[c] as Float32Array,
          cameraPos: this.cascadeCamPositions[c] as readonly [number, number, number],
          layerMask: this.cascadeLayerMasks[c] ?? 0xffff_ffff,
          flags: CULL_FLAG_INCLUDE_SHADOW_ONLY,
        });
        shadowCullIds.push((c + 1) as CullId);
      }
    }
    const planarCullIds: CullId[] = [];
    if (planarCaptures !== undefined && planarCaptures.length > 0) {
      for (let i = 0; i < planarCaptures.length; i++) {
        const cap = planarCaptures[i] as KernelStandardPlanarCaptureInput;
        culls.push({
          viewProj: cap.camera.viewProj,
          cameraPos: cap.camera.position,
          layerMask: cap.camera.cullMask ?? 0xffff_ffff,
          flags: 0,
        });
        planarCullIds.push(culls.length as CullId);
      }
    }
    const mainCullId = (culls.length + 1) as CullId;
    culls.push({
      viewProj: camera.viewProj,
      cameraPos: camera.position,
      layerMask: camera.cullMask ?? 0xffff_ffff,
      flags: 0,
    });
    return { culls, mainCullId, shadowCullIds, planarCullIds };
  }

  private submitEncodedFrameSyncFallback(
    input: Omit<KernelStandardFrameInput, 'objects'>,
    encoded: ReturnType<KernelStandardSceneRenderer['finishEncodedDelta']>,
  ): Result<number, KernelError> {
    const kernel = this.kernel;
    if (encoded.writer !== undefined && encoded.hasDelta && kernel.commitSceneDelta) {
      const committed = kernel.commitSceneDelta(encoded.writer);
      if (!committed.ok) {
        this.publication.reject(encoded.writer);
        return committed;
      }
      this.publication.accept(encoded.writer);
    }
    this.acceptObjectChanges();
    const rendered = this.renderPreparedFrame(
      input,
      encoded.hasTransparent,
      encoded.skinnedCount,
      [],
    );
    return rendered.ok ? ok(rendered.value.frameId) : rendered;
  }

  private submitEncodedFrameAsync(
    input: Omit<KernelStandardFrameInput, 'objects'>,
    encoded: ReturnType<KernelStandardSceneRenderer['finishEncodedDelta']>,
  ): Result<number, KernelError> {
    const kernel = this.kernel;
    if (!kernel.preparePipelinedRecorder || !kernel.submitPipelinedFrameAsync) {
      return this.submitEncodedFrameSyncFallback(input, encoded);
    }

    const width = Math.max(1, input.width | 0);
    const height = Math.max(1, input.height | 0);
    const hadShadowAtlasBeforeFrame = this.snapshotPrevShadowStateForPlanar(input.planarCaptures);
    const shadowRev = this.internalShadowCastersRevision + (encoded.hasSceneEdits ? 1 : 0);
    const prepRes = this.prepareFrameGraph(
      input,
      width,
      height,
      encoded.hasTransparent,
      shadowRev,
      false,
    );
    if (!prepRes.ok) {
      if (encoded.writer !== undefined && encoded.hasDelta) this.publication.reject(encoded.writer);
      return prepRes;
    }
    const prepared = prepRes.value;
    const frameId = ++this.framesSubmitted;
    const rec = kernel.preparePipelinedRecorder(frameId, width, height);
    this.flushPendingMipGens(rec);

    const { culls, mainCullId, shadowCullIds, planarCullIds } = this.buildPipelinedCulls(
      prepared.sh.renderShadowPass,
      prepared.sh.cascadeCount,
      input.camera,
      input.skipScene4BglDraw === true,
      input.planarCaptures,
    );
    this.recordPlanarCapturePasses(rec, input, prepared, planarCullIds, hadShadowAtlasBeforeFrame);
    this.registerSnapshotCopyOrigins(input.snapshotCopies);
    const framePayload = this.buildPipelineFramePayload(
      input,
      rec,
      width,
      height,
      prepared,
      mainCullId,
      shadowCullIds,
      encoded.skinnedCount,
      [],
    );
    prepared.graph.record(rec, framePayload);
    this.emitPostMipGens(rec, input.postMipGenTextureIds);

    const submitted = kernel.submitPipelinedFrameAsync(rec, {
      ...(encoded.writer !== undefined && encoded.hasDelta ? { delta: encoded.writer } : {}),
      culls,
    });
    if (!submitted.ok) {
      if (encoded.writer !== undefined && encoded.hasDelta) this.publication.reject(encoded.writer);
      return submitted;
    }
    if (encoded.writer !== undefined && encoded.hasDelta) this.publication.accept(encoded.writer);
    this.acceptObjectChanges();
    this.historyPool.advanceFrame();
    return submitted;
  }

  /**
   * Non-blocking pipelined frame submission using a full snapshot object list (diffed incrementally
   * into an FXK1 SceneDelta and executed on the render thread when supported).
   */
  submitFrameAsync(input: KernelStandardFrameInput): Result<number, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'KernelStandardSceneRenderer.submitFrameAsync',
        'live renderer',
        'renderer has been disposed',
      );
    }
    if (!this.supportsScene4Bgl) {
      const rendered = this.renderFrame(input);
      return rendered.ok ? ok(rendered.value.frameId) : rendered;
    }
    const flushed = this.flushStagedSceneDelta();
    if (!flushed.ok) return flushed;
    const retry = this.publication.retry(this.kernel);
    if (retry) {
      if (!retry.ok) return retry;
      this.acceptObjectChanges();
    }
    const encoded = this.encodeSnapshotDelta(input);
    return this.submitEncodedFrameAsync(input, encoded);
  }

  /**
   * Non-blocking pipelined frame submission from an incremental ECS delta (upserts, removals, and
   * dirty transform matrices only), avoiding O(N) unchanged-entity scans on the main thread.
   */
  submitIncrementalFrameAsync(
    input: KernelStandardIncrementalFrameInput,
  ): Result<number, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'KernelStandardSceneRenderer.submitIncrementalFrameAsync',
        'live renderer',
        'renderer has been disposed',
      );
    }
    const flushed = this.flushStagedSceneDelta();
    if (!flushed.ok) return flushed;
    const retry = this.publication.retry(this.kernel);
    if (retry) {
      if (!retry.ok) return retry;
      this.acceptObjectChanges();
    }
    const encoded = this.encodeIncrementalDelta(input);
    return this.submitEncodedFrameAsync(input, encoded);
  }

  /**
   * Executes one deterministic synchronous frame to an `rgba8unorm` target and returns both the
   * `FrameSubmitReceipt` and readback RGBA8 pixels for visual/pixel-witness verification.
   */
  renderWitnessFrame(
    input: KernelStandardFrameInput,
  ): Result<KernelStandardWitnessFrameResult, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'KernelStandardSceneRenderer.renderWitnessFrame',
        'live renderer',
        'renderer has been disposed',
      );
    }
    if (this.kernel.readbackTicketSync === undefined) {
      return kernelErr(
        'kernel-capability-unsupported',
        'KernelStandardSceneRenderer.renderWitnessFrame',
        'kernel with synchronous readbackTicketSync support',
        'use renderFrame({ readbackTicketId }) + await readbackTicket() on async WebGPU/WASM kernels',
      );
    }
    const syncRes = this.syncSceneDelta(input);
    if (!syncRes.ok) return syncRes;
    const ticketId = this.nextWitnessTicketId++;
    const receiptRes = this.renderPreparedFrame(
      { ...input, readbackTicketId: ticketId },
      syncRes.value.hasTransparent,
      syncRes.value.skinnedCount,
      syncRes.value.fallbackDraws,
      true,
    );
    if (!receiptRes.ok) return receiptRes;
    const imageRes = this.kernel.readbackTicketSync(ticketId);
    if (!imageRes.ok) return imageRes;
    return ok({ receipt: receiptRes.value, image: imageRes.value });
  }

  /**
   * Recovers from GPU device loss: recreates the backend device, rebuilds builtin resources,
   * clears GPU handles, and replays all retained assets (`retainForRecovery: true`).
   */
  recover(): Result<number, KernelError> {
    if (this.disposed) {
      return kernelErr(
        'kernel-disposed',
        'KernelStandardSceneRenderer.recover',
        'live renderer',
        'renderer has been disposed',
      );
    }
    if (this.kernel.recoverDevice === undefined) {
      return kernelErr(
        'kernel-capability-unsupported',
        'KernelStandardSceneRenderer.recover',
        'kernel with recoverDevice support',
        'backend does not expose recoverDevice',
      );
    }
    const genRes = this.kernel.recoverDevice();
    if (!genRes.ok) return genRes;

    const builtinRes = createStandardResources(
      this.assets,
      this.supportsScene4Bgl,
      this.hdrFormat,
      this.outputFormat,
      this.uiOverlayStraight,
    );
    if (!builtinRes.ok) return builtinRes;
    this.resources = builtinRes.value;

    const savedCustomShaders = new Map(this.customShaders);
    const wasUiActive = this.uiOverlayActive;
    this.meshes.clear();
    this.textures.clear();
    this.externalTextureKeys.clear();
    this.samplers.clear();
    this.materials.clear();
    this.customShaders.clear();
    this.pendingMaterialRebinds.clear();
    this.formatMatchedShaders.clear();
    this.shaderSpec.clearForRecovery();
    this.lensPost.resetForRecovery();
    this.motionBlur.resetForRecovery();
    this.skinPalettes.clear();
    this.nextSkinJointOffset = 0;
    this.objects.clear();
    this.publication.clear();
    this.pendingMipGenTextures.length = 0;
    this.cachedShadowTextureId = undefined;
    this.cachedShadowAtlasDim = 0;
    this.cachedShadowAtlasHeight = 0;
    this.shadowCacheValid = false;
    this.shadowAtlasRenderedOnce = false;
    this.uiDynamicTexId = undefined;
    this.uiOverlayActive = false;
    this.debugLineBuffer = undefined;
    this.debugLineCapacityBytes = 0;
    this.debugLineVertexCount = 0;
    this.graphCache.invalidate();

    const replayRes = this.recovery.replay(this, savedCustomShaders, wasUiActive);
    if (!replayRes.ok) return replayRes;
    return genRes;
  }

  flush(): Result<void, KernelError> {
    return this.kernel.flush ? this.kernel.flush() : ok(undefined);
  }

  trimPoolTextures(): Result<number, KernelError> {
    return this.kernel.trimPoolTextures ? this.kernel.trimPoolTextures() : ok(0);
  }

  readbackTicket(ticketId: number): Promise<Result<KernelReadbackResult, KernelError>> {
    if (this.kernel.readbackTicket === undefined) {
      return Promise.resolve(
        kernelErr(
          'kernel-capability-unsupported',
          'KernelStandardSceneRenderer.readbackTicket',
          'kernel with readbackTicket support',
          'backend does not expose readbackTicket',
          ticketId,
        ),
      );
    }
    return this.kernel.readbackTicket(ticketId);
  }

  inspectGraph(): CompiledKernelGraphInfo | undefined {
    return this.graphCache.current?.inspect();
  }

  stats(): KernelStandardSceneStats {
    const cacheStats = this.graphCache.stats();
    return {
      supportsScene4Bgl: this.supportsScene4Bgl,
      graphCompilations: cacheStats.compilations,
      graphCacheHits: cacheStats.cacheHits,
      installedFeatureCount: this.features.filter((f) => f.enabled !== false).length,
      objectCount:
        this.objects.rows.size +
        Array.from(this.sceneSources.values()).reduce((acc, s) => acc + s.ownedObjectCount, 0),
      meshCount: this.meshes.size,
      materialCount: this.materials.size,
      textureCount: this.textures.size,
      samplerCount: this.samplers.size,
      shadowCacheHits: this.shadowCacheHits,
      shadowCacheMisses: this.shadowCacheMisses,
      framesSubmitted: this.framesSubmitted,
      sceneRevision: this.publication.revision,
      lastDirtyTransformCount: this.lastDirtyTransformCount,
      lastUpsertCount: this.lastUpsertCount,
      lastRemoveCount: this.lastRemoveCount,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.stagedPartitionDelta = undefined;
    this.stagedPartitionShadowChanged = false;
    for (const source of Array.from(this.sceneSources.values())) {
      source.dispose();
    }
    this.sceneSources.clear();
    this.historyPool.dispose();
    this.disposed = true;
    for (const m of this.meshes.values()) this.assets.destroyMesh(m.meshId);
    for (const [key, t] of this.textures) {
      if (!this.externalTextureKeys.has(key)) this.assets.destroyTexture(t);
    }
    this.externalTextureKeys.clear();
    for (const smp of this.samplers.values()) this.assets.destroySampler(smp);
    this.samplers.clear();
    if (this.supportsScene4Bgl) {
      for (const mat of this.materials.values()) this.destroyMaterialVariants(mat);
    }
    for (const cs of this.customShaders.values()) this.assets.destroyShaderProgram(cs.shaderId);
    for (const fs of this.formatMatchedShaders.values()) this.assets.destroyShaderProgram(fs);
    this.formatMatchedShaders.clear();
    this.shaderSpec.dispose();
    this.lensPost.dispose();
    this.motionBlur.dispose();
    if (this.cachedShadowTextureId !== undefined) {
      this.assets.destroyTexture(this.cachedShadowTextureId);
      this.cachedShadowTextureId = undefined;
      this.shadowAtlasRenderedOnce = false;
    }
    if (this.uiDynamicTexId !== undefined) this.assets.destroyDynamicTexture(this.uiDynamicTexId);
    if (this.fallbackSkinTexId !== undefined) {
      this.assets.destroyDynamicTexture(this.fallbackSkinTexId);
      this.fallbackSkinTexId = undefined;
    }
    if (this.debugLineBuffer !== undefined) this.assets.destroyBuffer(this.debugLineBuffer);
    for (const programs of [this.resources.shaders, this.resources.materialPrograms])
      for (const id of Object.values(programs)) if (id !== 0) this.assets.destroyShaderProgram(id);
    this.assets.destroyTexture(this.resources.defaultWhiteTexture);
    this.assets.destroyTexture(this.resources.defaultFlatNormalTexture);
    this.assets.destroyTexture(this.resources.defaultShadowTexture);
    this.assets.destroySampler(this.resources.postSampler);
    this.assets.destroySampler(this.resources.defaultMaterialSampler);
    this.assets.destroySampler(this.resources.defaultShadowSampler);
    this.meshes.clear();
    this.textures.clear();
    this.materials.clear();
    this.customShaders.clear();
    this.pendingMaterialRebinds.clear();
    this.skinPalettes.clear();
    this.recovery.clear();
    this.objects.clear();
    this.publication.clear();
    this.pendingMipGenTextures.length = 0;
    this.visibleFallbackDraws.length = 0;
    this.transparentFallbackDraws.length = 0;
    this.features.length = 0;
    this.graphCache.invalidate();
  }
}
