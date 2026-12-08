// Device-agnostic Standard 3D PBR pipeline & scene renderer contract over RenderKernel + KernelRenderGraph.
// Executes identically across Desktop Native (Metal/DX12/Vulkan), WebGPU/Dawn (RhiPhysicalExecutor),
// and Browser WebGL2 WASM closure (WasmWgpuRenderKernel) with zero TS RhiDevice dependency.

import type { FrameRecorder } from '../command-stream.js';
import type {
  KernelCustomMaterialLayoutEntry,
  KernelDepthStencilDesc,
  KernelExternalTextureBindingResource,
} from '../contract.js';
import type { TextureFormatCode } from '../dynamic-texture.js';
import type {
  BindingSetId,
  BufferId,
  CullId,
  DynamicTextureId,
  MeshId,
  SamplerId,
  ShaderProgramId,
  TextureId,
  TextureOrTempId,
} from '../handles.js';
import type { KernelSceneObjectInput } from '../scene-objects.js';

export type KernelResourceKey = string | number;

/** Closed output-transform tone curve vocabulary aligned with `@forgeax/engine-render`. */
export type KernelTonemapMode =
  | 'aces'
  | 'agx'
  | 'reinhard'
  | 'reinhard-extended'
  | 'neutral'
  | 'none'
  | 'cineon'
  | 'ue-filmic';

export type KernelStandardAutoExposureMode = 'manual' | 'auto' | 'ue-eye-adaptation';

export interface KernelStandardAutoExposureInput {
  readonly mode: KernelStandardAutoExposureMode;
  readonly fallback?: number | undefined;
  readonly compensationEv?: number | undefined;
  readonly rangeEv?: readonly [number, number] | undefined;
  readonly rates?: readonly [number, number] | undefined;
}

export type KernelPrimitiveTopology =
  | 'triangle-list'
  | 'triangle-strip'
  | 'line-list'
  | 'line-strip'
  | 'point-list';

export interface KernelStandardSubmeshInput {
  readonly firstIndex?: number | undefined;
  readonly indexCount?: number | undefined;
  readonly baseVertex?: number | undefined;
  readonly firstVertex?: number | undefined;
  readonly vertexCount?: number | undefined;
}

export interface KernelStandardMeshInput {
  readonly key: KernelResourceKey;
  /**
   * Packed 12-float interleaved vertices: pos(3) + normal(3) + uv(2) + tangent(4) = 48 bytes/vertex,
   * OR 20-float skinned vertices (`skinned: true`): + joints(4) + weights(4) = 80 bytes/vertex.
   */
  readonly vertices: Float32Array;
  readonly skinned?: boolean | undefined;
  /** Optional custom float stride per vertex (defaults to 20 when skinned, 12 otherwise). */
  readonly vertexStrideFloats?: number | undefined;
  readonly indices?: Uint16Array | Uint32Array | undefined;
  readonly topology?: KernelPrimitiveTopology | undefined;
  readonly submeshes?: readonly KernelStandardSubmeshInput[] | undefined;
  readonly boundsMin?: readonly [number, number, number] | undefined;
  readonly boundsMax?: readonly [number, number, number] | undefined;
  readonly label?: string | undefined;
}

export interface KernelStandardTextureInput {
  readonly key: KernelResourceKey;
  readonly width: number;
  readonly height: number;
  /** Legacy RGBA8 pixel bytes (retained for compatibility; prefer `data` + `format`). */
  readonly rgbaBytes?: Uint8Array | undefined;
  /** Raw typed-array pixel or mip-major block-compressed bytes matching `format`. */
  readonly data?: ArrayBufferView | undefined;
  /** Explicit kernel texture format code or WebGPU format string (defaults to RGBA8 or RGBA8_SRGB based on `srgb`). */
  readonly format?: TextureFormatCode | GPUTextureFormat | undefined;
  readonly srgb?: boolean | undefined;
  readonly mipLevelCount?: number | undefined;
  readonly arrayLayerCount?: number | undefined;
  readonly dimension?: '2d' | '3d' | undefined;
  readonly textureBindingViewDimension?: 'cube' | undefined;
  /** When true and `mipLevelCount > 1`, generates GPU mip chain before sampling. */
  readonly generateMips?: boolean | undefined;
  readonly label?: string | undefined;
}

export interface KernelStandardCustomShaderOptions {
  readonly vertexEntryPoint?: string | undefined;
  readonly fragmentEntryPoint?: string | undefined;
  readonly skinned?: boolean | undefined;
  readonly blendMode?:
    | 'alpha'
    | 'premultiplied'
    | 'additive'
    | 'multiply'
    | 'subtractive'
    | undefined;
  readonly blendState?: GPUBlendState | undefined;
  readonly alphaToCoverage?: boolean | undefined;
  readonly cullMode?: 'back' | 'front' | 'none' | undefined;
  readonly colorFormats?: readonly GPUTextureFormat[] | undefined;
  readonly colorWrite?: boolean | undefined;
  readonly depthStencil?: KernelDepthStencilDesc | undefined;
  readonly primitiveTopology?: KernelPrimitiveTopology | undefined;
  /** Optional custom `@group(1)` layout entries (`binding >= 1`) replacing the fixed 5-texture PBR slots. */
  readonly customMaterialLayout?: readonly KernelCustomMaterialLayoutEntry[] | undefined;
  /**
   * Optional declarative 4-BGL custom surface specification. When provided, `KernelStandardSceneRenderer`
   * generates and re-specializes WGSL automatically against active scene lighting/shadow/clip capabilities
   * and opt-in `shaderFloat16`.
   */
  readonly customSurface?: import('./shaders.js').Kernel4BglCustomSurfaceOptions | undefined;
  readonly label?: string | undefined;
}

export type KernelStandardMaterialCustomBinding =
  | {
      readonly binding: number;
      readonly kind: 'texture';
      readonly textureKey?: KernelResourceKey | undefined;
      readonly textureId?: TextureId | undefined;
      readonly cubeView?: boolean | undefined;
    }
  | {
      readonly binding: number;
      readonly kind: 'external-texture';
      readonly resolve?: (() => KernelExternalTextureBindingResource | undefined) | undefined;
    }
  | {
      readonly binding: number;
      readonly kind: 'sampler';
      readonly samplerKey?: KernelResourceKey | undefined;
      readonly samplerId?: SamplerId | undefined;
    }
  | {
      readonly binding: number;
      readonly kind: 'buffer';
      readonly bufferId?: BufferId | undefined;
      readonly offset?: number | undefined;
      readonly size?: number | undefined;
    };

export interface KernelSurfaceMaterialInput {
  readonly key: KernelResourceKey;
  /** Linear RGBA base color factor [r, g, b, a]. */
  readonly baseColor: readonly [number, number, number, number];
  readonly roughness?: number | undefined;
  readonly metallic?: number | undefined;
  readonly emissive?: readonly [number, number, number] | undefined;
  readonly normalScale?: number | undefined;
  readonly normalScaleY?: number | undefined;
  readonly occlusionStrength?: number | undefined;
  readonly envMapIntensity?: number | undefined;
  readonly clearcoat?: number | undefined;
  readonly clearcoatRoughness?: number | undefined;
  readonly sheen?: number | undefined;
  readonly sheenColor?: readonly [number, number, number] | undefined;
  readonly sheenRoughness?: number | undefined;
  readonly ior?: number | undefined;
  readonly transmission?: number | undefined;
  readonly anisotropy?: number | undefined;
  readonly anisotropyRotation?: number | undefined;
  readonly specularIntensity?: number | undefined;
  readonly alphaMode?: 'opaque' | 'mask' | 'blend' | undefined;
  readonly alphaCutoff?: number | undefined;
  readonly queue?: number | undefined;
  readonly transparent?: boolean | undefined;
  readonly doubleSided?: boolean | undefined;
  readonly baseColorTextureKey?: KernelResourceKey | undefined;
  readonly normalTextureKey?: KernelResourceKey | undefined;
  readonly metallicRoughnessTextureKey?: KernelResourceKey | undefined;
  readonly emissiveTextureKey?: KernelResourceKey | undefined;
  readonly occlusionTextureKey?: KernelResourceKey | undefined;
  /** Optional custom 4-BGL WGSL shader key registered via `registerCustomShader`. */
  readonly customShaderKey?: KernelResourceKey | undefined;
  /** Optional custom 4-BGL depth-only shadow shader key (e.g. TSL `positionNode` / `alphaTestNode`). */
  readonly customShadowShaderKey?: KernelResourceKey | undefined;
  readonly label?: string | undefined;
}

export interface KernelStandardMaterialInput extends KernelSurfaceMaterialInput {
  readonly additive?: boolean | undefined;
  readonly unlit?: boolean | undefined;
  readonly fog?: boolean | undefined;
  readonly vertexColors?: boolean | undefined;
  readonly flatShading?: boolean | undefined;
  readonly alphaHash?: boolean | undefined;
  readonly alphaToCoverage?: boolean | undefined;
  readonly premultipliedAlpha?: boolean | undefined;
  readonly noBlending?: boolean | undefined;
  /** When true, single-mesh negative-determinant mirroring flipped cullMode instead of frontFace, so fragment `front_facing` is inverted. */
  readonly mirroredFrontFace?: boolean | undefined;
  readonly depthWrite?: boolean | undefined;
  readonly depthTest?: boolean | undefined;
  readonly cullMode?: 'back' | 'front' | 'none' | undefined;
  /** 2D affine UV matrix `[m00, m10, m01, m11, m20, m21]` matching Three.js `Texture.matrix`. */
  readonly uvTransform?: readonly [number, number, number, number, number, number] | undefined;
  /** When true, binds the GPU skinning 4-BGL shader (`@group(2) @binding(4)` joint palette). */
  readonly skinned?: boolean | undefined;
  readonly primitiveTopology?: KernelPrimitiveTopology | undefined;
  /** Optional explicit sampler key registered via `ensureSampler`. */
  readonly samplerKey?: KernelResourceKey | undefined;
  /** Flip V coordinate (1 - uv.y) when sampling a top-left GPU RenderTarget as baseColorTexture. */
  readonly flipYBaseColor?: boolean | undefined;
  /** Optional custom 4-BGL WGSL shader key registered via `registerCustomShader`. */
  readonly customShaderKey?: KernelResourceKey | undefined;
  /** Optional custom 4-BGL depth-only shadow shader key (e.g. TSL `positionNode` / `alphaTestNode`). */
  readonly customShadowShaderKey?: KernelResourceKey | undefined;
  /** Optional extra material uniform floats appended after the standard 24-float header (e.g. TSL NodeMaterial uniforms). */
  readonly extraParams?: Float32Array | undefined;
  /** Optional custom `@group(1)` resource bindings matching the custom shader's `customMaterialLayout`. */
  readonly customBindings?: readonly KernelStandardMaterialCustomBinding[] | undefined;
  readonly label?: string | undefined;
}

export interface KernelStandardSkylightInput {
  readonly skyColor: readonly [number, number, number];
  readonly groundColor?: readonly [number, number, number] | undefined;
  readonly intensity?: number | undefined;
  /** Optional world-space normalized sky hemisphere axis direction (defaults to [0, 1, 0]). */
  readonly direction?: readonly [number, number, number] | undefined;
  /** When true, skylight contributes diffuse irradiance only (no solid-sky specular IBL), matching Three.js AmbientLight / HemisphereLight. */
  readonly irradianceOnly?: boolean | undefined;
  /** Optional additive linear RGB diffuse irradiance (applied with 1/pi before AO, no specular). */
  readonly ambientIrradiance?: readonly [number, number, number] | undefined;
}

export interface KernelStandardFogInput {
  readonly mode: 'none' | 'exp' | 'exp2' | 'linear';
  readonly color: readonly [number, number, number];
  readonly density?: number | undefined;
  readonly heightFalloff?: number | undefined;
  readonly near?: number | undefined;
  readonly far?: number | undefined;
  readonly maxOpacity?: number | undefined;
  /** Scale of fog opacity on background sky pixels under an Atmosphere, in [0, 1]. */
  readonly skyOpacity?: number | undefined;
  /** Analytic directional sun forward-scatter intensity added to fog source color. */
  readonly sunScatter?: number | undefined;
}

export interface KernelStandardSkyboxInput {
  readonly zenithColor: readonly [number, number, number];
  readonly horizonColor: readonly [number, number, number];
  readonly groundColor?: readonly [number, number, number] | undefined;
  readonly intensity?: number | undefined;
}

export interface KernelStandardBloomInput {
  readonly enabled: boolean;
  readonly threshold?: number | undefined;
  readonly intensity?: number | undefined;
  readonly radius?: number | undefined;
  readonly smoothWidth?: number | undefined;
}

export interface KernelStandardAoInput {
  readonly enabled: boolean;
  readonly radius?: number | undefined;
  readonly thickness?: number | undefined;
  readonly intensity?: number | undefined;
  readonly samples?: number | undefined;
}

export interface KernelStandardVignetteInput {
  readonly enabled: boolean;
  readonly intensity?: number | undefined;
  readonly smoothness?: number | undefined;
}

export interface KernelStandardOutputEffectsInput {
  /** White-balance color temperature in Kelvin (default 6504 = D65 neutral). */
  readonly temperature?: number | undefined;
  /** White-balance green-magenta tint (default 0). */
  readonly tint?: number | undefined;
  /** Optional LDR shadow color tint offset `[r, g, b]` (default `[0, 0, 0]`). */
  readonly shadowTint?: readonly [number, number, number] | undefined;
  /** Optional LDR saturation multiplier (default 1.0). */
  readonly saturation?: number | undefined;
  /** Optional LDR S-curve contrast blend in `[0, 1]` (default 0.0). */
  readonly contrast?: number | undefined;
  readonly vignetteIntensity?: number | undefined;
  readonly vignetteRadius?: number | undefined;
  readonly vignetteSoftness?: number | undefined;
  readonly vignetteColor?: readonly [number, number, number] | undefined;
  readonly grainIntensity?: number | undefined;
  readonly grainSize?: number | undefined;
  readonly elapsedSeconds?: number | undefined;
  readonly barrelDistortion?:
    | {
        readonly strength: number;
        readonly centerX: number;
        readonly centerY: number;
        readonly aspect: number;
        readonly radiusSquared: number;
      }
    | undefined;
  readonly colorLutStrength?: number | undefined;
  readonly colorLutSize?: number | undefined;
  /** When true, treat HDR color and tonemap output as straight alpha rather than premultiplied. */
  readonly straightAlphaOutput?: boolean | undefined;
  /** When true, propagate scene HDR alpha to the tonemapped output even when clearAlpha === 1. */
  readonly propagateAlpha?: boolean | undefined;
}

export interface KernelStandardLensEffectsInput {
  readonly chromaticAberration?: number | undefined;
  readonly chromaticAberrationStartOffset?: number | undefined;
  readonly vignetteIntensity?: number | undefined;
  readonly vignetteRadius?: number | undefined;
  readonly vignetteSoftness?: number | undefined;
  readonly vignetteColor?: readonly [number, number, number] | undefined;
  readonly grainIntensity?: number | undefined;
  readonly grainSize?: number | undefined;
  readonly frameIndex?: number | undefined;
}

export interface KernelStandardLensFlareInput {
  readonly intensity: number;
  readonly threshold: number;
  readonly bokehSize: number;
  readonly tint: readonly [number, number, number];
  readonly ghostTints: readonly number[];
  readonly ghostScales: readonly number[];
  readonly portable?: boolean | undefined;
}

export interface KernelStandardMotionBlurObjectVelocity {
  readonly boundsUv: readonly [number, number, number, number];
  readonly velUv: readonly [number, number];
  readonly depthRange: readonly [number, number];
}

export interface KernelStandardMotionBlurInput {
  readonly shutterAngle: number;
  readonly maxRadiusPixels: number;
  readonly sampleCount: number;
  readonly targetFps: number;
  readonly deltaSeconds: number;
  readonly prevViewProj?: Float32Array | undefined;
  readonly movingObjects?: readonly KernelStandardMotionBlurObjectVelocity[] | undefined;
}

export interface KernelStandardCameraInput {
  /** Column-major WebGPU [0, 1] NDC view-projection matrix (16 floats). */
  readonly viewProj: Float32Array;
  /** Optional column-major view matrix (world-to-camera, 16 floats) for view-space normal passes. */
  readonly view?: Float32Array | undefined;
  /** Optional column-major projection matrix (16 floats) used by native screen-space AO. */
  readonly proj?: Float32Array | undefined;
  readonly position: readonly [number, number, number];
  /** Optional unjittered view-projection matrix used by temporal reprojection & HWRT when TSR/TAA jitter is active. */
  readonly unjitteredViewProj?: Float32Array | undefined;
  /** Optional subpixel NDC jitter `[jxNdc, jyNdc]` currently baked into `viewProj`/`proj`. */
  readonly jitterNdc?: readonly [number, number] | undefined;
  /** Optional camera frustum planes & optics for rotation-invariant texel-snapped CSM fitting. */
  readonly near?: number | undefined;
  readonly far?: number | undefined;
  readonly fov?: number | undefined;
  readonly aspect?: number | undefined;
  readonly projection?: 'perspective' | 'orthographic' | undefined;
  readonly orthoHalfWidth?: number | undefined;
  readonly orthoHalfHeight?: number | undefined;
  /** Optional GPU histogram auto-exposure specification (legacy or UE eye adaptation). */
  readonly autoExposure?: KernelStandardAutoExposureInput | undefined;
  readonly clearColor?: readonly [number, number, number, number] | undefined;
  readonly clearColorOp?: 'clear' | 'load' | undefined;
  readonly clearDepthOp?: 'clear' | 'load' | undefined;
  readonly exposure?: number | undefined;
  readonly whitePoint?: number | undefined;
  readonly tonemap?: KernelTonemapMode | undefined;
  /** Effective display output gamut for the tonemap/output pass (default `'srgb'`). */
  readonly outputColorSpace?: 'srgb' | 'display-p3' | undefined;
  readonly cullMask?: number | undefined;
  readonly viewport?: readonly [number, number, number, number] | undefined;
  readonly scissor?: readonly [number, number, number, number] | undefined;
  /** Optional world-space clipping plane `[nx, ny, nz, d]` discarding fragments where `dot(p, n) + d < 0`. */
  readonly clippingPlane?: readonly [number, number, number, number] | undefined;
  /** Optional second world-space clipping plane `[nx, ny, nz, d]`. */
  readonly clippingPlane1?: readonly [number, number, number, number] | undefined;
  /** When true and two clipping planes are active, clips only the intersection (`c0 && c1`) instead of union (`c0 || c1`). */
  readonly clipIntersection?: boolean | undefined;
  /** When true with active clipping planes, disables back-face culling on opaque closed meshes and shades interior back faces with the plane cap normal. */
  readonly clipCaps?: boolean | undefined;
  /** When true (planar reflection capture), analytic height fog starts at the clipping/mirror plane intersection instead of the mirrored camera eye. */
  readonly fogStartsAtMirror?: boolean | undefined;
  /** Render-profile veto for screen-space contact shadows (`false` disables contact shadows without mutating light components). */
  readonly contactShadows?: boolean | undefined;
  /** Multisample anti-aliasing count for the built-in HDR scene pass (`1` or `4`). */
  readonly sampleCount?: 1 | 4 | undefined;
  readonly ao?: KernelStandardAoInput | undefined;
  readonly bloom?: KernelStandardBloomInput | undefined;
  readonly fxaa?: boolean | undefined;
  readonly vignette?: KernelStandardVignetteInput | undefined;
  readonly outputEffects?: KernelStandardOutputEffectsInput | undefined;
  /** Optional 3D color grading LUT texture bound to `@binding(3)` of the output pass. */
  readonly colorLutTextureId?: TextureId | undefined;
  /** Optional number of explicit transparent queue buckets starting at queue 3000 (for custom transparentSort). */
  readonly transparentQueueCount?: number | undefined;
  /** When true, allocates a transmission backdrop copy texture for transmissive physical materials. */
  readonly hasTransmission?: boolean | undefined;
  /** Count of transparent buckets rendered before the first transmission backdrop copy. */
  readonly transmissionPreEnd?: number | undefined;
  /** End bucket index (exclusive) of double-sided transmission back-face draws before the second backdrop copy. */
  readonly transmissionBackEnd?: number | undefined;
  /** Optional stable per-camera identity key isolating temporal history slots across multi-camera views. */
  readonly viewHistoryKey?: string | undefined;
  /** Optional camera history generation counter; changes invalidate only this camera's temporal history. */
  readonly historyVersion?: number | undefined;
  /** When true, an active LOD crossfade transition is present so temporal resolve avoids cross-level smearing. */
  readonly hasLodTransition?: boolean | undefined;
  /** When true, skips ambient occlusion modulation (e.g. unlit-only scenes). */
  readonly skipAmbientOcclusion?: boolean | undefined;
  /** Optional dedicated LensEffects passes (HDR chromatic aberration + linear-LDR vignette/grain). */
  readonly lensEffects?: KernelStandardLensEffectsInput | undefined;
  /** Optional barrel distortion warp strength (`0` = disabled). */
  readonly barrelDistortionStrength?: number | undefined;
  /** Optional image-based LensFlare glare chain (prefilter -> bokeh -> 8-ghost composite fused into tonemap). */
  readonly lensFlare?: KernelStandardLensFlareInput | undefined;
  /** Optional linear-HDR shutter Motion Blur configuration and per-frame reprojection/object velocity data. */
  readonly motionBlur?: KernelStandardMotionBlurInput | undefined;
}

export interface KernelStandardLightInput {
  readonly id: number;
  readonly kind: 'directional' | 'point' | 'spot' | 'rect';
  readonly position?: readonly [number, number, number] | undefined;
  readonly direction?: readonly [number, number, number] | undefined;
  /** Optional world-space unit half-height axis `[hx, hy, hz, halfHeightLen]` for `kind: 'rect'`. */
  readonly rectHalfHeight?: readonly [number, number, number, number] | undefined;
  readonly color: readonly [number, number, number];
  readonly intensity: number;
  readonly range?: number | undefined;
  readonly outerConeCos?: number | undefined;
  readonly innerConeCos?: number | undefined;
  readonly decay?: number | undefined;
  readonly castShadow?: boolean | undefined;
  readonly cascadeCount?: number | undefined;
  readonly cascadeBlend?: number | undefined;
  readonly splitLambda?: number | undefined;
  readonly shadowNear?: number | undefined;
  readonly shadowDistance?: number | undefined;
  readonly shadowTarget?: readonly [number, number, number] | undefined;
  readonly shadowViewProj?: Float32Array | undefined;
  readonly shadowLayerMask?: number | undefined;
  /** Optional per-cascade light view-projection matrices (up to 4) for directional CSM. */
  readonly shadowCascadeVps?: readonly Float32Array[] | undefined;
  /** Optional per-cascade world-space light camera positions (up to 4) for directional CSM culling. */
  readonly shadowCascadePositions?: readonly (readonly [number, number, number])[] | undefined;
  /** Optional per-cascade camera-distance split thresholds (up to 4) written to `u_view.cascade_splits`. */
  readonly shadowCascadeSplits?: readonly number[] | undefined;
  /** Optional per-cascade culling layer masks (up to 4) for directional CSM. */
  readonly shadowCascadeLayerMasks?: readonly number[] | undefined;
  readonly shadowIntensity?: number | undefined;
  /** Requested per-tile shadow map resolution in pixels (e.g. `2048` for large-frustum sun CSM; clamped to `[256, 2048]`). */
  readonly shadowMapSize?: number | undefined;
  /** Depth bias subtracted from `shadow_ndc.z` before shadow comparison (maps Three.js `shadow.bias` via `-shadow.bias`; defaults to `0.0025`). */
  readonly shadowBias?: number | undefined;
  /** World-space normal offset applied before shadow projection (maps Three.js `shadow.normalBias`; defaults to `0.04`). */
  readonly shadowNormalBias?: number | undefined;
  /** Directional shadow filter profile code (`1=pcf1`, `2=pcf3`, `3=pcf5`, `4=pcssMedium`, `5=pcssHigh`, `6=pcfVogel`, `7=pcfSoft`). */
  readonly shadowFilter?: number | undefined;
  /** Directional shadow bias mode (`'receiverPlane'` default or `'constant'`). */
  readonly shadowBiasMode?: 'receiverPlane' | 'constant' | undefined;
  /** Screen-space contact shadow ray length in world meters (`> 0` enables Forward contact shadows). */
  readonly contactShadowLength?: number | undefined;
  /** Unsigned 32-bit lighting channel bitmask matched against object receiver masks (defaults to `0xffffffff`). */
  readonly lightingChannels?: number | undefined;
  /** Optional world-space half-axis vector (`sourceLength * 0.5 * axis`) for Point/Spot tube specular (Karis 2013). */
  readonly sourceHalfAxis?: readonly [number, number, number] | undefined;
  /** Optional sphere radius in metres for Point/Spot representative-point specular (Karis 2013; defaults to `0`). */
  readonly sourceRadius?: number | undefined;
}

export interface KernelStandardPointShadowState {
  readonly lightIndex: number;
  readonly baseSlot: number;
  readonly position: readonly [number, number, number];
  readonly near: number;
  readonly far: number;
}

export interface KernelStandardShadowAtlasState {
  readonly textureId: TextureId;
  readonly cascadeCount: number;
  readonly atlasDim: number;
  readonly atlasWidth: number;
  readonly atlasHeight: number;
  readonly atlasCols: number;
  readonly atlasRows: number;
  readonly vps: readonly Float32Array[];
  readonly pointShadow?: KernelStandardPointShadowState | undefined;
  readonly pointShadows?: readonly KernelStandardPointShadowState[] | undefined;
}

export interface KernelStandardRenderObjectInput extends KernelSceneObjectInput {
  readonly worldMatrix: Float32Array;
  readonly tint?: readonly [number, number, number, number] | undefined;
  readonly skinSlot?: number | undefined;
  /** Optional named skin palette key registered via `setSkinPalette(skinKey, matrices)`. */
  readonly skinKey?: KernelResourceKey | undefined;
  readonly skinInLocalSpace?: boolean | undefined;
  /** Alias for `skinInLocalSpace` (left-multiplies blended vertex by `worldMatrix`). */
  readonly skinAffinePoint?: boolean | undefined;
  readonly queue?: number | undefined;
  readonly drawParams?:
    | readonly [number, number, number, number, number, number, number, number]
    | undefined;
  /** Unsigned 32-bit lighting channel receiver bitmask (defaults to `0xffffffff`). */
  readonly lightingChannels?: number | undefined;
  /** Signed screen-door LOD crossfade threshold in `[-1, 1]` (`0` = no crossfade; positive = outgoing, negative = incoming). */
  readonly lodFade?: number | undefined;
}

/** Custom non-4BGL mesh draw executed inside the opaque or transparent pass (e.g., Three.js ShaderMaterial). */
export interface KernelStandardCustomDrawTexture {
  readonly slot: number;
  readonly textureId: TextureOrTempId;
  readonly samplerSlot?: number | undefined;
  readonly samplerId?: SamplerId | undefined;
  readonly depthAspect?: boolean | undefined;
  readonly cubeView?: boolean | undefined;
}

export interface KernelStandardCustomDraw {
  readonly shader: ShaderProgramId;
  readonly meshId: MeshId;
  readonly indexCount: number;
  readonly vertexCount: number;
  readonly isUint32Index: boolean;
  readonly firstIndex: number;
  readonly renderOrder?: number | undefined;
  readonly baseVertex: number;
  readonly firstVertex: number;
  readonly instanceCount?: number | undefined;
  readonly firstInstance?: number | undefined;
  readonly instanceBufferId?: BufferId | undefined;
  readonly renderStateBits?: number | undefined;
  readonly vertexLayoutId?: number | undefined;
  readonly uniformSlot?: number | undefined;
  readonly uniformBytes?: Uint8Array | undefined;
  readonly textures?: readonly KernelStandardCustomDrawTexture[] | undefined;
}

/** Custom non-4BGL mesh draw executed inside the shadow depth pass per cascade (e.g., instanced foliage). */
export interface KernelStandardCustomShadowDraw {
  readonly shader: ShaderProgramId;
  readonly meshId: MeshId;
  readonly indexCount: number;
  readonly vertexCount: number;
  readonly isUint32Index: boolean;
  readonly firstIndex: number;
  readonly baseVertex: number;
  readonly firstVertex: number;
  readonly instanceCount?: number | undefined;
  readonly firstInstance?: number | undefined;
  readonly instanceBufferId?: BufferId | undefined;
  readonly worldMatrix: ArrayLike<number>;
  readonly params?: readonly [number, number, number, number] | undefined;
  readonly textures?: readonly KernelStandardCustomDrawTexture[] | undefined;
}

export interface KernelStandardSnapshotCopy {
  readonly dstTextureId: TextureId;
  readonly srcX: number;
  readonly srcY: number;
  readonly dstX?: number | undefined;
  readonly dstY?: number | undefined;
  readonly width: number;
  readonly height: number;
}

export interface KernelStandardExtraReadback {
  readonly textureId: TextureId;
  readonly ticketId: number;
  readonly format: GPUTextureFormat;
  readonly mipLevel?: number | undefined;
  readonly arrayLayer?: number | undefined;
}

export interface KernelStandardPlanarCaptureInput {
  readonly width: number;
  readonly height: number;
  readonly outputTextureId: TextureId;
  readonly outputFormat: GPUTextureFormat;
  readonly camera: KernelStandardCameraInput;
  readonly clearColor?: readonly [number, number, number, number] | undefined;
  readonly clearColorOp?: 'clear' | 'load' | undefined;
  readonly clearDepthOp?: 'clear' | 'load' | undefined;
  readonly generateMipmaps?: boolean | undefined;
  readonly hasTransparent?: boolean | undefined;
}

export interface KernelStandardFrameInput {
  readonly width: number;
  readonly height: number;
  readonly camera: KernelStandardCameraInput;
  readonly elapsedSeconds?: number | undefined;
  readonly deltaSeconds?: number | undefined;
  readonly ambientColor?: readonly [number, number, number] | undefined;
  readonly skylight?: KernelStandardSkylightInput | undefined;
  readonly fog?: KernelStandardFogInput | undefined;
  readonly skybox?: KernelStandardSkyboxInput | undefined;
  /** Optional 2D screen-space background texture sampled in place of clear color. */
  readonly backgroundTextureId?: TextureId | undefined;
  /** Optional 6-layer cubemap texture sampled as a 3D environment skybox along camera rays. */
  readonly backgroundCubeTextureId?: TextureId | undefined;
  /** Optional row-major 3x3 inverse rotation matrix (`R^T`) applied to skybox lookup directions. */
  readonly backgroundRotationRows?:
    | readonly [number, number, number, number, number, number, number, number, number]
    | undefined;
  /** Optional skybox blurriness in `[0, 1]` mapped to cubemap mip level (defaults to 0). */
  readonly backgroundBlurriness?: number | undefined;
  /** Mip level count of `backgroundCubeTextureId` for blurriness mip selection. */
  readonly backgroundCubeMipCount?: number | undefined;
  /** True when `backgroundCubeTextureId` uses prefiltered PMREM mip layout (last mip = irradiance). */
  readonly backgroundCubePrefiltered?: boolean | undefined;
  /** Optional linear intensity multiplier for background textures (defaults to 1.0). */
  readonly backgroundIntensity?: number | undefined;
  /** Optional 6-layer cubemap texture bound to `@group(2) @binding(5)` for PBR specular IBL. */
  readonly envCubeTextureId?: TextureId | undefined;
  /** Specular IBL intensity multiplier (defaults to 1.0 when `envCubeTextureId` is set). */
  readonly envCubeIntensity?: number | undefined;
  /** Mip level count of `envCubeTextureId` for roughness-driven specular reflection lod. */
  readonly envCubeMipCount?: number | undefined;
  /**
   * True when `envCubeTextureId` is prefiltered with GGX specular mips `0..(mipCount-2)` and
   * cosine-weighted Lambertian diffuse irradiance `E(N)/pi` in mip `mipCount - 1`.
   */
  readonly envCubePrefiltered?: boolean | undefined;
  /** When true, skips drawing retained 4-BGL scene objects (used for custom-draw-only passes like FullScreenQuad). */
  readonly skipScene4BglDraw?: boolean | undefined;
  /** Optional stencil reference value; when defined, allocates a `depth24plus-stencil8` scene depth buffer. */
  readonly stencilRef?: number | undefined;
  readonly lights: readonly KernelStandardLightInput[];
  readonly objects: readonly KernelStandardRenderObjectInput[];
  /** Optional ticket ID to queue a GPU texture readback of the final presented image. */
  readonly readbackTicketId?: number | undefined;
  /** Optional ticket ID to queue a GPU readback of the pre-tonemap `linear-hdr` (`rgba16float`) target. */
  readonly hdrReadbackTicketId?: number | undefined;
  /** Optional ticket ID to queue a GPU readback of the post-tonemap `linear-ldr` (`rgba16float`) target. */
  readonly ldrReadbackTicketId?: number | undefined;
  /** Optional pre-tonemap HDR region snapshot copies into caller-owned `rgba16float` targets. */
  readonly snapshotCopies?: readonly KernelStandardSnapshotCopy[] | undefined;
  /** Optional extra GPU texture readbacks (e.g. offscreen RenderTarget readback tickets). */
  readonly extraReadbacks?: readonly KernelStandardExtraReadback[] | undefined;
  /** Optional external texture target (e.g., offscreen RenderTarget) instead of swapchain/headless transient. */
  readonly outputTextureId?: TextureOrTempId | undefined;
  /** Optional multi-render-target (MRT) color output textures (overrides `outputTextureId` when length >= 1). */
  readonly outputTextureIds?: readonly TextureOrTempId[] | undefined;
  /** Explicit formats matching `outputTextureIds` or `outputTextureId` when rendering directly to targets. */
  readonly outputTextureFormats?: readonly GPUTextureFormat[] | undefined;
  /** Optional target array layer (e.g., cubemap face `0..5`) when rendering directly to a layered color target. */
  readonly outputColorLayer?: number | undefined;
  /** Optional target mip level when rendering directly into a mipmapped color target. */
  readonly outputColorMipLevel?: number | undefined;
  /** Optional persistent external depth texture (e.g., `RenderTarget.depthTexture` or partial-clear depth). */
  readonly outputDepthTextureId?: TextureOrTempId | undefined;
  /** Optional external texture IDs whose GPU mip chains are generated immediately after rendering this frame. */
  readonly postMipGenTextureIds?: readonly TextureId[] | undefined;
  /** Optional same-frame planar reflection capture sub-passes executed before the main scene pass. */
  readonly planarCaptures?: readonly KernelStandardPlanarCaptureInput[] | undefined;
  /**
   * Revision counter advancing whenever shadow-casting geometry/transforms/skins change.
   * When unchanged along with shadow light parameters, the cached shadow atlas is reused without re-rasterizing.
   */
  readonly shadowCastersRevision?: number | undefined;
  /** When true, reuse the cached shadow atlas without re-rasterizing even if transforms/revisions changed (e.g., `shadowMap.autoUpdate = false`). */
  readonly skipShadowRender?: boolean | undefined;
  /** Optional scene-wide override shader mode ('normal' | 'depth') or custom shader key. */
  readonly overrideMode?: 'normal' | 'depth' | undefined;
  /** When true, runs an optional 4-attachment MRT G-Buffer pass exposing normal, diffuseColor, metalness/roughness to post features. */
  readonly mrtGBuffer?: boolean | undefined;
  /** Normal encoding written to the G-Buffer normal target (`'view'` default, `'view-packed'` `[0..1]`, or `'world'`). */
  readonly gbufferNormalMode?: 'view' | 'view-packed' | 'world' | undefined;
  /** Optional scene-domain render resolution scale in `[0.5, 1.0]` for temporal upscaling (TSR). */
  readonly renderScale?: number | undefined;
  /** Optional custom 3D mesh draws (e.g., ShaderMaterial) executed in the opaque pass. */
  readonly customOpaqueDraws?: readonly KernelStandardCustomDraw[] | undefined;
  /** Optional custom 3D mesh draws (e.g., ShaderMaterial) executed in the transparent pass. */
  readonly customTransparentDraws?: readonly KernelStandardCustomDraw[] | undefined;
  /** Optional custom 3D mesh draws executed in the shadow depth pass per cascade. */
  readonly customShadowDraws?: readonly KernelStandardCustomShadowDraw[] | undefined;
  /** When true, copies/resolves the opaque scene depth into a readable `depth32float` snapshot before transparent draws. */
  readonly needOpaqueDepthSnapshot?: boolean | undefined;
  /** When true, copies the opaque scene color buffer into a readable snapshot before transparent draws. */
  readonly needOpaqueColorSnapshot?: boolean | undefined;
  /** Arbitrary user payload forwarded into installed `KernelRenderFeature` callbacks. */
  readonly userData?: unknown;
}

/**
 * Frame input for callers that already authored & committed `FXK1 SceneDelta` directly into the
 * `RenderKernel` (e.g., `ThreeDirectSceneSink`), eliminating redundant object diffing.
 */
export interface KernelStandardExternalSceneFrameInput
  extends Omit<KernelStandardFrameInput, 'objects'> {
  readonly hasTransparent: boolean;
  readonly skinnedObjectCount?: number | undefined;
  /** Required only when `kernel.supportsScene4Bgl` is false (WebGL2 uniform fallback). */
  readonly fallbackDraws?: readonly KernelUniformFallbackDraw[] | undefined;
}

/**
 * Frame input for multi-frontend composite frames where one or more `KernelSceneSource`s
 * (e.g. Native ECS + Three.js Direct) have already committed their partitioned `FXK1 SceneDelta`s
 * into the shared `KernelStandardSceneRenderer`.
 */
export interface KernelStandardCompositeFrameInput
  extends Omit<KernelStandardFrameInput, 'objects'> {
  readonly hasTransparent?: boolean | undefined;
  readonly skinnedObjectCount?: number | undefined;
  readonly fallbackDraws?: readonly KernelUniformFallbackDraw[] | undefined;
}

/**
 * Incremental frame delta input when the caller (e.g. ForgeAX ECS change-detection queries)
 * already knows exactly which entities spawned, despawned, changed metadata, or moved.
 */
export interface KernelStandardIncrementalFrameInput
  extends Omit<KernelStandardFrameInput, 'objects'> {
  /** Newly spawned or metadata-changed entities (mesh/material/visibility/flags). */
  readonly upserts?: readonly KernelStandardRenderObjectInput[] | undefined;
  /** Entity IDs despawned or removed since the previous frame. */
  readonly removedEntityIds?: readonly number[] | undefined;
  /** Entity IDs whose 4x4 world matrix changed (`dirtyTransformCount` entries). */
  readonly dirtyTransformEntityIds?: ArrayLike<number> | undefined;
  /** Packed column-major 4x4 matrices (`dirtyTransformCount * 16` floats). */
  readonly dirtyTransformMatrices?: Float32Array | undefined;
  readonly dirtyTransformCount?: number | undefined;
}

export interface KernelStandardWitnessFrameResult {
  readonly receipt: import('../contract.js').FrameSubmitReceipt;
  readonly image: import('../contract.js').KernelReadbackResult;
}

export interface KernelStandardRendererOptions {
  readonly shadowMapSize?: number | undefined;
  readonly outputFormat?: GPUTextureFormat | undefined;
  readonly hdrFormat?: GPUTextureFormat | undefined;
  /** When true, final output writes to a transient readback-capable texture rather than swapchain. */
  readonly headless?: boolean | undefined;
  readonly defaultClearColor?: readonly [number, number, number, number] | undefined;
  readonly defaultAmbientColor?: readonly [number, number, number] | undefined;
  /** Alpha convention for `setUiOverlayRgba` pixels (`'premultiplied'` default; `'straight'` for Blitz/ECS RGBA). */
  readonly uiOverlayAlphaMode?: 'premultiplied' | 'straight' | undefined;
  /** When true, retains CPU asset inputs for lossless `recover()` replay after GPU device loss. */
  readonly retainForRecovery?: boolean | undefined;
  /** Opt-in Class 2 half-precision (`enable f16;`) shader path when the GPU device enabled `shader-f16`. */
  readonly shaderFloat16?: boolean | undefined;
}

export interface KernelStandardSceneStats {
  readonly supportsScene4Bgl: boolean;
  readonly graphCompilations: number;
  readonly graphCacheHits: number;
  readonly installedFeatureCount: number;
  readonly objectCount: number;
  readonly meshCount: number;
  readonly materialCount: number;
  readonly textureCount: number;
  readonly samplerCount: number;
  readonly customShaderCount?: number;
  readonly framesSubmitted: number;
  readonly sceneRevision: number;
  readonly shadowCacheHits: number;
  readonly shadowCacheMisses: number;
  readonly lastDirtyTransformCount: number;
  readonly lastUpsertCount: number;
  readonly lastRemoveCount: number;
}

/** Resolved draw item used on the WebGL2 / GLES uniform-buffer fallback path (when `supportsScene4Bgl == false`). */
export interface KernelUniformFallbackDraw {
  readonly layerMask?: number | undefined;
  readonly lightingChannels?: number | undefined;
  readonly entityOrder?: number | undefined;
  readonly meshId: MeshId;
  readonly indexCount: number;
  readonly vertexCount: number;
  readonly isUint32Index: boolean;
  readonly firstIndex: number;
  readonly baseVertex: number;
  readonly firstVertex: number;
  readonly transparent: boolean;
  readonly additive?: boolean | undefined;
  readonly masked?: boolean | undefined;
  readonly alphaCutoff?: number | undefined;
  readonly doubleSided?: boolean | undefined;
  readonly cullMode?: 'back' | 'front' | 'none' | undefined;
  readonly depthWrite?: boolean | undefined;
  readonly depthTest?: boolean | undefined;
  readonly unlit?: boolean | undefined;
  readonly fog?: boolean | undefined;
  readonly vertexColors?: boolean | undefined;
  readonly flatShading?: boolean | undefined;
  readonly flipYBaseColor?: boolean | undefined;
  readonly primitiveTopology?: KernelPrimitiveTopology | undefined;
  readonly baseColor: readonly [number, number, number, number];
  readonly tint?: readonly [number, number, number, number] | undefined;
  readonly emissive: readonly [number, number, number];
  readonly roughness: number;
  readonly metallic: number;
  readonly normalScale?: number | undefined;
  readonly normalScaleY?: number | undefined;
  readonly occlusionStrength?: number | undefined;
  readonly envMapIntensity?: number | undefined;
  readonly uvTransform?: readonly [number, number, number, number, number, number] | undefined;
  readonly worldMatrix: Float32Array;
  readonly castShadow?: boolean | undefined;
  readonly receiveShadow?: boolean | undefined;
  readonly baseColorTexId: TextureId | undefined;
  readonly normalTexId?: TextureId | undefined;
  readonly metallicRoughnessTexId?: TextureId | undefined;
  readonly emissiveTexId?: TextureId | undefined;
  readonly occlusionTexId?: TextureId | undefined;
  readonly samplerId?: SamplerId | undefined;
  readonly skinned?: boolean | undefined;
  readonly skinJoints?: Float32Array | undefined;
  readonly skinInLocalSpace?: boolean | undefined;
}

/** Per-frame context passed to every built-in pass and installed `KernelRenderFeature`. */
export interface KernelStandardPipelineFrame {
  readonly width: number;
  readonly height: number;
  readonly camera: KernelStandardCameraInput;
  readonly skybox: KernelStandardSkyboxInput | undefined;
  readonly clearColor: readonly [number, number, number, number];
  readonly viewUniformOffset: number;
  readonly viewUniformLength: number;
  readonly mainCullId: CullId;
  readonly shadowCullIds: readonly CullId[];
  readonly cascadeCount: number;
  readonly shadowMapSize: number;
  readonly shadowAtlasCols: number;
  readonly shadowAtlasRows: number;
  readonly shadowTileDim: number;
  readonly hasShadowLight: boolean;
  /** True when the shadow depth pass must re-rasterize this frame; false when reusing the cached shadow atlas. */
  readonly renderShadowPass: boolean;
  /** Persistent shadow depth texture ID bound across cached and fresh shadow passes. */
  readonly cachedShadowTextureId: TextureId | undefined;
  /** Persistent single-tile primary directional shadow depth texture ID (tiled atlas tile 0). */
  readonly cachedPrimaryShadowTextureId: TextureId | undefined;
  /** Persistent readable opaque scene depth snapshot bound to transparent materials sampling viewport depth. */
  readonly cachedOpaqueDepthTextureId: TextureId | undefined;
  /** Persistent readable opaque scene color snapshot bound to transparent materials sampling viewport color. */
  readonly cachedOpaqueColorTextureId: TextureId | undefined;
  readonly hasTransparent: boolean;
  readonly skinnedObjectCount: number;
  readonly supportsScene4Bgl: boolean;
  readonly postSampler: SamplerId;
  readonly defaultMaterialSampler: SamplerId;
  readonly defaultShadowSampler: SamplerId;
  readonly shaders: {
    readonly shadow: ShaderProgramId;
    readonly shadowMasked: ShaderProgramId;
    readonly skinnedShadow: ShaderProgramId;
    readonly skinnedShadowMasked: ShaderProgramId;
    readonly depthPrepass: ShaderProgramId;
    readonly depthPrepassSkinned: ShaderProgramId;
    readonly fallbackShadowDepth: ShaderProgramId;
    readonly fallbackShadowDepthSkinned: ShaderProgramId;
    readonly fallbackDepthPrepass: ShaderProgramId;
    readonly fallbackDepthPrepassSkinned: ShaderProgramId;
    readonly contactShadowMask: ShaderProgramId;
    readonly uniformPbrOpaque: ShaderProgramId;
    readonly uniformPbrTransparent: ShaderProgramId;
    readonly uniformPbrOpaqueSkinned: ShaderProgramId;
    readonly uniformPbrTransparentSkinned: ShaderProgramId;
    readonly uniformPbrLineList: ShaderProgramId;
    readonly uniformPbrLineStrip: ShaderProgramId;
    readonly uniformPbrPoints: ShaderProgramId;
    readonly skybox: ShaderProgramId;
    readonly envBackground: ShaderProgramId;
    readonly envBackgroundCube: ShaderProgramId;
    readonly normalOverride: ShaderProgramId;
    readonly depthOverride: ShaderProgramId;
    readonly gbuffer: ShaderProgramId;
    readonly gbufferSkinned: ShaderProgramId;
    readonly ssao: ShaderProgramId;
    readonly ssaoMsaa: ShaderProgramId;
    readonly depthResolveMsaa: ShaderProgramId;
    readonly shadowTileExtract: ShaderProgramId;
    readonly bloomExtractH: ShaderProgramId;
    readonly bloomExtractCompute?: ShaderProgramId | undefined;
    readonly bloomBlurV: ShaderProgramId;
    readonly bloomBlurMips?: readonly ShaderProgramId[] | undefined;
    readonly bloomComposite: ShaderProgramId;
    readonly tonemapLdr: ShaderProgramId;
    readonly tonemapLinearLdr: ShaderProgramId;
    readonly tonemapOutput: ShaderProgramId;
    readonly fxaaOutput: ShaderProgramId;
    readonly presentBlitOutput: ShaderProgramId;
    readonly debugLines: ShaderProgramId;
    readonly uiOverlayOutput: ShaderProgramId;
    readonly uiLayerOutput: ShaderProgramId;
  };
  readonly defaultWhiteTexture: TextureId;
  readonly defaultFlatNormalTexture: TextureId;
  readonly defaultShadowTexture: TextureId;
  readonly hasContactShadow: boolean;
  readonly contactShadowUboBytes: Uint8Array;
  readonly colorLutTextureId: TextureId;
  readonly fallbackSceneUboBytes: Uint8Array;
  readonly fallbackSkinTexId: DynamicTextureId | undefined;
  readonly fallbackSkinOffsets: readonly number[];
  readonly backgroundTextureId: TextureId | undefined;
  readonly backgroundUboBytes: Uint8Array;
  readonly backgroundCubeTextureId: TextureId | undefined;
  readonly backgroundCubeUboBytes: Uint8Array;
  readonly envCubeTextureId: TextureId | undefined;
  readonly skipScene4BglDraw: boolean;
  readonly stencilRef: number | undefined;
  readonly sampleCount: 1 | 4;
  readonly uiOverlayTexId: DynamicTextureId | undefined;
  readonly uiOverlayActive: boolean;
  readonly debugLineBuffer: BufferId | undefined;
  readonly debugLineVertexCount: number;
  readonly readbackTicketId: number | undefined;
  readonly hdrReadbackTicketId: number | undefined;
  readonly ldrReadbackTicketId: number | undefined;
  readonly snapshotCopies?: readonly KernelStandardSnapshotCopy[] | undefined;
  readonly extraReadbacks?: readonly KernelStandardExtraReadback[] | undefined;
  readonly outputTextureId: TextureOrTempId | undefined;
  readonly outputTextureIds: readonly TextureOrTempId[];
  readonly outputColorLayer: number;
  readonly outputColorMipLevel: number;
  readonly outputDepthTextureId: TextureOrTempId | undefined;
  readonly clearColorOp: 'clear' | 'load';
  readonly clearDepthOp: 'clear' | 'load';
  readonly overrideShaderId: ShaderProgramId | 0;
  readonly customOpaqueDraws: readonly KernelStandardCustomDraw[];
  readonly customTransparentDraws: readonly KernelStandardCustomDraw[];
  readonly customShadowDraws: readonly KernelStandardCustomShadowDraw[];
  readonly customShadowQueues: readonly {
    readonly queue: number;
    readonly shaderId: ShaderProgramId;
  }[];
  readonly fallbackDraws: readonly KernelUniformFallbackDraw[];
  readonly fallbackLightDir: readonly [number, number, number];
  readonly fallbackLightColorIntensity: readonly [number, number, number, number];
  readonly fallbackAmbient: readonly [number, number, number, number];
  readonly fallbackFog0: readonly [number, number, number, number];
  readonly fallbackFog1: readonly [number, number, number, number];
  readonly cascadeVps: readonly Float32Array[];
  readonly cascadeViewUboBytes: readonly Uint8Array[];
  readonly skyboxUboBytes: Uint8Array;
  readonly aoUboBytes: Uint8Array;
  readonly bloomUboBytes: Uint8Array;
  readonly bloomBlurUboBytes: readonly Uint8Array[];
  readonly tonemapUboBytes: Uint8Array;
  readonly fxaaUboBytes: Uint8Array;
  readonly lensPost: import('./lens-post.js').LensPostFrameHandles;
  readonly motionBlur: import('./motion-blur.js').MotionBlurFrameHandles;
  /** Mutable scratch slot storing the shadow map binding set created after the shadow pass. */
  shadowBindSet: BindingSetId | 0;
  readonly lights?: readonly KernelStandardLightInput[] | undefined;
  readonly gbufferNormalMode?: 'view' | 'view-packed' | 'world' | undefined;
  readonly renderScale?: number | undefined;
  readonly deltaSeconds?: number | undefined;
  readonly elapsedSeconds?: number | undefined;
  readonly userData: unknown;
  /** Low-level escape hatch if a feature needs to record directly onto the frame recorder. */
  readonly recorder?: FrameRecorder | undefined;
}
