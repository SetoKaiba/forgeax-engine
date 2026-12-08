// Internal pure packing, topology, texture-upload, and culling helpers for KernelStandardSceneRenderer.

import { CULL_FLAG_INCLUDE_SHADOW_ONLY, type RenderKernelExecutionTarget } from '../contract.js';
import {
  gpuTextureFormatToCode,
  isCompressedTextureFormat,
  TEXTURE_FORMAT_DEPTH32_FLOAT,
  TEXTURE_FORMAT_RGBA8_UNORM,
  TEXTURE_FORMAT_RGBA8_UNORM_SRGB,
  type TextureFormatCode,
} from '../dynamic-texture.js';
import { type KernelError, ok, type Result } from '../errors.js';
import type { KernelRenderFeature } from '../graph/types.js';
import type { CullId, TextureOrTempId } from '../handles.js';
import { quantizeDistSqU16 } from '../scene-objects.js';
import type { LensFlareConsumerKind } from './lens-post.js';
import {
  kernelMat4Invert,
  kernelMat4LookAt,
  kernelMat4Multiply,
  kernelMat4Ortho,
  kernelMat4Perspective,
} from './math.js';
import type { KernelViewUniform } from './shared-shaders.js';
import { writeKernelMaterialUniform } from './shared-shaders.js';
import type { KernelStandardGraphTopology } from './standard-graph.js';
import { POINT_CUBE_FACES } from './standard-renderer-resources.js';
import type {
  KernelStandardCameraInput,
  KernelStandardFrameInput,
  KernelStandardLightInput,
  KernelStandardMaterialInput,
  KernelStandardPipelineFrame,
  KernelStandardPlanarCaptureInput,
  KernelStandardPointShadowState,
  KernelStandardTextureInput,
  KernelUniformFallbackDraw,
} from './types.js';

export const MATERIAL_UBO_FLOATS = 36;
const GPU_TEX_COPY_DST = 0x02;
export const GPU_TEX_TEXTURE_BINDING = 0x04;
export const GPU_TEX_RENDER_ATTACHMENT = 0x10;

export function writeMaterialUvTransform(
  out: Float32Array,
  uv: KernelStandardMaterialInput['uvTransform'],
): void {
  if (uv === undefined) {
    out[16] = 1;
    out[17] = 0;
    out[18] = 0;
    out[19] = 1;
    out[20] = 0;
    out[21] = 0;
  } else {
    out[16] = uv[0];
    out[17] = uv[1];
    out[18] = uv[2];
    out[19] = uv[3];
    out[20] = uv[4];
    out[21] = uv[5];
  }
  out[22] = 0;
  out[23] = 0;
}

export function encodeFeatureTopologyKey(
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
): string {
  const parts: string[] = [];
  for (const f of features) {
    if (f.enabled !== false) parts.push(`${f.stage}:${f.name}`);
  }
  return parts.join(',');
}

export function isFloat32FormatCode(code: TextureFormatCode): boolean {
  return code === 12 || code === 13 || code === 17;
}

export function resolveTextureUploadConfig(input: KernelStandardTextureInput): {
  readonly width: number;
  readonly height: number;
  readonly format: TextureFormatCode;
  readonly arrayLayerCount: number;
  readonly mipLevelCount: number;
  readonly shouldGenerateMips: boolean;
  readonly usage: number;
  readonly payload: Uint8Array | undefined;
} {
  const width = Math.max(1, input.width | 0);
  const height = Math.max(1, input.height | 0);
  const format: TextureFormatCode =
    input.format === undefined
      ? ((input.srgb === true
          ? TEXTURE_FORMAT_RGBA8_UNORM_SRGB
          : TEXTURE_FORMAT_RGBA8_UNORM) as TextureFormatCode)
      : typeof input.format === 'string'
        ? gpuTextureFormatToCode(input.format)
        : input.format;
  const arrayLayerCount = Math.max(1, input.arrayLayerCount ?? 1);
  const canMipGen =
    input.generateMips === true &&
    input.dimension !== '3d' &&
    !isFloat32FormatCode(format) &&
    !isCompressedTextureFormat(format) &&
    format !== TEXTURE_FORMAT_DEPTH32_FLOAT &&
    format !== 14 &&
    format !== 15;
  const maxMips = Math.floor(Math.log2(Math.max(width, height))) + 1;
  const mipLevelCount = Math.max(1, (input.mipLevelCount ?? (canMipGen ? maxMips : 1)) | 0);
  const shouldGenerateMips = canMipGen && mipLevelCount > 1;
  const usage =
    GPU_TEX_TEXTURE_BINDING |
    GPU_TEX_COPY_DST |
    (shouldGenerateMips ? GPU_TEX_RENDER_ATTACHMENT : 0);
  const rawPayload = input.data ?? input.rgbaBytes;
  const payload =
    rawPayload === undefined
      ? undefined
      : rawPayload instanceof Uint8Array
        ? rawPayload
        : new Uint8Array(rawPayload.buffer, rawPayload.byteOffset, rawPayload.byteLength);
  return {
    width,
    height,
    format,
    arrayLayerCount,
    mipLevelCount,
    shouldGenerateMips,
    usage,
    payload,
  };
}

export function shadowMatricesEqual(
  prev: readonly Float32Array[],
  next: readonly Float32Array[],
  cascadeCount: number,
): boolean {
  for (let c = 0; c < cascadeCount; c++) {
    const a = prev[c] as Float32Array;
    const b = next[c] as Float32Array;
    for (let i = 0; i < 16; i++) {
      if (Math.abs((a[i] as number) - (b[i] as number)) > 1e-6) return false;
    }
  }
  return true;
}

function isMsaaSupportedColorFormat(format: GPUTextureFormat): boolean {
  return format !== 'rgba32float' && format !== 'rg32float' && format !== 'r32float';
}

export function resolveStandardSampleCount(
  input: Omit<KernelStandardFrameInput, 'objects'>,
  directTargetOutput: boolean,
  outputColorFormats: readonly GPUTextureFormat[],
): 1 | 4 {
  if (input.camera.sampleCount !== 4) return 1;
  if (!directTargetOutput) return 4;
  if (
    input.outputColorLayer !== undefined ||
    input.camera.clearColorOp === 'load' ||
    input.camera.clearDepthOp === 'load'
  ) {
    return 1;
  }
  return outputColorFormats.every(isMsaaSupportedColorFormat) ? 4 : 1;
}

function resolveLensPostTopology(
  input: Omit<KernelStandardFrameInput, 'objects'>,
  directTargetOutput: boolean,
): Pick<
  KernelStandardGraphTopology,
  | 'hasChromaticAberration'
  | 'hasLensEffectsOutput'
  | 'hasBarrelDistortion'
  | 'hasLensFlare'
  | 'lensFlareConsumerKind'
  | 'lensFlarePortable'
  | 'hasMotionBlur'
> {
  const lens = input.camera.lensEffects;
  const mb = input.camera.motionBlur;
  const lensFlarePortable = input.camera.lensFlare?.portable === true;
  const hasWhiteBalance =
    (input.camera.outputEffects?.temperature ?? 6504) !== 6504 ||
    (input.camera.outputEffects?.tint ?? 0) !== 0;
  const lensFlareConsumerKind: LensFlareConsumerKind = hasWhiteBalance
    ? 'white-balance'
    : lensFlarePortable
      ? 'portable'
      : 'grade';
  return {
    hasChromaticAberration: !directTargetOutput && (lens?.chromaticAberration ?? 0) > 0,
    hasLensEffectsOutput:
      !directTargetOutput &&
      ((lens?.vignetteIntensity ?? 0) > 0 || (lens?.grainIntensity ?? 0) > 0),
    hasBarrelDistortion:
      !directTargetOutput && Math.abs(input.camera.barrelDistortionStrength ?? 0) > 1e-6,
    hasLensFlare: !directTargetOutput && input.camera.lensFlare !== undefined,
    lensFlareConsumerKind,
    lensFlarePortable,
    hasMotionBlur:
      !directTargetOutput && mb !== undefined && mb.shutterAngle > 0 && mb.maxRadiusPixels > 0,
  };
}

export function buildStandardTopologyKey(
  input: Omit<KernelStandardFrameInput, 'objects'>,
  base: {
    readonly hdrFormat: GPUTextureFormat;
    readonly outputFormat: GPUTextureFormat;
    readonly headless: boolean;
    readonly supportsScene4Bgl: boolean;
    readonly supportsCompute?: boolean | undefined;
    readonly hasShadowLight: boolean;
    readonly shadowAtlasDim: number;
    readonly shadowAtlasHeight: number;
    readonly primaryShadowTileDim: number;
    readonly hasTransparent: boolean;
    readonly hasDebugLines: boolean;
    readonly hasUiOverlay: boolean;
    readonly directTargetOutput: boolean;
    readonly outputColorFormats: readonly GPUTextureFormat[];
    readonly hasExternalOutputTarget: boolean;
    readonly hasExternalDepthTarget: boolean;
    readonly hasBackgroundTexture: boolean;
    readonly hasStencil: boolean;
    readonly hasTransmission: boolean;
    readonly hasContactShadow: boolean;
    readonly hasOpaqueDepthSnapshot: boolean;
    readonly hasOpaqueColorSnapshot: boolean;
  },
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
): { readonly topology: KernelStandardGraphTopology; readonly topoKey: string } {
  const sampleCount = resolveStandardSampleCount(
    input,
    base.directTargetOutput,
    base.outputColorFormats,
  );
  const aoEnabled = !base.directTargetOutput && input.camera.ao?.enabled === true;
  const mrtGBuffer =
    !base.directTargetOutput && base.supportsScene4Bgl && input.mrtGBuffer === true;
  const renderScale =
    !base.directTargetOutput && input.renderScale !== undefined && input.renderScale < 0.999
      ? Math.max(0.25, Math.min(1, Math.round(input.renderScale * 100) / 100))
      : undefined;
  const lensTopo = resolveLensPostTopology(input, base.directTargetOutput);
  const topology: KernelStandardGraphTopology = {
    ...base,
    hasSkybox: input.skybox !== undefined,
    sampleCount,
    aoEnabled,
    mrtGBuffer,
    ...(renderScale === undefined ? {} : { renderScale }),
    bloomEnabled: !base.directTargetOutput && input.camera.bloom?.enabled === true,
    fxaaEnabled: !base.directTargetOutput && input.camera.fxaa === true,
    ...lensTopo,
    surfaceWidth: input.width,
    surfaceHeight: input.height,
    hasReadback: input.readbackTicketId !== undefined,
    hasHdrReadback: input.hdrReadbackTicketId !== undefined,
    hasLdrReadback: input.ldrReadbackTicketId !== undefined,
    snapshotCopyCount: input.snapshotCopies?.length ?? 0,
    extraReadbackFormats: input.extraReadbacks?.map((r) => r.format),
  };
  const topoKey = [
    topology.hdrFormat,
    topology.outputFormat,
    Number(topology.headless),
    Number(base.hasExternalOutputTarget),
    Number(base.directTargetOutput),
    base.outputColorFormats.join('+'),
    Number(base.hasExternalDepthTarget),
    Number(base.hasBackgroundTexture),
    Number(base.hasStencil),
    Number(base.hasTransmission),
    Number(base.hasContactShadow),
    Number(base.hasOpaqueDepthSnapshot),
    Number(base.hasOpaqueColorSnapshot),
    Number(topology.supportsScene4Bgl),
    Number(topology.supportsCompute === true),
    topology.hasShadowLight
      ? `${topology.shadowAtlasDim}x${topology.shadowAtlasHeight ?? topology.shadowAtlasDim}:${topology.primaryShadowTileDim ?? 0}`
      : 0,
    Number(topology.hasSkybox),
    Number(topology.hasTransparent),
    sampleCount,
    Number(aoEnabled),
    Number(mrtGBuffer),
    renderScale ?? 1,
    Number(topology.bloomEnabled),
    Number(topology.fxaaEnabled),
    Number(lensTopo.hasChromaticAberration === true),
    Number(lensTopo.hasLensEffectsOutput === true),
    Number(lensTopo.hasBarrelDistortion === true),
    Number(lensTopo.hasMotionBlur === true),
    lensTopo.hasLensFlare === true
      ? `${lensTopo.lensFlareConsumerKind ?? 'grade'}:${Number(lensTopo.lensFlarePortable === true)}`
      : 0,
    Number(topology.hasDebugLines),
    Number(topology.hasUiOverlay),
    Number(topology.hasReadback),
    Number(topology.hasHdrReadback === true),
    Number(topology.hasLdrReadback === true),
    topology.snapshotCopyCount ?? 0,
    topology.extraReadbackFormats?.join(',') ?? '',
    encodeFeatureTopologyKey(features),
  ].join(':');
  return { topology, topoKey };
}

export function encodeStandardViewRenderFlags(
  input: Omit<KernelStandardFrameInput, 'objects'>,
  shadowLight: KernelStandardLightInput | undefined,
  hasContactShadow = false,
  isMsaa = false,
): number {
  const filterCode =
    shadowLight?.shadowFilter !== undefined && Number.isFinite(shadowLight.shadowFilter)
      ? Math.max(0, Math.min(15, Math.round(shadowLight.shadowFilter)))
      : 0;
  let flags = filterCode;
  if (shadowLight?.shadowBiasMode === 'constant') flags |= 16;
  if (input.camera.fogStartsAtMirror === true) flags |= 32;
  if (hasContactShadow) flags |= 64;
  if (isMsaa) flags |= 128;
  if (input.skylight?.irradianceOnly === true) flags |= 256;
  return flags >>> 0;
}

export const BACKGROUND_CUBE_UBO_FLOATS = 32;

export function packBackgroundCubeUniform(
  out: Float32Array,
  invViewProj: Float32Array,
  input: Pick<
    KernelStandardFrameInput,
    | 'backgroundIntensity'
    | 'backgroundBlurriness'
    | 'backgroundRotationRows'
    | 'backgroundCubeMipCount'
    | 'backgroundCubePrefiltered'
  >,
): void {
  out.set(invViewProj, 0);
  const r = input.backgroundRotationRows;
  if (r !== undefined) {
    out[16] = r[0];
    out[17] = r[1];
    out[18] = r[2];
    out[19] = 0;
    out[20] = r[3];
    out[21] = r[4];
    out[22] = r[5];
    out[23] = 0;
    out[24] = r[6];
    out[25] = r[7];
    out[26] = r[8];
    out[27] = 0;
  } else {
    out[16] = 1;
    out[17] = 0;
    out[18] = 0;
    out[19] = 0;
    out[20] = 0;
    out[21] = 1;
    out[22] = 0;
    out[23] = 0;
    out[24] = 0;
    out[25] = 0;
    out[26] = 1;
    out[27] = 0;
  }
  const intensity =
    input.backgroundIntensity !== undefined && Number.isFinite(input.backgroundIntensity)
      ? Math.max(0, input.backgroundIntensity)
      : 1.0;
  const blur =
    input.backgroundBlurriness !== undefined && Number.isFinite(input.backgroundBlurriness)
      ? Math.max(0, Math.min(1, input.backgroundBlurriness))
      : 0;
  const mipCount = Math.max(1, input.backgroundCubeMipCount ?? 1);
  const prefiltered = input.backgroundCubePrefiltered === true;
  const maxSpecMip = prefiltered ? Math.max(0, mipCount - 2) : Math.max(0, mipCount - 1);
  const clampedBlur = Math.min(1, Math.max(0, blur));
  const blurLod =
    clampedBlur <= 0
      ? 0
      : prefiltered
        ? clampedBlur * (1.7 - 0.7 * clampedBlur) * maxSpecMip
        : clampedBlur * maxSpecMip;
  out[28] = intensity;
  out[29] = blurLod;
  out[30] = 0;
  out[31] = 0;
}

function isCameraProjOrtho(proj: Float32Array | undefined): boolean {
  return (
    proj !== undefined &&
    proj.length >= 16 &&
    Math.abs((proj[15] ?? 0) - 1) < 1e-4 &&
    Math.abs(proj[11] ?? 0) < 1e-4
  );
}

function writeViewMatrixOrIdentity(
  f: Float32Array,
  view: Float32Array | undefined,
  offset: number,
): void {
  if (view !== undefined && view.length >= 16) {
    f.set(view.subarray(0, 16), offset);
    return;
  }
  f[offset] = 1;
  f[offset + 5] = 1;
  f[offset + 10] = 1;
  f[offset + 15] = 1;
}

/** Cube shadows the atlas can hold: six of its 28 slots each. Matches `point_shadows` in the view block. */
const MAX_POINT_SHADOW_CASTERS = 4;

export function packStandardViewTailUniforms(
  f: Float32Array,
  input: Omit<KernelStandardFrameInput, 'objects'>,
  pointShadows: readonly KernelStandardPointShadowState[] | undefined,
  shadowNormalBias: number,
  shadowLight: KernelStandardLightInput | undefined,
  hasContactShadow: boolean,
  isMsaa = false,
): void {
  const cp = input.camera.clippingPlane;
  if (cp !== undefined) {
    f[132] = cp[0];
    f[133] = cp[1];
    f[134] = cp[2];
    f[135] = cp[3];
  }
  if (input.envCubeTextureId !== undefined) {
    f[136] = Math.max(0, input.envCubeIntensity ?? 1.0);
    f[137] = Math.max(0, (input.envCubeMipCount ?? 1) - 1);
    f[138] = input.envCubePrefiltered === true ? 1.0 : 0.0;
  }
  f[139] =
    input.gbufferNormalMode === 'view-packed'
      ? 1.0
      : input.gbufferNormalMode === 'world'
        ? 2.0
        : 0.0;
  // point_shadows: up to four cube-shadow casters, each [light index or -1, first atlas slot,
  // near, far]. Other per-light data lives in the light rows.
  for (let slot = 0; slot < MAX_POINT_SHADOW_CASTERS; slot++) {
    const cast = pointShadows?.[slot];
    f[140 + slot * 4] = cast?.lightIndex ?? -1;
    f[141 + slot * 4] = cast?.baseSlot ?? 0;
    f[142 + slot * 4] = cast?.near ?? 0;
    f[143 + slot * 4] = cast?.far ?? 0;
  }
  const viewMatOffset = 140 + MAX_POINT_SHADOW_CASTERS * 4;
  writeViewMatrixOrIdentity(f, input.camera.view, viewMatOffset);
  const cp1 = input.camera.clippingPlane1;
  if (cp1 !== undefined) {
    f[viewMatOffset + 16] = cp1[0];
    f[viewMatOffset + 17] = cp1[1];
    f[viewMatOffset + 18] = cp1[2];
    f[viewMatOffset + 19] = cp1[3];
  }
  f[viewMatOffset + 20] = input.camera.clipIntersection === true ? 1.0 : 0.0;
  f[viewMatOffset + 21] = shadowNormalBias;
  const clipCapsActive =
    input.camera.clipCaps === true &&
    (input.camera.clippingPlane !== undefined || input.camera.clippingPlane1 !== undefined);
  f[viewMatOffset + 22] = clipCapsActive ? 1.0 : 0.0;
  f[viewMatOffset + 23] = isCameraProjOrtho(input.camera.proj) ? 1.0 : 0.0;
  const viewportPacked =
    ((Math.max(1, input.width | 0) & 0xffff) | ((Math.max(1, input.height | 0) & 0xffff) << 16)) >>>
    0;
  // view_flags: [render flags, packed viewport, 0, 0].
  const u32 = new Uint32Array(f.buffer, f.byteOffset, f.length);
  u32[viewMatOffset + 24] = encodeStandardViewRenderFlags(
    input,
    shadowLight,
    hasContactShadow,
    isMsaa,
  );
  u32[viewMatOffset + 25] = viewportPacked >>> 0;
  packPointShadowBiasUniform(f, viewMatOffset + 28, input.lights, pointShadows);
}

function packPointShadowBiasUniform(
  f: Float32Array,
  pointBiasOffset: number,
  lights: readonly KernelStandardLightInput[],
  pointShadows: readonly KernelStandardPointShadowState[] | undefined,
): void {
  const firstPs = pointShadows?.[0];
  const pLight = firstPs !== undefined ? lights[firstPs.lightIndex] : undefined;
  f[pointBiasOffset] =
    pLight?.shadowBias !== undefined && Number.isFinite(pLight.shadowBias)
      ? Math.max(0, pLight.shadowBias)
      : 0.08;
  f[pointBiasOffset + 1] =
    pLight?.shadowNormalBias !== undefined && Number.isFinite(pLight.shadowNormalBias)
      ? Math.max(0, pLight.shadowNormalBias)
      : 0.6;
  f[pointBiasOffset + 2] = pLight?.shadowBiasMode !== undefined ? 1.0 : 0.0;
  f[pointBiasOffset + 3] = pLight?.shadowBiasMode === 'constant' ? 1.0 : 0.0;
}

export function runStandardFrameCulls(
  kernel: RenderKernelExecutionTarget,
  supportsScene4Bgl: boolean,
  renderShadowPass: boolean,
  cascadeCount: number,
  cascadeVps: readonly Float32Array[],
  cascadeCamPositions: readonly [number, number, number][],
  cascadeLayerMasks: Uint32Array,
  camera: KernelStandardCameraInput,
  planarCaptures?: readonly KernelStandardPlanarCaptureInput[],
): Result<
  {
    readonly mainCullId: CullId;
    readonly shadowCullIds: readonly CullId[];
    readonly planarCullIds: readonly CullId[];
  },
  KernelError
> {
  if (!supportsScene4Bgl) {
    return ok({ mainCullId: 1 as CullId, shadowCullIds: [], planarCullIds: [] });
  }
  const shadowCullIds: CullId[] = [];
  if (renderShadowPass) {
    for (let c = 0; c < cascadeCount; c++) {
      const sc = kernel.cull({
        viewProj: cascadeVps[c] as Float32Array,
        cameraPos: cascadeCamPositions[c] as readonly [number, number, number],
        layerMask: cascadeLayerMasks[c] ?? 0xffff_ffff,
        flags: CULL_FLAG_INCLUDE_SHADOW_ONLY,
      });
      if (!sc.ok) return sc;
      shadowCullIds.push(sc.value.cullId);
    }
  }
  const planarCullIds: CullId[] = [];
  if (planarCaptures !== undefined && planarCaptures.length > 0) {
    for (let i = 0; i < planarCaptures.length; i++) {
      const cap = planarCaptures[i] as KernelStandardPlanarCaptureInput;
      const pc = kernel.cull({
        viewProj: cap.camera.viewProj,
        cameraPos: cap.camera.position,
        layerMask: cap.camera.cullMask ?? 0xffff_ffff,
        flags: 0,
      });
      if (!pc.ok) return pc;
      planarCullIds.push(pc.value.cullId);
    }
  }
  const mc = kernel.cull({
    viewProj: camera.viewProj,
    cameraPos: camera.position,
    layerMask: camera.cullMask ?? 0xffff_ffff,
    flags: 0,
  });
  if (!mc.ok) return mc;
  return ok({ mainCullId: mc.value.cullId, shadowCullIds, planarCullIds });
}

function packPhysicalMaterialParams(input: KernelStandardMaterialInput, out: Float32Array): void {
  out[15] = input.sheen ?? 0.0;
  out[24] = input.clearcoat ?? 0.0;
  out[25] = input.clearcoatRoughness ?? 0.0;
  out[26] = input.sheenRoughness ?? 1.0;
  out[27] = input.ior ?? 1.5;
  out[28] = input.sheenColor?.[0] ?? 0.0;
  out[29] = input.sheenColor?.[1] ?? 0.0;
  out[30] = input.sheenColor?.[2] ?? 0.0;
  out[31] = input.transmission ?? 0.0;
  out[32] = input.anisotropy ?? 0.0;
  out[33] = input.anisotropyRotation ?? 0.0;
  out[34] = input.specularIntensity ?? 1.0;
  out[35] = 0.0;
}

function packMaterialExtraFlags(input: KernelStandardMaterialInput): number {
  return (
    ((input.alphaCutoff ?? 0) > 0 ? 2 : 0) |
    (input.unlit === true ? 8 : 0) |
    (input.flipYBaseColor === true ? 16 : 0) |
    (input.vertexColors === true ? 32 : 0) |
    (input.fog === false ? 64 : 0) |
    (input.flatShading === true ? 128 : 0) |
    (input.alphaHash === true ? 256 : 0) |
    (input.alphaToCoverage === true ? 512 : 0) |
    (input.premultipliedAlpha === true ? 1024 : 0) |
    (input.noBlending === true ? 2048 : 0) |
    (input.mirroredFrontFace === true ? 4096 : 0) |
    (input.additive === true ? 8192 : 0)
  );
}

export function packMaterialParams(input: KernelStandardMaterialInput, out: Float32Array): void {
  const transparent =
    input.transparent === true || input.alphaMode === 'blend' || input.additive === true;
  const extraFlags = packMaterialExtraFlags(input);
  writeKernelMaterialUniform(
    out,
    input,
    transparent,
    input.normalTextureKey !== undefined,
    extraFlags,
  );
  const nsX = input.normalScale ?? 1.0;
  out[13] = input.normalScaleY ?? nsX;
  out[14] = input.envMapIntensity ?? 1.0;
  writeMaterialUvTransform(out, input.uvTransform);
  packPhysicalMaterialParams(input, out);
  if (input.extraParams !== undefined && input.extraParams.length > 0) {
    out.set(input.extraParams, MATERIAL_UBO_FLOATS);
  }
}

export function floatArraysEqual(a: Float32Array, b: Float32Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export interface CameraFrustumRays {
  readonly nearPts: readonly number[];
  readonly farPts: readonly number[];
  readonly dNear: number;
  readonly dFar: number;
}

const FRUSTUM_NDC_XY: readonly (readonly [number, number])[] = [
  [-1, -1],
  [1, -1],
  [1, 1],
  [-1, 1],
];

function unprojectNdcPoint(
  invVp: Float32Array,
  nx: number,
  ny: number,
  nz: number,
  out: number[],
): boolean {
  const x =
    (invVp[0] as number) * nx +
    (invVp[4] as number) * ny +
    (invVp[8] as number) * nz +
    (invVp[12] as number);
  const y =
    (invVp[1] as number) * nx +
    (invVp[5] as number) * ny +
    (invVp[9] as number) * nz +
    (invVp[13] as number);
  const z =
    (invVp[2] as number) * nx +
    (invVp[6] as number) * ny +
    (invVp[10] as number) * nz +
    (invVp[14] as number);
  const w =
    (invVp[3] as number) * nx +
    (invVp[7] as number) * ny +
    (invVp[11] as number) * nz +
    (invVp[15] as number);
  if (!Number.isFinite(w) || Math.abs(w) < 1e-6) return false;
  const invW = 1 / w;
  const wx = x * invW;
  const wy = y * invW;
  const wz = z * invW;
  if (!Number.isFinite(wx) || !Number.isFinite(wy) || !Number.isFinite(wz)) return false;
  out.push(wx, wy, wz);
  return true;
}

export function extractCameraFrustumRays(
  viewProj: Float32Array,
  invVpScratch: Float32Array,
  camPos: readonly [number, number, number],
): CameraFrustumRays | undefined {
  kernelMat4Invert(viewProj, invVpScratch);
  const nearPts: number[] = [];
  const farPts: number[] = [];
  for (let i = 0; i < 4; i++) {
    const [nx, ny] = FRUSTUM_NDC_XY[i] as readonly [number, number];
    if (!unprojectNdcPoint(invVpScratch, nx, ny, 0, nearPts)) return undefined;
    if (!unprojectNdcPoint(invVpScratch, nx, ny, 1, farPts)) return undefined;
  }
  let ncx = 0;
  let ncy = 0;
  let ncz = 0;
  let fcx = 0;
  let fcy = 0;
  let fcz = 0;
  for (let i = 0; i < 4; i++) {
    const b = i * 3;
    ncx += (nearPts[b] as number) * 0.25;
    ncy += (nearPts[b + 1] as number) * 0.25;
    ncz += (nearPts[b + 2] as number) * 0.25;
    fcx += (farPts[b] as number) * 0.25;
    fcy += (farPts[b + 1] as number) * 0.25;
    fcz += (farPts[b + 2] as number) * 0.25;
  }
  const fx = fcx - ncx;
  const fy = fcy - ncy;
  const fz = fcz - ncz;
  const fLen = Math.hypot(fx, fy, fz);
  if (!Number.isFinite(fLen) || fLen < 1e-2) return undefined;
  const invF = 1 / fLen;
  const dfx = fx * invF;
  const dfy = fy * invF;
  const dfz = fz * invF;
  const dNear = (ncx - camPos[0]) * dfx + (ncy - camPos[1]) * dfy + (ncz - camPos[2]) * dfz;
  const dFar = (fcx - camPos[0]) * dfx + (fcy - camPos[1]) * dfy + (fcz - camPos[2]) * dfz;
  if (!(dFar > dNear + 1e-2)) return undefined;
  return { nearPts, farPts, dNear, dFar };
}

export function computeCascadeSplitBounds(
  cascadeCount: number,
  maxDist: number,
  splitLambda: number | undefined,
): readonly number[] {
  const splits: number[] = [];
  const nearSplit = 0.1;
  const hasLam = splitLambda !== undefined && Number.isFinite(splitLambda);
  const lam = hasLam ? Math.max(0, Math.min(1, splitLambda)) : 0;
  for (let c = 0; c < cascadeCount; c++) {
    const frac = Math.min(1, (c + 1) / cascadeCount);
    if (hasLam) {
      const logS = nearSplit * (maxDist / nearSplit) ** frac;
      const uniS = nearSplit + frac * (maxDist - nearSplit);
      splits.push(lam * logS + (1 - lam) * uniS);
    } else {
      splits.push(maxDist * frac);
    }
  }
  return splits;
}

export function fitFrustumSliceBoundingSphere(
  rays: CameraFrustumRays,
  sliceNear: number,
  sliceFar: number,
): { readonly cx: number; readonly cy: number; readonly cz: number; readonly radius: number } {
  const span = rays.dFar - rays.dNear;
  const s0 = Math.max(rays.dNear, Math.min(rays.dFar - 0.5, sliceNear));
  const s1 = Math.max(s0 + 0.5, Math.min(rays.dFar, sliceFar));
  const t0 = Math.max(0, Math.min(1, (s0 - rays.dNear) / span));
  const t1 = Math.max(0, Math.min(1, (s1 - rays.dNear) / span));
  const corners = new Float32Array(24);
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < 4; i++) {
    const b = i * 3;
    const nx = rays.nearPts[b] as number;
    const ny = rays.nearPts[b + 1] as number;
    const nz = rays.nearPts[b + 2] as number;
    const dx = (rays.farPts[b] as number) - nx;
    const dy = (rays.farPts[b + 1] as number) - ny;
    const dz = (rays.farPts[b + 2] as number) - nz;
    const p0x = nx + dx * t0;
    const p0y = ny + dy * t0;
    const p0z = nz + dz * t0;
    const p1x = nx + dx * t1;
    const p1y = ny + dy * t1;
    const p1z = nz + dz * t1;
    corners[i * 3] = p0x;
    corners[i * 3 + 1] = p0y;
    corners[i * 3 + 2] = p0z;
    corners[12 + i * 3] = p1x;
    corners[12 + i * 3 + 1] = p1y;
    corners[12 + i * 3 + 2] = p1z;
    cx += (p0x + p1x) * 0.125;
    cy += (p0y + p1y) * 0.125;
    cz += (p0z + p1z) * 0.125;
  }
  let maxR = 0.5;
  for (let i = 0; i < 8; i++) {
    const b = i * 3;
    const r = Math.hypot(
      (corners[b] as number) - cx,
      (corners[b + 1] as number) - cy,
      (corners[b + 2] as number) - cz,
    );
    if (r > maxR) maxR = r;
  }
  return { cx, cy, cz, radius: maxR * 1.02 };
}

export function buildSnappedCascadeOrthoVp(
  center: readonly [number, number, number],
  radius: number,
  dir: readonly [number, number, number],
  up: readonly [number, number, number],
  pullback: number,
  tileDim: number,
  viewScratch: Float32Array,
  orthoScratch: Float32Array,
  vpOut: Float32Array,
  eyeOut: [number, number, number],
): void {
  const rawEye: [number, number, number] = [
    center[0] - dir[0] * pullback,
    center[1] - dir[1] * pullback,
    center[2] - dir[2] * pullback,
  ];
  kernelMat4LookAt(rawEye, center, up, viewScratch);
  const texelWorld = (2 * radius) / Math.max(1, tileDim);
  const rx = viewScratch[0] as number;
  const ry = viewScratch[4] as number;
  const rz = viewScratch[8] as number;
  const ux = viewScratch[1] as number;
  const uy = viewScratch[5] as number;
  const uz = viewScratch[9] as number;
  const projX = center[0] * rx + center[1] * ry + center[2] * rz;
  const projY = center[0] * ux + center[1] * uy + center[2] * uz;
  const snapDx = Math.floor(projX / texelWorld) * texelWorld - projX;
  const snapDy = Math.floor(projY / texelWorld) * texelWorld - projY;
  const snappedCenter: [number, number, number] = [
    center[0] + rx * snapDx + ux * snapDy,
    center[1] + ry * snapDx + uy * snapDy,
    center[2] + rz * snapDx + uz * snapDy,
  ];
  eyeOut[0] = snappedCenter[0] - dir[0] * pullback;
  eyeOut[1] = snappedCenter[1] - dir[1] * pullback;
  eyeOut[2] = snappedCenter[2] - dir[2] * pullback;
  kernelMat4LookAt(eyeOut, snappedCenter, up, viewScratch);
  kernelMat4Ortho(-radius, radius, -radius, radius, 0.5, pullback + radius * 2, orthoScratch);
  kernelMat4Multiply(orthoScratch, viewScratch, vpOut);
}

function applyExplicitCascadeSplits(
  f: Float32Array,
  explicitSplits: readonly number[],
  maxDist: number,
  isMainView: boolean,
  useCachedShadowVps: boolean,
  cachedSplits: Float32Array,
  lastShadowCascadeSplits: Float32Array,
): void {
  for (let c = 0; c < 3; c++) {
    const raw = explicitSplits[Math.min(c, explicitSplits.length - 1)] ?? maxDist;
    const val = Number.isFinite(raw) && raw > 0 ? raw : maxDist;
    if (isMainView && (!useCachedShadowVps || (lastShadowCascadeSplits[c] ?? 0) <= 0)) {
      lastShadowCascadeSplits[c] = val;
    }
    const cached = cachedSplits[c] ?? 0;
    f[80 + c] = useCachedShadowVps && cached > 0 ? cached : val;
  }
}

export function packStandardCascadeSplits(
  view: KernelViewUniform,
  f: Float32Array,
  shadowLight: KernelStandardLightInput | undefined,
  camera: KernelStandardCameraInput,
  isMainView: boolean,
  useCachedShadowVps: boolean,
  lastShadowCascadeSplits: Float32Array,
  cachedSplitsOverride?: Float32Array,
): void {
  view.cascadeSplits(shadowLight, camera);
  const maxDist = Math.max(2, shadowLight?.shadowDistance ?? 24);
  const explicitSplits = shadowLight?.shadowCascadeSplits;
  const cachedSplits = cachedSplitsOverride ?? lastShadowCascadeSplits;
  if (explicitSplits !== undefined && explicitSplits.length > 0) {
    applyExplicitCascadeSplits(
      f,
      explicitSplits,
      maxDist,
      isMainView,
      useCachedShadowVps,
      cachedSplits,
      lastShadowCascadeSplits,
    );
    return;
  }
  for (let c = 0; c < 3; c++) {
    if (isMainView) {
      lastShadowCascadeSplits[c] = f[80 + c] ?? maxDist * ((c + 1) * 0.25);
    } else if (useCachedShadowVps && (cachedSplits[c] ?? 0) > 0) {
      f[80 + c] = cachedSplits[c] as number;
    }
  }
}

export function resolveStandardShadowBiases(
  shadowLight: KernelStandardLightInput | undefined,
  vp0: Float32Array | undefined,
): {
  readonly shadowBias: number;
  readonly shadowNormalBias: number;
} {
  const sz0 = vp0 !== undefined ? Math.hypot(vp0[2] ?? 0, vp0[6] ?? 0, vp0[10] ?? 0) : 0;
  const defaultShadowBias = sz0 > 1e-6 ? Math.min(0.0025, Math.max(0.00015, 0.08 * sz0)) : 0.0025;
  const shadowBias =
    shadowLight?.shadowBias !== undefined && Number.isFinite(shadowLight.shadowBias)
      ? shadowLight.shadowBias
      : defaultShadowBias;
  const shadowNormalBias =
    shadowLight?.shadowNormalBias !== undefined && Number.isFinite(shadowLight.shadowNormalBias)
      ? Math.max(0, shadowLight.shadowNormalBias)
      : 0.04;
  return { shadowBias, shadowNormalBias };
}

function resolveOutputTextureIds(
  input: Omit<KernelStandardFrameInput, 'objects'>,
): readonly TextureOrTempId[] {
  if (input.outputTextureIds !== undefined && input.outputTextureIds.length > 0) {
    return input.outputTextureIds;
  }
  return input.outputTextureId !== undefined ? [input.outputTextureId] : [];
}

function hasPostProcessingEnabled(input: Omit<KernelStandardFrameInput, 'objects'>): boolean {
  return (
    input.camera.ao?.enabled === true ||
    input.camera.sampleCount === 4 ||
    input.camera.bloom?.enabled === true ||
    input.camera.fxaa === true ||
    input.camera.outputEffects !== undefined ||
    input.skybox !== undefined
  );
}

export function resolveDirectOutputConfig(
  input: Omit<KernelStandardFrameInput, 'objects'>,
  headless: boolean,
  outputFormat: GPUTextureFormat,
): {
  readonly outputTextureIds: readonly TextureOrTempId[];
  readonly hasExternalOutputTarget: boolean;
  readonly directTargetOutput: boolean;
  readonly outputColorFormats: readonly GPUTextureFormat[];
} {
  const outputTextureIds = resolveOutputTextureIds(input);
  const hasExternalOutputTarget = outputTextureIds.length > 0;
  const isSwapchainPreserve =
    !hasExternalOutputTarget &&
    !headless &&
    !hasPostProcessingEnabled(input) &&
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
        ? [outputFormat]
        : outputTextureIds.map(() => outputFormat);
  return { outputTextureIds, hasExternalOutputTarget, directTargetOutput, outputColorFormats };
}

export function computeSingleCascadeMatrix(
  c: number,
  cascadeCount: number,
  light: KernelStandardLightInput,
  dir: readonly [number, number, number],
  up: readonly [number, number, number],
  target: readonly [number, number, number],
  baseDist: number,
  shadowMapSize: number,
  frustumRays: CameraFrustumRays | undefined,
  splits: readonly number[],
  shadowViewScratch: Float32Array,
  shadowOrthoScratch: Float32Array,
  vpOut: Float32Array,
  camPosOut: [number, number, number],
): Float32Array {
  const explicitVp = light.shadowCascadeVps?.[c] ?? (c === 0 ? light.shadowViewProj : undefined);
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
      shadowMapSize,
      shadowViewScratch,
      shadowOrthoScratch,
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
    shadowOrthoScratch,
  );
  kernelMat4LookAt(camPosOut, target, up, shadowViewScratch);
  kernelMat4Multiply(shadowOrthoScratch, shadowViewScratch, vpOut);
  return vpOut;
}

export function computePointShadowFaces(
  baseSlot: number,
  camera: KernelStandardCameraInput,
  light: KernelStandardLightInput,
  cascadeLayerMasks: Uint32Array,
  cascadeVps: readonly Float32Array[],
  cascadeCamPositions: readonly [number, number, number][],
  cascadeViewUboF32: readonly Float32Array[],
  shadowViewScratch: Float32Array,
  shadowOrthoScratch: Float32Array,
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
  kernelMat4Perspective(Math.PI * 0.5, 1.0, near, far, shadowOrthoScratch);
  for (let f = 0; f < 6; f++) {
    const slot = baseSlot + f;
    cascadeLayerMasks[slot] = (light.shadowLayerMask ?? 0xffff_ffff) >>> 0;
    const face = POINT_CUBE_FACES[f] as (typeof POINT_CUBE_FACES)[number];
    const vpOut = cascadeVps[slot] as Float32Array;
    const camPos = cascadeCamPositions[slot] as [number, number, number];
    camPos[0] = pos[0];
    camPos[1] = pos[1];
    camPos[2] = pos[2];
    const target: readonly [number, number, number] = [
      pos[0] + face.dir[0],
      pos[1] + face.dir[1],
      pos[2] + face.dir[2],
    ];
    kernelMat4LookAt(pos, target, face.up, shadowViewScratch);
    kernelMat4Multiply(shadowOrthoScratch, shadowViewScratch, vpOut);
    const cUbo = cascadeViewUboF32[slot] as Float32Array;
    cUbo.set(camera.viewProj, 0);
    cUbo.set(vpOut, 16);
  }
  return { near, far, pos };
}

export function computeSpotOrPointShadowMatrix(
  slot: number,
  camera: KernelStandardCameraInput,
  light: KernelStandardLightInput,
  cascadeLayerMasks: Uint32Array,
  cascadeVps: readonly Float32Array[],
  cascadeCamPositions: readonly [number, number, number][],
  cascadeViewUboF32: readonly Float32Array[],
  shadowViewScratch: Float32Array,
  shadowOrthoScratch: Float32Array,
): void {
  cascadeLayerMasks[slot] = (light.shadowLayerMask ?? 0xffff_ffff) >>> 0;
  const vpOut = cascadeVps[slot] as Float32Array;
  const pos = light.position ?? [0, 5, 0];
  const camPos = cascadeCamPositions[slot] as [number, number, number];
  camPos[0] = pos[0];
  camPos[1] = pos[1];
  camPos[2] = pos[2];
  if (light.shadowViewProj !== undefined) {
    vpOut.set(light.shadowViewProj.subarray(0, 16), 0);
  } else {
    const dir = light.direction ?? [0, -1, 0];
    const dLen = Math.hypot(dir[0], dir[1], dir[2]);
    let dx = 0;
    let dy = -1;
    let dz = 0;
    if (dLen > 1e-5) {
      dx = dir[0] / dLen;
      dy = dir[1] / dLen;
      dz = dir[2] / dLen;
    }
    const target: readonly [number, number, number] = light.shadowTarget ?? [
      pos[0] + dx,
      pos[1] + dy,
      pos[2] + dz,
    ];
    const up: readonly [number, number, number] = Math.abs(dy) > 0.95 ? [0, 0, 1] : [0, 1, 0];
    if (light.kind === 'directional') {
      const baseDist = Math.max(2, light.shadowDistance ?? 24);
      const halfExtent = baseDist * 0.5;
      camPos[0] = target[0] - dx * baseDist;
      camPos[1] = target[1] - dy * baseDist;
      camPos[2] = target[2] - dz * baseDist;
      kernelMat4Ortho(
        -halfExtent,
        halfExtent,
        -halfExtent,
        halfExtent,
        0.5,
        baseDist * 2.5,
        shadowOrthoScratch,
      );
      kernelMat4LookAt(camPos, target, up, shadowViewScratch);
      kernelMat4Multiply(shadowOrthoScratch, shadowViewScratch, vpOut);
    } else {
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
      kernelMat4Perspective(fov, 1.0, near, far, shadowOrthoScratch);
      kernelMat4LookAt(pos, target, up, shadowViewScratch);
      kernelMat4Multiply(shadowOrthoScratch, shadowViewScratch, vpOut);
    }
  }
  const cUbo = cascadeViewUboF32[slot] as Float32Array;
  cUbo.set(camera.viewProj, 0);
  cUbo.set(vpOut, 16);
}

export function packSkyboxUniform(
  out: Float32Array,
  invViewProj: Float32Array,
  skybox: NonNullable<KernelStandardFrameInput['skybox']>,
): void {
  out.set(invViewProj, 0);
  out[16] = skybox.zenithColor[0];
  out[17] = skybox.zenithColor[1];
  out[18] = skybox.zenithColor[2];
  out[19] = skybox.intensity ?? 1.0;
  out[20] = skybox.horizonColor[0];
  out[21] = skybox.horizonColor[1];
  out[22] = skybox.horizonColor[2];
  out[23] = 0;
  const g = skybox.groundColor ?? skybox.horizonColor;
  out[24] = g[0];
  out[25] = g[1];
  out[26] = g[2];
  out[27] = 0;
}

export function selectVisibleFallbackDraws(
  draws: readonly KernelUniformFallbackDraw[],
  camera: KernelStandardCameraInput,
  visible: KernelUniformFallbackDraw[],
  transparent: KernelUniformFallbackDraw[],
): void {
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
