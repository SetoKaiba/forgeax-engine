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
import type { CullId } from '../handles.js';
import type { LensFlareConsumerKind } from './lens-post.js';
import { kernelMat4Invert, kernelMat4LookAt, kernelMat4Multiply, kernelMat4Ortho } from './math.js';
import { writeKernelMaterialUniform } from './shared-shaders.js';
import type { KernelStandardGraphTopology } from './standard-graph.js';
import type {
  KernelStandardCameraInput,
  KernelStandardFrameInput,
  KernelStandardLightInput,
  KernelStandardMaterialInput,
  KernelStandardPipelineFrame,
  KernelStandardPlanarCaptureInput,
  KernelStandardPointShadowState,
  KernelStandardTextureInput,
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
    (arrayLayerCount === 1 || arrayLayerCount === 6) &&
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
    Number(topology.supportsScene4Bgl),
    Number(topology.supportsCompute === true),
    topology.hasShadowLight
      ? `${topology.shadowAtlasDim}x${topology.shadowAtlasHeight ?? topology.shadowAtlasDim}`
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

const MAX_KERNEL_LIGHTS = 48;
const MAX_LIGHT_SOURCE_EXT_SLOTS = 6;

function packLightExtraUniforms(
  f: Float32Array,
  lights: readonly KernelStandardLightInput[],
  pointShadow: KernelStandardPointShadowState | undefined,
): void {
  const lightCount = Math.min(lights.length, MAX_KERNEL_LIGHTS);
  for (let i = 0; i < lightCount; i++) {
    const l = lights[i] as KernelStandardLightInput;
    const base = 140 + i * 4;
    const shInt = Math.max(0, Math.min(1, l.shadowIntensity ?? 1.0));
    if (l.kind === 'rect') {
      const hh = l.rectHalfHeight;
      f[base] = hh?.[0] ?? 0;
      f[base + 1] = hh?.[1] ?? 1;
      f[base + 2] = hh?.[2] ?? 0;
      f[base + 3] = hh?.[3] ?? 0.5;
      continue;
    }
    if (l.kind === 'point') {
      if (pointShadow !== undefined && i === pointShadow.lightIndex) {
        f[base] = pointShadow.baseSlot * 4 + shInt;
        f[base + 1] = l.decay ?? 2.0;
        f[base + 2] = pointShadow.near;
        f[base + 3] = pointShadow.far;
      } else {
        f[base] = -1;
        f[base + 1] = l.decay ?? 2.0;
        f[base + 2] = 0;
        f[base + 3] = 0;
      }
      continue;
    }
    const outerCos = l.outerConeCos ?? 0.5;
    f[base] =
      l.innerConeCos !== undefined
        ? Math.max(outerCos, Math.min(1.0, l.innerConeCos))
        : Math.min(1.0, outerCos + (1.0 - outerCos) * 0.35);
    f[base + 1] = l.decay ?? 2.0;
    f[base + 2] = shInt;
  }
}

function packLightSourceExtSlots(
  f: Float32Array,
  lights: readonly KernelStandardLightInput[],
  metaOffset: number,
  renderFlags: number,
  viewportPacked = 0,
): void {
  const u32 = new Uint32Array(f.buffer, f.byteOffset, f.length);
  const extOffset = metaOffset + 4;
  const lightCount = Math.min(lights.length, MAX_KERNEL_LIGHTS);
  let packedLo = 0;
  let packedHi = 0;
  let slot = 0;
  for (let i = 0; i < lightCount && slot < MAX_LIGHT_SOURCE_EXT_SLOTS; i++) {
    const l = lights[i] as KernelStandardLightInput;
    const ax = l.sourceHalfAxis;
    const rad = l.sourceRadius !== undefined && l.sourceRadius > 0 ? l.sourceRadius : 0;
    const hasAxis = ax !== undefined && (ax[0] !== 0 || ax[1] !== 0 || ax[2] !== 0);
    if (!hasAxis && rad <= 0) continue;
    const base = extOffset + slot * 4;
    f[base] = ax?.[0] ?? 0;
    f[base + 1] = ax?.[1] ?? 0;
    f[base + 2] = ax?.[2] ?? 0;
    f[base + 3] = rad;
    const tag = (i + 1) & 0xff;
    if (slot < 4) packedLo = (packedLo | (tag << (slot * 8))) >>> 0;
    else packedHi = (packedHi | (tag << ((slot - 4) * 8))) >>> 0;
    slot += 1;
  }
  if (slot > 0) {
    packedHi = (packedHi | ((slot & 0xff) << 24)) >>> 0;
  }
  u32[metaOffset] = packedLo;
  u32[metaOffset + 1] = packedHi;
  u32[metaOffset + 2] = renderFlags >>> 0;
  u32[metaOffset + 3] = viewportPacked >>> 0;
}

export function encodeStandardViewRenderFlags(
  input: Omit<KernelStandardFrameInput, 'objects'>,
  shadowLight: KernelStandardLightInput | undefined,
  hasContactShadow = false,
): number {
  const filterCode =
    shadowLight?.shadowFilter !== undefined && Number.isFinite(shadowLight.shadowFilter)
      ? Math.max(0, Math.min(15, Math.round(shadowLight.shadowFilter)))
      : 0;
  let flags = filterCode;
  if (shadowLight?.shadowBiasMode === 'constant') flags |= 16;
  if (input.camera.fogStartsAtMirror === true) flags |= 32;
  if (hasContactShadow) flags |= 64;
  return flags >>> 0;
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

export function packStandardViewTailUniforms(
  f: Float32Array,
  input: Omit<KernelStandardFrameInput, 'objects'>,
  pointShadow: KernelStandardPointShadowState | undefined,
  shadowNormalBias: number,
  shadowLight: KernelStandardLightInput | undefined,
  hasContactShadow: boolean,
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
  packLightExtraUniforms(f, input.lights, pointShadow);
  const viewMatOffset = 140 + MAX_KERNEL_LIGHTS * 4;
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
  packLightSourceExtSlots(
    f,
    input.lights,
    viewMatOffset + 24,
    encodeStandardViewRenderFlags(input, shadowLight, hasContactShadow),
    viewportPacked,
  );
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

export function packMaterialParams(input: KernelStandardMaterialInput, out: Float32Array): void {
  const transparent =
    input.transparent === true || input.alphaMode === 'blend' || input.additive === true;
  const extraFlags =
    ((input.alphaCutoff ?? 0) > 0 ? 2 : 0) |
    (input.unlit === true ? 8 : 0) |
    (input.flipYBaseColor === true ? 16 : 0) |
    (input.vertexColors === true ? 32 : 0) |
    (input.fog === false ? 64 : 0) |
    (input.flatShading === true ? 128 : 0) |
    (input.alphaHash === true ? 256 : 0) |
    (input.alphaToCoverage === true ? 512 : 0) |
    (input.premultipliedAlpha === true ? 1024 : 0) |
    (input.noBlending === true ? 2048 : 0);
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
