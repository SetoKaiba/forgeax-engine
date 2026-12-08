// Internal resource, shader-program, and material-setup helpers extracted from standard-renderer.ts.

import type {
  KernelAssetApi,
  KernelCustomMaterialBinding,
  KernelMaterialDesc,
  RenderKernelExecutionTarget,
} from '../contract.js';
import {
  TEXTURE_FORMAT_DEPTH32_FLOAT,
  TEXTURE_FORMAT_RGBA8_UNORM,
  type TextureFormatCode,
} from '../dynamic-texture.js';
import { type KernelError, ok, type Result } from '../errors.js';
import type { MaterialId, MeshId, SamplerId, ShaderProgramId, TextureId } from '../handles.js';
import {
  LAYOUT_FAMILY_SCENE_4BGL,
  RENDER_STATE_ADDITIVE_BLEND,
  RENDER_STATE_ALPHA_BLEND,
  RENDER_STATE_CULL_BACK,
  RENDER_STATE_CULL_FRONT,
  RENDER_STATE_CULL_NONE,
  RENDER_STATE_DEPTH_ALWAYS,
  RENDER_STATE_DEPTH_LESS_EQUAL,
  RENDER_STATE_DEPTH_WRITE,
} from '../pso-key.js';
import { BuiltinResources, RENDER_ENTRY_POINTS } from './builtin-resources.js';
import {
  KERNEL_VERTEX_LAYOUT_DEBUG_LINES,
  KERNEL_VERTEX_LAYOUT_SKINNED,
  KERNEL_VERTEX_LAYOUT_STANDARD,
  WGSL_KERNEL_4BGL_DEPTH,
  WGSL_KERNEL_4BGL_GBUFFER,
  WGSL_KERNEL_4BGL_GBUFFER_SKINNED,
  WGSL_KERNEL_4BGL_NORMAL,
  WGSL_KERNEL_4BGL_PBR,
  WGSL_KERNEL_4BGL_PBR_SKINNED,
  WGSL_KERNEL_4BGL_UNLIT_PRIMITIVE,
  WGSL_KERNEL_BLOOM_BLUR_V,
  WGSL_KERNEL_BLOOM_COMPOSITE,
  WGSL_KERNEL_BLOOM_EXTRACT_H,
  WGSL_KERNEL_CONTACT_SHADOW_MASK,
  WGSL_KERNEL_DEBUG_LINES,
  WGSL_KERNEL_DEPTH_PREPASS,
  WGSL_KERNEL_DEPTH_PREPASS_SKINNED,
  WGSL_KERNEL_DEPTH_RESOLVE_MSAA,
  WGSL_KERNEL_ENV_BACKGROUND,
  WGSL_KERNEL_ENV_BACKGROUND_CUBE,
  WGSL_KERNEL_FALLBACK_DEPTH,
  WGSL_KERNEL_FALLBACK_DEPTH_SKINNED,
  WGSL_KERNEL_FXAA,
  WGSL_KERNEL_PRESENT_BLIT,
  WGSL_KERNEL_SHADOW_DEPTH,
  WGSL_KERNEL_SHADOW_MASKED,
  WGSL_KERNEL_SHADOW_MASKED_SKINNED,
  WGSL_KERNEL_SHADOW_SKINNED,
  WGSL_KERNEL_SHADOW_TILE_EXTRACT,
  WGSL_KERNEL_SKYBOX,
  WGSL_KERNEL_SSAO,
  WGSL_KERNEL_SSAO_MSAA,
  WGSL_KERNEL_TONEMAP_LINEAR_LDR,
  WGSL_KERNEL_TONEMAP_LINEAR_LDR_LUT,
  WGSL_KERNEL_TONEMAP_OUTPUT,
  WGSL_KERNEL_TONEMAP_OUTPUT_LUT,
  WGSL_KERNEL_UI_LAYER_OVERLAY,
  WGSL_KERNEL_UI_OVERLAY,
  WGSL_KERNEL_UI_OVERLAY_STRAIGHT,
  WGSL_KERNEL_UNIFORM_PBR,
  WGSL_KERNEL_UNIFORM_PBR_SKINNED,
} from './shaders.js';
import { GPU_TEX_RENDER_ATTACHMENT, GPU_TEX_TEXTURE_BINDING } from './standard-renderer-helpers.js';
import type {
  KernelResourceKey,
  KernelStandardCameraInput,
  KernelStandardCustomShaderOptions,
  KernelStandardFrameInput,
  KernelStandardMaterialCustomBinding,
  KernelStandardMaterialInput,
  KernelStandardMeshInput,
  KernelTonemapMode,
} from './types.js';

export function topologyToMeshCode(topology: KernelStandardMeshInput['topology']): number {
  if (topology === 'line-list') return 1;
  if (topology === 'line-strip') return 2;
  if (topology === 'triangle-strip') return 3;
  if (topology === 'point-list') return 4;
  return 0;
}

export interface CachedMeshRecord {
  readonly meshId: MeshId;
  readonly skinned: boolean;
  readonly indexCount: number;
  readonly vertexCount: number;
  readonly isUint32Index: boolean;
  submeshes: readonly {
    readonly firstIndex: number;
    readonly indexCount: number;
    readonly baseVertex: number;
    readonly firstVertex: number;
    readonly vertexCount: number;
  }[];
  boundsMin: readonly [number, number, number];
  boundsMax: readonly [number, number, number];
}

export interface CachedMaterialRecord {
  materialId: MaterialId;
  skinnedMaterialId?: MaterialId | undefined;
  clipCapMaterialId?: MaterialId | undefined;
  clipCapSkinnedMaterialId?: MaterialId | undefined;
  shaderSpecKey?: string | undefined;
  input: KernelStandardMaterialInput;
  params: Float32Array;
  readonly transparent: boolean;
  readonly masked: boolean;
  readonly unlit: boolean;
  readonly skinned: boolean;
  queue: number;
  readonly baseColor: [number, number, number, number];
  readonly emissive: [number, number, number];
  roughness: number;
  metallic: number;
  readonly baseColorTexId: TextureId | undefined;
  readonly normalTexId?: TextureId | undefined;
  readonly metallicRoughnessTexId?: TextureId | undefined;
  readonly emissiveTexId?: TextureId | undefined;
  readonly occlusionTexId?: TextureId | undefined;
  readonly samplerId?: SamplerId | undefined;
}

export interface CachedCustomShaderRecord {
  shaderId: ShaderProgramId;
  readonly skinned: boolean;
  code: string;
  options: KernelStandardCustomShaderOptions;
}

export function resolveSupportsScene4Bgl(kernel: RenderKernelExecutionTarget): boolean {
  if (typeof kernel.supportsScene4Bgl === 'function') return kernel.supportsScene4Bgl();
  if (typeof kernel.supportsScene4Bgl === 'boolean') return kernel.supportsScene4Bgl;
  return false;
}

export function resolveSupportsCompute(kernel: RenderKernelExecutionTarget): boolean {
  if (typeof kernel.supportsCompute === 'function') return kernel.supportsCompute();
  if (typeof kernel.supportsCompute === 'boolean') return kernel.supportsCompute;
  return false;
}

export function resolveSupportsShaderF16(kernel: RenderKernelExecutionTarget): boolean {
  if (typeof kernel.supportsShaderF16 === 'function') return kernel.supportsShaderF16();
  if (typeof kernel.supportsShaderF16 === 'boolean') return kernel.supportsShaderF16;
  return false;
}

export function tonemapModeToCode(mode: KernelTonemapMode | undefined): number {
  switch (mode) {
    case 'agx':
      return 1;
    case 'reinhard':
      return 2;
    case 'neutral':
      return 3;
    case 'none':
      return 4;
    case 'cineon':
      return 5;
    case 'reinhard-extended':
      return 6;
    case 'ue-filmic':
      return 7;
    default:
      return 0;
  }
}

export const DEFAULT_SKY = [0.2, 0.22, 0.25] as const;
export const DEFAULT_GROUND = [0.1, 0.1, 0.12] as const;
/** Up to 4 directional/spot cascades + 4 simultaneous 6-face point-light cube shadows (UE 5.8.1 ShadowSetup). */
export const MAX_SHADOW_SLOTS = 28;

export const POINT_CUBE_FACES: readonly {
  readonly dir: readonly [number, number, number];
  readonly up: readonly [number, number, number];
}[] = [
  { dir: [1, 0, 0], up: [0, 1, 0] },
  { dir: [-1, 0, 0], up: [0, 1, 0] },
  { dir: [0, 1, 0], up: [0, 0, 1] },
  { dir: [0, -1, 0], up: [0, 0, -1] },
  { dir: [0, 0, 1], up: [0, 1, 0] },
  { dir: [0, 0, -1], up: [0, 1, 0] },
];

export interface ShadowAtlasLayout {
  readonly cols: number;
  readonly rows: number;
  readonly tileDim: number;
  readonly width: number;
  readonly height: number;
}

export function resolveEffectiveShadowTileDim(
  lights: readonly {
    readonly kind?: string | undefined;
    readonly castShadow?: boolean | undefined;
    readonly intensity?: number | undefined;
    readonly shadowMapSize?: number | undefined;
  }[],
  defaultShadowMapSize: number,
  hasPointShadow: boolean,
): number {
  if (hasPointShadow) return defaultShadowMapSize;
  let requested = defaultShadowMapSize;
  for (let i = 0; i < lights.length; i++) {
    const l = lights[i];
    if (l === undefined || l.castShadow !== true || (l.intensity ?? 0) <= 0) continue;
    if (l.kind === 'point') continue;
    const sz = l.shadowMapSize;
    if (sz !== undefined && Number.isFinite(sz) && sz > requested) {
      requested = sz;
    }
  }
  const maxDim = Math.max(defaultShadowMapSize, 2048);
  return Math.max(256, Math.min(maxDim, Math.round(requested)));
}

export function computeShadowAtlasLayout(
  totalSlots: number,
  hasPointShadow: boolean,
  baseShadowMapSize: number,
): ShadowAtlasLayout {
  if (!hasPointShadow) {
    if (totalSlots <= 1) {
      return {
        cols: 1,
        rows: 1,
        tileDim: baseShadowMapSize,
        width: baseShadowMapSize,
        height: baseShadowMapSize,
      };
    }
    if (totalSlots === 2) {
      return {
        cols: 2,
        rows: 1,
        tileDim: baseShadowMapSize,
        width: baseShadowMapSize * 2,
        height: baseShadowMapSize,
      };
    }
    return {
      cols: 2,
      rows: 2,
      tileDim: baseShadowMapSize,
      width: baseShadowMapSize * 2,
      height: baseShadowMapSize * 2,
    };
  }
  const tileDim = Math.min(baseShadowMapSize, 512);
  if (totalSlots <= 6) {
    return { cols: 3, rows: 2, tileDim, width: tileDim * 3, height: tileDim * 2 };
  }
  if (totalSlots <= 8) {
    return { cols: 4, rows: 2, tileDim, width: tileDim * 4, height: tileDim * 2 };
  }
  if (totalSlots <= 12) {
    return { cols: 4, rows: 3, tileDim, width: tileDim * 4, height: tileDim * 3 };
  }
  if (totalSlots <= 16) {
    return { cols: 4, rows: 4, tileDim, width: tileDim * 4, height: tileDim * 4 };
  }
  if (totalSlots <= 20) {
    return { cols: 5, rows: 4, tileDim, width: tileDim * 5, height: tileDim * 4 };
  }
  if (totalSlots <= 24) {
    return { cols: 6, rows: 4, tileDim, width: tileDim * 6, height: tileDim * 4 };
  }
  return { cols: 7, rows: 4, tileDim, width: tileDim * 7, height: tileDim * 4 };
}

export function isCameraClipCapsActive(camera: KernelStandardCameraInput): boolean {
  return (
    camera.clipCaps === true &&
    (camera.clippingPlane !== undefined || camera.clippingPlane1 !== undefined)
  );
}

export function isClipCapCandidate(mat: CachedMaterialRecord): boolean {
  return (
    !mat.transparent &&
    !mat.masked &&
    mat.input.cullMode !== 'none' &&
    mat.input.doubleSided !== true
  );
}

export function encodeInvertedChannelMask(lightingChannels: number | undefined): number {
  return lightingChannels === undefined ? 0 : ~(lightingChannels >>> 0) >>> 0;
}

export function standardPrograms(
  builtin: BuiltinResources,
  supported: boolean,
  hdr: GPUTextureFormat,
  output: GPUTextureFormat,
  uiOverlayStraight: boolean,
) {
  const scene = (
    code: string,
    label: string,
    layout = KERNEL_VERTEX_LAYOUT_STANDARD,
    shadow = false,
  ) =>
    supported
      ? builtin.scene(code, layout, label, shadow ? undefined : hdr)
      : (0 as ShaderProgramId);
  const primitive = (topology: 'line-list' | 'line-strip' | 'point-list', label: string) =>
    supported
      ? builtin.scene(
          WGSL_KERNEL_4BGL_UNLIT_PRIMITIVE,
          KERNEL_VERTEX_LAYOUT_STANDARD,
          label,
          hdr,
          topology,
        )
      : (0 as ShaderProgramId);
  const screen = (
    code: string,
    format: GPUTextureFormat,
    label: string,
    blend?: 'alpha' | 'additive',
  ) => builtin.fullscreen(code, format, label, RENDER_ENTRY_POINTS, blend);

  const pbr = scene(WGSL_KERNEL_4BGL_PBR, 'standard.4bgl-pbr');
  const skinnedPbr = scene(
    WGSL_KERNEL_4BGL_PBR_SKINNED,
    'standard.4bgl-pbr-skinned',
    KERNEL_VERTEX_LAYOUT_SKINNED,
  );
  const shadow = scene(
    WGSL_KERNEL_SHADOW_DEPTH,
    'standard.shadow',
    KERNEL_VERTEX_LAYOUT_STANDARD,
    true,
  );
  const unbiasedDepth = {
    format: 'depth32float' as const,
    depthWriteEnabled: true,
    depthCompare: 'less' as const,
    depthBias: 0,
    depthBiasSlopeScale: 0,
    depthBiasClamp: 0,
  };
  const shadowMasked = supported
    ? builtin.shader({
        code: WGSL_KERNEL_SHADOW_MASKED,
        vertexEntryPoint: 'vs_shadow',
        fragmentEntryPoint: 'fs_shadow_masked',
        layoutFamilyId: LAYOUT_FAMILY_SCENE_4BGL,
        vertexBufferLayouts: KERNEL_VERTEX_LAYOUT_STANDARD,
        colorFormats: [],
        depthStencil: unbiasedDepth,
        label: 'standard.shadow-masked',
      })
    : (0 as ShaderProgramId);
  const skinnedShadow = scene(
    WGSL_KERNEL_SHADOW_SKINNED,
    'standard.shadow-skinned',
    KERNEL_VERTEX_LAYOUT_SKINNED,
    true,
  );
  const skinnedShadowMasked = supported
    ? builtin.shader({
        code: WGSL_KERNEL_SHADOW_MASKED_SKINNED,
        vertexEntryPoint: 'vs_shadow',
        fragmentEntryPoint: 'fs_shadow_masked',
        layoutFamilyId: LAYOUT_FAMILY_SCENE_4BGL,
        vertexBufferLayouts: KERNEL_VERTEX_LAYOUT_SKINNED,
        colorFormats: [],
        depthStencil: unbiasedDepth,
        label: 'standard.shadow-masked-skinned',
      })
    : (0 as ShaderProgramId);
  const fbDepth = (
    code: string,
    layout: typeof KERNEL_VERTEX_LAYOUT_STANDARD,
    label: string,
    unbiased = true,
  ) =>
    builtin.shader({
      code,
      vertexEntryPoint: 'vs_shadow',
      layoutFamilyId: 0,
      vertexBufferLayouts: layout,
      colorFormats: [],
      ...(unbiased ? { depthStencil: unbiasedDepth } : { depthFormat: 'depth32float' }),
      label,
    });
  const prepass4 = (code: string, layout: typeof KERNEL_VERTEX_LAYOUT_STANDARD, label: string) =>
    supported
      ? builtin.shader({
          code,
          vertexEntryPoint: 'vs_shadow',
          layoutFamilyId: LAYOUT_FAMILY_SCENE_4BGL,
          vertexBufferLayouts: layout,
          colorFormats: [],
          depthStencil: unbiasedDepth,
          label,
        })
      : (0 as ShaderProgramId);
  const depthPrepass = prepass4(
    WGSL_KERNEL_DEPTH_PREPASS,
    KERNEL_VERTEX_LAYOUT_STANDARD,
    'standard.depth-prepass',
  );
  const depthPrepassSkinned = prepass4(
    WGSL_KERNEL_DEPTH_PREPASS_SKINNED,
    KERNEL_VERTEX_LAYOUT_SKINNED,
    'standard.depth-prepass-skinned',
  );
  const fallbackShadowDepth = fbDepth(
    WGSL_KERNEL_FALLBACK_DEPTH,
    KERNEL_VERTEX_LAYOUT_STANDARD,
    'standard.fallback-shadow-depth',
  );
  const fallbackShadowDepthSkinned = fbDepth(
    WGSL_KERNEL_FALLBACK_DEPTH_SKINNED,
    KERNEL_VERTEX_LAYOUT_SKINNED,
    'standard.fallback-shadow-depth-skinned',
  );
  const fallbackDepthPrepass = fbDepth(
    WGSL_KERNEL_FALLBACK_DEPTH,
    KERNEL_VERTEX_LAYOUT_STANDARD,
    'standard.fallback-depth-prepass',
    true,
  );
  const fallbackDepthPrepassSkinned = fbDepth(
    WGSL_KERNEL_FALLBACK_DEPTH_SKINNED,
    KERNEL_VERTEX_LAYOUT_SKINNED,
    'standard.fallback-depth-prepass-skinned',
    true,
  );
  const contactShadowMask = screen(
    WGSL_KERNEL_CONTACT_SHADOW_MASK,
    'rgba8unorm',
    'standard.contact-shadow-mask',
  );
  const uniform = {
    code: WGSL_KERNEL_UNIFORM_PBR,
    ...RENDER_ENTRY_POINTS,
    layoutFamilyId: 0,
    vertexBufferLayouts: KERNEL_VERTEX_LAYOUT_STANDARD,
  };
  const uniformSkinned = {
    code: WGSL_KERNEL_UNIFORM_PBR_SKINNED,
    ...RENDER_ENTRY_POINTS,
    layoutFamilyId: 0,
    vertexBufferLayouts: KERNEL_VERTEX_LAYOUT_SKINNED,
  };
  const alphaState = {
    colorTargets: [{ format: hdr, blendMode: 'alpha' as const }],
    depthStencil: {
      format: 'depth32float' as const,
      depthWriteEnabled: false,
      depthCompare: 'less-equal' as const,
    },
  };
  const uniformPbrOpaque = builtin.shader({
    ...uniform,
    colorFormats: [hdr],
    depthFormat: 'depth32float',
    label: 'standard.uniform-pbr-opaque',
  });
  const uniformPbrTransparent = builtin.shader({
    ...uniform,
    ...alphaState,
    label: 'standard.uniform-pbr-transparent',
  });
  const uniformPbrOpaqueSkinned = builtin.shader({
    ...uniformSkinned,
    colorFormats: [hdr],
    depthFormat: 'depth32float',
    label: 'standard.uniform-pbr-opaque-skinned',
  });
  const uniformPbrTransparentSkinned = builtin.shader({
    ...uniformSkinned,
    ...alphaState,
    label: 'standard.uniform-pbr-transparent-skinned',
  });
  const uniformPbrLineList = builtin.shader({
    ...uniform,
    colorFormats: [hdr],
    depthFormat: 'depth32float',
    primitiveTopology: 'line-list',
    label: 'standard.uniform-pbr-line-list',
  });
  const uniformPbrLineStrip = builtin.shader({
    ...uniform,
    colorFormats: [hdr],
    depthFormat: 'depth32float',
    primitiveTopology: 'line-strip',
    label: 'standard.uniform-pbr-line-strip',
  });
  const uniformPbrPoints = builtin.shader({
    ...uniform,
    colorFormats: [hdr],
    depthFormat: 'depth32float',
    primitiveTopology: 'point-list',
    label: 'standard.uniform-pbr-points',
  });
  const materialPrograms = {
    pbr,
    skinnedPbr,
    lineList: primitive('line-list', 'standard.4bgl-line-list'),
    lineStrip: primitive('line-strip', 'standard.4bgl-line-strip'),
    points: primitive('point-list', 'standard.4bgl-points'),
  };
  const shaders = {
    shadow,
    shadowMasked,
    skinnedShadow,
    skinnedShadowMasked,
    depthPrepass,
    depthPrepassSkinned,
    fallbackShadowDepth,
    fallbackShadowDepthSkinned,
    fallbackDepthPrepass,
    fallbackDepthPrepassSkinned,
    contactShadowMask,
    uniformPbrOpaque,
    uniformPbrTransparent,
    uniformPbrOpaqueSkinned,
    uniformPbrTransparentSkinned,
    uniformPbrLineList,
    uniformPbrLineStrip,
    uniformPbrPoints,
    normalOverride: scene(WGSL_KERNEL_4BGL_NORMAL, 'standard.4bgl-normal'),
    depthOverride: scene(WGSL_KERNEL_4BGL_DEPTH, 'standard.4bgl-depth'),
    gbuffer: builtin.shader({
      code: WGSL_KERNEL_4BGL_GBUFFER,
      ...RENDER_ENTRY_POINTS,
      layoutFamilyId: 4,
      vertexBufferLayouts: KERNEL_VERTEX_LAYOUT_STANDARD,
      colorTargets: [
        { format: 'rgba16float', blendMode: 'none' },
        { format: 'rgba8unorm', blendMode: 'none' },
        { format: 'rgba8unorm', blendMode: 'none' },
        { format: 'rgba8unorm', blendMode: 'none' },
      ],
      depthFormat: 'depth32float',
      sampleCount: 1,
      label: 'standard.4bgl-gbuffer',
    }),
    gbufferSkinned: builtin.shader({
      code: WGSL_KERNEL_4BGL_GBUFFER_SKINNED,
      ...RENDER_ENTRY_POINTS,
      layoutFamilyId: 4,
      vertexBufferLayouts: KERNEL_VERTEX_LAYOUT_SKINNED,
      colorTargets: [
        { format: 'rgba16float', blendMode: 'none' },
        { format: 'rgba8unorm', blendMode: 'none' },
        { format: 'rgba8unorm', blendMode: 'none' },
        { format: 'rgba8unorm', blendMode: 'none' },
      ],
      depthFormat: 'depth32float',
      sampleCount: 1,
      label: 'standard.4bgl-gbuffer-skinned',
    }),
    envBackground: screen(WGSL_KERNEL_ENV_BACKGROUND, hdr, 'standard.env-background'),
    envBackgroundCube: screen(WGSL_KERNEL_ENV_BACKGROUND_CUBE, hdr, 'standard.env-background-cube'),
    skybox: builtin.fullscreen(WGSL_KERNEL_SKYBOX, hdr, 'standard.skybox', {
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'skybox_fs',
    }),
    ssao: screen(WGSL_KERNEL_SSAO, hdr, 'standard.ssao'),
    ssaoMsaa: screen(WGSL_KERNEL_SSAO_MSAA, hdr, 'standard.ssao-msaa'),
    depthResolveMsaa: builtin.shader({
      code: WGSL_KERNEL_DEPTH_RESOLVE_MSAA,
      ...RENDER_ENTRY_POINTS,
      layoutFamilyId: 0,
      colorTargets: [{ format: 'r8unorm', writeMask: 0 }],
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'always',
      },
      label: 'standard.depth-resolve-msaa',
    }),
    shadowTileExtract: builtin.shader({
      code: WGSL_KERNEL_SHADOW_TILE_EXTRACT,
      ...RENDER_ENTRY_POINTS,
      layoutFamilyId: 0,
      colorTargets: [{ format: 'r8unorm', writeMask: 0 }],
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'always',
      },
      label: 'standard.shadow-tile-extract',
    }),
    bloomExtractH: screen(WGSL_KERNEL_BLOOM_EXTRACT_H, hdr, 'standard.bloom-extract-h'),
    bloomBlurV: screen(WGSL_KERNEL_BLOOM_BLUR_V, hdr, 'standard.bloom-blur-v'),
    bloomComposite: screen(
      WGSL_KERNEL_BLOOM_COMPOSITE,
      hdr,
      'standard.bloom-composite',
      'additive',
    ),
    tonemapLdr: screen(WGSL_KERNEL_TONEMAP_OUTPUT, 'rgba8unorm', 'standard.tonemap-ldr'),
    tonemapLinearLdr: screen(WGSL_KERNEL_TONEMAP_LINEAR_LDR, hdr, 'standard.tonemap-linear-ldr'),
    tonemapOutput: screen(WGSL_KERNEL_TONEMAP_OUTPUT, output, 'standard.tonemap-output'),
    fxaaOutput: screen(WGSL_KERNEL_FXAA, output, 'standard.fxaa-output'),
    presentBlitOutput: screen(WGSL_KERNEL_PRESENT_BLIT, output, 'standard.present-blit'),
    debugLines: builtin.shader({
      code: WGSL_KERNEL_DEBUG_LINES,
      ...RENDER_ENTRY_POINTS,
      layoutFamilyId: 0,
      vertexBufferLayouts: KERNEL_VERTEX_LAYOUT_DEBUG_LINES,
      ...alphaState,
      primitiveTopology: 'line-list',
      label: 'standard.debug-lines',
    }),
    uiOverlayOutput: screen(
      uiOverlayStraight ? WGSL_KERNEL_UI_OVERLAY_STRAIGHT : WGSL_KERNEL_UI_OVERLAY,
      output,
      'standard.ui-overlay',
      'alpha',
    ),
    uiLayerOutput: screen(
      WGSL_KERNEL_UI_LAYER_OVERLAY,
      output,
      'standard.ui-layer-overlay',
      'alpha',
    ),
  };
  return { materialPrograms, shaders: Object.freeze(shaders) };
}

export function updateCachedMaterialRecord(
  existing: CachedMaterialRecord,
  input: KernelStandardMaterialInput,
): void {
  existing.baseColor[0] = input.baseColor[0];
  existing.baseColor[1] = input.baseColor[1];
  existing.baseColor[2] = input.baseColor[2];
  existing.baseColor[3] = input.baseColor[3];
  existing.emissive[0] = input.emissive?.[0] ?? 0;
  existing.emissive[1] = input.emissive?.[1] ?? 0;
  existing.emissive[2] = input.emissive?.[2] ?? 0;
  existing.roughness = input.roughness ?? existing.roughness;
  existing.metallic = input.metallic ?? existing.metallic;
}

export function lookupOptionalTexture(
  textures: ReadonlyMap<KernelResourceKey, TextureId>,
  key: KernelResourceKey | undefined,
): TextureId | undefined {
  return key === undefined ? undefined : textures.get(key);
}

export function computeMaterialRenderStateBits(
  input: KernelStandardMaterialInput,
  transparent: boolean,
  additive: boolean,
  masked: boolean,
): number {
  const blendBits =
    input.noBlending === true
      ? 0
      : additive
        ? RENDER_STATE_ADDITIVE_BLEND
        : transparent
          ? RENDER_STATE_ALPHA_BLEND
          : 0;
  const depthWrite = input.depthWrite !== undefined ? input.depthWrite : !transparent;
  const cullBits =
    input.cullMode === 'none' || input.doubleSided === true || masked
      ? RENDER_STATE_CULL_NONE
      : input.cullMode === 'front'
        ? RENDER_STATE_CULL_FRONT
        : RENDER_STATE_CULL_BACK;
  const depthCompareBits =
    input.depthTest === false ? RENDER_STATE_DEPTH_ALWAYS : RENDER_STATE_DEPTH_LESS_EQUAL;
  return depthCompareBits | blendBits | (depthWrite ? RENDER_STATE_DEPTH_WRITE : 0) | cullBits;
}

export type MaterialPrograms = ReturnType<typeof standardPrograms>['materialPrograms'];
export type StandardResources = ReturnType<typeof standardPrograms> & {
  readonly postSampler: SamplerId;
  readonly defaultMaterialSampler: SamplerId;
  readonly defaultShadowSampler: SamplerId;
  readonly defaultWhiteTexture: TextureId;
  readonly defaultFlatNormalTexture: TextureId;
  readonly defaultShadowTexture: TextureId;
};

export function resolveMaterialShaderProgram(
  input: KernelStandardMaterialInput,
  custom: { readonly shaderId: ShaderProgramId; readonly skinned: boolean } | undefined,
  shaders: MaterialPrograms,
  resolveStandardPbr?: (input: KernelStandardMaterialInput) => ShaderProgramId | undefined,
): { readonly shaderProgramId: ShaderProgramId; readonly skinned: boolean } {
  if (custom !== undefined) return { shaderProgramId: custom.shaderId, skinned: custom.skinned };
  if (input.primitiveTopology === 'line-list' && shaders.lineList !== 0) {
    return { shaderProgramId: shaders.lineList, skinned: false };
  }
  if (input.primitiveTopology === 'line-strip' && shaders.lineStrip !== 0) {
    return { shaderProgramId: shaders.lineStrip, skinned: false };
  }
  if (input.primitiveTopology === 'point-list' && shaders.points !== 0) {
    return { shaderProgramId: shaders.points, skinned: false };
  }
  const skinned = input.skinned === true;
  const specialized = resolveStandardPbr?.(input);
  if (specialized !== undefined && specialized !== 0) {
    return { shaderProgramId: specialized, skinned };
  }
  return { shaderProgramId: skinned ? shaders.skinnedPbr : shaders.pbr, skinned };
}

export function resolveCustomMaterialBindings(
  bindings: readonly KernelStandardMaterialCustomBinding[] | undefined,
  textures: ReadonlyMap<KernelResourceKey, TextureId>,
  samplers: ReadonlyMap<KernelResourceKey, SamplerId>,
): readonly KernelCustomMaterialBinding[] | undefined {
  if (bindings === undefined || bindings.length === 0) return undefined;
  const out: KernelCustomMaterialBinding[] = [];
  for (let i = 0; i < bindings.length; i++) {
    const b = bindings[i] as KernelStandardMaterialCustomBinding;
    if (b.kind === 'texture') {
      const textureId =
        b.textureId ?? (b.textureKey === undefined ? undefined : textures.get(b.textureKey));
      out.push({
        binding: b.binding,
        kind: 'texture',
        ...(textureId === undefined ? {} : { textureId }),
        ...(b.cubeView === undefined ? {} : { cubeView: b.cubeView }),
      });
    } else if (b.kind === 'external-texture') {
      out.push({
        binding: b.binding,
        kind: 'external-texture',
        ...(b.resolve === undefined ? {} : { resolve: b.resolve }),
      });
    } else if (b.kind === 'sampler') {
      const samplerId =
        b.samplerId ?? (b.samplerKey === undefined ? undefined : samplers.get(b.samplerKey));
      out.push({
        binding: b.binding,
        kind: 'sampler',
        ...(samplerId === undefined ? {} : { samplerId }),
      });
    } else {
      out.push({
        binding: b.binding,
        kind: 'buffer',
        ...(b.bufferId === undefined ? {} : { bufferId: b.bufferId }),
        ...(b.offset === undefined ? {} : { offset: b.offset }),
        ...(b.size === undefined ? {} : { size: b.size }),
      });
    }
  }
  return out;
}

export function customBindingEntryEqual(
  a: KernelStandardMaterialCustomBinding,
  b: KernelStandardMaterialCustomBinding,
): boolean {
  if (a.binding !== b.binding || a.kind !== b.kind) return false;
  if (a.kind === 'texture' && b.kind === 'texture') {
    return (
      a.textureKey === b.textureKey && a.textureId === b.textureId && a.cubeView === b.cubeView
    );
  }
  if (a.kind === 'external-texture' && b.kind === 'external-texture') {
    return a.resolve === b.resolve;
  }
  if (a.kind === 'sampler' && b.kind === 'sampler') {
    return a.samplerKey === b.samplerKey && a.samplerId === b.samplerId;
  }
  if (a.kind === 'buffer' && b.kind === 'buffer') {
    return a.bufferId === b.bufferId && a.offset === b.offset && a.size === b.size;
  }
  return false;
}

export function customBindingsEqual(
  a: readonly KernelStandardMaterialCustomBinding[] | undefined,
  b: readonly KernelStandardMaterialCustomBinding[] | undefined,
): boolean {
  if (a === b) return true;
  if (a === undefined || b === undefined || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (
      !customBindingEntryEqual(
        a[i] as KernelStandardMaterialCustomBinding,
        b[i] as KernelStandardMaterialCustomBinding,
      )
    ) {
      return false;
    }
  }
  return true;
}

export function resolveNewMaterialSetup(
  input: KernelStandardMaterialInput,
  customShaders: ReadonlyMap<
    KernelResourceKey,
    { readonly shaderId: ShaderProgramId; readonly skinned: boolean }
  >,
  textures: ReadonlyMap<KernelResourceKey, TextureId>,
  samplers: ReadonlyMap<KernelResourceKey, SamplerId>,
  shaders: MaterialPrograms,
  resolveStandardPbr?: (input: KernelStandardMaterialInput) => ShaderProgramId | undefined,
): {
  readonly transparent: boolean;
  readonly masked: boolean;
  readonly unlit: boolean;
  readonly skinned: boolean;
  readonly queue: number;
  readonly baseColorTexId: TextureId | undefined;
  readonly normalTexId: TextureId | undefined;
  readonly metallicRoughnessTexId: TextureId | undefined;
  readonly emissiveTexId: TextureId | undefined;
  readonly occlusionTexId: TextureId | undefined;
  readonly samplerId: SamplerId | undefined;
  readonly desc: KernelMaterialDesc;
} {
  const additive = input.additive === true;
  const transparent = input.transparent === true || input.alphaMode === 'blend' || additive;
  const masked = input.alphaMode === 'mask';
  const unlit = input.unlit === true;
  const custom =
    input.customShaderKey === undefined ? undefined : customShaders.get(input.customShaderKey);
  const { shaderProgramId, skinned } = resolveMaterialShaderProgram(
    input,
    custom,
    shaders,
    resolveStandardPbr,
  );
  const renderStateBits = computeMaterialRenderStateBits(input, transparent, additive, masked);
  const queue = input.queue ?? (transparent ? 3000 : masked ? 2450 : 2000);
  const baseColorTexId = lookupOptionalTexture(textures, input.baseColorTextureKey);
  const normalTexId = lookupOptionalTexture(textures, input.normalTextureKey);
  const mrTexId = lookupOptionalTexture(textures, input.metallicRoughnessTextureKey);
  const emissiveTexId = lookupOptionalTexture(textures, input.emissiveTextureKey);
  const occTexId = lookupOptionalTexture(textures, input.occlusionTextureKey);
  const samplerId = input.samplerKey === undefined ? undefined : samplers.get(input.samplerKey);
  const customBindings = resolveCustomMaterialBindings(input.customBindings, textures, samplers);
  const desc: KernelMaterialDesc = {
    shaderProgramId,
    layoutFamilyId: LAYOUT_FAMILY_SCENE_4BGL,
    renderStateBits,
    queue,
    ...(baseColorTexId === undefined ? {} : { baseColorTextureId: baseColorTexId }),
    ...(normalTexId === undefined ? {} : { normalTextureId: normalTexId }),
    ...(mrTexId === undefined ? {} : { metallicRoughnessTextureId: mrTexId }),
    ...(emissiveTexId === undefined ? {} : { emissiveTextureId: emissiveTexId }),
    ...(occTexId === undefined ? {} : { occlusionTextureId: occTexId }),
    ...(samplerId === undefined ? {} : { samplerId }),
    ...(customBindings === undefined ? {} : { customBindings }),
    ...(input.label === undefined ? {} : { label: input.label }),
  };
  return {
    transparent,
    masked,
    unlit,
    skinned,
    queue,
    baseColorTexId,
    normalTexId,
    metallicRoughnessTexId: mrTexId,
    emissiveTexId,
    occlusionTexId: occTexId,
    samplerId,
    desc,
  };
}

export function createStandardResources(
  assets: KernelAssetApi,
  supports4Bgl: boolean,
  hdrFormat: GPUTextureFormat,
  outputFormat: GPUTextureFormat,
  uiOverlayStraight: boolean,
): Result<StandardResources, KernelError> {
  return BuiltinResources.create(assets, (builtin) => {
    const postSampler = builtin.take(
      assets.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
        label: 'standard.post-sampler',
      }),
      (id) => assets.destroySampler(id),
    );
    const defaultMaterialSampler = builtin.take(
      assets.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        addressModeU: 'repeat',
        addressModeV: 'repeat',
        label: 'standard.default-material-sampler',
      }),
      (id) => assets.destroySampler(id),
    );
    const defaultWhiteTexture = builtin.take(
      assets.createTexture(
        {
          width: 1,
          height: 1,
          format: TEXTURE_FORMAT_RGBA8_UNORM as TextureFormatCode,
          label: 'standard.default-white',
        },
        new Uint8Array([255, 255, 255, 255]),
      ),
      (id) => assets.destroyTexture(id),
    );
    const defaultFlatNormalTexture = builtin.take(
      assets.createTexture(
        {
          width: 1,
          height: 1,
          format: TEXTURE_FORMAT_RGBA8_UNORM as TextureFormatCode,
          label: 'standard.default-flat-normal',
        },
        new Uint8Array([128, 128, 255, 255]),
      ),
      (id) => assets.destroyTexture(id),
    );
    const defaultShadowSampler = builtin.take(
      assets.createSampler({
        magFilter: 'linear',
        minFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
        compare: 'less',
        label: 'standard.default-shadow-sampler',
      }),
      (id) => assets.destroySampler(id),
    );
    const defaultShadowTexture = builtin.take(
      assets.createTexture({
        width: 1,
        height: 1,
        format: TEXTURE_FORMAT_DEPTH32_FLOAT as TextureFormatCode,
        usage: GPU_TEX_TEXTURE_BINDING | GPU_TEX_RENDER_ATTACHMENT,
        label: 'standard.default-shadow',
      }),
      (id) => assets.destroyTexture(id),
    );
    const programs = standardPrograms(
      builtin,
      supports4Bgl,
      hdrFormat,
      outputFormat,
      uiOverlayStraight,
    );
    return {
      postSampler,
      defaultMaterialSampler,
      defaultShadowSampler,
      defaultWhiteTexture,
      defaultFlatNormalTexture,
      defaultShadowTexture,
      ...programs,
    };
  });
}

/** Manages a persistent resized auxiliary render-attachment texture slot. */
export class CachedDepthTextureSlot {
  textureId: TextureId | undefined;
  width = 0;
  height = 0;

  ensure(
    assets: KernelAssetApi,
    width: number,
    height: number,
    label: string,
    format: TextureFormatCode = TEXTURE_FORMAT_DEPTH32_FLOAT as TextureFormatCode,
    usage: number = GPU_TEX_TEXTURE_BINDING | GPU_TEX_RENDER_ATTACHMENT,
  ): Result<TextureId, KernelError> {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (this.textureId !== undefined && this.width === w && this.height === h) {
      return ok(this.textureId);
    }
    this.destroy(assets);
    const created = assets.createTexture({
      width: w,
      height: h,
      format,
      usage,
      label,
    });
    if (!created.ok) return created;
    this.textureId = created.value;
    this.width = w;
    this.height = h;
    return created;
  }

  destroy(assets: KernelAssetApi): void {
    if (this.textureId !== undefined) {
      assets.destroyTexture(this.textureId);
      this.reset();
    }
  }

  reset(): void {
    this.textureId = undefined;
    this.width = 0;
    this.height = 0;
  }
}

export function materialRenderStateChanged(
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

export function materialBindingsChanged(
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

export type FormatShaderKind =
  | 'pbr'
  | 'normal'
  | 'depth'
  | 'envBg'
  | 'envBgCube'
  | 'skybox'
  | 'fxaa'
  | 'presentBlit'
  | 'uiOverlay'
  | 'tonemapLut'
  | 'tonemapLinearLut';

export function resolveFormatShaderSource(
  kind: FormatShaderKind,
  uiOverlayStraight: boolean,
): string {
  switch (kind) {
    case 'normal':
      return WGSL_KERNEL_4BGL_NORMAL;
    case 'depth':
      return WGSL_KERNEL_4BGL_DEPTH;
    case 'envBg':
      return WGSL_KERNEL_ENV_BACKGROUND;
    case 'envBgCube':
      return WGSL_KERNEL_ENV_BACKGROUND_CUBE;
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
      return uiOverlayStraight ? WGSL_KERNEL_UI_OVERLAY_STRAIGHT : WGSL_KERNEL_UI_OVERLAY;
    default:
      return WGSL_KERNEL_4BGL_PBR;
  }
}

export function getOrRegisterFormatShader(
  assets: KernelAssetApi,
  cache: Map<string, ShaderProgramId>,
  kind: FormatShaderKind,
  colorFormats: readonly GPUTextureFormat[],
  uiOverlayStraight: boolean,
): ShaderProgramId {
  const key = `${kind}:${colorFormats.join('+')}`;
  const existing = cache.get(key);
  if (existing !== undefined) return existing;
  const code = resolveFormatShaderSource(kind, uiOverlayStraight);
  const isScene4Bgl = kind === 'pbr' || kind === 'normal' || kind === 'depth';
  const res = assets.registerShaderProgram({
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
  cache.set(key, res.value);
  return res.value;
}

export function resolveStandardOverrideShaderId(
  supportsScene4Bgl: boolean,
  hdrFormat: GPUTextureFormat,
  backendKind: RenderKernelExecutionTarget['backendKind'],
  resources: StandardResources,
  assets: KernelAssetApi,
  formatMatchedShaders: Map<string, ShaderProgramId>,
  uiOverlayStraight: boolean,
  overrideMode: KernelStandardFrameInput['overrideMode'],
  directTargetOutput: boolean,
  colorFormats: readonly GPUTextureFormat[],
): ShaderProgramId | 0 {
  if (!supportsScene4Bgl) return 0;
  const matchesHdr = colorFormats.length === 1 && colorFormats[0] === hdrFormat;
  if (overrideMode === 'normal') {
    return matchesHdr
      ? resources.shaders.normalOverride
      : getOrRegisterFormatShader(
          assets,
          formatMatchedShaders,
          'normal',
          colorFormats,
          uiOverlayStraight,
        );
  }
  if (overrideMode === 'depth') {
    return matchesHdr
      ? resources.shaders.depthOverride
      : getOrRegisterFormatShader(
          assets,
          formatMatchedShaders,
          'depth',
          colorFormats,
          uiOverlayStraight,
        );
  }
  if (directTargetOutput && !matchesHdr && backendKind !== 'rust-wasm-rhi') {
    return getOrRegisterFormatShader(
      assets,
      formatMatchedShaders,
      'pbr',
      colorFormats,
      uiOverlayStraight,
    );
  }
  return 0;
}
