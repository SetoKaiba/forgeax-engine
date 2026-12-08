// Cross-backend WGSL shader sources for the built-in KernelStandardPipeline.
// Supports Desktop Native (Metal/DX12/Vulkan), WebGPU/Dawn (RhiPhysicalExecutor), and
// Browser WebGL2 WASM closure (uniform-buffer PBR fallback + identical Skybox/Bloom/Tonemap/FXAA).

import {
  debugLineVertexLayout,
  KERNEL_FULLSCREEN_OUTPUT,
  KERNEL_FULLSCREEN_TRIANGLE,
  KERNEL_FULLSCREEN_VERTEX,
  KERNEL_SCENE_OBJECT,
  KERNEL_STANDARD_MATERIAL_UNIFORM,
  KERNEL_STANDARD_VIEW_UNIFORM,
  KERNEL_WGSL_HDR_GUARD,
  KERNEL_WGSL_IBL_ENERGY_COMP,
  KERNEL_WGSL_PBR_BRDF,
  KERNEL_WGSL_PERTURB_NORMAL_ARB,
  type KernelShadowFilterSpec,
  kernelDebugLinesShader,
  kernelFxaaShader,
  kernelIblEnergyCompWgsl,
  kernelPbrBindings,
  kernelPbrDirectLighting,
  kernelPbrLighting,
  kernelPbrVertex,
  kernelWgslApplyFog,
  kernelWgslTransformUv,
  skinnedVertexLayout,
  standardVertexLayout,
} from './shared-shaders.js';
import type { KernelTonemapMode } from './types.js';

export {
  WGSL_KERNEL_CONTACT_SHADOW_MASK,
  WGSL_KERNEL_DEPTH_PREPASS,
  WGSL_KERNEL_DEPTH_PREPASS_SKINNED,
  WGSL_KERNEL_FALLBACK_DEPTH,
  WGSL_KERNEL_FALLBACK_DEPTH_SKINNED,
  WGSL_KERNEL_SHADOW_DEPTH,
  WGSL_KERNEL_SHADOW_MASKED,
  WGSL_KERNEL_SHADOW_MASKED_SKINNED,
  WGSL_KERNEL_SHADOW_SKINNED,
  WGSL_KERNEL_SKYBOX,
} from './shared-shaders.js';

export const KERNEL_VERTEX_LAYOUT_STANDARD = standardVertexLayout();

export const KERNEL_VERTEX_LAYOUT_SKINNED = skinnedVertexLayout();

export const KERNEL_VERTEX_LAYOUT_DEBUG_LINES = debugLineVertexLayout();

export interface KernelSceneShaderCaps {
  readonly allowClipOrLodFade: boolean;
  readonly singleCascade: boolean;
  readonly allowPunctualLights: boolean;
  readonly allowLocalShadows: boolean;
  readonly allowRectLights: boolean;
  readonly allowSourceExtents: boolean;
  readonly allowContactShadow: boolean;
  readonly allowFog: boolean;
  readonly shadowFilterMode: KernelShadowFilterSpec;
  readonly shaderFloat16: boolean;
}

export const DEFAULT_FULL_SCENE_SHADER_CAPS: KernelSceneShaderCaps = {
  allowClipOrLodFade: true,
  singleCascade: false,
  allowPunctualLights: true,
  allowLocalShadows: true,
  allowRectLights: true,
  allowSourceExtents: true,
  allowContactShadow: true,
  allowFog: true,
  shadowFilterMode: 'all',
  shaderFloat16: false,
};

export interface KernelStandardPbrSpec {
  readonly skinned: boolean;
  readonly unlit: boolean;
  readonly allowDiscard: boolean;
  readonly allowPhysicalExt: boolean;
  /** Bitmask of bound standard textures: bit0=albedo, bit1=normal, bit2=mr, bit3=occ, bit4=emissive. */
  readonly texMask: number;
}

function resolveSceneShaderCaps(caps?: Partial<KernelSceneShaderCaps>): KernelSceneShaderCaps {
  if (caps === undefined) return DEFAULT_FULL_SCENE_SHADER_CAPS;
  return {
    allowClipOrLodFade:
      caps.allowClipOrLodFade ?? DEFAULT_FULL_SCENE_SHADER_CAPS.allowClipOrLodFade,
    singleCascade: caps.singleCascade ?? DEFAULT_FULL_SCENE_SHADER_CAPS.singleCascade,
    allowPunctualLights:
      caps.allowPunctualLights ?? DEFAULT_FULL_SCENE_SHADER_CAPS.allowPunctualLights,
    allowLocalShadows: caps.allowLocalShadows ?? DEFAULT_FULL_SCENE_SHADER_CAPS.allowLocalShadows,
    allowRectLights: caps.allowRectLights ?? DEFAULT_FULL_SCENE_SHADER_CAPS.allowRectLights,
    allowSourceExtents:
      caps.allowSourceExtents ?? DEFAULT_FULL_SCENE_SHADER_CAPS.allowSourceExtents,
    allowContactShadow:
      caps.allowContactShadow ?? DEFAULT_FULL_SCENE_SHADER_CAPS.allowContactShadow,
    allowFog: caps.allowFog ?? DEFAULT_FULL_SCENE_SHADER_CAPS.allowFog,
    shadowFilterMode: caps.shadowFilterMode ?? DEFAULT_FULL_SCENE_SHADER_CAPS.shadowFilterMode,
    shaderFloat16: caps.shaderFloat16 ?? DEFAULT_FULL_SCENE_SHADER_CAPS.shaderFloat16,
  };
}

export interface Kernel4BglCustomVarying {
  readonly name: string;
  readonly type: string;
  readonly interpolate?: string;
}

export interface Kernel4BglCustomSurfaceOptions {
  readonly skinned: boolean;
  readonly extraVec4Count: number;
  /**
   * Optional custom `@group(1)` WGSL resource declarations (`@binding(1..N)`) replacing the
   * fixed 5-texture PBR slots (`t_albedo`, `s_albedo`, `t_normal`, `t_metallic_roughness`,
   * `t_emissive`, `t_occlusion`). `@group(1) @binding(0) var<uniform> u_mat` is always preserved.
   */
  readonly customGroup1BindingsWgsl?: string;
  /**
   * Optional extra `@group(1)` WGSL resource declarations (`@binding(7..N)`) appended after the
   * standard 5-texture PBR slots (e.g. extra textures, vertex textures, or read-only storage buffers).
   */
  readonly extraGroup1BindingsWgsl?: string;
  readonly helperWgsl?: string;
  readonly vsDeformWgsl?: string;
  /** Optional WGSL snippet appended right before `return out;` in `vs_main` to override `out.pos` / `out.uv` (e.g. fullscreen clip-space custom vertex shaders). */
  readonly vsClipOverrideWgsl?: string;
  readonly extraVaryings?: readonly Kernel4BglCustomVarying[];
  readonly vsExtraVaryingsWgsl?: string;
  readonly fsSurfaceWgsl: string;
  /** Optional WGSL snippet overriding `f0_dielectric`, `spec_f90`, `f0`, `anisotropy`, `aniso_t`, `aniso_b` right before direct/IBL lighting. */
  readonly fsSpecularOverrideWgsl?: string;
  /** Optional WGSL snippet evaluated once right before the direct lighting loop (e.g. hoisted screen-space derivatives of loop-invariant inputs so gradient ops stay outside dynamic loops). */
  readonly fsDirectLightingPreLoopWgsl?: string;
  /** Optional WGSL snippet evaluated inside each active light iteration (`if (atten > 0.0)`) to add custom direct lighting contributions. */
  readonly fsDirectLightingDeltaWgsl?: string;
  /** Optional WGSL snippet modulating `indirect_diffuse` and `indirect_specular` after skylight + IBL accumulation. */
  readonly fsIndirectLightingWgsl?: string;
  /** Optional WGSL snippet modulating `sheen_direct`, `sheen_indirect`, and `outgoing_lit` during `LightingModel.finish()`. */
  readonly fsFinishLightingWgsl?: string;
  readonly unlit?: boolean;
  readonly passLocalPos?: boolean;
  readonly passVertexIndex?: boolean;
  /** When true, binds a per-material cubemap at `@group(1) @binding(7)` (`t_mat_env_cube`) with metadata in `u_mat.extra[0]` (`[intensity, maxMip, isPmrem, 0]`). */
  readonly useMaterialEnvCube?: boolean;
  /**
   * When true, `obj.params1.x` and `obj.params1.y` are owned by the custom surface
   * (e.g. Three.js TSL local 0-based `instanceIndex` and per-object `reference()` scalar)
   * rather than the built-in ECS `lod_fade` / `light_channels` slots.
   */
  readonly customObjectParamsXY?: boolean;
  /**
   * Optional starting `u_mat.extra[slot..slot+2]` vec4 index carrying a per-material `lightsNode`
   * subset override: `extra[s] = sky_color_intensity`, `extra[s+1] = (ground_rgb, f32(0x3f800000|mask23))`,
   * `extra[s+2] = (hemi_dir_xyz, 0)`.
   */
  readonly lightsOverrideExtraSlot?: number | undefined;
  /** When true, skips the 5 standard PBR `textureSample()` calls before `fsSurfaceWgsl` (safe when `fsSurfaceWgsl` replaces all surface properties). */
  readonly skipStandardTextureSamples?: boolean;
  /** When explicitly false, strips clearcoat/sheen/anisotropy/transmission from the composed PBR shader. */
  readonly allowPhysicalExt?: boolean;
  /** When explicitly false, allows omitting fragment `discard` blocks whenever clipping planes & LOD fade are inactive. */
  readonly allowDiscard?: boolean;
}

function applyCustomGroup1Wgsl(
  bindingsWgsl: string,
  custom?: Kernel4BglCustomSurfaceOptions,
): string {
  if (custom?.customGroup1BindingsWgsl !== undefined) {
    return bindingsWgsl.replace(
      `@group(1) @binding(1) var t_albedo: texture_2d<f32>;
@group(1) @binding(2) var s_albedo: sampler;
@group(1) @binding(3) var t_normal: texture_2d<f32>;
@group(1) @binding(4) var t_metallic_roughness: texture_2d<f32>;
@group(1) @binding(5) var t_emissive: texture_2d<f32>;
@group(1) @binding(6) var t_occlusion: texture_2d<f32>;`,
      custom.customGroup1BindingsWgsl,
    );
  }
  if (custom?.extraGroup1BindingsWgsl !== undefined && custom.extraGroup1BindingsWgsl.length > 0) {
    return bindingsWgsl.replace(
      '@group(1) @binding(6) var t_occlusion: texture_2d<f32>;',
      `@group(1) @binding(6) var t_occlusion: texture_2d<f32>;\n${custom.extraGroup1BindingsWgsl}`,
    );
  }
  return bindingsWgsl;
}

interface ParsedVaryingLane {
  readonly scalar: 'f32' | 'u32' | 'i32';
  readonly width: 1 | 2 | 3 | 4;
}

interface PackedVaryingBin {
  readonly name: string;
  readonly scalar: 'f32' | 'u32' | 'i32';
  readonly interpolate?: string;
  used: number;
  readonly items: { readonly varying: Kernel4BglCustomVarying; readonly swizzle: string }[];
}

function parseVaryingLane(type: string): ParsedVaryingLane | undefined {
  const t = type.trim();
  if (t === 'f32' || t === 'u32' || t === 'i32') return { scalar: t, width: 1 };
  const m = /^vec([234])<(f32|u32|i32)>$/.exec(t);
  if (m === null) return undefined;
  return {
    scalar: m[2] as 'f32' | 'u32' | 'i32',
    width: Number(m[1]) as 2 | 3 | 4,
  };
}

function formatPackedVaryingType(scalar: 'f32' | 'u32' | 'i32', width: number): string {
  return width <= 1 ? scalar : `vec${width}<${scalar}>`;
}

function rewriteVaryingFieldRefs(
  wgsl: string | undefined,
  prefix: 'in' | 'out',
  replacements: ReadonlyMap<string, string>,
): string | undefined {
  if (wgsl === undefined || replacements.size === 0) return wgsl;
  let result = wgsl;
  for (const [name, replacement] of replacements) {
    result = result.replace(new RegExp(`\\b${prefix}\\.${name}\\b`, 'g'), replacement);
  }
  return result;
}

function buildPackedVaryingBins(
  packable: { readonly varying: Kernel4BglCustomVarying; readonly lane: ParsedVaryingLane }[],
): PackedVaryingBin[] {
  const sorted = [...packable].sort((a, b) => b.lane.width - a.lane.width);
  const bins: PackedVaryingBin[] = [];
  const swizzleChars = 'xyzw';
  for (const item of sorted) {
    const interp = item.varying.interpolate ?? '';
    let target = bins.find(
      (b) =>
        b.scalar === item.lane.scalar &&
        (b.interpolate ?? '') === interp &&
        b.used + item.lane.width <= 4,
    );
    if (target === undefined) {
      target = {
        name: `_pk_v${bins.length}`,
        scalar: item.lane.scalar,
        ...(item.varying.interpolate !== undefined
          ? { interpolate: item.varying.interpolate }
          : {}),
        used: 0,
        items: [],
      };
      bins.push(target);
    }
    const swizzle = swizzleChars.slice(target.used, target.used + item.lane.width);
    target.used += item.lane.width;
    target.items.push({ varying: item.varying, swizzle });
  }
  return bins;
}

function collectPackedVaryingPlan(
  passthrough: readonly Kernel4BglCustomVarying[],
  bins: readonly PackedVaryingBin[],
) {
  const packedVaryings: Kernel4BglCustomVarying[] = [...passthrough];
  const vsDecls: string[] = [];
  const vsAssigns: string[] = [];
  const outRewrites = new Map<string, string>();
  const inRewrites = new Map<string, string>();
  for (const bin of bins) {
    if (bin.items.length === 1) {
      packedVaryings.push((bin.items[0] as { readonly varying: Kernel4BglCustomVarying }).varying);
      continue;
    }
    const binType = formatPackedVaryingType(bin.scalar, bin.used);
    packedVaryings.push({
      name: bin.name,
      type: binType,
      ...(bin.interpolate !== undefined ? { interpolate: bin.interpolate } : {}),
    });
    const args: string[] = [];
    for (const entry of bin.items) {
      const localName = `_ev_${entry.varying.name}`;
      vsDecls.push(`  var ${localName}: ${entry.varying.type};`);
      outRewrites.set(entry.varying.name, localName);
      inRewrites.set(entry.varying.name, `in.${bin.name}.${entry.swizzle}`);
      args.push(localName);
    }
    vsAssigns.push(`  out.${bin.name} = ${binType}(${args.join(', ')});`);
  }
  return { packedVaryings, vsDecls, vsAssigns, outRewrites, inRewrites };
}

/**
 * Packs compatible custom inter-stage varyings into `vec4` slots grouped by scalar type and
 * interpolation mode so complex TSL surface shaders stay within the WebGPU Core
 * `maxInterStageShaderVariables = 16` (`@location(0..15)`) budget.
 */
function packCustomSurfaceOptions<T extends Kernel4BglCustomSurfaceOptions>(
  custom: T | undefined,
): T | undefined {
  const varyings = custom?.extraVaryings;
  if (custom === undefined || varyings === undefined || varyings.length <= 1) return custom;
  const packable: {
    readonly varying: Kernel4BglCustomVarying;
    readonly lane: ParsedVaryingLane;
  }[] = [];
  const passthrough: Kernel4BglCustomVarying[] = [];
  for (const v of varyings) {
    const lane = parseVaryingLane(v.type);
    if (lane !== undefined && lane.width < 4) packable.push({ varying: v, lane });
    else passthrough.push(v);
  }
  if (packable.length <= 1) return custom;

  const bins = buildPackedVaryingBins(packable);
  if (bins.length >= packable.length) return custom;

  const { packedVaryings, vsDecls, vsAssigns, outRewrites, inRewrites } = collectPackedVaryingPlan(
    passthrough,
    bins,
  );
  if (outRewrites.size === 0) return custom;

  const rewrittenVs = rewriteVaryingFieldRefs(custom.vsExtraVaryingsWgsl, 'out', outRewrites);
  const vsExtraVaryingsWgsl =
    rewrittenVs !== undefined
      ? `${vsDecls.join('\n')}\n${rewrittenVs}\n${vsAssigns.join('\n')}`
      : undefined;
  const fsShadow = (custom as T & { readonly fsShadowWgsl?: string }).fsShadowWgsl;
  const rewriteIn = (src: string | undefined) => rewriteVaryingFieldRefs(src, 'in', inRewrites);
  return {
    ...custom,
    extraVaryings: packedVaryings,
    ...(vsExtraVaryingsWgsl !== undefined ? { vsExtraVaryingsWgsl } : {}),
    fsSurfaceWgsl: rewriteIn(custom.fsSurfaceWgsl) ?? '',
    ...(custom.fsSpecularOverrideWgsl !== undefined
      ? { fsSpecularOverrideWgsl: rewriteIn(custom.fsSpecularOverrideWgsl) }
      : {}),
    ...(custom.fsDirectLightingPreLoopWgsl !== undefined
      ? { fsDirectLightingPreLoopWgsl: rewriteIn(custom.fsDirectLightingPreLoopWgsl) }
      : {}),
    ...(custom.fsDirectLightingDeltaWgsl !== undefined
      ? { fsDirectLightingDeltaWgsl: rewriteIn(custom.fsDirectLightingDeltaWgsl) }
      : {}),
    ...(custom.fsIndirectLightingWgsl !== undefined
      ? { fsIndirectLightingWgsl: rewriteIn(custom.fsIndirectLightingWgsl) }
      : {}),
    ...(custom.fsFinishLightingWgsl !== undefined
      ? { fsFinishLightingWgsl: rewriteIn(custom.fsFinishLightingWgsl) }
      : {}),
    ...(fsShadow !== undefined ? { fsShadowWgsl: rewriteIn(fsShadow) } : {}),
  };
}

function buildStandardVertexWgsl(
  skinned: boolean,
  custom?: Kernel4BglCustomSurfaceOptions,
): string {
  let vs = kernelPbrVertex(skinned, true, custom?.passVertexIndex === true);
  if (custom?.vsDeformWgsl !== undefined && custom.vsDeformWgsl.length > 0) {
    const matExpr = skinned ? 'skin_mat' : 'obj.world';
    vs = vs
      .replace(
        `  let wp = ${matExpr} * vec4<f32>(pos, 1.0);`,
        `  var local_pos = pos;\n  var local_n = normal;\n${custom.vsDeformWgsl}\n  let wp = ${matExpr} * vec4<f32>(local_pos, 1.0);`,
      )
      .replace(
        '  let wn = (cross(c1, c2) * normal.x + cross(c2, c0) * normal.y + cross(c0, c1) * normal.z) * det_sign;',
        '  let wn = (cross(c1, c2) * local_n.x + cross(c2, c0) * local_n.y + cross(c0, c1) * local_n.z) * det_sign;',
      );
  }
  const localExpr =
    custom?.vsDeformWgsl !== undefined && custom.vsDeformWgsl.length > 0 ? 'local_pos' : 'pos';
  // Pack per-object flat flags (recv_shadow, light_channels, lod_fade) into one vec3<u32> slot
  // so built-in VsOut uses 8 locations (0..7), leaving 8 full locations (8..15) under WebGPU's 16 limit.
  const extraOutFields: string[] = [
    '  @location(6) local_pos: vec3<f32>,',
    '  @location(7) @interpolate(flat) obj_meta: vec3<u32>,',
  ];
  const customXY = custom?.customObjectParamsXY === true;
  const lightChannelsExpr = customXY ? '0xffffffffu' : '~bitcast<u32>(obj.params1.y)';
  const lodFadeBitsExpr = customXY ? '0u' : 'bitcast<u32>(obj.params1.x)';
  const extraOutAssigns: string[] = [
    `  out.local_pos = ${localExpr};`,
    `  out.obj_meta = vec3<u32>(select(0u, 1u, obj.params1.z > -0.5 && obj.params1.z < 1.5), ${lightChannelsExpr}, ${lodFadeBitsExpr});`,
  ];
  let nextLoc = 8;
  if (custom?.extraVaryings !== undefined && custom.extraVaryings.length > 0) {
    for (let i = 0; i < custom.extraVaryings.length; i++) {
      const v = custom.extraVaryings[i] as Kernel4BglCustomVarying;
      const interp = v.interpolate !== undefined ? ` @interpolate(${v.interpolate})` : '';
      extraOutFields.push(`  @location(${nextLoc++})${interp} ${v.name}: ${v.type},`);
    }
    if (custom.vsExtraVaryingsWgsl !== undefined && custom.vsExtraVaryingsWgsl.length > 0) {
      extraOutAssigns.push(custom.vsExtraVaryingsWgsl);
    }
  }
  if (custom?.vsClipOverrideWgsl !== undefined && custom.vsClipOverrideWgsl.length > 0) {
    extraOutAssigns.push(custom.vsClipOverrideWgsl);
  }
  vs = vs
    .replace(
      '  @location(5) v_color: vec3<f32>,\n};',
      `  @location(5) v_color: vec3<f32>,\n${extraOutFields.join('\n')}\n};`,
    )
    .replace('  return out;\n}', `${extraOutAssigns.join('\n')}\n  return out;\n}`);
  return vs;
}

const KERNEL_WGSL_ALPHA_HASH = /* wgsl */ `fn kernel_hash2d(v: vec2<f32>) -> f32 {
  return fract(1.0e4 * sin(17.0 * v.x + 0.1 * v.y) * (0.1 + abs(sin(13.0 * v.y + v.x))));
}
fn kernel_hash3d(v: vec3<f32>) -> f32 {
  return kernel_hash2d(vec2<f32>(kernel_hash2d(v.xy), v.z));
}
fn kernel_alpha_hash_threshold(pos: vec3<f32>) -> f32 {
  let max_deriv = max(length(dpdx(pos)), length(dpdy(pos)));
  let pix_scale = 1.0 / max(0.05 * max_deriv, 1e-6);
  let log_scale = log2(pix_scale);
  let scale0 = exp2(floor(log_scale));
  let scale1 = exp2(ceil(log_scale));
  let a0 = kernel_hash3d(floor(scale0 * pos));
  let a1 = kernel_hash3d(floor(scale1 * pos));
  let lerp_f = fract(log_scale);
  let x = (1.0 - lerp_f) * a0 + lerp_f * a1;
  let a = min(lerp_f, 1.0 - lerp_f);
  let denom = max(2.0 * a * (1.0 - a), 1e-6);
  let c0 = (x * x) / denom;
  let c1 = (x - 0.5 * a) / max(1.0 - a, 1e-6);
  let c2 = 1.0 - ((1.0 - x) * (1.0 - x)) / denom;
  let t = select(c2, select(c1, c0, x < a), x < (1.0 - a));
  return clamp(t, 1.0e-6, 1.0);
}`;

function composeDirectLightingWgsl(
  caps: KernelSceneShaderCaps,
  allowPhysicalExt: boolean,
  custom?: Kernel4BglCustomSurfaceOptions,
): string {
  const hasSpecularHook =
    custom?.fsSpecularOverrideWgsl !== undefined && custom.fsSpecularOverrideWgsl.length > 0;
  const hasFinishHook =
    custom?.fsFinishLightingWgsl !== undefined && custom.fsFinishLightingWgsl.length > 0;
  const effectivePhysicalExt = allowPhysicalExt || hasSpecularHook || hasFinishHook;
  let directLightingWgsl = kernelPbrDirectLighting(
    caps.allowLocalShadows && caps.allowPunctualLights,
    true,
    true,
    {
      allowPhysicalExt: effectivePhysicalExt,
      allowPunctualLights: caps.allowPunctualLights,
      allowRectLights: caps.allowRectLights,
      allowSourceExtents: caps.allowSourceExtents && caps.allowPunctualLights,
      allowContactShadow: caps.allowContactShadow,
      allowSecondaryDirShadow: caps.allowLocalShadows,
    },
  );
  if (hasSpecularHook) {
    directLightingWgsl = directLightingWgsl
      .replace('  let f0_dielectric =', '  var f0_dielectric =')
      .replace('  let spec_f90 =', '  var spec_f90 =')
      .replace('  let f0 =', '  var f0 =')
      .replace('  let clearcoat =', '  var clearcoat =')
      .replace('  let cc_rough =', '  var cc_rough =')
      .replace('  let sheen =', '  var sheen =')
      .replace('  let sheen_rough =', '  var sheen_rough =')
      .replace('  let sheen_color =', '  var sheen_color =')
      .replace('  let anisotropy =', '  var anisotropy =')
      .replace('  let shadow_idx =', `${custom.fsSpecularOverrideWgsl}\n  let shadow_idx =`);
  }
  if (hasFinishHook) {
    directLightingWgsl = directLightingWgsl
      .replace(
        '  var direct = vec3<f32>(0.0);',
        '  var direct = vec3<f32>(0.0);\n  var sheen_direct = vec3<f32>(0.0);',
      )
      .replace(
        '      direct = direct + eval_physical_brdf(n, v, l, spec_l, spec_energy, base, f0, roughness, metallic, ndotv, clearcoat, cc_rough, sheen, sheen_color, sheen_rough, transmission, anisotropy, aniso_t, aniso_b) * radiance;',
        `      let _sheen_e_dir = select(1.0, clamp(1.0 - sheen * max(sheen_color.r, max(sheen_color.g, sheen_color.b)) * max(ibl_sheen_brdf(ndotv, sheen_rough), ibl_sheen_brdf(max(dot(n, l), 0.0), sheen_rough)), 0.0, 1.0), sheen > 0.0);
      direct = direct + eval_physical_brdf(n, v, l, spec_l, spec_energy, base, f0, roughness, metallic, ndotv, clearcoat, cc_rough, 0.0, sheen_color, sheen_rough, transmission, anisotropy, aniso_t, aniso_b) * (radiance * _sheen_e_dir);
      if (sheen > 0.0) {
        sheen_direct = sheen_direct + eval_direct_sheen(n, v, l, ndotv, sheen, sheen_color, sheen_rough) * radiance;
      }`,
      );
  }
  if (
    custom?.fsDirectLightingPreLoopWgsl !== undefined &&
    custom.fsDirectLightingPreLoopWgsl.length > 0
  ) {
    const loopAnchor = directLightingWgsl.includes('  var i_next: u32 = 0u;')
      ? '  var i_next: u32 = 0u;'
      : '  let light_count =';
    directLightingWgsl = directLightingWgsl.replace(
      loopAnchor,
      `${custom.fsDirectLightingPreLoopWgsl}\n${loopAnchor}`,
    );
  }
  if (
    custom?.fsDirectLightingDeltaWgsl !== undefined &&
    custom.fsDirectLightingDeltaWgsl.length > 0
  ) {
    const anchor = hasFinishHook
      ? '      if (sheen > 0.0) {\n        sheen_direct = sheen_direct + eval_direct_sheen(n, v, l, ndotv, sheen, sheen_color, sheen_rough) * radiance;\n      }'
      : effectivePhysicalExt
        ? '      direct = direct + eval_physical_brdf(n, v, l, spec_l, spec_energy, base, f0, roughness, metallic, ndotv, clearcoat, cc_rough, sheen, sheen_color, sheen_rough, transmission, anisotropy, aniso_t, aniso_b) * radiance;'
        : caps.allowSourceExtents && caps.allowPunctualLights
          ? '      direct = direct + eval_pbr_brdf_ext(n, v, l, spec_l, spec_energy, base, f0, roughness, metallic, ndotv) * radiance;'
          : '      direct = direct + eval_pbr_brdf(n, v, l, base, f0, roughness, metallic, ndotv) * radiance;';
    directLightingWgsl = directLightingWgsl.replace(
      anchor,
      `${anchor}\n${custom.fsDirectLightingDeltaWgsl}`,
    );
  }
  if (custom?.lightsOverrideExtraSlot !== undefined) {
    directLightingWgsl = directLightingWgsl.replace(
      'in.obj_meta.y',
      `(bitcast<u32>(u_mat.extra[${custom.lightsOverrideExtraSlot + 1}].w) & 0x007fffffu)`,
    );
  }
  return directLightingWgsl;
}

interface StandardPbrResolvedFlags {
  readonly caps: KernelSceneShaderCaps;
  readonly hasSpecularHook: boolean;
  readonly hasFinishHook: boolean;
  readonly hasIndirectHook: boolean;
  readonly isUnlitOnly: boolean;
  readonly isLitOnly: boolean;
  readonly allowPhysicalExt: boolean;
  readonly allowDiscard: boolean;
  readonly skipStdTex: boolean;
  readonly texMask: number;
  readonly useF16: boolean;
}

function resolveStandardPbrFlags(
  custom: Kernel4BglCustomSurfaceOptions | undefined,
  specOverride: Partial<KernelStandardPbrSpec> | undefined,
  sceneCapsIn: Partial<KernelSceneShaderCaps> | undefined,
): StandardPbrResolvedFlags {
  const caps = resolveSceneShaderCaps(sceneCapsIn);
  const hasSpecularHook = (custom?.fsSpecularOverrideWgsl?.length ?? 0) > 0;
  const hasFinishHook = (custom?.fsFinishLightingWgsl?.length ?? 0) > 0;
  const hasIndirectHook = (custom?.fsIndirectLightingWgsl?.length ?? 0) > 0;
  const isUnlitOnly = custom?.unlit === true || specOverride?.unlit === true;
  const isLitOnly = custom === undefined && specOverride?.unlit === false;
  const basePhysical =
    custom !== undefined
      ? custom.allowPhysicalExt !== false
      : (specOverride?.allowPhysicalExt ?? true);
  const allowPhysicalExt = !isUnlitOnly && (hasSpecularHook || hasFinishHook || basePhysical);
  const baseDiscard =
    custom !== undefined ? custom.allowDiscard !== false : (specOverride?.allowDiscard ?? true);
  const allowDiscard = caps.allowClipOrLodFade || baseDiscard;
  const skipStdTex = custom?.skipStandardTextureSamples === true;
  const texMask = skipStdTex ? 0 : (specOverride?.texMask ?? 31);
  return {
    caps,
    hasSpecularHook,
    hasFinishHook,
    hasIndirectHook,
    isUnlitOnly,
    isLitOnly,
    allowPhysicalExt,
    allowDiscard,
    skipStdTex,
    texMask,
    useF16: caps.shaderFloat16 && !isUnlitOnly,
  };
}

function buildStandardPbrSampleBlocks(
  texMask: number,
  skipStdTex: boolean,
  hasCustom: boolean,
  allowPhysicalExt: boolean,
): {
  readonly hasNormalTex: boolean;
  readonly uvDerivLines: string;
  readonly sampleLines: string;
  readonly normalDecodeBlock: string;
  readonly normalSpreadBlock: string;
} {
  const hasAlbedoTex = (texMask & 1) !== 0;
  const hasNormalTex = (texMask & 2) !== 0;
  const hasMrTex = (texMask & 4) !== 0;
  const hasOccTex = (texMask & 8) !== 0;
  const hasEmissiveTex = (texMask & 16) !== 0;
  const uvDerivLines =
    hasNormalTex || hasCustom || allowPhysicalExt
      ? '  let duv_dx = dpdx(mat_uv);\n  let duv_dy = dpdy(mat_uv);'
      : '';
  const sampleLines = [
    hasAlbedoTex
      ? '  let sample_uv = select(mat_uv, vec2<f32>(mat_uv.x, 1.0 - mat_uv.y), (mat_flags & 16u) != 0u);\n  let tex = textureSample(t_albedo, s_albedo, sample_uv);'
      : '  let tex = vec4<f32>(1.0);',
    hasNormalTex ? '  let n_sample_raw = textureSample(t_normal, s_albedo, mat_uv).xyz;' : '',
    hasMrTex
      ? '  let mr_tex = textureSample(t_metallic_roughness, s_albedo, mat_uv);'
      : '  let mr_tex = vec4<f32>(1.0);',
    hasOccTex
      ? '  let occ_tex = textureSample(t_occlusion, s_albedo, mat_uv).r;'
      : '  let occ_tex = 1.0;',
    hasEmissiveTex
      ? '  let emissive_tex = textureSample(t_emissive, s_albedo, mat_uv).rgb;'
      : '  let emissive_tex = vec3<f32>(1.0);',
  ].join('\n');
  const normalDecodeBlock = hasNormalTex
    ? `  if ((mat_flags & 4u) != 0u) {
    n = decode_tangent_normal(n_sample_raw, u_mat.normal_extra.xy, geom_n, in.world_t, dpos_dx, dpos_dy, duv_dx, duv_dy);
  }`
    : '';
  // UE 5.8.1 BasePassPixelShader.usf (GeometricSpecularAA) & Three.js getGeometryRoughness:
  // specular AA must use geometric normal derivatives only; taking dpdx/dpdy of the perturbed
  // normal map over-inflates roughness on high-frequency strand/detail normal maps.
  const normalSpreadBlock = skipStdTex
    ? '  var roughness = clamp(u_mat.pbr_params.x, 0.045, 1.0);'
    : `  let geom_spread_v = max(abs(dpdx(geom_n)), abs(dpdy(geom_n)));
  let normal_spread = max(max(geom_spread_v.x, geom_spread_v.y), geom_spread_v.z);
  var roughness = clamp(min(max(u_mat.pbr_params.x * mr_tex.g, 0.045) + normal_spread, 1.0), 0.045, 1.0);`;
  return { hasNormalTex, uvDerivLines, sampleLines, normalDecodeBlock, normalSpreadBlock };
}

function buildStandardPbrDiscardBlock(allowDiscard: boolean, allowClipOrLodFade: boolean): string {
  if (!allowDiscard) {
    return '  let is_a2c = (mat_flags & 512u) != 0u && (u_view.view_flags.x & 128u) != 0u;';
  }
  const clipLodBlock = allowClipOrLodFade
    ? `
  let _lod_fade = bitcast<f32>(in.obj_meta.z);
  if (_lod_fade != 0.0) {
    let lod_noise = fract(52.9829189 * fract(dot(floor(in.pos.xy), vec2<f32>(0.06711056, 0.00583715))));
    if (_lod_fade > 0.0 && lod_noise < _lod_fade) { discard; }
    if (_lod_fade < 0.0 && lod_noise >= -_lod_fade) { discard; }
  }
  let has_cp0 = dot(u_view.clip_plane.xyz, u_view.clip_plane.xyz) > 0.0;
  let has_cp1 = dot(u_view.clip_plane1.xyz, u_view.clip_plane1.xyz) > 0.0;
  if (has_cp0 || has_cp1) {
    let c0 = dot(in.world_pos, u_view.clip_plane.xyz) + u_view.clip_plane.w < 0.0;
    let c1 = dot(in.world_pos, u_view.clip_plane1.xyz) + u_view.clip_plane1.w < 0.0;
    let clipped = select(
      select(c0 || c1, c0 && c1, u_view.clip_meta.x > 0.5),
      select(c1, c0, has_cp0),
      !(has_cp0 && has_cp1),
    );
    if (clipped) {
      discard;
    }
    if (!is_front && u_view.clip_meta.z > 0.5) {
      let d0 = dot(in.world_pos, u_view.clip_plane.xyz) + u_view.clip_plane.w;
      let d1 = dot(in.world_pos, u_view.clip_plane1.xyz) + u_view.clip_plane1.w;
      let use_cp0 = has_cp0 && (!has_cp1 || d0 <= d1);
      n = -normalize(select(u_view.clip_plane1.xyz, u_view.clip_plane.xyz, use_cp0));
    }
  }`
    : '';
  return `  let alpha_fw = fwidth(alpha);
  let alpha_hash_t = kernel_alpha_hash_threshold(in.local_pos);${clipLodBlock}
  // UE 5.8.1 BasePassPixelShader.usf (MATERIALBLENDING_MASKED_USING_COVERAGE):
  // alpha-to-coverage requires an MSAA target; single-sampled masked materials use standard alphaTest discard.
  let is_a2c = (mat_flags & 512u) != 0u && (u_view.view_flags.x & 128u) != 0u;
  if ((mat_flags & 2u) != 0u) {
    if (is_a2c) {
      alpha = smoothstep(alpha_cutoff, alpha_cutoff + max(alpha_fw, 1e-4), alpha);
      if (alpha <= 0.0) {
        discard;
      }
    } else if (alpha <= alpha_cutoff) {
      discard;
    }
  }
  if ((mat_flags & 256u) != 0u && alpha < alpha_hash_t) {
    discard;
  }`;
}

function buildStandardPbrPhysicalBlocks(
  allowPhysicalExt: boolean,
  envTexIdent: string,
  groundColorExpr: string,
  skyColorIntExpr: string,
) {
  if (!allowPhysicalExt) {
    return {
      anisoIblBlock: '    let ibl_n = n;',
      offLerpExpr: 'clamp(1.0 - r2, 0.0, 1.0) * (sqrt(clamp(1.0 - r2, 0.0, 1.0)) + r2)',
      clearcoatEnvBlock: '',
      clearcoatSolidBlock: '',
      sheenIndirectBlock: '',
      transmissionBlock: '',
    };
  }
  return {
    anisoIblBlock: `    var ibl_n = n;
    // UE 5.8.1 ModifyGGXAnisotropicNormalRoughness / Filament KHR_materials_anisotropy:
    // Bend the IBL reflection normal around the unit geometric anisotropic bitangent (aniso_geom_b)
    // with the fourth-power roughness falloff (1 - anisotropy * (1 - roughness))^4.
    if (anisotropy > 0.001) {
      let aniso_tangent = cross(aniso_geom_b, v);
      let bent_n_raw = cross(aniso_tangent, aniso_geom_b);
      let bent_n_len2 = dot(bent_n_raw, bent_n_raw);
      let bent_n = select(n, bent_n_raw * inverseSqrt(bent_n_len2), bent_n_len2 > 1e-8);
      let aniso_keep = clamp(1.0 - anisotropy * (1.0 - roughness), 0.0, 1.0);
      let aniso_keep2 = aniso_keep * aniso_keep;
      let ibl_n_raw = mix(bent_n, n, aniso_keep2 * aniso_keep2);
      let ibl_n_len2 = dot(ibl_n_raw, ibl_n_raw);
      ibl_n = select(n, ibl_n_raw * inverseSqrt(ibl_n_len2), ibl_n_len2 > 1e-8);
    }`,
    offLerpExpr: `select(
      clamp(1.0 - r2, 0.0, 1.0) * (sqrt(clamp(1.0 - r2, 0.0, 1.0)) + r2),
      clamp(1.0 - r2 * r2, 0.0, 1.0),
      anisotropy > 0.001,
    )`,
    clearcoatEnvBlock: `
    if (clearcoat > 0.0) {
      // UE 5.8.1 ShadingModels.ush / ReflectionEnvironmentPixelShader.usf:
      // integrate clearcoat IBL with roughness-attenuated EnvBRDFApprox(0.04, cc_rough, NoV)
      // instead of unfiltered Schlick (1 - NoV)^5 which over-brightens grazing rims.
      let cc_r = max(cc_rough, 0.045);
      let cc_r2 = cc_r * cc_r;
      let cc_dfg = env_approximate_dfg(cc_r, ndotv);
      let f_cc_v = 0.04 * cc_dfg.x + cc_dfg.y;
      let cc_off_s = clamp(1.0 - cc_r2, 0.0, 1.0);
      let cc_off_l = cc_off_s * (sqrt(cc_off_s) + cc_r2);
      let cc_r_dir = normalize(mix(n, reflect(-v, n), cc_off_l));
      let cc_r_c = clamp(cc_r, 0.0, 1.0);
      let cc_mip = clamp(cc_r_c * (1.7 - 0.7 * cc_r_c) * spec_max_mip, 0.0, spec_max_mip);
      let env_cc = textureSampleLevel(${envTexIdent}, s_env_cube, cc_r_dir, cc_mip).rgb * ibl_scale;
      let cc_spec_ao = clamp(pow(max(ndotv + ao, 0.0), cc_r2) - 1.0 + ao, 0.0, 1.0);
      ambient = ambient * (1.0 - clearcoat * f_cc_v) + env_cc * (clearcoat * f_cc_v) * cc_spec_ao;
    }`,
    clearcoatSolidBlock: `
    if (clearcoat > 0.0 && !sky_irradiance_only) {
      let cc_r2 = cc_rough * cc_rough;
      let cc_dfg = env_approximate_dfg(cc_rough, ndotv);
      let f_cc_v = 0.04 * cc_dfg.x + cc_dfg.y;
      let cc_r_dir = reflect(-v, n);
      let solid_cc = mix(${groundColorExpr}, ${skyColorIntExpr}.rgb, dot(cc_r_dir, hemi_up) * 0.5 + 0.5) * solid_scale;
      let cc_spec_ao = clamp(pow(max(ndotv + ao, 0.0), cc_r2) - 1.0 + ao, 0.0, 1.0);
      ambient = ambient * (1.0 - clearcoat * f_cc_v) + solid_cc * (clearcoat * f_cc_v) * cc_spec_ao;
    }`,
    sheenIndirectBlock: `  var sheen_indirect = vec3<f32>(0.0);
  if (sheen > 0.0) {
    let sheen_albedo = ibl_sheen_brdf(ndotv, sheen_rough);
    let sheen_max = max(sheen_color.r, max(sheen_color.g, sheen_color.b));
    let sheen_energy_comp = clamp(1.0 - sheen * sheen_max * sheen_albedo, 0.0, 1.0);
    ambient = ambient * sheen_energy_comp;
    let sheen_irr = hemi * sky_i + select(vec3<f32>(0.0), env_irr_out, has_env);
    sheen_indirect = sheen_irr * sheen_color * sheen * sheen_albedo * ao;
  }`,
    transmissionBlock: `
  if (transmission > 0.0) {
    let bg_dim = max(vec2<f32>(textureDimensions(t_scene_backdrop)), vec2<f32>(1.0, 1.0));
    let bg_uv = clamp(in.pos.xy / bg_dim, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
    let bg_sample = textureSampleLevel(t_scene_backdrop, s_env_cube, bg_uv, 0.0);
    let trans_dfg = env_approximate_dfg(roughness, ndotv);
    let f_trans = f0 * trans_dfg.x + vec3<f32>(spec_f90) * trans_dfg.y;
    let transmitted = (vec3<f32>(1.0) - f_trans) * base * bg_sample.rgb;
    lit_raw = lit_raw + transmitted * transmission;
    let trans_factor = (base.r + base.g + base.b) / 3.0;
    let backdrop_a = 1.0 - (1.0 - bg_sample.a) * trans_factor;
    alpha = clamp(alpha * mix(1.0, backdrop_a, transmission), 0.0, 1.0);
  }`,
  };
}

function buildStandardPbrLightingTail(
  flags: StandardPbrResolvedFlags,
  custom: Kernel4BglCustomSurfaceOptions | undefined,
  envTexIdent: string,
  envMetaExpr: string,
  fogApply: (inVar: string, outVar: string) => string,
): string {
  if (flags.isUnlitOnly) {
    return `
  let unlit_raw = base * u_view.camera_pos_exposure.w;
${fogApply('unlit_raw', 'unlit_hdr')}
  let unlit_out = kernel_sanitize_hdr(select(unlit_hdr, unlit_hdr * alpha, is_premul));
  return vec4<f32>(unlit_out, alpha);
}
`;
  }
  const loSlot = custom?.lightsOverrideExtraSlot;
  const skyColorIntExpr =
    loSlot !== undefined ? `u_mat.extra[${loSlot}]` : 'u_view.sky_color_intensity';
  const groundColorExpr =
    loSlot !== undefined ? `u_mat.extra[${loSlot + 1}].rgb` : 'u_view.ground_color_bias.rgb';
  const hemiDirExpr =
    loSlot !== undefined ? `u_mat.extra[${loSlot + 2}].xyz` : 'u_view.fog_params2.yzw';
  const skyIrrOnlyExpr = loSlot !== undefined ? 'true' : '((u_view.view_flags.x & 256u) != 0u)';
  const directLightingWgsl = composeDirectLightingWgsl(flags.caps, flags.allowPhysicalExt, custom);
  const phys = buildStandardPbrPhysicalBlocks(
    flags.allowPhysicalExt,
    envTexIdent,
    groundColorExpr,
    skyColorIntExpr,
  );
  const unlitBranch = flags.isLitOnly
    ? ''
    : `
  if ((mat_flags & 8u) != 0u) {
    let unlit_raw = base * u_view.camera_pos_exposure.w;
${fogApply('unlit_raw', 'unlit_hdr')}
    let unlit_out = kernel_sanitize_hdr(select(unlit_hdr, unlit_hdr * alpha, is_premul));
    return vec4<f32>(unlit_out, alpha);
  }`;
  const envIndirectBody = flags.hasIndirectHook
    ? `    let _dfg = env_approximate_dfg(roughness, ndotv);
    let _ems = clamp(1.0 - _dfg.x - _dfg.y, 0.0, 1.0);
    let _single_d = f0_dielectric * _dfg.x + vec3<f32>(_dfg.y * spec_f90);
    let _favg_d = f0_dielectric + (vec3<f32>(1.0) - f0_dielectric) * (1.0 / 21.0);
    let _multi_d = _single_d * _favg_d * _ems / max(vec3<f32>(1.0) - _ems * _favg_d, vec3<f32>(1e-6));
    let _single_m = base_diff * _dfg.x + vec3<f32>(_dfg.y * spec_f90);
    let _favg_m = base_diff + (vec3<f32>(1.0) - base_diff) * (1.0 / 21.0);
    let _multi_m = _single_m * _favg_m * _ems / max(vec3<f32>(1.0) - _ems * _favg_m, vec3<f32>(1e-6));
    let _single = mix(_single_d, _single_m, metallic);
    let _multi = mix(_multi_d, _multi_m, metallic);
    let _spec_ao = clamp(pow(max(ndotv + ao, 0.0), r2) - 1.0 + ao, 0.0, 1.0);
    indirect_specular = env_rad * _single * _spec_ao + env_irr * _multi * ao;
    let _kd = max(vec3<f32>(1.0) - _single_d - _multi_d, vec3<f32>(0.0)) * (1.0 - metallic);
    indirect_diffuse = indirect_diffuse + base_diff * _kd * env_irr * ao;
${custom?.fsIndirectLightingWgsl ?? ''}
    ambient = indirect_diffuse + indirect_specular;`
    : `    ambient = ambient + eval_ibl_multiscatter(base_diff, f0_dielectric, spec_f90, roughness, metallic, ndotv, ao, env_rad, env_irr, 1.0);`;
  const solidIndirectBody = flags.hasIndirectHook
    ? `    if (solid_scale > 0.0 && !sky_irradiance_only) {
      let _r2 = roughness * roughness;
      let _dfg = env_approximate_dfg(roughness, ndotv);
      let _ems = clamp(1.0 - _dfg.x - _dfg.y, 0.0, 1.0);
      let _single_d = f0_dielectric * _dfg.x + vec3<f32>(_dfg.y * spec_f90);
      let _favg_d = f0_dielectric + (vec3<f32>(1.0) - f0_dielectric) * (1.0 / 21.0);
      let _multi_d = _single_d * _favg_d * _ems / max(vec3<f32>(1.0) - _ems * _favg_d, vec3<f32>(1e-6));
      let _single_m = base_diff * _dfg.x + vec3<f32>(_dfg.y * spec_f90);
      let _favg_m = base_diff + (vec3<f32>(1.0) - base_diff) * (1.0 / 21.0);
      let _multi_m = _single_m * _favg_m * _ems / max(vec3<f32>(1.0) - _ems * _favg_m, vec3<f32>(1e-6));
      let _single = mix(_single_d, _single_m, metallic);
      let _multi = mix(_multi_d, _multi_m, metallic);
      let _spec_ao = clamp(pow(max(ndotv + ao, 0.0), _r2) - 1.0 + ao, 0.0, 1.0);
      indirect_specular = solid_rad * _single * _spec_ao + solid_irr * _multi * ao;
      let _kd = max(vec3<f32>(1.0) - _single_d - _multi_d, vec3<f32>(0.0)) * (1.0 - metallic);
      indirect_diffuse = base_diff * _kd * solid_irr * ao;
    } else {
      indirect_diffuse = ambient;
      indirect_specular = vec3<f32>(0.0);
    }
    ${custom?.fsIndirectLightingWgsl ?? ''}
    ambient = indirect_diffuse + indirect_specular;`
    : `    if (solid_scale > 0.0 && !sky_irradiance_only) {
      ambient = eval_ibl_multiscatter(base_diff, f0_dielectric, spec_f90, roughness, metallic, ndotv, ao, solid_rad, solid_irr, 1.0);
    }`;
  const finishBlock = flags.hasFinishHook
    ? `  var outgoing_lit = ambient + direct;
${custom?.fsFinishLightingWgsl ?? ''}
  var lit_raw = (outgoing_lit + sheen_direct + sheen_indirect + emissive) * u_view.camera_pos_exposure.w;`
    : flags.allowPhysicalExt
      ? '  var lit_raw = (ambient + sheen_indirect + direct + emissive) * u_view.camera_pos_exposure.w;'
      : '  let lit_raw = (ambient + direct + emissive) * u_view.camera_pos_exposure.w;';
  return `${unlitBranch}

${directLightingWgsl}

  let base_diff = ${flags.allowPhysicalExt ? 'base * (1.0 - transmission)' : 'base'};
  let hemi_dir = ${hemiDirExpr};
  let hemi_len = length(hemi_dir);
  let hemi_up = select(vec3<f32>(0.0, 1.0, 0.0), hemi_dir / hemi_len, hemi_len > 1e-4);
  let hemi = mix(${groundColorExpr}, ${skyColorIntExpr}.rgb, dot(n, hemi_up) * 0.5 + 0.5);
  let has_env = ${envMetaExpr}.x > 0.0;
  let sky_i = max(${skyColorIntExpr}.w, 0.0);
  let hemi_kd = eval_dielectric_diffuse_kd(f0_dielectric, spec_f90, roughness, metallic, ndotv);
  var ambient = base_diff * hemi_kd * hemi * sky_i * ao;
  var env_irr_out = hemi * sky_i;${
    flags.hasIndirectHook
      ? '\n  var indirect_diffuse = ambient;\n  var indirect_specular = vec3<f32>(0.0);'
      : ''
  }
  if (has_env) {
    let ibl_scale = ${envMetaExpr}.x * max(u_mat.normal_extra.z, 0.0);
    let r2 = roughness * roughness;
${phys.anisoIblBlock}
    // Off-specular peak direction for GGX IBL.
    let off_lerp = ${phys.offLerpExpr};
    let r_dir = normalize(mix(ibl_n, reflect(-v, ibl_n), off_lerp));
    let is_pmrem = ${envMetaExpr}.z > 0.5;
    let spec_max_mip = select(${envMetaExpr}.y, max(${envMetaExpr}.y - 1.0, 0.0), is_pmrem);
    // UE 5.8.1 ComputeReflectionCaptureMipFromRoughness quadratic curve t = r * (1.7 - 0.7 * r)
    // (exact inverse of env-pmrem.ts r = (1.7 - sqrt(2.89 - 2.8 * t)) / 1.4).
    let r_clamped = clamp(roughness, 0.0, 1.0);
    let spec_mip = clamp(r_clamped * (1.7 - 0.7 * r_clamped) * spec_max_mip, 0.0, spec_max_mip);
    let env_rad = textureSampleLevel(${envTexIdent}, s_env_cube, r_dir, spec_mip).rgb * ibl_scale;
    let env_irr = textureSampleLevel(${envTexIdent}, s_env_cube, n, ${envMetaExpr}.y).rgb * ibl_scale;
    env_irr_out = env_irr;
${envIndirectBody}${phys.clearcoatEnvBlock}
  } else {
    let solid_scale = sky_i;
    let solid_irr = hemi * solid_scale;
    let solid_r2 = roughness * roughness;
    let solid_off_smooth = clamp(1.0 - solid_r2, 0.0, 1.0);
    let solid_off_lerp = solid_off_smooth * (sqrt(solid_off_smooth) + solid_r2);
    let solid_r_dir = normalize(mix(n, reflect(-v, n), solid_off_lerp));
    let solid_rad = mix(${groundColorExpr}, ${skyColorIntExpr}.rgb, dot(solid_r_dir, hemi_up) * 0.5 + 0.5) * solid_scale;
    let sky_irradiance_only = ${skyIrrOnlyExpr};
${solidIndirectBody}${phys.clearcoatSolidBlock}
  }
${phys.sheenIndirectBlock}
${finishBlock}${phys.transmissionBlock}
${fogApply('lit_raw', 'hdr')}
  let lit_out = kernel_sanitize_hdr(select(hdr, hdr * alpha, is_premul));
  return vec4<f32>(lit_out, alpha);
}
`;
}

function standardPbrShader(
  skinned: boolean,
  rawCustom?: Kernel4BglCustomSurfaceOptions,
  specOverride?: Partial<KernelStandardPbrSpec>,
  sceneCapsIn?: Partial<KernelSceneShaderCaps>,
): string {
  const custom = packCustomSurfaceOptions(rawCustom);
  const flags = resolveStandardPbrFlags(custom, specOverride, sceneCapsIn);
  const { caps, isUnlitOnly, allowPhysicalExt, allowDiscard, skipStdTex, texMask, useF16 } = flags;
  const bindings = applyCustomGroup1Wgsl(
    kernelPbrBindings(skinned, custom?.extraVec4Count),
    custom,
  );
  const helpers =
    custom?.helperWgsl !== undefined && custom.helperWgsl.length > 0
      ? `${custom.helperWgsl}\n`
      : '';
  const vsWgsl = buildStandardVertexWgsl(skinned, custom);
  const surfaceHook = custom !== undefined ? `\n${custom.fsSurfaceWgsl}\n` : '';
  const useMatEnv = custom?.useMaterialEnvCube === true;
  const envTexIdent = useMatEnv ? 't_mat_env_cube' : 't_env_cube';
  const envMetaExpr = useMatEnv ? 'u_mat.extra[0]' : 'u_view.env_meta';
  const pbrPreamble = isUnlitOnly
    ? ''
    : `${kernelPbrLighting('textureSampleCompareLevel', {
        shadowFilterMode: caps.shadowFilterMode,
        singleCascade: caps.singleCascade,
        allowLocalShadows: caps.allowLocalShadows && caps.allowPunctualLights,
        allowPhysicalExt,
        allowRectLights: caps.allowRectLights,
        allowSourceExtents: caps.allowSourceExtents && caps.allowPunctualLights,
        useF16,
      })}\n`;
  const iblCompPreamble = isUnlitOnly ? '' : `${kernelIblEnergyCompWgsl(useF16)}\n`;
  const fogHelper = caps.allowFog
    ? `${kernelWgslApplyFog('u_view', 'apply_view_fog', true)}\n`
    : '';
  const alphaHashHelper = allowDiscard ? `${KERNEL_WGSL_ALPHA_HASH}\n` : '';
  const samples = buildStandardPbrSampleBlocks(
    texMask,
    skipStdTex,
    custom !== undefined,
    allowPhysicalExt,
  );
  const normalPerturbHelper =
    samples.hasNormalTex || custom !== undefined ? `${KERNEL_WGSL_PERTURB_NORMAL_ARB}\n` : '';
  const enableHeader = useF16 ? 'enable f16;\n' : '';
  const discardBlock = buildStandardPbrDiscardBlock(allowDiscard, caps.allowClipOrLodFade);
  const fogApply = (inVar: string, outVar: string) =>
    caps.allowFog
      ? `  var ${outVar} = ${inVar};\n  if (!skip_fog) {\n    ${outVar} = apply_view_fog(${inVar}, in.world_pos, is_additive);\n  }`
      : `  let ${outVar} = ${inVar};`;
  const lightingTail = buildStandardPbrLightingTail(
    flags,
    custom,
    envTexIdent,
    envMetaExpr,
    fogApply,
  );
  return /* wgsl */ `${enableHeader}
const PI: f32 = 3.14159265359;

${KERNEL_STANDARD_VIEW_UNIFORM}
${bindings}
@group(2) @binding(5) var t_env_cube: texture_cube<f32>;
@group(2) @binding(6) var s_env_cube: sampler;
@group(2) @binding(7) var t_scene_backdrop: texture_2d<f32>;
@group(3) @binding(0) var<storage, read> s_instance_rows: array<u32>;

${helpers}${vsWgsl}

${iblCompPreamble}${pbrPreamble}${fogHelper}
${kernelWgslTransformUv('u_mat', 'transform_mat_uv')}

${normalPerturbHelper}${KERNEL_WGSL_HDR_GUARD}

${alphaHashHelper}@fragment
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
  let mat_uv = transform_mat_uv(in.uv);
  let dpos_dx = dpdx(in.world_pos);
  let dpos_dy = dpdy(in.world_pos);
${samples.uvDerivLines}
  let mat_flags = u32(u_mat.pbr_params.w + 0.5);
${samples.sampleLines}
  let v_col = select(vec3<f32>(1.0, 1.0, 1.0), in.v_color, (mat_flags & 32u) != 0u);
  var base = tex.rgb * u_mat.albedo.rgb * in.tint.rgb * v_col;
  var alpha = clamp(tex.a * u_mat.albedo.a * in.tint.a, 0.0, 1.0);
  var alpha_cutoff = u_mat.pbr_params.z;
  let use_flat = (mat_flags & 128u) != 0u || dot(in.world_n, in.world_n) < 1e-6;
  let flat_cross = cross(dpos_dy, dpos_dx);
  let flat_len = length(flat_cross);
  let flat_n = select(vec3<f32>(0.0, 1.0, 0.0), flat_cross / flat_len, flat_len > 1e-8);
  let in_n_len2 = dot(in.world_n, in.world_n);
  let safe_in_n = in.world_n * inverseSqrt(max(in_n_len2, 1e-12));
  let raw_n = select(safe_in_n, flat_n, use_flat);
  let eff_front = is_front != ((mat_flags & 4096u) != 0u);
  let geom_n = select(select(-raw_n, raw_n, eff_front), raw_n, use_flat);
  var n = geom_n;
${samples.normalDecodeBlock}
${samples.normalSpreadBlock}
  var metallic = clamp(u_mat.pbr_params.y * mr_tex.b, 0.0, 1.0);
  var specular_intensity = max(u_mat.physical2.z, 0.0);
  var ao = mix(1.0, occ_tex, clamp(u_mat.emissive_occ.w, 0.0, 1.0));
  var emissive = u_mat.emissive_occ.rgb * emissive_tex;${surfaceHook}
${discardBlock}
  let is_transparent = (mat_flags & 1u) != 0u;
  let is_no_blending = (mat_flags & 2048u) != 0u;
  if (!is_transparent && !is_a2c && !is_no_blending) {
    alpha = 1.0;
  }
  let is_premul = (mat_flags & 1024u) != 0u;
  let is_additive = (mat_flags & 8192u) != 0u;
  let skip_fog = (mat_flags & 64u) != 0u;${lightingTail}`;
}

export function buildKernel4BglStandardPbrWgsl(
  spec: KernelStandardPbrSpec,
  sceneCaps?: Partial<KernelSceneShaderCaps>,
): string {
  return standardPbrShader(spec.skinned, undefined, spec, sceneCaps);
}

export const WGSL_KERNEL_4BGL_PBR = standardPbrShader(false);
export const WGSL_KERNEL_4BGL_PBR_SKINNED = standardPbrShader(true);

function gbufferShader(skinned: boolean): string {
  return /* wgsl */ `
${KERNEL_STANDARD_VIEW_UNIFORM}
${kernelPbrBindings(skinned)}
@group(3) @binding(0) var<storage, read> s_instance_rows: array<u32>;

${buildStandardVertexWgsl(skinned)}

${kernelWgslTransformUv('u_mat', 'transform_mat_uv')}

${KERNEL_WGSL_PERTURB_NORMAL_ARB}

struct GBufferOut {
  @location(0) normal_out: vec4<f32>,
  @location(1) diffuse_out: vec4<f32>,
  @location(2) metal_rough_out: vec4<f32>,
  @location(3) roughness_out: vec4<f32>,
};

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> GBufferOut {
  let mat_uv = transform_mat_uv(in.uv);
  let dpos_dx = dpdx(in.world_pos);
  let dpos_dy = dpdy(in.world_pos);
  let duv_dx = dpdx(mat_uv);
  let duv_dy = dpdy(mat_uv);
  let mat_flags = u32(u_mat.pbr_params.w + 0.5);
  let sample_uv = select(mat_uv, vec2<f32>(mat_uv.x, 1.0 - mat_uv.y), (mat_flags & 16u) != 0u);
  let tex = textureSample(t_albedo, s_albedo, sample_uv);
  let n_sample_raw = textureSample(t_normal, s_albedo, mat_uv).xyz;
  let mr_tex = textureSample(t_metallic_roughness, s_albedo, mat_uv);
  let occ_tex = textureSample(t_occlusion, s_albedo, mat_uv).r;
  let v_col = select(vec3<f32>(1.0, 1.0, 1.0), in.v_color, (mat_flags & 32u) != 0u);
  let base = tex.rgb * u_mat.albedo.rgb * in.tint.rgb * v_col;
  let alpha = clamp(tex.a * u_mat.albedo.a * in.tint.a, 0.0, 1.0);
  let use_flat = (mat_flags & 128u) != 0u || dot(in.world_n, in.world_n) < 1e-6;
  let flat_cross = cross(dpos_dy, dpos_dx);
  let flat_len = length(flat_cross);
  let flat_n = select(vec3<f32>(0.0, 1.0, 0.0), flat_cross / flat_len, flat_len > 1e-8);
  let in_n_len2 = dot(in.world_n, in.world_n);
  let safe_in_n = in.world_n * inverseSqrt(max(in_n_len2, 1e-12));
  let raw_n = select(safe_in_n, flat_n, use_flat);
  let eff_front = is_front != ((mat_flags & 4096u) != 0u);
  let geom_n = select(select(-raw_n, raw_n, eff_front), raw_n, use_flat);
  var n = geom_n;
  if ((mat_flags & 4u) != 0u) {
    n = decode_tangent_normal(n_sample_raw, u_mat.normal_extra.xy, geom_n, in.world_t, dpos_dx, dpos_dy, duv_dx, duv_dy);
  }
  // UE 5.8.1 BasePassPixelShader.usf (GeometricSpecularAA): geometric normal derivatives only.
  let geom_spread_v = max(abs(dpdx(geom_n)), abs(dpdy(geom_n)));
  let normal_spread = max(max(geom_spread_v.x, geom_spread_v.y), geom_spread_v.z);
  let has_cp0 = dot(u_view.clip_plane.xyz, u_view.clip_plane.xyz) > 0.0;
  let has_cp1 = dot(u_view.clip_plane1.xyz, u_view.clip_plane1.xyz) > 0.0;
  if (has_cp0 || has_cp1) {
    let c0 = dot(in.world_pos, u_view.clip_plane.xyz) + u_view.clip_plane.w < 0.0;
    let c1 = dot(in.world_pos, u_view.clip_plane1.xyz) + u_view.clip_plane1.w < 0.0;
    let clipped = select(
      select(c0 || c1, c0 && c1, u_view.clip_meta.x > 0.5),
      select(c1, c0, has_cp0),
      !(has_cp0 && has_cp1),
    );
    if (clipped) {
      discard;
    }
  }
  let _lod_fade = bitcast<f32>(in.obj_meta.z);
  if (_lod_fade != 0.0 && abs(_lod_fade) < 1.0) {
    let lod_noise = fract(52.9829189 * fract(dot(floor(in.pos.xy), vec2<f32>(0.06711056, 0.00583715))));
    if (_lod_fade > 0.0 && lod_noise < _lod_fade) { discard; }
    if (_lod_fade < 0.0 && lod_noise >= -_lod_fade) { discard; }
  }
  if ((mat_flags & 2u) != 0u && alpha < u_mat.pbr_params.z) {
    discard;
  }
  if (!is_front && u_view.clip_meta.z > 0.5 && (has_cp0 || has_cp1)) {
    let d0 = dot(in.world_pos, u_view.clip_plane.xyz) + u_view.clip_plane.w;
    let d1 = dot(in.world_pos, u_view.clip_plane1.xyz) + u_view.clip_plane1.w;
    let use_cp0 = has_cp0 && (!has_cp1 || d0 <= d1);
    n = -normalize(select(u_view.clip_plane1.xyz, u_view.clip_plane.xyz, use_cp0));
  }
  let roughness = clamp(min(u_mat.pbr_params.x * mr_tex.g + 0.5 * normal_spread, 1.0), 0.045, 1.0);
  let metallic = clamp(u_mat.pbr_params.y * mr_tex.b, 0.0, 1.0);
  let ao = mix(1.0, occ_tex, clamp(u_mat.emissive_occ.w, 0.0, 1.0));
  let vn_raw = (u_view.view_mat * vec4<f32>(n, 0.0)).xyz;
  let vn_len = length(vn_raw);
  let vn = select(vec3<f32>(0.0, 0.0, 1.0), vn_raw / vn_len, vn_len > 1e-6);
  let n_mode = u32(max(u_view.env_meta.w, 0.0) + 0.5);
  var n_encoded = vn;
  if (n_mode == 1u) {
    n_encoded = vn * 0.5 + vec3<f32>(0.5);
  } else if (n_mode == 2u) {
    n_encoded = n;
  }
  var out: GBufferOut;
  out.normal_out = vec4<f32>(n_encoded, 1.0);
  out.diffuse_out = vec4<f32>(clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
  out.metal_rough_out = vec4<f32>(metallic, roughness, ao, 1.0);
  out.roughness_out = vec4<f32>(roughness, roughness, roughness, 1.0);
  return out;
}
`;
}

export const WGSL_KERNEL_4BGL_GBUFFER = gbufferShader(false);
export const WGSL_KERNEL_4BGL_GBUFFER_SKINNED = gbufferShader(true);

/**
 * Composes a custom 4-BGL surface WGSL program sharing the exact View/Scene/Instance bindings,
 * 48-light Cook-Torrance GGX lighting, shadow PCF, HDR IBL, and fog of `WGSL_KERNEL_4BGL_PBR`.
 */
export function buildKernel4BglCustomSurfaceWgsl(
  options: Kernel4BglCustomSurfaceOptions,
  sceneCaps?: Partial<KernelSceneShaderCaps>,
): string {
  return standardPbrShader(options.skinned, options, undefined, sceneCaps);
}

/**
 * Composes a 4-BGL depth-only shadow shader reusing the exact `@group(1)` material uniform,
 * custom textures/storage buffers, vertex deformation (`positionNode`), and optional fragment
 * alpha-test (`alphaTestNode` / `alphaTest`) of a custom 4-BGL surface shader.
 */
export function buildKernel4BglCustomShadowWgsl(
  rawOptions: Kernel4BglCustomSurfaceOptions & {
    readonly alphaTest?: boolean;
    readonly fsShadowWgsl?: string;
  },
): string {
  const options = packCustomSurfaceOptions(rawOptions) ?? rawOptions;
  const bindings = applyCustomGroup1Wgsl(
    kernelPbrBindings(options.skinned, options.extraVec4Count),
    options,
  );
  const helpers =
    options.helperWgsl !== undefined && options.helperWgsl.length > 0
      ? `${options.helperWgsl}\n`
      : '';
  const vsWgsl = buildStandardVertexWgsl(options.skinned, options)
    .replace('fn vs_main(', 'fn vs_shadow(')
    .replace('out.pos = u_view.view_proj * wp;', 'out.pos = u_view.cascade_vp[0] * wp;');
  const shadowBody = options.fsShadowWgsl ?? options.fsSurfaceWgsl;
  const fsBlock =
    options.alphaTest === true
      ? /* wgsl */ `
@fragment
fn fs_shadow(in: VsOut, @builtin(front_facing) is_front: bool) {
  let mat_uv = transform_mat_uv(in.uv);
  let dpos_dx = dpdx(in.world_pos);
  let dpos_dy = dpdy(in.world_pos);
  let duv_dx = dpdx(mat_uv);
  let duv_dy = dpdy(mat_uv);
  let mat_flags = u32(u_mat.pbr_params.w + 0.5);
  let sample_uv = select(mat_uv, vec2<f32>(mat_uv.x, 1.0 - mat_uv.y), (mat_flags & 16u) != 0u);
  let tex = textureSample(t_albedo, s_albedo, sample_uv);
  let n_sample_raw = textureSample(t_normal, s_albedo, mat_uv).xyz;
  let mr_tex = textureSample(t_metallic_roughness, s_albedo, mat_uv);
  let occ_tex = textureSample(t_occlusion, s_albedo, mat_uv).r;
  let emissive_tex = textureSample(t_emissive, s_albedo, mat_uv).rgb;
  let v_col = select(vec3<f32>(1.0, 1.0, 1.0), in.v_color, (mat_flags & 32u) != 0u);
  var base = tex.rgb * u_mat.albedo.rgb * in.tint.rgb * v_col;
  var alpha = clamp(tex.a * u_mat.albedo.a * in.tint.a, 0.0, 1.0);
  var alpha_cutoff = u_mat.pbr_params.z;
  let use_flat = (mat_flags & 128u) != 0u || dot(in.world_n, in.world_n) < 1e-6;
  let flat_cross = cross(dpos_dy, dpos_dx);
  let flat_len = length(flat_cross);
  let flat_n = select(vec3<f32>(0.0, 1.0, 0.0), flat_cross / flat_len, flat_len > 1e-8);
  let in_n_len2 = dot(in.world_n, in.world_n);
  let safe_in_n = in.world_n * inverseSqrt(max(in_n_len2, 1e-12));
  let raw_n = select(safe_in_n, flat_n, use_flat);
  let eff_front = is_front != ((mat_flags & 4096u) != 0u);
  let geom_n = select(select(-raw_n, raw_n, eff_front), raw_n, use_flat);
  var n = geom_n;
  var roughness = clamp(u_mat.pbr_params.x * mr_tex.g, 0.045, 1.0);
  var metallic = clamp(u_mat.pbr_params.y * mr_tex.b, 0.0, 1.0);
  var specular_intensity = max(u_mat.physical2.z, 0.0);
  var ao = mix(1.0, occ_tex, clamp(u_mat.emissive_occ.w, 0.0, 1.0));
  var emissive = u_mat.emissive_occ.rgb * emissive_tex;
  let _unused_shadow_refs = vec4<f32>(n.x + roughness + metallic + specular_intensity + ao + emissive.x + n_sample_raw.x + dpos_dx.x + dpos_dy.x + duv_dx.x + duv_dy.x, 0.0, 0.0, 0.0);
  if (_unused_shadow_refs.w > 1e30) { discard; }
${shadowBody}
  if (alpha <= alpha_cutoff) {
    discard;
  }
}`
      : '';
  return /* wgsl */ `
const PI: f32 = 3.14159265359;

${KERNEL_STANDARD_VIEW_UNIFORM}
${bindings}
@group(2) @binding(5) var t_env_cube: texture_cube<f32>;
@group(2) @binding(6) var s_env_cube: sampler;
@group(2) @binding(7) var t_scene_backdrop: texture_2d<f32>;
@group(3) @binding(0) var<storage, read> s_instance_rows: array<u32>;

${helpers}${vsWgsl}
${kernelWgslTransformUv('u_mat', 'transform_mat_uv')}
${fsBlock}
`;
}

/** Uniform-buffer 3D PBR shader requiring zero storage buffers (runs identically on WebGL2 WASM & GLES 3.2 without vertex SSBOs). */
function uniformPbrShader(skinned: boolean): string {
  const skinBinding = skinned
    ? `
@group(0) @binding(11) var t_bones: texture_2d<f32>;

fn fb_load_bone(idx: u32) -> mat4x4<f32> {
  let tx = i32((idx & 63u) * 4u);
  let ty = i32(idx >> 6u);
  return mat4x4<f32>(
    textureLoad(t_bones, vec2<i32>(tx, ty), 0),
    textureLoad(t_bones, vec2<i32>(tx + 1, ty), 0),
    textureLoad(t_bones, vec2<i32>(tx + 2, ty), 0),
    textureLoad(t_bones, vec2<i32>(tx + 3, ty), 0),
  );
}`
    : '';
  const skinInputs = skinned
    ? `
  @location(4) joints: vec4<f32>,
  @location(5) weights: vec4<f32>,`
    : '';
  const skinTransform = skinned
    ? `  var model_mat = u_draw.world;
  let slot_raw = u32(max(u_draw.uv_xform1.z, 0.0) + 0.5);
  if (slot_raw > 0u) {
    let wsum = weights.x + weights.y + weights.z + weights.w;
    if (wsum > 1e-5) {
      let base_j = slot_raw - 1u;
      let blended =
        fb_load_bone(base_j + u32(max(joints.x, 0.0) + 0.5)) * weights.x +
        fb_load_bone(base_j + u32(max(joints.y, 0.0) + 0.5)) * weights.y +
        fb_load_bone(base_j + u32(max(joints.z, 0.0) + 0.5)) * weights.z +
        fb_load_bone(base_j + u32(max(joints.w, 0.0) + 0.5)) * weights.w;
      if (u_draw.uv_xform1.w > 0.5) {
        model_mat = u_draw.world * blended;
      } else {
        model_mat = blended;
      }
    }
  }`
    : `  let model_mat = u_draw.world;`;
  return /* wgsl */ `
const PI: f32 = 3.14159265359;
struct DrawUniform {
  world: mat4x4<f32>,
  albedo: vec4<f32>,
  emissive_occ: vec4<f32>,
  pbr_params: vec4<f32>,
  normal_extra: vec4<f32>,
  uv_xform0: vec4<f32>,
  uv_xform1: vec4<f32>,
  light_meta: vec4<u32>,
};
struct FallbackLight {
  position_range: vec4<f32>,
  direction_intensity: vec4<f32>,
  color_outer_cos: vec4<f32>,
  meta_inner_decay: vec4<f32>,
};
struct FallbackSceneUniform {
  view_proj: mat4x4<f32>,
  camera_pos_exposure: vec4<f32>,
  sky_color_intensity: vec4<f32>,
  ground_color_light_count: vec4<f32>,
  fog_params0: vec4<f32>,
  fog_params1: vec4<f32>,
  fog_params2: vec4<f32>,
  clip_plane: vec4<f32>,
  shadow_vp: mat4x4<f32>,
  // x = texelX, y = texelY, z = depthBias, w = normalBias
  shadow_meta: vec4<f32>,
  // x = hasShadow (0|1), y = shadowIntensity, z = filterProfile, w = hasContactMask (0|1)
  shadow_params: vec4<f32>,
  lights: array<FallbackLight, 32>,
  light_channels: array<vec4<u32>, 32>,
};
@group(0) @binding(0) var<uniform> u_draw: DrawUniform;
@group(0) @binding(1) var t_albedo: texture_2d<f32>;
@group(0) @binding(2) var s_albedo: sampler;
@group(0) @binding(3) var<uniform> u_scene: FallbackSceneUniform;
@group(0) @binding(4) var t_normal: texture_2d<f32>;
@group(0) @binding(5) var t_metallic_roughness: texture_2d<f32>;
@group(0) @binding(6) var t_emissive: texture_2d<f32>;
@group(0) @binding(7) var t_occlusion: texture_2d<f32>;
@group(0) @binding(8) var t_shadow: texture_depth_2d;
@group(0) @binding(9) var s_shadow: sampler_comparison;
@group(0) @binding(10) var t_contact_mask: texture_2d<f32>;${skinBinding}

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) world_n: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) world_t: vec4<f32>,
  @location(4) v_color: vec3<f32>,
};

@vertex
fn vs_main(
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) tangent: vec4<f32>,${skinInputs}
) -> VsOut {
${skinTransform}
  let wp = model_mat * vec4<f32>(pos, 1.0);
  var o: VsOut;
  o.pos = u_scene.view_proj * wp;
  o.world_pos = wp.xyz;
  let c0 = model_mat[0].xyz;
  let c1 = model_mat[1].xyz;
  let c2 = model_mat[2].xyz;
  let det_sign = select(1.0, -1.0, dot(c0, cross(c1, c2)) < 0.0);
  let wn = (cross(c1, c2) * normal.x + cross(c2, c0) * normal.y + cross(c0, c1) * normal.z) * det_sign;
  let n_len = length(wn);
  o.world_n = select(vec3<f32>(0.0, 0.0, 0.0), wn / n_len, n_len > 1e-6);
  o.uv = uv;
  let has_vcolor = tangent.w > 1.5;
  o.v_color = select(vec3<f32>(1.0, 1.0, 1.0), tangent.xyz, has_vcolor);
  let has_tangent = !has_vcolor && abs(tangent.w) > 0.5;
  if (has_tangent) {
    let wt = (model_mat * vec4<f32>(tangent.xyz, 0.0)).xyz;
    let t_len = length(wt);
    let t_norm = select(vec3<f32>(1.0, 0.0, 0.0), wt / t_len, t_len > 1e-6);
    o.world_t = vec4<f32>(t_norm, tangent.w * det_sign);
  } else {
    o.world_t = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  return o;
}

${kernelWgslTransformUv('u_draw', 'fb_transform_uv')}

${KERNEL_WGSL_PERTURB_NORMAL_ARB}

${KERNEL_WGSL_HDR_GUARD}

${kernelWgslApplyFog('u_scene', 'fb_apply_fog')}

${KERNEL_WGSL_IBL_ENERGY_COMP}

${KERNEL_WGSL_PBR_BRDF}

fn fb_calc_receiver_plane_gradient(n: vec3<f32>) -> vec2<f32> {
  let m = u_scene.shadow_vp;
  let r0 = vec3<f32>(m[0].x, m[1].x, m[2].x);
  let r1 = vec3<f32>(m[0].y, m[1].y, m[2].y);
  let r2 = vec3<f32>(m[0].z, m[1].z, m[2].z);
  let c0 = cross(r1, r2);
  let c1 = cross(r2, r0);
  let c2 = cross(r0, r1);
  let nx = dot(c0, n);
  let ny = dot(c1, n);
  let nz = dot(c2, n);
  let num = vec2<f32>(-2.0 * nx, 2.0 * ny);
  let denom = max(abs(nz), length(vec3<f32>(num, nz)) * 0.0872665);
  if (!(denom > 1e-6)) {
    return vec2<f32>(0.0);
  }
  return num * select(-1.0, 1.0, nz >= 0.0) / denom;
}

fn fb_sample_dir_shadow(world_pos: vec3<f32>, geom_n: vec3<f32>) -> f32 {
  let normal_bias = u_scene.shadow_meta.w;
  let sh_clip = u_scene.shadow_vp * vec4<f32>(world_pos + geom_n * normal_bias, 1.0);
  let sh_ndc = sh_clip.xyz / max(sh_clip.w, 1e-5);
  let uv = vec2<f32>(sh_ndc.x * 0.5 + 0.5, 0.5 - sh_ndc.y * 0.5);
  let in_bounds = uv.x >= 0.002 && uv.x <= 0.998 && uv.y >= 0.002 && uv.y <= 0.998 && sh_ndc.z >= 0.0 && sh_ndc.z <= 1.0;
  let texel = u_scene.shadow_meta.xy;
  let suv = clamp(uv, texel, vec2<f32>(1.0) - texel);
  let filter_flags = u32(max(u_scene.shadow_params.z, 0.0) + 0.5);
  let filter_profile = filter_flags & 0xfu;
  let use_plane_grad = (filter_flags & 16u) == 0u;
  let grad = select(vec2<f32>(0.0), fb_calc_receiver_plane_gradient(geom_n), use_plane_grad);
  let m_sh = u_scene.shadow_vp;
  let r2_sh = vec3<f32>(m_sh[0].z, m_sh[1].z, m_sh[2].z);
  let sz_sh = length(r2_sh);
  let abs_nz_sh = abs(dot(r2_sh, geom_n)) / max(sz_sh, 1e-6);
  let slope_sep = 2.0 * max(abs(grad.x) * texel.x, abs(grad.y) * texel.y);
  let normal_sep = select(
    0.0,
    normal_bias * sz_sh / max(abs_nz_sh, 1e-4),
    abs_nz_sh > 1e-4 && normal_bias > 0.0,
  );
  let receiver_slope_bias = select(0.0, max(slope_sep - normal_sep, 0.0), use_plane_grad);
  let ref_d = clamp(sh_ndc.z - u_scene.shadow_meta.z - receiver_slope_bias, 0.0, 1.0);
  var lit = textureSampleCompareLevel(t_shadow, s_shadow, suv, ref_d);
  if (filter_profile != 1u) {
    let ox = vec2<f32>(texel.x, 0.0);
    let oy = vec2<f32>(0.0, texel.y);
    let u1 = clamp(suv + ox, texel, vec2<f32>(1.0) - texel);
    let u2 = clamp(suv - ox, texel, vec2<f32>(1.0) - texel);
    let u3 = clamp(suv + oy, texel, vec2<f32>(1.0) - texel);
    let u4 = clamp(suv - oy, texel, vec2<f32>(1.0) - texel);
    lit = (lit +
      textureSampleCompareLevel(t_shadow, s_shadow, u1, clamp(ref_d + min(0.0, dot(grad, u1 - suv)), 0.0, 1.0)) +
      textureSampleCompareLevel(t_shadow, s_shadow, u2, clamp(ref_d + min(0.0, dot(grad, u2 - suv)), 0.0, 1.0)) +
      textureSampleCompareLevel(t_shadow, s_shadow, u3, clamp(ref_d + min(0.0, dot(grad, u3 - suv)), 0.0, 1.0)) +
      textureSampleCompareLevel(t_shadow, s_shadow, u4, clamp(ref_d + min(0.0, dot(grad, u4 - suv)), 0.0, 1.0))) * 0.2;
  }
  return select(1.0, lit, in_bounds);
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
  let mat_uv = fb_transform_uv(in.uv);
  let dpos_dx = dpdx(in.world_pos);
  let dpos_dy = dpdy(in.world_pos);
  let duv_dx = dpdx(mat_uv);
  let duv_dy = dpdy(mat_uv);
  if (dot(u_scene.clip_plane.xyz, u_scene.clip_plane.xyz) > 0.0 &&
      dot(in.world_pos, u_scene.clip_plane.xyz) + u_scene.clip_plane.w < 0.0) {
    discard;
  }
  let mat_flags = u32(max(u_draw.pbr_params.w, 0.0) + 0.5);
  let sample_uv = select(mat_uv, vec2<f32>(mat_uv.x, 1.0 - mat_uv.y), (mat_flags & 16u) != 0u);
  let tex = textureSample(t_albedo, s_albedo, sample_uv);
  let n_sample_raw = textureSample(t_normal, s_albedo, mat_uv).xyz;
  let mr_tex = textureSample(t_metallic_roughness, s_albedo, mat_uv);
  let emissive_tex = textureSample(t_emissive, s_albedo, mat_uv).rgb;
  let occ_tex = textureSample(t_occlusion, s_albedo, mat_uv).r;
  let v_col = select(vec3<f32>(1.0, 1.0, 1.0), in.v_color, (mat_flags & 32u) != 0u);
  let base = tex.rgb * u_draw.albedo.rgb * v_col;
  let alpha = clamp(tex.a * u_draw.albedo.a, 0.0, 1.0);
  if ((mat_flags & 2u) != 0u && alpha < u_draw.pbr_params.z) {
    discard;
  }
  let is_additive = (mat_flags & 8192u) != 0u;
  let skip_fog = (mat_flags & 64u) != 0u;
  if ((mat_flags & 8u) != 0u) {
    let unlit_raw = base * u_scene.camera_pos_exposure.w;
    let unlit_hdr = select(fb_apply_fog(unlit_raw, in.world_pos, is_additive), unlit_raw, skip_fog);
    return vec4<f32>(kernel_sanitize_hdr(unlit_hdr), alpha);
  }

  let use_flat = (mat_flags & 128u) != 0u || dot(in.world_n, in.world_n) < 1e-6;
  let flat_cross = cross(dpos_dy, dpos_dx);
  let flat_len = length(flat_cross);
  let flat_n = select(vec3<f32>(0.0, 1.0, 0.0), flat_cross / flat_len, flat_len > 1e-8);
  let in_n_len2 = dot(in.world_n, in.world_n);
  let safe_in_n = in.world_n * inverseSqrt(max(in_n_len2, 1e-12));
  let raw_n = select(safe_in_n, flat_n, use_flat);
  let eff_front = is_front != ((mat_flags & 4096u) != 0u);
  let geom_n = select(select(-raw_n, raw_n, eff_front), raw_n, use_flat);
  var n = geom_n;
  if ((mat_flags & 4u) != 0u) {
    n = decode_tangent_normal(n_sample_raw, u_draw.normal_extra.xy, geom_n, in.world_t, dpos_dx, dpos_dy, duv_dx, duv_dy);
  }

  let roughness = clamp(u_draw.pbr_params.x * mr_tex.g, 0.045, 1.0);
  let metallic = clamp(u_draw.pbr_params.y * mr_tex.b, 0.0, 1.0);
  let ao = mix(1.0, occ_tex, clamp(u_draw.emissive_occ.w, 0.0, 1.0));
  let emissive = u_draw.emissive_occ.rgb * emissive_tex;

  let v_raw = u_scene.camera_pos_exposure.xyz - in.world_pos;
  let v_len = length(v_raw);
  let v_persp = select(vec3<f32>(0.0, 0.0, 1.0), v_raw / v_len, v_len > 1e-5);
  let vp_row3 = vec3<f32>(u_scene.view_proj[0].w, u_scene.view_proj[1].w, u_scene.view_proj[2].w);
  let is_ortho = dot(vp_row3, vp_row3) < 1e-8;
  let ortho_raw = -vec3<f32>(u_scene.view_proj[0].z, u_scene.view_proj[1].z, u_scene.view_proj[2].z);
  let ortho_len = length(ortho_raw);
  let v_ortho = select(v_persp, ortho_raw / ortho_len, ortho_len > 1e-8);
  let v = select(v_persp, v_ortho, is_ortho);
  let ndotv = max(dot(n, v), 1e-4);
  let f0 = mix(vec3<f32>(0.04), base, metallic);

  let recv_shadow = u_draw.normal_extra.w > 0.5;
  let fb_dir_shadow = select(
    1.0,
    fb_sample_dir_shadow(in.world_pos, geom_n),
    recv_shadow && u_scene.shadow_params.x > 0.5,
  );
  let is_transparent = (mat_flags & 1u) != 0u;
  var fb_contact_vis = 1.0;
  if (recv_shadow && !is_transparent && u_scene.shadow_params.w > 0.5) {
    let cm_dims = vec2<i32>(textureDimensions(t_contact_mask, 0));
    let cm_px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), cm_dims - vec2<i32>(1));
    fb_contact_vis = textureLoad(t_contact_mask, cm_px, 0).r;
  }

  var direct = vec3<f32>(0.0);
  var primary_dir_done = false;
  let light_count = min(u32(max(u_scene.ground_color_light_count.w, 0.0) + 0.5), 32u);
  for (var li = 0u; li < light_count; li = li + 1u) {
    if ((u_scene.light_channels[li].x & u_draw.light_meta.x) == 0u) {
      continue;
    }
    let lt = u_scene.lights[li];
    let kind = u32(max(lt.meta_inner_decay.x, 0.0) + 0.5);
    var l_dir = vec3<f32>(0.0, 1.0, 0.0);
    var atten = 1.0;
    if (kind == 0u) {
      let ld_len = length(lt.direction_intensity.xyz);
      l_dir = select(vec3<f32>(0.0, 1.0, 0.0), -lt.direction_intensity.xyz / ld_len, ld_len > 1e-5);
      if (!primary_dir_done) {
        primary_dir_done = true;
        if (u_scene.shadow_params.x > 0.5 && recv_shadow) {
          atten = atten * mix(1.0, fb_dir_shadow, clamp(u_scene.shadow_params.y, 0.0, 1.0));
        }
        atten = atten * fb_contact_vis;
      }
    } else {
      let to_l = lt.position_range.xyz - in.world_pos;
      let dist_sq = max(dot(to_l, to_l), 0.0025);
      let dist = sqrt(dist_sq);
      l_dir = to_l / dist;
      let decay = lt.meta_inner_decay.z;
      if (decay <= 0.0) {
        atten = 1.0;
      } else if (abs(decay - 2.0) < 0.001) {
        atten = 1.0 / dist_sq;
      } else {
        atten = 1.0 / pow(max(dist, 0.05), decay);
      }
      let rng = lt.position_range.w;
      if (rng > 0.0 && rng < 1e8) {
        let ratio = dist / rng;
        let win = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
        atten = atten * win * win;
      }
      if (kind == 2u) {
        let sd_len = length(lt.direction_intensity.xyz);
        let spot_dir = select(vec3<f32>(0.0, -1.0, 0.0), lt.direction_intensity.xyz / sd_len, sd_len > 1e-5);
        let cos_a = dot(-l_dir, spot_dir);
        let outer_c = lt.color_outer_cos.w;
        let inner_c = max(lt.meta_inner_decay.y, outer_c + 0.001);
        atten = atten * smoothstep(outer_c, inner_c, cos_a);
      }
    }
    let radiance = lt.color_outer_cos.rgb * lt.direction_intensity.w * atten;
    direct = direct + eval_pbr_brdf(n, v, l_dir, base, f0, roughness, metallic, ndotv) * radiance;
  }

  let hemi = mix(u_scene.ground_color_light_count.rgb, u_scene.sky_color_intensity.rgb, n.y * 0.5 + 0.5);
  let r2 = roughness * roughness;
  let off_smooth = clamp(1.0 - r2, 0.0, 1.0);
  let off_lerp = off_smooth * (sqrt(off_smooth) + r2);
  let r_dir = normalize(mix(n, reflect(-v, n), off_lerp));
  let hemi_refl = mix(u_scene.ground_color_light_count.rgb, u_scene.sky_color_intensity.rgb, r_dir.y * 0.5 + 0.5);
  let sky_i = u_scene.sky_color_intensity.w;
  let ambient = eval_ibl_multiscatter(base, vec3<f32>(0.04), 1.0, roughness, metallic, ndotv, ao, hemi_refl * sky_i, hemi * sky_i, 1.0);

  let lit_raw = (ambient + direct + emissive) * u_scene.camera_pos_exposure.w;
  let hdr = select(fb_apply_fog(lit_raw, in.world_pos, is_additive), lit_raw, skip_fog);
  return vec4<f32>(kernel_sanitize_hdr(hdr), alpha);
}
`;
}

export const WGSL_KERNEL_UNIFORM_PBR = uniformPbrShader(false);
export const WGSL_KERNEL_UNIFORM_PBR_SKINNED = uniformPbrShader(true);

export const WGSL_KERNEL_BLOOM_EXTRACT_H = /* wgsl */ `
struct BloomUniform {
  params: vec4<f32>,
};
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;
@group(0) @binding(2) var<uniform> u_bloom: BloomUniform;
${KERNEL_FULLSCREEN_TRIANGLE}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let texel = max(textureSampleLevel(t_src, s_src, in.uv, 0.0).rgb, vec3<f32>(0.0));
  let thresh = u_bloom.params.x;
  if (thresh < 0.0) { return vec4<f32>(texel, 1.0); }
  let lum = min(dot(texel, vec3<f32>(0.2126, 0.7152, 0.0722)), 65504.0);
  let sw = u_bloom.params.w;
  var alpha = select(0.0, 1.0, lum > thresh);
  if (sw > 0.0) {
    alpha = smoothstep(thresh, thresh + sw, lum);
  }
  return vec4<f32>(texel * alpha, 1.0);
}
`;

export const WGSL_KERNEL_BLOOM_BLUR_V = /* wgsl */ `
struct BloomBlurUniform {
  // xy = direction * invSize, z = centerWeight, w = pairCount (<= 12)
  step_meta: vec4<f32>,
  // each vec4 packs (offsetA, weightA, offsetB, weightB)
  pairs: array<vec4<f32>, 6>,
};
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;
@group(0) @binding(2) var<uniform> u_blur: BloomBlurUniform;
${KERNEL_FULLSCREEN_TRIANGLE}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let step = u_blur.step_meta.xy;
  let pair_count = u32(u_blur.step_meta.w + 0.5);
  var acc = textureSampleLevel(t_src, s_src, in.uv, 0.0).rgb * u_blur.step_meta.z;
  for (var i: u32 = 0u; i < 6u; i = i + 1u) {
    let idx = i * 2u;
    if (idx >= pair_count) { break; }
    let p = u_blur.pairs[i];
    let d0 = step * p.x;
    acc = acc + (textureSampleLevel(t_src, s_src, in.uv + d0, 0.0).rgb + textureSampleLevel(t_src, s_src, in.uv - d0, 0.0).rgb) * p.y;
    if (idx + 1u < pair_count) {
      let d1 = step * p.z;
      acc = acc + (textureSampleLevel(t_src, s_src, in.uv + d1, 0.0).rgb + textureSampleLevel(t_src, s_src, in.uv - d1, 0.0).rgb) * p.w;
    }
  }
  return vec4<f32>(acc, 1.0);
}
`;

export const WGSL_KERNEL_BLOOM_COMPOSITE = /* wgsl */ `
struct BloomUniform {
  // x = threshold, y = normalized intensity, z = radius, w = smoothWidth
  params: vec4<f32>,
};
@group(0) @binding(0) var t_mip0: texture_2d<f32>;
@group(0) @binding(1) var t_mip1: texture_2d<f32>;
@group(0) @binding(2) var t_mip2: texture_2d<f32>;
@group(0) @binding(3) var t_mip3: texture_2d<f32>;
@group(0) @binding(4) var t_mip4: texture_2d<f32>;
@group(0) @binding(5) var s_bloom: sampler;
@group(0) @binding(6) var<uniform> u_bloom: BloomUniform;
${KERNEL_FULLSCREEN_TRIANGLE}
fn lerp_bloom_factor(factor: f32, radius: f32) -> f32 {
  return mix(factor, 1.2 - factor, radius);
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let strength = u_bloom.params.y;
  let r = u_bloom.params.z;
  let sum =
    lerp_bloom_factor(1.0, r) * textureSampleLevel(t_mip0, s_bloom, in.uv, 0.0).rgb +
    lerp_bloom_factor(0.8, r) * textureSampleLevel(t_mip1, s_bloom, in.uv, 0.0).rgb +
    lerp_bloom_factor(0.6, r) * textureSampleLevel(t_mip2, s_bloom, in.uv, 0.0).rgb +
    lerp_bloom_factor(0.4, r) * textureSampleLevel(t_mip3, s_bloom, in.uv, 0.0).rgb +
    lerp_bloom_factor(0.2, r) * textureSampleLevel(t_mip4, s_bloom, in.uv, 0.0).rgb;
  // The five lerp_bloom_factor weights sum identically to 3.0 for all r; normalize to 1.0.
  return vec4<f32>(sum * (strength * (1.0 / 3.0)), 1.0);
}
`;
export function kernelBloomExtractComputeShader(useF16 = false): string {
  const enableHeader = useF16 ? 'enable f16;\n' : '';
  const body = useF16
    ? `  let texel = vec3<f16>(clamp(textureSampleLevel(t_src, s_src, uv, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0)));
  let thresh = f16(clamp(u_bloom.params.x, -65504.0, 65504.0));
  if (thresh < 0.0h) {
    textureStore(t_dst, vec2<i32>(gid.xy), vec4<f32>(vec3<f32>(texel), 1.0));
    return;
  }
  let lum = dot(texel, vec3<f16>(0.2126h, 0.7152h, 0.0722h));
  let sw = f16(clamp(u_bloom.params.w, 0.0, 65504.0));
  var alpha = select(0.0h, 1.0h, lum > thresh);
  if (sw > 0.0h) {
    alpha = smoothstep(thresh, thresh + sw, lum);
  }
  textureStore(t_dst, vec2<i32>(gid.xy), vec4<f32>(vec3<f32>(texel * alpha), 1.0));`
    : `  let texel = max(textureSampleLevel(t_src, s_src, uv, 0.0).rgb, vec3<f32>(0.0));
  let thresh = u_bloom.params.x;
  if (thresh < 0.0) {
    textureStore(t_dst, vec2<i32>(gid.xy), vec4<f32>(texel, 1.0));
    return;
  }
  let lum = min(dot(texel, vec3<f32>(0.2126, 0.7152, 0.0722)), 65504.0);
  let sw = u_bloom.params.w;
  var alpha = select(0.0, 1.0, lum > thresh);
  if (sw > 0.0) {
    alpha = smoothstep(thresh, thresh + sw, lum);
  }
  textureStore(t_dst, vec2<i32>(gid.xy), vec4<f32>(texel * alpha, 1.0));`;
  return /* wgsl */ `${enableHeader}
struct BloomUniform {
  params: vec4<f32>,
};
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;
@group(0) @binding(2) var<uniform> u_bloom: BloomUniform;
@group(0) @binding(3) var t_dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(t_dst);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
${body}
}
`;
}

function buildUnrolledBloomBlurBody(pairCount: number, uvExpr: string, useF16: boolean): string {
  const clampedPairs = Math.max(1, Math.min(12, pairCount | 0));
  const lines: string[] = [];
  if (useF16) {
    lines.push(
      `  var acc = vec3<f16>(clamp(textureSampleLevel(t_src, s_src, ${uvExpr}, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0))) * f16(u_blur.step_meta.z);`,
    );
    for (let idx = 0; idx < clampedPairs; idx++) {
      const vecIdx = idx >> 1;
      const isSecond = (idx & 1) === 1;
      const offComp = isSecond ? 'z' : 'x';
      const wComp = isSecond ? 'w' : 'y';
      lines.push(
        `  { let d = step * u_blur.pairs[${vecIdx}].${offComp}; acc = acc + (vec3<f16>(clamp(textureSampleLevel(t_src, s_src, ${uvExpr} + d, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0))) + vec3<f16>(clamp(textureSampleLevel(t_src, s_src, ${uvExpr} - d, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0)))) * f16(u_blur.pairs[${vecIdx}].${wComp}); }`,
      );
    }
  } else {
    lines.push(
      `  var acc = textureSampleLevel(t_src, s_src, ${uvExpr}, 0.0).rgb * u_blur.step_meta.z;`,
    );
    for (let idx = 0; idx < clampedPairs; idx++) {
      const vecIdx = idx >> 1;
      const isSecond = (idx & 1) === 1;
      const offComp = isSecond ? 'z' : 'x';
      const wComp = isSecond ? 'w' : 'y';
      lines.push(
        `  { let d = step * u_blur.pairs[${vecIdx}].${offComp}; acc = acc + (textureSampleLevel(t_src, s_src, ${uvExpr} + d, 0.0).rgb + textureSampleLevel(t_src, s_src, ${uvExpr} - d, 0.0).rgb) * u_blur.pairs[${vecIdx}].${wComp}; }`,
      );
    }
  }
  return lines.join('\n');
}

export function kernelBloomBlurRasterShader(pairCount: number, useF16 = false): string {
  const enableHeader = useF16 ? 'enable f16;\n' : '';
  return /* wgsl */ `${enableHeader}
struct BloomBlurUniform {
  step_meta: vec4<f32>,
  pairs: array<vec4<f32>, 6>,
};
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;
@group(0) @binding(2) var<uniform> u_blur: BloomBlurUniform;
${KERNEL_FULLSCREEN_TRIANGLE}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let step = u_blur.step_meta.xy;
${buildUnrolledBloomBlurBody(pairCount, 'in.uv', useF16)}
  return vec4<f32>(${useF16 ? 'vec3<f32>(acc)' : 'acc'}, 1.0);
}
`;
}

export function kernelBloomBlurComputeShader(pairCount: number, useF16 = false): string {
  const enableHeader = useF16 ? 'enable f16;\n' : '';
  return /* wgsl */ `${enableHeader}
struct BloomBlurUniform {
  step_meta: vec4<f32>,
  pairs: array<vec4<f32>, 6>,
};
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;
@group(0) @binding(2) var<uniform> u_blur: BloomBlurUniform;
@group(0) @binding(3) var t_dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(t_dst);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
  let step = u_blur.step_meta.xy;
${buildUnrolledBloomBlurBody(pairCount, 'uv', useF16)}
  textureStore(t_dst, vec2<i32>(gid.xy), vec4<f32>(${useF16 ? 'vec3<f32>(acc)' : 'acc'}, 1.0));
}
`;
}

export interface KernelTonemapShaderSpec {
  readonly mode?: KernelTonemapMode | 'all' | undefined;
  readonly hasBarrel?: boolean | undefined;
  readonly hasVignette?: boolean | undefined;
  readonly hasGrade?: boolean | undefined;
  readonly hasGrain?: boolean | undefined;
  readonly outputP3?: boolean | undefined;
  readonly withColorLut?: boolean | undefined;
  readonly foldedBloom?: boolean | undefined;
  readonly useF16?: boolean | undefined;
  readonly linearLdr?: boolean | undefined;
}

const TM_ACES_WGSL = /* wgsl */ `fn rrt_and_odt_fit(v: vec3<f32>) -> vec3<f32> {
  let a = v * (v + 0.0245786) - 0.000090537;
  let b = v * (0.983729 * v + 0.4329510) + 0.238081;
  return a / b;
}
fn tm_aces(x: vec3<f32>) -> vec3<f32> {
  const aces_in = mat3x3<f32>(
    vec3<f32>(0.59719, 0.07600, 0.02840),
    vec3<f32>(0.35458, 0.90834, 0.13383),
    vec3<f32>(0.04823, 0.01566, 0.83777),
  );
  const aces_out = mat3x3<f32>(
    vec3<f32>( 1.60475, -0.10208, -0.00327),
    vec3<f32>(-0.53108,  1.10813, -0.07276),
    vec3<f32>(-0.07367, -0.00605,  1.07602),
  );
  let c = aces_out * rrt_and_odt_fit(aces_in * (x * (1.0 / 0.6)));
  return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}`;

const TM_AGX_WGSL = /* wgsl */ `fn tm_agx(x: vec3<f32>) -> vec3<f32> {
  // Pre-multiplied agx_inset * linear_srgb_to_rec2020 (Khronos / Blender 4.0 / Three.js r187 AgX).
  const agx_srgb_to_inset = mat3x3<f32>(
    vec3<f32>(0.5448120801, 0.1404193454, 0.0888171375),
    vec3<f32>(0.3737974436, 0.7541077834, 0.1788597554),
    vec3<f32>(0.0813809642, 0.1053967471, 0.7323154272),
  );
  const linear_rec2020_to_srgb = mat3x3<f32>(
    vec3<f32>( 1.6605, -0.1246, -0.0182),
    vec3<f32>(-0.5876,  1.1329, -0.1006),
    vec3<f32>(-0.0728, -0.0083,  1.1187),
  );
  const agx_outset = mat3x3<f32>(
    vec3<f32>( 1.1271005818144368,  -0.1413297634984383,  -0.14132976349843826),
    vec3<f32>(-0.11060664309660323,  1.157823702216272,   -0.11060664309660294),
    vec3<f32>(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405),
  );
  var v = max(agx_srgb_to_inset * x, vec3<f32>(1e-10));
  v = clamp((log2(v) + 12.47393) * (1.0 / (4.026069 + 12.47393)), vec3<f32>(0.0), vec3<f32>(1.0));
  let v2 = v * v;
  let v4 = v2 * v2;
  let poly = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  let outset = pow(max(agx_outset * poly, vec3<f32>(0.0)), vec3<f32>(2.2));
  return clamp(linear_rec2020_to_srgb * outset, vec3<f32>(0.0), vec3<f32>(1.0));
}`;

const TM_REINHARD_WGSL = /* wgsl */ `fn tm_reinhard(x: vec3<f32>) -> vec3<f32> {
  return x / (vec3<f32>(1.0) + x);
}`;

const TM_REINHARD_EXT_WGSL = /* wgsl */ `fn tm_reinhard_extended(x: vec3<f32>) -> vec3<f32> {
  let luma = dot(x, vec3<f32>(0.2126, 0.7152, 0.0722));
  let wp2 = select(16.0, u_out.shadow_tint.w, u_out.shadow_tint.w > 1e-5);
  let luma_prime = (luma * (1.0 + luma / wp2)) / (1.0 + luma);
  let scale = luma_prime / max(luma, 1e-5);
  return clamp(x * scale, vec3<f32>(0.0), vec3<f32>(1.0));
}`;

const TM_NEUTRAL_WGSL = /* wgsl */ `fn tm_neutral(x: vec3<f32>) -> vec3<f32> {
  let start_c = 0.76;
  let x_min = min(x.r, min(x.g, x.b));
  let offset = select(0.04, x_min - 6.25 * x_min * x_min, x_min < 0.08);
  let adjusted = x - vec3<f32>(offset);
  let peak = max(adjusted.r, max(adjusted.g, adjusted.b));
  if (peak < start_c) { return max(adjusted, vec3<f32>(0.0)); }
  let d = 0.24;
  let new_peak = 1.0 - (d * d) / (peak + d - start_c);
  var c = adjusted * (new_peak / max(peak, 1e-5));
  let g = 1.0 - 1.0 / (0.15 * (peak - new_peak) + 1.0);
  return mix(c, vec3<f32>(new_peak), g);
}`;

const TM_CINEON_WGSL = /* wgsl */ `fn tm_cineon(x: vec3<f32>) -> vec3<f32> {
  let t = max(vec3<f32>(0.0), x - vec3<f32>(0.004));
  let c = (t * (6.2 * t + vec3<f32>(0.5))) / (t * (6.2 * t + vec3<f32>(1.7)) + vec3<f32>(0.06));
  return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}`;

const TM_UE_FILMIC_WGSL = /* wgsl */ `const UE_FILM_SLOPE: f32 = 0.88;
const UE_FILM_BLACK_CLIP: f32 = 0.0;
const UE_FILM_WHITE_CLIP: f32 = 0.04;
const UE_BLUE_CORRECTION: f32 = 0.6;
const UE_EXPAND_GAMUT: f32 = 1.0;
const UE_AP1_RGB2Y: vec3<f32> = vec3<f32>(0.2722287168, 0.6740817658, 0.0536895174);
const UE_TOE_SCALE: f32 = 0.45;
const UE_SHOULDER_SCALE: f32 = 0.78;
const UE_TOE_MATCH: f32 = -0.390277232100509;
const UE_STRAIGHT_MATCH: f32 = 0.9016408684641454;
const UE_SHOULDER_MATCH: f32 = -0.6061863230095998;
const UE_TOE_K: f32 = -3.9111111111111114;
const UE_SHOULDER_K: f32 = 2.2564102564102564;
const UE_INV_MATCH_SPAN: f32 = 1.0 / (UE_TOE_MATCH - UE_SHOULDER_MATCH);
fn ue_mul3(r0: vec3<f32>, r1: vec3<f32>, r2: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(dot(r0, c), dot(r1, c), dot(r2, c));
}
fn ue_ap1_from_srgb(c: vec3<f32>) -> vec3<f32> {
  return ue_mul3(
    vec3<f32>(0.6130974024, 0.3395231461, 0.0473794514),
    vec3<f32>(0.0701937225, 0.9163538791, 0.0134523986),
    vec3<f32>(0.0206155929, 0.1095697729, 0.8698146341),
    c,
  );
}
fn ue_srgb_from_ap1(c: vec3<f32>) -> vec3<f32> {
  return ue_mul3(
    vec3<f32>(1.7050509926, -0.6217921205, -0.0832588722),
    vec3<f32>(-0.1302564175, 1.1408047365, -0.0105483190),
    vec3<f32>(-0.0240033568, -0.1289689761, 1.1529723328),
    c,
  );
}
fn ue_ap0_from_ap1(c: vec3<f32>) -> vec3<f32> {
  return ue_mul3(
    vec3<f32>(0.6954522414, 0.1406786965, 0.1638690622),
    vec3<f32>(0.0447945634, 0.8596711185, 0.0955343182),
    vec3<f32>(-0.0055258826, 0.0040252103, 1.0015006723),
    c,
  );
}
fn ue_ap1_from_ap0(c: vec3<f32>) -> vec3<f32> {
  return ue_mul3(
    vec3<f32>(1.4514393161, -0.2365107469, -0.2149285693),
    vec3<f32>(-0.0765537734, 1.1762296998, -0.0996759264),
    vec3<f32>(0.0083161484, -0.0060324498, 0.9977163014),
    c,
  );
}
fn ue_expand_gamut(ap1: vec3<f32>) -> vec3<f32> {
  let luma = dot(ap1, UE_AP1_RGB2Y);
  let chroma = select(vec3<f32>(1.0), ap1 / luma, luma > 0.0);
  let chroma_dist_sq = dot(chroma - vec3<f32>(1.0), chroma - vec3<f32>(1.0));
  let amount = (1.0 - exp2(-4.0 * chroma_dist_sq)) * (1.0 - exp2(-4.0 * UE_EXPAND_GAMUT * luma * luma));
  let expanded = ue_mul3(
    vec3<f32>(1.3704123718, -0.3292921877, -0.0636831194),
    vec3<f32>(-0.0834334917, 1.0970927480, -0.0108613795),
    vec3<f32>(-0.0257933209, -0.0986257988, 1.2036949526),
    ap1,
  );
  return mix(ap1, expanded, amount);
}
fn ue_aces_sat(c: vec3<f32>) -> f32 {
  let lo = min(c.r, min(c.g, c.b));
  let hi = max(c.r, max(c.g, c.b));
  return (max(hi, 1e-10) - max(lo, 1e-10)) / max(hi, 1e-2);
}
fn ue_aces_yc(c: vec3<f32>) -> f32 {
  let chroma = sqrt(max(c.b * (c.b - c.g) + c.g * (c.g - c.r) + c.r * (c.r - c.b), 0.0));
  return (c.r + c.g + c.b + 1.75 * chroma) * (1.0 / 3.0);
}
fn ue_aces_sigmoid(x: f32) -> f32 {
  let t = max(1.0 - abs(0.5 * x), 0.0);
  return 0.5 * (1.0 + sign(x) * (1.0 - t * t));
}
fn ue_aces_glow_gain(yc: f32, gain: f32, mid: f32) -> f32 {
  if (yc <= (2.0 / 3.0) * mid) { return gain; }
  if (yc >= 2.0 * mid) { return 0.0; }
  return gain * (mid / yc - 0.5);
}
fn ue_aces_hue(c: vec3<f32>) -> f32 {
  if (c.r == c.g && c.g == c.b) { return 0.0; }
  let h = degrees(atan2(1.7320508076 * (c.g - c.b), 2.0 * c.r - c.g - c.b));
  return select(h, h + 360.0, h < 0.0);
}
fn ue_film_tone_map(color_ap1: vec3<f32>) -> vec3<f32> {
  var ap0 = ue_ap0_from_ap1(color_ap1);
  let sat = ue_aces_sat(ap0);
  let s = ue_aces_sigmoid((sat - 0.4) * 5.0);
  ap0 *= 1.0 + ue_aces_glow_gain(ue_aces_yc(ap0), 0.05 * s, 0.08);
  var centered_hue = ue_aces_hue(ap0);
  if (centered_hue > 180.0) { centered_hue -= 360.0; }
  let hw = smoothstep(0.0, 1.0, 1.0 - abs(centered_hue * (2.0 / 135.0)));
  ap0.r += hw * hw * sat * (0.03 - ap0.r) * 0.18;
  var working = max(ue_ap1_from_ap0(ap0), vec3<f32>(0.0));
  working = mix(vec3<f32>(dot(working, UE_AP1_RGB2Y)), working, 0.96);
  let log_col = log2(max(working, vec3<f32>(1e-10))) * 0.30102999566;
  let straight_col = UE_FILM_SLOPE * (log_col + vec3<f32>(UE_STRAIGHT_MATCH));
  let need_toe = log_col < vec3<f32>(UE_TOE_MATCH);
  let need_shoulder = log_col > vec3<f32>(UE_SHOULDER_MATCH);
  var toe_col = straight_col;
  if (any(need_toe)) {
    let raw_toe = vec3<f32>(-UE_FILM_BLACK_CLIP) + (2.0 * UE_TOE_SCALE) / (vec3<f32>(1.0) + exp(UE_TOE_K * (log_col - vec3<f32>(UE_TOE_MATCH))));
    toe_col = select(straight_col, raw_toe, need_toe);
  }
  var shoulder_col = straight_col;
  if (any(need_shoulder)) {
    let raw_sh = vec3<f32>(1.0 + UE_FILM_WHITE_CLIP) - (2.0 * UE_SHOULDER_SCALE) / (vec3<f32>(1.0) + exp(UE_SHOULDER_K * (log_col - vec3<f32>(UE_SHOULDER_MATCH))));
    shoulder_col = select(straight_col, raw_sh, need_shoulder);
  }
  var t = clamp((log_col - vec3<f32>(UE_SHOULDER_MATCH)) * UE_INV_MATCH_SPAN, vec3<f32>(0.0), vec3<f32>(1.0));
  t = (vec3<f32>(3.0) - 2.0 * t) * t * t;
  var tone = mix(toe_col, shoulder_col, t);
  tone = mix(vec3<f32>(dot(tone, UE_AP1_RGB2Y)), tone, 0.93);
  return max(tone, vec3<f32>(0.0));
}
fn tm_ue_filmic(color: vec3<f32>) -> vec3<f32> {
  var ap1 = ue_expand_gamut(ue_ap1_from_srgb(color));
  let blue = ue_mul3(
    vec3<f32>(0.9386393778, 0.0, 0.0613606221),
    vec3<f32>(0.0, 0.8307941330, 0.1692058671),
    vec3<f32>(0.0, 0.0, 1.0),
    ap1,
  );
  ap1 = mix(ap1, blue, UE_BLUE_CORRECTION);
  ap1 = ue_film_tone_map(ap1);
  let unblue = ue_mul3(
    vec3<f32>(1.0653748755, 0.0000014467, -0.0653710053),
    vec3<f32>(-0.0000003456, 1.2036635245, -0.2036677199),
    vec3<f32>(0.0000000198, 0.0000000212, 0.9999996001),
    ap1,
  );
  ap1 = mix(ap1, unblue, UE_BLUE_CORRECTION);
  return clamp(ue_srgb_from_ap1(ap1), vec3<f32>(0.0), vec3<f32>(1.0));
}`;

const TONEMAP_MODE_HELPERS: Readonly<Record<KernelTonemapMode, string>> = {
  aces: TM_ACES_WGSL,
  agx: TM_AGX_WGSL,
  reinhard: TM_REINHARD_WGSL,
  'reinhard-extended': TM_REINHARD_EXT_WGSL,
  neutral: TM_NEUTRAL_WGSL,
  cineon: TM_CINEON_WGSL,
  'ue-filmic': TM_UE_FILMIC_WGSL,
  none: '',
};

const TONEMAP_MODE_DISPATCH: Readonly<Record<KernelTonemapMode, string>> = {
  aces: '  var ldr = tm_aces(raw);',
  agx: '  var ldr = tm_agx(raw);',
  reinhard: '  var ldr = tm_reinhard(raw);',
  'reinhard-extended': '  var ldr = tm_reinhard_extended(raw);',
  neutral: '  var ldr = tm_neutral(raw);',
  cineon: '  var ldr = tm_cineon(raw);',
  'ue-filmic': '  var ldr = tm_ue_filmic(raw);',
  none: '  var ldr = wb_signed;',
};

function buildTonemapModeWgsl(mode: KernelTonemapMode | 'all'): {
  readonly helpers: string;
  readonly dispatch: string;
} {
  if (mode !== 'all') {
    return {
      helpers: TONEMAP_MODE_HELPERS[mode] ?? '',
      dispatch: TONEMAP_MODE_DISPATCH[mode] ?? '  var ldr = wb_signed;',
    };
  }
  return {
    helpers: [
      TM_ACES_WGSL,
      TM_AGX_WGSL,
      TM_REINHARD_WGSL,
      TM_REINHARD_EXT_WGSL,
      TM_NEUTRAL_WGSL,
      TM_CINEON_WGSL,
      TM_UE_FILMIC_WGSL,
    ].join('\n'),
    dispatch: `  let mode = u32(u_out.params.x + 0.5);
  var ldr = raw;
  if (mode == 0u) {
    ldr = tm_aces(raw);
  } else if (mode == 1u) {
    ldr = tm_agx(raw);
  } else if (mode == 2u) {
    ldr = tm_reinhard(raw);
  } else if (mode == 3u) {
    ldr = tm_neutral(raw);
  } else if (mode == 5u) {
    ldr = tm_cineon(raw);
  } else if (mode == 6u) {
    ldr = tm_reinhard_extended(raw);
  } else if (mode == 7u) {
    ldr = tm_ue_filmic(raw);
  } else {
    ldr = wb_signed;
  }`,
  };
}

function buildTonemapSampleHdrBlock(foldedBloom: boolean, useF16: boolean): string {
  if (!foldedBloom) return '  let hdr = textureSample(t_hdr, s_hdr, sample_uv);';
  if (useF16) {
    return `  let hdr_sample = textureSample(t_hdr, s_hdr, sample_uv);
  let b_r = f16(clamp(u_bloom.params.z, 0.0, 1.0));
  let b_s = f16(clamp(u_bloom.params.y * (1.0 / 3.0), 0.0, 65504.0));
  let b_sum =
    mix(1.0h, 0.2h, b_r) * vec3<f16>(clamp(textureSampleLevel(t_bloom_mip0, s_hdr, sample_uv, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0))) +
    mix(0.8h, 0.4h, b_r) * vec3<f16>(clamp(textureSampleLevel(t_bloom_mip1, s_hdr, sample_uv, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0))) +
    mix(0.6h, 0.6h, b_r) * vec3<f16>(clamp(textureSampleLevel(t_bloom_mip2, s_hdr, sample_uv, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0))) +
    mix(0.4h, 0.8h, b_r) * vec3<f16>(clamp(textureSampleLevel(t_bloom_mip3, s_hdr, sample_uv, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0))) +
    mix(0.2h, 1.0h, b_r) * vec3<f16>(clamp(textureSampleLevel(t_bloom_mip4, s_hdr, sample_uv, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(65504.0)));
  let hdr = vec4<f32>(hdr_sample.rgb + vec3<f32>(b_sum * b_s), hdr_sample.a);`;
  }
  return `  let hdr_sample = textureSample(t_hdr, s_hdr, sample_uv);
  let b_r = u_bloom.params.z;
  let b_sum =
    mix(1.0, 0.2, b_r) * textureSampleLevel(t_bloom_mip0, s_hdr, sample_uv, 0.0).rgb +
    mix(0.8, 0.4, b_r) * textureSampleLevel(t_bloom_mip1, s_hdr, sample_uv, 0.0).rgb +
    mix(0.6, 0.6, b_r) * textureSampleLevel(t_bloom_mip2, s_hdr, sample_uv, 0.0).rgb +
    mix(0.4, 0.8, b_r) * textureSampleLevel(t_bloom_mip3, s_hdr, sample_uv, 0.0).rgb +
    mix(0.2, 1.0, b_r) * textureSampleLevel(t_bloom_mip4, s_hdr, sample_uv, 0.0).rgb;
  let hdr = vec4<f32>(hdr_sample.rgb + b_sum * (u_bloom.params.y * (1.0 / 3.0)), hdr_sample.a);`;
}

function buildTonemapOutputTail(
  linearLdr: boolean,
  outputP3: boolean,
  hasGrade: boolean,
  hasGrain: boolean,
): string {
  if (linearLdr) {
    return `  let ldr_clamped = clamp(ldr, vec3<f32>(0.0), vec3<f32>(1.0));
  let ldr_rgb = select(ldr_clamped * alpha, ldr_clamped, straight_alpha);
  return vec4<f32>(ldr_rgb, alpha);`;
  }
  const p3Block = outputP3
    ? `  let output_p3 = u_out.grain_meta.z > 0.5;
  var display_linear = select(ldr, LINEAR_SRGB_TO_LINEAR_DISPLAY_P3 * ldr, output_p3);
  display_linear = clamp(display_linear, vec3<f32>(0.0), vec3<f32>(1.0));`
    : '  let display_linear = clamp(ldr, vec3<f32>(0.0), vec3<f32>(1.0));';
  const gradeBlock = hasGrade
    ? `
  let has_grade =
    any(u_out.shadow_tint.rgb != vec3<f32>(0.0)) ||
    abs(u_out.wb_g.w - 1.0) > 0.001 ||
    u_out.wb_b.w > 0.001;
  if (has_grade) {
    let l = dot(encoded, vec3<f32>(0.2126, 0.7152, 0.0722));
    encoded = encoded + u_out.shadow_tint.rgb * clamp(1.0 - l * 3.0, 0.0, 1.0);
    encoded = mix(vec3<f32>(l), encoded, u_out.wb_g.w);
    if (u_out.wb_b.w > 0.001) {
      let c = clamp(encoded, vec3<f32>(0.0), vec3<f32>(1.0));
      encoded = mix(c, c * c * (vec3<f32>(3.0) - 2.0 * c), u_out.wb_b.w);
    }
    encoded = clamp(encoded, vec3<f32>(0.0), vec3<f32>(1.0));
  }`
    : '';
  const grainBlock = hasGrain
    ? `
  let grain_i = u_out.vignette_color.w;
  if (grain_i > 0.0001) {
    let px = floor((in.pos.xy - vec2<f32>(0.5)) / max(u_out.grain_meta.x, 1.0)) + vec2<f32>(0.5);
    let seed = px + fract(u_out.grain_meta.y * vec2<f32>(7.31, 3.17)) * vec2<f32>(311.7, 173.3);
    let grain = out_hash12(seed) + out_hash12(seed + vec2<f32>(57.3, 57.3)) - 1.0;
    let luma = dot(encoded, vec3<f32>(0.299, 0.587, 0.114));
    let weight = mix(1.0, 0.30, smoothstep(0.25, 0.9, luma)) * (0.35 + 0.65 * smoothstep(0.0, 0.08, luma));
    encoded = clamp(encoded + vec3<f32>(grain * grain_i * weight), vec3<f32>(0.0), vec3<f32>(1.0));
  }`
    : '';
  return `${p3Block}
  var encoded = linear_to_srgb(display_linear);${gradeBlock}${grainBlock}
  let out_rgb = select(encoded * alpha, encoded, straight_alpha);
  return vec4<f32>(out_rgb, alpha);`;
}

function buildTonemapSrgbHelpers(useF16: boolean): string {
  if (useF16) {
    return `fn linear_to_srgb(color: vec3<f32>) -> vec3<f32> {
  let c = vec3<f16>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)));
  let low = c * 12.92h;
  let high = 1.055h * pow(max(c, vec3<f16>(1e-4h)), vec3<f16>(0.41666667h)) - 0.055h;
  return vec3<f32>(select(high, low, c <= vec3<f16>(0.0031308h)));
}
fn srgb_to_linear(color: vec3<f32>) -> vec3<f32> {
  let c = vec3<f16>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)));
  let high = pow((c + 0.055h) / 1.055h, vec3<f16>(2.4h));
  let low = c / 12.92h;
  return vec3<f32>(select(high, low, c <= vec3<f16>(0.04045h)));
}`;
  }
  return `fn linear_to_srgb_ch(c: f32) -> f32 {
  let v = clamp(c, 0.0, 1.0);
  return select(1.055 * pow(v, 1.0 / 2.4) - 0.055, v * 12.92, v <= 0.0031308);
}
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(linear_to_srgb_ch(c.r), linear_to_srgb_ch(c.g), linear_to_srgb_ch(c.b));
}
fn srgb_to_linear_ch(c: f32) -> f32 {
  let v = clamp(c, 0.0, 1.0);
  return select(pow((v + 0.055) / 1.055, 2.4), v / 12.92, v <= 0.04045);
}
fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(srgb_to_linear_ch(c.r), srgb_to_linear_ch(c.g), srgb_to_linear_ch(c.b));
}`;
}

export function buildKernelTonemapShader(spec: KernelTonemapShaderSpec = {}): string {
  const mode = spec.mode ?? 'all';
  const linearLdr = spec.linearLdr === true;
  const hasBarrel = !linearLdr && spec.hasBarrel !== false;
  const hasVignette = spec.hasVignette !== false;
  const hasGrade = !linearLdr && spec.hasGrade !== false;
  const hasGrain = !linearLdr && spec.hasGrain !== false;
  const outputP3 = !linearLdr && spec.outputP3 !== false;
  const withColorLut = spec.withColorLut === true;
  const foldedBloom = spec.foldedBloom === true;
  const useF16 = spec.useF16 === true;

  const enableHeader = useF16 ? 'enable f16;\n' : '';
  const lutBinding = withColorLut ? '\n@group(0) @binding(5) var t_lut: texture_3d<f32>;' : '';
  const bloomBindings = foldedBloom
    ? `
struct BloomFoldUniform {
  params: vec4<f32>,
};
@group(0) @binding(6) var<uniform> u_bloom: BloomFoldUniform;
@group(0) @binding(7) var t_bloom_mip0: texture_2d<f32>;
@group(0) @binding(8) var t_bloom_mip1: texture_2d<f32>;
@group(0) @binding(9) var t_bloom_mip2: texture_2d<f32>;
@group(0) @binding(10) var t_bloom_mip3: texture_2d<f32>;
@group(0) @binding(11) var t_bloom_mip4: texture_2d<f32>;`
    : '';
  const barrelHelper = hasBarrel
    ? `fn apply_barrel_uv(uv: vec2<f32>) -> vec2<f32> {
  let strength = u_out.barrel_params.x;
  if (abs(strength) < 1e-6) {
    return uv;
  }
  let cx = u_out.barrel_params.y;
  let cy = u_out.barrel_params.z;
  let inv_r2 = u_out.barrel_params.w;
  let aspect = u_out.barrel_meta.x;
  let px = 2.0 * aspect * (uv.x - cx);
  let py = 2.0 * (uv.y - cy);
  let scale = (1.0 - strength) / max(1.0 - strength * (px * px + py * py) * inv_r2, 1e-5);
  return clamp(
    vec2<f32>(cx + (uv.x - cx) * scale, cy + (uv.y - cy) * scale),
    vec2<f32>(0.0),
    vec2<f32>(1.0),
  );
}`
    : '';
  const grainHelper = hasGrain
    ? `fn out_hash12(p_in: vec2<f32>) -> f32 {
  var p = fract(vec3<f32>(p_in.x, p_in.y, p_in.x) * 0.1031);
  p = p + vec3<f32>(dot(p, p.yzx + vec3<f32>(33.33)));
  return fract((p.x + p.y) * p.z);
}`
    : '';
  const p3Matrix = outputP3
    ? `
const LINEAR_SRGB_TO_LINEAR_DISPLAY_P3 = mat3x3<f32>(
  vec3<f32>(0.8224621, 0.0331941, 0.0170827),
  vec3<f32>(0.1775380, 0.9668058, 0.0723974),
  vec3<f32>(0.0000000, 0.0000000, 0.9105199),
);`
    : '';
  const lutBlock = withColorLut
    ? `
  if (u_out.barrel_meta.y > 0.0001 && u_out.barrel_meta.z >= 2.0) {
    let srgb_in = linear_to_srgb(clamp(ldr, vec3<f32>(0.0), vec3<f32>(1.0)));
    let n = u_out.barrel_meta.z;
    let uvw = (srgb_in * (n - 1.0) + vec3<f32>(0.5)) / n;
    let lut_srgb = textureSampleLevel(t_lut, s_hdr, uvw, 0.0).rgb;
    let lut_lin = srgb_to_linear(lut_srgb);
    ldr = mix(ldr, lut_lin, clamp(u_out.barrel_meta.y, 0.0, 1.0));
  }`
    : '';
  const vignetteBlock = hasVignette
    ? `
  if (u_out.params.y > 0.001) {
    let centered = in.uv * 2.0 - vec2<f32>(1.0);
    let dist = length(centered);
    let radius = u_out.wb_r.w;
    let softness = max(u_out.params.z, 0.001);
    let vig_t = smoothstep(radius, radius + softness, dist) * clamp(u_out.params.y, 0.0, 1.0);
    ldr = mix(ldr, u_out.vignette_color.rgb, vig_t);
  }`
    : '';
  const tmMode = buildTonemapModeWgsl(mode);
  const tailBlock = buildTonemapOutputTail(linearLdr, outputP3, hasGrade, hasGrain);

  return /* wgsl */ `${enableHeader}
struct OutputUniform {
  params: vec4<f32>,
  wb_r: vec4<f32>,
  wb_g: vec4<f32>,
  wb_b: vec4<f32>,
  vignette_color: vec4<f32>,
  grain_meta: vec4<f32>,
  shadow_tint: vec4<f32>,
  barrel_params: vec4<f32>,
  barrel_meta: vec4<f32>,
};${p3Matrix}
@group(0) @binding(0) var t_hdr: texture_2d<f32>;
@group(0) @binding(1) var s_hdr: sampler;
@group(0) @binding(2) var<uniform> u_out: OutputUniform;${lutBinding}${bloomBindings}
${KERNEL_FULLSCREEN_TRIANGLE}
${buildTonemapSrgbHelpers(useF16)}
${barrelHelper}
${tmMode.helpers}
${grainHelper}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let sample_uv = ${hasBarrel ? 'apply_barrel_uv(in.uv)' : 'in.uv'};
${buildTonemapSampleHdrBlock(foldedBloom, useF16)}
  // UE 5.8.1 PostProcessTonemap.usf (FLAG_ALPHA_CHANNEL): opaque backbuffers force OutColor.a = 1.0
  // and skip unpremultiply/repremultiply; only propagate SceneColor.a when clearAlpha < 1.0.
  let propagate_alpha = u_out.grain_meta.w > 0.5;
  let alpha = select(1.0, clamp(hdr.a, 0.0, 1.0), propagate_alpha);
  let straight_alpha = !propagate_alpha || u_out.barrel_meta.w > 0.5;
  let rgb = select(hdr.rgb / max(alpha, 1e-6), hdr.rgb, straight_alpha);
  let exposed_signed = rgb * u_out.params.w;
  let wb_signed = vec3<f32>(
    dot(u_out.wb_r.xyz, exposed_signed),
    dot(u_out.wb_g.xyz, exposed_signed),
    dot(u_out.wb_b.xyz, exposed_signed),
  );
  let raw = max(wb_signed, vec3<f32>(0.0));
${tmMode.dispatch}${lutBlock}${vignetteBlock}
${tailBlock}
}
`;
}

/** Multi-curve Output Transform supporting ACES, AgX, Reinhard, Neutral, and None + optional Vignette. */
export const WGSL_KERNEL_TONEMAP_OUTPUT = buildKernelTonemapShader({ withColorLut: false });
export const WGSL_KERNEL_TONEMAP_OUTPUT_LUT = buildKernelTonemapShader({ withColorLut: true });
export const WGSL_KERNEL_TONEMAP_LINEAR_LDR = buildKernelTonemapShader({
  withColorLut: false,
  linearLdr: true,
});
export const WGSL_KERNEL_TONEMAP_LINEAR_LDR_LUT = buildKernelTonemapShader({
  withColorLut: true,
  linearLdr: true,
});

export const WGSL_KERNEL_FXAA = kernelFxaaShader(true);

export const WGSL_KERNEL_DEBUG_LINES = kernelDebugLinesShader();

export const WGSL_KERNEL_UI_OVERLAY = /* wgsl */ `
@group(0) @binding(0) var t_ui: texture_2d<f32>;
@group(0) @binding(1) var s_ui: sampler;
${KERNEL_FULLSCREEN_TRIANGLE}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let c = textureSample(t_ui, s_ui, in.uv);
  let rgb = select(vec3<f32>(0.0), clamp(c.rgb / max(c.a, 1e-4), vec3<f32>(0.0), vec3<f32>(1.0)), c.a > 0.0001);
  return vec4<f32>(rgb, c.a);
}
`;

export const WGSL_KERNEL_UI_OVERLAY_STRAIGHT = /* wgsl */ `
@group(0) @binding(0) var t_ui: texture_2d<f32>;
@group(0) @binding(1) var s_ui: sampler;
${KERNEL_FULLSCREEN_TRIANGLE}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return textureSample(t_ui, s_ui, in.uv);
}
`;

export const WGSL_KERNEL_UI_LAYER_OVERLAY = /* wgsl */ `
struct UiLayerUniform {
  // (x0, y0, width, height) in normalized [0..1] viewport coordinates (top-left origin).
  rect_norm: vec4<f32>,
  // (rect_width_px, rect_height_px, border_radius_px, opacity)
  params: vec4<f32>,
};
@group(0) @binding(0) var t_layer: texture_2d<f32>;
@group(0) @binding(1) var s_layer: sampler;
@group(0) @binding(2) var<uniform> u_layer: UiLayerUniform;
${KERNEL_FULLSCREEN_OUTPUT}
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
  let r = u_layer.rect_norm;
  var uvs = array<vec2<f32>, 3>(vec2(0.0, 0.0), vec2(2.0, 0.0), vec2(0.0, 2.0));
  let uv = uvs[idx];
  let px = r.x + uv.x * r.z;
  let py = r.y + uv.y * r.w;
  var o: VsOut;
  o.pos = vec4<f32>(px * 2.0 - 1.0, 1.0 - py * 2.0, 0.0, 1.0);
  o.uv = uv;
  return o;
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  if (in.uv.x < 0.0 || in.uv.x > 1.0 || in.uv.y < 0.0 || in.uv.y > 1.0) {
    discard;
  }
  let c = textureSample(t_layer, s_layer, in.uv);
  var alpha = c.a * u_layer.params.w;
  let radius = u_layer.params.z;
  if (radius > 0.0) {
    let half_size = u_layer.params.xy * 0.5;
    let p = (in.uv - vec2<f32>(0.5)) * u_layer.params.xy;
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p) - (half_size - vec2<f32>(r));
    let dist = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    let mask = clamp(0.5 - dist, 0.0, 1.0);
    alpha = alpha * mask;
  }
  if (alpha <= 0.0001) {
    discard;
  }
  let rgb = select(vec3<f32>(0.0), c.rgb / c.a, c.a > 0.0001);
  return vec4<f32>(rgb, alpha);
}
`;

export const WGSL_KERNEL_4BGL_UNLIT_PRIMITIVE = /* wgsl */ `
${KERNEL_STANDARD_VIEW_UNIFORM}
${KERNEL_STANDARD_MATERIAL_UNIFORM}
${KERNEL_SCENE_OBJECT}
@group(0) @binding(0) var<uniform> u_view: ViewUniform;
@group(1) @binding(0) var<uniform> u_mat: MaterialUniform;
@group(1) @binding(1) var t_albedo: texture_2d<f32>;
@group(1) @binding(2) var s_albedo: sampler;
@group(2) @binding(0) var<storage, read> s_objects: array<SceneObjectGpu>;
@group(3) @binding(0) var<storage, read> s_instance_rows: array<u32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) color: vec4<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) v_color: vec4<f32>,
  @location(4) @interpolate(flat) lod_fade: f32,
};

@vertex
fn vs_main(
  @location(0) pos: vec3<f32>,
  @location(1) normal_or_color: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) tangent: vec4<f32>,
  @builtin(instance_index) inst: u32,
) -> VsOut {
  let obj = s_objects[s_instance_rows[inst]];
  let wp = obj.world * vec4<f32>(pos, 1.0);
  var out: VsOut;
  out.pos = u_view.view_proj * wp;
  out.world_pos = wp.xyz;
  let has_vcolor = tangent.w < -0.5;
  out.v_color = select(vec4<f32>(1.0, 1.0, 1.0, 1.0), vec4<f32>(normal_or_color, tangent.x), has_vcolor);
  let has_tint = obj.params0.w > 0.0;
  let tint = select(vec4<f32>(1.0, 1.0, 1.0, 1.0), obj.params0, has_tint);
  out.color = tint;
  out.uv = uv;
  out.lod_fade = obj.params1.x;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let has_cp0 = dot(u_view.clip_plane.xyz, u_view.clip_plane.xyz) > 0.0;
  let has_cp1 = dot(u_view.clip_plane1.xyz, u_view.clip_plane1.xyz) > 0.0;
  if (has_cp0 || has_cp1) {
    let c0 = dot(in.world_pos, u_view.clip_plane.xyz) + u_view.clip_plane.w < 0.0;
    let c1 = dot(in.world_pos, u_view.clip_plane1.xyz) + u_view.clip_plane1.w < 0.0;
    let clipped = select(
      select(c0 || c1, c0 && c1, u_view.clip_meta.x > 0.5),
      select(c1, c0, has_cp0),
      !(has_cp0 && has_cp1),
    );
    if (clipped) {
      discard;
    }
  }
  let mat_uv = vec2<f32>(
    u_mat.uv_xform0.x * in.uv.x + u_mat.uv_xform0.z * in.uv.y + u_mat.uv_xform1.x,
    u_mat.uv_xform0.y * in.uv.x + u_mat.uv_xform0.w * in.uv.y + u_mat.uv_xform1.y,
  );
  let tex = textureSample(t_albedo, s_albedo, mat_uv);
  let mat_flags = u32(u_mat.pbr_params.w + 0.5);
  let v_col = select(vec4<f32>(1.0, 1.0, 1.0, 1.0), in.v_color, (mat_flags & 32u) != 0u);
  let rgb = tex.rgb * u_mat.albedo.rgb * in.color.rgb * v_col.rgb * u_view.camera_pos_exposure.w;
  let alpha = clamp(tex.a * u_mat.albedo.a * in.color.a * v_col.a, 0.0, 1.0);
  if (in.lod_fade != 0.0 && abs(in.lod_fade) < 1.0) {
    let lod_noise = fract(52.9829189 * fract(dot(floor(in.pos.xy), vec2<f32>(0.06711056, 0.00583715))));
    if (in.lod_fade > 0.0 && lod_noise < in.lod_fade) { discard; }
    if (in.lod_fade < 0.0 && lod_noise >= -in.lod_fade) { discard; }
  }
  if ((mat_flags & 2u) != 0u && alpha < u_mat.pbr_params.z) {
    discard;
  }
  return vec4<f32>(rgb, alpha);
}
`;

export const WGSL_KERNEL_4BGL_NORMAL = /* wgsl */ `
${KERNEL_STANDARD_VIEW_UNIFORM}
${KERNEL_SCENE_OBJECT}
@group(0) @binding(0) var<uniform> u_view: ViewUniform;
@group(2) @binding(0) var<storage, read> s_objects: array<SceneObjectGpu>;
@group(3) @binding(0) var<storage, read> s_instance_rows: array<u32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) world_n: vec3<f32>,
};

@vertex
fn vs_main(
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @builtin(instance_index) inst: u32,
) -> VsOut {
  let obj = s_objects[s_instance_rows[inst]];
  let wp = obj.world * vec4<f32>(pos, 1.0);
  var out: VsOut;
  out.pos = u_view.view_proj * wp;
  out.world_pos = wp.xyz;
  let wn = (obj.world * vec4<f32>(normal, 0.0)).xyz;
  let vn = (u_view.view_mat * vec4<f32>(wn, 0.0)).xyz;
  let n_len = length(vn);
  out.world_n = select(vec3<f32>(0.0, 0.0, 1.0), vn / n_len, n_len > 1e-6);
  return out;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
  let has_cp0 = dot(u_view.clip_plane.xyz, u_view.clip_plane.xyz) > 0.0;
  let has_cp1 = dot(u_view.clip_plane1.xyz, u_view.clip_plane1.xyz) > 0.0;
  if (has_cp0 || has_cp1) {
    let c0 = dot(in.world_pos, u_view.clip_plane.xyz) + u_view.clip_plane.w < 0.0;
    let c1 = dot(in.world_pos, u_view.clip_plane1.xyz) + u_view.clip_plane1.w < 0.0;
    let clipped = select(
      select(c0 || c1, c0 && c1, u_view.clip_meta.x > 0.5),
      select(c1, c0, has_cp0),
      !(has_cp0 && has_cp1),
    );
    if (clipped) {
      discard;
    }
  }
  let face_sign = select(-1.0, 1.0, is_front);
  let n = normalize(in.world_n) * face_sign * 0.5 + vec3<f32>(0.5);
  return vec4<f32>(n, 1.0);
}
`;

export const WGSL_KERNEL_4BGL_DEPTH = /* wgsl */ `
${KERNEL_STANDARD_VIEW_UNIFORM}
${KERNEL_SCENE_OBJECT}
@group(0) @binding(0) var<uniform> u_view: ViewUniform;
@group(2) @binding(0) var<storage, read> s_objects: array<SceneObjectGpu>;
@group(3) @binding(0) var<storage, read> s_instance_rows: array<u32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_main(
  @location(0) pos: vec3<f32>,
  @builtin(instance_index) inst: u32,
) -> VsOut {
  let obj = s_objects[s_instance_rows[inst]];
  let wp = obj.world * vec4<f32>(pos, 1.0);
  var out: VsOut;
  out.pos = u_view.view_proj * wp;
  out.world_pos = wp.xyz;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let has_cp0 = dot(u_view.clip_plane.xyz, u_view.clip_plane.xyz) > 0.0;
  let has_cp1 = dot(u_view.clip_plane1.xyz, u_view.clip_plane1.xyz) > 0.0;
  if (has_cp0 || has_cp1) {
    let c0 = dot(in.world_pos, u_view.clip_plane.xyz) + u_view.clip_plane.w < 0.0;
    let c1 = dot(in.world_pos, u_view.clip_plane1.xyz) + u_view.clip_plane1.w < 0.0;
    let clipped = select(
      select(c0 || c1, c0 && c1, u_view.clip_meta.x > 0.5),
      select(c1, c0, has_cp0),
      !(has_cp0 && has_cp1),
    );
    if (clipped) {
      discard;
    }
  }
  let d = clamp(1.0 - in.pos.z, 0.0, 1.0);
  return vec4<f32>(d, d, d, 1.0);
}
`;

export const WGSL_KERNEL_ENV_BACKGROUND = /* wgsl */ `
@group(0) @binding(0) var t_bg: texture_2d<f32>;
@group(0) @binding(1) var s_bg: sampler;
@group(0) @binding(2) var<uniform> u_bg: vec4<f32>;
${KERNEL_FULLSCREEN_TRIANGLE}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return vec4<f32>(textureSample(t_bg, s_bg, in.uv).rgb * u_bg.x, 1.0);
}
`;

// UE 5.8.1 SkyAtmosphere.usf (GetScreenWorldDir): reconstruct world view ray per pixel from
// inverse view-projection, apply environment rotation R^T, and sample cubemap with explicit blur LOD.
export const WGSL_KERNEL_ENV_BACKGROUND_CUBE = /* wgsl */ `
struct BgCubeUniform {
  inv_view_proj: mat4x4<f32>,
  rot_row0: vec4<f32>,
  rot_row1: vec4<f32>,
  rot_row2: vec4<f32>,
  params: vec4<f32>, // [intensity, blur_lod, 0, 0]
};
@group(0) @binding(0) var t_bg_cube: texture_cube<f32>;
@group(0) @binding(1) var s_bg: sampler;
@group(0) @binding(2) var<uniform> u_bg: BgCubeUniform;
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  var o: VsOut;
  o.pos = vec4<f32>(p[idx], 0.0, 1.0);
  o.ndc = p[idx];
  return o;
}
${KERNEL_WGSL_HDR_GUARD}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let near_w = u_bg.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
  let far_w = u_bg.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
  let raw_dir = far_w.xyz / select(far_w.w, 1e-5, abs(far_w.w) < 1e-5)
              - near_w.xyz / select(near_w.w, 1e-5, abs(near_w.w) < 1e-5);
  let dir_len2 = dot(raw_dir, raw_dir);
  let dir = raw_dir * inverseSqrt(max(dir_len2, 1e-12));
  let rot_d = vec3<f32>(
    dot(u_bg.rot_row0.xyz, dir),
    dot(u_bg.rot_row1.xyz, dir),
    dot(u_bg.rot_row2.xyz, dir),
  );
  let rot_len2 = dot(rot_d, rot_d);
  let sample_dir = rot_d * inverseSqrt(max(rot_len2, 1e-12));
  let col = textureSampleLevel(t_bg_cube, s_bg, sample_dir, u_bg.params.y).rgb * u_bg.params.x;
  return vec4<f32>(kernel_sanitize_hdr(col), 1.0);
}
`;

export const WGSL_KERNEL_SSAO = /* wgsl */ `
struct AoUniform {
  // UE-style InvDeviceZToWorldZTransform + ScreenToViewSpace precomputed on CPU.
  inv_device_z_to_view_z: vec4<f32>,
  screen_to_view: vec4<f32>,
  params: vec4<f32>, // [radius, intensity, inv_w, inv_h]
  extra: vec4<f32>,  // [samples, bias, width, height]
  extra2: vec4<f32>, // [thickness, 0, 0, 0]
};
@group(0) @binding(0) var t_hdr: texture_2d<f32>;
@group(0) @binding(1) var s_post: sampler;
@group(0) @binding(2) var t_depth: texture_depth_2d;
@group(0) @binding(3) var<uniform> u_ao: AoUniform;

${KERNEL_FULLSCREEN_OUTPUT}

${KERNEL_FULLSCREEN_VERTEX}

fn load_depth_px(px: vec2<i32>, dims: vec2<i32>) -> f32 {
  let c = clamp(px, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  return textureLoad(t_depth, c, 0);
}

fn view_pos_from_depth(uv: vec2<f32>, d: f32) -> vec3<f32> {
  let zp = u_ao.inv_device_z_to_view_z;
  let is_persp = (abs(zp.z) + abs(zp.w)) > 0.0;
  let denom = zp.z * (1.0 - d) + zp.w * d;
  let persp_z = select(0.0, 1.0 / denom, abs(denom) > 1e-7);
  let z_v = select(zp.x * d + zp.y, persp_z, is_persp);
  let xy_scale = select(1.0, z_v, is_persp);
  let xy = (uv * u_ao.screen_to_view.xy + u_ao.screen_to_view.zw) * xy_scale;
  return vec3<f32>(xy, z_v);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let hdr = textureSample(t_hdr, s_post, in.uv);
  let dims = vec2<i32>(max(1, i32(u_ao.extra.z)), max(1, i32(u_ao.extra.w)));
  let dims_f = vec2<f32>(dims);
  let inv_dims = vec2<f32>(1.0) / dims_f;
  let px = clamp(vec2<i32>(in.uv * dims_f), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  let d0 = load_depth_px(px, dims);
  if (d0 >= 0.99999) {
    return hdr;
  }
  let uv0 = (vec2<f32>(px) + 0.5) * inv_dims;
  let is_persp = (abs(u_ao.inv_device_z_to_view_z.z) + abs(u_ao.inv_device_z_to_view_z.w)) > 0.0;
  let p0 = view_pos_from_depth(uv0, d0);
  let radius = max(0.05, u_ao.params.x);
  let view_z = max(abs(p0.z), 0.2);
  let world_height = max(abs(u_ao.screen_to_view.y) * select(1.0, view_z, is_persp), 1e-4);
  let raw_screen_rad_px = (radius * dims_f.y) / world_height;
  if (raw_screen_rad_px < 1.0) {
    return hdr;
  }
  let screen_rad_px = min(raw_screen_rad_px, max(dims_f.y * 0.08, 1.0));
  let du = inv_dims.x;
  let dv = inv_dims.y;
  let p_r = view_pos_from_depth(uv0 + vec2<f32>(du, 0.0), load_depth_px(px + vec2<i32>(1, 0), dims));
  let p_l = view_pos_from_depth(uv0 - vec2<f32>(du, 0.0), load_depth_px(px - vec2<i32>(1, 0), dims));
  let p_d = view_pos_from_depth(uv0 + vec2<f32>(0.0, dv), load_depth_px(px + vec2<i32>(0, 1), dims));
  let p_u = view_pos_from_depth(uv0 - vec2<f32>(0.0, dv), load_depth_px(px - vec2<i32>(0, 1), dims));
  let dx = select(p0 - p_l, p_r - p0, abs(p_r.z - p0.z) < abs(p_l.z - p0.z));
  let dy = select(p0 - p_u, p_d - p0, abs(p_d.z - p0.z) < abs(p_u.z - p0.z));
  let raw_n = cross(dy, dx);
  let n_len = length(raw_n);
  if (n_len < 1e-6) {
    return hdr;
  }
  let n = raw_n / n_len;

  let thickness = max(0.05, select(1.5, u_ao.extra2.x, u_ao.extra2.x > 0.0));
  let intensity = clamp(u_ao.params.y, 0.0, 2.0);
  let bias = max(0.005, u_ao.extra.y);
  let sample_count = clamp(i32(u_ao.extra.x + 0.5), 4, 16);
  let noise = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
  let angle0 = noise * 6.2831853;

  var occ = 0.0;
  for (var i: i32 = 0; i < sample_count; i = i + 1) {
    let fi = (f32(i) + 0.5) / f32(sample_count);
    let ang = angle0 + f32(i) * 2.3999632;
    let r_px = 1.0 + (screen_rad_px - 1.0) * sqrt(fi);
    let suv = uv0 + vec2<f32>(cos(ang), sin(ang)) * r_px * inv_dims;
    if (any(suv < vec2<f32>(0.0)) || any(suv >= vec2<f32>(1.0))) {
      continue;
    }
    let spx = clamp(vec2<i32>(suv * dims_f), vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
    if (all(spx == px)) {
      continue;
    }
    let sd = load_depth_px(spx, dims);
    if (sd >= 0.99999) {
      continue;
    }
    let sp = view_pos_from_depth((vec2<f32>(spx) + 0.5) * inv_dims, sd);
    let diff = sp - p0;
    let dist = length(diff);
    if (dist > 1e-4 && dist < radius && abs(diff.z) < thickness) {
      let dir = diff / dist;
      let ndotd = max(dot(n, dir) - bias, 0.0);
      let falloff = 1.0 - (dist / radius);
      occ = occ + ndotd * falloff * falloff;
    }
  }
  let ao = clamp(1.0 - (occ / f32(sample_count)) * intensity * 2.4, 0.15, 1.0);
  return vec4<f32>(hdr.rgb * ao, hdr.a);
}
`;

export const WGSL_KERNEL_SSAO_MSAA = WGSL_KERNEL_SSAO.replace(
  'var t_depth: texture_depth_2d;',
  'var t_depth: texture_depth_multisampled_2d;',
);

export const WGSL_KERNEL_DEPTH_RESOLVE_MSAA = /* wgsl */ `
@group(0) @binding(0) var t_depth_msaa: texture_depth_multisampled_2d;

struct DepthResolveVsOut {
  @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> DepthResolveVsOut {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  var o: DepthResolveVsOut;
  o.pos = vec4<f32>(p[idx], 0.0, 1.0);
  return o;
}

struct DepthResolveFsOut {
  @location(0) dummy: vec4<f32>,
  @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: DepthResolveVsOut) -> DepthResolveFsOut {
  let dims = vec2<i32>(textureDimensions(t_depth_msaa));
  let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), max(dims - vec2<i32>(1), vec2<i32>(0)));
  return DepthResolveFsOut(vec4<f32>(0.0), textureLoad(t_depth_msaa, px, 0));
}
`;

export const WGSL_KERNEL_SHADOW_TILE_EXTRACT = /* wgsl */ `
@group(0) @binding(0) var t_shadow_atlas: texture_depth_2d;

struct ShadowTileVsOut {
  @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> ShadowTileVsOut {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  var o: ShadowTileVsOut;
  o.pos = vec4<f32>(p[idx], 0.0, 1.0);
  return o;
}

struct ShadowTileFsOut {
  @location(0) dummy: vec4<f32>,
  @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: ShadowTileVsOut) -> ShadowTileFsOut {
  let dims = vec2<i32>(textureDimensions(t_shadow_atlas, 0));
  let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), max(dims - vec2<i32>(1), vec2<i32>(0)));
  return ShadowTileFsOut(vec4<f32>(0.0), textureLoad(t_shadow_atlas, px, 0));
}
`;

export const WGSL_KERNEL_PRESENT_BLIT = /* wgsl */ `
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;
${KERNEL_FULLSCREEN_OUTPUT}
${KERNEL_FULLSCREEN_VERTEX}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return textureSample(picture, s_src, in.uv);
}
`;
