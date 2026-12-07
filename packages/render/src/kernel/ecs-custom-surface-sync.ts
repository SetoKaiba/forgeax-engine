// Automatic compilation and parameter packing for authored WGSL `surfaceModule` materials
// (e.g. `Materials.standard({ surfaceModule: 'game_3d::rusted_iron_surface', parameters, values })`)
// directly onto `KernelStandardSceneRenderer.registerCustomShader`.

import {
  buildKernel4BglCustomSurfaceWgsl,
  type KernelCustomMaterialLayoutEntry,
  type KernelResourceKey,
  type KernelSceneSource,
  type KernelStandardCustomShaderOptions,
} from '@forgeax/engine-render-kernel';
import type {
  MaterialAsset,
  MaterialParameter,
  MaterialRenderState,
  MaterialValue,
} from '@forgeax/engine-types';
import {
  buildMediumDynamicInputStubWgsl,
  buildSingleLayerMedium4BglOptions,
  isSingleLayerMediumMaterialAsset,
  readSingleLayerMediumModuleName,
} from './ecs-medium-surface-wgsl';

export interface MaterialManifestVariantLike {
  readonly definesKey?: string | undefined;
  readonly defines?: Readonly<Record<string, unknown>> | undefined;
  readonly composedWgsl?: string | undefined;
}

export interface MaterialManifestEntryLike {
  readonly composedWgsl?: string | undefined;
  readonly variants?: readonly MaterialManifestVariantLike[] | undefined;
}

export interface MaterialArtifactLike {
  readonly source?: string | undefined;
  readonly program?: { readonly source?: string | undefined } | undefined;
}

export interface ShaderSourceProviderLike {
  shaderTemplateSources?(): Readonly<Record<string, string>> | undefined;
  projectSourceModule?(moduleName: string): string | undefined;
  materialShaderManifestEntry?(identifier: string): MaterialManifestEntryLike | undefined;
  findMaterialArtifact?(
    identifier: string,
    purpose?: 'optional',
  ): { readonly ok: boolean; readonly value?: MaterialArtifactLike | undefined } | undefined;
  materialArtifact?(identifier: string): MaterialArtifactLike | undefined;
  entries?(): IterableIterator<{
    readonly identifier?: string | undefined;
    readonly name?: string | undefined;
    readonly wgsl?: string | undefined;
    readonly source?: string | undefined;
  }>;
}

export interface CustomTextureParamBinding {
  readonly binding: number;
  readonly name: string;
  readonly cubeView?: boolean | undefined;
}

export interface CustomSurfaceResolution {
  readonly customShaderKey: KernelResourceKey;
  readonly extraParams: Float32Array;
  readonly skinned?: boolean | undefined;
  readonly customTextureParams?: readonly CustomTextureParamBinding[] | undefined;
  readonly preserveAuthoredAlpha?: boolean | undefined;
  readonly requiresSceneBackdrop?: boolean | undefined;
}

const DEFAULT_STANDARD_SURFACE_MODULES = new Set([
  '',
  'forgeax::standard_surface',
  'forgeax_material::standard_surface',
  'forgeax_material::default_standard_surface',
  'forgeax::default-standard-pbr',
]);

interface PackedParamSlot {
  readonly name: string;
  readonly wgslType: string;
  readonly slotIndex: number;
  readonly components: number;
  readonly kind: 'f32' | 'i32' | 'u32';
}

function classifyParamType(type: string):
  | {
      readonly wgslType: string;
      readonly components: number;
      readonly kind: 'f32' | 'i32' | 'u32';
    }
  | undefined {
  switch (type) {
    case 'f32':
    case 'float':
      return { wgslType: 'f32', components: 1, kind: 'f32' };
    case 'i32':
    case 'int':
      return { wgslType: 'i32', components: 1, kind: 'i32' };
    case 'u32':
    case 'uint':
      return { wgslType: 'u32', components: 1, kind: 'u32' };
    case 'vec2':
    case 'vec2<f32>':
      return { wgslType: 'vec2<f32>', components: 2, kind: 'f32' };
    case 'vec3':
    case 'vec3<f32>':
      return { wgslType: 'vec3<f32>', components: 3, kind: 'f32' };
    case 'vec4':
    case 'vec4<f32>':
    case 'color':
      return { wgslType: 'vec4<f32>', components: 4, kind: 'f32' };
    default:
      return undefined;
  }
}

function buildParamSlots(
  parameters: readonly MaterialParameter[] | undefined,
): readonly PackedParamSlot[] {
  if (parameters === undefined || parameters.length === 0) return [];
  const slots: PackedParamSlot[] = [];
  for (const param of parameters) {
    const info = classifyParamType(param.type);
    if (info === undefined) continue;
    slots.push({
      name: param.name,
      wgslType: info.wgslType,
      slotIndex: slots.length,
      components: info.components,
      kind: info.kind,
    });
  }
  return slots;
}

function packParamValues(
  slots: readonly PackedParamSlot[],
  values: Readonly<Record<string, MaterialValue | null | undefined>>,
): Float32Array {
  const vec4Count = Math.max(1, slots.length);
  const out = new Float32Array(vec4Count * 4);
  for (const slot of slots) {
    const base = slot.slotIndex * 4;
    const raw = values[slot.name];
    if (typeof raw === 'number' && Number.isFinite(raw)) {
      out[base] = raw;
      continue;
    }
    if (raw !== null && raw !== undefined && typeof raw === 'object' && 'length' in raw) {
      const arr = raw as ArrayLike<number>;
      const count = Math.min(slot.components, arr.length);
      for (let i = 0; i < count; i++) {
        out[base + i] = Number(arr[i] ?? 0);
      }
      if (slot.components === 4 && arr.length === 3) {
        out[base + 3] = 1;
      }
    }
  }
  return out;
}

function buildDefinesKey(defines: Readonly<Record<string, unknown>> | undefined): string {
  if (defines === undefined) return '';
  const keys = Object.keys(defines).sort();
  if (keys.length === 0) return '';
  return keys.map((k) => `${k}=${String(defines[k])}`).join(',');
}

function readProgramDefines(asset: MaterialAsset): Readonly<Record<string, unknown>> | undefined {
  const passes = 'passes' in asset ? asset.passes : undefined;
  const program = passes?.[0]?.program as
    | { readonly defines?: Readonly<Record<string, unknown>> | undefined }
    | undefined;
  return program?.defines;
}

function selectManifestVariantWgsl(
  entry: MaterialManifestEntryLike,
  definesKey: string,
): string | undefined {
  if (definesKey.length > 0 && entry.variants !== undefined) {
    for (const variant of entry.variants) {
      if (
        (variant.definesKey === definesKey || buildDefinesKey(variant.defines) === definesKey) &&
        typeof variant.composedWgsl === 'string' &&
        variant.composedWgsl.length > 0
      ) {
        return variant.composedWgsl;
      }
    }
  }
  if (typeof entry.composedWgsl === 'string' && entry.composedWgsl.length > 0) {
    return entry.composedWgsl;
  }
  const first = entry.variants?.[0]?.composedWgsl;
  return typeof first === 'string' && first.length > 0 ? first : undefined;
}

function readArtifactWgsl(art: MaterialArtifactLike | undefined): string | undefined {
  if (art === undefined) return undefined;
  if (typeof art.source === 'string' && art.source.length > 0) return art.source;
  const progSrc = art.program?.source;
  return typeof progSrc === 'string' && progSrc.length > 0 ? progSrc : undefined;
}

function hasExactImportPath(code: string, moduleName: string): boolean {
  const escaped = moduleName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`^\\s*#define_import_path\\s+${escaped}(?:\\s|$)`, 'm').test(code);
}

function readNonLazyEntrySource(entry: {
  readonly wgsl?: string | undefined;
  readonly source?: string | undefined;
}): string | undefined {
  if (typeof entry.source === 'string' && entry.source.length > 0) return entry.source;
  const desc = Object.getOwnPropertyDescriptor(entry, 'wgsl');
  if (desc !== undefined && desc.get === undefined && typeof desc.value === 'string') {
    return desc.value;
  }
  return undefined;
}

function resolveSurfaceEntryFallback(
  moduleName: string,
  shaderRegistry: ShaderSourceProviderLike,
): string | undefined {
  if (typeof shaderRegistry.entries !== 'function') return undefined;
  for (const entry of shaderRegistry.entries()) {
    if (entry.identifier === moduleName || entry.name === moduleName) {
      const matched = entry.wgsl ?? entry.source;
      if (typeof matched === 'string' && matched.length > 0) return matched;
      continue;
    }
    // Never evaluate lazy ManifestEntry.wgsl getters on unmatched entries (triggers ~100ms
    // naga_oil compilation per entry across ~100 engine shaders = ~10s draw0 stall).
    const eager = readNonLazyEntrySource(entry);
    if (eager !== undefined && hasExactImportPath(eager, moduleName)) return eager;
  }
  return undefined;
}

function resolveSurfaceModuleWgsl(
  moduleName: string,
  shaderRegistry: ShaderSourceProviderLike | undefined,
  definesKey = '',
): string | undefined {
  if (shaderRegistry === undefined) return undefined;
  const direct = shaderRegistry.shaderTemplateSources?.()?.[moduleName];
  if (typeof direct === 'string' && direct.length > 0) return direct;
  const projectModule = shaderRegistry.projectSourceModule?.(moduleName);
  if (typeof projectModule === 'string' && projectModule.length > 0) return projectModule;
  const manifestEntry = shaderRegistry.materialShaderManifestEntry?.(moduleName);
  const manifestWgsl =
    manifestEntry !== undefined ? selectManifestVariantWgsl(manifestEntry, definesKey) : undefined;
  if (manifestWgsl !== undefined) return manifestWgsl;
  const artifactRes = shaderRegistry.findMaterialArtifact?.(moduleName, 'optional');
  const artifactWgsl = artifactRes?.ok === true ? readArtifactWgsl(artifactRes.value) : undefined;
  if (artifactWgsl !== undefined) return artifactWgsl;
  return (
    readArtifactWgsl(shaderRegistry.materialArtifact?.(moduleName)) ??
    resolveSurfaceEntryFallback(moduleName, shaderRegistry)
  );
}

const ZERO_FLOAT_LITERAL_RE = /^(?:0(?:\.0*)?|\.0+)f?$/;

function splitTopLevelArgs(src: string, openParenIdx: number): string[] | undefined {
  const args: string[] = [];
  let depth = 0;
  let start = openParenIdx + 1;
  for (let i = openParenIdx + 1; i < src.length; i++) {
    const ch = src[i];
    if (ch === '(') depth++;
    else if (ch === ')') {
      if (depth === 0) {
        args.push(src.slice(start, i).trim());
        return args;
      }
      depth--;
    } else if (ch === ',' && depth === 0) {
      args.push(src.slice(start, i).trim());
      start = i + 1;
    }
  }
  return undefined;
}

function wgslUsesNonZeroPositionalAlphaClip(wgsl: string): boolean {
  const ctorRe = /\bSurfaceData\s*\(/g;
  for (let m = ctorRe.exec(wgsl); m !== null; m = ctorRe.exec(wgsl)) {
    const openIdx = m.index + m[0].length - 1;
    const args = splitTopLevelArgs(wgsl, openIdx);
    if (args === undefined || args.length < 8) continue;
    const clipArg = args[7] ?? '';
    if (clipArg.length > 0 && !ZERO_FLOAT_LITERAL_RE.test(clipArg)) return true;
  }
  return false;
}

function detectCustomSurfaceCaps(
  vals: Readonly<Record<string, unknown>>,
  renderState: MaterialRenderState | undefined,
  rawWgsl: string,
): { readonly hasPhysicalExt: boolean; readonly hasAlphaDiscard: boolean } {
  const hasPhysicalExt =
    (typeof vals.clearcoat === 'number' && vals.clearcoat > 0) ||
    (typeof vals.sheen === 'number' && vals.sheen > 0) ||
    (typeof vals.transmission === 'number' && vals.transmission > 0) ||
    (typeof vals.anisotropy === 'number' && vals.anisotropy > 0);
  const alphaModeVal = vals.alphaMode;
  const hasAlphaVal =
    alphaModeVal === 1 ||
    alphaModeVal === 'mask' ||
    (typeof vals.alphaCutoff === 'number' && vals.alphaCutoff > 0) ||
    vals.alphaHash === true ||
    (typeof vals.alphaHash === 'number' && vals.alphaHash > 0.5) ||
    vals.alphaToCoverage === true ||
    (typeof vals.alphaToCoverage === 'number' && vals.alphaToCoverage > 0.5);
  const hasAlphaDiscard =
    hasAlphaVal ||
    renderState?.alphaToCoverageEnabled === true ||
    /\balphaClipThreshold\b/.test(rawWgsl) ||
    wgslUsesNonZeroPositionalAlphaClip(rawWgsl);
  return { hasPhysicalExt, hasAlphaDiscard };
}

function stripModuleDirectives(wgsl: string): string {
  return wgsl
    .split('\n')
    .filter((line) => {
      const trimmed = line.trimStart();
      return !trimmed.startsWith('#define_import_path') && !trimmed.startsWith('#import');
    })
    .join('\n');
}

function rewriteMaterialParamAccess(wgsl: string): string {
  return wgsl.replace(/(?<![.\w])material\./g, '_fx_surface_params().');
}

const SURFACE_V1_PREAMBLE_WGSL = /* wgsl */ `
struct SurfaceInput {
  positionOS: vec3<f32>,
  positionWS: vec3<f32>,
  geometricNormalWS: vec3<f32>,
  vertexNormalWS: vec3<f32>,
  tangentWS: vec4<f32>,
  viewDirectionWS: vec3<f32>,
  uv0: vec2<f32>,
  uv1: vec2<f32>,
  uv2: vec2<f32>,
  uv3: vec2<f32>,
  uv4: vec2<f32>,
  uv5: vec2<f32>,
  uv6: vec2<f32>,
  uv7: vec2<f32>,
  vertexColor: vec4<f32>,
  frontFacing: bool,
  uvFootprint0: vec4<f32>,
  uvFootprint1: vec4<f32>,
  objectToWorld: mat3x3<f32>,
  frameTime: f32,
  materialTextureMipBias: f32,
};

struct SurfaceData {
  baseColor: vec3<f32>,
  normalWS: vec3<f32>,
  metallic: f32,
  roughness: f32,
  emissive: vec3<f32>,
  occlusion: f32,
  opacity: f32,
  alphaClipThreshold: f32,
  reactive: f32,
};

fn surfaceGeometryNormal(input: SurfaceInput) -> vec3<f32> {
  return select(-input.geometricNormalWS, input.geometricNormalWS, input.frontFacing);
}

fn surfaceEmissionOnly(input: SurfaceInput, emissive: vec3<f32>) -> SurfaceData {
  return SurfaceData(
    vec3<f32>(0.0),
    surfaceGeometryNormal(input),
    0.0,
    1.0,
    emissive,
    1.0,
    1.0,
    0.0,
    0.0,
  );
}
`;

function buildParamsStructAndUnpackerWgsl(slots: readonly PackedParamSlot[]): string {
  if (slots.length === 0) {
    return /* wgsl */ `
struct ForgeaxCustomSurfaceParams {
  _unused: f32,
};
fn _fx_surface_params() -> ForgeaxCustomSurfaceParams {
  return ForgeaxCustomSurfaceParams(0.0);
}
`;
  }
  const fields: string[] = [];
  const exprs: string[] = [];
  for (const slot of slots) {
    fields.push(`  ${slot.name}: ${slot.wgslType},`);
    const v = `u_mat.extra[${slot.slotIndex}]`;
    if (slot.components === 1) {
      exprs.push(
        slot.kind === 'i32'
          ? `i32(${v}.x)`
          : slot.kind === 'u32'
            ? `u32(max(${v}.x, 0.0))`
            : `${v}.x`,
      );
    } else if (slot.components === 2) {
      exprs.push(`${v}.xy`);
    } else if (slot.components === 3) {
      exprs.push(`${v}.xyz`);
    } else {
      exprs.push(v);
    }
  }
  return /* wgsl */ `
struct ForgeaxCustomSurfaceParams {
${fields.join('\n')}
};
fn _fx_surface_params() -> ForgeaxCustomSurfaceParams {
  return ForgeaxCustomSurfaceParams(
    ${exprs.join(',\n    ')}
  );
}
`;
}

const SURFACE_V1_OBJ_TO_WORLD_VARYINGS = [
  { name: '_fx_o2w0', type: 'vec3<f32>', interpolate: 'flat' as const },
  { name: '_fx_o2w1', type: 'vec3<f32>', interpolate: 'flat' as const },
  { name: '_fx_o2w2', type: 'vec3<f32>', interpolate: 'flat' as const },
] as const;

const SURFACE_V1_OBJ_TO_WORLD_VS_WGSL = /* wgsl */ `  out._fx_o2w0 = c0;
  out._fx_o2w1 = c1;
  out._fx_o2w2 = c2;`;

function buildSurfaceV1FsHookWgsl(usesObjectToWorld: boolean): string {
  const objToWorldExpr = usesObjectToWorld
    ? 'mat3x3<f32>(in._fx_o2w0, in._fx_o2w1, in._fx_o2w2)'
    : `mat3x3<f32>(
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
  )`;
  return /* wgsl */ `
  let _fx_view_dir = normalize(u_view.camera_pos_exposure.xyz - in.world_pos);
  let _fx_uv_fp = vec4<f32>(duv_dx, duv_dy);
  let _fx_obj_to_world = ${objToWorldExpr};
  let _fx_in = SurfaceInput(
    in.local_pos,
    in.world_pos,
    geom_n,
    raw_n,
    in.world_t,
    _fx_view_dir,
    mat_uv,
    mat_uv,
    mat_uv,
    mat_uv,
    mat_uv,
    mat_uv,
    mat_uv,
    mat_uv,
    vec4<f32>(v_col, 1.0),
    is_front,
    _fx_uv_fp,
    _fx_uv_fp,
    _fx_obj_to_world,
    _fx_frame_time,
    0.0,
  );
  let _fx_surf = evaluate_surface(_fx_in);
  base = max(_fx_surf.baseColor, vec3<f32>(0.0));
  let _fx_sn_len = length(_fx_surf.normalWS);
  n = select(n, _fx_surf.normalWS / _fx_sn_len, _fx_sn_len > 1e-5);
  metallic = clamp(_fx_surf.metallic, 0.0, 1.0);
  roughness = clamp(_fx_surf.roughness, 0.045, 1.0);
  emissive = max(_fx_surf.emissive, vec3<f32>(0.0));
  ao = clamp(_fx_surf.occlusion, 0.0, 1.0);
  alpha = clamp(_fx_surf.opacity, 0.0, 1.0);
  if (_fx_surf.alphaClipThreshold > 0.0) {
    alpha_cutoff = _fx_surf.alphaClipThreshold;
  }
`;
}

export function readCustomSurfaceModuleName(asset: MaterialAsset): string | undefined {
  const passes = 'passes' in asset ? asset.passes : undefined;
  const slots = (
    passes?.[0]?.program as { readonly moduleSlots?: Readonly<Record<string, string>> } | undefined
  )?.moduleSlots;
  const surface = slots?.surface;
  if (typeof surface !== 'string' || DEFAULT_STANDARD_SURFACE_MODULES.has(surface)) {
    return undefined;
  }
  return surface;
}

const SPRITE_LIT_SHADER_KEY = 'ecs:sprite-lit';

const SPRITE_LIT_FS_WGSL = /* wgsl */ `
  let _sl_count = min(u_view.light_meta.x, 64u);
  var _sl_lit = vec3<f32>(0.0);
  for (var _sl_i: u32 = 0u; _sl_i < _sl_count; _sl_i = _sl_i + 1u) {
    let _sl_light = s_lights[_sl_i];
    if ((in.light_channels & _sl_light.flags_meta.w) == 0u) {
      continue;
    }
    let _sl_kind = _sl_light.flags_meta.x;
    var _sl_atten = 1.0;
    if (_sl_kind == 1u || _sl_kind == 2u) {
      let _sl_to = _sl_light.position_range.xyz - in.world_pos;
      let _sl_d2 = max(dot(_sl_to, _sl_to), 0.0025);
      let _sl_d = sqrt(_sl_d2);
      let _sl_l = _sl_to / _sl_d;
      let _sl_decay = u_view.light_extra[_sl_i].y;
      _sl_atten = select(1.0 / pow(_sl_d, _sl_decay), 1.0 / _sl_d2, abs(_sl_decay - 2.0) < 1e-4);
      let _sl_rng = _sl_light.position_range.w;
      if (_sl_rng > 0.0 && _sl_rng < 1e8) {
        let _sl_ratio = _sl_d / _sl_rng;
        let _sl_win = clamp(1.0 - _sl_ratio * _sl_ratio * _sl_ratio * _sl_ratio, 0.0, 1.0);
        _sl_atten = _sl_atten * _sl_win * _sl_win;
      }
      if (_sl_kind == 2u) {
        let _sl_sdir = normalize(_sl_light.direction_intensity.xyz);
        let _sl_cos = dot(-_sl_l, _sl_sdir);
        let _sl_outer = _sl_light.color_outer_cos.w;
        let _sl_inner = max(_sl_outer + 0.001, u_view.light_extra[_sl_i].x);
        let _sl_t = clamp((_sl_cos - _sl_outer) / max(_sl_inner - _sl_outer, 1e-4), 0.0, 1.0);
        _sl_atten = _sl_atten * _sl_t * _sl_t * (3.0 - 2.0 * _sl_t);
      }
    }
    _sl_lit = _sl_lit + base * _sl_light.color_outer_cos.rgb * _sl_light.direction_intensity.w * _sl_atten;
  }
  base = clamp(_sl_lit, vec3<f32>(0.0), vec3<f32>(1.0));
  alpha = clamp(tex.a * u_mat.albedo.a * in.tint.a, 0.0, 1.0);
`;

const LEGACY_FS_HELPERS_WGSL = /* wgsl */ `
fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
  return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}
`;

const LEGACY_TBN_HELPER_WGSL = /* wgsl */ `
fn decodeTangentSpaceNormalRg(rg: vec2<f32>) -> vec3<f32> {
  let xy = rg * 2.0 - vec2<f32>(1.0);
  let z = sqrt(max(1.0 - dot(xy, xy), 0.0));
  return normalize(vec3<f32>(xy, z));
}
`;

const LEGACY_SPHERICAL_MAP_HELPER_WGSL = /* wgsl */ `
fn sampleSphericalMap(v: vec3<f32>) -> vec2<f32> {
  let uv = vec2<f32>(atan2(v.z, v.x), asin(clamp(v.y, -1.0, 1.0)));
  return uv * vec2<f32>(0.1591, 0.3183) + 0.5;
}
`;

function readCustomPassModuleName(asset: MaterialAsset): string | undefined {
  const passes = 'passes' in asset ? asset.passes : undefined;
  const mod = passes?.[0]?.program?.module;
  if (typeof mod !== 'string' || mod.length === 0) return undefined;
  if (mod.startsWith('forgeax::') || mod.startsWith('forgeax_material::')) return undefined;
  return mod;
}

function isDefineTruthy(
  defines: Readonly<Record<string, unknown>> | undefined,
  name: string,
): boolean {
  if (defines === undefined || !(name in defines)) return false;
  const val = defines[name];
  return val !== false && val !== 0 && val !== undefined && val !== null && val !== '';
}

function stripPreprocessorIfdefBlocks(
  src: string,
  defines?: Readonly<Record<string, unknown>>,
): string {
  const lines = src.split('\n');
  const out: string[] = [];
  const stack: boolean[] = [];
  for (const line of lines) {
    const t = line.trim();
    if (t.startsWith('#ifdef ')) {
      const active = isDefineTruthy(defines, t.slice(7).trim());
      stack.push((stack[stack.length - 1] ?? true) && active);
      continue;
    }
    if (t.startsWith('#ifndef ')) {
      const active = !isDefineTruthy(defines, t.slice(8).trim());
      stack.push((stack[stack.length - 1] ?? true) && active);
      continue;
    }
    if (t.startsWith('#else')) {
      if (stack.length > 0) {
        const parent = stack.length >= 2 ? (stack[stack.length - 2] ?? true) : true;
        stack[stack.length - 1] = parent && !(stack[stack.length - 1] ?? false);
      }
      continue;
    }
    if (t.startsWith('#endif')) {
      stack.pop();
      continue;
    }
    if (stack.length === 0 || stack[stack.length - 1] === true) out.push(line);
  }
  return out.join('\n');
}

function extractBalancedBlock(
  src: string,
  openIdx: number,
): { readonly body: string; readonly endIdx: number } | undefined {
  let depth = 0;
  for (let i = openIdx; i < src.length; i++) {
    const ch = src[i];
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return { body: src.slice(openIdx + 1, i), endIdx: i + 1 };
    }
  }
  return undefined;
}

const SKIPPED_LEGACY_STRUCTS = new Set(['VsIn', 'VsOut', 'VertexOut', 'MaterialParameters']);

function extractLegacyHelperFunctions(src: string): string {
  const helpers: string[] = [];
  for (const m of src.matchAll(/^\s*const\s+([A-Za-z_][A-Za-z0-9_]*)[^;]*;/gm)) {
    if (m[1] === 'PI') continue;
    helpers.push(m[0].trim());
  }
  for (const m of src.matchAll(/\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{/g)) {
    const name = m[1] ?? '';
    if (SKIPPED_LEGACY_STRUCTS.has(name) || name.includes('X_naga_oil_mod_')) continue;
    const start = m.index ?? 0;
    const brace = src.indexOf('{', start);
    if (brace < 0) continue;
    const block = extractBalancedBlock(src, brace);
    if (block !== undefined) helpers.push(src.slice(start, block.endIdx));
  }
  const fnRe = /\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;
  for (const m of src.matchAll(fnRe)) {
    const name = m[1];
    if (name === 'vs_main' || name === 'fs_main' || name === 'fs_main_hdr') continue;
    const start = m.index ?? 0;
    const brace = src.indexOf('{', start);
    if (brace < 0) continue;
    const block = extractBalancedBlock(src, brace);
    if (block === undefined) continue;
    const fnText = src.slice(start, block.endIdx);
    if (/\b(?:View|Mesh|view|meshes)X_naga_oil_mod_/.test(fnText)) continue;
    helpers.push(fnText);
  }
  return helpers.join('\n');
}

function inferSlotsFromValues(asset: MaterialAsset, body: string): readonly PackedParamSlot[] {
  const explicit = buildParamSlots(asset.parameters);
  if (explicit.length > 0) return explicit;
  const values = asset.values ?? {};
  const seen = new Set<string>();
  const slots: PackedParamSlot[] = [];
  for (const m of body.matchAll(/\bmaterial\.([A-Za-z_][A-Za-z0-9_]*)\b/g)) {
    const name = m[1] ?? '';
    if (name === 'baseColor' || seen.has(name)) continue;
    seen.add(name);
    const val = values[name];
    if (Array.isArray(val) || ArrayBuffer.isView(val)) {
      const len = Math.max(2, Math.min(4, (val as ArrayLike<number>).length));
      slots.push({
        name,
        wgslType: `vec${len}<f32>`,
        slotIndex: slots.length,
        components: len,
        kind: 'f32',
      });
    } else {
      slots.push({ name, wgslType: 'f32', slotIndex: slots.length, components: 1, kind: 'f32' });
    }
  }
  return slots;
}

function rewriteMaterialSlotAccess(src: string, slots: readonly PackedParamSlot[]): string {
  let out = src.replace(/\bmaterial\.baseColor\b/g, 'u_mat.albedo');
  for (const slot of slots) {
    if (slot.name === 'baseColor') continue;
    const accessor =
      slot.components === 1
        ? `u_mat.extra[${slot.slotIndex}].x`
        : slot.components === 2
          ? `u_mat.extra[${slot.slotIndex}].xy`
          : slot.components === 3
            ? `u_mat.extra[${slot.slotIndex}].xyz`
            : `u_mat.extra[${slot.slotIndex}]`;
    out = out.replace(new RegExp(`\\bmaterial\\.${slot.name}\\b`, 'g'), accessor);
  }
  return out;
}

function extractFirstParamName(paramList: string): string {
  const match =
    /^\s*(?:@[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?\s+)*([A-Za-z_][A-Za-z0-9_]*)\s*:/.exec(paramList);
  return match?.[1] ?? 'in';
}

function rewriteLegacyFragmentBody(
  body: string,
  slots: readonly PackedParamSlot[],
  paramName = 'in',
): string {
  const p = paramName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const out = body
    .replace(/\bbaseColorTexture_sampler\b/g, 's_albedo')
    .replace(/\bbaseColorSampler\b/g, 's_albedo')
    .replace(/\bbaseColorTexture\b/g, 't_albedo')
    .replace(/\bnormalTexture_sampler\b/g, 's_albedo')
    .replace(/\bnormalTexture\b/g, 't_normal')
    .replace(/\bheightTexture_sampler\b/g, 's_albedo')
    .replace(/\bheightTexture\b/g, 't_occlusion')
    .replace(
      /\bview(?:X_naga_oil_mod_[A-Za-z0-9_]+)?\.cameraPos\b/g,
      'u_view.camera_pos_exposure.xyz',
    )
    .replace(
      /\bview(?:X_naga_oil_mod_[A-Za-z0-9_]+)?\.viewportWidth\b/g,
      'f32(u_view.light_source_meta.w & 0xffffu)',
    )
    .replace(
      /\bview(?:X_naga_oil_mod_[A-Za-z0-9_]+)?\.viewportHeight\b/g,
      'f32((u_view.light_source_meta.w >> 16u) & 0xffffu)',
    )
    .replace(new RegExp(`\\b${p}\\.baseColorUv\\b`, 'g'), '_fx_bc_uv')
    .replace(new RegExp(`\\b${p}\\.normalUv\\b`, 'g'), '_fx_n_uv')
    .replace(new RegExp(`\\b${p}\\.uv\\b`, 'g'), '_fx_uv')
    .replace(new RegExp(`\\b${p}\\.worldNormal\\b`, 'g'), '_fx_wn')
    .replace(new RegExp(`\\b${p}\\.worldPos\\b`, 'g'), '_fx_wp')
    .replace(new RegExp(`\\b${p}\\.clip\\b`, 'g'), '_fx_clip')
    .replace(new RegExp(`\\b${p}\\.position\\b`, 'g'), '_fx_clip')
    .replace(new RegExp(`\\b${p}\\.tangentViewPos\\b`, 'g'), '_fx_tvp')
    .replace(new RegExp(`\\b${p}\\.tangentFragPos\\b`, 'g'), '_fx_tfp')
    .replace(new RegExp(`\\b${p}\\.tangentLightPos\\b`, 'g'), '_fx_tlp');
  return rewriteMaterialSlotAccess(out, slots);
}

function buildLegacyUvPrelude(rewrittenBody: string, slots: readonly PackedParamSlot[]): string {
  let prelude = '';
  if (/\b_fx_bc_uv\b/.test(rewrittenBody)) {
    const bcSlot = slots.find((s) => s.name === 'baseColorUvTransform');
    const expr =
      bcSlot !== undefined
        ? `_fx_uv * u_mat.extra[${bcSlot.slotIndex}].zw + u_mat.extra[${bcSlot.slotIndex}].xy`
        : '_fx_uv';
    prelude += `  let _fx_bc_uv = ${expr};\n`;
  }
  if (/\b_fx_n_uv\b/.test(rewrittenBody)) {
    const nSlot = slots.find((s) => s.name === 'normalUvTransform');
    const expr =
      nSlot !== undefined
        ? `_fx_uv * u_mat.extra[${nSlot.slotIndex}].zw + u_mat.extra[${nSlot.slotIndex}].xy`
        : '_fx_uv';
    prelude += `  let _fx_n_uv = ${expr};\n`;
  }
  return prelude;
}

interface LegacyCustomVertexInfo {
  readonly helperWgsl: string;
  readonly vsClipOverrideWgsl: string;
}

function rewriteCustomVertexParams(body: string, paramList: string): string {
  if (!paramList.includes('@location(')) {
    const paramName = extractFirstParamName(paramList);
    const p = paramName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    return body
      .replace(new RegExp(`\\b${p}\\.pos\\b`, 'g'), '_fx_vs_pos')
      .replace(new RegExp(`\\b${p}\\.normal\\b`, 'g'), '_fx_vs_normal')
      .replace(new RegExp(`\\b${p}\\.uv\\b`, 'g'), '_fx_vs_uv');
  }
  let out = body;
  for (const m of paramList.matchAll(
    /@location\s*\(\s*(\d+)\s*\)\s*([A-Za-z_][A-Za-z0-9_]*)\s*:/g,
  )) {
    const loc = Number(m[1]);
    const name = m[2];
    if (name === undefined) continue;
    const replacement =
      loc === 0 ? '_fx_vs_pos' : loc === 1 ? '_fx_vs_normal' : loc === 2 ? '_fx_vs_uv' : undefined;
    if (replacement === undefined) continue;
    const esc = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    out = out.replace(new RegExp(`(?<!\\.)\\b${esc}\\b`, 'g'), replacement);
  }
  return out;
}

function extractBalancedParens(
  src: string,
  openIdx: number,
): { readonly body: string; readonly endIdx: number } | undefined {
  let depth = 0;
  for (let i = openIdx; i < src.length; i++) {
    const ch = src[i];
    if (ch === '(') depth++;
    else if (ch === ')') {
      depth--;
      if (depth === 0) return { body: src.slice(openIdx + 1, i), endIdx: i + 1 };
    }
  }
  return undefined;
}

function extractCustomClipVertex(
  cleaned: string,
  slots: readonly PackedParamSlot[],
): LegacyCustomVertexInfo | undefined {
  const vsHead = /@vertex\s+fn\s+vs_main\s*\(/.exec(cleaned);
  if (vsHead === null) return undefined;
  const params = extractBalancedParens(cleaned, vsHead.index + vsHead[0].length - 1);
  if (params === undefined) return undefined;
  const tailMatch = /^\s*->\s*([A-Za-z_][A-Za-z0-9_]*)[^{]*\{/.exec(cleaned.slice(params.endIdx));
  if (tailMatch === null) return undefined;
  const braceIdx = params.endIdx + tailMatch[0].length - 1;
  const vsBlock = extractBalancedBlock(cleaned, braceIdx);
  if (vsBlock === undefined) return undefined;
  // Standard camera-projected vertex shaders already match kernelPbrVertex; only override
  // clip-space / fullscreen vertex shaders that bypass view/mesh transforms.
  if (/\b(?:worldViewProj|viewProj|meshes(?:X_naga_oil_mod_[A-Za-z0-9_]+)?)\b/.test(vsBlock.body)) {
    return undefined;
  }
  const returnType = tailMatch[1] ?? 'VsOut';
  const positionOnly = returnType === 'VertexOut';
  const rewrittenBody = rewriteCustomVertexParams(
    rewriteMaterialSlotAccess(vsBlock.body, slots).replace(
      new RegExp(`\\b${returnType}\\b`, 'g'),
      '_FxLegacyVsOut',
    ),
    params.body,
  );
  if (positionOnly) {
    return {
      helperWgsl: `struct _FxLegacyVsOut {\n  position: vec4<f32>,\n};\nfn _fx_legacy_vs(_fx_vs_pos: vec3<f32>, _fx_vs_normal: vec3<f32>, _fx_vs_uv: vec2<f32>) -> _FxLegacyVsOut {\n${rewrittenBody}\n}\n`,
      vsClipOverrideWgsl:
        '  let _fx_lvs = _fx_legacy_vs(pos, normal, uv);\n  out.pos = _fx_lvs.position;',
    };
  }
  return {
    helperWgsl: `struct _FxLegacyVsOut {\n  clip: vec4<f32>,\n  uv: vec2<f32>,\n};\nfn _fx_legacy_vs(_fx_vs_pos: vec3<f32>, _fx_vs_normal: vec3<f32>, _fx_vs_uv: vec2<f32>) -> _FxLegacyVsOut {\n${rewrittenBody}\n}\n`,
    vsClipOverrideWgsl:
      '  let _fx_lvs = _fx_legacy_vs(pos, normal, uv);\n  out.pos = _fx_lvs.clip;\n  out.uv = _fx_lvs.uv;',
  };
}

function buildLegacyShaderRenderOptions(renderState: MaterialRenderState | undefined): {
  readonly options: KernelStandardCustomShaderOptions;
  readonly stateSig: string;
} {
  if (renderState === undefined) {
    return {
      options: { vertexEntryPoint: 'vs_main', fragmentEntryPoint: 'fs_main' },
      stateSig: '',
    };
  }
  const cullMode = renderState.cullMode;
  const blendState = renderState.blend as GPUBlendState | undefined;
  const hasDepth =
    renderState.depthCompare !== undefined || renderState.depthWriteEnabled !== undefined;
  const depthStencil = hasDepth
    ? {
        format: 'depth32float' as const,
        ...(renderState.depthCompare === undefined
          ? {}
          : { depthCompare: renderState.depthCompare }),
        ...(renderState.depthWriteEnabled === undefined
          ? {}
          : { depthWriteEnabled: renderState.depthWriteEnabled }),
      }
    : undefined;
  const stateSig = [
    cullMode ?? '',
    blendState !== undefined ? JSON.stringify(blendState) : '',
    renderState.depthCompare ?? '',
    renderState.depthWriteEnabled === undefined ? '' : String(renderState.depthWriteEnabled),
  ].join(':');
  return {
    options: {
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      ...(cullMode === undefined ? {} : { cullMode }),
      ...(blendState === undefined ? {} : { blendState }),
      ...(depthStencil === undefined ? {} : { depthStencil }),
    },
    stateSig,
  };
}

const STANDARD_GROUP1_LAYOUT: readonly KernelCustomMaterialLayoutEntry[] = [
  { binding: 1, visibility: 'fragment', kind: 'texture-2d' },
  { binding: 2, visibility: 'fragment', kind: 'sampler-filtering' },
  { binding: 3, visibility: 'fragment', kind: 'texture-2d' },
  { binding: 4, visibility: 'fragment', kind: 'texture-2d' },
  { binding: 5, visibility: 'fragment', kind: 'texture-2d' },
  { binding: 6, visibility: 'fragment', kind: 'texture-2d' },
];

interface ExtraTextureParamLayout {
  readonly params: readonly CustomTextureParamBinding[];
  readonly wgsl: string;
  readonly layout: readonly KernelCustomMaterialLayoutEntry[];
  readonly sig: string;
}

const BUILTIN_2D_TEXTURE_PARAMS = new Set(['baseColorTexture', 'normalTexture', 'heightTexture']);

function classifyExtraTextureParam(
  type: string,
  name: string,
):
  | {
      readonly wgslType: string;
      readonly layoutKind: KernelCustomMaterialLayoutEntry['kind'];
      readonly cubeView?: boolean;
    }
  | undefined {
  if (type === 'texture' && !BUILTIN_2D_TEXTURE_PARAMS.has(name)) {
    return { wgslType: 'texture_2d<f32>', layoutKind: 'texture-2d' };
  }
  if (type === 'texture_3d') return { wgslType: 'texture_3d<f32>', layoutKind: 'texture-3d' };
  if (type === 'texture_2d_array') {
    return { wgslType: 'texture_2d_array<f32>', layoutKind: 'texture-2d-array' };
  }
  if (type === 'texture_cube') {
    return { wgslType: 'texture_cube<f32>', layoutKind: 'texture-cube', cubeView: true };
  }
  return undefined;
}

function buildExtraTextureParamLayout(
  parameters: readonly MaterialParameter[] | undefined,
): ExtraTextureParamLayout | undefined {
  if (parameters === undefined || parameters.length === 0) return undefined;
  const params: CustomTextureParamBinding[] = [];
  const wgslLines: string[] = [];
  const layout: KernelCustomMaterialLayoutEntry[] = [...STANDARD_GROUP1_LAYOUT];
  let nextBinding = 7;
  for (const param of parameters) {
    const info = classifyExtraTextureParam(param.type, param.name);
    if (info === undefined) continue;
    const texBinding = nextBinding++;
    const smpBinding = nextBinding++;
    params.push({
      binding: texBinding,
      name: param.name,
      ...(info.cubeView === true ? { cubeView: true } : {}),
    });
    wgslLines.push(`@group(1) @binding(${texBinding}) var ${param.name}: ${info.wgslType};`);
    wgslLines.push(`@group(1) @binding(${smpBinding}) var ${param.name}_sampler: sampler;`);
    layout.push({ binding: texBinding, visibility: 'fragment', kind: info.layoutKind });
    layout.push({ binding: smpBinding, visibility: 'fragment', kind: 'sampler-filtering' });
  }
  if (params.length === 0) return undefined;
  return {
    params,
    wgsl: wgslLines.join('\n'),
    layout,
    sig: params.map((p) => `${p.name}@${p.binding}`).join(','),
  };
}

function stripNagaOilParamSuffixes(
  src: string,
  extraTex: ExtraTextureParamLayout | undefined,
): string {
  let out = src.replace(/\bmaterialX_naga_oil_mod_[A-Za-z0-9_]+\b/g, 'material');
  if (extraTex !== undefined) {
    for (const p of extraTex.params) {
      const esc = p.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      out = out
        .replace(
          new RegExp(`\\b${esc}_samplerX_naga_oil_mod_[A-Za-z0-9_]+\\b`, 'g'),
          `${p.name}_sampler`,
        )
        .replace(new RegExp(`\\b${esc}X_naga_oil_mod_[A-Za-z0-9_]+\\b`, 'g'), p.name);
    }
  }
  return out;
}

function buildLegacyModuleFullWgsl(input: {
  readonly strippedHelpers: string;
  readonly strippedBody: string;
  readonly slots: readonly PackedParamSlot[];
  readonly fsParamName: string;
  readonly extraVec4Count: number;
  readonly extraTex: ExtraTextureParamLayout | undefined;
  readonly customVertex: LegacyCustomVertexInfo | undefined;
}): string {
  const rewrittenHelpers = rewriteLegacyFragmentBody(
    input.strippedHelpers,
    input.slots,
    input.fsParamName,
  ).replace(
    /textureSample\s*\(\s*t_occlusion\s*,\s*s_albedo\s*,\s*([^)]+)\)/g,
    'textureSampleLevel(t_occlusion, s_albedo, $1, 0.0)',
  );
  const rewrittenBody = rewriteLegacyFragmentBody(
    input.strippedBody,
    input.slots,
    input.fsParamName,
  ).replace(
    /textureSample\s*\(\s*t_normal\s*,\s*s_albedo\s*,\s*([^)]+)\)/g,
    'textureSampleLevel(t_normal, s_albedo, $1, 0.0)',
  );
  const needsSchlick = /\bf_schlick\b/.test(rewrittenBody);
  const needsTbn = /\bdecodeTangentSpaceNormalRg\b/.test(rewrittenBody);
  const needsSphericalMap =
    (/\bsampleSphericalMap\b/.test(rewrittenHelpers) ||
      /\bsampleSphericalMap\b/.test(rewrittenBody)) &&
    !/\bfn\s+sampleSphericalMap\b/.test(rewrittenHelpers);
  const needsTangentSpace = /\b_fx_tvp\b|\b_fx_tfp\b|\b_fx_tlp\b/.test(rewrittenBody);
  const tangentPrelude = needsTangentSpace
    ? `  let _fx_tn = normalize(_fx_wn);
  let _fx_tt = normalize(_fx_wt.xyz);
  let _fx_tb = cross(_fx_tn, _fx_tt) * _fx_wt.w;
  let _fx_w2t = transpose(mat3x3<f32>(_fx_tt, _fx_tb, _fx_tn));
  let _fx_tvp = _fx_w2t * u_view.camera_pos_exposure.xyz;
  let _fx_tfp = _fx_w2t * _fx_wp;
  let _fx_tlp = _fx_w2t * LIGHT_POS;\n`
    : '';
  const uvPrelude = buildLegacyUvPrelude(rewrittenBody, input.slots);
  const vsHelper = input.customVertex?.helperWgsl ?? '';
  const helperWgsl = `${needsSchlick ? LEGACY_FS_HELPERS_WGSL : ''}${needsTbn ? LEGACY_TBN_HELPER_WGSL : ''}${needsSphericalMap ? LEGACY_SPHERICAL_MAP_HELPER_WGSL : ''}\n${rewrittenHelpers}\n${vsHelper}fn _fx_legacy_fs(_fx_uv: vec2<f32>, _fx_wn: vec3<f32>, _fx_wp: vec3<f32>, _fx_clip: vec4<f32>, _fx_wt: vec4<f32>) -> vec4<f32> {\n${uvPrelude}${tangentPrelude}${rewrittenBody}\n}`;
  return buildKernel4BglCustomSurfaceWgsl({
    skinned: false,
    extraVec4Count: input.extraVec4Count,
    unlit: true,
    ...(input.extraTex === undefined ? {} : { extraGroup1BindingsWgsl: input.extraTex.wgsl }),
    helperWgsl,
    ...(input.customVertex === undefined
      ? {}
      : { vsClipOverrideWgsl: input.customVertex.vsClipOverrideWgsl }),
    fsSurfaceWgsl: `
  let _fx_out = _fx_legacy_fs(mat_uv, normalize(in.world_n), in.world_pos, in.pos, in.world_t);
  base = _fx_out.rgb;
  alpha = clamp(_fx_out.a, 0.0, 1.0);
`,
  });
}

/**
 * Compiles and caches custom WGSL `surfaceModule` materials on `KernelSceneSource`.
 */
export class EcsCustomSurfaceSync {
  private readonly compiledShaders = new Map<string, KernelResourceKey>();
  private readonly shaderSlots = new Map<KernelResourceKey, readonly PackedParamSlot[]>();
  private readonly shaderTimeSlots = new Map<KernelResourceKey, number>();
  private spriteLitRegistered = false;

  getTimeSlot(customShaderKey: KernelResourceKey): number | undefined {
    return this.shaderTimeSlots.get(customShaderKey);
  }

  repackExtraParams(
    customShaderKey: KernelResourceKey,
    values: Readonly<Record<string, MaterialValue | null | undefined>>,
    elapsedSeconds = 0,
  ): Float32Array | undefined {
    const slots = this.shaderSlots.get(customShaderKey);
    const timeSlot = this.shaderTimeSlots.get(customShaderKey);
    if ((slots === undefined || slots.length === 0) && timeSlot === undefined) return undefined;
    const base = slots ?? [];
    const vec4Count =
      timeSlot !== undefined ? Math.max(base.length, timeSlot + 1) : Math.max(1, base.length);
    const packed = packParamValues(base, values);
    if (timeSlot === undefined) return packed;
    const out = new Float32Array(vec4Count * 4);
    out.set(packed.subarray(0, Math.min(packed.length, out.length)));
    out[timeSlot * 4] = elapsedSeconds;
    return out;
  }

  ensureSpriteLitShader(source: KernelSceneSource): KernelResourceKey | undefined {
    if (this.spriteLitRegistered) return SPRITE_LIT_SHADER_KEY;
    const wgsl = buildKernel4BglCustomSurfaceWgsl({
      skinned: false,
      extraVec4Count: 0,
      unlit: true,
      fsSurfaceWgsl: SPRITE_LIT_FS_WGSL,
    });
    const res = source.registerCustomShader(SPRITE_LIT_SHADER_KEY, wgsl, {
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      blendMode: 'alpha',
      cullMode: 'none',
    });
    if (!res.ok) return undefined;
    this.spriteLitRegistered = true;
    return SPRITE_LIT_SHADER_KEY;
  }

  resolve(
    source: KernelSceneSource,
    asset: MaterialAsset,
    shaderRegistry: ShaderSourceProviderLike | undefined,
    fallbackShaderRegistry?: ShaderSourceProviderLike | undefined,
    cookedArtifactKey?: string | undefined,
    elapsedSeconds = 0,
  ): CustomSurfaceResolution | undefined {
    if (isSingleLayerMediumMaterialAsset(asset)) {
      const mediumModule = readSingleLayerMediumModuleName(asset);
      if (mediumModule !== undefined) {
        return (
          this.resolveMediumSurfaceModule(
            source,
            asset,
            mediumModule,
            shaderRegistry,
            elapsedSeconds,
          ) ??
          (fallbackShaderRegistry === undefined
            ? undefined
            : this.resolveMediumSurfaceModule(
                source,
                asset,
                mediumModule,
                fallbackShaderRegistry,
                elapsedSeconds,
              ))
        );
      }
    }
    const surfaceModule = readCustomSurfaceModuleName(asset);
    if (surfaceModule !== undefined) {
      return (
        this.resolveSurfaceModule(source, asset, surfaceModule, shaderRegistry, elapsedSeconds) ??
        (fallbackShaderRegistry === undefined
          ? undefined
          : this.resolveSurfaceModule(
              source,
              asset,
              surfaceModule,
              fallbackShaderRegistry,
              elapsedSeconds,
            ))
      );
    }
    const legacyModule = readCustomPassModuleName(asset);
    if (legacyModule !== undefined) {
      return (
        this.resolveLegacyModule(source, asset, legacyModule, shaderRegistry, cookedArtifactKey) ??
        (fallbackShaderRegistry === undefined
          ? undefined
          : this.resolveLegacyModule(
              source,
              asset,
              legacyModule,
              fallbackShaderRegistry,
              cookedArtifactKey,
            ))
      );
    }
    return undefined;
  }

  private resolveMediumSurfaceModule(
    source: KernelSceneSource,
    asset: MaterialAsset,
    surfaceModule: string,
    shaderRegistry: ShaderSourceProviderLike | undefined,
    elapsedSeconds: number,
  ): CustomSurfaceResolution | undefined {
    const rawWgsl = resolveSurfaceModuleWgsl(surfaceModule, shaderRegistry);
    if (rawWgsl === undefined) return undefined;

    const slots = buildParamSlots(asset.parameters);
    const extraTex = buildExtraTextureParamLayout(asset.parameters);
    const usesTime = /\bframeTime\b/.test(rawWgsl);
    const timeSlot = usesTime ? slots.length : undefined;
    const extraVec4Count = Math.max(1, slots.length + (usesTime ? 1 : 0));
    const isV2 = rawWgsl.includes('single_layer_medium_surface_v2');
    const sig = `medium:${surfaceModule}|v:${isV2 ? 2 : 1}|s:${slots.map((s) => `${s.name}:${s.wgslType}`).join(',')}|t:${extraTex?.sig ?? ''}|tm:${Number(usesTime)}`;
    let shaderKey = this.compiledShaders.get(sig);
    if (shaderKey === undefined) {
      const cleaned = rewriteMaterialParamAccess(stripModuleDirectives(rawWgsl));
      const dynStub = buildMediumDynamicInputStubWgsl(asset, cleaned);
      const helperBodyWgsl = `${buildParamsStructAndUnpackerWgsl(slots)}\n${dynStub}${cleaned}`;
      const fullWgsl = buildKernel4BglCustomSurfaceWgsl(
        buildSingleLayerMedium4BglOptions({
          isV2,
          extraVec4Count,
          timeExpr: timeSlot !== undefined ? `u_mat.extra[${timeSlot}].x` : '0.0',
          helperBodyWgsl,
          extraGroup1BindingsWgsl: extraTex?.wgsl,
        }),
      );
      const key = `ecs.medium:${sig}`;
      const reg = source.registerCustomShader(key, fullWgsl, {
        vertexEntryPoint: 'vs_main',
        fragmentEntryPoint: 'fs_main',
        blendMode: 'alpha',
        ...(extraTex === undefined ? {} : { customMaterialLayout: extraTex.layout }),
      });
      if (!reg.ok) return undefined;
      shaderKey = key;
      this.compiledShaders.set(sig, shaderKey);
      this.shaderSlots.set(shaderKey, slots);
      if (timeSlot !== undefined) this.shaderTimeSlots.set(shaderKey, timeSlot);
    }

    const extraParams =
      this.repackExtraParams(shaderKey, asset.values ?? {}, elapsedSeconds) ??
      packParamValues(slots, asset.values ?? {});
    return {
      customShaderKey: shaderKey,
      extraParams,
      requiresSceneBackdrop: true,
      ...(extraTex === undefined ? {} : { customTextureParams: extraTex.params }),
    };
  }

  private resolveSurfaceModule(
    source: KernelSceneSource,
    asset: MaterialAsset,
    surfaceModule: string,
    shaderRegistry: ShaderSourceProviderLike | undefined,
    elapsedSeconds: number,
  ): CustomSurfaceResolution | undefined {
    const rawWgsl = resolveSurfaceModuleWgsl(surfaceModule, shaderRegistry);
    if (rawWgsl === undefined) return undefined;

    const slots = buildParamSlots(asset.parameters);
    const extraTex = buildExtraTextureParamLayout(asset.parameters);
    const usesTime = /\bframeTime\b/.test(rawWgsl);
    const usesObjectToWorld = /\bobjectToWorld\b/.test(rawWgsl);
    const renderState = 'passes' in asset ? asset.passes?.[0]?.renderState : undefined;
    const { options: baseShaderOpts, stateSig } = buildLegacyShaderRenderOptions(renderState);
    const timeSlot = usesTime ? slots.length : undefined;
    const extraVec4Count = Math.max(1, slots.length + (usesTime ? 1 : 0));
    const { hasPhysicalExt, hasAlphaDiscard } = detectCustomSurfaceCaps(
      asset.values ?? {},
      renderState,
      rawWgsl,
    );
    const sig = `${surfaceModule}|${slots.map((s) => `${s.name}:${s.wgslType}`).join(',')}|t:${extraTex?.sig ?? ''}|tm:${Number(usesTime)}|o2w:${Number(usesObjectToWorld)}|pe:${Number(hasPhysicalExt)}|ad:${Number(hasAlphaDiscard)}|r:${stateSig}`;
    let shaderKey = this.compiledShaders.get(sig);
    if (shaderKey === undefined) {
      const cleaned = rewriteMaterialParamAccess(stripModuleDirectives(rawWgsl));
      const helperWgsl = `${SURFACE_V1_PREAMBLE_WGSL}\n${buildParamsStructAndUnpackerWgsl(slots)}\n${cleaned}`;
      const timeLet = `  let _fx_frame_time = ${timeSlot !== undefined ? `u_mat.extra[${timeSlot}].x` : '0.0'};\n`;
      const customSurface = {
        skinned: false,
        extraVec4Count,
        ...(usesObjectToWorld
          ? {
              extraVaryings: SURFACE_V1_OBJ_TO_WORLD_VARYINGS,
              vsExtraVaryingsWgsl: SURFACE_V1_OBJ_TO_WORLD_VS_WGSL,
            }
          : {}),
        ...(extraTex === undefined ? {} : { extraGroup1BindingsWgsl: extraTex.wgsl }),
        helperWgsl,
        fsSurfaceWgsl: timeLet + buildSurfaceV1FsHookWgsl(usesObjectToWorld),
        skipStandardTextureSamples: true,
        allowPhysicalExt: hasPhysicalExt,
        allowDiscard: hasAlphaDiscard,
      };
      const fullWgsl = buildKernel4BglCustomSurfaceWgsl(customSurface);
      const key = `ecs.surface:${sig}`;
      const reg = source.registerCustomShader(key, fullWgsl, {
        ...baseShaderOpts,
        ...(extraTex === undefined ? {} : { customMaterialLayout: extraTex.layout }),
        customSurface,
      });
      if (!reg.ok) return undefined;
      shaderKey = key;
      this.compiledShaders.set(sig, shaderKey);
      this.shaderSlots.set(shaderKey, slots);
      if (timeSlot !== undefined) this.shaderTimeSlots.set(shaderKey, timeSlot);
    }

    const extraParams =
      this.repackExtraParams(shaderKey, asset.values ?? {}, elapsedSeconds) ??
      packParamValues(slots, asset.values ?? {});
    return {
      customShaderKey: shaderKey,
      extraParams,
      ...(extraTex === undefined ? {} : { customTextureParams: extraTex.params }),
    };
  }

  private resolveLegacyModule(
    source: KernelSceneSource,
    asset: MaterialAsset,
    moduleName: string,
    shaderRegistry: ShaderSourceProviderLike | undefined,
    cookedArtifactKey?: string | undefined,
  ): CustomSurfaceResolution | undefined {
    const defines = readProgramDefines(asset);
    const definesKey = buildDefinesKey(defines);
    const rawWgsl =
      resolveSurfaceModuleWgsl(moduleName, shaderRegistry, definesKey) ??
      (cookedArtifactKey === undefined
        ? undefined
        : resolveSurfaceModuleWgsl(cookedArtifactKey, shaderRegistry, definesKey));
    if (rawWgsl === undefined) return undefined;
    const cleaned = stripPreprocessorIfdefBlocks(stripModuleDirectives(rawWgsl), defines);
    const fsMatch = /@fragment\s+fn\s+fs_main\s*\(([^)]*)\)\s*->[^{]*\{/.exec(cleaned);
    if (fsMatch === null) return undefined;
    const braceIdx = fsMatch.index + fsMatch[0].length - 1;
    const fsBlock = extractBalancedBlock(cleaned, braceIdx);
    if (fsBlock === undefined) return undefined;

    const fsParamName = extractFirstParamName(fsMatch[1] ?? '');
    const rawHelpers = extractLegacyHelperFunctions(cleaned);
    const extraTex = buildExtraTextureParamLayout(asset.parameters);
    const strippedBody = stripNagaOilParamSuffixes(fsBlock.body, extraTex);
    const strippedHelpers = stripNagaOilParamSuffixes(rawHelpers, extraTex);
    const slots = inferSlotsFromValues(asset, `${strippedHelpers}\n${strippedBody}`);
    const customVertex = extractCustomClipVertex(cleaned, slots);
    const renderState = 'passes' in asset ? asset.passes?.[0]?.renderState : undefined;
    const { options: baseShaderOpts, stateSig } = buildLegacyShaderRenderOptions(renderState);
    const shaderOpts: KernelStandardCustomShaderOptions =
      extraTex === undefined
        ? baseShaderOpts
        : { ...baseShaderOpts, customMaterialLayout: extraTex.layout };
    const extraVec4Count = Math.max(1, slots.length);
    const sig = `legacy:${moduleName}|d:${definesKey}|s:${slots.map((s) => `${s.name}:${s.wgslType}`).join(',')}|t:${extraTex?.sig ?? ''}|r:${stateSig}`;
    let shaderKey = this.compiledShaders.get(sig);
    if (shaderKey === undefined) {
      const fullWgsl = buildLegacyModuleFullWgsl({
        strippedHelpers,
        strippedBody,
        slots,
        fsParamName,
        extraVec4Count,
        extraTex,
        customVertex,
      });
      const key = `ecs.legacy:${sig}`;
      const reg = source.registerCustomShader(key, fullWgsl, shaderOpts);
      if (!reg.ok) return undefined;
      shaderKey = key;
      this.compiledShaders.set(sig, shaderKey);
      this.shaderSlots.set(shaderKey, slots);
    }

    const extraParams = packParamValues(slots, asset.values ?? {});
    const hasBlend = renderState?.blend !== undefined && renderState.blend !== null;
    return {
      customShaderKey: shaderKey,
      extraParams,
      ...(hasBlend ? {} : { preserveAuthoredAlpha: true }),
      ...(extraTex === undefined ? {} : { customTextureParams: extraTex.params }),
    };
  }

  clear(): void {
    this.compiledShaders.clear();
    this.shaderSlots.clear();
    this.shaderTimeSlots.clear();
    this.spriteLitRegistered = false;
  }
}
