import type {
  KernelStandardCameraInput,
  KernelStandardFogInput,
  KernelStandardLightInput,
  KernelSurfaceMaterialInput,
} from './types.js';

// Shared shader programs and vertex input layouts for the desktop and Standard pipelines.

// Each pipeline owns its descriptor arrays, including the public Standard layouts.
export function standardVertexLayout(): readonly GPUVertexBufferLayout[] {
  return [
    {
      arrayStride: 48,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 3, offset: 32, format: 'float32x4' },
      ],
    },
  ];
}

export function skinnedVertexLayout(): readonly GPUVertexBufferLayout[] {
  return [
    {
      arrayStride: 80,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 3, offset: 32, format: 'float32x4' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
        { shaderLocation: 5, offset: 64, format: 'float32x4' },
      ],
    },
  ];
}

export function debugLineVertexLayout(): readonly GPUVertexBufferLayout[] {
  return [
    {
      arrayStride: 28,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x4' },
      ],
    },
  ];
}

export const KERNEL_FULLSCREEN_OUTPUT = /* wgsl */ `struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};`;

export const KERNEL_FULLSCREEN_VERTEX = /* wgsl */ `@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  var uv = array<vec2<f32>, 3>(vec2(0.0, 1.0), vec2(2.0, 1.0), vec2(0.0, -1.0));
  var o: VsOut;
  o.pos = vec4<f32>(p[idx], 0.0, 1.0);
  o.uv = uv[idx];
  return o;
}`;

export const KERNEL_FULLSCREEN_TRIANGLE = /* wgsl */ `${KERNEL_FULLSCREEN_OUTPUT}
${KERNEL_FULLSCREEN_VERTEX}`;

const KERNEL_VIEW_FIELDS = /* wgsl */ `  view_proj: mat4x4<f32>,
  cascade_vp: array<mat4x4<f32>, 4>,
  cascade_splits: vec4<f32>,
  cascade_atlas_rect: array<vec4<f32>, 4>,
  camera_pos_exposure: vec4<f32>,
  sky_color_intensity: vec4<f32>,
  ground_color_bias: vec4<f32>,
  light_meta: vec4<u32>,
  shadow_atlas_meta: vec4<f32>,
  fog_params0: vec4<f32>,
  fog_params1: vec4<f32>,
  fog_params2: vec4<f32>,`;

export function fogModeToCode(mode: KernelStandardFogInput['mode'] | undefined): number {
  if (mode === 'exp') return 1;
  if (mode === 'exp2') return 2;
  return mode === 'linear' ? 3 : 0;
}

/** CPU writer for the shared prefix of both ViewUniform shader layouts. */
export class KernelViewUniform {
  readonly f32: Float32Array;
  private readonly u32: Uint32Array;
  readonly bytes: Uint8Array;

  constructor(byteLength: number) {
    const buffer = new ArrayBuffer(byteLength);
    this.f32 = new Float32Array(buffer);
    this.u32 = new Uint32Array(buffer);
    this.bytes = new Uint8Array(buffer);
  }

  begin(camera: Pick<KernelStandardCameraInput, 'viewProj' | 'position' | 'exposure'>): void {
    const f = this.f32;
    f.fill(0);
    f.set(camera.viewProj);
    f[100] = camera.position[0];
    f[101] = camera.position[1];
    f[102] = camera.position[2];
    f[103] = camera.exposure ?? 1;
  }

  cascade(index: number, vp: Float32Array | undefined): void {
    const base = 16 + index * 16;
    if (vp) this.f32.set(vp, base);
    else this.f32[base] = this.f32[base + 5] = this.f32[base + 10] = this.f32[base + 15] = 1;
  }

  cascadeSplits(
    shadowLight: KernelStandardLightInput | undefined,
    camera?: KernelStandardCameraInput | undefined,
  ): void {
    const f = this.f32;
    const camNear = Math.max(0.01, camera?.near ?? 0.1);
    const camFar = Math.max(camNear + 1, camera?.far ?? 1000);
    const nearSplit = Math.max(camNear, shadowLight?.shadowNear ?? camNear);
    const maxDist = Math.min(Math.max(nearSplit + 1, shadowLight?.shadowDistance ?? 24), camFar);
    const splitLambda = shadowLight?.splitLambda;
    const cascadeCount = Math.max(1, Math.min(4, shadowLight?.cascadeCount ?? 4));
    for (let c = 0; c < 3; c++) {
      const frac = Math.min(1, (c + 1) / cascadeCount);
      if (splitLambda !== undefined && Number.isFinite(splitLambda)) {
        const lam = Math.max(0, Math.min(1, splitLambda));
        const logSplit = nearSplit * (maxDist / nearSplit) ** frac;
        const uniSplit = nearSplit + frac * (maxDist - nearSplit);
        f[80 + c] = lam * logSplit + (1 - lam) * uniSplit;
      } else {
        f[80 + c] = maxDist * frac;
      }
    }
    f[83] = Math.max(0, Math.min(0.5, shadowLight?.cascadeBlend ?? 0));
  }

  atlas(tiled: boolean, inverseSize: number, z: number, w: number): void {
    const f = this.f32;
    for (let c = 0; c < 4; c++) {
      const base = 84 + c * 4;
      f[base] = tiled ? (c & 1) * 0.5 : 0;
      f[base + 1] = tiled ? (c >> 1) * 0.5 : 0;
      f[base + 2] = tiled ? 0.5 : 1;
      f[base + 3] = tiled ? 0.5 : 1;
    }
    f[116] = f[117] = inverseSize;
    f[118] = z;
    f[119] = w;
  }

  atlasGrid(cols: number, rows: number, invW: number, invH: number): void {
    const f = this.f32;
    const cSafe = Math.max(1, cols);
    const rSafe = Math.max(1, rows);
    const wScale = 1 / cSafe;
    const hScale = 1 / rSafe;
    for (let c = 0; c < 4; c++) {
      const base = 84 + c * 4;
      f[base] = (c % cSafe) * wScale;
      f[base + 1] = Math.floor(c / cSafe) * hScale;
      f[base + 2] = wScale;
      f[base + 3] = hScale;
    }
    f[116] = invW;
    f[117] = invH;
    f[118] = cSafe;
    f[119] = rSafe;
  }

  skylight(
    sky: readonly [number, number, number],
    intensity: number,
    ground: readonly [number, number, number],
    bias: number,
    direction: readonly [number, number, number] = [0, 1, 0],
  ): void {
    const f = this.f32;
    f[104] = sky[0];
    f[105] = sky[1];
    f[106] = sky[2];
    f[107] = intensity;
    f[108] = ground[0];
    f[109] = ground[1];
    f[110] = ground[2];
    f[111] = bias;
    f[129] = direction[0];
    f[130] = direction[1];
    f[131] = direction[2];
  }

  lights(count: number, shadow: boolean, shadowIndex: number, cascadeCount: number): void {
    this.u32[112] = count;
    this.u32[113] = shadow ? 1 : 0;
    this.u32[114] = shadowIndex;
    this.u32[115] = cascadeCount;
  }

  fog(fog?: KernelStandardFogInput): void {
    const f = this.f32;
    f[120] = fog?.color[0] ?? 0;
    f[121] = fog?.color[1] ?? 0;
    f[122] = fog?.color[2] ?? 0;
    f[123] = fogModeToCode(fog?.mode);
    f[124] = fog?.density ?? 0.02;
    f[125] = fog?.heightFalloff ?? 0;
    f[126] = fog?.near ?? 10;
    f[127] = fog?.far ?? 100;
    f[128] = fog?.maxOpacity ?? 1;
  }
}

export const KERNEL_STANDARD_VIEW_UNIFORM = /* wgsl */ `struct ViewUniform {
${KERNEL_VIEW_FIELDS}
  clip_plane: vec4<f32>,
  env_meta: vec4<f32>,
  point_shadows: array<vec4<f32>, 4>,
  view_mat: mat4x4<f32>,
  clip_plane1: vec4<f32>,
  clip_meta: vec4<f32>,
  view_flags: vec4<u32>,
  point_shadow_bias: vec4<f32>,
};`;

export const KERNEL_SCENE_OBJECT = /* wgsl */ `struct SceneObjectGpu {
  world: mat4x4<f32>,
  params0: vec4<f32>,
  params1: vec4<f32>,
};`;

function writeKernelPhysicalUniform(out: Float32Array, input: KernelSurfaceMaterialInput): void {
  out[15] = input.sheen ?? 0;
  if (out.length < 32) return;
  out[24] = input.clearcoat ?? 0;
  out[25] = input.clearcoatRoughness ?? 0;
  out[26] = input.sheenRoughness ?? 1;
  out[27] = input.ior ?? 1.5;
  out[28] = input.sheenColor?.[0] ?? 0;
  out[29] = input.sheenColor?.[1] ?? 0;
  out[30] = input.sheenColor?.[2] ?? 0;
  out[31] = input.transmission ?? 0;
  if (out.length < 36) return;
  out[32] = input.anisotropy ?? 0;
  out[33] = input.anisotropyRotation ?? 0;
  out[34] = input.specularIntensity ?? 1;
  out[35] = 0;
}

export function writeKernelMaterialUniform(
  out: Float32Array,
  input: KernelSurfaceMaterialInput,
  transparent: boolean,
  hasNormalMap: boolean,
  extraFlags = 0,
): void {
  out[0] = input.baseColor[0];
  out[1] = input.baseColor[1];
  out[2] = input.baseColor[2];
  out[3] = input.baseColor[3];
  out[4] = input.roughness ?? 0.5;
  out[5] = input.metallic ?? 0;
  out[6] = input.alphaCutoff ?? 0.5;
  out[7] =
    (transparent ? 1 : 0) |
    (input.alphaMode === 'mask' ? 2 : 0) |
    (hasNormalMap ? 4 : 0) |
    extraFlags;
  out[8] = input.emissive?.[0] ?? 0;
  out[9] = input.emissive?.[1] ?? 0;
  out[10] = input.emissive?.[2] ?? 0;
  out[11] = input.occlusionStrength ?? 1;
  out[12] = input.normalScale ?? 1;
  out[13] = out[14] = 0;
  writeKernelPhysicalUniform(out, input);
}

export const KERNEL_STANDARD_MATERIAL_UNIFORM = /* wgsl */ `struct MaterialUniform {
  albedo: vec4<f32>,
  pbr_params: vec4<f32>,
  emissive_occ: vec4<f32>,
  normal_extra: vec4<f32>,
  uv_xform0: vec4<f32>,
  uv_xform1: vec4<f32>,
  physical0: vec4<f32>,
  physical1: vec4<f32>,
  physical2: vec4<f32>,
};`;

// Bloom parameters are threshold, intensity and inverse texture dimensions.
export const WGSL_KERNEL_BLOOM_EXTRACT_H = /* wgsl */ `
struct BloomUniform {
  params: vec4<f32>,
};
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;
@group(0) @binding(2) var<uniform> u_bloom: BloomUniform;
${KERNEL_FULLSCREEN_TRIANGLE}
fn bright_pass(c: vec3<f32>, thresh: f32) -> vec3<f32> {
  if (thresh < 0.0) { return max(c, vec3<f32>(0.0)); }
  let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  let contrib = max(lum - thresh, 0.0) / max(lum, 1e-4);
  return max(c * contrib, vec3<f32>(0.0));
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let dx = vec2<f32>(u_bloom.params.z * 1.5, 0.0);
  let t = u_bloom.params.x;
  var acc = bright_pass(textureSample(t_src, s_src, in.uv).rgb, t) * 0.227027;
  acc = acc + bright_pass(textureSample(t_src, s_src, in.uv + dx).rgb, t) * 0.1945946;
  acc = acc + bright_pass(textureSample(t_src, s_src, in.uv - dx).rgb, t) * 0.1945946;
  acc = acc + bright_pass(textureSample(t_src, s_src, in.uv + dx * 2.0).rgb, t) * 0.1216216;
  acc = acc + bright_pass(textureSample(t_src, s_src, in.uv - dx * 2.0).rgb, t) * 0.1216216;
  acc = acc + bright_pass(textureSample(t_src, s_src, in.uv + dx * 3.0).rgb, t) * 0.0702703;
  acc = acc + bright_pass(textureSample(t_src, s_src, in.uv - dx * 3.0).rgb, t) * 0.0702703;
  return vec4<f32>(acc, 1.0);
}
`;

const KERNEL_PBR_BINDINGS_BODY = /* wgsl */ `${KERNEL_SCENE_OBJECT}
struct SceneLightGpu {
  position_range: vec4<f32>,
  direction_intensity: vec4<f32>,
  color_outer_cos: vec4<f32>,
  flags_meta: vec4<u32>,
  extra: vec4<f32>,
  source_ext: vec4<f32>,
};
struct LightTreeNode {
  box_min: vec3<f32>,
  skip: u32,
  box_max: vec3<f32>,
  light: u32,
};

@group(0) @binding(0) var<uniform> u_view: ViewUniform;
@group(1) @binding(0) var<uniform> u_mat: MaterialUniform;
@group(1) @binding(1) var t_albedo: texture_2d<f32>;
@group(1) @binding(2) var s_albedo: sampler;
@group(1) @binding(3) var t_normal: texture_2d<f32>;
@group(1) @binding(4) var t_metallic_roughness: texture_2d<f32>;
@group(1) @binding(5) var t_emissive: texture_2d<f32>;
@group(1) @binding(6) var t_occlusion: texture_2d<f32>;
@group(2) @binding(0) var<storage, read> s_objects: array<SceneObjectGpu>;
@group(2) @binding(1) var<storage, read> s_lights: array<SceneLightGpu>;
@group(2) @binding(2) var t_shadow: texture_depth_2d;
@group(2) @binding(3) var s_shadow: sampler_comparison;
@group(2) @binding(14) var<storage, read> s_light_tree: array<LightTreeNode>;`;

const KERNEL_SKIN_BINDING = /* wgsl */ `
@group(2) @binding(4) var<storage, read> s_skin_joints: array<mat4x4<f32>>;`;

export function kernelPbrBindings(skinned: boolean, extraVec4Count?: number): string {
  const matStruct =
    extraVec4Count !== undefined && extraVec4Count > 0
      ? `struct MaterialUniform {
  albedo: vec4<f32>,
  pbr_params: vec4<f32>,
  emissive_occ: vec4<f32>,
  normal_extra: vec4<f32>,
  uv_xform0: vec4<f32>,
  uv_xform1: vec4<f32>,
  physical0: vec4<f32>,
  physical1: vec4<f32>,
  physical2: vec4<f32>,
  extra: array<vec4<f32>, ${extraVec4Count}>,
};`
      : KERNEL_STANDARD_MATERIAL_UNIFORM;
  const base = `${matStruct}\n${KERNEL_PBR_BINDINGS_BODY}`;
  return skinned ? `${base}${KERNEL_SKIN_BINDING}` : base;
}

export const KERNEL_WGSL_PERTURB_NORMAL_ARB = /* wgsl */ `fn perturb_normal_arb(
  q0: vec3<f32>,
  q1: vec3<f32>,
  st0: vec2<f32>,
  st1: vec2<f32>,
  surf_norm: vec3<f32>,
  map_n: vec3<f32>,
) -> vec3<f32> {
  let n = surf_norm;
  let frame_sign = select(-1.0, 1.0, dot(cross(q0, q1), n) >= 0.0);
  let q1perp = cross(q1, n) * frame_sign;
  let q0perp = cross(n, q0) * frame_sign;
  let t_vec = q1perp * st0.x + q0perp * st1.x;
  let b_vec = q1perp * st0.y + q0perp * st1.y;
  let det = max(dot(t_vec, t_vec), dot(b_vec, b_vec));
  if (det <= 1e-12) {
    return n;
  }
  let inv_max = inverseSqrt(det);
  return normalize(t_vec * (map_n.x * inv_max) + b_vec * (map_n.y * inv_max) + n * map_n.z);
}

fn decode_tangent_normal(
  n_sample_raw: vec3<f32>,
  normal_scale: vec2<f32>,
  geom_n: vec3<f32>,
  world_t: vec4<f32>,
  dpos_dx: vec3<f32>,
  dpos_dy: vec3<f32>,
  duv_dx: vec2<f32>,
  duv_dy: vec2<f32>,
) -> vec3<f32> {
  let n_xy_raw = n_sample_raw.xy * 2.0 - vec2<f32>(1.0);
  // Valid upper-hemisphere tangent-space RGB normals have B = n_z * 0.5 + 0.5 >= 0.5.
  // Two-channel RG normal maps (BC5/EAC-RG11/RG8) sample B = 0.0, and 4-channel lossy formats
  // (ASTC/BC7/ETC2) encoding a 2-channel normal with B = 0 can ring slightly above 0.001.
  // Reconstruct Z whenever B < 0.25 so lossy B-channel ringing never collapses Z to -1.
  let n_z_raw = select(
    n_sample_raw.z * 2.0 - 1.0,
    sqrt(max(0.0, 1.0 - dot(n_xy_raw, n_xy_raw))),
    n_sample_raw.z < 0.25,
  );
  let n_ts = vec3<f32>(n_xy_raw * normal_scale, max(n_z_raw, 1e-4));
  if (abs(world_t.w) > 1e-4) {
    let raw_t = world_t.xyz - geom_n * dot(world_t.xyz, geom_n);
    let t_len = length(raw_t);
    if (t_len > 1e-5) {
      let t_vec = raw_t / t_len;
      // Preserve unit bitangent across mirrored UV seams where interpolated tangent.w crosses between +1 and -1.
      let b_sign = select(-1.0, 1.0, world_t.w >= 0.0);
      let b_vec = cross(geom_n, t_vec) * b_sign;
      return normalize(t_vec * n_ts.x + b_vec * n_ts.y + geom_n * n_ts.z);
    }
    return geom_n;
  }
  return perturb_normal_arb(dpos_dx, dpos_dy, duv_dx, duv_dy, geom_n, n_ts);
}`;

export type KernelShadowFilterSpec = 'all' | 'pcf1' | 'pcf3' | 'pcf5' | 'vogel';

export interface KernelPbrBrdfSpec {
  readonly allowPhysicalExt?: boolean | undefined;
  readonly allowRectLights?: boolean | undefined;
  readonly allowSourceExtents?: boolean | undefined;
  readonly useF16?: boolean | undefined;
}

export interface KernelPbrLightingSpec extends KernelPbrBrdfSpec {
  readonly shadowFilterMode?: KernelShadowFilterSpec | undefined;
  readonly singleCascade?: boolean | undefined;
  readonly allowLocalShadows?: boolean | undefined;
}

export interface KernelPbrDirectLightingSpec {
  readonly allowPhysicalExt?: boolean | undefined;
  readonly allowPunctualLights?: boolean | undefined;
  readonly allowRectLights?: boolean | undefined;
  readonly allowSourceExtents?: boolean | undefined;
  readonly allowContactShadow?: boolean | undefined;
  readonly allowSecondaryDirShadow?: boolean | undefined;
  /** True when `eval_shadow` uses `textureSampleCompareLevel` and may safely run inside non-uniform branches. */
  readonly canEarlyOutShadow?: boolean | undefined;
}

export function kernelIblEnergyCompWgsl(useF16 = false): string {
  if (useF16) {
    return /* wgsl */ `fn env_approximate_dfg(roughness: f32, ndotv: f32) -> vec2<f32> {
  let r = f16(clamp(roughness, 0.0, 1.0));
  let v = f16(clamp(ndotv, 0.0, 1.0));
  let a = r * r;
  let g = a / max(a + v, 1e-4h);
  let g2 = g * g;
  let ess_loss =
    a * (2.044960h - 1.431765h * a + 3.927548h * r + v * (-0.271161h - 0.003025h * a + 0.109805h * v)) +
    g * (0.326310h - 0.446430h * g - 0.026487h * g2 + a * (-4.763368h - 0.772959h * g) + r * (0.978044h + 0.229716h * g) - 3.381654h * v);
  let energy = clamp(1.0h - ess_loss, 0.0h, 1.0h);
  let u = 1.0h - v;
  let f3 = u * u * u;
  let f5 = f3 * u * u;
  let bias_delta =
    f5 * (-1.863913h * r + 0.456210h * a + g * (-3.214319h + 11.391466h * g - 4.325104h * g2)) +
    f3 * (2.306977h * a + g * (6.535894h - 12.929006h * g)) +
    u * (g * (-2.690427h - 0.062623h * g + 5.184891h * g2 - 5.090571h * a) + a * (3.300442h + 0.071227h * a));
  let bias = clamp(f5 + bias_delta, 0.0h, energy);
  return vec2<f32>(f32(energy - bias), f32(bias));
}

fn eval_dielectric_diffuse_kd(
  f0_dielectric: vec3<f32>,
  spec_f90: f32,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
) -> vec3<f32> {
  let dfg = vec2<f16>(env_approximate_dfg(roughness, ndotv));
  let ems = clamp(1.0h - dfg.x - dfg.y, 0.0h, 1.0h);
  let f0d = vec3<f16>(clamp(f0_dielectric, vec3<f32>(0.0), vec3<f32>(1.0)));
  let f90_h = f16(clamp(spec_f90, 0.0, 1.0));
  let m_h = f16(clamp(metallic, 0.0, 1.0));
  let single_d = f0d * dfg.x + vec3<f16>(dfg.y * f90_h);
  let favg_d = f0d + (vec3<f16>(1.0h) - f0d) * 0.047619h;
  let multi_d = single_d * favg_d * ems / max(vec3<f16>(1.0h) - ems * favg_d, vec3<f16>(1e-4h));
  return vec3<f32>(max(vec3<f16>(1.0h) - single_d - multi_d, vec3<f16>(0.0h)) * (1.0h - m_h));
}

fn eval_ibl_multiscatter(
  base: vec3<f32>,
  f0_dielectric: vec3<f32>,
  spec_f90: f32,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
  ao: f32,
  env_rad: vec3<f32>,
  env_irr: vec3<f32>,
  spec_scale: f32,
) -> vec3<f32> {
  let r_h = f16(clamp(roughness, 0.0, 1.0));
  let r2 = r_h * r_h;
  let dfg = vec2<f16>(env_approximate_dfg(roughness, ndotv));
  let ems = clamp(1.0h - dfg.x - dfg.y, 0.0h, 1.0h);
  let f0d = vec3<f16>(clamp(f0_dielectric, vec3<f32>(0.0), vec3<f32>(1.0)));
  let base_h = vec3<f16>(clamp(base, vec3<f32>(0.0), vec3<f32>(65504.0)));
  let f90_h = f16(clamp(spec_f90, 0.0, 1.0));
  let m_h = f16(clamp(metallic, 0.0, 1.0));
  let ao_h = f16(clamp(ao, 0.0, 1.0));
  let nv_h = f16(clamp(ndotv, 0.0, 1.0));
  let single_d = f0d * dfg.x + vec3<f16>(dfg.y * f90_h);
  let favg_d = f0d + (vec3<f16>(1.0h) - f0d) * 0.047619h;
  let multi_d = single_d * favg_d * ems / max(vec3<f16>(1.0h) - ems * favg_d, vec3<f16>(1e-4h));
  let single_m = base_h * dfg.x + vec3<f16>(dfg.y * f90_h);
  let favg_m = base_h + (vec3<f16>(1.0h) - base_h) * 0.047619h;
  let multi_m = single_m * favg_m * ems / max(vec3<f16>(1.0h) - ems * favg_m, vec3<f16>(1e-4h));
  let single = mix(single_d, single_m, m_h);
  let multi = mix(multi_d, multi_m, m_h);
  let spec_ao = clamp(pow(max(nv_h + ao_h, 1e-4h), r2) - 1.0h + ao_h, 0.0h, 1.0h);
  let rad_h = vec3<f16>(clamp(env_rad, vec3<f32>(0.0), vec3<f32>(65504.0)));
  let irr_h = vec3<f16>(clamp(env_irr, vec3<f32>(0.0), vec3<f32>(65504.0)));
  let ss_h = f16(clamp(spec_scale, 0.0, 65504.0));
  let ibl_spec = (rad_h * single * spec_ao + irr_h * multi * ao_h) * ss_h;
  let kd = max(vec3<f16>(1.0h) - single_d - multi_d, vec3<f16>(0.0h)) * (1.0h - m_h);
  let ibl_diff = base_h * kd * irr_h * ao_h;
  return vec3<f32>(ibl_diff + ibl_spec);
}`;
  }
  return /* wgsl */ `fn env_approximate_dfg(roughness: f32, ndotv: f32) -> vec2<f32> {
  // Analytic rational-polynomial fit to the Smith Height-Correlated GGX split-sum BRDF LUT
  // (RMS < 0.01 across [0, 1]^2; exact Fresnel at r=0 and exact white-furnace conservation).
  let r = clamp(roughness, 0.0, 1.0);
  let v = clamp(ndotv, 0.0, 1.0);
  let a = r * r;
  let g = a / max(a + v, 1e-5);
  let g2 = g * g;
  let ess_loss =
    a * (2.044960 - 1.431765 * a + 3.927548 * r + v * (-0.271161 - 0.003025 * a + 0.109805 * v)) +
    g * (0.326310 - 0.446430 * g - 0.026487 * g2 + a * (-4.763368 - 0.772959 * g) + r * (0.978044 + 0.229716 * g) - 3.381654 * v);
  let energy = clamp(1.0 - ess_loss, 0.0, 1.0);
  let u = 1.0 - v;
  let f3 = u * u * u;
  let f5 = f3 * u * u;
  let bias_delta =
    f5 * (-1.863913 * r + 0.456210 * a + g * (-3.214319 + 11.391466 * g - 4.325104 * g2)) +
    f3 * (2.306977 * a + g * (6.535894 - 12.929006 * g)) +
    u * (g * (-2.690427 - 0.062623 * g + 5.184891 * g2 - 5.090571 * a) + a * (3.300442 + 0.071227 * a));
  let bias = clamp(f5 + bias_delta, 0.0, energy);
  return vec2<f32>(energy - bias, bias);
}

fn eval_dielectric_diffuse_kd(
  f0_dielectric: vec3<f32>,
  spec_f90: f32,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
) -> vec3<f32> {
  let dfg = env_approximate_dfg(roughness, ndotv);
  let ems = clamp(1.0 - dfg.x - dfg.y, 0.0, 1.0);
  let single_d = f0_dielectric * dfg.x + vec3<f32>(dfg.y * spec_f90);
  let favg_d = f0_dielectric + (vec3<f32>(1.0) - f0_dielectric) * (1.0 / 21.0);
  let multi_d = single_d * favg_d * ems / max(vec3<f32>(1.0) - ems * favg_d, vec3<f32>(1e-6));
  return max(vec3<f32>(1.0) - single_d - multi_d, vec3<f32>(0.0)) * (1.0 - metallic);
}

fn eval_ibl_multiscatter(
  base: vec3<f32>,
  f0_dielectric: vec3<f32>,
  spec_f90: f32,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
  ao: f32,
  env_rad: vec3<f32>,
  env_irr: vec3<f32>,
  spec_scale: f32,
) -> vec3<f32> {
  let r2 = roughness * roughness;
  let dfg = env_approximate_dfg(roughness, ndotv);
  let ems = clamp(1.0 - dfg.x - dfg.y, 0.0, 1.0);
  let single_d = f0_dielectric * dfg.x + vec3<f32>(dfg.y * spec_f90);
  let favg_d = f0_dielectric + (vec3<f32>(1.0) - f0_dielectric) * (1.0 / 21.0);
  let multi_d = single_d * favg_d * ems / max(vec3<f32>(1.0) - ems * favg_d, vec3<f32>(1e-6));
  let single_m = base * dfg.x + vec3<f32>(dfg.y * spec_f90);
  let favg_m = base + (vec3<f32>(1.0) - base) * (1.0 / 21.0);
  let multi_m = single_m * favg_m * ems / max(vec3<f32>(1.0) - ems * favg_m, vec3<f32>(1e-6));
  let single = mix(single_d, single_m, metallic);
  let multi = mix(multi_d, multi_m, metallic);
  let spec_ao = clamp(pow(max(ndotv + ao, 0.0), r2) - 1.0 + ao, 0.0, 1.0);
  let ibl_spec = (env_rad * single * spec_ao + env_irr * multi * ao) * spec_scale;
  let kd = max(vec3<f32>(1.0) - single_d - multi_d, vec3<f32>(0.0)) * (1.0 - metallic);
  let ibl_diff = base * kd * env_irr * ao;
  return ibl_diff + ibl_spec;
}`;
}

export const KERNEL_WGSL_IBL_ENERGY_COMP = kernelIblEnergyCompWgsl(false);

export const KERNEL_WGSL_HDR_GUARD = /* wgsl */ `fn kernel_sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
  // Clamp to IEEE-754 f16 finite range (< 65504) and reject negative / NaN values
  // (WGSL NaN >= 0.0 is false, preventing rgba16float Inf/NaN fireflies).
  return select(vec3<f32>(0.0), min(c, vec3<f32>(65000.0)), c >= vec3<f32>(0.0));
}`;

export function kernelPbrBrdfWgsl(spec: KernelPbrBrdfSpec = {}): string {
  const allowPhysicalExt = spec.allowPhysicalExt !== false;
  const allowRectLights = spec.allowRectLights !== false;
  const allowSourceExtents = spec.allowSourceExtents !== false;
  const useF16 = spec.useF16 === true;

  const fSchlickWgsl = useF16
    ? `fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
  let f0h = vec3<f16>(clamp(f0, vec3<f32>(0.0), vec3<f32>(1.0)));
  let f90 = saturate(50.0h * max(f0h.r, max(f0h.g, f0h.b)));
  let u = clamp(1.0h - f16(clamp(cos_theta, 0.0, 1.0)), 0.0h, 1.0h);
  let u2 = u * u;
  return vec3<f32>(f0h + (vec3<f16>(f90) - f0h) * (u2 * u2 * u));
}`
    : `fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
  let f90 = clamp(50.0 * max(f0.r, max(f0.g, f0.b)), 0.0, 1.0);
  let u = clamp(1.0 - cos_theta, 0.0, 1.0);
  let u2 = u * u;
  return f0 + (vec3<f32>(f90) - f0) * (u2 * u2 * u);
}`;

  const evalPbrBrdfBlend = useF16
    ? `  let f_h = vec3<f16>(clamp(f_term, vec3<f32>(0.0), vec3<f32>(1.0)));
  let ms_h = vec3<f16>(clamp(ms_comp, vec3<f32>(0.0), vec3<f32>(65000.0)));
  let kd_h = vec3<f16>(clamp(kd, vec3<f32>(0.0), vec3<f32>(1.0)));
  let base_h = vec3<f16>(clamp(base, vec3<f32>(0.0), vec3<f32>(65000.0)));
  let spec_scalar = f16(min(d_term * v_term, 65000.0));
  let spec = f_h * ms_h * spec_scalar;
  return vec3<f32>((kd_h * base_h * 0.31830988h + spec) * f16(clamp(ndotl, 0.0, 1.0)));`
    : `  let spec = d_term * v_term * f_term * ms_comp;
  return (kd * base * (1.0 / PI) + spec) * ndotl;`;

  const evalPbrBrdfExtBlend = useF16
    ? `  let f_h = vec3<f16>(clamp(f_term, vec3<f32>(0.0), vec3<f32>(1.0)));
  let ms_h = vec3<f16>(clamp(ms_comp, vec3<f32>(0.0), vec3<f32>(65000.0)));
  let kd_h = vec3<f16>(clamp(kd, vec3<f32>(0.0), vec3<f32>(1.0)));
  let base_h = vec3<f16>(clamp(base, vec3<f32>(0.0), vec3<f32>(65000.0)));
  let spec_s = f16(min(d_term * v_term * spec_energy * ndotl_s, 65000.0));
  return vec3<f32>(kd_h * base_h * (0.31830988h * f16(clamp(ndotl, 0.0, 1.0))) + f_h * ms_h * spec_s);`
    : `  let spec = d_term * v_term * f_term * ms_comp * spec_energy * ndotl_s;
  return kd * base * (1.0 / PI) * ndotl + spec;`;

  const rectBlock = allowRectLights
    ? `
fn ltc_edge_form_factor(v1: vec3<f32>, v2: vec3<f32>) -> vec3<f32> {
  let x = dot(v1, v2);
  let y = abs(x);
  let a = (0.0145206 * y + 0.4965155) * y + 0.8543985;
  let b = (y + 4.1616724) * y + 3.4175940;
  let vv = a / b;
  let theta_sintheta = select(inverseSqrt(max(1.0 - x * x, 1e-7)) * 0.5 - vv, vv, x > 0.0);
  return cross(v1, v2) * theta_sintheta;
}

fn ltc_clipped_form_factor(f: vec3<f32>) -> f32 {
  let l = length(f);
  return max((l * l + f.z) / (l + 1.0), 0.0);
}

fn eval_rect_area_light(
  n: vec3<f32>,
  v: vec3<f32>,
  p: vec3<f32>,
  base_diff: vec3<f32>,
  f0: vec3<f32>,
  spec_f90: f32,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
  light_pos: vec3<f32>,
  half_w: vec3<f32>,
  half_h: vec3<f32>,
  light_color: vec3<f32>,
) -> vec3<f32> {
  let p0 = light_pos + half_w - half_h;
  let p1 = light_pos - half_w - half_h;
  let p2 = light_pos - half_w + half_h;
  let p3 = light_pos + half_w + half_h;
  let light_n = cross(p1 - p0, p3 - p0);
  if (dot(light_n, p - p0) < 0.0) {
    return vec3<f32>(0.0);
  }
  let t1_raw = v - n * dot(v, n);
  let t1_len = length(t1_raw);
  let fallback_axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.99);
  let t1 = select(normalize(cross(fallback_axis, n)), t1_raw / t1_len, t1_len > 1e-4);
  let t2 = -cross(n, t1);
  let basis_t = transpose(mat3x3<f32>(t1, t2, n));
  let d0 = basis_t * (p0 - p);
  let d1 = basis_t * (p1 - p);
  let d2 = basis_t * (p2 - p);
  let d3 = basis_t * (p3 - p);
  let c0 = normalize(d0);
  let c1 = normalize(d1);
  let c2 = normalize(d2);
  let c3 = normalize(d3);
  let ff_d =
    ltc_edge_form_factor(c0, c1) +
    ltc_edge_form_factor(c1, c2) +
    ltc_edge_form_factor(c2, c3) +
    ltc_edge_form_factor(c3, c0);
  let diff_val = ltc_clipped_form_factor(ff_d);
  let inv_r = 1.0 / max(roughness, 0.06);
  let s0 = normalize(vec3<f32>(d0.x * inv_r, d0.y * inv_r, d0.z));
  let s1 = normalize(vec3<f32>(d1.x * inv_r, d1.y * inv_r, d1.z));
  let s2 = normalize(vec3<f32>(d2.x * inv_r, d2.y * inv_r, d2.z));
  let s3 = normalize(vec3<f32>(d3.x * inv_r, d3.y * inv_r, d3.z));
  let ff_s =
    ltc_edge_form_factor(s0, s1) +
    ltc_edge_form_factor(s1, s2) +
    ltc_edge_form_factor(s2, s3) +
    ltc_edge_form_factor(s3, s0);
  let spec_val = ltc_clipped_form_factor(ff_s);
  let u_nv = clamp(1.0 - ndotv, 0.0, 1.0);
  let u_nv2 = u_nv * u_nv;
  let fr = f0 + (vec3<f32>(spec_f90) - f0) * (u_nv2 * u_nv2 * u_nv);
  return light_color * (base_diff * (1.0 - metallic) * diff_val + fr * spec_val);
}`
    : '';

  const sourceExtentBlock = allowSourceExtents
    ? `
struct PunctualSpecSource {
  l: vec3<f32>,
  energy: f32,
};

fn punctual_specular_source(
  l: vec3<f32>,
  to_light: vec3<f32>,
  source: vec4<f32>,
  normal: vec3<f32>,
  view_dir: vec3<f32>,
  alpha_r: f32,
) -> PunctualSpecSource {
  if (all(source == vec4<f32>(0.0))) {
    return PunctualSpecSource(l, 1.0);
  }
  let r = reflect(-view_dir, normal);
  var closest = to_light;
  let alpha = max(alpha_r, 0.002);
  var energy = 1.0;
  let half_len = length(source.xyz);
  if (half_len > 0.0) {
    let start = to_light - source.xyz;
    let segment = 2.0 * source.xyz;
    let r_dot_seg = dot(r, segment);
    let denom = max(dot(segment, segment) - r_dot_seg * r_dot_seg, 1e-8);
    let t = clamp((dot(r, start) * r_dot_seg - dot(start, segment)) / denom, 0.0, 1.0);
    closest = start + segment * t;
    let line_alpha = clamp(alpha + half_len * 0.5 * inverseSqrt(max(dot(closest, closest), 1e-8)), 0.0, 1.0);
    energy = alpha / max(line_alpha, 1e-8);
  }
  if (source.w > 0.0) {
    let to_ray = dot(closest, r) * r - closest;
    closest = closest + to_ray * clamp(source.w * inverseSqrt(max(dot(to_ray, to_ray), 1e-12)), 0.0, 1.0);
    let sphere_alpha = clamp(alpha + source.w * 0.5 * inverseSqrt(max(dot(closest, closest), 1e-8)), 0.0, 1.0);
    let ratio = alpha / max(sphere_alpha, 1e-8);
    energy = energy * ratio * ratio;
  }
  return PunctualSpecSource(closest * inverseSqrt(max(dot(closest, closest), 1e-8)), energy);
}`
    : '';

  const physicalExtBlock = allowPhysicalExt
    ? `
fn d_ggx_aniso(ndoth: f32, tdoth: f32, bdoth: f32, at: f32, ab: f32) -> f32 {
  let at_s = max(at, 0.002);
  let ab_s = max(ab, 0.002);
  let a2 = at_s * ab_s;
  let x = tdoth / at_s;
  let y = bdoth / ab_s;
  let denom = x * x + y * y + ndoth * ndoth;
  return min(1.0 / max(PI * a2 * denom * denom, 1e-12), 65000.0);
}

fn v_ggx_smith_aniso(
  ndotv: f32,
  ndotl: f32,
  tdotv: f32,
  bdotv: f32,
  tdotl: f32,
  bdotl: f32,
  at: f32,
  ab: f32,
) -> f32 {
  let gv = ndotl * length(vec3<f32>(at * tdotv, ab * bdotv, ndotv));
  let gl = ndotv * length(vec3<f32>(at * tdotl, ab * bdotl, ndotl));
  return 0.5 / max(gv + gl, 1e-5);
}

fn eval_pbr_brdf_aniso(
  n: vec3<f32>,
  v: vec3<f32>,
  l: vec3<f32>,
  base: vec3<f32>,
  f0: vec3<f32>,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
  anisotropy: f32,
  aniso_t: vec3<f32>,
  aniso_b: vec3<f32>,
) -> vec3<f32> {
  let ndotl = max(dot(n, l), 0.0);
  if (ndotl <= 0.0) {
    return vec3<f32>(0.0);
  }
  let h_raw = l + v;
  let h_len = length(h_raw);
  let h = select(n, h_raw / h_len, h_len > 1e-5);
  let ndoth = max(dot(n, h), 0.0);
  let hdotv = max(dot(h, v), 0.0);
  let alpha_r = max(roughness * roughness, 0.002);
  let aniso_c = clamp(anisotropy, 0.0, 1.0);
  let at = mix(alpha_r, 1.0, aniso_c * aniso_c);
  let ab = alpha_r;
  let tdoth = dot(aniso_t, h);
  let bdoth = dot(aniso_b, h);
  let tdotv = dot(aniso_t, v);
  let bdotv = dot(aniso_b, v);
  let tdotl = dot(aniso_t, l);
  let bdotl = dot(aniso_b, l);
  let d_term = d_ggx_aniso(ndoth, tdoth, bdoth, at, ab);
  let v_term = v_ggx_smith_aniso(ndotv, ndotl, tdotv, bdotv, tdotl, bdotl, at, ab);
  let f_term = f_schlick(hdotv, f0);
  let ms_comp = pbr_multiscatter_comp(f0, roughness, ndotv);
  let spec = d_term * v_term * f_term * ms_comp;
  let kd = pbr_dielectric_kd(f0, base, metallic, hdotv);
  return (kd * base * (1.0 / PI) + spec) * ndotl;
}

fn d_charlie(sheen_rough: f32, ndoth: f32) -> f32 {
  let inv_r = 1.0 / max(sheen_rough * sheen_rough, 0.0049);
  let cos2h = ndoth * ndoth;
  let sin2h = max(1.0 - cos2h, 0.0078125);
  return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * PI);
}

fn v_neubelt(ndotv: f32, ndotl: f32) -> f32 {
  return 1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 0.001);
}

fn eval_pbr_brdf_aniso_ext(
  n: vec3<f32>,
  v: vec3<f32>,
  l: vec3<f32>,
  spec_l: vec3<f32>,
  spec_energy: f32,
  base: vec3<f32>,
  f0: vec3<f32>,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
  anisotropy: f32,
  aniso_t: vec3<f32>,
  aniso_b: vec3<f32>,
) -> vec3<f32> {
  let ndotl = max(dot(n, l), 0.0);
  let ndotl_s = max(dot(n, spec_l), 0.0);
  if (ndotl <= 0.0 && ndotl_s <= 0.0) {
    return vec3<f32>(0.0);
  }
  let h_raw = spec_l + v;
  let h_len = length(h_raw);
  let h = select(n, h_raw / h_len, h_len > 1e-5);
  let ndoth = max(dot(n, h), 0.0);
  let hdotv = max(dot(h, v), 0.0);
  let alpha_r = max(roughness * roughness, 0.002);
  let aniso_c = clamp(anisotropy, 0.0, 1.0);
  let at = mix(alpha_r, 1.0, aniso_c * aniso_c);
  let ab = alpha_r;
  let tdoth = dot(aniso_t, h);
  let bdoth = dot(aniso_b, h);
  let tdotv = dot(aniso_t, v);
  let bdotv = dot(aniso_b, v);
  let tdotl = dot(aniso_t, spec_l);
  let bdotl = dot(aniso_b, spec_l);
  let d_term = d_ggx_aniso(ndoth, tdoth, bdoth, at, ab);
  let v_term = v_ggx_smith_aniso(ndotv, max(ndotl_s, 1e-4), tdotv, bdotv, tdotl, bdotl, at, ab);
  let f_term = f_schlick(hdotv, f0);
  let ms_comp = pbr_multiscatter_comp(f0, roughness, ndotv);
  let spec = d_term * v_term * f_term * ms_comp * spec_energy * ndotl_s;
  let kd = pbr_dielectric_kd(f0, base, metallic, hdotv);
  return kd * base * (1.0 / PI) * ndotl + spec;
}

fn ibl_sheen_brdf(dot_nv: f32, sheen_rough: f32) -> f32 {
  let r = clamp(sheen_rough, 0.07, 1.0);
  let r2 = r * r;
  let r_inv = 1.0 / (r + 0.1);
  let a = -1.9362 + r * 1.0678 + r2 * 0.4573 - r_inv * 0.8469;
  let b = -0.6014 + r * 0.5538 - r2 * 0.4670 - r_inv * 0.1255;
  return clamp(exp(a * clamp(dot_nv, 0.0, 1.0) + b), 0.0, 1.0);
}
fn eval_direct_sheen(
  n: vec3<f32>,
  v: vec3<f32>,
  l: vec3<f32>,
  ndotv: f32,
  sheen: f32,
  sheen_color: vec3<f32>,
  sheen_rough: f32,
) -> vec3<f32> {
  let ndotl = max(dot(n, l), 0.0);
  if (sheen <= 0.0 || ndotl <= 0.0) {
    return vec3<f32>(0.0);
  }
  let h_raw = l + v;
  let h_len = length(h_raw);
  let h = select(n, h_raw / h_len, h_len > 1e-5);
  let ndoth = max(dot(n, h), 0.0);
  return sheen_color * sheen * d_charlie(sheen_rough, ndoth) * v_neubelt(ndotv, max(ndotl, 1e-4)) * ndotl;
}
fn eval_physical_brdf(
  n: vec3<f32>,
  v: vec3<f32>,
  l: vec3<f32>,
  spec_l: vec3<f32>,
  spec_energy: f32,
  base: vec3<f32>,
  f0: vec3<f32>,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
  clearcoat: f32,
  cc_rough: f32,
  sheen: f32,
  sheen_color: vec3<f32>,
  sheen_rough: f32,
  transmission: f32,
  anisotropy: f32,
  aniso_t: vec3<f32>,
  aniso_b: vec3<f32>,
) -> vec3<f32> {
  let ndotl = max(dot(n, l), 0.0);
  let ndotl_s = max(dot(n, spec_l), 0.0);
  if (ndotl <= 0.0 && ndotl_s <= 0.0) {
    return vec3<f32>(0.0);
  }
  let base_diff = base * (1.0 - transmission);
  var out: vec3<f32>;
  if (anisotropy > 0.001) {
    out = eval_pbr_brdf_aniso_ext(n, v, l, spec_l, spec_energy, base_diff, f0, roughness, metallic, ndotv, anisotropy, aniso_t, aniso_b);
  } else {
    out = eval_pbr_brdf_ext(n, v, l, spec_l, spec_energy, base_diff, f0, roughness, metallic, ndotv);
  }
  if (sheen > 0.0 || clearcoat > 0.0) {
    let h_raw = spec_l + v;
    let h_len = length(h_raw);
    let h = select(n, h_raw / h_len, h_len > 1e-5);
    let ndoth = max(dot(n, h), 0.0);
    if (sheen > 0.0) {
      let sheen_brdf = sheen_color * sheen * d_charlie(sheen_rough, ndoth) * v_neubelt(ndotv, max(ndotl, 1e-4)) * ndotl;
      let sheen_max = max(sheen_color.r, max(sheen_color.g, sheen_color.b));
      let sheen_albedo = max(ibl_sheen_brdf(ndotv, sheen_rough), ibl_sheen_brdf(ndotl, sheen_rough));
      let albedo_scale = clamp(1.0 - sheen * sheen_max * sheen_albedo, 0.0, 1.0);
      out = out * albedo_scale + sheen_brdf;
    }
    if (clearcoat > 0.0) {
      // UE 5.8.1 ClearCoatBxDF (ShadingModels.ush / BRDF.ush):
      // GGX NDF + Vis_Kelemen(VoH) + F_Schlick(0.04, VoH), attenuating base by (1 - clearcoat * F(VoH)).
      let hdotv = max(dot(h, v), 0.0);
      let cc_r = max(cc_rough, 0.045);
      let cc_a = cc_r * cc_r;
      let cc_d = d_ggx(ndoth, cc_a);
      let cc_v = 1.0 / (4.0 * hdotv * hdotv + 1e-5);
      let uh = clamp(1.0 - hdotv, 0.0, 1.0);
      let uh2 = uh * uh;
      let cc_f = 0.04 + 0.96 * (uh2 * uh2 * uh);
      let cc_spec = cc_d * cc_v * cc_f * spec_energy * ndotl_s;
      out = out * (1.0 - clearcoat * cc_f) + vec3<f32>(clearcoat * cc_spec);
    }
  }
  return out;
}`
    : '';

  return /* wgsl */ `fn d_ggx(ndoth: f32, alpha_r: f32) -> f32 {
  let a2 = max(alpha_r * alpha_r, 1e-6);
  let denom = (ndoth * a2 - ndoth) * ndoth + 1.0;
  return min(a2 / max(PI * denom * denom, 1e-12), 65000.0);
}

fn v_ggx_smith_correlated(ndotv: f32, ndotl: f32, alpha_r: f32) -> f32 {
  let a2 = max(alpha_r * alpha_r, 1e-6);
  let gv = ndotl * sqrt(a2 + (1.0 - a2) * ndotv * ndotv);
  let gl = ndotv * sqrt(a2 + (1.0 - a2) * ndotl * ndotl);
  return 0.5 / max(gv + gl, 1e-5);
}

${fSchlickWgsl}

fn pbr_multiscatter_comp(f0: vec3<f32>, roughness: f32, ndotv: f32) -> vec3<f32> {
  // Turquin (2019) / UE EnergyConservation direct-light GGX multiple-scattering factor:
  // 1 + F0 * (1 / Ess - 1), reusing the analytic split-sum DFG integral.
  let dfg = env_approximate_dfg(roughness, ndotv);
  let ess = max(dfg.x + dfg.y, 1e-4);
  return vec3<f32>(1.0) + f0 * (1.0 / ess - 1.0);
}

fn pbr_dielectric_kd(f0: vec3<f32>, base: vec3<f32>, metallic: f32, hdotv: f32) -> vec3<f32> {
  // glTF 2.0 fresnel_mix: attenuate direct diffuse only by the dielectric Fresnel lobe so
  // metallic-blended F0 never double-counts (1 - metallic) on low-metalness surfaces.
  let one_minus_m = max(1.0 - metallic, 0.0);
  let f0_d = select(
    vec3<f32>(0.04),
    clamp((f0 - base * metallic) / max(one_minus_m, 1e-4), vec3<f32>(0.0), vec3<f32>(1.0)),
    one_minus_m > 1e-3,
  );
  let f_d = f_schlick(hdotv, f0_d);
  return max(vec3<f32>(1.0) - f_d, vec3<f32>(0.0)) * one_minus_m;
}

fn eval_pbr_brdf(
  n: vec3<f32>,
  v: vec3<f32>,
  l: vec3<f32>,
  base: vec3<f32>,
  f0: vec3<f32>,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
) -> vec3<f32> {
  let ndotl = max(dot(n, l), 0.0);
  if (ndotl <= 0.0) {
    return vec3<f32>(0.0);
  }
  let h_raw = l + v;
  let h_len = length(h_raw);
  let h = select(n, h_raw / h_len, h_len > 1e-5);
  let ndoth = max(dot(n, h), 0.0);
  let hdotv = max(dot(h, v), 0.0);
  let alpha_r = roughness * roughness;
  let d_term = d_ggx(ndoth, alpha_r);
  let v_term = v_ggx_smith_correlated(ndotv, ndotl, alpha_r);
  let f_term = f_schlick(hdotv, f0);
  let ms_comp = pbr_multiscatter_comp(f0, roughness, ndotv);
  let kd = pbr_dielectric_kd(f0, base, metallic, hdotv);
${evalPbrBrdfBlend}
}

fn eval_pbr_brdf_ext(
  n: vec3<f32>,
  v: vec3<f32>,
  l: vec3<f32>,
  spec_l: vec3<f32>,
  spec_energy: f32,
  base: vec3<f32>,
  f0: vec3<f32>,
  roughness: f32,
  metallic: f32,
  ndotv: f32,
) -> vec3<f32> {
  let ndotl = max(dot(n, l), 0.0);
  let ndotl_s = max(dot(n, spec_l), 0.0);
  if (ndotl <= 0.0 && ndotl_s <= 0.0) {
    return vec3<f32>(0.0);
  }
  let h_raw = spec_l + v;
  let h_len = length(h_raw);
  let h = select(n, h_raw / h_len, h_len > 1e-5);
  let ndoth = max(dot(n, h), 0.0);
  let hdotv = max(dot(h, v), 0.0);
  let alpha_r = roughness * roughness;
  let d_term = d_ggx(ndoth, alpha_r);
  let v_term = v_ggx_smith_correlated(ndotv, max(ndotl_s, 1e-4), alpha_r);
  let f_term = f_schlick(hdotv, f0);
  let ms_comp = pbr_multiscatter_comp(f0, roughness, ndotv);
  let kd = pbr_dielectric_kd(f0, base, metallic, hdotv);
${evalPbrBrdfExtBlend}
}${rectBlock}${sourceExtentBlock}${physicalExtBlock}`;
}

export const KERNEL_WGSL_PBR_BRDF = kernelPbrBrdfWgsl();

export function kernelWgslTransformUv(matUniform: string, fnName = 'transform_mat_uv'): string {
  return /* wgsl */ `fn ${fnName}(uv: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(
    ${matUniform}.uv_xform0.x * uv.x + ${matUniform}.uv_xform0.z * uv.y + ${matUniform}.uv_xform1.x,
    ${matUniform}.uv_xform0.y * uv.x + ${matUniform}.uv_xform0.w * uv.y + ${matUniform}.uv_xform1.y,
  );
}`;
}

export function kernelWgslApplyFog(
  viewUniform: string,
  fnName = 'apply_view_fog',
  hasViewMat = false,
): string {
  const mirrorOriginBlock =
    viewUniform === 'u_view'
      ? `  if ((${viewUniform}.view_flags.x & 32u) != 0u) {
    let p_eye = dot(${viewUniform}.clip_plane, vec4<f32>(fog_origin, 1.0));
    let p_surf = dot(${viewUniform}.clip_plane, vec4<f32>(world_pos, 1.0));
    let t_hit = clamp(p_eye / min(p_eye - p_surf, -1e-20), 0.0, 1.0);
    fog_origin = mix(fog_origin, world_pos, t_hit);
  }
`
      : '';
  const distExpr = hasViewMat
    ? `let radial_dist = length(delta);
  let ortho_dist = abs((${viewUniform}.view_mat * vec4<f32>(world_pos, 1.0)).z);
  let dist = select(radial_dist, ortho_dist, ${viewUniform}.clip_meta.w > 0.5);`
    : `let dist = length(delta);`;
  return /* wgsl */ `fn ${fnName}(hdr_in: vec3<f32>, world_pos: vec3<f32>, is_additive: bool) -> vec3<f32> {
  let fog_mode = u32(max(${viewUniform}.fog_params0.w, 0.0) + 0.5);
  if (fog_mode == 0u) {
    return hdr_in;
  }
  var fog_origin = ${viewUniform}.camera_pos_exposure.xyz;
${mirrorOriginBlock}  let delta = world_pos - fog_origin;
  ${distExpr}
  let density = max(${viewUniform}.fog_params1.x, 0.0);
  let falloff = max(${viewUniform}.fog_params1.y, 0.0);
  let f_near = ${viewUniform}.fog_params1.z;
  let f_far = max(${viewUniform}.fog_params1.w, f_near + 0.001);
  let max_op = clamp(${viewUniform}.fog_params2.x, 0.0, 1.0);
  var fog_f = 0.0;
  if (fog_mode == 1u) {
    let rho = density * exp(clamp(-falloff * fog_origin.y, -60.0, 60.0));
    let t_h = clamp(falloff * delta.y, -60.0, 60.0);
    let h_int = select((1.0 - exp(-t_h)) / t_h, 1.0 - t_h * 0.5 + t_h * t_h / 6.0, abs(t_h) < 0.001);
    fog_f = 1.0 - exp(-clamp(rho * dist * h_int, 0.0, 80.0));
  } else if (fog_mode == 2u) {
    let dd = dist * density;
    fog_f = 1.0 - exp(-(dd * dd));
  } else {
    let t = clamp((dist - f_near) / (f_far - f_near), 0.0, 1.0);
    fog_f = t * t * (3.0 - 2.0 * t);
  }
  fog_f = clamp(fog_f, 0.0, 1.0) * max_op;
  // UE ExponentialHeightFog & Three.js fog_fragment: additive-blended surfaces fade toward
  // black (hdr_in * (1 - fog_f)) instead of adding fog in-scatter luminance.
  let fog_hdr = select(
    ${viewUniform}.fog_params0.rgb * ${viewUniform}.camera_pos_exposure.w,
    vec3<f32>(0.0),
    is_additive,
  );
  return mix(hdr_in, fog_hdr, fog_f);
}`;
}

const KERNEL_SKIN_INPUTS = /* wgsl */ `
  @location(4) joints: vec4<f32>,
  @location(5) weights: vec4<f32>,`;

const KERNEL_SKIN_MATRIX = /* wgsl */ `
  let slot_raw = u32(max(obj.params1.w, 0.0) + 0.5);
  var skin_mat = obj.world;
  if (slot_raw > 0u) {
    let base_j = slot_raw - 1u;
    var blended = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    if (weights.x > 0.0) { blended = blended + s_skin_joints[base_j + u32(joints.x + 0.5)] * weights.x; }
    if (weights.y > 0.0) { blended = blended + s_skin_joints[base_j + u32(joints.y + 0.5)] * weights.y; }
    if (weights.z > 0.0) { blended = blended + s_skin_joints[base_j + u32(joints.z + 0.5)] * weights.z; }
    if (weights.w > 0.0) { blended = blended + s_skin_joints[base_j + u32(joints.w + 0.5)] * weights.w; }
    if (obj.params1.z > 0.5) {
      blended[0].w = 0.0;
      blended[1].w = 0.0;
      blended[2].w = 0.0;
      blended[3].w = 1.0;
      skin_mat = obj.world * blended;
    } else {
      skin_mat = blended;
    }
  }`;

const KERNEL_SKIN_POS_ONLY = /* wgsl */ `
  let p4 = vec4<f32>(pos, 1.0);
  var wp = obj.world * p4;
  let slot_raw = u32(max(obj.params1.w, 0.0) + 0.5);
  if (slot_raw > 0u) {
    let base_j = slot_raw - 1u;
    var sp = vec4<f32>(0.0);
    if (weights.x > 0.0) { sp = sp + (s_skin_joints[base_j + u32(joints.x + 0.5)] * p4) * weights.x; }
    if (weights.y > 0.0) { sp = sp + (s_skin_joints[base_j + u32(joints.y + 0.5)] * p4) * weights.y; }
    if (weights.z > 0.0) { sp = sp + (s_skin_joints[base_j + u32(joints.z + 0.5)] * p4) * weights.z; }
    if (weights.w > 0.0) { sp = sp + (s_skin_joints[base_j + u32(joints.w + 0.5)] * p4) * weights.w; }
    if (obj.params1.z > 0.5) {
      wp = obj.world * vec4<f32>(sp.xyz, 1.0);
    } else {
      wp = sp;
    }
  }`;

export function kernelPbrVertex(
  skinned: boolean,
  withVertexColor = false,
  withVertexIndex = false,
): string {
  const transform = skinned ? 'skin_mat' : 'obj.world';
  const tangentBlock = withVertexColor
    ? `  let has_vcolor = tangent.w > 1.5;
  out.v_color = select(vec3<f32>(1.0, 1.0, 1.0), tangent.xyz, has_vcolor);
  let has_tangent = !has_vcolor && abs(tangent.w) > 0.5;
  if (has_tangent) {
    let wt = (${transform} * vec4<f32>(tangent.xyz, 0.0)).xyz;
    let t_len = length(wt);
    let t_norm = select(vec3<f32>(1.0, 0.0, 0.0), wt / t_len, t_len > 1e-6);
    out.world_t = vec4<f32>(t_norm, tangent.w * det_sign);
  } else {
    out.world_t = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }`
    : `  let wt = (${transform} * vec4<f32>(tangent.xyz, 0.0)).xyz;
  let t_len = length(wt);
  let t_norm = select(vec3<f32>(1.0, 0.0, 0.0), wt / t_len, t_len > 1e-6);
  out.world_t = vec4<f32>(t_norm, select(1.0, tangent.w, abs(tangent.w) > 0.5) * det_sign);`;
  return /* wgsl */ `struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) world_n: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) world_t: vec4<f32>,
  @location(4) tint: vec4<f32>,${withVertexColor ? '\n  @location(5) v_color: vec3<f32>,' : ''}
};

@vertex
fn vs_main(
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) tangent: vec4<f32>,${skinned ? KERNEL_SKIN_INPUTS : ''}${withVertexIndex ? '\n  @builtin(vertex_index) vertex_idx: u32,' : ''}
  @builtin(instance_index) inst: u32,
) -> VsOut {
  let obj = s_objects[s_instance_rows[inst]];${skinned ? KERNEL_SKIN_MATRIX : ''}
  let wp = ${transform} * vec4<f32>(pos, 1.0);
  var out: VsOut;
  out.pos = u_view.view_proj * wp;
  out.world_pos = wp.xyz;
  let c0 = (${transform})[0].xyz;
  let c1 = (${transform})[1].xyz;
  let c2 = (${transform})[2].xyz;
  // UE 5.8.1 LocalVertexFactory.ush: true inverse-transpose normal = cofactor(M) * sign(det(M)),
  // preserving outward normals and tangent handedness on negative-determinant mirrored instances.
  let det_sign = select(1.0, -1.0, dot(c0, cross(c1, c2)) < 0.0);
  let wn = (cross(c1, c2) * normal.x + cross(c2, c0) * normal.y + cross(c0, c1) * normal.z) * det_sign;
  let n_len = length(wn);
  out.world_n = select(vec3<f32>(0.0, 0.0, 0.0), wn / n_len, n_len > 1e-6);
${tangentBlock}
  out.uv = uv;
  let has_tint = obj.params0.w > 0.0;
  out.tint = select(vec4<f32>(1.0, 1.0, 1.0, 1.0), obj.params0, has_tint);
  return out;
}`;
}

export const KERNEL_LIGHT_FUNCTION_FALLBACK_WGSL = /* wgsl */ `fn kernel_light_modulation(light_index: u32, light: SceneLightGpu, world_pos: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(1.0);
}`;

function buildShadowFilterBody(
  compare: 'textureSampleCompareLevel' | 'textureSampleCompare',
  filterMode: KernelShadowFilterSpec,
  allowLocalShadows: boolean,
  canEarlyOut: boolean,
): string {
  const validity = canEarlyOut ? '1.0' : 'select(0.0, 1.0, in_bounds)';
  const pcf1Body = `  let lit = ${compare}(t_shadow, s_shadow, atlas_uv, base_depth);
  return vec2<f32>(lit, ${validity});`;
  const pcf3Body = `  let c_off_x = vec2<f32>(texel.x, 0.0);
  let c_off_y = vec2<f32>(0.0, texel.y);
  let u0 = atlas_uv;
  let u1 = clamp(atlas_uv + c_off_x, min_uv, max_uv);
  let u2 = clamp(atlas_uv - c_off_x, min_uv, max_uv);
  let u3 = clamp(atlas_uv + c_off_y, min_uv, max_uv);
  let u4 = clamp(atlas_uv - c_off_y, min_uv, max_uv);
  var sum = ${compare}(t_shadow, s_shadow, u0, base_depth);
  sum = sum + ${compare}(t_shadow, s_shadow, u1, clamp(base_depth + min(0.0, dot(grad_atlas, u1 - atlas_uv)), 0.0, 1.0));
  sum = sum + ${compare}(t_shadow, s_shadow, u2, clamp(base_depth + min(0.0, dot(grad_atlas, u2 - atlas_uv)), 0.0, 1.0));
  sum = sum + ${compare}(t_shadow, s_shadow, u3, clamp(base_depth + min(0.0, dot(grad_atlas, u3 - atlas_uv)), 0.0, 1.0));
  sum = sum + ${compare}(t_shadow, s_shadow, u4, clamp(base_depth + min(0.0, dot(grad_atlas, u4 - atlas_uv)), 0.0, 1.0));
  return vec2<f32>(sum * 0.2, ${validity});`;
  const pcf5Body = `  var sum5 = 0.0;
  for (var y = -2; y <= 2; y = y + 1) {
    for (var x = -2; x <= 2; x = x + 1) {
      let off = vec2<f32>(f32(x), f32(y)) * texel;
      let tap_uv = clamp(atlas_uv + off, min_uv, max_uv);
      let plane_dz = dot(grad_atlas, tap_uv - atlas_uv);
      let tap_d = clamp(base_depth + min(0.0, plane_dz), 0.0, 1.0);
      sum5 = sum5 + ${compare}(t_shadow, s_shadow, tap_uv, tap_d);
    }
  }
  return vec2<f32>(sum5 * 0.04, ${validity});`;
  const vogelBody = `  let rot = shadow_vogel_rotation(pixel_xy);
  var sum_v = 0.0;
  for (var vi = 0u; vi < 5u; vi = vi + 1u) {
    let pt = SHADOW_VOGEL_OFFSETS[vi];
    let off = vec2<f32>(pt.x * rot.x - pt.y * rot.y, pt.x * rot.y + pt.y * rot.x) * texel;
    let tap_uv = clamp(atlas_uv + off, min_uv, max_uv);
    let plane_dz = dot(grad_atlas, tap_uv - atlas_uv);
    let tap_d = clamp(base_depth + min(0.0, plane_dz), 0.0, 1.0);
    sum_v = sum_v + ${compare}(t_shadow, s_shadow, tap_uv, tap_d);
  }
  return vec2<f32>(sum_v * 0.2, ${validity});`;
  if (filterMode === 'all') {
    return `  let filter_profile = select(0u, render_flags & 0xfu, is_directional);
  if (filter_profile == 1u) {
${pcf1Body}
  }
  if (filter_profile == 3u) {
${pcf5Body}
  }
  if (filter_profile == 6u) {
${vogelBody}
  }
${pcf3Body}`;
  }
  if (filterMode === 'pcf3') return pcf3Body;
  const dirBody = filterMode === 'pcf1' ? pcf1Body : filterMode === 'pcf5' ? pcf5Body : vogelBody;
  if (!allowLocalShadows) return dirBody;
  return `  if (is_directional) {
${dirBody}
  }
${pcf3Body}`;
}

function buildPointShadowWgsl(
  compare: 'textureSampleCompareLevel' | 'textureSampleCompare',
  canEarlyOut: boolean,
): string {
  return `
fn sample_point_shadow_pcf(
  base_slot: u32,
  light_pos: vec3<f32>,
  near_z: f32,
  far_z: f32,
  world_pos: vec3<f32>,
  n: vec3<f32>,
  depth_bias: f32,
  normal_bias: f32,
) -> f32 {
  let ecs_bias_mode = u_view.point_shadow_bias.z > 0.5;
  var d = (world_pos + n * normal_bias) - light_pos;
  if (ecs_bias_mode) {
    let raw_to_light = light_pos - world_pos;
    let raw_dist = max(length(raw_to_light), 1e-4);
    let l_dir = raw_to_light / raw_dist;
    let cols_f = max(f32(max(u32(u_view.shadow_atlas_meta.z + 0.5), 1u)), 1.0);
    let face_res = max((1.0 / cols_f) / max(u_view.shadow_atlas_meta.x, 1e-6), 1.0);
    let normal_scale = select(2.0 * raw_dist / face_res, 1.0, u_view.point_shadow_bias.w > 0.5);
    let normal_off = n * (normal_bias * normal_scale);
    let depth_off = l_dir * min(max(depth_bias, 0.0), max(raw_dist - near_z * 0.5, 0.0));
    d = (world_pos + normal_off + depth_off) - light_pos;
  }
  let ad = abs(d);
  var face: u32 = 0u;
  var z_eye: f32 = 1.0;
  var ndc_xy = vec2<f32>(0.0);
  if (ad.x >= ad.y && ad.x >= ad.z) {
    if (d.x >= 0.0) {
      face = 0u;
      z_eye = d.x;
      ndc_xy = vec2<f32>(d.z, d.y) / z_eye;
    } else {
      face = 1u;
      z_eye = -d.x;
      ndc_xy = vec2<f32>(-d.z, d.y) / z_eye;
    }
  } else if (ad.y >= ad.x && ad.y >= ad.z) {
    if (d.y >= 0.0) {
      face = 2u;
      z_eye = d.y;
      ndc_xy = vec2<f32>(d.x, d.z) / z_eye;
    } else {
      face = 3u;
      z_eye = -d.y;
      ndc_xy = vec2<f32>(d.x, -d.z) / z_eye;
    }
  } else {
    if (d.z >= 0.0) {
      face = 4u;
      z_eye = d.z;
      ndc_xy = vec2<f32>(-d.x, d.y) / z_eye;
    } else {
      face = 5u;
      z_eye = -d.z;
      ndc_xy = vec2<f32>(d.x, d.y) / z_eye;
    }
  }
  let in_range = z_eye > near_z && z_eye < far_z;${
    canEarlyOut ? '\n  if (!in_range) { return 1.0; }' : ''
  }
  let tile_uv = clamp(vec2<f32>(ndc_xy.x * 0.5 + 0.5, 0.5 - ndc_xy.y * 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
  let slot = base_slot + face;
  let cols_u = max(u32(u_view.shadow_atlas_meta.z + 0.5), 1u);
  let cols = f32(cols_u);
  let rows = max(u_view.shadow_atlas_meta.w, 1.0);
  let col = f32(slot % cols_u);
  let row = f32(slot / cols_u);
  let rect_xy = vec2<f32>(col / cols, row / rows);
  let rect_zw = vec2<f32>(1.0 / cols, 1.0 / rows);
  let texel = u_view.shadow_atlas_meta.xy;
  let min_uv = rect_xy + texel;
  let max_uv = rect_xy + rect_zw - texel;
  let atlas_uv = clamp(rect_xy + tile_uv * rect_zw, min_uv, max_uv);
  let safe_z = max(z_eye, near_z);
  let ndc_z = (far_z * (safe_z - near_z)) / max(safe_z * (far_z - near_z), 1e-5);
  let cmp_depth = select(ndc_z - depth_bias, clamp(ndc_z - 0.0005, 0.0, 1.0), ecs_bias_mode);
  var sum = ${compare}(t_shadow, s_shadow, atlas_uv, cmp_depth);
  sum = sum + ${compare}(t_shadow, s_shadow, clamp(atlas_uv + vec2<f32>(texel.x, 0.0), min_uv, max_uv), cmp_depth);
  sum = sum + ${compare}(t_shadow, s_shadow, clamp(atlas_uv - vec2<f32>(texel.x, 0.0), min_uv, max_uv), cmp_depth);
  sum = sum + ${compare}(t_shadow, s_shadow, clamp(atlas_uv + vec2<f32>(0.0, texel.y), min_uv, max_uv), cmp_depth);
  sum = sum + ${compare}(t_shadow, s_shadow, clamp(atlas_uv - vec2<f32>(0.0, texel.y), min_uv, max_uv), cmp_depth);
  return ${canEarlyOut ? 'sum * 0.2' : 'select(1.0, sum * 0.2, in_range)'};
}

// Cube shadow of one light: [light index, first atlas slot, near, far], or x < 0 when it casts none.
fn point_shadow_for(light_idx: u32) -> vec4<f32> {
  for (var s: u32 = 0u; s < 4u; s = s + 1u) {
    let entry = u_view.point_shadows[s];
    if (entry.x == f32(light_idx)) {
      return entry;
    }
  }
  return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
}`;
}

export function kernelPbrLighting(
  compare: 'textureSampleCompareLevel' | 'textureSampleCompare',
  spec: KernelPbrLightingSpec = {},
): string {
  const filterMode: KernelShadowFilterSpec = spec.shadowFilterMode ?? 'all';
  const singleCascade = spec.singleCascade === true;
  const allowLocalShadows = spec.allowLocalShadows !== false;
  const canEarlyOut = compare === 'textureSampleCompareLevel';
  const needVogel = filterMode === 'all' || filterMode === 'vogel';
  const vogelHelpers = needVogel
    ? `const SHADOW_VOGEL_OFFSETS = array<vec2<f32>, 5>(
  vec2<f32>(0.3162277660, 0.0000000000),
  vec2<f32>(-0.4038735677, 0.3699812715),
  vec2<f32>(0.0618193228, -0.7043992982),
  vec2<f32>(0.5090564736, 0.6639740256),
  vec2<f32>(-0.9341812369, -0.1652435071),
);

fn shadow_vogel_rotation(pixel: vec2<f32>) -> vec2<f32> {
  let noise = fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
  let angle = noise * 6.28318530718;
  return vec2<f32>(cos(angle), sin(angle));
}

`
    : '';
  const filterBody = buildShadowFilterBody(compare, filterMode, allowLocalShadows, canEarlyOut);
  const pointShadowBlock = allowLocalShadows ? buildPointShadowWgsl(compare, canEarlyOut) : '';
  const evalShadowFn = singleCascade
    ? `fn eval_shadow(world_pos: vec3<f32>, n: vec3<f32>, cam_dist: f32, pixel_xy: vec2<f32>) -> f32 {
  if (u_view.light_meta.y == 0u) {
    return 1.0;
  }
  let s0 = sample_cascade_pcf(
    0u,
    world_pos,
    n,
    pixel_xy,
    true,
    u_view.ground_color_bias.w,
    u_view.clip_meta.y,
  );
  return select(1.0, s0.x, s0.y > 0.5);
}`
    : `fn eval_shadow(world_pos: vec3<f32>, n: vec3<f32>, cam_dist: f32, pixel_xy: vec2<f32>) -> f32 {
  if (u_view.light_meta.y == 0u) {
    return 1.0;
  }
  let cascade_count = max(1u, min(u_view.light_meta.w, 4u));
  var chosen: u32 = cascade_count - 1u;
  if (cascade_count > 1u) {
    if (cam_dist <= u_view.cascade_splits.x) {
      chosen = 0u;
    } else if (cascade_count > 2u && cam_dist <= u_view.cascade_splits.y) {
      chosen = 1u;
    } else if (cascade_count > 3u && cam_dist <= u_view.cascade_splits.z) {
      chosen = 2u;
    }
  }
  let s0 = sample_cascade_pcf(
    chosen,
    world_pos,
    n,
    pixel_xy,
    true,
    u_view.ground_color_bias.w,
    u_view.clip_meta.y,
  );
  if (s0.y > 0.5) {
    let blend_frac = clamp(u_view.cascade_splits.w, 0.0, 0.5);
    if (blend_frac > 0.001 && chosen + 1u < cascade_count) {
      var prev_dist = 0.0;
      var split_dist = u_view.cascade_splits.x;
      if (chosen == 1u) {
        prev_dist = u_view.cascade_splits.x;
        split_dist = u_view.cascade_splits.y;
      } else if (chosen == 2u) {
        prev_dist = u_view.cascade_splits.y;
        split_dist = u_view.cascade_splits.z;
      }
      let span = max(split_dist - prev_dist, 1e-4);
      let blend_start = split_dist - span * blend_frac;
      if (cam_dist > blend_start && cam_dist <= split_dist) {
        let s1 = sample_cascade_pcf(
          chosen + 1u,
          world_pos,
          n,
          pixel_xy,
          true,
          u_view.ground_color_bias.w,
          u_view.clip_meta.y,
        );
        if (s1.y > 0.5) {
          let t = smoothstep(blend_start, split_dist, cam_dist);
          return mix(s0.x, s1.x, t);
        }
      }
    }
    return s0.x;
  }
  if (chosen + 1u < cascade_count) {
    let s1 = sample_cascade_pcf(
      chosen + 1u,
      world_pos,
      n,
      pixel_xy,
      true,
      u_view.ground_color_bias.w,
      u_view.clip_meta.y,
    );
    return select(1.0, s1.x, s1.y > 0.5);
  }
  return 1.0;
}`;

  return /* wgsl */ `${KERNEL_LIGHT_FUNCTION_FALLBACK_WGSL}

${vogelHelpers}// Isidoro 2006 receiver-plane depth gradient (d_ndc_z / d_tile_uv) in Forward-Z [0, 1].
fn calc_receiver_plane_gradient(cascade_idx: u32, n: vec3<f32>) -> vec2<f32> {
  let m = u_view.cascade_vp[cascade_idx];
  let r0 = vec3<f32>(m[0].x, m[1].x, m[2].x);
  let r1 = vec3<f32>(m[0].y, m[1].y, m[2].y);
  let r2 = vec3<f32>(m[0].z, m[1].z, m[2].z);
  let sx = length(r0);
  let sy = length(r1);
  let sz = length(r2);
  if (!(sx > 1e-6 && sy > 1e-6 && sz > 1e-6)) {
    return vec2<f32>(0.0);
  }
  let nz = dot(r2, n) / sz;
  let num = vec2<f32>(
    -2.0 * dot(r0, n) * sz / (sx * sx),
    2.0 * dot(r1, n) * sz / (sy * sy),
  );
  let denom = max(abs(nz), length(vec3<f32>(num, nz)) * 0.0872665);
  if (!(denom > 1e-6)) {
    return vec2<f32>(0.0);
  }
  return num * select(-1.0, 1.0, nz >= 0.0) / denom;
}

fn decode_light_shadow_params(extra: vec4<f32>) -> vec3<f32> {
  if (extra.z < -0.5) {
    let packed = u32(round(-extra.z) - 1.0);
    let sh_int = f32(packed & 511u) * (1.0 / 511.0);
    let nbias = f32(packed >> 9u) * 0.0001;
    return vec3<f32>(sh_int, extra.w, nbias);
  }
  return vec3<f32>(clamp(extra.z, 0.0, 1.0), u_view.ground_color_bias.w, u_view.clip_meta.y);
}

fn sample_cascade_pcf(
  cascade_idx: u32,
  world_pos: vec3<f32>,
  n: vec3<f32>,
  pixel_xy: vec2<f32>,
  is_directional: bool,
  depth_bias: f32,
  normal_bias: f32,
) -> vec2<f32> {
  let shadow_clip = u_view.cascade_vp[cascade_idx] * vec4<f32>(world_pos + n * normal_bias, 1.0);
  let shadow_ndc = shadow_clip.xyz / max(shadow_clip.w, 1e-5);
  let tile_uv = vec2<f32>(shadow_ndc.x * 0.5 + 0.5, 0.5 - shadow_ndc.y * 0.5);
  let in_bounds = tile_uv.x >= 0.002 && tile_uv.x <= 0.998 &&
    tile_uv.y >= 0.002 && tile_uv.y <= 0.998 &&
    shadow_ndc.z >= 0.0 && shadow_ndc.z <= 1.0;${
      canEarlyOut ? '\n  if (!in_bounds) {\n    return vec2<f32>(1.0, 0.0);\n  }' : ''
    }
  let rect = u_view.cascade_atlas_rect[cascade_idx];
  let texel = u_view.shadow_atlas_meta.xy;
  let min_uv = rect.xy + texel * 1.5;
  let max_uv = rect.xy + rect.zw - texel * 1.5;
  let atlas_uv = clamp(rect.xy + tile_uv * rect.zw, min_uv, max_uv);
  let cmp_depth = shadow_ndc.z - depth_bias;
  let render_flags = u_view.view_flags.x;
  let use_plane_grad = is_directional && (render_flags & 16u) == 0u;
  let inv_rect = vec2<f32>(1.0) / max(rect.zw, vec2<f32>(1e-5));
  let tile_texel = texel * inv_rect;
  // Shadow raster pipelines run with zero hardware depthBiasSlopeScale so Three.js constant-bias
  // mode stays unbiased without duplicating shadow PSOs. In receiverPlane mode, supply the
  // equivalent 2-texel receiver-plane slope separation directly and share that budget with any
  // authored normalBias so they never double-stack.
  var grad = vec2<f32>(0.0);
  var slope_sep = 0.0;
  var normal_sep = 0.0;
  if (use_plane_grad) {
    grad = calc_receiver_plane_gradient(cascade_idx, n);
    let m_sh = u_view.cascade_vp[cascade_idx];
    let r2_sh = vec3<f32>(m_sh[0].z, m_sh[1].z, m_sh[2].z);
    let sz_sh = length(r2_sh);
    let abs_nz_sh = abs(dot(r2_sh, n)) / max(sz_sh, 1e-6);
    slope_sep = 2.0 * max(abs(grad.x) * tile_texel.x, abs(grad.y) * tile_texel.y);
    normal_sep = select(
      0.0,
      normal_bias * sz_sh / max(abs_nz_sh, 1e-4),
      abs_nz_sh > 1e-4 && normal_bias > 0.0,
    );
  }
  let receiver_slope_bias = select(0.0, max(slope_sep - normal_sep, 0.0), use_plane_grad);
  let grad_atlas = grad * inv_rect;
  let base_depth = clamp(cmp_depth - receiver_slope_bias, 0.0, 1.0);
${filterBody}
}
${pointShadowBlock}

${evalShadowFn}

${kernelPbrBrdfWgsl(spec)}`;
}

const KERNEL_PUNCTUAL_SHADOW = /* wgsl */ `
      if (atten > 0.0 && in.obj_meta.x != 0u && light.flags_meta.y != 0u && u_view.light_meta.y != 0u) {
        if (kind == 1u) {
          let p_cast = point_shadow_for(i);
          if (p_cast.x >= 0.0) {
            let p_slot = u32(p_cast.y);
            let p_sh_int = clamp(extra.z, 0.0, 1.0);
            let p_near = max(p_cast.z, 0.02);
            let p_far = max(p_cast.w, p_near + 0.5);
            let p_has_bias = light.direction_intensity.z > 0.5;
            let p_bias = select(u_view.ground_color_bias.w, light.direction_intensity.x, p_has_bias);
            let p_nbias = select(0.04, max(light.direction_intensity.y, 0.0), p_has_bias);
            let p_sh = sample_point_shadow_pcf(p_slot, light.position_range.xyz, p_near, p_far, in.world_pos, geom_n, p_bias, p_nbias);
            atten = atten * mix(1.0, p_sh, p_sh_int);
          }
        } else if (light.flags_meta.z > 0u) {
          let slot = min(light.flags_meta.z - 1u, 3u);
          let sp_sh = decode_light_shadow_params(extra);
          let sp = sample_cascade_pcf(slot, in.world_pos, geom_n, in.pos.xy, false, sp_sh.y, sp_sh.z);
          if (sp.y > 0.5) {
            atten = atten * mix(1.0, sp.x, sp_sh.x);
          }
        }
      }`;

/**
 * Opens the loop over the lights that can reach `position`, declaring `index` and `light`.
 * The body may `continue`; the caller closes the loop with `}`. Lights without a finite range
 * come first in light-table order, then local lights in tree order.
 */
export function kernelLightWalkOpen(index: string, light: string, position: string): string {
  const node = `${index}_node`;
  const next = `${index}_next`;
  const at = `${index}_at`;
  return /* wgsl */ `  var ${next}: u32 = 0u;
  for (var ${at}: u32 = 0u; ${at} != 0xffffffffu; ${at} = ${next}) {
    let ${node} = s_light_tree[${at}];
    let ${node}_in = all(${position} >= ${node}.box_min) && all(${position} <= ${node}.box_max);
    ${next} = select(${node}.skip, ${at} + 1u, ${node}_in && ${node}.light == 0xffffffffu);
    if (${next} <= ${at}) {
      ${next} = 0xffffffffu;
    }
    if (!${node}_in || ${node}.light == 0xffffffffu) {
      continue;
    }
    let ${index} = ${node}.light;
    let ${light} = s_lights[${index}];`;
}

function buildPbrPhysicalExtSetup(allowPhysicalExt: boolean): string {
  if (!allowPhysicalExt) return '';
  return `
  let clearcoat = clamp(u_mat.physical0.x, 0.0, 1.0);
  let cc_rough = clamp(u_mat.physical0.y, 0.045, 1.0);
  let sheen = clamp(u_mat.normal_extra.w, 0.0, 1.0);
  let sheen_rough = clamp(u_mat.physical0.z, 0.07, 1.0);
  let sheen_color = u_mat.physical1.rgb;
  let transmission = clamp(u_mat.physical1.w, 0.0, 1.0);
  let anisotropy = clamp(u_mat.physical2.x, 0.0, 1.0);
  let aniso_rot = u_mat.physical2.y;
  var aniso_t = vec3<f32>(1.0, 0.0, 0.0);
  var aniso_b = vec3<f32>(0.0, 1.0, 0.0);
  var aniso_geom_b = vec3<f32>(0.0, 1.0, 0.0);
  if (anisotropy > 0.001) {
    // UE 5.8.1 ShadingCommon.ush / BRDF.ush:
    // 1. Construct a strict unit-orthonormal geometric basis (geom_t, geom_b, geom_n) for IBL
    //    bent-normal fiber direction (aniso_geom_b), unaffected by high-frequency normal-map ripples.
    //    Without explicit vertex tangents, derive from uv_b first (latitude/meridian bitangent) so
    //    trapezoidal UV-sphere quads avoid diagonal du/dy sawtooth faceting.
    // 2. Orthonormalize against shading normal n via Gram-Schmidt for direct BRDF
    //    (aniso_t, aniso_b, n) so D_GGXaniso / Vis_SmithJointAniso satisfy
    //    (T.H)^2 + (B.H)^2 + (N.H)^2 == 1 with zero plateau clamp and zero grazing fireflies.
    let has_wt = abs(in.world_t.w) > 1e-4 && dot(in.world_t.xyz, in.world_t.xyz) > 1e-6;
    var geom_t = vec3<f32>(1.0, 0.0, 0.0);
    var geom_b = vec3<f32>(0.0, 1.0, 0.0);
    var t_hand = 1.0;
    if (has_wt) {
      t_hand = select(-1.0, 1.0, in.world_t.w >= 0.0);
      let g_proj_t = in.world_t.xyz - geom_n * dot(in.world_t.xyz, geom_n);
      let g_proj_t_len2 = dot(g_proj_t, g_proj_t);
      if (g_proj_t_len2 > 1e-8) {
        geom_t = g_proj_t * inverseSqrt(g_proj_t_len2);
        let g_raw_b = cross(geom_n, geom_t) * t_hand;
        let g_raw_b_len2 = dot(g_raw_b, g_raw_b);
        geom_b = select(vec3<f32>(0.0, 1.0, 0.0), g_raw_b * inverseSqrt(g_raw_b_len2), g_raw_b_len2 > 1e-12);
      } else {
        let g_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(geom_n.y) > 0.99);
        geom_t = normalize(cross(g_up, geom_n));
        geom_b = normalize(cross(geom_n, geom_t));
      }
    } else {
      let frame_sign = select(-1.0, 1.0, dot(cross(dpos_dx, dpos_dy), geom_n) >= 0.0);
      let q1perp = cross(dpos_dy, geom_n) * frame_sign;
      let q0perp = cross(geom_n, dpos_dx) * frame_sign;
      let uv_t = q1perp * duv_dx.x + q0perp * duv_dy.x;
      let uv_b = q1perp * duv_dx.y + q0perp * duv_dy.y;
      let uv_b_len2 = dot(uv_b, uv_b);
      let uv_t_len2 = dot(uv_t, uv_t);
      if (uv_b_len2 > 1e-20) {
        let raw_b = uv_b * inverseSqrt(uv_b_len2);
        let g_proj_b = raw_b - geom_n * dot(raw_b, geom_n);
        let g_proj_b_len2 = dot(g_proj_b, g_proj_b);
        if (g_proj_b_len2 > 1e-8) {
          geom_b = g_proj_b * inverseSqrt(g_proj_b_len2);
          t_hand = select(-1.0, 1.0, dot(cross(geom_b, geom_n), uv_t) >= 0.0);
          let g_raw_t = cross(geom_b, geom_n) * t_hand;
          let g_raw_t_len2 = dot(g_raw_t, g_raw_t);
          geom_t = select(vec3<f32>(1.0, 0.0, 0.0), g_raw_t * inverseSqrt(g_raw_t_len2), g_raw_t_len2 > 1e-12);
        } else {
          let g_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(geom_n.y) > 0.99);
          geom_t = normalize(cross(g_up, geom_n));
          geom_b = normalize(cross(geom_n, geom_t));
        }
      } else if (uv_t_len2 > 1e-20) {
        let raw_t = uv_t * inverseSqrt(uv_t_len2);
        let g_proj_t = raw_t - geom_n * dot(raw_t, geom_n);
        let g_proj_t_len2 = dot(g_proj_t, g_proj_t);
        if (g_proj_t_len2 > 1e-8) {
          geom_t = g_proj_t * inverseSqrt(g_proj_t_len2);
          geom_b = normalize(cross(geom_n, geom_t));
        } else {
          let g_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(geom_n.y) > 0.99);
          geom_t = normalize(cross(g_up, geom_n));
          geom_b = normalize(cross(geom_n, geom_t));
        }
      } else {
        let g_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(geom_n.y) > 0.99);
        geom_t = normalize(cross(g_up, geom_n));
        geom_b = normalize(cross(geom_n, geom_t));
      }
    }
    var base_t = geom_t;
    var base_b = geom_b;
    let proj_b = geom_b - n * dot(geom_b, n);
    let proj_b_len2 = dot(proj_b, proj_b);
    if (proj_b_len2 > 1e-8) {
      base_b = proj_b * inverseSqrt(proj_b_len2);
      let raw_t = cross(base_b, n) * t_hand;
      let raw_t_len2 = dot(raw_t, raw_t);
      base_t = select(geom_t, raw_t * inverseSqrt(raw_t_len2), raw_t_len2 > 1e-12);
    } else {
      let fallback_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.99);
      let fb_t = cross(fallback_up, n);
      let fb_t_len2 = dot(fb_t, fb_t);
      base_t = select(vec3<f32>(1.0, 0.0, 0.0), fb_t * inverseSqrt(fb_t_len2), fb_t_len2 > 1e-12);
      let fb_b = cross(n, base_t);
      let fb_b_len2 = dot(fb_b, fb_b);
      base_b = select(vec3<f32>(0.0, 1.0, 0.0), fb_b * inverseSqrt(fb_b_len2), fb_b_len2 > 1e-12);
    }
    let aniso_rot_p = aniso_rot - floor(aniso_rot * (1.0 / 3.14159265) + 0.25) * 3.14159265;
    let ca = cos(aniso_rot_p);
    let sa = sin(aniso_rot_p);
    aniso_t = base_t * ca + base_b * sa;
    aniso_b = base_b * ca - base_t * sa;
    aniso_geom_b = geom_b * ca - geom_t * sa;
  }`;
}

function buildPbrPunctualElseBlock(
  allowPunctualLights: boolean,
  extendedLights: boolean,
  localShadows: boolean,
  allowPhysicalExt: boolean,
  allowSourceExtents: boolean,
): string {
  if (!allowPunctualLights) {
    return ` else {
      continue;
    }`;
  }
  const decayBlock = extendedLights
    ? `      let extra = light.extra;
      let decay = extra.y;
      if (decay <= 0.0) {
        atten = 1.0;
      } else if (abs(decay - 2.0) < 0.001) {
        atten = 1.0 / dist_sq;
      } else {
        atten = 1.0 / pow(max(dist, 0.05), decay);
      }`
    : `      atten = 1.0 / dist_sq;`;
  const spotBlock = extendedLights
    ? `        let inner_cos = max(extra.x, outer_cos + 0.001);
        let cone = smoothstep(outer_cos, inner_cos, cos_theta);`
    : `        let inner_cos = min(1.0, outer_cos + (1.0 - outer_cos) * 0.35);
        let cone = smoothstep(outer_cos, max(inner_cos, outer_cos + 0.001), cos_theta);`;
  const sourceExtentBlock = allowSourceExtents
    ? `      let ps = punctual_specular_source(l, to_light, light.source_ext, n, v, roughness * roughness);
      spec_l = ps.l;
      spec_energy = ps.energy;
`
    : '';
  const specLine = allowPhysicalExt || allowSourceExtents ? '\n      spec_l = l;' : '';
  return ` else {
      let to_light = light.position_range.xyz - in.world_pos;
      let raw_dist_sq = dot(to_light, to_light);
      let rng = light.position_range.w;
      if (rng > 0.0 && rng < 1e8 && raw_dist_sq >= rng * rng) {
        continue;
      }
      let dist_sq = max(raw_dist_sq, 0.0025);
      let dist = sqrt(dist_sq);
      l = to_light / dist;${specLine}
${sourceExtentBlock}${decayBlock}
      if (rng > 0.0 && rng < 1e8) {
        let ratio = dist / rng;
        let win = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
        atten = atten * win * win;
      }
      if (kind == 2u) {
        let spot_dir = normalize(light.direction_intensity.xyz);
        let cos_theta = dot(-l, spot_dir);
        let outer_cos = light.color_outer_cos.w;
${spotBlock}
        atten = atten * cone;
      }${localShadows ? KERNEL_PUNCTUAL_SHADOW : ''}
    }`;
}

function buildPbrRectLightBlock(allowRectLights: boolean, allowPhysicalExt: boolean): string {
  if (!allowRectLights) return '';
  return `
    if (kind == 3u) {
      let half_w = light.direction_intensity.xyz * light.position_range.w;
      let extra_r = light.extra;
      let half_h = extra_r.xyz * extra_r.w;
      let lcol = light.color_outer_cos.rgb * light.direction_intensity.w;
      let rect_color = eval_rect_area_light(
        n, v, in.world_pos, ${allowPhysicalExt ? 'base * (1.0 - transmission)' : 'base'}, f0, spec_f90, roughness, metallic, ndotv,
        light.position_range.xyz, half_w, half_h, lcol,
      );
      if (any(rect_color > vec3<f32>(0.0))) {
        direct = direct + rect_color * kernel_light_modulation(i, light, in.world_pos);
      }
      continue;
    }`;
}

function buildDirShadowBlock(canEarlyOutShadow: boolean, allowSecondaryDirShadow: boolean): string {
  const primary = canEarlyOutShadow
    ? `      if (i == shadow_idx && light.flags_meta.y != 0u && in.obj_meta.x != 0u) {
        let dir_sh_int = decode_light_shadow_params(light.extra).x;
        if (dir_sh_int > 0.0 && light.direction_intensity.w > 0.0 && dot(n, l) > 0.0) {
          atten = mix(1.0, eval_shadow(in.world_pos, geom_n, cam_dist, in.pos.xy), dir_sh_int);
        }
      }`
    : `      if (i == shadow_idx && light.flags_meta.y != 0u) {
        let dir_sh_int = decode_light_shadow_params(light.extra).x;
        atten = mix(1.0, dir_shadow, dir_sh_int);
      }`;
  if (!allowSecondaryDirShadow) return primary;
  return `${primary} else if (
        in.obj_meta.x != 0u &&
        light.flags_meta.y != 0u &&
        light.flags_meta.z > 0u &&
        u_view.light_meta.y != 0u
      ) {
        let dir_slot = min(light.flags_meta.z - 1u, 3u);
        let dir_sh = decode_light_shadow_params(light.extra);
        let dir_sp = sample_cascade_pcf(dir_slot, in.world_pos, geom_n, in.pos.xy, true, dir_sh.y, dir_sh.z);
        if (dir_sp.y > 0.5) {
          atten = mix(1.0, dir_sp.x, dir_sh.x);
        }
      }`;
}

function buildDirectLightingBaseSetup(physical: boolean): string {
  return physical
    ? `  let ior = max(u_mat.physical0.w, 1.0);
  let ior_r = (ior - 1.0) / (ior + 1.0);
  let f0_dielectric = vec3<f32>(min(ior_r * ior_r, 1.0) * clamp(specular_intensity, 0.0, 2.0));
  let spec_f90 = mix(clamp(specular_intensity, 0.0, 1.0), 1.0, metallic);
  let f0 = mix(f0_dielectric, base, metallic);`
    : `  let f0 = mix(vec3<f32>(0.04), base, metallic);`;
}

function buildDirectLightingBrdfCall(
  allowPhysicalExt: boolean,
  allowSourceExtents: boolean,
): string {
  if (allowPhysicalExt) {
    return `eval_physical_brdf(n, v, l, spec_l, spec_energy, base, f0, roughness, metallic, ndotv, clearcoat, cc_rough, sheen, sheen_color, sheen_rough, transmission, anisotropy, aniso_t, aniso_b)`;
  }
  return allowSourceExtents
    ? `eval_pbr_brdf_ext(n, v, l, spec_l, spec_energy, base, f0, roughness, metallic, ndotv)`
    : `eval_pbr_brdf(n, v, l, base, f0, roughness, metallic, ndotv)`;
}

function buildDirectContactShadowBlock(allowContactShadow: boolean): string {
  if (!allowContactShadow) return '';
  return `
      if (!contact_applied) {
        contact_applied = true;
        if ((u_view.view_flags.x & 64u) != 0u && !is_transparent && in.obj_meta.x != 0u) {
          let c_dims = vec2<i32>(textureDimensions(t_scene_backdrop, 0));
          let c_px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), c_dims - vec2<i32>(1));
          atten = atten * textureLoad(t_scene_backdrop, c_px, 0).r;
        }
      }`;
}

// The geometry and normal inputs have been sampled by the material fragment.
export function kernelPbrDirectLighting(
  localShadows: boolean,
  extendedLights = false,
  physical = false,
  spec: KernelPbrDirectLightingSpec = {},
): string {
  const allowPhysicalExt = physical && spec.allowPhysicalExt !== false;
  const allowPunctualLights = spec.allowPunctualLights !== false;
  const allowRectLights = physical && extendedLights && spec.allowRectLights !== false;
  const allowSourceExtents = physical && extendedLights && spec.allowSourceExtents !== false;
  const allowContactShadow = physical && extendedLights && spec.allowContactShadow !== false;
  const allowSecondaryDirShadow = spec.allowSecondaryDirShadow ?? localShadows;
  const canEarlyOutShadow = spec.canEarlyOutShadow !== false;
  const useLightTree = allowPunctualLights || allowRectLights;
  const needsSpecL = allowPhysicalExt || allowSourceExtents;
  const physicalBaseSetup = buildDirectLightingBaseSetup(physical);
  const brdfCall = buildDirectLightingBrdfCall(allowPhysicalExt, allowSourceExtents);
  const channelFilter = extendedLights
    ? `    if ((in.obj_meta.y & light.flags_meta.w) == 0u) {
      continue;
    }
`
    : '';
  const contactShadowBlock = buildDirectContactShadowBlock(allowContactShadow);
  const preShadowHoist = canEarlyOutShadow
    ? ''
    : '\n  let dir_shadow = select(1.0, eval_shadow(in.world_pos, geom_n, cam_dist, in.pos.xy), in.obj_meta.x != 0u);';
  const dirShadowApply = buildDirShadowBlock(canEarlyOutShadow, allowSecondaryDirShadow);
  const lightLoopOpen = useLightTree
    ? kernelLightWalkOpen('i', 'light', 'in.world_pos')
    : `  let light_count = min(u_view.light_meta.x, arrayLength(&s_lights));
  for (var i: u32 = 0u; i < light_count; i = i + 1u) {
    let light = s_lights[i];`;
  return /* wgsl */ `  let to_cam = u_view.camera_pos_exposure.xyz - in.world_pos;
  let cam_dist = length(to_cam);
  let vp_row3 = vec3<f32>(u_view.view_proj[0].w, u_view.view_proj[1].w, u_view.view_proj[2].w);
  let is_ortho = dot(vp_row3, vp_row3) < 1e-8;
  let ortho_raw = -vec3<f32>(u_view.view_proj[0].z, u_view.view_proj[1].z, u_view.view_proj[2].z);
  let ortho_len = length(ortho_raw);
  let v_persp = to_cam / max(cam_dist, 1e-5);
  let v_ortho = select(v_persp, ortho_raw / ortho_len, ortho_len > 1e-8);
  let v = select(v_persp, v_ortho, is_ortho);
  let ndotv = max(dot(n, v), 0.001);
${physicalBaseSetup}${buildPbrPhysicalExtSetup(allowPhysicalExt)}

  let shadow_idx = u_view.light_meta.z;${preShadowHoist}

  var direct = vec3<f32>(0.0);${allowContactShadow ? '\n  var contact_applied = false;' : ''}
${lightLoopOpen}
${channelFilter}    let kind = light.flags_meta.x;${buildPbrRectLightBlock(allowRectLights, allowPhysicalExt)}
    var l = vec3<f32>(0.0, 1.0, 0.0);${needsSpecL ? '\n    var spec_l = l;\n    var spec_energy = 1.0;' : ''}
    var atten = 1.0;
    if (kind == 0u) {
      let d_len = length(light.direction_intensity.xyz);
      l = select(vec3<f32>(0.0, 1.0, 0.0), -light.direction_intensity.xyz / d_len, d_len > 1e-6);${needsSpecL ? '\n      spec_l = l;' : ''}
${dirShadowApply}${contactShadowBlock}
    }${buildPbrPunctualElseBlock(allowPunctualLights, extendedLights, localShadows, allowPhysicalExt, allowSourceExtents)}
    if (atten > 0.0 && dot(n, l) > 0.0) {
      let radiance = light.color_outer_cos.rgb * light.direction_intensity.w * atten * kernel_light_modulation(i, light, in.world_pos);
      direct = direct + ${brdfCall} * radiance;
    }
  }`;
}

function kernelShadowShader(
  skinned: boolean,
  matrixField: 'light_vp' | 'view_proj' = 'light_vp',
): string {
  return /* wgsl */ `
struct ShadowViewUniform {
  view_proj: mat4x4<f32>,
  light_vp: mat4x4<f32>,
};
${KERNEL_SCENE_OBJECT}
@group(0) @binding(0) var<uniform> u_view: ShadowViewUniform;
@group(2) @binding(0) var<storage, read> s_objects: array<SceneObjectGpu>;${skinned ? KERNEL_SKIN_BINDING : ''}
@group(3) @binding(0) var<storage, read> s_instance_rows: array<u32>;

@vertex
fn vs_shadow(
  @location(0) pos: vec3<f32>,${skinned ? KERNEL_SKIN_INPUTS : ''}
  @builtin(instance_index) inst: u32,
) -> @builtin(position) vec4<f32> {
  let obj = s_objects[s_instance_rows[inst]];${skinned ? KERNEL_SKIN_POS_ONLY : '\n  let wp = obj.world * vec4<f32>(pos, 1.0);'}
  return u_view.${matrixField} * wp;
}
`;
}

export const WGSL_KERNEL_SHADOW_DEPTH = kernelShadowShader(false, 'light_vp');
export const WGSL_KERNEL_SHADOW_SKINNED = kernelShadowShader(true, 'light_vp');
export const WGSL_KERNEL_DEPTH_PREPASS = kernelShadowShader(false, 'view_proj');
export const WGSL_KERNEL_DEPTH_PREPASS_SKINNED = kernelShadowShader(true, 'view_proj');

function kernelFallbackDepthShader(skinned: boolean): string {
  const skinBind = skinned
    ? `
@group(0) @binding(1) var t_bones: texture_2d<f32>;

fn fb_depth_load_bone(idx: u32) -> mat4x4<f32> {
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
  const skinIn = skinned
    ? `
  @location(4) joints: vec4<f32>,
  @location(5) weights: vec4<f32>,`
    : '';
  const skinPos = skinned
    ? `  let p4 = vec4<f32>(pos, 1.0);
  var wp = u_depth.world * p4;
  let slot_raw = u32(max(u_depth.skin_meta.x, 0.0) + 0.5);
  if (slot_raw > 0u) {
    let wsum = weights.x + weights.y + weights.z + weights.w;
    if (wsum > 1e-5) {
      let base_j = slot_raw - 1u;
      var sp = vec4<f32>(0.0);
      if (weights.x > 0.0) { sp = sp + (fb_depth_load_bone(base_j + u32(max(joints.x, 0.0) + 0.5)) * p4) * weights.x; }
      if (weights.y > 0.0) { sp = sp + (fb_depth_load_bone(base_j + u32(max(joints.y, 0.0) + 0.5)) * p4) * weights.y; }
      if (weights.z > 0.0) { sp = sp + (fb_depth_load_bone(base_j + u32(max(joints.z, 0.0) + 0.5)) * p4) * weights.z; }
      if (weights.w > 0.0) { sp = sp + (fb_depth_load_bone(base_j + u32(max(joints.w, 0.0) + 0.5)) * p4) * weights.w; }
      if (u_depth.skin_meta.y > 0.5) {
        wp = u_depth.world * vec4<f32>(sp.xyz, 1.0);
      } else {
        wp = sp;
      }
    }
  }`
    : `  let wp = u_depth.world * vec4<f32>(pos, 1.0);`;
  return /* wgsl */ `
struct FallbackDepthUniform {
  world: mat4x4<f32>,
  view_proj: mat4x4<f32>,
  skin_meta: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_depth: FallbackDepthUniform;${skinBind}

@vertex
fn vs_shadow(
  @location(0) pos: vec3<f32>,${skinIn}
) -> @builtin(position) vec4<f32> {
${skinPos}
  return u_depth.view_proj * wp;
}
`;
}

export const WGSL_KERNEL_FALLBACK_DEPTH = kernelFallbackDepthShader(false);
export const WGSL_KERNEL_FALLBACK_DEPTH_SKINNED = kernelFallbackDepthShader(true);

export const WGSL_KERNEL_CONTACT_SHADOW_MASK = /* wgsl */ `
struct ContactShadowUniform {
  view_proj: mat4x4<f32>,
  inv_view_proj: mat4x4<f32>,
  // xyz = normalized toward-light direction, w = contactShadowLength (world meters)
  light_dir_len: vec4<f32>,
  // x = near, y = far, z = isOrtho (0|1), w = enabled (0|1)
  proj_meta: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_cs: ContactShadowUniform;
@group(0) @binding(1) var t_depth: texture_depth_2d;

${KERNEL_FULLSCREEN_TRIANGLE}

fn cs_linear_depth(d: f32, near: f32, far: f32, is_ortho: bool) -> f32 {
  if (is_ortho) {
    return near + d * (far - near);
  }
  return (near * far) / max(far - d * (far - near), 1e-6);
}

fn cs_world_pos(pixel: vec2<i32>, dims: vec2<f32>, d: f32) -> vec3<f32> {
  let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / dims;
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, d, 1.0);
  let wp = u_cs.inv_view_proj * ndc;
  return wp.xyz / max(abs(wp.w), 1e-6) * select(-1.0, 1.0, wp.w >= 0.0);
}

fn cs_reconstruct_normal(pixel: vec2<i32>, idims: vec2<i32>, dims: vec2<f32>, d_c: f32, p_c: vec3<f32>) -> vec3<f32> {
  let p_l = clamp(pixel + vec2<i32>(-1, 0), vec2<i32>(0), idims - vec2<i32>(1));
  let p_r = clamp(pixel + vec2<i32>(1, 0), vec2<i32>(0), idims - vec2<i32>(1));
  let p_u = clamp(pixel + vec2<i32>(0, -1), vec2<i32>(0), idims - vec2<i32>(1));
  let p_d = clamp(pixel + vec2<i32>(0, 1), vec2<i32>(0), idims - vec2<i32>(1));
  let dl = textureLoad(t_depth, p_l, 0);
  let dr = textureLoad(t_depth, p_r, 0);
  let du = textureLoad(t_depth, p_u, 0);
  let dd = textureLoad(t_depth, p_d, 0);
  let use_r = abs(dr - d_c) < abs(dl - d_c);
  let use_d = abs(dd - d_c) < abs(du - d_c);
  let dx = select(p_c - cs_world_pos(p_l, dims, dl), cs_world_pos(p_r, dims, dr) - p_c, use_r);
  let dy = select(p_c - cs_world_pos(p_u, dims, du), cs_world_pos(p_d, dims, dd) - p_c, use_d);
  let n_raw = cross(dy, dx);
  let n_len = length(n_raw);
  if (n_len <= 1e-8) {
    return vec3<f32>(0.0, 1.0, 0.0);
  }
  return n_raw / n_len;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  if (u_cs.proj_meta.w < 0.5 || u_cs.light_dir_len.w <= 1e-4) {
    return vec4<f32>(1.0);
  }
  let idims = vec2<i32>(textureDimensions(t_depth, 0));
  let dims = vec2<f32>(idims);
  let origin_px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), idims - vec2<i32>(1));
  let d_c = textureLoad(t_depth, origin_px, 0);
  if (d_c >= 0.9999) {
    return vec4<f32>(1.0);
  }
  let near = max(u_cs.proj_meta.x, 1e-4);
  let far = max(u_cs.proj_meta.y, near + 0.1);
  let is_ortho = u_cs.proj_meta.z > 0.5;
  let pos_c = cs_world_pos(origin_px, dims, d_c);
  let n = cs_reconstruct_normal(origin_px, idims, dims, d_c, pos_c);
  let to_light = normalize(u_cs.light_dir_len.xyz);
  if (dot(n, to_light) <= 0.001) {
    return vec4<f32>(1.0);
  }
  let ray_len = u_cs.light_dir_len.w;
  let start_clip_raw = u_cs.view_proj * vec4<f32>(pos_c, 1.0);
  let start_dist_raw = select(abs(start_clip_raw.w), cs_linear_depth(d_c, near, far, true), is_ortho);
  let origin = pos_c + n * (0.002 * start_dist_raw);
  let clip_start = u_cs.view_proj * vec4<f32>(origin, 1.0);
  var clip_end = u_cs.view_proj * vec4<f32>(origin + to_light * ray_len, 1.0);
  let min_w = near * 0.5;
  if (!is_ortho && clip_end.w < min_w) {
    clip_end = mix(clip_start, clip_end, (clip_start.w - min_w) / max(clip_start.w - clip_end.w, 1e-6));
  }
  let screen_start = clip_start.xy / max(clip_start.w, 1e-6);
  let screen_end = clip_end.xy / max(clip_end.w, 1e-6);
  let pixel_span = length((screen_end - screen_start) * dims * 0.5);
  if (pixel_span < 1.5) {
    return vec4<f32>(1.0);
  }
  let steps = clamp(ceil(pixel_span / 3.0), 4.0, 10.0);
  let jitter = fract(52.9829189 * fract(dot(vec2<f32>(origin_px), vec2<f32>(0.06711056, 0.00583715))));
  let start_dist = select(clip_start.w, cs_linear_depth(clip_start.z / clip_start.w, near, far, true), is_ortho);
  let end_dist = select(clip_end.w, cs_linear_depth(clip_end.z / clip_end.w, near, far, true), is_ortho);
  let thickness = max(abs(end_dist - start_dist) / steps * 2.0, ray_len * 0.25) + start_dist * 0.002;
  let min_delta = start_dist * 0.0008;
  for (var i = 0.0; i < steps; i = i + 1.0) {
    let t = (i + 0.25 + 0.5 * jitter) / steps;
    let clip = mix(clip_start, clip_end, t);
    let ndc = clip.xyz / max(clip.w, 1e-6);
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) {
      break;
    }
    let px = clamp(vec2<i32>(uv * dims), vec2<i32>(0), idims - vec2<i32>(1));
    if (all(px == origin_px)) {
      continue;
    }
    let scene_d = textureLoad(t_depth, px, 0);
    if (scene_d >= 0.9999) {
      continue;
    }
    let scene_dist = cs_linear_depth(scene_d, near, far, is_ortho);
    let ray_dist = select(clip.w, cs_linear_depth(ndc.z, near, far, true), is_ortho);
    let delta = ray_dist - scene_dist;
    if (delta > min_delta && delta < thickness) {
      return vec4<f32>(t * t, 1.0, 1.0, 1.0);
    }
  }
  return vec4<f32>(1.0);
}
`;

function kernelShadowMaskedShader(skinned: boolean): string {
  return /* wgsl */ `
struct ShadowViewUniform {
  view_proj: mat4x4<f32>,
  light_vp: mat4x4<f32>,
};
${KERNEL_STANDARD_MATERIAL_UNIFORM}
${KERNEL_SCENE_OBJECT}
@group(0) @binding(0) var<uniform> u_view: ShadowViewUniform;
@group(1) @binding(0) var<uniform> u_mat: MaterialUniform;
@group(1) @binding(1) var t_albedo: texture_2d<f32>;
@group(1) @binding(2) var s_albedo: sampler;
@group(2) @binding(0) var<storage, read> s_objects: array<SceneObjectGpu>;${skinned ? KERNEL_SKIN_BINDING : ''}
@group(3) @binding(0) var<storage, read> s_instance_rows: array<u32>;

${kernelWgslTransformUv('u_mat', 'transform_mat_uv')}

struct ShadowMaskedVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) alpha_mul: f32,
};

@vertex
fn vs_shadow(
  @location(0) pos: vec3<f32>,
  @location(2) uv: vec2<f32>,${skinned ? KERNEL_SKIN_INPUTS : ''}
  @builtin(instance_index) inst: u32,
) -> ShadowMaskedVsOut {
  let obj = s_objects[s_instance_rows[inst]];${skinned ? KERNEL_SKIN_MATRIX : ''}
  var out: ShadowMaskedVsOut;
  out.pos = u_view.light_vp * (${skinned ? 'skin_mat' : 'obj.world'} * vec4<f32>(pos, 1.0));
  out.uv = uv;
  out.alpha_mul = select(1.0, obj.params0.a, obj.params0.w > 0.0);
  return out;
}

@fragment
fn fs_shadow_masked(in: ShadowMaskedVsOut) {
  let mat_uv = transform_mat_uv(in.uv);
  let mat_flags = u32(u_mat.pbr_params.w + 0.5);
  let sample_uv = select(mat_uv, vec2<f32>(mat_uv.x, 1.0 - mat_uv.y), (mat_flags & 16u) != 0u);
  let tex_a = textureSample(t_albedo, s_albedo, sample_uv).a;
  let alpha = clamp(tex_a * u_mat.albedo.a * in.alpha_mul, 0.0, 1.0);
  if ((mat_flags & 2u) != 0u && alpha <= u_mat.pbr_params.z) {
    discard;
  }
}
`;
}

export const WGSL_KERNEL_SHADOW_MASKED = kernelShadowMaskedShader(false);
export const WGSL_KERNEL_SHADOW_MASKED_SKINNED = kernelShadowMaskedShader(true);

export const WGSL_KERNEL_SKYBOX = /* wgsl */ `
struct SkyUniform {
  inv_view_proj: mat4x4<f32>,
  zenith_intensity: vec4<f32>,
  horizon_pad: vec4<f32>,
  ground_pad: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_sky: SkyUniform;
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
@fragment
fn skybox_fs(in: VsOut) -> @location(0) vec4<f32> {
  let near_w = u_sky.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
  let far_w = u_sky.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
  let dir = normalize(far_w.xyz / max(abs(far_w.w), 1e-5) - near_w.xyz / max(abs(near_w.w), 1e-5));
  let y = dir.y;
  var col = u_sky.horizon_pad.rgb;
  if (y >= 0.0) {
    col = mix(u_sky.horizon_pad.rgb, u_sky.zenith_intensity.rgb, pow(clamp(y, 0.0, 1.0), 0.65));
  } else {
    col = mix(u_sky.horizon_pad.rgb, u_sky.ground_pad.rgb, pow(clamp(-y, 0.0, 1.0), 0.5));
  }
  return vec4<f32>(col * u_sky.zenith_intensity.w, 1.0);
}
`;

export const WGSL_KERNEL_BLOOM_BLUR_V = /* wgsl */ `
struct BloomUniform {
  params: vec4<f32>,
};
@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_src: sampler;
@group(0) @binding(2) var<uniform> u_bloom: BloomUniform;
${KERNEL_FULLSCREEN_TRIANGLE}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let dy = vec2<f32>(0.0, u_bloom.params.w * 1.5);
  var acc = textureSample(t_src, s_src, in.uv).rgb * 0.227027;
  acc = acc + textureSample(t_src, s_src, in.uv + dy).rgb * 0.1945946;
  acc = acc + textureSample(t_src, s_src, in.uv - dy).rgb * 0.1945946;
  acc = acc + textureSample(t_src, s_src, in.uv + dy * 2.0).rgb * 0.1216216;
  acc = acc + textureSample(t_src, s_src, in.uv - dy * 2.0).rgb * 0.1216216;
  acc = acc + textureSample(t_src, s_src, in.uv + dy * 3.0).rgb * 0.0702703;
  acc = acc + textureSample(t_src, s_src, in.uv - dy * 3.0).rgb * 0.0702703;
  return vec4<f32>(acc, 1.0);
}
`;

export const WGSL_KERNEL_BLOOM_COMPOSITE = /* wgsl */ `
struct BloomUniform {
  params: vec4<f32>,
};
@group(0) @binding(0) var t_bloom: texture_2d<f32>;
@group(0) @binding(1) var s_bloom: sampler;
@group(0) @binding(2) var<uniform> u_bloom: BloomUniform;
${KERNEL_FULLSCREEN_TRIANGLE}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let b = textureSample(t_bloom, s_bloom, in.uv).rgb * u_bloom.params.y;
  return vec4<f32>(b, 1.0);
}
`;

/** The portable shader requests mip zero inside its non-uniform edge branch. */
export function kernelFxaaShader(fixedMip: boolean): string {
  const sample = (uv: string) =>
    fixedMip
      ? `textureSampleLevel(t_ldr, s_ldr, ${uv}, 0.0)`
      : `textureSample(t_ldr, s_ldr, ${uv})`;
  return /* wgsl */ `
struct FxaaUniform {
  inv_size: vec4<f32>,${fixedMip ? '' : ' // x=1/w, y=1/h'}
};
@group(0) @binding(0) var t_ldr: texture_2d<f32>;
@group(0) @binding(1) var s_ldr: sampler;
@group(0) @binding(2) var<uniform> u_fxaa: FxaaUniform;
${KERNEL_FULLSCREEN_TRIANGLE}
fn luma(rgb: vec3<f32>) -> f32 {
  return dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let px = u_fxaa.inv_size.xy;
  let center = textureSample(t_ldr, s_ldr, in.uv);
  let rgb_nw = textureSample(t_ldr, s_ldr, in.uv + vec2<f32>(-px.x, -px.y)).rgb;
  let rgb_ne = textureSample(t_ldr, s_ldr, in.uv + vec2<f32>(px.x, -px.y)).rgb;
  let rgb_sw = textureSample(t_ldr, s_ldr, in.uv + vec2<f32>(-px.x, px.y)).rgb;
  let rgb_se = textureSample(t_ldr, s_ldr, in.uv + vec2<f32>(px.x, px.y)).rgb;
  let l_m = luma(center.rgb);
  let l_nw = luma(rgb_nw);
  let l_ne = luma(rgb_ne);
  let l_sw = luma(rgb_sw);
  let l_se = luma(rgb_se);
  let l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
  let l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
  if (l_max - l_min < max(0.0312, l_max * 0.125)) {
    return center;
  }
  var dir = vec2<f32>(-((l_nw + l_ne) - (l_sw + l_se)), (l_nw + l_sw) - (l_ne + l_se));
  let dir_reduce = max((l_nw + l_ne + l_sw + l_se) * 0.03125, 0.0078125);
  let rcp_dir_min = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
  dir = clamp(dir * rcp_dir_min, vec2<f32>(-8.0), vec2<f32>(8.0)) * px;
  let rgba_a = 0.5 * (
    ${sample('in.uv + dir * (1.0 / 3.0 - 0.5)')} +
    ${sample('in.uv + dir * (2.0 / 3.0 - 0.5)')}
  );
  let rgba_b = rgba_a * 0.5 + 0.25 * (
    ${sample('in.uv + dir * -0.5')} +
    ${sample('in.uv + dir * 0.5')}
  );
  let l_b = luma(rgba_b.rgb);
  let blended = select(rgba_b.rgb, rgba_a.rgb, l_b < l_min || l_b > l_max);
  return vec4<f32>(blended, center.a);
}
`;
}

export function kernelDebugLinesShader(): string {
  return /* wgsl */ `
struct DebugViewUniform {
  view_proj: mat4x4<f32>,
  exposure: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_view: DebugViewUniform;
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
};
@vertex
fn vs_main(@location(0) pos: vec3<f32>, @location(1) color: vec4<f32>) -> VsOut {
  var o: VsOut;
  o.pos = u_view.view_proj * vec4<f32>(pos, 1.0);
  o.color = color;
  return o;
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return vec4<f32>(in.color.rgb * u_view.exposure.x, in.color.a);
}
`;
}
