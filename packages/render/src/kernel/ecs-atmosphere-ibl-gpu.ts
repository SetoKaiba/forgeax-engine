// GPU in-place Atmosphere sky cubemap + PMREM IBL generator for `EcsEnvSync`.
// Allocates persistent GPU cubemap/LUT textures once and updates them in-place inside an
// `environment`-stage `KernelRenderFeature` whenever atmosphere medium, sun, or skylight tint
// changes, eliminating synchronous ~12 ms CPU raymarch/PMREM spikes and per-update texture churn.
// Formulas match `../environment/atmosphere-cpu.ts` and `@forgeax/engine-render-kernel` `env-pmrem.ts`.

import {
  type BindingSetId,
  type EnvironmentCubemapTint,
  type KernelAssetApi,
  type KernelError,
  type KernelOwnedAssetApi,
  type KernelRenderFeature,
  type KernelStandardPipelineFrame,
  ok,
  type Result,
  type SamplerId,
  type ShaderProgramId,
  TEXTURE_FORMAT_RGBA16_FLOAT,
  type TextureId,
} from '@forgeax/engine-render-kernel';
import {
  atmosphereMediumKey,
  atmosphereQuantizedKey,
  type ExtractedAtmosphereState,
} from '../environment/atmosphere-cpu';

export const FEATURE_ATMOSPHERE_IBL = 'kernel.atmosphere-ibl';
export const ATMO_IBL_FACE_SIZE = 16;
export const ATMO_IBL_MIP_COUNT = 3;

const TRANS_W = 128;
const TRANS_H = 32;
const MULTI_W = 16;
const MULTI_H = 16;
const UBO_FLOATS = 44; // 11 vec4s = 176 bytes
const GPU_TEX_USAGE_RENDER_SAMPLE = 0x10 | 0x04;
const GPU_TEX_USAGE_PMREM = 0x10 | 0x04 | 0x02 | 0x01;

const FULLSCREEN_VS_WGSL = /* wgsl */ `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0));
}
`;

const COMMON_UBO_WGSL = /* wgsl */ `
const PI: f32 = 3.141592653589793;
const INV_PI: f32 = 0.3183098861837907;
const INV_4_PI: f32 = 0.07957747154594767;
const GOLDEN_ANGLE: f32 = 2.399963229728653;
const FP16_MAX: f32 = 65504.0;

struct AtmoIblUniforms {
  // xyz: observer_km, w: r0 (km)
  observer_r0: vec4<f32>,
  // xyz: rayleigh (km^-1), w: invRayleighH (km^-1)
  rayleigh: vec4<f32>,
  // x: mieScat, y: mieExt, z: invMieH, w: mieG
  mie: vec4<f32>,
  // xyz: absorption (km^-1), w: absPeak (km)
  absorption: vec4<f32>,
  // xyz: groundAlbedo, w: invAbsHalfW (km^-1)
  ground_absw: vec4<f32>,
  // x: atmoH (km), y: topR (km), z: hSpan (km), w: msScale
  geom_ms: vec4<f32>,
  // xyz: towardSun (unit), w: faceBase (0 or 3)
  sun_face: vec4<f32>,
  // xyz: skyLight (linear RGB), w: dstSize (16 / 8 / 4)
  skylight_size: vec4<f32>,
  // xyz: specularTint, w: mode (0 = mip0, 1 = mip1 spec, 2 = mip2 diffuse)
  spec_tint_mode: vec4<f32>,
  // xyz: diffuseTopTint, w: 0
  diff_top: vec4<f32>,
  // xyz: diffuseBottomTint, w: 0
  diff_bottom: vec4<f32>,
};

fn intersect_sphere_dist(p: vec3<f32>, d: vec3<f32>, radius: f32) -> vec3<f32> {
  let b = dot(p, d);
  let len_p = length(p);
  let c = (len_p - radius) * (len_p + radius);
  let disc = b * b - c;
  if (disc < 0.0) {
    return vec3<f32>(0.0, 0.0, 0.0);
  }
  let root = sqrt(disc);
  return vec3<f32>(-b - root, -b + root, 1.0);
}

fn segment_integral(ext: vec3<f32>, dist: f32) -> vec3<f32> {
  let x = ext * dist;
  let small = dist * (vec3<f32>(1.0) - x * 0.5 + (x * x) * (1.0 / 6.0));
  let regular = (vec3<f32>(1.0) - exp(-x)) / max(ext, vec3<f32>(1e-20));
  return select(regular, small, x < vec3<f32>(0.001));
}

fn cube_face_dir(face: u32, u: f32, v: f32) -> vec3<f32> {
  switch (face) {
    case 0u: { return vec3<f32>(1.0, -v, -u); }
    case 1u: { return vec3<f32>(-1.0, -v, u); }
    case 2u: { return vec3<f32>(u, 1.0, v); }
    case 3u: { return vec3<f32>(u, -1.0, -v); }
    case 4u: { return vec3<f32>(u, -v, 1.0); }
    default: { return vec3<f32>(-u, -v, -1.0); }
  }
}

fn sanitize_rgb(rgb: vec3<f32>) -> vec3<f32> {
  return clamp(rgb, vec3<f32>(0.0), vec3<f32>(FP16_MAX));
}
`;

const SOLAR_TRANS_LUT_WGSL = /* wgsl */ `
fn sample_solar_trans_lut(p: vec3<f32>, s: vec3<f32>) -> vec3<f32> {
  let r0 = u_ibl.observer_r0.w;
  let top_r = u_ibl.geom_ms.y;
  let h_span = u_ibl.geom_ms.z;
  let rad = length(p);
  if (rad <= r0) {
    if (rad < r0 || dot(p, s) < 0.0) {
      return vec3<f32>(0.0);
    }
  } else {
    let g_hit = intersect_sphere_dist(p, s, r0);
    if (g_hit.z > 0.5 && (g_hit.x > 0.0 || g_hit.y > 0.0)) {
      return vec3<f32>(0.0);
    }
  }
  var q = p;
  var q_rad = rad;
  if (q_rad > top_r) {
    let t_hit = intersect_sphere_dist(q, s, top_r);
    if (t_hit.z < 0.5 || t_hit.x < 0.0) {
      return vec3<f32>(1.0);
    }
    q = q + s * t_hit.x;
    q_rad = length(q);
  }
  let clamped_r = clamp(q_rad, r0, top_r);
  let mu = dot(q, s) / max(q_rad, 0.0001);
  let rho = sqrt(max((clamped_r - r0) * (clamped_r + r0), 0.0));
  let dist = max(
    -clamped_r * mu + sqrt(max(clamped_r * clamped_r * mu * mu + (top_r - clamped_r) * (top_r + clamped_r), 0.0)),
    0.0,
  );
  let d_min = top_r - clamped_r;
  let d_max = rho + h_span;
  let u = clamp((dist - d_min) / max(d_max - d_min, 1e-5), 0.0, 1.0);
  let v = clamp(rho / max(h_span, 1e-5), 0.0, 1.0);
  let hw_uv = vec2<f32>(
    (u * ${TRANS_W - 1}.0 + 0.5) * (1.0 / ${TRANS_W}.0),
    (v * ${TRANS_H - 1}.0 + 0.5) * (1.0 / ${TRANS_H}.0),
  );
  return textureSampleLevel(t_trans, s_linear, hw_uv, 0.0).rgb;
}
`;

function buildTransmittanceWgsl(): string {
  return /* wgsl */ `
${FULLSCREEN_VS_WGSL}
${COMMON_UBO_WGSL}

@group(0) @binding(0) var<uniform> u_ibl: AtmoIblUniforms;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let u = clamp((in.pos.x - 0.5) * (1.0 / ${TRANS_W - 1}.0), 0.0, 1.0);
  let v = clamp((in.pos.y - 0.5) * (1.0 / ${TRANS_H - 1}.0), 0.0, 1.0);
  let r0 = u_ibl.observer_r0.w;
  let top_r = u_ibl.geom_ms.y;
  let h_span = u_ibl.geom_ms.z;
  let rho = h_span * v;
  let radius = sqrt(rho * rho + r0 * r0);
  let d_min = top_r - radius;
  let d_max = rho + h_span;
  let top_diff_sq = (top_r - radius) * (top_r + radius);
  let dist = d_min + (d_max - d_min) * u;
  var mu = 1.0;
  if (dist > 1e-5) {
    mu = clamp((top_diff_sq - dist * dist) / max(2.0 * radius * dist, 1e-8), -1.0, 1.0);
  }
  let dx = sqrt(max(1.0 - mu * mu, 0.0));
  let dy = mu;
  let hit = intersect_sphere_dist(vec3<f32>(0.0, radius, 0.0), vec3<f32>(dx, dy, 0.0), top_r);
  let step = select(0.0, max(hit.y, 0.0) * (1.0 / 64.0), hit.z > 0.5);
  var tau = vec3<f32>(0.0);
  for (var i = 0u; i < 64u; i = i + 1u) {
    let t = (f32(i) + 0.5) * step;
    let h = max(0.0, length(vec2<f32>(dx * t, radius + dy * t)) - r0);
    let dr = exp(-h * u_ibl.rayleigh.w);
    let dm = exp(-h * u_ibl.mie.z);
    let da = max(0.0, 1.0 - abs(h - u_ibl.absorption.w) * u_ibl.ground_absw.w);
    let ext = u_ibl.rayleigh.rgb * dr + vec3<f32>(u_ibl.mie.y * dm) + u_ibl.absorption.rgb * da;
    tau = tau + ext * step;
  }
  return vec4<f32>(exp(-tau), 1.0);
}
`;
}

function buildMultiScatteringWgsl(): string {
  return /* wgsl */ `
${FULLSCREEN_VS_WGSL}
${COMMON_UBO_WGSL}

@group(0) @binding(0) var<uniform> u_ibl: AtmoIblUniforms;
@group(0) @binding(1) var t_trans: texture_2d<f32>;
@group(0) @binding(2) var s_linear: sampler;

${SOLAR_TRANS_LUT_WGSL}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let ux = clamp((in.pos.x - 0.5) * (1.0 / ${MULTI_W - 1}.0), 0.0, 1.0);
  let uy = clamp((in.pos.y - 0.5) * (1.0 / ${MULTI_H - 1}.0), 0.0, 1.0);
  let r0 = u_ibl.observer_r0.w;
  let atmo_h = u_ibl.geom_ms.x;
  let top_r = u_ibl.geom_ms.y;
  let oy = r0 + max(0.001, uy * atmo_h);
  let mu = ux * 2.0 - 1.0;
  let sun = vec3<f32>(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
  let origin = vec3<f32>(0.0, oy, 0.0);
  var accum_lum = vec3<f32>(0.0);
  var accum_fb = vec3<f32>(0.0);
  for (var a = 0u; a < 32u; a = a + 1u) {
    let dy = 1.0 - 2.0 * (f32(a) + 0.5) * (1.0 / 32.0);
    let phi = f32(a) * GOLDEN_ANGLE;
    let rad = sqrt(max(1.0 - dy * dy, 0.0));
    let d = vec3<f32>(rad * cos(phi), dy, rad * sin(phi));
    let t_hit = intersect_sphere_dist(origin, d, top_r);
    if (t_hit.z < 0.5 || t_hit.y <= 0.0) { continue; }
    let start = max(0.0, t_hit.x);
    var end = t_hit.y;
    let g_hit = intersect_sphere_dist(origin, d, r0);
    if (g_hit.z > 0.5 && g_hit.x >= 0.0) {
      end = min(end, g_hit.x);
    }
    let step = max(0.0, end - start) * (1.0 / 16.0);
    if (step <= 0.0) { continue; }
    var thr = vec3<f32>(1.0);
    var ray_lum = vec3<f32>(0.0);
    var ray_fb = vec3<f32>(0.0);
    for (var i = 0u; i < 16u; i = i + 1u) {
      let p = origin + d * (start + (f32(i) + 0.5) * step);
      let h = max(0.0, length(p) - r0);
      let dr = exp(-h * u_ibl.rayleigh.w);
      let dm = exp(-h * u_ibl.mie.z);
      let da = max(0.0, 1.0 - abs(h - u_ibl.absorption.w) * u_ibl.ground_absw.w);
      let sc = u_ibl.rayleigh.rgb * dr + vec3<f32>(u_ibl.mie.x * dm);
      let ext = u_ibl.rayleigh.rgb * dr + vec3<f32>(u_ibl.mie.y * dm) + u_ibl.absorption.rgb * da;
      let w = thr * segment_integral(ext, step) * sc;
      let solar = sample_solar_trans_lut(p, sun);
      ray_lum = ray_lum + w * solar * INV_4_PI;
      ray_fb = ray_fb + w;
      thr = thr * exp(-ext * step);
    }
    let hit_p = origin + d * end;
    let h_len = length(hit_p);
    if (h_len <= r0 + 0.005 && h_len > 1e-6) {
      let n_hit = hit_p / h_len;
      let n_dot_s = max(0.0, dot(n_hit, sun));
      if (n_dot_s > 0.0) {
        let solar = sample_solar_trans_lut(n_hit * (r0 + 0.001), sun);
        ray_lum = ray_lum + thr * u_ibl.ground_absw.rgb * (n_dot_s * INV_PI) * solar;
      }
    }
    accum_lum = accum_lum + ray_lum;
    accum_fb = accum_fb + ray_fb;
  }
  let lum = accum_lum * (1.0 / 32.0);
  let r = clamp(accum_fb * (1.0 / 32.0), vec3<f32>(0.0), vec3<f32>(1.0));
  let r2 = r * r;
  let series = vec3<f32>(1.0) + r + r2 + r2 * r + r2 * r2;
  return vec4<f32>(sanitize_rgb(lum * series), 1.0);
}
`;
}

function buildSkyCube3FaceWgsl(): string {
  return /* wgsl */ `
${FULLSCREEN_VS_WGSL}
${COMMON_UBO_WGSL}

struct Cube3Out {
  @location(0) f0: vec4<f32>,
  @location(1) f1: vec4<f32>,
  @location(2) f2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_ibl: AtmoIblUniforms;
@group(0) @binding(1) var t_trans: texture_2d<f32>;
@group(0) @binding(2) var t_multi: texture_2d<f32>;
@group(0) @binding(3) var s_linear: sampler;

${SOLAR_TRANS_LUT_WGSL}

fn sample_multi_lut(mu_s: f32, norm_h: f32) -> vec3<f32> {
  let u = clamp(mu_s * 0.5 + 0.5, 0.0, 1.0);
  let v = clamp(norm_h, 0.0, 1.0);
  let hw_uv = vec2<f32>(
    (u * ${MULTI_W - 1}.0 + 0.5) * (1.0 / ${MULTI_W}.0),
    (v * ${MULTI_H - 1}.0 + 0.5) * (1.0 / ${MULTI_H}.0),
  );
  return textureSampleLevel(t_multi, s_linear, hw_uv, 0.0).rgb;
}

fn integrate_sky_face(face: u32, u: f32, v: f32) -> vec4<f32> {
  let sky_light = max(u_ibl.skylight_size.rgb, vec3<f32>(0.0));
  if (sky_light.r <= 0.0 && sky_light.g <= 0.0 && sky_light.b <= 0.0) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  let d = normalize(cube_face_dir(face, u, v));
  let s = u_ibl.sun_face.xyz;
  let origin = u_ibl.observer_r0.xyz;
  let r0 = u_ibl.observer_r0.w;
  let atmo_h = u_ibl.geom_ms.x;
  let top_r = u_ibl.geom_ms.y;
  let ms_scale = u_ibl.geom_ms.w;

  let t_hit = intersect_sphere_dist(origin, d, top_r);
  if (t_hit.z < 0.5 || t_hit.y <= 0.0) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  let start = max(0.0, t_hit.x);
  var end = t_hit.y;
  let g_hit = intersect_sphere_dist(origin, d, r0);
  if (g_hit.z > 0.5 && g_hit.x >= 0.0) {
    end = min(end, g_hit.x);
  }
  let seg_len = end - start;
  if (seg_len <= 0.0) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let mu = dot(d, s);
  let phase_r = (3.0 / (16.0 * PI)) * (1.0 + mu * mu);
  let g = u_ibl.mie.w;
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * mu, 1e-4);
  let phase_m = ((1.0 - g2) * INV_4_PI) / (denom * sqrt(denom));

  var lum = vec3<f32>(0.0);
  var thr = vec3<f32>(1.0);
  let inv_atmo_h = 1.0 / max(atmo_h, 1e-5);
  for (var i = 0u; i < 32u; i = i + 1u) {
    let t0 = f32(i) * (1.0 / 32.0);
    let t1 = f32(i + 1u) * (1.0 / 32.0);
    let b0 = t0 * t0 * seg_len;
    let b1 = t1 * t1 * seg_len;
    let step = b1 - b0;
    let dist = start + b0 + step * 0.5;
    let p = origin + d * dist;
    let len_p = length(p);
    let h = max(0.0, len_p - r0);
    let dr = exp(-h * u_ibl.rayleigh.w);
    let dm = exp(-h * u_ibl.mie.z);
    let da = max(0.0, 1.0 - abs(h - u_ibl.absorption.w) * u_ibl.ground_absw.w);
    let r_sc = u_ibl.rayleigh.rgb * dr;
    let m_sc = vec3<f32>(u_ibl.mie.x * dm);
    let ext = r_sc + vec3<f32>(u_ibl.mie.y * dm) + u_ibl.absorption.rgb * da;
    let solar = sample_solar_trans_lut(p, s);
    let mu_s = select(0.0, dot(p, s) / len_p, len_p > 1e-6);
    let ms = sample_multi_lut(mu_s, h * inv_atmo_h) * ms_scale;
    let src = solar * (r_sc * phase_r + m_sc * phase_m) + ms * (r_sc + m_sc);
    lum = lum + thr * src * segment_integral(ext, step);
    thr = thr * exp(-ext * step);
  }
  return vec4<f32>(sanitize_rgb(lum * sky_light), 1.0);
}

@fragment
fn fs_main(in: VsOut) -> Cube3Out {
  let u = in.pos.x * (2.0 / ${ATMO_IBL_FACE_SIZE}.0) - 1.0;
  let v = in.pos.y * (2.0 / ${ATMO_IBL_FACE_SIZE}.0) - 1.0;
  let base_face = u32(round(u_ibl.sun_face.w));
  return Cube3Out(
    integrate_sky_face(base_face, u, v),
    integrate_sky_face(base_face + 1u, u, v),
    integrate_sky_face(base_face + 2u, u, v),
  );
}
`;
}

function buildPmremMip0Wgsl(): string {
  return /* wgsl */ `
${FULLSCREEN_VS_WGSL}
${COMMON_UBO_WGSL}

struct Cube3Out {
  @location(0) f0: vec4<f32>,
  @location(1) f1: vec4<f32>,
  @location(2) f2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_ibl: AtmoIblUniforms;
@group(0) @binding(1) var t_base_cube: texture_cube<f32>;
@group(0) @binding(2) var s_nearest: sampler;

fn sample_mip0(face: u32, u: f32, v: f32) -> vec4<f32> {
  let dir = cube_face_dir(face, u, v);
  let col = textureSampleLevel(t_base_cube, s_nearest, dir, 0.0).rgb * u_ibl.spec_tint_mode.rgb;
  return vec4<f32>(sanitize_rgb(col), 1.0);
}

@fragment
fn fs_main(in: VsOut) -> Cube3Out {
  let u = in.pos.x * (2.0 / ${ATMO_IBL_FACE_SIZE}.0) - 1.0;
  let v = in.pos.y * (2.0 / ${ATMO_IBL_FACE_SIZE}.0) - 1.0;
  let base_face = u32(round(u_ibl.sun_face.w));
  return Cube3Out(
    sample_mip0(base_face, u, v),
    sample_mip0(base_face + 1u, u, v),
    sample_mip0(base_face + 2u, u, v),
  );
}
`;
}

function buildPmremConvolveWgsl(): string {
  return /* wgsl */ `
${FULLSCREEN_VS_WGSL}
${COMMON_UBO_WGSL}

struct Cube3Out {
  @location(0) f0: vec4<f32>,
  @location(1) f1: vec4<f32>,
  @location(2) f2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_ibl: AtmoIblUniforms;
@group(0) @binding(1) var t_base_cube: texture_cube<f32>;
@group(0) @binding(2) var s_nearest: sampler;

fn convolve_face(face: u32, u: f32, v: f32) -> vec4<f32> {
  let n = normalize(cube_face_dir(face, u, v));
  var sum = vec3<f32>(0.0);
  var norm_w = 0.0;
  let inv_src = 2.0 / ${ATMO_IBL_FACE_SIZE}.0;
  for (var p = 0u; p < 3u; p = p + 1u) {
    let pos_face = p * 2u;
    for (var y = 0u; y < ${ATMO_IBL_FACE_SIZE}u; y = y + 1u) {
      let sv = (f32(y) + 0.5) * inv_src - 1.0;
      for (var x = 0u; x < ${ATMO_IBL_FACE_SIZE}u; x = x + 1u) {
        let su = (f32(x) + 0.5) * inv_src - 1.0;
        let raw = cube_face_dir(pos_face, su, sv);
        let r2 = dot(raw, raw);
        let inv_len = inverseSqrt(r2);
        let d = raw * inv_len;
        let dw = inv_len / r2;
        let nd = dot(n, d);
        let sample_dir = select(-raw, raw, nd >= 0.0);
        let w = abs(nd) * dw;
        let col = textureSampleLevel(t_base_cube, s_nearest, sample_dir, 0.0).rgb;
        sum = sum + col * w;
        norm_w = norm_w + w;
      }
    }
  }
  var rgb = select(vec3<f32>(0.0), sum / norm_w, norm_w > 1e-6);
  if (u_ibl.spec_tint_mode.w < 1.5) {
    rgb = rgb * u_ibl.spec_tint_mode.rgb;
  } else {
    let t = n.y * 0.5 + 0.5;
    rgb = rgb * mix(u_ibl.diff_bottom.rgb, u_ibl.diff_top.rgb, t);
  }
  return vec4<f32>(sanitize_rgb(rgb), 1.0);
}

@fragment
fn fs_main(in: VsOut) -> Cube3Out {
  let inv_dst = 2.0 / max(u_ibl.skylight_size.w, 1.0);
  let u = in.pos.x * inv_dst - 1.0;
  let v = in.pos.y * inv_dst - 1.0;
  let base_face = u32(round(u_ibl.sun_face.w));
  return Cube3Out(
    convolve_face(base_face, u, v),
    convolve_face(base_face + 1u, u, v),
    convolve_face(base_face + 2u, u, v),
  );
}
`;
}

export type AtmosphereIblDeferChecker = (
  prevMediumKey: string,
  prevTowardSun: readonly [number, number, number],
  prevSkyLight: readonly [number, number, number],
  prevCapturedAtSeconds: number | undefined,
) => boolean;

interface AtmoIblGpuResources {
  readonly transShader: ShaderProgramId;
  readonly multiShader: ShaderProgramId;
  readonly skyCubeShader: ShaderProgramId;
  readonly pmremMip0Shader: ShaderProgramId;
  readonly pmremConvolveShader: ShaderProgramId;
  readonly linearSampler: SamplerId;
  readonly nearestSampler: SamplerId;
  readonly transTex: TextureId;
  readonly multiTex: TextureId;
  readonly baseCubeTex: TextureId;
  readonly pmremCubeTex: TextureId;
}

function createAtmoIblGpuResources(
  assets: KernelAssetApi & KernelOwnedAssetApi,
): Result<AtmoIblGpuResources, KernelError> {
  const regSingle = (code: string, label: string) =>
    assets.registerShaderProgram({
      code,
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: 0,
      colorFormats: ['rgba16float'],
      label,
    });
  const regCube3 = (code: string, label: string) =>
    assets.registerShaderProgram({
      code,
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: 0,
      colorTargets: [
        { format: 'rgba16float' },
        { format: 'rgba16float' },
        { format: 'rgba16float' },
      ],
      label,
    });

  const createdShaders: ShaderProgramId[] = [];
  const createdSamplers: SamplerId[] = [];
  const createdTextures: TextureId[] = [];
  const cleanup = () => {
    for (const s of createdShaders) assets.destroyShaderProgram(s);
    for (const smp of createdSamplers) assets.destroySampler(smp);
    for (const t of createdTextures) assets.destroyTexture(t);
  };

  const transShader = regSingle(buildTransmittanceWgsl(), `${FEATURE_ATMOSPHERE_IBL}.trans`);
  if (!transShader.ok) return transShader;
  createdShaders.push(transShader.value);

  const multiShader = regSingle(buildMultiScatteringWgsl(), `${FEATURE_ATMOSPHERE_IBL}.multi`);
  if (!multiShader.ok) {
    cleanup();
    return multiShader;
  }
  createdShaders.push(multiShader.value);

  const skyCubeShader = regCube3(buildSkyCube3FaceWgsl(), `${FEATURE_ATMOSPHERE_IBL}.sky-cube`);
  if (!skyCubeShader.ok) {
    cleanup();
    return skyCubeShader;
  }
  createdShaders.push(skyCubeShader.value);

  const pmremMip0Shader = regCube3(buildPmremMip0Wgsl(), `${FEATURE_ATMOSPHERE_IBL}.pmrem-m0`);
  if (!pmremMip0Shader.ok) {
    cleanup();
    return pmremMip0Shader;
  }
  createdShaders.push(pmremMip0Shader.value);

  const pmremConvolveShader = regCube3(
    buildPmremConvolveWgsl(),
    `${FEATURE_ATMOSPHERE_IBL}.pmrem-conv`,
  );
  if (!pmremConvolveShader.ok) {
    cleanup();
    return pmremConvolveShader;
  }
  createdShaders.push(pmremConvolveShader.value);

  const linearSampler = assets.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
    label: `${FEATURE_ATMOSPHERE_IBL}.linear`,
  });
  if (!linearSampler.ok) {
    cleanup();
    return linearSampler;
  }
  createdSamplers.push(linearSampler.value);

  const nearestSampler = assets.createSampler({
    magFilter: 'nearest',
    minFilter: 'nearest',
    mipmapFilter: 'nearest',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    addressModeW: 'clamp-to-edge',
    label: `${FEATURE_ATMOSPHERE_IBL}.nearest`,
  });
  if (!nearestSampler.ok) {
    cleanup();
    return nearestSampler;
  }
  createdSamplers.push(nearestSampler.value);

  const transTex = assets.createTexture({
    width: TRANS_W,
    height: TRANS_H,
    format: TEXTURE_FORMAT_RGBA16_FLOAT,
    usage: GPU_TEX_USAGE_RENDER_SAMPLE,
    mipLevelCount: 1,
    arrayLayerCount: 1,
    label: `${FEATURE_ATMOSPHERE_IBL}.trans.tex`,
  });
  if (!transTex.ok) {
    cleanup();
    return transTex;
  }
  createdTextures.push(transTex.value);

  const multiTex = assets.createTexture({
    width: MULTI_W,
    height: MULTI_H,
    format: TEXTURE_FORMAT_RGBA16_FLOAT,
    usage: GPU_TEX_USAGE_RENDER_SAMPLE,
    mipLevelCount: 1,
    arrayLayerCount: 1,
    label: `${FEATURE_ATMOSPHERE_IBL}.multi.tex`,
  });
  if (!multiTex.ok) {
    cleanup();
    return multiTex;
  }
  createdTextures.push(multiTex.value);

  const baseCubeTex = assets.createTexture({
    width: ATMO_IBL_FACE_SIZE,
    height: ATMO_IBL_FACE_SIZE,
    format: TEXTURE_FORMAT_RGBA16_FLOAT,
    usage: GPU_TEX_USAGE_RENDER_SAMPLE,
    mipLevelCount: 1,
    arrayLayerCount: 6,
    label: `${FEATURE_ATMOSPHERE_IBL}.base-cube`,
  });
  if (!baseCubeTex.ok) {
    cleanup();
    return baseCubeTex;
  }
  createdTextures.push(baseCubeTex.value);

  const pmremCubeTex = assets.createTexture({
    width: ATMO_IBL_FACE_SIZE,
    height: ATMO_IBL_FACE_SIZE,
    format: TEXTURE_FORMAT_RGBA16_FLOAT,
    usage: GPU_TEX_USAGE_PMREM,
    mipLevelCount: ATMO_IBL_MIP_COUNT,
    arrayLayerCount: 6,
    label: 'ecs.env-pmrem.atmosphere-sky',
  });
  if (!pmremCubeTex.ok) {
    cleanup();
    return pmremCubeTex;
  }

  return ok({
    transShader: transShader.value,
    multiShader: multiShader.value,
    skyCubeShader: skyCubeShader.value,
    pmremMip0Shader: pmremMip0Shader.value,
    pmremConvolveShader: pmremConvolveShader.value,
    linearSampler: linearSampler.value,
    nearestSampler: nearestSampler.value,
    transTex: transTex.value,
    multiTex: multiTex.value,
    baseCubeTex: baseCubeTex.value,
    pmremCubeTex: pmremCubeTex.value,
  });
}

function packAtmoIblUniforms(
  out: Float32Array,
  atmo: ExtractedAtmosphereState,
  skyLight: readonly [number, number, number],
  tint: EnvironmentCubemapTint | undefined,
): void {
  const p = atmo.params;
  const r0 = Math.max(1e-3, p.planetRadius * 0.001);
  const atmoH = Math.max(1e-3, p.atmosphereHeight * 0.001);
  const topR = r0 + atmoH;
  const px = -p.groundOrigin[0] * 0.001;
  const py = r0 - p.groundOrigin[1] * 0.001;
  const pz = -p.groundOrigin[2] * 0.001;
  const rad = Math.hypot(px, py, pz);
  let ox = 0;
  let oy = r0 + 0.001;
  let oz = 0;
  if (rad > 0.0001) {
    const scale = Math.max(rad, r0 + 0.001) / rad;
    ox = px * scale;
    oy = py * scale;
    oz = pz * scale;
  }

  const mieScat = Math.max(0, p.mieScattering * 1000);
  const mieAbs = Math.max(0, p.mieAbsorption * 1000);
  const sLen = Math.hypot(atmo.towardSun[0], atmo.towardSun[1], atmo.towardSun[2]);
  const sx = sLen > 1e-6 ? atmo.towardSun[0] / sLen : 0;
  const sy = sLen > 1e-6 ? atmo.towardSun[1] / sLen : 1;
  const sz = sLen > 1e-6 ? atmo.towardSun[2] / sLen : 0;

  out[0] = ox;
  out[1] = oy;
  out[2] = oz;
  out[3] = r0;

  out[4] = Math.max(0, p.rayleighScattering[0] * 1000);
  out[5] = Math.max(0, p.rayleighScattering[1] * 1000);
  out[6] = Math.max(0, p.rayleighScattering[2] * 1000);
  out[7] = 1 / Math.max(1e-3, p.rayleighScaleHeight * 0.001);

  out[8] = mieScat;
  out[9] = mieScat + mieAbs;
  out[10] = 1 / Math.max(1e-3, p.mieScaleHeight * 0.001);
  out[11] = Math.max(-0.99, Math.min(0.99, p.mieAnisotropy));

  out[12] = Math.max(0, p.absorption[0] * 1000);
  out[13] = Math.max(0, p.absorption[1] * 1000);
  out[14] = Math.max(0, p.absorption[2] * 1000);
  out[15] = Math.max(0, p.absorptionPeakHeight * 0.001);

  out[16] = Math.max(0, Math.min(1, p.groundAlbedo[0]));
  out[17] = Math.max(0, Math.min(1, p.groundAlbedo[1]));
  out[18] = Math.max(0, Math.min(1, p.groundAlbedo[2]));
  out[19] = 1 / Math.max(1e-3, p.absorptionHalfWidth * 0.001);

  out[20] = atmoH;
  out[21] = topR;
  out[22] = Math.sqrt((topR - r0) * (topR + r0));
  out[23] = Math.max(0, p.multipleScattering);

  out[24] = sx;
  out[25] = sy;
  out[26] = sz;
  out[27] = 0;

  out[28] = Math.max(0, skyLight[0]);
  out[29] = Math.max(0, skyLight[1]);
  out[30] = Math.max(0, skyLight[2]);
  out[31] = ATMO_IBL_FACE_SIZE;

  out[32] = tint?.specular[0] ?? 1;
  out[33] = tint?.specular[1] ?? 1;
  out[34] = tint?.specular[2] ?? 1;
  out[35] = 0;

  out[36] = tint?.diffuseTop[0] ?? 1;
  out[37] = tint?.diffuseTop[1] ?? 1;
  out[38] = tint?.diffuseTop[2] ?? 1;
  out[39] = 0;

  out[40] = tint?.diffuseBottom[0] ?? 1;
  out[41] = tint?.diffuseBottom[1] ?? 1;
  out[42] = tint?.diffuseBottom[2] ?? 1;
  out[43] = 0;
}

export class EcsAtmosphereIblGpu {
  readonly pmremTextureId: TextureId;
  readonly feature: KernelRenderFeature<KernelStandardPipelineFrame>;
  private readonly gpu: AtmoIblGpuResources;
  private readonly uboF32 = new Float32Array(UBO_FLOATS);
  private readonly uboBytes: Uint8Array;
  private initialized = false;
  private lastMediumOnlyKey = '';
  private lastMediumWithTintKey = '';
  private lastBaseKey = '';
  private lastFullKey = '';
  private lastTowardSun: [number, number, number] = [0, 1, 0];
  private lastSkyLight: [number, number, number] = [0, 0, 0];
  private capturedAtSeconds: number | undefined;
  private mediumDirty = true;
  private baseDirty = true;
  private pmremDirty = true;

  private constructor(gpu: AtmoIblGpuResources) {
    this.gpu = gpu;
    this.pmremTextureId = gpu.pmremCubeTex;
    this.uboBytes = new Uint8Array(this.uboF32.buffer);
    this.feature = this.buildFeature();
  }

  static create(
    assets: KernelAssetApi & KernelOwnedAssetApi,
  ): Result<EcsAtmosphereIblGpu, KernelError> {
    const gpuRes = createAtmoIblGpuResources(assets);
    if (!gpuRes.ok) return gpuRes;
    return ok(new EcsAtmosphereIblGpu(gpuRes.value));
  }

  update(
    atmo: ExtractedAtmosphereState,
    skyLight: readonly [number, number, number],
    tint: EnvironmentCubemapTint | undefined,
    tintKey: string,
    elapsedSeconds: number | undefined,
    canDefer: AtmosphereIblDeferChecker,
  ): void {
    const mediumOnlyKey = atmosphereMediumKey(atmo.params);
    const mediumWithTintKey = `${mediumOnlyKey}#${tintKey}`;
    const baseKey = atmosphereQuantizedKey(atmo.params, atmo.towardSun, skyLight);
    const fullKey = `${baseKey}#${tintKey}`;

    if (this.initialized) {
      if (this.lastFullKey === fullKey) return;
      if (
        canDefer(
          this.lastMediumWithTintKey,
          this.lastTowardSun,
          this.lastSkyLight,
          this.capturedAtSeconds,
        )
      ) {
        return;
      }
    }

    packAtmoIblUniforms(this.uboF32, atmo, skyLight, tint);
    if (!this.initialized || this.lastMediumOnlyKey !== mediumOnlyKey) {
      this.mediumDirty = true;
      this.baseDirty = true;
    } else if (this.lastBaseKey !== baseKey) {
      this.baseDirty = true;
    }
    this.pmremDirty = true;

    this.initialized = true;
    this.lastMediumOnlyKey = mediumOnlyKey;
    this.lastMediumWithTintKey = mediumWithTintKey;
    this.lastBaseKey = baseKey;
    this.lastFullKey = fullKey;
    this.lastTowardSun[0] = atmo.towardSun[0];
    this.lastTowardSun[1] = atmo.towardSun[1];
    this.lastTowardSun[2] = atmo.towardSun[2];
    this.lastSkyLight[0] = skyLight[0];
    this.lastSkyLight[1] = skyLight[1];
    this.lastSkyLight[2] = skyLight[2];
    this.capturedAtSeconds = elapsedSeconds;
  }

  private buildFeature(): KernelRenderFeature<KernelStandardPipelineFrame> {
    const gpu = this.gpu;
    const uboF32 = this.uboF32;
    const uboBytes = this.uboBytes;

    return {
      name: FEATURE_ATMOSPHERE_IBL,
      stage: 'environment',
      enabled: true,
      install: (builder) => {
        const transH = builder.importTexture(
          `${FEATURE_ATMOSPHERE_IBL}.trans`,
          { format: 'rgba16float', width: TRANS_W, height: TRANS_H },
          () => gpu.transTex,
        );
        if (!transH.ok) return transH;
        const multiH = builder.importTexture(
          `${FEATURE_ATMOSPHERE_IBL}.multi`,
          { format: 'rgba16float', width: MULTI_W, height: MULTI_H },
          () => gpu.multiTex,
        );
        if (!multiH.ok) return multiH;
        const baseCubeH = builder.importTexture(
          `${FEATURE_ATMOSPHERE_IBL}.base-cube`,
          {
            format: 'rgba16float',
            width: ATMO_IBL_FACE_SIZE,
            height: ATMO_IBL_FACE_SIZE,
            arrayLayerCount: 6,
            mipLevelCount: 1,
          },
          () => gpu.baseCubeTex,
        );
        if (!baseCubeH.ok) return baseCubeH;
        const pmremCubeH = builder.importTexture(
          `${FEATURE_ATMOSPHERE_IBL}.pmrem-cube`,
          {
            format: 'rgba16float',
            width: ATMO_IBL_FACE_SIZE,
            height: ATMO_IBL_FACE_SIZE,
            arrayLayerCount: 6,
            mipLevelCount: ATMO_IBL_MIP_COUNT,
          },
          () => gpu.pmremCubeTex,
        );
        if (!pmremCubeH.ok) return pmremCubeH;

        let transBg = 0;
        const pTrans = builder.addRasterPass(`${FEATURE_ATMOSPHERE_IBL}.lut.trans`, {
          when: () => this.mediumDirty,
          colorAttachments: [
            { target: transH.value, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
          ],
          prepare: (_frame, res) => {
            const slice = res.writeUniform(uboBytes);
            const b = res.beginBindingSet();
            b.bindUniformSlice(0, slice.offset, slice.length);
            transBg = b.finish();
          },
          encode: (pass) => {
            if (transBg !== 0) pass.drawFullscreen(gpu.transShader, transBg as BindingSetId);
          },
        });
        if (!pTrans.ok) return pTrans;

        let multiBg = 0;
        const pMulti = builder.addRasterPass(`${FEATURE_ATMOSPHERE_IBL}.lut.multi`, {
          when: () => this.mediumDirty,
          reads: [transH.value],
          colorAttachments: [
            { target: multiH.value, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
          ],
          prepare: (_frame, res) => {
            const slice = res.writeUniform(uboBytes);
            const b = res.beginBindingSet();
            b.bindUniformSlice(0, slice.offset, slice.length);
            res.bindTexture(b, 1, transH.value);
            b.bindSampler(2, gpu.linearSampler);
            multiBg = b.finish();
          },
          encode: (pass) => {
            if (multiBg !== 0) {
              pass.drawFullscreen(gpu.multiShader, multiBg as BindingSetId);
              this.mediumDirty = false;
            }
          },
        });
        if (!pMulti.ok) return pMulti;

        for (let group = 0; group < 2; group++) {
          const faceBase = group * 3;
          let skyBg = 0;
          const pSky = builder.addRasterPass(`${FEATURE_ATMOSPHERE_IBL}.base.${group}`, {
            when: () => this.baseDirty,
            reads: [transH.value, multiH.value],
            colorAttachments: [
              {
                target: baseCubeH.value,
                arrayLayer: faceBase,
                mipLevel: 0,
                loadOp: 'clear',
                storeOp: 'store',
                clearColor: [0, 0, 0, 1],
              },
              {
                target: baseCubeH.value,
                arrayLayer: faceBase + 1,
                mipLevel: 0,
                loadOp: 'clear',
                storeOp: 'store',
                clearColor: [0, 0, 0, 1],
              },
              {
                target: baseCubeH.value,
                arrayLayer: faceBase + 2,
                mipLevel: 0,
                loadOp: 'clear',
                storeOp: 'store',
                clearColor: [0, 0, 0, 1],
              },
            ],
            prepare: (_frame, res) => {
              uboF32[27] = faceBase;
              const slice = res.writeUniform(uboBytes);
              const b = res.beginBindingSet();
              b.bindUniformSlice(0, slice.offset, slice.length);
              res.bindTexture(b, 1, transH.value);
              res.bindTexture(b, 2, multiH.value);
              b.bindSampler(3, gpu.linearSampler);
              skyBg = b.finish();
            },
            encode: (pass) => {
              if (skyBg !== 0) {
                pass.drawFullscreen(gpu.skyCubeShader, skyBg as BindingSetId);
                if (group === 1) this.baseDirty = false;
              }
            },
          });
          if (!pSky.ok) return pSky;
        }

        const mipSpecs = [
          { mip: 0, size: ATMO_IBL_FACE_SIZE, mode: 0, shader: gpu.pmremMip0Shader },
          { mip: 1, size: ATMO_IBL_FACE_SIZE >> 1, mode: 1, shader: gpu.pmremConvolveShader },
          { mip: 2, size: ATMO_IBL_FACE_SIZE >> 2, mode: 2, shader: gpu.pmremConvolveShader },
        ] as const;

        for (let mIdx = 0; mIdx < mipSpecs.length; mIdx++) {
          const spec = mipSpecs[mIdx] as (typeof mipSpecs)[number];
          for (let group = 0; group < 2; group++) {
            const faceBase = group * 3;
            const isFinal = mIdx === mipSpecs.length - 1 && group === 1;
            let pmremBg = 0;
            const pPmrem = builder.addRasterPass(
              `${FEATURE_ATMOSPHERE_IBL}.pmrem.m${spec.mip}.${group}`,
              {
                when: () => this.pmremDirty,
                reads: [baseCubeH.value],
                colorAttachments: [
                  {
                    target: pmremCubeH.value,
                    arrayLayer: faceBase,
                    mipLevel: spec.mip,
                    loadOp: 'clear',
                    storeOp: 'store',
                    clearColor: [0, 0, 0, 1],
                  },
                  {
                    target: pmremCubeH.value,
                    arrayLayer: faceBase + 1,
                    mipLevel: spec.mip,
                    loadOp: 'clear',
                    storeOp: 'store',
                    clearColor: [0, 0, 0, 1],
                  },
                  {
                    target: pmremCubeH.value,
                    arrayLayer: faceBase + 2,
                    mipLevel: spec.mip,
                    loadOp: 'clear',
                    storeOp: 'store',
                    clearColor: [0, 0, 0, 1],
                  },
                ],
                prepare: (_frame, res) => {
                  uboF32[27] = faceBase;
                  uboF32[31] = spec.size;
                  uboF32[35] = spec.mode;
                  const slice = res.writeUniform(uboBytes);
                  const b = res.beginBindingSet();
                  b.bindUniformSlice(0, slice.offset, slice.length);
                  b.bindTextureView(1, gpu.baseCubeTex, { dimension: 'cube' });
                  b.bindSampler(2, gpu.nearestSampler);
                  pmremBg = b.finish();
                },
                encode: (pass) => {
                  if (pmremBg !== 0) {
                    pass.drawFullscreen(spec.shader, pmremBg as BindingSetId);
                    if (isFinal) this.pmremDirty = false;
                  }
                },
              },
            );
            if (!pPmrem.ok) return pPmrem;
          }
        }

        return ok(undefined);
      },
    };
  }

  dispose(assets: KernelAssetApi & KernelOwnedAssetApi): void {
    assets.destroyShaderProgram(this.gpu.transShader);
    assets.destroyShaderProgram(this.gpu.multiShader);
    assets.destroyShaderProgram(this.gpu.skyCubeShader);
    assets.destroyShaderProgram(this.gpu.pmremMip0Shader);
    assets.destroyShaderProgram(this.gpu.pmremConvolveShader);
    assets.destroySampler(this.gpu.linearSampler);
    assets.destroySampler(this.gpu.nearestSampler);
    assets.destroyTexture(this.gpu.transTex);
    assets.destroyTexture(this.gpu.multiTex);
    assets.destroyTexture(this.gpu.baseCubeTex);
    assets.destroyTexture(this.gpu.pmremCubeTex);
  }
}
