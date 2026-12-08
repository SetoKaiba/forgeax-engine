// Verbatim WGSL port of `@forgeax/engine-shader` Atmosphere LUT & background/compose optics
// (`atmosphere-optics.wgsl`, `atmosphere-coordinates.wgsl`, `atmosphere-table-kernels.wgsl`,
// `atmosphere-luts-fragment.wgsl`, `atmosphere-background.wgsl`, `atmosphere-compose.wgsl`,
// `fog.wgsl`) for `KernelRenderGraph` execution across Dawn WebGPU, Browser WebGPU, and Rust wgpu.

const ATMOSPHERE_FULLSCREEN_VS = /* wgsl */ `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(p.x, 1.0 - p.y));
}
`;

const ATMOSPHERE_COMMON_WGSL = /* wgsl */ `
const ATMOSPHERE_PI: f32 = 3.141592653589793;
const SUN_DISC_PEAK: f32 = 100.0;
const ATMO_TRANS_SUB_SCALE: vec2<f32> = vec2<f32>(255.0 / 256.0, 63.0 / 64.0);
const ATMO_TRANS_SUB_BIAS: vec2<f32> = vec2<f32>(0.5 / 256.0, 0.5 / 64.0);
const ATMO_MULTI_SUB_SCALE: vec2<f32> = vec2<f32>(31.0 / 32.0, 31.0 / 32.0);
const ATMO_MULTI_SUB_BIAS: vec2<f32> = vec2<f32>(0.5 / 32.0, 0.5 / 32.0);

struct AtmoUniforms {
  inv_vp: mat4x4<f32>,
  // xyz: cameraPos (m), w: isOrtho (0 or 1)
  cam_pos_ortho: vec4<f32>,
  // xyz: groundOrigin (km), w: planetRadius (km)
  origin_radius: vec4<f32>,
  // rgb: rayleighScattering (km^-1), w: rayleighScaleHeight (km)
  rayleigh: vec4<f32>,
  // x: mieScattering (km^-1), y: mieAbsorption (km^-1), z: mieScaleHeight (km), w: mieAnisotropy
  mie: vec4<f32>,
  // rgb: absorption (km^-1), w: absorptionPeakHeight (km)
  absorption: vec4<f32>,
  // rgb: groundAlbedo, w: absorptionHalfWidth (km)
  ground_halfw: vec4<f32>,
  // x: atmosphereHeight (km), y: multipleScattering, z: aerialPerspectiveStart (km), w: aerialPerspectiveDistanceScale
  geometry: vec4<f32>,
  // x: sunAngularRadius (rad), y: exposureScale, z: backgroundOnly (0 or 1), w: cameraNear (m)
  control: vec4<f32>,
  // xyz: towardSun (unit), w: sunIntensity
  sun_dir_int: vec4<f32>,
  // rgb: sunColor, w: cameraFar (m)
  sun_col_far: vec4<f32>,
  // rgb: authoredFogColor, w: fogMode (0=none, 1=exp, 2=exp2, 3=linear)
  fog_color_mode: vec4<f32>,
  // x: density, y: heightFalloff, z: near, w: far
  fog_params0: vec4<f32>,
  // x: maxOpacity, y: skyOpacity, z: sunScatter, w: unused
  fog_params1: vec4<f32>,
};

struct AtmosphereOpticalSample {
  extinction: vec3<f32>,
  rayleigh: vec3<f32>,
  mie: vec3<f32>,
};

struct AtmosphereTransport {
  luminance: vec3<f32>,
  transmittance: vec3<f32>,
};

fn atmosphere_sun_luminance(light: vec3<f32>) -> vec3<f32> {
  if (light.r == light.g && light.g == light.b) { return light; }
  return vec3<f32>(dot(light, vec3<f32>(0.2126, 0.7152, 0.0722)));
}

fn atmosphere_position(world_pos: vec3<f32>) -> vec3<f32> {
  return world_pos * 0.001 - u_atmo.origin_radius.xyz + vec3<f32>(0.0, u_atmo.origin_radius.w, 0.0);
}

fn atmosphere_observer(world_pos: vec3<f32>) -> vec3<f32> {
  let p = atmosphere_position(world_pos);
  let radius = length(p);
  let r0 = u_atmo.origin_radius.w;
  return select(
    vec3<f32>(0.0, r0 + 0.001, 0.0),
    p * (max(radius, r0 + 0.001) / max(radius, 0.0001)),
    radius > 0.0001,
  );
}

fn atmosphere_medium_at_r(r_p: f32) -> AtmosphereOpticalSample {
  let h = max(r_p - u_atmo.origin_radius.w, 0.0);
  let r = u_atmo.rayleigh.rgb * exp(-h / u_atmo.rayleigh.w);
  let density_m = exp(-h / u_atmo.mie.z);
  let s = vec3<f32>(u_atmo.mie.x * density_m);
  let a = u_atmo.absorption.rgb * max(0.0, 1.0 - abs(h - u_atmo.absorption.w) / u_atmo.ground_halfw.w);
  return AtmosphereOpticalSample(r + s + vec3<f32>(u_atmo.mie.y * density_m) + a, r, s);
}

fn atmosphere_medium(p: vec3<f32>) -> AtmosphereOpticalSample {
  return atmosphere_medium_at_r(length(p));
}

fn atmosphere_sphere_at_r(p: vec3<f32>, length_p: f32, direction: vec3<f32>, radius: f32) -> vec2<f32> {
  let b = dot(p, direction);
  let c = (length_p - radius) * (length_p + radius);
  let discriminant = b * b - c;
  if (discriminant < 0.0) { return vec2<f32>(-1.0); }
  let root = sqrt(discriminant);
  return vec2<f32>(-b - root, -b + root);
}

fn atmosphere_sphere(p: vec3<f32>, direction: vec3<f32>, radius: f32) -> vec2<f32> {
  return atmosphere_sphere_at_r(p, length(p), direction, radius);
}

fn atmosphere_interval(p: vec3<f32>, d: vec3<f32>, distance: f32) -> vec2<f32> {
  let r0 = u_atmo.origin_radius.w;
  let r_p = length(p);
  let top = atmosphere_sphere_at_r(p, r_p, d, r0 + u_atmo.geometry.x);
  if (top.y <= 0.0) { return vec2<f32>(0.0); }
  let start = max(top.x, 0.0);
  var end = min(top.y, distance);
  let ground = atmosphere_sphere_at_r(p, r_p, d, r0);
  if (ground.x >= 0.0) { end = min(end, ground.x); }
  return vec2<f32>(start, max(start, end));
}

fn atmosphere_planet_visibility_at_r(p: vec3<f32>, radius: f32, sun: vec3<f32>) -> f32 {
  let r0 = u_atmo.origin_radius.w;
  if (radius <= r0) {
    return select(0.0, 1.0, radius == r0 && dot(p, sun) >= 0.0);
  }
  let ground = atmosphere_sphere_at_r(p, radius, sun, r0);
  return select(1.0, 0.0, ground.x > 0.0 || ground.y > 0.0);
}

fn atmosphere_rayleigh_phase(mu: f32) -> f32 {
  return (3.0 / (16.0 * ATMOSPHERE_PI)) * (1.0 + mu * mu);
}

fn atmosphere_mie_phase(mu: f32, g: f32) -> f32 {
  let g2 = g * g;
  let d = max(1.0 + g2 - 2.0 * g * mu, 0.0001);
  return (1.0 - g2) / (4.0 * ATMOSPHERE_PI * d * sqrt(d));
}

fn atmosphere_transmittance_uv_at_r(p: vec3<f32>, r_p: f32, direction: vec3<f32>, h_span: f32, inv_h_span: f32) -> vec2<f32> {
  let bottom = u_atmo.origin_radius.w;
  let top = bottom + u_atmo.geometry.x;
  let radius = clamp(r_p, bottom, top);
  let mu = dot(p, direction) / max(r_p, 0.0001);
  let rho = sqrt(max((radius - bottom) * (radius + bottom), 0.0));
  let distance = max(-radius * mu + sqrt(max(radius * radius * mu * mu + (top - radius) * (top + radius), 0.0)), 0.0);
  let minimum = top - radius;
  let maximum = rho + h_span;
  return vec2<f32>((distance - minimum) / max(maximum - minimum, 0.00001), rho * inv_h_span);
}

fn atmosphere_transmittance_ray(uv: vec2<f32>) -> vec2<f32> {
  let bottom = u_atmo.origin_radius.w;
  let top = bottom + u_atmo.geometry.x;
  let h_span = sqrt((top - bottom) * (top + bottom));
  let rho = h_span * uv.y;
  let radius = sqrt(rho * rho + bottom * bottom);
  let distance = mix(top - radius, rho + h_span, uv.x);
  let mu = select(
    1.0,
    ((top - radius) * (top + radius) - distance * distance) / max(2.0 * radius * distance, 1e-8),
    distance > 0.00001,
  );
  return vec2<f32>(radius, clamp(mu, -1.0, 1.0));
}

fn atmosphere_sky_basis(p: vec3<f32>, sun: vec3<f32>) -> mat3x3<f32> {
  let up = normalize(p);
  let projected = sun - up * dot(sun, up);
  var x = projected;
  if (dot(x, x) < 0.000001) {
    x = cross(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(up.y) > 0.9), up);
  }
  x = normalize(x);
  return mat3x3<f32>(x, up, cross(x, up));
}

fn atmosphere_horizon_angle(r_p: f32) -> f32 {
  return 0.5 * ATMOSPHERE_PI + acos(clamp(u_atmo.origin_radius.w / max(r_p, 0.0001), 0.0, 1.0));
}

fn atmosphere_sky_direction(p: vec3<f32>, sun: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
  let horizon = atmosphere_horizon_angle(length(p));
  let y2 = uv.y * 2.0;
  var angle = y2 * y2 * horizon;
  if (uv.y >= 0.5) {
    let k = 2.0 * (1.0 - uv.y);
    angle = horizon + (1.0 - k * k) * (ATMOSPHERE_PI - horizon);
  }
  let phi = (uv.x * 2.0 - 1.0) * ATMOSPHERE_PI;
  let sin_a = sin(angle);
  return atmosphere_sky_basis(p, sun) * vec3<f32>(sin_a * cos(phi), cos(angle), sin_a * sin(phi));
}

fn atmosphere_sky_uv(p: vec3<f32>, r_p: f32, sun: vec3<f32>, direction: vec3<f32>) -> vec2<f32> {
  let local = transpose(atmosphere_sky_basis(p, sun)) * direction;
  let angle = acos(clamp(local.y, -1.0, 1.0));
  let horizon = atmosphere_horizon_angle(r_p);
  var y = 0.5 * sqrt(angle / max(horizon, 0.0001));
  if (angle >= horizon) {
    y = 1.0 - 0.5 * sqrt(max((ATMOSPHERE_PI - angle) / (ATMOSPHERE_PI - horizon), 0.0));
  }
  return vec2<f32>(atan2(local.z, local.x) * (1.0 / (2.0 * ATMOSPHERE_PI)) + 0.5, y);
}

fn atmosphere_sun_dir() -> vec3<f32> {
  let raw = u_atmo.sun_dir_int.xyz;
  let len = length(raw);
  return select(vec3<f32>(0.0, 1.0, 0.0), raw / len, len > 1e-5);
}
`;

function atmosphereLutSamplingWgsl(useF16 = false): string {
  const stepAccum = useF16
    ? `    let step_t = exp(-x);
    let regular = (vec3<f32>(1.0) - step_t) / max(medium.extinction, vec3<f32>(1e-20));
    let seg = select(regular, d_opt * (vec3<f32>(1.0) - x * 0.5 + x * x * (1.0 / 6.0)), x < vec3<f32>(0.001));
    let src_h = vec3<f16>(clamp(source * seg, vec3<f32>(0.0), vec3<f32>(65504.0)));
    lum_h = lum_h + trans_h * src_h;
    trans_h = trans_h * vec3<f16>(clamp(step_t, vec3<f32>(0.0), vec3<f32>(1.0)));`
    : `    let step_t = exp(-x);
    let regular = (vec3<f32>(1.0) - step_t) / max(medium.extinction, vec3<f32>(1e-20));
    let seg = select(regular, d_opt * (vec3<f32>(1.0) - x * 0.5 + x * x * (1.0 / 6.0)), x < vec3<f32>(0.001));
    result.luminance = result.luminance + result.transmittance * source * seg;
    result.transmittance = result.transmittance * step_t;`;

  return /* wgsl */ `
fn atmosphere_solar_transmittance_at_r(
  p: vec3<f32>,
  r_p: f32,
  sun: vec3<f32>,
  lut: texture_2d<f32>,
  filtering: sampler,
  h_span: f32,
  inv_h_span: f32,
) -> vec3<f32> {
  if (atmosphere_planet_visibility_at_r(p, r_p, sun) < 0.5) { return vec3<f32>(0.0); }
  var position = p;
  var rad = r_p;
  let top = u_atmo.origin_radius.w + u_atmo.geometry.x;
  if (rad > top) {
    let interval = atmosphere_sphere_at_r(position, rad, sun, top);
    if (interval.x < 0.0) { return vec3<f32>(1.0); }
    position = position + sun * interval.x;
    rad = top;
  }
  let uv = clamp(atmosphere_transmittance_uv_at_r(position, rad, sun, h_span, inv_h_span), vec2<f32>(0.0), vec2<f32>(1.0));
  return textureSampleLevel(lut, filtering, ATMO_TRANS_SUB_BIAS + uv * ATMO_TRANS_SUB_SCALE, 0.0).rgb;
}

fn atmosphere_solar_transmittance(p: vec3<f32>, sun: vec3<f32>, lut: texture_2d<f32>, filtering: sampler) -> vec3<f32> {
  let bottom = u_atmo.origin_radius.w;
  let top = bottom + u_atmo.geometry.x;
  let h_span = sqrt((top - bottom) * (top + bottom));
  return atmosphere_solar_transmittance_at_r(p, length(p), sun, lut, filtering, h_span, 1.0 / max(h_span, 1e-6));
}

fn atmosphere_multi_source_at_r(
  p: vec3<f32>,
  r_p: f32,
  sun: vec3<f32>,
  lut: texture_2d<f32>,
  filtering: sampler,
  inv_atmo_h: f32,
) -> vec3<f32> {
  let mu = dot(p, sun) / max(r_p, 0.0001);
  let h = max(r_p - u_atmo.origin_radius.w, 0.0);
  let uv = clamp(vec2<f32>(mu * 0.5 + 0.5, h * inv_atmo_h), vec2<f32>(0.0), vec2<f32>(1.0));
  return textureSampleLevel(lut, filtering, ATMO_MULTI_SUB_BIAS + uv * ATMO_MULTI_SUB_SCALE, 0.0).rgb * u_atmo.geometry.y;
}

fn atmosphere_integrate_phases(
  origin: vec3<f32>,
  direction: vec3<f32>,
  distance: f32,
  sun: vec3<f32>,
  irradiance: vec3<f32>,
  transmittance: texture_2d<f32>,
  multiple: texture_2d<f32>,
  filtering: sampler,
  sample_count: u32,
  optical_scale: f32,
  phases: vec2<f32>,
) -> AtmosphereTransport {
  let interval = atmosphere_interval(origin, direction, distance);
  let seg_len = interval.y - interval.x;
  if (seg_len <= 1e-7) {
    return AtmosphereTransport(vec3<f32>(0.0), vec3<f32>(1.0));
  }
  let count = max(sample_count, 1u);
  let inv_count = 1.0 / f32(count);
  let phase_r = phases.x;
  let phase_m = phases.y;
  let bottom = u_atmo.origin_radius.w;
  let top = bottom + u_atmo.geometry.x;
  let h_span = sqrt((top - bottom) * (top + bottom));
  let inv_h_span = 1.0 / max(h_span, 1e-6);
  let inv_atmo_h = 1.0 / max(u_atmo.geometry.x, 1e-6);
  ${useF16 ? 'var lum_h = vec3<f16>(0.0h);\n  var trans_h = vec3<f16>(1.0h);' : 'var result = AtmosphereTransport(vec3<f32>(0.0), vec3<f32>(1.0));'}
  for (var i = 0u; i < count; i = i + 1u) {
    let t0 = f32(i) * inv_count;
    let t1 = f32(i + 1u) * inv_count;
    let begin = t0 * t0 * seg_len;
    let end = t1 * t1 * seg_len;
    let step = end - begin;
    let p = origin + direction * (interval.x + begin + step * 0.5);
    let r_p = length(p);
    let medium = atmosphere_medium_at_r(r_p);
    let solar = atmosphere_solar_transmittance_at_r(p, r_p, sun, transmittance, filtering, h_span, inv_h_span);
    let multi = atmosphere_multi_source_at_r(p, r_p, sun, multiple, filtering, inv_atmo_h);
    let source = irradiance * (solar * (medium.rayleigh * phase_r + medium.mie * phase_m) + multi * (medium.rayleigh + medium.mie));
    let d_opt = step * optical_scale;
    let x = medium.extinction * d_opt;
${stepAccum}
  }
  return ${useF16 ? 'AtmosphereTransport(vec3<f32>(lum_h), vec3<f32>(trans_h))' : 'result'};
}

fn atmosphere_integrate(
  origin: vec3<f32>,
  direction: vec3<f32>,
  distance: f32,
  sun: vec3<f32>,
  irradiance: vec3<f32>,
  transmittance: texture_2d<f32>,
  multiple: texture_2d<f32>,
  filtering: sampler,
  sample_count: u32,
  optical_scale: f32,
) -> AtmosphereTransport {
  let mu = dot(direction, sun);
  return atmosphere_integrate_phases(
    origin,
    direction,
    distance,
    sun,
    irradiance,
    transmittance,
    multiple,
    filtering,
    sample_count,
    optical_scale,
    vec2<f32>(atmosphere_rayleigh_phase(mu), atmosphere_mie_phase(mu, u_atmo.mie.w)),
  );
}
`;
}

export function buildAtmosphereTransmittanceWgsl(): string {
  return /* wgsl */ `
${ATMOSPHERE_FULLSCREEN_VS}
${ATMOSPHERE_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo: AtmoUniforms;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = (in.pos.xy - 0.5) / vec2<f32>(255.0, 63.0);
  let ray = atmosphere_transmittance_ray(uv);
  let origin = vec3<f32>(0.0, ray.x, 0.0);
  let direction = vec3<f32>(sqrt(max(1.0 - ray.y * ray.y, 0.0)), ray.y, 0.0);
  let top = atmosphere_sphere_at_r(origin, ray.x, direction, u_atmo.origin_radius.w + u_atmo.geometry.x);
  let step = max(top.y, 0.0) * (1.0 / 128.0);
  var optical_depth = vec3<f32>(0.0);
  for (var i = 0u; i < 128u; i = i + 1u) {
    optical_depth = optical_depth + atmosphere_medium(origin + direction * ((f32(i) + 0.5) * step)).extinction * step;
  }
  return vec4<f32>(exp(-optical_depth), 1.0);
}
`;
}

export function buildAtmosphereMultipleScatteringWgsl(): string {
  return /* wgsl */ `
${ATMOSPHERE_FULLSCREEN_VS}
${ATMOSPHERE_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo: AtmoUniforms;
@group(0) @binding(1) var t_trans: texture_2d<f32>;
@group(0) @binding(2) var s_lut: sampler;

fn atmosphere_solar_transmittance_ms(
  p: vec3<f32>,
  r_p: f32,
  sun: vec3<f32>,
  h_span: f32,
  inv_h_span: f32,
) -> vec3<f32> {
  if (atmosphere_planet_visibility_at_r(p, r_p, sun) < 0.5) { return vec3<f32>(0.0); }
  var position = p;
  var rad = r_p;
  let top = u_atmo.origin_radius.w + u_atmo.geometry.x;
  if (rad > top) {
    let interval = atmosphere_sphere_at_r(position, rad, sun, top);
    if (interval.x < 0.0) { return vec3<f32>(1.0); }
    position = position + sun * interval.x;
    rad = top;
  }
  let uv = clamp(atmosphere_transmittance_uv_at_r(position, rad, sun, h_span, inv_h_span), vec2<f32>(0.0), vec2<f32>(1.0));
  return textureSampleLevel(t_trans, s_lut, ATMO_TRANS_SUB_BIAS + uv * ATMO_TRANS_SUB_SCALE, 0.0).rgb;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = (in.pos.xy - 0.5) * (1.0 / 31.0);
  let r0 = u_atmo.origin_radius.w;
  let top = r0 + u_atmo.geometry.x;
  let h_span = sqrt((top - r0) * (top + r0));
  let inv_h_span = 1.0 / max(h_span, 1e-6);
  let origin = vec3<f32>(0.0, r0 + max(0.001, uv.y * u_atmo.geometry.x), 0.0);
  let mu = uv.x * 2.0 - 1.0;
  let sun = vec3<f32>(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
  var luminance = vec3<f32>(0.0);
  var feedback = vec3<f32>(0.0);
  for (var angle = 0u; angle < 64u; angle = angle + 1u) {
    let y = 1.0 - 2.0 * (f32(angle) + 0.5) * (1.0 / 64.0);
    let phi = f32(angle) * 2.39996322973;
    let sin_t = sqrt(max(1.0 - y * y, 0.0));
    let direction = vec3<f32>(sin_t * cos(phi), y, sin_t * sin(phi));
    let interval = atmosphere_interval(origin, direction, 1e7);
    let step = (interval.y - interval.x) * (1.0 / 32.0);
    var throughput = vec3<f32>(1.0);
    var ray_light = vec3<f32>(0.0);
    var ray_feedback = vec3<f32>(0.0);
    for (var i = 0u; i < 32u; i = i + 1u) {
      let p = origin + direction * (interval.x + (f32(i) + 0.5) * step);
      let r_p = length(p);
      let medium = atmosphere_medium_at_r(r_p);
      let scattering = medium.rayleigh + medium.mie;
      let x = medium.extinction * step;
      let step_t = exp(-x);
      let regular = (vec3<f32>(1.0) - step_t) / max(medium.extinction, vec3<f32>(1e-20));
      let seg = select(regular, step * (vec3<f32>(1.0) - x * 0.5 + x * x * (1.0 / 6.0)), x < vec3<f32>(0.001));
      let weighted = throughput * seg;
      ray_light = ray_light + weighted * scattering * atmosphere_solar_transmittance_ms(p, r_p, sun, h_span, inv_h_span) * (1.0 / (4.0 * ATMOSPHERE_PI));
      ray_feedback = ray_feedback + weighted * scattering;
      throughput = throughput * step_t;
    }
    let hit = origin + direction * interval.y;
    let r_hit = length(hit);
    if (r_hit <= r0 + 0.005) {
      let n_hit = hit / max(r_hit, 1e-6);
      ray_light = ray_light + throughput * u_atmo.ground_halfw.rgb * max(dot(n_hit, sun), 0.0)
        * atmosphere_solar_transmittance_ms(n_hit * (r0 + 0.001), r0 + 0.001, sun, h_span, inv_h_span) * (1.0 / ATMOSPHERE_PI);
    }
    luminance = luminance + ray_light * (1.0 / 64.0);
    feedback = feedback + ray_feedback * (1.0 / 64.0);
  }
  let r = clamp(feedback, vec3<f32>(0.0), vec3<f32>(1.0));
  let r2 = r * r;
  let series = vec3<f32>(1.0) + r + r2 + r2 * r + r2 * r2;
  return vec4<f32>(luminance * series, 1.0);
}
`;
}

export function buildAtmosphereSkyViewWgsl(variableSteps = false, useF16 = false): string {
  const enableHeader = useF16 ? 'enable f16;\n' : '';
  const stepExpr = variableSteps
    ? `  let h_prox = 1.0 - min(abs(uv.y - 0.5) * 2.0, 1.0);
  let sample_count = u32(round(mix(4.0, 32.0, h_prox * h_prox)));`
    : '  let sample_count = 64u;';
  return /* wgsl */ `${enableHeader}
${ATMOSPHERE_FULLSCREEN_VS}
${ATMOSPHERE_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo: AtmoUniforms;
@group(0) @binding(1) var t_trans: texture_2d<f32>;
@group(0) @binding(2) var t_multi: texture_2d<f32>;
@group(0) @binding(3) var s_lut: sampler;

${atmosphereLutSamplingWgsl(useF16)}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = in.pos.xy * vec2<f32>(1.0 / 192.0, 1.0 / 208.0);
  let origin = atmosphere_observer(u_atmo.cam_pos_ortho.xyz);
  let sun = atmosphere_sun_dir();
  let direction = atmosphere_sky_direction(origin, sun, uv);
${stepExpr}
  let ray = atmosphere_integrate(origin, direction, 1e7, sun, vec3<f32>(1.0), t_trans, t_multi, s_lut, sample_count, 1.0);
  return vec4<f32>(ray.luminance, dot(ray.transmittance, vec3<f32>(1.0 / 3.0)));
}
`;
}

export function buildAtmosphereDistantSkyWgsl(): string {
  return /* wgsl */ `
${ATMOSPHERE_FULLSCREEN_VS}
${ATMOSPHERE_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo: AtmoUniforms;
@group(0) @binding(1) var t_trans: texture_2d<f32>;
@group(0) @binding(2) var t_multi: texture_2d<f32>;
@group(0) @binding(3) var s_lut: sampler;

${atmosphereLutSamplingWgsl(false)}

@fragment
fn fs_main(_in: VsOut) -> @location(0) vec4<f32> {
  let origin = vec3<f32>(0.0, u_atmo.origin_radius.w + 0.001, 0.0);
  let sun = atmosphere_sun_dir();
  let iso = vec2<f32>(1.0 / (4.0 * ATMOSPHERE_PI));
  var light = vec3<f32>(0.0);
  for (var i = 0u; i < 64u; i = i + 1u) {
    let z = 1.0 - 2.0 * (f32(i) + 0.5) * (1.0 / 64.0);
    let phi = f32(i) * 2.39996322973;
    let r = sqrt(max(1.0 - z * z, 0.0));
    let direction = vec3<f32>(r * cos(phi), z, r * sin(phi));
    light = light + atmosphere_integrate_phases(origin, direction, 1e7, sun, vec3<f32>(1.0), t_trans, t_multi, s_lut, 64u, 1.0, iso).luminance * (1.0 / 64.0);
  }
  return vec4<f32>(light, 1.0);
}
`;
}

/**
 * Compute variant of the 1x1 Distant-Sky LUT: evaluates all 64 Fibonacci directions in parallel
 * across 64 lanes of one workgroup, then sums lanes 0..63 sequentially on lane 0 for IEEE-754
 * bit-exactness with `buildAtmosphereDistantSkyWgsl()`.
 */
export function buildAtmosphereDistantSkyComputeWgsl(): string {
  return /* wgsl */ `
${ATMOSPHERE_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo: AtmoUniforms;
@group(0) @binding(1) var t_trans: texture_2d<f32>;
@group(0) @binding(2) var t_multi: texture_2d<f32>;
@group(0) @binding(3) var s_lut: sampler;
@group(0) @binding(4) var t_out: texture_storage_2d<rgba16float, write>;

${atmosphereLutSamplingWgsl(false)}

var<workgroup> distant_partial: array<vec3<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(local_invocation_id) local_id: vec3<u32>) {
  let i = local_id.x;
  let origin = vec3<f32>(0.0, u_atmo.origin_radius.w + 0.001, 0.0);
  let sun = atmosphere_sun_dir();
  let iso = vec2<f32>(1.0 / (4.0 * ATMOSPHERE_PI));
  let z = 1.0 - 2.0 * (f32(i) + 0.5) * (1.0 / 64.0);
  let phi = f32(i) * 2.39996322973;
  let r = sqrt(max(1.0 - z * z, 0.0));
  let direction = vec3<f32>(r * cos(phi), z, r * sin(phi));
  distant_partial[i] = atmosphere_integrate_phases(
    origin,
    direction,
    1e7,
    sun,
    vec3<f32>(1.0),
    t_trans,
    t_multi,
    s_lut,
    64u,
    1.0,
    iso,
  ).luminance * (1.0 / 64.0);
  workgroupBarrier();
  if (i == 0u) {
    var light = vec3<f32>(0.0);
    for (var k = 0u; k < 64u; k = k + 1u) {
      light = light + distant_partial[k];
    }
    textureStore(t_out, vec2<i32>(0, 0), vec4<f32>(light, 1.0));
  }
}
`;
}

export interface AtmosphereBackgroundShaderSpec {
  readonly msaaDepth: boolean;
  /** When true, strips the 64-step direct raymarch fallback (valid for perspective camera inside atmosphere). */
  readonly lutOnly?: boolean | undefined;
  /** When false, strips the opaque aerial-perspective raymarch completely. */
  readonly aerialPerspectiveEnabled?: boolean | undefined;
  /** Aerial perspective integration step count (16 standard, 6 opt-in fast). */
  readonly aerialPerspectiveSteps?: number | undefined;
  /** Opt-in Class 2 half-precision scatter accumulation. */
  readonly useF16?: boolean | undefined;
}

export function buildAtmosphereBackgroundWgsl(
  specOrMsaa: boolean | AtmosphereBackgroundShaderSpec,
): string {
  const spec: AtmosphereBackgroundShaderSpec =
    typeof specOrMsaa === 'boolean' ? { msaaDepth: specOrMsaa } : specOrMsaa;
  const msaaDepth = spec.msaaDepth;
  const lutOnly = spec.lutOnly === true;
  const apEnabled = spec.aerialPerspectiveEnabled !== false;
  const apSteps = Math.max(2, Math.min(32, Math.round(spec.aerialPerspectiveSteps ?? 16)));
  const useF16 = spec.useF16 === true;
  const enableHeader = useF16 ? 'enable f16;\n' : '';
  const depthType = msaaDepth ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  const depthDims = msaaDepth
    ? 'vec2<i32>(textureDimensions(t_depth))'
    : 'vec2<i32>(textureDimensions(t_depth, 0))';
  const needIntegrate = !lutOnly || apEnabled;

  const opaqueBlock = apEnabled
    ? `  if (depth < 0.9999) {
    let light_color = u_atmo.sun_col_far.rgb * max(u_atmo.sun_dir_int.w, 0.0);
    let sky_light = atmosphere_sun_luminance(light_color);
    if (u_atmo.control.z < 0.5 && u_atmo.geometry.w > 0.0 && any(sky_light > vec3<f32>(0.0))) {
      let ndc_xy = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
      let surf_h = u_atmo.inv_vp * vec4<f32>(ndc_xy, depth, 1.0);
      let surf_p = surf_h.xyz / surf_h.w;
      let is_ortho = u_atmo.cam_pos_ortho.w > 0.5;
      var ray_origin = u_atmo.cam_pos_ortho.xyz;
      var rd = vec3<f32>(0.0, 0.0, -1.0);
      var dist_m = 0.0;
      if (is_ortho) {
        let near_h = u_atmo.inv_vp * vec4<f32>(ndc_xy, 0.0, 1.0);
        let far_h = u_atmo.inv_vp * vec4<f32>(ndc_xy, 1.0, 1.0);
        let near_p = near_h.xyz / near_h.w;
        rd = normalize(far_h.xyz - near_p * far_h.w);
        ray_origin = near_p - rd * u_atmo.control.w;
        dist_m = length(surf_p - ray_origin);
      } else {
        let delta = surf_p - ray_origin;
        dist_m = length(delta);
        rd = delta / max(dist_m, 1e-6);
      }
      let dist_km = dist_m * 0.001;
      let ap_start = u_atmo.geometry.z;
      if (dist_km > ap_start) {
        let origin = atmosphere_observer(ray_origin);
        let sun = atmosphere_sun_dir();
        let air = atmosphere_integrate(
          origin + rd * ap_start,
          rd,
          dist_km - ap_start,
          sun,
          sky_light,
          t_trans,
          t_multi,
          s_lut,
          ${apSteps}u,
          u_atmo.geometry.w,
        );
        let composed = scene_col.rgb * air.transmittance + air.luminance * u_atmo.control.y;
        return vec4<f32>(min(max(composed, vec3<f32>(0.0)), vec3<f32>(65504.0)), scene_col.a);
      }
    }
    return scene_col;
  }`
    : `  if (depth < 0.9999) {
    return scene_col;
  }`;

  const skyRaySetup = lutOnly
    ? `  let ndc_xy = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let ray_origin = u_atmo.cam_pos_ortho.xyz;
  let far_h = u_atmo.inv_vp * vec4<f32>(ndc_xy, 1.0, 1.0);
  var far_p: vec3<f32>;
  var rd: vec3<f32>;
  if (far_h.w > 1e-6) {
    far_p = far_h.xyz / far_h.w;
    rd = normalize(far_p - ray_origin);
  } else {
    let near_h = u_atmo.inv_vp * vec4<f32>(ndc_xy, 0.0, 1.0);
    let near_p = near_h.xyz / near_h.w;
    rd = normalize(far_h.xyz - near_p * far_h.w);
    far_p = ray_origin + rd * u_atmo.sun_col_far.w;
  }
  let origin = atmosphere_observer(ray_origin);
  let r_origin = length(origin);`
    : `  let ndc_xy = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let near_h = u_atmo.inv_vp * vec4<f32>(ndc_xy, 0.0, 1.0);
  let far_h = u_atmo.inv_vp * vec4<f32>(ndc_xy, 1.0, 1.0);
  let near_p = near_h.xyz / near_h.w;
  let far_p = far_h.xyz / max(far_h.w, 1e-6);
  let rd = normalize(far_h.xyz - near_p * far_h.w);
  let is_ortho = u_atmo.cam_pos_ortho.w > 0.5;
  let ray_origin = select(u_atmo.cam_pos_ortho.xyz, near_p - rd * u_atmo.control.w, is_ortho);
  let origin = atmosphere_observer(ray_origin);
  let r_origin = length(origin);`;

  const directFallbackBlock = lutOnly
    ? ''
    : `
  if (is_ortho || r_origin >= u_atmo.origin_radius.w + u_atmo.geometry.x) {
    radiance = atmosphere_integrate(origin, rd, 1e7, sun, sky_light, t_trans, t_multi, s_lut, 64u, 1.0).luminance;
  }`;

  const lutHelperSection = needIntegrate
    ? atmosphereLutSamplingWgsl(useF16)
    : `fn atmosphere_solar_transmittance(p: vec3<f32>, sun: vec3<f32>, lut: texture_2d<f32>, filtering: sampler) -> vec3<f32> {
  let r_p = length(p);
  if (atmosphere_planet_visibility_at_r(p, r_p, sun) < 0.5) { return vec3<f32>(0.0); }
  let bottom = u_atmo.origin_radius.w;
  let top = bottom + u_atmo.geometry.x;
  let h_span = sqrt((top - bottom) * (top + bottom));
  let uv = clamp(atmosphere_transmittance_uv_at_r(p, r_p, sun, h_span, 1.0 / max(h_span, 1e-6)), vec2<f32>(0.0), vec2<f32>(1.0));
  return textureSampleLevel(lut, filtering, ATMO_TRANS_SUB_BIAS + uv * ATMO_TRANS_SUB_SCALE, 0.0).rgb;
}`;

  return /* wgsl */ `${enableHeader}
${ATMOSPHERE_FULLSCREEN_VS}
${ATMOSPHERE_COMMON_WGSL}

@group(0) @binding(0) var<uniform> u_atmo: AtmoUniforms;
@group(0) @binding(1) var t_color: texture_2d<f32>;
@group(0) @binding(2) var t_depth: ${depthType};
@group(0) @binding(3) var t_sky: texture_2d<f32>;
@group(0) @binding(4) var t_trans: texture_2d<f32>;
@group(0) @binding(5) var t_multi: texture_2d<f32>;
@group(0) @binding(6) var t_distant: texture_2d<f32>;
@group(0) @binding(7) var s_lut: sampler;

${lutHelperSection}

fn fog_height_integral(t: f32) -> f32 {
  if (abs(t) < 0.001) { return 1.0 - t * 0.5 + t * t * (1.0 / 6.0); }
  return (1.0 - exp(-t)) / t;
}

fn apply_background_sky_fog(
  sky: vec3<f32>,
  ray_origin: vec3<f32>,
  far_world: vec3<f32>,
  rd: vec3<f32>,
  sun: vec3<f32>,
  light_color: vec3<f32>,
  sky_light: vec3<f32>,
) -> vec3<f32> {
  let mode = u32(u_atmo.fog_color_mode.w + 0.5);
  let max_op = u_atmo.fog_params1.x;
  let sky_op = clamp(u_atmo.fog_params1.y, 0.0, 1.0);
  if (mode == 0u || max_op <= 0.0 || sky_op <= 0.0) { return sky; }
  let delta = far_world - ray_origin;
  let dist = length(delta);
  if (dist < 0.00001) { return sky; }
  var source = u_atmo.fog_color_mode.rgb;
  if (u_atmo.control.z < 0.5) {
    let distant = textureLoad(t_distant, vec2<i32>(0), 0).rgb * sky_light;
    let ground = vec3<f32>(0.0, u_atmo.origin_radius.w + 0.001, 0.0);
    let solar = atmosphere_solar_transmittance(ground, sun, t_trans, s_lut);
    source = source + distant + light_color * solar * (1.0 / (4.0 * ATMOSPHERE_PI));
  }
  let sun_scatter = max(u_atmo.fog_params1.z, 0.0);
  if (sun_scatter > 0.0) {
    let d_sun = max(dot(rd, sun), 0.0);
    let d2 = d_sun * d_sun;
    let d4 = d2 * d2;
    source = source + light_color * (d4 * d4) * sun_scatter;
  }
  var opacity = 0.0;
  if (mode == 1u) {
    let density = max(u_atmo.fog_params0.x, 0.0);
    let hf = u_atmo.fog_params0.y;
    let rho = density * exp(clamp(-hf * ray_origin.y, -60.0, 60.0));
    let t = clamp(hf * delta.y, -60.0, 60.0);
    let optical_depth = clamp(rho * dist * fog_height_integral(t), 0.0, 80.0);
    opacity = max_op * (1.0 - exp(-optical_depth));
  } else if (mode == 2u) {
    let scaled = max(u_atmo.fog_params0.x, 0.0) * dist;
    opacity = max_op * (1.0 - exp(-scaled * scaled));
  } else {
    opacity = max_op * smoothstep(u_atmo.fog_params0.z, u_atmo.fog_params0.w, dist);
  }
  let scaled_op = clamp(opacity * sky_op, 0.0, 1.0);
  return sky * (1.0 - scaled_op) + source * scaled_op;
}

@fragment
fn atmosphere_background_fs(in: VsOut) -> @location(0) vec4<f32> {
  let c_dims = vec2<i32>(textureDimensions(t_color, 0));
  let cp = clamp(vec2<i32>(in.uv * vec2<f32>(c_dims)), vec2<i32>(0), c_dims - vec2<i32>(1));
  let scene_col = textureLoad(t_color, cp, 0);

  let d_dims = ${depthDims};
  let dp = clamp(vec2<i32>(in.uv * vec2<f32>(d_dims)), vec2<i32>(0), d_dims - vec2<i32>(1));
  let depth = textureLoad(t_depth, dp, 0);

${opaqueBlock}

${skyRaySetup}
  let sun = atmosphere_sun_dir();
  let light_color = u_atmo.sun_col_far.rgb * max(u_atmo.sun_dir_int.w, 0.0);
  let sky_light = atmosphere_sun_luminance(light_color);

  let uv = atmosphere_sky_uv(origin, r_origin, sun, rd);
  var radiance = textureSampleLevel(t_sky, s_lut, uv, 0.0).rgb * sky_light;${directFallbackBlock}
  let radius = u_atmo.control.x;
  if (radius > 0.0 && any(light_color > vec3<f32>(0.0))) {
    let angle = acos(clamp(dot(rd, sun), -1.0, 1.0));
    let fw = max(radius * 0.12, 0.0006);
    let edge = 1.0 - smoothstep(radius - fw, radius + fw, angle);
    let sin_half = sin(radius * 0.5);
    let solid_angle = 4.0 * ATMOSPHERE_PI * (sin_half * sin_half);
    let peak = min(1.0 / max(solid_angle, 1e-12), SUN_DISC_PEAK);
    radiance = radiance + light_color * atmosphere_solar_transmittance(origin, rd, t_trans, s_lut) * edge * peak;
  }
  radiance = radiance * u_atmo.control.y;
  let final_sky = apply_background_sky_fog(radiance, ray_origin, far_p, rd, sun, light_color, sky_light);
  return vec4<f32>(min(max(final_sky, vec3<f32>(0.0)), vec3<f32>(65504.0)), 1.0);
}
`;
}
