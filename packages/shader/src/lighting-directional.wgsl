#define_import_path forgeax_pbr::lighting_directional
#ifdef EYE_SHADING_MODEL
#import forgeax_pbr::brdf::{eyeDirectLobes}
#endif
#ifdef HAIR_SHADING_MODEL
#import forgeax_pbr::brdf::{hairDirectLobes}
#endif
#ifdef SHEEN_AVAILABLE
#import forgeax_pbr::sheen::{SheenLayer, evaluateDirectSheen}
#endif

// Directional BRDF and layered CSM receiver. Native CSM shares a bounded
// caster-depth budget with authored normal offsets, then compares the receiver
// plane toward the light at individual filter texels. Constant-bias profiles
// retain their authored comparison and kernel contract. Shadow comparisons use
// native point loads where available and a portable comparison fallback.

#import forgeax_view::common::{view, shadowMap, shadowSampler, shadowCasterCascade, directionalShadowCasterBias}
#ifdef DIRECTIONAL_PCSS_AVAILABLE
#if STORAGE_BUFFER_AVAILABLE == true
#import forgeax_view::common::{shadowDepthSampler}
#endif
#endif
#import forgeax_pbr::brdf::{DirectLobes, thinSurfaceTransmission, directLobesRadiance, halfVectorTerms, directLightingAlpha, sunDiscSpecularTerms, d_ggx, v_smith, standardOpaqueSpecularWithDv}
#ifdef ANISOTROPY_AVAILABLE
#import forgeax_pbr::anisotropy::{AnisotropicLobe, anisotropicDVisibility}
#endif
#import forgeax_pbr::shadow_pcf::{filteredSubsurfaceShadow, sample_shadow_2d_nearest, sample_shadow_2d, sample_shadow_2d_vogel, sample_shadow_2d_soft, shadow_vogel_rotation, SHADOW_VOGEL_OFFSETS, shadow_sample_compare}
#ifdef DIRECTIONAL_PCSS_AVAILABLE
#import forgeax_pbr::shadow_pcf::{shadow_clamp_texel_to_tile, shadow_load_raw_depth}
#endif

// feat-20260621-learn-render-5-3-production-shadow-demos M0 / AC-14:
// compile-time upper bound on the PCF half-extent so the WGSL tap loops keep
// a constant trip count (no dynamic loop bounds / shader variants). half=2
// covers the PCF1/3/5 profiles -> {1,9,25} taps; the profile carrier selects
// the runtime radius while keeping the receiver variant-free.
const MAX_PCF_HALF : u32 = 2u;
#ifndef DIRECTIONAL_SHADOW_SIMPLE
// Active directional shadow filter specialization.
// 0 = dynamic (reads view.directionalShadowFilter.x and view.splitPlanes[0].w);
// 1..8 = plane-bias profile 1..8; 17..24 = constant-bias profile (16 + profile).
@id(64020) override standardDirectionalShadowFilter : u32 = 0u;
#endif

#ifdef DIRECTIONAL_PCSS_AVAILABLE
const PCSS_MEDIUM_RAW_TAPS : u32 = 8u;
const PCSS_MEDIUM_COMPARE_TAPS : u32 = 16u;
const PCSS_HIGH_RAW_TAPS : u32 = 16u;
const PCSS_HIGH_COMPARE_TAPS : u32 = 32u;

// Cascade-local disk points are fixed, bounded, and shared by raw and compare
// phases. A rotation derived from the integer receiver texel and cascade keeps
// the pattern stable without a temporal input.
// A module constant, not a private variable: every Standard fragment imports
// this module, and a private table is initialized per invocation whichever
// filter profile runs, while the one PCSS tap site indexes the constant.
const PCSS_DISK_OFFSETS : array<vec2<f32>, 32> = array<vec2<f32>, 32>(
  vec2<f32>(-0.326, -0.945), vec2<f32>(0.236, -0.873), vec2<f32>(0.891, -0.404), vec2<f32>(-0.761, -0.581),
  vec2<f32>(0.612, 0.146), vec2<f32>(-0.148, 0.514), vec2<f32>(-0.527, -0.109), vec2<f32>(0.074, 0.911),
  vec2<f32>(-0.944, 0.238), vec2<f32>(0.444, -0.736), vec2<f32>(0.707, 0.641), vec2<f32>(-0.184, -0.342),
  vec2<f32>(0.318, 0.382), vec2<f32>(-0.638, 0.526), vec2<f32>(0.955, -0.083), vec2<f32>(-0.401, 0.816),
  vec2<f32>(-0.083, -0.632), vec2<f32>(0.539, -0.262), vec2<f32>(-0.735, -0.168), vec2<f32>(0.162, 0.719),
  vec2<f32>(-0.841, 0.003), vec2<f32>(0.791, 0.332), vec2<f32>(-0.291, -0.791), vec2<f32>(0.021, -0.224),
  vec2<f32>(0.386, 0.799), vec2<f32>(-0.558, 0.134), vec2<f32>(0.638, -0.555), vec2<f32>(-0.189, 0.957),
  vec2<f32>(-0.977, -0.117), vec2<f32>(0.271, 0.589), vec2<f32>(0.819, -0.719), vec2<f32>(-0.472, -0.409),
);
#endif

// Direct multiscatter is owned by forgeax_pbr::brdf. Keep directional
// lighting as a consumer of that shared function so its LUT and energy
// compensation cannot diverge from punctual and cluster lighting.
// Pick the cascade layer for a positive view-space depth -- walks
// splitPlanes in order, returns the first split the depth falls below. Last
// layer (count - 1) catches everything beyond splits[count-2]. cascadeCount=1
// returns 0 unconditionally without a special branch (count - 1u == 0
// short-circuits the loop trip count).
//
// NOTE the sign: the vertex stage emits `viewZ = -clipPos.w` (NEGATIVE in
// front of the camera -- the deliberate convention the cluster Z-slice path
// also relies on), but `pssmSplit` host-side produces POSITIVE view-space
// split depths. The caller therefore passes `viewDepth = -viewZ` so this
// comparison is positive-vs-positive. Comparing the raw negative viewZ against
// positive splits collapsed every visible fragment to layer 0 (its near slab),
// projecting far geometry out of the tile -> shadowFactor always 1.0 (no
// occlusion). (downstream template integration #1.)
fn pickCascadeLayer(viewDepth : f32, count : u32) -> u32 {
  var layer : u32 = count - 1u;
  for (var i : u32 = 0u; i < count - 1u; i = i + 1u) {
    let sp = view.splitPlanes[i].x;
    if (viewDepth < sp) {
      layer = i;
      break;
    }
  }
  return layer;
}

// Look up the lightViewProj matrix for layer index. View UBO carries 4
// distinct fields (lightViewProj_A..D); WGSL has no addressable mat4
// array on a uniform, so a manual switch keeps the path uniform.
fn _cascadeLightViewProj(layer : u32) -> mat4x4<f32> {
  switch (layer) {
    case 0u: { return view.lightViewProj_A; }
    case 1u: { return view.lightViewProj_B; }
    case 2u: { return view.lightViewProj_C; }
    default: { return view.lightViewProj_D; }
  }
}

fn _directionalReceiverDepthBias(layer : u32, normal : vec3<f32>, l : vec3<f32>) -> f32 {
  let cosine = abs(dot(normal, l));
  let span = view.splitPlanes[layer].z;
  if (shadowCasterCascade.clampNear == 0u || view.splitPlanes[0].w > 0.5 || !(cosine > 0.0 && span > 0.0 && view.normalBias > 0.0)) {
    return view.depthBias;
  }
  // The authored normal offset and automatic caster separation share a budget.
  // Compensate their overlap for surfaces; volumes have no normal offset.
  let casterBias = directionalShadowCasterBias(cosine, view.splitPlanes[layer].y, span);
  let normalSeparation = view.normalBias / cosine / span;
  return view.depthBias - min(casterBias, normalSeparation);
}

// Receiver-plane depth gradient (Isidoro 2006): normalized light depth change
// per shadow texel along +u / +v on the receiver's tangent plane. PCF taps
// correct individual texel references toward the light. The projected-plane
// denominator is bounded at grazing angles, following UE directional PCSS.
// Zero where the plane is not a valid lit receiver.
fn _directionalReceiverPlaneGradient(layer : u32, normal : vec3<f32>, l : vec3<f32>) -> vec2<f32> {
  if (view.splitPlanes[0].w > 0.5 || !(dot(normal, l) > 0.0)) { return vec2<f32>(0.0); }
  let matrix = _cascadeLightViewProj(layer);
  let row0 = vec3<f32>(matrix[0].x, matrix[1].x, matrix[2].x);
  let row1 = vec3<f32>(matrix[0].y, matrix[1].y, matrix[2].y);
  let row2 = vec3<f32>(matrix[0].z, matrix[1].z, matrix[2].z);
  let sx = length(row0);
  let sy = length(row1);
  let sz = length(row2);
  if (!(sx > 0.0 && sy > 0.0 && sz > 0.0)) { return vec2<f32>(0.0); }
  let nz = dot(row2, normal) / sz;
  let numerator = vec2<f32>(-2.0 * dot(row0, normal) * sz / (sx * sx), 2.0 * dot(row1, normal) * sz / (sy * sy));
  let denominator = max(abs(nz), length(vec3<f32>(numerator, nz)) * 0.0872665);
  if (!(denominator > 0.0)) { return vec2<f32>(0.0); }
  return numerator * sign(nz) / denominator / vec2<f32>(textureDimensions(shadowMap));
}

#ifdef DIRECTIONAL_PCSS_AVAILABLE
fn _pcssDiskRotation(texel : vec2<i32>, layer : u32) -> f32 {
  let hash = u32(texel.x) * 1664525u + u32(texel.y) * 1013904223u + (layer + 1u) * 374761393u;
  return f32(hash % 6283u) * 0.001;
}

fn _pcssDiskPoint(index : u32, angle : f32, radius : f32) -> vec2<f32> {
  let point = PCSS_DISK_OFFSETS[index];
  let cs = cos(angle);
  let sn = sin(angle);
  return vec2<f32>(point.x * cs - point.y * sn, point.x * sn + point.y * cs) * radius;
}

fn _pcssProjectedSample(
  shadowMapSize : vec2<u32>,
  baseTexel     : vec2<i32>,
  offset        : vec2<f32>,
) -> vec2<f32> {
  let texel = shadow_clamp_texel_to_tile(
    baseTexel + vec2<i32>(round(offset)),
    vec2<i32>(0),
    vec2<i32>(shadowMapSize),
    1,
  );
  return (vec2<f32>(texel) + vec2<f32>(0.5)) / vec2<f32>(shadowMapSize);
}

fn sampleDirectionalPcss(
  tileUv        : vec2<f32>,
  layer         : u32,
  biasedDepth   : f32,
  planeGradient : vec2<f32>,
  profile       : u32,
) -> f32 {
  let shadowMapSize = textureDimensions(shadowMap, 0);
  let baseTexel = vec2<i32>(floor(tileUv * vec2<f32>(shadowMapSize)));
  let angle = _pcssDiskRotation(baseTexel, layer);
  let rawRadius = select(2.0, 3.0, profile == 5u);
  // Raw and comparison samples land at exact texel centers. Compare the
  // receiver plane at each center, without biasing past thin blockers by the
  // full search radius. The shared caster budget covers grazing degeneracy.
  var blockerDepth = 0.0;
  var blockerCount = 0u;
  // Each phase shares the disk addressing call site. The second phase starts
  // only after all blockers have been accumulated, preserving tap order.
  let rawTaps = select(PCSS_MEDIUM_RAW_TAPS, PCSS_HIGH_RAW_TAPS, profile == 5u);
  let compareTaps = select(PCSS_MEDIUM_COMPARE_TAPS, PCSS_HIGH_COMPARE_TAPS, profile == 5u);
  var compareRadius = 0.5;
  var litSum = 0.0;
  for (var sample = 0u; sample < rawTaps + compareTaps; sample++) {
    if (sample == rawTaps) {
      if (blockerCount == 0u) { return 1.0; }
      let averageBlockerDepth = blockerDepth / f32(blockerCount);
      let lightDepthWorldSpan = max(view.splitPlanes[layer].z, 0.0);
      let worldUnitsPerTexel = max(view.splitPlanes[layer].y, 0.0);
      if (!(lightDepthWorldSpan > 0.0 && worldUnitsPerTexel > 0.0 && view.directionalShadowFilter.y >= 0.0 && view.directionalShadowFilter.z >= 0.0)) { return 1.0; }
      let worldDistance = max(0.0, averageBlockerDepth - biasedDepth) * lightDepthWorldSpan;
      let penumbraTexels = clamp(worldDistance * tan(view.directionalShadowFilter.y) / worldUnitsPerTexel, 0.0, view.directionalShadowFilter.z);
      compareRadius = max(0.5, penumbraTexels);
    }
    let raw = sample < rawTaps;
    let index = select(sample - rawTaps, sample, raw);
    let radius = select(compareRadius, rawRadius, raw);
    let sampleUv = _pcssProjectedSample(shadowMapSize, baseTexel, _pcssDiskPoint(index, angle, radius));
    if (raw) {
      let rawTexel = vec2<i32>(sampleUv * vec2<f32>(shadowMapSize) - vec2<f32>(0.5));
      let rawDepth = shadow_load_raw_depth(shadowMap, rawTexel, i32(layer));
      let correctedDepth = rawDepth - max(0.0, dot(planeGradient, (sampleUv - tileUv) * vec2<f32>(shadowMapSize)));
      if (rawDepth > 0.0 && rawDepth <= 1.0 && correctedDepth > biasedDepth) {
        blockerDepth = blockerDepth + correctedDepth;
        blockerCount = blockerCount + 1u;
      }
    } else {
      let tapDepth = max(0.0, biasedDepth + max(0.0, dot(planeGradient, (sampleUv - tileUv) * vec2<f32>(shadowMapSize))));
      litSum = litSum + shadow_sample_compare(shadowMap, shadowSampler, sampleUv, i32(layer), tapDepth);
    }
  }
  return litSum / f32(compareTaps);
}
#endif

fn _directionalPointCompare(center: vec2<f32>, layer: i32, origin: vec2<f32>, depth: f32, gradient: vec2<f32>) -> f32 {
  let size = vec2<f32>(textureDimensions(shadowMap));
  let reference = max(0.0, depth + max(0.0, dot(gradient, (center - origin) * size)));
#ifdef DIRECTIONAL_PCSS_AVAILABLE
  // This capability already permits raw depth reads beside comparison sampling.
  // Four point loads avoid four bilinear hardware comparisons for one footprint.
  let stored = textureLoad(shadowMap, vec2<i32>(center * size), layer, 0);
  return select(0.0, 1.0, reference > stored);
#else
  return shadow_sample_compare(shadowMap, shadowSampler, center, layer, reference);
#endif
}

fn _directionalPlaneCompare(uv: vec2<f32>, layer: i32, originUv: vec2<f32>, depth: f32, gradient: vec2<f32>, extent: vec2<f32>) -> f32 {
#ifndef DIRECTIONAL_SHADOW_SIMPLE
  if ((standardDirectionalShadowFilter == 0u || (standardDirectionalShadowFilter & 16u) != 0u) && view.splitPlanes[0].w > 0.5) {
    return shadow_sample_compare(shadowMap, shadowSampler, uv, layer, depth);
  }
#endif
  let size = vec2<f32>(textureDimensions(shadowMap));
  let position = uv * size - vec2<f32>(0.5);
  let base = floor(position);
#ifdef DIRECTIONAL_PCSS_AVAILABLE
#if STORAGE_BUFFER_AVAILABLE == true
  // Quad-snapped non-comparison textureGather replaces four textureLoad calls per tap.
  let maxTexel = select(floor(size * extent - vec2<f32>(1.0)), size - vec2<f32>(1.0), all(extent == vec2<f32>(1.0)));
  let gatherBase = clamp(base, vec2<f32>(0.0), max(maxTexel - vec2<f32>(1.0), vec2<f32>(0.0)));
  let phase = clamp(position - gatherBase, vec2<f32>(0.0), vec2<f32>(1.0));
  let stored = textureGather(shadowMap, shadowDepthSampler, (gatherBase + vec2<f32>(1.0)) / size, layer).wzxy;
  let lo = gatherBase;
  let hi = min(gatherBase + vec2<f32>(1.0), maxTexel);
  let x = vec4<f32>(lo.x, hi.x, lo.x, hi.x) + vec4<f32>(0.5);
  let y = vec4<f32>(lo.y, lo.y, hi.y, hi.y) + vec4<f32>(0.5);
  let plane = gradient.x * (x - vec4<f32>(originUv.x * size.x)) + gradient.y * (y - vec4<f32>(originUv.y * size.y));
  let reference = max(vec4<f32>(0.0), vec4<f32>(depth) + max(vec4<f32>(0.0), plane));
  let lit = select(vec4<f32>(0.0), vec4<f32>(1.0), reference > stored);
  let weights = vec4<f32>((1.0 - phase.x) * (1.0 - phase.y), phase.x * (1.0 - phase.y), (1.0 - phase.x) * phase.y, phase.x * phase.y);
  return dot(lit, weights);
#else
  let phase = fract(position);
  let lo = clamp(base, vec2<f32>(0.0), size * extent - vec2<f32>(1.0));
  let hi = clamp(base + vec2<f32>(1.0), vec2<f32>(0.0), size * extent - vec2<f32>(1.0));
  // Expand the four point reads once and compute the plane references together.
  // This preserves bilinear coverage without nested per-fragment tap loops.
  let stored = vec4<f32>(
    textureLoad(shadowMap, vec2<i32>(lo), layer, 0),
    textureLoad(shadowMap, vec2<i32>(vec2<f32>(hi.x, lo.y)), layer, 0),
    textureLoad(shadowMap, vec2<i32>(vec2<f32>(lo.x, hi.y)), layer, 0),
    textureLoad(shadowMap, vec2<i32>(hi), layer, 0));
  let x = vec4<f32>(lo.x, hi.x, lo.x, hi.x) + vec4<f32>(0.5);
  let y = vec4<f32>(lo.y, lo.y, hi.y, hi.y) + vec4<f32>(0.5);
  let plane = gradient.x * (x - vec4<f32>(originUv.x * size.x)) + gradient.y * (y - vec4<f32>(originUv.y * size.y));
  let reference = max(vec4<f32>(0.0), vec4<f32>(depth) + max(vec4<f32>(0.0), plane));
  let lit = select(vec4<f32>(0.0), vec4<f32>(1.0), reference > stored);
  let weights = vec4<f32>((1.0 - phase.x) * (1.0 - phase.y), phase.x * (1.0 - phase.y), (1.0 - phase.x) * phase.y, phase.x * phase.y);
  return dot(lit, weights);
#endif
#else
  let phase = fract(position);
  let lo = clamp(base, vec2<f32>(0.0), size * extent - vec2<f32>(1.0));
  let hi = clamp(base + vec2<f32>(1.0), vec2<f32>(0.0), size * extent - vec2<f32>(1.0));
  let a = _directionalPointCompare((lo + vec2<f32>(0.5)) / size, layer, originUv, depth, gradient);
  let b = _directionalPointCompare((vec2<f32>(hi.x, lo.y) + vec2<f32>(0.5)) / size, layer, originUv, depth, gradient);
  let c = _directionalPointCompare((vec2<f32>(lo.x, hi.y) + vec2<f32>(0.5)) / size, layer, originUv, depth, gradient);
  let d = _directionalPointCompare((hi + vec2<f32>(0.5)) / size, layer, originUv, depth, gradient);
  return mix(mix(a, b, phase.x), mix(c, d, phase.x), phase.y);
#endif
}

fn _directionalVogel(uv: vec2<f32>, layer: i32, depth: f32, gradient: vec2<f32>, pixel: vec2<f32>, extent: vec2<f32>, radius: vec2<f32>) -> f32 {
  let size = vec2<f32>(textureDimensions(shadowMap));
  let rotation = shadow_vogel_rotation(pixel);
  var lit = 0.0;
  for (var i = 0u; i < 5u; i++) {
    let point = SHADOW_VOGEL_OFFSETS[i];
    let offset = vec2<f32>(point.x * rotation.x - point.y * rotation.y, point.x * rotation.y + point.y * rotation.x);
    let sampleUv = clamp(uv + offset * radius, vec2<f32>(0.5) / size, extent - vec2<f32>(0.5) / size);
    lit += _directionalPlaneCompare(sampleUv, layer, uv, depth, gradient, extent);
  }
  return lit * 0.2;
}

fn sampleDirectionalSoftPcf(uv: vec2<f32>, layer: i32, depth: f32, gradient: vec2<f32>, extent: vec2<f32>) -> f32 {
  let texel = vec2<f32>(1.0) / vec2<f32>(textureDimensions(shadowMap));
  let phase = fract(uv / texel + vec2<f32>(0.5));
  let base = uv - phase * texel;
  let wx = vec4<f32>(1.0 - phase.x, 1.0, 1.0, phase.x);
  let wy = vec4<f32>(1.0 - phase.y, 1.0, 1.0, phase.y);
  var sum = 0.0;
  for (var y = 0u; y < 4u; y++) {
    for (var x = 0u; x < 4u; x++) {
      let center = clamp(base + (vec2<f32>(f32(x), f32(y)) - vec2<f32>(1.0)) * texel, texel * 0.5, extent - texel * 0.5);
      sum += _directionalPointCompare(center, layer, uv, depth, gradient) * wx[x] * wy[y];
    }
  }
  return sum / 9.0;
}

fn sampleDirectionalSizedPcf(uv: vec2<f32>, layer: i32, depth: f32, gradient: vec2<f32>, extent: vec2<f32>, kernel: u32) -> f32 {
  // Native quality changes sample density; the authored radius owns softness.
  // Explicit constant-bias cameras retain their original integer kernels.
  let texel = vec2<f32>(1.0) / vec2<f32>(textureDimensions(shadowMap));
  let tileHi = vec2<f32>(1.0) - texel;
  let spacing = select(1.0, max(1.0 + view.splitPlanes[2].w, 0.0) / (f32(kernel - 1u) * 0.5), view.splitPlanes[0].w < 0.5);
  let sampleStep = texel * spacing;
  var blocked = 0.0;
  if (kernel == 3u) {
    // Each tap compares its own receiver-plane depth. Combining bilinear
    // weights before these nonlinear comparisons changes shadow coverage.
    for (var x = -1; x <= 1; x++) {
      for (var y = -1; y <= 1; y++) {
        let offsetUv = clamp(uv + vec2<f32>(f32(x), f32(y)) * sampleStep, texel, tileHi);
        let lit = _directionalPlaneCompare(offsetUv, layer, uv, depth, gradient, extent);
        blocked = blocked + (1.0 - lit);
      }
    }
    return 1.0 - blocked / 9.0;
  }

  for (var x = -i32(MAX_PCF_HALF); x <= i32(MAX_PCF_HALF); x++) {
    for (var y = -i32(MAX_PCF_HALF); y <= i32(MAX_PCF_HALF); y++) {
      let offsetUv = clamp(uv + vec2<f32>(f32(x), f32(y)) * sampleStep, texel, tileHi);
      let lit = _directionalPlaneCompare(offsetUv, layer, uv, depth, gradient, extent);
      blocked = blocked + (1.0 - lit);
    }
  }
  return 1.0 - blocked / 25.0;
}

// Project into one cascade and apply its authored filter profile. Native
// comparison profiles share per-texel receiver-plane correction.
fn _sampleShadowForCascade(
  worldPos : vec3<f32>,
  layer    : u32,
  normal   : vec3<f32>,
  l        : vec3<f32>,
  layerBase : u32,
  pixel : vec2<f32>,
) -> f32 {
  let lightClip = _cascadeLightViewProj(layer) * vec4<f32>(worldPos, 1.0);
  return sampleDirectionalShadowClip(lightClip, layer, normal, l, layerBase, pixel);
}

fn sampleDirectionalShadowClip(
  lightClip : vec4<f32>, layer : u32, normal : vec3<f32>, l : vec3<f32>,
  layerBase : u32, pixel : vec2<f32>,
) -> f32 {
  let projCoords = lightClip.xyz / lightClip.w;
  let tileUv = vec2<f32>(projCoords.x * 0.5 + 0.5, -projCoords.y * 0.5 + 0.5);
  let aspect = select(1.0, view.splitPlanes[3].w, view.splitPlanes[3].w > 0.0);
  let viewportScale = vec2<f32>(min(1.0, aspect), min(1.0, 1.0 / aspect));
  let uv = tileUv * viewportScale;
  let shadowLayer = i32(layer + layerBase);
  let currentDepth = projCoords.z;
  // NaN-safe bounds: relational < and > do not reject NaN (NaN < 0 is
  // false), so a zero / degenerate lightViewProj matrix that produces
  // 0/0 = NaN would slip through. Use x >= 0 && x <= 1 instead -- NaN
  // makes the conjunction false and the early-return fires (shadow=1.0).
  // Matches the main-line pattern that survived the transform-hierarchy
  // dawn regression test (AC-08 parent-move pixel-diff on main).
  if (!(tileUv.x >= 0.0 && tileUv.x <= 1.0 && tileUv.y >= 0.0 && tileUv.y <= 1.0 && currentDepth >= 0.0 && currentDepth <= 1.0)) {
    return 1.0;
  }
  let texelDims = vec2<f32>(textureDimensions(shadowMap, 0));
  let texel = vec2<f32>(1.0 / texelDims.x, 1.0 / texelDims.y);
  // Keep every tap one texel inside the layer so edge taps repeat the edge
  // depth instead of relying on sampler clamping (AC-07, bug-20260619).
  let tileLo = texel;
  let tileHi = vec2<f32>(1.0) - texel;
  // PCF1/3/5 profiles 1/2/3 retain their existing receiver. PCSS profiles 4/5
  // use the bounded three-stage receiver below without a material or variant
  // axis; the carrier y/z lanes provide angular radius and penumbra limit.
#ifdef DIRECTIONAL_SHADOW_SIMPLE
  // Source-level specialization: the frame uses the plane-bias Vogel PCF profile
  // across 1..4 cascades. Every other filter profile (PCSS, sized PCF, soft,
  // constant-bias) is absent from the compiled fragment.
  let simpleDepth = currentDepth + _directionalReceiverDepthBias(layer, normal, l);
  let simpleGradient = _directionalReceiverPlaneGradient(layer, normal, l);
  let simpleRadius = texel * vec2<f32>(1.0, 1.0 / aspect) * max(1.0 + view.splitPlanes[2].w, 0.0);
  return _directionalVogel(uv, shadowLayer, simpleDepth, simpleGradient, pixel, viewportScale, simpleRadius);
#else
  let filterProfile = select(
    clamp(u32(round(view.directionalShadowFilter.x)), 1u, 8u),
    standardDirectionalShadowFilter & 15u,
    standardDirectionalShadowFilter != 0u,
  );
  let constantBias = select(
    view.splitPlanes[0].w > 0.5,
    (standardDirectionalShadowFilter & 16u) != 0u,
    standardDirectionalShadowFilter != 0u,
  );
  let adjustedDepth = currentDepth + _directionalReceiverDepthBias(layer, normal, l);
  let planeGradient = _directionalReceiverPlaneGradient(layer, normal, l);
  #ifdef DIRECTIONAL_PCSS_AVAILABLE
  if (filterProfile == 4u || filterProfile == 5u) {
    let nDotL = dot(normal, l);
    if (!(nDotL >= -1.0 && nDotL <= 1.0)) { return 1.0; }
    return sampleDirectionalPcss(tileUv, layer, adjustedDepth, planeGradient, filterProfile);
  }
  #endif
  let kernel = select(select(3u, 5u, filterProfile == 3u), 1u, filterProfile == 1u);
  if (filterProfile == 7u && !constantBias) {
    return sampleDirectionalSoftPcf(uv, shadowLayer, adjustedDepth, planeGradient, viewportScale);
  }
  if (filterProfile == 7u) {
    return sample_shadow_2d_soft(shadowMap, shadowSampler, uv, shadowLayer, texel, adjustedDepth, viewportScale);
  }
  if (filterProfile == 6u && !constantBias) {
    return _directionalVogel(uv, shadowLayer, adjustedDepth, planeGradient, pixel, viewportScale, texel * vec2<f32>(1.0, 1.0 / aspect) * max(1.0 + view.splitPlanes[2].w, 0.0));
  }
  if (filterProfile == 6u) {
    return sample_shadow_2d_vogel(shadowMap, shadowSampler, uv, shadowLayer,
      texel * vec2<f32>(1.0, 1.0 / aspect) * max(1.0 + view.splitPlanes[2].w, 0.0), adjustedDepth, planeGradient, pixel, viewportScale);
  }
  if (kernel == 1u) {
    if (constantBias) {
      return sample_shadow_2d_nearest(shadowMap, shadowSampler, uv, shadowLayer, adjustedDepth, viewportScale);
    }
    let lit = _directionalPlaneCompare(clamp(uv, tileLo, tileHi), shadowLayer, uv, adjustedDepth, planeGradient, viewportScale);
    return lit;
  }

  return sampleDirectionalSizedPcf(uv, shadowLayer, adjustedDepth, planeGradient, viewportScale, kernel);
#endif
}

// `evalDirectionalNoShadow` evaluates the GGX direct-lighting term for the
// single directional light carried in `view.lightDir / view.lightColor`
// WITHOUT applying any shadow factor — pure Cook-Torrance (D_GGX + V_Smith
// + F_Schlick) microfacet specular + Lambertian diffuse, returned scaled
// by `lightColor * nDotL`.
//
// feat-20260624-sprite-lit-shading-model-pure-2d-lighting M1' / w3 (D-1):
// extracted from evalDirectional so the brdf body matches the
// `evalPoint` / `evalSpot` pattern (no shadow tap inside the brdf
// function — caller multiplies the shadow factor afterwards). Industry
// alignment: Bevy / glTF Sample Renderer / Three.js all keep their
// directional brdf shadow-free; forgeax was the outlier with
// `_sampleShadowForCascade` hard-coded inside the body. Sprite-lit and
// future per-light variants get a clean shadow-free reuse target while
// mesh PBR keeps calling the wrapping `evalDirectional` (mathematically
// equivalent — see plan-strategy R-3D-mesh-PBR-output-shift).
//
// @internal — exported for sprite-lit re-use inside the engine; external
// material shaders should keep calling `evalDirectional` for backward
// compat with the cascaded-shadow pipeline.
fn evalDirectionalNoShadowLobes(
  normal     : vec3<f32>,
  viewDir    : vec3<f32>,
  baseColor  : vec3<f32>,
  metallic   : f32,
  alphaSq    : f32,
  F0         : vec3<f32>,
  transmission : vec3<f32>,
  useDirectDfgLut: bool,
#ifdef ANISOTROPY_AVAILABLE
  anisotropic : AnisotropicLobe,
#endif
#ifdef SHEEN_AVAILABLE
  sheen : SheenLayer,
#endif
#ifdef DIRECT_DFG_LUT_AVAILABLE
  directDfgLut: texture_2d<f32>, directDfgSampler: sampler,
#endif
) -> DirectLobes {
#ifdef HAIR_SHADING_MODEL
  return hairDirectLobes(viewDir, normalize(-view.lightDir), view.lightColor);
#else
  let l = normalize(-view.lightDir);
  let signedNDotL = dot(normal, l);
  let nDotL = max(signedNDotL, 0.0);
  let signedNDotV = dot(normal, viewDir);
  let nDotV = max(signedNDotV, 1e-5);
  // Unreal's View.MinRoughness: direct lighting only (SceneView.cpp:2921).
  let directAlpha = directLightingAlpha(alphaSq);
  // Unreal BRDF.ush:24-31 N.H / V.H from dot products; with a sun disc
  // (view.sunSourceRadius = sin(half angle) > 0) SphereMaxNoH and
  // EnergyNormalization replace them (BRDF.ush:63-137, ShadingModels.ush:122-160).
  // sunSourceRadius = 0 takes the point-light branch and is bit-identical to it.
  let viewDotLight = dot(viewDir, l);
  var vDotH : f32;
  var dv : f32;
#ifdef ANISOTROPY_AVAILABLE
  if (anisotropic.strength > 0.0) {
    // The spherical-source adjustment only models the isotropic GGX lobe.
    let halfTerms = halfVectorTerms(signedNDotL, signedNDotV, viewDotLight);
    vDotH = halfTerms.y;
    dv = anisotropicDVisibility(anisotropic, l, viewDotLight, nDotV, nDotL, halfTerms.x);
  } else
#endif
  if (view.sunSourceRadius > 0.0) {
    let disc = sunDiscSpecularTerms(signedNDotL, signedNDotV, viewDotLight, view.sunSourceRadius, directAlpha);
    vDotH = disc.y;
    dv = d_ggx(disc.x, directAlpha) * disc.z * v_smith(nDotV, nDotL, directAlpha);
  } else {
    let halfTerms = halfVectorTerms(signedNDotL, signedNDotV, viewDotLight);
    vDotH = halfTerms.y;
    dv = d_ggx(halfTerms.x, directAlpha) * v_smith(nDotV, nDotL, directAlpha);
  }
  var specular = standardOpaqueSpecularWithDv(directAlpha, F0, nDotV, nDotL, vDotH, dv,
    useDirectDfgLut,
#ifdef DIRECT_DFG_LUT_AVAILABLE
    directDfgLut, directDfgSampler,
#endif
  );
  var diffuse = (1.0 - metallic) * baseColor / 3.14159265;
#ifdef SHEEN_AVAILABLE
  let nh = halfVectorTerms(signedNDotL, signedNDotV, viewDotLight).x;
  let layered = evaluateDirectSheen(diffuse, specular, sheen, nDotV, nDotL, nh, vDotH);
  diffuse = layered.diffuse;
  specular = layered.specular;
#endif
#ifdef EYE_SHADING_MODEL
  return eyeDirectLobes(l, nDotL, diffuse, specular, view.lightColor, F0, vDotH);
#else
  let transmitted = transmission * thinSurfaceTransmission(signedNDotL, viewDotLight);
  return DirectLobes((diffuse + specular) * view.lightColor * nDotL + transmitted * view.lightColor,
    diffuse * view.lightColor * nDotL, specular * view.lightColor * nDotL + transmitted * view.lightColor);
#endif
#endif
}

fn evalDirectionalNoShadow(
  normal     : vec3<f32>,
  viewDir    : vec3<f32>,
  baseColor  : vec3<f32>,
  metallic   : f32,
  alphaSq    : f32,
  F0         : vec3<f32>,
  transmission : vec3<f32>,
  useDirectDfgLut: bool,
#ifdef DIRECT_DFG_LUT_AVAILABLE
  directDfgLut: texture_2d<f32>, directDfgSampler: sampler,
#endif
) -> vec3<f32> {
  return directLobesRadiance(evalDirectionalNoShadowLobes(normal, viewDir, baseColor, metallic, alphaSq, F0, transmission, useDirectDfgLut,
#ifdef ANISOTROPY_AVAILABLE
    AnisotropicLobe(),
#endif
#ifdef SHEEN_AVAILABLE
    SheenLayer(),
#endif
#ifdef DIRECT_DFG_LUT_AVAILABLE
    directDfgLut, directDfgSampler,
#endif
));
}

// Surface callers supply the actual receiver plane normal, independently of
// their BRDF normal. Volume receivers use the separate normal-free path.
fn directionalCascadeBlend(layer: u32, count: u32, viewDepth: f32) -> f32 {
  let split = view.splitPlanes[layer].x;
  let width = split * view.cascadeBlend;
  if (layer + 1u >= count || !(width > 0.0)) { return 0.0; }
  return clamp(1.0 - (split - viewDepth) / width, 0.0, 1.0);
}

#ifdef DIRECTIONAL_PCSS_AVAILABLE
fn _projectedDirectionalTap(
  position: vec2<f32>, lastTexel: vec2<i32>, layer: i32, depth: f32, scale: f32,
) -> f32 {
  let base = vec2<i32>(floor(position));
  let lo = clamp(base, vec2<i32>(0), lastTexel);
  let hi = clamp(base + vec2<i32>(1), vec2<i32>(0), lastTexel);
  let stored = vec4<f32>(
    textureLoad(shadowMap, lo, layer, 0),
    textureLoad(shadowMap, vec2<i32>(hi.x, lo.y), layer, 0),
    textureLoad(shadowMap, vec2<i32>(lo.x, hi.y), layer, 0),
    textureLoad(shadowMap, hi, layer, 0));
  // Apply the reverse-Z transition before interpolation. Lit coverage is
  // interpolated, never blocker depth.
  let visibility = clamp(1.0 + (vec4<f32>(depth) - stored) * scale, vec4<f32>(0.0), vec4<f32>(1.0));
  let phase = fract(position);
  let rows = mix(visibility.xz, visibility.yw, phase.x);
  return mix(rows.x, rows.y, phase.y);
}

fn _sampleProjectedDirectionalCascade(
  worldPos: vec3<f32>, layer: u32, layerBase: u32, nDotL: f32, rotation: vec2<f32>,
) -> f32 {
  let clip = _cascadeLightViewProj(layer) * vec4<f32>(worldPos, 1.0);
  let projection = clip.xyz / clip.w;
  let uv = projection.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
  if (!all(uv >= vec2<f32>(0.0)) || !all(uv <= vec2<f32>(1.0)) ||
      !(projection.z >= 0.0 && projection.z <= 1.0)) { return 1.0; }

  let size = vec2<f32>(textureDimensions(shadowMap));
  let aspect = select(1.0, view.splitPlanes[3].w, view.splitPlanes[3].w > 0.0);
  let viewport = size * vec2<f32>(min(1.0, aspect), min(1.0, 1.0 / aspect));
  let lastTexel = max(vec2<i32>(viewport) - vec2<i32>(1), vec2<i32>(0));
  let position = uv * viewport - vec2<f32>(0.5);
  let radius = max(1.0 + view.splitPlanes[2].w, 0.0) * vec2<f32>(1.0, 1.0 / aspect);
  let cascade = view.splitPlanes[layer];
  // The transition follows the cascade texel size in normalized light depth.
  // Grazing shading normals receive a wider transition, with a bounded slope.
  let transition = max(0.00001, 2.5 * cascade.y / max(cascade.z, 0.00001));
  let scale = mix(0.1, 1.0, clamp(nDotL, 0.0, 1.0)) / transition;
  let depth = max(0.0, projection.z + view.depthBias);
  var sum = 0.0;
  for (var i = 0u; i < 5u; i++) {
    let tap = SHADOW_VOGEL_OFFSETS[i];
    let offset = vec2<f32>(dot(tap, vec2<f32>(rotation.x, -rotation.y)),
      dot(tap, rotation.yx));
    sum += _projectedDirectionalTap(position + offset * radius, lastTexel, i32(layer + layerBase), depth, scale);
  }
  return sum * 0.2;
}

fn canUseProjectedDirectionalPcf() -> bool {
  // Admission for the whole-scene, automatic-bias Vogel caster only.
  return view.directionalShadowFilter.x == 6.0 && view.normalBias == 0.0 &&
    view.splitPlanes[0].w == 0.0 && shadowCasterCascade.clampNear != 0u;
}

fn evalProjectedDirectionalShadow(
  worldPos: vec3<f32>, viewZ: f32, layerBase: u32, pixel: vec2<f32>, nDotL: f32,
) -> f32 {
  if (view.cascadeCount < 1.0) { return 1.0; }
  let count = u32(view.cascadeCount);
  let viewDepth = -viewZ;
  if (viewDepth > view.splitPlanes[count - 1u].x) { return 1.0; }
  let layer = pickCascadeLayer(viewDepth, count);
  let blend = directionalCascadeBlend(layer, count, viewDepth);
  let rotation = shadow_vogel_rotation(pixel);
  let sampleCount = select(1u, 2u, blend > 0.0);
  var visibility = 0.0;
  for (var sample = 0u; sample < sampleCount; sample++) {
    let weight = select(1.0 - blend, blend, sample != 0u);
    visibility += weight * _sampleProjectedDirectionalCascade(worldPos, layer + sample,
      layerBase, nDotL, rotation);
  }
  return mix(1.0, visibility, 1.0 - view.splitPlanes[1].w);
}
#endif

// Decode optical thickness in centimeters from the reverse-Z orthographic CSM.
fn cascadeTransmissionVisibility(worldPos : vec3f, layer : u32, layerBase : u32, opacity : f32) -> f32 {
  let matrix = _cascadeLightViewProj(layer);
  let projected = matrix * vec4f(worldPos, 1.0);
  let coord = projected.xyz / projected.w;
  if (!(all(abs(coord.xy) <= vec2f(1.0)) && coord.z >= 0.0 && coord.z <= 1.0)) { return 1.0; }
  let aspect = max(view.splitPlanes[3].w, 0.0001);
  let scale = select(vec2f(1.0), min(vec2f(1.0), vec2f(aspect, 1.0 / aspect)), view.splitPlanes[3].w > 0.0);
  return filteredSubsurfaceShadow(shadowMap, coord.xy * vec2f(0.5, -0.5) + 0.5, scale, i32(layer + layerBase),
    coord.z, 100.0 * view.splitPlanes[layer].z, 0.0, false, opacity);
}

fn directionalTransmissionVisibility(worldPos : vec3f, viewDepth : f32, layerBase : u32, opacity : f32) -> f32 {
  let count = u32(view.cascadeCount);
  if (count == 0u || viewDepth > view.splitPlanes[max(count, 1u) - 1u].x) { return 1.0; }
  let layer = pickCascadeLayer(viewDepth, count);
  let current = cascadeTransmissionVisibility(worldPos, layer, layerBase, opacity);
  let blend = directionalCascadeBlend(layer, count, viewDepth);
  if (blend <= 0.0) { return current; }
  return mix(current, cascadeTransmissionVisibility(worldPos, layer + 1u, layerBase, opacity), blend);
}

fn evalDirectionalShadowFactorAtPixel(
  normal   : vec3<f32>,
  worldPos : vec3<f32>,
  viewZ    : f32,
  layerBase : u32,
  pixel : vec2<f32>,
) -> f32 {
  // `cascadeCount == 0` is the host-side sentinel for DirectionalLight
  // `castShadow:false`.  A non-shadow-casting light must stay fully lit: the
  // fallback depth view and zeroed light matrices only satisfy the bind-group
  // shape and are not a valid CSM sample.  Do this before the count clamp so
  // the disabled path cannot accidentally project through cascade zero.
  if (view.cascadeCount < 1.0) {
    return 1.0;
  }
  let l = normalize(-view.lightDir);
  let count = u32(max(view.cascadeCount, 1.0));
  let viewDepth = -viewZ;
  // `pssmSplit` stores the authored shadowDistance in the last active split.
  // Geometry beyond that distance is intentionally unshadowed; reject it
  // before cascade projection, shadow dimension queries, and the PCF loop.
  if (viewDepth > view.splitPlanes[count - 1u].x) {
    return 1.0;
  }
  let layer = pickCascadeLayer(viewDepth, count);
  // normalBias is a world-space distance, independent of cascade depth span.
  let receiverPosition = worldPos + normal * view.normalBias;
  let blend = directionalCascadeBlend(layer, count, viewDepth);
  // Keep one native filter call site. Duplicating the complete receiver for
  // cascade blending can crash Metal code generation in composed medium shaders.
  // The uniform bound still samples only the current and, when needed, next layer.
  let sampleCount = select(1u, 2u, blend > 0.0);
  var shadow = 1.0;
  for (var sample = 0u; sample < sampleCount; sample++) {
    let value = _sampleShadowForCascade(receiverPosition, layer + sample, normal, l, layerBase, pixel);
    if (sample == 0u) {
      shadow = value;
    } else {
      shadow = mix(shadow, value, blend);
    }
  }
  return mix(1.0, shadow, 1.0 - view.splitPlanes[1].w);
}

// Volume receivers are samples in a medium, not surfaces. They therefore use
// the same cascade selection, layer selection, PCF, and shadow-distance SSOT
// but only the bounded constant receiver bias; a ray direction is never
// treated as a geometric normal for normalBias.
fn evalDirectionalVolumeShadowFactor(
  worldPos : vec3<f32>,
  viewDepth : f32,
) -> f32 {
  if (view.cascadeCount < 1.0 || viewDepth > view.splitPlanes[u32(max(view.cascadeCount, 1.0)) - 1u].x) {
    return 1.0;
  }
  let count = u32(max(view.cascadeCount, 1.0));
  let layer = pickCascadeLayer(viewDepth, count);
  let lightDirection = normalize(-view.lightDir);
  let current = _sampleShadowForCascade(worldPos, layer, vec3<f32>(0.0), lightDirection, 0u, vec2<f32>(0.0));
  if (view.cascadeBlend <= 0.0 || layer + 1u >= count) {
    return current;
  }
  let blendWidth = view.splitPlanes[layer].x * view.cascadeBlend;
  if (blendWidth <= 0.0) {
    return current;
  }
  let blend = clamp(1.0 - (view.splitPlanes[layer].x - viewDepth) / blendWidth, 0.0, 1.0);
  let next = _sampleShadowForCascade(worldPos, layer + 1u, vec3<f32>(0.0), lightDirection, 0u, vec2<f32>(0.0));
  return mix(current, next, blend);
}

// Preserve the coordinate-free public helper for custom receivers. Built-in
// raster receivers supply framebuffer coordinates to the shared pixel path.
fn evalDirectionalShadowFactor(normal: vec3<f32>, worldPos: vec3<f32>,
  viewZ: f32, layerBase: u32) -> f32 {
  return evalDirectionalShadowFactorAtPixel(normal, worldPos, viewZ, layerBase, worldPos.xy);
}
