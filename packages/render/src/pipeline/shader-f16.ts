import type { RhiDevice } from '@forgeax/engine-rhi';

/** True when the active device enabled the optional WebGPU `shader-f16` feature. */
export function deviceSupportsShaderFloat16(
  device: Pick<RhiDevice, 'features'> | undefined,
): boolean {
  return device?.features?.has('shader-f16') === true;
}

function findWgslFunctionBounds(
  source: string,
  name: string,
): { readonly start: number; readonly end: number } | undefined {
  const matcher = new RegExp(`(^|\\n)fn\\s+${name}\\s*\\(`, 'm');
  const match = matcher.exec(source);
  if (match === null) return undefined;
  const start = match.index + (match[1]?.length ?? 0);
  const openBrace = source.indexOf('{', start);
  if (openBrace < 0) return undefined;
  let depth = 0;
  for (let i = openBrace; i < source.length; i++) {
    const ch = source[i];
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) return { start, end: i + 1 };
    }
  }
  return undefined;
}

/**
 * Promote selected bounded WGSL helper functions to `f16` on opt-in devices.
 * Leaves depth, world/view positions, UVs, and HDR accumulators in `f32`,
 * and clamps values before every `f16` cast.
 */
export function promoteWgslFunctionsToFloat16(
  source: string,
  replacements: Readonly<Record<string, string>>,
): string {
  let updated = source;
  let changed = false;
  for (const [name, replacement] of Object.entries(replacements)) {
    const bounds = findWgslFunctionBounds(updated, name);
    if (bounds === undefined) continue;
    updated = `${updated.slice(0, bounds.start)}${replacement}${updated.slice(bounds.end)}`;
    changed = true;
  }
  if (!changed) return source;
  return /^\s*enable\s+f16\s*;/m.test(updated) ? updated : `enable f16;\n${updated}`;
}

function bindingVarName(source: string, group: number, binding: number, fallback: string): string {
  const matcher = new RegExp(
    `@group\\(${group}\\)\\s*@binding\\(${binding}\\)\\s*var(?:<[^>]+>)?\\s+(\\w+)`,
  );
  return matcher.exec(source)?.[1] ?? fallback;
}

function buildSsaoF16Functions(screenSsaoVar: string): Readonly<Record<string, string>> {
  return {
    encodeSsaoNormal: `fn encodeSsaoNormal(n: vec3<f32>) -> vec2<f32> {
  let nh = vec3<f16>(clamp(n, vec3<f32>(-1.0), vec3<f32>(1.0)));
  let denom = max(abs(nh.x) + abs(nh.y) + abs(nh.z), 1e-4h);
  var oct = nh.xy / denom;
  if (nh.z < 0.0h) {
    oct = (1.0h - abs(oct.yx)) * select(vec2<f16>(-1.0h), vec2<f16>(1.0h), oct >= vec2<f16>(0.0h));
  }
  return vec2<f32>(oct * 0.5h + 0.5h);
}`,
    decodeSsaoNormal: `fn decodeSsaoNormal(encoded: vec2<f32>) -> vec3<f32> {
  let oct = vec2<f16>(clamp(encoded, vec2<f32>(0.0), vec2<f32>(1.0))) * 2.0h - 1.0h;
  var n = vec3<f16>(oct, 1.0h - abs(oct.x) - abs(oct.y));
  let fold = max(-n.z, 0.0h);
  n = vec3<f16>(n.xy + select(vec2<f16>(fold), vec2<f16>(-fold), n.xy >= vec2<f16>(0.0h)), n.z);
  return normalize(vec3<f32>(n));
}`,
    screenSsaoDownsample: `fn screenSsaoDownsample(taps: array<vec4<f32>, 4>) -> vec4<f32> {
  let z = max(max(taps[0].w, taps[1].w), max(taps[2].w, taps[3].w));
  let inverseThreshold = 100.0 * ${screenSsaoVar}.mip.z * ${screenSsaoVar}.phase.z;
  var weighted = vec3<f16>(0.001h);
  var weight = 0.001h;
  for (var i = 0u; i < 4u; i++) {
    let sim = f16(clamp(1.0 - abs(taps[i].w - z) * inverseThreshold, 0.0, 1.0));
    let n = vec3<f16>(clamp(taps[i].xyz, vec3<f32>(-1.0), vec3<f32>(1.0)));
    weighted += (n * 0.5h + 0.5h) * sim;
    weight += sim;
  }
  return vec4<f32>(vec3<f32>(weighted / weight * 2.0h - 1.0h), z);
}`,
    screenSsaoQuad: `fn screenSsaoQuad(in: SsaoVsOut, normal: vec3<f32>, visibility: f32) -> f32 {
  let center = vec4<f32>(normal, visibility);
  let parity = vec2<f32>(vec2<u32>(in.position.xy) & vec2<u32>(1u)) * 2.0 - 1.0;
  let horizontal = center - dpdxFine(center) * parity.x;
  let vertical = center - dpdyFine(center) * parity.y;
  let nH = vec3<f16>(clamp(normal, vec3<f32>(-1.0), vec3<f32>(1.0)));
  let hH = vec4<f16>(clamp(horizontal, vec4<f32>(-1.0), vec4<f32>(1.0)));
  let vH = vec4<f16>(clamp(vertical, vec4<f32>(-1.0), vec4<f32>(1.0)));
  let visH = f16(clamp(visibility, 0.0, 1.0));
  let alignment = clamp(vec2<f16>(dot(nH, hH.xyz), dot(nH, vH.xyz)), vec2<f16>(0.0h), vec2<f16>(1.0h));
  let squared = alignment * alignment;
  let weight = squared * squared;
  let filtered = f32((visH + dot(vec2<f16>(hH.w, vH.w), weight)) / (1.0h + weight.x + weight.y));
  let quality = u32(${screenSsaoVar}.kernel.w);
  return select(visibility, filtered, quality == 1u || quality == 2u);
}`,
    screenSsaoFinishWeight: `fn screenSsaoFinishWeight(visibility: f32, fade: f32, power: f32, intensity: f32) -> f32 {
  let vH = f16(clamp(visibility, 0.0, 1.0));
  let fadeH = f16(clamp(fade, 0.0, 1.0));
  let faded = mix(vH, 1.0h, fadeH);
  let powerH = f16(clamp(power, 0.0, 100.0));
  let intensityH = f16(clamp(intensity, 0.0, 100.0));
  let powered = select(1.0h, pow(max(faded, 1e-4h), powerH), powerH > 0.0h);
  return f32(1.0h - (1.0h - powered) * intensityH);
}`,
    screenSsaoBilateralWeight: `fn screenSsaoBilateralWeight(
  centerNormal: vec3<f32>,
  tapNormal: vec3<f32>,
  centerDepth: f32,
  tapDepth: f32,
) -> f32 {
  let relDepth = abs(tapDepth - centerDepth) / max(centerDepth, 0.1);
  let depthWeight = f16(exp(-min(relDepth * 16.0, 10.0)));
  let cn = vec3<f16>(clamp(centerNormal, vec3<f32>(-1.0), vec3<f32>(1.0)));
  let tn = vec3<f16>(clamp(tapNormal, vec3<f32>(-1.0), vec3<f32>(1.0)));
  let align = clamp(dot(cn, tn), 0.0h, 1.0h);
  let align2 = align * align;
  return f32(depthWeight * align2 * align2);
}`,
  };
}

/** Promote bounded SSAO normal/quad/weight math to `f16` when opted in on a `shader-f16` device. */
export function promoteSsaoWgslToFloat16(source: string): string {
  if (!source.includes('fn screenSsaoQuad(')) return source;
  const screenSsaoVar = bindingVarName(source, 0, 14, 'screenSsao');
  return promoteWgslFunctionsToFloat16(source, buildSsaoF16Functions(screenSsaoVar));
}

function buildStandardOutputV2F16Functions(
  sourceVar: string,
  samplerVar: string,
  outputVar: string,
): Readonly<Record<string, string>> {
  return {
    encodeSrgb: `fn encodeSrgb(color: vec3<f32>) -> vec3<f32> {
  let c = vec3<f16>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)));
  let low = c * 12.92h;
  let high = 1.055h * pow(max(c, vec3<f16>(1e-4h)), vec3<f16>(0.41666667h)) - 0.055h;
  return vec3<f32>(select(high, low, c <= vec3<f16>(0.0031308h)));
}`,
    decodeSrgb: `fn decodeSrgb(color: vec3<f32>) -> vec3<f32> {
  let c = vec3<f16>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)));
  let high = pow((c + 0.055h) / 1.055h, vec3<f16>(2.4h));
  let low = c / 12.92h;
  return vec3<f32>(select(high, low, c <= vec3<f16>(0.04045h)));
}`,
    luma: `fn luma(color: vec3<f32>) -> f32 {
  let c = vec3<f16>(clamp(color, vec3<f32>(-65504.0), vec3<f32>(65504.0)));
  return f32(dot(c, vec3<f16>(0.299h, 0.587h, 0.114h)));
}`,
    vignetteMix: `fn vignetteMix(color: vec3<f32>, vignetteColor: vec3<f32>, amount: f32) -> vec3<f32> {
  let c = vec3<f16>(clamp(color, vec3<f32>(-65504.0), vec3<f32>(65504.0)));
  let v = vec3<f16>(clamp(vignetteColor, vec3<f32>(-65504.0), vec3<f32>(65504.0)));
  let w = f16(clamp(amount, 0.0, 1.0));
  return vec3<f32>(mix(c, v, w));
}`,
    filterEncoded: `fn filterEncoded(uv: vec2<f32>, fxaa: bool) -> vec4<f32> {
  let center = textureSampleLevel(${sourceVar}, ${samplerVar}, uv, 0.0);
  if (!fxaa && ${outputVar}.finish.z == 0.0) { return center; }
  let texel = 1.0 / vec2<f32>(textureDimensions(${sourceVar}));
  let lumaW = vec3<f16>(0.299h, 0.587h, 0.114h);
  let cRgb = vec3<f16>(clamp(center.rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
  let nw = vec3<f16>(clamp(textureSampleLevel(${sourceVar}, ${samplerVar}, uv + texel * vec2<f32>(-1.0, -1.0), 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
  let ne = vec3<f16>(clamp(textureSampleLevel(${sourceVar}, ${samplerVar}, uv + texel * vec2<f32>(1.0, -1.0), 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
  let sw = vec3<f16>(clamp(textureSampleLevel(${sourceVar}, ${samplerVar}, uv + texel * vec2<f32>(-1.0, 1.0), 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
  let se = vec3<f16>(clamp(textureSampleLevel(${sourceVar}, ${samplerVar}, uv + texel * vec2<f32>(1.0, 1.0), 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
  let light = vec4<f16>(dot(nw, lumaW), dot(ne, lumaW), dot(sw, lumaW), dot(se, lumaW));
  let centerLight = dot(cRgb, lumaW);
  let minimum = min(centerLight, min(min(light.x, light.y), min(light.z, light.w)));
  let maximum = max(centerLight, max(max(light.x, light.y), max(light.z, light.w)));
  let contrast = maximum - minimum;
  var color = cRgb;
  if (fxaa && contrast > max(0.0312h, maximum * 0.10h)) {
    let lf = vec4<f32>(light);
    var direction = vec2<f32>(-(lf.x + lf.y - lf.z - lf.w), lf.x + lf.z - lf.y - lf.w);
    let reduce = max(dot(lf, vec4<f32>(0.03125)), 0.0078125);
    direction = clamp(direction / (min(abs(direction.x), abs(direction.y)) + reduce), vec2<f32>(-8.0), vec2<f32>(8.0)) * texel;
    let a = 0.5h * (
      vec3<f16>(clamp(textureSampleLevel(${sourceVar}, ${samplerVar}, uv - direction / 6.0, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0)))
      + vec3<f16>(clamp(textureSampleLevel(${sourceVar}, ${samplerVar}, uv + direction / 6.0, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0))));
    let b = a * 0.5h + 0.25h * (
      vec3<f16>(clamp(textureSampleLevel(${sourceVar}, ${samplerVar}, uv - direction * 0.5, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0)))
      + vec3<f16>(clamp(textureSampleLevel(${sourceVar}, ${samplerVar}, uv + direction * 0.5, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(1.0))));
    let lb = dot(b, lumaW);
    color = select(b, a, lb < minimum || lb > maximum);
  }
  let sharp = f16(clamp(${outputVar}.finish.z, -8.0, 8.0));
  let edgeFade = 1.0h - smoothstep(0.04h, 0.22h, contrast);
  color += (cRgb - (nw + ne + sw + se) * 0.25h) * sharp * edgeFade;
  return vec4<f32>(vec3<f32>(color), center.a);
}`,
  };
}

/** Promote bounded LDR output/FXAA math in Standard Output V2 to `f16` on opt-in devices. */
export function promoteStandardOutputV2WgslToFloat16(source: string): string {
  if (!source.includes('fn encodeSrgb(') || !source.includes('fn filterEncoded(')) return source;
  const sourceVar = bindingVarName(source, 0, 0, 'source');
  const samplerVar = bindingVarName(source, 0, 1, 'sourceSampler');
  const outputVar = bindingVarName(source, 0, 2, 'output');
  return promoteWgslFunctionsToFloat16(
    source,
    buildStandardOutputV2F16Functions(sourceVar, samplerVar, outputVar),
  );
}
