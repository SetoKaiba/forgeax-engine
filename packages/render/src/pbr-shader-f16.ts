import type { RhiDevice } from '@forgeax/engine-rhi';
import type { MaterialShaderProgram } from '@forgeax/engine-shader';
import { ShaderSource } from '@forgeax/engine-types';

/**
 * True only when the active profile explicitly opts into `shaderFloat16` AND
 * the WebGPU device enabled the optional `'shader-f16'` feature.
 */
export function pbrShaderFloat16Active(
  profile: { readonly shaderFloat16?: boolean | undefined } | undefined,
  device: Pick<RhiDevice, 'features'> | undefined,
): boolean {
  return profile?.shaderFloat16 === true && device?.features?.has('shader-f16') === true;
}

type Float16BodyBuilder = (params: readonly string[]) => string;

interface Float16Rule {
  readonly arity: number;
  readonly build: Float16BodyBuilder;
}

const PBR_FLOAT16_RULES: Readonly<Record<string, Float16Rule>> = {
  specularF90: {
    arity: 1,
    build: ([p0]) => `  let _f0 = vec3<f16>(clamp(${p0}, vec3<f32>(0.0), vec3<f32>(1.0)));
  return f32(saturate(50.0h * max(_f0.r, max(_f0.g, _f0.b))));`,
  },
  f_schlick: {
    arity: 2,
    build: ([p0, p1]) => `  let _vh = f16(clamp(${p0}, 0.0, 1.0));
  let _f0 = vec3<f16>(clamp(${p1}, vec3<f32>(0.0), vec3<f32>(1.0)));
  let _f90 = saturate(50.0h * max(_f0.r, max(_f0.g, _f0.b)));
  let _fresnel = exp2((-5.55473h * _vh - 6.98316h) * _vh);
  return vec3<f32>(_f0 + (vec3<f16>(_f90) - _f0) * _fresnel);`,
  },
  approximateDirectDfg: {
    arity: 2,
    build: ([
      p0,
      p1,
    ]) => `  let _uv = vec2<f16>(clamp(vec2<f32>(${p0}, ${p1}), vec2<f32>(0.0), vec2<f32>(1.0)));
  let _r = _uv.x * vec4<f16>(-1.0h, -0.0275h, -0.572h, 0.022h) + vec4<f16>(1.0h, 0.0425h, 1.04h, -0.04h);
  let _a004 = min(_r.x * _r.x, exp2(-9.28h * _uv.y)) * _r.x + _r.y;
  let _energy = 1.0h - 0.55h * _uv.x;
  let _bias = clamp(1.04h * _a004 + _r.w, 0.0h, _energy);
  return vec2<f32>(f32(_energy - _bias), f32(_bias));`,
  },
  fresnelSchlickRoughness: {
    arity: 3,
    build: ([p0, p1, p2]) => `  let _cos = f16(clamp(${p0}, 0.0, 1.0));
  let _f0 = vec3<f16>(clamp(${p1}, vec3<f32>(0.0), vec3<f32>(1.0)));
  let _rough = f16(clamp(${p2}, 0.0, 1.0));
  let _f90 = saturate(50.0h * max(_f0.r, max(_f0.g, _f0.b)));
  let _oneMinusRough = max(vec3<f16>((1.0h - _rough) * _f90), _f0);
  let _comp = clamp(1.0h - _cos, 0.0h, 1.0h);
  let _sq = _comp * _comp;
  return vec3<f32>(_f0 + (_oneMinusRough - _f0) * (_sq * _sq * _comp));`,
  },
  standardDiffuseWeight: {
    arity: 4,
    build: ([p0, p1, p2, p3]) => `  let _cos = f16(clamp(${p0}, 0.0, 1.0));
  let _f0 = vec3<f16>(clamp(${p1}, vec3<f32>(0.0), vec3<f32>(1.0)));
  let _rough = f16(clamp(${p2}, 0.0, 1.0));
  let _metal = f16(clamp(${p3}, 0.0, 1.0));
  let _f90 = saturate(50.0h * max(_f0.r, max(_f0.g, _f0.b)));
  let _oneMinusRough = max(vec3<f16>((1.0h - _rough) * _f90), _f0);
  let _comp = clamp(1.0h - _cos, 0.0h, 1.0h);
  let _sq = _comp * _comp;
  let _fresnel = _f0 + (_oneMinusRough - _f0) * (_sq * _sq * _comp);
  return vec3<f32>((vec3<f16>(1.0h) - _fresnel) * (1.0h - _metal));`,
  },
  standardSpecularOcclusion: {
    arity: 3,
    build: ([p0, p1, p2]) => `  let _nv = f16(clamp(${p0}, 0.0, 1.0));
  let _ao = f16(clamp(${p1}, 0.0, 1.0));
  let _rough = f16(clamp(${p2}, 0.0, 1.0));
  return f32(clamp(pow(max(_nv + _ao, 1e-4h), _rough * _rough) - 1.0h + _ao, 0.0h, 1.0h));`,
  },
  environmentSingleScatteringFromDfg: {
    arity: 3,
    build: ([p0, p1, p2]) => `  let _ab = vec2<f16>(clamp(${p0}, vec2<f32>(0.0), vec2<f32>(1.0)));
  let _f0 = vec3<f16>(clamp(${p1}, vec3<f32>(0.0), vec3<f32>(1.0)));
  let _f90 = f16(clamp(${p2}, 0.0, 1.0));
  return vec3<f32>(_f0 * _ab.r + vec3<f16>(_ab.g * _f90));`,
  },
  environmentMultiScattering: {
    arity: 3,
    build: ([
      p0,
      p1,
      p2,
    ]) => `  let _single = vec3<f16>(clamp(${p0}, vec3<f32>(0.0), vec3<f32>(1.0)));
  let _ems = f16(clamp(${p1}, 0.0, 1.0));
  let _f0 = vec3<f16>(clamp(${p2}, vec3<f32>(0.0), vec3<f32>(1.0)));
  let _favg = _f0 + (vec3<f16>(1.0h) - _f0) * 0.047619h;
  return vec3<f32>(_single * _favg * _ems / max(vec3<f16>(1.0h) - _ems * _favg, vec3<f16>(1e-4h)));`,
  },
  evaluateSkyPolynomial: {
    arity: 2,
    build: ([p0, p1]) => `  let _nh = vec3<f16>(clamp(${p1}, vec3<f32>(-1.0), vec3<f32>(1.0)));
  let _linear = vec4<f16>(_nh, 1.0h);
  let _quadratic = _nh.xyzz * _nh.yzzx;
  let _axisDiff = _nh.x * _nh.x - _nh.y * _nh.y;
  let _lo = vec4<f32>(-16384.0);
  let _hi = vec4<f32>(16384.0);
  let _a = vec3<f16>(
    dot(vec4<f16>(clamp(${p0}.terms[0], _lo, _hi)), _linear),
    dot(vec4<f16>(clamp(${p0}.terms[1], _lo, _hi)), _linear),
    dot(vec4<f16>(clamp(${p0}.terms[2], _lo, _hi)), _linear),
  );
  let _b = vec3<f16>(
    dot(vec4<f16>(clamp(${p0}.terms[3], _lo, _hi)), _quadratic),
    dot(vec4<f16>(clamp(${p0}.terms[4], _lo, _hi)), _quadratic),
    dot(vec4<f16>(clamp(${p0}.terms[5], _lo, _hi)), _quadratic),
  );
  let _c = vec3<f16>(clamp(${p0}.terms[6].xyz, vec3<f32>(-16384.0), vec3<f32>(16384.0)));
  return vec3<f32>(max(_a + _b + _c * _axisDiff, vec3<f16>(0.0h)));`,
  },
  inverseRotateEnvironment: {
    arity: 2,
    build: ([p0, p1]) => `  let _d = vec3<f16>(clamp(${p0}, vec3<f32>(-1.0), vec3<f32>(1.0)));
  let _q = vec4<f16>(clamp(normalize(${p1}), vec4<f32>(-1.0), vec4<f32>(1.0)));
  let _t = 2.0h * cross(_q.xyz, _d);
  return vec3<f32>(_d - _q.w * _t + cross(_q.xyz, _t));`,
  },
};

function findMatchingDelimiter(
  source: string,
  openIndex: number,
  open: string,
  close: string,
): number {
  let depth = 0;
  for (let i = openIndex; i < source.length; i++) {
    const ch = source[i];
    if (ch === open) depth++;
    else if (ch === close) {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function parseParameterNames(paramList: string): string[] {
  const names: string[] = [];
  for (const part of paramList.split(',')) {
    const trimmed = part.trim();
    if (trimmed.length === 0) continue;
    const colon = trimmed.indexOf(':');
    if (colon < 0) return [];
    const nameMatch = /([A-Za-z_]\w*)\s*$/u.exec(trimmed.slice(0, colon));
    if (nameMatch === null || nameMatch[1] === undefined) return [];
    names.push(nameMatch[1]);
  }
  return names;
}

function rewriteFunctionToFloat16(
  source: string,
  baseName: string,
  rule: Float16Rule,
): { readonly source: string; readonly changed: boolean } {
  const matcher = new RegExp(`(^|\\n)fn\\s+${baseName}(?:X?_naga_oil_mod_\\w+)?\\s*\\(`, 'm');
  const match = matcher.exec(source);
  if (match === null) return { source, changed: false };
  const openParen = match.index + match[0].length - 1;
  const closeParen = findMatchingDelimiter(source, openParen, '(', ')');
  if (closeParen < 0) return { source, changed: false };
  const params = parseParameterNames(source.slice(openParen + 1, closeParen));
  if (params.length !== rule.arity) return { source, changed: false };
  const openBrace = source.indexOf('{', closeParen);
  if (openBrace < 0) return { source, changed: false };
  const closeBrace = findMatchingDelimiter(source, openBrace, '{', '}');
  if (closeBrace < 0) return { source, changed: false };
  const body = `\n${rule.build(params)}\n`;
  return {
    source: `${source.slice(0, openBrace + 1)}${body}${source.slice(closeBrace)}`,
    changed: true,
  };
}

/**
 * Emit a conditional `enable f16;` PBR shader path for bounded `[0, 1]` / `[-1, 1]`
 * BRDF, Fresnel, DFG, and IBL helpers. Positions, depth, shadow coordinates, UVs,
 * and HDR radiance accumulators stay strictly in `f32`, and every value is clamped
 * before casting to `f16`.
 */
export function promotePbrWgslToFloat16(source: string): string {
  let updated = source;
  let changed = false;
  for (const [name, rule] of Object.entries(PBR_FLOAT16_RULES)) {
    const step = rewriteFunctionToFloat16(updated, name, rule);
    if (step.changed) {
      updated = step.source;
      changed = true;
    }
  }
  if (!changed) return source;
  return /^\s*enable\s+f16\s*;/m.test(updated) ? updated : `enable f16;\n${updated}`;
}

const promotedPrograms = new WeakMap<MaterialShaderProgram, MaterialShaderProgram>();

/** Cached `f16`-promoted MaterialShaderProgram (or string) for opt-in PBR pipelines. */
export function promotePbrSourceToFloat16(
  source: string | MaterialShaderProgram,
): string | MaterialShaderProgram {
  if (typeof source === 'string') return promotePbrWgslToFloat16(source);
  const cached = promotedPrograms.get(source);
  if (cached !== undefined) return cached;
  const promotedCode = promotePbrWgslToFloat16(source.source);
  const next: MaterialShaderProgram =
    promotedCode === source.source
      ? source
      : {
          ...source,
          source: promotedCode,
          sourceReference: new ShaderSource([promotedCode]),
        };
  promotedPrograms.set(source, next);
  return next;
}
