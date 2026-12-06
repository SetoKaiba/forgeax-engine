import {
  type MaterialShaderProgram,
  materialDepthCoversEntry,
  STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE,
  STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE,
  STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE,
  STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE,
  STANDARD_LEAN_LIGHTING_OVERRIDE,
  STANDARD_TEXTURE_MASK_OVERRIDE,
} from '@forgeax/engine-shader';
import { ShaderSource } from '@forgeax/engine-types';
import { describe, expect, it } from 'vitest';
import { freezeRenderProfile, validateRenderProfile } from '../assembly/renderer-profile';
import {
  materialAbiRasterConstants,
  materialVertexConstants,
  projectFragmentEntrySpecializationConstants,
  projectStandardCoverageConstants,
} from '../material-stage-constants';
import {
  pbrShaderFloat16Active,
  promotePbrSourceToFloat16,
  promotePbrWgslToFloat16,
} from '../pbr-shader-f16';
import { DEFAULT_STANDARD_PROFILE } from '../pipeline/standard-profile';
import {
  RENDERING_REQUIREMENT_KEYS,
  type RenderQualityGroups,
  renderProfileForQuality,
} from '../quality';
import { packStandardLightingSpecialization } from '../record/directional-shadow-simple';
import type { RenderProfile } from '../render-contract';

const HIGH_QUALITY: RenderQualityGroups = {
  resolution: 'high',
  shadows: 'high',
  ambientOcclusion: 'high',
  reflections: 'high',
  globalIllumination: 'high',
  volumetrics: 'high',
  textures: 'high',
  shading: 'high',
};

describe('opt-in performance profile schema & validation', () => {
  it('leaves all Tier 2 and Tier 3 opt-in switches absent (default OFF) on DEFAULT_STANDARD_PROFILE', () => {
    expect(DEFAULT_STANDARD_PROFILE.shaderFloat16).toBeUndefined();
    expect(DEFAULT_STANDARD_PROFILE.tsrQuality).toBeUndefined();
    expect(DEFAULT_STANDARD_PROFILE.atmosphere?.skyViewVariableSteps).toBeUndefined();
    expect(DEFAULT_STANDARD_PROFILE.atmosphere?.skyViewPositionQuantizationM).toBeUndefined();
    expect(RENDERING_REQUIREMENT_KEYS).toContain('shaderFloat16');
    expect(RENDERING_REQUIREMENT_KEYS).toContain('tsrQuality');
  });

  it('validates and freezes valid opt-in profile fields and rejects invalid values', () => {
    const valid: RenderProfile = {
      ...DEFAULT_STANDARD_PROFILE,
      shaderFloat16: true,
      tsrQuality: 'fast',
      atmosphere: {
        ...DEFAULT_STANDARD_PROFILE.atmosphere,
        skyViewVariableSteps: true,
        skyViewPositionQuantizationM: 2.5,
      },
    };
    expect(validateRenderProfile(valid)).toBeUndefined();
    const frozen = freezeRenderProfile(valid);
    expect(frozen.shaderFloat16).toBe(true);
    expect(frozen.tsrQuality).toBe('fast');
    expect(frozen.atmosphere?.skyViewVariableSteps).toBe(true);
    expect(frozen.atmosphere?.skyViewPositionQuantizationM).toBe(2.5);
    expect(Object.isFrozen(frozen)).toBe(true);
    expect(Object.isFrozen(frozen.atmosphere)).toBe(true);

    expect(
      validateRenderProfile({
        ...DEFAULT_STANDARD_PROFILE,
        shaderFloat16: 'yes' as unknown as boolean,
      }),
    ).toBeDefined();
    expect(
      validateRenderProfile({
        ...DEFAULT_STANDARD_PROFILE,
        tsrQuality: 'ultra' as unknown as 'fast',
      }),
    ).toBeDefined();
    expect(
      validateRenderProfile({
        ...DEFAULT_STANDARD_PROFILE,
        atmosphere: { skyViewVariableSteps: 1 as unknown as boolean },
      }),
    ).toBeDefined();
    for (const bad of [-0.1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(
        validateRenderProfile({
          ...DEFAULT_STANDARD_PROFILE,
          atmosphere: { skyViewPositionQuantizationM: bad },
        }),
      ).toBeDefined();
    }
    expect(
      validateRenderProfile({
        ...DEFAULT_STANDARD_PROFILE,
        atmosphere: { skyViewPositionQuantizationM: 0 },
      }),
    ).toBeUndefined();
  });

  it('carries qualityLimits.ambientOcclusion.resolutionScale onto StandardProfile.quality', () => {
    const projected = renderProfileForQuality(DEFAULT_STANDARD_PROFILE, HIGH_QUALITY, {
      ambientOcclusion: { resolutionScale: 0.5 },
    });
    expect(projected.quality?.ambientOcclusion.resolutionScale).toBe(0.5);
    expect(validateRenderProfile(projected)).toBeUndefined();
  });
});

describe('PBR specialization constants and depth-primed forward coverage', () => {
  const fullOverrides = {
    overrideIds: [
      STANDARD_TEXTURE_MASK_OVERRIDE,
      STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE,
      STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE,
      STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE,
      STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE,
      STANDARD_LEAN_LIGHTING_OVERRIDE,
    ],
  };

  it('packs lighting specialization into raster constants and strips it from vertex & coverage stages', () => {
    const packed = packStandardLightingSpecialization({
      directionalShadowFilter: 6,
      hasPunctualLights: false,
      hasAdditionalDirectional: false,
      leanLighting: true,
      shaderFloat16: true,
    });
    const raster = materialAbiRasterConstants(0b101, 0, undefined, packed);
    expect(raster).toMatchObject({
      [STANDARD_TEXTURE_MASK_OVERRIDE]: 0b101,
      [STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE]: 6,
      [STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE]: 0,
      [STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE]: 0,
      [STANDARD_LEAN_LIGHTING_OVERRIDE]: 1,
    });
    expect(materialVertexConstants(raster)).toEqual({
      [STANDARD_TEXTURE_MASK_OVERRIDE]: 0b101,
    });
    const coverage = projectStandardCoverageConstants(raster, 'coverage');
    expect(coverage?.[STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE]).toBeUndefined();
    expect(coverage?.[STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE]).toBeUndefined();
    expect(coverage?.[STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE]).toBeUndefined();
    expect(coverage?.[STANDARD_LEAN_LIGHTING_OVERRIDE]).toBeUndefined();
  });

  it('specializes direct-output tonemap off on HDR targets and filters undeclared/entry-ineligible overrides', () => {
    const packed = packStandardLightingSpecialization({
      directionalShadowFilter: 6,
      hasPunctualLights: false,
      hasAdditionalDirectional: false,
      leanLighting: true,
    });
    const raster = materialAbiRasterConstants(1, undefined, undefined, packed);

    const hdrMain = projectFragmentEntrySpecializationConstants(
      fullOverrides,
      'fs_main',
      'rgba16float',
      raster,
    );
    expect(hdrMain).toEqual({
      [STANDARD_TEXTURE_MASK_OVERRIDE]: 1,
      [STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE]: 6,
      [STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE]: 0,
      [STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE]: 0,
      [STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE]: 0,
      [STANDARD_LEAN_LIGHTING_OVERRIDE]: 1,
    });

    const sdrMain = projectFragmentEntrySpecializationConstants(
      fullOverrides,
      'fs_main',
      'bgra8unorm',
      raster,
    );
    expect(sdrMain?.[STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE]).toBeUndefined();

    // fs_forward_sun_shadow skips directional shadow filter 64020 (sun shadow comes from screen map).
    const sunShadow = projectFragmentEntrySpecializationConstants(
      fullOverrides,
      'fs_forward_sun_shadow',
      'rgba16float',
      raster,
    );
    expect(sunShadow?.[STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE]).toBeUndefined();
    expect(sunShadow?.[STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE]).toBe(0);
    expect(sunShadow?.[STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE]).toBe(0);

    // Pre-depth / velocity / gbuffer / vertex-only strip all lighting overrides.
    for (const entry of ['fs_scene_velocity', 'fs_depth_masked', 'fs_gbuffer', null] as const) {
      const projected = projectFragmentEntrySpecializationConstants(
        fullOverrides,
        entry,
        'rgba16float',
        raster,
      );
      expect(projected).toEqual({ [STANDARD_TEXTURE_MASK_OVERRIDE]: 1 });
    }

    // LEAN_LIGHTING=true compiled variants omit 64024 and 64023 from overrideIds.
    const simpleLeanProgram = {
      overrideIds: [
        STANDARD_TEXTURE_MASK_OVERRIDE,
        STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE,
        STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE,
      ],
    };
    expect(
      projectFragmentEntrySpecializationConstants(
        simpleLeanProgram,
        'fs_main',
        'rgba16float',
        raster,
      ),
    ).toEqual({
      [STANDARD_TEXTURE_MASK_OVERRIDE]: 1,
      [STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE]: 0,
      [STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE]: 0,
    });
  });

  it('marks fs_forward_sun_shadow as covered by scene pre-depth for equal-compare priming', () => {
    const entry = (name: string) => ({
      name,
      stage: 'fragment' as const,
      bindings: [],
      effects: {
        mayDiscard: false,
        writesDepth: false,
        writesSampleMask: false,
        writesStorage: false,
      },
    });
    const program = {
      entryPoints: [
        entry('fs_depth_masked'),
        entry('fs_main'),
        entry('fs_opaque'),
        entry('fs_forward_screen'),
        entry('fs_forward_sun_shadow'),
      ],
    };
    expect(materialDepthCoversEntry(program, 'fs_forward_sun_shadow')).toBe(true);
    expect(materialDepthCoversEntry(program, 'fs_main')).toBe(true);
    expect(materialDepthCoversEntry(program, 'fs_opaque')).toBe(true);
    expect(materialDepthCoversEntry(program, 'fs_forward_screen')).toBe(true);
  });
});

describe('PBR Tier 2 opt-in shaderFloat16 promotion', () => {
  const sampleWgsl = `
fn d_ggx(nDotH: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  return (a * a) / (3.14159265 * nDotH * nDotH);
}
fn approximateDirectDfgX_naga_oil_mod_ABC(roughness_1: f32, nDotV: f32) -> vec2<f32> {
  return vec2<f32>(roughness_1, nDotV);
}
fn f_schlickX_naga_oil_mod_ABC(vDotH: f32, f0_1: vec3<f32>) -> vec3<f32> {
  return f0_1;
}
fn evaluateSkyPolynomialX_naga_oil_mod_XYZ(packed: SkySh, n: vec3<f32>) -> vec3<f32> {
  return packed.terms[0].xyz + n;
}
`;

  it('activates only when both profile.shaderFloat16 and device shader-f16 feature are true', () => {
    const withF16 = { features: new Set(['shader-f16']) };
    const withoutF16 = { features: new Set<string>() };
    expect(pbrShaderFloat16Active(undefined, withF16)).toBe(false);
    expect(pbrShaderFloat16Active({ shaderFloat16: false }, withF16)).toBe(false);
    expect(pbrShaderFloat16Active({ shaderFloat16: true }, withoutF16)).toBe(false);
    expect(pbrShaderFloat16Active({ shaderFloat16: true }, undefined)).toBe(false);
    expect(pbrShaderFloat16Active({ shaderFloat16: true }, withF16)).toBe(true);
  });

  it('rewrites mangled bounded PBR helpers with explicit clamps while keeping d_ggx in f32', () => {
    const promoted = promotePbrWgslToFloat16(sampleWgsl);
    expect(promoted.startsWith('enable f16;\n')).toBe(true);
    expect(promoted).toContain(
      'vec2<f16>(clamp(vec2<f32>(roughness_1, nDotV), vec2<f32>(0.0), vec2<f32>(1.0)))',
    );
    expect(promoted).toContain('vec3<f16>(clamp(f0_1, vec3<f32>(0.0), vec3<f32>(1.0)))');
    expect(promoted).toContain('vec3<f16>(clamp(n, vec3<f32>(-1.0), vec3<f32>(1.0)))');
    // High-dynamic-range GGX NDF stays untouched in f32.
    expect(promoted).toContain(
      'fn d_ggx(nDotH: f32, roughness: f32) -> f32 {\n  let a = roughness * roughness;',
    );
    // Idempotent: re-promoting does not duplicate `enable f16;`.
    expect(promotePbrWgslToFloat16(promoted).match(/enable f16;/g)).toHaveLength(1);
    // Unrelated WGSL without PBR helpers stays untouched.
    const unrelated = 'fn custom(x: f32) -> f32 { return x; }';
    expect(promotePbrWgslToFloat16(unrelated)).toBe(unrelated);
  });

  it('caches promoted MaterialShaderProgram with a distinct ShaderSource identity', () => {
    const program = {
      source: sampleWgsl,
      sourceReference: new ShaderSource([sampleWgsl]),
      overrideIds: [],
      hasFragmentStage: true,
      hasTemporalEntries: false,
      usesStorageBuffer: true,
    } as unknown as MaterialShaderProgram;
    const first = promotePbrSourceToFloat16(program) as MaterialShaderProgram;
    const second = promotePbrSourceToFloat16(program) as MaterialShaderProgram;
    expect(second).toBe(first);
    expect(first).not.toBe(program);
    expect(first.sourceReference).not.toBe(program.sourceReference);
    expect(first.source.startsWith('enable f16;\n')).toBe(true);
  });
});
