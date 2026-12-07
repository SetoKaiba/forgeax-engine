import { describe, expect, it } from 'vitest';
import {
  buildAtmosphereBackgroundWgsl,
  buildAtmosphereSkyViewWgsl,
} from '../pipeline/features/atmosphere-sky-shaders.js';
import {
  buildKernel4BglCustomSurfaceWgsl,
  buildKernel4BglStandardPbrWgsl,
  buildKernelTonemapShader,
  kernelBloomBlurComputeShader,
  kernelBloomBlurRasterShader,
  kernelBloomExtractComputeShader,
} from '../pipeline/shaders.js';
import {
  kernelPbrDirectLighting,
  WGSL_KERNEL_DEPTH_PREPASS_SKINNED,
  WGSL_KERNEL_FALLBACK_DEPTH_SKINNED,
  WGSL_KERNEL_SHADOW_SKINNED,
} from '../pipeline/shared-shaders.js';
import { canFoldBloomIntoTonemap } from '../pipeline/standard-graph.js';
import { parseGroupBindGroupLayoutEntries } from '../rhi-replay-helpers.js';

describe('RenderKernel GPU shader specialization & Class 1/2/3 WGSL invariants', () => {
  it('eliminates discard and unused texture samples in default opaque PBR for Apple Silicon HSR', () => {
    const opaqueWgsl = buildKernel4BglStandardPbrWgsl(
      {
        skinned: false,
        unlit: false,
        allowDiscard: false,
        allowPhysicalExt: false,
        texMask: 0,
      },
      {
        allowLocalShadows: false,
        allowPunctualLights: false,
        allowRectLights: false,
        allowSourceExtents: false,
        allowContactShadow: false,
        allowClipOrLodFade: false,
        allowFog: false,
        shadowFilterMode: 'pcf3',
        singleCascade: true,
        shaderFloat16: false,
      },
    );
    expect(opaqueWgsl).not.toContain('discard;');
    expect(opaqueWgsl).not.toContain('textureSample(t_albedo');
    expect(opaqueWgsl).not.toContain('textureSample(t_normal');
    expect(opaqueWgsl).not.toContain('dpdx(mat_uv)');
    expect(opaqueWgsl).not.toContain('enable f16;');
    expect(opaqueWgsl).not.toContain('eval_rect_area_light');
    expect(opaqueWgsl).not.toContain('eval_clearcoat');
    expect(opaqueWgsl).toContain('if (!in_bounds)');

    const maskedWgsl = buildKernel4BglStandardPbrWgsl(
      {
        skinned: false,
        unlit: false,
        allowDiscard: true,
        allowPhysicalExt: true,
        texMask: 1 | 2 | 4,
      },
      {
        allowLocalShadows: true,
        allowPunctualLights: true,
        allowRectLights: true,
        allowSourceExtents: true,
        allowContactShadow: true,
        allowClipOrLodFade: true,
        allowFog: true,
        shadowFilterMode: 'all',
        singleCascade: false,
        shaderFloat16: true,
      },
    );
    expect(maskedWgsl.trimStart().startsWith('enable f16;')).toBe(true);
    expect(maskedWgsl).toContain('discard;');
    expect(maskedWgsl).toContain('textureSample(t_albedo');
    expect(maskedWgsl).toContain('textureSample(t_normal');
    expect(maskedWgsl).toContain('textureSample(t_metallic_roughness');
    expect(maskedWgsl).not.toContain('textureSample(t_occlusion');
    expect(maskedWgsl).toContain('dpdx(mat_uv)');
  });

  it('uses position-only skinning without materializing mat4x4 in skinned shadow & depth prepass VS', () => {
    expect(WGSL_KERNEL_SHADOW_SKINNED).toContain('var sp = vec4<f32>(0.0);');
    expect(WGSL_KERNEL_SHADOW_SKINNED).not.toContain('var skin_mat');
    expect(WGSL_KERNEL_DEPTH_PREPASS_SKINNED).toContain('var sp = vec4<f32>(0.0);');
    expect(WGSL_KERNEL_DEPTH_PREPASS_SKINNED).not.toContain('var skin_mat');
  });

  it('specializes customSurface shaders to strip dead textures, discard, and support opt-in f16', () => {
    const specialized = buildKernel4BglCustomSurfaceWgsl(
      {
        skinned: false,
        fsSurfaceWgsl: 'base = vec3<f32>(0.5, 0.7, 0.3);',
        skipStandardTextureSamples: true,
        allowDiscard: false,
        allowPhysicalExt: false,
      },
      {
        allowLocalShadows: false,
        allowPunctualLights: false,
        allowRectLights: false,
        allowSourceExtents: false,
        allowContactShadow: false,
        allowClipOrLodFade: false,
        allowFog: false,
        shadowFilterMode: 'pcf3',
        singleCascade: false,
        shaderFloat16: true,
      },
    );
    expect(specialized.trimStart().startsWith('enable f16;')).toBe(true);
    expect(specialized).not.toContain('discard;');
    expect(specialized).not.toContain('textureSample(t_albedo');
    expect(specialized).not.toContain('textureSample(t_normal');
  });

  it('generates compute unrolled bloom kernels and folded specialized tonemap shaders', () => {
    const extractF16 = kernelBloomExtractComputeShader(true);
    expect(extractF16.trimStart().startsWith('enable f16;')).toBe(true);
    expect(extractF16).toContain('@compute @workgroup_size(8, 8, 1)');

    const blurCompute = kernelBloomBlurComputeShader(3, false);
    expect(blurCompute).not.toContain('enable f16;');
    expect(blurCompute).toContain('@compute @workgroup_size(8, 8, 1)');
    expect(blurCompute).not.toContain('for (var i');

    const blurRaster = kernelBloomBlurRasterShader(5, true);
    expect(blurRaster.trimStart().startsWith('enable f16;')).toBe(true);
    expect(blurRaster).not.toContain('for (var i');

    const ueTonemap = buildKernelTonemapShader({
      mode: 'ue-filmic',
      hasBarrel: false,
      hasVignette: false,
      hasGrade: false,
      hasGrain: false,
      outputP3: false,
      withColorLut: false,
      foldedBloom: true,
      useF16: true,
      linearLdr: false,
    });
    expect(ueTonemap.trimStart().startsWith('enable f16;')).toBe(true);
    expect(ueTonemap).toContain('ue_film_tone_map');
    expect(ueTonemap).not.toContain('agx_tone_map');
    expect(ueTonemap).not.toContain('aces_filmic');
    expect(ueTonemap).toContain('t_bloom_mip0');
    expect(ueTonemap).toContain('t_bloom_mip4');
    expect(ueTonemap).not.toContain('barrel_distort');

    expect(
      canFoldBloomIntoTonemap({ bloomEnabled: true, directTargetOutput: false } as never, false),
    ).toBe(true);
    expect(
      canFoldBloomIntoTonemap({ bloomEnabled: true, directTargetOutput: false } as never, true),
    ).toBe(false);
    expect(
      canFoldBloomIntoTonemap({ bloomEnabled: false, directTargetOutput: false } as never, false),
    ).toBe(false);
  });

  it('specializes atmosphere sky LUT-only & fast aerial perspective & variable sky-view steps', () => {
    const lutOnlyStandard = buildAtmosphereBackgroundWgsl({
      msaaDepth: false,
      lutOnly: true,
      apEnabled: true,
      apFast: false,
      useF16: false,
    });
    expect(lutOnlyStandard).not.toContain('enable f16;');
    expect(lutOnlyStandard).not.toContain('64u');
    expect(lutOnlyStandard).toContain('16u');

    const lutOnlyFastF16 = buildAtmosphereBackgroundWgsl({
      msaaDepth: false,
      lutOnly: true,
      apEnabled: true,
      apFast: true,
      useF16: true,
    });
    expect(lutOnlyFastF16.trimStart().startsWith('enable f16;')).toBe(true);
    expect(lutOnlyFastF16).toContain('6u');

    const skyOnly = buildAtmosphereBackgroundWgsl({
      msaaDepth: false,
      lutOnly: true,
      apEnabled: false,
      apFast: false,
      useF16: false,
    });
    expect(skyOnly).not.toContain('eval_aerial_perspective');

    const skyViewVar = buildAtmosphereSkyViewWgsl(true, true);
    expect(skyViewVar.trimStart().startsWith('enable f16;')).toBe(true);
    expect(skyViewVar).toContain('mix(4.0, 32.0');
  });

  it('hoists eval_shadow outside non-uniform branches when canEarlyOutShadow is false', () => {
    const hoisted = kernelPbrDirectLighting(false, true, true, {
      canEarlyOutShadow: false,
    });
    expect(hoisted).toContain(
      'let dir_shadow = select(1.0, eval_shadow(in.world_pos, geom_n, cam_dist, in.pos.xy), in.recv_shadow > 0.5);',
    );
    expect(hoisted).toContain('atten = mix(1.0, dir_shadow, dir_sh_int);');
  });

  it('reflects textureLoad-only f32 textures as unfilterable-float for WebGL2 explicit BGLs', () => {
    const entries = parseGroupBindGroupLayoutEntries(WGSL_KERNEL_FALLBACK_DEPTH_SKINNED, 0, false);
    const bonesEntry = entries.find((e) => e.binding === 1);
    expect(bonesEntry?.texture?.sampleType).toBe('unfilterable-float');
    const sampledWgsl = `
      @group(0) @binding(0) var t_albedo: texture_2d<f32>;
      @group(0) @binding(1) var s_albedo: sampler;
      @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        return textureSample(t_albedo, s_albedo, uv);
      }
    `;
    const sampledEntries = parseGroupBindGroupLayoutEntries(sampledWgsl, 0, false);
    expect(sampledEntries.find((e) => e.binding === 0)?.texture?.sampleType).toBe('float');
  });
});
