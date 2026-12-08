import { describe, expect, it, vi } from 'vitest';
import { ok } from '../errors.js';
import { KernelRenderGraphBuilder } from '../graph/builder.js';
import { TemporalHistoryPool } from '../graph/temporal-history.js';
import type { BindingSetId, BufferId, SamplerId, ShaderProgramId, TextureId } from '../handles.js';
import {
  buildAtmosphereBackgroundWgsl,
  buildAtmosphereDistantSkyComputeWgsl,
  buildAtmosphereSkyViewWgsl,
} from '../pipeline/features/atmosphere-sky-shaders.js';
import { createLumenHwrtKernelFeature } from '../pipeline/features/lumen-hwrt-feature.js';
import {
  buildTaaComputeResolveWgsl,
  buildTaaResolveWgsl,
} from '../pipeline/features/taa-feature.js';
import { createTsrKernelFeature, tsrJitterSampleCount } from '../pipeline/features/tsr-feature.js';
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
import { StandardShaderSpecializationCache } from '../pipeline/standard-shader-specialization.js';
import { parseGroupBindGroupLayoutEntries } from '../rhi-replay-helpers.js';
import { KernelSceneObjects } from '../scene-objects.js';

describe('RenderKernel GPU shader specialization & Class 1/2/3 WGSL invariants', () => {
  it('eliminates discard, unused texture samples, light-tree walk, and point shadows in default opaque PBR', () => {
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
    expect(opaqueWgsl).not.toContain('s_light_tree[');
    expect(opaqueWgsl).not.toContain('point_shadow_for');
    expect(opaqueWgsl).not.toContain('sample_point_shadow_pcf');
    expect(opaqueWgsl).not.toContain('let dir_sp = sample_cascade_pcf');
    expect(opaqueWgsl).toContain('for (var i: u32 = 0u; i < light_count; i = i + 1u)');
    expect(opaqueWgsl).toContain('if (!in_bounds)');

    // Punctual lights without local shadows restore light-tree walk while still stripping point shadows.
    const punctualNoShadowWgsl = buildKernel4BglStandardPbrWgsl(
      {
        skinned: false,
        unlit: false,
        allowDiscard: false,
        allowPhysicalExt: false,
        texMask: 0,
      },
      {
        allowLocalShadows: false,
        allowPunctualLights: true,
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
    expect(punctualNoShadowWgsl).toContain('s_light_tree[');
    expect(punctualNoShadowWgsl).not.toContain('point_shadow_for');
    expect(punctualNoShadowWgsl).not.toContain('sample_point_shadow_pcf');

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
    expect(maskedWgsl).toContain('s_light_tree[');
    expect(maskedWgsl).toContain('point_shadow_for');
    expect(maskedWgsl).toContain('sample_point_shadow_pcf');
    expect(maskedWgsl).toContain('let dir_sp = sample_cascade_pcf');
  });

  it('latches singleCascade=false and allowLocalShadows=true when multiple shadow-casting directional lights exist', () => {
    const mockAssets = {
      registerShaderProgram: vi.fn(() => ok(1 as ShaderProgramId)),
      destroyShaderProgram: vi.fn(),
    };
    const cache = new StandardShaderSpecializationCache(
      mockAssets as never,
      true,
      'rgba16float',
      'rgba8unorm',
      false,
    );
    const baseCamera = { position: [0, 0, 5] as const, viewProj: new Float32Array(16) };
    cache.syncSceneCaps(
      {
        camera: baseCamera,
        lights: [
          {
            kind: 'directional',
            direction: [0, -1, 0],
            color: [1, 1, 1],
            intensity: 1,
            castShadow: true,
            cascadeCount: 1,
          },
        ],
      },
      undefined,
      false,
    );
    expect(cache.sceneShaderCaps.singleCascade).toBe(true);
    expect(cache.sceneShaderCaps.allowLocalShadows).toBe(false);
    expect(cache.sceneShaderCaps.allowPunctualLights).toBe(false);

    cache.syncSceneCaps(
      {
        camera: baseCamera,
        lights: [
          {
            kind: 'directional',
            direction: [0, -1, 0],
            color: [1, 1, 1],
            intensity: 1,
            castShadow: true,
            cascadeCount: 1,
          },
          {
            kind: 'directional',
            direction: [1, -1, 0],
            color: [1, 0.9, 0.8],
            intensity: 0.5,
            castShadow: true,
            cascadeCount: 1,
          },
        ],
      },
      undefined,
      false,
    );
    expect(cache.sceneShaderCaps.singleCascade).toBe(false);
    expect(cache.sceneShaderCaps.allowLocalShadows).toBe(true);
    expect(cache.sceneShaderCaps.allowPunctualLights).toBe(false);
  });

  it('uses position-only skinning without materializing mat4x4 in skinned shadow & depth prepass VS', () => {
    expect(WGSL_KERNEL_SHADOW_SKINNED).toContain('var sp = vec4<f32>(0.0);');
    expect(WGSL_KERNEL_SHADOW_SKINNED).not.toContain('var skin_mat');
    expect(WGSL_KERNEL_DEPTH_PREPASS_SKINNED).toContain('var sp = vec4<f32>(0.0);');
    expect(WGSL_KERNEL_DEPTH_PREPASS_SKINNED).not.toContain('var skin_mat');
  });

  it('specializes customSurface shaders to strip dead textures, discard, light-tree, point shadows, and support opt-in f16', () => {
    const specialized = buildKernel4BglCustomSurfaceWgsl(
      {
        skinned: false,
        extraVec4Count: 1,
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
    expect(specialized).not.toContain('s_light_tree[');
    expect(specialized).not.toContain('point_shadow_for');
    expect(specialized).not.toContain('sample_point_shadow_pcf');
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

  it('specializes atmosphere sky LUT-only, distant-sky 64-lane compute reduction, fast AP, and variable sky-view steps', () => {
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

    const distantCompute = buildAtmosphereDistantSkyComputeWgsl();
    expect(distantCompute).toContain('@compute @workgroup_size(64, 1, 1)');
    expect(distantCompute).toContain('var<workgroup> distant_partial: array<vec3<f32>, 64>;');
    expect(distantCompute).toContain('workgroupBarrier();');
    expect(distantCompute).toContain('if (i == 0u)');
    expect(distantCompute).toContain(
      'textureStore(t_out, vec2<i32>(0, 0), vec4<f32>(light, 1.0));',
    );
  });

  it('hoists eval_shadow outside non-uniform branches when canEarlyOutShadow is false', () => {
    const hoisted = kernelPbrDirectLighting(false, true, true, {
      canEarlyOutShadow: false,
    });
    expect(hoisted).toContain(
      'let dir_shadow = select(1.0, eval_shadow(in.world_pos, geom_n, cam_dist, in.pos.xy), in.obj_meta.x != 0u);',
    );
    expect(hoisted).toContain('atten = mix(1.0, dir_shadow, dir_sh_int);');
  });

  it('updates KernelSceneObjects draw params in-place with zero per-call TypedArray allocations', () => {
    const objects = new KernelSceneObjects();
    objects.begin();
    const row = objects.update(
      {
        entityId: 1,
        meshKey: 'm',
        materialKey: 'mat',
        worldMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      },
      1 as never,
      1 as never,
      { aabb: [0, 0, 0, 1, 1, 1] },
      0,
      2000,
      0,
      false,
    );
    objects.updateParams(row, [1, 0.5, 0.25, 1], 1, 3, 0, 0.2);
    expect(objects.drawParams).toHaveLength(1);
    const refParams = row.params;
    const refParamsU32 = row.paramsU32;
    objects.drawParams.length = 0;

    // Identical update must not dirty the row or reallocate backing TypedArrays.
    objects.updateParams(row, [1, 0.5, 0.25, 1], 1, 3, 0, 0.2);
    expect(objects.drawParams).toHaveLength(0);
    expect(row.params).toBe(refParams);
    expect(row.paramsU32).toBe(refParamsU32);

    // Changed channel mask dirties the row in-place using the pre-allocated u32 view.
    objects.updateParams(row, [1, 0.5, 0.25, 1], 1, 3, 7, 0.2);
    expect(objects.drawParams).toHaveLength(1);
    expect(row.params).toBe(refParams);
    expect(row.paramsU32).toBe(refParamsU32);
    expect(row.paramsU32[5]).toBe(7);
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

  it('hoists TAA stationary check before 3x3 depth & YCoCg loops while keeping workgroupBarrier uniform', () => {
    const raster = buildTaaResolveWgsl(false, false, false);
    const rasterStationary = raster.indexOf('if (u_taa.params.w > 0.5)');
    const rasterDepthLoop = raster.indexOf('textureLoad(t_depth');
    const rasterColorLoop = raster.indexOf('for (var oy: i32 = -1;');
    expect(rasterStationary).toBeGreaterThan(-1);
    expect(rasterDepthLoop).toBeGreaterThan(rasterStationary);
    expect(rasterColorLoop).toBeGreaterThan(rasterDepthLoop);

    const compute = buildTaaComputeResolveWgsl(false, true);
    expect(compute.trimStart().startsWith('enable f16;')).toBe(true);
    expect(compute).toContain('let is_stationary = u_taa.params.w > 0.5;');
    expect(compute).toContain('if (!is_stationary)');
    const barrierIdx = compute.indexOf('workgroupBarrier();');
    const postBarrierStationaryIdx = compute.indexOf('if (is_stationary)');
    const ldsGatherIdx = compute.indexOf('let closest_depth =');
    const ldsMomentsIdx = compute.indexOf('let m1 =');
    expect(barrierIdx).toBeGreaterThan(-1);
    expect(postBarrierStationaryIdx).toBeGreaterThan(barrierIdx);
    expect(ldsGatherIdx).toBeGreaterThan(postBarrierStationaryIdx);
    expect(ldsMomentsIdx).toBeGreaterThan(ldsGatherIdx);
  });

  it('honors scale on KernelRenderGraphBuilder.importTexture for compiled slots and copyTexture passes', () => {
    const builder = new KernelRenderGraphBuilder<Record<string, never>>();
    const scaledImported = builder
      .importTexture(
        'taa.hist-write',
        { format: 'rgba16float', scale: 0.35 },
        () => 11 as TextureId,
      )
      .unwrap();
    const scaledDst = builder
      .createTexture('downstream-copy', {
        format: 'rgba16float',
        scale: 0.35,
      })
      .unwrap();
    builder.addCopyTexturePass('copy-scaled', {
      source: scaledImported,
      destination: scaledDst,
    });
    const compiled = builder.compile({ surfaceSize: { width: 1280, height: 720 } }).unwrap();
    const expectedW = Math.round(1280 * 0.35);
    const expectedH = Math.round(720 * 0.35);
    const importedMeta = compiled.inspect().resources.find((t) => t.name === 'taa.hist-write');
    expect(importedMeta?.width).toBe(expectedW);
    expect(importedMeta?.height).toBe(expectedH);

    const copyCalls: Array<{ w: number; h: number }> = [];
    const fakeRecorder = {
      acquireTempTexture: () => 22 as never,
      releaseTempTexture: () => {},
      copyTexture: (_s: unknown, _d: unknown, w: number, h: number) => {
        copyCalls.push({ w, h });
      },
    };
    compiled.record(fakeRecorder as never, {});
    expect(copyCalls).toEqual([{ w: expectedW, h: expectedH }]);
  });

  it('supports renderScale in [0.25, 0.5) across TSR and Lumen HWRT while preserving varianceGamma clamp', () => {
    expect(tsrJitterSampleCount(1.0)).toBe(11);
    expect(tsrJitterSampleCount(0.5)).toBe(37);
    expect(tsrJitterSampleCount(0.35)).toBe(67);
    expect(tsrJitterSampleCount(0.25)).toBe(131);
    expect(tsrJitterSampleCount(0.1)).toBe(131);
    expect(tsrJitterSampleCount(1.5)).toBe(11);
    expect(tsrJitterSampleCount(Number.NaN)).toBe(11);

    let nextShaderId = 1;
    let nextTexId = 100;
    let nextBufId = 1;
    let nextSamplerId = 1;
    const shaderLabels = new Map<number, string>();
    const createdTextures: Array<{
      readonly label?: string | undefined;
      readonly width: number;
      readonly height: number;
    }> = [];
    const mockAssets = {
      registerShaderProgram: vi.fn((desc: { readonly label?: string }) => {
        const id = nextShaderId++ as ShaderProgramId;
        if (desc.label !== undefined) shaderLabels.set(id, desc.label);
        return ok(id);
      }),
      destroyShaderProgram: vi.fn(),
      createSampler: vi.fn(() => ok(nextSamplerId++ as SamplerId)),
      destroySampler: vi.fn(),
      createBuffer: vi.fn(() => ok(nextBufId++ as BufferId)),
      destroyBuffer: vi.fn(),
      createTexture: vi.fn(
        (desc: { readonly label?: string; readonly width: number; readonly height: number }) => {
          createdTextures.push({ label: desc.label, width: desc.width, height: desc.height });
          return ok(nextTexId++ as TextureId);
        },
      ),
      destroyTexture: vi.fn(),
    };

    const makeRecorder = () => {
      const uniforms: Float32Array[] = [];
      const dispatches: Array<{
        readonly label: string | undefined;
        readonly x: number;
        readonly y: number;
        readonly z: number;
      }> = [];
      let nextBg = 1;
      const recorder = {
        acquireTempTexture: () => nextTexId++ as never,
        releaseTempTexture: () => {},
        beginComputePass: () => {},
        endComputePass: () => {},
        beginRenderPass: () => {},
        endRenderPass: () => {},
        setViewport: () => {},
        setScissor: () => {},
        drawFullscreen: () => {},
        writeUniform: (bytes: Uint8Array) => {
          const copy = new Uint8Array(bytes);
          uniforms.push(new Float32Array(copy.buffer));
          return { offset: 0, length: bytes.byteLength };
        },
        beginBindingSet: () => {
          const b = {
            bindUniformSlice: () => b,
            bindTexture: () => b,
            bindTextureView: () => b,
            bindSampler: () => b,
            bindBuffer: () => b,
            bindSceneTlas: () => b,
            bindSceneRtInstances: () => b,
            bindSceneRtTriangles: () => b,
            finish: () => nextBg++ as BindingSetId,
          };
          return b;
        },
        dispatch: (
          shader: ShaderProgramId,
          _bg: BindingSetId | 0,
          _uOff: number,
          _uLen: number,
          x: number,
          y: number,
          z: number,
        ) => {
          dispatches.push({ label: shaderLabels.get(shader), x, y, z });
        },
      };
      return { recorder, uniforms, dispatches };
    };

    const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const makeFrame = (renderScale: number) =>
      ({
        width: 1280,
        height: 720,
        renderScale,
        camera: {
          position: [0, 2, 5] as const,
          view: identity,
          proj: identity,
          viewProj: identity,
          unjitteredViewProj: identity,
        },
        lights: [],
        fallbackLightDir: [0, -1, 0] as const,
        fallbackLightColorIntensity: [1, 1, 1, 1] as const,
        fallbackAmbient: [0.1, 0.1, 0.1] as const,
        defaultWhiteTexture: 1 as TextureId,
      }) as never;

    const historyPool = new TemporalHistoryPool(mockAssets as never);
    const tsr = createTsrKernelFeature(mockAssets as never, {
      historyPool,
      renderScale: 0.35,
      varianceGamma: 0.2,
    }).unwrap();
    expect(tsr.getRenderScale()).toBeCloseTo(0.35, 6);
    tsr.setRenderScale(0.25);
    expect(tsr.getRenderScale()).toBeCloseTo(0.25, 6);
    tsr.setRenderScale(0.1);
    expect(tsr.getRenderScale()).toBeCloseTo(0.25, 6);
    tsr.setRenderScale(1.5);
    expect(tsr.getRenderScale()).toBeCloseTo(1.0, 6);
    tsr.setRenderScale(0.35);
    expect(tsr.getRenderScale()).toBeCloseTo(0.35, 6);

    const tsrBuilder = new KernelRenderGraphBuilder();
    const sceneColor = tsrBuilder
      .importTexture('scene-color', { format: 'rgba16float', scale: 0.35 }, () => 10 as TextureId)
      .unwrap();
    const sceneDepth = tsrBuilder
      .importTexture('scene-depth', { format: 'depth32float', scale: 0.35 }, () => 11 as TextureId)
      .unwrap();
    tsr.feature
      .install(tsrBuilder as never, {
        sceneColor,
        sceneDepth,
        outputTarget: sceneColor,
        sceneScale: 0.35,
      })
      .unwrap();
    const tsrCompiled = tsrBuilder.compile({ surfaceSize: { width: 1280, height: 720 } }).unwrap();

    const tsrRec0 = makeRecorder();
    tsrCompiled.record(tsrRec0.recorder as never, makeFrame(0.35));
    expect(tsrRec0.uniforms[0]?.[32]).toBe(448);
    expect(tsrRec0.uniforms[0]?.[33]).toBe(252);
    expect(tsrRec0.uniforms[0]?.[34]).toBe(1280);
    expect(tsrRec0.uniforms[0]?.[35]).toBe(720);
    // varianceGamma clamp stays at 0.5 even when renderScale is lowered to 0.25.
    expect(tsrRec0.uniforms[0]?.[41]).toBe(0.5);
    expect(tsrRec0.dispatches.find((d) => d.label === 'kernel.tsr.dilate')).toEqual({
      label: 'kernel.tsr.dilate',
      x: Math.ceil(448 / 8),
      y: Math.ceil(252 / 8),
      z: 1,
    });
    expect(tsrRec0.dispatches.find((d) => d.label === 'kernel.tsr.response')).toEqual({
      label: 'kernel.tsr.response',
      x: Math.ceil(448 / 8),
      y: Math.ceil(252 / 8),
      z: 1,
    });
    expect(tsrRec0.dispatches.find((d) => d.label === 'kernel.tsr.reconstruct')).toEqual({
      label: 'kernel.tsr.reconstruct',
      x: Math.ceil(1280 / 16),
      y: Math.ceil(720 / 8),
      z: 1,
    });
    expect(
      createdTextures.some(
        (t) =>
          t.label?.includes('kernel.tsr.dilated-history') === true &&
          t.width === 448 &&
          t.height === 252,
      ),
    ).toBe(true);

    const tsrRec1 = makeRecorder();
    tsrCompiled.record(tsrRec1.recorder as never, makeFrame(0.25));
    expect(tsrRec1.uniforms[0]?.[32]).toBe(320);
    expect(tsrRec1.uniforms[0]?.[33]).toBe(180);
    expect(tsrRec1.dispatches.find((d) => d.label === 'kernel.tsr.dilate')).toEqual({
      label: 'kernel.tsr.dilate',
      x: Math.ceil(320 / 8),
      y: Math.ceil(180 / 8),
      z: 1,
    });

    createdTextures.length = 0;
    const lumen = createLumenHwrtKernelFeature(mockAssets as never, {
      historyPool,
      mode: 'screen-probe',
      reflectionsEnabled: true,
    }).unwrap();
    const lumenBuilder = new KernelRenderGraphBuilder();
    const lColor = lumenBuilder
      .importTexture(
        'lumen-scene-color',
        { format: 'rgba16float', scale: 0.35 },
        () => 20 as TextureId,
      )
      .unwrap();
    const lDepth = lumenBuilder
      .importTexture(
        'lumen-scene-depth',
        { format: 'depth32float', scale: 0.35 },
        () => 21 as TextureId,
      )
      .unwrap();
    const lNorm = lumenBuilder
      .importTexture(
        'lumen-gbuf-norm',
        { format: 'rgba16float', scale: 0.35 },
        () => 22 as TextureId,
      )
      .unwrap();
    const lDiff = lumenBuilder
      .importTexture(
        'lumen-gbuf-diff',
        { format: 'rgba8unorm', scale: 0.35 },
        () => 23 as TextureId,
      )
      .unwrap();
    const lMr = lumenBuilder
      .importTexture('lumen-gbuf-mr', { format: 'rgba8unorm', scale: 0.35 }, () => 24 as TextureId)
      .unwrap();
    lumen.feature
      .install(lumenBuilder as never, {
        sceneColor: lColor,
        sceneDepth: lDepth,
        outputTarget: lColor,
        sceneScale: 0.35,
        extras: { gbufNormal: lNorm, gbufDiffuse: lDiff, gbufMetalRough: lMr },
      })
      .unwrap();
    const lumenCompiled = lumenBuilder
      .compile({ surfaceSize: { width: 1280, height: 720 } })
      .unwrap();
    const lumenResources = lumenCompiled.inspect().resources;
    expect(lumenResources.find((r) => r.name === 'lumen-hwrt.output')).toMatchObject({
      width: 448,
      height: 252,
    });
    expect(lumenResources.find((r) => r.name === 'lumen-hwrt.hzb')).toMatchObject({
      width: 224,
      height: 126,
    });
    expect(lumenResources.find((r) => r.name === 'lumen-hwrt.refl-raw')).toMatchObject({
      width: 224,
      height: 126,
    });

    const lumenRec = makeRecorder();
    lumenCompiled.record(lumenRec.recorder as never, makeFrame(0.35));
    expect(
      createdTextures.some(
        (t) =>
          t.label?.includes('lumen-hwrt.gi-history') === true &&
          t.width === 448 &&
          t.height === 252,
      ),
    ).toBe(true);
    expect(
      createdTextures.some(
        (t) =>
          t.label?.includes('lumen-hwrt.refl-history') === true &&
          t.width === 224 &&
          t.height === 126,
      ),
    ).toBe(true);
    expect(lumenRec.dispatches.find((d) => d.label === 'lumen-hwrt.hzb')).toEqual({
      label: 'lumen-hwrt.hzb',
      x: Math.ceil(224 / 8),
      y: Math.ceil(126 / 8),
      z: 1,
    });
    expect(lumenRec.dispatches.find((d) => d.label === 'lumen-hwrt.gi-resolve')).toEqual({
      label: 'lumen-hwrt.gi-resolve',
      x: Math.ceil(448 / 8),
      y: Math.ceil(252 / 8),
      z: 1,
    });

    // Lower bound (< 0.25) clamps to 0.25 in Lumen graph allocation as well.
    const lumenMinBuilder = new KernelRenderGraphBuilder();
    const lmColor = lumenMinBuilder
      .importTexture(
        'lumen-min-color',
        { format: 'rgba16float', scale: 0.25 },
        () => 30 as TextureId,
      )
      .unwrap();
    const lmDepth = lumenMinBuilder
      .importTexture(
        'lumen-min-depth',
        { format: 'depth32float', scale: 0.25 },
        () => 31 as TextureId,
      )
      .unwrap();
    const lmNorm = lumenMinBuilder
      .importTexture(
        'lumen-min-norm',
        { format: 'rgba16float', scale: 0.25 },
        () => 32 as TextureId,
      )
      .unwrap();
    const lmDiff = lumenMinBuilder
      .importTexture('lumen-min-diff', { format: 'rgba8unorm', scale: 0.25 }, () => 33 as TextureId)
      .unwrap();
    const lmMr = lumenMinBuilder
      .importTexture('lumen-min-mr', { format: 'rgba8unorm', scale: 0.25 }, () => 34 as TextureId)
      .unwrap();
    lumen.feature
      .install(lumenMinBuilder as never, {
        sceneColor: lmColor,
        sceneDepth: lmDepth,
        outputTarget: lmColor,
        sceneScale: 0.1,
        extras: { gbufNormal: lmNorm, gbufDiffuse: lmDiff, gbufMetalRough: lmMr },
      })
      .unwrap();
    const lumenMinCompiled = lumenMinBuilder
      .compile({ surfaceSize: { width: 1280, height: 720 } })
      .unwrap();
    expect(
      lumenMinCompiled.inspect().resources.find((r) => r.name === 'lumen-hwrt.output'),
    ).toMatchObject({ width: 320, height: 180 });
    expect(
      lumenMinCompiled.inspect().resources.find((r) => r.name === 'lumen-hwrt.hzb'),
    ).toMatchObject({ width: 160, height: 90 });

    lumen.dispose();
    tsr.dispose();
    historyPool.dispose();
  });

  it('prevents destroyed TSR resurrection bindings, honors full-res graph scale, un-clamps input_to_hist to 4.0, and aligns Lumen half-res dims on odd widths/heights', () => {
    let nextShaderId = 1;
    let nextTexId = 100;
    let nextBufId = 1;
    let nextSamplerId = 1;
    const shaderSources = new Map<string, string>();
    const shaderLabels = new Map<number, string>();
    const createdTextures: Array<{
      readonly id: number;
      readonly label?: string | undefined;
      readonly width: number;
      readonly height: number;
    }> = [];
    const destroyedTextures = new Set<number>();
    const mockAssets = {
      registerShaderProgram: vi.fn((desc: { readonly label?: string; readonly code: string }) => {
        const id = nextShaderId++ as ShaderProgramId;
        if (desc.label !== undefined) {
          shaderLabels.set(id, desc.label);
          shaderSources.set(desc.label, desc.code);
        }
        return ok(id);
      }),
      destroyShaderProgram: vi.fn(),
      createSampler: vi.fn(() => ok(nextSamplerId++ as SamplerId)),
      destroySampler: vi.fn(),
      createBuffer: vi.fn(() => ok(nextBufId++ as BufferId)),
      destroyBuffer: vi.fn(),
      createTexture: vi.fn(
        (desc: { readonly label?: string; readonly width: number; readonly height: number }) => {
          const id = nextTexId++ as TextureId;
          createdTextures.push({ id, label: desc.label, width: desc.width, height: desc.height });
          return ok(id);
        },
      ),
      destroyTexture: vi.fn((id: TextureId) => {
        destroyedTextures.add(id as number);
      }),
    };

    const makeTrackingRecorder = () => {
      const boundTextures: number[] = [];
      const uniforms: Float32Array[] = [];
      const dispatches: Array<{
        readonly label: string | undefined;
        readonly x: number;
        readonly y: number;
        readonly z: number;
      }> = [];
      let nextBg = 1;
      const recorder = {
        acquireTempTexture: () => nextTexId++ as never,
        releaseTempTexture: () => {},
        beginComputePass: () => {},
        endComputePass: () => {},
        beginRenderPass: () => {},
        endRenderPass: () => {},
        setViewport: () => {},
        setScissor: () => {},
        drawFullscreen: () => {},
        writeUniform: (bytes: Uint8Array) => {
          const copy = new Uint8Array(bytes);
          uniforms.push(new Float32Array(copy.buffer));
          return { offset: 0, length: bytes.byteLength };
        },
        beginBindingSet: () => {
          const b = {
            bindUniformSlice: () => b,
            bindTexture: (_slot: number, texId: number) => {
              boundTextures.push(texId);
              return b;
            },
            bindTextureView: () => b,
            bindSampler: () => b,
            bindBuffer: () => b,
            bindSceneTlas: () => b,
            bindSceneRtInstances: () => b,
            bindSceneRtTriangles: () => b,
            finish: () => nextBg++ as BindingSetId,
          };
          return b;
        },
        dispatch: (
          shader: ShaderProgramId,
          _bg: BindingSetId | 0,
          _uOff: number,
          _uLen: number,
          x: number,
          y: number,
          z: number,
        ) => {
          dispatches.push({ label: shaderLabels.get(shader), x, y, z });
        },
      };
      return { recorder, boundTextures, uniforms, dispatches };
    };

    const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const makeFrame = (width: number, height: number, renderScale: number | undefined) =>
      ({
        width,
        height,
        ...(renderScale === undefined ? {} : { renderScale }),
        camera: {
          position: [0, 2, 5] as const,
          view: identity,
          proj: identity,
          viewProj: identity,
          unjitteredViewProj: identity,
        },
        lights: [],
        fallbackLightDir: [0, -1, 0] as const,
        fallbackLightColorIntensity: [1, 1, 1, 1] as const,
        fallbackAmbient: [0.1, 0.1, 0.1] as const,
        defaultWhiteTexture: 1 as TextureId,
      }) as never;

    const historyPool = new TemporalHistoryPool(mockAssets as never);
    const tsr = createTsrKernelFeature(mockAssets as never, {
      historyPool,
      renderScale: 0.35,
      resurrection: true,
      resurrectionInterval: 2,
    }).unwrap();

    // WGSL reconstruct kernel must allow input_to_hist up to 4.0 for 0.25x upscaling.
    const reconWgsl = shaderSources.get('kernel.tsr.reconstruct') ?? '';
    expect(reconWgsl).toContain('clamp(u_tsr.jitter_scale.z, 1.0, 4.0)');

    // 1) Dynamic renderScale 0.35 -> 0.25 must never bind destroyed snapshot textures.
    const buildTsrGraph = (width: number, height: number, sceneScale: number | undefined) => {
      const b = new KernelRenderGraphBuilder();
      const scDesc = sceneScale === undefined ? {} : { scale: sceneScale };
      const c = b
        .importTexture('scene-color', { format: 'rgba16float', ...scDesc }, () => 10 as TextureId)
        .unwrap();
      const d = b
        .importTexture('scene-depth', { format: 'depth32float', ...scDesc }, () => 11 as TextureId)
        .unwrap();
      tsr.feature
        .install(b as never, {
          sceneColor: c,
          sceneDepth: d,
          outputTarget: c,
          ...(sceneScale === undefined ? {} : { sceneScale }),
        })
        .unwrap();
      return b.compile({ surfaceSize: { width, height } }).unwrap();
    };

    const g35 = buildTsrGraph(1280, 720, 0.35);
    const r0 = makeTrackingRecorder();
    g35.record(r0.recorder as never, makeFrame(1280, 720, 0.35));
    expect(r0.boundTextures.some((id) => destroyedTextures.has(id))).toBe(false);
    historyPool.advanceFrame();

    tsr.setRenderScale(0.25);
    expect(historyPool.peek('kernel.tsr.response-history')?.historyValid).toBe(false);
    const g25 = buildTsrGraph(1280, 720, 0.25);
    const r1 = makeTrackingRecorder();
    g25.record(r1.recorder as never, makeFrame(1280, 720, 0.25));
    expect(r1.boundTextures.some((id) => destroyedTextures.has(id))).toBe(false);
    historyPool.advanceFrame();

    // 2) Full-res graph (sceneScale undefined, frame.renderScale undefined) must match 1.0x even
    // when tsr.getRenderScale() is 0.25.
    const g100 = buildTsrGraph(1280, 720, undefined);
    const r2 = makeTrackingRecorder();
    g100.record(r2.recorder as never, makeFrame(1280, 720, undefined));
    expect(r2.boundTextures.some((id) => destroyedTextures.has(id))).toBe(false);
    expect(r2.uniforms[0]?.[32]).toBe(1280);
    expect(r2.uniforms[0]?.[33]).toBe(720);
    expect(r2.dispatches.find((d) => d.label === 'kernel.tsr.dilate')).toEqual({
      label: 'kernel.tsr.dilate',
      x: Math.ceil(1280 / 8),
      y: Math.ceil(720 / 8),
      z: 1,
    });

    // 3) Lumen HWRT half-res transient textures, history textures, and compute dispatches must
    // match bit-for-bit on viewports where round(W*s) is odd (e.g. 1280x720@0.31, 1366x768@0.35).
    const lumen = createLumenHwrtKernelFeature(mockAssets as never, {
      historyPool,
      mode: 'screen-probe',
      reflectionsEnabled: true,
    }).unwrap();
    const oddCases = [
      { width: 1280, height: 720, scale: 0.31, rw: 397, rh: 223, hw: 198, hh: 112 },
      { width: 1366, height: 768, scale: 0.35, rw: 478, rh: 269, hw: 239, hh: 134 },
    ] as const;
    for (const tc of oddCases) {
      createdTextures.length = 0;
      const lb = new KernelRenderGraphBuilder();
      const lColor = lb
        .importTexture('lc', { format: 'rgba16float', scale: tc.scale }, () => 20 as TextureId)
        .unwrap();
      const lDepth = lb
        .importTexture('ld', { format: 'depth32float', scale: tc.scale }, () => 21 as TextureId)
        .unwrap();
      const lNorm = lb
        .importTexture('ln', { format: 'rgba16float', scale: tc.scale }, () => 22 as TextureId)
        .unwrap();
      const lDiff = lb
        .importTexture('ldf', { format: 'rgba8unorm', scale: tc.scale }, () => 23 as TextureId)
        .unwrap();
      const lMr = lb
        .importTexture('lmr', { format: 'rgba8unorm', scale: tc.scale }, () => 24 as TextureId)
        .unwrap();
      lumen.feature
        .install(lb as never, {
          sceneColor: lColor,
          sceneDepth: lDepth,
          outputTarget: lColor,
          sceneScale: tc.scale,
          extras: { gbufNormal: lNorm, gbufDiffuse: lDiff, gbufMetalRough: lMr },
        })
        .unwrap();
      const lc = lb.compile({ surfaceSize: { width: tc.width, height: tc.height } }).unwrap();
      const res = lc.inspect().resources;
      expect(res.find((r) => r.name === 'lumen-hwrt.output')).toMatchObject({
        width: tc.rw,
        height: tc.rh,
      });
      for (const halfName of ['lumen-hwrt.hzb', 'lumen-hwrt.refl-raw', 'lumen-hwrt.refl-filt']) {
        expect(res.find((r) => r.name === halfName)).toMatchObject({
          width: tc.hw,
          height: tc.hh,
        });
      }
      const lr = makeTrackingRecorder();
      lc.record(lr.recorder as never, makeFrame(tc.width, tc.height, tc.scale));
      expect(
        createdTextures.some(
          (t) =>
            t.label?.includes('lumen-hwrt.refl-history') === true &&
            t.width === tc.hw &&
            t.height === tc.hh,
        ),
      ).toBe(true);
      expect(
        createdTextures.some(
          (t) =>
            t.label?.includes('lumen-hwrt.refl-meta-history') === true &&
            t.width === tc.hw &&
            t.height === tc.hh,
        ),
      ).toBe(true);
      for (const passName of [
        'lumen-hwrt.hzb',
        'lumen-hwrt.refl-trace',
        'lumen-hwrt.refl-denoise',
        'lumen-hwrt.refl-spatial',
      ]) {
        expect(lr.dispatches.find((d) => d.label === passName)).toEqual({
          label: passName,
          x: Math.ceil(tc.hw / 8),
          y: Math.ceil(tc.hh / 8),
          z: 1,
        });
      }
    }

    lumen.dispose();
    tsr.dispose();
    historyPool.dispose();
  });
});
