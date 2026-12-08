// Scene-level shader specialization latches and specialized PBR / Bloom / Tonemap program caches.

import type { KernelAssetApi } from '../contract.js';
import type { ShaderProgramId } from '../handles.js';
import { LAYOUT_FAMILY_SCENE_4BGL } from '../pso-key.js';
import { BLOOM_MIP_PAIR_COUNTS } from './bloom-kernels.js';
import {
  buildKernel4BglStandardPbrWgsl,
  buildKernelTonemapShader,
  KERNEL_VERTEX_LAYOUT_SKINNED,
  KERNEL_VERTEX_LAYOUT_STANDARD,
  type KernelSceneShaderCaps,
  type KernelStandardPbrSpec,
  type KernelTonemapShaderSpec,
  kernelBloomBlurComputeShader,
  kernelBloomBlurRasterShader,
  kernelBloomExtractComputeShader,
} from './shaders.js';
import type { KernelShadowFilterSpec } from './shared-shaders.js';
import { canFoldBloomIntoTonemap, type KernelStandardGraphTopology } from './standard-graph.js';
import type {
  KernelStandardCameraInput,
  KernelStandardFrameInput,
  KernelStandardLightInput,
  KernelStandardMaterialInput,
  KernelStandardPipelineFrame,
  KernelStandardRenderObjectInput,
} from './types.js';

export function encodeSceneShaderCapsKey(caps: KernelSceneShaderCaps): string {
  return `${Number(caps.allowClipOrLodFade)}${Number(caps.singleCascade)}${Number(caps.allowPunctualLights)}${Number(caps.allowLocalShadows)}${Number(caps.allowRectLights)}${Number(caps.allowSourceExtents)}${Number(caps.allowContactShadow)}${Number(caps.allowFog)}:${caps.shadowFilterMode}:${Number(caps.shaderFloat16)}`;
}

function shadowFilterCodeToSpec(code: number | undefined): KernelShadowFilterSpec {
  if (code === undefined || !Number.isFinite(code)) return 'pcf3';
  const rounded = Math.max(0, Math.min(15, Math.round(code)));
  if (rounded === 1) return 'pcf1';
  if (rounded === 3) return 'pcf5';
  if (rounded === 6) return 'vogel';
  return 'pcf3';
}

export function lightHasNonZeroColor(l: KernelStandardLightInput): boolean {
  return l.intensity > 0 && (l.color[0] > 0 || l.color[1] > 0 || l.color[2] > 0);
}

function computeStandardPbrSpec(
  input: KernelStandardMaterialInput,
  allowClipOrLodFade: boolean,
): KernelStandardPbrSpec {
  const skinned = input.skinned === true;
  const unlit = input.unlit === true;
  const allowDiscard =
    allowClipOrLodFade ||
    input.alphaMode === 'mask' ||
    (input.alphaCutoff ?? 0) > 0 ||
    input.alphaToCoverage === true ||
    input.alphaHash === true;
  const allowPhysicalExt =
    !unlit &&
    ((input.clearcoat ?? 0) > 0 ||
      (input.sheen ?? 0) > 0 ||
      (input.transmission ?? 0) > 0 ||
      (input.anisotropy ?? 0) > 0);
  const texMask =
    (input.baseColorTextureKey !== undefined ? 1 : 0) |
    (input.normalTextureKey !== undefined ? 2 : 0) |
    (input.metallicRoughnessTextureKey !== undefined ? 4 : 0) |
    (input.occlusionTextureKey !== undefined ? 8 : 0) |
    (input.emissiveTextureKey !== undefined ? 16 : 0);
  return { skinned, unlit, allowDiscard, allowPhysicalExt, texMask };
}

function anyObjectHasLodFade(
  objects: readonly KernelStandardRenderObjectInput[] | undefined,
): boolean {
  if (objects === undefined) return false;
  for (let i = 0; i < objects.length; i++) {
    const lf = objects[i]?.lodFade;
    if (lf !== undefined && lf !== 0) return true;
  }
  return false;
}

interface MutableLightCapAccumulator {
  singleCascade: boolean;
  allowPunctualLights: boolean;
  allowLocalShadows: boolean;
  allowRectLights: boolean;
  allowSourceExtents: boolean;
  allowContactShadow: boolean;
  shadowFilterMode: KernelShadowFilterSpec;
  observedShadowFilter: KernelShadowFilterSpec | undefined;
}

function accumulateDirectionalLightCap(
  light: KernelStandardLightInput,
  acc: MutableLightCapAccumulator,
  dirShadowCount: number,
): number {
  let nextDirShadowCount = dirShadowCount;
  if (light.castShadow === true && lightHasNonZeroColor(light)) {
    nextDirShadowCount++;
    if (
      nextDirShadowCount > 1 ||
      (light.cascadeCount ?? 1) > 1 ||
      (light.shadowCascadeVps?.length ?? 0) > 1
    ) {
      acc.singleCascade = false;
    }
    if (nextDirShadowCount > 1) {
      acc.allowLocalShadows = true;
    }
    const filterSpec = shadowFilterCodeToSpec(light.shadowFilter);
    if (acc.observedShadowFilter === undefined) {
      acc.observedShadowFilter = filterSpec;
      acc.shadowFilterMode = filterSpec;
    } else if (acc.observedShadowFilter !== filterSpec) {
      acc.shadowFilterMode = 'all';
    }
  }
  if ((light.contactShadowLength ?? 0) > 1e-4) acc.allowContactShadow = true;
  return nextDirShadowCount;
}

function accumulatePunctualLightCap(
  light: KernelStandardLightInput,
  acc: MutableLightCapAccumulator,
): void {
  acc.allowPunctualLights = true;
  if (light.castShadow === true && lightHasNonZeroColor(light)) acc.allowLocalShadows = true;
  const ax = light.sourceHalfAxis;
  const hasAxis = ax !== undefined && (ax[0] !== 0 || ax[1] !== 0 || ax[2] !== 0);
  if (hasAxis || (light.sourceRadius ?? 0) > 0) acc.allowSourceExtents = true;
}

function accumulateLightCaps(
  lights: readonly KernelStandardLightInput[] | undefined,
  acc: MutableLightCapAccumulator,
): void {
  if (lights === undefined) return;
  let dirShadowCount = 0;
  for (let i = 0; i < lights.length; i++) {
    const l = lights[i] as KernelStandardLightInput;
    if (l.kind === 'directional') {
      dirShadowCount = accumulateDirectionalLightCap(l, acc, dirShadowCount);
    } else if (l.kind === 'rect') {
      acc.allowRectLights = true;
    } else {
      accumulatePunctualLightCap(l, acc);
    }
  }
}

function tonemapUboHasGrade(ubo: Float32Array): boolean {
  return (
    (ubo[24] ?? 0) !== 0 ||
    (ubo[25] ?? 0) !== 0 ||
    (ubo[26] ?? 0) !== 0 ||
    Math.abs((ubo[11] ?? 1) - 1) > 0.001 ||
    (ubo[15] ?? 0) > 0.001
  );
}

function buildBaseTonemapSpec(
  input: Omit<KernelStandardFrameInput, 'objects'>,
  tonemapUboF32: Float32Array,
  hasColorLut: boolean,
  useF16: boolean,
): KernelTonemapShaderSpec {
  return {
    mode: input.camera.tonemap ?? 'aces',
    hasBarrel: Math.abs(tonemapUboF32[28] ?? 0) >= 1e-6,
    hasVignette: (tonemapUboF32[1] ?? 0) > 0.001,
    hasGrade: tonemapUboHasGrade(tonemapUboF32),
    hasGrain: (tonemapUboF32[19] ?? 0) > 0.0001,
    outputP3: (tonemapUboF32[22] ?? 0) > 0.5,
    withColorLut: hasColorLut,
    foldedBloom: false,
    useF16,
  };
}

export class StandardShaderSpecializationCache {
  private readonly assets: KernelAssetApi;
  private readonly supportsScene4Bgl: boolean;
  private readonly hdrFormat: GPUTextureFormat;
  private readonly outputFormat: GPUTextureFormat;
  private lodFadeUsed = false;
  private observedShadowFilter: KernelShadowFilterSpec | undefined = undefined;
  private caps: KernelSceneShaderCaps;
  private capsKeyStr: string;
  private readonly pbrShaders = new Map<string, ShaderProgramId>();
  private readonly tonemapShaders = new Map<string, ShaderProgramId>();
  private readonly bloomShaders = new Map<string, ShaderProgramId>();

  constructor(
    assets: KernelAssetApi,
    supportsScene4Bgl: boolean,
    hdrFormat: GPUTextureFormat,
    outputFormat: GPUTextureFormat,
    initialShaderF16: boolean,
  ) {
    this.assets = assets;
    this.supportsScene4Bgl = supportsScene4Bgl;
    this.hdrFormat = hdrFormat;
    this.outputFormat = outputFormat;
    this.caps = {
      allowClipOrLodFade: false,
      singleCascade: true,
      allowPunctualLights: false,
      allowLocalShadows: false,
      allowRectLights: false,
      allowSourceExtents: false,
      allowContactShadow: false,
      allowFog: false,
      shadowFilterMode: 'pcf3',
      shaderFloat16: initialShaderF16,
    };
    this.capsKeyStr = encodeSceneShaderCapsKey(this.caps);
  }

  get sceneShaderCaps(): KernelSceneShaderCaps {
    return this.caps;
  }

  markLodFadeUsed(): void {
    this.lodFadeUsed = true;
  }

  setShaderFloat16(enabled: boolean): boolean {
    if (enabled === this.caps.shaderFloat16) return false;
    this.caps = { ...this.caps, shaderFloat16: enabled };
    this.capsKeyStr = encodeSceneShaderCapsKey(this.caps);
    return true;
  }

  computeMaterialSpecKey(input: KernelStandardMaterialInput): string {
    if (input.customShaderKey !== undefined || input.primitiveTopology !== undefined) return '';
    const spec = computeStandardPbrSpec(input, this.caps.allowClipOrLodFade);
    return `${this.capsKeyStr}|${Number(spec.skinned)}${Number(spec.unlit)}${Number(spec.allowDiscard)}${Number(spec.allowPhysicalExt)}:${spec.texMask}`;
  }

  resolveStandardPbrShader(input: KernelStandardMaterialInput): ShaderProgramId | undefined {
    if (!this.supportsScene4Bgl) return undefined;
    const spec = computeStandardPbrSpec(input, this.caps.allowClipOrLodFade);
    const key = `${this.capsKeyStr}|${Number(spec.skinned)}${Number(spec.unlit)}${Number(spec.allowDiscard)}${Number(spec.allowPhysicalExt)}:${spec.texMask}`;
    const existing = this.pbrShaders.get(key);
    if (existing !== undefined) return existing;
    const code = buildKernel4BglStandardPbrWgsl(spec, this.caps);
    const res = this.assets.registerShaderProgram({
      code,
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: LAYOUT_FAMILY_SCENE_4BGL,
      vertexBufferLayouts: spec.skinned
        ? KERNEL_VERTEX_LAYOUT_SKINNED
        : KERNEL_VERTEX_LAYOUT_STANDARD,
      colorFormats: [this.hdrFormat],
      depthFormat: 'depth32float',
      label: `standard.4bgl-pbr.spec.${key}`,
    });
    if (!res.ok) return undefined;
    this.pbrShaders.set(key, res.value);
    return res.value;
  }

  syncSceneCaps(
    input: {
      readonly camera: KernelStandardCameraInput;
      readonly lights?: readonly KernelStandardLightInput[] | undefined;
      readonly fog?: KernelStandardFrameInput['fog'] | undefined;
    },
    objects: readonly KernelStandardRenderObjectInput[] | undefined,
    shaderFloat16: boolean,
  ): boolean {
    if (!this.supportsScene4Bgl) return false;
    if (!this.lodFadeUsed && anyObjectHasLodFade(objects)) {
      this.lodFadeUsed = true;
    }
    const prev = this.caps;
    const acc: MutableLightCapAccumulator = {
      singleCascade: prev.singleCascade,
      allowPunctualLights: prev.allowPunctualLights,
      allowLocalShadows: prev.allowLocalShadows,
      allowRectLights: prev.allowRectLights,
      allowSourceExtents: prev.allowSourceExtents,
      allowContactShadow: prev.allowContactShadow,
      shadowFilterMode: prev.shadowFilterMode,
      observedShadowFilter: this.observedShadowFilter,
    };
    accumulateLightCaps(input.lights, acc);
    this.observedShadowFilter = acc.observedShadowFilter;
    const next: KernelSceneShaderCaps = {
      allowClipOrLodFade:
        prev.allowClipOrLodFade ||
        this.lodFadeUsed ||
        input.camera.clippingPlane !== undefined ||
        input.camera.clippingPlane1 !== undefined,
      singleCascade: acc.singleCascade,
      allowPunctualLights: acc.allowPunctualLights,
      allowLocalShadows: acc.allowLocalShadows,
      allowRectLights: acc.allowRectLights,
      allowSourceExtents: acc.allowSourceExtents,
      allowContactShadow: acc.allowContactShadow,
      allowFog: prev.allowFog || (input.fog !== undefined && input.fog.mode !== 'none'),
      shadowFilterMode: acc.shadowFilterMode,
      shaderFloat16,
    };
    const nextKey = encodeSceneShaderCapsKey(next);
    if (nextKey === this.capsKeyStr) return false;
    this.caps = next;
    this.capsKeyStr = nextKey;
    return true;
  }

  private getOrRegisterBloomExtractCompute(
    useF16: boolean,
    fallback: ShaderProgramId,
  ): ShaderProgramId {
    const key = `extract:cs:${Number(useF16)}`;
    const existing = this.bloomShaders.get(key);
    if (existing !== undefined) return existing;
    const res = this.assets.registerShaderProgram({
      code: kernelBloomExtractComputeShader(useF16),
      computeEntryPoint: 'cs_main',
      layoutFamilyId: 0,
      label: `standard.bloom-extract.cs${useF16 ? '.f16' : ''}`,
    });
    if (!res.ok) return fallback;
    this.bloomShaders.set(key, res.value);
    return res.value;
  }

  private getOrRegisterBloomBlurMip(
    mipIndex: number,
    useCompute: boolean,
    useF16: boolean,
    fallback: ShaderProgramId,
  ): ShaderProgramId {
    const pairCount = BLOOM_MIP_PAIR_COUNTS[mipIndex] ?? 5;
    const key = `blur:${useCompute ? 'cs' : 'rs'}:${pairCount}:${Number(useF16)}`;
    const existing = this.bloomShaders.get(key);
    if (existing !== undefined) return existing;
    const res = useCompute
      ? this.assets.registerShaderProgram({
          code: kernelBloomBlurComputeShader(pairCount, useF16),
          computeEntryPoint: 'cs_main',
          layoutFamilyId: 0,
          label: `standard.bloom-blur.cs.p${pairCount}${useF16 ? '.f16' : ''}`,
        })
      : this.assets.registerShaderProgram({
          code: kernelBloomBlurRasterShader(pairCount, useF16),
          vertexEntryPoint: 'vs_main',
          fragmentEntryPoint: 'fs_main',
          layoutFamilyId: 0,
          colorFormats: [this.hdrFormat],
          label: `standard.bloom-blur.rs.p${pairCount}${useF16 ? '.f16' : ''}`,
        });
    if (!res.ok) return fallback;
    this.bloomShaders.set(key, res.value);
    return res.value;
  }

  private getOrRegisterTonemapShader(
    format: GPUTextureFormat,
    spec: KernelTonemapShaderSpec,
    baseShaders: KernelStandardPipelineFrame['shaders'],
  ): ShaderProgramId {
    const key = `${format}:${spec.mode ?? 'all'}:${Number(spec.hasBarrel === true)}${Number(spec.hasVignette === true)}${Number(spec.hasGrade === true)}${Number(spec.hasGrain === true)}${Number(spec.outputP3 === true)}${Number(spec.withColorLut === true)}${Number(spec.foldedBloom === true)}${Number(spec.useF16 === true)}${Number(spec.linearLdr === true)}`;
    const existing = this.tonemapShaders.get(key);
    if (existing !== undefined) return existing;
    const res = this.assets.registerShaderProgram({
      code: buildKernelTonemapShader(spec),
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: 0,
      colorFormats: [format],
      label: `standard.tonemap.spec.${key}`,
    });
    if (!res.ok) {
      return spec.linearLdr === true
        ? baseShaders.tonemapLinearLdr
        : format === 'rgba8unorm'
          ? baseShaders.tonemapLdr
          : baseShaders.tonemapOutput;
    }
    this.tonemapShaders.set(key, res.value);
    return res.value;
  }

  resolvePostShaders(
    input: Omit<KernelStandardFrameInput, 'objects'>,
    topology: KernelStandardGraphTopology,
    shaders: KernelStandardPipelineFrame['shaders'],
    tonemapUboF32: Float32Array,
    hasLdrIntermediate: boolean,
    forceWitnessRgba8: boolean,
    hasColorLut: boolean,
    useF16: boolean,
  ): KernelStandardPipelineFrame['shaders'] {
    const useComputeBloom = topology.supportsCompute === true && this.hdrFormat === 'rgba16float';
    const foldedBloom = canFoldBloomIntoTonemap(topology, hasLdrIntermediate);
    const tonemapFormat: GPUTextureFormat = forceWitnessRgba8 ? 'rgba8unorm' : this.outputFormat;
    const baseTmSpec = buildBaseTonemapSpec(input, tonemapUboF32, hasColorLut, useF16);
    const tonemapLdr = this.getOrRegisterTonemapShader('rgba8unorm', baseTmSpec, shaders);
    const tonemapOutput =
      !foldedBloom && tonemapFormat === 'rgba8unorm'
        ? tonemapLdr
        : this.getOrRegisterTonemapShader(tonemapFormat, { ...baseTmSpec, foldedBloom }, shaders);
    const tonemapLinearLdr =
      topology.hasLdrReadback === true
        ? this.getOrRegisterTonemapShader(
            this.hdrFormat,
            {
              ...baseTmSpec,
              hasBarrel: false,
              outputP3: false,
              hasGrade: false,
              hasGrain: false,
              foldedBloom: false,
              linearLdr: true,
            },
            shaders,
          )
        : shaders.tonemapLinearLdr;
    if (!topology.bloomEnabled) {
      return { ...shaders, tonemapLdr, tonemapLinearLdr, tonemapOutput };
    }
    const bloomBlurMips = BLOOM_MIP_PAIR_COUNTS.map((_, idx) =>
      this.getOrRegisterBloomBlurMip(idx, useComputeBloom, useF16, shaders.bloomBlurV),
    );
    const bloomExtractCompute = useComputeBloom
      ? this.getOrRegisterBloomExtractCompute(useF16, shaders.bloomExtractH)
      : undefined;
    return {
      ...shaders,
      ...(bloomExtractCompute === undefined ? {} : { bloomExtractCompute }),
      bloomBlurMips,
      tonemapLdr,
      tonemapLinearLdr,
      tonemapOutput,
    };
  }

  clearForRecovery(): void {
    this.pbrShaders.clear();
    this.tonemapShaders.clear();
    this.bloomShaders.clear();
  }

  dispose(): void {
    for (const ps of this.pbrShaders.values()) this.assets.destroyShaderProgram(ps);
    this.pbrShaders.clear();
    for (const ts of this.tonemapShaders.values()) this.assets.destroyShaderProgram(ts);
    this.tonemapShaders.clear();
    for (const bs of this.bloomShaders.values()) this.assets.destroyShaderProgram(bs);
    this.bloomShaders.clear();
  }
}
