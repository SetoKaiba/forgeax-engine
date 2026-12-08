// Declarative Standard 3D PBR RenderPipeline built directly over KernelRenderGraph.
// Composes Shadow/CSM -> Skybox -> Opaque (4-BGL or WebGL2 uniform) -> Transparent ->
// HDR Bloom -> Multi-Curve Output Transform (ACES/AgX/Reinhard/Neutral/None + Vignette) ->
// FXAA -> DebugDraw + UI Overlay -> optional Readback, with all 16 user KernelRenderFeature
// injection stages and ping-pong `targets.currentColor` handoff.

import {
  COLOR_DOMAIN_DISPLAY_ENCODED,
  COLOR_DOMAIN_LINEAR_HDR,
  COLOR_DOMAIN_LINEAR_LDR,
  DRAW_FLAG_INSTANCING,
  DRAW_FLAG_SHADOW_CASTER_ONLY,
  SORT_BACK_TO_FRONT,
  SORT_MATERIAL_PSO,
} from '../command-stream.js';
import { type KernelError, ok, type Result } from '../errors.js';
import { createPipelineTargets } from '../graph/builder.js';
import type {
  KernelGraphFrameResources,
  KernelGraphRasterEncoder,
  KernelGraphRasterPassDesc,
  KernelGraphTextureHandle,
  KernelRenderFeature,
  KernelRenderFeatureStage,
  KernelRenderGraphBuilderLike,
  KernelRenderPipeline,
  MutableKernelPipelineTargets,
} from '../graph/types.js';
import type { BindingSetId, CullId, ShaderProgramId, TextureOrTempId } from '../handles.js';
import {
  PASS_TAG_FORWARD_OPAQUE,
  PASS_TAG_FORWARD_TRANSPARENT,
  PASS_TAG_SHADOW_DEPTH,
} from '../pso-key.js';
import {
  addBarrelDistortionPass,
  addBloomAccumPass,
  addChromaticAberrationPass,
  addHalfSceneDownsamplePass,
  addLensEffectsPass,
  addLensFlarePasses,
  addLinearFxaaPass,
  addOutputEncodingPass,
  addTonemapGlarePass,
  type LensFlareConsumerKind,
  resolveLensFlareConsumer,
} from './lens-post.js';
import { kernelMat4Multiply } from './math.js';
import { addMotionBlurPass } from './motion-blur.js';
import { MAX_SHADOW_SLOTS } from './standard-renderer-resources.js';
import type {
  KernelStandardCustomDraw,
  KernelStandardCustomShadowDraw,
  KernelStandardPipelineFrame,
  KernelUniformFallbackDraw,
} from './types.js';

export interface KernelStandardGraphTopology {
  readonly hdrFormat: GPUTextureFormat;
  readonly outputFormat: GPUTextureFormat;
  readonly headless: boolean;
  readonly hasExternalOutputTarget?: boolean | undefined;
  readonly directTargetOutput?: boolean | undefined;
  readonly outputColorFormats?: readonly GPUTextureFormat[] | undefined;
  readonly hasExternalDepthTarget?: boolean | undefined;
  readonly hasBackgroundTexture?: boolean | undefined;
  readonly hasStencil?: boolean | undefined;
  readonly hasTransmission?: boolean | undefined;
  readonly hasContactShadow?: boolean | undefined;
  readonly hasOpaqueDepthSnapshot?: boolean | undefined;
  readonly hasOpaqueColorSnapshot?: boolean | undefined;
  readonly supportsScene4Bgl: boolean;
  readonly supportsCompute?: boolean | undefined;
  readonly hasShadowLight: boolean;
  readonly shadowAtlasDim: number;
  readonly shadowAtlasHeight?: number | undefined;
  readonly primaryShadowTileDim?: number | undefined;
  readonly hasSkybox: boolean;
  readonly hasTransparent: boolean;
  readonly sampleCount?: 1 | 4 | undefined;
  readonly aoEnabled?: boolean | undefined;
  readonly mrtGBuffer?: boolean | undefined;
  readonly renderScale?: number | undefined;
  readonly bloomEnabled: boolean;
  readonly fxaaEnabled: boolean;
  readonly hasChromaticAberration?: boolean | undefined;
  readonly hasLensEffectsOutput?: boolean | undefined;
  readonly hasBarrelDistortion?: boolean | undefined;
  readonly hasLensFlare?: boolean | undefined;
  readonly lensFlareConsumerKind?: LensFlareConsumerKind | undefined;
  readonly lensFlarePortable?: boolean | undefined;
  readonly hasMotionBlur?: boolean | undefined;
  readonly surfaceWidth?: number | undefined;
  readonly surfaceHeight?: number | undefined;
  readonly hasDebugLines: boolean;
  readonly hasUiOverlay: boolean;
  readonly hasReadback: boolean;
  readonly hasHdrReadback?: boolean | undefined;
  readonly hasLdrReadback?: boolean | undefined;
  readonly snapshotCopyCount?: number | undefined;
  readonly extraReadbackFormats?: readonly GPUTextureFormat[] | undefined;
}

function applyPassViewportScissor(
  pass: KernelGraphRasterEncoder,
  frame: KernelStandardPipelineFrame,
): void {
  const vp = frame.camera.viewport;
  if (vp !== undefined) pass.setViewport(vp[0], vp[1], vp[2], vp[3], 0, 1);
  const sc = frame.camera.scissor;
  if (sc !== undefined) pass.setScissor(sc[0], sc[1], sc[2], sc[3]);
}

function prepareCustomDraws(
  draws: readonly KernelStandardCustomDraw[],
  res: KernelGraphFrameResources,
  outBindings: BindingSetId[],
): void {
  outBindings.length = 0;
  for (let i = 0; i < draws.length; i++) {
    const draw = draws[i] as KernelStandardCustomDraw;
    const b = res.beginBindingSet();
    if (draw.uniformBytes !== undefined && draw.uniformBytes.byteLength > 0) {
      const slice = res.writeUniform(draw.uniformBytes);
      b.bindUniformSlice(draw.uniformSlot ?? 0, slice.offset, slice.length);
    }
    const textures = draw.textures;
    if (textures !== undefined) {
      for (let t = 0; t < textures.length; t++) {
        const tex = textures[t] as NonNullable<KernelStandardCustomDraw['textures']>[number];
        if (tex.cubeView === true) {
          b.bindTextureView(tex.slot, tex.textureId, { dimension: 'cube' });
        } else if (tex.depthAspect === true) {
          b.bindTextureView(tex.slot, tex.textureId, { aspect: 'depth-only' });
        } else {
          b.bindTexture(tex.slot, tex.textureId);
        }
        if (tex.samplerSlot !== undefined && tex.samplerId !== undefined) {
          b.bindSampler(tex.samplerSlot, tex.samplerId);
        }
      }
    }
    outBindings.push(b.finish());
  }
}

const VB_SLOT_BUFFER_FLAG = 0x8000_0000;

function encodeCustomDraws(
  pass: KernelGraphRasterEncoder,
  draws: readonly KernelStandardCustomDraw[],
  bindings: readonly BindingSetId[],
  negativeOnly: boolean,
): void {
  for (let i = 0; i < draws.length; i++) {
    const draw = draws[i] as KernelStandardCustomDraw;
    const isNeg = (draw.renderOrder ?? 0) < 0;
    if (isNeg !== negativeOnly) continue;
    pass.setShaderPipeline(draw.shader, draw.renderStateBits ?? 0, 2, draw.vertexLayoutId ?? 1);
    const bg = bindings[i];
    if (bg !== undefined) pass.setBindGroup(0, bg);
    pass.setVertexBuffer(0, draw.meshId);
    if (draw.instanceBufferId !== undefined) {
      pass.setVertexBuffer((1 | VB_SLOT_BUFFER_FLAG) >>> 0, draw.instanceBufferId);
    }
    const instances = Math.max(1, draw.instanceCount ?? 1);
    const firstInstance = draw.firstInstance ?? 0;
    if (draw.indexCount > 0) {
      pass.setIndexBuffer(draw.meshId, draw.isUint32Index);
      pass.drawIndexed(draw.indexCount, instances, draw.firstIndex, draw.baseVertex, firstInstance);
    } else {
      pass.draw(draw.vertexCount, instances, draw.firstVertex, firstInstance);
    }
  }
}

const FALLBACK_UBO_FLOATS = 44; // 176 bytes = 1 mat4 + 7 vec4

function packFallbackMaterialFlags(draw: KernelUniformFallbackDraw): number {
  let flags = 0;
  if (draw.doubleSided === true) flags |= 1;
  if (draw.masked === true) flags |= 2;
  if (draw.normalTexId !== undefined) flags |= 4;
  if (draw.unlit === true) flags |= 8;
  if (draw.flipYBaseColor === true) flags |= 16;
  if (draw.vertexColors === true) flags |= 32;
  if (draw.fog === false) flags |= 64;
  if (draw.additive === true) flags |= 8192;
  return flags;
}

function packFallbackUvTransform(out: Float32Array, draw: KernelUniformFallbackDraw): void {
  const uv = draw.uvTransform;
  if (uv !== undefined) {
    out[32] = uv[0];
    out[33] = uv[1];
    out[34] = uv[2];
    out[35] = uv[3];
    out[36] = uv[4];
    out[37] = uv[5];
    return;
  }
  out[32] = 1;
  out[33] = 0;
  out[34] = 0;
  out[35] = 1;
  out[36] = 0;
  out[37] = 0;
}

function packUniformDrawScratch(
  out: Float32Array,
  draw: KernelUniformFallbackDraw,
  skinSlot: number,
): void {
  out.set(draw.worldMatrix, 0);
  const tint = draw.tint;
  out[16] = draw.baseColor[0] * (tint !== undefined ? tint[0] : 1);
  out[17] = draw.baseColor[1] * (tint !== undefined ? tint[1] : 1);
  out[18] = draw.baseColor[2] * (tint !== undefined ? tint[2] : 1);
  out[19] = draw.baseColor[3] * (tint !== undefined ? tint[3] : 1);
  out[20] = draw.emissive[0];
  out[21] = draw.emissive[1];
  out[22] = draw.emissive[2];
  out[23] = draw.occlusionStrength ?? 1.0;
  out[24] = draw.roughness;
  out[25] = draw.metallic;
  out[26] = draw.alphaCutoff ?? 0.5;
  out[27] = packFallbackMaterialFlags(draw);
  out[28] = draw.normalScale ?? 1.0;
  out[29] = draw.normalScaleY ?? draw.normalScale ?? 1.0;
  out[30] = draw.envMapIntensity ?? 1.0;
  out[31] = draw.receiveShadow === false ? 0.0 : 1.0;
  packFallbackUvTransform(out, draw);
  out[38] = skinSlot;
  out[39] = draw.skinInLocalSpace === true ? 1 : 0;
  const u32 = new Uint32Array(out.buffer, out.byteOffset + 40 * 4, 4);
  u32[0] = draw.lightingChannels === undefined ? 0xffff_ffff : draw.lightingChannels >>> 0;
  u32[1] = 0;
  u32[2] = 0;
  u32[3] = 0;
}

function fallbackDrawRenderStateBits(draw: KernelUniformFallbackDraw): number {
  const depthWrite = (draw.depthWrite !== undefined ? draw.depthWrite : !draw.transparent) ? 1 : 0;
  const cull =
    draw.cullMode === 'none' || draw.doubleSided === true || draw.masked === true
      ? 0
      : draw.cullMode === 'front'
        ? 2 << 3
        : 1 << 3;
  const blend = draw.additive === true ? 1 << 6 : draw.transparent ? 1 << 5 : 0;
  return depthWrite | cull | blend;
}

function selectFallbackShader(
  frame: KernelStandardPipelineFrame,
  draw: KernelUniformFallbackDraw,
): ShaderProgramId {
  if (draw.primitiveTopology === 'line-list') return frame.shaders.uniformPbrLineList;
  if (draw.primitiveTopology === 'line-strip') return frame.shaders.uniformPbrLineStrip;
  if (draw.primitiveTopology === 'point-list') return frame.shaders.uniformPbrPoints;
  return draw.skinned === true
    ? frame.shaders.uniformPbrOpaqueSkinned
    : frame.shaders.uniformPbrOpaque;
}

const SHADOW_DRAW_UBO_FLOATS = 20;

function prepareCustomShadowDraws(
  frame: KernelStandardPipelineFrame,
  res: KernelGraphFrameResources,
  scratchF32: Float32Array,
  scratchBytes: Uint8Array,
  outBindings: BindingSetId[],
): void {
  outBindings.length = 0;
  const draws = frame.customShadowDraws;
  if (draws.length === 0) return;
  const slotCount = Math.max(1, Math.min(MAX_SHADOW_SLOTS, frame.cascadeCount));
  for (let c = 0; c < slotCount; c++) {
    const vp = frame.cascadeVps[c];
    if (vp === undefined) continue;
    for (let i = 0; i < draws.length; i++) {
      const draw = draws[i] as KernelStandardCustomShadowDraw;
      kernelMat4Multiply(vp, draw.worldMatrix, scratchF32);
      const p = draw.params;
      scratchF32[16] = p !== undefined ? p[0] : 0;
      scratchF32[17] = p !== undefined ? p[1] : 0;
      scratchF32[18] = p !== undefined ? p[2] : 0;
      scratchF32[19] = p !== undefined ? p[3] : 0;
      const slice = res.writeUniform(scratchBytes);
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, slice.offset, slice.length);
      const textures = draw.textures;
      if (textures !== undefined) {
        for (let t = 0; t < textures.length; t++) {
          const tex = textures[t] as NonNullable<
            KernelStandardCustomShadowDraw['textures']
          >[number];
          b.bindTexture(tex.slot, tex.textureId);
          if (tex.samplerSlot !== undefined && tex.samplerId !== undefined) {
            b.bindSampler(tex.samplerSlot, tex.samplerId);
          }
        }
      }
      outBindings.push(b.finish());
    }
  }
}

function encodeCustomShadowDraws(
  pass: KernelGraphRasterEncoder,
  draws: readonly KernelStandardCustomShadowDraw[],
  bindings: readonly BindingSetId[],
  cascadeIndex: number,
): void {
  const count = draws.length;
  if (count === 0) return;
  const base = cascadeIndex * count;
  for (let i = 0; i < count; i++) {
    const draw = draws[i] as KernelStandardCustomShadowDraw;
    pass.setShaderPipeline(draw.shader, 0, 1, 1);
    const bg = bindings[base + i];
    if (bg !== undefined) pass.setBindGroup(0, bg);
    pass.setVertexBuffer(0, draw.meshId);
    if (draw.instanceBufferId !== undefined) {
      pass.setVertexBuffer((1 | VB_SLOT_BUFFER_FLAG) >>> 0, draw.instanceBufferId);
    }
    const instances = Math.max(1, draw.instanceCount ?? 1);
    const firstInstance = draw.firstInstance ?? 0;
    if (draw.indexCount > 0) {
      pass.setIndexBuffer(draw.meshId, draw.isUint32Index);
      pass.drawIndexed(draw.indexCount, instances, draw.firstIndex, draw.baseVertex, firstInstance);
    } else {
      pass.draw(draw.vertexCount, instances, draw.firstVertex, firstInstance);
    }
  }
}

const FALLBACK_DEPTH_UBO_FLOATS = 36;

function prepareFallbackDepthDraws(
  frame: KernelStandardPipelineFrame,
  res: KernelGraphFrameResources,
  vp: Float32Array | undefined,
  shadowCasterOnly: boolean,
  scratchF32: Float32Array,
  scratchBytes: Uint8Array,
  outBindings: BindingSetId[],
): void {
  outBindings.length = 0;
  if (frame.supportsScene4Bgl || vp === undefined) return;
  const skinOffsets = frame.fallbackSkinOffsets;
  for (let di = 0; di < frame.fallbackDraws.length; di++) {
    const draw = frame.fallbackDraws[di] as KernelUniformFallbackDraw;
    if (draw.transparent || (shadowCasterOnly && draw.castShadow === false)) continue;
    scratchF32.set(draw.worldMatrix, 0);
    scratchF32.set(vp, 16);
    scratchF32[32] = draw.skinned === true ? (skinOffsets[di] ?? 0) : 0;
    scratchF32[33] = draw.skinInLocalSpace === true ? 1 : 0;
    scratchF32[34] = 0;
    scratchF32[35] = 0;
    const u = res.writeUniform(scratchBytes);
    const b = res.beginBindingSet().bindUniformSlice(0, u.offset, u.length);
    if (draw.skinned === true && frame.fallbackSkinTexId !== undefined) {
      b.bindDynamicTexture(1, frame.fallbackSkinTexId);
    }
    outBindings.push(b.finish());
  }
}

function encodeFallbackDepthDraws(
  pass: KernelGraphRasterEncoder,
  frame: KernelStandardPipelineFrame,
  bindings: readonly BindingSetId[],
  shadowCasterOnly: boolean,
  staticShader: ShaderProgramId,
  skinnedShader: ShaderProgramId,
): void {
  let activeShader: ShaderProgramId | undefined;
  let activeStateBits = -1;
  let bIdx = 0;
  for (let di = 0; di < frame.fallbackDraws.length; di++) {
    const draw = frame.fallbackDraws[di] as KernelUniformFallbackDraw;
    if (draw.transparent || (shadowCasterOnly && draw.castShadow === false)) continue;
    const shader = draw.skinned === true ? skinnedShader : staticShader;
    const cull =
      draw.cullMode === 'none' || draw.doubleSided === true || draw.masked === true
        ? 0
        : draw.cullMode === 'front'
          ? 2 << 3
          : 1 << 3;
    const stateBits = 1 | cull;
    if (activeShader !== shader || activeStateBits !== stateBits) {
      pass.setShaderPipeline(shader, stateBits, 1, draw.skinned === true ? 2 : 1);
      activeShader = shader;
      activeStateBits = stateBits;
    }
    const bg = bindings[bIdx++];
    if (bg !== undefined) pass.setBindGroup(0, bg);
    pass.setVertexBuffer(0, draw.meshId);
    if (draw.indexCount > 0) {
      pass.setIndexBuffer(draw.meshId, draw.isUint32Index);
      pass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.baseVertex, 0);
    } else {
      pass.draw(draw.vertexCount, 1, draw.firstVertex, 0);
    }
  }
}

function addPrimaryShadowTileExtractPass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  shadowDepth: KernelGraphTextureHandle,
  primaryShadowDepth: KernelGraphTextureHandle,
  tileDim: number,
): Result<void, KernelError> {
  const depthView = builder.view(shadowDepth, { aspect: 'depth-only' });
  const dummyColor = builder.createTexture('standard-primary-shadow-extract-dummy', {
    width: tileDim,
    height: tileDim,
    format: 'r8unorm',
  });
  if (!dummyColor.ok) return dummyColor;
  let bg: BindingSetId | undefined;
  return builder.addRasterPass('standard-primary-shadow-extract', {
    when: (frame) => frame.renderShadowPass && frame.cachedPrimaryShadowTextureId !== undefined,
    reads: [depthView],
    colorAttachments: [
      {
        target: dummyColor.value,
        loadOp: 'clear',
        storeOp: 'discard',
        clearColor: [0, 0, 0, 0],
      },
    ],
    depthAttachment: {
      target: primaryShadowDepth,
      loadOp: 'clear',
      storeOp: 'store',
      clearDepth: 1.0,
    },
    prepare(_frame, res) {
      const b = res.beginBindingSet();
      res.bindTexture(b, 0, depthView);
      bg = b.finish();
    },
    encode(pass, frame) {
      pass.drawFullscreen(frame.shaders.shadowTileExtract, bg as BindingSetId);
    },
  });
}

function addShadowPass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  shadowDepth: KernelGraphTextureHandle,
): Result<void, KernelError> {
  const shadowUboF32 = new Float32Array(SHADOW_DRAW_UBO_FLOATS);
  const shadowUboBytes = new Uint8Array(
    shadowUboF32.buffer,
    shadowUboF32.byteOffset,
    shadowUboF32.byteLength,
  );
  const fbDepthF32 = new Float32Array(FALLBACK_DEPTH_UBO_FLOATS);
  const fbDepthBytes = new Uint8Array(fbDepthF32.buffer);
  const customShadowBgs: BindingSetId[] = [];
  const fbShadowBgs: BindingSetId[] = [];
  return builder.addRasterPass('standard-shadow-depth', {
    when: (frame) => frame.renderShadowPass,
    colorAttachments: [],
    depthAttachment: {
      target: shadowDepth,
      loadOp: 'clear',
      storeOp: 'store',
      clearDepth: 1.0,
    },
    prepare(frame, res) {
      prepareCustomShadowDraws(frame, res, shadowUboF32, shadowUboBytes, customShadowBgs);
      prepareFallbackDepthDraws(
        frame,
        res,
        frame.cascadeVps[0],
        true,
        fbDepthF32,
        fbDepthBytes,
        fbShadowBgs,
      );
    },
    encode(pass, frame, res) {
      if (!frame.supportsScene4Bgl) {
        encodeFallbackDepthDraws(
          pass,
          frame,
          fbShadowBgs,
          true,
          frame.shaders.fallbackShadowDepth,
          frame.shaders.fallbackShadowDepthSkinned,
        );
        return;
      }
      const slotCount = Math.max(1, Math.min(MAX_SHADOW_SLOTS, frame.cascadeCount));
      const cols = Math.max(1, frame.shadowAtlasCols);
      const rows = Math.max(1, frame.shadowAtlasRows);
      const isTiled = cols > 1 || rows > 1;
      const tileDim = frame.shadowTileDim;
      for (let c = 0; c < slotCount; c++) {
        let uOff = frame.viewUniformOffset;
        let uLen = frame.viewUniformLength;
        if (c > 0) {
          const cascadeBytes = frame.cascadeViewUboBytes[c];
          if (cascadeBytes !== undefined) {
            const slice = res.writeUniform(cascadeBytes);
            uOff = slice.offset;
            uLen = slice.length;
          }
        }
        if (isTiled) {
          const tx = (c % cols) * tileDim;
          const ty = Math.floor(c / cols) * tileDim;
          pass.setViewport(tx, ty, tileDim, tileDim, 0, 1);
          pass.setScissor(tx, ty, tileDim, tileDim);
        }
        const cullId = (frame.shadowCullIds[c] ?? c + 1) as CullId;
        pass.drawRenderers({
          cullId,
          passTag: PASS_TAG_SHADOW_DEPTH,
          sortMode: SORT_MATERIAL_PSO,
          drawFlags: DRAW_FLAG_INSTANCING | DRAW_FLAG_SHADOW_CASTER_ONLY,
          queueMin: 0,
          queueMax: 2349,
          viewUniformOffset: uOff,
          viewUniformLength: uLen,
          overrideShader: frame.shaders.shadow,
          passAttachmentId: 1,
        });
        pass.drawRenderers({
          cullId,
          passTag: PASS_TAG_SHADOW_DEPTH,
          sortMode: SORT_MATERIAL_PSO,
          drawFlags: DRAW_FLAG_INSTANCING | DRAW_FLAG_SHADOW_CASTER_ONLY,
          queueMin: 2450,
          queueMax: 2450,
          viewUniformOffset: uOff,
          viewUniformLength: uLen,
          overrideShader: frame.shaders.shadowMasked,
          passAttachmentId: 1,
        });
        pass.drawRenderers({
          cullId,
          passTag: PASS_TAG_SHADOW_DEPTH,
          sortMode: SORT_MATERIAL_PSO,
          drawFlags: DRAW_FLAG_INSTANCING | DRAW_FLAG_SHADOW_CASTER_ONLY,
          queueMin: 3000,
          queueMax: 3899,
          viewUniformOffset: uOff,
          viewUniformLength: uLen,
          overrideShader: frame.shaders.shadowMasked,
          passAttachmentId: 1,
        });
        for (let q = 0; q < frame.customShadowQueues.length; q++) {
          const entry = frame.customShadowQueues[q];
          if (entry === undefined) continue;
          pass.drawRenderers({
            cullId,
            passTag: PASS_TAG_SHADOW_DEPTH,
            sortMode: SORT_MATERIAL_PSO,
            drawFlags: DRAW_FLAG_INSTANCING | DRAW_FLAG_SHADOW_CASTER_ONLY,
            queueMin: entry.queue,
            queueMax: entry.queue,
            viewUniformOffset: uOff,
            viewUniformLength: uLen,
            overrideShader: entry.shaderId,
            passAttachmentId: 1,
          });
        }
        pass.drawRenderers({
          cullId,
          passTag: PASS_TAG_SHADOW_DEPTH,
          sortMode: SORT_MATERIAL_PSO,
          drawFlags: DRAW_FLAG_INSTANCING | DRAW_FLAG_SHADOW_CASTER_ONLY,
          queueMin: 5050,
          queueMax: 5050,
          viewUniformOffset: uOff,
          viewUniformLength: uLen,
          overrideShader: frame.shaders.shadow,
          passAttachmentId: 1,
        });
        if (frame.skinnedObjectCount > 0) {
          pass.drawRenderers({
            cullId,
            passTag: PASS_TAG_SHADOW_DEPTH,
            sortMode: SORT_MATERIAL_PSO,
            drawFlags: DRAW_FLAG_INSTANCING | DRAW_FLAG_SHADOW_CASTER_ONLY,
            queueMin: 2451,
            queueMax: 2469,
            viewUniformOffset: uOff,
            viewUniformLength: uLen,
            overrideShader: frame.shaders.skinnedShadow,
            passAttachmentId: 1,
          });
          pass.drawRenderers({
            cullId,
            passTag: PASS_TAG_SHADOW_DEPTH,
            sortMode: SORT_MATERIAL_PSO,
            drawFlags: DRAW_FLAG_INSTANCING | DRAW_FLAG_SHADOW_CASTER_ONLY,
            queueMin: 2470,
            queueMax: 2470,
            viewUniformOffset: uOff,
            viewUniformLength: uLen,
            overrideShader: frame.shaders.skinnedShadowMasked,
            passAttachmentId: 1,
          });
        }
        encodeCustomShadowDraws(pass, frame.customShadowDraws, customShadowBgs, c);
      }
    },
  });
}

function addSkyboxPass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  hdrColor: KernelGraphTextureHandle,
  directOutput: boolean,
): Result<void, KernelError> {
  let skyBg = 0;
  return builder.addRasterPass('standard-skybox', {
    colorAttachments: [
      {
        target: hdrColor,
        ...(directOutput
          ? {
              arrayLayer: (frame: KernelStandardPipelineFrame) => frame.outputColorLayer,
              mipLevel: (frame: KernelStandardPipelineFrame) => frame.outputColorMipLevel,
            }
          : {}),
        loadOp: 'clear',
        storeOp: 'store',
        clearColor: [0, 0, 0, 1],
      },
    ],
    prepare(frame, res) {
      const slice = res.writeUniform(frame.skyboxUboBytes);
      skyBg = res.beginBindingSet().bindUniformSlice(0, slice.offset, slice.length).finish();
    },
    encode(pass, frame) {
      pass.drawFullscreen(frame.shaders.skybox, skyBg as BindingSetId);
    },
  });
}

function addBackgroundTexturePass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  hdrColor: KernelGraphTextureHandle,
  directOutput: boolean,
): Result<void, KernelError> {
  let bgSet = 0;
  let useCube = false;
  return builder.addRasterPass('standard-bg-texture', {
    when: (frame) =>
      frame.backgroundCubeTextureId !== undefined || frame.backgroundTextureId !== undefined,
    colorAttachments: [
      {
        target: hdrColor,
        ...(directOutput
          ? {
              arrayLayer: (frame: KernelStandardPipelineFrame) => frame.outputColorLayer,
              mipLevel: (frame: KernelStandardPipelineFrame) => frame.outputColorMipLevel,
            }
          : {}),
        loadOp: 'clear',
        storeOp: 'store',
        clearColor: [0, 0, 0, 1],
      },
    ],
    prepare(frame, res) {
      if (frame.backgroundCubeTextureId !== undefined) {
        useCube = true;
        const u = res.writeUniform(frame.backgroundCubeUboBytes);
        bgSet = res
          .beginBindingSet()
          .bindTextureView(0, frame.backgroundCubeTextureId, { dimension: 'cube' })
          .bindSampler(1, frame.postSampler)
          .bindUniformSlice(2, u.offset, u.length)
          .finish();
        return;
      }
      useCube = false;
      if (frame.backgroundTextureId === undefined) {
        bgSet = 0;
        return;
      }
      const u = res.writeUniform(frame.backgroundUboBytes);
      bgSet = res
        .beginBindingSet()
        .bindTexture(0, frame.backgroundTextureId)
        .bindSampler(1, frame.postSampler)
        .bindUniformSlice(2, u.offset, u.length)
        .finish();
    },
    encode(pass, frame) {
      if (bgSet === 0) return;
      applyPassViewportScissor(pass, frame);
      pass.drawFullscreen(
        useCube ? frame.shaders.envBackgroundCube : frame.shaders.envBackground,
        bgSet as BindingSetId,
      );
    },
  });
}

function bindFallbackDrawResources(
  frame: KernelStandardPipelineFrame,
  res: Parameters<
    NonNullable<KernelGraphRasterPassDesc<KernelStandardPipelineFrame>['prepare']>
  >[1],
  draw: KernelUniformFallbackDraw,
  u: { readonly offset: number; readonly length: number },
  sceneSlice: { readonly offset: number; readonly length: number },
  shadowDepth: KernelGraphTextureHandle | undefined,
  contactMask: KernelGraphTextureHandle | undefined,
): BindingSetId {
  const whiteTex = frame.defaultWhiteTexture;
  const builder = res
    .beginBindingSet()
    .bindUniformSlice(0, u.offset, u.length)
    .bindTexture(1, draw.baseColorTexId ?? whiteTex)
    .bindSampler(2, draw.samplerId ?? frame.defaultMaterialSampler)
    .bindUniformSlice(3, sceneSlice.offset, sceneSlice.length)
    .bindTexture(4, draw.normalTexId ?? frame.defaultFlatNormalTexture)
    .bindTexture(5, draw.metallicRoughnessTexId ?? whiteTex)
    .bindTexture(6, draw.emissiveTexId ?? whiteTex)
    .bindTexture(7, draw.occlusionTexId ?? whiteTex);
  if (shadowDepth !== undefined) res.bindTexture(builder, 8, shadowDepth);
  else builder.bindTexture(8, frame.defaultShadowTexture);
  builder.bindSampler(9, frame.defaultShadowSampler);
  if (contactMask !== undefined) res.bindTexture(builder, 10, contactMask);
  else builder.bindTexture(10, whiteTex);
  if (draw.skinned === true && frame.fallbackSkinTexId !== undefined) {
    builder.bindDynamicTexture(11, frame.fallbackSkinTexId);
  }
  return builder.finish();
}

function encodeScene4BglDraws(
  pass: KernelGraphRasterEncoder,
  frame: KernelStandardPipelineFrame,
  transparent: boolean,
  extraBindings: BindingSetId | 0,
  explicitRange: readonly [number, number] | undefined,
): void {
  if (frame.skipScene4BglDraw) return;
  const layerMask = frame.camera.cullMask ?? 0xffff_ffff;
  const overrideField =
    frame.overrideShaderId !== 0 ? { overrideShader: frame.overrideShaderId } : {};
  const customBuckets =
    explicitRange !== undefined
      ? explicitRange[1]
      : transparent &&
          frame.camera.transparentQueueCount !== undefined &&
          frame.camera.transparentQueueCount > 1
        ? frame.camera.transparentQueueCount
        : 0;
  const startBucket = explicitRange !== undefined ? explicitRange[0] : 0;
  if (customBuckets > startBucket) {
    // Matches `kernel-core/src/draw_list.rs::DRAW_FLAG_SORT_BY_QUEUE` (1 << 3):
    // sort primarily by ascending queue bucket, then back-to-front within each bucket,
    // without changing unified `[2501, 5000]` back-to-front sorting across queues.
    const DRAW_FLAG_SORT_BY_QUEUE = 1 << 3;
    pass.drawRenderers({
      cullId: frame.mainCullId,
      passTag: PASS_TAG_FORWARD_TRANSPARENT,
      sortMode: SORT_BACK_TO_FRONT,
      drawFlags: DRAW_FLAG_SORT_BY_QUEUE | DRAW_FLAG_INSTANCING,
      queueMin: 3000 + startBucket,
      queueMax: 3000 + customBuckets - 1,
      layerMask,
      viewUniformOffset: frame.viewUniformOffset,
      viewUniformLength: frame.viewUniformLength,
      extraBindings,
      ...overrideField,
      passAttachmentId: 2,
    });
    if (explicitRange === undefined && frame.customShadowQueues.length > 0) {
      pass.drawRenderers({
        cullId: frame.mainCullId,
        passTag: PASS_TAG_FORWARD_TRANSPARENT,
        sortMode: SORT_BACK_TO_FRONT,
        drawFlags: DRAW_FLAG_INSTANCING,
        queueMin: 3990,
        queueMax: 3999,
        layerMask,
        viewUniformOffset: frame.viewUniformOffset,
        viewUniformLength: frame.viewUniformLength,
        extraBindings,
        ...overrideField,
        passAttachmentId: 2,
      });
    }
    return;
  }
  if (explicitRange !== undefined) return;
  pass.drawRenderers({
    cullId: frame.mainCullId,
    passTag: transparent ? PASS_TAG_FORWARD_TRANSPARENT : PASS_TAG_FORWARD_OPAQUE,
    sortMode: transparent ? SORT_BACK_TO_FRONT : SORT_MATERIAL_PSO,
    drawFlags: DRAW_FLAG_INSTANCING,
    queueMin: transparent ? 2501 : 0,
    queueMax: transparent ? 5000 : 2500,
    layerMask,
    viewUniformOffset: frame.viewUniformOffset,
    viewUniformLength: frame.viewUniformLength,
    extraBindings,
    ...overrideField,
    passAttachmentId: 2,
  });
}

function encodeFallbackDraws(
  pass: KernelGraphRasterEncoder,
  frame: KernelStandardPipelineFrame,
  transparent: boolean,
  fallbackBindings: readonly BindingSetId[],
): void {
  let activeShader: ShaderProgramId | undefined;
  let activeStateBits = -1;
  let bIdx = 0;
  for (const draw of frame.fallbackDraws) {
    if (draw.transparent !== transparent) continue;
    const shader = selectFallbackShader(frame, draw);
    const stateBits = fallbackDrawRenderStateBits(draw);
    if (activeShader !== shader || activeStateBits !== stateBits) {
      pass.setShaderPipeline(shader, stateBits, 2, draw.skinned === true ? 2 : 1);
      activeShader = shader;
      activeStateBits = stateBits;
    }
    const bg = fallbackBindings[bIdx++];
    if (bg !== undefined) pass.setBindGroup(0, bg);
    pass.setVertexBuffer(0, draw.meshId);
    if (draw.indexCount > 0) {
      pass.setIndexBuffer(draw.meshId, draw.isUint32Index);
      pass.drawIndexed(draw.indexCount, 1, draw.firstIndex, draw.baseVertex, 0);
    } else {
      pass.draw(draw.vertexCount, 1, draw.firstVertex, 0);
    }
  }
}

function prepareScene4BglBindings(
  frame: KernelStandardPipelineFrame,
  res: KernelGraphFrameResources,
  transparent: boolean,
  shadowDepth: KernelGraphTextureHandle | undefined,
  backdropTex: KernelGraphTextureHandle | undefined,
  contactMask: KernelGraphTextureHandle | undefined,
): BindingSetId | 0 {
  if (backdropTex !== undefined) {
    const b = res.beginBindingSet();
    if (shadowDepth !== undefined) res.bindTexture(b, 0, shadowDepth);
    if (frame.envCubeTextureId !== undefined) b.bindTexture(1, frame.envCubeTextureId);
    res.bindTexture(b, 2, backdropTex);
    return b.finish();
  }
  if (transparent) return 0;
  if (
    shadowDepth !== undefined ||
    frame.envCubeTextureId !== undefined ||
    contactMask !== undefined
  ) {
    const b = res.beginBindingSet();
    if (shadowDepth !== undefined) res.bindTexture(b, 0, shadowDepth);
    if (frame.envCubeTextureId !== undefined) b.bindTexture(1, frame.envCubeTextureId);
    if (contactMask !== undefined) res.bindTexture(b, 2, contactMask);
    frame.shadowBindSet = b.finish();
  } else {
    frame.shadowBindSet = 0;
  }
  return 0;
}

function sceneDrawCommands(
  transparent: boolean,
  shadowDepth: KernelGraphTextureHandle | undefined,
  backdropTex?: KernelGraphTextureHandle,
  bucketRange?: (frame: KernelStandardPipelineFrame) => readonly [number, number] | undefined,
  contactMask?: KernelGraphTextureHandle,
): Pick<KernelGraphRasterPassDesc<KernelStandardPipelineFrame>, 'prepare' | 'encode'> {
  let fallbackBytes: Uint8Array | undefined;
  let fallbackScratch: Float32Array | undefined;
  const fallbackBindings: BindingSetId[] = [];
  const customBindings: BindingSetId[] = [];
  let passExtraBindSet: BindingSetId | 0 = 0;
  return {
    prepare(frame, res) {
      prepareCustomDraws(
        transparent ? frame.customTransparentDraws : frame.customOpaqueDraws,
        res,
        customBindings,
      );
      if (frame.supportsScene4Bgl) {
        const extra = prepareScene4BglBindings(
          frame,
          res,
          transparent,
          shadowDepth,
          backdropTex,
          contactMask,
        );
        if (backdropTex !== undefined) passExtraBindSet = extra;
        return;
      }
      fallbackBindings.length = 0;
      fallbackScratch ??= new Float32Array(FALLBACK_UBO_FLOATS);
      fallbackBytes ??= new Uint8Array(fallbackScratch.buffer);
      let sceneSlice: { readonly offset: number; readonly length: number } | undefined;
      const skinOffsets = frame.fallbackSkinOffsets;
      for (let di = 0; di < frame.fallbackDraws.length; di++) {
        const draw = frame.fallbackDraws[di] as KernelUniformFallbackDraw;
        if (draw.transparent !== transparent) continue;
        sceneSlice ??= res.writeUniform(frame.fallbackSceneUboBytes);
        const skinSlot = draw.skinned === true ? (skinOffsets[di] ?? 0) : 0;
        packUniformDrawScratch(fallbackScratch, draw, skinSlot);
        const u = res.writeUniform(fallbackBytes);
        fallbackBindings.push(
          bindFallbackDrawResources(
            frame,
            res,
            draw,
            u,
            sceneSlice,
            shadowDepth,
            transparent ? undefined : contactMask,
          ),
        );
      }
    },
    encode(pass, frame) {
      applyPassViewportScissor(pass, frame);
      if (frame.stencilRef !== undefined) {
        pass.setStencilReference(frame.stencilRef);
      }
      const customDraws = transparent ? frame.customTransparentDraws : frame.customOpaqueDraws;
      encodeCustomDraws(pass, customDraws, customBindings, true);
      if (frame.supportsScene4Bgl) {
        const extraBindings = backdropTex !== undefined ? passExtraBindSet : frame.shadowBindSet;
        encodeScene4BglDraws(pass, frame, transparent, extraBindings, bucketRange?.(frame));
      } else {
        encodeFallbackDraws(pass, frame, transparent, fallbackBindings);
      }
      encodeCustomDraws(pass, customDraws, customBindings, false);
    },
  };
}

function addContactShadowPrepasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  contactDepth: KernelGraphTextureHandle,
  contactMask: KernelGraphTextureHandle,
): Result<void, KernelError> {
  const fbDepthF32 = new Float32Array(FALLBACK_DEPTH_UBO_FLOATS);
  const fbDepthBytes = new Uint8Array(fbDepthF32.buffer);
  const fbDepthBgs: BindingSetId[] = [];
  const depthPass = builder.addRasterPass('standard-contact-depth', {
    colorAttachments: [],
    depthAttachment: {
      target: contactDepth,
      loadOp: 'clear',
      storeOp: 'store',
      clearDepth: 1.0,
    },
    prepare(frame, res) {
      prepareFallbackDepthDraws(
        frame,
        res,
        frame.camera.viewProj,
        false,
        fbDepthF32,
        fbDepthBytes,
        fbDepthBgs,
      );
    },
    encode(pass, frame) {
      applyPassViewportScissor(pass, frame);
      if (!frame.supportsScene4Bgl) {
        encodeFallbackDepthDraws(
          pass,
          frame,
          fbDepthBgs,
          false,
          frame.shaders.fallbackDepthPrepass,
          frame.shaders.fallbackDepthPrepassSkinned,
        );
        return;
      }
      if (frame.skipScene4BglDraw) return;
      const mask = frame.camera.cullMask ?? 0xffff_ffff;
      pass.drawRenderers({
        cullId: frame.mainCullId,
        passTag: PASS_TAG_FORWARD_OPAQUE,
        sortMode: SORT_MATERIAL_PSO,
        drawFlags: DRAW_FLAG_INSTANCING,
        queueMin: 0,
        queueMax: 2450,
        layerMask: mask,
        viewUniformOffset: frame.viewUniformOffset,
        viewUniformLength: frame.viewUniformLength,
        overrideShader: frame.shaders.depthPrepass,
        passAttachmentId: 1,
      });
      pass.drawRenderers({
        cullId: frame.mainCullId,
        passTag: PASS_TAG_FORWARD_OPAQUE,
        sortMode: SORT_MATERIAL_PSO,
        drawFlags: DRAW_FLAG_INSTANCING,
        queueMin: 2491,
        queueMax: 2500,
        layerMask: mask,
        viewUniformOffset: frame.viewUniformOffset,
        viewUniformLength: frame.viewUniformLength,
        overrideShader: frame.shaders.depthPrepass,
        passAttachmentId: 1,
      });
      if (frame.skinnedObjectCount > 0) {
        pass.drawRenderers({
          cullId: frame.mainCullId,
          passTag: PASS_TAG_FORWARD_OPAQUE,
          sortMode: SORT_MATERIAL_PSO,
          drawFlags: DRAW_FLAG_INSTANCING,
          queueMin: 2451,
          queueMax: 2490,
          layerMask: mask,
          viewUniformOffset: frame.viewUniformOffset,
          viewUniformLength: frame.viewUniformLength,
          overrideShader: frame.shaders.depthPrepassSkinned,
          passAttachmentId: 1,
        });
      }
    },
  });
  if (!depthPass.ok) return depthPass;

  const depthView = builder.view(contactDepth, { aspect: 'depth-only' });
  let maskBg: BindingSetId = 0 as BindingSetId;
  return builder.addRasterPass('standard-contact-mask', {
    reads: [depthView],
    colorAttachments: [
      { target: contactMask, loadOp: 'clear', storeOp: 'store', clearColor: [1, 1, 1, 1] },
    ],
    prepare(frame, res) {
      const u = res.writeUniform(frame.contactShadowUboBytes);
      const b = res.beginBindingSet().bindUniformSlice(0, u.offset, u.length);
      res.bindTexture(b, 1, depthView);
      maskBg = b.finish();
    },
    encode(pass, frame) {
      pass.drawFullscreen(frame.shaders.contactShadowMask, maskBg);
    },
  });
}

function addOpaqueScenePass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  colorTargets: readonly KernelGraphTextureHandle[],
  resolveTargets: readonly KernelGraphTextureHandle[] | undefined,
  keepMsaaStore: boolean,
  mainDepth: KernelGraphTextureHandle,
  shadowDepth: KernelGraphTextureHandle | undefined,
  hasBackgroundPass: boolean,
  hasImportedColor: boolean,
  hasImportedDepth: boolean,
  isMsaa: boolean,
  hasStencil = false,
  contactMask?: KernelGraphTextureHandle,
  lightFunctionAtlas?: KernelGraphTextureHandle,
): Result<void, KernelError> {
  const directImportedColor = hasImportedColor && !isMsaa;
  const reads: KernelGraphTextureHandle[] = [];
  if (shadowDepth !== undefined) reads.push(shadowDepth);
  if (contactMask !== undefined) reads.push(contactMask);
  if (lightFunctionAtlas !== undefined) reads.push(lightFunctionAtlas);
  return builder.addRasterPass('standard-forward-opaque', {
    reads,
    colorAttachments: colorTargets.map((target, idx) => {
      const resolveTarget = resolveTargets?.[idx];
      return {
        target,
        ...(resolveTarget !== undefined ? { resolveTarget } : {}),
        ...(hasImportedColor
          ? {
              arrayLayer: (frame: KernelStandardPipelineFrame) => frame.outputColorLayer,
              mipLevel: (frame: KernelStandardPipelineFrame) => frame.outputColorMipLevel,
            }
          : {}),
        loadOp:
          hasBackgroundPass && idx === 0
            ? 'load'
            : directImportedColor
              ? (frame) => frame.clearColorOp
              : 'clear',
        storeOp: resolveTarget !== undefined && !keepMsaaStore ? 'discard' : 'store',
        clearColor: (frame) => frame.clearColor,
      };
    }),
    depthAttachment: {
      target: mainDepth,
      loadOp: hasImportedDepth && !isMsaa ? (frame) => frame.clearDepthOp : 'clear',
      storeOp: 'store',
      clearDepth: 1.0,
      ...(hasStencil
        ? { stencilLoadOp: 'clear' as const, stencilStoreOp: 'store' as const, clearStencil: 0 }
        : {}),
    },
    ...sceneDrawCommands(false, shadowDepth, undefined, undefined, contactMask),
  });
}

function addTransparentScenePass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  colorTargets: readonly KernelGraphTextureHandle[],
  resolveTargets: readonly KernelGraphTextureHandle[] | undefined,
  keepMsaaStore: boolean,
  mainDepth: KernelGraphTextureHandle,
  shadowDepth: KernelGraphTextureHandle | undefined,
  hasImportedColor: boolean,
  _isMsaa: boolean,
  hasStencil = false,
  passName = 'standard-forward-transparent',
  backdropTex?: KernelGraphTextureHandle,
  bucketRange?: (frame: KernelStandardPipelineFrame) => readonly [number, number] | undefined,
  when?: (frame: KernelStandardPipelineFrame) => boolean,
  contactMask?: KernelGraphTextureHandle,
  opaqueDepthSnapshot?: KernelGraphTextureHandle,
  opaqueColorSnapshot?: KernelGraphTextureHandle,
): Result<void, KernelError> {
  const reads: KernelGraphTextureHandle[] = [];
  if (shadowDepth !== undefined) reads.push(shadowDepth);
  if (backdropTex !== undefined) reads.push(backdropTex);
  else if (contactMask !== undefined) reads.push(contactMask);
  if (opaqueDepthSnapshot !== undefined) reads.push(opaqueDepthSnapshot);
  if (opaqueColorSnapshot !== undefined) reads.push(opaqueColorSnapshot);
  return builder.addRasterPass(passName, {
    reads,
    ...(when === undefined ? {} : { when }),
    colorAttachments: colorTargets.map((target, idx) => {
      const resolveTarget = resolveTargets?.[idx];
      return {
        target,
        ...(resolveTarget !== undefined ? { resolveTarget } : {}),
        ...(hasImportedColor
          ? {
              arrayLayer: (frame: KernelStandardPipelineFrame) => frame.outputColorLayer,
              mipLevel: (frame: KernelStandardPipelineFrame) => frame.outputColorMipLevel,
            }
          : {}),
        loadOp: 'load',
        storeOp: resolveTarget !== undefined && !keepMsaaStore ? 'discard' : 'store',
      };
    }),
    depthAttachment: {
      target: mainDepth,
      loadOp: 'load',
      storeOp: 'store',
      ...(hasStencil ? { stencilLoadOp: 'load' as const, stencilStoreOp: 'store' as const } : {}),
    },
    ...sceneDrawCommands(true, shadowDepth, backdropTex, bucketRange),
  });
}

function addTransmissionScenePasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  allocated: StandardGraphTargets,
  transpTargets: readonly KernelGraphTextureHandle[],
  transpResolve: readonly KernelGraphTextureHandle[] | undefined,
  isMsaa: boolean,
): Result<void, KernelError> {
  const backdropRes = builder.createTexture('standard-transmission-bg', {
    format: allocated.hdrColor.format,
    colorDomain: COLOR_DOMAIN_LINEAR_HDR,
  });
  if (!backdropRes.ok) return backdropRes;
  const backdropTex = backdropRes.value;
  const hasImportedColor = topology.directTargetOutput === true;
  const hasStencil = topology.hasStencil === true;
  const composedColor = isMsaa ? allocated.hdrColor : allocated.targets.currentColor;

  const pre = addTransparentScenePass(
    builder,
    transpTargets,
    transpResolve,
    true,
    allocated.mainDepth,
    allocated.shadowDepth,
    hasImportedColor,
    isMsaa,
    hasStencil,
    'standard-transparent-pre',
    undefined,
    (frame) => [0, frame.camera.transmissionPreEnd ?? 0],
    (frame) => (frame.camera.transmissionPreEnd ?? 0) > 0,
    undefined,
    allocated.opaqueDepthSnapshot,
    allocated.opaqueColorSnapshot,
  );
  if (!pre.ok) return pre;

  const copy1 = builder.addCopyTexturePass('standard-transmission-copy-1', {
    source: composedColor,
    destination: backdropTex,
  });
  if (!copy1.ok) return copy1;

  const back = addTransparentScenePass(
    builder,
    transpTargets,
    transpResolve,
    true,
    allocated.mainDepth,
    allocated.shadowDepth,
    hasImportedColor,
    isMsaa,
    hasStencil,
    'standard-transmission-back',
    backdropTex,
    (frame) => [frame.camera.transmissionPreEnd ?? 0, frame.camera.transmissionBackEnd ?? 0],
    (frame) => (frame.camera.transmissionBackEnd ?? 0) > (frame.camera.transmissionPreEnd ?? 0),
    undefined,
    allocated.opaqueDepthSnapshot,
    allocated.opaqueColorSnapshot,
  );
  if (!back.ok) return back;

  const copy2 = builder.addCopyTexturePass('standard-transmission-copy-2', {
    source: composedColor,
    destination: backdropTex,
    when: (frame) =>
      (frame.camera.transmissionBackEnd ?? 0) > (frame.camera.transmissionPreEnd ?? 0),
  });
  if (!copy2.ok) return copy2;

  return addTransparentScenePass(
    builder,
    transpTargets,
    transpResolve,
    topology.hasDebugLines,
    allocated.mainDepth,
    allocated.shadowDepth,
    hasImportedColor,
    isMsaa,
    hasStencil,
    'standard-forward-transparent',
    backdropTex,
    (frame) =>
      frame.camera.transparentQueueCount === undefined
        ? undefined
        : [frame.camera.transmissionBackEnd ?? 0, frame.camera.transparentQueueCount],
    undefined,
    undefined,
    allocated.opaqueDepthSnapshot,
    allocated.opaqueColorSnapshot,
  );
}

function addDepthResolvePass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  msaaDepth: KernelGraphTextureHandle,
  externalDepth: KernelGraphTextureHandle,
  passName = 'standard-depth-resolve',
  isMsaa = true,
): Result<void, KernelError> {
  const depthView = builder.view(msaaDepth, { aspect: 'depth-only' });
  const dummyColor = builder.createTexture(`${passName}-dummy`, { format: 'r8unorm' });
  if (!dummyColor.ok) return dummyColor;
  let bg = 0;
  return builder.addRasterPass(passName, {
    reads: [depthView],
    colorAttachments: [
      {
        target: dummyColor.value,
        loadOp: 'clear',
        storeOp: 'discard',
        clearColor: [0, 0, 0, 0],
      },
    ],
    depthAttachment: {
      target: externalDepth,
      loadOp: 'clear',
      storeOp: 'store',
      clearDepth: 1.0,
    },
    prepare(_frame, res) {
      const b = res.beginBindingSet();
      res.bindTexture(b, 0, depthView);
      bg = b.finish();
    },
    encode(pass, frame) {
      pass.drawFullscreen(
        isMsaa ? frame.shaders.depthResolveMsaa : frame.shaders.shadowTileExtract,
        bg as BindingSetId,
      );
    },
  });
}

function addSsaoPass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  targets: MutableKernelPipelineTargets,
  mainDepth: KernelGraphTextureHandle,
  hdrFormat: GPUTextureFormat,
  isMsaaDepth: boolean,
): Result<void, KernelError> {
  const aoOut = builder.createTexture('standard-hdr-ao', {
    format: hdrFormat,
    colorDomain: COLOR_DOMAIN_LINEAR_HDR,
  });
  if (!aoOut.ok) return aoOut;
  const hdrIn = targets.currentColor;
  const depthView = builder.view(mainDepth, { aspect: 'depth-only' });
  let aoBg = 0;
  const r = builder.addRasterPass('standard-ssao', {
    reads: [hdrIn, depthView],
    colorAttachments: [
      { target: aoOut.value, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
    ],
    prepare(frame, res) {
      const u = res.writeUniform(frame.aoUboBytes);
      const b = res.beginBindingSet();
      res.bindTexture(b, 0, hdrIn);
      b.bindSampler(1, frame.postSampler);
      res.bindTexture(b, 2, depthView);
      b.bindUniformSlice(3, u.offset, u.length);
      aoBg = b.finish();
    },
    encode(pass, frame) {
      pass.drawFullscreen(
        isMsaaDepth ? frame.shaders.ssaoMsaa : frame.shaders.ssao,
        aoBg as BindingSetId,
      );
    },
  });
  if (!r.ok) return r;
  targets.setCurrentColor(aoOut.value);
  return ok(undefined);
}

const BLOOM_MIP_SCALES = [0.5, 0.25, 0.125, 0.0625, 0.03125] as const;

export function canFoldBloomIntoTonemap(
  topology: KernelStandardGraphTopology,
  hasLdrIntermediate: boolean,
): boolean {
  return (
    topology.bloomEnabled === true &&
    !hasLdrIntermediate &&
    topology.directTargetOutput !== true &&
    topology.hasLensFlare !== true &&
    topology.hasLensEffectsOutput !== true &&
    topology.hasHdrReadback !== true &&
    topology.hasLdrReadback !== true &&
    (topology.snapshotCopyCount ?? 0) === 0
  );
}

function addBloomBlurStep(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  name: string,
  src: KernelGraphTextureHandle,
  dst: KernelGraphTextureHandle,
  uboIndex: number,
  mipIndex: number,
  scale: number,
  useCompute: boolean,
): Result<void, KernelError> {
  let bg = 0;
  if (useCompute) {
    return builder.addComputePass(name, {
      textureReads: [src],
      textureWrites: [dst],
      prepare(frame, res) {
        const bytes = frame.bloomBlurUboBytes[uboIndex] as Uint8Array;
        const u = res.writeUniform(bytes);
        const b = res.beginBindingSet();
        res.bindTexture(b, 0, src);
        b.bindSampler(1, frame.postSampler).bindUniformSlice(2, u.offset, u.length);
        res.bindTexture(b, 3, dst);
        bg = b.finish();
      },
      encode(pass, frame) {
        const shader = frame.shaders.bloomBlurMips?.[mipIndex] ?? frame.shaders.bloomBlurV;
        const mw = Math.max(1, Math.round(frame.width * scale));
        const mh = Math.max(1, Math.round(frame.height * scale));
        pass.dispatch(shader, bg as BindingSetId, 0, 0, Math.ceil(mw / 8), Math.ceil(mh / 8), 1);
      },
    });
  }
  return builder.addRasterPass(name, {
    reads: [src],
    colorAttachments: [
      { target: dst, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
    ],
    prepare(frame, res) {
      const bytes = frame.bloomBlurUboBytes[uboIndex] as Uint8Array;
      const u = res.writeUniform(bytes);
      const b = res.beginBindingSet();
      res.bindTexture(b, 0, src);
      b.bindSampler(1, frame.postSampler).bindUniformSlice(2, u.offset, u.length);
      bg = b.finish();
    },
    encode(pass, frame) {
      const shader = frame.shaders.bloomBlurMips?.[mipIndex] ?? frame.shaders.bloomBlurV;
      pass.drawFullscreen(shader, bg as BindingSetId);
    },
  });
}

interface BloomPassOutput {
  readonly accumTex?: KernelGraphTextureHandle | undefined;
  readonly foldedMips?: readonly KernelGraphTextureHandle[] | undefined;
}

function addBloomPasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  targets: MutableKernelPipelineTargets,
  hdrFormat: GPUTextureFormat,
  accumulateOnly = false,
  foldIntoTonemap = false,
  useCompute = false,
  surfaceWidth = 1,
  surfaceHeight = 1,
): Result<BloomPassOutput, KernelError> {
  const bright = builder.createTexture('standard-bloom-bright', { format: hdrFormat, scale: 0.5 });
  if (!bright.ok) return bright;

  const hdrIn = targets.currentColor;
  let bgExtract = 0;
  const rBright = useCompute
    ? builder.addComputePass('standard-bloom-extract', {
        textureReads: [hdrIn],
        textureWrites: [bright.value],
        prepare(frame, res) {
          const u = res.writeUniform(frame.bloomUboBytes);
          const b = res.beginBindingSet();
          res.bindTexture(b, 0, hdrIn);
          b.bindSampler(1, frame.postSampler).bindUniformSlice(2, u.offset, u.length);
          res.bindTexture(b, 3, bright.value);
          bgExtract = b.finish();
        },
        encode(pass, frame) {
          const shader = frame.shaders.bloomExtractCompute ?? frame.shaders.bloomExtractH;
          const bw = Math.max(1, Math.round(frame.width * 0.5));
          const bh = Math.max(1, Math.round(frame.height * 0.5));
          pass.dispatch(
            shader,
            bgExtract as BindingSetId,
            0,
            0,
            Math.ceil(bw / 8),
            Math.ceil(bh / 8),
            1,
          );
        },
      })
    : builder.addRasterPass('standard-bloom-extract', {
        reads: [hdrIn],
        colorAttachments: [
          { target: bright.value, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
        ],
        prepare(frame, res) {
          const u = res.writeUniform(frame.bloomUboBytes);
          const b = res.beginBindingSet();
          res.bindTexture(b, 0, hdrIn);
          b.bindSampler(1, frame.postSampler).bindUniformSlice(2, u.offset, u.length);
          bgExtract = b.finish();
        },
        encode(pass, frame) {
          pass.drawFullscreen(frame.shaders.bloomExtractH, bgExtract as BindingSetId);
        },
      });
  if (!rBright.ok) return rBright;

  const mipV: KernelGraphTextureHandle[] = [];
  let prev = bright.value;
  for (let i = 0; i < BLOOM_MIP_SCALES.length; i++) {
    const scale = BLOOM_MIP_SCALES[i] as number;
    const texH = builder.createTexture(`standard-bloom-h${i}`, { format: hdrFormat, scale });
    if (!texH.ok) return texH;
    const texV = builder.createTexture(`standard-bloom-v${i}`, { format: hdrFormat, scale });
    if (!texV.ok) return texV;

    const rH = addBloomBlurStep(
      builder,
      `standard-bloom-blur-h${i}`,
      prev,
      texH.value,
      i * 2,
      i,
      scale,
      useCompute,
    );
    if (!rH.ok) return rH;
    const rV = addBloomBlurStep(
      builder,
      `standard-bloom-blur-v${i}`,
      texH.value,
      texV.value,
      i * 2 + 1,
      i,
      scale,
      useCompute,
    );
    if (!rV.ok) return rV;
    mipV.push(texV.value);
    prev = texV.value;
  }

  if (accumulateOnly) {
    const acc = addBloomAccumPass(builder, mipV, hdrFormat, surfaceWidth, surfaceHeight);
    return acc.ok ? ok({ accumTex: acc.value }) : acc;
  }

  if (foldIntoTonemap) {
    return ok({ foldedMips: mipV });
  }

  let bgComp = 0;
  const comp = builder.addRasterPass('standard-bloom-composite', {
    reads: mipV,
    colorAttachments: [{ target: hdrIn, loadOp: 'load', storeOp: 'store' }],
    prepare(frame, res) {
      const u = res.writeUniform(frame.bloomUboBytes);
      const b = res.beginBindingSet();
      for (let i = 0; i < mipV.length; i++) {
        res.bindTexture(b, i, mipV[i] as KernelGraphTextureHandle);
      }
      b.bindSampler(5, frame.postSampler).bindUniformSlice(6, u.offset, u.length);
      bgComp = b.finish();
    },
    encode(pass, frame) {
      pass.drawFullscreen(frame.shaders.bloomComposite, bgComp as BindingSetId);
    },
  });
  return comp.ok ? ok({}) : comp;
}

function addTonemapPass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  srcHdr: KernelGraphTextureHandle,
  dstLdr: KernelGraphTextureHandle,
  useOutputShader: boolean,
  canLoadOutput = false,
  foldedBloomMips?: readonly KernelGraphTextureHandle[],
): Result<void, KernelError> {
  let bg = 0;
  const reads =
    foldedBloomMips !== undefined && foldedBloomMips.length > 0
      ? [srcHdr, ...foldedBloomMips]
      : [srcHdr];
  return builder.addRasterPass('standard-tonemap', {
    reads,
    colorAttachments: [
      {
        target: dstLdr,
        loadOp: canLoadOutput
          ? (frame) => (frame.camera.scissor !== undefined ? 'load' : 'clear')
          : 'clear',
        storeOp: 'store',
        clearColor: [0, 0, 0, 1],
      },
    ],
    prepare(frame, res) {
      const u = res.writeUniform(frame.tonemapUboBytes);
      const b = res.beginBindingSet();
      res.bindTexture(b, 0, srcHdr);
      b.bindSampler(1, frame.postSampler).bindUniformSlice(2, u.offset, u.length);
      if (frame.colorLutTextureId !== 0) b.bindTexture(5, frame.colorLutTextureId);
      if (foldedBloomMips !== undefined && foldedBloomMips.length >= 5) {
        const ub = res.writeUniform(frame.bloomUboBytes);
        b.bindUniformSlice(6, ub.offset, ub.length);
        for (let i = 0; i < 5; i++) {
          res.bindTexture(b, 7 + i, foldedBloomMips[i] as KernelGraphTextureHandle);
        }
      }
      bg = b.finish();
    },
    encode(pass, frame) {
      if (canLoadOutput && frame.camera.scissor !== undefined) {
        const s = frame.camera.scissor;
        pass.setScissor(s[0], s[1], s[2], s[3]);
      }
      const shader: ShaderProgramId = useOutputShader
        ? frame.shaders.tonemapOutput
        : frame.shaders.tonemapLdr;
      pass.drawFullscreen(shader, bg as BindingSetId);
    },
  });
}

function addTonemapLinearLdrPass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  srcHdr: KernelGraphTextureHandle,
  dstLinearLdr: KernelGraphTextureHandle,
): Result<void, KernelError> {
  let bg = 0;
  return builder.addRasterPass('standard-tonemap-linear-ldr', {
    reads: [srcHdr],
    colorAttachments: [
      { target: dstLinearLdr, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
    ],
    prepare(frame, res) {
      const u = res.writeUniform(frame.tonemapUboBytes);
      const b = res.beginBindingSet();
      res.bindTexture(b, 0, srcHdr);
      b.bindSampler(1, frame.postSampler).bindUniformSlice(2, u.offset, u.length);
      if (frame.colorLutTextureId !== 0) b.bindTexture(5, frame.colorLutTextureId);
      bg = b.finish();
    },
    encode(pass, frame) {
      pass.drawFullscreen(frame.shaders.tonemapLinearLdr, bg as BindingSetId);
    },
  });
}

function addFxaaPass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  srcLdr: KernelGraphTextureHandle,
  dstOutput: KernelGraphTextureHandle,
): Result<void, KernelError> {
  let bg = 0;
  return builder.addRasterPass('standard-fxaa', {
    reads: [srcLdr],
    colorAttachments: [
      { target: dstOutput, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
    ],
    prepare(frame, res) {
      const u = res.writeUniform(frame.fxaaUboBytes);
      const b = res.beginBindingSet();
      res.bindTexture(b, 0, srcLdr);
      b.bindSampler(1, frame.postSampler).bindUniformSlice(2, u.offset, u.length);
      bg = b.finish();
    },
    encode(pass, frame) {
      pass.drawFullscreen(frame.shaders.fxaaOutput, bg as BindingSetId);
    },
  });
}

function addPresentBlitPass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  srcLdr: KernelGraphTextureHandle,
  dstOutput: KernelGraphTextureHandle,
): Result<void, KernelError> {
  let bg = 0;
  return builder.addRasterPass('standard-present-copy', {
    reads: [srcLdr],
    colorAttachments: [
      { target: dstOutput, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
    ],
    prepare(frame, res) {
      const b = res.beginBindingSet();
      res.bindTexture(b, 0, srcLdr);
      b.bindSampler(1, frame.postSampler);
      bg = b.finish();
    },
    encode(pass, frame) {
      pass.drawFullscreen(frame.shaders.presentBlitOutput, bg as BindingSetId);
    },
  });
}

function addDebugAndUiOverlayPasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  hdrTarget: KernelGraphTextureHandle,
  mainDepth: KernelGraphTextureHandle,
  finalTarget: KernelGraphTextureHandle,
): Result<void, KernelError> {
  if (topology.hasDebugLines) {
    const dbgScratch = new Float32Array(20);
    let dbgBg = 0;
    const dbgRes = builder.addRasterPass('standard-debug-lines', {
      colorAttachments: [{ target: hdrTarget, loadOp: 'load', storeOp: 'store' }],
      depthAttachment: { target: mainDepth, loadOp: 'load', storeOp: 'store' },
      prepare(frame, res) {
        dbgScratch.set(frame.camera.viewProj, 0);
        dbgScratch[16] = frame.camera.exposure ?? 1.0;
        const u = res.writeUniform(new Uint8Array(dbgScratch.buffer));
        dbgBg = res.beginBindingSet().bindUniformSlice(0, u.offset, u.length).finish();
      },
      encode(pass, frame) {
        if (frame.debugLineBuffer === undefined || frame.debugLineVertexCount <= 0) return;
        pass.setShaderPipeline(frame.shaders.debugLines, 0, 2, 1);
        pass.setBindGroup(0, dbgBg as BindingSetId);
        pass.setVertexBuffer((0 | VB_SLOT_BUFFER_FLAG) >>> 0, frame.debugLineBuffer);
        pass.draw(frame.debugLineVertexCount, 1, 0, 0);
      },
    });
    if (!dbgRes.ok) return dbgRes;
  }
  if (topology.hasUiOverlay) {
    let uiBg = 0;
    const uiRes = builder.addRasterPass('standard-ui-overlay', {
      colorAttachments: [{ target: finalTarget, loadOp: 'load', storeOp: 'store' }],
      prepare(frame, res) {
        if (!frame.uiOverlayActive || frame.uiOverlayTexId === undefined) {
          uiBg = 0;
          return;
        }
        uiBg = res
          .beginBindingSet()
          .bindDynamicTexture(0, frame.uiOverlayTexId)
          .bindSampler(1, frame.postSampler)
          .finish();
      },
      encode(pass, frame) {
        if (uiBg === 0) return;
        pass.drawFullscreen(frame.shaders.uiOverlayOutput, uiBg as BindingSetId);
      },
    });
    if (!uiRes.ok) return uiRes;
  }
  return ok(undefined);
}

function hasActiveStageFeature(
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
  stages: readonly string[],
): boolean {
  for (const f of features) {
    if (f.enabled !== false && stages.includes(f.stage)) return true;
  }
  return false;
}

interface StandardGBufferTargets {
  readonly normal: KernelGraphTextureHandle;
  readonly diffuse: KernelGraphTextureHandle;
  readonly metalRough: KernelGraphTextureHandle;
  readonly roughness: KernelGraphTextureHandle;
  readonly depth: KernelGraphTextureHandle;
}

interface StandardGraphTargets {
  readonly hdrColor: KernelGraphTextureHandle;
  readonly msaaColor: KernelGraphTextureHandle | undefined;
  readonly sceneColorTargets: readonly KernelGraphTextureHandle[];
  readonly resolveColorTargets: readonly KernelGraphTextureHandle[] | undefined;
  readonly mainDepth: KernelGraphTextureHandle;
  readonly externalDepth: KernelGraphTextureHandle | undefined;
  readonly shadowDepth: KernelGraphTextureHandle | undefined;
  readonly primaryShadowDepth: KernelGraphTextureHandle | undefined;
  readonly opaqueDepthSnapshot: KernelGraphTextureHandle | undefined;
  readonly opaqueColorSnapshot: KernelGraphTextureHandle | undefined;
  readonly contactDepth: KernelGraphTextureHandle | undefined;
  readonly contactMask: KernelGraphTextureHandle | undefined;
  readonly ldrColor: KernelGraphTextureHandle | undefined;
  readonly gbuffer: StandardGBufferTargets | undefined;
  readonly outputTarget: KernelGraphTextureHandle;
  readonly targets: ReturnType<typeof createPipelineTargets>;
}

function runFeatureStages(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
  targets: ReturnType<typeof createPipelineTargets>,
  stages: readonly KernelRenderFeature<KernelStandardPipelineFrame>['stage'][],
): Result<void, KernelError> {
  for (const stage of stages) {
    const res = builder.installFeatures(stage, features, targets);
    if (!res.ok) return res;
  }
  return ok(undefined);
}

function importDirectSceneTargets(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
): Result<readonly KernelGraphTextureHandle[], KernelError> {
  if (!topology.hasExternalOutputTarget && !topology.headless) {
    if (topology.hasReadback) {
      const out = builder.createTexture('standard-output', {
        format: topology.outputFormat,
        colorDomain: COLOR_DOMAIN_DISPLAY_ENCODED,
      });
      if (!out.ok) return out;
      return ok([out.value]);
    }
    const surf = builder.importSurface('standard-swapchain', { format: topology.outputFormat });
    if (!surf.ok) return surf;
    return ok([surf.value]);
  }
  const formats =
    topology.outputColorFormats !== undefined && topology.outputColorFormats.length > 0
      ? topology.outputColorFormats
      : [topology.outputFormat];
  const handles: KernelGraphTextureHandle[] = [];
  for (let i = 0; i < formats.length; i++) {
    const idx = i;
    const fmt = formats[idx] as GPUTextureFormat;
    const imp = builder.importTexture(
      `standard-direct-color-${idx}`,
      { format: fmt },
      (frame) =>
        frame.outputTextureIds[idx] ??
        (idx === 0 ? (frame.outputTextureId ?? (0 as TextureOrTempId)) : (0 as TextureOrTempId)),
    );
    if (!imp.ok) return imp;
    handles.push(imp.value);
  }
  return ok(handles);
}

function clampSceneRenderScale(renderScale: number | undefined): number | undefined {
  if (renderScale === undefined || !Number.isFinite(renderScale) || renderScale >= 0.999) {
    return undefined;
  }
  return Math.max(0.25, Math.min(1, renderScale));
}

function allocateHdrAndOutputTargets(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  sampleCount: 1 | 4,
): Result<
  {
    readonly hdrColor: KernelGraphTextureHandle;
    readonly msaaColor: KernelGraphTextureHandle | undefined;
    readonly sceneColorTargets: readonly KernelGraphTextureHandle[];
    readonly outputTarget: KernelGraphTextureHandle;
  },
  KernelError
> {
  const sceneScale = clampSceneRenderScale(topology.renderScale);
  const scaleDesc = sceneScale === undefined ? {} : { scale: sceneScale };
  const hdrRes = builder.createTexture('standard-hdr-color', {
    format: topology.hdrFormat,
    colorDomain: COLOR_DOMAIN_LINEAR_HDR,
    ...scaleDesc,
  });
  if (!hdrRes.ok) return hdrRes;
  const hdrColor = hdrRes.value;
  let msaaColor: KernelGraphTextureHandle | undefined;
  let sceneColorTargets: readonly KernelGraphTextureHandle[] = [hdrColor];
  if (sampleCount === 4) {
    const msaaRes = builder.createTexture('standard-hdr-msaa', {
      format: topology.hdrFormat,
      sampleCount: 4,
      colorDomain: COLOR_DOMAIN_LINEAR_HDR,
      ...scaleDesc,
    });
    if (!msaaRes.ok) return msaaRes;
    msaaColor = msaaRes.value;
    sceneColorTargets = [msaaColor];
  }
  const outRes = topology.hasExternalOutputTarget
    ? builder.importTexture(
        'standard-external-output',
        { format: topology.outputFormat },
        (frame) => frame.outputTextureId ?? (0 as TextureOrTempId),
      )
    : topology.headless || topology.hasReadback
      ? builder.createTexture('standard-output', {
          format: topology.outputFormat,
          colorDomain: COLOR_DOMAIN_DISPLAY_ENCODED,
        })
      : builder.importSurface('standard-swapchain', { format: topology.outputFormat });
  if (!outRes.ok) return outRes;
  return ok({ hdrColor, msaaColor, sceneColorTargets, outputTarget: outRes.value });
}

function allocateDirectMsaaTargets(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  targetCount: number,
): Result<readonly KernelGraphTextureHandle[], KernelError> {
  const formats =
    topology.outputColorFormats !== undefined && topology.outputColorFormats.length > 0
      ? topology.outputColorFormats
      : [topology.outputFormat];
  const handles: KernelGraphTextureHandle[] = [];
  for (let i = 0; i < targetCount; i++) {
    const fmt = (formats[i] ?? topology.outputFormat) as GPUTextureFormat;
    const msaaRes = builder.createTexture(`standard-direct-msaa-${i}`, {
      format: fmt,
      sampleCount: 4,
    });
    if (!msaaRes.ok) return msaaRes;
    handles.push(msaaRes.value);
  }
  return ok(handles);
}

function allocateStandardDepthTargets(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  sampleCount: 1 | 4,
): Result<
  {
    readonly mainDepth: KernelGraphTextureHandle;
    readonly externalDepth: KernelGraphTextureHandle | undefined;
  },
  KernelError
> {
  const depthFmt: GPUTextureFormat =
    topology.hasStencil === true ? 'depth24plus-stencil8' : 'depth32float';
  const sceneScale =
    topology.directTargetOutput === true ? undefined : clampSceneRenderScale(topology.renderScale);
  const scaleDesc = sceneScale === undefined ? {} : { scale: sceneScale };
  if (sampleCount === 4) {
    const msaaDepth = builder.createTexture('standard-scene-depth', {
      format: depthFmt,
      sampleCount: 4,
      ...scaleDesc,
    });
    if (!msaaDepth.ok) return msaaDepth;
    if (!topology.hasExternalDepthTarget) {
      return ok({ mainDepth: msaaDepth.value, externalDepth: undefined });
    }
    const extDepth = builder.importTexture(
      'standard-external-depth',
      { format: 'depth32float' },
      (frame) => frame.outputDepthTextureId ?? (0 as TextureOrTempId),
    );
    if (!extDepth.ok) return extDepth;
    return ok({ mainDepth: msaaDepth.value, externalDepth: extDepth.value });
  }
  const mainDepth = topology.hasExternalDepthTarget
    ? builder.importTexture(
        'standard-external-depth',
        { format: 'depth32float' },
        (frame) => frame.outputDepthTextureId ?? (0 as TextureOrTempId),
      )
    : builder.createTexture('standard-scene-depth', {
        format: depthFmt,
        sampleCount: 1,
        ...scaleDesc,
      });
  if (!mainDepth.ok) return mainDepth;
  return ok({ mainDepth: mainDepth.value, externalDepth: undefined });
}

function allocateGBufferTargets(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  sceneScale?: number,
): Result<StandardGBufferTargets, KernelError> {
  const scaleDesc = sceneScale !== undefined && sceneScale < 0.999 ? { scale: sceneScale } : {};
  const normal = builder.createTexture('standard-gbuf-normal', {
    format: 'rgba16float',
    ...scaleDesc,
  });
  if (!normal.ok) return normal;
  const diffuse = builder.createTexture('standard-gbuf-diffuse', {
    format: 'rgba8unorm',
    ...scaleDesc,
  });
  if (!diffuse.ok) return diffuse;
  const metalRough = builder.createTexture('standard-gbuf-metalrough', {
    format: 'rgba8unorm',
    ...scaleDesc,
  });
  if (!metalRough.ok) return metalRough;
  const roughness = builder.createTexture('standard-gbuf-roughness', {
    format: 'rgba8unorm',
    ...scaleDesc,
  });
  if (!roughness.ok) return roughness;
  const depth = builder.createTexture('standard-gbuf-depth', {
    format: 'depth32float',
    ...scaleDesc,
  });
  if (!depth.ok) return depth;
  return ok({
    normal: normal.value,
    diffuse: diffuse.value,
    metalRough: metalRough.value,
    roughness: roughness.value,
    depth: depth.value,
  });
}

function addGBufferPass(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  gbuf: StandardGBufferTargets,
): Result<void, KernelError> {
  return builder.addRasterPass('standard-gbuffer', {
    colorAttachments: [
      { target: gbuf.normal, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 0] },
      { target: gbuf.diffuse, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 0] },
      { target: gbuf.metalRough, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 0] },
      { target: gbuf.roughness, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 0] },
    ],
    depthAttachment: {
      target: gbuf.depth,
      loadOp: 'clear',
      storeOp: 'store',
      clearDepth: 1.0,
    },
    encode(pass, frame) {
      if (!frame.supportsScene4Bgl || frame.skipScene4BglDraw) return;
      applyPassViewportScissor(pass, frame);
      const mask = frame.camera.cullMask ?? 0xffff_ffff;
      pass.drawRenderers({
        cullId: frame.mainCullId,
        passTag: PASS_TAG_FORWARD_OPAQUE,
        sortMode: SORT_MATERIAL_PSO,
        drawFlags: DRAW_FLAG_INSTANCING,
        queueMin: 0,
        queueMax: 2450,
        layerMask: mask,
        viewUniformOffset: frame.viewUniformOffset,
        viewUniformLength: frame.viewUniformLength,
        overrideShader: frame.shaders.gbuffer,
        passAttachmentId: 3,
      });
      pass.drawRenderers({
        cullId: frame.mainCullId,
        passTag: PASS_TAG_FORWARD_OPAQUE,
        sortMode: SORT_MATERIAL_PSO,
        drawFlags: DRAW_FLAG_INSTANCING,
        queueMin: 2491,
        queueMax: 2500,
        layerMask: mask,
        viewUniformOffset: frame.viewUniformOffset,
        viewUniformLength: frame.viewUniformLength,
        overrideShader: frame.shaders.gbuffer,
        passAttachmentId: 3,
      });
      if (frame.skinnedObjectCount > 0) {
        pass.drawRenderers({
          cullId: frame.mainCullId,
          passTag: PASS_TAG_FORWARD_OPAQUE,
          sortMode: SORT_MATERIAL_PSO,
          drawFlags: DRAW_FLAG_INSTANCING,
          queueMin: 2451,
          queueMax: 2490,
          layerMask: mask,
          viewUniformOffset: frame.viewUniformOffset,
          viewUniformLength: frame.viewUniformLength,
          overrideShader: frame.shaders.gbufferSkinned,
          passAttachmentId: 3,
        });
      }
    },
  });
}

function importShadowAndDepthTargets(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
): Result<
  {
    readonly shadowDepth: KernelGraphTextureHandle | undefined;
    readonly primaryShadowDepth: KernelGraphTextureHandle | undefined;
    readonly opaqueDepthSnapshot: KernelGraphTextureHandle | undefined;
    readonly opaqueColorSnapshot: KernelGraphTextureHandle | undefined;
  },
  KernelError
> {
  let shadowDepth: KernelGraphTextureHandle | undefined;
  let primaryShadowDepth: KernelGraphTextureHandle | undefined;
  if (topology.hasShadowLight) {
    const sh = builder.importTexture(
      'standard-shadow-depth',
      {
        format: 'depth32float',
        width: topology.shadowAtlasDim,
        height: topology.shadowAtlasHeight ?? topology.shadowAtlasDim,
      },
      (frame) => frame.cachedShadowTextureId ?? (0 as TextureOrTempId),
    );
    if (!sh.ok) return sh;
    shadowDepth = sh.value;
    const pDim = topology.primaryShadowTileDim ?? 0;
    if (pDim > 0) {
      const psh = builder.importTexture(
        'standard-primary-shadow-depth',
        {
          format: 'depth32float',
          width: pDim,
          height: pDim,
        },
        (frame) => frame.cachedPrimaryShadowTextureId ?? (0 as TextureOrTempId),
      );
      if (!psh.ok) return psh;
      primaryShadowDepth = psh.value;
    }
  }
  let opaqueDepthSnapshot: KernelGraphTextureHandle | undefined;
  if (topology.hasOpaqueDepthSnapshot === true) {
    const snap = builder.importTexture(
      'standard-opaque-depth-snapshot',
      { format: 'depth32float' },
      (frame) => frame.cachedOpaqueDepthTextureId ?? (0 as TextureOrTempId),
    );
    if (!snap.ok) return snap;
    opaqueDepthSnapshot = snap.value;
  }
  let opaqueColorSnapshot: KernelGraphTextureHandle | undefined;
  if (topology.hasOpaqueColorSnapshot === true) {
    const snapC = builder.importTexture(
      'standard-opaque-color-snapshot',
      { format: topology.hdrFormat },
      (frame) => frame.cachedOpaqueColorTextureId ?? (0 as TextureOrTempId),
    );
    if (!snapC.ok) return snapC;
    opaqueColorSnapshot = snapC.value;
  }
  return ok({ shadowDepth, primaryShadowDepth, opaqueDepthSnapshot, opaqueColorSnapshot });
}

function allocateOptionalStandardTargets(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
  directOutput: boolean,
): Result<
  {
    readonly shadowDepth: KernelGraphTextureHandle | undefined;
    readonly primaryShadowDepth: KernelGraphTextureHandle | undefined;
    readonly opaqueDepthSnapshot: KernelGraphTextureHandle | undefined;
    readonly opaqueColorSnapshot: KernelGraphTextureHandle | undefined;
    readonly contactDepth: KernelGraphTextureHandle | undefined;
    readonly contactMask: KernelGraphTextureHandle | undefined;
    readonly ldrColor: KernelGraphTextureHandle | undefined;
    readonly gbuffer: StandardGBufferTargets | undefined;
  },
  KernelError
> {
  const depthRes = importShadowAndDepthTargets(builder, topology);
  if (!depthRes.ok) return depthRes;
  const { shadowDepth, primaryShadowDepth, opaqueDepthSnapshot, opaqueColorSnapshot } =
    depthRes.value;

  const sceneScale = directOutput ? undefined : clampSceneRenderScale(topology.renderScale);
  const scaleDesc = sceneScale === undefined ? {} : { scale: sceneScale };
  let contactDepth: KernelGraphTextureHandle | undefined;
  let contactMask: KernelGraphTextureHandle | undefined;
  if (topology.hasContactShadow === true && !directOutput) {
    const cd = builder.createTexture('standard-contact-depth', {
      format: 'depth32float',
      ...scaleDesc,
    });
    if (!cd.ok) return cd;
    const cm = builder.createTexture('standard-contact-mask', {
      format: 'rgba8unorm',
      ...scaleDesc,
    });
    if (!cm.ok) return cm;
    contactDepth = cd.value;
    contactMask = cm.value;
  }

  const needsLdrBuffer =
    !directOutput &&
    (topology.fxaaEnabled || hasActiveStageFeature(features, ['after-tonemap', 'post']));
  let ldrColor: KernelGraphTextureHandle | undefined;
  if (needsLdrBuffer) {
    const ldr = builder.createTexture('standard-ldr-color', {
      format: 'rgba8unorm',
      colorDomain: COLOR_DOMAIN_DISPLAY_ENCODED,
    });
    if (!ldr.ok) return ldr;
    ldrColor = ldr.value;
  }

  let gbuffer: StandardGBufferTargets | undefined;
  if (topology.mrtGBuffer === true && topology.supportsScene4Bgl && !directOutput) {
    const gbRes = allocateGBufferTargets(builder, sceneScale);
    if (!gbRes.ok) return gbRes;
    gbuffer = gbRes.value;
  }
  return ok({
    shadowDepth,
    primaryShadowDepth,
    opaqueDepthSnapshot,
    opaqueColorSnapshot,
    contactDepth,
    contactMask,
    ldrColor,
    gbuffer,
  });
}

function allocateStandardTargets(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
): Result<StandardGraphTargets, KernelError> {
  const directOutput = topology.directTargetOutput === true;
  const sampleCount: 1 | 4 = topology.sampleCount === 4 ? 4 : 1;
  let hdrColor: KernelGraphTextureHandle;
  let msaaColor: KernelGraphTextureHandle | undefined;
  let sceneColorTargets: readonly KernelGraphTextureHandle[];
  let resolveColorTargets: readonly KernelGraphTextureHandle[] | undefined;
  let outputTarget: KernelGraphTextureHandle;

  if (directOutput) {
    const directRes = importDirectSceneTargets(builder, topology);
    if (!directRes.ok) return directRes;
    hdrColor = directRes.value[0] as KernelGraphTextureHandle;
    outputTarget = hdrColor;
    if (sampleCount === 4) {
      const msaaRes = allocateDirectMsaaTargets(builder, topology, directRes.value.length);
      if (!msaaRes.ok) return msaaRes;
      sceneColorTargets = msaaRes.value;
      resolveColorTargets = directRes.value;
      msaaColor = msaaRes.value[0];
    } else {
      sceneColorTargets = directRes.value;
    }
  } else {
    const allocRes = allocateHdrAndOutputTargets(builder, topology, sampleCount);
    if (!allocRes.ok) return allocRes;
    hdrColor = allocRes.value.hdrColor;
    msaaColor = allocRes.value.msaaColor;
    sceneColorTargets = allocRes.value.sceneColorTargets;
    resolveColorTargets = sampleCount === 4 ? [hdrColor] : undefined;
    outputTarget = allocRes.value.outputTarget;
  }

  const depthRes = allocateStandardDepthTargets(builder, topology, sampleCount);
  if (!depthRes.ok) return depthRes;
  const { mainDepth, externalDepth } = depthRes.value;

  const optRes = allocateOptionalStandardTargets(builder, topology, features, directOutput);
  if (!optRes.ok) return optRes;
  const {
    shadowDepth,
    primaryShadowDepth,
    opaqueDepthSnapshot,
    opaqueColorSnapshot,
    contactDepth,
    contactMask,
    ldrColor,
    gbuffer,
  } = optRes.value;

  const resolvedSceneScale = directOutput ? undefined : clampSceneRenderScale(topology.renderScale);
  const targets = createPipelineTargets({
    sceneColor: hdrColor,
    sceneDepth: mainDepth,
    ...(shadowDepth === undefined ? {} : { shadowMap: shadowDepth }),
    ...(ldrColor === undefined ? {} : { ldrColor }),
    ...(resolvedSceneScale === undefined ? {} : { sceneScale: resolvedSceneScale }),
    sampleCount,
    ...(topology.supportsCompute === undefined
      ? {}
      : { supportsCompute: topology.supportsCompute }),
    ...(gbuffer === undefined
      ? {}
      : {
          extras: {
            gbufNormal: gbuffer.normal,
            gbufDiffuse: gbuffer.diffuse,
            gbufMetalRough: gbuffer.metalRough,
            gbufRoughness: gbuffer.roughness,
            gbufDepth: gbuffer.depth,
          },
        }),
    outputTarget,
  });
  return ok({
    hdrColor,
    msaaColor,
    sceneColorTargets,
    resolveColorTargets,
    mainDepth,
    externalDepth,
    shadowDepth,
    primaryShadowDepth,
    opaqueDepthSnapshot,
    opaqueColorSnapshot,
    contactDepth,
    contactMask,
    ldrColor,
    gbuffer,
    outputTarget,
    targets,
  });
}

function buildStandardShadowAndSkyPhase(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
  allocated: StandardGraphTargets,
): Result<void, KernelError> {
  const preShadow = runFeatureStages(builder, features, allocated.targets, ['before-shadow']);
  if (!preShadow.ok) return preShadow;
  if (allocated.shadowDepth !== undefined) {
    const sh = addShadowPass(builder, allocated.shadowDepth);
    if (!sh.ok) return sh;
    const primaryTileDim = topology.primaryShadowTileDim ?? 0;
    if (allocated.primaryShadowDepth !== undefined && primaryTileDim > 0) {
      const ext = addPrimaryShadowTileExtractPass(
        builder,
        allocated.shadowDepth,
        allocated.primaryShadowDepth,
        primaryTileDim,
      );
      if (!ext.ok) return ext;
    }
  }
  const mid = runFeatureStages(builder, features, allocated.targets, [
    'after-shadow',
    'environment',
  ]);
  if (!mid.ok) return mid;
  const skyTarget = allocated.msaaColor ?? allocated.hdrColor;
  const directOutput = topology.directTargetOutput === true;
  if (topology.hasBackgroundTexture) {
    const bg = addBackgroundTexturePass(builder, skyTarget, directOutput);
    if (!bg.ok) return bg;
  } else if (topology.hasSkybox) {
    const sky = addSkyboxPass(builder, skyTarget, directOutput);
    if (!sky.ok) return sky;
  }
  return runFeatureStages(builder, features, allocated.targets, ['before-scene', 'before-opaque']);
}

function addGeometryPostSubpasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  allocated: StandardGraphTargets,
  isMsaa: boolean,
): Result<void, KernelError> {
  if (topology.hasDebugLines) {
    const dbg = addDebugAndUiOverlayPasses(
      builder,
      { ...topology, hasUiOverlay: false },
      isMsaa ? allocated.hdrColor : allocated.targets.currentColor,
      allocated.mainDepth,
      allocated.outputTarget,
    );
    if (!dbg.ok) return dbg;
  }
  if (isMsaa && allocated.externalDepth !== undefined) {
    const resolveDepth = addDepthResolvePass(builder, allocated.mainDepth, allocated.externalDepth);
    if (!resolveDepth.ok) return resolveDepth;
  }
  if (topology.aoEnabled === true && topology.directTargetOutput !== true) {
    return addSsaoPass(builder, allocated.targets, allocated.mainDepth, topology.hdrFormat, isMsaa);
  }
  return ok(undefined);
}

function addOptionalContactShadowPrepasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  allocated: StandardGraphTargets,
): Result<void, KernelError> {
  if (allocated.contactDepth === undefined || allocated.contactMask === undefined) {
    return ok(undefined);
  }
  return addContactShadowPrepasses(builder, allocated.contactDepth, allocated.contactMask);
}

function addOptionalOpaqueSnapshots(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  allocated: StandardGraphTargets,
  isMsaa: boolean,
): Result<void, KernelError> {
  if (allocated.opaqueDepthSnapshot !== undefined) {
    const snapRes = addDepthResolvePass(
      builder,
      allocated.mainDepth,
      allocated.opaqueDepthSnapshot,
      'standard-opaque-depth-snapshot',
      isMsaa,
    );
    if (!snapRes.ok) return snapRes;
  }
  if (allocated.opaqueColorSnapshot !== undefined) {
    const copyCol = builder.addCopyTexturePass('standard-opaque-color-snapshot', {
      source: isMsaa ? allocated.hdrColor : allocated.targets.currentColor,
      destination: allocated.opaqueColorSnapshot,
    });
    if (!copyCol.ok) return copyCol;
  }
  return ok(undefined);
}

function shouldResolveOpaqueColorForMsaa(
  topology: KernelStandardGraphTopology,
  isMsaa: boolean,
): boolean {
  return (
    isMsaa &&
    (!topology.hasTransparent ||
      topology.hasTransmission === true ||
      topology.hasOpaqueColorSnapshot === true)
  );
}

function buildStandardGeometryPhase(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
  allocated: StandardGraphTargets,
): Result<void, KernelError> {
  const csRes = addOptionalContactShadowPrepasses(builder, allocated);
  if (!csRes.ok) return csRes;
  const isMsaa = allocated.msaaColor !== undefined;
  const opaqueResolve = shouldResolveOpaqueColorForMsaa(topology, isMsaa)
    ? allocated.resolveColorTargets
    : undefined;
  const opaque = addOpaqueScenePass(
    builder,
    allocated.sceneColorTargets,
    opaqueResolve,
    topology.hasTransparent || topology.hasDebugLines,
    allocated.mainDepth,
    allocated.shadowDepth,
    topology.hasSkybox || topology.hasBackgroundTexture === true,
    topology.directTargetOutput === true,
    topology.hasExternalDepthTarget === true,
    isMsaa,
    topology.hasStencil === true,
    allocated.contactMask,
    allocated.targets.extras['light-function-atlas'],
  );
  if (!opaque.ok) return opaque;

  if (allocated.gbuffer !== undefined) {
    const gbufRes = addGBufferPass(builder, allocated.gbuffer);
    if (!gbufRes.ok) return gbufRes;
  }

  const mid = runFeatureStages(builder, features, allocated.targets, [
    'after-depth',
    'after-opaque',
    'before-medium',
    'before-transparent',
  ]);
  if (!mid.ok) return mid;

  const snapRes = addOptionalOpaqueSnapshots(builder, allocated, isMsaa);
  if (!snapRes.ok) return snapRes;

  if (topology.hasTransparent) {
    const transpTargets =
      allocated.sceneColorTargets.length > 1 || isMsaa
        ? allocated.sceneColorTargets
        : [allocated.targets.currentColor];
    const transpResolve = isMsaa ? allocated.resolveColorTargets : undefined;
    const transp =
      topology.hasTransmission === true && topology.supportsScene4Bgl
        ? addTransmissionScenePasses(
            builder,
            topology,
            allocated,
            transpTargets,
            transpResolve,
            isMsaa,
          )
        : addTransparentScenePass(
            builder,
            transpTargets,
            transpResolve,
            topology.hasDebugLines,
            allocated.mainDepth,
            allocated.shadowDepth,
            topology.directTargetOutput === true,
            isMsaa,
            topology.hasStencil === true,
            undefined,
            undefined,
            undefined,
            undefined,
            allocated.contactMask,
            allocated.opaqueDepthSnapshot,
            allocated.opaqueColorSnapshot,
          );
    if (!transp.ok) return transp;
  }

  const postSub = addGeometryPostSubpasses(builder, topology, allocated, isMsaa);
  if (!postSub.ok) return postSub;

  return runFeatureStages(builder, features, allocated.targets, [
    'after-transparent',
    'scene',
    'before-post',
  ]);
}

function addStandardPresentFinalizePasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
  allocated: StandardGraphTargets,
): Result<void, KernelError> {
  if (!topology.hasExternalOutputTarget) {
    if (topology.hasUiOverlay) {
      const ui = addDebugAndUiOverlayPasses(
        builder,
        { ...topology, hasDebugLines: false },
        allocated.hdrColor,
        allocated.mainDepth,
        allocated.outputTarget,
      );
      if (!ui.ok) return ui;
    }

    const prePresent = runFeatureStages(builder, features, allocated.targets, ['before-present']);
    if (!prePresent.ok) return prePresent;
  }

  if (topology.hasReadback) {
    return builder.addReadbackPass('standard-readback', {
      source: allocated.outputTarget,
      ticketId: (frame) => frame.readbackTicketId ?? 0,
      mipLevel: (frame) => frame.outputColorMipLevel,
      arrayLayer: (frame) => frame.outputColorLayer,
    });
  }
  return ok(undefined);
}

function addDirectReadbackPasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  outputTarget: KernelGraphTextureHandle,
): Result<void, KernelError> {
  if (topology.hasHdrReadback === true) {
    const hdrRb = builder.addReadbackPass('standard-hdr-readback', {
      source: outputTarget,
      ticketId: (frame) => frame.hdrReadbackTicketId ?? 0,
    });
    if (!hdrRb.ok) return hdrRb;
  }
  if (topology.hasLdrReadback === true) {
    const ldrRb = builder.addReadbackPass('standard-ldr-readback', {
      source: outputTarget,
      ticketId: (frame) => frame.ldrReadbackTicketId ?? 0,
    });
    if (!ldrRb.ok) return ldrRb;
  }
  if (topology.hasReadback) {
    return builder.addReadbackPass('standard-readback', {
      source: outputTarget,
      ticketId: (frame) => frame.readbackTicketId ?? 0,
      mipLevel: (frame) => frame.outputColorMipLevel,
      arrayLayer: (frame) => frame.outputColorLayer,
    });
  }
  return ok(undefined);
}

function addSnapshotCopyPasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  preTonemapHdr: KernelGraphTextureHandle,
): Result<void, KernelError> {
  const count = topology.snapshotCopyCount ?? 0;
  for (let i = 0; i < count; i++) {
    const idx = i;
    const dst = builder.importTexture(
      `standard-snapshot-dst-${idx}`,
      { format: topology.hdrFormat },
      (frame) => (frame.snapshotCopies?.[idx]?.dstTextureId ?? 0) as TextureOrTempId,
    );
    if (!dst.ok) return dst;
    const cp = builder.addCopyTexturePass(`standard-snapshot-copy-${idx}`, {
      source: preTonemapHdr,
      destination: dst.value,
      width: (frame) => frame.snapshotCopies?.[idx]?.width ?? 1,
      height: (frame) => frame.snapshotCopies?.[idx]?.height ?? 1,
    });
    if (!cp.ok) return cp;
  }
  return ok(undefined);
}

function addExtraReadbackPasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
): Result<void, KernelError> {
  const formats = topology.extraReadbackFormats;
  if (formats === undefined || formats.length === 0) return ok(undefined);
  for (let i = 0; i < formats.length; i++) {
    const idx = i;
    const src = builder.importTexture(
      `standard-extra-readback-src-${idx}`,
      { format: formats[idx] ?? 'rgba8unorm' },
      (frame) => (frame.extraReadbacks?.[idx]?.textureId ?? 0) as TextureOrTempId,
    );
    if (!src.ok) return src;
    const rb = builder.addReadbackPass(`standard-extra-readback-${idx}`, {
      source: src.value,
      ticketId: (frame) => frame.extraReadbacks?.[idx]?.ticketId ?? 0,
      mipLevel: (frame) => frame.extraReadbacks?.[idx]?.mipLevel ?? 0,
      arrayLayer: (frame) => frame.extraReadbacks?.[idx]?.arrayLayer ?? 0,
    });
    if (!rb.ok) return rb;
  }
  return ok(undefined);
}

function addLinearDomainReadbackPasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  preTonemapHdr: KernelGraphTextureHandle,
): Result<void, KernelError> {
  const snaps = addSnapshotCopyPasses(builder, topology, preTonemapHdr);
  if (!snaps.ok) return snaps;
  if (topology.hasHdrReadback === true) {
    const hdrRb = builder.addReadbackPass('standard-hdr-readback', {
      source: preTonemapHdr,
      ticketId: (frame) => frame.hdrReadbackTicketId ?? 0,
    });
    if (!hdrRb.ok) return hdrRb;
  }
  if (topology.hasLdrReadback === true) {
    const linearLdrRes = builder.createTexture('standard-linear-ldr', {
      format: topology.hdrFormat,
      colorDomain: COLOR_DOMAIN_LINEAR_LDR,
    });
    if (!linearLdrRes.ok) return linearLdrRes;
    const linearPass = addTonemapLinearLdrPass(builder, preTonemapHdr, linearLdrRes.value);
    if (!linearPass.ok) return linearPass;
    const ldrRb = builder.addReadbackPass('standard-ldr-readback', {
      source: linearLdrRes.value,
      ticketId: (frame) => frame.ldrReadbackTicketId ?? 0,
    });
    if (!ldrRb.ok) return ldrRb;
  }
  return ok(undefined);
}

function addLensEffectsOutputChain(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
  allocated: StandardGraphTargets,
  preTonemapHdr: KernelGraphTextureHandle,
  glareTex: KernelGraphTextureHandle | undefined,
): Result<void, KernelError> {
  if (topology.hasHdrReadback === true) {
    const hdrRb = builder.addReadbackPass('standard-hdr-readback', {
      source: preTonemapHdr,
      ticketId: (frame) => frame.hdrReadbackTicketId ?? 0,
    });
    if (!hdrRb.ok) return hdrRb;
  }
  const linearLdrRes = builder.createTexture('standard-linear-ldr', {
    format: topology.hdrFormat,
    colorDomain: COLOR_DOMAIN_LINEAR_LDR,
  });
  if (!linearLdrRes.ok) return linearLdrRes;
  if (glareTex !== undefined) {
    const consumer = resolveLensFlareConsumer(
      topology.lensFlareConsumerKind ?? 'grade',
      topology.lensFlarePortable === true,
    );
    const tm = addTonemapGlarePass(
      builder,
      consumer.passName,
      preTonemapHdr,
      glareTex,
      linearLdrRes.value,
      consumer.glareBinding,
      true,
    );
    if (!tm.ok) return tm;
  } else {
    const tm = addTonemapLinearLdrPass(builder, preTonemapHdr, linearLdrRes.value);
    if (!tm.ok) return tm;
  }
  let currentLdr = linearLdrRes.value;
  if (topology.hasBarrelDistortion === true) {
    const barrelRes = addBarrelDistortionPass(builder, currentLdr, topology.hdrFormat);
    if (!barrelRes.ok) return barrelRes;
    currentLdr = barrelRes.value;
  }
  if (topology.fxaaEnabled) {
    const fxaaRes = addLinearFxaaPass(builder, currentLdr, topology.hdrFormat);
    if (!fxaaRes.ok) return fxaaRes;
    currentLdr = fxaaRes.value;
  }
  const lensRes = addLensEffectsPass(builder, currentLdr, topology.hdrFormat);
  if (!lensRes.ok) return lensRes;
  currentLdr = lensRes.value;
  if (topology.hasLdrReadback === true) {
    const ldrRb = builder.addReadbackPass('standard-ldr-readback', {
      source: currentLdr,
      ticketId: (frame) => frame.ldrReadbackTicketId ?? 0,
    });
    if (!ldrRb.ok) return ldrRb;
  }
  const enc = addOutputEncodingPass(builder, currentLdr, allocated.outputTarget);
  if (!enc.ok) return enc;
  allocated.targets.setCurrentColor(allocated.outputTarget);
  const afterPost = runFeatureStages(builder, features, allocated.targets, ['after-post']);
  if (!afterPost.ok) return afterPost;
  return addStandardPresentFinalizePasses(builder, topology, features, allocated);
}

function addGlareTonemapPhase(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  allocated: StandardGraphTargets,
  preTonemapHdr: KernelGraphTextureHandle,
  glareTex: KernelGraphTextureHandle,
): Result<KernelGraphTextureHandle, KernelError> {
  const consumer = resolveLensFlareConsumer(
    topology.lensFlareConsumerKind ?? 'grade',
    topology.lensFlarePortable === true,
  );
  if (topology.hasHdrReadback === true) {
    const hdrRb = builder.addReadbackPass('standard-hdr-readback', {
      source: preTonemapHdr,
      ticketId: (frame) => frame.hdrReadbackTicketId ?? 0,
    });
    if (!hdrRb.ok) return hdrRb;
  }
  if (topology.hasLdrReadback === true) {
    const linearLdrRes = builder.createTexture('standard-linear-ldr', {
      format: topology.hdrFormat,
      colorDomain: COLOR_DOMAIN_LINEAR_LDR,
    });
    if (!linearLdrRes.ok) return linearLdrRes;
    const linPass = addTonemapGlarePass(
      builder,
      'standard-tonemap-linear-ldr',
      preTonemapHdr,
      glareTex,
      linearLdrRes.value,
      consumer.glareBinding,
      true,
    );
    if (!linPass.ok) return linPass;
    const ldrRb = builder.addReadbackPass('standard-ldr-readback', {
      source: linearLdrRes.value,
      ticketId: (frame) => frame.ldrReadbackTicketId ?? 0,
    });
    if (!ldrRb.ok) return ldrRb;
  }
  const tonemapDest = allocated.ldrColor ?? allocated.outputTarget;
  const tm = addTonemapGlarePass(
    builder,
    consumer.passName,
    preTonemapHdr,
    glareTex,
    tonemapDest,
    consumer.glareBinding,
    false,
  );
  if (!tm.ok) return tm;
  return ok(tonemapDest);
}

interface StandardGlareOutputs {
  readonly glareTex?: KernelGraphTextureHandle | undefined;
  readonly foldedBloomMips?: readonly KernelGraphTextureHandle[] | undefined;
}

function buildStandardGlareInputs(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  allocated: StandardGraphTargets,
): Result<StandardGlareOutputs, KernelError> {
  if (topology.hasChromaticAberration === true) {
    const chrom = addChromaticAberrationPass(builder, allocated.targets, topology.hdrFormat);
    if (!chrom.ok) return chrom;
  }
  const surfW = Math.max(1, topology.surfaceWidth ?? 1);
  const surfH = Math.max(1, topology.surfaceHeight ?? 1);
  let halfScene: KernelGraphTextureHandle | undefined;
  if (topology.hasLensFlare === true) {
    const halfRes = addHalfSceneDownsamplePass(
      builder,
      allocated.targets.currentColor,
      topology.hdrFormat,
      surfW,
      surfH,
    );
    if (!halfRes.ok) return halfRes;
    halfScene = halfRes.value;
  }
  let bloomAccum: KernelGraphTextureHandle | undefined;
  let foldedBloomMips: readonly KernelGraphTextureHandle[] | undefined;
  const foldBloom = canFoldBloomIntoTonemap(topology, allocated.ldrColor !== undefined);
  const useComputeBloom = topology.supportsCompute === true && topology.hdrFormat === 'rgba16float';
  if (topology.bloomEnabled) {
    const bloom = addBloomPasses(
      builder,
      allocated.targets,
      topology.hdrFormat,
      topology.hasLensFlare === true,
      foldBloom,
      useComputeBloom,
      surfW,
      surfH,
    );
    if (!bloom.ok) return bloom;
    bloomAccum = bloom.value.accumTex;
    foldedBloomMips = bloom.value.foldedMips;
  }
  if (topology.hasLensFlare !== true || halfScene === undefined) {
    return ok({ foldedBloomMips });
  }
  const flare = addLensFlarePasses(
    builder,
    halfScene,
    topology.hdrFormat,
    bloomAccum,
    surfW,
    surfH,
  );
  return flare.ok ? ok({ glareTex: flare.value }) : flare;
}

function addStandardTonemapStage(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  allocated: StandardGraphTargets,
  preTonemapHdr: KernelGraphTextureHandle,
  glareTex: KernelGraphTextureHandle | undefined,
  foldedBloomMips?: readonly KernelGraphTextureHandle[],
): Result<KernelGraphTextureHandle, KernelError> {
  if (glareTex !== undefined) {
    return addGlareTonemapPhase(builder, topology, allocated, preTonemapHdr, glareTex);
  }
  const linearReadbacks = addLinearDomainReadbackPasses(builder, topology, preTonemapHdr);
  if (!linearReadbacks.ok) return linearReadbacks;
  const tonemapDest = allocated.ldrColor ?? allocated.outputTarget;
  const canLoadOutput =
    allocated.ldrColor === undefined &&
    (topology.hasExternalOutputTarget || (!topology.headless && !topology.hasReadback));
  const tm = addTonemapPass(
    builder,
    allocated.targets.currentColor,
    tonemapDest,
    allocated.ldrColor === undefined,
    canLoadOutput,
    foldedBloomMips,
  );
  if (!tm.ok) return tm;
  return ok(tonemapDest);
}

function buildStandardPostAndPresentPhase(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  topology: KernelStandardGraphTopology,
  features: readonly KernelRenderFeature<KernelStandardPipelineFrame>[],
  allocated: StandardGraphTargets,
): Result<void, KernelError> {
  const outputStages: readonly KernelRenderFeatureStage[] = topology.hasExternalOutputTarget
    ? ['after-post']
    : ['after-post', 'before-present'];
  if (topology.directTargetOutput === true) {
    const afterPost = runFeatureStages(builder, features, allocated.targets, outputStages);
    if (!afterPost.ok) return afterPost;
    return addDirectReadbackPasses(builder, topology, allocated.outputTarget);
  }
  if (topology.hasMotionBlur === true) {
    const mbRes = addMotionBlurPass(
      builder,
      allocated.targets,
      allocated.mainDepth,
      topology.hdrFormat,
    );
    if (!mbRes.ok) return mbRes;
  }
  const glareInputRes = buildStandardGlareInputs(builder, topology, allocated);
  if (!glareInputRes.ok) return glareInputRes;
  const { glareTex, foldedBloomMips } = glareInputRes.value;

  const preTonemapHdr = allocated.targets.currentColor;
  if (topology.hasLensEffectsOutput === true) {
    return addLensEffectsOutputChain(
      builder,
      topology,
      features,
      allocated,
      preTonemapHdr,
      glareTex,
    );
  }

  const tonemapRes = addStandardTonemapStage(
    builder,
    topology,
    allocated,
    preTonemapHdr,
    glareTex,
    foldedBloomMips,
  );
  if (!tonemapRes.ok) return tonemapRes;
  allocated.targets.setCurrentColor(tonemapRes.value);

  const postStages = runFeatureStages(builder, features, allocated.targets, [
    'after-tonemap',
    'post',
  ]);
  if (!postStages.ok) return postStages;

  if (topology.fxaaEnabled) {
    const fxaa = addFxaaPass(builder, allocated.targets.currentColor, allocated.outputTarget);
    if (!fxaa.ok) return fxaa;
    allocated.targets.setCurrentColor(allocated.outputTarget);
  } else if (allocated.targets.currentColor.id !== allocated.outputTarget.id) {
    const blit = addPresentBlitPass(
      builder,
      allocated.targets.currentColor,
      allocated.outputTarget,
    );
    if (!blit.ok) return blit;
    allocated.targets.setCurrentColor(allocated.outputTarget);
  }

  const afterPost = runFeatureStages(builder, features, allocated.targets, ['after-post']);
  if (!afterPost.ok) return afterPost;
  const extraRb = addExtraReadbackPasses(builder, topology);
  if (!extraRb.ok) return extraRb;
  return addStandardPresentFinalizePasses(builder, topology, features, allocated);
}

/**
 * Constructs a declarative Standard 3D PBR `KernelRenderPipeline` for the given immutable topology.
 * Compiles once per `(width, height, topology)` via `KernelGraphCache` and executes identically on
 * Desktop Native (Metal/DX12/Vulkan), WebGPU/Dawn, and Browser WebGL2 WASM closure.
 */
export function createKernelStandardPipeline(
  topology: KernelStandardGraphTopology,
): KernelRenderPipeline<KernelStandardPipelineFrame> {
  return {
    name: 'forgeax::kernel-standard',
    build(builder, features) {
      const allocRes = allocateStandardTargets(builder, topology, features);
      if (!allocRes.ok) return allocRes;
      const p1 = buildStandardShadowAndSkyPhase(builder, topology, features, allocRes.value);
      if (!p1.ok) return p1;
      const p2 = buildStandardGeometryPhase(builder, topology, features, allocRes.value);
      if (!p2.ok) return p2;
      return buildStandardPostAndPresentPhase(builder, topology, features, allocRes.value);
    },
  };
}
