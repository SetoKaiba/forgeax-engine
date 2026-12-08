// Native Hardware Ray-Traced Lumen Screen-Probe GI, 3D World Radiance Cache Clipmap,
// Bent-Normal Short-Range GTAO & Textured GGX Reflections KernelRenderFeature:
//   Pass 1 (Compute): Half-res min/max HZB depth pyramid from G-Buffer depth
//   Pass 2 (Compute, Ray Query): Budgeted 3D toroidal World Radiance Cache clipmap update
//     (2 levels, 4096 probes, recursive previous-frame multi-bounce + on-screen HDR borrowing)
//   Pass 3 (Compute): World Radiance Cache 8x8 oct -> 4-texel L1 SH pre-integration
//   Pass 4 (Compute, Ray Query): 16x16 Screen-Probe placement + 8x8 oct radiance gather
//     (HZB screen-space trace -> HWRT ray_query + RC multi-bounce -> RC fallback)
//   Pass 5 (Compute): Screen-Probe 8x8 oct -> L1 SH projection
//   Pass 6 (Compute): Depth-plane & normal-aware 3x3 Screen-Probe spatial filter
//   Pass 7 (Compute): Half-res Screen-Probe bilateral interpolate (or Irradiance Field mode)
//     + 6-direction Bent-Normal Short-Range GTAO + depth-reprojected temporal accumulation
//   Pass 8 (Compute, Ray Query): Half-res Textured HZB + HWRT GGX reflections trace
//   Pass 9 (Raster): Dual-reprojection temporal + roughness-adaptive spatial reflection denoiser
//   Pass 10 (Raster): Full-res joint depth+normal bilateral upsample & PBR energy-conserving composite

import type { KernelAssetApi } from '../../contract.js';
import { TEXTURE_FORMAT_RGBA16_FLOAT, type TextureFormatCode } from '../../dynamic-texture.js';
import { type KernelError, ok, type Result } from '../../errors.js';
import type { TemporalHistoryPool, TemporalHistorySlot } from '../../graph/temporal-history.js';
import type {
  KernelGraphTextureHandle,
  KernelGraphTextureViewHandle,
  KernelPipelineTargets,
  KernelRenderFeature,
  KernelRenderFeatureStage,
  KernelRenderGraphBuilderLike,
} from '../../graph/types.js';
import type { BindingSetId, SamplerId, ShaderProgramId, TextureId } from '../../handles.js';
import { kernelMat4Invert, kernelMat4Multiply } from '../math.js';
import type { KernelStandardPipelineFrame } from '../types.js';
import {
  computeSnappedRcOrigin,
  RC_CELL_SPACING_0,
  RC_CELL_SPACING_1,
  RC_OCT_HEIGHT,
  RC_OCT_WIDTH,
  RC_SH_HEIGHT,
  RC_SH_WIDTH,
  WGSL_LUMEN_RC_SH,
  WGSL_LUMEN_RC_UPDATE,
} from './lumen-radiance-cache.js';
import {
  SP_OCT_RES,
  SP_TILE_SIZE,
  WGSL_LUMEN_COMPOSITE_V2,
  WGSL_LUMEN_GI_RESOLVE,
  WGSL_LUMEN_HZB_BUILD,
  WGSL_LUMEN_REFL_DENOISE,
  WGSL_LUMEN_REFL_SPATIAL,
  WGSL_LUMEN_REFL_TRACE_V2,
  WGSL_LUMEN_SP_FILTER_OCT,
  WGSL_LUMEN_SP_FILTER_SH,
  WGSL_LUMEN_SP_GATHER,
  WGSL_LUMEN_SP_PROJECT_SH,
} from './lumen-screen-probe-shaders.js';

export type LumenHwrtGiMode = 'off' | 'irradiance-field' | 'screen-probe';

export interface LumenHwrtKernelFeatureOptions {
  readonly name?: string | undefined;
  readonly stage?: KernelRenderFeatureStage | undefined;
  readonly hdrFormat?: GPUTextureFormat | undefined;
  readonly historyPool: TemporalHistoryPool;
  readonly giEnabled?: boolean | undefined;
  readonly mode?: LumenHwrtGiMode | undefined;
  readonly hardwareRayQuery?: boolean | undefined;
  readonly reflectionsEnabled?: boolean | undefined;
  readonly giIntensity?: number | undefined;
  readonly reflectionsIntensity?: number | undefined;
  readonly raysPerProbe?: 1 | 2 | 3 | 4 | undefined;
  readonly maxDistance?: number | undefined;
  readonly maxReflectionRoughness?: number | undefined;
  readonly temporalAlpha?: number | undefined;
  readonly bounceFill?: number | undefined;
  readonly aoRadius?: number | undefined;
  readonly aoIntensity?: number | undefined;
  readonly skyColor?: readonly [number, number, number] | undefined;
  readonly skyIntensity?: number | undefined;
}

export interface LumenHwrtRuntimeParams {
  readonly giEnabled?: boolean | undefined;
  readonly mode?: LumenHwrtGiMode | undefined;
  readonly hardwareRayQuery?: boolean | undefined;
  readonly reflectionsEnabled?: boolean | undefined;
  readonly giIntensity?: number | undefined;
  readonly reflectionsIntensity?: number | undefined;
  readonly raysPerProbe?: 1 | 2 | 3 | 4 | undefined;
  readonly maxDistance?: number | undefined;
  readonly maxReflectionRoughness?: number | undefined;
  readonly temporalAlpha?: number | undefined;
  readonly bounceFill?: number | undefined;
  readonly aoRadius?: number | undefined;
  readonly aoIntensity?: number | undefined;
  readonly skyColor?: readonly [number, number, number] | undefined;
  readonly skyIntensity?: number | undefined;
}

export interface LumenHwrtKernelFeatureHandle {
  readonly feature: KernelRenderFeature<KernelStandardPipelineFrame>;
  setParams(params: LumenHwrtRuntimeParams): void;
  resetHistory(): void;
  dispose(): void;
}

const STORAGE_TEX_USAGE = 0x01 | 0x02 | 0x04 | 0x08 | 0x10; // COPY_SRC|COPY_DST|TEXTURE|STORAGE|RENDER
const SCRATCH_STORAGE_USAGE = 0x04 | 0x08; // TEXTURE_BINDING | STORAGE_BINDING

interface LumenShaderSet {
  readonly hzb: ShaderProgramId;
  readonly rcUpdate: ShaderProgramId;
  readonly rcSh: ShaderProgramId;
  readonly spGather: ShaderProgramId;
  readonly spFilterOct: ShaderProgramId;
  readonly spProject: ShaderProgramId;
  readonly spFilter: ShaderProgramId;
  readonly giResolve: ShaderProgramId;
  readonly reflTrace: ShaderProgramId;
  readonly reflDenoise: ShaderProgramId;
  readonly reflSpatial: ShaderProgramId;
  readonly composite: ShaderProgramId;
  readonly linearSampler: SamplerId;
}

interface ProbeScratchAtlas {
  gridW: number;
  gridH: number;
  spOct: TextureId | 0;
  spOctFilt: TextureId | 0;
  spHdr0: TextureId | 0;
  spHdr1: TextureId | 0;
  spShRaw: TextureId | 0;
  spShFilt: TextureId | 0;
}

interface LumenMutableState {
  mode: LumenHwrtGiMode;
  giEnabled: boolean;
  hardwareRayQuery: boolean;
  reflectionsEnabled: boolean;
  giIntensity: number;
  reflectionsIntensity: number;
  raysPerProbe: number;
  maxDistance: number;
  maxReflectionRoughness: number;
  temporalAlpha: number;
  bounceFill: number;
  aoRadius: number;
  aoIntensity: number;
  skyColor: readonly [number, number, number] | undefined;
  skyIntensity: number | undefined;
  frameIndex: number;
  historyValid: boolean;
  rcHistoryValid: boolean;
  probeGridW: number;
  probeGridH: number;
  rcOrigin0: [number, number, number];
  rcOrigin1: [number, number, number];
  rcPrevOrigin0: [number, number, number];
  rcPrevOrigin1: [number, number, number];
  hasPrevRcOrigin: boolean;
  installedSceneScale: number;
}

interface LumenHistorySlots {
  gi: TemporalHistorySlot | undefined;
  giGeom: TemporalHistorySlot | undefined;
  refl: TemporalHistorySlot | undefined;
  reflMeta: TemporalHistorySlot | undefined;
  rcOct: TemporalHistorySlot | undefined;
  rcSh: TemporalHistorySlot | undefined;
}

function registerLumenShaders(
  assets: KernelAssetApi,
  name: string,
  hdrFormat: GPUTextureFormat,
): Result<LumenShaderSet, KernelError> {
  const createdShaders: ShaderProgramId[] = [];
  const cleanup = () => {
    for (const id of createdShaders) assets.destroyShaderProgram(id);
  };
  const regCompute = (code: string, suffix: string): Result<ShaderProgramId, KernelError> => {
    const r = assets.registerShaderProgram({
      code,
      computeEntryPoint: 'cs_main',
      layoutFamilyId: 0,
      label: `${name}.${suffix}`,
    });
    if (r.ok) createdShaders.push(r.value);
    return r;
  };
  const regRaster = (
    code: string,
    suffix: string,
    fmt: GPUTextureFormat,
  ): Result<ShaderProgramId, KernelError> => {
    const r = assets.registerShaderProgram({
      code,
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: 0,
      colorFormats: [fmt],
      label: `${name}.${suffix}`,
    });
    if (r.ok) createdShaders.push(r.value);
    return r;
  };

  const fail = <T>(r: Result<T, KernelError>): Result<LumenShaderSet, KernelError> => {
    cleanup();
    return r as Result<LumenShaderSet, KernelError>;
  };

  const hzb = regCompute(WGSL_LUMEN_HZB_BUILD, 'hzb');
  if (!hzb.ok) return fail(hzb);
  const rcUpdate = regCompute(WGSL_LUMEN_RC_UPDATE, 'rc-update');
  if (!rcUpdate.ok) return fail(rcUpdate);
  const rcSh = regCompute(WGSL_LUMEN_RC_SH, 'rc-sh');
  if (!rcSh.ok) return fail(rcSh);
  const spGather = regCompute(WGSL_LUMEN_SP_GATHER, 'sp-gather');
  if (!spGather.ok) return fail(spGather);
  const spFilterOct = regCompute(WGSL_LUMEN_SP_FILTER_OCT, 'sp-filter-oct');
  if (!spFilterOct.ok) return fail(spFilterOct);
  const spProject = regCompute(WGSL_LUMEN_SP_PROJECT_SH, 'sp-project');
  if (!spProject.ok) return fail(spProject);
  const spFilter = regCompute(WGSL_LUMEN_SP_FILTER_SH, 'sp-filter');
  if (!spFilter.ok) return fail(spFilter);
  const giResolve = regCompute(WGSL_LUMEN_GI_RESOLVE, 'gi-resolve');
  if (!giResolve.ok) return fail(giResolve);
  const reflTrace = regCompute(WGSL_LUMEN_REFL_TRACE_V2, 'refl-trace');
  if (!reflTrace.ok) return fail(reflTrace);
  const reflDenoise = regCompute(WGSL_LUMEN_REFL_DENOISE, 'refl-denoise');
  if (!reflDenoise.ok) return fail(reflDenoise);
  const reflSpatial = regCompute(WGSL_LUMEN_REFL_SPATIAL, 'refl-spatial');
  if (!reflSpatial.ok) return fail(reflSpatial);
  const composite = regRaster(WGSL_LUMEN_COMPOSITE_V2, 'composite', hdrFormat);
  if (!composite.ok) return fail(composite);

  const samplerRes = assets.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    label: `${name}.linear`,
  });
  if (!samplerRes.ok) return fail(samplerRes);

  return ok({
    hzb: hzb.value,
    rcUpdate: rcUpdate.value,
    rcSh: rcSh.value,
    spGather: spGather.value,
    spFilterOct: spFilterOct.value,
    spProject: spProject.value,
    spFilter: spFilter.value,
    giResolve: giResolve.value,
    reflTrace: reflTrace.value,
    reflDenoise: reflDenoise.value,
    reflSpatial: reflSpatial.value,
    composite: composite.value,
    linearSampler: samplerRes.value,
  });
}

function destroyLumenShaders(assets: KernelAssetApi, s: LumenShaderSet): void {
  assets.destroyShaderProgram(s.hzb);
  assets.destroyShaderProgram(s.rcUpdate);
  assets.destroyShaderProgram(s.rcSh);
  assets.destroyShaderProgram(s.spGather);
  assets.destroyShaderProgram(s.spFilterOct);
  assets.destroyShaderProgram(s.spProject);
  assets.destroyShaderProgram(s.spFilter);
  assets.destroyShaderProgram(s.giResolve);
  assets.destroyShaderProgram(s.reflTrace);
  assets.destroyShaderProgram(s.reflDenoise);
  assets.destroyShaderProgram(s.reflSpatial);
  assets.destroyShaderProgram(s.composite);
  assets.destroySampler(s.linearSampler);
}

function destroyProbeScratch(assets: KernelAssetApi, atlas: ProbeScratchAtlas): void {
  if (atlas.spOct !== 0) assets.destroyTexture(atlas.spOct);
  if (atlas.spOctFilt !== 0) assets.destroyTexture(atlas.spOctFilt);
  if (atlas.spHdr0 !== 0) assets.destroyTexture(atlas.spHdr0);
  if (atlas.spHdr1 !== 0) assets.destroyTexture(atlas.spHdr1);
  if (atlas.spShRaw !== 0) assets.destroyTexture(atlas.spShRaw);
  if (atlas.spShFilt !== 0) assets.destroyTexture(atlas.spShFilt);
  atlas.spOct = 0;
  atlas.spOctFilt = 0;
  atlas.spHdr0 = 0;
  atlas.spHdr1 = 0;
  atlas.spShRaw = 0;
  atlas.spShFilt = 0;
  atlas.gridW = 0;
  atlas.gridH = 0;
}

function ensureProbeScratch(
  assets: KernelAssetApi,
  name: string,
  atlas: ProbeScratchAtlas,
  gridW: number,
  gridH: number,
): void {
  if (atlas.gridW === gridW && atlas.gridH === gridH && atlas.spOct !== 0) return;
  destroyProbeScratch(assets, atlas);
  const mk = (w: number, h: number, tag: string): TextureId | 0 => {
    const r = assets.createTexture({
      width: Math.max(1, w),
      height: Math.max(1, h),
      format: TEXTURE_FORMAT_RGBA16_FLOAT as TextureFormatCode,
      usage: SCRATCH_STORAGE_USAGE,
      label: `${name}.${tag}`,
    });
    return r.ok ? r.value : 0;
  };
  atlas.gridW = gridW;
  atlas.gridH = gridH;
  atlas.spOct = mk(gridW * SP_OCT_RES, gridH * SP_OCT_RES, 'sp-oct');
  atlas.spOctFilt = mk(gridW * SP_OCT_RES, gridH * SP_OCT_RES, 'sp-oct-filt');
  atlas.spHdr0 = mk(gridW, gridH, 'sp-hdr0');
  atlas.spHdr1 = mk(gridW, gridH, 'sp-hdr1');
  atlas.spShRaw = mk(gridW * 4, gridH, 'sp-sh-raw');
  atlas.spShFilt = mk(gridW * 4, gridH, 'sp-sh-filt');
}

function clampLumenRenderScale(scale: number | undefined): number {
  if (scale === undefined || !Number.isFinite(scale) || scale >= 0.999) {
    return 1;
  }
  return Math.max(0.25, Math.min(1, scale));
}

function resolveRenderDims(
  frame: KernelStandardPipelineFrame,
  fallbackScale = 1,
): { readonly rw: number; readonly rh: number; readonly hw: number; readonly hh: number } {
  const sc = clampLumenRenderScale(frame.renderScale ?? fallbackScale);
  const halfScale = sc * 0.5;
  return {
    rw: Math.max(1, Math.round(frame.width * sc)),
    rh: Math.max(1, Math.round(frame.height * sc)),
    hw: Math.max(1, Math.round(frame.width * halfScale)),
    hh: Math.max(1, Math.round(frame.height * halfScale)),
  };
}

function extractPrimarySun(frame: KernelStandardPipelineFrame): {
  dx: number;
  dy: number;
  dz: number;
  intensity: number;
  r: number;
  g: number;
  b: number;
} {
  const lights = frame.lights;
  if (lights !== undefined) {
    for (let i = 0; i < lights.length; i++) {
      const l = lights[i];
      if (l !== undefined && l.kind === 'directional' && l.direction !== undefined) {
        const x = -l.direction[0];
        const y = -l.direction[1];
        const z = -l.direction[2];
        const len = Math.hypot(x, y, z) || 1;
        return {
          dx: x / len,
          dy: y / len,
          dz: z / len,
          intensity: l.intensity,
          r: l.color[0],
          g: l.color[1],
          b: l.color[2],
        };
      }
    }
  }
  const d = frame.fallbackLightDir;
  const c = frame.fallbackLightColorIntensity;
  const len = Math.hypot(d[0], d[1], d[2]) || 1;
  return {
    dx: d[0] / len,
    dy: d[1] / len,
    dz: d[2] / len,
    intensity: c[3],
    r: c[0],
    g: c[1],
    b: c[2],
  };
}

function packLumenRcOrigins(
  camPos: readonly [number, number, number],
  state: LumenMutableState,
  uboF32: Float32Array,
): void {
  computeSnappedRcOrigin(camPos, RC_CELL_SPACING_0, state.rcOrigin0);
  computeSnappedRcOrigin(camPos, RC_CELL_SPACING_1, state.rcOrigin1);
  uboF32[96] = state.rcOrigin0[0];
  uboF32[97] = state.rcOrigin0[1];
  uboF32[98] = state.rcOrigin0[2];
  uboF32[99] = RC_CELL_SPACING_0;

  uboF32[100] = state.rcOrigin1[0];
  uboF32[101] = state.rcOrigin1[1];
  uboF32[102] = state.rcOrigin1[2];
  uboF32[103] = RC_CELL_SPACING_1;

  const prev0 = state.hasPrevRcOrigin ? state.rcPrevOrigin0 : state.rcOrigin0;
  const prev1 = state.hasPrevRcOrigin ? state.rcPrevOrigin1 : state.rcOrigin1;
  uboF32[104] = prev0[0];
  uboF32[105] = prev0[1];
  uboF32[106] = prev0[2];
  uboF32[107] = state.rcHistoryValid && state.hasPrevRcOrigin ? 1 : 0;

  uboF32[108] = prev1[0];
  uboF32[109] = prev1[1];
  uboF32[110] = prev1[2];
  uboF32[111] = state.aoIntensity;
}

function packLumenCameraMatrices(
  frame: KernelStandardPipelineFrame,
  historyValid: boolean,
  prevUnjitteredVp: Float32Array,
  invVpScratch: Float32Array,
  invUnjitVpScratch: Float32Array,
  clipToPrevScratch: Float32Array,
  invViewScratch: Float32Array,
  identityMat: Float32Array,
  uboF32: Float32Array,
): void {
  // Jittered currVp matches G-Buffer depth/normal/HZB; unjittered prevUnjitteredVp and
  // clipToPrevClip = prevUnjitVp * inv(currUnjitVp) match UE 5.8.1 View.ClipToPrevClip so
  // stationary surfaces reproject with exact zero TAA-jitter drift.
  const currVp = frame.camera.viewProj;
  const unjitteredVp = frame.camera.unjitteredViewProj ?? currVp;
  kernelMat4Invert(currVp, invVpScratch);
  if (historyValid) {
    kernelMat4Invert(unjitteredVp, invUnjitVpScratch);
    kernelMat4Multiply(prevUnjitteredVp, invUnjitVpScratch, clipToPrevScratch);
  } else {
    clipToPrevScratch.set(identityMat);
  }
  if (frame.camera.view !== undefined && frame.camera.view.length >= 16) {
    kernelMat4Invert(frame.camera.view, invViewScratch);
  } else {
    invViewScratch.set(identityMat);
  }
  uboF32.set(currVp, 0);
  uboF32.set(invVpScratch, 16);
  uboF32.set(historyValid ? prevUnjitteredVp : unjitteredVp, 32);
  uboF32.set(invViewScratch, 48);
}

function packLumenUniforms(
  frame: KernelStandardPipelineFrame,
  state: LumenMutableState,
  prevUnjitteredVp: Float32Array,
  prevCamPos: readonly [number, number, number],
  invVpScratch: Float32Array,
  invUnjitVpScratch: Float32Array,
  clipToPrevScratch: Float32Array,
  invViewScratch: Float32Array,
  identityMat: Float32Array,
  uboF32: Float32Array,
): void {
  packLumenCameraMatrices(
    frame,
    state.historyValid,
    prevUnjitteredVp,
    invVpScratch,
    invUnjitVpScratch,
    clipToPrevScratch,
    invViewScratch,
    identityMat,
    uboF32,
  );

  uboF32[64] = frame.camera.position[0];
  uboF32[65] = frame.camera.position[1];
  uboF32[66] = frame.camera.position[2];
  uboF32[67] = state.maxDistance;

  const sun = extractPrimarySun(frame);
  uboF32[68] = sun.dx;
  uboF32[69] = sun.dy;
  uboF32[70] = sun.dz;
  uboF32[71] = sun.intensity;

  uboF32[72] = sun.r;
  uboF32[73] = sun.g;
  uboF32[74] = sun.b;
  uboF32[75] = state.bounceFill;

  if (state.skyColor !== undefined && (state.skyIntensity ?? 1) > 0) {
    uboF32[76] = state.skyColor[0];
    uboF32[77] = state.skyColor[1];
    uboF32[78] = state.skyColor[2];
    uboF32[79] = state.skyIntensity ?? 1.0;
  } else {
    uboF32[76] = frame.fallbackAmbient[0];
    uboF32[77] = frame.fallbackAmbient[1];
    uboF32[78] = frame.fallbackAmbient[2];
    uboF32[79] = frame.fallbackAmbient[3];
  }

  const { rw, rh } = resolveRenderDims(frame, state.installedSceneScale);
  const nMode =
    frame.gbufferNormalMode === 'view-packed' ? 1 : frame.gbufferNormalMode === 'world' ? 2 : 0;
  uboF32[80] = rw;
  uboF32[81] = rh;
  uboF32[82] = state.frameIndex;
  uboF32[83] = nMode;

  const modeCode = state.mode === 'off' ? 0 : state.mode === 'irradiance-field' ? 1 : 2;
  uboF32[84] = state.giIntensity;
  uboF32[85] = state.raysPerProbe;
  uboF32[86] = modeCode;
  uboF32[87] = state.temporalAlpha;

  uboF32[88] = state.reflectionsIntensity;
  uboF32[89] = state.maxReflectionRoughness;
  uboF32[90] = state.mode !== 'off' && state.reflectionsEnabled ? 1 : 0;
  uboF32[91] = state.historyValid ? 1 : 0;

  uboF32[92] = state.probeGridW;
  uboF32[93] = state.probeGridH;
  uboF32[94] = state.hardwareRayQuery ? 1 : 0;
  uboF32[95] = state.aoRadius;

  packLumenRcOrigins(frame.camera.position, state, uboF32);
  uboF32[112] = state.historyValid ? prevCamPos[0] : frame.camera.position[0];
  uboF32[113] = state.historyValid ? prevCamPos[1] : frame.camera.position[1];
  uboF32[114] = state.historyValid ? prevCamPos[2] : frame.camera.position[2];
  uboF32[115] = 0;
  uboF32.set(clipToPrevScratch, 116);
}

function applyLumenRuntimeParams(state: LumenMutableState, params: LumenHwrtRuntimeParams): void {
  if (params.mode !== undefined) {
    state.mode = params.mode;
    state.giEnabled = params.mode !== 'off';
  } else if (params.giEnabled !== undefined) {
    state.giEnabled = params.giEnabled;
    state.mode = params.giEnabled ? (state.mode === 'off' ? 'screen-probe' : state.mode) : 'off';
  }
  if (params.hardwareRayQuery !== undefined) state.hardwareRayQuery = params.hardwareRayQuery;
  if (params.reflectionsEnabled !== undefined) state.reflectionsEnabled = params.reflectionsEnabled;
  if (params.giIntensity !== undefined) state.giIntensity = params.giIntensity;
  if (params.reflectionsIntensity !== undefined) {
    state.reflectionsIntensity = params.reflectionsIntensity;
  }
  if (params.raysPerProbe !== undefined) state.raysPerProbe = params.raysPerProbe;
  if (params.maxDistance !== undefined) state.maxDistance = params.maxDistance;
  if (params.maxReflectionRoughness !== undefined) {
    state.maxReflectionRoughness = params.maxReflectionRoughness;
  }
  if (params.temporalAlpha !== undefined) state.temporalAlpha = params.temporalAlpha;
  if (params.bounceFill !== undefined) state.bounceFill = params.bounceFill;
  if (params.aoRadius !== undefined) state.aoRadius = params.aoRadius;
  if (params.aoIntensity !== undefined) state.aoIntensity = params.aoIntensity;
  if (params.skyColor !== undefined) state.skyColor = params.skyColor;
  if (params.skyIntensity !== undefined) state.skyIntensity = params.skyIntensity;
}

interface LumenGraphHandles {
  readonly srcColor: KernelGraphTextureHandle;
  readonly depthView: KernelGraphTextureViewHandle;
  readonly gbufNormal: KernelGraphTextureHandle;
  readonly gbufDiffuse: KernelGraphTextureHandle;
  readonly gbufMetalRough: KernelGraphTextureHandle;
  readonly hzb: KernelGraphTextureHandle;
  readonly rcOctRead: KernelGraphTextureHandle;
  readonly rcOctWrite: KernelGraphTextureHandle;
  readonly rcShRead: KernelGraphTextureHandle;
  readonly rcShWrite: KernelGraphTextureHandle;
  readonly spOct: KernelGraphTextureHandle;
  readonly spOctFilt: KernelGraphTextureHandle;
  readonly spHdr0: KernelGraphTextureHandle;
  readonly spHdr1: KernelGraphTextureHandle;
  readonly spShRaw: KernelGraphTextureHandle;
  readonly spShFilt: KernelGraphTextureHandle;
  readonly giHistRead: KernelGraphTextureHandle;
  readonly giHistWrite: KernelGraphTextureHandle;
  readonly giGeomRead: KernelGraphTextureHandle;
  readonly giGeomWrite: KernelGraphTextureHandle;
  readonly reflRaw: KernelGraphTextureHandle;
  readonly reflHistRead: KernelGraphTextureHandle;
  readonly reflHistWrite: KernelGraphTextureHandle;
  readonly reflMetaRead: KernelGraphTextureHandle;
  readonly reflMetaWrite: KernelGraphTextureHandle;
  readonly reflFilt: KernelGraphTextureHandle;
  readonly outColor: KernelGraphTextureHandle;
}

function importLumenPersistentAtlases(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  name: string,
  ensureFrameResources: (frame: KernelStandardPipelineFrame) => void,
  slots: LumenHistorySlots,
  scratch: ProbeScratchAtlas,
): Result<
  Pick<
    LumenGraphHandles,
    | 'rcOctRead'
    | 'rcOctWrite'
    | 'rcShRead'
    | 'rcShWrite'
    | 'spOct'
    | 'spOctFilt'
    | 'spHdr0'
    | 'spHdr1'
    | 'spShRaw'
    | 'spShFilt'
    | 'giHistRead'
    | 'giHistWrite'
    | 'giGeomRead'
    | 'giGeomWrite'
    | 'reflHistRead'
    | 'reflHistWrite'
    | 'reflMetaRead'
    | 'reflMetaWrite'
  >,
  KernelError
> {
  const imp = (tag: string, pick: () => TextureId | 0) =>
    builder.importTexture(`${name}.${tag}`, { format: 'rgba16float' }, (f) => {
      ensureFrameResources(f);
      return pick() as never;
    });
  const tags: readonly [string, () => TextureId | 0][] = [
    ['rc-oct-read', () => slots.rcOct?.read ?? 0],
    ['rc-oct-write', () => slots.rcOct?.write ?? 0],
    ['rc-sh-read', () => slots.rcSh?.read ?? 0],
    ['rc-sh-write', () => slots.rcSh?.write ?? 0],
    ['sp-oct', () => scratch.spOct],
    ['sp-oct-filt', () => scratch.spOctFilt],
    ['sp-hdr0', () => scratch.spHdr0],
    ['sp-hdr1', () => scratch.spHdr1],
    ['sp-sh-raw', () => scratch.spShRaw],
    ['sp-sh-filt', () => scratch.spShFilt],
    ['gi-hist-read', () => slots.gi?.read ?? 0],
    ['gi-hist-write', () => slots.gi?.write ?? 0],
    ['gi-geom-read', () => slots.giGeom?.read ?? 0],
    ['gi-geom-write', () => slots.giGeom?.write ?? 0],
    ['refl-hist-read', () => slots.refl?.read ?? 0],
    ['refl-hist-write', () => slots.refl?.write ?? 0],
    ['refl-meta-read', () => slots.reflMeta?.read ?? 0],
    ['refl-meta-write', () => slots.reflMeta?.write ?? 0],
  ];
  const out: KernelGraphTextureHandle[] = [];
  for (const [tag, pick] of tags) {
    const r = imp(tag, pick);
    if (!r.ok) return r;
    out.push(r.value);
  }
  return ok({
    rcOctRead: out[0] as KernelGraphTextureHandle,
    rcOctWrite: out[1] as KernelGraphTextureHandle,
    rcShRead: out[2] as KernelGraphTextureHandle,
    rcShWrite: out[3] as KernelGraphTextureHandle,
    spOct: out[4] as KernelGraphTextureHandle,
    spOctFilt: out[5] as KernelGraphTextureHandle,
    spHdr0: out[6] as KernelGraphTextureHandle,
    spHdr1: out[7] as KernelGraphTextureHandle,
    spShRaw: out[8] as KernelGraphTextureHandle,
    spShFilt: out[9] as KernelGraphTextureHandle,
    giHistRead: out[10] as KernelGraphTextureHandle,
    giHistWrite: out[11] as KernelGraphTextureHandle,
    giGeomRead: out[12] as KernelGraphTextureHandle,
    giGeomWrite: out[13] as KernelGraphTextureHandle,
    reflHistRead: out[14] as KernelGraphTextureHandle,
    reflHistWrite: out[15] as KernelGraphTextureHandle,
    reflMetaRead: out[16] as KernelGraphTextureHandle,
    reflMetaWrite: out[17] as KernelGraphTextureHandle,
  });
}

function importLumenHandles(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  targets: KernelPipelineTargets,
  name: string,
  hdrFormat: GPUTextureFormat,
  ensureFrameResources: (frame: KernelStandardPipelineFrame) => void,
  slots: LumenHistorySlots,
  scratch: ProbeScratchAtlas,
): Result<LumenGraphHandles | undefined, KernelError> {
  const gbufNormal = targets.extras?.gbufNormal;
  const gbufDiffuse = targets.extras?.gbufDiffuse;
  const gbufMetalRough = targets.extras?.gbufMetalRough;
  const depthSource = targets.extras?.gbufDepth ?? targets.sceneDepth;
  if (
    depthSource === undefined ||
    gbufNormal === undefined ||
    gbufDiffuse === undefined ||
    gbufMetalRough === undefined
  ) {
    return ok(undefined);
  }
  const sceneScale = clampLumenRenderScale(targets.sceneScale);
  const srcColor = targets.currentColor ?? targets.sceneColor;
  const depthView = builder.view(depthSource, { aspect: 'depth-only' });

  const hzbRes = builder.createTexture(`${name}.hzb`, {
    format: 'rgba16float',
    scale: sceneScale * 0.5,
  });
  if (!hzbRes.ok) return hzbRes;
  const reflRawRes = builder.createTexture(`${name}.refl-raw`, {
    format: 'rgba16float',
    scale: sceneScale * 0.5,
  });
  if (!reflRawRes.ok) return reflRawRes;
  const reflFiltRes = builder.createTexture(`${name}.refl-filt`, {
    format: 'rgba16float',
    scale: sceneScale * 0.5,
  });
  if (!reflFiltRes.ok) return reflFiltRes;
  const outRes = builder.createTexture(`${name}.output`, {
    format: hdrFormat,
    ...(sceneScale < 0.999 ? { scale: sceneScale } : {}),
  });
  if (!outRes.ok) return outRes;

  const atlases = importLumenPersistentAtlases(builder, name, ensureFrameResources, slots, scratch);
  if (!atlases.ok) return atlases;

  return ok({
    srcColor,
    depthView,
    gbufNormal,
    gbufDiffuse,
    gbufMetalRough,
    hzb: hzbRes.value,
    reflRaw: reflRawRes.value,
    reflFilt: reflFiltRes.value,
    outColor: outRes.value,
    ...atlases.value,
  });
}

function addLumenGraphPasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  name: string,
  h: LumenGraphHandles,
  shaders: LumenShaderSet,
  state: LumenMutableState,
  onPrepareUniforms: (
    frame: KernelStandardPipelineFrame,
    res: { writeUniform(b: Uint8Array): { readonly offset: number; readonly length: number } },
  ) => { readonly offset: number; readonly length: number },
  onFrameComplete: (frame: KernelStandardPipelineFrame) => void,
): Result<void, KernelError> {
  let uboOffset = 0;
  let uboLength = 0;
  let hzbBg: BindingSetId | 0 = 0;
  let rcUpdBg: BindingSetId | 0 = 0;
  let rcShBg: BindingSetId | 0 = 0;
  let spGathBg: BindingSetId | 0 = 0;
  let spProjBg: BindingSetId | 0 = 0;
  let spFiltBg: BindingSetId | 0 = 0;
  let giResBg: BindingSetId | 0 = 0;
  let reflTrBg: BindingSetId | 0 = 0;
  let compBg: BindingSetId | 0 = 0;

  // Pass 1: Half-res min/max HZB + UE 5.8.1 half-res Short-Range GTAO (packed in hzb.b)
  const p1 = builder.addComputePass(`${name}.hzb`, {
    textureReads: [h.depthView, h.gbufNormal],
    textureWrites: [h.hzb],
    prepare(frame, res) {
      const slice = onPrepareUniforms(frame, res);
      uboOffset = slice.offset;
      uboLength = slice.length;
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboOffset, uboLength);
      res.bindTexture(b, 1, h.depthView);
      res.bindTexture(b, 2, h.gbufNormal);
      res.bindTexture(b, 3, h.hzb);
      hzbBg = b.finish();
    },
    encode(pass, frame) {
      if (hzbBg === 0) return;
      const { hw, hh } = resolveRenderDims(frame, state.installedSceneScale);
      pass.dispatch(shaders.hzb, hzbBg, 0, 0, Math.ceil(hw / 8), Math.ceil(hh / 8), 1);
    },
  });
  if (!p1.ok) return p1;

  // Pass 2: 3D Toroidal World Radiance Cache HWRT Update (view-independent, unjittered)
  const p2 = builder.addComputePass(`${name}.rc-update`, {
    textureReads: [h.rcOctRead, h.rcShRead],
    textureWrites: [h.rcOctWrite],
    prepare(_frame, res) {
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboOffset, uboLength);
      res.bindSceneTlas(b, 1);
      res.bindSceneRtInstances(b, 2);
      res.bindSceneRtTriangles(b, 3);
      res.bindTexture(b, 4, h.rcOctRead);
      res.bindTexture(b, 5, h.rcShRead);
      res.bindTexture(b, 6, h.rcOctWrite);
      rcUpdBg = b.finish();
    },
    encode(pass) {
      if (rcUpdBg !== 0) pass.dispatch(shaders.rcUpdate, rcUpdBg, 0, 0, 256, 16, 1);
    },
  });
  if (!p2.ok) return p2;

  // Pass 3: World Radiance Cache SH1 Pre-Integration
  const p3 = builder.addComputePass(`${name}.rc-sh`, {
    textureReads: [h.rcOctWrite],
    textureWrites: [h.rcShWrite],
    prepare(_frame, res) {
      const b = res.beginBindingSet();
      res.bindTexture(b, 0, h.rcOctWrite);
      res.bindTexture(b, 1, h.rcShWrite);
      rcShBg = b.finish();
    },
    encode(pass) {
      if (rcShBg !== 0) pass.dispatch(shaders.rcSh, rcShBg, 0, 0, 16, 4, 1);
    },
  });
  if (!p3.ok) return p3;

  // Pass 4: 16x16 Screen-Probe Placement + 8x8 Octahedral Gather
  const p4 = builder.addComputePass(`${name}.sp-gather`, {
    textureReads: [
      h.depthView,
      h.hzb,
      h.gbufNormal,
      h.srcColor,
      h.rcShWrite,
      h.rcOctWrite,
      h.giHistRead,
      h.gbufDiffuse,
      h.giGeomRead,
    ],
    textureWrites: [h.spOct, h.spHdr0, h.spHdr1],
    prepare(_frame, res) {
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboOffset, uboLength);
      res.bindSceneTlas(b, 1);
      res.bindSceneRtInstances(b, 2);
      res.bindSceneRtTriangles(b, 3);
      res.bindTexture(b, 4, h.depthView);
      res.bindTexture(b, 5, h.hzb);
      res.bindTexture(b, 6, h.gbufNormal);
      res.bindTexture(b, 7, h.srcColor);
      res.bindTexture(b, 8, h.rcShWrite);
      res.bindTexture(b, 9, h.rcOctWrite);
      res.bindTexture(b, 10, h.giHistRead);
      b.bindSampler(11, shaders.linearSampler);
      res.bindTexture(b, 12, h.spOct);
      res.bindTexture(b, 13, h.spHdr0);
      res.bindTexture(b, 14, h.spHdr1);
      res.bindTexture(b, 15, h.gbufDiffuse);
      res.bindTexture(b, 16, h.giGeomRead);
      spGathBg = b.finish();
    },
    encode(pass) {
      if (spGathBg !== 0) {
        pass.dispatch(shaders.spGather, spGathBg, 0, 0, state.probeGridW, state.probeGridH, 1);
      }
    },
  });
  if (!p4.ok) return p4;

  const filteredProbeRadiance = addLumenSpOctFilterPasses(builder, name, h, shaders, state, () => ({
    offset: uboOffset,
    length: uboLength,
  }));
  if (!filteredProbeRadiance.ok) return filteredProbeRadiance;
  const spRadiance = filteredProbeRadiance.value;

  // Pass 5: Screen-Probe Oct -> L1 SH Projection
  const p5 = builder.addComputePass(`${name}.sp-project`, {
    textureReads: [spRadiance, h.spHdr1],
    textureWrites: [h.spShRaw],
    prepare(_frame, res) {
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboOffset, uboLength);
      res.bindTexture(b, 1, spRadiance);
      res.bindTexture(b, 2, h.spHdr1);
      res.bindTexture(b, 3, h.spShRaw);
      spProjBg = b.finish();
    },
    encode(pass) {
      if (spProjBg !== 0) {
        pass.dispatch(
          shaders.spProject,
          spProjBg,
          0,
          0,
          Math.ceil(state.probeGridW / 8),
          Math.ceil(state.probeGridH / 8),
          1,
        );
      }
    },
  });
  if (!p5.ok) return p5;

  // Pass 6: Depth-Plane & Normal-Aware 3x3 Screen-Probe Spatial Filter
  const p6 = builder.addComputePass(`${name}.sp-filter`, {
    textureReads: [h.spShRaw, h.spHdr0, h.spHdr1],
    textureWrites: [h.spShFilt],
    prepare(_frame, res) {
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboOffset, uboLength);
      res.bindTexture(b, 1, h.spShRaw);
      res.bindTexture(b, 2, h.spHdr0);
      res.bindTexture(b, 3, h.spHdr1);
      res.bindTexture(b, 4, h.spShFilt);
      spFiltBg = b.finish();
    },
    encode(pass) {
      if (spFiltBg !== 0) {
        pass.dispatch(
          shaders.spFilter,
          spFiltBg,
          0,
          0,
          Math.ceil(state.probeGridW / 8),
          Math.ceil(state.probeGridH / 8),
          1,
        );
      }
    },
  });
  if (!p6.ok) return p6;

  // Pass 7: Full-Res GI Bilateral Interpolate / Irradiance Field + Half-Res Short-Range AO + Temporal
  const p7 = builder.addComputePass(`${name}.gi-resolve`, {
    textureReads: [
      h.depthView,
      h.gbufNormal,
      h.spShFilt,
      h.spHdr0,
      h.spHdr1,
      h.rcShWrite,
      h.rcOctWrite,
      h.giHistRead,
      h.giGeomRead,
      h.hzb,
    ],
    textureWrites: [h.giHistWrite, h.giGeomWrite],
    prepare(_frame, res) {
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboOffset, uboLength);
      res.bindTexture(b, 1, h.depthView);
      res.bindTexture(b, 2, h.gbufNormal);
      res.bindTexture(b, 3, h.spShFilt);
      res.bindTexture(b, 4, h.spHdr0);
      res.bindTexture(b, 5, h.spHdr1);
      res.bindTexture(b, 6, h.rcShWrite);
      res.bindTexture(b, 7, h.giHistRead);
      res.bindTexture(b, 8, h.giHistWrite);
      res.bindTexture(b, 9, h.giGeomRead);
      res.bindTexture(b, 10, h.giGeomWrite);
      res.bindTexture(b, 11, h.rcOctWrite);
      res.bindTexture(b, 12, h.hzb);
      giResBg = b.finish();
    },
    encode(pass, frame) {
      if (giResBg === 0) return;
      const { rw, rh } = resolveRenderDims(frame, state.installedSceneScale);
      pass.dispatch(shaders.giResolve, giResBg, 0, 0, Math.ceil(rw / 8), Math.ceil(rh / 8), 1);
    },
  });
  if (!p7.ok) return p7;

  // Pass 8: Half-Res UE5 Lumen Reflections (GGX Trace + Screen-Probe Rough Specular)
  const p8 = builder.addComputePass(`${name}.refl-trace`, {
    textureReads: [
      h.depthView,
      h.hzb,
      h.gbufNormal,
      h.gbufMetalRough,
      h.srcColor,
      h.rcShWrite,
      h.rcOctWrite,
      spRadiance,
      h.spHdr0,
      h.spHdr1,
      h.gbufDiffuse,
      h.giHistRead,
      h.spShFilt,
      h.giGeomRead,
    ],
    textureWrites: [h.reflRaw],
    prepare(_frame, res) {
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboOffset, uboLength);
      res.bindSceneTlas(b, 1);
      res.bindSceneRtInstances(b, 2);
      res.bindSceneRtTriangles(b, 3);
      res.bindTexture(b, 4, h.depthView);
      res.bindTexture(b, 5, h.hzb);
      res.bindTexture(b, 6, h.gbufNormal);
      res.bindTexture(b, 7, h.gbufMetalRough);
      res.bindTexture(b, 8, h.srcColor);
      res.bindTexture(b, 9, h.rcShWrite);
      res.bindTexture(b, 10, h.rcOctWrite);
      b.bindSampler(11, shaders.linearSampler);
      res.bindTexture(b, 12, h.reflRaw);
      res.bindTexture(b, 13, spRadiance);
      res.bindTexture(b, 14, h.spHdr0);
      res.bindTexture(b, 15, h.spHdr1);
      res.bindTexture(b, 16, h.gbufDiffuse);
      res.bindTexture(b, 17, h.giHistRead);
      res.bindTexture(b, 18, h.spShFilt);
      res.bindTexture(b, 19, h.giGeomRead);
      reflTrBg = b.finish();
    },
    encode(pass, frame) {
      if (reflTrBg === 0) return;
      const { hw, hh } = resolveRenderDims(frame, state.installedSceneScale);
      pass.dispatch(shaders.reflTrace, reflTrBg, 0, 0, Math.ceil(hw / 8), Math.ceil(hh / 8), 1);
    },
  });
  if (!p8.ok) return p8;

  // Pass 9A & 9B: UE 5.8.1 Temporal (dual reprojection + YCoCg + NumFrames + M2) -> Post-Temporal Spatial
  const p9 = addLumenReflDenoiserPasses(builder, name, h, shaders, state, () => ({
    offset: uboOffset,
    length: uboLength,
  }));
  if (!p9.ok) return p9;

  // Pass 10: Full-Res Joint Bilateral Upsample & PBR Composite
  const p10 = builder.addRasterPass(`${name}.composite`, {
    reads: [
      h.srcColor,
      h.depthView,
      h.gbufNormal,
      h.gbufDiffuse,
      h.gbufMetalRough,
      h.giHistWrite,
      h.reflFilt,
    ],
    colorAttachments: [
      { target: h.outColor, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
    ],
    prepare(frame, res) {
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboOffset, uboLength);
      res.bindTexture(b, 1, h.srcColor);
      res.bindTexture(b, 2, h.depthView);
      res.bindTexture(b, 3, h.gbufNormal);
      res.bindTexture(b, 4, h.gbufDiffuse);
      res.bindTexture(b, 5, h.gbufMetalRough);
      res.bindTexture(b, 6, h.giHistWrite);
      res.bindTexture(b, 7, h.reflFilt);
      compBg = b.finish();
      onFrameComplete(frame);
    },
    encode(pass) {
      if (compBg !== 0) pass.drawFullscreen(shaders.composite, compBg);
    },
  });
  return p10;
}

function addLumenSpOctFilterPasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  name: string,
  h: LumenGraphHandles,
  shaders: LumenShaderSet,
  state: LumenMutableState,
  getUbo: () => { readonly offset: number; readonly length: number },
): Result<KernelGraphTextureHandle, KernelError> {
  // UE 5.8.1 LumenScreenProbeFiltering.cpp defaults to three radiance filter passes.
  let radiance = h.spOct;
  let scratch = h.spOctFilt;
  for (let passIndex = 0; passIndex < 3; passIndex++) {
    const input = radiance;
    const output = scratch;
    let bindingSet: BindingSetId | 0 = 0;
    const filter = builder.addComputePass(`${name}.sp-filter-oct${passIndex}`, {
      textureReads: [input, h.spHdr0, h.spHdr1],
      textureWrites: [output],
      prepare(_frame, res) {
        const ubo = getUbo();
        const b = res.beginBindingSet();
        b.bindUniformSlice(0, ubo.offset, ubo.length);
        res.bindTexture(b, 1, input);
        res.bindTexture(b, 2, h.spHdr0);
        res.bindTexture(b, 3, h.spHdr1);
        res.bindTexture(b, 4, output);
        bindingSet = b.finish();
      },
      encode(pass) {
        if (bindingSet !== 0)
          pass.dispatch(
            shaders.spFilterOct,
            bindingSet,
            0,
            0,
            state.probeGridW,
            state.probeGridH,
            1,
          );
      },
    });
    if (!filter.ok) return filter;
    radiance = output;
    scratch = input;
  }
  return ok(radiance);
}

function addLumenReflDenoiserPasses(
  builder: KernelRenderGraphBuilderLike<KernelStandardPipelineFrame>,
  name: string,
  h: LumenGraphHandles,
  shaders: LumenShaderSet,
  state: LumenMutableState,
  getUbo: () => { readonly offset: number; readonly length: number },
): Result<void, KernelError> {
  let tempBg: BindingSetId | 0 = 0;
  let spatBg: BindingSetId | 0 = 0;
  const pTemp = builder.addComputePass(`${name}.refl-denoise`, {
    textureReads: [
      h.reflRaw,
      h.reflHistRead,
      h.reflMetaRead,
      h.depthView,
      h.gbufNormal,
      h.gbufMetalRough,
      h.giGeomRead,
    ],
    textureWrites: [h.reflHistWrite, h.reflMetaWrite],
    prepare(_frame, res) {
      const ubo = getUbo();
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, ubo.offset, ubo.length);
      res.bindTexture(b, 1, h.reflRaw);
      res.bindTexture(b, 2, h.reflHistRead);
      res.bindTexture(b, 3, h.reflMetaRead);
      res.bindTexture(b, 4, h.depthView);
      res.bindTexture(b, 5, h.gbufNormal);
      res.bindTexture(b, 6, h.gbufMetalRough);
      res.bindTexture(b, 7, h.giGeomRead);
      res.bindTexture(b, 8, h.reflHistWrite);
      res.bindTexture(b, 9, h.reflMetaWrite);
      tempBg = b.finish();
    },
    encode(pass, frame) {
      if (tempBg === 0) return;
      const { hw, hh } = resolveRenderDims(frame, state.installedSceneScale);
      pass.dispatch(shaders.reflDenoise, tempBg, 0, 0, Math.ceil(hw / 8), Math.ceil(hh / 8), 1);
    },
  });
  if (!pTemp.ok) return pTemp;
  return builder.addComputePass(`${name}.refl-spatial`, {
    textureReads: [h.reflHistWrite, h.reflMetaWrite, h.depthView, h.gbufNormal, h.gbufMetalRough],
    textureWrites: [h.reflFilt],
    prepare(_frame, res) {
      const ubo = getUbo();
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, ubo.offset, ubo.length);
      res.bindTexture(b, 1, h.reflHistWrite);
      res.bindTexture(b, 2, h.reflMetaWrite);
      res.bindTexture(b, 3, h.depthView);
      res.bindTexture(b, 4, h.gbufNormal);
      res.bindTexture(b, 5, h.gbufMetalRough);
      res.bindTexture(b, 6, h.reflFilt);
      spatBg = b.finish();
    },
    encode(pass, frame) {
      if (spatBg === 0) return;
      const { hw, hh } = resolveRenderDims(frame, state.installedSceneScale);
      pass.dispatch(shaders.reflSpatial, spatBg, 0, 0, Math.ceil(hw / 8), Math.ceil(hh / 8), 1);
    },
  });
}

export function createLumenHwrtKernelFeature(
  assets: KernelAssetApi,
  options: LumenHwrtKernelFeatureOptions,
): Result<LumenHwrtKernelFeatureHandle, KernelError> {
  const name = options.name ?? 'lumen-hwrt';
  const stage: KernelRenderFeatureStage = options.stage ?? 'after-opaque';
  const hdrFormat: GPUTextureFormat = options.hdrFormat ?? 'rgba16float';
  const historyPool = options.historyPool;

  const shadersRes = registerLumenShaders(assets, name, hdrFormat);
  if (!shadersRes.ok) return shadersRes;
  const shaders = shadersRes.value;

  const initMode: LumenHwrtGiMode =
    options.mode ?? (options.giEnabled === false ? 'off' : 'screen-probe');

  const state: LumenMutableState = {
    mode: initMode,
    giEnabled: initMode !== 'off',
    hardwareRayQuery: options.hardwareRayQuery ?? true,
    reflectionsEnabled: options.reflectionsEnabled ?? true,
    giIntensity: options.giIntensity ?? 1.0,
    reflectionsIntensity: options.reflectionsIntensity ?? 1.0,
    raysPerProbe: options.raysPerProbe ?? 2,
    maxDistance: options.maxDistance ?? 48.0,
    maxReflectionRoughness: options.maxReflectionRoughness ?? 0.4,
    temporalAlpha: options.temporalAlpha ?? 0.1,
    bounceFill: options.bounceFill ?? 0.35,
    aoRadius: options.aoRadius ?? 0.65,
    aoIntensity: options.aoIntensity ?? 0.75,
    skyColor: options.skyColor,
    skyIntensity: options.skyIntensity,
    frameIndex: 0,
    historyValid: false,
    rcHistoryValid: false,
    probeGridW: 1,
    probeGridH: 1,
    rcOrigin0: [0, 0, 0],
    rcOrigin1: [0, 0, 0],
    rcPrevOrigin0: [0, 0, 0],
    rcPrevOrigin1: [0, 0, 0],
    hasPrevRcOrigin: false,
    installedSceneScale: 1,
  };

  const slots: LumenHistorySlots = {
    gi: undefined,
    giGeom: undefined,
    refl: undefined,
    reflMeta: undefined,
    rcOct: undefined,
    rcSh: undefined,
  };
  const scratch: ProbeScratchAtlas = {
    gridW: 0,
    gridH: 0,
    spOct: 0,
    spOctFilt: 0,
    spHdr0: 0,
    spHdr1: 0,
    spShRaw: 0,
    spShFilt: 0,
  };

  let hasPrevVp = false;
  const uboF32 = new Float32Array(132); // 528 bytes (16B aligned)
  const uboBytes = new Uint8Array(uboF32.buffer);
  const invVpScratch = new Float32Array(16);
  const invUnjitVpScratch = new Float32Array(16);
  const clipToPrevScratch = new Float32Array(16);
  const invViewScratch = new Float32Array(16);
  const prevUnjitteredVp = new Float32Array(16);
  const prevCamPos: [number, number, number] = [0, 0, 0];
  const identityMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  function ensureFrameResources(frame: KernelStandardPipelineFrame): void {
    const { rw, rh, hw, hh } = resolveRenderDims(frame, state.installedSceneScale);
    const gridW = Math.max(1, Math.ceil(rw / SP_TILE_SIZE));
    const gridH = Math.max(1, Math.ceil(rh / SP_TILE_SIZE));
    state.probeGridW = gridW;
    state.probeGridH = gridH;
    ensureProbeScratch(assets, name, scratch, gridW, gridH);

    const giRes = historyPool.acquire(`${name}.gi-history`, {
      width: rw,
      height: rh,
      format: 'rgba16float',
      usage: STORAGE_TEX_USAGE,
    });
    const giGeomRes = historyPool.acquire(`${name}.gi-geom-history`, {
      width: rw,
      height: rh,
      format: 'rgba16float',
      usage: STORAGE_TEX_USAGE,
    });
    const rfRes = historyPool.acquire(`${name}.refl-history`, {
      width: hw,
      height: hh,
      format: 'rgba16float',
      usage: STORAGE_TEX_USAGE,
    });
    const rfMetaRes = historyPool.acquire(`${name}.refl-meta-history`, {
      width: hw,
      height: hh,
      format: 'rgba16float',
      usage: STORAGE_TEX_USAGE,
    });
    const rcOctRes = historyPool.acquire(`${name}.rc-oct`, {
      width: RC_OCT_WIDTH,
      height: RC_OCT_HEIGHT,
      format: 'rgba16float',
      usage: STORAGE_TEX_USAGE,
    });
    const rcShRes = historyPool.acquire(`${name}.rc-sh`, {
      width: RC_SH_WIDTH,
      height: RC_SH_HEIGHT,
      format: 'rgba16float',
      usage: STORAGE_TEX_USAGE,
    });
    slots.gi = giRes.ok ? giRes.value : undefined;
    slots.giGeom = giGeomRes.ok ? giGeomRes.value : undefined;
    slots.refl = rfRes.ok ? rfRes.value : undefined;
    slots.reflMeta = rfMetaRes.ok ? rfMetaRes.value : undefined;
    slots.rcOct = rcOctRes.ok ? rcOctRes.value : undefined;
    slots.rcSh = rcShRes.ok ? rcShRes.value : undefined;
    state.historyValid =
      slots.gi?.historyValid === true &&
      slots.giGeom?.historyValid === true &&
      slots.refl?.historyValid === true &&
      slots.reflMeta?.historyValid === true &&
      hasPrevVp &&
      state.frameIndex >= 3;
    state.rcHistoryValid = slots.rcOct?.historyValid === true && slots.rcSh?.historyValid === true;
  }

  const feature: KernelRenderFeature<KernelStandardPipelineFrame> = {
    name,
    stage,
    install(builder, targets) {
      state.installedSceneScale = clampLumenRenderScale(targets.sceneScale);
      const handlesRes = importLumenHandles(
        builder,
        targets,
        name,
        hdrFormat,
        ensureFrameResources,
        slots,
        scratch,
      );
      if (!handlesRes.ok) return handlesRes;
      const h = handlesRes.value;
      if (h === undefined) return ok(undefined);

      const passRes = addLumenGraphPasses(
        builder,
        name,
        h,
        shaders,
        state,
        (frame, res) => {
          ensureFrameResources(frame);
          packLumenUniforms(
            frame,
            state,
            prevUnjitteredVp,
            prevCamPos,
            invVpScratch,
            invUnjitVpScratch,
            clipToPrevScratch,
            invViewScratch,
            identityMat,
            uboF32,
          );
          return res.writeUniform(uboBytes);
        },
        (frame) => {
          prevUnjitteredVp.set(frame.camera.unjitteredViewProj ?? frame.camera.viewProj);
          prevCamPos[0] = frame.camera.position[0];
          prevCamPos[1] = frame.camera.position[1];
          prevCamPos[2] = frame.camera.position[2];
          hasPrevVp = true;
          state.rcPrevOrigin0[0] = state.rcOrigin0[0];
          state.rcPrevOrigin0[1] = state.rcOrigin0[1];
          state.rcPrevOrigin0[2] = state.rcOrigin0[2];
          state.rcPrevOrigin1[0] = state.rcOrigin1[0];
          state.rcPrevOrigin1[1] = state.rcOrigin1[1];
          state.rcPrevOrigin1[2] = state.rcOrigin1[2];
          state.hasPrevRcOrigin = true;
          state.frameIndex += 1;
        },
      );
      if (!passRes.ok) return passRes;
      targets.setCurrentColor?.(h.outColor);
      return ok(undefined);
    },
  };

  return ok({
    feature,
    setParams(params: LumenHwrtRuntimeParams): void {
      applyLumenRuntimeParams(state, params);
    },
    resetHistory(): void {
      hasPrevVp = false;
      state.historyValid = false;
      state.rcHistoryValid = false;
      state.hasPrevRcOrigin = false;
      historyPool.invalidate(`${name}.gi-history`);
      historyPool.invalidate(`${name}.gi-geom-history`);
      historyPool.invalidate(`${name}.refl-history`);
      historyPool.invalidate(`${name}.refl-meta-history`);
      historyPool.invalidate(`${name}.rc-oct`);
      historyPool.invalidate(`${name}.rc-sh`);
    },
    dispose(): void {
      destroyLumenShaders(assets, shaders);
      destroyProbeScratch(assets, scratch);
      historyPool.release(`${name}.gi-history`);
      historyPool.release(`${name}.gi-geom-history`);
      historyPool.release(`${name}.refl-history`);
      historyPool.release(`${name}.refl-meta-history`);
      historyPool.release(`${name}.rc-oct`);
      historyPool.release(`${name}.rc-sh`);
    },
  });
}
