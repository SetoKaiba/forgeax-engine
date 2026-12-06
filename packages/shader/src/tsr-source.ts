import temporal from './scene-temporal.wgsl?raw';
import { SCENE_VELOCITY_RECONSTRUCTION_WGSL } from './scene-velocity-source';
import analyze from './tsr-analyze.wgsl?raw';
import analyzeCommon from './tsr-analyze-common.wgsl?raw';
import clamp from './tsr-clamp.wgsl?raw';
import clampMeasure from './tsr-clamp-measure.wgsl?raw';
import common from './tsr-common.wgsl?raw';
import dilate from './tsr-dilate.wgsl?raw';
import dilateCommon from './tsr-dilate-common.wgsl?raw';
import fastReject from './tsr-fast-reject.wgsl?raw';
import flickerLuma from './tsr-flicker-luma.wgsl?raw';
import fullscreen from './tsr-fullscreen.wgsl?raw';
import measure from './tsr-measure.wgsl?raw';
import moire from './tsr-moire.wgsl?raw';
import moireClamp from './tsr-moire-clamp.wgsl?raw';
import moireClampMeasure from './tsr-moire-clamp-measure.wgsl?raw';
import moireCommon from './tsr-moire-common.wgsl?raw';
import moireHistory from './tsr-moire-history.wgsl?raw';
import moireMeasure from './tsr-moire-measure.wgsl?raw';
import moireUpdate from './tsr-moire-update.wgsl?raw';
import moireUpdateHistory from './tsr-moire-update-history.wgsl?raw';
import opaque from './tsr-opaque.wgsl?raw';
import reconstruct from './tsr-reconstruct.wgsl?raw';
import reconstructCommon from './tsr-reconstruct-common.wgsl?raw';
import reconstructLean from './tsr-reconstruct-lean.wgsl?raw';
import reject from './tsr-reject.wgsl?raw';
import rejectCommon from './tsr-reject-common.wgsl?raw';
import rejectFused from './tsr-reject-fused.wgsl?raw';
import resolve from './tsr-resolve.wgsl?raw';
import resolveCommon from './tsr-resolve-common.wgsl?raw';
import resurrectClamp from './tsr-resurrect-clamp.wgsl?raw';
import resurrectClampMeasure from './tsr-resurrect-clamp-measure.wgsl?raw';
import resurrectCommon from './tsr-resurrect-common.wgsl?raw';
import resurrectGuide from './tsr-resurrect-guide.wgsl?raw';
import resurrectMeasure from './tsr-resurrect-measure.wgsl?raw';
import spatial from './tsr-spatial.wgsl?raw';
import spatialCommon from './tsr-spatial-common.wgsl?raw';

const tsrCommonF32Prelude = /* wgsl */ `// TSR_PRECISION_F32
alias TsrH = f32;
alias TsrH2 = vec2<f32>;
alias TsrH3 = vec3<f32>;
alias TsrH4 = vec4<f32>;
fn tsrToH(v: f32) -> f32 { return v; }
fn tsrToH2(v: vec2<f32>) -> vec2<f32> { return v; }
fn tsrToH3(v: vec3<f32>) -> vec3<f32> { return v; }
fn tsrToH4(v: vec4<f32>) -> vec4<f32> { return v; }
fn tsrFastClampH3(x: vec3<f32>, low: vec3<f32>, high: vec3<f32>) -> vec3<f32> { return min(max(x, low), high); }
fn tsrMedian3H2(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> vec2<f32> { return max(min(a, b), min(max(a, b), c)); }
fn tsrMedian3H4(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>) -> vec4<f32> { return max(min(a, b), min(max(a, b), c)); }
`;

const tsrCommonF16Prelude = /* wgsl */ `enable f16;
// TSR_PRECISION_F16
alias TsrH = f16;
alias TsrH2 = vec2<f16>;
alias TsrH3 = vec3<f16>;
alias TsrH4 = vec4<f16>;
fn tsrToH(v: f32) -> f16 { return f16(clamp(v, -65504.0, 65504.0)); }
fn tsrToH2(v: vec2<f32>) -> vec2<f16> { return vec2<f16>(clamp(v, vec2<f32>(-65504.0), vec2<f32>(65504.0))); }
fn tsrToH3(v: vec3<f32>) -> vec3<f16> { return vec3<f16>(clamp(v, vec3<f32>(-65504.0), vec3<f32>(65504.0))); }
fn tsrToH4(v: vec4<f32>) -> vec4<f16> { return vec4<f16>(clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0))); }
fn tsrFastClampH3(x: vec3<f16>, low: vec3<f16>, high: vec3<f16>) -> vec3<f16> { return min(max(x, low), high); }
fn tsrMedian3H2(a: vec2<f16>, b: vec2<f16>, c: vec2<f16>) -> vec2<f16> { return max(min(a, b), min(max(a, b), c)); }
fn tsrMedian3H4(a: vec4<f16>, b: vec4<f16>, c: vec4<f16>) -> vec4<f16> { return max(min(a, b), min(max(a, b), c)); }
`;

const tsrLdsF32Prelude = /* wgsl */ `// TSR_LDS_F32
fn tsrStoreLds2(v: vec2<f32>) -> u32 { return pack2x16float(v); }
fn tsrLoadLds2(p: u32) -> vec2<f32> { return unpack2x16float(p); }
fn tsrStoreLds4(v: vec4<f32>) -> vec2<u32> { return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw)); }
fn tsrLoadLds4(p: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(p.x), unpack2x16float(p.y)); }
`;

const tsrLdsF16Prelude = /* wgsl */ `// TSR_LDS_F16
fn tsrStoreLds2(v: vec2<f16>) -> u32 { return bitcast<u32>(v); }
fn tsrLoadLds2(p: u32) -> vec2<f16> { return bitcast<vec2<f16>>(p); }
fn tsrStoreLds4(v: vec4<f16>) -> vec2<u32> { return vec2<u32>(bitcast<u32>(v.xy), bitcast<u32>(v.zw)); }
fn tsrLoadLds4(p: vec2<u32>) -> vec4<f16> { return vec4<f16>(bitcast<vec2<f16>>(p.x), bitcast<vec2<f16>>(p.y)); }
`;

/** Transform a precision-tagged TSR compute WGSL module to native f16 math & zero-cost bitcast LDS. */
export function tsrFloat16Source(code: string): string {
  if (!code.startsWith(tsrCommonF32Prelude)) return code;
  const swapped = tsrCommonF16Prelude + code.slice(tsrCommonF32Prelude.length);
  return swapped.includes(tsrLdsF32Prelude)
    ? swapped.replace(tsrLdsF32Prelude, tsrLdsF16Prelude)
    : swapped;
}

// Reuse the sole temporal-v1 decoder. The module marker is composition metadata.
const sceneData = temporal.replace(/^#define_import_path.*$/gm, '');

const loadedTemporal = `
fn loadSceneTemporal(pixel : vec2<i32>) -> vec4<f32> { return textureLoad(sceneTemporal, pixel, 0); }
fn tsrClosestSceneTemporalAt(center : vec2<i32>, radius : i32) -> TsrGeometry {
  return tsrClosestTemporalAt(sceneTemporal, center, radius);
}
`;

const velocityTemporal = `
@group(0) @binding(17) var velocityDepth : texture_depth_2d;
@group(0) @binding(18) var<uniform> velocityView : View;
fn loadSceneTemporal(pixel : vec2<i32>) -> vec4<f32> {
  return sceneTemporalFromVelocity(pixel, velocityDepth, sceneTemporal, velocityView);
}
fn tsrClosestSceneTemporalAt(center : vec2<i32>, radius : i32) -> TsrGeometry {
  let closest = closestSceneVelocity(center, radius, velocityDepth, sceneTemporal, velocityView);
  return TsrGeometry(closest.packed, closest.depthEdge);
}
`;

const closestScene = `
fn tsrClosestSceneTemporal(uv : vec2<f32>, radius : i32) -> TsrGeometry {
  return tsrClosestSceneTemporalAt(tsrPixel(uv, textureDimensions(sceneTemporal)), radius);
}
`;

function tsrFragmentStage(
  textures: readonly string[],
  entry: string,
  ret: string,
  body: string,
  helpers = '',
): string {
  const bindings = textures
    .map((name, i) => `@group(0) @binding(${i}) var ${name}: texture_2d<f32>;`)
    .concat(
      `@group(0) @binding(${textures.length}) var linearSampler: sampler;`,
      `@group(0) @binding(${textures.length + 1}) var<uniform> params: TsrParams;`,
    )
    .join('\n');
  return `${fullscreen}${bindings}\n${helpers}\n@fragment\nfn ${entry}(@builtin(position) position: vec4<f32>) -> ${ret} {\n${body}\n}\n`;
}

const analyzeFragment = tsrFragmentStage(
  [
    'scene',
    'dilated',
    'previousGuide',
    'previousMoire',
    'previousTemporal',
    'coverage',
    'dilatedEdgeTex',
  ],
  'tsr_analyze_fragment',
  'TsrAnalysisResult',
  '  return tsrAnalyze(vec2<i32>(position.xy), vec2<i32>(0));',
  `fn tsrAnalyzeDilatedMotion(p: vec2<i32>, origin: vec2<i32>) -> vec2<f32> {
  return textureLoad(dilated, clamp(p, vec2<i32>(0), vec2<i32>(params.inputSize) - 1), 0).xy;
}`,
);
const dilateFragment = tsrFragmentStage(
  ['sceneTemporal'],
  'tsr_dilate_fragment',
  'TsrDilateResult',
  '  return tsrDilate(vec2<i32>(position.xy), vec2<i32>(0));',
  `fn tsrDilateSample(p: vec2<i32>, origin: vec2<i32>) -> vec4<f32> {
  return loadSceneTemporal(clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(sceneTemporal)) - 1));
}
fn tsrDilateZSample(p: vec2<i32>, origin: vec2<i32>) -> f32 {
  return tsrDeviceZ(tsrDilateSample(p, origin));
}`,
);
const reconstructFragment = tsrFragmentStage(
  [
    'scene',
    'dilated',
    'previousColor',
    'previousTemporal',
    'previousMetadata',
    'decision',
    'secondary',
    'coverage',
    'spatial',
    'resurrectedColor',
    'resurrectedMetadata',
    'dilatedEdge',
  ],
  'tsr_reconstruct_fragment',
  'TsrReconstructionResult',
  `  return tsrReconstruct(tsrReconstructionInput(vec2<u32>(position.xy), textureDimensions(previousColor)),
    textureDimensions(previousColor), vec2<i32>(0), vec2<i32>(0), vec2<i32>(0), false);`,
  `fn tsrCachedScene(p: vec2<i32>, origin: vec2<i32>) -> vec4<f32> {
  return textureLoad(scene, p, 0);
}
fn tsrLoadInputDecision(p: vec2<i32>) -> vec4<f32> { return textureLoad(decision, p, 0); }
fn tsrLoadInputDilated(p: vec2<i32>) -> vec4<f32> { return textureLoad(dilated, p, 0); }
fn tsrLoadInputDilatedEdgeB(p: vec2<i32>) -> f32 { return textureLoad(dilatedEdge, p, 0).b; }
fn tsrLoadInputSpatial(p: vec2<i32>) -> vec4<f32> { return textureLoad(spatial, p, 0); }
fn tsrCoverageGeometry(center: vec2<i32>, radius: i32, origin: vec2<i32>, column: u32) -> TsrGeometry {
  return tsrClosestTemporalAt(coverage, center, radius);
}
fn tsrSecondaryReactive(center: vec2<i32>, origin: vec2<i32>, cached: bool) -> f32 {
  let extent = vec2<i32>(textureDimensions(secondary));
  var reactive = 0.0;
  for (var y = -3; y <= 3; y++) {
    for (var x = -3; x <= 3; x++) {
      let p = clamp(center + vec2<i32>(x, y), vec2<i32>(0), extent - 1);
      reactive = max(reactive, textureLoad(secondary, p, 0).r);
    }
  }
  return reactive;
}`,
);
const clampFragment = tsrFragmentStage(
  ['tsrInput', 'tsrHistory'],
  'tsr_clamp_fragment',
  'TsrClampResult',
  '  let p = vec2<i32>(position.xy);\n  return tsrClamp(tsrInput, tsrHistory, p);',
);
const measureFragment = tsrFragmentStage(
  ['tsrInput', 'tsrClampedInput', 'tsrClampedHistory', 'tsrMoireError'],
  'tsr_measure_fragment',
  'TsrMeasureResult',
  '  let p = vec2<i32>(position.xy);\n  return tsrMeasure(tsrInput, tsrClampedInput, tsrClampedHistory, tsrLoadIn(tsrMoireError, p).r, p);',
);
const rejectFragment = tsrFragmentStage(
  [
    'tsrInput',
    'tsrHistory',
    'tsrRaw',
    'tsrDelta',
    'tsrDecimate',
    'tsrResurrected',
    'tsrResurrectedRaw',
    'tsrResurrectedDelta',
  ],
  'tsr_reject_fragment',
  'TsrRejectResult',
  `  let p = vec2<i32>(position.xy);
  return tsrReject(tsrInput, tsrHistory, tsrRaw, tsrDelta, tsrDecimate, tsrResurrected,
    tsrResurrectedRaw, tsrResurrectedDelta, p);`,
);
const resurrectClampFragment = tsrFragmentStage(
  ['tsrInput', 'tsrHistory', 'tsrClampEnergy'],
  'tsr_clamp_fragment',
  'TsrClampResult',
  '  let p = vec2<i32>(position.xy);\n  return tsrClamp(tsrInput, tsrHistory, p);',
);
const resurrectMeasureFragment = tsrFragmentStage(
  ['tsrInput', 'tsrClampedInput', 'tsrClampedHistory', 'tsrClampEnergy'],
  'tsr_resurrect_measure_fragment',
  'TsrMeasureResult',
  '  let p = vec2<i32>(position.xy);\n  return tsrMeasure(tsrInput, tsrClampedInput, tsrClampedHistory, 0.0, p);',
);
const resurrectGuideFragment = tsrFragmentStage(
  ['dilated', 'resurrectionGuide'],
  'tsr_resurrect_guide_fragment',
  '@location(0) vec4<f32>',
  '  return tsrResurrectGuide(vec2<i32>(position.xy));',
);
const spatialFragment = tsrFragmentStage(
  ['tsrScene', 'tsrDecision'],
  'tsr_spatial_fragment',
  '@location(0) vec4<f32>',
  '  return tsrSpatial(vec2<i32>(position.xy));',
);
const resolveFragment = tsrFragmentStage(
  ['tsrHistory'],
  'tsr_resolve_fragment',
  '@location(0) vec4<f32>',
  '  return tsrResolveHistory(vec2<i32>(position.xy));',
);
const flickerLumaFragment = tsrFragmentStage(
  ['tsrScene'],
  'tsr_flicker_luma_fragment',
  '@location(0) vec4<f32>',
  '  let exposure = tsrExposure(params.flicker.z);\n  return vec4<f32>(tsrFlickerLuma(textureLoad(tsrScene, vec2<i32>(position.xy), 0).rgb * exposure), 0.0, 0.0, 0.0);',
);
const moireClampFragment = tsrFragmentStage(
  ['moireInputTex', 'moireHistoryTex', 'moireOpaqueTex'],
  'tsr_moire_clamp_fragment',
  '@location(0) vec4<f32>',
  '  return tsrMoireClamp(moireInputTex, moireHistoryTex, moireOpaqueTex, vec2<i32>(position.xy));',
);
const moireMeasureFragment = tsrFragmentStage(
  ['moireFieldTex'],
  'tsr_moire_measure_fragment',
  '@location(0) vec4<f32>',
  '  return tsrMoireMeasure(moireFieldTex, vec2<i32>(position.xy));',
);
const moireUpdateFragment = tsrFragmentStage(
  ['moireRawTex', 'moireFieldTex', 'moireHistoryTex'],
  'tsr_moire_update_fragment',
  '@location(0) vec4<f32>',
  '  return tsrMoireUpdate(moireRawTex, moireFieldTex, moireHistoryTex, vec2<i32>(position.xy));',
);
const moireHistoryFragment = tsrFragmentStage(
  ['moireUpdateTex', 'moireFieldTex', 'moirePreviousTex', 'moireGuideTex', 'moireEdgeTex'],
  'tsr_moire_history_fragment',
  'TsrMoireHistoryResult',
  '  return tsrMoireHistory(moireUpdateTex, moireFieldTex, moirePreviousTex, moireGuideTex, moireEdgeTex,\n    vec2<i32>(position.xy));',
);
const fastRejectFragment = tsrFragmentStage(
  ['scene', 'dilated', 'previousGuide', 'previousTemporal', 'coverage', 'dilatedEdgeTex'],
  'tsr_fast_reject_fragment',
  'TsrFastRejectResult',
  `  let pixel = vec2<i32>(position.xy);
  let maxIn = vec2<i32>(params.inputSize) - vec2<i32>(1);
  let exposure = tsrExposure(params.flicker.z);
  var boxLo = vec3<f32>(1e30);
  var boxHi = vec3<f32>(-1e30);
  var sum1 = vec3<f32>(0.0);
  var sum2 = vec3<f32>(0.0);
  var centerGcs = vec3<f32>(0.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let p = clamp(pixel + vec2<i32>(x, y), vec2<i32>(0), maxIn);
      let g = tsrLinearToGcs(textureLoad(scene, p, 0).rgb * exposure);
      boxLo = min(boxLo, g);
      boxHi = max(boxHi, g);
      sum1 += g;
      sum2 += g * g;
      if (x == 0 && y == 0) { centerGcs = g; }
    }
  }
  let mean = sum1 * (1.0 / 9.0);
  let sigma = sqrt(max(sum2 * (1.0 / 9.0) - mean * mean, vec3<f32>(0.0)));
  let uv = (vec2<f32>(pixel) + 0.5) / params.inputSize;
  let currentUv = uv + params.jitter;
  let dilatedTuple = textureLoad(dilated, pixel, 0);
  let dilatedEdge = textureLoad(dilatedEdgeTex, pixel, 0);
  let inputGeometry = TsrGeometry(dilatedTuple, dilatedEdge.b > 0.5);
  var geometry = inputGeometry;
  if (params.hasCoverage != 0u) {
    let ratio = vec2<f32>(textureDimensions(coverage)) / params.inputSize;
    let scale = max(ratio.x, ratio.y);
    let radius = min(3, i32(ceil(scale))) + i32(ceil(max(scale - 1.0, 0.0) * 0.5));
    let full = tsrClosestTemporal(coverage, currentUv, radius);
    if (full.packed.z >= 0.0) { geometry = full; }
    if (inputGeometry.packed.z >= 0.0 && inputGeometry.packed.w >= 1.0) { geometry = inputGeometry; }
  }
  let temporal = unpackSceneTemporalV1(geometry.packed);
  let dilatedPrev = params.resurrection.z != 0u;
  let prevTexSize = vec2<f32>(textureDimensions(previousTemporal));
  let prevExtentF = select(prevTexSize, max(params.previousInputSize, vec2<f32>(1.0)), dilatedPrev);
  let velScaleF = select(prevTexSize, params.outputSize, dilatedPrev);
  let prevJitter = select(vec2<f32>(0.0), params.previousJitter, dilatedPrev);
  let reprojection = tsrReproject(temporal, previousTemporal, uv, temporal.motionUv,
    params.depthModel, params.clipToPrevClip, params.rotationalClipToPrevClip, params.projectionZ, geometry.depthEdge,
    prevJitter, prevExtentF, velScaleF);
  let previousUv = uv - reprojection.motionUv;
  let valid = params.historyValid != 0u && params.analysisValid != 0u && reprojection.matches;
  var reprojectedGuide = vec4<f32>(0.0);
  if (params.analysisValid != 0u) {
    let guideSize = vec2<f32>(textureDimensions(previousGuide));
    let invGuide = 1.0 / guideSize;
    let prevGuideUv = clamp(previousUv * params.previousInputSize * invGuide, 0.5 * invGuide, (params.previousInputSize - 0.5) * invGuide);
    reprojectedGuide = textureSampleLevel(previousGuide, linearSampler, prevGuideUv, 0.0);
  }
  let oldGuide = tsrCorrectGcsExposure(reprojectedGuide.rgb, tsrExposureRatio(params.flicker.z, params.flicker.w));
  let pad = max(sigma * 0.25, vec3<f32>(0.008));
  let clampDist = abs(oldGuide - clamp(oldGuide, boxLo - pad, boxHi + pad));
  let maxDist = max(clampDist.x, max(clampDist.y, clampDist.z));
  let boxSpan = boxHi - boxLo;
  let maxSpan = max(boxSpan.x, max(boxSpan.y, boxSpan.z));
  let lfr = select(0.0, saturate(1.0 - saturate(maxDist / max(maxSpan * 0.5 + 0.02, 0.03))), valid);
  let isStatic = 1.0 - dilatedEdge.a;
  let velocityEdge = select(1.0, dilatedEdge.r, dilatedEdge.g > 0.5);
  let historyUncertainty = select(0.0, reprojectedGuide.a, valid);
  let clampBlend = saturate(lfr * 2.0 - 1.0);
  let disableClamp = select(0.0, clampBlend * min(velocityEdge, historyUncertainty) * isStatic, valid);
  let increaseValidity = select(0.0, clampBlend, valid);
  let ratio = params.inputSize.x / params.outputSize.x;
  let theoric = 1.0 / (1.0 + TSR_HISTORY_SAMPLE_COUNT / (ratio * ratio));
  let total = select(saturate(1.0 - lfr * 4.0), 1.0, !valid);
  let blendFinal = max(max(theoric, 1.0 - lfr), total);
  let exposedInput = tsrAddPerceptionAdd(tsrGcsToLinear(centerGcs));
  let exposedHistory = tsrAddPerceptionAdd(tsrGcsToLinear(oldGuide));
  let guide = tsrLinearToGcs(tsrRemovePerceptionAdd(exposedInput * blendFinal - exposedHistory * (blendFinal - 1.0)));
  return TsrFastRejectResult(vec4<f32>(guide, velocityEdge), vec4<f32>(lfr, disableClamp, 1.0 - increaseValidity, 0.0));`,
  `struct TsrFastRejectResult {
  @location(0) guide: vec4<f32>,
  @location(1) decision: vec4<f32>,
};`,
);
const opaqueFragment = `// UE 5.8.1 TSRMeasureFlickeringLuma: pre-fog/pre-translucency exposed GLuma in rgba8unorm.
@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var<uniform> opaqueParams: vec4<f32>;
@fragment
fn tsr_measure_opaque_fragment(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let exposure = tsrExposure(opaqueParams.x);
  let gluma = tsrFlickerLuma(textureLoad(scene, vec2<i32>(position.xy), 0).rgb * exposure);
  return vec4<f32>(gluma, 0.0, 0.0, 1.0);
}
`;

function tsrSource(stage: string, logic: string, velocity: boolean): string {
  return [
    velocity ? SCENE_VELOCITY_RECONSTRUCTION_WGSL : sceneData,
    common,
    velocity
      ? stage.replace('var sceneTemporal: texture_2d<f32>;', 'var sceneTemporal: texture_2d<u32>;')
      : stage,
    velocity ? velocityTemporal : loadedTemporal,
    closestScene,
    logic,
  ].join('\n');
}

// Analysis reads the dilated tuples and previous-frame textures, never the raw scene tuple source.
const analysisSource = (stage: string) => [sceneData, common, stage, analyzeCommon].join('\n');
const noHalfOutput = /* wgsl */ `
fn tsrPublishHalf(pixel: vec2<u32>, lane: u32, size: vec2<u32>, color: vec4<f32>) {}
`;

const halfOutput = /* wgsl */ `
@group(0) @binding(17) var halfColorOutput: texture_storage_2d<rgba16float, write>;
// Quantize each lane to match a separate read of the resolved FP16 color.
// Clamped lanes compute the border pixel to fill the last 2x2 footprint.
var<workgroup> tileColor: array<vec2<u32>, 64>;
fn tsrPublishHalf(pixel: vec2<u32>, lane: u32, size: vec2<u32>, color: vec4<f32>) {
  tileColor[lane] = vec2<u32>(pack2x16float(color.xy), pack2x16float(color.zw));
  workgroupBarrier();
  if (all(pixel < size) && all(pixel % 2u == vec2<u32>(0u))) {
    let a = tileColor[lane];
    let b = tileColor[lane + 1u];
    let c = tileColor[lane + 8u];
    let d = tileColor[lane + 9u];
    let xy = (unpack2x16float(a.x) + unpack2x16float(b.x) + unpack2x16float(c.x) + unpack2x16float(d.x)) * 0.25;
    let zw = (unpack2x16float(a.y) + unpack2x16float(b.y) + unpack2x16float(c.y) + unpack2x16float(d.y)) * 0.25;
    textureStore(halfColorOutput, vec2<i32>(pixel / 2u), vec4<f32>(xy, zw));
  }
}
`;

const halfOutputLean = /* wgsl */ `
@group(0) @binding(16) var halfColorOutput: texture_storage_2d<rgba16float, write>;
var<workgroup> tileColor: array<vec2<u32>, 128>;
fn tsrPublishHalf(pixel: vec2<u32>, lane: u32, size: vec2<u32>, color: vec4<f32>) {
  tileColor[lane] = vec2<u32>(pack2x16float(color.xy), pack2x16float(color.zw));
  workgroupBarrier();
  if (all(pixel < size) && all(pixel % 2u == vec2<u32>(0u))) {
    let a = tileColor[lane];
    let b = tileColor[lane + 1u];
    let c = tileColor[lane + 16u];
    let d = tileColor[lane + 17u];
    let xy = (unpack2x16float(a.x) + unpack2x16float(b.x) + unpack2x16float(c.x) + unpack2x16float(d.x)) * 0.25;
    let zw = (unpack2x16float(a.y) + unpack2x16float(b.y) + unpack2x16float(c.y) + unpack2x16float(d.y)) * 0.25;
    textureStore(halfColorOutput, vec2<i32>(pixel / 2u), vec4<f32>(xy, zw));
  }
}
`;

const fullReconstructCaps = /* wgsl */ `
const TSR_RECONSTRUCT_HAS_COVERAGE: bool = true;
const TSR_RECONSTRUCT_HAS_SECONDARY: bool = true;
`;

const leanReconstructCaps = /* wgsl */ `
const TSR_RECONSTRUCT_HAS_COVERAGE: bool = false;
const TSR_RECONSTRUCT_HAS_SECONDARY: bool = false;
`;

// The half-output program needs every lane to reach the box filter barrier.
const guardedReconstruct = reconstruct.replace(
  '// TSR_RECONSTRUCTION_EDGE_GUARD',
  'if (!inside) { return; }',
);
const guardedReconstructLean = reconstructLean.replace(
  '// TSR_RECONSTRUCTION_EDGE_GUARD',
  'if (!inside) { return; }',
);

export const TSR_ANALYZE_WGSL = analysisSource(analyze);
export const TSR_DILATE_WGSL = tsrSource(dilate, dilateCommon, false);
export const TSR_DILATE_VELOCITY_WGSL = tsrSource(dilate, dilateCommon, true);
export const TSR_DILATE_FRAGMENT_WGSL = tsrSource(dilateFragment, dilateCommon, false);
export const TSR_DILATE_FRAGMENT_VELOCITY_WGSL = tsrSource(dilateFragment, dilateCommon, true);
// Reconstruct consumes pre-dilated tuples from tsr-dilate, never raw scene velocity.
const reconstructSource = (stage: string, caps = fullReconstructCaps, compute = true) =>
  [
    tsrCommonF32Prelude,
    ...(compute ? [tsrLdsF32Prelude] : []),
    sceneData,
    common,
    caps,
    stage,
    reconstructCommon,
  ].join('\n');
export const TSR_RECONSTRUCT_WGSL = reconstructSource(noHalfOutput + guardedReconstruct);
export const TSR_RECONSTRUCT_HALF_WGSL = reconstructSource(halfOutput + reconstruct);
export const TSR_RECONSTRUCT_LEAN_WGSL = reconstructSource(
  noHalfOutput + guardedReconstructLean,
  leanReconstructCaps,
);
export const TSR_RECONSTRUCT_LEAN_HALF_WGSL = reconstructSource(
  halfOutputLean + reconstructLean,
  leanReconstructCaps,
);
export const TSR_OPAQUE_WGSL = `${sceneData}\n${common}\n${opaque}`;
export const TSR_ANALYZE_FRAGMENT_WGSL = analysisSource(analyzeFragment);
export const TSR_RECONSTRUCT_FRAGMENT_WGSL = reconstructSource(
  reconstructFragment,
  fullReconstructCaps,
  false,
);
// Shading rejection stages read only their declared input-resolution textures.
const rejectionSource = (stage: string, compute = true) =>
  [
    ...(compute ? [tsrCommonF32Prelude, tsrLdsF32Prelude] : []),
    sceneData,
    common,
    stage,
    rejectCommon,
  ].join('\n');
export const TSR_CLAMP_WGSL = rejectionSource(clamp);
export const TSR_CLAMP_MEASURE_WGSL = rejectionSource(clampMeasure);
export const TSR_MEASURE_WGSL = rejectionSource(measure);
export const TSR_REJECT_WGSL = rejectionSource(reject);
export const TSR_REJECT_FUSED_WGSL = rejectionSource(rejectFused);
export const TSR_CLAMP_FRAGMENT_WGSL = rejectionSource(clampFragment, false);
export const TSR_MEASURE_FRAGMENT_WGSL = rejectionSource(measureFragment, false);
export const TSR_REJECT_FRAGMENT_WGSL = rejectionSource(rejectFragment, false);
// Fast quality single-pass shading rejection (opt-in tsrQuality: 'fast').
export const TSR_FAST_REJECT_WGSL = [
  tsrCommonF32Prelude,
  tsrLdsF32Prelude,
  sceneData,
  common,
  fastReject,
].join('\n');
export const TSR_FAST_REJECT_FRAGMENT_WGSL = [sceneData, common, fastRejectFragment].join('\n');
// The resurrected guide is clamped with clampEnergy tile-ballot early-out and measured without flicker error.
export const TSR_RESURRECT_CLAMP_WGSL = rejectionSource(resurrectClamp);
export const TSR_RESURRECT_CLAMP_MEASURE_WGSL = rejectionSource(resurrectClampMeasure);
export const TSR_RESURRECT_CLAMP_FRAGMENT_WGSL = rejectionSource(resurrectClampFragment, false);
export const TSR_RESURRECT_MEASURE_WGSL = rejectionSource(resurrectMeasure);
export const TSR_RESURRECT_MEASURE_FRAGMENT_WGSL = rejectionSource(resurrectMeasureFragment, false);
// UE DecimateHistory resurrection reprojection of the persistent snapshot guide.
const resurrectSource = (stage: string) => [sceneData, common, stage, resurrectCommon].join('\n');
export const TSR_RESURRECT_GUIDE_WGSL = resurrectSource(resurrectGuide);
export const TSR_RESURRECT_GUIDE_FRAGMENT_WGSL = resurrectSource(resurrectGuideFragment);
// UE TSRSpatialAntiAliasing reads scene color and the reject decision at the input lattice.
const spatialSource = (stage: string) => [sceneData, common, stage, spatialCommon].join('\n');
export const TSR_SPATIAL_WGSL = spatialSource(spatial);
export const TSR_SPATIAL_FRAGMENT_WGSL = spatialSource(spatialFragment);
// UE TSRResolveHistory downsamples the history to the output lattice.
const resolveSource = (stage: string) => [sceneData, common, stage, resolveCommon].join('\n');
export const TSR_RESOLVE_WGSL = resolveSource(resolve);
export const TSR_RESOLVE_FRAGMENT_WGSL = resolveSource(resolveFragment);
// UE MeasureFlickeringLuma reads scene color at the input lattice.
const flickerLumaSource = (stage: string) => [sceneData, common, stage].join('\n');
export const TSR_FLICKER_LUMA_WGSL = flickerLumaSource(flickerLuma);
export const TSR_FLICKER_LUMA_FRAGMENT_WGSL = flickerLumaSource(flickerLumaFragment);
// UE ComputeMoireError: fused 2-stage compute + multi-pass raster fallback.
const moireSource = (stage: string, compute = true) =>
  [
    ...(compute ? [tsrCommonF32Prelude, tsrLdsF32Prelude] : []),
    sceneData,
    common,
    stage,
    rejectCommon,
    moireCommon,
  ].join('\n');
export const TSR_MOIRE_WGSL = moireSource(moire);
export const TSR_MOIRE_CLAMP_WGSL = moireSource(moireClamp);
export const TSR_MOIRE_CLAMP_MEASURE_WGSL = moireSource(moireClampMeasure);
export const TSR_MOIRE_MEASURE_WGSL = moireSource(moireMeasure);
export const TSR_MOIRE_UPDATE_WGSL = moireSource(moireUpdate);
export const TSR_MOIRE_UPDATE_HISTORY_WGSL = moireSource(moireUpdateHistory);
export const TSR_MOIRE_HISTORY_WGSL = moireSource(moireHistory);
export const TSR_MOIRE_CLAMP_FRAGMENT_WGSL = moireSource(moireClampFragment, false);
export const TSR_MOIRE_MEASURE_FRAGMENT_WGSL = moireSource(moireMeasureFragment, false);
export const TSR_MOIRE_UPDATE_FRAGMENT_WGSL = moireSource(moireUpdateFragment, false);
export const TSR_MOIRE_HISTORY_FRAGMENT_WGSL = moireSource(moireHistoryFragment, false);
export const TSR_OPAQUE_FRAGMENT_WGSL = `${sceneData}\n${common}\n${fullscreen}\n${opaqueFragment}`;

export const TSR_RECONSTRUCT_VELOCITY_WGSL = TSR_RECONSTRUCT_WGSL;
export const TSR_RECONSTRUCT_HALF_VELOCITY_WGSL = TSR_RECONSTRUCT_HALF_WGSL;
export const TSR_RECONSTRUCT_FRAGMENT_VELOCITY_WGSL = TSR_RECONSTRUCT_FRAGMENT_WGSL;
