// Opt-in fast TSR single-pass shading rejection (tsrQuality: 'fast').
// Replaces analyze + moire chain + clamp/measure/reject + resurrection + spatial with one 16x16 pass
// (18x18 GCS LDS tile = 2,592 B, 1 barrier, zero spills) while preserving parallax disocclusion checks,
// exposure-corrected GCS guide history, 3x3 neighborhood shading rejection, and TSR upscaling.
@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var dilated: texture_2d<f32>;
@group(0) @binding(2) var previousGuide: texture_2d<f32>;
@group(0) @binding(3) var previousTemporal: texture_2d<f32>;
@group(0) @binding(4) var coverage: texture_2d<f32>;
@group(0) @binding(5) var dilatedEdgeTex: texture_2d<f32>;
@group(0) @binding(6) var linearSampler: sampler;
@group(0) @binding(7) var<uniform> params: TsrParams;
@group(0) @binding(8) var guideOutput: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var decisionOutput: texture_storage_2d<rgba8unorm, write>;

var<workgroup> frTileGcs: array<vec2<u32>, 324>;

fn frDivMod18(n: u32) -> vec2<i32> {
  let y = (n * 3641u) >> 16u;
  return vec2<i32>(i32(n - y * 18u), i32(y));
}

@compute @workgroup_size(16, 16)
fn tsr_fast_reject(
  @builtin(global_invocation_id) id: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let maxIn = vec2<i32>(params.inputSize) - vec2<i32>(1);
  let exposure = tsrExposure(params.flicker.z);
  let tileOrigin = vec2<i32>(group.xy * 16u) - vec2<i32>(1);

  let p0 = clamp(tileOrigin + frDivMod18(lane), vec2<i32>(0), maxIn);
  let g0 = tsrLinearToGcs(textureLoad(scene, p0, 0).rgb * exposure);
  frTileGcs[lane] = tsrStoreLds4(tsrToH4(vec4<f32>(g0, 0.0)));
  if (lane < 68u) {
    let n1 = lane + 256u;
    let p1 = clamp(tileOrigin + frDivMod18(n1), vec2<i32>(0), maxIn);
    let g1 = tsrLinearToGcs(textureLoad(scene, p1, 0).rgb * exposure);
    frTileGcs[n1] = tsrStoreLds4(tsrToH4(vec4<f32>(g1, 0.0)));
  }
  workgroupBarrier();

  if (any(id.xy >= vec2<u32>(params.inputSize))) { return; }
  let pixel = vec2<i32>(id.xy);
  let lx = i32(local.x) + 1;
  let ly = i32(local.y) + 1;
  let r0 = (ly - 1) * 18;
  let r1 = ly * 18;
  let r2 = (ly + 1) * 18;

  var c = tsrLoadLds4(frTileGcs[u32(r0 + lx - 1)]).rgb;
  var boxLo = c; var boxHi = c; var sum1 = c; var sum2 = c * c;
  c = tsrLoadLds4(frTileGcs[u32(r0 + lx)]).rgb;
  boxLo = min(boxLo, c); boxHi = max(boxHi, c); sum1 += c; sum2 += c * c;
  c = tsrLoadLds4(frTileGcs[u32(r0 + lx + 1)]).rgb;
  boxLo = min(boxLo, c); boxHi = max(boxHi, c); sum1 += c; sum2 += c * c;
  c = tsrLoadLds4(frTileGcs[u32(r1 + lx - 1)]).rgb;
  boxLo = min(boxLo, c); boxHi = max(boxHi, c); sum1 += c; sum2 += c * c;
  let centerH = tsrLoadLds4(frTileGcs[u32(r1 + lx)]).rgb;
  boxLo = min(boxLo, centerH); boxHi = max(boxHi, centerH); sum1 += centerH; sum2 += centerH * centerH;
  c = tsrLoadLds4(frTileGcs[u32(r1 + lx + 1)]).rgb;
  boxLo = min(boxLo, c); boxHi = max(boxHi, c); sum1 += c; sum2 += c * c;
  c = tsrLoadLds4(frTileGcs[u32(r2 + lx - 1)]).rgb;
  boxLo = min(boxLo, c); boxHi = max(boxHi, c); sum1 += c; sum2 += c * c;
  c = tsrLoadLds4(frTileGcs[u32(r2 + lx)]).rgb;
  boxLo = min(boxLo, c); boxHi = max(boxHi, c); sum1 += c; sum2 += c * c;
  c = tsrLoadLds4(frTileGcs[u32(r2 + lx + 1)]).rgb;
  boxLo = min(boxLo, c); boxHi = max(boxHi, c); sum1 += c; sum2 += c * c;

  let centerGcs = vec3<f32>(centerH);
  let lo = vec3<f32>(boxLo);
  let hi = vec3<f32>(boxHi);
  let mean = vec3<f32>(sum1) * (1.0 / 9.0);
  let sigma = sqrt(max(vec3<f32>(sum2) * (1.0 / 9.0) - mean * mean, vec3<f32>(0.0)));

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
    let prevGuideUv = clamp(
      previousUv * params.previousInputSize * invGuide,
      0.5 * invGuide,
      (params.previousInputSize - 0.5) * invGuide,
    );
    reprojectedGuide = textureSampleLevel(previousGuide, linearSampler, prevGuideUv, 0.0);
  }
  let historyExposureRatio = tsrExposureRatio(params.flicker.z, params.flicker.w);
  let oldGuide = tsrCorrectGcsExposure(reprojectedGuide.rgb, historyExposureRatio);

  let pad = max(sigma * 0.25, vec3<f32>(0.008));
  let clampedHist = clamp(oldGuide, lo - pad, hi + pad);
  let clampDist = abs(oldGuide - clampedHist);
  let maxDist = max(clampDist.x, max(clampDist.y, clampDist.z));
  let boxSpan = hi - lo;
  let maxSpan = max(boxSpan.x, max(boxSpan.y, boxSpan.z));
  let disagreement = saturate(maxDist / max(maxSpan * 0.5 + 0.02, 0.03));
  let lfr = select(0.0, saturate(1.0 - disagreement), valid);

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
  let guide = tsrLinearToGcs(tsrRemovePerceptionAdd(
    exposedInput * blendFinal - exposedHistory * (blendFinal - 1.0)));

  textureStore(guideOutput, pixel, vec4<f32>(guide, velocityEdge));
  textureStore(decisionOutput, pixel, vec4<f32>(lfr, disableClamp, 1.0 - increaseValidity, 0.0));
}
