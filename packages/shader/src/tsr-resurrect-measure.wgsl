// Ultra-lean 20x20 LDS compute UE 5.8.1 MeasureRejection for resurrected history (moireError = 0).
// Exact 24x24 clampEnergy ballot skips non-rejected tiles (zero false negatives since
// reject < 0.5 requires clampedEnergy > TSR_QUANTIZATION_ERROR within +-4 px).
@group(0) @binding(0) var tsrInput: texture_2d<f32>;
@group(0) @binding(1) var tsrClampedInput: texture_2d<f32>;
@group(0) @binding(2) var tsrClampedHistory: texture_2d<f32>;
@group(0) @binding(3) var tsrClampEnergy: texture_2d<f32>;
@group(0) @binding(4) var linearSampler: sampler;
@group(0) @binding(5) var<uniform> params: TsrParams;
@group(0) @binding(6) var rawEnergy: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var rawDelta: texture_storage_2d<rgba16float, write>;

var<workgroup> rrmTileA: array<vec2<u32>, 400>;
var<workgroup> rrmTileB: array<vec2<u32>, 400>;
var<workgroup> rrmTileD: array<u32, 400>;
var<workgroup> rrmAnyNeed: atomic<u32>;
var<workgroup> rrmDoWork: u32;

fn rrmPack3(v: vec3<f32>) -> vec2<u32> {
  return vec2<u32>(pack2x16float(v.xy), pack2x16float(vec2<f32>(v.z, 0.0)));
}
fn rrmUnpack3(p: vec2<u32>) -> vec3<f32> {
  return vec3<f32>(unpack2x16float(p.x), unpack2x16float(p.y).x);
}
fn rrmPack111110(v: vec3<f32>) -> u32 {
  let c = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
  return u32(round(c.x * 2047.0)) | (u32(round(c.y * 2047.0)) << 11u) | (u32(round(c.z * 1023.0)) << 22u);
}
fn rrmUnpack111110(p: u32) -> vec3<f32> {
  return vec3<f32>(
    f32(p & 2047u) * (1.0 / 2047.0),
    f32((p >> 11u) & 2047u) * (1.0 / 2047.0),
    f32(p >> 22u) * (1.0 / 1023.0),
  );
}
fn rrmDivMod20(n: u32) -> vec2<i32> {
  let y = (n * 3277u) >> 16u;
  return vec2<i32>(i32(n - y * 20u), i32(y));
}
fn rrmDivMod24(n: u32) -> vec2<i32> {
  let y = (n * 2731u) >> 16u;
  return vec2<i32>(i32(n - y * 24u), i32(y));
}
fn rrmRing18(lane: u32) -> vec2<i32> {
  if (lane < 18u) { return vec2<i32>(i32(lane) + 1, 1); }
  if (lane < 36u) { return vec2<i32>(i32(lane) - 17, 18); }
  if (lane < 52u) { return vec2<i32>(1, i32(lane) - 34); }
  return vec2<i32>(18, i32(lane) - 50);
}
// Exact two-bit zero-false-negative resurrection eligibility:
// bit 0: minFactor < 0.5 (negative rawDelta.a) within +-4 px (necessary for blend.rejection < 0.5).
// bit 1: sum_{3x3}(|in - hist|_1) > 1.33 (necessary for rjCooperativeCloser > 1.35).
fn rrmBallotBits(pos: vec2<i32>) -> u32 {
  let v = tsrLoadIn(tsrClampEnergy, pos).a;
  return select(0u, 1u, v < 0.0) | select(0u, 2u, abs(v) > 1.33);
}

struct RrmStep1Core {
  blur: vec2<u32>,
  tv: vec2<u32>,
  filtHist: vec3<f32>,
  boxSize: vec3<f32>,
};
struct RrmPair {
  blur: vec2<u32>,
  tv: vec2<u32>,
};

fn rrmStep1Core(lx: i32, ly: i32, minL: vec2<i32>, maxL: vec2<i32>) -> RrmStep1Core {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 20;
  let y1 = clamp(ly, minL.y, maxL.y) * 20;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 20;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var j = u32(y0 + x0); var c = rrmUnpack3(rrmTileA[j]);
  var cLo = c; var cHi = c; var sumC = c; var cornerC = c;
  var cornerH = rrmUnpack3(rrmTileB[j]); var sumD = rrmUnpack111110(rrmTileD[j]);
  j = u32(y0 + x2); c = rrmUnpack3(rrmTileA[j]);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; cornerC += c;
  cornerH += rrmUnpack3(rrmTileB[j]); sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y2 + x0); c = rrmUnpack3(rrmTileA[j]);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; cornerC += c;
  cornerH += rrmUnpack3(rrmTileB[j]); sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y2 + x2); c = rrmUnpack3(rrmTileA[j]);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; cornerC += c;
  cornerH += rrmUnpack3(rrmTileB[j]); sumD += rrmUnpack111110(rrmTileD[j]);

  j = u32(y0 + x1); c = rrmUnpack3(rrmTileA[j]);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; var edgeC = c;
  var edgeH = rrmUnpack3(rrmTileB[j]); sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y1 + x0); c = rrmUnpack3(rrmTileA[j]);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; edgeC += c;
  edgeH += rrmUnpack3(rrmTileB[j]); sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y1 + x2); c = rrmUnpack3(rrmTileA[j]);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; edgeC += c;
  edgeH += rrmUnpack3(rrmTileB[j]); sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y2 + x1); c = rrmUnpack3(rrmTileA[j]);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; edgeC += c;
  edgeH += rrmUnpack3(rrmTileB[j]); sumD += rrmUnpack111110(rrmTileD[j]);

  j = u32(y1 + x1);
  let c11 = rrmUnpack3(rrmTileA[j]);
  let h11 = rrmUnpack3(rrmTileB[j]);
  let d11 = rrmUnpack111110(rrmTileD[j]);
  cLo = min(cLo, c11); cHi = max(cHi, c11); sumC += c11; sumD += d11;

  let blur = cornerC * 0.0625 + edgeC * 0.125 + c11 * 0.25;
  let filtHist = cornerH * 0.0625 + edgeH * 0.125 + h11 * 0.25;
  let tv = min(abs(1.125 * d11 - 0.125 * sumD), abs(1.125 * c11 - 0.125 * sumC));
  return RrmStep1Core(rrmPack3(blur), rrmPack3(tv), filtHist, cHi - cLo);
}

fn rrmStep1Border(lx: i32, ly: i32, minL: vec2<i32>, maxL: vec2<i32>) -> RrmPair {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 20;
  let y1 = clamp(ly, minL.y, maxL.y) * 20;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 20;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var j = u32(y0 + x0); var c = rrmUnpack3(rrmTileA[j]);
  var sumC = c; var cornerC = c; var sumD = rrmUnpack111110(rrmTileD[j]);
  j = u32(y0 + x2); c = rrmUnpack3(rrmTileA[j]); sumC += c; cornerC += c; sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y2 + x0); c = rrmUnpack3(rrmTileA[j]); sumC += c; cornerC += c; sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y2 + x2); c = rrmUnpack3(rrmTileA[j]); sumC += c; cornerC += c; sumD += rrmUnpack111110(rrmTileD[j]);

  j = u32(y0 + x1); c = rrmUnpack3(rrmTileA[j]); sumC += c; var edgeC = c; sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y1 + x0); c = rrmUnpack3(rrmTileA[j]); sumC += c; edgeC += c; sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y1 + x2); c = rrmUnpack3(rrmTileA[j]); sumC += c; edgeC += c; sumD += rrmUnpack111110(rrmTileD[j]);
  j = u32(y2 + x1); c = rrmUnpack3(rrmTileA[j]); sumC += c; edgeC += c; sumD += rrmUnpack111110(rrmTileD[j]);

  j = u32(y1 + x1);
  let c11 = rrmUnpack3(rrmTileA[j]); let d11 = rrmUnpack111110(rrmTileD[j]);
  sumC += c11; sumD += d11;
  let blur = cornerC * 0.0625 + edgeC * 0.125 + c11 * 0.25;
  let tv = min(abs(1.125 * d11 - 0.125 * sumD), abs(1.125 * c11 - 0.125 * sumC));
  return RrmPair(rrmPack3(blur), rrmPack3(tv));
}

@compute @workgroup_size(16, 16)
fn tsr_resurrect_measure(
  @builtin(global_invocation_id) id: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  if (lane == 0u) {
    atomicStore(&rrmAnyNeed, 0u);
    rrmDoWork = 0u;
  }
  workgroupBarrier();

  let groupOrigin = vec2<i32>(group.xy * 16u);
  let checkOrigin = groupOrigin - vec2<i32>(4);
  var flags = rrmBallotBits(checkOrigin + rrmDivMod24(lane));
  flags |= rrmBallotBits(checkOrigin + rrmDivMod24(lane + 256u));
  if (lane < 64u) {
    flags |= rrmBallotBits(checkOrigin + rrmDivMod24(lane + 512u));
  }
  if (flags != 0u) { atomicOr(&rrmAnyNeed, flags); }
  workgroupBarrier();
  if (lane == 0u) { rrmDoWork = atomicLoad(&rrmAnyNeed); }
  if (workgroupUniformLoad(&rrmDoWork) != 3u) { return; }

  let tileOrigin = groupOrigin - vec2<i32>(2);
  let minL = max(vec2<i32>(0), -tileOrigin);
  let maxL = min(vec2<i32>(19), vec2<i32>(params.inputSize) - 1 - tileOrigin);

  let p0 = tileOrigin + rrmDivMod20(lane);
  let c0 = tsrLoadIn(tsrClampedInput, p0).rgb;
  let h0 = tsrLoadIn(tsrClampedHistory, p0).rgb;
  let own0 = tsrSmcs(tsrLoadIn(tsrInput, p0).rgb);
  rrmTileA[lane] = rrmPack3(c0);
  rrmTileB[lane] = rrmPack3(h0);
  rrmTileD[lane] = rrmPack111110(abs(own0 - c0));
  if (lane < 144u) {
    let n1 = lane + 256u;
    let p1 = tileOrigin + rrmDivMod20(n1);
    let c1 = tsrLoadIn(tsrClampedInput, p1).rgb;
    let h1 = tsrLoadIn(tsrClampedHistory, p1).rgb;
    let own1 = tsrSmcs(tsrLoadIn(tsrInput, p1).rgb);
    rrmTileA[n1] = rrmPack3(c1);
    rrmTileB[n1] = rrmPack3(h1);
    rrmTileD[n1] = rrmPack111110(abs(own1 - c1));
  }
  workgroupBarrier();

  let cx = i32(local.x) + 2;
  let cy = i32(local.y) + 2;
  let cIdx = u32(cy * 20 + cx);
  let core = rrmStep1Core(cx, cy, minL, maxL);
  var border = RrmPair(vec2<u32>(0u), vec2<u32>(0u));
  var bPos = vec2<i32>(0);
  if (lane < 68u) {
    bPos = rrmRing18(lane);
    border = rrmStep1Border(bPos.x, bPos.y, minL, maxL);
  }
  workgroupBarrier();
  rrmTileA[cIdx] = core.blur; rrmTileB[cIdx] = core.tv;
  if (lane < 68u) {
    let bi = u32(bPos.y * 20 + bPos.x);
    rrmTileA[bi] = border.blur; rrmTileB[bi] = border.tv;
  }
  workgroupBarrier();

  if (any(id.xy >= vec2<u32>(params.inputSize))) { return; }
  let error = vec3<f32>(TSR_QUANTIZATION_ERROR);
  let y0 = clamp(cy - 1, minL.y, maxL.y) * 20;
  let y1 = clamp(cy, minL.y, maxL.y) * 20;
  let y2 = clamp(cy + 1, minL.y, maxL.y) * 20;
  let x0 = clamp(cx - 1, minL.x, maxL.x);
  let x1 = clamp(cx, minL.x, maxL.x);
  let x2 = clamp(cx + 1, minL.x, maxL.x);

  var j = u32(y0 + x0); var b = rrmUnpack3(rrmTileA[j]);
  var boxLow = b; var boxHigh = b; var cornerT = rrmUnpack3(rrmTileB[j]);
  j = u32(y0 + x2); b = rrmUnpack3(rrmTileA[j]); boxLow = min(boxLow, b); boxHigh = max(boxHigh, b); cornerT += rrmUnpack3(rrmTileB[j]);
  j = u32(y2 + x0); b = rrmUnpack3(rrmTileA[j]); boxLow = min(boxLow, b); boxHigh = max(boxHigh, b); cornerT += rrmUnpack3(rrmTileB[j]);
  j = u32(y2 + x2); b = rrmUnpack3(rrmTileA[j]); boxLow = min(boxLow, b); boxHigh = max(boxHigh, b); cornerT += rrmUnpack3(rrmTileB[j]);

  j = u32(y0 + x1); b = rrmUnpack3(rrmTileA[j]); boxLow = min(boxLow, b); boxHigh = max(boxHigh, b); var edgeT = rrmUnpack3(rrmTileB[j]);
  j = u32(y1 + x0); b = rrmUnpack3(rrmTileA[j]); boxLow = min(boxLow, b); boxHigh = max(boxHigh, b); edgeT += rrmUnpack3(rrmTileB[j]);
  j = u32(y1 + x2); b = rrmUnpack3(rrmTileA[j]); boxLow = min(boxLow, b); boxHigh = max(boxHigh, b); edgeT += rrmUnpack3(rrmTileB[j]);
  j = u32(y2 + x1); b = rrmUnpack3(rrmTileA[j]); boxLow = min(boxLow, b); boxHigh = max(boxHigh, b); edgeT += rrmUnpack3(rrmTileB[j]);

  j = u32(y1 + x1);
  let filteredInput = rrmUnpack3(rrmTileA[j]);
  boxLow = min(boxLow, filteredInput); boxHigh = max(boxHigh, filteredInput);
  let variation = cornerT * 0.0625 + edgeT * 0.125 + rrmUnpack3(rrmTileB[j]) * 0.25;

  let pixel = vec2<i32>(id.xy);
  let inputBoxSize = core.boxSize;
  var clampError = max(error, variation);
  clampError = max(clampError, inputBoxSize * (TSR_FILTERING_WEIGHT * 0.25));
  clampError = clampError + error;
  boxLow = boxLow - clampError;
  boxHigh = boxHigh + clampError;
  let filteredHistory = core.filtHist;
  let clampedFiltered = tsrFastClamp(filteredHistory, boxLow, boxHigh);
  let clampedEnergy = abs(clampedFiltered - filteredHistory);
  let boxSize = inputBoxSize * TSR_FILTERING_WEIGHT + error * (2.0 * TSR_FILTERING_WEIGHT);
  let delta = max(abs(filteredInput - filteredHistory), boxSize);
  let factor = saturate(vec3<f32>(1.0) - clampedEnergy / delta);
  textureStore(rawEnergy, pixel, vec4<f32>(clampedEnergy, tsrMin3(factor)));
  textureStore(rawDelta, pixel, vec4<f32>(delta, 1.0));
}
