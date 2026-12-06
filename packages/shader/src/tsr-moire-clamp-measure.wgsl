// 2-stage half-fused 24x24 LDS compute UE 5.8.1 ComputeMoireError clamp + measure stage.
// 16x16 output core inside 24x24 tile (4-pixel apron, 6,912 B LDS < 8 KB, 4 barriers, zero spills).
// Eliminates the full-screen rgba16float moireField transient.
@group(0) @binding(0) var moireInputTex: texture_2d<f32>;
@group(0) @binding(1) var moireHistoryTex: texture_2d<f32>;
@group(0) @binding(2) var moireOpaqueTex: texture_2d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var<uniform> params: TsrParams;
@group(0) @binding(5) var moireRawOutput: texture_storage_2d<rgba16float, write>;

var<workgroup> mcmTileA: array<u32, 576>;
var<workgroup> mcmTileB: array<u32, 576>;
var<workgroup> mcmTileC: array<u32, 576>;

fn mcmDivMod24(n: u32) -> vec2<i32> {
  let y = (n * 2731u) >> 16u;
  return vec2<i32>(i32(n - y * 24u), i32(y));
}
fn mcmDivMod22(n: u32) -> vec2<i32> {
  let y = (n * 2979u) >> 16u;
  return vec2<i32>(i32(n - y * 22u), i32(y));
}
fn mcmDivMod20(n: u32) -> vec2<i32> {
  let y = (n * 3277u) >> 16u;
  return vec2<i32>(i32(n - y * 20u), i32(y));
}
fn mcmRing18(lane: u32) -> vec2<i32> {
  if (lane < 18u) { return vec2<i32>(i32(lane) + 3, 3); }
  if (lane < 36u) { return vec2<i32>(i32(lane) - 15, 20); }
  if (lane < 52u) { return vec2<i32>(3, i32(lane) - 32); }
  return vec2<i32>(20, i32(lane) - 48);
}

fn mcmStep1(lx: i32, ly: i32, minL: vec2<i32>, maxL: vec2<i32>) -> u32 {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 24;
  let y1 = clamp(ly, minL.y, maxL.y) * 24;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 24;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var v = tsrLoadLds2(mcmTileA[u32(y0 + x0)]);
  var lo = v; var hi = v;
  v = tsrLoadLds2(mcmTileA[u32(y0 + x1)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileA[u32(y0 + x2)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileA[u32(y1 + x0)]); lo = min(lo, v); hi = max(hi, v);
  let c = tsrLoadLds2(mcmTileA[u32(y1 + x1)]); lo = min(lo, c); hi = max(hi, c);
  v = tsrLoadLds2(mcmTileA[u32(y1 + x2)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileA[u32(y2 + x0)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileA[u32(y2 + x1)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileA[u32(y2 + x2)]); lo = min(lo, v); hi = max(hi, v);
  return tsrStoreLds2(TsrH2(min(max(c.y, lo.x), hi.x), min(max(c.x, lo.y), hi.y)));
}

fn mcmStep2(
  lx: i32,
  ly: i32,
  tileOrigin: vec2<i32>,
  minL: vec2<i32>,
  maxL: vec2<i32>,
  exposure: f32,
) {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 24;
  let y1 = clamp(ly, minL.y, maxL.y) * 24;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 24;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var v = tsrLoadLds2(mcmTileB[u32(y0 + x0)]);
  var lo = v; var hi = v;
  v = tsrLoadLds2(mcmTileB[u32(y0 + x1)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileB[u32(y0 + x2)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileB[u32(y1 + x0)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileB[u32(y1 + x1)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileB[u32(y1 + x2)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileB[u32(y2 + x0)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileB[u32(y2 + x1)]); lo = min(lo, v); hi = max(hi, v);
  v = tsrLoadLds2(mcmTileB[u32(y2 + x2)]); lo = min(lo, v); hi = max(hi, v);

  let selfIdx = u32(ly * 24 + lx);
  let own = tsrLoadLds2(mcmTileA[selfIdx]);
  let inputC2 = min(max(own.x, lo.x), hi.x);
  let historyC2 = min(max(own.y, lo.y), hi.y);
  mcmTileC[selfIdx] = tsrStoreLds2(TsrH2(inputC2, abs(own.x - inputC2)));
  if (lx >= 3 && lx <= 20 && ly >= 3 && ly <= 20) {
    let sceneGcs = tsrLinearToGcs(tsrLoadIn(moireOpaqueTex, tileOrigin + vec2<i32>(lx, ly)).rgb * exposure);
    let sceneLuma = dot(sceneGcs * sceneGcs, vec3<f32>(1.0 / 3.0));
    let modification = max(abs(f32(own.x) - sceneLuma) - TSR_MOIRE_LUMA_ENCODING_ERROR, 0.0);
    mcmTileA[selfIdx] = tsrStoreLds2(TsrH2(historyC2, tsrToH(modification)));
  }
}

fn mcmStep3(lx: i32, ly: i32, minL: vec2<i32>, maxL: vec2<i32>) -> u32 {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 24;
  let y1 = clamp(ly, minL.y, maxL.y) * 24;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 24;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var v = tsrLoadLds2(mcmTileC[u32(y0 + x0)]);
  var cornerC = v.x; var sumC = v.x; var sumD = v.y;
  v = tsrLoadLds2(mcmTileC[u32(y0 + x2)]); cornerC += v.x; sumC += v.x; sumD += v.y;
  v = tsrLoadLds2(mcmTileC[u32(y2 + x0)]); cornerC += v.x; sumC += v.x; sumD += v.y;
  v = tsrLoadLds2(mcmTileC[u32(y2 + x2)]); cornerC += v.x; sumC += v.x; sumD += v.y;

  v = tsrLoadLds2(mcmTileC[u32(y0 + x1)]); var edgeC = v.x; sumC += v.x; sumD += v.y;
  v = tsrLoadLds2(mcmTileC[u32(y1 + x0)]); edgeC += v.x; sumC += v.x; sumD += v.y;
  v = tsrLoadLds2(mcmTileC[u32(y1 + x2)]); edgeC += v.x; sumC += v.x; sumD += v.y;
  v = tsrLoadLds2(mcmTileC[u32(y2 + x1)]); edgeC += v.x; sumC += v.x; sumD += v.y;

  let c11 = tsrLoadLds2(mcmTileC[u32(y1 + x1)]);
  sumC += c11.x; sumD += c11.y;
  let blur = cornerC * TsrH(0.0625) + edgeC * TsrH(0.125) + c11.x * TsrH(0.25);
  let tv = min(abs(TsrH(1.125) * c11.y - TsrH(0.125) * sumD), abs(TsrH(1.125) * c11.x - TsrH(0.125) * sumC));
  return tsrStoreLds2(TsrH2(blur, tv));
}

@compute @workgroup_size(16, 16)
fn tsr_moire_clamp_measure(
  @builtin(global_invocation_id) id: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let tileOrigin = vec2<i32>(group.xy * 16u) - vec2<i32>(4);
  let minL = max(vec2<i32>(0), -tileOrigin);
  let maxL = min(vec2<i32>(23), vec2<i32>(params.inputSize) - 1 - tileOrigin);
  let exposure = tsrExposure(params.flicker.z);

  // Step 0: load 24x24 squared input & history luma into mcmTileA.
  let p0 = tileOrigin + mcmDivMod24(lane);
  let a0 = tsrLoadIn(moireInputTex, p0).x;
  let b0 = tsrLoadIn(moireHistoryTex, p0).x;
  mcmTileA[lane] = tsrStoreLds2(tsrToH2(vec2<f32>(a0 * a0, b0 * b0)));
  let n1 = lane + 256u;
  let p1 = tileOrigin + mcmDivMod24(n1);
  let a1 = tsrLoadIn(moireInputTex, p1).x;
  let b1 = tsrLoadIn(moireHistoryTex, p1).x;
  mcmTileA[n1] = tsrStoreLds2(tsrToH2(vec2<f32>(a1 * a1, b1 * b1)));
  if (lane < 64u) {
    let n2 = lane + 512u;
    let p2 = tileOrigin + mcmDivMod24(n2);
    let a2 = tsrLoadIn(moireInputTex, p2).x;
    let b2 = tsrLoadIn(moireHistoryTex, p2).x;
    mcmTileA[n2] = tsrStoreLds2(tsrToH2(vec2<f32>(a2 * a2, b2 * b2)));
  }
  workgroupBarrier();

  // Step 1: AnnihilateMutually pass 1 (22x22 -> [1..22]) into mcmTileB.
  let c1_0 = mcmDivMod22(lane) + vec2<i32>(1);
  mcmTileB[u32(c1_0.y * 24 + c1_0.x)] = mcmStep1(c1_0.x, c1_0.y, minL, maxL);
  if (lane < 228u) {
    let c1_1 = mcmDivMod22(lane + 256u) + vec2<i32>(1);
    mcmTileB[u32(c1_1.y * 24 + c1_1.x)] = mcmStep1(c1_1.x, c1_1.y, minL, maxL);
  }
  workgroupBarrier();

  // Step 2: AnnihilateMutually pass 2 (20x20 -> [2..21]) into mcmTileC + 18x18 (historyC2, mod) in mcmTileA.
  let c2_0 = mcmDivMod20(lane) + vec2<i32>(2);
  mcmStep2(c2_0.x, c2_0.y, tileOrigin, minL, maxL, exposure);
  if (lane < 144u) {
    let c2_1 = mcmDivMod20(lane + 256u) + vec2<i32>(2);
    mcmStep2(c2_1.x, c2_1.y, tileOrigin, minL, maxL, exposure);
  }
  workgroupBarrier();

  // Step 3: Blur + TV (18x18 -> [3..20]) into mcmTileB.
  let cx = i32(local.x) + 4;
  let cy = i32(local.y) + 4;
  mcmTileB[u32(cy * 24 + cx)] = mcmStep3(cx, cy, minL, maxL);
  if (lane < 68u) {
    let r = mcmRing18(lane);
    mcmTileB[u32(r.y * 24 + r.x)] = mcmStep3(r.x, r.y, minL, maxL);
  }
  workgroupBarrier();

  if (any(id.xy >= vec2<u32>(params.inputSize))) { return; }
  // Step 4: MeasureRejection (16x16 core -> [4..19]).
  let y0 = clamp(cy - 1, minL.y, maxL.y) * 24;
  let y1 = clamp(cy, minL.y, maxL.y) * 24;
  let y2 = clamp(cy + 1, minL.y, maxL.y) * 24;
  let x0 = clamp(cx - 1, minL.x, maxL.x);
  let x1 = clamp(cx, minL.x, maxL.x);
  let x2 = clamp(cx + 1, minL.x, maxL.x);

  // Corners
  var j = u32(y0 + x0); var bt = tsrLoadLds2(mcmTileB[j]); var hm = tsrLoadLds2(mcmTileA[j]); var c2 = tsrLoadLds2(mcmTileC[j]).x;
  var boxLowH = bt.x; var boxHighH = bt.x; var c2LowH = c2; var c2HighH = c2;
  var cornerV = bt.y; var cornerHM = hm;
  j = u32(y0 + x2); bt = tsrLoadLds2(mcmTileB[j]); hm = tsrLoadLds2(mcmTileA[j]); c2 = tsrLoadLds2(mcmTileC[j]).x;
  boxLowH = min(boxLowH, bt.x); boxHighH = max(boxHighH, bt.x); c2LowH = min(c2LowH, c2); c2HighH = max(c2HighH, c2); cornerV += bt.y; cornerHM += hm;
  j = u32(y2 + x0); bt = tsrLoadLds2(mcmTileB[j]); hm = tsrLoadLds2(mcmTileA[j]); c2 = tsrLoadLds2(mcmTileC[j]).x;
  boxLowH = min(boxLowH, bt.x); boxHighH = max(boxHighH, bt.x); c2LowH = min(c2LowH, c2); c2HighH = max(c2HighH, c2); cornerV += bt.y; cornerHM += hm;
  j = u32(y2 + x2); bt = tsrLoadLds2(mcmTileB[j]); hm = tsrLoadLds2(mcmTileA[j]); c2 = tsrLoadLds2(mcmTileC[j]).x;
  boxLowH = min(boxLowH, bt.x); boxHighH = max(boxHighH, bt.x); c2LowH = min(c2LowH, c2); c2HighH = max(c2HighH, c2); cornerV += bt.y; cornerHM += hm;

  // Edges
  j = u32(y0 + x1); bt = tsrLoadLds2(mcmTileB[j]); hm = tsrLoadLds2(mcmTileA[j]); c2 = tsrLoadLds2(mcmTileC[j]).x;
  boxLowH = min(boxLowH, bt.x); boxHighH = max(boxHighH, bt.x); c2LowH = min(c2LowH, c2); c2HighH = max(c2HighH, c2);
  var edgeV = bt.y; var edgeHM = hm;
  j = u32(y1 + x0); bt = tsrLoadLds2(mcmTileB[j]); hm = tsrLoadLds2(mcmTileA[j]); c2 = tsrLoadLds2(mcmTileC[j]).x;
  boxLowH = min(boxLowH, bt.x); boxHighH = max(boxHighH, bt.x); c2LowH = min(c2LowH, c2); c2HighH = max(c2HighH, c2); edgeV += bt.y; edgeHM += hm;
  j = u32(y1 + x2); bt = tsrLoadLds2(mcmTileB[j]); hm = tsrLoadLds2(mcmTileA[j]); c2 = tsrLoadLds2(mcmTileC[j]).x;
  boxLowH = min(boxLowH, bt.x); boxHighH = max(boxHighH, bt.x); c2LowH = min(c2LowH, c2); c2HighH = max(c2HighH, c2); edgeV += bt.y; edgeHM += hm;
  j = u32(y2 + x1); bt = tsrLoadLds2(mcmTileB[j]); hm = tsrLoadLds2(mcmTileA[j]); c2 = tsrLoadLds2(mcmTileC[j]).x;
  boxLowH = min(boxLowH, bt.x); boxHighH = max(boxHighH, bt.x); c2LowH = min(c2LowH, c2); c2HighH = max(c2HighH, c2); edgeV += bt.y; edgeHM += hm;

  // Center
  j = u32(y1 + x1); bt = tsrLoadLds2(mcmTileB[j]); hm = tsrLoadLds2(mcmTileA[j]); c2 = tsrLoadLds2(mcmTileC[j]).x;
  boxLowH = min(boxLowH, bt.x); boxHighH = max(boxHighH, bt.x); c2LowH = min(c2LowH, c2); c2HighH = max(c2HighH, c2);
  let variation = f32(cornerV * TsrH(0.0625) + edgeV * TsrH(0.125) + bt.y * TsrH(0.25));
  let filtHM = vec2<f32>(cornerHM * TsrH(0.0625) + edgeHM * TsrH(0.125) + hm * TsrH(0.25));
  let filteredInput = f32(bt.x);
  let filteredHistory = filtHM.x;
  let filteredModification = filtHM.y;

  let inputBoxSize = f32(c2HighH - c2LowH);
  var clampError = max(TSR_QUANTIZATION_ERROR, variation);
  clampError = max(clampError, inputBoxSize * (TSR_FILTERING_WEIGHT * 0.25));
  clampError = clampError + TSR_QUANTIZATION_ERROR;
  let boxLow = f32(boxLowH) - clampError;
  let boxHigh = f32(boxHighH) + clampError;
  let boxSize = inputBoxSize * TSR_FILTERING_WEIGHT + TSR_QUANTIZATION_ERROR * (2.0 * TSR_FILTERING_WEIGHT);
  let clampedHistory = min(max(filteredHistory, boxLow), boxHigh);
  let delta = max(abs(filteredInput - filteredHistory), boxSize);
  let energy = abs(clampedHistory - filteredHistory);
  textureStore(moireRawOutput, vec2<i32>(id.xy),
    vec4<f32>(energy, saturate(1.0 - max(energy, 0.0) / delta), delta, filteredModification));
}
