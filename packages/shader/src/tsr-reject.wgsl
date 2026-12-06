// Ultra-lean 20x20 LDS compute UE 5.8.1 TSRRejectShading final stage (Median3x3 -> MaxRGBMinA3x3 + Guide/Decision).
// 16x16 output core inside 20x20 tile (2-pixel apron, 8,008 B LDS, zero spills, ballot-gated resurrection).
@group(0) @binding(0) var tsrInput: texture_2d<f32>;
@group(0) @binding(1) var tsrHistory: texture_2d<f32>;
@group(0) @binding(2) var tsrRaw: texture_2d<f32>;
@group(0) @binding(3) var tsrDelta: texture_2d<f32>;
@group(0) @binding(4) var tsrDecimate: texture_2d<f32>;
@group(0) @binding(5) var tsrResurrected: texture_2d<f32>;
@group(0) @binding(6) var tsrResurrectedRaw: texture_2d<f32>;
@group(0) @binding(7) var tsrResurrectedDelta: texture_2d<f32>;
@group(0) @binding(8) var linearSampler: sampler;
@group(0) @binding(9) var<uniform> params: TsrParams;
@group(0) @binding(10) var guideOutput: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var decisionOutput: texture_storage_2d<rgba8unorm, write>;

var<workgroup> rjTileA: array<vec2<u32>, 400>;
var<workgroup> rjTileB: array<vec2<u32>, 400>;
var<workgroup> rjAux: array<u32, 400>;
var<workgroup> rjAnyResCand: atomic<u32>;
var<workgroup> rjAnyResCloser: atomic<u32>;
var<workgroup> rjAnyAlias: atomic<u32>;
var<workgroup> rjDoRes: u32;

fn rjPack4(v: vec4<f32>) -> vec2<u32> {
  return tsrStoreLds4(tsrToH4(v));
}
fn rjUnpack4(p: vec2<u32>) -> TsrH4 {
  return tsrLoadLds4(p);
}
fn rjDivMod20(n: u32) -> vec2<i32> {
  let y = (n * 3277u) >> 16u;
  return vec2<i32>(i32(n - y * 20u), i32(y));
}
fn rjDivMod18(n: u32) -> vec2<i32> {
  let y = (n * 3641u) >> 16u;
  return vec2<i32>(i32(n - y * 18u), i32(y));
}
fn rjRing18(lane: u32) -> vec2<i32> {
  if (lane < 18u) { return vec2<i32>(i32(lane) + 1, 1); }
  if (lane < 36u) { return vec2<i32>(i32(lane) - 17, 18); }
  if (lane < 52u) { return vec2<i32>(1, i32(lane) - 34); }
  return vec2<i32>(18, i32(lane) - 50);
}

fn rjMedian3x3(lx: i32, ly: i32, minL: vec2<i32>, maxL: vec2<i32>) -> vec2<u32> {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 20;
  let y1 = clamp(ly, minL.y, maxL.y) * 20;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 20;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var a = rjUnpack4(rjTileA[u32(y0 + x0)]);
  var b = rjUnpack4(rjTileA[u32(y1 + x0)]);
  var c = rjUnpack4(rjTileA[u32(y2 + x0)]);
  var lows = min(a, min(b, c)); var highs = max(a, max(b, c));
  let mid0 = tsrMedian3H4(a, b, c);

  a = rjUnpack4(rjTileA[u32(y0 + x1)]);
  b = rjUnpack4(rjTileA[u32(y1 + x1)]);
  c = rjUnpack4(rjTileA[u32(y2 + x1)]);
  lows = max(lows, min(a, min(b, c))); highs = min(highs, max(a, max(b, c)));
  let mid1 = tsrMedian3H4(a, b, c);

  a = rjUnpack4(rjTileA[u32(y0 + x2)]);
  b = rjUnpack4(rjTileA[u32(y1 + x2)]);
  c = rjUnpack4(rjTileA[u32(y2 + x2)]);
  lows = max(lows, min(a, min(b, c))); highs = min(highs, max(a, max(b, c)));
  let mid2 = tsrMedian3H4(a, b, c);
  return tsrStoreLds4(tsrMedian3H4(lows, tsrMedian3H4(mid0, mid1, mid2), highs));
}

fn rjMaxMin3x3(cx: i32, cy: i32, minL: vec2<i32>, maxL: vec2<i32>, delta: vec3<f32>) -> TsrBlend {
  let y0 = clamp(cy - 1, minL.y, maxL.y) * 20;
  let y1 = clamp(cy, minL.y, maxL.y) * 20;
  let y2 = clamp(cy + 1, minL.y, maxL.y) * 20;
  let x0 = clamp(cx - 1, minL.x, maxL.x);
  let x1 = clamp(cx, minL.x, maxL.x);
  let x2 = clamp(cx + 1, minL.x, maxL.x);

  var m = rjUnpack4(rjTileB[u32(y0 + x0)]);
  var energy = m.rgb; var clampBlend = m.a;
  m = rjUnpack4(rjTileB[u32(y0 + x1)]); energy = max(energy, m.rgb); clampBlend = min(clampBlend, m.a);
  m = rjUnpack4(rjTileB[u32(y0 + x2)]); energy = max(energy, m.rgb); clampBlend = min(clampBlend, m.a);
  m = rjUnpack4(rjTileB[u32(y1 + x0)]); energy = max(energy, m.rgb); clampBlend = min(clampBlend, m.a);
  m = rjUnpack4(rjTileB[u32(y1 + x1)]); energy = max(energy, m.rgb); clampBlend = min(clampBlend, m.a);
  m = rjUnpack4(rjTileB[u32(y1 + x2)]); energy = max(energy, m.rgb); clampBlend = min(clampBlend, m.a);
  m = rjUnpack4(rjTileB[u32(y2 + x0)]); energy = max(energy, m.rgb); clampBlend = min(clampBlend, m.a);
  m = rjUnpack4(rjTileB[u32(y2 + x1)]); energy = max(energy, m.rgb); clampBlend = min(clampBlend, m.a);
  m = rjUnpack4(rjTileB[u32(y2 + x2)]); energy = max(energy, m.rgb); clampBlend = min(clampBlend, m.a);
  return TsrBlend(tsrMin3(saturate(vec3<f32>(1.0) - vec3<f32>(energy) / delta)), f32(clampBlend));
}

fn rjCooperativeCloser(groupOrigin: vec2<i32>, local: vec2<i32>, lane: u32, checkSelf: bool) -> bool {
  let diffOrigin = groupOrigin - vec2<i32>(2);
  let p0 = diffOrigin + rjDivMod20(lane);
  let in0 = tsrSmcs(tsrLoadIn(tsrInput, p0).rgb);
  let d0 = abs(in0 - tsrSmcs(tsrLoadIn(tsrHistory, p0).rgb)) - abs(in0 - tsrSmcs(tsrLoadIn(tsrResurrected, p0).rgb));
  rjAux[lane] = bitcast<u32>(d0.x + d0.y + d0.z);
  if (lane < 144u) {
    let n1 = lane + 256u;
    let p1 = diffOrigin + rjDivMod20(n1);
    let in1 = tsrSmcs(tsrLoadIn(tsrInput, p1).rgb);
    let d1 = abs(in1 - tsrSmcs(tsrLoadIn(tsrHistory, p1).rgb)) - abs(in1 - tsrSmcs(tsrLoadIn(tsrResurrected, p1).rgb));
    rjAux[n1] = bitcast<u32>(d1.x + d1.y + d1.z);
  }
  workgroupBarrier();

  let s0c = rjDivMod18(lane) + vec2<i32>(1);
  let ry0 = (s0c.y - 1) * 20; let ry1 = s0c.y * 20; let ry2 = (s0c.y + 1) * 20;
  let sum0 =
    bitcast<f32>(rjAux[u32(ry0 + s0c.x - 1)]) + bitcast<f32>(rjAux[u32(ry0 + s0c.x)]) + bitcast<f32>(rjAux[u32(ry0 + s0c.x + 1)]) +
    bitcast<f32>(rjAux[u32(ry1 + s0c.x - 1)]) + bitcast<f32>(rjAux[u32(ry1 + s0c.x)]) + bitcast<f32>(rjAux[u32(ry1 + s0c.x + 1)]) +
    bitcast<f32>(rjAux[u32(ry2 + s0c.x - 1)]) + bitcast<f32>(rjAux[u32(ry2 + s0c.x)]) + bitcast<f32>(rjAux[u32(ry2 + s0c.x + 1)]);
  rjTileA[lane].x = select(0u, 1u, sum0 > 1.35);
  if (lane < 68u) {
    let m1 = lane + 256u;
    let s1c = rjDivMod18(m1) + vec2<i32>(1);
    let qy0 = (s1c.y - 1) * 20; let qy1 = s1c.y * 20; let qy2 = (s1c.y + 1) * 20;
    let sum1 =
      bitcast<f32>(rjAux[u32(qy0 + s1c.x - 1)]) + bitcast<f32>(rjAux[u32(qy0 + s1c.x)]) + bitcast<f32>(rjAux[u32(qy0 + s1c.x + 1)]) +
      bitcast<f32>(rjAux[u32(qy1 + s1c.x - 1)]) + bitcast<f32>(rjAux[u32(qy1 + s1c.x)]) + bitcast<f32>(rjAux[u32(qy1 + s1c.x + 1)]) +
      bitcast<f32>(rjAux[u32(qy2 + s1c.x - 1)]) + bitcast<f32>(rjAux[u32(qy2 + s1c.x)]) + bitcast<f32>(rjAux[u32(qy2 + s1c.x + 1)]);
    rjTileA[m1].x = select(0u, 1u, sum1 > 1.35);
  }
  workgroupBarrier();
  if (!checkSelf) { return false; }
  let cx = local.x + 1; let cy = local.y + 1;
  let cy0 = (cy - 1) * 18; let cy1 = cy * 18; let cy2 = (cy + 1) * 18;
  let count =
    rjTileA[u32(cy0 + cx - 1)].x + rjTileA[u32(cy0 + cx)].x + rjTileA[u32(cy0 + cx + 1)].x +
    rjTileA[u32(cy1 + cx - 1)].x + rjTileA[u32(cy1 + cx)].x + rjTileA[u32(cy1 + cx + 1)].x +
    rjTileA[u32(cy2 + cx - 1)].x + rjTileA[u32(cy2 + cx)].x + rjTileA[u32(cy2 + cx + 1)].x;
  return count > 4u;
}

@compute @workgroup_size(16, 16)
fn tsr_reject(
  @builtin(global_invocation_id) id: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let groupOrigin = vec2<i32>(group.xy * 16u);
  let tileOrigin = groupOrigin - vec2<i32>(2);
  let minL = max(vec2<i32>(0), -tileOrigin);
  let maxL = min(vec2<i32>(19), vec2<i32>(params.inputSize) - 1 - tileOrigin);
  let inside = all(id.xy < vec2<u32>(params.inputSize));
  let pixel = vec2<i32>(id.xy);
  let cx = i32(local.x) + 2;
  let cy = i32(local.y) + 2;

  if (lane == 0u) {
    atomicStore(&rjAnyResCand, 0u);
    atomicStore(&rjAnyResCloser, 0u);
    atomicStore(&rjAnyAlias, 0u);
    rjDoRes = 0u;
  }

  // Load 20x20 raw energy/factor into rjTileA.
  rjTileA[lane] = rjPack4(tsrLoadIn(tsrRaw, tileOrigin + rjDivMod20(lane)));
  if (lane < 144u) {
    let n1 = lane + 256u;
    rjTileA[n1] = rjPack4(tsrLoadIn(tsrRaw, tileOrigin + rjDivMod20(n1)));
  }
  workgroupBarrier();

  // Median3x3 (18x18 -> [1..18]) into rjTileB.
  rjTileB[u32(cy * 20 + cx)] = rjMedian3x3(cx, cy, minL, maxL);
  if (lane < 68u) {
    let r = rjRing18(lane);
    rjTileB[u32(r.y * 20 + r.x)] = rjMedian3x3(r.x, r.y, minL, maxL);
  }
  workgroupBarrier();

  var blend = TsrBlend(0.0, 1.0);
  if (inside) {
    blend = rjMaxMin3x3(cx, cy, minL, maxL, tsrLoadIn(tsrDelta, pixel).rgb);
  }

  var resurrection = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  var resurrect = false;
  if (params.resurrection.x != 0u) {
    var candidatePixel = false;
    if (inside && blend.rejection < 0.5) {
      resurrection = tsrLoadIn(tsrResurrected, pixel);
      if (resurrection.a >= 0.0) {
        candidatePixel = true;
        atomicOr(&rjAnyResCand, 1u);
      }
    }
    workgroupBarrier();
    if (lane == 0u) { rjDoRes = atomicLoad(&rjAnyResCand); }
    if (workgroupUniformLoad(&rjDoRes) != 0u) {
      let closer = rjCooperativeCloser(groupOrigin, vec2<i32>(local.xy), lane, candidatePixel);
      if (closer) { atomicOr(&rjAnyResCloser, 1u); }
      workgroupBarrier();
      if (lane == 0u) { rjDoRes = atomicLoad(&rjAnyResCloser); }
      if (workgroupUniformLoad(&rjDoRes) != 0u) {
        rjTileA[lane] = rjPack4(tsrLoadIn(tsrResurrectedRaw, tileOrigin + rjDivMod20(lane)));
        if (lane < 144u) {
          let n1 = lane + 256u;
          rjTileA[n1] = rjPack4(tsrLoadIn(tsrResurrectedRaw, tileOrigin + rjDivMod20(n1)));
        }
        workgroupBarrier();
        rjTileB[u32(cy * 20 + cx)] = rjMedian3x3(cx, cy, minL, maxL);
        if (lane < 68u) {
          let r = rjRing18(lane);
          rjTileB[u32(r.y * 20 + r.x)] = rjMedian3x3(r.x, r.y, minL, maxL);
        }
        workgroupBarrier();
        if (closer) {
          let candidate = rjMaxMin3x3(cx, cy, minL, maxL, tsrLoadIn(tsrResurrectedDelta, pixel).rgb);
          if (candidate.rejection - blend.rejection > 0.1) {
            resurrect = true;
            blend = candidate;
          }
        }
      }
    }
  }

  // Cooperative 18x18 load of tsrDecimate.rg (always needed) and ballot-gated 18x18 SMCS tsrInput
  // (only needed when at least one pixel in the tile has rejection < 0.25 or disoccluded).
  var rawHistory = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  if (inside) { rawHistory = tsrLoadIn(tsrHistory, pixel); }
  let disoccluded = rawHistory.a < 0.5;
  let freshHistory = disoccluded && !resurrect;
  if (inside && (blend.rejection < 0.25 || freshHistory)) {
    atomicOr(&rjAnyAlias, 1u);
  }
  let epOrigin = groupOrigin - vec2<i32>(1);
  let ec0 = rjDivMod18(lane);
  let ep0 = epOrigin + ec0;
  rjAux[lane] = pack4x8unorm(vec4<f32>(tsrLoadIn(tsrDecimate, ep0).rg, 0.0, 0.0));
  if (lane < 68u) {
    let en1 = lane + 256u;
    let ep1 = epOrigin + rjDivMod18(en1);
    rjAux[en1] = pack4x8unorm(vec4<f32>(tsrLoadIn(tsrDecimate, ep1).rg, 0.0, 0.0));
  }
  workgroupBarrier();
  if (lane == 0u) { rjDoRes = atomicLoad(&rjAnyAlias); }

  let doAlias = workgroupUniformLoad(&rjDoRes) != 0u;
  if (doAlias) {
    rjTileA[lane] = rjPack4(vec4<f32>(tsrSmcs(tsrLoadIn(tsrInput, ep0).rgb), 0.0));
    if (lane < 68u) {
      let en1 = lane + 256u;
      let ep1 = epOrigin + rjDivMod18(en1);
      rjTileA[en1] = rjPack4(vec4<f32>(tsrSmcs(tsrLoadIn(tsrInput, ep1).rgb), 0.0));
    }
    workgroupBarrier();
  }

  if (!inside) { return; }
  let dx = i32(local.x) + 1;
  let dy = i32(local.y) + 1;
  let dr0 = (dy - 1) * 18; let dr1 = dy * 18; let dr2 = (dy + 1) * 18;

  var aliasingVisible = false;
  if (doAlias && (blend.rejection < 0.25 || freshHistory)) {
    var c = rjUnpack4(rjTileA[u32(dr0 + dx - 1)]).rgb;
    var boxLow = c; var boxHigh = c;
    c = rjUnpack4(rjTileA[u32(dr0 + dx)]).rgb; boxLow = min(boxLow, c); boxHigh = max(boxHigh, c);
    c = rjUnpack4(rjTileA[u32(dr0 + dx + 1)]).rgb; boxLow = min(boxLow, c); boxHigh = max(boxHigh, c);
    c = rjUnpack4(rjTileA[u32(dr1 + dx - 1)]).rgb; boxLow = min(boxLow, c); boxHigh = max(boxHigh, c);
    c = rjUnpack4(rjTileA[u32(dr1 + dx)]).rgb; boxLow = min(boxLow, c); boxHigh = max(boxHigh, c);
    c = rjUnpack4(rjTileA[u32(dr1 + dx + 1)]).rgb; boxLow = min(boxLow, c); boxHigh = max(boxHigh, c);
    c = rjUnpack4(rjTileA[u32(dr2 + dx - 1)]).rgb; boxLow = min(boxLow, c); boxHigh = max(boxHigh, c);
    c = rjUnpack4(rjTileA[u32(dr2 + dx)]).rgb; boxLow = min(boxLow, c); boxHigh = max(boxHigh, c);
    c = rjUnpack4(rjTileA[u32(dr2 + dx + 1)]).rgb; boxLow = min(boxLow, c); boxHigh = max(boxHigh, c);
    aliasingVisible = dot(vec3<f32>(boxHigh - boxLow), vec3<f32>(0.299, 0.587, 0.114)) > 0.05;
  }

  let centerDec = unpack4x8unorm(rjAux[u32(dr1 + dx)]);
  let inputUncertainty = centerDec.r;
  var historyUncertainty = select(centerDec.g, resurrection.a, resurrect);
  historyUncertainty = min(historyUncertainty, unpack4x8unorm(rjAux[u32(dr0 + dx - 1)]).g);
  historyUncertainty = min(historyUncertainty, unpack4x8unorm(rjAux[u32(dr0 + dx)]).g);
  historyUncertainty = min(historyUncertainty, unpack4x8unorm(rjAux[u32(dr0 + dx + 1)]).g);
  historyUncertainty = min(historyUncertainty, unpack4x8unorm(rjAux[u32(dr1 + dx - 1)]).g);
  historyUncertainty = min(historyUncertainty, unpack4x8unorm(rjAux[u32(dr1 + dx + 1)]).g);
  historyUncertainty = min(historyUncertainty, unpack4x8unorm(rjAux[u32(dr2 + dx - 1)]).g);
  historyUncertainty = min(historyUncertainty, unpack4x8unorm(rjAux[u32(dr2 + dx)]).g);
  historyUncertainty = min(historyUncertainty, unpack4x8unorm(rjAux[u32(dr2 + dx + 1)]).g);

  let input = tsrLoadIn(tsrInput, pixel).rgb;
  let historyRgb = select(rawHistory.rgb, resurrection.rgb, resurrect);
  let rejection = blend.rejection;
  let spatialAntiAlias = aliasingVisible && (rejection < 0.25 || freshHistory);
  let ratio = params.inputSize.x / params.outputSize.x;
  let theoric = 1.0 / (1.0 + TSR_HISTORY_SAMPLE_COUNT / (ratio * ratio));
  let total = select(saturate(1.0 - rejection * 4.0), 1.0, disoccluded);
  let blendFinal = max(max(theoric, 1.0 - rejection), total);
  let exposedInput = tsrAddPerceptionAdd(tsrGcsToLinear(input));
  let exposedHistory = tsrAddPerceptionAdd(tsrGcsToLinear(historyRgb));
  let guide = tsrLinearToGcs(tsrRemovePerceptionAdd(
    exposedInput * blendFinal - exposedHistory * (blendFinal - 1.0)));

  let disableClamp = select(min(blend.clampBlend, min(inputUncertainty, historyUncertainty)), 0.0, freshHistory);
  let increaseValidity = select(blend.clampBlend, 0.0, freshHistory);
  let mask = (select(0.0, 1.0, spatialAntiAlias) + select(0.0, 2.0, resurrect)) * (1.0 / 255.0);
  textureStore(guideOutput, pixel, vec4<f32>(guide, inputUncertainty));
  textureStore(decisionOutput, pixel, vec4<f32>(rejection, disableClamp, 1.0 - increaseValidity, mask));
}
