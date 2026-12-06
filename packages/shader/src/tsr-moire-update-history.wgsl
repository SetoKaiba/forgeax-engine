// 2-stage half-fused 24x24 LDS compute UE 5.8.1 ComputeMoireError update + history stage.
// 16x16 output core inside 24x24 tile (4-pixel apron, 6,544 B LDS < 8 KB, 4 barriers, zero spills).
// Eliminates the full-screen rgba16float moireUpdate transient and writes r32float moireError.
@group(0) @binding(0) var moireRawTex: texture_2d<f32>;
@group(0) @binding(1) var moireOpaqueTex: texture_2d<f32>;
@group(0) @binding(2) var moireSceneTex: texture_2d<f32>;
@group(0) @binding(3) var moirePreviousTex: texture_2d<f32>;
@group(0) @binding(4) var moireGuideTex: texture_2d<f32>;
@group(0) @binding(5) var moireEdgeTex: texture_2d<f32>;
@group(0) @binding(6) var linearSampler: sampler;
@group(0) @binding(7) var<uniform> params: TsrParams;
@group(0) @binding(8) var moireHistoryOutput: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var moireErrorOutput: texture_storage_2d<r32float, write>;

var<workgroup> muhTileA: array<u32, 576>;
var<workgroup> muhTileB: array<u32, 576>;
var<workgroup> muhTileL: array<f32, 484>;

fn muhDivMod24(n: u32) -> vec2<i32> {
  let y = (n * 2731u) >> 16u;
  return vec2<i32>(i32(n - y * 24u), i32(y));
}
fn muhDivMod22(n: u32) -> vec2<i32> {
  let y = (n * 2979u) >> 16u;
  return vec2<i32>(i32(n - y * 22u), i32(y));
}
fn muhRing20(lane: u32) -> vec2<i32> {
  if (lane < 40u) {
    let row = select(0, 1, lane >= 20u);
    return vec2<i32>(i32(lane - u32(row) * 20u) + 2, row + 2);
  }
  if (lane < 80u) {
    let k = lane - 40u;
    let row = select(0, 1, k >= 20u);
    return vec2<i32>(i32(k - u32(row) * 20u) + 2, row + 20);
  }
  if (lane < 112u) {
    let k = lane - 80u;
    return vec2<i32>(i32(k & 1u) + 2, i32(k >> 1u) + 4);
  }
  let k = lane - 112u;
  return vec2<i32>(i32(k & 1u) + 20, i32(k >> 1u) + 4);
}
fn muhMedian3x3(lx: i32, ly: i32, minL: vec2<i32>, maxL: vec2<i32>) -> u32 {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 24;
  let y1 = clamp(ly, minL.y, maxL.y) * 24;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 24;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var a = tsrLoadLds2(muhTileA[u32(y0 + x0)]);
  var b = tsrLoadLds2(muhTileA[u32(y1 + x0)]);
  var c = tsrLoadLds2(muhTileA[u32(y2 + x0)]);
  var lows = min(a, min(b, c)); var highs = max(a, max(b, c));
  let mid0 = tsrMedian3H2(a, b, c);

  a = tsrLoadLds2(muhTileA[u32(y0 + x1)]);
  b = tsrLoadLds2(muhTileA[u32(y1 + x1)]);
  c = tsrLoadLds2(muhTileA[u32(y2 + x1)]);
  lows = max(lows, min(a, min(b, c))); highs = min(highs, max(a, max(b, c)));
  let mid1 = tsrMedian3H2(a, b, c);

  a = tsrLoadLds2(muhTileA[u32(y0 + x2)]);
  b = tsrLoadLds2(muhTileA[u32(y1 + x2)]);
  c = tsrLoadLds2(muhTileA[u32(y2 + x2)]);
  lows = max(lows, min(a, min(b, c))); highs = min(highs, max(a, max(b, c)));
  let mid2 = tsrMedian3H2(a, b, c);
  return tsrStoreLds2(tsrMedian3H2(lows, tsrMedian3H2(mid0, mid1, mid2), highs));
}

struct MuhUpdateOut {
  upd: u32,
  ownVal: u32,
  ownMeta: u32,
};

fn muhStep2(
  lx: i32,
  ly: i32,
  tileOrigin: vec2<i32>,
  minL: vec2<i32>,
  maxL: vec2<i32>,
  min22: vec2<i32>,
  max22: vec2<i32>,
) -> MuhUpdateOut {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 24;
  let y1 = clamp(ly, minL.y, maxL.y) * 24;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 24;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var m = tsrLoadLds2(muhTileB[u32(y0 + x0)]);
  var energyH = m.x; var clampBlendH = m.y;
  m = tsrLoadLds2(muhTileB[u32(y0 + x1)]); energyH = max(energyH, m.x); clampBlendH = min(clampBlendH, m.y);
  m = tsrLoadLds2(muhTileB[u32(y0 + x2)]); energyH = max(energyH, m.x); clampBlendH = min(clampBlendH, m.y);
  m = tsrLoadLds2(muhTileB[u32(y1 + x0)]); energyH = max(energyH, m.x); clampBlendH = min(clampBlendH, m.y);
  m = tsrLoadLds2(muhTileB[u32(y1 + x1)]); energyH = max(energyH, m.x); clampBlendH = min(clampBlendH, m.y);
  m = tsrLoadLds2(muhTileB[u32(y1 + x2)]); energyH = max(energyH, m.x); clampBlendH = min(clampBlendH, m.y);
  m = tsrLoadLds2(muhTileB[u32(y2 + x0)]); energyH = max(energyH, m.x); clampBlendH = min(clampBlendH, m.y);
  m = tsrLoadLds2(muhTileB[u32(y2 + x1)]); energyH = max(energyH, m.x); clampBlendH = min(clampBlendH, m.y);
  m = tsrLoadLds2(muhTileB[u32(y2 + x2)]); energyH = max(energyH, m.x); clampBlendH = min(clampBlendH, m.y);

  let energy = f32(energyH);
  let clampBlend = f32(clampBlendH);
  let ux = lx - 1;
  let uy = ly - 1;
  let cx22 = clamp(ux, min22.x, max22.x);
  let cy22 = clamp(uy, min22.y, max22.y);
  let input = muhTileL[u32(cy22 * 22 + cx22)];
  let l = muhTileL[u32(cy22 * 22 + clamp(ux - 1, min22.x, max22.x))];
  let r = muhTileL[u32(cy22 * 22 + clamp(ux + 1, min22.x, max22.x))];
  let t = muhTileL[u32(clamp(uy - 1, min22.y, max22.y) * 22 + cx22)];
  let d = muhTileL[u32(clamp(uy + 1, min22.y, max22.y) * 22 + cx22)];
  let low = min(input, min(min(l, r), min(t, d)));
  let high = max(input, max(max(l, r), max(t, d)));

  let pos = tileOrigin + vec2<i32>(lx, ly);
  let own = tsrLoadIn(moireRawTex, pos);
  let blendFinal = saturate(1.0 - max(energy, 0.0) / own.z);
  let previous = tsrLoadIn(moirePreviousTex, pos);
  let previousLuma = previous.x * previous.x;
  let finalPrevious = mix(min(max(previousLuma, low), high), previousLuma, clampBlend);
  let finalBlend = max(1.0 - blendFinal, TSR_MOIRE_MIN_BLEND);
  let finalHistory = input * finalBlend - finalPrevious * (finalBlend - 1.0);
  let ghosting = input * TSR_MOIRE_MIN_BLEND - previousLuma * (TSR_MOIRE_MIN_BLEND - 1.0);
  let rawGradient = finalHistory - ghosting;
  let gradient = sign(rawGradient) * max(abs(rawGradient) - own.w, 0.0);
  let previousGradient = tsrMoireGradient(previous.y);
  let withinError = abs(gradient) < TSR_MOIRE_ENCODING_ERROR || abs(previousGradient) < TSR_MOIRE_ENCODING_ERROR;
  let isFlicker = select(1.0, 0.0,
    gradient * previousGradient > 0.0 || withinError || params.historyValid == 0u);
  let varContrib = min(abs(previousGradient), abs(gradient)) * isFlicker;
  let finalGcs = sqrt(max(finalHistory, 0.0));
  return MuhUpdateOut(
    tsrStoreLds2(tsrToH2(vec2<f32>(varContrib, isFlicker))),
    tsrStoreLds2(tsrToH2(vec2<f32>(gradient, finalGcs))),
    tsrStoreLds2(tsrToH2(vec2<f32>(isFlicker, input))),
  );
}

@compute @workgroup_size(16, 16)
fn tsr_moire_update_history(
  @builtin(global_invocation_id) id: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let tileOrigin = vec2<i32>(group.xy * 16u) - vec2<i32>(4);
  let minL = max(vec2<i32>(0), -tileOrigin);
  let maxL = min(vec2<i32>(23), vec2<i32>(params.inputSize) - 1 - tileOrigin);
  let min22 = max(vec2<i32>(0), minL - vec2<i32>(1));
  let max22 = min(vec2<i32>(21), maxL - vec2<i32>(1));

  // Step 0: load 24x24 moireRaw.xy into muhTileA and 22x22 opaqueGuide.x^2 into muhTileL.
  muhTileA[lane] = tsrStoreLds2(tsrToH2(tsrLoadIn(moireRawTex, tileOrigin + muhDivMod24(lane)).xy));
  let n1 = lane + 256u;
  muhTileA[n1] = tsrStoreLds2(tsrToH2(tsrLoadIn(moireRawTex, tileOrigin + muhDivMod24(n1)).xy));
  if (lane < 64u) {
    let n2 = lane + 512u;
    muhTileA[n2] = tsrStoreLds2(tsrToH2(tsrLoadIn(moireRawTex, tileOrigin + muhDivMod24(n2)).xy));
  }
  let g0 = tsrLoadIn(moireOpaqueTex, tileOrigin + muhDivMod22(lane) + vec2<i32>(1)).x;
  muhTileL[lane] = g0 * g0;
  if (lane < 228u) {
    let g1 = tsrLoadIn(moireOpaqueTex, tileOrigin + muhDivMod22(n1) + vec2<i32>(1)).x;
    muhTileL[n1] = g1 * g1;
  }
  workgroupBarrier();

  // Step 1: Median3x3 (22x22 -> [1..22]) into muhTileB.
  let c1_0 = muhDivMod22(lane) + vec2<i32>(1);
  muhTileB[u32(c1_0.y * 24 + c1_0.x)] = muhMedian3x3(c1_0.x, c1_0.y, minL, maxL);
  if (lane < 228u) {
    let c1_1 = muhDivMod22(n1) + vec2<i32>(1);
    muhTileB[u32(c1_1.y * 24 + c1_1.x)] = muhMedian3x3(c1_1.x, c1_1.y, minL, maxL);
  }
  workgroupBarrier();

  // Step 2: Update (20x20 -> [2..21]) into muhTileA; keep core ownVal/ownMeta in registers.
  let cx = i32(local.x) + 4;
  let cy = i32(local.y) + 4;
  let coreOut = muhStep2(cx, cy, tileOrigin, minL, maxL, min22, max22);
  muhTileA[u32(cy * 24 + cx)] = coreOut.upd;
  if (lane < 144u) {
    let r = muhRing20(lane);
    let ringOut = muhStep2(r.x, r.y, tileOrigin, minL, maxL, min22, max22);
    muhTileA[u32(r.y * 24 + r.x)] = ringOut.upd;
  }
  workgroupBarrier();

  // Step 3: Separable 5-tap horizontal max (16 cols [4..19] x 20 rows [2..21] = 320 elements) into muhTileB.
  let hx0 = i32(lane & 15u) + 4;
  let hy0 = i32(lane >> 4u) + 2;
  let row0 = clamp(hy0, minL.y, maxL.y) * 24;
  var hm0 = tsrLoadLds2(muhTileA[u32(row0 + clamp(hx0 - 2, minL.x, maxL.x))]);
  hm0 = max(hm0, tsrLoadLds2(muhTileA[u32(row0 + clamp(hx0 - 1, minL.x, maxL.x))]));
  hm0 = max(hm0, tsrLoadLds2(muhTileA[u32(row0 + clamp(hx0, minL.x, maxL.x))]));
  hm0 = max(hm0, tsrLoadLds2(muhTileA[u32(row0 + clamp(hx0 + 1, minL.x, maxL.x))]));
  hm0 = max(hm0, tsrLoadLds2(muhTileA[u32(row0 + clamp(hx0 + 2, minL.x, maxL.x))]));
  muhTileB[lane] = tsrStoreLds2(hm0);
  if (lane < 64u) {
    let hx1 = i32(n1 & 15u) + 4;
    let hy1 = i32(n1 >> 4u) + 2;
    let row1 = clamp(hy1, minL.y, maxL.y) * 24;
    var hm1 = tsrLoadLds2(muhTileA[u32(row1 + clamp(hx1 - 2, minL.x, maxL.x))]);
    hm1 = max(hm1, tsrLoadLds2(muhTileA[u32(row1 + clamp(hx1 - 1, minL.x, maxL.x))]));
    hm1 = max(hm1, tsrLoadLds2(muhTileA[u32(row1 + clamp(hx1, minL.x, maxL.x))]));
    hm1 = max(hm1, tsrLoadLds2(muhTileA[u32(row1 + clamp(hx1 + 1, minL.x, maxL.x))]));
    hm1 = max(hm1, tsrLoadLds2(muhTileA[u32(row1 + clamp(hx1 + 2, minL.x, maxL.x))]));
    muhTileB[n1] = tsrStoreLds2(hm1);
  }
  workgroupBarrier();

  if (any(id.xy >= vec2<u32>(params.inputSize))) { return; }
  // Step 4: Separable 5-tap vertical max + new moire history & r32float moire error.
  let pixel = vec2<i32>(id.xy);
  let vx = i32(local.x);
  let vy = i32(local.y) + 2;
  var max5H = tsrLoadLds2(muhTileB[u32((vy - 2) * 16 + vx)]);
  max5H = max(max5H, tsrLoadLds2(muhTileB[u32((vy - 1) * 16 + vx)]));
  max5H = max(max5H, tsrLoadLds2(muhTileB[u32(vy * 16 + vx)]));
  max5H = max(max5H, tsrLoadLds2(muhTileB[u32((vy + 1) * 16 + vx)]));
  max5H = max(max5H, tsrLoadLds2(muhTileB[u32((vy + 2) * 16 + vx)]));
  let max5 = vec2<f32>(max5H);

  let ownVal = vec2<f32>(tsrLoadLds2(coreOut.ownVal));
  let ownMeta = vec2<f32>(tsrLoadLds2(coreOut.ownMeta));
  let previous = tsrLoadIn(moirePreviousTex, pixel);
  let isStatic = 1.0 - tsrLoadIn(moireEdgeTex, pixel).a;
  let previousGradient = tsrMoireGradient(previous.y);
  let previousVariation = previous.z * (1.0 - TSR_MOIRE_MIN_BLEND) * isStatic;
  let previousCount = previous.w * TSR_MOIRE_MAX_COUNT * (1.0 - TSR_MOIRE_MIN_BLEND) * isStatic;
  var gradient = previousGradient * (TSR_MOIRE_MIN_BLEND - 1.0) * (ownMeta.x - 1.0) + ownVal.x;
  var variation = previousVariation + max5.x;
  var count = previousCount + max5.y;
  if (tsrLoadIn(moireGuideTex, pixel).a < 0.5) {
    gradient = 0.0;
    variation = 0.0;
    count = 0.0;
  }
  let quantized = floor(count * (255.0 / TSR_MOIRE_MAX_COUNT)) * (TSR_MOIRE_MAX_COUNT / 255.0);
  let inverseCount = select(0.0, 1.0 / count, count > 0.0);
  variation = variation * quantized * inverseCount;
  let fadeIn = saturate(count * params.flicker.x - 0.5);
  let error = (abs(variation * inverseCount) + count * TSR_MOIRE_ENCODING_ERROR) * fadeIn;
  let sceneGcs = tsrLinearToGcs(tsrLoadIn(moireSceneTex, pixel).rgb * tsrExposure(params.flicker.z));
  let sceneLuma = dot(sceneGcs * sceneGcs, vec3<f32>(1.0 / 3.0));
  let modification = max(abs(ownMeta.y - sceneLuma) - TSR_MOIRE_LUMA_ENCODING_ERROR, 0.0);
  textureStore(moireHistoryOutput, pixel,
    vec4<f32>(ownVal.y, gradient * (127.0 / 255.0) + 127.0 / 255.0, variation, quantized / TSR_MOIRE_MAX_COUNT));
  textureStore(moireErrorOutput, pixel, vec4<f32>(saturate(error * isStatic - modification), 0.0, 0.0, 0.0));
}
