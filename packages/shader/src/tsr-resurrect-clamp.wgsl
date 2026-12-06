// Ultra-lean 20x20 LDS compute UE 5.8.1 AnnihilateMutually3x3 for resurrected history (6,408 B LDS).
// Exact 28x28 clampEnergy ballot skips non-rejected tiles (zero false negatives since
// reject < 0.5 requires clampedEnergy > TSR_QUANTIZATION_ERROR within +-6 px).
@group(0) @binding(0) var tsrInput: texture_2d<f32>;
@group(0) @binding(1) var tsrHistory: texture_2d<f32>;
@group(0) @binding(2) var tsrClampEnergy: texture_2d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var<uniform> params: TsrParams;
@group(0) @binding(5) var clampedInput: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var clampedHistory: texture_storage_2d<rgba16float, write>;

var<workgroup> rrcTileA: array<vec2<u32>, 400>;
var<workgroup> rrcTileB: array<vec2<u32>, 400>;
var<workgroup> rrcAnyNeed: atomic<u32>;
var<workgroup> rrcDoWork: u32;

fn rrcPack3(v: vec3<f32>) -> vec2<u32> {
  return vec2<u32>(pack2x16float(v.xy), pack2x16float(vec2<f32>(v.z, 0.0)));
}
fn rrcUnpack3(p: vec2<u32>) -> vec3<f32> {
  return vec3<f32>(unpack2x16float(p.x), unpack2x16float(p.y).x);
}
fn rrcDivMod20(n: u32) -> vec2<i32> {
  let y = (n * 3277u) >> 16u;
  return vec2<i32>(i32(n - y * 20u), i32(y));
}
fn rrcDivMod28(n: u32) -> vec2<i32> {
  let y = (n * 2341u) >> 16u;
  return vec2<i32>(i32(n - y * 28u), i32(y));
}
fn rrcRing18(lane: u32) -> vec2<i32> {
  if (lane < 18u) { return vec2<i32>(i32(lane) + 1, 1); }
  if (lane < 36u) { return vec2<i32>(i32(lane) - 17, 18); }
  if (lane < 52u) { return vec2<i32>(1, i32(lane) - 34); }
  return vec2<i32>(18, i32(lane) - 50);
}
// Exact two-bit zero-false-negative resurrection eligibility:
// bit 0: minFactor < 0.5 (negative rawDelta.a) within +-6 px (necessary for blend.rejection < 0.5).
// bit 1: sum_{3x3}(|in - hist|_1) > 1.33 (necessary for rjCooperativeCloser > 1.35).
fn rrcBallotBits(pos: vec2<i32>) -> u32 {
  let v = tsrLoadIn(tsrClampEnergy, pos).a;
  return select(0u, 1u, v < 0.0) | select(0u, 2u, abs(v) > 1.33);
}

struct RrcPair {
  a: vec2<u32>,
  b: vec2<u32>,
};

fn rrcStep1(lx: i32, ly: i32, minL: vec2<i32>, maxL: vec2<i32>) -> RrcPair {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 20;
  let y1 = clamp(ly, minL.y, maxL.y) * 20;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 20;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var a = rrcUnpack3(rrcTileA[u32(y0 + x0)]); var b = rrcUnpack3(rrcTileB[u32(y0 + x0)]);
  var inLo = a; var inHi = a; var hiLo = b; var hiHi = b;
  a = rrcUnpack3(rrcTileA[u32(y0 + x1)]); b = rrcUnpack3(rrcTileB[u32(y0 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y0 + x2)]); b = rrcUnpack3(rrcTileB[u32(y0 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y1 + x0)]); b = rrcUnpack3(rrcTileB[u32(y1 + x0)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  let cA = rrcUnpack3(rrcTileA[u32(y1 + x1)]); let cB = rrcUnpack3(rrcTileB[u32(y1 + x1)]);
  inLo = min(inLo, cA); inHi = max(inHi, cA); hiLo = min(hiLo, cB); hiHi = max(hiHi, cB);
  a = rrcUnpack3(rrcTileA[u32(y1 + x2)]); b = rrcUnpack3(rrcTileB[u32(y1 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y2 + x0)]); b = rrcUnpack3(rrcTileB[u32(y2 + x0)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y2 + x1)]); b = rrcUnpack3(rrcTileB[u32(y2 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y2 + x2)]); b = rrcUnpack3(rrcTileB[u32(y2 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  return RrcPair(rrcPack3(tsrFastClamp(cB, inLo, inHi)), rrcPack3(tsrFastClamp(cA, hiLo, hiHi)));
}

@compute @workgroup_size(16, 16)
fn tsr_clamp(
  @builtin(global_invocation_id) id: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  if (lane == 0u) {
    atomicStore(&rrcAnyNeed, 0u);
    rrcDoWork = 0u;
  }
  workgroupBarrier();

  let groupOrigin = vec2<i32>(group.xy * 16u);
  let checkOrigin = groupOrigin - vec2<i32>(6);
  var flags = rrcBallotBits(checkOrigin + rrcDivMod28(lane));
  flags |= rrcBallotBits(checkOrigin + rrcDivMod28(lane + 256u));
  flags |= rrcBallotBits(checkOrigin + rrcDivMod28(lane + 512u));
  if (lane < 16u) {
    flags |= rrcBallotBits(checkOrigin + rrcDivMod28(lane + 768u));
  }
  if (flags != 0u) { atomicOr(&rrcAnyNeed, flags); }
  workgroupBarrier();
  if (lane == 0u) { rrcDoWork = atomicLoad(&rrcAnyNeed); }
  if (workgroupUniformLoad(&rrcDoWork) != 3u) { return; }

  let tileOrigin = groupOrigin - vec2<i32>(2);
  let minL = max(vec2<i32>(0), -tileOrigin);
  let maxL = min(vec2<i32>(19), vec2<i32>(params.inputSize) - 1 - tileOrigin);

  let p0 = tileOrigin + rrcDivMod20(lane);
  rrcTileA[lane] = rrcPack3(tsrSmcs(tsrLoadIn(tsrInput, p0).rgb));
  rrcTileB[lane] = rrcPack3(tsrSmcs(tsrLoadIn(tsrHistory, p0).rgb));
  if (lane < 144u) {
    let n1 = lane + 256u;
    let p1 = tileOrigin + rrcDivMod20(n1);
    rrcTileA[n1] = rrcPack3(tsrSmcs(tsrLoadIn(tsrInput, p1).rgb));
    rrcTileB[n1] = rrcPack3(tsrSmcs(tsrLoadIn(tsrHistory, p1).rgb));
  }
  workgroupBarrier();

  let cx = i32(local.x) + 2;
  let cy = i32(local.y) + 2;
  let cIdx = u32(cy * 20 + cx);
  let ownAPack = rrcTileA[cIdx];
  let ownBPack = rrcTileB[cIdx];
  let ownZPack = (ownAPack.y & 0xffffu) | (ownBPack.y << 16u);
  let r0 = rrcStep1(cx, cy, minL, maxL);
  var r1 = RrcPair(vec2<u32>(0u), vec2<u32>(0u));
  var rPos = vec2<i32>(0);
  if (lane < 68u) {
    rPos = rrcRing18(lane);
    r1 = rrcStep1(rPos.x, rPos.y, minL, maxL);
  }
  workgroupBarrier();
  rrcTileA[cIdx] = r0.a; rrcTileB[cIdx] = r0.b;
  if (lane < 68u) {
    let ri = u32(rPos.y * 20 + rPos.x);
    rrcTileA[ri] = r1.a; rrcTileB[ri] = r1.b;
  }
  workgroupBarrier();

  if (any(id.xy >= vec2<u32>(params.inputSize))) { return; }
  let y0 = clamp(cy - 1, minL.y, maxL.y) * 20;
  let y1 = clamp(cy, minL.y, maxL.y) * 20;
  let y2 = clamp(cy + 1, minL.y, maxL.y) * 20;
  let x0 = clamp(cx - 1, minL.x, maxL.x);
  let x1 = clamp(cx, minL.x, maxL.x);
  let x2 = clamp(cx + 1, minL.x, maxL.x);

  var a = rrcUnpack3(rrcTileA[u32(y0 + x0)]); var b = rrcUnpack3(rrcTileB[u32(y0 + x0)]);
  var inLo = a; var inHi = a; var hiLo = b; var hiHi = b;
  a = rrcUnpack3(rrcTileA[u32(y0 + x1)]); b = rrcUnpack3(rrcTileB[u32(y0 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y0 + x2)]); b = rrcUnpack3(rrcTileB[u32(y0 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y1 + x0)]); b = rrcUnpack3(rrcTileB[u32(y1 + x0)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y1 + x1)]); b = rrcUnpack3(rrcTileB[u32(y1 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y1 + x2)]); b = rrcUnpack3(rrcTileB[u32(y1 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y2 + x0)]); b = rrcUnpack3(rrcTileB[u32(y2 + x0)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y2 + x1)]); b = rrcUnpack3(rrcTileB[u32(y2 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rrcUnpack3(rrcTileA[u32(y2 + x2)]); b = rrcUnpack3(rrcTileB[u32(y2 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);

  let ownZ = unpack2x16float(ownZPack);
  let ownA = vec3<f32>(unpack2x16float(ownAPack.x), ownZ.x);
  let ownB = vec3<f32>(unpack2x16float(ownBPack.x), ownZ.y);
  let pixel = vec2<i32>(id.xy);
  textureStore(clampedInput, pixel, vec4<f32>(tsrFastClamp(ownA, inLo, inHi), 1.0));
  textureStore(clampedHistory, pixel, vec4<f32>(tsrFastClamp(ownB, hiLo, hiHi), 1.0));
}
