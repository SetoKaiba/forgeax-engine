// Ultra-lean 20x20 LDS compute UE 5.8.1 AnnihilateMutually3x3 for regular history.
// 16x16 output core inside 20x20 tile (2-pixel apron, 6,400 B LDS for max SM occupancy).
@group(0) @binding(0) var tsrInput: texture_2d<f32>;
@group(0) @binding(1) var tsrHistory: texture_2d<f32>;
@group(0) @binding(2) var linearSampler: sampler;
@group(0) @binding(3) var<uniform> params: TsrParams;
@group(0) @binding(4) var clampedInput: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var clampedHistory: texture_storage_2d<rgba16float, write>;

var<workgroup> rcTileA: array<vec2<u32>, 400>;
var<workgroup> rcTileB: array<vec2<u32>, 400>;

fn rcPack3(v: vec3<f32>) -> vec2<u32> {
  return vec2<u32>(pack2x16float(v.xy), pack2x16float(vec2<f32>(v.z, 0.0)));
}
fn rcUnpack3(p: vec2<u32>) -> vec3<f32> {
  return vec3<f32>(unpack2x16float(p.x), unpack2x16float(p.y).x);
}
fn rcDivMod20(n: u32) -> vec2<i32> {
  let y = (n * 3277u) >> 16u;
  return vec2<i32>(i32(n - y * 20u), i32(y));
}
fn rcRing18(lane: u32) -> vec2<i32> {
  if (lane < 18u) { return vec2<i32>(i32(lane) + 1, 1); }
  if (lane < 36u) { return vec2<i32>(i32(lane) - 17, 18); }
  if (lane < 52u) { return vec2<i32>(1, i32(lane) - 34); }
  return vec2<i32>(18, i32(lane) - 50);
}

struct RcPair {
  a: vec2<u32>,
  b: vec2<u32>,
};

fn rcStep1(lx: i32, ly: i32, minL: vec2<i32>, maxL: vec2<i32>) -> RcPair {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 20;
  let y1 = clamp(ly, minL.y, maxL.y) * 20;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 20;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var a = rcUnpack3(rcTileA[u32(y0 + x0)]); var b = rcUnpack3(rcTileB[u32(y0 + x0)]);
  var inLo = a; var inHi = a; var hiLo = b; var hiHi = b;
  a = rcUnpack3(rcTileA[u32(y0 + x1)]); b = rcUnpack3(rcTileB[u32(y0 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y0 + x2)]); b = rcUnpack3(rcTileB[u32(y0 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y1 + x0)]); b = rcUnpack3(rcTileB[u32(y1 + x0)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  let cA = rcUnpack3(rcTileA[u32(y1 + x1)]); let cB = rcUnpack3(rcTileB[u32(y1 + x1)]);
  inLo = min(inLo, cA); inHi = max(inHi, cA); hiLo = min(hiLo, cB); hiHi = max(hiHi, cB);
  a = rcUnpack3(rcTileA[u32(y1 + x2)]); b = rcUnpack3(rcTileB[u32(y1 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y2 + x0)]); b = rcUnpack3(rcTileB[u32(y2 + x0)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y2 + x1)]); b = rcUnpack3(rcTileB[u32(y2 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y2 + x2)]); b = rcUnpack3(rcTileB[u32(y2 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  return RcPair(rcPack3(tsrFastClamp(cB, inLo, inHi)), rcPack3(tsrFastClamp(cA, hiLo, hiHi)));
}

@compute @workgroup_size(16, 16)
fn tsr_clamp(
  @builtin(global_invocation_id) id: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let tileOrigin = vec2<i32>(group.xy * 16u) - vec2<i32>(2);
  let minL = max(vec2<i32>(0), -tileOrigin);
  let maxL = min(vec2<i32>(19), vec2<i32>(params.inputSize) - 1 - tileOrigin);

  let p0 = tileOrigin + rcDivMod20(lane);
  rcTileA[lane] = rcPack3(tsrSmcs(tsrLoadIn(tsrInput, p0).rgb));
  rcTileB[lane] = rcPack3(tsrSmcs(tsrLoadIn(tsrHistory, p0).rgb));
  if (lane < 144u) {
    let n1 = lane + 256u;
    let p1 = tileOrigin + rcDivMod20(n1);
    rcTileA[n1] = rcPack3(tsrSmcs(tsrLoadIn(tsrInput, p1).rgb));
    rcTileB[n1] = rcPack3(tsrSmcs(tsrLoadIn(tsrHistory, p1).rgb));
  }
  workgroupBarrier();

  let cx = i32(local.x) + 2;
  let cy = i32(local.y) + 2;
  let cIdx = u32(cy * 20 + cx);
  let ownAPack = rcTileA[cIdx];
  let ownBPack = rcTileB[cIdx];
  let ownZPack = (ownAPack.y & 0xffffu) | (ownBPack.y << 16u);
  let r0 = rcStep1(cx, cy, minL, maxL);
  var r1 = RcPair(vec2<u32>(0u), vec2<u32>(0u));
  var rPos = vec2<i32>(0);
  if (lane < 68u) {
    rPos = rcRing18(lane);
    r1 = rcStep1(rPos.x, rPos.y, minL, maxL);
  }
  workgroupBarrier();
  rcTileA[cIdx] = r0.a; rcTileB[cIdx] = r0.b;
  if (lane < 68u) {
    let ri = u32(rPos.y * 20 + rPos.x);
    rcTileA[ri] = r1.a; rcTileB[ri] = r1.b;
  }
  workgroupBarrier();

  if (any(id.xy >= vec2<u32>(params.inputSize))) { return; }
  let y0 = clamp(cy - 1, minL.y, maxL.y) * 20;
  let y1 = clamp(cy, minL.y, maxL.y) * 20;
  let y2 = clamp(cy + 1, minL.y, maxL.y) * 20;
  let x0 = clamp(cx - 1, minL.x, maxL.x);
  let x1 = clamp(cx, minL.x, maxL.x);
  let x2 = clamp(cx + 1, minL.x, maxL.x);

  var a = rcUnpack3(rcTileA[u32(y0 + x0)]); var b = rcUnpack3(rcTileB[u32(y0 + x0)]);
  var inLo = a; var inHi = a; var hiLo = b; var hiHi = b;
  a = rcUnpack3(rcTileA[u32(y0 + x1)]); b = rcUnpack3(rcTileB[u32(y0 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y0 + x2)]); b = rcUnpack3(rcTileB[u32(y0 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y1 + x0)]); b = rcUnpack3(rcTileB[u32(y1 + x0)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y1 + x1)]); b = rcUnpack3(rcTileB[u32(y1 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y1 + x2)]); b = rcUnpack3(rcTileB[u32(y1 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y2 + x0)]); b = rcUnpack3(rcTileB[u32(y2 + x0)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y2 + x1)]); b = rcUnpack3(rcTileB[u32(y2 + x1)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  a = rcUnpack3(rcTileA[u32(y2 + x2)]); b = rcUnpack3(rcTileB[u32(y2 + x2)]);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);

  let ownZ = unpack2x16float(ownZPack);
  let ownA = vec3<f32>(unpack2x16float(ownAPack.x), ownZ.x);
  let ownB = vec3<f32>(unpack2x16float(ownBPack.x), ownZ.y);
  let pixel = vec2<i32>(id.xy);
  let smcsDiff = dot(abs(ownA - ownB), vec3<f32>(1.0));
  textureStore(clampedInput, pixel, vec4<f32>(tsrFastClamp(ownA, inLo, inHi), 1.0));
  textureStore(clampedHistory, pixel, vec4<f32>(tsrFastClamp(ownB, hiLo, hiHi), smcsDiff));
}
