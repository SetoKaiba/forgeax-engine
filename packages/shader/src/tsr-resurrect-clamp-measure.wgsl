// 2-stage half-fused 24x24 LDS compute UE 5.8.1 AnnihilateMutually3x3 + MeasureRejection for resurrected history.
// Exact 24x24 clampDelta.a 2-bit ballot skips non-rejected tiles early (6,920 B LDS < 8 KB, moireError = 0).
// Eliminates both full-screen rgba16float resurrectedInput and resurrectedHistory transients.
@group(0) @binding(0) var tsrInput: texture_2d<f32>;
@group(0) @binding(1) var tsrHistory: texture_2d<f32>;
@group(0) @binding(2) var tsrClampEnergy: texture_2d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var<uniform> params: TsrParams;
@group(0) @binding(5) var rawEnergy: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var rawDelta: texture_storage_2d<rgba16float, write>;

var<workgroup> rcmLds: array<u32, 1728>;
var<workgroup> rcmAnyNeed: atomic<u32>;
var<workgroup> rcmDoWork: u32;

const RCM_A_XY: u32 = 0u;
const RCM_B_XY: u32 = 576u;
const RCM_AB_Z: u32 = 1152u;

const RCM_C_XY: u32 = 0u;
const RCM_CH_Z: u32 = 400u;
const RCM_DIFF: u32 = 800u;
const RCM_H_XY: u32 = 1200u;

const RCM_BLUR_XY: u32 = 0u;
const RCM_TV_XY: u32 = 324u;
const RCM_BT_Z: u32 = 648u;

fn rcmPack111110(v: vec3<f32>) -> u32 {
  let c = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
  return u32(round(c.x * 2047.0)) | (u32(round(c.y * 2047.0)) << 11u) | (u32(round(c.z * 1023.0)) << 22u);
}
fn rcmUnpack111110(p: u32) -> TsrH3 {
  return tsrToH3(vec3<f32>(
    f32(p & 2047u) * (1.0 / 2047.0),
    f32((p >> 11u) & 2047u) * (1.0 / 2047.0),
    f32(p >> 22u) * (1.0 / 1023.0),
  ));
}
fn rcmDivMod24(n: u32) -> vec2<i32> {
  let y = (n * 2731u) >> 16u;
  return vec2<i32>(i32(n - y * 24u), i32(y));
}
fn rcmDivMod22(n: u32) -> vec2<i32> {
  let y = (n * 2979u) >> 16u;
  return vec2<i32>(i32(n - y * 22u), i32(y));
}
fn rcmRing20(lane: u32) -> vec2<i32> {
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
fn rcmRing18Local(lane: u32) -> vec2<i32> {
  if (lane < 18u) { return vec2<i32>(i32(lane), 0); }
  if (lane < 36u) { return vec2<i32>(i32(lane) - 18, 17); }
  if (lane < 52u) { return vec2<i32>(0, i32(lane) - 35); }
  return vec2<i32>(17, i32(lane) - 51);
}
fn rcmBallotBits(pos: vec2<i32>) -> u32 {
  let v = tsrLoadIn(tsrClampEnergy, pos).a;
  return select(0u, 1u, v < 0.0) | select(0u, 2u, abs(v) > 1.33);
}

fn rcmStep1(lx: i32, ly: i32, minL: vec2<i32>, maxL: vec2<i32>) -> vec3<u32> {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 24;
  let y1 = clamp(ly, minL.y, maxL.y) * 24;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 24;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var j = u32(y0 + x0);
  var z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  var a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x);
  var b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  var inLo = a; var inHi = a; var hiLo = b; var hiHi = b;

  j = u32(y0 + x1); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y0 + x2); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y1 + x0); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y1 + x1); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  let cA = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); let cB = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, cA); inHi = max(inHi, cA); hiLo = min(hiLo, cB); hiHi = max(hiHi, cB);
  j = u32(y1 + x2); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y2 + x0); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y2 + x1); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y2 + x2); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);

  let rA = tsrFastClampH3(cB, inLo, inHi);
  let rB = tsrFastClampH3(cA, hiLo, hiHi);
  return vec3<u32>(tsrStoreLds2(rA.xy), tsrStoreLds2(rB.xy), tsrStoreLds2(TsrH2(rA.z, rB.z)));
}

struct RcmStep2Out {
  cxy: u32,
  chz: u32,
  diff: u32,
  hxy: u32,
};

fn rcmStep2(
  lx: i32,
  ly: i32,
  tileOrigin: vec2<i32>,
  minL: vec2<i32>,
  maxL: vec2<i32>,
  needHistory: bool,
) -> RcmStep2Out {
  let y0 = clamp(ly - 1, minL.y, maxL.y) * 24;
  let y1 = clamp(ly, minL.y, maxL.y) * 24;
  let y2 = clamp(ly + 1, minL.y, maxL.y) * 24;
  let x0 = clamp(lx - 1, minL.x, maxL.x);
  let x1 = clamp(lx, minL.x, maxL.x);
  let x2 = clamp(lx + 1, minL.x, maxL.x);

  var j = u32(y0 + x0);
  var z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  var a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x);
  var b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  var inLo = a; var inHi = a; var hiLo = b; var hiHi = b;

  j = u32(y0 + x1); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y0 + x2); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y1 + x0); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y1 + x1); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y1 + x2); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y2 + x0); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y2 + x1); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);
  j = u32(y2 + x2); z = tsrLoadLds2(rcmLds[RCM_AB_Z + j]);
  a = TsrH3(tsrLoadLds2(rcmLds[RCM_A_XY + j]), z.x); b = TsrH3(tsrLoadLds2(rcmLds[RCM_B_XY + j]), z.y);
  inLo = min(inLo, a); inHi = max(inHi, a); hiLo = min(hiLo, b); hiHi = max(hiHi, b);

  let pos = tileOrigin + vec2<i32>(lx, ly);
  let ownAF = tsrSmcs(tsrLoadIn(tsrInput, pos).rgb);
  let ownA = tsrToH3(ownAF);
  let c = tsrFastClampH3(ownA, inLo, inHi);
  var h = TsrH3(0.0);
  if (needHistory) {
    let ownB = tsrToH3(tsrSmcs(tsrLoadIn(tsrHistory, pos).rgb));
    h = tsrFastClampH3(ownB, hiLo, hiHi);
  }
  return RcmStep2Out(
    tsrStoreLds2(c.xy),
    tsrStoreLds2(TsrH2(c.z, h.z)),
    rcmPack111110(abs(ownAF - vec3<f32>(c))),
    tsrStoreLds2(h.xy),
  );
}

struct RcmStep3Core {
  bt: vec3<u32>,
  filtHist: vec3<f32>,
  boxSize: vec3<f32>,
};

fn rcmStep3Core(vx: i32, vy: i32, min18: vec2<i32>, max18: vec2<i32>) -> RcmStep3Core {
  let hy0 = clamp(vy - 1, min18.y, max18.y);
  let hy1 = clamp(vy, min18.y, max18.y);
  let hy2 = clamp(vy + 1, min18.y, max18.y);
  let hx0 = clamp(vx - 1, min18.x, max18.x);
  let hx1 = clamp(vx, min18.x, max18.x);
  let hx2 = clamp(vx + 1, min18.x, max18.x);

  let uRow0 = (hy0 + 1) * 20; let uRow1 = (hy1 + 1) * 20; let uRow2 = (hy2 + 1) * 20;
  let ux0 = hx0 + 1; let ux1 = hx1 + 1; let ux2 = hx2 + 1;
  let vRow0 = hy0 * 18; let vRow1 = hy1 * 18; let vRow2 = hy2 * 18;

  // Corners
  var ju = u32(uRow0 + ux0); var jv = u32(vRow0 + hx0);
  var z = tsrLoadLds2(rcmLds[RCM_CH_Z + ju]);
  var c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + ju]), z.x);
  var h = TsrH3(tsrLoadLds2(rcmLds[RCM_H_XY + jv]), z.y);
  var cLo = c; var cHi = c; var sumC = c; var cornerC = c;
  var cornerH = h; var sumD = rcmUnpack111110(rcmLds[RCM_DIFF + ju]);

  ju = u32(uRow0 + ux2); jv = u32(vRow0 + hx2);
  z = tsrLoadLds2(rcmLds[RCM_CH_Z + ju]);
  c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + ju]), z.x); h = TsrH3(tsrLoadLds2(rcmLds[RCM_H_XY + jv]), z.y);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; cornerC += c;
  cornerH += h; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + ju]);

  ju = u32(uRow2 + ux0); jv = u32(vRow2 + hx0);
  z = tsrLoadLds2(rcmLds[RCM_CH_Z + ju]);
  c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + ju]), z.x); h = TsrH3(tsrLoadLds2(rcmLds[RCM_H_XY + jv]), z.y);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; cornerC += c;
  cornerH += h; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + ju]);

  ju = u32(uRow2 + ux2); jv = u32(vRow2 + hx2);
  z = tsrLoadLds2(rcmLds[RCM_CH_Z + ju]);
  c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + ju]), z.x); h = TsrH3(tsrLoadLds2(rcmLds[RCM_H_XY + jv]), z.y);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; cornerC += c;
  cornerH += h; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + ju]);

  // Edges
  ju = u32(uRow0 + ux1); jv = u32(vRow0 + hx1);
  z = tsrLoadLds2(rcmLds[RCM_CH_Z + ju]);
  c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + ju]), z.x); h = TsrH3(tsrLoadLds2(rcmLds[RCM_H_XY + jv]), z.y);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; var edgeC = c;
  var edgeH = h; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + ju]);

  ju = u32(uRow1 + ux0); jv = u32(vRow1 + hx0);
  z = tsrLoadLds2(rcmLds[RCM_CH_Z + ju]);
  c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + ju]), z.x); h = TsrH3(tsrLoadLds2(rcmLds[RCM_H_XY + jv]), z.y);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; edgeC += c;
  edgeH += h; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + ju]);

  ju = u32(uRow1 + ux2); jv = u32(vRow1 + hx2);
  z = tsrLoadLds2(rcmLds[RCM_CH_Z + ju]);
  c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + ju]), z.x); h = TsrH3(tsrLoadLds2(rcmLds[RCM_H_XY + jv]), z.y);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; edgeC += c;
  edgeH += h; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + ju]);

  ju = u32(uRow2 + ux1); jv = u32(vRow2 + hx1);
  z = tsrLoadLds2(rcmLds[RCM_CH_Z + ju]);
  c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + ju]), z.x); h = TsrH3(tsrLoadLds2(rcmLds[RCM_H_XY + jv]), z.y);
  cLo = min(cLo, c); cHi = max(cHi, c); sumC += c; edgeC += c;
  edgeH += h; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + ju]);

  // Center
  ju = u32(uRow1 + ux1); jv = u32(vRow1 + hx1);
  z = tsrLoadLds2(rcmLds[RCM_CH_Z + ju]);
  let c11 = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + ju]), z.x);
  let h11 = TsrH3(tsrLoadLds2(rcmLds[RCM_H_XY + jv]), z.y);
  let d11 = rcmUnpack111110(rcmLds[RCM_DIFF + ju]);
  cLo = min(cLo, c11); cHi = max(cHi, c11); sumC += c11; sumD += d11;

  let blur = cornerC * TsrH(0.0625) + edgeC * TsrH(0.125) + c11 * TsrH(0.25);
  let filtHist = cornerH * TsrH(0.0625) + edgeH * TsrH(0.125) + h11 * TsrH(0.25);
  let tv = min(abs(TsrH(1.125) * d11 - TsrH(0.125) * sumD), abs(TsrH(1.125) * c11 - TsrH(0.125) * sumC));
  return RcmStep3Core(
    vec3<u32>(tsrStoreLds2(blur.xy), tsrStoreLds2(tv.xy), tsrStoreLds2(TsrH2(blur.z, tv.z))),
    vec3<f32>(filtHist),
    vec3<f32>(cHi - cLo),
  );
}

fn rcmStep3Border(ux: i32, uy: i32, min20: vec2<i32>, max20: vec2<i32>) -> vec3<u32> {
  let y0 = clamp(uy - 1, min20.y, max20.y) * 20;
  let y1 = clamp(uy, min20.y, max20.y) * 20;
  let y2 = clamp(uy + 1, min20.y, max20.y) * 20;
  let x0 = clamp(ux - 1, min20.x, max20.x);
  let x1 = clamp(ux, min20.x, max20.x);
  let x2 = clamp(ux + 1, min20.x, max20.x);

  var j = u32(y0 + x0);
  var c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + j]), tsrLoadLds2(rcmLds[RCM_CH_Z + j]).x);
  var sumC = c; var cornerC = c; var sumD = rcmUnpack111110(rcmLds[RCM_DIFF + j]);
  j = u32(y0 + x2); c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + j]), tsrLoadLds2(rcmLds[RCM_CH_Z + j]).x);
  sumC += c; cornerC += c; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + j]);
  j = u32(y2 + x0); c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + j]), tsrLoadLds2(rcmLds[RCM_CH_Z + j]).x);
  sumC += c; cornerC += c; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + j]);
  j = u32(y2 + x2); c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + j]), tsrLoadLds2(rcmLds[RCM_CH_Z + j]).x);
  sumC += c; cornerC += c; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + j]);

  j = u32(y0 + x1); c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + j]), tsrLoadLds2(rcmLds[RCM_CH_Z + j]).x);
  sumC += c; var edgeC = c; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + j]);
  j = u32(y1 + x0); c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + j]), tsrLoadLds2(rcmLds[RCM_CH_Z + j]).x);
  sumC += c; edgeC += c; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + j]);
  j = u32(y1 + x2); c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + j]), tsrLoadLds2(rcmLds[RCM_CH_Z + j]).x);
  sumC += c; edgeC += c; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + j]);
  j = u32(y2 + x1); c = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + j]), tsrLoadLds2(rcmLds[RCM_CH_Z + j]).x);
  sumC += c; edgeC += c; sumD += rcmUnpack111110(rcmLds[RCM_DIFF + j]);

  j = u32(y1 + x1);
  let c11 = TsrH3(tsrLoadLds2(rcmLds[RCM_C_XY + j]), tsrLoadLds2(rcmLds[RCM_CH_Z + j]).x);
  let d11 = rcmUnpack111110(rcmLds[RCM_DIFF + j]);
  sumC += c11; sumD += d11;
  let blur = cornerC * TsrH(0.0625) + edgeC * TsrH(0.125) + c11 * TsrH(0.25);
  let tv = min(abs(TsrH(1.125) * d11 - TsrH(0.125) * sumD), abs(TsrH(1.125) * c11 - TsrH(0.125) * sumC));
  return vec3<u32>(tsrStoreLds2(blur.xy), tsrStoreLds2(tv.xy), tsrStoreLds2(TsrH2(blur.z, tv.z)));
}

@compute @workgroup_size(16, 16)
fn tsr_resurrect_clamp_measure(
  @builtin(global_invocation_id) id: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  if (lane == 0u) {
    atomicStore(&rcmAnyNeed, 0u);
    rcmDoWork = 0u;
  }
  workgroupBarrier();

  let groupOrigin = vec2<i32>(group.xy * 16u);
  let tileOrigin = groupOrigin - vec2<i32>(4);
  let n1 = lane + 256u;
  var flags = rcmBallotBits(tileOrigin + rcmDivMod24(lane));
  flags |= rcmBallotBits(tileOrigin + rcmDivMod24(n1));
  if (lane < 64u) {
    flags |= rcmBallotBits(tileOrigin + rcmDivMod24(lane + 512u));
  }
  if (flags != 0u) { atomicOr(&rcmAnyNeed, flags); }
  workgroupBarrier();
  if (lane == 0u) { rcmDoWork = atomicLoad(&rcmAnyNeed); }
  if (workgroupUniformLoad(&rcmDoWork) != 3u) { return; }

  let minL = max(vec2<i32>(0), -tileOrigin);
  let maxL = min(vec2<i32>(23), vec2<i32>(params.inputSize) - 1 - tileOrigin);

  // Step 0: load 24x24 SMCS input & resurrected guide into Phase A.
  let p0 = tileOrigin + rcmDivMod24(lane);
  let a0 = tsrToH3(tsrSmcs(tsrLoadIn(tsrInput, p0).rgb));
  let b0 = tsrToH3(tsrSmcs(tsrLoadIn(tsrHistory, p0).rgb));
  rcmLds[RCM_A_XY + lane] = tsrStoreLds2(a0.xy);
  rcmLds[RCM_B_XY + lane] = tsrStoreLds2(b0.xy);
  rcmLds[RCM_AB_Z + lane] = tsrStoreLds2(TsrH2(a0.z, b0.z));
  let p1 = tileOrigin + rcmDivMod24(n1);
  let a1 = tsrToH3(tsrSmcs(tsrLoadIn(tsrInput, p1).rgb));
  let b1 = tsrToH3(tsrSmcs(tsrLoadIn(tsrHistory, p1).rgb));
  rcmLds[RCM_A_XY + n1] = tsrStoreLds2(a1.xy);
  rcmLds[RCM_B_XY + n1] = tsrStoreLds2(b1.xy);
  rcmLds[RCM_AB_Z + n1] = tsrStoreLds2(TsrH2(a1.z, b1.z));
  if (lane < 64u) {
    let n2 = lane + 512u;
    let p2 = tileOrigin + rcmDivMod24(n2);
    let a2 = tsrToH3(tsrSmcs(tsrLoadIn(tsrInput, p2).rgb));
    let b2 = tsrToH3(tsrSmcs(tsrLoadIn(tsrHistory, p2).rgb));
    rcmLds[RCM_A_XY + n2] = tsrStoreLds2(a2.xy);
    rcmLds[RCM_B_XY + n2] = tsrStoreLds2(b2.xy);
    rcmLds[RCM_AB_Z + n2] = tsrStoreLds2(TsrH2(a2.z, b2.z));
  }
  workgroupBarrier();

  // Step 1: AnnihilateMutually pass 1 (22x22 -> [1..22]) in-place in Phase A.
  let c1_0 = rcmDivMod22(lane) + vec2<i32>(1);
  let r1_0 = rcmStep1(c1_0.x, c1_0.y, minL, maxL);
  var c1_1 = vec2<i32>(0);
  var r1_1 = vec3<u32>(0u);
  if (lane < 228u) {
    c1_1 = rcmDivMod22(n1) + vec2<i32>(1);
    r1_1 = rcmStep1(c1_1.x, c1_1.y, minL, maxL);
  }
  workgroupBarrier();
  let i1_0 = u32(c1_0.y * 24 + c1_0.x);
  rcmLds[RCM_A_XY + i1_0] = r1_0.x; rcmLds[RCM_B_XY + i1_0] = r1_0.y; rcmLds[RCM_AB_Z + i1_0] = r1_0.z;
  if (lane < 228u) {
    let i1_1 = u32(c1_1.y * 24 + c1_1.x);
    rcmLds[RCM_A_XY + i1_1] = r1_1.x; rcmLds[RCM_B_XY + i1_1] = r1_1.y; rcmLds[RCM_AB_Z + i1_1] = r1_1.z;
  }
  workgroupBarrier();

  // Step 2: AnnihilateMutually pass 2 (20x20 -> [2..21]) into Phase B.
  let cx = i32(local.x) + 4;
  let cy = i32(local.y) + 4;
  let s2_0 = rcmStep2(cx, cy, tileOrigin, minL, maxL, true);
  var r2Pos = vec2<i32>(0);
  var r2In18 = false;
  var s2_1 = RcmStep2Out(0u, 0u, 0u, 0u);
  if (lane < 144u) {
    r2Pos = rcmRing20(lane);
    r2In18 = r2Pos.x >= 3 && r2Pos.x <= 20 && r2Pos.y >= 3 && r2Pos.y <= 20;
    s2_1 = rcmStep2(r2Pos.x, r2Pos.y, tileOrigin, minL, maxL, r2In18);
  }
  workgroupBarrier();
  let u2_0 = u32((cy - 2) * 20 + (cx - 2));
  let v2_0 = u32((cy - 3) * 18 + (cx - 3));
  rcmLds[RCM_C_XY + u2_0] = s2_0.cxy; rcmLds[RCM_CH_Z + u2_0] = s2_0.chz; rcmLds[RCM_DIFF + u2_0] = s2_0.diff;
  rcmLds[RCM_H_XY + v2_0] = s2_0.hxy;
  if (lane < 144u) {
    let u2_1 = u32((r2Pos.y - 2) * 20 + (r2Pos.x - 2));
    rcmLds[RCM_C_XY + u2_1] = s2_1.cxy; rcmLds[RCM_CH_Z + u2_1] = s2_1.chz; rcmLds[RCM_DIFF + u2_1] = s2_1.diff;
    if (r2In18) {
      let v2_1 = u32((r2Pos.y - 3) * 18 + (r2Pos.x - 3));
      rcmLds[RCM_H_XY + v2_1] = s2_1.hxy;
    }
  }
  workgroupBarrier();

  // Step 3: Blur + TV (18x18 -> [0..17]) into Phase C.
  let min20 = max(vec2<i32>(0), minL - vec2<i32>(2));
  let max20 = min(vec2<i32>(19), maxL - vec2<i32>(2));
  let min18 = max(vec2<i32>(0), minL - vec2<i32>(3));
  let max18 = min(vec2<i32>(17), maxL - vec2<i32>(3));
  let vx = i32(local.x) + 1;
  let vy = i32(local.y) + 1;
  let core = rcmStep3Core(vx, vy, min18, max18);
  var bPos = vec2<i32>(0);
  var border = vec3<u32>(0u);
  if (lane < 68u) {
    bPos = rcmRing18Local(lane);
    border = rcmStep3Border(bPos.x + 1, bPos.y + 1, min20, max20);
  }
  workgroupBarrier();
  let cIdx = u32(vy * 18 + vx);
  rcmLds[RCM_BLUR_XY + cIdx] = core.bt.x; rcmLds[RCM_TV_XY + cIdx] = core.bt.y; rcmLds[RCM_BT_Z + cIdx] = core.bt.z;
  if (lane < 68u) {
    let bIdx = u32(bPos.y * 18 + bPos.x);
    rcmLds[RCM_BLUR_XY + bIdx] = border.x; rcmLds[RCM_TV_XY + bIdx] = border.y; rcmLds[RCM_BT_Z + bIdx] = border.z;
  }
  workgroupBarrier();

  if (any(id.xy >= vec2<u32>(params.inputSize))) { return; }
  // Step 4: MeasureRejection (16x16 core -> [1..16] in Phase C, moireError = 0).
  let error = vec3<f32>(TSR_QUANTIZATION_ERROR);
  let y0 = clamp(vy - 1, min18.y, max18.y) * 18;
  let y1 = clamp(vy, min18.y, max18.y) * 18;
  let y2 = clamp(vy + 1, min18.y, max18.y) * 18;
  let x0 = clamp(vx - 1, min18.x, max18.x);
  let x1 = clamp(vx, min18.x, max18.x);
  let x2 = clamp(vx + 1, min18.x, max18.x);

  // Corners
  var j = u32(y0 + x0); var z = tsrLoadLds2(rcmLds[RCM_BT_Z + j]);
  var b = TsrH3(tsrLoadLds2(rcmLds[RCM_BLUR_XY + j]), z.x);
  var boxLowH = b; var boxHighH = b;
  var cornerT = TsrH3(tsrLoadLds2(rcmLds[RCM_TV_XY + j]), z.y);
  j = u32(y0 + x2); z = tsrLoadLds2(rcmLds[RCM_BT_Z + j]); b = TsrH3(tsrLoadLds2(rcmLds[RCM_BLUR_XY + j]), z.x);
  boxLowH = min(boxLowH, b); boxHighH = max(boxHighH, b); cornerT += TsrH3(tsrLoadLds2(rcmLds[RCM_TV_XY + j]), z.y);
  j = u32(y2 + x0); z = tsrLoadLds2(rcmLds[RCM_BT_Z + j]); b = TsrH3(tsrLoadLds2(rcmLds[RCM_BLUR_XY + j]), z.x);
  boxLowH = min(boxLowH, b); boxHighH = max(boxHighH, b); cornerT += TsrH3(tsrLoadLds2(rcmLds[RCM_TV_XY + j]), z.y);
  j = u32(y2 + x2); z = tsrLoadLds2(rcmLds[RCM_BT_Z + j]); b = TsrH3(tsrLoadLds2(rcmLds[RCM_BLUR_XY + j]), z.x);
  boxLowH = min(boxLowH, b); boxHighH = max(boxHighH, b); cornerT += TsrH3(tsrLoadLds2(rcmLds[RCM_TV_XY + j]), z.y);

  // Edges
  j = u32(y0 + x1); z = tsrLoadLds2(rcmLds[RCM_BT_Z + j]); b = TsrH3(tsrLoadLds2(rcmLds[RCM_BLUR_XY + j]), z.x);
  boxLowH = min(boxLowH, b); boxHighH = max(boxHighH, b);
  var edgeT = TsrH3(tsrLoadLds2(rcmLds[RCM_TV_XY + j]), z.y);
  j = u32(y1 + x0); z = tsrLoadLds2(rcmLds[RCM_BT_Z + j]); b = TsrH3(tsrLoadLds2(rcmLds[RCM_BLUR_XY + j]), z.x);
  boxLowH = min(boxLowH, b); boxHighH = max(boxHighH, b); edgeT += TsrH3(tsrLoadLds2(rcmLds[RCM_TV_XY + j]), z.y);
  j = u32(y1 + x2); z = tsrLoadLds2(rcmLds[RCM_BT_Z + j]); b = TsrH3(tsrLoadLds2(rcmLds[RCM_BLUR_XY + j]), z.x);
  boxLowH = min(boxLowH, b); boxHighH = max(boxHighH, b); edgeT += TsrH3(tsrLoadLds2(rcmLds[RCM_TV_XY + j]), z.y);
  j = u32(y2 + x1); z = tsrLoadLds2(rcmLds[RCM_BT_Z + j]); b = TsrH3(tsrLoadLds2(rcmLds[RCM_BLUR_XY + j]), z.x);
  boxLowH = min(boxLowH, b); boxHighH = max(boxHighH, b); edgeT += TsrH3(tsrLoadLds2(rcmLds[RCM_TV_XY + j]), z.y);

  // Center
  j = u32(y1 + x1); z = tsrLoadLds2(rcmLds[RCM_BT_Z + j]);
  let filteredInputH = TsrH3(tsrLoadLds2(rcmLds[RCM_BLUR_XY + j]), z.x);
  boxLowH = min(boxLowH, filteredInputH); boxHighH = max(boxHighH, filteredInputH);
  let variation = vec3<f32>(cornerT * TsrH(0.0625) + edgeT * TsrH(0.125) + TsrH3(tsrLoadLds2(rcmLds[RCM_TV_XY + j]), z.y) * TsrH(0.25));
  let filteredInput = vec3<f32>(filteredInputH);

  let pixel = vec2<i32>(id.xy);
  let inputBoxSize = core.boxSize;
  var clampError = max(error, variation);
  clampError = max(clampError, inputBoxSize * (TSR_FILTERING_WEIGHT * 0.25));
  clampError = clampError + error;
  let boxLow = vec3<f32>(boxLowH) - clampError;
  let boxHigh = vec3<f32>(boxHighH) + clampError;
  let filteredHistory = core.filtHist;
  let clampedFiltered = tsrFastClamp(filteredHistory, boxLow, boxHigh);
  let clampedEnergy = abs(clampedFiltered - filteredHistory);
  let boxSize = inputBoxSize * TSR_FILTERING_WEIGHT + error * (2.0 * TSR_FILTERING_WEIGHT);
  let delta = max(abs(filteredInput - filteredHistory), boxSize);
  let factor = saturate(vec3<f32>(1.0) - clampedEnergy / delta);
  textureStore(rawEnergy, pixel, vec4<f32>(clampedEnergy, tsrMin3(factor)));
  textureStore(rawDelta, pixel, vec4<f32>(delta, 1.0));
}
