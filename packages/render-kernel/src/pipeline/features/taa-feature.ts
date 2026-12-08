// Temporal Anti-Aliasing (TAA) KernelRenderFeature on KernelRenderGraph:
//   - Halton(2, 3) sub-pixel jitter sequence helper for camera projection jitter
//   - Reprojection via `prevViewProj * invCurrViewProj` using scene depth
//   - 3x3 YCoCg variance clipping neighborhood clamp + Reinhard luminance-weighted temporal resolve
//   - Shared-memory compute resolve on compute-capable devices (raster fallback for WebGL2/MSAA)
//   - Managed double-buffered RGBA16F history via `TemporalHistoryPool`
// Executes identically across Dawn WebGPU and Native Rust wgpu (Metal/DX12/Vulkan).

import type { KernelOwnedAssetApi } from '../../contract.js';
import { TEXTURE_FORMAT_RGBA16_FLOAT } from '../../dynamic-texture.js';
import { type KernelError, ok, type Result } from '../../errors.js';
import { TemporalHistoryPool, type TemporalHistorySlot } from '../../graph/temporal-history.js';
import type {
  KernelGraphTextureHandle,
  KernelRenderFeature,
  KernelRenderFeatureStage,
} from '../../graph/types.js';
import type { BindingSetId, SamplerId, ShaderProgramId } from '../../handles.js';
import { kernelMat4Invert, kernelMat4Multiply } from '../math.js';
import type { KernelStandardPipelineFrame } from '../types.js';

const STORAGE_HISTORY_USAGE = 0x01 | 0x02 | 0x04 | 0x08 | 0x10;

/** Standard Halton radical-inverse sequence in `(0, 1)`. */
export function haltonSequence(index: number, base: number): number {
  let result = 0;
  let f = 1 / base;
  let i = Math.max(1, index | 0);
  while (i > 0) {
    result += f * (i % base);
    i = Math.floor(i / base);
    f /= base;
  }
  return result;
}

/**
 * Computes Halton(2, 3) sub-pixel jitter offsets in NDC space (`[-1/w, +1/w]`, `[-1/h, +1/h]`)
 * suitable for adding to projection matrix elements `[8]` and `[9]`.
 */
export function haltonJitterNdc(
  frameIndex: number,
  width: number,
  height: number,
  out: [number, number],
  period = 16,
): [number, number] {
  const sample = (Math.abs(frameIndex | 0) % Math.max(1, period | 0)) + 1;
  const jx = (haltonSequence(sample, 2) - 0.5) * 2;
  const jy = (haltonSequence(sample, 3) - 0.5) * 2;
  out[0] = width > 0 ? jx / width : 0;
  out[1] = height > 0 ? jy / height : 0;
  return out;
}

function taaColorHelpersWgsl(useF16: boolean): string {
  if (useF16) {
    return /* wgsl */ `
fn rgb_to_ycocg_h(c: vec3<f16>) -> vec3<f16> {
  let y = 0.25h * c.r + 0.5h * c.g + 0.25h * c.b;
  let co = 0.5h * c.r - 0.5h * c.b;
  let cg = -0.25h * c.r + 0.5h * c.g - 0.25h * c.b;
  return vec3<f16>(y, co, cg);
}

fn ycocg_to_rgb_h(c: vec3<f16>) -> vec3<f16> {
  let r = c.x + c.y - c.z;
  let g = c.x + c.z;
  let b = c.x - c.y - c.z;
  return max(vec3<f16>(r, g, b), vec3<f16>(0.0h));
}

fn luma_h(c: vec3<f16>) -> f16 {
  return dot(c, vec3<f16>(0.2126h, 0.7152h, 0.0722h));
}

fn reinhard_tonemap_h(c: vec3<f32>) -> vec3<f16> {
  let ch = vec3<f16>(clamp(c, vec3<f32>(0.0), vec3<f32>(65504.0)));
  return ch / (1.0h + luma_h(ch));
}

fn reinhard_inverse_h(c: vec3<f16>) -> vec3<f32> {
  let denom = max(1.0 - f32(luma_h(c)), 1e-4);
  return vec3<f32>(c) / denom;
}`;
  }
  return /* wgsl */ `
fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
  let y = 0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
  let co = 0.5 * c.r - 0.5 * c.b;
  let cg = -0.25 * c.r + 0.5 * c.g - 0.25 * c.b;
  return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
  let r = c.x + c.y - c.z;
  let g = c.x + c.z;
  let b = c.x - c.y - c.z;
  return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn reinhard_tonemap(c: vec3<f32>) -> vec3<f32> {
  return c / (1.0 + luma(max(c, vec3<f32>(0.0))));
}

fn reinhard_inverse(c: vec3<f32>) -> vec3<f32> {
  return c / max(1.0 - luma(c), 1e-4);
}`;
}

export function buildTaaResolveWgsl(msaaDepth: boolean, fastMode = false, useF16 = false): string {
  const depthType = msaaDepth ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  const depthDims = msaaDepth
    ? 'vec2<i32>(textureDimensions(t_depth))'
    : 'vec2<i32>(textureDimensions(t_depth, 0))';
  const enableHeader = useF16 ? 'enable f16;\n' : '';
  const depthLoop = fastMode
    ? `    closest_depth = min(closest_depth, textureLoad(t_depth, clamp(dp + vec2<i32>(-1, 0), vec2<i32>(0), d_max), 0));
    closest_depth = min(closest_depth, textureLoad(t_depth, clamp(dp + vec2<i32>(1, 0), vec2<i32>(0), d_max), 0));
    closest_depth = min(closest_depth, textureLoad(t_depth, clamp(dp + vec2<i32>(0, -1), vec2<i32>(0), d_max), 0));
    closest_depth = min(closest_depth, textureLoad(t_depth, clamp(dp + vec2<i32>(0, 1), vec2<i32>(0), d_max), 0));`
    : `    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
      for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        if (dx == 0 && dy == 0) { continue; }
        let sp = clamp(dp + vec2<i32>(dx, dy), vec2<i32>(0), d_max);
        closest_depth = min(closest_depth, textureLoad(t_depth, sp, 0));
      }
    }`;
  const yccType = useF16 ? 'vec3<f16>' : 'vec3<f32>';
  const toYcc = (rgbExpr: string) =>
    useF16
      ? `rgb_to_ycocg_h(reinhard_tonemap_h(${rgbExpr}))`
      : `rgb_to_ycocg(reinhard_tonemap(${rgbExpr}))`;
  const invTapCount = fastMode ? (useF16 ? '0.2h' : '0.2') : useF16 ? '0.11111111h' : '(1.0 / 9.0)';
  const colorLoop = fastMode
    ? `  let n_l = ${toYcc('max(textureLoad(t_curr, clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px), 0).rgb, vec3<f32>(0.0))')};
  let n_r = ${toYcc('max(textureLoad(t_curr, clamp(px + vec2<i32>(1, 0), vec2<i32>(0), max_px), 0).rgb, vec3<f32>(0.0))')};
  let n_u = ${toYcc('max(textureLoad(t_curr, clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px), 0).rgb, vec3<f32>(0.0))')};
  let n_d = ${toYcc('max(textureLoad(t_curr, clamp(px + vec2<i32>(0, 1), vec2<i32>(0), max_px), 0).rgb, vec3<f32>(0.0))')};
  let m1 = curr_ycc + n_l + n_r + n_u + n_d;
  let m2 = curr_ycc * curr_ycc + n_l * n_l + n_r * n_r + n_u * n_u + n_d * n_d;`
    : `  var m1 = curr_ycc;
  var m2 = curr_ycc * curr_ycc;
  for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
    for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
      if (ox == 0 && oy == 0) { continue; }
      let sp = clamp(px + vec2<i32>(ox, oy), vec2<i32>(0), max_px);
      let s_ycc = ${toYcc('max(textureLoad(t_curr, sp, 0).rgb, vec3<f32>(0.0))')};
      m1 = m1 + s_ycc;
      m2 = m2 + s_ycc * s_ycc;
    }
  }`;
  const resolveBody = useF16
    ? `  let mean = m1 * ${invTapCount};
  let variance = max(m2 * ${invTapCount} - mean * mean, vec3<f16>(0.0h));
  let sigma = sqrt(variance);
  let gamma = f16(max(u_taa.params.y, 0.5));
  let box_min = mean - sigma * gamma;
  let box_max = mean + sigma * gamma;

  let hist_ycc = clamp(rgb_to_ycocg_h(reinhard_tonemap_h(hist_raw)), box_min, box_max);
  let blend = f16(clamp(u_taa.params.x, 0.0, 0.96));
  let resolved_ycc = mix(curr_ycc, hist_ycc, blend);
  let resolved_rgb = reinhard_inverse_h(ycocg_to_rgb_h(resolved_ycc));`
    : `  let mean = m1 * ${invTapCount};
  let variance = max(m2 * ${invTapCount} - mean * mean, vec3<f32>(0.0));
  let sigma = sqrt(variance);
  let gamma = max(u_taa.params.y, 0.5);
  let box_min = mean - sigma * gamma;
  let box_max = mean + sigma * gamma;

  let hist_ycc = clamp(rgb_to_ycocg(reinhard_tonemap(hist_raw)), box_min, box_max);
  let blend = clamp(u_taa.params.x, 0.0, 0.96);
  let resolved_ycc = mix(curr_ycc, hist_ycc, blend);
  let resolved_rgb = reinhard_inverse(ycocg_to_rgb(resolved_ycc));`;

  return /* wgsl */ `${enableHeader}
struct TaaUniforms {
  curr_to_prev_clip: mat4x4<f32>,
  // x: blendFactor, y: varianceGamma, z: historyValid (0 or 1), w: stationary (0 or 1)
  params: vec4<f32>,
  // xy: invResolution, zw: jitterNdc
  screen: vec4<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(p.x, 1.0 - p.y));
}

@group(0) @binding(0) var<uniform> u_taa: TaaUniforms;
@group(0) @binding(1) var t_curr: texture_2d<f32>;
@group(0) @binding(2) var t_hist: texture_2d<f32>;
@group(0) @binding(3) var t_depth: ${depthType};
@group(0) @binding(4) var s_lin: sampler;
${taaColorHelpersWgsl(useF16)}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(t_curr, 0));
  let max_px = dims - vec2<i32>(1);
  let px = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), max_px);
  let curr_rgba = textureLoad(t_curr, px, 0);
  let curr_rgb = max(curr_rgba.rgb, vec3<f32>(0.0));

  if (u_taa.params.z < 0.5) {
    return vec4<f32>(curr_rgb, curr_rgba.a);
  }

  var hist_raw = vec3<f32>(0.0);
  if (u_taa.params.w > 0.5) {
    hist_raw = max(textureLoad(t_hist, px, 0).rgb, vec3<f32>(0.0));
    if (all(abs(hist_raw - curr_rgb) < vec3<f32>(1e-5))) {
      return vec4<f32>(curr_rgb, curr_rgba.a);
    }
  } else {
    let d_dims = ${depthDims};
    let d_max = d_dims - vec2<i32>(1);
    let dp = clamp(vec2<i32>(in.uv * vec2<f32>(d_dims)), vec2<i32>(0), d_max);
    var closest_depth = textureLoad(t_depth, dp, 0);
${depthLoop}

    let ndc_curr = vec4<f32>(in.uv.x * 2.0 - 1.0, (1.0 - in.uv.y) * 2.0 - 1.0, closest_depth, 1.0);
    let prev_clip = u_taa.curr_to_prev_clip * ndc_curr;
    if (prev_clip.w <= 1e-5) {
      return vec4<f32>(curr_rgb, curr_rgba.a);
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);

    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
      return vec4<f32>(curr_rgb, curr_rgba.a);
    }
    hist_raw = max(textureSampleLevel(t_hist, s_lin, prev_uv, 0.0).rgb, vec3<f32>(0.0));
  }

  let curr_ycc: ${yccType} = ${toYcc('curr_rgb')};
${colorLoop}
${resolveBody}
  return vec4<f32>(resolved_rgb, curr_rgba.a);
}
`;
}

export function buildTaaComputeResolveWgsl(fastMode = false, useF16 = false): string {
  const enableHeader = useF16 ? 'enable f16;\n' : '';
  const yccType = useF16 ? 'vec3<f16>' : 'vec3<f32>';
  const toYcc = (rgbExpr: string) =>
    useF16
      ? `rgb_to_ycocg_h(reinhard_tonemap_h(${rgbExpr}))`
      : `rgb_to_ycocg(reinhard_tonemap(${rgbExpr}))`;
  const invTapCount = fastMode ? (useF16 ? '0.2h' : '0.2') : useF16 ? '0.11111111h' : '(1.0 / 9.0)';
  const ldsIndices = fastMode
    ? `  let i_c = (ly + 1u) * 10u + (lx + 1u);
  let i_l = i_c - 1u;
  let i_r = i_c + 1u;
  let i_u = i_c - 10u;
  let i_d = i_c + 10u;`
    : `  let i_c = (ly + 1u) * 10u + (lx + 1u);
  let r0 = i_c - 11u;
  let r1 = i_c - 1u;
  let r2 = i_c + 9u;`;
  const ldsGather = fastMode
    ? `    let closest_depth = min(tile_depth[i_c], min(min(tile_depth[i_l], tile_depth[i_r]), min(tile_depth[i_u], tile_depth[i_d])));`
    : `    let d_row0 = min(tile_depth[r0], min(tile_depth[r0 + 1u], tile_depth[r0 + 2u]));
    let d_row1 = min(tile_depth[r1], min(tile_depth[i_c], tile_depth[r1 + 2u]));
    let d_row2 = min(tile_depth[r2], min(tile_depth[r2 + 1u], tile_depth[r2 + 2u]));
    let closest_depth = min(d_row0, min(d_row1, d_row2));`;
  const ldsMoments = fastMode
    ? `  let y_l = tile_ycc[i_l];
  let y_r = tile_ycc[i_r];
  let y_u = tile_ycc[i_u];
  let y_d = tile_ycc[i_d];
  let m1 = curr_ycc + y_l + y_r + y_u + y_d;
  let m2 = curr_ycc * curr_ycc + y_l * y_l + y_r * y_r + y_u * y_u + y_d * y_d;`
    : `  let y00 = tile_ycc[r0];
  let y01 = tile_ycc[r0 + 1u];
  let y02 = tile_ycc[r0 + 2u];
  let y10 = tile_ycc[r1];
  let y12 = tile_ycc[r1 + 2u];
  let y20 = tile_ycc[r2];
  let y21 = tile_ycc[r2 + 1u];
  let y22 = tile_ycc[r2 + 2u];
  let m1 = y00 + y01 + y02 + y10 + curr_ycc + y12 + y20 + y21 + y22;
  let m2 =
    y00 * y00 + y01 * y01 + y02 * y02 +
    y10 * y10 + curr_ycc * curr_ycc + y12 * y12 +
    y20 * y20 + y21 * y21 + y22 * y22;`;
  const resolveBody = useF16
    ? `  let mean = m1 * ${invTapCount};
  let variance = max(m2 * ${invTapCount} - mean * mean, vec3<f16>(0.0h));
  let sigma = sqrt(variance);
  let gamma = f16(max(u_taa.params.y, 0.5));
  let box_min = mean - sigma * gamma;
  let box_max = mean + sigma * gamma;

  let hist_ycc = clamp(rgb_to_ycocg_h(reinhard_tonemap_h(hist_raw)), box_min, box_max);
  let blend = f16(clamp(u_taa.params.x, 0.0, 0.96));
  let resolved_ycc = mix(curr_ycc, hist_ycc, blend);
  let resolved_rgb = reinhard_inverse_h(ycocg_to_rgb_h(resolved_ycc));`
    : `  let mean = m1 * ${invTapCount};
  let variance = max(m2 * ${invTapCount} - mean * mean, vec3<f32>(0.0));
  let sigma = sqrt(variance);
  let gamma = max(u_taa.params.y, 0.5);
  let box_min = mean - sigma * gamma;
  let box_max = mean + sigma * gamma;

  let hist_ycc = clamp(rgb_to_ycocg(reinhard_tonemap(hist_raw)), box_min, box_max);
  let blend = clamp(u_taa.params.x, 0.0, 0.96);
  let resolved_ycc = mix(curr_ycc, hist_ycc, blend);
  let resolved_rgb = reinhard_inverse(ycocg_to_rgb(resolved_ycc));`;

  return /* wgsl */ `${enableHeader}
struct TaaUniforms {
  curr_to_prev_clip: mat4x4<f32>,
  params: vec4<f32>,
  screen: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_taa: TaaUniforms;
@group(0) @binding(1) var t_curr: texture_2d<f32>;
@group(0) @binding(2) var t_hist: texture_2d<f32>;
@group(0) @binding(3) var t_depth: texture_depth_2d;
@group(0) @binding(4) var s_lin: sampler;
@group(0) @binding(5) var t_out: texture_storage_2d<rgba16float, write>;

var<workgroup> tile_depth: array<f32, 100>;
var<workgroup> tile_ycc: array<${yccType}, 100>;
${taaColorHelpersWgsl(useF16)}

@compute @workgroup_size(8, 8, 1)
fn cs_main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
) {
  let dims = vec2<i32>(textureDimensions(t_curr, 0));
  let max_px = dims - vec2<i32>(1);
  let gx = i32(gid.x);
  let gy = i32(gid.y);
  let lx = local_id.x;
  let ly = local_id.y;
  let lid = ly * 8u + lx;
  let base = vec2<i32>(wg_id.xy * 8u);

  let c_off = base + vec2<i32>(i32(lx), i32(ly));
  let c_px = clamp(c_off, vec2<i32>(0), max_px);
  let curr_rgba = textureLoad(t_curr, c_px, 0);
  let curr_rgb = max(curr_rgba.rgb, vec3<f32>(0.0));

  if (u_taa.params.z < 0.5) {
    if (gx < dims.x && gy < dims.y) {
      textureStore(t_out, vec2<i32>(gx, gy), vec4<f32>(curr_rgb, curr_rgba.a));
    }
    return;
  }

  let is_stationary = u_taa.params.w > 0.5;
  let d_dims = vec2<i32>(textureDimensions(t_depth, 0));
  let d_max = d_dims - vec2<i32>(1);
  let curr_ycc: ${yccType} = ${toYcc('curr_rgb')};
  let center_idx = (ly + 1u) * 10u + (lx + 1u);
  tile_ycc[center_idx] = curr_ycc;
  if (!is_stationary) {
    tile_depth[center_idx] = textureLoad(t_depth, clamp(c_off, vec2<i32>(0), d_max), 0);
  }

  if (lid < 36u) {
    var hx: u32;
    var hy: u32;
    if (lid < 10u) {
      hx = lid;
      hy = 0u;
    } else if (lid < 20u) {
      hx = lid - 10u;
      hy = 9u;
    } else if (lid < 28u) {
      hx = 0u;
      hy = lid - 19u;
    } else {
      hx = 9u;
      hy = lid - 27u;
    }
    let h_off = base + vec2<i32>(i32(hx) - 1, i32(hy) - 1);
    let h_px = clamp(h_off, vec2<i32>(0), max_px);
    let h_rgb = max(textureLoad(t_curr, h_px, 0).rgb, vec3<f32>(0.0));
    let h_idx = hy * 10u + hx;
    tile_ycc[h_idx] = ${toYcc('h_rgb')};
    if (!is_stationary) {
      tile_depth[h_idx] = textureLoad(t_depth, clamp(h_off, vec2<i32>(0), d_max), 0);
    }
  }
  workgroupBarrier();

  if (gx >= dims.x || gy >= dims.y) {
    return;
  }

${ldsIndices}
  var hist_raw = vec3<f32>(0.0);
  if (is_stationary) {
    hist_raw = max(textureLoad(t_hist, vec2<i32>(gx, gy), 0).rgb, vec3<f32>(0.0));
    if (all(abs(hist_raw - curr_rgb) < vec3<f32>(1e-5))) {
      textureStore(t_out, vec2<i32>(gx, gy), vec4<f32>(curr_rgb, curr_rgba.a));
      return;
    }
  } else {
${ldsGather}
    let uv = (vec2<f32>(f32(gx), f32(gy)) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let ndc_curr = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, closest_depth, 1.0);
    let prev_clip = u_taa.curr_to_prev_clip * ndc_curr;
    if (prev_clip.w <= 1e-5) {
      textureStore(t_out, vec2<i32>(gx, gy), vec4<f32>(curr_rgb, curr_rgba.a));
      return;
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
      textureStore(t_out, vec2<i32>(gx, gy), vec4<f32>(curr_rgb, curr_rgba.a));
      return;
    }
    hist_raw = max(textureSampleLevel(t_hist, s_lin, prev_uv, 0.0).rgb, vec3<f32>(0.0));
  }

${ldsMoments}
${resolveBody}
  textureStore(t_out, vec2<i32>(gx, gy), vec4<f32>(resolved_rgb, curr_rgba.a));
}
`;
}

export interface TaaKernelFeatureOptions {
  readonly name?: string | undefined;
  readonly stage?: KernelRenderFeatureStage | undefined;
  readonly hdrFormat?: GPUTextureFormat | undefined;
  readonly historyPool?: TemporalHistoryPool | undefined;
  /** Weight given to history (default `0.85`). */
  readonly blendFactor?: number | undefined;
  /** YCoCg neighborhood variance clipping factor (default `1.25`). */
  readonly varianceClipGamma?: number | undefined;
  /** Explicit override for shared-memory compute resolve (defaults to `targets.supportsCompute`). */
  readonly supportsCompute?: boolean | undefined;
  /** Opt-in Class 3 fast 5-tap cross neighborhood dilation/clamping (`tsrQuality: 'fast'`). */
  readonly fastMode?: boolean | undefined;
  /** Opt-in Class 2 half-precision (`enable f16;`) neighborhood clamp & blend when device enabled `shader-f16`. */
  readonly shaderFloat16?: boolean | undefined;
  readonly enabled?: boolean | undefined;
}

export interface TaaKernelFeatureHandle {
  readonly feature: KernelRenderFeature<KernelStandardPipelineFrame>;
  /** Invalidates accumulated temporal history (e.g., on camera cut). */
  resetHistory(): void;
  setBlendFactor(blend: number): void;
  setFastMode(fast: boolean): void;
  setShaderFloat16(enabled: boolean): void;
  dispose(): void;
}

/**
 * Creates a Temporal Anti-Aliasing (`TaaKernelFeature`) running directly on `KernelRenderGraph`
 * with `TemporalHistoryPool` ping-pong storage and YCoCg variance clipping.
 */
export function createTaaKernelFeature(
  assets: KernelOwnedAssetApi,
  options: TaaKernelFeatureOptions = {},
): Result<TaaKernelFeatureHandle, KernelError> {
  const hdrFormat = options.hdrFormat ?? 'rgba16float';
  const prefix = options.name ?? 'kernel.taa';
  const ownsPool = options.historyPool === undefined;
  const historyPool = options.historyPool ?? new TemporalHistoryPool(assets);

  const samplerRes = assets.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    label: `${prefix}.sampler`,
  });
  if (!samplerRes.ok) {
    if (ownsPool) historyPool.dispose();
    return samplerRes;
  }
  const linearSampler: SamplerId = samplerRes.value;

  const shaderCache = new Map<string, ShaderProgramId>();
  const getOrCompileShader = (
    kind: 'raster' | 'msaa' | 'compute',
    fast: boolean,
    f16: boolean,
  ): ShaderProgramId | undefined => {
    const key = `${kind}:${Number(fast)}:${Number(f16)}`;
    const existing = shaderCache.get(key);
    if (existing !== undefined) return existing;
    const res =
      kind === 'compute'
        ? assets.registerShaderProgram({
            code: buildTaaComputeResolveWgsl(fast, f16),
            computeEntryPoint: 'cs_main',
            layoutFamilyId: 0,
            label: `${prefix}.resolve.cs.${key}`,
          })
        : assets.registerShaderProgram({
            code: buildTaaResolveWgsl(kind === 'msaa', fast, f16),
            vertexEntryPoint: 'vs_main',
            fragmentEntryPoint: 'fs_main',
            layoutFamilyId: 0,
            colorFormats: [hdrFormat],
            label: `${prefix}.resolve.${key}`,
          });
    if (!res.ok) return undefined;
    shaderCache.set(key, res.value);
    return res.value;
  };

  // Validate baseline raster shader up front so shader compilation errors surface immediately.
  const baseRasterRes = assets.registerShaderProgram({
    code: buildTaaResolveWgsl(false, false, false),
    vertexEntryPoint: 'vs_main',
    fragmentEntryPoint: 'fs_main',
    layoutFamilyId: 0,
    colorFormats: [hdrFormat],
    label: `${prefix}.resolve`,
  });
  if (!baseRasterRes.ok) {
    assets.destroySampler(linearSampler);
    if (ownsPool) historyPool.dispose();
    return baseRasterRes;
  }
  shaderCache.set('raster:0:0', baseRasterRes.value);

  const uboF32 = new Float32Array(24); // curr_to_prev_clip(16) + params(4) + screen(4)
  const uboBytes = new Uint8Array(uboF32.buffer);
  const invCurrVp = new Float32Array(16);
  const currToPrevClip = new Float32Array(16);
  const viewStates = new Map<
    string,
    { prevVp: Float32Array; hasPrevVp: boolean; historyVersion: number | undefined }
  >();
  let blendFactor = options.blendFactor ?? 0.85;
  let fastMode = options.fastMode === true;
  let useShaderF16 = options.shaderFloat16 === true;
  const varianceGamma = options.varianceClipGamma ?? 1.25;
  const historyKey = `${prefix}.color-history`;
  const slotKeyForFrame = (frame: KernelStandardPipelineFrame): string =>
    frame.camera.viewHistoryKey !== undefined
      ? `${historyKey}:${frame.camera.viewHistoryKey}`
      : historyKey;

  const feature: KernelRenderFeature<KernelStandardPipelineFrame> = {
    name: prefix,
    stage: options.stage ?? 'before-post',
    enabled: options.enabled ?? true,
    install(builder, targets) {
      if (targets.sceneDepth === undefined) return ok(undefined);
      const srcColor = targets.currentColor ?? targets.sceneColor;
      const depthView = builder.view(targets.sceneDepth, { aspect: 'depth-only' });
      const sceneScale = targets.sceneScale ?? 1;
      const useCompute =
        (options.supportsCompute ?? targets.supportsCompute === true) &&
        hdrFormat === 'rgba16float' &&
        targets.sampleCount !== 4;

      let activeSlot: TemporalHistorySlot | undefined;
      let resolvedW = 1;
      let resolvedH = 1;
      const ensureSlot = (frame: KernelStandardPipelineFrame): TemporalHistorySlot | undefined => {
        resolvedW = Math.max(1, Math.round(frame.width * sceneScale));
        resolvedH = Math.max(1, Math.round(frame.height * sceneScale));
        const key = slotKeyForFrame(frame);
        let state = viewStates.get(key);
        if (state === undefined) {
          state = {
            prevVp: new Float32Array(16),
            hasPrevVp: false,
            historyVersion: frame.camera.historyVersion,
          };
          viewStates.set(key, state);
        } else if (
          frame.camera.historyVersion !== undefined &&
          state.historyVersion !== frame.camera.historyVersion
        ) {
          state.historyVersion = frame.camera.historyVersion;
          state.hasPrevVp = false;
          historyPool.invalidate(key);
        }
        const res = historyPool.acquire(key, {
          width: resolvedW,
          height: resolvedH,
          format: hdrFormat === 'rgba16float' ? TEXTURE_FORMAT_RGBA16_FLOAT : hdrFormat,
          ...(useCompute ? { usage: STORAGE_HISTORY_USAGE } : {}),
        });
        activeSlot = res.ok ? res.value : undefined;
        return activeSlot;
      };

      const histScaleDesc = sceneScale < 0.999 ? { scale: sceneScale } : {};
      const histReadRes = builder.importTexture(
        `${prefix}.hist-read`,
        { format: hdrFormat, ...histScaleDesc },
        (frame) => ensureSlot(frame)?.read ?? (0 as never),
      );
      if (!histReadRes.ok) return histReadRes;
      const histWriteRes = builder.importTexture(
        `${prefix}.hist-write`,
        { format: hdrFormat, ...histScaleDesc },
        (frame) => ensureSlot(frame)?.write ?? (0 as never),
      );
      if (!histWriteRes.ok) return histWriteRes;

      const histRead: KernelGraphTextureHandle = histReadRes.value;
      const histWrite: KernelGraphTextureHandle = histWriteRes.value;

      const writeUniforms = (
        frame: KernelStandardPipelineFrame,
        slot: TemporalHistorySlot | undefined,
      ) => {
        const vState = viewStates.get(slotKeyForFrame(frame));
        if (vState === undefined) return;
        kernelMat4Invert(frame.camera.viewProj, invCurrVp);
        kernelMat4Multiply(
          vState.hasPrevVp ? vState.prevVp : frame.camera.viewProj,
          invCurrVp,
          currToPrevClip,
        );
        uboF32.set(currToPrevClip, 0);
        const valid =
          slot?.historyValid === true && vState.hasPrevVp && frame.camera.hasLodTransition !== true
            ? 1.0
            : 0.0;
        let stationary = vState.hasPrevVp ? 1.0 : 0.0;
        if (stationary > 0.5) {
          for (let i = 0; i < 16; i++) {
            if (Math.abs((vState.prevVp[i] ?? 0) - (frame.camera.viewProj[i] ?? 0)) > 1e-6) {
              stationary = 0.0;
              break;
            }
          }
        }
        uboF32[16] = blendFactor;
        uboF32[17] = varianceGamma;
        uboF32[18] = valid;
        uboF32[19] = stationary;
        uboF32[20] = resolvedW > 0 ? 1 / resolvedW : 0;
        uboF32[21] = resolvedH > 0 ? 1 / resolvedH : 0;
        uboF32[22] = 0;
        uboF32[23] = 0;
        vState.prevVp.set(frame.camera.viewProj, 0);
        vState.hasPrevVp = true;
      };

      let bgId = 0;
      const passRes = useCompute
        ? builder.addComputePass(`${prefix}.resolve`, {
            textureReads: [srcColor, histRead, depthView],
            textureWrites: [histWrite],
            prepare: (frame, res) => {
              const slot = ensureSlot(frame);
              writeUniforms(frame, slot);
              const slice = res.writeUniform(uboBytes);
              const b = res.beginBindingSet();
              b.bindUniformSlice(0, slice.offset, slice.length);
              res.bindTexture(b, 1, srcColor);
              res.bindTexture(b, 2, histRead);
              res.bindTexture(b, 3, depthView);
              b.bindSampler(4, linearSampler);
              res.bindTexture(b, 5, histWrite);
              bgId = b.finish();
            },
            encode: (pass) => {
              if (bgId === 0) return;
              const shader =
                getOrCompileShader('compute', fastMode, useShaderF16) ??
                getOrCompileShader('compute', fastMode, false);
              if (shader === undefined) return;
              pass.dispatch(
                shader,
                bgId as BindingSetId,
                0,
                0,
                Math.ceil(resolvedW / 8),
                Math.ceil(resolvedH / 8),
                1,
              );
              if (ownsPool) {
                historyPool.advanceFrame();
              }
            },
          })
        : builder.addRasterPass(`${prefix}.resolve`, {
            reads: [srcColor, histRead, depthView],
            colorAttachments: [
              { target: histWrite, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
            ],
            prepare: (frame, res) => {
              const slot = ensureSlot(frame);
              writeUniforms(frame, slot);
              const slice = res.writeUniform(uboBytes);
              const b = res.beginBindingSet();
              b.bindUniformSlice(0, slice.offset, slice.length);
              res.bindTexture(b, 1, srcColor);
              res.bindTexture(b, 2, histRead);
              res.bindTexture(b, 3, depthView);
              b.bindSampler(4, linearSampler);
              bgId = b.finish();
            },
            encode: (pass, frame) => {
              if (bgId === 0) return;
              const kind = frame.sampleCount === 4 ? 'msaa' : 'raster';
              const shader =
                getOrCompileShader(kind, fastMode, useShaderF16) ??
                getOrCompileShader(kind, false, false) ??
                baseRasterRes.value;
              pass.drawFullscreen(shader, bgId as BindingSetId);
              if (ownsPool) {
                historyPool.advanceFrame();
              }
            },
          });
      if (!passRes.ok) return passRes;

      targets.setCurrentColor?.(histWrite);
      return ok(undefined);
    },
  };

  let disposed = false;
  return ok({
    feature,
    resetHistory() {
      for (const [k, st] of viewStates) {
        st.hasPrevVp = false;
        historyPool.invalidate(k);
      }
      historyPool.invalidate(historyKey);
    },
    setBlendFactor(alpha) {
      blendFactor = Math.max(0, Math.min(0.96, alpha));
    },
    setFastMode(fast) {
      fastMode = fast === true;
    },
    setShaderFloat16(enabled) {
      useShaderF16 = enabled === true;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const shader of shaderCache.values()) {
        assets.destroyShaderProgram(shader);
      }
      shaderCache.clear();
      assets.destroySampler(linearSampler);
      if (ownsPool) historyPool.dispose();
    },
  });
}
