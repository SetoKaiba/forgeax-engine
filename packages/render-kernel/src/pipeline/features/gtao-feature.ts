// Horizon-Based Ground-Truth Ambient Occlusion (GTAO, Jimenez 2016) KernelRenderFeature:
//   Pass 1: Multi-slice cosine-weighted horizon integration from scene depth (+ optional G-Buffer normal)
//   Pass 2: Depth-aware bilateral spatial filter + optional TemporalHistoryPool neighborhood-clamped accumulation
//   Pass 3: Scene color modulation (in `createGtaoKernelFeature`)
// Single authority consumed by both `KernelStandardSceneRenderer` and Three.js Direct `GTAONode`.

import type { KernelAssetApi } from '../../contract.js';
import { type KernelError, ok, type Result } from '../../errors.js';
import type { TemporalHistoryPool, TemporalHistorySlot } from '../../graph/temporal-history.js';
import type {
  KernelGraphTextureHandle,
  KernelGraphTextureRef,
  KernelRenderFeature,
  KernelRenderFeatureStage,
  KernelRenderGraphBuilderLike,
} from '../../graph/types.js';
import type { BindingSetId, SamplerId, ShaderProgramId } from '../../handles.js';
import type { KernelStandardPipelineFrame } from '../types.js';

const GTAO_FULLSCREEN_VS = /* wgsl */ `
struct GtaoVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> GtaoVsOut {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return GtaoVsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(p.x, 1.0 - p.y));
}
`;

export type GtaoNormalEncoding = 'view' | 'view-packed' | 'world';

export function gtaoNormalEncodingCode(encoding: GtaoNormalEncoding | undefined): number {
  if (encoding === 'view-packed') return 1;
  if (encoding === 'world') return 2;
  return 0;
}

const IDENTITY_MAT4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

export function buildGtaoHorizonWgsl(msaaDepth: boolean): string {
  const depthType = msaaDepth ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  const depthLoad = msaaDepth
    ? 'textureLoad(gtao_depth, clamp(coord, vec2<i32>(0), dims - vec2<i32>(1)), 0)'
    : 'textureLoad(gtao_depth, clamp(coord, vec2<i32>(0), dims - vec2<i32>(1)), 0)';
  const depthDims = msaaDepth
    ? 'vec2<i32>(textureDimensions(gtao_depth))'
    : 'vec2<i32>(textureDimensions(gtao_depth, 0))';

  return /* wgsl */ `
${GTAO_FULLSCREEN_VS}
struct GtaoUniforms {
  inv_proj: mat4x4<f32>,
  // x: radius, y: thickness, z: intensity, w: frameIndex
  params: vec4<f32>,
  // x: width, y: height, z: near, w: far
  screen: vec4<f32>,
  // x: useGBufferNormal (0 or 1), y: sliceCount, z: stepsPerSide, w: normalEncoding (0=view, 1=view-packed, 2=world)
  flags: vec4<f32>,
  view_mat: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> u_gtao: GtaoUniforms;
@group(0) @binding(1) var gtao_depth: ${depthType};
@group(0) @binding(2) var gtao_normal: texture_2d<f32>;

fn load_depth_px(coord: vec2<i32>, dims: vec2<i32>) -> f32 {
  return ${depthLoad};
}

fn reconstruct_view_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
  let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
  let view_h = u_gtao.inv_proj * ndc;
  return view_h.xyz / max(abs(view_h.w), 1e-6) * select(-1.0, 1.0, view_h.w >= 0.0);
}

fn reconstruct_view_normal(coord: vec2<i32>, dims: vec2<i32>, p0: vec3<f32>) -> vec3<f32> {
  let inv_dims = vec2<f32>(1.0) / max(vec2<f32>(dims), vec2<f32>(1.0));
  let uv_l = (vec2<f32>(coord + vec2<i32>(-1, 0)) + 0.5) * inv_dims;
  let uv_r = (vec2<f32>(coord + vec2<i32>( 1, 0)) + 0.5) * inv_dims;
  let uv_u = (vec2<f32>(coord + vec2<i32>(0, -1)) + 0.5) * inv_dims;
  let uv_d = (vec2<f32>(coord + vec2<i32>(0,  1)) + 0.5) * inv_dims;
  let pl = reconstruct_view_pos(uv_l, load_depth_px(coord + vec2<i32>(-1, 0), dims));
  let pr = reconstruct_view_pos(uv_r, load_depth_px(coord + vec2<i32>( 1, 0), dims));
  let pu = reconstruct_view_pos(uv_u, load_depth_px(coord + vec2<i32>(0, -1), dims));
  let pd = reconstruct_view_pos(uv_d, load_depth_px(coord + vec2<i32>(0,  1), dims));
  let dx = select(p0 - pl, pr - p0, abs(pr.z - p0.z) < abs(pl.z - p0.z));
  let dy = select(p0 - pu, pd - p0, abs(pd.z - p0.z) < abs(pu.z - p0.z));
  let n = cross(dy, dx);
  let len = length(n);
  return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
}

fn ign(pixel: vec2<f32>, frame_idx: f32) -> f32 {
  let p = pixel + vec2<f32>(frame_idx * 5.588238, frame_idx * 3.141593);
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn gtao_integrate_arc(h1: f32, h2: f32, n: f32) -> f32 {
  let cos_n = cos(n);
  let sin_n = sin(n);
  let a1 = -cos(2.0 * h1 - n) + cos_n + 2.0 * h1 * sin_n;
  let a2 = -cos(2.0 * h2 - n) + cos_n + 2.0 * h2 * sin_n;
  return 0.25 * (a1 + a2);
}

@fragment
fn fs_main(in: GtaoVsOut) -> @location(0) vec4<f32> {
  let dims = ${depthDims};
  let dims_f = max(vec2<f32>(dims), vec2<f32>(1.0));
  let inv_dims = vec2<f32>(1.0) / dims_f;
  let coord = clamp(vec2<i32>(in.uv * dims_f), vec2<i32>(0), dims - vec2<i32>(1));
  let depth0 = load_depth_px(coord, dims);
  if (depth0 >= 0.9999) {
    return vec4<f32>(1.0, 1e4, 0.0, 1.0);
  }

  let uv0 = (vec2<f32>(coord) + 0.5) * inv_dims;
  let p0 = reconstruct_view_pos(uv0, depth0);
  let view_z = max(-p0.z, 0.01);
  let view_dir = normalize(-p0);

  var normal_v = reconstruct_view_normal(coord, dims, p0);
  if (u_gtao.flags.x > 0.5) {
    let n_dims = vec2<i32>(textureDimensions(gtao_normal, 0));
    let n_coord = clamp(vec2<i32>(in.uv * vec2<f32>(n_dims)), vec2<i32>(0), n_dims - vec2<i32>(1));
    let sampled_n4 = textureLoad(gtao_normal, n_coord, 0);
    let n_mode = u32(max(u_gtao.flags.w, 0.0) + 0.5);
    if (n_mode == 1u) {
      if (sampled_n4.a > 0.01) {
        let unpacked_n = sampled_n4.xyz * 2.0 - vec3<f32>(1.0);
        if (dot(unpacked_n, unpacked_n) > 0.01) {
          normal_v = normalize(unpacked_n);
        }
      }
    } else if (n_mode == 2u) {
      if (dot(sampled_n4.xyz, sampled_n4.xyz) > 0.01) {
        let view_n = (u_gtao.view_mat * vec4<f32>(sampled_n4.xyz, 0.0)).xyz;
        if (dot(view_n, view_n) > 0.01) {
          normal_v = normalize(view_n);
        }
      }
    } else if (dot(sampled_n4.xyz, sampled_n4.xyz) > 0.01) {
      normal_v = normalize(sampled_n4.xyz);
    }
  }
  if (dot(normal_v, view_dir) < 0.0) {
    normal_v = -normal_v;
  }

  let radius = max(u_gtao.params.x, 0.05);
  let thickness = max(u_gtao.params.y, 0.1);
  let intensity = max(u_gtao.params.z, 0.0);
  let proj_scale = 0.5 * dims_f.y / max(abs(u_gtao.inv_proj[1][1]), 0.1);
  let screen_radius = clamp((radius * proj_scale) / view_z, 3.0, 48.0);

  let noise_rot = ign(in.pos.xy, u_gtao.params.w);
  let noise_step = ign(in.pos.xy + vec2<f32>(17.0, 31.0), u_gtao.params.w);
  let slice_count = clamp(u32(u_gtao.flags.y + 0.5), 2u, 4u);
  let steps = clamp(u32(u_gtao.flags.z + 0.5), 2u, 6u);
  let pi = 3.14159265;
  let half_pi = 1.57079633;

  var visibility = 0.0;
  for (var s = 0u; s < slice_count; s = s + 1u) {
    let phi = (f32(s) + noise_rot) * (pi / f32(slice_count));
    let omega = vec2<f32>(cos(phi), sin(phi));
    let dir_v = vec3<f32>(omega.x, -omega.y, 0.0);
    let ortho_dir = dir_v - dot(dir_v, view_dir) * view_dir;
    let axis_v = normalize(cross(ortho_dir, view_dir));
    let proj_n = normal_v - axis_v * dot(normal_v, axis_v);
    let proj_n_len = max(length(proj_n), 1e-5);
    let cos_n = clamp(dot(proj_n, view_dir) / proj_n_len, -1.0, 1.0);
    let sign_n = select(-1.0, 1.0, dot(ortho_dir, proj_n) >= 0.0);
    let n_angle = sign_n * acos(cos_n);

    var max_c1 = -1.0;
    var max_c2 = -1.0;
    for (var st = 1u; st <= steps; st = st + 1u) {
      let frac = (f32(st) - 0.5 + 0.4 * noise_step) / f32(steps);
      let step_uv = omega * (frac * frac * screen_radius) * inv_dims;

      let uv1 = clamp(uv0 + step_uv, vec2<f32>(0.001), vec2<f32>(0.999));
      let c1 = clamp(vec2<i32>(uv1 * dims_f), vec2<i32>(0), dims - vec2<i32>(1));
      let d1 = load_depth_px(c1, dims);
      if (d1 < 0.9999) {
        let uv1_c = (vec2<f32>(c1) + 0.5) * inv_dims;
        let v1 = reconstruct_view_pos(uv1_c, d1) - p0;
        let len1 = length(v1);
        if (len1 > 1e-4 && abs(v1.z) < thickness) {
          let h_cos = dot(v1 / len1, view_dir);
          let dist_ratio1 = min(len1 / radius, 1.0);
          let falloff = 1.0 - dist_ratio1 * dist_ratio1;
          max_c1 = max(max_c1, mix(-1.0, h_cos, falloff));
        }
      }

      let uv2 = clamp(uv0 - step_uv, vec2<f32>(0.001), vec2<f32>(0.999));
      let c2 = clamp(vec2<i32>(uv2 * dims_f), vec2<i32>(0), dims - vec2<i32>(1));
      let d2 = load_depth_px(c2, dims);
      if (d2 < 0.9999) {
        let uv2_c = (vec2<f32>(c2) + 0.5) * inv_dims;
        let v2 = reconstruct_view_pos(uv2_c, d2) - p0;
        let len2 = length(v2);
        if (len2 > 1e-4 && abs(v2.z) < thickness) {
          let h_cos = dot(v2 / len2, view_dir);
          let dist_ratio2 = min(len2 / radius, 1.0);
          let falloff = 1.0 - dist_ratio2 * dist_ratio2;
          max_c2 = max(max_c2, mix(-1.0, h_cos, falloff));
        }
      }
    }

    let h1 = n_angle + clamp(acos(clamp(max_c1, -1.0, 1.0)) - n_angle, -half_pi, half_pi);
    let h2 = n_angle + clamp(-acos(clamp(max_c2, -1.0, 1.0)) - n_angle, -half_pi, half_pi);
    visibility = visibility + proj_n_len * gtao_integrate_arc(h2, h1, n_angle);
  }

  let raw_ao = clamp(visibility / f32(slice_count), 0.0, 1.0);
  let shaped = clamp(pow(raw_ao, max(intensity, 0.01)), 0.0, 1.0);
  return vec4<f32>(shaped, view_z, 0.0, 1.0);
}
`;
}

const GTAO_DENOISE_WGSL = /* wgsl */ `
${GTAO_FULLSCREEN_VS}
struct GtaoDenoiseUniforms {
  // x: temporalBlend (0 when history invalid), y: depthSensitivity, z: 0, w: 0
  params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_denoise: GtaoDenoiseUniforms;
@group(0) @binding(1) var gtao_raw: texture_2d<f32>;
@group(0) @binding(2) var gtao_history: texture_2d<f32>;

@fragment
fn fs_main(in: GtaoVsOut) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(gtao_raw, 0));
  let center = clamp(vec2<i32>(in.pos.xy), vec2<i32>(0), dims - vec2<i32>(1));
  let c_sample = textureLoad(gtao_raw, center, 0);
  let c_ao = c_sample.x;
  let c_z = max(c_sample.y, 0.01);
  if (c_z > 5000.0) {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
  }

  var sum = c_ao;
  var wsum = 1.0;
  var min_ao = c_ao;
  var max_ao = c_ao;
  let z_inv = u_denoise.params.y / c_z;

  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      if (dx == 0 && dy == 0) { continue; }
      let p = clamp(center + vec2<i32>(dx, dy), vec2<i32>(0), dims - vec2<i32>(1));
      let s = textureLoad(gtao_raw, p, 0);
      let dz = abs(s.y - c_z) * z_inv;
      let spatial_w = select(0.5, 0.75, dx == 0 || dy == 0);
      let w = spatial_w * exp(-dz * dz * 8.0);
      sum = sum + s.x * w;
      wsum = wsum + w;
      min_ao = min(min_ao, s.x);
      max_ao = max(max_ao, s.x);
    }
  }

  var filtered = sum / max(wsum, 1e-4);
  let blend = clamp(u_denoise.params.x, 0.0, 0.95);
  if (blend > 0.001) {
    let h_dims = vec2<i32>(textureDimensions(gtao_history, 0));
    let h_p = clamp(center, vec2<i32>(0), h_dims - vec2<i32>(1));
    let prev = clamp(textureLoad(gtao_history, h_p, 0).r, min_ao, max_ao);
    filtered = mix(filtered, prev, blend);
  }
  return vec4<f32>(filtered, filtered, filtered, 1.0);
}
`;

const GTAO_APPLY_WGSL = /* wgsl */ `
${GTAO_FULLSCREEN_VS}
struct GtaoApplyUniforms {
  // x: strength [0..1]
  params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_apply: GtaoApplyUniforms;
@group(0) @binding(1) var scene_color: texture_2d<f32>;
@group(0) @binding(2) var ao_tex: texture_2d<f32>;
@group(0) @binding(3) var ao_sampler: sampler;

@fragment
fn fs_main(in: GtaoVsOut) -> @location(0) vec4<f32> {
  let c_dims = vec2<i32>(textureDimensions(scene_color, 0));
  let cp = clamp(vec2<i32>(in.uv * vec2<f32>(c_dims)), vec2<i32>(0), c_dims - vec2<i32>(1));
  let color = textureLoad(scene_color, cp, 0);
  let ao = textureSampleLevel(ao_tex, ao_sampler, in.uv, 0.0).r;
  let factor = mix(1.0, ao, clamp(u_apply.params.x, 0.0, 1.0));
  return vec4<f32>(color.rgb * factor, color.a);
}
`;

/** Computes inverse of a column-major 4x4 projection matrix (standard perspective or ortho). */
export function invertProjectionMat4(proj: Float32Array | undefined, out: Float32Array): void {
  out.fill(0);
  if (proj === undefined || proj.length < 16) {
    // Default ~55 deg perspective fallback
    out[0] = 0.52;
    out[5] = 0.52;
    out[10] = 0;
    out[11] = -10.0;
    out[14] = -1;
    out[15] = 10.0;
    return;
  }
  const a = proj[0] ?? 1;
  const b = proj[5] ?? 1;
  const c = proj[10] ?? -1;
  const d = proj[14] ?? -0.1;
  const e = proj[11] ?? -1;
  const f = proj[15] ?? 0;
  if (Math.abs(e) > 1e-6 && Math.abs(f) < 1e-6) {
    // Perspective projection
    out[0] = Math.abs(a) > 1e-6 ? 1 / a : 1;
    out[5] = Math.abs(b) > 1e-6 ? 1 / b : 1;
    out[11] = Math.abs(d) > 1e-6 ? 1 / d : -10;
    out[14] = 1 / e;
    out[15] = Math.abs(d) > 1e-6 ? -c / (d * e) : 10;
    return;
  }
  // Orthographic projection
  out[0] = Math.abs(a) > 1e-6 ? 1 / a : 1;
  out[5] = Math.abs(b) > 1e-6 ? 1 / b : 1;
  out[10] = Math.abs(c) > 1e-6 ? 1 / c : -1;
  out[12] = -(proj[12] ?? 0) * out[0];
  out[13] = -(proj[13] ?? 0) * out[5];
  out[14] = -d * out[10];
  out[15] = 1;
}

export interface GtaoGpuResources {
  readonly horizonShader: ShaderProgramId;
  readonly horizonMsaaShader: ShaderProgramId;
  readonly denoiseShader: ShaderProgramId;
  readonly applyShader: ShaderProgramId;
  readonly aoSampler: SamplerId;
  readonly outputFormat: GPUTextureFormat;
  readonly applyFormat: GPUTextureFormat;
  dispose(): void;
}

export function createGtaoGpuResources(
  assets: KernelAssetApi,
  outputFormat: GPUTextureFormat = 'rgba16float',
  applyFormat: GPUTextureFormat = 'rgba16float',
): Result<GtaoGpuResources, KernelError> {
  const horizonRes = assets.registerShaderProgram({
    code: buildGtaoHorizonWgsl(false),
    vertexEntryPoint: 'vs_main',
    fragmentEntryPoint: 'fs_main',
    layoutFamilyId: 0,
    colorFormats: ['rg16float'],
    label: 'kernel.gtao.horizon',
  });
  if (!horizonRes.ok) return horizonRes;

  const horizonMsaaRes = assets.registerShaderProgram({
    code: buildGtaoHorizonWgsl(true),
    vertexEntryPoint: 'vs_main',
    fragmentEntryPoint: 'fs_main',
    layoutFamilyId: 0,
    colorFormats: ['rg16float'],
    label: 'kernel.gtao.horizon.msaa',
  });
  if (!horizonMsaaRes.ok) return horizonMsaaRes;

  const denoiseRes = assets.registerShaderProgram({
    code: GTAO_DENOISE_WGSL,
    vertexEntryPoint: 'vs_main',
    fragmentEntryPoint: 'fs_main',
    layoutFamilyId: 0,
    colorFormats: [outputFormat],
    label: 'kernel.gtao.denoise',
  });
  if (!denoiseRes.ok) return denoiseRes;

  const applyRes = assets.registerShaderProgram({
    code: GTAO_APPLY_WGSL,
    vertexEntryPoint: 'vs_main',
    fragmentEntryPoint: 'fs_main',
    layoutFamilyId: 0,
    colorFormats: [applyFormat],
    label: 'kernel.gtao.apply',
  });
  if (!applyRes.ok) return applyRes;

  const samplerRes = assets.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    label: 'kernel.gtao.apply-sampler',
  });
  if (!samplerRes.ok) return samplerRes;

  let disposed = false;
  return ok({
    horizonShader: horizonRes.value,
    horizonMsaaShader: horizonMsaaRes.value,
    denoiseShader: denoiseRes.value,
    applyShader: applyRes.value,
    aoSampler: samplerRes.value,
    outputFormat,
    applyFormat,
    dispose() {
      if (disposed) return;
      disposed = true;
      assets.destroySampler(samplerRes.value);
    },
  });
}

export interface GtaoPassConfig {
  readonly radius?: number | undefined;
  readonly thickness?: number | undefined;
  readonly intensity?: number | undefined;
  readonly sliceCount?: number | undefined;
  readonly stepsPerSide?: number | undefined;
  readonly temporalBlend?: number | undefined;
  readonly depthSensitivity?: number | undefined;
  readonly scale?: number | undefined;
  readonly normalEncoding?: GtaoNormalEncoding | undefined;
}

export interface InstallGtaoPassesOptions<TFrame> {
  readonly prefix: string;
  readonly depthView: KernelGraphTextureRef;
  readonly normalTexture?: KernelGraphTextureHandle | undefined;
  readonly fallbackTexture: KernelGraphTextureHandle;
  readonly destination: KernelGraphTextureHandle;
  readonly resources: GtaoGpuResources;
  readonly config?: GtaoPassConfig | undefined;
  readonly getProjection?: (frame: TFrame) => Float32Array | undefined;
  readonly getView?: (frame: TFrame) => Float32Array | undefined;
  readonly getScreenSize: (frame: TFrame) => readonly [number, number];
  readonly isMsaaDepth?: (frame: TFrame) => boolean;
  readonly historyPool?: TemporalHistoryPool | undefined;
  readonly historyKey?: string | undefined;
}

function installGtaoTemporalDenoise<TFrame>(
  builder: KernelRenderGraphBuilderLike<TFrame>,
  options: InstallGtaoPassesOptions<TFrame>,
  rawAo: KernelGraphTextureHandle,
  scale: number,
): Result<void, KernelError> {
  const { prefix, destination, resources, config, getScreenSize, historyPool, historyKey } =
    options;
  const denoiseUboF32 = new Float32Array(4);
  const denoiseUboBytes = new Uint8Array(denoiseUboF32.buffer);

  if (historyPool !== undefined) {
    const hKey = historyKey ?? `${prefix}.history`;
    let activeSlot: TemporalHistorySlot | undefined;
    const resolveSlot = (frame: TFrame): TemporalHistorySlot | undefined => {
      const [w, h] = getScreenSize(frame);
      const slotRes = historyPool.acquire(hKey, {
        width: Math.max(1, Math.round(w * scale)),
        height: Math.max(1, Math.round(h * scale)),
        format: resources.outputFormat,
      });
      activeSlot = slotRes.ok ? slotRes.value : undefined;
      return activeSlot;
    };

    const rRes = builder.importTexture(
      `${prefix}.history-read`,
      { format: resources.outputFormat },
      (frame) => resolveSlot(frame)?.read ?? (0 as never),
    );
    if (!rRes.ok) return rRes;
    const historyReadHandle = rRes.value;

    const wRes = builder.importTexture(
      `${prefix}.history-write`,
      { format: resources.outputFormat },
      (frame) => resolveSlot(frame)?.write ?? (0 as never),
    );
    if (!wRes.ok) return wRes;
    const historyWriteHandle = wRes.value;

    let denoiseBg = 0;
    const denoisePass = builder.addRasterPass(`${prefix}.denoise`, {
      reads: [rawAo, historyReadHandle],
      colorAttachments: [
        { target: historyWriteHandle, loadOp: 'clear', storeOp: 'store', clearColor: [1, 1, 1, 1] },
      ],
      prepare: (_frame, res) => {
        const canBlend = activeSlot?.historyValid === true;
        denoiseUboF32[0] = canBlend ? (config?.temporalBlend ?? 0.65) : 0;
        denoiseUboF32[1] = config?.depthSensitivity ?? 12.0;
        denoiseUboF32[2] = 0;
        denoiseUboF32[3] = 0;
        const uboSlice = res.writeUniform(denoiseUboBytes);
        const b = res.beginBindingSet();
        b.bindUniformSlice(0, uboSlice.offset, uboSlice.length);
        res.bindTexture(b, 1, rawAo);
        res.bindTexture(b, 2, historyReadHandle);
        denoiseBg = b.finish();
      },
      encode: (pass) => {
        pass.drawFullscreen(resources.denoiseShader, denoiseBg as BindingSetId);
      },
    });
    if (!denoisePass.ok) return denoisePass;

    return builder.addCopyTexturePass(`${prefix}.history-out`, {
      source: historyWriteHandle,
      destination,
    });
  }

  let denoiseBg = 0;
  return builder.addRasterPass(`${prefix}.denoise`, {
    reads: [rawAo],
    colorAttachments: [
      { target: destination, loadOp: 'clear', storeOp: 'store', clearColor: [1, 1, 1, 1] },
    ],
    prepare: (_frame, res) => {
      denoiseUboF32[0] = 0;
      denoiseUboF32[1] = config?.depthSensitivity ?? 12.0;
      denoiseUboF32[2] = 0;
      denoiseUboF32[3] = 0;
      const uboSlice = res.writeUniform(denoiseUboBytes);
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboSlice.offset, uboSlice.length);
      res.bindTexture(b, 1, rawAo);
      res.bindTexture(b, 2, rawAo);
      denoiseBg = b.finish();
    },
    encode: (pass) => {
      pass.drawFullscreen(resources.denoiseShader, denoiseBg as BindingSetId);
    },
  });
}

/**
 * Installs the 2-pass horizon-based GTAO (`horizon` -> `bilateral + temporal denoise`)
 * into any `KernelRenderGraphBuilderLike`, writing the denoised AO texture into `destination`.
 */
export function installGtaoPasses<TFrame>(
  builder: KernelRenderGraphBuilderLike<TFrame>,
  options: InstallGtaoPassesOptions<TFrame>,
): Result<void, KernelError> {
  const {
    prefix,
    depthView,
    normalTexture,
    fallbackTexture,
    resources,
    config,
    getProjection,
    getView,
    getScreenSize,
    isMsaaDepth,
  } = options;
  const scale = config?.scale ?? 1;
  const scaleOpt = scale !== 1 ? { scale } : {};

  const rawAoRes = builder.createTexture(`${prefix}.raw`, {
    format: 'rg16float',
    ...scaleOpt,
  });
  if (!rawAoRes.ok) return rawAoRes;
  const rawAo = rawAoRes.value;

  const horizonUboF32 = new Float32Array(44); // inv_proj(16) + 3 vec4(12) + view_mat(16) = 176 bytes
  const horizonUboBytes = new Uint8Array(horizonUboF32.buffer);
  let frameCounter = 0;

  let horizonBg = 0;
  const horizonReads: KernelGraphTextureRef[] = [depthView];
  if (normalTexture !== undefined) horizonReads.push(normalTexture);
  else horizonReads.push(fallbackTexture);

  const normalEncodingCode = gtaoNormalEncodingCode(config?.normalEncoding);

  const horizonPass = builder.addRasterPass(`${prefix}.horizon`, {
    reads: horizonReads,
    colorAttachments: [
      { target: rawAo, loadOp: 'clear', storeOp: 'store', clearColor: [1, 10000, 0, 1] },
    ],
    prepare: (frame, res) => {
      const [w, h] = getScreenSize(frame);
      invertProjectionMat4(getProjection?.(frame), horizonUboF32);
      horizonUboF32[16] = config?.radius ?? 0.65;
      horizonUboF32[17] = config?.thickness ?? 1.5;
      horizonUboF32[18] = config?.intensity ?? 1.25;
      horizonUboF32[19] = frameCounter;
      horizonUboF32[20] = Math.max(1, Math.round(w * scale));
      horizonUboF32[21] = Math.max(1, Math.round(h * scale));
      horizonUboF32[22] = 0.1;
      horizonUboF32[23] = 1000.0;
      horizonUboF32[24] = normalTexture !== undefined ? 1 : 0;
      horizonUboF32[25] = config?.sliceCount ?? 3;
      horizonUboF32[26] = config?.stepsPerSide ?? 4;
      horizonUboF32[27] = normalEncodingCode;
      const viewMat = getView?.(frame);
      if (viewMat !== undefined && viewMat.length >= 16) {
        horizonUboF32.set(viewMat.subarray(0, 16), 28);
      } else {
        horizonUboF32.set(IDENTITY_MAT4, 28);
      }
      frameCounter = (frameCounter + 1) & 0x3fff;

      const uboSlice = res.writeUniform(horizonUboBytes);
      const b = res.beginBindingSet();
      b.bindUniformSlice(0, uboSlice.offset, uboSlice.length);
      res.bindTexture(b, 1, depthView);
      res.bindTexture(b, 2, normalTexture ?? fallbackTexture);
      horizonBg = b.finish();
    },
    encode: (pass, frame) => {
      const shader =
        isMsaaDepth?.(frame) === true ? resources.horizonMsaaShader : resources.horizonShader;
      pass.drawFullscreen(shader, horizonBg as BindingSetId);
    },
  });
  if (!horizonPass.ok) return horizonPass;

  return installGtaoTemporalDenoise(builder, options, rawAo, scale);
}

export interface GtaoKernelFeatureOptions extends GtaoPassConfig {
  readonly name?: string | undefined;
  readonly stage?: KernelRenderFeatureStage | undefined;
  readonly hdrFormat?: GPUTextureFormat | undefined;
  readonly strength?: number | undefined;
  readonly historyPool?: TemporalHistoryPool | undefined;
  readonly enabled?: boolean | undefined;
}

export interface GtaoKernelFeatureHandle {
  readonly feature: KernelRenderFeature<KernelStandardPipelineFrame>;
  /** Returns true when the requested scale differs from the installed AO resolution scale. */
  setScale?(scale: number): boolean;
  setTuning?(radius: number, intensity: number): void;
  dispose(): void;
}

/**
 * Creates a self-contained Horizon-Based GTAO `KernelRenderFeature` (with optional temporal
 * accumulation via `TemporalHistoryPool`) that modulates `targets.currentColor` at `before-post`.
 */
export function createGtaoKernelFeature(
  assets: KernelAssetApi,
  options: GtaoKernelFeatureOptions = {},
): Result<GtaoKernelFeatureHandle, KernelError> {
  const hdrFormat = options.hdrFormat ?? 'rgba16float';
  const gpuRes = createGtaoGpuResources(assets, 'rgba8unorm', hdrFormat);
  if (!gpuRes.ok) return gpuRes;
  const resources = gpuRes.value;
  const prefix = options.name ?? 'kernel.gtao';
  const applyUboF32 = new Float32Array(4);
  const applyUboBytes = new Uint8Array(applyUboF32.buffer);
  let aoScale =
    typeof options.scale === 'number' && Number.isFinite(options.scale)
      ? Math.max(0.25, Math.min(1, options.scale))
      : 1;
  const liveConfig: {
    radius: number | undefined;
    thickness: number | undefined;
    intensity: number | undefined;
    sliceCount: number | undefined;
    stepsPerSide: number | undefined;
    temporalBlend: number | undefined;
    depthSensitivity: number | undefined;
    scale: number;
    normalEncoding: GtaoNormalEncoding | undefined;
  } = {
    radius: options.radius,
    thickness: options.thickness,
    intensity: options.intensity,
    sliceCount: options.sliceCount,
    stepsPerSide: options.stepsPerSide,
    temporalBlend: options.temporalBlend,
    depthSensitivity: options.depthSensitivity,
    scale: aoScale,
    normalEncoding: options.normalEncoding,
  };

  const feature: KernelRenderFeature<KernelStandardPipelineFrame> = {
    name: prefix,
    stage: options.stage ?? 'before-post',
    enabled: options.enabled ?? true,
    install(builder, targets) {
      if (targets.sceneDepth === undefined) return ok(undefined);
      const depthView = builder.view(targets.sceneDepth, { aspect: 'depth-only' });
      const sceneScale =
        targets.sceneScale !== undefined && targets.sceneScale < 0.999 ? targets.sceneScale : 1;
      const effectiveAoScale = Math.max(0.25, Math.min(1, aoScale * sceneScale));
      liveConfig.scale = effectiveAoScale;
      const aoOutRes = builder.createTexture(`${prefix}.ao`, {
        format: 'rgba8unorm',
        ...(effectiveAoScale < 0.999 ? { scale: effectiveAoScale } : {}),
      });
      if (!aoOutRes.ok) return aoOutRes;

      const colorIn = targets.currentColor ?? targets.sceneColor;
      const gtaoRes = installGtaoPasses<KernelStandardPipelineFrame>(builder, {
        prefix,
        depthView,
        normalTexture: targets.extras?.gbufNormal,
        fallbackTexture: colorIn,
        destination: aoOutRes.value,
        resources,
        config: liveConfig,
        getProjection: (frame) => frame.camera.proj,
        getView: (frame) => frame.camera.view,
        getScreenSize: (frame) => [frame.width, frame.height],
        isMsaaDepth: (frame) => frame.sampleCount === 4,
        historyPool: options.historyPool,
        historyKey: `${prefix}.history`,
      });
      if (!gtaoRes.ok) return gtaoRes;

      const colorOutRes = builder.createTexture(`${prefix}.lit`, {
        format: hdrFormat,
        ...(sceneScale < 0.999 ? { scale: sceneScale } : {}),
      });
      if (!colorOutRes.ok) return colorOutRes;

      let applyBg = 0;
      const applyPass = builder.addRasterPass(`${prefix}.apply`, {
        reads: [colorIn, aoOutRes.value],
        colorAttachments: [
          {
            target: colorOutRes.value,
            loadOp: 'clear',
            storeOp: 'store',
            clearColor: [0, 0, 0, 1],
          },
        ],
        prepare: (frame, res) => {
          applyUboF32[0] =
            frame.camera.skipAmbientOcclusion === true ? 0 : (options.strength ?? 1.0);
          applyUboF32[1] = 0;
          applyUboF32[2] = 0;
          applyUboF32[3] = 0;
          const uboSlice = res.writeUniform(applyUboBytes);
          const b = res.beginBindingSet();
          b.bindUniformSlice(0, uboSlice.offset, uboSlice.length);
          res.bindTexture(b, 1, colorIn);
          res.bindTexture(b, 2, aoOutRes.value);
          b.bindSampler(3, resources.aoSampler);
          applyBg = b.finish();
        },
        encode: (pass) => {
          pass.drawFullscreen(resources.applyShader, applyBg as BindingSetId);
        },
      });
      if (!applyPass.ok) return applyPass;

      targets.setCurrentColor?.(colorOutRes.value);
      return ok(undefined);
    },
  };

  return ok({
    feature,
    setScale(scale: number): boolean {
      const clamped = Number.isFinite(scale) ? Math.max(0.25, Math.min(1, scale)) : 1;
      if (Math.abs(clamped - aoScale) < 1e-4) return false;
      aoScale = clamped;
      return true;
    },
    setTuning(radius: number, intensity: number): void {
      if (Number.isFinite(radius)) liveConfig.radius = radius;
      if (Number.isFinite(intensity)) liveConfig.intensity = intensity;
    },
    dispose() {
      resources.dispose();
    },
  });
}
