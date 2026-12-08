// Screen-Space Reflections (SSR) KernelRenderFeature on KernelRenderGraph:
//   - Consumes scene HDR color, scene depth, and G-Buffer world normal + metal/roughness
//   - Performs world-space raymarch + binary refinement against scene depth
//   - Applies edge fade, roughness attenuation, and Schlick Fresnel energy-conserving blend
// Executes identically across Dawn WebGPU and Native Rust wgpu (Metal/DX12/Vulkan).

import type { KernelAssetApi } from '../../contract.js';
import { type KernelError, ok, type Result } from '../../errors.js';
import type { KernelRenderFeature, KernelRenderFeatureStage } from '../../graph/types.js';
import type { BindingSetId, SamplerId, ShaderProgramId } from '../../handles.js';
import { kernelMat4Invert } from '../math.js';
import type { KernelStandardPipelineFrame } from '../types.js';

function buildSsrWgsl(msaaDepth: boolean, splitComposite = false): string {
  const depthType = msaaDepth ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  const depthDims = msaaDepth
    ? 'vec2<i32>(textureDimensions(t_depth))'
    : 'vec2<i32>(textureDimensions(t_depth, 0))';
  const missReturn = splitComposite ? 'return vec4<f32>(0.0, 0.0, 0.0, 0.0);' : 'return base_col;';
  const loadBaseCol = splitComposite
    ? ''
    : `let c_dims = vec2<i32>(textureDimensions(t_color, 0));
  let cp = clamp(vec2<i32>(in.uv * vec2<f32>(c_dims)), vec2<i32>(0), c_dims - vec2<i32>(1));
  let base_col = textureLoad(t_color, cp, 0);`;
  const finalReturn = splitComposite
    ? 'return vec4<f32>(refl_col, weight);'
    : `let out_rgb = mix(base_col.rgb, refl_col, weight);
  return vec4<f32>(out_rgb, base_col.a);`;
  return /* wgsl */ `
struct SsrUniforms {
  view_proj: mat4x4<f32>,
  inv_view_proj: mat4x4<f32>,
  inv_view: mat4x4<f32>,
  // xyz: camPos, w: maxDistance
  cam_maxdist: vec4<f32>,
  // x: maxRoughness, y: thickness, z: intensity, w: normalMode (0=view, 1=view-packed, 2=world)
  params: vec4<f32>,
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

@group(0) @binding(0) var<uniform> u_ssr: SsrUniforms;
@group(0) @binding(1) var t_color: texture_2d<f32>;
@group(0) @binding(2) var t_depth: ${depthType};
@group(0) @binding(3) var t_normal: texture_2d<f32>;
@group(0) @binding(4) var t_rough: texture_2d<f32>;
@group(0) @binding(5) var s_lin: sampler;

fn sample_depth_at_uv(uv: vec2<f32>, d_dims: vec2<i32>) -> f32 {
  let p = clamp(vec2<i32>(uv * vec2<f32>(d_dims)), vec2<i32>(0), d_dims - vec2<i32>(1));
  return textureLoad(t_depth, p, 0);
}

fn project_world(wp: vec3<f32>) -> vec3<f32> {
  let clip = u_ssr.view_proj * vec4<f32>(wp, 1.0);
  if (clip.w <= 1e-4) {
    return vec3<f32>(-2.0, -2.0, -1.0);
  }
  let ndc = clip.xyz / clip.w;
  return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  ${loadBaseCol}

  let d_dims = ${depthDims};
  let dp = clamp(vec2<i32>(in.uv * vec2<f32>(d_dims)), vec2<i32>(0), d_dims - vec2<i32>(1));
  let depth = textureLoad(t_depth, dp, 0);
  if (depth >= 0.9999) {
    ${missReturn}
  }

  let n_dims = vec2<i32>(textureDimensions(t_normal, 0));
  let np = clamp(vec2<i32>(in.uv * vec2<f32>(n_dims)), vec2<i32>(0), n_dims - vec2<i32>(1));
  let raw_n = textureLoad(t_normal, np, 0).xyz;
  if (dot(raw_n, raw_n) < 1e-4) {
    ${missReturn}
  }
  let n_mode = u32(u_ssr.params.w + 0.5);
  var world_n = raw_n;
  if (n_mode == 0u) {
    world_n = (u_ssr.inv_view * vec4<f32>(raw_n, 0.0)).xyz;
  } else if (n_mode == 1u) {
    world_n = (u_ssr.inv_view * vec4<f32>(raw_n * 2.0 - vec3<f32>(1.0), 0.0)).xyz;
  }
  let wn_len = length(world_n);
  if (wn_len < 1e-4) {
    ${missReturn}
  }
  world_n = world_n / wn_len;

  let r_dims = vec2<i32>(textureDimensions(t_rough, 0));
  let rp = clamp(vec2<i32>(in.uv * vec2<f32>(r_dims)), vec2<i32>(0), r_dims - vec2<i32>(1));
  let roughness = clamp(textureLoad(t_rough, rp, 0).r, 0.0, 1.0);
  let max_rough = max(u_ssr.params.x, 0.05);
  if (roughness >= max_rough) {
    ${missReturn}
  }

  let ndc = vec4<f32>(in.uv.x * 2.0 - 1.0, (1.0 - in.uv.y) * 2.0 - 1.0, depth, 1.0);
  let wp_h = u_ssr.inv_view_proj * ndc;
  let wp = wp_h.xyz / max(abs(wp_h.w), 1e-5);
  let cam_pos = u_ssr.cam_maxdist.xyz;
  let view_dir = normalize(cam_pos - wp);
  let refl_dir = normalize(reflect(-view_dir, world_n));

  let max_dist = max(u_ssr.cam_maxdist.w, 1.0);
  let thickness = max(u_ssr.params.y, 0.0005);
  let steps: u32 = 24u;
  let step_len = max_dist / f32(steps);

  var hit = false;
  var hit_uv = vec2<f32>(0.0);
  var prev_t = 0.05;
  var curr_t = 0.05;

  for (var s: u32 = 1u; s <= steps; s = s + 1u) {
    curr_t = 0.05 + f32(s) * step_len;
    let p = wp + world_n * 0.03 + refl_dir * curr_t;
    let proj = project_world(p);
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
      break;
    }
    let scene_d = sample_depth_at_uv(proj.xy, d_dims);
    let diff = proj.z - scene_d;
    if (diff > 0.0 && diff < thickness && scene_d < 0.9999) {
      var lo = prev_t;
      var hi = curr_t;
      hit_uv = proj.xy;
      for (var b: u32 = 0u; b < 5u; b = b + 1u) {
        let mid = 0.5 * (lo + hi);
        let mp = project_world(wp + world_n * 0.03 + refl_dir * mid);
        let md = sample_depth_at_uv(mp.xy, d_dims);
        if (mp.z > md) {
          hi = mid;
          hit_uv = mp.xy;
        } else {
          lo = mid;
        }
      }
      hit = true;
      break;
    }
    prev_t = curr_t;
  }

  if (!hit) {
    ${missReturn}
  }

  let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
  let edge_fade = smoothstep(0.0, 0.08, edge);
  let rough_fade = 1.0 - smoothstep(0.0, max_rough, roughness);
  let ndotv = clamp(dot(world_n, view_dir), 0.0, 1.0);
  let u1 = 1.0 - ndotv;
  let u2 = u1 * u1;
  let fresnel = 0.08 + 0.92 * (u2 * u2 * u1);
  let weight = clamp(edge_fade * rough_fade * fresnel * u_ssr.params.z, 0.0, 0.95);
  let refl_col = textureSampleLevel(t_color, s_lin, hit_uv, 0.0).rgb;
  ${finalReturn}
}
`;
}

const SSR_COMPOSITE_WGSL = /* wgsl */ `
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return VsOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), vec2<f32>(p.x, 1.0 - p.y));
}

@group(0) @binding(0) var t_color: texture_2d<f32>;
@group(0) @binding(1) var t_ssr: texture_2d<f32>;
@group(0) @binding(2) var s_lin: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let c_dims = vec2<i32>(textureDimensions(t_color, 0));
  let cp = clamp(vec2<i32>(in.uv * vec2<f32>(c_dims)), vec2<i32>(0), c_dims - vec2<i32>(1));
  let base_col = textureLoad(t_color, cp, 0);
  let refl = textureSampleLevel(t_ssr, s_lin, in.uv, 0.0);
  let weight = clamp(refl.a, 0.0, 0.95);
  return vec4<f32>(mix(base_col.rgb, refl.rgb, weight), base_col.a);
}
`;

export interface SsrKernelFeatureOptions {
  readonly name?: string | undefined;
  readonly stage?: KernelRenderFeatureStage | undefined;
  readonly hdrFormat?: GPUTextureFormat | undefined;
  readonly maxDistance?: number | undefined;
  readonly maxRoughness?: number | undefined;
  readonly thickness?: number | undefined;
  readonly intensity?: number | undefined;
  /** Optional SSR trace resolution scale in `[0.25, 1]` (default `1`; `0.5` enables half-res trace + bilinear composite). */
  readonly scale?: number | undefined;
  readonly enabled?: boolean | undefined;
}

export interface SsrKernelFeatureHandle {
  readonly feature: KernelRenderFeature<KernelStandardPipelineFrame>;
  /** Returns true when the requested scale differs from the installed SSR resolution scale. */
  setScale?(scale: number): boolean;
  dispose(): void;
}

/**
 * Creates a Screen-Space Reflections (`SsrKernelFeature`) running directly on `KernelRenderGraph`
 * over G-Buffer normals/roughness and shared `sceneDepth`.
 */
export function createSsrKernelFeature(
  assets: KernelAssetApi,
  options: SsrKernelFeatureOptions = {},
): Result<SsrKernelFeatureHandle, KernelError> {
  const hdrFormat = options.hdrFormat ?? 'rgba16float';
  const prefix = options.name ?? 'kernel.ssr';

  const shaderRes = assets.registerShaderProgram({
    code: buildSsrWgsl(false, false),
    vertexEntryPoint: 'vs_main',
    fragmentEntryPoint: 'fs_main',
    layoutFamilyId: 0,
    colorFormats: [hdrFormat],
    label: `${prefix}.trace`,
  });
  if (!shaderRes.ok) return shaderRes;
  const msaaRes = assets.registerShaderProgram({
    code: buildSsrWgsl(true, false),
    vertexEntryPoint: 'vs_main',
    fragmentEntryPoint: 'fs_main',
    layoutFamilyId: 0,
    colorFormats: [hdrFormat],
    label: `${prefix}.trace.msaa`,
  });
  const samplerRes = assets.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    label: `${prefix}.sampler`,
  });
  if (!samplerRes.ok) return samplerRes;

  const traceShader: ShaderProgramId = shaderRes.value;
  const traceMsaaShader: ShaderProgramId = msaaRes.ok ? msaaRes.value : traceShader;
  const linearSampler: SamplerId = samplerRes.value;
  let splitTraceShader: ShaderProgramId | undefined;
  let splitTraceMsaaShader: ShaderProgramId | undefined;
  let compositeShader: ShaderProgramId | undefined;
  let traceScale =
    typeof options.scale === 'number' && Number.isFinite(options.scale)
      ? Math.max(0.25, Math.min(1, options.scale))
      : 1;

  const ensureSplitShaders = (): boolean => {
    if (splitTraceShader !== undefined && compositeShader !== undefined) return true;
    const sRes = assets.registerShaderProgram({
      code: buildSsrWgsl(false, true),
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: 0,
      colorFormats: [hdrFormat],
      label: `${prefix}.trace-scaled`,
    });
    if (!sRes.ok) return false;
    const sMsaaRes = assets.registerShaderProgram({
      code: buildSsrWgsl(true, true),
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: 0,
      colorFormats: [hdrFormat],
      label: `${prefix}.trace-scaled.msaa`,
    });
    const cRes = assets.registerShaderProgram({
      code: SSR_COMPOSITE_WGSL,
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'fs_main',
      layoutFamilyId: 0,
      colorFormats: [hdrFormat],
      label: `${prefix}.composite`,
    });
    if (!cRes.ok) return false;
    splitTraceShader = sRes.value;
    splitTraceMsaaShader = sMsaaRes.ok ? sMsaaRes.value : sRes.value;
    compositeShader = cRes.value;
    return true;
  };

  const uboF32 = new Float32Array(56); // vp(16) + inv_vp(16) + inv_view(16) + cam_maxdist(4) + params(4)
  const uboBytes = new Uint8Array(uboF32.buffer);
  const invVpScratch = new Float32Array(16);
  const invViewScratch = new Float32Array(16);
  const identityMat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  const feature: KernelRenderFeature<KernelStandardPipelineFrame> = {
    name: prefix,
    stage: options.stage ?? 'after-opaque',
    enabled: options.enabled ?? true,
    install(builder, targets) {
      const gbufNormal = targets.extras?.gbufNormal;
      const gbufRough = targets.extras?.gbufRoughness;
      if (targets.sceneDepth === undefined || gbufNormal === undefined || gbufRough === undefined) {
        return ok(undefined);
      }
      const srcColor = targets.currentColor ?? targets.sceneColor;
      const depthView = builder.view(targets.sceneDepth, { aspect: 'depth-only' });
      const sceneScale =
        targets.sceneScale !== undefined && targets.sceneScale < 0.999 ? targets.sceneScale : 1;
      const useScaledTrace = traceScale < 0.999 && ensureSplitShaders();
      const outRes = builder.createTexture(`${prefix}.output`, {
        format: hdrFormat,
        ...(sceneScale < 0.999 ? { scale: sceneScale } : {}),
      });
      if (!outRes.ok) return outRes;

      const traceTargetRes = useScaledTrace
        ? builder.createTexture(`${prefix}.raw`, {
            format: hdrFormat,
            scale: Math.max(0.25, Math.min(1, traceScale * sceneScale)),
          })
        : outRes;
      if (!traceTargetRes.ok) return traceTargetRes;

      let bgId = 0;
      const passRes = builder.addRasterPass(`${prefix}.trace`, {
        reads: [srcColor, depthView, gbufNormal, gbufRough],
        colorAttachments: [
          {
            target: traceTargetRes.value,
            loadOp: 'clear',
            storeOp: 'store',
            clearColor: [0, 0, 0, useScaledTrace ? 0 : 1],
          },
        ],
        prepare: (frame, res) => {
          kernelMat4Invert(frame.camera.viewProj, invVpScratch);
          if (frame.camera.view !== undefined && frame.camera.view.length >= 16) {
            kernelMat4Invert(frame.camera.view, invViewScratch);
          } else {
            invViewScratch.set(identityMat);
          }
          uboF32.set(frame.camera.viewProj, 0);
          uboF32.set(invVpScratch, 16);
          uboF32.set(invViewScratch, 32);
          uboF32[48] = frame.camera.position[0];
          uboF32[49] = frame.camera.position[1];
          uboF32[50] = frame.camera.position[2];
          uboF32[51] = options.maxDistance ?? 24.0;
          uboF32[52] = options.maxRoughness ?? 0.55;
          uboF32[53] = options.thickness ?? 0.04;
          uboF32[54] = options.intensity ?? 1.0;
          const nMode =
            frame.gbufferNormalMode === 'view-packed'
              ? 1
              : frame.gbufferNormalMode === 'world'
                ? 2
                : 0;
          uboF32[55] = nMode;
          const slice = res.writeUniform(uboBytes);
          const b = res.beginBindingSet();
          b.bindUniformSlice(0, slice.offset, slice.length);
          res.bindTexture(b, 1, srcColor);
          res.bindTexture(b, 2, depthView);
          res.bindTexture(b, 3, gbufNormal);
          res.bindTexture(b, 4, gbufRough);
          b.bindSampler(5, linearSampler);
          bgId = b.finish();
        },
        encode: (pass, frame) => {
          if (bgId === 0) return;
          if (useScaledTrace && splitTraceShader !== undefined) {
            pass.drawFullscreen(
              frame.sampleCount === 4
                ? (splitTraceMsaaShader ?? splitTraceShader)
                : splitTraceShader,
              bgId as BindingSetId,
            );
            return;
          }
          pass.drawFullscreen(
            frame.sampleCount === 4 ? traceMsaaShader : traceShader,
            bgId as BindingSetId,
          );
        },
      });
      if (!passRes.ok) return passRes;

      if (useScaledTrace && compositeShader !== undefined) {
        const compShaderId = compositeShader;
        let compBgId = 0;
        const compRes = builder.addRasterPass(`${prefix}.composite`, {
          reads: [srcColor, traceTargetRes.value],
          colorAttachments: [
            { target: outRes.value, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
          ],
          prepare: (_frame, res) => {
            const b = res.beginBindingSet();
            res.bindTexture(b, 0, srcColor);
            res.bindTexture(b, 1, traceTargetRes.value);
            b.bindSampler(2, linearSampler);
            compBgId = b.finish();
          },
          encode: (pass) => {
            if (compBgId === 0) return;
            pass.drawFullscreen(compShaderId, compBgId as BindingSetId);
          },
        });
        if (!compRes.ok) return compRes;
      }

      targets.setCurrentColor?.(outRes.value);
      return ok(undefined);
    },
  };

  let disposed = false;
  return ok({
    feature,
    setScale(scale: number): boolean {
      const clamped = Number.isFinite(scale) ? Math.max(0.25, Math.min(1, scale)) : 1;
      if (Math.abs(clamped - traceScale) < 1e-4) return false;
      traceScale = clamped;
      return true;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      assets.destroySampler(linearSampler);
      assets.destroyShaderProgram(traceShader);
      if (traceMsaaShader !== traceShader) assets.destroyShaderProgram(traceMsaaShader);
      if (splitTraceShader !== undefined) assets.destroyShaderProgram(splitTraceShader);
      if (splitTraceMsaaShader !== undefined && splitTraceMsaaShader !== splitTraceShader) {
        assets.destroyShaderProgram(splitTraceMsaaShader);
      }
      if (compositeShader !== undefined) assets.destroyShaderProgram(compositeShader);
    },
  });
}
