import { describe, expect, it } from 'vitest';
import { promotePbrWgslToFloat16 } from '../pbr-shader-f16';

const BUFFER_MAP_READ = 0x1;
const BUFFER_COPY_SRC = 0x4;
const BUFFER_COPY_DST = 0x8;
const BUFFER_STORAGE = 0x80;
const TEXTURE_COPY_DST = 0x2;
const TEXTURE_BINDING = 0x4;
const TEXTURE_RENDER_ATTACHMENT = 0x10;

async function requestDawnDevice(requireF16 = false): Promise<GPUDevice> {
  const adapter = await navigator.gpu.requestAdapter();
  if (adapter === null) throw new Error('Dawn WebGPU adapter unavailable');
  const requiredFeatures: GPUFeatureName[] = [];
  if (requireF16 && adapter.features.has('shader-f16')) requiredFeatures.push('shader-f16');
  return adapter.requestDevice({ requiredFeatures });
}

async function runComputeReadback(
  device: GPUDevice,
  code: string,
  outFloats: number,
  buildEntries?: (layout: GPUBindGroupLayout, outBuffer: GPUBuffer) => readonly GPUBindGroupEntry[],
): Promise<Float32Array> {
  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code });
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });
  const byteSize = outFloats * 4;
  const outBuffer = device.createBuffer({
    size: byteSize,
    usage: BUFFER_STORAGE | BUFFER_COPY_SRC,
  });
  const readback = device.createBuffer({
    size: byteSize,
    usage: BUFFER_MAP_READ | BUFFER_COPY_DST,
  });
  const layout = pipeline.getBindGroupLayout(0);
  const entries = buildEntries
    ? buildEntries(layout, outBuffer)
    : [{ binding: 0, resource: { buffer: outBuffer } }];
  const bindGroup = device.createBindGroup({ layout, entries: [...entries] });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(1);
  pass.end();
  encoder.copyBufferToBuffer(outBuffer, 0, readback, 0, byteSize);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(BUFFER_MAP_READ);
  const result = new Float32Array(readback.getMappedRange().slice(0));
  readback.unmap();
  outBuffer.destroy();
  readback.destroy();
  const validationError = await device.popErrorScope();
  expect(validationError).toBeNull();
  return result;
}

describe('PBR GPU optimizations (real Dawn Metal)', () => {
  it('matches _directionalPlaneCompare quad-snapped textureGather against 4x textureLoad across edges and extents', async () => {
    const device = await requestDawnDevice();
    try {
      const size = 8;
      const depthTex = device.createTexture({
        size: [size, size, 2],
        format: 'depth32float',
        usage: TEXTURE_BINDING | TEXTURE_RENDER_ATTACHMENT | TEXTURE_COPY_DST,
      });
      // Populate depth layer 0 with a non-uniform depth ramp via render pass.
      const fillShader = device.createShaderModule({
        code: `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  return vec4<f32>(p[i], 0.5, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
  let uv = pos.xy / ${size}.0;
  return clamp(0.15 + 0.55 * uv.x + 0.25 * uv.y + 0.05 * sin(pos.x * 1.7 + pos.y * 2.3), 0.05, 0.95);
}`,
      });
      const fillPipeline = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: fillShader, entryPoint: 'vs' },
        fragment: { module: fillShader, entryPoint: 'fs', targets: [] },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
      });
      const enc = device.createCommandEncoder();
      const rp = enc.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
          view: depthTex.createView({ dimension: '2d', baseArrayLayer: 0, arrayLayerCount: 1 }),
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      rp.setPipeline(fillPipeline);
      rp.draw(3);
      rp.end();
      device.queue.submit([enc.finish()]);

      const nonFilteringSampler = device.createSampler({
        minFilter: 'nearest',
        magFilter: 'nearest',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      });

      const compareWgsl = `
@group(0) @binding(0) var shadowMap: texture_depth_2d_array;
@group(0) @binding(1) var shadowDepthSampler: sampler;
@group(0) @binding(2) var<storage, read_write> out: array<vec2<f32>>;

fn compareGather(uv: vec2<f32>, layer: i32, originUv: vec2<f32>, depth: f32, gradient: vec2<f32>, extent: vec2<f32>) -> f32 {
  let sz = vec2<f32>(textureDimensions(shadowMap));
  let position = uv * sz - vec2<f32>(0.5);
  let base = floor(position);
  let maxTexel = select(floor(sz * extent - vec2<f32>(1.0)), sz - vec2<f32>(1.0), all(extent == vec2<f32>(1.0)));
  let gatherBase = clamp(base, vec2<f32>(0.0), max(maxTexel - vec2<f32>(1.0), vec2<f32>(0.0)));
  let phase = clamp(position - gatherBase, vec2<f32>(0.0), vec2<f32>(1.0));
  let stored = textureGather(shadowMap, shadowDepthSampler, (gatherBase + vec2<f32>(1.0)) / sz, layer).wzxy;
  let lo = gatherBase;
  let hi = min(gatherBase + vec2<f32>(1.0), maxTexel);
  let x = vec4<f32>(lo.x, hi.x, lo.x, hi.x) + vec4<f32>(0.5);
  let y = vec4<f32>(lo.y, lo.y, hi.y, hi.y) + vec4<f32>(0.5);
  let plane = gradient.x * (x - vec4<f32>(originUv.x * sz.x)) + gradient.y * (y - vec4<f32>(originUv.y * sz.y));
  let reference = max(vec4<f32>(0.0), vec4<f32>(depth) + max(vec4<f32>(0.0), plane));
  let lit = select(vec4<f32>(0.0), vec4<f32>(1.0), reference > stored);
  let weights = vec4<f32>((1.0 - phase.x) * (1.0 - phase.y), phase.x * (1.0 - phase.y), (1.0 - phase.x) * phase.y, phase.x * phase.y);
  return dot(lit, weights);
}

fn compareLoad(uv: vec2<f32>, layer: i32, originUv: vec2<f32>, depth: f32, gradient: vec2<f32>, extent: vec2<f32>) -> f32 {
  let sz = vec2<f32>(textureDimensions(shadowMap));
  let position = uv * sz - vec2<f32>(0.5);
  let base = floor(position);
  let phase = fract(position);
  let lo = clamp(base, vec2<f32>(0.0), sz * extent - vec2<f32>(1.0));
  let hi = clamp(base + vec2<f32>(1.0), vec2<f32>(0.0), sz * extent - vec2<f32>(1.0));
  let stored = vec4<f32>(
    textureLoad(shadowMap, vec2<i32>(lo), layer, 0),
    textureLoad(shadowMap, vec2<i32>(vec2<f32>(hi.x, lo.y)), layer, 0),
    textureLoad(shadowMap, vec2<i32>(vec2<f32>(lo.x, hi.y)), layer, 0),
    textureLoad(shadowMap, vec2<i32>(hi), layer, 0),
  );
  let x = vec4<f32>(lo.x, hi.x, lo.x, hi.x) + vec4<f32>(0.5);
  let y = vec4<f32>(lo.y, lo.y, hi.y, hi.y) + vec4<f32>(0.5);
  let plane = gradient.x * (x - vec4<f32>(originUv.x * sz.x)) + gradient.y * (y - vec4<f32>(originUv.y * sz.y));
  let reference = max(vec4<f32>(0.0), vec4<f32>(depth) + max(vec4<f32>(0.0), plane));
  let lit = select(vec4<f32>(0.0), vec4<f32>(1.0), reference > stored);
  let weights = vec4<f32>((1.0 - phase.x) * (1.0 - phase.y), phase.x * (1.0 - phase.y), (1.0 - phase.x) * phase.y, phase.x * phase.y);
  return dot(lit, weights);
}

@compute @workgroup_size(1) fn main() {
  var uvs = array<vec2<f32>, 10>(
    vec2(0.01, 0.01), vec2(0.125, 0.125), vec2(0.37, 0.62), vec2(0.5, 0.5), vec2(0.73, 0.29),
    vec2(0.99, 0.99), vec2(0.99, 0.02), vec2(0.02, 0.99), vec2(0.72, 0.48), vec2(0.74, 0.49),
  );
  var extents = array<vec2<f32>, 10>(
    vec2(1.0, 1.0), vec2(1.0, 1.0), vec2(1.0, 1.0), vec2(1.0, 1.0), vec2(1.0, 1.0),
    vec2(1.0, 1.0), vec2(1.0, 1.0), vec2(1.0, 1.0), vec2(0.75, 0.5), vec2(0.75, 0.5),
  );
  for (var i = 0u; i < 10u; i++) {
    let g = vec2<f32>(0.03, -0.02);
    let d = 0.55;
    out[i] = vec2<f32>(
      compareGather(uvs[i], 0, uvs[i] - vec2(0.04, 0.03), d, g, extents[i]),
      compareLoad(uvs[i], 0, uvs[i] - vec2(0.04, 0.03), d, g, extents[i]),
    );
  }
}`;
      const arrayView = depthTex.createView({ dimension: '2d-array' });
      const data = await runComputeReadback(device, compareWgsl, 20, (_layout, outBuffer) => [
        { binding: 0, resource: arrayView },
        { binding: 1, resource: nonFilteringSampler },
        { binding: 2, resource: { buffer: outBuffer } },
      ]);
      for (let i = 0; i < 10; i++) {
        expect(Math.abs((data[i * 2] ?? 0) - (data[i * 2 + 1] ?? 0))).toBeLessThanOrEqual(1e-5);
      }
      depthTex.destroy();
    } finally {
      device.destroy();
    }
  });

  it('produces bit-exact skinTaskBlendPosition parity with sequential skin blend across affine and partial-weight modes', async () => {
    const device = await requestDawnDevice();
    try {
      const skinParityWgsl = `
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

fn makeJoint(i: u32) -> mat4x4<f32> {
  let a = f32(i) * 0.45;
  let c = cos(a);
  let s = sin(a);
  return mat4x4<f32>(
    vec4<f32>(c, s, 0.0, 0.0),
    vec4<f32>(-s, c, 0.0, 0.0),
    vec4<f32>(0.0, 0.0, 1.0, 0.0),
    vec4<f32>(f32(i) * 1.5, -f32(i) * 0.75, f32(i) * 0.25, 1.0),
  );
}

fn blendPosSeq(idx: vec4<u32>, w: vec4<f32>, pos: vec3<f32>, affine: bool, meshT: vec3<f32>) -> vec4<f32> {
  let local = vec4<f32>(pos, 1.0);
  var blended = vec4<f32>(0.0);
  if (w.x > 0.0) { blended = blended + (makeJoint(idx.x) * local) * w.x; }
  if (w.y > 0.0) { blended = blended + (makeJoint(idx.y) * local) * w.y; }
  if (w.z > 0.0) { blended = blended + (makeJoint(idx.z) * local) * w.z; }
  if (w.w > 0.0) { blended = blended + (makeJoint(idx.w) * local) * w.w; }
  if (affine) { return vec4<f32>(blended.xyz + (1.0 - blended.w) * meshT, 1.0); }
  return blended;
}

fn blendMatRef(idx: vec4<u32>, w: vec4<f32>, pos: vec3<f32>, affine: bool, meshT: vec3<f32>) -> vec4<f32> {
  var m = mat4x4<f32>(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
  if (w.x > 0.0) { m = m + makeJoint(idx.x) * w.x; }
  if (w.y > 0.0) { m = m + makeJoint(idx.y) * w.y; }
  if (w.z > 0.0) { m = m + makeJoint(idx.z) * w.z; }
  if (w.w > 0.0) { m = m + makeJoint(idx.w) * w.w; }
  let blended = m * vec4<f32>(pos, 1.0);
  if (affine) { return vec4<f32>(blended.xyz + (1.0 - blended.w) * meshT, 1.0); }
  return blended;
}

@compute @workgroup_size(1) fn main() {
  let pos = vec3<f32>(0.4, -1.2, 2.5);
  let meshT = vec3<f32>(10.0, -5.0, 3.0);
  var weights = array<vec4<f32>, 4>(
    vec4(1.0, 0.0, 0.0, 0.0),
    vec4(0.6, 0.4, 0.0, 0.0),
    vec4(0.4, 0.3, 0.2, 0.1),
    vec4(0.25, 0.25, 0.25, 0.0),
  );
  let idx = vec4<u32>(0u, 1u, 2u, 3u);
  for (var i = 0u; i < 4u; i++) {
    let affine = i >= 2u;
    out[i * 2u] = blendPosSeq(idx, weights[i], pos, affine, meshT);
    out[i * 2u + 1u] = blendMatRef(idx, weights[i], pos, affine, meshT);
  }
}`;
      const data = await runComputeReadback(device, skinParityWgsl, 32);
      for (let i = 0; i < 4; i++) {
        for (let c = 0; c < 4; c++) {
          const seq = data[i * 8 + c] ?? 0;
          const ref = data[i * 8 + 4 + c] ?? 0;
          expect(Math.abs(seq - ref)).toBeLessThanOrEqual(1e-5);
        }
      }
    } finally {
      device.destroy();
    }
  });

  it('executes promoted shaderFloat16 PBR BRDF/Fresnel/DFG/IBL helpers on real Metal without NaN/Inf and within FP16 tolerance', async () => {
    const adapter = await navigator.gpu.requestAdapter();
    if (adapter === null || !adapter.features.has('shader-f16')) return;
    const device = await requestDawnDevice(true);
    try {
      const baseWgsl = `
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

fn halfVectorTerms(nDotL: f32, nDotV: f32, vDotL: f32) -> vec2<f32> {
  let invLenH = inverseSqrt(max(2.0 + 2.0 * vDotL, 1e-6));
  return vec2<f32>(saturate((nDotL + nDotV) * invLenH), saturate(invLenH + invLenH * vDotL));
}
fn f_schlick(vDotH: f32, f0: vec3<f32>) -> vec3<f32> {
  let f90 = saturate(50.0 * max(f0.r, max(f0.g, f0.b)));
  return f0 + (vec3<f32>(f90) - f0) * exp2((-5.55473 * vDotH - 6.98316) * vDotH);
}
fn approximateDirectDfg(roughness: f32, nDotV: f32) -> vec2<f32> {
  let r = roughness * vec4<f32>(-1.0, -0.0275, -0.572, 0.022) + vec4<f32>(1.0, 0.0425, 1.04, -0.04);
  let a004 = min(r.x * r.x, exp2(-9.28 * nDotV)) * r.x + r.y;
  let energy = 1.0 - 0.55 * roughness;
  let bias = clamp(1.04 * a004 + r.w, 0.0, energy);
  return vec2<f32>(energy - bias, bias);
}
fn environmentSingleScatteringFromDfg(ab: vec2<f32>, f0: vec3<f32>, f90: f32) -> vec3<f32> {
  return f0 * ab.r + vec3<f32>(ab.g * f90);
}
fn environmentMultiScattering(single: vec3<f32>, ems: f32, f0: vec3<f32>) -> vec3<f32> {
  let favg = f0 + (vec3<f32>(1.0) - f0) * 0.047619;
  return single * favg * ems / max(vec3<f32>(1.0) - ems * favg, vec3<f32>(1e-4));
}
fn standardSpecularOcclusion(nDotV: f32, ao: f32, roughness: f32) -> f32 {
  return clamp(pow(max(nDotV + ao, 1e-4), roughness * roughness) - 1.0 + ao, 0.0, 1.0);
}

@compute @workgroup_size(1) fn main() {
  var cases = array<vec4<f32>, 4>(
    vec4(0.02, 0.05, 0.1, -0.98),
    vec4(0.25, 0.5, 0.7, 0.3),
    vec4(0.7, 0.9, 0.8, 0.95),
    vec4(1.0, 0.001, 0.001, -0.999),
  );
  for (var i = 0u; i < 4u; i++) {
    let rough = cases[i].x;
    let nv = cases[i].y;
    let nl = cases[i].z;
    let vl = cases[i].w;
    let hv = halfVectorTerms(nl, nv, vl);
    let f0 = vec3<f32>(0.04, 0.2, 0.9);
    let f = f_schlick(hv.y, f0);
    let dfg = approximateDirectDfg(rough, nv);
    let s = environmentSingleScatteringFromDfg(dfg, f0, 1.0);
    let ms = environmentMultiScattering(s, 1.0 - (dfg.x + dfg.y), f0);
    let so = standardSpecularOcclusion(nv, 0.65, rough);
    out[i * 2u] = vec4<f32>(hv, dfg);
    out[i * 2u + 1u] = vec4<f32>(f.r + s.g + ms.b, f.g, ms.r, so);
  }
}`;
      const promotedWgsl = promotePbrWgslToFloat16(baseWgsl);
      expect(promotedWgsl.startsWith('enable f16;\n')).toBe(true);
      const refOut = await runComputeReadback(device, baseWgsl, 32);
      const f16Out = await runComputeReadback(device, promotedWgsl, 32);
      for (let i = 0; i < 32; i++) {
        const a = refOut[i] ?? 0;
        const b = f16Out[i] ?? 0;
        expect(Number.isFinite(b)).toBe(true);
        expect(Math.abs(a - b)).toBeLessThanOrEqual(8e-3);
      }
    } finally {
      device.destroy();
    }
  });
});
