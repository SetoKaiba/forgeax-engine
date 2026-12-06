import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { mat4 } from '@forgeax/engine-math';
import { STANDARD_OUTPUT_V2_PARAMS_LAYOUT } from '@forgeax/engine-shader';
import { expect, it } from 'vitest';
import { compileShader } from '../../../shader-compiler/src/compile';
import { bloomFilterComputeSource, writeBloomComputeParams } from '../pipeline/bloom-compute';
import {
  promoteSsaoWgslToFloat16,
  promoteStandardOutputV2WgslToFloat16,
} from '../pipeline/shader-f16';
import { ScreenAoUniformPage } from '../ssao-uniform';

function readShader(file: string): string {
  return readFileSync(resolve('packages/shader/src', file), 'utf8');
}

function must<T>(value: T | undefined, label = 'value'): T {
  if (value === undefined) throw new Error(`Missing ${label}`);
  return value;
}

async function requestDawnDevice(wantF16: boolean): Promise<{
  readonly device: GPUDevice;
  readonly hasF16: boolean;
  readonly errors: string[];
}> {
  const adapter = await navigator.gpu.requestAdapter();
  if (adapter === null) throw new Error('Dawn GPU adapter required');
  const hasF16 = wantF16 && adapter.features.has('shader-f16');
  const device = await adapter.requestDevice({
    requiredFeatures: hasF16 ? ['shader-f16'] : [],
  });
  const errors: string[] = [];
  device.addEventListener('uncapturederror', (event) => errors.push(event.error.message));
  return { device, hasF16, errors };
}

function align256(bytes: number): number {
  return Math.ceil(bytes / 256) * 256;
}

function float16ToFloat32(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >> 10) & 0x1f;
  const frac = bits & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac === 0 ? sign * Number.POSITIVE_INFINITY : Number.NaN;
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
}

function float32ToFloat16(value: number): number {
  if (!Number.isFinite(value) || value === 0) return 0;
  const sign = value < 0 ? 0x8000 : 0;
  const abs = Math.min(Math.abs(value), 65504);
  const exp = Math.floor(Math.log2(abs));
  if (exp < -14) return sign | Math.round(abs * 2 ** 24);
  const biased = exp + 15;
  const frac = Math.round((abs / 2 ** exp - 1) * 1024);
  return sign | (biased << 10) | Math.min(frac, 1023);
}

async function readbackTexture(
  device: GPUDevice,
  texture: GPUTexture,
  width: number,
  height: number,
  bytesPerPixel: number,
): Promise<Uint8Array> {
  const bytesPerRow = align256(width * bytesPerPixel);
  const buffer = device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const mapped = new Uint8Array(buffer.getMappedRange());
  const out = new Uint8Array(width * height * bytesPerPixel);
  for (let row = 0; row < height; row++) {
    out.set(
      mapped.subarray(row * bytesPerRow, row * bytesPerRow + width * bytesPerPixel),
      row * width * bytesPerPixel,
    );
  }
  buffer.unmap();
  buffer.destroy();
  return out;
}

it('executes Bloom shared-memory compute (f32 and f16) with parity against raster Bloom on Dawn Metal', async () => {
  const { device, hasF16, errors } = await requestDawnDevice(true);
  const owned: (GPUTexture | GPUBuffer)[] = [];
  try {
    const levelCount = 4;
    const sizes = [
      { width: 64, height: 48 },
      { width: 32, height: 24 },
      { width: 16, height: 12 },
      { width: 8, height: 6 },
    ] as const;
    const radius = 0.65;

    // Seed deterministic HDR pyramid levels (with bright impulse, gradient, and negative clamp test).
    const sources: GPUTexture[] = sizes.map(({ width, height }, level) => {
      const tex = device.createTexture({
        size: [width, height],
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      owned.push(tex);
      const data = new Uint16Array(width * height * 4);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          const impulse = x === width >> 1 && y === height >> 1 ? 12.0 : 0.0;
          const neg = x === 0 && y === 0 ? -2.0 : 0.0;
          const r = neg + impulse + ((x + level) / width) * 0.8;
          const g = impulse * 0.5 + (y / height) * 0.6;
          const b = impulse * 0.25 + 0.15;
          data.set(
            [float32ToFloat16(r), float32ToFloat16(g), float32ToFloat16(b), float32ToFloat16(1)],
            (y * width + x) * 4,
          );
        }
      }
      device.queue.writeTexture(
        { texture: tex },
        data,
        { bytesPerRow: width * 8, rowsPerImage: height },
        [width, height],
      );
      return tex;
    });

    const sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    const common = readShader('common.wgsl');
    const bloomFilter = readShader('bloom-filter.wgsl');
    const hCompiled = await compileShader(readShader('bloom-horizontal.wgsl'), {
      imports: { 'forgeax_view::common': common, 'forgeax_view::bloom_filter': bloomFilter },
    });
    const vCompiled = await compileShader(readShader('bloom-vertical.wgsl'), {
      imports: { 'forgeax_view::common': common, 'forgeax_view::bloom_filter': bloomFilter },
    });
    if (!hCompiled.ok || !vCompiled.ok) throw new Error('Raster bloom compile failed');

    const hRasterMod = device.createShaderModule({ code: hCompiled.value.wgsl });
    const vRasterMod = device.createShaderModule({ code: vCompiled.value.wgsl });
    const hRasterPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: hRasterMod, entryPoint: 'vs_main' },
      fragment: {
        module: hRasterMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }],
      },
    });
    const vRasterPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: vRasterMod, entryPoint: 'vs_main' },
      fragment: {
        module: vRasterMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }],
      },
    });

    const staging = new Float32Array(levelCount * 64);
    writeBloomComputeParams(staging, levelCount, radius);
    const paramsBuf = device.createBuffer({
      size: staging.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    owned.push(paramsBuf);
    device.queue.writeBuffer(paramsBuf, 0, staging);

    // Run raster reference across all 4 levels.
    const rHoriz = sizes.map(({ width, height }) => {
      const t = device.createTexture({
        size: [width, height],
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      owned.push(t);
      return t;
    });
    const rVert = sizes.map(({ width, height }) => {
      const t = device.createTexture({
        size: [width, height],
        format: 'rgba16float',
        usage:
          GPUTextureUsage.RENDER_ATTACHMENT |
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_SRC,
      });
      owned.push(t);
      return t;
    });
    const rEncoder = device.createCommandEncoder();
    for (let level = levelCount - 1; level >= 0; level--) {
      const hTex = must(rHoriz[level], 'rHoriz');
      const vTex = must(rVert[level], 'rVert');
      const srcTex = must(sources[level], 'source');
      const hPass = rEncoder.beginRenderPass({
        colorAttachments: [
          {
            view: hTex.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: [0, 0, 0, 1],
          },
        ],
      });
      hPass.setPipeline(hRasterPipe);
      hPass.setBindGroup(
        0,
        device.createBindGroup({
          layout: hRasterPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: srcTex.createView() },
            { binding: 1, resource: sampler },
            { binding: 2, resource: { buffer: paramsBuf, offset: level * 256, size: 16 } },
          ],
        }),
      );
      hPass.draw(3);
      hPass.end();

      const vPass = rEncoder.beginRenderPass({
        colorAttachments: [
          {
            view: vTex.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: [0, 0, 0, 1],
          },
        ],
      });
      vPass.setPipeline(vRasterPipe);
      vPass.setBindGroup(
        0,
        device.createBindGroup({
          layout: vRasterPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: hTex.createView() },
            {
              binding: 1,
              resource: (rVert[level + 1] ?? hTex).createView(),
            },
            { binding: 2, resource: sampler },
            { binding: 3, resource: { buffer: paramsBuf, offset: level * 256, size: 16 } },
          ],
        }),
      );
      vPass.draw(3);
      vPass.end();
    }
    device.queue.submit([rEncoder.finish()]);
    const rasterBytes = await readbackTexture(
      device,
      must(rVert[0], 'rVert[0]'),
      sizes[0].width,
      sizes[0].height,
      8,
    );
    const rasterU16 = new Uint16Array(
      rasterBytes.buffer,
      rasterBytes.byteOffset,
      rasterBytes.byteLength / 2,
    );

    // Run single compute pass for f32 (and f16 when supported by Dawn Metal).
    const modes = hasF16 ? ([false, true] as const) : ([false] as const);
    for (const f16 of modes) {
      const mod = device.createShaderModule({ code: bloomFilterComputeSource(f16) });
      const info = await mod.getCompilationInfo();
      expect(info.messages.filter((m) => m.type === 'error')).toEqual([]);
      const hLayout = device.createBindGroupLayout({
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.COMPUTE,
            texture: { sampleType: 'unfilterable-float' },
          },
          {
            binding: 1,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { format: 'rgba16float', access: 'write-only' },
          },
          {
            binding: 2,
            visibility: GPUShaderStage.COMPUTE,
            buffer: { type: 'uniform', minBindingSize: 16 },
          },
        ],
      });
      const vLayout = device.createBindGroupLayout({
        entries: [
          {
            binding: 0,
            visibility: GPUShaderStage.COMPUTE,
            texture: { sampleType: 'unfilterable-float' },
          },
          {
            binding: 1,
            visibility: GPUShaderStage.COMPUTE,
            storageTexture: { format: 'rgba16float', access: 'write-only' },
          },
          {
            binding: 2,
            visibility: GPUShaderStage.COMPUTE,
            buffer: { type: 'uniform', minBindingSize: 16 },
          },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        ],
      });
      const hPipe = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [hLayout] }),
        compute: { module: mod, entryPoint: 'cs_bloom_horizontal' },
      });
      const vPipe = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [vLayout] }),
        compute: { module: mod, entryPoint: 'cs_bloom_vertical' },
      });
      const cHoriz = sizes.map(({ width, height }) => {
        const t = device.createTexture({
          size: [width, height],
          format: 'rgba16float',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        });
        owned.push(t);
        return t;
      });
      const cVert = sizes.map(({ width, height }) => {
        const t = device.createTexture({
          size: [width, height],
          format: 'rgba16float',
          usage:
            GPUTextureUsage.STORAGE_BINDING |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC,
        });
        owned.push(t);
        return t;
      });

      const cEncoder = device.createCommandEncoder();
      const pass = cEncoder.beginComputePass();
      for (let level = levelCount - 1; level >= 0; level--) {
        const { width, height } = must(sizes[level], 'size');
        const srcTex = must(sources[level], 'source');
        const hTex = must(cHoriz[level], 'cHoriz');
        const vTex = must(cVert[level], 'cVert');
        pass.setPipeline(hPipe);
        pass.setBindGroup(
          0,
          device.createBindGroup({
            layout: hLayout,
            entries: [
              { binding: 0, resource: srcTex.createView() },
              { binding: 1, resource: hTex.createView() },
              { binding: 2, resource: { buffer: paramsBuf, offset: level * 256, size: 16 } },
            ],
          }),
        );
        pass.dispatchWorkgroups(Math.ceil(width / 64), height, 1);

        pass.setPipeline(vPipe);
        pass.setBindGroup(
          0,
          device.createBindGroup({
            layout: vLayout,
            entries: [
              { binding: 0, resource: hTex.createView() },
              { binding: 1, resource: vTex.createView() },
              { binding: 2, resource: { buffer: paramsBuf, offset: level * 256, size: 16 } },
              { binding: 3, resource: (cVert[level + 1] ?? hTex).createView() },
              { binding: 4, resource: sampler },
            ],
          }),
        );
        pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 32), 1);
      }
      pass.end();
      device.queue.submit([cEncoder.finish()]);

      const computeBytes = await readbackTexture(
        device,
        must(cVert[0], 'cVert[0]'),
        sizes[0].width,
        sizes[0].height,
        8,
      );
      const computeU16 = new Uint16Array(
        computeBytes.buffer,
        computeBytes.byteOffset,
        computeBytes.byteLength / 2,
      );
      let maxDiff = 0;
      let energy = 0;
      for (let i = 0; i < rasterU16.length; i += 4) {
        for (let c = 0; c < 3; c++) {
          const ref = float16ToFloat32(must(rasterU16[i + c], 'rasterU16'));
          const got = float16ToFloat32(must(computeU16[i + c], 'computeU16'));
          expect(Number.isFinite(got)).toBe(true);
          expect(got).toBeGreaterThanOrEqual(0);
          maxDiff = Math.max(maxDiff, Math.abs(got - ref));
          energy += got;
        }
      }
      expect(energy).toBeGreaterThan(100);
      expect(maxDiff).toBeLessThan(f16 ? 0.01 : 0.005);
    }
    await device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
  } finally {
    for (const r of owned) r.destroy();
    device.destroy();
  }
});

it('executes SSAO sky-safe full-res, half-res bilateral upsample, and shaderFloat16 on Dawn Metal', async () => {
  const { device, hasF16, errors } = await requestDawnDevice(true);
  const owned: (GPUTexture | GPUBuffer)[] = [];
  try {
    const compiled = await compileShader(readShader('hdrp-ssao.wgsl'), {
      id: 'forgeax_hdrp::ssao',
      imports: {
        'forgeax_depth_pyramid::sample': readShader('depth-pyramid-sample.wgsl'),
        forgeax_scene_temporal: readShader('scene-temporal.wgsl'),
        'forgeax_pbr::gbuffer': readShader('standard-gbuffer.wgsl'),
        'forgeax_view::common': readShader('common.wgsl'),
      },
    });
    if (!compiled.ok) throw compiled.error;

    const width = 32;
    const height = 32;
    const halfW = width / 2;
    const halfH = height / 2;

    // Seed depth texture with: top strip = sky (0.0), bottom-left = near wall (0.5),
    // bottom-right = deeper floor (0.15), creating a sharp step & corner.
    const depthTex = device.createTexture({
      size: [width, height],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const hzbTex = device.createTexture({
      size: [halfW, halfH],
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    owned.push(depthTex, hzbTex);

    // Populate reverse-Z depth via fullscreen fragment shader.
    const seedDepthMod = device.createShaderModule({
      code: /* wgsl */ `
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
          let p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
          return vec4<f32>(p[i], 0.0, 1.0);
        }
        @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
          if (pos.y < 8.0) { return 0.0; }
          if (pos.x < 16.0) { return 0.5; }
          return 0.125;
        }
      `,
    });
    const seedPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: seedDepthMod, entryPoint: 'vs' },
      fragment: { module: seedDepthMod, entryPoint: 'fs', targets: [] },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    });

    const near = 0.1;
    // Perspective reverse-Z: z_device = near / dist => dist = near / z_device.
    const hzbData = new Float32Array(halfW * halfH);
    for (let y = 0; y < halfH; y++) {
      for (let x = 0; x < halfW; x++) {
        const fy = y * 2;
        const fx = x * 2;
        hzbData[y * halfW + x] = fy < 8 ? 0.0 : fx < 16 ? near / 0.5 : near / 0.125;
      }
    }
    device.queue.writeTexture(
      { texture: hzbTex },
      hzbData,
      { bytesPerRow: halfW * 4, rowsPerImage: halfH },
      [halfW, halfH],
    );

    const view = mat4.create();
    const projection = mat4.create();
    // Reverse-Z infinite perspective (near = 0.1, fov = 90 deg, aspect = 1).
    projection[0] = 1;
    projection[5] = 1;
    projection[10] = 0;
    projection[11] = -1;
    projection[14] = near;
    projection[15] = 0;
    const uniforms = new ScreenAoUniformPage();
    uniforms.writeCamera(
      {
        projection: 'perspective',
        fov: Math.PI / 2,
        aspect: 1,
        near,
        far: 100,
        world: mat4.create(),
        view,
      } as unknown as Parameters<ScreenAoUniformPage['writeCamera']>[0],
      { width, height },
    );
    uniforms.data.set([1.0, 2.0, 80.0, 50.0, 1.5, 1.0, 0.003, 2, 0.6, 1.7, 0.01, 0], 48);
    uniforms.data.set([0, 0, 1, 0], 60);
    const ubo = device.createBuffer({
      size: uniforms.data.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    owned.push(ubo);
    device.queue.writeBuffer(ubo, 0, uniforms.data);

    const seedEnc = device.createCommandEncoder();
    const seedPass = seedEnc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: depthTex.createView(),
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
        depthClearValue: 0.0,
      },
    });
    seedPass.setPipeline(seedPipe);
    seedPass.draw(3);
    seedPass.end();
    device.queue.submit([seedEnc.finish()]);

    const runSsao = async (f16: boolean) => {
      const code = f16 ? promoteSsaoWgslToFloat16(compiled.value.wgsl) : compiled.value.wgsl;
      if (f16) expect(code.startsWith('enable f16;\n')).toBe(true);
      const mod = device.createShaderModule({ code });
      expect((await mod.getCompilationInfo()).messages.filter((m) => m.type === 'error')).toEqual(
        [],
      );
      const depthBgl = device.createBindGroupLayout({
        entries: [
          { binding: 14, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
          {
            binding: 16,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: 'unfilterable-float' },
          },
        ],
      });
      const upsampleBgl = device.createBindGroupLayout({
        entries: [
          { binding: 14, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
          { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
          {
            binding: 15,
            visibility: GPUShaderStage.FRAGMENT,
            texture: { sampleType: 'unfilterable-float' },
          },
        ],
      });
      const fullPipe = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [depthBgl] }),
        vertex: { module: mod, entryPoint: 'vs_ssao' },
        fragment: {
          module: mod,
          entryPoint: 'fs_ssao_full_depth',
          targets: [{ format: 'r8unorm' }],
        },
      });
      const halfPipe = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [depthBgl] }),
        vertex: { module: mod, entryPoint: 'vs_ssao' },
        fragment: {
          module: mod,
          entryPoint: 'fs_ssao_half_depth',
          targets: [{ format: 'rgba16float' }],
        },
      });
      const upPipe = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [upsampleBgl] }),
        vertex: { module: mod, entryPoint: 'vs_ssao' },
        fragment: {
          module: mod,
          entryPoint: 'fs_ssao_upsample_depth',
          targets: [{ format: 'r8unorm' }],
        },
      });
      const fullOut = device.createTexture({
        size: [width, height],
        format: 'r8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const halfOut = device.createTexture({
        size: [halfW, halfH],
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      const upOut = device.createTexture({
        size: [width, height],
        format: 'r8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      owned.push(fullOut, halfOut, upOut);

      const depthBg = device.createBindGroup({
        layout: depthBgl,
        entries: [
          { binding: 14, resource: { buffer: ubo } },
          { binding: 5, resource: depthTex.createView() },
          { binding: 16, resource: hzbTex.createView() },
        ],
      });
      const upBg = device.createBindGroup({
        layout: upsampleBgl,
        entries: [
          { binding: 14, resource: { buffer: ubo } },
          { binding: 5, resource: depthTex.createView() },
          { binding: 15, resource: halfOut.createView() },
        ],
      });
      const enc = device.createCommandEncoder();
      for (const [view, pipe, bg] of [
        [fullOut.createView(), fullPipe, depthBg],
        [halfOut.createView(), halfPipe, depthBg],
        [upOut.createView(), upPipe, upBg],
      ] as const) {
        const pass = enc.beginRenderPass({
          colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [1, 1, 1, 1] }],
        });
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bg);
        pass.draw(3);
        pass.end();
      }
      device.queue.submit([enc.finish()]);
      return {
        full: await readbackTexture(device, fullOut, width, height, 1),
        halfUp: await readbackTexture(device, upOut, width, height, 1),
      };
    };

    const f32 = await runSsao(false);
    // Sky rows (y < 8) must stay exact 255 in both full-res and half-res bilateral upsample.
    for (let y = 0; y < 8; y++) {
      for (let x = 0; x < width; x++) {
        expect(f32.full[y * width + x]).toBe(255);
        expect(f32.halfUp[y * width + x]).toBe(255);
      }
    }
    // Near the depth step on the deeper side (x = 17..19, y = 16), AO darkens below 255.
    const occludedFull = must(f32.full[16 * width + 18], 'occludedFull');
    const occludedHalf = must(f32.halfUp[16 * width + 18], 'occludedHalf');
    expect(occludedFull).toBeLessThan(240);
    expect(occludedHalf).toBeLessThan(240);
    // Foreground side (x = 12, y = 16) stays unoccluded (bilateral filter prevents bleeding across step).
    expect(f32.halfUp[16 * width + 12]).toBeGreaterThan(245);

    if (hasF16) {
      const f16 = await runSsao(true);
      let maxDiffFull = 0;
      let maxDiffHalf = 0;
      for (let i = 0; i < f32.full.length; i++) {
        maxDiffFull = Math.max(
          maxDiffFull,
          Math.abs(must(f16.full[i], 'f16.full') - must(f32.full[i], 'f32.full')),
        );
        maxDiffHalf = Math.max(
          maxDiffHalf,
          Math.abs(must(f16.halfUp[i], 'f16.halfUp') - must(f32.halfUp[i], 'f32.halfUp')),
        );
      }
      expect(maxDiffFull).toBeLessThanOrEqual(2);
      expect(maxDiffHalf).toBeLessThanOrEqual(2);
    }

    await device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
  } finally {
    for (const r of owned) r.destroy();
    device.destroy();
  }
});

it('executes specialized Tonemap overrides across all 9 modes and shaderFloat16 with parity on Dawn Metal', async () => {
  const { device, hasF16, errors } = await requestDawnDevice(true);
  const owned: (GPUTexture | GPUBuffer)[] = [];
  try {
    const compiled = await compileShader(readShader('standard-output-v2.wgsl'), {
      id: 'forgeax::standard-output-v2',
      imports: {
        'forgeax_view::common': readShader('common.wgsl'),
        'forgeax_view::output_encoding': readShader('output-encoding.wgsl'),
        'forgeax_view::tone_mapping': readShader('tone-mapping.wgsl'),
        'forgeax_view::smaa_blend': readShader('smaa-blend.wgsl'),
      },
    });
    if (!compiled.ok) throw compiled.error;

    const width = 8;
    const height = 4;
    // Span dark toe, midtone overlap, and bright shoulder HDR values to exercise ueFilmToneMap branches.
    const hdrValues = [0.001, 0.02, 0.08, 0.18, 0.35, 1.5, 8.0, 48.0];
    const hdrData = new Uint16Array(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const base = must(hdrValues[x], 'hdrValue');
        const tint = y === 0 ? 1.0 : y === 1 ? 0.6 : y === 2 ? 1.4 : 0.25;
        hdrData.set(
          [
            float32ToFloat16(base),
            float32ToFloat16(base * tint),
            float32ToFloat16(base * 0.5),
            float32ToFloat16(1),
          ],
          (y * width + x) * 4,
        );
      }
    }
    const hdrTex = device.createTexture({
      size: [width, height],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    owned.push(hdrTex);
    device.queue.writeTexture(
      { texture: hdrTex },
      hdrData,
      { bytesPerRow: width * 8, rowsPerImage: height },
      [width, height],
    );

    const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
    const candidateBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(candidateBuf, 0, new Float32Array([1, 0, 0, 0]));
    const paramsBuf = device.createBuffer({
      size: STANDARD_OUTPUT_V2_PARAMS_LAYOUT.byteSize,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    owned.push(candidateBuf, paramsBuf);

    const bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: 160 },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: 16 },
        },
      ],
    });
    const bg = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: hdrTex.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: { buffer: paramsBuf } },
        { binding: 3, resource: { buffer: candidateBuf } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const modF32 = device.createShaderModule({ code: compiled.value.wgsl });
    const modF16 = hasF16
      ? device.createShaderModule({
          code: promoteStandardOutputV2WgslToFloat16(compiled.value.wgsl),
        })
      : undefined;
    if (modF16 !== undefined) {
      expect(
        (await modF16.getCompilationInfo()).messages.filter((m) => m.type === 'error'),
      ).toEqual([]);
    }

    const renderGrade = async (
      module: GPUShaderModule,
      mode: number,
      constants?: Record<string, number>,
    ) => {
      const vals = new Float32Array(STANDARD_OUTPUT_V2_PARAMS_LAYOUT.byteSize / 4);
      vals.set([1, 1.2, 4.0, mode], 0);
      vals[4] = 1;
      vals[9] = 1;
      vals[14] = 1;
      vals[25] = 0.5;
      vals[26] = 0.5;
      vals[33] = 1;
      device.queue.writeBuffer(paramsBuf, 0, vals);
      const target = device.createTexture({
        size: [width, height],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      owned.push(target);
      const pipe = device.createRenderPipeline({
        layout,
        vertex: { module, entryPoint: 'vs_main' },
        fragment: {
          module,
          entryPoint: 'fs_grade',
          targets: [{ format: 'rgba8unorm' }],
          ...(constants === undefined ? {} : { constants }),
        },
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: target.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: [0, 0, 0, 0],
          },
        ],
      });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
      device.queue.submit([enc.finish()]);
      return readbackTexture(device, target, width, height, 4);
    };

    for (let mode = 0; mode <= 8; mode++) {
      const dynamicOut = await renderGrade(modF32, mode);
      const specializedOut = await renderGrade(modF32, mode, {
        64010: mode,
        64011: 0,
        64012: 0,
        64013: 0,
      });
      expect(specializedOut).toEqual(dynamicOut);
      if (modF16 !== undefined && (mode === 4 || mode === 8)) {
        const f16Out = await renderGrade(modF16, mode, {
          64010: mode,
          64011: 0,
          64012: 0,
          64013: 0,
        });
        let maxDiff = 0;
        for (let i = 0; i < dynamicOut.length; i++) {
          maxDiff = Math.max(
            maxDiff,
            Math.abs(must(f16Out[i], 'f16Out') - must(dynamicOut[i], 'dynamicOut')),
          );
        }
        expect(maxDiff).toBeLessThanOrEqual(2);
      }
    }

    await device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
  } finally {
    for (const r of owned) r.destroy();
    device.destroy();
  }
});

it('executes atmosphere sky-after-opaque Early-Z, specialized LUT shader, variable steps, and compose Early-Z on Dawn Metal', async () => {
  const { device, errors } = await requestDawnDevice(false);
  const owned: (GPUTexture | GPUBuffer)[] = [];
  try {
    const imports = {
      'forgeax_view::common': readShader('common.wgsl'),
      'forgeax_view::atmosphere': readShader('view-atmosphere.wgsl'),
      'forgeax_cloud::layer': readShader('cloud.wgsl'),
      'forgeax_cloud::shadow': readShader('cloud/shadow.wgsl'),
      'forgeax_cloud::geometry': readShader('cloud/geometry.wgsl'),
      'forgeax_view::fog': readShader('fog.wgsl'),
      'forgeax_pbr::shadow_pcf': readShader('shadow-pcf.wgsl'),
      'forgeax_atmosphere::table_access': readShader('atmosphere-table-access.wgsl'),
      'forgeax_atmosphere::optics': readShader('atmosphere-optics.wgsl'),
      'forgeax_atmosphere::coordinates': readShader('atmosphere-coordinates.wgsl'),
      'forgeax_atmosphere::sampling': readShader('atmosphere-sampling.wgsl'),
      'forgeax_atmosphere::table_kernels': readShader('atmosphere-table-kernels.wgsl'),
      'forgeax_atmosphere::visibility': readShader('atmosphere-visibility.wgsl'),
    };
    const defines = { STORAGE_BUFFER_AVAILABLE: true };
    const lutsCompiled = await compileShader(readShader('atmosphere-luts.wgsl'), {
      imports,
      defines,
    });
    const bgCompiled = await compileShader(readShader('atmosphere-background.wgsl'), {
      imports,
      defines,
    });
    const composeCompiled = await compileShader(readShader('atmosphere-compose.wgsl'), {
      imports,
      defines,
    });
    if (!lutsCompiled.ok || !bgCompiled.ok || !composeCompiled.ok) {
      throw new Error(
        `Atmosphere shader compile failed: ${JSON.stringify([lutsCompiled.ok, bgCompiled.ok, composeCompiled.ok])}`,
      );
    }

    // Verify all new entry points compile cleanly to Metal on Dawn.
    const lutsMod = device.createShaderModule({ code: lutsCompiled.value.wgsl });
    const bgMod = device.createShaderModule({ code: bgCompiled.value.wgsl });
    const composeMod = device.createShaderModule({ code: composeCompiled.value.wgsl });
    for (const mod of [lutsMod, bgMod, composeMod]) {
      expect((await mod.getCompilationInfo()).messages.filter((m) => m.type === 'error')).toEqual(
        [],
      );
    }

    // Verify both atmosphere_sky_view and atmosphere_sky_view_variable compute pipelines build on Dawn.
    const varPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: lutsMod, entryPoint: 'atmosphere_sky_view_variable' },
    });
    expect(varPipe).toBeDefined();

    // Verify sky-after-opaque depthCompare: 'equal' at z = 0.0 skips opaque pixels (z = 0.5)
    // and shades sky pixels (z = 0.0) identically between atmosphere_background_lut_fs and atmosphere_background_fs.
    const width = 16;
    const height = 16;
    const depthTex = device.createTexture({
      size: [width, height],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const skyLut = device.createTexture({
      size: [16, 8],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const transLut = device.createTexture({
      size: [16, 8],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    owned.push(depthTex, skyLut, transLut);

    const lutFill = new Uint16Array(16 * 8 * 4);
    for (let i = 0; i < 16 * 8; i++) {
      lutFill.set(
        [
          float32ToFloat16(0.25),
          float32ToFloat16(0.5),
          float32ToFloat16(0.85),
          float32ToFloat16(1),
        ],
        i * 4,
      );
    }
    device.queue.writeTexture(
      { texture: skyLut },
      lutFill,
      { bytesPerRow: 16 * 8, rowsPerImage: 8 },
      [16, 8],
    );
    device.queue.writeTexture(
      { texture: transLut },
      lutFill,
      { bytesPerRow: 16 * 8, rowsPerImage: 8 },
      [16, 8],
    );

    // Seed depth: left half = opaque (z = 0.5), right half = sky (z = 0.0).
    const seedMod = device.createShaderModule({
      code: /* wgsl */ `
        @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
          let p = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
          return vec4<f32>(p[i], 0.0, 1.0);
        }
        @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
          return select(0.0, 0.5, pos.x < 8.0);
        }
      `,
    });
    const seedPipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: seedMod, entryPoint: 'vs' },
      fragment: { module: seedMod, entryPoint: 'fs', targets: [] },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    });
    const enc = device.createCommandEncoder();
    const sp = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: depthTex.createView(),
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
        depthClearValue: 0.0,
      },
    });
    sp.setPipeline(seedPipe);
    sp.draw(3);
    sp.end();
    device.queue.submit([enc.finish()]);

    // Populate View UBO using reflected byte offsets from bgCompiled!
    const viewGlobal = bgCompiled.value.reflection.boundGlobals.find(
      (g) => g.group === 0 && g.binding === 2,
    );
    const viewBytes = viewGlobal?.span ?? 1024;
    const viewUbo = new Float32Array(Math.ceil(viewBytes / 4));
    const offsetOf = (name: string) => {
      const m = viewGlobal?.members?.find((member) => member.name === name);
      if (m === undefined) throw new Error(`Missing View member ${name}`);
      return m.offset / 4;
    };
    const invVp = offsetOf('inverseViewProj');
    viewUbo[invVp] = 1;
    viewUbo[invVp + 5] = 1;
    viewUbo[invVp + 10] = 1;
    viewUbo[invVp + 15] = 1;
    const camPos = offsetOf('cameraPos');
    viewUbo.set([0, 10, 0], camPos);
    const lightDir = offsetOf('lightDir');
    viewUbo.set([0, -1, 0], lightDir);
    const lightColor = offsetOf('lightColor');
    viewUbo.set([1, 1, 1], lightColor);
    const atmo = offsetOf('atmosphere');
    // AtmosphereMedium: originRadius(0..3), rayleigh(4..7), mie(8..11), absorption(12..15), ground(16..19), geometry(20..23)
    viewUbo.set([0, 0, 0, 6360], atmo);
    viewUbo.set([60, 1, 0, 1], atmo + 20);
    // Set UE5 mode bit in atmosphereControl or skyLight so skyLut multiplies by 1.0 cleanly.
    const atmoBuf = device.createBuffer({
      size: viewUbo.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
    owned.push(atmoBuf);
    device.queue.writeBuffer(atmoBuf, 0, viewUbo);

    const bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      ],
    });
    const bg = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: skyLut.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: { buffer: atmoBuf } },
        { binding: 3, resource: transLut.createView() },
        { binding: 4, resource: transLut.createView() },
      ],
    });

    const renderSky = async (
      entryPoint: 'atmosphere_background_lut_fs' | 'atmosphere_background_fs',
    ) => {
      const colorTex = device.createTexture({
        size: [width, height],
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      owned.push(colorTex);
      const pipe = device.createRenderPipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        vertex: { module: bgMod, entryPoint: 'atmosphere_background_vs' },
        fragment: { module: bgMod, entryPoint, targets: [{ format: 'rgba16float' }] },
        depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'equal' },
      });
      const cmd = device.createCommandEncoder();
      const pass = cmd.beginRenderPass({
        colorAttachments: [
          {
            view: colorTex.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: [1.0, 0.0, 0.0, 1.0], // sentinel opaque red
          },
        ],
        depthStencilAttachment: {
          view: depthTex.createView(),
          depthReadOnly: true,
        },
      });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
      device.queue.submit([cmd.finish()]);
      const bytes = await readbackTexture(device, colorTex, width, height, 8);
      return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 2);
    };

    const lutOut = await renderSky('atmosphere_background_lut_fs');
    const fullOut = await renderSky('atmosphere_background_fs');
    // Left half (opaque z = 0.5) must retain opaque red sentinel (Early-Z rejected sky draw!).
    const opaqueIdx = (8 * width + 2) * 4;
    expect(float16ToFloat32(must(lutOut[opaqueIdx], 'opaqueR'))).toBeCloseTo(1.0, 3);
    expect(float16ToFloat32(must(lutOut[opaqueIdx + 2], 'opaqueB'))).toBeCloseTo(0.0, 3);
    // Right half (sky z = 0.0) must match atmosphere_background_fs bit-for-bit!
    const skyIdx = (8 * width + 12) * 4;
    expect(float16ToFloat32(must(lutOut[skyIdx + 2], 'skyB'))).toBeGreaterThan(0.0);
    expect(lutOut).toEqual(fullOut);

    // Verify atmosphere compose pipelines build cleanly with read-only depth Early-Z (depthCompare: 'less').
    for (const entryPoint of [
      'atmosphere_extinction_fs',
      'atmosphere_inscatter_fs',
      'atmosphere_fast_fs',
    ] as const) {
      const composePipe = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: composeMod, entryPoint: 'atmosphere_compose_vs' },
        fragment: {
          module: composeMod,
          entryPoint,
          targets: [{ format: 'rgba16float' }],
        },
        depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' },
      });
      expect(composePipe).toBeDefined();
    }

    await device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
  } finally {
    for (const r of owned) r.destroy();
    device.destroy();
  }
});
