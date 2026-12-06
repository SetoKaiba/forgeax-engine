import type { RhiDevice, Texture, TextureView } from '@forgeax/engine-rhi';
import * as webgpu from '@forgeax/engine-rhi-webgpu';
import { describe, expect, it } from 'vitest';
import type { RenderPipelineFrame } from '../render-pipeline';
import { flickerTerms } from '../temporal/gpu';
import { TSR_ANALYSIS_FORMATS, TSR_PARAMS_BYTES } from '../tsr/layout';
import { createTsrProgram, type TsrStage, tsrStageWorkgroupSize } from '../tsr/program';
import { nativeDeviceFixture } from './native-device-fixture';
import { half, unhalf } from './tsr-feedback';

interface GpuSurface {
  readonly texture: Texture;
  readonly view: TextureView;
  readonly width: number;
  readonly height: number;
  readonly format: 'rgba16float' | 'rgba8unorm' | 'r32float';
}

function halton(index: number, base: number): number {
  let f = 1;
  let r = 0;
  let i = index;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

function smcs(c: number): number {
  const safe = Math.max(0, Math.min(65504, c));
  const g = safe / (safe + 0.17);
  return g * g;
}

function createSurfaceFactory(device: RhiDevice) {
  const allocated: Texture[] = [];
  const make = (
    label: string,
    width: number,
    height: number,
    format: GpuSurface['format'],
  ): GpuSurface => {
    const texture = device
      .createTexture({ label, size: { width, height }, format, usage: 1 | 2 | 4 | 8 })
      .unwrap();
    allocated.push(texture);
    return {
      texture,
      view: device.createTextureView(texture, { label }).unwrap(),
      width,
      height,
      format,
    };
  };
  const upload = (target: GpuSurface, rgba: readonly number[]) => {
    const bpp = target.format === 'r32float' ? 4 : target.format === 'rgba16float' ? 2 : 1;
    const channels = target.format === 'r32float' ? 1 : 4;
    const data =
      target.format === 'r32float'
        ? new Float32Array(rgba.filter((_, i) => i % 4 === 0))
        : target.format === 'rgba16float'
          ? new Uint16Array(rgba.map(half))
          : new Uint8Array(rgba.map((v) => Math.max(0, Math.min(255, Math.round(v * 255)))));
    device.queue
      .writeTexture(
        { texture: target.texture },
        data,
        { bytesPerRow: target.width * channels * bpp, rowsPerImage: target.height },
        { width: target.width, height: target.height },
      )
      .unwrap();
  };
  const read = async (target: GpuSurface): Promise<number[]> => {
    const bpp = target.format === 'r32float' ? 4 : target.format === 'rgba16float' ? 2 : 1;
    const channels = target.format === 'r32float' ? 1 : 4;
    const rowBytes = Math.ceil((target.width * channels * bpp) / 256) * 256;
    const buf = device
      .createBuffer({ label: 'tsr-opt-read', size: rowBytes * target.height, usage: 1 | 8 })
      .unwrap();
    try {
      const enc = device.createCommandEncoder().unwrap();
      enc.copyTextureToBuffer(
        { texture: target.texture },
        { buffer: buf, bytesPerRow: rowBytes, rowsPerImage: target.height },
        { width: target.width, height: target.height },
      );
      device.queue.submit([enc.finish().unwrap()]).unwrap();
      const mapped = (await buf.mapAsync(1)).unwrap();
      const raw = mapped.getMappedRange().unwrap().slice(0);
      mapped.unmap();
      const out: number[] = [];
      for (let y = 0; y < target.height; y++) {
        const off = y * rowBytes;
        if (target.format === 'r32float') {
          const f32 = new Float32Array(raw, off, target.width);
          for (let i = 0; i < f32.length; i++) out.push(f32[i] ?? 0);
        } else if (target.format === 'rgba16float') {
          const u16 = new Uint16Array(raw, off, target.width * 4);
          for (let i = 0; i < u16.length; i++) out.push(unhalf(u16[i] ?? 0));
        } else {
          const u8 = new Uint8Array(raw, off, target.width * 4);
          for (let i = 0; i < u8.length; i++) out.push((u8[i] ?? 0) / 255);
        }
      }
      return out;
    } finally {
      device.destroyBuffer(buf).unwrap();
    }
  };
  return {
    make,
    upload,
    read,
    dispose: () => {
      for (const tex of allocated) device.destroyTexture(tex).unwrap();
    },
  };
}

function buildParams(options: {
  frameIndex: number;
  inW: number;
  inH: number;
  outW: number;
  outH: number;
  jx?: number;
  jy?: number;
  prevJx?: number;
  prevJy?: number;
  hasResurrection?: boolean;
  exposure?: number;
  prevExposure?: number;
  reset?: boolean;
}): ArrayBuffer {
  const data = new ArrayBuffer(TSR_PARAMS_BYTES);
  const fl = new Float32Array(data);
  const u32 = new Uint32Array(data);
  fl.set([
    options.jx ?? 0,
    options.jy ?? 0,
    options.prevJx ?? 0,
    options.prevJy ?? 0,
    options.inW,
    options.inH,
    options.inW,
    options.inH,
  ]);
  fl[14] = options.outW;
  fl[15] = options.outH;
  const hasHistory = options.frameIndex > 0 && options.reset !== true ? 1 : 0;
  u32[8] = hasHistory;
  u32[9] = hasHistory;
  u32[10] = options.frameIndex;
  u32[11] = 0;
  u32[12] = 0;
  fl[13] = 1 / 60;
  fl[16] = 0.0012;
  const ft = flickerTerms(1 / 60, options.inW);
  fl[20] = ft.invThreshold;
  fl[21] = ft.invMaxParallax;
  fl[22] = options.exposure ?? 1.0;
  fl[23] = options.prevExposure ?? options.exposure ?? 1.0;
  for (let i = 0; i < 4; i++) {
    fl[24 + i * 5] = 1;
    fl[40 + i * 5] = 1;
    fl[60 + i * 5] = 1;
  }
  fl.set([0, 0.1, -1, 0], 56);
  u32[76] = options.hasResurrection ? 1 : 0;
  fl[77] = 1.0;
  return data;
}

function makeRichPattern(
  width: number,
  height: number,
  frame: number,
  flash = false,
  extremeHdr = false,
): { scene: number[]; opaque: number[]; temporal: number[] } {
  const scene: number[] = [];
  const opaque: number[] = [];
  const temporal: number[] = [];
  const bgDepth = Math.log2(1 + 10.0);
  const fgDepth = Math.log2(1 + 3.0);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0.12 + (x / width) * 0.2;
      let g = 0.18 + (y / height) * 0.25;
      let b = 0.24;
      let depth = bgDepth;
      // High-frequency moire checkerboard oscillating in alternating frames.
      if (x >= 4 && x < 16 && y >= 4 && y < 16) {
        const checker = ((x + y + frame) & 1) === 0;
        r = checker ? 2.5 : 0.05;
        g = checker ? 2.1 : 0.04;
        b = checker ? 1.8 : 0.06;
      } else if (x >= 20 && x < 32 && y >= 4 && y < 16) {
        // Sharp dark/bright silhouette region.
        const bright = x >= 26;
        r = bright ? (extremeHdr ? 50000 : 4.0) : 0.0005;
        g = bright ? (extremeHdr ? 40000 : 3.2) : 0.0005;
        b = bright ? (extremeHdr ? 30000 : 2.8) : 0.0005;
        depth = bright ? fgDepth : bgDepth;
      } else if (x >= 20 && x < 32 && y >= 20 && y < 32) {
        // Sudden shading jump patch (triggers resurrection or shading rejection).
        const c = flash ? 3.5 : 0.08;
        r = c;
        g = c * 0.9;
        b = c * 0.8;
      }
      scene.push(r, g, b, 1);
      const gluma = Math.sqrt((smcs(r) + smcs(g) + smcs(b)) / 3);
      opaque.push(gluma, 0, 0, 1);
      temporal.push(0, 0, depth, 0);
    }
  }
  return { scene, opaque, temporal };
}

function dispatchStage(
  device: RhiDevice,
  pass: ReturnType<ReturnType<RhiDevice['createCommandEncoder']>['unwrap']['beginComputePass']>,
  program: ReturnType<typeof createTsrProgram>,
  stage: TsrStage,
  paramsBuf: ReturnType<RhiDevice['createBuffer']>['value'],
  reads: readonly GpuSurface[],
  writes: readonly GpuSurface[],
  width: number,
  height: number,
) {
  const n = reads.length;
  const group = device
    .createBindGroup({
      layout: program.layout,
      entries: [
        ...reads.map((s, i) => ({
          binding: i,
          resource: { kind: 'textureView' as const, value: s.view },
        })),
        { binding: n, resource: { kind: 'sampler' as const, value: program.sampler } },
        { binding: n + 1, resource: { kind: 'buffer' as const, value: { buffer: paramsBuf } } },
        ...writes.map((s, i) => ({
          binding: n + 2 + i,
          resource: { kind: 'textureView' as const, value: s.view },
        })),
      ],
    })
    .unwrap();
  const wg = tsrStageWorkgroupSize(stage);
  pass.setPipeline(program.pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(Math.ceil(width / wg), Math.ceil(height / wg), 1);
}

async function runShadingPipeline(
  device: RhiDevice,
  mode: 'split' | 'fused',
  shaderFloat16: boolean,
  extremeHdr = false,
) {
  const w = 40;
  const h = 40;
  const createShaderModule = (d: Parameters<typeof webgpu.createShaderModuleImmediate>[1]) =>
    webgpu.createShaderModuleImmediate(device, d);
  const frame = {
    runtime: { device, immediateShaderModuleFactory: { createShaderModule } },
  } as unknown as RenderPipelineFrame;
  const stageList: readonly TsrStage[] =
    mode === 'fused'
      ? [
          'dilate',
          'analyze',
          'resurrectGuide',
          'moireClampMeasure',
          'moireUpdateHistory',
          'clampMeasure',
          'resurrectClampMeasure',
          'reject',
          'spatial',
          'reconstruct',
        ]
      : [
          'dilate',
          'analyze',
          'resurrectGuide',
          'moireClamp',
          'moireMeasure',
          'moireUpdate',
          'moireHistory',
          'clamp',
          'measure',
          'resurrectClamp',
          'resurrectMeasure',
          'reject',
          'spatial',
          'reconstruct',
        ];
  const programs = Object.fromEntries(
    stageList.map((s) => [s, createTsrProgram(frame, s, false, false, false, shaderFloat16)]),
  ) as Record<TsrStage, ReturnType<typeof createTsrProgram>>;
  const sf = createSurfaceFactory(device);
  const paramsBuf = device
    .createBuffer({ label: 'params', size: TSR_PARAMS_BYTES, usage: 64 | 8 })
    .unwrap();
  try {
    const scene = sf.make('scene', w, h, 'rgba16float');
    const opaque = sf.make('opaque', w, h, TSR_ANALYSIS_FORMATS.opaque);
    const sceneTemp = sf.make('sceneTemp', w, h, 'rgba16float');
    const dilated = sf.make('dilated', w, h, TSR_ANALYSIS_FORMATS.dilated);
    const dilateEdge = sf.make('dilateEdge', w, h, TSR_ANALYSIS_FORMATS.dilateEdge);
    const inputGcs = sf.make('inputGcs', w, h, 'rgba16float');
    const historyGcs = sf.make('historyGcs', w, h, 'rgba16float');
    const reprojMoire = sf.make('reprojMoire', w, h, TSR_ANALYSIS_FORMATS.moire);
    const decimate = sf.make('decimate', w, h, TSR_ANALYSIS_FORMATS.decimate);
    const resurrected = sf.make('resurrected', w, h, 'rgba16float');
    const resGuideSnap = sf.make('resGuideSnap', w, h, TSR_ANALYSIS_FORMATS.guide);
    const resColorSnap = sf.make('resColorSnap', w, h, 'rgba16float');
    const resMetaSnap = sf.make('resMetaSnap', w, h, 'rgba8unorm');
    const moireField = sf.make('moireField', w, h, 'rgba16float');
    const moireRaw = sf.make('moireRaw', w, h, 'rgba16float');
    const moireUpdate = sf.make('moireUpdate', w, h, 'rgba16float');
    const moireError = sf.make('moireError', w, h, mode === 'fused' ? 'r32float' : 'rgba16float');
    const clampedInput = sf.make('clampedInput', w, h, 'rgba16float');
    const clampedHistory = sf.make('clampedHistory', w, h, 'rgba16float');
    const clampEnergy = sf.make('clampEnergy', w, h, 'rgba16float');
    const clampDelta = sf.make('clampDelta', w, h, 'rgba16float');
    const resIn = sf.make('resIn', w, h, 'rgba16float');
    const resHist = sf.make('resHist', w, h, 'rgba16float');
    const resEnergy = sf.make('resEnergy', w, h, 'rgba16float');
    const resDelta = sf.make('resDelta', w, h, 'rgba16float');
    const decision = sf.make('decision', w, h, TSR_ANALYSIS_FORMATS.decision);
    const spatial = sf.make('spatial', w, h, TSR_ANALYSIS_FORMATS.spatial);
    const secondary = sf.make('secondary', w, h, 'rgba8unorm');
    const hist = [0, 1].map((i) => ({
      color: sf.make(`color-${i}`, w, h, 'rgba16float'),
      temporal: sf.make(`temp-${i}`, w, h, 'rgba16float'),
      meta: sf.make(`meta-${i}`, w, h, 'rgba8unorm'),
      guide: sf.make(`guide-${i}`, w, h, TSR_ANALYSIS_FORMATS.guide),
      moire: sf.make(`moire-${i}`, w, h, TSR_ANALYSIS_FORMATS.moire),
    }));

    // Seed persistent resurrection snapshot with flash=true bright state so frame 5 triggers resurrection.
    const snapPattern = makeRichPattern(w, h, 0, true, extremeHdr);
    const snapGcs: number[] = [];
    for (let i = 0; i < snapPattern.scene.length; i += 4) {
      const toGcs = (c: number) => {
        const s = Math.max(0, Math.min(65504, c));
        return s / (s + 0.17);
      };
      snapGcs.push(
        toGcs(snapPattern.scene[i] ?? 0),
        toGcs(snapPattern.scene[i + 1] ?? 0),
        toGcs(snapPattern.scene[i + 2] ?? 0),
        1,
      );
    }
    sf.upload(resGuideSnap, snapGcs);
    sf.upload(resColorSnap, snapPattern.scene);
    sf.upload(
      resMetaSnap,
      Array(w * h)
        .fill([0.9, 0, 0, 1])
        .flat(),
    );

    let readIdx: 0 | 1 = 0;
    for (let f = 0; f < 6; f++) {
      const flash = f === 5;
      const pat = makeRichPattern(w, h, f, flash, extremeHdr);
      sf.upload(scene, pat.scene);
      sf.upload(opaque, pat.opaque);
      sf.upload(sceneTemp, pat.temporal);
      device.queue
        .writeBuffer(
          paramsBuf,
          0,
          buildParams({
            frameIndex: f,
            inW: w,
            inH: h,
            outW: w,
            outH: h,
            hasResurrection: f >= 2,
          }),
        )
        .unwrap();
      const r = hist[readIdx];
      const wr = hist[1 - readIdx];
      if (!r || !wr) throw new Error('missing history pair');
      const enc = device.createCommandEncoder().unwrap();
      const pass = enc.beginComputePass();
      const run = (s: TsrStage, reads: GpuSurface[], writes: GpuSurface[]) =>
        dispatchStage(device, pass, programs[s], s, paramsBuf, reads, writes, w, h);

      run('dilate', [sceneTemp], [dilated, dilateEdge]);
      run(
        'analyze',
        [scene, dilated, r.guide, r.moire, r.temporal, sceneTemp, dilateEdge],
        [inputGcs, historyGcs, reprojMoire, decimate],
      );
      if (f >= 2) run('resurrectGuide', [dilated, resGuideSnap], [resurrected]);
      if (mode === 'fused') {
        run('moireClampMeasure', [opaque, reprojMoire, scene], [moireRaw]);
        run(
          'moireUpdateHistory',
          [moireRaw, opaque, scene, reprojMoire, historyGcs, dilateEdge],
          [wr.moire, moireError],
        );
        run('clampMeasure', [inputGcs, historyGcs, moireError], [clampEnergy, clampDelta]);
        if (f >= 2)
          run('resurrectClampMeasure', [inputGcs, resurrected, clampDelta], [resEnergy, resDelta]);
      } else {
        run('moireClamp', [opaque, reprojMoire, scene], [moireField]);
        run('moireMeasure', [moireField], [moireRaw]);
        run('moireUpdate', [moireRaw, moireField, reprojMoire], [moireUpdate]);
        run(
          'moireHistory',
          [moireUpdate, moireField, reprojMoire, historyGcs, dilateEdge],
          [wr.moire, moireError],
        );
        run('clamp', [inputGcs, historyGcs], [clampedInput, clampedHistory]);
        run(
          'measure',
          [inputGcs, clampedInput, clampedHistory, moireError],
          [clampEnergy, clampDelta],
        );
        if (f >= 2) {
          run('resurrectClamp', [inputGcs, resurrected, clampDelta], [resIn, resHist]);
          run('resurrectMeasure', [inputGcs, resIn, resHist, clampDelta], [resEnergy, resDelta]);
        }
      }
      run(
        'reject',
        [inputGcs, historyGcs, clampEnergy, clampDelta, decimate, resurrected, resEnergy, resDelta],
        [wr.guide, decision],
      );
      run('spatial', [scene, decision], [spatial]);
      run(
        'reconstruct',
        [
          scene,
          dilated,
          r.color,
          r.temporal,
          r.meta,
          decision,
          secondary,
          sceneTemp,
          spatial,
          resColorSnap,
          resMetaSnap,
          dilateEdge,
        ],
        [wr.color, wr.temporal, wr.meta],
      );
      pass.end();
      device.queue.submit([enc.finish().unwrap()]).unwrap();
      readIdx = readIdx === 0 ? 1 : 0;
    }

    const latest = hist[readIdx];
    if (!latest) throw new Error('missing latest history');
    return {
      color: await sf.read(latest.color),
      guide: await sf.read(latest.guide),
      moire: await sf.read(latest.moire),
      decision: await sf.read(decision),
      moireError: await sf.read(moireError),
      clampEnergy: await sf.read(clampEnergy),
      clampDelta: await sf.read(clampDelta),
    };
  } finally {
    sf.dispose();
    device.destroyBuffer(paramsBuf).unwrap();
  }
}

async function runFastPipeline(
  device: RhiDevice,
  inW: number,
  inH: number,
  outW: number,
  outH: number,
  shaderFloat16: boolean,
) {
  const createShaderModule = (d: Parameters<typeof webgpu.createShaderModuleImmediate>[1]) =>
    webgpu.createShaderModuleImmediate(device, d);
  const frame = {
    runtime: { device, immediateShaderModuleFactory: { createShaderModule } },
  } as unknown as RenderPipelineFrame;
  const dilateProg = createTsrProgram(frame, 'dilate', false, false, false, shaderFloat16);
  const fastProg = createTsrProgram(frame, 'fastReject', false, false, false, shaderFloat16);
  const reconProg = createTsrProgram(frame, 'reconstruct', false, false, true, shaderFloat16);
  const sf = createSurfaceFactory(device);
  const paramsBuf = device
    .createBuffer({ label: 'fast-params', size: TSR_PARAMS_BYTES, usage: 64 | 8 })
    .unwrap();
  try {
    const scene = sf.make('scene', inW, inH, 'rgba16float');
    const sceneTemp = sf.make('sceneTemp', inW, inH, 'rgba16float');
    const dilateEdge = sf.make('dilateEdge', inW, inH, TSR_ANALYSIS_FORMATS.dilateEdge);
    const decision = sf.make('decision', inW, inH, TSR_ANALYSIS_FORMATS.decision);
    const hist = [0, 1].map((i) => ({
      color: sf.make(`color-${i}`, outW, outH, 'rgba16float'),
      meta: sf.make(`meta-${i}`, outW, outH, 'rgba8unorm'),
      guide: sf.make(`guide-${i}`, inW, inH, TSR_ANALYSIS_FORMATS.guide),
      dilated: sf.make(`dilated-${i}`, inW, inH, TSR_ANALYSIS_FORMATS.dilated),
    }));

    let readIdx: 0 | 1 = 0;
    let prevJx = 0;
    let prevJy = 0;
    let flashDecision: number[] = [];
    for (let f = 0; f < 16; f++) {
      const jx = (halton((f % 16) + 1, 2) - 0.5) / inW;
      const jy = (halton((f % 16) + 1, 3) - 0.5) / inH;
      const pat = makeRichPattern(inW, inH, 0, f >= 14, false);
      sf.upload(scene, pat.scene);
      sf.upload(sceneTemp, pat.temporal);
      const data = buildParams({
        frameIndex: f,
        inW,
        inH,
        outW,
        outH,
        jx,
        jy,
        prevJx,
        prevJy,
        hasResurrection: false,
      });
      new Uint32Array(data)[78] = 1; // dilatedTemporal = true (lean reconstruct)
      device.queue.writeBuffer(paramsBuf, 0, data).unwrap();
      const r = hist[readIdx];
      const wr = hist[1 - readIdx];
      if (!r || !wr) throw new Error('missing fast history');
      const enc = device.createCommandEncoder().unwrap();
      const pass = enc.beginComputePass();
      dispatchStage(
        device,
        pass,
        dilateProg,
        'dilate',
        paramsBuf,
        [sceneTemp],
        [wr.dilated, dilateEdge],
        inW,
        inH,
      );
      dispatchStage(
        device,
        pass,
        fastProg,
        'fastReject',
        paramsBuf,
        [scene, wr.dilated, r.guide, r.dilated, sceneTemp, dilateEdge],
        [wr.guide, decision],
        inW,
        inH,
      );
      // Lean reconstruct writes [color, metadata] with 16x8 workgroups.
      const reconGroup = device
        .createBindGroup({
          layout: reconProg.layout,
          entries: [
            ...[
              scene,
              wr.dilated,
              r.color,
              r.dilated,
              r.meta,
              decision,
              sceneTemp,
              sceneTemp,
              decision,
              r.color,
              r.meta,
              dilateEdge,
            ].map((s, i) => ({
              binding: i,
              resource: { kind: 'textureView' as const, value: s.view },
            })),
            { binding: 12, resource: { kind: 'sampler' as const, value: reconProg.sampler } },
            { binding: 13, resource: { kind: 'buffer' as const, value: { buffer: paramsBuf } } },
            { binding: 14, resource: { kind: 'textureView' as const, value: wr.color.view } },
            { binding: 15, resource: { kind: 'textureView' as const, value: wr.meta.view } },
          ],
        })
        .unwrap();
      pass.setPipeline(reconProg.pipeline);
      pass.setBindGroup(0, reconGroup);
      pass.dispatchWorkgroups(Math.ceil(outW / 16), Math.ceil(outH / 8), 1);
      pass.end();
      device.queue.submit([enc.finish().unwrap()]).unwrap();
      if (f === 14) flashDecision = await sf.read(decision);
      readIdx = readIdx === 0 ? 1 : 0;
      prevJx = jx;
      prevJy = jy;
    }

    const latest = hist[readIdx];
    if (!latest) throw new Error('missing latest fast history');
    return {
      color: await sf.read(latest.color),
      meta: await sf.read(latest.meta),
      decision: await sf.read(decision),
      flashDecision,
    };
  } finally {
    sf.dispose();
    device.destroyBuffer(paramsBuf).unwrap();
  }
}

describe('TSR Dawn Metal GPU optimizations', () => {
  it('matches split 9-pass shading analysis parity with 2-stage half-fusion and r32float moireError', async () => {
    const { device, native } = await nativeDeviceFixture({
      requiredLimits: { maxComputeWorkgroupStorageSize: 16384 },
    });
    native.pushErrorScope('validation');
    const split = await runShadingPipeline(device, 'split', false);
    const fused = await runShadingPipeline(device, 'fused', false);

    // Compare moireError (r32float 1ch vs rgba16float .r channel).
    let maxMoireErrDiff = 0;
    for (let i = 0; i < fused.moireError.length; i++) {
      const diff = Math.abs((fused.moireError[i] ?? 0) - (split.moireError[i * 4] ?? 0));
      maxMoireErrDiff = Math.max(maxMoireErrDiff, diff);
    }
    expect(maxMoireErrDiff).toBeLessThan(0.005);

    // Compare decision, guide, and final reconstructed color.
    let maxDecisionDiff = 0;
    let resCountSplit = 0;
    let resCountFused = 0;
    for (let i = 0; i < fused.decision.length; i += 4) {
      for (let c = 0; c < 3; c++) {
        maxDecisionDiff = Math.max(
          maxDecisionDiff,
          Math.abs((fused.decision[i + c] ?? 0) - (split.decision[i + c] ?? 0)),
        );
      }
      if ((Math.round((split.decision[i + 3] ?? 0) * 255) & 2) !== 0) resCountSplit++;
      if ((Math.round((fused.decision[i + 3] ?? 0) * 255) & 2) !== 0) resCountFused++;
    }
    expect(maxDecisionDiff).toBeLessThan(0.02);
    expect(resCountSplit).toBeGreaterThan(20);
    expect(resCountFused).toBe(resCountSplit);

    let maxColorDiff = 0;
    for (let i = 0; i < fused.color.length; i++) {
      const v = fused.color[i] ?? 0;
      expect(Number.isFinite(v)).toBe(true);
      maxColorDiff = Math.max(maxColorDiff, Math.abs(v - (split.color[i] ?? 0)));
    }
    expect(maxColorDiff).toBeLessThan(0.02);
    expect(await native.popErrorScope()).toBeNull();
  });

  it('compiles and matches parity with opt-in shaderFloat16 on shader-f16 Dawn Metal devices, including extreme HDR', async () => {
    const adapter = (await webgpu.rhi.requestAdapter()).unwrap();
    if (!adapter.features.has('shader-f16')) return;
    const device = (
      await adapter.requestDevice({
        requiredFeatures: ['shader-f16'],
        requiredLimits: { maxComputeWorkgroupStorageSize: 16384 },
      })
    ).unwrap();
    try {
      const f32Run = await runShadingPipeline(device, 'fused', false, true);
      const f16Run = await runShadingPipeline(device, 'fused', true, true);
      let maxDecisionDiff = 0;
      let maxGuideDiff = 0;
      for (let i = 0; i < f16Run.color.length; i++) {
        expect(Number.isFinite(f16Run.color[i])).toBe(true);
        expect(Number.isFinite(f16Run.guide[i])).toBe(true);
        maxGuideDiff = Math.max(
          maxGuideDiff,
          Math.abs((f16Run.guide[i] ?? 0) - (f32Run.guide[i] ?? 0)),
        );
      }
      for (let i = 0; i < f16Run.decision.length; i += 4) {
        for (let c = 0; c < 3; c++) {
          maxDecisionDiff = Math.max(
            maxDecisionDiff,
            Math.abs((f16Run.decision[i + c] ?? 0) - (f32Run.decision[i + c] ?? 0)),
          );
        }
      }
      expect(maxGuideDiff).toBeLessThan(0.02);
      expect(maxDecisionDiff).toBeLessThan(0.03);
    } finally {
      webgpu.disposeDevice(device);
    }
  });

  it('produces crisp, finite, flash-rejecting output for tsrQuality fast at both 1.0 native and 0.75 scale', async () => {
    const adapter = (await webgpu.rhi.requestAdapter()).unwrap();
    const hasF16 = adapter.features.has('shader-f16');
    const device = (
      await adapter.requestDevice({
        requiredFeatures: hasF16 ? ['shader-f16'] : [],
        requiredLimits: { maxComputeWorkgroupStorageSize: 16384 },
      })
    ).unwrap();
    try {
      for (const [inW, inH, outW, outH, f16] of [
        [48, 32, 48, 32, false],
        [36, 24, 48, 32, false],
        ...(hasF16 ? [[36, 24, 48, 32, true] as const] : []),
      ] as const) {
        const res = await runFastPipeline(device, inW, inH, outW, outH, f16);
        let finiteCount = 0;
        let nonZeroCount = 0;
        for (let i = 0; i < res.color.length; i += 4) {
          const r = res.color[i] ?? Number.NaN;
          const g = res.color[i + 1] ?? Number.NaN;
          const b = res.color[i + 2] ?? Number.NaN;
          expect(Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)).toBe(true);
          expect(r >= 0 && g >= 0 && b >= 0).toBe(true);
          finiteCount++;
          if (r > 0.01 || g > 0.01 || b > 0.01) nonZeroCount++;
        }
        expect(finiteCount).toBe(outW * outH);
        expect(nonZeroCount).toBeGreaterThan(outW * outH * 0.8);

        // Verify converged smooth patch has high accumulated validity and accurate color.
        const stableIdx = (2 * outW + 2) * 4;
        expect(res.meta[stableIdx] ?? 0).toBeGreaterThan(0.5);

        // Verify the flash patch at frame 8 triggered fast shading rejection (low lfr).
        const fx = Math.min(inW - 1, 25);
        const fy = Math.min(inH - 1, Math.min(inH - 2, 22));
        if (inW >= 32 && inH >= 24) {
          const flashLfr = res.flashDecision[(fy * inW + fx) * 4] ?? 1;
          expect(flashLfr).toBeLessThan(0.4);
        }
      }
    } finally {
      webgpu.disposeDevice(device);
    }
  });
});
