// Real Dawn WebGPU GPU verification suite for v0.8.0-dev.4_opt GPU optimizations:
//   - Specialized opaque PBR (HSR zero-discard, texMask=0 vs textured, shadow PCF, customSurface)
//   - Class 2 opt-in shaderFloat16 (when Dawn adapter supports 'shader-f16')
//   - Compute unrolled bloom + folded bloom into specialized tonemap (all modes incl. ue-filmic)
//   - Shared-memory compute TAA resolve (standard vs Class 3 fastMode, renderScale < 1, f16)
//   - Atmosphere sky LUT-only + opaque AP (standard vs fast, variable sky-view steps, f16)
//   - Half-res GTAO bilinear apply & half-res SSR split bilinear composite

import { createShaderModuleImmediate, rhi as webgpuRhi } from '@forgeax/engine-rhi-webgpu';
import { describe, expect, it } from 'vitest';
import { ok } from '../errors.js';
import {
  createAtmosphereSkyKernelFeature,
  createGtaoKernelFeature,
  createRenderKernel,
  createSsrKernelFeature,
  createTaaKernelFeature,
  haltonJitterNdc,
  type KernelAssetApi,
  type KernelOwnedAssetApi,
  KernelStandardSceneRenderer,
  kernelMat4LookAt,
  kernelMat4Multiply,
  kernelMat4Perspective,
  packKernelMeshVertices,
  packKernelSkinnedMeshChannels,
  TemporalHistoryPool,
} from '../index.js';

async function createDawnDeviceHarness(requestF16 = true) {
  const adapterRes = await webgpuRhi.requestAdapter();
  if (!adapterRes.ok) throw new Error(`adapter failed: ${adapterRes.error.message}`);
  const adapter = adapterRes.value;
  const requiredFeatures: string[] = [];
  if (requestF16 && adapter.features?.has('shader-f16')) {
    requiredFeatures.push('shader-f16');
  }
  const deviceRes = await adapter.requestDevice({
    ...(requiredFeatures.length > 0 ? { requiredFeatures } : {}),
  });
  if (!deviceRes.ok) throw new Error(`device failed: ${deviceRes.error.message}`);
  const device = deviceRes.value;
  const kernelRes = await createRenderKernel({
    device,
    createShaderModuleImmediate: (d, desc) => createShaderModuleImmediate(d, desc),
  });
  if (!kernelRes.ok) throw new Error(`kernel failed: ${kernelRes.error.message}`);
  return {
    device,
    kernel: kernelRes.value,
    assets: kernelRes.value.assets as KernelAssetApi & KernelOwnedAssetApi,
    hasF16: device.features?.has('shader-f16') === true,
    dispose() {
      kernelRes.value.dispose();
    },
  };
}

function makeQuadMesh(halfW: number, halfH: number) {
  const positions = new Float32Array([
    -halfW,
    -halfH,
    0,
    halfW,
    -halfH,
    0,
    halfW,
    halfH,
    0,
    -halfW,
    halfH,
    0,
  ]);
  const normals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const uvs = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  return { vertices: packKernelMeshVertices(positions, normals, uvs), indices };
}

function makeHorizontalQuadMesh(halfW: number, halfD: number) {
  const positions = new Float32Array([
    -halfW,
    0,
    halfD,
    halfW,
    0,
    halfD,
    halfW,
    0,
    -halfD,
    -halfW,
    0,
    -halfD,
  ]);
  const normals = new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]);
  const uvs = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
  const indices = new Uint16Array([0, 1, 2, 0, 2, 3]);
  return { vertices: packKernelMeshVertices(positions, normals, uvs), indices };
}

function translationMat(x: number, y: number, z: number): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
}

function buildCamera(
  eye: readonly [number, number, number],
  target: readonly [number, number, number],
  fovDeg = 55,
  aspect = 1,
) {
  const view = new Float32Array(16);
  const proj = new Float32Array(16);
  const viewProj = new Float32Array(16);
  kernelMat4LookAt(eye, target, [0, 1, 0], view);
  kernelMat4Perspective((fovDeg * Math.PI) / 180, aspect, 0.1, 100, proj);
  kernelMat4Multiply(proj, view, viewProj);
  return { view, proj, viewProj };
}

function avgChannel(pixels: Uint8Array, channel: number): number {
  let sum = 0;
  const n = pixels.length / 4;
  for (let i = 0; i < pixels.length; i += 4) {
    sum += pixels[i + channel] ?? 0;
  }
  return n > 0 ? sum / n : 0;
}

describe('Dawn WebGPU GPU optimization suite (Class 1 / Class 2 / Class 3)', () => {
  it('renders specialized opaque PBR, customSurface, compute bloom + folded UE filmic tonemap, and Class 2 f16 cleanly', async () => {
    const h = await createDawnDeviceHarness(true);
    const size = 64;
    const renderer = KernelStandardSceneRenderer.create(h.kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
    }).unwrap();
    try {
      const quad = makeQuadMesh(1.5, 1.5);
      renderer.ensureMesh({ key: 'quad', vertices: quad.vertices, indices: quad.indices }).unwrap();
      renderer
        .ensureMaterial({
          key: 'pbrOpaque',
          baseColor: [0.9, 0.4, 0.2, 1],
          roughness: 0.4,
          metallic: 0.1,
          emissive: [1.8, 0.9, 0.4],
        })
        .unwrap();
      renderer
        .registerCustomShader('customGrass', '', {
          customSurface: {
            skinned: false,
            fsSurfaceWgsl: 'base = vec3<f32>(0.2, 0.8, 0.5); roughness = 0.35;',
            skipStandardTextureSamples: true,
            allowDiscard: false,
            allowPhysicalExt: false,
          },
        })
        .unwrap();
      renderer
        .ensureMaterial({
          key: 'customMat',
          baseColor: [1, 1, 1, 1],
          customShaderKey: 'customGrass',
        })
        .unwrap();

      const cam = buildCamera([0, 0, 4], [0, 0, 0]);
      const renderOnce = async (ticket: number, useF16: boolean, fxaa = false) => {
        renderer.setShaderFloat16(useF16);
        renderer
          .renderFrame({
            width: size,
            height: size,
            camera: {
              ...cam,
              position: [0, 0, 4],
              clearColor: [0.02, 0.02, 0.03, 1],
              tonemap: 'ue-filmic',
              exposure: 1.0,
              bloom: { enabled: true, threshold: 0.5, intensity: 0.6, radius: 0.7 },
              fxaa,
            },
            lights: [
              {
                kind: 'directional',
                direction: [-0.4, -0.8, -0.5],
                color: [1, 0.95, 0.9],
                intensity: 2.5,
                castShadow: true,
                cascadeCount: 1,
              },
            ],
            objects: [
              {
                entityId: 1,
                meshKey: 'quad',
                materialKey: 'pbrOpaque',
                worldMatrix: translationMat(-0.9, 0, 0),
              },
              {
                entityId: 2,
                meshKey: 'quad',
                materialKey: 'customMat',
                worldMatrix: translationMat(0.9, 0, 0),
              },
            ],
            readbackTicketId: ticket,
          })
          .unwrap();
        return (await renderer.readbackTicket(ticket)).unwrap();
      };

      // Folded compute bloom + specialized UE filmic tonemap (f32)
      const f32Folded = await renderOnce(7001, false, false);
      const infoFolded = renderer.inspectGraph();
      expect(infoFolded?.passes.some((p) => p.name === 'standard-bloom-extract')).toBe(true);
      expect(infoFolded?.passes.some((p) => p.name === 'standard-bloom-composite')).toBe(false);
      expect(avgChannel(f32Folded.pixels, 0)).toBeGreaterThan(25);
      expect(avgChannel(f32Folded.pixels, 1)).toBeGreaterThan(25);

      // Unfolded bloom (with FXAA) should match closely in brightness
      const f32Unfolded = await renderOnce(7002, false, true);
      const infoUnfolded = renderer.inspectGraph();
      expect(infoUnfolded?.passes.some((p) => p.name === 'standard-bloom-composite')).toBe(true);
      expect(
        Math.abs(avgChannel(f32Folded.pixels, 0) - avgChannel(f32Unfolded.pixels, 0)),
      ).toBeLessThan(8);

      // Class 2 opt-in shaderFloat16 (real f16 when supported, graceful f32 otherwise)
      const f16Folded = await renderOnce(7003, true, false);
      expect(
        Math.abs(avgChannel(f16Folded.pixels, 0) - avgChannel(f32Folded.pixels, 0)),
      ).toBeLessThan(5);
      expect(
        Math.abs(avgChannel(f16Folded.pixels, 1) - avgChannel(f32Folded.pixels, 1)),
      ).toBeLessThan(5);
    } finally {
      renderer.dispose();
      h.dispose();
    }
  });

  it('executes shared-memory compute TAA resolve with fastMode, renderScale < 1, and Class 2 f16', async () => {
    const h = await createDawnDeviceHarness(true);
    const size = 64;
    const renderer = KernelStandardSceneRenderer.create(h.kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
    }).unwrap();
    const historyPool = new TemporalHistoryPool(h.assets);
    const taa = createTaaKernelFeature(h.assets, {
      hdrFormat: 'rgba16float',
      historyPool,
      blendFactor: 0.85,
      fastMode: true,
      shaderFloat16: h.hasF16,
    }).unwrap();
    try {
      const quad = makeQuadMesh(1.4, 1.4);
      renderer.ensureMesh({ key: 'quad', vertices: quad.vertices, indices: quad.indices }).unwrap();
      renderer
        .ensureMaterial({
          key: 'lit',
          baseColor: [0.3, 0.65, 0.95, 1],
          unlit: true,
        })
        .unwrap();
      renderer.registerFeature(taa.feature);

      let lastPixels: Uint8Array | undefined;
      const jitter = new Float32Array(2);
      for (let frameIdx = 0; frameIdx < 3; frameIdx++) {
        const cam = buildCamera([0, 0, 4], [0, 0, 0]);
        haltonJitterNdc(frameIdx, Math.round(size * 0.75), Math.round(size * 0.75), jitter);
        const jitteredProj = new Float32Array(cam.proj);
        jitteredProj[8] = (jitteredProj[8] ?? 0) + (jitter[0] ?? 0);
        jitteredProj[9] = (jitteredProj[9] ?? 0) + (jitter[1] ?? 0);
        const jitteredVp = new Float32Array(16);
        kernelMat4Multiply(jitteredProj, cam.view, jitteredVp);

        const ticket = 7100 + frameIdx;
        renderer
          .renderFrame({
            width: size,
            height: size,
            renderScale: 0.75,
            camera: {
              view: cam.view,
              proj: jitteredProj,
              viewProj: jitteredVp,
              position: [0, 0, 4],
              clearColor: [0.05, 0.05, 0.08, 1],
              tonemap: 'none',
              exposure: 1.0,
            },
            lights: [],
            objects: [
              {
                entityId: 1,
                meshKey: 'quad',
                materialKey: 'lit',
                worldMatrix: translationMat(0, 0, 0),
              },
            ],
            readbackTicketId: ticket,
          })
          .unwrap();
        historyPool.advanceFrame();
        lastPixels = (await renderer.readbackTicket(ticket)).unwrap().pixels;
      }

      // Center pixel must match bright blue quad after 3-frame compute TAA convergence at 0.75 renderScale!
      const c = ((size >> 1) * size + (size >> 1)) * 4;
      expect(lastPixels?.[c + 2] ?? 0).toBeGreaterThan(180);
      expect(lastPixels?.[c] ?? 0).toBeGreaterThan(50);
    } finally {
      taa.dispose();
      historyPool.dispose();
      renderer.dispose();
      h.dispose();
    }
  });

  it('renders Atmosphere LUT-only sky with fast AP, variable sky-view steps, position quantization, and f16', async () => {
    const h = await createDawnDeviceHarness(true);
    const size = 64;
    const renderer = KernelStandardSceneRenderer.create(h.kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
    }).unwrap();
    const atmo = createAtmosphereSkyKernelFeature(h.assets, {
      hdrFormat: 'rgba16float',
      sunDirection: [0.3, 0.65, -0.7],
      sunColor: [1, 0.96, 0.9],
      sunIntensity: 12,
      aerialPerspectiveQuality: 'fast',
      skyViewVariableSteps: true,
      skyViewPositionQuantizationM: 2,
      shaderFloat16: h.hasF16,
    }).unwrap();
    try {
      const floor = makeHorizontalQuadMesh(6, 6);
      renderer
        .ensureMesh({ key: 'floor', vertices: floor.vertices, indices: floor.indices })
        .unwrap();
      renderer
        .ensureMaterial({ key: 'ground', baseColor: [0.3, 0.25, 0.2, 1], roughness: 0.8 })
        .unwrap();
      renderer.registerFeature(atmo.feature);

      const cam = buildCamera([0, 1.5, 4], [0, 2.2, -5]);
      renderer
        .renderFrame({
          width: size,
          height: size,
          camera: {
            ...cam,
            position: [0, 1.5, 4],
            clearColor: [0, 0, 0, 1],
            tonemap: 'aces',
            exposure: 1.0,
          },
          lights: [
            {
              kind: 'directional',
              direction: [-0.3, -0.65, 0.7],
              color: [1, 0.95, 0.9],
              intensity: 2.0,
            },
          ],
          objects: [
            {
              entityId: 1,
              meshKey: 'floor',
              materialKey: 'ground',
              worldMatrix: translationMat(0, 0, 0),
            },
          ],
          readbackTicketId: 7201,
        })
        .unwrap();
      const img = (await renderer.readbackTicket(7201)).unwrap();
      // Top sky row should be clearly blue-tinted and non-black
      const topBlue = avgChannel(img.pixels.subarray(0, size * 4 * 8), 2);
      const topRed = avgChannel(img.pixels.subarray(0, size * 4 * 8), 0);
      expect(topBlue).toBeGreaterThan(40);
      expect(topBlue).toBeGreaterThan(topRed);
    } finally {
      atmo.dispose();
      renderer.dispose();
      h.dispose();
    }
  });

  it('runs half-res GTAO bilinear apply and half-res SSR split composite cleanly on Dawn', async () => {
    const h = await createDawnDeviceHarness(false);
    const size = 64;
    const renderer = KernelStandardSceneRenderer.create(h.kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
    }).unwrap();
    const gtao = createGtaoKernelFeature(h.assets, {
      hdrFormat: 'rgba16float',
      scale: 0.5,
      radius: 0.8,
      intensity: 1.2,
    }).unwrap();
    const ssr = createSsrKernelFeature(h.assets, {
      hdrFormat: 'rgba16float',
      scale: 0.5,
      maxDistance: 15,
      maxRoughness: 0.4,
      thickness: 0.15,
      intensity: 1.0,
    }).unwrap();
    try {
      const floor = makeHorizontalQuadMesh(4, 4);
      const beacon = makeQuadMesh(1.5, 1.0);
      renderer
        .ensureMesh({ key: 'floor', vertices: floor.vertices, indices: floor.indices })
        .unwrap();
      renderer
        .ensureMesh({ key: 'beacon', vertices: beacon.vertices, indices: beacon.indices })
        .unwrap();
      renderer
        .ensureMaterial({
          key: 'glossy',
          baseColor: [0.08, 0.08, 0.08, 1],
          roughness: 0.05,
          metallic: 0.0,
          unlit: true,
        })
        .unwrap();
      renderer
        .ensureMaterial({
          key: 'redBeacon',
          baseColor: [1.0, 0.05, 0.05, 1],
          unlit: true,
        })
        .unwrap();
      renderer.registerFeature(ssr.feature);
      renderer.registerFeature(gtao.feature);

      const cam = buildCamera([0, 1.2, 4.5], [0, 0.3, 0], 50);
      renderer
        .renderFrame({
          width: size,
          height: size,
          mrtGBuffer: true,
          camera: {
            ...cam,
            position: [0, 1.2, 4.5],
            clearColor: [0, 0, 0, 1],
            tonemap: 'none',
            exposure: 1.0,
          },
          lights: [],
          objects: [
            {
              entityId: 1,
              meshKey: 'floor',
              materialKey: 'glossy',
              worldMatrix: translationMat(0, 0, 0),
            },
            {
              entityId: 2,
              meshKey: 'beacon',
              materialKey: 'redBeacon',
              worldMatrix: translationMat(0, 1.0, -1.5),
            },
          ],
          readbackTicketId: 7301,
        })
        .unwrap();
      const img = (await renderer.readbackTicket(7301)).unwrap();
      const info = renderer.inspectGraph();
      expect(info?.passes.some((p) => p.name === 'kernel.ssr.composite')).toBe(true);
      // Lower floor reflects red beacon even at half-res SSR!
      let redSum = 0;
      for (let y = 42; y < 56; y++) {
        for (let x = 20; x < 44; x++) {
          redSum += img.pixels[(y * size + x) * 4] ?? 0;
        }
      }
      expect(redSum).toBeGreaterThan(1000);
    } finally {
      gtao.dispose();
      ssr.dispose();
      renderer.dispose();
      h.dispose();
    }
  });

  it('supports renderScale in [0.25, 0.5) with MRT GBuffer + GTAO + compute TAA without attachment mismatch', async () => {
    const h = await createDawnDeviceHarness(false);
    const size = 64;
    const renderer = KernelStandardSceneRenderer.create(h.kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
    }).unwrap();
    const historyPool = new TemporalHistoryPool(h.assets);
    const gtao = createGtaoKernelFeature(h.assets, {
      hdrFormat: 'rgba16float',
      scale: 0.5,
      radius: 0.8,
      intensity: 1.0,
    }).unwrap();
    const taa = createTaaKernelFeature(h.assets, {
      hdrFormat: 'rgba16float',
      historyPool,
      blendFactor: 0.8,
      fastMode: true,
    }).unwrap();
    try {
      const quad = makeQuadMesh(1.5, 1.5);
      renderer.ensureMesh({ key: 'quad', vertices: quad.vertices, indices: quad.indices }).unwrap();
      renderer
        .ensureMaterial({
          key: 'lit',
          baseColor: [0.4, 0.85, 0.5, 1],
          roughness: 0.4,
          metallic: 0.0,
        })
        .unwrap();
      renderer.registerFeature(gtao.feature);
      renderer.registerFeature(taa.feature);

      const cam = buildCamera([0, 0, 4], [0, 0, 0]);
      let pixels: Uint8Array | undefined;
      for (let i = 0; i < 2; i++) {
        const ticket = 7400 + i;
        renderer
          .renderFrame({
            width: size,
            height: size,
            renderScale: 0.35,
            mrtGBuffer: true,
            camera: {
              ...cam,
              position: [0, 0, 4],
              clearColor: [0.02, 0.02, 0.03, 1],
              tonemap: 'none',
              exposure: 1.0,
            },
            lights: [
              {
                kind: 'directional',
                direction: [0, -0.5, -1],
                color: [1, 1, 1],
                intensity: 2.0,
              },
            ],
            objects: [
              {
                entityId: 1,
                meshKey: 'quad',
                materialKey: 'lit',
                worldMatrix: translationMat(0, 0, 0),
              },
            ],
            readbackTicketId: ticket,
          })
          .unwrap();
        historyPool.advanceFrame();
        pixels = (await renderer.readbackTicket(ticket)).unwrap().pixels;
      }
      const c = ((size >> 1) * size + (size >> 1)) * 4;
      expect(pixels?.[c + 1] ?? 0).toBeGreaterThan(80);
    } finally {
      taa.dispose();
      gtao.dispose();
      historyPool.dispose();
      renderer.dispose();
      h.dispose();
    }
  });

  it('casts opaque vertex-only skinned shadows and masked skinned shadows accurately on Dawn', async () => {
    const h = await createDawnDeviceHarness(false);
    const size = 64;
    const renderer = KernelStandardSceneRenderer.create(h.kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
    }).unwrap();
    try {
      const floor = makeHorizontalQuadMesh(4, 4);
      renderer
        .ensureMesh({ key: 'floor', vertices: floor.vertices, indices: floor.indices })
        .unwrap();
      const casterPos = new Float32Array([-0.8, 0, 0.8, 0.8, 0, 0.8, 0.8, 0, -0.8, -0.8, 0, -0.8]);
      const casterN = new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]);
      const casterUv = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
      const casterJoints = new Uint16Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
      const casterWeights = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
      const casterIdx = new Uint16Array([0, 1, 2, 0, 2, 3]);
      renderer
        .ensureMesh({
          key: 'skinnedCaster',
          skinned: true,
          vertices: packKernelSkinnedMeshChannels(
            casterPos,
            casterN,
            casterUv,
            undefined,
            casterJoints,
            casterWeights,
          ).vertices,
          indices: casterIdx,
        })
        .unwrap();
      // World-space bone matrix places the skinned caster at (1.0, 1.5, 0.0) so angled light (-0.67, -1, 0)
      // casts its shadow right onto the floor center (0, 0, 0) while keeping the floor unobstructed from camera!
      renderer.setSkinPalette(
        'skin0',
        new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1.0, 1.5, 0, 1]),
      );
      // 2x2 texture with alpha = 0 so masked skinned shadow discards all fragments
      const alphaTex = new Uint8Array([
        255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 0,
      ]);
      renderer.ensureTexture({ key: 'cutoutZero', width: 2, height: 2, data: alphaTex }).unwrap();
      renderer
        .ensureMaterial({ key: 'floorMat', baseColor: [0.9, 0.9, 0.9, 1], roughness: 0.9 })
        .unwrap();
      renderer
        .ensureMaterial({
          key: 'opaqueSkinMat',
          baseColor: [0.5, 0.5, 0.5, 1],
          skinned: true,
        })
        .unwrap();
      renderer
        .ensureMaterial({
          key: 'maskedSkinMat',
          baseColor: [0.5, 0.5, 0.5, 1],
          baseColorTextureKey: 'cutoutZero',
          alphaMode: 'mask',
          alphaCutoff: 0.5,
          skinned: true,
        })
        .unwrap();

      const cam = buildCamera([0, 3.5, 3.5], [0, 0, 0], 55);
      const renderShadowScene = async (ticket: number, casterMat: string) => {
        renderer
          .renderFrame({
            width: size,
            height: size,
            camera: {
              ...cam,
              position: [0, 3.5, 3.5],
              clearColor: [0, 0, 0, 1],
              tonemap: 'none',
              exposure: 1.0,
            },
            lights: [
              {
                kind: 'directional',
                direction: [-0.67, -1, 0],
                color: [1, 1, 1],
                intensity: 2.0,
                castShadow: true,
                cascadeCount: 1,
                shadowBounds: 4,
              },
            ],
            objects: [
              {
                entityId: 1,
                meshKey: 'floor',
                materialKey: 'floorMat',
                worldMatrix: translationMat(0, 0, 0),
                castShadow: false,
                receiveShadow: true,
              },
              {
                entityId: 2,
                meshKey: 'skinnedCaster',
                materialKey: casterMat,
                skinKey: 'skin0',
                worldMatrix: translationMat(1.0, 1.5, 0),
                castShadow: true,
                receiveShadow: false,
              },
            ],
            readbackTicketId: ticket,
          })
          .unwrap();
        return (await renderer.readbackTicket(ticket)).unwrap().pixels;
      };

      const opaqueShadowPx = await renderShadowScene(7501, 'opaqueSkinMat');
      const maskedCutoutPx = await renderShadowScene(7502, 'maskedSkinMat');
      // Sample floor center (0, 0, 0) where opaque vertex-only skinned caster blocks light,
      // while 0-alpha masked skinned caster discards in skinnedShadowMasked and leaves the floor lit!
      const c = ((size >> 1) * size + (size >> 1)) * 4;
      expect(maskedCutoutPx[c] ?? 0).toBeGreaterThan((opaqueShadowPx[c] ?? 0) + 40);
    } finally {
      renderer.dispose();
      h.dispose();
    }
  });

  it('matches folded compute bloom + specialized tonemap within tight pixel parity against unfolded bloom and activates lazy LightFunction mid-session', async () => {
    const h = await createDawnDeviceHarness(false);
    const size = 64;
    const renderer = KernelStandardSceneRenderer.create(h.kernel, {
      headless: true,
      outputFormat: 'rgba8unorm',
    }).unwrap();
    try {
      const quad = makeQuadMesh(1.6, 1.6);
      renderer.ensureMesh({ key: 'quad', vertices: quad.vertices, indices: quad.indices }).unwrap();
      renderer
        .ensureMaterial({
          key: 'emissiveMat',
          baseColor: [0.85, 0.55, 0.35, 1],
          roughness: 0.4,
          emissive: [1.2, 0.8, 0.4],
        })
        .unwrap();
      const cam = buildCamera([0, 0, 4], [0, 0, 0]);
      const baseFrame = {
        width: size,
        height: size,
        camera: {
          ...cam,
          position: [0, 0, 4] as const,
          clearColor: [0.02, 0.02, 0.03, 1] as const,
          tonemap: 'ue-filmic' as const,
          exposure: 1.0,
          bloom: { enabled: true, threshold: 0.5, intensity: 0.65, radius: 0.7 },
        },
        lights: [
          {
            kind: 'directional' as const,
            direction: [0, -0.3, -1] as const,
            color: [1, 1, 1] as const,
            intensity: 2.0,
          },
        ],
        objects: [
          {
            entityId: 1,
            meshKey: 'quad',
            materialKey: 'emissiveMat',
            worldMatrix: translationMat(0, 0, 0),
          },
        ],
      };

      // 1. Folded bloom (no post-LDR feature)
      renderer.renderFrame({ ...baseFrame, readbackTicketId: 7601 }).unwrap();
      const folded = (await renderer.readbackTicket(7601)).unwrap().pixels;
      expect(
        renderer.inspectGraph()?.passes.some((p) => p.name === 'standard-bloom-composite'),
      ).toBe(false);

      // 2. Unfolded bloom (attach a no-op post feature to force standard-bloom-composite without FXAA blur)
      renderer.registerFeature({
        name: 'test.noop-post',
        stage: 'post',
        enabled: true,
        install() {
          return ok(undefined);
        },
      });
      renderer.renderFrame({ ...baseFrame, readbackTicketId: 7602 }).unwrap();
      const unfolded = (await renderer.readbackTicket(7602)).unwrap().pixels;
      expect(
        renderer.inspectGraph()?.passes.some((p) => p.name === 'standard-bloom-composite'),
      ).toBe(true);
      let maxDelta = 0;
      for (let i = 0; i < folded.length; i += 4) {
        for (let ch = 0; ch < 3; ch++) {
          const d = Math.abs((folded[i + ch] ?? 0) - (unfolded[i + ch] ?? 0));
          if (d > maxDelta) maxDelta = d;
        }
      }
      expect(maxDelta).toBeLessThanOrEqual(2);

      // 3. Lazy LightFunction injection mid-session after prior frames rendered with default fallback
      const lfApi = h.kernel.lightFunction;
      if (lfApi !== undefined) {
        lfApi.setProjectionSource(
          'fn kernel_light_modulation(light_index: u32, light: SceneLightGpu, world_pos: vec3<f32>) -> vec3<f32> { return vec3<f32>(0.0, 0.0, 0.0); }',
        );
        // Activate modifiers (non-undefined triggers lazy shader recompilation & PSO eviction)
        lfApi.setModifiers({
          cookieAtlas: undefined,
          cookieSampler: undefined,
          iesAtlas: undefined,
          iesSampler: undefined,
          rectTextureAtlas: undefined,
          rectTextureSampler: undefined,
          metadataBuffer: undefined,
        });
        renderer
          .renderFrame({
            ...baseFrame,
            camera: { ...baseFrame.camera, bloom: { enabled: false } },
            objects: [
              {
                entityId: 1,
                meshKey: 'quad',
                materialKey: 'emissiveMat',
                worldMatrix: translationMat(0, 0, 0),
              },
            ],
            readbackTicketId: 7603,
          })
          .unwrap();
        const dimmed = (await renderer.readbackTicket(7603)).unwrap().pixels;
        // Direct light zeroed out by injected kernel_light_modulation -> noticeably darker than unfolded
        expect(avgChannel(dimmed, 0)).toBeLessThan(avgChannel(unfolded, 0) - 5);
        lfApi.setModifiers(undefined);
      }
    } finally {
      renderer.dispose();
      h.dispose();
    }
  });
});
