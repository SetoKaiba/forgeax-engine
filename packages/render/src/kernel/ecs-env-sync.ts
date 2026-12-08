// Automatic ECS `Skylight.equirect` (PMREM IBL cubemap) and `SkyboxBackground` (cubemap skybox
// KernelRenderFeature) synchronization onto `KernelRenderHost`.

import { Time, type World } from '@forgeax/engine-ecs';
import {
  type BindingSetId,
  type EnvironmentCubemapTint,
  halfToFloat32,
  type KernelAssetApi,
  type KernelError,
  type KernelOwnedAssetApi,
  type KernelRenderFeature,
  type KernelStandardPipelineFrame,
  kernelMat4Invert,
  ok,
  prefilterEnvironmentCubemapRgb32f,
  type Result,
  type SamplerId,
  type ShaderProgramId,
  TEXTURE_FORMAT_RGBA16_FLOAT,
  type TextureId,
} from '@forgeax/engine-render-kernel';
import type { AssetHandle, EquirectAsset } from '@forgeax/engine-types';
import { SkyboxBackground } from '../components/skybox-background';
import { Skylight } from '../components/skylight';
import {
  atmosphereMediumKey,
  atmosphereQuantizedKey,
  atmosphereSunLuminance,
  type ExtractedAtmosphereState,
  evaluateAtmosphereSkyCubemapRgb32f,
  extractAtmosphereState,
} from '../environment/atmosphere-cpu';
import {
  ATMO_IBL_FACE_SIZE,
  ATMO_IBL_MIP_COUNT,
  EcsAtmosphereIblGpu,
  FEATURE_ATMOSPHERE_IBL,
} from './ecs-atmosphere-ibl-gpu';

interface AssetSnapshotLike {
  read<T>(handle: number): { readonly ok: true; readonly value: T } | { readonly ok: false };
  dispose(): void;
}

interface AssetRegistryLike {
  revision(
    handle: AssetHandle,
  ): { readonly ok: true; readonly value: number } | { readonly ok: false };
  snapshot(
    handle: AssetHandle,
  ): { readonly ok: true; readonly value: AssetSnapshotLike } | { readonly ok: false };
}

interface CachedEnvCube {
  readonly revision: number;
  readonly tintKey: string;
  readonly textureId: TextureId;
  readonly mipCount: number;
  readonly faceSize: number;
}

interface CachedAtmoEnvCube {
  readonly key: string;
  readonly mediumKey: string;
  readonly towardSun: readonly [number, number, number];
  readonly skyLight: readonly [number, number, number];
  readonly capturedAtSeconds: number | undefined;
  readonly textureId: TextureId;
  readonly mipCount: number;
  readonly faceSize: number;
}

const SKY_CAPTURE_COLOR_REL_TOLERANCE = 0.02;

function readWorldElapsedSeconds(world: World, provided?: number): number | undefined {
  try {
    if (world.hasResource(Time)) {
      const elapsed = world.getResource(Time).elapsed;
      if (typeof elapsed === 'number' && Number.isFinite(elapsed)) return elapsed;
    }
  } catch {
    // Fall through to caller-supplied elapsedSeconds.
  }
  return typeof provided === 'number' && Number.isFinite(provided) ? provided : undefined;
}

function sunDirectionCos(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
): number {
  const al = Math.hypot(a[0], a[1], a[2]);
  const bl = Math.hypot(b[0], b[1], b[2]);
  if (al <= 1e-6 || bl <= 1e-6) return -1;
  return (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (al * bl);
}

function sameEffectiveSkyLight(
  previous: readonly [number, number, number],
  next: readonly [number, number, number],
): boolean {
  let prevMax = 0;
  let nextMax = 0;
  let maxDiff = 0;
  for (let i = 0; i < 3; i++) {
    const p = previous[i] ?? 0;
    const n = next[i] ?? 0;
    prevMax = Math.max(prevMax, Math.abs(p));
    nextMax = Math.max(nextMax, Math.abs(n));
    maxDiff = Math.max(maxDiff, Math.abs(n - p));
  }
  const scale = Math.max(prevMax, nextMax);
  if (scale <= 1e-6) return maxDiff <= 1e-6;
  return maxDiff / scale < SKY_CAPTURE_COLOR_REL_TOLERANCE;
}

function canDeferAtmosphereSkyCapture(
  existing: CachedAtmoEnvCube,
  mediumKey: string,
  atmo: ExtractedAtmosphereState,
  skyLight: readonly [number, number, number],
  elapsedSeconds: number | undefined,
): boolean {
  const minAngleDeg = atmo.params.skyCaptureMinAngleDeg ?? 0;
  const maxDeferSeconds = atmo.params.skyCaptureMaxDeferSeconds ?? 0;
  if (
    !Number.isFinite(minAngleDeg) ||
    !Number.isFinite(maxDeferSeconds) ||
    minAngleDeg <= 0 ||
    maxDeferSeconds <= 0
  ) {
    return false;
  }
  if (
    elapsedSeconds === undefined ||
    existing.capturedAtSeconds === undefined ||
    elapsedSeconds < existing.capturedAtSeconds ||
    elapsedSeconds - existing.capturedAtSeconds >= maxDeferSeconds
  ) {
    return false;
  }
  if (existing.mediumKey !== mediumKey) return false;
  const minSunCos = Math.cos((Math.min(minAngleDeg, 180) * Math.PI) / 180);
  if (sunDirectionCos(existing.towardSun, atmo.towardSun) < minSunCos) return false;
  return sameEffectiveSkyLight(existing.skyLight, skyLight);
}

function buildSkylightTint(
  color: readonly [number, number, number],
  groundColor: readonly [number, number, number] | undefined,
): { readonly tint: EnvironmentCubemapTint | undefined; readonly key: string } {
  const cr = color[0];
  const cg = color[1];
  const cb = color[2];
  const hasGround =
    groundColor !== undefined && (groundColor[0] > 0 || groundColor[1] > 0 || groundColor[2] > 0);
  const isNeutral = !hasGround && cr === 1 && cg === 1 && cb === 1;
  if (isNeutral) return { tint: undefined, key: '1,1,1|' };
  const q = (v: number) => Math.round(v * 100);
  const diffuseBottom: readonly [number, number, number] = hasGround
    ? [groundColor[0], groundColor[1], groundColor[2]]
    : [cr, cg, cb];
  return {
    tint: {
      specular: [cr, cg, cb],
      diffuseTop: [cr, cg, cb],
      diffuseBottom,
    },
    key: `${q(cr)},${q(cg)},${q(cb)}|${hasGround ? `${q(diffuseBottom[0])},${q(diffuseBottom[1])},${q(diffuseBottom[2])}` : ''}`,
  };
}

export interface EcsEnvFrameBinding {
  readonly envCubeTextureId?: TextureId | undefined;
  readonly envCubeIntensity?: number | undefined;
  readonly envCubeMipCount?: number | undefined;
  readonly envCubePrefiltered?: boolean | undefined;
}

export interface EcsEnvFeatureHostAdapter {
  installKernelFeature(
    feature: KernelRenderFeature<KernelStandardPipelineFrame>,
  ): Result<void, KernelError>;
  setFeatureEnabled(name: string, enabled: boolean): boolean;
}

const FEATURE_CUBEMAP_SKYBOX = 'kernel.cubemap-skybox';
const GPU_TEX_USAGE_SAMPLE_COPY_DST = 0x04 | 0x02;

function getWorldAssetRegistry(world: World): AssetRegistryLike | undefined {
  const candidate = (world as { readonly assets?: unknown }).assets;
  if (candidate === null || candidate === undefined || typeof candidate !== 'object') {
    return undefined;
  }
  const reg = candidate as Partial<AssetRegistryLike>;
  if (typeof reg.revision !== 'function' || typeof reg.snapshot !== 'function') {
    return undefined;
  }
  return reg as AssetRegistryLike;
}

function readEquirectAsset(
  registry: AssetRegistryLike,
  handle: AssetHandle,
): EquirectAsset | undefined {
  const snap = registry.snapshot(handle);
  if (!snap.ok) return undefined;
  try {
    const readRes = snap.value.read<EquirectAsset>(Number(handle));
    return readRes.ok && readRes.value.kind === 'equirect' ? readRes.value : undefined;
  } finally {
    snap.value.dispose();
  }
}

let srgbToLinearLut: Float32Array | undefined;

function getSrgbToLinearLut(): Float32Array {
  if (srgbToLinearLut !== undefined) return srgbToLinearLut;
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    lut[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  }
  srgbToLinearLut = lut;
  return lut;
}

function writeFaceDir(face: number, u: number, v: number, out: Float64Array): void {
  if (face === 0) {
    out[0] = 1;
    out[1] = -v;
    out[2] = -u;
  } else if (face === 1) {
    out[0] = -1;
    out[1] = -v;
    out[2] = u;
  } else if (face === 2) {
    out[0] = u;
    out[1] = 1;
    out[2] = v;
  } else if (face === 3) {
    out[0] = u;
    out[1] = -1;
    out[2] = -v;
  } else if (face === 4) {
    out[0] = u;
    out[1] = -v;
    out[2] = 1;
  } else {
    out[0] = -u;
    out[1] = -v;
    out[2] = -1;
  }
}

function decodeEquirectPixelsRgb32f(asset: EquirectAsset): Float32Array | undefined {
  const texels = asset.width * asset.height;
  if (texels <= 0 || asset.data.byteLength === 0) return undefined;
  const bytes = asset.data;
  const out = new Float32Array(texels * 3);
  if (asset.format === 'rgba16float') {
    const view = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >>> 1);
    const count = Math.min(texels, view.length >>> 2);
    for (let i = 0; i < count; i++) {
      out[i * 3] = halfToFloat32(view[i * 4] as number);
      out[i * 3 + 1] = halfToFloat32(view[i * 4 + 1] as number);
      out[i * 3 + 2] = halfToFloat32(view[i * 4 + 2] as number);
    }
    return out;
  }
  if (asset.format === 'rgba32float') {
    const view = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >>> 2);
    const count = Math.min(texels, view.length >>> 2);
    for (let i = 0; i < count; i++) {
      out[i * 3] = view[i * 4] as number;
      out[i * 3 + 1] = view[i * 4 + 1] as number;
      out[i * 3 + 2] = view[i * 4 + 2] as number;
    }
    return out;
  }
  const srgb = asset.colorSpace === 'srgb' || asset.format.endsWith('-srgb');
  const lut = srgb ? getSrgbToLinearLut() : undefined;
  const inv255 = 1 / 255;
  const count = Math.min(texels, bytes.byteLength >>> 2);
  for (let i = 0; i < count; i++) {
    const r8 = (bytes[i * 4] ?? 0) & 0xff;
    const g8 = (bytes[i * 4 + 1] ?? 0) & 0xff;
    const b8 = (bytes[i * 4 + 2] ?? 0) & 0xff;
    out[i * 3] = lut !== undefined ? (lut[r8] as number) : r8 * inv255;
    out[i * 3 + 1] = lut !== undefined ? (lut[g8] as number) : g8 * inv255;
    out[i * 3 + 2] = lut !== undefined ? (lut[b8] as number) : b8 * inv255;
  }
  return out;
}

function projectEquirectToCubemapRgb32f(
  srcRgb: Float32Array,
  srcW: number,
  srcH: number,
  faceSize: number,
): Float32Array {
  const out = new Float32Array(6 * faceSize * faceSize * 3);
  const invSize = 2 / faceSize;
  const inv2Pi = 1 / (Math.PI * 2);
  const invPi = 1 / Math.PI;
  const maxX = srcW - 1;
  const maxY = srcH - 1;
  const dir = new Float64Array(3);
  for (let face = 0; face < 6; face++) {
    const faceBase = face * faceSize * faceSize * 3;
    for (let y = 0; y < faceSize; y++) {
      const v = (y + 0.5) * invSize - 1;
      const rowBase = faceBase + y * faceSize * 3;
      for (let x = 0; x < faceSize; x++) {
        const u = (x + 0.5) * invSize - 1;
        writeFaceDir(face, u, v, dir);
        const dx = dir[0] as number;
        const dy = dir[1] as number;
        const dz = dir[2] as number;
        const invLen = 1 / Math.sqrt(dx * dx + dy * dy + dz * dz);
        const eu = Math.atan2(dz * invLen, dx * invLen) * inv2Pi + 0.5;
        const ny = Math.max(-1, Math.min(1, dy * invLen));
        const ev = Math.acos(ny) * invPi;
        const sx = Math.max(0, Math.min(maxX, (eu * srcW) | 0));
        const sy = Math.max(0, Math.min(maxY, (ev * srcH) | 0));
        const sIdx = (sy * srcW + sx) * 3;
        const dIdx = rowBase + x * 3;
        out[dIdx] = srcRgb[sIdx] as number;
        out[dIdx + 1] = srcRgb[sIdx + 1] as number;
        out[dIdx + 2] = srcRgb[sIdx + 2] as number;
      }
    }
  }
  return out;
}

function buildCubemapSkyboxWgsl(msaaDepth: boolean): string {
  const depthType = msaaDepth ? 'texture_depth_multisampled_2d' : 'texture_depth_2d';
  const depthDims = msaaDepth
    ? 'vec2<i32>(textureDimensions(t_depth))'
    : 'vec2<i32>(textureDimensions(t_depth, 0))';
  return /* wgsl */ `
struct SkyCubeUniforms {
  inv_vp: mat4x4<f32>,
  cam_pos_int: vec4<f32>,
  rotation: vec4<f32>,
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

@group(0) @binding(0) var<uniform> u_sky: SkyCubeUniforms;
@group(0) @binding(1) var t_color: texture_2d<f32>;
@group(0) @binding(2) var t_depth: ${depthType};
@group(0) @binding(3) var t_cube: texture_cube<f32>;
@group(0) @binding(4) var s_cube: sampler;

fn inverse_rotate_env(v: vec3<f32>, q: vec4<f32>) -> vec3<f32> {
  let qinv = vec3<f32>(-q.x, -q.y, -q.z);
  let t = 2.0 * cross(qinv, v);
  return v + q.w * t + cross(qinv, t);
}

@fragment
fn skybox_fs(in: VsOut) -> @location(0) vec4<f32> {
  let c_dims = vec2<i32>(textureDimensions(t_color, 0));
  let cp = clamp(vec2<i32>(in.uv * vec2<f32>(c_dims)), vec2<i32>(0), c_dims - vec2<i32>(1));
  let scene_col = textureLoad(t_color, cp, 0);

  let d_dims = ${depthDims};
  let dp = clamp(vec2<i32>(in.uv * vec2<f32>(d_dims)), vec2<i32>(0), d_dims - vec2<i32>(1));
  let depth = textureLoad(t_depth, dp, 0);
  if (depth < 0.9999) {
    return scene_col;
  }

  let ndc = vec4<f32>(in.uv.x * 2.0 - 1.0, (1.0 - in.uv.y) * 2.0 - 1.0, 1.0, 1.0);
  let wp_h = u_sky.inv_vp * ndc;
  let wp = wp_h.xyz / max(abs(wp_h.w), 1e-5);
  let rd = normalize(wp - u_sky.cam_pos_int.xyz);
  let sample_dir = inverse_rotate_env(rd, u_sky.rotation);
  let sky = textureSampleLevel(t_cube, s_cube, sample_dir, 0.0).rgb * u_sky.cam_pos_int.w;
  return vec4<f32>(max(sky, vec3<f32>(0.0)), 1.0);
}
`;
}

/**
 * Synchronizes ECS `Skylight.equirect` (GGX PMREM + cosine irradiance cubemap IBL) and
 * `SkyboxBackground.equirect` (cubemap skybox pass) onto `KernelRenderHost`.
 */
export class EcsEnvSync {
  private readonly cubes = new Map<number, CachedEnvCube>();
  private atmoCube: CachedAtmoEnvCube | undefined;
  private atmoIblGpu: EcsAtmosphereIblGpu | undefined;
  private atmoIblFeatureEnabled = false;
  private atmoIblGpuUnavailable = false;
  private readonly hdrFormat: GPUTextureFormat;
  private skyboxFeatureInstalled = false;
  private skyboxFeatureEnabled = false;
  private skyboxSamplerId: SamplerId | undefined;
  private activeSkyboxCubeId: TextureId | undefined;
  private readonly activeSkyboxRotation = new Float32Array([0, 0, 0, 1]);
  private readonly uboF32 = new Float32Array(24);
  private readonly uboBytes: Uint8Array;
  private readonly invVpScratch = new Float32Array(16);

  constructor(hdrFormat: GPUTextureFormat) {
    this.hdrFormat = hdrFormat;
    this.uboBytes = new Uint8Array(this.uboF32.buffer);
  }

  sync(
    world: World,
    assets: KernelAssetApi & KernelOwnedAssetApi,
    host: EcsEnvFeatureHostAdapter,
    atmosphere?: ExtractedAtmosphereState | undefined,
    elapsedSeconds?: number | undefined,
  ): EcsEnvFrameBinding {
    const registry = getWorldAssetRegistry(world);
    const skylightEnv = this.syncSkylightEnv(
      world,
      registry,
      assets,
      host,
      atmosphere,
      readWorldElapsedSeconds(world, elapsedSeconds),
    );
    this.syncSkyboxBackground(world, registry, assets, host);
    return skylightEnv;
  }

  private setAtmosphereIblEnabled(host: EcsEnvFeatureHostAdapter, enabled: boolean): void {
    if (this.atmoIblGpu === undefined || this.atmoIblFeatureEnabled === enabled) return;
    host.setFeatureEnabled(FEATURE_ATMOSPHERE_IBL, enabled);
    this.atmoIblFeatureEnabled = enabled;
  }

  private syncSkylightEnv(
    world: World,
    registry: AssetRegistryLike | undefined,
    assets: KernelAssetApi & KernelOwnedAssetApi,
    host: EcsEnvFeatureHostAdapter,
    providedAtmosphere?: ExtractedAtmosphereState | undefined,
    elapsedSeconds?: number | undefined,
  ): EcsEnvFrameBinding {
    let foundSkylight = false;
    let handleVal = 0;
    let intensity = 1;
    let skyColor: [number, number, number] = [1, 1, 1];
    let groundColor: [number, number, number] | undefined;
    const q = world.query({ read: [Skylight] });
    if (q.ok) {
      q.value.forEach((row) => {
        if (foundSkylight) return;
        const sky = row.get(Skylight);
        foundSkylight = true;
        handleVal = Number(sky.equirect);
        intensity = Number.isFinite(sky.intensity) ? Math.max(0, sky.intensity) : 1;
        skyColor = [
          Number.isFinite(sky.color[0]) ? Math.max(0, sky.color[0] as number) : 1,
          Number.isFinite(sky.color[1]) ? Math.max(0, sky.color[1] as number) : 1,
          Number.isFinite(sky.color[2]) ? Math.max(0, sky.color[2] as number) : 1,
        ];
        const gc = sky.groundColor;
        if (gc !== undefined && ((gc[0] ?? 0) > 0 || (gc[1] ?? 0) > 0 || (gc[2] ?? 0) > 0)) {
          groundColor = [Math.max(0, gc[0] ?? 0), Math.max(0, gc[1] ?? 0), Math.max(0, gc[2] ?? 0)];
        }
      });
    }
    if (!foundSkylight) {
      this.setAtmosphereIblEnabled(host, false);
      return {};
    }
    const { tint, key: tintKey } = buildSkylightTint(skyColor, groundColor);
    if (handleVal > 0 && registry !== undefined) {
      const cube = this.ensureEquirectCube(
        registry,
        assets,
        handleVal as unknown as AssetHandle,
        tint,
        tintKey,
      );
      if (cube !== undefined) {
        this.setAtmosphereIblEnabled(host, false);
        return {
          envCubeTextureId: cube.textureId,
          envCubeIntensity: intensity,
          envCubeMipCount: cube.mipCount,
          envCubePrefiltered: true,
        };
      }
    }
    const atmo = providedAtmosphere ?? extractAtmosphereState(world);
    if (atmo === undefined) {
      this.setAtmosphereIblEnabled(host, false);
      return {};
    }
    const gpuBinding = this.trySyncAtmosphereSkyCubeGpu(
      assets,
      host,
      atmo,
      tint,
      tintKey,
      intensity,
      elapsedSeconds,
    );
    if (gpuBinding !== undefined) return gpuBinding;
    const cube = this.ensureAtmosphereSkyCube(assets, atmo, tint, tintKey, elapsedSeconds);
    if (cube === undefined) return {};
    return {
      envCubeTextureId: cube.textureId,
      envCubeIntensity: intensity,
      envCubeMipCount: cube.mipCount,
      envCubePrefiltered: true,
    };
  }

  private trySyncAtmosphereSkyCubeGpu(
    assets: KernelAssetApi & KernelOwnedAssetApi,
    host: EcsEnvFeatureHostAdapter,
    atmo: ExtractedAtmosphereState,
    tint: EnvironmentCubemapTint | undefined,
    tintKey: string,
    intensity: number,
    elapsedSeconds: number | undefined,
  ): EcsEnvFrameBinding | undefined {
    if (
      this.atmoIblGpuUnavailable ||
      this.hdrFormat !== 'rgba16float' ||
      typeof assets.registerShaderProgram !== 'function' ||
      typeof assets.createSampler !== 'function'
    ) {
      return undefined;
    }
    if (this.atmoIblGpu === undefined) {
      const created = EcsAtmosphereIblGpu.create(assets);
      if (!created.ok) {
        this.atmoIblGpuUnavailable = true;
        return undefined;
      }
      const reg = host.installKernelFeature(created.value.feature);
      if (!reg.ok) {
        created.value.dispose(assets);
        this.atmoIblGpuUnavailable = true;
        return undefined;
      }
      this.atmoIblGpu = created.value;
      this.atmoIblFeatureEnabled = true;
    }
    const skyLight: readonly [number, number, number] =
      atmo.hasSun && atmo.sunIntensity > 0
        ? atmosphereSunLuminance([
            atmo.sunColor[0] * atmo.sunIntensity,
            atmo.sunColor[1] * atmo.sunIntensity,
            atmo.sunColor[2] * atmo.sunIntensity,
          ])
        : ([0, 0, 0] as const);
    const mediumKey = `${atmosphereMediumKey(atmo.params)}#${tintKey}`;
    const gpu = this.atmoIblGpu;
    gpu.update(
      atmo,
      skyLight,
      tint,
      tintKey,
      elapsedSeconds,
      (prevMediumKey, prevTowardSun, prevSkyLight, prevCapturedAtSeconds) =>
        canDeferAtmosphereSkyCapture(
          {
            key: '',
            mediumKey: prevMediumKey,
            towardSun: prevTowardSun,
            skyLight: prevSkyLight,
            capturedAtSeconds: prevCapturedAtSeconds,
            textureId: gpu.pmremTextureId,
            mipCount: ATMO_IBL_MIP_COUNT,
            faceSize: ATMO_IBL_FACE_SIZE,
          },
          mediumKey,
          atmo,
          skyLight,
          elapsedSeconds,
        ),
    );
    this.setAtmosphereIblEnabled(host, true);
    return {
      envCubeTextureId: gpu.pmremTextureId,
      envCubeIntensity: intensity,
      envCubeMipCount: ATMO_IBL_MIP_COUNT,
      envCubePrefiltered: true,
    };
  }

  private ensureAtmosphereSkyCube(
    assets: KernelAssetApi & KernelOwnedAssetApi,
    atmo: ExtractedAtmosphereState,
    tint: EnvironmentCubemapTint | undefined,
    tintKey: string,
    elapsedSeconds?: number | undefined,
  ): CachedAtmoEnvCube | undefined {
    const skyLight: readonly [number, number, number] =
      atmo.hasSun && atmo.sunIntensity > 0
        ? atmosphereSunLuminance([
            atmo.sunColor[0] * atmo.sunIntensity,
            atmo.sunColor[1] * atmo.sunIntensity,
            atmo.sunColor[2] * atmo.sunIntensity,
          ])
        : ([0, 0, 0] as const);
    const mediumKey = `${atmosphereMediumKey(atmo.params)}#${tintKey}`;
    const key = `${atmosphereQuantizedKey(atmo.params, atmo.towardSun, skyLight)}#${tintKey}`;
    if (this.atmoCube !== undefined) {
      if (this.atmoCube.key === key) {
        return this.atmoCube;
      }
      if (canDeferAtmosphereSkyCapture(this.atmoCube, mediumKey, atmo, skyLight, elapsedSeconds)) {
        return this.atmoCube;
      }
    }
    const baseCube = evaluateAtmosphereSkyCubemapRgb32f(
      atmo.params,
      atmo.towardSun,
      skyLight,
      ATMO_IBL_FACE_SIZE,
    );
    const pmrem = prefilterEnvironmentCubemapRgb32f(baseCube, ATMO_IBL_FACE_SIZE, tint);
    const texRes = assets.createTexture(
      {
        width: pmrem.faceSize,
        height: pmrem.faceSize,
        format: TEXTURE_FORMAT_RGBA16_FLOAT,
        usage: GPU_TEX_USAGE_SAMPLE_COPY_DST,
        mipLevelCount: pmrem.mipCount,
        arrayLayerCount: 6,
        label: 'ecs.env-pmrem.atmosphere-sky',
      },
      pmrem.data,
    );
    if (!texRes.ok) return this.atmoCube;
    if (this.atmoCube !== undefined) {
      assets.destroyTexture(this.atmoCube.textureId);
    }
    this.atmoCube = {
      key,
      mediumKey,
      towardSun: [atmo.towardSun[0], atmo.towardSun[1], atmo.towardSun[2]],
      skyLight: [skyLight[0], skyLight[1], skyLight[2]],
      capturedAtSeconds: elapsedSeconds,
      textureId: texRes.value,
      mipCount: pmrem.mipCount,
      faceSize: pmrem.faceSize,
    };
    return this.atmoCube;
  }

  private syncSkyboxBackground(
    world: World,
    registry: AssetRegistryLike | undefined,
    assets: KernelAssetApi & KernelOwnedAssetApi,
    host: EcsEnvFeatureHostAdapter,
  ): void {
    let handleVal = 0;
    let rot: ArrayLike<number> | undefined;
    const q = world.query({ read: [SkyboxBackground] });
    if (q.ok) {
      q.value.forEach((row) => {
        if (handleVal > 0) return;
        const sb = row.get(SkyboxBackground);
        const h = Number(sb.equirect);
        if (h > 0) {
          handleVal = h;
          rot = sb.rotation;
        }
      });
    }
    const cube =
      handleVal > 0 && registry !== undefined
        ? this.ensureEquirectCube(registry, assets, handleVal as unknown as AssetHandle)
        : undefined;
    const want = cube !== undefined;
    this.activeSkyboxCubeId = cube?.textureId;
    if (rot !== undefined && rot.length >= 4) {
      this.activeSkyboxRotation[0] = rot[0] ?? 0;
      this.activeSkyboxRotation[1] = rot[1] ?? 0;
      this.activeSkyboxRotation[2] = rot[2] ?? 0;
      this.activeSkyboxRotation[3] = rot[3] ?? 1;
    } else {
      this.activeSkyboxRotation[0] = 0;
      this.activeSkyboxRotation[1] = 0;
      this.activeSkyboxRotation[2] = 0;
      this.activeSkyboxRotation[3] = 1;
    }

    if (want && !this.skyboxFeatureInstalled) {
      if (this.installSkyboxFeature(assets, host)) {
        this.skyboxFeatureInstalled = true;
        this.skyboxFeatureEnabled = true;
      }
      return;
    }
    if (this.skyboxFeatureInstalled && this.skyboxFeatureEnabled !== want) {
      host.setFeatureEnabled(FEATURE_CUBEMAP_SKYBOX, want);
      this.skyboxFeatureEnabled = want;
    }
  }

  private ensureEquirectCube(
    registry: AssetRegistryLike,
    assets: KernelAssetApi & KernelOwnedAssetApi,
    handle: AssetHandle,
    tint?: EnvironmentCubemapTint,
    tintKey = '1,1,1|',
  ): CachedEnvCube | undefined {
    const key = Number(handle);
    if (key <= 0) return undefined;
    const revRes = registry.revision(handle);
    if (!revRes.ok) return undefined;
    const existing = this.cubes.get(key);
    if (
      existing !== undefined &&
      existing.revision === revRes.value &&
      existing.tintKey === tintKey
    ) {
      return existing;
    }

    const eq = readEquirectAsset(registry, handle);
    if (eq === undefined) return existing;
    const srcRgb = decodeEquirectPixelsRgb32f(eq);
    if (srcRgb === undefined) return existing;

    const isFloat = eq.format === 'rgba16float' || eq.format === 'rgba32float';
    const faceSize = isFloat ? 128 : 64;
    const baseCube = projectEquirectToCubemapRgb32f(srcRgb, eq.width, eq.height, faceSize);
    const pmrem = prefilterEnvironmentCubemapRgb32f(baseCube, faceSize, tint);
    const texRes = assets.createTexture(
      {
        width: pmrem.faceSize,
        height: pmrem.faceSize,
        format: TEXTURE_FORMAT_RGBA16_FLOAT,
        usage: GPU_TEX_USAGE_SAMPLE_COPY_DST,
        mipLevelCount: pmrem.mipCount,
        arrayLayerCount: 6,
        label: `ecs.env-pmrem.${key}`,
      },
      pmrem.data,
    );
    if (!texRes.ok) return existing;
    if (existing !== undefined) {
      assets.destroyTexture(existing.textureId);
    }
    const entry: CachedEnvCube = {
      revision: revRes.value,
      tintKey,
      textureId: texRes.value,
      mipCount: pmrem.mipCount,
      faceSize: pmrem.faceSize,
    };
    this.cubes.set(key, entry);
    return entry;
  }

  private installSkyboxFeature(
    assets: KernelAssetApi & KernelOwnedAssetApi,
    host: EcsEnvFeatureHostAdapter,
  ): boolean {
    const shaderRes = assets.registerShaderProgram({
      code: buildCubemapSkyboxWgsl(false),
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'skybox_fs',
      layoutFamilyId: 0,
      colorFormats: [this.hdrFormat],
      label: `${FEATURE_CUBEMAP_SKYBOX}.sky`,
    });
    if (!shaderRes.ok) return false;
    const msaaRes = assets.registerShaderProgram({
      code: buildCubemapSkyboxWgsl(true),
      vertexEntryPoint: 'vs_main',
      fragmentEntryPoint: 'skybox_fs',
      layoutFamilyId: 0,
      colorFormats: [this.hdrFormat],
      label: `${FEATURE_CUBEMAP_SKYBOX}.sky.msaa`,
    });
    const samplerRes = assets.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
      label: `${FEATURE_CUBEMAP_SKYBOX}.sampler`,
    });
    if (!samplerRes.ok) return false;
    this.skyboxSamplerId = samplerRes.value;
    const skyShader: ShaderProgramId = shaderRes.value;
    const skyMsaaShader: ShaderProgramId = msaaRes.ok ? msaaRes.value : skyShader;

    const feature: KernelRenderFeature<KernelStandardPipelineFrame> = {
      name: FEATURE_CUBEMAP_SKYBOX,
      stage: 'after-opaque',
      enabled: true,
      install: (builder, targets) => {
        if (targets.sceneDepth === undefined) return ok(undefined);
        const srcColor = targets.currentColor ?? targets.sceneColor;
        const depthView = builder.view(targets.sceneDepth, { aspect: 'depth-only' });
        const outRes = builder.createTexture(`${FEATURE_CUBEMAP_SKYBOX}.output`, {
          format: this.hdrFormat,
          ...(targets.sceneScale !== undefined && targets.sceneScale < 0.999
            ? { scale: targets.sceneScale }
            : {}),
        });
        if (!outRes.ok) return outRes;

        let bgId = 0;
        const passRes = builder.addRasterPass('skybox', {
          reads: [srcColor, depthView],
          colorAttachments: [
            { target: outRes.value, loadOp: 'clear', storeOp: 'store', clearColor: [0, 0, 0, 1] },
          ],
          prepare: (frame, res) => {
            const cubeId = this.activeSkyboxCubeId;
            const samplerId = this.skyboxSamplerId;
            if (cubeId === undefined || samplerId === undefined) {
              bgId = 0;
              return;
            }
            kernelMat4Invert(frame.camera.viewProj, this.invVpScratch);
            this.uboF32.set(this.invVpScratch, 0);
            this.uboF32[16] = frame.camera.position[0];
            this.uboF32[17] = frame.camera.position[1];
            this.uboF32[18] = frame.camera.position[2];
            this.uboF32[19] = 1.0;
            this.uboF32[20] = this.activeSkyboxRotation[0] ?? 0;
            this.uboF32[21] = this.activeSkyboxRotation[1] ?? 0;
            this.uboF32[22] = this.activeSkyboxRotation[2] ?? 0;
            this.uboF32[23] = this.activeSkyboxRotation[3] ?? 1;
            const slice = res.writeUniform(this.uboBytes);
            const b = res.beginBindingSet();
            b.bindUniformSlice(0, slice.offset, slice.length);
            res.bindTexture(b, 1, srcColor);
            res.bindTexture(b, 2, depthView);
            b.bindTextureView(3, cubeId, { dimension: 'cube' });
            b.bindSampler(4, samplerId);
            bgId = b.finish();
          },
          encode: (pass, frame) => {
            if (bgId === 0) return;
            pass.drawFullscreen(
              frame.sampleCount === 4 ? skyMsaaShader : skyShader,
              bgId as BindingSetId,
            );
          },
        });
        if (!passRes.ok) return passRes;

        targets.setCurrentColor?.(outRes.value);
        return ok(undefined);
      },
    };
    const reg = host.installKernelFeature(feature);
    return reg.ok;
  }

  dispose(assets: KernelAssetApi & KernelOwnedAssetApi): void {
    for (const entry of this.cubes.values()) {
      assets.destroyTexture(entry.textureId);
    }
    this.cubes.clear();
    if (this.atmoCube !== undefined) {
      assets.destroyTexture(this.atmoCube.textureId);
      this.atmoCube = undefined;
    }
    if (this.atmoIblGpu !== undefined) {
      this.atmoIblGpu.dispose(assets);
      this.atmoIblGpu = undefined;
    }
    this.atmoIblFeatureEnabled = false;
    this.atmoIblGpuUnavailable = false;
    this.activeSkyboxCubeId = undefined;
    this.skyboxSamplerId = undefined;
    this.skyboxFeatureInstalled = false;
    this.skyboxFeatureEnabled = false;
  }
}
