import { parseKtx2, transcodeBasis, transcodeKtx2 } from '@forgeax/engine-codec';
import { VIDEO_SOURCE_PROVIDER_KEY } from '@forgeax/engine-graphics-extras';
// Automatic, revision-tracked synchronization of ECS `AssetRegistry` meshes, materials, and
// textures into a `KernelSceneSource` partition. Eliminates manual `host.registerMesh` /
// `host.registerMaterial` boilerplate when driving ordinary ECS scenes on `KernelRenderHost`.

import { runtimeAssetReference } from '@forgeax/engine-assets-runtime/internal';
import { Time, type World } from '@forgeax/engine-ecs';
import { copyMeshAttribute, meshAttributeWindow } from '@forgeax/engine-geometry';
import { AssetGuid } from '@forgeax/engine-pack/guid';
import {
  type KernelPrimitiveTopology,
  type KernelResourceKey,
  type KernelSamplerDesc,
  type KernelSceneSource,
  type KernelStandardMaterialInput,
  type KernelStandardMeshInput,
  type KernelStandardSubmeshInput,
  type MaterialId,
  packKernelMeshVertices,
} from '@forgeax/engine-render-kernel';
import {
  type AssetHandle,
  type GpuTextureAsset,
  type MaterialAsset,
  type MaterialTextureValue,
  type MaterialValue,
  type MeshAsset,
  type MeshLodLevel,
  materialValuesToLinearRuntime,
  type ParamSchemaEntry,
  RenderQueue,
  type SamplerAsset,
  type TextureAsset,
} from '@forgeax/engine-types';
import { resolveRenderTargetMaterialSource } from '../targets/material-source';
import {
  type CanvasTextureSource,
  canvasTextureState,
  isCanvasTextureSource,
} from '../textures/canvas-texture';
import { EcsCustomSurfaceSync, type ShaderSourceProviderLike } from './ecs-custom-surface-sync';
import {
  type EcsExternalTextureSync,
  extractExternalTextureSource,
  findExternalTextureParamSource,
} from './ecs-external-texture-sync';
import type { EcsGpuTextureSync, GpuTextureBakeRegistryLike } from './ecs-gpu-texture-sync';
import type { MeshLodChainLevel, MeshLodChainMeta } from './ecs-lod-sync';
import { EcsMaterialVariantsSync, extractMaterialStencilMeta } from './ecs-material-variants-sync';

const KERNEL_MATERIAL_COLOR_SCHEMA: readonly ParamSchemaEntry[] = Object.freeze([
  { name: 'baseColor', type: 'color' },
  { name: 'emissive', type: 'vec3', colorSpace: 'srgb' },
  { name: 'specularColor', type: 'vec3', colorSpace: 'srgb' },
  { name: 'sheenColor', type: 'vec3', colorSpace: 'srgb' },
  { name: 'diffuseTransmissionColor', type: 'vec3', colorSpace: 'srgb' },
  { name: 'colorTint', type: 'vec4', colorSpace: 'srgb' },
  { name: 'tintColor', type: 'color' },
]);

function normalizeMaterialValuesToLinear(
  asset: MaterialAsset,
): Readonly<Record<string, MaterialValue | null>> {
  if (asset.values === undefined) return {};
  const authored = (asset.parameters ?? []) as readonly ParamSchemaEntry[];
  const authoredNames = new Set(authored.map((entry) => entry.name));
  const schema =
    authored.length > 0
      ? [
          ...authored,
          ...KERNEL_MATERIAL_COLOR_SCHEMA.filter((entry) => !authoredNames.has(entry.name)),
        ]
      : KERNEL_MATERIAL_COLOR_SCHEMA;
  return materialValuesToLinearRuntime(asset.values, schema, asset.colorSpace);
}

interface MaterialProjectionProgramLike {
  readonly specializationKey?: string | undefined;
  readonly address?: string | undefined;
  readonly context?:
    | { readonly backend?: string | undefined; readonly pass?: string | undefined }
    | undefined;
}

interface MaterialProjectionLike {
  readonly passes?:
    | readonly {
        readonly name?: string | undefined;
        readonly programs?: readonly MaterialProjectionProgramLike[] | undefined;
      }[]
    | undefined;
}

interface AssetRegistryLike extends GpuTextureBakeRegistryLike {
  /** @internal */
  _getMetrics?(): { increment(name: string): void } | null;
  getMaterialProjectionForPayload?(material: MaterialAsset): MaterialProjectionLike | undefined;
  getMaterialProjection?(handle: AssetHandle): {
    readonly ok: boolean;
    readonly value?: MaterialProjectionLike | undefined;
  };
}

function resolveSinglePassCookedArtifactKey(
  registry: AssetRegistryLike,
  key: number,
  asset: MaterialAsset,
): string | undefined {
  const passes = 'passes' in asset ? asset.passes : undefined;
  if (!Array.isArray(passes) || passes.length !== 1) return undefined;
  let proj = registry.getMaterialProjectionForPayload?.(asset);
  if (proj === undefined && typeof registry.getMaterialProjection === 'function') {
    const res = registry.getMaterialProjection(key as AssetHandle);
    if (res.ok) proj = res.value;
  }
  const programs = proj?.passes?.[0]?.programs;
  if (!Array.isArray(programs) || programs.length === 0) return undefined;
  const preferred =
    programs.find(
      (p) =>
        p.context?.pass === 'forward' &&
        (p.address === undefined || p.address === 'direct') &&
        p.context?.backend === 'webgpu' &&
        typeof p.specializationKey === 'string',
    ) ?? programs.find((p) => typeof p.specializationKey === 'string');
  return preferred?.specializationKey;
}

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

function readSnapshotAsset<T>(registry: AssetRegistryLike, handle: AssetHandle): T | undefined {
  const snap = registry.snapshot(handle);
  if (!snap.ok) return undefined;
  try {
    const readRes = snap.value.read<T>(Number(handle));
    return readRes.ok ? readRes.value : undefined;
  } finally {
    snap.value.dispose();
  }
}

/**
 * Unmodified `AssetRegistry` instances guarantee that `snapshot(handle)` payloads only change
 * when `revision(handle)` changes. If a host wraps or overrides `registry.snapshot` (e.g., to
 * expose live in-place mutated material objects without bumping revisions), fall back to polling.
 */
function hasCustomSnapshotOverride(registry: AssetRegistryLike): boolean {
  const proto = Object.getPrototypeOf(registry) as { readonly snapshot?: unknown } | null;
  if (proto === null) return true;
  if (proto.snapshot === registry.snapshot) return false;
  const spy = registry.snapshot as { readonly getMockImplementation?: () => unknown };
  return (
    typeof spy.getMockImplementation !== 'function' || spy.getMockImplementation() !== undefined
  );
}

function float32Equal(a: Float32Array, b: Float32Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function extractColor4(
  val: MaterialValue | null | undefined,
  fallback: readonly [number, number, number, number],
): readonly [number, number, number, number] {
  if (!Array.isArray(val) || val.length < 3) return fallback;
  return [
    Number(val[0] ?? fallback[0]),
    Number(val[1] ?? fallback[1]),
    Number(val[2] ?? fallback[2]),
    val.length >= 4 ? Number(val[3] ?? fallback[3]) : fallback[3],
  ];
}

function extractColor3(
  val: MaterialValue | null | undefined,
  fallback: readonly [number, number, number],
): readonly [number, number, number] {
  if (!Array.isArray(val) || val.length < 3) return fallback;
  return [
    Number(val[0] ?? fallback[0]),
    Number(val[1] ?? fallback[1]),
    Number(val[2] ?? fallback[2]),
  ];
}

function extractScalar(val: MaterialValue | null | undefined, fallback: number): number {
  return typeof val === 'number' && Number.isFinite(val) ? val : fallback;
}

function extractVec4(
  val: MaterialValue | null | undefined,
  fallback: readonly [number, number, number, number],
): readonly [number, number, number, number] {
  if (val !== null && val !== undefined && typeof val === 'object' && 'length' in val) {
    const arr = val as ArrayLike<number>;
    if (arr.length >= 4) {
      return [
        Number(arr[0] ?? fallback[0]),
        Number(arr[1] ?? fallback[1]),
        Number(arr[2] ?? fallback[2]),
        Number(arr[3] ?? fallback[3]),
      ];
    }
  }
  return fallback;
}

function computeSpriteUvTransform(
  region: readonly [number, number, number, number],
  flipX: boolean,
  flipY: boolean,
): readonly [number, number, number, number, number, number] {
  let rx = region[0];
  let ry = region[1];
  let rw = region[2];
  let rh = region[3];
  if (flipX) {
    rx += rw;
    rw = -rw;
  }
  if (flipY) {
    ry += rh;
    rh = -rh;
  }
  // Match `forgeax::sprite` (`packages/shader/src/sprite.wgsl` `resolveSpriteVertex`):
  // `uv_eff = (in.uv.x, 1 - in.uv.y)`, `uv_atlas = uv_eff * region.zw + region.xy`,
  // so `uv_atlas.y = (-rh) * in.uv.y + (ry + rh)`.
  return [rw, 0, 0, -rh, rx, ry + rh];
}

function extractSpriteSlicesAndMode(
  values: Readonly<Record<string, MaterialValue | null | undefined>>,
): readonly [number, number, number, number] | undefined {
  if (values.slicesAndMode !== undefined) {
    const s = extractVec4(values.slicesAndMode, [0, 0, 0, 0]);
    if (s[0] !== 0 || s[1] !== 0 || s[2] !== 0 || s[3] !== 0) return s;
    return undefined;
  }
  if (values.slices !== undefined) {
    const s = extractVec4(values.slices, [0, 0, 0, 0]);
    if (s[0] === 0 && s[1] === 0 && s[2] === 0 && s[3] === 0) return undefined;
    const isTile = extractScalar(values.sliceMode, 0) !== 0;
    return [
      Math.abs(s[0]),
      Math.abs(s[1]),
      Math.abs(s[2]),
      isTile ? -Math.abs(s[3]) : Math.abs(s[3]),
    ];
  }
  return undefined;
}

function buildSpriteNineSliceMeshInput(
  meshKey: KernelResourceKey,
  slicesAndMode: readonly [number, number, number, number],
  pivotX: number,
  pivotY: number,
): KernelStandardMeshInput {
  const absL = Math.abs(slicesAndMode[0]);
  const absT = Math.abs(slicesAndMode[1]);
  const absR = Math.abs(slicesAndMode[2]);
  const absB = Math.abs(slicesAndMode[3]);
  const isTile = slicesAndMode[3] < 0;
  const uPosArr = [0, absL, 1 - absR, 1];
  const vPosArr = [0, absT, 1 - absB, 1];
  const midU = 1 - absL - absR;
  const midV = 1 - absT - absB;
  const uUvArr = isTile ? [0, absL, absL + 2 * midU, absL + 2 * midU + absR] : uPosArr;
  const vUvArr = isTile ? [0, absT, absT + 2 * midV, absT + 2 * midV + absB] : vPosArr;
  const positions = new Float32Array(16 * 3);
  const normals = new Float32Array(16 * 3);
  const uvs = new Float32Array(16 * 2);
  for (let j = 0; j < 4; j++) {
    const vPosEff = 1 - (vPosArr[j] ?? 0);
    const vUv = vUvArr[j] ?? 0;
    for (let i = 0; i < 4; i++) {
      const idx = j * 4 + i;
      positions[idx * 3] = (uPosArr[i] ?? 0) - pivotX;
      positions[idx * 3 + 1] = vPosEff - pivotY;
      positions[idx * 3 + 2] = 0;
      normals[idx * 3] = 0;
      normals[idx * 3 + 1] = 0;
      normals[idx * 3 + 2] = 1;
      uvs[idx * 2] = uUvArr[i] ?? 0;
      uvs[idx * 2 + 1] = vUv;
    }
  }
  const indices = new Uint16Array(9 * 6);
  let cursor = 0;
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      const v00 = row * 4 + col;
      const v10 = v00 + 1;
      const v01 = v00 + 4;
      const v11 = v01 + 1;
      indices[cursor++] = v00;
      indices[cursor++] = v01;
      indices[cursor++] = v10;
      indices[cursor++] = v10;
      indices[cursor++] = v01;
      indices[cursor++] = v11;
    }
  }
  const vertices = packKernelMeshVertices(positions, normals, uvs);
  return {
    key: meshKey,
    vertices,
    indices,
    boundsMin: [-pivotX, -pivotY, -0.001],
    boundsMax: [1 - pivotX, 1 - pivotY, 0.001],
  };
}

interface ResolvedTextureShape {
  readonly width: number;
  readonly height: number;
  readonly is3d: boolean;
  readonly isCube: boolean;
  readonly layerCount: number | undefined;
}

function resolveTextureShape(asset: TextureAsset): ResolvedTextureShape | undefined {
  const shape = asset.shape as {
    readonly viewDimension?: '2d' | '2d-array' | '3d' | 'cube' | 'cube-array' | string;
    readonly width?: number;
    readonly height?: number;
    readonly extent?: {
      readonly width?: number;
      readonly height?: number;
      readonly depth?: number;
      readonly layers?: number;
    };
  };
  const width = shape.width ?? shape.extent?.width ?? 0;
  const height = shape.height ?? shape.extent?.height ?? 0;
  if (width <= 0 || height <= 0 || asset.data.byteLength === 0) return undefined;
  const is3d = shape.viewDimension === '3d';
  const isCube = shape.viewDimension === 'cube';
  if (isCube && (width !== height || shape.extent?.layers !== 6)) return undefined;
  const layerCount = is3d
    ? Math.max(1, shape.extent?.depth ?? 1)
    : shape.viewDimension === '2d-array' || isCube
      ? Math.max(1, shape.extent?.layers ?? 1)
      : undefined;
  return { width, height, is3d, isCube, layerCount };
}

function isSpriteMaterialAsset(asset: MaterialAsset): boolean {
  const passes = 'passes' in asset ? asset.passes : undefined;
  const modName = passes?.[0]?.program?.module ?? '';
  return (
    modName === 'forgeax::sprite' ||
    modName.endsWith('::sprite') ||
    modName === 'forgeax::sprite-lit' ||
    modName.endsWith('::sprite-lit')
  );
}

function isSpriteLitMaterialAsset(asset: MaterialAsset): boolean {
  const passes = 'passes' in asset ? asset.passes : undefined;
  const modName = passes?.[0]?.program?.module ?? '';
  return modName === 'forgeax::sprite-lit' || modName.endsWith('::sprite-lit');
}

interface SpriteMaterialMeta {
  readonly revision: number;
  readonly baseInput: KernelStandardMaterialInput;
  readonly pivotX: number;
  readonly pivotY: number;
  readonly flipX: boolean;
  readonly flipY: boolean;
  readonly nineSliceMeshKey?: KernelResourceKey | undefined;
}

function extractTextureHandle(val: MaterialValue | null | undefined): AssetHandle | undefined {
  if (typeof val === 'number' && val > 0) return val as unknown as AssetHandle;
  if (val !== null && typeof val === 'object' && 'texture' in val) {
    const tex = (val as MaterialTextureValue).texture;
    if (typeof tex === 'number' && tex > 0) return tex as unknown as AssetHandle;
  }
  return undefined;
}

function extractCanvasTextureSource(
  val: MaterialValue | null | undefined,
): CanvasTextureSource | undefined {
  if (val === null || val === undefined || typeof val !== 'object') return undefined;
  if (isCanvasTextureSource(val)) return val;
  if ('source' in val) {
    const src = (val as { readonly source?: unknown }).source;
    if (isCanvasTextureSource(src)) return src;
  }
  return undefined;
}

function readCanvasPixelsRgba(
  canvas: HTMLCanvasElement | OffscreenCanvas,
  flipY: boolean,
): { readonly width: number; readonly height: number; readonly data: Uint8Array } | undefined {
  const width = Math.max(0, canvas.width | 0);
  const height = Math.max(0, canvas.height | 0);
  if (width <= 0 || height <= 0) return undefined;
  const ctx = canvas.getContext('2d') as
    | CanvasRenderingContext2D
    | OffscreenCanvasRenderingContext2D
    | null;
  if (ctx === null) return undefined;
  const src = ctx.getImageData(0, 0, width, height).data;
  if (!flipY) {
    return { width, height, data: new Uint8Array(src.buffer, src.byteOffset, src.byteLength) };
  }
  const rowBytes = width * 4;
  const flipped = new Uint8Array(src.byteLength);
  for (let y = 0; y < height; y++) {
    const srcRow = (height - 1 - y) * rowBytes;
    flipped.set(src.subarray(srcRow, srcRow + rowBytes), y * rowBytes);
  }
  return { width, height, data: flipped };
}

interface TrackedCanvasTexture {
  readonly key: string;
  readonly source: CanvasTextureSource;
  version: number;
  readonly materialKeys: Set<number>;
}

interface TextureUvScrollSpec {
  readonly sx: number;
  readonly sy: number;
  readonly ox: number;
  readonly oy: number;
  readonly rot: number;
  readonly scrollX: number;
  readonly scrollY: number;
}

function extractTextureUvScrollSpec(
  val: MaterialValue | null | undefined,
): TextureUvScrollSpec | undefined {
  if (val === null || val === undefined || typeof val !== 'object' || !('coordinates' in val)) {
    return undefined;
  }
  const xf = (
    val as {
      readonly coordinates?: {
        readonly transform?: {
          readonly scale?: readonly [number, number];
          readonly offset?: readonly [number, number];
          readonly rotation?: number;
          readonly scroll?: readonly [number, number];
        };
      };
    }
  ).coordinates?.transform;
  if (xf === undefined) return undefined;
  const scrollX = xf.scroll?.[0] ?? 0;
  const scrollY = xf.scroll?.[1] ?? 0;
  if (scrollX === 0 && scrollY === 0) return undefined;
  return {
    sx: xf.scale?.[0] ?? 1,
    sy: xf.scale?.[1] ?? 1,
    ox: xf.offset?.[0] ?? 0,
    oy: xf.offset?.[1] ?? 0,
    rot: xf.rotation ?? 0,
    scrollX,
    scrollY,
  };
}

function computeScrolledUvTransform(
  spec: TextureUvScrollSpec,
  elapsedSeconds: number,
): readonly [number, number, number, number, number, number] {
  const c = Math.cos(spec.rot);
  const s = Math.sin(spec.rot);
  const ox = spec.ox + spec.scrollX * elapsedSeconds;
  const oy = spec.oy + spec.scrollY * elapsedSeconds;
  return [spec.sx * c, spec.sx * s, -spec.sy * s, spec.sy * c, ox, oy];
}

function extractSamplerHandle(val: MaterialValue | null | undefined): AssetHandle | undefined {
  if (val === null || val === undefined || typeof val !== 'object' || !('sampler' in val)) {
    return undefined;
  }
  const s = (val as { readonly sampler?: unknown }).sampler;
  return typeof s === 'number' && s > 0 ? (s as unknown as AssetHandle) : undefined;
}

function readWorldElapsedSeconds(world: World): number {
  try {
    const t = world.getResource(Time) as { readonly elapsed?: unknown } | undefined;
    return typeof t?.elapsed === 'number' && Number.isFinite(t.elapsed) ? t.elapsed : 0;
  } catch {
    return 0;
  }
}

function primaryUvTextureCandidate(
  values: Readonly<Record<string, MaterialValue | null | undefined>>,
): MaterialValue | null | undefined {
  return (
    values.baseColorTexture ??
    values.normalTexture ??
    values.metallicRoughnessTexture ??
    values.occlusionTexture
  );
}

function extractNormalScalePair(val: MaterialValue | null | undefined): {
  readonly normalScale: number;
  readonly normalScaleY: number | undefined;
} {
  if (Array.isArray(val)) {
    const sx = Number(val[0] ?? 1);
    return { normalScale: sx, normalScaleY: Number(val[1] ?? sx) };
  }
  return { normalScale: extractScalar(val, 1), normalScaleY: undefined };
}

function extractTextureUvTransform(
  val: MaterialValue | null | undefined,
): readonly [number, number, number, number, number, number] | undefined {
  if (val === null || val === undefined || typeof val !== 'object' || !('coordinates' in val)) {
    return undefined;
  }
  const coords = (
    val as {
      readonly coordinates?: {
        readonly transform?: {
          readonly scale?: readonly [number, number];
          readonly offset?: readonly [number, number];
          readonly rotation?: number;
        };
      };
    }
  ).coordinates;
  const xf = coords?.transform;
  if (xf === undefined) return undefined;
  const sx = xf.scale?.[0] ?? 1;
  const sy = xf.scale?.[1] ?? 1;
  const ox = xf.offset?.[0] ?? 0;
  const oy = xf.offset?.[1] ?? 0;
  const rot = xf.rotation ?? 0;
  if (sx === 1 && sy === 1 && ox === 0 && oy === 0 && rot === 0) return undefined;
  const c = Math.cos(rot);
  const s = Math.sin(rot);
  return [sx * c, sx * s, -sy * s, sy * c, ox, oy];
}

function isMeshTopology(value: unknown): value is KernelPrimitiveTopology {
  return (
    value === 'triangle-list' ||
    value === 'line-list' ||
    value === 'line-strip' ||
    value === 'point-list' ||
    value === 'triangle-strip'
  );
}

function copyWindowVec3(
  win: ReturnType<typeof meshAttributeWindow>,
  vertexCount: number,
  fallbackY: number,
): Float32Array {
  const out = new Float32Array(vertexCount * 3);
  if (win === undefined) {
    if (fallbackY !== 0) {
      for (let i = 0; i < vertexCount; i++) out[i * 3 + 1] = fallbackY;
    }
    return out;
  }
  const { data, offset, stride } = win;
  for (let i = 0; i < vertexCount; i++) {
    const base = offset + i * stride;
    out[i * 3] = data[base] ?? 0;
    out[i * 3 + 1] = data[base + 1] ?? fallbackY;
    out[i * 3 + 2] = data[base + 2] ?? 0;
  }
  return out;
}

function copyWindowVec2(
  win: ReturnType<typeof meshAttributeWindow>,
  vertexCount: number,
): Float32Array {
  const out = new Float32Array(vertexCount * 2);
  if (win === undefined) return out;
  const { data, offset, stride } = win;
  for (let i = 0; i < vertexCount; i++) {
    const base = offset + i * stride;
    out[i * 2] = data[base] ?? 0;
    out[i * 2 + 1] = data[base + 1] ?? 0;
  }
  return out;
}

function isKernel12FloatInterleaved(
  verts: Float32Array,
  posWin: NonNullable<ReturnType<typeof meshAttributeWindow>>,
  normWin: ReturnType<typeof meshAttributeWindow>,
  uvWin: ReturnType<typeof meshAttributeWindow>,
  tanWin: ReturnType<typeof meshAttributeWindow>,
): boolean {
  return (
    posWin.data === verts &&
    posWin.stride === 12 &&
    posWin.offset === 0 &&
    normWin !== undefined &&
    normWin.data === verts &&
    normWin.stride === 12 &&
    normWin.offset === 3 &&
    uvWin !== undefined &&
    uvWin.data === verts &&
    uvWin.stride === 12 &&
    uvWin.offset === 6 &&
    tanWin !== undefined &&
    tanWin.data === verts &&
    tanWin.stride === 12 &&
    tanWin.offset === 8
  );
}

function readWeightScale(data: ArrayLike<number>): number {
  if (data instanceof Uint8Array) return 1 / 255;
  if (data instanceof Uint16Array) return 1 / 65535;
  return 1;
}

function packSkinnedVertices20(
  base12: Float32Array,
  vertexCount: number,
  jointWin: NonNullable<ReturnType<typeof meshAttributeWindow>>,
  weightWin: NonNullable<ReturnType<typeof meshAttributeWindow>>,
): Float32Array {
  const out = new Float32Array(vertexCount * 20);
  const jData = jointWin.data;
  const wData = weightWin.data;
  const wScale = readWeightScale(wData);
  for (let i = 0; i < vertexCount; i++) {
    const src12 = i * 12;
    const dst = i * 20;
    for (let k = 0; k < 12; k++) out[dst + k] = base12[src12 + k] ?? 0;
    const jb = jointWin.offset + i * jointWin.stride;
    out[dst + 12] = jData[jb] ?? 0;
    out[dst + 13] = jData[jb + 1] ?? 0;
    out[dst + 14] = jData[jb + 2] ?? 0;
    out[dst + 15] = jData[jb + 3] ?? 0;
    const wb = weightWin.offset + i * weightWin.stride;
    const w0 = (wData[wb] ?? 0) * wScale;
    const w1 = (wData[wb + 1] ?? 0) * wScale;
    const w2 = (wData[wb + 2] ?? 0) * wScale;
    const w3 = (wData[wb + 3] ?? 0) * wScale;
    const wSum = w0 + w1 + w2 + w3;
    const invSum = wSum > 1e-6 ? 1 / wSum : 0;
    out[dst + 16] = invSum > 0 ? w0 * invSum : 1;
    out[dst + 17] = invSum > 0 ? w1 * invSum : 0;
    out[dst + 18] = invSum > 0 ? w2 * invSum : 0;
    out[dst + 19] = invSum > 0 ? w3 * invSum : 0;
  }
  return out;
}

function writeTangentsOrVertexColors(
  packed: Float32Array,
  vertexCount: number,
  tanWin: ReturnType<typeof meshAttributeWindow>,
  colorWin: ReturnType<typeof meshAttributeWindow>,
): void {
  if (colorWin !== undefined) {
    const { data, offset, stride, components } = colorWin;
    const scale = readWeightScale(data);
    for (let i = 0; i < vertexCount; i++) {
      const src = offset + i * stride;
      const dst = i * 12 + 8;
      packed[dst] = (data[src] ?? 1) * scale;
      packed[dst + 1] = components >= 2 ? (data[src + 1] ?? 1) * scale : (data[src] ?? 1) * scale;
      packed[dst + 2] = components >= 3 ? (data[src + 2] ?? 1) * scale : (data[src] ?? 1) * scale;
      // Tangent.w > 1.5 signals vertex RGB color to KernelStandardSceneRenderer shaders.
      packed[dst + 3] = 2.0;
    }
    return;
  }
  if (tanWin !== undefined && tanWin.components >= 4) {
    const { data, offset, stride } = tanWin;
    for (let i = 0; i < vertexCount; i++) {
      const src = offset + i * stride;
      const dst = i * 12 + 8;
      packed[dst] = data[src] ?? 1;
      packed[dst + 1] = data[src + 1] ?? 0;
      packed[dst + 2] = data[src + 2] ?? 0;
      packed[dst + 3] = data[src + 3] ?? 1;
    }
  }
}

function buildKernelVerticesFromMeshAsset(mesh: MeshAsset): {
  readonly vertices: Float32Array;
  readonly skinned: boolean;
  readonly hasVertexColors: boolean;
} {
  const posWin = meshAttributeWindow(mesh, 'position');
  if (posWin === undefined || posWin.count <= 0) {
    return { vertices: mesh.vertices, skinned: false, hasVertexColors: false };
  }
  const normWin = meshAttributeWindow(mesh, 'normal');
  const uvWin = meshAttributeWindow(mesh, 'uv');
  const tanWin = meshAttributeWindow(mesh, 'tangent');
  const colorWin = meshAttributeWindow(mesh, 'color');
  const jointWin = meshAttributeWindow(mesh, 'skinIndex');
  const weightWin = meshAttributeWindow(mesh, 'skinWeight');
  const skinned = jointWin !== undefined && weightWin !== undefined;
  const hasVertexColors = colorWin !== undefined;

  let base12: Float32Array;
  if (
    !hasVertexColors &&
    isKernel12FloatInterleaved(mesh.vertices, posWin, normWin, uvWin, tanWin)
  ) {
    base12 = mesh.vertices;
  } else {
    const vertexCount = posWin.count;
    const positions = copyWindowVec3(posWin, vertexCount, 0);
    const unpackedNormals =
      normWin === undefined && mesh.attributes.tangentFrame !== undefined
        ? copyMeshAttribute(mesh, 'normal')
        : undefined;
    const normals =
      unpackedNormals instanceof Float32Array && unpackedNormals.length >= vertexCount * 3
        ? unpackedNormals
        : copyWindowVec3(normWin, vertexCount, 1);
    const unpackedTangents =
      tanWin === undefined && colorWin === undefined && mesh.attributes.tangentFrame !== undefined
        ? copyMeshAttribute(mesh, 'tangent')
        : undefined;
    const effectiveTanWin =
      unpackedTangents instanceof Float32Array && unpackedTangents.length >= vertexCount * 4
        ? { data: unpackedTangents, offset: 0, stride: 4, components: 4, count: vertexCount }
        : tanWin;
    const uvs = copyWindowVec2(uvWin, vertexCount);
    base12 = packKernelMeshVertices(positions, normals, uvs);
    writeTangentsOrVertexColors(base12, vertexCount, effectiveTanWin as typeof tanWin, colorWin);
  }
  if (!skinned) {
    return { vertices: base12, skinned: false, hasVertexColors };
  }
  return {
    vertices: packSkinnedVertices20(base12, posWin.count, jointWin, weightWin),
    skinned: true,
    hasVertexColors,
  };
}

function buildSubmeshInputs(mesh: MeshAsset): readonly KernelStandardSubmeshInput[] | undefined {
  if (mesh.submeshes === undefined || mesh.submeshes.length === 0) return undefined;
  const isIndexed = mesh.indices !== undefined && mesh.indices.length > 0;
  const out: KernelStandardSubmeshInput[] = [];
  for (const sub of mesh.submeshes) {
    if (isIndexed) {
      out.push({
        firstIndex: sub.indexOffset,
        indexCount: sub.indexCount,
        baseVertex: 0,
      });
    } else {
      const vCount =
        typeof sub.vertexCount === 'number' && sub.vertexCount > 0
          ? sub.vertexCount
          : sub.indexCount;
      out.push({
        firstVertex: sub.indexOffset,
        vertexCount: vCount,
      });
    }
  }
  return out;
}

function resolveMaterialPassQueue(pass0: unknown, rsQueue: unknown): number | undefined {
  const pass0Queue = (pass0 as { readonly queue?: unknown } | undefined)?.queue;
  const rawQueue =
    typeof pass0Queue === 'number' ? pass0Queue : typeof rsQueue === 'number' ? rsQueue : undefined;
  return rawQueue !== undefined && rawQueue > 0 ? rawQueue : undefined;
}

function isPremultipliedBlendState(
  blend:
    | { readonly color?: { readonly srcFactor?: unknown; readonly dstFactor?: unknown } }
    | null
    | undefined,
): boolean {
  return (
    blend !== undefined &&
    blend !== null &&
    typeof blend === 'object' &&
    blend.color?.srcFactor === 'one' &&
    blend.color?.dstFactor === 'one-minus-src-alpha'
  );
}

function unpremultiplyBaseColor(
  baseColor: readonly [number, number, number, number],
  premultiplied: boolean,
): readonly [number, number, number, number] {
  if (!premultiplied) return baseColor;
  const a = baseColor[3];
  if (a <= 1e-6 || Math.abs(a - 1) <= 1e-6) return baseColor;
  return [baseColor[0] / a, baseColor[1] / a, baseColor[2] / a, a];
}

function isAdditiveBlendState(
  blend: { readonly color?: { readonly dstFactor?: unknown } } | null | undefined,
): boolean {
  return (
    blend !== undefined &&
    blend !== null &&
    typeof blend === 'object' &&
    blend.color?.dstFactor === 'one'
  );
}

function resolveMaterialRenderFlags(mat: MaterialAsset): {
  readonly unlit: boolean;
  readonly cullMode: 'back' | 'front' | 'none' | undefined;
  readonly doubleSided: boolean;
  readonly transparent: boolean;
  readonly additive: boolean;
  readonly premultiplied: boolean;
  readonly depthWrite: boolean | undefined;
  readonly depthTest: boolean | undefined;
  readonly noBlending: boolean | undefined;
  readonly fog: boolean | undefined;
  readonly queue: number | undefined;
} {
  const passes = 'passes' in mat ? mat.passes : undefined;
  const pass0 = passes?.[0];
  const modName = pass0?.program?.module ?? '';
  const unlit = modName.includes('unlit');
  const rs = pass0?.renderState as
    | {
        readonly cullMode?: unknown;
        readonly depthWriteEnabled?: unknown;
        readonly depthCompare?: unknown;
        readonly fog?: unknown;
        readonly queue?: unknown;
        readonly blend?:
          | { readonly color?: { readonly srcFactor?: unknown; readonly dstFactor?: unknown } }
          | null
          | undefined;
      }
    | undefined;
  const rawCull = rs?.cullMode;
  const cullMode =
    rawCull === 'none' || rawCull === 'front' || rawCull === 'back' ? rawCull : undefined;
  const doubleSided = cullMode === 'none';
  const queue = resolveMaterialPassQueue(pass0, rs?.queue);
  const blend = rs?.blend;
  const hasBlend = blend !== undefined && blend !== null;
  const inTransparentQueue = (queue ?? 0) >= RenderQueue.Transparent;
  const additive = isAdditiveBlendState(blend);
  const premultiplied = isPremultipliedBlendState(blend);
  const transparent = inTransparentQueue || hasBlend;
  const depthWrite = typeof rs?.depthWriteEnabled === 'boolean' ? rs.depthWriteEnabled : undefined;
  const depthTest = rs?.depthCompare === 'always' ? false : undefined;
  const noBlending = inTransparentQueue && !hasBlend ? true : undefined;
  const fog = typeof rs?.fog === 'boolean' ? rs.fog : undefined;
  return {
    unlit,
    cullMode,
    doubleSided,
    transparent,
    additive,
    premultiplied,
    depthWrite,
    depthTest,
    noBlending,
    fog,
    queue,
  };
}

function buildMaterialRenderStateFields(
  flags: ReturnType<typeof resolveMaterialRenderFlags>,
): Pick<
  KernelStandardMaterialInput,
  'unlit' | 'doubleSided' | 'cullMode' | 'depthWrite' | 'depthTest' | 'noBlending' | 'fog' | 'queue'
> {
  return {
    unlit: flags.unlit,
    doubleSided: flags.doubleSided,
    cullMode: flags.cullMode,
    depthWrite: flags.depthWrite,
    ...(flags.depthTest === undefined ? {} : { depthTest: flags.depthTest }),
    ...(flags.noBlending === undefined ? {} : { noBlending: flags.noBlending }),
    ...(flags.fog === undefined ? {} : { fog: flags.fog }),
    ...(flags.queue === undefined ? {} : { queue: flags.queue }),
  };
}

function computeLocalAabb(
  asset: MeshAsset,
  vertices: Float32Array,
  skinned: boolean,
): Float32Array {
  if (asset.aabb !== undefined && asset.aabb.length >= 6) {
    return new Float32Array([
      asset.aabb[0] ?? -1,
      asset.aabb[1] ?? -1,
      asset.aabb[2] ?? -1,
      asset.aabb[3] ?? 1,
      asset.aabb[4] ?? 1,
      asset.aabb[5] ?? 1,
    ]);
  }
  const stride = skinned ? 20 : 12;
  if (vertices.length < stride) return new Float32Array([-1, -1, -1, 1, 1, 1]);
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;
  for (let i = 0; i + 2 < vertices.length; i += stride) {
    const x = vertices[i] as number;
    const y = vertices[i + 1] as number;
    const z = vertices[i + 2] as number;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }
  return Number.isFinite(minX)
    ? new Float32Array([minX, minY, minZ, maxX, maxY, maxZ])
    : new Float32Array([-1, -1, -1, 1, 1, 1]);
}

function resolveLodMeshHandle(
  world: World,
  registry: AssetRegistryLike,
  ref: MeshLodLevel['mesh'],
): AssetHandle | undefined {
  if (typeof ref === 'number') return ref > 0 ? (ref as AssetHandle) : undefined;
  const guid = typeof ref === 'string' ? ref : AssetGuid.format(ref);
  const direct = registry.findByGuid?.(guid);
  if (direct !== undefined) return direct;
  const owner = (world as { readonly assets?: Parameters<typeof runtimeAssetReference>[0] }).assets;
  if (owner === undefined) return undefined;
  const resolved = runtimeAssetReference(owner, guid);
  return resolved === undefined ? undefined : (resolved as AssetHandle);
}

function buildMeshInput(key: KernelResourceKey, asset: MeshAsset): KernelStandardMeshInput {
  const built = buildKernelVerticesFromMeshAsset(asset);
  const submeshes = buildSubmeshInputs(asset);
  const firstTopo = asset.submeshes?.[0]?.topology;
  const aabb = asset.aabb;
  return {
    key,
    vertices: built.vertices,
    ...(built.skinned ? { skinned: true } : {}),
    ...(asset.indices === undefined ? {} : { indices: asset.indices }),
    ...(isMeshTopology(firstTopo) ? { topology: firstTopo } : {}),
    ...(submeshes === undefined ? {} : { submeshes }),
    ...(aabb !== undefined && aabb.length >= 6
      ? {
          boundsMin: [aabb[0] ?? -1, aabb[1] ?? -1, aabb[2] ?? -1] as const,
          boundsMax: [aabb[3] ?? 1, aabb[4] ?? 1, aabb[5] ?? 1] as const,
        }
      : {}),
  };
}

function extractMeshDefaultMaterials(asset: MeshAsset): readonly (AssetHandle | undefined)[] {
  const slots = asset.materialSlots;
  if (slots === undefined || slots.length === 0) return [];
  const submeshes = asset.submeshes;
  if (submeshes !== undefined && submeshes.length > 0) {
    const out: (AssetHandle | undefined)[] = new Array(submeshes.length);
    for (let i = 0; i < submeshes.length; i++) {
      const slotIdx = submeshes[i]?.materialSlot ?? i;
      const def = slots[slotIdx]?.defaultMaterial;
      out[i] = typeof def === 'number' && def > 0 ? (def as unknown as AssetHandle) : undefined;
    }
    return out;
  }
  const out: (AssetHandle | undefined)[] = [];
  for (let i = 0; i < slots.length; i++) {
    const def = slots[i]?.defaultMaterial;
    out.push(typeof def === 'number' && def > 0 ? (def as unknown as AssetHandle) : undefined);
  }
  return out;
}

function extractPhysicalMaterialFields(
  values: Readonly<Record<string, MaterialValue | null | undefined>>,
): Partial<KernelStandardMaterialInput> {
  const clearcoat = extractScalar(values.clearcoat, 0);
  const clearcoatRoughness = extractScalar(values.clearcoatRoughness, 0);
  const sheenColor = extractColor3(values.sheenColor, [0, 0, 0]);
  const hasSheen = sheenColor[0] > 0 || sheenColor[1] > 0 || sheenColor[2] > 0;
  const sheenRoughness = extractScalar(values.sheenRoughness, 1);
  const ior = extractScalar(values.ior, 1.5);
  const transmission = extractScalar(values.transmission, 0);
  const anisotropy = extractScalar(values.anisotropyStrength ?? values.anisotropy, 0);
  const anisotropyRotation = extractScalar(values.anisotropyRotation, 0);
  const specularIntensity = extractScalar(values.specular ?? values.specularIntensity, 1);
  const envMapIntensity = extractScalar(values.envMapIntensity, 1);
  return {
    ...(clearcoat > 0 ? { clearcoat, clearcoatRoughness } : {}),
    ...(hasSheen ? { sheen: 1, sheenColor, sheenRoughness } : {}),
    ...(ior !== 1.5 ? { ior } : {}),
    ...(transmission > 0 ? { transmission } : {}),
    ...(anisotropy > 0 ? { anisotropy, anisotropyRotation } : {}),
    ...(specularIntensity !== 1 ? { specularIntensity } : {}),
    ...(envMapIntensity !== 1 ? { envMapIntensity } : {}),
    ...(extractScalar(values.alphaHash, 0) > 0.5 ? { alphaHash: true } : {}),
    ...(extractScalar(values.alphaToCoverage, 0) > 0.5 ? { alphaToCoverage: true } : {}),
    ...(extractScalar(values.vertexColors, 1) > 0.5 ? { vertexColors: true } : {}),
  };
}

function materialRenderStateChanged(
  prev: KernelStandardMaterialInput,
  next: KernelStandardMaterialInput,
): boolean {
  return (
    prev.transparent !== next.transparent ||
    prev.alphaMode !== next.alphaMode ||
    prev.additive !== next.additive ||
    prev.queue !== next.queue ||
    prev.doubleSided !== next.doubleSided ||
    prev.cullMode !== next.cullMode ||
    prev.depthWrite !== next.depthWrite ||
    prev.depthTest !== next.depthTest ||
    prev.premultipliedAlpha !== next.premultipliedAlpha ||
    prev.noBlending !== next.noBlending ||
    prev.primitiveTopology !== next.primitiveTopology
  );
}

function materialBindingKeysChanged(
  prev: KernelStandardMaterialInput,
  next: KernelStandardMaterialInput,
): boolean {
  return (
    prev.unlit !== next.unlit ||
    prev.customShaderKey !== next.customShaderKey ||
    prev.customShadowShaderKey !== next.customShadowShaderKey ||
    prev.baseColorTextureKey !== next.baseColorTextureKey ||
    prev.normalTextureKey !== next.normalTextureKey ||
    prev.metallicRoughnessTextureKey !== next.metallicRoughnessTextureKey ||
    prev.emissiveTextureKey !== next.emissiveTextureKey ||
    prev.occlusionTextureKey !== next.occlusionTextureKey ||
    prev.samplerKey !== next.samplerKey
  );
}

function materialRequiresObjectRebind(
  prev: KernelStandardMaterialInput,
  next: KernelStandardMaterialInput,
): boolean {
  return materialRenderStateChanged(prev, next) || materialBindingKeysChanged(prev, next);
}

/**
 * Lazily mirrors `AssetRegistry` meshes, materials, and textures referenced by ECS entities
 * into a `KernelSceneSource`, tracking per-handle revisions so unchanged assets incur O(1) cost.
 */

interface DecodedKtx2Entry {
  readonly rev: number;
  readonly width: number;
  readonly height: number;
  readonly data: Uint8Array;
}

interface DecodedVideoPixels {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8Array;
  readonly stamp: number;
}

interface TrackedVideoTexture {
  readonly key: number;
  readonly handle: AssetHandle;
  uploadedStamp: number;
  pendingStamp: number;
  decoded: DecodedVideoPixels | undefined;
  hasPlaceholder: boolean;
  version: number;
  texKey: KernelResourceKey;
  readonly materialKeys: Set<number>;
}

function isWebCodecsVideoFrame(source: unknown): source is VideoFrame {
  return typeof VideoFrame !== 'undefined' && source instanceof VideoFrame;
}

function unpackStridedRgba(
  buf: Uint8Array,
  width: number,
  height: number,
  offset: number,
  stride: number,
): Uint8Array {
  if (stride === width * 4 && offset === 0 && buf.byteLength === width * height * 4) return buf;
  const tight = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const start = offset + y * stride;
    tight.set(buf.subarray(start, start + width * 4), y * width * 4);
  }
  return tight;
}

function convertNativePlanesToRgba(
  buf: Uint8Array,
  width: number,
  height: number,
  offset: number,
  stride: number,
  swapRB: boolean,
  opaqueA: boolean,
): Uint8Array {
  const tight = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const rowStart = offset + y * stride;
    const dstStart = y * width * 4;
    for (let x = 0; x < width; x++) {
      const si = rowStart + x * 4;
      const di = dstStart + x * 4;
      tight[di] = buf[swapRB ? si + 2 : si] ?? 0;
      tight[di + 1] = buf[si + 1] ?? 0;
      tight[di + 2] = buf[swapRB ? si : si + 2] ?? 0;
      tight[di + 3] = opaqueA ? 255 : (buf[si + 3] ?? 255);
    }
  }
  return tight;
}

async function copyVideoFrameRgba(
  cloned: VideoFrame,
  stamp: number,
): Promise<DecodedVideoPixels | undefined> {
  try {
    const width = Math.max(1, (cloned.displayWidth || cloned.codedWidth || 0) | 0);
    const height = Math.max(1, (cloned.displayHeight || cloned.codedHeight || 0) | 0);
    try {
      const buf = new Uint8Array(cloned.allocationSize({ format: 'RGBA' }));
      const layouts = await cloned.copyTo(buf, { format: 'RGBA' });
      const data = unpackStridedRgba(
        buf,
        width,
        height,
        layouts[0]?.offset ?? 0,
        layouts[0]?.stride ?? width * 4,
      );
      return { width, height, data, stamp };
    } catch {
      const fmt = cloned.format;
      if (fmt !== 'RGBA' && fmt !== 'RGBX' && fmt !== 'BGRA' && fmt !== 'BGRX') {
        return undefined;
      }
      const buf = new Uint8Array(cloned.allocationSize());
      const layouts = await cloned.copyTo(buf);
      const data = convertNativePlanesToRgba(
        buf,
        width,
        height,
        layouts[0]?.offset ?? 0,
        layouts[0]?.stride ?? width * 4,
        fmt === 'BGRA' || fmt === 'BGRX',
        fmt === 'RGBX' || fmt === 'BGRX',
      );
      return { width, height, data, stamp };
    }
  } catch {
    return undefined;
  } finally {
    cloned.close();
  }
}

function readHtmlVideoRgbaSync(source: unknown): DecodedVideoPixels | undefined {
  if (source === null || source === undefined || typeof OffscreenCanvas === 'undefined') {
    return undefined;
  }
  const s = source as {
    readonly videoWidth?: number;
    readonly videoHeight?: number;
    readonly currentTime?: number;
  };
  const width = (s.videoWidth ?? 0) | 0;
  const height = (s.videoHeight ?? 0) | 0;
  if (width <= 0 || height <= 0) return undefined;
  try {
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d');
    if (ctx === null) return undefined;
    ctx.drawImage(source as CanvasImageSource, 0, 0, width, height);
    const raw = ctx.getImageData(0, 0, width, height).data;
    const stamp =
      (s.currentTime ?? 0) * 1e6 + (raw[0] ?? 0) * 65536 + (raw[1] ?? 0) * 256 + (raw[2] ?? 0);
    return {
      width,
      height,
      data: new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength),
      stamp,
    };
  } catch {
    return undefined;
  }
}

export class EcsAssetSync {
  private readonly source: KernelSceneSource;
  private readonly customSurfaceSync = new EcsCustomSurfaceSync();
  private readonly materialVariantsSync = new EcsMaterialVariantsSync();
  private readonly gpuTextureSync: EcsGpuTextureSync | undefined;
  private readonly externalTextureSync: EcsExternalTextureSync | undefined;
  private readonly meshRevisions = new Map<number, number>();
  private readonly meshDefaultMaterials = new Map<number, readonly (AssetHandle | undefined)[]>();
  private readonly meshSubmeshCounts = new Map<number, number>();
  private readonly meshSkinnedFlags = new Map<number, boolean>();
  private readonly meshTopologies = new Map<number, KernelPrimitiveTopology>();
  private readonly meshLodChains = new Map<number, MeshLodChainMeta>();
  private readonly meshLocalAabbs = new Map<number, Float32Array>();
  private readonly materialRevisions = new Map<number, number>();
  private readonly materialIds = new Map<number, MaterialId>();
  private readonly lightFunctionMaterials = new Set<number>();
  private readonly materialBaseInputs = new Map<number, KernelStandardMaterialInput>();
  private readonly customParamMaterials = new Map<number, KernelResourceKey>();
  private readonly topologyVariants = new Map<string, KernelResourceKey>();
  private readonly materialTopologyVariantOwners = new Set<number>();
  private readonly replacedMaterialKeys = new Set<number>();
  private frameDirtyMaterials = 0;
  private readonly spriteMaterials = new Map<number, SpriteMaterialMeta>();
  private readonly spriteRegionVariants = new Map<string, KernelResourceKey>();
  private readonly transmissiveMaterials = new Set<number>();
  private readonly backdropCustomMaterials = new Set<number>();
  private readonly litMaterials = new Set<number>();
  private readonly stencilMaterialRefs = new Map<number, number>();
  private readonly scrollingMaterials = new Map<number, TextureUvScrollSpec>();
  private readonly samplerRevisions = new Map<number, number>();
  private readonly textureRevisions = new Map<number, number>();
  private readonly decodedKtx2 = new Map<number, DecodedKtx2Entry>();
  private readonly pendingKtx2 = new Set<string>();
  private readonly videoTextures = new Map<number, TrackedVideoTexture>();
  private currentWorld: World | undefined;
  private readonly canvasTextures = new Map<string, TrackedCanvasTexture>();
  private readonly manualMeshKeys = new Set<string>();
  private readonly manualMaterialKeys = new Set<string>();
  private readonly manualTextureKeys = new Set<string>();

  constructor(
    source: KernelSceneSource,
    gpuTextureSync?: EcsGpuTextureSync,
    externalTextureSync?: EcsExternalTextureSync,
  ) {
    this.source = source;
    this.gpuTextureSync = gpuTextureSync;
    this.externalTextureSync = externalTextureSync;
  }

  markManualMesh(key: KernelResourceKey): void {
    this.manualMeshKeys.add(String(key));
  }

  markManualMaterial(key: KernelResourceKey): void {
    this.manualMaterialKeys.add(String(key));
  }

  markManualTexture(key: KernelResourceKey): void {
    this.manualTextureKeys.add(String(key));
  }

  getMeshDefaultMaterials(meshKey: number): readonly (AssetHandle | undefined)[] | undefined {
    return this.meshDefaultMaterials.get(meshKey);
  }

  getMeshSubmeshCount(meshKey: number): number {
    return this.meshSubmeshCounts.get(meshKey) ?? 1;
  }

  isMeshSkinned(meshKey: number): boolean {
    return this.meshSkinnedFlags.get(meshKey) === true;
  }

  getMeshLodChain(meshKey: number): MeshLodChainMeta | undefined {
    return this.meshLodChains.get(meshKey);
  }

  getMeshLocalAabb(meshKey: number): Float32Array | undefined {
    return this.meshLocalAabbs.get(meshKey);
  }

  resolveMeshLodChain(world: World, meshKey: number): MeshLodChainMeta | undefined {
    const chain = this.meshLodChains.get(meshKey);
    if (chain === undefined) return undefined;
    const registry = getWorldAssetRegistry(world);
    if (registry === undefined) return chain;
    for (let i = 0; i < chain.levels.length; i++) {
      const lvl = chain.levels[i] as MeshLodChainLevel;
      if (lvl.meshKey !== undefined) continue;
      const lodHandle = resolveLodMeshHandle(world, registry, lvl.meshRef);
      if (lodHandle !== undefined) {
        this.ensureMesh(world, lodHandle);
        if (this.meshRevisions.has(Number(lodHandle))) {
          lvl.meshKey = Number(lodHandle);
        }
      }
    }
    return chain;
  }

  hasTransmissiveMaterials(): boolean {
    return this.transmissiveMaterials.size > 0;
  }

  hasUnlitOnlyMaterials(): boolean {
    return this.materialRevisions.size > 0 && this.litMaterials.size === 0;
  }

  getActiveStencilRef(): number | undefined {
    for (const ref of this.stencilMaterialRefs.values()) {
      return ref;
    }
    return undefined;
  }

  isSpriteMaterial(matKey: number): boolean {
    return this.spriteMaterials.has(matKey);
  }

  getSpritePivot(matKey: number): readonly [number, number] | undefined {
    const meta = this.spriteMaterials.get(matKey);
    return meta === undefined ? undefined : [meta.pivotX, meta.pivotY];
  }

  getSpriteNineSliceMeshKey(matKey: number): KernelResourceKey | undefined {
    return this.spriteMaterials.get(matKey)?.nineSliceMeshKey;
  }

  ensureSpriteRegionMaterial(
    baseMatKey: number,
    region: ArrayLike<number>,
  ): KernelResourceKey | undefined {
    const meta = this.spriteMaterials.get(baseMatKey);
    if (meta === undefined || region.length < 4) return undefined;
    const rx = Number(region[0] ?? 0);
    const ry = Number(region[1] ?? 0);
    const rw = Number(region[2] ?? 1);
    const rh = Number(region[3] ?? 1);
    const variantKey = `sprite_reg:${baseMatKey}:r${meta.revision}:${rx.toFixed(6)},${ry.toFixed(6)},${rw.toFixed(6)},${rh.toFixed(6)}`;
    const existing = this.spriteRegionVariants.get(variantKey);
    if (existing !== undefined) return existing;
    const uvTransform = computeSpriteUvTransform([rx, ry, rw, rh], meta.flipX, meta.flipY);
    const res = this.source.ensureMaterial({
      ...meta.baseInput,
      key: variantKey,
      uvTransform,
    });
    if (!res.ok) return undefined;
    this.spriteRegionVariants.set(variantKey, variantKey);
    return variantKey;
  }

  ensureTopologyMaterial(baseMatKey: number, meshKey: number): KernelResourceKey | undefined {
    const topo = this.meshTopologies.get(meshKey);
    if (topo !== 'line-list' && topo !== 'line-strip' && topo !== 'point-list') return undefined;
    const baseInput = this.materialBaseInputs.get(baseMatKey);
    if (baseInput === undefined) return undefined;
    const rev = this.materialRevisions.get(baseMatKey) ?? 0;
    const variantKey = `topo:${baseMatKey}:r${rev}:${topo}`;
    const existing = this.topologyVariants.get(variantKey);
    if (existing !== undefined) return existing;
    const res = this.source.ensureMaterial({
      ...baseInput,
      key: variantKey,
      primitiveTopology: topo,
    });
    if (!res.ok) return undefined;
    this.topologyVariants.set(variantKey, variantKey);
    this.materialTopologyVariantOwners.add(baseMatKey);
    return variantKey;
  }

  beginFrame(): void {
    this.frameDirtyMaterials = 0;
  }

  getMaterialSyncStats(): {
    readonly trackedMaterials: number;
    readonly dirtyMaterials: number;
  } {
    return {
      trackedMaterials: this.materialRevisions.size,
      dirtyMaterials: this.frameDirtyMaterials,
    };
  }

  isMaterialReplaced(key: number): boolean {
    return this.replacedMaterialKeys.has(key);
  }

  consumeReplacedMaterialKeys(): ReadonlySet<number> | undefined {
    if (this.replacedMaterialKeys.size === 0) return undefined;
    const copy = new Set(this.replacedMaterialKeys);
    this.replacedMaterialKeys.clear();
    return copy;
  }

  ensureSyntheticMesh(key: KernelResourceKey, asset: MeshAsset): boolean {
    const meshInput = buildMeshInput(key, asset);
    return this.source.ensureMesh(meshInput).ok;
  }

  replaceSyntheticMesh(key: KernelResourceKey, asset: MeshAsset): boolean {
    this.source.removeMesh(key);
    const meshInput = buildMeshInput(key, asset);
    return this.source.ensureMesh(meshInput).ok;
  }

  removeSyntheticMesh(key: KernelResourceKey): void {
    this.source.removeMesh(key);
  }

  private resolveWorldVideoFrame(handle: AssetHandle): unknown {
    const w = this.currentWorld;
    if (w === undefined) return undefined;
    const clip = handle as AssetHandle<'video'>;
    if (w.hasResource(VIDEO_SOURCE_PROVIDER_KEY)) {
      const direct = w.getResource(VIDEO_SOURCE_PROVIDER_KEY).getSource(0 as never, clip);
      if (direct !== undefined) return direct;
    }
    const raw = (
      w as unknown as {
        readonly resources?: ReadonlyMap<
          { readonly name?: string },
          { getSource?: (e: unknown, c: unknown) => unknown }
        >;
      }
    ).resources;
    if (raw === undefined) return undefined;
    let found: unknown;
    for (const [k, v] of raw) {
      if (k?.name === 'VideoSourceProvider' && typeof v?.getSource === 'function') {
        const candidate = v.getSource(0 as never, clip);
        if (candidate !== undefined) found = candidate;
      }
    }
    return found;
  }

  private scheduleVideoFrameDecode(tracked: TrackedVideoTexture, frame: VideoFrame): void {
    const stamp = frame.timestamp ?? 0;
    if (tracked.uploadedStamp === stamp || tracked.pendingStamp === stamp) return;
    if (tracked.decoded?.stamp === stamp) return;
    let cloned: VideoFrame;
    try {
      cloned = frame.clone();
    } catch {
      return;
    }
    tracked.pendingStamp = stamp;
    void copyVideoFrameRgba(cloned, stamp).then((decoded) => {
      if (tracked.pendingStamp === stamp) tracked.pendingStamp = Number.NaN;
      if (decoded !== undefined) tracked.decoded = decoded;
    });
  }

  private uploadDecodedVideoPixels(
    tracked: TrackedVideoTexture,
    pixels: DecodedVideoPixels,
  ): KernelResourceKey | undefined {
    if (tracked.uploadedStamp === pixels.stamp) return tracked.texKey;
    if (!Number.isNaN(tracked.uploadedStamp) || tracked.hasPlaceholder) {
      this.source.removeTexture(tracked.texKey);
    }
    tracked.version += 1;
    tracked.texKey = `video:${tracked.key}:v${tracked.version}`;
    const res = this.source.ensureTexture({
      key: tracked.texKey,
      width: pixels.width,
      height: pixels.height,
      data: pixels.data,
      format: 'rgba8unorm-srgb',
      srgb: true,
    });
    if (!res.ok) return undefined;
    tracked.uploadedStamp = pixels.stamp;
    tracked.hasPlaceholder = false;
    return tracked.texKey;
  }

  private ensureVideoTexture(key: number, handle: AssetHandle): KernelResourceKey | undefined {
    let tracked = this.videoTextures.get(key);
    if (tracked === undefined) {
      tracked = {
        key,
        handle,
        uploadedStamp: Number.NaN,
        pendingStamp: Number.NaN,
        decoded: undefined,
        hasPlaceholder: false,
        version: 0,
        texKey: `video:${key}:v0`,
        materialKeys: new Set(),
      };
      this.videoTextures.set(key, tracked);
    }
    const source = this.resolveWorldVideoFrame(handle);
    if (isWebCodecsVideoFrame(source)) {
      this.scheduleVideoFrameDecode(tracked, source);
    } else {
      const syncPixels = readHtmlVideoRgbaSync(source);
      if (syncPixels !== undefined) tracked.decoded = syncPixels;
    }
    if (tracked.decoded !== undefined) {
      return this.uploadDecodedVideoPixels(tracked, tracked.decoded);
    }
    if (!tracked.hasPlaceholder && Number.isNaN(tracked.uploadedStamp)) {
      const res = this.source.ensureTexture({
        key: tracked.texKey,
        width: 1,
        height: 1,
        data: new Uint8Array([255, 255, 255, 255]),
        format: 'rgba8unorm-srgb',
        srgb: true,
      });
      if (res.ok) tracked.hasPlaceholder = true;
    }
    return tracked.hasPlaceholder || !Number.isNaN(tracked.uploadedStamp)
      ? tracked.texKey
      : undefined;
  }

  private ensureEncodedKtx2Texture(
    key: number,
    rev: number,
    asset: TextureAsset,
  ): number | undefined {
    const cached = this.decodedKtx2.get(key);
    if (cached !== undefined && cached.rev === rev) {
      this.source.removeTexture(key);
      const res = this.source.ensureTexture({
        key,
        width: cached.width,
        height: cached.height,
        data: cached.data,
        format: asset.colorSpace === 'srgb' ? 'rgba8unorm-srgb' : 'rgba8unorm',
        srgb: asset.colorSpace === 'srgb',
      });
      if (res.ok) {
        this.textureRevisions.set(key, rev);
        return key;
      }
      return undefined;
    }
    const jobKey = `${key}:${rev}`;
    if (!this.pendingKtx2.has(jobKey)) {
      this.pendingKtx2.add(jobKey);
      const bytes = asset.data.slice();
      void (async () => {
        try {
          const parsed = parseKtx2(bytes);
          const decoded = parsed.ok
            ? await transcodeKtx2(parsed.value, 'rgba8unorm')
            : await transcodeBasis(bytes, 'rgba8unorm');
          const mip0 = decoded.ok ? decoded.value.mips[0] : undefined;
          if (mip0 !== undefined) {
            this.decodedKtx2.set(key, {
              rev,
              width: mip0.width,
              height: mip0.height,
              data: new Uint8Array(mip0.data),
            });
            this.textureRevisions.delete(key);
            for (const matKey of this.materialRevisions.keys()) {
              this.materialRevisions.set(matKey, -1);
            }
          }
        } finally {
          this.pendingKtx2.delete(jobKey);
        }
      })();
    }
    if (!this.textureRevisions.has(key)) {
      this.source.ensureTexture({
        key,
        width: 1,
        height: 1,
        data: new Uint8Array([255, 255, 255, 255]),
        format: 'rgba8unorm-srgb',
        srgb: true,
      });
    }
    return key;
  }

  private refreshVideoTextures(world: World): void {
    for (const tracked of this.videoTextures.values()) {
      const prev = tracked.uploadedStamp;
      this.ensureVideoTexture(tracked.key, tracked.handle);
      if (tracked.uploadedStamp !== prev) {
        for (const matKey of tracked.materialKeys) {
          this.invalidateTrackedMaterial(world, matKey);
        }
      }
    }
  }

  /**
   * Pack a mesh asset into the kernel's 12-float layout without uploading it.
   * Returns undefined for skinned or vertex-colored meshes, whose layout differs.
   */
  packStaticMeshVertices(asset: MeshAsset): Float32Array | undefined {
    const built = buildKernelVerticesFromMeshAsset(asset);
    return built.skinned || built.hasVertexColors ? undefined : built.vertices;
  }

  /** Create or replace a per-entity mesh that shares `asset`'s indices and submeshes but owns `vertices`. */
  replaceDynamicMesh(
    key: KernelResourceKey,
    asset: MeshAsset,
    vertices: Float32Array,
    bounds: ArrayLike<number>,
  ): boolean {
    this.source.removeMesh(key);
    const input = buildMeshInput(key, asset);
    return this.source.ensureMesh({
      ...input,
      vertices,
      skinned: undefined,
      boundsMin: [bounds[0] ?? -1, bounds[1] ?? -1, bounds[2] ?? -1],
      boundsMax: [bounds[3] ?? 1, bounds[4] ?? 1, bounds[5] ?? 1],
    }).ok;
  }

  /** Rewrite a dynamic mesh's vertices in place. False when the mesh is missing or the backend rejects it. */
  updateDynamicMeshVertices(
    key: KernelResourceKey,
    vertices: Float32Array,
    bounds: ArrayLike<number>,
  ): boolean {
    const res = this.source.updateMeshVertices(key, vertices, {
      boundsMin: [bounds[0] ?? -1, bounds[1] ?? -1, bounds[2] ?? -1],
      boundsMax: [bounds[3] ?? 1, bounds[4] ?? 1, bounds[5] ?? 1],
    });
    return res.ok && res.value;
  }

  ensureTextureHandle(world: World, handle: AssetHandle): KernelResourceKey | undefined {
    this.currentWorld = world;
    const registry = getWorldAssetRegistry(world);
    if (registry === undefined) return undefined;
    return this.ensureTexture(registry, handle);
  }

  ensureMesh(world: World, handle: AssetHandle): boolean {
    const key = Number(handle);
    if (key <= 0) return false;
    // Preserve caller-supplied manual overrides registered via `host.registerMesh`.
    if (this.manualMeshKeys.has(String(key))) return false;
    const registry = getWorldAssetRegistry(world);
    if (registry === undefined) return false;
    const prevRev = this.meshRevisions.get(key);
    const revRes = registry.revision(handle);
    if (!revRes.ok) {
      if (prevRev === undefined) this.meshRevisions.set(key, -1);
      return false;
    }
    const rev = revRes.value;
    if (prevRev === rev) return false;

    const asset = readSnapshotAsset<MeshAsset>(registry, handle);
    if (asset === undefined || asset.kind !== 'mesh') {
      if (prevRev === undefined) this.meshRevisions.set(key, -1);
      return false;
    }
    if (prevRev !== undefined && prevRev >= 0) {
      // `KernelStandardSceneRenderer.ensureMesh` returns early on existing keys;
      // remove the stale GPU mesh first so `AssetRegistry.replace()` uploads new geometry.
      this.source.removeMesh(key);
    }
    const meshInput = buildMeshInput(key, asset);
    const res = this.source.ensureMesh(meshInput);
    if (res.ok) {
      this.meshRevisions.set(key, rev);
      this.meshDefaultMaterials.set(key, extractMeshDefaultMaterials(asset));
      this.meshSubmeshCounts.set(key, Math.max(1, asset.submeshes?.length ?? 1));
      this.meshSkinnedFlags.set(key, meshInput.skinned === true);
      if (meshInput.topology !== undefined) this.meshTopologies.set(key, meshInput.topology);
      else this.meshTopologies.delete(key);
      this.meshLocalAabbs.set(
        key,
        computeLocalAabb(asset, meshInput.vertices, meshInput.skinned === true),
      );
      this.syncMeshLodChain(world, registry, key, asset, meshInput);
      return prevRev !== undefined;
    }
    return false;
  }

  private syncMeshLodChain(
    world: World,
    registry: AssetRegistryLike,
    key: number,
    asset: MeshAsset,
    meshInput: KernelStandardMeshInput,
  ): void {
    const lods = asset.lods;
    if (lods === undefined || lods.length === 0) {
      this.meshLodChains.delete(key);
      return;
    }
    const levels: MeshLodChainLevel[] = [];
    for (let i = 0; i < lods.length; i++) {
      const lod = lods[i];
      if (lod === undefined) continue;
      const lodHandle = resolveLodMeshHandle(world, registry, lod.mesh);
      let lodKey: number | undefined;
      if (lodHandle !== undefined && Number(lodHandle) !== key) {
        this.ensureMesh(world, lodHandle);
        if (this.meshRevisions.has(Number(lodHandle))) {
          lodKey = Number(lodHandle);
        }
      }
      levels.push({ screenSize: lod.screenSize, meshRef: lod.mesh, meshKey: lodKey });
    }
    this.meshLodChains.set(key, {
      localAabb: computeLocalAabb(asset, meshInput.vertices, meshInput.skinned === true),
      hysteresis: asset.lodHysteresis ?? 0.08,
      levels,
    });
  }

  private uploadStaticTextureAsset(
    key: number,
    rev: number,
    prevRev: number | undefined,
    asset: TextureAsset,
  ): number | undefined {
    if (asset.encoding !== undefined) {
      return this.ensureEncodedKtx2Texture(key, rev, asset);
    }
    const meta = resolveTextureShape(asset);
    if (meta === undefined) return undefined;
    if (prevRev !== undefined) {
      this.source.removeTexture(key);
    }
    const res = this.source.ensureTexture({
      key,
      width: meta.width,
      height: meta.height,
      data: asset.data,
      format: asset.format,
      srgb: asset.colorSpace === 'srgb',
      ...(meta.is3d ? { dimension: '3d' as const } : {}),
      ...(meta.layerCount === undefined ? {} : { arrayLayerCount: meta.layerCount }),
      ...(meta.isCube ? { textureBindingViewDimension: 'cube' as const } : {}),
      ...(meta.isCube && asset.mips.kind === 'packed'
        ? { mipLevelCount: asset.mips.levelCount }
        : {}),
      ...(meta.isCube && asset.mips.kind === 'generate' ? { generateMips: true } : {}),
    });
    if (res.ok) {
      this.textureRevisions.set(key, rev);
      return key;
    }
    return undefined;
  }

  ensureTexture(registry: AssetRegistryLike, handle: AssetHandle): KernelResourceKey | undefined {
    const key = Number(handle);
    if (key <= 0) return undefined;
    if (this.manualTextureKeys.has(String(key))) return key;
    const revRes = registry.revision(handle);
    if (!revRes.ok) return undefined;
    const rev = revRes.value;
    const prevRev = this.textureRevisions.get(key);
    if (prevRev === rev) return key;

    const asset = readSnapshotAsset<TextureAsset | GpuTextureAsset>(registry, handle);
    if (asset === undefined) return undefined;
    if (asset.kind === 'gpu-texture') {
      return this.gpuTextureSync?.ensureGeneratedTexture(registry, handle, asset);
    }
    if ((asset as { readonly kind?: string }).kind === 'video') {
      return this.ensureVideoTexture(key, handle);
    }
    if (asset.kind !== 'texture') return undefined;
    return this.uploadStaticTextureAsset(key, rev, prevRev, asset);
  }

  private ensureCanvasTexture(
    canvasSource: CanvasTextureSource,
    materialKey: number,
  ): KernelResourceKey | undefined {
    const state = canvasTextureState(canvasSource);
    if (state === undefined) return undefined;
    let tracked = this.canvasTextures.get(canvasSource.owner);
    if (tracked === undefined) {
      tracked = { key: '', source: canvasSource, version: -1, materialKeys: new Set() };
      this.canvasTextures.set(canvasSource.owner, tracked);
    }
    tracked.materialKeys.add(materialKey);
    if (tracked.version === state.version && tracked.key.length > 0) return tracked.key;
    const pixels = readCanvasPixelsRgba(state.canvas, state.flipY);
    if (pixels === undefined) return undefined;
    if (tracked.key.length > 0) {
      this.source.removeTexture(tracked.key);
    }
    const nextKey = `canvas:${canvasSource.owner}:v${state.version}`;
    const res = this.source.ensureTexture({
      key: nextKey,
      width: pixels.width,
      height: pixels.height,
      data: pixels.data,
      format: 'rgba8unorm-srgb',
      srgb: true,
    });
    if (!res.ok) return undefined;
    tracked.version = state.version;
    (tracked as { key: string }).key = nextKey;
    return nextKey;
  }

  private renderTargetTextureResolver:
    | ((target: object) => KernelResourceKey | undefined)
    | undefined;
  private fallbackShaderRegistry: ShaderSourceProviderLike | undefined;
  private frameElapsedSeconds: number | undefined;

  setRenderTargetTextureResolver(
    resolver: ((target: object) => KernelResourceKey | undefined) | undefined,
  ): void {
    this.renderTargetTextureResolver = resolver;
  }

  setFallbackShaderRegistry(registry: ShaderSourceProviderLike | undefined): void {
    this.fallbackShaderRegistry = registry;
  }

  setFrameElapsedSeconds(seconds: number | undefined): void {
    this.frameElapsedSeconds =
      typeof seconds === 'number' && Number.isFinite(seconds) ? seconds : undefined;
  }

  private resolveElapsedSeconds(world: World): number {
    return this.frameElapsedSeconds ?? readWorldElapsedSeconds(world);
  }

  resolveMaterialTexture(
    registry: AssetRegistryLike,
    val: MaterialValue | null | undefined,
    materialKey: number,
  ): KernelResourceKey | undefined {
    const h = extractTextureHandle(val);
    if (h !== undefined) {
      const tk = this.ensureTexture(registry, h);
      this.videoTextures.get(Number(h))?.materialKeys.add(materialKey);
      return tk;
    }
    if (val !== null && val !== undefined && typeof val === 'object' && 'source' in val) {
      const src = (val as { readonly source?: unknown }).source;
      const rtBinding = resolveRenderTargetMaterialSource(src as never);
      if (rtBinding !== undefined && this.renderTargetTextureResolver !== undefined) {
        return this.renderTargetTextureResolver(rtBinding.target);
      }
    }
    const canvasSource = extractCanvasTextureSource(val);
    if (canvasSource !== undefined) return this.ensureCanvasTexture(canvasSource, materialKey);
    const extSource = extractExternalTextureSource(val);
    return extSource === undefined
      ? undefined
      : this.externalTextureSync?.ensureOrdinaryTexture(extSource, materialKey);
  }

  private recordMaterialStencil(key: number, asset: MaterialAsset): boolean {
    const stencilMeta = extractMaterialStencilMeta(asset);
    if (stencilMeta !== undefined) {
      this.stencilMaterialRefs.set(key, stencilMeta.stencilRef);
      return stencilMeta.isTestOverlay;
    }
    this.stencilMaterialRefs.delete(key);
    return false;
  }

  private ensureSamplerHandle(
    registry: AssetRegistryLike,
    handle: AssetHandle,
  ): KernelResourceKey | undefined {
    const key = Number(handle);
    if (key <= 0) return undefined;
    const revRes = registry.revision(handle);
    if (!revRes.ok) return undefined;
    const rev = revRes.value;
    const samplerKey = `sampler:${key}`;
    const prevRev = this.samplerRevisions.get(key);
    if (prevRev === rev) return samplerKey;
    const asset = readSnapshotAsset<SamplerAsset>(registry, handle);
    if (asset === undefined || asset.kind !== 'sampler') return undefined;
    if (prevRev !== undefined) this.source.removeSampler(samplerKey);
    const desc: KernelSamplerDesc = {
      ...(asset.magFilter === undefined ? {} : { magFilter: asset.magFilter }),
      ...(asset.minFilter === undefined ? {} : { minFilter: asset.minFilter }),
      ...(asset.mipmapFilter === undefined ? {} : { mipmapFilter: asset.mipmapFilter }),
      ...(asset.addressModeU === undefined ? {} : { addressModeU: asset.addressModeU }),
      ...(asset.addressModeV === undefined ? {} : { addressModeV: asset.addressModeV }),
      ...(asset.addressModeW === undefined ? {} : { addressModeW: asset.addressModeW }),
      ...(asset.compare === undefined ? {} : { compare: asset.compare }),
      ...(asset.maxAnisotropy === undefined ? {} : { maxAnisotropy: asset.maxAnisotropy }),
    };
    const res = this.source.ensureSampler(samplerKey, desc);
    if (!res.ok) return undefined;
    this.samplerRevisions.set(key, rev);
    return samplerKey;
  }

  private resolveMaterialSampler(
    registry: AssetRegistryLike,
    values: Readonly<Record<string, MaterialValue | null | undefined>>,
  ): KernelResourceKey | undefined {
    const h =
      extractSamplerHandle(values.baseColorTexture) ??
      extractSamplerHandle(values.texture) ??
      extractSamplerHandle(values.displacementTexture) ??
      extractSamplerHandle(values.normalTexture) ??
      extractSamplerHandle(values.metallicRoughnessTexture) ??
      extractSamplerHandle(values.occlusionTexture);
    return h === undefined ? undefined : this.ensureSamplerHandle(registry, h);
  }

  private resolveCustomSurfaceExtraFields(
    key: number,
    values: Readonly<Record<string, MaterialValue | null | undefined>>,
    flags: ReturnType<typeof resolveMaterialRenderFlags>,
    asset: MaterialAsset,
    registry: AssetRegistryLike,
    elapsedSeconds: number,
  ): Partial<KernelStandardMaterialInput> {
    const cookedArtifactKey = resolveSinglePassCookedArtifactKey(registry, key, asset);
    const customSurface =
      this.materialVariantsSync.resolve(this.source, asset, flags.unlit) ??
      this.customSurfaceSync.resolve(
        this.source,
        asset,
        registry.shaderRegistry,
        this.fallbackShaderRegistry,
        cookedArtifactKey,
        elapsedSeconds,
      );
    if (customSurface === undefined) {
      this.backdropCustomMaterials.delete(key);
      return {};
    }
    const requiresBackdrop =
      'requiresSceneBackdrop' in customSurface && customSurface.requiresSceneBackdrop === true;
    if (requiresBackdrop) this.backdropCustomMaterials.add(key);
    else this.backdropCustomMaterials.delete(key);

    const customTextureBindings =
      'customTextureParams' in customSurface
        ? customSurface.customTextureParams?.map((p) => {
            const texKey = this.resolveMaterialTexture(registry, values[p.name], key);
            return {
              binding: p.binding,
              kind: 'texture' as const,
              ...(texKey === undefined ? {} : { textureKey: texKey }),
              ...(p.cubeView === true ? { cubeView: true } : {}),
            };
          })
        : undefined;
    const blendOverride = requiresBackdrop
      ? { transparent: true, alphaMode: 'blend' as const, noBlending: false }
      : customSurface.preserveAuthoredAlpha === true && !flags.transparent
        ? { noBlending: true }
        : {};
    return {
      customShaderKey: customSurface.customShaderKey,
      extraParams: customSurface.extraParams,
      ...(customSurface.skinned === true ? { skinned: true } : {}),
      ...blendOverride,
      ...(customTextureBindings === undefined ? {} : { customBindings: customTextureBindings }),
    };
  }

  private buildMaterialExtraFields(
    key: number,
    values: Readonly<Record<string, MaterialValue | null | undefined>>,
    flags: ReturnType<typeof resolveMaterialRenderFlags>,
    asset: MaterialAsset,
    registry: AssetRegistryLike,
    elapsedSeconds: number,
  ): Partial<KernelStandardMaterialInput> {
    const { normalScale, normalScaleY } = extractNormalScalePair(values.normalScale);
    const primaryTex = primaryUvTextureCandidate(values);
    const scrollSpec = extractTextureUvScrollSpec(primaryTex);
    if (scrollSpec !== undefined) this.scrollingMaterials.set(key, scrollSpec);
    else this.scrollingMaterials.delete(key);
    const uvTransform =
      scrollSpec !== undefined
        ? computeScrolledUvTransform(scrollSpec, elapsedSeconds)
        : extractTextureUvTransform(primaryTex);
    const samplerKey = this.resolveMaterialSampler(registry, values);
    return {
      normalScale,
      ...(flags.additive ? { additive: true } : {}),
      ...(normalScaleY === undefined ? {} : { normalScaleY }),
      ...(uvTransform === undefined ? {} : { uvTransform }),
      ...(samplerKey === undefined ? {} : { samplerKey }),
      ...this.resolveCustomSurfaceExtraFields(key, values, flags, asset, registry, elapsedSeconds),
    };
  }

  private resolveExternalSlotOverride(
    asset: MaterialAsset,
  ): Partial<KernelStandardMaterialInput> | undefined {
    if (this.externalTextureSync === undefined) return undefined;
    const extSource = findExternalTextureParamSource(asset);
    if (extSource === undefined) return undefined;
    const binding = this.externalTextureSync.ensureExternalSlotBinding(extSource);
    if (binding === undefined) return undefined;
    return {
      unlit: true,
      doubleSided: true,
      cullMode: 'none',
      fog: false,
      customShaderKey: binding.customShaderKey,
      customBindings: binding.customBindings,
    };
  }

  private classifyMaterialAlphaState(
    asset: MaterialAsset,
    alphaModeNum: number,
    alphaCutoffVal: number,
    flagsTransparent: boolean,
    isStencilOverlay: boolean,
    baseAlpha: number,
  ): {
    readonly transparent: boolean;
    readonly alphaMode: 'opaque' | 'mask' | 'blend';
    readonly alphaCutoff: number | undefined;
    readonly preserveAuthoredAlpha: boolean;
  } {
    const hasExplicitPasses =
      'passes' in asset && Array.isArray(asset.passes) && asset.passes.length > 0;
    const isMasked = alphaModeNum === 1 || alphaCutoffVal > 0;
    const transparent =
      alphaModeNum === 2 ||
      flagsTransparent ||
      (!hasExplicitPasses && baseAlpha < 0.999) ||
      isStencilOverlay;
    return {
      transparent,
      alphaMode: isMasked ? 'mask' : transparent ? 'blend' : 'opaque',
      alphaCutoff: isMasked ? alphaCutoffVal : undefined,
      preserveAuthoredAlpha: !transparent && !isMasked && hasExplicitPasses && baseAlpha < 0.999,
    };
  }

  private buildMaterialInput(
    key: number,
    asset: MaterialAsset,
    registry: AssetRegistryLike,
    elapsedSeconds: number,
  ): KernelStandardMaterialInput {
    const values = normalizeMaterialValuesToLinear(asset);
    const flags = resolveMaterialRenderFlags(asset);
    const rawBaseColor = extractColor4(values.baseColor, [1, 1, 1, 1]);
    const baseColor = unpremultiplyBaseColor(rawBaseColor, flags.premultiplied);
    const emissiveRaw = extractColor3(values.emissive, [0, 0, 0]);
    const emissiveGain = extractScalar(values.emissiveIntensity, 1);
    const alphaCutoffVal = extractScalar(values.alphaCutoff, 0);
    const alphaModeNum = extractScalar(values.alphaMode, 0);
    const resolveTex = (val: MaterialValue | null | undefined): KernelResourceKey | undefined =>
      this.resolveMaterialTexture(registry, val, key);
    const isStencilOverlay = this.recordMaterialStencil(key, asset);
    const alphaState = this.classifyMaterialAlphaState(
      asset,
      alphaModeNum,
      alphaCutoffVal,
      flags.transparent,
      isStencilOverlay,
      baseColor[3],
    );
    const mrVal =
      values.metallicRoughnessTexture ?? values.roughnessTexture ?? values.metallicTexture;
    const physical = extractPhysicalMaterialFields(values);
    const transmissive = (physical.transmission ?? 0) > 0;
    const extraState =
      this.resolveExternalSlotOverride(asset) ??
      this.buildMaterialExtraFields(key, values, flags, asset, registry, elapsedSeconds);
    return {
      key,
      baseColor,
      metallic: extractScalar(values.metallic, 0),
      roughness: extractScalar(values.roughness, 0.5),
      emissive: [
        emissiveRaw[0] * emissiveGain,
        emissiveRaw[1] * emissiveGain,
        emissiveRaw[2] * emissiveGain,
      ],
      occlusionStrength: extractScalar(values.occlusionStrength, 1),
      ...buildMaterialRenderStateFields(flags),
      ...(alphaState.preserveAuthoredAlpha || (transmissive && !alphaState.transparent)
        ? { noBlending: true }
        : {}),
      ...(transmissive ? { queue: Math.max(flags.queue ?? 0, RenderQueue.Transparent) } : {}),
      transparent: alphaState.transparent || transmissive,
      alphaMode: alphaState.alphaMode,
      alphaCutoff: alphaState.alphaCutoff,
      flatShading: extractScalar(values.flatShading, 0) > 0.5,
      ...extraState,
      ...physical,
      baseColorTextureKey: resolveTex(values.baseColorTexture),
      normalTextureKey: resolveTex(values.normalTexture),
      metallicRoughnessTextureKey: resolveTex(mrVal),
      emissiveTextureKey: resolveTex(values.emissiveTexture),
      occlusionTextureKey: resolveTex(
        values.occlusionTexture ??
          values.displacementTexture ??
          values.heightTexture ??
          values.diffuseTransmissionTexture,
      ),
    };
  }

  private prepareSpriteNineSliceAndTileMetrics(
    key: number,
    rev: number,
    values: Readonly<Record<string, MaterialValue | null | undefined>>,
    pivotAndSize: readonly [number, number, number, number],
    registry: AssetRegistryLike,
  ): KernelResourceKey | undefined {
    const slicesAndMode = extractSpriteSlicesAndMode(values);
    const isTileSprite =
      (slicesAndMode !== undefined && slicesAndMode[3] < 0) ||
      extractScalar(values.sliceMode, 0) !== 0;
    if (isTileSprite) {
      const smpHandle =
        extractSamplerHandle(values.baseColorTexture) ?? extractSamplerHandle(values.texture);
      const smpAsset =
        smpHandle === undefined ? undefined : readSnapshotAsset<SamplerAsset>(registry, smpHandle);
      if (
        smpAsset?.kind === 'sampler' &&
        (smpAsset.addressModeU !== 'repeat' || smpAsset.addressModeV !== 'repeat')
      ) {
        registry._getMetrics?.()?.increment('nineslice.tile-needs-repeat-sampler');
      }
    }
    if (slicesAndMode === undefined) return undefined;
    const candidateKey = `sprite_9slice:${key}:r${rev}:${slicesAndMode.map((v) => v.toFixed(4)).join(',')}`;
    const meshRes = this.source.ensureMesh(
      buildSpriteNineSliceMeshInput(candidateKey, slicesAndMode, pivotAndSize[0], pivotAndSize[1]),
    );
    return meshRes.ok ? candidateKey : undefined;
  }

  private buildSpriteBaseMaterialInput(
    key: number,
    asset: MaterialAsset,
    values: Readonly<Record<string, MaterialValue | null | undefined>>,
    flipX: boolean,
    flipY: boolean,
    registry: AssetRegistryLike,
  ): KernelStandardMaterialInput {
    const flags = resolveMaterialRenderFlags(asset);
    const baseColor = extractColor4(values.colorTint ?? values.baseColor, [1, 1, 1, 1]);
    const region = extractVec4(values.region, [0, 0, 1, 1]);
    const texVal = values.baseColorTexture ?? values.texture;
    const baseColorTextureKey = this.resolveMaterialTexture(registry, texVal, key);
    const samplerKey = this.resolveMaterialSampler(registry, values);
    const hasExplicitPasses =
      'passes' in asset && Array.isArray(asset.passes) && asset.passes.length > 0;
    const transparent =
      flags.transparent ||
      (!hasExplicitPasses && (baseColor[3] < 0.999 || baseColorTextureKey !== undefined));
    const isLitSprite = isSpriteLitMaterialAsset(asset);
    const spriteLitKey = isLitSprite
      ? this.customSurfaceSync.ensureSpriteLitShader(this.source)
      : undefined;
    return {
      key,
      baseColor,
      metallic: 0,
      roughness: 1,
      unlit: !isLitSprite,
      doubleSided: true,
      cullMode: 'none',
      transparent,
      alphaMode: transparent ? 'blend' : 'opaque',
      depthWrite: flags.depthWrite ?? !transparent,
      ...(flags.noBlending === undefined ? {} : { noBlending: flags.noBlending }),
      ...(flags.queue === undefined ? {} : { queue: flags.queue }),
      fog: false,
      uvTransform: computeSpriteUvTransform(region, flipX, flipY),
      ...(samplerKey === undefined ? {} : { samplerKey }),
      ...(spriteLitKey === undefined ? {} : { customShaderKey: spriteLitKey }),
      baseColorTextureKey,
    };
  }

  private buildSpriteMaterialInput(
    key: number,
    rev: number,
    asset: MaterialAsset,
    registry: AssetRegistryLike,
  ): { readonly input: KernelStandardMaterialInput; readonly meta: SpriteMaterialMeta } {
    const values = normalizeMaterialValuesToLinear(asset);
    const pivotAndSize = extractVec4(values.pivotAndSize, [0.5, 0.5, 1, 1]);
    const flipX = extractScalar(values.flipX, 0) !== 0;
    const flipY = extractScalar(values.flipY, 0) !== 0;
    const input = this.buildSpriteBaseMaterialInput(key, asset, values, flipX, flipY, registry);
    const nineSliceMeshKey = this.prepareSpriteNineSliceAndTileMetrics(
      key,
      rev,
      values,
      pivotAndSize,
      registry,
    );
    const meta: SpriteMaterialMeta = {
      revision: rev,
      baseInput: input,
      pivotX: pivotAndSize[0],
      pivotY: pivotAndSize[1],
      flipX,
      flipY,
      nineSliceMeshKey,
    };
    return { input, meta };
  }

  ensureMaterial(world: World, handle: AssetHandle): void {
    const key = Number(handle);
    if (key <= 0) return;
    // Preserve caller-supplied manual overrides registered via `host.registerMaterial`.
    if (this.manualMaterialKeys.has(String(key))) return;
    const registry = getWorldAssetRegistry(world);
    if (registry === undefined) return;
    const prevRev = this.materialRevisions.get(key);
    const revRes = registry.revision(handle);
    if (!revRes.ok) {
      if (prevRev === undefined) this.materialRevisions.set(key, -1);
      return;
    }
    const rev = revRes.value;
    if (prevRev === rev) return;

    const asset = readSnapshotAsset<MaterialAsset>(registry, handle);
    if (asset === undefined || asset.kind !== 'material') {
      if (prevRev === undefined) this.materialRevisions.set(key, -1);
      return;
    }
    if (asset.domain === 'light-function') {
      if (this.materialBaseInputs.delete(key)) {
        this.source.removeMaterial(key);
        this.replacedMaterialKeys.add(key);
      }
      this.materialIds.delete(key);
      this.spriteMaterials.delete(key);
      this.litMaterials.delete(key);
      this.transmissiveMaterials.delete(key);
      this.customParamMaterials.delete(key);
      this.stencilMaterialRefs.delete(key);
      this.scrollingMaterials.delete(key);
      this.backdropCustomMaterials.delete(key);
      this.lightFunctionMaterials.add(key);
      this.materialRevisions.set(key, rev);
      this.frameDirtyMaterials += 1;
      return;
    }
    this.lightFunctionMaterials.delete(key);

    const wasSprite = this.spriteMaterials.has(key);
    let input: KernelStandardMaterialInput;
    if (isSpriteMaterialAsset(asset)) {
      const built = this.buildSpriteMaterialInput(key, rev, asset, registry);
      input = built.input;
      this.spriteMaterials.set(key, built.meta);
    } else {
      input = this.buildMaterialInput(key, asset, registry, this.resolveElapsedSeconds(world));
      this.spriteMaterials.delete(key);
    }
    const res = this.source.ensureMaterial(input);
    if (res.ok) {
      this.trackUploadedMaterial(key, rev, input, res.value, prevRev !== undefined, wasSprite);
    }
  }

  private trackUploadedMaterial(
    key: number,
    revision: number,
    input: KernelStandardMaterialInput,
    materialId: MaterialId,
    replacing: boolean,
    wasSprite: boolean,
  ): void {
    const prevMatId = this.materialIds.get(key);
    const prevInput = this.materialBaseInputs.get(key);
    this.materialRevisions.set(key, revision);
    this.materialIds.set(key, materialId);
    this.materialBaseInputs.set(key, input);
    this.frameDirtyMaterials += 1;
    if (
      replacing &&
      (prevMatId === undefined ||
        prevMatId !== materialId ||
        (prevInput !== undefined && materialRequiresObjectRebind(prevInput, input)) ||
        wasSprite ||
        this.spriteMaterials.has(key) ||
        this.materialTopologyVariantOwners.has(key))
    ) {
      this.replacedMaterialKeys.add(key);
    }
    if (input.customShaderKey !== undefined && (input.extraParams?.length ?? 0) > 0) {
      this.customParamMaterials.set(key, input.customShaderKey);
    } else {
      this.customParamMaterials.delete(key);
    }
    if ((input.transmission ?? 0) > 0 || this.backdropCustomMaterials.has(key)) {
      this.transmissiveMaterials.add(key);
    } else {
      this.transmissiveMaterials.delete(key);
    }
    if (input.unlit !== true) this.litMaterials.add(key);
    else this.litMaterials.delete(key);
  }

  isLightFunctionMaterial(key: number): boolean {
    return this.lightFunctionMaterials.has(key);
  }

  /**
   * Checks tracked distinct mesh & material handles against `world.assets` revisions in
   * O(distinct assets) so in-place `AssetRegistry.replace()` / `writeRange()` mutations
   * re-upload automatically even when no ECS entity component was touched.
   * Returns mesh keys whose underlying GPU MeshId was replaced so referencing entities re-bind.
   */
  private syncCanvasTextureVersions(world: World): void {
    if (this.canvasTextures.size === 0) return;
    for (const [owner, tracked] of this.canvasTextures) {
      const state = canvasTextureState(tracked.source);
      if (state === undefined) {
        this.source.removeTexture(tracked.key);
        this.canvasTextures.delete(owner);
        continue;
      }
      if (state.version === tracked.version) continue;
      for (const matKey of tracked.materialKeys) {
        this.source.removeMaterial(matKey);
        this.materialRevisions.delete(matKey);
        this.materialIds.delete(matKey);
        this.ensureMaterial(world, matKey as unknown as AssetHandle);
        this.replacedMaterialKeys.add(matKey);
      }
    }
  }

  private syncCustomMaterialLiveParams(registry: AssetRegistryLike, elapsedSeconds = 0): void {
    if (this.customParamMaterials.size === 0) return;
    if (hasCustomSnapshotOverride(registry)) {
      this.pollCustomMaterialSnapshots(registry, elapsedSeconds);
      return;
    }
    for (const [key, shaderKey] of this.customParamMaterials) {
      const timeSlot = this.customSurfaceSync.getTimeSlot(shaderKey);
      if (timeSlot === undefined) continue;
      const baseInput = this.materialBaseInputs.get(key);
      const prevExtra = baseInput?.extraParams;
      const timeIdx = timeSlot * 4;
      if (
        baseInput === undefined ||
        prevExtra === undefined ||
        timeIdx >= prevExtra.length ||
        prevExtra[timeIdx] === elapsedSeconds
      ) {
        continue;
      }
      const nextExtra = new Float32Array(prevExtra);
      nextExtra[timeIdx] = elapsedSeconds;
      const updatedInput: KernelStandardMaterialInput = { ...baseInput, extraParams: nextExtra };
      const res = this.source.ensureMaterial(updatedInput);
      if (res.ok) {
        this.materialBaseInputs.set(key, updatedInput);
      }
    }
  }

  private pollCustomMaterialSnapshots(registry: AssetRegistryLike, elapsedSeconds: number): void {
    for (const [key, shaderKey] of this.customParamMaterials) {
      const baseInput = this.materialBaseInputs.get(key);
      if (baseInput === undefined) continue;
      const asset = readSnapshotAsset<MaterialAsset>(registry, key as unknown as AssetHandle);
      if (asset === undefined || asset.kind !== 'material') continue;
      const nextExtra = this.customSurfaceSync.repackExtraParams(
        shaderKey,
        asset.values ?? {},
        elapsedSeconds,
      );
      if (nextExtra === undefined) continue;
      const prevExtra = baseInput.extraParams;
      if (prevExtra !== undefined && float32Equal(prevExtra, nextExtra)) continue;
      const updatedInput: KernelStandardMaterialInput = { ...baseInput, extraParams: nextExtra };
      const res = this.source.ensureMaterial(updatedInput);
      if (res.ok) {
        this.materialBaseInputs.set(key, updatedInput);
      }
    }
  }

  private syncScrollingMaterials(world: World): void {
    if (this.scrollingMaterials.size === 0) return;
    const elapsed = this.resolveElapsedSeconds(world);
    for (const [key, spec] of this.scrollingMaterials) {
      const baseInput = this.materialBaseInputs.get(key);
      if (baseInput === undefined) continue;
      const uvTransform = computeScrolledUvTransform(spec, elapsed);
      const updatedInput: KernelStandardMaterialInput = { ...baseInput, uvTransform };
      const res = this.source.ensureMaterial(updatedInput);
      if (res.ok) {
        this.materialBaseInputs.set(key, updatedInput);
      }
    }
  }

  private invalidateTrackedMaterial(world: World, matKey: number): void {
    this.source.removeMaterial(matKey);
    this.materialRevisions.delete(matKey);
    this.materialIds.delete(matKey);
    this.ensureMaterial(world, matKey as unknown as AssetHandle);
    this.replacedMaterialKeys.add(matKey);
  }

  syncTrackedRevisions(world: World): ReadonlySet<number> | undefined {
    this.currentWorld = world;
    this.refreshVideoTextures(world);
    this.syncCanvasTextureVersions(world);
    this.externalTextureSync?.syncOrdinaryTextures((matKey) => {
      this.invalidateTrackedMaterial(world, matKey);
    });
    this.syncScrollingMaterials(world);
    const registry = getWorldAssetRegistry(world);
    if (registry === undefined) return undefined;
    this.gpuTextureSync?.syncRevisions(registry);
    if (this.meshRevisions.size === 0 && this.materialRevisions.size === 0) return undefined;
    let replacedMeshKeys: Set<number> | undefined;
    for (const [key, rev] of this.meshRevisions) {
      const handle = key as unknown as AssetHandle;
      const cur = registry.revision(handle);
      if (cur.ok && cur.value !== rev && this.ensureMesh(world, handle)) {
        replacedMeshKeys ??= new Set<number>();
        replacedMeshKeys.add(key);
      }
    }
    let anyTexReplaced = false;
    for (const [texKey, texRev] of this.textureRevisions) {
      const curTex = registry.revision(texKey as unknown as AssetHandle);
      if (curTex.ok && curTex.value !== texRev) {
        anyTexReplaced = true;
      }
    }
    if (anyTexReplaced) {
      for (const matKey of [...this.materialRevisions.keys()]) {
        this.invalidateTrackedMaterial(world, matKey);
      }
    } else {
      for (const [key, rev] of this.materialRevisions) {
        const handle = key as unknown as AssetHandle;
        const cur = registry.revision(handle);
        if (cur.ok && cur.value !== rev) {
          this.ensureMaterial(world, handle);
        }
      }
    }
    this.syncCustomMaterialLiveParams(registry, this.resolveElapsedSeconds(world));
    return replacedMeshKeys;
  }

  clear(): void {
    this.customSurfaceSync.clear();
    this.materialVariantsSync.clear();
    this.gpuTextureSync?.dispose();
    this.externalTextureSync?.clear();
    this.meshRevisions.clear();
    this.meshDefaultMaterials.clear();
    this.meshSubmeshCounts.clear();
    this.meshSkinnedFlags.clear();
    this.meshTopologies.clear();
    this.meshLodChains.clear();
    this.meshLocalAabbs.clear();
    this.materialRevisions.clear();
    this.materialIds.clear();
    this.lightFunctionMaterials.clear();
    this.materialBaseInputs.clear();
    this.customParamMaterials.clear();
    this.topologyVariants.clear();
    this.materialTopologyVariantOwners.clear();
    this.replacedMaterialKeys.clear();
    this.frameDirtyMaterials = 0;
    this.spriteMaterials.clear();
    this.spriteRegionVariants.clear();
    this.transmissiveMaterials.clear();
    this.backdropCustomMaterials.clear();
    this.litMaterials.clear();
    this.stencilMaterialRefs.clear();
    this.scrollingMaterials.clear();
    this.samplerRevisions.clear();
    this.textureRevisions.clear();
    this.videoTextures.clear();
    this.canvasTextures.clear();
    this.manualMeshKeys.clear();
    this.manualMaterialKeys.clear();
    this.manualTextureKeys.clear();
  }
}
