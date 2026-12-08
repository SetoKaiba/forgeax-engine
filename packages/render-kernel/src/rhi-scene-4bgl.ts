// Fixed 4-BGL GPU scene buffers and bind groups for `RhiPhysicalExecutor` (WebGPU / Dawn).
// Byte-for-byte mirror of Rust `kernel-wgpu/src/scene_gpu.rs` (`LAYOUT_FAMILY_SCENE_4BGL = 2`):
//   @group(0) @binding(0): var<uniform> view (dynamic offset, VIEW_UNIFORM_SLOT_STRIDE = 1536)
//   @group(1) @binding(0..6): material UBO + baseColor, sampler, normal, metallicRoughness, emissive, occlusion
//   @group(2) @binding(0..4): scene_objects (96B/row), scene_lights (96B/light), shadow depth tex, shadow cmp sampler, skin_joints
//   @group(2) @binding(14): scene_light_tree (32B/node point-query tree packed by kernel-core `light_bvh`)
//   @group(3) @binding(0): instance_rows (array<u32>)

import type {
  BindGroup,
  BindGroupEntry,
  BindGroupLayout,
  BindGroupLayoutEntry,
  Buffer,
  PipelineLayout,
  RhiDevice,
  Sampler,
  Texture,
  TextureView,
} from '@forgeax/engine-rhi';
import {
  EXTENDED_LIGHTING_REQUIRED_SAMPLED_TEXTURES,
  type KernelCustomMaterialBinding,
  type KernelCustomMaterialLayoutEntry,
} from './contract.js';
import { VIEW_UNIFORM_SLOT_STRIDE } from './pso-key.js';

export const SCENE_OBJECT_STRIDE_BYTES = 96;
export const SCENE_LIGHT_STRIDE_BYTES = 96;
export const SCENE_LIGHT_TREE_NODE_BYTES = 32;

const STAGE_VERTEX = 0x1;
const STAGE_FRAGMENT = 0x2;
const STAGE_VERTEX_FRAGMENT = STAGE_VERTEX | STAGE_FRAGMENT;
const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;
const TEX_COPY_DST = 0x02;
const TEX_BINDING = 0x04;
const TEX_RENDER_ATTACHMENT = 0x10;

function align4Bytes(bytes: Uint8Array): Uint8Array {
  const aligned = (bytes.byteLength + 3) & ~3;
  if (aligned === bytes.byteLength) return bytes;
  const padded = new Uint8Array(aligned);
  padded.set(bytes);
  return padded;
}

function nextPow2(minValue: number, floor: number): number {
  let cap = Math.max(floor, 1);
  while (cap < minValue) cap *= 2;
  return cap;
}

export interface RhiScene4BglMaterialViews {
  /** Buffer holding the parameter block; draws select the block with a dynamic offset. */
  readonly uniformBuffer: Buffer;
  /** Bytes of one parameter block. */
  readonly uniformSize: number;
  readonly baseColor?: TextureView | undefined;
  readonly normal?: TextureView | undefined;
  readonly metallicRoughness?: TextureView | undefined;
  readonly emissive?: TextureView | undefined;
  readonly occlusion?: TextureView | undefined;
  readonly sampler?: Sampler | undefined;
}

export interface RhiScene4BglCustomResolvers {
  readonly resolveTexture: (textureId: number) => TextureView | undefined;
  readonly resolve3dTexture?: (textureId: number) => TextureView | undefined;
  readonly resolveCubeTexture: (textureId: number) => TextureView | undefined;
  readonly resolveArrayTexture?: (textureId: number) => TextureView | undefined;
  readonly resolveSampler: (samplerId: number) => Sampler | undefined;
  readonly resolveBuffer: (bufferId: number) => Buffer | undefined;
}

export interface RhiScene4BglCustomLayout {
  readonly bgl: BindGroupLayout;
  readonly pipelineLayout: PipelineLayout;
}

function toStageVisibility(vis: KernelCustomMaterialLayoutEntry['visibility']): number {
  if (vis === 'vertex') return STAGE_VERTEX;
  if (vis === 'fragment') return STAGE_FRAGMENT;
  return STAGE_VERTEX_FRAGMENT;
}

function toRhiBglEntry(entry: KernelCustomMaterialLayoutEntry): BindGroupLayoutEntry {
  const visibility = toStageVisibility(entry.visibility);
  const binding = entry.binding;
  switch (entry.kind) {
    case 'uniform-buffer':
      return { binding, visibility, buffer: { type: 'uniform' } };
    case 'read-only-storage-buffer':
      return { binding, visibility, buffer: { type: 'read-only-storage' } };
    case 'texture-2d':
      return { binding, visibility, texture: { sampleType: 'float' } };
    case 'texture-3d':
      return { binding, visibility, texture: { sampleType: 'float', viewDimension: '3d' } };
    case 'texture-cube':
      return { binding, visibility, texture: { sampleType: 'float', viewDimension: 'cube' } };
    case 'texture-2d-array':
      return { binding, visibility, texture: { sampleType: 'float', viewDimension: '2d-array' } };
    case 'texture-depth-2d':
      return { binding, visibility, texture: { sampleType: 'depth' } };
    case 'texture-external':
      return { binding, visibility, externalTexture: {} };
    case 'sampler-filtering':
      return { binding, visibility, sampler: { type: 'filtering' } };
    case 'sampler-non-filtering':
      return { binding, visibility, sampler: { type: 'non-filtering' } };
    case 'sampler-comparison':
      return { binding, visibility, sampler: { type: 'comparison' } };
  }
}

function customLayoutCacheKey(entries: readonly KernelCustomMaterialLayoutEntry[]): string {
  const parts: string[] = [];
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i] as KernelCustomMaterialLayoutEntry;
    parts.push(`${e.binding}:${e.visibility}:${e.kind}`);
  }
  return parts.join('|');
}

interface BglBundle {
  readonly bglView: BindGroupLayout;
  readonly bglMaterial: BindGroupLayout;
  readonly bglMeshScene: BindGroupLayout;
  readonly bglInstances: BindGroupLayout;
  readonly pipelineLayout: PipelineLayout;
}

export function supportsSceneLightFunctionAtlas(device: RhiDevice): boolean {
  return (
    device.caps.backendKind !== 'wgpu-webgl2' &&
    (device.limits.maxSampledTexturesPerShaderStage ?? 0) >=
      EXTENDED_LIGHTING_REQUIRED_SAMPLED_TEXTURES &&
    // Object rows, light rows, light tree, two modifier tables and instance rows share a stage.
    (device.limits.maxStorageBuffersPerShaderStage ?? 0) >= 6 &&
    (device.limits.maxTextureArrayLayers ?? 0) >= 32
  );
}

function lightModifierBindGroupEntries(
  enabled: boolean,
  arrayView: TextureView,
  sampler: Sampler,
  lightBuffer: Buffer,
  modifiers?: import('./contract.js').KernelLightModifierBindings,
): BindGroupEntry[] {
  if (!enabled) return [];
  return [
    { binding: 10, resource: { kind: 'textureView', value: modifiers?.iesView ?? arrayView } },
    { binding: 11, resource: { kind: 'textureView', value: modifiers?.cookieView ?? arrayView } },
    {
      binding: 12,
      resource: {
        kind: 'buffer',
        value: {
          buffer: modifiers?.infoBuffer ?? lightBuffer,
          size: modifiers?.infoBufferByteSize ?? 64,
        },
      },
    },
    { binding: 13, resource: { kind: 'sampler', value: modifiers?.sampler ?? sampler } },
  ];
}

function lightFunctionBindGroupEntries(
  enabled: boolean,
  fallbackView: TextureView,
  fallbackBuffer: Buffer,
  bindings?: import('./contract.js').KernelLightFunctionAtlasBindings,
): BindGroupEntry[] {
  if (!enabled) return [];
  return [
    { binding: 8, resource: { kind: 'textureView', value: bindings?.atlasView ?? fallbackView } },
    {
      binding: 9,
      resource: {
        kind: 'buffer',
        value: {
          buffer: bindings?.infoBuffer ?? fallbackBuffer,
          size: bindings?.infoBufferByteSize ?? 80,
        },
      },
    },
  ];
}

function createFourBindGroupLayouts(device: RhiDevice): BglBundle | undefined {
  const bglViewRes = device.createBindGroupLayout({
    label: 'kernel.4bgl.view',
    entries: [
      {
        binding: 0,
        visibility: STAGE_VERTEX_FRAGMENT,
        buffer: { type: 'uniform', hasDynamicOffset: true },
      },
    ],
  });
  if (!bglViewRes.ok) return undefined;

  const bglMatRes = device.createBindGroupLayout({
    label: 'kernel.4bgl.material',
    entries: [
      {
        binding: 0,
        visibility: STAGE_VERTEX_FRAGMENT,
        buffer: { type: 'uniform', hasDynamicOffset: true },
      },
      { binding: 1, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 2, visibility: STAGE_FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 3, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 5, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 6, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  if (!bglMatRes.ok) return undefined;

  const bglSceneRes = device.createBindGroupLayout({
    label: 'kernel.4bgl.mesh-scene',
    entries: [
      { binding: 0, visibility: STAGE_VERTEX_FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: STAGE_VERTEX_FRAGMENT, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: STAGE_FRAGMENT, texture: { sampleType: 'depth' } },
      { binding: 3, visibility: STAGE_FRAGMENT, sampler: { type: 'comparison' } },
      { binding: 4, visibility: STAGE_VERTEX, buffer: { type: 'read-only-storage' } },
      {
        binding: 5,
        visibility: STAGE_FRAGMENT,
        texture: { sampleType: 'float', viewDimension: 'cube' },
      },
      { binding: 6, visibility: STAGE_FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 7, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' } },
      ...(supportsSceneLightFunctionAtlas(device)
        ? [
            { binding: 8, visibility: STAGE_FRAGMENT, texture: { sampleType: 'float' as const } },
            {
              binding: 9,
              visibility: STAGE_FRAGMENT,
              buffer: { type: 'read-only-storage' as const },
            },
            {
              binding: 10,
              visibility: STAGE_FRAGMENT,
              texture: { sampleType: 'float' as const, viewDimension: '2d-array' as const },
            },
            {
              binding: 11,
              visibility: STAGE_FRAGMENT,
              texture: { sampleType: 'float' as const, viewDimension: '2d-array' as const },
            },
            {
              binding: 12,
              visibility: STAGE_FRAGMENT,
              buffer: { type: 'read-only-storage' as const },
            },
            { binding: 13, visibility: STAGE_FRAGMENT, sampler: { type: 'filtering' as const } },
          ]
        : []),
      { binding: 14, visibility: STAGE_FRAGMENT, buffer: { type: 'read-only-storage' } },
    ],
  });
  if (!bglSceneRes.ok) return undefined;

  const bglInstRes = device.createBindGroupLayout({
    label: 'kernel.4bgl.instances',
    entries: [
      { binding: 0, visibility: STAGE_VERTEX_FRAGMENT, buffer: { type: 'read-only-storage' } },
    ],
  });
  if (!bglInstRes.ok) return undefined;

  const plRes = device.createPipelineLayout({
    label: 'kernel.4bgl.pipeline-layout',
    bindGroupLayouts: [bglViewRes.value, bglMatRes.value, bglSceneRes.value, bglInstRes.value],
  });
  if (!plRes.ok) return undefined;

  return {
    bglView: bglViewRes.value,
    bglMaterial: bglMatRes.value,
    bglMeshScene: bglSceneRes.value,
    bglInstances: bglInstRes.value,
    pipelineLayout: plRes.value,
  };
}

function createSolid1x1Texture(
  device: RhiDevice,
  label: string,
  rgba: readonly [number, number, number, number],
): { readonly texture: Texture; readonly view: TextureView } | undefined {
  const texRes = device.createTexture({
    label,
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: TEX_BINDING | TEX_COPY_DST,
  });
  if (!texRes.ok) return undefined;
  device.queue.writeTexture(
    { texture: texRes.value },
    new Uint8Array(rgba),
    { bytesPerRow: 4, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 },
  );
  const viewRes = device.createTextureView(texRes.value, {});
  if (!viewRes.ok) {
    device.destroyTexture(texRes.value);
    return undefined;
  }
  return { texture: texRes.value, view: viewRes.value };
}

function createDefaultShadowDepth(
  device: RhiDevice,
): { readonly texture: Texture; readonly view: TextureView } | undefined {
  const texRes = device.createTexture({
    label: 'kernel.4bgl.default-shadow',
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: 'depth32float',
    usage: TEX_BINDING | TEX_RENDER_ATTACHMENT,
  });
  if (!texRes.ok) return undefined;
  const viewRes = device.createTextureView(texRes.value, {});
  if (!viewRes.ok) {
    device.destroyTexture(texRes.value);
    return undefined;
  }
  return { texture: texRes.value, view: viewRes.value };
}

function createDefaultEnvCubemap(
  device: RhiDevice,
): { readonly texture: Texture; readonly view: TextureView } | undefined {
  const texRes = device.createTexture({
    label: 'kernel.4bgl.default-env-cube',
    size: { width: 1, height: 1, depthOrArrayLayers: 6 },
    format: 'rgba8unorm',
    usage: TEX_BINDING | TEX_COPY_DST,
  });
  if (!texRes.ok) return undefined;
  device.queue.writeTexture(
    { texture: texRes.value },
    new Uint8Array(24),
    { bytesPerRow: 4, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 6 },
  );
  const viewRes = device.createTextureView(texRes.value, {
    dimension: 'cube',
    baseArrayLayer: 0,
    arrayLayerCount: 6,
  });
  if (!viewRes.ok) {
    device.destroyTexture(texRes.value);
    return undefined;
  }
  return { texture: texRes.value, view: viewRes.value };
}

type InitialSceneBufferSizes = Record<
  'view' | 'objects' | 'lights' | 'lightTree' | 'skin' | 'instances',
  number
>;

/** The view ring and the scene storage buffers at their starting capacities, or none of them. */
function createInitialSceneBuffers(
  device: RhiDevice,
  sizes: InitialSceneBufferSizes,
): Record<keyof InitialSceneBufferSizes, Buffer> | undefined {
  const make = (label: string, size: number, usage: number) => {
    const created = device.createBuffer({ label, size, usage });
    return created.ok ? created.value : undefined;
  };
  const view = make('kernel.4bgl.view-ring', sizes.view, BUF_UNIFORM | BUF_COPY_DST);
  const objects = make('kernel.4bgl.scene-objects', sizes.objects, BUF_STORAGE | BUF_COPY_DST);
  const lights = make('kernel.4bgl.scene-lights', sizes.lights, BUF_STORAGE | BUF_COPY_DST);
  const lightTree = make(
    'kernel.4bgl.scene-light-tree',
    sizes.lightTree,
    BUF_STORAGE | BUF_COPY_DST,
  );
  const skin = make('kernel.4bgl.skin-joints', sizes.skin, BUF_STORAGE | BUF_COPY_DST);
  const instances = make('kernel.4bgl.instance-rows', sizes.instances, BUF_STORAGE | BUF_COPY_DST);
  if (
    view === undefined ||
    objects === undefined ||
    lights === undefined ||
    lightTree === undefined ||
    skin === undefined ||
    instances === undefined
  )
    return undefined;
  return { view, objects, lights, lightTree, skin, instances };
}

export class RhiScene4BglState {
  readonly bglView: BindGroupLayout;
  readonly bglMaterial: BindGroupLayout;
  readonly bglMeshScene: BindGroupLayout;
  readonly bglInstances: BindGroupLayout;
  readonly pipelineLayout: PipelineLayout;

  private frameUniformBuf: Buffer;
  private frameUniformCap: number;
  private boundViewUniformBuf: Buffer;
  viewBindGroup: BindGroup;

  private sceneObjectsBuf: Buffer;
  private sceneObjectsCapBytes: number;
  private sceneLightsBuf: Buffer;
  private sceneLightsCapBytes: number;
  private sceneLightTreeBuf: Buffer;
  private sceneLightTreeCapBytes: number;
  private lastUploadedLightRows: Uint8Array | undefined;
  private lastUploadedLightTree: Uint8Array | undefined;
  private skinJointsBuf: Buffer;
  private skinJointsCapBytes: number;
  private instanceRowsBuf: Buffer;
  private instanceRowsCapBytes: number;

  private readonly defaultWhiteTex: Texture;
  readonly defaultWhiteView: TextureView;
  readonly defaultWhiteArrayView: TextureView;
  private readonly defaultNormalTex: Texture;
  readonly defaultNormalView: TextureView;
  readonly defaultSampler: Sampler;
  private readonly defaultShadowTex: Texture;
  readonly defaultShadowView: TextureView;
  readonly shadowSampler: Sampler;
  private readonly defaultEnvCubeTex: Texture;
  readonly defaultEnvCubeView: TextureView;
  readonly envCubeSampler: Sampler;

  meshSceneBindGroup: BindGroup;
  instancesBindGroup: BindGroup;
  currentViewUniformBase = 0;
  private batchActive = false;
  private viewUniformCursor = 0;
  private instanceRowsCursor = 0;
  private sceneLightsCursor = 0;
  private currentLightsSlice:
    | { readonly buffer: Buffer; readonly offset: number; readonly size: number }
    | undefined;
  private sceneLightTreeCursor = 0;
  private currentLightTreeSlice:
    | { readonly buffer: Buffer; readonly offset: number; readonly size: number }
    | undefined;
  private readonly retiredBatchBuffers: Buffer[] = [];
  private lightFunctionAtlas: import('./contract.js').KernelLightFunctionAtlasBindings | undefined;
  private lightModifiers: import('./contract.js').KernelLightModifierBindings | undefined;
  private shadowMeshSceneBgs = new WeakMap<
    TextureView,
    WeakMap<TextureView, WeakMap<TextureView, BindGroup>>
  >();
  private readonly customMatLayouts = new Map<string, RhiScene4BglCustomLayout>();
  private defaultStorageBuf: Buffer | undefined;
  private defaultWhite3dTex: Texture | undefined;
  private defaultWhite3dView: TextureView | undefined;
  private layeredNoopShader: import('@forgeax/engine-rhi').ShaderModule | undefined;
  private readonly layeredNoopPipelines = new Map<
    string,
    import('@forgeax/engine-rhi').RenderPipeline
  >();

  private constructor(
    private readonly device: RhiDevice,
    bgls: BglBundle,
    buffers: {
      readonly frameUniformBuf: Buffer;
      readonly frameUniformCap: number;
      readonly sceneObjectsBuf: Buffer;
      readonly sceneObjectsCapBytes: number;
      readonly sceneLightsBuf: Buffer;
      readonly sceneLightsCapBytes: number;
      readonly sceneLightTreeBuf: Buffer;
      readonly sceneLightTreeCapBytes: number;
      readonly skinJointsBuf: Buffer;
      readonly skinJointsCapBytes: number;
      readonly instanceRowsBuf: Buffer;
      readonly instanceRowsCapBytes: number;
    },
    defaults: {
      readonly whiteTex: Texture;
      readonly whiteView: TextureView;
      readonly whiteArrayView: TextureView;
      readonly normalTex: Texture;
      readonly normalView: TextureView;
      readonly sampler: Sampler;
      readonly shadowTex: Texture;
      readonly shadowView: TextureView;
      readonly shadowSampler: Sampler;
      readonly envCubeTex: Texture;
      readonly envCubeView: TextureView;
      readonly envCubeSampler: Sampler;
    },
    bindGroups: {
      readonly viewBg: BindGroup;
      readonly meshSceneBg: BindGroup;
      readonly instancesBg: BindGroup;
    },
  ) {
    this.bglView = bgls.bglView;
    this.bglMaterial = bgls.bglMaterial;
    this.bglMeshScene = bgls.bglMeshScene;
    this.bglInstances = bgls.bglInstances;
    this.pipelineLayout = bgls.pipelineLayout;

    this.frameUniformBuf = buffers.frameUniformBuf;
    this.frameUniformCap = buffers.frameUniformCap;
    this.boundViewUniformBuf = buffers.frameUniformBuf;
    this.sceneObjectsBuf = buffers.sceneObjectsBuf;
    this.sceneObjectsCapBytes = buffers.sceneObjectsCapBytes;
    this.sceneLightsBuf = buffers.sceneLightsBuf;
    this.sceneLightsCapBytes = buffers.sceneLightsCapBytes;
    this.sceneLightTreeBuf = buffers.sceneLightTreeBuf;
    this.sceneLightTreeCapBytes = buffers.sceneLightTreeCapBytes;
    this.skinJointsBuf = buffers.skinJointsBuf;
    this.skinJointsCapBytes = buffers.skinJointsCapBytes;
    this.instanceRowsBuf = buffers.instanceRowsBuf;
    this.instanceRowsCapBytes = buffers.instanceRowsCapBytes;

    this.defaultWhiteTex = defaults.whiteTex;
    this.defaultWhiteView = defaults.whiteView;
    this.defaultWhiteArrayView = defaults.whiteArrayView;
    this.defaultNormalTex = defaults.normalTex;
    this.defaultNormalView = defaults.normalView;
    this.defaultSampler = defaults.sampler;
    this.defaultShadowTex = defaults.shadowTex;
    this.defaultShadowView = defaults.shadowView;
    this.shadowSampler = defaults.shadowSampler;
    this.defaultEnvCubeTex = defaults.envCubeTex;
    this.defaultEnvCubeView = defaults.envCubeView;
    this.envCubeSampler = defaults.envCubeSampler;

    this.viewBindGroup = bindGroups.viewBg;
    this.meshSceneBindGroup = bindGroups.meshSceneBg;
    this.instancesBindGroup = bindGroups.instancesBg;
  }

  static create(device: RhiDevice): RhiScene4BglState | undefined {
    const bgls = createFourBindGroupLayouts(device);
    if (bgls === undefined) return undefined;

    const frameUniformCap = 4096;
    const sceneObjectsCapBytes = 256 * SCENE_OBJECT_STRIDE_BYTES;
    const sceneLightsCapBytes = 16 * SCENE_LIGHT_STRIDE_BYTES;
    const sceneLightTreeCapBytes = 32 * SCENE_LIGHT_TREE_NODE_BYTES;
    const skinJointsCapBytes = 64 * 64;
    const instanceRowsCapBytes = 1024 * 4;

    const buffers = createInitialSceneBuffers(device, {
      view: frameUniformCap,
      objects: sceneObjectsCapBytes,
      lights: sceneLightsCapBytes,
      lightTree: sceneLightTreeCapBytes,
      skin: skinJointsCapBytes,
      instances: instanceRowsCapBytes,
    });
    if (buffers === undefined) return undefined;

    const white = createSolid1x1Texture(device, 'kernel.4bgl.default-white', [255, 255, 255, 255]);
    const whiteArrayViewRes =
      white === undefined
        ? undefined
        : device.createTextureView(white.texture, {
            dimension: '2d-array',
            baseArrayLayer: 0,
            arrayLayerCount: 1,
          });
    const normal = createSolid1x1Texture(
      device,
      'kernel.4bgl.default-normal',
      [128, 128, 255, 255],
    );
    const shadow = createDefaultShadowDepth(device);
    const envCube = createDefaultEnvCubemap(device);
    const smpRes = device.createSampler({
      label: 'kernel.4bgl.default-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    });
    const shSmpRes = device.createSampler({
      label: 'kernel.4bgl.shadow-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      compare: 'less-equal',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });
    const envSmpRes = device.createSampler({
      label: 'kernel.4bgl.env-cube-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });
    if (
      white === undefined ||
      whiteArrayViewRes === undefined ||
      !whiteArrayViewRes.ok ||
      normal === undefined ||
      shadow === undefined ||
      envCube === undefined ||
      !smpRes.ok ||
      !shSmpRes.ok ||
      !envSmpRes.ok
    ) {
      return undefined;
    }

    const viewBg = device.createBindGroup({
      label: 'kernel.4bgl.view-bg',
      layout: bgls.bglView,
      entries: [
        {
          binding: 0,
          resource: {
            kind: 'buffer',
            value: { buffer: buffers.view, offset: 0, size: VIEW_UNIFORM_SLOT_STRIDE },
          },
        },
      ],
    });
    const meshSceneBg = device.createBindGroup({
      label: 'kernel.4bgl.mesh-scene-bg',
      layout: bgls.bglMeshScene,
      entries: [
        { binding: 0, resource: { kind: 'buffer', value: { buffer: buffers.objects } } },
        { binding: 1, resource: { kind: 'buffer', value: { buffer: buffers.lights } } },
        { binding: 2, resource: { kind: 'textureView', value: shadow.view } },
        { binding: 3, resource: { kind: 'sampler', value: shSmpRes.value } },
        { binding: 4, resource: { kind: 'buffer', value: { buffer: buffers.skin } } },
        { binding: 5, resource: { kind: 'textureView', value: envCube.view } },
        { binding: 6, resource: { kind: 'sampler', value: envSmpRes.value } },
        { binding: 7, resource: { kind: 'textureView', value: white.view } },
        ...lightFunctionBindGroupEntries(
          supportsSceneLightFunctionAtlas(device),
          white.view,
          buffers.lights,
        ),
        ...lightModifierBindGroupEntries(
          supportsSceneLightFunctionAtlas(device),
          whiteArrayViewRes.value,
          envSmpRes.value,
          buffers.lights,
        ),
        { binding: 14, resource: { kind: 'buffer', value: { buffer: buffers.lightTree } } },
      ],
    });
    const instBg = device.createBindGroup({
      label: 'kernel.4bgl.instances-bg',
      layout: bgls.bglInstances,
      entries: [{ binding: 0, resource: { kind: 'buffer', value: { buffer: buffers.instances } } }],
    });
    if (!viewBg.ok || !meshSceneBg.ok || !instBg.ok) return undefined;

    return new RhiScene4BglState(
      device,
      bgls,
      {
        frameUniformBuf: buffers.view,
        frameUniformCap,
        sceneObjectsBuf: buffers.objects,
        sceneObjectsCapBytes,
        sceneLightsBuf: buffers.lights,
        sceneLightsCapBytes,
        sceneLightTreeBuf: buffers.lightTree,
        sceneLightTreeCapBytes,
        skinJointsBuf: buffers.skin,
        skinJointsCapBytes,
        instanceRowsBuf: buffers.instances,
        instanceRowsCapBytes,
      },
      {
        whiteTex: white.texture,
        whiteView: white.view,
        whiteArrayView: whiteArrayViewRes.value,
        normalTex: normal.texture,
        normalView: normal.view,
        sampler: smpRes.value,
        shadowTex: shadow.texture,
        shadowView: shadow.view,
        shadowSampler: shSmpRes.value,
        envCubeTex: envCube.texture,
        envCubeView: envCube.view,
        envCubeSampler: envSmpRes.value,
      },
      {
        viewBg: viewBg.value,
        meshSceneBg: meshSceneBg.value,
        instancesBg: instBg.value,
      },
    );
  }

  beginBatch(): void {
    this.batchActive = true;
    this.viewUniformCursor = 0;
    this.currentViewUniformBase = 0;
    this.instanceRowsCursor = 0;
    this.sceneLightsCursor = 0;
    this.currentLightsSlice = undefined;
    this.sceneLightTreeCursor = 0;
    this.currentLightTreeSlice = undefined;
  }

  endBatch(): void {
    const hadLightsSlice = this.currentLightsSlice !== undefined;
    const hadInstCursor = this.instanceRowsCursor > 0;
    this.batchActive = false;
    this.viewUniformCursor = 0;
    this.currentViewUniformBase = 0;
    this.instanceRowsCursor = 0;
    this.sceneLightsCursor = 0;
    this.currentLightsSlice = undefined;
    this.sceneLightTreeCursor = 0;
    this.currentLightTreeSlice = undefined;
    if (hadLightsSlice) {
      this.lastUploadedLightRows = undefined;
      this.lastUploadedLightTree = undefined;
      this.rebuildDefaultMeshSceneBg();
    }
    if (hadInstCursor) {
      const bgRes = this.device.createBindGroup({
        label: 'kernel.4bgl.instances-bg',
        layout: this.bglInstances,
        entries: [
          { binding: 0, resource: { kind: 'buffer', value: { buffer: this.instanceRowsBuf } } },
        ],
      });
      if (bgRes.ok) this.instancesBindGroup = bgRes.value;
    }
    for (const buf of this.retiredBatchBuffers) this.device.destroyBuffer(buf);
    this.retiredBatchBuffers.length = 0;
  }

  private retireOrDestroyBuffer(buf: Buffer): void {
    if (this.batchActive) this.retiredBatchBuffers.push(buf);
    else this.device.destroyBuffer(buf);
  }

  /** Shares the executor's already-uploaded frame uniform ring to avoid duplicate GPU writes. */
  bindSharedViewUniformBuffer(buf: Buffer, baseOffset: number): void {
    this.currentViewUniformBase = baseOffset;
    if (this.boundViewUniformBuf === buf) return;
    const bgRes = this.device.createBindGroup({
      label: 'kernel.4bgl.view-bg',
      layout: this.bglView,
      entries: [
        {
          binding: 0,
          resource: {
            kind: 'buffer',
            value: { buffer: buf, offset: 0, size: VIEW_UNIFORM_SLOT_STRIDE },
          },
        },
      ],
    });
    if (bgRes.ok) {
      this.boundViewUniformBuf = buf;
      this.viewBindGroup = bgRes.value;
    }
  }

  uploadViewUniforms(uniformData: Uint8Array): void {
    if (this.boundViewUniformBuf !== this.frameUniformBuf) {
      const bgRes = this.device.createBindGroup({
        label: 'kernel.4bgl.view-bg',
        layout: this.bglView,
        entries: [
          {
            binding: 0,
            resource: {
              kind: 'buffer',
              value: { buffer: this.frameUniformBuf, offset: 0, size: VIEW_UNIFORM_SLOT_STRIDE },
            },
          },
        ],
      });
      if (bgRes.ok) {
        this.boundViewUniformBuf = this.frameUniformBuf;
        this.viewBindGroup = bgRes.value;
      }
    }
    let offset = this.batchActive ? (this.viewUniformCursor + 255) & ~255 : 0;
    const alignedSpan = (uniformData.byteLength + 255) & ~255;
    const needed = offset + alignedSpan + VIEW_UNIFORM_SLOT_STRIDE;
    if (needed > this.frameUniformCap) {
      const nextCap = nextPow2(needed, 4096);
      const nextRes = this.device.createBuffer({
        label: 'kernel.4bgl.view-ring',
        size: nextCap,
        usage: BUF_UNIFORM | BUF_COPY_DST,
      });
      if (nextRes.ok) {
        const bgRes = this.device.createBindGroup({
          label: 'kernel.4bgl.view-bg',
          layout: this.bglView,
          entries: [
            {
              binding: 0,
              resource: {
                kind: 'buffer',
                value: { buffer: nextRes.value, offset: 0, size: VIEW_UNIFORM_SLOT_STRIDE },
              },
            },
          ],
        });
        if (bgRes.ok) {
          this.retireOrDestroyBuffer(this.frameUniformBuf);
          this.frameUniformBuf = nextRes.value;
          this.frameUniformCap = nextCap;
          this.boundViewUniformBuf = nextRes.value;
          this.viewBindGroup = bgRes.value;
          offset = 0;
        }
      }
    }
    this.currentViewUniformBase = offset;
    if (this.batchActive) this.viewUniformCursor = offset + Math.max(256, alignedSpan);
    if (uniformData.byteLength > 0) {
      this.device.queue.writeBuffer(this.frameUniformBuf, offset, align4Bytes(uniformData));
    }
  }

  /** Ensures `sceneObjectsBuf` holds at least `totalBytes`. Returns `true` iff reallocated. */
  ensureSceneObjectsCapacity(totalBytes: number): boolean {
    if (totalBytes <= this.sceneObjectsCapBytes) return false;
    const nextCap = nextPow2(totalBytes, 256 * SCENE_OBJECT_STRIDE_BYTES);
    const res = this.device.createBuffer({
      label: 'kernel.4bgl.scene-objects',
      size: nextCap,
      usage: BUF_STORAGE | BUF_COPY_DST,
    });
    if (!res.ok) return false;
    this.retireOrDestroyBuffer(this.sceneObjectsBuf);
    this.sceneObjectsBuf = res.value;
    this.sceneObjectsCapBytes = nextCap;
    this.rebuildDefaultMeshSceneBg();
    return true;
  }

  uploadSceneObjectsRange(byteOffset: number, packedBytes: Uint8Array): void {
    if (packedBytes.byteLength === 0) return;
    this.device.queue.writeBuffer(this.sceneObjectsBuf, byteOffset, align4Bytes(packedBytes));
  }

  uploadSceneObjects(packedBytes: Uint8Array): void {
    if (packedBytes.byteLength === 0) return;
    this.ensureSceneObjectsCapacity(packedBytes.byteLength);
    this.device.queue.writeBuffer(this.sceneObjectsBuf, 0, align4Bytes(packedBytes));
  }

  private static bytesEqual(a: Uint8Array | undefined, b: Uint8Array): boolean {
    if (a === undefined || a.byteLength !== b.byteLength) return false;
    for (let i = 0; i < b.byteLength; i++) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }

  private static copyBytesInto(dst: Uint8Array | undefined, src: Uint8Array): Uint8Array {
    const out =
      dst !== undefined && dst.byteLength === src.byteLength ? dst : new Uint8Array(src.byteLength);
    out.set(src);
    return out;
  }

  /** Replaces the light rows and their point-query tree; `treeBytes` is never empty. */
  uploadSceneLights(rowBytes: Uint8Array, treeBytes: Uint8Array): void {
    if (!this.batchActive) {
      let rebind = false;
      let forceRows = false;
      let forceTree = false;
      if (rowBytes.byteLength > this.sceneLightsCapBytes) {
        const nextCap = nextPow2(rowBytes.byteLength, 16 * SCENE_LIGHT_STRIDE_BYTES);
        const res = this.device.createBuffer({
          label: 'kernel.4bgl.scene-lights',
          size: nextCap,
          usage: BUF_STORAGE | BUF_COPY_DST,
        });
        if (!res.ok) return;
        this.device.destroyBuffer(this.sceneLightsBuf);
        this.sceneLightsBuf = res.value;
        this.sceneLightsCapBytes = nextCap;
        rebind = true;
        forceRows = true;
      }
      if (treeBytes.byteLength > this.sceneLightTreeCapBytes) {
        const nextCap = nextPow2(treeBytes.byteLength, 32 * SCENE_LIGHT_TREE_NODE_BYTES);
        const res = this.device.createBuffer({
          label: 'kernel.4bgl.scene-light-tree',
          size: nextCap,
          usage: BUF_STORAGE | BUF_COPY_DST,
        });
        if (!res.ok) return;
        this.device.destroyBuffer(this.sceneLightTreeBuf);
        this.sceneLightTreeBuf = res.value;
        this.sceneLightTreeCapBytes = nextCap;
        rebind = true;
        forceTree = true;
      }
      if (
        rowBytes.byteLength > 0 &&
        (forceRows || !RhiScene4BglState.bytesEqual(this.lastUploadedLightRows, rowBytes))
      ) {
        this.device.queue.writeBuffer(this.sceneLightsBuf, 0, rowBytes);
        this.lastUploadedLightRows = RhiScene4BglState.copyBytesInto(
          this.lastUploadedLightRows,
          rowBytes,
        );
      } else if (rowBytes.byteLength === 0) {
        this.lastUploadedLightRows = undefined;
      }
      if (forceTree || !RhiScene4BglState.bytesEqual(this.lastUploadedLightTree, treeBytes)) {
        this.device.queue.writeBuffer(this.sceneLightTreeBuf, 0, treeBytes);
        this.lastUploadedLightTree = RhiScene4BglState.copyBytesInto(
          this.lastUploadedLightTree,
          treeBytes,
        );
      }
      if (rebind) this.rebuildDefaultMeshSceneBg();
      return;
    }
    // In a batch every World keeps its own rows and tree until the batch is submitted, so each
    // upload takes the next slice of both buffers and the bind group is rebuilt over them.
    let offset = (this.sceneLightsCursor + 255) & ~255;
    const sliceSize = Math.max(SCENE_LIGHT_STRIDE_BYTES, rowBytes.byteLength);
    if (offset + sliceSize > this.sceneLightsCapBytes) {
      const nextCap = nextPow2(offset + sliceSize, 16 * SCENE_LIGHT_STRIDE_BYTES);
      const res = this.device.createBuffer({
        label: 'kernel.4bgl.scene-lights',
        size: nextCap,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
      if (!res.ok) return;
      this.retireOrDestroyBuffer(this.sceneLightsBuf);
      this.sceneLightsBuf = res.value;
      this.sceneLightsCapBytes = nextCap;
      offset = 0;
    }
    let treeOffset = (this.sceneLightTreeCursor + 255) & ~255;
    if (treeOffset + treeBytes.byteLength > this.sceneLightTreeCapBytes) {
      const nextCap = nextPow2(treeOffset + treeBytes.byteLength, 32 * SCENE_LIGHT_TREE_NODE_BYTES);
      const res = this.device.createBuffer({
        label: 'kernel.4bgl.scene-light-tree',
        size: nextCap,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
      if (!res.ok) return;
      this.retireOrDestroyBuffer(this.sceneLightTreeBuf);
      this.sceneLightTreeBuf = res.value;
      this.sceneLightTreeCapBytes = nextCap;
      treeOffset = 0;
    }
    if (rowBytes.byteLength > 0)
      this.device.queue.writeBuffer(this.sceneLightsBuf, offset, rowBytes);
    this.device.queue.writeBuffer(this.sceneLightTreeBuf, treeOffset, treeBytes);
    this.currentLightsSlice = { buffer: this.sceneLightsBuf, offset, size: sliceSize };
    this.currentLightTreeSlice = {
      buffer: this.sceneLightTreeBuf,
      offset: treeOffset,
      size: treeBytes.byteLength,
    };
    this.sceneLightsCursor = offset + sliceSize;
    this.sceneLightTreeCursor = treeOffset + treeBytes.byteLength;
    this.rebuildDefaultMeshSceneBg();
  }

  uploadSkinJoints(slotOffset: number, jointMatrices: Float32Array): void {
    if (jointMatrices.length === 0) return;
    const byteOffset = Math.max(0, slotOffset | 0) * 64;
    const byteLen = jointMatrices.byteLength;
    const needed = byteOffset + byteLen;
    let rebind = false;
    if (needed > this.skinJointsCapBytes) {
      const nextCap = nextPow2(needed, 64 * 64);
      const res = this.device.createBuffer({
        label: 'kernel.4bgl.skin-joints',
        size: nextCap,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
      if (res.ok) {
        this.retireOrDestroyBuffer(this.skinJointsBuf);
        this.skinJointsBuf = res.value;
        this.skinJointsCapBytes = nextCap;
        rebind = true;
      }
    }
    this.device.queue.writeBuffer(
      this.skinJointsBuf,
      byteOffset,
      new Uint8Array(jointMatrices.buffer, jointMatrices.byteOffset, byteLen),
    );
    if (rebind) this.rebuildDefaultMeshSceneBg();
  }

  uploadInstanceRows(rows: Uint32Array): void {
    if (rows.length === 0) return;
    const needed = rows.byteLength;
    if (!this.batchActive) {
      if (needed > this.instanceRowsCapBytes) {
        const nextCap = nextPow2(needed, 1024 * 4);
        const res = this.device.createBuffer({
          label: 'kernel.4bgl.instance-rows',
          size: nextCap,
          usage: BUF_STORAGE | BUF_COPY_DST,
        });
        if (res.ok) {
          const bgRes = this.device.createBindGroup({
            label: 'kernel.4bgl.instances-bg',
            layout: this.bglInstances,
            entries: [{ binding: 0, resource: { kind: 'buffer', value: { buffer: res.value } } }],
          });
          if (bgRes.ok) {
            this.device.destroyBuffer(this.instanceRowsBuf);
            this.instanceRowsBuf = res.value;
            this.instanceRowsCapBytes = nextCap;
            this.instancesBindGroup = bgRes.value;
          }
        }
      }
      this.device.queue.writeBuffer(
        this.instanceRowsBuf,
        0,
        new Uint8Array(rows.buffer, rows.byteOffset, needed),
      );
      return;
    }
    let offset = (this.instanceRowsCursor + 255) & ~255;
    if (offset + needed > this.instanceRowsCapBytes) {
      const nextCap = nextPow2(offset + needed, 4096);
      const res = this.device.createBuffer({
        label: 'kernel.4bgl.instance-rows',
        size: nextCap,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
      if (res.ok) {
        this.retireOrDestroyBuffer(this.instanceRowsBuf);
        this.instanceRowsBuf = res.value;
        this.instanceRowsCapBytes = nextCap;
        offset = 0;
      }
    }
    this.device.queue.writeBuffer(
      this.instanceRowsBuf,
      offset,
      new Uint8Array(rows.buffer, rows.byteOffset, needed),
    );
    const bgRes = this.device.createBindGroup({
      label: 'kernel.4bgl.instances-slice-bg',
      layout: this.bglInstances,
      entries: [
        {
          binding: 0,
          resource: {
            kind: 'buffer',
            value: { buffer: this.instanceRowsBuf, offset, size: needed },
          },
        },
      ],
    });
    if (bgRes.ok) this.instancesBindGroup = bgRes.value;
    this.instanceRowsCursor = offset + needed;
  }

  createMaterialBindGroup(views: RhiScene4BglMaterialViews): BindGroup | undefined {
    const res = this.device.createBindGroup({
      label: 'kernel.4bgl.material-bg',
      layout: this.bglMaterial,
      entries: [
        {
          binding: 0,
          resource: {
            kind: 'buffer',
            value: { buffer: views.uniformBuffer, offset: 0, size: views.uniformSize },
          },
        },
        {
          binding: 1,
          resource: { kind: 'textureView', value: views.baseColor ?? this.defaultWhiteView },
        },
        { binding: 2, resource: { kind: 'sampler', value: views.sampler ?? this.defaultSampler } },
        {
          binding: 3,
          resource: { kind: 'textureView', value: views.normal ?? this.defaultNormalView },
        },
        {
          binding: 4,
          resource: {
            kind: 'textureView',
            value: views.metallicRoughness ?? this.defaultWhiteView,
          },
        },
        {
          binding: 5,
          resource: { kind: 'textureView', value: views.emissive ?? this.defaultWhiteView },
        },
        {
          binding: 6,
          resource: { kind: 'textureView', value: views.occlusion ?? this.defaultWhiteView },
        },
      ],
    });
    return res.ok ? res.value : undefined;
  }

  private getOrCreateDefaultStorageBuffer(): Buffer | undefined {
    if (this.defaultStorageBuf !== undefined) return this.defaultStorageBuf;
    const res = this.device.createBuffer({
      label: 'kernel.4bgl.default-storage',
      size: 64,
      usage: BUF_STORAGE | BUF_UNIFORM | BUF_COPY_DST,
    });
    if (!res.ok) return undefined;
    this.defaultStorageBuf = res.value;
    return res.value;
  }

  private getOrCreateDefaultWhite3dView(): TextureView {
    if (this.defaultWhite3dView !== undefined) return this.defaultWhite3dView;
    const texRes = this.device.createTexture({
      label: 'kernel.4bgl.default-white-3d',
      size: { width: 1, height: 1, depthOrArrayLayers: 1 },
      dimension: '3d',
      format: 'rgba8unorm',
      usage: TEX_BINDING | TEX_COPY_DST,
    });
    if (texRes.ok) {
      this.device.queue.writeTexture(
        { texture: texRes.value },
        new Uint8Array([255, 255, 255, 255]),
        { bytesPerRow: 4, rowsPerImage: 1 },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      const viewRes = this.device.createTextureView(texRes.value, { dimension: '3d' });
      if (viewRes.ok) {
        this.defaultWhite3dTex = texRes.value;
        this.defaultWhite3dView = viewRes.value;
        return viewRes.value;
      }
      this.device.destroyTexture(texRes.value);
    }
    return this.defaultWhiteView;
  }

  getOrCreateLayeredNoopPipeline(
    colorFormat: GPUTextureFormat,
    depthFormat: GPUTextureFormat | undefined,
    compileShader: (
      label: string,
      code: string,
    ) => import('@forgeax/engine-rhi').ShaderModule | undefined,
  ): import('@forgeax/engine-rhi').RenderPipeline | undefined {
    const key = `${colorFormat}@${depthFormat ?? 'none'}`;
    const cached = this.layeredNoopPipelines.get(key);
    if (cached !== undefined) return cached;
    const shader =
      this.layeredNoopShader ??
      compileShader(
        'kernel.layered-clear-noop',
        `@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }`,
      );
    if (shader === undefined) return undefined;
    this.layeredNoopShader = shader;
    const plRes = this.device.createPipelineLayout({
      label: 'kernel.layered-clear-noop-pl',
      bindGroupLayouts: [],
    });
    if (!plRes.ok) return undefined;
    const psoRes = this.device.createRenderPipeline({
      label: `kernel.layered-clear-noop.${key}`,
      layout: plRes.value,
      vertex: { module: shader, entryPoint: 'vs_main', buffers: [] },
      fragment: {
        module: shader,
        entryPoint: 'fs_main',
        targets: [{ format: colorFormat }],
      },
      ...(depthFormat === undefined
        ? {}
        : {
            depthStencil: {
              format: depthFormat,
              depthWriteEnabled: false,
              depthCompare: 'always',
            },
          }),
    });
    if (!psoRes.ok) return undefined;
    this.layeredNoopPipelines.set(key, psoRes.value);
    return psoRes.value;
  }

  getOrCreateCustomMaterialLayout(
    entries: readonly KernelCustomMaterialLayoutEntry[],
  ): RhiScene4BglCustomLayout | undefined {
    const key = customLayoutCacheKey(entries);
    const cached = this.customMatLayouts.get(key);
    if (cached !== undefined) return cached;
    const bglEntries: BindGroupLayoutEntry[] = [
      { binding: 0, visibility: STAGE_VERTEX_FRAGMENT, buffer: { type: 'uniform' } },
    ];
    for (let i = 0; i < entries.length; i++) {
      bglEntries.push(toRhiBglEntry(entries[i] as KernelCustomMaterialLayoutEntry));
    }
    const bglRes = this.device.createBindGroupLayout({
      label: `kernel.4bgl.custom-mat.${this.customMatLayouts.size}`,
      entries: bglEntries,
    });
    if (!bglRes.ok) return undefined;
    const plRes = this.device.createPipelineLayout({
      label: `kernel.4bgl.custom-pl.${this.customMatLayouts.size}`,
      bindGroupLayouts: [this.bglView, bglRes.value, this.bglMeshScene, this.bglInstances],
    });
    if (!plRes.ok) return undefined;
    const bundle: RhiScene4BglCustomLayout = { bgl: bglRes.value, pipelineLayout: plRes.value };
    this.customMatLayouts.set(key, bundle);
    return bundle;
  }

  private resolveCustomBufferEntry(
    bindingSlot: number,
    binding: KernelCustomMaterialBinding | undefined,
    resolvers: RhiScene4BglCustomResolvers,
  ): BindGroupEntry | undefined {
    const b = binding?.kind === 'buffer' ? binding : undefined;
    const buf =
      (b?.bufferId !== undefined ? resolvers.resolveBuffer(b.bufferId) : undefined) ??
      this.getOrCreateDefaultStorageBuffer();
    if (buf === undefined) return undefined;
    const offset = b?.offset ?? 0;
    const size = b?.size;
    return {
      binding: bindingSlot,
      resource: {
        kind: 'buffer',
        value: size !== undefined ? { buffer: buf, offset, size } : { buffer: buf, offset },
      },
    };
  }

  private resolveCustomSamplerEntry(
    entry: KernelCustomMaterialLayoutEntry,
    binding: KernelCustomMaterialBinding | undefined,
    resolvers: RhiScene4BglCustomResolvers,
  ): BindGroupEntry {
    const smpId = binding?.kind === 'sampler' ? binding.samplerId : undefined;
    const bound = smpId !== undefined ? resolvers.resolveSampler(smpId) : undefined;
    const fallback = entry.kind === 'sampler-comparison' ? this.shadowSampler : this.defaultSampler;
    return { binding: entry.binding, resource: { kind: 'sampler', value: bound ?? fallback } };
  }

  private resolveCustomTextureEntry(
    entry: KernelCustomMaterialLayoutEntry,
    binding: KernelCustomMaterialBinding | undefined,
    resolvers: RhiScene4BglCustomResolvers,
  ): BindGroupEntry {
    const tb = binding?.kind === 'texture' ? binding : undefined;
    const is3d = entry.kind === 'texture-3d';
    const isCube = entry.kind === 'texture-cube' || tb?.cubeView === true;
    const isArray = entry.kind === 'texture-2d-array';
    const bound =
      tb?.textureId === undefined
        ? undefined
        : is3d
          ? resolvers.resolve3dTexture?.(tb.textureId)
          : isCube
            ? resolvers.resolveCubeTexture(tb.textureId)
            : isArray
              ? resolvers.resolveArrayTexture?.(tb.textureId)
              : resolvers.resolveTexture(tb.textureId);
    const fallback = is3d
      ? this.getOrCreateDefaultWhite3dView()
      : isCube
        ? this.defaultEnvCubeView
        : isArray
          ? this.defaultWhiteArrayView
          : entry.kind === 'texture-depth-2d'
            ? this.defaultShadowView
            : this.defaultWhiteView;
    return { binding: entry.binding, resource: { kind: 'textureView', value: bound ?? fallback } };
  }

  private resolveCustomExternalTextureEntry(
    bindingSlot: number,
    binding: KernelCustomMaterialBinding | undefined,
  ): BindGroupEntry {
    const resolved = binding?.kind === 'external-texture' ? binding.resolve?.() : undefined;
    if (resolved !== undefined) {
      return { binding: bindingSlot, resource: resolved };
    }
    return {
      binding: bindingSlot,
      resource: { kind: 'textureView', value: this.defaultWhiteView },
    };
  }

  private resolveCustomEntry(
    entry: KernelCustomMaterialLayoutEntry,
    binding: KernelCustomMaterialBinding | undefined,
    resolvers: RhiScene4BglCustomResolvers,
  ): BindGroupEntry | undefined {
    if (entry.kind === 'uniform-buffer' || entry.kind === 'read-only-storage-buffer') {
      return this.resolveCustomBufferEntry(entry.binding, binding, resolvers);
    }
    if (entry.kind === 'texture-external') {
      return this.resolveCustomExternalTextureEntry(entry.binding, binding);
    }
    if (
      entry.kind === 'sampler-filtering' ||
      entry.kind === 'sampler-non-filtering' ||
      entry.kind === 'sampler-comparison'
    ) {
      return this.resolveCustomSamplerEntry(entry, binding, resolvers);
    }
    return this.resolveCustomTextureEntry(entry, binding, resolvers);
  }

  createCustomMaterialBindGroup(
    layoutEntries: readonly KernelCustomMaterialLayoutEntry[],
    uniform: { readonly buffer: Buffer; readonly offset: number; readonly size: number },
    bindings: readonly KernelCustomMaterialBinding[] | undefined,
    resolvers: RhiScene4BglCustomResolvers,
  ): BindGroup | undefined {
    const customLayout = this.getOrCreateCustomMaterialLayout(layoutEntries);
    if (customLayout === undefined) return undefined;
    const bySlot = new Map<number, KernelCustomMaterialBinding>();
    if (bindings !== undefined) {
      for (let i = 0; i < bindings.length; i++) {
        const b = bindings[i] as KernelCustomMaterialBinding;
        bySlot.set(b.binding, b);
      }
    }
    const bgEntries: BindGroupEntry[] = [
      { binding: 0, resource: { kind: 'buffer', value: uniform } },
    ];
    for (let i = 0; i < layoutEntries.length; i++) {
      const entry = layoutEntries[i] as KernelCustomMaterialLayoutEntry;
      const resolved = this.resolveCustomEntry(entry, bySlot.get(entry.binding), resolvers);
      if (resolved === undefined) return undefined;
      bgEntries.push(resolved);
    }
    const res = this.device.createBindGroup({
      label: 'kernel.4bgl.custom-material-bg',
      layout: customLayout.bgl,
      entries: bgEntries,
    });
    return res.ok ? res.value : undefined;
  }

  setLightFunctionAtlas(
    bindings: import('./contract.js').KernelLightFunctionAtlasBindings | undefined,
  ): void {
    const previous = this.lightFunctionAtlas;
    if (
      previous?.atlasView === bindings?.atlasView &&
      previous?.infoBuffer === bindings?.infoBuffer &&
      previous?.infoBufferByteSize === bindings?.infoBufferByteSize
    )
      return;
    this.lightFunctionAtlas = bindings;
    this.rebuildDefaultMeshSceneBg();
  }

  setLightModifiers(
    modifiers: import('./contract.js').KernelLightModifierBindings | undefined,
  ): void {
    const previous = this.lightModifiers;
    if (
      previous?.iesView === modifiers?.iesView &&
      previous?.cookieView === modifiers?.cookieView &&
      previous?.sampler === modifiers?.sampler &&
      previous?.infoBuffer === modifiers?.infoBuffer &&
      previous?.infoBufferByteSize === modifiers?.infoBufferByteSize
    )
      return;
    this.lightModifiers = modifiers;
    this.rebuildDefaultMeshSceneBg();
  }

  createMeshSceneBindGroup(
    shadowView?: TextureView,
    envCubeView?: TextureView,
    backdropView?: TextureView,
  ): BindGroup | undefined {
    if (shadowView === undefined && envCubeView === undefined && backdropView === undefined) {
      return this.meshSceneBindGroup;
    }
    const sh = shadowView ?? this.defaultShadowView;
    const env = envCubeView ?? this.defaultEnvCubeView;
    const bg = backdropView ?? this.defaultWhiteView;
    let byEnv = this.shadowMeshSceneBgs.get(sh);
    let byBg = byEnv?.get(env);
    const cached = byBg?.get(bg);
    if (cached !== undefined) return cached;
    const res = this.device.createBindGroup({
      label: 'kernel.4bgl.mesh-scene-shadow-bg',
      layout: this.bglMeshScene,
      entries: [
        { binding: 0, resource: { kind: 'buffer', value: { buffer: this.sceneObjectsBuf } } },
        {
          binding: 1,
          resource: {
            kind: 'buffer',
            value: this.currentLightsSlice ?? { buffer: this.sceneLightsBuf },
          },
        },
        { binding: 2, resource: { kind: 'textureView', value: sh } },
        { binding: 3, resource: { kind: 'sampler', value: this.shadowSampler } },
        { binding: 4, resource: { kind: 'buffer', value: { buffer: this.skinJointsBuf } } },
        { binding: 5, resource: { kind: 'textureView', value: env } },
        { binding: 6, resource: { kind: 'sampler', value: this.envCubeSampler } },
        { binding: 7, resource: { kind: 'textureView', value: bg } },
        ...lightFunctionBindGroupEntries(
          supportsSceneLightFunctionAtlas(this.device),
          this.defaultWhiteView,
          this.sceneLightsBuf,
          this.lightFunctionAtlas,
        ),
        ...lightModifierBindGroupEntries(
          supportsSceneLightFunctionAtlas(this.device),
          this.defaultWhiteArrayView,
          this.envCubeSampler,
          this.sceneLightsBuf,
          this.lightModifiers,
        ),
        {
          binding: 14,
          resource: {
            kind: 'buffer',
            value: this.currentLightTreeSlice ?? { buffer: this.sceneLightTreeBuf },
          },
        },
      ],
    });
    if (!res.ok) return undefined;
    if (byEnv === undefined) {
      byEnv = new WeakMap();
      this.shadowMeshSceneBgs.set(sh, byEnv);
    }
    if (byBg === undefined) {
      byBg = new WeakMap();
      byEnv.set(env, byBg);
    }
    byBg.set(bg, res.value);
    return res.value;
  }

  private rebuildDefaultMeshSceneBg(): void {
    this.shadowMeshSceneBgs = new WeakMap();
    const res = this.device.createBindGroup({
      label: 'kernel.4bgl.mesh-scene-bg',
      layout: this.bglMeshScene,
      entries: [
        { binding: 0, resource: { kind: 'buffer', value: { buffer: this.sceneObjectsBuf } } },
        {
          binding: 1,
          resource: {
            kind: 'buffer',
            value: this.currentLightsSlice ?? { buffer: this.sceneLightsBuf },
          },
        },
        { binding: 2, resource: { kind: 'textureView', value: this.defaultShadowView } },
        { binding: 3, resource: { kind: 'sampler', value: this.shadowSampler } },
        { binding: 4, resource: { kind: 'buffer', value: { buffer: this.skinJointsBuf } } },
        { binding: 5, resource: { kind: 'textureView', value: this.defaultEnvCubeView } },
        { binding: 6, resource: { kind: 'sampler', value: this.envCubeSampler } },
        { binding: 7, resource: { kind: 'textureView', value: this.defaultWhiteView } },
        ...lightFunctionBindGroupEntries(
          supportsSceneLightFunctionAtlas(this.device),
          this.defaultWhiteView,
          this.sceneLightsBuf,
          this.lightFunctionAtlas,
        ),
        ...lightModifierBindGroupEntries(
          supportsSceneLightFunctionAtlas(this.device),
          this.defaultWhiteArrayView,
          this.envCubeSampler,
          this.sceneLightsBuf,
          this.lightModifiers,
        ),
        {
          binding: 14,
          resource: {
            kind: 'buffer',
            value: this.currentLightTreeSlice ?? { buffer: this.sceneLightTreeBuf },
          },
        },
      ],
    });
    if (res.ok) this.meshSceneBindGroup = res.value;
  }

  dispose(): void {
    this.shadowMeshSceneBgs = new WeakMap();
    this.customMatLayouts.clear();
    this.layeredNoopPipelines.clear();
    this.layeredNoopShader = undefined;
    if (this.defaultWhite3dTex !== undefined) {
      this.device.destroyTexture(this.defaultWhite3dTex);
      this.defaultWhite3dTex = undefined;
      this.defaultWhite3dView = undefined;
    }
    if (this.defaultStorageBuf !== undefined) {
      this.device.destroyBuffer(this.defaultStorageBuf);
      this.defaultStorageBuf = undefined;
    }
    this.device.destroyBuffer(this.frameUniformBuf);
    this.device.destroyBuffer(this.sceneObjectsBuf);
    this.device.destroyBuffer(this.sceneLightsBuf);
    this.device.destroyBuffer(this.sceneLightTreeBuf);
    this.device.destroyBuffer(this.skinJointsBuf);
    this.device.destroyBuffer(this.instanceRowsBuf);
    this.device.destroyTexture(this.defaultWhiteTex);
    this.device.destroyTexture(this.defaultNormalTex);
    this.device.destroyTexture(this.defaultShadowTex);
    this.device.destroyTexture(this.defaultEnvCubeTex);
  }
}

/**
 * Identity-keyed BindGroup cache for fullscreen/post/compute passes.
 * Eliminates per-frame `device.createBindGroup` calls (and rhi-debug bootstrap growth)
 * while automatically invalidating whenever any referenced Buffer/TextureView/Sampler
 * is reallocated with a new object identity.
 */
export interface BindGroupLayoutProvider {
  getBindGroupLayout(index: number): BindGroupLayout;
}

interface FlatBindGroupEntry {
  readonly key: Int32Array;
  readonly bg: BindGroup;
}

const MAX_FLAT_BG_CACHE_ENTRIES = 2048;

function hashFlatKey(keyWords: Int32Array, len: number): number {
  let h = 0x811c9dc5 | 0;
  for (let i = 0; i < len; i++) {
    h ^= keyWords[i] as number;
    h = Math.imul(h, 0x01000193);
  }
  return h;
}

function flatKeysEqual(stored: Int32Array, probe: Int32Array, len: number): boolean {
  if (stored.length !== len) return false;
  for (let i = 0; i < len; i++) {
    if (stored[i] !== probe[i]) return false;
  }
  return true;
}

export class FrameBindGroupCache {
  private readonly objIds = new WeakMap<object, number>();
  private readonly layouts = new WeakMap<object, Map<number, BindGroupLayout>>();
  private readonly cache = new Map<string, BindGroup>();
  private readonly flatBuckets = new Map<number, FlatBindGroupEntry | FlatBindGroupEntry[]>();
  private flatCount = 0;
  private nextObjId = 1;

  idOf(obj: object): number {
    let id = this.objIds.get(obj);
    if (id === undefined) {
      id = this.nextObjId++;
      this.objIds.set(obj, id);
    }
    return id;
  }

  lookupFlat(keyWords: Int32Array, len: number): BindGroup | undefined {
    const h = hashFlatKey(keyWords, len);
    const bucket = this.flatBuckets.get(h);
    if (bucket === undefined) return undefined;
    if (!Array.isArray(bucket)) {
      return flatKeysEqual(bucket.key, keyWords, len) ? bucket.bg : undefined;
    }
    for (let i = 0; i < bucket.length; i++) {
      const entry = bucket[i] as FlatBindGroupEntry;
      if (flatKeysEqual(entry.key, keyWords, len)) return entry.bg;
    }
    return undefined;
  }

  storeFlat(keyWords: Int32Array, len: number, bg: BindGroup): void {
    if (this.flatCount >= MAX_FLAT_BG_CACHE_ENTRIES) {
      this.flatBuckets.clear();
      this.flatCount = 0;
    }
    const h = hashFlatKey(keyWords, len);
    const entry: FlatBindGroupEntry = { key: keyWords.slice(0, len), bg };
    const existing = this.flatBuckets.get(h);
    if (existing === undefined) {
      this.flatBuckets.set(h, entry);
    } else if (Array.isArray(existing)) {
      existing.push(entry);
    } else {
      this.flatBuckets.set(h, [existing, entry]);
    }
    this.flatCount += 1;
  }

  getOrCreateLayout(
    pso: object,
    groupIndex: number,
    provider: BindGroupLayoutProvider,
  ): BindGroupLayout {
    let byGroup = this.layouts.get(pso);
    if (byGroup === undefined) {
      byGroup = new Map();
      this.layouts.set(pso, byGroup);
    }
    let layout = byGroup.get(groupIndex);
    if (layout === undefined) {
      layout = provider.getBindGroupLayout(groupIndex);
      byGroup.set(groupIndex, layout);
    }
    return layout;
  }

  getOrCreate(
    device: RhiDevice,
    pso: object,
    groupIndex: number,
    layoutOrProvider: BindGroupLayout | BindGroupLayoutProvider,
    entries: readonly import('@forgeax/engine-rhi').BindGroupEntry[],
  ): BindGroup | undefined {
    let key = `${this.idOf(pso)}:${groupIndex}`;
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i] as import('@forgeax/engine-rhi').BindGroupEntry;
      const r = e.resource;
      if (r.kind === 'buffer') {
        key += `|${e.binding}b${this.idOf(r.value.buffer as unknown as object)}:${r.value.offset ?? 0}:${r.value.size ?? -1}`;
      } else {
        key += `|${e.binding}${r.kind[0]}${this.idOf(r.value as unknown as object)}`;
      }
    }
    const cached = this.cache.get(key);
    if (cached !== undefined) return cached;
    if (this.cache.size >= 512) this.cache.clear();
    const layout =
      typeof (layoutOrProvider as Partial<BindGroupLayoutProvider>).getBindGroupLayout ===
      'function'
        ? this.getOrCreateLayout(pso, groupIndex, layoutOrProvider as BindGroupLayoutProvider)
        : (layoutOrProvider as BindGroupLayout);
    const bgRes = device.createBindGroup({ layout, entries });
    if (!bgRes.ok) return undefined;
    this.cache.set(key, bgRes.value);
    return bgRes.value;
  }

  clear(): void {
    this.cache.clear();
    this.flatBuckets.clear();
    this.flatCount = 0;
  }
}
