import type {
  GraphAccess,
  GraphResourceResolver,
  RenderGraphBuilder,
  RenderGraphError,
} from '@forgeax/engine-render-graph';
import type {
  BindGroup,
  BindGroupLayout,
  Buffer,
  ComputePipeline,
  RhiComputePassEncoder,
  RhiDevice,
  Sampler,
  TextureView,
} from '@forgeax/engine-rhi';
import { err, ok, type Result } from '@forgeax/engine-types';
import {
  bgBuf,
  bglBuf,
  bglSamp,
  bglStorageTex,
  bglTex,
  bgSamp,
  bgView,
  STAGE_C,
} from '../assembly/bgl-helpers';
import { BLOOM_UNIFORM_PARAMS_STRIDE_BYTES } from '../assembly/webgpu-ready-contract';
import { standardBloomAdmitted } from '../bloom-admission';
import { computePipelineError } from '../compute-graph-state';
import type { DeviceScope } from '../device/device-scope';
import { GPU_BUFFER_USAGE_COPY_DST, GPU_BUFFER_USAGE_UNIFORM } from '../gpu-usage';
import type { _InternalRenderPipelineContext } from '../record/render-context';
import { registerScenePipelinePreparation } from '../record/scene-pipeline-preparation';
import type { RenderPipelineFrame, RenderPipelineTarget } from '../render-pipeline';
import { recordContext } from '../world/view-record-context';
import { deviceSupportsShaderFloat16 } from './shader-f16';

const BLOOM_HORIZONTAL_GROUP_X = 64;
const BLOOM_VERTICAL_GROUP_X = 8;
const BLOOM_VERTICAL_GROUP_Y = 32;
const BLOOM_MAX_RADIUS = 22;
const BLOOM_HORIZONTAL_TILE = BLOOM_HORIZONTAL_GROUP_X + 2 * BLOOM_MAX_RADIUS;
const BLOOM_VERTICAL_TILE =
  (BLOOM_VERTICAL_GROUP_Y + 2 * BLOOM_MAX_RADIUS) * BLOOM_VERTICAL_GROUP_X;

export const BLOOM_COMPUTE_FILTER_PASS = 'bloom-filter';

export interface BloomComputeLevelDimensions {
  readonly width: number;
  readonly height: number;
}

export interface BloomComputeFilterTargets {
  readonly sources: readonly RenderPipelineTarget[];
  readonly horizontal: readonly RenderPipelineTarget[];
  readonly vertical: readonly RenderPipelineTarget[];
  readonly levels: readonly BloomComputeLevelDimensions[];
  readonly shaderFloat16?: boolean | undefined;
}

/** Shared-memory horizontal and vertical separable Gaussian Bloom filter kernels. */
export function bloomFilterComputeSource(f16 = false): string {
  const prelude = f16 ? 'enable f16;\n' : '';
  const tileType = f16 ? 'vec4<f16>' : 'vec4<f32>';
  const packTile = f16
    ? 'vec4<f16>(vec3<f16>(clamp(texel, vec3<f32>(0.0), vec3<f32>(65504.0))), 0.0h)'
    : 'vec4<f32>(texel, 0.0)';
  return /* wgsl */ `${prelude}struct BloomFilterComputeParams {
  level: f32,
  weight: f32,
  coarserWeight: f32,
  pad: f32,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: BloomFilterComputeParams;
@group(0) @binding(3) var coarser: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;

var<workgroup> rowTile: array<${tileType}, ${BLOOM_HORIZONTAL_TILE}>;
var<workgroup> colTile: array<${tileType}, ${BLOOM_VERTICAL_TILE}>;
var<workgroup> kernelWeights: array<f32, ${BLOOM_MAX_RADIUS}>;

fn bloomGaussianScale(radius: u32) -> f32 {
  let sigma = f32(radius) / 3.0;
  return -0.5 / (sigma * sigma);
}

@compute @workgroup_size(${BLOOM_HORIZONTAL_GROUP_X}, 1, 1)
fn cs_bloom_horizontal(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(global_invocation_id) gid: vec3<u32>,
) {
  let radius = min(6u + 4u * u32(params.level), ${BLOOM_MAX_RADIUS}u);
  let halo = radius - 1u;
  if (lid.x < radius) {
    let scale = bloomGaussianScale(radius);
    kernelWeights[lid.x] = exp(f32(lid.x * lid.x) * scale);
  }
  let dims = vec2<i32>(textureDimensions(src));
  let baseX = i32(wg.x * ${BLOOM_HORIZONTAL_GROUP_X}u) - i32(halo);
  let rowY = i32(wg.y);
  let clampedY = clamp(rowY, 0, dims.y - 1);
  let tileCount = ${BLOOM_HORIZONTAL_GROUP_X}u + 2u * halo;
  for (var s = lid.x; s < tileCount; s += ${BLOOM_HORIZONTAL_GROUP_X}u) {
    let sx = clamp(baseX + i32(s), 0, dims.x - 1);
    let texel = max(textureLoad(src, vec2<i32>(sx, clampedY), 0).rgb, vec3<f32>(0.0));
    rowTile[s] = ${packTile};
  }
  workgroupBarrier();
  if (i32(gid.x) >= dims.x || rowY >= dims.y) { return; }
  let center = lid.x + halo;
  var sum = vec3<f32>(rowTile[center].xyz);
  var total = 1.0;
  for (var k = 1u; k < radius; k++) {
    let w = kernelWeights[k];
    let left = vec3<f32>(rowTile[center - k].xyz);
    let right = vec3<f32>(rowTile[center + k].xyz);
    sum += (left + right) * w;
    total += 2.0 * w;
  }
  let result = clamp(sum / total, vec3<f32>(0.0), vec3<f32>(65504.0));
  textureStore(dst, vec2<i32>(i32(gid.x), rowY), vec4<f32>(result, 1.0));
}

@compute @workgroup_size(${BLOOM_VERTICAL_GROUP_X}, ${BLOOM_VERTICAL_GROUP_Y}, 1)
fn cs_bloom_vertical(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let radius = min(6u + 4u * u32(params.level), ${BLOOM_MAX_RADIUS}u);
  let halo = radius - 1u;
  if (lid.x == 0u && lid.y < radius) {
    let scale = bloomGaussianScale(radius);
    kernelWeights[lid.y] = exp(f32(lid.y * lid.y) * scale);
  }
  let dims = vec2<i32>(textureDimensions(src));
  let colX = i32(wg.x * ${BLOOM_VERTICAL_GROUP_X}u + lid.x);
  let clampedX = clamp(colX, 0, dims.x - 1);
  let baseY = i32(wg.y * ${BLOOM_VERTICAL_GROUP_Y}u) - i32(halo);
  let tileHeight = ${BLOOM_VERTICAL_GROUP_Y}u + 2u * halo;
  for (var s = lid.y; s < tileHeight; s += ${BLOOM_VERTICAL_GROUP_Y}u) {
    let sy = clamp(baseY + i32(s), 0, dims.y - 1);
    let texel = max(textureLoad(src, vec2<i32>(clampedX, sy), 0).rgb, vec3<f32>(0.0));
    colTile[s * ${BLOOM_VERTICAL_GROUP_X}u + lid.x] = ${packTile};
  }
  workgroupBarrier();
  let rowY = i32(wg.y * ${BLOOM_VERTICAL_GROUP_Y}u + lid.y);
  if (colX >= dims.x || rowY >= dims.y) { return; }
  let centerRow = lid.y + halo;
  var sum = vec3<f32>(colTile[centerRow * ${BLOOM_VERTICAL_GROUP_X}u + lid.x].xyz);
  var total = 1.0;
  for (var k = 1u; k < radius; k++) {
    let w = kernelWeights[k];
    let top = vec3<f32>(colTile[(centerRow - k) * ${BLOOM_VERTICAL_GROUP_X}u + lid.x].xyz);
    let bottom = vec3<f32>(colTile[(centerRow + k) * ${BLOOM_VERTICAL_GROUP_X}u + lid.x].xyz);
    sum += (top + bottom) * w;
    total += 2.0 * w;
  }
  var color = (sum / total) * params.weight;
  if (params.coarserWeight > 0.0) {
    let uv = (vec2<f32>(f32(colX), f32(rowY)) + 0.5) / vec2<f32>(dims);
    color += textureSampleLevel(coarser, samp, uv, 0.0).rgb * params.coarserWeight;
  }
  let result = clamp(color, vec3<f32>(0.0), vec3<f32>(65504.0));
  textureStore(dst, vec2<i32>(colX, rowY), vec4<f32>(result, 1.0));
}
`;
}

interface BloomComputePrograms {
  readonly device: RhiDevice;
  readonly f16: boolean;
  readonly horizontalLayout: BindGroupLayout;
  readonly verticalLayout: BindGroupLayout;
  readonly horizontalPipeline: ComputePipeline;
  readonly verticalPipeline: ComputePipeline;
  readonly sampler: Sampler;
  readonly paramsBuffer: Buffer;
  readonly capacityLevels: number;
}

const programsByScope = new WeakMap<DeviceScope, Map<string, BloomComputePrograms>>();

function bloomComputeProgramsKey(f16: boolean, levelCount: number): string {
  return `${f16 ? 'f16' : 'f32'}:${levelCount}`;
}

function createBloomComputePrograms(
  frame: _InternalRenderPipelineContext,
  levelCount: number,
  f16: boolean,
): BloomComputePrograms {
  const { runtime } = frame;
  const device = runtime.device;
  const factory = runtime.immediateShaderModuleFactory ?? runtime.shaderModuleFactory;
  if (factory === undefined) throw computePipelineError(BLOOM_COMPUTE_FILTER_PASS);
  const label = f16 ? `${BLOOM_COMPUTE_FILTER_PASS}-f16` : BLOOM_COMPUTE_FILTER_PASS;
  const module = factory
    .createShaderModule({ code: bloomFilterComputeSource(f16), label })
    .unwrap();
  const horizontalLayout = device
    .createBindGroupLayout({
      label: `${label}-h-bgl`,
      entries: [
        bglTex(0, STAGE_C, 'unfilterable-float', '2d'),
        bglStorageTex(1, STAGE_C, 'rgba16float', '2d', 'write-only'),
        bglBuf(2, STAGE_C, 'uniform', undefined, 16),
      ],
    })
    .unwrap();
  const verticalLayout = device
    .createBindGroupLayout({
      label: `${label}-v-bgl`,
      entries: [
        bglTex(0, STAGE_C, 'unfilterable-float', '2d'),
        bglStorageTex(1, STAGE_C, 'rgba16float', '2d', 'write-only'),
        bglBuf(2, STAGE_C, 'uniform', undefined, 16),
        bglTex(3, STAGE_C, 'float', '2d'),
        bglSamp(4, STAGE_C, 'filtering'),
      ],
    })
    .unwrap();
  const horizontalPipeline = device
    .createComputePipeline({
      label: `${label}-h`,
      layout: device
        .createPipelineLayout({ label: `${label}-h-pl`, bindGroupLayouts: [horizontalLayout] })
        .unwrap(),
      compute: { module, entryPoint: 'cs_bloom_horizontal' },
    })
    .unwrap();
  const verticalPipeline = device
    .createComputePipeline({
      label: `${label}-v`,
      layout: device
        .createPipelineLayout({ label: `${label}-v-pl`, bindGroupLayouts: [verticalLayout] })
        .unwrap(),
      compute: { module, entryPoint: 'cs_bloom_vertical' },
    })
    .unwrap();
  const sampler = device
    .createSampler({
      label: `${label}-sampler`,
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    .unwrap();
  const paramsBuffer = device
    .createBuffer({
      label: `${label}-params`,
      size: levelCount * BLOOM_UNIFORM_PARAMS_STRIDE_BYTES,
      usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
      mappedAtCreation: false,
    })
    .unwrap();
  return {
    device,
    f16,
    horizontalLayout,
    verticalLayout,
    horizontalPipeline,
    verticalPipeline,
    sampler,
    paramsBuffer,
    capacityLevels: levelCount,
  };
}

function getOrCreateBloomComputePrograms(
  frame: _InternalRenderPipelineContext,
  levelCount: number,
  requestedF16: boolean,
  local: Map<string, BloomComputePrograms>,
): BloomComputePrograms {
  const f16 = requestedF16 && deviceSupportsShaderFloat16(frame.runtime.device);
  const scope = recordContext(frame.runtime).deviceScope;
  const key = bloomComputeProgramsKey(f16, levelCount);
  if (scope?.isAlive()) {
    let scoped = programsByScope.get(scope);
    if (scoped === undefined) {
      scoped = new Map();
      programsByScope.set(scope, scoped);
      scope._adopt('post-effect', scoped, () => {
        for (const entry of scoped?.values() ?? []) {
          entry.device.destroyBuffer(entry.paramsBuffer);
        }
        scoped?.clear();
        programsByScope.delete(scope);
      });
    }
    const existing = scoped.get(key);
    if (existing !== undefined && existing.device === frame.runtime.device) return existing;
    const created = createBloomComputePrograms(frame, levelCount, f16);
    scoped.set(key, created);
    return created;
  }
  const existing = local.get(key);
  if (existing !== undefined && existing.device === frame.runtime.device) return existing;
  const created = createBloomComputePrograms(frame, levelCount, f16);
  local.set(key, created);
  return created;
}

/** Match BloomDraw.writeWeights for unpacked rgba16float storage targets. */
export function writeBloomComputeParams(
  staging: Float32Array,
  levelCount: number,
  radius: number,
): void {
  const scale = 1 - 2 * radius;
  const sum = levelCount * (1 - 0.1 * (levelCount - 1));
  const denom = sum * scale + 1.2 * levelCount * radius;
  const floatsPerSlot = BLOOM_UNIFORM_PARAMS_STRIDE_BYTES / 4;
  for (let level = 0; level < levelCount; level++) {
    const base = level * floatsPerSlot;
    const factor = 1 - 0.2 * level;
    const weight = (factor * scale + 1.2 * radius) / denom;
    staging[base] = level;
    staging[base + 1] = weight;
    staging[base + 2] = level + 1 < levelCount ? 1 : 0;
    staging[base + 3] = 0;
  }
}

interface BloomDispatchSlot {
  program: BloomComputePrograms | undefined;
  src: TextureView | undefined;
  dst: TextureView | undefined;
  coarser: TextureView | undefined;
  group: BindGroup | undefined;
}

function emptySlot(): BloomDispatchSlot {
  return {
    program: undefined,
    src: undefined,
    dst: undefined,
    coarser: undefined,
    group: undefined,
  };
}

function bindHorizontalSlot(
  slot: BloomDispatchSlot,
  programs: BloomComputePrograms,
  level: number,
  src: TextureView,
  dst: TextureView,
  frame: _InternalRenderPipelineContext,
): BindGroup {
  if (slot.group !== undefined && slot.program === programs && slot.src === src && slot.dst === dst)
    return slot.group;
  const group = programs.device
    .createBindGroup({
      label: `bloom-filter-h-${level}-bg`,
      layout: programs.horizontalLayout,
      entries: [
        bgView(0, src),
        bgView(1, dst),
        bgBuf(2, programs.paramsBuffer, level * BLOOM_UNIFORM_PARAMS_STRIDE_BYTES, 16),
      ],
    })
    .unwrap();
  slot.program = programs;
  slot.src = src;
  slot.dst = dst;
  slot.group = group;
  frame.bindGroupCounts.createBindGroup++;
  frame.bindGroupCounts.keys.push(`bloom-filter-h-${level}`);
  return group;
}

function bindVerticalSlot(
  slot: BloomDispatchSlot,
  programs: BloomComputePrograms,
  level: number,
  src: TextureView,
  dst: TextureView,
  coarser: TextureView,
  frame: _InternalRenderPipelineContext,
): BindGroup {
  if (
    slot.group !== undefined &&
    slot.program === programs &&
    slot.src === src &&
    slot.dst === dst &&
    slot.coarser === coarser
  )
    return slot.group;
  const group = programs.device
    .createBindGroup({
      label: `bloom-filter-v-${level}-bg`,
      layout: programs.verticalLayout,
      entries: [
        bgView(0, src),
        bgView(1, dst),
        bgBuf(2, programs.paramsBuffer, level * BLOOM_UNIFORM_PARAMS_STRIDE_BYTES, 16),
        bgView(3, coarser),
        bgSamp(4, programs.sampler),
      ],
    })
    .unwrap();
  slot.program = programs;
  slot.src = src;
  slot.dst = dst;
  slot.coarser = coarser;
  slot.group = group;
  frame.bindGroupCounts.createBindGroup++;
  frame.bindGroupCounts.keys.push(`bloom-filter-v-${level}`);
  return group;
}

function encodeBloomFilterCompute(
  pass: RhiComputePassEncoder,
  internal: _InternalRenderPipelineContext,
  resources: Pick<GraphResourceResolver, 'textureView'>,
  targets: BloomComputeFilterTargets,
  programs: BloomComputePrograms,
  staging: Float32Array,
  hSlots: readonly BloomDispatchSlot[],
  vSlots: readonly BloomDispatchSlot[],
): void {
  const levelCount = targets.sources.length;
  writeBloomComputeParams(staging, levelCount, internal.camera.bloomRadius);
  programs.device.queue.writeBuffer(programs.paramsBuffer, 0, staging).unwrap();
  internal.frameState.bloomFrameReceipts ??= {
    uploadCount: 0,
    bindGroupCount: 0,
    encodeCount: 0,
  };
  const receipts = internal.frameState.bloomFrameReceipts;
  receipts.uploadCount++;
  for (let level = levelCount - 1; level >= 0; level--) {
    const extent = targets.levels[level] as BloomComputeLevelDimensions;
    const srcView = resources
      .textureView((targets.sources[level] as RenderPipelineTarget).view)
      .unwrap();
    const hView = resources
      .textureView((targets.horizontal[level] as RenderPipelineTarget).view)
      .unwrap();
    const vView = resources
      .textureView((targets.vertical[level] as RenderPipelineTarget).view)
      .unwrap();
    const coarserTarget = targets.vertical[level + 1];
    const coarserView =
      coarserTarget === undefined ? hView : resources.textureView(coarserTarget.view).unwrap();

    const hGroup = bindHorizontalSlot(
      hSlots[level] as BloomDispatchSlot,
      programs,
      level,
      srcView,
      hView,
      internal,
    );
    pass.setPipeline(programs.horizontalPipeline);
    pass.setBindGroup(0, hGroup);
    pass.dispatchWorkgroups(Math.ceil(extent.width / BLOOM_HORIZONTAL_GROUP_X), extent.height, 1);

    const vGroup = bindVerticalSlot(
      vSlots[level] as BloomDispatchSlot,
      programs,
      level,
      hView,
      vView,
      coarserView,
      internal,
    );
    pass.setPipeline(programs.verticalPipeline);
    pass.setBindGroup(0, vGroup);
    pass.dispatchWorkgroups(
      Math.ceil(extent.width / BLOOM_VERTICAL_GROUP_X),
      Math.ceil(extent.height / BLOOM_VERTICAL_GROUP_Y),
      1,
    );
    receipts.bindGroupCount += 2;
    receipts.encodeCount += 2;
  }
}

/** Collapse all Bloom horizontal/vertical Gaussian filter passes into one shared-memory compute pass. */
export function addBloomFilterComputePass(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  targets: BloomComputeFilterTargets,
): Result<RenderPipelineTarget, RenderGraphError> {
  const finest = targets.vertical[0];
  const levelCount = targets.sources.length;
  if (
    finest === undefined ||
    targets.horizontal.length !== levelCount ||
    targets.vertical.length !== levelCount ||
    targets.levels.length !== levelCount
  ) {
    return err(computePipelineError(BLOOM_COMPUTE_FILTER_PASS) as unknown as RenderGraphError);
  }
  const accesses: GraphAccess[] = [
    ...targets.sources.map((target) => ({ resource: target.view, usage: 'sampled-read' as const })),
    ...targets.horizontal.map((target) => ({
      resource: target.view,
      usage: 'sampled-storage-write' as const,
    })),
    ...targets.vertical.slice(1).map((target) => ({
      resource: target.view,
      usage: 'sampled-storage-write' as const,
    })),
    { resource: finest.view, usage: 'storage-write' as const },
  ];
  const requestedF16 = targets.shaderFloat16 === true;
  const localPrograms = new Map<string, BloomComputePrograms>();
  const staging = new Float32Array((levelCount * BLOOM_UNIFORM_PARAMS_STRIDE_BYTES) / 4);
  const hSlots = Array.from({ length: levelCount }, emptySlot);
  const vSlots = Array.from({ length: levelCount }, emptySlot);
  registerScenePipelinePreparation(
    graph,
    (frame) => {
      getOrCreateBloomComputePrograms(
        frame as _InternalRenderPipelineContext,
        levelCount,
        requestedF16,
        localPrograms,
      );
      return false;
    },
    'utility',
  );
  const pass = graph.addComputePass(BLOOM_COMPUTE_FILTER_PASS, {
    accesses,
    encodeDirect(encoder, frame, resources) {
      const internal = frame as _InternalRenderPipelineContext;
      if (!standardBloomAdmitted(internal.camera) || !internal.tonemapActive) return;
      const programs = getOrCreateBloomComputePrograms(
        internal,
        levelCount,
        requestedF16,
        localPrograms,
      );
      encodeBloomFilterCompute(
        encoder,
        internal,
        resources,
        targets,
        programs,
        staging,
        hSlots,
        vSlots,
      );
    },
  });
  return pass.ok ? ok(finest) : pass;
}
