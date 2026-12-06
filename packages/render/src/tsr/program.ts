import type {
  BindGroupLayout,
  BindGroupLayoutEntry,
  ComputePipeline,
  Sampler,
  TextureFormat,
} from '@forgeax/engine-rhi';
import {
  TSR_ANALYZE_FRAGMENT_WGSL,
  TSR_ANALYZE_WGSL,
  TSR_CLAMP_FRAGMENT_WGSL,
  TSR_CLAMP_MEASURE_WGSL,
  TSR_CLAMP_WGSL,
  TSR_DILATE_FRAGMENT_VELOCITY_WGSL,
  TSR_DILATE_FRAGMENT_WGSL,
  TSR_DILATE_VELOCITY_WGSL,
  TSR_DILATE_WGSL,
  TSR_FAST_REJECT_FRAGMENT_WGSL,
  TSR_FAST_REJECT_WGSL,
  TSR_FLICKER_LUMA_FRAGMENT_WGSL,
  TSR_FLICKER_LUMA_WGSL,
  TSR_MEASURE_FRAGMENT_WGSL,
  TSR_MEASURE_WGSL,
  TSR_MOIRE_CLAMP_FRAGMENT_WGSL,
  TSR_MOIRE_CLAMP_MEASURE_WGSL,
  TSR_MOIRE_CLAMP_WGSL,
  TSR_MOIRE_HISTORY_FRAGMENT_WGSL,
  TSR_MOIRE_HISTORY_WGSL,
  TSR_MOIRE_MEASURE_FRAGMENT_WGSL,
  TSR_MOIRE_MEASURE_WGSL,
  TSR_MOIRE_UPDATE_FRAGMENT_WGSL,
  TSR_MOIRE_UPDATE_HISTORY_WGSL,
  TSR_MOIRE_UPDATE_WGSL,
  TSR_MOIRE_WGSL,
  TSR_RECONSTRUCT_FRAGMENT_WGSL,
  TSR_RECONSTRUCT_HALF_WGSL,
  TSR_RECONSTRUCT_LEAN_HALF_WGSL,
  TSR_RECONSTRUCT_LEAN_WGSL,
  TSR_RECONSTRUCT_WGSL,
  TSR_REJECT_FRAGMENT_WGSL,
  TSR_REJECT_FUSED_WGSL,
  TSR_REJECT_WGSL,
  TSR_RESOLVE_FRAGMENT_WGSL,
  TSR_RESOLVE_WGSL,
  TSR_RESURRECT_CLAMP_FRAGMENT_WGSL,
  TSR_RESURRECT_CLAMP_MEASURE_WGSL,
  TSR_RESURRECT_CLAMP_WGSL,
  TSR_RESURRECT_GUIDE_FRAGMENT_WGSL,
  TSR_RESURRECT_GUIDE_WGSL,
  TSR_RESURRECT_MEASURE_FRAGMENT_WGSL,
  TSR_RESURRECT_MEASURE_WGSL,
  TSR_SPATIAL_FRAGMENT_WGSL,
  TSR_SPATIAL_WGSL,
  tsrFloat16Source,
} from '@forgeax/engine-shader';
import { createRasterState } from '../raster-graph-state';
import type { RenderPipelineFrame } from '../render-pipeline';
import { TSR_ANALYSIS_FORMATS } from './layout';

/** Input-lattice stages (UE DilateVelocity, analysis, fused/multi-pass moire and shading rejection) and output-lattice reconstruction and history resolve. */
export type TsrStage = keyof typeof STAGES;

interface StageDescriptor {
  readonly entry: string;
  readonly sampled: number;
  readonly formats: readonly TextureFormat[];
  /** Dilation reads the temporal tuple as uint and binds the depth and view uniforms. */
  readonly velocity?: {
    readonly temporal: number;
    readonly compute: string;
    readonly raster: string;
  };
  /** Bindings sampled with linear filtering; every other texture is read by texel load. */
  readonly filtered?: readonly number[];
  /** Compute workgroup tile width/height (default 8; fused LDS passes use 16). */
  readonly workgroupSize?: 8 | 16;
  readonly compute: string;
  readonly raster: string;
}

const HDR = 'rgba16float';
const CLAMP: StageDescriptor = {
  entry: 'tsr_clamp',
  sampled: 2,
  formats: [HDR, HDR],
  workgroupSize: 16,
  compute: TSR_CLAMP_WGSL,
  raster: TSR_CLAMP_FRAGMENT_WGSL,
};
const STAGES = {
  dilate: {
    entry: 'tsr_dilate',
    sampled: 1,
    formats: [TSR_ANALYSIS_FORMATS.dilated, TSR_ANALYSIS_FORMATS.dilateEdge],
    compute: TSR_DILATE_WGSL,
    raster: TSR_DILATE_FRAGMENT_WGSL,
    velocity: {
      temporal: 0,
      compute: TSR_DILATE_VELOCITY_WGSL,
      raster: TSR_DILATE_FRAGMENT_VELOCITY_WGSL,
    },
  },
  analyze: {
    entry: 'tsr_analyze',
    sampled: 7,
    formats: [HDR, HDR, TSR_ANALYSIS_FORMATS.moire, TSR_ANALYSIS_FORMATS.decimate],
    filtered: [2],
    compute: TSR_ANALYZE_WGSL,
    raster: TSR_ANALYZE_FRAGMENT_WGSL,
  },
  // UE DecimateHistory resurrection reprojection of the persistent snapshot guide.
  resurrectGuide: {
    entry: 'tsr_resurrect_guide',
    sampled: 2,
    formats: [HDR],
    filtered: [1],
    compute: TSR_RESURRECT_GUIDE_WGSL,
    raster: TSR_RESURRECT_GUIDE_FRAGMENT_WGSL,
  },
  flickerLuma: {
    entry: 'tsr_flicker_luma',
    sampled: 1,
    formats: [TSR_ANALYSIS_FORMATS.flickerLuma],
    compute: TSR_FLICKER_LUMA_WGSL,
    raster: TSR_FLICKER_LUMA_FRAGMENT_WGSL,
  },
  // Fused single-pass compute UE ComputeMoireError (16x16 LDS tile).
  moire: {
    entry: 'tsr_moire',
    sampled: 5,
    formats: [TSR_ANALYSIS_FORMATS.moire, HDR],
    workgroupSize: 16,
    compute: TSR_MOIRE_WGSL,
    raster: TSR_MOIRE_HISTORY_FRAGMENT_WGSL,
  },
  // 2-stage half-fused compute UE ComputeMoireError (24x24 LDS tiles < 8 KB).
  moireClampMeasure: {
    entry: 'tsr_moire_clamp_measure',
    sampled: 3,
    formats: [HDR],
    workgroupSize: 16,
    compute: TSR_MOIRE_CLAMP_MEASURE_WGSL,
    raster: TSR_MOIRE_MEASURE_FRAGMENT_WGSL,
  },
  moireUpdateHistory: {
    entry: 'tsr_moire_update_history',
    sampled: 6,
    formats: [TSR_ANALYSIS_FORMATS.moire, 'r32float'],
    workgroupSize: 16,
    compute: TSR_MOIRE_UPDATE_HISTORY_WGSL,
    raster: TSR_MOIRE_HISTORY_FRAGMENT_WGSL,
  },
  // Multi-pass UE ComputeMoireError (20x20 LDS 16x16 compute tiles + raster fallback).
  moireClamp: {
    entry: 'tsr_moire_clamp',
    sampled: 3,
    formats: [HDR],
    workgroupSize: 16,
    compute: TSR_MOIRE_CLAMP_WGSL,
    raster: TSR_MOIRE_CLAMP_FRAGMENT_WGSL,
  },
  moireMeasure: {
    entry: 'tsr_moire_measure',
    sampled: 1,
    formats: [HDR],
    workgroupSize: 16,
    compute: TSR_MOIRE_MEASURE_WGSL,
    raster: TSR_MOIRE_MEASURE_FRAGMENT_WGSL,
  },
  moireUpdate: {
    entry: 'tsr_moire_update',
    sampled: 3,
    formats: [HDR],
    workgroupSize: 16,
    compute: TSR_MOIRE_UPDATE_WGSL,
    raster: TSR_MOIRE_UPDATE_FRAGMENT_WGSL,
  },
  moireHistory: {
    entry: 'tsr_moire_history',
    sampled: 5,
    formats: [TSR_ANALYSIS_FORMATS.moire, HDR],
    workgroupSize: 16,
    compute: TSR_MOIRE_HISTORY_WGSL,
    raster: TSR_MOIRE_HISTORY_FRAGMENT_WGSL,
  },
  clamp: CLAMP,
  // 2-stage half-fused compute AnnihilateMutually3x3 + MeasureRejection (24x24 LDS < 8 KB).
  clampMeasure: {
    entry: 'tsr_clamp_measure',
    sampled: 3,
    formats: [HDR, HDR],
    workgroupSize: 16,
    compute: TSR_CLAMP_MEASURE_WGSL,
    raster: TSR_MEASURE_FRAGMENT_WGSL,
  },
  // 2-stage half-fused compute resurrection AnnihilateMutually3x3 + MeasureRejection (24x24 ballot + LDS < 8 KB).
  resurrectClampMeasure: {
    entry: 'tsr_resurrect_clamp_measure',
    sampled: 3,
    formats: [HDR, HDR],
    workgroupSize: 16,
    compute: TSR_RESURRECT_CLAMP_MEASURE_WGSL,
    raster: TSR_RESURRECT_MEASURE_FRAGMENT_WGSL,
  },
  // UE AnnihilateMutually3x3 of the input and the resurrected guide (usf:764-767) with clampEnergy ballot.
  resurrectClamp: {
    entry: 'tsr_clamp',
    sampled: 3,
    formats: [HDR, HDR],
    workgroupSize: 16,
    compute: TSR_RESURRECT_CLAMP_WGSL,
    raster: TSR_RESURRECT_CLAMP_FRAGMENT_WGSL,
  },
  resurrectMeasure: {
    entry: 'tsr_resurrect_measure',
    sampled: 4,
    formats: [HDR, HDR],
    workgroupSize: 16,
    compute: TSR_RESURRECT_MEASURE_WGSL,
    raster: TSR_RESURRECT_MEASURE_FRAGMENT_WGSL,
  },
  measure: {
    entry: 'tsr_measure',
    sampled: 4,
    formats: [HDR, HDR],
    workgroupSize: 16,
    compute: TSR_MEASURE_WGSL,
    raster: TSR_MEASURE_FRAGMENT_WGSL,
  },
  reject: {
    entry: 'tsr_reject',
    sampled: 8,
    formats: [TSR_ANALYSIS_FORMATS.guide, TSR_ANALYSIS_FORMATS.decision],
    workgroupSize: 16,
    compute: TSR_REJECT_WGSL,
    raster: TSR_REJECT_FRAGMENT_WGSL,
  },
  // Fused single-pass compute UE TSRRejectShading (16x16 LDS tile + workgroup-ballot resurrection).
  rejectFused: {
    entry: 'tsr_reject_fused',
    sampled: 5,
    formats: [TSR_ANALYSIS_FORMATS.guide, TSR_ANALYSIS_FORMATS.decision],
    workgroupSize: 16,
    compute: TSR_REJECT_FUSED_WGSL,
    raster: TSR_REJECT_FRAGMENT_WGSL,
  },
  // Single-pass lightweight temporal shading rejection (opt-in tsrQuality: 'fast').
  fastReject: {
    entry: 'tsr_fast_reject',
    sampled: 6,
    formats: [TSR_ANALYSIS_FORMATS.guide, TSR_ANALYSIS_FORMATS.decision],
    filtered: [2],
    workgroupSize: 16,
    compute: TSR_FAST_REJECT_WGSL,
    raster: TSR_FAST_REJECT_FRAGMENT_WGSL,
  },
  spatial: {
    entry: 'tsr_spatial',
    sampled: 2,
    formats: [TSR_ANALYSIS_FORMATS.spatial],
    compute: TSR_SPATIAL_WGSL,
    raster: TSR_SPATIAL_FRAGMENT_WGSL,
  },
  resolve: {
    entry: 'tsr_resolve',
    sampled: 1,
    formats: [HDR],
    compute: TSR_RESOLVE_WGSL,
    raster: TSR_RESOLVE_FRAGMENT_WGSL,
  },
  reconstruct: {
    entry: 'tsr_reconstruct',
    sampled: 12,
    formats: [HDR, HDR, 'rgba8unorm'],
    filtered: [0, 2, 4, 9, 10],
    compute: TSR_RECONSTRUCT_WGSL,
    raster: TSR_RECONSTRUCT_FRAGMENT_WGSL,
  },
} satisfies Readonly<Record<string, StageDescriptor>>;

/** Whether a stage reads raw scene geometry and so binds the optional velocity reconstruction. */
export function tsrStageUsesScene(stage: TsrStage): boolean {
  return 'velocity' in STAGES[stage];
}

/** Reconstruction and the history resolve evaluate the output lattice; every other stage the input lattice. */
export function tsrStageIsInputDomain(stage: TsrStage): boolean {
  return stage !== 'reconstruct' && stage !== 'resolve';
}

/** Compute workgroup tile dimension for a TSR stage (8x8 default, 16x16 for fused LDS stages). */
export function tsrStageWorkgroupSize(stage: TsrStage): 8 | 16 {
  const descriptor: StageDescriptor = STAGES[stage];
  return descriptor.workgroupSize ?? 8;
}

interface TsrProgram {
  readonly layout: BindGroupLayout;
  readonly pipeline: ComputePipeline;
  readonly sampler: Sampler;
}

/** Both lanes sample the same resources. Only compute binds the output storage textures. */
function inputLayout(
  descriptor: StageDescriptor,
  visibility: number,
  velocity: StageDescriptor['velocity'],
): BindGroupLayoutEntry[] {
  const entries: BindGroupLayoutEntry[] = Array.from(
    { length: descriptor.sampled },
    (_, binding) => ({
      binding,
      visibility,
      texture: {
        sampleType:
          velocity?.temporal === binding
            ? 'uint'
            : descriptor.filtered?.includes(binding)
              ? 'float'
              : 'unfilterable-float',
        viewDimension: '2d',
      },
    }),
  );
  entries.push(
    { binding: descriptor.sampled, visibility, sampler: { type: 'filtering' } },
    { binding: descriptor.sampled + 1, visibility, buffer: { type: 'uniform' } },
  );
  if (velocity !== undefined)
    entries.push(
      { binding: 17, visibility, texture: { sampleType: 'depth', viewDimension: '2d' } },
      { binding: 18, visibility, buffer: { type: 'uniform' } },
    );
  return entries;
}

function stageSampler(frame: RenderPipelineFrame, label: string) {
  return frame.runtime.device
    .createSampler({
      label: `${label}.sampler`,
      minFilter: 'linear',
      magFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    })
    .unwrap();
}

export function createTsrProgram(
  frame: RenderPipelineFrame,
  stage: TsrStage,
  velocity = false,
  writeHalf = false,
  leanReconstruct = false,
  shaderFloat16 = false,
): TsrProgram {
  const factory = frame.runtime.immediateShaderModuleFactory ?? frame.runtime.shaderModuleFactory;
  if (factory === undefined) throw new Error('TSR requires the renderer shader module factory');
  const descriptor: StageDescriptor = STAGES[stage];
  const entry = descriptor.entry;
  const scene = velocity ? descriptor.velocity : undefined;
  const emitHalf = stage === 'reconstruct' && writeHalf;
  const reconstructCode = leanReconstruct
    ? emitHalf
      ? TSR_RECONSTRUCT_LEAN_HALF_WGSL
      : TSR_RECONSTRUCT_LEAN_WGSL
    : emitHalf
      ? TSR_RECONSTRUCT_HALF_WGSL
      : descriptor.compute;
  const rawCode =
    stage === 'reconstruct' ? reconstructCode : (scene?.compute ?? descriptor.compute);
  const useFloat16 = shaderFloat16 && frame.runtime.device.features.has('shader-f16');
  const shader = factory.createShaderModule({
    label: useFloat16 ? `${entry}.f16` : entry,
    code: useFloat16 ? tsrFloat16Source(rawCode) : rawCode,
  });
  if (!shader.ok) throw shader.error;
  const storageStart = descriptor.sampled + 2;
  const baseFormats: readonly TextureFormat[] =
    stage === 'reconstruct' && leanReconstruct ? [HDR, 'rgba8unorm'] : descriptor.formats;
  const formats: readonly TextureFormat[] = emitHalf ? [...baseFormats, HDR] : baseFormats;
  const layout = frame.runtime.device.createBindGroupLayout({
    label: `${entry}.bindings`,
    entries: [
      ...inputLayout(descriptor, 4, scene),
      ...formats.map((format, i) => ({
        binding: storageStart + i,
        visibility: 4,
        storageTexture: { access: 'write-only' as const, format, viewDimension: '2d' as const },
      })),
    ],
  });
  if (!layout.ok) throw layout.error;
  const pipelineLayout = frame.runtime.device.createPipelineLayout({
    label: `${entry}.layout`,
    bindGroupLayouts: [layout.value],
  });
  if (!pipelineLayout.ok) throw pipelineLayout.error;
  const pipeline = frame.runtime.device.createComputePipeline({
    label: entry,
    layout: pipelineLayout.value,
    compute: { module: shader.value, entryPoint: entry },
  });
  if (!pipeline.ok) throw pipeline.error;
  return { layout: layout.value, pipeline: pipeline.value, sampler: stageSampler(frame, entry) };
}

/** The raster lane retains the exact sampled bindings and attachment cohort of each stage. */
export function createTsrRasterProgram(
  frame: RenderPipelineFrame,
  stage: TsrStage,
  velocity = false,
) {
  const descriptor: StageDescriptor = STAGES[stage];
  const scene = velocity ? descriptor.velocity : undefined;
  const state = createRasterState(
    frame,
    scene?.raster ?? descriptor.raster,
    descriptor.entry.replace('_', '-'),
    inputLayout(descriptor, 2, scene),
    'tsr_fullscreen',
    `${descriptor.entry}_fragment`,
    descriptor.formats,
  );
  return { ...state, sampler: stageSampler(frame, state.label) };
}
