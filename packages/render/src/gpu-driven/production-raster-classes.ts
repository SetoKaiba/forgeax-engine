import type {
  GraphAccess,
  GraphBuffer,
  RenderGraphBuilder,
  RenderGraphError,
} from '@forgeax/engine-render-graph';
import type { BindGroup, RenderPipeline, Result, TextureFormat } from '@forgeax/engine-rhi';
import { ok, RhiError } from '@forgeax/engine-rhi';
import type { MaterialShaderArtifact } from '@forgeax/engine-shader';
import type { MaterialRenderState, ResultOk } from '@forgeax/engine-types';
import { materialArtifactProgramIdentity } from '../assembly/material/artifact-program-identity';
import type { MeshGpuHandles } from '../device/gpu-residency';
import {
  GPU_BUFFER_USAGE_COPY_DST,
  GPU_BUFFER_USAGE_INDEX,
  GPU_BUFFER_USAGE_STORAGE,
  GPU_BUFFER_USAGE_UNIFORM,
  GPU_BUFFER_USAGE_VERTEX,
} from '../gpu-usage';
import { artifactAlphaMask, maskedInEarlyPassVariantSet } from '../material-alpha-mask';
import { requireStandardGBufferReceipt } from '../material-program-inputs';
import { seededDepthRenderState } from '../material-render-state';
import { rasterColorFormat } from '../material-stage-constants';
import { SKIN_UNCOVERED_GBUFFER_ENTRY } from '../pbr-pipeline';
import { isForwardShadowColorEntry } from '../pipeline/forward-shadow-admission';
import { PREDEPTH_FRAGMENT_ENTRY } from '../predepth-coverage';
import {
  geometryRenderStateForPass,
  variantSetForCoveragePass,
} from '../record/main-pass-geometry';
import type { RenderSystemInternals } from '../record/render-context';
import {
  STANDARD_FORWARD_SCREEN_FRAGMENT_ENTRY,
  STANDARD_OPAQUE_FRAGMENT_ENTRY,
} from '../record/standard-opaque-entry';
import type { RenderPipelineFrame, RenderPipelineGpuDrivenFilter } from '../render-pipeline';
import type { GpuDrivenBatch } from './batch-topology';
import type { LiveRasterBatch } from './live-raster';
import { withFrameLighting } from './pbr-program';
import { certifiesStockTemporalRaster } from './prepared-draw';
import type { MaterialAbiRasterAdapter } from './production-raster-material';
import type { PreparedBatch } from './production-raster-prepare';
import {
  gpuRasterFilterMatches,
  gpuTemporalEligible,
  isVelocityRasterEntry,
} from './raster-selection';

type MaterialPipelineFactory = NonNullable<RenderSystemInternals['getMaterialShaderPipelineEntry']>;

export type RasterPipelineFor = (
  formats: readonly TextureFormat[],
  formatKey?: string,
  preparation?: boolean,
  sampleCount?: 1 | 4,
  opaqueDepthPrimed?: boolean,
) => Result<RenderPipeline, RhiError>;

/** Select a shader entry from the live pass demand, then specialize its physical attachments. */
export type ProjectedRasterPipelines = (
  fragmentEntry?: string,
  coverageOnly?: boolean,
  seededDepth?: boolean,
) => RasterPipelineFor;

/**
 * Raster classes are the compiled graph's resource facts: pipelines, mesh
 * buffers and bind groups. Batch windows, indirect offsets and
 * representatives are live per-frame facts read at encode.
 */
export interface ProjectedRasterClass {
  readonly predepthCovered: boolean;
  renderState: MaterialRenderState | undefined;
  diagnosticSourceDigest?: string;
  readonly artifact: MaterialShaderArtifact;
  /** Raw authored graphs import this mesh. A stock command binds its live draw row. */
  readonly mesh?: MeshGpuHandles;
  cameraVisit?: boolean;
  readonly vertex?: GraphBuffer;
  readonly index?: GraphBuffer;
  readonly meshBindGroup: BindGroup;
  readonly raster: MaterialAbiRasterAdapter;
  readonly deformation: 'rigid' | 'skin';
  readonly clustered: boolean;
  readonly pipelines: ProjectedRasterPipelines;
}

/**
 * Immutable shader/layout facts of one raster class's pipelines. Worlds, GUIDs
 * and vertex/index allocations cannot split it. Only the private stock
 * recording closure captures the layout, topology, render state and texture
 * mask; raw projections retain per-mesh lazy reads and retry boundaries.
 */
export interface RasterPipelineShape {
  readonly predepthCovered: boolean;
  readonly raster: MaterialAbiRasterAdapter;
  readonly prepared: PreparedBatch | undefined;
  readonly artifact: MaterialShaderArtifact;
  readonly deformation: 'rigid' | 'skin';
  readonly format: TextureFormat;
  readonly sampleCount: 1 | 4;
  readonly rendererRecording: boolean;
  readonly shaderUvSetCount: number;
  readonly stripIndexFormat: 'uint16' | 'uint32' | undefined;
  readonly standardSurfaceDiscards: number;
  readonly layoutProjection: MeshGpuHandles['layoutProjection'] | undefined;
  readonly topology: GpuDrivenBatch['key']['topology'] | undefined;
  readonly renderState: MaterialRenderState | undefined;
  readonly standardTextureMask: number | undefined;
  readonly preparationFactory: MaterialPipelineFactory | undefined;
  readonly visibleSurface: boolean;
  readonly directionalShadowSimple?: boolean;
  readonly leanLighting?: boolean;
  readonly standardLightingSpecialization?: number;
  readonly forwardInlineSsr?: boolean;
}

export function isSingleLayerMediumArtifact(artifact: MaterialShaderArtifact): boolean {
  return artifact.receipt?.surface?.model === 'single-layer-medium';
}

/** Recording shapes share pipelines across batches; raw projections keep one per class. */
export function rasterPipelineShapeKey(shape: RasterPipelineShape): string | undefined {
  if (shape.layoutProjection === undefined) return undefined;
  const { artifact } = shape;
  return JSON.stringify([
    shape.deformation,
    shape.layoutProjection.digest,
    shape.layoutProjection.arrayStride,
    shape.shaderUvSetCount,
    shape.topology,
    shape.directionalShadowSimple === true,
    shape.leanLighting === true,
    shape.standardLightingSpecialization ?? -1,
    shape.forwardInlineSsr === true,
    shape.stripIndexFormat ?? '',
    shape.renderState ?? null,
    shape.standardTextureMask ?? -1,
    shape.standardSurfaceDiscards,
    shape.predepthCovered,
    artifact.material,
    artifact.pass,
    artifact.layoutIdentity,
    artifact.receipt?.sceneIndexEntry ?? '',
    artifact.vertexEntry ?? '',
    artifact.fragmentEntry ?? '',
    artifact.receipt?.receiptIdentity ?? '',
    artifact.receipt?.generation ?? 0,
    artifact.variantSet ?? '',
    artifact.reflectionFallbackOutputAvailable === true,
    isSingleLayerMediumArtifact(artifact),
    materialArtifactProgramIdentity(artifact),
  ]);
}

/** One immutable artifact variant per fragment entry, created on its first use. */
function fragmentArtifact(
  artifact: MaterialShaderArtifact,
  fragmentEntry: string | undefined,
  coverageOnly: boolean,
): MaterialShaderArtifact {
  if (fragmentEntry === undefined) return artifact;
  return {
    ...artifact,
    fragmentEntry,
    ...(isVelocityRasterEntry(fragmentEntry) ? { vertexEntry: 'vs_temporal' } : {}),
    ...(coverageOnly
      ? { variantSet: variantSetForCoveragePass(artifact.variantSet, true) ?? '' }
      : {}),
  };
}

function shapeRenderState(
  shape: RasterPipelineShape,
  selected: MaterialShaderArtifact,
  coverageOnly: boolean,
  seededDepth: boolean,
  opaqueDepthPrimed: boolean,
): MaterialRenderState | undefined {
  const renderState = shape.renderState;
  if (seededDepth && shape.predepthCovered)
    return seededDepthRenderState(renderState, artifactAlphaMask(shape.artifact.variantSet));
  return geometryRenderStateForPass(
    renderState,
    isVelocityRasterEntry(selected.fragmentEntry) ? 'temporal' : 'forward',
    coverageOnly,
    undefined,
    selected.fragmentEntry,
    opaqueDepthPrimed,
  );
}

/**
 * A seeded masked draw tests `equal` against the depth its own alpha test
 * wrote in the prepass, so it selects the program without the alpha discard
 * (maskedInEarlyPassVariantSet). That key is a discard-free opaque row, so it
 * takes the simple receiver like any opaque draw (UE ForwardLightingCommon.ush
 * shares one shadow path for MATERIALBLENDING_SOLID || MATERIALBLENDING_MASKED).
 */
function maskedInEarlyPassArtifact(
  shape: RasterPipelineShape,
  artifact: MaterialShaderArtifact,
): MaterialShaderArtifact {
  const variantSet = maskedInEarlyPassVariantSet(
    artifact.variantSet,
    shape.renderState,
    seededDepthRenderState(shape.renderState, artifactAlphaMask(artifact.variantSet)),
    artifact.fragmentEntry,
  );
  return variantSet === undefined || variantSet === artifact.variantSet
    ? artifact
    : { ...artifact, variantSet };
}

function passArtifact(
  shape: RasterPipelineShape,
  fragmentEntry: string | undefined,
  coverageOnly: boolean,
  seededDepth: boolean,
): MaterialShaderArtifact {
  const artifact = fragmentArtifact(shape.artifact, fragmentEntry, coverageOnly);
  return seededDepth && shape.predepthCovered
    ? maskedInEarlyPassArtifact(shape, artifact)
    : artifact;
}

function buildRasterPipeline(
  shape: RasterPipelineShape,
  artifact: MaterialShaderArtifact,
  formats: readonly TextureFormat[],
  preparation: boolean,
  sampleCount: 1 | 4,
  renderState: MaterialRenderState | undefined,
  forwardColorPass: boolean,
) {
  const layout = shape.layoutProjection ?? shape.prepared?.mesh.layoutProjection;
  const topology = shape.topology ?? shape.prepared?.batch.key.topology;
  if (layout === undefined || topology === undefined)
    throw new Error('A raster pipeline needs its admitted vertex layout and topology');
  return shape.raster.pipeline(
    rasterColorFormat(formats, shape.format),
    sampleCount,
    layout,
    // The producer receipt owns the selected shader's UV ABI.
    shape.shaderUvSetCount,
    topology,
    shape.stripIndexFormat,
    renderState,
    artifact,
    formats.slice(1),
    shape.rendererRecording ? shape.standardTextureMask : shape.prepared?.standardTextureMask,
    forwardColorPass,
    preparation ? shape.preparationFactory : undefined,
    shape.standardSurfaceDiscards,
    forwardColorPass ? shape.standardLightingSpecialization : undefined,
  );
}

/**
 * Artifact and render state are fixed by this graph projection. Only
 * attachment formats vary at encode; the returned function retains one owned
 * result per format set and retries failed admission on the next call.
 */
function pipelineForFragment(
  shape: RasterPipelineShape,
  fragmentEntry: string | undefined,
  coverageOnly = false,
  forwardColorPass = false,
  seededDepth = false,
): RasterPipelineFor {
  // At most four variants per actual attachment tuple (samples x primed depth).
  let firstKey: string | undefined;
  let firstVariant = -1;
  let firstPipeline: ResultOk<RenderPipeline> | undefined;
  let otherPipelines: Map<string, (ResultOk<RenderPipeline> | undefined)[]> | undefined;
  let generalArtifact: MaterialShaderArtifact | undefined;
  let selectedArtifact: MaterialShaderArtifact | undefined;
  return (
    formats,
    formatKey,
    preparation = false,
    sampleCount = shape.sampleCount,
    opaqueDepthPrimed = false,
  ) => {
    const key = formatKey ?? formats.join(',');
    const variant = (sampleCount === 4 ? 2 : 0) + Number(opaqueDepthPrimed);
    const first = key === firstKey && variant === firstVariant;
    let variants = first ? undefined : otherPipelines?.get(key);
    const projected = first ? firstPipeline : variants?.[variant];
    if (projected !== undefined) return shape.rendererRecording ? projected : ok(projected.value);
    generalArtifact ??= passArtifact(shape, fragmentEntry, coverageOnly, seededDepth);
    const renderState = shapeRenderState(
      shape,
      generalArtifact,
      coverageOnly,
      seededDepth,
      opaqueDepthPrimed,
    );
    selectedArtifact ??= forwardColorPass
      ? withFrameLighting(
          generalArtifact,
          shape.directionalShadowSimple === true,
          shape.leanLighting === true,
          shape.forwardInlineSsr === true,
        )
      : generalArtifact;
    const selected = buildRasterPipeline(
      shape,
      selectedArtifact,
      formats,
      preparation,
      sampleCount,
      renderState,
      forwardColorPass,
    );
    // Both specializations preserve the general program's output. While a
    // specialized PSO builds, the frame draws with that general program;
    // the fallback is not retained, so the selected PSO takes over once ready.
    if (!selected.ok && selectedArtifact !== generalArtifact) {
      const general = buildRasterPipeline(
        shape,
        generalArtifact,
        formats,
        preparation,
        sampleCount,
        renderState,
        forwardColorPass,
      );
      if (general.ok && !preparation) return shape.rendererRecording ? general : ok(general.value);
    }
    if (selected.ok) {
      // A pass usually has one attachment and sample configuration. Only a second
      // demand needs a lookup table; each stored result owns its RHI value.
      const owned = ok(selected.value);
      if (firstPipeline === undefined) {
        firstKey = key;
        firstVariant = variant;
        firstPipeline = owned;
      } else {
        if (variants === undefined) {
          otherPipelines ??= new Map();
          variants = [];
          otherPipelines.set(key, variants);
        }
        variants[variant] = owned;
      }
    }
    return selected;
  };
}

function rasterEntry(
  requested: string | undefined,
  template: boolean,
  medium: boolean,
  gbuffer: string,
): string | undefined {
  switch (requested) {
    case PREDEPTH_FRAGMENT_ENTRY:
    case 'fs_temporal':
    case 'fs_scene_velocity':
    case 'fs_temporal_depth':
    case 'fs_gbuffer_compact':
      return requested;
    case 'fs_gbuffer':
      return gbuffer;
    case 'fs_nearest_layer':
    case 'fs_color':
      return medium ? requested : undefined;
    case STANDARD_FORWARD_SCREEN_FRAGMENT_ENTRY:
    case STANDARD_OPAQUE_FRAGMENT_ENTRY:
      return template ? requested : undefined;
    default:
      return undefined;
  }
}

export function createRasterPipelines(shape: RasterPipelineShape): ProjectedRasterPipelines {
  const { artifact } = shape;
  const template = artifact.fragmentEntry === undefined || artifact.fragmentEntry === 'fs_main';
  const medium = isSingleLayerMediumArtifact(artifact);
  const gbuffer =
    shape.deformation === 'skin' && shape.visibleSurface
      ? SKIN_UNCOVERED_GBUFFER_ENTRY
      : 'fs_gbuffer';
  const direct: Record<string, RasterPipelineFor | undefined> = {};
  let seeded: Map<string | undefined, RasterPipelineFor> | undefined;
  return (requested, coverageOnly = false, seededDepth = false) => {
    if (seededDepth) {
      const entry =
        template &&
        (requested === STANDARD_OPAQUE_FRAGMENT_ENTRY ||
          requested === STANDARD_FORWARD_SCREEN_FRAGMENT_ENTRY ||
          isForwardShadowColorEntry(requested))
          ? requested
          : undefined;
      const known = seeded?.get(entry);
      if (known !== undefined) return known;
      const next = pipelineForFragment(shape, entry, false, true, true);
      seeded ??= new Map();
      seeded.set(entry, next);
      return next;
    }
    const entry = rasterEntry(requested, template, medium, gbuffer);
    const coverage = entry === 'fs_temporal' && coverageOnly;
    const key = coverage ? 'fs_temporal:coverage' : (entry ?? '');
    const known = direct[key];
    if (known !== undefined) return known;
    const forwardColor =
      entry === undefined ||
      entry === STANDARD_OPAQUE_FRAGMENT_ENTRY ||
      entry === STANDARD_FORWARD_SCREEN_FRAGMENT_ENTRY;
    const build = pipelineForFragment(shape, entry, coverage, forwardColor);
    const next: RasterPipelineFor =
      entry === 'fs_gbuffer_compact'
        ? (...args) => {
            requireStandardGBufferReceipt(artifact.receipt, true);
            return build(...args);
          }
        : build;
    direct[key] = next;
    return next;
  };
}

/** Raw graphs retain each Mesh resolver; physical aliases admit later compatible bindings. */
export function rasterClassProjectionKey(
  live: LiveRasterBatch,
  rendererRecording: boolean,
): string {
  return rendererRecording
    ? live.recordingClassKey
    : `${live.classKey}:mesh:${live.batch.key.assetHandle}`;
}

function hasNoForwardOutput(
  batch: ProjectedRasterClass,
  rendererRecording: boolean,
  fragmentEntryPoint: string | undefined,
  coverageOnly: boolean,
): boolean {
  const state = batch.renderState;
  // The built-in Unlit program has no storage side effects. Keep its source
  // and GPU ownership (including shadow work), but record no ordinary color
  // draw when it writes neither attachments nor depth/stencil. Raw callers,
  // custom entries and coverage overrides retain their observable recording.
  return (
    rendererRecording &&
    !coverageOnly &&
    batch.artifact.material === 'forgeax::default-unlit' &&
    batch.artifact.pass === 'forward' &&
    (batch.artifact.fragmentEntry === undefined || batch.artifact.fragmentEntry === 'fs_main') &&
    (batch.artifact.vertexEntry === undefined ||
      batch.artifact.vertexEntry === 'vs_main' ||
      batch.artifact.vertexEntry === 'vs_scene_index') &&
    (fragmentEntryPoint === undefined ||
      fragmentEntryPoint === STANDARD_OPAQUE_FRAGMENT_ENTRY ||
      fragmentEntryPoint === STANDARD_FORWARD_SCREEN_FRAGMENT_ENTRY) &&
    state?.colorWriteMask === 0 &&
    state.depthWriteEnabled === false &&
    state.stencil === undefined &&
    state.outputs === undefined
  );
}

/** The compiled class a live batch draws with in this pass, or none. */
export function rasterClassFor(
  rasterClasses: ReadonlyMap<string, ProjectedRasterClass>,
  rendererRecording: boolean,
  live: LiveRasterBatch,
  filter?: RenderPipelineGpuDrivenFilter,
  fragmentEntryPoint?: string,
  coverageOnly = false,
): ProjectedRasterClass | undefined {
  if (live.batch.visibleCapacity === 0) return undefined;
  const batch =
    rasterClasses.get(rasterClassProjectionKey(live, rendererRecording)) ??
    (rendererRecording ? undefined : rasterClasses.get(live.classKey));
  if (batch === undefined) {
    throw new RhiError({
      code: 'internal-error',
      expected: `compiled raster class for live GPU batch ${live.batch.batchId}`,
      hint: 'derive the graph signature from the same raster class set as the live batches',
    });
  }
  if (hasNoForwardOutput(batch, rendererRecording, fragmentEntryPoint, coverageOnly))
    return undefined;
  if (rendererRecording && fragmentEntryPoint === PREDEPTH_FRAGMENT_ENTRY && !batch.predepthCovered)
    return undefined;
  if (
    isVelocityRasterEntry(fragmentEntryPoint) &&
    !gpuTemporalEligible(
      batch.artifact.material,
      batch.deformation,
      live.batch.lod?.screenSizes.length ?? 0,
      filter,
      certifiesStockTemporalRaster(batch.artifact.receipt),
    )
  )
    return undefined;
  if (
    !gpuRasterFilterMatches(
      filter,
      live.batch.key.materialPass,
      isSingleLayerMediumArtifact(batch.artifact),
    )
  ) {
    return undefined;
  }
  return batch;
}

export interface ImportedMeshBuffers {
  readonly vertex: GraphBuffer;
  readonly index?: GraphBuffer;
}

export function importSurfaceBuffers(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  materialRaster: MaterialAbiRasterAdapter,
): Result<GraphAccess[], RenderGraphError> {
  const page = graph.importBuffer(
    'gpu-driven.surface.dynamic-input',
    {
      size: materialRaster.surfaceDynamicInputBufferSize,
      usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
    },
    () => materialRaster.surfaceDynamicInputBuffer,
  );
  if (!page.ok) return page;
  const frame = graph.importBuffer(
    'gpu-driven.surface.frame-input',
    {
      size: materialRaster.surfaceDynamicFrameBufferSize,
      usage: GPU_BUFFER_USAGE_STORAGE | GPU_BUFFER_USAGE_COPY_DST,
    },
    () => materialRaster.surfaceDynamicFrameBuffer,
  );
  if (!frame.ok) return frame;
  const sharedFrame = graph.importBuffer(
    'gpu-driven.surface.shared-frame-input',
    {
      size: materialRaster.surfaceDynamicSharedFrameBufferSize,
      usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
    },
    () => materialRaster.surfaceDynamicSharedFrameBuffer,
  );
  if (!sharedFrame.ok) return sharedFrame;
  return ok([
    { resource: page.value, usage: 'storage-read' },
    { resource: frame.value, usage: 'storage-read' },
    { resource: sharedFrame.value, usage: 'uniform-read' },
  ]);
}

export function importMeshBuffers(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  prepared: PreparedBatch,
  accesses: GraphAccess[],
): Result<ImportedMeshBuffers, RenderGraphError> {
  const { mesh } = prepared;
  const label = `gpu-driven.standard.${prepared.batch.key.assetHandle}`;
  const vertex = graph.importBuffer(
    `${label}.vertex`,
    { size: mesh.vboBytes, usage: GPU_BUFFER_USAGE_VERTEX | GPU_BUFFER_USAGE_COPY_DST },
    () => mesh.vertexBuffer.handle,
  );
  if (!vertex.ok) return vertex;
  accesses.push({ resource: vertex.value, usage: 'vertex-read' });
  const indexBuffer = mesh.indexBuffer;
  if (indexBuffer === null) return ok({ vertex: vertex.value });
  const index = graph.importBuffer(
    `${label}.index`,
    { size: mesh.iboBytes, usage: GPU_BUFFER_USAGE_INDEX | GPU_BUFFER_USAGE_COPY_DST },
    () => indexBuffer.handle,
  );
  if (!index.ok) return index;
  accesses.push({ resource: index.value, usage: 'index-read' });
  return ok({ vertex: vertex.value, index: index.value });
}
