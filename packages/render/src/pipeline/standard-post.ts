import type {
  CompiledRenderGraphInfo,
  GraphAccess,
  GraphTextureDescriptor,
  GraphTextureView,
} from '@forgeax/engine-render-graph';
import { RenderGraphError } from '@forgeax/engine-render-graph';
import type { RhiCaps } from '@forgeax/engine-rhi';
import { err, mipDimension, ok, type Result, textureFormatBlock } from '@forgeax/engine-types';
import { BLOOM_QUALITY_HIGH, BLOOM_QUALITY_LOW, isTemporalAntialias } from '../components/camera';
import {
  type ComputeState,
  computePipelineError,
  createComputeStateForModule,
  GraphPassBindings,
} from '../compute-graph-state';
import { addTypedDebugOverlayPass } from '../debug-draw-glue';
import type { GraphAtmosphere } from '../environment/luts';
import { RenderFeatureCapabilityMissingError, SceneDataUnavailableError } from '../errors/render';
import {
  BARREL_DISTORTION_FEATURE_IDENTITY,
  BARREL_DISTORTION_POST_PROCESS_ID,
} from '../features/barrel-distortion';
import { addDepthOfFieldPasses } from '../features/depth-of-field/depth-of-field-feature';
import { EDITOR_ASSISTANCE_FEATURE_IDENTITY } from '../features/editor-assistance/feature';
import {
  CHROMATIC_ABERRATION_POST_PROCESS_ID,
  LENS_EFFECTS_POST_PROCESS_ID,
} from '../features/lens-effects';
import { isLensFlarePostProcess, LENS_FLARE_POST_PROCESS_ID } from '../features/lens-flare';
import {
  addLensFlarePasses,
  LENS_FLARE_BOKEH,
  LENS_FLARE_COMBINED,
  LENS_FLARE_PREFILTER,
} from '../features/lens-flare-graph';
import { LIGHT_SHAFTS_POST_PROCESS_ID } from '../features/light-shafts';
import { addLightShaftPasses } from '../features/light-shafts-graph';
import { MOTION_BLUR_FEATURE_IDENTITY } from '../features/motion-blur/motion-blur-execution';
import { addNativeMotionBlur } from '../features/motion-blur/scene-velocity-motion-blur';
import { addDistanceOutlinePasses } from '../features/outline/distance-graph';
import { addOutlinePasses } from '../features/outline/graph';
import { isOutlinePostProcess } from '../features/outline/shaders';
import { addSmaaBlend, addSmaaWeights } from '../features/smaa/graph';
import { isSmaaPostProcess } from '../features/smaa/shaders';
import { POST_PROCESS_OUTPUT_DEPTH } from '../features/targets';
import { GPU_TEXTURE_USAGE_COPY_SRC } from '../gpu-texture-usage';
import { registerScenePipelinePreparation } from '../record/scene-pipeline-preparation';
import type {
  OutputDither,
  RenderPipelineBuildContext,
  RenderPipelineBuildError,
  RenderPipelineFrame,
  RenderPipelineGpuDrivenProjection,
  RenderPipelineTopology,
} from '../render-pipeline';
import {
  createRenderPipelineTarget,
  type RenderPipelineTarget,
  resolveOutputDither,
} from '../render-pipeline';
import { SSR_SCENE_COLOR_HISTORY_PROGRAM } from '../ssr/scene-color-input';
import { COLOR_PASS_SELECTOR, FORWARD_PASS_SELECTOR } from '../systems/pass-selector';
import type { SceneVelocityInputs } from '../temporal/default-gbuffer-velocity';
import { SCENE_DATA_TEMPORAL_V1_SCHEMA } from '../temporal/scene-data';
import { bindStandardSceneDataTarget } from '../temporal/standard-scene-data';
import { usesTsrCompute } from '../tsr/capabilities';
import { addTsrPasses } from '../tsr/graph';
import {
  addObservationCapturePass,
  addTypedBloomPasses,
  addTypedCompositePostEffects,
  addTypedFrameObservationPass,
  addTypedFullscreenPass,
  addTypedOutputTransformPass,
  addTypedScenePass,
  addTypedTemporalResolvePass,
  type TemporalSecondaryReactivity,
  TYPED_BLOOM_PASS_NAMES,
  type TypedTemporalResolveTargets,
} from '../typed-render-graph-primitives';
import { addWaterFluidGraph } from '../water/fluid-graph';
import { addBloomFilterComputePass, BLOOM_COMPUTE_FILTER_PASS } from './bloom-compute';
import { addPostSceneColorHalf, declarePostSceneColorHalf } from './post-scene-color';
import {
  renderExtentSize,
  renderInternalCopySize,
  renderInternalSize,
  temporalAnalysisCapacity,
} from './render-extent';
import { deviceSupportsShaderFloat16 } from './shader-f16';
import { addSingleLayerMediumRawDepthProducer } from './single-layer-medium-passes';
import type { WaterInfoGraphTargets } from './standard-build-context';
import {
  addAutoExposureExposurePass,
  addAutoExposureGraphPasses,
} from './standard-output/auto-exposure/gpu';
import {
  nativeGradeNeedsLinearImage,
  nativeGradeOverlaysLinearImage,
  StandardOutputStage,
  standardOutputStages,
  usesNativeGrade,
} from './standard-output/layout';
import { addStandardColorLutPass } from './standard-output/lut-gpu';
import { addNativeOutputParameters, addNativeOutputPass } from './standard-output/native-gpu';
import { addStandardToneLutPass } from './standard-output/tone-lut';
import type { StandardOutputPlan } from './standard-output/types';

export type BloomFilterFormat = 'rgba16float' | 'rg11b10ufloat';

export function bloomFilterFormat(
  capabilities: Partial<Pick<RhiCaps, 'rg11b10ufloatRenderable'>> | undefined,
): BloomFilterFormat {
  return capabilities?.rg11b10ufloatRenderable === true ? 'rg11b10ufloat' : 'rgba16float';
}

function addOutputEffectChain(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  input: RenderPipelineTarget,
  effects: readonly string[],
  prefix: string,
  descriptor: GraphTextureDescriptor,
) {
  let color = input;
  for (const [index, shader] of effects.entries()) {
    const name = `${prefix}-${index}`;
    const output = createRenderPipelineTarget(context.graph, `${name}-color`, descriptor);
    if (!output.ok) return output;
    const pass = addTypedFullscreenPass(context.graph, {
      name,
      shader,
      input: color,
      outputs: [output.value],
    });
    if (!pass.ok) return pass;
    color = output.value;
  }
  return ok(color);
}

/** In-order, color-only HDR effects between the scene/Bloom and output encoding. */
export function addHdrOutputEffects(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  input: RenderPipelineTarget,
) {
  return addOutputEffectChain(
    context,
    input,
    topology.hdrOutputEffects ?? [],
    'hdr-output-effect',
    {
      format: 'rgba16float',
      size:
        topology.extent === undefined ? 'surface' : renderExtentSize(topology.extent, 'internal'),
      domain: 'linear-hdr',
    },
  );
}

/** In-order, color-only effects on the display-encoded image, after output encoding. */
export function addEncodedOutputEffects(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  input: RenderPipelineTarget,
) {
  return addOutputEffectChain(
    context,
    input,
    encodedPostEffects(topology, topology.preTemporalEffects ?? []),
    'encoded-output-effect',
    { format: topology.surface.storageFormat, size: 'surface', domain: 'display-encoded' },
  );
}

export interface StandardPostSurface {
  readonly display?: RenderPipelineTarget;
  readonly storage: RenderPipelineTarget;
}

/** One authored Bloom contract drives declaration and compiled-graph validation. */
const STANDARD_BLOOM_TARGET_SPEC = {
  composited: { label: 'bloom-composited', format: 'rgba16float' },
  horizontalPrefix: 'bloom-horizontal-',
  verticalPrefix: 'bloom-vertical-',
} as const;

interface StandardBloomLevelDimensions {
  readonly width: number;
  readonly height: number;
}

/** Derive the bounded ceil-halving output pyramid, including D0. */
function deriveStandardBloomLevels(
  outputWidth: number,
  outputHeight: number,
  levelCount: number,
): readonly StandardBloomLevelDimensions[] {
  const levels: StandardBloomLevelDimensions[] = [];
  let width = Math.max(1, Math.ceil(outputWidth / 2));
  let height = Math.max(1, Math.ceil(outputHeight / 2));
  for (let level = 0; level < levelCount; level += 1) {
    levels.push({ width, height });
    width = Math.max(1, Math.ceil(width / 2));
    height = Math.max(1, Math.ceil(height / 2));
  }
  return levels;
}

interface StandardBloomGraphInspection {
  readonly status: 'empty' | 'valid' | 'invalid';
  readonly targetCount: number;
  readonly targetBytes: number;
  readonly passCount: number;
  readonly levelCount: number;
  readonly levelDimensions: readonly StandardBloomLevelDimensions[];
  readonly horizontalPassCount: number;
  readonly verticalPassCount: number;
}

const inactiveBloomGraph = (status: 'empty' | 'invalid'): StandardBloomGraphInspection => ({
  status,
  targetCount: 0,
  targetBytes: 0,
  passCount: 0,
  levelCount: 0,
  levelDimensions: [],
  horizontalPassCount: 0,
  verticalPassCount: 0,
});

type CompiledBloomResource = CompiledRenderGraphInfo['resources'][number];

function textureBytes(resource: CompiledBloomResource): number | undefined {
  const descriptor = resource.descriptor;
  if (
    resource.kind !== 'texture' ||
    descriptor === undefined ||
    descriptor.kind !== 'texture' ||
    (descriptor.format !== 'rgba16float' && descriptor.format !== 'rg11b10ufloat')
  )
    return undefined;
  const texelBytes = textureFormatBlock(descriptor.format).bytesPerBlock;
  let bytes = 0;
  for (let level = 0; level < descriptor.mipLevelCount; level += 1) {
    bytes +=
      mipDimension(descriptor.width, level) *
      mipDimension(descriptor.height, level) *
      descriptor.depthOrArrayLayers *
      texelBytes;
  }
  const descriptorBytes = bytes * descriptor.sampleCount;
  return resource.byteSize === descriptorBytes && descriptorBytes > 0 ? descriptorBytes : undefined;
}

function compiledBloomPyramid(targets: readonly CompiledBloomResource[]) {
  const levelCount = targets.filter(({ label }) => label.startsWith('bloom-horizontal-')).length;
  if (levelCount < BLOOM_QUALITY_LOW || levelCount > BLOOM_QUALITY_HIGH) return undefined;
  const descriptor = targets.find(({ label }) => label === 'bloom-horizontal-0')?.descriptor;
  if (descriptor?.kind !== 'texture') return undefined;
  const format = descriptor.format;
  return format === 'rgba16float' || format === 'rg11b10ufloat'
    ? { levelCount, filterFormat: format }
    : undefined;
}

function resourceSize(
  resource: CompiledBloomResource,
  format: BloomFilterFormat = 'rgba16float',
): { readonly width: number; readonly height: number } | undefined {
  const descriptor = resource.descriptor;
  if (resource.kind !== 'texture' || descriptor.kind !== 'texture') return undefined;
  if (typeof descriptor.size === 'string') return undefined;
  if (
    resource.extent === undefined ||
    resource.extent.width !== descriptor.width ||
    resource.extent.height !== descriptor.height ||
    resource.extent.depthOrArrayLayers !== descriptor.depthOrArrayLayers
  ) {
    return undefined;
  }
  if (
    descriptor.format !== format ||
    descriptor.domain !== 'linear-hdr' ||
    descriptor.width <= 0 ||
    descriptor.height <= 0 ||
    descriptor.depthOrArrayLayers !== 1 ||
    descriptor.mipLevelCount !== 1 ||
    descriptor.sampleCount !== 1 ||
    resource.dimension !== '2d' ||
    descriptor.size.width !== descriptor.width ||
    descriptor.size.height !== descriptor.height ||
    textureBytes(resource) === undefined
  ) {
    return undefined;
  }
  return descriptor;
}

type BloomPass = CompiledRenderGraphInfo['passes'][number];

function matchesAccess(
  access: BloomPass['accesses'][number] | undefined,
  resource: string,
  usage: BloomPass['accesses'][number]['usage'],
): boolean {
  return access?.resource === resource && access.usage === usage;
}

/** Raster filters sample their source and optional coarser level before writing one target. */
function matchesBloomFilter(
  pass: BloomPass | undefined,
  source: string,
  target: string,
  coarser?: string,
): boolean {
  if (pass?.kind !== 'raster') return false;
  const { accesses } = pass;
  return (
    accesses.length === (coarser === undefined ? 2 : 3) &&
    matchesAccess(accesses[0], source, 'sampled-read') &&
    (coarser === undefined || matchesAccess(accesses[1], coarser, 'sampled-read')) &&
    matchesAccess(accesses[accesses.length - 1], target, 'color-attachment')
  );
}

function bloomOutputSize(
  graph: CompiledRenderGraphInfo,
  compositedResource: CompiledRenderGraphInfo['resources'][number] | undefined,
  outputPass: CompiledRenderGraphInfo['passes'][number] | undefined,
): StandardBloomLevelDimensions | undefined {
  if (compositedResource !== undefined) return resourceSize(compositedResource);
  const label = outputPass?.accesses.find(
    (access) => access.usage === 'color-attachment',
  )?.resource;
  const gradeOutput = graph.resources.find((resource) => resource.label === label)?.descriptor;
  return gradeOutput?.kind === 'texture' &&
    gradeOutput.sampleCount === 1 &&
    (gradeOutput.domain === 'display-encoded' ||
      gradeOutput.domain === 'linear-ldr' ||
      gradeOutput.domain === 'linear-hdr')
    ? gradeOutput
    : undefined;
}

function inspectBloomGraphOutput(
  graph: CompiledRenderGraphInfo,
  composited: CompiledRenderGraphInfo['resources'][number] | undefined,
  glare: CompiledRenderGraphInfo['passes'][number] | undefined,
): { extent: StandardBloomLevelDimensions; bloomScene: string } | undefined {
  const grade = graph.passes.find(({ name }) => name === 'standard-grade');
  const glareConsumer =
    glare === undefined
      ? undefined
      : graph.passes.find((pass) =>
          pass.accesses.some(
            ({ resource, usage }) => resource === LENS_FLARE_COMBINED && usage === 'sampled-read',
          ),
        );
  const terminal =
    composited === undefined
      ? (glareConsumer ?? grade)
      : graph.passes.find(({ name }) => name === TYPED_BLOOM_PASS_NAMES.composite);
  const sampled = terminal?.accesses.filter(({ usage }) => usage === 'sampled-read');
  const scene = sampled?.[0]?.resource;
  const bloomScene =
    glare === undefined
      ? scene
      : (graph.passes.find(({ name }) => name === 'chromatic-aberration')?.accesses[0]?.resource ??
        scene);
  const extent = bloomOutputSize(graph, composited, terminal);
  if (
    !extent ||
    scene === undefined ||
    sampled?.[1]?.resource !== (glare === undefined ? 'bloom-vertical-0' : LENS_FLARE_COMBINED) ||
    (composited === undefined
      ? (sampled?.length ?? 0) > 3
      : !matchesBloomFilter(terminal, scene, composited.label, 'bloom-vertical-0'))
  )
    return undefined;

  return { extent, bloomScene: bloomScene ?? scene };
}

function matchesBloomReducer(
  pass: BloomPass | undefined,
  firstSource: string,
  levelCount: number,
): boolean {
  return (
    pass?.kind === 'compute' &&
    pass.accesses.length === levelCount &&
    matchesAccess(pass.accesses[0], firstSource, 'sampled-read') &&
    pass.accesses.every(
      (access, index) =>
        index === 0 || matchesAccess(access, `bloom-downsample-${index}`, 'storage-write'),
    )
  );
}

function matchesBloomComputeFilter(
  pass: BloomPass | undefined,
  firstSource: string,
  levelCount: number,
): boolean {
  if (pass?.kind !== 'compute' || pass.accesses.length !== 3 * levelCount) return false;
  for (let level = 0; level < levelCount; level++) {
    const source = level === 0 ? firstSource : `bloom-downsample-${level}`;
    if (!matchesAccess(pass.accesses[level], source, 'sampled-read')) return false;
    if (
      !matchesAccess(
        pass.accesses[levelCount + level],
        `bloom-horizontal-${level}`,
        'sampled-storage-write',
      )
    )
      return false;
  }
  for (let level = 1; level < levelCount; level++) {
    if (
      !matchesAccess(
        pass.accesses[2 * levelCount + level - 1],
        `bloom-vertical-${level}`,
        'sampled-storage-write',
      )
    )
      return false;
  }
  return matchesAccess(pass.accesses[3 * levelCount - 1], 'bloom-vertical-0', 'storage-write');
}

/** Derive Bloom target/pass facts solely from the compiled Standard graph. */
export function inspectStandardBloomGraph(
  graph: CompiledRenderGraphInfo | undefined,
): StandardBloomGraphInspection {
  if (graph === undefined) return inactiveBloomGraph('empty');
  const targets = graph.resources.filter(
    ({ label }) =>
      label === STANDARD_BLOOM_TARGET_SPEC.composited.label ||
      label === 'bloom-prefilter' ||
      label.startsWith('bloom-downsample-') ||
      label.startsWith(STANDARD_BLOOM_TARGET_SPEC.horizontalPrefix) ||
      label.startsWith(STANDARD_BLOOM_TARGET_SPEC.verticalPrefix),
  );
  const passes = graph.passes.filter(({ name }) => name.startsWith('bloom-'));
  if (targets.length === 0 && passes.length === 0) return inactiveBloomGraph('empty');
  const find = (name: string) => passes.find((pass) => pass.name === name);
  const pyramid = compiledBloomPyramid(targets);
  if (pyramid === undefined) return inactiveBloomGraph('invalid');
  const { levelCount, filterFormat } = pyramid;
  const composited = targets.find(({ label }) => label === 'bloom-composited');
  const glare = graph.passes.find(({ name }) => name === LENS_FLARE_COMBINED);
  const output = inspectBloomGraphOutput(graph, composited, glare);
  if (output === undefined) return inactiveBloomGraph('invalid');
  const { extent, bloomScene } = output;

  const levelDimensions = deriveStandardBloomLevels(extent.width, extent.height, levelCount);
  const prefilter = find('bloom-prefilter');
  const filterPass = find(BLOOM_COMPUTE_FILTER_PASS);
  const firstSource = (filterPass ?? find('bloom-horizontal-0'))?.accesses[0]?.resource;
  const sharedSeed = prefilter === undefined ? firstSource : prefilter.accesses[0]?.resource;
  const matchesSize = (
    name: string,
    size: StandardBloomLevelDimensions,
    format?: BloomFilterFormat,
  ) => {
    const texture =
      targets.find(({ label }) => label === name) ??
      graph.resources.find(({ label }) => label === name);
    if (!texture) return false;
    const actual = resourceSize(texture, format);
    return actual?.width === size.width && actual?.height === size.height;
  };
  const seedMatches = (
    halfSize: StandardBloomLevelDimensions,
    firstSource: string,
    sharedSeed: string,
  ) => {
    if (
      !matchesSize(sharedSeed, halfSize) ||
      (glare !== undefined &&
        (!matchesSize(LENS_FLARE_COMBINED, halfSize) ||
          glare.kind !== 'raster' ||
          glare.accesses.length !== 3 ||
          !matchesAccess(glare.accesses[0], LENS_FLARE_BOKEH, 'sampled-read') ||
          !matchesAccess(glare.accesses[1], LENS_FLARE_COMBINED, 'color-attachment') ||
          !matchesAccess(glare.accesses[2], 'bloom-vertical-0', 'sampled-read') ||
          graph.passes.find(({ name }) => name === LENS_FLARE_PREFILTER)?.accesses[0]?.resource !==
            sharedSeed)) ||
      !graph.passes.some(
        (pass) =>
          pass.accesses.some(
            ({ resource, usage }) =>
              resource === sharedSeed &&
              (usage === 'storage-write' || usage === 'color-attachment'),
          ) &&
          pass.accesses.some(
            ({ resource, usage }) =>
              resource === bloomScene && (usage === 'storage-write' || usage === 'sampled-read'),
          ),
      ) ||
      (prefilter !== undefined &&
        (firstSource !== 'bloom-prefilter' ||
          !matchesSize(firstSource, halfSize) ||
          !matchesBloomFilter(prefilter, sharedSeed, firstSource)))
    )
      return false;
    return true;
  };
  const halfSize = levelDimensions[0];
  if (
    halfSize === undefined ||
    firstSource === undefined ||
    sharedSeed === undefined ||
    !seedMatches(halfSize, firstSource, sharedSeed)
  )
    return inactiveBloomGraph('invalid');

  const reducer = find('bloom-downsample');
  const levelsMatch = (firstSource: string) => {
    if (reducer !== undefined && !matchesBloomReducer(reducer, firstSource, levelCount))
      return false;
    if (filterPass !== undefined && !matchesBloomComputeFilter(filterPass, firstSource, levelCount))
      return false;
    const expectedFormat: BloomFilterFormat =
      filterPass !== undefined ? 'rgba16float' : filterFormat;
    for (const [level, size] of levelDimensions.entries()) {
      const source = level === 0 ? firstSource : `bloom-downsample-${level}`;
      const horizontal = `bloom-horizontal-${level}`;
      const vertical = `bloom-vertical-${level}`;
      const coarser = level + 1 < levelCount ? `bloom-vertical-${level + 1}` : undefined;
      const prior = level === 1 ? firstSource : `bloom-downsample-${level - 1}`;
      const rasterDownsampleValid =
        reducer !== undefined || matchesBloomFilter(find(source), prior, source);
      const rasterFilterValid =
        filterPass !== undefined ||
        (matchesBloomFilter(find(horizontal), source, horizontal) &&
          matchesBloomFilter(find(vertical), horizontal, vertical, coarser));
      if (
        !matchesSize(horizontal, size, expectedFormat) ||
        !matchesSize(vertical, size, expectedFormat) ||
        (level > 0 && (!matchesSize(source, size) || !rasterDownsampleValid)) ||
        !rasterFilterValid
      )
        return false;
    }
    return true;
  };
  if (!levelsMatch(firstSource)) return inactiveBloomGraph('invalid');
  const count =
    3 * levelCount - 1 + Number(prefilter !== undefined) + Number(composited !== undefined);
  const expectedPassCount =
    count -
    (reducer === undefined ? 0 : levelCount - 2) -
    (filterPass === undefined ? 0 : 2 * levelCount - 1);
  if (passes.length !== expectedPassCount || targets.length !== count)
    return inactiveBloomGraph('invalid');
  return {
    status: 'valid',
    targetCount: targets.length,
    targetBytes: targets.reduce((bytes, resource) => bytes + (textureBytes(resource) ?? 0), 0),
    passCount: passes.length,
    levelCount,
    levelDimensions,
    horizontalPassCount: levelCount,
    verticalPassCount: levelCount,
  };
}

const observingDomain = (
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  domain: 'linear-ldr' | 'final-display',
) => context.observationCaptureDomains?.includes(domain) === true;

const missingOutputResource = (expected: string, hint: string, resourceLabel?: string) =>
  err(
    new RenderGraphError({
      code: 'resource-resolution-failed',
      expected,
      hint,
      ...(resourceLabel === undefined ? {} : { detail: { resourceLabel } }),
    }),
  );

function target(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  label: string,
  descriptor: GraphTextureDescriptor,
): Result<RenderPipelineTarget, RenderGraphError> {
  return createRenderPipelineTarget(context.graph, label, descriptor);
}

function missingTemporalContributor(
  topology: RenderPipelineTopology,
  contributorId: string,
): SceneDataUnavailableError {
  return new SceneDataUnavailableError({
    featureIdentity: 'forgeax::standard',
    schema: 'forgeax::scene-data::temporal-v1',
    lane: topology.lane.compute ? 'clustered' : 'cpu-webgl2',
    reason: 'producer-missing',
    missingContributorIds: [contributorId],
    omittedMissingContributorCount: 0,
    recovery: 'renderer-recover',
  });
}

/**
 * Project the generic scene-stage features over a lane's final scene target,
 * with the same receiver reads the Standard lighting passes expose. Barrel
 * distortion is withheld here and projected last by `addStandardPost`.
 */
export function contributeStandardSceneFeatures(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  targets: {
    readonly color: RenderPipelineTarget;
    readonly colorResolve: GraphTextureView | undefined;
    readonly depth: RenderPipelineTarget;
    readonly temporal?: RenderPipelineTarget | undefined;
  },
  receiverAccesses: readonly GraphAccess[],
  atmosphere?: GraphAtmosphere,
  semanticTargets: readonly RenderPipelineTarget[] = [],
  placement: 'scene' | 'before-medium' = 'scene',
): Result<void, RenderPipelineBuildError> {
  const { color, colorResolve, depth, temporal } = targets;
  return context.contributeFeatures({
    targets: [
      {
        ...color,
        name: 'linear-hdr',
        kind: 'scene-color',
        ...(colorResolve === undefined ? {} : { resolveTarget: colorResolve }),
      },
      { ...depth, kind: 'scene-depth' },
      ...(temporal === undefined
        ? []
        : [{ ...temporal, name: 'temporal-reactivity', kind: 'scene-color' as const }]),
    ],
    semanticTargets,
    namedTargets: {},
    standardSurfaceAccesses: receiverAccesses,
    placement,
    exclude: [BARREL_DISTORTION_FEATURE_IDENTITY, EDITOR_ASSISTANCE_FEATURE_IDENTITY],
    passNames: [],
    atmosphere,
  });
}

/** Output-route decisions derived once from the topology; every post stage reads the same facts. */
type StandardPostContext = RenderPipelineBuildContext<RenderPipelineFrame> & {
  readonly readOutputDither?: (frame: RenderPipelineFrame) => boolean;
  readonly outputStages?: number;
};

export type OrderedStandardPostInputs = Pick<
  StandardPostContext,
  | 'standardOutput'
  | 'taaHistory'
  | 'targetCoverage'
  | 'cloudHistory'
  | 'cloudShadowResolution'
  | 'hasFeatureWork'
  | 'hasFeatureRasterWork'
  | 'ssrSceneColorHistory'
  | 'ssrSceneColorOutput'
> &
  Pick<
    RenderPipelineBuildContext<RenderPipelineFrame>,
    | 'viewIdentity'
    | 'waterFluid'
    | 'waterSsr'
    | 'nativeInputs'
    | 'getSharedGraphTextureBinding'
    | 'getFeatureGraphTextureView'
    | 'getFeatureGraphTextureFormat'
    | 'getFeatureGraphTextureBinding'
    | 'getFeatureGraphTextureBindings'
    | 'getWaterMeshGraphAccesses'
    | 'afterTonemapOutput'
  > & {
    readonly contributeFeatures?: StandardPostContext['contributeFeatures'];
    readonly planarReflection?: GraphTextureView;
    readonly encodeTransmissionMip?: NonNullable<
      RenderPipelineBuildContext<RenderPipelineFrame>['encodeTransmissionMip']
    >;
    readonly outputStages: number;
  };

interface StandardPostRoute {
  readonly clearOnly: boolean;
  readonly features: StandardOutputPlan['features'];
  /** Linear HDR intermediates are live: tone mapping, TAA or Bloom. */
  readonly hdr: boolean;
  /** Non-HDR frames still keep the graph-owned output transform. */
  readonly linearLdr: boolean;
  readonly rawOnly: boolean;
  readonly motionBlur: boolean;
  readonly outputDither: OutputDither;
  readonly distanceOutlineFirstStep: number | undefined;
  readonly editorAssistance: boolean;
  readonly editorOutline: boolean;
  readonly preTemporalEffects: readonly string[];
  readonly postEffects: readonly string[];
  /** Tone mapping and output encoding run as separate entry points. */
  readonly splitOutput: boolean;
  /** Tone mapping and LUT fuse into one final writer. */
  readonly fusedToneLut: boolean;
  /** Debug geometry is inserted before a spatial warp so it bends with the world. */
  readonly debugOverlayBeforePost: boolean;
}

type StandardFeatureTargets = Parameters<
  RenderPipelineBuildContext<RenderPipelineFrame>['contributeFeatures']
>[0]['targets'];

function standardPostRoute(
  context: StandardPostContext,
  topology: RenderPipelineTopology,
): StandardPostRoute {
  const clearOnly = topology.clearOnly === true;
  const camera = topology.camera;
  const postProcessing = !clearOnly && camera.postProcessing !== false;
  const features = standardOutputFeatures(context, topology);
  const hdr =
    !clearOnly &&
    (camera.tonemap !== 'none' || isTemporalAntialias(camera.antialias) || features.bloom);
  const rawOnly = !clearOnly && topology.surface.profile?.kind === 'raw-only';
  // Dedicated stages own their linear-domain work. The encoded tail only
  // accepts effects that can read and write the encoded image.
  const preTemporalEffects = postProcessing ? (topology.preTemporalEffects ?? []) : [];
  const postEffects = postProcessing ? encodedPostEffects(topology, preTemporalEffects) : [];
  return {
    clearOnly,
    features,
    hdr,
    linearLdr: !clearOnly && !hdr,
    rawOnly,
    motionBlur: postProcessing && topology.temporal?.motionBlur === true,
    outputDither: context.readOutputDither ?? resolveOutputDither(topology.config),
    distanceOutlineFirstStep:
      postProcessing && typeof camera.outline === 'object' ? camera.outline.firstStep : undefined,
    editorAssistance: !clearOnly && camera.editorAssistance === true,
    editorOutline: !clearOnly && camera.editorOutline === true,
    preTemporalEffects,
    postEffects,
    splitOutput: !clearOnly && (standardOutputSplits(features) || camera.editorAssistance === true),
    fusedToneLut:
      !clearOnly &&
      !rawOnly &&
      standardToneLutFuses(context, topology, features, postEffects.length),
    debugOverlayBeforePost: (features.barrelDistortion || features.lensEffects) === true,
  };
}

/** Which Standard output stages this camera and output configuration request. */
function standardOutputFeatures(
  context: StandardPostContext,
  topology: RenderPipelineTopology,
): StandardOutputPlan['features'] {
  const stages = context.outputStages ?? standardOutputStages(topology);
  const stage = StandardOutputStage;
  const autoExposure = (stages & stage.autoExposure) !== 0;
  return {
    temporal: (stages & stage.temporal) !== 0,
    meter: autoExposure,
    bloom: (stages & stage.bloom) !== 0,
    dof: (stages & stage.depthOfField) !== 0,
    lightShafts: (stages & stage.lightShafts) !== 0,
    chromaticAberration: (stages & stage.chromaticAberration) !== 0,
    lensFlare: (stages & stage.lensFlare) !== 0,
    exposure: autoExposure,
    whiteBalance: (stages & stage.whiteBalance) !== 0,
    lut: (stages & stage.colorLut) !== 0,
    outline: (stages & stage.outline) !== 0,
    barrelDistortion: (stages & stage.barrelDistortion) !== 0,
    lensEffects: (stages & stage.lensEffects) !== 0,
    fxaa: (stages & stage.fxaa) !== 0,
    smaa: (stages & stage.smaa) !== 0,
  };
}

/** Standard stages whose feature plans consume named post-chain targets. */
export function isStandardNamedPostProcess(identity: string): boolean {
  return (
    identity === BARREL_DISTORTION_POST_PROCESS_ID ||
    identity === LENS_EFFECTS_POST_PROCESS_ID ||
    isOutlinePostProcess(identity) ||
    isLensFlarePostProcess(identity) ||
    isSmaaPostProcess(identity)
  );
}

/** Post effects for the generic encoded tail; Standard-owned stages are excluded. */
export function encodedPostEffects(
  topology: RenderPipelineTopology,
  preTemporalEffects: readonly string[],
): readonly string[] {
  return (topology.config?.postEffects ?? []).filter(
    (identity) =>
      !preTemporalEffects.includes(identity) &&
      !topology.hdrOutputEffects?.includes(identity) &&
      !isStandardNamedPostProcess(identity),
  );
}

/**
 * Auto exposure changes the HDR source before tone mapping, so it needs the
 * same explicit linear-LDR boundary as the LUT route even when no LUT is
 * bound. Keep the manual/LUT0 route combined so disabling auto exposure
 * remains exact-zero.
 */
function standardOutputSplits(features: StandardOutputPlan['features']): boolean {
  return (
    (features.lut ||
      features.exposure ||
      features.whiteBalance ||
      features.barrelDistortion ||
      features.lensEffects ||
      features.outline ||
      features.smaa) === true
  );
}

/**
 * Only adjacent pointwise stages may fuse. Intermediate observers, spatial
 * effects and raw-only overlays retain their original attachment boundaries.
 */
function standardToneLutFuses(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  features: StandardOutputPlan['features'],
  postEffectCount: number,
): boolean {
  const extent = topology.extent;
  const antialiasAllowsFusion =
    topology.camera.antialias === 'none' ||
    (isTemporalAntialias(topology.camera.antialias) &&
      (extent === undefined ||
        (extent.internalWidth === extent.outputWidth &&
          extent.internalHeight === extent.outputHeight)));
  return (
    features.lut &&
    antialiasAllowsFusion &&
    topology.camera.editorAssistance !== true &&
    !features.outline &&
    !features.barrelDistortion &&
    !features.lensEffects &&
    postEffectCount === 0 &&
    (context.observationCaptureDomains?.length ?? 0) === 0
  );
}

/** Spatial lens stages render through float intermediates the device must support. */
function lensCapabilityFailure(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  features: StandardOutputPlan['features'],
): RenderFeatureCapabilityMissingError | undefined {
  if (
    !(
      features.barrelDistortion ||
      features.lensEffects ||
      features.chromaticAberration ||
      features.lensFlare ||
      features.lightShafts
    )
  )
    return undefined;
  if (context.capabilities?.rgba16floatRenderable === true) return undefined;
  return new RenderFeatureCapabilityMissingError(
    features.barrelDistortion
      ? BARREL_DISTORTION_FEATURE_IDENTITY
      : features.lensEffects
        ? LENS_EFFECTS_POST_PROCESS_ID
        : features.chromaticAberration
          ? CHROMATIC_ABERRATION_POST_PROCESS_ID
          : features.lensFlare
            ? LENS_FLARE_POST_PROCESS_ID
            : LIGHT_SHAFTS_POST_PROCESS_ID,
    0,
    'rgba16floatRenderable',
  );
}

/**
 * Raw-only surfaces are attachment-only. The clear already landed in the
 * graph-owned encoded scene target; observe it and present without encoding again.
 */
function addClearOnlyPresent(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  scene: RenderPipelineTarget,
  surface: StandardPostSurface,
): Result<void, RenderPipelineBuildError> {
  const overlay = addTypedDebugOverlayPass(context.graph, scene);
  if (!overlay.ok) return overlay;
  if (observingDomain(context, 'final-display')) {
    const captured = addObservationCapturePass(context.graph, scene, 'final-display');
    if (!captured.ok) return captured;
  }
  return addTypedOutputTransformPass(context.graph, scene, surface.storage, {
    name: 'standard-clear-present',
    fragmentEntryPoint: 'fs_present',
  });
}

/** Only bounded, display-encoded 8-bit destinations can quantize before FXAA. */
function isUnorm8DisplayTarget(output: RenderPipelineTarget): boolean {
  return output.format === 'rgba8unorm' || output.format === 'bgra8unorm';
}

const encodedDisplayTarget = (
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  label: string,
  format: GraphTextureDescriptor['format'],
  copySrc = false,
) =>
  target(context, label, {
    format,
    size: 'surface',
    ...(copySrc ? { usage: GPU_TEXTURE_USAGE_COPY_SRC } : {}),
    domain: 'display-encoded',
  });

/** The final color writer feeds the view endpoint unless a consumer owns another boundary. */
function declareStandardColorOutput(
  context: StandardPostContext,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  surface: StandardPostSurface,
) {
  const observed =
    route.rawOnly && observingDomain(context, 'final-display')
      ? encodedDisplayTarget(context, 'standard-observed-output', topology.surface.storageFormat)
      : ok(undefined);
  if (!observed.ok) return observed;
  const endpoint = observed.value ?? surface.storage;
  const requirements = context.afterTonemapOutput;
  const afterTonemap =
    !route.clearOnly &&
    topology.camera.postProcessing !== false &&
    (requirements === undefined
      ? context.hasFeatureWork?.(undefined, 'after-tonemap') === true
      : requirements !== null);
  const current =
    afterTonemap && requirements?.needsIntermediate !== false
      ? encodedDisplayTarget(context, 'standard-current-output', 'rgba16float')
      : ok(endpoint);
  if (!current.ok) return current;
  const effectsInput =
    route.postEffects.length === 0
      ? ok(undefined)
      : encodedDisplayTarget(
          context,
          'standard-post-effects-input',
          current.value.format as GPUTextureFormat,
        );
  if (!effectsInput.ok) return effectsInput;
  return ok({
    endpoint,
    color: current.value,
    effectInput: effectsInput.value,
    observed: observed.value,
    endpointFeatures: afterTonemap ? (requirements?.endpointFeatures ?? []) : undefined,
    needsOutputDepth: afterTonemap && requirements?.needsOutputDepth === true,
  });
}

function addAfterTonemapFeatures(
  context: StandardPostContext,
  color: RenderPipelineTarget,
  endpoint: RenderPipelineTarget,
  endpointFeatures: readonly string[],
  depth: RenderPipelineTarget,
  postProcessDepth: RenderPipelineTarget | undefined,
  waterInfoTargets: WaterInfoGraphTargets | undefined,
): Result<void, RenderPipelineBuildError> {
  const request = {
    placement: 'after-tonemap' as const,
    waterInfoTargets,
    targets: [
      ...standardFeatureTargets(color, depth),
      {
        ...(postProcessDepth ?? depth),
        kind: 'scene-depth' as const,
        name: POST_PROCESS_OUTPUT_DEPTH,
      },
    ],
    unjitteredDepth: postProcessDepth?.view,
  };
  const features = context.contributeFeatures({ ...request, exclude: endpointFeatures });
  if (!features.ok) return features;
  if (color !== endpoint) {
    const copied = addTypedOutputTransformPass(context.graph, color, endpoint, {
      name: 'standard-current-output-present',
      fragmentEntryPoint: 'fs_present',
    });
    if (!copied.ok) return copied;
  }
  if (endpointFeatures.length === 0) return ok(undefined);
  return context.contributeFeatures({
    ...request,
    targets: [...request.targets, { ...endpoint, kind: 'scene-color', name: 'swapchain' }],
    include: endpointFeatures,
  });
}

function addPreTemporalEffects(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  effects: readonly string[],
  scene: RenderPipelineTarget,
  depth: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  let postInput = scene;
  for (const [index, shader] of effects.entries()) {
    const output = target(context, `scene-effect-output-${index}`, {
      format: scene.format as GPUTextureFormat,
      size:
        topology.extent === undefined ? 'surface' : renderExtentSize(topology.extent, 'internal'),
      domain: 'linear-hdr',
    });
    if (!output.ok) return output;
    const added = addTypedFullscreenPass(context.graph, {
      name: `scene-effect-${index}`,
      additionalReads: [{ key: 'chain-source', target: scene }],
      shader,
      input: postInput,
      outputs: [output.value],
      depth,
    });
    if (!added.ok) return added;
    postInput = output.value;
  }
  return ok(postInput);
}

type StandardAutoExposure = NonNullable<
  NonNullable<RenderPipelineBuildContext<RenderPipelineFrame>['standardOutput']>['autoExposure']
>;

/** Auto exposure needs its prepared same-frame producer projection. */
function requireAutoExposure(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
): Result<StandardAutoExposure | undefined, RenderGraphError> {
  const autoExposure = context.standardOutput?.autoExposure;
  if (route.features.exposure && autoExposure === undefined)
    return missingOutputResource(
      'a prepared same-frame auto-exposure producer projection',
      'prepare device-scoped auto-exposure resources before compiling Standard output',
      'standard-auto-exposure',
    );
  return ok(autoExposure);
}

/** Resolve TAA into the frame's history targets, which later stages then consume. */
function addStandardTemporalResolve(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  scene: RenderPipelineTarget,
  depth: RenderPipelineTarget,
  sceneTemporal: RenderPipelineTarget | undefined,
  secondaryReactivity: TemporalSecondaryReactivity | undefined,
  coverage: RenderPipelineTarget | undefined,
  coverageDepth: RenderPipelineTarget | undefined,
  opaqueGuide: RenderPipelineTarget | undefined,
  sceneVelocity: SceneVelocityInputs | undefined,
  writeHalf?: RenderPipelineTarget,
): Result<
  NonNullable<RenderPipelineBuildContext<RenderPipelineFrame>['taaHistory']>,
  RenderPipelineBuildError
> {
  if (sceneTemporal === undefined) {
    return err(missingTemporalContributor(topology, 'forgeax::standard::scene-data'));
  }
  const history = context.taaHistory;
  if (history === undefined) {
    return err(missingTemporalContributor(topology, 'forgeax::standard::taa-history'));
  }
  const resolveTargets: TypedTemporalResolveTargets = {
    scene,
    depth,
    currentTemporal: sceneTemporal,
    ...(sceneVelocity === undefined ? {} : { sceneVelocity }),
    ...(coverage === undefined ? {} : { coverage }),
    ...(coverageDepth === undefined ? {} : { coverageDepth }),
    ...(secondaryReactivity === undefined ? {} : { secondaryReactivity }),
    historyColor: history.previousColor,
    historyTemporal: history.previousTemporal,
    historyStability: history.previousStability,
    writeColor: history.currentColor,
    writeTemporal: history.currentTemporal,
    writeStability: history.currentStability,
  };
  const profile = topology.standardProfile;
  const fastTsr = profile?.tsrQuality === 'fast';
  if (topology.camera.antialias === 'tsr' && !fastTsr && opaqueGuide === undefined)
    return err(missingTemporalContributor(topology, 'forgeax::standard::opaque-guide'));
  const upper = temporalAnalysisCapacity(
    topology.surface.width,
    topology.surface.height,
    topology.camera.dynamicResolution?.maxScale,
  );
  const { previousFlicker, currentFlicker } = history;
  const resolve =
    topology.camera.antialias === 'tsr'
      ? addTsrPasses(
          context.graph,
          resolveTargets,
          opaqueGuide,
          {
            width: upper.width,
            height: upper.height,
          },
          usesTsrCompute(topology.lane),
          writeHalf,
          context.standardOutput?.autoExposure?.state,
          { quality: profile?.tsrQuality, shaderFloat16: profile?.shaderFloat16 },
        )
      : previousFlicker !== undefined && currentFlicker !== undefined
        ? addTypedTemporalResolvePass(context.graph, {
            ...resolveTargets,
            historyFlicker: previousFlicker,
            writeFlicker: currentFlicker,
          })
        : err(missingTemporalContributor(topology, 'forgeax::standard::taa-history'));
  if (!resolve.ok) return resolve;
  return ok(history);
}

/** Meter scene HDR after Motion Blur and before lens-domain filters. */
function addExposureMeter(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  source: RenderPipelineTarget,
  autoExposure: StandardAutoExposure | undefined,
  halfResolution: boolean,
): Result<void, RenderPipelineBuildError> {
  if (!route.features.exposure || autoExposure === undefined) return ok(undefined);
  return addAutoExposureGraphPasses(context, {
    source,
    resources: autoExposure,
    halfResolution,
    ...postOutputExtent(topology),
  });
}

function standardFeatureTargets(
  scene: RenderPipelineTarget,
  depth: RenderPipelineTarget,
): StandardFeatureTargets {
  return [
    { ...scene, kind: 'scene-color' },
    { ...depth, kind: 'scene-depth' },
  ];
}

/**
 * Feature projection and the built-in fallback share one target contract.
 * The projection runs after TAA so Motion Blur consumes the resolved color,
 * then both paths feed the same linear float target into Bloom/Output.
 */
function contributeStandardSceneFeatureSet(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  featureTargets: StandardFeatureTargets,
  semanticSource: RenderPipelineTarget | undefined,
  namedTargets: Record<string, RenderPipelineTarget>,
  extraExclude: readonly string[] = [],
) {
  return context.contributeFeatures({
    targets: featureTargets,
    semanticTargets:
      semanticSource === undefined
        ? []
        : [bindStandardSceneDataTarget(semanticSource, topology, SCENE_DATA_TEMPORAL_V1_SCHEMA)],
    namedTargets,
    standardSurfaceAccesses: [],
    exclude: [
      BARREL_DISTORTION_FEATURE_IDENTITY,
      EDITOR_ASSISTANCE_FEATURE_IDENTITY,
      ...extraExclude,
    ],
  });
}

function addSceneFeatureStages(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  featureTargets: StandardFeatureTargets,
  postInput: RenderPipelineTarget,
  postTemporal: RenderPipelineTarget | undefined,
  sceneTemporal: RenderPipelineTarget | undefined,
  sceneVelocity: SceneVelocityInputs | undefined,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  if (route.clearOnly) return ok(postInput);
  if (!route.motionBlur) {
    const features = contributeStandardSceneFeatureSet(
      context,
      topology,
      featureTargets,
      sceneVelocity !== undefined ? undefined : sceneTemporal,
      {},
    );
    return features.ok ? ok(postInput) : features;
  }
  return addMotionBlurStage(
    context,
    topology,
    route,
    featureTargets,
    postInput,
    postTemporal,
    sceneTemporal,
    route.features.temporal && topology.opaque.lane === 'forward' ? undefined : sceneVelocity,
  );
}

function addMotionBlurStage(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  featureTargets: StandardFeatureTargets,
  postInput: RenderPipelineTarget,
  postTemporal: RenderPipelineTarget | undefined,
  sceneTemporal: RenderPipelineTarget | undefined,
  velocity: SceneVelocityInputs | undefined,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  if (postTemporal === undefined && (sceneTemporal === undefined || velocity === undefined))
    return err(
      new Error('Motion Blur requires the Standard scene-data producer') as RenderGraphError,
    );
  const blurred = target(context, 'motion-blurred-color', {
    format: 'rgba16float',
    size: 'surface',
    domain: route.hdr ? 'linear-hdr' : 'linear-ldr',
  });
  if (!blurred.ok) return blurred;
  const features = contributeStandardSceneFeatureSet(
    context,
    topology,
    featureTargets,
    velocity === undefined ? postTemporal : undefined,
    { 'motion-input': postInput, 'motion-output': blurred.value },
    velocity === undefined ? [] : [MOTION_BLUR_FEATURE_IDENTITY],
  );
  if (!features.ok) return features;
  const temporal = velocity === undefined ? postTemporal : sceneTemporal;
  if (
    temporal !== undefined &&
    (velocity !== undefined || context.hasFeature?.(MOTION_BLUR_FEATURE_IDENTITY) !== true)
  ) {
    const native = addNativeMotionBlur(
      context.graph,
      postInput,
      temporal,
      velocity,
      blurred.value,
      topology.surface.width,
      topology.surface.height,
      topology.lane.compute && topology.lane.storageBuffer && topology.lane.storageTexture === true,
    );
    return native.ok ? ok(blurred.value) : native;
  }
  return ok(blurred.value);
}

/** Copy the original scene only after all generic scene-target writers. */
function addSceneObservation(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  scene: RenderPipelineTarget,
): Result<void, RenderPipelineBuildError> {
  if (route.clearOnly) return ok(undefined);
  // Indirect VFX can write this target in the generic feature stage. Keep the
  // observation after those writers and before HDR lens/output processing.
  return addTypedFrameObservationPass(context.graph, scene);
}

function postOutputExtent(topology: RenderPipelineTopology) {
  return {
    width: topology.extent?.outputWidth ?? topology.surface.width,
    height: topology.extent?.outputHeight ?? topology.surface.height,
  };
}

interface PortableHdrInput {
  readonly color: RenderPipelineTarget;
  readonly glare?: RenderPipelineTarget | undefined;
}

function addHdrLensStages(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  input: RenderPipelineTarget,
  halfScene?: RenderPipelineTarget,
): Result<PortableHdrInput, RenderPipelineBuildError> {
  const fringed = route.features.chromaticAberration
    ? addFullscreenTargetStage(
        context,
        'standard-chromatic-aberration',
        'chromatic-aberration',
        CHROMATIC_ABERRATION_POST_PROCESS_ID,
        input,
        input.domain === 'linear-ldr' ? 'linear-ldr' : 'linear-hdr',
      )
    : ok(input);
  if (!fringed.ok) return fringed;
  if (route.hdr && route.features.lensFlare) {
    const glare = addLensFlareContribution(
      context,
      topology,
      input,
      halfScene,
      route.features.bloom,
    );
    return glare.ok ? ok({ color: fringed.value, glare: glare.value }) : glare;
  }
  const colored = route.features.bloom
    ? addStandardBloom(
        context,
        topology,
        fringed.value,
        route.features.chromaticAberration ? undefined : halfScene,
      )
    : fringed;
  return colored.ok ? ok({ color: colored.value }) : colored;
}

/** Scene highlights and Bloom filters share the pre-fringe HDR downsample. */
function addLensFlareContribution(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  scene: RenderPipelineTarget,
  halfScene: RenderPipelineTarget | undefined,
  bloom: boolean,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const extent = postOutputExtent(topology);
  const seed =
    halfScene === undefined
      ? addPostSceneColorHalf(context.graph, extent, scene, 'post-scene-color-half-lens')
      : ok(halfScene);
  if (!seed.ok) return seed;
  const filtered = bloom
    ? addStandardBloomFilters(context, topology, scene, seed.value)
    : ok(undefined);
  if (!filtered.ok) return filtered;
  return addLensFlarePasses(context.graph, seed.value, extent, filtered.value);
}

function addFullscreenTargetStage(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  targetLabel: string,
  passName: string,
  shader: string,
  input: RenderPipelineTarget,
  domain: 'linear-hdr' | 'linear-ldr' = 'linear-ldr',
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const out = target(context, targetLabel, {
    lifetime: 'pass-local',
    format: 'rgba16float',
    size: 'surface',
    domain,
  });
  if (!out.ok) return out;
  const pass = addTypedFullscreenPass(context.graph, {
    name: passName,
    shader,
    input,
    outputs: [out.value],
  });
  return pass.ok ? ok(out.value) : pass;
}

export function addStandardBloom(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  scene: RenderPipelineTarget,
  halfScene?: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const { width, height } = postOutputExtent(topology);
  const { label, format } = STANDARD_BLOOM_TARGET_SPEC.composited;
  const composited = target(context, label, {
    format,
    size: { width, height },
    domain: 'linear-hdr',
  });
  if (!composited.ok) return composited;
  const filters = addStandardBloomFilters(context, topology, scene, halfScene, composited.value);
  if (!filters.ok) return filters;
  return ok(composited.value);
}

function addStandardBloomFilters(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  scene: RenderPipelineTarget,
  halfScene?: RenderPipelineTarget,
  composited?: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const extent = postOutputExtent(topology);
  const levels = deriveStandardBloomLevels(
    extent.width,
    extent.height,
    topology.camera.bloomQuality ?? BLOOM_QUALITY_HIGH,
  );
  const compute = topology.lane.compute && topology.lane.storageTexture === true;
  const computeFilter = composited === undefined && compute;
  const format: BloomFilterFormat = computeFilter
    ? 'rgba16float'
    : bloomFilterFormat(context.capabilities);
  const shaderFloat16 = topology.standardProfile?.shaderFloat16 === true;
  const seed =
    halfScene === undefined
      ? addPostSceneColorHalf(context.graph, extent, scene, 'post-scene-color-half-bloom')
      : ok(halfScene);
  if (!seed.ok) return seed;
  const prefiltered =
    topology.camera.bloomPrefilter === true
      ? addPostSceneColorHalf(
          context.graph,
          extent,
          seed.value,
          'bloom-prefilter',
          'bloom-threshold',
        )
      : seed;
  if (!prefiltered.ok) return prefiltered;
  const sources = addBloomDownsampleChain(
    context.graph,
    prefiltered.value,
    levels,
    compute,
    shaderFloat16,
  );
  if (!sources.ok) return sources;
  const horizontal = declareBloomLevels(
    context,
    levels,
    format,
    STANDARD_BLOOM_TARGET_SPEC.horizontalPrefix,
  );
  if (!horizontal.ok) return horizontal;
  const vertical = declareBloomLevels(
    context,
    levels,
    format,
    STANDARD_BLOOM_TARGET_SPEC.verticalPrefix,
  );
  if (!vertical.ok) return vertical;
  if (computeFilter) {
    return addBloomFilterComputePass(context.graph, {
      sources: sources.value,
      horizontal: horizontal.value,
      vertical: vertical.value,
      levels,
      shaderFloat16,
    });
  }
  return addTypedBloomPasses(context.graph, {
    scene,
    sources: sources.value,
    ...(composited === undefined ? {} : { composited }),
    horizontal: horizontal.value,
    vertical: vertical.value,
  });
}

function declareBloomLevels(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  dimensions: readonly StandardBloomLevelDimensions[],
  format: BloomFilterFormat,
  prefix: string,
): Result<RenderPipelineTarget[], RenderGraphError> {
  const levels: RenderPipelineTarget[] = [];
  for (const size of dimensions) {
    const label = prefix + levels.length;
    const descriptor = { label, format, size, domain: 'linear-hdr' as const };
    const level = target(context, label, descriptor);
    if (!level.ok) return level;
    levels.push(level.value);
  }
  return ok(levels);
}

function addExposureWhiteBalance(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  source: PortableHdrInput,
  autoExposure: StandardAutoExposure | undefined,
): Result<PortableHdrInput, RenderPipelineBuildError> {
  if (!route.features.exposure && !route.features.whiteBalance) return ok(source);
  const exposureOutput = target(context, 'standard-exposure-white-balance', {
    lifetime: 'pass-local',
    format: source.color.format === 'rgba32float' ? 'rgba32float' : 'rgba16float',
    size: 'surface',
    domain: 'linear-hdr',
  });
  if (!exposureOutput.ok) return exposureOutput;
  const exposurePass = addAutoExposureExposurePass(
    context,
    source.color,
    exposureOutput.value,
    route.features.exposure ? autoExposure : undefined,
    {
      temperature: topology.output?.temperature ?? 6504,
      tint: topology.output?.tint ?? 0,
    },
    source.glare,
  );
  if (!exposurePass.ok) return exposurePass;
  return ok({ color: exposureOutput.value });
}

const linearLdrTarget = (
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  label: string,
  passLocal = true,
) =>
  target(context, label, {
    ...(passLocal ? { lifetime: 'pass-local' as const } : {}),
    format: 'rgba16float',
    size: 'surface',
    domain: 'linear-ldr',
  });

function addEditorAssistanceStages(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: Pick<StandardPostRoute, 'editorAssistance' | 'editorOutline'>,
  depth: RenderPipelineTarget,
  internalSize: GraphTextureDescriptor['size'],
  featureTargets: StandardFeatureTargets,
  postInput: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const editorReady =
    route.editorAssistance &&
    context.hasFeatureRasterWork?.(EDITOR_ASSISTANCE_FEATURE_IDENTITY) === true;
  if (route.editorOutline && editorReady) {
    const outlined = addOutlinePasses(context.graph, postInput, depth, internalSize, {
      prefix: 'editor-outline',
      programPrefix: 'forgeax.editor-outline',
      selection: (frame) => frame.editorAssistance?.source.outline,
    });
    if (!outlined.ok) return outlined;
    postInput = outlined.value;
  }
  if (editorReady) {
    const output = linearLdrTarget(context, 'standard-editor-assistance', false);
    if (!output.ok) return output;
    const assistance = context.contributeFeatures({
      targets: featureTargets,
      semanticTargets: [],
      namedTargets: {
        'editor-input': postInput,
        'editor-output': output.value,
        'editor-depth': depth,
      },
      standardSurfaceAccesses: [],
      include: [EDITOR_ASSISTANCE_FEATURE_IDENTITY],
    });
    if (!assistance.ok) return assistance;
    postInput = output.value;
  }
  return ok(postInput);
}

/** Tone mapping, color LUT and the linear-LDR spatial effects before output encoding. */
function addLinearLdrStages(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  depth: RenderPipelineTarget,
  internalSize: GraphTextureDescriptor['size'],
  featureTargets: StandardFeatureTargets,
  input: PortableHdrInput,
  finalPresent: RenderPipelineTarget,
  waterInfoTargets?: WaterInfoGraphTargets,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const toned = addToneStage(context, route, input.color, input.glare);
  if (!toned.ok) return toned;
  let postInput = toned.value;
  if (route.features.lut) {
    const lut = addColorLutStage(context, route, postInput, finalPresent, input.glare);
    if (!lut.ok) return lut;
    postInput = lut.value;
  }
  return addLinearLdrExtensions(
    context,
    route,
    depth,
    internalSize,
    featureTargets,
    postInput,
    waterInfoTargets,
  );
}

function addLinearLdrExtensions(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  depth: RenderPipelineTarget,
  internalSize: GraphTextureDescriptor['size'],
  featureTargets: StandardFeatureTargets,
  input: RenderPipelineTarget,
  waterInfoTargets?: WaterInfoGraphTargets,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  let postInput = input;
  if (route.features.outline && route.distanceOutlineFirstStep === undefined) {
    const outlined = addOutlinePasses(
      context.graph,
      postInput,
      depth,
      internalSize,
      route.editorAssistance
        ? {
            selection: (frame) => {
              const selection =
                frame.editorAssistance === undefined
                  ? frame.camera.outline
                  : frame.editorAssistance.authoredOutline;
              return selection?.distanceField ? undefined : selection;
            },
          }
        : {},
      waterInfoTargets,
    );
    if (!outlined.ok) return outlined;
    postInput = outlined.value;
  }
  const assistance = addEditorAssistanceStages(
    context,
    route,
    depth,
    internalSize,
    featureTargets,
    postInput,
  );
  if (!assistance.ok) return assistance;
  postInput = assistance.value;
  // Debug geometry is world-space scene content. Insert it before the spatial
  // warp so its lines and markers bend with the rendered world. Screen-space
  // diagnostics remain on the final surface when no warp is active.
  if (route.rawOnly || route.debugOverlayBeforePost) {
    const overlay = addTypedDebugOverlayPass(context.graph, postInput);
    if (!overlay.ok) return overlay;
  }
  return ok(postInput);
}

interface SpatialOutputInput {
  readonly color: RenderPipelineTarget;
  readonly smaaWeights?: RenderPipelineTarget;
}

/** Edges follow pre-Tonemap scene coordinates; the lens warp follows the blend. */
function addSpatialOutputStages(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  featureTargets: StandardFeatureTargets,
  preTone: RenderPipelineTarget,
  postTone: RenderPipelineTarget,
  retainLinear: boolean,
): Result<SpatialOutputInput, RenderPipelineBuildError> {
  let color = postTone;
  if (route.features.smaa) {
    const weights = addSmaaWeights(context.graph, preTone);
    if (!weights.ok) return weights;
    if (!retainLinear && !route.features.barrelDistortion)
      return ok({ color, smaaWeights: weights.value });
    const blended = addSmaaBlend(context.graph, color, weights.value);
    if (!blended.ok) return blended;
    color = blended.value;
  }
  if (route.features.barrelDistortion) {
    const barrel = addBarrelDistortionStage(context, featureTargets, color);
    if (!barrel.ok) return barrel;
    color = barrel.value;
  }
  return ok({ color });
}

/**
 * Tone mapping and output encoding are separate entry points when a LUT is
 * enabled or auto exposure is active: the LUT must sample linear LDR, and
 * the single OETF writer runs only after LUT and optional FXAA.
 * A missing linear-LDR observation needs its own tone-only producer. It must
 * not move the ordinary FXAA pass across the output encoding boundary.
 */
function addToneStage(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  postInput: RenderPipelineTarget,
  glare?: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const observesLinearLdr = observingDomain(context, 'linear-ldr');
  if (route.fusedToneLut || !(route.splitOutput || observesLinearLdr)) return ok(postInput);
  const toneOutput = linearLdrTarget(context, 'standard-tone-output');
  if (!toneOutput.ok) return toneOutput;
  const transformed = addTypedOutputTransformPass(context.graph, postInput, toneOutput.value, {
    dither: false,
    name: 'standard-tone',
    fragmentEntryPoint: 'fs_tone_only',
    glare,
  });
  if (!transformed.ok) return transformed;
  if (route.splitOutput) return ok(toneOutput.value);
  const captured = addObservationCapturePass(context.graph, toneOutput.value, 'linear-ldr');
  return captured.ok ? ok(postInput) : captured;
}

function addColorLutStage(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  postInput: RenderPipelineTarget,
  finalPresent: RenderPipelineTarget,
  glare?: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const colorLut = context.standardOutput?.colorLut;
  if (colorLut === undefined)
    return missingOutputResource(
      'a prepared resident Standard color LUT projection',
      'resolve and admit the TextureAsset LUT before compiling Standard output',
      'standard-color-lut',
    );
  if (route.fusedToneLut) {
    const fused = addStandardToneLutPass(
      context.graph,
      postInput,
      finalPresent,
      colorLut,
      route.outputDither,
      glare,
    );
    return fused.ok ? ok(finalPresent) : fused;
  }
  const lutOutput = linearLdrTarget(context, 'standard-color-lut');
  if (!lutOutput.ok) return lutOutput;
  const lutPass = addStandardColorLutPass(context.graph, postInput, lutOutput.value, colorLut);
  return lutPass.ok ? ok(lutOutput.value) : lutPass;
}

function addBarrelDistortionStage(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  featureTargets: StandardFeatureTargets,
  postInput: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  if (context.hasFeature?.(BARREL_DISTORTION_FEATURE_IDENTITY) === true) {
    const barrelOutput = linearLdrTarget(context, 'standard-barrel-distortion');
    if (!barrelOutput.ok) return barrelOutput;
    const barrel = context.contributeFeatures({
      targets: featureTargets,
      semanticTargets: [],
      namedTargets: { 'barrel-input': postInput, 'barrel-output': barrelOutput.value },
      standardSurfaceAccesses: [],
      include: [BARREL_DISTORTION_FEATURE_IDENTITY],
    });
    return barrel.ok ? ok(barrelOutput.value) : barrel;
  }
  return addFullscreenTargetStage(
    context,
    'standard-barrel-distortion',
    'barrel-distortion',
    BARREL_DISTORTION_POST_PROCESS_ID,
    postInput,
  );
}

const declareEncodedFxaaInput = (
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  name: 'standard-grade-output' | 'standard-output-color',
  compact: boolean,
) => encodedDisplayTarget(context, name, compact ? 'rgba8unorm' : 'rgba16float', true);

const FXAA_NO_DITHER_PARAMS = new Uint8Array(16);

/**
 * Split output keeps FXAA in linear LDR; the combined route encodes first and
 * lets FXAA write the encoded endpoint.
 */
function addFxaaStage(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  postInput: RenderPipelineTarget,
  encodedOutput: RenderPipelineTarget,
  glare?: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const compact = !route.splitOutput && isUnorm8DisplayTarget(encodedOutput);
  const output = route.splitOutput
    ? linearLdrTarget(context, 'standard-fxaa-output', false)
    : declareEncodedFxaaInput(context, 'standard-output-color', compact);
  if (!output.ok) return output;
  if (!route.splitOutput) {
    // Dither the first 8-bit write while sub-code precision is still available.
    const outputTransform = addTypedOutputTransformPass(context.graph, postInput, output.value, {
      dither: compact ? route.outputDither : false,
      glare,
    });
    if (!outputTransform.ok) return outputTransform;
  }
  const aa = addTypedFullscreenPass(context.graph, {
    name: 'fxaa',
    shader: 'fxaa',
    input: route.splitOutput ? postInput : output.value,
    outputs: [route.splitOutput ? output.value : encodedOutput],
    ...(route.splitOutput || compact ? { paramsTransform: () => FXAA_NO_DITHER_PARAMS } : {}),
  });
  return aa.ok ? ok(route.splitOutput ? output.value : postInput) : aa;
}

/** Without FXAA the combined route encodes once, unless split encoding runs later. */
function addCombinedOutputTransform(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  postInput: RenderPipelineTarget,
  encodedOutput: RenderPipelineTarget,
  glare?: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  if (route.splitOutput) return ok(postInput);
  const transformed = addTypedOutputTransformPass(context.graph, postInput, encodedOutput, {
    dither:
      route.rawOnly && route.postEffects.length > 0 && !isUnorm8DisplayTarget(encodedOutput)
        ? false
        : route.outputDither,
    glare,
  });
  return transformed.ok ? ok(postInput) : transformed;
}

/** FXAA or the combined output transform, then lens effects and split output encoding. */
function addOutputEncodingStages(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  input: SpatialOutputInput,
  encodedOutput: RenderPipelineTarget,
  glare?: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  let postInput = input.color;
  if (route.hdr || route.linearLdr || route.features.fxaa || route.rawOnly || route.motionBlur) {
    const transformed = route.features.fxaa
      ? addFxaaStage(context, route, postInput, encodedOutput, glare)
      : addCombinedOutputTransform(context, route, postInput, encodedOutput, glare);
    if (!transformed.ok) return transformed;
    postInput = transformed.value;
  }
  if (route.features.lensEffects) {
    const lens = addFullscreenTargetStage(
      context,
      'standard-lens-effects',
      'lens-effects',
      LENS_EFFECTS_POST_PROCESS_ID,
      postInput,
    );
    if (!lens.ok) return lens;
    postInput = lens.value;
  }
  if (route.splitOutput && !route.fusedToneLut) {
    const outputTransform = addTypedOutputTransformPass(context.graph, postInput, encodedOutput, {
      dither: route.outputDither,
      name: input.smaaWeights === undefined ? 'standard-output-encoding' : 'smaa-blend',
      fragmentEntryPoint: 'fs_encode_only',
      smaaWeights: input.smaaWeights,
      observationCaptureDomains: context.observationCaptureDomains?.filter(
        (domain) => domain !== 'final-display',
      ),
    });
    if (!outputTransform.ok) return outputTransform;
    postInput = encodedOutput;
  }
  return ok(postInput);
}

/** Screen-space overlay, final-display observation and the raw-only observed present. */
function addStandardPresentStages(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  route: StandardPostRoute,
  surface: StandardPostSurface,
  finalPresent: RenderPipelineTarget,
  observedOutput: RenderPipelineTarget | undefined,
): Result<void, RenderPipelineBuildError> {
  if (!route.rawOnly && !route.debugOverlayBeforePost) {
    const overlay = addTypedDebugOverlayPass(context.graph, surface.display ?? surface.storage);
    if (!overlay.ok) return overlay;
  }
  if (observingDomain(context, 'final-display')) {
    const captured = addObservationCapturePass(context.graph, finalPresent, 'final-display');
    if (!captured.ok) return captured;
  }
  if (observedOutput !== undefined) {
    // A raw-only surface cannot be copied. Capture the same encoded 8-bit
    // output that is presented, then transfer it without another color transform.
    const presented = addTypedOutputTransformPass(context.graph, finalPresent, surface.storage, {
      name: 'standard-observed-present',
      fragmentEntryPoint: 'fs_present',
    });
    if (!presented.ok) return presented;
  }
  return ok(undefined);
}

/** Grade and Encode agree on the physical attachment and its dither boundary. */
function declareNativeGradeTargets(
  context: StandardPostContext,
  features: StandardPostRoute['features'],
  finalPresent: RenderPipelineTarget,
  linearSeam: boolean,
) {
  // Grain consumes fractional encoded color after FXAA, as do float destinations.
  const compact = features.fxaa && !features.lensEffects && isUnorm8DisplayTarget(finalPresent);
  const encoded = features.fxaa
    ? declareEncodedFxaaInput(context, 'standard-grade-output', compact)
    : ok(finalPresent);
  if (!encoded.ok) return encoded;
  const grade = linearSeam ? linearLdrTarget(context, 'standard-grade-linear', false) : encoded;
  return grade.ok ? ok({ grade: grade.value, encoded: encoded.value, compact }) : grade;
}

/** Fused default core, with explicitly selected spatial extensions in linear LDR. */
function addNativeStandardOutput(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  input: RenderPipelineTarget,
  autoExposure: StandardAutoExposure | undefined,
  finalPresent: RenderPipelineTarget,
  depth: RenderPipelineTarget,
  featureTargets: StandardFeatureTargets,
  waterInfoTargets?: WaterInfoGraphTargets,
  halfScene?: RenderPipelineTarget,
): Result<void, RenderPipelineBuildError> {
  const lensFlare = route.hdr && route.features.lensFlare;
  const glare = lensFlare
    ? addLensFlareContribution(context, topology, input, halfScene, route.features.bloom)
    : route.features.bloom
      ? addStandardBloomFilters(context, topology, input, halfScene)
      : ok(undefined);
  if (!glare.ok) return glare;
  const lut = context.standardOutput?.colorLut;
  if (route.features.lut && lut === undefined)
    return missingOutputResource(
      'the selected native Grade LUT has a prepared graph projection',
      'prepare the selected Camera color LUT before compiling its output graph',
    );
  const linearSeam = nativeGradeNeedsLinearImage(
    topology.camera,
    observingDomain(context, 'linear-ldr'),
  );
  const outputs = declareNativeGradeTargets(context, route.features, finalPresent, linearSeam);
  if (!outputs.ok) return outputs;
  const { grade, encoded, compact } = outputs.value;
  const parameters = addNativeOutputParameters(context.graph, {
    bloomIntensity: lensFlare ? 1 : route.features.bloom ? 'camera' : 0,
    lut: route.features.lut ? lut : undefined,
    sharpen: 0,
    dither: route.outputDither,
    ditherAtEncoding: compact,
    finishInGrade: !route.features.fxaa,
    linearGrade: linearSeam,
  });
  if (!parameters.ok) return parameters;
  const outputOptions = { shaderFloat16: topology.standardProfile?.shaderFloat16 === true };
  const graded = addNativeOutputPass(
    context.graph,
    'standard-grade',
    input,
    grade,
    parameters.value,
    {
      kind: 'grade',
      exposure: route.features.exposure ? autoExposure?.candidate : undefined,
      bloom: glare.value,
      lut: route.features.lut ? lut : undefined,
    },
    outputOptions,
  );
  if (!graded.ok) return graded;
  const encodeLinearSeam = (): Result<void, RenderPipelineBuildError> => {
    if (!linearSeam) return ok(undefined);
    const extended = addLinearLdrExtensions(
      context,
      route,
      depth,
      renderInternalSize(topology),
      featureTargets,
      grade,
      waterInfoTargets,
    );
    if (!extended.ok) return extended;
    const observeLinear = observingDomain(context, 'linear-ldr');
    const spatial = addSpatialOutputStages(
      context,
      route,
      featureTargets,
      input,
      extended.value,
      observeLinear,
    );
    if (!spatial.ok) return spatial;
    const { color, smaaWeights } = spatial.value;
    if (observeLinear) {
      const captured = addObservationCapturePass(context.graph, color, 'linear-ldr');
      if (!captured.ok) return captured;
    }
    return addNativeOutputPass(
      context.graph,
      smaaWeights === undefined ? 'standard-encode' : 'smaa-blend',
      color,
      encoded,
      parameters.value,
      { kind: 'encode', smaaWeights },
      outputOptions,
    );
  };
  const encode = encodeLinearSeam();
  if (!encode.ok) return encode;
  return route.features.fxaa
    ? addNativeOutputPass(
        context.graph,
        'standard-final',
        encoded,
        finalPresent,
        parameters.value,
        { kind: 'final', fxaa: true },
        outputOptions,
      )
    : ok(undefined);
}

interface StandardPostInputs {
  readonly sceneTemporal?: RenderPipelineTarget | undefined;
  /** Visible surface depth paired with scene color when it differs from opaque depth. */
  readonly sceneColorDepth?: RenderPipelineTarget;
  readonly secondaryReactivity?: TemporalSecondaryReactivity | undefined;
  readonly coverage?: RenderPipelineTarget | undefined;
  readonly coverageDepth?: RenderPipelineTarget | undefined;
  readonly opaqueGuide?: RenderPipelineTarget | undefined;
  readonly waterInfoTargets?: WaterInfoGraphTargets | undefined;
  readonly gpuDriven?: RenderPipelineGpuDrivenProjection | undefined;
  readonly waterFoamSimulation?: GraphTextureView | undefined;
  readonly sceneVelocity?: SceneVelocityInputs | undefined;
}

const EMPTY_POST_INPUTS: StandardPostInputs = {};

function preparePostHalfScene(
  context: StandardPostContext,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
) {
  const extent = postOutputExtent(topology);
  const meterHalf = route.features.exposure && topology.output?.autoExposureHalfRes === true;
  const lensFlare = route.hdr && route.features.lensFlare;
  const lensUsesUnfilteredScene =
    route.distanceOutlineFirstStep === undefined &&
    !topology.hdrOutputEffects?.length &&
    (lensFlare || !route.features.chromaticAberration || usesNativeGrade(topology));
  const needsHalf = meterHalf || ((lensFlare || route.features.bloom) && lensUsesUnfilteredScene);
  const fusedHalf =
    needsHalf &&
    route.features.temporal &&
    topology.camera.antialias === 'tsr' &&
    usesTsrCompute(topology.lane) &&
    !route.motionBlur &&
    context.hasFeatureWork?.(undefined, 'post') === false
      ? declarePostSceneColorHalf(context.graph, extent, 'post-scene-color-half')
      : ok(undefined);
  return fusedHalf.ok
    ? ok({ extent, meterHalf, lensUsesUnfilteredScene, needsHalf, fusedHalf: fusedHalf.value })
    : fusedHalf;
}

function addStandardPostTemporalInputs(
  context: StandardPostContext,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  scene: RenderPipelineTarget,
  depth: RenderPipelineTarget,
  visibleDepth: RenderPipelineTarget,
  needsOutputDepth: boolean,
  inputs: StandardPostInputs,
) {
  const {
    sceneTemporal,
    secondaryReactivity,
    coverage,
    coverageDepth,
    opaqueGuide,
    waterInfoTargets,
    gpuDriven,
    waterFoamSimulation,
    sceneVelocity,
  } = inputs;
  const preTemporal = addPreTemporalEffects(
    context,
    topology,
    route.preTemporalEffects,
    scene,
    depth,
  );
  if (!preTemporal.ok) return preTemporal;
  const focused = route.features.dof
    ? addDepthOfFieldPasses(
        context.graph,
        topology.camera.depthOfField,
        renderInternalCopySize(topology),
        preTemporal.value,
        visibleDepth,
        context.capabilities?.rg16floatRenderable ? 'rg16float' : 'rgba16float',
        topology.lane,
      )
    : preTemporal;
  if (!focused.ok) return focused;
  const shafted =
    route.hdr && route.features.lightShafts
      ? addLightShaftPasses(
          context.graph,
          renderInternalCopySize(topology),
          focused.value,
          visibleDepth,
        )
      : focused;
  if (!shafted.ok) return shafted;
  let preMotionColor = shafted.value;
  let postTemporal = sceneVelocity === undefined ? sceneTemporal : undefined;
  const autoExposure = requireAutoExposure(context, route);
  if (!autoExposure.ok) return autoExposure;
  const halfPlan = preparePostHalfScene(context, topology, route);
  if (!halfPlan.ok) return halfPlan;
  const { fusedHalf } = halfPlan.value;
  const prepareTemporalAndOutputDepth = () => {
    if (route.features.temporal) {
      const history = addStandardTemporalResolve(
        context,
        topology,
        preMotionColor,
        depth,
        sceneTemporal,
        secondaryReactivity,
        coverage,
        coverageDepth,
        opaqueGuide,
        sceneVelocity,
        fusedHalf,
      );
      if (!history.ok) return history;
      preMotionColor = history.value.currentColor;
      postTemporal = history.value.currentTemporal;
    }
    return addStandardPostProcessDepth(context, topology, scene, {
      requested: needsOutputDepth,
      temporal: route.features.temporal,
      visibleDepth,
      gpuDriven,
      waterInfoTargets,
      waterFoamSimulation,
    });
  };
  const exactDepth = prepareTemporalAndOutputDepth();
  if (!exactDepth.ok) return exactDepth;
  return ok({
    preMotionColor,
    postTemporal,
    exactDepth: exactDepth.value,
    autoExposure: autoExposure.value,
    ...halfPlan.value,
  });
}

function addStandardHdrOutputEffects(
  context: StandardPostContext,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  input: RenderPipelineTarget,
  depth: RenderPipelineTarget,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const outlined =
    route.distanceOutlineFirstStep === undefined
      ? ok(input)
      : addDistanceOutlinePasses(context.graph, input, depth, route.distanceOutlineFirstStep);
  if (!outlined.ok || route.clearOnly || topology.camera.postProcessing === false) return outlined;
  return addHdrOutputEffects(context, topology, outlined.value);
}

function reusableSsrHalfScene(
  context: StandardPostContext,
  topology: RenderPipelineTopology,
  route: StandardPostRoute,
  extent: { readonly width: number; readonly height: number },
): RenderPipelineTarget | undefined {
  const internal = renderInternalCopySize(topology);
  const reuseHistory =
    context.ssrSceneColorOutput !== undefined &&
    !route.motionBlur &&
    context.hasFeatureWork?.(undefined, 'post') === false &&
    internal.width === extent.width &&
    internal.height === extent.height &&
    extent.width % 2 === 0 &&
    extent.height % 2 === 0;
  return reuseHistory ? context.ssrSceneColorOutput : undefined;
}

/**
 * Build the one Standard post chain shared by direct and clustered lighting.
 * Bloom is admitted before any Bloom target is declared, keeping the disabled
 * path exact-zero while building one bounded five-level HDR
 * horizontal/vertical Gaussian pyramid for the enabled path.
 */
export function addStandardPost(
  context: StandardPostContext,
  topology: RenderPipelineTopology,
  scene: RenderPipelineTarget,
  depth: RenderPipelineTarget,
  surface: StandardPostSurface,
  inputs: StandardPostInputs = EMPTY_POST_INPUTS,
): Result<void, RenderPipelineBuildError> {
  const { sceneTemporal, sceneColorDepth, waterInfoTargets, sceneVelocity } = inputs;
  if (topology.clearOnly === true && surface.display === undefined) {
    return addClearOnlyPresent(context, scene, surface);
  }
  const route = standardPostRoute(context, topology);
  const capabilityFailure = lensCapabilityFailure(context, route.features);
  if (capabilityFailure !== undefined) return err(capabilityFailure);
  const output = declareStandardColorOutput(context, topology, route, surface);
  if (!output.ok) return output;
  const {
    color,
    effectInput,
    endpoint,
    endpointFeatures,
    needsOutputDepth,
    observed: observedOutput,
  } = output.value;
  const visibleDepth = sceneColorDepth ?? depth;
  const encodedOutput = effectInput ?? color;
  const hdr = addStandardPostTemporalInputs(
    context,
    topology,
    route,
    scene,
    depth,
    visibleDepth,
    needsOutputDepth,
    inputs,
  );
  if (!hdr.ok) return hdr;
  const {
    preMotionColor,
    postTemporal,
    exactDepth,
    autoExposure,
    extent,
    meterHalf,
    lensUsesUnfilteredScene,
    needsHalf,
    fusedHalf,
  } = hdr.value;
  // Forward SSR saves the resolved scene color before display filters.
  if (context.ssrSceneColorOutput !== undefined) {
    const snapshot = addTypedFullscreenPass(context.graph, {
      name: 'ssr-scene-color-history',
      shader: SSR_SCENE_COLOR_HISTORY_PROGRAM.name,
      input: preMotionColor,
      outputs: [context.ssrSceneColorOutput],
    });
    if (!snapshot.ok) return snapshot;
  }
  const featureTargets = standardFeatureTargets(preMotionColor, depth);
  const featured = addSceneFeatureStages(
    context,
    topology,
    route,
    featureTargets,
    preMotionColor,
    postTemporal,
    sceneTemporal,
    sceneVelocity,
  );
  if (!featured.ok) return featured;
  // At even, matched extents the history's bilinear center is the same
  // four-texel box as post-scene-color-half. Both must see the same writer.
  const availableHalf = fusedHalf ?? reusableSsrHalfScene(context, topology, route, extent);
  const halfScene =
    needsHalf && availableHalf === undefined
      ? addPostSceneColorHalf(context.graph, extent, featured.value, 'post-scene-color-half')
      : ok(availableHalf);
  if (!halfScene.ok) return halfScene;
  const metered = addExposureMeter(
    context,
    topology,
    route,
    meterHalf ? (halfScene.value ?? featured.value) : featured.value,
    autoExposure,
    meterHalf,
  );
  if (!metered.ok) return metered;
  const observed = addSceneObservation(context, route, scene);
  if (!observed.ok) return observed;
  const highlighted = addStandardHdrOutputEffects(context, topology, route, featured.value, depth);
  if (!highlighted.ok) return highlighted;
  const hdrColor = highlighted.value;
  const publishStandardOutput = (selectedRoute: StandardPostRoute = route) => {
    if (effectInput !== undefined) {
      const effects = addTypedCompositePostEffects(
        context.graph,
        route.postEffects,
        effectInput,
        color,
        depth,
      );
      if (!effects.ok) return effects;
    }
    if (endpointFeatures !== undefined) {
      const features = addAfterTonemapFeatures(
        context,
        color,
        endpoint,
        endpointFeatures,
        visibleDepth,
        exactDepth,
        waterInfoTargets,
      );
      if (!features.ok) return features;
    }
    return addStandardPresentStages(context, selectedRoute, surface, endpoint, observedOutput);
  };
  const addSelectedColorOutput = () => {
    if (usesNativeGrade(topology)) {
      const native = addNativeStandardOutput(
        context,
        topology,
        route,
        hdrColor,
        autoExposure,
        encodedOutput,
        depth,
        featureTargets,
        waterInfoTargets,
        lensUsesUnfilteredScene ? halfScene.value : undefined,
      );
      if (!native.ok) return native;
      // V2's encoded debug overlay follows the shared feature/output publication.
      return publishStandardOutput({
        ...route,
        debugOverlayBeforePost: nativeGradeOverlaysLinearImage(
          topology.camera,
          observingDomain(context, 'linear-ldr'),
        ),
      });
    }
    const lensed = addHdrLensStages(
      context,
      topology,
      route,
      hdrColor,
      lensUsesUnfilteredScene ? halfScene.value : undefined,
    );
    if (!lensed.ok) return lensed;
    const exposed = addExposureWhiteBalance(context, topology, route, lensed.value, autoExposure);
    if (!exposed.ok) return exposed;
    const ldr = addLinearLdrStages(
      context,
      route,
      depth,
      renderInternalSize(topology),
      featureTargets,
      exposed.value,
      encodedOutput,
      waterInfoTargets,
    );
    if (!ldr.ok) return ldr;
    const spatial = addSpatialOutputStages(
      context,
      route,
      featureTargets,
      lensed.value.color,
      ldr.value,
      route.features.lensEffects || observingDomain(context, 'linear-ldr'),
    );
    if (!spatial.ok) return spatial;
    const encoded = addOutputEncodingStages(
      context,
      route,
      spatial.value,
      encodedOutput,
      route.splitOutput ? undefined : exposed.value.glare,
    );
    if (!encoded.ok) return encoded;
    return publishStandardOutput();
  };
  return addSelectedColorOutput();
}

export function addStandardDebugOutputPost(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  color: RenderPipelineTarget,
  depth: RenderPipelineTarget,
  surface: StandardPostSurface,
): Result<void, RenderPipelineBuildError> {
  const internalSize = renderInternalSize(topology);
  const featureTargets = standardFeatureTargets(color, depth);
  const assisted = addEditorAssistanceStages(
    context,
    {
      editorAssistance: topology.camera.editorAssistance === true,
      editorOutline: topology.camera.editorOutline === true,
    },
    depth,
    internalSize,
    featureTargets,
    color,
  );
  if (!assisted.ok) return assisted;
  const postInput = assisted.value;
  const rawOnly = topology.surface.profile?.kind === 'raw-only';
  if (rawOnly) {
    const overlay = addTypedDebugOverlayPass(context.graph, postInput);
    if (!overlay.ok) return overlay;
  }
  const observedTarget =
    rawOnly && observingDomain(context, 'final-display')
      ? encodedDisplayTarget(
          context,
          'standard-debug-observed',
          topology.surface.storageFormat,
          true,
        )
      : ok(undefined);
  if (!observedTarget.ok) return observedTarget;
  const encodedOutput = observedTarget.value ?? surface.storage;
  const encoded = addTypedOutputTransformPass(context.graph, postInput, encodedOutput, {
    dither: false,
    name: 'standard-output-encoding',
    fragmentEntryPoint: 'fs_encode_only',
  });
  if (!encoded.ok) return encoded;
  return addStandardPresentStages(
    context,
    { rawOnly, debugOverlayBeforePost: false } as StandardPostRoute,
    surface,
    encodedOutput,
    observedTarget.value,
  );
}

const BLOOM_DOWNSAMPLE_TILE_SIZE = 8;

function bloomDownsampleSource(levelCount: number, f16 = false) {
  const levels = Array.from({ length: levelCount }, (_, i) => i + 1);
  const prelude = f16 ? 'enable f16;\n' : '';
  const tileType = f16 ? 'vec4<f16>' : 'vec4<f32>';
  const storeTile = f16
    ? 'vec4<f16>(clamp(bloomMipPrecision(color), vec4<f32>(-65504.0), vec4<f32>(65504.0)))'
    : 'bloomMipPrecision(color)';
  const readTile = (expr: string) => (f16 ? `vec4<f32>(${expr})` : expr);
  return /* wgsl */ `${prelude}@group(0) @binding(0) var scene: texture_2d<f32>;
${levels.map((level) => `@group(0) @binding(${level}) var level${level}: texture_storage_2d<rgba16float, write>;`).join('\n')}
var<workgroup> tile: array<${tileType}, 64>;

fn bloomMipPrecision(value: vec4<f32>) -> vec4<f32> {
  const stepsPerUnit = 16777216.0;
  let subnormal = round(value * stepsPerUnit) / stepsPerUnit;
  return select(quantizeToF16(value), subnormal, abs(value) < vec4<f32>(1.0 / 16384.0));
}

@compute @workgroup_size(8, 8)
fn reduce_bloom(
  @builtin(global_invocation_id) id: vec3<u32>,
  @builtin(local_invocation_id) local: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  if (all(id.xy < textureDimensions(level1))) {
    let p = vec2<i32>(id.xy * 2u);
    let edge = vec2<i32>(textureDimensions(scene)) - 1;
    let color = (textureLoad(scene, p, 0) +
      textureLoad(scene, min(p + vec2<i32>(1, 0), edge), 0) +
      textureLoad(scene, min(p + vec2<i32>(0, 1), edge), 0) +
      textureLoad(scene, min(p + 1, edge), 0)) * 0.25;
    tile[lane] = ${storeTile};
    textureStore(level1, vec2<i32>(id.xy), color);
  }
  ${levels
    .slice(1)
    .map((level) => {
      const size = 2 ** (level - 1);
      const priorSize = size >> 1;
      return /* wgsl */ `
  workgroupBarrier();
  if (all(local.xy % ${size}u == vec2<u32>(0u))) {
    let pixel = id.xy / ${size}u;
    if (all(pixel < textureDimensions(level${level}))) {
      let prior = textureDimensions(level${level - 1});
      let x = select(0u, ${priorSize}u, pixel.x * 2u + 1u < prior.x);
      let y = select(0u, ${BLOOM_DOWNSAMPLE_TILE_SIZE * priorSize}u, pixel.y * 2u + 1u < prior.y);
      let color = (${readTile('tile[lane]')} + ${readTile('tile[lane + x]')} + ${readTile('tile[lane + y]')} + ${readTile('tile[lane + x + y]')}) * 0.25;
      ${level === levelCount ? '' : `tile[lane] = ${storeTile};`}
      textureStore(level${level}, vec2<i32>(pixel), color);
    }
  }`;
    })
    .join('\n')}
}
`;
}

function addBloomDownsampleChain(
  graph: RenderPipelineBuildContext<RenderPipelineFrame>['graph'],
  seed: RenderPipelineTarget,
  levels: readonly StandardBloomLevelDimensions[],
  compute: boolean,
  shaderFloat16 = false,
) {
  const sources = [seed];
  for (const [index, extent] of levels.slice(0, -1).entries()) {
    const label = `bloom-downsample-${index + 1}`;
    const prior = sources.at(-1) ?? seed;
    const reduced = compute
      ? declarePostSceneColorHalf(graph, extent, label)
      : addPostSceneColorHalf(graph, extent, prior, label);
    if (!reduced.ok) return reduced;
    sources.push(reduced.value);
  }
  const quarter = levels[1];
  if (compute && quarter !== undefined) {
    const name = 'bloom-downsample';
    const outputs = sources.slice(1);
    const bindings = new GraphPassBindings([
      { binding: 0, view: seed.view, sampleType: 'unfilterable-float' },
      ...outputs.map((target, slot) => ({
        binding: slot + 1,
        view: target.view,
        storageFormat: 'rgba16float' as const,
      })),
    ]);
    let state: ComputeState | undefined;
    const program = (frame: RenderPipelineFrame) => {
      if (state !== undefined) return state;
      const { runtime } = frame;
      const factory = runtime.immediateShaderModuleFactory ?? runtime.shaderModuleFactory;
      if (factory === undefined) throw computePipelineError(name);
      const useF16 = shaderFloat16 && deviceSupportsShaderFloat16(runtime.device);
      const source = bloomDownsampleSource(outputs.length, useF16);
      const label = useF16 ? `${name}-f16` : name;
      const module = factory.createShaderModule({ code: source, label }).unwrap();
      state = createComputeStateForModule(
        runtime.device,
        module,
        label,
        bindings.layout(4),
        'reduce_bloom',
      );
      return state;
    };
    registerScenePipelinePreparation(
      graph,
      (frame) => {
        program(frame);
        return false;
      },
      'utility',
    );
    const pass = graph.addComputePass(name, {
      accesses: bindings.accesses(),
      encodeDirect(encoder, frame, resources) {
        const s = program(frame);
        encoder.setPipeline(s.pipeline);
        encoder.setBindGroup(0, bindings.bind(frame, resources, s));
        encoder.dispatchWorkgroups(
          Math.ceil(quarter.width / BLOOM_DOWNSAMPLE_TILE_SIZE),
          Math.ceil(quarter.height / BLOOM_DOWNSAMPLE_TILE_SIZE),
          1,
        );
      },
    });
    if (!pass.ok) return pass;
  }
  return ok(sources);
}

function hasOutputDepthLattice(
  topology: RenderPipelineTopology,
  visibleDepth: RenderPipelineTarget,
  temporal: boolean,
): boolean {
  if (temporal || visibleDepth.sampleCount !== 1) return false;
  const internal = renderInternalSize(topology);
  return (
    internal === 'surface' ||
    (internal.width === topology.surface.width && internal.height === topology.surface.height)
  );
}

/** Real output-domain coverage; TAA's dilated motion/depth is not display geometry. */
function addStandardPostProcessDepth(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  scene: RenderPipelineTarget,
  input: {
    readonly requested: boolean;
    readonly temporal: boolean;
    readonly visibleDepth: RenderPipelineTarget;
    readonly gpuDriven?: RenderPipelineGpuDrivenProjection | undefined;
    readonly waterInfoTargets?: WaterInfoGraphTargets | undefined;
    readonly waterFoamSimulation?: GraphTextureView | undefined;
  },
): Result<RenderPipelineTarget | undefined, RenderGraphError> {
  if (!input.requested || hasOutputDepthLattice(topology, input.visibleDepth, input.temporal))
    return ok(undefined);
  const { gpuDriven, waterInfoTargets, waterFoamSimulation } = input;
  const { graph } = context;
  const depth = createRenderPipelineTarget(graph, 'standard-post-process-depth', {
    format: 'depth32float-stencil8',
    size: 'surface',
    sampleCount: 1,
  });
  if (!depth.ok) return depth;
  const coverage = createRenderPipelineTarget(graph, 'standard-post-process-coverage', {
    format: 'rgba16float',
    size: 'surface',
    sampleCount: 1,
  });
  if (!coverage.ok) return coverage;
  const opaque = addTypedScenePass(graph, {
    name: 'standard-post-process-coverage',
    color: coverage.value,
    depth: depth.value,
    selector: COLOR_PASS_SELECTOR,
    recordMode: 'opaque',
    passKind: 'temporal',
    coverageOnly: true,
    rasterProjection: 'unjittered',
    ...(gpuDriven === undefined ? {} : { gpuDriven, gpuDrivenFilter: 'opaque' as const }),
    ...(waterInfoTargets === undefined ? {} : { waterInfoTargets }),
  });
  if (!opaque.ok) return opaque;
  if (topology.water !== true && topology.singleLayerMedium !== true) return ok(depth.value);
  return addPostProcessSurfaceCoverage(
    context,
    topology,
    scene,
    depth.value,
    coverage.value,
    waterInfoTargets,
    waterFoamSimulation,
  );
}

function addPostProcessSurfaceCoverage(
  context: RenderPipelineBuildContext<RenderPipelineFrame>,
  topology: RenderPipelineTopology,
  scene: RenderPipelineTarget,
  depth: RenderPipelineTarget,
  coverage: RenderPipelineTarget,
  waterInfoTargets: WaterInfoGraphTargets | undefined,
  waterFoamSimulation: GraphTextureView | undefined,
): Result<RenderPipelineTarget, RenderGraphError> {
  const { graph } = context;
  const rawDepth = addSingleLayerMediumRawDepthProducer({
    graph,
    label: 'standard-post-process-opaque-depth',
    sourceColor: scene,
    sourceDepth: depth,
    size: 'surface',
  });
  if (!rawDepth.ok) return rawDepth;
  const fluid = topology.water === true ? addWaterFluidGraph(context) : undefined;
  if (fluid !== undefined && !fluid.ok) return fluid;
  for (const recordMode of [
    ...(topology.singleLayerMedium === true ? ['single-layer-medium-nearest-layer' as const] : []),
    ...(topology.water === true ? ['water-velocity' as const] : []),
  ]) {
    const surface = addTypedScenePass(graph, {
      name: `standard-post-process-${recordMode}`,
      color: coverage,
      depth,
      selector: FORWARD_PASS_SELECTOR,
      recordMode,
      passKind: 'forward',
      ...(recordMode === 'water-velocity'
        ? {
            coverageOnly: true,
            surfaceFoamSimulation: waterFoamSimulation,
            ...(fluid?.ok === true ? { surfaceFluidSimulation: fluid.value } : {}),
          }
        : {}),
      rasterProjection: 'unjittered',
      transmissionBackdrop: scene.view,
      surfacePair: {
        opaqueColor: scene.view,
        rawDepth: { status: 'available', view: rawDepth.value.view },
      },
      ...(waterInfoTargets === undefined ? {} : { waterInfoTargets }),
      colorLoadOp: 'load',
      depthLoadOp: 'load',
    });
    if (!surface.ok) return surface;
  }
  return ok(depth);
}
