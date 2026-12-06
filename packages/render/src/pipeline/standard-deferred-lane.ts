import {
  type GraphAccess,
  type GraphBuffer,
  type GraphTextureDescriptor,
  type GraphTextureView,
  type RenderGraphBuilder,
  RenderGraphError,
} from '@forgeax/engine-render-graph';
import type { RhiCaps } from '@forgeax/engine-rhi';
import { err, ok, type Result } from '@forgeax/engine-types';
import { isMultisampleAntialias, isTemporalAntialias } from '../components/camera';
import { addProjectedDecalPasses } from '../decals/graph';
import { addDepthPyramidPasses, type DepthPyramidProjection } from '../depth-pyramid/graph';
import { addStandardAtmosphere } from '../environment/background';
import type { GraphEnvironment } from '../environment/ibl';
import { GPU_TEXTURE_USAGE_COPY_SRC } from '../gpu-texture-usage';
import { addDeferredHwrtShadowPass } from '../raytracing/hwrt-shadow';
import { addRayReceiverNormalProjection } from '../raytracing/ray-graph-shared';
import { currentGpuRaster } from '../record/current-gpu-raster';
import { currentOutputDither, type DisplayPorts } from '../record/display-ports';
import type { RenderFrameState } from '../record/frame-snapshot';
import { addCurrentReflectionProbeFilters } from '../record/reflection-probe-pmrem';
import { SceneColorDraws } from '../record/scene-color-draws';
import type {
  RenderPipeline,
  RenderPipelineBuildError,
  RenderPipelineFrame,
  RenderPipelineGpuDrivenProjection,
  RenderPipelineTopology,
} from '../render-pipeline';
import {
  createRenderPipelineTarget,
  importRenderPipelineSurface,
  type RenderPipelineTarget,
} from '../render-pipeline';
import type { ShadowDepthLayers } from '../shadow-depth-layers';
import { ssaoUsesLighting } from '../ssao-config';
import { resolveEffectiveSsrQuality } from '../ssr/admission';
import { addSsrCompositionPass } from '../ssr/compose';
import { addSsrSpatialPasses, type SsrSpatialGraphProjection } from '../ssr/graph';
import { addSsrHitColor } from '../ssr/hit-color';
import {
  COMPACT_DEFERRED_ATTACHMENT_BYTES,
  COMPACT_DEFERRED_COLOR_FORMATS,
  CUSTOM_DATA_ATTACHMENT_BYTES,
  CUSTOM_DATA_DEFERRED_COLOR_FORMATS,
  DEFERRED_ATTACHMENT_BYTES,
  DEFERRED_COLOR_FORMATS,
  STANDARD_VISIBLE_SURFACE_FORMAT,
} from '../standard-attachments';
import { addSubsurfaceDiffusion } from '../subsurface/graph';
import { DEFERRED_PASS_SELECTOR, FORWARD_PASS_SELECTOR } from '../systems/pass-selector';
import {
  addDefaultDepthPrepass,
  addDefaultDepthVelocity,
  addDefaultVelocityTemporalProjection,
  createDefaultVelocityTarget,
} from '../temporal/default-gbuffer-velocity';
import {
  SCENE_DATA_STANDARD_GBUFFER_NORMAL_V2_SCHEMA,
  SCENE_DATA_STANDARD_SURFACE_DEPTH_V1_SCHEMA,
} from '../temporal/scene-data';
import {
  addStandardSceneDataPass,
  aggregateTemporalDemand,
  bindStandardSceneDataTarget,
  createStandardSceneDataTarget,
  requireStandardTemporalLane,
  type StandardSceneDataTargets,
} from '../temporal/standard-scene-data';
import { addTsrOpaqueGuide } from '../tsr/opaque';
import {
  addObservationCapturePass,
  addTypedScenePass,
  addTypedSkyboxPass,
  type TemporalSecondaryReactivity,
} from '../typed-render-graph-primitives';
import {
  addPlanarReflectionPass,
  addTypedShadowPasses,
  currentShadowViews,
  type TypedShadowTargets,
} from '../typed-shadow-passes';
import type { ViewportOutputTopologyBucket } from '../viewport-output-contract';
import { addWaterSlwPasses } from '../water/slw-graph';
import { addOpaqueFogPasses } from './analytic-fog-pass';
import { addGpuLateOcclusion, sceneViewImport } from './gpu-occlusion';
import { renderInternalCopySize, renderInternalSize } from './render-extent';
import {
  declareSingleLayerMediumTargets,
  type SingleLayerMediumNearestTargets,
} from './single-layer-medium-passes';
import {
  addStandardSceneObservations,
  addStandardShadows,
  addStandardTargetCoverage,
  addStandardTranslucency,
  addStandardVolumetricFog,
  contributeStandardAfterDepthFeatures,
  contributeStandardEnvironmentFeatures,
  contributeStandardWaterInfoFeatures,
  prepareStandardWaterView,
  type StandardPipelineBuildContext,
  viewWaterInfoTargets,
  type WaterInfoGraphTargets,
} from './standard-build-context';
import {
  contributeStandardCloudComposite,
  declareOrderedCloudPhase,
  declareStandardCloudPhase,
  type StandardCloudPhase,
} from './standard-cloud-stage';
import { addStandardDeferredLighting } from './standard-deferred-lighting';
import {
  type StandardForwardReceiverInputs,
  standardForwardReceiverFeatureAccesses,
  standardForwardReceiverInputs,
} from './standard-forward-receiver';
import {
  addStandardClusters,
  type StandardClusterGraphBuffers,
  standardClusterReadAccesses,
} from './standard-lighting/graph';
import type { StandardTopologyInputValue } from './standard-lighting/topology';
import {
  addStandardDebugOutputPost,
  addStandardPost,
  contributeStandardSceneFeatures,
  type OrderedStandardPostInputs,
} from './standard-post';
import { standardTopology } from './standard-profile';
import { addStandardScreenGtao } from './standard-screen-gtao';
import { addStandardScreenSsao } from './standard-screen-ssao';
import { addCurrentStandardTranslucency } from './standard-transparency';
import { type ReadViewHzb, standardAoHzbLevels, viewHzb } from './standard-view-hzb';

type Graph = RenderGraphBuilder<RenderPipelineFrame>;
type InternalSize = GraphTextureDescriptor['size'];
type CopySize = { readonly width: number; readonly height: number };

const target = createRenderPipelineTarget;

/** Does the device hold every Deferred attachment this profile declares? */
const COMPACT_RECEIVER_TARGETS = {
  channels: { label: 'deferred-lighting-channels', format: 'r32uint', bytes: 4 },
  context: { label: 'deferred-surface-context', format: 'rg32uint', bytes: 8 },
  geometry: { label: 'deferred-receiver-geometry', format: 'rgba32uint', bytes: 16 },
} as const;

function compactReceiverTarget(topology: RenderPipelineTopology) {
  if (topology.compactGbuffer === undefined) return undefined;
  // The identity writer is at location 6, after the optional receiver target.
  const receiver =
    topology.compactReceiver ??
    (topology.standardProfile?.visibleSurface === true ? 'channels' : undefined);
  return receiver === undefined ? undefined : COMPACT_RECEIVER_TARGETS[receiver];
}

/** Subsurface profiles, colored Subsurface and the Two-Sided Foliage tint use the custom-data word. */
function fullCustomData(topology: RenderPipelineTopology): boolean {
  return topology.extendedLightingContext === true || topology.subsurface !== undefined;
}

function invalidDeferredDescriptor(
  resourceLabel: string,
  field: string,
  expected: string,
  actual: string,
  expectedMsg: string,
  hint: string,
): RenderGraphError {
  return new RenderGraphError({
    code: 'resource-descriptor-invalid',
    expected: expectedMsg,
    hint,
    detail: { resourceLabel, field, expected, actual },
  });
}

/** Colored Subsurface and the Two-Sided Foliage tint both need the custom-data word. */
export function extendedLightingContextTopology(
  clearOnly: boolean,
  renderPath: NonNullable<RenderPipelineTopology['standardProfile']>['renderPath'] | undefined,
  compact: RenderPipelineTopology['compactGbuffer'],
  coloredSubsurface: boolean | undefined,
  diffuseTransmission: boolean,
): Pick<RenderPipelineTopology, 'extendedLightingContext'> {
  if (clearOnly || renderPath !== 'deferred' || compact !== undefined) return {};
  return coloredSubsurface || diffuseTransmission ? { extendedLightingContext: true } : {};
}

function deferredLaneCapabilityError(
  topology: RenderPipelineTopology,
  visibleSurfaceEnabled: boolean,
): RenderGraphError | undefined {
  const lane = topology.lane;
  const compact = topology.compactGbuffer !== undefined;
  const receiverBytes = compactReceiverTarget(topology)?.bytes ?? 0;
  const attachmentBytes = compact
    ? COMPACT_DEFERRED_ATTACHMENT_BYTES
    : fullCustomData(topology)
      ? CUSTOM_DATA_ATTACHMENT_BYTES
      : DEFERRED_ATTACHMENT_BYTES;
  const attachmentCount =
    (compact ? COMPACT_DEFERRED_COLOR_FORMATS : DEFERRED_COLOR_FORMATS).length +
    Number(receiverBytes > 0);
  const requiredSurfaceBytes =
    (visibleSurfaceEnabled ? attachmentBytes.visibleSurface : attachmentBytes.surface) +
    receiverBytes;
  if (
    visibleSurfaceEnabled &&
    (lane.primitiveIndex !== true ||
      lane.maxColorAttachments < attachmentCount + 1 ||
      (lane.maxColorAttachmentBytesPerSample ?? 0) < requiredSurfaceBytes ||
      isMultisampleAntialias(topology.camera.antialias))
  ) {
    return invalidDeferredDescriptor(
      'visible-surface',
      'capabilities',
      `primitive-index / ${attachmentCount + 1} targets / ${requiredSurfaceBytes} bytes / single sample`,
      JSON.stringify(lane),
      `visible surfaces require primitive-index, ${attachmentCount + 1} targets, ${requiredSurfaceBytes} attachment bytes and single sampling`,
      'request these device features/limits before enabling visibleSurface',
    );
  }
  if (!lane.storageBuffer || lane.maxColorAttachments < attachmentCount) {
    return invalidDeferredDescriptor(
      'forgeax::standard',
      'renderPath',
      `storage buffers and ${attachmentCount} MRTs`,
      `storageBuffer=${lane.storageBuffer}, maxColorAttachments=${lane.maxColorAttachments}`,
      `Standard deferred requires storage buffers and ${attachmentCount} color attachments`,
      'select a device with deferred capabilities or explicitly select the Forward profile',
    );
  }
  if ((lane.maxColorAttachmentBytesPerSample ?? 32) < requiredSurfaceBytes) {
    return invalidDeferredDescriptor(
      'subsurface-profile',
      'capabilities',
      `${requiredSurfaceBytes} bytes/sample`,
      String(lane.maxColorAttachmentBytesPerSample),
      'Deferred attachments fit the device byte limit',
      `request at least ${requiredSurfaceBytes} bytes/sample for this Deferred profile`,
    );
  }
  return undefined;
}

/** The G-buffer attachments and scene color every Deferred stage reads or writes. */
interface DeferredSceneTargets {
  readonly depth: RenderPipelineTarget;
  /** Depth-only view of `depth`. */
  readonly depthSample: GraphTextureView;
  readonly normalRoughness: RenderPipelineTarget;
  readonly albedoMetallic: RenderPipelineTarget;
  readonly dielectricSpecular: RenderPipelineTarget;
  readonly lightingContext: RenderPipelineTarget;
  readonly receiverGeometry: RenderPipelineTarget | undefined;
  readonly compactGbuffer: RenderPipelineTopology['compactGbuffer'];
  readonly visibleSurface: RenderPipelineTarget | undefined;
  readonly scene: RenderPipelineTarget;
  readonly medium: SingleLayerMediumNearestTargets | undefined;
  /** Linear-HDR fallback radiance and its specular response, when any reflection consumer exists. */
  readonly reflection: DeferredReflectionTargets;
}

interface DeferredReflectionTargets {
  readonly composeReflection?: true;
  readonly fallback: RenderPipelineTarget | undefined;
  readonly response: RenderPipelineTarget | undefined;
}

function declareDeferredSceneTargets(
  graph: Graph,
  topology: RenderPipelineTopology,
  size: InternalSize,
  visibleSurfaceEnabled: boolean,
  currentMaterialDepth?: boolean,
): Result<DeferredSceneTargets, RenderGraphError> {
  const compactGbuffer = topology.compactGbuffer;
  const formats =
    compactGbuffer !== undefined
      ? COMPACT_DEFERRED_COLOR_FORMATS
      : fullCustomData(topology)
        ? CUSTOM_DATA_DEFERRED_COLOR_FORMATS
        : DEFERRED_COLOR_FORMATS;
  const depth = target(graph, 'hdrp-depth', { format: 'depth32float-stencil8', size });
  if (!depth.ok) return depth;
  const depthSample = graph.view(depth.value.texture, {
    label: 'ssr-scene-depth',
    dimension: '2d',
    aspect: 'depth-only',
  });
  if (!depthSample.ok) return depthSample;
  const compact = compactGbuffer !== undefined;
  const normalRoughness = target(graph, compact ? 'gbuffer-a' : 'gbuffer-normal-roughness', {
    format: formats[1],
    size,
    usage: GPU_TEXTURE_USAGE_COPY_SRC,
  });
  if (!normalRoughness.ok) return normalRoughness;
  const albedoMetallic = target(graph, compact ? 'gbuffer-c' : 'gbuffer-albedo-metallic', {
    format: DEFERRED_COLOR_FORMATS[3],
    size,
  });
  if (!albedoMetallic.ok) return albedoMetallic;
  const dielectricSpecular = target(graph, compact ? 'gbuffer-b' : 'gbuffer-dielectric-specular', {
    format: DEFERRED_COLOR_FORMATS[2],
    size,
  });
  if (!dielectricSpecular.ok) return dielectricSpecular;
  const lightingContext = target(graph, compact ? 'gbuffer-d' : 'gbuffer-lighting-context', {
    format: formats[4],
    size,
  });
  if (!lightingContext.ok) return lightingContext;
  const compactReceiver = compactReceiverTarget(topology);
  const receiverGeometry =
    compactGbuffer === undefined
      ? target(graph, 'gbuffer-receiver-geometry', { format: DEFERRED_COLOR_FORMATS[5], size })
      : compactReceiver === undefined
        ? ok(undefined)
        : target(graph, compactReceiver.label, { format: compactReceiver.format, size });
  if (!receiverGeometry.ok) return receiverGeometry;
  const visibleSurface = visibleSurfaceEnabled
    ? target(graph, 'visible-surface', { format: STANDARD_VISIBLE_SURFACE_FORMAT, size })
    : ok(undefined);
  if (!visibleSurface.ok) return visibleSurface;
  const scene = target(graph, 'hdrp-scene-color', { format: formats[0], size });
  if (!scene.ok) return scene;
  const medium =
    topology.singleLayerMedium === true
      ? declareSingleLayerMediumTargets(graph, size, 1)
      : ok(undefined);
  if (!medium.ok) return medium;
  const reflection = declareReflectionTargets(graph, topology, size);
  if (!reflection.ok) return reflection;
  return ok({
    depth: currentMaterialDepth
      ? { ...depth.value, currentMaterialDepthExtent: renderInternalCopySize(topology) }
      : depth.value,
    depthSample: depthSample.value,
    normalRoughness: normalRoughness.value,
    albedoMetallic: albedoMetallic.value,
    dielectricSpecular: dielectricSpecular.value,
    lightingContext: lightingContext.value,
    receiverGeometry: receiverGeometry.value,
    compactGbuffer,
    visibleSurface: visibleSurface.value,
    scene: scene.value,
    medium: medium.value,
    reflection: reflection.value,
  });
}

function declareReflectionTargets(
  graph: Graph,
  topology: RenderPipelineTopology,
  size: InternalSize,
): Result<DeferredReflectionTargets, RenderGraphError> {
  const diffuseGi = topology.standardProfile?.diffuseGi;
  const required =
    topology.reflectionFallback?.enabled === true ||
    topology.ssr?.status === 'admitted' ||
    diffuseGi?.gather === 'screen-probe' ||
    (diffuseGi?.gather !== 'baked' && diffuseGi?.reflections !== undefined);
  if (!required) return ok({ fallback: undefined, response: undefined });
  const fallback = target(graph, 'reflection-fallback-linear-hdr', {
    format: 'rgba16float',
    size,
    domain: 'linear-hdr',
  });
  if (!fallback.ok) return fallback;
  const response = target(graph, 'deferred-specular-response', { format: 'rgba16float', size });
  if (!response.ok) return response;
  return ok({
    fallback: fallback.value,
    response: response.value,
    ...(topology.ssr?.status === 'admitted' ? { composeReflection: true as const } : {}),
  });
}

interface DeferredTemporal {
  readonly targets: StandardSceneDataTargets | undefined;
  readonly inGBuffer: boolean;
  readonly velocity?: RenderPipelineTarget;
}

/**
 * Admit the Standard temporal-v1 producer. `inGBuffer` reports whether the
 * G-buffer fragments can publish it beside the material facts; devices that
 * cannot hold this MRT shape keep the standalone producer.
 */
function admitDeferredTemporal(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  visibleSurfaceEnabled: boolean,
): Result<DeferredTemporal, RenderPipelineBuildError> {
  const lane = topology.lane;
  const demand = aggregateTemporalDemand({
    taa: isTemporalAntialias(topology.camera.antialias),
    motionBlur: topology.temporal?.motionBlur === true,
    ssr: topology.ssr?.status === 'admitted',
    visibleSurface: visibleSurfaceEnabled,
    diffuseGi: topology.standardProfile?.diffuseGi !== undefined,
    gtao:
      ssaoUsesLighting(topology.config?.ambientOcclusion) &&
      topology.config?.ambientOcclusion?.method === 'gtao' &&
      topology.config.ambientOcclusion.gtao?.temporalFilter !== false,
  });
  const admission = requireStandardTemporalLane({
    demand,
    compute: lane.compute,
    storageBuffer: lane.storageBuffer,
    rgba16floatRenderable: context.capabilities?.rgba16floatRenderable ?? false,
  });
  if (!admission.ok) return admission;
  if (demand.targetCount !== 1) return ok({ targets: undefined, inGBuffer: false });
  if (topology.compactGbuffer !== undefined) {
    const velocity = createDefaultVelocityTarget(
      context.graph,
      renderInternalSize(topology),
      topology.standardProfile?.diffuseGi?.gather === 'screen-probe' &&
        topology.standardProfile.diffuseGi.probes.integration === 'screen-space',
    );
    return velocity.ok
      ? ok({ targets: undefined, inGBuffer: false, velocity: velocity.value })
      : velocity;
  }
  const temporal = createStandardSceneDataTarget(context.graph, topology.extent);
  if (!temporal.ok) return temporal;
  const attachmentBytes = fullCustomData(topology)
    ? CUSTOM_DATA_ATTACHMENT_BYTES
    : DEFERRED_ATTACHMENT_BYTES;
  const attachmentCount = DEFERRED_COLOR_FORMATS.length;
  const inGBuffer =
    lane.maxColorAttachments >= attachmentCount + 1 + Number(visibleSurfaceEnabled) &&
    (lane.maxColorAttachmentBytesPerSample ?? 0) >=
      (visibleSurfaceEnabled ? attachmentBytes.visibleSurfaceTemporal : attachmentBytes.temporal);
  return ok({ targets: temporal.value, inGBuffer });
}

function declareDeferredClouds(
  context: StandardPipelineBuildContext,
  scene: RenderPipelineTarget,
  depth: RenderPipelineTarget,
  size: InternalSize,
) {
  const clouds = declareStandardCloudPhase(
    context,
    scene,
    depth,
    { size, domain: 'linear-hdr' },
    true,
  );
  if (!clouds.ok) return clouds;
  const waterInfo = contributeStandardWaterInfoFeatures(context, clouds.value.featureTargets);
  return waterInfo.ok ? clouds : waterInfo;
}

// Background must precede geometry now that geometry initializes SceneColor.
function addDeferredBackground(
  graph: Graph,
  topology: RenderPipelineTopology,
  scene: RenderPipelineTarget,
  directional: GraphTextureView | undefined,
  cloudShadow: RenderPipelineTarget | undefined,
): Result<GraphEnvironment | undefined, RenderGraphError> {
  if (topology.atmosphere === true)
    return addStandardAtmosphere(graph, topology, scene, { directional, cloud: cloudShadow?.view });
  const skybox = addTypedSkyboxPass(graph, scene);
  if (!skybox.ok) return skybox;
  return ok(undefined);
}

function gbufferColorTargets(
  targets: DeferredSceneTargets,
  temporal: StandardSceneDataTargets | undefined,
  temporalInGBuffer: boolean,
): RenderPipelineTarget[] {
  return [
    targets.scene,
    targets.normalRoughness,
    targets.dielectricSpecular,
    targets.albedoMetallic,
    targets.lightingContext,
    ...(targets.receiverGeometry === undefined ? [] : [targets.receiverGeometry]),
    ...(targets.visibleSurface === undefined ? [] : [targets.visibleSurface]),
    ...(temporalInGBuffer && temporal !== undefined ? [temporal.temporal] : []),
  ];
}

function addGBufferPass(
  graph: Graph,
  targets: DeferredSceneTargets,
  temporal: StandardSceneDataTargets | undefined,
  temporalInGBuffer: boolean,
  gpuDriven: RenderPipelineGpuDrivenProjection | undefined,
  waterInfoTargets: WaterInfoGraphTargets,
  waterInputs: readonly GraphAccess[] = [],
  phase: 'prepass' | 'early' | 'late' = 'early',
  materialSceneDepth?: boolean,
  primed = false,
  clearSceneColor = false,
): Result<void, RenderGraphError> {
  const colorTargets = gbufferColorTargets(targets, temporal, temporalInGBuffer);
  const late = phase === 'late';
  const prepass = phase === 'prepass';
  return addTypedScenePass(graph, {
    materialSceneDepth,
    name: prepass ? 'main-depth-deferred' : late ? 'g-buffer-late' : 'g-buffer',
    color: targets.scene,
    colorTargets,
    colorLoadOp: late
      ? colorTargets.map(() => 'load')
      : colorTargets.map((_, i) => (i === 0 ? (clearSceneColor ? 'clear' : 'load') : 'clear')),
    ...(late
      ? {
          depthLoadOp: 'load' as const,
          extraAccesses: waterInputs,
          opaqueDepthPrimed: primed || waterInputs.length !== 0,
          gpuDrivenPhase: 'late' as const,
        }
      : {
          colorClearValues: colorTargets.map((_, i) =>
            temporalInGBuffer && i === colorTargets.length - 1 ? [0, 0, -1, 1] : [0, 0, 0, 0],
          ),
          clearColor: [0, 0, 0, 0] as const,
          ...(primed || (!prepass && waterInputs.length !== 0)
            ? { depthLoadOp: 'load' as const, opaqueDepthPrimed: true, extraAccesses: waterInputs }
            : {}),
        }),
    gpuDrivenFilter: 'deferred-opaque',
    ...(gpuDriven === undefined || prepass ? {} : { gpuDriven }),
    ...(waterInfoTargets.size === 0 ? {} : { waterInfoTargets }),
    depth: targets.depth,
    selector: DEFERRED_PASS_SELECTOR,
    recordMode: prepass ? 'opaque-depth' : 'opaque',
    passKind: 'deferred',
    ...(targets.compactGbuffer === undefined ? {} : { fragmentEntryPoint: 'fs_gbuffer_compact' }),
  });
}

/** Decals write the G-buffer; visible-surface capture and probe placement read it. */
function addSurfaceStage(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  size: InternalSize,
) {
  const graph = context.graph;
  if (targets.visibleSurface !== undefined) {
    const capture = addObservationCapturePass(graph, targets.visibleSurface, 'visible-surface');
    if (!capture.ok) return capture;
  }
  const decals = addProjectedDecalPasses(graph, topology.projectedDecals ?? [], {
    depth: targets.depthSample,
    normal: targets.normalRoughness,
    albedo: targets.albedoMetallic,
    f0: targets.dielectricSpecular,
    ...(targets.compactGbuffer === undefined ? {} : { compactGbuffer: true }),
    size,
  });
  if (!decals.ok) return decals;
  const hasRayConsumers =
    context.contributeDiffuseGi !== undefined ||
    (context.contributeProbePlacement !== undefined && targets.visibleSurface !== undefined);
  const rayNormal =
    targets.compactGbuffer === undefined || !hasRayConsumers
      ? ok(decals.value.normal)
      : addRayReceiverNormalProjection(graph, decals.value.normal.view, decals.value.f0.view, size);
  if (!rayNormal.ok) return rayNormal;
  if (context.contributeProbePlacement !== undefined && targets.visibleSurface !== undefined) {
    const placed = context.contributeProbePlacement({
      depth: targets.depthSample,
      normal: rayNormal.value,
      identity: targets.visibleSurface,
    });
    if (!placed.ok) return placed;
  }
  return ok({ ...decals.value, rayNormal: rayNormal.value });
}

function addDeferredScreenAo(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  copySize: CopySize,
  normal: RenderPipelineTarget,
  depth: RenderPipelineTarget,
  velocity: RenderPipelineTarget | undefined,
  hzb?: ReadViewHzb,
): Result<RenderPipelineTarget | undefined, RenderGraphError> {
  const config = topology.config?.ambientOcclusion;
  if (!ssaoUsesLighting(config)) return ok(undefined);
  const normalLayout = topology.compactGbuffer ?? 'standard-gbuffer/2';
  return config?.method === 'gtao'
    ? addStandardScreenGtao(context, topology, {
        depth,
        size: copySize,
        normal,
        normalLayout,
        velocity,
        hzb,
      })
    : addStandardScreenSsao(context, topology, {
        depth,
        size: copySize,
        normal,
        normalLayout,
        hzb,
      });
}

interface DeferredSurfaceGBuffer {
  readonly normal: RenderPipelineTarget;
  readonly albedo: RenderPipelineTarget;
  readonly f0: RenderPipelineTarget;
}

/** Opaque light sources the Deferred lighting pass and the later forward receivers sample. */
interface DeferredLightSources {
  readonly shadows: TypedShadowTargets;
  readonly cloudShadow: RenderPipelineTarget | undefined;
  readonly ssao: RenderPipelineTarget | undefined;
  readonly environment: GraphEnvironment | undefined;
  readonly clusters: StandardClusterGraphBuffers | null;
}

function admitsDeferredPcfLighting(
  topology: RenderPipelineTopology,
  sources: DeferredLightSources,
) {
  return (
    topology.deferredPcfLighting === true &&
    (sources.environment?.atmosphere === undefined ||
      topology.perPixelAtmosphereTransmittance === false) &&
    sources.cloudShadow === undefined
  );
}

function addDeferredLightingStage(
  graph: Graph,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  surfaces: DeferredSurfaceGBuffer,
  sources: DeferredLightSources,
  size: InternalSize,
  copySize: CopySize,
  diffuseGiBaseline: GraphBuffer | undefined,
): Result<RenderPipelineTarget | undefined, RenderGraphError> {
  const subsurfaceDiffuse =
    topology.subsurface === undefined
      ? ok(undefined)
      : target(graph, 'subsurface-diffuse', { format: 'rgba16float', size });
  if (!subsurfaceDiffuse.ok) return subsurfaceDiffuse;
  const { shadows, cloudShadow, ssao, environment, clusters } = sources;
  const reflection = targets.reflection;
  const lightingPass = addStandardDeferredLighting(graph, {
    color: targets.scene,
    pcfLighting: admitsDeferredPcfLighting(topology, sources),
    localProbes: topology.reflectionFallback?.localProbes === true,
    ...(reflection.composeReflection === true ? { composeReflection: true } : {}),
    perPixelAtmosphereTransmittance: topology.perPixelAtmosphereTransmittance,
    lightProbes: topology.deferredLightProbes === true,
    capsuleShadows: topology.deferredCapsuleShadows === true,
    ...(subsurfaceDiffuse.value === undefined ? {} : { diffuse: subsurfaceDiffuse.value }),
    ...(diffuseGiBaseline === undefined ? {} : { diffuseGiBaseline }),
    gbuffer: [surfaces.normal, surfaces.albedo, surfaces.f0, targets.lightingContext],
    ...(targets.receiverGeometry === undefined
      ? {}
      : { receiverGeometry: targets.receiverGeometry }),
    ...(targets.compactGbuffer === undefined ? {} : { compactGbuffer: targets.compactGbuffer }),
    projectedDirectionalPcf:
      topology.standardProfile?.deferredDirectionalShadowReceiver === 'projected' ||
      (targets.compactGbuffer !== undefined && topology.compactReceiver !== 'geometry'),
    depth: targets.depthSample,
    ...(reflection.fallback === undefined ? {} : { reflectionFallback: reflection.fallback }),
    ...(reflection.response === undefined ? {} : { response: reflection.response }),
    ...(ssao === undefined ? {} : { ssao }),
    ...(environment === undefined ? {} : { environment }),
    ...(shadows.directional === undefined ? {} : { directionalShadow: shadows.directional }),
    spotShadow: shadows.spot,
    ...(cloudShadow === undefined ? {} : { cloudShadow }),
    ...(shadows.point === undefined ? {} : { pointShadow: shadows.point }),
    cluster: clusters,
    extraAccesses: clusters === null ? [] : standardClusterReadAccesses(clusters),
    size: copySize,
  });
  return lightingPass.ok ? subsurfaceDiffuse : lightingPass;
}

function addDeferredSubsurfaceStage(
  graph: Graph,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  normal: RenderPipelineTarget,
  material: RenderPipelineTarget,
  albedo: RenderPipelineTarget,
  diffuse: RenderPipelineTarget | undefined,
  size: CopySize,
) {
  const quality = topology.subsurface?.quality;
  if (quality === undefined || diffuse === undefined) return ok(undefined);
  return addSubsurfaceDiffusion(graph, {
    scene: targets.scene,
    diffuse,
    profiles: targets.lightingContext.view,
    normal: normal.view,
    material: material.view,
    depth: targets.depthSample,
    size,
    albedo: albedo.view,
    quality,
    ...(targets.compactGbuffer === undefined ? {} : { compact: true }),
  });
}

function deferredDiffuseGiBaseline(
  context: StandardPipelineBuildContext,
  temporal: DeferredTemporal,
  size: { readonly width: number; readonly height: number },
) {
  if (
    context.contributeDiffuseGi === undefined ||
    (temporal.targets === undefined && temporal.velocity === undefined)
  )
    return ok(undefined);
  return context.graph.createBuffer('diffuse-gi-baseline', {
    size: size.width * size.height * 3 * Uint32Array.BYTES_PER_ELEMENT,
  });
}

/** Water can overlay the packed target only when no consumer needs the float SceneData projection. */
function deferredWaterVelocity(topology: RenderPipelineTopology, temporal: DeferredTemporal) {
  return topology.water === true &&
    temporal.targets === undefined &&
    temporal.velocity?.format === 'r32uint'
    ? temporal.velocity
    : undefined;
}

function needsDeferredTemporalProjection(
  topology: RenderPipelineTopology,
  velocity: DeferredTemporal['velocity'],
  diffuseGiBaseline: GraphBuffer | undefined,
): boolean {
  return (
    velocity !== undefined &&
    (topology.ssr?.status === 'admitted' ||
      topology.singleLayerMedium === true ||
      diffuseGiBaseline !== undefined)
  );
}

/** Publish reconstructed motion before GTAO and other consumers read it. */
function addDeferredSceneDataProducer(
  context: StandardPipelineBuildContext,
  targets: DeferredSceneTargets,
  temporal: DeferredTemporal,
  gpuDriven: RenderPipelineGpuDrivenProjection | undefined,
  waterInfoTargets: WaterInfoGraphTargets,
) {
  if (temporal.targets === undefined || temporal.velocity !== undefined) return ok(undefined);
  return addStandardSceneDataPass(
    context.graph,
    temporal.targets.temporal,
    targets.depth,
    gpuDriven,
    temporal.inGBuffer ? 'forward-only-opaque' : 'opaque',
    waterInfoTargets,
    context.getWaterMeshGraphAccesses?.(),
  );
}

function addSceneDataConsumers(
  context: StandardPipelineBuildContext,
  targets: DeferredSceneTargets,
  surfaces: DeferredSurfaceGBuffer & { readonly rayNormal: RenderPipelineTarget },
  temporal: DeferredTemporal,
  gpuDriven: RenderPipelineGpuDrivenProjection | undefined,
  depthViews: DeferredDepthViews,
  diffuseGiBaseline: GraphBuffer | undefined,
  subsurfaceDiffuse: RenderPipelineTarget | undefined,
): Result<void, RenderPipelineBuildError> {
  const waterInfoTargets = viewWaterInfoTargets(context);
  const reflection = targets.reflection;
  const temporalTargets = temporal.targets;
  if (
    context.contributeDiffuseGi !== undefined &&
    temporalTargets !== undefined &&
    diffuseGiBaseline !== undefined
  ) {
    const diffuse = context.contributeDiffuseGi({
      scene: targets.scene,
      diffuseGiBaseline,
      ...(subsurfaceDiffuse === undefined ? {} : { subsurfaceDiffuse }),
      depth: targets.depthSample,
      normal: surfaces.rayNormal,
      albedo: surfaces.albedo,
      ...(targets.compactGbuffer === undefined ? {} : { compactGbuffer: true }),
      f0: surfaces.f0,
      ...(targets.visibleSurface === undefined ? {} : { identity: targets.visibleSurface }),
      motion: temporalTargets.temporal,
      ...(temporal.velocity?.format === 'rg32uint' ? { motionWithDepth: temporal.velocity } : {}),
      sceneHzb: () => {
        const hzb = depthViews.hzb();
        return hzb.ok ? ok(hzb.value.pyramid) : hzb;
      },
      closestHzb: () => {
        const pyramid = depthViews.closestHzb();
        return pyramid.ok ? ok(pyramid.value.pyramid.pyramid) : pyramid;
      },
      ...(context.standardOutput?.autoExposure?.state === undefined
        ? {}
        : { autoExposureState: context.standardOutput.autoExposure.state }),
      ...(reflection.fallback === undefined || reflection.response === undefined
        ? {}
        : {
            reflection: {
              fallback: reflection.fallback,
              response: reflection.response,
              ...(reflection.composeReflection === true ? { composeReflection: true } : {}),
            },
          }),
    });
    if (!diffuse.ok) return diffuse;
  }
  return addStandardTargetCoverage(context, gpuDriven, waterInfoTargets);
}

/** Only consumers of the full Standard temporal descriptor expand packed velocity. */
function projectDeferredTemporal(
  graph: Graph,
  temporal: DeferredTemporal,
  depthSample: GraphTextureView,
  depthViews: DeferredDepthViews,
  size: CopySize,
  required: boolean,
): Result<DeferredTemporal, RenderGraphError> {
  const velocity = temporal.velocity;
  if (!required || velocity === undefined) return ok(temporal);
  const view = depthViews.sceneView();
  if (!view.ok) return view;
  const projected = addDefaultVelocityTemporalProjection(
    graph,
    velocity,
    { depth: depthSample, view: view.value },
    size,
  );
  return projected.ok ? ok({ ...temporal, targets: { temporal: projected.value } }) : projected;
}

/** Screen-space reflections; returns the secondary reactivity TAA consumes, if produced. */
function addDeferredSsr(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  normal: RenderPipelineTarget,
  temporal: DeferredTemporal,
  copySize: CopySize,
  depthViews: DeferredDepthViews,
): Result<TemporalSecondaryReactivity | undefined, RenderGraphError> {
  const ssr = topology.ssr;
  if (ssr?.status !== 'admitted') return ok(undefined);
  const ssrView = depthViews.sceneView();
  if (!ssrView.ok) return ssrView;
  const depthPyramid = depthViews.hzb();
  if (!depthPyramid.ok) return depthPyramid;
  const fallback = targets.reflection.fallback;
  const currentTemporal = temporal.targets?.temporal.view;
  const hitColor = addSsrHitColor(context, targets.scene, copySize, 'ssr-scene-color');
  if (!hitColor.ok) return hitColor;
  const spatial = addSsrSpatialPasses(context.graph, {
    quality: resolveEffectiveSsrQuality(topology.standardProfile?.quality?.ssr, ssr.config),
    admission: ssr,
    execution: topology.lane.compute ? 'compute' : 'fragment',
    width: copySize.width,
    height: copySize.height,
    depth: targets.depthSample,
    normal: normal.view,
    gbufferV2: true,
    ...(targets.compactGbuffer === undefined
      ? {}
      : { compactMaterial: targets.dielectricSpecular.view }),
    scene: hitColor.value.view,
    ...(context.ssrSceneColorHistory === undefined
      ? {}
      : { sceneColorHistory: context.ssrSceneColorHistory.view }),
    ...(currentTemporal === undefined ? {} : { currentTemporal }),
    ...(fallback === undefined ? {} : { fallback: fallback.view }),
    ...(ssrView.value === undefined ? {} : { view: ssrView.value }),
    depthPyramid: depthPyramid.value,
  });
  if (!spatial.ok) return spatial;
  return composeDeferredSsr(
    context.graph,
    targets,
    normal,
    spatial.value,
    ssrView.value,
    topology.lane.compute ? 'compute' : 'fragment',
  );
}

/** Composite traced radiance over the reflection fallback once every input exists. */
function composeDeferredSsr(
  graph: Graph,
  targets: DeferredSceneTargets,
  normal: RenderPipelineTarget,
  spatial: SsrSpatialGraphProjection,
  view: GraphBuffer | undefined,
  execution: 'compute' | 'fragment',
): Result<TemporalSecondaryReactivity | undefined, RenderGraphError> {
  const { fallback, response } = targets.reflection;
  const resources = spatial.resources;
  if (
    resources === undefined ||
    fallback === undefined ||
    view === undefined ||
    response === undefined
  )
    return ok(undefined);
  const reactivity = spatial.reactivity;
  const surface = spatial.reactivitySurface;
  const composed = addSsrCompositionPass(graph, {
    execution,
    scene: targets.scene,
    composeEnvironment: targets.reflection.composeReflection === true,
    radiance: resources.trace.view,
    fallback: fallback.view,
    response: response.view,
    normal: normal.view,
    gbufferV2: true,
    ...(targets.compactGbuffer === undefined
      ? {}
      : { compactMaterial: targets.dielectricSpecular.view }),
    view,
  });
  if (!composed.ok) return composed;
  return ok(
    reactivity === undefined || surface === undefined
      ? undefined
      : { view: reactivity, ...surface },
  );
}

/** What every forward scene writer after Deferred lighting binds. */
interface DeferredForwardScene {
  readonly temporal?: RenderPipelineTarget;
  readonly color: RenderPipelineTarget;
  readonly depth: RenderPipelineTarget;
  readonly environment: GraphEnvironment | undefined;
  readonly receiver: StandardForwardReceiverInputs & {
    readonly waterInfoTargets?: WaterInfoGraphTargets;
  };
  readonly gpuDriven: RenderPipelineGpuDrivenProjection | undefined;
  readonly sceneDataTargets: readonly RenderPipelineTarget[];
  readonly depthPrimed?: boolean;
}

/** Materials without a GBuffer entry draw against the already-lit scene and depth. */
function addForwardOnlyOpaque(
  graph: Graph,
  forward: Pick<
    DeferredForwardScene,
    'color' | 'depth' | 'environment' | 'receiver' | 'gpuDriven' | 'depthPrimed'
  >,
  waterDepth: boolean,
  writer?: SceneColorDraws,
) {
  const { color, depth, environment, receiver, gpuDriven } = forward;
  // These surfaces are absent from the GBuffer; its AO describes the geometry
  // behind them. Keep their own Forward lighting independent of that AO.
  const { ssao, ...opaqueReceiver } = receiver;
  return addTypedScenePass(graph, {
    ...(writer === undefined ? {} : { writer }),
    environment,
    name: 'forward',
    opaqueDepthPrimed: forward.depthPrimed === true || waterDepth,
    color,
    depth,
    selector: FORWARD_PASS_SELECTOR,
    colorLoadOp: 'load',
    depthLoadOp: 'load',
    ...opaqueReceiver,
    sampled: receiver.sampled.filter((target) => target !== ssao),
    ...(gpuDriven === undefined ? {} : { gpuDriven }),
    passKind: 'forward',
    excludeSelector: DEFERRED_PASS_SELECTOR,
    // Keep the deferred opaque lane separate from Surface medium passes.
    recordMode: 'opaque' as const,
    gpuDrivenFilter: 'forward-only-opaque',
  });
}

/**
 * Forward-only opaque writers, then analytic fog over the opaque scene and the
 * cloud composite. Returns the scene target later translucent writers use.
 */
function addDeferredOpaqueForward(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  forward: DeferredForwardScene,
  clouds: StandardCloudPhase | undefined,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  const graph = context.graph;
  const { color, depth, environment } = forward;
  const pass = addForwardOnlyOpaque(
    graph,
    forward,
    (context.getWaterMeshGraphAccesses?.().length ?? 0) !== 0,
  );
  if (!pass.ok) return pass;
  // Atmosphere and analytic fog composite onto the opaque scene before
  // transmission copies and translucent draws. Every translucent writer then
  // fogs itself at its own depth, so blending composes depth-correctly.
  const fogged = addOpaqueFogPasses(graph, {
    topology,
    atmosphere: environment?.atmosphere,
    color,
    depth,
  });
  if (!fogged.ok) return fogged;
  return compositeDeferredClouds(context, topology, clouds, forward);
}

function compositeDeferredClouds(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  clouds: StandardCloudPhase | undefined,
  {
    color,
    depth,
    environment,
    receiver,
  }: Pick<DeferredForwardScene, 'color' | 'depth' | 'environment' | 'receiver'>,
): Result<RenderPipelineTarget, RenderPipelineBuildError> {
  if (clouds?.scene === undefined) return ok(color);
  const composite = contributeStandardCloudComposite(
    context,
    clouds.featureTargets,
    {
      input: color,
      depth,
      depthSize: renderInternalCopySize(topology),
      output: clouds.scene,
      cloudShadow: clouds.shadow,
    },
    receiver.extraAccesses,
    renderInternalSize(topology),
    environment?.atmosphere,
  );
  return composite.ok ? ok(clouds.scene) : composite;
}

function addDeferredMaterialTranslucency(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  forward: DeferredForwardScene,
  mediumTargets: SingleLayerMediumNearestTargets | undefined,
  targetCaptures: GraphTextureView | undefined,
  reflectionHzb: ReadViewHzb | undefined,
): Result<void, RenderGraphError> {
  return addStandardTranslucency(
    context,
    topology,
    {
      color: forward.color,
      depth: forward.depth,
      size: renderInternalSize(topology),
      transparency: topology.transparency,
      currentTransparency: context.currentTransparency,
      template: { environment: forward.environment, ...forward.receiver, passKind: 'forward' },
    },
    {
      nearestTargets: mediumTargets,
      temporal: forward.temporal,
      gpuDriven: forward.gpuDriven,
      targetCaptures,
      reflectionHzb,
    },
  );
}

/** UE partitions the existing translucency queue by view immersion, not by fragment. */
function addDeferredTranslucency(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  forward: DeferredForwardScene,
  mediumTargets: SingleLayerMediumNearestTargets | undefined,
  targetCaptures: GraphTextureView | undefined,
  water: {
    readonly temporal: StandardSceneDataTargets | undefined;
    readonly sceneVelocity: RenderPipelineTarget | undefined;
    readonly depthViews: DeferredDepthViews;
    readonly targets: DeferredSceneTargets;
  },
): Result<
  {
    readonly depth: RenderPipelineTarget;
    readonly sampledDepth: GraphTextureView;
    readonly foamSimulation?: GraphTextureView;
  },
  RenderPipelineBuildError
> {
  // The medium reflects through the opaque G-buffer pyramid the SSR trace already built.
  const translucent = (scene: DeferredForwardScene) =>
    addDeferredMaterialTranslucency(
      context,
      topology,
      scene,
      mediumTargets,
      targetCaptures,
      topology.ssr?.status === 'admitted' ? water.depthViews.hzb : undefined,
    );
  if (topology.water !== true) {
    const transparent = translucent(forward);
    return transparent.ok
      ? ok({ depth: forward.depth, sampledDepth: water.targets.depthSample })
      : transparent;
  }
  const view = water.depthViews.sceneView();
  if (!view.ok) return view;
  const underwater = topology.waterView?.kind === 'available' && topology.waterView.underwater;
  const size = renderInternalCopySize(topology);
  // Compact Deferred primes both opaque lanes before lighting. The later
  // Forward-only color draw reuses that depth, so Water can read the same HZB.
  const hzb =
    forward.depthPrimed && topology.ssr?.status === 'admitted'
      ? water.depthViews.hzb()
      : ok(undefined);
  if (!hzb.ok) return hzb;
  const slw = addWaterSlwPasses({
    graph: context.graph,
    topology,
    context,
    color: forward.color,
    depth: forward.depth,
    depthSampleView: water.targets.depthSample,
    gbuffer: {
      normal: water.targets.normalRoughness,
      material: water.targets.dielectricSpecular,
      compact: water.targets.compactGbuffer !== undefined,
    },
    ...(forward.environment === undefined
      ? {}
      : {
          environment: {
            skySh: forward.environment.skySh,
            prefilter: forward.environment.prefilter,
          },
        }),
    ...(hzb.value === undefined ? {} : { depthPyramid: hzb.value }),
    ...(water.targets.reflection.fallback === undefined
      ? {}
      : {
          opaqueSurface: {
            normal: water.targets.normalRoughness,
            fallback: water.targets.reflection.fallback,
            gbufferV2: true,
            ...(water.targets.compactGbuffer === undefined
              ? {}
              : {
                  compactMaterial: water.targets.dielectricSpecular.view,
                }),
          },
        }),
    ...(water.temporal === undefined ? {} : { opaqueTemporal: water.temporal.temporal }),
    ...(water.sceneVelocity === undefined ? {} : { sceneVelocity: water.sceneVelocity }),
    receiver: forward.receiver,
    view: view.value,
    foamSimulation: { kind: 'no-simulation' },
    width: size.width,
    height: size.height,
    ...(underwater ? { beforeSceneColorCopy: () => translucent(forward) } : {}),
  });
  if (!slw.ok) return slw;
  if (!underwater) {
    const transparent = translucent({ ...forward, depth: slw.value.depth });
    if (!transparent.ok) return transparent;
  }
  return ok({
    depth: slw.value.depth,
    sampledDepth: slw.value.sampledDepth,
    foamSimulation: slw.value.foamSimulation,
  });
}

function addDeferredSceneObservations(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  forward: DeferredForwardScene,
  sources: DeferredLightSources,
  reflectionFallback: RenderPipelineTarget | undefined,
): Result<void, RenderPipelineBuildError> {
  const { color, depth, environment, receiver } = forward;
  const volume = addStandardVolumetricFog(
    context.graph,
    topology,
    color,
    depth,
    sources.shadows,
    sources.clusters,
    sources.cloudShadow?.view,
    environment?.atmosphere,
  );
  if (!volume.ok) return volume;
  return addStandardSceneObservations(
    context,
    { color, colorResolve: undefined, depth },
    receiver,
    environment?.atmosphere,
    forward.sceneDataTargets,
    reflectionFallback,
  );
}

/** Shared opaque scene depth and the Near bound used by Lumen screen traversal. */
interface DeferredDepthViews {
  readonly nativeInputs: StandardPipelineBuildContext['nativeInputs'];
  readonly sceneView: () => Result<GraphBuffer, RenderGraphError>;
  readonly hzb: ReadViewHzb;
  readonly closestHzb: () => Result<DepthPyramidProjection, RenderGraphError>;
}

function deferredDepthViews(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  depthSample: GraphTextureView,
  copySize: CopySize,
): DeferredDepthViews {
  const { graph, nativeInputs } = context;
  const sceneView = sceneViewImport(graph);
  const hzb = viewHzb(
    context,
    topology,
    depthSample,
    copySize,
    topology.ssr?.status === 'admitted' ? undefined : standardAoHzbLevels(topology),
  );
  // Lumen and Deferred Water validate near opaque hits against this depth.
  let closestHzb: Result<DepthPyramidProjection, RenderGraphError> | undefined;
  return {
    nativeInputs,
    sceneView,
    hzb,
    closestHzb: () => {
      if (closestHzb !== undefined) return closestHzb;
      const view = sceneView();
      if (!view.ok) return view;
      closestHzb = addDepthPyramidPasses(graph, {
        label: 'hzb-closest',
        reduction: 'closest',
        nativeInputs,
        depth: depthSample,
        execution:
          topology.lane.compute && topology.lane.storageTexture !== false ? 'compute' : 'fragment',
        width: copySize.width,
        height: copySize.height,
        view: view.value,
      });
      return closestHzb;
    },
  };
}

function projectDeferredGpuDriven(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
) {
  const fallback = targets.reflection.fallback;
  return context.projectGpuDriven({
    format: targets.scene.format,
    sampleCount: targets.scene.sampleCount,
    lateOcclusion: topology.opaque.lateOcclusion,
    ...(fallback === undefined ? {} : { additionalColorFormats: [fallback.format] }),
  });
}

/** The compact lane records velocity first, then uses that opaque depth for Water selection. */
function addDeferredVelocityGBufferPasses(
  context: StandardPipelineBuildContext,
  targets: DeferredSceneTargets,
  velocityTarget: RenderPipelineTarget,
  gpuDriven: RenderPipelineGpuDrivenProjection | undefined,
  copySize: CopySize,
  sceneView: DeferredDepthViews['sceneView'],
  waterInfoTargets: WaterInfoGraphTargets,
  waterInputs: readonly GraphAccess[],
  materialSceneDepth: boolean | undefined,
  clearSceneColor = false,
): Result<{ readonly pyramid?: GraphTextureView } | undefined, RenderPipelineBuildError> {
  const graph = context.graph;
  const prepass = addDefaultDepthPrepass(graph, targets.depth);
  if (!prepass.ok) return prepass;
  const velocity = addDefaultDepthVelocity(graph, targets.depth, velocityTarget, gpuDriven);
  if (!velocity.ok) return velocity;
  const late = addGpuLateOcclusion(graph, {
    gpuDriven,
    depth: targets.depthSample,
    multisampled: false,
    width: copySize.width,
    height: copySize.height,
    view: sceneView,
  });
  if (!late.ok) return late;
  if (late.value !== undefined && gpuDriven !== undefined) {
    const velocityLate = addDefaultDepthVelocity(
      graph,
      targets.depth,
      velocityTarget,
      gpuDriven,
      'late',
    );
    if (!velocityLate.ok) return velocityLate;
  }
  if (waterInputs.length > 0) {
    const afterDepth = contributeStandardAfterDepthFeatures(context, targets.scene, targets.depth);
    if (!afterDepth.ok) return afterDepth;
  }
  const pass = (phase: 'early' | 'late', clear = false) =>
    addGBufferPass(
      graph,
      targets,
      undefined,
      false,
      gpuDriven,
      waterInfoTargets,
      waterInputs,
      phase,
      materialSceneDepth,
      true,
      clear,
    );
  const base = pass('early', clearSceneColor);
  if (!base.ok || late.value === undefined || gpuDriven === undefined) return base.ok ? late : base;
  const baseLate = pass('late');
  return baseLate.ok ? late : baseLate;
}

function addDeferredGBufferPasses(
  context: StandardPipelineBuildContext,
  targets: DeferredSceneTargets,
  temporal: DeferredTemporal,
  gpuDriven: RenderPipelineGpuDrivenProjection | undefined,
  copySize: CopySize,
  depthViews: Pick<DeferredDepthViews, 'nativeInputs' | 'sceneView'>,
  waterInfoTargets: WaterInfoGraphTargets,
  materialSceneDepth: boolean | undefined,
  clearSceneColor = false,
): Result<{ readonly pyramid?: GraphTextureView } | undefined, RenderPipelineBuildError> {
  const graph = context.graph;
  const waterInputs = context.getWaterMeshGraphAccesses?.() ?? [];
  if (temporal.velocity !== undefined)
    return addDeferredVelocityGBufferPasses(
      context,
      targets,
      temporal.velocity,
      gpuDriven,
      copySize,
      depthViews.sceneView,
      waterInfoTargets,
      waterInputs,
      materialSceneDepth,
      clearSceneColor,
    );
  const pass = (
    phase: 'prepass' | 'early' | 'late',
    gpu = gpuDriven,
    inputs: readonly GraphAccess[] = waterInputs,
    clear = false,
  ) =>
    addGBufferPass(
      graph,
      targets,
      temporal.targets,
      temporal.inGBuffer,
      gpu,
      waterInfoTargets,
      inputs,
      phase,
      materialSceneDepth,
      false,
      clear,
    );
  if (waterInputs.length > 0) {
    const deferredDepth = pass('prepass', undefined, []);
    if (!deferredDepth.ok) return deferredDepth;
    const forwardDepth = addTypedScenePass(graph, {
      materialSceneDepth,
      name: 'main-depth-forward',
      color: targets.scene,
      depth: targets.depth,
      selector: FORWARD_PASS_SELECTOR,
      excludeSelector: DEFERRED_PASS_SELECTOR,
      recordMode: 'opaque-depth',
      colorLoadOp: 'load',
      depthLoadOp: 'load',
      ...(waterInfoTargets.size === 0 ? {} : { waterInfoTargets }),
    });
    if (!forwardDepth.ok) return forwardDepth;
    const afterDepth = contributeStandardAfterDepthFeatures(context, targets.scene, targets.depth);
    if (!afterDepth.ok) return afterDepth;
  }
  const early = pass('early', gpuDriven, waterInputs, clearSceneColor);
  if (!early.ok) return early;
  const late = addGpuLateOcclusion(graph, {
    nativeInputs: depthViews.nativeInputs,
    gpuDriven,
    depth: targets.depthSample,
    multisampled: targets.depth.sampleCount > 1,
    width: copySize.width,
    height: copySize.height,
    view: depthViews.sceneView,
  });
  if (!late.ok || late.value === undefined || gpuDriven === undefined) return late;
  const latePass = pass('late');
  return latePass.ok ? late : latePass;
}

/** Forward writers, translucency and scene observations retain their produced graph inputs. */
function addDeferredForwardStages(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  sources: DeferredLightSources,
  clouds: StandardCloudPhase | undefined,
  gpuDriven: RenderPipelineGpuDrivenProjection | undefined,
  targetCaptures: GraphTextureView | undefined,
  temporal: DeferredTemporal,
  depthViews: DeferredDepthViews,
  waterVelocity: RenderPipelineTarget | undefined,
): Result<
  {
    readonly color: RenderPipelineTarget;
    readonly depth: RenderPipelineTarget;
    readonly sampledDepth: GraphTextureView;
    readonly waterFoamSimulation: GraphTextureView | undefined;
  },
  RenderPipelineBuildError
> {
  const clusters = sources.clusters;
  const waterInfoTargets = viewWaterInfoTargets(context);
  const opaque: DeferredForwardScene = {
    depthPrimed: temporal.velocity !== undefined,
    color: targets.scene,
    depth: targets.depth,
    environment: sources.environment,
    receiver: {
      ...standardForwardReceiverInputs({
        materialSceneDepth: topology.materialSceneDepth,
        shadows: sources.shadows,
        cloudShadow: sources.cloudShadow,
        ssao: sources.ssao,
        planarReflection: targetCaptures,
        clusterReads: clusters === null ? [] : standardClusterReadAccesses(clusters),
      }),
      extraAccesses: [
        ...(clusters === null ? [] : standardClusterReadAccesses(clusters)),
        ...(context.getWaterMeshGraphAccesses?.() ?? []),
      ],
      ...(waterInfoTargets.size === 0 ? {} : { waterInfoTargets }),
    },
    gpuDriven,
    sceneDataTargets: [
      bindStandardSceneDataTarget(
        targets.normalRoughness,
        topology,
        SCENE_DATA_STANDARD_GBUFFER_NORMAL_V2_SCHEMA,
      ),
      bindStandardSceneDataTarget(
        targets.depth,
        topology,
        SCENE_DATA_STANDARD_SURFACE_DEPTH_V1_SCHEMA,
      ),
    ],
  };
  const sceneOutput = addDeferredOpaqueForward(context, topology, opaque, clouds);
  if (!sceneOutput.ok) return sceneOutput;
  const forward: DeferredForwardScene = {
    ...opaque,
    color: sceneOutput.value,
    ...(temporal.targets === undefined ? {} : { temporal: temporal.targets.temporal }),
  };
  const beforeMedium = contributeStandardSceneFeatures(
    context,
    {
      color: forward.color,
      colorResolve: undefined,
      depth: forward.depth,
      temporal: isTemporalAntialias(topology.camera.antialias) ? forward.temporal : undefined,
    },
    standardForwardReceiverFeatureAccesses(forward.receiver),
    forward.environment?.atmosphere,
    forward.sceneDataTargets,
    'before-medium',
  );
  if (!beforeMedium.ok) return beforeMedium;
  const translucent = addDeferredTranslucency(
    context,
    topology,
    forward,
    targets.medium,
    targetCaptures,
    { temporal: temporal.targets, sceneVelocity: waterVelocity, depthViews, targets },
  );
  if (!translucent.ok) return translucent;
  const observed = addDeferredSceneObservations(
    context,
    topology,
    forward,
    sources,
    targets.reflection.fallback,
  );
  if (!observed.ok) return observed;
  return ok({
    color: sceneOutput.value,
    depth: translucent.value.depth,
    sampledDepth: translucent.value.sampledDepth,
    waterFoamSimulation: translucent.value.foamSimulation,
  });
}

function deferredPostOptions(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  depthViews: DeferredDepthViews,
  input: {
    readonly temporal: DeferredTemporal;
    readonly waterVelocity: RenderPipelineTarget | undefined;
    readonly visible: {
      readonly depth: RenderPipelineTarget;
      readonly sampledDepth: GraphTextureView;
      readonly waterFoamSimulation?: GraphTextureView | undefined;
    };
    readonly temporalInputs: {
      readonly opaqueGuide: RenderPipelineTarget | undefined;
      readonly secondaryReactivity: TemporalSecondaryReactivity | undefined;
    };
    readonly gpuDriven: RenderPipelineGpuDrivenProjection | undefined;
    readonly waterInfoTargets: WaterInfoGraphTargets;
  },
): Result<Parameters<typeof addStandardPost>[5], RenderGraphError> {
  const velocity =
    topology.water === true
      ? input.waterVelocity
      : topology.singleLayerMedium === true
        ? undefined
        : input.temporal.velocity;
  const velocityView = velocity === undefined ? ok(undefined) : depthViews.sceneView();
  if (!velocityView.ok) return velocityView;
  return ok({
    sceneTemporal: velocity ?? input.temporal.targets?.temporal,
    sceneColorDepth: input.visible.depth,
    coverage: context.targetCoverage?.coverage,
    coverageDepth: context.targetCoverage?.depth,
    ...input.temporalInputs,
    gpuDriven: input.gpuDriven,
    waterInfoTargets: input.waterInfoTargets,
    waterFoamSimulation: input.visible.waterFoamSimulation,
    sceneVelocity:
      velocityView.value === undefined
        ? undefined
        : { depth: input.visible.sampledDepth, view: velocityView.value },
  });
}

function addDeferredTemporalInputs(...inputs: Parameters<typeof addDeferredSsr>) {
  const [context, topology, targets] = inputs;
  const opaqueGuide = addTsrOpaqueGuide(
    context.graph,
    topology,
    targets.scene,
    context.standardOutput?.autoExposure?.state,
  );
  if (!opaqueGuide.ok) return opaqueGuide;
  const secondaryReactivity = addDeferredSsr(...inputs);
  if (!secondaryReactivity.ok) return secondaryReactivity;
  return ok({ opaqueGuide: opaqueGuide.value, secondaryReactivity: secondaryReactivity.value });
}

const NO_WATER_INFO_TARGETS: WaterInfoGraphTargets = new Map();

/** Ordinary Deferred display. Only these physical producers participate: cluster tables,
 * current camera visibility, GBuffer, shadows, lighting, ordered scene draws and output. */
export function buildDeferredDisplay(
  graph: Graph,
  input: RenderPipelineTopology,
  lighting: StandardTopologyInputValue,
  ports: DisplayPorts,
  frameState: RenderFrameState,
  depthLayers: ShadowDepthLayers,
  retainIndirectBundles: boolean,
  capabilities: Pick<RhiCaps, 'rgba16floatRenderable'>,
  post: OrderedStandardPostInputs,
): Result<RenderPipelineGpuDrivenProjection | undefined, RenderPipelineBuildError> {
  const topology = standardTopology(input);
  const caps = deferredLaneCapabilityError(topology, false);
  if (caps !== undefined) return err(caps);
  const endpoint = importRenderPipelineSurface(graph, topology);
  if (!endpoint.ok) return endpoint;
  const size = renderInternalSize(topology);
  const extent = renderInternalCopySize(topology);
  const buffers = addStandardClusters(graph, lighting);
  if (!buffers.ok) return buffers;
  const sceneTargets = declareDeferredSceneTargets(graph, topology, size, false, true);
  if (!sceneTargets.ok) return sceneTargets;
  const targets = sceneTargets.value;
  const { scene, depth } = targets;
  const context = {
    graph,
    projectGpuDriven: () => ok(undefined),
    contributeFeatures: () => ok(undefined),
    readOutputDither: currentOutputDither,
    ...post,
    capabilities,
    observationCaptureDomains: ports.captureDomains,
  };
  const phases = declareDeferredDisplayPhases(context, topology, targets, size);
  if (!phases.ok) return phases;
  const { clouds, cloudShadow, temporal, water, waterInfoTargets } = phases.value;
  const probes = addCurrentReflectionProbeFilters(graph);
  if (!probes.ok) return probes;
  const gpu =
    ports.geometry === 'direct'
      ? ok(undefined)
      : currentGpuRaster(
          graph,
          { format: scene.format, sampleCount: 1, lateOcclusion: ports.geometry === 'occlusion' },
          frameState,
          retainIndirectBundles,
        );
  if (!gpu.ok) return gpu;
  const addShadows = () =>
    addTypedShadowPasses(graph, topology, {
      currentViews: currentShadowViews(topology.shadow, true),
      currentReceiverDepth: ports.geometry === 'direct' ? undefined : ports.cullShadowReceivers,
      depthLayers,
      reuseAdjacentShadow: true,
      ...(water === undefined
        ? {}
        : {
            waterInfoTargets,
            surfaceFluidSimulation: water.fluid,
          }),
    });
  // Open sky rays must see shadows before any camera-depth culling.
  const earlyShadows = topology.atmosphere === true ? addShadows() : ok(undefined);
  if (!earlyShadows.ok) return earlyShadows;
  const environment = addDeferredBackground(
    graph,
    topology,
    scene,
    earlyShadows.value?.directional?.view,
    cloudShadow,
  );
  if (!environment.ok) return environment;
  const depthViews = deferredDepthViews(context, topology, targets.depthSample, extent);
  const geometry = addDeferredGBufferPasses(
    context,
    targets,
    temporal,
    gpu.value,
    extent,
    depthViews,
    waterInfoTargets,
    true,
  );
  if (!geometry.ok) return geometry;
  const shadows = earlyShadows.value === undefined ? addShadows() : ok(earlyShadows.value);
  if (!shadows.ok) return shadows;
  const surfaces = addDeferredDisplayDepthFollowers(
    context,
    topology,
    targets,
    size,
    temporal,
    gpu.value,
    shadows.value,
    waterInfoTargets,
  );
  if (!surfaces.ok) return surfaces;
  const ssao = addDeferredScreenAo(
    context,
    topology,
    extent,
    surfaces.value.normal,
    depth,
    temporal.velocity ?? temporal.targets?.temporal,
    depthViews.hzb,
  );
  if (!ssao.ok) return ssao;
  const sources: DeferredLightSources = {
    shadows: shadows.value,
    cloudShadow,
    ssao: ssao.value,
    environment: environment.value,
    clusters: buffers.value,
  };
  const lightingPass = addDeferredDisplayLighting(
    graph,
    topology,
    targets,
    surfaces.value,
    sources,
    size,
    extent,
  );
  if (!lightingPass.ok) return lightingPass;
  const shaded = {
    ...targets,
    normalRoughness: surfaces.value.normal,
    dielectricSpecular: surfaces.value.f0,
  };
  const output = addDeferredDisplayForwardAndPost(context, topology, shaded, endpoint.value, {
    sources,
    size,
    depthViews,
    extent,
    temporal,
    gpuDriven: gpu.value,
    weighted: ports.weighted,
    clouds,
    planarReflection: context.planarReflection,
    waterInfoTargets,
  });
  return output.ok ? gpu : output;
}

function addDeferredDisplayLighting(
  graph: Graph,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  surfaces: DeferredSurfaceGBuffer,
  sources: DeferredLightSources,
  size: InternalSize,
  extent: CopySize,
) {
  const lighting = addDeferredLightingStage(
    graph,
    topology,
    targets,
    surfaces,
    sources,
    size,
    extent,
    undefined,
  );
  if (!lighting.ok) return lighting;
  return addDeferredSubsurfaceStage(
    graph,
    topology,
    targets,
    surfaces.normal,
    surfaces.f0,
    surfaces.albedo,
    lighting.value,
    extent,
  );
}

/** The mirror and reconstructed scene data are ready before lighting and forward readers. */
function addDeferredDisplayDepthFollowers(
  context: StandardPipelineBuildContext & OrderedStandardPostInputs,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  size: InternalSize,
  temporal: DeferredTemporal,
  gpu: RenderPipelineGpuDrivenProjection | undefined,
  shadows: TypedShadowTargets,
  waterInfoTargets: WaterInfoGraphTargets,
) {
  const capture = addPlanarReflectionPass(context.graph, shadows, context.planarReflection);
  if (!capture.ok) return capture;
  const surfaces = addSurfaceStage(context, topology, targets, size);
  if (!surfaces.ok) return surfaces;
  const data = addDeferredSceneDataProducer(context, targets, temporal, gpu, waterInfoTargets);
  return data.ok ? surfaces : data;
}

/** Bind the scene and history producers before the ordered camera issues work. */
function declareDeferredDisplayPhases(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  { scene, depth }: DeferredSceneTargets,
  size: InternalSize,
) {
  const clouds = declareOrderedCloudPhase(context, scene, depth, size);
  if (!clouds.ok) return clouds;
  const temporal = admitDeferredTemporal(context, topology, false);
  if (!temporal.ok) return temporal;
  const water = prepareStandardWaterView(context, topology);
  if (!water.ok) return water;
  return ok({
    water: water.value,
    waterInfoTargets: water.value?.targets ?? NO_WATER_INFO_TARGETS,
    clouds: clouds.value,
    cloudShadow: clouds.value?.shadow,
    temporal: temporal.value,
  });
}

/** Measure opaque color, then issue the remaining draws before resolving temporal history. */
function addDeferredDisplayForwardAndPost(
  context: StandardPipelineBuildContext & OrderedStandardPostInputs,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  surface: Parameters<typeof addStandardPost>[4],
  input: {
    readonly sources: DeferredLightSources;
    readonly size: InternalSize;
    readonly depthViews: DeferredDepthViews;
    readonly extent: CopySize;
    readonly temporal: DeferredTemporal;
    readonly gpuDriven: RenderPipelineGpuDrivenProjection | undefined;
    readonly weighted: boolean;
    readonly clouds: StandardCloudPhase | undefined;
    readonly planarReflection: GraphTextureView | undefined;
    readonly waterInfoTargets: WaterInfoGraphTargets;
  },
) {
  const { graph } = context;
  const { depth } = targets;
  const { depthViews, extent, temporal, gpuDriven } = input;
  const coverage = addStandardTargetCoverage(context, gpuDriven, input.waterInfoTargets);
  if (!coverage.ok) return coverage;
  const sceneTemporal = projectDeferredTemporal(
    graph,
    temporal,
    targets.depthSample,
    depthViews,
    extent,
    needsDeferredTemporalProjection(topology, temporal.velocity, undefined),
  );
  if (!sceneTemporal.ok) return sceneTemporal;
  const temporalInputs = addDeferredTemporalInputs(
    context,
    topology,
    targets,
    targets.normalRoughness,
    sceneTemporal.value,
    extent,
    depthViews,
  );
  if (!temporalInputs.ok) return temporalInputs;
  const currentTemporal = sceneTemporal.value;
  const waterVelocity = deferredWaterVelocity(topology, currentTemporal);
  const recorded = recordDeferredDisplayScene(
    context,
    topology,
    targets,
    {
      ...input,
      temporal: currentTemporal,
    },
    waterVelocity,
  );
  if (!recorded.ok) return recorded;
  const postOptions = deferredPostOptions(context, topology, depthViews, {
    temporal: currentTemporal,
    waterVelocity,
    visible: recorded.value,
    temporalInputs: temporalInputs.value,
    gpuDriven,
    waterInfoTargets: input.waterInfoTargets,
  });
  if (!postOptions.ok) return postOptions;
  return addStandardPost(
    context,
    topology,
    recorded.value.color,
    depth,
    surface,
    postOptions.value,
  );
}

function recordDeferredDisplayScene(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  input: Parameters<typeof addDeferredDisplayForwardAndPost>[4],
  waterVelocity: RenderPipelineTarget | undefined,
) {
  if (topology.water === true) {
    return addDeferredForwardStages(
      context,
      topology,
      targets,
      input.sources,
      input.clouds,
      input.gpuDriven,
      input.planarReflection,
      input.temporal,
      input.depthViews,
      waterVelocity,
    );
  }
  const color = addDeferredDisplayColorDraws(context, topology, targets, input);
  return color.ok
    ? ok({
        color: color.value,
        depth: targets.depth,
        sampledDepth: targets.depthSample,
        waterFoamSimulation: undefined,
      })
    : color;
}

function addDeferredDisplayColorDraws(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  targets: DeferredSceneTargets,
  input: Parameters<typeof addDeferredDisplayForwardAndPost>[4],
) {
  const { graph } = context;
  const { scene, depth, medium } = targets;
  const { sources, gpuDriven, clouds } = input;
  const color = clouds?.scene ?? scene;
  const writer = medium === undefined ? new SceneColorDraws(color.view, depth.view) : undefined;
  const atmosphere = sources.environment?.atmosphere;
  const fog = topology.analyticFog === true || atmosphere !== undefined;
  const receiver = standardForwardReceiverInputs({
    shadows: sources.shadows,
    cloudShadow: sources.cloudShadow,
    materialSceneDepth: true,
    planarReflection: input.planarReflection,
    ssao: sources.ssao,
    clusterReads: sources.clusters === null ? [] : standardClusterReadAccesses(sources.clusters),
  });
  const opaque = addForwardOnlyOpaque(
    graph,
    {
      color: scene,
      depth,
      receiver,
      environment: sources.environment,
      gpuDriven,
      depthPrimed: input.temporal.velocity !== undefined,
    },
    false,
    fog || color !== scene ? undefined : writer,
  );
  if (!opaque.ok) return opaque;
  if (fog) {
    const fogged = addOpaqueFogPasses(graph, { topology, atmosphere, color: scene, depth });
    if (!fogged.ok) return fogged;
  }
  const composite = compositeDeferredClouds(context, topology, clouds, {
    color: scene,
    depth,
    environment: sources.environment,
    receiver,
  });
  if (!composite.ok) return composite;
  const translucent = recordDeferredDisplayTranslucency(
    context,
    topology,
    {
      color,
      depth,
      receiver,
      environment: sources.environment,
      gpuDriven,
      sceneDataTargets: [],
      ...(input.temporal.targets === undefined
        ? {}
        : { temporal: input.temporal.targets.temporal }),
    },
    writer,
    medium,
    input,
  );
  if (!translucent.ok) return translucent;
  const volume = addStandardVolumetricFog(
    graph,
    topology,
    color,
    depth,
    sources.shadows,
    sources.clusters,
    clouds?.shadow?.view,
    atmosphere,
  );
  return volume.ok ? ok(color) : volume;
}

function recordDeferredDisplayTranslucency(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  forward: DeferredForwardScene,
  writer: SceneColorDraws | undefined,
  medium: DeferredSceneTargets['medium'],
  input: Parameters<typeof addDeferredDisplayForwardAndPost>[4],
) {
  const { graph } = context;
  const { color, depth, receiver, environment } = forward;
  if (writer === undefined) {
    return addDeferredMaterialTranslucency(
      context,
      topology,
      forward,
      medium,
      input.planarReflection,
      topology.ssr?.status === 'admitted' ? input.depthViews.hzb : undefined,
    );
  }
  const transparency = addCurrentStandardTranslucency(graph, {
    color,
    depth,
    size: input.size,
    transparency: undefined,
    currentTransparency: input.weighted,
    template: { ...receiver, writer, environment, passKind: 'forward' },
  });
  return transparency.ok ? writer.install(graph, 'deferred-display-draws') : transparency;
}

function addDeferredDebugVisualizerOutput(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  vpExt: NonNullable<StandardPipelineBuildContext['viewportOutput']>,
  targetsValue: DeferredSceneTargets,
  surfacesValue: DeferredSurfaceGBuffer,
  sceneColor: RenderPipelineTarget,
  ssaoView: RenderPipelineTarget | undefined,
  surfaceValue: Parameters<typeof addStandardDebugOutputPost>[4],
  hasLitColor: boolean,
  emissiveCopy?: RenderPipelineTarget,
): ReturnType<RenderPipeline['build']> {
  const debugOut = target(context.graph, 'viewport-debug-output', {
    format: 'rgba16float',
    size: 'surface',
    domain: 'linear-ldr',
  });
  if (!debugOut.ok) return debugOut;
  const vis = vpExt.addVisualizerPass(context.graph, {
    compact: targetsValue.compactGbuffer !== undefined,
    hasScreenAo: ssaoView !== undefined,
    hasReceiverGeometry:
      targetsValue.receiverGeometry !== undefined &&
      (targetsValue.compactGbuffer === undefined || topology.compactReceiver === 'geometry'),
    hasLitColor,
    normalRoughness: surfacesValue.normal,
    albedoMetallic: surfacesValue.albedo,
    dielectricSpecular: surfacesValue.f0,
    sceneColor,
    ...(emissiveCopy === undefined ? {} : { emissiveCopy }),
    receiverGeometry: targetsValue.receiverGeometry,
    depth: targetsValue.depthSample,
    screenAo: ssaoView,
    output: debugOut.value,
  });
  if (!vis.ok) return vis;
  return addStandardDebugOutputPost(
    context,
    topology,
    debugOut.value,
    targetsValue.depth,
    surfaceValue,
  );
}

function buildDeferredSurfaceOnlyDebugLane(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  vpExt: NonNullable<StandardPipelineBuildContext['viewportOutput']>,
  vpBucket: 'surface-only' | 'surface-with-ao',
  visibleSurfaceEnabled: boolean,
): ReturnType<RenderPipeline['build']> {
  const graph = context.graph;
  const surface = importRenderPipelineSurface(graph, topology);
  if (!surface.ok) return surface;
  const internalSize = renderInternalSize(topology);
  const internalCopySize = renderInternalCopySize(topology);
  const targets = declareDeferredSceneTargets(
    graph,
    topology,
    internalSize,
    visibleSurfaceEnabled,
    context.currentMaterialDepth,
  );
  if (!targets.ok) return targets;
  const gpuDriven = projectDeferredGpuDriven(context, topology, targets.value);
  if (!gpuDriven.ok) return gpuDriven;
  const depthViews = deferredDepthViews(
    context,
    topology,
    targets.value.depthSample,
    internalCopySize,
  );
  const gbuffer = addDeferredGBufferPasses(
    context,
    targets.value,
    { targets: undefined, inGBuffer: false },
    gpuDriven.value,
    internalCopySize,
    depthViews,
    viewWaterInfoTargets(context),
    topology.materialSceneDepth,
    true,
  );
  if (!gbuffer.ok) return gbuffer;
  const surfaces = addSurfaceStage(context, topology, targets.value, internalSize);
  if (!surfaces.ok) return surfaces;
  const ssao =
    vpBucket === 'surface-with-ao'
      ? addDeferredScreenAo(
          context,
          topology,
          internalCopySize,
          surfaces.value.normal,
          targets.value.depth,
          undefined,
          depthViews.hzb,
        )
      : ok(undefined);
  if (!ssao.ok) return ssao;
  return addDeferredDebugVisualizerOutput(
    context,
    topology,
    vpExt,
    targets.value,
    surfaces.value,
    targets.value.scene,
    ssao.value,
    surface.value,
    false,
  );
}

function prepareDeferredViewportDebugInputs(
  graph: StandardPipelineBuildContext['graph'],
  vpExt: StandardPipelineBuildContext['viewportOutput'],
  vpBucket: ViewportOutputTopologyBucket | undefined,
  targetsValue: DeferredSceneTargets,
  surfacesValue: Extract<ReturnType<typeof addSurfaceStage>, { ok: true }>['value'],
  internalSize: InternalSize,
  internalCopySize: CopySize,
): Result<
  {
    readonly lightingTargets: DeferredSceneTargets;
    readonly lightingSurfaces: typeof surfacesValue;
    readonly overviewEmissiveCopy: RenderPipelineTarget | undefined;
  },
  RenderPipelineBuildError
> {
  if (vpExt !== undefined && vpBucket === 'lighting-only') {
    const outScene = target(graph, 'viewport-debug-lighting-scene', {
      format: targetsValue.scene.format,
      size: internalSize,
    });
    if (!outScene.ok) return outScene;
    const outAlbedo = target(graph, 'viewport-debug-lighting-albedo', {
      format: surfacesValue.albedo.format,
      size: internalSize,
    });
    if (!outAlbedo.ok) return outAlbedo;
    const outSpecular = target(graph, 'viewport-debug-lighting-specular', {
      format: surfacesValue.f0.format,
      size: internalSize,
    });
    if (!outSpecular.ok) return outSpecular;
    const overridden = vpExt.addLightingOnlyOverridePass(graph, {
      compact: targetsValue.compactGbuffer !== undefined,
      normalRoughness: surfacesValue.normal,
      albedoMetallic: surfacesValue.albedo,
      dielectricSpecular: surfacesValue.f0,
      scene: targetsValue.scene,
      outAlbedoMetallic: outAlbedo.value,
      outDielectricSpecular: outSpecular.value,
      outScene: outScene.value,
    });
    if (!overridden.ok) return overridden;
    return ok({
      lightingTargets: { ...targetsValue, scene: outScene.value },
      lightingSurfaces: { ...surfacesValue, albedo: outAlbedo.value, f0: outSpecular.value },
      overviewEmissiveCopy: undefined,
    });
  }
  if (vpExt !== undefined && vpBucket === 'overview') {
    const emissiveCopy = target(graph, 'viewport-debug-emissive-copy', {
      format: targetsValue.scene.format,
      size: internalSize,
    });
    if (!emissiveCopy.ok) return emissiveCopy;
    const copied = graph.addCopyPass('viewport-debug-emissive-copy', {
      accesses: [
        { resource: targetsValue.scene.view, usage: 'copy-src' },
        { resource: emissiveCopy.value.view, usage: 'copy-dst' },
      ],
      encodeDirect: (encoder, _graphFrame, resources) => {
        encoder.copyTextureToTexture(
          {
            texture: resources.texture(targetsValue.scene.texture).unwrap(),
            mipLevel: 0,
            origin: { x: 0, y: 0, z: 0 },
          },
          {
            texture: resources.texture(emissiveCopy.value.texture).unwrap(),
            mipLevel: 0,
            origin: { x: 0, y: 0, z: 0 },
          },
          { ...internalCopySize, depthOrArrayLayers: 1 },
        );
      },
    });
    if (!copied.ok) return copied;
    return ok({
      lightingTargets: targetsValue,
      lightingSurfaces: surfacesValue,
      overviewEmissiveCopy: emissiveCopy.value,
    });
  }
  return ok({
    lightingTargets: targetsValue,
    lightingSurfaces: surfacesValue,
    overviewEmissiveCopy: undefined,
  });
}

function resolveDeferredLateShadows(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  reuseAdjacentShadow: boolean,
  early: TypedShadowTargets | undefined,
  cameraPyramid: GraphTextureView | undefined,
) {
  return early === undefined
    ? addStandardShadows(context, topology, reuseAdjacentShadow, cameraPyramid)
    : ok(early);
}

export function buildStandardDeferredLane(
  context: StandardPipelineBuildContext,
  topology: RenderPipelineTopology,
  lighting: StandardTopologyInputValue,
  reuseAdjacentShadow = false,
): ReturnType<RenderPipeline['build']> {
  const visibleSurfaceEnabled = topology.standardProfile?.visibleSurface === true;
  const capabilityError = deferredLaneCapabilityError(topology, visibleSurfaceEnabled);
  if (capabilityError !== undefined) return err(capabilityError);
  const graph = context.graph;
  const vpBucket = topology.viewportOutput;
  const vpExt = vpBucket !== undefined ? context.viewportOutput : undefined;
  if (vpExt !== undefined && (vpBucket === 'surface-only' || vpBucket === 'surface-with-ao')) {
    return buildDeferredSurfaceOnlyDebugLane(
      context,
      topology,
      vpExt,
      vpBucket,
      visibleSurfaceEnabled,
    );
  }
  const environmentFeatures = contributeStandardEnvironmentFeatures(context);
  if (!environmentFeatures.ok) return environmentFeatures;
  const surface = importRenderPipelineSurface(graph, topology);
  if (!surface.ok) return surface;
  const internalSize = renderInternalSize(topology);
  const internalCopySize = renderInternalCopySize(topology);
  const clusters = addStandardClusters(graph, lighting);
  if (!clusters.ok) return clusters;
  const targets = declareDeferredSceneTargets(
    graph,
    topology,
    internalSize,
    visibleSurfaceEnabled,
    context.currentMaterialDepth,
  );
  if (!targets.ok) return targets;
  const { scene, depth } = targets.value;
  const temporal = admitDeferredTemporal(context, topology, visibleSurfaceEnabled);
  if (!temporal.ok) return temporal;
  const gpuDriven = projectDeferredGpuDriven(context, topology, targets.value);
  if (!gpuDriven.ok) return gpuDriven;
  const clouds = declareDeferredClouds(context, scene, depth, internalSize);
  if (!clouds.ok) return clouds;
  const earlyShadows =
    topology.atmosphere === true
      ? addStandardShadows(context, topology, reuseAdjacentShadow, undefined)
      : ok(undefined);
  if (!earlyShadows.ok) return earlyShadows;
  const environment = addDeferredBackground(
    graph,
    topology,
    scene,
    earlyShadows.value?.directional?.view,
    clouds.value.shadow,
  );
  if (!environment.ok) return environment;
  const depthViews = deferredDepthViews(
    context,
    topology,
    targets.value.depthSample,
    internalCopySize,
  );
  const waterInfoTargets = viewWaterInfoTargets(context);
  const cameraPyramid = addDeferredGBufferPasses(
    context,
    targets.value,
    temporal.value,
    gpuDriven.value,
    internalCopySize,
    depthViews,
    waterInfoTargets,
    topology.materialSceneDepth,
  );
  if (!cameraPyramid.ok) return cameraPyramid;
  const shadows = resolveDeferredLateShadows(
    context,
    topology,
    reuseAdjacentShadow,
    earlyShadows.value,
    cameraPyramid.value?.pyramid,
  );
  if (!shadows.ok) return shadows;
  const surfaces = addSurfaceStage(context, topology, targets.value, internalSize);
  if (!surfaces.ok) return surfaces;
  const sceneDataProducer = addDeferredSceneDataProducer(
    context,
    targets.value,
    temporal.value,
    gpuDriven.value,
    waterInfoTargets,
  );
  if (!sceneDataProducer.ok) return sceneDataProducer;
  const buildDeferredLightingAndPostStages = () => {
    const ssao = addDeferredScreenAo(
      context,
      topology,
      internalCopySize,
      surfaces.value.normal,
      depth,
      temporal.value.velocity ?? temporal.value.targets?.temporal,
      depthViews.hzb,
    );
    if (!ssao.ok) return ssao;
    const sources: DeferredLightSources = {
      shadows: shadows.value,
      cloudShadow: clouds.value.shadow,
      ssao: ssao.value,
      environment: environment.value,
      clusters: clusters.value,
    };
    const targetCaptures =
      context.contributeCubeCaptures?.(environment.value, shadows.value) ?? ok(undefined);
    if (!targetCaptures.ok) return targetCaptures;
    const baseline = deferredDiffuseGiBaseline(context, temporal.value, internalCopySize);
    if (!baseline.ok) return baseline;

    const vpDebugPrepared = prepareDeferredViewportDebugInputs(
      graph,
      vpExt,
      vpBucket,
      targets.value,
      surfaces.value,
      internalSize,
      internalCopySize,
    );
    if (!vpDebugPrepared.ok) return vpDebugPrepared;
    const { lightingTargets, lightingSurfaces, overviewEmissiveCopy } = vpDebugPrepared.value;

    const giProfile = topology.standardProfile?.diffuseGi;
    const hwrtShadowsEnabled =
      baseline.value !== undefined &&
      giProfile !== undefined &&
      (giProfile.gather === 'irradiance-field' || giProfile.gather === 'screen-probe') &&
      giProfile.field.hardwareRayTracedShadows !== undefined &&
      giProfile.field.hardwareRayTracedShadows !== false;
    if (hwrtShadowsEnabled && baseline.value !== undefined) {
      const hwrtShadowPass = addDeferredHwrtShadowPass(graph, {
        depth: lightingTargets.depthSample,
        normal: lightingSurfaces.normal.view,
        diffuseGiBaseline: baseline.value,
        size: internalCopySize,
      });
      if (!hwrtShadowPass.ok) return hwrtShadowPass;
    }

    const lit = addDeferredLightingStage(
      graph,
      topology,
      lightingTargets,
      lightingSurfaces,
      sources,
      internalSize,
      internalCopySize,
      baseline.value,
    );
    if (!lit.ok) return lit;
    const resolveDeferredFullPostStage = (
      ssaoView: DeferredLightSources['ssao'],
      sources: DeferredLightSources,
      baselineValue: typeof baseline.value,
      overviewEmissiveCopy: RenderPipelineTarget | undefined,
      litValue: typeof lit.value,
    ): Result<
      | {
          readonly kind: 'post';
          readonly color: RenderPipelineTarget;
          readonly options: Parameters<typeof addStandardPost>[5];
        }
      | { readonly kind: 'early'; readonly result: ReturnType<RenderPipeline['build']> },
      RenderPipelineBuildError
    > => {
      const velocity = temporal.value.velocity;
      const projected = projectDeferredTemporal(
        graph,
        temporal.value,
        targets.value.depthSample,
        depthViews,
        internalCopySize,
        needsDeferredTemporalProjection(topology, velocity, baselineValue),
      );
      if (!projected.ok) return projected;
      const mediumTemporal = projected.value;
      const sceneData = addSceneDataConsumers(
        context,
        targets.value,
        surfaces.value,
        mediumTemporal,
        gpuDriven.value,
        depthViews,
        baselineValue,
        litValue,
      );
      if (!sceneData.ok) return sceneData;
      const subsurface = addDeferredSubsurfaceStage(
        graph,
        topology,
        targets.value,
        surfaces.value.normal,
        surfaces.value.f0,
        surfaces.value.albedo,
        litValue,
        internalCopySize,
      );
      if (!subsurface.ok) return subsurface;
      const temporalInputs = addDeferredTemporalInputs(
        context,
        topology,
        { ...targets.value, dielectricSpecular: surfaces.value.f0 },
        surfaces.value.normal,
        mediumTemporal,
        internalCopySize,
        depthViews,
      );
      if (!temporalInputs.ok) return temporalInputs;
      const waterVelocity = deferredWaterVelocity(topology, mediumTemporal);
      const sceneOutput = addDeferredForwardStages(
        context,
        topology,
        {
          ...targets.value,
          normalRoughness: surfaces.value.normal,
          dielectricSpecular: surfaces.value.f0,
        },
        sources,
        clouds.value,
        gpuDriven.value,
        targetCaptures.value,
        mediumTemporal,
        depthViews,
        waterVelocity,
      );
      if (!sceneOutput.ok) return sceneOutput;
      if (vpExt !== undefined && vpBucket === 'overview')
        return ok({
          kind: 'early',
          result: addDeferredDebugVisualizerOutput(
            context,
            topology,
            vpExt,
            targets.value,
            surfaces.value,
            sceneOutput.value.color,
            ssaoView,
            surface.value,
            true,
            overviewEmissiveCopy,
          ),
        });
      const postOptions = deferredPostOptions(context, topology, depthViews, {
        temporal: mediumTemporal,
        waterVelocity,
        visible: sceneOutput.value,
        temporalInputs: temporalInputs.value,
        gpuDriven: gpuDriven.value,
        waterInfoTargets: viewWaterInfoTargets(context),
      });
      if (!postOptions.ok) return postOptions;
      return ok({ kind: 'post', color: sceneOutput.value.color, options: postOptions.value });
    };
    const resolvedPost =
      vpExt !== undefined && vpBucket === 'lighting-only'
        ? ok({
            kind: 'post' as const,
            color: lightingTargets.scene,
            options: { gpuDriven: gpuDriven.value } as Parameters<typeof addStandardPost>[5],
          })
        : resolveDeferredFullPostStage(
            sources.ssao,
            sources,
            baseline.value,
            overviewEmissiveCopy,
            lit.value,
          );
    if (!resolvedPost.ok) return resolvedPost;
    if (resolvedPost.value.kind === 'early') return resolvedPost.value.result;
    return addStandardPost(
      context,
      topology,
      resolvedPost.value.color,
      depth,
      surface.value,
      resolvedPost.value.options,
    );
  };
  return buildDeferredLightingAndPostStages();
}
