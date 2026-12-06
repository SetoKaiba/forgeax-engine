// @forgeax/engine-runtime - RendererState record stage: per-frame lighting.

import { standardViewRecording } from '../pipeline/standard-forward-output';
// feat-20260704 M5/w31: further-split from frame.ts (AC-05 <=1500 lines/file).
// Pure leaf helpers invoked once each from recordFrame; behavior verbatim.

import { mat4, vec3 } from '@forgeax/engine-math';
import {
  type BindGroup,
  type BindGroupEntry,
  type BindGroupLayout,
  type Buffer,
  type RhiDevice,
  RhiError,
  type Texture,
  type TextureView,
} from '@forgeax/engine-rhi';
import {
  LIGHT_TEXTURE_RESAMPLE_COMPUTE_IDENTIFIER,
  LIGHT_TEXTURE_RESAMPLE_FRAGMENT_IDENTIFIER,
} from '@forgeax/engine-shader';
import type { AssetHandle, ManifestEntry, TextureAsset } from '@forgeax/engine-types';
import { err, fnv1a32, ok, type Result } from '@forgeax/engine-types';
import { bgBuf, bgView, getOrInit } from '../assembly/bgl-helpers';
import { meshSsboBuffer } from '../assembly/mesh-ssbo-grow';
import { standardBloomAdmitted } from '../bloom-admission';
import { hasCapsuleShadowDemand } from '../capsule-shadow/inspection';
import { planarReflectionViewEntries } from '../capture/planar-material';
import { getOrCreateDirectDfgLut } from '../device/direct-dfg-lut';
import { ablateLocalLights } from '../diagnostics/render-ablation';
import {
  type AtmosphereViews,
  atmosphereBindings,
  DIRECT_DFG_VIEW_SLOT,
  directDfgViewBinding,
  FORWARD_SCREEN_SURFACE_VIEW_SLOT,
  pushAtmosphereBindingResources,
  retainViewGroup,
  skyViewBindings,
  TRANSMISSION_BACKDROP_VIEW_SLOT,
  viewLayoutSlots,
} from '../environment/bindings';
import {
  PointShadowAtlasBoundsViolationError,
  PointShadowAtlasUninitializedError,
  type RenderError,
  RendererOperationError,
  StandardClusterTransportUnavailableError,
} from '../errors/render';
import {
  type ClusterViewResources,
  clusterViewBindings,
  createHdrpClusterMembershipBindGroup,
  getOrCreateHdrpBuffers,
  type HdrpBuffers,
  hdrpBuffersCurrent,
  packClusterUniform,
} from '../hdrp-buffers';
import {
  DirectLightSlotWriter,
  type DirectLightSnapshot,
  type ReflectedDirectLightSlotLayout,
  type StandardClusterReflectedAbi,
} from '../light-buffer-layout';
import { forwardPunctualShadowPlan } from '../pipeline/forward-punctual-shadow-plan';
import { currentForwardShadowReceiver } from '../pipeline/forward-shadow-admission';
import {
  DEFERRED_CHANNEL_MAPPING_MASK,
  prepareDeferredLightingChannels,
} from '../pipeline/standard-lighting/deferred-channels';
import {
  createStandardLocalLights,
  sameLocalLightSources,
  standardLocalLightEmitsNothing,
} from '../pipeline/standard-lighting/local-lights';
import {
  type PreparedStandardLighting,
  prepareStandardLighting,
} from '../pipeline/standard-lighting/prepare';
import { lightSlotWorkOf, projectLightSlotWork } from '../pipeline/standard-lighting/slot-work';
import type { StandardTopologyInputValue } from '../pipeline/standard-lighting/topology';
import {
  type StandardClusterTransport,
  selectStandardClusterTransport,
} from '../pipeline/standard-lighting/transport';
import {
  DEFAULT_CLUSTER_GRID,
  DEFAULT_STANDARD_PROFILE,
  forwardPrepassDisabled,
} from '../pipeline/standard-profile';
import { prepareLightTextureSliceResample } from '../prepare/extended-lighting/light-texture-resample';
import {
  COOKIE_SLICE_CAPACITY,
  COOKIE_SLICE_MIP_CHAIN_BYTES,
  IES_SLICE_CAPACITY,
  IES_SLICE_HEIGHT,
  IES_SLICE_WIDTH,
  writeCookieSliceMipChain,
} from '../prepare/extended-lighting/resources';
import type { LightTextureSource } from '../prepare/extended-lighting/spot-modifiers';
import type { RenderResourceScope } from '../publication/resource-scope';
import { createPrimitiveBindGroup } from '../reflection/primitive-bindings';
import type { CameraSnapshot } from '../render-contract';
import type {
  DirectionalLightSnapshot,
  IesProfileSnapshot,
  RenderableSnapshot,
  SkyboxSnapshot,
  SkylightSnapshot,
} from '../render-system-extract';
import { type FrameList, rasterRowsOf } from '../scene/frame-list';
import { hasRasterDemand } from '../scene/raster-demand';
import {
  SHADOW_ATLAS_DEFAULT_FACE_SIZE,
  SHADOW_ATLAS_DEFAULT_LAYERS,
  ShadowAtlas,
} from '../shadow-atlas';
import { ssaoUsesLighting } from '../ssao-config';
import type { ViewLights } from '../world/render-lights';
import {
  clusterLocalLightLimit,
  clusterLocalLights,
  warnStandardClusterEntryCap,
  warnStandardLocalLightCap,
} from './cluster-local-lights';
import { captureClusterWorkSample } from './cluster-work-conformance';
// extendedLighting keeps Spot modifier factors on the existing light record
// path; no additional render pass or submit owner is introduced.
import type { BindGroupCounts, RenderFrameState } from './frame-snapshot';
import { makeZeroCameraFallbackSnapshot } from './frame-snapshot';
import {
  computeProjectionMatrix,
  computeViewMatrix,
  isLitMaterialSnapshot,
  unwrapRhi,
} from './helpers';
import {
  bindGroupChainLeaf2,
  findFromChain,
  getOrCreateFromChain,
  MESH_PER_ENTITY_STRIDE,
  MESH_UBO_FULL_ARRAY_BYTES,
  rememberBindGroup,
} from './mesh-ssbo';
import {
  type PipelineState,
  type RecordProfileRunner,
  type RenderSystemInternals,
  runRecordProfilePhase,
} from './render-context';
import { appendViewLightingEntries, extendedViewLightingResources } from './shadow-view-resources';
import { standardLightingPipelineDemand } from './view-pipeline-demand';
import { SHADOW_PARAMS_BYTES } from './view-ubo';

export function projectDeviceOwnedBindGroup<T>(
  state:
    | {
        readonly device: RhiDevice;
        readonly layout: BindGroupLayout;
        readonly bindGroup: T;
      }
    | null
    | undefined,
  device: RhiDevice,
  layout: BindGroupLayout | null,
): T | null {
  return state !== null && state !== undefined && state.device === device && state.layout === layout
    ? state.bindGroup
    : null;
}

function mapClusterUploadFailure(
  resource: string,
  error: {
    readonly code: string;
    readonly expected: string;
    readonly hint: string;
    readonly detail?: unknown;
  },
): RendererOperationError<'device-operation-failed'> {
  return new RendererOperationError('device-operation-failed', {
    operation: 'draw',
    cause: {
      code: error.code,
      expected: `device queue upload succeeds for Standard Cluster ${resource}`,
      hint: `repair the device write for Standard Cluster ${resource} and retry the frame`,
      detail: error,
    },
  });
}

function publishedFeatureShaderEntry(
  internals: RenderSystemInternals,
  identifier: string,
): ManifestEntry | undefined {
  const source = internals.getFeatureShaderSource?.(identifier);
  if (source === undefined) return undefined;
  for (const entry of internals.shaderRegistry?.entries() ?? [])
    if (entry.wgsl === source) return entry;
  return undefined;
}

const stockClusterMembership = (
  frameState: RenderFrameState,
  grid: PreparedStandardLighting['layout']['grid'],
) =>
  standardViewRecording(frameState.activePipeline) && grid === DEFAULT_CLUSTER_GRID
    ? frameState.standardClusterMembership
    : undefined;

const viewChainKeys: object[] = [];
const forwardSurfaceBindingKey = {};
const planarBindingKey = {};
const transmissionBindingKey = {};

export interface ViewBindGroupTargets {
  readonly viewBindGroupLayout?: BindGroupLayout | undefined;
  readonly sceneDepth?: TextureView | undefined;
  readonly hiZ?: TextureView | undefined;
  readonly ssrColor?: TextureView | undefined;
  /** Prepared auto layouts are identified by their pipeline and layout accessor. */
  readonly viewLayoutIdentity?: readonly object[] | undefined;
  /** Create the sampled view only on a successful bind-group cache miss. */
  readonly sceneDepthTexture?: Texture | undefined;
  readonly directionalShadow?: TextureView | undefined;
  readonly spotShadow?: TextureView | undefined;
  readonly cloudShadow?: TextureView | undefined;
  readonly cluster?: ClusterViewResources | undefined;
  readonly sky?: Parameters<typeof skyViewBindings>[0] | undefined;
  readonly planarReflection?: TextureView | undefined;
  readonly transmissionBackdrop?: TextureView | undefined;
  readonly forwardScreenSurface?: TextureView | undefined;
  readonly atmosphere?: AtmosphereViews | undefined;
  readonly projector?: TextureView | undefined;
  readonly projectorSampler?: import('@forgeax/engine-rhi').Sampler | undefined;
}

/** Resolve only the current View resources used by a fullscreen lighting receiver. */
function requireViewBindingCurrent(current: (() => boolean) | undefined): void {
  if (current?.() === false)
    throw RhiError.invalidDescriptor(
      'current View binding inputs before and after native creation',
      'discard the stale preparation and retry from its actual owners',
    );
}

/** A physical View can survive its recording context through retained GPU bindings. */
function directDfgViewReader(
  device: RhiDevice,
  scope: RenderSystemInternals['deviceScope'],
): () => TextureView {
  const owner = scope === undefined ? undefined : new WeakRef(scope);
  return () => {
    const current = owner?.deref();
    if (current === undefined || !current.isAlive())
      throw new Error('View direct DFG requires a live device scope');
    return unwrapRhi(getOrCreateDirectDfgLut(device, current)).view;
  };
}

function resolveSceneDepthView(
  device: RhiDevice,
  targets: ViewBindGroupTargets | undefined,
): TextureView | undefined {
  const depth = targets?.sceneDepthTexture;
  return depth === undefined
    ? targets?.sceneDepth
    : unwrapRhi(device.createTextureView(depth, { aspect: 'depth-only', dimension: '2d' }));
}

export function buildViewBindGroup(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  pipelineState: PipelineState,
  bindGroupCounts: BindGroupCounts,
  graphTargets?: ViewBindGroupTargets,
  readOnly = false,
  current?: () => boolean,
): BindGroup | null {
  const shadowSampler = pipelineState.perPassResources.shadowSampler;
  if (shadowSampler === null) {
    return null;
  }
  // Missing shadow maps bind the matching Reverse-Z depth view cleared to zero.
  const directional =
    graphTargets?.directionalShadow ?? pipelineState.shadowArrayFallbackTextureView;
  const atlas = frameState.pointShadowAtlas;
  const point =
    (atlas?.isAllocated() ? atlas.getAtlasView() : null) ??
    pipelineState.shadowAtlasFallbackTextureView;
  const spot = graphTargets?.spotShadow ?? pipelineState.shadowArrayFallbackTextureView;
  const cloudShadowView = graphTargets?.cloudShadow ?? pipelineState.defaultWhiteTextureView;
  const extendedLighting = pipelineState.extendedLightingAvailable ?? true;
  const extendedLightingResources = extendedViewLightingResources(pipelineState, extendedLighting);
  if (extendedLighting && extendedLightingResources === undefined) {
    return null;
  }
  const projectorAvailable = pipelineState.projectorAvailable !== false;
  const lowLimitCloudBindings = !extendedLighting && !projectorAvailable;
  const b11View = graphTargets?.projector ?? pipelineState.defaultWhiteTextureView;
  const b12Sampler = graphTargets?.projectorSampler ?? pipelineState.defaultSampler;
  const sky = graphTargets?.sky ?? pipelineState.skylightFallback;

  const captureViewBindingKey = () => {
    // The chain key is rebuilt into one retained array on every pass that
    // binds the View group; entries are built only on a cache miss.
    const keys = viewChainKeys;
    keys.length = 0;
    keys.push(
      internals.device,
      internals.deviceScope ?? internals.device,
      pipelineState.viewUniformBuffer,
    );
    const cluster = graphTargets?.cluster;
    if (cluster !== undefined) {
      keys.push(cluster.clusterUniformBuffer);
      if (cluster.kind === 'texture') keys.push(cluster.view);
      else
        keys.push(cluster.lightDataBuffer, cluster.clusterGridBuffer, cluster.lightIndexListBuffer);
    }
    const viewLayout = graphTargets?.viewBindGroupLayout ?? pipelineState.viewBindGroupLayout;
    const layoutIdentity = graphTargets?.viewLayoutIdentity;
    if (layoutIdentity === undefined) keys.push(viewLayout);
    else keys.push(...layoutIdentity);
    if (graphTargets?.hiZ !== undefined || graphTargets?.ssrColor !== undefined)
      keys.push(
        graphTargets.hiZ ?? pipelineState.defaultWhiteTextureView,
        graphTargets.ssrColor ?? pipelineState.defaultWhiteTextureView,
      );
    if (graphTargets?.sceneDepthTexture !== undefined) keys.push(graphTargets.sceneDepthTexture);
    else if (graphTargets?.sceneDepth !== undefined) keys.push(graphTargets.sceneDepth);
    pushAtmosphereBindingResources(keys, pipelineState, graphTargets?.atmosphere, viewLayout);
    if (sky != null) keys.push(sky.skySh, sky.intensityBuffer, sky.brdfLutView);
    if (graphTargets?.planarReflection !== undefined)
      keys.push(planarBindingKey, graphTargets.planarReflection);
    if (graphTargets?.transmissionBackdrop !== undefined)
      keys.push(transmissionBindingKey, graphTargets.transmissionBackdrop);
    const slots = viewLayoutSlots(viewLayout);
    if (graphTargets?.forwardScreenSurface !== undefined)
      keys.push(forwardSurfaceBindingKey, graphTargets.forwardScreenSurface);
    const pushTexture = (binding: number, texture: TextureView) => {
      if (slots === undefined || slots.has(binding)) keys.push(texture);
    };
    const pushLightingKeys = () => {
      pushTexture(3, directional);
      keys.push(shadowSampler);
      pushTexture(5, point);
      keys.push(pipelineState.shadowParamsBuffer);
      if (internals.device.caps.storageBuffer)
        keys.push(pipelineState.surfaceMediumDepthSampler ?? pipelineState.defaultSampler);
      pushTexture(8, spot);
      if (extendedLightingResources !== undefined) {
        keys.push(extendedLightingResources.sampler, extendedLightingResources.cookieMatrixBuffer);
        pushTexture(11, extendedLightingResources.iesProfileTextureView);
        pushTexture(12, extendedLightingResources.cookieTextureView);
        pushTexture(13, extendedLightingResources.ltcLambertTextureView);
        pushTexture(14, extendedLightingResources.ltcGgxTextureView);
      } else if (projectorAvailable) {
        pushTexture(11, b11View);
        keys.push(b12Sampler);
      }
      if (!lowLimitCloudBindings) pushTexture(16, cloudShadowView);
      keys.push(pipelineState.viewLinearSampler ?? pipelineState.defaultSampler);
    };
    pushLightingKeys();
    return { keys, viewLayout };
  };
  const { keys, viewLayout } = captureViewBindingKey();
  if (readOnly) return findFromChain(frameState.viewBindGroupCache, keys, 'view-main') ?? null;
  requireViewBindingCurrent(current);
  return getOrCreateFromChain(
    frameState.viewBindGroupCache,
    keys,
    'view-main',
    () => {
      const sceneDepth = resolveSceneDepthView(internals.device, graphTargets);
      const entries = atmosphereBindings(pipelineState, graphTargets?.atmosphere, viewLayout);
      if (sceneDepth !== undefined) entries.push(bgView(1, sceneDepth));
      const slots = viewLayoutSlots(viewLayout);
      appendViewLightingEntries(entries, pipelineState, {
        storage: internals.device.caps.storageBuffer,
        extended: extendedLightingResources,
        projectorAvailable,
        shadowSampler,
        directional,
        point,
        spot,
        cloud: cloudShadowView,
        projector: b11View,
        projectorSampler: b12Sampler,
        linearSampler: pipelineState.viewLinearSampler ?? pipelineState.defaultSampler,
        forwardReflections: slots !== undefined,
        hiZ: graphTargets?.hiZ,
        ssrColor: graphTargets?.ssrColor,
      });
      const retainedEntries: BindGroupEntry[] = [
        ...entries,
        ...(sky == null ? [] : skyViewBindings(sky)),
        bgView(
          TRANSMISSION_BACKDROP_VIEW_SLOT,
          graphTargets?.transmissionBackdrop ?? pipelineState.defaultWhiteTextureView,
        ),
        ...planarReflectionViewEntries(
          pipelineState.viewUniformBuffer,
          graphTargets?.planarReflection,
          pipelineState.defaultWhiteTextureView,
        ),
        ...(graphTargets?.cluster === undefined ? [] : clusterViewBindings(graphTargets.cluster)),
        bgView(
          FORWARD_SCREEN_SURFACE_VIEW_SLOT,
          graphTargets?.forwardScreenSurface ?? pipelineState.defaultWhiteTextureView,
        ),
      ];
      const loadDirectDfg = directDfgViewReader(internals.device, internals.deviceScope);
      if (slots?.has(DIRECT_DFG_VIEW_SLOT))
        retainedEntries.push(directDfgViewBinding(loadDirectDfg()));
      const viewBindGroup = unwrapRhi(
        internals.device.createBindGroup({
          label: 'pbr-view-bg',
          layout: viewLayout,
          entries:
            slots === undefined
              ? entries
              : retainedEntries.filter(({ binding }) => slots.has(binding)),
        }),
      );
      requireViewBindingCurrent(current);
      retainViewGroup(viewBindGroup, viewLayout, retainedEntries, sky ?? undefined, loadDirectDfg);
      return viewBindGroup;
    },
    bindGroupCounts,
  );
}

/**
 * feat-20260704 M3/w18: per-frame bind-group cache resolution, extracted
 * verbatim from `recordFrame`. Walks the handle-identity WeakMap caches
 * (feat-20260531 M2 + feat-20260622 M3) to resolve or lazily create the view
 * (@group 0) and mesh (@group 2) bind groups. Raster groups may be null with no validated meshes; the Cluster
 * producer follows the accepted lighting topology independently. `bindGroupCounts` accounting +
 * cache maps are threaded through explicitly.
 *
 * @internal
 */
export function buildPerFrameBindGroups(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  pipelineState: PipelineState,
  hasValidated: boolean,
  bindGroupCounts: BindGroupCounts,
  graphTargets?: ViewBindGroupTargets & {
    readonly viewBindGroupLayout?: BindGroupLayout;
    readonly sceneDepth?: TextureView;
  },
  includeView = true,
  standardLighting?: StandardTopologyInputValue,
  current?: () => boolean,
): {
  viewBindGroup: BindGroup | null;
  meshBindGroup: BindGroup | null;
  clusterViewReady: boolean;
  hdrpClusterMembershipBindGroup: BindGroup | null;
} {
  requireViewBindingCurrent(current);
  const membershipLayout = pipelineState.hdrpClusterMembershipBindGroupLayout;
  const membership = frameState.hdrpClusterMembership;
  // The graph's Cluster producer also serves RenderFeature consumers and
  // warmup frames with no ordinary meshes. Its lifetime follows the accepted
  // lighting topology, not the ordinary raster validation count.
  const expectedHdrpBuffers =
    standardLighting?.kind === 'clustered'
      ? getOrCreateHdrpBuffers(
          internals,
          frameState.installedPipelineConfig?.clusterGrid,
          frameState.standardClusterTextureExtent,
        )
      : null;
  const hdrpClusterMembershipBindGroup =
    expectedHdrpBuffers?.kind === 'storage' &&
    membership?.clusterGridBuffer === expectedHdrpBuffers.clusterGridBuffer
      ? projectDeviceOwnedBindGroup(membership, internals.device, membershipLayout)
      : null;
  const needsView = hasValidated && includeView;
  const viewBindGroup = needsView
    ? buildViewBindGroup(
        internals,
        frameState,
        pipelineState,
        bindGroupCounts,
        { ...graphTargets, cluster: expectedHdrpBuffers ?? undefined },
        false,
        current,
      )
    : null;
  const viewReady = !needsView || viewBindGroup !== null;
  const meshBindGroup =
    hasValidated && viewReady
      ? meshSlotBindGroup(internals.device, frameState, pipelineState, bindGroupCounts, 0, current)
      : null;
  if (viewReady) requireViewBindingCurrent(current);
  return {
    viewBindGroup,
    meshBindGroup,
    clusterViewReady: viewReady && expectedHdrpBuffers !== null,
    hdrpClusterMembershipBindGroup,
  };
}

/** Capture exact original global mesh/Cluster cache leaves; later reads cannot create. */
export function captureGlobalMeshBindingsCurrent(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  pipeline: PipelineState,
  groups: ReturnType<typeof buildPerFrameBindGroups>,
  hdrp: HdrpBuffers | null,
): () => boolean {
  const buffer = meshSsboBuffer(pipeline.meshStorageBuffer, 0);
  const layout = pipeline.meshBindGroupLayout;
  const cache = frameState.meshBindGroupCache;
  const meshKeys = [layout, buffer];
  const member = frameState.hdrpClusterMembership;
  const membershipLayout = pipeline.hdrpClusterMembershipBindGroupLayout;
  return () =>
    frameState.meshBindGroupCache === cache &&
    meshSsboBuffer(pipeline.meshStorageBuffer, 0) === buffer &&
    pipeline.meshBindGroupLayout === layout &&
    findFromChain(cache, meshKeys, 'mesh') === groups.meshBindGroup &&
    frameState.hdrpClusterMembership === member &&
    pipeline.hdrpClusterMembershipBindGroupLayout === membershipLayout &&
    (hdrp === null || hdrpBuffersCurrent(internals, hdrp));
}

/**
 * The Standard topology a frame takes: storage-capable devices always keep the
 * Cluster ABI, others only when local lights exist. The one authority shared by
 * frame lighting and the Points/Lines lane.
 */
export function standardTopologyKind(
  storageBuffer: boolean,
  localLightCount: number,
): StandardTopologyInputValue['kind'] {
  return !storageBuffer && localLightCount === 0 ? 'no-local-lights' : 'clustered';
}

/**
 * feat-20260704 M3/w18: per-frame lighting preparation, extracted verbatim from
 * `recordFrame`. (1) pin the point + spot shadow snapshot lists onto frameState
 * for the shadow caster
 * pass closures + lazy-allocate the point-shadow cube_array atlas on first
 * non-empty frame (AC-09 zero-shadow zero-alloc). (3) derive the directional
 * fallback and the unified local-light corpus used by Standard Cluster.
 *
 * @internal
 */
export function prepareFrameLighting(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  lights: ViewLights,
  camera: CameraSnapshot | undefined,
  pipelineState?: Pick<
    PipelineState,
    | 'hdrpClusterMembershipPipeline'
    | 'hdrpClusterMembershipBindGroupLayout'
    | 'standardClusterAbi'
    | 'pbrPipelineLayout'
  >,
  renderables?: FrameList<RenderableSnapshot>,
  receiverDomain = renderables,
): Result<
  {
    light: DirectionalLightSnapshot;
    pointLights: ViewLights['point'];
    spotLights: ViewLights['spot'];
    rectLights: ViewLights['rect'];
    totalLightCount: number;
    standard: StandardTopologyInputValue;
  },
  RenderError
> {
  prepareFrameShadowSnapshots(internals, frameState, lights);

  const profile = frameState.cameraStandardProfile ?? internals.standardProfile;
  const directional = lights.directional;
  const directionalLight =
    profile?.contactShadows === false && directional && directional.contactShadowLength > 0
      ? { ...directional, contactShadowLength: 0 }
      : directional;
  const pointLights = lights.point;
  const spotLights = lights.spot;
  const rectLights = lights.rect;
  const light: DirectionalLightSnapshot = directionalLight ?? {
    kind: 'directional' as const,
    direction: vec3.create(0, -1, 0),
    color: vec3.create(0, 0, 0),
    intensity: 0,
    contactShadowLength: 0,
    sourceAngle: 0,
  };
  const totalLightCount =
    (directionalLight !== undefined ? 1 : 0) +
    (lights.additionalDirectional?.length ?? 0) +
    pointLights.length +
    spotLights.length +
    rectLights.length;
  const standard = prepareStandardLightingTopology(
    internals,
    frameState,
    lights,
    camera,
    directionalLight,
    pipelineState,
    renderables,
    receiverDomain,
  );
  if (!standard.ok) return standard;
  return ok({
    light,
    pointLights,
    spotLights,
    rectLights,
    totalLightCount,
    standard: standard.value,
  });
}

function prepareFrameShadowSnapshots(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  lights: ViewLights,
): void {
  // feat-20260621-merge-directionallightshadow-into-directionallight M3 / m3-t2:
  // the AC-04/AC-22 "shadow disabled by missing component" once-warn is gone.
  // After merging DirectionalLightShadow into DirectionalLight there is no
  // orphan-shadow / missing-companion configuration to warn about -- castShadow
  // defaults true on the single component, so the warn condition can never
  // arise. The error class + RuntimeErrorCode member have been removed in M4 (m4-t2).
  // feat-20260612-point-light-shadows-urp-hdrp M3 / T-M3-2 (plan-strategy §D-1):
  // project lights.pointShadow onto frameState so the URP point shadow caster
  // pass can read the snapshot list during graph execute. Lazy-allocate the
  // cube_array atlas on first non-empty frame; zero-shadow scenes never
  // touch the GPU here (AC-09). The snapshot list is stable for the
  // duration of recordFrame; its count is part of the typed topology key.
  frameState.pointShadowSnapshots = lights.pointShadow;
  // feat-20260625-spot-light-shadow-mapping M2 / w9 (D-2): pin the spot
  // snapshots for the spotShadowDepth caster pass closure. The spot atlas is
  // a graph-owned typed target, not a runtime ShadowAtlas, so graph compilation
  // owns the depth texture lifetime.
  frameState.spotShadowSnapshots = lights.spot;
  frameState.darkShadowViews = darkShadowViews(lights, frameState.darkShadowViews);
  if (lights.pointShadow.length > 0) {
    if (frameState.pointShadowAtlas === null) {
      const firstSnap = lights.pointShadow[0];
      const faceSize = firstSnap?.mapSize ?? SHADOW_ATLAS_DEFAULT_FACE_SIZE;
      frameState.pointShadowAtlas = new ShadowAtlas(internals.device, {
        faceSize,
        layers: SHADOW_ATLAS_DEFAULT_LAYERS,
      });
    }
    try {
      frameState.pointShadowAtlas.ensure();
    } catch (e) {
      if (
        e instanceof PointShadowAtlasUninitializedError ||
        e instanceof PointShadowAtlasBoundsViolationError
      ) {
        internals.errorRegistry.fire(e);
      } else {
        throw e;
      }
    }
  }
}

const EMPTY_LOCAL_LIGHT_WORK = projectLightSlotWork(Object.freeze([]));
const NO_DARK_VIEWS: ReadonlySet<number> = new Set();

/** Shadow views of dark lights; the previous sets are kept while unchanged. */
function darkShadowViews(
  lights: ViewLights,
  previous: RenderFrameState['darkShadowViews'],
): NonNullable<RenderFrameState['darkShadowViews']> {
  let point: Set<number> | undefined;
  for (const light of lights.point) {
    const layer = light.shadowAtlasLayer;
    if (layer === undefined || layer < 0 || !standardLocalLightEmitsNothing('point', light))
      continue;
    point ??= new Set();
    point.add(layer);
  }
  let spot: Set<number> | undefined;
  for (const light of lights.spot) {
    if (!light.castShadow || light.shadowAtlasTile < 0) continue;
    if (!standardLocalLightEmitsNothing('spot', light)) continue;
    spot ??= new Set();
    spot.add(light.shadowAtlasTile);
  }
  if (previous === undefined) return { point: point ?? NO_DARK_VIEWS, spot: spot ?? NO_DARK_VIEWS };
  const samePoint = sameMembers(previous.point, point);
  const sameSpot = sameMembers(previous.spot, spot);
  if (samePoint && sameSpot) return previous;
  return {
    point: samePoint ? previous.point : (point ?? NO_DARK_VIEWS),
    spot: sameSpot ? previous.spot : (spot ?? NO_DARK_VIEWS),
  };
}

function sameMembers(a: ReadonlySet<number>, b: ReadonlySet<number> | undefined): boolean {
  if (b === undefined) return a.size === 0;
  if (a.size !== b.size) return false;
  for (const value of b) if (!a.has(value)) return false;
  return true;
}

function standardScreenTransportDemand(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  camera: CameraSnapshot | undefined,
  directionalLight: DirectionalLightSnapshot | undefined,
  renderables?: FrameList<RenderableSnapshot>,
): boolean {
  const environment = frameState.environmentFrame?.source;
  if (
    !internals.device.caps.storageBuffer &&
    environment?.kind === 'atmosphere' &&
    !environment.atmosphere.backgroundOnly
  )
    return true;
  if ((frameState.cameraStandardProfile ?? internals.standardProfile)?.renderPath === 'deferred')
    return false;
  return (
    (directionalLight?.contactShadowLength ?? 0) > 0 ||
    (camera?.projectedDecals?.length ?? 0) > 0 ||
    hasCapsuleShadowDemand(renderables)
  );
}

/**
 * The Cluster's local lights for one view. Over the limit the Cluster keeps
 * the first lights in canonical order, drops the rest and warns once; within
 * it the roster passes through untouched. A camera-less view has none.
 */
function admitStandardLocalLights(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  lights: ViewLights,
  camera: CameraSnapshot | undefined,
  slotCapacity: number | undefined,
): {
  readonly work: ReturnType<typeof projectLightSlotWork>;
  readonly droppedLocalLights: number;
} {
  if (camera === undefined) return { work: EMPTY_LOCAL_LIGHT_WORK, droppedLocalLights: 0 };
  const admitted = clusterLocalLights(internals, lights, slotCapacity);
  warnStandardLocalLightCap(
    frameState,
    admitted,
    clusterLocalLightLimit(internals, lights, slotCapacity),
  );
  const published = lights.localLightPublication;
  if (
    admitted.dropped === 0 &&
    published !== undefined &&
    sameLocalLightSources(published.sources, lights)
  ) {
    const local = ablateLocalLights(published.work.local);
    return {
      work: local === published.work.local ? published.work : projectLightSlotWork(local),
      droppedLocalLights: 0,
    };
  }
  const kept =
    admitted.dropped === 0
      ? lights
      : { ...admitted.kept, additionalDirectional: lights.additionalDirectional ?? [] };
  return {
    work: projectLightSlotWork(ablateLocalLights(createStandardLocalLights(kept))),
    droppedLocalLights: admitted.dropped,
  };
}

function prepareStandardLightingTopology(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  lights: ViewLights,
  camera: CameraSnapshot | undefined,
  directionalLight: DirectionalLightSnapshot | undefined,
  pipelineState:
    | Pick<
        PipelineState,
        | 'hdrpClusterMembershipPipeline'
        | 'hdrpClusterMembershipBindGroupLayout'
        | 'standardClusterAbi'
        | 'pbrPipelineLayout'
      >
    | undefined,
  renderables?: FrameList<RenderableSnapshot>,
  receiverDomain = renderables,
): Result<StandardTopologyInputValue, RenderError> {
  const clusterGrid = frameState.installedPipelineConfig?.clusterGrid ?? DEFAULT_CLUSTER_GRID;
  const reflectedAbi = pipelineState?.standardClusterAbi ?? internals.standardClusterAbi;
  const lightCount = internals.standardProfile?.lightCount ?? DEFAULT_STANDARD_PROFILE.lightCount;
  const { work, droppedLocalLights } = admitStandardLocalLights(
    internals,
    frameState,
    lights,
    camera,
    reflectedAbi?.directLightSlot.capacity,
  );
  const local = work.local;
  const needsScreenTransport = standardScreenTransportDemand(
    internals,
    frameState,
    camera,
    directionalLight,
    renderables,
  );
  const requiresCluster =
    standardLightingPipelineDemand(
      camera !== undefined,
      lights,
      needsScreenTransport,
      internals.device,
      pipelineState?.pbrPipelineLayout,
      reflectedAbi !== undefined,
    ).lightingKind === 'clustered';
  if (requiresCluster && reflectedAbi === undefined) {
    return err(
      new StandardClusterTransportUnavailableError(
        local.length,
        'the published Standard PBR variant is missing compatible Cluster reflection',
      ),
    );
  }
  const viewCamera = camera ?? makeZeroCameraFallbackSnapshot();
  const profile = frameState.cameraStandardProfile ?? internals.standardProfile;
  const renderPath = profile?.renderPath ?? DEFAULT_STANDARD_PROFILE.renderPath;
  const deferredChannelProjection =
    camera !== undefined &&
    receiverDomain !== undefined &&
    renderPath === 'deferred' &&
    profile?.gbufferFormat !== 'default' &&
    profile?.deferredDirectionalShadowReceiver === 'projected'
      ? prepareDeferredLightingChannels(receiverDomain, local, directionalLight)
      : 0;
  const prepared = prepareStandardLighting(
    {
      directional: directionalLight,
      local,
      view: computeViewMatrix(viewCamera, mat4.create()),
      projection: computeProjectionMatrix(viewCamera, mat4.create()),
      near: viewCamera.near,
      far: viewCamera.far,
      grid: clusterGrid,
      lightCount,
      ...(droppedLocalLights === 0 ? {} : { droppedLocalLights }),
      renderPath,
      ...(deferredChannelProjection === 0 ? {} : { deferredChannelProjection }),
    },
    reflectedAbi?.directLightSlot.capacity,
    frameState.hdrpClusterBinScratch,
    stockClusterMembership(frameState, clusterGrid),
    work,
  );
  if (!prepared.ok) return prepared;
  if (camera !== undefined)
    warnStandardClusterEntryCap(
      frameState,
      prepared.value,
      prepared.value.layout.lightIndexListCapacity,
    );
  // Keep the published lighting layout resident when it can use the Cluster
  // transport. Screen AO has its own sampled binding on both backends.
  if (!requiresCluster) {
    return ok({ kind: 'no-local-lights', prepared: prepared.value });
  }
  const transport = selectStandardClusterTransport(
    {
      compute: internals.device.caps.compute,
      storageBuffer: internals.device.caps.storageBuffer,
      maxTextureDimension2D: internals.device.limits.maxTextureDimension2D,
      membershipPipelineReady:
        pipelineState !== undefined &&
        pipelineState.hdrpClusterMembershipPipeline !== null &&
        pipelineState.hdrpClusterMembershipBindGroupLayout !== null,
    },
    prepared.value,
    reflectedAbi,
  );
  if (!transport.ok) return transport;

  return ok({ kind: 'clustered', prepared: prepared.value, transport: transport.value });
}

type ModifierPayload = Uint8Array | TextureAsset;

function sameModifierBytes(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false;
  if (left.buffer === right.buffer && left.byteOffset === right.byteOffset) return true;
  for (let i = 0; i < left.length; i++) if (left[i] !== right[i]) return false;
  return true;
}

function sameModifierPayload(left: ModifierPayload, right: ModifierPayload): boolean {
  if (!('kind' in left)) return !('kind' in right) && sameModifierBytes(left, right);
  if (!('kind' in right)) return false;
  return (
    left.format === right.format &&
    left.colorSpace === right.colorSpace &&
    left.encoding === right.encoding &&
    left.shape.viewDimension === '2d' &&
    right.shape.viewDimension === '2d' &&
    left.shape.extent.width === right.shape.extent.width &&
    left.shape.extent.height === right.shape.extent.height &&
    left.mips.kind === right.mips.kind &&
    (left.mips.kind !== 'packed' ||
      (right.mips.kind === 'packed' && left.mips.levelCount === right.mips.levelCount)) &&
    sameModifierBytes(left.data, right.data)
  );
}

// Byte-identical immutable revisions share the resident upload without keeping their data alive.
export type { LightModifierVersion };

class LightModifierVersion extends WeakRef<ModifierPayload> {
  private digest?: number;

  contentDigest(payload: ModifierPayload): number {
    this.digest ??= fnv1a32('kind' in payload ? payload.data : payload);
    return this.digest;
  }

  constructor(
    payload: ModifierPayload,
    readonly id: number,
    readonly sample: number,
  ) {
    super(payload);
  }
}

const modifierIds = new WeakMap<ModifierPayload, number>();
let nextModifierId = 0;
// Keep a changing pair per physical IES/cookie lane available without retaining source bytes.
const RECENT_MODIFIERS = 2 * (COOKIE_SLICE_CAPACITY + IES_SLICE_CAPACITY);
function modifierVersion(
  recent: LightModifierVersion[],
  previous: LightModifierVersion | undefined,
  payload: ModifierPayload,
): LightModifierVersion {
  const id = modifierIds.get(payload);
  if (id !== undefined && previous?.id === id) return previous;
  return changedModifierVersion(recent, previous, payload, id);
}

function changedModifierVersion(
  recent: LightModifierVersion[],
  previous: LightModifierVersion | undefined,
  payload: ModifierPayload,
  id: number | undefined,
): LightModifierVersion {
  const cached = id === undefined ? undefined : recent[id % RECENT_MODIFIERS];
  const reusable = cached?.id === id ? cached : undefined;
  const bytes = 'kind' in payload ? payload.data : payload;
  const sample =
    reusable?.sample ??
    ((bytes[0] ?? 0) << 24) |
      ((bytes[Math.floor(bytes.length / 4)] ?? 0) << 16) |
      ((bytes[Math.floor(bytes.length / 2)] ?? 0) << 8) |
      (bytes[bytes.length - 1] ?? 0);
  const resident = previous?.sample === sample ? previous.deref() : undefined;
  if (
    previous !== undefined &&
    resident !== undefined &&
    (reusable === undefined ||
      reusable.contentDigest(payload) === previous.contentDigest(resident)) &&
    sameModifierPayload(resident, payload)
  ) {
    modifierIds.set(payload, previous.id);
    return previous;
  }
  if (reusable !== undefined) return reusable;
  const version = new LightModifierVersion(payload, id ?? ++nextModifierId, sample);
  if (id === undefined) modifierIds.set(payload, version.id);
  recent[version.id % RECENT_MODIFIERS] = version;
  return version;
}

/** Compare the submitted float values, including the sign of zero. NaNs are rewritten. */
function sameModifierMatrix(written: Float32Array | undefined, matrix: Float32Array): boolean {
  if (written?.length !== matrix.length) return false;
  for (let i = 0; i < matrix.length; i++) {
    const value = matrix[i];
    if (value !== written[i] || (value === 0 && !Object.is(value, written[i]))) return false;
  }
  return true;
}

let whiteLightTextureChain: Uint8Array | undefined;

/**
 * Upload authored light modifier payloads into the renderer-owned array
 * lanes: shared Point/Spot/Rect IES profiles, and the shared light-texture array fed by Spot
 * Cookies, Spot projectors, and RectAreaLight source textures. CPU-prepared
 * mip chains are written directly; block-compressed sources are resampled on
 * the GPU once per payload. A failed resample reports its error once and
 * leaves the slice white, so the light renders untextured.
 */
export function writeLightModifierTextures(
  internals: RenderSystemInternals,
  pipelineState: PipelineState,
  lights: Pick<ViewLights, 'point' | 'spot' | 'rect'>,
  frameState?: RenderFrameState,
): void {
  const iesTexture = pipelineState.iesProfileTexture;
  const cookieTexture = pipelineState.cookieTexture;
  const cookieMatrixBuffer = pipelineState.cookieMatrixBuffer;
  if (iesTexture === undefined && cookieTexture === undefined && cookieMatrixBuffer === undefined)
    return;
  let state = pipelineState.spotModifierUploadState;
  if (state === undefined) {
    state = { ies: new Map(), cookie: new Map(), cookieMatrix: new Map() };
    pipelineState.spotModifierUploadState = state;
  } else if (state.cookieMatrix === undefined) {
    state = { ...state, cookieMatrix: new Map() };
    pipelineState.spotModifierUploadState = state;
  }
  const uploadState = state;
  uploadState.recent ??= [];
  const recent = uploadState.recent;
  const uploadSource = (slice: number, source: LightTextureSource, texture: Texture): void => {
    const payload = source.kind === 'mip-chain' ? source.data : source.asset;
    const previous = uploadState.cookie.get(slice);
    const version = modifierVersion(recent, previous, payload);
    if (
      version === previous ||
      frameState?.pendingLightTextureResamples?.some((pending) => pending.slice === slice)
    )
      return;
    let chain: Uint8Array;
    if (source.kind === 'mip-chain') {
      if (source.data.byteLength !== COOKIE_SLICE_MIP_CHAIN_BYTES) return;
      chain = source.data;
    } else {
      const resampled = prepareLightTextureSliceResample({
        device: internals.device,
        factory: internals.immediateShaderModuleFactory ?? internals.shaderModuleFactory,
        programs: {
          compute: publishedFeatureShaderEntry(
            internals,
            LIGHT_TEXTURE_RESAMPLE_COMPUTE_IDENTIFIER,
          ),
          fragment: publishedFeatureShaderEntry(
            internals,
            LIGHT_TEXTURE_RESAMPLE_FRAGMENT_IDENTIFIER,
          ),
        },
        target: texture,
        slice,
        asset: source.asset,
      });
      if (resampled.ok && frameState !== undefined) {
        frameState.pendingLightTextureResamples ??= [];
        frameState.pendingLightTextureResamples.push({
          slice,
          work: resampled.value,
          onSubmitted: () => uploadState.cookie.set(slice, version),
        });
        return;
      }
      if (resampled.ok) resampled.value.discard();
      internals.errorRegistry.fire(
        resampled.ok
          ? RhiError.runtimeFailure(
              'GPU resampling work is attached to a Renderer-owned frame graph',
              'queue the prepared result on the active RenderFrameState before recording',
            )
          : resampled.error,
      );
      whiteLightTextureChain ??= new Uint8Array(COOKIE_SLICE_MIP_CHAIN_BYTES).fill(255);
      chain = whiteLightTextureChain;
    }
    unwrapRhi(writeCookieSliceMipChain(internals.device, texture, slice, chain));
    uploadState.cookie.set(slice, version);
  };
  const uploadLightTexture = (
    slice: number | undefined,
    source: LightTextureSource | undefined,
    matrix?: Float32Array,
  ): void => {
    if (slice !== undefined && source !== undefined && cookieTexture)
      uploadSource(slice, source, cookieTexture);
    if (slice !== undefined && matrix !== undefined && cookieMatrixBuffer) {
      const written = uploadState.cookieMatrix.get(slice);
      if (!sameModifierMatrix(written, matrix)) {
        unwrapRhi(
          internals.device.queue.writeBuffer(
            cookieMatrixBuffer,
            slice * 16 * Float32Array.BYTES_PER_ELEMENT,
            matrix,
          ),
        );
        if (written?.length === matrix.length) written.set(matrix);
        else uploadState.cookieMatrix.set(slice, matrix.slice());
      }
    }
  };
  let uploadedIesSlices = 0;
  let otherIesSlices: Set<number> | undefined;
  const uploadIes = ({
    iesProfileSlice: slice,
    iesProfileData: data,
  }: IesProfileSnapshot): void => {
    if (slice === undefined || data === undefined || !iesTexture) return;
    // Extracted IES slices occupy 32 lanes. Out-of-range input still reaches device validation.
    const bit =
      Number.isInteger(slice) && slice >= 0 && slice < Math.min(32, IES_SLICE_CAPACITY)
        ? 1 << slice
        : 0;
    if (bit === 0) {
      otherIesSlices ??= new Set();
      if (otherIesSlices.has(slice)) return;
      otherIesSlices.add(slice);
    } else {
      if ((uploadedIesSlices & bit) !== 0) return;
      uploadedIesSlices |= bit;
    }
    if (data.byteLength !== IES_SLICE_WIDTH * IES_SLICE_HEIGHT * 2) return;
    const previous = uploadState.ies.get(slice);
    const version = modifierVersion(recent, previous, data);
    if (version === previous) return;
    unwrapRhi(
      internals.device.queue.writeTexture(
        { texture: iesTexture, mipLevel: 0, origin: { x: 0, y: 0, z: slice } },
        data,
        { offset: 0, bytesPerRow: IES_SLICE_WIDTH * 2, rowsPerImage: IES_SLICE_HEIGHT },
        { width: IES_SLICE_WIDTH, height: IES_SLICE_HEIGHT, depthOrArrayLayers: 1 },
      ),
    );
    uploadState.ies.set(slice, version);
  };
  for (const point of lights.point) uploadIes(point);
  for (const spot of lights.spot) {
    uploadIes(spot);
    // Cookie and projector keep distinct shader projections (cookieMatrices
    // vs View.spotLightViewProj); only the texture transport is shared, and
    // the direct-light metadata selects the one in use.
    uploadLightTexture(spot.cookieSlice, spot.cookieSource, spot.cookieMatrix);
    uploadLightTexture(spot.projectorSlice, spot.projectorSource, spot.projectorMatrix);
  }
  for (const rect of lights.rect) {
    uploadIes(rect);
    uploadLightTexture(rect.cookieSlice, rect.cookieSource);
  }
}

const SHADOW_PARAMS_SCRATCH = new Float32Array(
  SHADOW_PARAMS_BYTES / Float32Array.BYTES_PER_ELEMENT,
);

/** Write a complete point/spot shadow block when its buffer or extracted light roster changes. */
export function writeShadowParamsBuffer(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  pipelineState: PipelineState,
): void {
  const written = frameState.shadowParamsSource;
  if (
    written !== undefined &&
    written.buffer === pipelineState.shadowParamsBuffer &&
    written.point === frameState.pointShadowSnapshots &&
    written.spot === frameState.spotShadowSnapshots
  )
    return;
  const shadowParamsArr = SHADOW_PARAMS_SCRATCH;
  shadowParamsArr.fill(0);
  for (const ps of frameState.pointShadowSnapshots) {
    if (ps === undefined) continue;
    const layer = ps.shadowAtlasLayer;
    if (layer < 0 || layer >= 4) continue;
    const base = layer * 4;
    shadowParamsArr[base] = ps.nearPlane;
    shadowParamsArr[base + 1] = ps.farPlane;
    shadowParamsArr[base + 2] = ps.depthBias;
    // normalBias is authored in cube texels; one texel of a 90-degree face
    // spans 2 / mapSize world units per unit of light distance.
    shadowParamsArr[base + 3] =
      ps.shadowBiasMode === 1 ? ps.normalBias : (ps.normalBias * 2) / Math.max(ps.mapSize, 1);
    shadowParamsArr.set(ps.position, 48 + base);
    shadowParamsArr[51 + base] = 0;
    shadowParamsArr[16 + base] = ps.pcfKernelSize ?? 3;
    shadowParamsArr[17 + base] = ps.shadowBiasMode ?? 0;
    shadowParamsArr[18 + base] = ps.shadowIntensity ?? 1;
    shadowParamsArr[19 + base] = ps.shadowFilter ?? 6;
  }
  for (const spot of frameState.spotShadowSnapshots) {
    const layer = spot.shadowAtlasTile;
    if (layer < 0 || layer >= 4) continue;
    const base = 32 + layer * 4;
    shadowParamsArr[base] = spot.pcfKernelSize ?? 3;
    shadowParamsArr[base + 1] = spot.shadowBiasMode ?? 0;
    shadowParamsArr[base + 2] = spot.shadowFilter ?? 6;
    shadowParamsArr[base + 3] = spot.shadowMapAspect ?? 1;
  }
  const shadowParamsWriteRes = internals.device.queue.writeBuffer(
    pipelineState.shadowParamsBuffer,
    0,
    shadowParamsArr,
  );
  if (!shadowParamsWriteRes.ok) {
    delete frameState.shadowParamsSource;
    internals.errorRegistry.fire(shadowParamsWriteRes.error);
    return;
  }
  frameState.shadowParamsSource = {
    buffer: pipelineState.shadowParamsBuffer,
    point: frameState.pointShadowSnapshots,
    spot: frameState.spotShadowSnapshots,
  };
}

/**
 * feat-20260704 M3/w18: zero-light standard-material once-warn, extracted
 * verbatim from `recordFrame`.
 *
 * feat-20260520-skylight-ibl-cubemap M4 / t27 (AC-10): fires once per
 * RendererState lifetime when the 0-light three-condition conjunction holds — no
 * Skylight, 0 direct light (totalLightCount === 0), AND at least one builtin
 * standard/PBR material (which renders black with no light). Custom shaders
 * own their lighting contract and cannot be classified by this generic
 * diagnostic.
 *
 * @internal
 */
export function warnZeroLightStandard(
  frameState: Pick<RenderFrameState, 'warnedZeroLightStandard'>,
  renderables: FrameList<RenderableSnapshot>,
  skylight: SkylightSnapshot | undefined,
  totalLightCount: number,
): void {
  if (skylight !== undefined || totalLightCount !== 0 || frameState.warnedZeroLightStandard) return;
  if (hasLitRasterDemand(renderables)) {
    frameState.warnedZeroLightStandard = true;
    console.warn(
      '[forgeax] standard material renders black with 0 lights of every type (no Skylight, and directional + point + spot all empty); spawn at least one light (Skylight, DirectionalLight, PointLight, or SpotLight) or switch material to an unlit shader (Materials.unlit(...)). See AGENTS.md section Breaking changes 2026-05-19.',
    );
  }
}

/** Read the admitted source domain; no observation of inactive retained rows. */
function hasLitRasterDemand(renderables: FrameList<RenderableSnapshot>): boolean {
  for (const row of rasterRowsOf(renderables))
    if (hasRasterDemand(row) && isLitMaterialSnapshot(row.material.snapshot)) return true;
  return false;
}

/** A failed slot-range write: the RHI cause, or the slot range the queue rejected. */
export interface LightTableWriteFailure {
  readonly code: string;
  readonly expected: string;
  readonly hint: string;
  readonly detail?: unknown;
}

/** Packed DirectLightSlot records for a storage Cluster bundle; uploads changed slot runs only. */
export class LightTable {
  private readonly sources: (DirectLightSnapshot | undefined)[] = [];
  private readonly projector: (boolean | undefined)[] = [];
  private readonly channelMappings: Uint32Array;
  private readonly projectedShadows: Uint8Array;
  private readonly written: Uint8Array;
  private readonly words: Uint32Array;
  private readonly writer: DirectLightSlotWriter;
  private packedSlots = 0;
  uploadedBytes = 0;

  constructor(
    private readonly device: RhiDevice,
    private readonly buffer: Buffer,
    private readonly layout: ReflectedDirectLightSlotLayout,
  ) {
    this.written = new Uint8Array(layout.capacity);
    this.channelMappings = new Uint32Array(layout.capacity);
    this.projectedShadows = new Uint8Array(layout.capacity);
    this.words = new Uint32Array(layout.capacity * layout.floatCount);
    this.writer = new DirectLightSlotWriter(layout);
  }

  write(
    local: readonly { readonly source?: DirectLightSnapshot | undefined }[],
    projectorSlot: number | undefined,
    channelMapping = 0,
    projectedShadows?: Uint8Array,
  ): Result<void, LightTableWriteFailure> {
    this.uploadedBytes = 0;
    this.packedSlots = 0;
    if (local.length > this.layout.capacity)
      return err({
        code: 'limit-exceeded',
        expected: 'local lights fit the reflected storage table',
        hint: 'admit lights within the reflected direct light capacity',
        detail: { count: local.length, capacity: this.layout.capacity },
      });
    if (this.sources.length > local.length) this.sources.length = local.length;
    let first = -1;
    for (let slot = 0; slot < local.length; slot += 1) {
      const source = local[slot]?.source;
      const selected = projectorSlot === undefined ? undefined : projectorSlot === slot;
      const projectedChannel = projectedShadows?.[slot] ?? 0;
      if (source === undefined) {
        this.sources[slot] = undefined;
      } else if (
        this.sources[slot] !== source ||
        this.projector[slot] !== selected ||
        this.channelMappings[slot] !== channelMapping ||
        this.projectedShadows[slot] !== projectedChannel
      ) {
        this.writer.write(source, selected, channelMapping, projectedChannel);
        this.packedSlots++;
        if (this.writer.copyChanged(this.words, slot * this.layout.floatCount))
          this.written[slot] = 0;
        this.sources[slot] = source;
        this.projector[slot] = selected;
        this.channelMappings[slot] = channelMapping;
        this.projectedShadows[slot] = projectedChannel;
      }
      if (source !== undefined && this.written[slot] !== 1) {
        if (first < 0) first = slot;
        continue;
      }
      if (first >= 0) {
        const written = this.upload(first, slot);
        if (!written.ok) return written;
        first = -1;
      }
    }
    return first >= 0 ? this.upload(first, local.length) : ok(undefined);
  }

  inspect(): { readonly packedSlots: number; readonly uploadedBytes: number } {
    return Object.freeze({ packedSlots: this.packedSlots, uploadedBytes: this.uploadedBytes });
  }

  private upload(first: number, end: number): Result<void, LightTableWriteFailure> {
    const written = this.device.queue.writeBuffer(
      this.buffer,
      first * this.layout.byteSize,
      this.words,
      first * this.layout.floatCount,
      (end - first) * this.layout.floatCount,
    );
    if (!written.ok) {
      for (let slot = first; slot < end; slot += 1) {
        this.sources[slot] = undefined;
        this.written[slot] = 0;
      }
      return err(written.error);
    }
    this.written.fill(1, first, end);
    this.uploadedBytes += (end - first) * this.layout.byteSize;
    return ok(undefined);
  }
}

const LIGHT_TABLES = new WeakMap<object, LightTable>();

/** The light table of a storage bundle; a replaced bundle starts a fresh table. */
export function lightTableOf(
  internals: RenderSystemInternals,
  buffers: Extract<NonNullable<ReturnType<typeof getOrCreateHdrpBuffers>>, { kind: 'storage' }>,
  layout: ReflectedDirectLightSlotLayout,
): LightTable {
  return getOrInit(
    LIGHT_TABLES,
    buffers,
    () => new LightTable(internals.device, buffers.lightDataBuffer, layout),
  );
}

function captureClusterTableWork(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  camera: CameraSnapshot,
  input: {
    readonly clusterTransportGeneration: number;
    readonly clusterUsedRows?: number;
    readonly clusterRowBytes?: number;
    readonly transport: 'storage-buffer' | 'cpu-texture';
    readonly scope: 'light-data-buffer' | 'cluster-texture-host-regions';
    readonly packedLightSlots: number;
    readonly acceptedWriteBytes: number;
    readonly writeSucceeded: boolean;
    readonly errorCode?: string;
  },
): void {
  const capture = frameState.standardClusterWorkConformance;
  const installed = frameState.compiledFrameGraph;
  if (capture === undefined || !capture.enabled || installed == null) return;
  captureClusterWorkSample(capture, {
    frameNumber: frameState.frameNumber,
    viewEntityKey: camera.entityKey ?? 0,
    deviceGeneration: internals.deviceScope?.generation ?? 0,
    graphGeneration: installed.targets.graphGeneration,
    ...input,
  });
}

interface ClusterWriteResources {
  readonly hdrpBuffers: HdrpBuffers;
  readonly reflectedAbi: StandardClusterReflectedAbi;
  readonly gpuMembership: boolean;
}

function clusterUnavailable(
  lightCount: number,
  reason: string,
): Result<never, StandardClusterTransportUnavailableError> {
  return err(new StandardClusterTransportUnavailableError(lightCount, reason));
}

function resolveClusterWriteResources(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  prepared: PreparedStandardLighting,
  transport: StandardClusterTransport,
  gpuMembershipPipelineReady: boolean,
  membershipBindGroupLayout: BindGroupLayout | null,
  pipelineState: PipelineState | undefined,
): Result<ClusterWriteResources, RenderError> {
  const lightCount = prepared.local.length;
  const reflectedAbi = pipelineState?.standardClusterAbi ?? internals.standardClusterAbi;
  if (reflectedAbi === undefined)
    return clusterUnavailable(
      lightCount,
      'the published Standard PBR variant is missing compatible Cluster reflection',
    );
  const gpuMembership = transport.producer === 'gpu';
  if (gpuMembership && (!gpuMembershipPipelineReady || membershipBindGroupLayout === null))
    return clusterUnavailable(
      lightCount,
      'the selected GPU Cluster producer requires a ready membership pipeline and bind-group layout',
    );
  const hdrpBuffers = getOrCreateHdrpBuffers(
    internals,
    prepared.layout.grid,
    frameState.standardClusterTextureExtent,
  );
  if (hdrpBuffers === null)
    return clusterUnavailable(
      lightCount,
      'the selected Standard Cluster transport could not allocate its persistent buffers',
    );
  const existingMembership = projectDeviceOwnedBindGroup(
    frameState.hdrpClusterMembership,
    internals.device,
    membershipBindGroupLayout,
  );
  const membershipMatchesBuffers =
    existingMembership !== null &&
    hdrpBuffers.kind === 'storage' &&
    frameState.hdrpClusterMembership?.clusterGridBuffer === hdrpBuffers.clusterGridBuffer;
  if (!membershipMatchesBuffers) frameState.hdrpClusterMembership = null;
  if (
    gpuMembership &&
    hdrpBuffers.kind === 'storage' &&
    membershipBindGroupLayout !== null &&
    frameState.hdrpClusterMembership === null
  ) {
    const bindGroup = createHdrpClusterMembershipBindGroup(
      internals,
      hdrpBuffers,
      membershipBindGroupLayout,
    );
    if (bindGroup === null)
      return clusterUnavailable(
        lightCount,
        'the selected GPU Cluster producer could not create its membership bind group',
      );
    frameState.hdrpClusterMembership = {
      device: internals.device,
      layout: membershipBindGroupLayout,
      bindGroup,
      clusterGridBuffer: hdrpBuffers.clusterGridBuffer,
    };
  }
  return ok({ hdrpBuffers, reflectedAbi, gpuMembership });
}

function buildClusterUniformPayload(
  frameState: RenderFrameState,
  internals: RenderSystemInternals,
  camera: CameraSnapshot,
  prepared: PreparedStandardLighting,
  hdrpBuffers: HdrpBuffers,
  reflectedAbi: StandardClusterReflectedAbi,
): Uint8Array {
  const clusterSsaoConfig = frameState.installedPipelineConfig?.ambientOcclusion;
  const clusterSsaoIntensity =
    !forwardPrepassDisabled(frameState.cameraStandardProfile ?? internals.standardProfile) &&
    ssaoUsesLighting(clusterSsaoConfig)
      ? (clusterSsaoConfig?.intensity ?? 1.0)
      : 0;
  return new Uint8Array(
    packClusterUniform({
      grid: prepared.layout.grid,
      near: camera.near,
      far: camera.far,
      ssaoIntensity: clusterSsaoIntensity,
      lightCount: prepared.membershipLightCount,
      directionalLightCount: prepared.local.length - prepared.membershipLightCount,
      ...(frameState.standardClusterTextureExtent?.screen === undefined
        ? {}
        : { screen: frameState.standardClusterTextureExtent.screen }),
      reflectedAbi,
      ...(hdrpBuffers.kind === 'texture'
        ? {
            textureAddressing: {
              width: hdrpBuffers.layout.width,
              gridOffset: hdrpBuffers.layout.gridOffset,
              indexOffset: hdrpBuffers.layout.indexOffset,
            },
          }
        : {}),
      clusterGridStrideU32: prepared.layout.clusterGridStrideU32,
      clusterGridCountWordOffsetU32: prepared.layout.clusterGridCountWordOffsetU32,
    }),
  );
}

function projectedShadowChannels(
  frameState: RenderFrameState,
  prepared: PreparedStandardLighting,
): Uint8Array | undefined {
  const receiver = currentForwardShadowReceiver(frameState);
  if (receiver?.mode !== 'screen' || receiver.punctual === undefined) return;
  const plan = forwardPunctualShadowPlan(prepared, receiver.directional !== false, receiver);
  return plan.kind === 'projected' ? plan.channels : undefined;
}

/**
 * Write the one prepared Standard Cluster payload into the persistent buffers.
 * Membership has already been derived by `prepareFrameLighting`; this function
 * only packs/uploads that immutable result and never re-runs the binner.
 *
 * @internal
 */
export function writeHdrpClusterAndSsaoBuffers(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  camera: CameraSnapshot,
  prepared: PreparedStandardLighting,
  transport: StandardClusterTransport,
  profilePhase?: RecordProfileRunner,
  gpuMembershipPipelineReady = false,
  membershipBindGroupLayout: BindGroupLayout | null = null,
  projectorLightSlotIndex?: number,
  pipelineState?: PipelineState,
): Result<void, RenderError> {
  const clusterUnavailable = (reason: string) =>
    err(new StandardClusterTransportUnavailableError(prepared.local.length, reason));
  const resources = resolveClusterWriteResources(
    internals,
    frameState,
    prepared,
    transport,
    gpuMembershipPipelineReady,
    membershipBindGroupLayout,
    pipelineState,
  );
  if (!resources.ok) return resources;
  const { hdrpBuffers, reflectedAbi, gpuMembership } = resources.value;
  const work = lightSlotWorkOf(prepared);
  if (pipelineState !== undefined && (work.point.length || work.spot.length || work.rect.length))
    writeLightModifierTextures(internals, pipelineState, work, frameState);
  if (!work.complete)
    return clusterUnavailable('the prepared Standard Cluster payload could not be materialized');
  const channelMapping = (prepared.deferredChannelProjection ?? 0) & DEFERRED_CHANNEL_MAPPING_MASK;
  const clusterUniformPayload = buildClusterUniformPayload(
    frameState,
    internals,
    camera,
    prepared,
    hdrpBuffers,
    reflectedAbi,
  );
  return runRecordProfilePhase(
    profilePhase,
    'record/scene-state/hdrp-cluster/buffer-upload',
    (): Result<void, RenderError> => {
      if (hdrpBuffers.kind === 'texture') {
        const membership = hdrpBuffers.table.prepareMembership(prepared);
        const upload = hdrpBuffers.table.write({
          device: internals.device,
          texture: hdrpBuffers.texture,
          layout: hdrpBuffers.layout,
          local: prepared.local,
          projectorSlot: projectorLightSlotIndex,
          channelMapping,
          clusterGrid: membership.grid,
          lightIndices: membership.indices,
          lightIndexCount: membership.indices.length,
        });
        if (frameState.standardClusterWorkConformance?.enabled) {
          const tableInspection = hdrpBuffers.table.inspect();
          captureClusterTableWork(internals, frameState, camera, {
            clusterTransportGeneration: hdrpBuffers.clusterTransportGeneration,
            clusterUsedRows: tableInspection.usedRows,
            clusterRowBytes: tableInspection.rowBytes,
            transport: 'cpu-texture',
            scope: 'cluster-texture-host-regions',
            packedLightSlots: tableInspection.packedLightSlots,
            acceptedWriteBytes: tableInspection.uploadedBytes,
            writeSucceeded: upload.ok,
            ...(!upload.ok ? { errorCode: upload.error.code } : {}),
          });
        }
        if (!upload.ok) return err(mapClusterUploadFailure('integer-texture', upload.error));
      } else {
        const lightTable = lightTableOf(internals, hdrpBuffers, reflectedAbi.directLightSlot);
        const lightDataUpload = lightTable.write(
          prepared.local,
          projectorLightSlotIndex,
          channelMapping,
          projectedShadowChannels(frameState, prepared),
        );
        if (frameState.standardClusterWorkConformance?.enabled) {
          const tableInspection = lightTable.inspect();
          captureClusterTableWork(internals, frameState, camera, {
            clusterTransportGeneration: hdrpBuffers.clusterTransportGeneration,
            transport: 'storage-buffer',
            scope: 'light-data-buffer',
            packedLightSlots: tableInspection.packedSlots,
            acceptedWriteBytes: tableInspection.uploadedBytes,
            writeSucceeded: lightDataUpload.ok,
            ...(!lightDataUpload.ok ? { errorCode: lightDataUpload.error.code } : {}),
          });
        }
        if (!lightDataUpload.ok)
          return err(mapClusterUploadFailure('light-data', lightDataUpload.error));
        const membership = hdrpBuffers.membership.write(
          internals.device.queue,
          hdrpBuffers,
          prepared,
          gpuMembership,
        );
        if (!membership.ok)
          return err(mapClusterUploadFailure(membership.error.product, membership.error.error));
      }
      const clusterUniformUpload = internals.device.queue.writeBuffer(
        hdrpBuffers.clusterUniformBuffer,
        0,
        clusterUniformPayload,
      );
      return clusterUniformUpload.ok
        ? ok(undefined)
        : err(mapClusterUploadFailure('cluster-uniform', clusterUniformUpload.error));
    },
  );
}

/**
 * feat-20260704 M3/w18: resolve `tonemapActive` + `skyboxActive` for this
 * frame, extracted verbatim from `recordFrame`.
 *
 * feat-20260519-tonemap-reinhard-mvp: tonemap is active when the camera carries
 * `tonemap !== 'none'` (routes geometry into the HDR offscreen target + a
 * fullscreen tonemap pass). feat-20260531-skybox-env-background M2 / w9: skybox
 * is active only when a SkyboxBackground entity is present AND tonemap is active
 * (hdrColor is only allocated on the tonemap path). M3 / w20: once-warn when
 * tonemap is 'none' but a skybox exists (config issue, not resource-timing —
 * no structured error). M3 / w18: skybox degrades to clear-colour for a frame
 * while its cubemap view is not yet resident (lazy equirect projection pending
 * / failed; the lazy trigger owns the fire-once-on-failed error).
 *
 * @internal
 */
export function resolveSkyboxActive(
  internals: RenderSystemInternals,
  frameState: RenderFrameState,
  camera: CameraSnapshot,
  skybox: SkyboxSnapshot | undefined,
  world: RenderResourceScope,
): { tonemapActive: boolean; skyboxActive: boolean } {
  const tonemapActive = camera.tonemap !== 'none' || standardBloomAdmitted(camera);
  let skyboxActive = skybox !== undefined && tonemapActive;
  // feat-20260531-skybox-env-background M3 / w20: once-warn when camera
  // tonemap is 'none' but a SkyboxBackground entity exists. The skybox
  // pass requires the HDR render target allocated by the tonemap path;
  // without it the skybox is skipped for this frame. This is a config
  // issue, not a resource-timing issue -- don't fire a structured error
  // (plan-strategy D-2 NOTE, charter P3 non-silent).
  if (skybox !== undefined && !tonemapActive && !frameState.warnedSkyboxTonemapNone) {
    frameState.warnedSkyboxTonemapNone = true;
    console.warn(
      '[forgeax] SkyboxBackground: skybox requires tonemap active (camera.tonemap !== "none") to write HDR target. The skybox pass will be skipped for this frame.',
    );
  }
  // feat-20260531-skybox-env-background M3 / w18: degradation when cubemap
  // GPU view is not ready. getCubemapGpuView returns undefined if the
  // equirect-to-cube upload has not completed yet.
  if (skybox !== undefined && tonemapActive) {
    const featureSource = skybox.featureEnvironment;
    const cubemapView = featureSource
      ? internals.viewOwner?.preparedResolver.gpuWork.resolveTextureCube(
          featureSource.feature,
          featureSource.sky,
        )
      : internals.gpuStore.getCubemapGpuView(
          skybox.equirectHandle as AssetHandle<'equirect'>,
          world,
        );
    if (cubemapView === undefined) {
      // The skybox reuses the Skylight's equirect handle; the cubemap
      // projection is driven lazily by the single trigger in `driveLazy
      // EquirectProjection` above (it owns the fire-and-forget launch AND the
      // fire-once-on-failed structured error). While the projection is
      // pending or has failed the cube view is not resident, so the skybox
      // pass degrades to the clear-colour background for this frame
      // (charter P3: it activates once the shared projection flips to
      // 'ready'). No error is fired here -- 'pending' is a normal transition
      // (firing per frame would flood the channel), and 'failed' is reported
      // once by the lazy trigger. (feat-20260630 M3 / w18.)
      skyboxActive = false;
    }
  }
  return { tonemapActive, skyboxActive };
}

/** Color and shadow direct draws share physical-page identity and the same fixed ABI window. */
export function meshSlotBindGroup(
  device: RhiDevice,
  frameState: RenderFrameState,
  pipelineState: PipelineState,
  bindGroupCounts: BindGroupCounts,
  byteOffset: number,
  current?: () => boolean,
): BindGroup {
  requireViewBindingCurrent(current);
  return meshBufferBindGroup(
    device,
    frameState,
    pipelineState,
    bindGroupCounts,
    meshSsboBuffer(pipelineState.meshStorageBuffer, byteOffset),
    current,
  );
}

/** Bind the physical buffer selected together with the draw's page-local offset. */
export function meshBufferBindGroup(
  device: RhiDevice,
  frameState: RenderFrameState,
  pipelineState: PipelineState,
  bindGroupCounts: BindGroupCounts,
  buffer: Buffer,
  current?: () => boolean,
): BindGroup {
  const bindings = bindGroupChainLeaf2(
    frameState.meshBindGroupCache,
    pipelineState.meshBindGroupLayout,
    buffer,
  );
  const cached = bindings.get('mesh');
  if (cached !== undefined) return cached;
  const group = unwrapRhi(
    createPrimitiveBindGroup(device, {
      label: 'pbr-mesh-bg',
      layout: pipelineState.meshBindGroupLayout,
      entries: [
        bgBuf(
          0,
          buffer,
          0,
          device.caps.storageBuffer ? MESH_PER_ENTITY_STRIDE : MESH_UBO_FULL_ARRAY_BYTES,
        ),
      ],
    }),
  );
  requireViewBindingCurrent(current);
  return rememberBindGroup(bindings, 'mesh', group, bindGroupCounts);
}
