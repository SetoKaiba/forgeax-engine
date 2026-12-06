import {
  beginScheduleWork,
  type EntityHandle,
  hasScheduleRunObservers,
  type World,
} from '@forgeax/engine-ecs';
import { err } from '@forgeax/engine-rhi';
import { type AssetHandle, ok, type TextureAsset } from '@forgeax/engine-types';
import type { ExtractedCloudLayer } from '../cloud/extract';
import {
  createCloudFeatureFrameContext,
  createCloudFeatureView,
} from '../cloud/reconstruction/frame-context';
import { materialUsesDirectDfgLut } from '../device/direct-dfg-lut';
import {
  RenderFeatureInputUnavailableError,
  type RenderFeatureInputUnavailableReason,
} from '../errors/render';
import type { RenderFeatureFrameInput, RenderFeatureHost } from '../features/host';
import { MOTION_BLUR_FEATURE_IDENTITY } from '../features/motion-blur/motion-blur-execution';
import type { MotionBlurFeatureInput } from '../features/motion-blur/motion-blur-feature';
import { planMotionBlurFrame } from '../features/motion-blur/motion-blur-runtime';
import { createPreparedResolver } from '../features/prepared-resolver';
import { featureUsesSurfaceData } from '../features/surface-data-usage';
import { withStandardPresentationTarget } from '../features/targets';
import { renderFeatureViewIdentity } from '../features/view';
import type { SkylightBindGroupResources } from '../ibl/skylight-bind-group';
import {
  type MaterialResource,
  ownedMaterialPassDeclaration,
  ownedMaterialRasterFlags,
} from '../material-resource';
import type { StandardProfile } from '../pipeline/standard-profile';
import { type RenderResourceScope, renderTime } from '../publication/resource-scope';
import { leanLightingFrame } from '../record/directional-shadow-simple';
import { resolveFrameMaterials } from '../record/frame-admission';
import { resolveMaterialSkylight } from '../record/main-pass-material';
import { matchesRecordMode } from '../record/material-pass-selection';
import type { PipelineState } from '../record/render-context';
import { cloudShadowProjectionFor } from '../record/view-topology';
import type { CameraSnapshot } from '../render-contract';
import type {
  DispatchEntry,
  ExtractedFrame,
  MaterialSnapshot,
  RenderableSnapshot,
} from '../render-system-extract';
import { featureCameraSelection } from '../render-system-projections';
import {
  resolveFeatureTargets,
  unimplementedPublishedFeature,
} from '../render-system-record-attempt';
import type { FrameList } from '../scene/frame-list';
import {
  capturedDispatchAddresses,
  type DispatchList,
  dispatchPassWork,
  isCapturedDispatch,
  visitCulledPassRanks,
} from '../scene/material-dispatch';
import { sceneSurfaceRowsOf } from '../scene/render-scene-view';
import type { SceneSlotFrame } from '../scene/scene-slots';
import { SelectedSceneDrawRows } from '../scene/selected-draw-rows';
import {
  RenderFeatureViewsOrder,
  RenderMotionBlurPlanOrder,
  RenderStandardLightingOrder,
  RenderViewTopologyOrder,
  ViewDiffuseGiOrder,
} from '../system-order';
import { DEFERRED_PASS_SELECTOR, FORWARD_PASS_SELECTOR, matchPass } from '../systems/pass-selector';
import type { StandardSceneSurfaceAdmission } from '../temporal/scene-data';
import {
  CurrentSceneSurfaceInput,
  createStandardSceneSurfaceAdmission,
  missingStandardSurfaceProducer,
  type StandardSceneDataAdmissionInput,
  type StandardSceneDataContributor,
  selectSceneDataDispatchPass,
  standardSceneDataContributorForDispatch,
  standardSceneDataContributorFromColumns,
  standardSurfaceProducerPath,
} from '../temporal/standard-scene-data-admission';
import { captureWaterFluidFoamMaterials } from '../water/fluid-foam';
import { fixedGerstnerSurfaceBodyKeys } from '../water/surface-source';
import {
  RENDER_FEATURE_VIEWS_SYSTEM,
  RENDER_MOTION_BLUR_PLAN_SYSTEM,
  type ViewFeatureFrameInput,
  ViewFeatureInput,
  type ViewFeatureInputOutcome,
  type ViewFeatureInputState,
  viewFeatureInputOf,
} from './feature-systems';
import { viewDiffuseGiOf } from './gi-systems';
import { viewRecordHistory } from './record-history';
import { viewLightsOf } from './render-lights';
import { ViewRecorder } from './render-views';
import { RenderPrepare, renderSubmission, renderWorldFor } from './render-world';
import { RenderSceneDelta } from './scene-systems';
import { viewStandardLightingOf } from './standard-lighting-systems';
import {
  addSimpleSystem,
  addViewEachSystem,
  attachViewStates,
  type PendingViewStates,
  readViewField,
  requireViewState,
} from './view-field';
import {
  type StagedViewInputs,
  stagedViewInputs,
  ViewFrame,
  type ViewFrameState,
} from './view-frame-systems';
import { recordContext } from './view-record-context';
import { requireViewOwner, type ViewSettlementOwner } from './view-settlement';
import { viewTopologyOf } from './view-topology-systems';

/** A view's motion blur plan, or the unexpected cause its recording rethrows. */
export type ViewMotionBlurOutcome =
  | { readonly kind: 'planned'; readonly input: MotionBlurFeatureInput | undefined }
  | { readonly kind: 'failed'; readonly cause: unknown };

/** A view's Feature scope: the shared capture recorder or its selected camera. */
export function featureViewIdentity(
  mode: ViewFrameState['mode'],
  camera: CameraSnapshot | undefined,
): string {
  return mode === 'capture' ? 'renderer:capture' : renderFeatureViewIdentity(camera);
}

/** The material skylight `render-feature-views` prepared for this view's Feature graphics. */
export function featureSkylightOf(
  world: World,
  entity: EntityHandle | undefined,
): SkylightBindGroupResources | undefined {
  const outcome = viewFeatureInputOf(world, entity);
  return outcome?.kind === 'prepared' ? outcome.value.skylight : undefined;
}

function featureInputUnavailable(
  mode: ViewFrameState['mode'],
  camera: CameraSnapshot | undefined,
  reason: RenderFeatureInputUnavailableReason,
  featureIdentity?: string,
): ViewFeatureInputOutcome {
  return {
    kind: 'unavailable',
    error: new RenderFeatureInputUnavailableError({
      view: featureViewIdentity(mode, camera),
      reason,
      ...(featureIdentity === undefined ? {} : { featureIdentity }),
    }),
  };
}

/** The view's Feature input: why it has none, or the input. */
function deriveViewFeatureInput(
  world: World,
  entity: EntityHandle,
  staged: ViewFrameState,
  owner: ViewSettlementOwner,
): ViewFeatureInputOutcome {
  if (staged.result?.ok !== true)
    return featureInputUnavailable(staged.mode, undefined, 'view-frame-failed');
  const view = stagedViewInputs(world, staged);
  const camera = view.cameras[0];
  const lighting = viewStandardLightingOf(world, entity);
  if (lighting?.kind === 'failed') return { kind: 'failed', cause: lighting.cause };
  if (lighting?.kind !== 'prepared')
    return featureInputUnavailable(view.mode, camera, 'camera-configuration-rejected');
  const { internals } = owner;
  // A capture view records no Features by contract; the Feature-owning
  // views of the same Renderer validate the published Feature roster.
  const unimplemented =
    recordContext(internals).captureView === undefined
      ? unimplementedPublishedFeature(staged.publication, recordContext(internals).featureHost)
      : undefined;
  if (unimplemented !== undefined)
    return featureInputUnavailable(
      view.mode,
      camera,
      'published-feature-unimplemented',
      unimplemented,
    );
  return {
    kind: 'prepared',
    value: prepareFeatureFrameInput(world, entity, owner, {
      ...view,
      publication: staged.publication,
    }),
  };
}

type SceneDataHeader = Omit<StandardSceneDataAdmissionInput, 'contributors'>;
type SceneDataRows = NonNullable<ReturnType<typeof sceneSurfaceRowsOf>>;

/**
 * Inputs observed during one complete contributor walk. Subsequent frames whose
 * topology, dispatch, row content epoch, and material surface structure remain
 * identical (including pure scalar UBO uniform updates) reuse the admission.
 */
interface SceneDataWalk {
  readonly header: SceneDataHeader;
  readonly lane: 'forward' | 'deferred';
  readonly dispatch: DispatchList;
  readonly rows: SceneDataRows;
  readonly selected: boolean;
  readonly dispatchDomain: symbol | undefined;
  readonly contentEpoch: object | undefined;
  readonly identities: SceneSlotFrame['identities'];
  readonly slotLength: number;
  readonly fixedMaterialReads: boolean;
  readonly permitsFullSlotCull: boolean;
  readonly topologyRevision: number | undefined;
  readonly materials: readonly MaterialResource[];
  readonly snapshots: readonly MaterialSnapshot[];
}

const sceneDataWalks = new WeakMap<StandardSceneSurfaceAdmission, SceneDataWalk>();

function sameSceneDataHeader(a: SceneDataHeader, b: SceneDataHeader): boolean {
  return (
    a.viewIdentity === b.viewIdentity &&
    a.generation === b.generation &&
    a.deviceGeneration === b.deviceGeneration &&
    a.standardPipeline === b.standardPipeline &&
    a.cameraAvailable === b.cameraAvailable &&
    a.lane === b.lane &&
    a.renderPath === b.renderPath
  );
}

function sameStaticSwitches(
  a: MaterialSnapshot['staticSwitches'],
  b: MaterialSnapshot['staticSwitches'],
): boolean {
  if (a === b) return true;
  if (a === undefined || b === undefined) return false;
  const keysA = Object.keys(a);
  if (keysA.length !== Object.keys(b).length) return false;
  const left = a as Readonly<Record<string, unknown>>;
  const right = b as Readonly<Record<string, unknown>>;
  for (let i = 0; i < keysA.length; i++) {
    const key = keysA[i] as string;
    if (!Object.hasOwn(right, key) || left[key] !== right[key]) return false;
  }
  return true;
}

function fitsCompactSpecular(snapshot: MaterialSnapshot): boolean {
  const ior = snapshot.paramSnapshot?.ior ?? 1.5;
  const specular = snapshot.paramSnapshot?.specular ?? 1;
  return (
    typeof ior === 'number' &&
    Number.isFinite(ior) &&
    typeof specular === 'number' &&
    Number.isFinite(specular) &&
    ((Math.max(ior, 1) - 1) / (Math.max(ior, 1) + 1)) ** 2 * Math.min(1, Math.max(0, specular)) <=
      0.08 &&
    (snapshot.specularColor?.every((channel) => channel === 1) ?? true) &&
    snapshot.authoredTextureFields?.has('specularTexture') !== true &&
    snapshot.authoredTextureFields?.has('specularColorTexture') !== true &&
    !materialUsesDirectDfgLut(snapshot.materialParamSchema)
  );
}

function sameMaterialProgramIdentity(prev: MaterialSnapshot, next: MaterialSnapshot): boolean {
  return (
    prev.materialHandle === next.materialHandle &&
    prev.passes === next.passes &&
    prev.materialProgramKeys === next.materialProgramKeys &&
    prev.materialProgramInputs === next.materialProgramInputs &&
    prev.materialPublication === next.materialPublication &&
    prev.materialContext === next.materialContext &&
    prev.materialShaderId === next.materialShaderId
  );
}

function sameSurfaceAdmissionMaterial(
  material: MaterialResource,
  prev: MaterialSnapshot,
  lane: 'forward' | 'deferred',
): boolean {
  const next = material.snapshot;
  if (!material.ownsValues(next) || ownedMaterialPassDeclaration(next) === undefined) return false;
  if (next === prev) return true;
  if (
    !sameMaterialProgramIdentity(prev, next) ||
    prev.surfaceModel !== next.surfaceModel ||
    prev.transparent !== next.transparent ||
    prev.deferredPass !== next.deferredPass ||
    ownedMaterialRasterFlags(prev) !== ownedMaterialRasterFlags(next) ||
    matchesRecordMode(prev, 'opaque') !== matchesRecordMode(next, 'opaque') ||
    !sameStaticSwitches(prev.staticSwitches, next.staticSwitches)
  )
    return false;
  return lane !== 'deferred' || fitsCompactSpecular(prev) === fitsCompactSpecular(next);
}

function sameSceneDataRows(
  walk: SceneDataWalk,
  rows: SceneDataRows,
  topologyRevision: number | undefined,
): boolean {
  if (walk.topologyRevision !== topologyRevision) return false;
  if (walk.rows === rows) return true;
  const isSelected = rows instanceof SelectedSceneDrawRows;
  if (walk.selected !== isSelected) return false;
  if (
    walk.contentEpoch === undefined ||
    rows.source.contentEpoch !== walk.contentEpoch ||
    rows.source.identities !== walk.identities ||
    rows.source.length !== walk.slotLength ||
    !walk.fixedMaterialReads ||
    !rows.fixedMaterialReads
  )
    return false;
  if (isSelected) return walk.dispatchDomain === rows.dispatchDomain;
  return (
    topologyRevision !== undefined || (walk.permitsFullSlotCull && rows.permitsSlotCull(undefined))
  );
}

function repeatsSceneDataWalk(
  previous: StandardSceneSurfaceAdmission,
  header: SceneDataHeader,
  lane: 'forward' | 'deferred',
  dispatch: DispatchList,
  rows: SceneDataRows,
  topologyRevision: number | undefined,
): boolean {
  const walk = sceneDataWalks.get(previous);
  if (
    walk === undefined ||
    walk.dispatch !== dispatch ||
    walk.lane !== lane ||
    !sameSceneDataHeader(walk.header, header) ||
    !sameSceneDataRows(walk, rows, topologyRevision)
  )
    return false;
  const { materials, snapshots } = walk;
  for (let i = 0; i < materials.length; i++) {
    if (
      !sameSurfaceAdmissionMaterial(
        materials[i] as MaterialResource,
        snapshots[i] as MaterialSnapshot,
        lane,
      )
    )
      return false;
  }
  return true;
}

/** Whether the stock view or any feature may consume Standard surface schemas. */
export function needsSceneSurfaceAdmission(
  renderPath: StandardProfile['renderPath'] | undefined,
  standardPipeline: boolean,
  host: Pick<RenderFeatureHost, 'features'> | undefined,
  conformanceTrace = false,
): boolean {
  return (
    !standardPipeline ||
    renderPath !== 'forward' ||
    conformanceTrace ||
    host === undefined ||
    host.features.some(featureUsesSurfaceData)
  );
}

/** The staged view facts a Feature frame input derives from. */
type FeatureInputView = StagedViewInputs & Pick<ViewFrameState, 'publication'>;

/** The view's Feature targets, cloud frame and skylight. */
function prepareFeatureFrameInput(
  world: World,
  entity: EntityHandle,
  owner: ViewSettlementOwner,
  view: FeatureInputView,
): ViewFeatureFrameInput {
  const { internals, frameState } = owner;
  const { frame } = view;
  const topology = viewTopologyOf(world, entity);
  const cloudLayer = topology?.kind === 'planned' ? topology.topology.cloudLayer : undefined;
  const camera = view.cameras[0];
  const profile = frameState.cameraStandardProfile ?? internals.standardProfile;
  const context = recordContext(internals);
  const pipelineState = context.getPipelineState();
  if (
    needsSceneSurfaceAdmission(
      profile?.renderPath,
      frameState.activePipeline === context.standardPipeline,
      context.featureHost,
      context.featureGraphConformanceTrace !== undefined,
    )
  ) {
    const header: SceneDataHeader = {
      viewIdentity: featureViewIdentity(view.mode, camera),
      generation: recordContext(internals).featureHost?.preparedGeneration ?? 0,
      deviceGeneration: recordContext(internals).deviceScope.generation,
      standardPipeline: frameState.activePipeline === recordContext(internals).standardPipeline,
      cameraAvailable: camera !== undefined,
      lane:
        internals.device.caps.backendKind === 'wgpu-webgl2'
          ? 'cpu-webgl2'
          : internals.device.caps.storageBuffer
            ? 'clustered'
            : 'direct',
      renderPath:
        frameState.activePipeline === recordContext(internals).standardPipeline
          ? profile?.renderPath
          : undefined,
    };
    const lane = profile?.renderPath === 'deferred' ? 'deferred' : 'forward';
    const rows = sceneSurfaceRowsOf(frame.renderables, frame.renderables.at);
    frameState.standardSceneSurfaceAdmission = walkSceneDataContributors(
      header,
      lane,
      frame.renderables,
      frame.dispatch,
      rows,
      frameState.standardSceneSurfaceAdmission,
      owner.scene.topologyRevision(),
    );
  } else {
    // Never expose a proof from a prior consuming frame after demand disappears.
    frameState.standardSceneSurfaceAdmission = undefined;
  }
  const skylight = resolveFeatureSkylight(owner, pipelineState, frame, view.source);
  if (recordContext(internals).featureHost === undefined) return { input: undefined, skylight };
  const generation = recordContext(internals).deviceScope.generation;
  const lastGeneration = viewRecordHistory(world, entity)?.lastGeneration;
  const featureView = createCloudFeatureView(
    camera,
    view.source,
    recordContext(internals).canvas.width,
    recordContext(internals).canvas.height,
    generation,
    frameState.temporalView.accepted === undefined,
    lastGeneration !== undefined && lastGeneration !== generation,
  );
  const identity = featureViewIdentity(view.mode, camera);
  const materialProjection = owner.scene.shadowCasterProjection();
  const { materials } = resolveFrameMaterials(
    materialProjection,
    materialProjection?.renderables ?? frame.renderables,
  );
  const targets = resolveFeatureTargets(
    internals,
    pipelineState,
    camera,
    cloudLayer,
    materials.hasWater || frameState.candidatePipelinePreparations?.materials.hasWater === true,
    profile,
  );
  const gi = viewDiffuseGiOf(world, entity);
  const extent = gi?.ok === true ? gi.value.renderExtent : undefined;
  const lights = viewLightsOf(world, entity);
  const leanLighting =
    lights !== undefined &&
    leanLightingFrame(lights, frame.environment?.source.kind, cloudShadowProjectionFor(cloudLayer));
  return {
    input: {
      ...featureFrameInput(
        world,
        owner,
        view,
        camera,
        camera !== undefined &&
          pipelineState !== null &&
          frameState.activePipeline === recordContext(internals).standardPipeline
          ? withStandardPresentationTarget(targets, pipelineState.format)
          : targets,
        featureView,
        identity,
        lights?.directional,
        cloudLayer,
        leanLighting,
      ),
      ...(extent === undefined ? {} : { renderExtent: extent }),
    },
    skylight,
  };
}

function recordSceneDataWalk(
  admitted: StandardSceneSurfaceAdmission,
  header: SceneDataHeader,
  lane: 'forward' | 'deferred',
  dispatch: DispatchList,
  rows: SceneDataRows,
  topologyRevision: number | undefined,
  materials: readonly MaterialResource[],
  snapshots: readonly MaterialSnapshot[],
): void {
  const selected = rows instanceof SelectedSceneDrawRows;
  sceneDataWalks.set(admitted, {
    header,
    lane,
    dispatch,
    rows,
    selected,
    dispatchDomain: selected ? rows.dispatchDomain : undefined,
    contentEpoch: rows.source.contentEpoch,
    identities: rows.source.identities,
    slotLength: rows.source.length,
    fixedMaterialReads: rows.fixedMaterialReads,
    permitsFullSlotCull: selected ? false : rows.permitsSlotCull(undefined),
    topologyRevision,
    materials,
    snapshots,
  });
}

/** Evaluate surface coverage in current dispatch order, sharing material facts across pass members. */
export function walkSceneDataContributors(
  header: SceneDataHeader,
  lane: 'forward' | 'deferred',
  renderables: FrameList<RenderableSnapshot>,
  dispatch: DispatchList,
  rows: SceneDataRows | undefined,
  previous: StandardSceneSurfaceAdmission | undefined,
  topologyRevision?: number,
): StandardSceneSurfaceAdmission {
  if (standardSurfaceProducerPath(header) === undefined)
    return missingStandardSurfaceProducer(header);
  if (
    previous !== undefined &&
    rows !== undefined &&
    repeatsSceneDataWalk(previous, header, lane, dispatch, rows, topologyRevision)
  )
    return previous;
  const admission = new CurrentSceneSurfaceInput(header, previous);
  if (rows === undefined) {
    // This view has already resolved its address domain. Accessors on projected lists
    // still run at each dispatch, in rank order, through their ordinary at() call.
    dispatch.forEach((entry) => {
      admission.append(
        standardSceneDataContributorForDispatch(
          renderables.at(entry.renderableIndex),
          entry,
          lane,
          admission.previousRow,
        ),
      );
    });
    return createStandardSceneSurfaceAdmission(admission, previous);
  }
  const materials: MaterialResource[] = [];
  const snapshots: MaterialSnapshot[] = [];
  const seen = new Set<unknown>();
  let allOwned = true;
  const observe = (material: MaterialResource): void => {
    if (seen.has(material)) return;
    seen.add(material);
    const snapshot = material.snapshot;
    if (!material.ownsValues(snapshot) || ownedMaterialPassDeclaration(snapshot) === undefined) {
      allOwned = false;
    }
    materials.push(material);
    snapshots.push(snapshot);
  };
  let group: ReturnType<typeof selectSceneDataDispatchPass> | undefined;
  let entry: Parameters<typeof standardSceneDataContributorFromColumns>[3] | undefined;
  const judge = (
    entityKey: number,
    content: Parameters<typeof standardSceneDataContributorFromColumns>[0],
    carried: Parameters<typeof standardSceneDataContributorFromColumns>[1],
  ): void => {
    if (carried !== undefined && !seen.has(carried)) {
      seen.add(carried);
      for (const material of carried.materials) observe(material);
      observe(carried.material);
    }
    const contributor = standardSceneDataContributorFromColumns(
      content,
      carried,
      entityKey,
      entry as Parameters<typeof standardSceneDataContributorFromColumns>[3],
      lane,
      admission.previousRow,
      group,
    );
    admission.append(contributor);
  };
  const walk = rows.surfaceWalk(judge);
  const consume = (value: DispatchEntry) => {
    entry = value;
    walk.readRank(value.renderableIndex);
  };
  const shared = isCapturedDispatch(dispatch) ? dispatchPassWork(dispatch) : undefined;
  const sharedAddresses =
    shared !== undefined &&
    walk.roster !== undefined &&
    capturedDispatchAddresses(dispatch, walk.roster);
  const selectPass = (
    pass: NonNullable<typeof entry>,
    resource: Parameters<typeof selectSceneDataDispatchPass>[0],
  ) => {
    observe(resource);
    if (
      !matchPass(pass.tags, FORWARD_PASS_SELECTOR) &&
      !(lane === 'deferred' && matchPass(pass.tags, DEFERRED_PASS_SELECTOR))
    )
      return false;
    group = selectSceneDataDispatchPass(resource, pass, lane);
    entry = pass;
    return true;
  };
  let usedCulledPassRanks = false;
  if (shared === undefined) {
    usedCulledPassRanks = visitCulledPassRanks(dispatch, selectPass, walk.readRank);
    if (!usedCulledPassRanks) dispatch.forEach(consume);
  } else {
    for (const work of shared.work) {
      if (!selectPass(work.pass, work.resource)) continue;
      if (sharedAddresses && work.visitSlots !== undefined) work.visitSlots(walk.readSlot);
      else for (const value of work.entries()) consume(value);
    }
  }
  const admitted = createStandardSceneSurfaceAdmission(admission, previous);
  if (allOwned && (shared !== undefined || usedCulledPassRanks))
    recordSceneDataWalk(
      admitted,
      header,
      lane,
      dispatch,
      rows,
      topologyRevision,
      materials,
      snapshots,
    );
  return admitted;
}

/** Read the selected Scene row for the same contributor judgement used by Feature preparation. */
export function standardSceneDataContributorAt(
  renderables: FrameList<RenderableSnapshot>,
  dispatch: DispatchEntry,
  lane: 'forward' | 'deferred',
  previous?: StandardSceneDataContributor,
): StandardSceneDataContributor | undefined {
  const at = renderables.at;
  const index = dispatch.renderableIndex;
  const columns = sceneSurfaceRowsOf(renderables, at);
  if (columns !== undefined) {
    let contributor: StandardSceneDataContributor | undefined;
    columns
      .surfaceWalk((entityKey, content, materials) => {
        contributor = standardSceneDataContributorFromColumns(
          content,
          materials,
          entityKey,
          dispatch,
          lane,
          previous,
        );
      })
      .readRank(index);
    return contributor;
  }
  return standardSceneDataContributorForDispatch(
    Reflect.apply(at, renderables, [index]),
    dispatch,
    lane,
    previous,
  );
}

function resolveFeatureSkylight(
  { internals }: ViewSettlementOwner,
  pipelineState: PipelineState | null,
  frame: ExtractedFrame,
  resourceWorld: RenderResourceScope,
): SkylightBindGroupResources | undefined {
  if (pipelineState === null) return undefined;
  const skylight = frame.skylight;
  return resolveMaterialSkylight(
    internals,
    pipelineState,
    skylight,
    frame.skylightCount,
    skylight === undefined
      ? undefined
      : internals.gpuStore.getCubemapIbl(skylight.equirectHandle, resourceWorld),
  ).skylightResources;
}

/** The motion blur the view's camera requests this frame. */
function planViewMotionBlur(
  world: World,
  staged: ViewFrameState,
  { internals, frameState }: ViewSettlementOwner,
): MotionBlurFeatureInput | undefined {
  if (staged.result?.ok !== true) return undefined;
  const view = stagedViewInputs(world, staged);
  const camera = view.cameras[0];
  if (
    camera?.motionBlur === undefined ||
    recordContext(internals).featureHost?.features.some(
      (feature) => feature.identity === MOTION_BLUR_FEATURE_IDENTITY,
    ) !== true
  )
    return undefined;
  const cameraScope = view.source as RenderResourceScope;
  const opts = staged.opts;
  const environment = view.frame.environment;
  let fallbackDelta = 0;
  try {
    const delta = renderTime(cameraScope).delta;
    fallbackDelta = Number.isFinite(delta) ? Math.max(0, delta) : 0;
  } catch {
    fallbackDelta = 0;
  }
  const plan = planMotionBlurFrame({
    params: camera?.motionBlur,
    sampleTimeSeconds: opts.sampleTimeSeconds,
    acceptedSampleTimeSeconds: frameState.temporalView.accepted?.sampleTimeSeconds,
    fallbackDeltaSeconds: fallbackDelta,
    acceptedTemporal: frameState.temporalView.accepted,
    temporalReset: opts.temporalReset === true,
    width: Math.max(1, recordContext(internals).canvas.width),
    height: Math.max(1, recordContext(internals).canvas.height),
    cameraViewIdentity: featureViewIdentity(view.mode, camera),
    historyVersion: camera?.historyVersion ?? 0,
    environmentSignature: environment?.environmentSignature ?? '',
    fogSignature: environment?.fogSignature ?? '',
    deviceGeneration: recordContext(internals).deviceScope?.generation ?? 0,
  });
  return plan.featureInput;
}

function featureFrameInput(
  renderWorld: World,
  { internals, frameState, scene, preparedResolver }: ViewSettlementOwner,
  view: FeatureInputView,
  camera: CameraSnapshot | undefined,
  targets: ReturnType<typeof resolveFeatureTargets>,
  featureView: ReturnType<typeof createCloudFeatureView>,
  identity: string,
  cloudSun: Parameters<typeof createCloudFeatureFrameContext>[3],
  cloudLayer: ExtractedCloudLayer | undefined,
  leanLighting: boolean,
): RenderFeatureFrameInput {
  const { publication, source, frame } = view;
  const sceneInputs = recordContext(internals).featureSceneInputs;
  const sourceFeatures =
    publication === undefined && renderWorld.hasResource(RenderSceneDelta)
      ? renderWorld.getResource(RenderSceneDelta).featureSources
      : undefined;
  const featureGraphConformanceTrace = recordContext(internals).featureGraphConformanceTrace;
  const profileWorld = renderWorldFor(internals);
  const beginProfileWork = hasScheduleRunObservers(profileWorld)
    ? (work: string) => beginScheduleWork(profileWorld, work)
    : undefined;
  let surfaceBodyKeys: ReadonlySet<string> | undefined;
  return {
    ...(beginProfileWork === undefined ? {} : { beginProfileWork }),
    identity,
    render: view.mode === true,
    graphResources: {
      owner: frameState.graphResourceOwner,
      retained: frameState.compiledFrameGraph !== null,
    },
    world: view.world,
    ...(sourceFeatures === undefined ? {} : { sourceFeatures }),
    ...(source?.resolveMaterialTemplate === undefined
      ? {}
      : { resolveMaterialTemplate: source.resolveMaterialTemplate }),
    resolveAsset: (handle, revision) => {
      return source === undefined
        ? err(new Error('Missing feature asset source'))
        : source.resolveAsset(handle, revision);
    },
    resolveResidentTextureView: (_index, guid, revision) => {
      const handle = source?.handleForGuid(guid);
      if (source === undefined || handle === undefined)
        return err(new Error(`Missing Renderer texture source ${guid}`));
      const texture = source.resolveAsset(handle, revision);
      if (!texture.ok || texture.value.kind !== 'texture')
        return err(
          new Error(`Renderer texture source ${guid} is unavailable at revision ${revision}`),
        );
      const resident = internals.gpuStore.ensureTextureRevisionResident(
        handle as AssetHandle<'texture'>,
        texture.value as TextureAsset,
        source,
        revision,
      );
      if (!resident.ok) return resident;
      return ok({
        view: resident.value.view,
        retain: () => {
          const lease = internals.gpuStore.retainTextureRevisionResidency(
            handle as AssetHandle<'texture'>,
            revision,
            source,
          );
          if (lease === undefined)
            throw new Error(`Renderer texture source ${guid} has no revision lease`);
          return (evict = false) => {
            void lease.release(evict);
          };
        },
      });
    },
    ...(publication === undefined
      ? {}
      : {
          publishedFeatures: publication.packet.features,
          ...(publication.onFeatureSourceSubmitted === undefined
            ? {}
            : { onFeatureSourceSubmitted: publication.onFeatureSourceSubmitted }),
        }),
    frameNumber: internals.rendererFrameNumber ?? frameState.frameNumber,
    ...featureCameraSelection(camera),
    frameSize: {
      width: recordContext(internals).canvas.width,
      height: recordContext(internals).canvas.height,
    },
    visibilitySnapshot: frame.visibilitySnapshot,
    hiddenEntityReports: frame.hiddenEntityReports,
    targets,
    generation: recordContext(internals).featureHost?.preparedGeneration ?? 0,
    deviceGeneration: recordContext(internals).deviceScope.generation,
    ...(frameState.standardSceneSurfaceAdmission === undefined
      ? {}
      : { surfaceAdmission: frameState.standardSceneSurfaceAdmission }),
    recordFrameNumber: frameState.frameNumber,
    ...(featureGraphConformanceTrace === undefined ? {} : { featureGraphConformanceTrace }),
    getFeatureShaderSource: internals.getFeatureShaderSource,
    caps: internals.device.caps,
    featureReadOnlyDepthBatchDiagnostic:
      (internals.standardProfile?.featureReadOnlyDepthBatchDiagnostic ??
        internals.standardProfile?.featureReadOnlyDepthBatching) === true,
    limits: internals.device.limits,
    frame: {
      ...createCloudFeatureFrameContext(cloudLayer, featureView, frame.environment, cloudSun),
      waterFoamMaterials: captureWaterFluidFoamMaterials(
        frame.renderables,
        identity,
        frame.dispatch,
      ),
    },
    ...(internals.getMaterialShaderBindingContract === undefined
      ? {}
      : { materialShaderBindingContract: internals.getMaterialShaderBindingContract }),
    createPreparedGraphicsResolver: (input) =>
      createPreparedResolver(
        {
          ...preparedResolver,
          leanLighting,
          waterSurfaceBodyKeys: () =>
            (surfaceBodyKeys ??= fixedGerstnerSurfaceBodyKeys(frame.renderables, identity)),
        },
        input,
        source as RenderResourceScope,
      ),
    gpuWork: preparedResolver.gpuWork,
    sceneResources:
      sceneInputs === undefined
        ? undefined
        : {
            prepare: (identity, resource) =>
              sceneInputs.prepare(identity, resource, {
                retained: scene.compositionRetainedScene(),
                sourceScope: view.source,
              }),
            abortFeature: (identity) => sceneInputs.abortFeature(identity),
            begin: (frameNumber) => sceneInputs.begin(frameNumber),
            complete: (submitted, completion) => sceneInputs.complete(submitted, completion),
          },
  };
}

function guardedFeatureInput(derive: () => ViewFeatureInputOutcome): ViewFeatureInputOutcome {
  try {
    return derive();
  } catch (cause) {
    return { kind: 'failed', cause };
  }
}

function guardedMotionBlur(plan: () => MotionBlurFeatureInput | undefined): ViewMotionBlurOutcome {
  try {
    return { kind: 'planned', input: plan() };
  } catch (cause) {
    return { kind: 'failed', cause };
  }
}

/**
 * Register `render-feature-views` (RenderPrepare): each staged view derives
 * its Feature frame input (identity, targets, cloud frame, skylight,
 * published-Feature admission) from its resolved frame. It runs after
 * `render-standard-lighting`, which admits the camera configuration and
 * resets the Feature graph state it implies. `render-motion-blur-plan` then
 * plans each prepared view's motion blur. A failure is stored, never thrown.
 */
export function registerFeatureViewsSystem(world: World): void {
  const viewsToken = addSimpleSystem(world, RenderPrepare, {
    set: RenderFeatureViewsOrder,
    name: RENDER_FEATURE_VIEWS_SYSTEM,
    after: [RenderStandardLightingOrder, RenderViewTopologyOrder, ViewDiffuseGiOrder],
    queries: [{ read: [ViewRecorder, ViewFrame], optional: [ViewFeatureInput] }],
    fn: (w, [rows]) => {
      const frame = renderSubmission(w).frame;
      let first: PendingViewStates<ViewFeatureInputState> | undefined;
      rows.forEach((row) => {
        const entity = row.entity;
        const staged = requireViewState<ViewFrameState>(w, entity, ViewFrame);
        if (staged.frame !== frame) return;
        const outcome = guardedFeatureInput(() =>
          deriveViewFeatureInput(w, entity, staged, requireViewOwner(w, entity)),
        );
        const stored = readViewField(w, entity, ViewFeatureInput, 'state');
        if (stored === undefined) {
          first ??= [];
          first.push({ entity, state: { frame, outcome, motionBlur: undefined } });
          return;
        }
        const state = w.resolveUniqueRef<ViewFeatureInputState>(stored).unwrap();
        state.frame = frame;
        state.outcome = outcome;
      });
      attachViewStates(w, ViewFeatureInput, first);
    },
  });
  addViewEachSystem(world, RenderPrepare, {
    set: RenderMotionBlurPlanOrder,
    name: RENDER_MOTION_BLUR_PLAN_SYSTEM,
    after: viewsToken ? [viewsToken] : [RenderFeatureViewsOrder],
    read: [ViewRecorder, ViewFrame, ViewFeatureInput],
    each: (w, entity) => {
      const frame = renderSubmission(w).frame;
      const state = requireViewState<ViewFeatureInputState>(w, entity, ViewFeatureInput);
      if (state.frame !== frame || state.outcome.kind !== 'prepared') return;
      if (state.outcome.value.input === undefined) return;
      const staged = requireViewState<ViewFrameState>(w, entity, ViewFrame);
      const planned = guardedMotionBlur(() =>
        planViewMotionBlur(w, staged, requireViewOwner(w, entity)),
      );
      if (planned.kind === 'failed') state.outcome = planned;
      else state.motionBlur = { frame, input: planned.input };
    },
  });
}
