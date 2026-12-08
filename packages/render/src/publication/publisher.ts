import type { AssetRegistry, MaterialRenderProjection } from '@forgeax/engine-assets-runtime';
import {
  type AssetChange,
  AssetClosure,
  runtimeAssetReference,
  runtimeAssetSource,
  runtimeAssets,
} from '@forgeax/engine-assets-runtime/internal';
import { type Component, type EntityHandle, Time, type World } from '@forgeax/engine-ecs';
import {
  readArrayRangesChangedSince,
  readMutationEpoch,
  readRenderArrayView,
} from '@forgeax/engine-ecs/projection';
import { createWorldReplicaSource, type WorldReplicaDelta } from '@forgeax/engine-ecs/replica';
import { VIDEO_SOURCE_PROVIDER_KEY, videoSourceExtent } from '@forgeax/engine-graphics-extras';
import type { MaterialCookRasterContext } from '@forgeax/engine-pack/material-cook';
import type { RhiCaps } from '@forgeax/engine-rhi';
import { readPresentationWorldMatrix } from '@forgeax/engine-scene';
import {
  collectPresentationTransformSpans,
  type PresentationSpan,
} from '@forgeax/engine-scene/internal';
import {
  type Asset,
  type AssetHandle,
  type AssetReferenceOwner,
  err,
  ok,
  type Result,
} from '@forgeax/engine-types';
import { planarCaptureDemanded } from '../capture/planar-material';
import { Instances } from '../components/instances';
import {
  DEFAULT_LIGHT_FUNCTION_ATLAS_SETTINGS,
  type LightFunctionAtlasStatsData,
  publishLightFunctionAtlasStats,
} from '../components/light-function';
import { MeshFilter } from '../components/mesh-filter';
import { Visibility, VisibilityStateValue } from '../components/visibility';
import { EnvironmentFrameGate } from '../extract/environment-frame-gate';
import { renderMaterialContext } from '../extract/material-context';
import {
  type EditorAssistanceSourceFrame,
  extractEditorAssistance,
} from '../features/editor-assistance/source';
import { isRenderFeatureTextureSource } from '../features/feature-texture-source';
import { fullscreenRenderFeatureDeclaration } from '../features/fullscreen';
import {
  isOwnedRenderFeatureProgramData,
  ownRenderFeatureProgramData,
} from '../features/prepared-gpu-work';
import {
  captureRenderFeatureSource,
  renderFeatureSourceContext,
  renderFeatureSourceFailure,
} from '../features/source';
import type {
  RenderFeature,
  RenderFeatureCompletion,
  RenderFeatureExtractContext,
  RenderFeatureSubmission,
} from '../features/types';
import type { SourceMaterialProgramDemand } from '../material-program-selection';
import { MaterialResource, materialResource } from '../material-resource';
import { materialSourceReferences } from '../material-source';
import { extendedLightingSampledTextureCapacityAvailable } from '../prepare/extended-lighting/resources';
import {
  collectLightFunctionCandidates,
  LightFunctionAtlasAllocator,
} from '../prepare/light-function-atlas/allocator';
import type { LightFunctionAtlasCandidate } from '../prepare/light-function-atlas/types';
import type { FeatureTextureReadbackResult } from '../render-contract';
import {
  createWorldInternalView,
  type DispatchEntry,
  type MaterialSnapshot,
  type MaterialSnapshotContexts,
  type RenderableSnapshot,
  resolveMaterialSnapshot,
  resolveRuntimeAssetReference,
  Severity,
  type WaterMeshSourceState,
  type WaterMeshViewFacts,
} from '../render-system-extract';
import { extractSource } from '../render-system-extract-tail';
import { CapturedSceneTransform, copyScenePose } from '../scene/captured-transform';
import type { FrameList } from '../scene/frame-list';
import {
  createGlobalTransformChangeQuery,
  createRenderSourceState,
  isRenderableMember,
  type RenderSourceChanges,
  readRenderSourceChanges,
} from '../scene/render-source';
import { registerRenderSourceSystems } from '../scene/source-systems';
import { captureSurfaceDynamicInput, surfaceDynamicInputOf } from '../surface/frame-source';
import { getTransparentSortConfig } from '../systems/transparent-sort-config';
import { renderTargetMaterialSourceIdentity } from '../targets/material-source';
import { type CanvasTextureSource, isCanvasTextureSource } from '../textures/canvas-texture';
import { isExternalTextureSource } from '../textures/external-texture';
import { renderTextureSourceKey } from '../textures/source-token';
import { type PublishedAssetPatch, publishAssetPatch } from './asset-patch';
import { CanvasFramePublisher, type PublishedCanvasFrame } from './canvas';
import { renderableTemplateSnapshot } from './closed-level-rows';
import {
  type RenderPublication,
  RenderPublicationError,
  type RenderPublicationIdentity,
  type RenderPublicationMetadata,
  type RenderPublicationTemplate,
} from './contract';
import {
  PublishedAssetConsumers,
  publicationFrameDependencies,
  renderableAssetRoots,
} from './dependencies';
import { DrawParameterPublisher, drawParameterComponent } from './draw-parameters';
import {
  areInstanceTransformRangesFinite,
  coalesceInstanceTransformRanges,
  EMPTY_INSTANCE_TRANSFORMS,
  INSTANCE_TRANSFORM_FLOATS,
  InstanceTransformBufferPool,
  type InstanceTransformWriteEntry,
  type PublishedInstanceTransforms,
  packInstanceTransforms,
} from './instance-transforms';
import { capturePublicationProgram, publicationMaterialProgramKeys } from './programs';
import {
  encodeRenderPublication,
  type RenderPublicationMessage,
  renderPublicationRecordBytes,
  renderPublicationRecordColumns,
} from './record';
import { RENDER_WORLD_COMPONENTS } from './render-world-components';
import { ReplicaAssetReferences } from './replica-asset-references';
import { collectReplicaVideoConsumers, ReplicaMaterialMediaTracker } from './replica-media';
import { worldRenderResources } from './resource-scope';
import { SkinJointReferences } from './skin-joints';
import { publicationTargetSources, type RenderPublicationTargetOwner } from './targets';
import { WaterPublicationDependencies } from './water-dependencies';

type TextureConsumerMembers<T> = Map<number, readonly T[]>;
export interface TextureConsumerRoster<T> {
  readonly size: number;
  forEach(visit: (sources: readonly T[], entity: number) => void): void;
}

/** The candidate exclusively stages edits. Removals followed by reinsertion
 * append in publication order, just as they do in the accepted Map. */
export class TextureConsumerEdits<T> implements TextureConsumerRoster<T> {
  private readonly updated = new Map<number, readonly T[] | undefined>();
  private readonly appended: TextureConsumerMembers<T> = new Map();
  size: number;

  constructor(private readonly accepted: TextureConsumerMembers<T>) {
    this.size = accepted.size;
  }

  get(entity: number): readonly T[] | undefined {
    return (
      this.appended.get(entity) ??
      (this.updated.has(entity) ? this.updated.get(entity) : this.accepted.get(entity))
    );
  }

  set(entity: number, before: readonly T[] | undefined, after: readonly T[] | undefined): void {
    if (before === undefined) this.size++;
    if (after === undefined) this.size--;
    if (this.appended.has(entity) || before === undefined) {
      if (after === undefined) this.appended.delete(entity);
      else this.appended.set(entity, after);
    } else this.updated.set(entity, after);
  }

  forEach(visit: (sources: readonly T[], entity: number) => void): void {
    this.accepted.forEach((sources, entity) => {
      const value = this.updated.has(entity) ? this.updated.get(entity) : sources;
      if (value !== undefined) visit(value, entity);
    });
    this.appended.forEach(visit);
  }

  accept(): void {
    for (const [entity, sources] of this.updated) {
      if (sources === undefined) this.accepted.delete(entity);
      else this.accepted.set(entity, sources);
    }
    for (const [entity, sources] of this.appended) this.accepted.set(entity, sources);
  }
}

type TextureConsumerCandidate<T> = TextureConsumerMembers<T> | TextureConsumerEdits<T>;

function stageTextureConsumerMembers<T>(
  next: TextureConsumerCandidate<T>,
  entity: number,
  values?: ReadonlySet<T>,
): TextureConsumerCandidate<T> {
  const before = next.get(entity);
  let same = before === undefined ? !values?.size : values?.size === before.length;
  if (same && before !== undefined && values !== undefined) {
    let index = 0;
    for (const value of values)
      if (value !== before[index++]) {
        same = false;
        break;
      }
  }
  if (same) return next;
  const edits = next instanceof TextureConsumerEdits ? next : new TextureConsumerEdits(next);
  edits.set(entity, before, values?.size ? [...values] : undefined);
  return edits;
}

/** Read each material once for both media kinds. Only changed membership
 * lists survive the row; video and Canvas retain their own publication order. */
export function projectTextureConsumers(
  acceptedVideos: TextureConsumerMembers<number>,
  acceptedCanvases: TextureConsumerMembers<CanvasTextureSource>,
  removed: ReadonlySet<number>,
  rows: FrameList<RenderableSnapshot>,
) {
  let videos: TextureConsumerCandidate<number> = acceptedVideos;
  let canvases: TextureConsumerCandidate<CanvasTextureSource> = acceptedCanvases;
  for (const entity of removed) {
    videos = stageTextureConsumerMembers(videos, entity);
    canvases = stageTextureConsumerMembers(canvases, entity);
  }
  let clips: Set<number> | undefined;
  let sources: Set<CanvasTextureSource> | undefined;
  for (const row of rows) {
    clips?.clear();
    sources?.clear();
    for (const resource of row.materials) {
      const { videoTextureFields, textureSources } = resource.snapshot;
      if (videoTextureFields !== undefined) {
        clips ??= new Set();
        for (const clip of videoTextureFields.values()) clips.add(clip);
      }
      if (textureSources !== undefined) {
        sources ??= new Set();
        for (const source of textureSources.values())
          if (isCanvasTextureSource(source)) sources.add(source);
      }
    }
    videos = stageTextureConsumerMembers(videos, row.entityKey, clips);
    canvases = stageTextureConsumerMembers(canvases, row.entityKey, sources);
  }
  return { videos, canvases };
}

function lookupWorldVideoSource(
  world: World,
  entity: EntityHandle,
  clip: AssetHandle<'video'>,
): HTMLVideoElement | VideoFrame | undefined {
  if (world.hasResource(VIDEO_SOURCE_PROVIDER_KEY)) {
    const direct = world.getResource(VIDEO_SOURCE_PROVIDER_KEY).getSource(entity, clip);
    if (direct !== undefined) return direct;
  }
  const raw = (
    world as unknown as {
      readonly resources?: ReadonlyMap<
        { readonly name?: string },
        {
          getSource?: (
            e: EntityHandle,
            c: AssetHandle<'video'>,
          ) => HTMLVideoElement | VideoFrame | undefined;
        }
      >;
    }
  ).resources;
  if (raw === undefined) return undefined;
  let found: HTMLVideoElement | VideoFrame | undefined;
  for (const [k, v] of raw) {
    if (k?.name === 'VideoSourceProvider' && typeof v?.getSource === 'function') {
      const candidate = v.getSource(entity, clip);
      if (candidate !== undefined) found = candidate;
    }
  }
  return found;
}

function publicationVideoFrames(
  world: World,
  consumers: TextureConsumerRoster<number>,
): RenderPublication['videoFrames'] {
  if (consumers.size === 0) return [];
  const frames: RenderPublication['videoFrames'][number][] = [];
  try {
    consumers.forEach((clips, entity) => {
      for (const clip of clips) {
        const source = lookupWorldVideoSource(
          world,
          entity as EntityHandle,
          clip as AssetHandle<'video'>,
        );
        if (source === undefined || videoSourceExtent(source) === undefined) continue;
        frames.push({ entity, clip, frame: new VideoFrame(source) });
      }
    });
    return frames;
  } catch (cause) {
    for (const row of frames) row.frame.close();
    throw cause;
  }
}

const EMPTY_ASSET_ROWS: readonly (readonly [number, Asset, number])[] = Object.freeze([]);
type PreparedAssetRow = NonNullable<RenderPublication['preparedAssets']>[number];
const EMPTY_IDENTITIES: readonly number[] = Object.freeze([]);
const EMPTY_REMOVED_SET: ReadonlySet<number> = new Set<number>();
const EMPTY_MATERIAL_ROWS: RenderPublication['materials'] = Object.freeze([]);
const REPLICA_SLOT_MASK = 0x00ff_ffff;
const REPLICA_INSTANCES_INDEX = RENDER_WORLD_COMPONENTS.indexOf(Instances);
/** Distinct shareable contents compared per mesh/material tuple before keying. */
const TEMPLATE_BUCKET_LIMIT = 4;
/** Array elements never name a special publication field. */
const ARRAY_FIELD = '0';
const EMPTY_MATERIAL_RESOURCES: readonly (MaterialResource | undefined)[] = Object.freeze([]);
/** Column capacity above this floor shrinks once demand falls below 1/ratio of it. */
const STORAGE_SHRINK_FLOOR = 64 * 1024;
const STORAGE_SHRINK_RATIO = 8;

export interface SourceFeatureAcknowledgment {
  readonly identity: string;
  readonly feedback: unknown;
  readonly submission?: RenderFeatureSubmission | undefined;
}
type SourceFeatureFlight = {
  readonly features: RenderPublication['features'];
  readonly owners: readonly RenderFeature<unknown>[];
  readonly lightFunctionAtlasStats?: LightFunctionAtlasStatsData | undefined;
  readonly hasInstanceTransforms: boolean;
} & (
  | { readonly phase: 'accepted' }
  | { readonly phase: 'submitted'; readonly receipts: readonly SourceFeatureAcknowledgment[] }
  | { readonly phase: 'completed' }
);

function publicationKeyValue(key: string, value: unknown): unknown {
  return value instanceof Map
    ? key === 'textureSources'
      ? [...value].map(([name, source]) => [
          name,
          isRenderFeatureTextureSource(source) || isCanvasTextureSource(source)
            ? renderTextureSourceKey(source)
            : isExternalTextureSource(source)
              ? renderTextureSourceKey(source)
              : renderTargetMaterialSourceIdentity(source),
        ])
      : [...value]
    : ArrayBuffer.isView(value)
      ? Array.from(value as unknown as ArrayLike<number>)
      : value;
}

/** One renderable's dispatch entries: `order[start..end)` indexes `entries`. */
interface RowDispatch {
  readonly entries: readonly DispatchEntry[];
  readonly order: Int32Array;
  readonly start: number;
  readonly end: number;
}

function strippedDispatch(dispatch: RowDispatch): RenderPublicationTemplate['dispatch'] {
  const rows: RenderPublicationTemplate['dispatch'][number][] = [];
  for (let index = dispatch.start; index < dispatch.end; index++) {
    const {
      entityIndex: _entity,
      renderableIndex: _renderable,
      ...entry
    } = dispatch.entries[dispatch.order[index] as number] as DispatchEntry;
    rows.push(entry);
  }
  return rows;
}

interface MaterialReferences {
  readonly source: MaterialResource;
  readonly sources: readonly MaterialResource[];
  readonly overrideSources: readonly (MaterialResource | undefined)[] | undefined;
  readonly material: number;
  readonly materials: readonly number[];
  readonly overrides: readonly number[] | undefined;
  readonly dependencies: readonly number[];
  /** Bucket key part naming the material tuple. */
  readonly key: string;
}

/** Cold per-preparation facts, admitted only when a row needs template construction. */
function createTemplateWorkspace() {
  return {
    valueIds: new Map<object, number>(),
    tokens: new Map<object, { readonly field: string; readonly token: string }>(),
    structuralIds: new Map<string, number>(),
    templateBuckets: new Map<string, { index: number; dependencies: readonly number[] }[]>(),
    values: new Map<string, number>(),
    templateIds: new Map<string, { index: number; dependencies: readonly number[] }>(),
  };
}

function sameList(a: readonly unknown[] | undefined, b: readonly unknown[] | undefined): boolean {
  if (a === undefined || b === undefined) return a === b;
  if (a.length !== b.length) return false;
  for (let index = 0; index < a.length; index++) if (a[index] !== b[index]) return false;
  return true;
}

function hasExternalTextureSource(material: MaterialResource | undefined): boolean {
  const sources = material?.snapshot.textureSources;
  if (sources === undefined) return false;
  for (const source of sources.values()) if (isExternalTextureSource(source)) return true;
  return false;
}

/** The source kind a publication packet cannot carry for this renderable, if any. */
function unsupportedRenderableSource(
  row: RenderableSnapshot,
  checked: Set<MaterialResource>,
): string | undefined {
  if ('skin' in row && row.skin !== undefined) return 'source GPU skin receipt';
  for (const list of [row.materials, row.materialOverrides ?? EMPTY_MATERIAL_RESOURCES])
    for (const material of list) {
      if (material === undefined || checked.has(material)) continue;
      if (hasExternalTextureSource(material)) return 'renderer-local external texture source';
      checked.add(material);
    }
  return undefined;
}

function publicationAssetBrand(asset: Asset | undefined) {
  return asset?.kind === 'material'
    ? 'material'
    : asset?.kind === 'mesh'
      ? 'mesh'
      : 'RenderFeatureAsset';
}

export interface RenderPublicationCandidate {
  /** Source-side contents; diagnostics and tests read it, it never crosses a realm. */
  readonly packet: RenderPublication;
  /** The only form a Worker transfers and a Renderer draws. */
  readonly message: RenderPublicationMessage;
  /** Source-local diagnostic; never serialized with the packet. */
  readonly observation?: SourcePreparationObservation;
  /** Call synchronously after successful postMessage; never wait for remote ACK. */
  accept(): void;
  discard(): void;
}

/** Source indices and asset dependencies only; the receiver owns the RenderScene. */
export function createRenderPublisher(
  world: World,
  assets: AssetRegistry,
  identity: RenderPublicationIdentity,
  capabilities?: RhiCaps,
  features: readonly RenderFeature<unknown>[] = [],
  targetOwner?: RenderPublicationTargetOwner,
  limits?: Readonly<Record<string, number>>,
  maxInFlight: 2 | 3 | 4 = 2,
  /**
   * True when the receiver already holds this exact mesh revision from a ready
   * residency preparation that stays until this publication is adopted.
   */
  preparedMesh?: (handle: number, revision: number) => boolean,
  /**
   * True while a dynamic geometry preparation still uploads this mesh handle.
   * A new, self-hidden renderable that draws such a mesh waits for it, so its
   * payload crosses once through the preparation instead of a second clone.
   */
  preparingMesh?: (handle: number) => boolean,
  /** These newly materialized renderables are owned by the closed Level lane. */
  ownsClosedLevelRow?: (entity: number) => boolean,
  /** Program families selected by the managed renderer's initial profile. */
  materialProgramDemand?: SourceMaterialProgramDemand,
  /**
   * Skip legacy renderable/template/column extraction when the sole consumer
   * reconstructs the render World from `packet.replica` (e.g. split Render Worker).
   */
  replicaOnly = false,
) {
  world.bindAssets(assets).unwrap();
  const assetObserver = assets.observe().unwrap();
  const sourceRecords = runtimeAssets(world.assets);
  const assetClosure = new PublishedAssetClosure();
  let activeReplicaCopyField:
    | ((
        component: Component,
        entity: EntityHandle,
        field: string,
        value: unknown,
        baseline: boolean,
      ) => { readonly handled: true; readonly value: unknown } | undefined)
    | undefined;
  const replicaSource = createWorldReplicaSource(world, RENDER_WORLD_COMPONENTS, {
    copyField: (component, entity, field, value, baseline) =>
      activeReplicaCopyField?.(component, entity, field, value, baseline),
  });
  const replicaAssets = new ReplicaAssetReferences(RENDER_WORLD_COMPONENTS);
  const replicaMedia = new ReplicaMaterialMediaTracker();
  const materialIds = new WeakMap<MaterialResource, number>();
  const materialRecords = new Map<
    number,
    {
      readonly resource: MaterialResource;
      readonly snapshot: MaterialSnapshot;
      readonly holds: number;
    }
  >();
  const materialsByEntity = new EntityMaterialLists();
  const materialRows = new Map<number, MaterialSnapshot>();
  const materialSources = new Map<number, MaterialResource>();
  const nextMaterialDependencies = new Map<number, readonly number[]>();
  const materialHolds = new Map<number, number>();
  let nextMaterialId = 1;
  if (maxInFlight !== 2 && maxInFlight !== 3 && maxInFlight !== 4)
    throw new RenderPublicationError({ reason: 'shape', subject: 'publication capacity' });
  let activeObservation: SourcePreparationObservation | undefined;
  const publishedFullscreenFeatures = new Map<string, object>();
  const releaseTransforms = registerRenderSourceSystems(world);
  const source = replicaOnly ? undefined : createRenderSourceState(world);
  const transforms = replicaOnly ? undefined : createGlobalTransformChangeQuery(world);
  const caches: MaterialSnapshotContexts = new Map();
  let pendingProgramDemand: SourceMaterialProgramDemand | undefined;
  const changedMaterialSources = new Set<number>();
  // A capture demand flip re-routes cached planar receivers.
  let planarDemand: boolean | undefined;
  const members = new Set<number>();
  let drawParameterSource: DrawParameterPublisher | undefined;
  const acceptedWaterMeshOwners = new Set<number>();
  let acceptedWaterMeshSourceState: WaterMeshSourceState | undefined;
  const publishedPrograms = new Set<string>();
  const publishedMaterialProjections = new PublishedMaterialProjections();
  const receivingMaterialProjections = new ReceivingMaterialProjections();
  // An accepted projection is an immutable program contract: a reload installs
  // a new object, which is also what the residency identity compares. One
  // frozen detached copy serves every row and packet, so copied materials do
  // not clone shared program rows and ABIs again, and a Worker structured clone
  // carries each shared projection once per packet.
  const detachedMaterialProjections = new WeakMap<object, object>();
  const detachMaterialProjection = <T extends object>(projection: T | undefined): T | null => {
    if (projection === undefined) return null;
    const known = detachedMaterialProjections.get(projection) as T | undefined;
    if (known !== undefined) return known;
    const owned = ownRenderFeatureProgramData(projection);
    if (!isOwnedRenderFeatureProgramData(owned)) return structuredClone(projection);
    detachedMaterialProjections.set(projection, owned);
    return owned;
  };
  let assetVersions = new Map<
    string,
    { readonly handle: number; readonly revision: number; readonly value: Asset }
  >();
  const dependencies = new PublishedAssetConsumers();
  const pending = new Set<number>();
  const pendingInstances = new Set<number>();
  const acceptedInstances = new Map<
    number,
    { readonly count: number; readonly sourceEpoch: number }
  >();
  const instanceTransformPool = new InstanceTransformBufferPool();
  const canvasPublication = new CanvasFramePublisher();
  const canvasConsumers = new Map<number, readonly CanvasTextureSource[]>();
  const videoConsumers = new Map<number, readonly number[]>();
  // One consuming frame and a bounded number of sealed successors.
  const flights = new Map<number, SourceFeatureFlight>();
  const skinJoints = new SkinJointReferences();
  let frameDependencies = new Set<number>();
  const waterDependencies = new WaterPublicationDependencies(world, assets);
  let revision = 0,
    disposed = false,
    failed = false;
  const receiverSession = `${identity.source}:${identity.epoch}`;
  let preparationPhase: 'idle' | 'preparing' | 'candidate' | 'settling' = 'idle';
  const phaseIs = (phase: typeof preparationPhase): boolean => preparationPhase === phase;
  let lastScannedRows = 0,
    allocations = 0;
  // One record per publication slot: it crosses with its publication and
  // returns with the frame completion, so slots never allocate in steady state.
  let storage: ArrayBuffer | undefined;
  const spareStorage: ArrayBuffer[] = [];
  let discardStorageThrough = 0;
  // Metadata of the last accepted publication; the next message omits unchanged entries.
  let acceptedMetadata: RenderPublicationMetadata | undefined;
  // Camera, light and environment entries re-extract only when their inputs change.
  const environmentGate = new EnvironmentFrameGate();
  const lightFunctionAtlasAllocator = new LightFunctionAtlasAllocator();
  const lightFunctionCandidates: LightFunctionAtlasCandidate[] = [];
  const record = (bytes: number): ArrayBuffer => {
    let value = storage;
    // A baseline-sized record must not keep crossing the Worker boundary: every
    // transfer re-registers its full capacity as external memory in both
    // realms, and that pressure forces whole-heap GC proportional to N.
    const oversized =
      value !== undefined &&
      value.byteLength > STORAGE_SHRINK_FLOOR &&
      value.byteLength > bytes * STORAGE_SHRINK_RATIO;
    if (value === undefined || value.byteLength < bytes || oversized) {
      let capacity = oversized ? 256 : Math.max(256, value?.byteLength ?? 0);
      while (capacity < bytes) capacity *= 2;
      value = new ArrayBuffer(capacity);
      allocations++;
    }
    storage = value;
    return value;
  };

  const fail = (reason: RenderPublicationError['detail']['reason'], subject: string) =>
    err(new RenderPublicationError({ reason, subject }));
  const acknowledgePrograms = (programs: RenderPublication['programs']): void => {
    if (disposed || failed) return;
    for (const program of programs) publishedPrograms.add(program.key);
  };

  /** Count a newly changed entity once under the observation reason that admitted it. */
  const addChanged = (
    changed: Set<number>,
    entity: number,
    observation: SourcePreparationObservation | undefined,
    reason: 'renderable-component-or-new' | 'hierarchy' | 'catalog-source',
  ): void => {
    const size = observation === undefined ? 0 : changed.size;
    changed.add(entity);
    observation?.count(reason, changed.size !== size);
  };

  const closeFrames = (
    videoFrames: RenderPublication['videoFrames'],
    canvasFrames: readonly PublishedCanvasFrame[],
  ): void => {
    for (const row of videoFrames) row.frame.close();
    for (const row of canvasFrames) row.frame?.close();
  };

  /**
   * One candidate preparation: source changes observed at construction, then
   * the packet and the deferred acceptance that commits its publisher state.
   */
  const editorAssistanceSourceFeature: RenderFeature<EditorAssistanceSourceFrame | undefined> =
    Object.freeze({
      identity: 'forgeax.editor-assistance',
      inactiveSourceData: undefined,
      extract: (context: RenderFeatureExtractContext) => ok(extractEditorAssistance(context)),
      assetDependencies: (data: EditorAssistanceSourceFrame | undefined) =>
        data?.meshes.map((mesh) => mesh.handle) ?? [],
      plan: () => ok({ work: [] }),
    });

  class PublicationPreparation {
    private readonly sourceFeatures = [
      ...features.map((feature) => feature.source ?? feature),
      ...(features.some(
        (feature) => (feature.source ?? feature).identity === 'forgeax.editor-assistance',
      )
        ? []
        : [editorAssistanceSourceFeature]),
    ];
    readonly sourceChanges: RenderSourceChanges | undefined;
    get batch() {
      return this.sourceChanges?.batch;
    }
    readonly changed: Set<number>;
    readonly contentChanged: Set<number>;
    readonly removed = new Set<number>();
    readonly invalidated = new Set<number>();
    private readonly instanceCandidates = new Set<number>();
    private readonly deltaInstanceEntities = new Set<number>();
    private readonly instanceTransformWrites: InstanceTransformWriteEntry[] = [];
    private readonly nextAcceptedInstances = new Map<
      number,
      { readonly count: number; readonly sourceEpoch: number }
    >();
    instanceTransforms: PublishedInstanceTransforms | undefined;
    private readonly sourceEpoch: number;
    readonly assetBatch: ReturnType<ReturnType<typeof assetObserver.read>['unwrap']>;
    readonly observedAssetRevision: number;
    // Numeric entries address the ordered changed spans. An upsert replaces its
    // value in place with the producer's matrix, preserving packet order.
    private readonly matrixRows = new Map<
      number,
      number | ArrayLike<number> | CapturedSceneTransform
    >();
    private readonly transformSpans: PresentationSpan[] = [];
    canvasFrames: readonly PublishedCanvasFrame[] = [];
    videoFrames: RenderPublication['videoFrames'] = [];
    // Dispatch entries share their material's parameter snapshot. Intern
    // both so each pass/entity does not serialize that same payload again.
    // The value table lives only for this preparation.
    private templateWork: ReturnType<typeof createTemplateWorkspace> | undefined;
    private recentReferences: MaterialReferences | undefined;
    private readonly templates: RenderPublicationTemplate[] = [];
    private readonly upserts: number[] = [];
    private nextWaterMeshOwners: Set<number> | undefined;
    private nextWaterMeshSourceState: WaterMeshSourceState | undefined;
    private readonly programs = new Map<string, RenderPublication['programs'][number]>();
    private readonly programMaterials = new Set<MaterialSnapshot>();
    private readonly nextDependencies = new Map<number, readonly number[]>();
    private readonly nextAssetVersions = new Map<
      string,
      { readonly handle: number; readonly revision: number; readonly value: Asset }
    >();
    private closure: ReturnType<PublishedAssetClosure['begin']> | undefined;
    private references: ReturnType<SkinJointReferences['prepare']> | undefined;
    private jointChanges: Set<number> | undefined;
    private retiredJoints: Set<number> | undefined;

    constructor(
      readonly baseline: boolean,
      readonly observation: SourcePreparationObservation | undefined,
    ) {
      this.sourceEpoch = readMutationEpoch(world);
      this.changed = new Set(pending);
      this.contentChanged = new Set(pending);
      if (replicaOnly || source === undefined) {
        this.sourceChanges = undefined;
        this.assetBatch = assetObserver.read().unwrap();
        this.observedAssetRevision = sourceRecords.currentRevision;
        observation?.fact('assetChanges', this.assetBatch.changes.length);
        for (const change of this.assetBatch.changes)
          if (!change.removed) this.invalidated.add(change.handle as unknown as number);
        return;
      }
      this.sourceChanges = readRenderSourceChanges(world, source, members, baseline, {
        changed: this.changed,
        content: this.contentChanged,
        removed: this.removed,
        ...(observation === undefined
          ? {}
          : {
              onChanged: (reason, inserted) => observation.count(reason, inserted),
            }),
      });
      const batch = this.sourceChanges.batch;
      lastScannedRows = batch.scannedRows;
      observation?.fact('scannedRows', batch.scannedRows);
      observation?.fact('batchIndices', batch.indices.length);
      observation?.fact('changedComponentKinds', batch.changedComponents.length);
      observation?.fact('membershipChanged', batch.membershipChanged);
      observation?.fact('pending', pending.size);
      this.assetBatch = assetObserver.read().unwrap();
      this.observedAssetRevision = sourceRecords.currentRevision;
      observation?.fact('assetChanges', this.assetBatch.changes.length);
      for (const change of this.assetBatch.changes)
        if (!change.removed) this.invalidated.add(change.handle as unknown as number);
      this.collectSourceChanges();
      if (baseline) this.addBaselineMembers();
      this.excludeClosedLevelRows();
      this.collectTransformRows();
      observation?.fact('changed', this.changed.size);
      observation?.fact('removed', this.removed.size);
      observation?.fact('invalidated', this.invalidated.size);
      observation?.fact('matrixRows', this.matrixRows.size);
      for (const entity of this.changed) {
        if (this.contentChanged.has(entity)) pending.add(entity);
        else {
          pendingInstances.add(entity);
          this.instanceCandidates.add(entity);
        }
      }
      for (const entity of pendingInstances) {
        if (!this.removed.has(entity) && members.has(entity)) this.instanceCandidates.add(entity);
      }
    }

    private excludeClosedLevelRows(): void {
      if (ownsClosedLevelRow === undefined) return;
      for (const entity of this.changed) {
        if (!ownsClosedLevelRow(entity)) continue;
        if (members.has(entity))
          throw new Error('A closed Level cannot claim an already published renderable');
        this.changed.delete(entity);
        this.contentChanged.delete(entity);
        pending.delete(entity);
        pendingInstances.delete(entity);
      }
    }

    private templateWorkspace(): ReturnType<typeof createTemplateWorkspace> {
      this.templateWork ??= createTemplateWorkspace();
      return this.templateWork;
    }

    private collectSourceChanges(): void {
      if (this.sourceChanges === undefined) return;
      const changes = this.sourceChanges.changes;
      for (const entity of changes.retiredTransforms) skinJoints.mark(entity);
      if (this.observation !== undefined)
        for (let index = 0; index < changes.meshFilterWrites; index++)
          this.observation.count('mesh-filter-write');
    }

    private addBaselineMembers(): void {
      for (const entity of members) {
        this.changed.add(entity);
        this.contentChanged.add(entity);
      }
      if (source === undefined) return;
      for (const { entity } of source.entities.values())
        if (isRenderableMember(world, entity)) {
          addChanged(this.changed, entity, this.observation, 'catalog-source');
          this.contentChanged.add(entity);
        }
    }

    private collectTransformRows(): void {
      if (transforms === undefined) return;
      collectPresentationTransformSpans(
        world,
        transforms,
        this.transformSpans,
        (entities, firstMatrix) => {
          for (let i = 0; i < entities.length; i++) {
            const entity = entities[i] as number;
            const joint = skinJoints.mark(entity);
            if (this.removed.has(entity)) continue;
            const member = members.has(entity);
            if (member) pending.add(entity);
            if ((member || joint) && firstMatrix !== undefined)
              this.matrixRows.set(entity, firstMatrix + i);
          }
        },
      );
    }

    private readonly keyValue = (key: string, value: unknown): unknown =>
      key === 'paramSnapshot' && value !== null && typeof value === 'object'
        ? this.valueId(value, true)
        : publicationKeyValue(key, value);

    private valueId(object: object, parameters = false): number {
      const cached = this.templateWorkspace().valueIds.get(object);
      if (cached !== undefined) return cached;
      const value = JSON.stringify(object, parameters ? publicationKeyValue : this.keyValue);
      let id = this.templateWorkspace().values.get(value);
      if (id === undefined) {
        id = this.templateWorkspace().values.size;
        this.templateWorkspace().values.set(value, id);
      }
      this.templateWorkspace().valueIds.set(object, id);
      return id;
    }

    private publicationClosure(): ReturnType<PublishedAssetClosure['begin']> {
      this.closure ??= assetClosure.begin(assets);
      return this.closure;
    }

    private publishMaterial(resource: MaterialResource): number {
      let id = materialIds.get(resource);
      if (id === undefined) {
        if (nextMaterialId > 0xffffffff)
          throw new Error('material publication identity capacity exhausted');
        id = nextMaterialId++;
        materialIds.set(resource, id);
      }
      materialSources.set(id, resource);
      if (materialRecords.get(id)?.snapshot !== resource.snapshot)
        materialRows.set(id, resource.snapshot);
      return id;
    }

    private publishProgram(key: string): void {
      if (publishedPrograms.has(key) || this.programs.has(key)) return;
      const row = capturePublicationProgram(assets, key);
      this.programs.set(key, row);
      for (const reference of row.shader.variantReferences ?? [])
        this.publishProgram(reference.identifier);
    }

    /**
     * Changed entities minus new, self-hidden renderables whose mesh is still
     * being prepared. Those stay pending and publish once the receiver holds the
     * prepared payload (or the preparation ends), never as a hidden clone first.
     */
    private withoutPreparingRenderables(): Set<number> {
      if (preparingMesh === undefined || this.contentChanged.size === 0) return this.contentChanged;
      let kept: Set<number> | undefined;
      for (const entity of this.contentChanged) {
        if (!this.waitsForPreparation(entity)) continue;
        kept ??= new Set(this.contentChanged);
        kept.delete(entity);
      }
      if (kept !== undefined)
        this.observation?.fact('preparingRenderables', this.contentChanged.size - kept.size);
      return kept ?? this.contentChanged;
    }

    private promoteToContentExtraction(entity: number, extracted: Set<number>): void {
      extracted.add(entity);
      this.contentChanged.add(entity);
      pending.add(entity);
    }

    /**
     * Route same-count `Instances` edits through the transferable binary delta
     * payload so unchanged structural templates are never re-cloned.
     */
    private collectInstanceDeltas(extracted: Set<number>): void {
      for (const entity of this.instanceCandidates) {
        if (this.removed.has(entity) || extracted.has(entity)) continue;
        const accepted = acceptedInstances.get(entity);
        if (!members.has(entity) || accepted === undefined || acceptedWaterMeshOwners.has(entity)) {
          this.promoteToContentExtraction(entity, extracted);
          continue;
        }
        const view = readRenderArrayView(world, entity as EntityHandle, Instances, 'transforms');
        if (view === undefined || view.length !== accepted.count * INSTANCE_TRANSFORM_FLOATS) {
          this.promoteToContentExtraction(entity, extracted);
          continue;
        }
        const change = readArrayRangesChangedSince(
          world,
          entity as EntityHandle,
          Instances,
          'transforms',
          accepted.sourceEpoch,
        );
        const ranges = coalesceInstanceTransformRanges(change, accepted.count);
        if (ranges.length > 0 && !areInstanceTransformRangesFinite(view, ranges)) {
          this.promoteToContentExtraction(entity, extracted);
          continue;
        }
        this.deltaInstanceEntities.add(entity);
        this.nextAcceptedInstances.set(entity, {
          count: accepted.count,
          sourceEpoch: this.sourceEpoch,
        });
        if (ranges.length > 0) {
          this.instanceTransformWrites.push({
            entityKey: entity,
            totalCount: accepted.count,
            source: view,
            ranges,
          });
        }
      }
    }

    private collectRemovedUnemitted(
      frame: ReturnType<typeof extractSource>,
      hasWaterRefresh: boolean,
    ): void {
      const emitted = new Set(frame.renderables.map((row) => row.entityKey));
      // An unchanged accepted water owner or instance-delta row is omitted from upserts.
      for (const entity of this.changed) {
        if (
          members.has(entity) &&
          !emitted.has(entity) &&
          !this.deltaInstanceEntities.has(entity) &&
          !(hasWaterRefresh === false && acceptedWaterMeshOwners.has(entity))
        )
          this.removed.add(entity);
      }
      for (const entity of this.removed) this.matrixRows.delete(entity);
    }

    private stripTemplateInstances(
      row: RenderableSnapshot,
      snapshot: RenderPublicationTemplate['snapshot'],
    ): RenderPublicationTemplate['snapshot'] {
      const instances = row.instances;
      if (instances === undefined) return snapshot;
      const entityKey = row.entityKey;
      const totalCount = instances.instanceCount;
      const accepted = acceptedInstances.get(entityKey);
      const sameCount = !this.baseline && accepted !== undefined && accepted.count === totalCount;
      let ranges = totalCount > 0 ? [{ start: 0, end: totalCount }] : [];
      if (sameCount) {
        const change = readArrayRangesChangedSince(
          world,
          entityKey as EntityHandle,
          Instances,
          'transforms',
          accepted.sourceEpoch,
        );
        ranges = coalesceInstanceTransformRanges(change, totalCount);
      }
      this.nextAcceptedInstances.set(entityKey, {
        count: totalCount,
        sourceEpoch: this.sourceEpoch,
      });
      if (ranges.length > 0) {
        this.instanceTransformWrites.push({
          entityKey,
          totalCount,
          source: instances.transforms,
          ranges,
        });
      }
      return {
        ...snapshot,
        instances: {
          ...instances,
          transforms: EMPTY_INSTANCE_TRANSFORMS,
        },
      };
    }

    private waitsForPreparation(entity: number): boolean {
      if (members.has(entity) || preparingMesh === undefined) return false;
      const handle = entity as EntityHandle;
      if (!world.hasComponent(handle, MeshFilter) || !world.hasComponent(handle, Visibility))
        return false;
      if (world.get(handle, Visibility).unwrap().state !== VisibilityStateValue.hidden)
        return false;
      const mesh = world.get(handle, MeshFilter).unwrap().assetHandle as number | undefined;
      return mesh !== undefined && preparingMesh(mesh);
    }

    private publishPrograms(materials: readonly MaterialSnapshot[]): void {
      for (const material of materials) {
        if (this.programMaterials.has(material)) continue;
        this.programMaterials.add(material);
        for (const key of publicationMaterialProgramKeys(material)) this.publishProgram(key);
      }
    }

    private copyReplicaField(
      component: Component,
      entity: EntityHandle,
      field: string,
      value: unknown,
      baseline: boolean,
    ): { readonly handled: true; readonly value: unknown } | undefined {
      if (component !== Instances || field !== 'transforms') return undefined;
      if (
        !(value instanceof Float32Array) ||
        value.length < INSTANCE_TRANSFORM_FLOATS ||
        value.length % INSTANCE_TRANSFORM_FLOATS !== 0
      ) {
        return undefined;
      }
      const entityKey = entity as number;
      if (this.nextAcceptedInstances.has(entityKey)) return { handled: true, value: null };
      const totalCount = value.length / INSTANCE_TRANSFORM_FLOATS;
      const accepted = acceptedInstances.get(entityKey);
      const sameCount = !baseline && accepted !== undefined && accepted.count === totalCount;
      let ranges = [{ start: 0, end: totalCount }];
      if (sameCount) {
        const change = readArrayRangesChangedSince(
          world,
          entity,
          Instances,
          'transforms',
          accepted.sourceEpoch,
        );
        ranges = coalesceInstanceTransformRanges(change, totalCount);
      }
      if (ranges.length > 0 && !areInstanceTransformRangesFinite(value, ranges)) return undefined;
      this.nextAcceptedInstances.set(entityKey, {
        count: totalCount,
        sourceEpoch: this.sourceEpoch,
      });
      if (ranges.length > 0) {
        this.instanceTransformWrites.push({
          entityKey,
          totalCount,
          source: value,
          ranges,
        });
      }
      return { handled: true, value: null };
    }

    private pruneReplicaAcceptedInstances(delta: WorldReplicaDelta): void {
      if (delta.baseline) acceptedInstances.clear();
      if (delta.removed.length > 0 && acceptedInstances.size > 0) {
        const removedSlots = new Set(delta.removed);
        for (const entityKey of [...acceptedInstances.keys()]) {
          if (removedSlots.has(entityKey & REPLICA_SLOT_MASK)) acceptedInstances.delete(entityKey);
        }
      }
      if (REPLICA_INSTANCES_INDEX < 0) return;
      for (const section of delta.sections) {
        if (section.component !== REPLICA_INSTANCES_INDEX) continue;
        for (const absent of section.absent) acceptedInstances.delete(absent);
        for (let i = 0; i < section.entities.length; i++) {
          const entityKey = section.entities[i] as number;
          const value = section.values[i];
          if (value !== undefined && value.transforms !== null) {
            acceptedInstances.delete(entityKey);
          }
        }
      }
    }

    private commitReplicaInstances(delta: WorldReplicaDelta): void {
      this.pruneReplicaAcceptedInstances(delta);
      for (const [entityKey, state] of this.nextAcceptedInstances) {
        acceptedInstances.set(entityKey, state);
      }
    }

    private buildLightFunctionAtlasStats(
      metadata: RenderPublicationMetadata,
    ): LightFunctionAtlasStatsData {
      const lfCandidates = collectLightFunctionCandidates(metadata.lights, lightFunctionCandidates);
      const lfExtendedAvailable =
        capabilities?.storageBuffer === true &&
        extendedLightingSampledTextureCapacityAvailable(limits?.maxSampledTexturesPerShaderStage);
      const lfCameraPos = metadata.cameras[0]?.position ?? ([0, 0, 0] as const);
      const lfPlan = lightFunctionAtlasAllocator.planFrame({
        settings: metadata.lightFunctionAtlasSettings ?? DEFAULT_LIGHT_FUNCTION_ATLAS_SETTINGS,
        extendedLightingAvailable: lfExtendedAvailable,
        cameraPosition: lfCameraPos,
        candidates: lfCandidates,
      });
      return Object.freeze({
        ...lfPlan.stats,
        slotAssignments: Object.freeze([...lfPlan.stats.slotAssignments]),
      });
    }

    private prepareReplicaOnly(
      sampleTimeSeconds: number,
      temporalReset: boolean,
    ): Result<RenderPublicationCandidate, RenderPublicationError> {
      const observation = this.observation;
      observation?.phase('extract');
      environmentGate.assetsChanged = this.baseline || this.assetBatch.changes.length > 0;
      const frame = extractSource(world, assets, caches, {
        ...(capabilities === undefined ? {} : renderMaterialContext(capabilities, limits)),
        materialProgramDemand,
        cull: 'none',
        retainHidden: true,
        renderables: 'none',
        environmentGate,
      });
      observation?.phase('feature');
      const featureRows = this.extractFeatureRows(frame);
      observation?.phase('packet');
      const nextFrameDependencies = this.collectFrameDependencies(frame, featureRows);
      const {
        renderables: _rows,
        waterMeshOwnerRefreshes: _waterMeshOwnerRefreshes,
        dispatch: _dispatch,
        visibilitySnapshot: _visibility,
        hiddenEntityReports: _hidden,
        ...extractedMetadata
      } = frame;
      const metadata = retainStatistics(extractedMetadata, acceptedMetadata);
      this.updateAssetClosure(EMPTY_REMOVED_SET, nextFrameDependencies);
      const replica = this.readReplica();
      this.instanceTransforms = packInstanceTransforms(
        this.instanceTransformWrites,
        instanceTransformPool,
      );
      const preparedRows: PreparedAssetRow[] = [];
      const assetRows =
        this.closure?.rows((handle, rev) =>
          this.referencePreparedMesh(handle, rev, preparedRows),
        ) ?? EMPTY_ASSET_ROWS;
      const retired = this.closure?.retired() ?? EMPTY_IDENTITIES;
      const materialProjections = this.collectMaterialProjections(assetRows);
      const media = replicaMedia.stage(assetRows, retired, assets);
      const targets = targetSnapshot();
      const targetSources = targets.length > 0 ? media.targetSources : [];
      this.videoFrames = media.hasVideoMaterials
        ? publicationVideoFrames(
            world,
            collectReplicaVideoConsumers(world, media.videoClipsByMaterial),
          )
        : [];
      observation?.fact('preparedAssets', preparedRows.length);
      const columns = this.recordColumns();
      const surfaceInput = surfaceDynamicInputOf(world);
      const surfaceDynamicInputs =
        surfaceInput === undefined
          ? []
          : [captureSurfaceDynamicInput(surfaceInput, world.identity).unwrap()];
      const packet: RenderPublication = {
        ...identity,
        materials: EMPTY_MATERIAL_ROWS,
        retiredMaterials: EMPTY_IDENTITIES,
        revision: revision + 1,
        base: revision,
        baseline: this.baseline,
        time: { ...world.getResource(Time) },
        sampleTimeSeconds,
        temporalReset,
        transparentSort: getTransparentSortConfig(world),
        metadata,
        templates: this.templates,
        videoFrames: this.videoFrames,
        targets,
        targetSources,
        features: featureRows,
        ...(surfaceDynamicInputs.length ? { surfaceDynamicInputs } : {}),
        replica: replica.delta,
        ...(this.instanceTransforms === undefined
          ? {}
          : { instanceTransforms: this.instanceTransforms }),
        assetVersions: this.addedAssetVersions(),
        retiredAssetVersions: this.retiredAssetVersions(),
        programs: [...this.programs.values()],
        ...columns,
        ...(preparedRows.length === 0 ? {} : { preparedAssets: preparedRows }),
        assets: assetRows.map(([handle, value, rev]) =>
          this.packetAsset(handle, value, rev, materialProjections, retired),
        ),
        retiredAssets: retired as number[],
        assetPatches: this.assetPatches(),
      };
      observation?.fact('assets', packet.assets.length);
      const message = encodeRenderPublication(packet, acceptedMetadata);
      observation?.phase('candidate');
      preparationPhase = 'candidate';
      let closed = false;
      return ok({
        packet,
        message,
        ...(observation === undefined ? {} : { observation }),
        accept: () => {
          if (closed || disposed || failed)
            throw new RenderPublicationError({ reason: 'revision', subject: 'closed candidate' });
          preparationPhase = 'settling';
          try {
            observation?.phase('accept');
            this.assetBatch.accept();
            replica.accept();
            media.commit();
            assetVersions = this.nextAssetVersions;
            commitMaterialProjections(retired, materialProjections);
            this.closure?.commit();
            for (const row of featureRows) {
              if (row.fullscreen !== undefined)
                publishedFullscreenFeatures.set(row.identity, row.fullscreen);
            }
            for (const key of this.programs.keys()) publishedPrograms.add(key);
            closed = true;
            revision++;
            acceptedMetadata = packet.metadata;
            flights.set(revision, {
              features: featureRows,
              owners: this.sourceFeatures,
              lightFunctionAtlasStats: this.buildLightFunctionAtlasStats(packet.metadata),
              hasInstanceTransforms: this.instanceTransforms !== undefined,
              phase: 'accepted',
            });
            storage = spareStorage.pop();
            closeFrames(this.videoFrames, this.canvasFrames);
            frameDependencies = nextFrameDependencies;
            this.commitReplicaInstances(replica.delta);
            observation?.finish('accepted');
            activeObservation = undefined;
          } catch (cause) {
            failed = true;
            closed = true;
            throw this.acceptanceFailure(cause);
          } finally {
            preparationPhase = 'idle';
          }
        },
        discard: () => {
          if (closed) return;
          closed = true;
          preparationPhase = 'settling';
          try {
            for (const row of featureRows) {
              if (row.failure !== undefined) continue;
              this.sourceFeatures
                .find((feature) => feature.identity === row.identity)
                ?.onSourceFrameDiscarded?.(row.data);
            }
            closeFrames(this.videoFrames, this.canvasFrames);
            if (this.instanceTransforms !== undefined) {
              instanceTransformPool.recycle(this.instanceTransforms.buffer);
              this.instanceTransforms = undefined;
            }
            observation?.finish('discarded');
          } finally {
            activeObservation = undefined;
            preparationPhase = 'idle';
          }
        },
      });
    }

    prepare(
      sampleTimeSeconds: number,
      temporalReset: boolean,
      waterMeshViewFacts?: WaterMeshViewFacts,
    ): Result<RenderPublicationCandidate, RenderPublicationError> {
      if (replicaOnly) return this.prepareReplicaOnly(sampleTimeSeconds, temporalReset);
      const observation = this.observation;
      observation?.phase('extract');
      const extracted = new Set(this.withoutPreparingRenderables());
      for (const entity of this.removed)
        if (acceptedWaterMeshOwners.has(entity)) extracted.add(entity);
      changedMaterialSources.clear();
      const resources = worldRenderResources(world);
      for (const { cache } of caches.values())
        cache.collectSourceChanges(
          resources,
          this.assetBatch.changes,
          changedMaterialSources,
          'source',
        );
      for (const handle of changedMaterialSources) dependencies.collect(handle, extracted);
      changedMaterialSources.clear();
      if (acceptedWaterMeshOwners.size !== 0)
        for (const handle of this.invalidated)
          dependencies.collect(handle, extracted, acceptedWaterMeshOwners);
      this.collectInstanceDeltas(extracted);
      environmentGate.assetsChanged = this.baseline || this.assetBatch.changes.length > 0;
      const frame = extractSource(world, assets, caches, {
        ...(capabilities === undefined ? {} : renderMaterialContext(capabilities, limits)),
        materialProgramDemand,
        cull: 'none',
        retainHidden: true,
        renderables: extracted.size ? { kind: 'partial', entities: extracted } : 'none',
        ...(acceptedWaterMeshSourceState === undefined
          ? {}
          : { waterMeshSourceState: acceptedWaterMeshSourceState }),
        ...(waterMeshViewFacts === undefined ? {} : { waterMeshViewFacts }),
        environmentGate,
      });
      const waterRefresh = frame.waterMeshOwnerRefreshes?.find((refresh) => refresh.worldId === 0);
      const captureWaterOwnerRefresh = () => {
        if (waterRefresh !== undefined) {
          const currentWaterOwners = new Set(waterRefresh.ownerEntityKeys);
          const ordinaryRenderableEntities = new Set(
            frame.renderables
              .filter((renderable) => renderable.waterMeshSource === undefined)
              .map((renderable) => renderable.entityKey),
          );
          for (const entity of acceptedWaterMeshOwners) {
            if (!currentWaterOwners.has(entity) && !ordinaryRenderableEntities.has(entity))
              this.removed.add(entity);
            else this.removed.delete(entity);
          }
          for (const entity of currentWaterOwners) this.removed.delete(entity);
          this.nextWaterMeshOwners = currentWaterOwners;
          this.nextWaterMeshSourceState = {
            system: waterRefresh.system,
            inputKey: waterRefresh.inputKey,
            ownerEntityKeys: [...currentWaterOwners],
            ownerSources: waterRefresh.ownerSources,
          };
        } else {
          // The unchanged input key includes current WaterBody membership and liveness.
          for (const entity of acceptedWaterMeshOwners) this.removed.delete(entity);
        }
      };
      captureWaterOwnerRefresh();
      observation?.phase('templates');
      observation?.fact('renderables', frame.renderables.length);
      this.invalidatePlanarRouting();
      this.republishInvalidatedMaterials();
      const unsupported = this.addRenderableTemplates(frame);
      if (unsupported !== undefined) return fail('unsupported', unsupported);
      observation?.phase('feature');
      const featureRows = this.extractFeatureRows(frame);
      observation?.phase('packet');
      const nextFrameDependencies = this.collectFrameDependencies(frame, featureRows);
      this.collectRemovedUnemitted(frame, waterRefresh !== undefined);
      this.prepareJointUpdates(frame);
      const consumers = projectTextureConsumers(
        videoConsumers,
        canvasConsumers,
        this.removed,
        frame.renderables,
      );
      this.videoFrames = publicationVideoFrames(world, consumers.videos);
      this.canvasFrames = canvasPublication.prepare(consumers.canvases);
      const {
        renderables: _rows,
        waterMeshOwnerRefreshes: _waterMeshOwnerRefreshes,
        dispatch: _dispatch,
        visibilitySnapshot: _visibility,
        hiddenEntityReports: _hidden,
        ...extractedMetadata
      } = frame;
      const metadata = retainStatistics(extractedMetadata, acceptedMetadata);
      const removedConsumers = new Set([...this.removed, ...this.nextDependencies.keys()]);
      this.updateAssetClosure(removedConsumers, nextFrameDependencies);
      const replica = this.readReplica();
      this.instanceTransforms = packInstanceTransforms(
        this.instanceTransformWrites,
        instanceTransformPool,
      );
      const preparedRows: PreparedAssetRow[] = [];
      const assetRows =
        this.closure?.rows((handle, revision) =>
          this.referencePreparedMesh(handle, revision, preparedRows),
        ) ?? EMPTY_ASSET_ROWS;
      const retired = this.closure?.retired() ?? EMPTY_IDENTITIES;
      const materialProjections = this.collectMaterialProjections(assetRows);
      this.holdMaterials();
      const referencedMaterials = referencedMaterialRows();
      this.referenceMaterialSources(referencedMaterials);
      const retiredMaterials = retiredMaterialIds();
      const publishedMaterials = publishedMaterialRows();
      observation?.fact('preparedAssets', preparedRows.length);
      const columns = this.recordColumns();
      const drawParameters = this.prepareDrawParameters(removedConsumers);
      observation?.phase('packet');
      const surfaceInput = surfaceDynamicInputOf(world);
      const surfaceDynamicInputs =
        surfaceInput === undefined
          ? []
          : [captureSurfaceDynamicInput(surfaceInput, world.identity).unwrap()];
      const packet: RenderPublication = {
        ...identity,
        materials: publishedMaterials.map(({ id, value }) => ({
          id,
          value:
            value.sourceAssets === undefined
              ? value
              : { ...value, sourceAssets: materialSourceReferences(value.sourceAssets) },
        })),
        retiredMaterials,
        revision: revision + 1,
        base: revision,
        baseline: this.baseline,
        time: { ...world.getResource(Time) },
        sampleTimeSeconds,
        temporalReset,
        transparentSort: getTransparentSortConfig(world),
        metadata,
        templates: this.templates,
        videoFrames: this.videoFrames,
        ...(this.canvasFrames.length > 0 ? { canvasFrames: this.canvasFrames } : {}),
        targets: targetSnapshot(),
        targetSources: publicationTargetSources(referencedMaterials),
        features: featureRows,
        ...(surfaceDynamicInputs.length ? { surfaceDynamicInputs } : {}),
        drawParameters: drawParameters?.packet,
        replica: replica.delta,
        ...(this.instanceTransforms === undefined
          ? {}
          : { instanceTransforms: this.instanceTransforms }),
        assetVersions: this.addedAssetVersions(),
        retiredAssetVersions: this.retiredAssetVersions(),
        programs: [...this.programs.values()],
        ...columns,
        ...(preparedRows.length === 0 ? {} : { preparedAssets: preparedRows }),
        assets: assetRows.map(([handle, value, revision]) =>
          this.packetAsset(handle, value, revision, materialProjections, retired),
        ),
        retiredAssets: retired as number[],
        assetPatches: this.assetPatches(),
      };
      observation?.fact('assets', packet.assets.length);
      observation?.fact('templates', this.templates.length);
      observation?.fact('upsertRows', this.upserts.length / 2);
      const message = encodeRenderPublication(packet, acceptedMetadata);
      observation?.phase('candidate');
      this.sourceChanges?.validate();
      drawParameters?.validate();
      preparationPhase = 'candidate';
      let closed = false;
      return ok({
        packet,
        message,
        ...(observation === undefined ? {} : { observation }),
        accept: () => {
          if (closed || disposed || failed)
            throw new RenderPublicationError({ reason: 'revision', subject: 'closed candidate' });
          preparationPhase = 'settling';
          try {
            observation?.phase('accept');
            drawParameters?.validate();
            this.sourceChanges?.accept();
            drawParameters?.accept();
            this.assetBatch.accept();
            replica.accept();
            assetVersions = this.nextAssetVersions;
            commitMaterialProjections(retired, materialProjections);
            this.closure?.commit();
            commitMaterialRecords(publishedMaterials);
            commitEntityMaterials(this.removed);
            for (const row of featureRows) {
              if (row.fullscreen !== undefined)
                publishedFullscreenFeatures.set(row.identity, row.fullscreen);
            }
            for (const key of this.programs.keys()) publishedPrograms.add(key);
            closed = true;
            revision++;
            acceptedMetadata = packet.metadata;
            const lfCandidates = collectLightFunctionCandidates(
              packet.metadata.lights,
              lightFunctionCandidates,
            );
            const lfExtendedAvailable =
              capabilities?.storageBuffer === true &&
              extendedLightingSampledTextureCapacityAvailable(
                limits?.maxSampledTexturesPerShaderStage,
              );
            const lfCameraPos = packet.metadata.cameras[0]?.position ?? ([0, 0, 0] as const);
            const lfPlan = lightFunctionAtlasAllocator.planFrame({
              settings:
                packet.metadata.lightFunctionAtlasSettings ?? DEFAULT_LIGHT_FUNCTION_ATLAS_SETTINGS,
              extendedLightingAvailable: lfExtendedAvailable,
              cameraPosition: lfCameraPos,
              candidates: lfCandidates,
            });
            const lfStats: LightFunctionAtlasStatsData = Object.freeze({
              ...lfPlan.stats,
              slotAssignments: Object.freeze([...lfPlan.stats.slotAssignments]),
            });
            flights.set(revision, {
              features: featureRows,
              owners: this.sourceFeatures,
              lightFunctionAtlasStats: lfStats,
              hasInstanceTransforms: this.instanceTransforms !== undefined,
              phase: 'accepted',
            });
            storage = spareStorage.pop();
            closeFrames(this.videoFrames, this.canvasFrames);
            if (consumers.videos instanceof TextureConsumerEdits) consumers.videos.accept();
            canvasPublication.accept(this.canvasFrames, revision);
            if (consumers.canvases instanceof TextureConsumerEdits) consumers.canvases.accept();
            frameDependencies = nextFrameDependencies;
            this.commitMembership(replica.delta);
            if (this.nextWaterMeshOwners !== undefined) {
              acceptedWaterMeshOwners.clear();
              for (const entity of this.nextWaterMeshOwners) acceptedWaterMeshOwners.add(entity);
              acceptedWaterMeshSourceState = this.nextWaterMeshSourceState;
            }
            observation?.finish('accepted');
            activeObservation = undefined;
          } catch (cause) {
            failed = true;
            closed = true;
            throw this.acceptanceFailure(cause);
          } finally {
            preparationPhase = 'idle';
          }
        },
        discard: () => {
          if (closed) return;
          closed = true;
          preparationPhase = 'settling';
          this.sourceChanges?.discard();
          try {
            for (const row of featureRows) {
              if (row.failure !== undefined) continue;
              this.sourceFeatures
                .find((feature) => feature.identity === row.identity)
                ?.onSourceFrameDiscarded?.(row.data);
            }
            closeFrames(this.videoFrames, this.canvasFrames);
            if (this.instanceTransforms !== undefined) {
              instanceTransformPool.recycle(this.instanceTransforms.buffer);
              this.instanceTransforms = undefined;
            }
            observation?.finish('discarded');
          } finally {
            activeObservation = undefined;
            preparationPhase = 'idle';
          }
        },
      });
    }

    private prepareDrawParameters(membershipChanges: ReadonlySet<number>) {
      if (drawParameterSource === undefined) {
        const component = drawParameterComponent(world);
        if (component === undefined) return undefined;
        drawParameterSource = new DrawParameterPublisher(world, component);
      }
      const candidate = drawParameterSource.prepare(
        (entity) =>
          !this.removed.has(entity) && (this.nextDependencies.has(entity) || members.has(entity)),
        membershipChanges,
      );
      this.observation?.fact('drawParameterRows', candidate?.packet?.entities.length ?? 0);
      this.observation?.fact('retiredDrawParameters', candidate?.packet?.removed.length ?? 0);
      return candidate;
    }

    /**
     * Adding or removing a PlanarReflection capture changes no entity or
     * asset, yet planar receivers drop or regain their Deferred pass with it.
     * Republish every cached receiver routed for the other demand.
     */
    private invalidatePlanarRouting(): void {
      const demanded = planarCaptureDemanded(world);
      if (planarDemand === demanded) return;
      planarDemand = demanded;
      for (const { cache } of caches.values()) cache.collectPlanarReceivers(this.invalidated);
    }

    private republishInvalidatedMaterials(): void {
      // Source extraction can admit new closures or edit assets after the opening observation.
      // Keep the original acceptance cursor so a late publication also reaches the following frame.
      const changes =
        this.observedAssetRevision === sourceRecords.currentRevision
          ? this.assetBatch.changes
          : assetObserver.read().unwrap().changes;
      const resources = worldRenderResources(world);
      for (const { cache } of caches.values())
        cache.collectSourceChanges(resources, changes, this.invalidated, 'all');
      for (const handle of this.invalidated) {
        for (const { cache, geometry, vertexColor } of caches.values()) {
          if (!cache.has(handle)) continue;
          const previous = cache.get(handle);
          const retained = previous === undefined ? undefined : materialResource(previous.snapshot);
          const retainedId = retained === undefined ? undefined : materialIds.get(retained);
          const context =
            capabilities === undefined
              ? undefined
              : renderMaterialContext(capabilities, limits).materialContext;
          try {
            const snapshot = resolveMaterialSnapshot(
              handle,
              resources,
              assets,
              undefined,
              cache,
              context === undefined ? undefined : { ...context, geometry },
              undefined,
              vertexColor,
              geometry,
              materialProgramDemand,
            );
            const resource = MaterialResource.from(snapshot);
            const id = materialIds.get(resource);
            if (id !== undefined && materialRecords.has(id)) {
              this.publishMaterial(resource);
              this.publishPrograms([snapshot]);
            }
          } catch (cause) {
            if (
              previous === undefined ||
              retainedId === undefined ||
              !materialRecords.has(retainedId)
            )
              throw cause;
            retained?.adopt(previous.snapshot);
            cache.set(handle, { ...previous, retry: { cause } });
            createWorldInternalView(world)._routeError(cause, {
              severity: Severity.Error,
              systemName: 'RenderPublisher.material-admission',
            });
          }
        }
      }
    }

    /** Grouping is synchronous: no temporary column escapes template admission. */
    private addRenderableTemplates(frame: ReturnType<typeof extractSource>): string | undefined {
      const count = frame.renderables.length;
      if (count === 0) return undefined;
      const entries: readonly DispatchEntry[] = Array.isArray(frame.dispatch)
        ? frame.dispatch
        : [...frame.dispatch];
      const words = count * 2 + 1 + entries.length;
      // A tiny factory is cheaper than a scope/Result/view. Large grouping
      // uses the World's bounded arena through the end of this exact reader.
      if (words < 256) return this.groupRenderableTemplates(frame, entries, new Int32Array(words));
      return world
        .withFrameArena(() => {
          const allocated = world.frameArena.alloc(Int32Array, words);
          if (!allocated.ok) return allocated;
          return ok(this.groupRenderableTemplates(frame, entries, allocated.value));
        })
        .unwrap();
    }

    private groupRenderableTemplates(
      frame: ReturnType<typeof extractSource>,
      entries: readonly DispatchEntry[],
      storage: Int32Array,
    ): string | undefined {
      const meshCounts = new Map<number, number>();
      for (const row of frame.renderables)
        if (row.assetHandle !== undefined)
          meshCounts.set(row.assetHandle, (meshCounts.get(row.assetHandle) ?? 0) + 1);
      const count = frame.renderables.length;
      const cursorBase = count + 1;
      const orderBase = count * 2 + 1;
      storage.fill(0, 0, cursorBase);
      for (const entry of entries)
        if (entry.renderableIndex >= 0 && entry.renderableIndex < count)
          storage[entry.renderableIndex + 1] = (storage[entry.renderableIndex + 1] as number) + 1;
      for (let i = 0; i < count; i++) {
        storage[i + 1] = (storage[i + 1] as number) + (storage[i] as number);
        storage[cursorBase + i] = storage[i] as number;
      }
      for (let i = 0; i < entries.length; i++) {
        const renderable = (entries[i] as DispatchEntry).renderableIndex;
        if (renderable < 0 || renderable >= count) continue;
        const cursor = cursorBase + renderable;
        storage[orderBase + (storage[cursor] as number)] = i;
        storage[cursor] = (storage[cursor] as number) + 1;
      }
      const checked = new Set<MaterialResource>();
      const rowDispatch = { entries, order: storage, start: 0, end: 0 };
      for (let i = 0; i < count; i++) {
        const row = frame.renderables.at(i) as RenderableSnapshot;
        const unsupported = unsupportedRenderableSource(row, checked);
        if (unsupported !== undefined) return unsupported;
        rowDispatch.start = orderBase + (storage[i] as number);
        rowDispatch.end = orderBase + (storage[i + 1] as number);
        this.addRenderableTemplate(row, rowDispatch, meshCounts);
      }
      return undefined;
    }

    private addRenderableTemplate(
      row: RenderableSnapshot,
      rowDispatch: RowDispatch,
      meshCounts: ReadonlyMap<number, number>,
    ): void {
      const { entityKey, transform, material, materials, materialOverrides } = row;
      const references = this.materialReferences(material, materials, materialOverrides);
      nextMaterialDependencies.set(entityKey, references.dependencies);
      const shareable = this.shareable(row, meshCounts);
      // extractSource owns these plain source-row envelopes. Compare the exact
      // publication fields before constructing another envelope on a hit.
      const bucketKey = shareable ? `${row.assetHandle}|${references.key}` : undefined;
      const bucket =
        bucketKey === undefined
          ? undefined
          : this.templateWorkspace().templateBuckets.get(bucketKey);
      let snapshot: RenderPublicationTemplate['snapshot'] | undefined;
      let known =
        bucket === undefined
          ? undefined
          : this.matchRowTemplate(row, references, rowDispatch, bucket);
      let template: RenderPublicationTemplate | undefined;
      let key: string | undefined;
      if (known === undefined) {
        snapshot = this.stripTemplateInstances(row, renderableTemplateSnapshot(row, references));
        template = { snapshot, dispatch: strippedDispatch(rowDispatch) };
        if (shareable) {
          key = this.templateKey(template);
          known = this.templateWorkspace().templateIds.get(key);
        }
      }
      if (known !== undefined && bucketKey !== undefined && bucket?.includes(known) !== true)
        this.addTemplateBucket(bucketKey, known);
      if (known === undefined && template !== undefined) {
        const index = this.templates.length;
        this.templates.push(template);
        this.publishPrograms(
          [
            ...row.materials,
            ...(materialOverrides ?? []).filter((resource) => resource !== undefined),
          ].map((resource) => resource.snapshot),
        );
        known = { index, dependencies: renderableAssetRoots(row) };
        if (key !== undefined) this.templateWorkspace().templateIds.set(key, known);
        if (bucketKey !== undefined) this.addTemplateBucket(bucketKey, known);
      }
      if (known === undefined) throw new Error('renderable template was not published');
      this.upserts.push(entityKey, known.index);
      this.matrixRows.set(entityKey, CapturedSceneTransform.storage(transform));
      this.nextDependencies.set(entityKey, known.dependencies);
    }

    /**
     * Published material ids of one row. Consecutive rows of one template carry
     * equal material lists; they share the previous row's id lists and
     * dependency list instead of rebuilding them.
     */
    private materialReferences(
      material: MaterialResource,
      materials: readonly MaterialResource[],
      overrides: readonly (MaterialResource | undefined)[] | undefined,
    ): MaterialReferences {
      const recent = this.recentReferences;
      if (
        recent !== undefined &&
        recent.source === material &&
        sameList(recent.sources, materials) &&
        sameList(recent.overrideSources, overrides)
      )
        return recent;
      const ids = materials.map((resource) => this.publishMaterial(resource));
      const overrideIds = overrides?.map((resource) =>
        resource === undefined ? 0 : this.publishMaterial(resource),
      );
      const id = this.publishMaterial(material);
      this.recentReferences = {
        source: material,
        sources: [...materials],
        overrideSources: overrides === undefined ? undefined : [...overrides],
        material: id,
        materials: ids,
        overrides: overrideIds,
        dependencies: [...ids, ...(overrideIds ?? []).filter((value) => value !== 0)],
        key: `${id}|${ids.join(',')}|${overrideIds?.join(',') ?? ''}`,
      };
      return this.recentReferences;
    }

    /** False for payloads only one entity can own. */
    private shareable(
      snapshot: Pick<
        RenderableSnapshot,
        'instances' | 'spriteInstances' | 'skinBinding' | 'pointsLines' | 'assetHandle'
      >,
      meshCounts: ReadonlyMap<number, number>,
    ): boolean {
      // These payloads already contain the source entity identity. They
      // cannot share a template, regardless of equal pose/instance bytes.
      const entityOwned =
        snapshot.instances !== undefined ||
        snapshot.spriteInstances !== undefined ||
        snapshot.skinBinding !== undefined ||
        snapshot.pointsLines !== undefined;
      return !(
        entityOwned ||
        (snapshot.assetHandle !== undefined && meshCounts.get(snapshot.assetHandle) === 1)
      );
    }

    /** Shared-template content identity. */
    private templateKey(template: RenderPublicationTemplate): string {
      return `${this.keyToken('snapshot', template.snapshot, 0)}|${this.keyToken('dispatch', template.dispatch, 0)}`;
    }

    private addTemplateBucket(
      bucketKey: string,
      known: { index: number; dependencies: readonly number[] },
    ): void {
      const bucket = this.templateWorkspace().templateBuckets.get(bucketKey);
      if (bucket === undefined) this.templateWorkspace().templateBuckets.set(bucketKey, [known]);
      else if (bucket.length < TEMPLATE_BUCKET_LIMIT) bucket.push(known);
    }

    private matchRowTemplate(
      row: RenderableSnapshot,
      materials: MaterialReferences,
      dispatch: RowDispatch,
      bucket: readonly { index: number; dependencies: readonly number[] }[],
    ): { index: number; dependencies: readonly number[] } | undefined {
      // A custom JSON root must still take the ordinary captured-template path.
      if (typeof (row as unknown as { toJSON?: unknown }).toJSON === 'function') return undefined;
      for (const known of bucket) {
        const candidate = this.templates[known.index] as RenderPublicationTemplate;
        if (
          this.sameRowContent(row, materials, candidate.snapshot) &&
          this.sameDispatch(dispatch, candidate.dispatch)
        )
          return known;
      }
      return undefined;
    }

    private sameRowContent(
      row: RenderableSnapshot,
      materials: MaterialReferences,
      candidate: RenderPublicationTemplate['snapshot'],
    ): boolean {
      if (
        !this.sameContent('material', materials.material, candidate.material, 1) ||
        !this.sameContent('materials', materials.materials, candidate.materials, 1) ||
        !this.sameContent('materialOverrides', materials.overrides, candidate.materialOverrides, 1)
      )
        return false;
      const fields = row as unknown as Record<string, unknown>;
      const captured = candidate as unknown as Record<string, unknown>;
      let count = materials.overrides === undefined ? 2 : 3;
      for (const key in fields) {
        if (
          !Object.hasOwn(fields, key) ||
          key === 'entityKey' ||
          key === 'transform' ||
          key === 'material' ||
          key === 'materials' ||
          key === 'materialOverrides'
        )
          continue;
        const value = fields[key];
        if (value === undefined || typeof value === 'function') continue;
        count++;
        if (!this.sameContent(key, value, captured[key], 1)) return false;
      }
      for (const key in captured) {
        const value = captured[key];
        if (value !== undefined && typeof value !== 'function') count--;
      }
      return count === 0;
    }

    /** {@link sameContent} of a row's dispatch entries without their row identity fields. */
    private sameDispatch(
      dispatch: RowDispatch,
      candidate: RenderPublicationTemplate['dispatch'],
    ): boolean {
      if (dispatch.end - dispatch.start !== candidate.length) return false;
      for (let index = dispatch.start; index < dispatch.end; index++) {
        const entry = dispatch.entries[dispatch.order[index] as number] as unknown as Record<
          string,
          unknown
        >;
        const other = candidate[index - dispatch.start] as unknown as Record<string, unknown>;
        let count = 0;
        for (const key in entry) {
          if (key === 'entityIndex' || key === 'renderableIndex') continue;
          const value = entry[key];
          if (value === undefined || typeof value === 'function') continue;
          count++;
          if (!this.sameContent(key, value, other[key], 2)) return false;
        }
        for (const key in other) {
          const value = other[key];
          if (value !== undefined && typeof value !== 'function') count--;
        }
        if (count !== 0) return false;
      }
      return true;
    }

    /**
     * Allocation-free content equality with {@link keyToken}'s meaning, except
     * that plain-object member order is ignored. Identical references
     * short-circuit; leaves fall back to their cached content tokens.
     */
    private sameContent(field: string, a: unknown, b: unknown, depth: number): boolean {
      if (a === b) return true;
      if (typeof a !== typeof b) return false;
      if (typeof a === 'number') return Object.is(a, b);
      if (typeof a !== 'object' || a === null || b === null) return false;
      const left = this.structural(field, a, depth);
      if (left !== this.structural(field, b as object, depth)) return false;
      if (left === 'leaf') return this.keyToken(field, a, depth) === this.keyToken(field, b, depth);
      if (left === 'array') {
        const x = a as readonly unknown[];
        const y = b as readonly unknown[];
        if (x.length !== y.length) return false;
        for (let index = 0; index < x.length; index++)
          if (!this.sameContent(ARRAY_FIELD, x[index], y[index], depth + 1)) return false;
        return true;
      }
      const x = a as Record<string, unknown>;
      const y = b as Record<string, unknown>;
      let count = 0;
      for (const key in x) {
        const entry = x[key];
        if (entry === undefined || typeof entry === 'function') continue;
        count++;
        if (!this.sameContent(key, entry, y[key], depth + 1)) return false;
      }
      for (const key in y) {
        const entry = y[key];
        if (entry !== undefined && typeof entry !== 'function') count--;
      }
      return count === 0;
    }

    private structural(field: string, value: object, depth: number): 'array' | 'object' | 'leaf' {
      if (
        depth >= 8 ||
        field === 'paramSnapshot' ||
        typeof (value as { toJSON?: unknown }).toJSON === 'function'
      )
        return 'leaf';
      if (Array.isArray(value)) return 'array';
      const prototype = Object.getPrototypeOf(value);
      return prototype === Object.prototype || prototype === null ? 'object' : 'leaf';
    }

    /**
     * Content token of one template field: plain containers are walked
     * structurally and every other object (Map, typed array, class value or
     * deep leaf) becomes the content id of its publication JSON, cached by
     * identity for this preparation. Equal tokens imply equal publication
     * JSON, so bulk admission shares the existing template identity without
     * stringifying every row's shared leaves again.
     */
    private keyToken(field: string, value: unknown, depth: number): string {
      switch (typeof value) {
        case 'undefined':
          return 'u';
        case 'number':
          return Object.is(value, -0) ? 'n-0' : `n${value}`;
        case 'boolean':
          return value ? 't' : 'f';
        case 'string':
          return `s${value.length}:${value}`;
        case 'object':
          break;
        default:
          return `x${this.leafId(field, value as object)}`;
      }
      if (value === null) return 'z';
      const cached = this.templateWorkspace().tokens.get(value);
      if (cached !== undefined && cached.field === field) return cached.token;
      let token: string;
      const prototype = Object.getPrototypeOf(value);
      if (
        depth < 8 &&
        field !== 'paramSnapshot' &&
        typeof (value as { toJSON?: unknown }).toJSON !== 'function' &&
        (Array.isArray(value) || prototype === Object.prototype || prototype === null)
      ) {
        if (Array.isArray(value)) {
          token = `[${value.length}`;
          for (let index = 0; index < value.length; index++)
            token += `,${this.keyToken(String(index), value[index], depth + 1)}`;
          token += ']';
        } else {
          token = '{';
          for (const key of Object.keys(value)) {
            const entry = (value as Record<string, unknown>)[key];
            // JSON omits undefined and function members of objects.
            if (entry === undefined || typeof entry === 'function') continue;
            token += `${key.length}:${key}=${this.keyToken(key, entry, depth + 1)};`;
          }
          token += '}';
        }
        // Intern the content so enclosing tokens stay short.
        let id = this.templateWorkspace().structuralIds.get(token);
        if (id === undefined) {
          id = this.templateWorkspace().structuralIds.size;
          this.templateWorkspace().structuralIds.set(token, id);
        }
        token = `@${id}`;
      } else token = `#${this.leafId(field, value)}`;
      this.templateWorkspace().tokens.set(value, { field, token });
      return token;
    }

    private leafId(field: string, value: object): number {
      return this.valueId({ [field]: value });
    }

    private extractFeatureRows(
      frame: ReturnType<typeof extractSource>,
    ): RenderPublication['features'] {
      const rows: RenderPublication['features'][number][] = [];
      for (let order = 0; order < this.sourceFeatures.length; order++) {
        const feature = this.sourceFeatures[order] as RenderFeature<unknown>;
        const context = this.featureExtractContext(frame);
        const captured = captureRenderFeatureSource(feature, context, order);
        const data = captured.result.ok ? captured.result.value : undefined;
        if (
          captured.result.ok &&
          captured.hiddenEntities.length === 0 &&
          Object.hasOwn(feature, 'inactiveSourceData') &&
          data === feature.inactiveSourceData
        )
          continue;
        const fullscreen = fullscreenRenderFeatureDeclaration(feature);
        rows.push({
          identity: feature.identity,
          data,
          ...(captured.result.ok
            ? {}
            : { failure: renderFeatureSourceFailure(captured.result.error) }),
          ...(captured.hiddenEntities.length === 0
            ? {}
            : { hiddenEntities: captured.hiddenEntities }),
          ...(fullscreen === undefined ||
          publishedFullscreenFeatures.get(feature.identity) === fullscreen
            ? {}
            : { fullscreen }),
        });
      }
      return rows;
    }

    private featureExtractContext(
      frame: ReturnType<typeof extractSource>,
    ): RenderFeatureExtractContext {
      return renderFeatureSourceContext(world, frame, revision + 1, {
        receiverSession,
        ...(capabilities === undefined
          ? {}
          : {
              caps: capabilities,
              ...(limits === undefined ? {} : { limits }),
              ...renderMaterialContext(capabilities, limits),
            }),
        referenceMaterialProgram: (key) => this.publishProgram(key),
        referenceAssetVersion: (version) => {
          this.referenceAssetVersion(version.handle, version).unwrap();
        },
        referenceAsset: (identity, captured) => currentFeatureAsset(identity, captured),
      });
    }

    private referenceAssetVersion(
      handle: number,
      captured?: Readonly<{ revision: number; value: Asset }>,
    ): Result<
      Readonly<{ handle: number; revision: number; value: Asset; contentRevision?: number }>,
      import('@forgeax/engine-types').AssetError
    > {
      const records = runtimeAssets(assets);
      const revision = captured === undefined ? records.version(handle) : ok(captured.revision);
      if (!revision.ok) return revision;
      const key = `${handle}:${revision.value}`;
      const prior = this.nextAssetVersions.get(key) ?? assetVersions.get(key);
      const value =
        prior === undefined
          ? captured === undefined
            ? records.resolveStoredAsset<Asset>(handle)
            : ok(captured.value)
          : ok(prior.value);
      if (!value.ok) return value;
      const version = prior ?? { handle, revision: revision.value, value: value.value };
      if (version.value.kind === 'material') {
        const projection = assets.getMaterialProjectionForPayload(version.value);
        for (const pass of projection?.passes ?? [])
          for (const program of pass.programs) this.publishProgram(program.specializationKey);
      }
      this.nextAssetVersions.set(key, version);
      return ok({
        ...version,
        ...(captured === undefined ? { contentRevision: revision.value } : {}),
      });
    }

    private referenceMaterialSources(materials: RenderPublication['materials']): void {
      this.publishPrograms(materials.map(({ value }) => value));
      for (const { value } of materials)
        for (const asset of value.sourceAssets?.assets ?? []) {
          if (asset.value === undefined)
            throw new Error('Accepted material source payload is unavailable');
          this.referenceAssetVersion(asset.handle, {
            revision: asset.revision,
            value: asset.value,
          }).unwrap();
        }
    }

    private collectFrameDependencies(
      frame: ReturnType<typeof extractSource>,
      featureRows: RenderPublication['features'],
    ): Set<number> {
      const nextFrameDependencies = new Set(publicationFrameDependencies(frame));
      for (const feature of this.sourceFeatures) {
        const row = featureRows.find((row) => row.identity === feature.identity);
        if (row === undefined || row.failure !== undefined) continue;
        for (const identity of feature.assetDependencies?.(row.data) ?? []) {
          const handle =
            typeof identity === 'string' ? runtimeAssetReference(assets, identity) : identity;
          if (handle === undefined || !assets.validate(handle).ok)
            throw new Error(`Missing feature asset ${identity}`);
          // The accepted runtime record holds its complete dependency closure.
          // Publication residency acquires it once; source Catalog rows are not
          // another dependency or current-content authority.
          nextFrameDependencies.add(handle);
        }
      }
      for (const handle of waterDependencies.handles()) nextFrameDependencies.add(handle);
      return nextFrameDependencies;
    }

    // Reference changes are static Binding edits, never a joint-to-consumer fanout.
    private prepareJointUpdates(frame: ReturnType<typeof extractSource>): void {
      let referenceEdits: Map<number, readonly number[] | undefined> | undefined;
      for (const entity of this.removed)
        if (skinJoints.hasBinding(entity)) {
          referenceEdits ??= new Map();
          referenceEdits.set(entity, undefined);
        }
      for (const row of frame.renderables)
        if (row.skinBinding !== undefined || skinJoints.hasBinding(row.entityKey)) {
          referenceEdits ??= new Map();
          referenceEdits.set(row.entityKey, row.skinBinding?.joints);
        }
      const references =
        referenceEdits === undefined ? undefined : skinJoints.prepare(referenceEdits);
      this.references = references;
      // A joint-only address came from the same ordered pose spans as mesh rows.
      // A binding can retire in this very packet. Keep independent mesh/upsert ownership.
      if (references !== undefined) {
        for (const joint of references.retired)
          if (!members.has(joint) && typeof this.matrixRows.get(joint) === 'number')
            this.matrixRows.delete(joint);
      }
      const jointChanges =
        skinJoints.changes.size > 0 || (references?.first.size ?? 0) > 0
          ? new Set(skinJoints.changes)
          : undefined;
      for (const joint of references?.first ?? EMPTY_IDENTITIES) jointChanges?.add(joint);
      this.jointChanges = jointChanges;
      this.retiredJoints =
        (references?.retired.size ?? 0) > 0 ? new Set(references?.retired) : undefined;
      for (const joint of jointChanges ?? EMPTY_IDENTITIES) this.updateJointMatrix(joint);
      this.observation?.fact('jointUpdates', jointChanges?.size ?? 0);
      this.observation?.fact('retiredJoints', this.retiredJoints?.size ?? 0);
    }

    private updateJointMatrix(joint: number): void {
      if (!(this.references?.has(joint) ?? skinJoints.has(joint))) return;
      if (this.matrixRows.has(joint)) return;
      const matrix = readPresentationWorldMatrix(world, joint as EntityHandle);
      if (matrix === undefined) {
        this.retiredJoints ??= new Set();
        this.retiredJoints.add(joint);
      } else this.matrixRows.set(joint, matrix);
    }

    /** The five change columns, written once at their offsets in this slot's record. */
    private recordColumns(): ReturnType<typeof renderPublicationRecordColumns> {
      const counts = {
        upserts: this.upserts.length,
        removed: this.removed.size,
        transforms: this.matrixRows.size,
        retiredJoints: this.retiredJoints?.size ?? 0,
      };
      const columns = renderPublicationRecordColumns(
        record(renderPublicationRecordBytes(counts)),
        counts,
      );
      columns.upserts.set(this.upserts);
      let index = 0;
      for (const entity of this.removed) columns.removed[index++] = entity;
      index = 0;
      let spanIndex = 0;
      let spanStart = 0;
      this.matrixRows.forEach((matrix, entity) => {
        columns.transformEntities[index] = entity;
        if (typeof matrix === 'number') {
          // Changed identities were inserted in span order. Replacements and
          // removals keep the remaining numeric addresses monotonic.
          let span = this.transformSpans[spanIndex] as PresentationSpan;
          while (matrix >= spanStart + span.entities.length) {
            spanStart += span.entities.length;
            span = this.transformSpans[++spanIndex] as PresentationSpan;
          }
          copyScenePose(columns.transforms, index * 16, span.worlds, (matrix - spanStart) * 16);
        } else CapturedSceneTransform.writeStorage(columns.transforms, index * 16, matrix);
        index++;
      });
      this.transformSpans.length = 0;
      index = 0;
      for (const joint of this.retiredJoints ?? EMPTY_IDENTITIES)
        columns.retiredJoints[index++] = joint;
      return columns;
    }

    /** The render World delta, with its asset references held by the publication closure. */
    private readReplica(): { readonly delta: WorldReplicaDelta; accept(): void } {
      activeReplicaCopyField = (component, entity, field, value, baseline) =>
        this.copyReplicaField(component, entity, field, value, baseline);
      let read: ReturnType<typeof replicaSource.read>;
      try {
        read = replicaSource.read();
      } finally {
        activeReplicaCopyField = undefined;
      }
      if (replicaOnly) lastScannedRows = read.visitedRows;
      const references = replicaAssets.stage(read.delta, ownsClosedLevelRow);
      for (const handle of references.acquired) this.publicationClosure().acquire(handle);
      for (const handle of references.released) this.publicationClosure().release(handle);
      return {
        delta: read.delta,
        accept: () => {
          read.accept();
          references.accept();
        },
      };
    }

    // New holds precede old releases so a rebinding keeps shared closure members resident.
    private updateAssetClosure(
      removedConsumers: ReadonlySet<number>,
      nextFrameDependencies: ReadonlySet<number>,
    ): void {
      for (const handles of this.nextDependencies.values())
        for (const handle of handles) this.publicationClosure().acquire(handle);
      for (const entity of removedConsumers)
        for (const handle of dependencies.get(entity) ?? [])
          this.publicationClosure().release(handle);
      for (const handle of nextFrameDependencies)
        if (!frameDependencies.has(handle)) this.publicationClosure().acquire(handle);
      for (const handle of frameDependencies)
        if (!nextFrameDependencies.has(handle)) this.publicationClosure().release(handle);
      for (const change of this.assetBatch.changes)
        if (!change.removed) this.publicationClosure().update(change.handle, change);
    }

    // New dependency materials need their immutable program closure even
    // when a Mesh or Terrain edit produces no entity upsert.
    private collectMaterialProjections(
      assetRows: readonly (readonly [number, Asset, number])[],
    ): Map<number, ReturnType<AssetRegistry['getMaterialProjectionForPayload']>> {
      const materialProjections = new Map<
        number,
        ReturnType<AssetRegistry['getMaterialProjectionForPayload']>
      >();
      for (const [handle, value] of assetRows) {
        if (value.kind !== 'material' || value.domain === 'decal') continue;
        const material = runtimeAssets(world.assets).resolveAsset(handle).unwrap();
        const projection = receivingMaterialProjections.project(
          material.kind === 'material'
            ? assets.getMaterialProjectionForPayload(material)
            : undefined,
          capabilities === undefined
            ? undefined
            : renderMaterialContext(capabilities, limits).materialContext,
        );
        materialProjections.set(handle, projection);
        if (projection !== undefined) {
          for (const pass of projection.passes)
            for (const program of pass.programs) this.publishProgram(program.specializationKey);
        } else if (value.domain !== 'light-function') {
          this.publishPrograms([
            resolveMaterialSnapshot(
              handle,
              worldRenderResources(world),
              assets,
              undefined,
              undefined,
              capabilities === undefined
                ? undefined
                : renderMaterialContext(capabilities, limits).materialContext,
              undefined,
              false,
              'mesh',
              materialProgramDemand,
            ),
          ]);
        }
      }
      return materialProjections;
    }

    private holdMaterials(): void {
      for (const ids of nextMaterialDependencies.values())
        for (const id of ids) holdMaterial(id, 1);
      for (const entity of new Set([...this.removed, ...nextMaterialDependencies.keys()]))
        for (const id of materialsByEntity.get(entity)) holdMaterial(id, -1);
    }

    private addedAssetVersions(): NonNullable<RenderPublication['assetVersions']> {
      const rows: Array<NonNullable<RenderPublication['assetVersions']>[number]> = [];
      const records = runtimeAssets(assets);
      for (const [key, { handle, revision, value }] of this.nextAssetVersions) {
        if (assetVersions.has(key)) continue;
        const preparedRevision =
          value.kind === 'mesh' && preparedMesh !== undefined
            ? records.fixedContentRevision(handle, revision, value)
            : undefined;
        rows.push(
          preparedRevision !== undefined && preparedMesh?.(handle, preparedRevision)
            ? { handle, revision, preparedRevision }
            : { handle, revision, value: structuredClone(value) },
        );
      }
      return rows;
    }

    private retiredAssetVersions(): NonNullable<RenderPublication['retiredAssetVersions']> {
      return [...assetVersions].flatMap(([key, { handle, revision }]) =>
        this.nextAssetVersions.has(key) ? [] : [{ handle, revision }],
      );
    }

    /**
     * A mesh revision the receiver already holds from a ready preparation
     * crosses once: send its identity, not a second cloned payload.
     */
    private referencePreparedMesh(
      handle: number,
      revision: number,
      preparedRows: PreparedAssetRow[],
    ): boolean {
      if (!preparedMesh?.(handle, revision)) return false;
      const kind = runtimeAssets(assets).kind(handle);
      if (!kind.ok || kind.value !== 'mesh') return false;
      const guid = runtimeAssetSource(assets, handle);
      const sourceKey = guid === undefined ? undefined : assets.sourceKeyOf(guid);
      preparedRows.push({
        handle,
        revision,
        ...(guid === undefined ? {} : { guid }),
        ...(sourceKey === undefined ? {} : { sourceKey }),
      });
      return true;
    }

    private assetPatches(): NonNullable<RenderPublication['assetPatches']> {
      return this.closure?.patches() ?? [];
    }

    private packetAsset(
      handle: number,
      value: Asset,
      assetRevision: number,
      materialProjections: ReadonlyMap<
        number,
        ReturnType<AssetRegistry['getMaterialProjectionForPayload']>
      >,
      retired: readonly number[],
    ): RenderPublication['assets'][number] {
      // Runtime content is a projection, so GUID identity stays with the
      // underlying catalogued payload rather than the projected object.
      const guid = runtimeAssetSource(assets, handle);
      const sourceKey = guid === undefined ? undefined : assets.sourceKeyOf(guid);
      const isMesh = value.kind === 'mesh';
      if (isMesh) this.observation?.phase('clone');
      const packetValue = structuredClone(value);
      if (isMesh) {
        this.observation?.phase('packet');
        this.observation?.mesh(handle, guid === undefined, packetValue);
      }
      return {
        handle: handle as number,
        revision: assetRevision,
        // Assets stay with their source owner. An admitted mesh owns a
        // detached packet copy so its large buffers can move to Render
        // without another receiver-side structured-clone allocation.
        value: packetValue,
        ...(value.kind === 'material'
          ? publishedMaterialProjections.row(
              handle,
              materialProjections.get(handle),
              retired,
              detachMaterialProjection,
            )
          : {}),
        ...(guid === undefined ? {} : { guid }),
        ...(sourceKey === undefined ? {} : { sourceKey }),
      };
    }

    private commitMembership(replicaDelta: WorldReplicaDelta): void {
      for (const entity of this.removed)
        if (!this.nextDependencies.has(entity)) dependencies.delete(entity);
      this.references?.commit();
      if (this.jointChanges !== undefined) skinJoints.acknowledged(this.jointChanges);
      for (const entity of this.removed) members.delete(entity);
      for (const [entity, handles] of this.nextDependencies) {
        members.add(entity);
        dependencies.set(entity, handles);
      }
      for (const entity of this.matrixRows.keys()) pending.delete(entity);
      for (const entity of this.removed) {
        pending.delete(entity);
        pendingInstances.delete(entity);
        acceptedInstances.delete(entity);
      }
      for (const entity of this.deltaInstanceEntities) pendingInstances.delete(entity);
      for (const entity of this.nextDependencies.keys()) {
        pendingInstances.delete(entity);
        if (!this.nextAcceptedInstances.has(entity)) acceptedInstances.delete(entity);
      }
      this.pruneReplicaAcceptedInstances(replicaDelta);
      for (const [entity, state] of this.nextAcceptedInstances)
        acceptedInstances.set(entity, state);
    }

    private acceptanceFailure(cause: unknown): AggregateError {
      const errors = [cause];
      if (this.instanceTransforms !== undefined) {
        instanceTransformPool.recycle(this.instanceTransforms.buffer);
        this.instanceTransforms = undefined;
      }
      for (const row of this.videoFrames) {
        try {
          row.frame.close();
        } catch (cleanup) {
          errors.push(cleanup);
        }
      }
      for (const row of this.canvasFrames) {
        try {
          row.frame?.close();
        } catch (cleanup) {
          errors.push(cleanup);
        }
      }
      this.observation?.finish('prepare-error');
      activeObservation = undefined;
      return new AggregateError(
        errors,
        'Render publication acceptance failed; start a new source epoch',
        { cause },
      );
    }
  }

  const holdMaterial = (id: number, delta: number) =>
    materialHolds.set(id, (materialHolds.get(id) ?? materialRecords.get(id)?.holds ?? 0) + delta);
  const retiredMaterialIds = (): readonly number[] =>
    materialHolds.size === 0
      ? EMPTY_IDENTITIES
      : [...materialHolds].flatMap(([id, count]) => (count === 0 ? [id] : []));
  const publishedMaterialRows = (): RenderPublication['materials'] =>
    materialRows.size === 0
      ? EMPTY_MATERIAL_ROWS
      : [...materialRows]
          .filter(([id]) => (materialHolds.get(id) ?? materialRecords.get(id)?.holds ?? 0) > 0)
          .map(([id, value]) => ({ id, value }));
  /** Final material roster, including unchanged consumers and retained last-good owners. */
  const referencedMaterialRows = (): RenderPublication['materials'] =>
    [...new Set([...materialRecords.keys(), ...materialSources.keys()])]
      .filter((id) => (materialHolds.get(id) ?? materialRecords.get(id)?.holds ?? 0) > 0)
      .map((id) => ({
        id,
        value:
          materialRows.get(id) ??
          materialRecords.get(id)?.snapshot ??
          (materialSources.get(id) as MaterialResource).snapshot,
      }));
  const targetSnapshot = (): RenderPublication['targets'] => targetOwner?.snapshot() ?? [];
  const currentFeatureAsset = (identity: string | number, captured: Asset): number | undefined => {
    const handle =
      typeof identity === 'string'
        ? resolveRuntimeAssetReference(
            worldRenderResources(world),
            identity,
            publicationAssetBrand(captured),
          )
        : identity;
    if (handle === undefined) return undefined;
    const current = runtimeAssets(world.assets).resolveAsset(handle);
    return current.ok && current.value === captured ? handle : undefined;
  };
  const commitMaterialProjections = (
    retired: readonly number[],
    materialProjections: ReadonlyMap<
      number,
      ReturnType<AssetRegistry['getMaterialProjectionForPayload']>
    >,
  ): void => {
    publishedMaterialProjections.accept(retired, materialProjections);
    for (const handle of retired) for (const { cache } of caches.values()) cache.delete(handle);
  };
  const commitMaterialRecords = (publishedMaterials: RenderPublication['materials']): void => {
    for (const [id, holds] of materialHolds) {
      const resource = materialSources.get(id) ?? materialRecords.get(id)?.resource;
      if (holds === 0) materialRecords.delete(id);
      else if (resource !== undefined)
        materialRecords.set(id, { resource, holds, snapshot: resource.snapshot });
    }
    for (const { id, value } of publishedMaterials) {
      const previous = materialRecords.get(id);
      if (previous !== undefined) materialRecords.set(id, { ...previous, snapshot: value });
    }
  };
  const commitEntityMaterials = (removed: ReadonlySet<number>): void => {
    for (const entity of removed) materialsByEntity.delete(entity);
    for (const [entity, ids] of nextMaterialDependencies) materialsByEntity.set(entity, ids);
  };

  return {
    identity,
    get materialProgramDemand() {
      return pendingProgramDemand ?? materialProgramDemand;
    },
    get materialProgramExpansionPending() {
      return pendingProgramDemand !== undefined;
    },
    requireMaterialPrograms(demand: SourceMaterialProgramDemand | undefined) {
      const current = pendingProgramDemand ?? materialProgramDemand;
      if (current === undefined) return false;
      const deferred = current.deferred || demand?.deferred !== false;
      const ray = current.ray || demand?.ray !== false;
      const sceneIndex = current.sceneIndex || demand?.sceneIndex !== false;
      if (deferred !== current.deferred || ray !== current.ray || sceneIndex !== current.sceneIndex)
        pendingProgramDemand = { deferred, ray, sceneIndex };
      return pendingProgramDemand !== undefined;
    },
    /** A successful candidate preparation ACK proves these programs reached this receiver. */
    acknowledgePrograms,
    unpublishedPrograms: (programs: RenderPublication['programs']) =>
      programs.filter((program) => !publishedPrograms.has(program.key)),
    inspect: () => {
      const instancePool = instanceTransformPool.inspect();
      return {
        revision,
        failed,
        members: members.size,
        assetCount: assetClosure.size,
        scannedRows: lastScannedRows,
        inFlight: flights.size > 0,
        inFlightCount: flights.size,
        allocations,
        instanceTransformAllocations: instancePool.allocations,
        instanceTransformPooledBuffers: instancePool.pooledBuffers,
      };
    },
    prepare(
      sampleTimeSeconds: number,
      temporalReset = false,
      execution?: {
        readonly frameId: number;
        readonly waterMeshViewFacts?: WaterMeshViewFacts;
      },
    ): Result<RenderPublicationCandidate, RenderPublicationError> {
      if (disposed || failed)
        return fail('disposed', 'publisher retired or failed; start a new source epoch');
      if (!phaseIs('idle') || flights.size >= maxInFlight)
        return fail('in-flight', 'publication slots are occupied');
      if (pendingProgramDemand !== undefined) {
        materialProgramDemand = pendingProgramDemand;
        pendingProgramDemand = undefined;
        // The accepted material rows stay live until their replacement packet.
        // Re-extract them once against the widened view demand.
        caches.clear();
        for (const entity of members) pending.add(entity);
      }
      materialRows.clear();
      materialSources.clear();
      nextMaterialDependencies.clear();
      materialHolds.clear();
      const baseline = revision === 0;
      const observation = beginSourcePreparation(
        world,
        identity.source,
        identity.epoch,
        revision + 1,
        execution?.frameId,
        baseline,
      );
      activeObservation = observation;
      preparationPhase = 'preparing';
      let preparation: PublicationPreparation | undefined;
      try {
        preparation = new PublicationPreparation(baseline, observation);
        return preparation.prepare(sampleTimeSeconds, temporalReset, execution?.waterMeshViewFacts);
      } catch (cause) {
        observation?.finish('prepare-error');
        activeObservation = undefined;
        if (preparation !== undefined) {
          closeFrames(preparation.videoFrames, preparation.canvasFrames);
          if (preparation.instanceTransforms !== undefined) {
            instanceTransformPool.recycle(preparation.instanceTransforms.buffer);
            preparation.instanceTransforms = undefined;
          }
        }
        return fail('unsupported', cause instanceof Error ? cause.message : String(cause));
      } finally {
        if (phaseIs('preparing')) {
          preparationPhase = 'idle';
        }
      }
    },
    acknowledgeFeatures(
      acceptedRevision: number,
      receipts: readonly SourceFeatureAcknowledgment[],
    ): Result<void, RenderPublicationError> {
      if (disposed || failed)
        return fail('disposed', 'publisher retired or failed; start a new source epoch');
      const flight = flights.get(acceptedRevision);
      if (flight === undefined || flight.phase !== 'accepted')
        return fail('revision', 'feature acknowledgment');
      const identities = new Set<string>();
      for (const receipt of receipts) {
        if (identities.has(receipt.identity))
          return fail('revision', 'duplicate feature acknowledgment');
        const row = flight.features.find((row) => row.identity === receipt.identity);
        const feature = flight.owners.find((feature) => feature.identity === receipt.identity);
        if (row === undefined || row.failure !== undefined || feature === undefined)
          return fail('shape', 'unknown feature acknowledgment');
        identities.add(receipt.identity);
      }
      flights.set(acceptedRevision, {
        ...flight,
        phase: 'submitted',
        receipts: receipts.map((receipt) => ({ ...receipt })),
      });
      if (flight.lightFunctionAtlasStats !== undefined) {
        publishLightFunctionAtlasStats(world, flight.lightFunctionAtlasStats);
      }
      for (const receipt of receipts) {
        const row = flight.features.find((row) => row.identity === receipt.identity);
        const feature = flight.owners.find((feature) => feature.identity === receipt.identity);
        feature?.onSourceFrameSubmitted?.(row?.data, receipt.feedback, receipt.submission);
      }
      return ok(undefined);
    },
    completeFeatures(
      acceptedRevision: number,
      completion: RenderFeatureCompletion,
      readbacks: FeatureTextureReadbackResult = { ok: true, value: [] },
    ): Result<void, RenderPublicationError> {
      if (disposed || failed)
        return fail('disposed', 'publisher retired or failed; start a new source epoch');
      const flight = flights.get(acceptedRevision);
      if (flights.keys().next().value !== acceptedRevision || flight?.phase !== 'submitted')
        return fail('revision', 'submitted feature completion in publication order');
      if (
        ![
          completion.frameId,
          completion.deviceGeneration,
          ...(completion.graphGeneration === undefined ? [] : [completion.graphGeneration]),
        ].every((value) => Number.isSafeInteger(value) && value >= 0)
      )
        return fail('shape', 'actual completed Renderer receipt facts');
      if (readbacks.ok) {
        const validateCompletedFeatureReadbacks = (
          checkedReadbacks: Extract<FeatureTextureReadbackResult, { ok: true }>,
        ) => {
          const owners = new Set(flight.owners.map((feature) => feature.identity));
          const seen = new Set<string>();
          for (const observation of checkedReadbacks.value) {
            const key = `${observation.featureIdentity}\u0000${observation.viewIdentity ?? 'frame'}\u0000${observation.name}`;
            if (
              !owners.has(observation.featureIdentity) ||
              observation.name.length === 0 ||
              observation.targetName.length === 0 ||
              seen.has(key) ||
              observation.metadata.frameId !== completion.frameId ||
              observation.metadata.deviceGeneration !== completion.deviceGeneration ||
              (completion.graphGeneration !== undefined &&
                observation.metadata.graphGeneration !== completion.graphGeneration)
            )
              return fail('shape', 'receipt-bound feature-texture observations');
            seen.add(key);
          }
          return undefined;
        };
        const readbackFailure = validateCompletedFeatureReadbacks(readbacks);
        if (readbackFailure !== undefined) return readbackFailure;
      } else if (
        typeof readbacks.error.code !== 'string' ||
        typeof readbacks.error.expected !== 'string' ||
        typeof readbacks.error.hint !== 'string'
      )
        return fail('shape', 'structured feature-texture readback error');
      flights.set(acceptedRevision, {
        features: flight.features,
        owners: flight.owners,
        hasInstanceTransforms: flight.hasInstanceTransforms,
        phase: 'completed',
      });
      for (const receipt of flight.receipts) {
        const row = flight.features.find((row) => row.identity === receipt.identity);
        const feature = flight.owners.find((feature) => feature.identity === receipt.identity);
        feature?.onSourceFrameCompleted?.(
          row?.data,
          completion,
          receipt.feedback,
          receipt.submission,
          readbacks.ok
            ? {
                ok: true,
                value: readbacks.value.filter(
                  (observation) => observation.featureIdentity === receipt.identity,
                ),
              }
            : readbacks,
        );
      }
      return ok(undefined);
    },
    trimStorage(): void {
      spareStorage.length = 0;
      // The candidate owns its record independently, including while waiting for credit.
      storage = undefined;
      instanceTransformPool.clear();
      discardStorageThrough = revision + (phaseIs('idle') ? 0 : 1);
    },
    recycle(
      acceptedRevision: number,
      buffers: readonly ArrayBuffer[],
    ): Result<void, RenderPublicationError> {
      if (disposed || failed)
        return fail('disposed', 'publisher retired or failed; start a new source epoch');
      const flight = flights.get(acceptedRevision);
      if (flights.keys().next().value !== acceptedRevision || flight === undefined)
        return fail('revision', 'returned storage revision');
      const expectedLength = flight.hasInstanceTransforms ? 2 : 1;
      const returned = buffers[0];
      const returnedInstances = flight.hasInstanceTransforms ? buffers[1] : undefined;
      if (
        buffers.length !== expectedLength ||
        !(returned instanceof ArrayBuffer) ||
        (flight.hasInstanceTransforms &&
          (!(returnedInstances instanceof ArrayBuffer) || returnedInstances === returned))
      )
        return fail('shape', 'returned storage');
      if (acceptedRevision > discardStorageThrough) {
        if (!phaseIs('idle') || storage !== undefined) spareStorage.push(returned);
        else storage = returned;
        if (returnedInstances !== undefined) instanceTransformPool.recycle(returnedInstances);
      }
      flights.delete(acceptedRevision);
      return ok(undefined);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      activeObservation?.finish('retired');
      activeObservation = undefined;
      releaseTransforms();
      members.clear();
      dependencies.clear();
      assetObserver.dispose();
      assetClosure.clear();
      replicaAssets.clear();
      replicaMedia.clear();
      assetVersions.clear();
      publishedMaterialProjections.clear();
      materialRecords.clear();
      caches.clear();
      materialsByEntity.clear();
      pending.clear();
      pendingInstances.clear();
      acceptedInstances.clear();
      instanceTransformPool.clear();
      videoConsumers.clear();
      canvasConsumers.clear();
      canvasPublication.clear();
      flights.clear();
      spareStorage.length = 0;
      storage = undefined;
      acceptedMetadata = undefined;
      frameDependencies.clear();
      skinJoints.clear();
    },
  };
}

type FrameStatistics = Pick<
  RenderPublicationMetadata,
  'frustumStats' | 'visibilityStats' | 'materialTextureSources'
>;

/**
 * Keep the accepted statistics objects whose counts did not change, so the
 * identity-compared metadata delta omits them. Every other entry is retained
 * by the environment gate.
 */
function retainStatistics(
  metadata: RenderPublicationMetadata,
  accepted: FrameStatistics | undefined,
): RenderPublicationMetadata {
  if (accepted === undefined) return metadata;
  const frustum =
    accepted.frustumStats.culled === metadata.frustumStats.culled &&
    accepted.frustumStats.total === metadata.frustumStats.total
      ? accepted.frustumStats
      : metadata.frustumStats;
  const visibility =
    accepted.visibilityStats.explicitlyHidden === metadata.visibilityStats.explicitlyHidden
      ? accepted.visibilityStats
      : metadata.visibilityStats;
  const textures = sameTextureSources(
    accepted.materialTextureSources,
    metadata.materialTextureSources,
  )
    ? accepted.materialTextureSources
    : metadata.materialTextureSources;
  return {
    ...metadata,
    frustumStats: frustum,
    visibilityStats: visibility,
    ...(textures === undefined ? {} : { materialTextureSources: textures }),
  };
}

function sameTextureSources(
  left: FrameStatistics['materialTextureSources'],
  right: FrameStatistics['materialTextureSources'],
): boolean {
  if (left === right) return true;
  if (left === undefined || right === undefined) return false;
  if (left.sourceFieldsVisited !== right.sourceFieldsVisited) return false;
  const routes = Object.keys(right.producerRoutes);
  if (routes.length !== Object.keys(left.producerRoutes).length) return false;
  for (const route of routes)
    if (left.producerRoutes[route] !== right.producerRoutes[route]) return false;
  return true;
}

const NO_ENTITY_MATERIALS: readonly number[] = Object.freeze([]);

/** Accepted material ids per published entity, interned and reference-counted. */
export class EntityMaterialLists {
  private readonly byEntity = new Map<number, number>();
  private readonly lists: (readonly number[] | undefined)[] = [];
  private readonly refs: number[] = [];
  private readonly ids = new Map<string, number>();
  private readonly free: number[] = [];

  get(entity: number): readonly number[] {
    const list = this.byEntity.get(entity);
    return list === undefined ? NO_ENTITY_MATERIALS : (this.lists[list] ?? NO_ENTITY_MATERIALS);
  }

  set(entity: number, materials: readonly number[]): void {
    const key = materials.join(',');
    let list = this.ids.get(key);
    if (list === undefined) {
      list = this.free.pop() ?? this.lists.length;
      this.lists[list] = Object.freeze([...materials]);
      this.refs[list] = 0;
      this.ids.set(key, list);
    }
    this.refs[list] = (this.refs[list] as number) + 1;
    this.delete(entity);
    this.byEntity.set(entity, list);
  }

  delete(entity: number): void {
    const list = this.byEntity.get(entity);
    if (list === undefined) return;
    this.byEntity.delete(entity);
    const refs = (this.refs[list] as number) - 1;
    this.refs[list] = refs;
    if (refs > 0) return;
    this.ids.delete((this.lists[list] as readonly number[]).join(','));
    this.lists[list] = undefined;
    this.free.push(list);
  }

  clear(): void {
    this.byEntity.clear();
    this.lists.length = 0;
    this.refs.length = 0;
    this.ids.clear();
    this.free.length = 0;
  }
}

/** Publication encoding over the same dependency closure used by local rendering. */
export class PublishedAssetClosure {
  private readonly closure = new AssetClosure();

  get size(): number {
    return this.closure.size;
  }

  begin(owner: AssetReferenceOwner) {
    const records = runtimeAssets(owner);
    const transaction = this.closure.begin(owner);
    const patches = new Map<number, PublishedAssetPatch>();
    return {
      acquire: transaction.acquire,
      release: transaction.release,
      update: (handle: number, change?: AssetChange): void => {
        if (!transaction.update(handle)) return;
        const base = this.closure.version(handle);
        const patch =
          change === undefined || base === undefined
            ? undefined
            : publishAssetPatch(records.resolveStoredAsset<Asset>(handle).unwrap(), change, base);
        if (patch !== undefined) patches.set(handle, patch);
      },
      rows: (
        usePrepared?: (handle: number, revision: number) => boolean,
      ): readonly (readonly [number, Asset, number])[] => {
        const rows: (readonly [number, Asset, number])[] = [];
        for (const handle of transaction.changed) {
          if (!transaction.has(handle) || patches.has(handle)) continue;
          const revision = transaction.version(handle) ?? 0;
          if (usePrepared?.(handle, revision)) continue;
          rows.push([handle, records.resolveStoredAsset<Asset>(handle).unwrap(), revision]);
        }
        return rows;
      },
      patches: (): readonly PublishedAssetPatch[] =>
        [...patches.values()].filter(({ handle }) => transaction.has(handle)),
      retired: transaction.retired,
      commit: transaction.commit,
    };
  }

  clear(): void {
    this.closure.clear();
  }
}

/** Project immutable Cook facts to one receiver, without changing source Ready. */
export class ReceivingMaterialProjections {
  readonly #projections = new WeakMap<
    MaterialRenderProjection,
    { readonly domain: string; readonly projection: MaterialRenderProjection }
  >();

  project(
    source: MaterialRenderProjection | undefined,
    context: MaterialCookRasterContext | undefined,
  ): MaterialRenderProjection | undefined {
    if (source === undefined || context === undefined) return source;
    const domain = `${context.backend}/${context.capability}`;
    const known = this.#projections.get(source);
    if (known?.domain === domain) return known.projection;
    const passes = source.passes.map((pass) => ({
      ...pass,
      programs: pass.programs.filter(
        ({ context: candidate }) =>
          candidate.backend === context.backend &&
          (candidate.pipeline === 'ray' || candidate.capability === context.capability),
      ),
    }));
    const projection =
      passes.some((pass) => pass.programs.length === 0) ||
      passes.every((pass, index) => pass.programs.length === source.passes[index]?.programs.length)
        ? source
        : { ...source, passes };
    this.#projections.set(source, { domain, projection });
    return projection;
  }
}

interface ProjectionRow {
  readonly materialProjection?: MaterialRenderProjection | null;
  readonly materialProjectionSource?: number;
}

/** Material projections the receiver holds as of the last accepted packet, by handle and identity. */
export class PublishedMaterialProjections {
  readonly #byHandle = new Map<number, MaterialRenderProjection | undefined>();
  readonly #holders = new Map<object, Set<number>>();

  row(
    handle: number,
    projection: MaterialRenderProjection | undefined,
    retiring: readonly number[],
    detach: (projection: MaterialRenderProjection | undefined) => MaterialRenderProjection | null,
  ): ProjectionRow {
    if (this.#byHandle.has(handle) && this.#byHandle.get(handle) === projection) return {};
    if (projection !== undefined)
      for (const holder of this.#holders.get(projection) ?? [])
        if (!retiring.includes(holder)) return { materialProjectionSource: holder };
    return { materialProjection: detach(projection) };
  }

  accept(
    retired: readonly number[],
    published: ReadonlyMap<number, MaterialRenderProjection | undefined>,
  ): void {
    for (const handle of retired) this.#release(handle);
    for (const [handle, projection] of published) {
      this.#release(handle);
      this.#byHandle.set(handle, projection);
      if (projection === undefined) continue;
      let holders = this.#holders.get(projection);
      if (holders === undefined) {
        holders = new Set();
        this.#holders.set(projection, holders);
      }
      holders.add(handle);
    }
  }

  clear(): void {
    this.#byHandle.clear();
    this.#holders.clear();
  }

  #release(handle: number): void {
    const projection = this.#byHandle.get(handle);
    this.#byHandle.delete(handle);
    if (projection === undefined) return;
    const holders = this.#holders.get(projection);
    holders?.delete(handle);
    if (holders?.size === 0) this.#holders.delete(projection);
  }
}

/** Private, opt-in source-side evidence. Never included in a RenderPublication. */
export const SOURCE_PREPARATION_PROTOCOL = 'source-preparation-observation-v1';
type SourcePreparationPhase =
  | 'selection'
  | 'extract'
  | 'templates'
  | 'feature'
  | 'packet'
  | 'clone'
  | 'candidate'
  | 'transfer-list'
  | 'send'
  | 'accept';
export interface SourcePreparationControl {
  protocol: typeof SOURCE_PREPARATION_PROTOCOL;
  enabled: boolean;
  token: string;
  build: string;
  worldIdentity: string;
  maxAttempts: number;
  attempts: number;
  skipped: number;
  dropped: number;
  failures: number;
  probeWallMs: number;
  observerWallMs: number;
  clockCalls: number;
  clockFailures: number;
  cancelled: boolean;
  finalizationWallMs: number;
  outcomes: Record<'accepted' | 'discarded' | 'prepare-error' | 'retired', number>;
  result?: unknown;
}
type ObservationGlobal = typeof globalThis & {
  __forgeaxFramePhaseDiagnostics?: { sourcePreparation?: SourcePreparationControl };
};

/** Absent/disabled means no allocation, clock, wrapper, or extra World read. */
export function beginSourcePreparation(
  world: { readonly identity: string },
  source: string,
  epoch: number,
  revision: number,
  frameId: number | undefined,
  baseline: boolean,
) {
  let control: SourcePreparationControl | undefined;
  try {
    control = (globalThis as ObservationGlobal).__forgeaxFramePhaseDiagnostics?.sourcePreparation;
    if (
      control?.enabled !== true ||
      control.protocol !== SOURCE_PREPARATION_PROTOCOL ||
      control.worldIdentity !== world.identity ||
      baseline ||
      control.result !== undefined
    )
      return undefined;
    if (control.attempts >= Math.min(120, control.maxAttempts)) {
      control.enabled = false;
      control.dropped++;
      return undefined;
    }
    control.attempts++;
  } catch {
    return undefined;
  }
  const owner = control;
  const worldIdentity = world.identity;
  let clocks = 0,
    clockFailures = 0;
  const now = () => {
    clocks++;
    try {
      return performance.now();
    } catch {
      clockFailures++;
      return Number.NaN;
    }
  };
  const begin = now();
  let cursor = begin,
    phase: SourcePreparationPhase = 'selection',
    overheadMs = 0,
    operations = 0,
    closed = false,
    runtimeMeshes = 0,
    meshMutation = false,
    omitted = 0;
  const phases: Partial<Record<SourcePreparationPhase, number>> = {};
  const counts: Record<string, number> = {};
  const facts: Record<string, number | boolean> = {};
  const rows: {
    handle: number;
    runtime: boolean;
    verticesBytes: number | null;
    indicesBytes: number | null;
  }[] = [];
  const observe = (write: (at: number) => void) => {
    if (closed) return undefined;
    try {
      const at = now();
      if (!Number.isFinite(at) || at < cursor) clockFailures++;
      else phases[phase] = (phases[phase] ?? 0) + at - cursor;
      operations++;
      write(at);
      const end = now();
      if (!Number.isFinite(end) || end < at) clockFailures++;
      else overheadMs += end - at;
      cursor = end;
      return end - at;
    } catch {
      try {
        owner.failures++;
      } catch {
        /* Foreign control. */
      }
      return undefined;
    }
  };
  return {
    phase(next: SourcePreparationPhase) {
      observe(() => {
        phase = next;
      });
    },
    count(reason: string, inserted?: boolean) {
      observe(() => {
        if (reason === 'mesh-filter-write') meshMutation = true;
        counts[reason] = (counts[reason] ?? 0) + 1;
        if (inserted === true)
          counts[`${reason}:inserted`] = (counts[`${reason}:inserted`] ?? 0) + 1;
      });
    },
    fact(name: string, value: number | boolean) {
      observe(() => {
        facts[name] = value;
        if (
          (name === 'pendingMeshContent' && typeof value === 'number' && value > 0) ||
          (name === 'runtimeNewMesh' && value === true)
        )
          meshMutation = true;
      });
    },
    mesh(handle: number, runtime: boolean, cloned: object) {
      observe(() => {
        if (runtime) runtimeMeshes++;
        if (rows.length >= 64) {
          omitted++;
          return;
        }
        const bytes = (name: string) => {
          const descriptor = Object.getOwnPropertyDescriptor(cloned, name);
          const value = descriptor && 'value' in descriptor ? descriptor.value : undefined;
          return ArrayBuffer.isView(value) ? value.byteLength : null;
        };
        rows.push({
          handle,
          runtime,
          verticesBytes: bytes('vertices'),
          indicesBytes: bytes('indices'),
        });
      });
    },
    finish(status: 'accepted' | 'discarded' | 'prepare-error' | 'retired') {
      if (closed) return;
      const finalizationMs = observe((at) => {
        owner.outcomes[status]++;
        owner.probeWallMs += at - begin;
        owner.observerWallMs += overheadMs;
        if (runtimeMeshes === 0 || !meshMutation) {
          owner.skipped++;
          return;
        }
        const result = {
          protocol: SOURCE_PREPARATION_PROTOCOL,
          token: owner.token,
          buildAssertion: owner.build,
          worldIdentity,
          source,
          epoch,
          revision,
          frameId: frameId ?? null,
          beginMs: begin,
          endMs: at,
          timeOriginMs: performance.timeOrigin,
          status: owner.cancelled ? 'cancelled' : status,
          runtimeMeshes,
          meshMutation,
          phases,
          counts,
          facts,
          rows,
          omitted,
          clock: { domain: 'EngineWorker-performance', calls: clocks, failures: clockFailures },
          observer: { wallMs: overheadMs, operations, intrusive: true, includesFinalExport: false },
          limitation:
            'Reason counts overlap. Runtime means an emitted mesh without a Catalog GUID, not proof every such mesh changed. Phase wall is not CPU; no receiver replay, GPU fence, or net savings claim. Clone bytes cover top-level views only, not total payload or unique buffers.',
        };
        const encoded = JSON.stringify(result);
        owner.result =
          new TextEncoder().encode(encoded).byteLength <= 16384
            ? result
            : {
                protocol: SOURCE_PREPARATION_PROTOCOL,
                token: owner.token,
                status: 'unavailable',
                reason: 'byte-budget',
                worldIdentity,
                source,
                epoch,
                revision,
                frameId: frameId ?? null,
                omitted: rows.length + omitted,
                maxBytes: 16384,
              };
        owner.enabled = false;
      });
      closed = true;
      try {
        owner.clockCalls += clocks;
        owner.clockFailures += clockFailures;
        if (Number.isFinite(finalizationMs)) owner.finalizationWallMs += finalizationMs ?? 0;
      } catch {
        /* A foreign observer cannot change transaction completion. */
      }
    },
  };
}
export type SourcePreparationObservation = NonNullable<ReturnType<typeof beginSourcePreparation>>;
