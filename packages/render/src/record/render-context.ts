import type {
  AssetRegistry,
  DynamicTextureStore,
  MaterialRenderProjection,
} from '@forgeax/engine-assets-runtime';
import type { VertexLayoutProjection } from '@forgeax/engine-geometry';
import type { Profiler, RecorderSession } from '@forgeax/engine-profiler';
import type { CompiledRenderGraphInfo, GraphTextureView } from '@forgeax/engine-render-graph';
import type {
  BindGroup,
  BindGroupLayout,
  Buffer,
  CanvasConfiguration,
  ComputePipeline,
  PipelineLayout,
  Result,
  RhiCanvasContext,
  RhiCommandEncoder,
  RhiDevice,
  RenderPipeline as RhiRenderPipeline,
  Sampler,
  Texture,
  TextureFormat,
  TextureView,
} from '@forgeax/engine-rhi';
import { err, ok, RhiError } from '@forgeax/engine-rhi';
import type { PipelineGroup2Contract, ShaderError } from '@forgeax/engine-shader';
import {
  DEFAULT_STANDARD_PBR_PARAM_SCHEMA,
  type MaterialRuntimeArtifact,
  type MaterialShaderArtifact,
} from '@forgeax/engine-shader';
import type {
  MaterialAsset,
  MaterialRenderState,
  ParamSchemaEntry,
  PassKind,
  PrimitiveTopology,
  VertexAttributeMap,
} from '@forgeax/engine-types';
import { derive, MAX_CLIPPING_PLANES } from '@forgeax/engine-types';
import type {
  MeshSsboBufferWrapper,
  MeshSsboCapacity,
  MeshSsboGrowController,
} from '../assembly/mesh-ssbo-grow';
import type { DeviceScope } from '../device/device-scope';
import type { EngineMetrics } from '../engine-metrics';
import type { RenderFeatureHost } from '../features/host';
import type { RenderFeatureShaderModuleMode } from '../features/types';
import type { GpuDrivenPbrPrograms } from '../gpu-driven/pbr-program';
import type { GpuDrivenShadowBatchProjection } from '../gpu-driven/production-raster';
import type { ShadowViewStatePool } from '../gpu-driven/shadow-views';
import {
  GPU_TEXTURE_USAGE_COPY_SRC,
  GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
  GPU_TEXTURE_USAGE_TEXTURE_BINDING,
} from '../gpu-texture-usage';
import type { SkylightFallback } from '../ibl/skylight-bind-group';
import type { BloomInspection, ShadowViewInvalidationReason } from '../inspection-types';
import type { HealthListenerRegistry, RhiErrorListenerRegistry } from '../lifecycle';
import {
  appliedOutputColorSpace,
  type OutputColorSpace,
  type OutputColorSpaceReport,
  type OutputColorSpaceState,
  observeDisplayP3Configuration,
  outputColorSpaceFallback,
  type SurfaceAlphaMode,
} from '../output-color-space';
import type { StandardTopologyInputValue } from '../pipeline/standard-lighting/topology';
import type { StandardProfile } from '../pipeline/standard-profile';
import type { PipelineBuilderShaderModuleFactory } from '../pipeline-builder';
import type { PointsLinesRecordPlan } from '../points-lines/record';
import type { RenderResourceScope } from '../publication/resource-scope';
import type { ReflectionProbeTable } from '../reflection/gpu-table';
import type { ReflectionProbeSelectionResult } from '../reflection/projection';
import type {
  AtmosphereShaderSources,
  DepthPyramidShaderSources,
  FrameObservationDomain,
  RenderPipelineObservationCaptureOwner,
  SsrShaderSources,
  VolumetricFogShaderSources,
} from '../render-contract';
import type { FrameList } from '../scene/frame-list';
import type { PersistentShadowCasterProjection } from '../scene/render-scene';
import type { DeferredAoNormalLayout } from '../ssao-config';
import type { SsrAdmissionIdentity } from '../ssr/admission';
import type { RenderTarget } from '../targets/contracts';
import type { RenderTargetPhysical } from '../targets/physical';
import type { LightModifierVersion } from './frame-lighting.js';
import type { DrawRows } from './frame-snapshot';
import type { GpuPassTimingError } from './gpu-pass-timing/errors';
import type { GpuPassTimingCapture, GpuPassTimingSession } from './gpu-pass-timing/session';
import type { MaterialBgAssemblyCache } from './material-bg-assembly-cache';

export interface PointsLinesRecordSubmission {
  readonly plan: PointsLinesRecordPlan;
  readonly vertexBuffer: Buffer;
  readonly indexBuffer: Buffer;
  readonly layoutProjection: VertexLayoutProjection;
}

export interface ReflectionProbeRecordState {
  readonly bindingClasses: ReadonlyMap<string, string>;
  readonly table: ReflectionProbeTable;
  readonly selections: ReadonlyMap<string, ReflectionProbeSelectionResult>;
  readonly graph: import('./typed-frame-graph').ReflectionProbeGraphState;
  /** Demand is derived from this frame's renderable/source selection. */
  readonly fallbackDemand?: boolean;
  /** Non-neutral sources require a nonzero diagnostic sample when capture is enabled. */
  readonly fallbackHasNonNeutral?: boolean;
  readonly completeSubmission: (
    submitted: boolean,
    completed?: Promise<unknown>,
    fallbackOutput?: {
      readonly format: TextureFormat;
      readonly size: { readonly width: number; readonly height: number };
      readonly frameId: number;
      readonly graphGeneration: number;
      readonly textureIdentity: number;
      readonly readback?: Promise<{
        readonly linearHdr: readonly [number, number, number, number];
        readonly hash: string;
        readonly graphGeneration: number;
        readonly textureIdentity: number;
      }>;
    },
    fallbackRequested?: boolean,
  ) => Promise<void>;
}

/** Group 1 selected by an ordinary raster PSO. Resource values and uniform addresses remain live. */
export interface RasterMaterialLayout {
  readonly layout: BindGroupLayout;
  readonly index: number;
  readonly shader: string;
  readonly schema: readonly ParamSchemaEntry[];
  readonly perShaderLayout: BindGroupLayout | undefined;
  readonly lit: boolean;
}

type MaterialPipelineLayoutOverride =
  | 'pbr'
  | 'hdrp-pbr'
  | 'pbr-skin'
  | 'gpu-driven-pbr'
  | 'gpu-driven-skin'
  | 'gpu-driven-cluster-pbr'
  | 'gpu-driven-cluster-skin'
  | 'surface-direct-pbr'
  | 'surface-direct-cluster-pbr'
  | 'scene-direct-unlit'
  | 'scene-direct-cluster-unlit';

export type MaterialShaderPipelineBuilder<Layout extends string = MaterialPipelineLayoutOverride> =
  (
    materialShaderId: string,
    isHdr: boolean,
    renderState?: MaterialRenderState,
    topology?: PrimitiveTopology,
    indexFormat?: 'uint16' | 'uint32',
    variantSet?: string,
    passKind?: PassKind,
    meshAttributes?: VertexAttributeMap,
    sampleCount?: number,
    /** Omitted uses the pass default; null explicitly requests no color targets. */
    colorFormatOverride?: GPUTextureFormat | null,
    shaderUvSetCount?: number,
    depthFormatOverride?: GPUTextureFormat | null,
    vertexLayout?: string,
    vertexLayoutProjection?: VertexLayoutProjection,
    shaderModuleMode?: RenderFeatureShaderModuleMode,
    layoutKindOverride?: Layout,
    /** Optional vertex entry override for receipt-owned scene-index passes. */
    vertexEntryPoint?: string,
    additionalColorFormats?: readonly GPUTextureFormat[],
    vertexEntry?: string,
    /** `null` selects a vertex-only depth pipeline; omitted keeps the program default. */
    fragmentEntry?: string | null,
    particleInputLanes?: number,
    constants?: Readonly<Record<string, number>>,
    waterInfoFormat?: 'rgba16float' | 'rgba32float',
    preparedStorageBindings?: boolean,
  ) => RhiRenderPipeline | null;

export interface MaterialShaderPipelineEntry {
  readonly rasterMaterialLayout?: RasterMaterialLayout;
  /** Both selected shadow stages ignore group 1 and the pass binding supplies this exact layout. */
  readonly shadowPassMaterialLayout?: BindGroupLayout;
  readonly pipeline: RhiRenderPipeline;
  readonly materialProgramKey?: string;
  readonly group2Contract: PipelineGroup2Contract;
  readonly waterGroup2Layout?: BindGroupLayout;
  /** The actual compiled program admitted with this pipeline, including reflected reads. */
  readonly program?: import('@forgeax/engine-shader').MaterialShaderProgram;
  readonly inputs?: import('../material-program-inputs').MaterialProgramInputs;
  /** Producer receipt for the exact artifact selected with this pipeline. */
  readonly receipt?: {
    readonly identity: string;
    readonly generation: number;
  };
}

import type {
  RenderDebugOverlay,
  RendererOptions,
  RenderPipelineContext,
  RenderRecordPhase,
} from '../render-contract';
import type { GpuDrivenStandardPbrFrameResources } from '../render-pipeline';
import type {
  DispatchList,
  MaterialSnapshot,
  SkyboxSnapshot,
  SkylightSnapshot,
} from '../render-system-extract';
import type {
  BindGroupCounts,
  BloomFrameReceipts,
  DispatchCounts,
  RenderFrameState,
  ValidatedRenderable,
} from './frame-snapshot';
import type { FoldDispatchPlan } from './mesh-ssbo';

export type PipelinePreparationCompletion = Promise<Result<void, RhiError | ShaderError>>;

export interface RenderSystemRuntime {
  /** Ownership of the resources used to prepare and record the current view. */
  viewOwner?: import('../world/view-settlement').ViewSettlementOwner | undefined;
  /** Prepared native feature resources available to material and geometry recording. */
  readonly sharedFeatureGpuWork?: import('../features/prepared-gpu-work').RenderFeatureGpuWorkOwner;
  /** Renderer admission options consumed by typed graph validation. */
  readonly options?:
    | Pick<
        RendererOptions,
        'featureTextureReadbackBudgetBytes' | 'staticShadowBudgetBytes' | 'retainIndirectBundles'
      >
    | undefined;
  /** Renderer submission identity shared by feature extraction and recording. */
  rendererFrameNumber?: number | undefined;
  readonly getWaterMaterialFramePublication?: (
    viewIdentity: string,
    frameGeneration: number,
    deviceGeneration: number,
  ) => import('../water/water-info-feature').WaterInfoFramePublication | undefined;
  /** Same-frame per-format WaterInfo arrays and shared wave buffers for this view. */
  readonly getWaterMaterialFrameBindings?: (input: {
    readonly waterInfoTextureViews: ReadonlyMap<string, import('@forgeax/engine-rhi').TextureView>;
    readonly waterInfoPublication?: import('../water/water-info-feature').WaterInfoFramePublication;
    readonly viewIdentity: string;
    readonly frameGeneration: number;
    readonly deviceGeneration: number;
    readonly viewOriginM: readonly [number, number, number];
    readonly waterMeshDraws: readonly import('../water/wave-material').WaterMeshInstanceDrawUpload[];
    readonly waterMeshDrawsOwned?: boolean;
  }) =>
    | ReadonlyMap<string, import('../water/wave-material').WaterMaterialFrameBindings>
    | undefined;
  /** Naga-derived Standard Cluster layouts published with the engine shader fleet. */
  readonly standardClusterAbi?:
    | import('../light-buffer-layout').StandardClusterReflectedAbi
    | undefined;
  /** Shared Render World, including synchronous record-stage scratch. */
  readonly renderWorld?: import('@forgeax/engine-ecs').World | undefined;
  /** Component-owned scope and binding facts for a composed or capture view. */
  readonly viewContext?: import('../world/view-record-context').ViewRecordContextState | undefined;
  readonly demandCapsuleShadow?:
    | ((
        source: import('../render-system-extract').RenderableSnapshot,
      ) => import('../capsule-shadow/world-capsules').CapsuleShadowSnapshot | undefined)
    | undefined;
  /**
   * The CPU Skin task `render-skin-demand` composed for this row before
   * recording; an unavailable pose, or a row outside the demand (reported as
   * `skin-demand-missing`), produces no draw.
   */
  readonly skinTask?:
    | ((
        source: Pick<import('../render-system-extract').RenderableSnapshot, 'entityKey'>,
        pass: 'main' | 'shadow',
      ) => import('./skin-tasks').SkinTaskBinding | undefined)
    | undefined;
  readonly growMeshSsbo?: MeshSsboGrowController['growMeshSsbo'] | undefined;
  readonly meshSsboState?: Readonly<MeshSsboCapacity> | undefined;
  /** The accepted program registry used by material layout and binding preparation. */
  readonly shaderRegistry?: import('@forgeax/engine-shader').ShaderRegistry;
  /** Final display observations wait for the screen UI composition. */
  deferFinalDisplayObservation?: boolean;
  standardSceneShaders?:
    | import('../pipeline/standard-deferred-lighting').StandardSceneShaderSources
    | undefined;
  readonly device: RhiDevice;
  /** Current renderer device generation used to fence receipt-bound captures. */
  readonly deviceGeneration?: number;
  /** Public receipt identity reserved before graph encoding. */
  readonly observationFrameId?: number | undefined;
  /** Graph identity written by the typed graph for the current receipt. */
  observationGraphGeneration?: number | undefined;
  /** Renderer-owned capture bridge consumed after queue submission. */
  readonly observationCaptureOwner?: RenderPipelineObservationCaptureOwner | undefined;
  /** Internal backend-fixture hook evaluated at the submit transaction edge. */
  readonly resolvePipelineReference?: import('../assembly/backend-contract').RhiBackendInstrumentation['resolvePipelineReference'];
  readonly beforeSubmit?: ((device: RhiDevice) => RhiError | undefined) | undefined;
  readonly deviceScope: DeviceScope;
  /** Domains explicitly armed for the frame being encoded. */
  readonly observationCaptureDomains?: readonly FrameObservationDomain[] | undefined;
  /** Armed once a caller observes `lod-occlusion`, keeping ordinary frames readback-free. */
  lodSelectionReadbackDemanded?: boolean | undefined;
  /** Retained once a caller requests linear-HDR/LDR readbacks so recovery stays on rgba16float. */
  linearObservationDemanded?: boolean | undefined;
  /** Resolve a recorder/backend wrapper before configuring the native surface. */
  readonly resolveSurfaceDevice?: (device: RhiDevice) => Result<RhiDevice, RhiError>;
  /**
   * Renderer-owned output colour-space negotiation. Absent means sRGB. The
   * record stage encodes `report.effective`; RenderTarget views pin sRGB.
   */
  readonly outputColorSpace?: OutputColorSpaceState | undefined;
  readonly errorRegistry: RhiErrorListenerRegistry;
  readonly debugOverlay?: RenderDebugOverlay | undefined;
  readonly viewportOutput?:
    | import('../viewport-output-contract').ViewportOutputExtension
    | undefined;
  readonly healthRegistry: HealthListenerRegistry;
  readonly getMaterialProjectionForPayload?: (
    material: MaterialAsset,
  ) => MaterialRenderProjection | undefined;
  readonly getMaterialArtifact?: (specializationKey: string) => MaterialRuntimeArtifact | undefined;
  /** Producer-owned cooked Standard PBR artifact used by GPU-driven projection. */
  readonly getMaterialShaderArtifact?: (
    materialShaderId: string,
    request?: import('../assembly/material/assembly').MaterialShaderArtifactRequest | boolean,
  ) => MaterialShaderArtifact | undefined;
  readonly getMaterialPipelineRequestInspection?: () => {
    readonly hits: number;
    readonly misses: number;
    readonly keyCharacters: number;
  };
  /** Candidate-only failure boundary; native PSO errors cannot poison the live frame. */
  /** Exact ordinary preparation request lookup; misses must not compile or allocate a PSO. */
  readonly lookupMaterialShaderPipeline?: RenderSystemInternals['getMaterialShaderPipeline'];
  readonly lookupMaterialShaderPipelineEntry?: RenderSystemInternals['getMaterialShaderPipelineEntry'];
  readonly withPipelinePreparationErrors?: (
    action: () => void,
    onPending?: (completion: PipelinePreparationCompletion | undefined) => void,
  ) => void;
  readonly prepareMaterialShaderPipeline?: RenderSystemRuntime['getMaterialShaderPipeline'];
  readonly prepareMaterialShaderPipelineEntry?: RenderSystemRuntime['getMaterialShaderPipelineEntry'];
  readonly getMaterialShaderPipeline?: MaterialShaderPipelineBuilder;
  readonly getMaterialShaderPipelineEntry?: (
    ...args: Parameters<NonNullable<RenderSystemRuntime['getMaterialShaderPipeline']>>
  ) => MaterialShaderPipelineEntry | null;
  /** Reflection-derived UV count included in the material PipelineSpec cache key. */
  readonly getMaterialShaderUvSetCount?: (materialShaderId: string) => number | undefined;
  /** Read a build-time cooked utility selected for the receiving device. */
  readonly getFeatureShaderSource?: ((identifier: string) => string | undefined) | undefined;
  readonly getMaterialShaderBindingContract?: (
    materialShaderId: string,
  ) => import('../features/plan').RenderFeatureMaterialShaderContract;
  readonly getParamSchema?: (materialShaderId: string) => readonly ParamSchemaEntry[] | undefined;
  readonly getMaterialBindGroupLayout?: (
    materialShaderId: string,
    materialParamSchema?: readonly ParamSchemaEntry[],
  ) => BindGroupLayout | undefined;
  /** Observe only an existing layout for the accepted program; never creates native work. */
  readonly lookupMaterialBindGroupLayout?: (
    materialShaderId: string,
    materialParamSchema?: readonly ParamSchemaEntry[],
  ) => BindGroupLayout | undefined;
  /** Fixed renderer-owned resources for one shared material parameter. The owner
   * retains the binding object while its content is unchanged, even across view reuse. */
  readonly preparedMaterialTexture?: {
    (
      material: MaterialSnapshot,
      parameter: string,
    ): { readonly textureView: TextureView; readonly sampler: Sampler } | undefined;
    /** Complete, immutable field domain, when declared. Missing values within it stay live. */
    readonly parameters?: ReadonlySet<string>;
  };
  /** Complete immutable numeric parameters for a renderer-owned preparation.
   * Preserve the object while addresses are unchanged; authored values remain on the snapshot. */
  readonly preparedMaterialParameters?: (
    material: MaterialSnapshot,
  ) => MaterialSnapshot['paramSnapshot'];
  /** Handle-first factory for built-in same-frame GPU producers. */
  readonly immediateShaderModuleFactory?: PipelineBuilderShaderModuleFactory;
  readonly metrics: EngineMetrics;
  readonly lookupPostProcess?: (
    id: string,
  ) => import('../fullscreen-post-process-pass').PostProcessShaderEntry | undefined;
  /** Reserve a distinct uniform for each write before submission. A lookup only reads the declaration. */
  readonly getPostProcessParamsBuffer?: (id: string, access?: 'write') => Buffer | undefined;
  readonly getPostProcessPipeline?: (
    id: string,
    bgl: BindGroupLayout,
    colorFormats: readonly GPUTextureFormat[],
    entry?: import('../fullscreen-post-process-pass').PostProcessShaderEntry,
    fragmentEntryPoint?: string,
    colorState?: import('@forgeax/engine-types').MaterialRenderState,
  ) => RhiRenderPipeline | null;
  /** Candidate-owned post-process pipelines transferred at publication. */
  readonly getRecoveryPostProcessPipelines?: () => ReadonlyMap<string, RhiRenderPipeline>;
  readonly clearPostProcessPipelineCache?: (id: string) => void;
  readonly invalidateShaderModule?: (label: string) => void;
  readonly dynamicTextureStore?: DynamicTextureStore | undefined;
  /** Resolves a render-target source to the active generation-owned GPU view. */
  readonly resolveRenderTargetTextureSource?: (
    source: import('../targets/contracts').RenderTargetTextureSource,
  ) => import('../targets/material-source').RenderTargetMaterialSourceBinding | undefined;
  /** Renderer-owned switchable TS / Rust-WASM RenderKernel bridge and retained pass pipeline caches. */
  readonly renderKernel?: import('./render-kernel-bridge').RenderKernelBridge | undefined;
  /** Renderer-owned external texture sources (GPUTexture import and per-frame video). */
  readonly externalTextures?:
    | import('../textures/external-texture').ExternalTextureBinder
    | undefined;
}

/** The Points/Lines rows a view prepared in RenderPrepare; main geometry reads, never prepares. */
export interface PointsLinesPreparedRows {
  /** The row's prepared draw, or undefined when its admission refused it. */
  submission(entry: Pick<ValidatedRenderable, 'source'>): PointsLinesRecordSubmission | undefined;
  /** The prepared row's address in the view's Points/Lines parameter buffer. */
  slot(entry: Pick<ValidatedRenderable, 'source'>): number;
}

export interface FxaaPassResources {
  readonly fxaaPipeline: RhiRenderPipeline | null;
  readonly fxaaBindGroupLayout: BindGroupLayout | null;
  readonly fxaaSampler: Sampler | null;
}

export interface SkyboxPassResources {
  readonly skyboxPipeline: RhiRenderPipeline | null;
  readonly skyboxPipelineMsaa: RhiRenderPipeline | null;
  /** Scene-compatible variant, prepared only when a depth-bearing sky draw is admitted. */
  readonly skyboxScenePipeline?:
    | ((
        sampleCount: 1 | 4,
        depthFormat: GPUTextureFormat,
        colorFormat: GPUTextureFormat,
      ) => RhiRenderPipeline)
    | undefined;
  readonly skyboxBindGroupLayout: BindGroupLayout | null;
  readonly skyboxSampler: Sampler | null;
  readonly skyboxRotationBuffer: Buffer | null;
}

export interface SsaoRasterPrograms {
  readonly layout: BindGroupLayout;
  readonly calc: RhiRenderPipeline;
  readonly blur: RhiRenderPipeline;
}

export interface LegacySsaoResources {
  readonly normal: SsaoRasterPrograms;
  readonly depth: SsaoRasterPrograms;
  readonly gbuffer: (layout: DeferredAoNormalLayout) => SsaoRasterPrograms | undefined;
}

export interface LegacyGtaoResources {
  readonly layout: BindGroupLayout;
  readonly pipeline: ComputePipeline;
  readonly gbuffer?: (() => ComputePipeline) | undefined;
}

/** Mutable targets and samplers start empty in every device generation and writable view. */
export const INITIAL_VIEW_PASS_RESOURCES = {
  configured: false,
  shadowTexture: null,
  shadowMapSize: 0,
  shadowCascadeCount: 0,
  ssaoFilteringSampler: null,
  ssaoDepthSampler: null,
  ssaoFallbackRawView: null,
} as const;

export interface PerPassResources {
  configured: boolean;
  readonly getFxaaResources?: (() => FxaaPassResources | undefined) | undefined;
  readonly getSkyboxResources?: (() => SkyboxPassResources | undefined) | undefined;
  readonly getLegacySsaoResources?: (() => LegacySsaoResources) | undefined;
  readonly getLegacyGtaoResources?: (() => LegacyGtaoResources) | undefined;
  ensureBloomResources?: () => void;
  getBloomResources?: () => BloomPersistentBundle | null;
  commitBloomResources?: () => void;
  commitBloomFrameReceipts?: (receipts: BloomFrameReceipts) => void;
  discardBloomResources?: () => void;
  retireBloomResources?: (completion: Promise<unknown>) => void;
  /** Drain candidate, active, and fence-retiring Bloom generations. */
  drainBloomResources?: () => void;
  inspectBloomResources?: (graph?: CompiledRenderGraphInfo) => BloomInspection;
  ssaoScreenPipeline?:
    | ((
        stage: import('../ssao-screen-program').SsaoScreenStage,
        normalLayout?: import('../ssao-config').DeferredAoNormalLayout,
        shaderFloat16?: boolean,
      ) => { readonly pipeline: RhiRenderPipeline; readonly layout: BindGroupLayout })
    | undefined;
  gtaoScreenComputePipeline?:
    | ((normalLayout?: import('../ssao-config').DeferredAoNormalLayout) => {
        readonly pipeline: ComputePipeline;
        readonly layout: BindGroupLayout;
      })
    | undefined;
  ssaoFilteringSampler: Sampler | null;
  ssaoDepthSampler: Sampler | null;
  ssaoFallbackRawView: TextureView | null;
  shadowTexture: Texture | null;
  shadowMapSize: number;
  shadowCascadeCount: number;
  shadowSampler: Sampler | null;
}

/** Renderer-private Bloom bundle selected for one record transaction. */
export interface BloomPersistentBundle {
  readonly scope: DeviceScope;
  readonly generation: number;
  readonly bloomHorizontalPipeline: RhiRenderPipeline | null;
  readonly bloomVerticalPipeline: RhiRenderPipeline | null;
  readonly bloomCompositePipeline: RhiRenderPipeline | null;
  readonly bloomHorizontalBindGroupLayout: BindGroupLayout | null;
  readonly bloomVerticalBindGroupLayout: BindGroupLayout | null;
  readonly bloomCompositeBindGroupLayout: BindGroupLayout | null;
  readonly bloomSampler: Sampler | null;
  readonly bloomHorizontalParamsBuffer: Buffer | null;
  readonly bloomVerticalParamsBuffer: Buffer | null;
  readonly bloomCompositeParamsBuffer: Buffer | null;
}

export interface PipelineState {
  /** Water wave group(2) layouts keyed by layout kind and WaterInfo format. */
  /** Physical producer's fixed shadow ABI; borrowed states omit this authority. */
  readonly shadowViewResources?: import('./shadow-view-resources').ShadowViewResources;
  /** Device that owns every opaque handle in this pipeline state. */
  readonly device: RhiDevice;
  readonly format: TextureFormat;
  readonly colorAttachmentFormat: TextureFormat;
  /** Surface route committed by configureSurface for inspection provenance. */
  readonly surfaceProfile?: 'dual-view' | 'raw-only';
  readonly viewBindGroupLayout: BindGroupLayout;
  /** Device capability gate for the optional SpotLight projector binding. */
  readonly projectorAvailable?: boolean;
  readonly materialBindGroupLayout: BindGroupLayout;
  readonly meshBindGroupLayout: BindGroupLayout;
  readonly viewUniformBuffer: Buffer;
  readonly pointsLinesViewBuffer?: Buffer | undefined;
  readonly ensurePointsLinesViewCapacity?: (slots: number) => void;
  readonly shadowCasterCascadeBuffer: Buffer;
  readonly materialUniformBuffer: MeshSsboBufferWrapper;
  readonly meshStorageBuffer: MeshSsboBufferWrapper;
  readonly instancesBindGroupLayout: BindGroupLayout;
  /** Probe-enabled slot-3 layout; omitted from no-probe bind groups. */
  readonly probeInstancesBindGroupLayout?: BindGroupLayout;
  readonly identityInstanceBuffer: Buffer;
  readonly defaultSampler: Sampler;
  /** Nearest/clamp sampler required by r32float Surface depth input. */
  readonly surfaceMediumDepthSampler?: Sampler;
  readonly fallbackTextureView: TextureView;
  readonly unlitPipeline: RhiRenderPipeline | null;
  /** Producer-resolved Standard PBR UV ABI count for geometry projection. */
  readonly standardPbrShaderUvSetCount: number;
  /** Reflection-derived Cluster slot/uniform ABI selected during device preparation. */
  readonly standardClusterAbi?:
    | import('../light-buffer-layout').StandardClusterReflectedAbi
    | undefined;
  readonly unlitPipelineMsaa: RhiRenderPipeline | null;
  readonly unlitPipelineHdrMsaa: RhiRenderPipeline | null;
  readonly pbrPipelineLayout: PipelineLayout | null;
  /** Dedicated slot-3 layout for scene-index GPU-driven Standard PBR draws. */
  readonly gpuDrivenPrimitiveBindGroupLayout?: BindGroupLayout | null;
  readonly gpuDrivenSkinPrimitiveBindGroupLayout?: BindGroupLayout | null;
  readonly gpuDrivenInstancesBindGroupLayout?: BindGroupLayout | null;
  /** Direct Surface slot-3 ABI: instances + retained medium frame resources. */
  readonly surfaceDirectInstancesBindGroupLayout?: BindGroupLayout | null;
  /** Direct draws of a GPU Scene slot: the scene instance and primitive tables. */
  readonly sceneDirectInstancesBindGroupLayout?: BindGroupLayout | null;
  readonly sceneDirectPipelineLayout?: PipelineLayout | null;
  /** Texture-table scene-direct layout under the cluster group(2). */
  readonly sceneDirectClusterPipelineLayout?: PipelineLayout | null;
  readonly gpuDrivenPbrPipelineLayout?: PipelineLayout | null;
  /** Device-owned shader modules paired with their exact Standard PBR receipts. */
  readonly gpuDrivenPbrPrograms?: GpuDrivenPbrPrograms;
  readonly gpuDrivenPbrSkinPipelineLayout?: PipelineLayout | null;
  /** Clustered group(2) layouts paired with the scene-index slot(3). */
  readonly pbrProbePipelineLayout?: PipelineLayout | null;
  readonly hdrpPbrPipelineLayout: PipelineLayout | null;
  readonly hdrpMeshBindGroupLayout?: BindGroupLayout | null;
  readonly hdrpProbePbrPipelineLayout?: PipelineLayout | null;
  readonly hdrpClusterMembershipPipeline: ComputePipeline | null;
  readonly hdrpClusterMembershipBindGroupLayout: BindGroupLayout | null;
  readonly pbrSkinPipelineLayout: PipelineLayout | null;
  readonly pbrSkinProbePipelineLayout?: PipelineLayout | null;
  readonly pbrSkinMeshBindGroupLayout: BindGroupLayout | null;
  readonly hdrpSkinPipelineLayout: PipelineLayout | null;
  readonly hdrpSkinProbePipelineLayout?: PipelineLayout | null;
  readonly hdrpSkinMeshBindGroupLayout: BindGroupLayout | null;
  readonly defaultWhiteTextureView: TextureView;
  readonly defaultNormalTextureView: TextureView;
  /** White volume for `texture_3d` material params before their source promotes. */
  readonly defaultWhite3dTextureView?: TextureView;
  /** Texture behind `defaultWhite3dTextureView`: the unit density of uniform volumetric fog. */
  readonly defaultWhite3dTexture?: Texture;
  /** White array for `texture_2d_array` material params before their source promotes. */
  readonly defaultWhite2dArrayTextureView?: TextureView;
  /** Missing anisotropy maps encode a neutral direction and unit strength. */
  readonly defaultAnisotropyTextureView?: TextureView;
  readonly unlitPipelineHdr: RhiRenderPipeline | null;
  readonly shadowFallbackTextureView: TextureView;
  /** Two-layer depth array cleared to 0 (Reverse-Z far) for unshadowed directional/spot bindings. */
  readonly shadowArrayFallbackTextureView: TextureView;
  readonly shadowAtlasFallbackTextureView: TextureView;
  readonly extendedLightingAvailable?: boolean;
  readonly atmosphereAvailable?: boolean;
  readonly viewLinearSampler?: Sampler;
  readonly atmosphereFallbackView?: TextureView | undefined;
  readonly atmosphereDistantSkyFallback?: Buffer | undefined;
  readonly iesProfileTexture?: Texture;
  readonly cookieTexture?: Texture;
  readonly cookieMatrixBuffer?: Buffer;
  spotModifierUploadState?: {
    recent?: LightModifierVersion[];
    readonly ies: Map<number, LightModifierVersion>;
    readonly cookie: Map<number, LightModifierVersion>;
    readonly cookieMatrix: Map<number, Float32Array>;
  };
  readonly iesProfileTextureView?: TextureView;
  readonly cookieTextureView?: TextureView;
  readonly ltcLambertTextureView?: TextureView;
  readonly ltcGgxTextureView?: TextureView;
  readonly shadowParamsBuffer: Buffer;
  readonly skylightFallback: SkylightFallback | null;
  readonly perPassResources: PerPassResources;
}

export interface RenderSystemInternals extends RenderSystemRuntime {
  readonly viewportHits?: ReturnType<
    typeof import('../assembly/viewport-hit-requests').createViewportHitRequests
  >;

  /** The Render World view entity this system records; its attempts write `ViewSubmission`. */
  viewEntity?: import('@forgeax/engine-ecs').EntityHandle | undefined;
  /** Renderer-shared instance projections of published rows, prepared once at acceptance. */
  readonly instanceCollections?: import('../instances').InstanceProjectionStore | undefined;
  /** @internal Opt-in bounded trace for one RenderFeature's graph projection. */
  featureGraphConformanceTrace?: import('../features/feature-graph-conformance-trace').FeatureGraphConformanceTraceState;
  /** Renderer-owned screen UI is encoded after all views, before the one submit. */
  encodePresentation?: (encoder: RhiCommandEncoder) => void;
  /** Optional final display target; private camera selection remains with viewOutput. */
  readonly presentationOutput?: Texture | undefined;
  featureSceneInputs?: ReturnType<
    typeof import('../assembly/feature-scene-inputs').createFeatureSceneInputs
  >;
  framePassNames?: string[];
  submittedPassNames?: readonly string[];
  /** @internal Bounded CPU-to-GPU graph-pass join rows for one profiled receipt. */
  renderPassCpuIdentityCapture?:
    | import('../render-contract').RenderPassCpuIdentityCapture
    | undefined;
  readonly canvas: Pick<HTMLCanvasElement, 'width' | 'height'>;
  readonly viewOutput?:
    | {
        readonly texture: Texture;
        readonly width: number;
        readonly height: number;
        readonly eye?: import('../components/stereo-camera').StereoEye;
      }
    | undefined;
  /**
   * A capture view's recording: its auxiliary Camera and the live target
   * write its capture graph imports. Absent for display recordings.
   */
  readonly captureView?:
    | {
        readonly camera: number;
        readonly state: import('./target-capture-graph').CubeCaptureGraphState;
      }
    | undefined;
  /** Build identity injected by the host's build-tool adapter. */
  readonly build?: string | undefined;
  /** Host identity binding for the renderer-owned SSR dependency seam. */
  readonly ssrIdentity?: SsrAdmissionIdentity | undefined;
  readonly captureReflectionFallbackReadback?: boolean | undefined;
  readonly shadowWorkload?: boolean | undefined;
  /** Current immutable author request, before device or view selection. */
  readonly requestedStandardProfile?: import('../render-contract').RenderProfile | undefined;
  readonly standardProfile?: StandardProfile | undefined;
  readonly standardPipeline: RenderFrameState['activePipeline'];
  readonly featureHost?: RenderFeatureHost | undefined;

  /** Install a detached feature host only at the recovery publication boundary. */
  readonly setFeatureHost?: ((host: RenderFeatureHost) => void) | undefined;
  readonly shaderModuleFactory?: PipelineBuilderShaderModuleFactory;
  readonly createShaderModule?: (
    device: import('@forgeax/engine-rhi').RhiDevice,
    descriptor: { readonly code: string; readonly label?: string },
  ) => Promise<
    Result<import('@forgeax/engine-rhi').ShaderModule, import('@forgeax/engine-rhi').RhiError>
  >;
  readonly profiler?: Profiler | undefined;
  readonly context: RhiCanvasContext | null;
  readonly getPipelineState: () => PipelineState | null;
  readonly assets: AssetRegistry;
  readonly gpuStore: import('../device/gpu-residency').GpuResidencyCache;
  readonly buildPostProcessPipeline?:
    | ((
        entry: import('../fullscreen-post-process-pass').PostProcessShaderEntry,
        bgl: BindGroupLayout,
        colorFormats: readonly GPUTextureFormat[],
        label: string,
        colorState?: import('@forgeax/engine-types').MaterialRenderState,
        rendererOwnedSource?: boolean,
      ) => RhiRenderPipeline | null)
    | undefined;
  readonly prepareSceneAddressCapacity?: (
    scene: import('../gpu-scene').GpuScene,
    extent: number,
    current: () => boolean,
    capture?: (settle: () => Promise<Result<void, import('@forgeax/engine-rhi').RhiError>>) => void,
  ) => Generator<void>;
  readonly prepareSceneInputBindings?: (
    scene: import('../gpu-scene').GpuScene,
    input: import('../gpu-scene-inputs').GpuSceneInputPreparation,
    tables?: import('../gpu-scene').GpuSceneTableBindingTarget,
  ) => Result<
    import('../gpu-driven/view-input-bindings').GpuViewInputPreparation,
    import('@forgeax/engine-rhi').RhiError
  >;

  /** The Renderer's one scene composition, shared by every system and CameraView. */
  sceneComposition?: import('../scene/scene-composition').SceneComposition | undefined;
  /** Renderer-owned diffuse GI budget split shared by every CameraView's field. */
  giBudget?: import('../raytracing/diffuse-gi-budget').DiffuseGiBudget | undefined;
  rendererCaptureOwner?: import('../capture/renderer-captures').RendererCaptureOwner | undefined;
  gpuPassTimingSession?: GpuPassTimingSession | undefined;
  gpuPassTimingCapture?: GpuPassTimingCapture | undefined;
  gpuPassTimingViewId?: number | undefined;
  gpuPassTimingSubmittedWork?: Promise<void> | undefined;
  gpuPassTimingDeviceGeneration?: number | undefined;
  gpuPassTimingBeginReason?: GpuPassTimingError | undefined;
  readonly getRenderTargetPhysical?: (target: RenderTarget) => RenderTargetPhysical | undefined;
  /** Lifecycle for Renderer-owned targets, such as a targetless PlanarReflection's mirror. */
  readonly ownedRenderTargets?: import('../capture/planar-target').PlanarTargetHost | undefined;
  readonly markRenderTargetSubmitted?: (
    target: RenderTarget,
    physical: RenderTargetPhysical,
  ) => void;
  readonly stageRenderTargetWrite?: (
    write: import('../assembly/render-target-host').RenderTargetPhysicalWrite,
  ) => void;
  readonly encodeRenderTargetReadbacks?: (encoder: RhiCommandEncoder) => void;
  readonly hasFramebufferSnapshotTarget?: boolean;
  readonly encodeFramebufferSnapshots?:
    | ((
        encoder: RhiCommandEncoder,
        source: import('../targets/framebuffer-snapshot').FramebufferSnapshotSource,
      ) => void)
    | undefined;
  /** Device-owned volume programs are published together after first demand. */
  volumetricFogShaders?: VolumetricFogShaderSources | undefined;
  /** Start or join the current generation's volume preparation. True while pending. */
  readonly requestVolumetricFogPrograms?: () => boolean;
  /** Composed renderer utility sources installed atomically at build-ready. */
  ssrShaders?: SsrShaderSources | undefined;
  depthPyramidShaders?: DepthPyramidShaderSources | undefined;
  /** Composed renderer utility sources installed atomically at build-ready. */
  atmosphereShaders?: AtmosphereShaderSources | undefined;
}

export interface _StandardForwardSceneView {
  /** Requested editor capture, owned only by the currently recording display view. */
  readonly viewportHit?: import('../assembly/viewport-hit-proxy').ViewportHitCapture;

  readonly surfaceFluidSimulation?: import('../ibl/skylight-bind-group').WaterFluidBindGroupResources;
  /** This record's admitted Water rows; persistent resources stay with the runtime. */
  readonly resolveWaterMaterialDrawBinding?:
    | ((
        source: import('../render-system-extract').RenderableSnapshot,
      ) => import('../water/wave-material').WaterMaterialDrawBinding | undefined)
    | undefined;
  /** One finalized record frame owns its admitted Water shadow context. */
  readonly waterMaterialRecordCache?: WaterMaterialRecordCacheOwner;
  readonly scenePassDraws?: import('./scene-pass-work').ScenePassDraws | undefined;
  /** The WaterInfo graph target format used to select compatible material bindings. */
  readonly waterInfoFormat?: 'rgba16float' | 'rgba32float';
  /** This view's `render-ssr-admission` demand for the reflection fallback lane. */
  readonly reflectionFallbackDemand?: boolean;
  readonly capturedAtmosphere?: import('../environment/storage').AtmosphereStorage | undefined;
  readonly visibleSurface?: import('../raytracing/visible-surface').VisibleSurfaceProjection;
  readonly environmentIbl?: { readonly skySh: Buffer; readonly prefilter: TextureView };
  readonly captureDispatch?: DispatchList;
  readonly assets: AssetRegistry;
  readonly store: import('../device/gpu-residency').GpuResidencyCache;
  readonly planarReflectionView?: TextureView;
  readonly planarReflectionPhysical?: import('../targets/physical').RenderTargetPhysical;
  /** A target-writing capture explicitly disables sampling its own planar output. */
  readonly planarReflectionAllowed?: boolean;
  /** Records this frame's planar mirror on the display view's resolved shadow layers. */
  planarReflectionCapture?:
    | ((shadows: import('../typed-shadow-passes').ResolvedShadowTargets) => void)
    | undefined;
  readonly forwardShadowCascades?: import('../world/render-lights').DirectionalCascades | undefined;
  readonly pipelineState: PipelineState;
  readonly bloomResources?: BloomPersistentBundle | null;
  readonly runtime: RenderSystemRuntime;
  /** Shared producer selected once for this exact graph execution. */
  readonly sharedFeatureGraph?:
    | import('../assembly/feature-frame-graph').SharedFeatureGraphPublication
    | undefined;
  readonly validatedOrdered: DrawRows;
  readonly scenePassWork?: ReadonlyMap<
    import('./scene-pass-work').ScenePassRequest,
    import('./scene-pass-work').ScenePassDraws
  >;
  /** Residency-validated explicit preparation rows, including hidden meshes. */
  readonly pipelinePreparationEntries?: DrawRows;
  /** Existing scene owner policy, also available before its first GPU batch. */
  readonly gpuDrivenGeometryLane?: 'automatic' | 'direct';
  readonly gpuDrivenShadowPreparationArtifacts?: ReadonlyMap<string, MaterialShaderArtifact>;
  readonly currentTransparency?: import('../render-pipeline').RenderPipelineTopology['transparency'];
  readonly currentTransmissionDemand?:
    | import('../transmission/projection').TransmissionDemand
    | undefined;
  readonly currentMaterialDepthDemand?: boolean | undefined;
  /** The current ordered Forward color draws own opaque depth for this view. */
  readonly ordinaryDepthViewTargets?: import('./frame-lighting').ViewBindGroupTargets;
  readonly viewBindGroup: BindGroup | null;
  /** Dynamic View-UBO slot used by auxiliary cube/probe face cameras. */
  readonly viewBindGroupDynamicOffset?: number;
  /** Analytic fog or finite atmosphere can affect this View; absence stays conservative. */
  readonly viewFog?: boolean | undefined;
  readonly vertexHeightFog?: boolean | undefined;
  /** A raw scene capture: its base View slot carries the medium inline. */
  readonly captureInlineFog?: boolean | undefined;
  /** Proven Forward WebGL2 shadow demand; absent keeps the shader's per-draw reception. */
  readonly viewShadows?: boolean | undefined;
  /** Bind the translucent View copy matching each blended draw's composition. */
  readonly translucentFog?: boolean;
  readonly meshBindGroup: BindGroup | null;
  readonly frameState: RenderFrameState;
  readonly bakedField?: import('../raytracing/renderer-baked-field').PreparedBakedField | undefined;
  readonly dispatchCounts: DispatchCounts;
  readonly bindGroupCounts: BindGroupCounts;
  readonly skylight: SkylightSnapshot | undefined;
  readonly skylightCount: number;
  readonly skybox: SkyboxSnapshot | undefined;
  readonly profilePhase?: <T>(phase: RenderRecordPhase, action: () => T) => T;
  /** Why the CPU directional cache cannot reuse its layers; undefined on reuse. */
  readonly shadowUpdatePolicy?: (
    identity: import('../gpu-driven/shadow-views').ShadowViewIdentity,
  ) =>
    | {
        readonly constantBias?: boolean;
        readonly channels?: number;
        readonly auto: boolean;
        readonly revision: import('./shadow-raster-ledger').ShadowUpdateRevision;
        readonly viewport?: readonly [number, number];
      }
    | undefined;
  readonly directionalShadowCacheMiss: ShadowViewInvalidationReason | undefined;
  /** Fitted for this recording. Multiple camera preparations can share the device pipeline. */
  readonly directionalDepthSize?: number;
  readonly directionalDepthViews?: number;
  /** Authored CPU cascade decision; absent preserves the whole-map policy. */
  readonly directionalShadowCascadeMiss?:
    | readonly (ShadowViewInvalidationReason | undefined)[]
    | undefined;
  readonly world: RenderResourceScope;
  readonly resourceScopes?: RenderResourceScope;
  readonly tonemapActive: boolean;
  readonly geometryDepthKey: string | null;
  readonly skyboxActive: boolean;
  readonly splitLdrSprite: boolean;
  readonly transparentColorFormat?: GPUTextureFormat;
  /** Second Standard main-pass attachment used by the fallback producer. */
  readonly reflectionFallbackColorFormat?: GPUTextureFormat;
  readonly dispatch: DispatchList;
  readonly clusterViewReady: boolean;
  readonly hdrpClusterMembershipBindGroup: BindGroup | null;
  /** Prepared Standard lighting declaration accepted by this graph frame. */
  readonly standardLighting?: StandardTopologyInputValue;
  /** Plane-bias Vogel-PCF directional shadow receiver (1..4 cascades). */
  readonly directionalShadowSimple?: boolean;
  /** Independent per-frame proof that no extended light modifiers are needed. */
  readonly leanLighting?: boolean;
  /** Packed forward lighting override specialization (filter + latched light presence + lean). */
  readonly standardLightingSpecialization?: number;
  readonly foldDispatchPlan: FoldDispatchPlan | null;
  readonly materialSlotIndices: FrameList<readonly number[]>;
  readonly materialSlots: readonly MaterialSnapshot[];
  readonly materialBindings: readonly import('./fold-buckets').MaterialBinding[];
  /** Absent for a direct helper caller that has not prepared a native table. */
  readonly materialBindingSlots?: import('./fold-buckets').MaterialBindingSlots;
  readonly materialSlotCount: number;
  /** Filled by main-pass material producers before the GPU-driven raster tail. */
  readonly gpuDrivenStandardPbrFrameResources?: GpuDrivenStandardPbrFrameResources;
  /** Scene table retained by the renderer even when no draw is GPU-admitted. */
  readonly gpuDrivenSceneMaterialBuffer?: Buffer;
  /** Retained scene tables (storage or texture backend) read in place by scene-direct draws. */
  readonly gpuDrivenScene?: import('../gpu-scene').GpuScene;
  /** Texture-table slot of a row recorded without a native Scene. */
  readonly gpuDrivenSceneSlotForEntity?: (
    entityKey: number,
  ) => { readonly slot: number } | undefined;
  /** Accepted main-pass ownership shared with the post-submit draw receipts. */
  readonly gpuDrivenSelection?: import('../gpu-driven/draw-selection').GpuDrawSelection | undefined;
  readonly gpuDrivenShadowViews?: ShadowViewStatePool;
  readonly shadowDirectRequired?: boolean;
  readonly gpuDrivenShadowBatchProjections?: ReadonlyMap<
    string,
    ReadonlyMap<number, GpuDrivenShadowBatchProjection>
  >;
  readonly materialFrame?: import('../scene/material-dispatch').MaterialFrame;
  /** RenderRecord attempt owner for successful adjacent stock ShadowCaster PSOs. */
  readonly shadowPipelineSelectionOwner?:
    | import('./shadow-pass').ShadowPipelineSelectionOwner
    | undefined;
  readonly shadowSlotForEntity?: (
    entityKey: number,
  ) => { readonly slot: number; readonly generation: number } | undefined;
  /** Per-shadow-view frusta shared by GPU compaction and CPU draw routing. */
  readonly shadowViewPlanesByView?: ReadonlyMap<string, Float32Array>;
  /** Capsule-ready casters leave directional cascades when this lane has its consumer. */
  readonly capsuleShadowDirectional?: boolean;
  /** Shading light for capsule shadows; present when admitted casters left the cascades. */
  readonly capsuleShadowLight?: {
    readonly direction: ArrayLike<number>;
    readonly coneHalfAngle: number;
    /** Accepted source roster, including camera-culled casters, independent of draw passes. */
    readonly renderables: FrameList<import('../render-system-extract').RenderableSnapshot>;
  };
  /** Record-owned finalized dispatch facts shared by capture and shadow graph views. */
  /** Same-frame stock material admission shared by graph predicates and record passes. */
  readonly mainPassMaterialSelection?: import('./main-pass').MainPassMaterialSelectionOwner;
  readonly geometryMaterialPasses?:
    | import('./material-pass-groups').PreparedGeometryMaterialPasses
    | undefined;
  /** Complete retained ShadowCaster rows, including camera-culled casters. */
  readonly shadowValidatedOrdered?: DrawRows;
  /** Dispatch entries remapped to the complete retained ShadowCaster rows. */
  readonly shadowDispatch?: DispatchList;
  /** Shadow row base in materialSlotIndices; physical mesh addresses live on each draw. */
  readonly shadowMaterialRowBase?: number;
  readonly shadowCasterBounds?: PersistentShadowCasterProjection['worldBoundsOf'];
  readonly shadowCasterRecordingBounds?: PersistentShadowCasterProjection['recordingWorldBoundsOf'];
  readonly pointsLines: PointsLinesPreparedRows | undefined;
  readonly materialBgAssemblyCache: MaterialBgAssemblyCache;
  /** Record-stage proof callback; invoked only after a real draw command is encoded. */
  readonly onRenderableDraw?: import('./gpu-draw-receipts').RenderableDrawRecorder;
  readonly reflectionProbes?: ReflectionProbeRecordState;
  /** Physical filter and array-migration work owned by this recording's probe producer. */
  readonly probeFilterWork?: ReflectionProbeRecordState['graph'] | undefined;
}

export interface WaterMaterialRecordCacheCandidate {
  readonly context: _InternalRenderPipelineContext;
  readonly inputContext: _InternalRenderPipelineContext;
  readonly validatedOrdered: DrawRows;
  readonly drawClosure: import('../water/mesh-source-admission').WaterMaterialAdmissionDrawClosure;
  readonly frameGeneration: number;
  readonly viewIdentity: string;
  readonly deviceGeneration: number;
  readonly pipelineState: PipelineState;
  readonly viewOrigin: readonly [number, number, number];
  readonly waterTargets:
    | ReadonlyMap<string, Readonly<{ view: GraphTextureView; format: TextureFormat }>>
    | undefined;
  readonly graphTargets: ReadonlyMap<string, GraphTextureView> | undefined;
  readonly textureViews: ReadonlyMap<string, TextureView> | undefined;
  readonly publication: import('../water/water-info-feature').WaterInfoFramePublication | undefined;
  readonly publicationResolver: RenderSystemRuntime['getWaterMaterialFramePublication'];
  readonly bindingResolver: RenderSystemRuntime['getWaterMaterialFrameBindings'];
  readonly bindings:
    | ReadonlyMap<string, import('../water/wave-material').WaterMaterialFrameBindings>
    | undefined;
}

export interface WaterMaterialRecordCacheOwner {
  readonly passes?: _StandardForwardSceneView['scenePassWork'];
  readonly waterByPass?: ReturnType<typeof import('./scene-pass-work').scenePassWaterDraws>;
  readonly validatedOrdered: DrawRows;
  readonly frameGeneration: number;
  readonly drawClosure:
    | import('../water/mesh-source-admission').WaterMaterialAdmissionDrawClosure
    | undefined;
  candidate: WaterMaterialRecordCacheCandidate | undefined;
}

export type _InternalRenderPipelineContext = RenderPipelineContext & _StandardForwardSceneView;

export type RecordProfileRunner = <T>(phase: RenderRecordPhase, action: () => T) => T;

/** Runs `action` inside `phase` when a profiler runner is attached; otherwise calls it directly. */
export function runRecordProfilePhase<T>(
  runner: RecordProfileRunner | undefined,
  phase: RenderRecordPhase,
  action: () => T,
): T {
  return runner === undefined ? action() : runner(phase, action);
}

/** Run `action` inside a `render` profiler phase; profiler failures never alter rendering. */
export function beginProfiledRenderPhase(
  session: RecorderSession | undefined,
  phase: string,
): (() => void) | undefined {
  try {
    if (session?.beginPhase('render', phase).ok !== true) return undefined;
  } catch {
    // Profiler failures never alter rendering.
    return undefined;
  }
  return () => {
    try {
      session?.endPhase();
    } catch {
      // Profiler failures never alter rendering.
    }
  };
}

export function runProfiledRenderPhase<T>(
  session: RecorderSession | undefined,
  phase: string,
  action: () => T,
): T {
  const endPhase = beginProfiledRenderPhase(session, phase);
  try {
    return action();
  } finally {
    endPhase?.();
  }
}

/**
 * The record-phase runner of a profile session. `passes` deliberately keeps
 * only the graph-pass boundary plus once-per-record owners (GPU-driven
 * prepare). The same runner is also called by geometry/material helpers;
 * invoking those wrappers would turn a pass probe into the high-overhead
 * per-draw `nested` probe.
 */
export function recordProfileRunner(
  profileSession: RecorderSession | undefined,
): RecordProfileRunner | undefined {
  if (profileSession === undefined || profileSession.detail === 'owner') return undefined;
  return function recordProfilePhase<T>(phase: RenderRecordPhase, action: () => T): T {
    if (profileSession.detail === 'passes' && !isPassProfilePhase(phase)) return action();
    return runProfiledRenderPhase(profileSession, phase, action);
  };
}

/** Graph-pass boundaries and once-per-record GPU-driven owners under `passes` detail. */
export function isPassProfilePhase(phase: RenderRecordPhase): boolean {
  return (
    (phase.startsWith('record/gpu-driven-prepare') && !phase.endsWith('/groups/key')) ||
    phase === 'record/graph-execute' ||
    phase.startsWith('record/graph-execute/pass/') ||
    (phase.startsWith('record/graph-execute/') &&
      (!phase.slice('record/graph-execute/'.length).includes('/') ||
        phase.endsWith('/geometry-loop')))
  );
}

export const STANDARD_PBR_UBO_SIZE = derive(DEFAULT_STANDARD_PBR_PARAM_SCHEMA).uboLayout.totalBytes;
export const MATERIAL_UNIFORM_BYTES = STANDARD_PBR_UBO_SIZE + (MAX_CLIPPING_PLANES + 1) * 16;
export const MATERIAL_PER_ENTITY_STRIDE = Math.ceil(MATERIAL_UNIFORM_BYTES / 256) * 256;

export type SwapChainFormatPair = {
  readonly storage: GPUTextureFormat;
  readonly view: GPUTextureFormat;
  readonly fallbackReason?: 'preferred-canvas-format-missing';
};

/** Internal closed projection of the concrete surface route. */
export type SurfaceProfile =
  | {
      readonly kind: 'dual-view';
      readonly storageFormat: GPUTextureFormat;
      readonly viewFormat: GPUTextureFormat;
      readonly viewFormats: readonly [GPUTextureFormat];
      readonly hasDisplayEndpoint: true;
    }
  | {
      readonly kind: 'raw-only';
      readonly storageFormat: GPUTextureFormat;
      readonly viewFormat: GPUTextureFormat;
      readonly viewFormats: readonly [];
      readonly hasDisplayEndpoint: false;
    };

export interface SurfaceCapabilityFacts {
  /** Concrete wgpu downlevel `SURFACE_VIEW_FORMATS` flag. */
  readonly surfaceViewFormats: boolean;
  readonly rawAttachment: boolean;
  readonly floatRenderAttachment: boolean;
  /** Standard Forward direct-output mode writes display-encoded 8-bit color without float RTs. */
  readonly directOutput?: boolean;
}

const rawEndpointFailure = (expected: string, hint: string, message: string) =>
  err(
    RhiError.runtimeFailure(expected, hint, {
      error: { code: 'surface-raw-endpoint-failed', message },
    }),
  );

export function resolveSurfaceProfile(
  storageFormat: GPUTextureFormat,
  viewFormat: GPUTextureFormat,
  facts: SurfaceCapabilityFacts,
): Result<SurfaceProfile, RhiError> {
  if (facts.surfaceViewFormats)
    return ok({
      kind: 'dual-view',
      storageFormat,
      viewFormat,
      viewFormats: [viewFormat],
      hasDisplayEndpoint: true,
    });
  if (!facts.rawAttachment || (!facts.floatRenderAttachment && facts.directOutput !== true))
    return rawEndpointFailure(
      'raw surface attachment and rgba16float render attachment capabilities',
      'surface profile cannot establish a raw-only linear output route',
      'raw-only surface capabilities are incomplete',
    );
  return ok({
    kind: 'raw-only',
    storageFormat,
    viewFormat: storageFormat,
    viewFormats: [],
    hasDisplayEndpoint: false,
  });
}

function negotiateSurfaceTextureUsage(
  context: RhiCanvasContext,
  device: RhiDevice,
): Result<number, RhiError> {
  const isWebGl2 = (device.caps?.backendKind ?? 'webgpu') === 'wgpu-webgl2';
  const supported = context.supportedTextureUsages;
  const has = (usage: number) => supported === undefined || (supported & usage) === usage;
  if (!has(GPU_TEXTURE_USAGE_RENDER_ATTACHMENT))
    return err(
      RhiError.runtimeFailure(
        'the concrete surface supports render attachment usage',
        'recreate a surface advertising RENDER_ATTACHMENT before rendering',
      ),
    );
  return ok(
    GPU_TEXTURE_USAGE_RENDER_ATTACHMENT |
      (!isWebGl2 && (device.caps?.storageBuffer ?? true) && has(GPU_TEXTURE_USAGE_TEXTURE_BINDING)
        ? GPU_TEXTURE_USAGE_TEXTURE_BINDING
        : 0) |
      (!isWebGl2 && has(GPU_TEXTURE_USAGE_COPY_SRC) ? GPU_TEXTURE_USAGE_COPY_SRC : 0),
  );
}

/**
 * Configure the canvas surface and negotiate its presentation colour space.
 * sRGB keeps the spec default (no `colorSpace` member). Display P3 is
 * requested explicitly and verified through `getConfiguration()`; any
 * rejection or absence reconfigures the default sRGB surface and returns a
 * structured fallback so the Output Transform never encodes a gamut the
 * surface does not present.
 */
export function configureSurface(
  context: RhiCanvasContext,
  device: RhiDevice,
  format: TextureFormat,
  colorAttachmentFormat: TextureFormat,
  colorSpace: OutputColorSpace = 'srgb',
  requestedAlphaMode: SurfaceAlphaMode = 'opaque',
  directOutput = false,
): Result<OutputColorSpaceReport, RhiError> {
  const isWebGl2 = (device.caps?.backendKind ?? 'webgpu') === 'wgpu-webgl2';
  const internal = device as unknown as { readonly surfaceViewFormats?: boolean };
  const profile = resolveSurfaceProfile(format, colorAttachmentFormat, {
    surfaceViewFormats: internal.surfaceViewFormats ?? !isWebGl2,
    rawAttachment: format === 'rgba8unorm' || format === 'bgra8unorm',
    floatRenderAttachment: device.caps?.rgba16floatRenderable ?? true,
    ...(directOutput ? { directOutput: true } : {}),
  });
  if (!profile.ok) return profile;
  const usage = negotiateSurfaceTextureUsage(context, device);
  if (!usage.ok) return usage;
  const modes = context.supportedAlphaModes;
  const alphaMode =
    modes === undefined
      ? isWebGl2
        ? 'opaque'
        : requestedAlphaMode
      : modes.includes(requestedAlphaMode)
        ? requestedAlphaMode
        : requestedAlphaMode === 'premultiplied' && modes.includes('opaque')
          ? 'opaque'
          : undefined;
  if (alphaMode === undefined)
    return err(
      RhiError.runtimeFailure(
        `the concrete surface supports ${requestedAlphaMode} canvas composition`,
        'the surface does not advertise the requested alpha mode; recreate a usable presentation target or request another mode',
      ),
    );
  const descriptor = {
    device,
    format,
    alphaMode,
    usage: usage.value,
    viewFormats: [...profile.value.viewFormats],
  } satisfies CanvasConfiguration;
  let colorSpaceReport: OutputColorSpaceReport = appliedOutputColorSpace('srgb');
  if (colorSpace === 'display-p3') {
    const wide = context.configure({ ...descriptor, colorSpace: 'display-p3' });
    colorSpaceReport = wide.ok
      ? observeDisplayP3Configuration(context.getConfiguration())
      : outputColorSpaceFallback('configure-rejected', wide.error.code);
  }
  if (colorSpaceReport.effective === 'srgb') {
    const configured = context.configure(descriptor);
    if (!configured.ok) return configured;
  }
  if (isWebGl2 && !hasSurfacePresentationProof(context.presentationProof))
    return rawEndpointFailure(
      'WebGL2 surface storage has descriptor, acquisition, and validation proof',
      'run the concrete presentation probe and retain the last-known-good graph when proof is absent',
      'surface storage raw endpoint proof is incomplete',
    );
  return ok(colorSpaceReport);
}

function hasSurfacePresentationProof(proof: RhiCanvasContext['presentationProof']): boolean {
  return (
    proof?.descriptor === true &&
    proof.acquisition &&
    proof.validation &&
    typeof proof.surfaceIdentity === 'string' &&
    proof.surfaceIdentity.length > 0 &&
    proof.requested !== undefined &&
    proof.validated !== undefined &&
    JSON.stringify(proof.requested) === JSON.stringify(proof.validated)
  );
}

/**
 * Configure the surface for `state` and commit what a successful configure
 * proves: the pipeline's configured flag, the negotiated colour-space report,
 * and the swap-chain format probe.
 */
export function configurePipelineSurface(
  context: RhiCanvasContext,
  device: RhiDevice,
  state: PipelineState,
  outputColorSpace: OutputColorSpaceState | undefined,
  directOutput = false,
): Result<void, RhiError> {
  const configured = configureSurface(
    context,
    device,
    state.format,
    state.colorAttachmentFormat,
    outputColorSpace?.requested,
    outputColorSpace?.alphaMode,
    directOutput,
  );
  if (!configured.ok) return configured;
  state.perPassResources.configured = true;
  if (outputColorSpace !== undefined) outputColorSpace.report = configured.value;
  (globalThis as { __forgeaxSwapChainFormat?: TextureFormat }).__forgeaxSwapChainFormat =
    state.format;
  return ok(undefined);
}

export function selectSwapChainFormat(
  storageBufferCapable: boolean,
  surfaceViewFormats = true,
): SwapChainFormatPair {
  const gpu = (
    globalThis as { navigator?: { gpu?: { getPreferredCanvasFormat?: () => GPUTextureFormat } } }
  ).navigator?.gpu;
  if (storageBufferCapable && typeof gpu?.getPreferredCanvasFormat === 'function') {
    const storage = gpu.getPreferredCanvasFormat();
    const view =
      storage === 'rgba8unorm'
        ? 'rgba8unorm-srgb'
        : storage === 'bgra8unorm'
          ? 'bgra8unorm-srgb'
          : storage;
    return { storage, view: surfaceViewFormats ? view : storage };
  }
  return {
    storage: 'rgba8unorm',
    view: surfaceViewFormats ? 'rgba8unorm-srgb' : 'rgba8unorm',
    ...(storageBufferCapable ? { fallbackReason: 'preferred-canvas-format-missing' as const } : {}),
  };
}
