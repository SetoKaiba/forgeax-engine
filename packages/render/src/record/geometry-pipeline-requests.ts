import {
  deriveVertexLayoutProjectionFromMask,
  type VertexLayoutProjection,
  vertexLayoutHasColor,
} from '@forgeax/engine-geometry';
import { type RenderPipeline, RhiError } from '@forgeax/engine-rhi';
import { type MaterialShaderArtifact, withSupportedLeanInputs } from '@forgeax/engine-shader';
import {
  type MaterialSurfacePassKind,
  ok,
  type PassKind,
  type PrimitiveTopology,
  type Result,
  SINGLE_LAYER_WATER_PASS_OUTPUTS,
} from '@forgeax/engine-types';
import { getOrInit } from '../assembly/bgl-helpers';
import {
  STANDARD_PBR_REQUIRED_SAMPLED_TEXTURES,
  standardTransmissionAdmission,
} from '../assembly/device-feature-admission';
import type { MaterialShaderArtifactRequest } from '../assembly/material/assembly';
import { materialPipelineArtifactRequest } from '../assembly/material/pipeline-helpers';
import {
  MaterialPipelineRequestCache,
  type MaterialPipelineRequestFacts,
} from '../assembly/material/pipeline-request-cache';
import {
  MaterialSampledTextureBudgetExceededError,
  RendererContractFailureError,
  type VertexColorVariantConflictError,
} from '../errors/render';
import { isDepthVelocityEntry } from '../gpu-driven/raster-selection';
import { maskedInEarlyPassVariantSet, materialAlphaMask } from '../material-alpha-mask';
import {
  clippingCapRenderState,
  derivedRenderState,
  reflectedRenderState,
  seededDepthRenderState,
} from '../material-render-state';
import {
  colorlessFormat,
  colorlessFragmentEntry,
  effectiveStandardShadowReception,
  effectiveStandardSurfaceDiscards,
  entryUsesForwardLightingSpecialization,
  materialAbiRasterConstants,
  standardSurfaceDiscardMask,
} from '../material-stage-constants';
import { SPRITE_PREMULTIPLIED_ALPHA_BLEND } from '../materials';
import {
  classifyOitDraw,
  OIT_FRAGMENT_ENTRY,
  OIT_PREMULTIPLIED_FRAGMENT_ENTRY,
  oitAccumulateRenderState,
} from '../oit/eligibility';
import {
  isCanonicalStandardPbrMaterialShader,
  isStandardPbrMaterialShader,
  isStandardPbrSkinMaterialShader,
  SKIN_MATERIAL_SHADER_ID,
  SKIN_UNCOVERED_GBUFFER_ENTRY,
} from '../pbr-pipeline';
import {
  pipelineStripIndexFormat,
  renderStateHash,
  standardStorageVariantSet,
  standardTopologyVariantSet,
  variantSetFromVertexLayoutProjection,
} from '../pipeline-spec';
import {
  POINTS_LINES_MATERIAL_SHADER_ID,
  POINTS_LINES_VERTEX_LAYOUT,
  pointsLinesFragmentEntry,
} from '../points-lines/record';
import type { PointsLinesStyle } from '../points-lines/snapshot';
import { PREDEPTH_FRAGMENT_ENTRY, predepthCoversDraw } from '../predepth-coverage';
import type { FramePresentationPendingReason, RenderRecordPhase } from '../render-contract';
import type { DispatchEntry, MaterialSnapshot } from '../render-system-extract';
import { markPipelinePreparationPending } from '../render-system-presentation';
import type { MaterialFrame } from '../scene/material-dispatch';
import {
  admitsInlineSsr,
  mayPublishInlineReflection,
  withInlineSsrVariant,
} from '../ssr/admission';
import { recordingDrawPose, recordingDrawReflected } from './draw-row-pages';
import type { DrawRows, ValidatedRenderable } from './frame-snapshot';
import { variantSetFromDefines } from './helpers';
import {
  detectNineSliceScaleTooSmall,
  geometryRenderStateForTopology,
  selectGeometryPipeline,
} from './main-pass-material';
import type {
  _InternalRenderPipelineContext,
  MaterialShaderPipelineEntry,
  RecordProfileRunner,
  RenderSystemInternals,
} from './render-context';
import {
  selectForwardFragmentEntry,
  selectStandardForwardScreenEntry,
} from './standard-opaque-entry';
import { materialFogViewOffset, translucentFogComposition } from './view-ubo';

/** Compute-produced vertices keep the source mesh's interleaved ABI. */
export function drawVertexLayout(entry: ValidatedRenderable) {
  const layout = entry.mesh.layoutProjection;
  return entry.source.gpuVertexSource === undefined || layout.streams === undefined
    ? layout
    : deriveVertexLayoutProjectionFromMask(layout.mask).unwrap();
}

type DirectSurfaceLayoutKind =
  | 'surface-direct-pbr'
  | 'surface-direct-cluster-pbr'
  | 'scene-direct-unlit'
  | 'scene-direct-cluster-unlit';

type GeometryRenderState = ReturnType<typeof geometryRenderStateForTopology>;

const DATA_ONLY_SURFACE_PASSES = new Set<MaterialSurfacePassKind>([
  'depth',
  'visibility',
  'coverage',
  'depth-velocity',
  'shadow',
  'velocity',
  'nearest-layer',
]);

/** Device and draw facts have a closed domain. Only authored axes extend these keys. */
const DRAW_CAPABILITY_VARIANTS = Array.from({ length: 3 * 32 }, (_, key) => {
  const base = standardTopologyVariantSet(
    (key & 8) !== 0 ? { kind: 'clustered' } : undefined,
    (key & 4) !== 0,
    (key & 1) !== 0,
    (key & 2) !== 0,
  );
  const withTransmission = (key & 16) !== 0 ? `${base}+TRANSMISSION_AVAILABLE=true` : base;
  const alpha = key >> 5;
  return alpha === 0 ? withTransmission : `${withTransmission}+ALPHA_MASK=${alpha === 2}`;
});

const UNLIT_DRAW_VARIANTS = Array.from({ length: 32 }, (_, key) => {
  const color = (key & 1) !== 0;
  const storage = (key & 2) !== 0;
  const textureCluster = (key & 4) !== 0;
  const direct = (key & 8) !== 0;
  const base = textureCluster
    ? standardTopologyVariantSet({ kind: 'clustered' }, false, color)
    : direct
      ? `STORAGE_BUFFER_AVAILABLE=${storage}+VERTEX_COLOR_AVAILABLE=${color}`
      : standardStorageVariantSet(storage, color);
  return `${base}${direct ? '+GPU_SCENE_DIRECT=true' : ''}+ALPHA_MASK=${(key & 16) !== 0}`;
});

/** The unadorned lookup options are immutable and shared across Pass recordings. */
const DRAW_ARTIFACT_REQUESTS: readonly MaterialShaderArtifactRequest[] = Array.from(
  { length: 32 },
  (_, key) =>
    Object.freeze({
      deformation: (key & 8) !== 0 ? 'skin' : 'rigid',
      address: 'direct',
      surfaceDiscards: standardSurfaceDiscardMask(false, (key & 16) !== 0),
      clustered: (key & 4) !== 0,
      alphaMask: (key & 2) !== 0,
      vertexColorAvailable: (key & 1) !== 0,
    } satisfies MaterialShaderArtifactRequest),
);

/** Select binary coverage for a temporal-family raster request. */
export function variantSetForCoveragePass(
  variantSet: string | undefined,
  coverageOnly: boolean,
): string | undefined {
  if (!coverageOnly) return variantSet;
  // Coverage has its own alpha and hash gates, independent of the color axis.
  if (variantSet?.includes('ALPHA_MASK=true')) {
    variantSet = variantSet.replace('ALPHA_MASK=true', 'ALPHA_MASK=false');
  }
  if (variantSet?.includes('COVERAGE_ONLY=true')) return variantSet;
  // A published definesKey spells every axis (sorted), including the color
  // producer's COVERAGE_ONLY=false; flip it in place to keep the key canonical.
  // Coverage programs keep the general vertex inputs (permutation rules).
  if (variantSet?.includes('COVERAGE_ONLY=false')) {
    return withSupportedLeanInputs(variantSet.replace('COVERAGE_ONLY=false', 'COVERAGE_ONLY=true'));
  }
  return variantSet === undefined || variantSet === ''
    ? 'COVERAGE_ONLY=true'
    : `${variantSet}+COVERAGE_ONLY=true`;
}

export function isHdrGeometryTarget(
  tonemapActive: boolean,
  colorFormatOverride: GPUTextureFormat | undefined,
): boolean {
  // Every float target stores linear radiance, whatever its channel count.
  return colorFormatOverride === undefined ? tonemapActive : colorFormatOverride.endsWith('float');
}

const SAMPLED_TEXTURE_BUDGET_REPORTS = new WeakMap<object, Set<number>>();

function reportSampledTextureBudgetExceeded(
  runtime: Pick<RenderSystemInternals, 'errorRegistry' | 'device'>,
  material: Pick<MaterialSnapshot, 'materialHandle'>,
  conflicts: readonly string[],
): void {
  const materialHandle = material.materialHandle ?? -1;
  const reported = getOrInit(
    SAMPLED_TEXTURE_BUDGET_REPORTS,
    runtime.errorRegistry,
    () => new Set<number>(),
  );
  if (reported.has(materialHandle)) return;
  reported.add(materialHandle);
  runtime.errorRegistry.fire(
    new MaterialSampledTextureBudgetExceededError({
      materialHandle,
      limit: runtime.device.limits.maxSampledTexturesPerShaderStage ?? 0,
      required: STANDARD_PBR_REQUIRED_SAMPLED_TEXTURES,
      conflicts,
    }),
  );
}

/**
 * Resolve the depth contract for a geometry pass without changing the base
 * material state. Temporal scene-data shares the main pass depth attachment:
 * it is read-only and accepts the equal depth produced by the shared raster
 * projection, while motion varyings remain unjittered. It rejects fragments behind the visible
 * surface.
 */
export function geometryRenderStateForPass(
  base: GeometryRenderState,
  passKind: PassKind,
  coverageOnly = false,
  surfacePass?: MaterialSurfacePassKind,
  fragmentEntry?: string,
  opaqueDepthPrimed = false,
): GeometryRenderState {
  if (passKind !== 'temporal' && surfacePass !== 'velocity') {
    if (!opaqueDepthPrimed) return base;
    const compare = base?.depthCompare ?? 'less';
    if (compare !== 'less' && compare !== 'greater') return base;
    return derivedRenderState(base, 'opaque-depth-primed', (state) => ({
      ...state,
      depthCompare: compare === 'less' ? 'less-equal' : 'greater-equal',
    }));
  }
  if (
    passKind === 'temporal' &&
    fragmentEntry === 'fs_temporal_depth' &&
    base?.alphaToCoverageEnabled === true
  )
    return derivedRenderState(base, 'temporal', temporalState);
  if (passKind === 'temporal' && isDepthVelocityEntry(fragmentEntry))
    return derivedRenderState(base, 'temporal-depth-prepass', temporalDepthPrepassState);
  return derivedRenderState(
    base,
    coverageOnly ? 'temporal-coverage' : 'temporal',
    coverageOnly ? temporalCoverageState : temporalState,
  );
}

/**
 * Ask a forward colour draw for its inline-reflection program on a frame that admits
 * SSR. Engine programs qualify by name. A program cooked in a game Pack has a
 * content-addressed id: it is asked too, and the family resolver keeps the request only
 * when that family publishes the sibling (resolveMaterialPipelineVariantSet).
 */
export function selectForwardSsrVariant(
  variant: string | undefined,
  enabled: boolean,
  blended: boolean | undefined,
  oit: boolean,
  passKind: PassKind,
  colorCount: number,
  coverage: boolean,
  shader: string,
): string | undefined {
  return enabled &&
    !blended &&
    !oit &&
    passKind === 'forward' &&
    colorCount > 0 &&
    !coverage &&
    mayPublishInlineReflection(shader)
    ? withInlineSsrVariant(variant)
    : variant;
}

const temporalPassState = (
  base: GeometryRenderState,
  coverageOnly: boolean,
): GeometryRenderState => {
  const { outputs: _o, ...rest } = base ?? {};
  return {
    ...rest,
    colorWriteMask: 15,
    depthWriteEnabled: coverageOnly,
    depthCompare: 'less-equal' as const,
  };
};
const opaqueDepthState = (state: GeometryRenderState): GeometryRenderState => ({
  ...state,
  colorWriteMask: 0,
});
const temporalState = (base: GeometryRenderState) => temporalPassState(base, false);
const temporalCoverageState = (base: GeometryRenderState) => temporalPassState(base, true);
const temporalDepthPrepassState = (base: GeometryRenderState): GeometryRenderState => ({
  ...temporalPassState(base, false),
  depthWriteEnabled: base?.depthWriteEnabled ?? true,
  depthCompare: base?.depthCompare ?? 'less',
});
const spriteState = (state: GeometryRenderState): GeometryRenderState => ({
  ...state,
  depthWriteEnabled: false,
  depthCompare: 'less-equal' as const,
  cullMode: 'none' as const,
  blend: state?.blend ?? SPRITE_PREMULTIPLIED_ALPHA_BLEND,
});
const transparentDepthState = (depthWriteEnabled: boolean) => (state: GeometryRenderState) => ({
  ...state,
  depthWriteEnabled,
  depthCompare: 'less-equal' as const,
});
const transparentDepthWriteState = transparentDepthState(true);
const transparentDepthReadState = transparentDepthState(false);

/**
 * Transparent depth is an authored medium policy. A transparent pass with no
 * explicit depth-write bit remains read-only, which keeps alpha smoke and
 * ordinary blending from becoming an opaque occluder; water or a cutout-like
 * medium can opt in by setting the bit on its own pass state.
 */
export function authoredTransparentDepthWrite(
  transparent: boolean | undefined,
  renderState: MaterialSnapshot['renderState'],
): boolean {
  return (
    (transparent === true || renderState?.blend !== undefined) &&
    renderState?.depthWriteEnabled === true
  );
}

function validateMaterialOutputs(
  outputs: NonNullable<MaterialSnapshot['renderState']>['outputs'],
  colorFormats: readonly GPUTextureFormat[],
): void {
  if (
    outputs !== undefined &&
    (outputs.length !== colorFormats.length ||
      outputs.some((output, index) => output.format !== colorFormats[index]))
  ) {
    throw RhiError.runtimeFailure(
      'material outputs match the graph attachments in location order',
      `bind ${outputs.map((output) => `${output.name}:${output.format}`).join(', ')}; received ${colorFormats.join(', ')}`,
    );
  }
}

/** An empty stock key already selects the fallback receiver when its attachment exists. */
function reflectionReceiverVariant(
  shaderId: string,
  variants: string | undefined,
  available: boolean,
) {
  if (!isCanonicalStandardPbrMaterialShader(shaderId) || (available && variants === ''))
    return variants;
  return `${variants ? `${variants}+` : ''}REFLECTION_FALLBACK_AVAILABLE=${available}`;
}

export function resolveGeometryMaterialVariantSet(
  shaderId: string,
  projection: VertexLayoutProjection,
  variantSet: string | undefined,
  fixedArtifact: boolean,
): Result<string | undefined, VertexColorVariantConflictError> {
  if (shaderId === 'forgeax::sprite' || shaderId === 'forgeax::sprite-lit') return ok(variantSet);
  if (fixedArtifact) return ok(undefined);
  return variantSetFromVertexLayoutProjection(projection, variantSet);
}

/** Only actual PSO dependencies; no encoder, frame plans, Surface storage or lighting buffers. */
export type PipelineRequestRuntime = Pick<
  RenderSystemInternals,
  | 'device'
  | 'shaderRegistry'
  | 'errorRegistry'
  | 'metrics'
  | 'getMaterialArtifact'
  | 'getMaterialShaderArtifact'
  | 'getMaterialShaderPipeline'
  | 'getMaterialShaderPipelineEntry'
  | 'prepareMaterialShaderPipeline'
  | 'prepareMaterialShaderPipelineEntry'
>;

/** The selected pass's shader, else the material's (skinned draws keep a Standard skin program). */
function drawMaterialShaderId(
  entry: ValidatedRenderable,
  passSelected: boolean,
  selectedShaderId: string | undefined,
  material: MaterialSnapshot,
): string | undefined {
  if (passSelected) return selectedShaderId;
  if (entry.source.skinBinding === undefined) return material.materialShaderId;
  return isStandardPbrSkinMaterialShader(material.materialShaderId)
    ? material.materialShaderId
    : SKIN_MATERIAL_SHADER_ID;
}

/** All PipelineState members consumed by the pure geometry request producer. */
export type GeometryPipelineRequestState = Pick<
  _InternalRenderPipelineContext['pipelineState'],
  | 'unlitPipeline'
  | 'unlitPipelineHdr'
  | 'unlitPipelineMsaa'
  | 'unlitPipelineHdrMsaa'
  | 'standardPbrShaderUvSetCount'
  | 'gpuDrivenInstancesBindGroupLayout'
>;

export interface GeometryPipelineRequestContext {
  readonly runtime: PipelineRequestRuntime;
  readonly pipelineState: GeometryPipelineRequestState;
  readonly lightingKind: 'no-local-lights' | 'clustered' | undefined;
  readonly clipping: _InternalRenderPipelineContext['camera']['clipping'];
  readonly visibleSurface: boolean;
  readonly capturedAtmosphere: boolean;
  readonly reflectionFallbackColorFormat: GPUTextureFormat | undefined;
  readonly translucentFog: boolean;
  readonly viewFog?: boolean | undefined;
  readonly vertexHeightFog?: boolean | undefined;
  readonly captureInlineFog?: boolean | undefined;
  readonly viewShadows?: boolean | undefined;
  readonly splitLdrSprite: boolean;
  readonly transparentColorFormat: GPUTextureFormat | undefined;
  readonly warnedNineSliceScaleEntities: Set<number>;
  /** The frame's directional shadow qualifies for the plane-bias Vogel receiver. */
  readonly directionalShadowSimple?: boolean;
  readonly leanLighting?: boolean;
  readonly standardLightingSpecialization?: number;
  readonly forwardInlineSsr?: boolean;
  readonly waterInfoFormat?: 'rgba16float' | 'rgba32float';
}
/** Normal recording projects its own facts into the same narrow producer input. */
export function geometryPipelineRequestContext(
  c: Pick<
    _InternalRenderPipelineContext,
    | 'runtime'
    | 'pipelineState'
    | 'standardLighting'
    | 'camera'
    | 'visibleSurface'
    | 'capturedAtmosphere'
    | 'reflectionFallbackColorFormat'
    | 'translucentFog'
    | 'viewFog'
    | 'vertexHeightFog'
    | 'captureInlineFog'
    | 'viewShadows'
    | 'splitLdrSprite'
    | 'transparentColorFormat'
    | 'frameState'
    | 'directionalShadowSimple'
    | 'leanLighting'
    | 'standardLightingSpecialization'
    | 'waterInfoFormat'
  >,
): GeometryPipelineRequestContext {
  const ssr = c.frameState.ssrSpatialAdmission;
  return {
    runtime: c.runtime,
    pipelineState: c.pipelineState,
    lightingKind: c.standardLighting?.kind,
    clipping: c.camera.clipping,
    visibleSurface: c.visibleSurface !== undefined,
    capturedAtmosphere: c.capturedAtmosphere !== undefined,
    reflectionFallbackColorFormat: c.reflectionFallbackColorFormat,
    translucentFog: c.translucentFog === true,
    viewFog: c.viewFog,
    vertexHeightFog: c.vertexHeightFog,
    captureInlineFog: c.captureInlineFog,
    viewShadows: c.viewShadows,
    splitLdrSprite: c.splitLdrSprite,
    transparentColorFormat: c.transparentColorFormat,
    warnedNineSliceScaleEntities: c.frameState.warnedNineSliceScaleEntities,
    directionalShadowSimple: c.directionalShadowSimple === true,
    leanLighting: c.leanLighting === true,
    ...(c.standardLightingSpecialization === undefined
      ? {}
      : { standardLightingSpecialization: c.standardLightingSpecialization }),
    forwardInlineSsr: admitsInlineSsr(ssr),
    ...(c.waterInfoFormat === undefined ? {} : { waterInfoFormat: c.waterInfoFormat }),
  };
}
export interface GeometryPipelineRequestOptions {
  readonly passKind: PassKind;
  readonly sampleCount: number;
  readonly colorFormats: readonly GPUTextureFormat[];
  readonly coverageOnly: boolean;
  readonly tonemapActive: boolean;
  readonly msaaActive: boolean;
  readonly viewBindGroupDynamicOffset: number;
  readonly transparentDepthWrite: boolean;
  /** Forward opaque over the exact prepass depth (see seededDepthRenderState). */
  readonly seededDepth?: boolean;
  readonly depthPrepass?: boolean;
  readonly opaqueDepthPrimed?: boolean;
  readonly surfacePass?: MaterialSurfacePassKind;
  readonly oit: 'accumulate' | 'residual' | undefined;
}

/** Shared fragment-entry and OIT classification for recording and hidden preparation. */
export function resolveOitDrawEntry(
  passKind: PassKind,
  fragmentEntryPoint: string | undefined,
  selectedFragmentEntry: string | undefined,
  oit: 'accumulate' | 'residual' | undefined,
  materialShaderId: string | undefined,
  skinned: boolean,
  renderState: MaterialSnapshot['renderState'],
): { readonly fragmentEntry: string | undefined; readonly accumulate: boolean } | undefined {
  let fragmentEntry =
    passKind === 'temporal'
      ? isDepthVelocityEntry(fragmentEntryPoint)
        ? fragmentEntryPoint
        : undefined
      : selectStandardForwardScreenEntry(fragmentEntryPoint, selectedFragmentEntry);
  if (oit === undefined) return { fragmentEntry, accumulate: false };
  const eligibility = classifyOitDraw({ materialShaderId, skinned, renderState, fragmentEntry });
  if (eligibility.eligible !== (oit === 'accumulate')) return undefined;
  if (eligibility.eligible)
    fragmentEntry = eligibility.premultiplied
      ? OIT_PREMULTIPLIED_FRAGMENT_ENTRY
      : OIT_FRAGMENT_ENTRY;
  return { fragmentEntry, accumulate: eligibility.eligible };
}

interface DrawRequest {
  entry: ValidatedRenderable;
  topology: PrimitiveTopology;
  material: MaterialSnapshot;
  shaderId: string | undefined;
  selectedRenderState: MaterialSnapshot['renderState'];
  vertexEntry: string | undefined;
  fragmentEntry: string | undefined;
  oitAccumulate: boolean;
  authoredVariantSet: string | undefined;
  layout: VertexLayoutProjection;
  reflected: boolean;
  preparation: boolean;
  sceneDirect: boolean;
  alphaMask: boolean;
  isSkin: boolean;
  hasVertexColor: boolean;
  artifact: MaterialShaderArtifact | undefined;
  coveredByPredepth: boolean;
  probeBlend: boolean;
  isSprite: boolean;
  renderState: GeometryRenderState;
  unseeded: GeometryRenderState;
  viewOffset: number;
  materialEntry: MaterialShaderPipelineEntry | null;
}

type PipelineRequestWorkspace = {
  readonly materialPipelines: MaterialPipelineRequestCache<MaterialShaderPipelineEntry>;
  readonly materialFacts: MaterialPipelineRequestFacts;
};

function resolveForwardLightingSpecialization(
  passKind: GeometryPipelineRequestOptions['passKind'],
  colorless: boolean,
  coverageOnly: boolean,
  standardLightingSpecialization: number | undefined,
): number | undefined {
  return passKind === 'forward' && !colorless && !coverageOnly
    ? standardLightingSpecialization
    : undefined;
}

function entryLightingSpecialization(
  forwardLightingSpecialization: number | undefined,
  fragmentEntry: string | null | undefined,
): number | undefined {
  return entryUsesForwardLightingSpecialization(fragmentEntry)
    ? forwardLightingSpecialization
    : undefined;
}

class GeometryPipelineRequests {
  private readonly colorFormatOverride: GPUTextureFormat | undefined;
  private readonly clusteredLighting: boolean;
  private readonly isHdrTarget: boolean;
  private readonly frameLightingAxes: string | undefined;
  private readonly forwardLightingSpecialization: number | undefined;
  private readonly dataOnlyPass: boolean;
  private readonly materialPipelines: MaterialPipelineRequestCache<MaterialShaderPipelineEntry>;
  private readonly lookupFacts: MaterialPipelineRequestFacts;
  private additionalColorFormats: readonly GPUTextureFormat[] | undefined;
  private readonly colorless: boolean;
  private readonly forwardInlineSsr: boolean;
  private readonly waterSurface: MaterialSurfacePassKind | undefined;
  private readonly waterStateKey: string | undefined;
  private readonly waterOutputs: NonNullable<MaterialSnapshot['renderState']>['outputs'];
  private readonly draw = {} as DrawRequest;
  reported = false;
  readonly pipelineSelection: {
    pipeline: RenderPipeline | null;
    material: MaterialShaderPipelineEntry | null;
    probeBlend: boolean;
    viewOffset: number;
    shader: string | undefined;
    variantSet: string | undefined;
    sceneDirect: boolean;
    skipped: boolean;
  } = {
    pipeline: null,
    material: null,
    probeBlend: false,
    viewOffset: 0,
    shader: undefined,
    variantSet: undefined,
    sceneDirect: false,
    skipped: false,
  };

  constructor(
    private readonly c: GeometryPipelineRequestContext,
    private readonly options: GeometryPipelineRequestOptions,
    private readonly profile?: RecordProfileRunner,
    private readonly profilePhase?: RenderRecordPhase,
    workspace?: PipelineRequestWorkspace,
  ) {
    const { passKind, colorFormats, coverageOnly, tonemapActive, surfacePass, oit } = options;
    this.colorFormatOverride = c.transparentColorFormat as GPUTextureFormat | undefined;
    this.clusteredLighting = c.lightingKind === 'clustered';
    this.isHdrTarget = isHdrGeometryTarget(tonemapActive, this.colorFormatOverride);
    this.frameLightingAxes =
      passKind !== 'deferred' &&
      !coverageOnly &&
      (c.directionalShadowSimple === true || c.leanLighting === true)
        ? `DIRECTIONAL_SHADOW_SIMPLE=${c.directionalShadowSimple === true}+LEAN_LIGHTING=${c.leanLighting === true}`
        : undefined;
    this.dataOnlyPass =
      coverageOnly || (surfacePass !== undefined && DATA_ONLY_SURFACE_PASSES.has(surfacePass));
    this.materialPipelines =
      workspace?.materialPipelines ??
      new MaterialPipelineRequestCache<MaterialShaderPipelineEntry>(Infinity);
    this.lookupFacts = workspace?.materialFacts ?? [];
    this.colorless = passKind === 'forward' && colorFormats.length === 0;
    this.forwardLightingSpecialization = resolveForwardLightingSpecialization(
      passKind,
      this.colorless,
      coverageOnly,
      c.standardLightingSpecialization,
    );
    this.forwardInlineSsr =
      c.forwardInlineSsr === true &&
      oit === undefined &&
      passKind === 'forward' &&
      colorFormats.length > 0 &&
      !coverageOnly;
    this.waterSurface = surfacePass === 'nearest-layer' ? undefined : surfacePass;
    this.waterStateKey = this.waterSurface === undefined ? undefined : `water-${this.waterSurface}`;
    this.waterOutputs =
      this.waterSurface === undefined
        ? undefined
        : SINGLE_LAYER_WATER_PASS_OUTPUTS[this.waterSurface];
  }

  readonly viewOffsetForBlend = (blend: GPUBlendState | undefined, fog?: boolean): number =>
    materialFogViewOffset(
      this.options.viewBindGroupDynamicOffset,
      this.c.vertexHeightFog === true || this.c.captureInlineFog === true,
      this.dataOnlyPass ? false : fog,
      this.c.translucentFog === true && fog !== false
        ? translucentFogComposition(blend)
        : undefined,
    );

  private resolveMaterialVariants(
    shaderId: string,
    renderState: MaterialSnapshot['renderState'],
    variantSet: string | undefined,
    fragmentEntry: string | undefined,
  ) {
    const { passKind, coverageOnly, surfacePass } = this.options;
    const base = variantSetForCoveragePass(variantSet, coverageOnly && surfacePass !== 'velocity');
    const skinnedVisibleSurface =
      this.c.visibleSurface &&
      passKind === 'deferred' &&
      isStandardPbrSkinMaterialShader(shaderId) &&
      (fragmentEntry === undefined ||
        fragmentEntry === 'fs_gbuffer' ||
        fragmentEntry === 'fs_gbuffer_compact');
    const visible =
      !this.c.visibleSurface || skinnedVisibleSurface
        ? base
        : `${base ? `${base}+` : ''}VISIBLE_SURFACE_AVAILABLE=true`;
    const generalVariantSet =
      this.forwardInlineSsr &&
      renderState?.blend === undefined &&
      mayPublishInlineReflection(shaderId)
        ? withInlineSsrVariant(visible)
        : visible;
    return {
      fragmentEntry:
        skinnedVisibleSurface && fragmentEntry !== 'fs_gbuffer_compact'
          ? SKIN_UNCOVERED_GBUFFER_ENTRY
          : fragmentEntry,
      generalVariantSet,
    };
  }

  private resolveAdditionalFormats(
    shaderId: string,
    outputs: NonNullable<MaterialSnapshot['renderState']>['outputs'],
  ): readonly GPUTextureFormat[] | undefined {
    if (
      outputs !== undefined ||
      this.options.oit === 'accumulate' ||
      this.options.passKind === 'deferred' ||
      (isCanonicalStandardPbrMaterialShader(shaderId) &&
        this.c.reflectionFallbackColorFormat !== undefined)
    ) {
      this.additionalColorFormats ??= this.options.colorFormats.slice(1);
      return this.additionalColorFormats;
    }
    return undefined;
  }

  private issueMaterialPipeline(
    factory: PipelineRequestRuntime['getMaterialShaderPipelineEntry'],
    shaderId: string,
    renderState: MaterialSnapshot['renderState'],
    topology: PrimitiveTopology,
    indexFormat: GPUIndexFormat,
    pipelineVariantSet: string | undefined,
    colorFormat: GPUTextureFormat | undefined,
    layout: VertexLayoutProjection,
    vertexEntry: string | undefined,
    fragmentEntry: string | undefined,
    textureMask: number | undefined,
    layoutKind: DirectSurfaceLayoutKind | undefined,
    extraFormats: readonly GPUTextureFormat[] | undefined,
    waterInfoFormat: 'rgba16float' | 'rgba32float' | undefined,
  ): MaterialShaderPipelineEntry | null {
    const { c, options } = this;
    const { runtime } = c;
    const resolvedVariantSetResult = resolveGeometryMaterialVariantSet(
      shaderId,
      layout,
      pipelineVariantSet,
      runtime.getMaterialArtifact?.(shaderId) !== undefined && layoutKind === undefined,
    );
    if (!resolvedVariantSetResult.ok) {
      this.reported = true;
      runtime.errorRegistry.fire(resolvedVariantSetResult.error);
      return null;
    }
    const fallbackVariantSet = reflectionReceiverVariant(
      shaderId,
      resolvedVariantSetResult.value,
      c.reflectionFallbackColorFormat !== undefined,
    );
    const shaderArtifact = runtime.getMaterialShaderArtifact?.(
      shaderId,
      materialPipelineArtifactRequest(fallbackVariantSet, options.passKind, layout, layoutKind),
    );
    const surfaceDiscards = effectiveStandardSurfaceDiscards(
      shaderArtifact,
      standardSurfaceDiscardMask(false, (c.clipping?.planes.length ?? 0) > 0),
    );
    const run = () =>
      factory?.(
        shaderId,
        this.isHdrTarget,
        renderState,
        topology,
        indexFormat,
        fallbackVariantSet,
        options.passKind,
        undefined,
        options.sampleCount,
        colorlessFormat(this.colorless, colorFormat),
        undefined,
        undefined,
        undefined,
        layout,
        undefined,
        layoutKind,
        undefined,
        extraFormats,
        vertexEntry,
        colorlessFragmentEntry(
          this.colorless,
          fallbackVariantSet,
          shaderArtifact?.receipt,
          surfaceDiscards,
          fragmentEntry,
          shaderArtifact?.program,
          renderState?.alphaToCoverageEnabled === true,
        ),
        undefined,
        materialAbiRasterConstants(
          textureMask,
          surfaceDiscards,
          effectiveStandardShadowReception(shaderArtifact, c.viewShadows),
          entryLightingSpecialization(this.forwardLightingSpecialization, fragmentEntry),
        ),
        waterInfoFormat,
      ) ?? null;
    return this.profile === undefined || this.profilePhase === undefined
      ? run()
      : this.profile(this.profilePhase, run);
  }

  readonly resolveMaterialPipeline = (
    shaderId: string,
    renderState: MaterialSnapshot['renderState'],
    topology: PrimitiveTopology,
    indexFormat: 'uint16' | 'uint32',
    variantSet: string | undefined,
    colorFormat: GPUTextureFormat | undefined,
    layout: VertexLayoutProjection,
    vertexEntry?: string,
    fragmentEntry?: string,
    textureMask?: number,
    layoutKind?: DirectSurfaceLayoutKind,
    preparation = false,
    waterInfoFormat?: 'rgba16float' | 'rgba32float',
  ): MaterialShaderPipelineEntry | null => {
    const { c, options } = this;
    const lookupFacts = this.lookupFacts;
    const { runtime } = c;
    const { passKind, colorFormats } = options;
    const resolved = this.resolveMaterialVariants(shaderId, renderState, variantSet, fragmentEntry);
    let pipelineVariantSet =
      this.frameLightingAxes !== undefined &&
      shaderId === 'forgeax::default-standard-pbr' &&
      !(resolved.generalVariantSet ?? '').includes('ALPHA_MASK=true') &&
      !(resolved.generalVariantSet ?? '').includes('VISIBLE_SURFACE_AVAILABLE=true')
        ? resolved.generalVariantSet
          ? `${resolved.generalVariantSet}+${this.frameLightingAxes}`
          : this.frameLightingAxes
        : resolved.generalVariantSet;
    const outputs = renderState?.outputs;
    validateMaterialOutputs(outputs, colorFormats);
    const extraFormats = this.resolveAdditionalFormats(shaderId, outputs);
    const renderStateKey = renderStateHash(renderState);
    const stripIndexFormat = pipelineStripIndexFormat(topology, indexFormat);
    const factory =
      preparation || passKind === 'forward' || passKind === 'deferred'
        ? (runtime.prepareMaterialShaderPipelineEntry ?? runtime.getMaterialShaderPipelineEntry)
        : runtime.getMaterialShaderPipelineEntry;
    for (;;) {
      lookupFacts[0] = shaderId;
      lookupFacts[1] = renderStateKey;
      lookupFacts[2] = topology;
      lookupFacts[3] = stripIndexFormat;
      lookupFacts[4] = pipelineVariantSet;
      lookupFacts[5] = vertexEntry;
      lookupFacts[6] = resolved.fragmentEntry;
      lookupFacts[7] = layout.digest;
      lookupFacts[8] = colorFormat;
      lookupFacts[9] = c.viewShadows;
      lookupFacts[10] = extraFormats;
      lookupFacts[11] = textureMask;
      lookupFacts[12] = layoutKind;
      lookupFacts[13] = waterInfoFormat;
      lookupFacts[14] = factory;
      lookupFacts[15] = entryLightingSpecialization(
        this.forwardLightingSpecialization,
        resolved.fragmentEntry,
      );
      const previous = this.materialPipelines.get(lookupFacts);
      if (previous !== undefined) return previous;
      const issued = this.materialPipelines.captureFacts(lookupFacts);
      const handle = this.issueMaterialPipeline(
        factory,
        shaderId,
        renderState,
        topology,
        indexFormat,
        pipelineVariantSet,
        colorFormat,
        layout,
        vertexEntry,
        resolved.fragmentEntry,
        textureMask,
        layoutKind,
        extraFormats,
        waterInfoFormat,
      );
      if (handle !== null) this.materialPipelines.set(issued, handle);
      if (handle !== null || pipelineVariantSet === resolved.generalVariantSet) return handle;
      this.reported = true;
      pipelineVariantSet = resolved.generalVariantSet;
    }
  };

  /** The actual expanded primitive request shared by preparation and drawing. */
  readonly resolvePointsLinesPipeline = (
    material: MaterialSnapshot,
    style: PointsLinesStyle | undefined,
    layout: VertexLayoutProjection,
    preparation = false,
  ): MaterialShaderPipelineEntry | null =>
    this.resolveMaterialPipeline(
      POINTS_LINES_MATERIAL_SHADER_ID,
      geometryRenderStateForTopology('line-list', { ...material.renderState, cullMode: 'none' }),
      'triangle-list',
      'uint32',
      undefined,
      this.colorFormatOverride,
      layout,
      undefined,
      pointsLinesFragmentEntry(style),
      undefined,
      undefined,
      preparation,
    );

  private resolveUnlitPipeline(unlitHasColor: boolean): MaterialShaderPipelineEntry | null {
    const d = this.draw;
    const storage = this.c.runtime.device.caps.storageBuffer;
    const textureCluster = !storage && this.clusteredLighting;
    let sceneLayout: DirectSurfaceLayoutKind | undefined =
      d.sceneDirect && d.vertexEntry === undefined
        ? textureCluster
          ? 'scene-direct-cluster-unlit'
          : 'scene-direct-unlit'
        : undefined;
    for (;;) {
      const direct = sceneLayout !== undefined;
      const variantKey =
        Number(unlitHasColor) |
        (Number(storage) << 1) |
        (Number(textureCluster) << 2) |
        (Number(direct) << 3) |
        (Number(d.alphaMask) << 4);
      const entry = this.resolveMaterialPipeline(
        d.shaderId ?? 'forgeax::default-unlit',
        d.renderState,
        d.topology,
        d.entry.mesh.indexFormat,
        UNLIT_DRAW_VARIANTS[variantKey],
        this.colorFormatOverride,
        d.layout,
        d.vertexEntry,
        d.fragmentEntry,
        d.material.standardTextureMask,
        sceneLayout,
        d.preparation,
      );
      if (entry !== null || !direct) {
        this.pipelineSelection.sceneDirect = direct;
        return entry;
      }
      this.reported = true;
      sceneLayout = undefined;
    }
  }

  private resolveDrawArtifact(): MaterialShaderArtifact | undefined {
    const d = this.draw;
    if (d.shaderId === undefined) return undefined;
    const key =
      Number(d.hasVertexColor) |
      (Number(d.alphaMask) << 1) |
      (Number(this.clusteredLighting) << 2) |
      (Number(d.isSkin) << 3) |
      (Number((this.c.clipping?.planes.length ?? 0) > 0) << 4);
    const request = DRAW_ARTIFACT_REQUESTS[key] as MaterialShaderArtifactRequest;
    return this.c.runtime.getMaterialShaderArtifact?.(
      d.shaderId,
      d.authoredVariantSet === undefined
        ? request
        : { ...request, variantSet: d.authoredVariantSet },
    );
  }

  private assertDrawForwardFog(): void {
    const d = this.draw;
    const { coverageOnly, surfacePass } = this.options;
    if (
      this.c.vertexHeightFog !== true ||
      coverageOnly ||
      (surfacePass !== undefined && surfacePass !== 'color') ||
      d.renderState?.fog === false
    )
      return;
    let contract =
      d.artifact?.program.forwardFog ??
      d.artifact?.receipt?.forwardFog ??
      d.materialEntry?.program?.forwardFog;
    if (contract === undefined) {
      const registry = this.c.runtime.shaderRegistry;
      const key = d.shaderId ?? 'forgeax::default-unlit';
      const declaration = registry?.materialArtifactDeclaration(key);
      if (declaration?.kind === 'source')
        contract = declaration.forwardFog ?? declaration.receipt?.forwardFog;
      else {
        const registered = registry?.findMaterialArtifact(key);
        if (registered?.ok) contract = registered.value.program.forwardFog;
      }
    }
    if (contract !== 'height-vertex/1')
      throw new RendererContractFailureError(
        'draw',
        `material program ${d.shaderId ?? 'forgeax::default-unlit'} must declare forwardFog: height-vertex/1 and apply vertex fog before blending, or author renderState.fog: false`,
      );
  }

  private drawProbeBlend(): boolean {
    const d = this.draw;
    return (
      !(
        this.options.coverageOnly &&
        this.options.surfacePass !== 'velocity' &&
        isCanonicalStandardPbrMaterialShader(d.shaderId)
      ) &&
      this.c.runtime.device.caps.storageBuffer &&
      (d.artifact?.program.probeBlendRecordRequired ||
        (d.entry.source.probeBlendRecord !== undefined &&
          (isStandardPbrMaterialShader(d.shaderId) ||
            d.material.surfaceModel === 'single-layer-medium' ||
            d.material.surfaceModel === 'single-layer-water')))
    );
  }

  private selectSpriteShader(): boolean {
    const d = this.draw;
    if (d.shaderId !== 'forgeax::sprite' && d.shaderId !== 'forgeax::sprite-lit') return false;
    this.reported = true;
    const slices = d.material.paramSnapshot?.slicesAndMode as readonly number[] | undefined;
    if (slices !== undefined)
      detectNineSliceScaleTooSmall(
        recordingDrawPose(d.entry),
        [slices[0] ?? 0, slices[1] ?? 0, slices[2] ?? 0, slices[3] ?? 0],
        d.entry.renderableIndex,
        this.c.warnedNineSliceScaleEntities,
        this.c.runtime.metrics,
      );
    return true;
  }

  private readonly waterSurfaceState = (state: GeometryRenderState): GeometryRenderState =>
    this.waterOutputs === undefined
      ? state
      : {
          ...state,
          outputs: this.waterOutputs,
          ...(this.waterSurface !== 'forward-color'
            ? {}
            : {
                blend: {
                  color: {
                    operation: 'add',
                    srcFactor: 'src-alpha',
                    dstFactor: 'one-minus-src-alpha',
                  },
                  alpha: { operation: 'add', srcFactor: 'zero', dstFactor: 'one' },
                },
              }),
        };

  private resolveRenderState(): void {
    const d = this.draw;
    const {
      passKind,
      coverageOnly,
      surfacePass,
      opaqueDepthPrimed = false,
      depthPrepass = false,
      seededDepth = false,
      transparentDepthWrite,
    } = this.options;
    let state = geometryRenderStateForPass(
      reflectedRenderState(
        d.isSprite
          ? derivedRenderState(d.selectedRenderState, 'sprite', spriteState)
          : geometryRenderStateForTopology(d.topology, d.selectedRenderState),
        d.reflected,
      ),
      passKind,
      coverageOnly,
      surfacePass,
      d.fragmentEntry,
      // A seeded pass loads depth from earlier opaque writers. Stock coverage tests it
      // through the seeded state below; any other material (Terrain, displaced
      // positions) may already own that depth through the depth-velocity prepass,
      // so it accepts its own equal depth instead of rejecting every fragment.
      opaqueDepthPrimed || (seededDepth && !d.coveredByPredepth),
    );
    if (depthPrepass && passKind !== 'temporal')
      state = derivedRenderState(state, 'opaque-depth', opaqueDepthState);
    if (d.material.surfaceModel === 'single-layer-water' && this.waterStateKey !== undefined)
      state = derivedRenderState(state, this.waterStateKey, this.waterSurfaceState);
    d.unseeded = state;
    if (seededDepth && d.coveredByPredepth)
      state = seededDepthRenderState(
        state,
        isCanonicalStandardPbrMaterialShader(d.shaderId) && d.alphaMask,
      );
    if (
      transparentDepthWrite &&
      passKind === 'forward' &&
      (d.material.transparent === true || d.selectedRenderState?.blend !== undefined)
    )
      state = authoredTransparentDepthWrite(d.material.transparent, d.selectedRenderState)
        ? derivedRenderState(state, 'transparent-depth-write', transparentDepthWriteState)
        : derivedRenderState(state, 'transparent-depth-read', transparentDepthReadState);
    if (isStandardPbrMaterialShader(d.shaderId) && !d.isSkin)
      state = clippingCapRenderState(state, this.c.clipping);
    d.viewOffset = this.viewOffsetForBlend(state?.blend, state?.fog);
    d.renderState = d.oitAccumulate ? oitAccumulateRenderState(state) : state;
  }

  private drawTransmissionAvailable(material: MaterialSnapshot): boolean {
    const admission = standardTransmissionAdmission(
      material,
      this.c.runtime.device.limits.maxSampledTexturesPerShaderStage,
    );
    if (admission?.kind === 'exceeded') {
      this.reported = true;
      reportSampledTextureBudgetExceeded(this.c.runtime, material, admission.conflicts);
    }
    return admission !== undefined && admission.kind !== 'exceeded';
  }

  private styledVariantForDraw(shaderId: string, storage: boolean, capVar: string) {
    const d = this.draw;
    const waterOwner = d.entry.source.waterOwner;
    const standardWater =
      isStandardPbrMaterialShader(shaderId) ||
      d.material.surfaceModel === 'standard' ||
      d.material.waterDeformation !== undefined;
    const waterSystemInputs = d.artifact?.receipt?.systemInputs?.water === 'water-frame/3';
    const waterInfoFormat =
      waterSystemInputs || (waterOwner !== undefined && standardWater)
        ? (waterOwner?.targetFormat ?? this.c.waterInfoFormat)
        : undefined;
    const waterVar =
      waterOwner !== undefined && (standardWater || waterSystemInputs)
        ? `${capVar}+WATER_WAVES_AVAILABLE=true+WATER_INFO_RGBA16=${waterInfoFormat === 'rgba16float'}`
        : capVar;
    const perInstance = d.entry.source.spriteInstances !== undefined;
    const variantSet = d.isSprite
      ? shaderId === 'forgeax::sprite-lit' || (!storage && this.clusteredLighting)
        ? `${waterVar}+PER_INSTANCE_REGION=${perInstance}`
        : perInstance
          ? ''
          : undefined
      : d.authoredVariantSet === undefined
        ? waterVar
        : `${waterVar}+${d.authoredVariantSet}`;
    return { waterInfoFormat, variantSet };
  }

  private resolveStyledPipeline(shaderId: string): string | undefined {
    const d = this.draw;
    const { passKind, seededDepth = false } = this.options;
    const storage = this.c.runtime.device.caps.storageBuffer;
    const capKey =
      Number(d.hasVertexColor) |
      (Number(d.probeBlend) << 1) |
      (Number(storage) << 2) |
      (Number(this.clusteredLighting) << 3) |
      (Number(this.drawTransmissionAvailable(d.material)) << 4) |
      ((isCanonicalStandardPbrMaterialShader(shaderId) ? (d.alphaMask ? 2 : 1) : 0) << 5);
    const { waterInfoFormat, variantSet } = this.styledVariantForDraw(
      shaderId,
      storage,
      DRAW_CAPABILITY_VARIANTS[capKey] as string,
    );
    const forwardFragmentEntry = selectForwardFragmentEntry({
      passKind,
      fragmentEntry: d.fragmentEntry,
      oitAccumulate: d.oitAccumulate,
      viewOffset: d.viewOffset,
      atmosphereCapture: this.c.capturedAtmosphere,
    });
    const drawVariantSet =
      seededDepth && d.coveredByPredepth && d.material.transparent !== true && !d.oitAccumulate
        ? maskedInEarlyPassVariantSet(variantSet, d.unseeded, d.renderState, forwardFragmentEntry)
        : variantSet;
    const layoutKind: DirectSurfaceLayoutKind | undefined =
      d.material.surfaceModel === 'single-layer-medium' &&
      (passKind === 'forward' || passKind === 'temporal')
        ? this.clusteredLighting
          ? 'surface-direct-cluster-pbr'
          : 'surface-direct-pbr'
        : undefined;
    d.materialEntry = this.resolveMaterialPipeline(
      shaderId,
      d.renderState,
      d.topology,
      d.entry.mesh.indexFormat,
      drawVariantSet,
      this.colorFormatOverride,
      d.layout,
      d.vertexEntry,
      forwardFragmentEntry,
      d.material.standardTextureMask,
      layoutKind,
      d.preparation,
      waterInfoFormat,
    );
    return drawVariantSet;
  }

  readonly resolveDrawPipeline = (
    entry: ValidatedRenderable,
    smTopology: PrimitiveTopology,
    submeshMaterial: MaterialSnapshot,
    selectedPass: Omit<DispatchEntry, 'entityIndex' | 'renderableIndex'> | undefined,
    selectedShaderId: string | undefined,
    selectedRenderState: MaterialSnapshot['renderState'],
    vertexEntry: string | undefined,
    fragmentEntry: string | undefined,
    oitAccumulateDraw: boolean,
    authoredVariantSet: string | undefined,
    layout: VertexLayoutProjection,
    reflected: boolean,
    pipelinePreparation = false,
    sceneDirect = false,
    alphaMask = materialAlphaMask(submeshMaterial.paramSnapshot),
  ): boolean => {
    const d = this.draw;
    const sourceLayout = entry.mesh.layoutProjection;
    d.entry = entry;
    d.topology = smTopology;
    d.material = submeshMaterial;
    d.isSkin = entry.source.skinBinding !== undefined;
    d.shaderId = drawMaterialShaderId(
      entry,
      selectedPass !== undefined,
      selectedShaderId,
      submeshMaterial,
    );
    d.selectedRenderState = selectedRenderState;
    d.vertexEntry = vertexEntry;
    d.fragmentEntry = fragmentEntry;
    d.oitAccumulate = oitAccumulateDraw;
    d.authoredVariantSet = authoredVariantSet;
    d.layout = layout;
    d.reflected = reflected;
    d.preparation = pipelinePreparation;
    d.sceneDirect = sceneDirect;
    d.alphaMask = alphaMask;
    d.hasVertexColor = vertexLayoutHasColor(sourceLayout);
    d.artifact = this.resolveDrawArtifact();
    d.coveredByPredepth =
      (this.options.seededDepth === true || fragmentEntry === PREDEPTH_FRAGMENT_ENTRY) &&
      predepthCoversDraw(entry.source, d.artifact, selectedRenderState);
    this.pipelineSelection.skipped =
      fragmentEntry === PREDEPTH_FRAGMENT_ENTRY && !d.coveredByPredepth;
    if (this.pipelineSelection.skipped) return false;
    d.probeBlend = this.drawProbeBlend();
    d.isSprite = this.selectSpriteShader();
    this.resolveRenderState();
    let pipeline: RenderPipeline | null;
    let sceneDirectSelected = false;
    let variantSet: string | undefined;
    if (d.shaderId === undefined || d.shaderId === 'forgeax::default-unlit') {
      d.materialEntry = this.resolveUnlitPipeline(
        layout === sourceLayout ? d.hasVertexColor : vertexLayoutHasColor(layout),
      );
      sceneDirectSelected = this.pipelineSelection.sceneDirect;
      pipeline =
        d.materialEntry?.pipeline ??
        (this.colorFormatOverride === undefined
          ? selectGeometryPipeline(this.c.pipelineState, this.isHdrTarget, this.options.msaaActive)
          : null);
    } else {
      variantSet = this.resolveStyledPipeline(d.shaderId);
      pipeline = d.materialEntry?.pipeline ?? null;
    }
    this.assertDrawForwardFog();
    const sel = this.pipelineSelection;
    sel.pipeline = pipeline;
    sel.material = d.materialEntry;
    sel.probeBlend = d.probeBlend;
    sel.viewOffset = d.viewOffset;
    sel.shader = d.shaderId;
    sel.sceneDirect = sceneDirectSelected;
    sel.variantSet = variantSet;
    return true;
  };
}

/** One exact request producer for normal recording and explicit candidate demand. */
export function createGeometryPipelineRequests(
  c: GeometryPipelineRequestContext,
  options: GeometryPipelineRequestOptions,
  profile?: RecordProfileRunner,
  profilePhase?: RenderRecordPhase,
  workspace?: PipelineRequestWorkspace,
) {
  return new GeometryPipelineRequests(c, options, profile, profilePhase, workspace);
}

export type GeometryPipelinePassMatch = (
  pass: Omit<DispatchEntry, 'entityIndex' | 'renderableIndex'>,
  material: MaterialSnapshot,
) => boolean;
export type GeometryPipelinePreparationContext = GeometryPipelineRequestContext & {
  readonly materialFrame?: MaterialFrame;
  readonly pipelinePreparationEntries?: DrawRows;
  readonly frameState: {
    pipelinePreparationPending?: boolean;
    pipelinePreparationPendingReason?: FramePresentationPendingReason;
  };
};
/** Preparation calls the same producer as a normal draw without draw setup or GPU plans. */
export function prepareGeometryPipelineRequests(
  c: GeometryPipelinePreparationContext,
  options: GeometryPipelineRequestOptions & { readonly fragmentEntryPoint?: string },
  passMatches: GeometryPipelinePassMatch,
  skipDraw?: (entry: ValidatedRenderable, index: number) => boolean,
  requests = createGeometryPipelineRequests(c, options),
): void {
  const { resolveDrawPipeline, resolvePointsLinesPipeline, pipelineSelection } = requests;
  const { passKind, oit, fragmentEntryPoint } = options;
  const { frameState } = c;
  let rowLayout: VertexLayoutProjection | undefined;
  let reflected = false;
  const preparePass = (
    entry: ValidatedRenderable,
    topology: PrimitiveTopology,
    material: MaterialSnapshot,
    selectedPass: Omit<DispatchEntry, 'entityIndex' | 'renderableIndex'>,
    authoredVariantSet: string | undefined,
  ): void => {
    const entryOit = resolveOitDrawEntry(
      passKind,
      fragmentEntryPoint,
      selectedPass.fragmentEntry,
      oit,
      selectedPass.materialShaderId,
      entry.source.skinBinding !== undefined,
      selectedPass.renderState,
    );
    if (entryOit === undefined) return;
    const { fragmentEntry, accumulate } = entryOit;
    if (entry.source.pointsLines !== undefined) {
      if (
        resolvePointsLinesPipeline(
          material,
          entry.source.pointsLines.style,
          POINTS_LINES_VERTEX_LAYOUT,
          true,
        ) === null
      )
        markPipelinePreparationPending(frameState, {
          code: 'material-pipeline-preparation',
          entity: entry.source.entityKey,
          pass: passKind,
          shader: POINTS_LINES_MATERIAL_SHADER_ID,
        });
      return;
    }
    if (rowLayout === undefined) {
      rowLayout = drawVertexLayout(entry);
      reflected = recordingDrawReflected(entry);
    }
    const resolved = resolveDrawPipeline(
      entry,
      topology,
      material,
      selectedPass,
      selectedPass.materialShaderId,
      selectedPass.renderState,
      passKind === 'temporal' ? undefined : selectedPass.vertexEntry,
      fragmentEntry,
      accumulate,
      authoredVariantSet,
      rowLayout,
      reflected,
      true,
    );
    if (!resolved && pipelineSelection.skipped) return;
    if (!resolved || pipelineSelection.material === null)
      markPipelinePreparationPending(frameState, {
        code: 'material-pipeline-preparation',
        entity: entry.source.entityKey,
        pass: passKind,
        ...(selectedPass.materialShaderId === undefined
          ? {}
          : { shader: selectedPass.materialShaderId.slice(0, 256) }),
      });
  };
  for (const entry of c.pipelinePreparationEntries ?? []) {
    rowLayout = undefined;
    const passes = entry.source.pipelinePreparation ?? [];
    const authoredVariantSet = variantSetFromDefines(passes.at(-1)?.defines);
    let nextSubmeshIndex = 0;
    for (const sm of entry.mesh.submeshes) {
      const submeshIndex = nextSubmeshIndex++;
      if (skipDraw?.(entry, submeshIndex)) continue;
      const material = c.materialFrame?.get(
        entry.source.materials[sm.materialSlot] ?? entry.source.material,
      )?.snapshot;
      if (material === undefined) throw new Error('Pipeline preparation has no accepted material');
      for (const preparedPass of passes) {
        if (
          preparedPass.materialHandle !== (material.materialHandle ?? 0) ||
          !passMatches(preparedPass, material)
        )
          continue;
        preparePass(entry, sm.topology, material, preparedPass, authoredVariantSet);
      }
    }
  }
}
