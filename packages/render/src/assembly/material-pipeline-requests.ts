import type { AssetRegistry } from '@forgeax/engine-assets-runtime';
import type { VertexLayoutProjection } from '@forgeax/engine-geometry';
import type {
  BindGroupLayout,
  PipelineLayout,
  RenderPipeline,
  RhiDevice,
} from '@forgeax/engine-rhi';
import {
  findMaterialShaderEntry,
  type MaterialShaderArtifact,
  type MaterialShaderEntry,
  type MaterialShaderManifestEntry,
  type MaterialShaderManifestVariant,
  materialShaderPreparedSourceRows,
  materialShaderSourceEquals,
  type PipelineGroup2Contract,
  type RegisteredMaterialShaderEntry,
  type ShaderCatalog,
  type ShaderRegistry,
  STANDARD_ORM_REUSE_BIT,
  STANDARD_ORM_REUSE_OVERRIDE,
  STANDARD_SURFACE_DISCARDS_OVERRIDE,
  STANDARD_TEXTURE_MASK_OVERRIDE,
} from '@forgeax/engine-shader';
import type {
  MaterialRenderState,
  PassKind,
  PrimitiveTopology,
  ShaderEntryPointReads,
  VertexAttributeMap,
} from '@forgeax/engine-types';
import { isPostProcessBinding } from '@forgeax/engine-types';
import {
  CLUSTER_LIGHT_VIEW_SLOT,
  CLUSTER_PARAMS_VIEW_SLOT,
  hasStandardViewReads,
  POINTS_LINES_VIEW_SLOT,
  projectViewLayout,
  viewEntryReads,
} from '../environment/bindings';
import type { RenderFeatureShaderModuleMode } from '../features/types';
import { projectRasterWindowLayout } from '../gpu-driven/raster-window-layout';
import { materialProgramInputs, requireStandardGBufferReceipt } from '../material-program-inputs';
import {
  applySurfaceDiscardAxis,
  COLORLESS_COVERAGE_FRAGMENT_ENTRY,
  materialProgramRasterConstants,
  projectFragmentEntrySpecializationConstants,
  projectStandardCoverageConstants,
  variantSetForSurfaceDiscards,
} from '../material-stage-constants';
import {
  buildOpaqueStandardPipelineLayout,
  canProjectOpaqueStandardMaterial,
  createHdrpBindGroupLayoutDescriptor,
  gpuDrivenPrimitiveLayoutEntries,
  isCanonicalStandardPbrMaterialShader,
  isStandardGBufferEntry,
  SHADOW_CASTER_SHADER_ID,
  SKIN_MATERIAL_SHADER_ID,
  skinMeshArrayLayoutDescriptor,
} from '../pbr-pipeline';
import { pbrShaderFloat16Active } from '../pbr-shader-f16';
import { isForwardShadowColorEntry } from '../pipeline/forward-shadow-admission';
import { pipelineVertexEntry } from '../pipeline-builder';
import { cacheKeyOf, type PipelineSpec } from '../pipeline-spec';
import { POINTS_LINES_MATERIAL_SHADER_ID } from '../points-lines/record';
import type {
  MaterialShaderPipelineBuilder,
  MaterialShaderPipelineEntry,
  PipelinePreparationCompletion,
  PipelineState,
  RenderSystemInternals,
} from '../record/render-context';
import { materialProgramSource } from '../record/standard-opaque-entry';
import {
  primitiveReflectionReads,
  projectPrimitiveReflectionLayout,
} from '../reflection/primitive-bindings';
import type { RasterPassRequestInspection } from '../render-contract';
import { shaderBindingVisibility } from '../shader-binding-visibility';
import { cachedQuadPipelineLayout, getOrInit, type QuadPipelineLayoutCache } from './bgl-helpers';
import type { createMaterialLayoutCache } from './material/layout-cache';
import { preparedPipelineViews } from './material/layout-cache';
import {
  findStandardPbrEntry,
  isSharedLayoutMaterialShader,
  materialPipelineArtifactRequest,
  materialPipelineKeyVertexEntry,
  resolveMaterialPipelineBindGroups,
  resolveMaterialPipelineShaderId,
} from './material/pipeline-helpers';
import {
  MaterialPipelineRequestCache,
  materialPipelineRequestFacts,
  type PendingMaterialPipelineRequest,
  requestMaterialPipeline,
} from './material/pipeline-request-cache';
import type { PreparedRenderPipelineOwner } from './material/prepared-pipeline-owner';
import { declaredOrVertexOnlyFragmentEntry } from './material-fragment-entry';
import {
  allowsUnlitPreparedFallback,
  type LayoutKind,
  manifestVariantShaderEntry,
  materialPipelineAttachments,
  materialPipelineCacheKey,
  materialPipelineGeometry,
  materialPipelineShaderSpec,
  prepareLowLimitMaterialShaderEntry,
  requiresPreparedMaterialShader,
  resolveMaterialPipelineVariantSet,
  resolveMaterialShaderBackendArtifactKey,
  resolveMaterialShaderVertexInputContract,
  type ShaderDeviceAdapterInternal,
  selectPipelineLayoutForVariant,
} from './material-shader-policy';
import type { RendererPipelineCacheState } from './recovery/renderer-recover';
import type { MaterialPipelineSource, WebGPURendererInternals } from './webgpu-renderer-contract';
import {
  isPreparedMaterialVertexLayout,
  materialPipelineVertexAttributes,
  particleMaterialInputVertexBuffers,
  resolveWebGPUVertexBufferLayouts,
} from './webgpu-vertex-layouts';

export interface MaterialLayoutProjections {
  readonly opaqueStandard?: boolean;
  readonly material: ReadonlySet<number> | undefined;
  readonly view: ReturnType<typeof viewEntryReads>;
  readonly probeBlend?: boolean;
  readonly primitiveReflection?: number;
  readonly rasterWindow?: ReadonlyMap<number, number> | undefined;
}

// ShaderRegistry publishes deep-frozen reflection arrays. Keep derived reads
// with that publication, shared across its attachment and vertex-layout PSOs.
const reflectedMaterialLayouts = new WeakMap<
  readonly ShaderEntryPointReads[],
  Map<string, MaterialLayoutProjections>
>();

/** A missing stage declaration cannot establish that a draw is independent of group 1. */
export function shadowStagesIgnoreMaterial(
  entries: readonly ShaderEntryPointReads[] | undefined,
  vertex: string,
  fragment: string | null,
): boolean {
  const vs = findMaterialShaderEntry(entries, vertex, 'vertex');
  if (vs === undefined || vs.bindings.some((read) => read.group === 1)) return false;
  if (fragment === null) return true;
  const fs = findMaterialShaderEntry(entries, fragment, 'fragment');
  return fs !== undefined && !fs.bindings.some((read) => read.group === 1);
}

export function materialLayoutProjections(
  entryPoints: readonly ShaderEntryPointReads[] | undefined,
  vertex: string | undefined,
  fragment: string | null | undefined,
  projectSurface: boolean,
): MaterialLayoutProjections {
  if (entryPoints === undefined) return unreflectedMaterialLayout;
  const layouts = getOrInit(reflectedMaterialLayouts, entryPoints, () => new Map());
  // Entry points are WGSL identifiers. Distinguish omitted and vertex-only fragments.
  const key = `${vertex ?? 'vs_main'}:${fragment === null ? '-' : (fragment ?? '')}:${projectSurface ? 1 : 0}`;
  const existing = layouts.get(key);
  if (existing !== undefined) return existing;
  const projected = reflectMaterialLayout(entryPoints, vertex, fragment, projectSurface);
  layouts.set(key, projected);
  return projected;
}

const unreflectedMaterialLayout: MaterialLayoutProjections = {
  material: undefined,
  view: undefined,
};

function selectMaterialEntryBindings(
  entries: readonly ShaderEntryPointReads[] | undefined,
  vertex: string | undefined,
  fragment: string | null | undefined,
): ReadonlySet<number> | undefined {
  const vs = findMaterialShaderEntry(entries, vertex ?? 'vs_main', 'vertex');
  const fs = findMaterialShaderEntry(entries, fragment, 'fragment');
  if (vs === undefined || (fragment !== null && fs === undefined)) return undefined;
  const reads = new Set<number>();
  for (const binding of vs.bindings) if (binding.group === 1) reads.add(binding.binding);
  for (const binding of fs?.bindings ?? []) if (binding.group === 1) reads.add(binding.binding);
  return reads;
}

function reflectMaterialLayout(
  entryPoints: readonly ShaderEntryPointReads[],
  vertex: string | undefined,
  fragment: string | null | undefined,
  projectSurface: boolean,
): MaterialLayoutProjections {
  const material = projectSurface
    ? selectMaterialEntryBindings(entryPoints, vertex, fragment)
    : undefined;
  return {
    opaqueStandard:
      (fragment === null && material !== undefined) ||
      canProjectOpaqueStandardMaterial(entryPoints, vertex, fragment),
    material,
    view: viewEntryReads(entryPoints, vertex, fragment),
    rasterWindow:
      fragment != null &&
      (fragment === 'fs_main' ||
        isStockForwardSurfaceEntry(fragment) ||
        isStandardGBufferEntry(fragment)) &&
      vertex?.startsWith('vs_scene_index')
        ? shaderBindingVisibility(entryPoints, 3, { vertex, fragment })
        : undefined,
    primitiveReflection: primitiveReflectionReads(entryPoints, fragment),
    probeBlend:
      entryPoints.some(
        (entry) =>
          entry.stage === 'fragment' &&
          entry.name === fragment &&
          entry.bindings.some(({ group, binding }) => group === 3 && binding === 1),
      ) === true,
  };
}

function isStockForwardSurfaceEntry(fragment: string | null | undefined): boolean {
  return (
    fragment === 'fs_opaque' ||
    fragment === 'fs_forward_screen' ||
    isForwardShadowColorEntry(fragment)
  );
}

const pointsLinesViewReads = new Map([
  [0, 3],
  [POINTS_LINES_VIEW_SLOT, 1],
]);

function hasProjectedViewResources(view: MaterialLayoutProjections['view']): boolean {
  return (
    view?.has(POINTS_LINES_VIEW_SLOT) === true ||
    view?.has(CLUSTER_LIGHT_VIEW_SLOT) === true ||
    view?.has(CLUSTER_PARAMS_VIEW_SLOT) === true ||
    hasStandardViewReads(view)
  );
}

function projectsProbeBlend(
  projections: MaterialLayoutProjections | undefined,
  variantSet: string | undefined,
): boolean {
  return (
    projections?.probeBlend === true || variantSet?.includes('PROBE_BLEND_AVAILABLE=true') === true
  );
}

function selectedPrimitiveReflection(
  device: RhiDevice,
  layoutKind: LayoutKind,
  contract: PipelineGroup2Contract,
  base: BindGroupLayout,
  reads: number,
) {
  if (reads === 0) return undefined;
  const { storageBuffer } = device.caps;
  const entries = layoutKind.startsWith('gpu-driven-')
    ? gpuDrivenPrimitiveLayoutEntries(layoutKind.endsWith('skin'))
    : (contract === 'skin' || contract === 'skin-cluster'
        ? skinMeshArrayLayoutDescriptor({ storageBuffer })
        : createHdrpBindGroupLayoutDescriptor(storageBuffer)
      ).entries;
  return projectPrimitiveReflectionLayout(device, base, entries, reads);
}

const materialLayoutByGroup = {
  mesh: 'pbr',
  skin: 'pbr-skin',
  cluster: 'hdrp-pbr',
  'skin-cluster': 'hdrp-skin',
} as const satisfies Record<PipelineGroup2Contract, LayoutKind>;

const RASTER_MATERIAL_BINDINGS = new Set<string>([
  'render-material',
  'render-material-with-scene-depth',
  'render-material-and-scene-depth',
  'render-lit-material-and-scene-depth',
]);
const PREPARED_MATERIAL_BINDINGS = new Set<string>([
  ...RASTER_MATERIAL_BINDINGS,
  'render-standard-material-and-scene-depth',
]);
const IMMEDIATE_ENGINE_SHADERS = new Set([
  'forgeax::default-unlit',
  'forgeax::default-shadow-caster',
  'forgeax::sprite',
  'forgeax::sprite-lit',
]);
const SINGLE_LAYER_SURFACE_MODELS = new Set(['single-layer-medium', 'single-layer-water']);
const SINGLE_LAYER_SHADER_IDS = new Set([
  'forgeax::single-layer-medium',
  'forgeax::single-layer-water',
]);
const isSkinLayoutKind = (
  kind: LayoutKind,
): kind is 'pbr-skin' | 'gpu-driven-skin' | 'gpu-driven-cluster-skin' =>
  kind === 'pbr-skin' || kind === 'gpu-driven-skin' || kind === 'gpu-driven-cluster-skin';

type MaterialLayouts = ReturnType<typeof createMaterialLayoutCache>;
type MaterialBindings = ReturnType<MaterialLayouts['getMaterialShaderBindingContract']>['bindings'];

function viewContractLayout(
  layouts: MaterialLayouts,
  bindings: MaterialBindings,
  shader: string | undefined,
) {
  switch (bindings) {
    case 'group-0':
      return layouts.getOrBuildGroup0MaterialLayout()?.pipelineLayout;
    case 'group-0-resource':
      return shader === undefined
        ? undefined
        : layouts.getOrBuildGroup0ResourceLayout(shader)?.pipelineLayout;
    case 'view-only':
      return layouts.getOrBuildViewOnlyMaterialPipelineLayout();
    case 'view-and-scene-depth':
      return layouts.getOrBuildViewAndSceneDepthMaterialPipelineLayout();
    default:
      return undefined;
  }
}

function usesPreparedMaterialLayout(bindings: MaterialBindings, vertexLayout: string | undefined) {
  return (
    isPostProcessBinding(bindings) ||
    (isPreparedMaterialVertexLayout(vertexLayout) && PREPARED_MATERIAL_BINDINGS.has(bindings))
  );
}

function materialContractLayouts(
  materialLayouts: MaterialLayouts,
  materialShaderId: string | undefined,
  layoutKind: LayoutKind,
  group2Contract: PipelineGroup2Contract,
  vertexLayout: string | undefined,
  waterInfoFormat: 'rgba16float' | 'rgba32float' | undefined,
  view: MaterialLayoutProjections['view'],
) {
  const gpuClustered =
    (layoutKind === 'gpu-driven-pbr' || layoutKind === 'gpu-driven-skin') &&
    (group2Contract === 'cluster' || group2Contract === 'skin-cluster');
  // Built-in layouts are assembled at boot; authored layouts must not bypass
  // the HDRP group(2) selector or bind the URP mesh BGL to a cluster PSO.
  const perShaderLayout =
    materialShaderId !== undefined &&
    (gpuClustered || !isSharedLayoutMaterialShader(materialShaderId))
      ? materialLayouts.getOrBuildPerShaderMaterialLayout(
          materialShaderId,
          undefined,
          layoutKind,
          gpuClustered,
        )
      : null;
  // Authored shaders retain their own material schema and selected mesh
  // layout, including skin. Built-in IDs keep their boot-time layout.
  const bindingContract =
    materialShaderId === undefined
      ? 'render-material'
      : materialLayouts.getMaterialShaderBindingContract(materialShaderId).bindings;
  const viewLayout = viewContractLayout(materialLayouts, bindingContract, materialShaderId);
  const preparedMaterialLayout =
    materialShaderId !== undefined && usesPreparedMaterialLayout(bindingContract, vertexLayout)
      ? materialLayouts.getOrBuildPreparedMaterialPipelineLayout(
          materialShaderId,
          group2Contract === 'cluster',
          waterInfoFormat,
          view,
        )
      : undefined;
  return { bindingContract, perShaderLayout, viewLayout, preparedMaterialLayout };
}

export function runBuildPipelineContext(
  getShader: () => ShaderRegistry,
  currentPipelineState: () => PipelineState | null,
  waterWavesPipelineLayout: (
    state: PipelineState | null,
    layoutKind: LayoutKind,
    probeBlend: boolean,
    waterInfoFormat: 'rgba16float' | 'rgba32float' | undefined,
    materialBgl: BindGroupLayout | undefined,
    shaderIdentity: string,
    entryPoints?: readonly ShaderEntryPointReads[] | undefined,
    reads?: MaterialLayoutProjections['view'],
  ) => {
    readonly pipelineLayout: PipelineLayout;
    readonly group2Layout: BindGroupLayout;
    readonly view: BindGroupLayout;
  } | null,
  currentMaterialShaderUvSetCounts: () => Map<string, number>,
  currentBuildDevice: () => RhiDevice,
  internals: WebGPURendererInternals,
  getShaderModuleAdapter: (mode?: 'validated' | 'immediate') => ShaderDeviceAdapterInternal,
  materialLayouts: MaterialLayouts,
  variantSet?: string,
  materialShaderId?: string,
  group2Contract: PipelineGroup2Contract = 'mesh',
  meshAttributes?: VertexAttributeMap,
  vertexLayout?: string,
  vertexLayoutProjection?: VertexLayoutProjection,
  shaderModuleMode?: RenderFeatureShaderModuleMode,
  layoutKindOverride?: LayoutKind,
  particleInputLanes?: number,
  waterInfoFormat?: 'rgba16float' | 'rgba32float',
  programIdentity?: string,
  entryPoints?: readonly ShaderEntryPointReads[],
  waterSystemInputs = false,
  preparedStorageBindings = false,
  projectOpaqueLayout = false,
  projections?: MaterialLayoutProjections,
  selectPositionOnly?: (
    vertexBuffers: readonly GPUVertexBufferLayout[],
  ) => MaterialLayoutProjections | undefined,
) {
  const layoutKind = layoutKindOverride ?? materialLayoutByGroup[group2Contract] ?? 'pbr';
  const { bindingContract, perShaderLayout, viewLayout, preparedMaterialLayout } =
    materialContractLayouts(
      materialLayouts,
      materialShaderId,
      layoutKind,
      group2Contract,
      vertexLayout,
      waterInfoFormat,
      projections?.view,
    );
  const materialShaderEntry =
    materialShaderId === undefined ? undefined : getShader().findMaterialArtifact(materialShaderId);
  const currentState = currentPipelineState();
  const waterLayoutRequired = waterSystemInputs && bindingContract !== 'post-process';
  const waterWavesLayout = waterLayoutRequired
    ? waterWavesPipelineLayout(
        currentState,
        layoutKind,
        variantSet?.includes('PROBE_BLEND_AVAILABLE=true') === true,
        waterInfoFormat,
        perShaderLayout?.materialBgl,
        programIdentity ?? materialShaderId ?? '',
        entryPoints,
        projections?.view,
      )
    : undefined;
  if (waterWavesLayout === null) return null;
  const storageLayout =
    preparedStorageBindings && materialShaderId !== undefined
      ? materialLayouts.getOrBuildPreparedStoragePipelineLayout(materialShaderId, variantSet)
      : null;
  if (preparedStorageBindings && storageLayout === null) return null;
  const explicitLayout =
    storageLayout?.pipelineLayout ??
    viewLayout ??
    waterWavesLayout?.pipelineLayout ??
    preparedMaterialLayout;
  const fullPipelineLayout =
    explicitLayout ??
    perShaderLayout?.pipelineLayout ??
    selectPipelineLayoutForVariant(currentState, variantSet, layoutKind);
  if (fullPipelineLayout === null) return null;
  const stockStandard = isCanonicalStandardPbrMaterialShader(materialShaderId);
  const makeSelectedLayout = (
    view: BindGroupLayout,
    bindGroups: NonNullable<ReturnType<typeof resolveMaterialPipelineBindGroups>>,
    material: BindGroupLayout,
  ) => {
    if (!projectOpaqueLayout || !stockStandard) {
      return {
        layout: viewOnlyProjection(
          currentBuildDevice(),
          fullPipelineLayout,
          view,
          material,
          bindGroups,
        ),
        index: 0,
        material,
      };
    }
    return buildOpaqueStandardPipelineLayout(
      currentBuildDevice(),
      fullPipelineLayout,
      view,
      material,
      bindGroups.meshLayout,
      bindGroups.instancesLayout,
      projections?.material,
    );
  };
  const shouldProjectMaterial = (
    viewReads: MaterialLayoutProjections['view'],
    windowReads: MaterialLayoutProjections['rasterWindow'],
    primitiveReads: number,
  ) => {
    const projectedReads =
      primitiveReads !== 0 || windowReads !== undefined || hasProjectedViewResources(viewReads);
    return (
      (projectOpaqueLayout || viewReads !== undefined || windowReads !== undefined) &&
      (projectedReads || stockStandard) &&
      explicitLayout == null &&
      (perShaderLayout === null || projectedReads)
    );
  };
  const projectMaterial = () => {
    const primitiveReads = projections?.primitiveReflection ?? 0;
    const viewReads =
      projections?.view ??
      (materialShaderId === POINTS_LINES_MATERIAL_SHADER_ID ? pointsLinesViewReads : undefined);
    const windowReads = projections?.rasterWindow;
    if (currentState === null || !shouldProjectMaterial(viewReads, windowReads, primitiveReads))
      return undefined;
    const probe = projectsProbeBlend(projections, variantSet);
    const bindGroups = resolveMaterialPipelineBindGroups(layoutKind, currentState, probe);
    if (bindGroups === null) return undefined;
    const view =
      viewReads === undefined
        ? currentState.viewBindGroupLayout
        : projectViewLayout(currentBuildDevice(), currentState.viewBindGroupLayout, viewReads);
    const primitive = selectedPrimitiveReflection(
      currentBuildDevice(),
      layoutKind,
      group2Contract,
      bindGroups.meshLayout,
      primitiveReads,
    );
    const meshLayout = primitive?.layout ?? bindGroups.meshLayout;
    const window = projectRasterWindowLayout(
      currentBuildDevice(),
      bindGroups.instancesLayout,
      windowReads,
    );
    const instancesLayout = window?.layout ?? bindGroups.instancesLayout;
    const material = perShaderLayout?.materialBgl ?? currentState.materialBindGroupLayout;
    if (
      !(projectOpaqueLayout && stockStandard) &&
      view === currentState.viewBindGroupLayout &&
      primitive === undefined &&
      window === undefined
    )
      return undefined;
    const selected = makeSelectedLayout(
      view,
      { ...bindGroups, meshLayout, instancesLayout },
      material,
    );
    return selected === undefined ? undefined : { ...selected, view, primitive, window };
  };
  const resolveMaterialVertexBuffers = () => {
    const vertexInputContract = materialShaderEntry?.ok
      ? resolveMaterialShaderVertexInputContract(materialShaderEntry.value.program)
      : 'render-material';

    const currentMaterialUvSetCounts = currentMaterialShaderUvSetCounts();
    const resolvedUvSetCount =
      materialShaderId === undefined
        ? undefined
        : (currentMaterialUvSetCounts.get(materialShaderId) ??
          (materialShaderEntry?.ok ? materialShaderEntry.value.program.uvSetCount : undefined));
    return resolveWebGPUVertexBufferLayouts({
      vertexInputContract,
      vertexLayout,
      vertexLayoutProjection,
      resolvedUvSetCount,
      layoutKind,
      meshAttributes,
      particleInputLanes,
    });
  };
  const vertexBuffers = resolveMaterialVertexBuffers();
  const positionOnly = selectPositionOnly?.(vertexBuffers);
  if (positionOnly !== undefined) {
    projections = positionOnly;
    projectOpaqueLayout = positionOnly.opaqueStandard === true;
  }
  const opaquePipelineLayout = projectMaterial();
  const canCompileEngineMaterialImmediately = () =>
    internals.pack.createShaderModuleImmediate !== undefined &&
    (stockStandard ||
      (currentBuildDevice().caps.backendKind === 'webgpu' &&
        materialShaderId !== undefined &&
        IMMEDIATE_ENGINE_SHADERS.has(materialShaderId)));
  const createMaterialPipelineContext = () => ({
    device: currentBuildDevice(),
    shaderModuleFactory:
      shaderModuleMode === 'immediate' || canCompileEngineMaterialImmediately()
        ? getShaderModuleAdapter('immediate')
        : getShaderModuleAdapter(),
    pipelineLayout: opaquePipelineLayout?.layout ?? fullPipelineLayout,
    standardMaterialLayoutIndex: opaquePipelineLayout?.index ?? 0,
    reflectedPositionOnly: positionOnly !== undefined,
    rasterMaterialLayout:
      currentState !== null &&
      materialShaderId !== undefined &&
      materialShaderEntry?.ok &&
      RASTER_MATERIAL_BINDINGS.has(bindingContract) &&
      explicitLayout == null &&
      !waterSystemInputs &&
      materialShaderEntry.value.receipt?.systemInputs?.water === undefined &&
      !SINGLE_LAYER_SURFACE_MODELS.has(materialShaderEntry.value.receipt?.surface?.model ?? '') &&
      !SINGLE_LAYER_SHADER_IDS.has(materialShaderId)
        ? {
            shader: materialShaderId,
            schema: materialShaderEntry.value.paramSchema,
            layout:
              opaquePipelineLayout?.material ??
              perShaderLayout?.materialBgl ??
              currentState.materialBindGroupLayout,
            index: opaquePipelineLayout?.index ?? 0,
            perShaderLayout: perShaderLayout?.materialBgl,
            lit: bindingContract === 'render-lit-material-and-scene-depth',
          }
        : undefined,
    shadowPassMaterialLayout:
      materialShaderId === SHADOW_CASTER_SHADER_ID &&
      (layoutKind === 'pbr' || layoutKind === 'pbr-skin') &&
      currentState !== null &&
      perShaderLayout === null &&
      explicitLayout == null &&
      (opaquePipelineLayout?.index ?? 0) === 0
        ? currentState.materialBindGroupLayout
        : undefined,
    primitiveReflectionLayout: opaquePipelineLayout?.primitive,
    rasterWindowLayout: opaquePipelineLayout?.window,
    standardViewLayout:
      opaquePipelineLayout?.view ??
      waterWavesLayout?.view ??
      preparedPipelineViews.get(fullPipelineLayout),
    ...(waterWavesLayout === undefined ? {} : { waterGroup2Layout: waterWavesLayout.group2Layout }),
    vertexBuffers,
    ...(isSkinLayoutKind(layoutKind) ? { layoutKind } : {}),
  });
  return createMaterialPipelineContext();
}

const viewOnlyProjections: QuadPipelineLayoutCache = new WeakMap();

function viewOnlyProjection(
  device: Pick<RhiDevice, 'createPipelineLayout'>,
  full: PipelineLayout,
  view: BindGroupLayout,
  material: BindGroupLayout,
  groups: NonNullable<ReturnType<typeof resolveMaterialPipelineBindGroups>>,
): PipelineLayout {
  return cachedQuadPipelineLayout(
    viewOnlyProjections,
    full,
    view,
    groups.meshLayout,
    groups.instancesLayout,
    () =>
      device
        .createPipelineLayout({
          label: 'standard-projected-view-pipeline-layout',
          bindGroupLayouts: [view, material, groups.meshLayout, groups.instancesLayout],
        })
        .unwrap(),
  ) as PipelineLayout;
}

function selectedMaterialPipelineVariant(
  shaderId: string,
  shader: ShaderRegistry,
  variantSet: string | undefined,
  hasVertexLayout: boolean,
  requestedVariant: RequestedMaterialVariant,
): string | undefined {
  const manifest = shader.materialShaderManifestEntry(shaderId);
  return resolveMaterialPipelineVariantSet(
    requestedVariant(variantSet, shaderId, manifest),
    manifest,
    shaderId,
    hasVertexLayout,
  );
}

function resolveMaterialPipelineStages(
  standardCoverage: boolean,
  stockStandard: boolean,
  shadowCaster: boolean,
  materialShaderEntry: ReturnType<ShaderCatalog['findMaterialArtifact']>,
  constants: Readonly<Record<string, number>> | undefined,
  vertexEntry: string | undefined,
  vertexEntryPoint: string | undefined,
  fragmentEntry: string | null | undefined,
) {
  const program = materialProgramSource(materialShaderEntry);
  // A custom ShadowCaster can share a Standard material's texture snapshot
  // without declaring its specialization ABI. Normalize before the PSO key
  // so undeclared Engine values neither invalidate nor duplicate that PSO.
  constants = materialProgramRasterConstants(constants, program);
  // Programs that predate fs_opaque keep their default forward entry.
  // `null` (vertex-only depth) needs no declared entry.
  if (standardCoverage) {
    vertexEntry = 'vs_coverage';
    vertexEntryPoint = 'vs_coverage';
    fragmentEntry = 'fs_coverage';
  }
  // Stock Standard binds the screen receiver through a specialized surface
  // program selected later. Its unprojected artifact need not declare the entry.
  if (!stockStandard || !isForwardShadowColorEntry(fragmentEntry)) {
    fragmentEntry = declaredOrVertexOnlyFragmentEntry(fragmentEntry, materialShaderEntry);
  }
  if (standardCoverage) constants = projectStandardCoverageConstants(constants, 'coverage');
  else if (
    shadowCaster ||
    (stockStandard &&
      (fragmentEntry === null || fragmentEntry === COLORLESS_COVERAGE_FRAGMENT_ENTRY))
  )
    constants = projectStandardCoverageConstants(
      constants,
      fragmentEntry === null ? 'vertex' : 'projected-coverage',
    );
  else
    constants = projectFragmentEntrySpecializationConstants(
      program,
      fragmentEntry,
      undefined,
      constants,
    );
  return { constants, vertexEntry, vertexEntryPoint, fragmentEntry };
}

function selectStockSurfaceResources(
  shader: ShaderRegistry,
  identifier: string,
  variant: string | undefined,
  pass: PassKind,
  fragment: string | null | undefined,
  constants: Readonly<Record<string, number>> | undefined,
  onPending: ((completion: PipelinePreparationCompletion) => void) | undefined,
) {
  const forward = pass === 'forward' && isStockForwardSurfaceEntry(fragment);
  const deferred =
    pass === 'deferred' && (fragment === undefined || isStandardGBufferEntry(fragment));
  if (
    !isCanonicalStandardPbrMaterialShader(identifier) ||
    (!forward && !deferred) ||
    variant === undefined ||
    variant.includes('TRANSMISSION_AVAILABLE=true') ||
    variant.includes('WATER_WAVES_AVAILABLE=true')
  )
    return undefined;
  const mask = constants?.[STANDARD_TEXTURE_MASK_OVERRIDE];
  const screenShadow = fragment === 'fs_forward_sun_shadow' ? true : undefined;
  if (mask === undefined && screenShadow === undefined) return undefined;
  return shader
    .selectStandardSurfaceProgram(
      identifier,
      variant,
      mask === undefined
        ? undefined
        : mask + (constants?.[STANDARD_ORM_REUSE_OVERRIDE] === 1 ? STANDARD_ORM_REUSE_BIT : 0),
      screenShadow,
      onPending,
    )
    .unwrap();
}

export type MaterialPipelineCompiler = (
  cacheKey: string,
  entry: MaterialShaderEntry,
  label: string,
  moduleLabel: string,
  isHdr: boolean,
  attachments: {
    readonly colorFormats: readonly GPUTextureFormat[];
    readonly depthFormat: GPUTextureFormat | undefined;
    readonly sampleCount: 1 | 4;
  },
  renderState: MaterialRenderState | undefined,
  topology: GPUPrimitiveTopology | undefined,
  stripIndexFormat: 'uint16' | 'uint32' | undefined,
  variantSet?: string | undefined,
  passKind?: string,
  materialShaderId?: string | undefined,
  meshAttributes?: VertexAttributeMap | undefined,
  vertexLayout?: string | undefined,
  vertexLayoutProjection?: VertexLayoutProjection | undefined,
  shaderModuleMode?: RenderFeatureShaderModuleMode | undefined,
  layoutKindOverride?: LayoutKind | undefined,
  vertexEntryPoint?: string | undefined,
  vertexEntry?: string | undefined,
  authoredFragmentEntry?: string | null | undefined,
  particleInputLanes?: number | undefined,
  coverageOnly?: boolean,
  constants?: Readonly<Record<string, number>> | undefined,
  pipelinePreparation?: boolean,
  waterInfoFormat?: 'rgba16float' | 'rgba32float' | undefined,
  preparedStorageBindings?: boolean,
  projectSurfaceResources?: boolean,
) => RenderPipeline | null;
type RequestedMaterialVariant = (
  variantSet: string | undefined,
  pipelineShaderId: string,
  manifestEntry: MaterialShaderManifestEntry | undefined,
) => string | undefined;

interface MaterialPipelineOwner {
  readonly currentPipelineState: () => PipelineState | null;
  readonly internals: WebGPURendererInternals;
  readonly assets: AssetRegistry;
  readonly getShader: () => ShaderRegistry;
  readonly currentMaterialShaderUvSetCounts: () => Map<string, number>;
  readonly pipelineRequests: WeakMap<
    RendererPipelineCacheState,
    MaterialPipelineRequestCache<RenderPipeline | PendingMaterialPipelineRequest>
  >;
  readonly currentPipelineCacheState: () => RendererPipelineCacheState;
  readonly currentBuildDevice: () => RhiDevice;
  readonly currentStandardProfile?: () =>
    | { readonly shaderFloat16?: boolean | undefined }
    | undefined;
  readonly preparedPipelineOwners: WeakMap<RendererPipelineCacheState, PreparedRenderPipelineOwner>;
}

export function createMaterialPipelineBuilder(
  owner: MaterialPipelineOwner,
  resolveCachedMaterialShaderVariantSet: (
    requestedVariantSet: string | undefined,
    manifestEntry: MaterialShaderManifestEntry | undefined,
  ) => string | undefined,
  materialPipelineBuildable: (cacheKey: string) => boolean,
  prepareMaterialProgram: (id: string) => boolean,
  pending: () => ((completion: PipelinePreparationCompletion) => void) | undefined,
  buildAndCachePipeline: MaterialPipelineCompiler,
  getOrBuildPreparedStoragePipelineLayout: ReturnType<
    typeof createMaterialLayoutCache
  >['getOrBuildPreparedStoragePipelineLayout'],
  inspection: () =>
    | ((request: RasterPassRequestInspection, pipeline: RenderPipeline | null) => void)
    | undefined,
) {
  const {
    currentPipelineState,
    internals,
    assets,
    getShader,
    currentMaterialShaderUvSetCounts,
    pipelineRequests,
    currentPipelineCacheState,
    currentBuildDevice,
    currentStandardProfile,
    preparedPipelineOwners,
  } = owner;
  function requestedMaterialVariantSet(
    variantSet: string | undefined,
    pipelineShaderId: string,
    manifestEntry: MaterialShaderManifestEntry | undefined,
  ) {
    return variantSet === undefined &&
      (pipelineShaderId === 'forgeax::sprite' || pipelineShaderId === 'forgeax::sprite-lit')
      ? undefined
      : resolveCachedMaterialShaderVariantSet(variantSet, manifestEntry);
  }
  function activeShaderFloat16(): boolean {
    return pbrShaderFloat16Active(
      currentStandardProfile?.() ?? internals.options?.standardProfile,
      currentBuildDevice(),
    );
  }
  function composeMaterialPipelineCacheKey(
    spec: PipelineSpec,
    resolvedVertexEntry: string | undefined,
    fragmentEntry: string | null | undefined,
    layoutKindOverride: LayoutKind | undefined,
    waterInfoFormat: 'rgba16float' | 'rgba32float' | undefined,
    storageIdentity: string | undefined,
    shaderFloat16: boolean,
  ): string {
    const f16Suffix = shaderFloat16 ? '|f16' : '';
    return `${materialPipelineCacheKey(cacheKeyOf(spec), resolvedVertexEntry, fragmentEntry)}|layout:${layoutKindOverride ?? ''}|water-info:${waterInfoFormat ?? ''}|storage:${storageIdentity ?? ''}${f16Suffix}`;
  }
  function buildMaterialShaderPipeline(
    materialShaderId: string,
    isHdr: boolean,
    renderState?: MaterialRenderState,
    topology?: PrimitiveTopology,
    indexFormat?: 'uint16' | 'uint32',
    variantSet?: string,
    passKind: PassKind = 'forward',
    meshAttributes?: VertexAttributeMap,
    sampleCount: number = 1,
    colorFormatOverride?: GPUTextureFormat | null,
    shaderUvSetCount?: number,
    depthFormatOverride?: GPUTextureFormat | null,
    vertexLayout?: string,
    vertexLayoutProjection?: VertexLayoutProjection,
    shaderModuleMode: RenderFeatureShaderModuleMode = 'validated',
    layoutKindOverride?: LayoutKind,
    vertexEntryPoint?: string,
    additionalColorFormats?: readonly GPUTextureFormat[],
    vertexEntry?: string,
    fragmentEntry?: string | null,
    particleInputLanes?: number,
    constants?: Readonly<Record<string, number>>,
    waterInfoFormat?: 'rgba16float' | 'rgba32float',
    preparedStorageBindings = false,
    pipelinePreparation = false,
  ): RenderPipeline | null {
    const onPending = pending();
    const inspectRequest = inspection();

    const requestedVariant = variantSet;
    // The raster class requests LOD-fade / view-clipping discards as a mask;
    // they are a compile-time source axis, so resolve them before any key.
    ({ variantSet, constants } = applySurfaceDiscardAxis(variantSet, constants));
    const requestedCoverage = variantSet?.includes('COVERAGE_ONLY=true') === true;
    const stockStandard = isCanonicalStandardPbrMaterialShader(materialShaderId);
    const standardCoverage = requestedCoverage && stockStandard;
    const coverageOnly = requestedCoverage && (passKind === 'temporal' || standardCoverage);
    // WebGL2 is a downlevel backend even when the record stage asks for the
    // native-capability variant string. Resolve the variant axes at this
    // shared PSO seam so the shader source, BGL layout, and cache key agree on
    // the actual device capabilities. Without this, WebGL2 can build a
    // storage-buffer PSO around a uniform-buffer shader and only reject it at
    // queue submit as an invalid RenderPipeline.
    const currentState = currentPipelineState();
    const ldrColorFormat: GPUTextureFormat =
      colorFormatOverride ??
      (currentState !== null ? currentState.colorAttachmentFormat : 'bgra8unorm-srgb');
    const materialShaderIdForPass = resolveMaterialPipelineShaderId(materialShaderId, passKind);
    const pipelineShaderId = resolveMaterialShaderBackendArtifactKey(
      materialShaderIdForPass,
      internals.device.caps.backendKind,
      assets.getMaterialArtifact(materialShaderIdForPass),
    );
    const shader = getShader();
    // Select the same source, layout and cache key before starting any source work.
    const selectedVariantSet = selectedMaterialPipelineVariant(
      pipelineShaderId,
      shader,
      variantSet,
      vertexLayoutProjection !== undefined,
      requestedMaterialVariantSet,
    );
    // The opaque GBuffer only sees inactive transmission. A numeric zero may
    // still have reserved the stock Forward transmission variant upstream.
    const effectiveVariantSet =
      passKind === 'deferred' &&
      stockStandard &&
      selectedVariantSet?.includes('WATER_WAVES_AVAILABLE=true') !== true
        ? selectedVariantSet?.replace('TRANSMISSION_AVAILABLE=true', 'TRANSMISSION_AVAILABLE=false')
        : selectedVariantSet;
    const selectedArtifactId = shader.materialVariantArtifactIdentifier(
      pipelineShaderId,
      effectiveVariantSet,
    );
    if (!prepareMaterialProgram(selectedArtifactId)) return null;
    const materialShaderEntry = shader.findMaterialArtifact(selectedArtifactId);
    ({ constants, vertexEntry, vertexEntryPoint, fragmentEntry } = resolveMaterialPipelineStages(
      standardCoverage,
      stockStandard,
      pipelineShaderId === SHADOW_CASTER_SHADER_ID,
      materialShaderEntry,
      constants,
      vertexEntry,
      vertexEntryPoint,
      fragmentEntry,
    ));
    const createMaterialPipelineSpec = () => {
      const resolvedUvSetCount =
        shaderUvSetCount ??
        rememberMaterialUvSetCount(
          currentMaterialShaderUvSetCounts(),
          pipelineShaderId,
          materialShaderEntry,
        );
      const colorFormat: GPUTextureFormat | null =
        colorFormatOverride === null
          ? null
          : // A target's own format; otherwise the view's HDR or display format.
            (renderState?.outputs?.[0]?.format ??
            colorFormatOverride ??
            (isHdr ? 'rgba16float' : ldrColorFormat));
      additionalColorFormats ??= renderState?.outputs?.slice(1).map((output) => output.format);
      const resolvedVertexEntry = materialPipelineKeyVertexEntry(
        layoutKindOverride,
        vertexEntryPoint,
        vertexEntry,
        vertexLayoutProjection,
      );
      const spec: PipelineSpec = {
        shader: materialPipelineShaderSpec(
          pipelineShaderId,
          passKind,
          effectiveVariantSet,
          resolvedVertexEntry,
          fragmentEntry ?? undefined,
          constants,
        ),
        attachments: materialPipelineAttachments(
          passKind,
          colorFormat,
          additionalColorFormats,
          depthFormatOverride,
          sampleCount,
          colorFormatOverride === null,
        ),
        geometry: materialPipelineGeometry(
          topology,
          indexFormat,
          materialPipelineVertexAttributes(meshAttributes, vertexLayout),
          resolvedUvSetCount,
          vertexLayoutProjection,
          particleMaterialInputVertexBuffers(vertexLayout, particleInputLanes),
        ),
        renderState,
      };
      return { spec, resolvedVertexEntry };
    };
    const { spec, resolvedVertexEntry } = createMaterialPipelineSpec();
    const storageLayout = preparedStorageBindings
      ? getOrBuildPreparedStoragePipelineLayout(pipelineShaderId, effectiveVariantSet)
      : undefined;
    if (preparedStorageBindings && !storageLayout) return null;
    const shaderFloat16 = activeShaderFloat16();
    const cacheKey = composeMaterialPipelineCacheKey(
      spec,
      resolvedVertexEntry,
      fragmentEntry,
      layoutKindOverride,
      waterInfoFormat,
      storageLayout?.identity,
      shaderFloat16,
    );
    const requestCounter = pipelineRequests.get(currentPipelineCacheState());
    if (requestCounter !== undefined) requestCounter.keyCharacters += cacheKey.length;
    const cached = currentPipelineCacheState().materialShaderPipelineCache.get(cacheKey);
    const prepare = shouldPreparePipeline(
      currentBuildDevice(),
      preparedPipelineOwners.get(currentPipelineCacheState()),
      cacheKey,
      pipelinePreparation,
    );
    if (cached !== undefined && !prepare) return cached;
    if (!materialPipelineBuildable(cacheKey)) return null;
    const buildSelectedPipeline = () => {
      const surfaceProgram = selectStockSurfaceResources(
        shader,
        pipelineShaderId,
        effectiveVariantSet,
        passKind,
        fragmentEntry,
        constants,
        onPending,
      );
      if (surfaceProgram === 'pending') return null;
      const selectedConstants = materialProgramRasterConstants(constants, surfaceProgram?.program);
      const source = selectMaterialPipelineSource(
        getShader,
        currentBuildDevice,
        pipelineShaderId,
        effectiveVariantSet,
        isHdr,
        passKind,
        renderState,
        depthFormatOverride,
        vertexLayout,
        surfaceProgram,
      );
      if (source !== null && passKind === 'deferred')
        requireStandardGBufferReceipt(source.entry.receipt, fragmentEntry === 'fs_gbuffer_compact');
      const ownEntries = source?.ownEntries === true;
      const pipeline =
        source === null
          ? null
          : buildAndCachePipeline(
              cacheKey,
              source.entry,
              source.label,
              source.moduleLabel,
              isHdr,
              spec.attachments,
              renderState,
              topology,
              indexFormat,
              effectiveVariantSet,
              passKind,
              source.layoutShaderId,
              meshAttributes,
              vertexLayout,
              vertexLayoutProjection,
              shaderModuleMode,
              layoutKindOverride,
              vertexEntryPoint,
              ownEntries ? vertexEntry : undefined,
              ownEntries ? fragmentEntry : undefined,
              ownEntries ? particleInputLanes : undefined,
              coverageOnly,
              selectedConstants,
              prepare,
              waterInfoFormat,
              preparedStorageBindings,
              surfaceProgram !== undefined && ownEntries,
            );
      inspectRequest?.(
        {
          material: materialShaderId,
          requestedVariant,
          shader: spec.shader,
          attachments: spec.attachments,
          layout: layoutKindOverride,
          waterInfoFormat,
          preparing: prepare,
          selection: source === null ? 'unavailable' : ownEntries ? 'registered' : 'fallback',
          pipelineLabel: source?.label,
        },
        pipeline,
      );
      return pipeline;
    };
    return buildSelectedPipeline();
  }
  return createMaterialPipelineLookup(
    owner,
    buildMaterialShaderPipeline,
    requestedMaterialVariantSet,
    () => pending() !== undefined,
  );
}

function shouldPreparePipeline(
  device: RhiDevice,
  owner: PreparedRenderPipelineOwner | undefined,
  cacheKey: string,
  requested: boolean,
): boolean {
  return (
    device.createRenderPipelineAsync !== undefined && (requested || owner?.has(cacheKey) === true)
  );
}

function rememberMaterialUvSetCount(
  currentMaterialUvSetCounts: Map<string, number>,
  pipelineShaderId: string,
  materialShaderEntry: ReturnType<ShaderCatalog['findMaterialArtifact']>,
) {
  const materialUvSetCount =
    currentMaterialUvSetCounts.get(pipelineShaderId) ??
    (materialShaderEntry.ok ? materialShaderEntry.value.program.uvSetCount : undefined);
  if (materialUvSetCount !== undefined) {
    currentMaterialUvSetCounts.set(pipelineShaderId, materialUvSetCount);
  }
  return materialUvSetCount;
}

function selectMaterialPipelineSource(
  getShader: () => ShaderRegistry,
  currentBuildDevice: () => RhiDevice,
  pipelineShaderId: string,
  effectiveVariantSet: string | undefined,
  isHdr: boolean,
  passKind: PassKind,
  renderState: MaterialRenderState | undefined,
  depthFormatOverride: GPUTextureFormat | null | undefined,
  vertexLayout: string | undefined,
  surfaceProgram?: Pick<RegisteredMaterialShaderEntry, 'program' | 'receipt'>,
): MaterialPipelineSource | null {
  const shader = getShader();
  const selectedArtifactId = shader.materialVariantArtifactIdentifier(
    pipelineShaderId,
    effectiveVariantSet,
  );
  const lookup = shader.findMaterialArtifact(selectedArtifactId);
  if (!lookup.ok) {
    if (requiresPreparedMaterialShader(vertexLayout)) throw lookup.error;
    return renderState === undefined
      ? selectUnlitPreparedFallback(getShader, pipelineShaderId, depthFormatOverride, vertexLayout)
      : selectStandardPbrFallback(
          getShader,
          currentBuildDevice,
          pipelineShaderId,
          effectiveVariantSet,
          isHdr,
        );
  }
  const artifactEntry =
    selectedArtifactId === pipelineShaderId
      ? manifestVariantShaderEntry(shader, pipelineShaderId, effectiveVariantSet, lookup.value)
      : lookup.value;
  const selectedEntry =
    surfaceProgram === undefined
      ? artifactEntry
      : {
          ...artifactEntry,
          source: surfaceProgram.program.source,
          sourceReference: surfaceProgram.program.sourceReference,
          program: surfaceProgram.program,
          receipt: surfaceProgram.receipt ?? artifactEntry.receipt,
        };
  const loweredEntry = prepareLowLimitMaterialShaderEntry(
    selectedEntry,
    currentBuildDevice().limits.maxSampledTexturesPerShaderStage,
  );
  const previousProgram = (loweredEntry as Partial<RegisteredMaterialShaderEntry>).program;
  const program =
    previousProgram ??
    getShader().materialProgram(
      (loweredEntry as MaterialShaderEntry).sourceReference ?? loweredEntry.source,
    );
  const shaderEntry = Object.defineProperties(
    {},
    {
      ...Object.getOwnPropertyDescriptors(loweredEntry),
      program: { value: program, enumerable: true },
      sourceReference: { value: program.sourceReference, enumerable: true },
      source: { get: () => program.source, enumerable: true },
    },
  ) as RegisteredMaterialShaderEntry;
  const passKindLabelSegment = passKind === 'forward' ? '' : `-${passKind}`;
  const variantModuleLabel =
    effectiveVariantSet === undefined
      ? `module-${pipelineShaderId}`
      : `module-${pipelineShaderId}#${effectiveVariantSet}`;
  return {
    entry: shaderEntry,
    label: `pbr-pipeline-${pipelineShaderId}${isHdr ? '-hdr' : ''}${passKindLabelSegment}`,
    moduleLabel:
      surfaceProgram === undefined
        ? variantModuleLabel
        : `${variantModuleLabel}|surface:${program.sourceReference.identity}`,
    layoutShaderId: pipelineShaderId,
    ownEntries: true,
  };
}

function selectUnlitPreparedFallback(
  getShader: () => ShaderRegistry,
  pipelineShaderId: string,
  depthFormatOverride: GPUTextureFormat | null | undefined,
  vertexLayout: string | undefined,
) {
  if (!allowsUnlitPreparedFallback(depthFormatOverride, vertexLayout, pipelineShaderId))
    return null;
  const unlitLookup = getShader().findMaterialArtifact('forgeax::default-unlit');
  if (!unlitLookup.ok) return null;
  return {
    entry: unlitLookup.value,
    label: `pbr-pipeline-prepared-${pipelineShaderId}`,
    moduleLabel: 'unlit',
    layoutShaderId: 'forgeax::default-unlit',
    ownEntries: false,
  };
}

function selectStandardPbrFallback(
  getShader: () => ShaderRegistry,
  currentBuildDevice: () => RhiDevice,
  pipelineShaderId: string,
  effectiveVariantSet: string | undefined,
  isHdr: boolean,
) {
  const pbrEntry = findStandardPbrEntry(getShader(), currentBuildDevice(), effectiveVariantSet);
  if (pbrEntry === undefined) return null;
  const family = getShader().materialShaderManifestEntry('forgeax::default-standard-pbr');
  const preparedVariant =
    family === undefined
      ? undefined
      : materialShaderPreparedSourceRows(family).find(
          (variant): variant is MaterialShaderManifestVariant =>
            'definesKey' in variant && materialShaderSourceEquals(variant, pbrEntry.wgsl),
        );
  return {
    entry: { source: pbrEntry.wgsl, paramSchema: [] },
    label: `pbr-pipeline-fallback-${pipelineShaderId}${isHdr ? '-hdr' : ''}`,
    moduleLabel:
      preparedVariant === undefined
        ? `module-fallback-pbr#${getShader().materialProgram(pbrEntry.wgsl, pbrEntry.entryPoints).identity}`
        : `module-forgeax::default-standard-pbr#${preparedVariant.definesKey}`,
    layoutShaderId:
      pipelineShaderId === SKIN_MATERIAL_SHADER_ID
        ? pipelineShaderId
        : 'forgeax::default-standard-pbr',
    ownEntries: false,
  };
}

type MaterialPipelineBuildRequest = [
  ...Parameters<MaterialShaderPipelineBuilder<LayoutKind>>,
  pipelinePreparation?: boolean | undefined,
];

export function createMaterialPipelineLookup(
  access: MaterialPipelineOwner,
  buildMaterialShaderPipeline: (...args: MaterialPipelineBuildRequest) => RenderPipeline | null,
  requestedVariant: RequestedMaterialVariant,
  observingPending: () => boolean,
  workspace: { idle: ReturnType<typeof materialPipelineRequestFacts> | undefined } = { idle: [] },
) {
  const {
    currentPipelineState,
    internals,
    assets,
    getShader,
    currentMaterialShaderUvSetCounts,
    pipelineRequests,
    currentPipelineCacheState,
    currentBuildDevice,
    preparedPipelineOwners,
  } = access;
  return (args: MaterialPipelineBuildRequest, lookupOnly = false): RenderPipeline | null => {
    const observePending = observingPending();
    const registry = getShader();
    const shaderId = resolveMaterialPipelineShaderId(args[0], args[6] ?? 'forward');
    const asset = assets.getMaterialArtifact(shaderId);
    const artifactId = resolveMaterialShaderBackendArtifactKey(
      shaderId,
      internals.device.caps.backendKind,
      asset,
    );
    let selectedArtifact = artifactId;
    if (registry.isSourceBackedMaterialArtifact(artifactId)) {
      // Artifact selection needs the discard axes. The PSO builder owns the stage constants.
      const constants = args[21];
      const variantSet =
        constants !== undefined && Object.hasOwn(constants, STANDARD_SURFACE_DISCARDS_OVERRIDE)
          ? variantSetForSurfaceDiscards(
              args[5],
              constants[STANDARD_SURFACE_DISCARDS_OVERRIDE] ?? 0,
            )
          : args[5];
      const key = selectedMaterialPipelineVariant(
        artifactId,
        registry,
        variantSet,
        args[13] !== undefined,
        requestedVariant,
      );
      selectedArtifact = registry.materialVariantArtifactIdentifier(artifactId, key);
    }
    const artifact = registry.findMaterialArtifact(selectedArtifact, 'optional');
    // Missing artifacts and pending pipelines remain retryable.
    if (!artifact?.ok) return lookupOnly ? null : buildMaterialShaderPipeline(...args);
    const owner = currentPipelineCacheState();
    let requests = pipelineRequests.get(owner);
    if (requests === undefined) {
      if (lookupOnly) return null;
      requests = new MaterialPipelineRequestCache();
      pipelineRequests.set(owner, requests);
    }
    // A borrowed descriptor or renderer hook may issue another request while the key
    // is being read. Only the outer lookup borrows the renderer's idle workspace.
    const borrowed = workspace.idle;
    const scratch = borrowed ?? [];
    workspace.idle = undefined;
    try {
      const facts = materialPipelineRequestFacts(args, scratch);
      facts.push(args[24] ?? false);
      facts.push(
        currentMaterialShaderUvSetCounts().get(artifactId),
        registry,
        artifact.value,
        registry.materialShaderManifestEntry(artifactId),
        asset,
        currentPipelineState(),
        currentBuildDevice(),
      );
      return requestMaterialPipeline(
        requests,
        facts,
        lookupOnly,
        buildMaterialShaderPipeline,
        args,
        preparedPipelineOwners,
        owner,
        observePending,
      );
    } finally {
      if (borrowed !== undefined) {
        // Keep the small array backing, but release the last shader, layout and device references.
        if (borrowed.length > 64) borrowed.length = 0;
        else borrowed.fill(undefined);
        workspace.idle = borrowed;
      }
    }
  };
}

export interface MaterialPipelineSelection {
  readonly rasterMaterialLayout?: MaterialShaderPipelineEntry['rasterMaterialLayout'];
  readonly shadowPassMaterialLayout?: BindGroupLayout;
  readonly contract: PipelineGroup2Contract;
  readonly waterLayout?: BindGroupLayout;
  readonly selected?: Pick<
    MaterialShaderArtifact,
    'material' | 'specializationKey' | 'program' | 'receipt'
  >;
}

/** Record what a built pipeline was selected with; shadow layouts count only for stages that ignore the material. */
export function materialPipelineSelection(
  group2Contract: PipelineGroup2Contract,
  ctx: Pick<
    NonNullable<ReturnType<typeof runBuildPipelineContext>>,
    'rasterMaterialLayout' | 'shadowPassMaterialLayout' | 'waterGroup2Layout' | 'vertexBuffers'
  >,
  passKind: PassKind,
  stages: {
    readonly entryPoints: readonly ShaderEntryPointReads[] | undefined;
    readonly vertex: string | undefined;
    readonly fragment: string | null;
  },
  selected: MaterialPipelineSelection['selected'],
): MaterialPipelineSelection {
  return {
    contract: group2Contract,
    ...(ctx.rasterMaterialLayout === undefined
      ? {}
      : { rasterMaterialLayout: ctx.rasterMaterialLayout }),
    ...(passKind === 'shadow-caster' &&
    ctx.shadowPassMaterialLayout !== undefined &&
    shadowStagesIgnoreMaterial(
      stages.entryPoints,
      pipelineVertexEntry(stages.vertex, passKind, ctx.vertexBuffers),
      stages.fragment,
    )
      ? { shadowPassMaterialLayout: ctx.shadowPassMaterialLayout }
      : {}),
    ...(ctx.waterGroup2Layout === undefined ? {} : { waterLayout: ctx.waterGroup2Layout }),
    ...(selected === undefined ? {} : { selected }),
  };
}

function createMaterialPipelineEntry(
  pipeline: RenderPipeline,
  group2Contract: PipelineGroup2Contract,
  artifact: MaterialPipelineSelection['selected'],
  selectedGroup2: MaterialPipelineSelection | undefined,
): MaterialShaderPipelineEntry {
  const receipt = artifact?.receipt;
  const materialProgramKey = artifact?.specializationKey ?? artifact?.material;
  const inputs = artifact === undefined ? undefined : materialProgramInputs(artifact);
  return {
    pipeline,
    group2Contract,
    ...(selectedGroup2?.rasterMaterialLayout === undefined
      ? {}
      : { rasterMaterialLayout: selectedGroup2.rasterMaterialLayout }),
    ...(selectedGroup2?.shadowPassMaterialLayout === undefined
      ? {}
      : { shadowPassMaterialLayout: selectedGroup2.shadowPassMaterialLayout }),
    ...(materialProgramKey === undefined ? {} : { materialProgramKey }),
    ...(artifact?.program === undefined ? {} : { program: artifact.program }),
    ...(inputs === undefined ? {} : { inputs }),
    ...(selectedGroup2?.waterLayout === undefined
      ? {}
      : { waterGroup2Layout: selectedGroup2.waterLayout }),
    ...(receipt === undefined
      ? {}
      : { receipt: { identity: receipt.receiptIdentity, generation: receipt.generation } }),
  };
}

export function runGetMaterialShaderPipelineEntryFor(
  getMaterialShaderPipelineFor: (
    args: MaterialPipelineBuildRequest,
    lookupOnly?: boolean,
  ) => RenderPipeline | null,
  getMaterialShaderArtifact: NonNullable<RenderSystemInternals['getMaterialShaderArtifact']>,
  materialShaderPipelineSelections: WeakMap<object, MaterialPipelineSelection>,
  pipelineEntries: WeakMap<object, MaterialShaderPipelineEntry[]>,
  args: MaterialPipelineBuildRequest,
  lookupOnly = false,
) {
  const pipeline = getMaterialShaderPipelineFor(args, lookupOnly);
  if (pipeline === null) return null;
  const materialShaderId = args[0];
  const variantSet = args[5];
  const passKind = args[6] ?? 'forward';
  const vertexLayoutProjection = args[13];
  const layoutKind = args[15];
  const surfaceDiscards = args[21]?.[STANDARD_SURFACE_DISCARDS_OVERRIDE];
  const selectedGroup2 = materialShaderPipelineSelections.get(pipeline as object);
  const selectedProgram = selectedGroup2?.selected;
  // Material pipelines retain the exact program and producer receipt they
  // used at creation. Shared native handles can have another material owner.
  const artifact =
    selectedProgram?.material === materialShaderId
      ? selectedProgram
      : getMaterialShaderArtifact(
          materialShaderId,
          materialPipelineArtifactRequest(
            surfaceDiscards === undefined
              ? variantSet
              : variantSetForSurfaceDiscards(variantSet, surfaceDiscards),
            passKind,
            vertexLayoutProjection,
            layoutKind,
          ),
        );
  const group2Contract = selectedGroup2?.contract ?? ('mesh' as const);
  // One entry per pipeline, contract and receipt version; draws re-read it.
  const receipt = artifact?.receipt;
  const materialProgramKey = artifact?.specializationKey ?? artifact?.material;
  let entries = pipelineEntries.get(pipeline as object);
  for (const cached of entries ?? [])
    if (
      cached.group2Contract === group2Contract &&
      cached.rasterMaterialLayout === selectedGroup2?.rasterMaterialLayout &&
      cached.shadowPassMaterialLayout === selectedGroup2?.shadowPassMaterialLayout &&
      cached.program === artifact?.program &&
      cached.materialProgramKey === materialProgramKey &&
      cached.receipt?.identity === receipt?.receiptIdentity &&
      cached.receipt?.generation === receipt?.generation
    )
      return cached;
  const entry = createMaterialPipelineEntry(pipeline, group2Contract, artifact, selectedGroup2);
  if (entries === undefined) {
    entries = [];
    pipelineEntries.set(pipeline as object, entries);
  }
  if (entries.length >= 8) entries.shift();
  entries.push(entry);
  return entry;
}
