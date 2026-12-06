import type {
  BindGroup,
  BindGroupEntry,
  BindGroupLayout,
  Buffer,
  PipelineLayout,
  RenderPipeline,
  RhiDevice,
  Sampler,
  TextureView,
} from '@forgeax/engine-rhi';
import {
  findMaterialShaderEntry,
  isRuntimeMaterialVariantFamily,
  isShaderTemplateManifestRow,
  materialShaderAxes,
  PARTICLE_MESH_SURFACE_PARAM_SCHEMA,
  type ShaderCatalog,
  STANDARD_DIRECT_DFG_LUT_BINDING,
  STANDARD_PARALLAX_DISPLACEMENT_BIT,
  STANDARD_PARALLAX_HEIGHT_PAIR,
  STANDARD_PHYSICAL_BINDING_START,
  STANDARD_PHYSICAL_TEXTURE_FIELDS,
  STANDARD_PIPELINE_PARAM_SCHEMA,
  standardMaskHasBit,
  standardPhysicalTextureFields,
  standardTextureMask,
} from '@forgeax/engine-shader';
import {
  derive,
  type ParamSchemaEntry,
  type ShaderEntryPointReads,
  STANDARD_DISPLACEMENT_MODES,
} from '@forgeax/engine-types';
import {
  bgBuf,
  bglBuf,
  bglSamp,
  bglTex,
  bgSamp,
  bgView,
  cachedQuadPipelineLayout,
  createBglOrThrow,
  createLayoutOrThrow,
  type QuadPipelineLayoutCache,
  STAGE_VF,
} from './assembly/bgl-helpers';
import { materialUsesDirectDfgLut } from './device/direct-dfg-lut';
import {
  atmosphereViewLayoutEntries,
  FORWARD_SSR_VIEW_LAYOUT_ENTRIES,
  retainViewLayout,
} from './environment/bindings';
import { retainRasterWindowFamily } from './gpu-driven/raster-window-layout';
import {
  GPU_SHADER_STAGE_FRAGMENT as STAGE_F,
  GPU_SHADER_STAGE_VERTEX as STAGE_V,
} from './gpu-stage';
import { SKY_SH_BYTES } from './ibl/sky-sh';
import type { PipelineSpec } from './pipeline-spec-types';
import type { SkinTaskBinding } from './record/skin-tasks';
import { PLANAR_REFLECTION_UNIFORM_SIZE } from './record/view-ubo';

const BGL_ONLY_SPEC_STUB: PipelineSpec = Object.freeze({
  shader: { id: 'forgeax::default-standard-pbr', passKind: 'forward', variantSet: undefined },
  attachments: { colorFormats: [], depthFormat: undefined, sampleCount: 1 },
  geometry: { topology: 'triangle-list', vertexLayout: {} },
  renderState: undefined,
}) as PipelineSpec;

const standardUserRegion = derive(STANDARD_PIPELINE_PARAM_SCHEMA);
const standardForwardOmittedBindings = omittedStandardMaterialBindings(
  [...standardUserRegion.textureFieldNames],
  false,
  true,
  true,
);

export function projectOpaqueStandardMaterialEntries<T extends { readonly binding: number }>(
  entries: readonly T[],
): T[] {
  return entries.filter((entry) => !standardForwardOmittedBindings.has(entry.binding));
}

interface ProjectedStandardLayout {
  readonly index: number;
  readonly material: BindGroupLayout;
  readonly pipelines: QuadPipelineLayoutCache;
}
const standardMaterialLayoutFamilies = new WeakMap<
  BindGroupLayout,
  {
    readonly entries: readonly GPUBindGroupLayoutEntry[];
    readonly variants: Map<string, ProjectedStandardLayout>;
    readonly materials: BindGroupLayout[];
  }
>();
const standardPipelineMaterialLayouts = new WeakMap<RenderPipeline, number>();
const MATERIAL_SLOT_RANGE = 2 ** 32;

export const materialLayoutSlotKey = (slot: number, layout: number): number =>
  layout * MATERIAL_SLOT_RANGE + slot;
export const materialSlotFromLayoutKey = (key: number): number => key % MATERIAL_SLOT_RANGE;
export const materialLayoutIndexFromKey = (key: number): number =>
  Math.floor(key / MATERIAL_SLOT_RANGE);
export const projectedStandardMaterialLayout = (
  full: BindGroupLayout,
  index: number,
): BindGroupLayout | undefined => standardMaterialLayoutFamilies.get(full)?.materials[index - 1];
export const standardPipelineMaterialLayoutIndex = (pipeline: RenderPipeline): number =>
  standardPipelineMaterialLayouts.get(pipeline) ?? 0;
export const retainStandardPipelineMaterialLayout = (pipeline: RenderPipeline, index: number) => {
  if (index !== 0) standardPipelineMaterialLayouts.set(pipeline, index);
};

export function buildOpaqueStandardPipelineLayout(
  device: PbrPipelineDevice,
  full: PipelineLayout,
  view: BindGroupLayout,
  material: BindGroupLayout,
  mesh: BindGroupLayout,
  instances: BindGroupLayout,
  reads?: ReadonlySet<number>,
):
  | { readonly layout: PipelineLayout; readonly index: number; readonly material: BindGroupLayout }
  | undefined {
  const owner = standardMaterialLayoutFamilies.get(material);
  if (owner === undefined) return undefined;
  const entries =
    reads === undefined
      ? owner.entries
      : owner.entries.filter((entry) => entry.binding === 0 || reads.has(entry.binding));
  const key = entries.map(({ binding }) => binding).join(',');
  let variant = owner.variants.get(key);
  if (variant === undefined) {
    const projected = device.createBindGroupLayout({
      label: 'pbr-opaque-material-bgl',
      entries: [...entries],
    });
    if (!projected.ok) return undefined;
    const index = owner.materials.push(projected.value);
    variant = { index, material: projected.value, pipelines: new WeakMap() };
    owner.variants.set(key, variant);
    retainProjectedMaterialSlots(projected.value, entries);
  }
  const activeVariant = variant;
  const layout = cachedQuadPipelineLayout(
    activeVariant.pipelines,
    full,
    view,
    mesh,
    instances,
    () => {
      const res = device.createPipelineLayout({
        label: 'pbr-opaque-pipeline-layout',
        bindGroupLayouts: [view, activeVariant.material, mesh, instances],
      });
      return res.ok ? res.value : undefined;
    },
  );
  return layout === undefined
    ? undefined
    : { layout, index: activeVariant.index, material: activeVariant.material };
}

export function canProjectOpaqueStandardMaterial(
  entries: readonly ShaderEntryPointReads[] | undefined,
  vertexEntry: string | undefined,
  fragmentEntry: string | null | undefined,
): boolean {
  if (
    fragmentEntry !== 'fs_opaque' &&
    fragmentEntry !== 'fs_forward_screen' &&
    fragmentEntry !== 'fs_forward_sun_shadow' &&
    fragmentEntry !== 'fs_coverage' &&
    !isStandardGBufferEntry(fragmentEntry)
  )
    return false;
  const vertex = findMaterialShaderEntry(entries, vertexEntry ?? 'vs_main', 'vertex');
  const fragment = findMaterialShaderEntry(entries, fragmentEntry, 'fragment');
  const readsOmittedSlot = ({ group, binding }: { group: number; binding: number }) =>
    group === 1 && standardForwardOmittedBindings.has(binding);
  return (
    vertex !== undefined &&
    fragment !== undefined &&
    !vertex.bindings.some(readsOmittedSlot) &&
    !fragment.bindings.some(readsOmittedSlot)
  );
}

export type PbrPipelineDevice = Pick<RhiDevice, 'createBindGroupLayout' | 'createPipelineLayout'>;

export interface PbrPipelineLayoutBundle {
  readonly pipelineLayout: PipelineLayout;
  readonly viewBgl: BindGroupLayout;
  readonly materialBgl: BindGroupLayout;
  readonly meshArrayBgl: BindGroupLayout;
  readonly instancesBgl: BindGroupLayout;
  readonly probeInstancesBgl: BindGroupLayout;
  readonly probePipelineLayout: PipelineLayout | null;
  readonly bindGroupLayouts: readonly [
    BindGroupLayout,
    BindGroupLayout,
    BindGroupLayout,
    BindGroupLayout,
  ];
}

export function buildPbrMaterialUserRegionEntries(
  paramSchema: readonly ParamSchemaEntry[] = STANDARD_PIPELINE_PARAM_SCHEMA,
  excludedTextureFields: readonly string[] = [],
  vertexOnlyTextureFields: readonly string[] = [],
  preserveAuthorFields = false,
): GPUBindGroupLayoutEntry[] {
  const excluded = new Set(excludedTextureFields);
  if (!preserveAuthorFields)
    for (const field of standardPhysicalTextureFields(paramSchema)) excluded.add(field);
  const derived = derive(
    excluded.size === 0
      ? paramSchema
      : paramSchema.filter(
          (entry) => !excluded.has(entry.name) || !entry.type.startsWith('texture'),
        ),
  );
  const vertexOnlyBindings = new Set(
    derived.resourceBindings
      .filter(
        (resource) =>
          resource.parameter !== undefined && vertexOnlyTextureFields.includes(resource.parameter),
      )
      .map((resource) => resource.binding),
  );
  const entries = derived.bglEntries.map(
    (entry): GPUBindGroupLayoutEntry => ({
      binding: entry.binding,
      visibility: vertexOnlyBindings.has(entry.binding)
        ? STAGE_V
        : entry.texture !== undefined ||
            entry.sampler !== undefined ||
            entry.externalTexture !== undefined
          ? STAGE_VF
          : entry.visibility,
      ...(entry.buffer === undefined ? {} : { buffer: entry.buffer }),
      ...(entry.sampler === undefined ? {} : { sampler: entry.sampler }),
      ...(entry.texture === undefined ? {} : { texture: entry.texture }),
      ...(entry.storageTexture === undefined ? {} : { storageTexture: entry.storageTexture }),
      ...(entry.externalTexture === undefined ? {} : { externalTexture: entry.externalTexture }),
    }),
  );
  const dynamicUbo = bglBuf(0, STAGE_VF, 'uniform', true);
  const ubo = entries[0];
  if (ubo !== undefined && ubo.binding === 0 && ubo.buffer?.type === 'uniform') {
    entries[0] = dynamicUbo;
    return entries;
  }
  return [dynamicUbo, ...entries.map((entry) => ({ ...entry, binding: entry.binding + 1 }))];
}

const STANDARD_NORMAL_BIT = standardTextureMask([{ name: 'normalTexture', type: 'texture2d' }]);
const STANDARD_BUMP_BIT = standardTextureMask([{ name: 'bumpTexture', type: 'texture2d' }]);

export function standardInputField(
  field: string,
  mask: number | undefined,
  displacementMode?: unknown,
): string {
  if (field === 'normalTexture' && mask !== undefined)
    return (mask & STANDARD_NORMAL_BIT) === 0 && (mask & STANDARD_BUMP_BIT) !== 0
      ? 'bumpTexture'
      : field;
  if (field !== STANDARD_PARALLAX_HEIGHT_PAIR.host) return field;
  const parallax =
    mask === undefined
      ? displacementMode === STANDARD_DISPLACEMENT_MODES.parallax
      : standardMaskHasBit(mask, STANDARD_PARALLAX_DISPLACEMENT_BIT);
  return parallax ? STANDARD_PARALLAX_HEIGHT_PAIR.resource : field;
}

export function materialUsesSurfaceSceneInputs(
  registry: ShaderCatalog | undefined,
  materialShaderId: string | undefined,
): boolean {
  if (
    materialShaderId === 'forgeax::single-layer-medium' ||
    materialShaderId === 'forgeax::single-layer-water'
  )
    return true;
  if (registry === undefined || materialShaderId === undefined) return false;
  const lookup = registry.findMaterialArtifact(materialShaderId);
  if (!lookup.ok) return false;
  const model = lookup.value.receipt?.surface?.model;
  if (model !== 'single-layer-medium' && model !== 'single-layer-water') return false;
  const userRegionEnd = derive(lookup.value.paramSchema ?? []).userRegionBindingEnd;
  return lookup.value.program.materialBindings?.includes(userRegionEnd + 9) === true;
}

export function sharedMaterialBindingDeclarations(
  registry: ShaderCatalog | undefined,
  materialShaderId: string | undefined,
): readonly number[] | undefined {
  if (registry === undefined || materialShaderId === undefined) return undefined;
  const family = registry.materialShaderManifestEntry(materialShaderId);
  if (
    family !== undefined &&
    (isShaderTemplateManifestRow(family)
      ? materialShaderAxes(family).length > 0
      : isCanonicalStandardPbrMaterialShader(materialShaderId) && family.variants.length > 0)
  )
    return undefined;
  const lookup = registry.findMaterialArtifact(materialShaderId);
  if (materialUsesSurfaceSceneInputs(registry, materialShaderId) || !lookup.ok) return undefined;
  const primary = lookup.value.program.materialBindings;
  if (
    family === undefined ||
    isRuntimeMaterialVariantFamily(family) ||
    family.variants.length === 0 ||
    primary === undefined
  )
    return primary;
  const bindings = new Set(primary);
  for (const variant of family.variants) {
    const entries = variant.entryPoints ?? variant.receipt?.entryPoints;
    if (entries === undefined) return undefined;
    for (const entry of entries)
      for (const binding of entry.bindings) if (binding.group === 1) bindings.add(binding.binding);
  }
  return [...bindings].sort((a, b) => a - b);
}

const particleMeshMaterialLayoutIdentity = derive(
  PARTICLE_MESH_SURFACE_PARAM_SCHEMA,
).layoutIdentity;

function collectMaterialBindingReads(
  reads: Set<number>,
  entryPoints: readonly ShaderEntryPointReads[] | undefined,
): boolean {
  if (entryPoints === undefined || entryPoints.length === 0) return false;
  for (const entry of entryPoints)
    for (const binding of entry.bindings) if (binding.group === 1) reads.add(binding.binding);
  return true;
}

export function projectSurfaceMaterialBindings<T extends { readonly binding: number }>(
  entries: readonly T[],
  registry: ShaderCatalog | undefined,
  materialShaderId: string | undefined,
): T[] {
  if (registry === undefined || materialShaderId === undefined) return [...entries];
  const lookup = registry.findMaterialArtifact(materialShaderId);
  if (!lookup.ok) return [...entries];
  const { receipt, paramSchema } = lookup.value;
  if (
    receipt?.surface === undefined &&
    receipt?.bindings !== 'render-standard-material-and-scene-depth' &&
    (receipt?.reflection?.layoutIdentity !== particleMeshMaterialLayoutIdentity ||
      paramSchema === undefined)
  )
    return [...entries];
  const reads = new Set<number>();
  if (!collectMaterialBindingReads(reads, lookup.value.program.entryPoints ?? receipt?.entryPoints))
    return [...entries];
  const family = registry.materialShaderManifestEntry(materialShaderId);
  if (family !== undefined && isRuntimeMaterialVariantFamily(family)) return [...entries];
  for (const variant of family?.variants ?? []) {
    if (!collectMaterialBindingReads(reads, variant.entryPoints ?? variant.receipt?.entryPoints))
      return [...entries];
  }
  return entries.filter((entry) => entry.binding === 0 || reads.has(entry.binding));
}

const projectedMaterialSlots = new WeakMap<BindGroupLayout, ReadonlySet<number>>();

export function retainProjectedMaterialSlots(
  layout: BindGroupLayout,
  entries: readonly { readonly binding: number }[],
): void {
  projectedMaterialSlots.set(layout, new Set(entries.map(({ binding }) => binding)));
}

export function projectMaterialLayoutEntries<T extends number | { readonly binding: number }>(
  layout: BindGroupLayout,
  entries: T[],
): T[] {
  const slots = projectedMaterialSlots.get(layout);
  return slots === undefined
    ? entries
    : entries.filter((entry) => slots.has(typeof entry === 'number' ? entry : entry.binding));
}

export function programDeclaresTransmissionBackdrop(
  materialBindings: readonly number[] | undefined,
  userRegionEnd: number,
): boolean {
  return materialBindings?.includes(userRegionEnd + 7) === true;
}

export function omittedStandardMaterialBindings(
  textureFields: readonly string[],
  transmissionAvailable: boolean,
  standard: boolean,
  canonical = false,
  materialBindings?: readonly number[],
  userRegionEnd = 1 + textureFields.length * 2,
): ReadonlySet<number> {
  const omitted = new Set<number>();
  if (standard && !transmissionAvailable) {
    textureFields.forEach((name, index) => {
      if (
        (name === 'transmissionTexture' || name === 'thicknessTexture') &&
        materialBindings?.includes(2 + index * 2) !== true
      ) {
        omitted.add(1 + index * 2);
        omitted.add(2 + index * 2);
      }
    });
  }
  if (standard)
    for (let binding = userRegionEnd; binding < userRegionEnd + 6; binding += 1)
      if (canonical || materialBindings?.includes(binding) === false) omitted.add(binding);
  if (canonical) {
    const index = textureFields.indexOf('bumpTexture');
    if (index >= 0 && textureFields.includes('normalTexture')) {
      omitted.add(1 + index * 2);
      omitted.add(2 + index * 2);
    }
  }
  const backdropSampler = userRegionEnd + 6;
  if (canonical || (standard && materialBindings?.includes(backdropSampler + 1) === false))
    omitted.add(backdropSampler + 1);
  if (materialBindings === undefined ? standard : !materialBindings.includes(backdropSampler))
    omitted.add(backdropSampler);
  return omitted;
}

export const INJECTION_KIND_LENGTHS = { shadow: 2, ibl: 6, transmission: 2 };
export type InjectionKind = keyof typeof INJECTION_KIND_LENGTHS;

export function appendInjection(
  bgl: readonly GPUBindGroupLayoutEntry[],
  kind: InjectionKind,
): GPUBindGroupLayoutEntry[] {
  const s = bgl.length;
  switch (kind) {
    case 'ibl':
      return [
        bglBuf(s, STAGE_F, 'uniform', undefined, SKY_SH_BYTES),
        bglSamp(s + 1, STAGE_F, 'filtering'),
        bglTex(s + 2, STAGE_F, 'float', '2d'),
        bglSamp(s + 3, STAGE_F, 'filtering'),
        bglTex(s + 4, STAGE_F, 'float', '2d'),
        bglBuf(s + 5, STAGE_F, 'uniform'),
      ];
    case 'shadow':
      return [bglSamp(s, STAGE_F, 'comparison'), bglTex(s + 1, STAGE_F, 'depth', '2d')];
    case 'transmission':
      return [bglSamp(s, STAGE_F, 'filtering'), bglTex(s + 1, STAGE_F, 'float', '2d')];
  }
}

export function appendSingleLayerMediumInjection(
  bgl: readonly GPUBindGroupLayoutEntry[],
): GPUBindGroupLayoutEntry[] {
  const s = bgl.length;
  return [
    bglSamp(s, STAGE_F, 'non-filtering'),
    bglTex(s + 1, STAGE_F, 'unfilterable-float', '2d'),
    bglSamp(s + 2, STAGE_F, 'filtering'),
    bglTex(s + 3, STAGE_F, 'float', '2d'),
    bglSamp(s + 4, STAGE_F, 'non-filtering'),
    bglTex(s + 5, STAGE_F, 'unfilterable-float', '2d'),
    bglTex(s + 6, STAGE_F, 'float', '2d'),
    bglBuf(s + 7, STAGE_F, 'uniform', undefined, PLANAR_REFLECTION_UNIFORM_SIZE),
  ];
}

export const physicalTextureFields = (
  paramSchema: readonly ParamSchemaEntry[],
): readonly string[] => standardPhysicalTextureFields(paramSchema);

export function appendTextureInjection(
  paramSchema: readonly ParamSchemaEntry[],
): GPUBindGroupLayoutEntry[] {
  return standardPhysicalTextureFields(paramSchema).flatMap((field) => {
    const parameter = paramSchema.find((entry) => entry.name === field);
    const sampleType =
      parameter?.type === 'texture2d' ? (parameter.sampleType ?? 'float') : 'float';
    const binding =
      STANDARD_PHYSICAL_BINDING_START + STANDARD_PHYSICAL_TEXTURE_FIELDS.indexOf(field) * 2;
    return [bglSamp(binding, STAGE_F, 'filtering'), bglTex(binding + 1, STAGE_F, sampleType, '2d')];
  });
}

export function materialBindGroupLayoutIdentity(
  shaderId: string,
  paramSchema: readonly ParamSchemaEntry[],
): string {
  const descriptor = buildBindGroupLayoutDescriptor(
    {
      ...BGL_ONLY_SPEC_STUB,
      shader: { id: shaderId, passKind: 'forward', variantSet: undefined },
    },
    { kind: 'pbr-material-merged', materialParamSchema: paramSchema },
  );
  return JSON.stringify({
    entries: descriptor.entries,
    physicalTextureFields: physicalTextureFields(paramSchema),
  });
}

export interface PbrCaps {
  readonly atmosphere?: boolean;
  readonly storageBuffer: boolean;
  readonly extendedLighting?: boolean;
  readonly probeBlend?: boolean;
  readonly projectorAvailable?: boolean;
  readonly transmissionBackdrop?: boolean;
}

export function buildPbrViewBglEntries(caps: PbrCaps): GPUBindGroupLayoutEntry[] {
  const entries: GPUBindGroupLayoutEntry[] = [
    bglBuf(0, STAGE_VF, 'uniform', true),
    bglTex(3, STAGE_VF, 'depth', '2d-array'),
    bglSamp(4, STAGE_F, 'comparison'),
    ...(caps.storageBuffer
      ? [
          bglTex(5, STAGE_F, 'depth', 'cube-array'),
          bglBuf(6, STAGE_F, 'uniform'),
          bglSamp(26, STAGE_F, 'non-filtering'),
        ]
      : []),
    bglBuf(7, STAGE_VF, 'uniform'),
    bglTex(8, STAGE_F, 'depth', '2d-array'),
  ];
  if (caps.atmosphere === true) entries.push(...atmosphereViewLayoutEntries());
  const extendedLighting = caps.extendedLighting ?? true;
  const lowLimitCloudBindings = extendedLighting === false && caps.projectorAvailable === false;
  if (extendedLighting) {
    entries.push(
      ...FORWARD_SSR_VIEW_LAYOUT_ENTRIES,
      bglSamp(9, STAGE_F, 'filtering'),
      bglTex(11, STAGE_F, 'float', '2d-array'),
      bglTex(12, STAGE_F, 'float', '2d-array'),
      bglTex(13, STAGE_F, 'float', '2d'),
      bglTex(14, STAGE_F, 'float', '2d'),
      bglBuf(15, STAGE_F, 'uniform'),
    );
  } else if (caps.projectorAvailable !== false) {
    entries.push(bglTex(11, STAGE_F, 'float', '2d'), bglSamp(12, STAGE_F, 'filtering'));
  }
  if (!lowLimitCloudBindings) entries.push(bglTex(16, STAGE_F, 'unfilterable-float', '2d'));
  entries.push(bglSamp(17, STAGE_F, 'filtering'));
  return entries;
}

export function buildPbrPipelineLayouts(
  device: PbrPipelineDevice,
  caps: PbrCaps,
): PbrPipelineLayoutBundle {
  const viewEntries = buildPbrViewBglEntries(caps);
  const viewBgl = createBglOrThrow(device, { label: 'pbr-view-bgl', entries: viewEntries });
  retainViewLayout(viewBgl, viewEntries, caps.storageBuffer);

  const materialDescriptor = buildBindGroupLayoutDescriptor(BGL_ONLY_SPEC_STUB, {
    kind: 'pbr-material-merged',
    caps,
  });
  const materialBgl = createBglOrThrow(device, materialDescriptor);
  standardMaterialLayoutFamilies.set(materialBgl, {
    entries: projectOpaqueStandardMaterialEntries(materialDescriptor.entries),
    variants: new Map(),
    materials: [],
  });

  const meshArrayBgl = createBglOrThrow(
    device,
    buildBindGroupLayoutDescriptor(BGL_ONLY_SPEC_STUB, { kind: 'pbr-mesh-array', caps }),
  );
  const instancesBgl = createBglOrThrow(
    device,
    buildBindGroupLayoutDescriptor(BGL_ONLY_SPEC_STUB, {
      kind: 'pbr-instances',
      caps: { ...caps, probeBlend: false },
    }),
  );
  const probeInstancesBgl = caps.storageBuffer
    ? createBglOrThrow(
        device,
        buildBindGroupLayoutDescriptor(BGL_ONLY_SPEC_STUB, {
          kind: 'pbr-instances',
          caps: { ...caps, probeBlend: true },
        }),
      )
    : instancesBgl;

  return buildMeshLayoutBundle(
    device,
    caps.storageBuffer,
    'pbr-pl',
    'pbr-probe-pl',
    viewBgl,
    materialBgl,
    meshArrayBgl,
    instancesBgl,
    probeInstancesBgl,
  );
}

function buildMeshLayoutBundle(
  device: PbrPipelineDevice,
  storageBuffer: boolean,
  label: string,
  probeLabel: string,
  viewBgl: BindGroupLayout,
  materialBgl: BindGroupLayout,
  meshArrayBgl: BindGroupLayout,
  instancesBgl: BindGroupLayout,
  probeInstancesBgl: BindGroupLayout,
): PbrPipelineLayoutBundle {
  const bindGroupLayouts = [viewBgl, materialBgl, meshArrayBgl, instancesBgl] as const;
  return {
    pipelineLayout: createLayoutOrThrow(device, label, bindGroupLayouts),
    probePipelineLayout: storageBuffer
      ? createLayoutOrThrow(device, probeLabel, [
          viewBgl,
          materialBgl,
          meshArrayBgl,
          probeInstancesBgl,
        ])
      : null,
    viewBgl,
    materialBgl,
    meshArrayBgl,
    instancesBgl,
    probeInstancesBgl,
    bindGroupLayouts,
  };
}

export const SKIN_MATERIAL_SHADER_ID = 'forgeax::pbr-skin' as const;
export const SKIN_UNCOVERED_GBUFFER_ENTRY = 'fs_gbuffer_uncovered' as const;
export const SHADOW_CASTER_SHADER_ID = 'forgeax::default-shadow-caster' as const;

export const isStandardGBufferEntry = (entry: string | null | undefined): boolean =>
  entry === 'fs_gbuffer' ||
  entry === 'fs_gbuffer_compact' ||
  entry === SKIN_UNCOVERED_GBUFFER_ENTRY;

const AUTHORED_STANDARD_ID_RE = /::(?:standard|pbr-skin)(?:-|$)/;

export const isStandardPbrSkinMaterialShader = (shaderId: string | undefined): boolean =>
  shaderId === SKIN_MATERIAL_SHADER_ID ||
  shaderId === 'forgeax::default-standard-pbr-skin' ||
  (shaderId !== undefined && /::pbr-skin(?:-|$)/.test(shaderId));

const SHADOW_CASTER_VARIANTS = Array.from(
  { length: 32 },
  (_, flags) =>
    `ALPHA_MASK=${(flags & 8) !== 0}` +
    `+GPU_DRIVEN_SCENE_INDEX_AVAILABLE=${(flags & 4) !== 0}` +
    '+GPU_DRIVEN_SCENE_INDEX_EXPLICIT=false' +
    `+SKINNING_DISABLED=${(flags & 2) === 0}` +
    `+STORAGE_BUFFER_AVAILABLE=${(flags & 1) !== 0}` +
    ((flags & 16) !== 0 ? '+VERTEX_COLOR_AVAILABLE=true' : ''),
);

export const shadowCasterVariantSet = (
  storageBuffer: boolean,
  skinned: boolean,
  gpuDrivenSceneIndex = false,
  alphaMask = false,
  vertexColorAvailable = false,
): string =>
  SHADOW_CASTER_VARIANTS[
    Number(storageBuffer) |
      (Number(skinned) << 1) |
      (Number(gpuDrivenSceneIndex) << 2) |
      (Number(alphaMask) << 3) |
      (Number(vertexColorAvailable) << 4)
  ] as string;

export const isStandardPbrMaterialShader = (shaderId: string | undefined): boolean =>
  shaderId === 'forgeax::default-standard-pbr' ||
  shaderId === SKIN_MATERIAL_SHADER_ID ||
  shaderId === 'forgeax::default-standard-pbr-skin' ||
  (shaderId !== undefined && AUTHORED_STANDARD_ID_RE.test(shaderId));

export const isCanonicalStandardPbrMaterialShader = (shaderId: string | undefined): boolean =>
  shaderId === 'forgeax::default-standard-pbr' ||
  shaderId === SKIN_MATERIAL_SHADER_ID ||
  shaderId === 'forgeax::default-standard-pbr-skin';

export function buildPbrSkinLayouts(
  device: PbrPipelineDevice,
  caps: PbrCaps,
  pbr: PbrPipelineLayoutBundle,
): PbrPipelineLayoutBundle {
  const skinMeshArrayBgl = createBglOrThrow(
    device,
    buildBindGroupLayoutDescriptor(BGL_ONLY_SPEC_STUB, { kind: 'pbr-skin-mesh-array', caps }),
  );
  return buildMeshLayoutBundle(
    device,
    caps.storageBuffer,
    'pbr-skin-pl',
    'pbr-skin-probe-pl',
    pbr.viewBgl,
    pbr.materialBgl,
    skinMeshArrayBgl,
    pbr.instancesBgl,
    pbr.probeInstancesBgl,
  );
}

export function buildGpuDrivenPbrInstancesBindGroupLayout(
  device: PbrPipelineDevice,
  caps: PbrCaps,
): BindGroupLayout {
  if (!caps.storageBuffer)
    throw new Error('GPU-driven PBR instances layout requires storage-buffer capability');
  const descriptor = buildBindGroupLayoutDescriptor(BGL_ONLY_SPEC_STUB, {
    kind: 'pbr-gpu-driven-instances',
    caps,
  });
  const layout = createBglOrThrow(device, descriptor);
  retainRasterWindowFamily(layout, descriptor.entries);
  return layout;
}

export function buildSurfaceDirectInstancesBindGroupLayout(
  device: PbrPipelineDevice,
  caps: PbrCaps,
): BindGroupLayout {
  if (!caps.storageBuffer)
    throw new Error('Direct Surface instances layout requires storage-buffer capability');
  return createBglOrThrow(
    device,
    buildBindGroupLayoutDescriptor(BGL_ONLY_SPEC_STUB, {
      kind: 'pbr-surface-direct-instances',
      caps,
    }),
  );
}

function sceneDirectInstancesLayoutDescriptor(
  caps: PbrCaps | undefined,
): BindGroupLayoutDescriptorOutput {
  return caps?.storageBuffer === false
    ? {
        label: 'pbr-scene-direct-texture-instances-bgl',
        entries: [0, 6, 7].map((b) => bglTex(b, STAGE_V, 'uint', '2d', false)),
      }
    : {
        label: 'pbr-scene-direct-instances-bgl',
        entries: [0, 6, 9].map((b) => bglBuf(b, STAGE_V, 'read-only-storage', false)),
      };
}

export const buildSceneDirectInstancesBindGroupLayout = (
  device: PbrPipelineDevice,
  caps: PbrCaps,
): BindGroupLayout =>
  createBglOrThrow(
    device,
    buildBindGroupLayoutDescriptor(BGL_ONLY_SPEC_STUB, {
      kind: 'pbr-scene-direct-instances',
      caps,
    }),
  );

export const buildSceneTablePipelineLayout = (
  device: PbrPipelineDevice,
  label: string,
  pbr: PbrPipelineLayoutBundle,
  primitive: BindGroupLayout,
  instances: BindGroupLayout,
): PipelineLayout =>
  createLayoutOrThrow(device, label, [pbr.viewBgl, pbr.materialBgl, primitive, instances]);

export const gpuDrivenPrimitiveLayoutEntries = (skin: boolean): GPUBindGroupLayoutEntry[] =>
  skin ? skinMeshArrayLayoutDescriptor({ storageBuffer: true }).entries.slice(1) : [];

export const buildGpuDrivenPrimitiveBindGroupLayout = (
  device: PbrPipelineDevice,
  skin: boolean,
): BindGroupLayout =>
  createBglOrThrow(device, {
    label: skin ? 'gpu-scene-skin-primitive' : 'gpu-scene-primitive',
    entries: gpuDrivenPrimitiveLayoutEntries(skin),
  });

export const createPbrSkinMeshBindGroupEntries = (
  meshBuffer: Buffer,
  meshSize: number,
  task: SkinTaskBinding,
): BindGroupEntry[] => [
  bgBuf(0, meshBuffer, 0, meshSize),
  bgBuf(1, task.data, 0, task.dataSize),
  bgBuf(2, task.auxiliary, 0, task.auxiliarySize),
];

export function pbrSkinMeshDynamicOffsets(
  meshOffset: number,
  task: SkinTaskBinding,
  storageBuffer: boolean,
  output: number[] = [],
): readonly number[] {
  output[0] = meshOffset;
  if (storageBuffer) {
    output[1] = task.auxiliaryOffset;
    output.length = 2;
  } else {
    output[1] = task.dataOffset;
    output[2] = task.auxiliaryOffset;
    output.length = 3;
  }
  return output;
}

export const buildUnlitMaterialBgl = (device: PbrPipelineDevice): BindGroupLayout =>
  createBglOrThrow(
    device,
    buildBindGroupLayoutDescriptor(BGL_ONLY_SPEC_STUB, { kind: 'unlit-material' }),
  );

export interface UnlitMaterialBindGroupEntryInputs {
  readonly materialUniform: Buffer;
  readonly materialOffset: number;
  readonly materialSize: number;
  readonly defaultSampler: Sampler;
  readonly baseColorView: TextureView;
  readonly defaultWhiteView: TextureView;
}

export const buildUnlitMaterialBindGroupEntries = (
  inputs: UnlitMaterialBindGroupEntryInputs,
): BindGroupEntry[] => [
  bgBuf(0, inputs.materialUniform, inputs.materialOffset, inputs.materialSize),
  bgSamp(1, inputs.defaultSampler),
  bgView(2, inputs.baseColorView),
  bgSamp(3, inputs.defaultSampler),
  bgView(4, inputs.defaultWhiteView),
  bgSamp(5, inputs.defaultSampler),
  bgView(6, inputs.defaultWhiteView),
];

export type { BindGroup };

export const SPRITE_PASS_PER_INSTANCE_REGION_VARIANT_SET = '';

export type BglKind =
  | 'pbr-view'
  | 'pbr-material-merged'
  | 'pbr-mesh-array'
  | 'pbr-instances'
  | 'pbr-gpu-driven-instances'
  | 'pbr-surface-direct-instances'
  | 'pbr-scene-direct-instances'
  | 'pbr-skin-mesh-array'
  | 'unlit-material'
  | 'hdrp-7-slot'
  | 'fullscreen-post'
  | 'fullscreen-post-with-params'
  | 'fullscreen-post-with-scene-depth'
  | 'fullscreen-post-with-scene-depth-msaa'
  | 'fullscreen-post-with-paired-msaa';

export interface BindGroupLayoutDescriptorOutput {
  readonly label: string | undefined;
  readonly entries: GPUBindGroupLayoutEntry[];
}

const meshWindowBinding = (storageBuffer: boolean): GPUBindGroupLayoutEntry =>
  bglBuf(0, STAGE_VF, storageBuffer ? 'read-only-storage' : 'uniform', true);

export const createHdrpBindGroupLayoutDescriptor = (
  storageBuffer = true,
): BindGroupLayoutDescriptorOutput => ({
  label: 'hdrp-unified-bgl-group2',
  entries: [meshWindowBinding(storageBuffer)],
});

function resolveMaterialParamSchema(
  spec: PipelineSpec,
  options: { registry?: ShaderCatalog; materialParamSchema?: readonly ParamSchemaEntry[] },
): readonly ParamSchemaEntry[] | undefined {
  if (options.materialParamSchema !== undefined) return options.materialParamSchema;
  const lookup = options.registry?.findMaterialArtifact(spec.shader.id);
  return lookup?.ok ? lookup.value.paramSchema : undefined;
}

export function skinMeshArrayLayoutDescriptor(
  optionCaps: PbrCaps | undefined,
): BindGroupLayoutDescriptorOutput {
  const storageBuffer = optionCaps?.storageBuffer ?? true;
  return {
    label: 'pbr-skin-mesh-array-bgl',
    entries: [
      meshWindowBinding(storageBuffer),
      bglBuf(1, STAGE_V, storageBuffer ? 'read-only-storage' : 'uniform', !storageBuffer),
      bglBuf(2, STAGE_V, 'uniform', true),
    ],
  };
}

function gpuDrivenInstancesDescriptor(storageBuffer: boolean): BindGroupLayoutDescriptorOutput {
  const buf: GPUBufferBindingType = storageBuffer ? 'read-only-storage' : 'uniform';
  const specs: readonly [number, number, GPUBufferBindingType][] = [
    [0, STAGE_V, buf],
    [1, STAGE_F, buf],
    [2, STAGE_V, buf],
    [3, STAGE_F, buf],
    [4, STAGE_F, buf],
    [5, STAGE_F, 'uniform'],
    [6, STAGE_V, buf],
    [7, STAGE_V, buf],
    [8, STAGE_V, buf],
    [9, STAGE_V, buf],
  ];
  return {
    label: 'pbr-gpu-driven-instances-bgl',
    entries: specs.map(([b, vis, t]) => bglBuf(b, vis, t, false)),
  };
}

function fullscreenPostLayoutDescriptor(
  spec: PipelineSpec,
  kind:
    | 'fullscreen-post'
    | 'fullscreen-post-with-params'
    | 'fullscreen-post-with-scene-depth'
    | 'fullscreen-post-with-scene-depth-msaa'
    | 'fullscreen-post-with-paired-msaa',
): BindGroupLayoutDescriptorOutput {
  const entries = buildFullscreenPostInputEntries(
    spec,
    kind === 'fullscreen-post-with-paired-msaa',
  );
  if (kind !== 'fullscreen-post') entries.push(bglBuf(2, STAGE_F, 'uniform'));
  if (kind !== 'fullscreen-post' && kind !== 'fullscreen-post-with-params') {
    entries.push(
      bglTex(
        3,
        STAGE_F,
        'depth',
        '2d',
        kind === 'fullscreen-post-with-scene-depth' ? undefined : true,
      ),
      bglSamp(4, STAGE_F, 'non-filtering'),
    );
  }
  return { label: `${kind}-bgl`, entries };
}

export function buildBindGroupLayoutDescriptor(
  spec: PipelineSpec,
  options: {
    kind: BglKind;
    registry?: ShaderCatalog;
    caps?: PbrCaps;
    materialParamSchema?: readonly ParamSchemaEntry[];
  },
): BindGroupLayoutDescriptorOutput {
  const caps = options.caps ?? { storageBuffer: true };
  switch (options.kind) {
    case 'pbr-view':
      return { label: 'pbr-view-bgl', entries: buildPbrViewBglEntries(caps) };
    case 'pbr-mesh-array':
    case 'hdrp-7-slot':
      return {
        label: options.kind === 'hdrp-7-slot' ? 'hdrp-unified-bgl-group2' : 'pbr-mesh-array-bgl',
        entries: [meshWindowBinding(caps.storageBuffer)],
      };
    case 'pbr-instances': {
      const buf: GPUBufferBindingType = caps.storageBuffer ? 'read-only-storage' : 'uniform';
      return {
        label: caps.probeBlend === true ? 'pbr-probe-instances-bgl' : 'pbr-instances-bgl',
        entries: [
          bglBuf(0, STAGE_VF, buf, false),
          ...(caps.probeBlend === true ? [bglBuf(1, STAGE_F, buf, true)] : []),
        ],
      };
    }
    case 'pbr-gpu-driven-instances':
      return gpuDrivenInstancesDescriptor(caps.storageBuffer);
    case 'pbr-surface-direct-instances':
      return {
        label: 'pbr-surface-direct-instances-bgl',
        entries: [
          bglBuf(0, STAGE_V, 'read-only-storage', false),
          bglBuf(1, STAGE_F, 'read-only-storage', true),
          bglBuf(3, STAGE_F, 'read-only-storage', false),
          bglBuf(4, STAGE_F, 'read-only-storage', false),
          bglBuf(5, STAGE_F, 'uniform', false),
          bglBuf(6, STAGE_V, 'uniform', false),
        ],
      };
    case 'pbr-scene-direct-instances':
      return sceneDirectInstancesLayoutDescriptor(options.caps);
    case 'pbr-skin-mesh-array':
      return skinMeshArrayLayoutDescriptor(options.caps);
    case 'pbr-material-merged':
      return materialMergedLayoutDescriptor(spec, options);
    case 'unlit-material':
      return {
        label: 'unlit-material-bgl',
        entries: buildPbrMaterialUserRegionEntries(resolveMaterialParamSchema(spec, options)),
      };
    case 'fullscreen-post':
    case 'fullscreen-post-with-params':
    case 'fullscreen-post-with-scene-depth':
    case 'fullscreen-post-with-scene-depth-msaa':
    case 'fullscreen-post-with-paired-msaa':
      return fullscreenPostLayoutDescriptor(spec, options.kind);
  }
}

const DEPTH_TEXTURE_FORMATS = new Set<GPUTextureFormat>([
  'depth32float',
  'depth24plus',
  'depth32float-stencil8',
  'depth24plus-stencil8',
  'depth16unorm',
]);

function buildFullscreenPostInputEntries(
  spec: PipelineSpec,
  multisampled: boolean,
): GPUBindGroupLayoutEntry[] {
  const inputFormat = spec.attachments.depthFormat ?? spec.attachments.colorFormats[0];
  const sampleType: GPUTextureSampleType = multisampled
    ? 'unfilterable-float'
    : inputFormat !== undefined && DEPTH_TEXTURE_FORMATS.has(inputFormat)
      ? 'depth'
      : inputFormat === 'r32float'
        ? 'unfilterable-float'
        : 'float';
  return [
    bglTex(0, STAGE_F, sampleType, '2d', multisampled ? true : undefined),
    bglSamp(1, STAGE_F, sampleType === 'depth' ? 'comparison' : 'filtering'),
  ];
}

export function materialUsesLitSceneInputs(
  registry: ShaderCatalog | undefined,
  id: string | undefined,
): boolean {
  if (registry === undefined || id === undefined) return false;
  const artifact = registry.findMaterialArtifact(id);
  return artifact.ok && artifact.value.receipt?.bindings === 'render-lit-material-and-scene-depth';
}

function materialMergedLayoutDescriptor(
  spec: PipelineSpec,
  options: Parameters<typeof buildBindGroupLayoutDescriptor>[1],
): BindGroupLayoutDescriptorOutput {
  if (materialUsesLitSceneInputs(options.registry, spec.shader.id)) {
    const schema = resolveMaterialParamSchema(spec, options);
    const user =
      (schema?.length ?? 0) === 0 ? [] : buildPbrMaterialUserRegionEntries(schema, [], [], true);
    return {
      label: 'lit-material-skylight-bgl',
      entries: [
        ...user,
        ...appendInjection(user, 'ibl').map((entry) => ({ ...entry, visibility: STAGE_VF })),
      ],
    };
  }
  const resolvedSchema = resolveMaterialParamSchema(spec, options);
  const singleLayerMedium = materialUsesSurfaceSceneInputs(options.registry, spec.shader.id);
  const effectiveSchema = resolvedSchema ?? STANDARD_PIPELINE_PARAM_SCHEMA;
  const physicalFields = physicalTextureFields(effectiveSchema);
  const canonical = isCanonicalStandardPbrMaterialShader(spec.shader.id);
  const userRegionSchema = canonical
    ? STANDARD_PIPELINE_PARAM_SCHEMA.map(
        (field) =>
          effectiveSchema.find(
            (entry) =>
              entry.name === field.name &&
              entry.type === field.type &&
              entry.type.startsWith('texture'),
          ) ?? field,
      )
    : effectiveSchema;
  const userRegion = buildPbrMaterialUserRegionEntries(
    userRegionSchema,
    [],
    isStandardPbrMaterialShader(spec.shader.id) || spec.shader.id === SHADOW_CASTER_SHADER_ID
      ? ['displacementTexture']
      : [],
  );
  const afterIbl = [...userRegion, ...appendInjection(userRegion, 'ibl')];
  const materialBindings = sharedMaterialBindingDeclarations(options.registry, spec.shader.id);
  const engineRegion =
    options.caps?.transmissionBackdrop === false &&
    !singleLayerMedium &&
    !programDeclaresTransmissionBackdrop(materialBindings, userRegion.length)
      ? afterIbl
      : [...afterIbl, ...appendInjection(afterIbl, 'transmission')];
  const afterSurfaceMedium = singleLayerMedium
    ? [...engineRegion, ...appendSingleLayerMediumInjection(engineRegion)]
    : engineRegion;
  const entries = [...afterSurfaceMedium, ...appendTextureInjection(effectiveSchema)];
  if (options.caps?.storageBuffer ?? true)
    entries.push(bglBuf(46, STAGE_VF, 'read-only-storage', false));
  if (
    materialUsesDirectDfgLut(effectiveSchema) &&
    !canonical &&
    materialBindings?.includes(STANDARD_DIRECT_DFG_LUT_BINDING) !== false
  )
    entries.push(bglTex(STANDARD_DIRECT_DFG_LUT_BINDING, STAGE_F, 'float', '2d'));
  const excluded = omittedStandardMaterialBindings(
    [
      ...derive(userRegionSchema.filter((field) => !physicalFields.includes(field.name)))
        .textureFieldNames,
    ],
    options.caps?.transmissionBackdrop !== false || singleLayerMedium,
    isStandardPbrMaterialShader(spec.shader.id),
    canonical,
    materialBindings,
    userRegion.length,
  );
  return {
    label: 'pbr-material-skylight-bgl',
    entries: entries.filter((entry) => !excluded.has(entry.binding)),
  };
}
