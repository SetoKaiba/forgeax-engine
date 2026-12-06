import type { Result, RhiDevice, ShaderModule } from '@forgeax/engine-rhi';
import { RhiError } from '@forgeax/engine-rhi';
import {
  findVariantByDefines,
  findVariantByKey,
  isShaderTemplateManifestRow,
  type MaterialShaderManifestEntry,
  type MaterialShaderManifestVariant,
  manifestShaderSource,
  materialShaderAxes,
  materialShaderPreparedSourceRows,
  materialShaderSource,
  materialShaderSourceEquals,
  prepareMaterialShaderTemplateVariant,
  type ShaderCatalog,
  shaderTemplateVariantEntry,
} from '@forgeax/engine-shader';
import {
  type ManifestEntry,
  type ShaderReflection,
  type ShaderSource,
  shaderSourceDescriptor,
} from '@forgeax/engine-types';
import { atmosphereAvailable, directionalPcssCapable } from '../environment/capability';
import { postProcessShaderModuleLabel } from '../fullscreen-post-process-pass';
import type { GpuDrivenPbrPrograms } from '../gpu-driven/pbr-program';
import { publishIblProgramDeclarations } from '../ibl/IblPipelineCache';
import type { DeviceScope } from '../lifecycle';
import { assertStorageBufferCap } from '../light-buffer-layout';
import { SKIN_MATERIAL_SHADER_ID } from '../pbr-pipeline';
import {
  DEFERRED_CAPSULE_SHADOW_FEATURE,
  DEFERRED_PCF_LIGHTING_FEATURE,
  DEFERRED_SCREEN_AO_FEATURE,
  type StandardSceneShaderSources,
} from '../pipeline/standard-deferred-lighting';
import { POINTS_LINES_MATERIAL_SHADER_ID } from '../points-lines/record';
import { deriveExtendedLightingCapability } from '../prepare/extended-lighting/resources';
import type { AtmosphereShaderSources } from '../render-contract';
import {
  invokeDeviceCreateShaderModule,
  prepareLowLimitMaterialShaderEntry,
  type SeedShaderModule,
} from './material-shader-policy';
import type { FullscreenProgramRequirement } from './render-feature-post-processes';
import { runShimStep } from './renderer-helpers';
import { STANDARD_PBR_REQUIRED_SAMPLED_TEXTURES, selectBootVariant } from './shader-prewarm-policy';
import {
  ATMOSPHERE_SHADER_STAGES,
  declareUtilityShader,
  prepareUtilityShaders,
} from './utility-shader-prewarm';

export type AsyncCreateShaderModule = (
  device: RhiDevice,
  desc: { code: string; label?: string | undefined },
) => Promise<Result<ShaderModule, RhiError>>;

export type CompileShaderModule = (
  code: string | ShaderSource,
  label: string,
  expected: string,
  hint: string,
) => Promise<ShaderModule>;

export interface EngineShaderModules {
  readonly pbr: ShaderModule | null;
  readonly unlit: ShaderModule | null;
  readonly sprite: ShaderModule | null;
  readonly spriteLit: ShaderModule | null;
  fxaa: ShaderModule | null;
  skybox: ShaderModule | null;
  bloomHorizontal: ShaderModule | null;
  bloomVertical: ShaderModule | null;
  bloomComposite: ShaderModule | null;
  ssao: ShaderModule | null;
  readonly ssaoSource?: string | undefined;
  readonly gpuDrivenPbrPrograms: GpuDrivenPbrPrograms;
  readonly fullscreenOnDemand?: Pick<
    ResolvedEngineManifestEntries,
    'fxaa' | 'skybox' | 'bloomHorizontal' | 'bloomVertical' | 'bloomComposite' | 'ssao'
  >;
}

export const emptyEngineShaderModules = (): EngineShaderModules => ({
  pbr: null,
  unlit: null,
  sprite: null,
  spriteLit: null,
  fxaa: null,
  skybox: null,
  bloomHorizontal: null,
  bloomVertical: null,
  bloomComposite: null,
  ssao: null,
  gpuDrivenPbrPrograms: new Map(),
});

export interface ReadyDeviceCapabilities {
  readonly storageBuffer: boolean;
  readonly webgl2Downlevel: boolean;
  readonly extendedLighting: boolean;
  readonly atmosphere: boolean;
  readonly directionalPcss: boolean;
  readonly projector: boolean;
}

export function deriveReadyDeviceCapabilities(device: RhiDevice): ReadyDeviceCapabilities {
  const capValue = device.limits.maxStorageBuffersPerShaderStage;
  const webgl2Downlevel = device.caps.backendKind === 'wgpu-webgl2';
  let storageBuffer = !webgl2Downlevel && device.caps.storageBuffer;
  if (typeof capValue === 'number') {
    const capCheck = assertStorageBufferCap(capValue);
    storageBuffer = capCheck.ok && !webgl2Downlevel && device.caps.storageBuffer && capCheck.value;
  }
  return {
    storageBuffer,
    webgl2Downlevel,
    extendedLighting: deriveExtendedLightingCapability(device).admitted,
    atmosphere: atmosphereAvailable(storageBuffer, device.limits.maxSampledTexturesPerShaderStage),
    directionalPcss: directionalPcssCapable(device.caps.backendKind),
    projector:
      (device.limits.maxSampledTexturesPerShaderStage ?? 0) >=
      STANDARD_PBR_REQUIRED_SAMPLED_TEXTURES,
  };
}

export const createShaderModuleResult = (
  device: RhiDevice,
  asyncCreateShaderModule: AsyncCreateShaderModule | undefined,
  code: string | ShaderSource,
  label: string,
  expected: string,
  hint: string,
): Promise<Result<ShaderModule, RhiError>> =>
  runShimStep(
    () =>
      asyncCreateShaderModule
        ? asyncCreateShaderModule(device, shaderSourceDescriptor(code, label))
        : invokeDeviceCreateShaderModule(device, shaderSourceDescriptor(code, label)),
    'shader-compile-failed',
    expected,
    hint,
  );

export async function compileShaderModule(
  device: RhiDevice,
  asyncCreateShaderModule: AsyncCreateShaderModule | undefined,
  code: string | ShaderSource,
  label: string,
  expected: string,
  hint: string,
): Promise<ShaderModule> {
  const result = await createShaderModuleResult(
    device,
    asyncCreateShaderModule,
    code,
    label,
    expected,
    hint,
  );
  if (!result.ok) throw result.error;
  return result.value;
}

export const compileManifestModule = (
  compile: CompileShaderModule,
  entry: ManifestEntry | undefined,
  label: string,
): Promise<ShaderModule | null> =>
  entry === undefined
    ? Promise.resolve(null)
    : compile(
        entry.wgsl,
        label,
        `${label} shader module compiled`,
        `inspect manifest ${label} entry composed wgsl; check device.features`,
      );

export const findMaterialShaderEntry = (
  registry: ShaderCatalog,
  identifier: string,
): MaterialShaderManifestEntry | undefined =>
  [...registry.materialShaderManifestEntries()].find((entry) => entry.identifier === identifier);

export function findEngineManifestEntry(
  registry: ShaderCatalog,
  manifestEntries: readonly ManifestEntry[],
  identifier: string,
): ManifestEntry | undefined {
  const named = manifestEntries.find(
    (entry) => entry.identifier === identifier && isShaderTemplateManifestRow(entry),
  );
  if (named !== undefined) return named;
  const materialEntry = findMaterialShaderEntry(registry, identifier);
  if (materialEntry === undefined) return undefined;
  return (
    manifestEntries.find((entry) => entry.wgsl === materialEntry.composedWgsl) ?? {
      hash: `engine:${identifier}`,
      wgsl: materialEntry.composedWgsl,
      glsl: undefined,
      bindings: '',
    }
  );
}

export interface EngineManifestEntries {
  pbr?: ManifestEntry | undefined;
  pbrSkin?: ManifestEntry | undefined;
  unlit?: ManifestEntry | undefined;
  shadowCaster?: ManifestEntry | undefined;
  tonemap?: ManifestEntry | undefined;
  motionBlur?: ManifestEntry | undefined;
  taaResolve?: ManifestEntry | undefined;
  spriteLit?: ManifestEntry | undefined;
  sprite?: ManifestEntry | undefined;
  iblEquirect?: ManifestEntry | undefined;
  iblPrefilter?: ManifestEntry | undefined;
  iblBrdfLut?: ManifestEntry | undefined;
  probeBackground?: ManifestEntry | undefined;
  fxaa?: ManifestEntry | undefined;
  skybox?: ManifestEntry | undefined;
  bloomHorizontal?: ManifestEntry | undefined;
  bloomVertical?: ManifestEntry | undefined;
  bloomComposite?: ManifestEntry | undefined;
  ssao?: ManifestEntry | undefined;
  gtaoCompute?: ManifestEntry | undefined;
}

export interface ResolvedEngineManifestEntries extends EngineManifestEntries {
  pbr: ManifestEntry;
  unlit: ManifestEntry;
  tonemap: ManifestEntry;
}

type MarkerRole = Exclude<keyof EngineManifestEntries, 'pbrSkin' | 'shadowCaster'>;

const WGSL_ROLE_MARKERS: readonly (readonly [string, MarkerRole | 'iblIrradiance'])[] = [
  ['irradianceConvolve_fs', 'iblIrradiance'],
  ['TonemapParams', 'tonemap'],
  ['MotionBlurParams', 'motionBlur'],
  ['fs_taa_resolve', 'taaResolve'],
  ['spriteLitShadeAccum', 'spriteLit'],
  ['pivotAndSize', 'sprite'],
  ['equirectToCube_fs', 'iblEquirect'],
  ['prefilterEnv_fs', 'iblPrefilter'],
  ['brdfLutBake_fs', 'iblBrdfLut'],
  ['probe_background_fs', 'probeBackground'],
  ['f_schlick', 'pbr'],
  ['rgb2luma', 'fxaa'],
  ['skybox_fs', 'skybox'],
  ['BloomHorizontalParams', 'bloomHorizontal'],
  ['BloomVerticalParams', 'bloomVertical'],
  ['BloomCompositeParams', 'bloomComposite'],
  ['cs_gtao_calc', 'gtaoCompute'],
  ['fs_ssao_calc', 'ssao'],
];

const markerRoleOf = (wgsl: string): MarkerRole | 'iblIrradiance' =>
  WGSL_ROLE_MARKERS.find(([marker]) => wgsl.includes(marker))?.[1] ?? 'unlit';

function classifyEngineManifestEntries(
  registry: ShaderCatalog,
  manifestEntries: readonly ManifestEntry[],
): EngineManifestEntries {
  const find = (id: string) => findEngineManifestEntry(registry, manifestEntries, id);
  const found: EngineManifestEntries = {
    pbr: find('forgeax::default-standard-pbr'),
    pbrSkin: find(SKIN_MATERIAL_SHADER_ID) ?? find('forgeax::default-standard-pbr-skin'),
    unlit: find('forgeax::default-unlit'),
    shadowCaster: find('forgeax::default-shadow-caster'),
  };
  for (const entry of manifestEntries) {
    const role =
      entry.role ?? (isShaderTemplateManifestRow(entry) ? undefined : markerRoleOf(entry.wgsl));
    if (role !== undefined && role !== 'iblIrradiance') found[role] ??= entry;
  }
  return found;
}

const shaderCompileErr = (expected: string, hint: string) =>
  new RhiError({ code: 'shader-compile-failed', expected, hint });

function requireEngineTriple(
  found: EngineManifestEntries,
  backendKind: RhiDevice['caps']['backendKind'],
): ResolvedEngineManifestEntries {
  if (backendKind === 'null') {
    found.pbr ??= { hash: 'null-pbr', wgsl: '', glsl: '', bindings: '' };
    found.unlit ??= { hash: 'null-unlit', wgsl: '', glsl: '', bindings: '' };
    found.tonemap ??= { hash: 'null-tonemap', wgsl: '', glsl: '', bindings: '' };
  }
  const { pbr, unlit, tonemap } = found;
  if (pbr === undefined || unlit === undefined || tonemap === undefined) {
    throw shaderCompileErr(
      'manifest entries include pbr.wgsl + unlit.wgsl + tonemap.wgsl (engine SSOT triple)',
      'publish a shader manifest containing pbr.wgsl, unlit.wgsl, and tonemap.wgsl',
    );
  }
  return { ...found, pbr, unlit, tonemap };
}

type VariantDefines = MaterialShaderManifestVariant['defines'];
const axisAbsentOr = (defines: VariantDefines, axis: string, value: boolean): boolean =>
  !(axis in defines) || defines[axis] === value;

const BOOT_VARIANT_FALSE_DEFAULTS: Readonly<Record<string, boolean>> = {
  WATER_WAVES_AVAILABLE: false,
  WATER_INFO_RGBA16: false,
  COVERAGE_ONLY: false,
  VISIBLE_SURFACE_AVAILABLE: false,
  ALPHA_MASK: false,
  DIRECTIONAL_SHADOW_SIMPLE: false,
  LEAN_LIGHTING: false,
  STANDARD_LEAN_INPUTS: false,
  GPU_DRIVEN_SCENE_INDEX_AVAILABLE: false,
  GPU_SCENE_DIRECT: false,
  PROBE_BLEND_AVAILABLE: false,
  CLUSTER_FORWARD_AVAILABLE: false,
  VERTEX_COLOR_AVAILABLE: false,
  REFLECTION_FALLBACK_AVAILABLE: false,
  SKINNING_DISABLED: true,
};

function variantWgslByIdentifier(
  registry: ShaderCatalog,
  caps: ReadyDeviceCapabilities,
  storageFallback = false,
): ReadonlyMap<string, MaterialShaderManifestVariant> {
  const wgslById = new Map<string, MaterialShaderManifestVariant>();
  const constraints: Readonly<Record<string, boolean>> = {
    ...BOOT_VARIANT_FALSE_DEFAULTS,
    STORAGE_BUFFER_AVAILABLE: storageFallback ? false : caps.storageBuffer,
    ATMOSPHERE_AVAILABLE: storageFallback ? false : caps.atmosphere,
    DIRECTIONAL_PCSS_AVAILABLE: caps.directionalPcss,
    PROJECTOR_AVAILABLE: caps.projector,
    ...(storageFallback
      ? {}
      : { EXTENDED_LIGHTING_AVAILABLE: caps.extendedLighting, TRANSMISSION_AVAILABLE: false }),
  };
  const requests = Object.entries(constraints);
  for (const materialEntry of registry.materialShaderManifestEntries()) {
    if (!BOOT_MATERIAL_IDENTIFIERS.has(materialEntry.identifier)) continue;
    let exact: MaterialShaderManifestVariant | undefined;
    if (isShaderTemplateManifestRow(materialEntry)) {
      const axes = new Set(materialShaderAxes(materialEntry));
      if (!axes.has('STORAGE_BUFFER_AVAILABLE')) continue;
      exact = findVariantByDefines(
        materialEntry,
        Object.fromEntries(requests.filter(([axis]) => axes.has(axis))),
      );
    } else {
      exact = materialEntry.variants.find(
        ({ defines }) =>
          defines.STORAGE_BUFFER_AVAILABLE === constraints.STORAGE_BUFFER_AVAILABLE &&
          requests.every(([axis, value]) => axisAbsentOr(defines, axis, value)),
      );
    }
    const variant =
      exact === undefined ? undefined : findVariantByKey(materialEntry, exact.definesKey);
    if (variant !== undefined) wgslById.set(materialEntry.identifier, variant);
  }
  return wgslById;
}

const BOOT_MATERIAL_IDENTIFIERS = new Set([
  'forgeax::default-standard-pbr',
  SKIN_MATERIAL_SHADER_ID,
  'forgeax::default-standard-pbr-skin',
  'forgeax::default-unlit',
  'forgeax::default-shadow-caster',
  'forgeax::sprite',
  'forgeax::sprite-lit',
]);

function patchEntry(
  entry: ManifestEntry,
  wgslById: ReadonlyMap<string, MaterialShaderManifestVariant>,
  identifier: string,
): ManifestEntry {
  const variant = wgslById.get(identifier);
  return variant === undefined
    ? entry
    : (shaderTemplateVariantEntry(entry, variant) ?? { ...entry, wgsl: variant.composedWgsl });
}

const SURFACE_VARIANT_ROLES = [
  ['unlit', 'forgeax::default-unlit'],
  ['shadowCaster', 'forgeax::default-shadow-caster'],
  ['sprite', 'forgeax::sprite'],
  ['spriteLit', 'forgeax::sprite-lit'],
] as const;

function applySurfaceVariants(
  entries: ResolvedEngineManifestEntries,
  wgslById: ReadonlyMap<string, MaterialShaderManifestVariant>,
): void {
  for (const [role, id] of SURFACE_VARIANT_ROLES) {
    const entry = entries[role];
    if (entry !== undefined) entries[role] = patchEntry(entry, wgslById, id);
  }
}

const hasCloudShadowViewBindings = (wgsl: string): boolean =>
  /@group\(0\)\s*@binding\((?:16|17)\)\s/.test(wgsl);

function selectCloudShadowCompatibleEntry(
  entry: ManifestEntry,
  materialEntry: MaterialShaderManifestEntry | undefined,
  projectorAvailable: boolean,
): ManifestEntry {
  if (projectorAvailable || !hasCloudShadowViewBindings(entry.wgsl)) return entry;
  const fallback = materialEntry?.variants.find(
    (variant) =>
      variant.defines.GPU_DRIVEN_SCENE_INDEX_AVAILABLE !== true &&
      axisAbsentOr(variant.defines, 'PROJECTOR_AVAILABLE', false) &&
      !hasCloudShadowViewBindings(variant.composedWgsl),
  );
  return fallback === undefined ? entry : { ...entry, wgsl: fallback.composedWgsl };
}

function applyRuntimeVariants(
  registry: ShaderCatalog,
  entries: ResolvedEngineManifestEntries,
  caps: ReadyDeviceCapabilities,
): void {
  const wgslById = variantWgslByIdentifier(registry, caps);
  entries.pbr = selectCloudShadowCompatibleEntry(
    patchEntry(entries.pbr, wgslById, 'forgeax::default-standard-pbr'),
    findMaterialShaderEntry(registry, 'forgeax::default-standard-pbr'),
    caps.projector,
  );
  if (entries.pbrSkin !== undefined) {
    const skinMaterialEntry = [...registry.materialShaderManifestEntries()].find(
      (e) =>
        e.identifier === SKIN_MATERIAL_SHADER_ID ||
        e.identifier === 'forgeax::default-standard-pbr-skin',
    );
    entries.pbrSkin = selectCloudShadowCompatibleEntry(
      patchEntry(
        patchEntry(entries.pbrSkin, wgslById, SKIN_MATERIAL_SHADER_ID),
        wgslById,
        'forgeax::default-standard-pbr-skin',
      ),
      skinMaterialEntry,
      caps.projector,
    );
  }
  applySurfaceVariants(entries, wgslById);
}

export function resolveEngineManifestEntries(
  registry: ShaderCatalog,
  manifestEntries: readonly ManifestEntry[],
  backendKind: RhiDevice['caps']['backendKind'],
  caps: ReadyDeviceCapabilities,
  nativeMaterialTemplates = false,
): ResolvedEngineManifestEntries {
  const entries = requireEngineTriple(
    classifyEngineManifestEntries(registry, manifestEntries),
    backendKind,
  );
  if (!caps.storageBuffer) {
    const fallbackById = variantWgslByIdentifier(registry, caps, true);
    entries.pbr = patchEntry(entries.pbr, fallbackById, 'forgeax::default-standard-pbr');
    applySurfaceVariants(entries, fallbackById);
  }
  applyRuntimeVariants(registry, entries, caps);
  const sprite = registry.materialShaderManifestEntry('forgeax::sprite');
  if (
    entries.sprite !== undefined &&
    (!nativeMaterialTemplates || sprite === undefined || !isShaderTemplateManifestRow(sprite))
  ) {
    const regionless = selectBootVariant(findMaterialShaderEntry(registry, 'forgeax::sprite'), {
      PER_INSTANCE_REGION: false,
      STORAGE_BUFFER_AVAILABLE: caps.storageBuffer,
      ATMOSPHERE_AVAILABLE: caps.atmosphere,
    });
    if (regionless !== undefined)
      entries.sprite = { ...entries.sprite, wgsl: regionless.composedWgsl };
  }
  return entries;
}

export function publishIblPrograms(entries: EngineManifestEntries, scope: DeviceScope): void {
  const { iblEquirect, iblPrefilter, iblBrdfLut, probeBackground } = entries;
  if (iblEquirect === undefined || iblPrefilter === undefined || iblBrdfLut === undefined) return;
  publishIblProgramDeclarations(scope, {
    equirectToCube: iblEquirect,
    prefilter: iblPrefilter,
    brdfLut: iblBrdfLut,
    ...(probeBackground === undefined ? {} : { probeBackground }),
  });
}

export async function prewarmPointsLinesProgram(
  registry: ShaderCatalog,
  compile: CompileShaderModule,
  seed: SeedShaderModule,
): Promise<void> {
  const lookup = registry.findMaterialArtifact(POINTS_LINES_MATERIAL_SHADER_ID);
  if (!lookup.ok) return;
  const label = `module-${POINTS_LINES_MATERIAL_SHADER_ID}`;
  const module = await compile(
    lookup.value.source,
    label,
    `engine material shader '${POINTS_LINES_MATERIAL_SHADER_ID}' compiled`,
    `inspect the composed WGSL for '${POINTS_LINES_MATERIAL_SHADER_ID}' and check device.features`,
  );
  seed(label, module, lookup.value.program.sourceReference);
}

export async function prewarmFullscreenPostProcesses(
  postProcesses: readonly FullscreenProgramRequirement[],
  compile: CompileShaderModule,
  seed: SeedShaderModule,
  nativeImmediate: boolean,
): Promise<void> {
  for (const postProcess of postProcesses) {
    if (nativeImmediate && postProcess.rendererOwned === true) continue;
    const label = postProcessShaderModuleLabel(postProcess);
    const module = await compile(
      postProcess.source,
      label,
      `declared fullscreen render feature '${postProcess.identity}' compiled`,
      `inspect the composed WGSL for '${postProcess.identity}' and check device.features`,
    );
    seed(label, module, postProcess.source);
  }
}

type CompileUtilityShader = (
  label: string,
  source: string | ShaderSource,
  context: string,
) => Promise<ShaderModule>;

const STANDARD_COMPANION_PROGRAMS = [
  ['forwardScreenCompose', 'forgeax::engine-forward-screen-compose'],
  ['forwardContact', 'forgeax::engine-forward-contact-shadow'],
  ['decalProject', 'forgeax::engine-decal-project'],
  ['decalApply', 'forgeax::engine-decal-apply'],
  ['subsurface', 'forgeax::engine-subsurface-diffusion'],
] as const;

async function prepareStandardCompanions(
  registry: ShaderCatalog,
  compileUtility: CompileUtilityShader | undefined,
  seed: SeedShaderModule,
  storageBuffer: boolean,
  contractFor: (entry: MaterialShaderManifestEntry) => ManifestEntry['programContract'],
) {
  const sources: Partial<Record<(typeof STANDARD_COMPANION_PROGRAMS)[number][0], ShaderSource>> =
    {};
  let compatible = true;
  let compactDecals = 0;
  for (const [field, identifier] of STANDARD_COMPANION_PROGRAMS) {
    if (!storageBuffer && field === 'subsurface') continue;
    const entry = findMaterialShaderEntry(registry, identifier);
    if (entry === undefined) continue;
    const decal = field === 'decalProject' || field === 'decalApply';
    const contract = contractFor(entry);
    if ((decal || field === 'subsurface') && contract?.gbuffer !== 'standard-gbuffer/2')
      compatible = false;
    if (decal && contract?.compactGbuffer === 'standard-gbuffer/4') compactDecals += 1;
    if (compileUtility === undefined) {
      declareUtilityShader(sources, field, () => materialShaderSource(entry.variants[0] ?? entry));
    } else {
      const source = materialShaderSource(entry.variants[0] ?? entry);
      if (field !== 'subsurface')
        seed(identifier, await compileUtility(identifier, source, 'Decal'), source);
      sources[field] = source;
    }
  }
  return { sources, compatible, compactDecals: compactDecals === 2 };
}

export async function prepareStandardSceneSources(
  registry: ShaderCatalog,
  compileUtility: CompileUtilityShader | undefined,
  seed: SeedShaderModule,
  caps: ReadyDeviceCapabilities,
): Promise<StandardSceneShaderSources | undefined> {
  const deferred = findMaterialShaderEntry(registry, 'forgeax::engine-standard-deferred-lighting');
  const forwardShadow = findMaterialShaderEntry(
    registry,
    'forgeax::engine-forward-directional-shadow',
  );
  const declarations = [...registry.entries()];
  const contractFor = (material: MaterialShaderManifestEntry | undefined) => {
    if (material === undefined) return undefined;
    const declared = declarations.find((entry) => entry.identifier === material.identifier);
    if (declared !== undefined || isShaderTemplateManifestRow(material))
      return declared?.programContract;
    return material.hash === undefined
      ? undefined
      : declarations.find((entry) => entry.hash === material.hash)?.programContract;
  };
  const deferredContract = contractFor(deferred);
  const lutAvailable =
    deferred !== undefined &&
    (isShaderTemplateManifestRow(deferred)
      ? materialShaderAxes(deferred).includes('DIRECT_DFG_LUT_AVAILABLE')
      : deferred.variants.some((v) => v.defines.DIRECT_DFG_LUT_AVAILABLE === true));
  const deferredReflections = new Map<ShaderSource, ShaderReflection>();
  const selectedDeferred = new Map<
    number,
    { readonly variant: MaterialShaderManifestVariant; source?: ShaderSource }
  >();
  const select = (clustered: boolean, directDfgLut = false, features = 0) => {
    const key = Number(clustered) * 2 + Number(directDfgLut) + features * 4;
    const existing = selectedDeferred.get(key);
    if (existing !== undefined) return existing;
    if (deferred === undefined)
      throw shaderCompileErr('published Deferred lighting', 'Rebuild the Engine shader manifest.');
    const pcf = (features & DEFERRED_PCF_LIGHTING_FEATURE) !== 0;
    const lightingCaps = {
      ...caps,
      atmosphere: !pcf && caps.atmosphere && (features & 4) === 0,
      extendedLighting: !pcf && caps.extendedLighting,
      projector: !pcf && caps.projector,
    };
    const optionalBindings = {
      DEFERRED_SCREEN_AO_AVAILABLE: (features & DEFERRED_SCREEN_AO_FEATURE) !== 0,
      DEFERRED_CAPSULE_SHADOW_AVAILABLE: (features & DEFERRED_CAPSULE_SHADOW_FEATURE) !== 0,
    };
    const variant = isShaderTemplateManifestRow(deferred)
      ? findVariantByDefines(deferred, {
          ...optionalBindings,
          CLUSTER_FORWARD_AVAILABLE: clustered,
          DIRECT_DFG_LUT_AVAILABLE: directDfgLut,
          ...(materialShaderAxes(deferred).includes('DEFERRED_DIFFUSE_GI_AVAILABLE') ||
          features !== 0
            ? {
                DEFERRED_DIFFUSE_GI_AVAILABLE: (features & 1) !== 0,
                DEFERRED_LIGHT_PROBE_AVAILABLE: (features & 2) !== 0,
              }
            : {}),
          ATMOSPHERE_AVAILABLE: lightingCaps.atmosphere,
          EXTENDED_LIGHTING_AVAILABLE: lightingCaps.extendedLighting,
          PROJECTOR_AVAILABLE: lightingCaps.projector,
        })
      : deferred.variants.find(
          ({ defines }) =>
            defines.CLUSTER_FORWARD_AVAILABLE === clustered &&
            (defines.DIRECT_DFG_LUT_AVAILABLE ?? false) === directDfgLut &&
            (defines.ATMOSPHERE_AVAILABLE ?? false) === lightingCaps.atmosphere &&
            defines.EXTENDED_LIGHTING_AVAILABLE === lightingCaps.extendedLighting &&
            defines.PROJECTOR_AVAILABLE === lightingCaps.projector &&
            Object.entries(optionalBindings).every(([a, v]) => (defines[a] ?? false) === v) &&
            (defines.DEFERRED_DIFFUSE_GI_AVAILABLE ?? false) === ((features & 1) !== 0) &&
            (defines.DEFERRED_LIGHT_PROBE_AVAILABLE ?? false) === ((features & 2) !== 0),
        );
    if (variant === undefined)
      throw shaderCompileErr(
        'capability-matched deferred lighting variant',
        'rebuild the Engine shader manifest',
      );
    const selection: { readonly variant: MaterialShaderManifestVariant; source?: ShaderSource } = {
      variant,
    };
    selectedDeferred.set(key, selection);
    return selection;
  };
  const resolve = (clustered: boolean, directDfgLut = false, features = 0): ShaderSource => {
    const selected = select(clustered, directDfgLut, features);
    if (selected.source !== undefined) return selected.source;
    const source = materialShaderSource(selected.variant);
    if (selected.variant.reflection !== undefined)
      deferredReflections.set(source, selected.variant.reflection);
    selected.source = source;
    return source;
  };
  const companions = await prepareStandardCompanions(
    registry,
    compileUtility,
    seed,
    caps.storageBuffer,
    contractFor,
  );
  const contracts: StandardSceneShaderSources = {
    get forwardDirectionalShadow() {
      return forwardShadow === undefined
        ? undefined
        : materialShaderSource(forwardShadow.variants[0] ?? forwardShadow);
    },
    ...(companions.compactDecals ? { compactDecals: true as const } : {}),
    ...(companions.compatible && deferredContract?.gbuffer === 'standard-gbuffer/2'
      ? { gbuffer: 'standard-gbuffer/2' as const }
      : {}),
    ...(caps.directionalPcss && deferredContract?.compactGbuffer === 'standard-gbuffer/4'
      ? { compactGbuffer: deferredContract.compactGbuffer }
      : {}),
    ...(caps.storageBuffer && deferred !== undefined
      ? {
          deferredReflections,
          specializedDeferredLighting: resolve,
          ...(isShaderTemplateManifestRow(deferred)
            ? {
                prepareDeferredLighting: (clustered: boolean, usesLut: boolean, features = 0) =>
                  prepareMaterialShaderTemplateVariant(
                    select(clustered, usesLut, features).variant,
                  ).unwrap(),
              }
            : {}),
          deferred: {
            get clustered() {
              return resolve(true);
            },
            get unclustered() {
              return resolve(false);
            },
            get clusteredLut() {
              return lutAvailable ? resolve(true, true) : undefined;
            },
            get unclusteredLut() {
              return lutAvailable ? resolve(false, true) : undefined;
            },
          },
        }
      : {}),
  };
  return Object.defineProperties(contracts, Object.getOwnPropertyDescriptors(companions.sources));
}

export async function prepareAtmospherePrograms(
  manifestEntries: readonly ManifestEntry[],
  compileUtility: CompileUtilityShader | undefined,
  seed: SeedShaderModule,
): Promise<AtmosphereShaderSources | undefined> {
  const sources = await prepareUtilityShaders(
    'analytic-atmosphere',
    ATMOSPHERE_SHADER_STAGES,
    manifestEntries,
    compileUtility === undefined
      ? undefined
      : (label, source) => compileUtility(label, source, 'Atmosphere'),
    seed,
  );
  if (sources === undefined) return undefined;
  const prefilter = manifestEntries.find((entry) =>
    isShaderTemplateManifestRow(entry)
      ? entry.role === 'iblPrefilter'
      : entry.entryPoints === undefined
        ? entry.wgsl.includes('fn prefilterEnv_fs(')
        : entry.entryPoints.some((point) => point.name === 'prefilterEnv_fs'),
  );
  if (prefilter === undefined)
    throw shaderCompileErr(
      'Atmosphere uses the shared environment PMREM program',
      'include ibl-prefilter in the Engine shader manifest',
    );
  if (compileUtility === undefined)
    return declareUtilityShader(sources, 'prefilter', () => manifestShaderSource(prefilter));
  const prefilterSource = manifestShaderSource(prefilter);
  seed(
    'ibl-prefilter',
    await compileUtility('ibl-prefilter', prefilterSource, 'Atmosphere'),
    prefilterSource,
  );
  return { ...sources, prefilter: prefilterSource };
}

export function seedPbrSourceAliases(
  registry: ShaderCatalog,
  pbrSource: string,
  pbrModule: ShaderModule,
  seed: SeedShaderModule,
): void {
  for (const materialEntry of registry.materialShaderManifestEntries()) {
    for (const variant of materialShaderPreparedSourceRows(materialEntry)) {
      if ('definesKey' in variant && materialShaderSourceEquals(variant, pbrSource))
        seed(
          `module-${materialEntry.identifier}#${variant.definesKey}`,
          pbrModule,
          materialShaderSource(variant),
        );
    }
  }
}

export async function compileUnlitModules(
  registry: ShaderCatalog,
  compile: CompileShaderModule,
  seed: SeedShaderModule,
  caps: ReadyDeviceCapabilities,
  unlitEntry: ManifestEntry,
): Promise<ShaderModule> {
  const unlitSrc = manifestShaderSource(unlitEntry);
  const unlitModule = await compile(
    unlitEntry.wgsl,
    'unlit',
    'unlit shader module compiled',
    'inspect manifest unlit entry composed wgsl; check device.features',
  );
  seed('unlit', unlitModule, unlitSrc);
  seed('module-forgeax::default-unlit', unlitModule, unlitSrc);
  const unlitMaterialEntry = findMaterialShaderEntry(registry, 'forgeax::default-unlit');
  const variantOf = (vertexColor: boolean, sceneIndex: boolean) =>
    selectBootVariant(unlitMaterialEntry, {
      VERTEX_COLOR_AVAILABLE: vertexColor,
      STORAGE_BUFFER_AVAILABLE: caps.storageBuffer,
      ATMOSPHERE_AVAILABLE: caps.atmosphere,
      WATER_WAVES_AVAILABLE: false,
      WATER_INFO_RGBA16: false,
      COVERAGE_ONLY: false,
      SKINNING_DISABLED: true,
      GPU_DRIVEN_SCENE_INDEX_AVAILABLE: sceneIndex,
      GPU_SCENE_DIRECT: false,
    });
  const colored = variantOf(true, false);
  if (colored !== undefined && colored.composedWgsl !== unlitEntry.wgsl)
    seed(
      `module-forgeax::default-unlit#${colored.definesKey}`,
      await compile(
        colored.composedWgsl,
        'unlit-vertex-color',
        'colored unlit shader module compiled',
        'inspect the VERTEX_COLOR_AVAILABLE=true unlit variant and device.features',
      ),
      materialShaderSource(colored),
    );
  const uncolored = variantOf(false, false);
  if (uncolored !== undefined)
    seed(`module-forgeax::default-unlit#${uncolored.definesKey}`, unlitModule, unlitSrc);
  if (caps.storageBuffer) {
    for (const vertexColor of [false, true]) {
      const scene = variantOf(vertexColor, true);
      if (scene !== undefined)
        seed(
          `module-forgeax::default-unlit#${scene.definesKey}`,
          await compile(
            scene.composedWgsl,
            `unlit-scene-index${vertexColor ? '-vertex-color' : ''}`,
            'scene-index unlit shader module compiled',
            'inspect the GPU_DRIVEN_SCENE_INDEX_AVAILABLE=true unlit variant and device.features',
          ),
          materialShaderSource(scene),
        );
    }
  }
  return unlitModule;
}

export async function prewarmShadowCasterModules(
  registry: ShaderCatalog,
  compile: CompileShaderModule,
  seed: SeedShaderModule,
  caps: ReadyDeviceCapabilities,
  shadowCasterEntry: ManifestEntry | undefined,
): Promise<void> {
  if (shadowCasterEntry === undefined) return;
  const src = manifestShaderSource(shadowCasterEntry);
  const shadowCasterModule = await compile(
    shadowCasterEntry.wgsl,
    'shadow_caster',
    'shadow_caster shader module compiled',
    'inspect manifest shadow_caster entry composed wgsl; check device.features',
  );
  seed('module-forgeax::default-shadow-caster', shadowCasterModule, src);
  const shadowFamily = findMaterialShaderEntry(registry, 'forgeax::default-shadow-caster');
  if (shadowFamily === undefined || isShaderTemplateManifestRow(shadowFamily)) return;
  for (const variant of shadowFamily.variants) {
    if (
      variant.defines.STORAGE_BUFFER_AVAILABLE !== caps.storageBuffer ||
      !axisAbsentOr(variant.defines, 'ATMOSPHERE_AVAILABLE', caps.atmosphere) ||
      typeof variant.defines.SKINNING_DISABLED !== 'boolean'
    )
      continue;
    if (variant.definesKey === '') {
      seed('module-forgeax::default-shadow-caster#', shadowCasterModule, src);
      continue;
    }
    seed(
      `module-forgeax::default-shadow-caster#${variant.definesKey}`,
      await compile(
        variant.composedWgsl,
        `shadow_caster#${variant.definesKey}`,
        `shadow_caster variant ${variant.definesKey || '<default>'} compiled`,
        'inspect the selected shadow_caster storage/skinning variant and device.features',
      ),
      materialShaderSource(variant),
    );
  }
}

export async function compileSpriteModules(
  registry: ShaderCatalog,
  compile: CompileShaderModule,
  seed: SeedShaderModule,
  caps: ReadyDeviceCapabilities,
  spriteEntry: ManifestEntry | undefined,
): Promise<ShaderModule | null> {
  const spriteModule = await compileManifestModule(compile, spriteEntry, 'sprite');
  if (spriteModule === null || spriteEntry === undefined) return null;
  seed('module-forgeax::sprite', spriteModule, manifestShaderSource(spriteEntry));
  const regionVariant = selectBootVariant(findMaterialShaderEntry(registry, 'forgeax::sprite'), {
    PER_INSTANCE_REGION: true,
    STORAGE_BUFFER_AVAILABLE: caps.storageBuffer,
    ATMOSPHERE_AVAILABLE: caps.atmosphere,
  });
  if (regionVariant !== undefined)
    seed(
      `module-forgeax::sprite#${regionVariant.definesKey}`,
      await compile(
        regionVariant.composedWgsl,
        `sprite#${regionVariant.definesKey}`,
        `sprite variant ${regionVariant.definesKey || '<default>'} compiled`,
        'inspect the selected sprite PER_INSTANCE_REGION variant and device.features',
      ),
      materialShaderSource(regionVariant),
    );
  return spriteModule;
}

export async function compileSpriteLitModules(
  device: RhiDevice,
  registry: ShaderCatalog,
  compile: CompileShaderModule,
  seed: SeedShaderModule,
  caps: ReadyDeviceCapabilities,
  spriteLitEntry: ManifestEntry | undefined,
): Promise<ShaderModule | null> {
  if (spriteLitEntry === undefined) return null;
  const limit = device.limits.maxSampledTexturesPerShaderStage;
  const source = prepareLowLimitMaterialShaderEntry({ source: spriteLitEntry.wgsl }, limit).source;
  const spriteLitModule = await compile(
    source,
    'sprite-lit',
    'sprite-lit shader module compiled',
    'inspect manifest sprite-lit entry composed wgsl; check device.features',
  );
  seed('module-forgeax::sprite-lit', spriteLitModule, source);
  const spriteFamily = findMaterialShaderEntry(registry, 'forgeax::sprite-lit');
  if (spriteFamily === undefined || isShaderTemplateManifestRow(spriteFamily))
    return spriteLitModule;
  const modulesBySource = new Map<string, ShaderModule>([[source, spriteLitModule]]);
  for (const variant of spriteFamily.variants) {
    if (
      variant.defines.STORAGE_BUFFER_AVAILABLE !== caps.storageBuffer ||
      !axisAbsentOr(variant.defines, 'ATMOSPHERE_AVAILABLE', caps.atmosphere)
    )
      continue;
    const moduleLabel = `module-forgeax::sprite-lit#${variant.definesKey}`;
    const variantSource = prepareLowLimitMaterialShaderEntry(
      { source: variant.composedWgsl },
      limit,
    ).source;
    let variantModule = modulesBySource.get(variantSource);
    if (variantModule === undefined) {
      variantModule = await compile(
        variantSource,
        moduleLabel,
        `sprite-lit variant ${variant.definesKey || '<default>'} compiled`,
        'inspect the selected sprite-lit Standard capability variant and device.features',
      );
      modulesBySource.set(variantSource, variantModule);
    }
    seed(moduleLabel, variantModule, variantSource);
  }
  return spriteLitModule;
}
