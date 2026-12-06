import {
  findMaterialShaderEntry,
  type MaterialShaderArtifact,
  STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE,
  STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE,
  STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE,
  STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE,
  STANDARD_LEAN_LIGHTING_OVERRIDE,
  STANDARD_ORM_REUSE_BIT,
  STANDARD_ORM_REUSE_OVERRIDE,
  STANDARD_SHADOW_RECEPTION_OVERRIDE,
  STANDARD_SURFACE_DISCARD_CLIPPING_AXIS,
  STANDARD_SURFACE_DISCARD_LOD_AXIS,
  STANDARD_SURFACE_DISCARD_LOD_COVERAGE,
  STANDARD_SURFACE_DISCARD_VIEW_CLIPPING,
  STANDARD_SURFACE_DISCARDS_OVERRIDE,
  STANDARD_TEXTURE_MASK_OVERRIDE,
  standardCoverageTextureMask,
  standardVertexTextureMask,
  withSupportedLeanInputs,
} from '@forgeax/engine-shader';
import { unpackStandardLightingSpecialization } from './record/directional-shadow-simple';

/** Surface discard bits an admitted Standard draw can actually reach. */
export function standardSurfaceDiscardMask(lodCoverage: boolean, viewClipping: boolean): number {
  return (
    (lodCoverage ? STANDARD_SURFACE_DISCARD_LOD_COVERAGE : 0) |
    (viewClipping ? STANDARD_SURFACE_DISCARD_VIEW_CLIPPING : 0)
  );
}

/** Only programs that declare the SURFACE_DISCARD axis (discard-free default) take the request. */
export function effectiveStandardSurfaceDiscards(
  artifact: MaterialShaderArtifact | undefined,
  standardSurfaceDiscards: number | undefined,
): number | undefined {
  return standardSurfaceDiscards !== undefined &&
    (artifact?.variantSet?.includes(`${STANDARD_SURFACE_DISCARD_LOD_AXIS}=false`) === true ||
      artifact?.variantSet?.includes(`${STANDARD_SURFACE_DISCARD_CLIPPING_AXIS}=false`) === true)
    ? standardSurfaceDiscards
    : undefined;
}

/** Color target of a raster class; an empty attachment set is the colorless scene prepass. */
export function rasterColorFormat<F extends string>(formats: readonly F[], fallback: F): F | null {
  if (formats.length === 0) return null;
  return formats[0] ?? fallback;
}

/** `null` asks the material PSO factory for no color attachment. */
export function colorlessFormat<F extends string>(
  colorless: boolean,
  format: F | undefined,
): F | null | undefined {
  return colorless ? null : format;
}

/**
 * Fragment entry of a colorless scene prepass (UE DepthPass PositionOnly).
 * `null` drops the fragment stage when no coverage source can discard, so the
 * shared invariant vertex stage alone writes the same depth. Alpha mask, a
 * custom Surface, material clipping, LOD dither and view clipping keep a
 * fragment stage; the stock AO-input entry is swapped for the coverage-only
 * entry when the program declares it, since nothing reads its color.
 */
export function colorlessFragmentEntry(
  colorless: boolean,
  variantSet: string | undefined,
  receipt: MaterialShaderArtifact['receipt'],
  surfaceDiscards: number | undefined,
  fragmentEntry: string | undefined,
  program?: MaterialShaderArtifact['program'],
  alphaToCoverageEnabled = false,
): string | null | undefined {
  if (!colorless) return fragmentEntry;
  const effects = findMaterialShaderEntry(
    program?.entryPoints,
    fragmentEntry ?? 'fs_main',
    'fragment',
  )?.effects;
  // Missing legacy facts are not proof that a stage can be removed. Keep
  // authored depth/mask/storage effects and fixed-function alpha coverage.
  if (
    effects === undefined ||
    effects.writesDepth ||
    effects.writesSampleMask ||
    effects.writesStorage ||
    alphaToCoverageEnabled
  )
    return fragmentEntry;
  if (
    !effects.mayDiscard &&
    variantSet?.includes('ALPHA_MASK=false') === true &&
    receipt !== undefined &&
    receipt.surface === undefined &&
    !receipt.materialRow.fields.includes('clippingControl') &&
    surfaceDiscards === 0
  )
    return null;
  return fragmentEntry === 'fs_ao_input' &&
    findMaterialShaderEntry(program?.entryPoints, COLORLESS_COVERAGE_FRAGMENT_ENTRY, 'fragment') !==
      undefined
    ? COLORLESS_COVERAGE_FRAGMENT_ENTRY
    : fragmentEntry;
}

/** Standard fragment entry which writes only depth. */
export const COLORLESS_COVERAGE_FRAGMENT_ENTRY = 'fs_depth_masked';

/** Only a View with proven shadow demand (or its absence) specializes reception. */
export function effectiveStandardShadowReception(
  artifact: MaterialShaderArtifact | undefined,
  viewShadows: boolean | undefined,
): number | undefined {
  return viewShadows !== undefined &&
    artifact?.program.overrideIds.includes(STANDARD_SHADOW_RECEPTION_OVERRIDE) === true
    ? Number(viewShadows)
    : undefined;
}

/**
 * Select `axis=true` in a definesKey request. Record-stage requests usually
 * omit boot-off axes, so an absent axis is appended rather than left to the
 * resolver's `false` default.
 */
function selectAxisOn(variantSet: string, axis: string): string {
  if (variantSet.includes(`${axis}=false`))
    return variantSet.replace(`${axis}=false`, `${axis}=true`);
  if (variantSet.includes(`${axis}=true`)) return variantSet;
  // An empty key selects the manifest's all-true default row, which already
  // carries every discard source.
  return variantSet === '' ? variantSet : `${variantSet}+${axis}=true`;
}

function projectSurfaceDiscardAxes(selected: string, mask: number): string {
  if ((mask & STANDARD_SURFACE_DISCARD_LOD_COVERAGE) !== 0)
    selected = selectAxisOn(selected, STANDARD_SURFACE_DISCARD_LOD_AXIS);
  if ((mask & STANDARD_SURFACE_DISCARD_VIEW_CLIPPING) !== 0)
    selected = selectAxisOn(selected, STANDARD_SURFACE_DISCARD_CLIPPING_AXIS);
  return withSupportedLeanInputs(selected);
}

const IMPLICIT_DISCARD_VARIANTS = Array.from({ length: 4 }, (_, mask) =>
  projectSurfaceDiscardAxes(
    `${STANDARD_SURFACE_DISCARD_CLIPPING_AXIS}=false+${STANDARD_SURFACE_DISCARD_LOD_AXIS}=false`,
    mask,
  ),
);

/** Select the same source axes for artifact proof and PSO assembly. */
export function variantSetForSurfaceDiscards(variantSet: string | undefined, mask: number): string {
  return variantSet === undefined
    ? (IMPLICIT_DISCARD_VARIANTS[
        mask & (STANDARD_SURFACE_DISCARD_LOD_COVERAGE | STANDARD_SURFACE_DISCARD_VIEW_CLIPPING)
      ] as string)
    : projectSurfaceDiscardAxes(variantSet, mask);
}

/**
 * Resolve the discard request into the compile-time axes: the LOD bit
 * selects LOD_DITHER=true and the clipping bit CLIPPING_PLANES=true, and the transport key never
 * reaches pipeline constants.
 */
export function applySurfaceDiscardAxis(
  variantSet: string | undefined,
  constants: Readonly<Record<string, number>> | undefined,
): {
  readonly variantSet: string | undefined;
  readonly constants: Readonly<Record<string, number>> | undefined;
} {
  if (constants === undefined || !Object.hasOwn(constants, STANDARD_SURFACE_DISCARDS_OVERRIDE))
    return { variantSet, constants };
  const { [STANDARD_SURFACE_DISCARDS_OVERRIDE]: requested, ...rest } = constants;
  return {
    variantSet: variantSetForSurfaceDiscards(variantSet, requested ?? 0),
    constants: Object.keys(rest).length === 0 ? undefined : rest,
  };
}

export function materialAbiRasterConstants(
  standardTextureMask: number | undefined,
  standardSurfaceDiscards: number | undefined,
  standardShadowReception?: number,
  standardLightingSpecialization?: number,
): Record<string, number> | undefined {
  if (
    standardTextureMask === undefined &&
    standardSurfaceDiscards === undefined &&
    standardShadowReception === undefined &&
    standardLightingSpecialization === undefined
  )
    return undefined;
  const constants: Record<string, number> = {};
  if (standardTextureMask !== undefined) {
    constants[STANDARD_TEXTURE_MASK_OVERRIDE] = standardTextureMask % STANDARD_ORM_REUSE_BIT;
    if (standardTextureMask >= STANDARD_ORM_REUSE_BIT) constants[STANDARD_ORM_REUSE_OVERRIDE] = 1;
  }
  if (standardSurfaceDiscards !== undefined)
    constants[STANDARD_SURFACE_DISCARDS_OVERRIDE] = standardSurfaceDiscards;
  if (standardShadowReception !== undefined)
    constants[STANDARD_SHADOW_RECEPTION_OVERRIDE] = standardShadowReception;
  if (standardLightingSpecialization !== undefined) {
    const spec = unpackStandardLightingSpecialization(standardLightingSpecialization);
    if (spec.directionalShadowFilter > 0)
      constants[STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE] = spec.directionalShadowFilter;
    constants[STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE] = spec.hasPunctualLights ? 1 : 0;
    constants[STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE] = spec.hasAdditionalDirectional ? 1 : 0;
    constants[STANDARD_LEAN_LIGHTING_OVERRIDE] = spec.leanLighting ? 1 : 0;
  }
  return constants;
}

/** Keep only specialization values the binary Standard entry can observe. */
export function projectStandardCoverageConstants(
  constants: Readonly<Record<string, number>> | undefined,
  mode: 'vertex' | 'coverage' | 'projected-coverage',
): Readonly<Record<string, number>> | undefined {
  if (constants === undefined) return undefined;
  const {
    [STANDARD_ORM_REUSE_OVERRIDE]: _orm,
    [STANDARD_SHADOW_RECEPTION_OVERRIDE]: _shadow,
    [STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE]: _filter,
    [STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE]: _tonemap,
    [STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE]: _punctual,
    [STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE]: _addDir,
    [STANDARD_LEAN_LIGHTING_OVERRIDE]: _lean,
    [STANDARD_TEXTURE_MASK_OVERRIDE]: mask,
    ...remaining
  } = constants;
  if (mask !== undefined)
    return {
      ...remaining,
      [STANDARD_TEXTURE_MASK_OVERRIDE]:
        mode === 'vertex'
          ? standardVertexTextureMask(mask)
          : standardCoverageTextureMask(mask, mode === 'projected-coverage'),
    };
  return Object.keys(remaining).length === 0 ? undefined : remaining;
}

const LIGHTING_SPECIALIZATION_OVERRIDES = [
  STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE,
  STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE,
  STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE,
  STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE,
  STANDARD_LEAN_LIGHTING_OVERRIDE,
] as const;

const FRAGMENT_ONLY_OVERRIDES = [
  STANDARD_ORM_REUSE_OVERRIDE,
  STANDARD_SURFACE_DISCARDS_OVERRIDE,
  STANDARD_SHADOW_RECEPTION_OVERRIDE,
  ...LIGHTING_SPECIALIZATION_OVERRIDES,
] as const;
const ENGINE_ABI_OVERRIDES = [STANDARD_TEXTURE_MASK_OVERRIDE, ...FRAGMENT_ONLY_OVERRIDES] as const;

const DIRECT_OUTPUT_TONEMAP_ENTRIES: ReadonlySet<string> = new Set([
  'fs_main',
  'fs_opaque',
  'fs_forward_screen',
  'fs_forward_sun_shadow',
  'fs_main_hdr',
]);
const LIGHTING_SHADOW_FILTER_ENTRIES: ReadonlySet<string> = new Set([
  'fs_main',
  'fs_opaque',
  'fs_forward_screen',
  'fs_oit',
  'fs_oit_premultiplied',
]);
const FORWARD_LIGHTING_ENTRIES: ReadonlySet<string> = new Set([
  'fs_main',
  'fs_opaque',
  'fs_forward_screen',
  'fs_forward_sun_shadow',
  'fs_oit',
  'fs_oit_premultiplied',
  'fs_main_hdr',
]);

/** Whether a fragment entry observes forward lighting specialization overrides. */
export function entryUsesForwardLightingSpecialization(
  fragmentEntry: string | null | undefined,
): boolean {
  return (
    fragmentEntry === undefined ||
    (fragmentEntry !== null && FORWARD_LIGHTING_ENTRIES.has(fragmentEntry))
  );
}
const HDR_FLOAT_FORMATS: ReadonlySet<string> = new Set([
  'rgba16float',
  'rgba32float',
  'rg11b10ufloat',
]);

const LIGHTING_SPECIALIZATION_SYMBOLS: Readonly<Record<string, string>> = {
  [STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE]: 'override standardDirectionalShadowFilter',
  [STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE]: 'override standardDirectOutputTonemap',
  [STANDARD_HAS_PUNCTUAL_LIGHTS_OVERRIDE]: 'override standardHasPunctualLights',
  [STANDARD_HAS_ADDITIONAL_DIRECTIONAL_OVERRIDE]: 'override standardHasAdditionalDirectional',
  [STANDARD_LEAN_LIGHTING_OVERRIDE]: 'override standardLeanLighting',
};

function programDeclaresOverride(
  source: Pick<MaterialShaderArtifact['program'], 'overrideIds'> | string | undefined,
  overrideId: string,
  symbol: string,
): boolean {
  if (source === undefined) return false;
  return typeof source === 'string'
    ? source.includes(symbol)
    : source.overrideIds.includes(overrideId);
}

function lightingOverrideAllowedForEntry(
  source: Pick<MaterialShaderArtifact['program'], 'overrideIds'> | string | undefined,
  entry: string | null | undefined,
  effectiveEntry: string,
  key: string,
): boolean {
  if (entry === null) return false;
  const entryMatches =
    key === STANDARD_DIRECTIONAL_SHADOW_FILTER_OVERRIDE
      ? LIGHTING_SHADOW_FILTER_ENTRIES.has(effectiveEntry)
      : key === STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE
        ? DIRECT_OUTPUT_TONEMAP_ENTRIES.has(effectiveEntry)
        : FORWARD_LIGHTING_ENTRIES.has(effectiveEntry);
  if (!entryMatches) return false;
  if (source === undefined) return true;
  const symbol = LIGHTING_SPECIALIZATION_SYMBOLS[key];
  return symbol === undefined || programDeclaresOverride(source, key, symbol);
}

/**
 * Normalize forward-lighting and direct-output-tonemap override constants for a
 * specific fragment entry point and target format so WebGPU / WebKit only ever
 * receive overrides statically reachable from that entry point.
 */
export function projectFragmentEntrySpecializationConstants(
  source: Pick<MaterialShaderArtifact['program'], 'overrideIds'> | string | undefined,
  entry: string | null | undefined,
  format: string | null | undefined,
  constants: Readonly<Record<string, number>> | undefined,
): Readonly<Record<string, number>> | undefined {
  const effectiveEntry = entry ?? 'fs_main';
  const filtered = omitOverrides(
    constants,
    LIGHTING_SPECIALIZATION_OVERRIDES,
    (key) => !lightingOverrideAllowedForEntry(source, entry, effectiveEntry, key),
    true,
  );
  if (
    entry === null ||
    format == null ||
    !HDR_FLOAT_FORMATS.has(format) ||
    !DIRECT_OUTPUT_TONEMAP_ENTRIES.has(effectiveEntry) ||
    !programDeclaresOverride(
      source,
      STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE,
      'override standardDirectOutputTonemap',
    )
  )
    return filtered;
  return { ...filtered, [STANDARD_DIRECT_OUTPUT_TONEMAP_OVERRIDE]: 0 };
}

function omitOverrides(
  constants: Readonly<Record<string, number>> | undefined,
  keys: readonly string[],
  dropWhen: (key: string) => boolean,
  emptyToUndefined: boolean,
): Readonly<Record<string, number>> | undefined {
  if (constants === undefined) return undefined;
  let selected: Record<string, number> | undefined;
  for (const key of keys) {
    if (!Object.hasOwn(constants, key) || !dropWhen(key)) continue;
    selected ??= { ...constants };
    delete selected[key];
  }
  if (selected === undefined) return constants;
  return emptyToUndefined && Object.keys(selected).length === 0 ? undefined : selected;
}

/** Engine ABI values specialize only programs that declare those overrides.
 * Authored constants stay intact so the backend can validate their contract. */
export function materialProgramRasterConstants(
  constants: Readonly<Record<string, number>> | undefined,
  program: Pick<MaterialShaderArtifact['program'], 'overrideIds'> | string | undefined,
): Readonly<Record<string, number>> | undefined {
  if (program === undefined || typeof program === 'string') return constants;
  return omitOverrides(
    constants,
    ENGINE_ABI_OVERRIDES,
    (key) => !program.overrideIds.includes(key),
    true,
  );
}

/** Texture masks also select vertex displacement; the surface discard gate is fragment-only. */
export function materialVertexConstants(
  constants: Readonly<Record<string, number>> | undefined,
): Readonly<Record<string, number>> | undefined {
  return omitOverrides(constants, FRAGMENT_ONLY_OVERRIDES, () => true, false);
}

/** One vertex-stage selection rule for ordinary and prepared material descriptors. */
export function pipelineVertexConstants(input: {
  readonly constants?: Readonly<Record<string, number>> | undefined;
  readonly vertexConstants?: Readonly<Record<string, number>> | undefined;
  readonly projectSurfaceResources?: boolean | undefined;
}): Readonly<Record<string, number>> | undefined {
  const constants = input.vertexConstants ?? input.constants;
  if (input.projectSurfaceResources !== true || constants === undefined) return constants;
  const mask = constants[STANDARD_TEXTURE_MASK_OVERRIDE];
  if (mask === undefined || standardVertexTextureMask(mask) !== 0) return constants;
  // The projected stock Surface compiles out vertex displacement when its
  // resource is absent. Older WebKit rejects overrides unused by the entry.
  const { [STANDARD_TEXTURE_MASK_OVERRIDE]: _mask, ...remaining } = constants;
  return Object.keys(remaining).length === 0 ? undefined : remaining;
}
