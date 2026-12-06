import type { Result, RhiError, ShaderModule } from '@forgeax/engine-rhi';
import {
  findVariantByDefines,
  findVariantByKey,
  isShaderTemplateManifestRow,
  type MaterialShaderManifestEntry,
  materialShaderAxes,
  materialShaderSource,
} from '@forgeax/engine-shader';
import type { SeedShaderModule } from './material-shader-policy';

/** Minimum sampled-texture limit needed by Standard transmission variants. */
export const STANDARD_PBR_REQUIRED_SAMPLED_TEXTURES = 21;

type ManifestVariant = MaterialShaderManifestEntry['variants'][number];
type VariantDefines = ManifestVariant['defines'];

const matchesIfPresent = (defines: VariantDefines, key: string, expected: boolean): boolean =>
  !(key in defines) || defines[key] === expected;

const matchesLightingCapabilityAxes = (
  defines: VariantDefines,
  extendedLighting: boolean,
  directionalPcss: boolean,
  projector: boolean,
  atmosphere: boolean,
): boolean =>
  (defines.ATMOSPHERE_AVAILABLE ?? false) === atmosphere &&
  matchesIfPresent(defines, 'EXTENDED_LIGHTING_AVAILABLE', extendedLighting) &&
  matchesIfPresent(defines, 'DIRECTIONAL_PCSS_AVAILABLE', directionalPcss) &&
  matchesIfPresent(defines, 'PROJECTOR_AVAILABLE', projector);

export function isOrdinaryMaterialVariant(variant: ManifestVariant): boolean {
  const { defines } = variant;
  return (
    defines.COVERAGE_ONLY !== true &&
    defines.VISIBLE_SURFACE_AVAILABLE !== true &&
    defines.ALPHA_MASK !== true &&
    defines.DIRECTIONAL_SHADOW_SIMPLE !== true &&
    defines.LEAN_LIGHTING !== true &&
    defines.WATER_WAVES_AVAILABLE !== true &&
    defines.WATER_INFO_RGBA16 !== true &&
    defines.STANDARD_LEAN_INPUTS !== true
  );
}

/** Seed every reachable clustered draw, including scene-index addressing. */
export function selectHdrpPbrPrewarmVariants(
  manifestEntry: MaterialShaderManifestEntry | undefined,
  storageBufferCapable: boolean,
  extendedLightingShaderAvailableOrTransmissionCapable = true,
  transmissionCapable = true,
  directionalPcssAvailable = true,
  projectorAvailable: boolean = true,
  atmosphereAvailable = false,
): readonly ManifestVariant[] {
  const variants = manifestEntry?.variants ?? [];
  const hasExtendedLightingAxis = variants.some((v) => 'EXTENDED_LIGHTING_AVAILABLE' in v.defines);
  const extendedLighting = hasExtendedLightingAxis
    ? extendedLightingShaderAvailableOrTransmissionCapable
    : true;
  const effectiveTransmission = hasExtendedLightingAxis
    ? transmissionCapable
    : extendedLightingShaderAvailableOrTransmissionCapable;
  if (!storageBufferCapable) return [];
  return variants.filter(
    (variant) =>
      isOrdinaryMaterialVariant(variant) &&
      matchesLightingCapabilityAxes(
        variant.defines,
        extendedLighting,
        directionalPcssAvailable,
        projectorAvailable,
        atmosphereAvailable,
      ) &&
      variant.defines.STORAGE_BUFFER_AVAILABLE === storageBufferCapable &&
      variant.defines.CLUSTER_FORWARD_AVAILABLE === true &&
      variant.defines.PROBE_BLEND_AVAILABLE !== true &&
      (effectiveTransmission || variant.defines.TRANSMISSION_AVAILABLE !== true),
  );
}

/** Prewarm device-reachable skin variants, retaining scene-dependent draw axes. */
export function selectSkinPrewarmVariants(
  manifestEntry: MaterialShaderManifestEntry | undefined,
  storageBufferCapable: boolean,
  extendedLightingAvailable = true,
  directionalPcssAvailable = true,
  projectorAvailable = true,
  transmissionCapable = true,
  atmosphereAvailable = false,
): readonly ManifestVariant[] {
  return (
    manifestEntry?.variants.filter(
      ({ defines }) =>
        defines.COVERAGE_ONLY !== true &&
        defines.VISIBLE_SURFACE_AVAILABLE !== true &&
        defines.ALPHA_MASK !== true &&
        defines.WATER_WAVES_AVAILABLE !== true &&
        defines.WATER_INFO_RGBA16 !== true &&
        defines.STANDARD_LEAN_INPUTS !== true &&
        matchesLightingCapabilityAxes(
          defines,
          extendedLightingAvailable,
          directionalPcssAvailable,
          projectorAvailable,
          atmosphereAvailable,
        ) &&
        defines.STORAGE_BUFFER_AVAILABLE === storageBufferCapable &&
        defines.PROBE_BLEND_AVAILABLE !== true &&
        (transmissionCapable || defines.TRANSMISSION_AVAILABLE !== true),
    ) ?? []
  );
}

/** Select the explicit storage-backed, non-clustered GPU scene-index variant. */
export function selectGpuDrivenSceneIndexVariant(
  manifestEntry: MaterialShaderManifestEntry | undefined,
  extendedLightingAvailable: boolean,
  directionalPcssAvailable: boolean,
  projectorAvailable: boolean,
  vertexColorAvailable = false,
  atmosphereAvailable = false,
): ManifestVariant | undefined {
  if (manifestEntry !== undefined && isShaderTemplateManifestRow(manifestEntry)) {
    const axes = materialShaderAxes(manifestEntry);
    const capabilities: Readonly<Record<string, boolean>> = {
      EXTENDED_LIGHTING_AVAILABLE: extendedLightingAvailable,
      DIRECTIONAL_PCSS_AVAILABLE: directionalPcssAvailable,
      PROJECTOR_AVAILABLE: projectorAvailable,
    };
    return findVariantByDefines(manifestEntry, {
      ...Object.fromEntries(axes.map((axis) => [axis, capabilities[axis] === true])),
      STORAGE_BUFFER_AVAILABLE: true,
      GPU_DRIVEN_SCENE_INDEX_AVAILABLE: true,
      ATMOSPHERE_AVAILABLE: atmosphereAvailable,
      VERTEX_COLOR_AVAILABLE: vertexColorAvailable,
    });
  }
  return manifestEntry?.variants.find(
    (variant) =>
      isOrdinaryMaterialVariant(variant) &&
      variant.defines.CLIPPING_PLANES !== true &&
      variant.defines.LOD_DITHER !== true &&
      variant.defines.STORAGE_BUFFER_AVAILABLE === true &&
      variant.defines.GPU_DRIVEN_SCENE_INDEX_AVAILABLE === true &&
      matchesIfPresent(variant.defines, 'CLUSTER_FORWARD_AVAILABLE', false) &&
      (variant.defines.VERTEX_COLOR_AVAILABLE === true) === vertexColorAvailable &&
      matchesLightingCapabilityAxes(
        variant.defines,
        extendedLightingAvailable,
        directionalPcssAvailable,
        projectorAvailable,
        atmosphereAvailable,
      ) &&
      matchesIfPresent(variant.defines, 'PROBE_BLEND_AVAILABLE', false) &&
      matchesIfPresent(variant.defines, 'REFLECTION_FALLBACK_AVAILABLE', false) &&
      matchesIfPresent(variant.defines, 'TRANSMISSION_AVAILABLE', false),
  );
}

/** Select probe-enabled material modules for recovery candidate prewarming. */
export function selectProbePrewarmVariants(
  manifestEntry: MaterialShaderManifestEntry | undefined,
  storageBufferCapable: boolean,
  extendedLightingShaderAvailable = true,
  transmissionCapable = true,
  directionalPcssAvailable = true,
  projectorAvailable: boolean = true,
  webgl2Downlevel = false,
  atmosphereAvailable = false,
): readonly ManifestVariant[] {
  if (!storageBufferCapable) return [];
  return (
    manifestEntry?.variants.filter(
      (variant) =>
        isOrdinaryMaterialVariant(variant) &&
        matchesLightingCapabilityAxes(
          variant.defines,
          extendedLightingShaderAvailable,
          directionalPcssAvailable,
          projectorAvailable,
          atmosphereAvailable,
        ) &&
        variant.defines.PROBE_BLEND_AVAILABLE === true &&
        variant.defines.STORAGE_BUFFER_AVAILABLE === storageBufferCapable &&
        matchesIfPresent(variant.defines, 'WEBGL2_COMPAT', webgl2Downlevel) &&
        (transmissionCapable || variant.defines.TRANSMISSION_AVAILABLE !== true),
    ) ?? []
  );
}

/**
 * Select the variant whose lazy module label a boot seed must cover. Every
 * named axis must match, and an axis a row omits counts as false, so a device
 * axis such as ATMOSPHERE_AVAILABLE can never fall back to the first row.
 */
export function selectBootVariant(
  manifestEntry: MaterialShaderManifestEntry | undefined,
  axes: Readonly<Record<string, boolean>>,
): MaterialShaderManifestEntry['variants'][number] | undefined {
  return manifestEntry === undefined ? undefined : findVariantByDefines(manifestEntry, axes);
}

/**
 * Which exact variant module labels a ready build compiles eagerly. Boot admits
 * every device-reachable variant so no first draw waits on a module; recovery
 * admits only the labels the replaced generation drew with, because the whole
 * rebuild must fit the bounded recovery deadline. Variants a scene reaches
 * later use the ordinary lazy module adapter.
 */
export type VariantPrewarmAdmission = (moduleLabel: string) => boolean;

/** Boot admission: every device-reachable variant is prewarmed. */
export const ADMIT_EVERY_VARIANT: VariantPrewarmAdmission = () => true;

/** Compile a bounded batch, settle every request, then seed exact draw labels. */
export async function prewarmMaterialShaderVariants(
  materialShaderId: string,
  variants: readonly MaterialShaderManifestEntry['variants'][number][],
  prewarmedModules: Map<string, ShaderModule>,
  compile: (
    variant: MaterialShaderManifestEntry['variants'][number],
    moduleLabel: string,
  ) => Promise<Result<ShaderModule, RhiError>>,
  seed: SeedShaderModule,
  admits: VariantPrewarmAdmission,
): Promise<void> {
  const admitted = variants.filter(
    (variant) =>
      prewarmedModules.has(variant.composedWgsl) ||
      admits(`module-${materialShaderId}#${variant.definesKey}`),
  );
  for (let offset = 0; offset < admitted.length; offset += 8) {
    const batch = admitted.slice(offset, offset + 8);
    const pending = new Map<string, Promise<Result<ShaderModule, RhiError>>>();
    for (const variant of batch) {
      if (prewarmedModules.has(variant.composedWgsl) || pending.has(variant.composedWgsl)) continue;
      const label = `module-${materialShaderId}#${variant.definesKey}`;
      pending.set(
        variant.composedWgsl,
        Promise.resolve().then(() => compile(variant, label)),
      );
    }
    // A failure must not abandon sibling GPU preparation after the candidate
    // owner starts disposal. Keep the first failure in manifest source order.
    const results = await Promise.allSettled(
      [...pending].map(async ([source, request]) => {
        const result = await request;
        if (!result.ok) throw result.error;
        return { source, module: result.value };
      }),
    );
    for (const result of results) {
      if (result.status === 'rejected') throw result.reason;
      prewarmedModules.set(result.value.source, result.value.module);
    }
    for (const variant of batch) {
      const module = prewarmedModules.get(variant.composedWgsl);
      if (module === undefined) throw new Error('missing prepared material shader module');
      seed(
        `module-${materialShaderId}#${variant.definesKey}`,
        module,
        materialShaderSource(variant),
      );
    }
  }
}

/** Select Forward Inline SSR (`FORWARD_INLINE_SSR=true`) Standard variants for boot prewarm. */
export function selectForwardInlineSsrPrewarmVariants(
  manifestEntry: MaterialShaderManifestEntry | undefined,
  storageBufferCapable: boolean,
  directionalPcssAvailable = true,
  projectorAvailable: boolean = true,
  extendedLightingShaderAvailable = true,
  atmosphereAvailable = false,
): readonly ManifestVariant[] {
  if (manifestEntry === undefined || !storageBufferCapable || !extendedLightingShaderAvailable)
    return [];
  if (isShaderTemplateManifestRow(manifestEntry)) {
    const axes = materialShaderAxes(manifestEntry);
    if (!axes.includes('FORWARD_INLINE_SSR')) return [];
    const capabilities: Readonly<Record<string, boolean>> = {
      EXTENDED_LIGHTING_AVAILABLE: extendedLightingShaderAvailable,
      DIRECTIONAL_PCSS_AVAILABLE: directionalPcssAvailable,
      PROJECTOR_AVAILABLE: projectorAvailable,
    };
    const selected: ManifestVariant[] = [];
    for (const sceneIndex of [false, true]) {
      const exact = findVariantByDefines(manifestEntry, {
        ...Object.fromEntries(axes.map((axis) => [axis, capabilities[axis] === true])),
        STORAGE_BUFFER_AVAILABLE: true,
        GPU_DRIVEN_SCENE_INDEX_AVAILABLE: sceneIndex,
        ATMOSPHERE_AVAILABLE: atmosphereAvailable,
        FORWARD_INLINE_SSR: true,
      });
      if (exact !== undefined) selected.push(exact);
    }
    return selected;
  }
  const selected: ManifestVariant[] = [];
  const seen = new Set<string>();
  for (const sceneIndex of [false, true]) {
    const declared = manifestEntry.variants.find(
      (variant) =>
        isOrdinaryMaterialVariant(variant) &&
        matchesLightingCapabilityAxes(
          variant.defines,
          extendedLightingShaderAvailable,
          directionalPcssAvailable,
          projectorAvailable,
          atmosphereAvailable,
        ) &&
        variant.defines.FORWARD_INLINE_SSR === true &&
        (variant.defines.GPU_DRIVEN_SCENE_INDEX_AVAILABLE === true) === sceneIndex &&
        variant.defines.STORAGE_BUFFER_AVAILABLE === storageBufferCapable &&
        variant.defines.CLUSTER_FORWARD_AVAILABLE === false &&
        variant.defines.VERTEX_COLOR_AVAILABLE === false &&
        variant.defines.PROBE_BLEND_AVAILABLE !== true &&
        variant.defines.REFLECTION_FALLBACK_AVAILABLE !== true &&
        variant.defines.TRANSMISSION_AVAILABLE !== true,
    );
    if (declared === undefined || seen.has(declared.definesKey)) continue;
    const exact = findVariantByKey(manifestEntry, declared.definesKey);
    if (exact !== undefined) {
      seen.add(exact.definesKey);
      selected.push(exact);
    }
  }
  return selected;
}

export function selectStandardPbrTransmissionPrewarmVariants(
  manifestEntry: MaterialShaderManifestEntry | undefined,
  storageBufferCapable: boolean,
  directionalPcssAvailable = true,
  projectorAvailable: boolean = true,
  extendedLightingShaderAvailable = true,
  atmosphereAvailable = false,
): readonly ManifestVariant[] {
  if (manifestEntry === undefined) return [];
  const selected: ManifestVariant[] = [];
  const seen = new Set<string>();
  for (const transmissionAvailable of [false, true]) {
    const declared = manifestEntry.variants.find(
      (variant) =>
        isOrdinaryMaterialVariant(variant) &&
        matchesLightingCapabilityAxes(
          variant.defines,
          extendedLightingShaderAvailable,
          directionalPcssAvailable,
          projectorAvailable,
          atmosphereAvailable,
        ) &&
        variant.defines.FORWARD_INLINE_SSR !== true &&
        variant.defines.GPU_DRIVEN_SCENE_INDEX_AVAILABLE !== true &&
        variant.defines.STORAGE_BUFFER_AVAILABLE === storageBufferCapable &&
        variant.defines.CLUSTER_FORWARD_AVAILABLE === false &&
        variant.defines.VERTEX_COLOR_AVAILABLE === false &&
        variant.defines.PROBE_BLEND_AVAILABLE !== true &&
        variant.defines.TRANSMISSION_AVAILABLE === transmissionAvailable,
    );
    if (declared === undefined)
      throw new Error(
        `Standard material shader manifest lacks exact TRANSMISSION_AVAILABLE=${transmissionAvailable} prewarm variant`,
      );
    const exact = findVariantByKey(manifestEntry, declared.definesKey);
    if (exact === undefined)
      throw new Error(
        `Standard material shader manifest exact lookup failed for TRANSMISSION_AVAILABLE=${transmissionAvailable}`,
      );
    seen.add(exact.definesKey);
    selected.push(exact);
  }
  for (const inlineVariant of selectForwardInlineSsrPrewarmVariants(
    manifestEntry,
    storageBufferCapable,
    directionalPcssAvailable,
    projectorAvailable,
    extendedLightingShaderAvailable,
    atmosphereAvailable,
  )) {
    if (!seen.has(inlineVariant.definesKey)) {
      seen.add(inlineVariant.definesKey);
      selected.push(inlineVariant);
    }
  }
  return selected;
}
