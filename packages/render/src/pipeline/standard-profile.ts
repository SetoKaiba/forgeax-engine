import { RenderGraphError } from '@forgeax/engine-render-graph';
import { type Antialias, isMultisampleAntialias } from '../components/camera';
import type { GlobalSdfGrid } from '../raytracing/global-sdf';
import type { GlobalSdfQueryOptions } from '../raytracing/global-sdf-query';
import type { HwrtDirectionalShadowOptions } from '../raytracing/hwrt-shadow';
import type { RenderPipelineTopology } from '../render-pipeline';
import { type AmbientOcclusionSettings, DEFAULT_AMBIENT_OCCLUSION_METHOD } from '../ssao-config';
import type { StandardOutputContract } from './standard-output/types';
export const STANDARD_PIPELINE_ID = 'forgeax::standard' as const;
/**
 * Largest `StandardProfile.lightCount`: the Cluster's DirectLightSlot array
 * length. The slot array is fixed and lights past it are dropped in canonical
 * order.
 */
export const STANDARD_MAX_LIGHT_COUNT = 1024;
export {
  CLUSTER_GRID_COUNT_WORD_OFFSET_U32,
  CLUSTER_GRID_STRIDE_U32,
  DEFAULT_CLUSTER_GRID,
  LIGHT_INDEX_LIST_CAPACITY,
} from './standard-lighting/layout';

/** Integer local-light budget in `1..STANDARD_MAX_LIGHT_COUNT`. */
export type StandardLightCount = number;

/** Whether `value` is an integer local-light budget in `1..STANDARD_MAX_LIGHT_COUNT`. */
export function isStandardLightCount(value: unknown): value is StandardLightCount {
  return (
    typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= 1 &&
    value <= STANDARD_MAX_LIGHT_COUNT
  );
}
export type StandardVolumetricFogQuality = 'low' | 'high';

interface StandardDiffuseGiCommon {
  /** Ray interval in world units; misses and region exits sample `environment`. */
  readonly maxDistance: number;
  /** Constant miss radiance (linear RGB). */
  readonly environment: readonly [number, number, number];
  /** Lite reflections: world-traced specular indirect from this GI lane's world radiance
   * (exact transport, or the field's radiance cache plus Global SDF/Card rays).
   * Replaces IBL specular (already off under GI); admitted SSR hits replace it by confidence. */
  readonly reflections?: StandardLiteReflections;
}

/** UE LumenReflectionsCombine: dedicated reflection rays below
 * `maxRoughnessToTrace - roughnessFadeLength`, rough specular E(R)/pi above
 * `maxRoughnessToTrace`, linear blend between. Defaults mirror UE (0.4, 0.1). */
export interface StandardLiteReflections {
  /** Perceptual roughness in [0, 1] where dedicated GGX reflection rays end. */
  readonly maxRoughnessToTrace: number;
  /** Fade width in (0, 1]; the blend spans [max - fade, max]. */
  readonly roughnessFadeLength: number;
}

/** Bounded exact-query diffuse reference lane, before cache/gather reconstruction.
 * Raster retains direct/emissive lighting; IBL must be disabled for this lane. */
export interface StandardExactDiffuseGi extends StandardDiffuseGiCommon {
  readonly gather: 'exact';
  readonly maxBounces: number;
  readonly seed: number;
  /** Omit for raw D; reconstruction never changes the ray budget. */
  readonly reconstruction?: 'spatial' | 'temporal' | 'combined';
}

/** One frozen Global SDF region: grid, admission budgets and traversal limits.
 * Shared by probe placement queries and the irradiance-field producer. */
export interface StandardGlobalSdfRegion extends GlobalSdfQueryOptions {
  readonly grid: GlobalSdfGrid;
  readonly maxInstances: number;
  readonly maxFieldBytes: number;
}

/** Native Card capture: per-Card texel resolution, total atlas byte budget and the
 * atlas tiles captured (and, in the irradiance field, re-lit) per frame. */
export interface StandardCardCapture {
  readonly resolution: number;
  readonly maxCaptureBytes: number;
  readonly budget: number;
  /** Card-space bounce probe lattice and atlas update rate. */
  readonly radiosity?: {
    readonly probeSpacing: 4 | 8;
    readonly hemisphereResolution: 3 | 4;
    readonly updateFactor: 64 | 128;
  };
}

/** Lumen-Lite style world irradiance field (UE r.Lumen.IrradianceFieldGather).
 * The probe lattice spans the Global SDF region; every budget is per frame. */
export interface StandardIrradianceField {
  /** Allow native Ray Query when available; false forces software Global SDF. Default: true. */
  readonly hardwareRayTracing?: boolean;
  /** Opt-in real-time HWRT directional direct shadows (soft area sun + MASK cutout + skinned BLAS)
   * with automatic CSM fallback when hardware Ray Query is unavailable or warming up. Default: false. */
  readonly hardwareRayTracedShadows?: boolean | HwrtDirectionalShadowOptions;
  readonly region: StandardGlobalSdfRegion;
  /** World distance between lattice probes (>= region spacing). */
  readonly probeSpacing: number;
  /** Fixed spherical Fibonacci rays traced per updated probe (16..256). */
  readonly raysPerProbe: number;
  /** Probes traced and integrated per frame, round-robin over the lattice. */
  readonly probeBudget: number;
  /** History weight in [0, 1); the first update of a probe writes directly. */
  readonly hysteresis: number;
  /** Card capture plus Card tiles re-lit (direct + radiosity) per frame. */
  readonly cards: StandardCardCapture;
  /** Pixel interpolation resolution; half uses a depth/normal-aware upsample. */
  readonly resolution: 'full' | 'half';
  /** Card texels gather the field (UE r.LumenScene.Radiosity); false is one bounce. */
  readonly radiosity: boolean;
  /** Camera-following probe clipmap. Absent: one fixed lattice spanning the region. */
  readonly clipmap?: StandardProbeClipmap;
}

/** Nested probe windows centred on the camera (UE Lumen radiance-cache clipmaps).
 * Level `l` spaces probes `probeSpacing * 2^l`; a scroll re-traces only the newly
 * exposed slabs, addressed toroidally. `probeBudget` splits over levels by 2^-l. */
export interface StandardProbeClipmap {
  /** Nested levels, 1..4. */
  readonly levels: number;
  /** Probes per axis of every level window, 2..64 each. */
  readonly dimensions: readonly [number, number, number];
}

export interface StandardIrradianceFieldGi extends StandardDiffuseGiCommon {
  readonly gather: 'irradiance-field';
  readonly field: StandardIrradianceField;
}

/** Screen Probe gather (UE r.Lumen.ScreenProbeGather). Probes on the
 * G-buffer trace screen space, then the Global SDF/Card scene; the field is
 * the world fallback and also lights the Card radiance the world trace reads. */
export interface StandardScreenProbes {
  /** Uniform probe tile in pixels (UE DownsampleFactor). */
  readonly downsample: 4 | 8 | 16 | 32;
  /** Adaptive probe capacity as a fraction of uniform probes, in [0, 1]. */
  readonly adaptiveFraction: number;
  /** Candidates per uniform tile, independent of the admitted adaptive budget. Defaults to four. */
  readonly adaptiveCandidates?: 4 | 8 | 16;
  /** 'brdf' culls probe directions below the cosine PDF floor and refines the
   * highest-PDF texels with the freed rays (UE ImportanceSampling). */
  readonly importance: 'uniform' | 'brdf';
  /** HZB march steps (0 = world trace only) and depth thickness relative to view distance. */
  readonly screenTrace: { readonly maxSteps: number; readonly thickness: number };
  /** Probe-space spatial radiance filter passes (0..4). */
  readonly filterPasses: number;
  /** Preintegrate directional radiance per probe before interpolating pixel lighting. */
  readonly irradiance?: 'probe-octahedral' | 'probe-sh3';
  /** Reconstruct from nearby surface probes using screen-space weights. */
  readonly integration?: 'screen-space';
  /** One geometry-weighted irradiance lookup per pixel on supported screen-space receivers. */
  readonly interpolation?: 'stochastic';
  /** Short-range screen AO radius in world units applied to this lane only; 0 disables. */
  readonly shortRangeAo: number;
  /** Dedicated short-range horizon pass shared by pixels in the output footprint. */
  readonly shortRangeAoMode?: 'half-scalar' | 'full-bent';
  /** Shared probe/pixel response budget (1 = no accumulation). One active
   * history uses the full cap; two split it so their steady EMA mean ages
   * sum to maxFrames - 1 rather than doubling the response delay. */
  readonly maxFrames: number;
  /** Independent history controls for diagnosis; omitted lanes default to true. */
  readonly history?: {
    readonly probe?: boolean;
    readonly pixel?: boolean;
    readonly screen?: boolean;
  };
}

export interface MeshDfApproxPolicy {
  readonly receiverBiasVoxels: number;
  readonly expansionVoxels: number;
  readonly maxErrorVoxels: number;
  /** Split into Mesh DF and Global SDF at this distance in world units. */
  readonly nearDistance?: number;
}

export function isMeshDfApproxPolicy(value: unknown): value is MeshDfApproxPolicy {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return false;
  const keys = ['receiverBiasVoxels', 'expansionVoxels', 'maxErrorVoxels', 'nearDistance'];
  if (Object.keys(value).some((key) => !keys.includes(key))) return false;
  const { receiverBiasVoxels, expansionVoxels, maxErrorVoxels, nearDistance } =
    value as MeshDfApproxPolicy;
  const distance = typeof nearDistance === 'number' ? Math.fround(nearDistance) : NaN;
  return (
    [receiverBiasVoxels, expansionVoxels, maxErrorVoxels].every(
      (v) => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 64,
    ) &&
    maxErrorVoxels > 0 &&
    (nearDistance === undefined || (Number.isFinite(distance) && distance >= 2 ** -126))
  );
}

export interface StandardScreenProbeGi extends StandardDiffuseGiCommon {
  readonly gather: 'screen-probe';
  readonly probes: StandardScreenProbes;
  readonly field: StandardIrradianceField;
  /** Opt-in software visibility: near Mesh DF and far Global SDF.
   * Omit for the strict software reference. Hardware Ray Query is independent. */
  readonly softwareTracing?: MeshDfApproxPolicy & { readonly nearDistance: number };
}

/** Build-time baked irradiance volume (UE precomputed volumetric lightmap,
 * gathered like r.Lumen.IrradianceFieldGather). The Catalog `irradiance-volume`
 * asset holds the probes; the frame traces nothing, and every receiver,
 * dynamic or static, samples the same baked D = E / pi. */
export interface StandardBakedDiffuseGi {
  readonly gather: 'baked';
  /** GUID of a cooked `irradiance-volume` Catalog asset. */
  readonly volume: string;
  /** Pixel interpolation resolution; half uses a depth/normal-aware upsample. */
  readonly resolution: 'full' | 'half';
}

/** Diffuse GI gather selector; every lane shares the single additive composite. */
export type StandardDiffuseGi =
  | StandardExactDiffuseGi
  | StandardIrradianceFieldGi
  | StandardScreenProbeGi
  | StandardBakedDiffuseGi;

export interface StandardVolumetricFogProfile {
  readonly quality: StandardVolumetricFogQuality;
  readonly depth: 48 | 64;
  readonly tileSize: 4 | 16;
}

export const STANDARD_POST_STAGE_NAMES = [
  'transparent-blend',
  'bloom',
  'output-transform',
  'fxaa',
  'post-effect',
  'present',
] as const;
/** Explicit bounded placement inputs; traced is eligibility supplied by the caller.
 * Changing identity/generation or seed geometry starts a fresh zero-offset pair. */
export interface StandardProbePlacementSeed {
  readonly id: number;
  readonly generation: number;
  readonly position: readonly [number, number, number];
  readonly cellSize: number;
  readonly traced: boolean;
}

/** One frozen region and a bounded diagnostic query, independent of diffuse GI. */
export interface StandardProbeGlobal extends StandardGlobalSdfRegion {
  /** Equal-area ray texels per axis; total rays remain within the query owner limit. */
  readonly rayResolution: number;
  /** Ray interval length; grid.maxDistance separately bounds composition influence. */
  readonly tMax: number;
  /** Opt-in unlit Card support diagnostic; no scene-color or lighting contribution. */
  readonly cards?: StandardCardCapture;
}
export interface StandardProbePlacement {
  readonly seeds: readonly StandardProbePlacementSeed[];
  readonly global?: StandardProbeGlobal;
}

export interface StandardAtmosphereProfile {
  readonly aerialPerspectiveQuality?: 'fast' | 'rgb';
  /** Fast volume integration starts no closer than the camera near plane. */
  readonly aerialPerspectiveStartM?: number;
  readonly aerialPerspectiveRangeM?: number;
  readonly traceSampleCountScale?: number;
  readonly sampleCountMaxPerSlice?: number;
  readonly skyAtmosphereAffectsHeightFog?: boolean;
  /** Opt in to variable sky-view LUT raymarch steps (4..32). Defaults to false (fixed 64 steps). */
  readonly skyViewVariableSteps?: boolean;
  /** Opt in to quantizing sky-view LUT observer position in meters (0 disables). Defaults to 0. */
  readonly skyViewPositionQuantizationM?: number;
}

export interface StandardProfile {
  /** App configuration revision acknowledged by a submitted scene using this profile. */
  readonly configurationRevision?: number;
  /** Opt in to the desktop UE atmosphere table formats and sampling contract. */
  readonly atmosphereLutModel?: 'ue5-desktop';
  readonly cloudMode0Model?: 'ue5-desktop';
  /** Allocate a separate sky LUT for the environment capture position. */
  readonly realtimeSkyCapture?: boolean;
  /** Concrete budgets derived from the active engine quality selection. */
  readonly quality?: import('../quality').RenderQualityBudgets;
  /** Versioned color ordering; omitted retains the saved V1 pipeline contract. */
  readonly outputContract?: StandardOutputContract;
  /** Merge ready native view raster passes whose shaders only read depth. */
  readonly featureReadOnlyDepthBatching?: boolean;
  /** Run the shared camera depth prepass for Standard Forward. Defaults to true. */
  readonly forwardPrepass?: boolean;
  /** Draw Standard Forward directly to the display surface (1x write or 4x MSAA resolve) using per-fragment tone mapping and display encoding. Disables HDR/post-processing and screen-color consumers. Defaults to false. */
  readonly directOutput?: boolean;
  /** Generate filtered scene color for rough transmission. Defaults to off. */
  readonly roughRefraction?: boolean;
  /** Explicit off/on diagnostic override of the production policy. */
  readonly featureReadOnlyDepthBatchDiagnostic?: boolean;
  readonly pipelineId: typeof STANDARD_PIPELINE_ID;
  readonly lightCount: StandardLightCount;
  /** Graph topology selector; all local lights use the shared Cluster path. */
  readonly renderPath: 'forward' | 'deferred';
  /** Fixed GBuffer contract for every view using this Deferred profile. */
  readonly gbufferFormat?: 'default';
  /** Fast AP stores RGB inscatter and scalar transmittance in a single volume. */
  readonly atmosphere?: StandardAtmosphereProfile | undefined;
  /** Opt-in projected receiver for automatically biased Deferred directional Vogel PCF. */
  readonly deferredDirectionalShadowReceiver?: 'projected';
  /** Allows directional lights to opt into screen-space contact shadows. Defaults to true. */
  readonly contactShadows?: boolean;
  /** Screen projection is the default for eligible Forward views. */
  readonly forwardDirectionalShadowReceiver?: 'screen';
  /** Fade local projected shadows by their estimated screen texel demand. */
  readonly forwardShadowViewFade?: true;
  /** Select the fixed comparison Gather kernel for default square Spot shadows. */
  readonly forwardShadowSpotFilter?: 'gather';
  /** Subsurface kernel samples: low=13, high=25 per axis; defaults to high. */
  readonly subsurfaceQuality?: 'low' | 'high';
  /** Clock written to SurfaceInput.frameTime: 'sample' (default, host sample clock) or 'world-elapsed' (ECS Time.elapsed). */
  readonly surfaceFrameTimeClock?: 'sample' | 'world-elapsed';
  /** Opt in to conditional WGSL `enable f16;` math when the device supports `shader-f16`. Defaults to false. */
  readonly shaderFloat16?: boolean;
  /** Temporal Super Resolution quality mode: 'standard' (default) or 'fast'. */
  readonly tsrQuality?: 'standard' | 'fast';
  /** Rigid deferred surface identity/geometry attachment for transport and inspection. */
  readonly visibleSurface?: boolean;
  readonly diffuseGi?: StandardDiffuseGi;
  readonly probePlacement?: StandardProbePlacement;
  readonly pbr: boolean;
  /** Sample directional environment reflections. Sky SH and diffuse GI are independent. */
  readonly ibl: boolean;
  readonly ambientOcclusion: AmbientOcclusionSettings;
  /** Controls Standard Deferred GPU occlusion; omitted means on. */
  readonly gpuOcclusion?: boolean | undefined;
  /** Opt-in ordering experiment only; omitted preserves production GBuffer order. */
  readonly gbufferBatchOrderDiagnostic?:
    | import('../gpu-driven/gbuffer-order-diagnostic').GBufferOrderDiagnosticConfig
    | undefined;
  /** Renderer-owned 1080p volume profile; tile width/height remain surface-derived. */
  readonly volumetricFog?: StandardVolumetricFogProfile | undefined;
  readonly postStages: typeof STANDARD_POST_STAGE_NAMES;
}

export const DEFAULT_STANDARD_PROFILE: StandardProfile = Object.freeze({
  forwardPrepass: true,
  directOutput: false,
  featureReadOnlyDepthBatching: true,
  roughRefraction: false,
  pipelineId: STANDARD_PIPELINE_ID,
  // Runtime light admission follows the selected profile; physical Cluster
  // capacity comes from the published DirectLightSlot reflection.
  lightCount: STANDARD_MAX_LIGHT_COUNT,
  renderPath: 'forward',
  outputContract: 'standard-output-v2',
  pbr: true,
  ibl: true,
  contactShadows: true,
  ambientOcclusion: Object.freeze({ enabled: true, method: DEFAULT_AMBIENT_OCCLUSION_METHOD }),
  postStages: STANDARD_POST_STAGE_NAMES,
});

export function resolveVolumetricFogProfile(
  profile: Pick<StandardProfile, 'volumetricFog'>,
): StandardVolumetricFogProfile {
  return profile.volumetricFog ?? { quality: 'high', depth: 64, tileSize: 4 };
}

export function forwardDirectOutputActive(profile: StandardProfile | undefined): boolean {
  return profile?.renderPath === 'forward' && profile.directOutput === true;
}

export function forwardPrepassDisabled(profile: StandardProfile | undefined): boolean {
  return (
    profile?.renderPath === 'forward' &&
    (profile.forwardPrepass === false || profile.directOutput === true)
  );
}

/** Project authored requests onto the direct-to-surface Forward contract. */
export function admitForwardDirectOutput(topology: RenderPipelineTopology): RenderPipelineTopology {
  if (!forwardDirectOutputActive(topology.standardProfile)) return topology;
  const ao = topology.config?.ambientOcclusion;
  const antialias = isMultisampleAntialias(topology.camera.antialias)
    ? ('msaa' as const)
    : ('none' as const);
  const {
    inlineSsr: _inline,
    ssr: _ssr,
    projectedDecals: _decals,
    temporal: _temporal,
    output: _output,
    preTemporalEffects: _preTemporal,
    hdrOutputEffects: _hdrOutput,
    transmissionDemand: _transmission,
    transparency: _transparency,
    volumetricFog: _volumetricFog,
    water: _water,
    waterView: _waterView,
    extent: _extent,
    ...rest
  } = topology;
  const {
    dynamicResolution: _drs,
    depthOfField: _dof,
    bloomQuality: _bq,
    bloomPrefilter: _bp,
    ...cameraRest
  } = topology.camera;
  return {
    ...rest,
    ...(topology.reflectionFallback === undefined
      ? {}
      : { reflectionFallback: { enabled: false } }),
    camera: {
      ...cameraRest,
      postProcessing: false,
      antialias,
      bloom: 'off',
      bloomIntensity: 0,
      outline: false,
      lensEffects: false,
      chromaticAberration: false,
      lensFlare: false,
      barrelDistortion: false,
    },
    ...(topology.config === undefined
      ? {}
      : {
          config: {
            ...topology.config,
            postEffects: [],
            ...(ao === undefined ? {} : { ambientOcclusion: { ...ao, enabled: false } }),
          },
        }),
    forwardContactShadows: false,
    forwardCapsuleShadows: false,
    singleLayerMedium: false,
    atmosphere: false,
    atmosphereBackgroundOnly: false,
    ...(topology.forwardDirectionalShadow?.mode === 'screen'
      ? { forwardDirectionalShadow: { mode: 'raw', reason: 'forward-direct-output' } }
      : {}),
  };
}

/** Project authored requests onto the inputs this Forward view will actually produce. */
export function admitForwardPrepassConsumers(
  topology: RenderPipelineTopology,
): RenderPipelineTopology {
  const direct = admitForwardDirectOutput(topology);
  if (!forwardPrepassDisabled(direct.standardProfile)) return direct;
  const ao = direct.config?.ambientOcclusion;
  const disableBlur =
    direct.temporal?.motionBlur === true && isMultisampleAntialias(direct.camera.antialias);
  if (
    !ao?.enabled &&
    !direct.inlineSsr &&
    direct.ssr?.status !== 'admitted' &&
    !direct.forwardContactShadows &&
    !direct.forwardCapsuleShadows &&
    !direct.projectedDecals?.length &&
    direct.forwardDirectionalShadow?.mode !== 'screen' &&
    !disableBlur
  )
    return direct;
  const { inlineSsr: _inline, projectedDecals: _decals, ...rest } = direct;
  return {
    ...rest,
    ...(ao?.enabled
      ? { config: { ...direct.config, ambientOcclusion: { ...ao, enabled: false } } }
      : {}),
    ...(direct.ssr?.status === 'admitted' ? { ssr: undefined } : {}),
    forwardContactShadows: false,
    forwardCapsuleShadows: false,
    ...(direct.forwardDirectionalShadow?.mode === 'screen'
      ? { forwardDirectionalShadow: { mode: 'raw', reason: 'forward-prepass-disabled' } }
      : {}),
    ...(disableBlur ? { temporal: { taa: direct.temporal?.taa === true, motionBlur: false } } : {}),
  };
}

export function standardTopology(
  topology: RenderPipelineTopology,
  profile: StandardProfile = topology.standardProfile ?? DEFAULT_STANDARD_PROFILE,
): RenderPipelineTopology {
  if (
    topology.pipelineId === STANDARD_PIPELINE_ID &&
    topology.standardProfile === profile &&
    topology.config?.ambientOcclusion !== undefined
  )
    return admitForwardPrepassConsumers(topology);
  const config = {
    ...(topology.config ?? {}),
    ambientOcclusion: topology.config?.ambientOcclusion ?? profile.ambientOcclusion,
  };
  return admitForwardPrepassConsumers({
    ...topology,
    pipelineId: STANDARD_PIPELINE_ID,
    standardProfile: profile,
    config,
  });
}

/** Shared by public view admission and direct Standard graph construction. */
export function standardDeferredAntialiasError(
  antialias: Antialias | undefined,
): RenderGraphError | undefined {
  if (!isMultisampleAntialias(antialias)) return undefined;
  return new RenderGraphError({
    code: 'resource-descriptor-invalid',
    expected: 'Standard Deferred uses single-sample geometry',
    hint: 'select Forward or auto for MSAA; select FXAA, SMAA, TAA or TSR for Deferred',
    detail: {
      resourceLabel: 'forgeax::standard',
      field: 'camera.antialias',
      expected: 'single-sample antialias mode for Deferred',
      actual: antialias,
    },
  });
}
