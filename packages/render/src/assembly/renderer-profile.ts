import { isStandardOutputContract } from '../pipeline/standard-output/types';
import {
  isStandardLightCount,
  STANDARD_MAX_LIGHT_COUNT,
  STANDARD_PIPELINE_ID,
  STANDARD_POST_STAGE_NAMES,
} from '../pipeline/standard-profile';
import { validateRenderQualityBudgets } from '../quality';
import {
  freezeDiffuseGi,
  freezeGlobalSdfGrid,
  validateCardCapture,
  validateDiffuseGi,
  validateGlobalSdfRegion,
} from '../raytracing/irradiance-field-plan';
import { RAY_REFERENCE_LIMIT } from '../raytracing/scene';
import type { RenderProfile } from '../render-contract';
import { hasStandardAoKeys, resolveSsaoParameters } from '../ssao-config';

const RENDER_PROFILE_KEYS = new Set([
  'quality',
  'configurationRevision',
  'atmosphereLutModel',
  'cloudMode0Model',
  'realtimeSkyCapture',
  'outputContract',
  'forwardPrepass',
  'directOutput',
  'featureReadOnlyDepthBatching',
  'roughRefraction',
  'featureReadOnlyDepthBatchDiagnostic',
  'pipelineId',
  'lightCount',
  'renderPath',
  'gbufferFormat',
  'atmosphere',
  'deferredDirectionalShadowReceiver',
  'forwardDirectionalShadowReceiver',
  'forwardShadowViewFade',
  'forwardShadowSpotFilter',
  'subsurfaceQuality',
  'surfaceFrameTimeClock',
  'shaderFloat16',
  'tsrQuality',
  'visibleSurface',
  'diffuseGi',
  'probePlacement',
  'pbr',
  'contactShadows',
  'ibl',
  'ambientOcclusion',
  'volumetricFog',
  'gpuOcclusion',
  'gbufferBatchOrderDiagnostic',
  'postStages',
]);

const isPlainRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);
const freezeOpt = <T extends object>(v: T): Readonly<T> => Object.freeze({ ...v });

function validateConfigurationProfile(profile: RenderProfile): string | undefined {
  if (
    profile.configurationRevision !== undefined &&
    (!Number.isSafeInteger(profile.configurationRevision) || profile.configurationRevision < 1)
  )
    return 'configurationRevision must be a positive safe integer';
  if (profile.contactShadows !== undefined && typeof profile.contactShadows !== 'boolean')
    return 'RenderProfile.contactShadows must be boolean';
  const qualityFailure = validateRenderQualityBudgets(profile.quality);
  if (qualityFailure !== undefined) return qualityFailure;
  return undefined;
}

function validateProfileFields(profile: RenderProfile): string | undefined {
  if (typeof profile !== 'object' || profile === null) return 'RenderProfile must be a POD object';
  const unknownKey = Object.keys(profile).find((key) => !RENDER_PROFILE_KEYS.has(key));
  if (unknownKey !== undefined) return `RenderProfile contains unsupported field '${unknownKey}'`;
  if (profile.outputContract !== undefined && !isStandardOutputContract(profile.outputContract))
    return 'RenderProfile.outputContract requires standard-output-v1 or standard-output-v2';
  return undefined;
}

export function validateRenderProfile(profile: RenderProfile): string | undefined {
  if (profile?.renderPath === 'auto')
    return validateRenderProfile({ ...profile, renderPath: 'deferred' });
  const validators: readonly (() => string | undefined)[] = [
    () => validateProfileFields(profile),
    () => validateCloudProfile(profile),
    () => validateConfigurationProfile(profile),
    () => validateStandardPipelineSelection(profile),
    () => validateAtmosphereProfile(profile.atmosphere),
    () => validateVolumetricFogProfile(profile.volumetricFog),
    () => validateDiagnosticFlags(profile),
    () => validateGbufferBatchOrderDiagnostic(profile.gbufferBatchOrderDiagnostic),
    () =>
      profile.visibleSurface === true && profile.renderPath !== 'deferred'
        ? 'Visible surfaces require the Standard deferred path'
        : undefined,
    () => validateProbePlacementProfile(profile),
    () => validateDiffuseGiProfile(profile),
    () => {
      for (const field of ['pbr', 'ibl'] as const)
        if (typeof profile[field] !== 'boolean') return `RenderProfile.${field} must be boolean`;
      return undefined;
    },
    () => validateSsaoProfile(profile),
    () => validatePostStageOrder(profile),
  ];
  for (const run of validators) {
    const failure = run();
    if (failure !== undefined) return failure;
  }
  return undefined;
}

function validateCloudProfile(profile: RenderProfile): string | undefined {
  if (profile.cloudMode0Model !== undefined && profile.cloudMode0Model !== 'ue5-desktop')
    return 'RenderProfile.cloudMode0Model requires ue5-desktop';
  if (profile.atmosphereLutModel !== undefined && profile.atmosphereLutModel !== 'ue5-desktop')
    return 'RenderProfile.atmosphereLutModel requires ue5-desktop';
  if (profile.atmosphereLutModel === 'ue5-desktop' && profile.renderPath !== 'forward')
    return 'The UE5 atmosphere profile requires Standard Forward';
  if (profile.realtimeSkyCapture !== undefined && typeof profile.realtimeSkyCapture !== 'boolean')
    return 'RenderProfile.realtimeSkyCapture must be boolean';
  return undefined;
}

function validatePostStageOrder(profile: RenderProfile): string | undefined {
  const stages = STANDARD_POST_STAGE_NAMES;
  if (
    !Array.isArray(profile.postStages) ||
    profile.postStages.length !== stages.length ||
    stages.some((stage, index) => profile.postStages[index] !== stage)
  ) {
    return 'RenderProfile.postStages must preserve the Standard post stage order';
  }
  return undefined;
}

const SINGLE_VALUE_PROFILE_OPTIONS: readonly (readonly [keyof RenderProfile, unknown, string])[] = [
  [
    'forwardDirectionalShadowReceiver',
    'screen',
    'RenderProfile.forwardDirectionalShadowReceiver must be screen when specified',
  ],
  [
    'forwardShadowViewFade',
    true,
    'RenderProfile.forwardShadowViewFade must be true when specified',
  ],
  [
    'forwardShadowSpotFilter',
    'gather',
    'RenderProfile.forwardShadowSpotFilter must be gather when specified',
  ],
  [
    'deferredDirectionalShadowReceiver',
    'projected',
    'RenderProfile.deferredDirectionalShadowReceiver must be projected when specified',
  ],
];

const ENUM_PROFILE_OPTIONS: readonly (readonly [keyof RenderProfile, readonly string[], string])[] =
  [
    ['subsurfaceQuality', ['low', 'high'], 'RenderProfile.subsurfaceQuality must be low or high'],
    [
      'surfaceFrameTimeClock',
      ['sample', 'world-elapsed'],
      "RenderProfile.surfaceFrameTimeClock must be 'sample' or 'world-elapsed'",
    ],
    ['tsrQuality', ['standard', 'fast'], "RenderProfile.tsrQuality must be 'standard' or 'fast'"],
  ];

function validateStandardPipelineSelection(profile: RenderProfile): string | undefined {
  if (profile.pipelineId !== STANDARD_PIPELINE_ID)
    return `RenderProfile.pipelineId must be '${STANDARD_PIPELINE_ID}'`;
  if (!isStandardLightCount(profile.lightCount))
    return `RenderProfile.lightCount must be an integer from 1 to ${STANDARD_MAX_LIGHT_COUNT}`;
  if (profile.renderPath !== 'forward' && profile.renderPath !== 'deferred')
    return "RenderProfile.renderPath must be 'forward' or 'deferred'";
  if (
    profile.gbufferFormat !== undefined &&
    (profile.renderPath !== 'deferred' || profile.gbufferFormat !== 'default')
  )
    return "RenderProfile.gbufferFormat must be 'default' with renderPath 'deferred'";
  for (const [field, expected, message] of SINGLE_VALUE_PROFILE_OPTIONS) {
    if (profile[field] !== undefined && profile[field] !== expected) return message;
  }
  for (const [field, allowed, message] of ENUM_PROFILE_OPTIONS) {
    const value = profile[field];
    if (value !== undefined && !allowed.includes(value as string)) return message;
  }
  return undefined;
}

function validateAtmosphereProfile(atmosphere: RenderProfile['atmosphere']): string | undefined {
  if (atmosphere === undefined) return;
  if (typeof atmosphere !== 'object' || atmosphere === null)
    return 'RenderProfile.atmosphere must be an object';
  for (const [key, value] of Object.entries(atmosphere)) {
    if (!validAtmosphereSetting(key, value))
      return `RenderProfile.atmosphere contains an invalid '${key}'`;
  }
  return undefined;
}

function validAtmosphereSetting(key: string, value: unknown): boolean {
  switch (key) {
    case 'aerialPerspectiveQuality':
      return value === undefined || value === 'fast' || value === 'rgb';
    case 'skyAtmosphereAffectsHeightFog':
    case 'skyViewVariableSteps':
      return value === undefined || typeof value === 'boolean';
    case 'skyViewPositionQuantizationM':
      return validAtmosphereNumber(value, 0, Number.POSITIVE_INFINITY);
    case 'aerialPerspectiveStartM':
      return validAtmosphereNumber(value, 0, 1e8);
    case 'aerialPerspectiveRangeM':
      return validAtmosphereNumber(value, 1, 1e8);
    case 'traceSampleCountScale':
      return validAtmosphereNumber(value, 0, 32);
    case 'sampleCountMaxPerSlice':
      return (
        value === undefined || (Number.isInteger(value) && validAtmosphereNumber(value, 1, 64))
      );
    default:
      return false;
  }
}

function validAtmosphereNumber(value: unknown, min: number, max: number): boolean {
  return (
    value === undefined ||
    (typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max)
  );
}

function validateVolumetricFogProfile(volume: RenderProfile['volumetricFog']): string | undefined {
  if (volume === undefined) return undefined;
  if (
    !isPlainRecord(volume) ||
    Object.keys(volume).some((key) => !['quality', 'depth', 'tileSize'].includes(key)) ||
    (volume.quality !== 'low' && volume.quality !== 'high') ||
    (volume.depth !== 48 && volume.depth !== 64) ||
    (volume.tileSize !== 4 && volume.tileSize !== 16)
  )
    return 'RenderProfile.volumetricFog requires quality low/high, depth 48/64 and tileSize 4/16';
  return undefined;
}

const OPTIONAL_BOOLEAN_FLAGS = [
  'roughRefraction',
  'forwardPrepass',
  'directOutput',
  'featureReadOnlyDepthBatching',
  'featureReadOnlyDepthBatchDiagnostic',
  'shaderFloat16',
  'visibleSurface',
  'gpuOcclusion',
] as const;

function validateDiagnosticFlags(profile: RenderProfile): string | undefined {
  for (const field of OPTIONAL_BOOLEAN_FLAGS) {
    if (profile[field] !== undefined && typeof profile[field] !== 'boolean')
      return `RenderProfile.${field} must be boolean`;
  }
  if (profile.directOutput === true && profile.renderPath !== 'forward')
    return 'Direct output requires Standard forward';
  return undefined;
}

function validateGbufferBatchOrderDiagnostic(
  diagnostic: RenderProfile['gbufferBatchOrderDiagnostic'],
): string | undefined {
  if (diagnostic === undefined) return undefined;
  if (
    !isPlainRecord(diagnostic) ||
    Object.keys(diagnostic).some((key) => key !== 'order' && key !== 'programDigests') ||
    (diagnostic.order !== 'near' && diagnostic.order !== 'far') ||
    !Array.isArray(diagnostic.programDigests) ||
    diagnostic.programDigests.length > 128 ||
    !diagnostic.programDigests.every(
      (digest) => typeof digest === 'string' && /^sha256:[0-9a-f]{64}$/.test(digest),
    )
  )
    return 'RenderProfile.gbufferBatchOrderDiagnostic requires near/far order and up to 128 audited SHA-256 programDigests';
  return undefined;
}

function validateProbePlacementProfile(profile: RenderProfile): string | undefined {
  const placement = profile.probePlacement;
  if (placement === undefined) return undefined;
  if (
    !isPlainRecord(placement) ||
    Object.keys(placement).some((key) => !['seeds', 'global'].includes(key))
  )
    return 'Probe placement requires one seeds/global configuration object';
  const seeds = placement.seeds;
  if (profile.renderPath !== 'deferred') return 'Probe placement requires Standard deferred';
  if (
    !Array.isArray(seeds) ||
    seeds.length < 1 ||
    seeds.length > 4096 ||
    new Set(seeds.map((seed) => seed?.id)).size !== seeds.length ||
    !seeds.every(validProbeSeed)
  )
    return 'Probe placement requires 1..4096 unique nonzero u32 seed identities/generations, finite positions, bounded positive cells and explicit traced eligibility';
  return validateGlobalProbes(placement.global, seeds);
}

/** Is a seed a closed record with u32 identity, finite position, bounded cell and traced flag? */
function validProbeSeed(
  seed: NonNullable<RenderProfile['probePlacement']>['seeds'][number],
): boolean {
  return !(
    typeof seed !== 'object' ||
    seed === null ||
    Object.keys(seed).some(
      (key) => !['id', 'generation', 'position', 'cellSize', 'traced'].includes(key),
    ) ||
    ![seed.id, seed.generation].every((v) => Number.isInteger(v) && v > 0 && v <= 0xffffffff) ||
    typeof seed.traced !== 'boolean' ||
    !Array.isArray(seed.position) ||
    seed.position.length !== 3 ||
    !seed.position.every(
      (v: unknown) =>
        typeof v === 'number' && Number.isFinite(Math.fround(v)) && Math.abs(v) < 1e30,
    ) ||
    typeof seed.cellSize !== 'number' ||
    !(Math.fround(seed.cellSize) > 1e-20 && Math.fround(seed.cellSize) < 1e20)
  );
}

function validateGlobalProbes(
  global: NonNullable<RenderProfile['probePlacement']>['global'],
  seeds: NonNullable<RenderProfile['probePlacement']>['seeds'],
): string | undefined {
  if (global === undefined) return undefined;
  const region = validateGlobalSdfRegion(global, ['rayResolution', 'tMax', 'cards']);
  if (!region.ok) return region.error.detail.cause;
  if (
    !Number.isInteger(global.rayResolution) ||
    global.rayResolution < 1 ||
    global.rayResolution > 256 ||
    seeds.length * global.rayResolution ** 2 > RAY_REFERENCE_LIMIT ||
    !(Math.fround(global.tMax) >= 2 ** -126 && Math.fround(global.tMax) < 1e30) ||
    seeds.some((seed) => seed.position.some((v: number) => Math.abs(v) + global.tMax >= 1e30))
  )
    return 'Global probes require 1..256 ray texels/axis within the query ray limit and finite normal f32 endpoints';
  if (global.cards !== undefined) {
    const cards = validateCardCapture(global.cards);
    if (!cards.ok) return cards.error.detail.cause;
  }
  return undefined;
}

function validateDiffuseGiProfile(profile: RenderProfile): string | undefined {
  if (profile.diffuseGi === undefined) return undefined;
  const gi = validateDiffuseGi(profile.diffuseGi);
  if (!gi.ok) return gi.error.detail.cause;
  if (profile.renderPath !== 'deferred' || !profile.pbr) return 'Diffuse GI requires deferred PBR';
  return undefined;
}

function validateSsaoProfile(profile: RenderProfile): string | undefined {
  const settings = profile.ambientOcclusion;
  if (!isPlainRecord(settings) || typeof settings.enabled !== 'boolean')
    return 'RenderProfile.ambientOcclusion requires a boolean enabled field';
  if (!hasStandardAoKeys(settings))
    return 'Use Standard SSAO or GTAO on indirect lighting; remove legacy AO parameters';
  const resolved = resolveSsaoParameters(settings);
  if (!resolved.ok) return resolved.error.hint;
  if (Object.keys(settings).some((key) => key !== 'enabled' && !Object.hasOwn(resolved.value, key)))
    return 'RenderProfile.ambientOcclusion contains an unsupported parameter';
  return undefined;
}

export function freezeRenderProfile(profile: RenderProfile): RenderProfile {
  const { atmosphere, quality, gbufferBatchOrderDiagnostic: batchOrder, probePlacement } = profile;
  const { diffuseGi, ambientOcclusion, volumetricFog } = profile;
  const forceVisibleSurface =
    probePlacement !== undefined ||
    diffuseGi?.gather === 'exact' ||
    (diffuseGi?.gather === 'screen-probe' && diffuseGi.field.hardwareRayTracing === false);
  return Object.freeze({
    ...profile,
    ...(atmosphere === undefined ? {} : { atmosphere: freezeOpt(atmosphere) }),
    ...(quality === undefined
      ? {}
      : {
          quality: Object.freeze({
            ...quality,
            ambientOcclusion: Object.freeze({ ...quality.ambientOcclusion }),
            ssr: Object.freeze({ ...quality.ssr }),
          }),
        }),
    ...(batchOrder === undefined
      ? {}
      : {
          gbufferBatchOrderDiagnostic: Object.freeze({
            order: batchOrder.order,
            programDigests: Object.freeze([...batchOrder.programDigests]),
          }),
        }),
    ...(probePlacement === undefined
      ? {}
      : {
          probePlacement: Object.freeze({
            seeds: Object.freeze(
              probePlacement.seeds.map((seed) =>
                Object.freeze({
                  ...seed,
                  position: Object.freeze([...seed.position]) as readonly [number, number, number],
                }),
              ),
            ),
            ...(probePlacement.global === undefined
              ? {}
              : {
                  global: Object.freeze({
                    ...probePlacement.global,
                    ...(probePlacement.global.cards === undefined
                      ? {}
                      : { cards: freezeOpt(probePlacement.global.cards) }),
                    grid: freezeGlobalSdfGrid(probePlacement.global.grid),
                  }),
                }),
          }),
        }),
    ...(forceVisibleSurface ? { visibleSurface: true } : {}),
    ...(diffuseGi === undefined ? {} : { diffuseGi: freezeDiffuseGi(diffuseGi) }),
    ambientOcclusion: Object.freeze({
      ...ambientOcclusion,
      ...(ambientOcclusion.gtao === undefined ? {} : { gtao: freezeOpt(ambientOcclusion.gtao) }),
    }),
    ...(volumetricFog === undefined ? {} : { volumetricFog: freezeOpt(volumetricFog) }),
    postStages: Object.freeze([...profile.postStages]) as RenderProfile['postStages'],
  });
}
