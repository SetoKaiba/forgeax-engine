import { isStandardOutputContract } from '../pipeline/standard-output/types';
import {
  isStandardLightCount,
  STANDARD_MAX_LIGHT_COUNT,
  STANDARD_PIPELINE_ID,
  STANDARD_POST_STAGE_NAMES,
  type StandardGiProfile,
} from '../pipeline/standard-profile';
import { validateRenderQualityBudgets } from '../quality';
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
  'gi',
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
    () => validateGiProfile(profile.gi),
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

const LUMEN_GI_KEYS = new Set([
  'mode',
  'gather',
  'reflectionsEnabled',
  'giIntensity',
  'reflectionsIntensity',
  'raysPerProbe',
  'maxDistance',
  'maxReflectionRoughness',
  'temporalAlpha',
  'bounceFill',
  'aoRadius',
  'aoIntensity',
  'skyColor',
  'skyIntensity',
]);

function isFiniteInRange(value: unknown, min: number, max: number): boolean {
  return typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max;
}

function validLumenGiScalarRange(key: string, value: unknown): boolean | undefined {
  switch (key) {
    case 'giIntensity':
    case 'reflectionsIntensity':
    case 'skyIntensity':
      return isFiniteInRange(value, 0, 100);
    case 'maxDistance':
      return isFiniteInRange(value, 0.5, 10_000);
    case 'maxReflectionRoughness':
    case 'bounceFill':
      return isFiniteInRange(value, 0, 1);
    case 'temporalAlpha':
      return isFiniteInRange(value, 1e-4, 1);
    case 'aoRadius':
      return isFiniteInRange(value, 0, 64);
    case 'aoIntensity':
      return isFiniteInRange(value, 0, 8);
    default:
      return undefined;
  }
}

function validLumenGiOption(key: string, value: unknown): boolean {
  if (value === undefined) return true;
  const scalarOk = validLumenGiScalarRange(key, value);
  if (scalarOk !== undefined) return scalarOk;
  switch (key) {
    case 'mode':
      return value === 'lumen-hwrt';
    case 'gather':
      return value === 'screen-probe' || value === 'irradiance-field';
    case 'reflectionsEnabled':
      return typeof value === 'boolean';
    case 'raysPerProbe':
      return value === 1 || value === 2 || value === 3 || value === 4;
    case 'skyColor':
      return (
        Array.isArray(value) &&
        value.length === 3 &&
        value.every((c) => isFiniteInRange(c, 0, 1000))
      );
    default:
      return false;
  }
}

function validateGiProfile(gi: RenderProfile['gi']): string | undefined {
  if (gi === undefined) return undefined;
  if (!isPlainRecord(gi)) return 'RenderProfile.gi must be an object';
  const raw: Record<string, unknown> = gi;
  const mode = raw.mode;
  if (mode === 'off') {
    const extra = Object.keys(raw).find((key) => key !== 'mode');
    return extra === undefined
      ? undefined
      : `RenderProfile.gi mode 'off' does not accept '${extra}'`;
  }
  if (mode !== 'lumen-hwrt') {
    return "RenderProfile.gi.mode must be 'off' or 'lumen-hwrt'";
  }
  for (const [key, value] of Object.entries(raw)) {
    if (!LUMEN_GI_KEYS.has(key)) return `RenderProfile.gi contains unsupported field '${key}'`;
    if (!validLumenGiOption(key, value)) return `RenderProfile.gi.${key} is invalid`;
  }
  return undefined;
}

function freezeGiProfile(gi: StandardGiProfile): StandardGiProfile {
  if (gi.mode === 'off') return Object.freeze({ mode: 'off' });
  return Object.freeze({
    ...gi,
    ...(gi.skyColor === undefined
      ? {}
      : { skyColor: Object.freeze([...gi.skyColor]) as readonly [number, number, number] }),
  });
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
  const { atmosphere, quality, gbufferBatchOrderDiagnostic: batchOrder } = profile;
  const { gi, ambientOcclusion, volumetricFog } = profile;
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
    ...(gi === undefined ? {} : { gi: freezeGiProfile(gi) }),
    ambientOcclusion: Object.freeze({
      ...ambientOcclusion,
      ...(ambientOcclusion.gtao === undefined ? {} : { gtao: freezeOpt(ambientOcclusion.gtao) }),
    }),
    ...(volumetricFog === undefined ? {} : { volumetricFog: freezeOpt(volumetricFog) }),
    postStages: Object.freeze([...profile.postStages]) as RenderProfile['postStages'],
  });
}
