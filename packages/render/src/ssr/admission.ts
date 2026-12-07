import { isStandardPbrMaterialShader } from '../pbr-shader-ids';
import type { CameraSnapshot } from '../render-contract';
/**
 * Consumer-only SSR M0 admission.
 *
 * This module consumes detached producer receipts. It owns no capture,
 * device, graph, or recovery handle and therefore cannot repair a missing
 * producer. A complete receipt set is the only route to an admitted result.
 */

import {
  R32FLOAT_MIP_SAMPLED_RENDER_PROFILE,
  R32FLOAT_RENDER_PROBE_STAGES,
  type RhiTextureFormatCapabilityReceipt,
  validateR32FloatReceipt,
} from '@forgeax/engine-rhi';
import { err, ok, type Result } from '@forgeax/engine-types';
import type { ScreenSpaceReflectionData } from '../components/screen-space-reflection';
import { definedProps } from '../gpu-resource';
import type { ReflectionFallbackReceipt } from '../inspection-types';
import type {
  SsrConfigField,
  SsrConfigInvalidError,
  SsrConfigRange,
  SsrOwnerRecoveryAction,
  SsrSceneInputWithheld,
  SsrSceneInputWithheldReason,
  SsrSpatialUnavailableReason,
  SsrUnavailableError,
} from './errors';

export const SSR_FORMAT_PROFILE = 'r32float-mip-sampled-storage' as const;

export const SSR_FORMAT_STAGES = Object.freeze([
  'texture-create',
  'mip-view',
  'sampled-storage-bind-group',
  'pipeline-bind',
  'finish',
  'submit',
  'completion',
  'readback',
] as const);

/** Exact build identity shared by the producer, RHI and SSR consumer. */
export type SsrAdmissionIdentity = Readonly<{
  readonly sourceHead: string;
  readonly sourceTree: string;
  readonly lockSha256: string;
  readonly buildSha256: string;
}>;

/**
 * The admission input is the real renderer owner receipt plus the one
 * integration identity supplied by the host. It deliberately does not
 * recreate submitted/source/LKG boolean flags.
 */
export type SsrReflectionFallbackReceipt = ReflectionFallbackReceipt & {
  readonly identity: SsrAdmissionIdentity;
};

/** RHI capability receipt with the same host-supplied integration identity. */
export type SsrFormatReceipt = RhiTextureFormatCapabilityReceipt & {
  readonly identity: SsrAdmissionIdentity;
};

export interface SsrTemporalReceipt {
  readonly identity: SsrAdmissionIdentity;
  readonly successfulSubmit: true;
  readonly generation: number;
}

export interface SsrAdmissionWork {
  readonly attachmentCount: number;
  readonly passCount: number;
  readonly bindingCount: number;
  readonly resourceCount: number;
  readonly historyCount: 0;
  readonly temporalDemand: 0;
}

export interface SsrAdmissionBudget {
  readonly probeExecutions: 0 | 1;
  readonly resetCount: 0;
  readonly rebuildCount: 0;
}

export interface SsrAdmissionFailure {
  readonly code:
    | 'ssr-not-requested'
    | 'ssr-reflection-fallback-unavailable'
    | 'ssr-format-unavailable'
    | 'ssr-temporal-unavailable'
    | 'ssr-receipt-identity-mismatch'
    | 'ssr-receipt-stale';
  readonly expected: string;
  readonly hint: string;
  readonly detail: Readonly<{
    readonly owner: 'producer' | 'format' | 'temporal' | 'consumer';
    /** Owner-directed action an AI consumer can take without parsing hint text. */
    readonly action: SsrOwnerRecoveryAction;
    readonly generation?: number;
    readonly identityField?: keyof SsrAdmissionIdentity;
  }>;
}

export type SsrAdmissionResult = {
  readonly identity: SsrAdmissionIdentity | undefined;
  readonly generation: number;
  readonly work: SsrAdmissionWork;
  readonly budget: SsrAdmissionBudget;
} & (
  | { readonly status: 'admitted'; readonly failure?: undefined }
  | { readonly status: 'fallback-only'; readonly failure: SsrAdmissionFailure }
);

export interface SsrAdmissionInput {
  readonly requested: boolean;
  readonly identity: SsrAdmissionIdentity;
  readonly reflectionFallback?: SsrReflectionFallbackReceipt;
  readonly format?: SsrFormatReceipt;
  readonly temporal?: SsrTemporalReceipt;
  readonly previousGeneration?: number;
}

/** Public renderer projection consumed by the parent SSR feature. */
export interface SsrDependenciesInspection {
  readonly status: 'admitted' | 'fallback-only';
  /** Absent until the host binds an exact source/tree/lock/build identity. */
  readonly identity: SsrAdmissionIdentity | undefined;
  readonly requested: boolean;
  readonly reflectionFallback: ReflectionFallbackReceipt | undefined;
  readonly format: SsrFormatReceipt | undefined;
  readonly temporal: SsrTemporalReceipt | undefined;
  readonly admission: SsrAdmissionResult;
  readonly work: SsrAdmissionWork;
  readonly budget: SsrAdmissionBudget;
  readonly failure: SsrAdmissionFailure | undefined;
}

const ZERO_WORK: SsrAdmissionWork = Object.freeze({
  attachmentCount: 0,
  passCount: 0,
  bindingCount: 0,
  resourceCount: 0,
  historyCount: 0,
  temporalDemand: 0,
});

const ADMITTED_WORK: SsrAdmissionWork = Object.freeze({
  attachmentCount: 1,
  passCount: 1,
  bindingCount: 1,
  resourceCount: 1,
  historyCount: 0,
  temporalDemand: 0,
});

const ZERO_BUDGET: SsrAdmissionBudget = Object.freeze({
  probeExecutions: 0,
  resetCount: 0,
  rebuildCount: 0,
});

const ADMITTED_BUDGET: SsrAdmissionBudget = Object.freeze({
  probeExecutions: 1,
  resetCount: 0,
  rebuildCount: 0,
});

function identityFieldMismatch(
  expected: SsrAdmissionIdentity,
  actual: SsrAdmissionIdentity,
): keyof SsrAdmissionIdentity | undefined {
  for (const field of ['sourceHead', 'sourceTree', 'lockSha256', 'buildSha256'] as const) {
    if (expected[field] !== actual[field]) return field;
  }
  return undefined;
}

function blocked(
  identity: SsrAdmissionIdentity | undefined,
  failure: SsrAdmissionFailure,
  generation = 0,
): SsrAdmissionResult {
  return Object.freeze({
    status: 'fallback-only',
    identity,
    generation,
    work: ZERO_WORK,
    budget: ZERO_BUDGET,
    failure,
  });
}

function failure(
  code: SsrAdmissionFailure['code'],
  owner: SsrAdmissionFailure['detail']['owner'],
  hint: string,
  detail: Omit<SsrAdmissionFailure['detail'], 'owner' | 'action'> = {},
): SsrAdmissionFailure {
  const action: SsrOwnerRecoveryAction = recoveryActionFor(code);
  return Object.freeze({
    code,
    expected: 'all producer, format, and temporal receipts share one admitted identity',
    hint,
    detail: Object.freeze({ owner, action, ...detail }),
  });
}

function recoveryActionFor(code: SsrAdmissionFailure['code']): SsrOwnerRecoveryAction {
  return code === 'ssr-reflection-fallback-unavailable' || code === 'ssr-receipt-identity-mismatch'
    ? 'rebuild'
    : 'retry';
}

function receiptFailure(
  input: SsrAdmissionInput,
  receipt: { readonly identity: SsrAdmissionIdentity },
  owner: SsrAdmissionFailure['detail']['owner'],
): SsrAdmissionResult | undefined {
  const field = identityFieldMismatch(input.identity, receipt.identity);
  if (field === undefined) return undefined;
  return blocked(
    input.identity,
    failure('ssr-receipt-identity-mismatch', owner, 'rebuild the owner receipt for this identity', {
      identityField: field,
    }),
  );
}

const isNonNegInt = (n: number): boolean => Number.isInteger(n) && n >= 0;

function validFallback(receipt: SsrReflectionFallbackReceipt | undefined): boolean {
  return (
    receipt !== undefined &&
    receipt.candidateVisible === false &&
    Number.isFinite(receipt.coverage) &&
    receipt.coverage >= 0 &&
    receipt.coverage <= 1 &&
    (receipt.sourceKey === undefined || receipt.sourceKey.length > 0) &&
    (receipt.extent === undefined ||
      (receipt.extent.length === 3 &&
        receipt.extent.every((value) => Number.isFinite(value) && value > 0))) &&
    isNonNegInt(receipt.sourceGeneration) &&
    isNonNegInt(receipt.projectionGeneration) &&
    isNonNegInt(receipt.deviceGeneration) &&
    receipt.brdfSignature === 'standard-pbr-ibl-v1' &&
    (((receipt.source === 'probe' || receipt.source === 'skylight') &&
      (receipt.state === 'active' || receipt.state === 'lkg')) ||
      (receipt.source === 'neutral' && receipt.state === 'neutral'))
  );
}

function validFormat(receipt: SsrFormatReceipt | undefined): boolean {
  if (
    (receipt?.profile !== SSR_FORMAT_PROFILE &&
      receipt?.profile !== R32FLOAT_MIP_SAMPLED_RENDER_PROFILE) ||
    receipt.verdict !== 'admitted' ||
    receipt.evidence !== 'real' ||
    !isNonNegInt(receipt.deviceGeneration)
  ) {
    return false;
  }
  const stages =
    receipt.profile === R32FLOAT_MIP_SAMPLED_RENDER_PROFILE
      ? R32FLOAT_RENDER_PROBE_STAGES
      : SSR_FORMAT_STAGES;
  if (
    !stages.every((stage) =>
      receipt.stages.some((entry) => entry.stage === stage && entry.verdict === 'admitted'),
    )
  ) {
    return false;
  }
  return validateR32FloatReceipt(receipt).ok;
}

function validTemporal(receipt: SsrTemporalReceipt | undefined): boolean {
  return receipt?.successfulSubmit === true && isNonNegInt(receipt.generation);
}

export function admitSsrM0(input: SsrAdmissionInput): SsrAdmissionResult {
  const block = (
    code: SsrAdmissionFailure['code'],
    owner: SsrAdmissionFailure['detail']['owner'],
    hint: string,
    generation = 0,
    detail?: Omit<SsrAdmissionFailure['detail'], 'owner' | 'action'>,
  ) => blocked(input.identity, failure(code, owner, hint, detail), generation);
  const checkReceipt = <R extends { readonly identity: SsrAdmissionIdentity }>(
    receipt: R | undefined,
    owner: SsrAdmissionFailure['detail']['owner'],
    code: SsrAdmissionFailure['code'],
    invalidHint: string,
    valid: (value: R) => boolean,
    generation: number,
  ): SsrAdmissionResult | undefined =>
    receipt === undefined
      ? undefined
      : (receiptFailure(input, receipt, owner) ??
        (valid(receipt) ? undefined : block(code, owner, invalidHint, generation)));

  if (!input.requested)
    return block('ssr-not-requested', 'consumer', 'request SSR before evaluating M0 admission');
  const fallback = input.reflectionFallback;
  if (fallback === undefined)
    return block(
      'ssr-reflection-fallback-unavailable',
      'producer',
      'use LKG, Skylight, or neutral',
    );
  const gen = fallback.projectionGeneration;
  const fallbackErr = checkReceipt(
    fallback,
    'producer',
    'ssr-reflection-fallback-unavailable',
    'inspect and rebuild the producer receipt',
    validFallback,
    gen,
  );
  if (fallbackErr !== undefined) return fallbackErr;
  if (input.format === undefined)
    return block(
      'ssr-format-unavailable',
      'format',
      'probe the exact format profile for this device',
      gen,
    );
  const formatErr = checkReceipt(
    input.format,
    'format',
    'ssr-format-unavailable',
    'complete the full r32float profile probe',
    validFormat,
    gen,
  );
  if (formatErr !== undefined) return formatErr;
  // Prior submitted history is optional for fresh spatial SSR. If supplied,
  // its identity and validity still obey the temporal owner's contract.
  const temporalErr = checkReceipt(
    input.temporal,
    'temporal',
    'ssr-temporal-unavailable',
    'inspect and rebuild the temporal receipt',
    validTemporal,
    gen,
  );
  if (temporalErr !== undefined) return temporalErr;
  if (input.previousGeneration !== undefined && input.previousGeneration !== gen)
    return block(
      'ssr-receipt-stale',
      'consumer',
      'discard stale completion and reinspect the owners',
      gen,
      { generation: gen },
    );
  return Object.freeze({
    status: 'admitted',
    identity: input.identity,
    generation: gen,
    work: ADMITTED_WORK,
    budget: ADMITTED_BUDGET,
  });
}

/**
 * Joins the live owner projections at the renderer boundary. The only casts
 * here add the host identity to receipts that otherwise remain canonical RHI
 * or ReflectionProbe PODs; no producer fact is copied or renamed.
 */
export function projectSsrDependencies(input: {
  readonly requested: boolean;
  readonly identity: SsrAdmissionIdentity | undefined;
  readonly reflectionFallback: ReflectionFallbackReceipt | undefined;
  readonly format: RhiTextureFormatCapabilityReceipt | undefined;
  readonly temporal: { readonly successfulSubmit: true; readonly generation: number } | undefined;
  readonly previousGeneration?: number;
}): SsrDependenciesInspection {
  const identity = input.identity;
  const reflectionFallback =
    identity === undefined || input.reflectionFallback?.identity === undefined
      ? undefined
      : (input.reflectionFallback as SsrReflectionFallbackReceipt);
  const format =
    identity === undefined || input.format === undefined
      ? undefined
      : ({ ...input.format, identity } satisfies SsrFormatReceipt);
  const temporal =
    identity === undefined || input.temporal === undefined
      ? undefined
      : ({ identity, ...input.temporal } satisfies SsrTemporalReceipt);
  const admission =
    identity === undefined
      ? blocked(
          undefined,
          failure(
            input.requested ? 'ssr-receipt-identity-mismatch' : 'ssr-not-requested',
            'consumer',
            input.requested
              ? 'bind the exact source, tree, lock, and build identity before admission'
              : 'request SSR before evaluating M0 admission',
            input.requested ? { identityField: 'sourceHead' } : {},
          ),
        )
      : admitSsrM0(
          definedProps({
            requested: input.requested,
            identity,
            reflectionFallback,
            format,
            temporal,
            previousGeneration: input.previousGeneration,
          }),
        );
  return Object.freeze({
    status: admission.status,
    identity,
    requested: input.requested,
    reflectionFallback: input.reflectionFallback,
    format,
    temporal,
    admission,
    work: admission.work,
    budget: admission.budget,
    failure: admission.failure,
  });
}

export function zeroSsrAdmissionWork(): SsrAdmissionWork {
  return ZERO_WORK;
}

/**
 * Projects the admission decision into the existing temporal reset seam.
 * Admission never creates temporal history; only a changed committed
 * producer generation can request a reset through the coordinator.
 */
export function resolveSsrAdmissionGeneration(
  previousGeneration: number | undefined,
  nextGeneration: number | undefined,
): { readonly changed: boolean; readonly generation: number | undefined } {
  return {
    changed:
      previousGeneration !== undefined &&
      nextGeneration !== undefined &&
      previousGeneration !== nextGeneration,
    generation: nextGeneration,
  };
}

/** Standard spatial lanes that may consume an SSR candidate. */
export type SsrSpatialLane = 'clustered' | 'deferred' | 'direct' | 'cpu-webgl2' | 'forward';

/** Capability facts required by the M1 spatial path. */
export interface SsrSpatialCapabilities {
  readonly compute: boolean;
  readonly storageTexture: boolean;
  readonly rgba16floatRenderable: boolean;
  readonly r32floatSampledStorage: boolean;
  readonly r32floatSampledRender?: boolean;
  readonly maxColorAttachments?: number;
  readonly maxSampledTexturesPerShaderStage?: number;
}

/** Detached owner facts consumed by spatial admission. */
export interface SsrSpatialEnvironment {
  readonly forwardPrepass?: boolean | undefined;
  readonly directOutput?: boolean | undefined;
  readonly lane: SsrSpatialLane;
  readonly inline?: boolean;
  readonly m0: Pick<SsrAdmissionResult, 'status'>;
  readonly sceneInputs: boolean;
  /** The renderable that withholds `sceneInputs`, reported in the failure detail. */
  readonly sceneInputWithheld?: SsrSceneInputWithheld;
  /** Forward Water supplies real 4x surface facts and a matched 1x handoff. */
  readonly pairedMsaaSurface?: boolean;
  /** Current-frame motion/coverage producer, not reusable previous-frame history. */
  readonly temporal: boolean;
  readonly reflectionFallback: boolean;
  readonly capabilities: SsrSpatialCapabilities;
  /** Recovery readiness is optional for callers that have no recovery fault. */
  readonly recovery?: boolean;
}

/** The only camera fields used by the spatial admission owner. */
export type SsrSpatialCamera = Pick<
  CameraSnapshot,
  'projection' | 'near' | 'far' | 'screenSpaceReflection'
>;

export type SsrSpatialStatus =
  | 'not-requested'
  | 'requested'
  | 'admitted'
  | 'fallback-only'
  | 'structural-only';

export interface SsrSpatialAdmissionBase {
  readonly status: SsrSpatialStatus;
  readonly lane: SsrSpatialLane;
  readonly config: ScreenSpaceReflectionData | undefined;
  readonly viewRange: number;
  readonly work: SsrAdmissionWork;
}

export type SsrSpatialAdmission =
  | (SsrSpatialAdmissionBase & {
      readonly status: 'not-requested' | 'requested';
      readonly failure?: undefined;
    })
  | (SsrSpatialAdmissionBase & {
      readonly status: 'admitted';
      readonly inline?: true;
      readonly config: ScreenSpaceReflectionData;
      readonly failure?: undefined;
    })
  | (SsrSpatialAdmissionBase & {
      readonly status: 'fallback-only' | 'structural-only';
      readonly failure: SsrConfigInvalidError | SsrUnavailableError;
    });

// The material borrows the shared Hi-Z and color history. It owns no raster
// attachment or separate trace/composition pass; shared producers have their own roster.
const INLINE_SPATIAL_WORK: SsrAdmissionWork = Object.freeze({
  ...ZERO_WORK,
  bindingCount: 2,
});

const ADMITTED_SPATIAL_WORK: SsrAdmissionWork = Object.freeze({
  attachmentCount: 3,
  passCount: 4,
  bindingCount: 4,
  resourceCount: 3,
  historyCount: 0,
  temporalDemand: 0,
});

function configError(
  field: SsrConfigField,
  value: number,
  range: SsrConfigRange,
): SsrConfigInvalidError {
  const left = range.minInclusive ? '[' : '(';
  const right = range.maxInclusive ? ']' : ')';
  return Object.freeze({
    code: 'ssr-config-invalid',
    expected: `finite ${field} in ${left}${range.min}, ${range.max}${right}`,
    hint: `set ${field} to a finite value inside the reported range before retrying`,
    detail: Object.freeze({ field, value, range: Object.freeze(range) }),
  });
}

function checkRange(
  field: SsrConfigField,
  value: number,
  range: SsrConfigRange,
): SsrConfigInvalidError | undefined {
  const below = range.minInclusive ? value < range.min : value <= range.min;
  const above = range.maxInclusive ? value > range.max : value >= range.max;
  return !Number.isFinite(value) || below || above ? configError(field, value, range) : undefined;
}

/** Validate one schema-derived component value against the active view. */
export function validateScreenSpaceReflection(
  config: ScreenSpaceReflectionData,
  input: { readonly viewRange: number },
): Result<ScreenSpaceReflectionData, SsrConfigInvalidError> {
  const viewRange = input.viewRange;
  const maxDistRange: SsrConfigRange = {
    min: 0,
    minInclusive: false,
    max: viewRange,
    maxInclusive: true,
  };
  if (!Number.isFinite(viewRange) || viewRange <= 0) {
    return err(configError('maxDistance', config.maxDistance, maxDistRange));
  }
  const failure =
    checkRange('maxDistance', config.maxDistance, maxDistRange) ??
    checkRange('thickness', config.thickness, {
      min: 0,
      minInclusive: false,
      max: config.maxDistance,
      maxInclusive: true,
    }) ??
    checkRange('maxRoughness', config.maxRoughness, {
      min: 0,
      minInclusive: true,
      max: 1,
      maxInclusive: true,
    }) ??
    (config.resolutionScale === undefined
      ? undefined
      : checkRange('resolutionScale', config.resolutionScale, {
          min: 0,
          minInclusive: false,
          max: 1,
          maxInclusive: true,
        }));
  if (failure !== undefined) return err(failure);
  return ok(
    Object.freeze({
      maxDistance: config.maxDistance,
      thickness: config.thickness,
      maxRoughness: config.maxRoughness,
      ...(config.resolutionScale === undefined ? {} : { resolutionScale: config.resolutionScale }),
    }),
  );
}

/** Compose camera-authored SSR resolutionScale with quality tier budgets. */
export function resolveEffectiveSsrQuality(
  quality: import('../quality').RenderQualityBudgets['ssr'] | undefined,
  config: ScreenSpaceReflectionData | undefined,
): import('../quality').RenderQualityBudgets['ssr'] | undefined {
  const authorScale = config?.resolutionScale;
  if (
    authorScale === undefined ||
    !Number.isFinite(authorScale) ||
    authorScale <= 0 ||
    authorScale >= 1
  )
    return quality;
  const effectiveScale = Math.min(quality?.resolutionScale ?? 1, authorScale);
  if (quality?.resolutionScale === effectiveScale) return quality;
  return {
    resolutionScale: effectiveScale as 0.5 | 1,
    hizIterations: quality?.hizIterations ?? 64,
    linearIterations: quality?.linearIterations ?? 1024,
    refineSteps: quality?.refineSteps ?? 5,
    ...(quality?.quality === undefined ? {} : { quality: quality.quality }),
  };
}

const SPATIAL_RECOVERY: Partial<Record<SsrSpatialUnavailableReason, string>> = {
  'forward-direct-output': 'disable directOutput on the Standard profile',
  'forward-prepass-disabled': 'enable forwardPrepass on the Standard profile',
  'lane-unsupported': 'select a perspective clustered or deferred Standard lane',
  'projection-unsupported': 'select a perspective clustered or deferred Standard lane',
  'reflection-fallback-unavailable': 'repair the submitted reflection fallback owner receipt',
  'temporal-unavailable': 'submit the matching temporal-v1 producer receipt',
  'recovery-unavailable': 'complete device and producer recovery before retrying',
};

const SCENE_INPUT_REQUIREMENT: Readonly<
  Record<SsrSceneInputWithheldReason | 'unreported', string>
> = Object.freeze({
  'no-renderable': 'at least one drawn renderable',
  'no-receiver': 'at least one opaque Standard receiver in the view',
  'writer-without-reflection-outputs':
    'every Forward material writes the reflection surface, response and fallback attachments (Standard surface), or a device that admits the inline Forward trace',
  'writer-not-gbuffer': 'every selected opaque Deferred writer has a G-buffer pass',
  unreported: 'complete Standard scene/material/fallback inputs',
});

/** Bounded actual facts of a scene-input failure: what withheld the inputs, if reported. */
function withheldFacts(
  withheld: SsrSceneInputWithheld | undefined,
): Readonly<Record<string, boolean | number | string>> {
  if (withheld === undefined) return { sceneInputs: false };
  const { reason, renderableIndex, entityKey, materialShader, surfaceModel } = withheld;
  return Object.fromEntries(
    Object.entries({
      sceneInputs: false,
      withheld: reason,
      renderableIndex,
      entityKey,
      materialShader,
      surfaceModel,
    }).filter((entry): entry is [string, boolean | number | string] => entry[1] !== undefined),
  );
}

function rejectSpatial(
  lane: SsrSpatialLane,
  viewRange: number,
  reason: SsrSpatialUnavailableReason,
  required: readonly string[],
  actual: Readonly<Record<string, boolean | number | string>>,
): SsrSpatialAdmission {
  const recovery =
    SPATIAL_RECOVERY[reason] ??
    'restore the required scene, capability, or format input before retrying';
  const failure: SsrUnavailableError = Object.freeze({
    code: 'ssr-unavailable',
    expected: 'SSR spatial admission has a complete Standard input and capability set',
    hint: recovery,
    detail: Object.freeze({
      lane,
      reason,
      required: Object.freeze([...required]),
      actual: Object.freeze({ ...actual }),
      recovery,
    }),
  });
  return Object.freeze({
    status: 'fallback-only',
    lane,
    config: undefined,
    viewRange,
    work: ZERO_WORK,
    failure,
  });
}

/** The admission of a view that does not request SSR. */
export function notRequestedSsrAdmission(
  lane: SsrSpatialLane,
  viewRange: number,
): SsrSpatialAdmission {
  return Object.freeze({
    status: 'not-requested',
    lane,
    config: undefined,
    viewRange,
    work: ZERO_WORK,
  });
}

/**
 * Admit the active camera's schema-derived component into the M1 spatial
 * path. No graph/resource handle crosses this boundary.
 */
function admitSsrCapabilities(
  environment: SsrSpatialEnvironment,
  viewRange: number,
): SsrSpatialAdmission | undefined {
  if (environment.lane === 'forward') {
    return rejectSpatial(
      environment.lane,
      viewRange,
      'capability-unavailable',
      ['Forward inline SSR'],
      { inline: false },
    );
  }
  const cap = environment.capabilities;
  const rasterAttachments = 3;
  const raster =
    cap.r32floatSampledRender === true &&
    (cap.maxColorAttachments ?? 0) >= rasterAttachments &&
    (cap.maxSampledTexturesPerShaderStage ?? 0) >= 7;
  if (((!cap.compute || !cap.storageTexture) && !raster) || !cap.rgba16floatRenderable) {
    return rejectSpatial(
      environment.lane,
      viewRange,
      'capability-unavailable',
      [
        `compute+storageTexture or qualified raster (MRT>=${rasterAttachments}, sampled textures>=7)`,
        'rgba16floatRenderable',
      ],
      {
        compute: cap.compute,
        storageTexture: cap.storageTexture,
        rgba16floatRenderable: cap.rgba16floatRenderable,
        maxColorAttachments: cap.maxColorAttachments ?? 0,
        maxSampledTexturesPerShaderStage: cap.maxSampledTexturesPerShaderStage ?? 0,
      },
    );
  }
  if (!cap.r32floatSampledStorage && !raster) {
    return rejectSpatial(
      environment.lane,
      viewRange,
      'format-unavailable',
      ['r32float sampled and storage mip chain'],
      { r32floatSampledStorage: false },
    );
  }
  return undefined;
}

const SUPPORTED_SSR_LANES: ReadonlySet<SsrSpatialLane> = new Set([
  'clustered',
  'deferred',
  'forward',
  'cpu-webgl2',
]);

function checkSpatialPreconditions(
  camera: SsrSpatialCamera,
  env: SsrSpatialEnvironment,
  viewRange: number,
): SsrSpatialAdmission | undefined {
  const reject = (
    reason: SsrSpatialUnavailableReason,
    required: readonly string[],
    actual: Readonly<Record<string, boolean | number | string>>,
  ) => rejectSpatial(env.lane, viewRange, reason, required, actual);
  if (env.lane === 'forward' && env.directOutput === true)
    return reject('forward-direct-output', ['HDR Forward scene color'], { directOutput: true });
  if (env.lane === 'forward' && env.forwardPrepass === false)
    return reject('forward-prepass-disabled', ['Forward depth prepass'], { forwardPrepass: false });
  if (!env.inline && env.m0.status !== 'admitted')
    return reject('reflection-fallback-unavailable', ['admitted M0 dependency receipt'], {
      m0: false,
    });
  if (!SUPPORTED_SSR_LANES.has(env.lane))
    return reject('lane-unsupported', ['Forward, clustered or Deferred Standard lane'], {
      lane: env.lane,
    });
  if (camera.projection !== 'perspective')
    return reject('projection-unsupported', ['perspective camera'], {
      projection: camera.projection,
    });
  if (!env.sceneInputs) {
    const withheld = env.sceneInputWithheld;
    return reject(
      'scene-input-unavailable',
      [SCENE_INPUT_REQUIREMENT[withheld?.reason ?? 'unreported']],
      withheldFacts(withheld),
    );
  }
  if (!env.inline && !env.temporal)
    return reject('temporal-unavailable', ['temporal-v1'], { temporal: false });
  if (!env.inline && !env.reflectionFallback)
    return reject('reflection-fallback-unavailable', ['submitted BRDF-projected fallback'], {
      reflectionFallback: false,
    });
  if (env.recovery === false)
    return reject('recovery-unavailable', ['ready device and owners'], { recovery: false });
  return env.inline ? undefined : admitSsrCapabilities(env, viewRange);
}

export function admitSsrSpatial(input: {
  readonly camera: SsrSpatialCamera;
  readonly environment: SsrSpatialEnvironment;
}): SsrSpatialAdmission {
  const { camera, environment } = input;
  const viewRange = camera.far - camera.near;
  const config = camera.screenSpaceReflection;
  if (config === undefined) return notRequestedSsrAdmission(environment.lane, viewRange);

  const valid = validateScreenSpaceReflection(config, { viewRange });
  if (!valid.ok) {
    return Object.freeze({
      status: 'fallback-only',
      lane: environment.lane,
      config,
      viewRange,
      work: ZERO_WORK,
      failure: valid.error,
    });
  }

  const precondition = checkSpatialPreconditions(camera, environment, viewRange);
  if (precondition !== undefined) return precondition;
  return Object.freeze({
    status: 'admitted',
    lane: environment.lane,
    config: valid.value,
    viewRange,
    work: environment.inline ? INLINE_SPATIAL_WORK : ADMITTED_SPATIAL_WORK,
    ...(environment.inline ? { inline: true as const } : {}),
  });
}

/** Shared producer admission for the Forward shader resource pair. */
export function admitsInlineSsr(ssr: SsrSpatialAdmission | undefined): boolean {
  return ssr?.status === 'admitted' && ssr.inline === true;
}

/**
 * Shaders whose forward colour program may have an inline-reflection sibling:
 * the stock Standard and terrain programs, and content-addressed Pack programs.
 * A family that publishes no sibling drops the request at resolution.
 */
export function mayPublishInlineReflection(shader: string): boolean {
  return (
    isStandardPbrMaterialShader(shader) ||
    shader.startsWith('forgeax::standard-terrain') ||
    !shader.startsWith('forgeax::')
  );
}

export function withInlineSsrVariant(variant: string | undefined): string {
  if (!variant) return 'FORWARD_INLINE_SSR=true';
  return variant.includes('FORWARD_INLINE_SSR=')
    ? variant.replace(/FORWARD_INLINE_SSR=(true|false)/, 'FORWARD_INLINE_SSR=true')
    : `${variant}+FORWARD_INLINE_SSR=true`;
}

/**
 * One line that names why a camera's requested reflections are not drawn and, when a
 * renderable withholds the scene inputs, which one. Undefined for any other admission.
 */
export function describeSsrFallback(admission: SsrSpatialAdmission): string | undefined {
  if (admission.status !== 'fallback-only' || admission.failure === undefined) return undefined;
  const failure = admission.failure;
  if (failure.code === 'ssr-config-invalid')
    return `ScreenSpaceReflection is not drawn (${failure.code}): ${failure.expected}; ${failure.hint}.`;
  const { lane, reason, required, actual } = failure.detail;
  const withheld =
    typeof actual.withheld === 'string'
      ? ` Withheld by renderable ${actual.renderableIndex ?? '?'} (entity ${actual.entityKey ?? '?'}), material ${actual.materialShader ?? 'unknown'}${typeof actual.surfaceModel === 'string' ? ` (surface model ${actual.surfaceModel})` : ''}: ${actual.withheld}.`
      : '';
  return `ScreenSpaceReflection is not drawn on the ${lane} view (${failure.code}: ${reason}); requires ${required.join(', ')}.${withheld} ${failure.hint}; renderer.inspect().ssr.failure carries the same detail.`;
}
