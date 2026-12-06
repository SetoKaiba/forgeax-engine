import { DirectionalShadowFilterValue } from '../components/directional-shadow-filter';
import type { ViewLights } from '../world/render-lights';

/**
 * True when the frame's directional receiver uses the plane-bias Vogel-PCF
 * profile (1..4 cascades, with or without cascade blend). The pipeline then
 * folds PCSS, sized PCF, soft PCF, and constant-bias receivers out of the
 * Standard fragment (source variant DIRECTIONAL_SHADOW_SIMPLE).
 */
export function directionalShadowSimple(
  lights: Pick<ViewLights, 'cascades'> & {
    readonly directionalCsmConfig?: { readonly shadowBiasMode?: number | undefined } | undefined;
  },
): boolean {
  const cascades = lights.cascades;
  // No directional shadow receiver at all: the general code is never reached.
  if (cascades === undefined) return true;
  // Explicit constant-bias cameras take the raw-compare path the simple variant drops.
  if (lights.directionalCsmConfig?.shadowBiasMode === 1) return false;
  return cascades.directionalShadowQuality?.kind === 'pcf-vogel';
}

/**
 * Encode the active directional shadow filter profile for the general receiver
 * override (`64020`): `0` = dynamic, `1..8` = plane-bias profile, `17..24` =
 * constant-bias profile (`16 + profile`).
 */
export function directionalShadowFilterSpecialization(
  lights: Pick<ViewLights, 'cascades'> & {
    readonly directionalCsmConfig?: { readonly shadowBiasMode?: number | undefined } | undefined;
  },
): number {
  const quality = lights.cascades?.directionalShadowQuality;
  if (quality === undefined) return 0;
  let profile = 0;
  switch (quality.kind) {
    case 'pcf-soft':
      profile = DirectionalShadowFilterValue.pcfSoft;
      break;
    case 'pcf-vogel':
      profile = DirectionalShadowFilterValue.pcfVogel;
      break;
    case 'pcss':
      profile =
        quality.preset === 'medium'
          ? DirectionalShadowFilterValue.pcssMedium
          : DirectionalShadowFilterValue.pcssHigh;
      break;
    case 'pcf':
      profile = DirectionalShadowFilterValue[`pcf${quality.kernel}`];
      break;
  }
  return profile === 0 ? 0 : profile + (lights.directionalCsmConfig?.shadowBiasMode === 1 ? 16 : 0);
}

/**
 * True when the frame's Standard light loop needs none of the per-light
 * modifier lanes: no IES, Cookie or projector spot, no IES point, no rect-area
 * or additional directional slot, and no live cloud shadow (absent, low sun or
 * empty range). Per-pixel atmosphere solar transmittance stays active under
 * LEAN_LIGHTING so atmosphere views retain full solar fidelity while dropping
 * unused light modifier lanes.
 */
export function leanLightingFrame(
  lights: Pick<ViewLights, 'point' | 'spot' | 'rect' | 'additionalDirectional'> &
    Partial<Pick<ViewLights, 'directional'>>,
  _environmentKind?: string,
  cloudShadow?: { readonly lowSun: boolean; readonly range: number },
): boolean {
  if (cloudShadow !== undefined && !cloudShadow.lowSun && cloudShadow.range > 0) return false;
  if (lights.rect.length > 0 || (lights.additionalDirectional?.length ?? 0) > 0) return false;
  for (const point of lights.point) if (point.iesProfileSlice !== undefined) return false;
  for (const spot of lights.spot) {
    if (
      spot.iesProfileSlice !== undefined ||
      spot.cookieSlice !== undefined ||
      spot.projectorHandle !== undefined ||
      spot.projectorAsset !== undefined ||
      spot.projectorSlice !== undefined
    )
      return false;
  }
  return true;
}

export interface StandardLightingSpecializationFields {
  readonly directionalShadowFilter: number;
  readonly hasPunctualLights: boolean;
  readonly hasAdditionalDirectional: boolean;
  readonly leanLighting: boolean;
  readonly shaderFloat16?: boolean;
}

const LIGHT_FILTER_MASK = 0x1f;
const LIGHT_PUNCTUAL_BIT = 0x20;
const LIGHT_ADDITIONAL_DIR_BIT = 0x40;
const LIGHT_LEAN_BIT = 0x80;
const LIGHT_SHADER_F16_BIT = 0x100;

/** Pack forward lighting specialization into one stable integer key. */
export function packStandardLightingSpecialization(
  fields: StandardLightingSpecializationFields,
): number {
  return (
    (fields.directionalShadowFilter & LIGHT_FILTER_MASK) |
    (fields.hasPunctualLights ? LIGHT_PUNCTUAL_BIT : 0) |
    (fields.hasAdditionalDirectional ? LIGHT_ADDITIONAL_DIR_BIT : 0) |
    (fields.leanLighting ? LIGHT_LEAN_BIT : 0) |
    (fields.shaderFloat16 === true ? LIGHT_SHADER_F16_BIT : 0)
  );
}

/** Unpack a packed forward lighting specialization bitfield. */
export function unpackStandardLightingSpecialization(
  packed: number,
): StandardLightingSpecializationFields {
  return {
    directionalShadowFilter: packed & LIGHT_FILTER_MASK,
    hasPunctualLights: (packed & LIGHT_PUNCTUAL_BIT) !== 0,
    hasAdditionalDirectional: (packed & LIGHT_ADDITIONAL_DIR_BIT) !== 0,
    leanLighting: (packed & LIGHT_LEAN_BIT) !== 0,
    ...(packed & LIGHT_SHADER_F16_BIT ? { shaderFloat16: true } : {}),
  };
}

interface SessionLightLatch {
  punctual: boolean;
  additionalDirectional: boolean;
  lastCloudShadowDisablesLean: boolean;
}

const sessionLightLatches = new WeakMap<object, SessionLightLatch>();

/**
 * One-way per-session latch for punctual and additional directional lights.
 * Once a renderer session observes punctual or additional directional lights,
 * those specialization bits stay latched true so dynamic 0->1->0 light counts
 * never ping-pong PSOs.
 */
export function latchForwardLightingSpecialization(
  sessionOwner: object,
  lights: Pick<ViewLights, 'point' | 'spot' | 'rect' | 'additionalDirectional' | 'cascades'> & {
    readonly directionalCsmConfig?: { readonly shadowBiasMode?: number | undefined } | undefined;
  },
  leanLighting: boolean,
  shaderFloat16 = false,
): number {
  let latch = sessionLightLatches.get(sessionOwner);
  if (latch === undefined) {
    latch = {
      punctual: false,
      additionalDirectional: false,
      lastCloudShadowDisablesLean: false,
    };
    sessionLightLatches.set(sessionOwner, latch);
  }
  if (lights.point.length > 0 || lights.spot.length > 0 || lights.rect.length > 0)
    latch.punctual = true;
  if ((lights.additionalDirectional?.length ?? 0) > 0) latch.additionalDirectional = true;
  latch.lastCloudShadowDisablesLean = !leanLighting && leanLightingFrame(lights);
  return packStandardLightingSpecialization({
    directionalShadowFilter: directionalShadowFilterSpecialization(lights),
    hasPunctualLights: latch.punctual,
    hasAdditionalDirectional: latch.additionalDirectional,
    leanLighting,
    shaderFloat16,
  });
}

export interface ForwardLightingDemandSnapshot {
  readonly directionalShadowSimple: boolean;
  readonly leanLighting: boolean;
  readonly standardLightingSpecialization: number;
}

/**
 * Read-only snapshot of the view's forward lighting specialization and axes for
 * candidate pipeline readiness lookup (matches the latest RenderRecord without
 * mutating the session latch).
 */
export function peekForwardLightingDemand(
  sessionOwner: object,
  lights: Pick<
    ViewLights,
    'directional' | 'point' | 'spot' | 'rect' | 'additionalDirectional' | 'cascades'
  > & {
    readonly directionalCsmConfig?: { readonly shadowBiasMode?: number | undefined } | undefined;
  },
  shaderFloat16 = false,
): ForwardLightingDemandSnapshot {
  const latch = sessionLightLatches.get(sessionOwner);
  const simple = directionalShadowSimple(lights);
  const lean = leanLightingFrame(lights) && latch?.lastCloudShadowDisablesLean !== true;
  const hasPunctualLights =
    (latch?.punctual ?? false) ||
    lights.point.length > 0 ||
    lights.spot.length > 0 ||
    lights.rect.length > 0;
  const hasAdditionalDirectional =
    (latch?.additionalDirectional ?? false) || (lights.additionalDirectional?.length ?? 0) > 0;
  return {
    directionalShadowSimple: simple,
    leanLighting: lean,
    standardLightingSpecialization: packStandardLightingSpecialization({
      directionalShadowFilter: directionalShadowFilterSpecialization(lights),
      hasPunctualLights,
      hasAdditionalDirectional,
      leanLighting: lean,
      shaderFloat16,
    }),
  };
}

/** Scope forward lighting specialization strictly to forward color passes. */
export function standardLightingSpecializationForPass(
  forwardColorPass: boolean,
  standardLightingSpecialization: number | undefined,
): number | undefined {
  return forwardColorPass ? standardLightingSpecialization : undefined;
}
