import { err, ok, type Result } from '@forgeax/engine-types';
import {
  AtmosphereInvalidParameterError,
  EnvironmentSourceConflictError,
  FogCardinalityError,
} from '../errors/render';
import type {
  AtmosphereParameters,
  EnvironmentCandidate,
  EnvironmentFrame,
  EnvironmentSource,
  FogCandidate,
  FogFrame,
} from '../extract/environment';
import {
  fogIsActive,
  freezeAtmosphere,
  validateAtmosphereParameters,
  validateFogParameters,
} from '../extract/environment';

export type { EnvironmentCandidate, EnvironmentFrame, EnvironmentSource, FogCandidate, FogFrame };

/** Producer-local fallback while replacement environment storage is uninitialized. */
export const SKYLIGHT_RECOVERY_FALLBACK = Object.freeze({
  kind: 'skylight',
  active: false,
} as const);

export interface SunCandidate {
  readonly entityKey: number;
  readonly direction: readonly [number, number, number];
  readonly color: readonly [number, number, number];
  readonly intensity: number;
}

export interface EnvironmentSelectionInput {
  readonly environments: readonly EnvironmentCandidate[];
  readonly fogs: readonly FogCandidate[];
  readonly suns: readonly SunCandidate[];
}

export interface EnvironmentSelectionParameterDetail {
  readonly field: string;
  readonly value: number;
}

export class EnvironmentSelectionParameterError extends Error {
  readonly code = 'environment-selection-invalid' as const;
  readonly expected: string;
  readonly hint: string;
  readonly detail: EnvironmentSelectionParameterDetail;

  constructor(field: string, value: number, expected: string) {
    super(`environment selection field ${field} is invalid: expected ${expected}, got ${value}`);
    this.name = 'EnvironmentSelectionParameterError';
    this.expected = expected;
    this.hint = `set ${field} to a finite value satisfying ${expected}`;
    this.detail = { field, value };
  }
}

export interface SunCardinalityDetail {
  readonly field: 'sun';
  readonly value: number;
}

export class SunCardinalityError extends Error {
  readonly code = 'sun-cardinality' as const;
  readonly expected = 'atmosphere has exactly one sun owner';
  readonly hint = 'add exactly one DirectionalLight sun for the atmosphere owner';
  readonly detail: SunCardinalityDetail;

  constructor(value: number) {
    super(`atmosphere sun cardinality is ${value}`);
    this.name = 'SunCardinalityError';
    this.detail = { field: 'sun', value };
  }
}

export type EnvironmentSelectionError =
  | EnvironmentSourceConflictError
  | FogCardinalityError
  | EnvironmentSelectionParameterError
  | AtmosphereInvalidParameterError
  | SunCardinalityError;

export interface SelectedEnvironmentFrame extends EnvironmentFrame {
  readonly sun: SunCandidate | undefined;
}

function freezeCandidate<T extends object>(candidate: T): T {
  return Object.freeze(candidate);
}

function freezeFog(candidate: FogCandidate): FogFrame {
  return Object.freeze({
    ...candidate,
    color: Object.freeze([...candidate.color] as unknown as FogFrame['color']),
  });
}

type FogSelectionError = FogCardinalityError | EnvironmentSelectionParameterError;

/** Admit the original candidate once; full selection still controls when values are copied. */
function selectFogCandidate(
  fogs: readonly FogCandidate[],
): Result<FogCandidate | undefined, FogSelectionError> {
  if (fogs.length > 1) return err(new FogCardinalityError(fogs.length));
  const candidate = fogs[0];
  if (candidate !== undefined) {
    const issue = validateFogParameters(candidate);
    if (issue !== undefined)
      return err(new EnvironmentSelectionParameterError(issue.field, issue.value, issue.expected));
  }
  return ok(candidate);
}

/** Select an independent immutable Fog fact without constructing unused environment facts. */
export function selectFog(
  fogs: readonly FogCandidate[],
): Result<FogFrame | undefined, FogSelectionError> {
  const selected = selectFogCandidate(fogs);
  if (!selected.ok) return selected;
  return ok(selected.value === undefined ? undefined : freezeFog(selected.value));
}

/** Media that can change a forward surface's camera-to-surface color. */
export function viewFogIsActive(
  fog: FogFrame | undefined,
  environment: EnvironmentFrame | undefined,
): boolean {
  return (
    (fog !== undefined && fogIsActive(fog)) ||
    (environment?.source.kind === 'atmosphere' && !environment.source.atmosphere.backgroundOnly)
  );
}

/** Ordinary Forward owns vertex fog; captures and full Atmosphere keep their transport. */
export function forwardVertexFogIsActive(
  fog: FogFrame | undefined,
  environment: EnvironmentFrame | undefined,
  renderPath: 'forward' | 'deferred' | undefined,
  capture: boolean,
): boolean {
  return (
    renderPath === 'forward' &&
    !capture &&
    fog !== undefined &&
    fogIsActive(fog) &&
    !(environment?.source.kind === 'atmosphere' && !environment.source.atmosphere.backgroundOnly)
  );
}

const ATMOSPHERE_OPT_IN_BOOLEANS = [
  'aerialPerspectiveShadows',
  'aerialPerspectiveFarShadowOnly',
  'cullSunShadowBelowHorizon',
] as const;

const ATMOSPHERE_OPT_IN_NON_NEGATIVE = [
  'skyCaptureMinAngleDeg',
  'skyCaptureMaxDeferSeconds',
] as const;

function validateAtmosphereOptIns(
  atmosphere: AtmosphereParameters,
): AtmosphereInvalidParameterError | undefined {
  const extended = atmosphere as unknown as Record<string, unknown>;
  for (const field of ATMOSPHERE_OPT_IN_BOOLEANS) {
    const value = extended[field];
    if (value !== undefined && typeof value !== 'boolean') {
      return new AtmosphereInvalidParameterError(field, Number.NaN, { min: 0, max: 1 });
    }
  }
  for (const field of ATMOSPHERE_OPT_IN_NON_NEGATIVE) {
    const value = extended[field];
    if (value === undefined) continue;
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
      return new AtmosphereInvalidParameterError(
        field,
        typeof value === 'number' ? value : Number.NaN,
        { min: 0, max: Number.POSITIVE_INFINITY },
      );
    }
  }
  return undefined;
}

/** Select one immutable frame fact set for every Standard lighting path. */
export function selectEnvironment(
  input: EnvironmentSelectionInput,
): Result<SelectedEnvironmentFrame, EnvironmentSelectionError> {
  if (input.environments.length > 1) {
    return err(
      new EnvironmentSourceConflictError(
        [...input.environments]
          .sort((left, right) => left.entityKey - right.entityKey)
          .map(({ kind, entityKey, sourceKey }) => ({ kind, entityKey, sourceKey })),
      ),
    );
  }
  const fogSelection = selectFogCandidate(input.fogs);
  if (!fogSelection.ok) return fogSelection;
  const selectedFog = fogSelection.value;
  const selected = input.environments[0];
  if (selected?.kind === 'atmosphere') {
    const invalid =
      validateAtmosphereParameters(selected.atmosphere) ??
      validateAtmosphereOptIns(selected.atmosphere);
    if (invalid !== undefined) return err(invalid);
  }
  if (selected?.kind === 'atmosphere' && input.suns.length !== 1) {
    return err(new SunCardinalityError(input.suns.length));
  }
  const source: EnvironmentSource =
    selected === undefined
      ? { kind: 'none' }
      : selected.kind === 'atmosphere'
        ? {
            kind: 'atmosphere',
            entityKey: selected.entityKey,
            sourceKey: selected.sourceKey,
            atmosphere: freezeAtmosphere(selected.atmosphere),
          }
        : {
            kind: 'image',
            entityKey: selected.entityKey,
            sourceKey: selected.sourceKey,
          };
  const sun = input.suns[0] === undefined ? undefined : freezeCandidate({ ...input.suns[0] });
  const fog = selectedFog === undefined ? undefined : freezeFog(selectedFog);
  const environments = selected === undefined ? '[]' : JSON.stringify([selected]);
  const fogs = selectedFog === undefined ? '[]' : JSON.stringify([selectedFog]);
  const suns = JSON.stringify(
    input.suns.length < 2
      ? input.suns
      : [...input.suns].sort((left, right) => left.entityKey - right.entityKey),
  );
  const result: SelectedEnvironmentFrame = {
    source: Object.freeze(source),
    fog,
    environmentSignature: `{"environments":${environments},"suns":${suns}}`,
    fogSignature: `{"fogs":${fogs}}`,
    signature: `{"environments":${environments},"fogs":${fogs},"suns":${suns}}`,
    revision: 0,
    sun,
  };
  return ok(Object.freeze(result));
}
