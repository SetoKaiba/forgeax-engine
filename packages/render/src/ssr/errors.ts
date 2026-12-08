export type SsrOwnerRecoveryAction =
  | 'use-LKG'
  | 'use-Skylight'
  | 'use-neutral'
  | 'recapture'
  | 'rebuild'
  | 'retry';

/** Closed authoring fields accepted by the ScreenSpaceReflection schema. */
export type SsrConfigField = 'maxDistance' | 'thickness' | 'maxRoughness' | 'resolutionScale';

/** Dynamic finite range returned by ScreenSpaceReflection validation. */
export interface SsrConfigRange {
  readonly min: number;
  readonly minInclusive: boolean;
  readonly max: number;
  readonly maxInclusive: boolean;
}

/** Structured invalid-authoring failure; callers branch on code and detail. */
export interface SsrConfigInvalidError {
  readonly code: 'ssr-config-invalid';
  readonly expected: string;
  readonly hint: string;
  readonly detail: {
    readonly field: SsrConfigField;
    readonly value: number;
    readonly range: SsrConfigRange;
  };
}

/** Closed spatial admission reasons. */
export type SsrSpatialUnavailableReason =
  | 'forward-direct-output'
  | 'forward-prepass-disabled'
  | 'lane-unsupported'
  | 'projection-unsupported'
  | 'scene-input-unavailable'
  | 'capability-unavailable'
  | 'format-unavailable'
  | 'temporal-unavailable'
  | 'reflection-fallback-unavailable'
  | 'recovery-unavailable';

/**
 * Closed reasons a view's renderables withhold the SSR scene inputs.
 * `no-renderable`: the view draws nothing. `no-receiver`: no drawn material can
 * reflect. `writer-without-reflection-outputs`: a Forward material cannot write the
 * reflection attachments of the separate trace. `writer-not-gbuffer`: a selected
 * Deferred opaque writer has no G-buffer pass.
 */
export type SsrSceneInputWithheldReason =
  | 'no-renderable'
  | 'no-receiver'
  | 'writer-without-reflection-outputs'
  | 'writer-not-gbuffer';

/** The first renderable and material that keep the scene inputs incomplete. */
export interface SsrSceneInputWithheld {
  readonly reason: SsrSceneInputWithheldReason;
  /** Index in the view's renderable order. */
  readonly renderableIndex?: number;
  readonly entityKey?: number;
  readonly materialShader?: string;
  readonly surfaceModel?: string;
}

/** Structured spatial admission failure with bounded actual facts. */
export interface SsrUnavailableError {
  readonly code: 'ssr-unavailable';
  readonly expected: string;
  readonly hint: string;
  readonly detail: {
    readonly lane: string;
    readonly reason: SsrSpatialUnavailableReason;
    readonly required: readonly string[];
    readonly actual: Readonly<Record<string, boolean | number | string>>;
    readonly recovery: string;
  };
}
