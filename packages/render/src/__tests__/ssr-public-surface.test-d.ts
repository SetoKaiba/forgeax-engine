import { expectTypeOf } from 'vitest';
import {
  ScreenSpaceReflection,
  type ScreenSpaceReflectionData,
  type SsrSceneInputWithheldReason,
  type SsrSpatialInspection,
  type SsrSpatialUnavailableReason,
} from '../index';

expectTypeOf<ScreenSpaceReflectionData>().toEqualTypeOf<{
  readonly maxDistance: number;
  readonly thickness: number;
  readonly maxRoughness: number;
  readonly resolutionScale?: number;
}>();
expectTypeOf(ScreenSpaceReflection).toHaveProperty('fields');
expectTypeOf<SsrSpatialUnavailableReason>().toEqualTypeOf<
  | 'lane-unsupported'
  | 'projection-unsupported'
  | 'scene-input-unavailable'
  | 'capability-unavailable'
  | 'format-unavailable'
  | 'forward-direct-output'
  | 'forward-prepass-disabled'
  | 'temporal-unavailable'
  | 'reflection-fallback-unavailable'
  | 'recovery-unavailable'
>();
// The closed reasons a renderable withholds the scene inputs, reported in `detail.actual`.
expectTypeOf<SsrSceneInputWithheldReason>().toEqualTypeOf<
  'no-renderable' | 'no-receiver' | 'writer-without-reflection-outputs' | 'writer-not-gbuffer'
>();
expectTypeOf<SsrSpatialInspection['status']>().toEqualTypeOf<
  'not-requested' | 'requested' | 'admitted' | 'fallback-only' | 'structural-only'
>();
expectTypeOf<SsrSpatialInspection['history']['state']>().toEqualTypeOf<'not-owned'>();

type PublicInspectionKeys = keyof SsrSpatialInspection;
type ForbiddenKey = Extract<
  PublicInspectionKeys,
  'device' | 'encoder' | 'queue' | 'target' | 'probeTable' | 'renderGraph'
>;
expectTypeOf<ForbiddenKey>().toEqualTypeOf<never>();
