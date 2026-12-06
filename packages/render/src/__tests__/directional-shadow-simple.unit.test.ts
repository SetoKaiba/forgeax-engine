import { describe, expect, it } from 'vitest';
import {
  directionalShadowFilterSpecialization,
  directionalShadowSimple,
  latchForwardLightingSpecialization,
  leanLightingFrame,
  unpackStandardLightingSpecialization,
} from '../record/directional-shadow-simple';

const cascades = (over: Record<string, unknown> = {}) =>
  ({
    cascadeCount: 1,
    cascadeBlend: 0,
    directionalShadowQuality: { kind: 'pcf-vogel' },
    ...over,
  }) as never;

describe('directionalShadowSimple', () => {
  it('is true without a directional shadow receiver', () => {
    expect(directionalShadowSimple({ cascades: undefined })).toBe(true);
  });
  it('is true for 1..4 cascades and cascade blend when using plane-bias pcf-vogel', () => {
    expect(directionalShadowSimple({ cascades: cascades() })).toBe(true);
    expect(directionalShadowSimple({ cascades: cascades({ cascadeCount: 2 }) })).toBe(true);
    expect(
      directionalShadowSimple({ cascades: cascades({ cascadeCount: 4, cascadeBlend: 0.2 }) }),
    ).toBe(true);
  });
  it('keeps the general receiver for PCSS or other filters', () => {
    expect(
      directionalShadowSimple({
        cascades: cascades({ directionalShadowQuality: { kind: 'pcss', preset: 'medium' } }),
      }),
    ).toBe(false);
    expect(
      directionalShadowSimple({
        cascades: cascades({ directionalShadowQuality: { kind: 'pcf', kernel: 3 } }),
      }),
    ).toBe(false);
    expect(
      directionalShadowSimple({
        cascades: cascades({ directionalShadowQuality: { kind: 'pcf-soft' } }),
      }),
    ).toBe(false);
  });
  it('keeps the general receiver for constant-bias cameras', () => {
    expect(
      directionalShadowSimple({
        cascades: cascades(),
        directionalCsmConfig: { shadowBiasMode: 1 },
      }),
    ).toBe(false);
  });
});

describe('directionalShadowFilterSpecialization', () => {
  it('encodes all 7 active shadow filter profiles with plane-bias and constant-bias modes', () => {
    expect(directionalShadowFilterSpecialization({ cascades: undefined })).toBe(0);
    expect(
      directionalShadowFilterSpecialization({
        cascades: cascades({ directionalShadowQuality: { kind: 'pcf', kernel: 1 } }),
      }),
    ).toBe(1);
    expect(
      directionalShadowFilterSpecialization({
        cascades: cascades({ directionalShadowQuality: { kind: 'pcf', kernel: 3 } }),
      }),
    ).toBe(2);
    expect(
      directionalShadowFilterSpecialization({
        cascades: cascades({ directionalShadowQuality: { kind: 'pcf', kernel: 5 } }),
      }),
    ).toBe(3);
    expect(
      directionalShadowFilterSpecialization({
        cascades: cascades({ directionalShadowQuality: { kind: 'pcss', preset: 'medium' } }),
      }),
    ).toBe(4);
    expect(
      directionalShadowFilterSpecialization({
        cascades: cascades({ directionalShadowQuality: { kind: 'pcss', preset: 'high' } }),
      }),
    ).toBe(5);
    expect(directionalShadowFilterSpecialization({ cascades: cascades() })).toBe(6);
    expect(
      directionalShadowFilterSpecialization({
        cascades: cascades({ directionalShadowQuality: { kind: 'pcf-soft' } }),
      }),
    ).toBe(7);
    expect(
      directionalShadowFilterSpecialization({
        cascades: cascades(),
        directionalCsmConfig: { shadowBiasMode: 1 },
      }),
    ).toBe(22);
  });
});

describe('leanLightingFrame', () => {
  const empty = { point: [], spot: [], rect: [] } as unknown as Parameters<
    typeof leanLightingFrame
  >[0];
  const withSpot = (spot: Record<string, unknown>) =>
    ({ ...empty, spot: [spot] }) as unknown as Parameters<typeof leanLightingFrame>[0];
  it('is lean for plain point/spot lights and atmosphere views without live cloud shadows', () => {
    expect(leanLightingFrame(empty, undefined, undefined)).toBe(true);
    expect(leanLightingFrame(withSpot({ kind: 'spot' }), 'skylight', undefined)).toBe(true);
    expect(leanLightingFrame(empty, 'atmosphere', undefined)).toBe(true);
  });
  it('is not lean with any modifier lane, slot kind or live cloud shadow', () => {
    expect(leanLightingFrame(withSpot({ cookieSlice: 0 }), undefined, undefined)).toBe(false);
    expect(leanLightingFrame(withSpot({ iesProfileSlice: 0 }), undefined, undefined)).toBe(false);
    expect(leanLightingFrame(withSpot({ projectorHandle: 1 }), undefined, undefined)).toBe(false);
    expect(leanLightingFrame({ ...empty, rect: [{}] } as never, undefined, undefined)).toBe(false);
    expect(
      leanLightingFrame({ ...empty, additionalDirectional: [{}] } as never, undefined, undefined),
    ).toBe(false);
    expect(
      leanLightingFrame(
        { ...empty, point: [{ iesProfileSlice: 2 }] } as never,
        undefined,
        undefined,
      ),
    ).toBe(false);
    expect(leanLightingFrame(empty, undefined, { lowSun: false, range: 512 })).toBe(false);
    expect(leanLightingFrame(empty, undefined, { lowSun: true, range: 512 })).toBe(true);
  });
});

describe('latchForwardLightingSpecialization', () => {
  it('latches punctual and additional directional presence one-way per session', () => {
    const session = {};
    const sunOnly = {
      cascades: cascades({ cascadeCount: 3 }),
      point: [],
      spot: [],
      rect: [],
      additionalDirectional: [],
    } as never;
    const first = unpackStandardLightingSpecialization(
      latchForwardLightingSpecialization(session, sunOnly, true),
    );
    expect(first).toEqual({
      directionalShadowFilter: 6,
      hasPunctualLights: false,
      hasAdditionalDirectional: false,
      leanLighting: true,
    });
    // Spawning a punctual light latches hasPunctualLights = true.
    const withPoint = {
      cascades: cascades({ cascadeCount: 3 }),
      point: [{}],
      spot: [],
      rect: [],
      additionalDirectional: [],
    } as never;
    const second = unpackStandardLightingSpecialization(
      latchForwardLightingSpecialization(session, withPoint, true),
    );
    expect(second.hasPunctualLights).toBe(true);
    expect(second.hasAdditionalDirectional).toBe(false);
    // Returning to sun-only keeps hasPunctualLights latched true (zero PSO ping-pong).
    const third = unpackStandardLightingSpecialization(
      latchForwardLightingSpecialization(session, sunOnly, true),
    );
    expect(third.hasPunctualLights).toBe(true);
    expect(third.hasAdditionalDirectional).toBe(false);
    // Spawning an additional directional latches hasAdditionalDirectional = true.
    const withAddDir = {
      cascades: cascades({ cascadeCount: 3 }),
      point: [],
      spot: [],
      rect: [],
      additionalDirectional: [{}],
    } as never;
    const fourth = unpackStandardLightingSpecialization(
      latchForwardLightingSpecialization(session, withAddDir, false),
    );
    expect(fourth.hasPunctualLights).toBe(true);
    expect(fourth.hasAdditionalDirectional).toBe(true);
    expect(fourth.leanLighting).toBe(false);
    // A brand-new session starts unlatched again.
    const freshSession = {};
    const fresh = unpackStandardLightingSpecialization(
      latchForwardLightingSpecialization(freshSession, sunOnly, true),
    );
    expect(fresh.hasPunctualLights).toBe(false);
    expect(fresh.hasAdditionalDirectional).toBe(false);
  });
});

it('keeps independent receiver and modifier facts through changing frames', () => {
  const lights = { cascades: undefined, point: [], spot: [], rect: [] } as unknown as Parameters<
    typeof leanLightingFrame
  >[0] &
    Parameters<typeof directionalShadowSimple>[0];
  expect(directionalShadowSimple(lights)).toBe(true);
  expect(leanLightingFrame(lights, 'skylight', undefined)).toBe(true);
  for (const changed of [
    { ...lights, rect: [{}] },
    { ...lights, spot: [{ iesProfileSlice: 0 }] },
    { ...lights, spot: [{ cookieSlice: 0 }] },
  ]) {
    expect(directionalShadowSimple(changed as never)).toBe(true);
    expect(leanLightingFrame(changed as never, 'skylight', undefined)).toBe(false);
  }
  expect(leanLightingFrame(lights, 'skylight', undefined)).toBe(true);
  expect(directionalShadowSimple({ ...lights, cascades: cascades({ cascadeCount: 2 }) })).toBe(
    true,
  );
  expect(directionalShadowSimple({ ...lights, cascades: cascades() })).toBe(true);
  expect(
    directionalShadowSimple({
      ...lights,
      cascades: cascades({ directionalShadowQuality: { kind: 'pcss' } }),
    }),
  ).toBe(false);
  expect(
    directionalShadowSimple({
      ...lights,
      cascades: cascades(),
      directionalCsmConfig: { shadowBiasMode: 1 },
    }),
  ).toBe(false);
});
