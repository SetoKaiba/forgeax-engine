import { World } from '@forgeax/engine-ecs';
import { RenderGraphBuilder } from '@forgeax/engine-render-graph';
import type { RhiDevice, TextureView } from '@forgeax/engine-rhi';
import { rhi } from '@forgeax/engine-rhi-null';
import { describe, expect, it, vi } from 'vitest';
import { earthAtmosphere } from '../../__tests__/atmosphere-fixture';
import { Atmosphere } from '../../components/atmosphere';
import { DirectionalLight } from '../../components/directional-light';
import { DeviceScope } from '../../device/device-scope';
import { EnvironmentFrameGate } from '../../extract/environment-frame-gate';
import { extractWorldEnvironment } from '../../extract/world-environment';
import type { ShadowViewInvalidationReason } from '../../inspection-types';
import { DEFAULT_STANDARD_PROFILE } from '../../pipeline/standard-profile';
import { VIEW_UNIFORM_BYTES } from '../../record/view-ubo';
import type { RenderPipelineFrame, RenderPipelineTopology } from '../../render-pipeline';
import { createWorldInternalView, prepareExtractContext } from '../../render-system-extract';
import { addStandardAtmosphere, atmosphereCaptureDirty } from '../background';
import { selectEnvironment } from '../frame';
import {
  type AtmosphereOptInParameters,
  prepareAtmosphereStorage,
  releaseAtmosphere,
  settleAtmospherePublish,
  stageAtmospherePublish,
} from '../storage';
import {
  type AtmosphereVisibility,
  atmosphereVisibilityDirty,
  bindAtmosphereVisibility,
} from '../visibility';

const DEG = Math.PI / 180;

function sunDirectionFromElevation(elevationDeg: number, azimuthDeg = 0): [number, number, number] {
  const el = elevationDeg * DEG;
  const az = azimuthDeg * DEG;
  const horiz = Math.cos(el);
  // DirectionalLight.direction is outgoing (light travel direction).
  return [-horiz * Math.cos(az), -Math.sin(el), -horiz * Math.sin(az)];
}

function environmentSunFromElevation(
  elevationDeg: number,
  azimuthDeg = 0,
): [number, number, number] {
  const el = elevationDeg * DEG;
  const az = azimuthDeg * DEG;
  const horiz = Math.cos(el);
  // SunCandidate.direction points toward the sun.
  return [horiz * Math.cos(az), Math.sin(el), horiz * Math.sin(az)];
}

function createExtractor(world: World) {
  const context = { ...prepareExtractContext(world), environmentGate: new EnvironmentFrameGate() };
  const internal = createWorldInternalView(world);
  return () => extractWorldEnvironment(world, context, internal, undefined);
}

function atmosphereEnv(options: {
  elevationDeg?: number;
  azimuthDeg?: number;
  color?: [number, number, number];
  intensity?: number;
  mieScattering?: number;
  aerialPerspectiveShadows?: boolean;
  aerialPerspectiveFarShadowOnly?: boolean;
  skyCaptureMinAngleDeg?: number;
  skyCaptureMaxDeferSeconds?: number;
  cullSunShadowBelowHorizon?: boolean;
}) {
  const atmosphere = {
    ...earthAtmosphere,
    ...(options.mieScattering === undefined ? {} : { mieScattering: options.mieScattering }),
    ...(options.aerialPerspectiveShadows === undefined
      ? {}
      : { aerialPerspectiveShadows: options.aerialPerspectiveShadows }),
    ...(options.aerialPerspectiveFarShadowOnly === undefined
      ? {}
      : { aerialPerspectiveFarShadowOnly: options.aerialPerspectiveFarShadowOnly }),
    ...(options.skyCaptureMinAngleDeg === undefined
      ? {}
      : { skyCaptureMinAngleDeg: options.skyCaptureMinAngleDeg }),
    ...(options.skyCaptureMaxDeferSeconds === undefined
      ? {}
      : { skyCaptureMaxDeferSeconds: options.skyCaptureMaxDeferSeconds }),
    ...(options.cullSunShadowBelowHorizon === undefined
      ? {}
      : { cullSunShadowBelowHorizon: options.cullSunShadowBelowHorizon }),
  };
  return selectEnvironment({
    environments: [
      {
        kind: 'atmosphere',
        entityKey: 1,
        sourceKey: 'atmosphere:1',
        atmosphere,
      },
    ],
    fogs: [],
    suns: [
      {
        entityKey: 2,
        direction: environmentSunFromElevation(options.elevationDeg ?? 35, options.azimuthDeg ?? 0),
        color: options.color ?? [1, 1, 1],
        intensity: options.intensity ?? 100_000,
      },
    ],
  }).unwrap();
}

describe('Atmosphere aerial perspective defaults and opt-in shadow decoupling (#7)', () => {
  it('restores baseline rgb aerial perspective by default and honors opt-in fast', () => {
    expect(DEFAULT_STANDARD_PROFILE.atmosphere).toBeUndefined();
    const build = (profile: typeof DEFAULT_STANDARD_PROFILE) => {
      const graph = new RenderGraphBuilder<RenderPipelineFrame>();
      const colorTex = graph
        .createTexture('scene-color', {
          format: 'rgba16float',
          size: { width: 64, height: 64 },
          usage: 0x14,
        })
        .unwrap();
      const colorView = graph.view(colorTex).unwrap();
      const topology = {
        atmosphere: true,
        atmosphereBackgroundOnly: false,
        standardProfile: profile,
        lane: { compute: true, storageBuffer: true, storageTexture: true },
      } as unknown as RenderPipelineTopology;
      return addStandardAtmosphere(
        graph,
        topology,
        { texture: colorTex, view: colorView, format: 'rgba16float', sampleCount: 1 },
        {},
      ).unwrap();
    };
    expect(build(DEFAULT_STANDARD_PROFILE)?.atmosphere?.fastAerialPerspective).toBe(false);
    expect(
      build({
        ...DEFAULT_STANDARD_PROFILE,
        atmosphere: { aerialPerspectiveQuality: 'fast' },
      })?.atmosphere?.fastAerialPerspective,
    ).toBe(true);
    expect(
      build({
        ...DEFAULT_STANDARD_PROFILE,
        atmosphere: { aerialPerspectiveQuality: 'rgb' },
      })?.atmosphere?.fastAerialPerspective,
    ).toBe(false);
  });

  it('exposes baseline Atmosphere defaults, preserves opt-in values, and validates invalid inputs', () => {
    const world = new World();
    const entity = world.spawn({ component: Atmosphere, data: {} }).unwrap();
    const defaults = world.get(entity, Atmosphere).unwrap();
    expect(defaults.aerialPerspectiveShadows).toBe(true);
    expect(defaults.aerialPerspectiveFarShadowOnly).toBe(false);
    expect(defaults.skyCaptureMinAngleDeg).toBe(0);
    expect(defaults.skyCaptureMaxDeferSeconds).toBe(0);
    expect(defaults.cullSunShadowBelowHorizon).toBe(false);

    world
      .set(entity, Atmosphere, {
        aerialPerspectiveShadows: false,
        aerialPerspectiveFarShadowOnly: true,
        skyCaptureMinAngleDeg: 0.5,
        skyCaptureMaxDeferSeconds: 0.25,
        cullSunShadowBelowHorizon: true,
      })
      .unwrap();
    const updated = world.get(entity, Atmosphere).unwrap();
    expect(updated.aerialPerspectiveShadows).toBe(false);
    expect(updated.aerialPerspectiveFarShadowOnly).toBe(true);
    expect(updated.skyCaptureMinAngleDeg).toBeCloseTo(0.5);
    expect(updated.skyCaptureMaxDeferSeconds).toBeCloseTo(0.25);
    expect(updated.cullSunShadowBelowHorizon).toBe(true);

    const extracted = selectEnvironment({
      environments: [
        {
          kind: 'atmosphere',
          entityKey: 1,
          sourceKey: 'atmosphere:1',
          atmosphere: {
            ...earthAtmosphere,
            aerialPerspectiveShadows: false,
            aerialPerspectiveFarShadowOnly: true,
            skyCaptureMinAngleDeg: 0.5,
            skyCaptureMaxDeferSeconds: 0.25,
            cullSunShadowBelowHorizon: true,
          } as typeof earthAtmosphere,
        },
      ],
      fogs: [],
      suns: [{ entityKey: 2, direction: [0, 1, 0], color: [1, 1, 1], intensity: 100_000 }],
    });
    expect(extracted.ok).toBe(true);
    if (extracted.ok && extracted.value.source.kind === 'atmosphere') {
      const opt = extracted.value.source.atmosphere as AtmosphereOptInParameters;
      expect(opt.aerialPerspectiveShadows).toBe(false);
      expect(opt.aerialPerspectiveFarShadowOnly).toBe(true);
      expect(opt.skyCaptureMinAngleDeg).toBe(0.5);
      expect(opt.skyCaptureMaxDeferSeconds).toBe(0.25);
      expect(opt.cullSunShadowBelowHorizon).toBe(true);
    }

    for (const invalidFields of [
      { skyCaptureMinAngleDeg: -0.1 },
      { skyCaptureMinAngleDeg: Number.NaN },
      { skyCaptureMinAngleDeg: Number.POSITIVE_INFINITY },
      { skyCaptureMaxDeferSeconds: -1 },
      { skyCaptureMaxDeferSeconds: Number.NaN },
      { aerialPerspectiveShadows: 'nope' },
      { aerialPerspectiveFarShadowOnly: 1 },
      { cullSunShadowBelowHorizon: 0 },
    ]) {
      const rejected = selectEnvironment({
        environments: [
          {
            kind: 'atmosphere',
            entityKey: 1,
            sourceKey: 'atmosphere:1',
            atmosphere: {
              ...earthAtmosphere,
              ...invalidFields,
            } as typeof earthAtmosphere,
          },
        ],
        fogs: [],
        suns: [{ entityKey: 2, direction: [0, 1, 0], color: [1, 1, 1], intensity: 100_000 }],
      });
      expect(rejected.ok).toBe(false);
    }
  });

  it('matches baseline all-cascade invalidation by default and decouples near cascades only when opted in', () => {
    const directional = {} as NonNullable<AtmosphereVisibility['directional']>;
    const cloud = {} as NonNullable<AtmosphereVisibility['cloud']>;
    const makeFrame = (options: {
      aerialPerspectiveShadows?: boolean;
      aerialPerspectiveFarShadowOnly?: boolean;
      directionalShadowCacheMiss?: ShadowViewInvalidationReason;
      cascadeReasons?: readonly (ShadowViewInvalidationReason | undefined)[];
    }) => {
      const reasons = options.cascadeReasons;
      return {
        directionalShadowCacheMiss: options.directionalShadowCacheMiss,
        gpuDrivenShadowViews:
          reasons === undefined
            ? undefined
            : {
                invalidationReason: ({ index }: { kind: string; index: number }) => reasons[index],
              },
        pipelineState: {
          perPassResources: { shadowCascadeCount: reasons?.length ?? 4 },
        },
        frameState: {
          environmentFrame: atmosphereEnv({
            aerialPerspectiveShadows: options.aerialPerspectiveShadows,
            aerialPerspectiveFarShadowOnly: options.aerialPerspectiveFarShadowOnly,
          }),
        },
      } as unknown as RenderPipelineFrame;
    };

    // Default (aerialPerspectiveFarShadowOnly: false): 100% baseline all-cascade invalidation.
    expect(
      atmosphereVisibilityDirty(
        makeFrame({ cascadeReasons: [undefined, undefined, undefined, undefined] }),
        { directional },
      ),
    ).toBe(false);
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          directionalShadowCacheMiss: 'content-changed',
          cascadeReasons: ['content-changed', 'membership-changed', undefined, undefined],
        }),
        { directional },
      ),
    ).toBe(true);
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          cascadeReasons: ['membership-changed', undefined, undefined, undefined],
        }),
        { directional },
      ),
    ).toBe(true);
    expect(
      atmosphereVisibilityDirty(makeFrame({ directionalShadowCacheMiss: 'content-changed' }), {
        directional,
      }),
    ).toBe(true);

    // Opt-in (aerialPerspectiveFarShadowOnly: true): ignores near-cascade dynamic-caster churn.
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveFarShadowOnly: true,
          directionalShadowCacheMiss: 'content-changed',
          cascadeReasons: ['content-changed', 'membership-changed', undefined, undefined],
        }),
        { directional },
      ),
    ).toBe(false);
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveFarShadowOnly: true,
          directionalShadowCacheMiss: 'view-changed',
          cascadeReasons: ['view-changed', 'skin-task-demand', undefined, 'content-changed'],
        }),
        { directional },
      ),
    ).toBe(false);

    // Opt-in far-shadow-only still honors far-cascade projection/static changes and full resets.
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveFarShadowOnly: true,
          cascadeReasons: [undefined, undefined, undefined, 'view-changed'],
        }),
        { directional },
      ),
    ).toBe(true);
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveFarShadowOnly: true,
          cascadeReasons: [undefined, undefined, undefined, 'static-layer-changed'],
        }),
        { directional },
      ),
    ).toBe(true);
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveFarShadowOnly: true,
          directionalShadowCacheMiss: 'configuration-changed',
          cascadeReasons: [undefined, undefined, undefined, undefined],
        }),
        { directional },
      ),
    ).toBe(true);
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveFarShadowOnly: true,
          cascadeReasons: ['first-publication', undefined, undefined, undefined],
        }),
        { directional },
      ),
    ).toBe(true);

    // Opt-in CPU shadow cache fallback (no GPU shadow view pool).
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveFarShadowOnly: true,
          directionalShadowCacheMiss: 'content-changed',
        }),
        { directional },
      ),
    ).toBe(false);
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveFarShadowOnly: true,
          directionalShadowCacheMiss: 'view-changed',
        }),
        { directional },
      ),
    ).toBe(true);

    // Opting out of aerialPerspectiveShadows suppresses all directional invalidation, keeps clouds.
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveShadows: false,
          directionalShadowCacheMiss: 'first-publication',
          cascadeReasons: ['first-publication', 'view-changed', 'source-changed', 'view-changed'],
        }),
        { directional },
      ),
    ).toBe(false);
    expect(
      atmosphereVisibilityDirty(
        makeFrame({
          aerialPerspectiveShadows: false,
          directionalShadowCacheMiss: 'first-publication',
        }),
        { directional, cloud },
      ),
    ).toBe(true);
  });

  it('binds the unoccluded fallback shadow array when aerialPerspectiveShadows is false', async () => {
    const device = (await (await rhi.requestAdapter()).unwrap().requestDevice()).unwrap();
    const createBindGroup = vi.spyOn(device, 'createBindGroup');
    const makeDepthView = () => {
      const tex = device
        .createTexture({
          size: { width: 1, height: 1, depthOrArrayLayers: 2 },
          format: 'depth32float',
          usage: 0x04,
        })
        .unwrap();
      return device.createTextureView(tex, { dimension: '2d-array' }).unwrap();
    };
    const fallbackView = makeDepthView();
    const liveShadowView = makeDepthView();
    const white = device
      .createTexture({
        size: { width: 1, height: 1, depthOrArrayLayers: 1 },
        format: 'rgba8unorm',
        usage: 0x04,
      })
      .unwrap();
    const whiteView = device.createTextureView(white, { dimension: '2d' }).unwrap();
    const comparison = device.createSampler({ compare: 'greater-equal' }).unwrap();
    const linear = device.createSampler({ minFilter: 'linear', magFilter: 'linear' }).unwrap();
    const viewBuffer = device.createBuffer({ size: VIEW_UNIFORM_BYTES, usage: 0x40 }).unwrap();
    const pass = { setBindGroup: vi.fn() };
    const resources = {
      buffer: () => ({ unwrap: () => viewBuffer }),
      textureView: () => ({ unwrap: () => liveShadowView }),
    };
    const makeFrame = (aerialPerspectiveShadows: boolean) =>
      ({
        runtime: { device: device as RhiDevice },
        frameState: { environmentFrame: atmosphereEnv({ aerialPerspectiveShadows }) },
        pipelineState: {
          perPassResources: { shadowSampler: comparison },
          shadowArrayFallbackTextureView: fallbackView,
          defaultWhiteTextureView: whiteView,
          viewLinearSampler: linear,
        },
      }) as unknown as RenderPipelineFrame;

    const visibility = { directional: {} as NonNullable<AtmosphereVisibility['directional']> };
    bindAtmosphereVisibility(pass, makeFrame(true), resources as never, {} as never, visibility);
    bindAtmosphereVisibility(pass, makeFrame(false), resources as never, {} as never, visibility);

    const boundShadow = (callIndex: number) =>
      createBindGroup.mock.calls[callIndex]?.[0].entries.find((e) => e.binding === 0)?.resource as
        | { kind: 'textureView'; value: TextureView }
        | undefined;
    expect(boundShadow(0)?.value).toBe(liveShadowView);
    expect(boundShadow(1)?.value).toBe(fallbackView);
  });
});

describe('Zero-irradiance lossless skip and opt-in below-horizon shadow skip (#9b)', () => {
  it('skips directional CSM only when intensity or effective irradiance is strictly zero', () => {
    const world = new World();
    const sun = world
      .spawn({
        component: DirectionalLight,
        data: { castShadow: true, direction: sunDirectionFromElevation(45), intensity: 2 },
      })
      .unwrap();
    const extract = createExtractor(world);

    expect(extract().lights.directionalCsmConfig).toBeDefined();
    expect(extract().lights.directionalCsmDirection).toBeDefined();

    world.set(sun, DirectionalLight, { intensity: 0 }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeUndefined();
    expect(extract().lights.directionalCsmDirection).toBeUndefined();

    // Small positive irradiance still casts shadows (lossless-only zero check).
    world.set(sun, DirectionalLight, { intensity: 1e-5, color: [1, 1, 1] }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();

    world.set(sun, DirectionalLight, { intensity: 10, color: [0, 0, 0] }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeUndefined();

    world.set(sun, DirectionalLight, { intensity: 1, color: [0.2, 0.5, 1] }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();
  });

  it('preserves baseline below-horizon shadows by default and culls below -3 deg only when cullSunShadowBelowHorizon is true', () => {
    const world = new World();
    const atmo = world.spawn({ component: Atmosphere, data: {} }).unwrap();
    const sun = world
      .spawn({
        component: DirectionalLight,
        data: {
          castShadow: true,
          direction: sunDirectionFromElevation(20),
          intensity: 100_000,
        },
      })
      .unwrap();
    const extract = createExtractor(world);

    // Default (cullSunShadowBelowHorizon: false): below-horizon sun with positive irradiance still casts shadows.
    expect(extract().lights.directionalCsmConfig).toBeDefined();
    world.set(sun, DirectionalLight, { direction: sunDirectionFromElevation(-5) }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();
    expect(extract().lights.directionalCsmDirection).toBeDefined();
    world.set(sun, DirectionalLight, { direction: [0, 1, 0] }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();

    // Exact zero intensity still skips shadows even when cullSunShadowBelowHorizon is false.
    world.set(sun, DirectionalLight, { intensity: 0 }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeUndefined();
    world.set(sun, DirectionalLight, { intensity: 100_000 }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();

    // Opt-in (cullSunShadowBelowHorizon: true): activates the -3 deg atmospheric extinction cutoff.
    world.set(atmo, Atmosphere, { cullSunShadowBelowHorizon: true }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeUndefined();

    // Above horizon (20 deg) and twilight (-2 deg) remain active.
    world.set(sun, DirectionalLight, { direction: sunDirectionFromElevation(20) }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();
    world.set(sun, DirectionalLight, { direction: sunDirectionFromElevation(-2) }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();

    // Below -3 deg extinction (-4 deg, -5 deg, and midnight -90 deg): skipped.
    world.set(sun, DirectionalLight, { direction: sunDirectionFromElevation(-4) }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeUndefined();
    expect(extract().lights.directionalCsmDirection).toBeUndefined();
    world.set(sun, DirectionalLight, { direction: sunDirectionFromElevation(-5) }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeUndefined();
    world.set(sun, DirectionalLight, { direction: [0, 1, 0] }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeUndefined();

    // Explicit transmittanceMinLightElevationDegrees clamp above -3 deg keeps shadows active.
    world.set(atmo, Atmosphere, { transmittanceMinLightElevationDegrees: 0 }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();

    // Restoring default clamp resumes night skip; opting back out or removing Atmosphere restores shadows.
    world.set(atmo, Atmosphere, { transmittanceMinLightElevationDegrees: -90 }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeUndefined();
    world.set(atmo, Atmosphere, { cullSunShadowBelowHorizon: false }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();
    world.set(atmo, Atmosphere, { cullSunShadowBelowHorizon: true }).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeUndefined();
    world.despawn(atmo).unwrap();
    expect(extract().lights.directionalCsmConfig).toBeDefined();
  });
});

describe('Sky Cube / PMREM IBL capture default and opt-in coalescing (#9a)', () => {
  it('rebuilds synchronously on every sun step by default and coalesces only when both opt-in thresholds are positive', async () => {
    const device = (await (await rhi.requestAdapter()).unwrap().requestDevice()).unwrap();
    const runtime = { device, deviceScope: DeviceScope.create(1, 'atmo-debounce-test') };
    try {
      const makeFrame = (
        environment: ReturnType<typeof atmosphereEnv>,
        elapsed: number | undefined,
        capturedAtmosphere?: ReturnType<typeof prepareAtmosphereStorage>,
      ) => {
        const frameState = {
          environmentFrame: environment,
          pendingAtmospherePublish: undefined as (() => void) | undefined,
        };
        return {
          runtime,
          encoder: {},
          frameState,
          skylight: {},
          capturedAtmosphere,
          world: elapsed === undefined ? undefined : { time: { elapsed } },
        } as unknown as RenderPipelineFrame;
      };

      const publish = (
        environment: ReturnType<typeof atmosphereEnv>,
        elapsed: number | undefined,
      ) => {
        const storage = prepareAtmosphereStorage(runtime, environment);
        const frame = makeFrame(environment, elapsed);
        const frameState = (
          frame as unknown as { frameState: { pendingAtmospherePublish?: () => void } }
        ).frameState;
        const baseline =
          environment.source.kind === 'atmosphere' && environment.sun !== undefined
            ? {
                entityKey: environment.source.entityKey,
                sourceKey: environment.source.sourceKey,
                atmosphere: environment.source.atmosphere,
                sun: environment.sun,
                timeSeconds: elapsed,
              }
            : undefined;
        stageAtmospherePublish(frameState, () => {
          storage.submittedSignature = environment.environmentSignature;
          storage.submittedCapture = baseline;
        });
        settleAtmospherePublish(frameState, true);
        return storage;
      };

      // Default (skyCaptureMinAngleDeg: 0, skyCaptureMaxDeferSeconds: 0): baseline synchronous rebuild on every sun step.
      const defaultEnv0 = atmosphereEnv({ elevationDeg: 30 });
      expect(atmosphereCaptureDirty(makeFrame(defaultEnv0, 0), 'full')).toBe(true);
      publish(defaultEnv0, 0);
      expect(atmosphereCaptureDirty(makeFrame(defaultEnv0, 0.016), 'full')).toBe(false);

      const defaultMicro = atmosphereEnv({ elevationDeg: 30.05 });
      expect(atmosphereCaptureDirty(makeFrame(defaultMicro, 0.016), 'full')).toBe(true);
      publish(defaultMicro, 0.016);

      // Only one of the two opt-in thresholds set still disables coalescing.
      const angleOnlyEnv = atmosphereEnv({
        elevationDeg: 30.08,
        skyCaptureMinAngleDeg: 0.5,
        skyCaptureMaxDeferSeconds: 0,
      });
      expect(atmosphereCaptureDirty(makeFrame(angleOnlyEnv, 0.032), 'full')).toBe(true);
      const deferOnlyEnv = atmosphereEnv({
        elevationDeg: 30.08,
        skyCaptureMinAngleDeg: 0,
        skyCaptureMaxDeferSeconds: 0.25,
      });
      expect(atmosphereCaptureDirty(makeFrame(deferOnlyEnv, 0.032), 'full')).toBe(true);

      // Opt-in coalescing (skyCaptureMinAngleDeg: 0.5, skyCaptureMaxDeferSeconds: 0.25).
      const optIn = { skyCaptureMinAngleDeg: 0.5, skyCaptureMaxDeferSeconds: 0.25 };
      const env0 = atmosphereEnv({ elevationDeg: 30, ...optIn });
      expect(atmosphereCaptureDirty(makeFrame(env0, 1.0), 'full')).toBe(true);
      publish(env0, 1.0);

      // Identical environment stays clean.
      expect(atmosphereCaptureDirty(makeFrame(env0, 1.016), 'full')).toBe(false);

      // Tiny continuous sun step (< 0.5 deg, < 0.25s): coalesced.
      const envMicro1 = atmosphereEnv({ elevationDeg: 30.1, ...optIn });
      expect(atmosphereCaptureDirty(makeFrame(envMicro1, 1.016), 'full')).toBe(false);
      const envMicro2 = atmosphereEnv({ elevationDeg: 30.4, ...optIn });
      expect(atmosphereCaptureDirty(makeFrame(envMicro2, 1.1), 'full')).toBe(false);

      // Crossing >= 0.5 deg triggers immediate rebuild even before 0.25s.
      const envAngleHit = atmosphereEnv({ elevationDeg: 30.55, ...optIn });
      expect(atmosphereCaptureDirty(makeFrame(envAngleHit, 1.12), 'full')).toBe(true);
      publish(envAngleHit, 1.12);

      // Very slow sun rotation coalesces until elapsed >= 0.25s.
      const envSlow = atmosphereEnv({ elevationDeg: 30.58, ...optIn });
      expect(atmosphereCaptureDirty(makeFrame(envSlow, 1.3), 'full')).toBe(false);
      expect(atmosphereCaptureDirty(makeFrame(envSlow, 1.37), 'full')).toBe(true);
      publish(envSlow, 1.37);

      // Large jump (e.g. time scrubbing / scene switch) rebuilds immediately.
      const envJump = atmosphereEnv({ elevationDeg: 60, ...optIn });
      expect(atmosphereCaptureDirty(makeFrame(envJump, 1.38), 'full')).toBe(true);

      // Significant sun intensity/color change rebuilds immediately.
      const envColorJump = atmosphereEnv({ elevationDeg: 30.59, intensity: 50_000, ...optIn });
      expect(atmosphereCaptureDirty(makeFrame(envColorJump, 1.38), 'full')).toBe(true);

      // Medium parameter change rebuilds immediately.
      const envMediumJump = atmosphereEnv({ elevationDeg: 30.59, mieScattering: 12e-6, ...optIn });
      expect(atmosphereCaptureDirty(makeFrame(envMediumJump, 1.38), 'full')).toBe(true);

      // Missing clock (headless mock without World Time) rebuilds immediately.
      expect(atmosphereCaptureDirty(makeFrame(envSlow, undefined), 'full')).toBe(false);
      const envNoClockDelta = atmosphereEnv({ elevationDeg: 30.62, ...optIn });
      expect(atmosphereCaptureDirty(makeFrame(envNoClockDelta, undefined), 'full')).toBe(true);

      // Pinned capture generation rebuilds immediately.
      const pinned = prepareAtmosphereStorage(runtime, envNoClockDelta);
      expect(atmosphereCaptureDirty(makeFrame(envNoClockDelta, 1.38, pinned), 'full')).toBe(true);
    } finally {
      releaseAtmosphere(runtime);
      await device.queue.onSubmittedWorkDone();
      runtime.deviceScope.retire();
    }
  });
});
