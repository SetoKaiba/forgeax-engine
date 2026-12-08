import type { ComponentSchema, EntityHandle, SchemaOf, ShapeOf, World } from '@forgeax/engine-ecs';
import { readMutationEpoch, readRenderArrayView } from '@forgeax/engine-ecs/projection';
import { worldRead } from '@forgeax/engine-ecs/world-read';
import { mat4, vec3 } from '@forgeax/engine-math';
import { GlobalTransform, Transform } from '@forgeax/engine-scene';
import { ok } from '@forgeax/engine-types';
import {
  AmbientOcclusion,
  antialiasFromF32,
  BarrelDistortion,
  bloomQualityFromF32,
  CAMERA_EXPOSURE_MODE_MANUAL,
  Camera,
  CameraView,
  cameraExposureFromColumns,
  cameraProjectionFromF32,
  DynamicResolution,
  MotionBlur,
  ScreenSpaceReflection,
  tonemapFromF32,
  transparencyFromF32,
  validateCameraBloom,
  validateCameraProjectionOffset,
  validateDynamicResolutionCamera,
} from '../components';
import { validateBarrelDistortionParameters } from '../components/barrel-distortion';
import { CAMERA_VIEW_DEFAULTS } from '../components/camera-view';
import { ClippingPlanes, extractClippingPlanes } from '../components/clipping-planes';
import { DepthOfField } from '../components/depth-of-field';
import { LensEffects, resolveLensEffects } from '../components/lens-effects';
import { LensFlare, resolveLensFlare } from '../components/lens-flare';
import { LightShafts, resolveLightShafts } from '../components/light-shafts';
import { validateChannelMask } from '../components/lighting-channels';
import { Outline, resolveOutline } from '../components/outline';
import {
  PlanarReflection,
  type PlanarReflectionData,
  PlanarReflectionInvalidError,
} from '../components/planar-reflection';
import { resolveStereoCamera, StereoCamera } from '../components/stereo-camera';
import { renderAblation } from '../diagnostics/render-ablation';
import { createEnvironmentQuery, readEnvironmentPose } from '../extract/environment-gate';
import {
  depthOfFieldRequestFailure,
  resolveDepthOfFieldParams,
} from '../features/depth-of-field/depth-of-field-params';
import { resolveMotionBlurParams } from '../features/motion-blur/motion-blur-params';
import { definedProps } from '../gpu-resource';
import type { CameraSnapshot } from '../render-contract';
import { collectCubeCameraSnapshots, resolveCameraTarget } from '../render-system-extract';
import { type ActiveCamera, getActiveCamera } from '../systems/active-camera';
import type { RenderTarget } from '../targets/contracts';
import type { EnvironmentCameraReader } from './environment-frame-gate';

const CAMERA_EFFECT_COMPONENTS = [
  CameraView,
  MotionBlur,
  DynamicResolution,
  ScreenSpaceReflection,
  AmbientOcclusion,
  DepthOfField,
  BarrelDistortion,
  LensEffects,
  LensFlare,
  LightShafts,
  ClippingPlanes,
  Outline,
  PlanarReflection,
  StereoCamera,
] as const;

const collectCameraSnapshotsQuery = createEnvironmentQuery({
  read: [Camera],
  optional: CAMERA_EFFECT_COMPONENTS,
  with: [Transform, GlobalTransform],
});

/**
 * The capture camera of a PlanarReflection: the display camera's view without
 * its display target. Target 0 leaves the target unset; the Renderer leases the
 * capture target when it prepares the view.
 */
function planarCaptureSnapshot(
  world: World,
  snapshot: CameraSnapshot,
  planar: { readonly target: number; readonly normal: Float32Array } & Record<string, unknown>,
): CameraSnapshot {
  const reflectionTarget =
    planar.target === 0 ? undefined : resolveCameraTarget(world, planar.target);
  if (planar.target !== 0 && reflectionTarget === undefined)
    throw new PlanarReflectionInvalidError('target');
  const { view: _view, target: _displayTarget, ...capture } = snapshot;
  const { target: _target, ...reflection } = planar;
  return {
    ...capture,
    ...(reflectionTarget === undefined ? {} : { target: reflectionTarget }),
    planarReflection: { ...reflection, normal: new Float32Array(planar.normal) },
  } as CameraSnapshot;
}

/**
 * PlanarReflection admission: a render-target camera needs an explicit view,
 * the mirror needs a positive update interval, the normal distortion radius is
 * finite and non-negative, and the engine-owned target scale is finite and
 * positive. A zero target asks the Renderer to own the capture target.
 */
function validatePlanarReflection(
  planar: Pick<
    PlanarReflectionData,
    | 'updateIntervalFrames'
    | 'distortion'
    | 'resolutionScale'
    | 'distanceFadeStartM'
    | 'distanceFadeEndM'
    | 'angleFadeStartDegrees'
    | 'angleFadeEndDegrees'
  >,
  camTarget: number,
  cameraView: unknown,
): void {
  if (camTarget !== 0 && cameraView === undefined) throw new PlanarReflectionInvalidError('camera');
  if (!(Number.isFinite(planar.resolutionScale) && planar.resolutionScale > 0))
    throw new PlanarReflectionInvalidError('resolutionScale');
  if (planar.updateIntervalFrames < 1)
    throw new PlanarReflectionInvalidError('updateIntervalFrames');
  if (!(Number.isFinite(planar.distortion) && planar.distortion >= 0))
    throw new PlanarReflectionInvalidError('distortion');
  if (
    !(
      planar.distanceFadeStartM >= 0 &&
      planar.distanceFadeStartM < planar.distanceFadeEndM &&
      Number.isFinite(planar.distanceFadeEndM)
    )
  )
    throw new PlanarReflectionInvalidError('distanceFade');
  if (
    !(
      planar.angleFadeStartDegrees >= 0 &&
      planar.angleFadeStartDegrees < planar.angleFadeEndDegrees &&
      planar.angleFadeEndDegrees <= 90
    )
  )
    throw new PlanarReflectionInvalidError('angleFade');
}

/** A local submission reads its World camera columns once for declarations and extraction. */
export class SubmissionCameras implements EnvironmentCameraReader {
  private world: World | undefined;
  private epoch: number | undefined;
  private key: string | undefined;
  private snapshots: CameraSnapshot[] | undefined;

  readCameras(world: World, extract: () => CameraSnapshot[], key?: string): CameraSnapshot[] {
    const epoch = readMutationEpoch(world);
    if (
      this.snapshots !== undefined &&
      this.world === world &&
      this.epoch === epoch &&
      this.key === key
    )
      return this.snapshots;
    const snapshots = extract();
    this.world = world;
    this.epoch = epoch;
    this.key = key;
    this.snapshots = snapshots;
    return snapshots;
  }

  release(): void {
    this.world = this.snapshots = undefined;
  }
}

/** Camera projections belong to the source reader; nested hits retain their ECS dependencies. */
export function collectCameraSnapshots(
  world: World,
  reader?: EnvironmentCameraReader,
): CameraSnapshot[] {
  const selection = getActiveCamera(world);
  const key =
    selection?.viewEntity === undefined
      ? 'cameras'
      : `cameras:${selection.entity}:${selection.viewEntity}`;
  return reader === undefined
    ? buildCameraSnapshots(world, selection)
    : reader.readCameras(world, () => buildCameraSnapshots(world, selection), key);
}

/** Diagnostic ablation: `fxaa: false` turns authored FXAA off. */
function ablatedAntialias<T>(authored: T): T | 'none' {
  return renderAblation()?.fxaa === false && authored === 'fxaa' ? 'none' : authored;
}

/** Diagnostic ablation: `bloom: false` turns camera bloom off. */
function ablatedBloom<T>(authored: () => T): T | 'off' {
  return renderAblation()?.bloom === false ? 'off' : authored();
}

function readCameraColorLut(world: World, entity: EntityHandle): number {
  return (
    Number(world[worldRead].getFieldValue(entity, Camera, 'generatedColorLut')) ||
    Number(world[worldRead].getFieldValue(entity, Camera, 'colorLut'))
  );
}

function checkViewDepthOfField(
  depthOfField: Parameters<typeof resolveDepthOfFieldParams>[0] | undefined,
  projection: ReturnType<typeof cameraProjectionFromF32>,
  fov: number,
  near: number,
  far: number,
) {
  const depthOfFieldResult =
    depthOfField === undefined
      ? NO_CAMERA_EFFECT
      : resolveDepthOfFieldParams(depthOfField, { projection, fov, near, far });
  return {
    depthOfFieldResult,
    depthOfFieldError: depthOfFieldResult.ok
      ? undefined
      : depthOfFieldRequestFailure(depthOfFieldResult.error),
  };
}

const CAMERA_SCALAR_FIELDS = [
  'projection',
  'fov',
  'cullMask',
  'orderOpaqueByLayer',
  'near',
  'far',
  'postProcessing',
  'exposureMode',
  'exposure',
  'temperature',
  'tint',
  'colorLutStrength',
  'antialias',
  'taaFlickering',
  'targetLayer',
  'historyVersion',
  'aspect',
  'autoAspect',
  'left',
  'right',
  'bottom',
  'top',
  'tonemap',
  'whitePoint',
  'transparency',
  'bloom',
  'bloomThreshold',
  'bloomQuality',
  'bloomIntensity',
  'bloomSmoothWidth',
  'bloomRadius',
  'compensationEv',
] as const;
type CameraScalarField = (typeof CAMERA_SCALAR_FIELDS)[number];

function buildCameraSnapshots(world: World, selection: ActiveCamera | undefined): CameraSnapshot[] {
  const cameras: CameraSnapshot[] = [];
  const override = viewpointSelection(world, selection);
  const cameraQuery = collectCameraSnapshotsQuery(world).unwrap();
  for (const batch of cameraQuery.batches().unwrap()) {
    const entities = batch.entities;
    const effectColumns: CameraEffectColumns = {};
    const cols = {} as Record<CameraScalarField, ArrayLike<number>>;
    for (const field of CAMERA_SCALAR_FIELDS) cols[field] = batch.read(Camera, field);

    const selection = batch.kind === 'indexed' ? batch.rows : undefined;
    const first = batch.kind === 'range' ? batch.start : 0;

    for (let ordinal = 0; ordinal < batch.count; ordinal++) {
      const physicalRow =
        selection === undefined ? first + ordinal : (selection[ordinal] as number);
      const num = (field: CameraScalarField): number => cols[field][physicalRow] as number;
      const entity = entities[physicalRow] as EntityHandle;
      const postProcessing = num('postProcessing') === 1;
      const effectInputs =
        override?.entity === entity
          ? readViewSourceEffects(world, override.viewEntity as EntityHandle)
          : readCameraEffectInputs(world, batch, effectColumns, entity, physicalRow);
      // Retain source-effect dependencies without projecting a second view or
      // observing its unused pose. Authored camera components stay untouched.
      if (override?.viewEntity === entity) continue;
      const camTarget = world[worldRead].getFieldValue(entity, Camera, 'target') as ShapeOf<
        SchemaOf<typeof Camera>
      >['target'];
      const camColorLut = readCameraColorLut(world, entity);
      const camProjectionOffset = readRenderArrayView(
        world,
        entity,
        Camera,
        'projectionOffset',
      ) as Float32Array;

      const cameraView = effectInputs.CameraView;
      const clipping = extractClippingPlanes(effectInputs.ClippingPlanes);
      const planar = effectInputs.PlanarReflection;
      if (planar !== undefined) validatePlanarReflection(planar, camTarget, cameraView);
      const barrelDistortion = effectInputs.BarrelDistortion;
      const { lensEffects, lensFlare, lightShafts, outline, motionBlurParams } =
        resolveCameraLensInputs(effectInputs);
      const dynamicResolution = effectInputs.DynamicResolution;
      const projection = cameraProjectionFromF32(num('projection'));
      const { depthOfFieldResult, depthOfFieldError } = checkViewDepthOfField(
        effectInputs.DepthOfField,
        projection,
        num('fov'),
        num('near'),
        num('far'),
      );
      const view = readEnvironmentPose(world, entity);
      if (view === undefined) continue;
      const worldMat = new Float32Array(view);
      const target = resolveCameraTarget(world, camTarget);
      const captureCameraOutput = () => {
        const hasNonDefaultOutput =
          num('exposureMode') !== CAMERA_EXPOSURE_MODE_MANUAL ||
          num('exposure') !== 1 ||
          num('temperature') !== 6504 ||
          num('tint') !== 0 ||
          camColorLut !== 0 ||
          num('colorLutStrength') !== Camera.fields.colorLutStrength.default;
        return postProcessing && hasNonDefaultOutput
          ? {
              exposure: cameraExposureFromColumns({
                exposureMode: num('exposureMode'),
                exposure: num('exposure'),
                compensationEv: num('compensationEv'),
                rangeEv: readRenderArrayView(world, entity, Camera, 'rangeEv') as Float32Array,
                rates: readRenderArrayView(world, entity, Camera, 'rates') as Float32Array,
              }),
              temperature: num('temperature'),
              tint: num('tint'),
              colorLut: camColorLut,
              colorLutStrength: num('colorLutStrength'),
            }
          : undefined;
      };
      const output = captureCameraOutput();
      const requestedAntialias = antialiasFromF32(num('antialias'));
      const antialias = ablatedAntialias(
        postProcessing || requestedAntialias === 'msaa' ? requestedAntialias : 'none',
      );
      const dynamicResolutionResult =
        dynamicResolution === undefined
          ? NO_CAMERA_EFFECT
          : validateDynamicResolutionCamera(dynamicResolution, antialias);
      if (!dynamicResolutionResult.ok) throw dynamicResolutionResult.error;
      const barrelDistortionResult =
        barrelDistortion === undefined
          ? NO_CAMERA_EFFECT
          : validateBarrelDistortionParameters(barrelDistortion);
      if (!barrelDistortionResult.ok) throw barrelDistortionResult.error;
      const stereo =
        effectInputs.StereoCamera === undefined
          ? undefined
          : resolveStereoCamera(effectInputs.StereoCamera, {
              projection,
              near: num('near'),
              target: target !== undefined,
              planarReflection: planar !== undefined,
            });
      // A stereo camera always composes as a view; without CameraView it covers the screen.
      const composedView = cameraView ?? (stereo === undefined ? undefined : CAMERA_VIEW_DEFAULTS);
      const cullMask = num('cullMask');
      assertCameraCullMask(cullMask);
      const clearColor = readRenderArrayView(world, entity, Camera, 'clearColor') as Float32Array;
      const targetLayer = num('targetLayer');
      const snapshot: CameraSnapshot = definedProps({
        cullMask,
        orderOpaqueByLayer: num('orderOpaqueByLayer') === 1 ? (true as const) : undefined,
        entityKey: entity as number,
        view:
          composedView === undefined
            ? undefined
            : {
                viewport: new Float32Array(composedView.viewport),
                order: composedView.order,
                resolutionScale: composedView.resolutionScale,
                maxRenderShortSide: composedView.maxRenderShortSide,
                updateInterval: composedView.updateInterval,
                enabled: composedView.enabled,
              },
        stereo,
        target,
        targetLayer: target === undefined || targetLayer === 0 ? undefined : targetLayer,
        historyVersion: num('historyVersion'),
        position: mat4.getTranslation(vec3.create(), worldMat),
        world: worldMat,
        fov: num('fov'),
        aspect: num('aspect'),
        autoAspect: num('autoAspect') === 1,
        projectionOffset: validateCameraProjectionOffset(camProjectionOffset),
        near: num('near'),
        far: num('far'),
        projection,
        orthoLeft: num('left'),
        orthoRight: num('right'),
        orthoBottom: num('bottom'),
        orthoTop: num('top'),
        postProcessing,
        tonemap: tonemapFromF32(num('tonemap')),
        exposure: num('exposure'),
        whitePoint: num('whitePoint'),
        output,
        antialias,
        taaFlickering: num('taaFlickering') === 0 ? (false as const) : undefined,
        transparency: transparencyFromF32(num('transparency')),
        dynamicResolution: postProcessing ? dynamicResolutionResult.value : undefined,
        bloom: !postProcessing
          ? 'off'
          : ablatedBloom(() =>
              validateCameraBloom(
                num('bloom'),
                num('bloomThreshold'),
                num('bloomIntensity'),
                num('bloomSmoothWidth'),
                num('bloomRadius'),
              ),
            ),
        bloomQuality: bloomQualityFromF32(num('bloomQuality')),
        bloomThreshold: num('bloomThreshold'),
        bloomIntensity: num('bloomIntensity'),
        bloomSmoothWidth: num('bloomSmoothWidth'),
        bloomRadius: num('bloomRadius'),
        clearColor: [
          clearColor[0] as number,
          clearColor[1] as number,
          clearColor[2] as number,
          clearColor[3] as number,
        ] as [number, number, number, number],
        ...(postProcessing
          ? {
              depthOfField: depthOfFieldResult.ok ? depthOfFieldResult.value : undefined,
              depthOfFieldError,
              motionBlur: motionBlurParams,
              outline,
              lensEffects,
              lensFlare,
              lightShafts,
              barrelDistortion: barrelDistortionResult.value,
            }
          : {}),
        clipping,
        ambientOcclusion: effectInputs.AmbientOcclusion,
        screenSpaceReflection: effectInputs.ScreenSpaceReflection,
      });

      cameras.push(snapshot);
      if (planar !== undefined) cameras.push(planarCaptureSnapshot(world, snapshot, planar));
    }
  }
  const validatePlanarTargetWriters = () => {
    const planarTargets = new Set<RenderTarget>();
    const otherTargets = new Set(
      cameras
        .filter((camera) => camera.planarReflection === undefined)
        .map((camera) => camera.target),
    );
    for (const camera of collectCubeCameraSnapshots(world)) otherTargets.add(camera.target);
    for (const camera of cameras) {
      if (camera.planarReflection === undefined || camera.target === undefined) continue;
      if (planarTargets.has(camera.target) || otherTargets.has(camera.target))
        throw new PlanarReflectionInvalidError('target-writer');
      planarTargets.add(camera.target);
    }
  };
  validatePlanarTargetWriters();
  return cameras;
}

type CameraQuery = ReturnType<ReturnType<typeof collectCameraSnapshotsQuery>['unwrap']>;
type CameraBatch =
  ReturnType<ReturnType<CameraQuery['batches']>['unwrap']> extends Iterable<infer B> ? B : never;

type CameraEffectInputs = {
  [C in (typeof CAMERA_EFFECT_COMPONENTS)[number] as C['name']]?: ShapeOf<SchemaOf<C>>;
};

function viewpointSelection(
  world: World,
  selection: ActiveCamera | undefined,
): (ActiveCamera & { readonly viewEntity: number }) | undefined {
  if (selection?.viewEntity === undefined || selection.viewEntity === selection.entity)
    return undefined;
  for (const entity of [selection.entity, selection.viewEntity]) {
    if (
      !world.hasComponent(entity as EntityHandle, Camera) ||
      !world.hasComponent(entity as EntityHandle, Transform) ||
      !world.hasComponent(entity as EntityHandle, GlobalTransform)
    )
      return undefined;
  }
  return { ...selection, viewEntity: selection.viewEntity };
}

/** Selected viewpoints borrow the same companion inputs as their source view. */
function readViewSourceEffects(world: World, entity: EntityHandle): CameraEffectInputs {
  const inputs: Record<string, unknown> = {};
  for (const component of CAMERA_EFFECT_COMPONENTS) {
    if (world.hasComponent(entity, component))
      inputs[component.name] = world.get<ComponentSchema>(entity, component).unwrap();
  }
  return inputs as CameraEffectInputs;
}

/** Borrowed columns stay inside one live batch; no cached view escapes a snapshot. */
type CameraEffectColumns = Record<string, Record<string, ArrayLike<number> | undefined>>;

interface CameraEffectReadSpec {
  readonly component: import('@forgeax/engine-ecs').Component;
  readonly nums?: readonly string[];
  readonly numDefaults?: Readonly<Record<string, number>>;
  readonly bool1?: readonly string[];
  readonly boolNonZero?: readonly string[];
  readonly arrays?: readonly string[];
  readonly fields?: readonly string[];
  readonly spreadBase?: boolean;
}

const CAMERA_EFFECT_SPECS: readonly CameraEffectReadSpec[] = [
  {
    component: CameraView,
    nums: ['order', 'resolutionScale', 'maxRenderShortSide', 'updateInterval'],
    bool1: ['enabled'],
    arrays: ['viewport'],
  },
  {
    component: ClippingPlanes,
    nums: ['count'],
    bool1: ['intersection', 'clipShadows', 'caps'],
    arrays: ['planes'],
  },
  {
    component: PlanarReflection,
    nums: [
      'distance',
      'clipBias',
      'distanceFadeStartM',
      'distanceFadeEndM',
      'angleFadeStartDegrees',
      'angleFadeEndDegrees',
      'captureCullMask',
      'captureExtraFovDegrees',
      'updateIntervalFrames',
      'requestVersion',
    ],
    numDefaults: { distortion: 0, resolutionScale: 1 },
    bool1: ['generateMipmaps'],
    arrays: ['normal'],
    fields: ['target'],
  },
  {
    component: MotionBlur,
    nums: ['shutterAngle', 'maxRadiusPixels', 'sampleCount', 'targetFps'],
  },
  { component: BarrelDistortion, nums: ['strength', 'centerX', 'centerY'] },
  {
    component: LensEffects,
    nums: [
      'vignetteIntensity',
      'vignetteRadius',
      'vignetteSoftness',
      'chromaticAberration',
      'chromaticAberrationStartOffset',
      'grainIntensity',
      'grainSize',
    ],
    arrays: ['vignetteColor'],
  },
  {
    component: LensFlare,
    nums: ['intensity', 'threshold', 'bokehSize'],
    arrays: ['tint', 'ghostTints', 'ghostScales'],
  },
  {
    component: LightShafts,
    nums: [
      'intensity',
      'threshold',
      'maxBrightness',
      'falloffRadius',
      'occlusionDepthRange',
      'samples',
    ],
    arrays: ['tint'],
  },
  {
    component: Outline,
    spreadBase: true,
    nums: ['width', 'occlusion'],
    arrays: ['entities', 'visibleColor', 'hiddenColor'],
  },
  {
    component: DepthOfField,
    nums: ['focusDistance', 'fStop', 'sensorHeight', 'maxRadiusPixels', 'quality', 'blurSide'],
  },
  { component: DynamicResolution, nums: ['targetGpuMs', 'minScale', 'maxScale'] },
  {
    component: ScreenSpaceReflection,
    nums: ['maxDistance', 'thickness', 'maxRoughness', 'resolutionScale'],
  },
  {
    component: AmbientOcclusion,
    nums: ['radius', 'bias', 'intensity', 'power', 'fadeDistance', 'fadeRadius', 'quality'],
    boolNonZero: ['enabled'],
  },
  {
    component: StereoCamera,
    nums: ['eyeSeparation', 'convergence', 'layout'],
    bool1: ['swapEyes'],
  },
];

function cacheEffectColumns(
  batch: CameraBatch,
  spec: CameraEffectReadSpec,
): Record<string, ArrayLike<number> | undefined> {
  const cols: Record<string, ArrayLike<number> | undefined> = {};
  for (const field of [
    ...(spec.nums ?? []),
    ...(spec.bool1 ?? []),
    ...(spec.boolNonZero ?? []),
    ...Object.keys(spec.numDefaults ?? {}),
  ])
    cols[field] = batch.read(spec.component as never, field as never) as
      | ArrayLike<number>
      | undefined;
  return cols;
}

function readCameraEffectRow(
  world: World,
  numeric: Record<string, ArrayLike<number> | undefined>,
  spec: CameraEffectReadSpec,
  entity: EntityHandle,
  physicalRow: number,
): Record<string, unknown> {
  const out: Record<string, unknown> = spec.spreadBase
    ? { ...(world.get(entity, spec.component).unwrap() as Record<string, unknown>) }
    : {};
  for (const field of spec.fields ?? [])
    out[field] = world[worldRead].getFieldValue(entity, spec.component, field as never);
  for (const field of spec.arrays ?? [])
    out[field] = readRenderArrayView(world, entity, spec.component, field as never);
  for (const field of spec.nums ?? []) out[field] = numeric[field]?.[physicalRow];
  if (spec.numDefaults !== undefined) {
    for (const [field, fallback] of Object.entries(spec.numDefaults))
      out[field] = numeric[field]?.[physicalRow] ?? fallback;
  }
  for (const field of spec.bool1 ?? []) out[field] = numeric[field]?.[physicalRow] === 1;
  for (const field of spec.boolNonZero ?? []) out[field] = numeric[field]?.[physicalRow] !== 0;
  return out;
}

function readCameraEffectInputs(
  world: World,
  batch: CameraBatch,
  columns: CameraEffectColumns,
  entity: EntityHandle,
  physicalRow: number,
): CameraEffectInputs {
  const inputs: Record<string, unknown> = {};
  for (const spec of CAMERA_EFFECT_SPECS) {
    if (!world.hasComponent(entity, spec.component)) continue;
    const key = spec.component.name;
    let numeric = columns[key];
    if (numeric === undefined) {
      numeric = cacheEffectColumns(batch, spec);
      columns[key] = numeric;
    }
    inputs[key] = readCameraEffectRow(world, numeric, spec, entity, physicalRow);
  }
  return inputs as CameraEffectInputs;
}

// No capability escapes this collector through an absent effect.
const NO_CAMERA_EFFECT = ok(undefined);

function resolveCameraLensInputs(inputs: CameraEffectInputs) {
  const lensEffects =
    inputs.LensEffects === undefined ? undefined : resolveLensEffects(inputs.LensEffects).unwrap();
  const lensFlare =
    inputs.LensFlare === undefined ? undefined : resolveLensFlare(inputs.LensFlare).unwrap();
  const outline =
    inputs.Outline === undefined ? undefined : resolveOutline(inputs.Outline).unwrap();
  const motionBlurParams =
    inputs.MotionBlur === undefined
      ? undefined
      : resolveMotionBlurParams(inputs.MotionBlur).unwrap();
  const lightShafts =
    inputs.LightShafts === undefined ? undefined : resolveLightShafts(inputs.LightShafts).unwrap();
  return { lensEffects, lensFlare, lightShafts, outline, motionBlurParams };
}

function assertCameraCullMask(mask: number): void {
  const error = validateChannelMask(mask, 'cullMask');
  if (error) throw error;
}
