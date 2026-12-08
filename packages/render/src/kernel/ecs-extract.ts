// Pure ECS World -> KernelStandardFrameInput extractor for `@forgeax/engine-render`.
// Reads canonical ECS components (`Camera`, `Transform`, `GlobalTransform`, `MeshFilter`,
// `MeshRenderer`, `DirectionalLight`, `PointLight`, `SpotLight`, `Skylight`, `Fog`,
// `ShadowParticipation`, `Visibility`) without mutating the source World.

import type { EntityHandle, World } from '@forgeax/engine-ecs';
import { routeWorldError } from '@forgeax/engine-ecs/projection';
import {
  type KernelStandardCameraInput,
  type KernelStandardFogInput,
  type KernelStandardFrameInput,
  type KernelStandardLensEffectsInput,
  type KernelStandardLensFlareInput,
  type KernelStandardLightInput,
  type KernelStandardRenderObjectInput,
  type KernelStandardSkyboxInput,
  type KernelStandardSkylightInput,
  type KernelTonemapMode,
  kernelMat4Invert,
  kernelMat4Multiply,
  kernelMat4Ortho,
  kernelMat4Perspective,
} from '@forgeax/engine-render-kernel';
import { GlobalTransform, Transform } from '@forgeax/engine-scene';
import { BarrelDistortion } from '../components/barrel-distortion';
import {
  ANTIALIAS_FXAA,
  ANTIALIAS_MSAA_FXAA,
  BLOOM_ENABLED,
  CAMERA_EXPOSURE_MODE_AUTO,
  CAMERA_EXPOSURE_MODE_AUTO_UE,
  CAMERA_PROJECTION_ORTHOGRAPHIC,
  Camera,
  TONEMAP_ACES_FILMIC,
  TONEMAP_AGX,
  TONEMAP_CINEON,
  TONEMAP_LINEAR,
  TONEMAP_NEUTRAL,
  TONEMAP_NONE,
  TONEMAP_REINHARD,
  TONEMAP_REINHARD_EXTENDED,
  TONEMAP_UE_FILMIC,
} from '../components/camera';
import { CameraView } from '../components/camera-view';
import { ClippingPlanes, extractClippingPlanes } from '../components/clipping-planes';
import { DirectionalLight } from '../components/directional-light';
import { Fog, FogModeValue } from '../components/fog';
import { LensEffects, resolveLensEffects } from '../components/lens-effects';
import { LensFlare, resolveLensFlare } from '../components/lens-flare';
import { validateRectAreaLightData } from '../components/light-helpers';
import { MeshFilter } from '../components/mesh-filter';
import { MeshRenderer } from '../components/mesh-renderer';
import { MotionBlur } from '../components/motion-blur';
import { PointLight } from '../components/point-light';
import { PointLightShadow } from '../components/point-light-shadow';
import { RectAreaLight } from '../components/rect-area-light';
import { ShadowParticipation } from '../components/shadow-participation';
import { Skylight } from '../components/skylight';
import { SpotLight } from '../components/spot-light';
import { readDirectLightFunction } from '../extract/light-function';
import { resolveVisibility } from '../extract/visibility';
import type { LightFunctionAtlasCandidate } from '../prepare/light-function-atlas/types';
import { buildRectAreaWorldFrame } from '../render-system-extract';
import { getActiveCamera } from '../systems/active-camera';
import type { KernelLightModifierCandidate } from './light-modifiers';

export interface ExtractWorldToKernelOptions {
  readonly width: number;
  readonly height: number;
  readonly skybox?: KernelStandardSkyboxInput | undefined;
  readonly readbackTicketId?: number | undefined;
  readonly userData?: unknown;
  /** Fallback clear color when no Camera entity overrides it. */
  readonly defaultClearColor?: readonly [number, number, number, number] | undefined;
  /** Optional explicit Camera entity to extract (e.g. an offscreen RenderTarget camera). */
  readonly cameraEntity?: EntityHandle | undefined;
  /** Optional RenderProfile veto for screen-space contact shadows (`false` disables). */
  readonly contactShadows?: boolean | undefined;
}

/** The identity test of `writePoseMatrixAt`, on the matrix starting at `o`. */
export function isIdentityMat4At(m: ArrayLike<number>, o: number): boolean {
  return (
    m[o] === 1 &&
    m[o + 5] === 1 &&
    m[o + 10] === 1 &&
    m[o + 15] === 1 &&
    m[o + 12] === 0 &&
    m[o + 13] === 0 &&
    m[o + 14] === 0 &&
    m[o + 1] === 0 &&
    m[o + 2] === 0 &&
    m[o + 4] === 0 &&
    m[o + 6] === 0 &&
    m[o + 8] === 0 &&
    m[o + 9] === 0
  );
}

function isIdentityMat4(m: ArrayLike<number>): boolean {
  return isIdentityMat4At(m, 0);
}

function composeTrsMat4At(
  pos: ArrayLike<number>,
  quat: ArrayLike<number>,
  scale: ArrayLike<number>,
  out: Float32Array,
  offset: number,
): void {
  const x = quat[0] ?? 0;
  const y = quat[1] ?? 0;
  const z = quat[2] ?? 0;
  const w = quat[3] ?? 1;
  const sx = scale[0] ?? 1;
  const sy = scale[1] ?? 1;
  const sz = scale[2] ?? 1;
  const x2 = x + x;
  const y2 = y + y;
  const z2 = z + z;
  const xx = x * x2;
  const xy = x * y2;
  const xz = x * z2;
  const yy = y * y2;
  const yz = y * z2;
  const zz = z * z2;
  const wx = w * x2;
  const wy = w * y2;
  const wz = w * z2;
  out[offset] = (1 - (yy + zz)) * sx;
  out[offset + 1] = (xy + wz) * sx;
  out[offset + 2] = (xz - wy) * sx;
  out[offset + 3] = 0;
  out[offset + 4] = (xy - wz) * sy;
  out[offset + 5] = (1 - (xx + zz)) * sy;
  out[offset + 6] = (yz + wx) * sy;
  out[offset + 7] = 0;
  out[offset + 8] = (xz + wy) * sz;
  out[offset + 9] = (yz - wx) * sz;
  out[offset + 10] = (1 - (xx + yy)) * sz;
  out[offset + 11] = 0;
  out[offset + 12] = pos[0] ?? 0;
  out[offset + 13] = pos[1] ?? 0;
  out[offset + 14] = pos[2] ?? 0;
  out[offset + 15] = 1;
}

/**
 * Writes an entity's 4x4 column-major world matrix directly into `out[offset..offset+16]`
 * with zero heap allocation.
 */
export function writePoseMatrixAt(
  gt: { readonly world?: Float32Array | ArrayLike<number> | undefined } | undefined,
  t:
    | {
        readonly pos: ArrayLike<number>;
        readonly quat: ArrayLike<number>;
        readonly scale: ArrayLike<number>;
      }
    | undefined,
  out: Float32Array,
  offset = 0,
): void {
  if (gt?.world !== undefined && !isIdentityMat4(gt.world)) {
    for (let i = 0; i < 16; i++) out[offset + i] = gt.world[i] ?? 0;
    return;
  }
  if (t !== undefined) {
    composeTrsMat4At(t.pos, t.quat, t.scale, out, offset);
    return;
  }
  if (gt?.world !== undefined) {
    for (let i = 0; i < 16; i++) out[offset + i] = gt.world[i] ?? 0;
    return;
  }
  for (let i = 0; i < 16; i++) out[offset + i] = 0;
  out[offset] = 1;
  out[offset + 5] = 1;
  out[offset + 10] = 1;
  out[offset + 15] = 1;
}

function resolvePoseMatrix(
  gt: { readonly world?: Float32Array | ArrayLike<number> | undefined } | undefined,
  t:
    | {
        readonly pos: ArrayLike<number>;
        readonly quat: ArrayLike<number>;
        readonly scale: ArrayLike<number>;
      }
    | undefined,
): Float32Array {
  const out = new Float32Array(16);
  writePoseMatrixAt(gt, t, out, 0);
  return out;
}

function mapCameraTonemap(code: number): KernelTonemapMode {
  if (code === TONEMAP_UE_FILMIC) return 'ue-filmic';
  if (code === TONEMAP_AGX) return 'agx';
  if (code === TONEMAP_REINHARD_EXTENDED) return 'reinhard-extended';
  if (code === TONEMAP_REINHARD) return 'reinhard';
  if (code === TONEMAP_NEUTRAL) return 'neutral';
  if (code === TONEMAP_CINEON) return 'cineon';
  if (code === TONEMAP_NONE || code === TONEMAP_LINEAR) return 'none';
  if (code === TONEMAP_ACES_FILMIC) return 'aces';
  return 'aces';
}

function extractCameraBloom(cam: {
  readonly postProcessing?: boolean;
  readonly bloom: number;
  readonly bloomThreshold: number;
  readonly bloomIntensity: number;
  readonly bloomRadius: number;
  readonly bloomSmoothWidth?: number;
}) {
  const active =
    cam.postProcessing !== false &&
    cam.bloom === BLOOM_ENABLED &&
    (!Number.isFinite(cam.bloomIntensity) || cam.bloomIntensity > 0);
  if (!active) return undefined;
  return {
    enabled: true as const,
    threshold: cam.bloomThreshold,
    intensity: cam.bloomIntensity,
    radius: Number.isFinite(cam.bloomRadius) ? cam.bloomRadius : 0,
    smoothWidth: Number.isFinite(cam.bloomSmoothWidth) ? cam.bloomSmoothWidth : 0.01,
  };
}

function extractCameraAutoExposure(cam: {
  readonly exposureMode: number;
  readonly exposure: number;
  readonly compensationEv: number;
  readonly rangeEv: ArrayLike<number>;
  readonly rates: ArrayLike<number>;
}): KernelStandardCameraInput['autoExposure'] {
  if (
    cam.exposureMode !== CAMERA_EXPOSURE_MODE_AUTO &&
    cam.exposureMode !== CAMERA_EXPOSURE_MODE_AUTO_UE
  ) {
    return undefined;
  }
  return {
    mode: cam.exposureMode === CAMERA_EXPOSURE_MODE_AUTO_UE ? 'ue-eye-adaptation' : 'auto',
    fallback: cam.exposure > 0 ? cam.exposure : 1.0,
    compensationEv: Number.isFinite(cam.compensationEv) ? cam.compensationEv : 0,
    rangeEv: [cam.rangeEv?.[0] ?? -8, cam.rangeEv?.[1] ?? 8],
    rates: [cam.rates?.[0] ?? 3, cam.rates?.[1] ?? 1],
  };
}

function extractCameraOptics(
  cam: {
    readonly projection: number;
    readonly near: number;
    readonly far: number;
    readonly fov: number;
    readonly aspect: number;
    readonly autoAspect?: boolean | undefined;
    readonly left: number;
    readonly right: number;
    readonly bottom: number;
    readonly top: number;
  },
  fallbackAspect: number,
  hasCameraView = false,
) {
  const proj = new Float32Array(16);
  const isOrtho = cam.projection === CAMERA_PROJECTION_ORTHOGRAPHIC;
  const near = Math.max(0.01, cam.near);
  const far = Math.max(cam.far, 1);
  const fov = cam.fov > 0 ? cam.fov : (60 * Math.PI) / 180;
  const useAuthoredAspect = hasCameraView ? cam.autoAspect === false : true;
  const aspect = useAuthoredAspect && cam.aspect > 0 ? cam.aspect : fallbackAspect;
  if (isOrtho) {
    kernelMat4Ortho(cam.left, cam.right, cam.bottom, cam.top, near, far, proj);
  } else {
    kernelMat4Perspective(fov, aspect, near, far, proj);
  }
  return {
    proj,
    near,
    far,
    fov,
    aspect,
    projection: (isOrtho ? 'orthographic' : 'perspective') as 'orthographic' | 'perspective',
    ...(isOrtho
      ? {
          orthoHalfWidth: Math.max(0.1, Math.abs(cam.right - cam.left) * 0.5),
          orthoHalfHeight: Math.max(0.1, Math.abs(cam.top - cam.bottom) * 0.5),
        }
      : {}),
  };
}

function extractCameraClippingFields(
  clipData: Parameters<typeof extractClippingPlanes>[0],
): Pick<
  KernelStandardCameraInput,
  'clippingPlane' | 'clippingPlane1' | 'clipIntersection' | 'clipCaps'
> {
  const clip = extractClippingPlanes(clipData);
  if (clip === undefined || clip.planes.length === 0) return {};
  return {
    ...(clip.planes[0] === undefined ? {} : { clippingPlane: clip.planes[0] }),
    ...(clip.planes[1] === undefined ? {} : { clippingPlane1: clip.planes[1] }),
    ...(clip.intersection ? { clipIntersection: true } : {}),
    ...(clip.caps ? { clipCaps: true } : {}),
  };
}

function cameraMatchesSelection(
  entity: EntityHandle,
  targetRef: number | undefined,
  cameraEntity: EntityHandle | undefined,
): boolean {
  if (cameraEntity !== undefined) return entity === cameraEntity;
  return targetRef === undefined || targetRef === 0;
}

function extractLensEffectsInput(
  lensData: Parameters<typeof resolveLensEffects>[0],
): KernelStandardLensEffectsInput | undefined {
  const lensRes = resolveLensEffects(lensData);
  if (!lensRes.ok || lensRes.value === undefined) return undefined;
  const s = lensRes.value;
  return {
    chromaticAberration: s.chromaticAberration,
    chromaticAberrationStartOffset: s.chromaticAberrationStartOffset,
    vignetteIntensity: s.vignetteIntensity,
    vignetteRadius: s.vignetteRadius,
    vignetteSoftness: s.vignetteSoftness,
    vignetteColor: [s.vignetteColor[0] ?? 0, s.vignetteColor[1] ?? 0, s.vignetteColor[2] ?? 0],
    grainIntensity: s.grainIntensity,
    grainSize: s.grainSize,
  };
}

function extractLensFlareInput(
  flareData: Parameters<typeof resolveLensFlare>[0],
): KernelStandardLensFlareInput | undefined {
  const flareRes = resolveLensFlare(flareData);
  if (!flareRes.ok || flareRes.value === undefined) return undefined;
  const s = flareRes.value;
  return {
    intensity: s.intensity,
    threshold: s.threshold,
    bokehSize: s.bokehSize,
    tint: [s.tint[0] ?? 1, s.tint[1] ?? 1, s.tint[2] ?? 1],
    ghostTints: s.ghostTints,
    ghostScales: s.ghostScales,
  };
}

function extractCameraLensFields(
  lensData: Parameters<typeof resolveLensEffects>[0],
  flareData: Parameters<typeof resolveLensFlare>[0],
  barrelData: { readonly strength: number } | undefined,
  motionBlurData:
    | {
        readonly shutterAngle: number;
        readonly maxRadiusPixels: number;
        readonly sampleCount: number;
        readonly targetFps: number;
      }
    | undefined,
  cam: { readonly postProcessing?: boolean; readonly temperature: number; readonly tint: number },
): Pick<
  KernelStandardCameraInput,
  'lensEffects' | 'lensFlare' | 'barrelDistortionStrength' | 'outputEffects' | 'motionBlur'
> {
  const lensEffects = extractLensEffectsInput(lensData);
  const lensFlare = extractLensFlareInput(flareData);
  const barrel =
    barrelData !== undefined && Math.abs(barrelData.strength) > 1e-6
      ? barrelData.strength
      : undefined;
  const hasWb =
    (Number.isFinite(cam.temperature) && cam.temperature !== 6504) ||
    (Number.isFinite(cam.tint) && cam.tint !== 0);
  const motionBlur =
    cam.postProcessing !== false &&
    motionBlurData !== undefined &&
    motionBlurData.shutterAngle > 0 &&
    motionBlurData.maxRadiusPixels > 0
      ? {
          shutterAngle: motionBlurData.shutterAngle,
          maxRadiusPixels: motionBlurData.maxRadiusPixels,
          sampleCount: motionBlurData.sampleCount,
          targetFps: motionBlurData.targetFps,
          deltaSeconds: 1 / 60,
        }
      : undefined;
  return {
    ...(lensEffects === undefined ? {} : { lensEffects }),
    ...(lensFlare === undefined ? {} : { lensFlare }),
    ...(barrel === undefined ? {} : { barrelDistortionStrength: barrel }),
    ...(motionBlur === undefined ? {} : { motionBlur }),
    ...(hasWb
      ? {
          outputEffects: {
            temperature: Number.isFinite(cam.temperature) ? cam.temperature : 6504,
            tint: Number.isFinite(cam.tint) ? cam.tint : 0,
          },
        }
      : {}),
  };
}

function buildExtractedCameraFromRow(
  cam: Parameters<typeof extractCameraBloom>[0] &
    Parameters<typeof extractCameraAutoExposure>[0] & {
      readonly projection: number;
      readonly left: number;
      readonly right: number;
      readonly bottom: number;
      readonly top: number;
      readonly near: number;
      readonly far: number;
      readonly fov: number;
      readonly aspect: number;
      readonly autoAspect?: boolean | undefined;
      readonly clearColor: ArrayLike<number> | undefined;
      readonly postProcessing: boolean | undefined;
      readonly antialias: number;
      readonly exposure: number;
      readonly whitePoint?: number;
      readonly tonemap: number;
      readonly cullMask: number;
      readonly temperature: number;
      readonly tint: number;
    },
  globalTransform: Parameters<typeof resolvePoseMatrix>[0],
  transform: Parameters<typeof resolvePoseMatrix>[1],
  clippingPlanes: Parameters<typeof extractCameraClippingFields>[0],
  lensFields: ReturnType<typeof extractCameraLensFields>,
  aspect: number,
  defaultClearColor: readonly [number, number, number, number],
  hasCameraView = false,
): KernelStandardCameraInput {
  const camWorld = resolvePoseMatrix(globalTransform, transform);
  const view = kernelMat4Invert(camWorld, new Float32Array(16));
  const optics = extractCameraOptics(cam, aspect, hasCameraView);
  const viewProj = kernelMat4Multiply(optics.proj, view, new Float32Array(16));
  const cc = cam.clearColor;
  const clearColor: readonly [number, number, number, number] =
    cc !== undefined && cc.length >= 4
      ? [cc[0] ?? 0, cc[1] ?? 0, cc[2] ?? 0, cc[3] ?? 1]
      : defaultClearColor;
  const fxaa =
    cam.postProcessing !== false &&
    (cam.antialias === ANTIALIAS_FXAA || cam.antialias === ANTIALIAS_MSAA_FXAA);
  const bloom = extractCameraBloom(cam as never);
  const autoExposure = extractCameraAutoExposure(cam);
  const clipFields = extractCameraClippingFields(clippingPlanes);
  return {
    viewProj,
    view,
    ...optics,
    position: [camWorld[12] ?? 0, camWorld[13] ?? 0, camWorld[14] ?? 0],
    clearColor,
    exposure: autoExposure !== undefined ? 1.0 : cam.exposure > 0 ? cam.exposure : 1.0,
    ...(autoExposure === undefined ? {} : { autoExposure }),
    ...(typeof cam.whitePoint === 'number' && Number.isFinite(cam.whitePoint) && cam.whitePoint > 0
      ? { whitePoint: cam.whitePoint }
      : {}),
    tonemap: mapCameraTonemap(cam.tonemap),
    cullMask: cam.cullMask >>> 0 || 0xffff_ffff,
    ...(bloom === undefined ? {} : { bloom }),
    ...clipFields,
    ...lensFields,
    fxaa,
  };
}
/**
 * The camera the World names as active, when the draw names none. A selection that borrows another
 * camera's view draws that camera from the selected entity's pose. A selection that no longer
 * names a camera is ignored, which leaves the first display camera.
 */
function activeCameraSelection(
  world: World,
): { readonly camera: EntityHandle; readonly pose?: EntityHandle } | undefined {
  const active = getActiveCamera(world);
  if (active === undefined) return undefined;
  const entity = active.entity as EntityHandle;
  if (!world.hasComponent(entity, Camera)) return undefined;
  const view = active.viewEntity as EntityHandle | undefined;
  if (view === undefined || view === entity || !world.hasComponent(view, Camera))
    return { camera: entity };
  return { camera: view, pose: entity };
}

function extractCamera(
  world: World,
  width: number,
  height: number,
  defaultClearColor: readonly [number, number, number, number],
  requestedCamera?: EntityHandle | undefined,
): KernelStandardCameraInput {
  const active = requestedCamera === undefined ? activeCameraSelection(world) : undefined;
  const cameraEntity = requestedCamera ?? active?.camera;
  const pose = active?.pose;
  const poseGlobal = pose === undefined ? undefined : world.get(pose, GlobalTransform);
  const poseLocal = pose === undefined ? undefined : world.get(pose, Transform);
  const aspect = Math.max(width, 1) / Math.max(height, 1);
  let selected: KernelStandardCameraInput | undefined;
  let fallback: KernelStandardCameraInput | undefined;
  const q = world.query({
    read: [Camera],
    optional: [
      CameraView,
      Transform,
      GlobalTransform,
      ClippingPlanes,
      LensEffects,
      LensFlare,
      BarrelDistortion,
      MotionBlur,
    ],
  });
  if (q.ok) {
    q.value.forEach((row) => {
      if (selected !== undefined) return;
      const cam = row.get(Camera);
      const isMatch = cameraMatchesSelection(row.entity, cam.target, cameraEntity);
      if (!isMatch && (cameraEntity !== undefined || fallback !== undefined)) return;
      const lensFields = extractCameraLensFields(
        row.get(LensEffects),
        row.get(LensFlare),
        row.get(BarrelDistortion),
        row.get(MotionBlur),
        cam,
      );
      const built = {
        ...buildExtractedCameraFromRow(
          cam,
          isMatch && pose !== undefined
            ? poseGlobal?.ok
              ? poseGlobal.value
              : undefined
            : row.get(GlobalTransform),
          isMatch && pose !== undefined
            ? poseLocal?.ok
              ? poseLocal.value
              : undefined
            : row.get(Transform),
          row.get(ClippingPlanes),
          lensFields,
          aspect,
          defaultClearColor,
          row.get(CameraView) !== undefined,
        ),
        viewHistoryKey: `camera:${Number(row.entity)}`,
        historyVersion: cam.historyVersion ?? 0,
      };
      if (isMatch) selected = built;
      else fallback = built;
    });
  }
  const chosen = selected ?? fallback;
  if (chosen !== undefined) return chosen;
  const fallbackProj = kernelMat4Perspective(
    (60 * Math.PI) / 180,
    aspect,
    0.1,
    1000,
    new Float32Array(16),
  );
  const fallbackView = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -5, 1]);
  const fallbackViewProj = kernelMat4Multiply(fallbackProj, fallbackView, new Float32Array(16));
  return {
    viewProj: fallbackViewProj,
    view: fallbackView,
    proj: fallbackProj,
    position: [0, 0, 5],
    clearColor: defaultClearColor,
    exposure: 1.0,
    tonemap: 'aces',
  };
}

function readVec3Or(
  arr: ArrayLike<number>,
  dx: number,
  dy: number,
  dz: number,
  offset = 0,
): readonly [number, number, number] {
  return [arr[offset] ?? dx, arr[offset + 1] ?? dy, arr[offset + 2] ?? dz];
}

function buildLocalShadowFields(
  nearPlane: number,
  farPlane: number,
  shadowIntensity: number,
  finiteRange: number | undefined,
): Pick<
  KernelStandardLightInput,
  'castShadow' | 'shadowNear' | 'shadowDistance' | 'shadowIntensity'
> {
  return {
    castShadow: true,
    shadowNear: nearPlane > 0 ? nearPlane : 0.5,
    shadowDistance: finiteRange ?? (farPlane > 0 ? farPlane : 500),
    shadowIntensity: Number.isFinite(shadowIntensity) ? shadowIntensity : 1,
  };
}

function buildSourceExtentFields(
  axisX: number,
  axisY: number,
  axisZ: number,
  sourceLength: number,
  sourceRadius: number,
): Partial<Pick<KernelStandardLightInput, 'sourceHalfAxis' | 'sourceRadius'>> {
  const radius = Number.isFinite(sourceRadius) && sourceRadius > 0 ? sourceRadius : 0;
  const len = Number.isFinite(sourceLength) && sourceLength > 0 ? sourceLength : 0;
  let halfAxis: readonly [number, number, number] | undefined;
  if (len > 0) {
    const mag = Math.hypot(axisX, axisY, axisZ);
    const inv = mag > 1e-6 ? (len * 0.5) / mag : 0;
    if (inv > 0) halfAxis = [axisX * inv, axisY * inv, axisZ * inv];
  }
  return {
    ...(halfAxis === undefined ? {} : { sourceHalfAxis: halfAxis }),
    ...(radius > 0 ? { sourceRadius: radius } : {}),
  };
}

function buildPointLightInput(
  id: number,
  pl: {
    readonly color: ArrayLike<number>;
    readonly intensity: number;
    readonly range: number;
    readonly decay: number;
    readonly lightingChannels?: number | undefined;
    readonly sourceRadius?: number | undefined;
    readonly sourceLength?: number | undefined;
  },
  ps:
    | {
        readonly nearPlane: number;
        readonly farPlane: number;
        readonly shadowIntensity: number;
        readonly depthBias?: number | undefined;
        readonly normalBias?: number | undefined;
        readonly shadowBiasMode?: number | undefined;
      }
    | undefined,
  mat: Float32Array,
): KernelStandardLightInput {
  const finiteRange = Number.isFinite(pl.range) && pl.range > 0 ? pl.range : undefined;
  const lightingChannels =
    pl.lightingChannels === undefined ? 0xffff_ffff : pl.lightingChannels >>> 0;
  return {
    id,
    kind: 'point',
    position: [mat[12] ?? 0, mat[13] ?? 0, mat[14] ?? 0],
    color: readVec3Or(pl.color, 1, 1, 1),
    intensity: pl.intensity,
    range: finiteRange ?? 1e9,
    decay: Number.isFinite(pl.decay) ? pl.decay : 2,
    lightingChannels,
    ...buildSourceExtentFields(
      mat[4] ?? 0,
      mat[5] ?? 1,
      mat[6] ?? 0,
      pl.sourceLength ?? 0,
      pl.sourceRadius ?? 0,
    ),
    ...(ps === undefined
      ? {}
      : {
          ...buildLocalShadowFields(ps.nearPlane, ps.farPlane, ps.shadowIntensity, finiteRange),
          shadowBias: Number.isFinite(ps.depthBias) ? ps.depthBias : 0.08,
          shadowNormalBias: Number.isFinite(ps.normalBias) ? ps.normalBias : 0.6,
          shadowBiasMode:
            ps.shadowBiasMode === 1 ? ('constant' as const) : ('receiverPlane' as const),
        }),
  };
}

function buildSpotLightInput(
  id: number,
  sl: {
    readonly direction: ArrayLike<number>;
    readonly color: ArrayLike<number>;
    readonly intensity: number;
    readonly range: number;
    readonly decay: number;
    readonly innerConeDeg: number;
    readonly outerConeDeg: number;
    readonly castShadow: boolean;
    readonly nearPlane: number;
    readonly farPlane: number;
    readonly shadowIntensity: number;
    readonly lightingChannels?: number | undefined;
    readonly sourceRadius?: number | undefined;
    readonly sourceLength?: number | undefined;
  },
  mat: Float32Array,
): KernelStandardLightInput {
  const outerDeg = Number.isFinite(sl.outerConeDeg) ? sl.outerConeDeg : 60;
  const innerDeg = Number.isFinite(sl.innerConeDeg) ? Math.min(sl.innerConeDeg, outerDeg) : 0;
  const finiteRange = Number.isFinite(sl.range) && sl.range > 0 ? sl.range : undefined;
  const dir = readVec3Or(sl.direction, 0, -1, 0);
  const lightingChannels =
    sl.lightingChannels === undefined ? 0xffff_ffff : sl.lightingChannels >>> 0;
  return {
    id,
    kind: 'spot',
    position: [mat[12] ?? 0, mat[13] ?? 0, mat[14] ?? 0],
    direction: dir,
    color: readVec3Or(sl.color, 1, 1, 1),
    intensity: sl.intensity,
    range: finiteRange ?? 1e9,
    decay: Number.isFinite(sl.decay) ? sl.decay : 2,
    innerConeCos: Math.cos((innerDeg * Math.PI) / 180),
    outerConeCos: Math.cos((outerDeg * Math.PI) / 180),
    lightingChannels,
    ...buildSourceExtentFields(dir[0], dir[1], dir[2], sl.sourceLength ?? 0, sl.sourceRadius ?? 0),
    ...(sl.castShadow === true
      ? buildLocalShadowFields(sl.nearPlane, sl.farPlane, sl.shadowIntensity, finiteRange)
      : {}),
  };
}

function localLightSortScore(
  light: KernelStandardLightInput,
  camPos: readonly [number, number, number],
): number {
  const active = light.intensity > 0 && (light.lightingChannels ?? 0xffff_ffff) !== 0;
  const pos = light.position;
  const dx = (pos?.[0] ?? 0) - camPos[0];
  const dy = (pos?.[1] ?? 0) - camPos[1];
  const dz = (pos?.[2] ?? 0) - camPos[2];
  const dist = Math.hypot(dx, dy, dz);
  const range = light.range !== undefined && Number.isFinite(light.range) ? light.range : 1e6;
  return (active ? 0 : 1e9) + (dist - Math.min(range, 1e6));
}

function prioritizeExtractedLights(
  lights: KernelStandardLightInput[],
  camPos: readonly [number, number, number],
): readonly KernelStandardLightInput[] {
  if (lights.length <= 16) return lights;
  const directional: KernelStandardLightInput[] = [];
  const local: KernelStandardLightInput[] = [];
  for (const light of lights) {
    if (light.kind === 'directional') directional.push(light);
    else local.push(light);
  }
  local.sort((a, b) => localLightSortScore(a, camPos) - localLightSortScore(b, camPos));
  return [...directional, ...local];
}

type KernelLightModifierSources = Omit<
  KernelLightModifierCandidate,
  'lightId' | 'entity' | 'axisX' | 'axisY'
>;

function hasLightModifierSources(
  sources: KernelLightModifierSources | undefined,
): sources is KernelLightModifierSources {
  return (
    sources !== undefined &&
    ((sources.iesHandle ?? 0) > 0 ||
      (sources.textureHandle ?? 0) > 0 ||
      (sources.rectRange ?? 0) > 0)
  );
}

function extractLights(
  world: World,
  camPos: readonly [number, number, number],
): {
  readonly lights: readonly KernelStandardLightInput[];
  readonly lightFunctionCandidates: readonly LightFunctionAtlasCandidate[] | undefined;
  readonly lightModifiers: readonly KernelLightModifierCandidate[] | undefined;
} {
  const lights: KernelStandardLightInput[] = [];
  let lightFunctionCandidates: LightFunctionAtlasCandidate[] | undefined;
  let lightModifiers: KernelLightModifierCandidate[] | undefined;
  let nextId = 1;

  function appendLight(
    light: KernelStandardLightInput,
    entity: EntityHandle,
    pose?: ArrayLike<number>,
    rectAxes?: { readonly axisX: ArrayLike<number>; readonly axisY: ArrayLike<number> },
    sources?: KernelLightModifierSources,
  ): void {
    lights.push(light);
    if (!(light.intensity > 0) || light.lightingChannels === 0) return;
    const lightFunction = readDirectLightFunction(world, entity);
    const hasModifiers = hasLightModifierSources(sources);
    if (!hasModifiers && lightFunction === undefined) return;
    const axisX = rectAxes?.axisX ?? (pose === undefined ? undefined : readVec3Or(pose, 1, 0, 0));
    const axisY =
      rectAxes?.axisY ?? (pose === undefined ? undefined : readVec3Or(pose, 0, 1, 0, 4));
    if (hasModifiers) {
      lightModifiers ??= [];
      lightModifiers.push({ ...sources, lightId: light.id, entity: Number(entity), axisX, axisY });
    }
    if (lightFunction === undefined) return;
    lightFunctionCandidates ??= [];
    lightFunctionCandidates.push({
      entityKey: light.id,
      sourceEntity: Number(entity),
      kind: light.kind === 'rect' ? 'rect-area' : light.kind,
      position: light.position,
      direction: light.kind === 'rect' ? undefined : light.direction,
      axisX,
      axisY,
      cosOuter: light.outerConeCos,
      lightFunction,
    });
  }

  const dirQ = world.query({ read: [DirectionalLight] });
  if (dirQ.ok) {
    dirQ.value.forEach((row) => {
      const dl = row.get(DirectionalLight);
      appendLight(
        {
          id: nextId++,
          kind: 'directional',
          direction: [dl.direction[0] ?? 0, dl.direction[1] ?? -1, dl.direction[2] ?? 0],
          color: [dl.color[0] ?? 1, dl.color[1] ?? 1, dl.color[2] ?? 1],
          intensity: dl.intensity,
          castShadow: dl.castShadow === true,
          cascadeCount: Math.max(1, Math.min(4, Math.round(dl.cascadeCount || 1))),
          cascadeBlend: Number.isFinite(dl.cascadeBlend) ? dl.cascadeBlend : 0,
          splitLambda: Number.isFinite(dl.splitLambda) ? dl.splitLambda : undefined,
          shadowDistance: dl.shadowDistance > 0 ? dl.shadowDistance : 24,
          shadowIntensity: Number.isFinite(dl.shadowIntensity) ? dl.shadowIntensity : 1,
          shadowBias: Number.isFinite(dl.depthBias) ? dl.depthBias : undefined,
          shadowNormalBias: Number.isFinite(dl.normalBias) ? dl.normalBias : undefined,
          shadowFilter: Number.isFinite(dl.shadowFilter) ? dl.shadowFilter : undefined,
          shadowBiasMode: dl.shadowBiasMode === 1 ? 'constant' : 'receiverPlane',
          contactShadowLength:
            Number.isFinite(dl.contactShadowLength) && dl.contactShadowLength > 0
              ? dl.contactShadowLength
              : 0,
          lightingChannels:
            dl.lightingChannels === undefined ? 0xffff_ffff : dl.lightingChannels >>> 0,
        },
        row.entity,
      );
    });
  }

  const pointQ = world.query({
    read: [PointLight, Transform],
    optional: [GlobalTransform, PointLightShadow],
  });
  if (pointQ.ok) {
    pointQ.value.forEach((row) => {
      const mat = resolvePoseMatrix(row.get(GlobalTransform), row.get(Transform));
      const point = row.get(PointLight);
      appendLight(
        buildPointLightInput(nextId++, point, row.get(PointLightShadow), mat),
        row.entity,
        mat,
        undefined,
        Number(point.iesProfile) > 0
          ? { iesHandle: Number(point.iesProfile), textureHandle: undefined }
          : undefined,
      );
    });
  }

  const spotQ = world.query({ read: [SpotLight, Transform], optional: [GlobalTransform] });
  if (spotQ.ok) {
    spotQ.value.forEach((row) => {
      const mat = resolvePoseMatrix(row.get(GlobalTransform), row.get(Transform));
      const spot = row.get(SpotLight);
      const cookie = Number(spot.projector) > 0 ? Number(spot.projector) : Number(spot.cookie);
      const ies = Number(spot.iesProfile);
      appendLight(
        buildSpotLightInput(nextId++, spot, mat),
        row.entity,
        mat,
        undefined,
        ies > 0 || cookie > 0
          ? {
              iesHandle: ies > 0 ? ies : undefined,
              textureHandle: cookie > 0 ? cookie : undefined,
              rollDeg: spot.rollDeg,
            }
          : undefined,
      );
    });
  }

  const rectQ = world.query({ read: [RectAreaLight], optional: [GlobalTransform, Transform] });
  if (rectQ.ok) {
    rectQ.value.forEach((row) => {
      const rect = row.get(RectAreaLight);
      const validation = validateRectAreaLightData(rect);
      if (!validation.ok) {
        routeWorldError(world, validation.error, {
          systemName: 'KernelRenderHost.rect-area-light',
        });
        return;
      }
      const mat = resolvePoseMatrix(row.get(GlobalTransform), row.get(Transform));
      const position = readVec3Or(mat, 0, 0, 0, 12);
      const frame = buildRectAreaWorldFrame({
        center: position,
        axisX: readVec3Or(mat, 1, 0, 0),
        axisY: readVec3Or(mat, 0, 1, 0, 4),
        width: rect.width,
        height: rect.height,
      });
      appendLight(
        {
          id: nextId++,
          kind: 'rect',
          position,
          // The kernel's rectangular corners use the inverted winding of the ECS emitter.
          direction: [-(frame.axisX[0] ?? 1), -(frame.axisX[1] ?? 0), -(frame.axisX[2] ?? 0)],
          rectHalfHeight: [
            frame.axisY[0] ?? 0,
            frame.axisY[1] ?? 1,
            frame.axisY[2] ?? 0,
            frame.halfHeight,
          ],
          color: readVec3Or(rect.color, 1, 1, 1),
          intensity: rect.intensity,
          range: frame.halfWidth,
          lightingChannels: rect.lightingChannels >>> 0,
        },
        row.entity,
        undefined,
        frame,
        {
          iesHandle: Number(rect.iesProfile),
          textureHandle: Number(rect.sourceTexture),
          halfWidth: frame.halfWidth,
          halfHeight: frame.halfHeight,
          rectRange: Number.isFinite(rect.range) ? rect.range : undefined,
        },
      );
    });
  }

  return {
    lights: prioritizeExtractedLights(lights, camPos),
    lightFunctionCandidates,
    lightModifiers,
  };
}

function readNonZeroRgb(
  src: ArrayLike<number> | undefined,
): readonly [number, number, number] | undefined {
  if (src === undefined) return undefined;
  const r = src[0] ?? 0;
  const g = src[1] ?? 0;
  const b = src[2] ?? 0;
  return r > 0 || g > 0 || b > 0 ? [r, g, b] : undefined;
}

function extractSkylight(world: World): KernelStandardSkylightInput | undefined {
  let out: KernelStandardSkylightInput | undefined;
  const q = world.query({ read: [Skylight] });
  if (!q.ok) return out;
  q.value.forEach((row) => {
    if (out !== undefined) return;
    const sky = row.get(Skylight);
    const ambientIrradiance = readNonZeroRgb(sky.ambientIrradiance);
    if (Number(sky.equirect) > 0) {
      out = {
        skyColor: [0, 0, 0],
        intensity: 0,
        ...(ambientIrradiance === undefined ? {} : { ambientIrradiance }),
      };
      return;
    }
    const groundColor = readNonZeroRgb(sky.groundColor);
    out = {
      skyColor: [sky.color[0] ?? 1, sky.color[1] ?? 1, sky.color[2] ?? 1],
      ...(groundColor === undefined ? {} : { groundColor }),
      intensity: sky.intensity,
      ...(ambientIrradiance === undefined ? {} : { ambientIrradiance }),
    };
  });
  return out;
}

function extractFog(world: World): KernelStandardFogInput | undefined {
  let out: KernelStandardFogInput | undefined;
  const q = world.query({ read: [Fog] });
  if (q.ok) {
    q.value.forEach((row) => {
      if (out !== undefined) return;
      const fog = row.get(Fog);
      const mode: KernelStandardFogInput['mode'] =
        fog.mode === FogModeValue.linear
          ? 'linear'
          : fog.mode === FogModeValue.exp2
            ? 'exp2'
            : 'exp';
      out = {
        mode,
        color: [fog.color[0] ?? 0, fog.color[1] ?? 0, fog.color[2] ?? 0],
        density: fog.density,
        heightFalloff: fog.heightFalloff,
        near: fog.near,
        far: fog.far,
        maxOpacity: fog.maxOpacity,
        skyOpacity: Number.isFinite(fog.skyOpacity) ? fog.skyOpacity : 1,
        ...(Number.isFinite(fog.sunScatter) && fog.sunScatter > 0
          ? { sunScatter: fog.sunScatter }
          : {}),
      };
    });
  }
  return out;
}

function extractRenderObjects(world: World): readonly KernelStandardRenderObjectInput[] {
  const objects: KernelStandardRenderObjectInput[] = [];
  const q = world.query({
    read: [MeshFilter, MeshRenderer, Transform],
    optional: [GlobalTransform, ShadowParticipation],
  });
  if (!q.ok) return objects;
  const visibility = resolveVisibility(world);

  q.value.forEach((row) => {
    if (visibility.effective(row.entity) === 'hidden') return;
    const filter = row.get(MeshFilter);
    const renderer = row.get(MeshRenderer);
    const meshKey = Number(filter.assetHandle);
    if (meshKey === 0) return;
    const matHandles = renderer.materials;
    if (matHandles.length === 0) return;
    const shadowPart = row.get(ShadowParticipation);
    const worldMatrix = resolvePoseMatrix(row.get(GlobalTransform), row.get(Transform));
    const castShadow = shadowPart === undefined ? true : shadowPart.cast !== false;
    const receiveShadow = shadowPart === undefined ? true : shadowPart.receive !== false;
    const layerMask = renderer.renderLayers >>> 0 || 1;
    for (let subIdx = 0; subIdx < matHandles.length; subIdx++) {
      const matKey = Number(matHandles[subIdx]);
      if (matKey === 0) continue;
      objects.push({
        entityId: ((Number(row.entity) & 0x00ff_ffff) << 4) | (subIdx & 0xf),
        meshKey,
        submeshIndex: subIdx,
        materialKey: matKey,
        worldMatrix,
        visible: true,
        castShadow,
        receiveShadow,
        frustumCulled: renderer.frustumCulled !== false,
        layerMask,
      });
    }
  });
  return objects;
}

export type ExtractedKernelWorldView = Omit<KernelStandardFrameInput, 'objects'> & {
  readonly lightFunctionCandidates?: readonly LightFunctionAtlasCandidate[];
  readonly lightModifiers?: readonly KernelLightModifierCandidate[];
};

/**
 * Extracts only the O(1) camera/environment/fog and O(lights) light list from an ECS `World`,
 * without scanning renderable scene entities (used alongside incremental `EcsSceneSource`).
 */
export function extractWorldViewToKernel(
  world: World,
  options: ExtractWorldToKernelOptions,
): ExtractedKernelWorldView {
  const width = Math.max(1, options.width | 0);
  const height = Math.max(1, options.height | 0);
  const baseCamera = extractCamera(
    world,
    width,
    height,
    options.defaultClearColor ?? [0.05, 0.06, 0.08, 1],
    options.cameraEntity,
  );
  const camera =
    options.contactShadows === undefined
      ? baseCamera
      : { ...baseCamera, contactShadows: options.contactShadows };
  const { lights, lightFunctionCandidates, lightModifiers } = extractLights(world, camera.position);
  const rawSkylight = extractSkylight(world);
  const skylight: KernelStandardSkylightInput = rawSkylight ?? {
    skyColor: [0, 0, 0],
    groundColor: [0, 0, 0],
    intensity: 0,
  };
  const fog = extractFog(world);
  return {
    width,
    height,
    camera,
    ...(skylight === undefined ? {} : { skylight }),
    ...(fog === undefined ? {} : { fog }),
    ...(options.skybox === undefined ? {} : { skybox: options.skybox }),
    lights,
    ...(lightFunctionCandidates === undefined ? {} : { lightFunctionCandidates }),
    ...(lightModifiers === undefined ? {} : { lightModifiers }),
    ...(options.readbackTicketId === undefined
      ? {}
      : { readbackTicketId: options.readbackTicketId }),
    ...(options.userData === undefined ? {} : { userData: options.userData }),
  };
}

/**
 * Extracts a complete, immutable `KernelStandardFrameInput` from an ECS `World` using canonical
 * `@forgeax/engine-render` and `@forgeax/engine-scene` components.
 */
export function extractWorldToKernelFrame(
  world: World,
  options: ExtractWorldToKernelOptions,
): KernelStandardFrameInput {
  return {
    ...extractWorldViewToKernel(world, options),
    objects: extractRenderObjects(world),
  };
}
