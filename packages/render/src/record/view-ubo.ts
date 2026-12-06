// @forgeax/engine-runtime - RenderSystem record stage: view-ubo.
// feat-20260704 M3/w18: the View UBO + CSM/spot-shadow matrix pack assembly
// extracted verbatim from `recordFrame` (frame.ts). Builds the 292-float View
// UBO payload (worldViewProj, directional light, camera pos, per-cascade
// lightViewProj matrices, split planes, shadow bias, folded spot lightViewProj
// lanes) and flushes it in one queue.writeBuffer round-trip. Kept as a
// standalone function so recordFrame stays an orchestration skeleton (D-2).

import { type Mat4, mat4 } from '@forgeax/engine-math';
import type { Buffer, RhiQueue } from '@forgeax/engine-rhi';
import { normalizeClippingPlanes } from '@forgeax/engine-types';
import { jitterCameraProjection } from '../camera-projection';
import { isTemporalAntialias } from '../components/camera';
import { DirectionalLight } from '../components/directional-light';
import {
  DirectionalShadowFilterValue,
  type DirectionalShadowQuality,
} from '../components/directional-shadow-filter';
import { LIGHTING_CHANNELS_DEFAULT } from '../components/lighting-channels';
import { LineCapValue, LineWidthUnitsValue } from '../components/lines';
import { PointShapeValue } from '../components/points';
import { sunSourceRadiusOf } from '../components/sun-source-radius';
import { groundSolarTransmittance } from '../environment/ground-solar';
import { writeAtmosphereUniform } from '../environment/uniform';
import { type AtmosphereParameters, type FogFrame, fogIsActive } from '../extract/environment';
import { type DirectOutputViewControl, packDirectOutputFlags } from '../pipeline/direct-output';
import type { StandardProfile } from '../pipeline/standard-profile';
import type { PointsLinesStyle } from '../points-lines/snapshot';
import type { CameraSnapshot } from '../render-contract';
import type { DirectionalLightSnapshot, SpotLightSnapshot } from '../render-system-extract';
import { CapturedSceneTransform, type ScenePose } from '../scene/captured-transform';
import { SHADOW_ATLAS_DEFAULT_LAYERS } from '../shadow-atlas';
import type { TemporalView as LegacyTemporalView } from '../temporal/temporal-view';
import type { TemporalView } from '../temporal/view';
import type { ViewLights } from '../world/render-lights';
import { computeProjectionMatrix, computeViewMatrix, unwrapRhi } from './helpers';

export const VIEW_UNIFORM_BYTES = 1408;
/** Four Point/Spot lanes each for depth, filtering, viewport and frozen origins. */
export const SHADOW_PARAMS_BYTES = 16 * 16;
export const POINTS_LINES_VIEW_BYTES = 176;
export const POINTS_LINES_VIEW_SLOT_STRIDE = 256;
/** Dynamic View slot: VIEW_UNIFORM_BYTES rounded up to the 256-byte offset alignment. */
export const VIEW_UNIFORM_SLOT_STRIDE = 1536;
export const POINT_SHADOW_VIEW_SLOT_COUNT = 24;
export const CUBE_CAPTURE_VIEW_SLOT_BASE = 1 + POINT_SHADOW_VIEW_SLOT_COUNT;
export const REFLECTION_PROBE_VIEW_SLOT_BASE = CUBE_CAPTURE_VIEW_SLOT_BASE + 6 + 1;
export const REFLECTION_PROBE_VIEW_SLOT_COUNT = 16;
/**
 * How a blended writer's color reaches the target, which decides how fog at
 * its own depth composes with it (UE `FogStruct` per blend mode).
 */
export type TranslucentFogComposition = 'straight' | 'premultiplied' | 'additive';
const TRANSLUCENT_FOG_COMPOSITIONS: readonly TranslucentFogComposition[] = [
  'straight',
  'premultiplied',
  'additive',
];
const ATMOSPHERE_FAST_AP_FLAG = 1 << 4;
/**
 * Display View copies whose `fogHeightOpacity.z` names one composition
 * (1 + its index). Blended draws bind the copy matching their blend state, so
 * shared material programs fog only translucent writers without a per-blend
 * shader variant; slot 0 stays unfogged for opaque draws, which the opaque fog
 * pass covers.
 */
export const TRANSLUCENT_VIEW_SLOT_BASE =
  REFLECTION_PROBE_VIEW_SLOT_BASE + REFLECTION_PROBE_VIEW_SLOT_COUNT;
/** Display camera with an identity medium for a material that opts out of inline fog. */
export const UNFOGGED_VIEW_UNIFORM_OFFSET =
  VIEW_UNIFORM_SLOT_STRIDE * (TRANSLUCENT_VIEW_SLOT_BASE + TRANSLUCENT_FOG_COMPOSITIONS.length);
export const PLANAR_REFLECTION_UNIFORM_OFFSET =
  UNFOGGED_VIEW_UNIFORM_OFFSET + VIEW_UNIFORM_SLOT_STRIDE;
/** Mirrored projection, plane, capture state, and receiver fade coefficients. */
export const PLANAR_REFLECTION_UNIFORM_SIZE = 112;
/** A never-written, therefore disabled, projection inside the same slot. */
export const PLANAR_REFLECTION_DISABLED_UNIFORM_OFFSET = PLANAR_REFLECTION_UNIFORM_OFFSET + 256;
export const POST_PROCESS_VIEW_UNIFORM_OFFSET =
  PLANAR_REFLECTION_UNIFORM_OFFSET + VIEW_UNIFORM_SLOT_STRIDE;
export const VIEW_UNIFORM_BUFFER_SIZE = POST_PROCESS_VIEW_UNIFORM_OFFSET + VIEW_UNIFORM_SLOT_STRIDE;

export function translucentViewOffset(composition: TranslucentFogComposition): number {
  return (
    VIEW_UNIFORM_SLOT_STRIDE *
    (TRANSLUCENT_VIEW_SLOT_BASE + TRANSLUCENT_FOG_COMPOSITIONS.indexOf(composition))
  );
}

/** One View-slot policy for ordinary geometry and prepared material features. */
export function materialFogViewOffset(
  base: number,
  /** The base slot fogs opaque surfaces inline, so opting out needs the identity copy. */
  inlineFog: boolean,
  fog: boolean | undefined,
  composition: TranslucentFogComposition | undefined,
): number {
  if (fog === false) return inlineFog && base === 0 ? UNFOGGED_VIEW_UNIFORM_OFFSET : base;
  return composition === undefined ? base : translucentViewOffset(composition);
}

/** Classify a color blend; blends fog cannot compose with (multiply, min/max) return undefined. */
export function translucentFogComposition(
  blend: GPUBlendState | undefined,
): TranslucentFogComposition | undefined {
  const color = blend?.color;
  if (color === undefined || (color.operation ?? 'add') !== 'add') return undefined;
  const src = color.srcFactor ?? 'one';
  const dst = color.dstFactor ?? 'zero';
  if (dst === 'one' && (src === 'one' || src === 'src-alpha')) return 'additive';
  if (dst !== 'one-minus-src-alpha') return undefined;
  if (src === 'src-alpha') return 'straight';
  return src === 'one' ? 'premultiplied' : undefined;
}

export function pointShadowViewOffset(layer: number, face: number): number {
  return VIEW_UNIFORM_SLOT_STRIDE * (1 + layer * 6 + face);
}

/** Project the accepted Directional quality union into the frozen View ABI. */
function writeDirectionalShadowFilterLanes(
  payload: Float32Array,
  quality: DirectionalShadowQuality | undefined,
): void {
  switch (quality?.kind) {
    case undefined:
      break;
    case 'pcf-soft':
      payload[128] = DirectionalShadowFilterValue.pcfSoft;
      break;
    case 'pcf-vogel':
      payload[128] = DirectionalShadowFilterValue.pcfVogel;
      break;
    case 'pcss':
      payload[128] =
        quality.preset === 'medium'
          ? DirectionalShadowFilterValue.pcssMedium
          : DirectionalShadowFilterValue.pcssHigh;
      payload[129] = quality.angularRadiusRadians;
      payload[130] = quality.maxPenumbraTexels;
      break;
    case 'pcf':
      payload[128] = DirectionalShadowFilterValue[`pcf${quality.kernel}`];
      break;
  }
}

export function writePointsLinesViewUbo(
  queue: RhiQueue,
  buffer: Buffer,
  camera: CameraSnapshot,
  width: number,
  height: number,
  model?: ArrayLike<number> | ScenePose,
  style?: PointsLinesStyle,
  byteOffset = 0,
): void {
  const scratch = pointsLinesScratch ?? createPointsLinesScratch();
  pointsLinesScratch = undefined;
  try {
    writePointsLinesPayload(
      queue,
      buffer,
      camera,
      width,
      height,
      model,
      style,
      byteOffset,
      scratch,
    );
  } finally {
    pointsLinesScratch ??= scratch;
  }
}

function createPointsLinesScratch() {
  const storage = new Float32Array(48 + POINTS_LINES_VIEW_BYTES / 4);
  return {
    projection: mat4.view(storage, 0),
    view: mat4.view(storage, 1),
    worldViewProj: mat4.view(storage, 2),
    payload: storage.subarray(48),
  };
}
let pointsLinesScratch: ReturnType<typeof createPointsLinesScratch> | undefined;

/** No staging window escapes the synchronous RHI queue write. */
function writePointsLinesPayload(
  queue: RhiQueue,
  buffer: Buffer,
  camera: CameraSnapshot,
  width: number,
  height: number,
  model: ArrayLike<number> | ScenePose | undefined,
  style: PointsLinesStyle | undefined,
  byteOffset: number,
  scratch: ReturnType<typeof createPointsLinesScratch>,
): void {
  const projection = computeProjectionMatrix(camera, scratch.projection);
  const view = computeViewMatrix(camera, scratch.view);
  const worldViewProj = scratch.worldViewProj;
  mat4.multiply(worldViewProj, projection, view);
  const payload = scratch.payload;
  payload.fill(0);
  payload.set(worldViewProj);
  if (model === undefined) {
    payload[16] = 1;
    payload[21] = 1;
    payload[26] = 1;
    payload[31] = 1;
  } else {
    CapturedSceneTransform.writeStorage(payload, 16, model);
  }
  payload[32] = width;
  payload[33] = height;
  // World sizes and widths scale by the projection's vertical focal factor;
  // the shader divides by each vertex's clip w (1 for orthographic cameras).
  const worldScale = Math.abs(projection[5] ?? 0) * height * 0.5;
  if (style?.kind === 'points') {
    payload[36] = style.size;
    payload[38] = PointShapeValue[style.shape];
    payload[39] = style.sizeUnits === 'world' ? worldScale : 0;
    payload[34] = style.minPixelSize ?? 0;
  } else if (style?.kind === 'lines') {
    payload[36] = style.width;
    payload[37] = 1;
    payload[39] = style.widthUnits === LineWidthUnitsValue.world ? worldScale : 0;
    payload[40] = style.dashSize ?? 1;
    payload[41] = style.gapSize ?? 0;
    payload[42] = style.dashOffset ?? 0;
    payload[43] = style.cap === LineCapValue.round ? 1 : 0;
  } else {
    payload[36] = 1;
  }
  unwrapRhi(queue.writeBuffer(buffer, byteOffset, payload));
}

/** Cloud shadow plane the View tail carries at floats [240..255]. */
interface ViewCloudShadowProjection {
  readonly beerMap?: boolean;
  readonly ue5ReferenceFarDepthMeters?: number;
  readonly surfaceStrength?: number;
  readonly atmosphereStrength?: number;
  readonly origin: readonly [number, number, number];
  readonly right: readonly [number, number, number];
  readonly up: readonly [number, number, number];
  readonly range: number;
  readonly lowSun: boolean;
  readonly baseHeight?: number;
  readonly thickness?: number;
}

/** One slab for the largest adjacent View family. Padding belongs to its reserved slots. */
class ViewUniformFamily {
  private readonly storage = new Float32Array(
    (5 * VIEW_UNIFORM_SLOT_STRIDE + VIEW_UNIFORM_BYTES) / 4,
  );
  readonly faces = this.storage;
  readonly fog = this.storage.subarray(0, (2 * VIEW_UNIFORM_SLOT_STRIDE + VIEW_UNIFORM_BYTES) / 4);
  readonly fogWithDisabled = this.storage.subarray(
    0,
    (3 * VIEW_UNIFORM_SLOT_STRIDE + VIEW_UNIFORM_BYTES) / 4,
  );

  writeSlot(slot: number, view: Float32Array): number {
    const offset = slot * (VIEW_UNIFORM_SLOT_STRIDE / 4);
    this.storage.set(view, offset);
    return offset;
  }
}

/** Synchronous queue writes consume staging bytes before returning. */
function createViewUboScratch() {
  const VIEW_PAYLOAD_FLOATS = VIEW_UNIFORM_BYTES / 4;
  const payload = new Float32Array(VIEW_PAYLOAD_FLOATS);
  const auxiliary = new Float32Array(VIEW_PAYLOAD_FLOATS);
  return {
    payload,
    mainViewProjection: mat4.view(payload),
    mainInverseViewProjection: mat4.view(payload.subarray(44, 60)),
    unjitteredViewProjection: mat4.view(payload.subarray(196, 212)),
    words: new Uint32Array(payload.buffer),
    projection: mat4.create(),
    view: mat4.create(),
    auxiliary,
    auxiliaryInverseViewProjection: mat4.view(auxiliary.subarray(44, 60)),
    family: new ViewUniformFamily(),
  };
}
let viewUboScratch: ReturnType<typeof createViewUboScratch> | undefined;
let writingViewUbo = false;

/** A queued frame supplies its already-staged unjittered matrix. Raw captures
 * derive it from their own camera. Both routes write into the fixed View ABI. */
function writeViewProjectionLanes(
  scratch: ReturnType<typeof createViewUboScratch>,
  camera: CameraSnapshot,
  jitter: readonly [number, number] | undefined,
  preparedViewProjection: Mat4 | undefined,
): void {
  const { mainViewProjection, mainInverseViewProjection, unjitteredViewProjection } = scratch;
  if (preparedViewProjection === undefined || jitter !== undefined) {
    computeProjectionMatrix(camera, scratch.projection);
    computeViewMatrix(camera, scratch.view);
  }
  if (preparedViewProjection === undefined) {
    mat4.multiply(unjitteredViewProjection, scratch.projection, scratch.view);
  } else {
    unjitteredViewProjection.set(preparedViewProjection);
  }
  if (jitter === undefined) {
    mainViewProjection.set(unjitteredViewProjection);
  } else {
    jitterCameraProjection(scratch.projection, scratch.projection, jitter);
    mat4.multiply(mainViewProjection, scratch.projection, scratch.view);
  }
  mat4.invert(mainInverseViewProjection, mainViewProjection);
}

function writeViewAtmosphere(
  viewPayload: Float32Array,
  atmosphere: AtmosphereParameters | undefined,
  atmosphereProfile: StandardProfile['atmosphere'],
  near: number,
  sceneCapture: boolean,
  light: DirectionalLightSnapshot | undefined,
  ue5Atmosphere: boolean,
): void {
  if (atmosphere !== undefined) {
    writeAtmosphereUniform(
      viewPayload,
      292,
      atmosphere,
      sceneCapture ? 64 : 0,
      ue5Atmosphere ? near : undefined,
    );
    if (
      !ue5Atmosphere &&
      atmosphereProfile?.aerialPerspectiveQuality === 'fast' &&
      !sceneCapture &&
      !atmosphere.backgroundOnly
    ) {
      const start =
        atmosphereProfile.aerialPerspectiveStartM ?? (atmosphere.aerialPerspectiveStart || 100);
      viewPayload[314] = Math.max(start, near) * 0.001;
      viewPayload[316] = -Math.max(
        1,
        Math.min(
          atmosphereProfile.sampleCountMaxPerSlice ?? 2,
          2 * (atmosphereProfile.traceSampleCountScale ?? 1),
        ),
      );
      viewPayload[318] = (atmosphereProfile.aerialPerspectiveRangeM ?? 96_000) * 0.001;
      viewPayload[319] =
        (viewPayload[319] ?? 0) +
        ATMOSPHERE_FAST_AP_FLAG +
        (atmosphereProfile.skyAtmosphereAffectsHeightFog === false ? 8 : 0);
    }
    // atmosphereControl.w uses bits 0..4 for AP, captured sun, UE5, fog influence, and fast AP.
    if (light !== undefined) {
      viewPayload[319] = (viewPayload[319] ?? 0) + 2;
      const ground = groundSolarTransmittance(atmosphere, light.direction, true);
      viewPayload.set(ground, 344);
      viewPayload[347] =
        !atmosphere.backgroundOnly && light.perPixelAtmosphereTransmittance === false ? 1 : 2;
    }
  }
}

/**
 * feat-20260704 M3/w18: assemble + upload the per-frame View UBO payload.
 *
 * feat-20260518 M3 / w14 (AC-07 / AC-09): builds the full view UBO payload.
 * Single queue.writeBuffer covers the whole payload (one round-trip per frame,
 * charter P5 consistent abstraction). Outgoing-direction convention
 * (DirectionalLight @semantics outgoing): the host uploads light.direction
 * verbatim; the shader negates it internally via
 * `let l = normalize(-view.lightDir)` to get the L vector for BRDF (single
 * SSOT, no double-negation).
 *
 * feat-20260520-directional-light-shadow-mapping M1b / w7 + feat-20260613-csm
 * M4 / w16+w25: View includes the original 292-float camera and fog prefix.
 * Layout matches common.wgsl View
 * struct byte-for-byte:
 *   [ 0..15] worldViewProj, [16..18] lightDir, [20..22] lightColor,
 *   [24..26] cameraPos, [28..43] lightViewProj0 (was lightSpaceMatrix),
 *   [44..59] inverseViewProj, [60..75] lightViewProj1,
 *   [76..91] lightViewProj2, [92..107] lightViewProj3,
 *   [108..123] splitPlanes (vec4 lanes: split/world texel/depth span/reserved),
 *   [124] cascadeCount, [125] cascadeBlend,
 *   [126] depthBias, [127] normalBias,
 *   [128..131] directionalShadowFilter (profile/radius/max penumbra/contact length),
 *   [132..195] spotLightViewProj array<mat4x4<f32>, 4> (feat-20260625 w25:
 *   folded from standalone binding 9 to fix WebGL2 fragment uniform-buffer
 *   overflow; lane N = spot with shadowAtlasTile === N, 16 f32 / lane,
 *   16 B-aligned at byte 528 = float 132).
 *   [228..231] temporalProjection (near, far, orthographic, cloud solar
 *   transmittance), [232..235] temporalPreviousCameraPos, [236..239]
 *   ssrParams (maxDistance, thickness, maxRoughness, enabled).
 *   [240..255] cloud shadow projection ([251] sunSourceRadius), [256..279] clippingPlanes,
 *   [280..283] clippingControl, [284..287] fogColorDensity,
 *   [288..291] fogHeightOpacity (heightFalloff, maxOpacity, translucent-fog slot, frame time),
 *   [292..315] atmosphere medium, [316..319] atmosphereControl,
 *   [320..323] fogSky (skyOpacity, vertex route, camera height density, Deferred channel proof),
 *   [324..327] SSR work budgets, [328..343] subsurface profiles,
 *   [344..347] CPU ground solar RGB and surface lighting mode,
 *   [348..351] surfaceMipBias (automatic surface texture mip bias, hashed-alpha
 *   frame rotation and temporal flag, display view only; planar-capture fog origin flag).
 *
 * @internal
 */
export function indirectSpecularMode(
  profile: StandardProfile | undefined,
  screenReflections: boolean,
): 0 | 1 | 3 {
  if (profile?.ibl !== false) return 0;
  const gi = profile.diffuseGi;
  return screenReflections || (gi?.gather !== 'baked' && gi?.reflections !== undefined) ? 1 : 3;
}

/** Copies the display view's last uploaded jittered `inverseViewProj` and `-lightDir` (to-light). */
export function copyLastDisplayViewShadowBasis(
  invViewProjOut: Float32Array,
  toLightOut: [number, number, number],
): boolean {
  const payload = viewUboScratch?.payload;
  if (payload === undefined) return false;
  invViewProjOut.set(payload.subarray(44, 60), 0);
  const lx = -(payload[16] ?? 0);
  const ly = -(payload[17] ?? -1);
  const lz = -(payload[18] ?? 0);
  const len = Math.hypot(lx, ly, lz);
  if (!(len > 1e-6)) return false;
  toLightOut[0] = lx / len;
  toLightOut[1] = ly / len;
  toLightOut[2] = lz / len;
  return true;
}

export function writeViewUbo(
  queue: RhiQueue,
  viewUniformBuffer: Buffer,
  camera: CameraSnapshot,
  light: DirectionalLightSnapshot,
  lights: ViewLights,
  spotShadowSnapshots: readonly SpotLightSnapshot[],
  temporalOrOffset?: TemporalView | LegacyTemporalView | number,
  projectorSpotIndex?: number,
  cloudShadowProjection?: ViewCloudShadowProjection,
  fog?: ViewFog,
  atmosphere?: AtmosphereParameters,
  sceneCapture = false,
  /** Render sample elapsed seconds; the existing fogHeightOpacity.w lane. */
  frameTimeSeconds?: number,
  viewport?: {
    readonly width: number;
    readonly height: number;
    readonly outputWidth?: number;
    readonly outputHeight?: number;
  },
  ssrQuality?: import('../quality').RenderQualityBudgets['ssr'],
  deferredChannelProjection = 0,
  subsurfaceProfiles?: readonly number[],
  indirectSpecular: 0 | 1 | 3 = 0,
  atmosphereProfile?: StandardProfile['atmosphere'],
  forwardProjectedSun = false,
  inlineSsr = false,
  ssrPreviousColorValid = false,
  ue5Atmosphere = false,
  preparedViewProjection?: Mat4,
  directOutput?: DirectOutputViewControl,
): void {
  // Borrow ordinary staging once; raw getter/queue callback reentry owns an
  // independent invocation and cannot overwrite the caller's pending upload.
  const previousWriting = writingViewUbo;
  let scratch = viewUboScratch;
  if (previousWriting || scratch === undefined) {
    scratch = createViewUboScratch();
    if (!previousWriting) viewUboScratch = scratch;
  }
  writingViewUbo = true;
  try {
    const byteOffset = typeof temporalOrOffset === 'number' ? temporalOrOffset : 0;
    const resolvedTemporal = typeof temporalOrOffset === 'number' ? undefined : temporalOrOffset;
    const viewPayload = scratch.payload;
    viewPayload.fill(0);
    // A scene capture has no temporal filter to integrate stochastic samples.
    const temporalFilter = isTemporalAntialias(camera.antialias) && !sceneCapture;
    const ssrPhase = temporalFilter ? ((resolvedTemporal?.temporalFrameIndex ?? 0) % 1024) + 1 : 0;
    writeSsrQualityLanes(
      viewPayload,
      ssrQuality,
      ssrPhase,
      inlineSsr,
      camera.screenSpaceReflection,
      ssrPreviousColorValid,
    );
    // Packed 20-bit integer, exactly representable in a regular f32 lane.
    // The low 20 bits belong to Deferred channel projection. Keep the combined word exact in f32.
    viewPayload[323] = deferredChannelProjection | (indirectSpecular << 20);
    if (subsurfaceProfiles !== undefined) scratch.words.set(subsurfaceProfiles, 328);
    const jitter = resolvedTemporal?.currentJitterUv;
    writeViewProjectionLanes(scratch, camera, jitter, preparedViewProjection);
    writeTemporalLanes(viewPayload, camera, resolvedTemporal);
    writeSurfaceSampleLanes(viewPayload, resolvedTemporal, temporalFilter);
    // A planar capture fogs from the mirror, its oblique near plane (fog.wgsl).
    if (camera.planarReflection !== undefined) viewPayload[351] = 1;
    viewPayload[231] = Number(forwardProjectedSun);

    if (camera.clipping !== undefined) writeClippingLanes(viewPayload, camera.clipping);
    writeFogAndClockLanes(viewPayload, fog, frameTimeSeconds);
    writeViewAtmosphere(
      viewPayload,
      atmosphere,
      atmosphereProfile,
      camera.near,
      sceneCapture,
      lights.directional === undefined ? undefined : light,
      ue5Atmosphere,
    );
    writeCameraAndSunLanes(viewPayload, camera, light, viewport, scratch.words);
    writeCascadeProjectionLanes(viewPayload, lights);
    writeDirectOutputLanes(viewPayload, directOutput, sceneCapture, byteOffset);
    if (cloudShadowProjection !== undefined)
      writeCloudShadowLanes(viewPayload, cloudShadowProjection);
    writeDirectionalShadowLanes(viewPayload, lights, light);
    viewPayload[251] = sunSourceRadiusOf(light.sourceAngle ?? 0);
    writeSpotProjectionLanes(viewPayload, spotShadowSnapshots, projectorSpotIndex);

    // Raw scene targets have no screen-space opaque Fog pass. Their surface
    // writers evaluate the same medium inline, including analytic Fog alone.
    if (sceneCapture) {
      viewPayload[290] = 1;
      viewPayload[317] = 0;
    }
    writeForwardHeightFogLanes(viewPayload, camera, fog, atmosphere, sceneCapture, byteOffset);
    unwrapRhi(queue.writeBuffer(viewUniformBuffer, byteOffset, viewPayload));

    // Auxiliary captures must not overwrite the display shadow view slots.
    if (byteOffset !== 0) return;
    uploadFogViews(queue, viewUniformBuffer, viewPayload, scratch.family, sceneCapture);
    uploadPointShadowFaceViews(queue, viewUniformBuffer, viewPayload, lights, scratch.family);
    if (resolvedTemporal !== undefined)
      uploadPostProcessView(queue, viewUniformBuffer, scratch, viewport, jitter !== undefined);
  } finally {
    writingViewUbo = previousWriting;
  }
}

/** Exact after-tonemap coverage uses the output viewport and unjittered projection. */
function uploadPostProcessView(
  queue: RhiQueue,
  buffer: Buffer,
  scratch: ReturnType<typeof createViewUboScratch>,
  viewport: { readonly outputWidth?: number; readonly outputHeight?: number } | undefined,
  jittered: boolean,
): void {
  const { payload, auxiliary, unjitteredViewProjection, auxiliaryInverseViewProjection } = scratch;
  auxiliary.set(payload);
  if (jittered) {
    auxiliary.set(unjitteredViewProjection, 0);
    mat4.invert(auxiliaryInverseViewProjection, unjitteredViewProjection);
  }
  if (viewport?.outputWidth !== undefined) auxiliary[23] = viewport.outputWidth;
  if (viewport?.outputHeight !== undefined) auxiliary[27] = viewport.outputHeight;
  unwrapRhi(queue.writeBuffer(buffer, POST_PROCESS_VIEW_UNIFORM_OFFSET, auxiliary));
}

function writeDirectOutputLanes(
  viewPayload: Float32Array,
  directOutput: DirectOutputViewControl | undefined,
  sceneCapture: boolean,
  byteOffset: number,
): void {
  if (directOutput === undefined || sceneCapture || byteOffset !== 0) return;
  viewPayload[236] = directOutput.exposure;
  viewPayload[237] = directOutput.whitePoint;
  viewPayload[238] = 0;
  viewPayload[239] = -packDirectOutputFlags(directOutput);
}

function writeForwardHeightFogLanes(
  viewPayload: Float32Array,
  camera: CameraSnapshot,
  fog: ViewFog | undefined,
  atmosphere: AtmosphereParameters | undefined,
  sceneCapture: boolean,
  byteOffset: number,
): void {
  // Only an admitted ordinary display route can replace screen height fog.
  // Captures and full atmosphere retain their independent transport owners.
  if (
    byteOffset === 0 &&
    !sceneCapture &&
    (atmosphere === undefined || atmosphere.backgroundOnly) &&
    fog?.vertexHeight === true &&
    fogIsActive(fog)
  ) {
    viewPayload[321] = 1;
    // Perspective height density is constant for this camera. Saturation is
    // already optically opaque at the kernel's minimum nonzero ray length.
    const height = Math.max(-60, Math.min(60, -fog.heightFalloff * (camera.position[1] ?? 0)));
    viewPayload[322] = Math.min(1e35, fog.density * Math.exp(height));
  }
}

/** Shared SSR ray budget and accepted temporal phase at [324..327], plus camera SSR at [236..239]. */
export function writeSsrQualityLanes(
  viewPayload: Float32Array,
  quality?: import('../quality').RenderQualityBudgets['ssr'],
  phase = 0,
  inlineSsr = false,
  ssr?: CameraSnapshot['screenSpaceReflection'],
  previousColorValid = false,
): void {
  const tier = quality?.quality ?? 'high';
  const multiRay = !inlineSsr && phase > 0 && tier === 'high';
  const steps = tier === 'low' || multiRay ? 8 : 16;
  const authorScale = ssr?.resolutionScale;
  const ssrScale =
    authorScale !== undefined && Number.isFinite(authorScale) && authorScale > 0 && authorScale < 1
      ? Math.min(quality?.resolutionScale ?? 1, authorScale)
      : (quality?.resolutionScale ?? 1);
  viewPayload[324] = ssrScale;
  viewPayload[325] = steps;
  viewPayload[326] = multiRay ? 4 : 1;
  viewPayload[327] = phase;
  if (ssr !== undefined) {
    viewPayload[236] = ssr.maxDistance;
    viewPayload[237] = ssr.thickness;
    viewPayload[238] = ssr.maxRoughness;
    viewPayload[239] = inlineSsr ? (previousColorValid ? 3 : 2) : previousColorValid ? 4 : 1;
  }
}

/** clippingPlanes at [256..279] and clippingControl at [280..283]. */
function writeClippingLanes(
  viewPayload: Float32Array,
  clipping: NonNullable<CameraSnapshot['clipping']>,
): void {
  const planes = normalizeClippingPlanes(clipping.planes);
  for (const [index, plane] of planes.entries()) viewPayload.set(plane, 256 + index * 4);
  viewPayload.set(
    [
      planes.length,
      clipping.intersection === true ? 1 : 0,
      clipping.clipShadows === true ? 1 : 0,
      clipping.caps === true ? 1 : 0,
    ],
    280,
  );
}

/** Fog facts the View lanes carry. */
type ViewFog = Pick<
  FogFrame,
  | 'color'
  | 'density'
  | 'heightFalloff'
  | 'maxOpacity'
  | 'mode'
  | 'near'
  | 'far'
  | 'skyOpacity'
  | 'sunScatter'
> & {
  /** Derived Standard Forward admission, never an authored Fog component field. */
  readonly vertexHeight?: boolean;
};

/**
 * fogColorDensity at [284..287], fogHeightOpacity at [288..290], frame time at [291],
 * fogSky at [320] (skyOpacity; read only by the Atmosphere compose pass on
 * background pixels).
 * The law is signed into the existing lanes (fog.wgsl decodes it):
 *   exp:    (rgb, density),  (heightFalloff, maxOpacity)
 *   exp2:   (rgb, -density), (0, maxOpacity)
 *   linear: (rgb, far),      (near, -maxOpacity)
 */
function writeFogAndClockLanes(
  viewPayload: Float32Array,
  fog: ViewFog | undefined,
  frameTimeSeconds: number | undefined,
): void {
  // Analytic fog is one per-view fact: the opaque fog pass and every
  // translucent writer evaluate the same lanes at their own depth.
  if (fog !== undefined && fogIsActive(fog)) {
    const linear = fog.mode === 'linear';
    const law = linear ? fog.far : fog.mode === 'exp2' ? -fog.density : fog.density;
    viewPayload[284] = fog.color[0];
    viewPayload[285] = fog.color[1];
    viewPayload[286] = fog.color[2];
    viewPayload[287] = law;
    viewPayload[288] = linear ? fog.near : fog.heightFalloff;
    viewPayload[289] = linear ? -fog.maxOpacity : fog.maxOpacity;
    viewPayload[320] = fog.skyOpacity;
    viewPayload[321] = fog.sunScatter ?? 0;
  }
  // The clock is available even when fog is disabled; no per-material publication.
  const frameTime = Math.fround(frameTimeSeconds ?? 0);
  viewPayload[291] = Number.isFinite(frameTime) ? frameTime : 0;
}

/** Sun direction/channels/color [16..22], camera and viewport [23..27]. */
function writeCameraAndSunLanes(
  viewPayload: Float32Array,
  camera: CameraSnapshot,
  light: DirectionalLightSnapshot,
  viewport: { readonly width: number; readonly height: number } | undefined,
  words: Uint32Array,
): void {
  viewPayload[16] = light.direction[0] ?? 0;
  viewPayload[17] = light.direction[1] ?? -1;
  viewPayload[18] = light.direction[2] ?? 0;
  words[19] = light.lightingChannels ?? LIGHTING_CHANNELS_DEFAULT;
  viewPayload[20] = light.color[0] ?? 0;
  viewPayload[21] = light.color[1] ?? 0;
  viewPayload[22] = light.color[2] ?? 0;
  viewPayload[23] = viewport?.width ?? 1;
  viewPayload[24] = camera.position[0] ?? 0;
  viewPayload[25] = camera.position[1] ?? 0;
  viewPayload[26] = camera.position[2] ?? 0;
  viewPayload[27] = viewport?.height ?? 1;
}

/** Cascades occupy [28..43] and [60..107], around the view inverse. */
function writeCascadeProjectionLanes(viewPayload: Float32Array, lights: ViewLights): void {
  const projections = lights.cascades?.lightViewProj;
  if (projections === undefined) return;
  for (let c = 0; c < 4; c++) {
    const base = c === 0 ? 28 : 44 + c * 16;
    const lvp = projections[c];
    if (lvp !== undefined) {
      for (let i = 0; i < 16; i++) viewPayload[base + i] = lvp[i] ?? 0;
    }
  }
}

/** Golden-ratio step: every window of consecutive frames stays well stratified. */
const STOCHASTIC_COVERAGE_STEP = (Math.sqrt(5) - 1) / 2;

/**
 * Per-frame golden-ratio rotation of hashed alpha thresholds for a view whose
 * temporal filter integrates them. The product is reduced in f64, so the f32
 * lane keeps distinct per-frame values where an f32 product would not.
 */
function stochasticCoverageRotation(temporalFrameIndex: number): number {
  const rotation = (Math.max(0, Math.trunc(temporalFrameIndex)) * STOCHASTIC_COVERAGE_STEP) % 1;
  return Math.fround(rotation) < 1 ? rotation : 0;
}

/**
 * Surface sampling lanes [348..350]: UE View.MaterialTextureMipBias (only the
 * display view carries the temporal bias), then the hashed-alpha frame
 * rotation and the flag selecting temporal hashing. A view without a temporal
 * filter keeps the fixed object-space hash: both temporal lanes stay zero.
 */
function writeSurfaceSampleLanes(
  viewPayload: Float32Array,
  resolvedTemporal: TemporalView | LegacyTemporalView | undefined,
  temporalFilter: boolean,
): void {
  if (resolvedTemporal !== undefined && 'materialTextureMipBias' in resolvedTemporal) {
    viewPayload[348] = resolvedTemporal.materialTextureMipBias;
  }
  if (temporalFilter && resolvedTemporal !== undefined) {
    viewPayload[349] = stochasticCoverageRotation(resolvedTemporal.temporalFrameIndex);
    viewPayload[350] = 1;
  }
}
/** Temporal ABI tail [196..235]: unjittered projections, camera range and previous position. */
function writeTemporalLanes(
  viewPayload: Float32Array,
  camera: CameraSnapshot,
  resolvedTemporal: TemporalView | LegacyTemporalView | undefined,
): void {
  const previous = resolvedTemporal?.previousUnjitteredViewProjection;
  for (let i = 0; i < 16; i += 1) viewPayload[212 + i] = previous?.[i] ?? 0;
  viewPayload[228] = camera.near;
  viewPayload[229] = camera.far;
  viewPayload[230] = camera.projection === 'orthographic' ? 1 : 0;
  const previousCameraPosition =
    resolvedTemporal !== undefined && 'previousCameraPosition' in resolvedTemporal
      ? resolvedTemporal.previousCameraPosition
      : undefined;
  if (previousCameraPosition !== undefined) {
    viewPayload[232] = previousCameraPosition[0] ?? 0;
    viewPayload[233] = previousCameraPosition[1] ?? 0;
    viewPayload[234] = previousCameraPosition[2] ?? 0;
    viewPayload[235] = 1;
  }
}

/** Cloud shadow projection at [240..255]. */
function writeCloudShadowLanes(
  viewPayload: Float32Array,
  projection: ViewCloudShadowProjection,
): void {
  viewPayload[240] = projection.origin[0] ?? 0;
  viewPayload[241] = projection.origin[1] ?? 0;
  viewPayload[242] = projection.origin[2] ?? 0;
  viewPayload[243] = projection.ue5ReferenceFarDepthMeters ?? projection.baseHeight ?? 0;
  viewPayload[244] = projection.right[0] ?? 0;
  viewPayload[245] = projection.right[1] ?? 0;
  viewPayload[246] = projection.right[2] ?? 0;
  viewPayload[247] = projection.beerMap
    ? (projection.atmosphereStrength ?? 1)
    : (projection.thickness ?? 0);
  viewPayload[248] = projection.up[0] ?? 0;
  viewPayload[249] = projection.up[1] ?? 0;
  viewPayload[250] = projection.up[2] ?? 0;
  viewPayload[252] = projection.range;
  viewPayload[253] = projection.beerMap
    ? (projection.surfaceStrength ?? 1)
    : projection.lowSun
      ? 0
      : 1;
  viewPayload[254] = projection.lowSun ? 1 : 0;
  viewPayload[255] =
    projection.ue5ReferenceFarDepthMeters !== undefined ? 2 : Number(!!projection.beerMap);
}

/** splitPlanes [108..123], cascade count/blend [124..125], bias [126..127], filter [128..131]. */
function writeDirectionalShadowLanes(
  viewPayload: Float32Array,
  lights: ViewLights,
  light: DirectionalLightSnapshot,
): void {
  // splitPlanes at [108..123] (four vec4 lanes: split/world texel/depth span/reserved).
  if (lights.cascades?.splitPlanes !== undefined) {
    for (let s = 0; s < 4; s++) {
      for (let lane = 0; lane < 4; lane++) {
        viewPayload[108 + s * 4 + lane] = lights.cascades?.splitPlanes[s * 4 + lane] ?? 0;
      }
    }
  }
  // Reserved w lanes carry receiver policy without increasing the View ABI.
  viewPayload[111] = lights.directionalCsmConfig?.shadowBiasMode ?? 0;
  viewPayload[115] = 1 - (lights.directionalCsmConfig?.shadowIntensity ?? 1);
  viewPayload[119] = (lights.directionalCsmConfig?.shadowRadius ?? 1) - 1;
  viewPayload[123] = lights.directionalCsmConfig?.shadowMapAspect ?? 1;
  // cascadeCount / cascadeBlend at [124..125].
  viewPayload[124] = lights.cascades?.cascadeCount ?? 0;
  viewPayload[125] = lights.cascades?.cascadeBlend ?? 0;
  // M1 directional shadow carrier: bias remains at [126]/[127], while the
  // accepted quality union occupies the existing four-float tail [128..131].
  // Point and Spot pcfKernelSize stay in their own snapshot paths and never
  // enter this Directional View projection.
  viewPayload[126] = lights.depthBias ?? (DirectionalLight.fields.depthBias.default as number);
  viewPayload[127] = lights.normalBias ?? (DirectionalLight.fields.normalBias.default as number);
  writeDirectionalShadowFilterLanes(viewPayload, lights.cascades?.directionalShadowQuality);
  viewPayload[131] = light.contactShadowLength;
}

/**
 * feat-20260625-spot-light-shadow-mapping w25 (scope-amend webkit-fallback):
 * spotLightViewProj array<mat4x4<f32>, 4> at floats [132..195] (byte 528,
 * 16 B-aligned after directionalShadowFilter). Lane N = the spot with
 * `shadowAtlasTile === N` (cap = 4); the perspective matrix was already
 * computed by the extract stage (SpotLightSnapshot.lightViewProj) — record
 * never recomputes it (Derive). The accepted projector is identified by its
 * spot index, not by a negative shadow tile: a projector-only spot publishes
 * its matrix in lane 0 so the shader never samples a zero matrix. Shadowed
 * projector spots keep their shadow tile lane and carry the projector bit in
 * the DirectLightSlot identity word.
 * Folded from the former standalone binding 9 UBO to keep the WebGL2
 * fallback fragment uniform-buffer count <= 11 (GLES 3.0).
 */
function writeSpotProjectionLanes(
  viewPayload: Float32Array,
  spotSnaps: readonly SpotLightSnapshot[],
  projectorSpotIndex: number | undefined,
): void {
  const SPOT_LVP_BASE_FLOAT = 132;
  const SPOT_LVP_LANE_COUNT = 4;
  const SPOT_LVP_FLOATS_PER_LANE = 16;
  for (let i = 0; i < spotSnaps.length; i++) {
    const ss = spotSnaps[i];
    if (ss === undefined) continue;
    const tile = ss.shadowAtlasTile;
    const lvp = ss.lightViewProj;
    if (lvp === undefined) continue;
    const lane = tile >= 0 && tile < SPOT_LVP_LANE_COUNT ? tile : i === projectorSpotIndex ? 0 : -1;
    if (lane < 0) continue;
    const base = SPOT_LVP_BASE_FLOAT + lane * SPOT_LVP_FLOATS_PER_LANE;
    for (let f = 0; f < SPOT_LVP_FLOATS_PER_LANE; f++) {
      viewPayload[base + f] = lvp[f] ?? 0;
    }
  }
}

/**
 * One View copy per translucent fog composition, tagged in lane 290. A view
 * whose base slot fogs opaque surfaces inline (Forward height fog, or a raw
 * scene capture) also keeps the identity-medium copy for `fog: false` draws.
 */
function uploadFogViews(
  queue: RhiQueue,
  buffer: Buffer,
  view: Float32Array,
  family: ViewUniformFamily,
  sceneCapture: boolean,
): void {
  const disabled = sceneCapture || view[321] === 1;
  const span = disabled ? family.fogWithDisabled : family.fog;
  for (let index = 0; index < TRANSLUCENT_FOG_COMPOSITIONS.length; index++) {
    const offset = family.writeSlot(index, view);
    span[offset + 290] = index + 1;
  }
  if (disabled) {
    const offset = family.writeSlot(TRANSLUCENT_FOG_COMPOSITIONS.length, view);
    span[offset + 289] = 0;
    span[offset + 290] = 0;
    span[offset + 321] = 0;
  }
  unwrapRhi(queue.writeBuffer(buffer, translucentViewOffset('straight'), span));
}

/** One display View copy per point-shadow atlas face, with that face matrix in lane 28. */
function uploadPointShadowFaceViews(
  queue: RhiQueue,
  viewUniformBuffer: Buffer,
  viewPayload: Float32Array,
  lights: ViewLights,
  family: ViewUniformFamily,
): void {
  for (const snapshot of lights.pointShadow ?? []) {
    if (snapshot.shadowAtlasLayer < 0 || snapshot.shadowAtlasLayer >= SHADOW_ATLAS_DEFAULT_LAYERS)
      continue;
    for (let face = 0; face < 6; face += 1) {
      const slot = family.writeSlot(face, viewPayload);
      // UE shadow depth views use no direct display encoding, material texture bias or temporal sample.
      family.faces.fill(0, slot + 236, slot + 240);
      family.faces.fill(0, slot + 348, slot + 352);
      const offset = slot + 28;
      const matrices = snapshot.shadowMatrices;
      const base = face * 16;
      const count = Math.min(16, matrices.length - base);
      for (let i = 0; i < count; i++) family.faces[offset + i] = matrices[base + i] as number;
    }
    unwrapRhi(
      queue.writeBuffer(
        viewUniformBuffer,
        pointShadowViewOffset(snapshot.shadowAtlasLayer, 0),
        family.faces,
      ),
    );
  }
}
