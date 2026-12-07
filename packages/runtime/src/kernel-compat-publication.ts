// Lightweight `RenderPublicationMessage` receiver for `createKernelCompatRenderer.draw({ publication })`.
// Mirrors published meshes, materials, entities, and display camera into an internal ECS World
// so publication-mode frames execute on `KernelRenderHost` identically to attached World frames.

import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { type EntityHandle, World } from '@forgeax/engine-ecs';
import { syncMirroredWorldTime } from '@forgeax/engine-ecs/internal';
import {
  ANTIALIAS_FXAA,
  ANTIALIAS_MSAA,
  ANTIALIAS_MSAA_FXAA,
  ANTIALIAS_NONE,
  Atmosphere,
  BLOOM_ENABLED,
  CAMERA_PROJECTION_ORTHOGRAPHIC,
  CAMERA_PROJECTION_PERSPECTIVE,
  Camera,
  DirectionalLight,
  Fog,
  FogModeValue,
  Instances,
  LIGHT_FUNCTION_UV_MODE_VALUE,
  LightFunction,
  Materials,
  MeshFilter,
  MeshRenderer,
  PointLight,
  RectAreaLight,
  type RenderError,
  type RenderPublicationMessage,
  type RenderSceneBounds,
  SkyboxBackground,
  Skylight,
  SpotLight,
  setLightFunctionAtlasSettings,
  TONEMAP_ACES_FILMIC,
  TONEMAP_AGX,
  TONEMAP_CINEON,
  TONEMAP_LINEAR,
  TONEMAP_NEUTRAL,
  TONEMAP_NONE,
  TONEMAP_REINHARD,
  TONEMAP_REINHARD_EXTENDED,
  Visibility,
  VisibilityStateValue,
} from '@forgeax/engine-render';
import {
  decodeRenderPublication,
  INSTANCE_TRANSFORM_FLOATS,
  InstanceTransformReceiverStore,
  installPublicationPrograms,
  type RenderPublication,
  type StagedInstanceTransforms,
  stagePublishedInstanceTransforms,
} from '@forgeax/engine-render/internal';
import { GlobalTransform, Transform } from '@forgeax/engine-scene';
import {
  type Asset,
  type AssetHandle,
  err,
  type MaterialAsset,
  ok,
  type Result,
} from '@forgeax/engine-types';
import { computeEntityWorldBounds } from './kernel-compat-surface-helpers';

type RenderPublicationMetadata = RenderPublication['metadata'];

const IDENTITY_MAT4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function readColor4(
  val: unknown,
  fallback: [number, number, number, number],
): [number, number, number, number] {
  if (val !== null && typeof val === 'object' && 'length' in val) {
    const arr = val as ArrayLike<number>;
    if (arr.length >= 3) {
      return [arr[0] ?? 1, arr[1] ?? 1, arr[2] ?? 1, arr.length >= 4 ? (arr[3] ?? 1) : 1];
    }
  }
  return fallback;
}

function readColor3(val: unknown, fallback: [number, number, number]): [number, number, number] {
  if (val !== null && typeof val === 'object' && 'length' in val) {
    const arr = val as ArrayLike<number>;
    if (arr.length >= 3) {
      return [arr[0] ?? 0, arr[1] ?? 0, arr[2] ?? 0];
    }
  }
  return fallback;
}

function snapshotIsUnlit(s: Record<string, unknown>): boolean {
  if (s.type === 'unlit' || s.surfaceModel === 'unlit') return true;
  const mod = typeof s.shaderModule === 'string' ? s.shaderModule : '';
  if (mod.includes('unlit')) return true;
  const programKeys = s.materialProgramKeys;
  if (typeof programKeys === 'object' && programKeys !== null) {
    for (const v of Object.values(programKeys as Record<string, unknown>)) {
      if (typeof v === 'string' && v.includes('unlit')) return true;
    }
  }
  const passes = s.passes;
  if (Array.isArray(passes)) {
    for (const p of passes) {
      const m = (p as { readonly program?: { readonly module?: string } } | null)?.program?.module;
      if (typeof m === 'string' && m.includes('unlit')) return true;
    }
  }
  return false;
}

function resolveSnapshotTexture(
  s: Record<string, unknown>,
  field: string,
  sourceAssets: ReadonlyMap<number, AssetHandle>,
): AssetHandle<'texture'> | undefined {
  let raw = s[field];
  if (raw === undefined && s.textureHandles instanceof Map) {
    raw = s.textureHandles.get(field);
  }
  if (typeof raw !== 'number' || raw <= 0) return undefined;
  return sourceAssets.get(raw) as AssetHandle<'texture'> | undefined;
}

function extractSnapshotOpticalFields(s: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (typeof s.transmission === 'number' && s.transmission > 0) out.transmission = s.transmission;
  if (typeof s.ior === 'number') out.ior = s.ior;
  if (typeof s.thickness === 'number') out.thickness = s.thickness;
  if (typeof s.attenuationDistance === 'number') out.attenuationDistance = s.attenuationDistance;
  if (s.attenuationColor !== undefined) {
    out.attenuationColor = readColor3(s.attenuationColor, [1, 1, 1]);
  }
  return out;
}

function snapshotToMaterialAsset(
  snapshot: unknown,
  sourceAssets: ReadonlyMap<number, AssetHandle>,
): MaterialAsset | undefined {
  if (typeof snapshot !== 'object' || snapshot === null) return undefined;
  const s = snapshot as Record<string, unknown>;
  const baseColor = readColor4(s.baseColor, [1, 1, 1, 1]);
  const baseColorTexture = resolveSnapshotTexture(s, 'baseColorTexture', sourceAssets);
  if (snapshotIsUnlit(s)) {
    return Materials.unlit(
      baseColor,
      baseColorTexture === undefined ? undefined : { baseColorTexture },
    ) as unknown as MaterialAsset;
  }
  const normalTexture = resolveSnapshotTexture(s, 'normalTexture', sourceAssets);
  const metallicRoughnessTexture = resolveSnapshotTexture(
    s,
    'metallicRoughnessTexture',
    sourceAssets,
  );
  const emissiveTexture = resolveSnapshotTexture(s, 'emissiveTexture', sourceAssets);
  const occlusionTexture = resolveSnapshotTexture(s, 'occlusionTexture', sourceAssets);
  const paramSnap = s.paramSnapshot as Record<string, unknown> | undefined;
  const hasExplicitRoughness = paramSnap === undefined || 'roughness' in paramSnap;
  const roughness = typeof s.roughness === 'number' && hasExplicitRoughness ? s.roughness : 0.5;
  const renderState = s.renderState as { readonly cullMode?: unknown } | undefined;
  const doubleSided = s.doubleSided === true || renderState?.cullMode === 'none';
  return Materials.standard({
    baseColor,
    metallic: typeof s.metallic === 'number' ? s.metallic : 0,
    roughness,
    emissive: readColor3(s.emissive, [0, 0, 0]),
    ...extractSnapshotOpticalFields(s),
    ...(baseColorTexture === undefined ? {} : { baseColorTexture }),
    ...(normalTexture === undefined ? {} : { normalTexture }),
    ...(metallicRoughnessTexture === undefined ? {} : { metallicRoughnessTexture }),
    ...(emissiveTexture === undefined ? {} : { emissiveTexture }),
    ...(occlusionTexture === undefined ? {} : { occlusionTexture }),
    ...(doubleSided ? { doubleSided: true } : {}),
  }) as unknown as MaterialAsset;
}

function mapSnapshotTonemap(v: unknown): number {
  if (typeof v === 'number') return v;
  switch (v) {
    case 'aces':
    case 'aces-filmic':
      return TONEMAP_ACES_FILMIC;
    case 'agx':
      return TONEMAP_AGX;
    case 'reinhard':
      return TONEMAP_REINHARD;
    case 'reinhard-extended':
      return TONEMAP_REINHARD_EXTENDED;
    case 'neutral':
      return TONEMAP_NEUTRAL;
    case 'cineon':
      return TONEMAP_CINEON;
    case 'linear':
      return TONEMAP_LINEAR;
    case 'none':
      return TONEMAP_NONE;
    default:
      return TONEMAP_ACES_FILMIC;
  }
}

function mapSnapshotAntialias(v: unknown): number {
  if (typeof v === 'number') return v;
  switch (v) {
    case 'fxaa':
      return ANTIALIAS_FXAA;
    case 'msaa':
      return ANTIALIAS_MSAA;
    case 'msaa-fxaa':
      return ANTIALIAS_MSAA_FXAA;
    default:
      return ANTIALIAS_NONE;
  }
}

function mat3ToQuaternion(
  r00: number,
  r01: number,
  r02: number,
  r10: number,
  r11: number,
  r12: number,
  r20: number,
  r21: number,
  r22: number,
): [number, number, number, number] {
  const trace = r00 + r11 + r22;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1);
    return [(r12 - r21) * s, (r20 - r02) * s, (r01 - r10) * s, 0.25 / s];
  }
  if (r00 > r11 && r00 > r22) {
    const s = 2 * Math.sqrt(Math.max(1e-12, 1 + r00 - r11 - r22));
    return [0.25 * s, (r10 + r01) / s, (r20 + r02) / s, (r12 - r21) / s];
  }
  if (r11 > r22) {
    const s = 2 * Math.sqrt(Math.max(1e-12, 1 + r11 - r00 - r22));
    return [(r10 + r01) / s, 0.25 * s, (r21 + r12) / s, (r20 - r02) / s];
  }
  const s = 2 * Math.sqrt(Math.max(1e-12, 1 + r22 - r00 - r11));
  return [(r20 + r02) / s, (r21 + r12) / s, 0.25 * s, (r01 - r10) / s];
}

function decomposeMat4ToTransform(m: Float32Array): {
  readonly pos: [number, number, number];
  readonly quat: [number, number, number, number];
  readonly scale: [number, number, number];
} {
  const m00 = m[0] ?? 1;
  const m01 = m[1] ?? 0;
  const m02 = m[2] ?? 0;
  const m10 = m[4] ?? 0;
  const m11 = m[5] ?? 1;
  const m12 = m[6] ?? 0;
  const m20 = m[8] ?? 0;
  const m21 = m[9] ?? 0;
  const m22 = m[10] ?? 1;
  let sx = Math.hypot(m00, m01, m02);
  const sy = Math.hypot(m10, m11, m12);
  const sz = Math.hypot(m20, m21, m22);
  const det =
    m00 * (m11 * m22 - m21 * m12) - m10 * (m01 * m22 - m21 * m02) + m20 * (m01 * m12 - m11 * m02);
  if (det < 0) sx = -sx;
  const invX = sx !== 0 ? 1 / sx : 0;
  const invY = sy !== 0 ? 1 / sy : 0;
  const invZ = sz !== 0 ? 1 / sz : 0;
  const quat = mat3ToQuaternion(
    invX !== 0 ? m00 * invX : 1,
    m01 * invX,
    m02 * invX,
    m10 * invY,
    invY !== 0 ? m11 * invY : 1,
    m12 * invY,
    m20 * invZ,
    m21 * invZ,
    invZ !== 0 ? m22 * invZ : 1,
  );
  return {
    pos: [m[12] ?? 0, m[13] ?? 0, m[14] ?? 0],
    quat,
    scale: [sx, sy, sz],
  };
}

function syncPublishedCamera(
  world: World,
  existing: EntityHandle | undefined,
  metadata: RenderPublicationMetadata,
): EntityHandle | undefined {
  const cam = metadata.cameras[0];
  if (cam === undefined) {
    if (existing !== undefined) world.despawn(existing);
    return undefined;
  }
  const cameraData = {
    projection:
      cam.projection === 'orthographic'
        ? CAMERA_PROJECTION_ORTHOGRAPHIC
        : CAMERA_PROJECTION_PERSPECTIVE,
    fov: cam.fov,
    aspect: cam.aspect,
    near: cam.near,
    far: cam.far,
    left: cam.orthoLeft,
    right: cam.orthoRight,
    bottom: cam.orthoBottom,
    top: cam.orthoTop,
    clearColor: cam.clearColor,
    exposure: cam.exposure,
    tonemap: mapSnapshotTonemap(cam.tonemap),
    bloom:
      (cam.bloom as unknown) === true ||
      (cam.bloom as unknown) === BLOOM_ENABLED ||
      cam.bloom === 'on'
        ? BLOOM_ENABLED
        : 0,
    bloomThreshold: cam.bloomThreshold,
    bloomIntensity: cam.bloomIntensity,
    bloomSmoothWidth: cam.bloomSmoothWidth,
    bloomRadius: cam.bloomRadius,
    antialias: mapSnapshotAntialias(cam.antialias),
  };
  const transformData =
    cam.world !== undefined
      ? decomposeMat4ToTransform(cam.world)
      : { pos: [cam.position[0], cam.position[1], cam.position[2]] };
  if (existing !== undefined && world.hasComponent(existing, Camera)) {
    world.set(existing, Camera, cameraData as never);
    world.set(existing, Transform, transformData as never);
    return existing;
  }
  const spawned = world.spawn(
    { component: Transform, data: transformData as never },
    { component: Camera, data: cameraData as never },
  );
  return spawned.ok ? spawned.value : undefined;
}

interface MirroredRow {
  readonly entity: EntityHandle;
  readonly worldMatrix: Float32Array;
  instances?:
    | NonNullable<RenderPublication['templates'][number]['snapshot']['instances']>
    | undefined;
}

function buildLightFunctionComponentEntry(
  lf:
    | {
        readonly materialHandle: number;
        readonly scale: readonly [number, number, number];
        readonly fadeDistance: number;
        readonly disabledBrightness: number;
        readonly uvMode: 'repeat' | 'clamp';
        readonly anchor: readonly [number, number, number];
        readonly rollDeg: number;
        readonly rectConeAngleDeg?: number | undefined;
      }
    | undefined,
  sourceAssets: ReadonlyMap<number, AssetHandle>,
): { readonly component: typeof LightFunction; readonly data: never } | undefined {
  if (lf === undefined) return undefined;
  const matHandle = sourceAssets.get(lf.materialHandle);
  if (matHandle === undefined) return undefined;
  return {
    component: LightFunction,
    data: {
      material: matHandle,
      scale: [...lf.scale],
      fadeDistance: lf.fadeDistance,
      disabledBrightness: lf.disabledBrightness,
      uvMode:
        lf.uvMode === 'clamp'
          ? LIGHT_FUNCTION_UV_MODE_VALUE.clamp
          : LIGHT_FUNCTION_UV_MODE_VALUE.repeat,
      anchor: [...lf.anchor],
      rollDeg: lf.rollDeg,
      ...(typeof lf.rectConeAngleDeg === 'number' ? { rectConeAngleDeg: lf.rectConeAngleDeg } : {}),
    } as never,
  };
}

function remapMaterialAssetHandles(
  asset: Asset,
  sourceAssets: ReadonlyMap<number, AssetHandle>,
): Asset {
  if (asset.kind !== 'material' || asset.values === undefined) return asset;
  let changed = false;
  const nextValues: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(asset.values)) {
    if (typeof v === 'number' && v > 0) {
      const mapped = sourceAssets.get(v);
      if (mapped !== undefined && mapped !== v) {
        nextValues[k] = mapped;
        changed = true;
        continue;
      }
    } else if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
      const rec = v as { readonly texture?: unknown; readonly sampler?: unknown };
      const mappedTex = typeof rec.texture === 'number' ? sourceAssets.get(rec.texture) : undefined;
      const mappedSmp = typeof rec.sampler === 'number' ? sourceAssets.get(rec.sampler) : undefined;
      if (mappedTex !== undefined || mappedSmp !== undefined) {
        nextValues[k] = {
          ...(v as Record<string, unknown>),
          ...(mappedTex === undefined ? {} : { texture: mappedTex }),
          ...(mappedSmp === undefined ? {} : { sampler: mappedSmp }),
        };
        changed = true;
        continue;
      }
    }
    nextValues[k] = v;
  }
  return changed ? ({ ...asset, values: nextValues } as unknown as Asset) : asset;
}

function spawnPublishedDirectionalLights(
  world: World,
  roster: RenderPublicationMetadata['lights'],
  sourceAssets: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  const dirs = [
    ...(roster.directional === undefined ? [] : [roster.directional]),
    ...(roster.additionalDirectional ?? []),
  ];
  for (const dl of dirs) {
    const csm = dl === roster.directional ? roster.directionalCsmConfig : undefined;
    const invIntensity = dl.intensity > 0 ? 1 / dl.intensity : 1;
    const baseColor = readColor3(dl.color, [1, 1, 1]);
    const csmFields =
      csm === undefined
        ? {}
        : {
            mapSize: csm.mapSize,
            cascadeCount: csm.cascadeCount,
            shadowDistance: csm.shadowDistance,
            splitLambda: csm.splitLambda,
            cascadeBlend: csm.cascadeBlend,
            shadowFilter: csm.shadowFilter,
            ...(csm.shadowBiasMode === undefined ? {} : { shadowBiasMode: csm.shadowBiasMode }),
            ...(csm.shadowIntensity === undefined ? {} : { shadowIntensity: csm.shadowIntensity }),
            ...(roster.depthBias === undefined ? {} : { depthBias: roster.depthBias }),
            ...(roster.normalBias === undefined ? {} : { normalBias: roster.normalBias }),
          };
    const lfEntry = buildLightFunctionComponentEntry(dl.lightFunction, sourceAssets);
    const spawned = world.spawn(
      { component: Transform, data: {} as never },
      {
        component: DirectionalLight,
        data: {
          direction: readColor3(dl.direction, [0, -1, 0]),
          // DirectionalLightSnapshot pre-multiplies color * intensity.
          color: [
            baseColor[0] * invIntensity,
            baseColor[1] * invIntensity,
            baseColor[2] * invIntensity,
          ],
          intensity: dl.intensity,
          castShadow: csm !== undefined,
          ...csmFields,
        } as never,
      },
      ...(lfEntry === undefined ? [] : [lfEntry]),
    );
    if (spawned.ok) out.push(spawned.value);
  }
}

function spawnPublishedPointAndSpotLights(
  world: World,
  roster: RenderPublicationMetadata['lights'],
  sourceAssets: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  for (const pl of roster.point) spawnSinglePublishedPointLight(world, pl, sourceAssets, out);
  for (const sl of roster.spot) spawnSinglePublishedSpotLight(world, sl, sourceAssets, out);
}

function spawnSinglePublishedPointLight(
  world: World,
  pl: RenderPublicationMetadata['lights']['point'][number],
  sourceAssets: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  const range = pl.invRangeSquared > 0 ? Math.sqrt(1 / pl.invRangeSquared) : 1e8;
  const ies = pl.iesProfileHandle !== undefined ? sourceAssets.get(pl.iesProfileHandle) : undefined;
  const lfEntry = buildLightFunctionComponentEntry(pl.lightFunction, sourceAssets);
  const spawned = world.spawn(
    { component: Transform, data: { pos: readColor3(pl.position, [0, 0, 0]) } as never },
    {
      component: PointLight,
      data: {
        color: readColor3(pl.color, [1, 1, 1]),
        intensity: pl.intensity,
        range,
        decay: pl.decay ?? 2,
        ...(ies === undefined ? {} : { iesProfile: ies }),
      } as never,
    },
    ...(lfEntry === undefined ? [] : [lfEntry]),
  );
  if (spawned.ok) out.push(spawned.value);
}

function spawnSinglePublishedSpotLight(
  world: World,
  sl: RenderPublicationMetadata['lights']['spot'][number],
  sourceAssets: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  const radToDeg = 180 / Math.PI;
  const range = sl.invRangeSquared > 0 ? Math.sqrt(1 / sl.invRangeSquared) : 1e8;
  const innerDeg = Math.acos(Math.max(-1, Math.min(1, sl.cosInner))) * radToDeg * 2;
  const outerDeg = Math.acos(Math.max(-1, Math.min(1, sl.cosOuter))) * radToDeg * 2;
  const ies = sl.iesProfileHandle !== undefined ? sourceAssets.get(sl.iesProfileHandle) : undefined;
  const cookie = sl.cookieHandle !== undefined ? sourceAssets.get(sl.cookieHandle) : undefined;
  const lfEntry = buildLightFunctionComponentEntry(sl.lightFunction, sourceAssets);
  const spawned = world.spawn(
    { component: Transform, data: { pos: readColor3(sl.position, [0, 0, 0]) } as never },
    {
      component: SpotLight,
      data: {
        direction: readColor3(sl.direction, [0, -1, 0]),
        color: readColor3(sl.color, [1, 1, 1]),
        intensity: sl.intensity,
        range,
        decay: sl.decay ?? 2,
        innerConeDeg: Math.min(innerDeg, outerDeg),
        outerConeDeg: outerDeg,
        ...(typeof sl.rollDeg === 'number' ? { rollDeg: sl.rollDeg } : {}),
        ...(ies === undefined ? {} : { iesProfile: ies }),
        ...(cookie === undefined ? {} : { cookie }),
      } as never,
    },
    ...(lfEntry === undefined ? [] : [lfEntry]),
  );
  if (spawned.ok) out.push(spawned.value);
}

function spawnPublishedRectAreaLights(
  world: World,
  roster: RenderPublicationMetadata['lights'],
  sourceAssets: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  for (const rl of roster.rect ?? []) {
    const range = rl.invRangeSquared > 0 ? Math.sqrt(1 / rl.invRangeSquared) : 1e8;
    const ax = readColor3(rl.axisX, [1, 0, 0]);
    const ay = readColor3(rl.axisY, [0, 1, 0]);
    const az: [number, number, number] = [
      ax[1] * ay[2] - ax[2] * ay[1],
      ax[2] * ay[0] - ax[0] * ay[2],
      ax[0] * ay[1] - ax[1] * ay[0],
    ];
    const quat = mat3ToQuaternion(ax[0], ax[1], ax[2], ay[0], ay[1], ay[2], az[0], az[1], az[2]);
    const ies =
      rl.iesProfileHandle !== undefined ? sourceAssets.get(rl.iesProfileHandle) : undefined;
    const srcTex =
      rl.sourceTextureHandle !== undefined ? sourceAssets.get(rl.sourceTextureHandle) : undefined;
    const lfEntry = buildLightFunctionComponentEntry(rl.lightFunction, sourceAssets);
    const spawned = world.spawn(
      {
        component: Transform,
        data: { pos: readColor3(rl.position, [0, 0, 0]), quat } as never,
      },
      {
        component: RectAreaLight,
        data: {
          color: readColor3(rl.color, [1, 1, 1]),
          intensity: rl.intensity,
          width: Math.max(1e-4, rl.halfWidth * 2),
          height: Math.max(1e-4, rl.halfHeight * 2),
          range,
          ...(ies === undefined ? {} : { iesProfile: ies }),
          ...(srcTex === undefined ? {} : { sourceTexture: srcTex }),
        } as never,
      },
      ...(lfEntry === undefined ? [] : [lfEntry]),
    );
    if (spawned.ok) out.push(spawned.value);
  }
}

function buildPublishedAtmosphereData(
  a: Extract<
    NonNullable<RenderPublicationMetadata['environment']>['source'],
    { kind: 'atmosphere' }
  >['atmosphere'],
): Record<string, unknown> {
  return {
    backgroundOnly: a.backgroundOnly,
    planetRadius: a.planetRadius,
    atmosphereHeight: a.atmosphereHeight,
    rayleighScattering: [...a.rayleighScattering],
    rayleighScaleHeight: a.rayleighScaleHeight,
    mieScattering: a.mieScattering,
    mieAbsorption: a.mieAbsorption,
    mieScaleHeight: a.mieScaleHeight,
    mieAnisotropy: a.mieAnisotropy,
    absorption: [...a.absorption],
    absorptionPeakHeight: a.absorptionPeakHeight,
    absorptionHalfWidth: a.absorptionHalfWidth,
    groundAlbedo: [...a.groundAlbedo],
    multipleScattering: a.multipleScattering,
    sunAngularRadius: a.sunAngularRadius,
    aerialPerspectiveStart: a.aerialPerspectiveStart,
    aerialPerspectiveDistanceScale: a.aerialPerspectiveDistanceScale,
    ...(a.aerialPerspectiveShadows === false ? { aerialPerspectiveShadows: false } : {}),
    ...(a.aerialPerspectiveFarShadowOnly === true ? { aerialPerspectiveFarShadowOnly: true } : {}),
    ...(typeof a.skyCaptureMinAngleDeg === 'number' && a.skyCaptureMinAngleDeg > 0
      ? { skyCaptureMinAngleDeg: a.skyCaptureMinAngleDeg }
      : {}),
    ...(typeof a.skyCaptureMaxDeferSeconds === 'number' && a.skyCaptureMaxDeferSeconds > 0
      ? { skyCaptureMaxDeferSeconds: a.skyCaptureMaxDeferSeconds }
      : {}),
    ...(a.cullSunShadowBelowHorizon === true ? { cullSunShadowBelowHorizon: true } : {}),
  };
}

function spawnPublishedEnvironment(
  world: World,
  metadata: RenderPublicationMetadata,
  sourceAssets: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  const sky = metadata.skylight;
  if (sky !== undefined) {
    const equirect =
      sky.equirectHandle !== undefined && sky.equirectHandle > 0
        ? sourceAssets.get(sky.equirectHandle)
        : undefined;
    const spawned = world.spawn({
      component: Skylight,
      data: {
        color: readColor3(sky.color, [1, 1, 1]),
        intensity: sky.intensity,
        ...(equirect === undefined ? {} : { equirect }),
        ...(sky.rotation === undefined ? {} : { rotation: [...sky.rotation] }),
      } as never,
    });
    if (spawned.ok) out.push(spawned.value);
  }
  const envSrc = metadata.environment?.source;
  if (envSrc?.kind === 'atmosphere') {
    const spawned = world.spawn({
      component: Atmosphere,
      data: buildPublishedAtmosphereData(envSrc.atmosphere) as never,
    });
    if (spawned.ok) out.push(spawned.value);
  }
  const sb = metadata.skybox;
  if (sb !== undefined && sb.equirectHandle !== undefined && sb.equirectHandle > 0) {
    const equirect = sourceAssets.get(sb.equirectHandle);
    if (equirect !== undefined) {
      const spawned = world.spawn({
        component: SkyboxBackground,
        data: { equirect, mode: sb.mode, rotation: [...sb.rotation] } as never,
      });
      if (spawned.ok) out.push(spawned.value);
    }
  }
  const fog = metadata.fog;
  if (fog !== undefined && fog.mode !== undefined) {
    const modeValue = FogModeValue[fog.mode];
    if (modeValue !== undefined) {
      const spawned = world.spawn({
        component: Fog,
        data: {
          color: readColor3(fog.color, [0, 0, 0]),
          density: fog.density,
          heightFalloff: fog.heightFalloff,
          maxOpacity: fog.maxOpacity,
          mode: modeValue,
          near: fog.near,
          far: fog.far,
          skyOpacity: fog.skyOpacity,
        } as never,
      });
      if (spawned.ok) out.push(spawned.value);
    }
  }
}

function syncPublishedLights(
  world: World,
  existing: EntityHandle[],
  metadata: RenderPublicationMetadata,
  sourceAssets: ReadonlyMap<number, AssetHandle>,
): EntityHandle[] {
  for (const e of existing) world.despawn(e);
  const next: EntityHandle[] = [];
  spawnPublishedDirectionalLights(world, metadata.lights, sourceAssets, next);
  spawnPublishedPointAndSpotLights(world, metadata.lights, sourceAssets, next);
  spawnPublishedRectAreaLights(world, metadata.lights, sourceAssets, next);
  spawnPublishedEnvironment(world, metadata, sourceAssets, next);
  return next;
}

export class KernelCompatPublicationReceiver {
  private readonly assets: AssetRegistry;
  private readonly world: World;
  private acceptedMetadata: RenderPublicationMetadata | undefined;
  private lastIdentity: { readonly source: string; readonly epoch: number } | undefined;
  private lastPacket: RenderPublication | undefined;
  private cameraEntity: EntityHandle | undefined;
  private lightEntities: EntityHandle[] = [];
  private readonly sourceAssets = new Map<number, AssetHandle>();
  private readonly guidToSourceHandle = new Map<string, number>();
  private readonly publishedMaterials = new Map<number, AssetHandle>();
  private readonly entities = new Map<number, MirroredRow>();
  private readonly instanceTransformStore = new InstanceTransformReceiverStore();

  constructor(shaderRegistry?: AssetRegistry['shaderRegistry']) {
    this.assets = new AssetRegistry(shaderRegistry === undefined ? {} : { shaderRegistry });
    (
      this.assets as unknown as { findByGuid?: (guid: string) => AssetHandle | undefined }
    ).findByGuid = (guid: string) => {
      const sh = this.guidToSourceHandle.get(guid.toLowerCase());
      return sh === undefined ? undefined : this.sourceAssets.get(sh);
    };
    this.world = new World({ assets: this.assets });
  }

  private upsertSourceRow(sourceHandle: number, rawValue: Asset): void {
    const value = remapMaterialAssetHandles(rawValue, this.sourceAssets);
    const prev = this.sourceAssets.get(sourceHandle);
    if (prev !== undefined && this.assets.replace(prev, value as never).ok) return;
    if (prev !== undefined) this.assets.release(prev);
    const created = this.assets.create(value as never);
    if (created.ok) this.sourceAssets.set(sourceHandle, created.value);
  }

  private syncSourceAssetRows(packet: RenderPublication): void {
    const deferredMaterials: { readonly handle: number; readonly value: Asset }[] = [];
    for (const versionRow of packet.assetVersions ?? []) {
      if (!('value' in versionRow) || versionRow.value === undefined) continue;
      if (this.sourceAssets.has(versionRow.handle)) continue;
      if ((versionRow.value as { readonly kind?: string }).kind === 'material') {
        deferredMaterials.push({ handle: versionRow.handle, value: versionRow.value });
      } else {
        this.upsertSourceRow(versionRow.handle, versionRow.value);
      }
    }
    for (const row of packet.assets) {
      if (typeof row.guid === 'string' && row.guid.length > 0) {
        this.guidToSourceHandle.set(row.guid.toLowerCase(), row.handle);
      }
      if ((row.value as { readonly kind?: string }).kind === 'material') {
        deferredMaterials.push({ handle: row.handle, value: row.value as Asset });
      } else {
        this.upsertSourceRow(row.handle, row.value as Asset);
      }
    }
    for (const row of deferredMaterials) {
      this.upsertSourceRow(row.handle, row.value);
    }
  }

  private syncAssets(packet: RenderPublication): void {
    for (const retired of packet.retiredAssets) {
      const local = this.sourceAssets.get(retired);
      if (local !== undefined) {
        this.assets.release(local);
        this.sourceAssets.delete(retired);
      }
    }
    if (packet.programs.length > 0) {
      installPublicationPrograms(this.assets, packet.programs);
    }
    this.syncSourceAssetRows(packet);
    for (const retiredMat of packet.retiredMaterials) {
      const local = this.publishedMaterials.get(retiredMat);
      if (local !== undefined) {
        this.assets.release(local);
        this.publishedMaterials.delete(retiredMat);
      }
    }
    for (const mat of packet.materials) {
      const asset = snapshotToMaterialAsset(mat.value, this.sourceAssets);
      if (asset === undefined) continue;
      const prev = this.publishedMaterials.get(mat.id);
      if (prev !== undefined && this.assets.replace(prev, asset as never).ok) continue;
      if (prev !== undefined) this.assets.release(prev);
      const created = this.assets.create(asset as never);
      if (created.ok) this.publishedMaterials.set(mat.id, created.value);
    }
  }

  private resolveMeshHandle(sourceHandle: number | undefined): AssetHandle | undefined {
    if (sourceHandle === undefined) return undefined;
    const mapped = this.sourceAssets.get(sourceHandle);
    if (mapped !== undefined) return mapped;
    const direct = sourceHandle as AssetHandle;
    return this.assets.read(direct).ok ? direct : undefined;
  }

  private resolveRowInstances(
    entityKey: number,
    tpl: RenderPublication['templates'][number],
    existing: MirroredRow | undefined,
    stagedTransforms: StagedInstanceTransforms | undefined,
  ): RenderPublication['templates'][number]['snapshot']['instances'] {
    const inst = tpl.snapshot.instances;
    if (inst === undefined) return undefined;
    const expectedFloats = inst.instanceCount * INSTANCE_TRANSFORM_FLOATS;
    if (inst.transforms.length === expectedFloats) return inst;
    if (inst.transforms.length !== 0) return inst;
    const reconstructed = this.instanceTransformStore.reconstructForUpsert(
      inst.instanceCount,
      stagedTransforms?.byEntity.get(entityKey),
      stagedTransforms?.floats,
      existing?.instances,
    );
    return reconstructed === undefined ? inst : { ...inst, transforms: reconstructed };
  }

  private syncRowInstancesComponent(
    entity: EntityHandle,
    instances: RenderPublication['templates'][number]['snapshot']['instances'],
  ): void {
    if (instances !== undefined && instances.transforms.length >= 16) {
      if (this.world.hasComponent(entity, Instances)) {
        this.world.set(entity, Instances, { transforms: instances.transforms } as never);
      } else {
        this.world.addComponent(entity, {
          component: Instances,
          data: { transforms: instances.transforms } as never,
        });
      }
      return;
    }
    if (this.world.hasComponent(entity, Instances)) {
      this.world.removeComponent(entity, Instances);
    }
  }

  private syncEntityRow(
    entityKey: number,
    tpl: RenderPublication['templates'][number],
    stagedTransforms: StagedInstanceTransforms | undefined,
  ): void {
    const meshHandle = this.resolveMeshHandle(tpl.snapshot.assetHandle);
    const localMaterials: AssetHandle[] = [];
    for (const id of tpl.snapshot.materials) {
      const m = this.publishedMaterials.get(id);
      if (m !== undefined) localMaterials.push(m);
    }
    const existing = this.entities.get(entityKey);
    const resolvedInstances = this.resolveRowInstances(entityKey, tpl, existing, stagedTransforms);
    if (existing !== undefined && this.world.hasComponent(existing.entity, Transform)) {
      existing.instances = resolvedInstances;
      if (meshHandle !== undefined) {
        this.world.set(existing.entity, MeshFilter, { assetHandle: meshHandle } as never);
      }
      if (localMaterials.length > 0) {
        this.world.set(existing.entity, MeshRenderer, { materials: localMaterials } as never);
      }
      this.syncRowInstancesComponent(existing.entity, resolvedInstances);
      return;
    }
    if (meshHandle === undefined || localMaterials.length === 0) return;
    const spawned = this.world.spawn(
      { component: Transform, data: {} as never },
      { component: GlobalTransform, data: { world: new Float32Array(IDENTITY_MAT4) } as never },
      { component: MeshFilter, data: { assetHandle: meshHandle } as never },
      { component: MeshRenderer, data: { materials: localMaterials } as never },
      ...(tpl.snapshot.authorVisible === false
        ? [{ component: Visibility, data: { state: VisibilityStateValue.hidden } as never }]
        : []),
    );
    if (spawned.ok) {
      this.syncRowInstancesComponent(spawned.value, resolvedInstances);
      this.entities.set(entityKey, {
        entity: spawned.value,
        worldMatrix: new Float32Array(IDENTITY_MAT4),
        instances: resolvedInstances,
      });
    }
  }

  private syncEntities(packet: RenderPublication): void {
    const stagedTransforms =
      packet.instanceTransforms === undefined
        ? undefined
        : stagePublishedInstanceTransforms(packet.instanceTransforms);
    if (packet.baseline) {
      for (const rec of this.entities.values()) this.world.despawn(rec.entity);
      this.entities.clear();
      this.instanceTransformStore.clear();
    }
    for (let i = 0; i < packet.removed.length; i++) {
      const key = packet.removed[i];
      if (key === undefined) continue;
      const rec = this.entities.get(key);
      if (rec !== undefined) {
        this.world.despawn(rec.entity);
        this.entities.delete(key);
      }
      this.instanceTransformStore.delete(key);
    }
    const upsertedKeys = new Set<number>();
    for (let i = 0; i + 1 < packet.upserts.length; i += 2) {
      const entityKey = packet.upserts[i];
      const tplIndex = packet.upserts[i + 1];
      if (entityKey === undefined || tplIndex === undefined) continue;
      const tpl = packet.templates[tplIndex];
      if (tpl !== undefined) {
        upsertedKeys.add(entityKey);
        this.instanceTransformStore.delete(entityKey);
        this.syncEntityRow(entityKey, tpl, stagedTransforms);
      }
    }
    if (stagedTransforms !== undefined) {
      for (const [entityKey, entry] of stagedTransforms.byEntity) {
        if (upsertedKeys.has(entityKey)) continue;
        const rec = this.entities.get(entityKey);
        if (rec?.instances === undefined || rec.instances.instanceCount !== entry.totalCount) {
          continue;
        }
        const nextInstances = this.instanceTransformStore.applyDelta(
          entityKey,
          rec.instances,
          entry,
          stagedTransforms.floats,
        );
        rec.instances = nextInstances;
        this.syncRowInstancesComponent(rec.entity, nextInstances);
      }
    }
    for (let i = 0; i < packet.transformEntities.length; i++) {
      const entityKey = packet.transformEntities[i];
      if (entityKey === undefined) continue;
      const rec = this.entities.get(entityKey);
      if (rec === undefined || !this.world.hasComponent(rec.entity, Transform)) continue;
      rec.worldMatrix.set(packet.transforms.subarray(i * 16, i * 16 + 16));
      this.world.set(rec.entity, Transform, decomposeMat4ToTransform(rec.worldMatrix) as never);
      this.world.set(rec.entity, GlobalTransform, {
        world: new Float32Array(rec.worldMatrix),
      } as never);
    }
  }

  hasPublishedEntity(entityKey: number): boolean {
    return this.entities.has(entityKey);
  }

  lastAcceptedPacket(): RenderPublication | undefined {
    return this.lastPacket;
  }

  bounds(
    identity: { readonly source: string; readonly epoch: number },
    entityKey: number,
  ): RenderSceneBounds | undefined {
    if (
      this.lastIdentity === undefined ||
      this.lastIdentity.source !== identity.source ||
      this.lastIdentity.epoch !== identity.epoch
    ) {
      return undefined;
    }
    const rec = this.entities.get(entityKey);
    if (rec === undefined) return undefined;
    return computeEntityWorldBounds(this.world, rec.entity, this.assets, rec.worldMatrix);
  }

  accept(message: RenderPublicationMessage): Result<World, RenderError> {
    const decoded = decodeRenderPublication(message, this.acceptedMetadata);
    if (!decoded.ok) return err(decoded.error as unknown as RenderError);
    const packet = decoded.value;
    this.acceptedMetadata = packet.metadata;
    this.lastIdentity = { source: packet.source, epoch: packet.epoch };
    this.lastPacket = packet;
    this.syncAssets(packet);
    this.syncEntities(packet);
    if (packet.time !== undefined) {
      syncMirroredWorldTime(this.world, packet.time);
    }
    if (packet.metadata.lightFunctionAtlasSettings !== undefined) {
      setLightFunctionAtlasSettings(this.world, packet.metadata.lightFunctionAtlasSettings);
    }
    this.cameraEntity = syncPublishedCamera(this.world, this.cameraEntity, packet.metadata);
    this.lightEntities = syncPublishedLights(
      this.world,
      this.lightEntities,
      packet.metadata,
      this.sourceAssets,
    );
    return ok(this.world);
  }

  dispose(): void {
    for (const h of this.sourceAssets.values()) this.assets.release(h);
    for (const h of this.publishedMaterials.values()) this.assets.release(h);
    this.sourceAssets.clear();
    this.guidToSourceHandle.clear();
    this.publishedMaterials.clear();
    this.entities.clear();
    this.instanceTransformStore.clear();
    this.lightEntities = [];
    this.acceptedMetadata = undefined;
    this.lastIdentity = undefined;
    this.lastPacket = undefined;
    this.cameraEntity = undefined;
    this.assets.dispose();
  }
}
