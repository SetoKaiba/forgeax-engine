// Environment (Atmosphere, Skylight, SkyboxBackground, Fog) and Transform decomposition helpers
// for `createKernelPublishedRendererAdapter` so split Render Worker `RenderPublication` frames
// preserve authored environment passes and world transforms across `propagateTransforms`.

import type { EntityHandle, World } from '@forgeax/engine-ecs';
import {
  Atmosphere,
  DirectionalLight,
  Fog,
  FogModeValue,
  LIGHT_FUNCTION_UV_MODE_VALUE,
  LightFunction,
  PointLight,
  RectAreaLight,
  SkyboxBackground,
  Skylight,
  SpotLight,
} from '@forgeax/engine-render';
import type { RenderPublication } from '@forgeax/engine-render/internal';
import { Transform } from '@forgeax/engine-scene';
import type { Asset, AssetHandle } from '@forgeax/engine-types';

type RenderPublicationMetadata = RenderPublication['metadata'];

function mat3ToQuat(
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

export function decomposeWorldMat4(m: ArrayLike<number>): {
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
  return {
    pos: [m[12] ?? 0, m[13] ?? 0, m[14] ?? 0],
    quat: mat3ToQuat(
      invX !== 0 ? m00 * invX : 1,
      m01 * invX,
      m02 * invX,
      m10 * invY,
      invY !== 0 ? m11 * invY : 1,
      m12 * invY,
      m20 * invZ,
      m21 * invZ,
      invZ !== 0 ? m22 * invZ : 1,
    ),
    scale: [sx, sy, sz],
  };
}

function resolveMappedEquirect(
  handle: number | undefined,
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
): AssetHandle | undefined {
  if (handle === undefined || handle <= 0) return undefined;
  return sourceAssetHandles.get(handle);
}

export function publishedEnvironmentSignature(
  metadata: RenderPublicationMetadata,
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
): string {
  const parts: string[] = [];
  const sky = metadata.skylight;
  if (sky !== undefined) {
    const eq = resolveMappedEquirect(sky.equirectHandle, sourceAssetHandles) ?? 0;
    const gc = sky.groundColor?.join(',') ?? '';
    const amb = sky.ambientIrradiance?.join(',') ?? '';
    parts.push(
      `sky:${sky.color[0]},${sky.color[1]},${sky.color[2]}:${gc}:${amb}:${sky.intensity}:${Number(eq)}`,
    );
  }
  const env = metadata.environment;
  if (env !== undefined) {
    parts.push(`env:${env.source.kind}:${env.environmentSignature}`);
  }
  const sb = metadata.skybox;
  if (sb !== undefined) {
    const eq = resolveMappedEquirect(sb.equirectHandle, sourceAssetHandles) ?? 0;
    parts.push(`sb:${sb.mode}:${Number(eq)}:${sb.rotation.join(',')}`);
  }
  const fog = metadata.fog;
  if (fog !== undefined) {
    parts.push(
      `fog:${fog.mode ?? ''}:${fog.color.join(',')}:${fog.density}:${fog.heightFalloff}:${fog.near}:${fog.far}:${fog.maxOpacity}:${fog.skyOpacity}`,
    );
  }
  return parts.join('|');
}

function spawnPublishedSkylight(
  world: World,
  sky: NonNullable<RenderPublicationMetadata['skylight']>,
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  const equirect = resolveMappedEquirect(sky.equirectHandle, sourceAssetHandles);
  const spawned = world.spawn({
    component: Skylight,
    data: {
      color: [sky.color[0] ?? 1, sky.color[1] ?? 1, sky.color[2] ?? 1],
      intensity: sky.intensity,
      ...(sky.groundColor === undefined
        ? {}
        : {
            groundColor: [
              sky.groundColor[0] ?? 0,
              sky.groundColor[1] ?? 0,
              sky.groundColor[2] ?? 0,
            ],
          }),
      ...(sky.ambientIrradiance === undefined
        ? {}
        : {
            ambientIrradiance: [
              sky.ambientIrradiance[0] ?? 0,
              sky.ambientIrradiance[1] ?? 0,
              sky.ambientIrradiance[2] ?? 0,
            ],
          }),
      ...(equirect === undefined ? {} : { equirect }),
      ...(sky.rotation === undefined ? {} : { rotation: [...sky.rotation] }),
    } as never,
  });
  if (spawned.ok) out.push(spawned.value);
}

function spawnPublishedAtmosphere(
  world: World,
  envSrc: Extract<
    NonNullable<RenderPublicationMetadata['environment']>['source'],
    { readonly kind: 'atmosphere' }
  >,
  out: EntityHandle[],
): void {
  const a = envSrc.atmosphere;
  const spawned = world.spawn(
    {
      component: Transform,
      data: { pos: [...a.groundOrigin] } as never,
    },
    {
      component: Atmosphere,
      data: {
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
        ...(typeof a.transmittanceMinLightElevationDegrees === 'number'
          ? { transmittanceMinLightElevationDegrees: a.transmittanceMinLightElevationDegrees }
          : {}),
        sunAngularRadius: a.sunAngularRadius,
        aerialPerspectiveStart: a.aerialPerspectiveStart,
        aerialPerspectiveDistanceScale: a.aerialPerspectiveDistanceScale,
        ...(a.aerialPerspectiveShadows === false ? { aerialPerspectiveShadows: false } : {}),
        ...(a.aerialPerspectiveFarShadowOnly === true
          ? { aerialPerspectiveFarShadowOnly: true }
          : {}),
        ...(typeof a.skyCaptureMinAngleDeg === 'number' && a.skyCaptureMinAngleDeg > 0
          ? { skyCaptureMinAngleDeg: a.skyCaptureMinAngleDeg }
          : {}),
        ...(typeof a.skyCaptureMaxDeferSeconds === 'number' && a.skyCaptureMaxDeferSeconds > 0
          ? { skyCaptureMaxDeferSeconds: a.skyCaptureMaxDeferSeconds }
          : {}),
        ...(a.cullSunShadowBelowHorizon === true ? { cullSunShadowBelowHorizon: true } : {}),
      } as never,
    },
  );
  if (spawned.ok) out.push(spawned.value);
}

function spawnPublishedFog(
  world: World,
  fog: NonNullable<RenderPublicationMetadata['fog']>,
  out: EntityHandle[],
): void {
  if (fog.mode === undefined) return;
  const modeValue = FogModeValue[fog.mode];
  if (modeValue === undefined) return;
  const spawned = world.spawn({
    component: Fog,
    data: {
      color: [fog.color[0] ?? 0, fog.color[1] ?? 0, fog.color[2] ?? 0],
      density: fog.density,
      heightFalloff: fog.heightFalloff,
      maxOpacity: fog.maxOpacity,
      mode: modeValue,
      near: fog.near,
      far: fog.far,
      skyOpacity: fog.skyOpacity,
      ...(typeof fog.sunScatter === 'number' ? { sunScatter: fog.sunScatter } : {}),
    } as never,
  });
  if (spawned.ok) out.push(spawned.value);
}

export function spawnPublishedEnvironmentEntities(
  world: World,
  metadata: RenderPublicationMetadata,
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  if (metadata.skylight !== undefined) {
    spawnPublishedSkylight(world, metadata.skylight, sourceAssetHandles, out);
  }
  const envSrc = metadata.environment?.source;
  if (envSrc?.kind === 'atmosphere') {
    spawnPublishedAtmosphere(world, envSrc, out);
  }
  const sb = metadata.skybox;
  if (sb !== undefined) {
    const equirect = resolveMappedEquirect(sb.equirectHandle, sourceAssetHandles);
    if (equirect !== undefined) {
      const spawned = world.spawn({
        component: SkyboxBackground,
        data: { equirect, mode: sb.mode, rotation: [...sb.rotation] } as never,
      });
      if (spawned.ok) out.push(spawned.value);
    }
  }
  if (metadata.fog !== undefined) {
    spawnPublishedFog(world, metadata.fog, out);
  }
}

type PublishedLightFn = NonNullable<
  RenderPublicationMetadata['lights']['point'][number]['lightFunction']
>;

function buildWorkerLightFnEntry(
  lf: PublishedLightFn | undefined,
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
): { readonly component: typeof LightFunction; readonly data: never } | undefined {
  if (lf === undefined) return undefined;
  const material = sourceAssetHandles.get(lf.materialHandle);
  if (material === undefined) return undefined;
  return {
    component: LightFunction,
    data: {
      material,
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

function lightFnSig(
  lf: PublishedLightFn | undefined,
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
): string {
  if (lf === undefined) return '';
  const m = Number(sourceAssetHandles.get(lf.materialHandle) ?? 0);
  return `lf:${m}:${lf.scale.join(',')}:${lf.fadeDistance}:${lf.disabledBrightness}:${lf.uvMode}:${lf.anchor.join(',')}:${lf.rollDeg}:${lf.rectConeAngleDeg ?? ''}`;
}

export function publishedLightsSignature(
  metadata: RenderPublicationMetadata,
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
): string {
  const parts: string[] = [];
  const dirs = [
    ...(metadata.lights.directional === undefined ? [] : [metadata.lights.directional]),
    ...(metadata.lights.additionalDirectional ?? []),
  ];
  for (const [idx, d] of dirs.entries()) {
    const csm = idx === 0 && metadata.lights.directionalCsmConfig !== undefined ? 1 : 0;
    parts.push(
      `d${idx}:${d.direction.join(',')}:${d.color.join(',')}:${d.intensity}:${csm}:${lightFnSig(d.lightFunction, sourceAssetHandles)}`,
    );
  }
  for (const pt of metadata.lights.point) {
    const ies = Number(resolveMappedEquirect(pt.iesProfileHandle, sourceAssetHandles) ?? 0);
    parts.push(
      `p:${pt.position.join(',')}:${pt.color.join(',')}:${pt.intensity}:${pt.invRangeSquared}:${pt.decay ?? 2}:${ies}:${lightFnSig(pt.lightFunction, sourceAssetHandles)}`,
    );
  }
  for (const sp of metadata.lights.spot) {
    const ies = Number(resolveMappedEquirect(sp.iesProfileHandle, sourceAssetHandles) ?? 0);
    const ck = Number(resolveMappedEquirect(sp.cookieHandle, sourceAssetHandles) ?? 0);
    parts.push(
      `s:${sp.position.join(',')}:${sp.direction.join(',')}:${sp.color.join(',')}:${sp.intensity}:${sp.invRangeSquared}:${sp.cosInner}:${sp.cosOuter}:${sp.rollDeg ?? 0}:${sp.decay ?? 2}:${ies}:${ck}:${lightFnSig(sp.lightFunction, sourceAssetHandles)}`,
    );
  }
  for (const rl of metadata.lights.rect ?? []) {
    const ies = Number(resolveMappedEquirect(rl.iesProfileHandle, sourceAssetHandles) ?? 0);
    const st = Number(resolveMappedEquirect(rl.sourceTextureHandle, sourceAssetHandles) ?? 0);
    parts.push(
      `r:${rl.position.join(',')}:${rl.axisX.join(',')}:${rl.axisY.join(',')}:${rl.color.join(',')}:${rl.intensity}:${rl.halfWidth}:${rl.halfHeight}:${rl.invRangeSquared}:${ies}:${st}:${lightFnSig(rl.lightFunction, sourceAssetHandles)}`,
    );
  }
  const envSig = publishedEnvironmentSignature(metadata, sourceAssetHandles);
  if (envSig.length > 0) parts.push(envSig);
  return parts.join('|');
}

function unscalePublishedLightColor(
  color: ArrayLike<number>,
  intensity: number,
): [number, number, number] {
  if (intensity > 0) {
    return [(color[0] ?? 1) / intensity, (color[1] ?? 1) / intensity, (color[2] ?? 1) / intensity];
  }
  return [color[0] ?? 1, color[1] ?? 1, color[2] ?? 1];
}

function spawnWorkerDirectionalLights(
  world: World,
  lights: RenderPublicationMetadata['lights'],
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  const dirs = [
    ...(lights.directional === undefined ? [] : [lights.directional]),
    ...(lights.additionalDirectional ?? []),
  ];
  const csm = lights.directionalCsmConfig;
  for (const [idx, d] of dirs.entries()) {
    const lf = buildWorkerLightFnEntry(d.lightFunction, sourceAssetHandles);
    const isPrimaryShadow = idx === 0 && csm !== undefined;
    const spawned = world.spawn(
      { component: Transform, data: {} as never },
      {
        component: DirectionalLight,
        data: {
          direction: d.direction,
          color: unscalePublishedLightColor(d.color, d.intensity),
          intensity: d.intensity,
          castShadow: isPrimaryShadow,
          ...(d.lightingChannels === undefined ? {} : { lightingChannels: d.lightingChannels }),
          ...(isPrimaryShadow
            ? {
                cascadeCount: csm.cascadeCount,
                mapSize: csm.mapSize,
                shadowDistance: csm.shadowDistance,
                ...(typeof lights.normalBias === 'number' ? { normalBias: lights.normalBias } : {}),
                ...(typeof csm.shadowFilter === 'number' ? { shadowFilter: csm.shadowFilter } : {}),
              }
            : {}),
        } as never,
      },
      ...(lf === undefined ? [] : [lf]),
    );
    if (spawned.ok) out.push(spawned.value);
  }
}

function spawnWorkerPointLights(
  world: World,
  lights: RenderPublicationMetadata['lights'],
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  for (const pt of lights.point) {
    const range = pt.invRangeSquared > 0 ? 1 / Math.sqrt(pt.invRangeSquared) : 100;
    const ies = resolveMappedEquirect(pt.iesProfileHandle, sourceAssetHandles);
    const lf = buildWorkerLightFnEntry(pt.lightFunction, sourceAssetHandles);
    const spawned = world.spawn(
      { component: Transform, data: { pos: pt.position } as never },
      {
        component: PointLight,
        data: {
          color: unscalePublishedLightColor(pt.color, pt.intensity),
          intensity: pt.intensity,
          range,
          decay: pt.decay ?? 2,
          ...(pt.lightingChannels === undefined ? {} : { lightingChannels: pt.lightingChannels }),
          ...(ies === undefined ? {} : { iesProfile: ies }),
        } as never,
      },
      ...(lf === undefined ? [] : [lf]),
    );
    if (spawned.ok) out.push(spawned.value);
  }
}

function spawnWorkerSpotLights(
  world: World,
  lights: RenderPublicationMetadata['lights'],
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  const radToDeg = 180 / Math.PI;
  for (const sp of lights.spot) {
    const range = sp.invRangeSquared > 0 ? 1 / Math.sqrt(sp.invRangeSquared) : 100;
    const innerDeg = Math.acos(Math.max(-1, Math.min(1, sp.cosInner))) * radToDeg * 2;
    const outerDeg = Math.acos(Math.max(-1, Math.min(1, sp.cosOuter))) * radToDeg * 2;
    const ies = resolveMappedEquirect(sp.iesProfileHandle, sourceAssetHandles);
    const cookie = resolveMappedEquirect(sp.cookieHandle, sourceAssetHandles);
    const lf = buildWorkerLightFnEntry(sp.lightFunction, sourceAssetHandles);
    const spawned = world.spawn(
      { component: Transform, data: { pos: sp.position } as never },
      {
        component: SpotLight,
        data: {
          direction: sp.direction,
          color: unscalePublishedLightColor(sp.color, sp.intensity),
          intensity: sp.intensity,
          range,
          decay: sp.decay ?? 2,
          innerConeDeg: Math.min(innerDeg, outerDeg),
          outerConeDeg: outerDeg,
          ...(sp.lightingChannels === undefined ? {} : { lightingChannels: sp.lightingChannels }),
          ...(typeof sp.rollDeg === 'number' ? { rollDeg: sp.rollDeg } : {}),
          ...(ies === undefined ? {} : { iesProfile: ies }),
          ...(cookie === undefined ? {} : { cookie }),
        } as never,
      },
      ...(lf === undefined ? [] : [lf]),
    );
    if (spawned.ok) out.push(spawned.value);
  }
}

function rectAxesToQuat(
  ax: ArrayLike<number>,
  ay: ArrayLike<number>,
): [number, number, number, number] {
  const x0 = Number(ax[0]);
  const x1 = Number(ax[1]);
  const x2 = Number(ax[2]);
  const y0 = Number(ay[0]);
  const y1 = Number(ay[1]);
  const y2 = Number(ay[2]);
  return mat3ToQuat(
    x0,
    x1,
    x2,
    y0,
    y1,
    y2,
    x1 * y2 - x2 * y1,
    x2 * y0 - x0 * y2,
    x0 * y1 - x1 * y0,
  );
}

function spawnWorkerRectLights(
  world: World,
  lights: RenderPublicationMetadata['lights'],
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
  out: EntityHandle[],
): void {
  for (const rl of lights.rect ?? []) {
    const range = rl.invRangeSquared > 0 ? 1 / Math.sqrt(rl.invRangeSquared) : 100;
    const quat = rectAxesToQuat(rl.axisX, rl.axisY);
    const ies = resolveMappedEquirect(rl.iesProfileHandle, sourceAssetHandles);
    const srcTex = resolveMappedEquirect(rl.sourceTextureHandle, sourceAssetHandles);
    const lf = buildWorkerLightFnEntry(rl.lightFunction, sourceAssetHandles);
    const spawned = world.spawn(
      { component: Transform, data: { pos: rl.position, quat } as never },
      {
        component: RectAreaLight,
        data: {
          color: unscalePublishedLightColor(rl.color, rl.intensity),
          intensity: rl.intensity,
          width: Math.max(1e-4, rl.halfWidth * 2),
          height: Math.max(1e-4, rl.halfHeight * 2),
          range,
          ...(rl.lightingChannels === undefined ? {} : { lightingChannels: rl.lightingChannels }),
          ...(ies === undefined ? {} : { iesProfile: ies }),
          ...(srcTex === undefined ? {} : { sourceTexture: srcTex }),
        } as never,
      },
      ...(lf === undefined ? [] : [lf]),
    );
    if (spawned.ok) out.push(spawned.value);
  }
}

export function replacePublishedLights(
  world: World,
  previous: EntityHandle[],
  metadata: RenderPublicationMetadata,
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
): EntityHandle[] {
  for (const entity of previous) world.despawn(entity);
  const next: EntityHandle[] = [];
  spawnWorkerDirectionalLights(world, metadata.lights, sourceAssetHandles, next);
  spawnWorkerPointLights(world, metadata.lights, sourceAssetHandles, next);
  spawnWorkerSpotLights(world, metadata.lights, sourceAssetHandles, next);
  spawnWorkerRectLights(world, metadata.lights, sourceAssetHandles, next);
  spawnPublishedEnvironmentEntities(world, metadata, sourceAssetHandles, next);
  return next;
}

function isMaterialHandleParameter(
  key: string,
  parameters: readonly { readonly name: string; readonly type: string }[] | undefined,
): boolean {
  if (parameters !== undefined) {
    for (let i = 0; i < parameters.length; i++) {
      const p = parameters[i];
      if (p?.name === key) {
        return p.type.startsWith('texture') || p.type === 'sampler';
      }
    }
  }
  return (
    key === 'texture' || key === 'sampler' || key.endsWith('Texture') || key.endsWith('Sampler')
  );
}

export function remapPublishedMaterialHandles(
  asset: Asset,
  sourceAssetHandles: ReadonlyMap<number, AssetHandle>,
): Asset {
  if (asset.kind !== 'material' || asset.values === undefined) return asset;
  const parameters = (
    asset as { readonly parameters?: readonly { readonly name: string; readonly type: string }[] }
  ).parameters;
  let changed = false;
  const nextValues: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(asset.values)) {
    if (typeof v === 'number' && v > 0 && isMaterialHandleParameter(k, parameters)) {
      const mapped = sourceAssetHandles.get(v);
      if (mapped !== undefined && mapped !== v) {
        nextValues[k] = mapped;
        changed = true;
        continue;
      }
    } else if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
      const rec = v as { readonly texture?: unknown; readonly sampler?: unknown };
      const mappedTex =
        typeof rec.texture === 'number' ? sourceAssetHandles.get(rec.texture) : undefined;
      const mappedSmp =
        typeof rec.sampler === 'number' ? sourceAssetHandles.get(rec.sampler) : undefined;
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

export function extractPublishedOpticalFields(
  s: Record<string, unknown>,
  toVec3: (v: unknown, fallback: [number, number, number]) => [number, number, number],
): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (typeof s.transmission === 'number' && s.transmission > 0) out.transmission = s.transmission;
  if (typeof s.ior === 'number') out.ior = s.ior;
  if (typeof s.thickness === 'number') out.thickness = s.thickness;
  if (typeof s.attenuationDistance === 'number') out.attenuationDistance = s.attenuationDistance;
  if (s.attenuationColor !== undefined) {
    out.attenuationColor = toVec3(s.attenuationColor, [1, 1, 1]);
  }
  return out;
}
