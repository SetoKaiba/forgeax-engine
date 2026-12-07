// Entity, material, skinning, instancing, and camera-effect mirror helpers for
// `createKernelPublishedRendererAdapter` so split Render Worker `RenderPublication`
// frames preserve full ECS scene semantics onto `KernelRenderHost`.

import type { EntityHandle, World } from '@forgeax/engine-ecs';
import {
  AmbientOcclusion,
  Instances,
  Layer,
  Materials,
  ScreenSpaceReflection,
  ShadowParticipation,
  Visibility,
  VisibilityStateValue,
} from '@forgeax/engine-render';
import { SpriteInstances, SpriteRegionOverride } from '@forgeax/engine-render/authoring';
import type { RenderPublication } from '@forgeax/engine-render/internal';
import { Skin } from '@forgeax/engine-skinning';
import type { Asset, AssetHandle, MaterialAsset } from '@forgeax/engine-types';
import { extractPublishedOpticalFields } from './worker-published-env-sync';

export type PublishedEntitySnapshot = RenderPublication['templates'][number]['snapshot'];
export type PublishedCameraMetadata = RenderPublication['metadata']['cameras'][number];
export type LocalTextureResolver = (sourceHandle: unknown) => AssetHandle | undefined;

export interface ResolvedSkinComponentData {
  readonly skeleton: AssetHandle;
  readonly joints: readonly EntityHandle[];
  readonly affinePoint: boolean;
}

export type SkinBindingResolver = (
  binding: NonNullable<PublishedEntitySnapshot['skinBinding']>,
) => ResolvedSkinComponentData | undefined;

function readNumericSequence(value: unknown): ArrayLike<number> | undefined {
  if (Array.isArray(value)) return value as ArrayLike<number>;
  if (ArrayBuffer.isView(value) && 'length' in value) {
    return value as unknown as ArrayLike<number>;
  }
  return undefined;
}

function toColorTuple(
  value: unknown,
  fallback: readonly [number, number, number, number],
  opacity?: unknown,
): [number, number, number, number] {
  const seq = readNumericSequence(value);
  if (seq === undefined || seq.length < 3) {
    return [fallback[0], fallback[1], fallback[2], fallback[3]];
  }
  const alpha =
    seq.length >= 4 ? (seq[3] ?? fallback[3]) : typeof opacity === 'number' ? opacity : fallback[3];
  return [seq[0] ?? fallback[0], seq[1] ?? fallback[1], seq[2] ?? fallback[2], alpha];
}

function toVec3Tuple(
  value: unknown,
  fallback: readonly [number, number, number],
): [number, number, number] {
  const seq = readNumericSequence(value);
  if (seq === undefined || seq.length < 3) return [fallback[0], fallback[1], fallback[2]];
  return [seq[0] ?? fallback[0], seq[1] ?? fallback[1], seq[2] ?? fallback[2]];
}

function isUnlitMaterialSnapshot(snapshot: Record<string, unknown>): boolean {
  if (
    snapshot.type === 'unlit' ||
    snapshot.surfaceModel === 'unlit' ||
    (typeof snapshot.materialShaderId === 'string' && snapshot.materialShaderId.includes('unlit'))
  ) {
    return true;
  }
  const passes = snapshot.passes;
  if (!Array.isArray(passes)) return false;
  for (const pass of passes) {
    if (typeof pass !== 'object' || pass === null) continue;
    const program = (pass as { readonly program?: { readonly module?: unknown } }).program;
    if (typeof program?.module === 'string' && program.module.includes('unlit')) return true;
  }
  return false;
}

function resolveSnapshotTextureField(
  snapshot: Record<string, unknown>,
  field: string,
  resolveTexture?: LocalTextureResolver,
): AssetHandle | undefined {
  if (resolveTexture === undefined) return undefined;
  let raw = snapshot[field];
  if (raw === undefined && snapshot.textureHandles instanceof Map) {
    raw = snapshot.textureHandles.get(field);
  }
  return resolveTexture(raw);
}

export function hasUnmappedEmissiveTexture(
  snapshot: Record<string, unknown>,
  resolveTexture?: LocalTextureResolver,
): boolean {
  const raw =
    snapshot.emissiveTexture ??
    (snapshot.textureHandles instanceof Map
      ? snapshot.textureHandles.get('emissiveTexture')
      : undefined);
  return raw !== undefined && resolveTexture?.(raw) === undefined;
}

function buildFallbackMaterialAsset(
  s: Record<string, unknown>,
  resolveTexture?: LocalTextureResolver,
): MaterialAsset {
  const baseColor = toColorTuple(s.baseColor, [1, 1, 1, 1], s.opacity);
  const baseColorTexture = resolveSnapshotTextureField(s, 'baseColorTexture', resolveTexture);
  const renderState = s.renderState as { readonly cullMode?: unknown } | undefined;
  const doubleSided = s.doubleSided === true || renderState?.cullMode === 'none';
  if (isUnlitMaterialSnapshot(s)) {
    return Materials.unlit(baseColor, {
      ...(baseColorTexture === undefined ? {} : { baseColorTexture }),
      ...(doubleSided ? { doubleSided: true } : {}),
    }) as unknown as MaterialAsset;
  }
  const emissiveTexture = resolveSnapshotTextureField(s, 'emissiveTexture', resolveTexture);
  const normalTexture = resolveSnapshotTextureField(s, 'normalTexture', resolveTexture);
  const metallicRoughnessTexture = resolveSnapshotTextureField(
    s,
    'metallicRoughnessTexture',
    resolveTexture,
  );
  const occlusionTexture = resolveSnapshotTextureField(s, 'occlusionTexture', resolveTexture);
  const emissive = hasUnmappedEmissiveTexture(s, resolveTexture)
    ? ([0, 0, 0] as [number, number, number])
    : toVec3Tuple(s.emissive, [0, 0, 0]);
  return Materials.standard({
    baseColor,
    metallic: typeof s.metallic === 'number' ? s.metallic : 0,
    roughness: typeof s.roughness === 'number' ? s.roughness : 0.5,
    emissive,
    ...(typeof s.emissiveIntensity === 'number' ? { emissiveIntensity: s.emissiveIntensity } : {}),
    ...(typeof s.occlusionStrength === 'number' ? { occlusionStrength: s.occlusionStrength } : {}),
    ...extractPublishedOpticalFields(s, toVec3Tuple),
    ...(baseColorTexture === undefined ? {} : { baseColorTexture }),
    ...(normalTexture === undefined ? {} : { normalTexture }),
    ...(metallicRoughnessTexture === undefined ? {} : { metallicRoughnessTexture }),
    ...(occlusionTexture === undefined ? {} : { occlusionTexture }),
    ...(emissiveTexture === undefined ? {} : { emissiveTexture }),
    ...(doubleSided ? { doubleSided: true } : {}),
  }) as unknown as MaterialAsset;
}

/**
 * Strips cook-only projection fields (`staticSwitches`, `parent`, cooked-only `planarReflection`
 * parameter declarations) so a `MaterialAsset` transferred across the Worker boundary can be
 * registered into the mirror `AssetRegistry` without requiring a local cook projection while
 * preserving its full `passes`, `moduleSlots.surface`, `parameters`, `values`, and `renderState`.
 */
export function sanitizePublishedMaterialForMirror(asset: MaterialAsset): MaterialAsset {
  const mat = asset as unknown as Record<string, unknown>;
  const rawSwitches = mat.staticSwitches as
    | { readonly alphaClipping?: boolean | undefined }
    | undefined;
  const rawParams = mat.parameters as readonly { readonly name: string }[] | undefined;
  const hasCookedOnlyParam = rawParams?.some((p) => p.name === 'planarReflection') === true;
  if (rawSwitches === undefined && mat.parent === undefined && !hasCookedOnlyParam) {
    return asset;
  }
  const { staticSwitches: _droppedSwitches, parent: _droppedParent, ...rest } = mat;
  const nextParams = hasCookedOnlyParam
    ? rawParams.filter((p) => p.name !== 'planarReflection')
    : rawParams;
  const rawValues = mat.values as Record<string, unknown> | undefined;
  const needAlphaMode =
    rawSwitches?.alphaClipping === true &&
    (rawValues === undefined || rawValues.alphaMode === undefined);
  return {
    ...rest,
    ...(nextParams === undefined ? {} : { parameters: nextParams }),
    ...(needAlphaMode ? { values: { ...rawValues, alphaMode: 1 } } : {}),
  } as unknown as MaterialAsset;
}

/**
 * Resolves a published material row onto a mirror `MaterialAsset`, preserving full authored
 * `MaterialAsset` payloads (`surfaceModule`, `parameters`, `values`, `passes`, `renderState`)
 * whenever the source material asset is resident, and falling back to snapshot synthesis otherwise.
 */
export function resolvePublishedMaterialAsset(
  snapshot: unknown,
  sourceAssetValues: ReadonlyMap<number, Asset>,
  resolveTexture?: LocalTextureResolver,
): { readonly asset: MaterialAsset; readonly sourceHandle: number | undefined } | undefined {
  if (typeof snapshot !== 'object' || snapshot === null) return undefined;
  const s = snapshot as Record<string, unknown>;
  const sourceHandle = typeof s.materialHandle === 'number' ? s.materialHandle : undefined;
  if (sourceHandle !== undefined) {
    const sourceAsset = sourceAssetValues.get(sourceHandle);
    if (sourceAsset !== undefined && sourceAsset.kind === 'material') {
      const sanitized = sanitizePublishedMaterialForMirror(sourceAsset as unknown as MaterialAsset);
      if (hasUnmappedEmissiveTexture(s, resolveTexture) && sanitized.values !== undefined) {
        return {
          asset: {
            ...sanitized,
            values: { ...sanitized.values, emissive: [0, 0, 0] },
          } as unknown as MaterialAsset,
          sourceHandle,
        };
      }
      return { asset: sanitized, sourceHandle };
    }
  }
  return { asset: buildFallbackMaterialAsset(s, resolveTexture), sourceHandle };
}

export function extractPublishedEntityMaterialIds(snapshot: PublishedEntitySnapshot): number[] {
  const ids: number[] = [];
  const overrides = snapshot.materialOverrides;
  for (let i = 0; i < snapshot.materials.length; i++) {
    const overrideId = overrides?.[i];
    const id = overrideId !== undefined && overrideId > 0 ? overrideId : snapshot.materials[i];
    if (id !== undefined) ids.push(id);
  }
  if (ids.length === 0 && typeof snapshot.material === 'number') {
    ids.push(snapshot.material);
  }
  return ids;
}

export function resolvePublishedEntityMaterials(
  snapshot: PublishedEntitySnapshot,
  publishedMaterialHandles: ReadonlyMap<number, AssetHandle>,
  ensureFallbackMaterial: () => AssetHandle | undefined,
): AssetHandle[] {
  const localMaterials: AssetHandle[] = [];
  const ids = extractPublishedEntityMaterialIds(snapshot);
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (id === undefined) continue;
    const localMat = publishedMaterialHandles.get(id);
    if (localMat !== undefined) localMaterials.push(localMat);
  }
  if (localMaterials.length === 0) {
    const fallback = ensureFallbackMaterial();
    if (fallback !== undefined) localMaterials.push(fallback);
  }
  return localMaterials;
}

export function buildPublishedMeshRendererData(
  snapshot: PublishedEntitySnapshot,
  localMaterials: readonly AssetHandle[],
): Record<string, unknown> {
  return {
    materials: localMaterials,
    ...(snapshot.renderLayers === undefined ? {} : { renderLayers: snapshot.renderLayers }),
    ...(snapshot.lightingChannels === undefined
      ? {}
      : { lightingChannels: snapshot.lightingChannels }),
  };
}

function syncOptionalComponent(
  world: World,
  entity: EntityHandle,
  component: Parameters<World['hasComponent']>[1],
  data: Record<string, unknown> | undefined,
): void {
  if (data !== undefined) {
    if (world.hasComponent(entity, component)) {
      world.set(entity, component, data as never);
    } else {
      world.addComponent(entity, { component, data: data as never });
    }
    return;
  }
  if (world.hasComponent(entity, component)) {
    world.removeComponent(entity, component);
  }
}

export function syncPublishedEntityAuxComponents(
  world: World,
  entity: EntityHandle,
  snapshot: PublishedEntitySnapshot,
  resolveSkin: SkinBindingResolver,
  resolvedInstances?: PublishedEntitySnapshot['instances'],
): void {
  const visState =
    snapshot.authorVisible === false ? VisibilityStateValue.hidden : VisibilityStateValue.visible;
  syncOptionalComponent(world, entity, Visibility, { state: visState });

  const inst = resolvedInstances ?? snapshot.instances;
  syncOptionalComponent(
    world,
    entity,
    Instances,
    inst !== undefined && inst.transforms.length >= 16
      ? { transforms: inst.transforms }
      : undefined,
  );

  const spriteInst = snapshot.spriteInstances;
  syncOptionalComponent(
    world,
    entity,
    SpriteInstances,
    spriteInst !== undefined && spriteInst.transforms.length >= 16 && spriteInst.regions.length >= 4
      ? { transforms: spriteInst.transforms, regions: spriteInst.regions }
      : undefined,
  );

  syncOptionalComponent(
    world,
    entity,
    SpriteRegionOverride,
    snapshot.spriteRegion !== undefined
      ? { region: new Float32Array(snapshot.spriteRegion) }
      : undefined,
  );

  const hasCustomShadow =
    snapshot.shadowCaster === false ||
    snapshot.shadowReceiver === false ||
    snapshot.shadowChannels !== undefined;
  syncOptionalComponent(
    world,
    entity,
    ShadowParticipation,
    hasCustomShadow
      ? {
          cast: snapshot.shadowCaster !== false,
          receive: snapshot.shadowReceiver !== false,
          ...(snapshot.shadowChannels === undefined ? {} : { channels: snapshot.shadowChannels }),
        }
      : undefined,
  );

  syncOptionalComponent(
    world,
    entity,
    Layer,
    typeof snapshot.layer === 'number' ? { value: snapshot.layer } : undefined,
  );

  const skinData =
    snapshot.skinBinding !== undefined ? resolveSkin(snapshot.skinBinding) : undefined;
  syncOptionalComponent(
    world,
    entity,
    Skin,
    skinData === undefined
      ? undefined
      : {
          skeleton: skinData.skeleton,
          joints: skinData.joints,
          affinePoint: skinData.affinePoint,
        },
  );
}

export function syncPublishedCameraEffects(
  world: World,
  cameraEntity: EntityHandle,
  cam: PublishedCameraMetadata,
): void {
  syncOptionalComponent(
    world,
    cameraEntity,
    AmbientOcclusion,
    cam.ambientOcclusion === undefined
      ? undefined
      : ({ ...cam.ambientOcclusion } as Record<string, unknown>),
  );
  syncOptionalComponent(
    world,
    cameraEntity,
    ScreenSpaceReflection,
    cam.screenSpaceReflection === undefined
      ? undefined
      : ({ ...cam.screenSpaceReflection } as Record<string, unknown>),
  );
}
