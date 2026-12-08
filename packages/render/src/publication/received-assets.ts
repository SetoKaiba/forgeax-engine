// Assets a publication receiver registers in its own registry. A received value still names its
// dependencies by the source's handles; they are rewritten to this side's handles by the field
// that holds them, never by numeric coincidence.

import type { AssetRegistry } from '@forgeax/engine-assets-runtime';
import type { World } from '@forgeax/engine-ecs';
import {
  type Asset,
  type AssetHandle,
  err,
  isMaterialTextureParameterType,
  type MaterialAsset,
  type MeshAsset,
  ok,
  type Result,
  type TerrainAsset,
} from '@forgeax/engine-types';
import {
  ACTIVE_CAMERA_KEY,
  type ActiveCamera,
  getActiveCamera,
  setActiveCamera,
} from '../systems/active-camera';
import { isRenderTextureSourceToken, renderTextureSourceKey } from '../textures/source-token';
import {
  type PreparedAssetPatch,
  type PublishedAssetPatch,
  prepareAssetPatch,
} from './asset-patch';
import { RenderPublicationError } from './contract';

type LocalHandles = ReadonlyMap<number, AssetHandle>;

/**
 * This side's texture source for a render-target source of the publisher, by
 * `renderTextureSourceKey`; `undefined` when this side holds no such target.
 */
export type ReceivedTargetSources = (key: string) => unknown | undefined;

/** The key of a value that samples a render target of the publisher. */
function targetSourceKey(value: Record<string, unknown>): string | undefined {
  const source = value.source;
  return isRenderTextureSourceToken(source) && source.source === 'target'
    ? renderTextureSourceKey(source)
    : undefined;
}

/**
 * Registration order of received rows, dependencies first: textures and texture generators,
 * then other leaves (a generated texture names its generator), then materials and tilesets
 * (they name textures), then meshes (they name default materials), then terrains (they name
 * grid meshes, layer and section materials and textures).
 */
export function receivedAssetRank(value: Asset): number {
  const kind = (value as { readonly kind?: string }).kind;
  if (kind === 'terrain') return 4;
  if (kind === 'mesh') return 3;
  if (kind === 'material' || kind === 'tileset') return 2;
  return kind === 'texture' || kind === 'texture-generator' ? 0 : 1;
}

/** Names of the material values that hold a texture or sampler reference. */
function materialReferenceFields(assets: AssetRegistry, material: MaterialAsset): Set<string> {
  const fields = new Set<string>();
  for (const pass of material.passes ?? [])
    for (const name of assets.materialShaderTextureFieldNames(pass.program.module) ?? [])
      fields.add(name);
  for (const parameter of material.parameters ?? []) {
    if (isMaterialTextureParameterType(parameter.type)) fields.add(parameter.name);
    else fields.delete(parameter.name);
  }
  return fields;
}

/** A positive number in a reference field is a source handle; this side may not hold it. */
function localReference(value: unknown, local: LocalHandles): AssetHandle | 'absent' | 'keep' {
  if (typeof value !== 'number' || value <= 0) return 'keep';
  return local.get(value) ?? 'absent';
}

/**
 * Select in a receiver World the camera the source World names as active. A selection whose
 * camera this side does not hold is withdrawn, which leaves the first camera to render.
 */
export function applyReceivedActiveCamera(
  world: World,
  active: ActiveCamera | undefined,
  local: (source: number) => number | undefined,
): void {
  const entity = active === undefined ? undefined : local(active.entity);
  if (active === undefined || entity === undefined) {
    if (world.hasResource(ACTIVE_CAMERA_KEY)) world.removeResource(ACTIVE_CAMERA_KEY);
    return;
  }
  const view = active.viewEntity === undefined ? undefined : local(active.viewEntity);
  const current = getActiveCamera(world);
  if (current?.entity === entity && current.viewEntity === view) return;
  setActiveCamera(world, entity, view);
}

/** A `{ texture, sampler }` binding in this side's handles; `undefined` when its texture is not held. */
function remapTextureBinding(value: Record<string, unknown>, local: LocalHandles): unknown {
  const { texture, sampler, ...rest } = value;
  const localTexture = localReference(texture, local);
  const localSampler = localReference(sampler, local);
  if (localTexture === 'absent') return undefined;
  if (localTexture === 'keep' && localSampler === 'keep') return value;
  return {
    ...rest,
    ...(texture === undefined ? {} : { texture: localTexture === 'keep' ? texture : localTexture }),
    ...(sampler === undefined || localSampler === 'absent'
      ? {}
      : { sampler: localSampler === 'keep' ? sampler : localSampler }),
  };
}

/** One reference value of a received material for this side; `undefined` drops the field. */
function remapMaterialValue(
  value: unknown,
  local: LocalHandles,
  targetSources: ReceivedTargetSources | undefined,
): unknown {
  if (typeof value === 'number') {
    const handle = localReference(value, local);
    if (handle === 'keep') return value;
    return handle === 'absent' ? undefined : handle;
  }
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return value;
  const binding = value as Record<string, unknown>;
  const key = targetSourceKey(binding);
  if (key === undefined) return remapTextureBinding(binding, local);
  // A render target lives with its renderer: bind this side's source for it, or nothing.
  const source = targetSources?.(key);
  return source === undefined ? undefined : { ...binding, source };
}

/**
 * Strips unresident parent references and cooked-only `planarReflection` parameter declarations
 * while preserving `staticSwitches` (validated against the received `MaterialRenderProjection`),
 * `passes`, `moduleSlots.surface`, `parameters`, `values`, and `renderState`.
 */
function sanitizeReceivedMaterial(material: MaterialAsset): MaterialAsset {
  const mat = material as unknown as Record<string, unknown>;
  const rawSwitches = mat.staticSwitches as
    | { readonly alphaClipping?: boolean | undefined }
    | undefined;
  const rawParams = mat.parameters as readonly { readonly name: string }[] | undefined;
  const hasCookedOnlyParam = rawParams?.some((p) => p.name === 'planarReflection') === true;
  const rawValues = mat.values as Record<string, unknown> | undefined;
  const needAlphaMode =
    rawSwitches?.alphaClipping === true &&
    (rawValues === undefined || rawValues.alphaMode === undefined || rawValues.alphaMode === 0);
  if (mat.parent === undefined && !hasCookedOnlyParam && !needAlphaMode) {
    return material;
  }
  const { parent: _droppedParent, ...rest } = mat;
  const nextParams = hasCookedOnlyParam
    ? rawParams.filter((p) => p.name !== 'planarReflection')
    : rawParams;
  return {
    ...rest,
    ...(nextParams === undefined ? {} : { parameters: nextParams }),
    ...(needAlphaMode ? { values: { ...rawValues, alphaMode: 1 } } : {}),
  } as unknown as MaterialAsset;
}

/**
 * A reference this side does not hold is dropped, never kept as the source's number: that number
 * would bind whatever unrelated asset owns the same handle here.
 */
function remapMaterial(
  assets: AssetRegistry,
  rawMaterial: MaterialAsset,
  local: LocalHandles,
  targetSources: ReceivedTargetSources | undefined,
): Asset {
  const material = sanitizeReceivedMaterial(rawMaterial);
  const values = material.values;
  if (values === undefined) return material as unknown as Asset;
  let next: Record<string, unknown> | undefined;
  let droppedEmissiveTexture = false;
  for (const name of materialReferenceFields(assets, material)) {
    const value = (values as Record<string, unknown>)[name];
    const mapped = remapMaterialValue(value, local, targetSources);
    if (mapped === value) continue;
    next ??= { ...values };
    if (mapped === undefined) {
      delete next[name];
      if (name === 'emissiveTexture' || name === 'emissiveMap') droppedEmissiveTexture = true;
    } else next[name] = mapped;
  }
  if (droppedEmissiveTexture && next !== undefined) {
    next.emissive = [0, 0, 0];
  }
  return (next === undefined ? material : { ...material, values: next }) as unknown as Asset;
}

/** A default material or LOD this side does not hold is dropped; the renderable's own binding applies. */
function remapMesh(mesh: MeshAsset, local: LocalHandles): Asset {
  const hasDefaults = mesh.materialSlots.some((slot) => slot.defaultMaterial !== undefined);
  const hasLods = mesh.lods !== undefined && mesh.lods.length > 0;
  if (!hasDefaults && !hasLods) return mesh as unknown as Asset;
  const materialSlots = mesh.materialSlots.map((slot) => {
    if (slot.defaultMaterial === undefined) return slot;
    const { defaultMaterial, ...rest } = slot;
    const mapped = local.get(defaultMaterial as unknown as number);
    return mapped === undefined ? rest : { ...rest, defaultMaterial: mapped };
  });
  const { lods, ...rest } = mesh;
  const mappedLods: unknown[] = [];
  for (const lod of lods ?? []) {
    const mapped = local.get(lod.mesh as unknown as number);
    // LOD order is meaningful: stop at the first level this side cannot draw.
    if (mapped === undefined) break;
    mappedLods.push({ ...lod, mesh: mapped });
  }
  return {
    ...rest,
    materialSlots,
    ...(mappedLods.length === 0 ? {} : { lods: mappedLods }),
  } as unknown as Asset;
}

/** Atlas handles become this side's; a GUID or an atlas this side does not hold is kept as sent. */
function remapTileset(value: Asset, local: LocalHandles): Asset {
  const atlases = (value as unknown as { readonly atlases?: readonly unknown[] }).atlases;
  if (!Array.isArray(atlases)) return value;
  return {
    ...(value as unknown as Record<string, unknown>),
    atlases: atlases.map((atlas) =>
      typeof atlas === 'number' ? (local.get(atlas) ?? atlas) : atlas,
    ),
  } as unknown as Asset;
}

/** Whether a received material samples a render target of the publisher. */
export function samplesReceivedTarget(value: Asset): boolean {
  if ((value as { readonly kind?: string }).kind !== 'material') return false;
  const values = (value as unknown as MaterialAsset).values as Record<string, unknown> | undefined;
  return Object.values(values ?? {}).some(
    (entry) =>
      entry !== null &&
      typeof entry === 'object' &&
      targetSourceKey(entry as Record<string, unknown>) !== undefined,
  );
}

/**
 * A terrain names its whole closure by handle. A reference this side does not hold becomes the
 * null handle, so the registry refuses the terrain instead of binding another asset.
 */
function remapTerrain(terrain: TerrainAsset, local: LocalHandles): Asset {
  const mapped = <T>(value: T): T =>
    typeof value === 'number' ? ((local.get(value) ?? 0) as T) : value;
  const detail = terrain.weightDetail;
  return {
    ...terrain,
    ...(detail === undefined
      ? {}
      : { weightDetail: { ...detail, texture: mapped(detail.texture) } }),
    grids: terrain.grids.map(mapped),
    layers: terrain.layers.map((layer) =>
      layer.blend === 'height'
        ? { ...layer, material: mapped(layer.material), height: mapped(layer.height) }
        : { ...layer, material: mapped(layer.material) },
    ),
    sections: terrain.sections.map((section) => ({
      ...section,
      heightTexture: mapped(section.heightTexture),
      weightTexture: mapped(section.weightTexture),
      material: mapped(section.material),
    })),
  } as unknown as Asset;
}

/** The received value with its dependencies expressed in this registry's handles. */
export function remapReceivedAsset(
  assets: AssetRegistry,
  value: Asset,
  local: LocalHandles,
  targetSources?: ReceivedTargetSources,
): Asset {
  const kind = (value as { readonly kind?: string }).kind;
  if (kind === 'material') {
    return remapMaterial(assets, value as unknown as MaterialAsset, local, targetSources);
  }
  if (kind === 'mesh') return remapMesh(value as unknown as MeshAsset, local);
  if (kind === 'tileset') return remapTileset(value, local);
  if (kind === 'terrain') return remapTerrain(value as unknown as TerrainAsset, local);
  return value;
}

/**
 * Apply a published partial change to the asset this side holds for it. A patch for an asset
 * this side does not hold is skipped: its full row has not arrived or was already retired.
 */
export function applyReceivedAssetPatch(
  assets: AssetRegistry,
  patch: PublishedAssetPatch,
  local: LocalHandles,
  targetSources?: ReceivedTargetSources,
): Result<void, RenderPublicationError> {
  const handle = local.get(patch.handle);
  if (handle === undefined) return ok(undefined);
  const current = assets.read(handle);
  if (!current.ok) return ok(undefined);
  let staged: PreparedAssetPatch;
  try {
    staged = prepareAssetPatch(current.value as Asset, patch, true);
  } catch (cause) {
    if (cause instanceof RenderPublicationError) return err(cause);
    throw cause;
  }
  staged.commit();
  // Only material values arrive in the source's handles; the rest of the held value is local.
  const value =
    staged.value.kind === 'material'
      ? remapReceivedAsset(assets, staged.value, local, targetSources)
      : staged.value;
  const replaced = assets.replace(handle, value as never);
  if (!replaced.ok) {
    return err(
      new RenderPublicationError({
        reason: 'shape',
        subject: `asset patch replace failed (${replaced.error.code})`,
      }),
    );
  }
  return ok(undefined);
}
