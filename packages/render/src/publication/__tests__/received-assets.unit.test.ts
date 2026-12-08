import { AssetRegistry, type MaterialRenderProjection } from '@forgeax/engine-assets-runtime';
import type { Asset, AssetHandle, MaterialAsset } from '@forgeax/engine-types';
import { describe, expect, it } from 'vitest';
import { Materials } from '../../index';
import type { PublishedAssetPatch } from '../asset-patch';
import { applyReceivedAssetPatch, remapReceivedAsset } from '../received-assets';

function textureOf(value: Asset): unknown {
  const values = (value as { readonly values?: Record<string, unknown> }).values;
  const field = values?.baseColorTexture;
  return field !== null && typeof field === 'object'
    ? (field as { readonly texture?: unknown }).texture
    : field;
}

describe('received asset references', () => {
  it('binds a published texture to the handle this side holds for it', () => {
    const assets = new AssetRegistry();
    const material = Materials.unlit([1, 1, 1, 1], {
      baseColorTexture: { texture: 41 as never },
    }) as unknown as Asset;
    expect(textureOf(material)).toBe(41);
    const local = new Map<number, AssetHandle>([[41, 5 as AssetHandle]]);
    expect(textureOf(remapReceivedAsset(assets, material, local))).toBe(5);
    assets.dispose();
  });

  it('drops a texture this side does not hold instead of keeping the source handle', () => {
    const assets = new AssetRegistry();
    const material = Materials.unlit([1, 1, 1, 1], {
      baseColorTexture: { texture: 41 as never },
    }) as unknown as Asset;
    // 41 names nothing here; kept as a number it would bind whatever local asset owns handle 41.
    const remapped = remapReceivedAsset(assets, material, new Map());
    expect(textureOf(remapped)).toBeUndefined();
    assets.dispose();
  });

  it('strips unresident parent and cooked planarReflection while keeping staticSwitches and alphaMode', () => {
    const assets = new AssetRegistry();
    const base = Materials.standard({ baseColor: [1, 1, 1, 1] }) as unknown as Record<
      string,
      unknown
    >;
    const cooked = {
      ...base,
      parent: 99,
      staticSwitches: { alphaClipping: true },
      parameters: [
        ...((base.parameters as readonly { readonly name: string }[] | undefined) ?? []),
        { name: 'planarReflection', type: 'texture2d' },
      ],
    } as unknown as Asset;
    const remapped = remapReceivedAsset(assets, cooked, new Map()) as unknown as Record<
      string,
      unknown
    >;
    expect(remapped.parent).toBeUndefined();
    expect(remapped.staticSwitches).toEqual({ alphaClipping: true });
    expect(
      (remapped.parameters as readonly { readonly name: string }[] | undefined)?.some(
        (p) => p.name === 'planarReflection',
      ),
    ).toBe(false);
    expect((remapped.values as Record<string, unknown> | undefined)?.alphaMode).toBe(1);
    assets.dispose();
  });

  it('zeros values.emissive when an unmapped emissiveTexture is dropped', () => {
    const assets = new AssetRegistry();
    const material = Materials.standard({
      baseColor: [1, 1, 1, 1],
      emissive: [2, 1, 0.5],
      emissiveTexture: { texture: 41 as never },
    }) as unknown as Asset;
    const remapped = remapReceivedAsset(assets, material, new Map()) as unknown as {
      readonly values?: Record<string, unknown>;
    };
    expect(remapped.values?.emissiveTexture).toBeUndefined();
    expect(remapped.values?.emissive).toEqual([0, 0, 0]);
    assets.dispose();
  });

  it('applies material value patches to mirrored cooked staticSwitches materials', () => {
    const assets = new AssetRegistry();
    const cookedPayload = {
      kind: 'material',
      passes: [{ name: 'Forward', program: { module: 'voxel_music::elemental_brick_surface' } }],
      staticSwitches: { alphaClipping: false, alphaHash: false },
      parameters: [{ name: 'biomeKind', type: 'f32' as const, default: 0 }],
      values: { biomeKind: 0 },
    } as unknown as Asset;
    const projection = {
      materialGuid: '019f0000-0000-7000-8000-000000000901',
      publicationGeneration: 1,
      specializationKey: 'test::elemental-brick',
      artifactHash: 'sha256:test',
      staticSelection: ['static-switch:alphaClipping=false', 'static-switch:alphaHash=false'],
      programs: [],
    } as unknown as MaterialRenderProjection;
    assets.materialPayloadProjections.set(cookedPayload, projection);
    const localHandle = assets.create(cookedPayload as never).unwrap();
    const local = new Map<number, AssetHandle>([[77, localHandle]]);
    const patch: PublishedAssetPatch = {
      handle: 77,
      base: 1,
      revision: 2,
      fields: {
        values: { biomeKind: 2 },
      },
      removed: [],
      ranges: [],
    };
    const result = applyReceivedAssetPatch(assets, patch, local);
    expect(result.ok).toBe(true);
    const updated = assets.read(localHandle).unwrap() as MaterialAsset;
    expect(updated.values?.biomeKind).toBe(2);
    expect(assets.getMaterialProjection(localHandle).unwrap()).toBe(projection);
    assets.dispose();
  });

  it('propagates AssetRegistry.replace failures from applyReceivedAssetPatch instead of silently dropping them', () => {
    const assets = new AssetRegistry();
    const base = Materials.standard({ baseColor: [1, 1, 1, 1] }) as unknown as MaterialAsset;
    const localHandle = assets.create(base as never).unwrap();
    const current = assets.read(localHandle).unwrap() as MaterialAsset;
    const local = new Map<number, AssetHandle>([[88, localHandle]]);
    const originalReplace = assets.replace.bind(assets);
    assets.replace = (() => ({
      ok: false,
      error: {
        code: 'material-specialization-not-cooked',
        expected: 'cooked specialization',
        hint: 'cook material',
      },
    })) as unknown as typeof assets.replace;
    const patch: PublishedAssetPatch = {
      handle: 88,
      base: 1,
      revision: 2,
      fields: { values: { ...(current.values ?? {}) } },
      removed: [],
      ranges: [],
    };
    const result = applyReceivedAssetPatch(assets, patch, local);
    assets.replace = originalReplace;
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error.detail.subject).toContain('material-specialization-not-cooked');
    }
    assets.dispose();
  });
});
