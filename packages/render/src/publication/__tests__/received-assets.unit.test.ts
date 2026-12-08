import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import type { Asset, AssetHandle } from '@forgeax/engine-types';
import { describe, expect, it } from 'vitest';
import { Materials } from '../../index';
import { remapReceivedAsset } from '../received-assets';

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

  it('strips cook-only material projection fields while preserving alphaMode for alphaClipping', () => {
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
    expect(remapped.staticSwitches).toBeUndefined();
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
});
