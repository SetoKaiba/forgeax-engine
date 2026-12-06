import { createWorldContext, defineSystem, Update, World } from '@forgeax/engine-ecs';
import { worldRead } from '@forgeax/engine-ecs/world-read';
import { describe, expect, it, vi } from 'vitest';
import {
  ChildOf,
  copyPresentationWorldMatrix,
  GlobalTransform,
  PropagateTransforms,
  readPresentationWorldMatrix,
  scenePlugin,
  Transform,
} from '../index';
import { createPresentationMatrixReader } from '../presentation';

describe('readPresentationWorldMatrix lazy pre-propagation evaluation (#11)', () => {
  it('returns the current-frame Transform for non-interpolated entities before PropagateTransforms runs', async () => {
    const world = new World();
    const ctx = await createWorldContext(world, [scenePlugin()]);
    try {
      const player = world.spawn({ component: Transform, data: { pos: [1, 2, 3] } }).unwrap();
      const child = world
        .spawn(
          { component: Transform, data: { pos: [4, 0, 0] } },
          { component: ChildOf, data: { parent: player } },
        )
        .unwrap();
      world.update(1 / 60).unwrap();
      expect(Array.from(readPresentationWorldMatrix(world, player) ?? []).slice(12, 15)).toEqual([
        1, 2, 3,
      ]);
      expect(Array.from(readPresentationWorldMatrix(world, child) ?? []).slice(12, 15)).toEqual([
        5, 2, 3,
      ]);

      let observedBeforePropagation:
        | {
            readonly staleGlobalX: number;
            readonly playerX: number;
            readonly childX: number;
            readonly copiedX: number;
            readonly readerX: number;
          }
        | undefined;
      const reader = createPresentationMatrixReader(world);
      const movePlayer = defineSystem({
        name: 'move-player-pre-propagation',
        before: [PropagateTransforms],
        queries: [],
        fn: () => {
          world.set(player, Transform, { pos: [10, 20, 30] }).unwrap();
          const staleGlobalX = world.get(player, GlobalTransform).unwrap().world[12] ?? Number.NaN;
          const playerMat = readPresentationWorldMatrix(world, player);
          const childMat = readPresentationWorldMatrix(world, child);
          const copied = new Float32Array(16);
          expect(copyPresentationWorldMatrix(world, child, copied)).toBe(true);
          expect(reader.locate(child)).toBe(true);
          observedBeforePropagation = {
            staleGlobalX,
            playerX: playerMat?.[12] ?? Number.NaN,
            childX: childMat?.[12] ?? Number.NaN,
            copiedX: copied[12] ?? Number.NaN,
            readerX: reader.values[reader.offset + 12] ?? Number.NaN,
          };
        },
      });
      world.addSystem(Update, movePlayer).unwrap();

      world.update(1 / 60).unwrap();
      expect(observedBeforePropagation).toEqual({
        staleGlobalX: 1,
        playerX: 10,
        childX: 14,
        copiedX: 14,
        readerX: 14,
      });

      // After PropagateTransforms finishes, GlobalTransform.world is settled and cached fast path applies.
      const copyArray = vi.spyOn(world[worldRead], 'copyArray');
      try {
        expect(readPresentationWorldMatrix(world, player)?.[12]).toBe(10);
        expect(readPresentationWorldMatrix(world, child)?.[12]).toBe(14);
        expect(copyArray).not.toHaveBeenCalled();
      } finally {
        copyArray.mockRestore();
      }
    } finally {
      await ctx.fiber.dispose();
    }
  });

  it('caches lazy pre-propagation composition within the same world version and preserves GlobalTransform-only entities', async () => {
    const world = new World();
    const ctx = await createWorldContext(world, [scenePlugin()]);
    try {
      const root = world.spawn({ component: Transform, data: { pos: [2, 0, 0] } }).unwrap();
      const leaf = world
        .spawn(
          { component: Transform, data: { pos: [3, 0, 0] } },
          { component: ChildOf, data: { parent: root } },
        )
        .unwrap();
      world.update(1 / 60).unwrap();

      // Mutate root without running PropagateTransforms yet (state.prepared !== state.version).
      world.set(root, Transform, { pos: [7, 0, 0] }).unwrap();
      expect(readPresentationWorldMatrix(world, leaf)?.[12]).toBe(10);

      // Repeated queries in the same version reuse cached pose without re-reading Transform.
      const copyArray = vi.spyOn(world[worldRead], 'copyArray');
      try {
        expect(readPresentationWorldMatrix(world, leaf)?.[12]).toBe(10);
        expect(readPresentationWorldMatrix(world, root)?.[12]).toBe(7);
        expect(copyArray).not.toHaveBeenCalled();
      } finally {
        copyArray.mockRestore();
      }

      // A GlobalTransform-only entity without Transform still reads its authored world matrix.
      const manual = world
        .spawn({
          component: GlobalTransform,
          data: { world: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 42, 0, 0, 1] },
        })
        .unwrap();
      expect(readPresentationWorldMatrix(world, manual)?.[12]).toBe(42);
    } finally {
      await ctx.fiber.dispose();
    }
  });
});
