import type { World } from '@forgeax/engine-ecs';

const PRE_PROPAGATED_TRANSFORM_WORLDS = new WeakSet<World>();

/**
 * Marks a mirror `World` whose entities already carry authoritative world matrices in
 * `GlobalTransform` (e.g. decoded from a Render Worker `RenderPublication`), allowing
 * `EcsSceneSource.sync` to skip redundant `propagateTransforms(world)` passes.
 */
export function markWorldTransformsPrePropagated(world: World): void {
  PRE_PROPAGATED_TRANSFORM_WORLDS.add(world);
}

export function isWorldTransformsPrePropagated(world: World): boolean {
  return PRE_PROPAGATED_TRANSFORM_WORLDS.has(world);
}
