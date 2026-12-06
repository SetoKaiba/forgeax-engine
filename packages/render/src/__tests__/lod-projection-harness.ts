import {
  LOD_PROJECTION_ROW_CAPACITY,
  LOD_PROJECTION_WGSL,
} from '../gpu-driven/lod-projection.wgsl';
import { GPU_SCENE_LAYOUTS, gpuSceneWgsl } from '../gpu-scene-schema';

/** `ProjectionCase` stride: bounds (2 × vec4) + world mat4 + LodViewConstants. */
export const LOD_PROJECTION_CASE_BYTES = 128;
/** `SelectionCase` stride: height, previousLevel, historyValid, chain. */
export const LOD_SELECTION_CASE_BYTES = 16;
/** `LodChain` stride: the fixed row array plus its level count. */
export const LOD_CHAIN_BYTES = LOD_PROJECTION_ROW_CAPACITY * GPU_SCENE_LAYOUTS.lod.stride + 4;

/**
 * Compute harness that evaluates the production LOD kernels verbatim: every
 * case writes the kernel result, and `round_trip` feeds each chain's own
 * selection back as history so hysteresis runs end-to-end on the device.
 */
export const LOD_PROJECTION_HARNESS_WGSL = /* wgsl */ `
${gpuSceneWgsl(GPU_SCENE_LAYOUTS.lod)}
${LOD_PROJECTION_WGSL}

struct ProjectionCase {
  boundsMin: vec4<f32>,
  boundsMax: vec4<f32>,
  world: mat4x4<f32>,
  view: LodViewConstants,
};

struct SelectionCase {
  height: f32,
  previousLevel: u32,
  historyValid: u32,
  chain: u32,
};

struct LodChain {
  rows: array<GpuSceneLod, ${LOD_PROJECTION_ROW_CAPACITY}>,
  levelCount: u32,
};

@group(0) @binding(0) var<storage, read> projectionCases: array<ProjectionCase>;
@group(0) @binding(1) var<storage, read> selectionCases: array<SelectionCase>;
@group(0) @binding(2) var<storage, read> chains: array<LodChain>;
@group(0) @binding(3) var<storage, read> ramp: array<f32>;
@group(0) @binding(4) var<storage, read_write> projectionOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> selectionOut: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> rampOut: array<u32>;

@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= arrayLength(&projectionCases)) { return; }
  let item = projectionCases[id.x];
  projectionOut[id.x] = projectedHeight(item.boundsMin.xyz, item.boundsMax.xyz, item.world, item.view);
}

fn packHarnessLodChain(chainIndex: u32) -> LodChainView {
  let count = min(chains[chainIndex].levelCount, ${LOD_PROJECTION_ROW_CAPACITY}u);
  var lo = vec4<f32>(0.0);
  var hi = vec4<f32>(0.0);
  let hysteresis = chains[chainIndex].rows[0].hysteresis;
  var readyMask = 0u;
  if (count > 0u) { lo.x = chains[chainIndex].rows[0].screenSize; readyMask |= select(0u, 1u, chains[chainIndex].rows[0].ready != 0u); }
  if (count > 1u) { lo.y = chains[chainIndex].rows[1].screenSize; readyMask |= select(0u, 2u, chains[chainIndex].rows[1].ready != 0u); }
  if (count > 2u) { lo.z = chains[chainIndex].rows[2].screenSize; readyMask |= select(0u, 4u, chains[chainIndex].rows[2].ready != 0u); }
  if (count > 3u) { lo.w = chains[chainIndex].rows[3].screenSize; readyMask |= select(0u, 8u, chains[chainIndex].rows[3].ready != 0u); }
  if (count > 4u) { hi.x = chains[chainIndex].rows[4].screenSize; readyMask |= select(0u, 16u, chains[chainIndex].rows[4].ready != 0u); }
  if (count > 5u) { hi.y = chains[chainIndex].rows[5].screenSize; readyMask |= select(0u, 32u, chains[chainIndex].rows[5].ready != 0u); }
  if (count > 6u) { hi.z = chains[chainIndex].rows[6].screenSize; readyMask |= select(0u, 64u, chains[chainIndex].rows[6].ready != 0u); }
  if (count > 7u) { hi.w = chains[chainIndex].rows[7].screenSize; readyMask |= select(0u, 128u, chains[chainIndex].rows[7].ready != 0u); }
  return LodChainView(lo, hi, hysteresis, readyMask);
}

@compute @workgroup_size(64)
fn select_lod(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= arrayLength(&selectionCases)) { return; }
  let item = selectionCases[id.x];
  let levelCount = chains[item.chain].levelCount;
  let rows = packHarnessLodChain(item.chain);
  let level = selectLodLevel(
    item.height,
    item.previousLevel,
    item.historyValid != 0u,
    rows,
    levelCount,
  );
  let crossfade = lodCrossfade(item.height, rows, levelCount);
  selectionOut[id.x * 2u] = vec4<u32>(
    level,
    crossfade.level,
    bitcast<u32>(crossfade.fade),
    select(0u, 1u, crossfade.paired),
  );
  // Shadow cap, gated as candidateLod gates it: an ordered non-negative height
  // rises to the floor that keeps a shadow view at or finer than LOD1.
  var shadowHeight = item.height;
  if (item.height >= 0.0) {
    shadowHeight = max(item.height, lodCoarsestHeight(1u, rows, levelCount));
  }
  selectionOut[id.x * 2u + 1u] = vec4<u32>(
    selectLodLevel(item.height, 0u, false, rows, levelCount),
    selectLodLevel(shadowHeight, 0u, false, rows, levelCount),
    bitcast<u32>(lodCoarsestHeight(1u, rows, levelCount)),
    lodCrossfade(shadowHeight, rows, levelCount).level,
  );
}

@compute @workgroup_size(1)
fn round_trip(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= arrayLength(&chains)) { return; }
  let levelCount = chains[id.x].levelCount;
  let rows = packHarnessLodChain(id.x);
  let steps = arrayLength(&ramp);
  var previous = 0xffffffffu;
  for (var step = 0u; step < steps; step += 1u) {
    let level = selectLodLevel(
      ramp[step],
      previous,
      previous != 0xffffffffu,
      rows,
      levelCount,
    );
    rampOut[id.x * steps + step] = level;
    previous = level;
  }
}
`;

/** Identical world-space boxes expressed with different mesh-local origins. */
export function equivalentOriginProjectionCases() {
  const matrices = [
    new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    // 90-degree rotation, signed nonuniform scale and shear.
    new Float32Array([0, 2, 0, 0, -3, 0, 0, 0, 0.5, 0, -0.5, 0, 0, 0, 0, 1]),
  ];
  const pairs = [];
  for (const linear of matrices)
    for (const offset of [100, -100]) {
      const shifted = new Float32Array(linear);
      const localCenter = [offset, -offset / 2, offset / 4] as const;
      for (let axis = 0; axis < 3; axis++)
        shifted[12 + axis] = -(
          (linear[axis] ?? 0) * localCenter[0] +
          (linear[4 + axis] ?? 0) * localCenter[1] +
          (linear[8 + axis] ?? 0) * localCenter[2]
        );
      const aabb = new Float32Array([-0.5, -0.5, -0.5, 0.5, 0.5, 0.5]);
      const offsetAabb = aabb.map((value, index) => value + (localCenter[index % 3] ?? 0));
      const camera = {
        position: new Float32Array([0, 0, 5]) as import('@forgeax/engine-math').Vec3,
        projection: 'perspective' as const,
        fov: Math.PI / 4,
        orthoTop: 1,
        orthoBottom: -1,
      };
      pairs.push({
        baseline: { aabb, world: linear, camera },
        shifted: { aabb: offsetAabb, world: shifted, camera },
      });
    }
  return pairs;
}
