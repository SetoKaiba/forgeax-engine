import { isStandardPbrMaterialShader } from '../pbr-pipeline';
import type { RenderPipelineGpuDrivenFilter } from '../render-pipeline';
import type { StockTemporalRaster } from './prepared-draw';

/** CPU exclusion and GPU recording must use the same accepted raster facts. */
export function gpuTemporalEligible(
  material: string | undefined,
  deformation: 'rigid' | 'skin' | undefined,
  _lodLevels: number,
  filter?: RenderPipelineGpuDrivenFilter,
  /** The program's own proof of the stock temporal rasters. */
  stock?: StockTemporalRaster,
): boolean {
  if (deformation !== 'rigid') return false;
  if (filter === 'opaque-depth-velocity')
    return (
      isStandardPbrMaterialShader(material) ||
      material === 'forgeax::default-unlit' ||
      stock?.depthVelocity === true
    );
  // Rigid Standard PBR and certified stock scene-data programs run on the
  // GPU-driven lane for both single-LOD and multi-LOD batches, avoiding CPU
  // direct-draw fallback and per-draw temporal snapshot misses.
  return isStandardPbrMaterialShader(material) || stock?.sceneData === true;
}

export function gpuRasterFilterMatches(
  filter: RenderPipelineGpuDrivenFilter | undefined,
  materialPass: 'deferred' | 'forward-only' | undefined,
  medium: boolean,
): boolean {
  return !(
    (filter === 'single-layer-medium' && !medium) ||
    ((filter === 'opaque' ||
      filter === 'opaque-depth-velocity' ||
      filter === 'deferred-opaque' ||
      filter === 'forward-only-opaque') &&
      medium) ||
    (filter === 'deferred-opaque' && materialPass !== 'deferred') ||
    (filter === 'forward-only-opaque' && materialPass === 'deferred')
  );
}

export function isVelocityRasterEntry(entry: string | undefined): boolean {
  return entry === 'fs_temporal' || isDepthVelocityEntry(entry);
}

export function isDepthVelocityEntry(entry: string | undefined): boolean {
  return entry === 'fs_temporal_depth' || entry === 'fs_scene_velocity';
}
