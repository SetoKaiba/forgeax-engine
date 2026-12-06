import { describe, expect, it } from 'vitest';
import { certifiesStockTemporalRaster } from '../gpu-driven/prepared-draw';
import { gpuTemporalEligible } from '../gpu-driven/raster-selection';

const entry = (stage: 'vertex' | 'fragment', name: string) => ({ stage, name, bindings: [] });
const stockEntries = [
  entry('vertex', 'vs_main'),
  entry('vertex', 'vs_temporal'),
  entry('fragment', 'fs_main'),
  entry('fragment', 'fs_temporal'),
  entry('fragment', 'fs_temporal_depth'),
  entry('fragment', 'fs_scene_velocity'),
];
// A Standard material cooked in a game Pack is addressed by content, not by name.
const COOKED = 'sha256:96f5db0c2b5d9f6388758ca138fed3223c724f64ffc960e55a9e5470782e7706';
const certify = (entryPoints = stockEntries) =>
  certifiesStockTemporalRaster({ positionBounds: 'standard-input', entryPoints });

describe('GPU temporal raster eligibility', () => {
  it('accepts a content-addressed program that certifies the stock depth-and-velocity raster', () => {
    const certified = certify();
    expect(certified).toEqual({ depthVelocity: true, sceneData: true });
    // The colour pass draws these batches from the GPU LOD selection and only
    // tests depth. A CPU prepass at LOD0 leaves that test without matching depth.
    expect(gpuTemporalEligible(COOKED, 'rigid', 3, 'opaque-depth-velocity', certified)).toBe(true);
    expect(gpuTemporalEligible(COOKED, 'rigid', 0, 'opaque-depth-velocity', certified)).toBe(true);
  });

  it('draws the scene-data producers of certified single- and multi-LOD meshes on the GPU lane', () => {
    for (const filter of ['forward-only-opaque', 'opaque'] as const) {
      expect(gpuTemporalEligible(COOKED, 'rigid', 3, filter, certify())).toBe(true);
      expect(gpuTemporalEligible(COOKED, 'rigid', 1, filter, certify())).toBe(true);
      expect(gpuTemporalEligible(COOKED, 'rigid', 0, filter, certify())).toBe(true);
    }
  });

  it('keeps an uncertified program on the direct path', () => {
    expect(gpuTemporalEligible(COOKED, 'rigid', 3, 'opaque-depth-velocity')).toBe(false);
    expect(gpuTemporalEligible(COOKED, 'rigid', 3, 'forward-only-opaque')).toBe(false);
    expect(certifiesStockTemporalRaster(undefined)).toEqual({
      depthVelocity: false,
      sceneData: false,
    });
    expect(certifiesStockTemporalRaster({ entryPoints: stockEntries })).toEqual({
      depthVelocity: false,
      sceneData: false,
    });
    expect(certifiesStockTemporalRaster({ positionBounds: 'standard-input' })).toEqual({
      depthVelocity: false,
      sceneData: false,
    });
    expect(certify(stockEntries.filter(({ name }) => name !== 'fs_scene_velocity'))).toEqual({
      depthVelocity: false,
      sceneData: true,
    });
    // Scene data covers both producer entries; one alone is not proof.
    expect(certify(stockEntries.filter(({ name }) => name !== 'fs_temporal_depth'))).toEqual({
      depthVelocity: true,
      sceneData: false,
    });
    expect(certify(stockEntries.filter(({ name }) => name !== 'vs_temporal'))).toEqual({
      depthVelocity: false,
      sceneData: false,
    });
  });

  it('leaves skinned draws and named stock programs unchanged', () => {
    expect(gpuTemporalEligible(COOKED, 'skin', 3, 'opaque-depth-velocity', certify())).toBe(false);
    expect(gpuTemporalEligible(COOKED, 'skin', 3, 'opaque', certify())).toBe(false);
    expect(gpuTemporalEligible('forgeax::default-standard-pbr', 'rigid', 3, 'opaque')).toBe(true);
    expect(gpuTemporalEligible('forgeax::default-standard-pbr', 'rigid', 1, 'opaque')).toBe(true);
    expect(gpuTemporalEligible('forgeax::default-standard-pbr', 'rigid', 0, 'opaque')).toBe(true);
    expect(gpuTemporalEligible('forgeax::default-unlit', 'rigid', 3, 'opaque')).toBe(false);
  });
});
