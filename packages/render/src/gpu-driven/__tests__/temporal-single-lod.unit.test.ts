import type { MaterialShaderArtifact, MaterialShaderManifestEntry } from '@forgeax/engine-shader';
import { assert, describe, expect, it } from 'vitest';
import { receiptRow } from '../../__tests__/gpu-draw-selection-fixture';
import {
  selectForwardInlineSsrPrewarmVariants,
  selectStandardPbrTransmissionPrewarmVariants,
} from '../../assembly/shader-prewarm-policy';
import { ScreenSpaceReflection } from '../../components/screen-space-reflection';
import { RenderScene } from '../../scene/render-scene';
import { resolveEffectiveSsrQuality, validateScreenSpaceReflection } from '../../ssr/admission';
import { ssrTraceExtent } from '../../ssr/resources';
import { BatchTopology } from '../batch-topology';
import { GpuDrawSelection } from '../draw-selection';
import type { LiveRasterBatch } from '../live-raster';
import { certifiesStockTemporalRaster, type PreparedGpuDrivenDraw } from '../prepared-draw';
import { type ProjectedRasterClass, rasterClassFor } from '../production-raster-classes';
import { gpuTemporalEligible } from '../raster-selection';

const entry = (stage: 'vertex' | 'fragment', name: string) => ({ stage, name, bindings: [] });
const STOCK_TEMPORAL_ENTRIES = [
  entry('vertex', 'vs_main'),
  entry('vertex', 'vs_temporal'),
  entry('fragment', 'fs_main'),
  entry('fragment', 'fs_temporal'),
  entry('fragment', 'fs_temporal_depth'),
  entry('fragment', 'fs_scene_velocity'),
];
const COOKED_SHADER = 'sha256:single-lod-cooked-standard-pbr';

describe('single-LOD GPU-driven temporal eligibility', () => {
  it('admits lodLevels 0 and 1 for rigid Standard PBR and certified stock sceneData programs', () => {
    const certified = certifiesStockTemporalRaster({
      positionBounds: 'standard-input',
      entryPoints: STOCK_TEMPORAL_ENTRIES,
    });
    expect(certified).toEqual({ depthVelocity: true, sceneData: true });

    for (const lodLevels of [0, 1, 2]) {
      for (const filter of ['opaque', 'forward-only-opaque', 'opaque-depth-velocity'] as const) {
        expect(
          gpuTemporalEligible('forgeax::default-standard-pbr', 'rigid', lodLevels, filter),
        ).toBe(true);
        expect(gpuTemporalEligible(COOKED_SHADER, 'rigid', lodLevels, filter, certified)).toBe(
          true,
        );
      }
      expect(
        gpuTemporalEligible('forgeax::default-standard-pbr', 'skin', lodLevels, 'opaque'),
      ).toBe(false);
      expect(gpuTemporalEligible('game::uncertified', 'rigid', lodLevels, 'opaque')).toBe(false);
    }
  });

  it('routes single-LOD rigid batches through GPU draw selection and rasterClassFor in temporal passes', () => {
    const scene = new RenderScene();
    const source = receiptRow().source;
    const topology = new BatchTopology();
    topology.apply(
      scene.apply([{ kind: 'update', entityKey: source.entityKey, snapshot: source }]),
    );
    const sourceBatch = topology.query(topology.sourcePlan(), undefined).active.batches.at(0);
    assert(sourceBatch !== undefined && sourceBatch.binding !== undefined);

    for (const lod of [undefined, { screenSizes: [1], ranges: [] }] as const) {
      const batch = {
        ...sourceBatch,
        visibleCapacity: 1,
        prepared: {
          identity: {
            material: 'forgeax::default-standard-pbr',
            deformation: 'rigid',
            geometry: 'triangle',
          },
        } as PreparedGpuDrivenDraw,
        ...(lod === undefined ? {} : { lod }),
      };
      const selection = new GpuDrawSelection([batch]);
      const draw = source.gpuDrivenDraws?.[0];
      assert(draw !== undefined);

      expect(selection.owns(source, draw, 0, 'temporal', 'opaque')).toBe(true);
      expect(selection.owns(source, draw, 0, 'temporal', 'opaque-depth-velocity')).toBe(true);
      expect(selection.ownsBinding(sourceBatch.binding, 'temporal', 'opaque', false)).toBe(true);

      const projected = {
        predepthCovered: true,
        renderState: undefined,
        artifact: {
          material: 'forgeax::default-standard-pbr',
          pass: 'forward',
          layoutIdentity: 'standard',
        } as MaterialShaderArtifact,
        deformation: 'rigid',
        clustered: false,
      } as unknown as ProjectedRasterClass;
      const live = {
        batch,
        classKey: 'single-lod-class',
        recordingClassKey: 'single-lod-recording',
      } as unknown as LiveRasterBatch;
      const classes = new Map<string, ProjectedRasterClass>([[live.recordingClassKey, projected]]);

      expect(rasterClassFor(classes, true, live, 'opaque', 'fs_temporal_depth')).toBe(projected);
      expect(rasterClassFor(classes, true, live, 'opaque', 'fs_temporal')).toBe(projected);
      expect(
        rasterClassFor(classes, true, live, 'opaque-depth-velocity', 'fs_scene_velocity'),
      ).toBe(projected);
    }
  });
});

describe('SSR resolutionScale validation and Forward Inline SSR boot prewarm', () => {
  it('defaults ScreenSpaceReflection.resolutionScale to 1 and validates (0, 1]', () => {
    expect(ScreenSpaceReflection.fields.resolutionScale.default).toBe(1);

    const half = validateScreenSpaceReflection(
      { maxDistance: 20, thickness: 0.2, maxRoughness: 0.5, resolutionScale: 0.5 },
      { viewRange: 100 },
    );
    expect(half.ok).toBe(true);
    if (half.ok) expect(half.value.resolutionScale).toBe(0.5);

    const omitted = validateScreenSpaceReflection(
      { maxDistance: 20, thickness: 0.2, maxRoughness: 0.5 },
      { viewRange: 100 },
    );
    expect(omitted.ok).toBe(true);

    for (const invalid of [0, -0.25, 1.25, Number.NaN]) {
      const result = validateScreenSpaceReflection(
        { maxDistance: 20, thickness: 0.2, maxRoughness: 0.5, resolutionScale: invalid },
        { viewRange: 100 },
      );
      expect(result.ok).toBe(false);
      if (!result.ok) {
        expect(result.error.code).toBe('ssr-config-invalid');
        expect(result.error.detail.field).toBe('resolutionScale');
      }
    }

    const effective = resolveEffectiveSsrQuality(undefined, {
      maxDistance: 20,
      thickness: 0.2,
      maxRoughness: 0.5,
      resolutionScale: 0.5,
    });
    expect(effective?.resolutionScale).toBe(0.5);
    expect(ssrTraceExtent({ width: 1280, height: 720 }, effective?.resolutionScale)).toEqual({
      width: 640,
      height: 360,
    });
  });

  it('includes FORWARD_INLINE_SSR=true variants in boot prewarm selection', () => {
    const makeRow = (defines: Record<string, boolean>) => {
      const definesKey = Object.entries(defines)
        .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
        .map(([k, v]) => `${k}=${v}`)
        .join('+');
      return { defines, definesKey, composedWgsl: definesKey };
    };
    const base = {
      ATMOSPHERE_AVAILABLE: false,
      CLUSTER_FORWARD_AVAILABLE: false,
      DIRECTIONAL_PCSS_AVAILABLE: true,
      EXTENDED_LIGHTING_AVAILABLE: true,
      PROBE_BLEND_AVAILABLE: false,
      PROJECTOR_AVAILABLE: true,
      REFLECTION_FALLBACK_AVAILABLE: false,
      STORAGE_BUFFER_AVAILABLE: true,
      VERTEX_COLOR_AVAILABLE: false,
    };
    const entry: MaterialShaderManifestEntry = {
      identifier: 'forgeax::default-standard-pbr',
      sourcePath: 'default-standard-pbr.wgsl',
      composedWgsl: 'base',
      paramSchema: '[]',
      variants: [
        makeRow({
          ...base,
          FORWARD_INLINE_SSR: false,
          GPU_DRIVEN_SCENE_INDEX_AVAILABLE: false,
          TRANSMISSION_AVAILABLE: false,
        }),
        makeRow({
          ...base,
          FORWARD_INLINE_SSR: false,
          GPU_DRIVEN_SCENE_INDEX_AVAILABLE: false,
          TRANSMISSION_AVAILABLE: true,
        }),
        makeRow({
          ...base,
          FORWARD_INLINE_SSR: true,
          GPU_DRIVEN_SCENE_INDEX_AVAILABLE: false,
          TRANSMISSION_AVAILABLE: false,
        }),
        makeRow({
          ...base,
          FORWARD_INLINE_SSR: true,
          GPU_DRIVEN_SCENE_INDEX_AVAILABLE: true,
          TRANSMISSION_AVAILABLE: false,
        }),
      ],
    };

    const inlineOnly = selectForwardInlineSsrPrewarmVariants(entry, true);
    expect(inlineOnly).toHaveLength(2);
    expect(inlineOnly.every((v) => v.defines.FORWARD_INLINE_SSR === true)).toBe(true);

    const prewarm = selectStandardPbrTransmissionPrewarmVariants(entry, true);
    expect(
      prewarm.some(
        (v) => v.defines.TRANSMISSION_AVAILABLE === false && v.defines.FORWARD_INLINE_SSR === false,
      ),
    ).toBe(true);
    expect(
      prewarm.some(
        (v) => v.defines.TRANSMISSION_AVAILABLE === true && v.defines.FORWARD_INLINE_SSR === false,
      ),
    ).toBe(true);
    expect(prewarm.filter((v) => v.defines.FORWARD_INLINE_SSR === true)).toHaveLength(2);
  });
});
