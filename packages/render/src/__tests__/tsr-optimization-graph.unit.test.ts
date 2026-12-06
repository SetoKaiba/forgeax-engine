import { RenderGraphBuilder } from '@forgeax/engine-render-graph';
import type { RhiDevice, Texture } from '@forgeax/engine-rhi';
import {
  createShaderModuleImmediate as createNullShaderModule,
  rhi,
} from '@forgeax/engine-rhi-null';
import {
  TSR_CLAMP_MEASURE_WGSL,
  TSR_FAST_REJECT_WGSL,
  tsrFloat16Source,
} from '@forgeax/engine-shader';
import { describe, expect, it, vi } from 'vitest';
import type {
  RenderPipelineFrame,
  RenderPipelineTarget,
  RenderPipelineTopology,
} from '../render-pipeline';
import { addTsrPasses } from '../tsr/graph';
import { addTsrOpaqueGuide } from '../tsr/opaque';
import { createTsrProgram } from '../tsr/program';
import type { TypedTemporalResolveTargets } from '../typed-render-graph-primitives';

const TEST_SIZE = { width: 64, height: 64 } as const;

function createDummyTargets(
  device: RhiDevice,
  graph: RenderGraphBuilder<RenderPipelineFrame>,
): {
  readonly targets: TypedTemporalResolveTargets;
  readonly opaqueGuide: RenderPipelineTarget;
  readonly textures: Texture[];
} {
  const textures: Texture[] = [];
  const mk = (label: string, format: 'rgba16float' | 'rgba8unorm'): RenderPipelineTarget => {
    const texture = device.createTexture({ label, size: TEST_SIZE, format, usage: 0x1f }).unwrap();
    textures.push(texture);
    const resource = graph
      .importTexture(label, { size: TEST_SIZE, format, usage: 0x1f }, () => texture)
      .unwrap();
    return {
      texture: resource,
      view: graph.view(resource, {}).unwrap(),
      format,
      sampleCount: 1,
    };
  };
  const targets: TypedTemporalResolveTargets = {
    scene: mk('scene', 'rgba16float'),
    depth: mk('depth', 'rgba16float'),
    currentTemporal: mk('current-temporal', 'rgba16float'),
    historyColor: mk('history-color', 'rgba16float'),
    historyTemporal: mk('history-temporal', 'rgba16float'),
    historyStability: mk('history-stability', 'rgba8unorm'),
    writeColor: mk('write-color', 'rgba16float'),
    writeTemporal: mk('write-temporal', 'rgba16float'),
    writeStability: mk('write-stability', 'rgba8unorm'),
  };
  const opaqueGuide = mk('opaque-guide', 'rgba8unorm');
  return { targets, opaqueGuide, textures };
}

async function inspectCompiled(
  build: (
    device: RhiDevice,
    graph: RenderGraphBuilder<RenderPipelineFrame>,
    targets: TypedTemporalResolveTargets,
    opaqueGuide: RenderPipelineTarget,
  ) => void,
) {
  const adapter = (await rhi.requestAdapter()).unwrap();
  const device = (await adapter.requestDevice()).unwrap();
  const graph = new RenderGraphBuilder<RenderPipelineFrame>();
  const { targets, opaqueGuide, textures } = createDummyTargets(device, graph);
  build(device, graph, targets, opaqueGuide);
  const compiled = graph.compile({ device, surfaceSize: TEST_SIZE }).unwrap();
  try {
    return compiled.inspect();
  } finally {
    (await compiled.retire()).unwrap();
    for (const texture of textures) device.destroyTexture(texture).unwrap();
  }
}

describe('TSR render graph optimizations', () => {
  it('uses 2-stage shading half-fusion, r32float moireError, and zero-copy resurrection on compute TSR', async () => {
    const info = await inspectCompiled((_device, graph, targets, opaqueGuide) => {
      expect(addTsrPasses(graph, targets, opaqueGuide, TEST_SIZE, true).ok).toBe(true);
    });
    const passes = info.passes.map((pass) => pass.name);

    expect(passes).toContain('tsr-moire-clamp-measure');
    expect(passes).toContain('tsr-moire-update-history');
    expect(passes).toContain('tsr-clamp-measure');
    expect(passes).toContain('tsr-resurrect-clamp-measure');
    expect(passes).toContain('tsr-reject');

    // Eliminated split passes and 1-in-31 resurrection blit copy pass.
    expect(passes).not.toContain('tsr-moire-clamp');
    expect(passes).not.toContain('tsr-moire-measure');
    expect(passes).not.toContain('tsr-moire-update');
    expect(passes).not.toContain('tsr-moire-history');
    expect(passes).not.toContain('tsr-clamp');
    expect(passes).not.toContain('tsr-measure');
    expect(passes).not.toContain('tsr-resurrect-clamp');
    expect(passes).not.toContain('tsr-resurrect-measure');
    expect(passes).not.toContain('tsr-resurrection-store');

    const flickerError = info.resources.find((res) => res.label === 'tsr-flicker-error');
    expect(flickerError?.format).toBe('r32float');
    for (const eliminated of [
      'tsr-flicker-field',
      'tsr-flicker-update',
      'tsr-clamped-input',
      'tsr-clamped-history',
      'tsr-resurrected-clamped-input',
      'tsr-resurrected-clamped-history',
    ]) {
      expect(info.resources.some((res) => res.label === eliminated)).toBe(false);
    }
  });

  it('retains multi-pass raster fallback with rgba16float moireError and zero-copy resurrection when compute=false', async () => {
    const info = await inspectCompiled((_device, graph, targets, opaqueGuide) => {
      expect(addTsrPasses(graph, targets, opaqueGuide, TEST_SIZE, false).ok).toBe(true);
    });
    const passes = info.passes.map((pass) => pass.name);
    expect(passes).toContain('tsr-moire-clamp');
    expect(passes).toContain('tsr-moire-history');
    expect(passes).toContain('tsr-clamp');
    expect(passes).toContain('tsr-measure');
    expect(passes).not.toContain('tsr-resurrection-store');
    const flickerError = info.resources.find((res) => res.label === 'tsr-flicker-error');
    expect(flickerError?.format).toBe('rgba16float');
  });

  it('runs only dilate, fast-reject, and reconstruct when tsrQuality is fast and skips opaque guide', async () => {
    const info = await inspectCompiled((_device, graph, targets) => {
      const topology = {
        camera: { antialias: 'tsr' },
        standardProfile: { tsrQuality: 'fast' },
        lane: { compute: true, storageTexture: true },
        surface: TEST_SIZE,
      } as unknown as RenderPipelineTopology;
      const opaqueGuide = addTsrOpaqueGuide(graph, topology, targets.scene);
      expect(opaqueGuide.ok).toBe(true);
      if (opaqueGuide.ok) expect(opaqueGuide.value).toBeUndefined();

      const added = addTsrPasses(graph, targets, undefined, TEST_SIZE, true, undefined, undefined, {
        quality: 'fast',
      });
      expect(added.ok).toBe(true);
    });
    const passes = info.passes.map((pass) => pass.name);
    expect(passes).toEqual(['tsr-dilate', 'tsr-fast-reject', 'tsr-reconstruct']);
  });

  it('keeps default WGSL f32-only and gates enable f16 on shaderFloat16 + device feature', async () => {
    expect(TSR_CLAMP_MEASURE_WGSL.includes('enable f16;')).toBe(false);
    expect(TSR_FAST_REJECT_WGSL.includes('enable f16;')).toBe(false);
    const f16Code = tsrFloat16Source(TSR_CLAMP_MEASURE_WGSL);
    expect(f16Code.startsWith('enable f16;\n')).toBe(true);
    expect(f16Code.includes('alias TsrH = f16;')).toBe(true);
    expect(f16Code.includes('bitcast<vec2<f16>>')).toBe(true);

    const adapter = (await rhi.requestAdapter()).unwrap();
    const device = (await adapter.requestDevice()).unwrap();
    const createShaderModule = vi.fn((descriptor: { label?: string; code: string }) =>
      createNullShaderModule(device, descriptor),
    );
    const frame = {
      runtime: { device, immediateShaderModuleFactory: { createShaderModule } },
    } as unknown as RenderPipelineFrame;

    // Default shaderFloat16=false never emits enable f16.
    createTsrProgram(frame, 'clampMeasure', false, false, false, false);
    expect(createShaderModule.mock.calls[0]?.[0].code.includes('enable f16;')).toBe(false);

    // Without 'shader-f16' feature, shaderFloat16=true falls back safely to f32.
    createTsrProgram(frame, 'clampMeasure', false, false, false, true);
    expect(createShaderModule.mock.calls[1]?.[0].code.includes('enable f16;')).toBe(false);

    // With 'shader-f16' feature present, shaderFloat16=true emits enable f16.
    Object.defineProperty(device, 'features', { value: new Set(['shader-f16']) });
    createTsrProgram(frame, 'clampMeasure', false, false, false, true);
    expect(createShaderModule.mock.calls[2]?.[0].code.startsWith('enable f16;\n')).toBe(true);
  });
});
