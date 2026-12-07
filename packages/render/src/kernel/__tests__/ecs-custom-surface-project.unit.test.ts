import type {
  KernelSceneSource,
  KernelStandardCustomShaderOptions,
} from '@forgeax/engine-render-kernel';
import { ShaderRegistry } from '@forgeax/engine-shader';
import { ok } from '@forgeax/engine-types';
import { describe, expect, it } from 'vitest';
import { Materials } from '../../materials';
import { EcsCustomSurfaceSync } from '../ecs-custom-surface-sync';

describe('EcsCustomSurfaceSync project surfaceModule resolution', () => {
  it('resolves template-registered project WGSL, passes objectToWorld varyings, and forwards renderState', () => {
    const registry = new ShaderRegistry({ manifestUrl: undefined });
    const wgsl = `
#define_import_path game::elemental_surface
#import forgeax_material::parameters::{material}
#import forgeax_material::surface_v1::{SurfaceData, SurfaceInput}
fn evaluate_surface(input: SurfaceInput) -> SurfaceData {
  let scale = length(input.objectToWorld[1]);
  let pulse = sin(input.frameTime) * 0.5 + 0.5;
  return surfaceEmissionOnly(input, material.glowTone.rgb * scale * pulse);
}
`;
    registry.registerProjectSourceModules({ 'game::elemental_surface': wgsl });
    expect(registry.projectSourceModule('game::elemental_surface')).toBe(wgsl);

    // Verify propagation across forkForDevice and installMaterialArtifactsFrom.
    const forked = registry.forkForDevice({} as never);
    expect(forked.projectSourceModule('game::elemental_surface')).toBe(wgsl);

    const target = new ShaderRegistry({ manifestUrl: undefined });
    target.installMaterialArtifactsFrom(registry);
    expect(target.projectSourceModule('game::elemental_surface')).toBe(wgsl);

    let capturedCode = '';
    let capturedOptions: KernelStandardCustomShaderOptions | undefined;
    const fakeSource = {
      registerCustomShader(
        _key: unknown,
        code: string,
        options?: KernelStandardCustomShaderOptions,
      ) {
        capturedCode = code;
        capturedOptions = options;
        return ok(1);
      },
    } as unknown as KernelSceneSource;

    const material = Materials.standard({
      surfaceModule: 'game::elemental_surface',
      renderState: { cullMode: 'none', depthWriteEnabled: true },
      parameters: [{ name: 'glowTone', type: 'color' }],
      values: { glowTone: [1, 0.4, 0.1, 1] },
    });

    const sync = new EcsCustomSurfaceSync();
    const resolved = sync.resolve(fakeSource, material, target, undefined, undefined, 2.5);
    expect(resolved).toBeDefined();
    expect(capturedCode).toContain('out._fx_o2w0 = c0;');
    expect(capturedCode).toContain('mat3x3<f32>(in._fx_o2w0, in._fx_o2w1, in._fx_o2w2)');
    expect(capturedCode).toContain('evaluate_surface(_fx_in)');
    expect(capturedOptions?.cullMode).toBe('none');
    expect(capturedOptions?.depthStencil?.depthWriteEnabled).toBe(true);
    // Final vec4 slot holds elapsedSeconds (2.5) for frameTime.
    expect(resolved?.extraParams[resolved.extraParams.length - 4]).toBeCloseTo(2.5);
  });
});
