// @forgeax/engine-render-kernel public entrypoint.

import type { RhiDevice } from '@forgeax/engine-rhi';
import type {
  KernelBackendMode,
  KernelCreateShaderModuleImmediate,
  RenderKernel,
} from './contract.js';
import { type KernelError, ok, type Result } from './errors.js';
import { loadRenderKernelWasm, WasmRenderKernel } from './wasm-kernel.js';
import {
  unwrapRhiWgpuHandle,
  type WasmWgpuKernelModule,
  WasmWgpuRenderKernel,
} from './wasm-wgpu-kernel.js';

export * from './command-stream.js';
export * from './contract.js';
export * from './dynamic-texture.js';
export * from './errors.js';
export * from './graph/builder.js';
export { KernelGraphCache, type KernelGraphCacheStats } from './graph/cache.js';
export {
  CompiledKernelGraph,
  type KernelGraphExecuteOptions,
  SURFACE_SWAPCHAIN_TARGET,
} from './graph/compiled.js';
export {
  type TemporalHistoryDesc,
  TemporalHistoryPool,
  type TemporalHistorySlot,
} from './graph/temporal-history.js';
export type * from './graph/types.js';
export * from './handles.js';
export * from './hot-path.js';
export * from './pipeline/csm-math.js';
export {
  type EnvironmentCubemapTint,
  float32ToHalf,
  halfToFloat32,
  type PrefilteredEnvCubemapResult,
  prefilterEnvironmentCubemapRgb32f,
  prefilterEnvironmentCubemapRgba16f,
} from './pipeline/env-pmrem.js';
export * from './pipeline/features/atmosphere-sky-feature.js';
export * from './pipeline/features/auto-exposure-feature.js';
export * from './pipeline/features/camera-post-effects-feature.js';
export * from './pipeline/features/debug-draw-feature.js';
export * from './pipeline/features/editor-assistance-feature.js';
export * from './pipeline/features/gtao-feature.js';
export * from './pipeline/features/light-shafts-feature.js';
export * from './pipeline/features/lumen-hwrt-feature.js';
export * from './pipeline/features/oit-composite-feature.js';
export * from './pipeline/features/pcss-contact-shadow-feature.js';
export * from './pipeline/features/planar-reflection-feature.js';
export * from './pipeline/features/smaa-feature.js';
export * from './pipeline/features/smaa-lut.js';
export * from './pipeline/features/ssr-feature.js';
export * from './pipeline/features/stereo-composite-feature.js';
export * from './pipeline/features/subsurface-scatter-feature.js';
export * from './pipeline/features/taa-feature.js';
export * from './pipeline/features/tsr-feature.js';
export * from './pipeline/features/vfx-feature.js';
export * from './pipeline/features/volumetric-fog-feature.js';
export * from './pipeline/features/volumetric-media-feature.js';
export * from './pipeline/features/water-advanced-feature.js';
export {
  computeInterleavedBounds,
  kernelMat4Invert,
  kernelMat4LookAt,
  kernelMat4Multiply,
  kernelMat4Ortho,
  kernelMat4Perspective,
  packKernelMeshChannels,
  packKernelMeshVertices,
  packKernelSkinnedMeshChannels,
  packViewUnprojectParams,
} from './pipeline/math.js';
export {
  KernelSceneSource,
  type KernelSceneSourceCommitOptions,
  type KernelSceneSourceIncrementalInput,
  type KernelSceneSourceSyncMeta,
} from './pipeline/scene-source.js';
export {
  buildKernel4BglCustomShadowWgsl,
  buildKernel4BglCustomSurfaceWgsl,
  buildKernel4BglStandardPbrWgsl,
  buildKernelTonemapShader,
  DEFAULT_FULL_SCENE_SHADER_CAPS,
  KERNEL_VERTEX_LAYOUT_DEBUG_LINES,
  KERNEL_VERTEX_LAYOUT_SKINNED,
  KERNEL_VERTEX_LAYOUT_STANDARD,
  type Kernel4BglCustomSurfaceOptions,
  type Kernel4BglCustomVarying,
  type KernelSceneShaderCaps,
  type KernelStandardPbrSpec,
  type KernelTonemapShaderSpec,
  kernelBloomBlurComputeShader,
  kernelBloomBlurRasterShader,
  kernelBloomExtractComputeShader,
  WGSL_KERNEL_4BGL_DEPTH,
  WGSL_KERNEL_4BGL_NORMAL,
  WGSL_KERNEL_4BGL_PBR,
  WGSL_KERNEL_4BGL_PBR_SKINNED,
  WGSL_KERNEL_4BGL_UNLIT_PRIMITIVE,
  WGSL_KERNEL_BLOOM_BLUR_V,
  WGSL_KERNEL_BLOOM_COMPOSITE,
  WGSL_KERNEL_BLOOM_EXTRACT_H,
  WGSL_KERNEL_DEBUG_LINES,
  WGSL_KERNEL_ENV_BACKGROUND,
  WGSL_KERNEL_ENV_BACKGROUND_CUBE,
  WGSL_KERNEL_FXAA,
  WGSL_KERNEL_SHADOW_DEPTH,
  WGSL_KERNEL_SHADOW_SKINNED,
  WGSL_KERNEL_SKYBOX,
  WGSL_KERNEL_SSAO,
  WGSL_KERNEL_SSAO_MSAA,
  WGSL_KERNEL_TONEMAP_OUTPUT,
  WGSL_KERNEL_UI_LAYER_OVERLAY,
  WGSL_KERNEL_UI_OVERLAY,
  WGSL_KERNEL_UI_OVERLAY_STRAIGHT,
  WGSL_KERNEL_UNIFORM_PBR,
} from './pipeline/shaders.js';
export { kernelLightWalkOpen } from './pipeline/shared-shaders.js';
export * from './pipeline/standard-graph.js';
export { KernelStandardSceneRenderer } from './pipeline/standard-renderer.js';
export type * from './pipeline/types.js';
export * from './pso-key.js';
export * from './rhi-replay.js';
export * from './scene-delta.js';
export { KernelSceneMatrixPages, type KernelSceneMatrixSlot } from './scene-objects.js';
export { loadRenderKernelWasm, WasmRenderKernel } from './wasm-kernel.js';
export * from './wasm-wgpu-kernel.js';

export interface CreateRenderKernelOptions {
  readonly device: RhiDevice;
  /** Synchronous backend shader factory (e.g. `rhi.createShaderModuleImmediate` or recorder-wrapped). */
  readonly createShaderModuleImmediate?: KernelCreateShaderModuleImmediate;
  /** Backend selection (`'auto'` prefers in-WASM `wgpu-wasm` closure when provided, else Rust WASM kernel). */
  readonly backend?: KernelBackendMode | 'auto';
  readonly wasmBytes?: BufferSource;
  /** Optional initialized `@forgeax/engine-wgpu-wasm` module to run the in-WASM closure on `rhi-wgpu` devices. */
  readonly wgpuWasmModule?: WasmWgpuKernelModule;
  /** Capture resolved physical command stream for `rhi-debug` when running in-WASM. */
  readonly captureResolved?: boolean;
}

export async function createRenderKernel(
  options: CreateRenderKernelOptions,
): Promise<Result<RenderKernel, KernelError>> {
  if (options.wgpuWasmModule && unwrapRhiWgpuHandle(options.device) !== undefined) {
    return ok(
      new WasmWgpuRenderKernel(options.device, options.wgpuWasmModule, {
        captureResolved: options.captureResolved,
      }),
    );
  }
  const wasmRes = await loadRenderKernelWasm(options.wasmBytes);
  if (!wasmRes.ok) return wasmRes;
  return ok(
    new WasmRenderKernel(options.device, wasmRes.value, options.createShaderModuleImmediate),
  );
}
