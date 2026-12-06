import type {
  GraphBuffer,
  GraphResourceResolver,
  GraphTextureView,
} from '@forgeax/engine-render-graph';
import type {
  BindGroup,
  BindGroupLayout,
  Buffer,
  RhiComputePassEncoder,
  RhiDevice,
  RhiRenderPassEncoder,
  TextureView,
} from '@forgeax/engine-rhi';
import {
  bgBuf,
  bglBuf,
  bglSamp,
  bglTex,
  bgSamp,
  bgView,
  getOrInit,
  STAGE_C,
  STAGE_F,
} from '../assembly/bgl-helpers';
import { CLOUD_LAYER_FEATURE_IDENTITY } from '../cloud/contracts';
import type { RenderFeaturePlannedFrame, RenderFeatureResourceDeclaration } from '../features/plan';
import type { ShadowViewInvalidationReason } from '../inspection-types';
import { SkyPass } from '../record/gpu-pass-timing/sky-pass-names';
import type { _InternalRenderPipelineContext, PipelineState } from '../record/render-context';
import { VIEW_UNIFORM_BYTES } from '../record/view-ubo';
import type { RenderPipelineFrame } from '../render-pipeline';
import { type AtmosphereOptInParameters, stageAtmospherePublish } from './storage';

export interface AtmosphereVisibility {
  readonly directional?: GraphTextureView | undefined;
  readonly cloud?: GraphTextureView | undefined;
}
const layouts = new WeakMap<RhiDevice, BindGroupLayout>();
const STAGE_FC = STAGE_F | STAGE_C;
const ATMOSPHERE_SHADOW_RESET_REASONS = new Set<ShadowViewInvalidationReason>([
  'graph-compiled',
  'first-publication',
  'submit-aborted',
  'configuration-changed',
  'source-changed',
]);

function atmosphereAerialShadowsEnabled(context: _InternalRenderPipelineContext): boolean {
  const source = context.frameState?.environmentFrame?.source;
  if (source?.kind !== 'atmosphere') return true;
  return (source.atmosphere as AtmosphereOptInParameters).aerialPerspectiveShadows !== false;
}

function atmosphereAerialFarShadowOnly(context: _InternalRenderPipelineContext): boolean {
  const source = context.frameState?.environmentFrame?.source;
  if (source?.kind !== 'atmosphere') return false;
  return (source.atmosphere as AtmosphereOptInParameters).aerialPerspectiveFarShadowOnly === true;
}
/** Utility programs share the same visibility inputs as the material View. */
export function atmosphereVisibilityLayout(device: RhiDevice): BindGroupLayout {
  return getOrInit(layouts, device, () =>
    device
      .createBindGroupLayout({
        entries: [
          bglTex(0, STAGE_FC, 'depth', '2d-array'),
          bglSamp(1, STAGE_FC, 'comparison'),
          // The Beer map is RGBA32F; the shader uses textureLoad and manual interpolation.
          bglTex(2, STAGE_FC, 'unfilterable-float'),
          bglSamp(3, STAGE_FC),
          bglBuf(4, STAGE_FC, 'uniform', undefined, VIEW_UNIFORM_BYTES),
        ],
      })
      .unwrap(),
  );
}
export function atmosphereVisibilityGroup(
  frame: RenderPipelineFrame,
  buffer: Buffer,
  offset: number,
  directional?: TextureView,
  cloud?: TextureView,
): BindGroup {
  const state = frame.pipelineState as PipelineState;
  const comparison = state.perPassResources.shadowSampler;
  if (comparison === null) throw new Error('Atmosphere requires the admitted comparison sampler');
  return frame.runtime.device
    .createBindGroup({
      layout: atmosphereVisibilityLayout(frame.runtime.device),
      entries: [
        bgView(0, directional ?? state.shadowArrayFallbackTextureView),
        bgSamp(1, comparison),
        bgView(2, cloud ?? state.defaultWhiteTextureView),
        bgSamp(3, state.viewLinearSampler ?? state.defaultSampler),
        bgBuf(4, buffer, offset, VIEW_UNIFORM_BYTES),
      ],
    })
    .unwrap();
}
export function bindAtmosphereVisibility(
  pass: Pick<RhiRenderPassEncoder | RhiComputePassEncoder, 'setBindGroup'>,
  frame: RenderPipelineFrame,
  resources: GraphResourceResolver,
  parameters: GraphBuffer,
  visibility: AtmosphereVisibility,
): void {
  const context = frame as _InternalRenderPipelineContext;
  const directional =
    visibility.directional !== undefined && atmosphereAerialShadowsEnabled(context)
      ? resources.textureView(visibility.directional).unwrap()
      : undefined;
  pass.setBindGroup(
    1,
    atmosphereVisibilityGroup(
      frame,
      resources.buffer(parameters).unwrap(),
      0,
      directional,
      visibility.cloud === undefined ? undefined : resources.textureView(visibility.cloud).unwrap(),
    ),
  );
}

export function atmosphereVisibilityAccesses(visibility: AtmosphereVisibility) {
  return [visibility.directional, visibility.cloud]
    .filter((v): v is GraphTextureView => v !== undefined)
    .map((resource) => ({ resource, usage: 'sampled-read' as const }));
}

function gpuDirectionalVisibilityDirty(context: _InternalRenderPipelineContext): boolean {
  const gpuViews = context.gpuDrivenShadowViews;
  if (gpuViews === undefined) return context.directionalShadowCacheMiss === 'view-changed';
  const cascadeCount = context.pipelineState.perPassResources.shadowCascadeCount;
  if (cascadeCount <= 0) return false;
  const farIndex = cascadeCount - 1;
  for (let index = 0; index < cascadeCount; index++) {
    const reason = gpuViews.invalidationReason({ kind: 'directional', index });
    if (reason === undefined) continue;
    if (ATMOSPHERE_SHADOW_RESET_REASONS.has(reason)) return true;
    if (index === farIndex && (reason === 'view-changed' || reason === 'static-layer-changed')) {
      return true;
    }
  }
  return false;
}

const cloudVisibilityState = new WeakMap<GraphTextureView, { submittedKey: string | undefined }>();

function hashBytes(seed: number, bytes: Uint8Array | undefined): number {
  if (bytes === undefined) return seed;
  let hash = seed >>> 0;
  for (let i = 0; i < bytes.length; i++) {
    hash ^= bytes[i] as number;
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash;
}

function hashString(seed: number, text: string): number {
  let hash = seed >>> 0;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash;
}

function hashCloudResource(seed: number, resource: RenderFeatureResourceDeclaration): number {
  let hash = hashString(seed, `${resource.kind}:${resource.name}`);
  if (resource.kind !== 'fullscreen-program') return hash;
  hash = hashString(hash, resource.source);
  if (resource.fragmentEntryPoint !== undefined)
    hash = hashString(hash, resource.fragmentEntryPoint);
  hash = hashBytes(hash, resource.params?.defaultValue);
  hash = hashBytes(hash, resource.frameParams);
  if (resource.reads !== undefined) {
    for (const read of resource.reads) {
      hash = hashString(hash, typeof read === 'string' ? read : JSON.stringify(read));
    }
  }
  return hash;
}

function findCloudShadowPlan(
  context: _InternalRenderPipelineContext,
): RenderFeaturePlannedFrame | undefined {
  const plans = context.frameState?.viewFeatures?.work.plans;
  if (plans === undefined) return undefined;
  return plans.find(
    (entry) =>
      entry.featureIdentity === CLOUD_LAYER_FEATURE_IDENTITY &&
      entry.plan.passes.some((pass) => pass.name === SkyPass.cloudShadow),
  );
}

/** Deterministic fingerprint of the active cloud Beer-shadow producer, or undefined if unknown. */
export function atmosphereCloudVisibilityKey(
  frame: RenderPipelineFrame,
  visibility: AtmosphereVisibility,
): string | undefined {
  if (visibility.cloud === undefined) return undefined;
  const context = frame as _InternalRenderPipelineContext;
  const planned = findCloudShadowPlan(context);
  if (planned === undefined) return undefined;
  const programs = new Set<string>();
  for (const pass of planned.plan.passes) {
    if (pass.kind !== 'raster') continue;
    if (pass.name !== SkyPass.cloudShadow && !pass.name.startsWith('cloud-layer-shadow-filter')) {
      continue;
    }
    for (const draw of pass.draws) programs.add(draw.program);
  }
  if (programs.size === 0) return undefined;
  let hash = 0x811c9dc5;
  hash = hashString(hash, `${planned.generation}:${planned.signature}`);
  hash = hashString(hash, context.frameState?.environmentFrame?.environmentSignature ?? '');
  for (const resource of planned.plan.resources) {
    if (programs.has(resource.name)) {
      hash = hashCloudResource(hash, resource);
    }
  }
  return `${planned.generation}:${hash.toString(16)}`;
}

/** Publish the cloud shadow fingerprint for this visibility handle once the frame submits. */
export function stageAtmosphereCloudVisibility(
  frame: RenderPipelineFrame,
  visibility: AtmosphereVisibility,
): void {
  if (visibility.cloud === undefined) return;
  const key = atmosphereCloudVisibilityKey(frame, visibility);
  if (key === undefined) return;
  const cloudView = visibility.cloud;
  let state = cloudVisibilityState.get(cloudView);
  if (state === undefined) {
    state = { submittedKey: undefined };
    cloudVisibilityState.set(cloudView, state);
  }
  const target = state;
  stageAtmospherePublish((frame as _InternalRenderPipelineContext).frameState, () => {
    target.submittedKey = key;
  });
}

function cloudVisibilityDirty(
  frame: RenderPipelineFrame,
  visibility: AtmosphereVisibility,
): boolean {
  if (visibility.cloud === undefined) return false;
  const key = atmosphereCloudVisibilityKey(frame, visibility);
  if (key === undefined) return true;
  return cloudVisibilityState.get(visibility.cloud)?.submittedKey !== key;
}

/** A table caches optical transport only while its visibility generation is unchanged. */
export function atmosphereVisibilityDirty(
  frame: RenderPipelineFrame,
  visibility: AtmosphereVisibility,
): boolean {
  if (cloudVisibilityDirty(frame, visibility)) return true;
  if (visibility.directional === undefined) return false;
  const context = frame as _InternalRenderPipelineContext;
  if (!atmosphereAerialShadowsEnabled(context)) return false;
  if (!atmosphereAerialFarShadowOnly(context)) {
    if (context.directionalShadowCacheMiss !== undefined) return true;
    for (
      let index = 0;
      index < context.pipelineState.perPassResources.shadowCascadeCount;
      index++
    ) {
      if (
        context.gpuDrivenShadowViews?.invalidationReason({ kind: 'directional', index }) !==
        undefined
      )
        return true;
    }
    return false;
  }
  const miss = context.directionalShadowCacheMiss;
  if (miss !== undefined && ATMOSPHERE_SHADOW_RESET_REASONS.has(miss)) return true;
  return gpuDirectionalVisibilityDirty(context);
}
