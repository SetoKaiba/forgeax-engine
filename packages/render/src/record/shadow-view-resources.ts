import type { BindGroup, BindGroupEntry, Sampler, TextureView } from '@forgeax/engine-rhi';
import { bgBuf, bgSamp, bgView } from '../assembly/bgl-helpers';
import {
  FORWARD_HIZ_VIEW_SLOT,
  FORWARD_SSR_COLOR_VIEW_SLOT,
  pushAtmosphereBindingResources,
} from '../environment/bindings';
import { COOKIE_MATRIX_BYTES } from '../prepare/extended-lighting/resources';
import { bindGroupChainLeaf } from './mesh-ssbo';
import type { PipelineState } from './render-context';
import { POINTS_LINES_VIEW_BYTES, VIEW_UNIFORM_BYTES } from './view-ubo';

/** Read the admitted extended View resources once, in the original eager order. */
export function extendedViewLightingResources(
  pipelineState: PipelineState,
  extendedLighting: boolean,
) {
  const {
    iesProfileTextureView,
    cookieTextureView,
    cookieMatrixBuffer,
    ltcLambertTextureView,
    ltcGgxTextureView,
    defaultSampler: sampler,
  } = pipelineState;
  return extendedLighting &&
    iesProfileTextureView !== undefined &&
    cookieTextureView !== undefined &&
    cookieMatrixBuffer !== undefined &&
    ltcLambertTextureView !== undefined &&
    ltcGgxTextureView !== undefined
    ? {
        sampler,
        iesProfileTextureView,
        cookieTextureView,
        ltcLambertTextureView,
        ltcGgxTextureView,
        cookieMatrixBuffer,
      }
    : undefined;
}

type ExtendedViewLighting = ReturnType<typeof extendedViewLightingResources>;

interface ViewLightingInputs {
  readonly storage: boolean;
  readonly projectorAvailable: boolean;
  readonly shadowSampler: Sampler;
  readonly forwardReflections?: boolean;
  readonly extended: ExtendedViewLighting;
  readonly directional: TextureView;
  readonly point: TextureView;
  readonly spot: TextureView;
  readonly cloud: TextureView;
  readonly projector: TextureView;
  readonly projectorSampler: Sampler;
  readonly linearSampler: Sampler;
  readonly hiZ?: TextureView | undefined;
  readonly ssrColor?: TextureView | undefined;
  readonly viewOffset?: number;
  readonly cascadeOffset?: number;
}

/** Main receivers and shadow casters use one View ABI. Only their actual atlas views and uniform windows differ. */
export function appendViewLightingEntries(
  entries: BindGroupEntry[],
  state: PipelineState,
  inputs: ViewLightingInputs,
): void {
  const { extended, viewOffset, cascadeOffset } = inputs;
  entries.push(
    bgBuf(0, state.viewUniformBuffer, viewOffset, VIEW_UNIFORM_BYTES),
    bgView(3, inputs.directional),
    bgSamp(4, inputs.shadowSampler),
  );
  if (inputs.storage)
    entries.push(
      bgView(5, inputs.point),
      bgBuf(6, state.shadowParamsBuffer),
      bgSamp(26, state.surfaceMediumDepthSampler ?? state.defaultSampler),
    );
  entries.push(
    bgBuf(
      7,
      state.shadowCasterCascadeBuffer,
      cascadeOffset,
      cascadeOffset === undefined ? undefined : POINTS_LINES_VIEW_BYTES,
    ),
    bgView(8, inputs.spot),
  );
  if (inputs.forwardReflections || extended !== undefined)
    entries.push(
      bgView(FORWARD_HIZ_VIEW_SLOT, inputs.hiZ ?? state.defaultWhiteTextureView),
      bgView(FORWARD_SSR_COLOR_VIEW_SLOT, inputs.ssrColor ?? state.defaultWhiteTextureView),
    );
  if (extended !== undefined) {
    entries.push(
      bgSamp(9, extended.sampler),
      bgView(11, extended.iesProfileTextureView),
      bgView(12, extended.cookieTextureView),
      bgView(13, extended.ltcLambertTextureView),
      bgView(14, extended.ltcGgxTextureView),
      bgBuf(15, extended.cookieMatrixBuffer, undefined, COOKIE_MATRIX_BYTES),
    );
  } else if (inputs.projectorAvailable) {
    entries.push(bgView(11, inputs.projector), bgSamp(12, inputs.projectorSampler));
  }
  if (extended !== undefined || inputs.projectorAvailable) entries.push(bgView(16, inputs.cloud));
  entries.push(bgSamp(17, inputs.linearSampler));
}

/** One complete ABI projection; borrowed callers reconstruct it from current inputs. */
export function shadowViewBindingKeys(state: PipelineState) {
  const sampler = state.perPassResources.shadowSampler;
  if (sampler === null) return undefined;
  const extended = state.extendedLightingAvailable ?? false;
  const projector = state.projectorAvailable !== false;
  const resources = extendedViewLightingResources(state, extended);
  if (extended && resources === undefined) return undefined;
  const keys: object[] = [state.viewBindGroupLayout];
  pushAtmosphereBindingResources(keys, state);
  keys.push(state.viewUniformBuffer, state.shadowArrayFallbackTextureView);
  const samplerIndex = keys.length;
  keys.push(
    sampler,
    state.shadowAtlasFallbackTextureView,
    state.shadowParamsBuffer,
    state.shadowCasterCascadeBuffer,
    state.surfaceMediumDepthSampler ?? state.defaultSampler,
  );
  if (resources !== undefined)
    keys.push(
      resources.iesProfileTextureView,
      resources.cookieTextureView,
      resources.ltcLambertTextureView,
      resources.ltcGgxTextureView,
      resources.cookieMatrixBuffer,
    );
  if (extended || projector) keys.push(state.defaultWhiteTextureView);
  keys.push(state.defaultSampler);
  return { keys, samplerIndex, extended: resources };
}

/** Issued only by physical PipelineState producers. Fixed resources belong to
 * that device/view lifetime; the sampler can vary. */
export class ShadowViewResources {
  private keys: object[] | undefined;
  private samplerIndex = 0;
  private root: WeakMap<object, unknown> | undefined;
  private leaf: Map<string, BindGroup> | undefined;

  constructor(private readonly owner: PipelineState) {
    this.capture();
  }

  private capture(): void {
    const binding = shadowViewBindingKeys(this.owner);
    if (binding === undefined) return;
    this.keys = binding.keys;
    this.samplerIndex = binding.samplerIndex;
  }

  resolve(
    state: PipelineState,
    root: WeakMap<object, unknown>,
  ): Map<string, BindGroup> | undefined {
    if (state !== this.owner) return undefined;
    const sampler = state.perPassResources.shadowSampler;
    if (sampler === null) return undefined;
    if (this.keys === undefined) this.capture();
    const keys = this.keys;
    if (keys === undefined) return undefined;
    if (keys[this.samplerIndex] !== sampler || root !== this.root || this.leaf === undefined) {
      keys[this.samplerIndex] = sampler;
      this.leaf = bindGroupChainLeaf(root, keys);
      this.root = root;
    }
    return this.leaf;
  }
}
