import type { MaterialRenderState } from '@forgeax/engine-types';
import { definedProps } from './gpu-resource';

/** Serialize current state at the existing signature boundary. */
export function renderStateSignature(state: object): string {
  return JSON.stringify(state);
}

/** Affine model parity, independent of translation and nonuniform scale magnitude. */
export function isReflectedTransform(world: Float32Array, offset = 0): boolean {
  const a = world[offset] ?? 0,
    b = world[offset + 4] ?? 0,
    c = world[offset + 8] ?? 0;
  const d = world[offset + 1] ?? 0,
    e = world[offset + 5] ?? 0,
    f = world[offset + 9] ?? 0;
  const g = world[offset + 2] ?? 0,
    h = world[offset + 6] ?? 0,
    i = world[offset + 10] ?? 0;
  return a * (e * i - h * f) - b * (d * i - g * f) + c * (d * h - g * e) < 0;
}

const reflectedStates = new WeakMap<MaterialRenderState, MaterialRenderState>();
const REFLECTED_DEFAULT: MaterialRenderState = Object.freeze({ frontFace: 'cw' as const });

/** Model and view reflections compose by parity; authored material state stays immutable. */
export function reflectedRenderState(
  state: MaterialRenderState | undefined,
  reflected: boolean,
): MaterialRenderState | undefined {
  if (!reflected) return state;
  if (state === undefined) return REFLECTED_DEFAULT;
  // One stable reflected identity per authored state lets per-view caches compare by reference.
  // In-place authored edits are observed by a shallow field check before reuse.
  const frontFace = state.frontFace === 'cw' ? 'ccw' : 'cw';
  let mirrored = reflectedStates.get(state);
  if (mirrored === undefined || !sameReflection(state, mirrored, frontFace)) {
    mirrored = Object.freeze({ ...state, frontFace });
    reflectedStates.set(state, mirrored);
  }
  return mirrored;
}

function sameReflection(
  state: MaterialRenderState,
  mirrored: MaterialRenderState,
  frontFace: 'cw' | 'ccw',
): boolean {
  return mirrored.frontFace === frontFace && sameFields(state, mirrored, 'frontFace');
}

function sameFields(
  state: MaterialRenderState | undefined,
  copy: object | undefined,
  skip?: string,
): boolean {
  if (state === undefined || copy === undefined) return state === undefined && copy === undefined;
  const source = state as Record<string, unknown>,
    target = copy as Record<string, unknown>;
  let count = 0;
  for (const key in source) {
    count++;
    if (key !== skip && source[key] !== target[key]) return false;
  }
  let copied = 0;
  for (const _ in target) copied++;
  return copied === count + (skip !== undefined && source[skip] === undefined ? 1 : 0);
}

/**
 * Clipping caps (ClippingOptions.caps) shade the back faces seen through a cut, so
 * opaque back-culled Standard draws of a capping view rasterize both sides.
 */
export function clippingCapRenderState(
  state: MaterialRenderState | undefined,
  clipping: { readonly planes: readonly unknown[]; readonly caps?: boolean } | undefined,
): MaterialRenderState | undefined {
  if (clipping?.caps !== true || clipping.planes.length === 0) return state;
  if (state?.blend !== undefined || (state?.cullMode ?? 'back') !== 'back') return state;
  return { ...state, cullMode: 'none' };
}

export function transformRenderState(
  state: MaterialRenderState | undefined,
  world: Float32Array,
): MaterialRenderState | undefined {
  return reflectedRenderState(state, isReflectedTransform(world));
}

// Material comparisons describe forward distance, as in Three.js. Only this
// projection converts them to the renderer's native Reverse-Z representation.
const REVERSED_DEPTH_COMPARE: Record<GPUCompareFunction, GPUCompareFunction> = {
  never: 'never',
  less: 'greater',
  equal: 'equal',
  'less-equal': 'greater-equal',
  greater: 'less',
  'not-equal': 'not-equal',
  'greater-equal': 'less-equal',
  always: 'always',
};

/** One material-to-RHI projection for ordinary, prepared and GPU-driven pipelines. */
export function materialColorTarget(
  format: GPUTextureFormat,
  state?: MaterialRenderState,
  index = 0,
): GPUColorTargetState {
  const output = state?.outputs?.[index];
  const blend = state?.outputs === undefined ? state?.blend : output?.blend;
  const writeMask =
    state?.colorWriteMask === undefined
      ? output?.writeMask
      : state.colorWriteMask & (output?.writeMask ?? 15);
  return definedProps({ format, blend, writeMask });
}

export function materialDepthStencil(
  format: GPUTextureFormat,
  state?: MaterialRenderState,
): GPUDepthStencilState {
  return definedProps({
    format,
    depthWriteEnabled: state?.depthWriteEnabled ?? true,
    depthCompare: REVERSED_DEPTH_COMPARE[state?.depthCompare ?? 'less'],
    depthBias: state?.depthBias === undefined ? undefined : -state.depthBias,
    depthBiasSlopeScale:
      state?.depthBiasSlopeScale === undefined ? undefined : -state.depthBiasSlopeScale,
    depthBiasClamp: state?.depthBiasClamp === undefined ? undefined : -state.depthBiasClamp,
    stencilFront: state?.stencil,
    stencilBack: state?.stencil,
    stencilReadMask: state?.stencilReadMask,
    stencilWriteMask: state?.stencilWriteMask,
  });
}

/** Generated casters preserve the material's sidedness, as in UE's CSM path.
 * Entry-surface depth remains an occluder when receiver bias/filter taps move
 * inside a solid near contact. Exit-face depth can report those taps as lit.
 * Explicit double-sided surfaces and custom passes retain their authored state. */
export function shadowCasterRenderState(state: MaterialRenderState = {}): MaterialRenderState {
  return definedProps({
    cullMode: state.cullMode ?? 'back',
    frontFace: state.frontFace,
    depthBias: state.depthBias,
    depthBiasSlopeScale: state.depthBiasSlopeScale,
    depthBiasClamp: state.depthBiasClamp,
  });
}

/** GPU shadow batches preserve the same raster-only state as generated casters.
 * `fog` only selects forward fog and has no meaning in a depth-only shadow pass. */
export function supportsGpuShadowRenderState(state?: MaterialRenderState): boolean {
  if (state === undefined) return true;
  const raster = shadowCasterRenderState(state) ?? {};
  return Object.entries(state).every(
    ([key, value]) => value === undefined || key === 'fog' || key in raster,
  );
}

type DerivedRenderStates = Map<
  string,
  { readonly base: Readonly<Record<string, unknown>> | undefined; readonly value: unknown }
>;
const derivedStates = new WeakMap<object, DerivedRenderStates>();
const UNDEFINED_STATE = {};

/**
 * One stable derived state per authored state and derivation, so identity-keyed
 * pipeline caches hit instead of hashing a fresh object on every draw. In-place
 * authored edits are observed by a shallow field check before reuse.
 */
export function derivedRenderState<T>(
  state: MaterialRenderState | undefined,
  variant: string,
  derive: (state: MaterialRenderState | undefined) => T,
): T {
  const owner = state ?? UNDEFINED_STATE;
  let states = derivedStates.get(owner);
  if (states === undefined) {
    states = new Map();
    derivedStates.set(owner, states);
  }
  const cached = states.get(variant);
  if (cached !== undefined && sameFields(state, cached.base)) return cached.value as T;
  const value = derive(state);
  states.set(variant, { base: state === undefined ? undefined : { ...state }, value });
  return value;
}

const seededDepthState = (state: MaterialRenderState | undefined): MaterialRenderState => ({
  ...state,
  depthCompare: 'less-equal',
  depthWriteEnabled: false,
});
const seededEqualState = (state: MaterialRenderState | undefined): MaterialRenderState => ({
  ...state,
  depthCompare: 'equal',
  depthWriteEnabled: false,
});

function seededDefaultDepthWriter(state: MaterialRenderState | undefined): boolean {
  return state?.depthWriteEnabled !== false && (state?.depthCompare ?? 'less') === 'less';
}

/**
 * Forward `main` over a depth seeded by the identical prepass raster (see
 * the shared primary depth attachment). Default-depth opaque and alpha-masked
 * writers share `@invariant` clip position math with the prepass, so they test
 * `equal` with no depth write and never shade hidden or clipped fragments (UE
 * r.EarlyZPassOnlyMaterialMasking). Non-writing or inclusive `less-equal`
 * writers remain read-only `less-equal`; other comparisons are authored intent.
 */
export function seededDepthRenderState(
  state: MaterialRenderState | undefined,
  alphaMask: boolean,
): MaterialRenderState | undefined {
  if (seededDepthMasked(state, alphaMask) || seededDefaultDepthWriter(state))
    return derivedRenderState(
      state,
      alphaMask ? 'seeded-depth-mask' : 'seeded-depth-equal',
      seededEqualState,
    );
  return (state?.depthCompare ?? 'less') === 'less' || state?.depthCompare === 'less-equal'
    ? derivedRenderState(state, 'seeded-depth', seededDepthState)
    : state;
}

/**
 * The masked branch of seededDepthRenderState: a default-depth alpha-masked
 * writer whose coverage the identical prepass already resolved into depth.
 */
export function seededDepthMasked(
  state: MaterialRenderState | undefined,
  alphaMask: boolean,
): boolean {
  return alphaMask && seededDefaultDepthWriter(state);
}
