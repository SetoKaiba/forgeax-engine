import type {
  BindGroupLayout,
  BindGroupLayoutEntry,
  ComputePipeline,
  PipelineLayout,
  RenderPipeline,
  Result,
  RhiDevice,
  RhiError,
  Sampler,
  ShaderModule,
} from '@forgeax/engine-rhi';
import {
  findVariantByKey,
  type PipelineGroup2Contract,
  type ShaderCatalog,
} from '@forgeax/engine-shader';
import { postProcessShaderModuleLabel } from '../fullscreen-post-process-pass';
import { GPU_BUFFER_USAGE_COPY_DST, GPU_BUFFER_USAGE_UNIFORM } from '../gpu-usage';
import { deviceSupportsShaderFloat16, promoteSsaoWgslToFloat16 } from '../pipeline/shader-f16';
import {
  cacheKeyOf,
  getOrBuildPipeline,
  getOrBuildPipelineAsync,
  type PipelineCache,
  type PipelineDeviceProvider,
  type PipelineSpec,
  PipelineSpecError,
} from '../pipeline-spec';
import type {
  FxaaPassResources,
  LegacyGtaoResources,
  LegacySsaoResources,
  PerPassResources,
  SkyboxPassResources,
  SsaoRasterPrograms,
} from '../record/render-context';
import type { DeferredAoNormalLayout } from '../ssao-config';
import { SSAO_SCREEN_PROGRAMS, screenAoInputLayout } from '../ssao-screen-program';
import {
  STANDARD_GBUFFER_COMPACT_PIPELINE_CONSTANTS,
  STANDARD_GBUFFER_V2_PIPELINE_CONSTANTS,
} from '../standard-attachments';
import {
  bglBuf,
  bglSamp,
  bglStorageTex,
  bglTex,
  createBglOrThrow,
  createLayoutOrThrow,
  getOrInit,
  STAGE_C,
  STAGE_F,
} from './bgl-helpers';
import type { SeedShaderModule } from './material-shader-policy';
import { runShimSyncStep } from './renderer-helpers';
import { HDR_COLOR_ATTACHMENT_FORMAT } from './webgpu-ready-contract';
import type { EngineShaderModules } from './webgpu-ready-shaders';

export type PipelineModules = NonNullable<Parameters<typeof getOrBuildPipeline>[3]>;

export function fullscreenPipelineSpec(
  id: string,
  passKind: PipelineSpec['shader']['passKind'],
  colorFormat: PipelineSpec['attachments']['colorFormats'][number],
  sampleCount: PipelineSpec['attachments']['sampleCount'],
): PipelineSpec {
  return {
    shader: { id, passKind, variantSet: undefined },
    attachments: { colorFormats: [colorFormat], depthFormat: undefined, sampleCount },
    geometry: { topology: 'triangle-list', stripIndexFormat: undefined, vertexLayout: {} },
    renderState: { cullMode: 'none' },
  };
}

export function skyboxScenePipelineSpec(
  sampleCount: 1 | 4,
  depthFormat: GPUTextureFormat,
  colorFormat: GPUTextureFormat,
): PipelineSpec {
  const base = fullscreenPipelineSpec('forgeax::skybox::cube', 'skybox', colorFormat, sampleCount);
  return {
    ...base,
    attachments: { ...base.attachments, depthFormat },
    renderState: { ...base.renderState, depthCompare: 'always', depthWriteEnabled: false },
  };
}

export function buildPipelineOrThrow(
  spec: PipelineSpec,
  provider: PipelineDeviceProvider,
  cache: PipelineCache,
  modules: PipelineModules,
  hint: string,
): RenderPipeline {
  try {
    return getOrBuildPipeline(spec, provider, cache, modules) as RenderPipeline;
  } catch (err) {
    if (err instanceof PipelineSpecError) throw err;
    throw new PipelineSpecError({ code: 'pipeline-build-failed', detail: { cause: err }, hint });
  }
}

function fragmentPipelineLabel(
  modules: EngineShaderModules,
  fragmentModule: unknown,
  isHdr: boolean,
  multisampled: boolean,
): string {
  const suffix = isHdr ? '-hdr' : '';
  const labels: readonly [unknown, string][] = [
    [modules.sprite, `sprite-pipeline${suffix}`],
    [modules.spriteLit, `sprite-lit-pipeline${suffix}`],
    [modules.unlit, `pbr-pipeline-unlit${suffix}`],
    [modules.pbr, `pbr-pipeline-standard${suffix}`],
    [modules.fxaa, 'fxaa-pipeline'],
    [modules.skybox, multisampled ? 'skybox-pipeline-msaa' : 'skybox-pipeline'],
    [modules.bloomHorizontal, 'bloom-horizontal-pipeline'],
    [modules.bloomVertical, 'bloom-vertical-pipeline'],
    [modules.bloomComposite, 'bloom-composite-pipeline'],
    [modules.ssao, 'ssao-calc-pipeline'],
  ];
  return labels.find(([mod]) => fragmentModule === mod)?.[1] ?? 'pbr-pipeline';
}

export function createReadyPipelineDeviceProvider(
  device: RhiDevice,
  modules: EngineShaderModules,
  unlitPipelineLayout: PipelineLayout | null,
  pbrPipelineLayout: PipelineLayout,
): PipelineDeviceProvider {
  const normalizeDescriptor = (descriptor: Record<string, unknown>) => {
    const d = { ...descriptor } as Record<string, unknown>;
    if (d.layout === undefined) {
      d.layout =
        unlitPipelineLayout !== null &&
        (d.fragment as { module?: unknown } | undefined)?.module === modules.unlit
          ? unlitPipelineLayout
          : pbrPipelineLayout;
    }
    let label = 'pbr-pipeline';
    if (d.fragment) {
      const f = { ...(d.fragment as Record<string, unknown>) } as Record<string, unknown>;
      const targets = f.targets as Array<Record<string, unknown>> | undefined;
      const isHdr = targets?.[0]?.format === HDR_COLOR_ATTACHMENT_FORMAT;
      label = fragmentPipelineLabel(modules, f.module, isHdr, d.multisample !== undefined);
      if (isHdr && (f.module === modules.sprite || f.module === modules.spriteLit))
        f.entryPoint = 'fs_main_hdr';
      d.fragment = f;
    }
    d.label = (d.label as string | undefined) ?? label;
    return d as Parameters<typeof device.createRenderPipeline>[0];
  };
  const createAsync = device.createRenderPipelineAsync;
  return {
    createRenderPipeline: (descriptor) =>
      device.createRenderPipeline(normalizeDescriptor(descriptor)),
    ...(createAsync === undefined
      ? {}
      : {
          createRenderPipelineAsync: (descriptor: Record<string, unknown>) =>
            createAsync.call(device, normalizeDescriptor(descriptor)),
        }),
  };
}

export function materialModulesById(
  modules: EngineShaderModules,
): ReadonlyMap<string, PipelineModules> {
  const byId = new Map<string, PipelineModules>();
  const pairs: readonly [string, ShaderModule | null][] = [
    ['forgeax::default-unlit', modules.unlit],
    ['forgeax::default-standard-pbr', modules.pbr],
    ['forgeax::sprite', modules.sprite],
    ['forgeax::sprite-lit', modules.spriteLit],
  ];
  for (const [id, mod] of pairs) if (mod !== null) byId.set(id, { vertex: mod, fragment: mod });
  return byId;
}

export function cachedSpecPipeline(
  specs: readonly PipelineSpec[],
  cache: PipelineCache,
  shaderId: string,
  isHdr: boolean,
  sampleCount: 1 | 4,
): RenderPipeline | null {
  const spec = specs.find(
    (entry) =>
      entry.shader.id === shaderId &&
      entry.attachments.sampleCount === sampleCount &&
      (entry.attachments.colorFormats[0] === HDR_COLOR_ATTACHMENT_FORMAT) === isHdr,
  );
  return spec === undefined
    ? null
    : ((cache.get(cacheKeyOf(spec)) ?? null) as RenderPipeline | null);
}

export function withMaterialVertexInputs(
  registry: ShaderCatalog,
  spec: Readonly<PipelineSpec>,
): Readonly<PipelineSpec> {
  const uvSetCount =
    registry.materialArtifact(spec.shader.id)?.program.uvSetCount ??
    registry.materialShaderManifestEntry(spec.shader.id)?.uvSetCount;
  return uvSetCount === undefined
    ? spec
    : { ...spec, geometry: { ...spec.geometry, shaderUvSetCount: uvSetCount } };
}

function group2ContractForSpec(
  registry: ShaderCatalog,
  spec: PipelineSpec,
): PipelineGroup2Contract {
  const material = [...registry.materialShaderManifestEntries()].find(
    (entry) => entry.identifier === spec.shader.id,
  );
  const source =
    material === undefined
      ? undefined
      : spec.shader.variantSet === undefined
        ? material.variants[0]?.composedWgsl
        : findVariantByKey(material, spec.shader.variantSet)?.composedWgsl;
  return registry.materialProgram(source ?? '').group2;
}

export async function prewarmMaterialSpecPipelines(
  specs: readonly PipelineSpec[],
  modulesById: ReadonlyMap<string, PipelineModules>,
  provider: PipelineDeviceProvider,
  cache: PipelineCache,
): Promise<void> {
  const unique = new Map<string, { spec: PipelineSpec; modules: PipelineModules }>();
  for (const spec of specs) {
    const key = cacheKeyOf(spec);
    const modules = modulesById.get(spec.shader.id);
    if (modules !== undefined && !unique.has(key)) unique.set(key, { spec, modules });
  }
  const results = await Promise.allSettled(
    [...unique.values()].map(async ({ spec, modules }) => {
      try {
        await getOrBuildPipelineAsync(spec, provider, cache, modules);
      } catch (error) {
        if (error instanceof PipelineSpecError) throw error;
        throw new PipelineSpecError({
          code: 'pipeline-build-failed',
          detail: { cause: error },
          hint: `Boot-time SPEC_CONST pre-warm failed for shader '${spec.shader.id}'; inspect gpuMessage on the cause`,
        });
      }
    }),
  );
  for (const result of results) if (result.status === 'rejected') throw result.reason;
}

export function seedLinearLdrMaterialPipelines(
  specs: readonly PipelineSpec[],
  modulesById: ReadonlyMap<string, PipelineModules>,
  cache: PipelineCache,
  registry: ShaderCatalog,
  seedMaterialShaderPipelineCache: (
    key: string,
    pso: RenderPipeline,
    group2Contract: PipelineGroup2Contract,
  ) => void,
): void {
  for (const spec of specs) {
    if (modulesById.get(spec.shader.id) === undefined) continue;
    const key = cacheKeyOf(spec);
    const built = cache.get(key);
    if (built !== undefined)
      seedMaterialShaderPipelineCache(
        key,
        built as RenderPipeline,
        group2ContractForSpec(registry, spec),
      );
  }
}

function shimUnwrap<T>(fn: () => Result<T, RhiError>, expected: string, hint: string): T {
  const result = runShimSyncStep(fn, 'webgpu-runtime-error', expected, hint);
  if (!result.ok) throw result.error;
  return result.value;
}

const createShimBgl = (
  device: RhiDevice,
  label: string,
  entries: readonly BindGroupLayoutEntry[],
  name: string,
): BindGroupLayout =>
  shimUnwrap(
    () => device.createBindGroupLayout({ label, entries }),
    `createBindGroupLayout(${name}) succeeded`,
    'check device.limits.maxBindGroupsPerPipelineLayout',
  );

const createSinglePipelineLayout = (
  device: RhiDevice,
  label: string,
  bindGroupLayout: BindGroupLayout,
  expected: string,
  hint: string,
): PipelineLayout =>
  shimUnwrap(
    () => device.createPipelineLayout({ label, bindGroupLayouts: [bindGroupLayout] }),
    expected,
    hint,
  );

const createClampSampler = (device: RhiDevice, label: string, expected: string): Sampler =>
  shimUnwrap(
    () =>
      device.createSampler({
        label,
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
      }),
    expected,
    'check device.limits.maxSamplersPerShaderStage',
  );

export function createFxaaPassResources(
  device: RhiDevice,
  provider: PipelineDeviceProvider,
  cache: PipelineCache,
  fxaaModule: NonNullable<EngineShaderModules['fxaa']>,
  colorFormat: PipelineSpec['attachments']['colorFormats'][number],
): FxaaPassResources {
  const bindGroupLayout = createShimBgl(
    device,
    'fxaa-bgl',
    [bglTex(0, STAGE_F, 'float', '2d'), bglSamp(1, STAGE_F, 'filtering'), bglBuf(2, STAGE_F)],
    'fxaa',
  );
  const layout = createSinglePipelineLayout(
    device,
    'fxaa-pl',
    bindGroupLayout,
    'createPipelineLayout(fxaa) succeeded',
    'verify fxaa BindGroupLayout matches shader @group(0) bindings',
  );
  const pipeline = buildPipelineOrThrow(
    fullscreenPipelineSpec('forgeax::post::fxaa', 'post-process', colorFormat, 1),
    provider,
    cache,
    { vertex: fxaaModule, fragment: fxaaModule, layout },
    'createRenderPipeline (fxaa fullscreen) failed; inspect gpuMessage',
  );
  return {
    fxaaPipeline: pipeline,
    fxaaBindGroupLayout: bindGroupLayout,
    fxaaSampler: createClampSampler(device, 'fxaa-sampler', 'createSampler (fxaa) succeeded'),
  };
}

function buildSkyboxMsaaPipeline(
  provider: PipelineDeviceProvider,
  cache: PipelineCache,
  modules: PipelineModules,
): RenderPipeline | null {
  try {
    return getOrBuildPipeline(
      fullscreenPipelineSpec('forgeax::skybox::cube', 'skybox', HDR_COLOR_ATTACHMENT_FORMAT, 4),
      provider,
      cache,
      modules,
    ) as RenderPipeline;
  } catch (msaaErr) {
    console.warn(
      `[forgeax] skybox MSAA pipeline variant preparation failed; non-MSAA skybox unaffected. (cause: ${String(msaaErr)})`,
    );
    return null;
  }
}

export function createSkyboxPassResources(
  device: RhiDevice,
  provider: PipelineDeviceProvider,
  cache: PipelineCache,
  skyboxModule: NonNullable<EngineShaderModules['skybox']>,
  createPersistentBuffer: RhiDevice['createBuffer'],
): SkyboxPassResources {
  const bindGroupLayout = createShimBgl(
    device,
    'skybox-bgl',
    [
      bglTex(0, STAGE_F, 'float', 'cube'),
      bglSamp(1, STAGE_F, 'filtering'),
      bglBuf(2, STAGE_F),
      bglBuf(3, STAGE_F),
    ],
    'skybox',
  );
  const modules: PipelineModules = {
    vertex: skyboxModule,
    fragment: skyboxModule,
    fragmentEntryPoint: 'skybox_fs',
    layout: createSinglePipelineLayout(
      device,
      'skybox-pl',
      bindGroupLayout,
      'createPipelineLayout(skybox) succeeded',
      'verify skybox BindGroupLayout matches shader @group(0) bindings',
    ),
  };
  const pipeline = getOrBuildPipeline(
    fullscreenPipelineSpec('forgeax::skybox::cube', 'skybox', HDR_COLOR_ATTACHMENT_FORMAT, 1),
    provider,
    cache,
    modules,
  ) as RenderPipeline;
  const rotationBuffer = shimUnwrap(
    () =>
      createPersistentBuffer({
        label: 'skybox-rotation-ubo',
        size: 16,
        usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
        mappedAtCreation: false,
      }),
    'createBuffer (skybox rotation) succeeded',
    'check device.limits.maxUniformBufferBindingSize',
  );
  return {
    skyboxPipeline: pipeline,
    skyboxPipelineMsaa: buildSkyboxMsaaPipeline(provider, cache, modules),
    skyboxScenePipeline: (sampleCount, depthFormat, colorFormat) =>
      getOrBuildPipeline(
        skyboxScenePipelineSpec(sampleCount, depthFormat, colorFormat),
        provider,
        cache,
        modules,
      ) as RenderPipeline,
    skyboxBindGroupLayout: bindGroupLayout,
    skyboxSampler: createClampSampler(device, 'skybox-sampler', 'createSampler (skybox) succeeded'),
    skyboxRotationBuffer: rotationBuffer,
  };
}

const SSAO_BGL_ENTRIES: readonly BindGroupLayoutEntry[] = [
  bglBuf(0, STAGE_F),
  { binding: 1, visibility: STAGE_F, buffer: { type: 'uniform' } },
  bglTex(2, STAGE_F, 'unfilterable-float', '2d'),
  bglSamp(3, STAGE_F, 'non-filtering'),
  bglTex(4, STAGE_F, 'uint', '2d'),
  bglTex(5, STAGE_F, 'depth', '2d'),
  bglSamp(6, STAGE_F, 'non-filtering'),
  bglTex(7, STAGE_F, 'unfilterable-float', '2d'),
  bglSamp(8, STAGE_F, 'non-filtering'),
];

const aoNormalConstants = (layout: DeferredAoNormalLayout | undefined) =>
  layout === 'standard-gbuffer/4'
    ? STANDARD_GBUFFER_COMPACT_PIPELINE_CONSTANTS
    : layout === 'standard-gbuffer/2'
      ? STANDARD_GBUFFER_V2_PIPELINE_CONSTANTS
      : undefined;

export function createLegacySsaoResources(
  device: RhiDevice,
  provider: PipelineDeviceProvider,
  cache: PipelineCache,
  ssaoModule: NonNullable<EngineShaderModules['ssao']>,
  gbufferV2: boolean,
  compactGBuffer: boolean,
): LegacySsaoResources {
  const normalGroup = createShimBgl(device, 'ssao-bgl', SSAO_BGL_ENTRIES, 'ssao');
  const normalLayout = createSinglePipelineLayout(
    device,
    'ssao-pl',
    normalGroup,
    'createPipelineLayout(ssao) succeeded',
    'verify SSAO BindGroupLayout matches shader @group(2) bindings',
  );
  const programs = (
    layout: PipelineLayout,
    group: BindGroupLayout,
    depth: boolean,
    deferred?: DeferredAoNormalLayout,
  ): SsaoRasterPrograms => {
    const build = (stage: 'calc' | 'blur') => {
      const name = `ssao-${stage}${depth ? '-depth' : ''}`;
      const entry = `fs_ssao_${stage}${depth ? '_depth' : ''}`;
      const id =
        deferred === undefined
          ? name
          : `${entry}-${deferred === 'standard-gbuffer/4' ? 'gbuffer-default' : 'gbuffer-v2'}`;
      const spec = fullscreenPipelineSpec(
        `forgeax::post::${id}`,
        'post-process',
        stage === 'calc' ? 'rgba8unorm' : 'r8unorm',
        1,
      );
      const constants = aoNormalConstants(deferred);
      return buildPipelineOrThrow(
        constants === undefined ? spec : { ...spec, shader: { ...spec.shader, constants } },
        provider,
        cache,
        {
          vertex: ssaoModule,
          fragment: ssaoModule,
          vertexEntryPoint: 'vs_ssao',
          fragmentEntryPoint: entry,
          layout,
        },
        deferred === undefined
          ? `createRenderPipeline (${name} fullscreen) failed; inspect gpuMessage`
          : `createRenderPipeline (${entry} ${deferred}) failed`,
      );
    };
    return { layout: group, calc: build('calc'), blur: build('blur') };
  };
  const depthGroup = createBglOrThrow(device, {
    label: 'ssao-depth-bgl',
    entries: SSAO_BGL_ENTRIES.filter((entry) => entry.binding !== 4),
  });
  const depthLayout = createSinglePipelineLayout(
    device,
    'ssao-depth-pl',
    depthGroup,
    'createPipelineLayout(ssao-depth) succeeded',
    'verify the depth-only SSAO layout matches the *_depth entries',
  );
  let compact: SsaoRasterPrograms | undefined;
  let v2: SsaoRasterPrograms | undefined;
  return {
    normal: programs(normalLayout, normalGroup, false),
    depth: programs(depthLayout, depthGroup, true),
    gbuffer(layout) {
      if (layout === 'standard-gbuffer/4') {
        if (compactGBuffer) compact ??= programs(normalLayout, normalGroup, false, layout);
        return compact;
      }
      if (gbufferV2) v2 ??= programs(normalLayout, normalGroup, false, layout);
      return v2;
    },
  };
}

export function createSsaoScreenPrograms(
  device: RhiDevice,
  provider: PipelineDeviceProvider,
  cache: PipelineCache,
  readModule: () => NonNullable<EngineShaderModules['ssao']>,
  readF16Module?: () => ShaderModule | undefined,
): Required<Pick<PerPassResources, 'ssaoScreenPipeline' | 'gtaoScreenComputePipeline'>> {
  const screenPrograms = new Map<
    string,
    ReturnType<NonNullable<PerPassResources['ssaoScreenPipeline']>>
  >();
  const ssaoScreenPipeline: NonNullable<PerPassResources['ssaoScreenPipeline']> = (
    stage,
    normalLayout,
    shaderFloat16,
  ) => {
    const f16Module = shaderFloat16 === true ? readF16Module?.() : undefined;
    const key = `${stage}:${normalLayout ?? 'depth'}${f16Module === undefined ? '' : ':f16'}`;
    return getOrInit(screenPrograms, key, () => {
      const spec = SSAO_SCREEN_PROGRAMS[stage];
      const layout = device
        .createBindGroupLayout({
          label: `ssao-${stage}-bgl`,
          entries: screenAoInputLayout(stage, STAGE_F),
        })
        .unwrap();
      const descriptor = fullscreenPipelineSpec(
        `forgeax::post::ssao-${key}`,
        'post-process',
        spec.format,
        1,
      );
      const constants = aoNormalConstants(normalLayout);
      const module = f16Module ?? readModule();
      const pipeline = buildPipelineOrThrow(
        constants === undefined
          ? descriptor
          : { ...descriptor, shader: { ...descriptor.shader, constants } },
        provider,
        cache,
        {
          vertex: module,
          fragment: module,
          vertexEntryPoint: 'vs_ssao',
          layout: createSinglePipelineLayout(
            device,
            `ssao-${stage}-pl`,
            layout,
            'SSAO Screen Pass',
            'verify the SSAO input contract',
          ),
          fragmentEntryPoint: spec.entry,
        },
        `createRenderPipeline(ssao-${stage}) failed`,
      );
      return { layout, pipeline };
    });
  };
  const gtaoComputePrograms = new Map<
    string,
    { readonly pipeline: ComputePipeline; readonly layout: BindGroupLayout }
  >();
  const gtaoScreenComputePipeline: NonNullable<PerPassResources['gtaoScreenComputePipeline']> = (
    normalLayout,
  ) => {
    const key = normalLayout ?? 'depth';
    return getOrInit(gtaoComputePrograms, key, () => {
      const normal = normalLayout !== undefined;
      const layout = device
        .createBindGroupLayout({
          label: `gtao-compute-${key}-bgl`,
          entries: [
            ...screenAoInputLayout(normal ? 'gtao-normal' : 'gtao-depth', STAGE_C),
            bglStorageTex(22, STAGE_C, 'rgba8unorm', '2d', 'write-only'),
          ],
        })
        .unwrap();
      const constants = aoNormalConstants(normalLayout);
      const pipeline = device
        .createComputePipeline({
          label: `standard-gtao-${key}`,
          layout: createLayoutOrThrow(device, `gtao-compute-${key}-pl`, [layout]),
          compute: {
            module: readModule(),
            entryPoint: normal ? 'cs_gtao_normal' : 'cs_gtao_depth',
            ...(constants === undefined ? {} : { constants }),
          },
        })
        .unwrap();
      return { layout, pipeline };
    });
  };
  return { ssaoScreenPipeline, gtaoScreenComputePipeline };
}

export function createLegacyGtaoResources(
  device: RhiDevice,
  module: ShaderModule,
  gbufferV2: boolean,
): LegacyGtaoResources {
  const layout = createBglOrThrow(device, {
    label: 'gtao-compute-bgl',
    entries: [
      bglBuf(0, STAGE_C),
      bglTex(4, STAGE_C, 'uint', '2d'),
      bglTex(5, STAGE_C, 'depth', '2d'),
      bglStorageTex(9, STAGE_C, 'rgba8unorm', '2d', 'write-only'),
    ],
  });
  const pipelineLayout = createLayoutOrThrow(device, 'gtao-compute-pipeline-layout', [layout]);
  const pipeline = device
    .createComputePipeline({
      label: 'gtao-raw-compute',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'cs_gtao_calc' },
    })
    .unwrap();
  let gbuffer: ComputePipeline | undefined;
  return {
    pipeline,
    layout,
    gbuffer: gbufferV2
      ? () => {
          if (gbuffer === undefined) {
            gbuffer = device
              .createComputePipeline({
                label: 'gtao-raw-compute-gbuffer-v2',
                layout: pipelineLayout,
                compute: {
                  module,
                  entryPoint: 'cs_gtao_calc',
                  constants: STANDARD_GBUFFER_V2_PIPELINE_CONSTANTS,
                },
              })
              .unwrap();
          }
          return gbuffer;
        }
      : undefined,
  };
}

function passResource<T>(
  read: (() => ShaderModule) | undefined,
  build: (module: ShaderModule) => T,
  eager: boolean,
) {
  if (read === undefined) return undefined;
  if (eager) {
    const resources = build(read());
    return () => resources;
  }
  let resources: T | undefined;
  return () => {
    if (resources === undefined) resources = build(read());
    return resources;
  };
}

export function createFullscreenPassResources(
  device: RhiDevice,
  provider: PipelineDeviceProvider,
  cache: PipelineCache,
  modules: EngineShaderModules,
  fxaaColorFormat: PipelineSpec['attachments']['colorFormats'][number],
  createPersistentBuffer: RhiDevice['createBuffer'],
  compile?: (source: string, label: string) => ShaderModule,
  seed?: SeedShaderModule,
) {
  const entries = modules.fullscreenOnDemand;
  function moduleReader(key: keyof NonNullable<typeof entries>, label: string) {
    const compiled = modules[key];
    if (compiled !== null) return () => compiled;
    const entry = entries?.[key];
    if (entry === undefined || compile === undefined) return undefined;
    return () => {
      if (modules[key] === null) modules[key] = compile(entry.wgsl, label);
      const module = modules[key];
      if (key === 'fxaa') seed?.(postProcessShaderModuleLabel(entry.wgsl), module, entry.wgsl);
      return module;
    };
  }
  const ssao = moduleReader('ssao', 'hdrp-ssao');
  let ssaoF16Module: ShaderModule | null | undefined;
  const ssaoF16 =
    ssao === undefined ||
    compile === undefined ||
    modules.ssaoSource === undefined ||
    !deviceSupportsShaderFloat16(device)
      ? undefined
      : (): ShaderModule | undefined => {
          if (ssaoF16Module !== undefined) return ssaoF16Module ?? undefined;
          const source = modules.ssaoSource as string;
          const promoted = promoteSsaoWgslToFloat16(source);
          if (promoted === source) {
            ssaoF16Module = null;
            return undefined;
          }
          const compiled = compile(promoted, 'hdrp-ssao-f16');
          ssaoF16Module = compiled;
          return compiled;
        };
  const prepareBloomModules =
    entries === undefined || compile === undefined
      ? undefined
      : () => {
          const bloomPairs: readonly [
            'bloomHorizontal' | 'bloomVertical' | 'bloomComposite',
            string,
          ][] = [
            ['bloomHorizontal', 'bloom-horizontal'],
            ['bloomVertical', 'bloom-vertical'],
            ['bloomComposite', 'bloom-composite'],
          ];
          for (const [key, label] of bloomPairs) {
            const entry = entries[key];
            if (entry !== undefined && modules[key] === null)
              modules[key] = compile(entry.wgsl, label);
          }
        };
  return {
    getFxaaResources: passResource(
      moduleReader('fxaa', 'fxaa'),
      (module) => createFxaaPassResources(device, provider, cache, module, fxaaColorFormat),
      modules.fxaa !== null,
    ),
    getSkyboxResources: passResource(
      moduleReader('skybox', 'skybox'),
      (module) =>
        createSkyboxPassResources(device, provider, cache, module, createPersistentBuffer),
      modules.skybox !== null,
    ),
    prepareBloomModules,
    ...(ssao === undefined ? {} : createSsaoScreenPrograms(device, provider, cache, ssao, ssaoF16)),
  };
}
