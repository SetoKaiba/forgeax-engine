import { configureNativeMipmapCompiler } from '@forgeax/engine-assets-runtime';
import { nowMs } from '@forgeax/engine-platform';
import type {
  BindGroupLayout,
  ComputePipeline,
  PipelineLibraryManifest,
  RenderPipeline,
  Result,
  RhiDevice,
  ShaderModule,
} from '@forgeax/engine-rhi';
import { RhiError } from '@forgeax/engine-rhi';
import {
  findVariantByKey,
  isShaderTemplateManifestRow,
  type MaterialShaderManifestVariant,
  manifestShaderSource,
  materialShaderPreparedSourceRows,
  materialShaderSource,
  type PipelineGroup2Contract,
  type ShaderCatalog,
  TAA_SCENE_VELOCITY_WGSL,
} from '@forgeax/engine-shader';
import {
  isShaderCompilerProfile,
  type ManifestEntry,
  ShaderSource,
  shaderSourceDescriptor,
  shaderSourceForDescriptor,
} from '@forgeax/engine-types';
import type { GpuResidencyCache } from '../device/gpu-residency';
import { prepareDepthOfFieldBuiltins } from '../features/depth-of-field/depth-of-field-assembly';
import { sceneVelocityComputeSource } from '../features/motion-blur/scene-velocity-motion-blur';
import { postProcessShaderModuleLabel } from '../fullscreen-post-process-pass';
import { createHdrpClusterMembershipBindGroupLayoutDescriptor } from '../hdrp-buffers';
import type { DeviceScope, RhiErrorListenerRegistry } from '../lifecycle';
import {
  deriveStandardClusterReflectedAbi,
  type StandardClusterReflectedAbi,
} from '../light-buffer-layout';
import { isCanonicalStandardPbrMaterialShader, SKIN_MATERIAL_SHADER_ID } from '../pbr-pipeline';
import type { StandardSceneShaderSources } from '../pipeline/standard-deferred-lighting';
import type { StandardOutputContract } from '../pipeline/standard-output/types';
import { STANDARD_CLUSTER_MEMBERSHIP_WGSL } from '../pipeline/standard-pipeline';
import {
  buildLinearLdrMaterialSpecTable,
  buildSpecConstTable,
  type PipelineCache,
  type PipelineSpec,
} from '../pipeline-spec';
import { POINTS_LINES_MATERIAL_SHADER_ID } from '../points-lines/record';
import { createPointsLinesViewBuffer } from '../record/points-lines-view-buffer';
import { INITIAL_VIEW_PASS_RESOURCES } from '../record/render-context';
import { STATIC_SHADOW_DEPTH_CLEAR_SHADER } from '../record/shadow-pass';
import { ShadowViewResources } from '../record/shadow-view-resources';
import type {
  AtmosphereShaderSources,
  DepthPyramidShaderSources,
  SsrShaderSources,
  VolumetricFogShaderSources,
} from '../render-contract';
import { type PipelineState, selectSwapChainFormat } from '../render-system';
import {
  SCENE_VELOCITY_TEMPORAL_LABEL,
  SCENE_VELOCITY_TEMPORAL_WGSL,
} from '../temporal/default-gbuffer-velocity';
import { TRANSMISSION_MERGE_LABEL, TRANSMISSION_MERGE_WGSL } from '../transmission/merge';
import type { RhiBackendPack } from './backend-contract';
import { createExtendedLightingFallbackResources } from './extended-lighting-fallback';
import {
  invokeDeviceCreateShaderModule,
  resolveMaterialShaderVariantSet,
  type SeedShaderModule,
} from './material-shader-policy';
import { prewarmRequiredMaterialShaders } from './material-shader-prewarm';
import {
  type MeshSsboGrowResult,
  type MeshSsboState,
  requireMeshSsboBuffer,
} from './mesh-ssbo-grow';
import type { FullscreenProgramRequirement } from './render-feature-post-processes';
import {
  prewarmMaterialShaderVariants,
  selectHdrpPbrPrewarmVariants,
  selectProbePrewarmVariants,
  selectStandardPbrTransmissionPrewarmVariants,
  type VariantPrewarmAdmission,
} from './shader-prewarm-policy';
import {
  prepareSsrWithDepthPyramid,
  prepareUtilityShaders,
  VOLUMETRIC_FOG_SHADER_STAGES,
} from './utility-shader-prewarm';
import { buildGpuDrivenPbrReadyLayouts, buildGpuDrivenPbrReadyModules } from './webgpu-pbr-ready';
import { createBloomResourceOwner } from './webgpu-ready-bloom';
import { MIPMAP_PREWARM_FORMATS } from './webgpu-ready-contract';
import {
  cachedSpecPipeline,
  createFullscreenPassResources,
  createReadyPipelineDeviceProvider,
  materialModulesById,
  prewarmMaterialSpecPipelines,
  seedLinearLdrMaterialPipelines,
  withMaterialVertexInputs,
} from './webgpu-ready-passes';
import {
  buildReadyPbrLayouts,
  buildUnlitPipelineLayout,
  createAtmosphereFallbackView,
  createIdentityInstanceBuffer,
  createReadyMeshSsboController,
  createReadySamplers,
  createReadySkylightFallback,
  createShadowCasterCascadeBuffer,
  createShadowFallbackView,
  createShadowParamsBuffer,
  createTexelFallback,
  createViewUniformBuffer,
} from './webgpu-ready-resources';
import {
  type CompileShaderModule,
  compileManifestModule,
  compileShaderModule,
  compileSpriteLitModules,
  compileSpriteModules,
  compileUnlitModules,
  createShaderModuleResult,
  deriveReadyDeviceCapabilities,
  type EngineShaderModules,
  emptyEngineShaderModules,
  findEngineManifestEntry,
  findMaterialShaderEntry,
  prepareAtmospherePrograms,
  prepareStandardSceneSources,
  prewarmFullscreenPostProcesses,
  prewarmPointsLinesProgram,
  prewarmShadowCasterModules,
  publishIblPrograms,
  type ResolvedEngineManifestEntries,
  resolveEngineManifestEntries,
  seedPbrSourceAliases,
} from './webgpu-ready-shaders';

export type { MaterialShaderManifestEntry } from '@forgeax/engine-shader';

const manifestShaderSources = (manifest: PipelineLibraryManifest): ShaderSource[] =>
  manifest.shaders.map((d) => shaderSourceForDescriptor(d) ?? new ShaderSource([d.code]));

function manifestModuleIndices(manifest: PipelineLibraryManifest): Set<number> {
  const modules = new Set<number>();
  for (const pipeline of manifest.renderPipelines) {
    modules.add(pipeline.vertex.module);
    if (pipeline.fragment !== undefined) modules.add(pipeline.fragment.module);
  }
  return modules;
}

export async function prepareDevicePipelineLibrary(
  device: RhiDevice,
  manifest: PipelineLibraryManifest,
  shader: Pick<ShaderCatalog, 'materialProgram'>,
  owner?: object,
): Promise<void> {
  if (device.pipelineLibrary === undefined) return;
  const sources = manifestShaderSources(manifest);
  const prepared = await device.pipelineLibrary.prepare(manifest, {
    renderTargetPolicy: 'device-compatible',
    ...(owner === undefined ? {} : { owner }),
    sources,
  });
  if (!prepared.ok) throw prepared.error;
  for (const module of manifestModuleIndices(manifest))
    shader.materialProgram(sources[module] as ShaderSource);
}

const BACKGROUND_ANALYSIS_SLICE_MS = 4;

export async function prepareBackgroundPipelineLibrary(
  device: RhiDevice,
  manifest: PipelineLibraryManifest,
  shader: () => Pick<ShaderCatalog, 'materialProgram'>,
  active: () => boolean,
  report: (cause: unknown) => void,
  owner: object,
  concurrency?: number,
): Promise<void> {
  const library = device.pipelineLibrary;
  if (library === undefined) return;
  let reported = false;
  const fail = (cause: unknown) => {
    if (reported || !active()) return;
    reported = true;
    report(cause);
  };
  const sources = manifestShaderSources(manifest);
  const analyze = async () => {
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    let slice = nowMs();
    for (const module of manifestModuleIndices(manifest)) {
      if (nowMs() - slice >= BACKGROUND_ANALYSIS_SLICE_MS) {
        await new Promise<void>((resolve) => setTimeout(resolve, 0));
        slice = nowMs();
      }
      if (!active()) return;
      const source = sources[module];
      if (source !== undefined) shader().materialProgram(source);
    }
  };
  await Promise.all([
    library
      .prepare(manifest, {
        renderTargetPolicy: 'device-compatible',
        background: true,
        owner,
        ...(concurrency === undefined ? {} : { concurrency }),
        sources,
      })
      .then((prepared) => {
        if (!prepared.ok) fail(prepared.error);
      }, fail),
    analyze().catch(fail),
  ]);
}

function reportSwapChainFormatFallback(
  device: RhiDevice,
  formats: ReturnType<typeof selectSwapChainFormat>,
  errorRegistry: RhiErrorListenerRegistry,
): void {
  if (formats.fallbackReason === undefined || device.caps.backendKind === 'null') return;
  errorRegistry.fire(
    RhiError.unavailable(
      'navigator.gpu.getPreferredCanvasFormat is callable on Channel 2',
      'browser is too old or WebGPU implementation incomplete; falling back to rgba8unorm swap-chain format. Update the UA or use a Channel-3-compatible canvas configuration.',
    ),
  );
}

function requireStandardClusterAbi(
  rhiDevice: RhiDevice,
  registry: ShaderCatalog,
  manifestEntries: readonly ManifestEntry[],
) {
  const abi = resolveStandardClusterAbi(rhiDevice, registry, manifestEntries);
  if (manifestEntries.length > 0 && rhiDevice.caps.backendKind !== 'null' && abi === undefined) {
    throw new RhiError({
      code: 'shader-compile-failed',
      expected:
        'a storage-backed Standard PBR variant publishes source identity, compiler profile, DirectLightSlot, and ClusterUniform reflection',
      hint: 'rebuild the engine shader publication with per-variant Naga shader-reflection/3 metadata; runtime Cluster packing will not guess shader offsets',
    });
  }
  return abi;
}

export async function buildReadyWebGPU(
  rhiDevice: RhiDevice,
  rendererScope: DeviceScope,
  getShader: () => ShaderCatalog,
  gpuStore: GpuResidencyCache,
  asyncCreateShaderModule:
    | ((
        device: RhiDevice,
        desc: { code: string; label?: string | undefined },
      ) => Promise<Result<ShaderModule, RhiError>>)
    | undefined,
  immediateCreateShaderModule: RhiBackendPack['createShaderModuleImmediate'],
  errorRegistry: RhiErrorListenerRegistry,
  requiredMaterialShaders: readonly string[],
  standardPbrShaderUvSetCount: number,
  requiredFullscreenPostProcesses: readonly FullscreenProgramRequirement[],
  setGrowMeshSsboHook: (
    hook: (neededMeshSlots: number, neededMaterialSlots: number) => MeshSsboGrowResult,
    state: MeshSsboState,
  ) => void,
  seedShaderModule: SeedShaderModule,
  seedMaterialShaderPipelineCache: (
    key: string,
    pso: RenderPipeline,
    group2Contract: PipelineGroup2Contract,
  ) => void,
  registerBuiltinOutputPrograms: (source: () => string, nativeSource?: () => string) => void,
  registerBuiltinFxaa: (source: string) => void,
  registerBuiltinAnalyticFog: (source: string | (() => string)) => void,
  registerBuiltinTemporalPostProcesses: (entries: {
    readonly motionBlur?: () => string;
    readonly taaResolve?: () => string;
  }) => void,
  registerBuiltinDepthOfField: Parameters<typeof prepareDepthOfFieldBuiltins>[2],
  setVolumetricFogShaderSources: (
    sources: VolumetricFogShaderSources,
    preparePipelines: boolean,
  ) => void | Promise<void>,
  setSsrShaderSources: (
    sources: SsrShaderSources | undefined,
    pyramid: DepthPyramidShaderSources,
  ) => void,
  setAtmosphereShaderSources: (sources: AtmosphereShaderSources) => void,
  setStandardSceneShaderSources: (sources: StandardSceneShaderSources) => void,
  admitsVariant: VariantPrewarmAdmission,
  initialOutputContract: StandardOutputContract | undefined,
): Promise<PipelineState> {
  const adoptPersistent = <T>(
    kind: 'buffer' | 'texture',
    created: Result<T, RhiError>,
    destroy: (resource: T) => Result<void, RhiError>,
  ): Result<T, RhiError> => {
    if (created.ok)
      rendererScope._adopt(kind, created.value, (resource) => {
        const result = destroy(resource);
        if (!result.ok) errorRegistry.fire(result.error);
      });
    return created;
  };
  const createPersistentBuffer: RhiDevice['createBuffer'] = (d) =>
    adoptPersistent('buffer', rhiDevice.createBuffer(d), (b) => rhiDevice.destroyBuffer(b));
  const createPersistentTexture: RhiDevice['createTexture'] = (d) =>
    adoptPersistent('texture', rhiDevice.createTexture(d), (t) => rhiDevice.destroyTexture(t));
  const caps = deriveReadyDeviceCapabilities(rhiDevice);
  const atmosphereFallbackView = caps.atmosphere
    ? createAtmosphereFallbackView(rhiDevice, createPersistentTexture)
    : undefined;
  const surfaceViewFormats =
    (rhiDevice as unknown as { readonly surfaceViewFormats?: boolean }).surfaceViewFormats ??
    !caps.webgl2Downlevel;
  const swapChainFormats = selectSwapChainFormat(caps.storageBuffer, surfaceViewFormats);
  reportSwapChainFormatFallback(rhiDevice, swapChainFormats, errorRegistry);

  const registry = getShader();
  const manifestEntries: ManifestEntry[] = [...registry.entries()];
  const standardClusterAbi = requireStandardClusterAbi(rhiDevice, registry, manifestEntries);
  if (rhiDevice.caps.backendKind === 'null' && manifestEntries.length === 0) {
    registerBuiltinOutputPrograms(
      () => '',
      () => '',
    );
  }
  const compileModule: CompileShaderModule = (code, label, expected, hint) =>
    compileShaderModule(rhiDevice, asyncCreateShaderModule, code, label, expected, hint);
  const compileAndSeed = async (
    source: string | ShaderSource,
    label: string,
    expected: string,
    hint: string,
    extraSeedLabel?: string,
  ): Promise<ShaderModule> => {
    const mod = await compileModule(source, label, expected, hint);
    seedShaderModule(label, mod, source);
    if (extraSeedLabel !== undefined) seedShaderModule(extraSeedLabel, mod, source);
    return mod;
  };
  const compileUtilityShader = (label: string, source: string | ShaderSource, context: string) =>
    compileModule(
      source,
      label,
      `${context} shader module '${label}' compiled`,
      `inspect manifest WGSL for '${label}' and check device.features`,
    );
  const canCreateSceneModulesOnDemand =
    rhiDevice.caps.backendKind === 'webgpu' && immediateCreateShaderModule !== undefined;
  const utilityCompiler = canCreateSceneModulesOnDemand ? undefined : compileUtilityShader;

  const prewarmUtilityPrograms = async (): Promise<void> => {
    const computeStorageTexture = rhiDevice.caps.compute && rhiDevice.caps.storageTexture;
    if (computeStorageTexture) {
      const sources = await prepareUtilityShaders(
        'volumetric fog',
        VOLUMETRIC_FOG_SHADER_STAGES,
        manifestEntries,
        utilityCompiler === undefined
          ? undefined
          : (l, s) => utilityCompiler(l, s, 'volumetric fog'),
        seedShaderModule,
      );
      if (sources !== undefined)
        await setVolumetricFogShaderSources(sources, !canCreateSceneModulesOnDemand);
    }
    if (rhiDevice.caps.rgba16floatRenderable) {
      const sources = await prepareSsrWithDepthPyramid(
        manifestEntries,
        utilityCompiler,
        seedShaderModule,
        computeStorageTexture ? 'compute' : 'fragment',
      );
      if (sources !== undefined) setSsrShaderSources(sources.ssr, sources.pyramid);
      if (!canCreateSceneModulesOnDemand) {
        const merge = await compileUtilityShader(
          TRANSMISSION_MERGE_LABEL,
          TRANSMISSION_MERGE_WGSL,
          'stock transmission',
        );
        seedShaderModule(TRANSMISSION_MERGE_LABEL, merge, TRANSMISSION_MERGE_WGSL);
      }
    }
    const scenePrograms = await prepareStandardSceneSources(
      registry,
      utilityCompiler,
      seedShaderModule,
      caps,
    );
    if (scenePrograms !== undefined) setStandardSceneShaderSources(scenePrograms);
    const atmosphere = await prepareAtmospherePrograms(
      manifestEntries,
      utilityCompiler,
      seedShaderModule,
    );
    if (atmosphere !== undefined) setAtmosphereShaderSources(atmosphere);
  };

  const hasNativeMaterialTemplate = (identifier: string): boolean => {
    if (!canCreateSceneModulesOnDemand) return false;
    const entry = registry.materialShaderManifestEntry(identifier);
    return entry !== undefined && isShaderTemplateManifestRow(entry);
  };

  const compileStandardPbr = async (
    entries: ResolvedEngineManifestEntries,
  ): Promise<{
    pbr: ShaderModule | null;
    gpuDrivenPbrPrograms: EngineShaderModules['gpuDrivenPbrPrograms'];
  }> => {
    const source = hasNativeMaterialTemplate('forgeax::default-standard-pbr')
      ? undefined
      : manifestShaderSource(entries.pbr);
    const pbrModule =
      source === undefined
        ? null
        : await compileModule(
            source,
            'pbr',
            'PBR shader module compiled',
            'inspect manifest pbr entry composed wgsl; check device.features',
          );
    if (source !== undefined && pbrModule !== null)
      seedShaderModule('module-forgeax::default-standard-pbr', pbrModule, source);
    const pbrManifestEntry = findMaterialShaderEntry(registry, 'forgeax::default-standard-pbr');
    const gpuDrivenModules = await buildGpuDrivenPbrReadyModules({
      registry,
      device: rhiDevice,
      storageBufferCapable: caps.storageBuffer,
      asyncCreateShaderModule,
      pbrSkinEntry: entries.pbrSkin,
      immediateCreateShaderModule,
      pbrManifestEntry,
      pbrSkinManifestEntry:
        findMaterialShaderEntry(registry, SKIN_MATERIAL_SHADER_ID) ??
        findMaterialShaderEntry(registry, 'forgeax::default-standard-pbr-skin'),
      extendedLightingShaderAvailable: caps.extendedLighting,
      directionalPcssAvailable: caps.directionalPcss,
      projectorAvailable: caps.projector,
      seedShaderModule,
      admitsVariant,
    });
    if (source === undefined || pbrModule === null)
      return { pbr: null, gpuDrivenPbrPrograms: gpuDrivenModules.gpuDrivenPbrPrograms };
    const pbrVariant =
      pbrManifestEntry === undefined
        ? undefined
        : materialShaderPreparedSourceRows(pbrManifestEntry).find(
            (v): v is MaterialShaderManifestVariant =>
              'definesKey' in v && materialShaderSource(v).sameText(source),
          );
    if (pbrVariant !== undefined)
      seedShaderModule(
        `module-forgeax::default-standard-pbr#${pbrVariant.definesKey}`,
        pbrModule,
        source,
      );
    if (
      immediateCreateShaderModule === undefined &&
      pbrManifestEntry !== undefined &&
      !isShaderTemplateManifestRow(pbrManifestEntry)
    ) {
      await prewarmMaterialShaderVariants(
        'forgeax::default-standard-pbr',
        [
          ...selectStandardPbrTransmissionPrewarmVariants(
            pbrManifestEntry,
            caps.storageBuffer,
            caps.directionalPcss,
            caps.projector,
            caps.extendedLighting,
            caps.atmosphere,
          ),
          ...selectHdrpPbrPrewarmVariants(
            pbrManifestEntry,
            caps.storageBuffer,
            caps.extendedLighting,
            true,
            caps.directionalPcss,
            caps.projector,
            caps.atmosphere,
          ),
          ...selectProbePrewarmVariants(
            pbrManifestEntry,
            caps.storageBuffer,
            caps.extendedLighting,
            true,
            caps.directionalPcss,
            caps.projector,
            caps.webgl2Downlevel,
            caps.atmosphere,
          ),
        ],
        new Map<string, ShaderModule>([[entries.pbr.wgsl, pbrModule]]),
        (variant, label) =>
          createShaderModuleResult(
            rhiDevice,
            asyncCreateShaderModule,
            variant.composedWgsl,
            label,
            `Standard PBR variant ${variant.definesKey || '<default>'} compiled`,
            'inspect the selected Standard PBR variant WGSL and device.features',
          ),
        seedShaderModule,
        admitsVariant,
      );
    }
    return { pbr: pbrModule, gpuDrivenPbrPrograms: gpuDrivenModules.gpuDrivenPbrPrograms };
  };

  const prewarmPostProcessPrograms = async (
    entries: ResolvedEngineManifestEntries,
  ): Promise<void> => {
    const prewarmTemporal = async (entry: ManifestEntry | undefined, id: string): Promise<void> => {
      if (entry === undefined) return;
      await compileAndSeed(
        entry.wgsl,
        postProcessShaderModuleLabel(entry.wgsl),
        `${id} shader module compiled (unified post-process prewarm)`,
        `inspect manifest ${id} entry composed wgsl; check device.features`,
      );
    };
    if (!canCreateSceneModulesOnDemand) {
      await compileAndSeed(
        entries.tonemap.wgsl,
        postProcessShaderModuleLabel(entries.tonemap.wgsl),
        'tonemap shader module compiled (unified post-process prewarm)',
        'inspect manifest tonemap entry composed wgsl; check device.features',
      );
    }
    const nativeOutput = findEngineManifestEntry(
      registry,
      manifestEntries,
      'forgeax::standard-output-v2',
    );
    registerBuiltinOutputPrograms(
      () => entries.tonemap.wgsl,
      nativeOutput === undefined ? undefined : () => nativeOutput.wgsl,
    );
    if (
      !canCreateSceneModulesOnDemand &&
      nativeOutput !== undefined &&
      initialOutputContract === 'standard-output-v2'
    ) {
      await compileAndSeed(
        nativeOutput.wgsl,
        postProcessShaderModuleLabel(nativeOutput.wgsl),
        'selected native output shader module compiled',
        'inspect the selected Standard output source and device capabilities',
      );
    }
    const analyticFog = findEngineManifestEntry(registry, manifestEntries, 'forgeax::analytic-fog');
    if (analyticFog !== undefined) registerBuiltinAnalyticFog(() => analyticFog.wgsl);
    if (!canCreateSceneModulesOnDemand) {
      if (entries.motionBlur !== undefined) {
        await prewarmTemporal(entries.motionBlur, 'forgeax.motion-blur');
        if (
          rhiDevice.caps.compute &&
          rhiDevice.caps.storageBuffer &&
          rhiDevice.caps.storageTexture
        ) {
          await compileAndSeed(
            sceneVelocityComputeSource(),
            'motion-blur-tile-summary',
            'scene-velocity Motion Blur compute shader module compiles before the first temporal frame',
            'inspect the Motion Blur depth, velocity and scene-view bindings',
            'motion-blur',
          );
        }
      }
      if (entries.taaResolve !== undefined) {
        await prewarmTemporal(entries.taaResolve, 'forgeax.taa-resolve');
        await compileAndSeed(
          TAA_SCENE_VELOCITY_WGSL,
          postProcessShaderModuleLabel(TAA_SCENE_VELOCITY_WGSL),
          'scene-velocity TAA resolve shader module compiled before the first temporal frame',
          'inspect the TAA scene-velocity bindings and device.features',
        );
        await compileAndSeed(
          SCENE_VELOCITY_TEMPORAL_WGSL,
          SCENE_VELOCITY_TEMPORAL_LABEL,
          'scene velocity reconstruction compiles before the first temporal frame',
          'inspect the Standard depth and packed velocity bindings',
        );
      }
    }
    await prepareDepthOfFieldBuiltins(
      manifestEntries,
      canCreateSceneModulesOnDemand ? undefined : prewarmTemporal,
      registerBuiltinDepthOfField,
    );
    const { motionBlur, taaResolve } = entries;
    registerBuiltinTemporalPostProcesses({
      ...(motionBlur === undefined ? {} : { motionBlur: () => motionBlur.wgsl }),
      ...(taaResolve === undefined ? {} : { taaResolve: () => taaResolve.wgsl }),
    });
  };

  const compileEngineModules = async (): Promise<EngineShaderModules> => {
    const entries = resolveEngineManifestEntries(
      registry,
      manifestEntries,
      rhiDevice.caps.backendKind,
      caps,
      canCreateSceneModulesOnDemand,
    );
    publishIblPrograms(entries, rendererScope);
    if (!hasNativeMaterialTemplate(POINTS_LINES_MATERIAL_SHADER_ID))
      await prewarmPointsLinesProgram(registry, compileModule, seedShaderModule);
    await prewarmRequiredMaterialShaders({
      rhiDevice,
      registry,
      asyncCreateShaderModule,
      requiredMaterialShaders,
      seedShaderModule,
    });
    await prewarmFullscreenPostProcesses(
      requiredFullscreenPostProcesses,
      compileModule,
      seedShaderModule,
      canCreateSceneModulesOnDemand,
    );
    await prewarmUtilityPrograms();
    const standard = await compileStandardPbr(entries);
    if (standard.pbr !== null)
      seedPbrSourceAliases(registry, entries.pbr.wgsl, standard.pbr, seedShaderModule);
    const unlit = hasNativeMaterialTemplate('forgeax::default-unlit')
      ? null
      : await compileUnlitModules(registry, compileModule, seedShaderModule, caps, entries.unlit);
    if (!canCreateSceneModulesOnDemand) {
      await compileAndSeed(
        STATIC_SHADOW_DEPTH_CLEAR_SHADER.code,
        STATIC_SHADOW_DEPTH_CLEAR_SHADER.label,
        'static shadow depth-clear shader compiles before the first shadow frame',
        'inspect the static shadow clear program and backend compiler',
      );
    }
    if (!hasNativeMaterialTemplate('forgeax::default-shadow-caster'))
      await prewarmShadowCasterModules(
        registry,
        compileModule,
        seedShaderModule,
        caps,
        entries.shadowCaster,
      );
    await prewarmPostProcessPrograms(entries);
    const sprite = hasNativeMaterialTemplate('forgeax::sprite')
      ? null
      : await compileSpriteModules(registry, compileModule, seedShaderModule, caps, entries.sprite);
    const spriteLit = hasNativeMaterialTemplate('forgeax::sprite-lit')
      ? null
      : await compileSpriteLitModules(
          rhiDevice,
          registry,
          compileModule,
          seedShaderModule,
          caps,
          entries.spriteLit,
        );
    let fxaa: ShaderModule | null = null;
    if (entries.fxaa !== undefined) {
      const source = entries.fxaa.wgsl;
      registerBuiltinFxaa(source);
      if (!canCreateSceneModulesOnDemand) {
        fxaa = await compileModule(
          source,
          'fxaa',
          'fxaa shader module compiled',
          'inspect manifest fxaa entry composed wgsl; check device.features',
        );
        seedShaderModule(postProcessShaderModuleLabel(source), fxaa, source);
      }
    }
    const compileFullscreen = (entry: ManifestEntry | undefined, label: string) =>
      canCreateSceneModulesOnDemand ? null : compileManifestModule(compileModule, entry, label);
    return {
      pbr: standard.pbr,
      unlit,
      sprite,
      spriteLit,
      fxaa,
      skybox: await compileFullscreen(entries.skybox, 'skybox'),
      bloomHorizontal: await compileFullscreen(entries.bloomHorizontal, 'bloom-horizontal'),
      bloomVertical: await compileFullscreen(entries.bloomVertical, 'bloom-vertical'),
      bloomComposite: await compileFullscreen(entries.bloomComposite, 'bloom-composite'),
      ssao: await compileFullscreen(entries.ssao, 'hdrp-ssao'),
      ...(entries.ssao === undefined ? {} : { ssaoSource: entries.ssao.wgsl }),
      gpuDrivenPbrPrograms: standard.gpuDrivenPbrPrograms,
      ...(canCreateSceneModulesOnDemand
        ? {
            fullscreenOnDemand: {
              fxaa: entries.fxaa,
              skybox: entries.skybox,
              bloomHorizontal: entries.bloomHorizontal,
              bloomVertical: entries.bloomVertical,
              bloomComposite: entries.bloomComposite,
              ssao: entries.ssao,
            },
          }
        : {}),
    };
  };

  const hasEnginePublication = manifestEntries.length > 0;
  const modules = hasEnginePublication ? await compileEngineModules() : emptyEngineShaderModules();

  const pbrLayouts = buildReadyPbrLayouts(rhiDevice, caps);
  const unlitPipelineLayout =
    modules.unlit === null
      ? null
      : buildUnlitPipelineLayout(rhiDevice, registry, caps.storageBuffer, pbrLayouts);
  const { hdrpClusterMembershipPipeline, hdrpClusterMembershipBindGroupLayout } =
    await buildClusterMembershipProducer(
      rhiDevice,
      caps.storageBuffer && hasEnginePublication,
      asyncCreateShaderModule,
    );
  const { hdrpMeshBindGroupLayout, hdrpSkinProbePipelineLayout, ...geometryLayouts } =
    buildGpuDrivenPbrReadyLayouts(rhiDevice, caps.storageBuffer, pbrLayouts, hasEnginePublication);

  const queue = rhiDevice.queue;
  const viewUniformBuffer = createViewUniformBuffer(createPersistentBuffer);
  const pointsLinesView = createPointsLinesViewBuffer(rhiDevice, rendererScope);
  const shadowCasterCascadeBuffer = createShadowCasterCascadeBuffer(createPersistentBuffer, queue);
  const meshSsboController = createReadyMeshSsboController(
    rhiDevice,
    rendererScope,
    errorRegistry,
    caps.storageBuffer,
  );
  const meshSsboState = meshSsboController.state;
  requireMeshSsboBuffer(meshSsboState.mesh);
  requireMeshSsboBuffer(meshSsboState.material);
  setGrowMeshSsboHook(meshSsboController.growMeshSsbo, meshSsboController.state);
  const identityInstanceBuffer = createIdentityInstanceBuffer(
    createPersistentBuffer,
    queue,
    caps.storageBuffer,
  );
  const samplers = createReadySamplers(rhiDevice);
  const whiteTexel = new Uint8Array([255, 255, 255, 255]);
  const whiteFallback = (dimension: '2d' | '3d' | '2d-array') =>
    createTexelFallback(
      rhiDevice,
      createPersistentTexture,
      'white',
      'rgba8unorm',
      whiteTexel,
      dimension,
    );
  const fallbackTextureView = whiteFallback('2d').view;
  const extendedLightingFallback = createExtendedLightingFallbackResources(
    {
      createBuffer: createPersistentBuffer,
      createTexture: createPersistentTexture,
      createTextureView: rhiDevice.createTextureView.bind(rhiDevice),
      queue,
    },
    caps.extendedLighting,
  );
  const fallbackNormalTexel = new Uint16Array([0x3800, 0x3800, 0x3c00, 0x3c00]);
  const fallbackNormalTextureView = createTexelFallback(
    rhiDevice,
    createPersistentTexture,
    'normal',
    'rgba16float',
    fallbackNormalTexel,
  ).view;
  const white3d = whiteFallback('3d');
  const whiteArray = whiteFallback('2d-array');
  const shadowParamsBuffer = createShadowParamsBuffer(createPersistentBuffer, queue);
  const skylightFallback = createReadySkylightFallback(
    rhiDevice,
    createPersistentBuffer,
    createPersistentTexture,
  );

  const pipelineCache: PipelineCache = new Map();
  const shaderModuleMap = materialModulesById(modules);
  const pipelineDeviceProvider = createReadyPipelineDeviceProvider(
    rhiDevice,
    modules,
    unlitPipelineLayout,
    pbrLayouts.pipelineLayout,
  );
  const prepareBootSpecs = (specs: readonly PipelineSpec[]) =>
    specs
      .filter((spec) => shaderModuleMap.has(spec.shader.id))
      .map((spec) => withMaterialVertexInputs(registry, spec));
  const runtimeSpecConstTable = prepareBootSpecs(buildSpecConstTable(swapChainFormats.view));
  const runtimeLinearLdrMaterialSpecTable = prepareBootSpecs(
    buildLinearLdrMaterialSpecTable(swapChainFormats.view),
  );
  await prewarmMaterialSpecPipelines(
    [...runtimeSpecConstTable, ...runtimeLinearLdrMaterialSpecTable],
    shaderModuleMap,
    pipelineDeviceProvider,
    pipelineCache,
  );
  seedLinearLdrMaterialPipelines(
    runtimeLinearLdrMaterialSpecTable,
    shaderModuleMap,
    pipelineCache,
    registry,
    seedMaterialShaderPipelineCache,
  );
  const fxaaFormat = caps.storageBuffer ? swapChainFormats.storage : swapChainFormats.view;
  const { prepareBloomModules, ...fullscreenPasses } = hasEnginePublication
    ? createFullscreenPassResources(
        rhiDevice,
        pipelineDeviceProvider,
        pipelineCache,
        modules,
        fxaaFormat,
        createPersistentBuffer,
        immediateCreateShaderModule === undefined
          ? undefined
          : (source, label) =>
              immediateCreateShaderModule(
                rhiDevice,
                shaderSourceDescriptor(source, label),
              ).unwrap(),
        seedShaderModule,
      )
    : {};
  const bloom = createBloomResourceOwner(
    rhiDevice,
    rendererScope,
    errorRegistry,
    pipelineDeviceProvider,
    pipelineCache,
    modules,
    hasEnginePublication,
    prepareBloomModules,
  );

  if (canCreateSceneModulesOnDemand) {
    configureNativeMipmapCompiler(rhiDevice, immediateCreateShaderModule);
  } else if (hasEnginePublication) {
    const formats = rhiDevice.caps.float32Filterable
      ? [...MIPMAP_PREWARM_FORMATS, 'rgba32float' as const]
      : MIPMAP_PREWARM_FORMATS;
    const mipResult = await gpuStore.prewarmMipmapPipeline(rhiDevice, formats);
    if (!mipResult.ok) throw mipResult.error;
  }

  const cachedUnlitPipeline = (isHdr: boolean, sampleCount: 1 | 4): RenderPipeline | null =>
    cachedSpecPipeline(
      runtimeSpecConstTable,
      pipelineCache,
      'forgeax::default-unlit',
      isHdr,
      sampleCount,
    );
  const pipelineState: PipelineState = {
    device: rhiDevice,
    ...(standardClusterAbi === undefined ? {} : { standardClusterAbi }),
    unlitPipeline: cachedUnlitPipeline(false, 1),
    standardPbrShaderUvSetCount,
    unlitPipelineMsaa: cachedUnlitPipeline(false, 4),
    unlitPipelineHdrMsaa: cachedUnlitPipeline(true, 4),
    ...geometryLayouts,
    gpuDrivenPbrPrograms: modules.gpuDrivenPbrPrograms,
    hdrpMeshBindGroupLayout,
    hdrpClusterMembershipPipeline,
    hdrpClusterMembershipBindGroupLayout,
    hdrpSkinProbePipelineLayout,
    format: swapChainFormats.storage,
    colorAttachmentFormat: swapChainFormats.view,
    surfaceProfile: surfaceViewFormats ? 'dual-view' : 'raw-only',
    viewBindGroupLayout: pbrLayouts.viewBgl,
    extendedLightingAvailable: caps.extendedLighting,
    atmosphereAvailable: caps.atmosphere,
    viewLinearSampler: rhiDevice
      .createSampler({
        label: 'view-linear-clamp',
        magFilter: 'linear',
        minFilter: 'linear',
        mipmapFilter: 'linear',
        addressModeU: 'clamp-to-edge',
        addressModeV: 'clamp-to-edge',
        addressModeW: 'clamp-to-edge',
      })
      .unwrap(),
    atmosphereFallbackView,
    atmosphereDistantSkyFallback: caps.atmosphere
      ? createPersistentBuffer({
          label: 'atmosphere-neutral-distant-sky',
          size: 16,
          usage: 0x80,
        }).unwrap()
      : undefined,
    projectorAvailable: caps.projector,
    materialBindGroupLayout: pbrLayouts.materialBgl,
    meshBindGroupLayout: pbrLayouts.meshArrayBgl,
    viewUniformBuffer,
    get pointsLinesViewBuffer() {
      return pointsLinesView.buffer;
    },
    ensurePointsLinesViewCapacity: pointsLinesView.ensureCapacity,
    shadowCasterCascadeBuffer,
    materialUniformBuffer: meshSsboState.material,
    meshStorageBuffer: meshSsboState.mesh,
    instancesBindGroupLayout: pbrLayouts.instancesBgl,
    probeInstancesBindGroupLayout: pbrLayouts.probeInstancesBgl,
    identityInstanceBuffer,
    defaultSampler: samplers.defaultSampler,
    surfaceMediumDepthSampler: samplers.surfaceMediumDepthSampler,
    fallbackTextureView,
    defaultWhiteTextureView: fallbackTextureView,
    defaultNormalTextureView: fallbackNormalTextureView,
    unlitPipelineHdr: cachedUnlitPipeline(true, 1),
    shadowFallbackTextureView: createShadowFallbackView(rhiDevice, createPersistentTexture, '2d'),
    shadowArrayFallbackTextureView: createShadowFallbackView(
      rhiDevice,
      createPersistentTexture,
      '2d-array',
    ),
    defaultWhite3dTexture: white3d.texture,
    defaultWhite3dTextureView: white3d.view,
    defaultWhite2dArrayTextureView: whiteArray.view,
    ...extendedLightingFallback,
    shadowAtlasFallbackTextureView: createShadowFallbackView(
      rhiDevice,
      createPersistentTexture,
      'cube-array',
    ),
    shadowParamsBuffer,
    skylightFallback,
    perPassResources: {
      ...fullscreenPasses,
      shadowSampler: samplers.shadowSampler,
      ...bloom,
      ...INITIAL_VIEW_PASS_RESOURCES,
    },
  };
  Object.assign(pipelineState, { shadowViewResources: new ShadowViewResources(pipelineState) });
  await queue.onSubmittedWorkDone();
  return pipelineState;
}

interface ClusterReflectionPublication {
  readonly hash?: string | undefined;
  readonly sourceDigest?: string | undefined;
  readonly compilerProfile?: ManifestEntry['compilerProfile'];
  readonly reflection?: ManifestEntry['reflection'];
}

function publishedClusterReflection(entry: ClusterReflectionPublication) {
  if (
    typeof entry.hash !== 'string' ||
    !/^[a-f0-9]{8}$/.test(entry.hash) ||
    typeof entry.sourceDigest !== 'string' ||
    !/^[a-f0-9]{64}$/.test(entry.sourceDigest) ||
    !isShaderCompilerProfile(entry.compilerProfile)
  )
    return undefined;
  return entry.reflection;
}

/** Reflect the shared inputs even if no lit material is drawn by this renderer. */
function resolveStandardClusterAbi(
  device: RhiDevice,
  registry: ShaderCatalog,
  manifestEntries: readonly ManifestEntry[],
): StandardClusterReflectedAbi | undefined {
  const probe = manifestEntries.find(
    (entry) => entry.identifier === 'forgeax_standard::cluster_layout_probe',
  );
  if (probe !== undefined)
    return deriveStandardClusterReflectedAbi([publishedClusterReflection(probe)]);
  const reflections: ManifestEntry['reflection'][] = [];
  const backend = device.caps.backendKind;
  for (const entry of registry.materialShaderManifestEntries()) {
    if (!isCanonicalStandardPbrMaterialShader(entry.identifier)) continue;
    if (isShaderTemplateManifestRow(entry)) {
      const key = resolveMaterialShaderVariantSet(
        'CLUSTER_FORWARD_AVAILABLE=true',
        entry,
        backend === 'wgpu-webgl2' ? 'webgpu' : backend,
        true,
        device.limits.maxSampledTexturesPerShaderStage,
      );
      const selected = key === undefined ? undefined : findVariantByKey(entry, key);
      if (selected !== undefined) reflections.push(publishedClusterReflection(selected));
      continue;
    }
    for (const variant of entry.variants)
      if (
        variant.defines.CLUSTER_FORWARD_AVAILABLE === true &&
        variant.defines.STORAGE_BUFFER_AVAILABLE === true
      )
        reflections.push(publishedClusterReflection(variant));
  }
  return deriveStandardClusterReflectedAbi(reflections);
}

/** Optional cluster membership producer; allocation failure retains the CPU binner. */
async function buildClusterMembershipProducer(
  rhiDevice: RhiDevice,
  enabled: boolean,
  asyncCreateShaderModule:
    | ((
        device: RhiDevice,
        desc: { code: string; label?: string | undefined },
      ) => Promise<Result<ShaderModule, RhiError>>)
    | undefined,
) {
  let hdrpClusterMembershipPipeline: ComputePipeline | null = null;
  let hdrpClusterMembershipBindGroupLayout: BindGroupLayout | null = null;
  if (!enabled || !rhiDevice.caps.compute)
    return { hdrpClusterMembershipPipeline, hdrpClusterMembershipBindGroupLayout };
  const producerBgl = rhiDevice.createBindGroupLayout(
    createHdrpClusterMembershipBindGroupLayoutDescriptor(),
  );
  if (producerBgl.ok) hdrpClusterMembershipBindGroupLayout = producerBgl.value;
  const desc = { code: STANDARD_CLUSTER_MEMBERSHIP_WGSL, label: 'hdrp-cluster-membership' };
  const membershipModule = await (asyncCreateShaderModule ?? invokeDeviceCreateShaderModule)(
    rhiDevice,
    desc,
  );
  if (membershipModule.ok && hdrpClusterMembershipBindGroupLayout !== null) {
    const producerLayout = rhiDevice.createPipelineLayout({
      label: 'hdrp-cluster-membership-pl',
      bindGroupLayouts: [hdrpClusterMembershipBindGroupLayout],
    });
    if (!producerLayout.ok) {
      hdrpClusterMembershipBindGroupLayout = null;
    } else {
      const membershipPipeline = rhiDevice.createComputePipeline({
        label: 'hdrp-cluster-membership',
        layout: producerLayout.value,
        compute: { module: membershipModule.value, entryPoint: 'cs_cluster_membership' },
      });
      if (membershipPipeline.ok) hdrpClusterMembershipPipeline = membershipPipeline.value;
    }
  }
  return { hdrpClusterMembershipPipeline, hdrpClusterMembershipBindGroupLayout };
}
