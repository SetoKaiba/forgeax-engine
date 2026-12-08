import type {
  CookedMaterialRecord,
  MaterialCookProgramContext,
  MaterialRasterSourcePublication,
  MaterialTemplatePublication,
  MaterialTemplateSources,
  SourceCookedMaterialRecord,
} from '@forgeax/engine-pack/material-cook';
import {
  createMaterialArtifactDigest,
  materialProgramContextKey,
  materialRasterSourceSelection,
} from '@forgeax/engine-pack/material-cook';
import {
  type MaterialArtifactConflictError,
  type MaterialArtifactRegistry,
  type MaterialRuntimeArtifact,
  type MaterialShaderSelectionResult,
  type MaterialShaderSourceEntry,
  type MaterialShaderTemplateProgram,
  type MaterialShaderVariantReference,
  materialArtifactConflict,
  type PreparedMaterialShaderTemplate,
  retainMaterialRuntimeArtifact,
  type ShaderError,
  type ShaderRegistry,
  STANDARD_SURFACE_DISCARD_CLIPPING_AXIS,
  STANDARD_SURFACE_DISCARD_LOD_AXIS,
} from '@forgeax/engine-shader';
import type {
  MaterialAsset,
  MaterialParameter,
  MaterialPass,
  MaterialProgramAbi,
  MaterialProgramAddress,
  MaterialRasterSourceInputs,
  MaterialRasterSourceRecipe,
  MaterialStaticSwitches,
  MaterialSurfaceDeclaration,
  MaterialValue,
  ParamSchemaEntry,
  Result,
} from '@forgeax/engine-types';
import {
  canonicalJson,
  createMaterialError,
  projectMaterialParameterSchema,
} from '@forgeax/engine-types';
import type { MaterialLoadError, MaterialReady, SourceMaterialPayload } from './loader';

export type PrepareMaterialSourceProgram = (
  recipe: MaterialRasterSourceRecipe,
) => Promise<Result<Uint8Array, ShaderError>>;

interface SourceMaterialReady {
  readonly record: SourceMaterialPayload['cooked'];
  readonly publication: MaterialRasterSourcePublication;
  readonly inputs: MaterialRasterSourceInputs;
  readonly prepareSource: PrepareMaterialSourceProgram;
}

export interface MaterialRenderPassProjection {
  readonly name: string;
  /** Alternate raster state using a declared source-template pass. */
  readonly templatePass?: string;
  readonly module: string;
  readonly outputs?: import('@forgeax/engine-types').MaterialPass['outputs'];
  readonly vertexEntry?: string;
  readonly fragmentEntry?: string;
  readonly moduleSlots?: Readonly<Record<string, string>>;
  readonly renderState?: Readonly<Record<string, unknown>>;
  readonly programs: readonly {
    readonly context: MaterialCookProgramContext;
    readonly specializationKey: string;
    readonly artifactHash: string;
    readonly address?: MaterialProgramAddress;
    readonly entry?: string;
    readonly abi?: MaterialProgramAbi;
  }[];
}

export interface MaterialRenderProjection {
  readonly materialGuid: string;
  readonly publicationGeneration: number;
  readonly specializationKey: string;
  readonly artifactHash: string;
  readonly passes: readonly MaterialRenderPassProjection[];
  readonly runtimeValues: Readonly<Record<string, MaterialValue | null>>;
  /** Root-published Surface model; Render owns preparation and admission. */
  readonly domain?: import('@forgeax/engine-types').MaterialRootDomain;
  readonly surface?: MaterialSurfaceDeclaration;
  readonly staticSelection: readonly string[];
  readonly sourceTemplate?: DecodedMaterialTemplate;
}

export interface DecodedMaterialTemplate {
  readonly publication: MaterialTemplatePublication;
  readonly sources: MaterialTemplateSources;
}

type ProgramSelection = MaterialRenderPassProjection['programs'][number];
type ResolveTemplate = (
  pass: string,
  context: MaterialCookProgramContext,
  address: MaterialProgramAddress,
  vertexColorAvailable: boolean,
) => ProgramSelection | undefined;
const materialTemplateResolvers = new WeakMap<
  MaterialRenderProjection,
  {
    readonly select: ResolveTemplate;
    readonly owns: (pass: string, key: string) => boolean;
  }
>();
const materialTemplatePrograms = new WeakMap<
  MaterialArtifactRegistry,
  Map<string, ProgramSelection | null>
>();

/** The selection a template program was compiled for, carried by its artifact. */
interface TemplateProgramSelection {
  readonly context: MaterialCookProgramContext;
  readonly address: MaterialProgramAddress;
  readonly vertexColorAvailable: boolean;
  readonly rasterCoverage?: MaterialShaderSelectionResult['rasterCoverage'];
  readonly inlineReflection?: true;
}

/**
 * Per realm: templates bound here by identity, and admitted programs whose
 * template is not bound yet. A program selected in another realm arrives as
 * bytes; its record-time siblings are rebuilt here from the carried selection.
 */
const materialTemplateAdoption = new WeakMap<
  MaterialArtifactRegistry,
  {
    readonly bound: Map<string, (key: string) => void>;
    readonly pending: Map<string, Set<string>>;
  }
>();

function templateAdoption(registry: MaterialArtifactRegistry) {
  let adoption = materialTemplateAdoption.get(registry);
  if (adoption === undefined) {
    adoption = { bound: new Map(), pending: new Map() };
    materialTemplateAdoption.set(registry, adoption);
  }
  return adoption;
}

/** Rebuild the lazy sibling family of template programs this realm received. */
export function adoptReceivedMaterialTemplatePrograms(
  artifactRegistry: MaterialArtifactRegistry,
  keys: Iterable<string>,
): void {
  const adoption = templateAdoption(artifactRegistry);
  for (const key of keys) {
    const identity = artifactRegistry.get(key)?.metadata?.templateIdentity;
    if (typeof identity !== 'string') continue;
    const adopt = adoption.bound.get(identity);
    if (adopt !== undefined) {
      adopt(key);
      continue;
    }
    let waiting = adoption.pending.get(identity);
    if (waiting === undefined) {
      waiting = new Set();
      adoption.pending.set(identity, waiting);
    }
    waiting.add(key);
  }
}

/** Static author choices require their exact admitted publication, including children. */
export function assertMaterialStaticSelection(
  switches: MaterialStaticSwitches | undefined,
  projection: MaterialRenderProjection | undefined,
  material = '<unpublished-static-material>',
): void {
  if (switches === undefined) return;
  const names = Object.keys(switches) as (keyof MaterialStaticSwitches)[];
  if (
    names.length === 0 ||
    (projection !== undefined &&
      names.every((name) =>
        projection.staticSelection.includes(`static-switch:${name}=${switches[name]}`),
      ))
  )
    return;
  const error = createMaterialError('material-specialization-not-cooked', {
    code: 'material-specialization-not-cooked',
    material,
    staticSelection: names.sort().map((name) => `static-switch:${name}`),
  });
  throw Object.assign(new Error(error.message), error);
}

/** Standard parameters whose resources and shading exist only in a cooked program. */
const COOKED_ONLY_PARAMETERS: ReadonlySet<string> = new Set(['planarReflection']);

/** A code-created material cannot select a cooked-only capability: the default program lacks it. */
export function assertMaterialCookedParameters(
  parameters: readonly { readonly name: string }[] | undefined,
  projection: MaterialRenderProjection | undefined,
  material = '<runtime-material>',
): void {
  if (projection !== undefined) return;
  const selection = (parameters ?? [])
    .filter((parameter) => COOKED_ONLY_PARAMETERS.has(parameter.name))
    .map((parameter) => `parameter:${parameter.name}`);
  if (selection.length === 0) return;
  const error = createMaterialError('material-specialization-not-cooked', {
    code: 'material-specialization-not-cooked',
    material,
    staticSelection: selection.sort(),
  });
  throw Object.assign(new Error(error.message), error);
}

export function sameMaterialContext(
  left: MaterialCookProgramContext,
  right: MaterialCookProgramContext,
): boolean {
  if (left === right) return true;
  // Reject other renderer variants before walking the complete closed context.
  if (
    left.backend !== right.backend ||
    left.capability !== right.capability ||
    left.pipeline !== right.pipeline ||
    left.geometry !== right.geometry ||
    left.pass !== right.pass
  )
    return false;
  // Context axes are validated primitive values. Compare their current own
  // fields directly; Cook's canonical ordering is only needed for identities.
  const a = left as unknown as Readonly<Record<string, unknown>>;
  const b = right as unknown as Readonly<Record<string, unknown>>;
  for (const field in a)
    if (Object.hasOwn(a, field) && a[field] !== (Object.hasOwn(b, field) ? b[field] : undefined))
      return false;
  for (const field in b)
    if (Object.hasOwn(b, field) && b[field] !== undefined && !Object.hasOwn(a, field)) return false;
  return true;
}

/** Exact Pass/context lookup; the renderer supplies all domain-owned axes. */
export function selectMaterialPassProgram(
  projection: MaterialRenderProjection,
  passName: string,
  context: MaterialCookProgramContext,
  address: MaterialProgramAddress = 'direct',
  vertexColorAvailable = false,
): MaterialRenderPassProjection['programs'][number] {
  const selected = findMaterialPassProgram(
    projection,
    passName,
    context,
    address,
    vertexColorAvailable,
  );
  if (selected === undefined)
    throw materialProgramSelectionError(
      projection,
      passName,
      context,
      address,
      vertexColorAvailable,
      0,
    );
  return selected;
}

/** Prove the accepted pass owns the selected program, without compiling a program. */
export function materialPassOwnsProgram(
  projection: MaterialRenderProjection,
  passName: string,
  key: string,
): boolean {
  const template = materialTemplateResolvers.get(projection);
  return (
    template?.owns(passName, key) ??
    projection.passes.some(
      (pass) =>
        pass.name === passName &&
        pass.programs.some((program) => program.specializationKey === key),
    )
  );
}

/** Optional exact lookup. Ambiguous publications retain the strict selection error. */
export function findMaterialPassProgram(
  projection: MaterialRenderProjection,
  passName: string,
  context: MaterialCookProgramContext,
  address: MaterialProgramAddress = 'direct',
  vertexColorAvailable = false,
): MaterialRenderPassProjection['programs'][number] | undefined {
  const template = materialTemplateResolvers.get(projection);
  if (template !== undefined)
    return template.select(passName, context, address, vertexColorAvailable);
  const modernPublication = projection.passes.some((pass) =>
    pass.programs.some(
      (program) =>
        program.context.pipeline !== 'ray' &&
        (program.address !== undefined || program.entry !== undefined || program.abi !== undefined),
    ),
  );
  let selected: MaterialRenderPassProjection['programs'][number] | undefined;
  let matches = 0;
  let selectedColor = false;
  for (const pass of projection.passes) {
    if (pass.name !== passName) continue;
    for (const program of pass.programs) {
      if (
        !(context.pipeline === 'ray'
          ? address === 'direct'
          : modernPublication
            ? program.address === address
            : (program.address ?? 'direct') === address) ||
        !sameMaterialContext(program.context, context)
      )
        continue;
      const hasColor =
        program.abi?.vertexInputs.some((input) => input.semantic === 'color') === true;
      if (hasColor && !vertexColorAvailable) continue;
      // Prefer the color ABI if published, independently of program order.
      if (hasColor && !selectedColor) {
        selectedColor = true;
        matches = 0;
      }
      if (hasColor !== selectedColor) continue;
      selected = program;
      matches++;
    }
  }
  if (matches === 0) return undefined;
  if (matches !== 1 || selected === undefined)
    throw materialProgramSelectionError(
      projection,
      passName,
      context,
      address,
      vertexColorAvailable,
      matches,
    );
  return selected;
}

function materialProgramSelectionError(
  projection: MaterialRenderProjection,
  passName: string,
  context: MaterialCookProgramContext,
  address: MaterialProgramAddress,
  vertexColorAvailable: boolean,
  matches: number,
): Error {
  const key = materialProgramContextKey(context);
  return Object.assign(
    new Error(
      `Material ${projection.materialGuid} has no unique published program for ${passName} in ${key}`,
    ),
    {
      code: 'material-specialization-not-cooked',
      expected: 'exactly one program for the selected Pass and renderer context',
      hint: 'cook the required context before rendering this material',
      retryable: false,
      recoveryActions: ['recook-material-publication'],
      detail: {
        guid: projection.materialGuid,
        specializationKey: projection.specializationKey,
        pass: passName,
        context,
        address,
        vertexColorAvailable,
        matches,
      },
    } satisfies MaterialLoadError['error'],
  );
}

/** Project authored MaterialAsset parameters into the runtime shader schema. */
export function materialParametersToParamSchema(
  parameters: readonly MaterialParameter[],
  material = '<runtime>',
): readonly ParamSchemaEntry[] {
  const schema = projectMaterialParameterSchema(parameters, material, 'runtime');
  if (!schema.ok) throw Object.assign(new Error(schema.error.message), schema.error);
  return schema.value;
}

/** Project authored pass module ids onto the renderer's canonical ids. */
export function runtimeMaterialShaderId(
  module: string | undefined,
  passName?: string,
): string | undefined {
  if (
    passName === 'shadow-caster' &&
    (module === 'forgeax_material::standard' || module === 'forgeax::default-standard-pbr')
  )
    return 'forgeax::default-shadow-caster';
  switch (module) {
    case 'forgeax_material::standard':
      return 'forgeax::default-standard-pbr';
    case 'forgeax_material::unlit':
      return 'forgeax::default-unlit';
    case 'forgeax_material::sprite':
      return 'forgeax::sprite';
    case 'forgeax_material::sprite-lit':
      return 'forgeax::sprite-lit';
    default:
      return module;
  }
}

function projectMaterialPass(pass: MaterialPass): Omit<MaterialRenderPassProjection, 'programs'> {
  return {
    name: pass.name,
    module: pass.program.module,
    ...(pass.outputs === undefined ? {} : { outputs: pass.outputs }),
    ...(pass.program.vertexEntry === undefined ? {} : { vertexEntry: pass.program.vertexEntry }),
    ...(pass.program.fragmentEntry === undefined
      ? {}
      : { fragmentEntry: pass.program.fragmentEntry }),
    ...(pass.program.moduleSlots === undefined ? {} : { moduleSlots: pass.program.moduleSlots }),
    ...(pass.renderState === undefined ? {} : { renderState: pass.renderState }),
  };
}

export function projectMaterialRecord(
  record: CookedMaterialRecord | SourceCookedMaterialRecord,
): MaterialRenderProjection {
  return {
    materialGuid: record.materialGuid ?? record.guid,
    publicationGeneration: record.publicationGeneration ?? record.receipt.identity.cookGeneration,
    specializationKey: record.specializationKey ?? record.receipt.identity.artifactDigest,
    artifactHash: record.receipt.identity.artifactDigest,
    passes: record.resolved.passes.map((pass) => ({
      ...projectMaterialPass(pass),
      programs: record.programs.flatMap((program) =>
        program.selections
          .filter((selection) => selection.pass === pass.name)
          .map((selection) => ({
            context: selection.context,
            specializationKey: program.specializationKey,
            artifactHash: program.artifact.digest,
            ...(selection.address === undefined ? {} : { address: selection.address }),
            ...(selection.entry === undefined ? {} : { entry: selection.entry }),
            ...(selection.abi === undefined ? {} : { abi: selection.abi }),
          })),
      ),
    })),
    runtimeValues: record.resolved.values,
    ...(record.resolved.domain === undefined ? {} : { domain: record.resolved.domain }),
    ...(record.resolved.surface === undefined ? {} : { surface: record.resolved.surface }),
    staticSelection: Object.entries(record.resolved.staticSwitches ?? {})
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([name, enabled]) => `static-switch:${name}=${enabled}`),
  };
}

/** Admit a template without constructing any target programs. */
export function projectMaterialTemplate(
  sourceTemplate: DecodedMaterialTemplate,
  generation: number,
  prepared: PreparedMaterialShaderTemplate,
  shaderRegistry: ShaderRegistry,
  artifactRegistry: MaterialArtifactRegistry,
): MaterialRenderProjection {
  const { publication: template } = sourceTemplate;
  const material = template.resolved;
  const { values, ...contract } = material;
  const identity = createMaterialArtifactDigest(
    new TextEncoder().encode(canonicalJson([template.sourceArtifact.digest, contract])),
  );
  const passes = (material.passes ?? []).map((pass) => ({
    ...projectMaterialPass(pass),
    programs: [],
  }));
  const projection: MaterialRenderProjection = {
    materialGuid: template.guid,
    publicationGeneration: generation,
    specializationKey: identity,
    artifactHash: template.sourceArtifact.digest,
    passes,
    runtimeValues: values ?? {},
    sourceTemplate,
    ...(material.domain === undefined ? {} : { domain: material.domain }),
    ...(material.surface === undefined ? {} : { surface: material.surface }),
    staticSelection: Object.entries(material.staticSwitches ?? {})
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([name, enabled]) => `static-switch:${name}=${enabled}`),
  };
  bindMaterialTemplateProjection(projection, prepared, shaderRegistry, artifactRegistry);
  return projection;
}

function bindTemplateRasterCoverage(
  shaderRegistry: ShaderRegistry,
  program: ProgramSelection,
  coverage: MaterialShaderSelectionResult['rasterCoverage'],
  reflection: boolean,
  select: (context: MaterialCookProgramContext) => ProgramSelection | undefined,
): void {
  const context = program.context;
  if (
    (coverage === undefined && !reflection) ||
    context.pipeline === 'ray' ||
    context.viewClipping === true ||
    context.lodCoverage === true ||
    context.inlineReflection === true
  )
    return;
  const lod = coverage === 'clipping-and-lod';
  const clipping = coverage !== undefined;
  const plainMasks = lod ? [0, 1, 2, 3] : clipping ? [0, 2] : [0];
  // Bit 4 is the inline-reflection sibling of each coverage form.
  const masks = reflection ? [...plainMasks, ...plainMasks.map((mask) => mask | 4)] : plainMasks;
  shaderRegistry.installMaterialTemplateVariants(
    program.specializationKey,
    masks.map((mask) => {
      const viewClipping = (mask & 2) !== 0;
      const lodCoverage = (mask & 1) !== 0;
      const inlineReflection = (mask & 4) !== 0;
      return {
        defines: {
          ...(clipping ? { [STANDARD_SURFACE_DISCARD_CLIPPING_AXIS]: viewClipping } : {}),
          ...(lod ? { [STANDARD_SURFACE_DISCARD_LOD_AXIS]: lodCoverage } : {}),
          ...(reflection ? { FORWARD_INLINE_SSR: inlineReflection } : {}),
        },
        select: () => {
          if (mask === 0) return program.specializationKey;
          const selected = select({
            ...context,
            ...(viewClipping ? { viewClipping: true } : {}),
            ...(lodCoverage ? { lodCoverage: true } : {}),
            ...(inlineReflection ? { inlineReflection: true } : {}),
          });
          if (selected === undefined) throw new Error('Material coverage program unavailable');
          return selected.specializationKey;
        },
      };
    }),
  );
}

/** The transported metadata is immutable while each realm owns its selected programs. */
export function bindMaterialTemplateProjection(
  projection: MaterialRenderProjection,
  initial: PreparedMaterialShaderTemplate | undefined,
  shaderRegistry: ShaderRegistry,
  artifactRegistry: MaterialArtifactRegistry,
): void {
  if (materialTemplateResolvers.has(projection)) return;
  const template = projection.sourceTemplate;
  if (template === undefined) return;
  shaderRegistry.registerProjectSourceModules(template.sources.project);
  const { guid, resolved: material } = template.publication;
  const { passes, specializationKey: identity } = projection;
  let prepared = initial;
  const schema = materialParametersToParamSchema(material.parameters ?? [], guid).map((entry) => {
    if (!('default' in entry)) return entry;
    const { default: _, ...parameter } = entry;
    return parameter;
  });
  let accepted = materialTemplatePrograms.get(artifactRegistry);
  if (accepted === undefined) {
    accepted = new Map();
    materialTemplatePrograms.set(artifactRegistry, accepted);
  }
  const install = (
    pass: MaterialRenderPassProjection,
    context: MaterialCookProgramContext,
    address: MaterialProgramAddress,
    program: MaterialShaderTemplateProgram,
    templateSelection: TemplateProgramSelection,
  ): ProgramSelection => {
    const bytes = new TextEncoder().encode(program.wgsl);
    const digest = createMaterialArtifactDigest(bytes);
    const key = createMaterialArtifactDigest(
      new TextEncoder().encode(
        canonicalJson([
          identity,
          pass.templatePass ?? pass.name,
          pass.module,
          materialProgramContextKey(context),
          address,
          digest,
          program.abi,
        ]),
      ),
    );
    const metadata = {
      module: pass.module,
      templateIdentity: identity,
      templatePass: pass.templatePass ?? pass.name,
      templateSelection,
      paramSchema: schema,
      ...(program.abi === undefined ? {} : { abi: program.abi, receipt: program.abi }),
    };
    const artifact =
      artifactRegistry.get(key) ??
      artifactRegistry
        .register(retainMaterialRuntimeArtifact({ key, bytes, digest, metadata }))
        .unwrap();
    if (shaderRegistry.materialArtifactDeclaration(key) === undefined)
      shaderRegistry.installMaterialArtifactBytes(key, {
        bytes: artifact.bytes,
        digest,
        paramSchema: schema,
        ...(program.abi === undefined ? {} : { receipt: program.abi }),
      });
    return {
      context,
      specializationKey: key,
      artifactHash: digest,
      address,
      ...(program.entry === undefined ? {} : { entry: program.entry }),
      ...(program.abi === undefined ? {} : { abi: program.abi }),
    };
  };
  const select: ResolveTemplate = (passName, context, address, vertexColorAvailable) => {
    const pass = passes.find(({ name }) => name === passName);
    if (pass === undefined) return undefined;
    const templatePass = pass.templatePass ?? passName;
    const selection = JSON.stringify([
      identity,
      templatePass,
      materialProgramContextKey(context),
      vertexColorAvailable,
      address,
    ]);
    let known = accepted.get(selection);
    if (known === undefined) {
      prepared ??= shaderRegistry
        .prepareMaterialTemplateFromInitializedCompiler({
          guid,
          material,
          sources: template.sources,
        })
        .unwrap();
      const request = { pass: templatePass, context, vertexColorAvailable };
      const legacy =
        prepared.selectAddress === undefined ? prepared.select(request).unwrap() : undefined;
      const selected = prepared.selectAddress?.(request, address).unwrap();
      const compiled =
        selected?.program ?? (address === 'direct' ? legacy?.direct : legacy?.sceneIndex);
      const rasterCoverage = selected?.rasterCoverage ?? legacy?.rasterCoverage;
      const inlineReflection = (selected?.inlineReflection ?? legacy?.inlineReflection) === true;
      known =
        compiled === undefined
          ? null
          : install(pass, context, address, compiled, {
              context,
              address,
              vertexColorAvailable,
              ...(rasterCoverage === undefined ? {} : { rasterCoverage }),
              ...(inlineReflection ? { inlineReflection: true } : {}),
            });
      accepted.set(selection, known);
      if (known !== null)
        bindTemplateRasterCoverage(
          shaderRegistry,
          known,
          rasterCoverage,
          inlineReflection,
          (next) => select(passName, next, address, vertexColorAvailable),
        );
    }
    return known ?? undefined;
  };
  // A program selected in another realm has no family here until it is adopted.
  const adopt = (key: string): void => {
    const artifact = artifactRegistry.get(key);
    const metadata = artifact?.metadata;
    const carried = metadata?.templateSelection as TemplateProgramSelection | undefined;
    const pass = passes.find(
      ({ name, templatePass }) => (templatePass ?? name) === metadata?.templatePass,
    );
    if (
      artifact === undefined ||
      carried === undefined ||
      pass === undefined ||
      shaderRegistry.materialArtifactDeclaration(key) === undefined
    )
      return;
    bindTemplateRasterCoverage(
      shaderRegistry,
      {
        context: carried.context,
        specializationKey: key,
        artifactHash: artifact.digest ?? key,
        address: carried.address,
      },
      carried.rasterCoverage,
      carried.inlineReflection === true,
      (next) => select(pass.name, next, carried.address, carried.vertexColorAvailable),
    );
  };
  const adoption = templateAdoption(artifactRegistry);
  adoption.bound.set(identity, adopt);
  const waiting = adoption.pending.get(identity);
  if (waiting !== undefined) {
    adoption.pending.delete(identity);
    for (const key of waiting) adopt(key);
  }
  materialTemplateResolvers.set(projection, {
    select,
    owns(pass, key) {
      const metadata = artifactRegistry.get(key)?.metadata;
      const declared = passes.find(({ name }) => name === pass);
      return (
        declared !== undefined &&
        metadata?.templateIdentity === identity &&
        metadata.templatePass === (declared.templatePass ?? declared.name)
      );
    },
  });
}

function conflictError(error: MaterialArtifactConflictError): Error {
  return Object.assign(new Error(`${error.code}: ${error.detail.key}`), error);
}

/**
 * Group the record-time siblings of one program: contexts identical in pass, output,
 * address and vertex-color ABI that differ only in the opt-in axes a draw selects per
 * frame (LOD coverage, receiving-view clipping, inline reflections).
 */
function materialSurfaceCoverageFamilies(
  record: CookedMaterialRecord | SourceCookedMaterialRecord,
): ReadonlyMap<string, readonly MaterialShaderVariantReference[]> {
  const groups = new Map<string, Map<number, string>>();
  for (const program of record.programs)
    for (const selection of program.selections) {
      if (selection.context.pipeline === 'ray') continue;
      const { viewClipping, lodCoverage, inlineReflection, ...context } = selection.context;
      const key = JSON.stringify([
        selection.pass,
        materialProgramContextKey(context),
        selection.address ?? 'direct',
        selection.entry,
        selection.abi?.vertexInputs.some((input) => input.semantic === 'color') === true,
      ]);
      let group = groups.get(key);
      if (group === undefined) {
        group = new Map();
        groups.set(key, group);
      }
      const mask =
        Number(lodCoverage === true) |
        (Number(viewClipping === true) << 1) |
        (Number(inlineReflection === true) << 2);
      const previous = group.get(mask);
      if (previous !== undefined && previous !== program.specializationKey)
        throw new Error('MaterialReady contains ambiguous surface-coverage programs');
      group.set(mask, program.specializationKey);
    }
  // One plain program can serve several groups (the same forward pass under the
  // Forward and the Deferred pipeline). Its family is the union of their
  // siblings; a selection mask naming two programs is a conflict.
  const siblings = new Map<string, Map<number, string>>();
  for (const group of groups.values()) {
    const plain = group.get(0);
    if (plain === undefined || group.size < 2) continue;
    let merged = siblings.get(plain);
    if (merged === undefined) {
      merged = new Map();
      siblings.set(plain, merged);
    }
    for (const [mask, identifier] of group) {
      const previous = merged.get(mask);
      if (previous !== undefined && previous !== identifier)
        throw new Error('MaterialReady contains conflicting surface-coverage families');
      merged.set(mask, identifier);
    }
  }
  const families = new Map<string, readonly MaterialShaderVariantReference[]>();
  for (const [plain, group] of siblings) {
    const hasLod = [...group.keys()].some((mask) => (mask & 1) !== 0);
    const hasClipping = [...group.keys()].some((mask) => (mask & 2) !== 0);
    const hasReflection = [...group.keys()].some((mask) => (mask & 4) !== 0);
    families.set(
      plain,
      [...group]
        .sort(([a], [b]) => a - b)
        .map(([mask, identifier]) => ({
          identifier,
          defines: {
            ...(hasClipping ? { CLIPPING_PLANES: (mask & 2) !== 0 } : {}),
            ...(hasLod ? { LOD_DITHER: (mask & 1) !== 0 } : {}),
            ...(hasReflection ? { FORWARD_INLINE_SSR: (mask & 4) !== 0 } : {}),
          },
        })),
    );
  }
  return families;
}

/** Preflight the complete set before mutating either runtime registry. */
export function installMaterialReadyShaders(
  shaderRegistry: ShaderRegistry,
  readiness: MaterialReady | SourceMaterialReady,
  artifactRegistry: MaterialArtifactRegistry,
): MaterialRenderProjection {
  // Defaults belong to the root value contract, not an immutable shared program.
  const paramSchema = materialParametersToParamSchema(
    readiness.record.parameterContract.parameters,
    readiness.record.guid,
  ).map((entry) => {
    if (!('default' in entry)) return entry;
    const { default: _default, ...parameter } = entry;
    return parameter;
  });
  // A program key names its content: a key this admission already registered
  // (its metadata names the owning module) is the same program and needs no
  // further admission. Keys registered elsewhere and new keys are preflighted
  // before either registry is mutated.
  const pending = new Map<string, MaterialRuntimeArtifact>();
  const programs = readiness.record.programs.filter(
    (program) => artifactRegistry.get(program.specializationKey)?.metadata?.module === undefined,
  );
  const families = materialSurfaceCoverageFamilies(readiness.record);
  const admissions = programs.map((program) => {
    const pass = readiness.record.resolved.passes.find((pass) =>
      program.selections.some((selection) => selection.pass === pass.name),
    );
    const abi = program.selections.find((selection) => selection.abi !== undefined)?.abi;
    const metadata = Object.freeze({
      module: pass?.program.module,
      paramSchema,
      ...(abi === undefined ? {} : { abi, receipt: abi }),
    });
    const key = program.specializationKey;
    const digest = program.artifact.digest;
    const variantReferences = families.get(key);
    const publication = {
      ...(variantReferences === undefined ? {} : { variantReferences }),
      digest,
      paramSchema,
      ...(abi === undefined ? {} : { receipt: abi }),
    };
    if ('backing' in program.artifact) {
      if (!('prepareSource' in readiness))
        throw new Error('Source-backed material requires its preparation owner');
      const selection = materialRasterSourceSelection(
        readiness.record.guid,
        readiness.publication,
        program,
      );
      if (selection === undefined) throw new Error(`Missing raster source selection for '${key}'`);
      const recipe: MaterialRasterSourceRecipe = Object.freeze({
        inputs: readiness.inputs,
        selection: Object.freeze(selection),
      });
      const { prepareSource } = readiness;
      const input: MaterialShaderSourceEntry = {
        ...publication,
        recipe,
        prepare: () => prepareSource(recipe),
      };
      const accepted = shaderRegistry.validateMaterialArtifactSource(key, input);
      if (!accepted.ok) throw conflictError(accepted.error);
      return { kind: 'source' as const, key, input, newProgram: !accepted.value };
    }
    if (program.artifact.bytes.byteLength === 0)
      throw new Error(`MaterialReady ${readiness.record.guid} contains an empty shader program`);
    const previous = pending.get(key) ?? artifactRegistry.get(key);
    const candidate = { key, bytes: program.artifact.bytes, digest, metadata };
    if (previous !== undefined) {
      const conflict = materialArtifactConflict(previous, candidate);
      if (conflict !== undefined) throw conflictError(conflict);
    }
    // Resident program bytes are immutable; the registry shares them.
    const artifact: MaterialRuntimeArtifact =
      previous === undefined ? retainMaterialRuntimeArtifact(candidate) : previous;
    if (previous === undefined) pending.set(key, artifact);
    const input = { ...publication, bytes: artifact.bytes };
    const accepted = shaderRegistry.validateMaterialArtifactBytes(key, input);
    if (!accepted.ok) throw conflictError(accepted.error);
    return {
      kind: 'bytes' as const,
      artifact,
      input,
      newArtifact: previous === undefined,
      newProgram: !accepted.value,
    };
  });
  for (const admission of admissions) {
    if (admission.kind === 'source') {
      if (admission.newProgram)
        shaderRegistry.installMaterialArtifactSource(admission.key, admission.input);
    } else {
      if (admission.newArtifact) artifactRegistry.register(admission.artifact).unwrap();
      if (admission.newProgram)
        shaderRegistry.installMaterialArtifactBytes(admission.artifact.key, admission.input);
    }
  }
  return projectMaterialRecord(readiness.record);
}

function sameMaterialContract(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) return true;
  if (left === null || right === null || typeof left !== 'object' || typeof right !== 'object')
    return false;
  if (Array.isArray(left) !== Array.isArray(right)) return false;
  const a = left as Record<string, unknown>,
    b = right as Record<string, unknown>;
  const keys = Object.keys(a);
  return (
    keys.length === Object.keys(b).length &&
    keys.every((key) => Object.hasOwn(b, key) && sameMaterialContract(a[key], b[key]))
  );
}

/** Only structural admission compares contracts. Numeric writes never enter this path. */
export function runtimeMaterialProgramProjection(
  previous: MaterialAsset,
  next: MaterialAsset,
  projection: MaterialRenderProjection | undefined,
): MaterialRenderProjection | undefined {
  if (
    projection === undefined ||
    !sameMaterialContract(previous.parameters, next.parameters) ||
    !sameMaterialContract(previous.surface, next.surface) ||
    !sameMaterialContract(previous.staticSwitches, next.staticSwitches)
  )
    return undefined;
  const previousPasses = new Map(previous.passes?.map((pass) => [pass.name, pass]));
  for (const pass of next.passes ?? []) {
    const old = previousPasses.get(pass.name);
    if (
      old === undefined ||
      !sameMaterialContract(old.program, pass.program) ||
      !sameMaterialContract(old.outputs, pass.outputs)
    )
      return undefined;
  }
  return projection;
}
