import type { AnimationPlaybackOptions } from '@forgeax/engine-animation';
import { validateAssetBudgetBytes } from '@forgeax/engine-assets-runtime';
import type { HostAudioConsumerOptions } from '@forgeax/engine-audio-webaudio';
import type { TimePolicy } from '@forgeax/engine-ecs';
import { type PhysicsOptions, validateSolverIterations } from '@forgeax/engine-physics';
import type {
  OutputColorSpace,
  RenderingRequirements,
  RenderProfile,
  RenderQualityLimits,
} from '@forgeax/engine-render';
import {
  migrateSavedAmbientOcclusion,
  RENDERING_REQUIREMENT_KEYS,
  renderingRequirementsOf,
  renderProfileForQuality,
  renderProfileForRequirements,
  textureMipSkipForQuality,
  validateDynamicGeometryMeshBudget,
  validateRenderProfile,
  validateRenderQualityLimits,
} from '@forgeax/engine-render/internal/host-data';
import { err, ok, type Result } from '@forgeax/engine-types';
import type { ExecutionWorkersOptions } from './execution/types';
import type { CreateAppOptions } from './types';

export type EngineConfigurationErrorCode =
  | 'configuration-domain-unavailable'
  | 'configuration-invalid'
  | 'configuration-profile-missing'
  | 'configuration-inheritance-cycle'
  | 'configuration-match-ambiguous'
  | 'configuration-constraint-conflict'
  | 'configuration-recreate-required'
  | 'configuration-stale';

/** Configuration failures are data; producer failures retain their original cause. */
export class EngineConfigurationError extends Error {
  readonly expected: string;
  readonly hint: string;
  constructor(
    readonly code: EngineConfigurationErrorCode,
    readonly detail: { readonly path: string; readonly reason: string; readonly cause?: unknown },
  ) {
    super(`${code}: ${detail.path}: ${detail.reason}`);
    this.name = 'EngineConfigurationError';
    this.expected = 'a valid, unambiguous engine configuration accepted before construction';
    this.hint =
      code === 'configuration-recreate-required'
        ? 'recreate the affected owner with the requested constructor settings'
        : `repair ${detail.path} and retry the configuration request`;
  }
}

export const QUALITY_LEVELS = ['low', 'medium', 'high'] as const;
export type QualityLevel = (typeof QUALITY_LEVELS)[number];
export const QUALITY_GROUPS = [
  'resolution',
  'shadows',
  'ambientOcclusion',
  'reflections',
  'globalIllumination',
  'volumetrics',
  'textures',
  'shading',
] as const;
export type QualityGroup = (typeof QUALITY_GROUPS)[number];
export type QualityGroups = Readonly<Record<QualityGroup, QualityLevel>>;
export type QualitySelection = {
  readonly base:
    | { readonly kind: 'device-default' }
    | { readonly kind: 'preset'; readonly preset: QualityLevel };
  readonly groups?: Partial<QualityGroups>;
};

/** Explicit Host observations; an absent model never matches a model rule. */
export interface HostDeviceFacts {
  readonly platform: 'ios' | 'android' | 'macos' | 'windows' | 'linux' | 'unknown';
  readonly runtime?: 'browser' | 'wechat' | 'native';
  readonly model?: string;
}

/** Domain-owned constructor options, without native objects or callbacks. */
export interface EngineSettings {
  readonly presentation?: {
    readonly canvasPixelRatio?: number;
    readonly outputColorSpace?: OutputColorSpace;
  };
  readonly execution?: {
    readonly workers?: ExecutionWorkersOptions;
    readonly taskWorkers?: number;
    readonly renderPipelineCapacity?: 2 | 3 | 4;
    /** Maximum unique transferred backing bytes across outstanding draw publications (default 256 MiB). */
    readonly renderPublicationTransferBudgetBytes?: number;
    /** Opt-in worker-side rAF pacing in dual-worker execution (default false). */
    readonly autonomousPacing?: boolean;
  };
  readonly assets?: { readonly assetBudgetBytes?: number };
  readonly audio?: {
    readonly host?: HostAudioConsumerOptions;
    readonly publication?: {
      readonly maxPublishedBytes?: number;
      readonly maxPublishedSources?: number;
    };
  };
  readonly simulation?: {
    readonly time?: TimePolicy;
    readonly animation?: AnimationPlaybackOptions;
    readonly physics?: Pick<PhysicsOptions, 'solverIterations' | 'asyncResultsInterpolation'>;
  };
  readonly rendering?: RenderingRequirements & {
    readonly view?: { readonly maxRenderShortSide?: number };
    readonly qualityLimits?: RenderQualityLimits;
    /** @deprecated Removed in 0.7. Declare rendering requirements here and scene appearance on components. */
    readonly profile?: RenderProfile;
    readonly renderBackend?: 'auto' | 'webgpu' | 'webgl2';
    readonly resources?: {
      readonly dynamicGeometryMeshBudgetBytes?: number;
      readonly staticShadowBudgetBytes?: number;
      readonly featureTextureReadbackBudgetBytes?: number;
    };
  };
}

export interface DeviceProfileDefinition {
  readonly id: string;
  readonly extends?: string;
  readonly override?: boolean;
  readonly match?: Partial<HostDeviceFacts>;
  readonly priority?: number;
  readonly defaults?: {
    readonly preset?: QualityLevel;
    readonly groups?: Partial<QualityGroups>;
  };
  readonly settings?: EngineSettings;
  readonly constraints?: { readonly maximumQuality?: Partial<QualityGroups> };
}

export interface EngineConfigurationDefinition {
  readonly schemaVersion?: 1;
  readonly settings?: EngineSettings;
  readonly quality?: QualitySelection;
  readonly deviceProfiles?: readonly DeviceProfileDefinition[];
  readonly deviceProfile?: string;
}

export interface QualityConstraint {
  readonly group: QualityGroup;
  readonly requested: QualityLevel;
  readonly effective: QualityLevel;
  readonly profile: string;
}

/** Immutable construction intent. Only domain adoption proves effective state. */
export interface EngineStartupPlan {
  readonly schemaVersion: 1;
  readonly revision: number;
  readonly facts: HostDeviceFacts;
  readonly profileId: string;
  readonly profileChain: readonly string[];
  readonly settings: EngineSettings;
  readonly rendering: { readonly profile: RenderProfile; readonly textureMipSkip: number };
  readonly selection: QualitySelection;
  readonly requestedGroups: QualityGroups;
  readonly effectiveGroups: QualityGroups;
  readonly preset: QualityLevel | 'custom';
  readonly constraints: readonly QualityConstraint[];
  readonly sources: Readonly<Record<string, string>>;
}

export interface EngineConfigurationStore {
  read(): Promise<QualitySelection | undefined>;
  write(selection: QualitySelection): Promise<void>;
}

export interface EngineConfigurationHost {
  readDeviceFacts(): HostDeviceFacts | Promise<HostDeviceFacts>;
  readonly store?: EngineConfigurationStore;
}

/** Internal constructor projection. The public definition remains the only policy input. */
export interface ConfiguredAppOptions extends CreateAppOptions {
  readonly sceneMaxRenderShortSide?: number;
  readonly startup?: EngineStartupPlan;
  readonly configurationObserver?: (
    kind: 'submitted' | 'completed',
    frame: import('./configuration-control').EngineConfigurationFrame,
  ) => void;
}

function invalid(path: string, reason: string): never {
  throw new EngineConfigurationError('configuration-invalid', { path, reason });
}

function validateArrayData(
  value: readonly unknown[],
  keys: readonly PropertyKey[],
  path: string,
): void {
  if (
    keys.length !== value.length + 1 ||
    keys.some(
      (key) =>
        key !== 'length' &&
        (typeof key !== 'string' ||
          String(Number(key)) !== key ||
          !Number.isInteger(Number(key)) ||
          Number(key) < 0 ||
          Number(key) >= value.length),
    )
  )
    invalid(path, 'arrays must be dense data with no extra properties');
}

/** Copy only parameter data, without invoking accessors or retaining caller objects. */
export function ownConfigurationData(
  value: unknown,
  path = 'configuration',
  seen = new Set<object>(),
): unknown {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) invalid(path, 'numbers must be finite');
    return value;
  }
  if (typeof value !== 'object') invalid(path, 'expected parameter data');
  if (seen.has(value)) invalid(path, 'cyclic parameter data');
  const proto = Object.getPrototypeOf(value);
  if (!Array.isArray(value) && proto !== Object.prototype && proto !== null)
    invalid(path, 'expected a plain data object');
  seen.add(value);
  const output: Record<string, unknown> = {};
  const keys = Reflect.ownKeys(value);
  if (Array.isArray(value)) validateArrayData(value, keys, path);
  for (const key of keys) {
    if (Array.isArray(value) && key === 'length') continue;
    if (typeof key !== 'string' || key === '__proto__') invalid(path, 'invalid parameter key');
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (descriptor === undefined || !('value' in descriptor))
      invalid(`${path}.${key}`, 'accessors are not parameter data');
    output[key] = ownConfigurationData(descriptor.value, `${path}.${key}`, seen);
  }
  seen.delete(value);
  return Array.isArray(value) ? Object.values(output) : output;
}

export function freezeConfiguration<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freezeConfiguration(child);
    Object.freeze(value);
  }
  return value;
}

/** Parameter trees merge by field; arrays and primitives replace, never append. */
function mergeConfiguration<T>(base: T, patch: unknown): T {
  if (patch === undefined) return base;
  if (patch === null || typeof patch !== 'object' || Array.isArray(patch)) return patch as T;
  const output = { ...(base as object) } as Record<string, unknown>;
  for (const [key, value] of Object.entries(patch))
    output[key] = mergeConfiguration(output[key], value);
  return output as T;
}

function recordSources(
  value: unknown,
  source: string,
  output: Record<string, string>,
  path = 'settings',
): void {
  if (value === undefined) return;
  if (value !== null && typeof value === 'object' && !Array.isArray(value)) {
    for (const [key, child] of Object.entries(value))
      recordSources(child, source, output, `${path}.${key}`);
  } else output[path] = source;
}

type Rule =
  | 'positive'
  | 'integer'
  | 'nonnegative'
  | 'unsigned'
  | 'boolean'
  | 'string'
  | 'domain'
  | 'qualityLimits'
  | 'profile'
  | 'profiles'
  | readonly (string | number | boolean)[]
  | { readonly [key: string]: Rule };
const groupsRule = Object.fromEntries(QUALITY_GROUPS.map((key) => [key, QUALITY_LEVELS]));
const settingsRule: Rule = {
  presentation: { canvasPixelRatio: 'positive', outputColorSpace: ['srgb', 'display-p3'] },
  execution: {
    workers: {
      engine: ['auto', true, false],
      render: ['auto', true, false],
      kernels: ['auto', true, false],
    },
    taskWorkers: 'integer',
    renderPipelineCapacity: [2, 3, 4],
    renderPublicationTransferBudgetBytes: 'integer',
    autonomousPacing: 'boolean',
  },
  assets: { assetBudgetBytes: 'integer' },
  audio: {
    host: {
      maxCachedBytes: 'integer',
      maxCachedSources: 'integer',
      maxPendingPlays: 'integer',
      gestureUnlock: ['eager', 'on-demand'],
    },
    publication: { maxPublishedBytes: 'integer', maxPublishedSources: 'integer' },
  },
  simulation: {
    time: {
      fixedDeltaSeconds: 'positive',
      maxStepsPerUpdate: 'integer',
      maxDeltaSeconds: 'positive',
      fixedCatchUp: ['substeps', 'merged'],
    },
    animation: { cadence: ['update', 'fixed'] },
    physics: { solverIterations: 'integer', asyncResultsInterpolation: 'boolean' },
  },
  rendering: {
    ...Object.fromEntries(RENDERING_REQUIREMENT_KEYS.map((key) => [key, 'domain' as const])),
    view: { maxRenderShortSide: 'unsigned' },
    qualityLimits: 'qualityLimits',
    profile: 'profile',
    renderBackend: ['auto', 'webgpu', 'webgl2'],
    resources: {
      dynamicGeometryMeshBudgetBytes: 'integer',
      staticShadowBudgetBytes: 'unsigned',
      featureTextureReadbackBudgetBytes: 'integer',
    },
  },
};
const matchRule: Rule = {
  platform: ['ios', 'android', 'macos', 'windows', 'linux', 'unknown'],
  model: 'string',
  runtime: ['browser', 'wechat', 'native'],
};
const selectionRule: Rule = {
  base: { kind: ['device-default', 'preset'], preset: QUALITY_LEVELS },
  groups: groupsRule,
};
const profileRule: Rule = {
  id: 'string',
  extends: 'string',
  override: 'boolean',
  match: matchRule,
  priority: 'nonnegative',
  defaults: { preset: QUALITY_LEVELS, groups: groupsRule },
  settings: settingsRule,
  constraints: { maximumQuality: groupsRule },
};

function validScalarRule(
  value: unknown,
  rule: Exclude<Rule, readonly unknown[] | object>,
): boolean {
  return rule === 'boolean'
    ? typeof value === 'boolean'
    : rule === 'string'
      ? typeof value === 'string' && value.length > 0
      : rule === 'profile' || rule === 'qualityLimits'
        ? value !== null && typeof value === 'object' && !Array.isArray(value)
        : rule === 'profiles'
          ? Array.isArray(value)
          : typeof value === 'number' &&
            Number.isFinite(value) &&
            (rule === 'nonnegative' || rule === 'unsigned' ? value >= 0 : value > 0) &&
            ((rule !== 'integer' && rule !== 'unsigned') || Number.isSafeInteger(value));
}

function validate(value: unknown, rule: Rule, path: string): void {
  if (Array.isArray(rule)) {
    if (!rule.includes(value as never)) invalid(path, 'not one of the declared values');
    return;
  }
  if (rule === 'domain') return;
  if (typeof rule === 'string') {
    if (!validScalarRule(value, rule)) invalid(path, `expected ${rule}`);
    return;
  }
  if (value === null || typeof value !== 'object' || Array.isArray(value))
    invalid(path, 'expected an object');
  for (const [key, child] of Object.entries(value)) {
    const childRule = (rule as { readonly [key: string]: Rule })[key];
    if (!Object.hasOwn(rule, key) || childRule === undefined)
      invalid(`${path}.${key}`, 'unknown configuration field');
    validate(child, childRule, `${path}.${key}`);
  }
}

export function validateQualitySelection(input: unknown): void {
  validate(input, selectionRule, 'quality');
  const base = (input as { base?: { kind?: string; preset?: string } }).base;
  if (
    base === undefined ||
    base.kind === undefined ||
    (base.kind === 'preset' ? base.preset === undefined : base.preset !== undefined)
  )
    invalid(
      'quality.base',
      'preset selections require a preset; device-default selections do not accept one',
    );
}

function migrateSavedProfileAo(profile: object): void {
  const owned = profile as Record<string, unknown>;
  if (!Object.hasOwn(profile, 'ssao')) {
    owned.ambientOcclusion = migrateSavedAmbientOcclusion(owned.ambientOcclusion);
    return;
  }
  const path = 'settings.rendering.profile';
  if (Object.hasOwn(owned, 'ambientOcclusion'))
    invalid(path, 'multiple ambient occlusion settings');
  const legacy = owned.ssao;
  if (typeof legacy === 'boolean') {
    owned.ambientOcclusion = { enabled: legacy, method: 'gtao' };
  } else {
    if (typeof legacy !== 'object' || legacy === null || Array.isArray(legacy))
      invalid(path, 'invalid saved ssao settings');
    const { algorithm, ...parameters } = legacy as Record<string, unknown>;
    if (Object.hasOwn(parameters, 'method')) invalid(path, 'invalid saved ssao method');
    owned.ambientOcclusion = migrateSavedAmbientOcclusion(
      { ...parameters, enabled: true, method: algorithm ?? 'gtao' },
      true,
    );
  }
  delete owned.ssao;
}

function validateDomainSettings(settings: EngineSettings | undefined): void {
  if (settings === undefined) return;
  if (settings.assets?.assetBudgetBytes !== undefined)
    validateAssetBudgetBytes(settings.assets.assetBudgetBytes);
  if (settings.rendering?.resources?.dynamicGeometryMeshBudgetBytes !== undefined)
    validateDynamicGeometryMeshBudget(settings.rendering.resources.dynamicGeometryMeshBudgetBytes);
  if (settings.simulation?.physics?.solverIterations !== undefined)
    validateSolverIterations(settings.simulation.physics.solverIterations);
  const limits = settings.rendering?.qualityLimits;
  if (limits !== undefined) {
    const reason = validateRenderQualityLimits(limits);
    if (reason !== undefined) invalid('settings.rendering.qualityLimits', reason);
  }
  if (settings.rendering?.ambientOcclusion !== undefined) {
    const writable = settings.rendering as unknown as Record<string, unknown>;
    writable.ambientOcclusion = migrateSavedAmbientOcclusion(writable.ambientOcclusion);
  }
  const legacy = settings.rendering?.profile;
  const requirements = renderingRequirementsOf(settings.rendering ?? {});
  if (legacy !== undefined && Object.keys(requirements).length > 0)
    invalid('settings.rendering', 'legacy profile and rendering requirements cannot compete');
  const profile = legacy ?? renderProfileForRequirements(requirements);
  if (profile !== undefined) {
    if (legacy !== undefined) migrateSavedProfileAo(legacy);
    if (profile.quality !== undefined || profile.configurationRevision !== undefined)
      invalid(
        'settings.rendering.profile',
        'quality and revision are derived from the configuration request',
      );
    const reason = validateRenderProfile(profile);
    if (reason !== undefined) invalid('settings.rendering.profile', reason);
  }
}

function ownEngineConfiguration(input: unknown): EngineConfigurationDefinition {
  const owned = ownConfigurationData(input) as EngineConfigurationDefinition;
  validate(
    owned,
    {
      schemaVersion: [1],
      settings: settingsRule,
      quality: selectionRule,
      deviceProfile: 'string',
      deviceProfiles: 'profiles',
    },
    'configuration',
  );
  validateDomainSettings(owned.settings);
  if (owned.quality !== undefined) validateQualitySelection(owned.quality);
  if (owned.deviceProfiles !== undefined) {
    if (!Array.isArray(owned.deviceProfiles)) invalid('deviceProfiles', 'expected an array');
    for (const item of owned.deviceProfiles) {
      validate(item, profileRule, 'deviceProfiles');
      validateDomainSettings(item.settings);
      if (item.id === undefined) invalid('deviceProfiles.id', 'a profile id is required');
      if (item.match !== undefined && Object.keys(item.match).length === 0)
        invalid(`deviceProfiles.${item.id}.match`, 'empty matches are ambiguous');
    }
  }
  return owned;
}

const WECHAT_VIEW_SETTINGS: EngineSettings = { rendering: { view: { maxRenderShortSide: 720 } } };

const DEFAULT_PROFILES: readonly DeviceProfileDefinition[] = freezeConfiguration([
  { id: 'Default', defaults: { preset: 'high' } },
  { id: 'IOS', extends: 'Default', match: { platform: 'ios' } },
  { id: 'Android', extends: 'Default', match: { platform: 'android' } },
  { id: 'Desktop', extends: 'Default' },
  { id: 'Mac', extends: 'Desktop', match: { platform: 'macos' } },
  { id: 'Windows', extends: 'Desktop', match: { platform: 'windows' } },
  { id: 'Linux', extends: 'Desktop', match: { platform: 'linux' } },
]);

export function qualityPreset(level: QualityLevel): QualityGroups {
  return Object.fromEntries(
    QUALITY_GROUPS.map((group) => [group, level]),
  ) as unknown as QualityGroups;
}

function failure(code: EngineConfigurationErrorCode, path: string, reason: string): never {
  throw new EngineConfigurationError(code, { path, reason });
}

function profileChain(
  id: string,
  profiles: ReadonlyMap<string, DeviceProfileDefinition>,
  trail: readonly string[] = [],
): readonly DeviceProfileDefinition[] {
  if (trail.includes(id))
    failure('configuration-inheritance-cycle', id, [...trail, id].join(' -> '));
  const profile = profiles.get(id);
  if (profile === undefined)
    failure('configuration-profile-missing', id, 'profile or parent does not exist');
  return [
    ...(profile.extends === undefined
      ? []
      : profileChain(profile.extends, profiles, [...trail, id])),
    profile,
  ];
}

function collectProfiles(
  definitions: readonly DeviceProfileDefinition[],
  facts: HostDeviceFacts,
): Map<string, DeviceProfileDefinition> {
  const profiles = new Map(
    DEFAULT_PROFILES.map((profile) => [
      profile.id,
      profile.id === 'Default' && facts.runtime === 'wechat'
        ? { ...profile, settings: WECHAT_VIEW_SETTINGS }
        : profile,
    ]),
  );
  const added = new Set<string>();
  for (const profile of definitions) {
    if (added.has(profile.id) || (profiles.has(profile.id) && !profile.override))
      failure(
        'configuration-invalid',
        profile.id,
        'duplicate profile; replacing an engine definition requires override: true',
      );
    added.add(profile.id);
    profiles.set(profile.id, profile);
  }
  for (const id of profiles.keys()) profileChain(id, profiles);
  return profiles;
}

function selectProfile(
  profiles: ReadonlyMap<string, DeviceProfileDefinition>,
  facts: HostDeviceFacts,
  explicit: string | undefined,
): string {
  if (explicit !== undefined) return explicit;
  const matches = [...profiles.values()].filter(
    (profile) =>
      profile.match !== undefined &&
      Object.entries(profile.match).every(
        ([key, expected]) => facts[key as keyof HostDeviceFacts] === expected,
      ),
  );
  const best = Math.max(...matches.map((profile) => profile.priority ?? 0));
  const selected = matches.filter((profile) => (profile.priority ?? 0) === best);
  if (selected.length > 1)
    failure(
      'configuration-match-ambiguous',
      'deviceProfiles.match',
      selected.map((profile) => profile.id).join(', '),
    );
  return selected[0]?.id ?? 'Default';
}

/** Device recommendations, explicit intent and inherited ceilings share one group projection. */
function resolveQuality(
  chain: readonly DeviceProfileDefinition[],
  selection: QualitySelection,
  intentSource: 'project' | 'user',
  sources: Record<string, string>,
): Pick<EngineStartupPlan, 'requestedGroups' | 'effectiveGroups' | 'preset' | 'constraints'> {
  let presetSource = 'Default';
  const defaultGroupSources: Partial<Record<QualityGroup, string>> = {};
  let defaults: NonNullable<DeviceProfileDefinition['defaults']> = {};
  for (const profile of chain) {
    defaults = mergeConfiguration(defaults, profile.defaults);
    if (profile.defaults?.preset !== undefined) presetSource = profile.id;
    for (const group of QUALITY_GROUPS)
      if (profile.defaults?.groups?.[group] !== undefined) defaultGroupSources[group] = profile.id;
  }
  const base =
    selection.base.kind === 'preset' ? selection.base.preset : (defaults.preset ?? 'high');
  const requestedGroups = {
    ...qualityPreset(base),
    ...(selection.base.kind === 'device-default' ? defaults.groups : {}),
    ...selection.groups,
  };
  const effectiveGroups = { ...requestedGroups };
  const constraints: EngineStartupPlan['constraints'][number][] = [];
  for (const group of QUALITY_GROUPS) {
    let limiting: string | undefined;
    for (const profile of chain) {
      const maximum = profile.constraints?.maximumQuality?.[group];
      if (
        maximum !== undefined &&
        QUALITY_LEVELS.indexOf(effectiveGroups[group]) > QUALITY_LEVELS.indexOf(maximum)
      ) {
        effectiveGroups[group] = maximum;
        limiting = profile.id;
      }
    }
    if (limiting !== undefined)
      constraints.push({
        group,
        requested: requestedGroups[group],
        effective: effectiveGroups[group],
        profile: limiting,
      });
    sources[`quality.${group}`] =
      selection.groups?.[group] !== undefined
        ? `${intentSource}-group`
        : selection.base.kind === 'preset'
          ? `${intentSource}-preset`
          : (defaultGroupSources[group] ?? presetSource);
  }
  const preset =
    QUALITY_LEVELS.find((level) =>
      QUALITY_GROUPS.every((group) => requestedGroups[group] === level),
    ) ?? 'custom';
  return { requestedGroups, effectiveGroups, preset, constraints };
}

/** Pure device/quality composition; no native object, environment read or global state. */
export function resolveEngineStartup(
  input: unknown,
  facts: HostDeviceFacts,
  saved?: QualitySelection,
  revision = 1,
): Result<EngineStartupPlan, EngineConfigurationError> {
  try {
    if (!Number.isSafeInteger(revision) || revision < 1)
      invalid('revision', 'a positive safe integer is required');
    if (
      !['ios', 'android', 'macos', 'windows', 'linux', 'unknown'].includes(facts.platform) ||
      (facts.runtime !== undefined && !['browser', 'wechat', 'native'].includes(facts.runtime)) ||
      (facts.model !== undefined && (typeof facts.model !== 'string' || facts.model.length === 0))
    )
      invalid('facts', 'Host observations must use the declared platform and runtime vocabulary');
    const definition = ownEngineConfiguration(input);
    const profiles = collectProfiles(definition.deviceProfiles ?? [], facts);
    const id = selectProfile(profiles, facts, definition.deviceProfile);
    const chain = profileChain(id, profiles);
    const sources: Record<string, string> = {};
    let settings: EngineSettings = {};
    for (const profile of chain) {
      settings = mergeConfiguration(settings, profile.settings);
      recordSources(profile.settings, profile.id, sources);
    }
    settings = mergeConfiguration(settings, definition.settings);
    recordSources(definition.settings, 'project', sources);
    const selection = ownConfigurationData(
      saved ?? definition.quality ?? { base: { kind: 'device-default' } },
    ) as QualitySelection;
    validateQualitySelection(selection);
    const quality = resolveQuality(
      chain,
      selection,
      saved === undefined ? 'project' : 'user',
      sources,
    );
    return ok(
      freezeConfiguration({
        schemaVersion: 1,
        revision,
        facts: ownConfigurationData(facts) as HostDeviceFacts,
        profileId: id,
        profileChain: chain.map((profile) => profile.id),
        settings,
        rendering: {
          profile: {
            ...renderProfileForQuality(
              settings.rendering?.profile ?? renderProfileForRequirements(settings.rendering ?? {}),
              quality.effectiveGroups,
              settings.rendering?.qualityLimits,
            ),
            configurationRevision: revision,
          },
          textureMipSkip: textureMipSkipForQuality(
            quality.effectiveGroups.textures,
            settings.rendering?.qualityLimits,
          ),
        },
        selection,
        ...quality,
        sources,
      }),
    );
  } catch (cause) {
    if (cause instanceof EngineConfigurationError) return err(cause);
    return err(
      new EngineConfigurationError('configuration-invalid', {
        path: 'configuration',
        reason: 'configuration validation failed',
        cause,
      }),
    );
  }
}

/** Compose explicit Host overrides into project defaults before device resolution. */
export function withEngineSettings(
  definition: EngineConfigurationDefinition,
  settings: EngineSettings,
): EngineConfigurationDefinition {
  return { ...definition, settings: mergeConfiguration(definition.settings ?? {}, settings) };
}

/** Host storage owns bytes; only versioned user intent survives between App instances. */
export function createEngineConfigurationStore(storage: {
  read(): string | null | undefined | Promise<string | null | undefined>;
  write(bytes: string): void | Promise<void>;
}): EngineConfigurationStore {
  return {
    async read() {
      try {
        const bytes = await storage.read();
        if (bytes == null || bytes === '') return undefined;
        const saved = ownConfigurationData(JSON.parse(bytes)) as {
          schemaVersion?: unknown;
          selection?: unknown;
        };
        if (
          saved?.schemaVersion !== 1 ||
          Object.keys(saved).some((key) => key !== 'schemaVersion' && key !== 'selection')
        )
          throw new Error('unsupported quality preference version or fields');
        validateQualitySelection(saved.selection);
        return saved.selection as QualitySelection;
      } catch (cause) {
        console.warn(
          '[forgeax.configuration]',
          new EngineConfigurationError('configuration-invalid', {
            path: 'configurationHost.store',
            reason: 'saved quality is unavailable; using project defaults',
            cause,
          }),
        );
        return undefined;
      }
    },
    async write(selection) {
      const owned = ownConfigurationData(selection);
      validateQualitySelection(owned);
      await storage.write(JSON.stringify({ schemaVersion: 1, selection: owned }));
    },
  };
}

/** Read Host facts and preferences before any owned engine service is constructed. */
export async function prepareEngineStartup(
  definition: EngineConfigurationDefinition,
  host: EngineConfigurationHost,
): Promise<Result<EngineStartupPlan, EngineConfigurationError>> {
  try {
    const [facts, saved] = await Promise.all([host.readDeviceFacts(), host.store?.read()]);
    return resolveEngineStartup(definition, facts, saved);
  } catch (cause) {
    return err(
      new EngineConfigurationError('configuration-invalid', {
        path: 'configurationHost',
        reason: 'device facts or saved selection could not be read',
        cause,
      }),
    );
  }
}

/** One materialization of owned domain parameters, also used by native generated hosts. */
export function projectEngineStartup(
  plan: EngineStartupPlan,
  options: CreateAppOptions = {},
): CreateAppOptions & {
  readonly startup: EngineStartupPlan;
  readonly sceneMaxRenderShortSide?: number;
} {
  const settings = plan.settings;
  const rendering = settings.rendering;
  return {
    ...options,
    startup: plan,
    ...settings.presentation,
    ...settings.assets,
    ...(settings.simulation?.time === undefined ? {} : { time: settings.simulation.time }),
    ...(settings.simulation?.animation === undefined
      ? {}
      : { animation: settings.simulation.animation }),
    ...(rendering?.renderBackend === undefined ? {} : { renderBackend: rendering.renderBackend }),
    ...rendering?.resources,
    ...(rendering?.view?.maxRenderShortSide === undefined
      ? {}
      : { sceneMaxRenderShortSide: rendering.view.maxRenderShortSide }),
    standardProfile: plan.rendering.profile,
    textureMipSkip: plan.rendering.textureMipSkip,
    ...(options.execution === undefined
      ? {}
      : {
          execution: {
            ...options.execution,
            ...(settings.execution?.autonomousPacing === undefined
              ? {}
              : { autonomousPacing: settings.execution.autonomousPacing }),
            ...(settings.execution?.renderPipelineCapacity === undefined
              ? {}
              : {
                  diagnostics: {
                    ...options.execution.diagnostics,
                    renderPipelineCapacity: settings.execution.renderPipelineCapacity,
                  },
                }),
            ...(settings.execution?.workers === undefined
              ? {}
              : { workers: settings.execution.workers }),
          },
        }),
  };
}

export async function prepareConfiguredApp(
  options: CreateAppOptions | undefined,
  host: EngineConfigurationHost,
): Promise<Result<ConfiguredAppOptions | undefined, EngineConfigurationError>> {
  if (options?.configuration === undefined) return ok(options);
  for (const key of [
    'standardProfile',
    'textureMipSkip',
    'assetBudgetBytes',
    'dynamicGeometryMeshBudgetBytes',
    'staticShadowBudgetBytes',
    'featureTextureReadbackBudgetBytes',
    'time',
    'animation',
    'canvasPixelRatio',
    'outputColorSpace',
    'renderBackend',
  ] as const) {
    if (options[key] !== undefined)
      return err(
        new EngineConfigurationError('configuration-invalid', {
          path: key,
          reason: 'use the configuration domain field instead of a competing flat option',
        }),
      );
  }
  const plan = await prepareEngineStartup(options.configuration, host);
  if (!plan.ok) return plan;
  if (
    options.execution === undefined &&
    (plan.value.settings.execution?.taskWorkers !== undefined ||
      Object.values(plan.value.settings.execution?.workers ?? {}).includes(true))
  )
    return err(
      new EngineConfigurationError('configuration-domain-unavailable', {
        path: 'settings.execution',
        reason: 'Worker policy requires an execution bootstrap binding',
      }),
    );
  if (options.assets !== undefined && plan.value.settings.assets !== undefined)
    return err(
      new EngineConfigurationError('configuration-domain-unavailable', {
        path: 'settings.assets',
        reason: 'an existing borrowed AssetRegistry cannot receive constructor budgets',
      }),
    );
  return ok(projectEngineStartup(plan.value, options));
}
