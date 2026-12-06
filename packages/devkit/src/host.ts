import { Console } from 'node:console';
import { createHash } from 'node:crypto';
import type { EventEmitter } from 'node:events';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readdir, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import { createRequire, isBuiltin } from 'node:module';
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import type { AnimationPlaybackOptions } from '@forgeax/engine-animation';
import type { AuthoredRuntimePack, EngineWorkspaceProjectPreparation } from '@forgeax/engine-app';
import { defaultBuildCacheRoot } from '@forgeax/engine-ddc';
import { createHostStartup, type HostStartup } from '@forgeax/engine-host';
import { createBackendHost } from '@forgeax/engine-host/backend';
import {
  createHostAssembly,
  type HostAssembly,
  HostAssemblyError,
} from '@forgeax/engine-host/protocol';
import { attachHostWebSocketServer, createHostTransport } from '@forgeax/engine-host/transport';
import {
  createScriptablePackProductCache,
  createStandardAssetOutputProducerRegistry,
} from '@forgeax/engine-import';
import { encodeCatalogWire } from '@forgeax/engine-pack';
import type { PackError } from '@forgeax/engine-pack/errors';
import { declaredPackAssets, type ScanInventory } from '@forgeax/engine-pack/scanner';
import { projectScriptablePackSceneComponents } from '@forgeax/engine-pack/source';
import {
  createScriptablePackSourceSnapshot,
  type ScriptablePackMetadataCache,
} from '@forgeax/engine-pack/source-node';
import { validateCanonicalKitReceipt } from '@forgeax/engine-preview';
import type { SsrAdmissionIdentity } from '@forgeax/engine-render';
import {
  captureMaterialSourceSnapshot,
  createMaterialPackCooker,
  createTextureGeneratorPackCooker,
  listMaterialSourcePaths,
  type MaterialSourceSnapshot,
} from '@forgeax/engine-shader-compiler';
import {
  createStandaloneRuntimeAssetBinding,
  DEFAULT_LOAD_PROGRESS_LABELS,
  type Importer,
  type LoadProgressLabels,
  resolveLoadProgressLabels,
  sha256,
} from '@forgeax/engine-types';
import { createParticleCodeNativeCookerFromRoots } from '@forgeax/engine-vfx-compiler';
import {
  type PluginPack,
  type PluginPackProgress,
  pluginPack,
} from '@forgeax/engine-vite-plugin-pack';
import {
  type HttpArtifact,
  HttpArtifactCompression,
  identityAllowed,
  varyEncoding,
} from '@forgeax/engine-vite-plugin-pack/http-artifact';
import { vitePluginRhiDebug } from '@forgeax/engine-vite-plugin-rhi-debug';
import { forgeaxShader, type ShaderPreparationProgress } from '@forgeax/engine-vite-plugin-shader';
import {
  createLogger,
  createServer as createViteServer,
  type Environment,
  type HotUpdateOptions,
  type InlineConfig,
  type Plugin,
  type PreviewServer,
  type ResolvedConfig,
  type ViteDevServer,
  build as viteBuild,
  preview as vitePreview,
} from 'vite';
import { type WebSocket, WebSocketServer } from 'ws';
import { animationPlayback, environmentAnimationPlayback } from './animation-playback.js';
import { assetLibrarySourceIdentity, findEngineWorkspaceRoot } from './asset-libraries.js';
import {
  authoredRuntimePackIdentity,
  authoredRuntimePackImports,
  prepareAuthoredRuntimePacks,
} from './build/authored-runtime-packs.js';
import { loadProjectCookers } from './build/cookers.js';
import { prepareDesktopBuild } from './build/desktop.js';
import {
  browserDependencyScanEntries,
  executionBootstrapEntry,
  executionWorkerEntries,
} from './build/execution-workers.js';
import {
  assertPluginSourceInputs,
  discoverPluginAssets,
  type PluginSourceInventory,
  publishedPluginInventory,
} from './build/plugin-assets.js';
import {
  pluginProgramsBuild,
  pluginPublicationEvidence,
  pluginRootDescriptor,
  pluginRuntimeProjection,
} from './build/plugin-programs.js';
import { runtimePacksModuleSource } from './build/runtime-packs-source.js';
import { writeTauriProject } from './build/tauri.js';
import {
  prepareWechatBuild,
  verifyWechatPackageBudget,
  writeWechatProject,
} from './build/wechat.js';
import { createDefaultCloudCookers } from './cloud-cookers.js';
import { PLAYER_DELIVERY_FILE, prepareDist } from './delivery-dist.js';
import {
  collectDistManifest,
  type DistManifest,
  matchesArtifactBytes,
  verifyDist,
  writeDistManifest,
} from './dist.js';
import {
  type EngineWorkspacePackage,
  enginePackageManifests,
  enginePackageRuntimeIdentity,
  inspectedEnginePackages,
  localEnginePackageRoot,
  readEngineBinding,
  selectEnginePackageExport,
} from './engine-binding.js';
import { environmentExecutionWorkers } from './execution-workers.js';
import { filesystemPathRelative, isFilesystemPathWithin } from './filesystem-path.js';
import { gameVfxSource } from './game-vfx-source.js';
import { engineConfigurationForAppOptions } from './host/engine-configuration';
import { materialBuildCapabilityGuard } from './host/engine-configuration.js';
import { gameProjectionSource } from './host/game-projection-source.js';
import {
  gameRenderFeaturesSource,
  renderFeatureSourceInputs,
} from './host/render-feature-contributions.js';
import {
  previewBatchEntrySource,
  previewVfxBoundsSource,
  resourcePresentationSource,
  vfxCameraReadSource,
  workspacePreviewSource,
} from './host/resource-presentation-source.js';
import { createStartupCacheIdentity, startupCacheHttp } from './host/startup-cache-http.js';
import { startupEntrySource } from './host/startup-cache-source.js';
import { hostStartupDocument, hostStartupScript } from './host/startup-source.js';
import type { StartupUiOptions } from './host/startup-ui.js';
import { type HostVersions, hostVersions } from './host/versions.js';
import {
  adoptProjectConfig,
  composeBoundHostAssembly,
  type DevKitHostBinding,
  type DevKitWorkspacePage,
  hostBindingError,
  isWorkspacePreview,
  preparedProjectSession,
  validateHostBinding,
} from './host-binding.js';
import { createSessionImporters, DEFAULT_IMPORTERS } from './importers.js';
import { GPU_PASS_TIMING_PARAM, LIVE_BRIDGE_OWNER_PARAM } from './live-bridge-url.js';
import { materializeViteDevPort } from './loopback.js';
import { createPlayClock } from './play-clock.js';
import type { DevKitAppOptions } from './plugin-build.js';
import { commandError, readProjectFacts, readProjectStartupTimeoutMs } from './project.js';
import { projectSourceRoots, scanProjectSources } from './project-source-scan.js';
import { readSdkBuildCache } from './sdk.js';
import { DEV_PREPARATION_TIMEOUT_MS } from './startup-budget.js';
import { traceDevStartup } from './startup-timing.js';
import { readProjectToolContracts } from './tools/project-tools.js';
import type {
  BootstrapRoot,
  BuildOptions,
  CommandResult,
  PreviewOptions,
  ProjectCommandOptions,
  ProjectFacts,
  ProjectPortOptions,
} from './types.js';
import { completeCommand, failCommand, resolveProjectPort } from './types.js';
import { workspacePackCookPlugin } from './workspace-pack-cook.js';

/** Prepare only verified BIN representations; the dist files remain the authority. */
export async function preparePreviewHttpArtifacts(
  root: string,
  manifest: DistManifest,
): Promise<Plugin> {
  const compression = new HttpArtifactCompression();
  const bodies = new Map<string, HttpArtifact>();
  const base = new URL(manifest.base, 'http://localhost/');
  for (const artifact of manifest.artifacts) {
    if (!artifact.path.endsWith('.bin')) continue;
    const bytes = await readFile(resolve(root, artifact.path));
    if (!matchesArtifactBytes(bytes, artifact))
      throw new Error(`preview artifact changed after dist verification: ${artifact.path}`);
    const body = { bytes, mimeType: artifact.mediaType };
    await compression.prepare([body]);
    bodies.set(new URL(artifact.path, base).pathname, body);
  }
  return {
    name: 'forgeax:preview-http-artifacts',
    configurePreviewServer(server) {
      server.httpServer.once('close', () => bodies.clear());
      server.middlewares.use((request, response, next) => {
        const body = bodies.get(new URL(request.url ?? '/', 'http://localhost/').pathname);
        if (body === undefined) return next();
        for (const [name, value] of Object.entries(server.config.preview.headers ?? {}))
          if (value !== undefined) response.setHeader(name, value);
        // Keep Vite's complete static HEAD/Range/conditional response contract.
        varyEncoding(response);
        if (
          request.method !== 'GET' ||
          request.headers.range !== undefined ||
          request.headers['if-none-match'] !== undefined ||
          request.headers['if-modified-since'] !== undefined
        ) {
          if (!identityAllowed(request.headers['accept-encoding'])) {
            response.statusCode = 406;
            response.removeHeader('Content-Encoding');
            response.setHeader('Content-Length', '0');
            response.end();
            return;
          }
          return next();
        }
        compression.send(request, response, body);
      });
    },
  };
}

function viewportDebugViewSourceFragments(devMode: boolean, viewportDebugView: boolean) {
  if (!devMode && !viewportDebugView)
    return { setup: '', appOption: '', globalSetup: '', previewOption: '' };
  return {
    setup: `const viewportDebugViewRequested = !workerExecution && (${viewportDebugView ? 'true' : "workspaceTarget || query.get('forgeax-debug-view') === '1'"});
    const createViewportOutput = viewportDebugViewRequested ? (await import('@forgeax/engine/render/debug-view')).createViewportOutputExtension : undefined;
    const viewportOutput = createViewportOutput?.();`,
    appOption: "...(typeof viewportOutput === 'undefined' ? {} : { viewportOutput }),",
    globalSetup: `if (!workerExecution && viewportOutput !== undefined) {
      const vpControl = { get: () => app.renderer.getViewportOutput(), set: (m) => app.renderer.setViewportOutput(m) };
      globalThis.__forgeaxViewportOutput = vpControl;
      ctx.effect(() => () => { if (globalThis.__forgeaxViewportOutput === vpControl) delete globalThis.__forgeaxViewportOutput; }, 'devkit/viewport-output-debug');
    }`,
    previewOption:
      "...(typeof createViewportOutput === 'undefined' ? {} : { viewportOutput: createViewportOutput() }),",
  };
}

const activeDevKitHosts = new Set<HostStartup>();

async function notifyAuthoringSourceChange(
  host: DevKitHostBinding | undefined,
  context: HotUpdateOptions,
  resolvedPath: string,
): Promise<boolean | undefined> {
  const notify = host?.authoringSourceChanged;
  if (notify === undefined) return undefined;
  if (context.type !== 'delete') {
    try {
      await context.read();
    } catch (cause) {
      let missing = false;
      if (typeof cause === 'object' && cause !== null) {
        try {
          missing = Reflect.get(cause, 'code') === 'ENOENT';
        } catch {
          // Preserve the original read failure if its code cannot be read.
        }
      }
      if (!missing) throw cause;
    }
  }
  return notify.call(host, resolvedPath);
}

export async function disposeDevKitHosts(): Promise<void> {
  const hosts = [...activeDevKitHosts];
  activeDevKitHosts.clear();
  const failures: unknown[] = [];
  // Nested project directories unwind in reverse. One failed close cannot strand later servers.
  for (const host of hosts.reverse()) {
    try {
      await host.dispose();
    } catch (cause) {
      failures.push(cause);
    }
  }
  if (failures.length === 1) throw failures[0];
  if (failures.length) throw new AggregateError(failures, 'DevKit server cleanup failed');
}

export { DEFAULT_IMPORTERS } from './importers.js';

export function ignoreDevKitCatalogPath(path: string): boolean {
  const normalized = path.replace(/\\/g, '/');
  return normalized.split('/').includes('shaders');
}

export function devKitDdcRoots(projectRoot: string): {
  readonly buildCacheRoot: string;
  readonly projectDdcRoot: string;
  readonly identityRoot: string;
} {
  return {
    buildCacheRoot: defaultBuildCacheRoot(projectRoot, process.env.FORGEAX_BUILD_CACHE_DIR),
    projectDdcRoot: resolve(projectRoot, '.forgeax', 'ddc', 'v2'),
    identityRoot: resolve(projectRoot),
  };
}

/** Bind cached images to the actual transitive Engine implementation, once per server. */
async function previewProducerIdentity(): Promise<string> {
  const visited = new Set<string>();
  const identities: [string, string][] = [];
  const visit = async (manifestPath: string): Promise<void> => {
    const path = await realpath(manifestPath);
    if (visited.has(path)) return;
    visited.add(path);
    const manifest = JSON.parse(await readFile(path, 'utf8')) as {
      name: string;
      dependencies?: Record<string, string>;
    };
    const resolver = createRequire(path);
    identities.push([manifest.name, await enginePackageRuntimeIdentity(dirname(path))]);
    await Promise.all(
      Object.keys(manifest.dependencies ?? {})
        .filter((name) => name.startsWith('@forgeax/engine-'))
        .map((name) => visit(resolver.resolve(`${name}/package.json`))),
    );
  };
  await Promise.all(
    ['app', 'preview'].map((name) =>
      visit(hostRequire.resolve(`@forgeax/engine-${name}/package.json`)),
    ),
  );
  return createHash('sha256')
    .update(JSON.stringify(identities.sort(([a], [b]) => a.localeCompare(b))))
    .update(previewBatchEntrySource())
    .digest('hex');
}

interface CanonicalKitLocation {
  readonly root: string;
  readonly guid: string;
}

/** Return authored single-material packs to the shader compiler's static graph. */
async function discoverMaterialPackages(
  inventory: Pick<ScanInventory, 'declarations'> | undefined,
): Promise<readonly string[]> {
  if (inventory === undefined) return [];
  const paths: string[] = [];
  for (const declaration of inventory.declarations.values()) {
    if (declaration.format !== 'pack.json') continue;
    const assets = declaredPackAssets(declaration.value);
    if (
      assets.length === 1 &&
      assets[0]?.kind === 'material' &&
      assets[0].payload?.kind === 'material'
    )
      paths.push(declaration.sourcePath);
  }
  return paths.sort();
}

const hostRequire = createRequire(import.meta.url);

type PackageExportValue = string | null | { readonly [key: string]: PackageExportValue };

function findInstalledEnginePackageRoot(start: string): string | undefined {
  let cursor = resolve(start);
  for (;;) {
    if (dirname(cursor) !== cursor && cursor.endsWith(`${sep}node_modules${sep}@forgeax`))
      return cursor;
    const parent = dirname(cursor);
    if (parent === cursor) return undefined;
    cursor = parent;
  }
}

async function engineWorkspacePackages(): Promise<ReadonlyMap<string, EngineWorkspacePackage>> {
  const sourceWorkspaceRoot = findEngineWorkspaceRoot();
  const packageRoot =
    sourceWorkspaceRoot !== undefined
      ? resolve(sourceWorkspaceRoot, 'packages')
      : findInstalledEnginePackageRoot(dirname(fileURLToPath(import.meta.url)));
  if (packageRoot === undefined) return new Map<string, EngineWorkspacePackage>();
  // A generated game is a pnpm workspace too, but it does not own a local
  // `packages/` tree. Its installed Engine packages are resolved by Node;
  // the workspace resolver is only an SDK/source-checkout fallback. A packaged
  // desktop DevKit has no pnpm workspace, so its staged node_modules/@forgeax
  // dependency closure is the equivalent immutable package root.
  if (!existsSync(packageRoot)) return new Map<string, EngineWorkspacePackage>();
  const packages = new Map<string, EngineWorkspacePackage>();
  for await (const { name, root, manifest } of enginePackageManifests(packageRoot))
    packages.set(name, { root, manifest });
  return packages;
}

function packageExportTarget(
  manifest: Readonly<Record<string, unknown>>,
  subpath: string,
  conditions: readonly string[] = ['browser', 'import', 'node', 'default'],
): string | undefined {
  const exportsValue = manifest.exports as PackageExportValue | undefined;
  if (exportsValue === undefined) {
    if (subpath.length > 0) return undefined;
    const main = manifest.module ?? manifest.main;
    return typeof main === 'string' ? main : undefined;
  }
  if (typeof exportsValue === 'string' || exportsValue === null)
    return subpath.length === 0 ? selectEnginePackageExport(exportsValue, conditions) : undefined;
  const keys = Object.keys(exportsValue);
  const subpathMap = keys.some((key) => key === '.' || key.startsWith('./'));
  if (!subpathMap)
    return subpath.length === 0 ? selectEnginePackageExport(exportsValue, conditions) : undefined;
  const requested = subpath.length === 0 ? '.' : `./${subpath}`;
  const exact = exportsValue[requested];
  if (exact !== undefined) return selectEnginePackageExport(exact, conditions);
  for (const key of keys) {
    const marker = key.indexOf('*');
    if (marker < 0) continue;
    const prefix = key.slice(0, marker);
    const suffix = key.slice(marker + 1);
    if (!requested.startsWith(prefix) || !requested.endsWith(suffix)) continue;
    const replacement = requested.slice(prefix.length, requested.length - suffix.length);
    const exportTarget = exportsValue[key];
    if (exportTarget === undefined) continue;
    const selected = selectEnginePackageExport(exportTarget, conditions);
    return selected?.replaceAll('*', replacement);
  }
  return undefined;
}

function engineWorkspaceImport(
  source: string,
  packages: ReadonlyMap<string, EngineWorkspacePackage>,
  conditions?: readonly string[],
): string | undefined {
  if (!source.startsWith('@forgeax/engine')) return undefined;
  const separator = source.indexOf('/', '@forgeax/engine'.length);
  const packageName = separator < 0 ? source : source.slice(0, separator);
  const subpath = separator < 0 ? '' : source.slice(separator + 1);
  const packageInfo = packages.get(packageName);
  if (packageInfo === undefined) return undefined;
  return enginePackageImport(packageInfo, subpath, conditions);
}

function enginePackageImport(
  packageInfo: EngineWorkspacePackage,
  subpath: string,
  conditions?: readonly string[],
): string | undefined {
  const target = packageExportTarget(packageInfo.manifest, subpath, conditions);
  if (target === undefined) return undefined;
  const absolute = resolve(packageInfo.root, target);
  if (!isFilesystemPathWithin(packageInfo.root, absolute, false)) return undefined;
  return absolute;
}

export async function createEngineWorkspaceResolverForProject(
  projectRoot: string,
): Promise<Plugin | undefined> {
  return (await projectEngineWorkspace(projectRoot)).plugins()[0];
}

async function projectEngineWorkspace(projectRoot: string) {
  const binding = await readEngineBinding(projectRoot);
  if (!binding.ok) throw new Error(`${binding.error.code}: ${binding.error.hint}`);
  const localRoot = binding.value?.path;
  const packages =
    localRoot === undefined
      ? await engineWorkspacePackages()
      : await inspectedEnginePackages(localRoot);
  return {
    localRoot,
    packages,
    plugins: (): Plugin[] =>
      packages.size ? [engineWorkspaceResolver(projectRoot, localRoot, packages)] : [],
  };
}

function engineWorkspaceResolver(
  projectRoot: string,
  localRoot: string | undefined,
  packages: ReadonlyMap<string, EngineWorkspacePackage>,
): Plugin {
  let conditions: readonly string[] | undefined;
  return {
    name: 'forgeax:devkit-engine-workspace-resolver',
    enforce: 'pre',
    async config(_config, environment) {
      if (environment.command !== 'serve') return;
      if (localRoot === undefined) {
        try {
          createRequire(resolve(projectRoot, 'package.json')).resolve(
            '@forgeax/engine/package.json',
          );
          return;
        } catch (cause) {
          const code = (cause as NodeJS.ErrnoException).code;
          // Hidden metadata still proves a project-owned package is installed.
          if (code === 'ERR_PACKAGE_PATH_NOT_EXPORTED') return;
          if (code !== 'MODULE_NOT_FOUND') throw cause;
        }
      }
      const app = packages.get('@forgeax/engine-app');
      if (app === undefined) return;
      // The workspace resolver supplies Engine to projects without an install.
      // Its same App closure must seed dependency discovery before the first page.
      return {
        optimizeDeps: {
          entries: await browserDependencyScanEntries(resolve(app.root, 'package.json')),
        },
      };
    },
    configResolved(config) {
      conditions = [...config.resolve.conditions, 'import', 'default'];
    },
    async resolveId(source, importer) {
      const bareSource = source.split('?', 1)[0] ?? source;
      if (!bareSource.startsWith('@forgeax/engine')) return null;
      if (localRoot !== undefined) return engineWorkspaceImport(bareSource, packages, conditions);
      try {
        const resolved = await this.resolve(source, importer, { skipSelf: true });
        if (resolved !== null) return resolved;
      } catch {
        // Fall through to the Engine workspace only when the external project
        // has no installed copy of this package.
      }
      return engineWorkspaceImport(bareSource, packages, conditions);
    },
  };
}

async function consumerEngineAliases(
  projectRoot: string,
): Promise<readonly { readonly find: string; readonly replacement: string }[]> {
  const root = resolve(projectRoot, 'node_modules', '.pnpm', 'node_modules', '@forgeax');
  try {
    const entries = await readdir(root, { withFileTypes: true });
    return entries
      .filter((entry) => entry.isDirectory() && entry.name.startsWith('engine-'))
      .map((entry) => ({
        find: `@forgeax/${entry.name}`,
        replacement: resolve(root, entry.name),
      }))
      .sort((a, b) => a.find.localeCompare(b.find));
  } catch {
    return [];
  }
}

async function resolveConsumerEngineAliases(
  projectRoot: string,
  binding: DevKitHostBinding | undefined,
  workspace: Awaited<ReturnType<typeof projectEngineWorkspace>>,
) {
  const hostRoot = binding?.backend.context.get('devkitBackend')?.hostPackageRoot;
  if (hostRoot === undefined) return consumerEngineAliases(projectRoot);
  const hostManifest = JSON.parse(await readFile(resolve(hostRoot, 'package.json'), 'utf8'));
  // An Engine-aware presentation borrows the executing source Host's vocabulary.
  // Its installed dependency supplies the default when no source workspace runs.
  if (hostManifest.dependencies?.['@forgeax/engine'] === undefined)
    return consumerEngineAliases(projectRoot);
  const presentationRequire = createRequire(resolve(hostRoot, 'package.json'));
  const sourcePackages =
    workspace.localRoot === undefined || workspace.localRoot === findEngineWorkspaceRoot()
      ? workspace.packages
      : await engineWorkspacePackages();
  const umbrella = sourcePackages.get('@forgeax/engine');
  const engineRoot =
    umbrella?.root ?? dirname(presentationRequire.resolve('@forgeax/engine/package.json'));
  const manifest =
    umbrella?.manifest ?? JSON.parse(await readFile(resolve(engineRoot, 'package.json'), 'utf8'));
  const engineRequire = createRequire(resolve(engineRoot, 'package.json'));
  const projectRequire = createRequire(resolve(projectRoot, 'package.json'));
  const projectEngineRequire =
    workspace.localRoot !== undefined
      ? undefined
      : createRequire(projectRequire.resolve('@forgeax/engine/package.json'));
  const aliases = [];
  for (const name of [
    '@forgeax/engine',
    ...Object.keys(manifest.dependencies ?? {}).filter((name) =>
      name.startsWith('@forgeax/engine-'),
    ),
  ]) {
    const selected = await realpath(dirname(engineRequire.resolve(`${name}/package.json`)));
    const target =
      (workspace.localRoot === undefined ? undefined : workspace.packages.get(name)?.root) ??
      dirname(
        projectEngineRequire?.resolve(`${name}/package.json`) ??
          projectRequire.resolve(`${name}/package.json`),
      );
    const actual = await realpath(target);
    if (
      actual !== selected &&
      (await enginePackageRuntimeIdentity(actual)) !==
        (await enginePackageRuntimeIdentity(selected))
    )
      throw new HostAssemblyError(
        'host-assembly-invalid',
        'the project and View Host to use the same Engine build',
        "Start View from the project's own Engine installation, or explicitly bind the project to this source Engine for source development.",
        {
          reason: `frontend Engine source conflict for ${name}: host=${selected}; project=${actual}. Select the same Engine build before opening this target.`,
        },
      );
    const fromSource = sourcePackages.get(name);
    const selectedPackage =
      fromSource?.root === selected
        ? fromSource
        : {
            root: selected,
            manifest: JSON.parse(await readFile(resolve(selected, 'package.json'), 'utf8')),
          };
    aliases.push({
      find: name,
      replacement: name,
      customResolver: (id: string) =>
        id === name || id.startsWith(`${name}/`)
          ? (enginePackageImport(selectedPackage, id.slice(name.length + 1)) ?? null)
          : null,
    });
  }
  return aliases.sort((a, b) => b.find.length - a.find.length);
}

async function hostFrontendModuleAlias(
  binding: DevKitHostBinding | undefined,
): Promise<{ readonly find: string; readonly replacement: string } | undefined> {
  const specifier = binding?.frontendModule?.specifier;
  const packageRoot = binding?.backend.context.get('devkitBackend')?.hostPackageRoot;
  if (
    specifier === undefined ||
    packageRoot === undefined ||
    specifier.startsWith('.') ||
    isAbsolute(specifier) ||
    specifier.includes(':')
  )
    return undefined;
  try {
    return {
      find: specifier,
      replacement: await realpath(
        createRequire(resolve(packageRoot, 'package.json')).resolve(specifier),
      ),
    };
  } catch (cause) {
    hostBindingError(
      `host package cannot resolve frontend module ${specifier} from ${packageRoot}: ${cause instanceof Error ? cause.message : String(cause)}`,
    );
  }
}

async function resolveCanonicalKit(
  bootstrapRoot: string,
  workspacePreview: boolean,
): Promise<CanonicalKitLocation | undefined> {
  if (bootstrapRoot !== 'resource-bootstrap' && !workspacePreview) return undefined;
  const packageJson = hostRequire.resolve('@forgeax/engine-preview/package.json');
  const root = resolve(packageJson, '..', 'assets/canonical-kit');
  if (!existsSync(root)) throw new Error(`canonical preview kit root is missing: ${root}`);
  const receiptPath = resolve(root, 'cook-receipt.json');
  const receipt = validateCanonicalKitReceipt(JSON.parse(await readFile(receiptPath, 'utf8')));
  if (!receipt.ok) throw new Error(`${receipt.error.code}: ${receipt.error.detail.field}`);
  const sourcePath = resolve(root, receipt.value.transport.source);
  const metaPath = resolve(root, receipt.value.transport.meta);
  if (!existsSync(sourcePath) || !existsSync(metaPath))
    throw new Error('canonical preview kit source and Meta must be package-owned files');
  const [source, meta] = await Promise.all([readFile(sourcePath), readFile(metaPath)]);
  for (const [file, bytes, expectedDigest] of [
    [receipt.value.transport.source, source, receipt.value.source.digest],
    [receipt.value.transport.meta, meta, receipt.value.source.metaDigest],
  ] as const) {
    const actualDigest = `sha256:${sha256(bytes)}`;
    if (actualDigest !== expectedDigest)
      throw Object.assign(new Error(`preview-kit-source-mismatch: ${file}`), {
        code: 'preview-kit-source-mismatch',
        expected: 'canonical preview kit source and Meta bytes to match their cook receipt',
        hint: 'Run the canonical kit producer and publish its source, Meta, and receipt together.',
        detail: { file, expectedDigest, actualDigest },
      });
  }
  return { root, guid: receipt.value.source.guid };
}

export function devKitHostBridge(
  binding?: DevKitHostBinding,
  assemblyInput?: HostAssembly | (() => Promise<HostAssembly>),
): Plugin & { releaseForRestart(): Promise<void> } {
  let dispose: ((restore?: boolean) => Promise<void>) | undefined;
  return {
    async releaseForRestart() {
      await dispose?.(false);
    },
    name: 'forgeax:devkit-backend-host',
    async configureServer(server) {
      const assembly =
        typeof assemblyInput === 'function'
          ? await assemblyInput()
          : (assemblyInput ??
            (binding
              ? composeBoundHostAssembly(binding, createHostAssembly())
              : createHostAssembly()));
      if (binding) validateHostBinding(binding);
      const http = server.httpServer;
      if (!http) return;
      const httpEvents: EventEmitter = http;
      const projected =
        binding?.frontendAssembly !== undefined || binding?.workspace?.execution === 'game';
      const previous = binding?.backend.assembly.current;
      const transport = binding?.backend.transport ?? createHostTransport();
      const backend = binding?.backend ?? (await createBackendHost({ assembly, transport }));
      if (binding && previous && !projected)
        await backend.update(assembly, { expectedRevision: previous.revision });
      const published = backend.assembly.current.revision;
      const sockets = new Set<() => void>();
      const socketServer = new WebSocketServer({ noServer: true });
      const workspaceSockets = new Map<string, WebSocket>();
      let admitting: HostAssembly | undefined;
      const projections = new Map<string, () => void>();
      const removeConnect = transport.onClientConnect((caller) => {
        if (admitting)
          projections.set(
            caller.connectionId,
            backend.bindProjection(caller, { assembly: admitting }),
          );
      });
      const removeDisconnect = transport.onClientDisconnect((caller) => {
        projections.get(caller.connectionId)?.();
        projections.delete(caller.connectionId);
      });
      const removeRevoke = binding?.pages?.onRevoke((page) => {
        workspaceSockets.get(page.sessionId)?.close();
        workspaceSockets.delete(page.sessionId);
      });
      const resolveWorkspace = (url: URL): DevKitWorkspacePage | undefined =>
        binding?.pages
          ? binding.pages.resolve(url.searchParams.get('forgeaxWorkspaceSession'))
          : binding?.workspace;
      socketServer.on(
        'connection',
        (socket: WebSocket, request: import('node:http').IncomingMessage) => {
          const workspace = resolveWorkspace(new URL(request.url ?? '/', 'http://localhost'));
          if (workspace) {
            workspaceSockets.get(workspace.sessionId)?.close();
            workspaceSockets.set(workspace.sessionId, socket);
            socket.once('close', () => {
              if (workspaceSockets.get(workspace.sessionId) === socket)
                workspaceSockets.delete(workspace.sessionId);
            });
          }
          admitting = workspace?.assembly ?? (projected ? assembly : undefined);
          let release: () => void;
          try {
            release = attachHostWebSocketServer(
              socket,
              transport,
              workspace
                ? {
                    kind: 'frontend',
                    sourceId: `forgeax-workspace:${workspace.sessionId}:${workspace.targetId}`,
                  }
                : {},
            );
          } finally {
            admitting = undefined;
          }
          sockets.add(release);
          socket.once('close', () => sockets.delete(release));
        },
      );
      const upgrade = (
        request: import('node:http').IncomingMessage,
        socket: import('node:stream').Duplex,
        head: Buffer,
      ) => {
        const url = new URL(request.url ?? '/', 'http://localhost');
        if (url.pathname !== '/__forgeax/host') return;
        const workspace = resolveWorkspace(url);
        if (
          (binding?.pages && !workspace) ||
          (workspace &&
            (url.searchParams.get('forgeaxWorkspaceSession') !== workspace.sessionId ||
              url.searchParams.get('forgeaxWorkspaceTarget') !== workspace.targetId ||
              url.searchParams.get('forgeaxWorkspaceToken') !== workspace.admissionToken))
        ) {
          socket.destroy();
          return;
        }
        socketServer.handleUpgrade(request, socket, head, (client) =>
          socketServer.emit('connection', client, request),
        );
      };
      httpEvents.on('upgrade', upgrade);
      const marker =
        binding && !projected
          ? backend.context.plugin({
              apply(ctx) {
                ctx.provide('devkitHostBinding', binding);
              },
            }).ctx.fiber
          : undefined;
      let disposed = false;
      const removeBackendDispose = binding?.backend.subscribeDispose(() => dispose?.(false));
      dispose = async (restore = true) => {
        if (disposed) return;
        disposed = true;
        httpEvents.off('upgrade', upgrade);
        removeBackendDispose?.();
        removeRevoke?.();
        removeConnect();
        removeDisconnect();
        for (const release of projections.values()) release();
        projections.clear();
        for (const release of sockets) release();
        sockets.clear();
        socketServer.close();
        await marker?.dispose();
        if (!binding) await backend.dispose();
        else if (
          !projected &&
          restore &&
          previous &&
          backend.assembly.current.revision === published
        )
          await backend.update(
            { ...previous, sessionGeneration: backend.assembly.current.sessionGeneration + 1 },
            { expectedRevision: published },
          );
      };
      httpEvents.once('close', () => {
        void dispose?.();
      });
    },
    async closeBundle() {
      await dispose?.();
    },
  };
}

/** The existing input fence identifies this generation, not a Git commit or final bundle. */
function projectSsrIdentity(
  facts: ProjectFacts,
  inventory: PluginSourceInventory,
  generation: {
    readonly command: 'serve' | 'build';
    readonly base: string;
    readonly bootstrapRoot: BootstrapRoot;
    readonly sessionGeneration: number;
    readonly animation: AnimationPlaybackOptions;
    readonly appOptions: DevKitAppOptions;
  },
): SsrAdmissionIdentity {
  const digest = (value: unknown): string => `sha256:${sha256(JSON.stringify(value))}`;
  const inputs = [
    ...new Map([
      ...[...inventory.sourceInputs].map(
        ([path, revision]) => [relative(facts.root, path).split(sep).join('/'), revision] as const,
      ),
      ...renderFeatureSourceInputs(facts.root, generation.appOptions.renderFeatures),
    ]),
  ].sort(([left], [right]) => left.localeCompare(right));
  const sourceTree = digest(inputs);
  const lockSha256 = digest(
    inputs.filter(([path]) =>
      ['package.json', 'pnpm-lock.yaml', 'bun.lock', 'package-lock.json'].includes(path),
    ),
  );
  return {
    sourceHead: `project:${facts.id}`,
    sourceTree,
    lockSha256,
    buildSha256: digest({
      sourceTree,
      lockSha256,
      roots: Object.entries(facts.roots).sort(([left], [right]) => left.localeCompare(right)),
      ...generation,
    }),
  };
}

function pluginProgramModule(root: 'engine' | 'frontend', namespace?: string): string {
  return `virtual:forgeax/plugin-programs/${namespace ? `${namespace}/` : ''}${root}`;
}

function hostStorageSource(target: BuildOptions['target'], projectId: string, channel?: string) {
  const id = JSON.stringify(projectId);
  if (target !== 'tauri')
    return {
      appImport: 'createBrowserGameSaves',
      platformImports: 'createBrowserFileStore',
      gameHost: `saves: createBrowserGameSaves(() => globalThis.indexedDB, ${id}),
          files: createBrowserFileStore(${id}, 'game-files'),`,
      service: '',
      options: (request: string) => request,
      bootstrapData: (data: string) => data,
    };
  return {
    appImport: 'createRecordGameSaves',
    platformImports:
      'createBrowserSaveRecords, createTauriRecordStore, createTauriFileStore, createTauriRuntimePackCache' +
      (channel === undefined ? ', serveTauriStorage' : ''),
    gameHost: `saves: createRecordGameSaves(createTauriRecordStore('saves', ${channel ?? 'undefined'}, createBrowserSaveRecords(() => globalThis.indexedDB, ${id}))),
          files: createTauriFileStore(${channel ?? ''}),`,
    service: `const storageChannel = workerExecution ? crypto.randomUUID() : undefined;
    if (storageChannel !== undefined)
      ctx.effect(() => serveTauriStorage(storageChannel), 'devkit/tauri-storage');`,
    options: (request: string) =>
      `{ ...(${request}), cache: createTauriRuntimePackCache(${channel ?? ''}) }`,
    bootstrapData: (data: string) => `{ ...${data}, storageChannel }`,
  };
}

function executionBootstrapSource(
  bootstrapRoot: BootstrapRoot,
  sessionGeneration: number,
  ssrIdentity: SsrAdmissionIdentity,
  projectId: string,
  target?: BuildOptions['target'],
  appOptions: DevKitAppOptions = {},
  staticPrograms = target === 'tauri',
  programNamespace?: string,
): string {
  const storage = hostStorageSource(target, projectId, 'data?.storageChannel');
  return `import { audioPlugin } from '@forgeax/engine/audio';
import { ${storage.appImport}, type GameHost } from '@forgeax/engine/app';
import { ${storage.platformImports} } from '@forgeax/engine/platform-browser';
import { skinningPlugin } from '@forgeax/engine/skinning';
import { root, createPrograms } from '${pluginProgramModule('engine', programNamespace)}';
import { runtimeBinding } from 'virtual:forgeax/pack-runtime';
import { createRuntimePackOptions${staticPrograms ? '' : ', createRuntimePackDeliveryClient'} } from './runtime-packs';
import { createGameVfx } from './game-vfx';
import { createGameRenderFeatures } from './game-render-features';
export default async function executionBootstrap(data) {
  const gameFeatures = ${JSON.stringify(bootstrapRoot === 'project-bootstrap')} ? createGameRenderFeatures() : { features: [], plugins: [], vfxProviders: [], vfxProvidersForWorld: undefined };
  const vfx = createGameVfx({ isolateViewGraph: data?.isolateVfxViewGraph === true, instanceArenas: data?.vfxInstanceArenas !== false, nativePlanning: data?.vfxNativePlanning !== false, retainedResources: data?.vfxRetainedResources !== false, dependencies: ${JSON.stringify(bootstrapRoot === 'project-bootstrap' ? (appOptions.vfxDependencies ?? []) : [])}, providers: gameFeatures.vfxProviders, providersForWorld: gameFeatures.vfxProvidersForWorld });
  ${staticPrograms ? '' : `let prepareDelivery: ReturnType<typeof createRuntimePackDeliveryClient> = async () => ({ error: 'Runtime Pack page bridge is not ready' });`}
  const bridge = {
    name: 'forgeax:worker-game-host', inject: ['world', 'assets', 'executionBootstrapHost'],
    apply(ctx) {
      ${staticPrograms ? '' : `const lifetime = new AbortController(); prepareDelivery = createRuntimePackDeliveryClient(data?.programDeliveryChannel, lifetime.signal); ctx.effect(() => () => lifetime.abort(), 'devkit/runtime-pack-delivery');`}
      ${gameProjectionSource}
      const inspection = { list: listGameProjection, read: readGameProjection };
      globalThis.__forgeaxGameInspection = inspection;
      ctx.effect(() => () => { if (globalThis.__forgeaxGameInspection === inspection) delete globalThis.__forgeaxGameInspection; gameProjectionDefinitions.clear(); }, 'devkit/source-inspection');
      ctx.provide('gameHost', { ...(ctx.executionBootstrapHost.canvas === undefined ? {} : { canvas: ctx.executionBootstrapHost.canvas }), drawingBufferSize: () => ctx.executionBootstrapHost.drawingBufferSize(), assets: ctx.assets, ...(ctx.executionBootstrapHost.port === undefined ? {} : { port: ctx.executionBootstrapHost.port }), app: { world: ctx.world, assets: ctx.assets }, ${storage.gameHost} gameProjection, setPointerLockAllowed: (allowed) => ctx.executionBootstrapHost.setPointerLockAllowed(allowed) } satisfies GameHost);
    },
  };
  const runtimePacks = ${storage.options(`await createRuntimePackOptions(runtimeBinding.scopeId${staticPrograms ? '' : ', () => prepareDelivery()'})`)};
  const pluginPrograms = createPrograms(crypto.randomUUID(), 'engine-worker', ${sessionGeneration}, runtimePacks.programHost);
  return {
    ssrIdentity: ${JSON.stringify(ssrIdentity)},
    runtimePacks: { ...runtimePacks, programHost: pluginPrograms.programHost ?? runtimePacks.programHost }, features: [vfx.feature, ...gameFeatures.features], plugins: [audioPlugin(), skinningPlugin(), vfx.plugin, ...gameFeatures.plugins, bridge], pluginPrograms, ...(root === null || ${JSON.stringify(bootstrapRoot === 'resource-bootstrap')} ? {} : { root: { guid: root } }),
  };
}
`;
}

function pipelineLibraryImports(options: DevKitAppOptions): string {
  return `${options.pipelineLibrary === undefined ? '' : "import pipelineLibraryUrl from './pipeline-library.json?url';\n"}${options.backgroundPipelineLibrary === undefined ? '' : "import backgroundPipelineLibraryUrl from './background-pipeline-library.json?url';\n"}${options.pipelineLibrary === undefined && options.backgroundPipelineLibrary === undefined ? '' : "import { decodeDocumentText } from '@forgeax/engine/codec';\n"}`;
}

function pipelineLibraryOptions(options: DevKitAppOptions): string {
  return `${options.pipelineLibrary === undefined ? '' : 'pipelineLibrary,'}${options.backgroundPipelineLibrary === undefined ? '' : '...(backgroundPipelineLibrary === undefined ? {} : { backgroundPipelineLibrary }),'}${options.backgroundPipelineLibraryConcurrency === undefined ? '' : `backgroundPipelineLibraryConcurrency: ${JSON.stringify(options.backgroundPipelineLibraryConcurrency)},`} `;
}

/** Generated startup-cover binding to the Engine load progress model (see App README). */
function startupProgressSource(appOptions: DevKitAppOptions): string {
  return `// The startup cover renders the Engine load progress model from navigation start.
const startupCover = bootstrapRoot === 'project-bootstrap' && recipeValue === null ? globalThis.__forgeaxStartup : undefined;
let finishStartupFrame;
if (startupCover?.progress !== undefined) {
  beginLoadSession('startup', ENGINE_STARTUP_PHASES, { startedAt: 0 });
  addLoadWork('engine-code', { total: 1, done: 1 });
  const loadingLabels = resolveLoadProgressLabels(${JSON.stringify(appOptions.loadingLabels ?? null)} ?? undefined);
  const stopStartupProgress = subscribeLoadProgress((snapshot) => startupCover.progress(describeLoadProgress(snapshot, loadingLabels)));
  startupCover.onEntered?.(() => {
    finishStartupFrame?.();
    stopStartupProgress();
    endLoadSession('startup');
  });
}
`;
}

function renderTaskYieldSource(value: DevKitAppOptions['renderTaskYield']): string {
  return JSON.stringify(value ?? 'none');
}

function gameVfxDependencies(options: DevKitAppOptions): readonly string[] {
  return options.vfxDependencies ?? [];
}

function pipelineLibraryLoadSource(options: DevKitAppOptions): {
  readonly helper: string;
  readonly background: string;
  readonly foreground: string;
} {
  const hasAny =
    options.pipelineLibrary !== undefined || options.backgroundPipelineLibrary !== undefined;
  return {
    helper: hasAny
      ? `const decodePipelineLibraryDoc = async (res, label) => { if (!res.ok) throw new Error(label + ' load failed: ' + res.status); const text = await decodeDocumentText(new Uint8Array(await res.arrayBuffer())); if (!text.ok) throw new Error(label + ' decode failed: ' + text.error.code); return JSON.parse(text.value); };`
      : '',
    background:
      options.backgroundPipelineLibrary === undefined
        ? ''
        : `const backgroundPipelineLibraryLoad = fetch(backgroundPipelineLibraryUrl).then((res) => decodePipelineLibraryDoc(res, 'Background pipeline library')).catch((cause) => { console.warn('[forgeax] background pipeline library unavailable', cause); return undefined; });`,
    foreground:
      options.pipelineLibrary === undefined
        ? ''
        : `const finishPipelineLibraryRead = beginLoadWork('downloads', 'pipeline-library.json'); const pipelineLibrary = await decodePipelineLibraryDoc(await fetch(pipelineLibraryUrl), 'Pipeline library'); finishPipelineLibraryRead();`,
  };
}

function previewRhiWindowFragments(enabled: boolean): {
  readonly imports: string;
  readonly helper: string;
  readonly create: string;
  readonly options: string;
  readonly arm: string;
} {
  if (!enabled) return { imports: '', helper: '', create: '', options: '', arm: '' };
  return {
    imports: `import { attachRecorder } from '@forgeax/engine/rhi-debug';
import { uploadTape } from '@forgeax/engine/rhi-debug/browser';
import { subscribeBrowserFrameSubmitted } from '@forgeax/engine/app';
import { RhiError } from '@forgeax/engine/rhi';
import { err } from '@forgeax/engine/types';`,
    helper: `async function previewRhiDiagnostic(context, canvas, targetId) {
  const controller = new AbortController(), backend = typeof navigator !== 'undefined' && navigator.gpu !== undefined ? await import('@forgeax/engine/rhi-webgpu') : await import('@forgeax/engine/rhi-wgpu');
  if ('ensureReady' in backend) await backend.ensureReady();
  const attached = attachRecorder(backend); if (!attached.ok) throw attached.error;
  const attachment = attached.value; let disposed = false, worldIdentity;
  const observation = { targetId, seed: 'omitted', evidence: 'commands-and-bindings', status: 'attached', mapping: 'partial', frames: [] };
  const publish = () => { if (!disposed) { try { canvas.dataset.forgeaxPreviewRhiWindow = JSON.stringify(observation); } catch {} } };
  const remove = subscribeBrowserFrameSubmitted(canvas, (submitted) => {
    if (observation.frames.length >= 4) return;
    const receipt = submitted.receipt, previous = observation.frames.at(-1);
    const valid = receipt !== undefined && worldIdentity !== undefined && submitted.worldIdentity === worldIdentity && receipt.frameId === submitted.frameId && receipt.deviceGeneration === submitted.deviceGeneration && (previous === undefined ? submitted.frameId === 1 : (submitted.frameId === previous.frameId + 1 && submitted.deviceGeneration === previous.deviceGeneration));
    const row = { tapeFrameIndex: observation.frames.length, frameId: submitted.frameId, deviceGeneration: submitted.deviceGeneration, worldIdentity: submitted.worldIdentity, presentation: receipt?.presentation, identityValid: valid, completion: receipt === undefined ? 'unavailable' : 'pending' };
    observation.frames.push(row); observation.mapping = observation.frames.length === 4 && observation.frames.every((f) => f.identityValid) ? 'complete' : 'partial'; publish();
    if (receipt !== undefined) void receipt.completed.then((r) => { row.completion = r.ok ? 'fulfilled' : 'error'; publish(); }, () => { row.completion = 'rejected'; publish(); });
  });
  context.effect(() => async () => { disposed = true; controller.abort(); remove(); const r = await attachment.dispose(); if (!r.ok) throw r.error; }, 'devkit/preview-rhi-window'); publish();
  return {
    options: { rhi: attachment.backend.rhi, rhiInstrumentation: { resolveSurfaceDevice(device) { const r = attachment.backend.unwrapDeviceForSurface(device); return r.ok ? r : err(new RhiError({ code: 'rhi-not-available', expected: 'The preview recorder resolves its surface device', hint: r.error.hint })); }, onFrameBoundary() { void attachment.frameBoundary(); }, onDeviceLost() { observation.mapping = 'partial'; attachment.deviceLost(); publish(); } } },
    async arm(world) {
      worldIdentity = world; observation.worldIdentity = world; observation.status = 'seeding'; publish();
      void attachment.captureFrames(4, { seed: { maxResourceBytes: 0 }, signal: controller.signal }).then(async (result) => {
        if (!result.ok) { observation.status = 'capture-error'; observation.error = result.error; publish(); return; }
        observation.status = 'uploading'; publish();
        const uploaded = await uploadTape(result.value, { signal: controller.signal });
        observation.status = uploaded.ok ? 'uploaded' : 'upload-error'; if (uploaded.ok) observation.artifact = uploaded.value; else observation.error = uploaded.error; publish();
      }).catch((cause) => { observation.status = 'capture-error'; observation.error = String(cause); publish(); });
      const seeded = await attachment.frameBoundary(); if (!seeded.ok) throw seeded.error;
      if (observation.status === 'seeding' && !controller.signal.aborted) observation.status = 'recording'; publish();
    },
  };
}
`,
    create:
      "const diagnostic = ['mesh', 'texture', 'equirect'].includes(asset.kind) ? await previewRhiDiagnostic(context, previewCanvas, targetId) : undefined;",
    options: '...diagnostic?.options,',
    arm: 'if (diagnostic !== undefined) await diagnostic.arm(created.value.world.identity);',
  };
}

function hostSource(
  facts: ProjectFacts,
  bootstrapRoot: BootstrapRoot,
  canonicalEnvironmentGuid?: string,
  binding?: DevKitHostBinding,
  rhiCaptureEnabled = false,
  devMode = false,
  initialAssembly: HostAssembly = createHostAssembly(),
  ssrIdentity?: SsrAdmissionIdentity,
  previewRhiWindow = false,
  animation: AnimationPlaybackOptions = {},
  target: BuildOptions['target'] = 'browser',
  appOptions: DevKitAppOptions = {},
  materialProfile?: BuildOptions['materialProfile'],
  staticPrograms = target === 'tauri',
  programNamespace?: string,
  viewportDebugView = false,
): string {
  const previewSource = workspacePreviewSource(binding, appOptions.canvasPixelRatio);
  const vpDebug = viewportDebugViewSourceFragments(devMode, viewportDebugView);
  const storage = hostStorageSource(target, facts.id);
  const rhiWindow = previewRhiWindowFragments(previewRhiWindow && !rhiCaptureEnabled);
  const pipelineLoads = pipelineLibraryLoadSource(appOptions);
  const runtimePackOptions = storage.options(
    `await createRuntimePackOptions(runtimeScopeBinding.scopeId${staticPrograms ? '' : ", undefined, ctx.get('frontendPlatform', false)?.createPackProgramHost"})`,
  );
  const deliverySource = nativeProgramSource(staticPrograms, appOptions, programNamespace);
  const boundRoot =
    binding?.workspace?.execution === 'game'
      ? undefined
      : (binding?.frontendAssembly ?? binding?.backend.assembly.current)?.root;
  const plugins =
    bootstrapRoot === 'resource-bootstrap' ? [] : [`audioPlugin()`, `skinningPlugin()`];
  const startupTimeout =
    facts.startupTimeoutMs === undefined ? 'null' : JSON.stringify(facts.startupTimeoutMs);
  const appOptionSource = `configuration,
            uiRoot: document.querySelector('#game-ui') ?? document.body,
            ${pipelineLibraryOptions(appOptions)}`;
  const appDeviceSource = `...(pointerLockAllowed === undefined ? {} : { pointerLockAllowed }),
            ...(gpuStub === undefined ? {} : { gpuStub }),`;
  return `${pipelineLibraryImports(appOptions)}import { forgeaxBundlerAdapter } from 'virtual:forgeax/bundler';
import { createProfiler } from '@forgeax/engine/profiler';
import type { App } from '@forgeax/engine/app';
import { addLoadWork, beginLoadSession, beginLoadWork, describeLoadProgress, endLoadSession, ENGINE_STARTUP_PHASES, resolveLoadProgressLabels, subscribeLoadProgress } from '@forgeax/engine/types';
import { activateExecutionRoot, assembleAssetRuntime, assembleRuntimePacks, createApp, createBrowserConfigurationHost, createRendererInspectionError, EngineConfigurationError, gameHostPlugin, ${storage.appImport}, syncCanvasDrawingBuffer, withEngineSettings } from '@forgeax/engine/app/browser';
import { Context, startNativePlugin } from '@forgeax/engine/plugin';
import { ShaderRegistry } from '@forgeax/engine/shader';
import { createRuntimePackOptions${deliverySource.importMember} } from './runtime-packs';
import { ${storage.platformImports} } from '@forgeax/engine/platform-browser';
${deliverySource.importBootstrap}
import { root as engineRoot, createPrograms as enginePrograms } from '${pluginProgramModule('engine', programNamespace)}';
import { root as hostRoot, rootDescriptor as hostDescriptor, createPrograms as hostPrograms } from '${pluginProgramModule('frontend', programNamespace)}';
import { AssetGuid } from '@forgeax/engine/pack/guid';
import { AssetRegistry, createCatalogSource, createCatalogHotSubscription } from '@forgeax/engine/assets-runtime';
import {
  createRuntimeAssetImportTransport,
  runtimeBinding,
} from 'virtual:forgeax/pack-runtime';
import { createFrontendHost } from '@forgeax/engine/host/frontend';
import { createBrowserFrontendPlatform, createFrontendPlatformPlugin } from '@forgeax/engine/host/platform';
import { createHostAssembly, canonicalHostJson } from '@forgeax/engine/host/protocol';
import { HOST_ASSEMBLY_SERVICE, HOST_ASSEMBLY_CHANGED_TOPIC } from '@forgeax/engine/host/transport';
import { audioPlugin } from '@forgeax/engine/audio';
import { createHostAudioConsumer } from '@forgeax/engine/audio-webaudio';
import { physicsComponentsPlugin } from '@forgeax/engine/physics';
import { skinningPlugin } from '@forgeax/engine/skinning';
import { numMipLevels, type SceneAsset } from '@forgeax/engine/types';
${previewSource.imports}
${rhiWindow.imports}

const initialAssembly = createHostAssembly({ ...${JSON.stringify(initialAssembly)}, ...(hostDescriptor === null ? {} : { root: hostDescriptor }) });
const hostContext = new Context();
${binding?.frontendModule?.prepare ? `const preparedFrontendModule = await import(${JSON.stringify(binding.frontendModule.specifier)}); const preparedFrontend = await startNativePlugin(hostContext, preparedFrontendModule[${JSON.stringify(binding.frontendModule.prepare)}], initialAssembly.root?.config, { timeoutMs: ${startupTimeout} }); if (!preparedFrontend.ok) throw preparedFrontend.error;` : ''}
const preparedPlatform = hostContext.get('frontendPlatform', false), frontendPlatform = preparedPlatform ?? createBrowserFrontendPlatform(), location = frontendPlatform.window.location;
const bootstrapRoot = ${JSON.stringify(bootstrapRoot)}, canonicalEnvironmentGuid = ${JSON.stringify(canonicalEnvironmentGuid ?? null)};
const query = new URLSearchParams(location.search);
const isolateVfxViewGraph = query.get('forgeax-vfx-view-graph') !== 'monolithic';
const vfxInstanceArenas = query.get('forgeax-vfx-instance-arena') !== 'individual';
const vfxNativePlanning = query.get('forgeax-vfx-planning') !== 'raw';
const vfxRetainedResources = query.get('forgeax-vfx-resources') !== 'declarations';
const resourceValue = query.get('forgeax-resource-preview'), resource = resourceValue === null ? undefined : JSON.parse(resourceValue);
const executionWorkers = ${JSON.stringify(bootstrapRoot === 'resource-bootstrap' || binding !== undefined ? null : environmentExecutionWorkers(appOptions.execution?.workers))};
const workerExecution = executionWorkers !== null;
const animation = ${JSON.stringify(animation)};
const previewCameraEntities = new WeakMap(), previewCameraTargets = new WeakMap();
${vfxCameraReadSource}
let vfxRuntimeHost;
const ensureVfxRuntimeHost = () => (vfxRuntimeHost ??= makeVfxRuntimeHost());
async function makeVfxRuntimeHost() {
  const [{ createVfxRuntimeHost }, { Camera }, { Transform }, { mat4 }] = await Promise.all([import('@forgeax/engine/vfx-render'), import('@forgeax/engine/render'), import('@forgeax/engine/scene'), import('@forgeax/engine/math')]);
  return createVfxRuntimeHost({ instanceArenas: vfxInstanceArenas, nativePlanning: vfxNativePlanning, retainedResources: vfxRetainedResources, ...(isolateVfxViewGraph ? { isolateViewGraph: true } : {}), camera: { read: (world) => readPreviewVfxCamera(world, Camera, Transform, mat4) } });
}
${rhiWindow.helper}
const previewVfxHosts = new WeakMap();
if (resource?.kind === 'vfx') await ensureVfxRuntimeHost();
${previewVfxBoundsSource}
const canvas = document.querySelector('#app');
if (!(canvas instanceof HTMLCanvasElement)) throw new Error('forgeax: missing canvas');
let latestFrameSubmission, latestTextureObservation;
canvas.addEventListener('forgeax:frame-submitted', (event) => {
  const d = event instanceof CustomEvent ? event.detail : undefined;
  if (d !== null && typeof d === 'object' && Number.isSafeInteger(d.frameId) && Number.isSafeInteger(d.deviceGeneration)) {
    const frame = { frameId: d.frameId, deviceGeneration: d.deviceGeneration };
    latestFrameSubmission = { ...frame, ...(d.receipt?.completed === undefined ? {} : { completed: d.receipt.completed }) };
    const currentApp = preparedResourceOwner?.app ?? appState.current;
    latestTextureObservation = typeof currentApp?.renderer?.inspect !== 'function' ? undefined : textureRendererObservation(preparedResourceOwner?.binding === undefined ? undefined : currentApp.renderer.inspect({ fields: ['frame', 'meshMaterialBindings'] }), preparedResourceOwner?.binding, frame);
  }
});
const engineWorkspaceSurface = canvas.parentElement ?? canvas, resizeCanvas = () => syncCanvasDrawingBuffer(canvas), resizeObserver = new ResizeObserver(resizeCanvas);
if (!workerExecution) { resizeObserver.observe(canvas); resizeCanvas(); }
const runtimeScopeBinding = runtimeBinding;
if (runtimeScopeBinding === undefined) throw new Error('forgeax: Vite Pack runtime binding is required in the generated host');
const assetCatalog = createCatalogSource({ url: import.meta.env.DEV ? runtimeScopeBinding.catalogUrl : new URL('pack-index.json', document.baseURI).href, ...(import.meta.env.DEV ? { expectedScope: runtimeScopeBinding, subscribe: createCatalogHotSubscription(import.meta.hot) } : {}) });
const bundlerAdapter = forgeaxBundlerAdapter(), bundler = { ...bundlerAdapter, shaderManifestUrl: new URL(bundlerAdapter.shaderManifestUrl, location.href).href, ...(import.meta.env.DEV ? { importTransport: createRuntimeAssetImportTransport(runtimeScopeBinding) } : {}) };
const assetPreparation = new WeakMap();
function prepareAssetRegistry(assets) {
  let pending = assetPreparation.get(assets);
  if (pending === undefined) assetPreparation.set(assets, (pending = (async () => { const catalog = await assets.enumerateCatalog(); if (!catalog.ok) throw catalog.error; })()));
  return pending;
}
function previewStable(value) {
  if (value instanceof ArrayBuffer) return 'ArrayBuffer:[' + new Uint8Array(value).join(',') + ']';
  if (ArrayBuffer.isView(value)) return value.constructor.name + ':[' + new Uint8Array(value.buffer, value.byteOffset, value.byteLength).join(',') + ']';
  if (Array.isArray(value)) return '[' + value.map(previewStable).join(',') + ']';
  if (value !== null && typeof value === 'object') return '{' + Object.keys(value).sort().map((k) => JSON.stringify(k) + ':' + previewStable(value[k])).join(',') + '}';
  return JSON.stringify(value) ?? 'null';
}
async function previewDigest(value) { return 'sha256:' + Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(previewStable(value)))), (b) => b.toString(16).padStart(2, '0')).join(''); }
function textureDimensions(payload) { const { width, height } = payload?.shape?.extent ?? {}; if (!Number.isSafeInteger(width) || width <= 0 || !Number.isSafeInteger(height) || height <= 0) throw new Error('TextureAsset shape.extent must provide positive width and height'); return [width, height]; }
function textureMipCount(payload) {
  const mips = payload?.mips;
  if (mips?.kind === 'packed') { if (!Number.isSafeInteger(mips.levelCount) || mips.levelCount <= 0) throw new Error('TextureAsset packed mips must provide a positive levelCount'); return mips.levelCount; }
  if (mips?.kind !== 'generate') return 1;
  const [width, height] = textureDimensions(payload), depth = payload?.shape?.viewDimension === '3d' ? payload.shape.extent.depth : 1;
  return numMipLevels({ width, height }, Number.isSafeInteger(depth) && depth > 0 ? depth : 1);
}
function texturePayloadClass(payload) {
  const bytes = payload?.data;
  if (!(bytes instanceof Uint8Array || bytes instanceof Uint8ClampedArray || (Array.isArray(bytes) && bytes.every((v) => typeof v === 'number'))) || bytes.length === 0) return undefined;
  if (bytes.every((v) => v === 0)) return 'black';
  const format = String(payload?.format ?? '').toLowerCase();
  if (format.startsWith('r') && !format.startsWith('rg')) return 'single-channel';
  if (format.startsWith('rgba') || format.startsWith('bgra')) {
    let hasAlpha = false;
    for (let i = 3; i < bytes.length; i += 4) { if (!(i in bytes)) continue; if (bytes[i] !== 0) return 'color'; hasAlpha = true; }
    if (hasAlpha) return 'transparent';
  }
  return 'color';
}
function selectedMaterialPass(payload) {
  const passes = Array.isArray(payload?.passes) ? payload.passes : [];
  return passes.find((p) => !/shadow|depth/i.test(String(p?.renderState?.tags?.LightMode ?? p?.name))) ?? passes[0];
}
function textureRendererObservation(inspection, expected, frame) {
  const f = inspection?.frame;
  if (frame === undefined || f?.frameId !== frame.frameId || f?.deviceGeneration !== frame.deviceGeneration) return { rendererTextureResident: false, textureHandleCount: 0 };
  const bindings = Array.isArray(inspection?.meshMaterialBindings) ? inspection.meshMaterialBindings : [];
  const selected = expected === undefined ? undefined : bindings.find((b) => b.entityKey === expected.entityKey && (expected.worldIdentity === undefined || b.worldIdentity === expected.worldIdentity));
  const idx = selected === undefined || expected?.materialHandle === undefined ? -1 : selected.bindings.findIndex((b) => b.handle === expected.materialHandle);
  const res = idx >= 0 ? selected?.residency[idx] : undefined;
  const resident = res !== undefined && (res.readiness === 'ready' || res.readiness === 'last-known-good') && expected?.textureHandle !== undefined && res.textures.some((t) => t.handle === expected.textureHandle);
  return { rendererTextureResident: resident, textureHandleCount: res?.textures.length ?? 0 };
}
async function previewOwnerFacts(assets, resource, payload, textureBudget) {
  if (resource.kind === 'material') {
    const primaryPass = selectedMaterialPass(payload);
    const program = primaryPass?.program?.module, pass = primaryPass?.name;
    return { ...(textureBudget === undefined ? {} : { sampledTextureLimit: textureBudget.limit, sampledTextureRequired: textureBudget.required, sampledTextureTransmission: textureBudget.transmission, sampledTextureConflicts: textureBudget.conflicts.join(','), sampledTextureParallax: textureBudget.parallax }), subjectDigest: await previewDigest(payload), bindingsDigest: await previewDigest(payload.passes), closureDigest: await previewDigest(payload.values ?? payload.passes), ...(typeof program === 'string' ? { program } : {}), ...(typeof pass === 'string' ? { pass } : {}) };
  }
  if (resource.kind === 'mesh') return { subjectDigest: await previewDigest(payload), vertexDigest: await previewDigest(payload.vertices), indexDigest: await previewDigest(payload.indices ?? []), submeshDigest: await previewDigest(payload.submeshes), aabbDigest: await previewDigest(payload.aabb) };
  if (resource.kind === 'texture') {
    const [width, height] = textureDimensions(payload), mipCount = textureMipCount(payload), filter = 'linear', payloadClass = texturePayloadClass(payload);
    return { subjectDigest: await previewDigest(payload), boundDigest: await previewDigest({ width, height, format: payload.format }), uvDigest: await previewDigest({ offset: [0, 0], scale: [1, 1], rotation: 0 }), bindingDigest: await previewDigest({ format: payload.format, colorSpace: payload.colorSpace, filter, mipCount }), format: payload.format, colorSpace: payload.colorSpace, filter, mipCount, dimensions: [width, height], ...(payloadClass === undefined ? {} : { payloadClass }) };
  }
  return undefined;
}
${gameProjectionSource}
const yieldMacrotask = () => new Promise((resolve) => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); resolve(); }; c.port2.postMessage(0); });
async function advanceGameTime(app, { seconds, stepSeconds, timeoutMs, render = false }) {
  if (!import.meta.env.DEV) return { ok: false, frames: 0, error: 'advance runs only on a development host' };
  const frames = Math.ceil(seconds / stepSeconds - 1e-9), deadline = performance.now() + timeoutMs, clock = playClock?.status().running === true ? playClock : undefined, releaseClock = clock?.suspend(), paused = app.pause().ok && clock === undefined;
  let stepped = 0, steppedSeconds = 0;
  try {
    while (stepped < frames) {
      const delta = Math.min(stepSeconds, seconds - stepped * stepSeconds), result = app.stepFrame(delta, { render: render || stepped === frames - 1 });
      if (result.ok) { stepped += 1; steppedSeconds += delta; continue; }
      if (result.error.detail?.reason !== 'credit' || performance.now() > deadline) return { ok: false, frames: stepped, error: result.error.code + ' ' + JSON.stringify(result.error.detail) };
      await yieldMacrotask();
    }
    return { ok: true, frames: stepped };
  } finally { if (paused) app.resume(); releaseClock?.(steppedSeconds); }
}
${createPlayClock.toString()}
let playClock;
function clockGameTime(app, request) {
  if (!import.meta.env.DEV) return { running: false, error: 'the time scale runs only on a development host' };
  if (request?.action === 'start') { playClock?.stop(); playClock = createPlayClock(app, request.scale, request.stepSeconds, { now: () => performance.now(), delay: (ms) => new Promise((r) => setTimeout(r, ms)), idle: yieldMacrotask }); return playClock.status(); }
  if (request?.action === 'step') return playClock?.step(request.frames) ?? { running: false, error: 'the play clock is not started' };
  if (request?.action === 'stop') { const status = playClock?.stop(); playClock = undefined; return status ?? { running: false }; }
  return playClock?.status() ?? { running: false };
}
const loadUiInspection = () => import('@forgeax/engine/ui').then((m) => m.inspectUi);
async function inspectGameRenderer(app, isCurrent) {
  const failure = (reason, cause) => { const e = createRendererInspectionError(reason, typeof cause === 'string' ? cause : undefined); return { ok: false, error: { code: e.code, expected: e.expected, hint: e.hint, detail: e.detail } }; };
  if (!isCurrent()) return failure('stale-session');
  try {
    const fields = ['state', 'frame', 'capabilities', 'deviceInfo']; let result;
    if (app.renderer !== undefined) { if (typeof app.renderer.state !== 'function' || app.renderer.state() !== 'alive') return failure('not-ready'); result = { ok: true, value: app.renderer.inspect({ fields }) }; }
    else if (typeof app.remoteEval === 'function') result = await app.remoteEval('return await execution.inspectRenderer({ fields: ["state", "frame", "capabilities", "deviceInfo"] });');
    else return failure('not-ready');
    if (!isCurrent()) return failure('stale-session');
    if (result === null || typeof result !== 'object' || typeof result.ok !== 'boolean' || (result.ok && (result.value === null || typeof result.value !== 'object'))) return failure('invalid-result');
    const snapshot = structuredClone(result.ok ? { ok: true, value: Object.fromEntries(fields.map((f) => [f, result.value[f]])) } : result);
    return isCurrent() ? snapshot : failure('stale-session');
  } catch (cause) { return failure(isCurrent() ? 'inspection' : 'stale-session', cause instanceof Error ? cause.message : undefined); }
}
function createGameInspection(app, projection, diagnostics) {
  const current = () => globalThis.__forgeaxGameInspection === inspection && appState.current === app;
  const inspection = { configuration: () => app.configuration?.inspect(), setQuality: (selection) => app.configuration?.setQuality(selection), ...projection, ...(diagnostics === undefined ? {} : { advance: (req) => advanceGameTime(app, req), clock: (req) => clockGameTime(app, req), ui: (req) => diagnostics.inspectUi(current() ? document.body : undefined, req), inspectRenderer: () => inspectGameRenderer(app, () => diagnostics.isLive() && current()), renderer: diagnostics.renderer }) };
  return inspection;
}
function exposeGameInspection(app, inspectUi, isLive = () => true) {
  const rendererErrors = trackRendererErrors(app, import.meta.env.DEV);
  globalThis.__forgeaxGameInspection = createGameInspection(app, { list: () => listGameProjection(), read: (id) => readGameProjection(id) }, { isLive, inspectUi, renderer() { const i = app.renderer.inspect(); return { state: i.state, frameId: i.frame.frameId, frame: i.frame, capabilities: i.capabilities, limits: i.limits, execution: app.execution.report(), configuration: app.configuration?.inspect(), lastError: app.lastError, rendererError: rendererErrors.read() }; } });
}
function rendererErrorSource(error) { let source; for (let entry = error, depth = 0; entry !== null && typeof entry === 'object' && depth < 8; entry = entry.detail?.cause, depth += 1) if (typeof entry.code === 'string' && !entry.code.startsWith('app-')) source = entry; return source; }
function trackRendererErrors(app, log) {
  let latest = null, count = 0; const logged = new Set(), completed = () => app.execution.report().frame.completed;
  const unsubscribe = app.onError((error) => {
    const source = rendererErrorSource(error); if (source === undefined) return;
    count += 1; latest = { code: source.code, message: String(source.hint ?? source.message ?? '').slice(0, 2000), frame: completed() };
    const key = latest.code + ' ' + latest.message; if (!log || logged.has(key) || logged.size >= 16) return;
    logged.add(key); console.warn('[forgeax] renderer error ' + latest.code + ' at frame ' + latest.frame + ': ' + latest.message + ' (logged once; __forgeaxGameInspection.renderer().rendererError counts repeats)');
  });
  return { read: () => (latest === null ? null : { ...latest, framesAgo: Math.max(0, completed() - latest.frame), count }), unsubscribe };
}
let preparedResourceOwner;
${resourcePresentationSource}
${previewSource.lighting}
async function prepareProject(app) { await prepareAssetRegistry(app.assets); if (resource === undefined) return; preparedResourceOwner = await prepareResourcePreview(app, resource); return preparedResourceOwner.facts; }
const gpuPassTiming = query.get(${JSON.stringify(GPU_PASS_TIMING_PARAM)}) === '1' ? {} : undefined, renderAblation = query.get('forgeax-render-ablation') ?? undefined, shadowWorkload = query.get('forgeax-shadow-workload') === '1' ? true : undefined, geometryLane = query.get('forgeax-geometry-lane') === 'direct' ? 'direct' : undefined;
const featureReadOnlyDepthBatchDiagnostic = (() => {
  const v = query.getAll('forgeax-feature-read-only-depth-batch'); if (v.length === 0) return undefined; if (v.length !== 1 || (v[0] !== '0' && v[0] !== '1')) throw new Error('Read-only depth batching diagnostic requires exactly one 0 or 1'); return v[0] === '1';
})();
const gbufferBatchOrderDiagnostic = (() => {
  const order = query.get('forgeax-gbuffer-order'), encoded = query.get('forgeax-gbuffer-program-digests'); if (order === null && encoded === null) return undefined; if ((order !== 'near' && order !== 'far') || encoded === null) throw new Error('GBuffer ordering diagnostic requires near/far order and audited program digests'); const programDigests = JSON.parse(encoded); if (!Array.isArray(programDigests) || programDigests.length > 128 || !programDigests.every((d) => typeof d === 'string' && /^sha256:[0-9a-f]{64}$/.test(d))) throw new Error('GBuffer ordering diagnostic program digests must be SHA-256 values'); return { order, programDigests };
})();
const renderTaskYield = ['features', 'completion', 'none'].includes(query.get('forgeax-render-task-yield') ?? '') ? query.get('forgeax-render-task-yield') : ${renderTaskYieldSource(appOptions.renderTaskYield)};
const renderPipelineCapacity = ({ '2': 2, '3': 3, '4': 4 })[query.get('forgeax-render-pipeline-capacity') ?? ''] ?? ${JSON.stringify(appOptions.renderPipelineCapacity ?? 3)};
const dynamicGeometryMeshBudgetBytes = query.has('forgeax-dynamic-mesh-budget-bytes') ? Number(query.get('forgeax-dynamic-mesh-budget-bytes')) : ${JSON.stringify(appOptions.dynamicGeometryMeshBudgetBytes)};
const textureMipSkip = query.has('forgeax-texture-mip-skip') ? Number(query.get('forgeax-texture-mip-skip')) : ${JSON.stringify(appOptions.textureMipSkip)};
const cpuProfileRequested = query.get('forgeax-cpu-profile') === '1', rhiCaptureRequested = query.get('forgeax-rhi-capture') === '1' || ${JSON.stringify(rhiCaptureEnabled)};
const gpuStub = query.get('forgeax-gpu-stub') === '1' ? (await import('@forgeax/engine/rhi-webgpu')).DEFAULT_WEBGPU_STUB_PROFILE : undefined;
const renderBackendValue = query.get('forgeax-render-backend');
const renderBackend = renderBackendValue === 'auto' || renderBackendValue === 'webgpu' || renderBackendValue === 'webgl2' ? renderBackendValue : undefined;
if (query.has('forgeax-render-backend') && renderBackend === undefined) throw new EngineConfigurationError('configuration-invalid', { path: 'rendering.renderBackend', reason: 'unknown backend selector' });
const resolutionScaleValue = query.get('forgeax-resolution-scale');
const resolutionScale = resolutionScaleValue !== null && resolutionScaleValue.trim() !== '' ? Number(resolutionScaleValue) : undefined;
if (query.has('forgeax-resolution-scale') && (resolutionScale === undefined || !Number.isFinite(resolutionScale) || resolutionScale < 0.25 || resolutionScale > 1)) throw new EngineConfigurationError('configuration-invalid', { path: 'rendering.qualityLimits.resolutionScale', reason: 'resolution scale must be between 0.25 and 1' });
const configuration = withEngineSettings(${JSON.stringify(engineConfigurationForAppOptions(appOptions, 'browser'))}, {
  ...(animation === undefined ? {} : { simulation: { animation } }), ${previewSource.presentation}
  rendering: { ...(query.has('forgeax-dynamic-mesh-budget-bytes') ? { resources: { dynamicGeometryMeshBudgetBytes } } : {}), ...(query.has('forgeax-texture-mip-skip') || query.has('forgeax-resolution-scale') ? { qualityLimits: { ...(query.has('forgeax-texture-mip-skip') ? { textureMipSkip } : {}), ...(query.has('forgeax-resolution-scale') ? { resolutionScale } : {}) } } : {}), ...(renderBackend === undefined ? {} : { renderBackend }) },
  execution: { ...(query.has('forgeax-render-pipeline-capacity') ? { renderPipelineCapacity } : {}), ...(executionWorkers === null || Object.keys(executionWorkers).length === 0 ? {} : { workers: executionWorkers }) },
});
const profiler = ${JSON.stringify(devMode)} || cpuProfileRequested ? createProfiler() : undefined;
const workspaceTarget = query.has('forgeaxWorkspace') && !workerExecution && bootstrapRoot === 'project-bootstrap', workspaceGame = workspaceTarget && query.get('forgeaxWorkspace') === 'game', workspaceMode = workspaceTarget && !workspaceGame;
const workspaceTargetId = query.get('forgeaxWorkspaceTarget') ?? 'forgeax-workspace-target', workspaceResultService = workspaceTarget ? (await import('@forgeax/engine/app')).engineWorkspaceResultService(workspaceTargetId) : undefined;
const recipeValue = query.get('forgeax-tool-recipe');
${startupProgressSource(appOptions)}const snapshotValue = query.get('forgeax-tool-snapshot'), runIdValue = query.get('forgeax-tool-run-id');
const appState: { current?: App | import('@forgeax/engine/app').ExecutionApp } = {};
let disposeFrontendHost, activateGameHost: (() => Promise<void>) | undefined, removeStartupErrorListener, removeStartupInputBinding, activateWorkspace;
const notifyWorkspacePageLost = workspaceResultService !== undefined ? () => { if (hostTransport === undefined) return; const sessionId = query.get('forgeaxWorkspaceSession') ?? 'forgeax-workspace-session'; void hostTransport.request(workspaceResultService, { kind: 'lost', id: 'page-lost:' + sessionId, sessionId, targetId: workspaceTargetId }).catch(() => {}); } : undefined;
const appBootstrapPlugin = {
  name: 'forgeax:generated-app-bootstrap',
  inject: workspaceGame ? ['engineWorkspaceInput'] : [],
  async apply(ctx) {
    const ownsPageLifecycle = bootstrapRoot !== 'resource-bootstrap' && resource === undefined && recipeValue === null;
    let pageHidden = false;
    ctx.effect(() => {
      const onPageHide = () => { pageHidden = true; notifyWorkspacePageLost?.(); resizeObserver.disconnect(); if (disposeFrontendHost !== undefined) void disposeFrontendHost(); else void appState.current?.dispose(); };
      if (ownsPageLifecycle) window.addEventListener('pagehide', onPageHide, { once: true });
      return () => { if (ownsPageLifecycle) window.removeEventListener('pagehide', onPageHide); };
    }, 'devkit/generated-page-lifecycle');
    const pointerLockAllowed = query.has('forgeaxCapture') || recipeValue !== null ? () => false : undefined;
    let touchControls = window.matchMedia('(pointer: coarse)').matches;
    const controlModeListeners = new Set<() => void>();
    const controlMode: NonNullable<import('@forgeax/engine/app').GameHost['controlMode']> = {
      read: () => document.pointerLockElement === canvas ? 'pointer-locked' : touchControls ? 'touch' : 'pointer',
      subscribe: listener => { controlModeListeners.add(listener); return () => { controlModeListeners.delete(listener); }; },
    };
    ctx.effect(() => {
      const notify = () => { for (const listener of controlModeListeners) listener(); };
      const pointer = (event: PointerEvent) => {
        if (event.pointerType !== 'touch' && event.pointerType !== 'mouse' && event.pointerType !== 'pen') return;
        const next = event.pointerType === 'touch';
        if (next === touchControls) return;
        touchControls = next; notify();
      };
      document.addEventListener('pointerdown', pointer, { capture: true });
      document.addEventListener('pointerlockchange', notify);
      return () => { document.removeEventListener('pointerdown', pointer, { capture: true }); document.removeEventListener('pointerlockchange', notify); controlModeListeners.clear(); };
    }, 'devkit/game-control-mode');
    if (profiler !== undefined) ctx.provide('profiler', profiler);
    ${staticPrograms ? '' : `const programDeliveryChannel = workerExecution ? crypto.randomUUID() : undefined; if (programDeliveryChannel !== undefined) ctx.effect(() => serveRuntimePackDelivery(programDeliveryChannel), 'devkit/runtime-pack-delivery');`}
    ${storage.service}
    const gameChannel = workerExecution || (bootstrapRoot === 'project-bootstrap' && !workspaceMode) ? new MessageChannel() : undefined;
    if (gameChannel !== undefined) ctx.effect(() => () => { gameChannel.port1.close(); gameChannel.port2.close(); }, 'devkit/game-channel');
    ${pipelineLoads.helper}
    ${pipelineLoads.background}
    const runtimePacks = workerExecution ? undefined : ${runtimePackOptions};
    const pluginPrograms = workerExecution ? undefined : enginePrograms(crypto.randomUUID(), 'engine-main', initialAssembly.sessionGeneration, runtimePacks.programHost);
    const hasGameFeatures = !workerExecution && bootstrapRoot === 'project-bootstrap' && !workspaceMode && resource === undefined && recipeValue === null;
    const localGameModules = hasGameFeatures ? await Promise.all([import('./game-render-features'), import('./game-vfx')]) : undefined;
    const gameFeatures = localGameModules?.[0].createGameRenderFeatures() ?? { features: [], plugins: [], vfxProviders: [], vfxProvidersForWorld: undefined };
    const gameVfx = localGameModules?.[1].createGameVfx({ isolateViewGraph: isolateVfxViewGraph, instanceArenas: vfxInstanceArenas, nativePlanning: vfxNativePlanning, retainedResources: vfxRetainedResources, dependencies: ${JSON.stringify(gameVfxDependencies(appOptions))}, providers: gameFeatures.vfxProviders, providersForWorld: gameFeatures.vfxProvidersForWorld });
    let hostAudio: ReturnType<typeof createHostAudioConsumer> | undefined;
    ${pipelineLoads.foreground}
    ${appOptions.backgroundPipelineLibrary === undefined ? '' : 'const backgroundPipelineLibrary = await backgroundPipelineLibraryLoad;'}
    ${vpDebug.setup}
    const result = await createApp(
      canvas,
      workerExecution ? {
        ${appOptionSource}
        execution: {
          workers: executionWorkers, ${deliverySource.bootstrapOption}
          bootstrapData: ${storage.bootstrapData(deliverySource.bootstrapData)},
          ...(gameChannel === undefined ? {} : { bootstrapPort: gameChannel.port2 }),
          frameTimeoutMs: ${facts.frameTimeoutMs === undefined ? 'undefined' : JSON.stringify(facts.frameTimeoutMs)},
          startupTimeoutMs: ${startupTimeout}, bootstrap: ${deliverySource.bootstrapUrl},
          assetCatalog: { url: import.meta.env.DEV ? runtimeScopeBinding.catalogUrl : new URL('pack-index.json', document.baseURI).href, ...(import.meta.env.DEV ? { expectedScope: runtimeScopeBinding, runtimeBinding: runtimeScopeBinding } : {}) },
          diagnostics: {
            profiler: import.meta.env.DEV || cpuProfileRequested, rhiCapture: rhiCaptureRequested,
            ...(gpuPassTiming === undefined ? {} : { gpuPassTiming }), ...(shadowWorkload === undefined ? {} : { shadowWorkload }),
            ...(geometryLane === undefined ? {} : { geometryLane }), ...(gbufferBatchOrderDiagnostic === undefined ? {} : { gbufferBatchOrderDiagnostic }),
            ...(featureReadOnlyDepthBatchDiagnostic === undefined ? {} : { featureReadOnlyDepthBatchDiagnostic }),
            renderTaskYield, ...(query.get('forgeax-browser-presentation') === '1' ? { browserRenderPresentation: true } : {}), renderPipelineCapacity,
          },
        },
        ${appDeviceSource}
      } : {
        ${appOptionSource}
        context: ctx.root,
        ${ssrIdentity === undefined ? '' : `ssrIdentity: ${JSON.stringify(ssrIdentity)},`}
        assetCatalog, pluginPrograms, runtimePacks: { ...runtimePacks, programHost: pluginPrograms.programHost ?? runtimePacks.programHost },
        gpuPassTiming, ...(renderAblation === undefined ? {} : { renderAblation }), ...(shadowWorkload === undefined ? {} : { shadowWorkload }),
        profiler, ...(workspaceTarget ? { viewportHitWarmup: true } : {}), ${vpDebug.appOption} ...(workspaceGame ? { input: ctx.engineWorkspaceInput.game } : {}),
        plugins: [${plugins.join(', ')}${plugins.length > 0 ? ', ' : ''}...(workspaceMode ? [physicsComponentsPlugin()] : []), ...(gameVfx === undefined ? [] : [gameVfx.plugin]), ...gameFeatures.plugins],
        ...(workspaceMode ? { features: [(await ensureVfxRuntimeHost()).feature] } : gameVfx === undefined ? {} : { features: [gameVfx.feature, ...gameFeatures.features] }),
        ...(import.meta.env.DEV ? { assetRuntimeBinding: runtimeScopeBinding } : {}),
        ${appDeviceSource}
      },
      {
        ...bundler, ...(Reflect.has(globalThis, '__forgeaxSingleHtml') ? { workerScriptDelivery: 'embedded' } : {}),
        configurationHost: bundler.configurationHost ?? createBrowserConfigurationHost(${JSON.stringify(facts.id)}),
        ...(workerExecution || bootstrapRoot !== 'resource-bootstrap' ? {
          createHostAudio: (options?: Parameters<typeof createHostAudioConsumer>[1]) => {
            const factory = bundler.createHostAudio ?? ctx.get('executionHostAudioFactory');
            return (hostAudio = factory === undefined ? createHostAudioConsumer(undefined, options) : factory(options));
          },
        } : {}),
        ...(workerExecution ? { importTransport: undefined } : {}),
      },
    );
    if (!result.ok) throw result.error;
    const app = result.value;
    if (!workerExecution && (gbufferBatchOrderDiagnostic !== undefined || featureReadOnlyDepthBatchDiagnostic !== undefined)) {
      const selected = app.renderer.setProfile({ ...app.renderer.inspect().profile, ...(gbufferBatchOrderDiagnostic === undefined ? {} : { gbufferBatchOrderDiagnostic }), ...(featureReadOnlyDepthBatchDiagnostic === undefined ? {} : { featureReadOnlyDepthBatchDiagnostic }) });
      if (!selected.ok) throw selected.error;
    }
    appState.current = app;
    ${vpDebug.globalSetup}
    ctx.effect(() => async () => { (await app.dispose()).unwrap(); if (appState.current === app) appState.current = undefined; }, 'devkit/generated-app-resource');
    ${materialBuildCapabilityGuard(materialProfile)}
    if (pageHidden) throw new Error('forgeax: page left during App startup');
    if (workerExecution) {
      // DOM plugins
      const assets = new AssetRegistry({ shaderRegistry: new ShaderRegistry({ manifestUrl: undefined }), importTransport: bundler.importTransport });
      const assembly = assembleAssetRuntime(assets, [], { ownsRegistry: true, catalogSource: assetCatalog, ...(import.meta.env.DEV ? { runtimeBinding: runtimeScopeBinding } : {}) });
      if (!assembly.ok) { await app.dispose(); throw assembly.error; }
      const uiRoot = document.querySelector('#game-ui');
      ctx.provide('assets', assets);
      const host = {
        app, assets, get audio() { return hostAudio?.engine; }, ${storage.gameHost} ...(gameChannel === undefined ? {} : { port: gameChannel.port1 }),
        get canvas() { return ('canvas' in app ? app.canvas : undefined) ?? canvas; },
        drawingBufferSize: () => { const current = ('canvas' in app ? app.canvas : undefined) ?? canvas; return { width: current.width, height: current.height }; },
        uiRoot: uiRoot instanceof HTMLElement ? uiRoot : document.body, controlMode,
        setPointerLockAllowed: (allowed: boolean) => app.input?.setPointerLockAllowed?.(allowed),
        gameProjection,
      } satisfies import('@forgeax/engine/app').GameHost;
      ctx.provide('gameHost', host);
      ctx.effect(() => () => assembly.value.dispose(), 'devkit/host-assets');
      const localInspection = globalThis.__forgeaxGameInspection;
      const diagnostics = import.meta.env.DEV || cpuProfileRequested || ${JSON.stringify(target === 'tauri')};
      const sourceRead = (method: 'list' | 'read', id?: string) => app.remoteEval === undefined ? localInspection?.[method](id) : app.remoteEval('globalThis.__forgeaxGameInspection.' + method + '(' + (id === undefined ? '' : JSON.stringify(id)) + ')');
      const diagnosticReads = diagnostics ? { inspectUi: await loadUiInspection(), rendererErrors: trackRendererErrors(app, import.meta.env.DEV) } : undefined;
      const inspection = createGameInspection(app, {
        list: async () => { if (diagnostics && !import.meta.env.DEV) return { reads: [] }; const source = await sourceRead('list'); return { reads: [...listGameProjection().reads, ...(Array.isArray(source?.reads) ? source.reads : [])] }; },
        read: (id: string) => { const entry = gameProjectionDefinitions.get(id); if (entry?.kind === 'read') return entry.definition.read(); if (!diagnostics && app.remoteEval === undefined && localInspection?.read === undefined) throw new Error('forgeax: game read projection not found ' + id); return sourceRead('read', id); },
      }, diagnosticReads === undefined ? undefined : {
        isLive: () => !pageHidden, inspectUi: diagnosticReads.inspectUi,
        renderer: () => {
          const execution = app.execution.report(), local = 'renderer' in app ? app.renderer.inspect() : undefined;
          return { state: execution.render?.state ?? local?.state ?? (execution.engine.health === 'running' ? 'alive' : execution.engine.health), frameId: execution.render?.completedFrame ?? execution.frame.completed, ...(local === undefined ? {} : { frame: local.frame }), execution, lastError: app.lastError, rendererError: diagnosticReads.rendererErrors.read() };
        },
      });
      globalThis.__forgeaxGameInspection = inspection;
      ctx.effect(() => () => { diagnosticReads?.rendererErrors.unsubscribe(); if (globalThis.__forgeaxGameInspection === inspection) delete globalThis.__forgeaxGameInspection; gameProjectionDefinitions.clear(); }, diagnostics ? 'devkit/host-inspection' : 'devkit/host-release-inspection');
    }
    if (workspaceTarget) {
      activateWorkspace = async () => {
        if (hostTransport === undefined || workerExecution) throw new Error('Workspace requires its main-realm Host transport');
        const extent = (name, fallback) => { const value = Number(query.get(name)); return Number.isSafeInteger(value) && value > 0 ? value : fallback; };
        const { engineWorkspaceBrowserPlugin } = await import('@forgeax/engine/app');
        const fiber = await ctx.plugin(engineWorkspaceBrowserPlugin, {
          app, canvas, surface: engineWorkspaceSurface, transport: hostTransport,
          ...(workspaceMode ? { createPreviewApp: async ({ context, canvas: previewCanvas, asset, targetId }) => {
            const vfx = asset.kind === 'vfx' ? await makeVfxRuntimeHost() : undefined;
            ${rhiWindow.create}
            const created = await createApp(previewCanvas, {
              context, assetCatalog: app.pluginContext.get('runtimePacks')?.catalog ?? assetCatalog, plugins: [physicsComponentsPlugin()],
              ${previewSource.childAppOptions} ${rhiWindow.options}
              ...(asset.kind === 'scene' ? { viewportHitWarmup: true } : {}), ${vpDebug.previewOption} ...(vfx ? { features: [vfx.feature] } : {}),
              ...(import.meta.env.DEV ? { assetRuntimeBinding: runtimeScopeBinding } : {}), pointerLockAllowed: () => false,
            }, bundler);
            if (!created.ok) throw created.error;
            ${rhiWindow.arm}
            if (vfx) previewVfxHosts.set(created.value, vfx);
            return created.value;
          } } : {}),
          ...(workspaceGame ? { input: ctx.engineWorkspaceInput, gameReads: function* () { if (pageHidden || appState.current !== app) return; for (const entry of gameProjectionDefinitions.values()) if (entry.kind === 'read' && entry.definition.workspace) yield entry.definition; } } : {}),
          project: { id: ${JSON.stringify(facts.id)}, root: ${JSON.stringify(facts.root)}, name: ${JSON.stringify(facts.name)}, assetRoots: ${JSON.stringify(facts.assetRoots)} },
          target: { sessionId: query.get('forgeaxWorkspaceSession'), targetId: query.get('forgeaxWorkspaceTarget'), worldId: app.world.identity, headed: query.get('forgeaxWorkspaceHeaded') !== '0', width: extent('forgeaxWorkspaceWidth', 1280), height: extent('forgeaxWorkspaceHeight', 720), url: (() => { const value = new URL(location.href); value.searchParams.delete(${JSON.stringify(LIVE_BRIDGE_OWNER_PARAM)}); return value.href; })() },
          openResourcePreview: async ({ app: previewApp, asset, canvas: previewCanvas }) => {
            const owner = await prepareResourcePreview(previewApp, { kind: asset.kind, guid: asset.guid }, previewCanvas);
            return { close: owner.close, refreshContent: owner.refreshContent, assetBinding: owner.assetBinding, ...(owner.material === undefined ? {} : { material: owner.material }), ...(owner.texture === undefined ? {} : { texture: owner.texture }), ...(owner.display === undefined ? {} : { display: owner.display }) };
          },
          ${previewSource.sceneOption}
        });
        await fiber.await();
      };
    }
    if (bootstrapRoot === 'project-bootstrap' && recipeValue === null && (!workspaceTarget || workspaceGame)) {
      const startup = globalThis.__forgeaxStartup;
      startup?.bindSession?.(app.execution.report().world.identity);
      removeStartupErrorListener = app.onError((error) => {
        if (error.code === 'app-pointer-lock-failed' || rendererErrorSource(error)?.code === 'render-feature-capability-missing') { console.warn(error); return; }
        startup?.fail?.(error, app.execution.report());
      });
      removeStartupInputBinding = startup?.bindInput?.((enabled) => {
        app.input?.setInputAllowed?.(enabled); if (!enabled) app.input?.clear?.();
      });
    }
    if (workspaceMode) await activateWorkspace?.();
    if ((import.meta.env.DEV || cpuProfileRequested || ${JSON.stringify(target === 'tauri')}) && !workerExecution) exposeGameInspection(app as App, await loadUiInspection(), () => !pageHidden);
    let gameHostFiber, engineRootFiber;
    ctx.effect(() => async () => { resizeObserver.disconnect(); gameProjectionDefinitions.clear(); await engineRootFiber?.dispose(); await gameHostFiber?.dispose(); removeStartupErrorListener?.(); removeStartupErrorListener = undefined; removeStartupInputBinding?.(); removeStartupInputBinding = undefined; }, 'devkit/generated-app');
    if (bootstrapRoot !== 'resource-bootstrap' && !workerExecution && !workspaceMode) {
      activateGameHost = async () => {
        const assets = app.assets;
        await prepareAssetRegistry(assets);
        if (assets === undefined) throw new Error('forgeax: generated App did not provide assets');
        const uiRoot = document.querySelector('#game-ui');
        gameHostFiber = await ctx.root.plugin(gameHostPlugin({
          app, assets, canvas, renderer: app.renderer, ...(hostAudio === undefined ? {} : { audio: hostAudio.engine }), ${storage.gameHost}
          drawingBufferSize: () => ({ width: canvas.width, height: canvas.height }),
          ...(gameChannel === undefined ? {} : { port: gameChannel.port2, presentationPort: gameChannel.port1 }),
          uiRoot: uiRoot instanceof HTMLElement ? uiRoot : document.body, controlMode,
          setPointerLockAllowed: (allowed) => app.input?.setPointerLockAllowed?.(allowed), startupTimeoutMs: ${startupTimeout}, gameProjection,
        }));
        if (engineRoot !== null) { const mounted = await activateExecutionRoot(ctx, { guid: engineRoot, }, { timeoutMs: ${startupTimeout} }); engineRootFiber = mounted.fiber; }
      };
    }
  },
};
let removeWorkspaceAssemblySubscription;
const hostLifecyclePlugin = {
  name: 'forgeax:generated-host-lifecycle',
  apply(ctx) {
    ctx.effect(() => async () => {
      removeWorkspaceAssemblySubscription?.();
      await hostTransport?.close('generated frontend host disposed');
      if (${JSON.stringify(target === 'tauri')} && globalThis.__forgeaxTauriDispose === disposeFrontendHost) delete globalThis.__forgeaxTauriDispose;
      ${binding?.frontendModule?.prepare ? 'await preparedFrontend.value.dispose();' : ''}
    }, 'devkit/generated-host-lifecycle');
  },
};
const hostTransport = import.meta.env.DEV ? await frontendPlatform.connectHost((() => {
  const hostUrl = new URL((location.protocol === 'https:' ? 'wss:' : 'ws:') + '//' + location.host + '/__forgeax/host');
  if (workspaceTarget) for (const k of ['forgeaxWorkspaceSession', 'forgeaxWorkspaceTarget', 'forgeaxWorkspaceToken']) { const v = query.get(k); if (v !== null) hostUrl.searchParams.set(k, v); }
  return hostUrl.href;
})()) : undefined;
const frontendHost = await createFrontendHost({
  context: hostContext, startupTimeoutMs: ${startupTimeout},
  startupPlugins: [...(preparedPlatform ? [] : [createFrontendPlatformPlugin(frontendPlatform)]), hostLifecyclePlugin, ...(workspaceGame ? [{ name: 'forgeax:workspace-input-bootstrap', async apply(ctx) { const { engineWorkspaceInputPlugin } = await import('@forgeax/engine/app'); const fiber = ctx.plugin(engineWorkspaceInputPlugin, { canvas }); await fiber.await(); } }] : []), ...(workspaceMode ? [] : [appBootstrapPlugin])],
  assembly: initialAssembly,
  activateRoot: async (ctx, descriptor, signal, startupTimeoutMs) => {
    ${
      boundRoot
        ? `if (canonicalHostJson(descriptor) === canonicalHostJson(${JSON.stringify(boundRoot)})) {
      const module = await import(${JSON.stringify(binding?.frontendModule?.specifier)});
      const plugin = module[${JSON.stringify(binding?.frontendModule?.export ?? 'default')}];
      ${binding?.frontendModule?.prepare ? `if (plugin === preparedFrontendModule[${JSON.stringify(binding.frontendModule.prepare)}]) return { fiber: preparedFrontend.value, dispose: () => preparedFrontend.value.dispose() };` : ''}
      if (!ctx.registry.resolve(plugin)) throw new Error('external frontend module is missing its selected native plugin export');
      const started = await startNativePlugin(ctx, plugin, descriptor.config, { signal, timeoutMs: startupTimeoutMs });
      if (!started.ok) throw started.error;
      return { fiber: started.value, dispose: () => started.value.dispose() };
    }`
        : ''
    }
    if (hostRoot === null || canonicalHostJson(descriptor) !== canonicalHostJson(hostDescriptor)) throw new Error('host root/program snapshot mismatch');
    const scope = ctx.isolate('assets').isolate('pluginPrograms').isolate('runtimePacks');
    const provider = scope.plugin({ provide: ['assets', 'pluginPrograms', 'runtimePacks'], async apply(ctx) {
      const assembly = assembleAssetRuntime(new AssetRegistry({ shaderRegistry: new ShaderRegistry({ manifestUrl: undefined }) }), [], { catalogSource: assetCatalog, ownsRegistry: true }).unwrap();
      ctx.effect(() => () => assembly.dispose());
      const options = ${runtimePackOptions};
      const pluginPrograms = hostPrograms(crypto.randomUUID(), 'frontend', initialAssembly.sessionGeneration, options.programHost);
      ctx.provide('pluginPrograms', pluginPrograms);
      const runtimePacks = assembleRuntimePacks(ctx, assembly, { ...options, programHost: pluginPrograms.programHost ?? options.programHost });
      ctx.provide('runtimePacks', runtimePacks);
      const reader = new AssetRegistry({ catalog: runtimePacks.catalog, fetcher: runtimePacks.fetcher, scopeId: runtimeScopeBinding.scopeId });
      ctx.provide('assets', reader); ctx.effect(() => () => reader.dispose());
    } });
    await provider.await();
    return activateExecutionRoot(scope, { guid: hostRoot }, { signal, timeoutMs: startupTimeoutMs });
  },
  ...(hostTransport === undefined ? {} : { transport: hostTransport }), autoActivate: false,
});
disposeFrontendHost = () => frontendHost.dispose();
if (${JSON.stringify(target === 'tauri')}) globalThis.__forgeaxTauriDispose = disposeFrontendHost;
if (workspaceMode) {
  await frontendHost.activate();
  const appFiber = hostContext.plugin(appBootstrapPlugin);
  try { await appFiber.await(); } catch (error) {
    await appFiber.dispose(); globalThis.__forgeaxStartup?.fail?.(error);
    if (workspaceResultService !== undefined)
      await hostTransport?.request(workspaceResultService, { kind: 'failed', id: 'workspace-bootstrap-failed', sessionId: query.get('forgeaxWorkspaceSession'), targetId: workspaceTargetId, error: { code: error?.code ?? 'engine-workspace-bootstrap-failed', expected: error?.expected ?? 'the workspace renderer to initialize', hint: error?.hint ?? String(error), detail: error?.detail ?? {} } });
  }
}
const app = appState.current;
let appStarted = false;
if (app !== undefined) {
  try {
    await activateGameHost?.();
    if (!workspaceMode && bootstrapRoot !== 'resource-bootstrap') { app.start().unwrap(); appStarted = true; await frontendHost.activate(); }
    const pluginProjectionBridge = globalThis.__forgeaxPluginProjection;
    if (pluginProjectionBridge !== undefined) pluginProjectionBridge.current = { inspect() { const live = frontendHost.assembly.inspection; return { desired: initialAssembly.root ? [initialAssembly.root] : [], live, entries: live, liveState: 'attached' }; } };
  } catch (error) { if (appStarted) app.stop(); await frontendHost.dispose().catch(() => {}); throw error; }
  if (workspaceMode && hostTransport !== undefined) {
    let queue = Promise.resolve();
    const applyWorkspaceAssembly = (assembly) => (queue = queue.then(async () => { if (assembly.revision !== frontendHost.assembly.current.revision) await frontendHost.update(assembly); }).catch((error) => hostTransport.close(error)));
    removeWorkspaceAssemblySubscription = hostTransport.subscribe(HOST_ASSEMBLY_CHANGED_TOPIC, applyWorkspaceAssembly);
    await applyWorkspaceAssembly(await hostTransport.request(HOST_ASSEMBLY_SERVICE, undefined));
  }
  if (query.has('forgeax-tool-replay')) {
    globalThis.__forgeaxToolReplayHost = { ready: true, async run(capture) { const { replayToolPreviewCapture } = await import('@forgeax/engine/app'); const r = await replayToolPreviewCapture(capture); return r.ok ? { ok: true, result: r.value } : { ok: false, error: r.error }; } };
  } else if (recipeValue !== null) {
    const { createToolPreviewRecipe, createToolPreviewHost } = await import('@forgeax/engine/app');
    const previewRecipe = createToolPreviewRecipe(JSON.parse(recipeValue)), previewVfx = await vfxRuntimeHost;
    const host = await createToolPreviewHost({
      ...(runIdValue === null ? {} : { runId: runIdValue }), recipe: previewRecipe, snapshot: JSON.parse(snapshotValue ?? 'null'), ...(resource === undefined ? {} : { resource }), canvas, bundler, prepare: prepareProject,
      app: { plugins: [${plugins.join(', ')}], ...(import.meta.env.DEV ? { assetRuntimeBinding: runtimeScopeBinding } : {}), ...(previewVfx === undefined ? {} : { features: [previewVfx.feature] }) },
      async collectResourceFacts(app, current) {
        if (current === undefined) return current;
        if (resource?.kind === 'mesh') { const { aabb, submeshes, materialSlots } = current.asset ?? {}; return !Array.isArray(aabb) || aabb.length !== 6 || !Array.isArray(submeshes) || !Array.isArray(materialSlots) ? current : { ...current, observation: { ...current.ownerFacts, aabb, submeshCount: submeshes.length, materialSlotCount: materialSlots.length } }; }
        if (resource?.kind === 'texture' || resource?.kind === 'texture-generator' || resource?.kind === 'gpu-texture') {
          const empty = { rendererTextureResident: false, textureHandleCount: 0 }, completion = latestFrameSubmission?.completed;
          let obs = latestTextureObservation ?? empty;
          if (completion === undefined) obs = empty; else { try { if ((await completion)?.ok !== true) obs = empty; } catch { obs = empty; } }
          return { ...current, observation: { ...current.ownerFacts, ...obs } };
        }
        if (resource?.kind === 'material') return { ...current, observation: current.ownerFacts };
        if (resource?.kind !== 'vfx' || previewVfx === undefined) return current;
        const player = previewVfx.inspect(app.world)?.players.find((c) => c.assetGuid.toLowerCase() === resource.guid.toLowerCase()), obs = previewVfx.feature.inspect(), bounds = previewVfxBounds(current.asset);
        if (player === undefined || obs.frameNumber < 0 || bounds === undefined) return current;
        return { ...current, observation: { subjectDigest: current.asset.programFingerprint, programFingerprint: player.programFingerprint, emitterDigest: JSON.stringify(player.emitters.map(({ id, module, capacity }) => ({ id, module, capacity }))), sampleDigest: JSON.stringify(player.emitters.map(({ id, schedule }) => ({ id, schedule }))), boundsDigest: JSON.stringify(player.emitters.map(({ id, bounds: b }) => ({ id, bounds: b }))), computeDigest: player.programFingerprint, indirectDigest: JSON.stringify(player.emitters.map(({ id, renderers }) => ({ id, renderers: renderers.map(({ kind, enabled }) => ({ kind, enabled })) }))), authoredBounds: bounds.aabb, seed: player.seed, delta: player.delta, timelineFrames: previewRecipe.frames, dispatches: obs.dispatches, indirectDraws: obs.indirectDraws, subjectOutputs: obs.subjectOutputs } };
      },
      onDispose: async () => { const owner = preparedResourceOwner; preparedResourceOwner = undefined; await owner?.close?.(); },
      executeAction: (action) => !globalThis.dispatchEvent(new CustomEvent('forgeax-tool-action', { detail: action, cancelable: true })),
    });
    if (!host.ok) { globalThis.__forgeaxStartup?.fail?.(host.error); globalThis.__forgeaxToolHost = { ready: true, capture: async () => ({ ok: false, error: host.error }), run: async () => ({ ok: false, error: host.error }), dispose: async () => undefined }; }
    else { const unwrapTool = (r) => (r.ok ? { ok: true, result: r.value } : { ok: false, error: r.error }); globalThis.__forgeaxToolHost = { ready: true, capture: async () => unwrapTool(await host.value.capture()), run: async () => unwrapTool(await host.value.run()), dispose: () => host.value.dispose() }; window.addEventListener('pagehide', () => void host.value.dispose(), { once: true }); }
  } else if (!workspaceMode) {
    if (bootstrapRoot === 'project-bootstrap' && recipeValue === null) { (globalThis as typeof globalThis & { __forgeaxStartup?: { readonly prepare?: () => void } }).__forgeaxStartup?.prepare?.(); finishStartupFrame = beginLoadWork('first-frame'); }
    if (workspaceGame) await activateWorkspace?.();
    if (!appStarted) app.start().unwrap();
    if (query.has('forgeaxCapture')) document.documentElement.dataset.forgeaxCaptureReady = 'true';
  }
}
`;
}

async function readBuildHtmlHead(
  facts: ProjectFacts,
  target: BuildOptions['target'],
  htmlHead: BuildOptions['htmlHead'],
): Promise<string> {
  if (htmlHead === undefined) return '';
  if (target === 'wechat' || target === 'native')
    throw {
      code: 'build-html-unsupported',
      expected: 'an HTML presentation target',
      hint: 'Use browser or tauri for an HTML head fragment.',
      detail: { target: target },
    };
  return readFile(resolve(facts.root, htmlHead), 'utf8');
}

function htmlSource(
  title: string,
  startupScreen = true,
  labels: LoadProgressLabels = DEFAULT_LOAD_PROGRESS_LABELS,
  versions?: HostVersions,
  head = '',
  projectId = title,
  revision?: string,
  startupUi?: StartupUiOptions,
  entry = './main.ts',
): string {
  const identity =
    versions === undefined
      ? undefined
      : createStartupCacheIdentity({
          ...versions,
          project: projectId,
          ...(revision === undefined ? {} : { revision }),
        });
  return hostStartupDocument(title, labels, versions, startupUi)
    .replace('  </head>', `${head}\n  </head>`)
    .replace(
      '  </body>',
      `    <script>${hostStartupScript(startupScreen, 'undefined', labels, identity, startupUi)}</script>
    <script>
      (() => {
        // This inert marker keeps generated pages inspectable by older hosts
        // that only parse the fatal diagnostic hook.
        const startupFailureText = 'ForgeAX game failed to start.\\n' + 'Unable to start the game.';
        void startupFailureText;
      })();
    </script>
    <script type="module">
      ${startupEntrySource(identity, entry)}
    </script>
  </body>`,
    );
}

async function prepareProjectBuildOutput(
  facts: ProjectFacts,
  options: BuildOptions,
  base: string,
  outDir: string,
): Promise<CommandResult<unknown>> {
  if (options.target === 'wechat') await writeWechatProject(facts, options, outDir);
  if (options.target === 'tauri') await writeTauriProject(facts, outDir);
  const target = options.target ?? 'browser';
  if (target === 'browser' || target === 'native') {
    const manifest = await collectDistManifest(
      facts,
      base,
      outDir,
      target,
      'compiled',
      options.materialProfile,
    );
    const prepared = await prepareDist(outDir, manifest, {
      distribution: 'build',
      ...(target === 'native' ? { compressDocuments: false, compressEntries: false } : {}),
    });
    return { ok: true, value: prepared.manifest };
  }
  const manifest = await writeDistManifest(facts, base, outDir, target, options.materialProfile);
  if (target === 'wechat') await verifyWechatPackageBudget(outDir);
  return { ok: true, value: manifest };
}

/** Await one build command; producer plugins retain their own lifecycle owners. */
export async function buildProject(
  options: BuildOptions = {},
  initialSources?: PluginSourceInventory,
  programDelivery?: 'native',
): Promise<CommandResult<unknown>> {
  const previous = process.cwd();
  try {
    const facts = await readProjectFacts(options.root);
    if (!facts.ok) return facts;
    if (options.target === 'native' && options.base !== undefined && options.base !== './')
      throw new Error('The native target uses the relative base "./".');
    const base =
      options.base ?? (options.target === 'tauri' || options.target === 'native' ? './' : '/');
    const outDir = resolve(facts.value.root, options.outDir ?? 'dist');
    process.chdir(facts.value.root);
    // Cooking is command work, not readiness of a persistent Host service.
    // Await the actual operation and its producer cleanup before returning.
    await viteBuild(
      await createViteConfig(facts.value, 'build', base, {
        outDir,
        ...(programDelivery === undefined ? {} : { programDelivery }),
        ...(initialSources === undefined ? {} : { initialSources }),
        ...(options.platform === undefined ? {} : { platform: options.platform }),
        ...(options.arch === undefined ? {} : { arch: options.arch }),
        ...(options.target === undefined ? {} : { target: options.target }),
        ...(options.animation === undefined ? {} : { animation: options.animation }),
        ...(options.sourcemap === undefined ? {} : { sourcemap: options.sourcemap }),
        ...(options.htmlHead === undefined ? {} : { htmlHead: options.htmlHead }),
        ...(options.materialProfile === undefined
          ? {}
          : { materialProfile: options.materialProfile }),
        ...(options.viewportDebugView === true ? { viewportDebugView: true } : {}),
      }),
    );
    return await prepareProjectBuildOutput(facts.value, options, base, outDir);
  } catch (cause) {
    return { ok: false, error: commandError(cause, 'game-build-failed') };
  } finally {
    process.chdir(previous);
  }
}

async function startHostedService(
  root: string | undefined,
  mode: 'dev' | 'preview',
  start: (ctx: HostStartup['context']) => Promise<CommandResult<unknown>>,
): Promise<CommandResult<unknown>> {
  const name = mode === 'dev' ? 'forgeax:devkit-dev-server' : 'forgeax:devkit-preview-server';
  const code = mode === 'dev' ? 'dev-server-failed' : 'preview-server-failed';
  let result: CommandResult<unknown> | undefined;
  let host: HostStartup | undefined;
  try {
    const startupPolicy = await readProjectStartupTimeoutMs(root);
    if (!startupPolicy.ok) return startupPolicy;
    host = await createHostStartup({
      startupTimeoutMs:
        startupPolicy.value === undefined ? DEV_PREPARATION_TIMEOUT_MS : startupPolicy.value,
      startupPlugins: [
        {
          name,
          async apply(ctx) {
            result = await start(ctx);
          },
        },
      ],
    });
    if (result?.ok) activeDevKitHosts.add(host);
    else await host.dispose();
    return (
      result ??
      failCommand(
        code,
        mode === 'dev'
          ? 'the DevKit development plugin to publish a result'
          : 'the DevKit preview plugin to publish a result',
        'Inspect the DevKit host startup diagnostics.',
        {},
      )
    );
  } catch (cause) {
    await host?.dispose();
    return { ok: false, error: commandError(cause, code) };
  }
}

export function servingPackPlugin(server: ViteDevServer | undefined): PluginPack | undefined {
  return server?.config?.plugins?.find((plugin) => plugin.name === 'forgeax:pack') as
    | PluginPack
    | undefined;
}

export function firstPackCatalogUrl(serverUrl: string, scopeId: string): URL {
  return new URL(createStandaloneRuntimeAssetBinding(scopeId).catalogUrl, serverUrl);
}

/** HTTP fallback for callers that admit only a URL or need its producer diagnostics. */
export async function probePackCatalog(
  catalogUrl: URL,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<Readonly<Record<string, unknown>> | undefined> {
  signal?.throwIfAborted();
  const deadline = Date.now() + timeoutMs;
  const detail: Record<string, unknown> = { catalogUrl: catalogUrl.href, timeoutMs };
  for (let remaining = deadline - Date.now(); remaining > 0; remaining = deadline - Date.now()) {
    signal?.throwIfAborted();
    const attempt = new AbortController();
    const timer = setTimeout(() => attempt.abort(), Math.min(5_000, Math.max(1, remaining)));
    let status: number | undefined;
    try {
      const response = await fetch(catalogUrl, {
        signal: signal ? AbortSignal.any([signal, attempt.signal]) : attempt.signal,
      });
      signal?.throwIfAborted();
      status = response.status;
      detail.lastStatus = status;
      if (response.ok) {
        await response.body?.cancel().catch(() => {});
        signal?.throwIfAborted();
        return;
      }
      const body = await response.text();
      signal?.throwIfAborted();
      if (body.length > 0) detail.lastResponseBody = body.slice(0, 8_192);
    } catch (cause) {
      signal?.throwIfAborted();
      detail.lastFailure = cause instanceof Error ? cause.message : String(cause);
    } finally {
      clearTimeout(timer);
    }
    if (status !== undefined && status !== 503) break;
    await delay(Math.min(100, Math.max(1, remaining)), undefined, { signal }).catch((cause) => {
      signal?.throwIfAborted();
      throw cause;
    });
  }
  return detail;
}

/** The standalone Host plugin owns Vite until shutdown. The Vite bridge owns its backend. */
export async function startDevProjectWithHost(
  options: ProjectCommandOptions & {
    /**
     * A stable serving root and Vite dependency cache for an owner that runs one
     * server at a time (the live dev owner's sequential project children). The
     * unchanged dependency hash keeps optimized module URLs, and so a retained
     * browser's HTTP cache, valid across replacements.
     */
    readonly reuse?: { readonly generatedRoot: string; readonly viteCacheDir: string };
  } = {},
  observeInputs?: (paths: readonly string[]) => void,
): Promise<CommandResult<unknown>> {
  return startHostedService(options.root, 'dev', async (ctx) => {
    const facts = await readProjectFacts(options.root);
    if (!facts.ok) return facts;
    const previous = process.cwd();
    let changedDirectory = false;
    let server: Awaited<ReturnType<typeof createViteServer>> | undefined;
    let closed = false;
    const closeServer = async (): Promise<void> => {
      if (closed) return;
      closed = true;
      try {
        await server?.close();
      } finally {
        if (changedDirectory) process.chdir(previous);
      }
    };
    try {
      const port = resolveProjectPort(options.port);
      const vitePort = {
        ...port,
        host: '127.0.0.1' as const,
        port: await materializeViteDevPort(port.port),
      };
      process.chdir(facts.value.root);
      changedDirectory = true;
      const config = await traceDevStartup('live-vite-config', () =>
        createViteConfig(facts.value, 'serve', '/', {
          server: vitePort,
          ...(options.reuse === undefined ? {} : { generatedRoot: options.reuse.generatedRoot }),
          ...(options.viewportDebugView === true ? { viewportDebugView: true } : {}),
        }),
      );
      server = await traceDevStartup('live-vite-create', () =>
        adoptProjectConfig(config, () =>
          createViteServer(
            options.reuse ? { ...config, cacheDir: options.reuse.viteCacheDir } : config,
          ),
        ),
      );
      // Vite invokes configureServer before listen but does not wait
      // for async producer work started by that hook. The Pack plugin
      // owns the accepted Catalog/DDC generation; fence the dev host
      // on that owner before exposing a URL to the live browser. This
      // prevents a slow software adapter from observing the raw scan
      // (Catalog row present, Pack body absent) during cold startup.
      await traceDevStartup('live-pack-ready', async () => {
        await servingPackPlugin(server)?.ready?.();
      });
      ctx.effect(() => closeServer, 'devkit/dev-server');
      const listeningServer = server;
      await traceDevStartup('live-vite-listen', () => listeningServer.listen(vitePort.port));
      if (observeInputs) {
        const session = preparedProjectSession(server.config);
        if (session) observeInputs(session.inputPaths());
      }
      if (options.json !== true) server.printUrls();
      return completeCommand({
        root: facts.value.root,
        urls: server.resolvedUrls,
        mode: 'dev',
        serves: 'source',
        capabilities: {
          'rhi.capture': {
            available: false,
            realm: 'host',
            reason: 'standalone-dev-server-has-no-live-app-cli-attachment',
          },
        },
      });
    } catch (cause) {
      await closeServer().catch(() => {});
      return { ok: false, error: commandError(cause, 'dev-server-failed') };
    }
  });
}

/**
 * The static HTTP server of a verified browser distribution, with the isolation headers
 * a release page needs; `project preview` and `project play --release` share it.
 * `none` sends no isolation headers, like a plain static host.
 */
export async function serveBrowserDist(
  root: string,
  distRoot: string,
  manifest: DistManifest,
  port: { readonly port: number; readonly strictPort: boolean },
  /** `private` binds loopback only and stays silent, for a server play owns. */
  scope: 'preview' | 'private' = 'preview',
  headers: 'isolated' | 'none' = 'isolated',
): Promise<PreviewServer> {
  return await vitePreview({
    root,
    configFile: false,
    ...(scope === 'private' ? { logLevel: 'silent' as const } : {}),
    base: manifest.base,
    plugins: [startupCacheHttp(), await preparePreviewHttpArtifacts(distRoot, manifest)],
    preview: {
      open: false,
      ...(scope === 'private' ? { host: '127.0.0.1' } : {}),
      ...port,
      ...(headers === 'none'
        ? {}
        : {
            headers: {
              'Cross-Origin-Opener-Policy': 'same-origin',
              'Cross-Origin-Embedder-Policy': 'require-corp',
              'Cross-Origin-Resource-Policy': 'cross-origin',
            },
          }),
    },
    build: { outDir: distRoot },
  });
}

/** Start static dist preview under one DevKit plugin and verify its manifest first. */
export async function startPreviewProjectWithHost(
  options: PreviewOptions = {},
): Promise<CommandResult<unknown>> {
  return startHostedService(options.root, 'preview', async (ctx) => {
    const root = resolve(options.root ?? process.cwd());
    const distRoot = resolve(root, options.dist ?? 'dist');
    const verified = await verifyDist(distRoot);
    if (!verified.ok) return verified;
    if (verified.value.target !== undefined && verified.value.target !== 'browser')
      return failCommand(
        'preview-target-unavailable',
        'a browser distribution for the HTTP preview server',
        verified.value.target === 'wechat'
          ? 'Open the built WeChat project in WeChat Developer Tools.'
          : 'Run the Tauri project in the output directory.',
        { target: verified.value.target },
      );
    try {
      const server = await serveBrowserDist(
        root,
        distRoot,
        verified.value,
        resolveProjectPort(options.port),
      );
      ctx.effect(() => () => server.close(), 'devkit/preview-server');
      if (options.json !== true) server.printUrls();
      return completeCommand({
        root,
        urls: server.resolvedUrls,
        mode: 'preview',
        serves: distRoot,
        capabilities: {
          'rhi.capture': {
            available: false,
            realm: 'host',
            reason: 'static-dist-host-does-not-install-dev-capture',
          },
        },
      });
    } catch (cause) {
      return { ok: false, error: commandError(cause, 'preview-server-failed') };
    }
  });
}

/** Stage timing for Play, build progress or opted-in workspace diagnostics; silent otherwise. */
function createViteConfigTiming(
  facts: ProjectFacts,
  command: 'serve' | 'build',
  host: DevKitHostBinding | undefined,
): (stage: string) => void {
  const startedAt = performance.now();
  let previousAt = startedAt;
  return (stage: string): void => {
    const game = host?.workspace?.execution === 'game';
    const build = command === 'build' && process.env.FORGEAX_BUILD_PROGRESS === '1';
    if (!game && !build && process.env.FORGEAX_WORKSPACE_TIMING !== '1') return;
    const now = performance.now();
    console.error(
      build ? '[forgeax.build]' : game ? '[forgeax.play]' : '[forgeax.vite-config.timing]',
      JSON.stringify({
        root: facts.root,
        targetId: host?.workspace?.targetId,
        execution: game ? 'game' : 'preview',
        stage,
        totalMs: Math.round(now - startedAt),
        stageMs: Math.round(now - previousAt),
      }),
    );
    previousAt = now;
  };
}

function addWorkspaceTimingPlugins(
  plugins: Plugin[],
  host: DevKitHostBinding | undefined,
  timing: (stage: string) => void,
): void {
  if (
    host?.workspace?.execution !== 'game' &&
    (process.env.FORGEAX_WORKSPACE_TIMING !== '1' || !host?.workspace)
  )
    return;
  plugins.unshift({
    name: 'forgeax:workspace-vite-timing-start',
    configResolved() {
      timing('vite-config-resolved');
    },
    configureServer() {
      timing('vite-configure-server-start');
    },
  });
  plugins.push({
    name: 'forgeax:workspace-vite-timing-end',
    configureServer() {
      timing('vite-configure-server-end');
    },
  });
}

// The CI browser profile keeps the normal producer and catalog contracts,
// but may defer materialization until the first real GUID request. This
// shortens cold smoke startup without changing build mode or local defaults.
// Plugin roots must be materialized before their program modules activate.
// Deferring the owning pack can create a cycle between program import and
// the first plugin-definition read. Asset-only projects keep the cheaper
// on-demand path used by browser CI.
function devPackReadinessOptions(facts: ProjectFacts): {
  readonly producerReadiness?: 'on-demand';
} {
  const hasPluginRoots = facts.roots.engine !== undefined || facts.roots.frontend !== undefined;
  return process.env.FORGEAX_DEV_PACK_READINESS === 'on-demand' && !hasPluginRoots
    ? { producerReadiness: 'on-demand' }
    : {};
}

function assertMaterialProfileTarget(
  materialProfile: BuildOptions['materialProfile'] | undefined,
  target: BuildOptions['target'] | undefined,
): void {
  if (materialProfile !== undefined && target === 'wechat')
    throw new Error('webgpu-storage validation builds require a desktop WebGPU target');
}

/**
 * The generated entry root: each serving host owns a fresh one unless its caller
 * names a stable one; build never overwrites a live page.
 */
async function createGeneratedRoot(
  projectRoot: string,
  serving: boolean,
  stable: string | undefined,
): Promise<string> {
  const generatedBase = resolve(projectRoot, '.forgeax', 'generated');
  await mkdir(generatedBase, { recursive: true });
  if (!serving) return generatedBase;
  if (stable === undefined) return await mkdtemp(resolve(generatedBase, 'serve-'));
  // A previous holder that crashed may have left files; the root starts empty.
  await rm(stable, { recursive: true, force: true });
  await mkdir(stable, { recursive: true });
  return stable;
}

async function captureBuildMaterialSources(
  command: string,
  roots: readonly string[],
  sourceSnapshot: PluginSourceInventory['sourceSnapshot'],
  projectRoot: string,
): Promise<MaterialSourceSnapshot | undefined> {
  if (command !== 'build') return undefined;
  return captureMaterialSourceSnapshot(roots, {
    readText: (path) => sourceSnapshot.readText(path),
    paths: (sourceRoots) =>
      sourceSnapshot.observePaths(resolve(projectRoot, '.forgeax/material-source-snapshot'), () =>
        listMaterialSourcePaths(sourceRoots),
      ),
  });
}

function createHostCookers(
  roots: readonly string[],
  materialProfile: BuildOptions['materialProfile'] | undefined,
  sourceSnapshot: MaterialSourceSnapshot | undefined,
  readText: (path: string) => Promise<string>,
) {
  return {
    builtinCookers: [
      createMaterialPackCooker(roots, {
        ...(materialProfile === undefined ? {} : { profile: materialProfile }),
        ...(sourceSnapshot === undefined ? {} : { sourceSnapshot }),
      }),
      createTextureGeneratorPackCooker(roots, {
        ...(sourceSnapshot === undefined ? {} : { sourceSnapshot }),
      }),
      createParticleCodeNativeCookerFromRoots(roots),
    ],
    defaultCookers: createDefaultCloudCookers(sourceSnapshot === undefined ? undefined : readText),
  };
}

/** Observes and digests the project's material sources so the snapshot captures them. */
async function digestMaterialSources(
  sourceSnapshot: PluginSourceInventory['sourceSnapshot'],
  projectRoot: string,
  projectRoots: readonly string[],
): Promise<void> {
  const shaderPaths = await sourceSnapshot.observePaths(projectRoot, () =>
    listMaterialSourcePaths(projectRoots),
  );
  for (const path of shaderPaths) await sourceSnapshot.digest(path);
}

async function assertHostBindingAdmission(
  facts: ProjectFacts,
  command: 'serve' | 'build',
  bootstrapRoot: BootstrapRoot,
  host: DevKitHostBinding | undefined,
): Promise<void> {
  if (host === undefined) return;
  if (command !== 'serve' || bootstrapRoot !== 'project-bootstrap')
    hostBindingError('host binding requires a main-thread project development server');
  validateHostBinding(host);
  const externalRoot = (host.frontendAssembly ?? host.backend.assembly.current).root;
  // Only a binding outside any workspace composes its frontend with the project's own root.
  if (host.workspace === undefined && externalRoot && facts.roots.frontend)
    hostBindingError('compose external and project frontend roots explicitly before binding');
  await host.backend.context.get('devkitBackend')?.assertCurrent();
}

async function admitInitialSourceSnapshot(
  facts: ProjectFacts,
  initialSources: PluginSourceInventory | undefined,
  metadataCache?: ScriptablePackMetadataCache,
): Promise<PluginSourceInventory['sourceSnapshot']> {
  if (initialSources === undefined) return createScriptablePackSourceSnapshot({ metadataCache });
  await assertPluginSourceInputs(initialSources, facts.root);
  return initialSources.sourceSnapshot;
}

function previewSourceFailureOptions(
  reportFailures: boolean,
  failedSources: Set<string>,
): { readonly onSourceFailure?: (path: string, error: PackError) => void } {
  if (!reportFailures) return {};
  return {
    onSourceFailure: (path: string, error: PackError) => {
      failedSources.add(path);
      process.stderr.write(`[pack-source] ${JSON.stringify({ path, error })}\n`);
    },
  };
}

/** Canonical-kit texture-view material packs, served only to resource previews. */
function textureViewMaterialPackages(
  canonicalKit: CanonicalKitLocation | undefined,
  resourcePreview: boolean,
): string[] {
  if (canonicalKit === undefined || !resourcePreview) return [];
  const textureViewRoot = resolve(canonicalKit.root, '..', '..', 'dist', 'texture-view');
  return ['2d', '2d-array', '3d'].map((dimension) =>
    resolve(textureViewRoot, `${dimension}.pack.json`),
  );
}

function packRoots(
  sourceRoots: readonly string[],
  canonicalKit: CanonicalKitLocation | undefined,
): string[] {
  return [...sourceRoots, ...(canonicalKit === undefined ? [] : [canonicalKit.root])];
}

/** A bound non-Play host composes the project assembly into its own; otherwise the project's serves. */
function servedHostAssembly(
  host: DevKitHostBinding | undefined,
  sessionGeneration = 1,
): HostAssembly {
  const projectAssembly = createHostAssembly({ sessionGeneration });
  return host && host.workspace?.execution !== 'game'
    ? composeBoundHostAssembly(host, projectAssembly)
    : projectAssembly;
}

function engineDedupe(aliases: readonly { readonly find: string }[]): string[] {
  return aliases.length ? aliases.map((alias) => alias.find) : ['@forgeax/engine'];
}

function writePreviewBatchEntry(generated: string): Promise<void>[] {
  return [
    writeFile(
      resolve(generated, 'preview-batch.html'),
      '<!doctype html><html><body><canvas></canvas><script type="module" src="./preview-batch.ts"></script></body></html>',
    ),
    writeFile(resolve(generated, 'preview-batch.ts'), previewBatchEntrySource()),
  ];
}

async function writePipelineLibrary(
  generated: string,
  appOptions: DevKitAppOptions,
): Promise<void> {
  await Promise.all([
    appOptions.pipelineLibrary === undefined
      ? undefined
      : writeFile(
          resolve(generated, 'pipeline-library.json'),
          JSON.stringify(appOptions.pipelineLibrary),
        ),
    appOptions.backgroundPipelineLibrary === undefined
      ? undefined
      : writeFile(
          resolve(generated, 'background-pipeline-library.json'),
          JSON.stringify(appOptions.backgroundPipelineLibrary),
        ),
  ]);
}

function assertNoBuiltinImporterOverride(importers: readonly Importer[]): void {
  const builtinImporterKeys = new Set(DEFAULT_IMPORTERS.map((importer) => importer.key));
  for (const importer of importers)
    if (builtinImporterKeys.has(importer.key))
      throw new TypeError(`duplicate builtin/project importer ${importer.key}`);
}

function previewInputsPlugin(pack: ReturnType<typeof pluginPack>): Plugin {
  let previewProducer: Promise<string> | undefined;
  return {
    name: 'forgeax:preview-inputs',
    configureServer(server: ViteDevServer) {
      server.middlewares.use('/__forgeax/preview-inputs', (_request, response) => {
        previewProducer ??= previewProducerIdentity();
        void previewProducer.then(
          (producer) => {
            response.setHeader('Content-Type', 'application/json');
            response.setHeader('Cache-Control', 'no-store');
            response.end(
              JSON.stringify({
                producer,
                catalog: encodeCatalogWire(pack.catalogSnapshot()),
              }),
            );
          },
          (cause) => {
            response.statusCode = 500;
            response.end(JSON.stringify({ error: String(cause) }));
          },
        );
      });
    },
  };
}

function projectSourceWatchPlugin(projectWatchPaths: readonly string[]): Plugin {
  let injectedWatchDependencies: string[] = [];
  return {
    name: 'forgeax:project-source-watch',
    enforce: 'pre' as const,
    configResolved(config: ResolvedConfig) {
      const existing = new Set(config.configFileDependencies);
      injectedWatchDependencies = projectWatchPaths.filter((path) => !existing.has(path));
      config.configFileDependencies.push(...injectedWatchDependencies);
    },
    configureServer(server: ViteDevServer) {
      // Vite constructs its watcher from configFileDependencies before configureServer.
      // Keep project sources out of Vite's later config-restart classification so their
      // edits reach the project-session HMR owner below.
      const temporary = new Set(injectedWatchDependencies);
      const dependencies = server.config.configFileDependencies;
      for (let index = dependencies.length - 1; index >= 0; index--)
        if (temporary.has(dependencies[index] ?? '')) dependencies.splice(index, 1);
      injectedWatchDependencies = [];
    },
  };
}

function generatedHostOwnerPlugin(generated: string): Plugin {
  // Vite creates the replacement server before closing the old one during restart.
  let generatedServers = 0;
  return {
    name: 'forgeax:generated-host-owner',
    configureServer() {
      generatedServers += 1;
    },
    // Every closing dev environment runs this on both close and restart. Vite's
    // native resolver can retain closed environments; release their payloads.
    // Worker sub-builds run the hook without an environment.
    closeBundle() {
      const environment = this.environment as Environment | undefined;
      if (environment?.mode === 'dev') environment.moduleGraph.invalidateAll();
    },
    // Runs once per retiring server, after its environments are torn down.
    async closeServer() {
      generatedServers -= 1;
      if (generatedServers === 0) await rm(generated, { recursive: true, force: true });
    },
  };
}

function rhiDebugPlugins(projectRoot: string): Plugin[] {
  const engineDebug = process.env.FORGEAX_ENGINE_RHI_DEBUG === '1';
  const previewWindow = process.env.FORGEAX_PREVIEW_RHI_WINDOW === '1';
  if (!engineDebug && !previewWindow) return [];
  return [
    {
      ...vitePluginRhiDebug({
        rootDir:
          previewWindow && !engineDebug
            ? (process.env.FORGEAX_EVIDENCE_DIR ?? projectRoot)
            : projectRoot,
      }),
      ...(engineDebug
        ? {}
        : {
            config: () => ({
              define: { 'import.meta.env.FORGEAX_ENGINE_RHI_DEBUG': JSON.stringify('0') },
            }),
          }),
    } as Plugin,
  ];
}

function viteResolveOptions(
  native: boolean,
  frontendAlias: { readonly find: string; readonly replacement: string } | undefined,
  consumerAliases: readonly { readonly find: string; readonly replacement: string }[],
): NonNullable<InlineConfig['resolve']> {
  return {
    ...(native
      ? { conditions: ['forgeax-native', 'module', 'browser', 'development|production'] }
      : {}),
    alias: [...(frontendAlias === undefined ? [] : [frontendAlias]), ...consumerAliases],
    dedupe: engineDedupe(consumerAliases),
  };
}

function viteServerOptions(
  port: ProjectPortOptions | undefined,
  servedRoots: readonly string[],
  engineWorkspaceRoot: string | undefined,
  frontendAlias: { readonly find: string; readonly replacement: string } | undefined,
): NonNullable<InlineConfig['server']> {
  return {
    ...port,
    // FSEventStreamStop can block the macOS event loop during backend disposal.
    ...(process.platform === 'darwin' ? { watch: { useFsEvents: false } } : {}),
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Resource-Policy': 'cross-origin',
    },
    fs: {
      allow: [
        ...servedRoots,
        ...(engineWorkspaceRoot === undefined ? [] : [engineWorkspaceRoot]),
        ...(frontendAlias === undefined ? [] : [dirname(frontendAlias.replacement)]),
      ],
    },
  };
}

/** Releases what a failed preparation already owns, then rethrows its cause. */
async function failProjectPreparation(
  cause: unknown,
  disposePreparation: (() => Promise<void>) | undefined,
  ownsGeneratedRoot: boolean,
  generated: string,
): Promise<never> {
  const failures: unknown[] = [cause];
  try {
    await disposePreparation?.();
  } catch (error) {
    failures.push(error);
  }
  if (ownsGeneratedRoot) {
    try {
      await rm(generated, { recursive: true, force: true });
    } catch (error) {
      failures.push(error);
    }
  }
  throw failures.length === 1
    ? cause
    : new AggregateError(failures, 'Project preparation and cleanup failed');
}

const projectRebuilds = new WeakMap<ViteDevServer, { tail: Promise<void>; generation: number }>();

/** Shader build options a project's facts select; point shadows are an explicit opt-in. */
export function projectShaderOptions(
  facts: Pick<ProjectFacts, 'pointShadows' | 'shaderPublication'>,
  materialPackages: readonly string[],
  workspaceRoot?: string,
  resourcePreview = false,
): Parameters<typeof forgeaxShader>[0] {
  return {
    publication: facts.shaderPublication ?? 'source',
    publishAuthoredMaterialShaders: resourcePreview || facts.shaderPublication === 'compiled',
    materialPackages,
    ...(workspaceRoot === undefined ? {} : { workspaceRoot }),
    ...(facts.pointShadows === true ? { engineEntries: { pointShadows: true } } : {}),
  };
}

function executionBootstrapFilename(namespace?: string): string {
  return `${namespace ? 'game-' : ''}execution-bootstrap.ts`;
}

function sharedGameBinding(
  host: DevKitHostBinding | undefined,
  shared: boolean,
): DevKitHostBinding | undefined {
  if (!shared || !host) return undefined;
  return {
    backend: host.backend,
    workspace: {
      execution: 'game',
      sessionId: 'generated-game',
      targetId: 'generated-game',
      admissionToken: 'generated-game',
    },
    ...(host.frontendModule?.prepare ? { frontendModule: host.frontendModule } : {}),
  };
}

function sharedProjectPages(
  host: DevKitHostBinding | undefined,
  serving: boolean,
  preview: boolean,
) {
  return serving && preview ? host?.pages : undefined;
}

function createProjectPackProductCache(
  seedRoot: string | undefined,
  options: Parameters<typeof createScriptablePackProductCache>[0],
) {
  return createScriptablePackProductCache({
    ...options,
    ...(seedRoot === undefined ? {} : { seedRoot }),
  });
}

function servesPlugin<T extends Plugin>(serving: boolean, create: () => T): T[] {
  return serving ? [create()] : [];
}

export async function createViteConfig(
  facts: ProjectFacts,
  command: 'serve' | 'build',
  base = '/',
  options: {
    readonly initialSources?: PluginSourceInventory;
    /** Immutable carriers compile programs into the same native module graph. */
    readonly programDelivery?: 'native';
    readonly materialProfile?: BuildOptions['materialProfile'];
    readonly bootstrapRoot?: BootstrapRoot;
    readonly outDir?: string;
    readonly sourcemap?: BuildOptions['sourcemap'];
    readonly htmlHead?: BuildOptions['htmlHead'];
    readonly viewportDebugView?: boolean;
    readonly server?: ProjectPortOptions;
    readonly host?: DevKitHostBinding;
    readonly onPackProgress?: (event: PluginPackProgress) => void;
    readonly onPreparation?: (
      operation: NonNullable<EngineWorkspaceProjectPreparation['operation']>,
    ) => void;
    readonly onShaderProgress?: (event: ShaderPreparationProgress) => void;
    readonly sessionGeneration?: number;
    readonly animation?: AnimationPlaybackOptions;
    readonly platform?: BuildOptions['platform'];
    readonly arch?: BuildOptions['arch'];
    readonly target?: BuildOptions['target'];
    /**
     * A serving root reused across sessions by one owner at a time (project play
     * holds its lock). Vite's dependency-cache hash includes the root, so a fresh
     * `serve-*` root re-optimizes dependencies on every start.
     */
    readonly generatedRoot?: string;

    /** Owner-lifetime reuse keyed by each new snapshot's freshly digested closure. */
    readonly scriptablePackMetadata?: ScriptablePackMetadataCache;
  } = {},
): Promise<InlineConfig> {
  const preparation = (
    operation: NonNullable<EngineWorkspaceProjectPreparation['operation']>,
  ): void => {
    try {
      options.onPreparation?.(operation);
    } catch {
      /* Observations cannot fail host preparation. */
    }
  };
  preparation('project-config');
  assertMaterialProfileTarget(options.materialProfile, options.target);
  const htmlHead = await readBuildHtmlHead(facts, options.target, options.htmlHead);
  const animation =
    options.animation === undefined
      ? environmentAnimationPlayback()
      : animationPlayback(options.animation);
  const timing = createViteConfigTiming(facts, command, options.host);
  const bootstrapRoot = options.bootstrapRoot ?? 'project-bootstrap';
  await assertHostBindingAdmission(facts, command, bootstrapRoot, options.host);
  const workspacePreview = isWorkspacePreview(options.host);
  const canonicalKit = await resolveCanonicalKit(bootstrapRoot, workspacePreview);
  timing('canonical-kit');
  const serving = command === 'serve';
  const staticPrograms = nativeProgramDelivery(options);
  const generated = await createGeneratedRoot(facts.root, serving, options.generatedRoot);
  let disposePreparation: (() => Promise<void>) | undefined;
  try {
    const realProjectRoot = await realpath(facts.root);
    const realGeneratedRoot = await realpath(generated);
    const projectRoots = facts.assetRoots.map((root) => resolve(facts.root, root));
    const sourceRoots = projectSourceRoots(facts);
    const failedSources = new Set<string>();
    const ignorePath = (path: string) =>
      ignoreDevKitCatalogPath(path) ||
      path.endsWith('.wgsl.meta.json') ||
      path.endsWith('target-profile.json.meta.json') ||
      failedSources.has(path);
    preparation('source-inventory');
    const sourceSnapshot = await admitInitialSourceSnapshot(
      facts,
      options.initialSources,
      options.scriptablePackMetadata,
    );
    // The project server owns one captured revision. Each Play validates current
    // inputs before borrowing it; changed code requires project replacement.
    timing('project-inventory-start');
    const [scanned, workspace] = await Promise.all([
      scanProjectSources(facts, sourceRoots, {
        sourceSnapshot,
        ...previewSourceFailureOptions(serving && workspacePreview, failedSources),
      }),
      projectEngineWorkspace(facts.root),
    ]);
    timing('project-inventory-and-engine-resolver');
    if (!scanned.ok) throw scanned.error;
    const inventory = {
      declarations: new Map([...scanned.value.declarations].filter(([path]) => !ignorePath(path))),
    };
    // Resource and workspace previews inspect assets; only Play and builds activate authored roots.
    const activatesProjectRoots = bootstrapRoot !== 'resource-bootstrap' && !workspacePreview;
    const materialPackages = [
      ...(await discoverMaterialPackages(inventory)),
      ...textureViewMaterialPackages(canonicalKit, !activatesProjectRoots),
    ];
    timing('material-packages');
    const roots = packRoots(sourceRoots, canonicalKit);
    const materialSources = await captureBuildMaterialSources(
      command,
      roots,
      sourceSnapshot,
      facts.root,
    );
    const { builtinCookers, defaultCookers } = createHostCookers(
      roots,
      options.materialProfile,
      materialSources,
      (path) => sourceSnapshot.readText(path),
    );
    const outputVersions = createStandardAssetOutputProducerRegistry(
      [...scanned.value.declarations.values()].flatMap((declaration) =>
        declaration.format === 'pack.ts'
          ? projectScriptablePackSceneComponents(declaration.definition.sceneComponents)
          : [],
      ),
    ).versions();
    const ddc = devKitDdcRoots(facts.root);
    const buildCacheSeedRoot = await readSdkBuildCache(facts.root);
    const productCache = await createProjectPackProductCache(buildCacheSeedRoot, {
      root: ddc.buildCacheRoot,
      identityRoot: facts.root,
      outputVersions,
      cookers: [...builtinCookers, ...defaultCookers],
    });
    // Plugin discovery reuses the validated Pack declarations from the material scan.
    timing('plugin-assets-start');
    preparation('plugin-programs');
    const sourceInventory =
      options.initialSources ??
      (await discoverPluginAssets(facts, scanned.value, sourceSnapshot, productCache));
    await digestMaterialSources(sourceSnapshot, facts.root, projectRoots);
    timing('plugin-assets');
    const projectTools = await readProjectToolContracts(facts.root, sourceInventory);
    timing('tool-projection');
    const assembly = servedHostAssembly(options.host, options.sessionGeneration);
    const sharedPages = sharedProjectPages(options.host, serving, workspacePreview);
    const gameAssembly = createHostAssembly({ sessionGeneration: assembly.sessionGeneration });
    const gameBinding = sharedGameBinding(options.host, sharedPages !== undefined);
    const consumerAliases = await resolveConsumerEngineAliases(facts.root, options.host, workspace);
    timing('consumer-aliases');
    const frontendAlias = await hostFrontendModuleAlias(options.host);
    timing('frontend-alias');
    preparation('project-cookers');
    const cookerSession = await loadProjectCookers(
      facts,
      builtinCookers,
      {
        resolve: { alias: consumerAliases, dedupe: engineDedupe(consumerAliases) },
        plugins: workspace.plugins(),
        tools: projectTools,
      },
      {
        inventory: sourceInventory,
        buildCacheRoot: ddc.buildCacheRoot,
        defaultCookers,
      },
    );
    timing('project-cookers');
    disposePreparation = () => cookerSession.dispose();
    const importerSession = createSessionImporters();
    let disposal: Promise<void> | undefined;
    const disposeSession = () =>
      (disposal ??= Promise.resolve()
        .then(() => cookerSession.dispose())
        .finally(() => importerSession.dispose()));
    disposePreparation = disposeSession;
    const ssrIdentity = projectSsrIdentity(facts, sourceInventory, {
      command,
      base,
      bootstrapRoot,
      sessionGeneration: assembly.sessionGeneration,
      animation,
      appOptions: cookerSession.appOptions,
    });
    const { packs: authoredPacks } = await prepareAuthoredRuntimePacks(
      realProjectRoot,
      inventory.declarations,
      sourceSnapshot,
      options.target,
    );
    const runtimeImports = authoredRuntimePackImports(authoredPacks);
    const writeHostEntries = async () => {
      const { appOptions } = cookerSession;
      const versions = await hostVersions(facts);
      const labels = resolveLoadProgressLabels(appOptions.loadingLabels);
      const rhiCapture = process.env.FORGEAX_ENGINE_RHI_DEBUG === '1';
      const sourceIdentity = sha256(
        JSON.stringify(
          [...sourceInventory.sourceSnapshot.inputs]
            .map(([path, digest]) => [relative(facts.root, path).replaceAll('\\', '/'), digest])
            .sort(),
        ),
      );
      const writePage = (page: {
        readonly assembly: HostAssembly;
        readonly binding?: DevKitHostBinding | undefined;
        readonly namespace?: 'game';
      }) => {
        const game = page.namespace === 'game';
        const main = game ? 'game-main.ts' : 'main.ts';
        return [
          writeFile(
            resolve(generated, game ? 'game.html' : 'index.html'),
            htmlSource(
              facts.name,
              game || bootstrapRoot === 'project-bootstrap',
              labels,
              versions,
              htmlHead,
              facts.id,
              game ? undefined : sourceIdentity,
              appOptions.startupUi,
              `./${main}`,
            ),
          ),
          writeFile(
            resolve(generated, main),
            hostSource(
              facts,
              bootstrapRoot,
              game ? undefined : canonicalKit?.guid,
              page.binding,
              rhiCapture,
              serving,
              page.assembly,
              ssrIdentity,
              !game && serving && process.env.FORGEAX_PREVIEW_RHI_WINDOW === '1',
              animation,
              options.target,
              appOptions,
              options.materialProfile,
              staticPrograms,
              page.namespace,
              options.viewportDebugView === true,
            ),
          ),
          writeFile(
            resolve(generated, executionBootstrapFilename(page.namespace)),
            executionBootstrapSource(
              bootstrapRoot,
              page.assembly.sessionGeneration,
              ssrIdentity,
              facts.id,
              options.target,
              appOptions,
              staticPrograms,
              page.namespace,
            ),
          ),
        ];
      };
      const publishedBrowser =
        !serving && (options.target === undefined || options.target === 'browser');
      const runtimePacks = await runtimePacksModuleSource(
        facts,
        sourceInventory,
        staticPrograms ? 'native' : publishedBrowser ? 'published-browser' : 'browser',
        authoredPacks,
        realGeneratedRoot,
      );
      await Promise.all([
        ...(serving ? writePreviewBatchEntry(generated) : []),
        writePipelineLibrary(generated, appOptions),
        ...writePage({ assembly, binding: options.host }),
        ...(gameBinding
          ? writePage({ assembly: gameAssembly, binding: gameBinding, namespace: 'game' })
          : []),
        writeFile(resolve(generated, 'runtime-packs.ts'), runtimePacks),
        writeFile(resolve(generated, 'game-vfx.ts'), gameVfxSource),
        writeFile(
          resolve(generated, 'game-render-features.ts'),
          gameRenderFeaturesSource(facts.root, generated, appOptions.renderFeatures),
        ),
      ]);
    };
    preparation('host-files');
    await writeHostEntries();
    timing('generated-files');
    const platformBuild = await preparePlatformBuild(
      facts,
      generated,
      sourceInventory,
      cookerSession.appOptions,
      { ...options, authoredPacks },
    );
    const projectInputPaths = new Set(
      ['forge.json', 'package.json', 'pnpm-lock.yaml', 'bun.lock', 'package-lock.json'].map(
        (file) => resolve(realProjectRoot, file),
      ),
    );
    // Generated files already sit under Vite's root; re-adding them after its initial scan
    // makes Chokidar report setup as edits and can restart the live host during Catalog loads.
    const projectWatchPaths = [
      ...new Set([...roots, ...sourceInventory.sourceInputs.keys(), ...projectInputPaths]),
    ].filter((path) => existsSync(path) && !isFilesystemPathWithin(generated, path));
    const engineWorkspaceRoot = findEngineWorkspaceRoot();
    const runtimeBinding = createStandaloneRuntimeAssetBinding(facts.id);
    let sessionClosed = false;
    let programDefinitions: Set<string> | undefined;
    function getProgramDefinitions() {
      programDefinitions ??= new Set([
        ...[...sourceInventory.assets.values()].flatMap((record) => [
          record.sourcePath,
          record.module,
        ]),
        ...cookerSession.watchFiles,
        ...projectTools.flatMap((tool) => [
          tool.moduleName,
          ...(tool.executor ? [tool.executor] : []),
        ]),
      ]);
      return programDefinitions;
    }
    assertNoBuiltinImporterOverride(cookerSession.importers);
    let initialSourceSnapshot: typeof sourceSnapshot | undefined = sourceSnapshot;
    const sourceIdentityFor = (sourcePath: string) =>
      assetLibrarySourceIdentity(facts.assetLibraries, sourcePath) ??
      filesystemPathRelative(facts.root, sourcePath, false) ??
      sourcePath;
    const pack = pluginPack({
      onProgress:
        options.onPackProgress === undefined
          ? undefined
          : (event) => {
              options.onPackProgress?.(
                event.kind === 'stage'
                  ? event
                  : {
                      ...event,
                      source: {
                        ...event.source,
                        sourcePath: sourceIdentityFor(event.source.sourcePath),
                      },
                    },
              );
            },
      roots,
      enginePackageRoot: await localEnginePackageRoot(facts.root),
      takeInitialSourceSnapshot: () => {
        const taken = initialSourceSnapshot;
        initialSourceSnapshot = undefined;
        return taken;
      },
      runtimeBinding,
      // The catalog is consumed by project tools and editors, regardless of
      // where this DevKit package or Vite's generated entry lives. Keep
      // project assets rooted in the authored project and mounted libraries
      // under their forge.json specifier; other external dependencies retain
      // their physical identity and the Pack fallback policy.
      sourceIdentityFor,
      ...devPackReadinessOptions(facts),
      ddc: { ...ddc, buildCacheSeedRoot },
      watch: false,
      importers: [...importerSession.importers, ...cookerSession.importers],
      producerIdentity: cookerSession.producerIdentity,
      cookers: cookerSession.cookers,
      ignorePath,
    });
    const delivery = projectProgramDelivery(
      options.programDelivery,
      platformBuild.kind !== 'browser',
    );
    const programInputs = {
      delivery,
      projectRoot: facts.root,
      tools: projectTools,
      inventory: () => publishedPluginInventory(facts.root, sourceInventory, pack),
      binding: runtimeBinding,
      pack,
    };
    const gamePrograms = sharedPages
      ? pluginProgramsBuild({
          ...programInputs,
          roots: facts.roots,
          namespace: 'game',
          deferPreparation: true,
        })
      : undefined;
    const prepareGame = gamePrograms
      ? async () => {
          await options.host?.backend.context.get('devkitBackend')?.assertCurrent();
          await assertPluginSourceInputs(sourceInventory, facts.root);
          const freshFacts = await readProjectFacts(facts.root);
          if (!freshFacts.ok) throw freshFacts.error;
          if (JSON.stringify(freshFacts.value) !== JSON.stringify(facts))
            hostBindingError('project inputs changed; reopen the project before Play');
          const strictScan = await scanProjectSources(facts, sourceRoots, {
            sourceSnapshot: createScriptablePackSourceSnapshot({
              metadataCache: options.scriptablePackMetadata,
            }),
          });
          if (!strictScan.ok) throw strictScan.error;
          await pack.ready();
          const published = await programInputs.inventory();
          const root = facts.roots.frontend
            ? published.assets.get(facts.roots.frontend)
            : undefined;
          if (facts.roots.frontend && !root)
            hostBindingError('game frontend root has no published definition');
          const publication = root
            ? pack.catalogSnapshot().find((row) => row.guid === root.definition.guid)?.publication
            : undefined;
          if (root && !publication)
            hostBindingError('game frontend root has no publication evidence');
          const assembly = createHostAssembly({
            ...gameAssembly,
            ...(root && publication
              ? {
                  root: pluginRootDescriptor({
                    ...root.definition,
                    evidence: pluginPublicationEvidence(
                      runtimeBinding.scopeId,
                      root.definition,
                      publication,
                    ),
                  }),
                }
              : {}),
          });
          await gamePrograms.prepare();
          return assembly;
        }
      : undefined;
    const plugins: Plugin[] = [
      startupCacheHttp(),
      ...servesPlugin(serving, () => previewInputsPlugin(pack)),
      ...(platformBuild.kind === 'browser' ? [] : [platformBuild.plugin]),
      ...servesPlugin(serving, () => projectSourceWatchPlugin(projectWatchPaths)),
      executionWorkerEntries(
        runtimeImports,
        delivery,
        realGeneratedRoot,
        environmentExecutionWorkers(cookerSession.appOptions.execution?.workers),
        authoredRuntimePackIdentity(authoredPacks),
      ),
      executionBootstrapEntry(realGeneratedRoot),
      ...servesPlugin(serving, () => generatedHostOwnerPlugin(generated)),
      ...workspace.plugins(),

      ...(serving ? rhiDebugPlugins(facts.root) : []),
      forgeaxShader({
        ...projectShaderOptions(
          facts,
          materialPackages,
          engineWorkspaceRoot,
          !activatesProjectRoots,
        ),
        onProgress: (event: ShaderPreparationProgress) =>
          options.onShaderProgress?.(
            event.phase === 'inputs'
              ? event
              : { ...event, sourcePath: sourceIdentityFor(event.sourcePath) },
          ),
      }) as Plugin,
      pack,
      ...servesPlugin(serving, () => workspacePackCookPlugin(cookerSession.cookers)),
      ...(serving
        ? [
            devKitHostBridge(options.host, async () => {
              await pack.ready();
              timing('pack-ready');
              const inventory = await programInputs.inventory();
              timing('published-plugin-inventory');
              const root =
                !activatesProjectRoots || !facts.roots.frontend
                  ? undefined
                  : inventory.assets.get(facts.roots.frontend);
              if (facts.roots.frontend && activatesProjectRoots && !root)
                throw new Error(`host root ${facts.roots.frontend} has no published definition`);
              return createHostAssembly({
                ...assembly,
                ...(root ? { root: pluginRootDescriptor(root.definition) } : {}),
              });
            }),
          ]
        : []),
      pluginRuntimeProjection(facts.root, sourceInventory.sourceInputs),
      pluginProgramsBuild({
        ...programInputs,
        ...(platformBuild.kind === 'native' ? { desktopAdapter: platformBuild.adapter } : {}),
        roots: activatesProjectRoots ? facts.roots : {},
      }),
      ...(gamePrograms ? [gamePrograms] : []),
      {
        name: 'forgeax:project-session',
        configureServer() {
          if (sharedPages) sharedPages.prepareGame = prepareGame;
        },
        ...{
          async disposeUnadopted() {
            try {
              await disposeSession();
            } finally {
              if (serving) await rm(generated, { recursive: true, force: true });
            }
          },
          inputPaths: () =>
            [
              ...new Set([
                ...sourceInventory.sourceSnapshot.paths,
                ...(sourceInventory.filesystemInputs === undefined ? [] : [realProjectRoot]),
                ...cookerSession.watchFiles,
                ...projectInputPaths,
              ]),
            ]
              .filter(
                (path) =>
                  !isFilesystemPathWithin(generated, path) &&
                  !isFilesystemPathWithin(realGeneratedRoot, path),
              )
              .sort(),
        },
        generateBundle() {
          if (
            command !== 'build' ||
            (options.target ?? 'browser') !== 'browser' ||
            this.environment.name !== 'client' ||
            cookerSession.delivery.bundles === undefined
          )
            return;
          this.emitFile({
            type: 'asset',
            fileName: PLAYER_DELIVERY_FILE,
            source: JSON.stringify(cookerSession.delivery),
          });
        },
        async closeBundle() {
          sessionClosed = true;
          if (sharedPages?.prepareGame === prepareGame && sharedPages)
            sharedPages.prepareGame = undefined;
          await disposeSession();
        },
        async hotUpdate(context) {
          const environment = this.environment;
          if (environment.name !== 'client') return [];
          // Vite presents slash-normalized paths; inventories use native paths.
          const sourcePath = resolve(context.file);
          const authoringSource = await notifyAuthoringSourceChange(
            options.host,
            context,
            sourcePath,
          );
          if (sourcePath.startsWith(`${generated}${sep}`)) return [];
          // Sibling Play files cannot invalidate this immutable frontend.
          if (relative(facts.root, sourcePath).split(sep).includes('.forgeax')) return [];
          const definitions = getProgramDefinitions();
          const underRoot = roots.some((root) => sourcePath.startsWith(`${root}${sep}`));
          // A captured asset declaration is publication data, not frontend program identity.
          const assetSource =
            underRoot &&
            !definitions.has(sourcePath) &&
            // Shader text is cooked asset content even when a source snapshot retains it.
            isCookedAssetSource(sourcePath, inventory.declarations, sourceInventory.sourceInputs);
          const capturedRevision =
            assetSource || authoringSource
              ? undefined
              : sourceInventory.sourceInputs.get(sourcePath);
          if (capturedRevision !== undefined) {
            try {
              const currentRevision = `sha256:${sha256(await readFile(context.file))}`;
              // Dynamically adding an already-existing project root to Vite's watcher can emit
              // initial change events. They are not edits and must not replace the live host.
              if (currentRevision === capturedRevision) return [];
            } catch (cause) {
              if ((cause as NodeJS.ErrnoException).code !== 'ENOENT') throw cause;
            }
          }
          const visited = new Set<import('vite').ModuleNode>();
          const belongsToPlugin = (module: import('vite').ModuleNode): boolean => {
            if (visited.has(module)) return false;
            visited.add(module);
            if (module.file && definitions.has(module.file)) return true;
            return [...module.importers].some(belongsToPlugin);
          };
          const changedModules = context.server.moduleGraph.getModulesByFile(context.file);
          const projectInput = projectInputPaths.has(sourcePath);
          const sessionSource =
            projectInput ||
            (!assetSource && sourceInventory.sourceInputs.has(sourcePath)) ||
            definitions.has(sourcePath) ||
            [...(changedModules ?? [])].some(belongsToPlugin);
          if (
            options.host?.frontendModule &&
            !authoringSource &&
            !assetSource &&
            (sessionSource || (changedModules?.size ?? 0) > 0)
          )
            hostBindingError(
              `external frontend modules are immutable; source changed: ${sourcePath}; supply a new revision/binding and replace the page`,
            );
          if (!authoringSource && !sessionSource && !underRoot) return;
          if (authoringSource || (!sessionSource && underRoot)) {
            void pack
              .rebuildCatalogInPlace([sourcePath])
              .then((published) => {
                if (!published) return;
                try {
                  options.host?.backend.context.get('engineWorkspaceCatalog')?.notePublished();
                } catch {
                  // A game host has no workspace catalog publisher.
                }
              })
              .catch((cause) => {
                const error = cause instanceof Error ? cause : new Error(String(cause));
                context.server.config.logger.error(error.message);
              });
            return [];
          }
          let queue = projectRebuilds.get(context.server);
          if (!queue) {
            queue = { tail: Promise.resolve(), generation: assembly.sessionGeneration };
            projectRebuilds.set(context.server, queue);
          }
          const owner = queue;
          let replacementStarted = false;
          const next = owner.tail
            .catch(() => {})
            .then(async () => {
              // Finish Vite's per-environment dispatch before replacing its environment objects.
              await new Promise<void>((resolve) => setTimeout(resolve, 0));
              if (sessionClosed) return;
              const generation = owner.generation + 1;
              const prepareReplacement = async (): Promise<InlineConfig | undefined> => {
                const facts = await readProjectFacts(realProjectRoot);
                if (!facts.ok) throw facts.error;
                await options.host?.backend.context.get('devkitBackend')?.assertCurrent();
                const validated = await discoverPluginAssets(facts.value);
                const candidate = await createViteConfig(facts.value, 'build', base, {
                  initialSources: validated,
                  sessionGeneration: generation,
                });
                await viteBuild({ ...candidate, build: { ...candidate.build, write: false } });
                if (sessionClosed) return undefined;
                await assertPluginSourceInputs(validated, facts.value.root);
                // Vite creates the replacement before closing this server, so it
                // cannot share a stable root that this server still serves.
                const { generatedRoot: _servedRoot, ...replacement } = options;
                const config = await createViteConfig(facts.value, 'serve', base, {
                  ...replacement,
                  sessionGeneration: generation,
                });
                return adoptProjectConfig(config, async () => {
                  if (sessionClosed)
                    throw new Error('project session closed during candidate preparation');
                  await assertPluginSourceInputs(validated, facts.value.root);
                  return config;
                });
              };
              let config: InlineConfig | undefined;
              try {
                config = await prepareReplacement();
              } catch (cause) {
                const error = commandError(cause, 'project-rebuild-failed');
                const sourceCause = error.detail.cause;
                if (
                  error.code !== 'plugin-bootstrap-failed' ||
                  sourceCause === null ||
                  typeof sourceCause !== 'object' ||
                  !('reason' in sourceCause) ||
                  sourceCause.reason !== 'source changed during plugin compilation'
                )
                  throw cause;
                // A watcher can coalesce the last save while this candidate is
                // compiling. Reject its old snapshot, then prepare once from
                // current source without requiring another filesystem event.
                if (sessionClosed) return;
                config = await prepareReplacement();
              }
              if (config === undefined) return;
              if (sessionClosed) {
                await preparedProjectSession(config)?.disposeUnadopted();
                return;
              }
              const bridge = context.server.config.plugins.find(
                (plugin) => plugin.name === 'forgeax:devkit-backend-host',
              ) as (Plugin & { releaseForRestart(): Promise<void> }) | undefined;
              replacementStarted = true;
              const replacement = config;
              const server = context.server;
              const targetRoot = resolve(replacement.root ?? realProjectRoot);
              const adopted = () => resolve(server.config.root) === targetRoot;
              await adoptProjectConfig(
                replacement,
                async () => {
                  await bridge?.releaseForRestart();
                  const inline = server.config.inlineConfig;
                  const previous = { ...inline };
                  Object.assign(inline, {
                    ...replacement,
                    server: { ...previous.server, ...replacement.server },
                  });
                  try {
                    await server.restart();
                    if (!adopted())
                      throw new Error('project session replacement failed; start a fresh server');
                  } finally {
                    // Vite can reject a candidate and continue to use its previous server.
                    if (!adopted()) {
                      for (const key of Object.keys(replacement))
                        if (!Object.hasOwn(previous, key)) Reflect.deleteProperty(inline, key);
                      Object.assign(inline, previous);
                    }
                  }
                },
                adopted,
              );
              owner.generation = generation;
              // Vite's websocket reconnection reloads the page after restart.
            });
          owner.tail = next;
          void next.catch((cause) => {
            if (sessionClosed && !replacementStarted) return;
            const error = cause instanceof Error ? cause : new Error(JSON.stringify(cause));
            context.server.config.logger.error(error.message);
            environment.hot.send({
              type: 'error',
              err: { name: error.name, message: error.message, stack: error.stack ?? '' },
            });
          });
          return [];
        },
      },
    ];
    addWorkspaceTimingPlugins(plugins, options.host, timing);
    return {
      root: generated,
      logLevel: 'warn',
      customLogger: createLogger('warn', {
        allowClearScreen: false,
        console: new Console({ stdout: process.stderr, stderr: process.stderr }),
      }),
      base,
      configFile: false,
      publicDir: false,
      define: { 'import.meta.env.DEV': JSON.stringify(command === 'serve') },
      ...(platformBuild.kind === 'native'
        ? { environments: { client: { keepProcessEnv: true } } }
        : {}),
      plugins,
      worker: {
        // Vite builds each nested Worker with a separate plugin graph and conditions.
        plugins: workspace.plugins,
      },
      resolve: viteResolveOptions(platformBuild.kind !== 'browser', frontendAlias, consumerAliases),
      server: viteServerOptions(
        options.server,
        [facts.root, realProjectRoot, generated, realGeneratedRoot, ...roots],
        engineWorkspaceRoot,
        frontendAlias,
      ),
      build: viteBuildOptions(
        platformBuild,
        realGeneratedRoot,
        facts.root,
        options,
        usesLocalEngineBootstrap(delivery === 'native', cookerSession.appOptions),
      ),
    };
  } catch (cause) {
    return await failProjectPreparation(cause, disposePreparation, serving, generated);
  }
}

function usesLocalEngineBootstrap(native: boolean, appOptions: DevKitAppOptions = {}): boolean {
  return native && environmentExecutionWorkers(appOptions.execution?.workers).engine === false;
}

function nativeProgramSource(native: boolean, appOptions: DevKitAppOptions, namespace?: string) {
  const entry = executionBootstrapFilename(namespace);
  const bootstrapUrl = `new URL('./${entry}', import.meta.url)`;
  const localOnly = usesLocalEngineBootstrap(native, appOptions);
  const flags = 'isolateVfxViewGraph, vfxInstanceArenas, vfxNativePlanning, vfxRetainedResources';
  if (native)
    return {
      importMember: '',
      bootstrapUrl: localOnly ? 'new URL(import.meta.url)' : bootstrapUrl,
      importBootstrap: `import localExecutionBootstrap from './${entry.slice(0, -3)}';`,
      bootstrapOption: 'localBootstrap: localExecutionBootstrap,',
      bootstrapData: `{ ${flags} }`,
    };
  return {
    bootstrapUrl,
    importMember: ', serveRuntimePackDelivery',
    importBootstrap: '',
    bootstrapOption: '',
    bootstrapData: `{ programDeliveryChannel, ${flags} }`,
  };
}
function projectProgramDelivery(
  requested: 'native' | undefined,
  wechat: boolean,
): 'browser' | 'native' {
  return requested ?? (wechat ? 'native' : 'browser');
}
function nativeProgramDelivery(options: {
  readonly programDelivery?: 'native';
  readonly target?: BuildOptions['target'];
}): boolean {
  return (
    options.programDelivery === 'native' ||
    options.target === 'tauri' ||
    options.target === 'native'
  );
}

function isCookedAssetSource(
  path: string,
  declarations: ReadonlyMap<string, unknown>,
  inputs: ReadonlyMap<string, unknown>,
): boolean {
  return path.endsWith('.wgsl') || declarations.has(path) || !inputs.has(path);
}

type PlatformBuild =
  | { readonly kind: 'browser' }
  | (Awaited<ReturnType<typeof prepareWechatBuild>> & { readonly kind: 'wechat' })
  | (Awaited<ReturnType<typeof prepareDesktopBuild>> & { readonly kind: 'native' });

async function preparePlatformBuild(
  facts: ProjectFacts,
  generated: string,
  inventory: PluginSourceInventory,
  appOptions: DevKitAppOptions,
  options: {
    readonly authoredPacks: readonly AuthoredRuntimePack[];
    readonly target?: BuildOptions['target'];
    readonly platform?: BuildOptions['platform'];
    readonly arch?: BuildOptions['arch'];
  },
): Promise<PlatformBuild> {
  if (options.target === 'wechat')
    return {
      kind: 'wechat',
      ...(await prepareWechatBuild(facts, generated, inventory, appOptions, options.authoredPacks)),
    };
  if (options.target === 'native')
    return {
      kind: 'native',
      ...(await prepareDesktopBuild(facts, generated, inventory, appOptions, options)),
    };
  return { kind: 'browser' };
}

function viteBuildOptions(
  platform: PlatformBuild,
  realGeneratedRoot: string,
  projectRoot: string,
  output: { readonly sourcemap?: BuildOptions['sourcemap']; readonly outDir?: string },
  localBootstrap = false,
): NonNullable<InlineConfig['build']> {
  const wechat = platform.kind === 'wechat';
  const desktop = platform.kind === 'native';
  return {
    target: wechat ? 'chrome70' : 'esnext',
    sourcemap: output.sourcemap ?? false,
    outDir: output.outDir ?? resolve(projectRoot, 'dist'),
    emptyOutDir: true,
    modulePreload: false,
    ...(desktop ? { assetsInlineLimit: 0 } : {}),
    rollupOptions: {
      preserveEntrySignatures: wechat || desktop ? 'strict' : 'allow-extension',
      ...(desktop ? { external: isBuiltin } : {}),
      input:
        platform.kind !== 'browser'
          ? { game: platform.entry }
          : {
              index: resolve(realGeneratedRoot, 'index.html'),
              ...(localBootstrap
                ? {}
                : { 'execution-bootstrap': resolve(realGeneratedRoot, 'execution-bootstrap.ts') }),
            },
      output: {
        ...(wechat ? { format: 'cjs' as const, chunkFileNames: 'assets/[name]-[hash].js' } : {}),
        ...(desktop ? { format: 'es' as const, chunkFileNames: 'assets/chunk-[hash].mjs' } : {}),
        entryFileNames: wechat ? 'game.js' : desktop ? '[name].mjs' : 'assets/[name]-[hash].js',
      },
    },
  };
}
