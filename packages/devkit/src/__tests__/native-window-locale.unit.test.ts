import type { SpawnOptions } from 'node:child_process';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer as createTcpServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';

const mocks = vi.hoisted(() => {
  const emitter = () => {
    const map = new Map<string, Set<(...args: unknown[]) => void>>();
    return {
      on(event: string, listener: (...args: unknown[]) => void) {
        const group = map.get(event) ?? new Set();
        group.add(listener);
        map.set(event, group);
        return this;
      },
      once(event: string, listener: (...args: unknown[]) => void) {
        const wrapped = (...args: unknown[]) => {
          map.get(event)?.delete(wrapped);
          listener(...args);
        };
        return this.on(event, wrapped);
      },
      off(event: string, listener: (...args: unknown[]) => void) {
        map.get(event)?.delete(listener);
        return this;
      },
      emit(event: string, ...args: unknown[]) {
        for (const listener of [...(map.get(event) ?? [])]) listener(...args);
        return true;
      },
      setEncoding() {
        return this;
      },
    };
  };

  const listeners = new Map<string, Set<(...args: unknown[]) => void>>();
  const page = {
    on: vi.fn((event: string, listener: (...args: unknown[]) => void) => {
      const group = listeners.get(event) ?? new Set();
      group.add(listener);
      listeners.set(event, group);
    }),
    once: vi.fn((event: string, listener: (...args: unknown[]) => void) => {
      const wrapped = (...args: unknown[]) => {
        listeners.get(event)?.delete(wrapped);
        listener(...args);
      };
      const group = listeners.get(event) ?? new Set();
      group.add(wrapped);
      listeners.set(event, group);
    }),
    off: vi.fn((event: string, listener: (...args: unknown[]) => void) => {
      listeners.get(event)?.delete(listener);
    }),
    goto: vi.fn(),
    bringToFront: vi.fn(async () => undefined),
    waitForFunction: vi.fn(async () => ({
      jsonValue: async () => true,
      dispose: async () => undefined,
    })),
    waitForTimeout: vi.fn(),
    evaluate: vi.fn(async (callback: unknown) =>
      String(callback).includes('requestAdapter')
        ? {
            title: 'Locale fixture',
            canvas: { width: 1440, height: 900 },
            domUi: { rootChildren: 1, openShadowRoots: 0, textWitness: '' },
            adapter: { device: 'Apple M3' },
            adapterError: null,
            engineFrameId: 1,
            captureReady: null,
            fatalError: null,
            rendererError: null,
            singleHtml: null,
            userAgent: 'Chrome fixture',
          }
        : String(callback).includes('innerWidth')
          ? {
              width: 1440,
              height: 900,
              deviceScaleFactor: 2,
              locale: 'zh-CN',
              timezone: 'Asia/Shanghai',
            }
          : undefined,
    ),
  };
  const context = {
    newPage: vi.fn(async () => page),
    close: vi.fn(async () => undefined),
  };
  const browser = {
    newPage: vi.fn(async (_options?: Record<string, unknown>) => page),
    newContext: vi.fn(async (_options?: Record<string, unknown>) => context),
    isConnected: vi.fn(() => true),
    version: vi.fn(() => '153.0.0.0'),
    once: vi.fn(),
    close: vi.fn(async () => undefined),
  };
  const createFakeProjectChild = (generation: number) => {
    const child = Object.assign(emitter(), {
      exitCode: null as number | null,
      signalCode: null as NodeJS.Signals | null,
      stdout: emitter(),
      stderr: { pipe: vi.fn() },
      kill: vi.fn(),
    });
    child.kill.mockImplementation(() => {
      if (child.exitCode !== null) return true;
      child.exitCode = 0;
      child.emit('exit', 0, null);
      child.emit('close', 0, null);
      return true;
    });
    queueMicrotask(() => {
      child.stdout.emit(
        'data',
        `${JSON.stringify({ ready: true, generation, url: 'http://127.0.0.1:43125/' })}\n`,
      );
    });
    return child;
  };
  return {
    listeners,
    page,
    context,
    browser,
    launch: vi.fn(async (_options?: Record<string, unknown>) => browser),
    createFakeProjectChild,
    emit(event: string, ...args: unknown[]) {
      for (const listener of [...(listeners.get(event) ?? [])]) listener(...args);
    },
    reset() {
      listeners.clear();
      for (const fn of [
        page.on,
        page.once,
        page.off,
        page.goto,
        page.bringToFront,
        page.waitForFunction,
        page.waitForTimeout,
        page.evaluate,
        context.newPage,
        context.close,
        browser.newPage,
        browser.newContext,
        browser.isConnected,
        browser.version,
        browser.once,
        browser.close,
        this.launch,
      ]) {
        fn.mockClear();
      }
    },
  };
});

vi.mock('playwright', () => ({
  chromium: { launch: mocks.launch },
}));

vi.mock('node:child_process', async (importOriginal) => {
  const actual = await importOriginal<typeof import('node:child_process')>();
  return {
    ...actual,
    spawn: vi.fn((command: string, args: readonly string[] = [], options?: SpawnOptions) => {
      if (args.includes('--__forgeax-live-project')) {
        const generation = Number(args[3] ?? 1);
        return mocks.createFakeProjectChild(generation);
      }
      return options === undefined
        ? actual.spawn(command, args)
        : actual.spawn(command, args, options);
    }),
  };
});

vi.mock('../live-project-inputs.js', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../live-project-inputs.js')>()),
  readLiveProjectInputs: vi.fn(async () => 'fixture-inputs'),
}));

import {
  browserLaunchArgs,
  captureContextOptions,
  createBrowserCapture,
  nativeWindowLaunchOptions,
  resolveNativeDownloadsPath,
} from '../browser-capture.js';
import { liveNativeDownloadsDirectory, runLiveDevDaemon } from '../live-dev.js';

async function freePort(): Promise<number> {
  const server = createTcpServer();
  await new Promise<void>((resolveReady, rejectReady) => {
    server.once('error', rejectReady);
    server.listen(0, '127.0.0.1', () => resolveReady());
  });
  const address = server.address();
  if (address === null || typeof address === 'string') throw new Error('missing fixture port');
  const port = address.port;
  await new Promise<void>((resolveClosed, rejectClosed) =>
    server.close((error) => (error ? rejectClosed(error) : resolveClosed())),
  );
  return port;
}

async function createFixtureProject(prefix: string): Promise<{
  readonly root: string;
  readonly executable: string;
}> {
  const root = await mkdtemp(join(tmpdir(), prefix));
  const executable = resolve(root, 'chrome');
  await Promise.all([
    writeFile(executable, ''),
    writeFile(
      resolve(root, 'forge.json'),
      '{"id":"native-locale","name":"Native Locale","schemaVersion":"3.0.0","roots":{}}\n',
    ),
    writeFile(resolve(root, 'package.json'), '{"name":"native-locale"}\n'),
  ]);
  return { root, executable };
}

afterEach(() => {
  mocks.reset();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe('nativeWindow defaults and opt-in host ergonomics', () => {
  it('keeps baseline deterministic context options by default and omits overrides only when inheritHostLocale is true', () => {
    expect(captureContextOptions(true, 1280, 720)).toEqual({
      viewport: null,
      colorScheme: 'light',
      locale: 'en-US',
      timezoneId: 'UTC',
    });

    const optInNative = captureContextOptions(true, 1280, 720, true);
    expect(optInNative).toEqual({ viewport: null });
    expect('locale' in optInNative).toBe(false);
    expect('timezoneId' in optInNative).toBe(false);
    expect('colorScheme' in optInNative).toBe(false);

    const deterministicHeadless = {
      viewport: { width: 1280, height: 720 },
      screen: { width: 1280, height: 720 },
      deviceScaleFactor: 1,
      colorScheme: 'light',
      locale: 'en-US',
      timezoneId: 'UTC',
    };
    expect(captureContextOptions(false, 1280, 720)).toEqual(deterministicHeadless);
    expect(captureContextOptions(false, 1280, 720, true)).toEqual(deterministicHeadless);
  });

  it('omits --start-maximized by default and adds it only when nativeWindow and startMaximized are both true', () => {
    const defaultNative = browserLaunchArgs('hardware', 'development', true);
    const optInNativeHardware = browserLaunchArgs('hardware', 'development', true, true);
    const optInNativeSoftware = browserLaunchArgs('software', 'development', true, true);
    const headlessHardware = browserLaunchArgs('hardware', 'development', false, true);
    const headlessRelease = browserLaunchArgs('hardware', 'release', false);

    expect(defaultNative).not.toContain('--start-maximized');
    expect(defaultNative).not.toContain('--force-device-scale-factor=1');
    expect(optInNativeHardware).toContain('--start-maximized');
    expect(optInNativeHardware).not.toContain('--force-device-scale-factor=1');
    expect(optInNativeSoftware).toContain('--start-maximized');
    expect(headlessHardware).not.toContain('--start-maximized');
    expect(headlessHardware).toContain('--force-device-scale-factor=1');
    expect(headlessRelease).not.toContain('--start-maximized');
    expect(headlessRelease).toContain('--force-device-scale-factor=1');
  });

  it('leaves nativeWindow launch options and downloadsPath unset by default and applies opt-ins independently', () => {
    const base = { headless: false, args: ['--force-color-profile=srgb'] };
    expect(nativeWindowLaunchOptions(base, true)).toBe(base);
    expect(
      nativeWindowLaunchOptions(base, false, { downloadsPath: '/tmp/d', stopOnWindowClose: true }),
    ).toBe(base);

    const downloadsOnly = nativeWindowLaunchOptions(base, true, {
      downloadsPath: '/tmp/downloads',
    });
    expect(downloadsOnly).toEqual({
      headless: false,
      args: ['--force-color-profile=srgb'],
      downloadsPath: '/tmp/downloads',
    });
    expect(downloadsOnly.handleSIGINT).toBeUndefined();
    expect(downloadsOnly.handleSIGTERM).toBeUndefined();
    expect(downloadsOnly.handleSIGHUP).toBeUndefined();

    const stopOnly = nativeWindowLaunchOptions(base, true, { stopOnWindowClose: true });
    expect(stopOnly).toEqual({
      headless: false,
      args: ['--force-color-profile=srgb'],
      handleSIGINT: false,
      handleSIGTERM: false,
      handleSIGHUP: false,
    });
    expect(stopOnly.downloadsPath).toBeUndefined();

    expect(resolveNativeDownloadsPath('/project')).toBeUndefined();
    expect(resolveNativeDownloadsPath('/project', '   ')).toBeUndefined();
    expect(resolveNativeDownloadsPath('/project', 'exports')).toBe(resolve('/project', 'exports'));

    vi.stubEnv('FORGEAX_DEV_DOWNLOADS_DIR', '');
    expect(liveNativeDownloadsDirectory('/project')).toBeUndefined();
    expect(liveNativeDownloadsDirectory('/project', 'exports')).toBe(
      resolve('/project', 'exports'),
    );
    vi.stubEnv('FORGEAX_DEV_DOWNLOADS_DIR', 'custom-downloads');
    expect(liveNativeDownloadsDirectory('/project')).toBe(resolve('/project', 'custom-downloads'));
    expect(liveNativeDownloadsDirectory('/project', '')).toBeUndefined();
  });

  it('restores baseline deterministic defaults for nativeWindow capture when opt-in options are omitted', async () => {
    const { root, executable } = await createFixtureProject('forgeax-native-default-');
    const capture = createBrowserCapture(root);
    try {
      const session = await capture.open({
        backend: 'hardware',
        browser: executable,
        headless: false,
        serverUrl: 'http://127.0.0.1:43125/',
      });

      const launchOptions = mocks.launch.mock.calls[0]?.[0];
      expect(launchOptions).toMatchObject({
        headless: false,
        chromiumSandbox: true,
      });
      expect(launchOptions?.args).not.toContain('--start-maximized');
      expect(launchOptions?.args).not.toContain('--force-device-scale-factor=1');
      expect(launchOptions?.downloadsPath).toBeUndefined();
      expect(launchOptions?.handleSIGINT).toBeUndefined();
      expect(launchOptions?.handleSIGTERM).toBeUndefined();
      expect(launchOptions?.handleSIGHUP).toBeUndefined();

      expect(mocks.browser.newPage).toHaveBeenCalledWith({
        viewport: null,
        colorScheme: 'light',
        locale: 'en-US',
        timezoneId: 'UTC',
      });
      expect(mocks.listeners.has('download')).toBe(false);
      expect(session.report().viewport).toEqual({
        width: 1440,
        height: 900,
        deviceScaleFactor: 2,
        colorProfile: 'srgb',
        colorScheme: 'light',
        locale: 'en-US',
        timezone: 'UTC',
      });

      await session.close();
    } finally {
      await capture.close();
      await rm(root, { recursive: true, force: true });
    }
  });

  it('activates inherited OS locale, --start-maximized, persistent downloads and quit-signal opt-ins when requested', async () => {
    const { root, executable } = await createFixtureProject('forgeax-native-optin-');
    const downloadsDir = resolve(root, 'user-downloads');
    const capture = createBrowserCapture(root);
    try {
      const session = await capture.open({
        backend: 'hardware',
        browser: executable,
        headless: false,
        serverUrl: 'http://127.0.0.1:43125/',
        inheritHostLocale: true,
        startMaximized: true,
        downloadsPath: downloadsDir,
        stopOnWindowClose: true,
      });

      expect(mocks.launch).toHaveBeenCalledWith(
        expect.objectContaining({
          headless: false,
          chromiumSandbox: true,
          downloadsPath: downloadsDir,
          handleSIGINT: false,
          handleSIGTERM: false,
          handleSIGHUP: false,
          args: expect.arrayContaining(['--start-maximized']),
        }),
      );
      const pageOptions = mocks.browser.newPage.mock.calls[0]?.[0];
      expect(pageOptions).toEqual({ viewport: null });
      expect(pageOptions?.locale).toBeUndefined();
      expect(pageOptions?.timezoneId).toBeUndefined();
      expect(pageOptions?.colorScheme).toBeUndefined();

      expect(session.report().viewport).toEqual({
        width: 1440,
        height: 900,
        deviceScaleFactor: 2,
        colorProfile: 'srgb',
        colorScheme: 'native',
        locale: 'zh-CN',
        timezone: 'Asia/Shanghai',
      });

      const savedTargets: string[] = [];
      const saveAs = vi.fn(async (target: string) => {
        savedTargets.push(target);
        await mkdir(downloadsDir, { recursive: true });
        await writeFile(target, '{"fps":120}\n', 'utf8');
      });
      mocks.emit('download', { suggestedFilename: () => 'perf-report.json', saveAs });
      await vi.waitFor(() => expect(saveAs).toHaveBeenCalledTimes(1));
      mocks.emit('download', { suggestedFilename: () => 'perf-report.json', saveAs });
      await vi.waitFor(() => expect(saveAs).toHaveBeenCalledTimes(2));

      expect(savedTargets).toEqual([
        join(downloadsDir, 'perf-report.json'),
        join(downloadsDir, 'perf-report (1).json'),
      ]);
      expect(await readFile(join(downloadsDir, 'perf-report.json'), 'utf8')).toBe('{"fps":120}\n');

      await session.close();
      expect(await readFile(join(downloadsDir, 'perf-report.json'), 'utf8')).toBe('{"fps":120}\n');
    } finally {
      await capture.close();
      await rm(root, { recursive: true, force: true });
    }
  });

  it('keeps headless capture deterministic even if nativeWindow opt-ins are supplied', async () => {
    const { root, executable } = await createFixtureProject('forgeax-headless-locale-');
    const capture = createBrowserCapture(root);
    try {
      const session = await capture.open({
        backend: 'hardware',
        browser: executable,
        headless: true,
        serverUrl: 'http://127.0.0.1:43126/',
        inheritHostLocale: true,
        startMaximized: true,
        downloadsPath: resolve(root, 'ignored-downloads'),
        stopOnWindowClose: true,
      });

      const launchOptions = mocks.launch.mock.calls[0]?.[0];
      expect(launchOptions).toMatchObject({
        headless: true,
        chromiumSandbox: true,
      });
      expect(launchOptions?.args).not.toContain('--start-maximized');
      expect(launchOptions?.downloadsPath).toBeUndefined();
      expect(launchOptions?.handleSIGINT).toBeUndefined();
      expect(mocks.listeners.has('download')).toBe(false);
      expect(mocks.browser.newPage).toHaveBeenCalledWith({
        viewport: { width: 1280, height: 720 },
        screen: { width: 1280, height: 720 },
        deviceScaleFactor: 1,
        colorScheme: 'light',
        locale: 'en-US',
        timezoneId: 'UTC',
      });
      expect(session.report().viewport).toEqual({
        width: 1280,
        height: 720,
        deviceScaleFactor: 1,
        colorProfile: 'srgb',
        colorScheme: 'light',
        locale: 'en-US',
        timezone: 'UTC',
      });
    } finally {
      await capture.close();
      await rm(root, { recursive: true, force: true });
    }
  });

  it('keeps live-dev daemon on baseline nativeWindow defaults without auto-stop or ~/Downloads unless opted in', async () => {
    const { root, executable } = await createFixtureProject('forgeax-livedev-default-');
    vi.stubEnv('FORGEAX_BROWSER_EXECUTABLE', executable);
    vi.stubEnv('FORGEAX_DEV_DOWNLOADS_DIR', '');
    const port = await freePort();
    const controller = new AbortController();
    let readyResolve!: () => void;
    const ready = new Promise<void>((resolveReady) => {
      readyResolve = resolveReady;
    });
    let exited = false;
    const daemon = runLiveDevDaemon(root, port, join(root, '.forgeax', 'session.json'), {
      headless: false,
      backend: 'hardware',
      signal: controller.signal,
      onReady: readyResolve,
    }).finally(() => {
      exited = true;
    });
    try {
      await ready;
      const launchOptions = mocks.launch.mock.calls[0]?.[0];
      expect(launchOptions?.args).not.toContain('--start-maximized');
      expect(launchOptions?.downloadsPath).toBeUndefined();
      expect(launchOptions?.handleSIGINT).toBeUndefined();
      expect(launchOptions?.handleSIGTERM).toBeUndefined();
      expect(launchOptions?.handleSIGHUP).toBeUndefined();
      expect(mocks.browser.newContext).toHaveBeenCalledWith({
        viewport: null,
        colorScheme: 'light',
        locale: 'en-US',
        timezoneId: 'UTC',
      });
      expect(mocks.listeners.has('download')).toBe(false);
      expect(mocks.page.once).not.toHaveBeenCalledWith('close', expect.any(Function));

      mocks.emit('close');
      await new Promise((resolveWait) => setTimeout(resolveWait, 30));
      expect(exited).toBe(false);
    } finally {
      controller.abort();
      await daemon;
      await rm(root, { recursive: true, force: true });
    }
  });

  it('forwards live-dev nativeWindow opt-ins and auto-stops the daemon on window close when stopOnWindowClose is true', async () => {
    const { root, executable } = await createFixtureProject('forgeax-livedev-optin-');
    const downloadsDir = resolve(root, 'live-downloads');
    vi.stubEnv('FORGEAX_BROWSER_EXECUTABLE', executable);
    const port = await freePort();
    const controller = new AbortController();
    let readyResolve!: () => void;
    const ready = new Promise<void>((resolveReady) => {
      readyResolve = resolveReady;
    });
    const daemon = runLiveDevDaemon(root, port, join(root, '.forgeax', 'session.json'), {
      headless: false,
      backend: 'hardware',
      inheritHostLocale: true,
      startMaximized: true,
      downloadsPath: downloadsDir,
      stopOnWindowClose: true,
      signal: controller.signal,
      onReady: readyResolve,
    });
    try {
      await ready;
      expect(mocks.launch).toHaveBeenCalledWith(
        expect.objectContaining({
          headless: false,
          chromiumSandbox: true,
          downloadsPath: downloadsDir,
          handleSIGINT: false,
          handleSIGTERM: false,
          handleSIGHUP: false,
          args: expect.arrayContaining(['--start-maximized']),
        }),
      );
      expect(mocks.browser.newContext).toHaveBeenCalledWith({ viewport: null });
      expect(mocks.listeners.has('download')).toBe(true);
      expect(mocks.page.once).toHaveBeenCalledWith('close', expect.any(Function));

      mocks.emit('close');
      await daemon;
    } finally {
      controller.abort();
      await daemon.catch(() => undefined);
      await rm(root, { recursive: true, force: true });
    }
  });

  it('honors FORGEAX_DEV_DOWNLOADS_DIR opt-in in live-dev without enabling other nativeWindow overrides', async () => {
    const { root, executable } = await createFixtureProject('forgeax-livedev-env-dl-');
    const downloadsDir = resolve(root, 'env-downloads');
    vi.stubEnv('FORGEAX_BROWSER_EXECUTABLE', executable);
    vi.stubEnv('FORGEAX_DEV_DOWNLOADS_DIR', 'env-downloads');
    const port = await freePort();
    const controller = new AbortController();
    let readyResolve!: () => void;
    const ready = new Promise<void>((resolveReady) => {
      readyResolve = resolveReady;
    });
    const daemon = runLiveDevDaemon(root, port, join(root, '.forgeax', 'session.json'), {
      headless: false,
      backend: 'hardware',
      signal: controller.signal,
      onReady: readyResolve,
    });
    try {
      await ready;
      const launchOptions = mocks.launch.mock.calls[0]?.[0];
      expect(launchOptions?.downloadsPath).toBe(downloadsDir);
      expect(launchOptions?.args).not.toContain('--start-maximized');
      expect(launchOptions?.handleSIGINT).toBeUndefined();
      expect(mocks.listeners.has('download')).toBe(true);
      expect(mocks.page.once).not.toHaveBeenCalledWith('close', expect.any(Function));
    } finally {
      controller.abort();
      await daemon;
      await rm(root, { recursive: true, force: true });
    }
  });
});
