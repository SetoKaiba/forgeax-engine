import type { InputBackendSample } from '@forgeax/engine-input';
import type { DisplayFacts, PlatformEvent } from '@forgeax/engine-platform';
import { ok } from '@forgeax/engine-types';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { workerSelection } from '../../__tests__/execution-fixtures';
import type { EngineToHostMessage, HostToEngineMessage } from '../protocol';
import { FrameCreditLedger } from '../protocol';
import {
  AutonomousWorkerPacer,
  holdInputSampleForNextFrame,
  mergeInputSamples,
} from '../worker-frame-source';

type SessionListener = (message: EngineToHostMessage) => void;

const probes = vi.hoisted(() => {
  const sessionListeners: SessionListener[] = [];
  return {
    now: 0,
    visible: true,
    platformListeners: new Set<(event: PlatformEvent) => void>(),
    platformDispose: vi.fn(),
    audioConsume: vi.fn(),
    audioDispose: vi.fn(),
    browserSubmitted: vi.fn(),
    browserCompleted: vi.fn(),
    sessionDispose: vi.fn(),
    sessionListen: vi.fn((listener: SessionListener) => {
      sessionListeners.push(listener);
      return () => {};
    }),
    sessionListeners,
    sessionPost: vi.fn<(message: HostToEngineMessage, transfer?: Transferable[]) => void>(),
    display: {
      width: 1280,
      height: 720,
      pixelRatio: 1,
      drawingWidth: 1280,
      drawingHeight: 720,
      safeArea: { x: 0, y: 0, width: 1280, height: 720 },
    } as DisplayFacts,
  };
});

vi.mock('@forgeax/engine-platform-browser', async () => {
  const { ok: makeOk } = await import('@forgeax/engine-types');
  return {
    createBrowserPlatform: vi.fn(() =>
      makeOk({
        now: () => makeOk(probes.now),
        display: () => makeOk(probes.display),
        visible: () => probes.visible,
        requestFrame: (callback: () => void) => {
          let live = true;
          const id = requestAnimationFrame(() => {
            if (live) callback();
          });
          return makeOk(() => {
            live = false;
            cancelAnimationFrame(id);
          });
        },
        subscribe: (listener: (event: PlatformEvent) => void) => {
          probes.platformListeners.add(listener);
          return makeOk(() => {
            probes.platformListeners.delete(listener);
          });
        },
        dispose: probes.platformDispose,
      }),
    ),
  };
});

vi.mock('../engine-worker', async () => {
  const { ok: makeOk } = await import('@forgeax/engine-types');
  return {
    startEngineWorker: vi.fn(async () =>
      makeOk({
        worker: {},
        ready: {
          kind: 'ready' as const,
          worldIdentity: 'auto-world',
          realm: 'worker' as const,
          workerWebGpu: true,
          autonomousPacing: true,
        },
        post: probes.sessionPost,
        listen: probes.sessionListen,
        dispose: probes.sessionDispose,
      }),
    ),
  };
});

vi.mock('@forgeax/engine-input', async (original) => ({
  ...(await original<typeof import('@forgeax/engine-input')>()),
  attachBrowserInputBackend: vi.fn(() =>
    Object.assign(() => {}, {
      backend: {
        sample: () => ({
          downKeys: new Set(['KeyW']),
          upKeys: new Set(),
          buttons: [false, false, false] as const,
          movementX: 0,
          movementY: 0,
          wheelDelta: 0,
          focused: true,
          pointerLocked: false,
        }),
        clear: vi.fn(),
        detach: () => {},
      },
    }),
  ),
}));

vi.mock('@forgeax/engine-audio-webaudio', () => ({
  createHostAudioConsumer: vi.fn(() => ({
    consume: probes.audioConsume,
    dispose: probes.audioDispose,
    state: () => ({ contextState: 'suspended', activeSourceCount: 0, lastError: null }),
  })),
}));

vi.mock('../../browser-frame-signal', () => ({
  publishBrowserFrameSubmitted: probes.browserSubmitted,
  publishBrowserFrameCompleted: probes.browserCompleted,
  resetBrowserFrameProgress: vi.fn(),
}));

import { createWorkerExecutionApp } from '../host-controller';

const capabilities = {
  worker: { available: true, reason: 'test' },
  offscreenCanvas: { available: true, reason: 'test' },
  workerAnimationFrame: { available: true, reason: 'test' },
  workerWebGpu: { available: true, reason: 'test' },
  crossOriginIsolated: { available: false, reason: 'test' },
  sharedArrayBuffer: { available: false, reason: 'test' },
  atomicsWait: { available: false, reason: 'test' },
} as const;

function makeCanvas(): HTMLCanvasElement {
  return {
    width: 1280,
    height: 720,
    cloneNode: () => makeCanvas(),
    replaceWith: () => {},
    transferControlToOffscreen: () => ({}),
  } as unknown as HTMLCanvasElement;
}

describe('AutonomousWorkerPacer and input sample coalescing', () => {
  it('drives Worker rAF frames autonomously without overlap and honors stop/resume/limit', async () => {
    const callbacks = new Map<number, FrameRequestCallback>();
    let nextId = 0;
    const native = {
      requestAnimationFrame: vi.fn((callback: FrameRequestCallback) => {
        const id = ++nextId;
        callbacks.set(id, callback);
        return id;
      }),
      cancelAnimationFrame: vi.fn((id: number) => {
        callbacks.delete(id);
      }),
    };
    const ticks: Array<{ deltaSeconds: number; temporalReset: boolean }> = [];
    let releasePendingTick: (() => void) | undefined;
    const pacer = new AutonomousWorkerPacer(async (tick) => {
      ticks.push({ deltaSeconds: tick.deltaSeconds, temporalReset: tick.temporalReset });
      if (ticks.length === 2) {
        await new Promise<void>((resolve) => {
          releasePendingTick = resolve;
        });
      }
      return true;
    }, native);

    expect(pacer.supported).toBe(true);
    expect(pacer.start({ temporalReset: true })).toBe(true);
    expect(callbacks.size).toBe(1);

    // Tick 1: first tick after start uses delta 0 and consumes temporalReset.
    callbacks.get(1)?.(100);
    await Promise.resolve();
    await Promise.resolve();
    expect(ticks).toEqual([{ deltaSeconds: 0, temporalReset: true }]);
    expect(callbacks.has(2)).toBe(true);

    // Tick 2: waits on async backpressure; no overlapping rAF is scheduled while running.
    callbacks.get(2)?.(116);
    await Promise.resolve();
    expect(ticks).toHaveLength(2);
    expect(ticks[1]?.deltaSeconds).toBeCloseTo(0.016, 6);
    expect(ticks[1]?.temporalReset).toBe(false);
    expect(native.requestAnimationFrame).toHaveBeenCalledTimes(2);

    releasePendingTick?.();
    await Promise.resolve();
    await Promise.resolve();
    expect(native.requestAnimationFrame).toHaveBeenCalledTimes(3);

    // Frame-rate limit to 30 FPS skips intermediate 60 Hz callback.
    pacer.setFrameRateLimit(30);
    callbacks.get(3)?.(132);
    await Promise.resolve();
    expect(ticks).toHaveLength(2);
    callbacks.get(4)?.(150);
    await Promise.resolve();
    await Promise.resolve();
    expect(ticks).toHaveLength(3);
    expect(ticks[2]?.deltaSeconds).toBeCloseTo(0.034, 6);

    // Stop cancels pending callback and fences stale invocation.
    const stale = callbacks.get(5);
    pacer.stop();
    expect(native.cancelAnimationFrame).toHaveBeenCalledWith(5);
    stale?.(200);
    await Promise.resolve();
    expect(ticks).toHaveLength(3);
  });

  it('coalesces incoming Host samples without loss and drains one-shot edges between autonomous ticks', () => {
    const first: InputBackendSample = {
      downKeys: new Set(['KeyW']),
      upKeys: new Set(['KeyQ']),
      pressedKeys: new Set(['Space']),
      buttons: [true, false, false],
      pressedButtons: [true, false, false],
      movementX: 5,
      movementY: -3,
      mouseX: 100,
      mouseY: 200,
      wheelDelta: 1,
      focused: true,
      pointerLocked: true,
    };
    const second: InputBackendSample = {
      downKeys: new Set(['KeyW', 'KeyD']),
      upKeys: new Set(['KeyE']),
      pressedKeys: new Set(['KeyD']),
      buttons: [true, false, false],
      movementX: 7,
      movementY: 2,
      mouseX: 107,
      mouseY: 202,
      wheelDelta: 1,
      focused: true,
      pointerLocked: true,
    };

    const merged = mergeInputSamples(first, second);
    expect([...merged.downKeys]).toEqual(['KeyW', 'KeyD']);
    expect([...merged.upKeys]).toEqual(['KeyQ', 'KeyE']);
    expect([...(merged.pressedKeys ?? [])]).toEqual(['Space', 'KeyD']);
    expect(merged.pressedButtons).toEqual([true, false, false]);
    expect(merged.movementX).toBe(12);
    expect(merged.movementY).toBe(-1);
    expect(merged.wheelDelta).toBe(2);

    const held = holdInputSampleForNextFrame(merged);
    expect([...held.downKeys]).toEqual(['KeyW', 'KeyD']);
    expect(held.upKeys.size).toBe(0);
    expect(held.pressedKeys).toBeUndefined();
    expect(held.pressedButtons).toBeUndefined();
    expect(held.movementX).toBe(0);
    expect(held.movementY).toBe(0);
    expect(held.wheelDelta).toBe(0);
    expect(held.mouseX).toBe(107);
    expect(held.pointerLocked).toBe(true);
  });

  it('advances FrameCreditLedger monotonically across autonomous completions and manual step renumbering', () => {
    const ledger = new FrameCreditLedger('auto-world');
    expect(
      ledger.completeAutonomous({
        kind: 'simulation-complete',
        worldIdentity: 'auto-world',
        frameId: 1,
        engineUpdateMs: 2,
        kernelWaitMs: 0,
        autonomous: true,
      }),
    ).toBe('accepted');
    expect(
      ledger.completeAutonomous({
        kind: 'simulation-complete',
        worldIdentity: 'auto-world',
        frameId: 1,
        engineUpdateMs: 2,
        kernelWaitMs: 0,
        autonomous: true,
      }),
    ).toBe('duplicate');
    expect(
      ledger.completeAutonomous({
        kind: 'simulation-complete',
        worldIdentity: 'stale-world',
        frameId: 2,
        engineUpdateMs: 2,
        kernelWaitMs: 0,
        autonomous: true,
      }),
    ).toBe('stale-world');

    const manual = ledger.issue(0.05, () => ({
      downKeys: new Set(),
      upKeys: new Set(),
      buttons: [false, false, false],
      movementX: 0,
      movementY: 0,
      wheelDelta: 0,
      focused: true,
      pointerLocked: false,
    }));
    expect(manual?.frameId).toBe(2);
    expect(
      ledger.complete({
        kind: 'simulation-complete',
        worldIdentity: 'auto-world',
        frameId: 2,
        resolvedFrameId: 4,
        engineUpdateMs: 1,
        kernelWaitMs: 0,
      }),
    ).toBe('accepted');
    ledger.advanceFloor(4);
    expect(ledger.inspect()).toMatchObject({ submitted: 4, completed: 4, inFlight: 0 });
  });
});

describe('HostController autonomous Worker pacing lifecycle', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    probes.sessionListeners.length = 0;
    probes.now = 0;
    probes.visible = true;
    probes.platformListeners.clear();
    probes.sessionDispose.mockResolvedValue(ok(undefined));
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('defaults to baseline host-driven rAF pacing when autonomousPacing is omitted', async () => {
    const hostRafs: FrameRequestCallback[] = [];
    vi.stubGlobal(
      'requestAnimationFrame',
      vi.fn((cb: FrameRequestCallback) => hostRafs.push(cb)),
    );
    vi.stubGlobal('cancelAnimationFrame', vi.fn());

    const created = await createWorkerExecutionApp({
      canvas: makeCanvas(),
      syncCanvas: (_canvas, display) => ({
        width: display?.drawingWidth ?? 1280,
        height: display?.drawingHeight ?? 720,
      }),
      appOptions: {
        execution: { bootstrap: 'https://example.test/game.js' },
      },
      capabilities,
      selection: workerSelection({ render: true, kernels: false }),
    });
    const app = created.unwrap();
    try {
      app.start().unwrap();
      expect(
        probes.sessionPost.mock.calls.filter(([msg]) => msg.kind === 'autonomous-pacing'),
      ).toHaveLength(0);
      expect(hostRafs).toHaveLength(1);

      probes.now = 16;
      hostRafs.shift()?.(16);
      expect(probes.sessionPost).toHaveBeenCalledWith(
        expect.objectContaining({
          kind: 'frame',
          worldIdentity: 'auto-world',
          frameId: 1,
        }),
      );
      expect(
        probes.sessionPost.mock.calls.filter(([msg]) => msg.kind === 'autonomous-pacing'),
      ).toHaveLength(0);
    } finally {
      await app.dispose();
    }
  });

  it('activates autonomous pacing via appOptions.execution.autonomousPacing opt-in', async () => {
    const hostRafs: FrameRequestCallback[] = [];
    vi.stubGlobal(
      'requestAnimationFrame',
      vi.fn((cb: FrameRequestCallback) => hostRafs.push(cb)),
    );
    vi.stubGlobal('cancelAnimationFrame', vi.fn());

    const created = await createWorkerExecutionApp({
      canvas: makeCanvas(),
      syncCanvas: (_canvas, display) => ({
        width: display?.drawingWidth ?? 1280,
        height: display?.drawingHeight ?? 720,
      }),
      appOptions: {
        execution: { bootstrap: 'https://example.test/game.js', autonomousPacing: true },
      },
      capabilities,
      selection: workerSelection({ render: true, kernels: false }),
    });
    const app = created.unwrap();
    try {
      app.start().unwrap();
      expect(probes.sessionPost).toHaveBeenCalledWith(
        expect.objectContaining({
          kind: 'autonomous-pacing',
          active: true,
          worldIdentity: 'auto-world',
        }),
      );
      expect(probes.sessionPost.mock.calls.filter(([msg]) => msg.kind === 'frame')).toHaveLength(0);
    } finally {
      await app.dispose();
    }
  });

  it('activates autonomous pacing when explicitly opted in, progresses frames while Host rAF is stalled, and handles resize/pause/step/resume/visibility/render-lost', async () => {
    const hostRafs: FrameRequestCallback[] = [];
    vi.stubGlobal(
      'requestAnimationFrame',
      vi.fn((cb: FrameRequestCallback) => hostRafs.push(cb)),
    );
    vi.stubGlobal('cancelAnimationFrame', vi.fn());

    const created = await createWorkerExecutionApp({
      canvas: makeCanvas(),
      syncCanvas: (_canvas, display) => ({
        width: display?.drawingWidth ?? 1280,
        height: display?.drawingHeight ?? 720,
      }),
      appOptions: {
        execution: { bootstrap: 'https://example.test/game.js' },
      },
      capabilities,
      selection: workerSelection({ render: true, kernels: false }),
      autonomousPacing: true,
    });
    const app = created.unwrap();
    const emit = probes.sessionListeners[0];
    if (emit === undefined) throw new Error('missing session listener');

    try {
      app.start().unwrap();
      expect(probes.sessionPost).toHaveBeenCalledWith(
        expect.objectContaining({
          kind: 'autonomous-pacing',
          active: true,
          worldIdentity: 'auto-world',
          startFrameId: 0,
          canvasWidth: 1280,
          canvasHeight: 720,
        }),
      );
      // Host does NOT send per-frame `kind: 'frame'` messages in autonomous mode.
      expect(probes.sessionPost.mock.calls.filter(([msg]) => msg.kind === 'frame')).toHaveLength(0);

      // Even with NO Host rAF callbacks firing (simulating main-thread UI/GC stall),
      // autonomous Worker frames advance telemetry, audio intents, and render progress!
      emit({
        kind: 'simulation-complete',
        worldIdentity: 'auto-world',
        frameId: 1,
        engineUpdateMs: 1.5,
        kernelWaitMs: 0,
        autonomous: true,
        rendered: true,
        frameIntervalMs: 16.6,
        audioIntents: [{ kind: 'set-bus-volume', bus: 'sfx', volume: 0.5 }],
      });
      emit({
        kind: 'render-submitted',
        epoch: 1,
        frame: {
          kind: 'frame-submitted',
          worldIdentity: 'auto-world',
          frameId: 1,
          deviceGeneration: 1,
          presentation: 'ready',
        },
      });
      emit({
        kind: 'render-complete',
        epoch: 1,
        frame: {
          kind: 'frame-complete',
          worldIdentity: 'auto-world',
          frameId: 1,
          deviceGeneration: 1,
          presentation: 'ready',
          engineUpdateMs: 1.5,
          kernelWaitMs: 0,
        },
      });
      expect(app.execution.report().frame).toMatchObject({
        submitted: 1,
        completed: 1,
        inFlight: 0,
      });
      expect(app.execution.report().render).toMatchObject({ submittedFrame: 1, completedFrame: 1 });
      expect(probes.audioConsume).toHaveBeenCalledTimes(1);
      expect(probes.browserSubmitted).toHaveBeenCalledTimes(1);
      expect(probes.browserCompleted).toHaveBeenCalledTimes(1);

      // Async display resize pushes host-state immediately.
      for (const listener of probes.platformListeners)
        listener({
          kind: 'display',
          display: { ...probes.display, drawingWidth: 1920, drawingHeight: 1080 },
        });
      expect(probes.sessionPost).toHaveBeenLastCalledWith({
        kind: 'host-state',
        worldIdentity: 'auto-world',
        canvasWidth: 1920,
        canvasHeight: 1080,
      });

      // Frame rate limit forwards asynchronously.
      app.execution.setFrameRateLimit(60);
      expect(probes.sessionPost).toHaveBeenLastCalledWith({
        kind: 'host-state',
        worldIdentity: 'auto-world',
        frameRateLimit: 60,
      });

      // Pause stops autonomous pacing (with stopId barrier) and allows manual stepFrame, even if a late autonomous frame races.
      app.pause().unwrap();
      expect(probes.sessionPost).toHaveBeenLastCalledWith({
        kind: 'autonomous-pacing',
        active: false,
        worldIdentity: 'auto-world',
        stopId: 1,
      });
      expect(app.execution.report().frame.inFlight).toBe(1);
      emit({ kind: 'autonomous-pacing-stopped', worldIdentity: 'auto-world', stopId: 1 });
      expect(app.execution.report().frame.inFlight).toBe(0);
      app.stepFrame(0.05).unwrap();
      const stepped = probes.sessionPost.mock.calls.at(-1)?.[0];
      expect(stepped).toMatchObject({ kind: 'frame', frameId: 2, deltaSeconds: 0.05 });

      // Late autonomous frame 2 arriving while manual stepFrame 2 is in flight must not release manual credit.
      emit({
        kind: 'simulation-complete',
        worldIdentity: 'auto-world',
        frameId: 2,
        engineUpdateMs: 1,
        kernelWaitMs: 0,
        autonomous: true,
        rendered: true,
      });
      expect(app.execution.report().frame.inFlight).toBe(1);

      // Manual step completion resolves credit and advances floor to renumbered render frameId 3.
      emit({
        kind: 'simulation-complete',
        worldIdentity: 'auto-world',
        frameId: 2,
        resolvedFrameId: 3,
        engineUpdateMs: 1,
        kernelWaitMs: 0,
      });
      expect(app.execution.report().frame).toMatchObject({
        submitted: 3,
        completed: 3,
        inFlight: 0,
      });

      // Resume restarts autonomous pacing from frame floor 3 with temporalReset.
      app.resume().unwrap();
      expect(probes.sessionPost).toHaveBeenLastCalledWith(
        expect.objectContaining({
          kind: 'autonomous-pacing',
          active: true,
          startFrameId: 3,
          temporalReset: true,
          frameRateLimit: 60,
        }),
      );

      // Simulation-only autonomous ticks (when Render Worker is at capacity) advance completed frames
      // without growing highWater beyond renderPipelineCapacity.
      emit({
        kind: 'simulation-complete',
        worldIdentity: 'auto-world',
        frameId: 4,
        engineUpdateMs: 1,
        kernelWaitMs: 0,
        autonomous: true,
        rendered: true,
      });
      emit({
        kind: 'simulation-complete',
        worldIdentity: 'auto-world',
        frameId: 5,
        engineUpdateMs: 1,
        kernelWaitMs: 0,
        autonomous: true,
        rendered: false,
      });
      expect(app.execution.report().frame).toMatchObject({
        submitted: 5,
        completed: 5,
        highWater: 2,
      });

      // Visibility hidden disables autonomous pacing; visible re-enables with temporalReset.
      probes.visible = false;
      for (const listener of probes.platformListeners)
        listener({ kind: 'visibility', visible: false });
      expect(probes.sessionPost).toHaveBeenLastCalledWith({
        kind: 'autonomous-pacing',
        active: false,
        worldIdentity: 'auto-world',
        stopId: 2,
      });
      probes.visible = true;
      for (const listener of probes.platformListeners)
        listener({ kind: 'visibility', visible: true });
      expect(probes.sessionPost).toHaveBeenLastCalledWith(
        expect.objectContaining({
          kind: 'autonomous-pacing',
          active: true,
          temporalReset: true,
        }),
      );

      // Render loss pauses autonomous pacing while rebuilding; render-ready resumes it.
      emit({ kind: 'render-lost', epoch: 2, detail: 'gpu-lost' });
      expect(probes.sessionPost).toHaveBeenCalledWith({
        kind: 'autonomous-pacing',
        active: false,
        worldIdentity: 'auto-world',
        stopId: 3,
      });
      emit({ kind: 'render-ready', epoch: 2 });
      expect(probes.sessionPost).toHaveBeenLastCalledWith(
        expect.objectContaining({
          kind: 'autonomous-pacing',
          active: true,
          temporalReset: true,
        }),
      );
    } finally {
      await app.dispose();
    }
    expect(probes.sessionDispose).toHaveBeenCalledTimes(1);
  });
});
