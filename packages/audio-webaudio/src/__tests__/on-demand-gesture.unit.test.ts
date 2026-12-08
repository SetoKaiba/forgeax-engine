import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createHostAudioConsumer } from '../host-audio-consumer';
import { WebAudioEngine } from '../web-audio-engine';

function makeMockAudioContext() {
  const ctx = {
    state: 'suspended' as AudioContextState,
    currentTime: 0,
    destination: { connect: vi.fn(), disconnect: vi.fn() },
    listener: {
      positionX: { value: 0 },
      positionY: { value: 0 },
      positionZ: { value: 0 },
      forwardX: { value: 0 },
      forwardY: { value: 0 },
      forwardZ: { value: -1 },
      upX: { value: 0 },
      upY: { value: 1 },
      upZ: { value: 0 },
    },
    createGain: vi.fn(() => ({
      gain: {
        value: 1,
        cancelScheduledValues: vi.fn(),
        setValueAtTime: vi.fn(),
        linearRampToValueAtTime: vi.fn(),
      },
      connect: vi.fn(),
      disconnect: vi.fn(),
    })),
    decodeAudioData: vi.fn(async () => ({ duration: 1, length: 44100, numberOfChannels: 1 })),
    resume: vi.fn(async () => {
      ctx.state = 'running';
    }),
    close: vi.fn(async () => {
      ctx.state = 'closed';
    }),
  };
  return ctx;
}

describe('WebAudioEngine gestureUnlock modes', () => {
  let listeners: Map<string, Set<() => void>>;
  let ctorSpy: ReturnType<typeof vi.fn>;
  let originalDocument: typeof globalThis.document;
  let originalAudioContext: typeof globalThis.AudioContext;

  const dispatchGesture = (type: 'click' | 'keydown' | 'touchstart'): void => {
    const callbacks = [...(listeners.get(type) ?? [])];
    listeners.get(type)?.clear();
    for (const callback of callbacks) callback();
  };

  beforeEach(() => {
    listeners = new Map();
    originalDocument = globalThis.document;
    originalAudioContext = globalThis.AudioContext;
    (globalThis as unknown as { document: unknown }).document = {
      addEventListener: vi.fn((event: string, handler: () => void) => {
        const group = listeners.get(event) ?? new Set();
        group.add(handler);
        listeners.set(event, group);
      }),
      removeEventListener: vi.fn((event: string, handler: () => void) => {
        listeners.get(event)?.delete(handler);
      }),
    };
    ctorSpy = vi.fn().mockImplementation(function AudioContextMock() {
      return makeMockAudioContext();
    });
    globalThis.AudioContext = ctorSpy as unknown as typeof AudioContext;
  });

  afterEach(() => {
    (globalThis as unknown as { document: unknown }).document = originalDocument;
    globalThis.AudioContext = originalAudioContext;
  });

  it('defaults to eager gesture unlock in constructor for backward compatibility', async () => {
    const engine = new WebAudioEngine();
    try {
      expect(listeners.get('click')?.size).toBe(1);
      expect(listeners.get('keydown')?.size).toBe(1);
      expect(listeners.get('touchstart')?.size).toBe(1);
      expect(ctorSpy).not.toHaveBeenCalled();

      dispatchGesture('click');
      await Promise.resolve();
      expect(ctorSpy).toHaveBeenCalledTimes(1);
      expect(engine.getState().contextState).toBe('running');
    } finally {
      engine.destroy();
    }
  });

  it('never registers gesture listeners or creates AudioContext for zero-audio on-demand engines', async () => {
    const engine = new WebAudioEngine({ gestureUnlock: 'on-demand' });
    try {
      expect(listeners.size).toBe(0);
      expect(engine.getState().contextState).toBe('suspended');
      expect(engine.getActiveSourceCount()).toBe(0);
      expect(engine.getOutputDevice()).toBeNull();
      engine.setStreamBudget(1024, () => 0);
      engine.stop(99);

      dispatchGesture('click');
      dispatchGesture('keydown');
      dispatchGesture('touchstart');
      await Promise.resolve();

      expect(listeners.size).toBe(0);
      expect(ctorSpy).not.toHaveBeenCalled();
    } finally {
      engine.destroy();
    }
  });

  it('arms gesture unlock lazily once an actual audio operation arrives in on-demand mode', async () => {
    const engine = new WebAudioEngine({ gestureUnlock: 'on-demand' });
    try {
      expect(listeners.size).toBe(0);

      engine.setBusVolume('sfx', 0.5);
      expect(listeners.get('click')?.size).toBe(1);
      expect(listeners.get('keydown')?.size).toBe(1);
      expect(listeners.get('touchstart')?.size).toBe(1);
      expect(ctorSpy).not.toHaveBeenCalled();

      dispatchGesture('click');
      await Promise.resolve();
      expect(ctorSpy).toHaveBeenCalledTimes(1);
      expect(engine.getState().contextState).toBe('running');
    } finally {
      engine.destroy();
    }
  });

  it('arms gesture unlock on configureBuses, setListenerPose and decode in on-demand mode', async () => {
    const busEngine = new WebAudioEngine({ gestureUnlock: 'on-demand' });
    const listenerEngine = new WebAudioEngine({ gestureUnlock: 'on-demand' });
    const decodeEngine = new WebAudioEngine({ gestureUnlock: 'on-demand' });
    try {
      expect(listeners.size).toBe(0);

      busEngine.configureBuses([{ id: 'master', parent: null }]).unwrap();
      expect(listeners.get('click')?.size).toBe(1);

      listenerEngine.setListenerPose({
        positionX: 0,
        positionY: 0,
        positionZ: 0,
        forwardX: 0,
        forwardY: 0,
        forwardZ: -1,
        upX: 0,
        upY: 1,
        upZ: 0,
      });
      expect(ctorSpy).toHaveBeenCalledTimes(1);
      expect(listeners.get('click')?.size).toBe(2);

      await decodeEngine.decode(new Uint8Array([1, 2, 3, 4]));
      expect(ctorSpy).toHaveBeenCalledTimes(2);
      expect(listeners.get('click')?.size).toBe(3);
    } finally {
      busEngine.destroy();
      listenerEngine.destroy();
      decodeEngine.destroy();
    }
  });

  it('default createHostAudioConsumer uses eager gesture unlock matching baseline', async () => {
    const consumer = createHostAudioConsumer();
    try {
      expect(consumer.state().contextState).toBe('suspended');
      expect(listeners.get('click')?.size).toBe(1);
      expect(listeners.get('keydown')?.size).toBe(1);
      expect(listeners.get('touchstart')?.size).toBe(1);
      expect(ctorSpy).not.toHaveBeenCalled();

      dispatchGesture('click');
      await Promise.resolve();
      expect(ctorSpy).toHaveBeenCalledTimes(1);
      expect(consumer.state().contextState).toBe('running');
    } finally {
      consumer.dispose();
    }
  });

  it('opt-in createHostAudioConsumer with gestureUnlock on-demand stays idle until intents arrive', async () => {
    const consumer = createHostAudioConsumer(undefined, { gestureUnlock: 'on-demand' });
    try {
      expect(consumer.state().contextState).toBe('suspended');
      expect(listeners.size).toBe(0);
      dispatchGesture('click');
      await Promise.resolve();
      expect(ctorSpy).not.toHaveBeenCalled();

      consumer.consume({ kind: 'set-bus-volume', bus: 'music', volume: 0.75 });
      expect(listeners.get('click')?.size).toBe(1);
      dispatchGesture('click');
      await Promise.resolve();
      expect(ctorSpy).toHaveBeenCalledTimes(1);
      expect(consumer.state().contextState).toBe('running');
    } finally {
      consumer.dispose();
    }
  });
});
