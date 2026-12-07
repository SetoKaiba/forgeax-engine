import type { InputBackendSample } from '@forgeax/engine-input';
import { createFramePacer } from '../internal/frame-pacer';

/** Private native frame leases share the existing Engine-to-Host channel. */
export type FrameNotice =
  | { readonly kind: 'native-frame-ready'; readonly supported: boolean }
  | { readonly kind: 'native-frame'; readonly id: number };
export type FrameRequest = { readonly kind: 'native-frame-request'; readonly id: number };
type FramePort = { postMessage(message: FrameRequest): void };

/** Host owns one future demand; a replaced port cannot fulfil its successor. */
export class WorkerFrameSource {
  private port: FramePort | undefined;
  private supported = false;
  private sequence = 0;
  private pending: { id: number; callback: () => void; unavailable: () => void } | undefined;

  connect(port: FramePort | undefined): void {
    const pending = this.pending;
    this.pending = undefined;
    this.port = port;
    this.supported = false;
    pending?.unavailable();
  }

  receive(port: FramePort, notice: FrameNotice): void {
    if (port !== this.port) return;
    if (notice.kind === 'native-frame-ready') {
      this.supported = notice.supported;
      if (!notice.supported) {
        const pending = this.pending;
        this.pending = undefined;
        pending?.unavailable();
      }
    } else if (this.pending?.id === notice.id) {
      const pending = this.pending;
      this.pending = undefined;
      pending.callback();
    }
  }

  request(callback: () => void, unavailable: () => void): (() => void) | undefined {
    const port = this.port;
    if (!this.supported || port === undefined) return undefined;
    if (this.pending !== undefined) throw new Error('A native frame lease is already pending');
    const id = ++this.sequence;
    this.pending = { id, callback, unavailable };
    try {
      port.postMessage({ kind: 'native-frame-request', id } satisfies FrameRequest);
    } catch {
      this.pending = undefined;
      this.supported = false;
      return undefined;
    }
    return () => {
      if (this.pending?.id !== id) return;
      this.pending = undefined;
      try {
        port.postMessage({ kind: 'native-frame-request', id: -id } satisfies FrameRequest);
      } catch {
        this.supported = false;
      }
    };
  }
}

/** Uses this Engine Worker's native rAF, without a heartbeat or another Worker. */
export function createWorkerFrameResponder(
  port: { postMessage(message: FrameNotice): void },
  native: Pick<typeof globalThis, 'requestAnimationFrame' | 'cancelAnimationFrame'> = globalThis,
) {
  let pending: { id: number; token: number } | undefined;
  const cancel = (): void => {
    if (pending === undefined) return;
    native.cancelAnimationFrame(pending.token);
    pending = undefined;
  };
  const supported =
    typeof native.requestAnimationFrame === 'function' &&
    typeof native.cancelAnimationFrame === 'function';
  const receive = (data: FrameRequest): void => {
    if (data.kind !== 'native-frame-request' || !supported) return;
    const id = data.id;
    if (id < 0) {
      if (pending?.id === -id) cancel();
      return;
    }
    cancel();
    try {
      const token = native.requestAnimationFrame(() => {
        if (pending?.id !== id) return;
        pending = undefined;
        port.postMessage({ kind: 'native-frame', id } satisfies FrameNotice);
      });
      pending = { id, token };
    } catch {
      port.postMessage({ kind: 'native-frame-ready', supported: false } satisfies FrameNotice);
    }
  };
  port.postMessage({ kind: 'native-frame-ready', supported } satisfies FrameNotice);
  return {
    receive,
    dispose(): void {
      cancel();
      port.postMessage({ kind: 'native-frame-ready', supported: false } satisfies FrameNotice);
    },
  };
}

const EMPTY_STRING_SET: ReadonlySet<string> = new Set();

function mergeStringSets(
  left: ReadonlySet<string> | undefined,
  right: ReadonlySet<string> | undefined,
): ReadonlySet<string> | undefined {
  if (left === undefined || left.size === 0) return right;
  if (right === undefined || right.size === 0) return left;
  const merged = new Set(left);
  for (const value of right) merged.add(value);
  return merged;
}

function mergeButtonEdges(
  left: readonly [boolean, boolean, boolean] | undefined,
  right: readonly [boolean, boolean, boolean] | undefined,
): readonly [boolean, boolean, boolean] | undefined {
  if (left === undefined) return right;
  if (right === undefined) return left;
  return [left[0] || right[0], left[1] || right[1], left[2] || right[2]];
}

function concatOptional<T>(
  left: readonly T[] | undefined,
  right: readonly T[] | undefined,
): readonly T[] | undefined {
  if (left === undefined || left.length === 0) return right;
  if (right === undefined || right.length === 0) return left;
  return [...left, ...right];
}

/** Coalesce multiple asynchronous Host samples arriving before one Worker frame tick. */
export function mergeInputSamples(
  pending: InputBackendSample | undefined,
  incoming: InputBackendSample,
): InputBackendSample {
  if (pending === undefined) return incoming;
  const upKeys = mergeStringSets(pending.upKeys, incoming.upKeys) ?? EMPTY_STRING_SET;
  const upCodes = mergeStringSets(pending.upCodes, incoming.upCodes);
  const pressedKeys = mergeStringSets(pending.pressedKeys, incoming.pressedKeys);
  const pressedCodes = mergeStringSets(pending.pressedCodes, incoming.pressedCodes);
  const pressedButtons = mergeButtonEdges(pending.pressedButtons, incoming.pressedButtons);
  const releasedButtons = mergeButtonEdges(pending.releasedButtons, incoming.releasedButtons);
  const pointerEvents = concatOptional(pending.pointerEvents, incoming.pointerEvents);
  const gestureEvents = concatOptional(pending.gestureEvents, incoming.gestureEvents);
  const feedbackResults = concatOptional(pending.feedbackResults, incoming.feedbackResults);
  const feedbackLostResults =
    pending.feedbackLostResults !== undefined || incoming.feedbackLostResults !== undefined
      ? (pending.feedbackLostResults ?? 0) + (incoming.feedbackLostResults ?? 0)
      : undefined;
  return {
    ...incoming,
    upKeys,
    ...(upCodes === undefined ? {} : { upCodes }),
    ...(pressedKeys === undefined ? {} : { pressedKeys }),
    ...(pressedCodes === undefined ? {} : { pressedCodes }),
    ...(pressedButtons === undefined ? {} : { pressedButtons }),
    ...(releasedButtons === undefined ? {} : { releasedButtons }),
    movementX: pending.movementX + incoming.movementX,
    movementY: pending.movementY + incoming.movementY,
    wheelDelta: pending.wheelDelta + incoming.wheelDelta,
    ...(pending.focusReset || incoming.focusReset ? { focusReset: true } : {}),
    ...(pointerEvents === undefined ? {} : { pointerEvents }),
    ...(gestureEvents === undefined ? {} : { gestureEvents }),
    ...(feedbackResults === undefined ? {} : { feedbackResults }),
    ...(feedbackLostResults === undefined ? {} : { feedbackLostResults }),
  };
}

/**
 * Retain continuous level states (held keys, mouse buttons, pointer position) across
 * autonomous frames while draining one-shot edges and per-frame pointer/wheel deltas.
 */
export function holdInputSampleForNextFrame(sample: InputBackendSample): InputBackendSample {
  return {
    downKeys: sample.downKeys,
    upKeys: EMPTY_STRING_SET,
    ...(sample.downCodes === undefined ? {} : { downCodes: sample.downCodes }),
    buttons: sample.buttons,
    movementX: 0,
    movementY: 0,
    ...(sample.mouseX === undefined ? {} : { mouseX: sample.mouseX }),
    ...(sample.mouseY === undefined ? {} : { mouseY: sample.mouseY }),
    wheelDelta: 0,
    focused: sample.focused,
    ...(sample.gamepads === undefined ? {} : { gamepads: sample.gamepads }),
    ...(sample.capabilities === undefined ? {} : { capabilities: sample.capabilities }),
    ...(sample.pointers === undefined ? {} : { pointers: sample.pointers }),
    ...(sample.virtualAxes === undefined ? {} : { virtualAxes: sample.virtualAxes }),
    ...(sample.gestures === undefined ? {} : { gestures: sample.gestures }),
    pointerLocked: sample.pointerLocked,
  };
}

export interface AutonomousTick {
  readonly deltaSeconds: number;
  readonly sampleTimeSeconds: number;
  readonly frameIntervalMs: number;
  readonly temporalReset: boolean;
}

/**
 * Drives Engine Worker frames directly from Worker native `requestAnimationFrame`
 * so main-thread UI/GC pauses do not stall 3D simulation or Render Worker submission.
 */
export class AutonomousWorkerPacer {
  private active = false;
  private running = false;
  private token: number | undefined;
  private lastTimestamp: number | undefined;
  private temporalReset = false;
  private generation = 0;
  private readonly pacer = createFramePacer();

  constructor(
    private readonly onTick: (tick: AutonomousTick) => Promise<boolean> | boolean,
    private readonly native: Pick<
      typeof globalThis,
      'requestAnimationFrame' | 'cancelAnimationFrame'
    > = globalThis,
    private readonly now: () => number = () => performance.now(),
  ) {}

  get isActive(): boolean {
    return this.active;
  }

  get supported(): boolean {
    return (
      typeof this.native.requestAnimationFrame === 'function' &&
      typeof this.native.cancelAnimationFrame === 'function'
    );
  }

  setFrameRateLimit(framesPerSecond: number | null): void {
    this.pacer.setLimit(framesPerSecond);
  }

  start(
    options: { readonly temporalReset?: boolean; readonly frameRateLimit?: number | null } = {},
  ): boolean {
    if (!this.supported) return false;
    if (options.frameRateLimit !== undefined) this.pacer.setLimit(options.frameRateLimit);
    if (options.temporalReset) this.temporalReset = true;
    if (this.active) return true;
    this.active = true;
    this.lastTimestamp = undefined;
    this.schedule();
    return true;
  }

  stop(): void {
    this.generation += 1;
    this.active = false;
    this.lastTimestamp = undefined;
    this.cancel();
  }

  dispose(): void {
    this.stop();
  }

  private cancel(): void {
    if (this.token === undefined) return;
    this.native.cancelAnimationFrame(this.token);
    this.token = undefined;
  }

  private schedule(): void {
    if (!this.active || this.running || this.token !== undefined) return;
    const generation = this.generation;
    try {
      this.token = this.native.requestAnimationFrame((rafTime) => {
        if (this.generation !== generation) return;
        this.token = undefined;
        void this.handleFrame(rafTime, generation);
      });
    } catch {
      this.active = false;
    }
  }

  private async handleFrame(rafTime: number, generation: number): Promise<void> {
    if (!this.active || this.running || this.generation !== generation) return;
    const timestamp = Number.isFinite(rafTime) && rafTime >= 0 ? rafTime : this.now();
    if (!this.pacer.due(timestamp)) {
      this.schedule();
      return;
    }
    const previous = this.lastTimestamp;
    const deltaMs = previous === undefined ? 0 : Math.max(0, timestamp - previous);
    this.lastTimestamp = timestamp;
    this.pacer.admitted(timestamp);
    const reset = this.temporalReset;
    this.running = true;
    try {
      const rendered = await this.onTick({
        deltaSeconds: deltaMs / 1_000,
        sampleTimeSeconds: timestamp / 1_000,
        frameIntervalMs: deltaMs,
        temporalReset: reset,
      });
      if (rendered && reset && this.generation === generation) this.temporalReset = false;
    } finally {
      this.running = false;
      if (this.active && this.generation === generation) this.schedule();
    }
  }
}
