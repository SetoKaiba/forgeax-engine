// Host-owned native audio: one Context, accepted bus graph, bounded sources and generation fencing.

import {
  type AcousticEnvironment,
  type AcousticRoutes,
  type AudioBus,
  AudioError,
  type AudioListenerPose,
  type AudioPlayOptions,
  type AudioSourcePose,
  type AudioState,
  acousticFailure,
  type BusName,
  DEFAULT_AUDIO_BUSES,
  validAudioStream,
  validateAcousticRoutes,
} from '@forgeax/engine-audio';
import { mat4, vec3 } from '@forgeax/engine-math';
import { type AudioClipAsset, err, ok, type Result } from '@forgeax/engine-types';
import { BusGraph } from './bus-graph';
import type { MusicOutput } from './music-transport';
import {
  type AudioStreamState,
  type PcmStreamFetcher,
  PcmStreamPlayer,
  StreamBudget,
} from './pcm-stream-player';

const GESTURE_EVENTS = ['click', 'keydown', 'touchstart'] as const;
const GAIN_TRANSITION_SECONDS = 0.01;
const LISTENER_KEYS = [
  'positionX',
  'positionY',
  'positionZ',
  'forwardX',
  'forwardY',
  'forwardZ',
  'upX',
  'upY',
  'upZ',
] as const;

const isPos = (v: number) => Number.isFinite(v) && v > 0;
const isNonNeg = (v: number) => Number.isFinite(v) && v >= 0;
const inRange = (v: number, max: number) => Number.isFinite(v) && v >= 0 && v <= max;

function rampParam(
  param: AudioParam,
  now: number,
  from: number,
  to: number,
  immediate = false,
): void {
  param.cancelScheduledValues(now);
  param.setValueAtTime(from, now);
  if (!immediate) param.linearRampToValueAtTime(to, now + GAIN_TRANSITION_SECONDS);
}

interface RouteNode {
  readonly node: GainNode;
  from: number;
  to: number;
  start: number;
}

class SourceBusRoutes {
  private readonly nodes = new Map<string, RouteNode>();
  private automatic: AcousticRoutes = { fallback: 1, buses: [] };
  constructor(
    private readonly context: BaseAudioContext,
    private readonly output: AudioNode,
    private base: string,
    private readonly input: (bus: string) => GainNode | undefined,
  ) {}
  get busIds(): string[] {
    return [...this.nodes.keys()];
  }
  private ramp(route: RouteNode, value: number, initial: boolean): void {
    const now = this.context.currentTime;
    const t = Math.max(0, Math.min(1, (now - route.start) / GAIN_TRANSITION_SECONDS));
    const from = initial ? value : route.from + (route.to - route.from) * t;
    rampParam(route.node.gain, now, from, value, initial);
    route.from = from;
    route.to = value;
    route.start = now;
  }
  update(automatic: AcousticRoutes, base = this.base, initial = false): Result<void, AudioError> {
    const checked = validateAcousticRoutes(automatic);
    if (!checked.ok) return checked;
    const targets = new Map<string, number>([[base, automatic.fallback]]);
    for (const r of automatic.buses) targets.set(r.bus, (targets.get(r.bus) ?? 0) + r.gain);
    for (const id of targets.keys())
      if (!this.input(id)) return acousticFailure('source region references an unconfigured bus');
    const added: string[] = [];
    try {
      for (const id of targets.keys()) {
        if (this.nodes.has(id)) continue;
        const node = this.context.createGain();
        node.gain.value = 0;
        this.nodes.set(id, { node, from: 0, to: 0, start: this.context.currentTime });
        added.push(id);
        this.output.connect(node);
        const target = this.input(id);
        if (!target) throw new Error('configured acoustic bus disappeared');
        node.connect(target);
      }
    } catch (cause) {
      for (const id of added) {
        const route = this.nodes.get(id);
        if (route) {
          this.output.disconnect(route.node);
          route.node.disconnect();
          this.nodes.delete(id);
        }
      }
      return acousticFailure(`source route connection failed: ${String(cause)}`);
    }
    for (const [id, route] of this.nodes) this.ramp(route, targets.get(id) ?? 0, initial);
    this.base = base;
    this.automatic = structuredClone(automatic);
    return ok(undefined);
  }
  setBase(bus: string): Result<void, AudioError> {
    return this.update(this.automatic, bus);
  }
  reconnect(input: (id: string) => GainNode | undefined): void {
    for (const [id, route] of this.nodes) {
      const next = input(id);
      if (!next) throw new Error('retained acoustic bus missing from candidate');
      route.node.disconnect();
      route.node.connect(next);
    }
  }
  dispose(): void {
    for (const route of this.nodes.values()) {
      this.output.disconnect(route.node);
      route.node.disconnect();
    }
    this.nodes.clear();
  }
}

interface ActiveSource {
  routes?: SourceBusRoutes;
  sourceKey: string | undefined;
  bus: string;
  node: AudioBufferSourceNode | undefined;
  buffer: AudioBuffer | undefined;
  stream: PcmStreamPlayer | undefined;
  loop: boolean;
  playbackRate: number;
  volume: number;
  offset: number;
  startedAt: number;
  filters: readonly AudioNode[];
  analyser: AnalyserNode | undefined;
  sourceGain: GainNode;
  panner: PannerNode | undefined;
}

const isCoreSourceNode = (s: ActiveSource, node: AudioNode): boolean =>
  node === s.sourceGain || node === s.panner || node === s.node || node === s.analyser;

export interface AudioOutputDevice {
  readonly id: string;
  readonly label: string;
}

interface OutputContext extends BaseAudioContext {
  readonly sinkId: string | { readonly type: 'none' };
  setSinkId(id: string): Promise<void>;
}

const errMsg = (cause: unknown) => (cause instanceof Error ? cause.message : String(cause));

function outputError(reason: string) {
  return err(
    AudioError.fromDetail(
      'an available Host audio output device',
      { code: 'control-failed', reason },
      'refresh the device list and select an available output',
    ),
  );
}

function busNotFoundError(attemptedBus: string, hint: string): AudioError {
  return AudioError.fromDetail('an accepted bus ID', { code: 'bus-not-found', attemptedBus }, hint);
}

async function outputClockResumed(context: BaseAudioContext): Promise<boolean> {
  const position = context.currentTime;
  const deadline = performance.now() + 750;
  // Native sink setup can complete before the replacement device renders its graph.
  while (context.state !== 'closed' && performance.now() < deadline) {
    await new Promise<void>((resolve) => setTimeout(resolve, 20));
    if (context.currentTime >= position + 0.05) return true;
  }
  return false;
}

function clipPosition(position: number, loop: boolean, duration: number): number {
  return loop && duration > 0 ? position % duration : Math.min(position, duration);
}

type ContextFactory = () => BaseAudioContext | Result<BaseAudioContext, AudioError>;

export class WebAudioEngine {
  reportError(error: AudioError): void {
    if (!this.closed) this.lastError = error;
  }
  private ctx: BaseAudioContext | undefined;
  private readonly contextFactory: ContextFactory | undefined;
  private contextFailure: AudioError | undefined;
  private readonly ownsContext: boolean;
  private gestureArmed: boolean;
  private readonly fetchStream: PcmStreamFetcher | undefined;
  private readonly enumerateOutputs: (() => Promise<readonly AudioOutputDevice[]>) | undefined;
  private switchingOutput = false;
  private closed = false;
  private globalPlaybackRate = 1;
  private musicTap: GainNode | undefined;
  private readonly streamBudget = new StreamBudget();
  private readonly graph = new BusGraph(DEFAULT_AUDIO_BUSES);
  private readonly pendingClips = new Map<
    number,
    { sourceKey: string; options: AudioPlayOptions }
  >();
  private readonly sources = new Map<number, ActiveSource>();
  private gestureListening = false;
  private resumeInFlight: Promise<void> | undefined;
  private readonly gestureResumeHandler: () => void;
  private lastError: AudioError | null = null;
  private decodeErrorKey: string | undefined;

  constructor(
    options: {
      /** A factory can report permanent native unavailability for this Host lease. */
      readonly context?: BaseAudioContext | ContextFactory;
      /** Transfer responsibility for closing an injected online context. */
      readonly ownsContext?: boolean;
      /**
       * Controls when document gesture unlock listeners are registered.
       * `'eager'` (default) registers in the constructor; `'on-demand'` defers
       * registration until an actual audio operation arrives.
       */
      readonly gestureUnlock?: 'eager' | 'on-demand';
      /** Host package transport for verified PCM ranges. */
      readonly fetchStream?: PcmStreamFetcher;
      readonly enumerateOutputs?: () => Promise<readonly AudioOutputDevice[]>;
    } = {},
  ) {
    this.ctx = typeof options.context === 'function' ? undefined : options.context;
    this.contextFactory = typeof options.context === 'function' ? options.context : undefined;
    this.ownsContext = options.ownsContext ?? options.context === undefined;
    this.gestureArmed = (options.gestureUnlock ?? 'eager') === 'eager';
    this.fetchStream = options.fetchStream;
    this.enumerateOutputs = options.enumerateOutputs;
    // Lazy: AudioContext is NOT created here (D-3 / AC-01).
    // The gesture resume handler is a bound arrow so we can pass it
    // to addEventListener/removeEventListener with the same identity.
    this.gestureResumeHandler = () => {
      void this.tryResume();
    };
    if (this.gestureArmed) this.registerGestureListener();
  }

  /** The Host lists devices on demand so an unplugged sink can be removed by the caller. */
  async listOutputDevices(): Promise<Result<readonly AudioOutputDevice[], AudioError>> {
    if (!this.enumerateOutputs || this.closed)
      return outputError('output enumeration is unavailable');
    try {
      const outputs = await this.enumerateOutputs();
      return this.closed ? outputError('audio context is closed') : ok(outputs);
    } catch (cause) {
      return outputError(errMsg(cause));
    }
  }

  /** Null means the current context has no selectable physical sink. Empty ID is system default. */
  getOutputDevice(): string | null {
    if (this.closed) return null;
    const context = this.ctx as OutputContext | undefined;
    if (context === undefined) return this.enumerateOutputs === undefined ? null : '';
    return typeof context.sinkId === 'string' ? context.sinkId : null;
  }

  /** Switch the live context in place so its sources, spatial graph and playheads survive. */
  async setOutputDevice(id: string): Promise<Result<void, AudioError>> {
    if (!this.ownsContext || this.enumerateOutputs === undefined || this.retireClosedContext())
      return outputError('output switching requires a live Host audio context');
    if (this.switchingOutput) return outputError('an output switch is already pending');
    this.switchingOutput = true;
    try {
      const context = this.ensureContext() as OutputContext | undefined;
      if (typeof context?.setSinkId !== 'function')
        return outputError('output switching is unavailable');
      if (context.sinkId !== id) {
        const running = context.state === 'running';
        await context.setSinkId(id);
        if (running && !(await outputClockResumed(context)))
          return outputError('the selected audio output did not resume playback');
      }
      return this.closed ? outputError('audio context is closed') : ok(undefined);
    } catch (cause) {
      return outputError(errMsg(cause));
    } finally {
      this.switchingOutput = false;
    }
  }

  /**
   * Returns the Web Audio AudioListener for spatialization (D-2).
   * Triggers lazy ensureContext() on first access.
   * Returns undefined if the context could not be created or is closed.
   */
  get listener(): AudioListener | undefined {
    if (this.retireClosedContext()) return undefined;
    return this.ensureContext()?.listener;
  }

  setListenerPose(pose: AudioListenerPose): void {
    if (this.retireClosedContext()) return;
    const listener = this.ensureContext()?.listener;
    if (!listener) return;
    for (const key of LISTENER_KEYS) listener[key].value = pose[key];
  }

  private ensureContext(): BaseAudioContext | undefined {
    if (this.contextFailure) return undefined;
    const opened = this.ctx ?? (this.contextFactory ? this.contextFactory() : new AudioContext());
    if ('ok' in opened && !opened.ok) {
      this.contextFailure = opened.error;
      return undefined;
    }
    const ctx = 'ok' in opened ? opened.value : opened;
    this.graph.attach(ctx);
    this.ctx = ctx;
    this.gestureArmed = true;
    this.registerGestureListener(ctx);
    return ctx;
  }

  private activateGestureUnlock(): void {
    if (this.gestureArmed || this.closed) return;
    this.gestureArmed = true;
    this.registerGestureListener();
  }

  private registerGestureListener(ctx = this.ctx): void {
    if (
      !this.ownsContext ||
      !this.gestureArmed ||
      this.closed ||
      this.gestureListening ||
      typeof document === 'undefined' ||
      (ctx !== undefined && ctx.state !== 'suspended')
    )
      return;
    this.gestureListening = true;
    for (const event of GESTURE_EVENTS)
      document.addEventListener(event, this.gestureResumeHandler, { once: true });
  }

  private removeGestureListener(): void {
    if (!this.gestureListening) return;
    this.gestureListening = false;
    for (const event of GESTURE_EVENTS)
      document.removeEventListener(event, this.gestureResumeHandler);
  }

  private async tryResume(): Promise<void> {
    if (!this.ownsContext || this.closed) return;
    let ctx: BaseAudioContext | undefined;
    try {
      ctx = this.ensureContext();
    } catch (cause) {
      this.lastError = AudioError.fromDetail(
        'Host AudioContext creation during a gesture',
        { code: 'control-failed', reason: errMsg(cause) },
        'Inspect native audio availability and retry a user gesture.',
      );
      this.rearmGestureListener();
      return;
    }
    if (!ctx || ctx.state !== 'suspended') {
      this.removeGestureListener();
      return;
    }
    if (this.resumeInFlight !== undefined) return this.resumeInFlight;
    const attempt = (async () => {
      try {
        await (ctx as AudioContext).resume();
      } catch {
        // Inspect the real context state below so refusal remains recoverable.
      } finally {
        if (!this.closed && this.ctx === ctx) {
          if (ctx.state === 'suspended') {
            this.lastError = AudioError.fromDetail(
              'AudioContext.resume() to make the existing context running',
              { code: 'context-suspended' },
            );
            this.rearmGestureListener(ctx);
          } else {
            if (ctx.state === 'running') this.lastError = null;
            this.removeGestureListener();
          }
        }
      }
    })();
    this.resumeInFlight = attempt;
    try {
      await attempt;
    } finally {
      this.resumeInFlight = undefined;
    }
  }

  private rearmGestureListener(ctx?: BaseAudioContext): void {
    this.removeGestureListener();
    this.registerGestureListener(ctx);
  }

  // -----------------------------------------------------------------------
  // AudioBackend implementation
  // -----------------------------------------------------------------------

  /** Same Context and accepted music bus; native objects stay in this Host realm. */
  musicOutput(): MusicOutput | undefined {
    if (this.retireClosedContext()) return undefined;
    const context = this.ensureContext();
    if (!context) return undefined;
    const output = this.graph.input('music');
    if (!output) return undefined;
    if (!this.musicTap) {
      this.musicTap = context.createGain();
      this.musicTap.connect(output);
    }
    return { context, output: this.musicTap };
  }

  decode(bytes: Uint8Array): Promise<AudioBuffer> {
    if (this.retireClosedContext())
      return Promise.reject(
        AudioError.fromDetail(
          'a live existing AudioContext',
          { code: 'decode-failed', reason: 'audio context is closed' },
          'create a fresh Host consumer after closing its Context',
        ),
      );
    const context = this.ensureContext();
    return context
      ? context.decodeAudioData(bytes.slice().buffer as ArrayBuffer)
      : Promise.reject(this.contextFailure);
  }

  play(entityId: number, clip: AudioBuffer | AudioClipAsset, opts: AudioPlayOptions): void {
    if (this.retireClosedContext()) return;
    if (
      opts.acousticRoutes &&
      !this.recordGraphResult(this.checkAcousticRoutes(opts.acousticRoutes)).ok
    )
      return;
    if (opts.spatialBlend > 0 && !this.validSpatialOptions(opts)) {
      this.recordSpatialFailure();
      return;
    }
    const playbackRate = opts.playbackRate ?? 1;
    const fromPosition = opts.fromPosition ?? 0;
    if (!isPos(playbackRate) || !isNonNeg(fromPosition)) return;
    if ('kind' in clip && clip.bytes !== undefined) {
      this.playEncodedClip(entityId, clip.sourceKey, clip.bytes, opts);
      return;
    }
    const streamClip = 'kind' in clip ? clip : undefined;
    if (
      streamClip &&
      (!validAudioStream(streamClip.stream) || !/^https?:\/\//.test(streamClip.stream.url))
    ) {
      this.lastError = AudioError.fromDetail(
        'a bounded PCM16 manifest with an HTTP locator',
        {
          code: 'stream-failed',
          reason: 'unsupported-format',
          message: 'invalid audio stream declaration',
        },
        'recook the source through the audio importer',
      );
      return;
    }
    const clipBuffer = 'kind' in clip ? undefined : clip;
    if (this.sources.has(entityId)) this.stop(entityId);
    const ctx = this.ensureContext();
    if (!ctx) return;
    const busGain = this.graph.input(opts.bus);
    if (!busGain) {
      this.lastError = busNotFoundError(opts.bus, 'configure the bus before playback');
      return;
    }
    const sourceGain = ctx.createGain();
    sourceGain.gain.value = opts.paused ? 0 : opts.volume;
    let panner: PannerNode | undefined;
    if (opts.spatialBlend > 0) {
      panner = ctx.createPanner();
      panner.panningModel = 'equalpower';
      panner.orientationX.value = 0;
      panner.orientationZ.value = -1;
      panner.coneInnerAngle = opts.coneInnerAngle ?? 360;
      panner.coneOuterAngle = opts.coneOuterAngle ?? 360;
      panner.coneOuterGain = opts.coneOuterGain ?? 0;
      if (opts.sourcePose !== undefined) this.writeSourcePose(panner, opts.sourcePose);
      sourceGain.connect(panner);
      panner.connect(busGain);
    } else sourceGain.connect(busGain);

    const duration =
      clipBuffer !== undefined
        ? (clipBuffer.duration ?? 0)
        : streamClip?.stream
          ? streamClip.stream.frames / streamClip.stream.sampleRate
          : 0;
    const source: ActiveSource = {
      sourceKey: streamClip?.sourceKey,
      bus: opts.bus,
      node: undefined,
      buffer: clipBuffer,
      stream: undefined,
      loop: opts.loop,
      playbackRate,
      volume: opts.volume,
      offset: clipPosition(fromPosition, opts.loop, duration),
      startedAt: ctx.currentTime,
      filters: [],
      analyser: undefined,
      sourceGain,
      panner,
    };
    this.sources.set(entityId, source);
    if (opts.acousticRoutes) this.applyAcousticRoutes(source, opts.acousticRoutes, true);
    if (streamClip?.stream) {
      source.stream = new PcmStreamPlayer(
        streamClip as Extract<AudioClipAsset, { stream: unknown }>,
        ctx,
        this.streamBudget,
        {
          position: fromPosition,
          paused: opts.paused ?? false,
          rate: playbackRate * this.globalPlaybackRate,
          loop: opts.loop,
        },
        () => source.filters[0] ?? source.sourceGain,
        () => {},
        this.fetchStream,
      );
    } else if (clipBuffer && !source.loop && source.offset >= clipBuffer.duration)
      this.stop(entityId);
    else if (!opts.paused) this.startSource(entityId, source);
  }

  private validSpatialOptions(opts: AudioPlayOptions): boolean {
    return (
      (opts.sourcePose === undefined || this.validSourcePose(opts.sourcePose)) &&
      inRange(opts.coneInnerAngle ?? 360, 360) &&
      inRange(opts.coneOuterAngle ?? 360, 360) &&
      inRange(opts.coneOuterGain ?? 0, 1)
    );
  }

  private playEncodedClip(
    entityId: number,
    sourceKey: string,
    bytes: Uint8Array,
    opts: AudioPlayOptions,
  ): void {
    this.stop(entityId);
    const pending = { sourceKey, options: { ...opts } };
    this.pendingClips.set(entityId, pending);
    void this.decode(bytes).then(
      (buffer) => {
        if (!this.closed && this.pendingClips.get(entityId) === pending) {
          if (this.decodeErrorKey === sourceKey) {
            this.decodeErrorKey = undefined;
            this.lastError = null;
          }
          this.pendingClips.delete(entityId);
          this.play(entityId, buffer, pending.options);
        }
      },
      (cause) => {
        if (!this.closed && this.pendingClips.get(entityId) === pending) {
          this.pendingClips.delete(entityId);
          this.decodeErrorKey = sourceKey;
          this.lastError = AudioError.fromDetail(
            `browser-decodable audio bytes for sourceKey ${sourceKey}`,
            { code: 'decode-failed', reason: errMsg(cause) },
          );
        }
      },
    );
  }

  private startSource(entityId: number, source: ActiveSource): void {
    const ctx = this.ctx;
    if (!ctx || !source.buffer) return;
    if (!source.loop && source.offset >= source.buffer.duration) {
      this.stop(entityId);
      return;
    }
    const node = ctx.createBufferSource();
    node.buffer = source.buffer;
    node.loop = source.loop;
    node.playbackRate.value = source.playbackRate * this.globalPlaybackRate;
    node.connect(source.filters[0] ?? source.sourceGain);
    source.node = node;
    source.startedAt = ctx.currentTime;
    if (!source.loop) {
      node.onended = () => {
        if (this.sources.get(entityId)?.node === node) this.stop(entityId);
      };
    }
    node.start(0, source.offset);
  }

  private advance(source: ActiveSource): void {
    if (!source.node || !this.ctx) return;
    const now = this.ctx.currentTime;
    source.offset +=
      Math.max(0, now - source.startedAt) * source.playbackRate * this.globalPlaybackRate;
    if (source.loop && source.buffer && source.buffer.duration > 0)
      source.offset %= source.buffer.duration;
    source.startedAt = now;
  }

  private disconnectNode(source: ActiveSource): void {
    const node = source.node;
    if (!node) return;
    // Clear identity before stop; a queued ended callback cannot delete a resumed source.
    source.node = undefined;
    node.onended = null;
    try {
      node.stop();
    } catch {
      /* Already ended. */
    }
    node.disconnect();
  }

  stop(entityId: number): void {
    this.pendingClips.delete(entityId);
    const source = this.sources.get(entityId);
    if (!source) return;
    source.stream?.dispose();
    this.disconnectNode(source);
    source.routes?.dispose();
    source.sourceGain.disconnect();
    source.panner?.disconnect();
    for (const filter of source.filters) filter.disconnect();
    source.analyser?.disconnect();
    this.sources.delete(entityId);
  }

  setGlobalPlaybackRate(scale: number): void {
    if (!isPos(scale) || this.closed || scale === this.globalPlaybackRate) return;
    this.activateGestureUnlock();
    // Commit elapsed clip position using the previous multiplier before changing it.
    for (const source of this.sources.values()) this.advance(source);
    this.globalPlaybackRate = scale;
    for (const source of this.sources.values()) {
      const rate = source.playbackRate * scale;
      source.stream?.setRate(rate);
      source.node?.playbackRate.setValueAtTime(rate, this.ctx?.currentTime ?? 0);
    }
  }

  setPlaybackRate(entityId: number, playbackRate: number): void {
    if (!isPos(playbackRate)) return;
    this.patchPending(entityId, { playbackRate });
    const source = this.sources.get(entityId);
    if (!source) return;
    const rate = playbackRate * this.globalPlaybackRate;
    source.stream?.setRate(rate);
    this.advance(source);
    source.playbackRate = playbackRate;
    source.node?.playbackRate.setValueAtTime(rate, this.ctx?.currentTime ?? 0);
  }

  setPaused(entityId: number, paused: boolean): void {
    this.patchPending(entityId, { paused });
    const source = this.sources.get(entityId);
    if (!source) return;
    if (source.stream) {
      source.stream.setPaused(paused);
      this.scheduleGainTransition(source.sourceGain, paused ? 0 : source.volume);
      return;
    }
    if (paused) {
      if (!source.node) return;
      this.advance(source);
      this.disconnectNode(source);
      this.scheduleGainTransition(source.sourceGain, 0);
    } else if (!source.node) {
      this.scheduleGainTransition(source.sourceGain, source.volume);
      this.startSource(entityId, source);
    }
  }

  /** Progress in decoded clip seconds, independent of wall time while paused. */
  getPlaybackPosition(entityId: number): number | undefined {
    const source = this.sources.get(entityId);
    if (!source) return undefined;
    if (source.stream) return source.stream.state().position;
    this.advance(source);
    return source.offset;
  }

  /** Replaces only the one-shot source, retaining pause, rate and native graph. */
  seek(entityId: number, position: number): void {
    if (!Number.isFinite(position) || position < 0) return;
    this.patchPending(entityId, { fromPosition: position });
    const source = this.sources.get(entityId);
    if (!source) return;
    const playing = source.node !== undefined;
    this.disconnectNode(source);
    if (source.stream) {
      source.stream.seek(position);
      return;
    }
    if (!source.buffer) return;
    source.offset = clipPosition(position, source.loop, source.buffer.duration);
    if (!source.loop && source.offset >= source.buffer.duration) this.stop(entityId);
    else if (playing) this.startSource(entityId, source);
  }

  private ownsSourceNode(node: AudioNode, skip?: ActiveSource): boolean {
    for (const other of this.sources.values()) {
      if (other === skip) continue;
      if (
        isCoreSourceNode(other, node) ||
        other.filters.includes(node) ||
        other.stream?.nodes.includes(node as AudioBufferSourceNode)
      )
        return true;
    }
    return false;
  }

  /** Host-only: transfers exclusive outgoing graph ownership of the returned nodes. */
  setFilters(
    entityId: number,
    build: (context: BaseAudioContext) => readonly AudioNode[],
  ): Result<void, AudioError> {
    const source = this.sources.get(entityId);
    if (!source || !this.ctx)
      return this.controlFailure('source is not retained; wait for decoding to complete');
    let filters: readonly AudioNode[];
    try {
      filters = [...build(this.ctx)];
      if (
        filters.length > 32 ||
        new Set(filters).size !== filters.length ||
        filters.some(
          (node) =>
            node.context !== this.ctx ||
            node.numberOfInputs < 1 ||
            node.numberOfOutputs < 1 ||
            isCoreSourceNode(source, node) ||
            this.graph.owns(node) ||
            this.ownsSourceNode(node, source),
        )
      )
        return this.controlFailure(
          'use at most 32 distinct input/output nodes from the supplied context',
        );
    } catch (cause) {
      return this.controlFailure(String(cause));
    }
    const previous = source.filters;
    source.node?.disconnect();
    for (const node of source.stream?.nodes ?? []) node.disconnect();
    for (const filter of previous) filter.disconnect();
    const connect = (chain: readonly AudioNode[]) => {
      for (let i = 0; i < chain.length; i++) chain[i]?.connect(chain[i + 1] ?? source.sourceGain);
      source.node?.connect(chain[0] ?? source.sourceGain);
      for (const node of source.stream?.nodes ?? []) node.connect(chain[0] ?? source.sourceGain);
    };
    try {
      connect(filters);
      source.filters = filters;
      return ok(undefined);
    } catch (cause) {
      for (const filter of filters) filter.disconnect();
      try {
        connect(previous);
      } catch (rollback) {
        this.stop(entityId);
        return this.controlFailure(
          `${String(cause)}; restoring the previous graph failed: ${String(rollback)}`,
        );
      }
      return this.controlFailure(String(cause));
    }
  }

  /** Opt-in post-filter/post-volume tap, before panning and bus gain. Reuses its node. */
  createAnalyser(entityId: number, fftSize = 2048): Result<AnalyserNode, AudioError> {
    const source = this.sources.get(entityId);
    if (!source || !this.ctx)
      return this.controlFailure('source is not retained; wait for decoding to complete');
    if (
      !Number.isInteger(fftSize) ||
      fftSize < 32 ||
      fftSize > 32768 ||
      (fftSize & (fftSize - 1)) !== 0
    )
      return this.controlFailure('fftSize must be a power of two from 32 through 32768');
    const analyser = source.analyser ?? this.ctx.createAnalyser();
    analyser.fftSize = fftSize;
    if (!source.analyser) source.sourceGain.connect(analyser);
    source.analyser = analyser;
    return ok(analyser);
  }

  /** Writes dB bins into caller storage; paused sources report silence, not stale native FFT data. */
  readFrequencyData(entityId: number, output: Float32Array<ArrayBuffer>): Result<void, AudioError> {
    const source = this.sources.get(entityId);
    if (!source?.analyser)
      return this.controlFailure('create an analyser for the retained source first');
    if (output.length !== source.analyser.frequencyBinCount)
      return this.controlFailure('output length must equal analyser.frequencyBinCount');
    if (source.node || source.stream?.active) source.analyser.getFloatFrequencyData(output);
    else output.fill(-Infinity);
    return ok(undefined);
  }

  removeAnalyser(entityId: number): void {
    const source = this.sources.get(entityId);
    if (!source?.analyser) return;
    source.sourceGain.disconnect(source.analyser);
    source.analyser.disconnect();
    source.analyser = undefined;
  }

  private controlFailure<T>(reason: string): Result<T, AudioError> {
    return err(
      AudioError.fromDetail('a retained source and valid Host audio graph controls', {
        code: 'control-failed',
        reason,
      }),
    );
  }

  /** Updates the retained panner, including while the source is paused. */
  setSourcePose(entityId: number, pose: AudioSourcePose): void {
    this.patchPending(entityId, { sourcePose: pose });
    const panner = this.sources.get(entityId)?.panner;
    if (panner === undefined) return;
    if (!this.validSourcePose(pose)) {
      this.recordSpatialFailure();
      return;
    }
    this.writeSourcePose(panner, pose);
  }

  private validSourcePose(p: AudioSourcePose): boolean {
    return (
      [p.positionX, p.positionY, p.positionZ, p.forwardX, p.forwardY, p.forwardZ].every(
        Number.isFinite,
      ) && Math.hypot(p.forwardX, p.forwardY, p.forwardZ) > 0
    );
  }

  private recordSpatialFailure(): void {
    this.lastError = AudioError.fromDetail(
      'finite source position, nonzero forward, cone angles in 0..360 and outer gain in 0..1',
      { code: 'control-failed', reason: 'invalid spatial source pose or cone' },
    );
  }

  private writeSourcePose(panner: PannerNode, p: AudioSourcePose): void {
    panner.positionX.value = p.positionX;
    panner.positionY.value = p.positionY;
    panner.positionZ.value = p.positionZ;
    panner.orientationX.value = p.forwardX;
    panner.orientationY.value = p.forwardY;
    panner.orientationZ.value = p.forwardZ;
  }

  setVolume(entityId: number, volume: number): void {
    if (!isNonNeg(volume)) return;
    this.patchPending(entityId, { volume });
    const source = this.sources.get(entityId);
    if (!source) return;
    source.volume = volume;
    if (source.node || (source.stream && source.stream.state().status !== 'paused'))
      this.scheduleGainTransition(source.sourceGain, volume);
  }

  private reconnectBuses = (input: (id: string) => GainNode | undefined): void => {
    if (this.musicTap) {
      const music = input('music');
      if (!music) throw new Error('retained music bus missing from candidate');
      this.musicTap.disconnect();
      this.musicTap.connect(music);
    }
    for (const source of this.sources.values()) {
      if (source.routes) {
        source.routes.reconnect(input);
        continue;
      }
      const output = source.panner ?? source.sourceGain;
      // Preserve the optional analyser tap on sourceGain.
      output.disconnect();
      if (!source.panner && source.analyser) output.connect(source.analyser);
      const target = input(source.bus);
      if (!target) throw new Error('retained source bus missing from candidate');
      output.connect(target);
    }
  };

  private recordGraphResult(result: Result<void, AudioError>): Result<void, AudioError> {
    if (!result.ok) this.lastError = result.error;
    return result;
  }

  private runGraph(op: () => Result<void, AudioError>): void {
    if (this.retireClosedContext()) return;
    this.activateGestureUnlock();
    this.recordGraphResult(op());
  }

  configureBuses(buses: readonly AudioBus[]): Result<void, AudioError> {
    this.activateGestureUnlock();
    return this.recordGraphResult(
      this.graph.replace(buses, this.retainedBusIds(), this.reconnectBuses),
    );
  }

  setBusEffects(
    bus: string,
    build: (ctx: BaseAudioContext) => readonly AudioNode[],
    wet = 1,
  ): Result<void, AudioError> {
    this.activateGestureUnlock();
    return this.recordGraphResult(
      this.graph.effects(
        bus,
        (ctx) => {
          const nodes = build(ctx);
          if (nodes.some((node) => this.ownsSourceNode(node)))
            throw new Error('bus effects cannot borrow retained source nodes');
          return nodes;
        },
        wet,
        this.retainedBusIds(),
        this.reconnectBuses,
      ),
    );
  }

  setBus(entityId: number, bus: string): void {
    const missingBus = () => {
      this.lastError = busNotFoundError(bus, 'configure the target bus before rerouting');
    };
    if (!this.graph.has(bus)) {
      missingBus();
      return;
    }
    this.activateGestureUnlock();
    this.patchPending(entityId, { bus });
    const source = this.sources.get(entityId);
    if (!source || bus === source.bus) return;
    if (source.routes) {
      if (this.recordGraphResult(source.routes.setBase(bus)).ok) source.bus = bus;
      return;
    }
    const next = this.graph.input(bus);
    if (!next) {
      missingBus();
      return;
    }
    const output = source.panner ?? source.sourceGain;
    const previous = this.graph.input(source.bus);
    if (previous) output.disconnect(previous);
    output.connect(next);
    source.bus = bus;
  }

  private retainedBusIds(): string[] {
    return [...this.sources.values()]
      .flatMap((source) => source.routes?.busIds ?? [source.bus])
      .concat(this.musicTap ? ['music'] : []);
  }
  private checkAcousticRoutes(routes: AcousticRoutes): Result<void, AudioError> {
    const checked = validateAcousticRoutes(routes);
    if (!checked.ok) return checked;
    return routes.buses.every((r) => this.graph.has(r.bus))
      ? ok(undefined)
      : acousticFailure('region source bus is not configured');
  }
  private applyAcousticRoutes(
    source: ActiveSource,
    routes: AcousticRoutes,
    initial: boolean,
  ): Result<void, AudioError> {
    if (!this.ctx) return acousticFailure('audio context is unavailable');
    const output = source.panner ?? source.sourceGain;
    if (!source.routes) {
      const mixer = new SourceBusRoutes(this.ctx, output, source.bus, (id) => this.graph.input(id));
      const result = this.recordGraphResult(
        mixer.update(initial ? routes : { fallback: 1, buses: [] }, source.bus, true),
      );
      if (!result.ok) {
        mixer.dispose();
        return result;
      }
      const base = this.graph.input(source.bus);
      if (base) output.disconnect(base);
      source.routes = mixer;
    }
    return this.recordGraphResult(source.routes.update(routes, source.bus, initial));
  }
  setAcousticRoutes(entityId: number, routes: AcousticRoutes): Result<void, AudioError> {
    if (this.retireClosedContext()) return acousticFailure('audio context is closed');
    this.activateGestureUnlock();
    const result = this.recordGraphResult(this.checkAcousticRoutes(routes));
    if (!result.ok) return result;
    const source = this.sources.get(entityId);
    if (source) {
      const applied = this.applyAcousticRoutes(source, routes, false);
      if (!applied.ok) return applied;
    }
    this.patchPending(entityId, { acousticRoutes: structuredClone(routes) });
    return ok(undefined);
  }
  setAcousticEnvironment(environment: readonly AcousticEnvironment[]): void {
    this.runGraph(() => this.graph.setEnvironment(environment));
  }
  setBusWet(bus: string, wet: number): void {
    this.runGraph(() => this.graph.setWet(bus, wet));
  }
  setBusLowPass(
    bus: string,
    owner: string,
    filter: { readonly cutoffHz: number; readonly q: number } | null,
  ): void {
    this.runGraph(() => this.graph.setLowPass(bus, owner, filter));
  }
  setBusSendGain(bus: string, target: string, gain: number): void {
    this.runGraph(() => this.graph.setSend(bus, target, gain));
  }
  setBusVolume(busName: BusName, volume: number): void {
    this.runGraph(() => this.graph.volume(busName, volume));
  }
  setBusMute(busName: BusName, muted: boolean): void {
    this.runGraph(() => this.graph.mute(busName, muted));
  }

  getState(): AudioState & {
    readonly contextState: 'running' | 'suspended' | 'closed';
    readonly activeSourceCount: number;
  } {
    if (this.retireClosedContext())
      return { contextState: 'closed', activeSourceCount: 0, lastError: null };
    const state = this.ctx?.state;
    const contextState = state === 'closed' || state === 'running' ? state : 'suspended';
    let activeSourceCount = 0;
    let streamError: AudioError | null = null;
    let underruns = 0;
    for (const source of this.sources.values()) {
      if (source.node || source.stream?.active) activeSourceCount++;
      const s = source.stream?.state();
      if (s) {
        if (!streamError && s.error) streamError = s.error;
        underruns += s.underruns;
      }
    }
    return {
      contextState,
      activeSourceCount,
      lastError: this.contextFailure ?? this.lastError ?? streamError,
      streaming: {
        encodedBytes: this.streamBudget.encodedBytes,
        pcmBytes: this.streamBudget.pcmBytes,
        pendingBytes: this.streamBudget.pendingBytes,
        pendingReads: this.streamBudget.pendingReads,
        underruns,
      },
    };
  }

  private patchPending(entity: number, patch: Partial<AudioPlayOptions>): void {
    const pending = this.pendingClips.get(entity);
    if (pending) pending.options = { ...pending.options, ...patch };
  }
  setStreamBudget(maxBytes: number, retained: () => number): void {
    this.streamBudget.maxBytes = maxBytes;
    this.streamBudget.retained = retained;
  }
  get streamingBytes(): number {
    return (
      this.streamBudget.encodedBytes + this.streamBudget.pcmBytes + this.streamBudget.pendingBytes
    );
  }
  getStreamState(entityId: number): AudioStreamState | undefined {
    return this.sources.get(entityId)?.stream?.state();
  }

  getActiveSourceCount(): number {
    if (this.retireClosedContext()) return 0;
    let count = 0;
    for (const source of this.sources.values()) if (source.node || source.stream?.active) count++;
    return count;
  }

  private retireClosedContext(): boolean {
    if (this.ctx?.state === 'closed') this.retire();
    return this.closed;
  }

  destroy(): void {
    this.retire();
  }

  private retire(): void {
    if (this.closed) return;
    this.closed = true;
    this.pendingClips.clear();
    for (const entityId of this.sources.keys()) this.stop(entityId);
    this.musicTap?.disconnect();
    this.musicTap = undefined;
    this.graph.dispose();
    this.removeGestureListener();
    if (this.ctx) {
      if (this.ownsContext && this.ctx.state !== 'closed') void (this.ctx as AudioContext).close();
      this.ctx = undefined;
    }
  }

  private scheduleGainTransition(gain: GainNode, target: number): boolean {
    if (!this.ctx || !isNonNeg(target)) return false;
    rampParam(gain.gain, this.ctx.currentTime, gain.gain.value, target);
    return true;
  }
}

const _listenerScratch = vec3.create();

function writeScratch(x: AudioParam, y: AudioParam, z: AudioParam): void {
  x.value = _listenerScratch[0] as number;
  y.value = _listenerScratch[1] as number;
  z.value = _listenerScratch[2] as number;
}

export function syncListenerFromWorldMatrix(
  listener: AudioListener,
  worldMatrix: Float32Array,
): void {
  const m = worldMatrix as unknown as mat4.Mat4Like;
  mat4.getTranslation(_listenerScratch, m);
  writeScratch(listener.positionX, listener.positionY, listener.positionZ);
  mat4.getForward(_listenerScratch, m);
  writeScratch(listener.forwardX, listener.forwardY, listener.forwardZ);
  mat4.getUp(_listenerScratch, m);
  writeScratch(listener.upX, listener.upY, listener.upZ);
}

export function audioListenerSyncSystem(ctx: AudioContext, worldMatrix: Float32Array): void {
  syncListenerFromWorldMatrix(ctx.listener, worldMatrix);
}
