import { AssetRegistry } from '@forgeax/engine-assets-runtime';
import { World } from '@forgeax/engine-ecs';
import { createPrimitiveMesh } from '@forgeax/engine-geometry';
import type { InputBackendSample } from '@forgeax/engine-input';
import {
  Instances,
  Materials,
  MeshFilter,
  MeshRenderer,
  renderPublicationTransfers,
} from '@forgeax/engine-render';
import { Transform } from '@forgeax/engine-scene';
import { ShaderRegistry } from '@forgeax/engine-shader';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { workerSelection } from '../../__tests__/execution-fixtures';
import type { EngineToHostMessage, ExecutionFrameMessage } from '../protocol';
import type { RenderWorkerInput, RenderWorkerOutput } from '../render-worker-protocol';
import { SourceRenderWorker } from '../source-render-worker';

class InstanceTransferWorker {
  static current: InstanceTransferWorker;
  listeners = new Set<(event: MessageEvent<RenderWorkerOutput>) => void>();
  onmessage?: (event: MessageEvent<RenderWorkerOutput>) => void;
  packets: Extract<RenderWorkerInput, { kind: 'draw' }>[] = [];
  constructor() {
    InstanceTransferWorker.current = this;
  }
  addEventListener(_kind: string, listener: (event: MessageEvent<RenderWorkerOutput>) => void) {
    this.listeners.add(listener);
  }
  removeEventListener(_kind: string, listener: (event: MessageEvent<RenderWorkerOutput>) => void) {
    this.listeners.delete(listener);
  }
  emit(data: unknown) {
    for (const listener of this.listeners)
      listener(
        new MessageEvent<RenderWorkerOutput>('message', { data: data as RenderWorkerOutput }),
      );
    this.onmessage?.(
      new MessageEvent<RenderWorkerOutput>('message', { data: data as RenderWorkerOutput }),
    );
  }
  postMessage(message: RenderWorkerInput, transfer: Transferable[] = []) {
    if (message.kind === 'init') {
      queueMicrotask(() =>
        this.emit({
          kind: 'ready',
          deviceGeneration: 7,
          capabilities: { backendKind: 'webgpu', compute: true, storageBuffer: true },
          limits: { maxStorageBuffersPerShaderStage: 8 },
        }),
      );
    } else if (message.kind === 'draw') {
      this.packets.push(structuredClone(message, { transfer }));
    } else if (message.kind === 'dispose') {
      queueMicrotask(() => this.emit({ kind: 'disposed' }));
    }
  }
  terminate() {}
}

function makeIdentityMatrices(count: number): Float32Array {
  const out = new Float32Array(count * 16);
  for (let index = 0; index < count; index++) {
    const base = index * 16;
    out[base] = 1;
    out[base + 5] = 1;
    out[base + 10] = 1;
    out[base + 15] = 1;
  }
  return out;
}

function frameMessage(worldIdentity: string, frameId: number): ExecutionFrameMessage {
  return {
    kind: 'frame',
    worldIdentity,
    frameId,
    deltaSeconds: 1 / 60,
    inputSample: {
      downKeys: new Set(),
      upKeys: new Set(),
      buttons: [false, false, false],
      movementX: 0,
      movementY: 0,
      wheelDelta: 0,
      focused: true,
      pointerLocked: false,
    } satisfies InputBackendSample,
    canvasWidth: 64,
    canvasHeight: 64,
  };
}

async function createInstanceSourceFixture() {
  vi.stubGlobal('Worker', InstanceTransferWorker);
  const assets = new AssetRegistry({
    shaderRegistry: new ShaderRegistry({ manifestUrl: undefined }),
  });
  const world = new World({ assets });
  const cube = assets.create(createPrimitiveMesh('cube').unwrap()).unwrap();
  const material = assets.create(Materials.standard({ baseColor: [1, 1, 1, 1] })).unwrap();
  const entity = world
    .spawn(
      { component: Transform, data: {} },
      { component: MeshFilter, data: { assetHandle: cube } },
      { component: MeshRenderer, data: { materials: [material] } },
      { component: Instances, data: { transforms: makeIdentityMatrices(2) } },
    )
    .unwrap();
  world.update(1 / 60).unwrap();

  const messages: EngineToHostMessage[] = [];
  const canvas = {} as OffscreenCanvas;
  const source = new SourceRenderWorker(
    world,
    assets,
    {
      kind: 'init',
      canvas,
      startupTimeoutMs: null,
      bootstrapUrl: '',
      workers: workerSelection({ render: true, kernels: false }),
    },
    (message) => messages.push(message),
  );
  await source.start(canvas);
  return { world, entity, source, messages, worker: InstanceTransferWorker.current };
}

function emitCompleted(
  worker: InstanceTransferWorker,
  draw: Extract<RenderWorkerInput, { kind: 'draw' }>,
  buffers: unknown[],
): void {
  const identity = { source: draw.publication.source, epoch: draw.publication.epoch };
  worker.emit({
    kind: 'submitted',
    identity,
    revision: draw.publication.revision,
    frame: {
      kind: 'frame-submitted',
      worldIdentity: draw.worldIdentity,
      frameId: draw.frameId,
      deviceGeneration: 7,
    },
    features: [],
  });
  worker.emit({
    kind: 'completed',
    identity,
    revision: draw.publication.revision,
    completion: { frameId: draw.frameId, deviceGeneration: 7 },
    buffers,
    frame: {
      kind: 'frame-complete',
      worldIdentity: draw.worldIdentity,
      frameId: draw.frameId,
      deviceGeneration: 7,
      presentation: 'ready',
      engineUpdateMs: 0,
      kernelWaitMs: 0,
    },
  });
}

afterEach(() => vi.unstubAllGlobals());

describe('SourceRenderWorker instance-transform 2-buffer completion round-trip', () => {
  it('accepts and recycles 2-buffer instance publications and subsequent 1-buffer stationary frames', async () => {
    const fixture = await createInstanceSourceFixture();
    try {
      // Frame 1: initial structural spawn with Instances carries 2 buffers ([record, instanceBuffer]).
      await fixture.source.publish(frameMessage(fixture.world.identity, 1), 1 / 60);
      const firstDraw = fixture.worker.packets[0];
      if (firstDraw === undefined) throw new Error('missing first draw packet');
      const firstBuffers = renderPublicationTransfers(firstDraw.publication);
      expect(firstBuffers).toHaveLength(2);
      emitCompleted(fixture.worker, firstDraw, firstBuffers);
      expect(fixture.messages.some((message) => message.kind === 'fault')).toBe(false);
      expect(fixture.source.hasPublicationCapacity).toBe(true);

      // Frame 2: same-count setArrayRange edit also carries 2 buffers and recycles cleanly.
      const updated = makeIdentityMatrices(1);
      updated[12] = 4;
      fixture.world.setArrayRange(fixture.entity, Instances, 'transforms', 16, updated).unwrap();
      fixture.world.update(1 / 60).unwrap();
      await fixture.source.publish(frameMessage(fixture.world.identity, 2), 2 / 60);
      const secondDraw = fixture.worker.packets[1];
      if (secondDraw === undefined) throw new Error('missing second draw packet');
      const secondBuffers = renderPublicationTransfers(secondDraw.publication);
      expect(secondBuffers).toHaveLength(2);
      emitCompleted(fixture.worker, secondDraw, secondBuffers);
      expect(fixture.messages.some((message) => message.kind === 'fault')).toBe(false);
      expect(fixture.source.hasPublicationCapacity).toBe(true);

      // Frame 3: stationary frame carries only 1 buffer ([record]) and still validates strictly.
      fixture.world.update(1 / 60).unwrap();
      await fixture.source.publish(frameMessage(fixture.world.identity, 3), 3 / 60);
      const thirdDraw = fixture.worker.packets[2];
      if (thirdDraw === undefined) throw new Error('missing third draw packet');
      const thirdBuffers = renderPublicationTransfers(thirdDraw.publication);
      expect(thirdBuffers).toHaveLength(1);
      emitCompleted(fixture.worker, thirdDraw, thirdBuffers);
      expect(fixture.messages.some((message) => message.kind === 'fault')).toBe(false);
      expect(fixture.source.hasPublicationCapacity).toBe(true);
    } finally {
      await fixture.source.dispose();
    }
  });

  it.each([
    'empty',
    'missing-instance-buffer',
    'non-arraybuffer',
    'aliased-buffer',
    'extra-buffer',
  ] as const)('rejects %s return shapes on a 2-buffer instance publication', async (badKind) => {
    const fixture = await createInstanceSourceFixture();
    try {
      await fixture.source.publish(frameMessage(fixture.world.identity, 1), 1 / 60);
      const draw = fixture.worker.packets[0];
      if (draw === undefined) throw new Error('missing draw packet');
      const buffers = renderPublicationTransfers(draw.publication);
      expect(buffers).toHaveLength(2);
      const record = buffers[0] as ArrayBuffer;
      const instances = buffers[1] as ArrayBuffer;
      const malformed: unknown[] =
        badKind === 'empty'
          ? []
          : badKind === 'missing-instance-buffer'
            ? [record]
            : badKind === 'non-arraybuffer'
              ? [record, { notAnArrayBuffer: true }]
              : badKind === 'aliased-buffer'
                ? [record, record]
                : [record, instances, new ArrayBuffer(16)];
      emitCompleted(fixture.worker, draw, malformed);
      expect(fixture.messages.some((message) => message.kind === 'fault')).toBe(true);
    } finally {
      await fixture.source.dispose();
    }
  });

  it('rejects a 2-buffer return on a 1-buffer stationary publication', async () => {
    const fixture = await createInstanceSourceFixture();
    try {
      await fixture.source.publish(frameMessage(fixture.world.identity, 1), 1 / 60);
      const firstDraw = fixture.worker.packets[0];
      if (firstDraw === undefined) throw new Error('missing first draw packet');
      emitCompleted(fixture.worker, firstDraw, renderPublicationTransfers(firstDraw.publication));

      fixture.world.update(1 / 60).unwrap();
      await fixture.source.publish(frameMessage(fixture.world.identity, 2), 2 / 60);
      const secondDraw = fixture.worker.packets[1];
      if (secondDraw === undefined) throw new Error('missing second draw packet');
      const buffers = renderPublicationTransfers(secondDraw.publication);
      expect(buffers).toHaveLength(1);
      emitCompleted(fixture.worker, secondDraw, [buffers[0], new ArrayBuffer(64)]);
      expect(fixture.messages.some((message) => message.kind === 'fault')).toBe(true);
    } finally {
      await fixture.source.dispose();
    }
  });
});
