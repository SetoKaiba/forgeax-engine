import { expect, it } from 'vitest';
import {
  abortResurrection,
  commitResurrection,
  resurrectionSourceFor,
  resurrectionStoreDue,
  resurrectionStoreSlot,
  TSR_RESURRECTION_INTERVAL,
  TSR_RESURRECTION_MIN_AGE,
  type TsrResurrection,
  type TsrResurrectionSlot,
} from '../tsr/resurrection';

const surface = {} as TsrResurrectionSlot['guide'];
const slot = (): TsrResurrectionSlot => ({
  guide: surface,
  color: surface,
  stability: surface,
  viewProjection: new Float32Array(16),
  storedAt: undefined,
  inputWidth: 0,
  inputHeight: 0,
  exposure: 1,
});
const ring = (): TsrResurrection => ({ slots: [slot(), slot()], frame: 0, pending: undefined });
const input = { width: 64, height: 32 };

/** One accepted frame, publishing a snapshot when the ring asks for one (the graph's store pass). */
function accept(resurrection: TsrResurrection, reset = false, exposure = 1): boolean {
  const due = resurrectionStoreDue(resurrection, reset);
  if (due)
    resurrection.pending = {
      slot: resurrectionStoreSlot(resurrection),
      viewProjection: new Float32Array(16).fill(resurrection.frame + 1),
      inputWidth: input.width,
      inputHeight: input.height,
      exposure,
      reset,
    };
  commitResurrection(resurrection);
  return due;
}

it('publishes the first snapshot immediately and one per interval afterwards', () => {
  const resurrection = ring();
  const stores: number[] = [];
  for (let frame = 1; frame <= 3 * TSR_RESURRECTION_INTERVAL; frame++)
    if (accept(resurrection)) stores.push(frame);
  expect(stores).toEqual(
    [
      1,
      1 + TSR_RESURRECTION_INTERVAL,
      1 + 2 * TSR_RESURRECTION_INTERVAL,
      1 + 3 * TSR_RESURRECTION_INTERVAL,
    ].filter((frame) => frame <= 3 * TSR_RESURRECTION_INTERVAL),
  );
});

it('alternates the two slots and resurrects from the oldest snapshot only once it is old enough', () => {
  const resurrection = ring();
  accept(resurrection);
  expect(resurrectionSourceFor(resurrection, input, false)).toBeUndefined();
  for (let i = 0; i < TSR_RESURRECTION_MIN_AGE; i++) accept(resurrection);
  expect(resurrectionSourceFor(resurrection, input, false)).toBe(0);
  while (!resurrectionStoreDue(resurrection, false)) accept(resurrection);
  accept(resurrection);
  // The second snapshot went to the empty slot; the first is still the oldest and the source.
  expect(resurrection.slots.map((s) => s.storedAt !== undefined)).toEqual([true, true]);
  expect(resurrectionSourceFor(resurrection, input, false)).toBe(0);
  while (!resurrectionStoreDue(resurrection, false)) accept(resurrection);
  // The next store overwrites the source slot, so the other becomes the oldest.
  expect(resurrectionStoreSlot(resurrection)).toBe(0);
  accept(resurrection);
  expect(resurrectionSourceFor(resurrection, input, false)).toBe(1);
});

it('never resurrects across a camera cut or a changed input size and drops snapshots on a cut', () => {
  const resurrection = ring();
  for (let i = 0; i < 6; i++) accept(resurrection);
  expect(resurrectionSourceFor(resurrection, input, true)).toBeUndefined();
  expect(resurrectionSourceFor(resurrection, { width: 32, height: 32 }, false)).toBeUndefined();
  expect(accept(resurrection, true)).toBe(true);
  expect(resurrection.slots.filter((s) => s.storedAt !== undefined)).toHaveLength(1);
  expect(resurrectionSourceFor(resurrection, input, false)).toBeUndefined();
});

it('applies a staged store only when its submit is accepted', () => {
  const resurrection = ring();
  resurrection.pending = {
    slot: 0,
    viewProjection: new Float32Array(16).fill(7),
    inputWidth: 8,
    inputHeight: 8,
    exposure: 4,
    reset: false,
  };
  abortResurrection(resurrection);
  commitResurrection(resurrection);
  expect(resurrection.slots[0].storedAt).toBeUndefined();
  expect(resurrection.slots[0].exposure).toBe(1);
  expect(resurrection.frame).toBe(1);

  expect(accept(resurrection, false, 8)).toBe(true);
  expect(resurrection.slots[0].exposure).toBe(8);
});

it('swaps ring-buffer surfaces zero-copy across intervals, consecutive resets, and aborts without aliasing', () => {
  const mk = (id: string) => ({ texture: id, view: id }) as unknown as TsrResurrectionSlot['guide'];
  const allGuides = [mk('g0'), mk('g1'), mk('g2'), mk('g3')];
  const allColors = [mk('c0'), mk('c1'), mk('c2'), mk('c3')];
  const allStab = [mk('s0'), mk('s1'), mk('s2'), mk('s3')];
  const active = {
    guide: [allGuides[0], allGuides[1]] as [
      TsrResurrectionSlot['guide'],
      TsrResurrectionSlot['guide'],
    ],
    color: [allColors[0], allColors[1]] as [
      TsrResurrectionSlot['color'],
      TsrResurrectionSlot['color'],
    ],
    stability: [allStab[0], allStab[1]] as [
      TsrResurrectionSlot['stability'],
      TsrResurrectionSlot['stability'],
    ],
  };
  const resurrection: TsrResurrection = {
    slots: [
      {
        guide: allGuides[2] as TsrResurrectionSlot['guide'],
        color: allColors[2] as TsrResurrectionSlot['color'],
        stability: allStab[2] as TsrResurrectionSlot['stability'],
        viewProjection: new Float32Array(16),
        storedAt: undefined,
        inputWidth: 0,
        inputHeight: 0,
        exposure: 1,
      },
      {
        guide: allGuides[3] as TsrResurrectionSlot['guide'],
        color: allColors[3] as TsrResurrectionSlot['color'],
        stability: allStab[3] as TsrResurrectionSlot['stability'],
        viewProjection: new Float32Array(16),
        storedAt: undefined,
        inputWidth: 0,
        inputHeight: 0,
        exposure: 1,
      },
    ],
    frame: 0,
    pending: undefined,
  };

  let readIndex: 0 | 1 = 0;
  const runFrame = (reset: boolean, abort = false) => {
    const writeIndex: 0 | 1 = readIndex === 0 ? 1 : 0;
    const sourceSlot = resurrectionSourceFor(resurrection, input, reset);
    const readSlot = sourceSlot ?? resurrectionStoreSlot(resurrection);
    // Invariant during frame encoding: write surface never aliases read or resurrection source surface.
    expect(active.guide[writeIndex]).not.toBe(active.guide[readIndex]);
    expect(active.guide[writeIndex]).not.toBe(resurrection.slots[readSlot].guide);
    expect(active.color[writeIndex]).not.toBe(resurrection.slots[readSlot].color);
    expect(active.stability[writeIndex]).not.toBe(resurrection.slots[readSlot].stability);
    expect(active.guide[readIndex]).not.toBe(resurrection.slots[readSlot].guide);

    const writtenGuide = active.guide[writeIndex];
    const writtenColor = active.color[writeIndex];
    const due = resurrectionStoreDue(resurrection, reset);
    const targetSlot = resurrectionStoreSlot(resurrection);
    if (due) {
      resurrection.pending = {
        slot: targetSlot,
        viewProjection: new Float32Array(16).fill(resurrection.frame + 1),
        inputWidth: input.width,
        inputHeight: input.height,
        exposure: 1,
        reset,
      };
    }
    if (abort) {
      abortResurrection(resurrection);
      return;
    }
    commitResurrection(resurrection, {
      guide: active.guide,
      color: active.color,
      stability: active.stability,
      writeIndex,
    });
    readIndex = writeIndex;
    if (due) {
      // Newly stored snapshot slot points directly to the just-written surfaces (zero copy).
      expect(resurrection.slots[targetSlot].guide).toBe(writtenGuide);
      expect(resurrection.slots[targetSlot].color).toBe(writtenColor);
    }
    // Conservation invariant: all 4 allocated surfaces remain accounted for across active + slots + spare.
    const liveGuides = new Set([
      active.guide[0],
      active.guide[1],
      resurrection.slots[0].guide,
      resurrection.slots[1].guide,
      ...(resurrection.spare ? [resurrection.spare.guide] : []),
    ]);
    expect(liveGuides.size).toBe(4);
  };

  // Run 100 frames spanning 3+ intervals, an abort right after a store, and consecutive resets.
  for (let f = 0; f < 100; f++) {
    if (f === 1) runFrame(false, true);
    const consecutiveReset = f === 70 || f === 71;
    runFrame(consecutiveReset);
  }
});
