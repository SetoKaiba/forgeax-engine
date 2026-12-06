// WebGL2 (wgpu without DownlevelFlags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED)
// rejects a pipeline whose uniform binding type does not span a multiple of 16
// bytes. Phone validation hit this as a TAA resolve pipeline failure, so every
// built-in uniform binding type is sized here with the WGSL host-shareable layout.

import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { AUTO_EXPOSURE_FRAGMENT_WGSL, AUTO_EXPOSURE_METER_WGSL } from '../embedded-wgsl.js';
import {
  TSR_ANALYZE_FRAGMENT_WGSL,
  TSR_ANALYZE_WGSL,
  TSR_CLAMP_FRAGMENT_WGSL,
  TSR_CLAMP_MEASURE_WGSL,
  TSR_CLAMP_WGSL,
  TSR_DILATE_FRAGMENT_VELOCITY_WGSL,
  TSR_DILATE_FRAGMENT_WGSL,
  TSR_DILATE_VELOCITY_WGSL,
  TSR_DILATE_WGSL,
  TSR_FAST_REJECT_FRAGMENT_WGSL,
  TSR_FAST_REJECT_WGSL,
  TSR_FLICKER_LUMA_FRAGMENT_WGSL,
  TSR_FLICKER_LUMA_WGSL,
  TSR_MEASURE_FRAGMENT_WGSL,
  TSR_MEASURE_WGSL,
  TSR_MOIRE_CLAMP_FRAGMENT_WGSL,
  TSR_MOIRE_CLAMP_MEASURE_WGSL,
  TSR_MOIRE_CLAMP_WGSL,
  TSR_MOIRE_HISTORY_FRAGMENT_WGSL,
  TSR_MOIRE_HISTORY_WGSL,
  TSR_MOIRE_MEASURE_FRAGMENT_WGSL,
  TSR_MOIRE_MEASURE_WGSL,
  TSR_MOIRE_UPDATE_FRAGMENT_WGSL,
  TSR_MOIRE_UPDATE_HISTORY_WGSL,
  TSR_MOIRE_UPDATE_WGSL,
  TSR_MOIRE_WGSL,
  TSR_OPAQUE_FRAGMENT_WGSL,
  TSR_OPAQUE_WGSL,
  TSR_RECONSTRUCT_FRAGMENT_VELOCITY_WGSL,
  TSR_RECONSTRUCT_FRAGMENT_WGSL,
  TSR_RECONSTRUCT_LEAN_HALF_WGSL,
  TSR_RECONSTRUCT_LEAN_WGSL,
  TSR_RECONSTRUCT_VELOCITY_WGSL,
  TSR_RECONSTRUCT_WGSL,
  TSR_REJECT_FRAGMENT_WGSL,
  TSR_REJECT_FUSED_WGSL,
  TSR_REJECT_WGSL,
  TSR_RESOLVE_FRAGMENT_WGSL,
  TSR_RESOLVE_WGSL,
  TSR_RESURRECT_CLAMP_FRAGMENT_WGSL,
  TSR_RESURRECT_CLAMP_MEASURE_WGSL,
  TSR_RESURRECT_CLAMP_WGSL,
  TSR_RESURRECT_GUIDE_FRAGMENT_WGSL,
  TSR_RESURRECT_GUIDE_WGSL,
  TSR_RESURRECT_MEASURE_FRAGMENT_WGSL,
  TSR_RESURRECT_MEASURE_WGSL,
  TSR_SPATIAL_FRAGMENT_WGSL,
  TSR_SPATIAL_WGSL,
} from '../tsr-source.js';

interface Layout {
  readonly size: number;
  readonly align: number;
}

const SRC = join(dirname(fileURLToPath(import.meta.url)), '..');
const roundUp = (align: number, value: number) => Math.ceil(value / align) * align;

function wgslFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return entry.name === '__tests__' ? [] : wgslFiles(path);
    return entry.name.endsWith('.wgsl') ? [path] : [];
  });
}

function splitTopLevel(text: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '<' || c === '(') depth++;
    else if (c === '>' || c === ')') depth--;
    else if (c === ',' && depth === 0) {
      parts.push(text.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(text.slice(start));
  return parts.map((part) => part.trim()).filter((part) => part.length > 0);
}

// Preprocessor directive lines are dropped, so every conditional member counts.
const stripNonCode = (source: string) => source.replace(/\/\/.*$|^\s*#.*$/gm, '');

const SCALARS: Record<string, string> = { f: 'f32', i: 'i32', u: 'u32' };
function canonical(type: string): string {
  const shorthand = /^(vec[234]|mat[234]x[234])([fiu])$/.exec(type);
  return shorthand ? `${shorthand[1]}<${SCALARS[shorthand[2] ?? 'f']}>` : type;
}

function createLayouter(source: string, modules: ReadonlyMap<string, string>) {
  const declarations = new Map<
    string,
    {
      structs: Map<string, string[]>;
      aliases: Map<string, string>;
      imports: Map<string, string>;
      integerConstants: Map<string, number>;
    }
  >();
  const parse = (owner: string) => {
    const existing = declarations.get(owner);
    if (existing !== undefined) return existing;
    const structs = new Map<string, string[]>();
    const aliases = new Map<string, string>();
    const imports = new Map<string, string>();
    const text = stripNonCode(owner);
    for (const match of text.matchAll(/\bstruct\s+(\w+)\s*\{([^}]*)\}/g)) {
      structs.set(
        match[1] ?? '',
        splitTopLevel(match[2] ?? '').map((member) => {
          const type = member.replace(/@\w+(\([^)]*\))?/g, '').split(':')[1];
          if (type === undefined) throw new Error(`unparsed member ${member} in ${match[1]}`);
          return type.trim();
        }),
      );
    }
    for (const match of text.matchAll(/\balias\s+(\w+)\s*=\s*([^;]+);/g))
      aliases.set(match[1] ?? '', match[2]?.trim() ?? '');
    for (const match of owner.matchAll(/^\s*#import\s+([\w:]+)::(?:\{([^}]+)\}|(\w+))/gm)) {
      const module = match[1] ?? '';
      for (const symbol of (match[2] ?? match[3] ?? '').split(',').map((value) => value.trim()))
        imports.set(symbol, module);
    }
    const integerConstants = new Map<string, number>();
    for (const match of text.matchAll(/\bconst\s+(\w+)\s*(?::\s*[iu]32\s*)?=\s*(\d+)[iu]?\s*;/g)) {
      integerConstants.set(match[1] ?? '', Number(match[2]));
    }
    const result = { structs, aliases, imports, integerConstants };
    declarations.set(owner, result);
    return result;
  };
  const layout = (raw: string, owner = source): Layout => {
    const declared = parse(owner);
    const type = canonical(raw.trim());
    const alias = declared.aliases.get(type);
    if (alias !== undefined) return layout(alias, owner);
    if (/^(f32|i32|u32|atomic<(u32|i32)>)$/.test(type)) return { size: 4, align: 4 };
    const vec = /^vec([234])<\w+>$/.exec(type);
    if (vec) {
      const n = Number(vec[1]);
      return { size: 4 * n, align: n === 2 ? 8 : 16 };
    }
    const mat = /^mat([234])x([234])<f32>$/.exec(type);
    if (mat) {
      const column = layout(`vec${mat[2]}<f32>`, owner);
      return { size: Number(mat[1]) * roundUp(column.align, column.size), align: column.align };
    }
    const array = /^array<(.+),\s*(\d+[iu]?|\w+)>$/.exec(type);
    if (array) {
      const count = array[2] ?? '';
      const length = /^\d/.test(count)
        ? Number.parseInt(count, 10)
        : declared.integerConstants.get(count);
      if (length === undefined) throw new Error(`unknown uniform array length ${count}`);
      const element = layout(array[1] ?? '', owner);
      return {
        size: length * roundUp(element.align, element.size),
        align: element.align,
      };
    }
    const members = declared.structs.get(type);
    if (members === undefined) {
      const imported = declared.imports.get(type);
      if (imported !== undefined) {
        const module = modules.get(imported);
        if (module === undefined) throw new Error(`unknown imported module ${imported}`);
        return layout(type, module);
      }
      throw new Error(`unknown uniform member type ${type}`);
    }
    let offset = 0;
    let align = 1;
    for (const member of members) {
      const field = layout(member, owner);
      offset = roundUp(field.align, offset) + field.size;
      align = Math.max(align, field.align);
    }
    return { size: roundUp(align, offset), align };
  };
  return layout;
}

const composedStages: Readonly<Record<string, readonly string[]>> = {
  'auto-exposure-fragment.wgsl': [AUTO_EXPOSURE_FRAGMENT_WGSL],
  'auto-exposure-meter.wgsl': [AUTO_EXPOSURE_METER_WGSL],
  'tsr-analyze.wgsl': [TSR_ANALYZE_WGSL],
  'tsr-analyze-fragment.wgsl': [TSR_ANALYZE_FRAGMENT_WGSL],
  'tsr-dilate.wgsl': [TSR_DILATE_WGSL, TSR_DILATE_VELOCITY_WGSL],
  'tsr-dilate-fragment.wgsl': [TSR_DILATE_FRAGMENT_WGSL, TSR_DILATE_FRAGMENT_VELOCITY_WGSL],
  'tsr-fast-reject.wgsl': [TSR_FAST_REJECT_WGSL],
  'tsr-fast-reject-fragment.wgsl': [TSR_FAST_REJECT_FRAGMENT_WGSL],
  'tsr-clamp.wgsl': [TSR_CLAMP_WGSL],
  'tsr-clamp-measure.wgsl': [TSR_CLAMP_MEASURE_WGSL],
  'tsr-clamp-fragment.wgsl': [TSR_CLAMP_FRAGMENT_WGSL],
  'tsr-measure.wgsl': [TSR_MEASURE_WGSL],
  'tsr-measure-fragment.wgsl': [TSR_MEASURE_FRAGMENT_WGSL],
  'tsr-moire.wgsl': [TSR_MOIRE_WGSL],
  'tsr-moire-clamp.wgsl': [TSR_MOIRE_CLAMP_WGSL],
  'tsr-moire-clamp-measure.wgsl': [TSR_MOIRE_CLAMP_MEASURE_WGSL],
  'tsr-moire-clamp-fragment.wgsl': [TSR_MOIRE_CLAMP_FRAGMENT_WGSL],
  'tsr-moire-measure.wgsl': [TSR_MOIRE_MEASURE_WGSL],
  'tsr-moire-measure-fragment.wgsl': [TSR_MOIRE_MEASURE_FRAGMENT_WGSL],
  'tsr-moire-update.wgsl': [TSR_MOIRE_UPDATE_WGSL],
  'tsr-moire-update-history.wgsl': [TSR_MOIRE_UPDATE_HISTORY_WGSL],
  'tsr-moire-update-fragment.wgsl': [TSR_MOIRE_UPDATE_FRAGMENT_WGSL],
  'tsr-moire-history.wgsl': [TSR_MOIRE_HISTORY_WGSL],
  'tsr-moire-history-fragment.wgsl': [TSR_MOIRE_HISTORY_FRAGMENT_WGSL],
  'tsr-reject.wgsl': [TSR_REJECT_WGSL],
  'tsr-reject-fused.wgsl': [TSR_REJECT_FUSED_WGSL],
  'tsr-reject-fragment.wgsl': [TSR_REJECT_FRAGMENT_WGSL],
  'tsr-resolve.wgsl': [TSR_RESOLVE_WGSL],
  'tsr-resolve-fragment.wgsl': [TSR_RESOLVE_FRAGMENT_WGSL],
  'tsr-resurrect-clamp.wgsl': [TSR_RESURRECT_CLAMP_WGSL],
  'tsr-resurrect-clamp-measure.wgsl': [TSR_RESURRECT_CLAMP_MEASURE_WGSL],
  'tsr-resurrect-clamp-fragment.wgsl': [TSR_RESURRECT_CLAMP_FRAGMENT_WGSL],
  'tsr-resurrect-guide.wgsl': [TSR_RESURRECT_GUIDE_WGSL],
  'tsr-resurrect-guide-fragment.wgsl': [TSR_RESURRECT_GUIDE_FRAGMENT_WGSL],
  'tsr-resurrect-measure.wgsl': [TSR_RESURRECT_MEASURE_WGSL],
  'tsr-resurrect-measure-fragment.wgsl': [TSR_RESURRECT_MEASURE_FRAGMENT_WGSL],
  'tsr-flicker-luma.wgsl': [TSR_FLICKER_LUMA_WGSL],
  'tsr-flicker-luma-fragment.wgsl': [TSR_FLICKER_LUMA_FRAGMENT_WGSL],
  'tsr-spatial.wgsl': [TSR_SPATIAL_WGSL],
  'tsr-spatial-fragment.wgsl': [TSR_SPATIAL_FRAGMENT_WGSL],
  'tsr-opaque.wgsl': [TSR_OPAQUE_WGSL],
  'tsr-opaque-fragment.wgsl': [TSR_OPAQUE_FRAGMENT_WGSL],
  'tsr-reconstruct.wgsl': [TSR_RECONSTRUCT_WGSL, TSR_RECONSTRUCT_VELOCITY_WGSL],
  'tsr-reconstruct-lean.wgsl': [TSR_RECONSTRUCT_LEAN_WGSL, TSR_RECONSTRUCT_LEAN_HALF_WGSL],
  'tsr-reconstruct-fragment.wgsl': [
    TSR_RECONSTRUCT_FRAGMENT_WGSL,
    TSR_RECONSTRUCT_FRAGMENT_VELOCITY_WGSL,
  ],
};

describe('built-in shaders on WebGL2', () => {
  it('sizes duplicate type names in their defining module and follows explicit imports', () => {
    const shared = '#define_import_path fixture::shared\nstruct Params { value: vec4<f32> }';
    const unrelated =
      '#define_import_path fixture::storage\nstruct Params { rows: array<vec4<u32>> }';
    const modules = new Map([
      ['fixture::shared', shared],
      ['fixture::storage', unrelated],
    ]);
    const imported = createLayouter(
      '#import fixture::shared::Params\nstruct Uniform { params: Params }',
      modules,
    );
    expect(imported('Uniform').size).toBe(16);
    const local = createLayouter('struct Params { value: vec4<f32> }', modules);
    expect(local('Params').size).toBe(16);
    expect(() => createLayouter(unrelated, modules)('Params')).toThrow(
      'unknown uniform member type',
    );
    expect(createLayouter('struct Params { value: f32 }', modules)('Params').size).toBe(4);
    expect(() => createLayouter('', modules)('Missing')).toThrow('unknown uniform member type');
  });
  it('give every uniform binding a 16-byte-multiple span', () => {
    const files = wgslFiles(SRC);
    const sources = files.map((file) => readFileSync(file, 'utf8'));
    const modules = new Map(
      sources.flatMap((source) => {
        const id = /^\s*#define_import_path\s+(\S+)/m.exec(source)?.[1];
        return id === undefined ? [] : [[id, source] as const];
      }),
    );
    const bindings: string[] = [];
    const unaligned: string[] = [];
    files.forEach((file, index) => {
      const name = relative(SRC, file);
      const stages = composedStages[name] ?? [sources[index] ?? ''];
      for (const [variant, source] of stages.entries()) {
        const layout = createLayouter(source, modules);
        for (const match of stripNonCode(source).matchAll(/var<uniform>\s+(\w+)\s*:\s*([^;]+);/g)) {
          const binding = `${name}[${variant}] ${match[1]}`;
          bindings.push(binding);
          const { size } = layout(match[2] ?? '');
          if (size % 16 !== 0) unaligned.push(`${binding}: ${match[2]} = ${size} bytes`);
        }
      }
    });
    expect(bindings.length).toBeGreaterThan(50);
    expect(unaligned).toEqual([]);
  });

  // naga lowers these to GLSL ES 3.1 builtins (findLSB, bitCount, ...), which
  // GLSL ES 3.0 rejects; only compute modules, absent on WebGL2, may use them.
  it('keep GLSL ES 3.1 bit builtins out of raster modules', () => {
    const offenders = wgslFiles(SRC).flatMap((file) => {
      const text = stripNonCode(readFileSync(file, 'utf8'));
      if (text.includes('@compute')) return [];
      const uses = text.match(
        /\b(firstTrailingBit|firstLeadingBit|countOneBits|countTrailingZeros|countLeadingZeros|reverseBits|extractBits|insertBits)\s*\(/g,
      );
      return uses ? [`${relative(SRC, file)}: ${uses.join(' ')}`] : [];
    });
    expect(offenders).toEqual([]);
  });
});
