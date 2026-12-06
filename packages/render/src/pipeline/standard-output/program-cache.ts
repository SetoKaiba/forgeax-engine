import type {
  BindGroup,
  BindGroupEntry,
  BindGroupLayout,
  BindGroupLayoutEntry,
  Buffer,
  PipelineLayout,
  RenderPipeline,
  RhiDevice,
  Sampler,
  ShaderModule,
  TextureView,
} from '@forgeax/engine-rhi';
import {
  bgBuf,
  bglBuf,
  bglSamp,
  bglTex,
  bgSamp,
  bgView,
  STAGE_F,
} from '../../assembly/bgl-helpers';
import type { DeviceScope } from '../../device/device-scope';
import type { RenderPipelineTarget } from '../../render-pipeline';

export interface OutputSourceLayout {
  readonly auxiliary: 3 | 4;
  readonly parameterBytes?: number;
  readonly exposureBytes?: number;
}

export const COLOR_OUTPUT_INPUT: OutputSourceLayout = { auxiliary: 3 };

export interface StandardOutputProgram {
  readonly inputs: OutputSourceLayout;
  readonly device: RhiDevice;
  readonly factory: object;
  readonly createModule: unknown;
  readonly module: ShaderModule;
  readonly variant: string;
  readonly source: string;
  readonly stageLayout: BindGroupLayout | undefined;
  readonly sampleCount: number;
  readonly format: string;
  readonly layout: BindGroupLayout;
  readonly sampler: Sampler;
  readonly pipeline: RenderPipeline;
}

export function programsForScope<T extends StandardOutputProgram>(
  cache: WeakMap<DeviceScope, T[]>,
  scope: DeviceScope | undefined,
  local: T[] | undefined,
): T[] | undefined {
  if (scope === undefined) return local;
  if (!scope.isAlive()) return undefined;
  const current = cache.get(scope);
  if (current !== undefined) return current;
  const programs: T[] = [];
  cache.set(scope, programs);
  scope._adopt('post-effect', programs, () => {
    cache.delete(scope);
    programs.length = 0;
  });
  return programs;
}

export function findOutputProgram<T extends StandardOutputProgram>(
  programs: T[] | undefined,
  device: RhiDevice,
  factory: { readonly createShaderModule: unknown },
  module: ShaderModule,
  source: string,
  variant: string,
  target: RenderPipelineTarget,
  stageLayout?: BindGroupLayout,
): T | undefined {
  return programs?.find(
    (p) =>
      p.device === device &&
      p.factory === factory &&
      p.createModule === factory.createShaderModule &&
      p.module === module &&
      p.source === source &&
      p.variant === variant &&
      p.format === target.format &&
      p.sampleCount === target.sampleCount &&
      p.stageLayout === stageLayout,
  );
}

export function retainOutputProgram<T extends StandardOutputProgram>(
  programs: T[] | undefined,
  scope: DeviceScope | undefined,
  program: T,
  capacity: number,
) {
  if (programs === undefined || (scope !== undefined && !scope.isAlive())) return;
  if (programs.length === capacity) programs.shift();
  programs.push(program);
}

export function getOrCreateOutputProgram<T extends StandardOutputProgram>(options: {
  readonly programs: T[] | undefined;
  readonly scope: DeviceScope | undefined;
  readonly capacity: number;
  readonly device: RhiDevice;
  readonly factory: { readonly createShaderModule: unknown };
  readonly module: ShaderModule;
  readonly source: string;
  readonly variant: string;
  readonly label: string;
  readonly inputs: OutputSourceLayout;
  readonly auxiliary: boolean;
  readonly target: RenderPipelineTarget;
  readonly vertex: string;
  readonly fragment: string;
  readonly constants?: Readonly<Record<string, number>> | undefined;
  readonly stageLayout?: BindGroupLayout | undefined;
  readonly bglLabel?: string | undefined;
  readonly layoutLabel?: string | undefined;
  readonly leadingEmptyGroup?: boolean;
  readonly includeSampleCount?: boolean;
  readonly extra?: Omit<T, keyof StandardOutputProgram>;
}): T {
  const existing = findOutputProgram(
    options.programs,
    options.device,
    options.factory,
    options.module,
    options.source,
    options.variant,
    options.target,
    options.stageLayout,
  );
  if (existing !== undefined) return existing;
  const { device, inputs, target, stageLayout } = options;
  const layout = outputInputLayout(device, inputs, options.auxiliary, options.bglLabel);
  const bindGroupLayouts: BindGroupLayout[] = [
    ...(options.leadingEmptyGroup ? [device.createBindGroupLayout({ entries: [] }).unwrap()] : []),
    layout,
    ...(stageLayout === undefined ? [] : [stageLayout]),
  ];
  const pipelineLayout = device
    .createPipelineLayout({
      ...(options.layoutLabel === undefined ? {} : { label: options.layoutLabel }),
      bindGroupLayouts,
    })
    .unwrap();
  const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' }).unwrap();
  const pipeline = outputPipeline(
    device,
    options.module,
    options.label,
    pipelineLayout,
    target.format,
    options.vertex,
    options.fragment,
    options.includeSampleCount ? target.sampleCount : undefined,
    options.constants,
  );
  const program = {
    inputs,
    device,
    factory: options.factory,
    createModule: options.factory.createShaderModule,
    module: options.module,
    source: options.source,
    variant: options.variant,
    format: target.format,
    sampleCount: target.sampleCount,
    stageLayout,
    layout,
    sampler,
    pipeline,
    ...options.extra,
  } as T;
  retainOutputProgram(options.programs, options.scope, program, options.capacity);
  return program;
}

export const outputPipeline = (
  device: RhiDevice,
  module: ShaderModule,
  label: string,
  layout: PipelineLayout,
  format: GPUTextureFormat,
  vertex: string,
  fragment: string,
  sampleCount?: number,
  constants?: Readonly<Record<string, number>>,
) =>
  device
    .createRenderPipeline({
      label,
      layout,
      vertex: { module, entryPoint: vertex, buffers: [] },
      fragment: {
        module,
        entryPoint: fragment,
        targets: [{ format }],
        ...(constants === undefined ? {} : { constants }),
      },
      primitive: { topology: 'triangle-list' },
      ...(sampleCount === undefined ? {} : { multisample: { count: sampleCount } }),
    })
    .unwrap();

export function outputInputLayout(
  device: RhiDevice,
  inputs: OutputSourceLayout,
  auxiliary: boolean,
  label?: string,
) {
  const entries: BindGroupLayoutEntry[] = [
    bglTex(0, STAGE_F, 'float', '2d'),
    bglSamp(1, STAGE_F, 'filtering'),
    bglBuf(2, STAGE_F, 'uniform', undefined, inputs.parameterBytes),
    ...(inputs.exposureBytes === undefined
      ? []
      : [bglBuf(3, STAGE_F, 'uniform', undefined, inputs.exposureBytes)]),
    ...(auxiliary ? [bglTex(inputs.auxiliary, STAGE_F, 'float', '2d')] : []),
  ];
  return device
    .createBindGroupLayout({ entries, ...(label === undefined ? {} : { label }) })
    .unwrap();
}

export class OutputSourceBinding {
  private program: StandardOutputProgram | undefined;
  private source: TextureView | undefined;
  private parameters: Buffer | undefined;
  private exposure: Buffer | undefined;
  private auxiliary: TextureView | undefined;
  private group: BindGroup | undefined;

  bind(
    program: StandardOutputProgram,
    source: TextureView,
    parameters: Buffer,
    auxiliary: TextureView | undefined,
    exposure?: Buffer,
  ): BindGroup {
    if (
      this.group !== undefined &&
      this.program === program &&
      this.source === source &&
      this.parameters === parameters &&
      this.auxiliary === auxiliary &&
      this.exposure === exposure
    )
      return this.group;
    const entries: BindGroupEntry[] = [
      bgView(0, source),
      bgSamp(1, program.sampler),
      bgBuf(2, parameters),
      ...(program.inputs.exposureBytes === undefined
        ? []
        : [bgBuf(3, exposure ?? parameters, undefined, program.inputs.exposureBytes)]),
      ...(auxiliary === undefined ? [] : [bgView(program.inputs.auxiliary, auxiliary)]),
    ];
    const group = program.device.createBindGroup({ layout: program.layout, entries }).unwrap();
    this.program = program;
    this.source = source;
    this.parameters = parameters;
    this.auxiliary = auxiliary;
    this.exposure = exposure;
    this.group = group;
    return group;
  }
}
