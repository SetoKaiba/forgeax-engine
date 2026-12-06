import { type Mat4, mat4 } from '@forgeax/engine-math';
import type {
  GraphBuffer,
  GraphTextureView,
  RenderGraphBuilder,
  RenderGraphError,
} from '@forgeax/engine-render-graph';
import type {
  BindGroup,
  BindGroupEntry,
  BindGroupLayoutEntry,
  PipelineLayout,
  RenderPipeline,
  RhiDevice,
  RhiRenderPassEncoder,
  Sampler,
  ShaderModule,
} from '@forgeax/engine-rhi';
import { RhiError } from '@forgeax/engine-rhi';
import { ok, type Result, shaderSourceDescriptor } from '@forgeax/engine-types';
import {
  bgBuf,
  bglBuf,
  bglSamp,
  bglTex,
  bgSamp,
  bgView,
  createFullscreenRenderPipeline,
  getOrInit,
  STAGE_F,
  STAGE_VF,
} from '../assembly/bgl-helpers';
import { jitterCameraProjection } from '../camera-projection';
import { DirectionalShadowFilterValue } from '../components/directional-shadow-filter';
import { GPU_BUFFER_USAGE_COPY_DST, GPU_BUFFER_USAGE_UNIFORM } from '../gpu-usage';
import { isReflectedTransform } from '../material-render-state';
import { computeProjectionMatrix, computeViewMatrix } from '../record/helpers';
import { getOrCreateFromChain } from '../record/mesh-ssbo';
import type { _InternalRenderPipelineContext } from '../record/render-context';
import { SHADOW_CASTER_BUFFER_SIZE } from '../record/shadow-caster-uniforms';
import { SHADOW_PARAMS_BYTES, VIEW_UNIFORM_BYTES } from '../record/view-ubo';
import {
  createRenderPipelineTarget,
  type RenderPipelineFrame,
  type RenderPipelineTarget,
} from '../render-pipeline';
import type { PointLightSnapshot, SpotLightSnapshot } from '../render-system-extract';
import { SCREEN_AO_UNIFORM_BYTES } from '../ssao-uniform';
import { forwardPunctualShadowPlan } from './forward-punctual-shadow-plan';
import {
  currentForwardShadowReceiver,
  type ForwardShadowAdmission,
} from './forward-shadow-admission';
import { prepareForwardShadowBounds } from './forward-shadow-projection-bounds';
import { sceneViewImport } from './gpu-occlusion';

export const FORWARD_DIRECTIONAL_SHADOW_PASS = 'forward-directional-shadow';

interface ForwardShadowProjectionInput {
  readonly admission: Extract<ForwardShadowAdmission, { mode: 'screen' }>;
  readonly depth: RenderPipelineTarget;
  readonly ao?: RenderPipelineTarget | undefined;
  readonly inlineAo?: ForwardInlineSsao | undefined;
  readonly directional?: RenderPipelineTarget | undefined;
  readonly point?: RenderPipelineTarget | undefined;
  readonly spot?: RenderPipelineTarget | undefined;
  readonly lightData?: GraphBuffer | undefined;
  readonly sunSize: number;
  readonly spotSize: number;
}

export interface ForwardInlineSsao {
  readonly parameters: GraphBuffer;
  readonly hzb: GraphTextureView;
}

const recordingShadowAdmission = (
  frame: _InternalRenderPipelineContext,
  installed: ForwardShadowProjectionInput['admission'],
) => {
  const current = currentForwardShadowReceiver(frame.frameState);
  return current?.mode === 'screen' ? current : installed;
};

const uniformDesc = (size: number) => ({
  size,
  usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
});

export function addForwardDirectionalShadow(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  input: ForwardShadowProjectionInput,
): Result<RenderPipelineTarget, RenderGraphError> {
  const { admission, lightData } = input;
  const ao = admission.ambientOcclusion ? input.ao : undefined;
  const inlineAo = admission.ambientOcclusion ? input.inlineAo : undefined;
  const neutral =
    input.directional === undefined &&
    !admission.contact &&
    lightData === undefined &&
    ao === undefined &&
    inlineAo === undefined;
  const output = createRenderPipelineTarget(graph, FORWARD_DIRECTIONAL_SHADOW_PASS, {
    format: admission.format,
    size: neutral ? { width: 1, height: 1 } : admission,
  });
  if (!output.ok) return output;
  if (neutral) {
    const pass = graph.addRasterPass(FORWARD_DIRECTIONAL_SHADOW_PASS, {
      accesses: [{ resource: output.value.view, usage: 'color-attachment' }],
      colorAttachments: [
        {
          view: output.value.view,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 1, g: 1, b: 1, a: 1 },
        },
      ],
      encodeDirect: () => {},
    });
    return pass.ok ? output : pass;
  }
  return addShadowProjection(graph, input, output.value, ao, inlineAo);
}

function addShadowProjection(
  graph: RenderGraphBuilder<RenderPipelineFrame>,
  input: ForwardShadowProjectionInput,
  output: RenderPipelineTarget,
  ao: RenderPipelineTarget | undefined,
  inlineAo: ForwardInlineSsao | undefined,
): Result<RenderPipelineTarget, RenderGraphError> {
  const { admission, point, spot, lightData } = input;
  const drawFullscreen = admission.contact === true || inlineAo !== undefined || ao !== undefined;
  const depth = graph.view(input.depth.texture, { dimension: '2d', aspect: 'depth-only' });
  if (!depth.ok) return depth;
  const view = sceneViewImport(graph)();
  if (!view.ok) return view;
  const casterPolicy = graph.importBuffer(
    'forward-shadow-caster-policy',
    uniformDesc(SHADOW_CASTER_BUFFER_SIZE),
    (frame) => (frame as _InternalRenderPipelineContext).pipelineState.shadowCasterCascadeBuffer,
  );
  if (!casterPolicy.ok) return casterPolicy;
  const shadowParams =
    !admission.punctual?.point && admission.punctual?.spot !== 'uniform'
      ? undefined
      : graph.importBuffer(
          'forward-punctual-shadow-params',
          uniformDesc(SHADOW_PARAMS_BYTES),
          (frame) => (frame as _InternalRenderPipelineContext).pipelineState.shadowParamsBuffer,
        );
  if (shadowParams?.ok === false) return shadowParams;
  const matrixBuffer = graph.createBuffer('forward-screen-to-shadow-matrices', {
    size: FORWARD_SHADOW_MATRIX_BYTES,
  });
  if (!matrixBuffer.ok) return matrixBuffer;
  const matrices = prepareForwardShadowMatrices(admission, input.sunSize, input.spotSize);
  const bounds = prepareForwardShadowBounds();
  const upload = graph.addCopyPass('forward-shadow-prepare-matrices', {
    accesses: [{ resource: matrixBuffer.value, usage: 'copy-dst' }],
    encodeDirect: (_encoder, frame, resources) => {
      const internal = frame as _InternalRenderPipelineContext;
      const active = recordingShadowAdmission(internal, admission);
      const staging = matrices.update(internal, active);
      staging.set(
        [
          Number(input.directional !== undefined),
          Number(active.contact === true),
          (frame.camera.temporal?.temporalFrameIndex ?? 0) % 64,
          inlineAo !== undefined ? 1 : ao !== undefined ? 2 : 0,
        ],
        staging.length - 4,
      );
      frame.runtime.device.queue
        .writeBuffer(resources.buffer(matrixBuffer.value).unwrap(), 0, staging)
        .unwrap();
    },
  });
  if (!upload.ok) return upload;
  let program: ReturnType<typeof prepareForwardShadowProjection> | undefined;
  const added = graph.addRasterPass(FORWARD_DIRECTIONAL_SHADOW_PASS, {
    accesses: [
      { resource: view.value, usage: 'uniform-read' },
      { resource: matrixBuffer.value, usage: 'uniform-read' },
      { resource: casterPolicy.value, usage: 'uniform-read' },
      ...(inlineAo === undefined
        ? []
        : [
            { resource: inlineAo.parameters, usage: 'uniform-read' as const },
            { resource: inlineAo.hzb, usage: 'sampled-read' as const },
          ]),
      ...[input.directional, point, spot, ao].flatMap((t) =>
        t === undefined ? [] : [{ resource: t.view, usage: 'sampled-read' as const }],
      ),
      { resource: depth.value, usage: 'sampled-read' },
      { resource: input.depth.view, usage: 'depth-stencil-read' },
      ...(shadowParams === undefined
        ? []
        : [{ resource: shadowParams.value, usage: 'uniform-read' as const }]),
      ...(lightData === undefined ? [] : [{ resource: lightData, usage: 'storage-read' as const }]),
      { resource: output.view, usage: 'color-attachment' },
    ],
    colorAttachments: [
      {
        view: output.view,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 1, g: 1, b: 1, a: 1 },
      },
    ],
    depthStencilAttachment: {
      view: input.depth.view,
      depthReadOnly: true,
      ...(input.depth.format.includes('stencil') ? { stencilReadOnly: true } : {}),
    },
    encodeDirect: (pass, frame, resources) => {
      const internal = frame as _InternalRenderPipelineContext;
      program ??= prepareForwardShadowProjection(internal, input, drawFullscreen);
      const current = program;
      const device = frame.runtime.device;
      const viewBuffer = resources.buffer(view.value).unwrap();
      const casterBuffer = resources.buffer(casterPolicy.value).unwrap();
      const directional =
        input.directional === undefined
          ? internal.pipelineState.shadowArrayFallbackTextureView
          : resources.textureView(input.directional.view).unwrap();
      if (input.directional !== undefined)
        internal.frameState.frameOutputs.directionalShadowView = directional;
      const sceneDepth = resources.textureView(depth.value).unwrap();
      const pointDepth =
        point === undefined ? undefined : resources.textureView(point.view).unwrap();
      const spotDepth = spot === undefined ? undefined : resources.textureView(spot.view).unwrap();
      if (spotDepth !== undefined) internal.frameState.frameOutputs.spotShadowView = spotDepth;
      const params =
        shadowParams === undefined ? undefined : resources.buffer(shadowParams.value).unwrap();
      const rowBuffer = lightData === undefined ? undefined : resources.buffer(lightData).unwrap();
      const screenToShadow = resources.buffer(matrixBuffer.value).unwrap();
      const aoParameters =
        inlineAo === undefined ? screenToShadow : resources.buffer(inlineAo.parameters).unwrap();
      const aoTexture =
        inlineAo !== undefined
          ? resources.textureView(inlineAo.hzb).unwrap()
          : ao === undefined
            ? frame.pipelineState.defaultWhiteTextureView
            : resources.textureView(ao.view).unwrap();
      const viewGroup = getOrCreateFromChain(
        current.viewGroups,
        [
          viewBuffer,
          casterBuffer,
          directional,
          pointDepth,
          spotDepth,
          params,
          aoParameters,
          aoTexture,
        ].filter((r) => r !== undefined),
        'forward-shadow-projection-view',
        () =>
          device
            .createBindGroup({
              layout: current.view,
              entries: [
                bgBuf(0, viewBuffer, undefined, VIEW_UNIFORM_BYTES),
                bgSamp(4, current.sampler),
                ...shadowDepthSamplerBindEntries(
                  device.caps.storageBuffer,
                  current.projectionDepthSampler,
                ),
                bgView(3, directional),
                bgBuf(7, casterBuffer, undefined, SHADOW_CASTER_BUFFER_SIZE),
                bgBuf(14, aoParameters, undefined, SCREEN_AO_UNIFORM_BYTES),
                bgView(16, aoTexture),
                ...(pointDepth === undefined ? [] : [bgView(5, pointDepth)]),
                ...(spotDepth === undefined ? [] : [bgView(8, spotDepth)]),
                ...(params === undefined ? [] : [bgBuf(6, params)]),
              ],
            })
            .unwrap(),
        internal.bindGroupCounts,
      );
      const geometryGroup = getOrCreateFromChain(
        current.geometryGroups,
        rowBuffer === undefined
          ? [sceneDepth, screenToShadow]
          : [sceneDepth, screenToShadow, rowBuffer],
        'forward-shadow-projection-geometry',
        () =>
          device
            .createBindGroup({
              layout: current.geometry,
              entries: [
                bgView(0, sceneDepth),
                bgBuf(1, screenToShadow),
                bgSamp(3, current.projectionDepthSampler),
                ...(rowBuffer === undefined ? [] : [bgBuf(2, rowBuffer)]),
              ],
            })
            .unwrap(),
        internal.bindGroupCounts,
      );
      pass.setBindGroup(0, viewGroup, [internal.viewBindGroupDynamicOffset ?? 0]);
      pass.setBindGroup(1, geometryGroup);
      if (current.directional !== undefined) {
        pass.setViewport(
          0,
          0,
          admission.width,
          admission.height,
          drawFullscreen ? 0 : matrices.farDepth(internal),
          1,
        );
        pass.setPipeline(current.directional);
        pass.draw(3);
      }
      if (rowBuffer !== undefined)
        recordPunctualShadows(
          pass,
          internal,
          current,
          recordingShadowAdmission(internal, admission),
          matrices,
          bounds,
        );
    },
  });
  return added.ok ? ok(output) : added;
}

const shadowDepthSamplerBindEntries = (
  storageBuffer: boolean,
  sampler: Sampler,
): BindGroupEntry[] => (storageBuffer ? [bgSamp(26, sampler)] : []);

const viewEntries = (
  input: ForwardShadowProjectionInput,
  storageBuffer: boolean,
): BindGroupLayoutEntry[] => [
  bglBuf(
    0,
    input.lightData === undefined ? STAGE_F : STAGE_VF,
    'uniform',
    true,
    VIEW_UNIFORM_BYTES,
  ),
  bglSamp(4, STAGE_F, 'comparison'),
  ...(storageBuffer ? [bglSamp(26, STAGE_F, 'non-filtering')] : []),
  bglTex(3, STAGE_F, 'depth', '2d-array'),
  bglBuf(7, STAGE_F),
  bglBuf(14, STAGE_F, 'uniform', undefined, SCREEN_AO_UNIFORM_BYTES),
  bglTex(16, STAGE_F, 'unfilterable-float'),
  ...(input.point === undefined ? [] : [bglTex(5, STAGE_F, 'depth', 'cube-array')]),
  ...(input.spot === undefined ? [] : [bglTex(8, STAGE_F, 'depth', '2d-array')]),
  ...(input.admission.punctual?.point || input.admission.punctual?.spot === 'uniform'
    ? [bglBuf(6, STAGE_F)]
    : []),
];

function makeProjectionPipeline(
  device: RhiDevice,
  layout: PipelineLayout,
  module: ShaderModule,
  format: 'r8unorm' | 'rgba8unorm',
  vertexEntry: string,
  fragmentEntry: string,
  depthFormat: ForwardShadowProjectionInput['depth']['format'],
  writeMask = 0x1,
  cullMode: 'front' | 'back' | 'none' = 'none',
  always = false,
): RenderPipeline {
  const directional = fragmentEntry === 'fs_main' || fragmentEntry === 'fs_directional_rgba';
  return createFullscreenRenderPipeline(device, {
    label: directional
      ? FORWARD_DIRECTIONAL_SHADOW_PASS
      : `forward-shadow-${fragmentEntry}-${writeMask}`,
    layout,
    module,
    vertexEntry,
    fragmentEntry,
    targets: [{ format, writeMask }],
    cullMode,
    depthStencil: {
      format: depthFormat,
      depthWriteEnabled: false,
      depthCompare: always ? 'always' : directional ? 'less-equal' : 'greater-equal',
    },
  }).unwrap();
}

function prepareForwardShadowProjection(
  frame: _InternalRenderPipelineContext,
  input: ForwardShadowProjectionInput,
  drawFullscreen: boolean,
) {
  const sampler = frame.pipelineState.perPassResources.shadowSampler;
  if (sampler === null)
    throw RhiError.featureNotEnabled(
      'the Forward shadow comparison sampler',
      'Prepare Standard shadow resources before projecting shadows.',
    );
  const source = frame.runtime.standardSceneShaders?.forwardDirectionalShadow;
  const factory = frame.runtime.immediateShaderModuleFactory ?? frame.runtime.shaderModuleFactory;
  if (source === undefined || factory === undefined)
    throw RhiError.featureNotEnabled(
      'the current Forward shadow projection program',
      'Rebuild the Engine shader publication for screen shadow receivers.',
    );
  const device = frame.runtime.device;
  const module = factory
    .createShaderModule(
      shaderSourceDescriptor(source, 'forgeax::engine-forward-directional-shadow'),
    )
    .unwrap();
  const view = device
    .createBindGroupLayout({ entries: viewEntries(input, device.caps.storageBuffer) })
    .unwrap();
  const projectionDepthSampler = device
    .createSampler({ addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' })
    .unwrap();
  const geometry = device
    .createBindGroupLayout({
      entries: [
        bglTex(0, STAGE_F, 'depth'),
        bglBuf(1, STAGE_VF, 'uniform', undefined, FORWARD_SHADOW_MATRIX_BYTES),
        bglSamp(3, STAGE_F, 'non-filtering'),
        ...(input.lightData === undefined ? [] : [bglBuf(2, STAGE_VF, 'read-only-storage')]),
      ],
    })
    .unwrap();
  const layout = device.createPipelineLayout({ bindGroupLayouts: [view, geometry] }).unwrap();
  const { format } = input.admission;
  const directional =
    input.directional === undefined && !drawFullscreen
      ? undefined
      : makeProjectionPipeline(
          device,
          layout,
          module,
          format,
          'vs_main',
          format === 'r8unorm' ? 'fs_main' : 'fs_directional_rgba',
          input.depth.format,
          format === 'r8unorm' ? 0x1 : 0x9,
          'none',
          drawFullscreen,
        );
  const local = new Map<string, RenderPipeline>();
  const punctual = (
    kind: 'point' | 'spot',
    channel: number,
    volume: 'front' | 'back' | undefined,
    fragment: string,
    reflected: boolean,
  ) => {
    const cullMode =
      volume === undefined ? 'none' : reflected === (volume === 'front') ? 'front' : 'back';
    return getOrInit(local, `${fragment}:${channel}:${volume}:${cullMode}`, () =>
      makeProjectionPipeline(
        device,
        layout,
        module,
        'rgba8unorm',
        volume ? `vs_${kind}_volume` : 'vs_punctual',
        fragment,
        input.depth.format,
        1 << channel,
        cullMode,
        volume === 'back',
      ),
    );
  };
  return {
    view,
    geometry,
    directional,
    punctual,
    sampler,
    projectionDepthSampler,
    viewGroups: new WeakMap<object, BindGroup>(),
    geometryGroups: new WeakMap<object, BindGroup>(),
  };
}

function recordPunctualShadows(
  pass: RhiRenderPassEncoder,
  frame: _InternalRenderPipelineContext,
  program: ReturnType<typeof prepareForwardShadowProjection>,
  admission: ForwardShadowProjectionInput['admission'],
  matrices: ReturnType<typeof prepareForwardShadowMatrices>,
  bounds: ReturnType<typeof prepareForwardShadowBounds>,
): void {
  const prepared = frame.standardLighting?.prepared;
  const local = prepared?.local;
  const plan =
    prepared === undefined
      ? undefined
      : forwardPunctualShadowPlan(prepared, admission.directional !== false, admission);
  if (
    plan?.kind !== 'projected' ||
    plan.point !== admission.punctual?.point ||
    plan.spot !== Boolean(admission.punctual?.spot)
  )
    throw RhiError.unavailable(
      'the same light roster for the accepted Forward projection and Cluster rows',
      'Prepare the View graph again after the shadow light roster changes.',
    );
  const reflected = isReflectedTransform(frame.camera.world);
  for (const { kind, slot, channel } of plan.lights) {
    const light = local?.[slot]?.source;
    if (light?.kind !== 'point' && light?.kind !== 'spot') continue;
    const rect = bounds(
      light,
      matrices.worldToClip,
      matrices.spotVolumes,
      admission.width,
      admission.height,
    );
    if (rect === undefined) continue;
    pass.setScissorRect(rect.x, rect.y, rect.width, rect.height);
    pass.setViewport(0, 0, admission.width, admission.height, 0, rect.volume ? 1 : rect.depth);
    pass.setPipeline(
      program.punctual(
        kind,
        channel,
        rect.volume,
        localShadowFragment(light, admission, frame),
        reflected,
      ),
    );
    pass.draw(rect.volume ? (kind === 'point' ? 60 : 36) : 3, 1, 0, slot);
  }
}

function localShadowFragment(
  light: PointLightSnapshot | SpotLightSnapshot,
  admission: ForwardShadowProjectionInput['admission'],
  frame: _InternalRenderPipelineContext,
) {
  if (light.kind === 'point') {
    const shadow = frame.frameState.pointShadowSnapshots.find(
      (c) => c.shadowAtlasLayer === light.shadowAtlasLayer,
    );
    return shadow?.shadowFilter === DirectionalShadowFilterValue.pcf1 ||
      (shadow?.pcfKernelSize ?? 3) <= 1
      ? 'fs_point_basic'
      : 'fs_point';
  }
  if (
    admission.gatherSpot &&
    (light.shadowFilter ?? DirectionalShadowFilterValue.pcfVogel) ===
      DirectionalShadowFilterValue.pcfVogel &&
    (light.pcfKernelSize ?? 3) === 3 &&
    (light.shadowMapAspect ?? 1) === 1
  )
    return 'fs_spot_gather';
  return admission.punctual?.spot === 'compact' ? 'fs_spot_compact' : 'fs_spot';
}

const CASCADE_COUNT = 4;
const SPOT_COUNT = 4;
const MATRIX_FLOATS = (CASCADE_COUNT + SPOT_COUNT * 2) * 16;
const FORWARD_SHADOW_MATRIX_BYTES = (MATRIX_FLOATS + 28) * 4;

function mapClipToUv(matrix: Mat4): void {
  for (let i = 0; i < 16; i += 4) {
    const w = matrix[i + 3] ?? 0;
    matrix[i] = ((matrix[i] ?? 0) + w) * 0.5;
    matrix[i + 1] = (w - (matrix[i + 1] ?? 0)) * 0.5;
  }
}

/** Precompose the shadow projection from the same jittered clip space as View. */
function prepareForwardShadowMatrices(
  admission: Extract<ForwardShadowAdmission, { mode: 'screen' }>,
  sunSize: number,
  spotSize: number,
) {
  const payload = new Float32Array(FORWARD_SHADOW_MATRIX_BYTES / 4);
  const transition = payload.subarray(MATRIX_FLOATS, MATRIX_FLOATS + 4);
  const clipSplits = payload.subarray(MATRIX_FLOATS + 4, MATRIX_FLOATS + 8);
  const clipBlendStarts = payload.subarray(MATRIX_FLOATS + 8, MATRIX_FLOATS + 12);
  const atlas = payload.subarray(MATRIX_FLOATS + 12, MATRIX_FLOATS + 16);
  const spotFade = payload.subarray(MATRIX_FLOATS + 16, MATRIX_FLOATS + 20);
  const pointFade = payload.subarray(MATRIX_FLOATS + 20, MATRIX_FLOATS + 24);
  const projection = mat4.create();
  const worldToClip = mat4.create();
  const clipToWorld = mat4.create();
  const cascades = Array.from({ length: CASCADE_COUNT }, (_, i) => mat4.view(payload, i));
  const spots = Array.from({ length: SPOT_COUNT }, (_, i) => mat4.view(payload, CASCADE_COUNT + i));
  const spotVolumes = Array.from({ length: SPOT_COUNT }, (_, i) =>
    mat4.view(payload, CASCADE_COUNT + SPOT_COUNT + i),
  );
  const shadowToWorld = mat4.create();
  const clipDepth = (distance: number): number => {
    const z = (projection[14] ?? 0) - distance * (projection[10] ?? 0);
    const w = (projection[15] ?? 0) - distance * (projection[11] ?? 0);
    return w > 0 ? Math.max(0, Math.min(1, z / w)) : 0;
  };
  function packCascades(frame: _InternalRenderPipelineContext) {
    const info = frame.forwardShadowCascades;
    if (info === undefined) return;
    const axialDepth =
      projection[2] === 0 && projection[3] === 0 && projection[6] === 0 && projection[7] === 0;
    const blend = info.cascadeBlend;
    for (const [index, matrix] of (info.lightViewProj ?? []).entries()) {
      const destination = cascades[index];
      if (destination === undefined) continue;
      mat4.multiply(destination, matrix, clipToWorld);
      mapClipToUv(destination);
      const offset = index * 4;
      const distance = info.splitPlanes[offset] ?? 0;
      const texelWorld = info.splitPlanes[offset + 1] ?? 0;
      const depthSpan = info.splitPlanes[offset + 2] ?? 0;
      transition[index] = 1 / Math.max(0.00001, (0.5 * texelWorld) / Math.max(depthSpan, 0.00001));
      if (!axialDepth) continue;
      clipSplits[index] = clipDepth(distance);
      clipBlendStarts[index] = clipDepth(distance * (1 - blend));
    }
  }
  function packFade(frame: _InternalRenderPipelineContext, receiver: typeof admission) {
    if (!receiver.viewFade || frame.standardLighting === undefined) return;
    const prepared = frame.standardLighting.prepared;
    const plan = forwardPunctualShadowPlan(prepared, receiver.directional !== false, receiver);
    if (plan.kind !== 'projected') return;
    for (const { slot, fade } of plan.lights) {
      if (fade === undefined) continue;
      const light = prepared.local[slot]?.source;
      if (light?.kind === 'spot') spotFade[light.shadowAtlasTile] = fade;
      if (light?.kind === 'point' && light.shadowAtlasLayer !== undefined)
        pointFade[light.shadowAtlasLayer] = fade;
    }
  }
  const update = (frame: _InternalRenderPipelineContext, receiver = admission): Float32Array => {
    const { camera, frameState } = frame;
    computeProjectionMatrix(camera, projection);
    jitterCameraProjection(projection, projection, camera.temporal?.currentJitterUv);
    computeViewMatrix(camera, worldToClip);
    mat4.multiply(worldToClip, projection, worldToClip);
    mat4.invert(clipToWorld, worldToClip);
    payload.fill(0);
    clipSplits.fill(-1);
    clipBlendStarts.fill(-1);
    spotFade.fill(1);
    pointFade.fill(1);
    const currentSunSize = frame.directionalDepthSize || sunSize;
    atlas[0] = currentSunSize;
    atlas[1] = 1 / currentSunSize;
    atlas[2] = spotSize;
    atlas[3] = 1 / spotSize;
    packCascades(frame);
    packFade(frame, receiver);
    for (const spot of frameState.spotShadowSnapshots) {
      const destination = spots[spot.shadowAtlasTile];
      const volume = spotVolumes[spot.shadowAtlasTile];
      if (destination === undefined || volume === undefined || spot.lightViewProj === undefined)
        continue;
      mat4.multiply(destination, spot.lightViewProj, clipToWorld);
      mapClipToUv(destination);
      if (spot.authoredShadowMatrix !== true)
        mat4.multiply(volume, worldToClip, mat4.invert(shadowToWorld, spot.lightViewProj));
    }
    return payload;
  };
  const farDepth = (frame: _InternalRenderPipelineContext): number => {
    const count = frame.forwardShadowCascades?.cascadeCount ?? 0;
    return Math.max(0, (clipSplits[count - 1] ?? 0) - 1e-5);
  };
  return { update, worldToClip, spotVolumes, farDepth };
}
