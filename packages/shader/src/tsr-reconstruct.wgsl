@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var dilated: texture_2d<f32>;
@group(0) @binding(2) var previousColor: texture_2d<f32>;
@group(0) @binding(3) var previousTemporal: texture_2d<f32>;
@group(0) @binding(4) var previousMetadata: texture_2d<f32>;
@group(0) @binding(5) var decision: texture_2d<f32>;
@group(0) @binding(6) var secondary: texture_2d<f32>;
@group(0) @binding(7) var coverage: texture_2d<f32>;
@group(0) @binding(8) var spatial: texture_2d<f32>;
@group(0) @binding(9) var resurrectedColor: texture_2d<f32>;
@group(0) @binding(10) var resurrectedMetadata: texture_2d<f32>;
@group(0) @binding(11) var dilatedEdge: texture_2d<f32>;
@group(0) @binding(12) var linearSampler: sampler;
@group(0) @binding(13) var<uniform> params: TsrParams;
@group(0) @binding(14) var colorOutput: texture_storage_2d<rgba16float, write>;
@group(0) @binding(15) var temporalOutput: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var metadataOutput: texture_storage_2d<rgba8unorm, write>;

// Packed FP16 cooperative read cache: 4,900 bytes (+ 512 B for half variant), down from 8,244 B.
// Eliminates the first workgroupBarrier() and 6 coordinate LDS arrays by deriving tile bounds directly.
var<workgroup> reconstructSceneTile: array<vec2<u32>, 169>;
var<workgroup> reconstructCoverageTile: array<vec2<u32>, 225>;
var<workgroup> reconstructCoverageRows: array<vec2<u32>, 120>;
var<workgroup> reconstructSecondaryTile: array<f32, 196>;
var<workgroup> reconstructCoverageX: array<i32, 8>;
var<workgroup> reconstructCoverageY: array<i32, 8>;
var<workgroup> coverageNeedsRows: atomic<u32>;

fn tsrPackRgba16(v: vec4<f32>) -> vec2<u32> {
  return tsrStoreLds4(tsrToH4(v));
}
fn tsrUnpackRgba16(p: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(tsrLoadLds4(p));
}

fn tsrCoverageGeometry(center: vec2<i32>, radius: i32, origin: vec2<i32>, column: u32) -> TsrGeometry {
  let extent = textureDimensions(coverage);
  let centerLocal = center - origin;
  var packed = tsrUnpackRgba16(reconstructCoverageTile[u32(centerLocal.y * 15 + centerLocal.x)]);
  if (packed.z >= 0.0 && packed.w >= 1.0) { return TsrGeometry(packed, false); }
  var background = packed.z < 0.0;
  var farthest = packed.z;
  for (var y = -radius; y <= radius; y++) {
    let row = clamp(center.y + y, 0, i32(extent.y) - 1) - origin.y;
    let summary = reconstructCoverageRows[u32(row) * 8u + column];
    background = background || (summary.x & 65536u) != 0u;
    farthest = max(farthest, bitcast<f32>(summary.y));
    let selected = summary.x & 65535u;
    if (selected != 65535u) {
      let candidate = tsrUnpackRgba16(reconstructCoverageTile[selected]);
      if (packed.z < 0.0 || candidate.z < packed.z) { packed = candidate; }
    }
  }
  return TsrGeometry(packed, packed.z >= 0.0 && (background || farthest - packed.z > 0.0025 + packed.z * 0.01));
}

fn tsrCachedScene(p: vec2<i32>, origin: vec2<i32>) -> vec4<f32> {
  let local = p - origin;
  return tsrUnpackRgba16(reconstructSceneTile[u32(local.y * 13 + local.x)]);
}
fn tsrLoadInputDecision(p: vec2<i32>) -> vec4<f32> { return textureLoad(decision, p, 0); }
fn tsrLoadInputDilated(p: vec2<i32>) -> vec4<f32> { return textureLoad(dilated, p, 0); }
fn tsrLoadInputDilatedEdgeB(p: vec2<i32>) -> f32 { return textureLoad(dilatedEdge, p, 0).b; }
fn tsrLoadInputSpatial(p: vec2<i32>) -> vec4<f32> { return textureLoad(spatial, p, 0); }

fn tsrSecondaryReactive(center: vec2<i32>, origin: vec2<i32>, cached: bool) -> f32 {
  var reactive = 0.0;
  let extent = vec2<i32>(textureDimensions(secondary));
  if (cached) {
    for (var y = -3; y <= 3; y++) {
      let py = clamp(center.y + y, 0, extent.y - 1) - origin.y;
      for (var x = -3; x <= 3; x++) {
        let px = clamp(center.x + x, 0, extent.x - 1) - origin.x;
        reactive = max(reactive, reconstructSecondaryTile[u32(py * 14 + px)]);
      }
    }
    return reactive;
  }
  for (var y = -3; y <= 3; y++) {
    for (var x = -3; x <= 3; x++) {
      let p = clamp(center + vec2<i32>(x, y), vec2<i32>(0), extent - 1);
      reactive = max(reactive, textureLoad(secondary, p, 0).r);
    }
  }
  return reactive;
}

@compute @workgroup_size(8, 8)
fn tsr_reconstruct(@builtin(global_invocation_id) id: vec3<u32>,
  @builtin(workgroup_id) group: vec3<u32>,
  @builtin(local_invocation_index) lane: u32) {
  let size = textureDimensions(colorOutput);
  let sizeF = vec2<f32>(size);
  let samplePixel = min(id.xy, size - vec2<u32>(1u));
  let sceneSize = textureDimensions(scene);
  let coverageSize = textureDimensions(coverage);
  let secondarySize = textureDimensions(secondary);
  let input = tsrReconstructionInput(samplePixel, size);

  let firstPixel = min(group.xy * 8u, size - vec2<u32>(1u));
  let lastPixel = min(group.xy * 8u + vec2<u32>(7u), size - vec2<u32>(1u));
  let firstUv = (vec2<f32>(firstPixel) + 0.5) / sizeF;
  let lastUv = (vec2<f32>(lastPixel) + 0.5) / sizeF;
  let firstCurUv = firstUv + params.jitter;
  let lastCurUv = lastUv + params.jitter;

  let inputOrigin = tsrPixel(firstCurUv, sceneSize) - vec2<i32>(2);
  let inputLast = tsrPixel(lastCurUv, sceneSize) + vec2<i32>(2);
  let inputFootprint = inputLast - inputOrigin + vec2<i32>(1);
  let maxScene = vec2<i32>(sceneSize) - vec2<i32>(1);
  for (var n = lane; n < u32(inputFootprint.y) * 13u; n += 64u) {
    let ny = (n * 5042u) >> 16u;
    let nx = n - ny * 13u;
    if (i32(nx) >= inputFootprint.x) { continue; }
    let p = clamp(inputOrigin + vec2<i32>(i32(nx), i32(ny)), vec2<i32>(0), maxScene);
    reconstructSceneTile[n] = tsrPackRgba16(textureLoad(scene, p, 0));
  }

  let secondaryOrigin = tsrPixel(firstUv, secondarySize) - vec2<i32>(3);
  let secondaryLast = tsrPixel(lastUv, secondarySize) + vec2<i32>(3);
  let secondaryFootprint = secondaryLast - secondaryOrigin + vec2<i32>(1);
  let useSecondaryCache = params.hasSecondary != 0u && secondaryFootprint.x <= 14 && secondaryFootprint.y <= 14;
  if (useSecondaryCache) {
    let secSize = vec2<i32>(secondarySize);
    for (var n = lane; n < u32(secondaryFootprint.y) * 14u; n += 64u) {
      let ny = (n * 4682u) >> 16u;
      let nx = n - ny * 14u;
      if (i32(nx) >= secondaryFootprint.x) { continue; }
      let p = clamp(secondaryOrigin + vec2<i32>(i32(nx), i32(ny)), vec2<i32>(0), secSize - 1);
      reconstructSecondaryTile[n] = textureLoad(secondary, p, 0).r;
    }
  }

  let ratio = vec2<f32>(coverageSize) / params.inputSize;
  let coverageRadius = min(3, i32(ceil(max(ratio.x, ratio.y))));
  var coverageOrigin = vec2<i32>(0);
  if (params.hasCoverage != 0u) {
    if (lane == 0u) { atomicStore(&coverageNeedsRows, 0u); }
    if (lane < 8u) { reconstructCoverageX[lane] = input.coveragePixel.x; }
    if ((lane & 7u) == 0u) { reconstructCoverageY[lane >> 3u] = input.coveragePixel.y; }
    workgroupBarrier();
    coverageOrigin = vec2<i32>(reconstructCoverageX[0], reconstructCoverageY[0]) - vec2<i32>(coverageRadius);
    let coverageLast = vec2<i32>(reconstructCoverageX[7], reconstructCoverageY[7]) + vec2<i32>(coverageRadius);
    let coverageFootprint = coverageLast - coverageOrigin + vec2<i32>(1);
    let maxCov = vec2<i32>(coverageSize) - vec2<i32>(1);
    var needsRows = false;
    for (var n = lane; n < u32(coverageFootprint.y) * 15u; n += 64u) {
      let ny = (n * 4370u) >> 16u;
      let nx = n - ny * 15u;
      if (i32(nx) >= coverageFootprint.x) { continue; }
      let p = clamp(coverageOrigin + vec2<i32>(i32(nx), i32(ny)), vec2<i32>(0), maxCov);
      let packedCoverage = textureLoad(coverage, p, 0);
      reconstructCoverageTile[n] = tsrPackRgba16(packedCoverage);
      needsRows = needsRows || packedCoverage.z < 0.0 || packedCoverage.w < 1.0;
    }
    if (needsRows) { atomicOr(&coverageNeedsRows, 1u); }
    workgroupBarrier();
    let rows = reconstructCoverageY[7] + coverageRadius - coverageOrigin.y + 1;
    let count = select(0u, u32(rows) * 8u, atomicLoad(&coverageNeedsRows) != 0u);
    for (var n = lane; n < count; n += 64u) {
      let column = n & 7u;
      let row = n >> 3u;
      let xCenter = reconstructCoverageX[column];
      let pCenter = clamp(vec2<i32>(xCenter, coverageOrigin.y + i32(row)), vec2<i32>(0), maxCov);
      let localCenter = pCenter - coverageOrigin;
      var farthest = tsrUnpackRgba16(reconstructCoverageTile[u32(localCenter.y * 15 + localCenter.x)]).z;
      var background = false;
      var selected = 65535u;
      var nearestDepth = 0.0;
      for (var x = -coverageRadius; x <= coverageRadius; x++) {
        let pixel = clamp(pCenter + vec2<i32>(x, 0), vec2<i32>(0), maxCov);
        let local = pixel - coverageOrigin;
        let index = u32(local.y * 15 + local.x);
        let candidate = tsrUnpackRgba16(reconstructCoverageTile[index]);
        background = background || candidate.z < 0.0;
        farthest = max(farthest, candidate.z);
        if (candidate.z >= 0.0 && candidate.w < 2.0 && (selected == 65535u || candidate.z < nearestDepth)) {
          selected = index;
          nearestDepth = candidate.z;
        }
      }
      reconstructCoverageRows[n] = vec2<u32>(selected | select(0u, 65536u, background), bitcast<u32>(farthest));
    }
  }
  workgroupBarrier();

  let inside = all(id.xy < size);
  // TSR_RECONSTRUCTION_EDGE_GUARD
  let result = tsrReconstruct(input, size, inputOrigin, coverageOrigin, secondaryOrigin, useSecondaryCache);
  if (inside) {
    let pixel = vec2<i32>(id.xy);
    textureStore(colorOutput, pixel, result.color);
    textureStore(temporalOutput, pixel, result.temporal);
    textureStore(metadataOutput, pixel, result.metadata);
  }
  tsrPublishHalf(id.xy, lane, size, result.color);
}
