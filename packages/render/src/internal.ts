// Non-stable implementation seam for engine-owned consumers and tests.

export function renderGraphCompileCount(): number {
  return 0;
}

export { deviceOptionsForAdapter } from './assembly/device-feature-admission';
export {
  createDynamicGeometrySourceHost,
  type DynamicGeometryResidencyPort,
  meshTransfers,
} from './assembly/dynamic-geometry-host';
export type { PublishedLevelPreparation } from './assembly/published-level-preparation';
export {
  isObsoleteSourceViewFailure,
  type SourceViewPreparation,
} from './assembly/source-view-preparation';
export { assertCameraProjectionOffset, validateCameraPerspectiveFov } from './components/camera';
export { assertTextureMipSkip } from './device/texture-mip-skip';
export { createLightResourceUnavailable } from './errors/render';
export { renderMaterialContext } from './extract/material-context';
export {
  type FullscreenRenderFeatureDeclaration,
  fullscreenRenderFeatureDeclaration,
} from './features/fullscreen';
export {
  isOwnedRenderFeatureProgramData,
  ownRenderFeatureProgramData,
  type RenderFeatureNativePlanBuilder,
  type RenderFeatureNativePlanToken,
} from './features/prepared-gpu-work';
export { markWorldTransformsPrePropagated } from './kernel/pre-propagated-worlds';
export { sourceMaterialProgramDemand } from './material-program-selection';
export { resolveMeshMaterialBindings } from './mesh-material-bindings';
export { prepareAssetPatch } from './publication/asset-patch';
export { encodeClosedLevelRows, sameClosedLevelRows } from './publication/closed-level-rows';
export type {
  MeshPipelinePreparation,
  PublishedAssetVersion,
  RenderPublication,
  RenderPublicationRows,
} from './publication/contract';
export {
  collectPublicationDependencies,
  publicationDependencies,
} from './publication/dependencies';
export {
  INSTANCE_TRANSFORM_FLOATS,
  InstanceTransformReceiverStore,
  type PublishedInstanceTransforms,
  type StagedInstanceTransforms,
  stagePublishedInstanceTransforms,
} from './publication/instance-transforms';
export { captureMeshPipelinePreparation } from './publication/mesh-pipeline-preparation';
export {
  isPackedRowsMesh,
  meshAttributeChannels,
  type PackedRowsMesh,
  packedRowsEligible,
} from './publication/packed-rows-mesh';
export { captureLevelMaterialPrograms, installPublicationPrograms } from './publication/programs';
export {
  applyReceivedActiveCamera,
  applyReceivedAssetPatch,
  receivedAssetRank,
  remapReceivedAsset,
  samplesReceivedTarget,
} from './publication/received-assets';
export {
  adoptWorkerPublicationMaterials,
  ownReceivedPublicationMaterials,
} from './publication/received-materials';
export {
  type ClosedLevelAssetHold,
  type ClosedLevelAssetPayload,
  type ClosedLevelAssetPublication,
  decodeClosedLevelRows,
} from './publication/receiver';
export {
  decodeRenderPublication,
  encodeRenderPublication,
  prepareRenderPublicationTransfer,
  publicationAssetPayloadTransfers,
  renderPublicationTiming,
} from './publication/record';
export { RENDER_WORLD_COMPONENTS } from './publication/render-world-components';
export { ReplicaInstanceTransformRehydrator } from './publication/replica-media';
export {
  type GpuPassTimingIntervalSummary,
  summarizeGpuPassTimingIntervals,
} from './record/gpu-pass-timing/parser';
export {
  buildRectAreaWorldFrame,
  prepareExtractContext,
  rectAreaFacesPoint,
} from './render-system-extract';
export { prepareSourceMeshPrograms } from './render-system-extract-tail';
export { LocalMeshSource } from './scene/local-mesh-source';
export * from './scene/prepared-mesh-source';
export type { PublishedLevelMeshInput } from './scene/published-mesh-source';
export {
  type StagedMeshSource,
  StagedMeshSourceError,
  type StagedMeshSourceFailure,
  type StagedMeshSourceStatus,
} from './scene/staged-mesh-source';
export { type StreamingMaterialRejection, streamingMaterialRejection } from './streaming-material';
export * from './water/underwater-feature';
export { createWaterInfoSourceFeature } from './water/water-info-feature';
export {
  WATER_INFO_FEATURE_IDENTITY,
  type WaterInfoPublicationInput,
} from './water/water-info-publication-work';
