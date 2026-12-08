//! Retained SoA RenderScene, FXK1 SceneDelta binary decoder, and DynamicTexture revision tracking.

use crate::handles::{HandleError, SlotTable, INVALID_HANDLE};
use crate::pso::FastBuildHasher;
use std::collections::HashMap;

pub const SCENE_DELTA_MAGIC: u32 = 0x4658_4B31; // "FXK1"
pub const SCENE_DELTA_VERSION: u32 = 2;
pub const SCENE_DELTA_HEADER_BYTES: usize = 64;

pub const DELTA_FLAG_BASELINE: u32 = 1 << 0;
pub const DELTA_FLAG_TEMPORAL_RESET: u32 = 1 << 1;
pub const DELTA_FLAG_CLEAR_SCENE: u32 = 1 << 2;

pub const OP_UPSERT_OBJECTS: u16 = 0x01;
pub const OP_REMOVE_OBJECTS: u16 = 0x02;
pub const OP_SET_TRANSFORMS: u16 = 0x03;
pub const OP_SET_SKIN_JOINTS: u16 = 0x04;
pub const OP_SET_DRAW_PARAMS: u16 = 0x05;
pub const OP_UPDATE_MATERIAL_PARAMS: u16 = 0x06;
pub const OP_UPDATE_MATERIAL_BINDINGS: u16 = 0x07;
pub const OP_SET_LIGHTS: u16 = 0x08;
pub const OP_SET_ENVIRONMENT: u16 = 0x09;
pub const OP_SET_INSTANCES: u16 = 0x0A;

/// Flags encoded in the upper 16 bits of `OP_SET_INSTANCES` `word0`.
pub const INSTANCE_FLAG_HAS_COLORS: u16 = 1 << 0;
pub const INSTANCE_FLAG_WRITE_INDEX: u16 = 1 << 1;
pub const INSTANCE_FLAG_WORLD_SPACE: u16 = 1 << 2;

/// High-bit tag in `PHYS_DRAW*` `first_instance` indicating an `InstanceBatch` offset
/// inside `Scene4BglState`'s pre-filled batch identity region of `instance_rows_buf`.
pub const BATCH_INSTANCE_BIT: u32 = 0x8000_0000;

/// Retained bulk instance batch attached to a single `SceneObject` (`object_id`).
/// Allows a Three.js `InstancedMesh` with tens of thousands of instances to participate
/// in culling and draw-list planning as 1 object row instead of exploding into N rows.
#[derive(Debug, Clone)]
pub struct InstanceBatch {
    pub count: u32,
    pub batch_row_offset: u32,
    pub batch_row_capacity: u32,
    pub dirty: bool,
    pub matrices_local: bool,
    pub write_instance_index: bool,
    pub param_y: f32,
    pub param_z: f32,
    pub matrices: Vec<[f32; 16]>,
    pub colors: Vec<[f32; 3]>,
}

pub const OBJ_FLAG_VISIBLE: u32 = 1 << 0;
pub const OBJ_FLAG_CAST_SHADOW: u32 = 1 << 1;
pub const OBJ_FLAG_RECEIVE_SHADOW: u32 = 1 << 2;
pub const OBJ_FLAG_FRUSTUM_CULLED: u32 = 1 << 3;
pub const OBJ_FLAG_TRANSPARENT: u32 = 1 << 4;
pub const OBJ_FLAG_MASKED: u32 = 1 << 5;
pub const OBJ_FLAG_GPU_DRIVEN: u32 = 1 << 6;

pub const LIGHT_KIND_DIRECTIONAL: u8 = 0;
pub const LIGHT_KIND_POINT: u8 = 1;
pub const LIGHT_KIND_SPOT: u8 = 2;

pub const UPSERT_RECORD_WORDS: usize = 14;
pub const LIGHT_RECORD_WORDS: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaError {
    MalformedHeader,
    VersionMismatch,
    BaseMismatch,
    MalformedPayload,
    InvalidHandle(HandleError),
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SubmeshRange {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub first_vertex: u32,
    pub vertex_count: u32,
}

#[derive(Debug, Clone)]
pub struct MeshMeta {
    pub vertex_layout_id: u16,
    pub index_count: u32,
    pub vertex_count: u32,
    pub is_uint32_index: bool,
    pub topology: u8,
    pub submeshes: Vec<SubmeshRange>,
}

#[derive(Debug, Clone)]
pub struct DynamicTextureMeta {
    pub width: u32,
    pub height: u32,
    pub format: u8,
    pub revision: u32,
    /// Incremented ONLY when physical dimensions/format change (same-size writes keep BindGroup valid).
    pub view_generation: u32,
    pub in_place_updates: u32,
    pub reallocations: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DynamicTextureUpdateOutcome {
    Unchanged = 0,
    UpdatedInPlace = 1,
    Reallocated = 2,
}

#[derive(Debug, Clone)]
pub struct MaterialMeta {
    pub shader_program_id: u32,
    pub layout_family_id: u16,
    pub render_state_bits: u32,
    pub variant_flags: u16,
    pub queue: u16,
    pub param_bytes: Vec<u8>,
    pub param_dirty: bool,
    pub dynamic_tex_refs: Vec<(u32, u32)>, // (dynamic_texture_id, observed_view_generation)
    pub bind_group_generation: u32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LightRecord {
    pub light_id: u32,
    pub kind: u8,
    pub cast_shadow: bool,
    pub cascade_count: u8,
    pub layer_mask: u32,
    pub position: [f32; 3],
    pub range: f32,
    pub direction: [f32; 3],
    pub intensity: f32,
    pub color: [f32; 3],
    pub outer_cone_cos: f32,
    /// Rect: unit half-height axis and length. Others: `[inner_cone_cos, decay, shadow_intensity, 0]`.
    pub extra: [f32; 4],
    /// Emitting source half axis and radius.
    pub source_ext: [f32; 4],
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EnvironmentState {
    pub skylight_color: [f32; 3],
    pub skylight_intensity: f32,
    pub ground_color: [f32; 3],
    pub fog_mode: u32,
    pub fog_density: f32,
    pub fog_height_falloff: f32,
    pub fog_near: f32,
    pub fog_far: f32,
    pub ibl_texture_id: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct DirtyRange {
    pub start_row: u32,
    pub row_count: u32,
}

/// SoA retained render scene: contiguous numeric columns for cache-friendly culling, sorting, and GpuScene packing.
pub struct RetainedRenderScene {
    pub epoch: u32,
    pub revision: u32,
    pub elapsed_seconds: f64,
    pub delta_seconds: f64,
    pub sample_time_seconds: f64,
    pub sort_config_bits: u32,

    // Dense SoA render object columns
    pub object_ids: Vec<u32>,
    pub mesh_ids: Vec<u32>,
    pub submesh_start: Vec<u16>,
    pub submesh_count: Vec<u16>,
    pub material_ids: Vec<u32>,
    pub layer_masks: Vec<u32>,
    pub obj_flags: Vec<u32>,
    pub skin_slots: Vec<u32>,
    pub queues: Vec<u16>,
    pub entity_orders: Vec<u16>,
    pub local_aabb_min: Vec<[f32; 3]>,
    pub local_aabb_max: Vec<[f32; 3]>,
    pub transforms: Vec<[f32; 16]>,
    pub world_aabb_min: Vec<[f32; 3]>,
    pub world_aabb_max: Vec<[f32; 3]>,
    pub draw_params: Vec<[f32; 8]>,
    pub transform_dirty_rows: Vec<u32>,
    transform_dirty_bits: Vec<u64>,
    pub object_to_row: HashMap<u32, usize, FastBuildHasher>,

    // Assets & metadata tables
    pub meshes: SlotTable<MeshMeta>,
    pub textures: SlotTable<(u32, u32, u8)>,
    pub dynamic_textures: SlotTable<DynamicTextureMeta>,
    pub buffers: SlotTable<u32>,
    pub samplers: SlotTable<u32>,
    pub shaders: SlotTable<u32>,
    pub materials: SlotTable<MaterialMeta>,
    pub lights: Vec<LightRecord>,
    pub lights_dirty: bool,
    pub environment: EnvironmentState,
    /// Flat GPU joint palette storage updated incrementally by `OP_SET_SKIN_JOINTS`.
    pub skin_joints: Vec<[f32; 16]>,
    pub skin_dirty_ranges: Vec<(u32, u32)>,
    /// Bulk `InstancedMesh` batches keyed by owning `object_id` (`OP_SET_INSTANCES`).
    pub instance_batches: HashMap<u32, InstanceBatch, FastBuildHasher>,
    pub total_batch_instances: u32,
    live_batch_capacity: u32,
    batch_free_ranges: Vec<(u32, u32)>,
    batch_layout_dirty: bool,
}

impl Default for RetainedRenderScene {
    fn default() -> Self {
        Self::new()
    }
}

impl RetainedRenderScene {
    pub fn new() -> Self {
        Self {
            epoch: 0,
            revision: 0,
            elapsed_seconds: 0.0,
            delta_seconds: 0.0,
            sample_time_seconds: 0.0,
            sort_config_bits: 0,
            object_ids: Vec::with_capacity(1024),
            mesh_ids: Vec::with_capacity(1024),
            submesh_start: Vec::with_capacity(1024),
            submesh_count: Vec::with_capacity(1024),
            material_ids: Vec::with_capacity(1024),
            layer_masks: Vec::with_capacity(1024),
            obj_flags: Vec::with_capacity(1024),
            skin_slots: Vec::with_capacity(1024),
            queues: Vec::with_capacity(1024),
            entity_orders: Vec::with_capacity(1024),
            local_aabb_min: Vec::with_capacity(1024),
            local_aabb_max: Vec::with_capacity(1024),
            transforms: Vec::with_capacity(1024),
            world_aabb_min: Vec::with_capacity(1024),
            world_aabb_max: Vec::with_capacity(1024),
            draw_params: Vec::with_capacity(1024),
            transform_dirty_rows: Vec::with_capacity(256),
            transform_dirty_bits: Vec::with_capacity(16),
            object_to_row: HashMap::with_capacity_and_hasher(1024, FastBuildHasher),
            meshes: SlotTable::with_capacity(256),
            textures: SlotTable::with_capacity(256),
            dynamic_textures: SlotTable::with_capacity(64),
            buffers: SlotTable::with_capacity(256),
            samplers: SlotTable::with_capacity(32),
            shaders: SlotTable::with_capacity(64),
            materials: SlotTable::with_capacity(256),
            lights: Vec::with_capacity(64),
            lights_dirty: false,
            environment: EnvironmentState::default(),
            skin_joints: Vec::with_capacity(64),
            skin_dirty_ranges: Vec::with_capacity(16),
            instance_batches: HashMap::with_capacity_and_hasher(64, FastBuildHasher),
            total_batch_instances: 0,
            live_batch_capacity: 0,
            batch_free_ranges: Vec::with_capacity(16),
            batch_layout_dirty: false,
        }
    }

    #[inline]
    pub fn object_count(&self) -> usize {
        self.object_ids.len()
    }

    pub fn clear_objects(&mut self) {
        self.object_ids.clear();
        self.mesh_ids.clear();
        self.submesh_start.clear();
        self.submesh_count.clear();
        self.material_ids.clear();
        self.layer_masks.clear();
        self.obj_flags.clear();
        self.skin_slots.clear();
        self.queues.clear();
        self.entity_orders.clear();
        self.local_aabb_min.clear();
        self.local_aabb_max.clear();
        self.transforms.clear();
        self.world_aabb_min.clear();
        self.world_aabb_max.clear();
        self.draw_params.clear();
        self.clear_dirty_rows();
        self.object_to_row.clear();
        self.instance_batches.clear();
        self.total_batch_instances = 0;
        self.live_batch_capacity = 0;
        self.batch_free_ranges.clear();
        self.batch_layout_dirty = false;
        self.trim_idle_scratch();
    }

    /// Returns a freed batch slice `[offset .. offset + len)` to the sorted coalesced free list
    /// and trims any trailing free span touching `total_batch_instances`, without moving any
    /// surviving batch or marking untouched static batches dirty.
    fn free_batch_range(&mut self, offset: u32, len: u32) {
        if len == 0 || offset == u32::MAX {
            return;
        }
        self.live_batch_capacity = self.live_batch_capacity.saturating_sub(len);
        let pos = self
            .batch_free_ranges
            .partition_point(|&(off, _)| off < offset);
        let new_off = offset;
        let mut new_len = len;
        let merge_left = pos > 0 && {
            let (lo, ll) = self.batch_free_ranges[pos - 1];
            lo.saturating_add(ll) == new_off
        };
        let merge_right = pos < self.batch_free_ranges.len() && {
            let (ro, _) = self.batch_free_ranges[pos];
            new_off.saturating_add(new_len) == ro
        };
        match (merge_left, merge_right) {
            (true, true) => {
                let (lo, ll) = self.batch_free_ranges[pos - 1];
                let (_, rl) = self.batch_free_ranges[pos];
                self.batch_free_ranges[pos - 1] =
                    (lo, ll.saturating_add(new_len).saturating_add(rl));
                self.batch_free_ranges.remove(pos);
            }
            (true, false) => {
                let (lo, ll) = self.batch_free_ranges[pos - 1];
                self.batch_free_ranges[pos - 1] = (lo, ll.saturating_add(new_len));
            }
            (false, true) => {
                let (_, rl) = self.batch_free_ranges[pos];
                new_len = new_len.saturating_add(rl);
                self.batch_free_ranges[pos] = (new_off, new_len);
            }
            (false, false) => {
                self.batch_free_ranges.insert(pos, (new_off, new_len));
            }
        }
        while let Some(&(last_off, last_len)) = self.batch_free_ranges.last() {
            if last_off.saturating_add(last_len) >= self.total_batch_instances {
                self.batch_free_ranges.pop();
                self.total_batch_instances = last_off;
            } else {
                break;
            }
        }
        if self.instance_batches.is_empty() {
            self.batch_free_ranges.clear();
            self.total_batch_instances = 0;
            self.live_batch_capacity = 0;
        }
    }

    /// Allocates a non-overlapping batch slice of length `len` using best-fit reuse from the
    /// free list (or tail append), keeping all existing batches at their stable `batch_row_offset`.
    fn alloc_batch_range(&mut self, len: u32) -> u32 {
        let mut best_idx: Option<usize> = None;
        let mut best_cap = u32::MAX;
        for (idx, &(_, cap)) in self.batch_free_ranges.iter().enumerate() {
            if cap >= len && cap < best_cap {
                best_idx = Some(idx);
                best_cap = cap;
                if cap == len {
                    break;
                }
            }
        }
        self.live_batch_capacity = self.live_batch_capacity.saturating_add(len);
        if let Some(idx) = best_idx {
            let (off, cap) = self.batch_free_ranges[idx];
            if cap == len {
                self.batch_free_ranges.remove(idx);
            } else {
                self.batch_free_ranges[idx] = (off + len, cap - len);
            }
            return off;
        }
        let off = self.total_batch_instances;
        self.total_batch_instances = self.total_batch_instances.saturating_add(len);
        off
    }

    /// Ensures non-overlapping `batch_row_offset` slots for all retained `InstanceBatch`es.
    /// Stable free-list allocation avoids shifting surviving batches when a single batch is
    /// added, removed, or resized; dense compaction runs only when forced or when fragmentation
    /// exceeds 50% above 4,096 rows.
    pub fn ensure_batch_layout(&mut self) -> u32 {
        let severely_fragmented = self.total_batch_instances > 4096
            && self.live_batch_capacity.saturating_mul(2) < self.total_batch_instances;
        if !self.batch_layout_dirty && !severely_fragmented {
            return self.total_batch_instances;
        }
        let mut ids: Vec<u32> = self.instance_batches.keys().copied().collect();
        ids.sort_unstable();
        let mut cursor = 0u32;
        for id in ids {
            if let Some(batch) = self.instance_batches.get_mut(&id) {
                if batch.batch_row_offset != cursor {
                    batch.batch_row_offset = cursor;
                    batch.dirty = true;
                }
                batch.batch_row_capacity = batch.count;
                cursor = cursor.saturating_add(batch.count);
            }
        }
        self.batch_free_ranges.clear();
        self.live_batch_capacity = cursor;
        self.total_batch_instances = cursor;
        self.batch_layout_dirty = false;
        cursor
    }

    #[inline]
    pub fn clear_dirty_rows(&mut self) {
        self.transform_dirty_bits.fill(0);
        self.transform_dirty_rows.clear();
        self.trim_idle_scratch();
    }

    #[inline]
    fn mark_row_dirty(&mut self, row: usize) {
        let word = row >> 6;
        if word >= self.transform_dirty_bits.len() {
            self.transform_dirty_bits.resize(word + 1, 0);
        }
        let bit = 1u64 << (row & 63);
        if (self.transform_dirty_bits[word] & bit) == 0 {
            self.transform_dirty_bits[word] |= bit;
            self.transform_dirty_rows.push(row as u32);
        }
    }

    fn trim_idle_scratch(&mut self) {
        if !self.transform_dirty_rows.is_empty() {
            return;
        }
        let min_rows = self.object_ids.len().max(1024);
        if self.transform_dirty_rows.capacity() > min_rows * 4 {
            self.transform_dirty_rows.shrink_to(min_rows);
        }
        let needed_words = (self.object_ids.len() + 63) / 64;
        let min_words = needed_words.max(16);
        if self.transform_dirty_bits.len() > min_words * 4 {
            self.transform_dirty_bits.truncate(min_words);
            self.transform_dirty_bits.shrink_to(min_words);
        }
    }

    /// Updates a DynamicTexture revision. Returns `Ok(true)` iff physical view changed (reallocation),
    /// `Ok(false)` for same-size in-place update (BindGroup stays valid) or no-op revision.
    pub fn update_dynamic_texture(
        &mut self,
        id: u32,
        revision: u32,
        width: u32,
        height: u32,
    ) -> Result<bool, HandleError> {
        Ok(self.update_dynamic_texture_outcome(id, revision, width, height)?
            == DynamicTextureUpdateOutcome::Reallocated)
    }

    /// Updates a DynamicTexture revision with a 3-state outcome so GPU uploaders can skip
    /// unchanged revisions without flushing or touching the GPU queue.
    pub fn update_dynamic_texture_outcome(
        &mut self,
        id: u32,
        revision: u32,
        width: u32,
        height: u32,
    ) -> Result<DynamicTextureUpdateOutcome, HandleError> {
        let meta = self.dynamic_textures.get_mut(id)?;
        if revision == meta.revision && width == meta.width && height == meta.height {
            return Ok(DynamicTextureUpdateOutcome::Unchanged);
        }
        meta.revision = revision;
        if width != meta.width || height != meta.height {
            meta.width = width;
            meta.height = height;
            meta.view_generation = meta.view_generation.wrapping_add(1);
            meta.reallocations += 1;
            Ok(DynamicTextureUpdateOutcome::Reallocated)
        } else {
            meta.in_place_updates += 1;
            Ok(DynamicTextureUpdateOutcome::UpdatedInPlace)
        }
    }

    /// Checks whether a material's BindGroup needs refresh due to any referenced DynamicTexture changing view_generation.
    pub fn sync_material_dynamic_bindings(&mut self, material_id: u32) -> bool {
        let mut stale = false;
        if let Ok(mat) = self.materials.get(material_id) {
            for &(dyn_id, observed_gen) in &mat.dynamic_tex_refs {
                if let Ok(dt) = self.dynamic_textures.get(dyn_id) {
                    if dt.view_generation != observed_gen {
                        stale = true;
                        break;
                    }
                }
            }
        }
        if stale {
            let mut updated_gens = Vec::new();
            if let Ok(mat) = self.materials.get(material_id) {
                for &(dyn_id, _) in &mat.dynamic_tex_refs {
                    let g = self
                        .dynamic_textures
                        .get(dyn_id)
                        .map(|d| d.view_generation)
                        .unwrap_or(0);
                    updated_gens.push((dyn_id, g));
                }
            }
            if let Ok(mat) = self.materials.get_mut(material_id) {
                mat.dynamic_tex_refs = updated_gens;
                mat.bind_group_generation = mat.bind_group_generation.wrapping_add(1);
            }
        }
        stale
    }

    /// Applies a binary FXK1 `SceneDelta` buffer in-place with zero intermediate object allocation.
    pub fn apply_scene_delta(&mut self, bytes: &[u8]) -> Result<u32, DeltaError> {
        if bytes.len() < SCENE_DELTA_HEADER_BYTES || (bytes.len() & 3) != 0 {
            return Err(DeltaError::MalformedHeader);
        }
        let magic = read_u32(bytes, 0);
        if magic != SCENE_DELTA_MAGIC {
            return Err(DeltaError::MalformedHeader);
        }
        let version = read_u32(bytes, 4);
        if version != SCENE_DELTA_VERSION {
            return Err(DeltaError::VersionMismatch);
        }
        let epoch = read_u32(bytes, 8);
        let revision = read_u32(bytes, 12);
        let base_revision = read_u32(bytes, 16);
        let flags = read_u32(bytes, 20);
        let op_count = read_u32(bytes, 24);
        let payload_bytes = read_u32(bytes, 28) as usize;

        if SCENE_DELTA_HEADER_BYTES + payload_bytes > bytes.len() || (payload_bytes & 3) != 0 {
            return Err(DeltaError::MalformedPayload);
        }

        let is_baseline = (flags & DELTA_FLAG_BASELINE) != 0;
        if !is_baseline && (epoch != self.epoch || base_revision != self.revision) {
            return Err(DeltaError::BaseMismatch);
        }
        if is_baseline || (flags & DELTA_FLAG_CLEAR_SCENE) != 0 {
            self.clear_objects();
            self.lights.clear();
            self.lights_dirty = true;
        }

        self.epoch = epoch;
        self.revision = revision;
        self.elapsed_seconds = read_f64(bytes, 32);
        self.delta_seconds = read_f64(bytes, 40);
        self.sample_time_seconds = read_f64(bytes, 48);
        self.sort_config_bits = read_u32(bytes, 56);

        let mut cursor = SCENE_DELTA_HEADER_BYTES;
        let end = SCENE_DELTA_HEADER_BYTES + payload_bytes;

        for _ in 0..op_count {
            if cursor + 8 > end {
                return Err(DeltaError::MalformedPayload);
            }
            let word0 = read_u32(bytes, cursor);
            let op_code = (word0 & 0xFFFF) as u16;
            let count_or_len = read_u32(bytes, cursor + 4) as usize;
            cursor += 8;

            match op_code {
                OP_UPSERT_OBJECTS => {
                    let needed = count_or_len * UPSERT_RECORD_WORDS * 4;
                    if cursor + needed > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    for i in 0..count_or_len {
                        let base = cursor + i * UPSERT_RECORD_WORDS * 4;
                        let object_id = read_u32(bytes, base);
                        let mesh_id = read_u32(bytes, base + 4);
                        let sub_packed = read_u32(bytes, base + 8);
                        let sub_start = (sub_packed >> 16) as u16;
                        let sub_count = (sub_packed & 0xFFFF) as u16;
                        let material_id = read_u32(bytes, base + 12);
                        let layer_mask = read_u32(bytes, base + 16);
                        let obj_flags = read_u32(bytes, base + 20);
                        let skin_slot = read_u32(bytes, base + 24);
                        let q_packed = read_u32(bytes, base + 28);
                        let queue = (q_packed >> 16) as u16;
                        let entity_order = (q_packed & 0xFFFF) as u16;
                        let min = [
                            read_f32(bytes, base + 32),
                            read_f32(bytes, base + 36),
                            read_f32(bytes, base + 40),
                        ];
                        let max = [
                            read_f32(bytes, base + 44),
                            read_f32(bytes, base + 48),
                            read_f32(bytes, base + 52),
                        ];
                        self.upsert_object(
                            object_id,
                            mesh_id,
                            sub_start,
                            sub_count,
                            material_id,
                            layer_mask,
                            obj_flags,
                            skin_slot,
                            queue,
                            entity_order,
                            min,
                            max,
                        );
                    }
                    cursor += needed;
                }
                OP_REMOVE_OBJECTS => {
                    let needed = count_or_len * 4;
                    if cursor + needed > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    for i in 0..count_or_len {
                        let object_id = read_u32(bytes, cursor + i * 4);
                        self.remove_object(object_id);
                    }
                    cursor += needed;
                }
                OP_SET_TRANSFORMS => {
                    let id_bytes = count_or_len * 4;
                    let mat_bytes = count_or_len * 64;
                    if cursor + id_bytes + mat_bytes > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    let mat_base = cursor + id_bytes;
                    // Bounds were checked for the whole op above; slice once so the row
                    // loop reads ids and matrices without per-element checks.
                    let ids = &bytes[cursor..mat_base];
                    let mats = &bytes[mat_base..mat_base + mat_bytes];
                    // Only instanced objects own a batch; most scenes have none.
                    let has_batches = !self.instance_batches.is_empty();
                    for (i, id) in ids.chunks_exact(4).enumerate() {
                        let object_id = u32::from_le_bytes([id[0], id[1], id[2], id[3]]);
                        if let Some(&row) = self.object_to_row.get(&object_id) {
                            let src = &mats[i * 64..i * 64 + 64];
                            let m = &mut self.transforms[row];
                            for (dst, value) in m.iter_mut().zip(src.chunks_exact(4)) {
                                *dst = f32::from_le_bytes([value[0], value[1], value[2], value[3]]);
                            }
                            let (wmin, wmax) = transform_aabb(
                                self.local_aabb_min[row],
                                self.local_aabb_max[row],
                                m,
                            );
                            self.world_aabb_min[row] = wmin;
                            self.world_aabb_max[row] = wmax;
                            self.mark_row_dirty(row);
                            if has_batches {
                                if let Some(batch) = self.instance_batches.get_mut(&object_id) {
                                    if batch.matrices_local {
                                        batch.dirty = true;
                                    }
                                }
                            }
                        }
                    }
                    cursor += id_bytes + mat_bytes;
                }
                OP_SET_DRAW_PARAMS => {
                    let needed = count_or_len * 36;
                    if cursor + needed > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    for i in 0..count_or_len {
                        let base = cursor + i * 36;
                        let object_id = read_u32(bytes, base);
                        if let Some(&row) = self.object_to_row.get(&object_id) {
                            let p = &mut self.draw_params[row];
                            for k in 0..8 {
                                p[k] = read_f32(bytes, base + 4 + k * 4);
                            }
                            self.mark_row_dirty(row);
                        }
                    }
                    cursor += needed;
                }
                OP_UPDATE_MATERIAL_PARAMS => {
                    if cursor + 8 > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    let material_id = read_u32(bytes, cursor);
                    let packed = read_u32(bytes, cursor + 4);
                    let byte_offset = (packed & 0xFFFF) as usize;
                    let byte_len = (packed >> 16) as usize;
                    let aligned_len = (byte_len + 3) & !3;
                    cursor += 8;
                    if cursor + aligned_len > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    let mat = self
                        .materials
                        .get_mut(material_id)
                        .map_err(DeltaError::InvalidHandle)?;
                    if byte_offset + byte_len > mat.param_bytes.len() {
                        mat.param_bytes.resize(byte_offset + byte_len, 0);
                    }
                    mat.param_bytes[byte_offset..byte_offset + byte_len]
                        .copy_from_slice(&bytes[cursor..cursor + byte_len]);
                    mat.param_dirty = true;
                    cursor += aligned_len;
                }
                OP_SET_LIGHTS => {
                    let needed = count_or_len * LIGHT_RECORD_WORDS * 4;
                    if cursor + needed > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    self.lights.clear();
                    self.lights_dirty = true;
                    for i in 0..count_or_len {
                        let base = cursor + i * LIGHT_RECORD_WORDS * 4;
                        let light_id = read_u32(bytes, base);
                        let meta = read_u32(bytes, base + 4);
                        let kind = (meta & 0xFF) as u8;
                        let cast_shadow = ((meta >> 8) & 1) != 0;
                        let cascade_count = ((meta >> 16) & 0xFF) as u8;
                        let layer_mask = read_u32(bytes, base + 8);
                        let range = read_f32(bytes, base + 12);
                        let position = [
                            read_f32(bytes, base + 16),
                            read_f32(bytes, base + 20),
                            read_f32(bytes, base + 24),
                        ];
                        let intensity = read_f32(bytes, base + 28);
                        let direction = [
                            read_f32(bytes, base + 32),
                            read_f32(bytes, base + 36),
                            read_f32(bytes, base + 40),
                        ];
                        let outer_cone_cos = read_f32(bytes, base + 44);
                        let color = [
                            read_f32(bytes, base + 48),
                            read_f32(bytes, base + 52),
                            read_f32(bytes, base + 56),
                        ];
                        self.lights.push(LightRecord {
                            light_id,
                            kind,
                            cast_shadow,
                            cascade_count,
                            layer_mask,
                            position,
                            range,
                            direction,
                            intensity,
                            color,
                            outer_cone_cos,
                            extra: [
                                read_f32(bytes, base + 64),
                                read_f32(bytes, base + 68),
                                read_f32(bytes, base + 72),
                                read_f32(bytes, base + 76),
                            ],
                            source_ext: [
                                read_f32(bytes, base + 80),
                                read_f32(bytes, base + 84),
                                read_f32(bytes, base + 88),
                                read_f32(bytes, base + 92),
                            ],
                        });
                    }
                    cursor += needed;
                }
                OP_SET_ENVIRONMENT => {
                    let needed = 64;
                    if cursor + needed > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    self.environment = EnvironmentState {
                        skylight_color: [
                            read_f32(bytes, cursor),
                            read_f32(bytes, cursor + 4),
                            read_f32(bytes, cursor + 8),
                        ],
                        skylight_intensity: read_f32(bytes, cursor + 12),
                        ground_color: [
                            read_f32(bytes, cursor + 16),
                            read_f32(bytes, cursor + 20),
                            read_f32(bytes, cursor + 24),
                        ],
                        fog_mode: read_u32(bytes, cursor + 28),
                        fog_density: read_f32(bytes, cursor + 32),
                        fog_height_falloff: read_f32(bytes, cursor + 36),
                        fog_near: read_f32(bytes, cursor + 40),
                        fog_far: read_f32(bytes, cursor + 44),
                        ibl_texture_id: read_u32(bytes, cursor + 48),
                    };
                    cursor += needed;
                }
                OP_SET_SKIN_JOINTS => {
                    // count_or_len = payload byte length (4-byte aligned):
                    // [joint_offset: u32, joint_count: u32, mat4x4<f32>[joint_count]]
                    let aligned = (count_or_len + 3) & !3;
                    if cursor + aligned > end || aligned < 8 {
                        return Err(DeltaError::MalformedPayload);
                    }
                    let joint_offset = read_u32(bytes, cursor) as usize;
                    let joint_count = read_u32(bytes, cursor + 4) as usize;
                    if 8 + joint_count * 64 > aligned {
                        return Err(DeltaError::MalformedPayload);
                    }
                    let needed = joint_offset + joint_count;
                    if self.skin_joints.len() < needed {
                        let identity = [
                            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                            0.0, 1.0,
                        ];
                        self.skin_joints.resize(needed, identity);
                    }
                    let mat_base = cursor + 8;
                    for j in 0..joint_count {
                        let m_off = mat_base + j * 64;
                        let dst = &mut self.skin_joints[joint_offset + j];
                        for k in 0..16 {
                            dst[k] = read_f32(bytes, m_off + k * 4);
                        }
                    }
                    if joint_count > 0 {
                        self.skin_dirty_ranges
                            .push((joint_offset as u32, joint_count as u32));
                    }
                    cursor += aligned;
                }
                OP_UPDATE_MATERIAL_BINDINGS => {
                    // Fixed byte length encoded in count_or_len (4-byte aligned)
                    let aligned = (count_or_len + 3) & !3;
                    if cursor + aligned > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    cursor += aligned;
                }
                OP_SET_INSTANCES => {
                    // Header: word0 = OP_SET_INSTANCES | (op_flags << 16), word1 = payload byte length.
                    // Payload: [object_id: u32, instance_count: u32, param_y: f32, param_z: f32,
                    //           matrices: f32[16 * count], optional colors: f32[3 * count]].
                    let aligned = (count_or_len + 3) & !3;
                    if aligned < 16 || cursor + aligned > end {
                        return Err(DeltaError::MalformedPayload);
                    }
                    let op_flags = (word0 >> 16) as u16;
                    let has_colors = (op_flags & INSTANCE_FLAG_HAS_COLORS) != 0;
                    let write_index = (op_flags & INSTANCE_FLAG_WRITE_INDEX) != 0;
                    let matrices_local = (op_flags & INSTANCE_FLAG_WORLD_SPACE) == 0;
                    let object_id = read_u32(bytes, cursor);
                    let inst_count = read_u32(bytes, cursor + 4);
                    let param_y = read_f32(bytes, cursor + 8);
                    let param_z = read_f32(bytes, cursor + 12);
                    let n = inst_count as usize;
                    let mat_bytes = n.saturating_mul(64);
                    let col_bytes = if has_colors { n.saturating_mul(12) } else { 0 };
                    if 16usize.saturating_add(mat_bytes).saturating_add(col_bytes) > aligned {
                        return Err(DeltaError::MalformedPayload);
                    }
                    if inst_count == 0 {
                        if let Some(old) = self.instance_batches.remove(&object_id) {
                            self.free_batch_range(old.batch_row_offset, old.batch_row_capacity);
                        }
                    } else {
                        let mat_base = cursor + 16;
                        let col_base = mat_base + mat_bytes;
                        let existing_slot = self
                            .instance_batches
                            .get(&object_id)
                            .map(|prev| (prev.batch_row_offset, prev.batch_row_capacity));
                        let (row_offset, row_capacity) = match existing_slot {
                            Some((off, cap)) if inst_count <= cap => {
                                if cap > 64 && inst_count.saturating_mul(2) < cap {
                                    // Release trailing slack without relocating `off` or other batches.
                                    self.free_batch_range(off + inst_count, cap - inst_count);
                                    (off, inst_count)
                                } else {
                                    (off, cap)
                                }
                            }
                            Some((old_off, old_cap)) => {
                                self.free_batch_range(old_off, old_cap);
                                (self.alloc_batch_range(inst_count), inst_count)
                            }
                            None => (self.alloc_batch_range(inst_count), inst_count),
                        };
                        let batch = self.instance_batches.entry(object_id).or_insert_with(|| {
                            InstanceBatch {
                                count: inst_count,
                                batch_row_offset: row_offset,
                                batch_row_capacity: row_capacity,
                                dirty: true,
                                matrices_local,
                                write_instance_index: write_index,
                                param_y,
                                param_z,
                                matrices: Vec::with_capacity(n),
                                colors: Vec::with_capacity(if has_colors { n } else { 0 }),
                            }
                        });
                        batch.count = inst_count;
                        batch.batch_row_offset = row_offset;
                        batch.batch_row_capacity = row_capacity;
                        batch.dirty = true;
                        batch.matrices_local = matrices_local;
                        batch.write_instance_index = write_index;
                        batch.param_y = param_y;
                        batch.param_z = param_z;
                        batch.matrices.clear();
                        batch.matrices.reserve(n);
                        for i in 0..n {
                            let off = mat_base + i * 64;
                            let mut m = [0.0f32; 16];
                            for k in 0..16 {
                                m[k] = read_f32(bytes, off + k * 4);
                            }
                            batch.matrices.push(m);
                        }
                        batch.colors.clear();
                        if has_colors {
                            batch.colors.reserve(n);
                            for i in 0..n {
                                let off = col_base + i * 12;
                                batch.colors.push([
                                    read_f32(bytes, off),
                                    read_f32(bytes, off + 4),
                                    read_f32(bytes, off + 8),
                                ]);
                            }
                        }
                    }
                    cursor += aligned;
                }
                _ => return Err(DeltaError::MalformedPayload),
            }
        }

        self.ensure_batch_layout();
        Ok(self.revision)
    }

    #[allow(clippy::too_many_arguments)]
    fn upsert_object(
        &mut self,
        object_id: u32,
        mesh_id: u32,
        sub_start: u16,
        sub_count: u16,
        material_id: u32,
        layer_mask: u32,
        obj_flags: u32,
        skin_slot: u32,
        queue: u16,
        entity_order: u16,
        local_min: [f32; 3],
        local_max: [f32; 3],
    ) {
        if object_id == INVALID_HANDLE {
            return;
        }
        if let Some(&row) = self.object_to_row.get(&object_id) {
            self.mesh_ids[row] = mesh_id;
            self.submesh_start[row] = sub_start;
            self.submesh_count[row] = sub_count;
            self.material_ids[row] = material_id;
            self.layer_masks[row] = layer_mask;
            self.obj_flags[row] = obj_flags;
            let skin_changed = self.skin_slots[row] != skin_slot;
            self.skin_slots[row] = skin_slot;
            if skin_changed {
                self.mark_row_dirty(row);
            }
            self.queues[row] = queue;
            self.entity_orders[row] = entity_order;
            self.local_aabb_min[row] = local_min;
            self.local_aabb_max[row] = local_max;
            let (wmin, wmax) = transform_aabb(local_min, local_max, &self.transforms[row]);
            self.world_aabb_min[row] = wmin;
            self.world_aabb_max[row] = wmax;
            return;
        }
        let row = self.object_ids.len();
        let identity = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        self.object_ids.push(object_id);
        self.mesh_ids.push(mesh_id);
        self.submesh_start.push(sub_start);
        self.submesh_count.push(sub_count);
        self.material_ids.push(material_id);
        self.layer_masks.push(layer_mask);
        self.obj_flags.push(obj_flags);
        self.skin_slots.push(skin_slot);
        self.queues.push(queue);
        self.entity_orders.push(entity_order);
        self.local_aabb_min.push(local_min);
        self.local_aabb_max.push(local_max);
        self.transforms.push(identity);
        self.world_aabb_min.push(local_min);
        self.world_aabb_max.push(local_max);
        self.draw_params.push([0.0; 8]);
        self.object_to_row.insert(object_id, row);
        self.mark_row_dirty(row);
    }

    fn remove_object(&mut self, object_id: u32) {
        if let Some(old) = self.instance_batches.remove(&object_id) {
            self.free_batch_range(old.batch_row_offset, old.batch_row_capacity);
        }
        let Some(row) = self.object_to_row.remove(&object_id) else {
            return;
        };
        let last = self.object_ids.len() - 1;
        if row != last {
            let moved_id = self.object_ids[last];
            self.object_ids.swap_remove(row);
            self.mesh_ids.swap_remove(row);
            self.submesh_start.swap_remove(row);
            self.submesh_count.swap_remove(row);
            self.material_ids.swap_remove(row);
            self.layer_masks.swap_remove(row);
            self.obj_flags.swap_remove(row);
            self.skin_slots.swap_remove(row);
            self.queues.swap_remove(row);
            self.entity_orders.swap_remove(row);
            self.local_aabb_min.swap_remove(row);
            self.local_aabb_max.swap_remove(row);
            self.transforms.swap_remove(row);
            self.world_aabb_min.swap_remove(row);
            self.world_aabb_max.swap_remove(row);
            self.draw_params.swap_remove(row);
            self.object_to_row.insert(moved_id, row);
            self.mark_row_dirty(row);
        } else {
            self.object_ids.pop();
            self.mesh_ids.pop();
            self.submesh_start.pop();
            self.submesh_count.pop();
            self.material_ids.pop();
            self.layer_masks.pop();
            self.obj_flags.pop();
            self.skin_slots.pop();
            self.queues.pop();
            self.entity_orders.pop();
            self.local_aabb_min.pop();
            self.local_aabb_max.pop();
            self.transforms.pop();
            self.world_aabb_min.pop();
            self.world_aabb_max.pop();
            self.draw_params.pop();
        }
    }

    /// Merges dirty transform rows into sorted contiguous GPU upload ranges.
    pub fn merged_dirty_ranges(&mut self, out: &mut Vec<DirtyRange>) {
        out.clear();
        if self.transform_dirty_rows.is_empty() {
            return;
        }
        let len = self.object_ids.len() as u32;
        if len == 0 {
            return;
        }
        self.transform_dirty_rows.sort_unstable();
        let mut iter = self.transform_dirty_rows.iter().copied().filter(|&r| r < len);
        let Some(mut start) = iter.next() else {
            return;
        };
        let mut end = start + 1;
        for r in iter {
            if r < end {
                continue;
            }
            if r == end {
                end += 1;
            } else {
                out.push(DirtyRange {
                    start_row: start,
                    row_count: end - start,
                });
                start = r;
                end = r + 1;
            }
        }
        out.push(DirtyRange {
            start_row: start,
            row_count: end - start,
        });
    }
}

/// Exact Arvo transform of a local AABB by a column-major 4x4 matrix.
#[inline]
pub fn transform_aabb(min: [f32; 3], max: [f32; 3], m: &[f32; 16]) -> ([f32; 3], [f32; 3]) {
    let cx = (min[0] + max[0]) * 0.5;
    let cy = (min[1] + max[1]) * 0.5;
    let cz = (min[2] + max[2]) * 0.5;
    let ex = (max[0] - min[0]) * 0.5;
    let ey = (max[1] - min[1]) * 0.5;
    let ez = (max[2] - min[2]) * 0.5;

    let wcx = m[0] * cx + m[4] * cy + m[8] * cz + m[12];
    let wcy = m[1] * cx + m[5] * cy + m[9] * cz + m[13];
    let wcz = m[2] * cx + m[6] * cy + m[10] * cz + m[14];

    let wex = m[0].abs() * ex + m[4].abs() * ey + m[8].abs() * ez;
    let wey = m[1].abs() * ex + m[5].abs() * ey + m[9].abs() * ez;
    let wez = m[2].abs() * ex + m[6].abs() * ey + m[10].abs() * ez;

    (
        [wcx - wex, wcy - wey, wcz - wez],
        [wcx + wex, wcy + wey, wcz + wez],
    )
}

#[inline]
pub(crate) fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
pub(crate) fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
pub(crate) fn read_f64(bytes: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}
