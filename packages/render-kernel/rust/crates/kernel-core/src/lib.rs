//! ForgeAX RenderKernel Core (backend-agnostic Rust core compiled to both wasm32 and native).

pub mod arena;
pub mod batch_accel;
pub mod cull;
pub mod draw_list;
pub mod handles;
pub mod light_bvh;
pub mod planner;
pub mod pso;
pub mod scene;

use crate::arena::FrameBumpArena;
use crate::cull::{execute_cull, CullParams, CullRecord};
use crate::draw_list::DrawItem;
use crate::handles::HandleError;
use crate::planner::{plan_and_lower_frame, PlanError, PlanResultStats, TransientTexturePool};
use crate::pso::PsoTable;
use crate::scene::{
    DeltaError, DynamicTextureMeta, DynamicTextureUpdateOutcome, MaterialMeta, MeshMeta,
    RetainedRenderScene,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelCoreError {
    Handle(HandleError),
    Delta(DeltaError),
    Plan(PlanError),
    FrameNotActive,
    FrameAlreadyActive,
}

impl KernelCoreError {
    pub fn code(self) -> &'static str {
        match self {
            Self::Handle(HandleError::Invalid)
            | Self::Delta(DeltaError::InvalidHandle(_))
            | Self::Plan(PlanError::InvalidCullHandle) => "kernel-handle-invalid",
            Self::Handle(HandleError::StaleGeneration) => "kernel-handle-stale-generation",
            Self::Handle(HandleError::AlreadyDestroyed) => "kernel-handle-already-destroyed",
            Self::Handle(HandleError::CapacityExceeded) => "kernel-budget-exceeded",
            Self::Delta(DeltaError::MalformedHeader | DeltaError::MalformedPayload) => {
                "kernel-delta-malformed"
            }
            Self::Delta(DeltaError::VersionMismatch) => "kernel-protocol-version-mismatch",
            Self::Delta(DeltaError::BaseMismatch) => "kernel-delta-base-mismatch",
            Self::Plan(PlanError::MalformedStream)
            | Self::FrameNotActive
            | Self::FrameAlreadyActive => "kernel-command-stream-malformed",
            Self::Plan(PlanError::PassResourceConflict) => "kernel-pass-resource-conflict",
            Self::Plan(PlanError::TempTextureOutOfScope) => "kernel-temp-texture-out-of-scope",
        }
    }
}

impl From<HandleError> for KernelCoreError {
    fn from(e: HandleError) -> Self {
        Self::Handle(e)
    }
}
impl From<DeltaError> for KernelCoreError {
    fn from(e: DeltaError) -> Self {
        Self::Delta(e)
    }
}
impl From<PlanError> for KernelCoreError {
    fn from(e: PlanError) -> Self {
        Self::Plan(e)
    }
}

/// Complete backend-agnostic RenderKernel state machine.
pub struct RenderKernelCore {
    pub scene: RetainedRenderScene,
    pub pso_table: PsoTable,
    pub rt_pool: TransientTexturePool,
    pub arena: FrameBumpArena,
    pub culls: Vec<CullRecord>,
    pub resolved_phys_cmds: Vec<u32>,
    pub submitted_bitmap: Vec<u32>,
    pub draw_instance_rows: Vec<u32>,
    pub(crate) draw_items_scratch: Vec<DrawItem>,
    pub active_frame_id: Option<u64>,
    pub surface_width: u32,
    pub surface_height: u32,
    next_cull_id: u32,
}

impl Default for RenderKernelCore {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderKernelCore {
    pub fn new() -> Self {
        Self {
            scene: RetainedRenderScene::new(),
            pso_table: PsoTable::new(),
            rt_pool: TransientTexturePool::new(),
            arena: FrameBumpArena::with_capacity(16384, 4096, 16384, 65536),
            culls: Vec::with_capacity(16),
            resolved_phys_cmds: Vec::with_capacity(8192),
            submitted_bitmap: Vec::with_capacity(128),
            draw_instance_rows: Vec::with_capacity(4096),
            draw_items_scratch: Vec::with_capacity(2048),
            active_frame_id: None,
            surface_width: 1,
            surface_height: 1,
            next_cull_id: 1,
        }
    }

    pub fn register_mesh(&mut self, meta: MeshMeta) -> Result<u32, KernelCoreError> {
        Ok(self.scene.meshes.insert(meta)?)
    }

    pub fn register_mesh_with_id(&mut self, id: u32, meta: MeshMeta) -> Result<(), KernelCoreError> {
        Ok(self.scene.meshes.insert_at(id, meta)?)
    }

    pub fn update_mesh_submeshes(
        &mut self,
        id: u32,
        submeshes: Vec<scene::SubmeshRange>,
    ) -> Result<(), KernelCoreError> {
        let mesh = self.scene.meshes.get_mut(id)?;
        mesh.submeshes = submeshes;
        Ok(())
    }

    pub fn destroy_mesh(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.meshes.remove(id)?;
        Ok(())
    }

    pub fn destroy_mesh_reserved(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.meshes.remove_reserved(id)?;
        Ok(())
    }

    pub fn register_texture(&mut self, width: u32, height: u32, format: u8) -> Result<u32, KernelCoreError> {
        Ok(self.scene.textures.insert((width, height, format))?)
    }

    pub fn register_texture_with_id(
        &mut self,
        id: u32,
        width: u32,
        height: u32,
        format: u8,
    ) -> Result<(), KernelCoreError> {
        Ok(self.scene.textures.insert_at(id, (width, height, format))?)
    }

    pub fn destroy_texture(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.textures.remove(id)?;
        Ok(())
    }

    pub fn destroy_texture_reserved(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.textures.remove_reserved(id)?;
        Ok(())
    }

    pub fn register_dynamic_texture(
        &mut self,
        width: u32,
        height: u32,
        format: u8,
    ) -> Result<u32, KernelCoreError> {
        Ok(self.scene.dynamic_textures.insert(DynamicTextureMeta {
            width,
            height,
            format,
            revision: 0,
            view_generation: 1,
            in_place_updates: 0,
            reallocations: 0,
        })?)
    }

    pub fn update_dynamic_texture(
        &mut self,
        id: u32,
        revision: u32,
        width: u32,
        height: u32,
    ) -> Result<bool, KernelCoreError> {
        Ok(self.scene.update_dynamic_texture(id, revision, width, height)?)
    }

    pub fn update_dynamic_texture_outcome(
        &mut self,
        id: u32,
        revision: u32,
        width: u32,
        height: u32,
    ) -> Result<DynamicTextureUpdateOutcome, KernelCoreError> {
        Ok(self
            .scene
            .update_dynamic_texture_outcome(id, revision, width, height)?)
    }

    pub fn destroy_dynamic_texture(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.dynamic_textures.remove(id)?;
        Ok(())
    }

    pub fn register_buffer(&mut self, byte_size: u32) -> Result<u32, KernelCoreError> {
        Ok(self.scene.buffers.insert(byte_size)?)
    }

    pub fn register_buffer_with_id(&mut self, id: u32, byte_size: u32) -> Result<(), KernelCoreError> {
        Ok(self.scene.buffers.insert_at(id, byte_size)?)
    }

    pub fn validate_buffer(&self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.buffers.get(id)?;
        Ok(())
    }

    pub fn destroy_buffer(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.buffers.remove(id)?;
        Ok(())
    }

    pub fn destroy_buffer_reserved(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.buffers.remove_reserved(id)?;
        Ok(())
    }

    pub fn register_sampler(&mut self, hash: u32) -> Result<u32, KernelCoreError> {
        Ok(self.scene.samplers.insert(hash)?)
    }

    pub fn destroy_sampler(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.samplers.remove(id)?;
        Ok(())
    }

    pub fn register_shader(&mut self, layout_family_id: u32) -> Result<u32, KernelCoreError> {
        Ok(self.scene.shaders.insert(layout_family_id)?)
    }

    pub fn register_shader_with_id(
        &mut self,
        id: u32,
        layout_family_id: u32,
    ) -> Result<(), KernelCoreError> {
        Ok(self.scene.shaders.insert_at(id, layout_family_id)?)
    }

    pub fn destroy_shader(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.shaders.remove(id)?;
        Ok(())
    }

    pub fn destroy_shader_reserved(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.shaders.remove_reserved(id)?;
        Ok(())
    }

    pub fn register_material(&mut self, meta: MaterialMeta) -> Result<u32, KernelCoreError> {
        Ok(self.scene.materials.insert(meta)?)
    }

    pub fn register_material_with_id(
        &mut self,
        id: u32,
        meta: MaterialMeta,
    ) -> Result<(), KernelCoreError> {
        Ok(self.scene.materials.insert_at(id, meta)?)
    }

    pub fn destroy_material(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.materials.remove(id)?;
        Ok(())
    }

    pub fn destroy_material_reserved(&mut self, id: u32) -> Result<(), KernelCoreError> {
        self.scene.materials.remove_reserved(id)?;
        Ok(())
    }

    pub fn commit_scene_delta(&mut self, bytes: &[u8]) -> Result<u32, KernelCoreError> {
        Ok(self.scene.apply_scene_delta(bytes)?)
    }

    pub fn begin_frame(
        &mut self,
        frame_id: u64,
        surface_width: u32,
        surface_height: u32,
    ) -> Result<(), KernelCoreError> {
        if self.active_frame_id.is_some() {
            return Err(KernelCoreError::FrameAlreadyActive);
        }
        self.active_frame_id = Some(frame_id);
        self.surface_width = surface_width.max(1);
        self.surface_height = surface_height.max(1);
        self.arena.reset();
        self.culls.clear();
        self.next_cull_id = 1;
        Ok(())
    }

    pub fn cull(&mut self, params: &CullParams) -> Result<&CullRecord, KernelCoreError> {
        if self.active_frame_id.is_none() {
            return Err(KernelCoreError::FrameNotActive);
        }
        let cull_id = self.next_cull_id;
        self.next_cull_id += 1;
        let rec = execute_cull(cull_id, &self.scene, params, &mut self.arena);
        self.culls.push(rec);
        Ok(self.culls.last().unwrap())
    }

    pub fn submit_frame(&mut self, input_cmds: &[u32]) -> Result<PlanResultStats, KernelCoreError> {
        let frame_id = self
            .active_frame_id
            .take()
            .ok_or(KernelCoreError::FrameNotActive)?;
        let stats = plan_and_lower_frame(
            frame_id,
            self.surface_width,
            self.surface_height,
            input_cmds,
            &self.scene,
            &self.culls,
            &mut self.pso_table,
            &mut self.rt_pool,
            &mut self.arena,
            &mut self.draw_items_scratch,
            &mut self.resolved_phys_cmds,
            &mut self.submitted_bitmap,
            &mut self.draw_instance_rows,
        )?;
        Ok(stats)
    }

    pub fn is_object_submitted(&self, row: usize) -> bool {
        let w = row >> 5;
        if w >= self.submitted_bitmap.len() {
            return false;
        }
        (self.submitted_bitmap[w] & (1u32 << (row & 31))) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cull::{CULL_FLAG_COMPUTE_VISIBLE_BOUNDS, CULL_FLAG_CULL_LIGHTS};
    use crate::draw_list::{
        DRAW_FLAG_INSTANCING, DRAW_FLAG_SORT_BY_QUEUE, SORT_BACK_TO_FRONT, SORT_MATERIAL_PSO,
    };
    use crate::planner::{
        cmd_header, CMD_ACQUIRE_TEMP_TEX, CMD_BEGIN_RENDER_PASS, CMD_DRAW_RENDERERS,
        CMD_END_RENDER_PASS, PHYS_DRAW_INDEXED, PHYS_ENSURE_POOL_TEX, PHYS_SET_BIND_GROUP,
        TEMP_TEXTURE_TAG_BIT,
    };
    use crate::pso::{BGL_SLOT_VIEW, LAYOUT_FAMILY_SCENE_4BGL};
    use crate::scene::{
        DELTA_FLAG_BASELINE, OBJ_FLAG_CAST_SHADOW, OBJ_FLAG_FRUSTUM_CULLED, OBJ_FLAG_VISIBLE,
        OP_REMOVE_OBJECTS, OP_SET_TRANSFORMS, OP_UPSERT_OBJECTS, SCENE_DELTA_HEADER_BYTES,
        SCENE_DELTA_MAGIC, SCENE_DELTA_VERSION,
    };

    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_f64(buf: &mut Vec<u8>, v: f64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn generational_handle_rejects_stale_and_double_destroy() {
        let mut core = RenderKernelCore::new();
        let h1 = core
            .register_mesh(MeshMeta {
                vertex_layout_id: 1,
                index_count: 36,
                vertex_count: 24,
                is_uint32_index: false,
                topology: 0,
                submeshes: Vec::new(),
            })
            .unwrap();
        core.destroy_mesh(h1).unwrap();
        assert!(core.destroy_mesh(h1).is_err());
        let h2 = core
            .register_mesh(MeshMeta {
                vertex_layout_id: 1,
                index_count: 36,
                vertex_count: 24,
                is_uint32_index: false,
                topology: 0,
                submeshes: Vec::new(),
            })
            .unwrap();
        assert_ne!(h1, h2);
        assert!(core.destroy_mesh(h1).is_err());
    }

    #[test]
    fn dynamic_texture_same_size_update_preserves_view_generation() {
        let mut core = RenderKernelCore::new();
        let dt = core.register_dynamic_texture(256, 256, 1).unwrap();
        assert_eq!(core.update_dynamic_texture(dt, 1, 256, 256).unwrap(), false);
        assert_eq!(core.update_dynamic_texture(dt, 2, 256, 256).unwrap(), false);
        let meta = core.scene.dynamic_textures.get(dt).unwrap();
        assert_eq!(meta.view_generation, 1);
        assert_eq!(meta.in_place_updates, 2);
        // Resize triggers view_generation bump
        assert_eq!(core.update_dynamic_texture(dt, 3, 512, 512).unwrap(), true);
        let meta = core.scene.dynamic_textures.get(dt).unwrap();
        assert_eq!(meta.view_generation, 2);
        assert_eq!(meta.reallocations, 1);
    }

    #[test]
    fn full_frame_delta_cull_instancing_and_rt_pooling() {
        let mut core = RenderKernelCore::new();
        let mesh = core
            .register_mesh(MeshMeta {
                vertex_layout_id: 1,
                index_count: 36,
                vertex_count: 24,
                is_uint32_index: false,
                topology: 0,
                submeshes: Vec::new(),
            })
            .unwrap();
        let shader = core.register_shader(1).unwrap();
        let mat = core
            .register_material(MaterialMeta {
                shader_program_id: shader,
                layout_family_id: 1,
                render_state_bits: 0x01,
                variant_flags: 0,
                queue: 1000,
                param_bytes: vec![0; 64],
                param_dirty: false,
                dynamic_tex_refs: vec![],
                bind_group_generation: 1,
            })
            .unwrap();

        // Build FXK1 baseline SceneDelta with 2 identical objects inside frustum + 1 outside
        let mut payload = Vec::new();
        push_u32(&mut payload, OP_UPSERT_OBJECTS as u32);
        push_u32(&mut payload, 3);
        for oid in 1u32..=3 {
            push_u32(&mut payload, oid);
            push_u32(&mut payload, mesh);
            push_u32(&mut payload, 1); // sub_start=0, sub_count=1
            push_u32(&mut payload, mat);
            push_u32(&mut payload, 0xFFFF_FFFF);
            push_u32(
                &mut payload,
                OBJ_FLAG_VISIBLE | OBJ_FLAG_CAST_SHADOW | OBJ_FLAG_FRUSTUM_CULLED,
            );
            push_u32(&mut payload, 0);
            push_u32(&mut payload, (1000u32 << 16) | oid);
            for v in [-0.5f32, -0.5, -0.5, 0.5, 0.5, 0.5] {
                push_f32(&mut payload, v);
            }
        }
        push_u32(&mut payload, OP_SET_TRANSFORMS as u32);
        push_u32(&mut payload, 3);
        push_u32(&mut payload, 1);
        push_u32(&mut payload, 2);
        push_u32(&mut payload, 3);
        let mats = [
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.0, 0.5, 1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 50.0, 0.0, 0.5, 1.0],
        ];
        for m in mats {
            for f in m {
                push_f32(&mut payload, f);
            }
        }

        let mut delta = Vec::with_capacity(SCENE_DELTA_HEADER_BYTES + payload.len());
        push_u32(&mut delta, SCENE_DELTA_MAGIC);
        push_u32(&mut delta, SCENE_DELTA_VERSION);
        push_u32(&mut delta, 1); // epoch
        push_u32(&mut delta, 1); // revision
        push_u32(&mut delta, 0); // base
        push_u32(&mut delta, DELTA_FLAG_BASELINE);
        push_u32(&mut delta, 2); // op_count
        push_u32(&mut delta, payload.len() as u32);
        push_f64(&mut delta, 0.016);
        push_f64(&mut delta, 0.016);
        push_f64(&mut delta, 0.016);
        push_u32(&mut delta, 0);
        push_u32(&mut delta, 0);
        delta.extend_from_slice(&payload);

        assert_eq!(core.commit_scene_delta(&delta).unwrap(), 1);
        core.begin_frame(1, 1280, 800).unwrap();

        // Identity VP: NDC x,y in [-1,1], z in [0,1]
        let vp = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let cull = core
            .cull(&CullParams {
                view_proj: vp,
                camera_pos: [0.0, 0.0, 0.0],
                layer_mask: 0xFFFF_FFFF,
                flags: CULL_FLAG_CULL_LIGHTS | CULL_FLAG_COMPUTE_VISIBLE_BOUNDS,
                lod_bias: 0.0,
            })
            .unwrap();
        assert_eq!(cull.candidate_count, 3);
        assert_eq!(cull.visible_opaque_count, 2);
        let cull_id = cull.cull_id;

        // Record temp RT + render pass + drawRenderers (instancing folds 2 identical objects into 1 draw!)
        let mut cmds = Vec::new();
        let temp_rt = TEMP_TEXTURE_TAG_BIT | 1;
        cmds.extend_from_slice(&[
            cmd_header(CMD_ACQUIRE_TEMP_TEX, 7),
            temp_rt,
            1 | (1 << 8),
            0,
            0,
            1 | (1 << 16),
            0x10,
        ]);
        cmds.extend_from_slice(&[
            cmd_header(CMD_BEGIN_RENDER_PASS, 11),
            1,
            1, // 1 color, no depth
            temp_rt,
            0,
            0,
            0, // clear
            0,
            0,
            0,
            0x3F80_0000,
        ]);
        cmds.extend_from_slice(&[
            cmd_header(CMD_DRAW_RENDERERS, 11),
            cull_id,
            ((DRAW_FLAG_INSTANCING as u32) << 16) | ((SORT_MATERIAL_PSO as u32) << 8),
            (2499u32 << 16) | 0,
            0xFFFF_FFFF,
            0,
            1392,
            0,
            0,
            0,
            1,
        ]);
        cmds.push(cmd_header(CMD_END_RENDER_PASS, 1));

        let stats = core.submit_frame(&cmds).unwrap();
        assert_eq!(stats.submitted_pass_count, 1);
        assert_eq!(stats.submitted_draw_count, 1); // Folded 2 instances into 1 drawIndexed!
        assert_eq!(stats.pool_allocations, 1);
        assert!(core.resolved_phys_cmds.iter().any(|&w| (w & 0xFFFF) as u16 == PHYS_ENSURE_POOL_TEX));
        assert!(core.resolved_phys_cmds.iter().any(|&w| (w & 0xFFFF) as u16 == PHYS_DRAW_INDEXED));
    }

    #[test]
    fn dirty_rows_dedup_swap_remove_and_trim_idle_scratch() {
        let mut scene = RetainedRenderScene::new();
        let mut payload = Vec::new();
        push_u32(&mut payload, OP_UPSERT_OBJECTS as u32);
        push_u32(&mut payload, 3);
        for oid in [10u32, 20u32, 30u32] {
            push_u32(&mut payload, oid);
            push_u32(&mut payload, 1);
            push_u32(&mut payload, 1);
            push_u32(&mut payload, 1);
            push_u32(&mut payload, 0xFFFF_FFFF);
            push_u32(&mut payload, OBJ_FLAG_VISIBLE);
            push_u32(&mut payload, 0);
            push_u32(&mut payload, oid);
            for v in [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0] {
                push_f32(&mut payload, v);
            }
        }

        let mut delta = Vec::new();
        push_u32(&mut delta, SCENE_DELTA_MAGIC);
        push_u32(&mut delta, SCENE_DELTA_VERSION);
        push_u32(&mut delta, 1);
        push_u32(&mut delta, 1);
        push_u32(&mut delta, 0);
        push_u32(&mut delta, DELTA_FLAG_BASELINE);
        push_u32(&mut delta, 1);
        push_u32(&mut delta, payload.len() as u32);
        push_f64(&mut delta, 0.016);
        push_f64(&mut delta, 0.016);
        push_f64(&mut delta, 0.016);
        push_u32(&mut delta, 0);
        push_u32(&mut delta, 0);
        delta.extend_from_slice(&payload);
        assert_eq!(scene.apply_scene_delta(&delta).unwrap(), 1);
        // Simulate GPU sync draining delta 1 before applying delta 2.
        assert_eq!(scene.transform_dirty_rows, vec![0, 1, 2]);
        scene.clear_dirty_rows();

        // Repeat OP_SET_TRANSFORMS for row 2 (id=30), then remove id=10 (row 0 swap-removes row 2 -> row 0).
        // Verify dedup and out-of-bounds removed tail filtering in merged_dirty_ranges.
        let mut p2 = Vec::new();
        push_u32(&mut p2, OP_SET_TRANSFORMS as u32);
        push_u32(&mut p2, 2);
        push_u32(&mut p2, 30);
        push_u32(&mut p2, 30);
        for _ in 0..2 {
            for &v in &[
                1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 1.0,
            ] {
                push_f32(&mut p2, v);
            }
        }
        push_u32(&mut p2, OP_REMOVE_OBJECTS as u32);
        push_u32(&mut p2, 1);
        push_u32(&mut p2, 10);

        let mut d2 = Vec::new();
        push_u32(&mut d2, SCENE_DELTA_MAGIC);
        push_u32(&mut d2, SCENE_DELTA_VERSION);
        push_u32(&mut d2, 1);
        push_u32(&mut d2, 2);
        push_u32(&mut d2, 1);
        push_u32(&mut d2, 0);
        push_u32(&mut d2, 2);
        push_u32(&mut d2, p2.len() as u32);
        push_f64(&mut d2, 0.032);
        push_f64(&mut d2, 0.016);
        push_f64(&mut d2, 0.032);
        push_u32(&mut d2, 0);
        push_u32(&mut d2, 0);
        d2.extend_from_slice(&p2);
        assert_eq!(scene.apply_scene_delta(&d2).unwrap(), 2);
        assert_eq!(scene.object_count(), 2);
        assert_eq!(scene.transform_dirty_rows, vec![2, 0]);

        let mut ranges = Vec::new();
        scene.merged_dirty_ranges(&mut ranges);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].start_row, 0);
        assert_eq!(ranges[0].row_count, 1);

        scene.clear_objects();
        assert_eq!(scene.object_count(), 0);
        assert!(scene.transform_dirty_rows.is_empty());
    }

    #[test]
    fn dirty_rows_survive_large_remove_upsert_delta_without_duplicates_or_overlap() {
        let mut scene = RetainedRenderScene::new();
        let make_delta = |rev: u32, base_rev: u32, flags: u32, op_count: u32, payload: &[u8]| {
            let mut d = Vec::with_capacity(64 + payload.len());
            push_u32(&mut d, SCENE_DELTA_MAGIC);
            push_u32(&mut d, SCENE_DELTA_VERSION);
            push_u32(&mut d, 1);
            push_u32(&mut d, rev);
            push_u32(&mut d, base_rev);
            push_u32(&mut d, flags);
            push_u32(&mut d, op_count);
            push_u32(&mut d, payload.len() as u32);
            push_f64(&mut d, 0.016 * rev as f64);
            push_f64(&mut d, 0.016);
            push_f64(&mut d, 0.016 * rev as f64);
            push_u32(&mut d, 0);
            push_u32(&mut d, 0);
            d.extend_from_slice(payload);
            d
        };
        let push_upserts = |payload: &mut Vec<u8>, ids: std::ops::Range<u32>| {
            push_u32(payload, OP_UPSERT_OBJECTS as u32);
            push_u32(payload, ids.len() as u32);
            for oid in ids {
                push_u32(payload, oid);
                push_u32(payload, 1);
                push_u32(payload, 1);
                push_u32(payload, 1);
                push_u32(payload, 0xFFFF_FFFF);
                push_u32(payload, OBJ_FLAG_VISIBLE);
                push_u32(payload, 0);
                push_u32(payload, oid & 0xFFFF);
                for v in [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0] {
                    push_f32(payload, v);
                }
            }
        };

        // Baseline: 5,000 objects (needs > 16 words in transform_dirty_bits).
        let mut p1 = Vec::new();
        push_upserts(&mut p1, 1..5001);
        let d1 = make_delta(1, 0, DELTA_FLAG_BASELINE, 1, &p1);
        assert_eq!(scene.apply_scene_delta(&d1).unwrap(), 1);
        scene.clear_dirty_rows();

        // Delta 2: remove 4,500 objects (drops count to 500 < 1024), then upsert 4,500 objects
        // and update transforms on rows >= 1024 twice. Dedup bits must stay intact mid-delta.
        let mut p2 = Vec::new();
        push_u32(&mut p2, OP_REMOVE_OBJECTS as u32);
        push_u32(&mut p2, 4500);
        for oid in 501u32..5001 {
            push_u32(&mut p2, oid);
        }
        push_upserts(&mut p2, 10_001..14_501);
        push_u32(&mut p2, OP_SET_TRANSFORMS as u32);
        push_u32(&mut p2, 4500);
        for oid in 10_001u32..14_501 {
            push_u32(&mut p2, oid);
        }
        for _ in 0..4500 {
            for &v in &[
                1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0,
            ] {
                push_f32(&mut p2, v);
            }
        }
        let d2 = make_delta(2, 1, 0, 3, &p2);
        assert_eq!(scene.apply_scene_delta(&d2).unwrap(), 2);
        assert_eq!(scene.object_count(), 5000);

        let mut sorted_dirty = scene.transform_dirty_rows.clone();
        sorted_dirty.sort_unstable();
        let before_dedup = sorted_dirty.len();
        sorted_dirty.dedup();
        assert_eq!(before_dedup, sorted_dirty.len(), "transform_dirty_rows must not duplicate rows");

        let mut ranges = Vec::new();
        scene.merged_dirty_ranges(&mut ranges);
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0].start_row, 500);
        assert_eq!(ranges[0].row_count, 4500);

        // Defensive check: merged_dirty_ranges also coalesces duplicate dirty entries without overlap.
        scene.clear_dirty_rows();
        scene.transform_dirty_rows.extend_from_slice(&[5, 5, 6, 6, 7, 10, 10]);
        scene.merged_dirty_ranges(&mut ranges);
        assert_eq!(ranges.len(), 2);
        assert_eq!((ranges[0].start_row, ranges[0].row_count), (5, 3));
        assert_eq!((ranges[1].start_row, ranges[1].row_count), (10, 1));
    }

    #[test]
    fn consecutive_deltas_accumulate_dirty_rows_and_lights_until_drained() {
        let mut core = RenderKernelCore::new();
        let mesh_id = core
            .register_mesh(MeshMeta {
                vertex_layout_id: 1,
                index_count: 3,
                vertex_count: 3,
                is_uint32_index: false,
                topology: 3,
                submeshes: Vec::new(),
            })
            .unwrap();
        let shader_id = core.register_shader(1).unwrap();
        let mat_id = core
            .register_material(MaterialMeta {
                shader_program_id: shader_id,
                layout_family_id: 1,
                render_state_bits: 0,
                variant_flags: 0,
                queue: 1000,
                param_bytes: vec![0; 64],
                param_dirty: false,
                dynamic_tex_refs: Vec::new(),
                bind_group_generation: 1,
            })
            .unwrap();

        let make_delta = |rev: u32, base: u32, flags: u32, op_count: u32, payload: &[u8]| {
            let mut d = Vec::with_capacity(64 + payload.len());
            d.extend_from_slice(&SCENE_DELTA_MAGIC.to_le_bytes());
            d.extend_from_slice(&SCENE_DELTA_VERSION.to_le_bytes());
            d.extend_from_slice(&1u32.to_le_bytes());
            d.extend_from_slice(&rev.to_le_bytes());
            d.extend_from_slice(&base.to_le_bytes());
            d.extend_from_slice(&flags.to_le_bytes());
            d.extend_from_slice(&op_count.to_le_bytes());
            d.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            d.extend_from_slice(&0.0f64.to_le_bytes());
            d.extend_from_slice(&0.0f64.to_le_bytes());
            d.extend_from_slice(&0.0f64.to_le_bytes());
            d.extend_from_slice(&0u32.to_le_bytes());
            d.extend_from_slice(&0u32.to_le_bytes());
            d.extend_from_slice(payload);
            d
        };

        // Delta 1: baseline with 2 objects + 1 light.
        let mut p1 = Vec::new();
        p1.extend_from_slice(&(OP_UPSERT_OBJECTS as u32).to_le_bytes());
        p1.extend_from_slice(&2u32.to_le_bytes());
        for id in [1u32, 2u32] {
            p1.extend_from_slice(&id.to_le_bytes());
            p1.extend_from_slice(&mesh_id.to_le_bytes());
            p1.extend_from_slice(&1u32.to_le_bytes());
            p1.extend_from_slice(&mat_id.to_le_bytes());
            p1.extend_from_slice(&1u32.to_le_bytes());
            p1.extend_from_slice(&OBJ_FLAG_VISIBLE.to_le_bytes());
            p1.extend_from_slice(&0u32.to_le_bytes());
            p1.extend_from_slice(&((1000u32 << 16) | id).to_le_bytes());
            for v in [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0] {
                p1.extend_from_slice(&v.to_le_bytes());
            }
        }
        let d1 = make_delta(1, 0, DELTA_FLAG_BASELINE, 1, &p1);
        core.commit_scene_delta(&d1).unwrap();
        assert!(core.scene.lights_dirty);
        assert_eq!(core.scene.transform_dirty_rows, vec![0, 1]);

        // Delta 2: move only object 2 without draining GPU first.
        let mut p2 = Vec::new();
        p2.extend_from_slice(&(OP_SET_TRANSFORMS as u32).to_le_bytes());
        p2.extend_from_slice(&1u32.to_le_bytes());
        p2.extend_from_slice(&2u32.to_le_bytes());
        for v in [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 1.0,
        ] {
            p2.extend_from_slice(&v.to_le_bytes());
        }
        let d2 = make_delta(2, 1, 0, 1, &p2);
        core.commit_scene_delta(&d2).unwrap();

        // Both row 0 (from delta 1) and row 1 (from delta 1+2) plus lights_dirty remain pending!
        assert!(core.scene.lights_dirty);
        assert_eq!(core.scene.transform_dirty_rows, vec![0, 1]);

        // Verify 3-state DynamicTextureUpdateOutcome.
        let dt = core.register_dynamic_texture(32, 32, 1).unwrap();
        assert_eq!(
            core.update_dynamic_texture_outcome(dt, 1, 32, 32).unwrap(),
            DynamicTextureUpdateOutcome::UpdatedInPlace
        );
        assert_eq!(
            core.update_dynamic_texture_outcome(dt, 1, 32, 32).unwrap(),
            DynamicTextureUpdateOutcome::Unchanged
        );
        assert_eq!(
            core.update_dynamic_texture_outcome(dt, 2, 64, 64).unwrap(),
            DynamicTextureUpdateOutcome::Reallocated
        );

        // Verify validate_buffer distinguishes valid vs stale/invalid handles.
        let buf = core.register_buffer(64).unwrap();
        assert!(core.validate_buffer(buf).is_ok());
        assert!(matches!(
            core.validate_buffer(0),
            Err(KernelCoreError::Handle(HandleError::Invalid))
        ));
        core.destroy_buffer(buf).unwrap();
        assert!(matches!(
            core.validate_buffer(buf),
            Err(KernelCoreError::Handle(HandleError::StaleGeneration))
        ));
    }

    #[test]
    fn back_to_front_single_range_matches_per_bucket_queue_order_and_tiebreakers() {
        let mut core = RenderKernelCore::new();
        let mesh = core
            .register_mesh(MeshMeta {
                vertex_layout_id: 1,
                index_count: 6,
                vertex_count: 4,
                is_uint32_index: false,
                topology: 0,
                submeshes: Vec::new(),
            })
            .unwrap();
        let shader = core.register_shader(LAYOUT_FAMILY_SCENE_4BGL as u32).unwrap();
        let mat_a = core
            .register_material(MaterialMeta {
                shader_program_id: shader,
                layout_family_id: LAYOUT_FAMILY_SCENE_4BGL,
                render_state_bits: 0x02,
                variant_flags: 0,
                queue: 3000,
                param_bytes: vec![0; 16],
                param_dirty: false,
                dynamic_tex_refs: vec![],
                bind_group_generation: 1,
            })
            .unwrap();
        let mat_b = core
            .register_material(MaterialMeta {
                shader_program_id: shader,
                layout_family_id: LAYOUT_FAMILY_SCENE_4BGL,
                render_state_bits: 0x02,
                variant_flags: 0,
                queue: 3000,
                param_bytes: vec![1; 16],
                param_dirty: false,
                dynamic_tex_refs: vec![],
                bind_group_generation: 1,
            })
            .unwrap();

        // 6 transparent objects interleaved across queues 3000..=3002:
        // - queue 3002 (oid=1) is farthest (z=0.99) but MUST render last (queue dominates depth)
        // - queue 3000 has near (oid=2, z=0.2) and far (oid=5, z=0.9) -> far before near
        // - queue 3001 has 3 same-depth (z=0.5) objects testing entity_order + material_id tie-breakers
        let specs: &[(u32, u16, u16, u32, f32)] = &[
            (1, 3002, 1, mat_a, 0.99),
            (2, 3000, 1, mat_a, 0.20),
            (3, 3001, 20, mat_a, 0.50),
            (4, 3001, 10, mat_b, 0.50),
            (5, 3000, 1, mat_a, 0.90),
            (6, 3001, 10, mat_a, 0.50),
        ];

        let mut payload = Vec::new();
        push_u32(&mut payload, OP_UPSERT_OBJECTS as u32);
        push_u32(&mut payload, specs.len() as u32);
        for &(oid, queue, entity_order, mat, _z) in specs {
            push_u32(&mut payload, oid);
            push_u32(&mut payload, mesh);
            push_u32(&mut payload, 1);
            push_u32(&mut payload, mat);
            push_u32(&mut payload, 0xFFFF_FFFF);
            push_u32(&mut payload, OBJ_FLAG_VISIBLE | OBJ_FLAG_FRUSTUM_CULLED);
            push_u32(&mut payload, 0);
            push_u32(&mut payload, ((queue as u32) << 16) | (entity_order as u32));
            for v in [-0.25f32, -0.25, -0.25, 0.25, 0.25, 0.25] {
                push_f32(&mut payload, v);
            }
        }
        push_u32(&mut payload, OP_SET_TRANSFORMS as u32);
        push_u32(&mut payload, specs.len() as u32);
        for &(oid, _, _, _, _) in specs {
            push_u32(&mut payload, oid);
        }
        for &(_, _, _, _, z) in specs {
            for f in [
                1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, z, 1.0,
            ] {
                push_f32(&mut payload, f);
            }
        }

        let mut delta = Vec::with_capacity(SCENE_DELTA_HEADER_BYTES + payload.len());
        push_u32(&mut delta, SCENE_DELTA_MAGIC);
        push_u32(&mut delta, SCENE_DELTA_VERSION);
        push_u32(&mut delta, 1);
        push_u32(&mut delta, 1);
        push_u32(&mut delta, 0);
        push_u32(&mut delta, DELTA_FLAG_BASELINE);
        push_u32(&mut delta, 2);
        push_u32(&mut delta, payload.len() as u32);
        push_f64(&mut delta, 0.016);
        push_f64(&mut delta, 0.016);
        push_f64(&mut delta, 0.016);
        push_u32(&mut delta, 0);
        push_u32(&mut delta, 0);
        delta.extend_from_slice(&payload);
        assert_eq!(core.commit_scene_delta(&delta).unwrap(), 1);

        let vp = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let count_view_binds = |phys: &[u32]| -> usize {
            let mut n = 0usize;
            let mut i = 0usize;
            while i < phys.len() {
                let header = phys[i];
                let op = (header & 0xFFFF) as u16;
                let words = ((header >> 16) as usize).max(1);
                if op == PHYS_SET_BIND_GROUP && i + 1 < phys.len() && phys[i + 1] == BGL_SLOT_VIEW {
                    n += 1;
                }
                i += words;
            }
            n
        };

        let run_ranges = |core: &mut RenderKernelCore,
                          frame_id: u64,
                          ranges: &[(u16, u16)],
                          draw_flags: u16| {
            core.begin_frame(frame_id, 64, 64).unwrap();
            let cull_id = core
                .cull(&CullParams {
                    view_proj: vp,
                    camera_pos: [0.0, 0.0, 0.0],
                    layer_mask: 0xFFFF_FFFF,
                    flags: 0,
                    lod_bias: 0.0,
                })
                .unwrap()
                .cull_id;
            let temp_rt = TEMP_TEXTURE_TAG_BIT | 1;
            let mut cmds = Vec::new();
            cmds.extend_from_slice(&[
                cmd_header(CMD_ACQUIRE_TEMP_TEX, 7),
                temp_rt,
                1 | (1 << 8),
                0,
                0,
                1 | (1 << 16),
                0x10,
            ]);
            cmds.extend_from_slice(&[
                cmd_header(CMD_BEGIN_RENDER_PASS, 11),
                1,
                1,
                temp_rt,
                0,
                0,
                0,
                0,
                0,
                0,
                0x3F80_0000,
            ]);
            for &(qmin, qmax) in ranges {
                cmds.extend_from_slice(&[
                    cmd_header(CMD_DRAW_RENDERERS, 11),
                    cull_id,
                    ((draw_flags as u32) << 16) | ((SORT_BACK_TO_FRONT as u32) << 8),
                    ((qmax as u32) << 16) | (qmin as u32),
                    0xFFFF_FFFF,
                    0,
                    64,
                    0,
                    0,
                    0,
                    1,
                ]);
            }
            cmds.push(cmd_header(CMD_END_RENDER_PASS, 1));
            let stats = core.submit_frame(&cmds).unwrap();
            let oids: Vec<u32> = core
                .draw_instance_rows
                .iter()
                .map(|&row| core.scene.object_ids[row as usize])
                .collect();
            let view_binds = count_view_binds(&core.resolved_phys_cmds);
            (stats.submitted_draw_count, oids, view_binds)
        };

        let (per_bucket_draws, per_bucket_oids, per_bucket_binds) = run_ranges(
            &mut core,
            1,
            &[(3000, 3000), (3001, 3001), (3002, 3002)],
            0,
        );
        let (collapsed_draws, collapsed_oids, collapsed_binds) =
            run_ranges(&mut core, 2, &[(3000, 3002)], DRAW_FLAG_SORT_BY_QUEUE);
        let (unified_draws, unified_oids, unified_binds) =
            run_ranges(&mut core, 3, &[(2501, 5000)], 0);

        // Expected strict bucketed order with DRAW_FLAG_SORT_BY_QUEUE:
        // queue 3000: oid=5 (z=0.90) -> oid=2 (z=0.20)
        // queue 3001: oid=6 (order=10, mat_a) -> oid=4 (order=10, mat_b) -> oid=3 (order=20, mat_a)
        // queue 3002: oid=1 (z=0.99)
        assert_eq!(per_bucket_oids, vec![5, 2, 6, 4, 3, 1]);
        assert_eq!(collapsed_oids, per_bucket_oids);
        assert_eq!(collapsed_draws, per_bucket_draws);
        assert_eq!(per_bucket_binds, 3);
        assert_eq!(collapsed_binds, 1);

        // Without DRAW_FLAG_SORT_BY_QUEUE, unified transparent pass sorts purely back-to-front by
        // depth across queues so e.g. custom-shadow transparent queues (3990+) still depth-sort
        // uniformly with default queue 3000 objects.
        assert_eq!(unified_oids, vec![1, 5, 6, 4, 3, 2]);
        assert_eq!(unified_draws, per_bucket_draws);
        assert_eq!(unified_binds, 1);
    }

    #[test]
    fn handle_pool_and_slot_table_reserved_lifecycle_and_recovery() {
        use crate::handles::{handle_generation, handle_slot, HandlePool, SlotTable};

        let mut pool = HandlePool::new();
        let mut table = SlotTable::<u32>::new();

        // Allocate -> insert_at -> lookup -> remove_reserved -> release -> reallocate bumps generation.
        let h1 = pool.allocate().unwrap();
        let h2 = pool.allocate().unwrap();
        assert_eq!(handle_slot(h1), 0);
        assert_eq!(handle_generation(h1), 1);
        assert_eq!(handle_slot(h2), 1);
        assert_eq!(pool.live_count(), 2);

        table.insert_at(h1, 100).unwrap();
        table.insert_at(h2, 200).unwrap();
        // Duplicate insert_at on an occupied slot fails cleanly.
        assert_eq!(table.insert_at(h1, 999), Err(HandleError::Invalid));
        assert_eq!(*table.get(h1).unwrap(), 100);

        // Before release, h1 slot is NOT reused even after remove_reserved.
        assert_eq!(table.remove_reserved(h1).unwrap(), 100);
        let h3 = pool.allocate().unwrap();
        assert_eq!(handle_slot(h3), 2);
        table.insert_at(h3, 300).unwrap();

        // Release h1 (simulating render thread finishing destroy) -> next allocate reuses slot 0 with gen=2.
        assert!(pool.release(h1));
        assert!(!pool.release(h1)); // double-release is harmless no-op
        let h1_reborn = pool.allocate().unwrap();
        assert_eq!(handle_slot(h1_reborn), 0);
        assert_eq!(handle_generation(h1_reborn), 2);
        assert_ne!(h1, h1_reborn);
        table.insert_at(h1_reborn, 101).unwrap();
        assert_eq!(table.get(h1), Err(HandleError::StaleGeneration));
        assert_eq!(*table.get(h1_reborn).unwrap(), 101);

        // Simulate failed async creation: allocated in pool, never inserted into table, later destroyed.
        let h_failed = pool.allocate().unwrap();
        assert!(table.remove_reserved(h_failed).is_err());
        assert!(pool.release(h_failed));
        let h_after_fail = pool.allocate().unwrap();
        assert_eq!(handle_slot(h_after_fail), handle_slot(h_failed));
        assert_eq!(
            handle_generation(h_after_fail),
            handle_generation(h_failed) + 1
        );

        // Simulate device recovery: reset bumps every slot generation so stale release is ignored.
        let pre_recovery = h1_reborn;
        pool.reset();
        table.clear();
        assert_eq!(pool.live_count(), 0);
        let post_recovery = pool.allocate().unwrap();
        assert_eq!(handle_slot(post_recovery), 0);
        assert_eq!(handle_generation(post_recovery), 3);
        table.insert_at(post_recovery, 777).unwrap();
        assert!(!pool.release(pre_recovery));
        assert_eq!(pool.live_count(), 1);
        assert_eq!(*table.get(post_recovery).unwrap(), 777);
    }

    #[test]
    fn op_set_instances_batches_without_row_explosion() {
        use crate::scene::{
            BATCH_INSTANCE_BIT, INSTANCE_FLAG_HAS_COLORS, INSTANCE_FLAG_WRITE_INDEX,
            OP_SET_INSTANCES,
        };
        let mut core = RenderKernelCore::new();
        let mesh = core
            .register_mesh(MeshMeta {
                vertex_layout_id: 1,
                index_count: 36,
                vertex_count: 24,
                is_uint32_index: false,
                topology: 0,
                submeshes: Vec::new(),
            })
            .unwrap();
        let mat = core
            .register_material(MaterialMeta {
                shader_program_id: 1,
                layout_family_id: LAYOUT_FAMILY_SCENE_4BGL,
                queue: 2000,
                render_state_bits: 0,
                variant_flags: 0,
                param_bytes: Vec::new(),
                param_dirty: false,
                dynamic_tex_refs: Vec::new(),
                bind_group_generation: 0,
            })
            .unwrap();

        // Upsert 2 objects: object 100 (InstancedMesh with 500 instances) + object 101 (single mesh).
        let inst_count = 500u32;
        let mut payload = Vec::new();
        push_u32(&mut payload, OP_UPSERT_OBJECTS as u32);
        push_u32(&mut payload, 2);
        for oid in [100u32, 101u32] {
            push_u32(&mut payload, oid);
            push_u32(&mut payload, mesh);
            push_u32(&mut payload, 1); // submesh_start=0, submesh_count=1
            push_u32(&mut payload, mat);
            push_u32(&mut payload, 1); // layer_mask
            push_u32(&mut payload, OBJ_FLAG_VISIBLE | OBJ_FLAG_CAST_SHADOW);
            push_u32(&mut payload, 0); // skin_slot
            push_u32(&mut payload, 2000 << 16); // queue=2000
            for &v in &[-10.0f32, -10.0, -10.0, 10.0, 10.0, 10.0] {
                push_f32(&mut payload, v);
            }
        }
        // Op 2: OP_SET_INSTANCES for object 100 with 500 local matrices + RGB colors.
        let flags = INSTANCE_FLAG_HAS_COLORS | INSTANCE_FLAG_WRITE_INDEX;
        let batch_bytes = 16 + (inst_count as usize) * 64 + (inst_count as usize) * 12;
        push_u32(&mut payload, (OP_SET_INSTANCES as u32) | ((flags as u32) << 16));
        push_u32(&mut payload, batch_bytes as u32);
        push_u32(&mut payload, 100);
        push_u32(&mut payload, inst_count);
        push_f32(&mut payload, 0.5);
        push_f32(&mut payload, 1.0);
        for i in 0..inst_count {
            let m = [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, i as f32, 0.0, 0.0,
                1.0,
            ];
            for v in m {
                push_f32(&mut payload, v);
            }
        }
        for _ in 0..inst_count {
            push_f32(&mut payload, 0.2);
            push_f32(&mut payload, 0.8);
            push_f32(&mut payload, 0.3);
        }

        let mut delta = Vec::with_capacity(SCENE_DELTA_HEADER_BYTES + payload.len());
        push_u32(&mut delta, SCENE_DELTA_MAGIC);
        push_u32(&mut delta, SCENE_DELTA_VERSION);
        push_u32(&mut delta, 1); // epoch
        push_u32(&mut delta, 1); // rev
        push_u32(&mut delta, 0); // base_rev
        push_u32(&mut delta, DELTA_FLAG_BASELINE);
        push_u32(&mut delta, 2); // op_count
        push_u32(&mut delta, payload.len() as u32);
        delta.extend_from_slice(&[0u8; 32]);
        delta.extend_from_slice(&payload);

        core.commit_scene_delta(&delta).unwrap();
        assert_eq!(core.scene.object_count(), 2);
        assert_eq!(core.scene.total_batch_instances, inst_count);
        let batch = core.scene.instance_batches.get(&100).unwrap();
        assert_eq!(batch.count, inst_count);
        assert_eq!(batch.batch_row_offset, 0);
        assert_eq!(batch.colors.len(), inst_count as usize);

        core.begin_frame(1, 640, 360).unwrap();
        let identity_vp = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let cull = core
            .cull(&CullParams {
                view_proj: identity_vp,
                camera_pos: [0.0, 0.0, 5.0],
                layer_mask: 1,
                flags: 0,
                lod_bias: 0.0,
            })
            .unwrap();
        let cull_id = cull.cull_id;
        assert_eq!(cull.visible_rows_len, 2);

        let mut cmds = Vec::new();
        cmds.push(cmd_header(CMD_BEGIN_RENDER_PASS, 11));
        cmds.push(1);
        cmds.push(1); // 1 color, no depth
        cmds.extend_from_slice(&[crate::pso::SURFACE_SWAPCHAIN_HANDLE, 0, 0, 0, 0, 0, 0, 0]);
        cmds.push(cmd_header(CMD_DRAW_RENDERERS, 11));
        cmds.push(cull_id); // cull_id
        cmds.push((1u32 << 16) | 1); // layer=1, queue range packed below
        cmds.push((2000u32 << 16) | 2000);
        cmds.push(((SORT_MATERIAL_PSO as u32) << 16) | (DRAW_FLAG_INSTANCING as u32));
        cmds.push(0); // view_uniform_off
        cmds.push(256); // view_uniform_len
        cmds.push(0); // extra_bindings
        cmds.push(0); // override_shader
        cmds.push(0); // view_slot_mode
        cmds.push(1); // pass_attachment_id
        cmds.push(cmd_header(CMD_END_RENDER_PASS, 1));

        let stats = core.submit_frame(&cmds).unwrap();
        assert_eq!(stats.submitted_draw_count, 2);
        // Only the 1 single-instance object pushes into `draw_instance_rows`; the 500-instance
        // batch addresses the pre-filled identity region via `BATCH_INSTANCE_BIT | 0`.
        assert_eq!(core.draw_instance_rows.len(), 1);
        let mut found_batch_draw = false;
        let mut c = 0usize;
        while c < core.resolved_phys_cmds.len() {
            let hdr = core.resolved_phys_cmds[c];
            let op = (hdr & 0xFFFF) as u16;
            let len = (hdr >> 16) as usize;
            if op == PHYS_DRAW_INDEXED
                && core.resolved_phys_cmds[c + 2] == inst_count
                && core.resolved_phys_cmds[c + 5] == (BATCH_INSTANCE_BIT | 0)
            {
                found_batch_draw = true;
            }
            c += len;
        }
        assert!(found_batch_draw, "expected 500-instance batch draw with BATCH_INSTANCE_BIT");

        // Removing parent object 100 frees its instance batch and resets total_batch_instances.
        let mut rm_payload = Vec::new();
        push_u32(&mut rm_payload, OP_REMOVE_OBJECTS as u32);
        push_u32(&mut rm_payload, 1);
        push_u32(&mut rm_payload, 100);
        let mut rm_delta = Vec::with_capacity(SCENE_DELTA_HEADER_BYTES + rm_payload.len());
        push_u32(&mut rm_delta, SCENE_DELTA_MAGIC);
        push_u32(&mut rm_delta, SCENE_DELTA_VERSION);
        push_u32(&mut rm_delta, 1);
        push_u32(&mut rm_delta, 2);
        push_u32(&mut rm_delta, 1);
        push_u32(&mut rm_delta, 0);
        push_u32(&mut rm_delta, 1);
        push_u32(&mut rm_delta, rm_payload.len() as u32);
        rm_delta.extend_from_slice(&[0u8; 32]);
        rm_delta.extend_from_slice(&rm_payload);
        core.commit_scene_delta(&rm_delta).unwrap();
        assert!(core.scene.instance_batches.is_empty());
        assert_eq!(core.scene.total_batch_instances, 0);
    }

    #[test]
    fn instance_batch_slot_allocator_keeps_surviving_batches_stable_and_clean() {
        use crate::scene::{
            DELTA_FLAG_BASELINE, OBJ_FLAG_VISIBLE, OP_REMOVE_OBJECTS, OP_SET_INSTANCES,
            OP_UPSERT_OBJECTS, SCENE_DELTA_HEADER_BYTES, SCENE_DELTA_MAGIC, SCENE_DELTA_VERSION,
        };

        let mut core = RenderKernelCore::new();
        let mesh = core
            .register_mesh(MeshMeta {
                vertex_layout_id: 1,
                index_count: 36,
                vertex_count: 24,
                is_uint32_index: false,
                topology: 0,
                submeshes: Vec::new(),
            })
            .unwrap();
        let mat = core
            .register_material(MaterialMeta {
                shader_program_id: 1,
                layout_family_id: LAYOUT_FAMILY_SCENE_4BGL,
                queue: 2000,
                render_state_bits: 0,
                variant_flags: 0,
                param_bytes: Vec::new(),
                param_dirty: false,
                dynamic_tex_refs: Vec::new(),
                bind_group_generation: 0,
            })
            .unwrap();

        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let push_f32 = |buf: &mut Vec<u8>, v: f32| buf.extend_from_slice(&v.to_le_bytes());
        let build_delta = |rev: u32, baseline: bool, op_count: u32, payload: &[u8]| -> Vec<u8> {
            let mut delta = Vec::with_capacity(SCENE_DELTA_HEADER_BYTES + payload.len());
            push_u32(&mut delta, SCENE_DELTA_MAGIC);
            push_u32(&mut delta, SCENE_DELTA_VERSION);
            push_u32(&mut delta, 1);
            push_u32(&mut delta, rev);
            push_u32(&mut delta, rev - 1);
            push_u32(&mut delta, if baseline { DELTA_FLAG_BASELINE } else { 0 });
            push_u32(&mut delta, op_count);
            push_u32(&mut delta, payload.len() as u32);
            delta.extend_from_slice(&[0u8; 32]);
            delta.extend_from_slice(payload);
            delta
        };
        let push_upsert = |payload: &mut Vec<u8>, object_id: u32| {
            push_u32(payload, OP_UPSERT_OBJECTS as u32);
            push_u32(payload, 1);
            push_u32(payload, object_id);
            push_u32(payload, mesh);
            push_u32(payload, 1u32 << 16);
            push_u32(payload, mat);
            push_u32(payload, 1);
            push_u32(payload, OBJ_FLAG_VISIBLE);
            push_u32(payload, 0);
            push_u32(payload, 2000);
            for v in [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0] {
                push_f32(payload, v);
            }
        };
        let push_instances = |payload: &mut Vec<u8>, object_id: u32, count: u32| {
            let body_len = 16 + (count as usize) * 64;
            push_u32(payload, OP_SET_INSTANCES as u32);
            push_u32(payload, body_len as u32);
            push_u32(payload, object_id);
            push_u32(payload, count);
            push_f32(payload, 0.0);
            push_f32(payload, 0.0);
            for _ in 0..count {
                for v in [
                    1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
                    1.0,
                ] {
                    push_f32(payload, v);
                }
            }
        };

        // Frame 1: create low-ID dynamic batch (10: 50 rows) + large static batch (20: 1000 rows).
        let mut p1 = Vec::new();
        push_upsert(&mut p1, 10);
        push_upsert(&mut p1, 20);
        push_instances(&mut p1, 10, 50);
        push_instances(&mut p1, 20, 1000);
        core.commit_scene_delta(&build_delta(1, true, 4, &p1)).unwrap();

        let off_static = core.scene.instance_batches.get(&20).unwrap().batch_row_offset;
        assert_eq!(off_static, 50);
        assert_eq!(core.scene.total_batch_instances, 1050);

        // Simulate GPU upload clearing dirty flags.
        for b in core.scene.instance_batches.values_mut() {
            b.dirty = false;
        }

        // Frame 2: remove low-ID batch 10. Static batch 20 MUST NOT move or become dirty!
        let mut p2 = Vec::new();
        push_u32(&mut p2, OP_REMOVE_OBJECTS as u32);
        push_u32(&mut p2, 1);
        push_u32(&mut p2, 10);
        core.commit_scene_delta(&build_delta(2, false, 1, &p2)).unwrap();

        let static_batch = core.scene.instance_batches.get(&20).unwrap();
        assert_eq!(static_batch.batch_row_offset, off_static);
        assert!(
            !static_batch.dirty,
            "removing another batch must not shift or dirty surviving static batches"
        );

        // Frame 3: re-add batch 10 with 40 instances — reuses the freed [0..50) slot without
        // moving static batch 20 or growing total_batch_instances.
        let mut p3 = Vec::new();
        push_upsert(&mut p3, 10);
        push_instances(&mut p3, 10, 40);
        core.commit_scene_delta(&build_delta(3, false, 2, &p3)).unwrap();

        assert_eq!(core.scene.instance_batches.get(&10).unwrap().batch_row_offset, 0);
        assert_eq!(core.scene.total_batch_instances, 1050);
        let static_batch = core.scene.instance_batches.get(&20).unwrap();
        assert_eq!(static_batch.batch_row_offset, off_static);
        assert!(!static_batch.dirty);

        // Frame 4: shrink batch 10 in-place (40 -> 20) — still keeps static batch 20 clean.
        let mut p4 = Vec::new();
        push_instances(&mut p4, 10, 20);
        core.commit_scene_delta(&build_delta(4, false, 1, &p4)).unwrap();

        assert_eq!(core.scene.instance_batches.get(&10).unwrap().batch_row_offset, 0);
        let static_batch = core.scene.instance_batches.get(&20).unwrap();
        assert_eq!(static_batch.batch_row_offset, off_static);
        assert!(!static_batch.dirty);

        // Frame 5: remove both batches -> total_batch_instances returns cleanly to 0.
        let mut p5 = Vec::new();
        push_u32(&mut p5, OP_REMOVE_OBJECTS as u32);
        push_u32(&mut p5, 2);
        push_u32(&mut p5, 10);
        push_u32(&mut p5, 20);
        core.commit_scene_delta(&build_delta(5, false, 1, &p5)).unwrap();

        assert!(core.scene.instance_batches.is_empty());
        assert_eq!(core.scene.total_batch_instances, 0);
    }
}
