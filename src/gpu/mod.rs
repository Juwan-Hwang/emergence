//! GPU compute layer using wgpu.
//!
//! This module provides GPU-accelerated simulation using compute shaders.
//! It handles:
//! - Buffer management for agent data (SoA layout)
//! - Spatial hash construction on GPU
//! - Field diffusion/deposit with atomic-free private buffers
//! - Dynamic shader compilation

use crate::core::{AgentPool, SpaceBounds};
use crate::orchestration::{AtomNode, ShaderGenerator};
use std::collections::HashMap;
use wgpu::*;

// ============================================================================
// GPU Resources
// ============================================================================

/// GPU buffer sizes for a given agent count.
#[derive(Debug, Clone, Copy)]
pub struct GpuBufferSizes {
    /// Position buffer size (x, y, z per agent)
    pub positions: usize,
    /// Velocity buffer size
    pub velocities: usize,
    /// State buffer size
    pub states: usize,
    /// RNG state buffer size
    pub rng_states: usize,
    /// Shielded flags buffer size
    pub shielded: usize,
    /// Pending remove flags buffer size
    pub pending_remove: usize,
    /// Spatial hash cell starts
    pub cell_starts: usize,
    /// Spatial hash cell ends
    pub cell_ends: usize,
    /// Sorted indices
    pub sorted_indices: usize,
}

impl GpuBufferSizes {
    /// Calculates buffer sizes for a given agent count and grid dimensions.
    #[inline]
    #[must_use]
    pub fn new(num_agents: usize, grid_cells: usize) -> Self {
        Self {
            positions: num_agents * 3 * std::mem::size_of::<f32>(),
            velocities: num_agents * 3 * std::mem::size_of::<f32>(),
            states: num_agents * 4 * std::mem::size_of::<f32>(),
            rng_states: num_agents * std::mem::size_of::<u32>(),
            shielded: num_agents * std::mem::size_of::<f32>(),
            pending_remove: num_agents * std::mem::size_of::<f32>(),
            cell_starts: grid_cells * std::mem::size_of::<u32>(),
            cell_ends: grid_cells * std::mem::size_of::<u32>(),
            sorted_indices: num_agents * std::mem::size_of::<u32>(),
        }
    }

    /// Returns total GPU memory required.
    #[inline]
    #[must_use]
    pub fn total(&self) -> usize {
        self.positions
            + self.velocities
            + self.states
            + self.rng_states
            + self.shielded
            + self.pending_remove
            + self.cell_starts
            + self.cell_ends
            + self.sorted_indices
    }
}

// ============================================================================
// Field Deposit Buffer (Solution to Concurrent Write Challenge)
// ============================================================================

/// Private deposit buffer for each agent.
///
/// Instead of using atomic operations on field cells (which have precision
/// and performance issues), each agent writes to its own private buffer.
/// A separate merge pass combines all deposits into the field.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct DepositBuffer {
    /// Amount to deposit
    pub amount: f32,
    /// Field ID to deposit into
    pub field_id: u32,
    /// Grid cell X
    pub cell_x: u32,
    /// Grid cell Y
    pub cell_y: u32,
}

impl DepositBuffer {
    /// Creates a new deposit buffer entry.
    #[inline]
    #[must_use]
    pub const fn new(field_id: u32, cell_x: u32, cell_y: u32, amount: f32) -> Self {
        Self { amount, field_id, cell_x, cell_y }
    }
}

// ============================================================================
// GPU Configuration
// ============================================================================

/// GPU configuration.
#[derive(Debug, Clone)]
pub struct GpuConfig {
    /// Maximum agents
    pub max_agents: u32,
    /// Grid width in cells
    pub grid_width: u32,
    /// Grid height in cells
    pub grid_height: u32,
    /// Cell size
    pub cell_size: f32,
    /// Space bounds
    pub bounds: SpaceBounds,
    /// Workgroup size
    pub workgroup_size: u32,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            max_agents: 1_000_000,
            grid_width: 100,
            grid_height: 100,
            cell_size: 10.0,
            bounds: SpaceBounds::new2(1000.0, 1000.0),
            workgroup_size: 256,
        }
    }
}

// ============================================================================
// Managed GPU Buffers
// ============================================================================

/// A set of GPU buffers for agent data (SoA layout).
pub struct GpuAgentBuffers {
    /// Position buffer (x,y,z interleaved per agent)
    pub positions: Buffer,
    /// Velocity buffer (x,y,z interleaved per agent)
    pub velocities: Buffer,
    /// RNG state buffer (one u32 per agent)
    pub rng_states: Buffer,
    /// Shielded flags
    pub shielded: Buffer,
    /// Pending remove flags
    pub pending_remove: Buffer,
    /// Current number of agents
    pub count: u32,
    /// Buffer capacity
    pub capacity: u32,
}

impl GpuAgentBuffers {
    /// Creates GPU agent buffers with the given capacity.
    pub fn new(device: &Device, capacity: u32) -> Self {
        let pos_size = (capacity as usize * 3 * std::mem::size_of::<f32>()) as u64;
        let rng_size = (capacity as usize * std::mem::size_of::<u32>()) as u64;
        let flag_size = (capacity as usize * std::mem::size_of::<f32>()) as u64;

        let positions = device.create_buffer(&BufferDescriptor {
            label: Some("GPU Positions"),
            size: pos_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let velocities = device.create_buffer(&BufferDescriptor {
            label: Some("GPU Velocities"),
            size: pos_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let rng_states = device.create_buffer(&BufferDescriptor {
            label: Some("GPU RNG States"),
            size: rng_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let shielded = device.create_buffer(&BufferDescriptor {
            label: Some("GPU Shielded"),
            size: flag_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let pending_remove = device.create_buffer(&BufferDescriptor {
            label: Some("GPU Pending Remove"),
            size: flag_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Self {
            positions,
            velocities,
            rng_states,
            shielded,
            pending_remove,
            count: 0,
            capacity,
        }
    }

    /// Uploads agent pool data to GPU buffers.
    pub fn upload(&mut self, queue: &Queue, pool: &AgentPool) {
        let n = pool.len() as u32;
        self.count = n;

        if n == 0 {
            return;
        }

        // Pack positions into interleaved f32 array [x0,y0,z0, x1,y1,z1, ...]
        let mut pos_data = Vec::with_capacity(n as usize * 3);
        let mut vel_data = Vec::with_capacity(n as usize * 3);
        for i in 0..pool.len() {
            pos_data.push(pool.positions_x[i]);
            pos_data.push(pool.positions_y[i]);
            pos_data.push(pool.positions_z[i]);
            vel_data.push(pool.velocities_x[i]);
            vel_data.push(pool.velocities_y[i]);
            vel_data.push(pool.velocities_z[i]);
        }

        queue.write_buffer(&self.positions, 0, bytemuck::cast_slice(&pos_data));
        queue.write_buffer(&self.velocities, 0, bytemuck::cast_slice(&vel_data));
        queue.write_buffer(&self.rng_states, 0, bytemuck::cast_slice(&pool.rng_states));

        // Shielded and pending_remove as f32 arrays
        queue.write_buffer(&self.shielded, 0, bytemuck::cast_slice(&pool.shielded));
        queue.write_buffer(&self.pending_remove, 0, bytemuck::cast_slice(&pool.pending_remove));
    }

    /// Downloads positions from GPU back to an agent pool.
    ///
    /// Uses a staging buffer for synchronous readback.
    /// Note: This is a blocking operation. For async use, prefer `download_positions_async`.
    pub fn download_positions(&self, device: &Device, queue: &Queue) -> Vec<f32> {
        let bytes = (self.count as usize * 3 * std::mem::size_of::<f32>()) as u64;
        if bytes == 0 {
            return Vec::new();
        }

        // Create staging buffer
        let staging = device.create_buffer(&BufferDescriptor {
            label: Some("Position Staging"),
            size: bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Download Positions"),
        });

        encoder.copy_buffer_to_buffer(&self.positions, 0, &staging, 0, bytes);

        queue.submit(std::iter::once(encoder.finish()));
        device.poll(wgpu::Maintain::Wait);

        // Map and read synchronously
        let slice = staging.slice(..);
        // wgpu mapping is async; we use a simple poll loop
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(wgpu::Maintain::Wait);

        // Wait for mapping to complete
        let mapping_result = rx.recv().expect("mapping callback should fire");
        mapping_result.expect("buffer mapping should succeed");

        let data = slice.get_mapped_range();
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();

        tracing::debug!(count = self.count, "Positions downloaded from GPU");
        result
    }
}

// ============================================================================
// GPU Context
// ============================================================================

/// GPU context holding all wgpu resources.
pub struct GpuContext {
    /// wgpu device
    pub device: Device,
    /// wgpu queue
    pub queue: Queue,
    /// Shader generator
    pub shader_gen: ShaderGenerator,
    /// Cached pipelines
    pipelines: HashMap<String, ComputePipeline>,
    /// Agent buffers
    pub agent_buffers: Option<GpuAgentBuffers>,
    /// Configuration
    pub config: GpuConfig,
}

impl GpuContext {
    /// Creates a new GPU context.
    ///
    /// # Errors
    /// Returns an error if wgpu initialization fails.
    pub async fn new(config: GpuConfig) -> Result<Self, GpuError> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::all(),
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;

        let (device, queue) = adapter
            .request_device(
                &DeviceDescriptor {
                    label: Some("Emergence GPU Device"),
                    required_features: Features::empty(),
                    required_limits: Limits::default(),
                },
                None,
            )
            .await
            .map_err(|e| GpuError::DeviceCreation(e.to_string()))?;

        Ok(Self {
            device,
            queue,
            shader_gen: ShaderGenerator::new(),
            pipelines: HashMap::new(),
            agent_buffers: None,
            config,
        })
    }

    /// Allocates GPU agent buffers.
    pub fn allocate_buffers(&mut self) {
        let buffers = GpuAgentBuffers::new(&self.device, self.config.max_agents);
        self.agent_buffers = Some(buffers);
        tracing::info!(max_agents = self.config.max_agents, "GPU buffers allocated");
    }

    /// Uploads agent pool to GPU buffers.
    pub fn upload_agents(&mut self, pool: &AgentPool) {
        if let Some(ref mut buffers) = self.agent_buffers {
            buffers.upload(&self.queue, pool);
            tracing::debug!(count = pool.len(), "Agents uploaded to GPU");
        } else {
            self.allocate_buffers();
            if let Some(ref mut buffers) = self.agent_buffers {
                buffers.upload(&self.queue, pool);
            }
        }
    }

    /// Gets or creates a compute pipeline for a behavior chain.
    pub fn get_or_create_pipeline(&mut self, atoms: &[AtomNode]) -> Result<&ComputePipeline, GpuError> {
        let shader_code = self.shader_gen.generate(atoms);
        let cache_key = format!("{:?}", atoms.iter().map(|a| a.atom_type).collect::<Vec<_>>());

        if !self.pipelines.contains_key(&cache_key) {
            let shader = self.device.create_shader_module(ShaderModuleDescriptor {
                label: Some("Behavior Shader"),
                source: ShaderSource::Wgsl(shader_code.into()),
            });

            let pipeline_layout = self.device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("Behavior Pipeline Layout"),
                bind_group_layouts: &[],
                push_constant_ranges: &[],
            });

            let pipeline = self.device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("Behavior Pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: "main",
                compilation_options: Default::default(),
            });

            self.pipelines.insert(cache_key.clone(), pipeline);
            tracing::info!(atoms = cache_key.len(), "New GPU pipeline compiled");
        }

        self.pipelines.get(&cache_key).ok_or(GpuError::PipelineNotFound)
    }

    /// Executes a compute pass with the given pipeline.
    pub fn execute(&self, pipeline: &ComputePipeline, num_agents: u32) {
        let wg = self.config.workgroup_size;
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Behavior Compute"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("Behavior Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(num_agents.div_ceil(wg), 1, 1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Returns the number of cached pipelines.
    #[must_use]
    pub fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }
}

// ============================================================================
// Errors
// ============================================================================

/// GPU errors.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// No suitable adapter found
    #[error("No suitable GPU adapter found")]
    NoAdapter,

    /// Device creation failed
    #[error("Failed to create GPU device: {0}")]
    DeviceCreation(String),

    /// Pipeline not found
    #[error("Compute pipeline not found")]
    PipelineNotFound,

    /// Shader compilation failed
    #[error("Shader compilation failed: {0}")]
    ShaderCompilation(String),
}

// ============================================================================
// WGSL: Spatial Hash Construction
// ============================================================================

/// WGSL code for building spatial hash on GPU.
pub const SPATIAL_HASH_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> positions: array<f32>;
@group(0) @binding(1) var<storage, read_write> agent_cells: array<u32>;
@group(0) @binding(2) var<storage, read_write> cell_counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cell_starts: array<u32>;
@group(0) @binding(4) var<storage, read_write> cell_ends: array<u32>;
@group(0) @binding(5) var<storage, read_write> sorted_indices: array<u32>;

@group(1) @binding(0) var<uniform> num_agents: u32;
@group(1) @binding(1) var<uniform> grid_width: u32;
@group(1) @binding(2) var<uniform> grid_height: u32;
@group(1) @binding(3) var<uniform> cell_size: f32;

@compute @workgroup_size(256)
fn compute_cells(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= num_agents) { return; }
    let x = positions[idx * 3u];
    let y = positions[idx * 3u + 1u];
    let cx = u32(x / cell_size);
    let cy = u32(y / cell_size);
    let cell_idx = min(cy, grid_height - 1u) * grid_width + min(cx, grid_width - 1u);
    agent_cells[idx] = cell_idx;
    atomicAdd(&cell_counts[cell_idx], 1u);
}

@compute @workgroup_size(256)
fn sort_into_cells(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= num_agents) { return; }
    let cell = agent_cells[idx];
    let slot = atomicAdd(&cell_ends[cell], 1u);
    sorted_indices[slot] = idx;
}
"#;

// ============================================================================
// WGSL: Field Deposit Merge
// ============================================================================

/// WGSL code for merging deposit buffers into fields.
pub const FIELD_MERGE_WGSL: &str = r#"
struct Deposit {
    amount: f32,
    field_id: u32,
    cell_x: u32,
    cell_y: u32,
}

@group(0) @binding(0) var<storage, read> deposits: array<Deposit>;
@group(0) @binding(1) var<storage, read_write> fields: array<f32>;

@group(1) @binding(0) var<uniform> num_deposits: u32;
@group(1) @binding(1) var<uniform> field_width: u32;

@compute @workgroup_size(256)
fn merge_deposits(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= num_deposits) { return; }
    let deposit = deposits[idx];
    let cell_idx = deposit.cell_y * field_width + deposit.cell_x;
    fields[cell_idx] = fields[cell_idx] + deposit.amount;
}
"#;

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buffer_sizes() {
        let sizes = GpuBufferSizes::new(1_000_000, 1000 * 1000);
        assert!(sizes.positions > 0);
        assert!(sizes.total() > 0);
        let total_mb = sizes.total() as f64 / (1024.0 * 1024.0);
        assert!(total_mb > 50.0 && total_mb < 500.0);
    }

    #[test]
    fn test_deposit_buffer() {
        let deposit = DepositBuffer::new(0, 10, 20, 0.5);
        assert_eq!(deposit.field_id, 0);
        assert_eq!(deposit.cell_x, 10);
        assert_eq!(deposit.cell_y, 20);
        assert!((deposit.amount - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_deposit_buffer_pod_alignment() {
        assert_eq!(std::mem::size_of::<DepositBuffer>(), 16);
        assert_eq!(std::mem::align_of::<DepositBuffer>(), 4);
    }
}
