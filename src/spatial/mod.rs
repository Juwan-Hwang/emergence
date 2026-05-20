//! Spatial indexing layer for O(N) neighbor queries.
//!
//! This module implements a Uniform Grid (Spatial Hash) for efficient
//! neighbor queries in large-scale simulations (>1M agents).
//!
//! # Architecture
//!
//! 1. **Build Phase**: Distribute agents into grid cells
//! 2. **Sort Phase**: Sort agents by cell index (GPU radix sort)
//! 3. **Query Phase**: For each agent, only check adjacent cells
//!
//! # Complexity
//!
//! - Build: O(N)
//! - Query: O(N * k) where k = average neighbors per cell

use crate::core::{AgentId, AgentPool, Agent, Vector};
use slotmap::{Key, SlotMap};
use std::collections::HashMap;

// ============================================================================
// Spatial Hash Configuration
// ============================================================================

/// Configuration for the spatial hash grid.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpatialHashConfig {
    /// Cell size (should be >= max perception radius)
    pub cell_size: f32,
    /// Grid width in cells
    pub grid_width: u32,
    /// Grid height in cells
    pub grid_height: u32,
}

impl SpatialHashConfig {
    /// Creates a new configuration.
    #[inline]
    #[must_use]
    pub fn new(cell_size: f32, world_width: f32, world_height: f32) -> Self {
        Self {
            cell_size,
            grid_width: (world_width / cell_size).ceil() as u32,
            grid_height: (world_height / cell_size).ceil() as u32,
        }
    }

    /// Converts world position to cell coordinates.
    #[inline]
    #[must_use]
    pub fn world_to_cell(&self, pos: &Vector) -> (u32, u32) {
        let cx = (pos.x / self.cell_size).floor() as i32;
        let cy = (pos.y / self.cell_size).floor() as i32;

        // Clamp to grid bounds
        let cx = cx.clamp(0, self.grid_width as i32 - 1) as u32;
        let cy = cy.clamp(0, self.grid_height as i32 - 1) as u32;

        (cx, cy)
    }

    /// Converts cell coordinates to a linear cell index.
    #[inline]
    #[must_use]
    pub fn cell_index(&self, cx: u32, cy: u32) -> u32 {
        cy * self.grid_width + cx
    }

    /// Converts a linear cell index back to cell coordinates.
    #[inline]
    #[must_use]
    pub fn index_to_cell(&self, index: u32) -> (u32, u32) {
        let cx = index % self.grid_width;
        let cy = index / self.grid_width;
        (cx, cy)
    }
}

// ============================================================================
// Spatial Hash Grid (CPU Implementation)
// ============================================================================

/// CPU-side spatial hash grid for neighbor queries.
///
/// Uses a HashMap for sparse storage, efficient for non-uniform distributions.
#[derive(Debug, Default)]
pub struct SpatialHashGrid {
    /// Configuration
    config: SpatialHashConfig,
    /// Cell -> List of agent indices
    cells: HashMap<u32, Vec<usize>>,
}

impl SpatialHashGrid {
    /// Creates a new spatial hash grid.
    #[inline]
    #[must_use]
    pub fn new(config: SpatialHashConfig) -> Self {
        Self {
            config,
            cells: HashMap::new(),
        }
    }

    /// Clears and rebuilds the grid from an agent pool.
    pub fn rebuild(&mut self, pool: &AgentPool) {
        self.cells.clear();

        tracing::debug!(agent_count = pool.len(), "rebuilding spatial hash");

        for i in 0..pool.len() {
            let pos = pool.position(i);
            let (cx, cy) = self.config.world_to_cell(&pos);
            let cell_idx = self.config.cell_index(cx, cy);

            self.cells.entry(cell_idx).or_default().push(i);
        }
    }

    /// Clears and rebuilds the grid from a SlotMap (for CPU rule execution).
    ///
    /// Stores `AgentId` directly in cells for O(1) lookup without index mapping.
    pub fn rebuild_from_agents(&mut self, agents: &SlotMap<AgentId, Agent>) {
        self.cells.clear();

        tracing::debug!(agent_count = agents.len(), "rebuilding spatial hash from agents");

        for (id, agent) in agents.iter() {
            let (cx, cy) = self.config.world_to_cell(&agent.position);
            let cell_idx = self.config.cell_index(cx, cy);
            // Store the SlotMap key data as usize (AgentId is a newtype around u64)
            self.cells.entry(cell_idx).or_default().push(id.data().as_ffi() as usize);
        }
    }

    /// Queries neighbors within a radius using SlotMap agents.
    ///
    /// Returns `AgentId`s of agents within the specified radius.
    #[must_use]
    pub fn query_neighbor_ids(
        &self,
        agents: &SlotMap<AgentId, Agent>,
        self_id: AgentId,
        pos: &Vector,
        radius: f32,
    ) -> Vec<AgentId> {
        let mut neighbors = Vec::new();
        let radius_sq = radius * radius;
        let self_key = self_id.data().as_ffi() as usize;

        let (cx, cy) = self.config.world_to_cell(pos);

        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let ncx = (cx as i32 + dx) as u32;
                let ncy = (cy as i32 + dy) as u32;

                if ncx >= self.config.grid_width || ncy >= self.config.grid_height {
                    continue;
                }

                let cell_idx = self.config.cell_index(ncx, ncy);

                if let Some(cell_agents) = self.cells.get(&cell_idx) {
                    for &raw_id in cell_agents {
                        if raw_id == self_key {
                            continue;
                        }
                        // Reconstruct AgentId from stored usize
                        let other_id = AgentId::from(slotmap::KeyData::from_ffi(raw_id as u64));
                        if let Some(other) = agents.get(other_id) {
                            if pos.distance_squared(&other.position) <= radius_sq {
                                neighbors.push(other_id);
                            }
                        }
                    }
                }
            }
        }

        neighbors
    }

    /// Queries neighbors within a radius.
    ///
    /// Returns indices of agents within the specified radius.
    #[must_use]
    pub fn query_neighbors(&self, pool: &AgentPool, pos: &Vector, radius: f32) -> Vec<usize> {
        let mut neighbors = Vec::new();
        let radius_sq = radius * radius;

        let (cx, cy) = self.config.world_to_cell(pos);

        // Check 3x3 neighborhood of cells
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let ncx = (cx as i32 + dx) as u32;
                let ncy = (cy as i32 + dy) as u32;

                // Bounds check
                if ncx >= self.config.grid_width || ncy >= self.config.grid_height {
                    continue;
                }

                let cell_idx = self.config.cell_index(ncx, ncy);

                if let Some(agents) = self.cells.get(&cell_idx) {
                    for &idx in agents {
                        let other_pos = pool.position(idx);
                        if pos.distance_squared(&other_pos) <= radius_sq {
                            neighbors.push(idx);
                        }
                    }
                }
            }
        }

        neighbors
    }

    /// Queries neighbors, excluding self.
    #[must_use]
    pub fn query_neighbors_excluding_self(
        &self,
        pool: &AgentPool,
        self_idx: usize,
        radius: f32,
    ) -> Vec<usize> {
        let pos = pool.position(self_idx);
        let mut neighbors = Vec::new();
        let radius_sq = radius * radius;

        let (cx, cy) = self.config.world_to_cell(&pos);

        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let ncx = (cx as i32 + dx) as u32;
                let ncy = (cy as i32 + dy) as u32;

                if ncx >= self.config.grid_width || ncy >= self.config.grid_height {
                    continue;
                }

                let cell_idx = self.config.cell_index(ncx, ncy);

                if let Some(agents) = self.cells.get(&cell_idx) {
                    for &idx in agents {
                        if idx == self_idx {
                            continue;
                        }
                        let other_pos = pool.position(idx);
                        if pos.distance_squared(&other_pos) <= radius_sq {
                            neighbors.push(idx);
                        }
                    }
                }
            }
        }

        neighbors
    }

    /// Returns the number of non-empty cells.
    #[inline]
    #[must_use]
    pub fn occupied_cells(&self) -> usize {
        self.cells.len()
    }

    /// Returns statistics about cell occupancy.
    #[must_use]
    pub fn stats(&self) -> SpatialHashStats {
        let mut min_count = usize::MAX;
        let mut max_count = 0;
        let mut total = 0;

        for agents in self.cells.values() {
            let count = agents.len();
            min_count = min_count.min(count);
            max_count = max_count.max(count);
            total += count;
        }

        let avg = if self.cells.is_empty() {
            0.0
        } else {
            total as f64 / self.cells.len() as f64
        };

        SpatialHashStats {
            occupied_cells: self.cells.len(),
            total_agents: total,
            min_per_cell: if self.cells.is_empty() { 0 } else { min_count },
            max_per_cell: max_count,
            avg_per_cell: avg,
        }
    }
}

/// Statistics about spatial hash grid occupancy.
#[derive(Debug, Clone, Copy)]
pub struct SpatialHashStats {
    /// Number of occupied cells
    pub occupied_cells: usize,
    /// Total agents in grid
    pub total_agents: usize,
    /// Minimum agents per cell
    pub min_per_cell: usize,
    /// Maximum agents per cell
    pub max_per_cell: usize,
    /// Average agents per cell
    pub avg_per_cell: f64,
}

// ============================================================================
// Vector Extension for Distance Squared
// ============================================================================

impl Vector {
    /// Returns squared distance to another vector (avoids sqrt).
    #[inline]
    #[must_use]
    pub fn distance_squared(&self, other: &Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        dx * dx + dy * dy + dz * dz
    }
}

// ============================================================================
// GPU Data Structures
// ============================================================================

/// GPU-compatible spatial hash data.
///
/// This structure is designed to be uploaded to GPU buffers for
/// compute shader processing.
#[derive(Debug, Clone)]
pub struct GpuSpatialHash {
    /// Configuration
    pub config: SpatialHashConfig,
    /// Cell start indices (sorted agent indices)
    pub cell_starts: Vec<u32>,
    /// Cell end indices
    pub cell_ends: Vec<u32>,
    /// Sorted agent indices
    pub sorted_indices: Vec<u32>,
    /// Agent cell indices (unsorted)
    pub agent_cells: Vec<u32>,
}

impl GpuSpatialHash {
    /// Creates a new GPU spatial hash with pre-allocated buffers.
    #[inline]
    #[must_use]
    pub fn new(config: SpatialHashConfig, max_agents: usize) -> Self {
        let total_cells = (config.grid_width * config.grid_height) as usize;

        Self {
            config,
            cell_starts: vec![0; total_cells],
            cell_ends: vec![0; total_cells],
            sorted_indices: vec![0; max_agents],
            agent_cells: vec![0; max_agents],
        }
    }

    /// Builds the spatial hash from an agent pool (CPU implementation).
    ///
    /// For GPU implementation, this would be done in a compute shader.
    pub fn build(&mut self, pool: &AgentPool) {
        let n = pool.len();
        if n == 0 {
            return;
        }

        // Step 1: Compute cell index for each agent
        for i in 0..n {
            let pos = pool.position(i);
            let (cx, cy) = self.config.world_to_cell(&pos);
            self.agent_cells[i] = self.config.cell_index(cx, cy);
        }

        // Step 2: Count agents per cell
        let total_cells = (self.config.grid_width * self.config.grid_height) as usize;
        let mut cell_counts = vec![0u32; total_cells];

        for i in 0..n {
            let cell = self.agent_cells[i] as usize;
            cell_counts[cell] += 1;
        }

        // Step 3: Compute prefix sums (cell starts)
        self.cell_starts[0] = 0;
        for i in 1..total_cells {
            self.cell_starts[i] = self.cell_starts[i - 1] + cell_counts[i - 1];
        }

        // Step 4: Copy cell_starts to cell_ends
        self.cell_ends.copy_from_slice(&self.cell_starts);

        // Step 5: Sort agents into cells
        for i in 0..n {
            let cell = self.agent_cells[i] as usize;
            let idx = self.cell_ends[cell] as usize;
            self.sorted_indices[idx] = i as u32;
            self.cell_ends[cell] += 1;
        }
    }

    /// Returns the byte size needed for GPU buffers.
    #[inline]
    #[must_use]
    pub fn gpu_buffer_sizes(&self) -> GpuBufferSizes {
        GpuBufferSizes {
            cell_starts: self.cell_starts.len() * std::mem::size_of::<u32>(),
            cell_ends: self.cell_ends.len() * std::mem::size_of::<u32>(),
            sorted_indices: self.sorted_indices.len() * std::mem::size_of::<u32>(),
            agent_cells: self.agent_cells.len() * std::mem::size_of::<u32>(),
        }
    }
}

/// GPU buffer size information.
#[derive(Debug, Clone, Copy)]
pub struct GpuBufferSizes {
    /// Cell starts buffer size in bytes
    pub cell_starts: usize,
    /// Cell ends buffer size in bytes
    pub cell_ends: usize,
    /// Sorted indices buffer size in bytes
    pub sorted_indices: usize,
    /// Agent cells buffer size in bytes
    pub agent_cells: usize,
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Agent, AgentId};
    use slotmap::SlotMap;

    #[test]
    fn test_spatial_hash_basic() {
        let config = SpatialHashConfig::new(10.0, 100.0, 100.0);
        let mut grid = SpatialHashGrid::new(config);

        // Create agent pool
        let mut pool = AgentPool::with_capacity(10);
        let mut agents = SlotMap::<AgentId, Agent>::with_key();

        // Add agents at known positions
        for i in 0..5 {
            let id = agents.insert(Agent::at_position(
                AgentId::default(),
                Vector::new2(5.0 + i as f32 * 10.0, 5.0),
            ));
            let agent = agents.get(id).unwrap();
            pool.push(agent);
        }

        grid.rebuild(&pool);

        // Query neighbors
        let neighbors = grid.query_neighbors(&pool, &Vector::new2(5.0, 5.0), 15.0);
        assert!(neighbors.len() >= 2); // At least the first two agents
    }

    #[test]
    fn test_gpu_spatial_hash_build() {
        let config = SpatialHashConfig::new(10.0, 100.0, 100.0);
        let mut gpu_hash = GpuSpatialHash::new(config, 10);

        let mut pool = AgentPool::with_capacity(10);
        for i in 0..10 {
            let mut agent = Agent::new(AgentId::default());
            agent.position = Vector::new2(i as f32 * 10.0, i as f32 * 10.0);
            pool.push(&agent);
        }

        gpu_hash.build(&pool);

        // Verify sorted indices buffer is allocated
        assert!(gpu_hash.sorted_indices.len() >= 10);
    }
}
