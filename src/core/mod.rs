//! Core data structures for the emergence simulation engine.
//!
//! This module provides the fundamental types used throughout the system:
//! - [`Vector`]: 2D/3D vector with SIMD support
//! - [`Agent`]: Individual entity in the simulation
//! - [`Field`]: Discrete grid field for chemical/toxin/pheromone
//! - [`Link`]: Topological connection between agents
//! - [`AgentPool`]: SoA storage for efficient GPU transfer

use nalgebra::{Vector2, Vector3};
use serde::{Deserialize, Serialize};
use slotmap::new_key_type;
use std::collections::HashMap;

// ============================================================================
// Type Aliases & Newtypes
// ============================================================================

new_key_type! {
    /// Unique identifier for an agent in the simulation.
    pub struct AgentId;
}

new_key_type! {
    /// Unique identifier for a field in the simulation.
    pub struct FieldId;
}

new_key_type! {
    /// Unique identifier for a link between agents.
    pub struct LinkId;
}

// ============================================================================
// Vector Types
// ============================================================================

/// A 2D or 3D vector supporting both CPU and GPU operations.
///
/// Uses `nalgebra` internally for SIMD-accelerated math.
/// The `z` component defaults to 0.0 for 2D simulations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[repr(C)]
pub struct Vector {
    /// X component
    pub x: f32,
    /// Y component
    pub y: f32,
    /// Z component (0.0 for 2D)
    pub z: f32,
}

impl Vector {
    /// Zero vector
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    /// Unit vector along X axis
    pub const UNIT_X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };

    /// Unit vector along Y axis
    pub const UNIT_Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };

    /// Unit vector along Z axis
    pub const UNIT_Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    /// Creates a new 2D vector (z = 0.0).
    #[inline]
    #[must_use]
    pub const fn new2(x: f32, y: f32) -> Self {
        Self { x, y, z: 0.0 }
    }

    /// Creates a new 3D vector.
    #[inline]
    #[must_use]
    pub const fn new3(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Returns the magnitude (length) of the vector.
    #[inline]
    #[must_use]
    pub fn magnitude(&self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    /// Returns the squared magnitude (avoids sqrt for comparisons).
    #[inline]
    #[must_use]
    pub fn magnitude_squared(&self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    /// Returns a unit vector in the same direction, or zero if magnitude is zero.
    #[inline]
    #[must_use]
    pub fn normalize(&self) -> Self {
        let mag = self.magnitude();
        if mag > f32::EPSILON {
            Self {
                x: self.x / mag,
                y: self.y / mag,
                z: self.z / mag,
            }
        } else {
            Self::ZERO
        }
    }

    /// Returns the Euclidean distance to another vector.
    #[inline]
    #[must_use]
    pub fn distance_to(&self, other: &Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// Returns a vector pointing from self to other, normalized.
    #[inline]
    #[must_use]
    pub fn direction_to(&self, other: &Self) -> Self {
        (*other - *self).normalize()
    }

    /// Linear interpolation between two vectors.
    #[inline]
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        *self + (*other - *self) * t
    }

    /// Dot product with another vector.
    #[inline]
    #[must_use]
    pub fn dot(&self, other: &Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product (only meaningful for 3D vectors).
    #[inline]
    #[must_use]
    pub fn cross(&self, other: &Self) -> Self {
        Self::new3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    /// Clamps the magnitude to a maximum value.
    #[inline]
    #[must_use]
    pub fn clamp_magnitude(&self, max: f32) -> Self {
        let mag = self.magnitude();
        if mag > max && mag > f32::EPSILON {
            *self * (max / mag)
        } else {
            *self
        }
    }
}

impl Default for Vector {
    fn default() -> Self {
        Self::ZERO
    }
}

impl std::ops::Add for Vector {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self::new3(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl std::ops::Sub for Vector {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new3(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl std::ops::Mul<f32> for Vector {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self::Output {
        Self::new3(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl std::ops::Div<f32> for Vector {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f32) -> Self::Output {
        if rhs.abs() > f32::EPSILON {
            Self::new3(self.x / rhs, self.y / rhs, self.z / rhs)
        } else {
            self
        }
    }
}

impl std::ops::AddAssign for Vector {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl std::ops::SubAssign for Vector {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl From<Vector2<f32>> for Vector {
    #[inline]
    fn from(v: Vector2<f32>) -> Self {
        Self::new2(v.x, v.y)
    }
}

impl From<Vector3<f32>> for Vector {
    #[inline]
    fn from(v: Vector3<f32>) -> Self {
        Self::new3(v.x, v.y, v.z)
    }
}

impl From<Vector> for Vector2<f32> {
    #[inline]
    fn from(v: Vector) -> Self {
        Self::new(v.x, v.y)
    }
}

impl From<Vector> for Vector3<f32> {
    #[inline]
    fn from(v: Vector) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

// ============================================================================
// Link - Topological Connection
// ============================================================================

/// Properties of a link between two agents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinkProperties {
    /// Elasticity/spring constant for physical connections
    pub elasticity: f32,
    /// Weight for weighted graph operations
    pub weight: f32,
    /// Custom properties
    pub custom: HashMap<String, f32>,
}

impl Default for LinkProperties {
    fn default() -> Self {
        Self {
            elasticity: 1.0,
            weight: 1.0,
            custom: HashMap::new(),
        }
    }
}

/// A directed or undirected link between two agents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Link {
    /// Source agent ID
    pub source_id: AgentId,
    /// Target agent ID
    pub target_id: AgentId,
    /// Link properties
    pub properties: LinkProperties,
}

impl Link {
    /// Creates a new link between two agents.
    #[inline]
    #[must_use]
    pub fn new(source_id: AgentId, target_id: AgentId) -> Self {
        Self {
            source_id,
            target_id,
            properties: LinkProperties::default(),
        }
    }

    /// Creates a new link with custom properties.
    #[inline]
    #[must_use]
    pub fn with_properties(source_id: AgentId, target_id: AgentId, properties: LinkProperties) -> Self {
        Self {
            source_id,
            target_id,
            properties,
        }
    }
}

// ============================================================================
// Message - Inter-agent Communication
// ============================================================================

/// A message sent between agents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    /// Message type identifier
    pub msg_type: String,
    /// Message payload
    pub payload: f32,
    /// Sender ID (optional)
    pub sender: Option<AgentId>,
}

// ============================================================================
// Agent - Individual Entity
// ============================================================================

/// Internal state of an agent (key-value store).
pub type AgentState = HashMap<String, f32>;

/// An individual agent in the simulation.
///
/// Agents have:
/// - Position and velocity in continuous space
/// - Internal state (key-value store)
/// - Inbox for inter-agent messaging
/// - Links to other agents
/// - Flags for shield and removal states
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Agent {
    /// Unique identifier
    pub id: AgentId,
    /// Position in continuous space
    pub position: Vector,
    /// Velocity vector
    pub velocity: Vector,
    /// Internal state register
    pub state: AgentState,
    /// Received messages queue
    pub inbox: Vec<Message>,
    /// Topological connections
    pub links: Vec<Link>,
    /// Shielded from receiving messages
    pub shielded: bool,
    /// Marked for removal at end of frame
    pub pending_remove: bool,
    /// Random number generator state (for reproducibility)
    pub rng_state: u64,
}

impl Agent {
    /// Creates a new agent with default state.
    #[inline]
    #[must_use]
    pub fn new(id: AgentId) -> Self {
        Self {
            id,
            position: Vector::ZERO,
            velocity: Vector::ZERO,
            state: HashMap::new(),
            inbox: Vec::new(),
            links: Vec::new(),
            shielded: false,
            pending_remove: false,
            rng_state: id.0.as_ffi(),
        }
    }

    /// Creates a new agent at a specific position.
    #[inline]
    #[must_use]
    pub fn at_position(id: AgentId, position: Vector) -> Self {
        Self {
            position,
            ..Self::new(id)
        }
    }

    /// Gets a state value, returning default if not present.
    #[inline]
    #[must_use]
    pub fn get_state(&self, key: &str) -> f32 {
        self.state.get(key).copied().unwrap_or(0.0)
    }

    /// Sets a state value.
    #[inline]
    pub fn set_state(&mut self, key: impl Into<String>, value: f32) {
        self.state.insert(key.into(), value);
    }

    /// Accumulates a value to a state key.
    #[inline]
    pub fn accumulate_state(&mut self, key: &str, delta: f32) {
        *self.state.entry(key.to_string()).or_insert(0.0) += delta;
    }

    /// Clears a state key.
    #[inline]
    pub fn clear_state(&mut self, key: &str) {
        self.state.remove(key);
    }
}

// ============================================================================
// Field - Discrete Grid
// ============================================================================

/// A discrete 2D grid field for chemicals, pheromones, etc.
///
/// Supports diffusion and decay operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Field {
    /// Field identifier
    pub id: FieldId,
    /// Grid width
    pub width: u32,
    /// Grid height
    pub height: u32,
    /// Cell size in world units
    pub cell_size: f32,
    /// Grid values (row-major order)
    pub grid: Vec<f32>,
    /// Diffusion coefficient (0.0 = no diffusion)
    pub diffusion: f32,
    /// Decay rate per step (0.0 = no decay, 1.0 = full decay)
    pub decay: f32,
}

impl Field {
    /// Creates a new field with all zeros.
    #[inline]
    #[must_use]
    pub fn new(id: FieldId, width: u32, height: u32, cell_size: f32) -> Self {
        Self {
            id,
            width,
            height,
            cell_size,
            grid: vec![0.0; (width * height) as usize],
            diffusion: 0.1,
            decay: 0.01,
        }
    }

    /// Converts world coordinates to grid cell indices.
    #[inline]
    #[must_use]
    pub fn world_to_grid(&self, pos: &Vector) -> (i32, i32) {
        (
            (pos.x / self.cell_size).floor() as i32,
            (pos.y / self.cell_size).floor() as i32,
        )
    }

    /// Converts grid cell indices to world coordinates (cell center).
    #[inline]
    #[must_use]
    pub fn grid_to_world(&self, gx: i32, gy: i32) -> Vector {
        Vector::new2(
            (gx as f32 + 0.5) * self.cell_size,
            (gy as f32 + 0.5) * self.cell_size,
        )
    }

    /// Samples the field at a world position (bilinear interpolation).
    #[inline]
    #[must_use]
    pub fn sample(&self, pos: &Vector) -> f32 {
        let (gx, gy) = self.world_to_grid(pos);

        // Boundary check
        if gx < 0 || gx >= self.width as i32 - 1 || gy < 0 || gy >= self.height as i32 - 1 {
            return 0.0;
        }

        // Bilinear interpolation
        let fx = (pos.x / self.cell_size).fract();
        let fy = (pos.y / self.cell_size).fract();

        let v00 = self.get_cell(gx, gy);
        let v10 = self.get_cell(gx + 1, gy);
        let v01 = self.get_cell(gx, gy + 1);
        let v11 = self.get_cell(gx + 1, gy + 1);

        let v0 = v00 * (1.0 - fx) + v10 * fx;
        let v1 = v01 * (1.0 - fx) + v11 * fx;

        v0 * (1.0 - fy) + v1 * fy
    }

    /// Gets the value at a grid cell.
    #[inline]
    #[must_use]
    pub fn get_cell(&self, gx: i32, gy: i32) -> f32 {
        if gx < 0 || gx >= self.width as i32 || gy < 0 || gy >= self.height as i32 {
            return 0.0;
        }
        self.grid[(gy as u32 * self.width + gx as u32) as usize]
    }

    /// Sets the value at a grid cell.
    #[inline]
    pub fn set_cell(&mut self, gx: i32, gy: i32, value: f32) {
        if gx >= 0 && gx < self.width as i32 && gy >= 0 && gy < self.height as i32 {
            self.grid[(gy as u32 * self.width + gx as u32) as usize] = value;
        }
    }

    /// Adds a value at a world position (deposit).
    #[inline]
    pub fn add_at(&mut self, pos: &Vector, amount: f32) {
        let (gx, gy) = self.world_to_grid(pos);
        if gx >= 0 && gx < self.width as i32 && gy >= 0 && gy < self.height as i32 {
            let idx = (gy as u32 * self.width + gx as u32) as usize;
            self.grid[idx] += amount;
        }
    }

    /// Computes the gradient at a world position.
    #[inline]
    #[must_use]
    pub fn gradient(&self, pos: &Vector, step: f32) -> Vector {
        let dx = self.sample(&Vector::new2(pos.x + step, pos.y))
            - self.sample(&Vector::new2(pos.x - step, pos.y));
        let dy = self.sample(&Vector::new2(pos.x, pos.y + step))
            - self.sample(&Vector::new2(pos.x, pos.y - step));

        Vector::new2(dx, dy).normalize()
    }

    /// Applies diffusion and decay to the field.
    ///
    /// Uses a simple 5-point stencil for diffusion.
    pub fn diffuse_and_decay(&mut self) {
        if self.diffusion == 0.0 && self.decay == 0.0 {
            return;
        }

        let mut new_grid = self.grid.clone();
        let w = self.width as usize;
        let h = self.height as usize;

        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let idx = y * w + x;
                let center = self.grid[idx];
                let neighbors = self.grid[idx - 1]
                    + self.grid[idx + 1]
                    + self.grid[idx - w]
                    + self.grid[idx + w];

                // Diffusion: average with neighbors
                let diffused = center * (1.0 - self.diffusion)
                    + (neighbors / 4.0) * self.diffusion;

                // Decay
                new_grid[idx] = diffused * (1.0 - self.decay);
            }
        }

        self.grid = new_grid;
    }
}

// ============================================================================
// AgentPool - SoA Storage for GPU Efficiency
// ============================================================================

/// Structure-of-Arrays storage for agents.
///
/// This layout is cache-friendly and enables efficient GPU buffer transfers.
/// Each attribute is stored in a contiguous array.
#[derive(Debug, Clone, Default)]
pub struct AgentPool {
    /// Agent IDs (stable)
    pub ids: Vec<AgentId>,
    /// X positions
    pub positions_x: Vec<f32>,
    /// Y positions
    pub positions_y: Vec<f32>,
    /// Z positions
    pub positions_z: Vec<f32>,
    /// X velocities
    pub velocities_x: Vec<f32>,
    /// Y velocities
    pub velocities_y: Vec<f32>,
    /// Z velocities
    pub velocities_z: Vec<f32>,
    /// Shielded flags (0.0 or 1.0 for GPU)
    pub shielded: Vec<f32>,
    /// Pending remove flags
    pub pending_remove: Vec<f32>,
    /// RNG states
    pub rng_states: Vec<u64>,
}

impl AgentPool {
    /// Creates a new empty pool with pre-allocated capacity.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            ids: Vec::with_capacity(capacity),
            positions_x: Vec::with_capacity(capacity),
            positions_y: Vec::with_capacity(capacity),
            positions_z: Vec::with_capacity(capacity),
            velocities_x: Vec::with_capacity(capacity),
            velocities_y: Vec::with_capacity(capacity),
            velocities_z: Vec::with_capacity(capacity),
            shielded: Vec::with_capacity(capacity),
            pending_remove: Vec::with_capacity(capacity),
            rng_states: Vec::with_capacity(capacity),
        }
    }

    /// Returns the number of agents.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Returns true if the pool is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Adds an agent to the pool.
    #[inline]
    pub fn push(&mut self, agent: &Agent) {
        self.ids.push(agent.id);
        self.positions_x.push(agent.position.x);
        self.positions_y.push(agent.position.y);
        self.positions_z.push(agent.position.z);
        self.velocities_x.push(agent.velocity.x);
        self.velocities_y.push(agent.velocity.y);
        self.velocities_z.push(agent.velocity.z);
        self.shielded.push(if agent.shielded { 1.0 } else { 0.0 });
        self.pending_remove
            .push(if agent.pending_remove { 1.0 } else { 0.0 });
        self.rng_states.push(agent.rng_state);
    }

    /// Gets an agent's position by index.
    #[inline]
    #[must_use]
    pub fn position(&self, index: usize) -> Vector {
        Vector::new3(
            self.positions_x[index],
            self.positions_y[index],
            self.positions_z[index],
        )
    }

    /// Gets an agent's velocity by index.
    #[inline]
    #[must_use]
    pub fn velocity(&self, index: usize) -> Vector {
        Vector::new3(
            self.velocities_x[index],
            self.velocities_y[index],
            self.velocities_z[index],
        )
    }

    /// Sets an agent's position by index.
    #[inline]
    pub fn set_position(&mut self, index: usize, pos: &Vector) {
        self.positions_x[index] = pos.x;
        self.positions_y[index] = pos.y;
        self.positions_z[index] = pos.z;
    }

    /// Sets an agent's velocity by index.
    #[inline]
    pub fn set_velocity(&mut self, index: usize, vel: &Vector) {
        self.velocities_x[index] = vel.x;
        self.velocities_y[index] = vel.y;
        self.velocities_z[index] = vel.z;
    }

    /// Clears all agents.
    #[inline]
    pub fn clear(&mut self) {
        self.ids.clear();
        self.positions_x.clear();
        self.positions_y.clear();
        self.positions_z.clear();
        self.velocities_x.clear();
        self.velocities_y.clear();
        self.velocities_z.clear();
        self.shielded.clear();
        self.pending_remove.clear();
        self.rng_states.clear();
    }

    /// Removes agents marked for removal.
    pub fn remove_pending(&mut self) {
        let mut write_idx = 0;
        for read_idx in 0..self.len() {
            if self.pending_remove[read_idx] == 0.0 {
                if write_idx != read_idx {
                    self.ids[write_idx] = self.ids[read_idx];
                    self.positions_x[write_idx] = self.positions_x[read_idx];
                    self.positions_y[write_idx] = self.positions_y[read_idx];
                    self.positions_z[write_idx] = self.positions_z[read_idx];
                    self.velocities_x[write_idx] = self.velocities_x[read_idx];
                    self.velocities_y[write_idx] = self.velocities_y[read_idx];
                    self.velocities_z[write_idx] = self.velocities_z[read_idx];
                    self.shielded[write_idx] = self.shielded[read_idx];
                    self.pending_remove[write_idx] = self.pending_remove[read_idx];
                    self.rng_states[write_idx] = self.rng_states[read_idx];
                }
                write_idx += 1;
            }
        }
        self.ids.truncate(write_idx);
        self.positions_x.truncate(write_idx);
        self.positions_y.truncate(write_idx);
        self.positions_z.truncate(write_idx);
        self.velocities_x.truncate(write_idx);
        self.velocities_y.truncate(write_idx);
        self.velocities_z.truncate(write_idx);
        self.shielded.truncate(write_idx);
        self.pending_remove.truncate(write_idx);
        self.rng_states.truncate(write_idx);
    }
}

// ============================================================================
// SpaceBounds - Simulation Boundary
// ============================================================================

/// Boundary configuration for the simulation space.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SpaceBounds {
    /// Minimum X coordinate
    pub min_x: f32,
    /// Maximum X coordinate
    pub max_x: f32,
    /// Minimum Y coordinate
    pub min_y: f32,
    /// Maximum Y coordinate
    pub max_y: f32,
    /// Minimum Z coordinate (for 3D)
    pub min_z: f32,
    /// Maximum Z coordinate (for 3D)
    pub max_z: f32,
}

impl SpaceBounds {
    /// Creates a new 2D boundary.
    #[inline]
    #[must_use]
    pub fn new2(width: f32, height: f32) -> Self {
        Self {
            min_x: 0.0,
            max_x: width,
            min_y: 0.0,
            max_y: height,
            min_z: 0.0,
            max_z: 0.0,
        }
    }

    /// Creates a new 3D boundary.
    #[inline]
    #[must_use]
    pub fn new3(width: f32, height: f32, depth: f32) -> Self {
        Self {
            min_x: 0.0,
            max_x: width,
            min_y: 0.0,
            max_y: height,
            min_z: 0.0,
            max_z: depth,
        }
    }

    /// Returns the width (X extent).
    #[inline]
    #[must_use]
    pub fn width(&self) -> f32 {
        self.max_x - self.min_x
    }

    /// Returns the height (Y extent).
    #[inline]
    #[must_use]
    pub fn height(&self) -> f32 {
        self.max_y - self.min_y
    }

    /// Returns the depth (Z extent).
    #[inline]
    #[must_use]
    pub fn depth(&self) -> f32 {
        self.max_z - self.min_z
    }

    /// Returns the distance to the nearest boundary and its normal.
    #[inline]
    #[must_use]
    pub fn boundary_distance(&self, pos: &Vector) -> (f32, Vector) {
        let dists = [
            pos.x - self.min_x,
            self.max_x - pos.x,
            pos.y - self.min_y,
            self.max_y - pos.y,
        ];

        let normals = [
            Vector::UNIT_X,
            Vector::new2(-1.0, 0.0),
            Vector::UNIT_Y,
            Vector::new2(0.0, -1.0),
        ];

        let mut min_idx = 0;
        let mut min_dist = f32::MAX;
        for (i, &d) in dists.iter().enumerate() {
            if d < min_dist {
                min_dist = d;
                min_idx = i;
            }
        }

        (min_dist, normals[min_idx])
    }

    /// Clamps a position to be within bounds.
    #[inline]
    #[must_use]
    pub fn clamp(&self, pos: &Vector) -> Vector {
        Vector::new3(
            pos.x.clamp(self.min_x, self.max_x),
            pos.y.clamp(self.min_y, self.max_y),
            pos.z.clamp(self.min_z, self.max_z),
        )
    }

    /// Wraps a position around the boundary (toroidal space).
    ///
    /// Uses `rem_euclid` to correctly handle arbitrary negative values,
    /// ensuring wrap-around works even for extreme velocities.
    #[inline]
    #[must_use]
    pub fn wrap(&self, pos: &Vector) -> Vector {
        Vector::new3(
            (pos.x - self.min_x).rem_euclid(self.width()) + self.min_x,
            (pos.y - self.min_y).rem_euclid(self.height()) + self.min_y,
            pos.z,
        )
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_operations() {
        let v1 = Vector::new2(3.0, 4.0);
        assert!((v1.magnitude() - 5.0).abs() < f32::EPSILON);

        let v2 = Vector::new2(1.0, 0.0);
        let v3 = Vector::new2(0.0, 1.0);
        assert!((v2.dot(&v3) - 0.0).abs() < f32::EPSILON);

        let normalized = Vector::new2(3.0, 4.0).normalize();
        assert!((normalized.magnitude() - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_field_sample() {
        let mut field = Field::new(FieldId::default(), 10, 10, 1.0);
        field.set_cell(5, 5, 1.0);

        // Sample at cell corner (5.0, 5.0) should return the cell value
        let val_corner = field.get_cell(5, 5);
        assert!((val_corner - 1.0).abs() < f32::EPSILON);

        // Sample at cell center using bilinear interpolation
        // Since only cell (5,5) has value 1.0, the interpolated value
        // at (5.5, 5.5) will be approximately 0.25
        let val = field.sample(&Vector::new2(5.5, 5.5));
        assert!(val > 0.0 && val < 1.0);
    }

    #[test]
    fn test_agent_pool() {
        let mut pool = AgentPool::with_capacity(100);

        let agent = Agent::new(AgentId::default());
        pool.push(&agent);

        assert_eq!(pool.len(), 1);
        assert_eq!(pool.position(0), Vector::ZERO);
    }
}
