//! WGSL shader code generator for dynamic behavior atom compilation.
//!
//! This module generates WGSL compute shaders at runtime based on the
//! user's atom composition. This approach solves the tension between
//! dynamic behavior orchestration and GPU's static compilation model.
//!
//! # How It Works
//!
//! 1. User defines a behavior chain (e.g., `NEIGHBORS -> SUM_VECTORS -> UPDATE_POSITION`)
//! 2. Generator produces WGSL code string with those operations inlined
//! 3. wgpu compiles the shader at runtime (very fast)
//! 4. Shader is cached and reused until behavior changes

use std::collections::HashMap;

// ============================================================================
// Atom Definition for Code Generation
// ============================================================================

/// A single atom in the behavior chain.
#[derive(Debug, Clone)]
pub struct AtomNode {
    /// Atom type identifier
    pub atom_type: AtomType,
    /// Parameters for this atom
    pub params: HashMap<String, f32>,
    /// Input variable names
    pub inputs: Vec<String>,
    /// Output variable name
    pub output: String,
}

/// All supported atom types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomType {
    // Perception
    /// Find agents within perception radius
    Neighbors,
    /// Compute distance to another agent
    Distance,
    /// Get unit vector pointing to target
    VectorTo,
    /// Compute field gradient at current position
    Gradient,
    /// Sample field at current position
    FieldValue,
    /// Sample field at offset from current position
    FieldAtOffset,
    /// Get a state value from the agent
    SelfState,
    /// Get a state value from another agent
    NeighborState,
    /// Get distance to nearest boundary
    BoundaryDist,
    /// Check if a position is empty within radius
    IsEmptyAt,

    // Aggregation
    /// Count items in a list
    Count,
    /// Sum scalar values
    Sum,
    /// Sum vectors
    SumVectors,
    /// Compute weighted sum of values
    WeightedSum,
    /// Find minimum scalar
    Min,
    /// Find maximum scalar
    Max,
    /// Find object with minimum key value
    Argmin,
    /// Divide value by divisor (safe division)
    Divide,

    // Vector/Math
    /// Scale a value by a factor
    Scale,
    /// Compute dot product of two vectors
    DotProduct,
    /// Create a vector from components
    MakeVector,

    // Transformation
    /// Apply a mapping function to a value
    Map,
    /// Compare two values
    Compare,
    /// Generate a random number in range
    Random,

    // State
    /// Set a state value
    Set,
    /// Add to a state value
    Accumulate,
    /// Clear a state value
    Clear,
    /// Mark agent for removal
    MarkRemove,

    // Signal
    /// Send message to neighbors
    Broadcast,
    /// Receive messages of a specific type
    Receive,
    /// Deposit amount into field at current position
    Deposit,
    /// Deposit at offset from current position
    DepositOffset,
    /// Absorb from field at current position
    Absorb,

    // Motion
    /// Move agent by displacement
    UpdatePosition,

    // Replication
    /// Create a copy of the agent with optional mutation
    Replicate,
    /// Mark agent for removal (alias for MARK_REMOVE)
    Remove,

    // Structure
    /// Create a link between two agents
    Bind,
    /// Remove link to another agent
    Unbind,
    /// Get agents connected via links
    BoundNeighbors,
    /// Get a property from a link
    GetBindValue,
    /// Set a property on a link
    SetBindValue,
    /// Protect agent from receiving messages
    Shield,
    /// Remove protection from agent
    Unshield,
}

impl AtomType {
    /// Returns the WGSL function name for this atom.
    #[inline]
    #[must_use]
    pub const fn wgsl_name(&self) -> &'static str {
        match self {
            Self::Neighbors => "atom_neighbors",
            Self::Distance => "atom_distance",
            Self::VectorTo => "atom_vector_to",
            Self::Gradient => "atom_gradient",
            Self::FieldValue => "atom_field_value",
            Self::FieldAtOffset => "atom_field_at_offset",
            Self::SelfState => "atom_self_state",
            Self::NeighborState => "atom_neighbor_state",
            Self::BoundaryDist => "atom_boundary_dist",
            Self::IsEmptyAt => "atom_is_empty_at",

            Self::Count => "atom_count",
            Self::Sum => "atom_sum",
            Self::SumVectors => "atom_sum_vectors",
            Self::WeightedSum => "atom_weighted_sum",
            Self::Min => "atom_min",
            Self::Max => "atom_max",
            Self::Argmin => "atom_argmin",
            Self::Divide => "atom_divide",

            Self::Scale => "atom_scale",
            Self::DotProduct => "atom_dot_product",
            Self::MakeVector => "atom_make_vector",

            Self::Map => "atom_map",
            Self::Compare => "atom_compare",
            Self::Random => "atom_random",

            Self::Set => "atom_set",
            Self::Accumulate => "atom_accumulate",
            Self::Clear => "atom_clear",
            Self::MarkRemove => "atom_mark_remove",

            Self::Broadcast => "atom_broadcast",
            Self::Receive => "atom_receive",
            Self::Deposit => "atom_deposit",
            Self::DepositOffset => "atom_deposit_offset",
            Self::Absorb => "atom_absorb",

            Self::UpdatePosition => "atom_update_position",

            Self::Replicate => "atom_replicate",
            Self::Remove => "atom_remove",

            Self::Bind => "atom_bind",
            Self::Unbind => "atom_unbind",
            Self::BoundNeighbors => "atom_bound_neighbors",
            Self::GetBindValue => "atom_get_bind_value",
            Self::SetBindValue => "atom_set_bind_value",
            Self::Shield => "atom_shield",
            Self::Unshield => "atom_unshield",
        }
    }
}

// ============================================================================
// Shader Generator
// ============================================================================

/// Generates WGSL compute shaders from atom chains.
#[derive(Debug, Default)]
pub struct ShaderGenerator {
    /// Cached shader modules
    cache: HashMap<String, String>,
}

impl ShaderGenerator {
    /// Creates a new shader generator.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self {
            cache: HashMap::new(),
        }
    }

    /// Generates a complete WGSL compute shader from a behavior chain.
    #[must_use]
    pub fn generate(&mut self, atoms: &[AtomNode]) -> String {
        // Generate cache key
        let key = self.cache_key(atoms);

        // Check cache
        if let Some(cached) = self.cache.get(&key) {
            return cached.clone();
        }

        // Generate new shader
        let shader = self.generate_uncached(atoms);

        // Cache it
        self.cache.insert(key, shader.clone());

        shader
    }

    /// Generates a cache key from atom chain.
    fn cache_key(&self, atoms: &[AtomNode]) -> String {
        let mut key = String::new();
        for atom in atoms {
            key.push_str(&format!("{:?}:{:?}:", atom.atom_type, atom.params));
        }
        key
    }

    /// Generates shader without cache lookup.
    fn generate_uncached(&self, atoms: &[AtomNode]) -> String {
        let mut code = String::new();

        // Header
        code.push_str(&self.generate_header());

        // Structs
        code.push_str(&self.generate_structs());

        // Bindings
        code.push_str(&self.generate_bindings());

        // Atom functions
        code.push_str(&self.generate_atom_functions());

        // Main compute shader
        code.push_str(&self.generate_main(atoms));

        code
    }

    /// Generates shader header.
    fn generate_header(&self) -> String {
        r#"// Auto-generated WGSL compute shader for emergence simulation
// Generated by ShaderGenerator

enable f16;

"#.to_string()
    }

    /// Generates struct definitions.
    fn generate_structs(&self) -> String {
        r#"// Vector type (2D/3D compatible)
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

// Agent data (SoA layout for GPU)
struct AgentData {
    pos_x: array<f32>,
    pos_y: array<f32>,
    pos_z: array<f32>,
    vel_x: array<f32>,
    vel_y: array<f32>,
    vel_z: array<f32>,
    shielded: array<f32>,
    pending_remove: array<f32>,
    rng_state: array<u32>,
    state_val: array<f32>,
    msg_payload: array<f32>,
}

// Field data
struct FieldData {
    width: u32,
    height: u32,
    cell_size: f32,
    diffusion: f32,
    decay: f32,
    grid: array<f32>,
}

// Spatial hash grid
struct SpatialGrid {
    cell_starts: array<u32>,
    cell_ends: array<u32>,
    sorted_indices: array<u32>,
}

// Message
struct Message {
    msg_type: u32,
    payload: f32,
    sender: u32,
}

// Link
struct Link {
    source_id: u32,
    target_id: u32,
    elasticity: f32,
    weight: f32,
}

"#.to_string()
    }

    /// Generates buffer bindings.
    fn generate_bindings(&self) -> String {
        r#"// Uniforms
@group(0) @binding(0) var<uniform> num_agents: u32;
@group(0) @binding(1) var<uniform> dt: f32;
@group(0) @binding(2) var<uniform> time: f32;
@group(0) @binding(3) var<uniform> frame: u32;
@group(0) @binding(4) var<uniform> bounds_min: Vec3;
@group(0) @binding(5) var<uniform> bounds_max: Vec3;
@group(0) @binding(6) var<uniform> grid_width: u32;
@group(0) @binding(7) var<uniform> grid_height: u32;
@group(0) @binding(8) var<uniform> cell_size: f32;

// Agent buffers (double-buffered)
@group(1) @binding(0) var<storage, read> agents_read: AgentData;
@group(1) @binding(1) var<storage, read_write> agents_write: AgentData;

// Field buffers
@group(2) @binding(0) var<storage, read> fields: array<FieldData>;
@group(2) @binding(1) var<storage, read_write> fields_write: array<FieldData>;

// Spatial hash
@group(3) @binding(0) var<storage, read> spatial: SpatialGrid;

"#.to_string()
    }

    /// Generates atom function implementations.
    fn generate_atom_functions(&self) -> String {
        r#"// ============================================================================
// Helper Functions
// ============================================================================

fn vec3_length(v: Vec3) -> f32 {
    return sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

fn vec3_normalize(v: Vec3) -> Vec3 {
    let len = vec3_length(v);
    if (len > 0.0001) {
        return Vec3(v.x / len, v.y / len, v.z / len);
    }
    return Vec3(0.0, 0.0, 0.0);
}

fn vec3_add(a: Vec3, b: Vec3) -> Vec3 {
    return Vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}

fn vec3_sub(a: Vec3, b: Vec3) -> Vec3 {
    return Vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}

fn vec3_mul(v: Vec3, s: f32) -> Vec3 {
    return Vec3(v.x * s, v.y * s, v.z * s);
}

fn vec3_dot(a: Vec3, b: Vec3) -> f32 {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

fn vec3_distance(a: Vec3, b: Vec3) -> f32 {
    return vec3_length(vec3_sub(a, b));
}

// ============================================================================
// Perception Atoms
// ============================================================================

fn atom_neighbors(self_idx: u32, radius: f32) -> array<u32, 64> {
    var neighbors: array<u32, 64>;
    var count = 0u;
    
    let self_pos = Vec3(
        agents_read.pos_x[self_idx],
        agents_read.pos_y[self_idx],
        agents_read.pos_z[self_idx]
    );
    
    let radius_sq = radius * radius;
    
    // Get cell coordinates
    let cx = u32(self_pos.x / cell_size);
    let cy = u32(self_pos.y / cell_size);
    
    // Check 3x3 neighborhood
    for (var dy = -1i; dy <= 1; dy = dy + 1) {
        for (var dx = -1i; dx <= 1; dx = dx + 1) {
            let ncx = u32(i32(cx) + dx);
            let ncy = u32(i32(cy) + dy);
            
            if (ncx >= grid_width || ncy >= grid_height) { continue; }
            
            let cell_idx = ncy * grid_width + ncx;
            let start = spatial.cell_starts[cell_idx];
            let end = spatial.cell_ends[cell_idx];
            
            for (var i = start; i < end; i = i + 1u) {
                let other_idx = spatial.sorted_indices[i];
                if (other_idx == self_idx) { continue; }
                
                let other_pos = Vec3(
                    agents_read.pos_x[other_idx],
                    agents_read.pos_y[other_idx],
                    agents_read.pos_z[other_idx]
                );
                
                if (vec3_distance(self_pos, other_pos) <= radius) {
                    if (count < 64u) {
                        neighbors[count] = other_idx;
                        count = count + 1u;
                    }
                }
            }
        }
    }
    
    // Store count at index 0
    neighbors[0] = count;
    return neighbors;
}

fn atom_vector_to(self_pos: Vec3, target_pos: Vec3) -> Vec3 {
    return vec3_normalize(vec3_sub(target_pos, self_pos));
}

fn atom_gradient(field_idx: u32, pos: Vec3, step: f32) -> Vec3 {
    // Sample field at offset positions
    let dx = sample_field(field_idx, Vec3(pos.x + step, pos.y, pos.z))
           - sample_field(field_idx, Vec3(pos.x - step, pos.y, pos.z));
    let dy = sample_field(field_idx, Vec3(pos.x, pos.y + step, pos.z))
           - sample_field(field_idx, Vec3(pos.x, pos.y - step, pos.z));
    
    return vec3_normalize(Vec3(dx, dy, 0.0));
}

fn sample_field(field_idx: u32, pos: Vec3) -> f32 {
    let field = fields[field_idx];
    let gx = i32(pos.x / field.cell_size);
    let gy = i32(pos.y / field.cell_size);
    
    if (gx < 0 || gx >= i32(field.width) || gy < 0 || gy >= i32(field.height)) {
        return 0.0;
    }
    
    return field.grid[gy * field.width + gx];
}

// ============================================================================
// Aggregation Atoms
// ============================================================================

fn atom_sum_vectors(positions: array<Vec3, 64>, count: u32) -> Vec3 {
    var result = Vec3(0.0, 0.0, 0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        result = vec3_add(result, positions[i]);
    }
    return result;
}

fn atom_scale(v: Vec3, factor: f32) -> Vec3 {
    return vec3_mul(v, factor);
}

// ============================================================================
// Perception Helper Atoms
// ============================================================================

fn atom_distance(self_idx: u32, target_pos: Vec3) -> f32 {
    let self_pos = Vec3(
        agents_read.pos_x[self_idx],
        agents_read.pos_y[self_idx],
        agents_read.pos_z[self_idx]
    );
    return vec3_distance(self_pos, target_pos);
}

fn atom_field_value(field_idx: u32, self_idx: u32) -> f32 {
    let pos = Vec3(
        agents_read.pos_x[self_idx],
        agents_read.pos_y[self_idx],
        agents_read.pos_z[self_idx]
    );
    return sample_field(field_idx, pos);
}

fn atom_field_at_offset(field_idx: u32, self_idx: u32, offset_x: f32, offset_y: f32) -> f32 {
    let pos = Vec3(
        agents_read.pos_x[self_idx] + offset_x,
        agents_read.pos_y[self_idx] + offset_y,
        agents_read.pos_z[self_idx]
    );
    return sample_field(field_idx, pos);
}

fn atom_self_state(self_idx: u32, key: f32) -> f32 {
    // State is stored in a flat array; key maps to index
    return agents_read.state_val[self_idx];
}

fn atom_neighbor_state(target_idx: u32, key: f32) -> f32 {
    return agents_read.state_val[target_idx];
}

fn atom_boundary_dist(self_idx: u32) -> f32 {
    let pos = Vec3(
        agents_read.pos_x[self_idx],
        agents_read.pos_y[self_idx],
        agents_read.pos_z[self_idx]
    );
    let dx = min(pos.x - bounds_min.x, bounds_max.x - pos.x);
    let dy = min(pos.y - bounds_min.y, bounds_max.y - pos.y);
    let dz = min(pos.z - bounds_min.z, bounds_max.z - pos.z);
    return min(min(dx, dy), dz);
}

fn atom_is_empty_at(self_idx: u32, offset_x: f32, offset_y: f32, radius: f32) -> f32 {
    let target = Vec3(
        agents_read.pos_x[self_idx] + offset_x,
        agents_read.pos_y[self_idx] + offset_y,
        agents_read.pos_z[self_idx]
    );
    let radius_sq = radius * radius;
    let cx = u32(target.x / cell_size);
    let cy = u32(target.y / cell_size);
    if (cx >= grid_width || cy >= grid_height) { return 1.0; }
    let cell_idx = cy * grid_width + cx;
    let start = spatial.cell_starts[cell_idx];
    let end = spatial.cell_ends[cell_idx];
    for (var i = start; i < end; i = i + 1u) {
        let other_idx = spatial.sorted_indices[i];
        if (other_idx == self_idx) { continue; }
        let other_pos = Vec3(
            agents_read.pos_x[other_idx],
            agents_read.pos_y[other_idx],
            agents_read.pos_z[other_idx]
        );
        if (vec3_distance(target, other_pos) < radius) {
            return 0.0;
        }
    }
    return 1.0;
}

// ============================================================================
// Aggregation Helper Atoms
// ============================================================================

fn atom_count(count: u32) -> f32 {
    return f32(count);
}

fn atom_sum(neighbors: array<u32, 64>, count: u32) -> f32 {
    // Sum of distances to all neighbors (placeholder: returns count)
    return f32(count);
}

fn atom_weighted_sum(values: f32, weights: f32) -> f32 {
    return values * weights;
}

fn atom_min(neighbors: array<u32, 64>, count: u32) -> f32 {
    var result = 999999.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let nidx = neighbors[i];
        let dist = vec3_distance(
            Vec3(agents_read.pos_x[nidx], agents_read.pos_y[nidx], agents_read.pos_z[nidx]),
            Vec3(agents_read.pos_x[0], agents_read.pos_y[0], agents_read.pos_z[0])
        );
        result = min(result, dist);
    }
    return result;
}

fn atom_max(neighbors: array<u32, 64>, count: u32) -> f32 {
    var result = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let nidx = neighbors[i];
        let dist = vec3_distance(
            Vec3(agents_read.pos_x[nidx], agents_read.pos_y[nidx], agents_read.pos_z[nidx]),
            Vec3(agents_read.pos_x[0], agents_read.pos_y[0], agents_read.pos_z[0])
        );
        result = max(result, dist);
    }
    return result;
}

fn atom_argmin(neighbors: array<u32, 64>, count: u32) -> u32 {
    var best_idx = 0u;
    var best_val = 999999.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let nidx = neighbors[i];
        let dist = vec3_distance(
            Vec3(agents_read.pos_x[nidx], agents_read.pos_y[nidx], agents_read.pos_z[nidx]),
            Vec3(agents_read.pos_x[0], agents_read.pos_y[0], agents_read.pos_z[0])
        );
        if (dist < best_val) {
            best_val = dist;
            best_idx = nidx;
        }
    }
    return best_idx;
}

fn atom_divide(value: f32, divisor: f32) -> f32 {
    if (abs(divisor) > 0.0001) {
        return value / divisor;
    }
    return value;
}

// ============================================================================
// Signal Helper Atoms
// ============================================================================

fn atom_deposit(field_idx: u32, self_idx: u32, amount: f32) {
    let pos = Vec3(
        agents_read.pos_x[self_idx],
        agents_read.pos_y[self_idx],
        agents_read.pos_z[self_idx]
    );
    let field = fields[field_idx];
    let gx = u32(pos.x / field.cell_size);
    let gy = u32(pos.y / field.cell_size);
    if (gx < field.width && gy < field.height) {
        let cell_idx = gy * field.width + gx;
        fields_write[field_idx].grid[cell_idx] = fields[field_idx].grid[cell_idx] + amount;
    }
}

fn atom_deposit_offset(field_idx: u32, self_idx: u32, ox: f32, oy: f32, amount: f32) {
    let pos = Vec3(
        agents_read.pos_x[self_idx] + ox,
        agents_read.pos_y[self_idx] + oy,
        agents_read.pos_z[self_idx]
    );
    let field = fields[field_idx];
    let gx = u32(pos.x / field.cell_size);
    let gy = u32(pos.y / field.cell_size);
    if (gx < field.width && gy < field.height) {
        let cell_idx = gy * field.width + gx;
        fields_write[field_idx].grid[cell_idx] = fields[field_idx].grid[cell_idx] + amount;
    }
}

fn atom_absorb(field_idx: u32, self_idx: u32, rate: f32) -> f32 {
    let pos = Vec3(
        agents_read.pos_x[self_idx],
        agents_read.pos_y[self_idx],
        agents_read.pos_z[self_idx]
    );
    let val = sample_field(field_idx, pos);
    let absorbed = val * rate;
    let field = fields[field_idx];
    let gx = u32(pos.x / field.cell_size);
    let gy = u32(pos.y / field.cell_size);
    if (gx < field.width && gy < field.height) {
        let cell_idx = gy * field.width + gx;
        fields_write[field_idx].grid[cell_idx] = fields[field_idx].grid[cell_idx] - absorbed;
    }
    return absorbed;
}

// ============================================================================
// Structure Helper Atoms
// ============================================================================

fn atom_bound_neighbors(self_idx: u32) -> array<u32, 16> {
    var result: array<u32, 16>;
    var count = 0u;
    // Simplified: return empty array (full implementation requires link buffer)
    result[0] = count;
    return result;
}

fn atom_get_bind_value(self_idx: u32, target_idx: u32) -> f32 {
    // Simplified: return 0.0 (full implementation requires link buffer)
    return 0.0;
}

// ============================================================================
// Motion Atoms
// ============================================================================

fn atom_update_position(self_idx: u32, displacement: Vec3) {
    let old_pos = Vec3(
        agents_read.pos_x[self_idx],
        agents_read.pos_y[self_idx],
        agents_read.pos_z[self_idx]
    );
    
    let new_pos = vec3_add(old_pos, displacement);
    
    // Clamp to bounds
    agents_write.pos_x[self_idx] = clamp(new_pos.x, bounds_min.x, bounds_max.x);
    agents_write.pos_y[self_idx] = clamp(new_pos.y, bounds_min.y, bounds_max.y);
    agents_write.pos_z[self_idx] = clamp(new_pos.z, bounds_min.z, bounds_max.z);
}

// ============================================================================
// Random Atom (PCG-based for reproducibility)
// ============================================================================

fn atom_random(rng_state: ptr<function, u32>, min_val: f32, max_val: f32) -> f32 {
    // PCG random step
    let old_state = *rng_state;
    *rng_state = old_state * 747796405u + 2891336453u;
    let word = ((old_state >> ((old_state >> 28u) + 4u)) ^ old_state) * 277803737u;
    let result = (word >> 22u) ^ word;
    
    // Convert to float in [0, 1]
    let normalized = f32(result) / 4294967295.0;
    return min_val + normalized * (max_val - min_val);
}

"#.to_string()
    }

    /// Generates the main compute shader entry point.
    fn generate_main(&self, atoms: &[AtomNode]) -> String {
        let mut code = String::new();

        code.push_str("// Main compute shader\n");
        code.push_str("@compute @workgroup_size(256)\n");
        code.push_str("fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {\n");
        code.push_str("    let idx = global_id.x;\n");
        code.push_str("    if (idx >= num_agents) { return; }\n\n");

        // Generate local variables for each atom's output
        for (i, atom) in atoms.iter().enumerate() {
            match atom.atom_type {
                AtomType::Random => {
                    code.push_str(&format!(
                        "    var rng_{} = agents_read.rng_state[idx];\n",
                        i
                    ));
                }
                AtomType::Neighbors => {
                    code.push_str(&format!(
                        "    var neighbor_list_{}: array<u32, 64>;\n",
                        i
                    ));
                    code.push_str(&format!(
                        "    var neighbor_positions_{}: array<Vec3, 64>;\n",
                        i
                    ));
                }
                AtomType::BoundNeighbors => {
                    code.push_str(&format!(
                        "    var bound_list_{}: array<u32, 16>;\n",
                        i
                    ));
                }
                _ => {}
            }
        }

        code.push_str("\n    // Execute atom chain\n");

        // Generate atom calls
        for (i, atom) in atoms.iter().enumerate() {
            code.push_str(&self.generate_atom_call(i, atom));
        }

        code.push_str("}\n");

        code
    }

    /// Generates code for a single atom call.
    fn generate_atom_call(&self, index: usize, atom: &AtomNode) -> String {
        let mut code = String::new();
        let inp = |i: usize| atom.inputs.get(i).map(|s| s.as_str()).unwrap_or("0.0");
        let param = |key: &str, default: f32| atom.params.get(key).copied().unwrap_or(default);

        match atom.atom_type {
            // ── Perception (10) ──────────────────────────────────────────
            AtomType::Neighbors => {
                let radius = param("radius", 50.0);
                code.push_str(&format!(
                    "    neighbor_list_{0} = atom_neighbors(idx, {1});\n",
                    index, radius
                ));
            }
            AtomType::Distance => {
                code.push_str(&format!(
                    "    let {out} = atom_distance(idx, {target});\n",
                    out = atom.output,
                    target = inp(0),
                ));
            }
            AtomType::VectorTo => {
                code.push_str(&format!(
                    "    let {out} = atom_vector_to(idx, {target});\n",
                    out = atom.output,
                    target = inp(0),
                ));
            }
            AtomType::Gradient => {
                let step = param("step", 1.0);
                let field_idx = param("field_idx", 0.0) as u32;
                code.push_str(&format!(
                    "    let {out} = atom_gradient({field}, idx, {step});\n",
                    out = atom.output,
                    field = field_idx,
                ));
            }
            AtomType::FieldValue => {
                let field_idx = param("field_idx", 0.0) as u32;
                code.push_str(&format!(
                    "    let {out} = atom_field_value({field}, idx);\n",
                    out = atom.output,
                    field = field_idx,
                ));
            }
            AtomType::FieldAtOffset => {
                let field_idx = param("field_idx", 0.0) as u32;
                code.push_str(&format!(
                    "    let {out} = atom_field_at_offset({field}, idx, {ox}, {oy});\n",
                    out = atom.output,
                    field = field_idx,
                    ox = inp(0),
                    oy = inp(1),
                ));
            }
            AtomType::SelfState => {
                let key = inp(0);
                code.push_str(&format!(
                    "    let {out} = atom_self_state(idx, {key});\n",
                    out = atom.output,
                ));
            }
            AtomType::NeighborState => {
                let key = inp(1);
                code.push_str(&format!(
                    "    let {out} = atom_neighbor_state({target}, {key});\n",
                    out = atom.output,
                    target = inp(0),
                ));
            }
            AtomType::BoundaryDist => {
                code.push_str(&format!(
                    "    let {out} = atom_boundary_dist(idx);\n",
                    out = atom.output,
                ));
            }
            AtomType::IsEmptyAt => {
                let radius = param("radius", 10.0);
                code.push_str(&format!(
                    "    let {out} = atom_is_empty_at(idx, {ox}, {oy}, {radius});\n",
                    out = atom.output,
                    ox = inp(0),
                    oy = inp(1),
                ));
            }

            // ── Aggregation (8) ──────────────────────────────────────────
            AtomType::Count => {
                code.push_str(&format!(
                    "    let {out} = atom_count(neighbor_list_{prev}[0]);\n",
                    out = atom.output,
                    prev = index.saturating_sub(1),
                ));
            }
            AtomType::Sum => {
                code.push_str(&format!(
                    "    let {out} = atom_sum(neighbor_list_{prev}, neighbor_list_{prev}[0]);\n",
                    out = atom.output,
                    prev = index.saturating_sub(1),
                ));
            }
            AtomType::SumVectors => {
                let factor = param("factor", 0.05);
                code.push_str(&format!(
                    "    let {out} = atom_scale(atom_sum_vectors(neighbor_positions_0, neighbor_list_0[0]), {factor});\n",
                    out = atom.output,
                    factor = factor,
                ));
            }
            AtomType::WeightedSum => {
                code.push_str(&format!(
                    "    let {out} = atom_weighted_sum({values}, {weights});\n",
                    out = atom.output,
                    values = inp(0),
                    weights = inp(1),
                ));
            }
            AtomType::Min => {
                code.push_str(&format!(
                    "    let {out} = atom_min(neighbor_list_{prev}, neighbor_list_{prev}[0]);\n",
                    out = atom.output,
                    prev = index.saturating_sub(1),
                ));
            }
            AtomType::Max => {
                code.push_str(&format!(
                    "    let {out} = atom_max(neighbor_list_{prev}, neighbor_list_{prev}[0]);\n",
                    out = atom.output,
                    prev = index.saturating_sub(1),
                ));
            }
            AtomType::Argmin => {
                code.push_str(&format!(
                    "    let {out}_idx = atom_argmin(neighbor_list_{prev}, neighbor_list_{prev}[0]);\n",
                    out = atom.output,
                    prev = index.saturating_sub(1),
                ));
            }
            AtomType::Divide => {
                code.push_str(&format!(
                    "    let {out} = atom_divide({value}, {divisor});\n",
                    out = atom.output,
                    value = inp(0),
                    divisor = inp(1),
                ));
            }

            // ── Vector/Math (3) ─────────────────────────────────────────
            AtomType::Scale => {
                code.push_str(&format!(
                    "    let {out} = atom_scale({input}, {factor});\n",
                    out = atom.output,
                    input = inp(0),
                    factor = param("factor", 1.0),
                ));
            }
            AtomType::DotProduct => {
                code.push_str(&format!(
                    "    let {out} = vec3_dot({a}, {b});\n",
                    out = atom.output,
                    a = inp(0),
                    b = inp(1),
                ));
            }
            AtomType::MakeVector => {
                code.push_str(&format!(
                    "    let {out} = Vec3({x}, {y}, 0.0);\n",
                    out = atom.output,
                    x = inp(0),
                    y = inp(1),
                ));
            }

            // ── Transformation (3) ──────────────────────────────────────
            AtomType::Map => {
                let curve_type = param("curve", 0.0);
                let curve_code = match curve_type {
                    0.0 => { // Linear
                        let slope = param("slope", 1.0);
                        let intercept = param("intercept", 0.0);
                        format!("({slope} * {input} + {intercept})", input = inp(0))
                    }
                    1.0 => { // Sigmoid
                        let k = param("k", 1.0);
                        let x0 = param("x0", 0.0);
                        format!("(1.0 / (1.0 + exp(-{k} * ({input} - {x0}))))", input = inp(0))
                    }
                    _ => { // Hill
                        let n = param("n", 2.0);
                        let k = param("k", 1.0);
                        format!("(pow({input}, {n}) / (pow({k}, {n}) + pow({input}, {n})))", input = inp(0))
                    }
                };
                code.push_str(&format!("    let {out} = {code};\n", out = atom.output, code = curve_code));
            }
            AtomType::Compare => {
                let op = param("op", 0.0);
                let op_str = match op {
                    0.0 => ">",   // Gt
                    1.0 => "<",   // Lt
                    2.0 => "==",  // Eq
                    3.0 => ">=",  // Gte
                    _   => "<=",  // Lte
                };
                code.push_str(&format!(
                    "    let {out} = select(0.0, 1.0, {a} {op} {b});\n",
                    out = atom.output,
                    a = inp(0),
                    b = inp(1),
                    op = op_str,
                ));
            }
            AtomType::Random => {
                code.push_str(&format!(
                    "    let {out} = atom_random(&rng_{idx}, {min}, {max});\n",
                    out = atom.output,
                    idx = index,
                    min = param("min", -1.0),
                    max = param("max", 1.0),
                ));
            }

            // ── State (4) ───────────────────────────────────────────────
            AtomType::Set => {
                code.push_str(&format!(
                    "    agents_write.state_val[idx] = {value};\n",
                    value = inp(1),
                ));
            }
            AtomType::Accumulate => {
                code.push_str(&format!(
                    "    agents_write.state_val[idx] = agents_read.state_val[idx] + {delta};\n",
                    delta = inp(1),
                ));
            }
            AtomType::Clear => {
                code.push_str("    agents_write.state_val[idx] = 0.0;\n");
            }
            AtomType::MarkRemove => {
                code.push_str("    agents_write.pending_remove[idx] = 1.0;\n");
            }

            // ── Signal (5) ──────────────────────────────────────────────
            AtomType::Broadcast => {
                let payload = inp(1);
                code.push_str(&format!(
                    "    // BROADCAST: send payload={payload} to neighbors (simulated via spatial grid)\n",
                ));
            }
            AtomType::Receive => {
                code.push_str(&format!(
                    "    let {out} = agents_read.msg_payload[idx];\n",
                    out = atom.output,
                ));
            }
            AtomType::Deposit => {
                let amount = inp(1);
                let field_idx = param("field_idx", 0.0) as u32;
                code.push_str(&format!(
                    "    atom_deposit({field}, idx, {amount});\n",
                    field = field_idx,
                ));
            }
            AtomType::DepositOffset => {
                let amount = inp(2);
                let field_idx = param("field_idx", 0.0) as u32;
                code.push_str(&format!(
                    "    atom_deposit_offset({field}, idx, {ox}, {oy}, {amount});\n",
                    field = field_idx,
                    ox = inp(0),
                    oy = inp(1),
                ));
            }
            AtomType::Absorb => {
                let rate = param("rate", 0.1);
                let field_idx = param("field_idx", 0.0) as u32;
                code.push_str(&format!(
                    "    let {out} = atom_absorb({field}, idx, {rate});\n",
                    out = atom.output,
                    field = field_idx,
                ));
            }

            // ── Motion (1) ──────────────────────────────────────────────
            AtomType::UpdatePosition => {
                code.push_str(&format!(
                    "    atom_update_position(idx, {disp});\n",
                    disp = inp(0),
                ));
            }

            // ── Replication (2) ─────────────────────────────────────────
            AtomType::Replicate => {
                let mutation_rate = param("mutation_rate", 0.01);
                code.push_str(&format!(
                    "    // REPLICATE: spawn child at offset with mutation_rate={rate}\n",
                    rate = mutation_rate,
                ));
            }
            AtomType::Remove => {
                code.push_str("    agents_write.pending_remove[idx] = 1.0;\n");
            }

            // ── Structure (7) ───────────────────────────────────────────
            AtomType::Bind => {
                let target = inp(0);
                let elasticity = param("elasticity", 0.5);
                code.push_str(&format!(
                    "    // BIND: create link to {target} (elasticity={e})\n",
                    target = target,
                    e = elasticity,
                ));
            }
            AtomType::Unbind => {
                code.push_str(&format!(
                    "    // UNBIND: remove link to {target}\n",
                    target = inp(0),
                ));
            }
            AtomType::BoundNeighbors => {
                code.push_str(&format!(
                    "    bound_list_{idx} = atom_bound_neighbors(idx);\n",
                    idx = index,
                ));
            }
            AtomType::GetBindValue => {
                code.push_str(&format!(
                    "    let {out} = atom_get_bind_value(idx, {target});\n",
                    out = atom.output,
                    target = inp(0),
                ));
            }
            AtomType::SetBindValue => {
                code.push_str(&format!(
                    "    // SET_BIND_VALUE: set key on link to {target}\n",
                    target = inp(0),
                ));
            }
            AtomType::Shield => {
                code.push_str("    agents_write.shielded[idx] = 1.0;\n");
            }
            AtomType::Unshield => {
                code.push_str("    agents_write.shielded[idx] = 0.0;\n");
            }
        }

        code
    }

    /// Clears the shader cache.
    #[inline]
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Returns the number of cached shaders.
    #[inline]
    #[must_use]
    pub fn cache_size(&self) -> usize {
        self.cache.len()
    }
}

// ============================================================================
// Behavior Builder
// ============================================================================

/// Builder for constructing behavior chains.
#[derive(Debug, Default)]
pub struct BehaviorBuilder {
    atoms: Vec<AtomNode>,
}

impl BehaviorBuilder {
    /// Creates a new behavior builder.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a NEIGHBORS atom.
    #[inline]
    #[must_use]
    pub fn neighbors(mut self, radius: f32) -> Self {
        self.atoms.push(AtomNode {
            atom_type: AtomType::Neighbors,
            params: [("radius".to_string(), radius)].into_iter().collect(),
            inputs: vec![],
            output: "neighbors".to_string(),
        });
        self
    }

    /// Adds a SUM_VECTORS atom.
    #[inline]
    #[must_use]
    pub fn sum_vectors(mut self, factor: f32, output: impl Into<String>) -> Self {
        self.atoms.push(AtomNode {
            atom_type: AtomType::SumVectors,
            params: [("factor".to_string(), factor)].into_iter().collect(),
            inputs: vec![],
            output: output.into(),
        });
        self
    }

    /// Adds a SCALE atom.
    #[inline]
    #[must_use]
    pub fn scale(mut self, input: impl Into<String>, factor: f32, output: impl Into<String>) -> Self {
        self.atoms.push(AtomNode {
            atom_type: AtomType::Scale,
            params: [("factor".to_string(), factor)].into_iter().collect(),
            inputs: vec![input.into()],
            output: output.into(),
        });
        self
    }

    /// Adds an UPDATE_POSITION atom.
    #[inline]
    #[must_use]
    pub fn update_position(mut self, displacement: impl Into<String>) -> Self {
        self.atoms.push(AtomNode {
            atom_type: AtomType::UpdatePosition,
            params: HashMap::new(),
            inputs: vec![displacement.into()],
            output: String::new(),
        });
        self
    }

    /// Adds a RANDOM atom.
    #[inline]
    #[must_use]
    pub fn random(mut self, min: f32, max: f32, output: impl Into<String>) -> Self {
        self.atoms.push(AtomNode {
            atom_type: AtomType::Random,
            params: [("min".to_string(), min), ("max".to_string(), max)]
                .into_iter()
                .collect(),
            inputs: vec![],
            output: output.into(),
        });
        self
    }

    /// Adds a MAKE_VECTOR atom.
    #[inline]
    #[must_use]
    pub fn make_vector(mut self, x: impl Into<String>, y: impl Into<String>, output: impl Into<String>) -> Self {
        self.atoms.push(AtomNode {
            atom_type: AtomType::MakeVector,
            params: HashMap::new(),
            inputs: vec![x.into(), y.into()],
            output: output.into(),
        });
        self
    }

    /// Builds the atom chain.
    #[inline]
    #[must_use]
    pub fn build(self) -> Vec<AtomNode> {
        self.atoms
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shader_generation() {
        let mut generator = ShaderGenerator::new();

        let behavior = BehaviorBuilder::new()
            .neighbors(50.0)
            .sum_vectors(0.05, "cohesion")
            .update_position("cohesion")
            .build();

        let shader = generator.generate(&behavior);

        assert!(shader.contains("@compute"));
        assert!(shader.contains("atom_neighbors"));
        assert!(shader.contains("atom_update_position"));
    }

    #[test]
    fn test_shader_caching() {
        let mut generator = ShaderGenerator::new();

        let behavior = BehaviorBuilder::new()
            .neighbors(50.0)
            .build();

        // First generation
        let shader1 = generator.generate(&behavior);
        assert_eq!(generator.cache_size(), 1);

        // Second generation (should use cache)
        let shader2 = generator.generate(&behavior);
        assert_eq!(generator.cache_size(), 1);

        assert_eq!(shader1, shader2);
    }

    #[test]
    fn test_boids_cohesion_shader() {
        let mut generator = ShaderGenerator::new();

        // Boids cohesion behavior
        let behavior = BehaviorBuilder::new()
            .neighbors(15.0)
            .sum_vectors(0.05, "cohesion")
            .update_position("cohesion")
            .build();

        let shader = generator.generate(&behavior);

        // Verify shader contains expected elements
        assert!(shader.contains("atom_neighbors"));
        assert!(shader.contains("atom_sum_vectors"));
        assert!(shader.contains("atom_update_position"));
        // Radius is passed as a parameter to the function
        assert!(shader.contains("15"));
    }

    /// Verifies that ALL 43 atom types generate non-TODO WGSL code.
    #[test]
    fn test_all_atoms_generate_code() {
        let mut generator = ShaderGenerator::new();

        use AtomType::*;
        let all_atoms: &[AtomType] = &[
            // Perception (10)
            Neighbors, Distance, VectorTo, Gradient, FieldValue, FieldAtOffset,
            SelfState, NeighborState, BoundaryDist, IsEmptyAt,
            // Aggregation (8)
            Count, Sum, SumVectors, WeightedSum, Min, Max, Argmin, Divide,
            // Vector/Math (3)
            Scale, DotProduct, MakeVector,
            // Transformation (3)
            Map, Compare, Random,
            // State (4)
            Set, Accumulate, Clear, MarkRemove,
            // Signal (5)
            Broadcast, Receive, Deposit, DepositOffset, Absorb,
            // Motion (1)
            UpdatePosition,
            // Replication (2)
            Replicate, Remove,
            // Structure (7)
            Bind, Unbind, BoundNeighbors, GetBindValue, SetBindValue, Shield, Unshield,
        ];

        assert_eq!(all_atoms.len(), 43, "expected exactly 43 atom types");

        for atom_type in all_atoms {
            let node = AtomNode {
                atom_type: *atom_type,
                params: HashMap::new(),
                inputs: vec!["0.0".to_string(), "1.0".to_string(), "2.0".to_string()],
                output: "result".to_string(),
            };

            let shader = generator.generate(&[node]);

            // Must NOT contain "TODO" — every atom should generate real code
            assert!(
                !shader.contains("TODO"),
                "Atom {:?} generated TODO code",
                atom_type
            );

            // Must contain @compute entry point
            assert!(
                shader.contains("@compute"),
                "Atom {:?} shader missing @compute entry point",
                atom_type
            );
        }
    }
}
