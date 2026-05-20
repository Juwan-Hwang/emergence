//! Behavior atoms - 43 stateless, composable operations.
//!
//! Each atom is designed as a pure function or deterministic state machine
//! operation that can be composed to create complex emergent behaviors.
//!
//! # Categories
//!
//! | Category | Count | Purpose |
//! |----------|-------|---------|
//! | Perception | 10 | Sense environment and other agents |
//! | Aggregation | 8 | Combine multiple values |
//! | Vector/Math | 3 | Mathematical operations |
//! | Transformation | 3 | Map and compare values |
//! | State | 4 | Modify internal state |
//! | Signal | 5 | Inter-agent communication |
//! | Motion | 1 | Update position |
//! | Replication | 2 | Spawn and remove agents |
//! | Structure | 7 | Topological connections |

use crate::core::{Agent, AgentId, Field, FieldId, Link, LinkProperties, Message, SpaceBounds, Vector};
use crate::spatial::SpatialHashGrid;
use rand_xoshiro::Xoshiro256PlusPlus;
use rand_xoshiro::rand_core::{SeedableRng, RngCore};
use slotmap::SlotMap;
use std::collections::HashMap;

// ============================================================================
// Atom Context
// ============================================================================

/// Context provided to behavior atoms during execution.
pub struct AtomContext<'a> {
    /// The agent being processed (read-only)
    pub self_read: &'a Agent,
    /// The agent being modified (writable)
    pub self_write: &'a mut Agent,
    /// All agents (read-only snapshot)
    pub all_agents: &'a SlotMap<AgentId, Agent>,
    /// All fields (writable)
    pub fields: &'a mut HashMap<FieldId, Field>,
    /// Spatial hash for neighbor queries
    pub spatial: &'a SpatialHashGrid,
    /// Space bounds
    pub bounds: &'a SpaceBounds,
    /// Spawn queue for new agents
    pub spawn_queue: &'a mut Vec<Agent>,
}

// ============================================================================
// Perception Atoms (10)
// ============================================================================

/// 1. NEIGHBORS - Find agents within perception radius.
///
/// Uses spatial hash for O(N·k) complexity instead of O(N²) brute force,
/// where k is the average number of agents per cell neighborhood.
#[inline]
#[must_use]
pub fn neighbors(ctx: &AtomContext<'_>, radius: f32) -> Vec<AgentId> {
    ctx.spatial.query_neighbor_ids(
        ctx.all_agents,
        ctx.self_read.id,
        &ctx.self_read.position,
        radius,
    )
}

/// 2. DISTANCE - Compute distance to another agent.
#[inline]
#[must_use]
pub fn distance(self_pos: &Vector, target_pos: &Vector) -> f32 {
    self_pos.distance_to(target_pos)
}

/// 3. VECTOR_TO - Get unit vector pointing to target.
#[inline]
#[must_use]
pub fn vector_to(self_pos: &Vector, target_pos: &Vector) -> Vector {
    (*target_pos - *self_pos).normalize()
}

/// 4. GRADIENT - Compute field gradient at current position.
#[inline]
#[must_use]
pub fn gradient(field: &Field, pos: &Vector, step: f32) -> Vector {
    field.gradient(pos, step)
}

/// 5. FIELD_VALUE - Sample field at current position.
#[inline]
#[must_use]
pub fn field_value(field: &Field, pos: &Vector) -> f32 {
    field.sample(pos)
}

/// 6. FIELD_AT_OFFSET - Sample field at offset from current position.
#[inline]
#[must_use]
pub fn field_at_offset(field: &Field, pos: &Vector, offset: &Vector) -> f32 {
    field.sample(&(*pos + *offset))
}

/// 7. SELF_STATE - Get a state value from the agent.
#[inline]
#[must_use]
pub fn self_state(agent: &Agent, key: &str) -> f32 {
    agent.get_state(key)
}

/// 8. NEIGHBOR_STATE - Get a state value from another agent.
#[inline]
#[must_use]
pub fn neighbor_state(target: &Agent, key: &str) -> f32 {
    target.get_state(key)
}

/// 9. BOUNDARY_DIST - Get distance to nearest boundary.
#[inline]
#[must_use]
pub fn boundary_dist(bounds: &SpaceBounds, pos: &Vector) -> (f32, Vector) {
    bounds.boundary_distance(pos)
}

/// 10. IS_EMPTY_AT - Check if a position is empty within radius.
#[inline]
#[must_use]
pub fn is_empty_at(
    all_agents: &SlotMap<AgentId, Agent>,
    self_pos: &Vector,
    offset: &Vector,
    radius: f32,
) -> bool {
    let target_pos = *self_pos + *offset;
    let radius_sq = radius * radius;

    for agent in all_agents.values() {
        if agent.position.distance_squared(&target_pos) < radius_sq {
            return false;
        }
    }
    true
}

// ============================================================================
// Aggregation Atoms (8)
// ============================================================================

/// 11. COUNT - Count items in a list.
#[inline]
#[must_use]
pub fn count<T>(items: &[T]) -> usize {
    items.len()
}

/// 12. SUM - Sum scalar values.
#[inline]
#[must_use]
pub fn sum(scalars: &[f32]) -> f32 {
    scalars.iter().sum()
}

/// 13. SUM_VECTORS - Sum vectors.
#[inline]
#[must_use]
pub fn sum_vectors(vectors: &[Vector]) -> Vector {
    vectors.iter().fold(Vector::ZERO, |acc, v| acc + *v)
}

/// 14. WEIGHTED_SUM - Compute weighted sum of values.
#[inline]
#[must_use]
pub fn weighted_sum(values: &[f32], weights: &[f32]) -> f32 {
    values
        .iter()
        .zip(weights.iter())
        .map(|(v, w)| v * w)
        .sum()
}

/// 15. MIN - Find minimum scalar.
#[inline]
#[must_use]
pub fn min(scalars: &[f32]) -> f32 {
    scalars.iter().copied().fold(f32::MAX, f32::min)
}

/// 16. MAX - Find maximum scalar.
#[inline]
#[must_use]
pub fn max(scalars: &[f32]) -> f32 {
    scalars.iter().copied().fold(f32::MIN, f32::max)
}

/// 17. ARGMIN - Find object with minimum key value.
#[inline]
#[must_use]
pub fn argmin<T, F>(objects: &[T], key_fn: F) -> Option<(usize, f32)>
where
    F: Fn(&T) -> f32,
{
    objects
        .iter()
        .enumerate()
        .map(|(i, obj)| (i, key_fn(obj)))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
}

/// 18. DIVIDE - Divide value by divisor (safe division).
#[inline]
#[must_use]
pub fn divide(value: f32, divisor: f32) -> f32 {
    if divisor.abs() > f32::EPSILON {
        value / divisor
    } else {
        value
    }
}

// ============================================================================
// Vector/Math Atoms (3)
// ============================================================================

/// 19. SCALE - Scale a value by a factor.
#[inline]
#[must_use]
pub fn scale(value: Vector, factor: f32) -> Vector {
    value * factor
}

/// 20. DOT_PRODUCT - Compute dot product of two vectors.
#[inline]
#[must_use]
pub fn dot_product(v1: &Vector, v2: &Vector) -> f32 {
    v1.dot(v2)
}

/// 21. MAKE_VECTOR - Create a vector from components.
#[inline]
#[must_use]
pub const fn make_vector(x: f32, y: f32, z: f32) -> Vector {
    Vector::new3(x, y, z)
}

// ============================================================================
// Transformation Atoms (3)
// ============================================================================

/// Curve type for mapping functions.
#[derive(Debug, Clone, Copy)]
pub enum CurveType {
    /// Linear mapping: y = slope * x + intercept
    Linear {
        /// Slope of the line
        slope: f32,
        /// Y-intercept
        intercept: f32,
    },
    /// Sigmoid mapping: y = 1 / (1 + exp(-k * (x - x0)))
    Sigmoid {
        /// Steepness of the curve
        k: f32,
        /// Center point of the curve
        x0: f32,
    },
    /// Hill function: y = x^n / (k^n + x^n)
    Hill {
        /// Hill coefficient (cooperativity)
        n: f32,
        /// Half-maximal activation constant
        k: f32,
    },
}

/// 22. MAP - Apply a mapping function to a value.
#[inline]
#[must_use]
pub fn map(x: f32, curve: CurveType) -> f32 {
    match curve {
        CurveType::Linear { slope, intercept } => slope * x + intercept,
        CurveType::Sigmoid { k, x0 } => 1.0 / (1.0 + (-k * (x - x0)).exp()),
        CurveType::Hill { n, k } => {
            let x_n = x.powf(n);
            let k_n = k.powf(n);
            x_n / (k_n + x_n)
        }
    }
}

/// Comparison operator.
#[derive(Debug, Clone, Copy)]
pub enum CompareOp {
    /// Greater than
    Gt,
    /// Less than
    Lt,
    /// Equal (within epsilon)
    Eq,
    /// Greater than or equal
    Gte,
    /// Less than or equal
    Lte,
}

/// 23. COMPARE - Compare two values.
///
/// Returns 1.0 if true, 0.0 if false (for algebraic computation).
#[inline]
#[must_use]
pub fn compare(v1: f32, v2: f32, op: CompareOp) -> f32 {
    let result = match op {
        CompareOp::Gt => v1 > v2,
        CompareOp::Lt => v1 < v2,
        CompareOp::Eq => (v1 - v2).abs() < f32::EPSILON,
        CompareOp::Gte => v1 >= v2,
        CompareOp::Lte => v1 <= v2,
    };
    if result { 1.0 } else { 0.0 }
}

/// 24. RANDOM - Generate a random number in range.
///
/// Uses the agent's RNG state for reproducibility.
#[inline]
pub fn random(agent: &mut Agent, min_val: f32, max_val: f32) -> f32 {
    // Use xoshiro for high-quality, reproducible random numbers
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(agent.rng_state);
    // Generate u32 and convert to f32 in range
    let u = rng.next_u32();
    let normalized = u as f64 / u32::MAX as f64;
    let result = min_val + (normalized as f32) * (max_val - min_val);
    // Update state for next call
    agent.rng_state = rng.next_u64();
    result
}

// ============================================================================
// State Atoms (4)
// ============================================================================

/// 25. SET - Set a state value.
#[inline]
pub fn set(agent: &mut Agent, key: impl Into<String>, value: f32) {
    agent.set_state(key, value);
}

/// 26. ACCUMULATE - Add to a state value.
#[inline]
pub fn accumulate(agent: &mut Agent, key: &str, delta: f32) {
    agent.accumulate_state(key, delta);
}

/// 27. CLEAR - Clear a state value.
#[inline]
pub fn clear(agent: &mut Agent, key: &str) {
    agent.clear_state(key);
}

/// 28. MARK_REMOVE - Mark agent for removal.
#[inline]
pub fn mark_remove(agent: &mut Agent) {
    agent.pending_remove = true;
}

// ============================================================================
// Signal Atoms (5)
// ============================================================================

/// 29. BROADCAST - Send message to neighbors.
#[inline]
pub fn broadcast(
    all_agents: &mut SlotMap<AgentId, Agent>,
    neighbors: &[AgentId],
    sender_id: AgentId,
    msg_type: impl Into<String>,
    payload: f32,
) {
    let msg_type = msg_type.into();
    for &id in neighbors {
        if let Some(agent) = all_agents.get_mut(id) {
            if !agent.shielded {
                agent.inbox.push(Message {
                    msg_type: msg_type.clone(),
                    payload,
                    sender: Some(sender_id),
                });
            }
        }
    }
}

/// 30. RECEIVE - Receive messages of a specific type.
#[inline]
#[must_use]
pub fn receive(agent: &mut Agent, msg_type: &str) -> Vec<f32> {
    let matched: Vec<f32> = agent
        .inbox
        .iter()
        .filter(|m| m.msg_type == msg_type)
        .map(|m| m.payload)
        .collect();

    // Remove received messages
    agent.inbox.retain(|m| m.msg_type != msg_type);

    matched
}

/// 31. DEPOSIT - Deposit amount into field at current position.
#[inline]
pub fn deposit(field: &mut Field, pos: &Vector, amount: f32) {
    field.add_at(pos, amount);
}

/// 32. DEPOSIT_OFFSET - Deposit at offset from current position.
#[inline]
pub fn deposit_offset(field: &mut Field, pos: &Vector, offset: &Vector, amount: f32) {
    field.add_at(&(*pos + *offset), amount);
}

/// 33. ABSORB - Absorb from field at current position.
#[inline]
#[must_use]
pub fn absorb(field: &mut Field, pos: &Vector, rate: f32) -> f32 {
    let val = field.sample(pos);
    let absorbed = val * rate;
    field.add_at(pos, -absorbed);
    absorbed
}

// ============================================================================
// Motion Atoms (1)
// ============================================================================

/// 34. UPDATE_POSITION - Move agent by displacement.
#[inline]
pub fn update_position(agent: &mut Agent, displacement: &Vector, bounds: &SpaceBounds, wrap: bool) {
    agent.position += *displacement;

    if wrap {
        agent.position = bounds.wrap(&agent.position);
    } else {
        agent.position = bounds.clamp(&agent.position);
    }
}

// ============================================================================
// Replication Atoms (2)
// ============================================================================

/// 35. REPLICATE - Create a copy of the agent with optional mutation.
#[inline]
pub fn replicate(
    agent: &Agent,
    spawn_queue: &mut Vec<Agent>,
    offset: &Vector,
    mutation_rate: f32,
) {
    let mut child = Agent::new(AgentId::default());
    child.position = agent.position + *offset;
    child.velocity = agent.velocity;

    // Copy state with potential mutation
    for (key, &value) in &agent.state {
        let mutated = if mutation_rate > 0.0 {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(agent.rng_state);
            let r1 = rng.next_u32() as f64 / u32::MAX as f64;
            let r2 = rng.next_u32() as f64 / u32::MAX as f64;
            if (r1 as f32) < mutation_rate {
                value + (r2 as f32 - 0.5) * 0.2
            } else {
                value
            }
        } else {
            value
        };
        child.state.insert(key.clone(), mutated);
    }

    spawn_queue.push(child);
}

/// 36. REMOVE - Mark agent for removal (alias for MARK_REMOVE).
#[inline]
pub fn remove(agent: &mut Agent) {
    mark_remove(agent);
}

// ============================================================================
// Structure Atoms (7)
// ============================================================================

/// 37. BIND - Create a link between two agents.
#[inline]
pub fn bind(agent: &mut Agent, target_id: AgentId, properties: LinkProperties) {
    let link = Link::with_properties(agent.id, target_id, properties);
    agent.links.push(link);
}

/// 38. UNBIND - Remove link to another agent.
#[inline]
pub fn unbind(agent: &mut Agent, target_id: AgentId) {
    agent.links.retain(|l| l.target_id != target_id);
}

/// 39. BOUND_NEIGHBORS - Get agents connected via links.
#[inline]
#[must_use]
pub fn bound_neighbors(agent: &Agent, all_agents: &SlotMap<AgentId, Agent>) -> Vec<AgentId> {
    agent
        .links
        .iter()
        .map(|l| {
            if l.source_id == agent.id {
                l.target_id
            } else {
                l.source_id
            }
        })
        .filter(|id| all_agents.contains_key(*id))
        .collect()
}

/// 40. GET_BIND_VALUE - Get a property from a link.
#[inline]
#[must_use]
pub fn get_bind_value(agent: &Agent, target_id: AgentId, key: &str) -> f32 {
    agent
        .links
        .iter()
        .find(|l| l.target_id == target_id || l.source_id == target_id)
        .map(|l| l.properties.custom.get(key).copied().unwrap_or(0.0))
        .unwrap_or(0.0)
}

/// 41. SET_BIND_VALUE - Set a property on a link.
#[inline]
pub fn set_bind_value(agent: &mut Agent, target_id: AgentId, key: impl Into<String>, value: f32) {
    let key = key.into();
    if let Some(link) = agent
        .links
        .iter_mut()
        .find(|l| l.target_id == target_id || l.source_id == target_id)
    {
        link.properties.custom.insert(key, value);
    }
}

/// 42. SHIELD - Protect agent from receiving messages.
#[inline]
pub fn shield(agent: &mut Agent) {
    agent.shielded = true;
}

/// 43. UNSHIELD - Remove protection from agent.
#[inline]
pub fn unshield(agent: &mut Agent) {
    agent.shielded = false;
}

// ============================================================================
// Composite Behaviors (Convenience Functions)
// ============================================================================

/// Boids cohesion behavior - steer towards center of neighbors.
#[inline]
#[must_use]
pub fn boids_cohesion(
    self_pos: &Vector,
    neighbor_positions: &[Vector],
    strength: f32,
) -> Vector {
    if neighbor_positions.is_empty() {
        return Vector::ZERO;
    }

    let center = sum_vectors(neighbor_positions) / neighbor_positions.len() as f32;
    let to_center = center - *self_pos;
    to_center.normalize() * strength
}

/// Boids separation behavior - steer away from nearby neighbors.
#[inline]
#[must_use]
pub fn boids_separation(
    self_pos: &Vector,
    neighbor_positions: &[Vector],
    radius: f32,
    strength: f32,
) -> Vector {
    let mut steer = Vector::ZERO;
    let radius_sq = radius * radius;

    for pos in neighbor_positions {
        let diff = *self_pos - *pos;
        let dist_sq = diff.magnitude_squared();
        if dist_sq > 0.0 && dist_sq < radius_sq {
            // Weight by inverse distance
            steer += diff.normalize() * (radius_sq / dist_sq);
        }
    }

    steer.normalize() * strength
}

/// Boids alignment behavior - match velocity of neighbors.
#[inline]
#[must_use]
pub fn boids_alignment(
    self_vel: &Vector,
    neighbor_velocities: &[Vector],
    strength: f32,
) -> Vector {
    if neighbor_velocities.is_empty() {
        return Vector::ZERO;
    }

    let avg_vel = sum_vectors(neighbor_velocities) / neighbor_velocities.len() as f32;
    (avg_vel - *self_vel).normalize() * strength
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_operations() {
        let v1 = Vector::new2(1.0, 0.0);
        let v2 = Vector::new2(0.0, 1.0);

        assert!((dot_product(&v1, &v2) - 0.0).abs() < f32::EPSILON);
        assert!((dot_product(&v1, &v1) - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_aggregation() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];

        assert_eq!(count(&values), 5);
        assert!((sum(&values) - 15.0).abs() < f32::EPSILON);
        assert!((min(&values) - 1.0).abs() < f32::EPSILON);
        assert!((max(&values) - 5.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_map_functions() {
        // Linear
        let linear = CurveType::Linear { slope: 2.0, intercept: 1.0 };
        assert!((map(3.0, linear) - 7.0).abs() < f32::EPSILON);

        // Sigmoid
        let sigmoid = CurveType::Sigmoid { k: 1.0, x0: 0.0 };
        assert!((map(0.0, sigmoid) - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compare() {
        assert!((compare(5.0, 3.0, CompareOp::Gt) - 1.0).abs() < f32::EPSILON);
        assert!((compare(3.0, 5.0, CompareOp::Gt) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_boids_cohesion() {
        let self_pos = Vector::new2(0.0, 0.0);
        let neighbors = vec![
            Vector::new2(10.0, 0.0),
            Vector::new2(0.0, 10.0),
        ];

        let cohesion = boids_cohesion(&self_pos, &neighbors, 1.0);
        // Should point towards center (5, 5)
        assert!(cohesion.x > 0.0 && cohesion.y > 0.0);
    }
}
