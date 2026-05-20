//! Built-in behavior rules: Boids, Slime Mold, and utility rules.
//!
//! Each rule implements the [`BehaviorRule`](crate::engine::BehaviorRule) trait
//! with both sequential (`execute`) and parallel (`execute_to_buffer`) paths.

use crate::atoms::*;
use crate::core::{AgentId, FieldId, Vector};
use crate::engine::{AgentCommand, BehaviorRule, ReadContext, WriteContext};
use crate::spatial::SpatialHashGrid;
use rand_xoshiro::Xoshiro256PlusPlus;
use rand_xoshiro::rand_core::{SeedableRng, RngCore};
use slotmap::SlotMap;

// ============================================================================
// Boids Rules
// ============================================================================

/// Boids cohesion rule: steer towards the center of nearby neighbors.
pub struct BoidsCohesionRule {
    /// Perception radius
    pub radius: f32,
    /// Steering strength
    pub strength: f32,
}

impl BoidsCohesionRule {
    /// Creates a new cohesion rule.
    #[must_use]
    pub const fn new(radius: f32, strength: f32) -> Self {
        Self { radius, strength }
    }
}

impl BehaviorRule for BoidsCohesionRule {
    fn name(&self) -> &str {
        "boids_cohesion"
    }

    fn execute(&self, read: &ReadContext<'_>, write: &mut WriteContext<'_>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule");
        let neighbor_ids = find_neighbors(read.spatial, read.agent, read.agents, self.radius);
        if neighbor_ids.is_empty() {
            return;
        }

        let positions: Vec<Vector> = neighbor_ids
            .iter()
            .filter_map(|&id| read.agents.get(id))
            .map(|a| a.position)
            .collect();

        if positions.is_empty() {
            return;
        }

        let steer = boids_cohesion(&read.agent.position, &positions, self.strength);
        write.agent.velocity += steer;
    }

    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule (buffer)");
        let neighbor_ids = find_neighbors(read.spatial, read.agent, read.agents, self.radius);
        if neighbor_ids.is_empty() {
            return;
        }

        let positions: Vec<Vector> = neighbor_ids
            .iter()
            .filter_map(|&id| read.agents.get(id))
            .map(|a| a.position)
            .collect();

        let steer = boids_cohesion(&read.agent.position, &positions, self.strength);
        buffer.push(AgentCommand::Accelerate(steer));
    }
}

/// Boids separation rule: steer away from too-close neighbors.
pub struct BoidsSeparationRule {
    /// Minimum comfortable distance
    pub radius: f32,
    /// Steering strength
    pub strength: f32,
}

impl BoidsSeparationRule {
    /// Creates a new separation rule.
    #[must_use]
    pub const fn new(radius: f32, strength: f32) -> Self {
        Self { radius, strength }
    }
}

impl BehaviorRule for BoidsSeparationRule {
    fn name(&self) -> &str {
        "boids_separation"
    }

    fn execute(&self, read: &ReadContext<'_>, write: &mut WriteContext<'_>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule");
        let neighbor_ids = find_neighbors(read.spatial, read.agent, read.agents, self.radius);
        if neighbor_ids.is_empty() {
            return;
        }

        let positions: Vec<Vector> = neighbor_ids
            .iter()
            .filter_map(|&id| read.agents.get(id))
            .map(|a| a.position)
            .collect();

        let steer = boids_separation(&read.agent.position, &positions, self.radius, self.strength);
        write.agent.velocity += steer;
    }

    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule (buffer)");
        let neighbor_ids = find_neighbors(read.spatial, read.agent, read.agents, self.radius);
        if neighbor_ids.is_empty() {
            return;
        }

        let positions: Vec<Vector> = neighbor_ids
            .iter()
            .filter_map(|&id| read.agents.get(id))
            .map(|a| a.position)
            .collect();

        let steer = boids_separation(&read.agent.position, &positions, self.radius, self.strength);
        buffer.push(AgentCommand::Accelerate(steer));
    }
}

/// Boids alignment rule: match velocity of nearby neighbors.
pub struct BoidsAlignmentRule {
    /// Perception radius
    pub radius: f32,
    /// Steering strength
    pub strength: f32,
}

impl BoidsAlignmentRule {
    /// Creates a new alignment rule.
    #[must_use]
    pub const fn new(radius: f32, strength: f32) -> Self {
        Self { radius, strength }
    }
}

impl BehaviorRule for BoidsAlignmentRule {
    fn name(&self) -> &str {
        "boids_alignment"
    }

    fn execute(&self, read: &ReadContext<'_>, write: &mut WriteContext<'_>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule");
        let neighbor_ids = find_neighbors(read.spatial, read.agent, read.agents, self.radius);
        if neighbor_ids.is_empty() {
            return;
        }

        let velocities: Vec<Vector> = neighbor_ids
            .iter()
            .filter_map(|&id| read.agents.get(id))
            .map(|a| a.velocity)
            .collect();

        let steer = boids_alignment(&read.agent.velocity, &velocities, self.strength);
        write.agent.velocity += steer;
    }

    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule (buffer)");
        let neighbor_ids = find_neighbors(read.spatial, read.agent, read.agents, self.radius);
        if neighbor_ids.is_empty() {
            return;
        }

        let velocities: Vec<Vector> = neighbor_ids
            .iter()
            .filter_map(|&id| read.agents.get(id))
            .map(|a| a.velocity)
            .collect();

        let steer = boids_alignment(&read.agent.velocity, &velocities, self.strength);
        buffer.push(AgentCommand::Accelerate(steer));
    }
}

/// Speed limiter rule: clamp velocity magnitude.
pub struct SpeedLimitRule {
    /// Maximum speed
    pub max_speed: f32,
}

impl SpeedLimitRule {
    /// Creates a new speed limit rule.
    #[must_use]
    pub const fn new(max_speed: f32) -> Self {
        Self { max_speed }
    }
}

impl BehaviorRule for SpeedLimitRule {
    fn name(&self) -> &str {
        "speed_limit"
    }

    fn execute(&self, _read: &ReadContext<'_>, write: &mut WriteContext<'_>) {
        tracing::trace!(rule = self.name(), agent = ?_read.agent.id, "executing rule");
        write.agent.velocity = write.agent.velocity.clamp_magnitude(self.max_speed);
    }

    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule (buffer)");
        let vel = read.agent.velocity.clamp_magnitude(self.max_speed);
        buffer.push(AgentCommand::SetVelocity(vel));
    }
}

// ============================================================================
// Slime Mold Rules
// ============================================================================

/// Slime mold sensor rule: sense chemical trail and steer towards it.
pub struct SlimeSensorRule {
    /// Trail field ID
    pub field_id: FieldId,
    /// Sensor angle (radians, each side)
    pub sensor_angle: f32,
    /// Sensor distance
    pub sensor_dist: f32,
    /// Turn speed
    pub turn_speed: f32,
    /// Movement speed
    pub move_speed: f32,
}

impl SlimeSensorRule {
    /// Creates a new slime sensor rule.
    #[must_use]
    pub const fn new(field_id: FieldId, sensor_angle: f32, sensor_dist: f32, turn_speed: f32, move_speed: f32) -> Self {
        Self { field_id, sensor_angle, sensor_dist, turn_speed, move_speed }
    }
}

impl BehaviorRule for SlimeSensorRule {
    fn name(&self) -> &str {
        "slime_sensor"
    }

    fn execute(&self, read: &ReadContext<'_>, write: &mut WriteContext<'_>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule");
        let field = match read.fields.get(&self.field_id) {
            Some(f) => f,
            None => return,
        };

        let heading = if read.agent.velocity.magnitude() > f32::EPSILON {
            read.agent.velocity.normalize()
        } else {
            Vector::new2(1.0, 0.0)
        };

        // Sample three sensors: left, center, right
        let angle = read.agent.get_state("angle");
        let cos_a = angle.cos();
        let sin_a = angle.sin();

        let fwd = Vector::new2(heading.x * cos_a - heading.y * sin_a,
                                heading.x * sin_a + heading.y * cos_a);

        let left_angle = self.sensor_angle;
        let right_angle = -self.sensor_angle;
        let cos_l = left_angle.cos();
        let sin_l = left_angle.sin();
        let cos_r = right_angle.cos();
        let sin_r = right_angle.sin();

        let left_dir = Vector::new2(fwd.x * cos_l - fwd.y * sin_l, fwd.x * sin_l + fwd.y * cos_l);
        let right_dir = Vector::new2(fwd.x * cos_r - fwd.y * sin_r, fwd.x * sin_r + fwd.y * cos_r);

        let center_pos = read.agent.position + fwd * self.sensor_dist;
        let left_pos = read.agent.position + left_dir * self.sensor_dist;
        let right_pos = read.agent.position + right_dir * self.sensor_dist;

        let center_val = field.sample(&center_pos);
        let left_val = field.sample(&left_pos);
        let right_val = field.sample(&right_pos);

        // Turn towards stronger signal
        let mut new_angle = angle;
        if center_val >= left_val && center_val >= right_val {
            // Keep going straight (maybe small random perturbation)
        } else if left_val > right_val {
            new_angle += self.turn_speed;
        } else if right_val > left_val {
            new_angle -= self.turn_speed;
        }

        write.agent.set_state("angle", new_angle);

        // Move forward
        let new_cos = new_angle.cos();
        let new_sin = new_angle.sin();
        let move_dir = Vector::new2(heading.x * new_cos - heading.y * new_sin,
                                     heading.x * new_sin + heading.y * new_cos);
        write.agent.velocity = move_dir * self.move_speed;
    }

    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule (buffer)");
        let field = match read.fields.get(&self.field_id) {
            Some(f) => f,
            None => return,
        };

        let heading = if read.agent.velocity.magnitude() > f32::EPSILON {
            read.agent.velocity.normalize()
        } else {
            Vector::new2(1.0, 0.0)
        };

        let angle = read.agent.get_state("angle");
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        let fwd = Vector::new2(heading.x * cos_a - heading.y * sin_a,
                                heading.x * sin_a + heading.y * cos_a);

        let left_angle = self.sensor_angle;
        let right_angle = -self.sensor_angle;
        let cos_l = left_angle.cos();
        let sin_l = left_angle.sin();
        let cos_r = right_angle.cos();
        let sin_r = right_angle.sin();

        let left_dir = Vector::new2(fwd.x * cos_l - fwd.y * sin_l, fwd.x * sin_l + fwd.y * cos_l);
        let right_dir = Vector::new2(fwd.x * cos_r - fwd.y * sin_r, fwd.x * sin_r + fwd.y * cos_r);

        let center_pos = read.agent.position + fwd * self.sensor_dist;
        let left_pos = read.agent.position + left_dir * self.sensor_dist;
        let right_pos = read.agent.position + right_dir * self.sensor_dist;

        let center_val = field.sample(&center_pos);
        let left_val = field.sample(&left_pos);
        let right_val = field.sample(&right_pos);

        let mut new_angle = angle;
        if center_val >= left_val && center_val >= right_val {
        } else if left_val > right_val {
            new_angle += self.turn_speed;
        } else if right_val > left_val {
            new_angle -= self.turn_speed;
        }

        buffer.push(AgentCommand::SetState("angle".to_string(), new_angle));

        let new_cos = new_angle.cos();
        let new_sin = new_angle.sin();
        let move_dir = Vector::new2(heading.x * new_cos - heading.y * new_sin,
                                     heading.x * new_sin + heading.y * new_cos);
        buffer.push(AgentCommand::SetVelocity(move_dir * self.move_speed));
    }
}

/// Slime mold deposit rule: deposit trail chemical at current position.
pub struct SlimeDepositRule {
    /// Trail field ID
    pub field_id: FieldId,
    /// Deposit amount per step
    pub amount: f32,
}

impl SlimeDepositRule {
    /// Creates a new slime deposit rule.
    #[must_use]
    pub const fn new(field_id: FieldId, amount: f32) -> Self {
        Self { field_id, amount }
    }
}

impl BehaviorRule for SlimeDepositRule {
    fn name(&self) -> &str {
        "slime_deposit"
    }

    fn execute(&self, read: &ReadContext<'_>, write: &mut WriteContext<'_>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule");
        if let Some(field) = write.fields.get_mut(&self.field_id) {
            field.add_at(&read.agent.position, self.amount);
        }
    }

    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule (buffer)");
        buffer.push(AgentCommand::Deposit {
            field_id: self.field_id,
            offset: Vector::ZERO,
            amount: self.amount,
        });
    }
}

// ============================================================================
// Schelling Segregation Model
// ============================================================================

/// Schelling segregation rule: agents move when too many neighbors are
/// of a different "type", producing macro-scale segregation from micro-scale
/// mild preferences.
///
/// Each agent has a `type` state (0.0 or 1.0). If the fraction of same-type
/// neighbors falls below `tolerance`, the agent relocates to a random position.
/// **Emergence**: Even with tolerance = 0.3 (70% OK with different neighbors),
/// the system converges to nearly complete segregation — a Nobel Prize–winning
/// result by Thomas Schelling (1971).
pub struct SchellingSegregationRule {
    /// Perception radius for counting neighbors
    pub radius: f32,
    /// Minimum fraction of same-type neighbors (below → relocate)
    pub tolerance: f32,
    /// World width (for random relocation)
    pub world_w: f32,
    /// World height (for random relocation)
    pub world_h: f32,
}

impl SchellingSegregationRule {
    /// Creates a new Schelling segregation rule.
    #[must_use]
    pub const fn new(radius: f32, tolerance: f32, world_w: f32, world_h: f32) -> Self {
        Self { radius, tolerance, world_w, world_h }
    }
}

impl BehaviorRule for SchellingSegregationRule {
    fn name(&self) -> &str {
        "schelling_segregation"
    }

    fn execute(&self, read: &ReadContext<'_>, write: &mut WriteContext<'_>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule");

        let my_type = read.agent.get_state("type");
        if my_type < 0.0 { return; }

        let neighbor_ids = find_neighbors(read.spatial, read.agent, read.agents, self.radius);
        if neighbor_ids.is_empty() { return; }

        let same = neighbor_ids.iter()
            .filter(|&&id| read.agents.get(id).map_or(false, |a| (a.get_state("type") - my_type).abs() < 0.5))
            .count();

        let ratio = same as f32 / neighbor_ids.len() as f32;

        if ratio < self.tolerance {
            // Unhappy → relocate to random position
            let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(read.agent.rng_state);
            let rx = (rng.next_u32() as f64 / u32::MAX as f64) as f32 * self.world_w;
            let ry = (rng.next_u32() as f64 / u32::MAX as f64) as f32 * self.world_h;
            write.agent.position = Vector::new2(rx, ry);
            write.agent.rng_state = rng.next_u64();
        }
    }

    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule (buffer)");

        let my_type = read.agent.get_state("type");
        if my_type < 0.0 { return; }

        let neighbor_ids = find_neighbors(read.spatial, read.agent, read.agents, self.radius);
        if neighbor_ids.is_empty() { return; }

        let same = neighbor_ids.iter()
            .filter(|&&id| read.agents.get(id).map_or(false, |a| (a.get_state("type") - my_type).abs() < 0.5))
            .count();

        let ratio = same as f32 / neighbor_ids.len() as f32;

        if ratio < self.tolerance {
            let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(read.agent.rng_state);
            let rx = (rng.next_u32() as f64 / u32::MAX as f64) as f32 * self.world_w;
            let ry = (rng.next_u32() as f64 / u32::MAX as f64) as f32 * self.world_h;
            buffer.push(AgentCommand::SetPosition(Vector::new2(rx, ry)));
            buffer.push(AgentCommand::SetState("happy".to_string(), 0.0));
        } else {
            buffer.push(AgentCommand::SetState("happy".to_string(), 1.0));
        }
    }
}

// ============================================================================
// Belousov-Zhabotinsky Reaction (Chemical Oscillation Waves)
// ============================================================================

/// BZ reaction rule: agents simulate an excitable medium producing spiral
/// and concentric-ring oscillation waves.
///
/// Each agent has state `u` (activator) and `v` (inhibitor) evolving by:
/// - `u' = u + dt * (a·u - u³ - v + D·∇²u + stimulus)`
/// - `v' = v + dt * (b·u - c·v)`
///
/// **Emergence**: From a homogeneous field, tiny perturbations spawn
/// mesmerizing spiral waves and target patterns — one of nature's
/// most visually stunning examples of order from disorder.
pub struct BZReactionRule {
    /// Field ID for activator (u) — must be pre-registered
    pub field_id: FieldId,
    /// Excitability parameter (typically 0.75–1.0)
    pub a: f32,
    /// Inhibitor recovery rate
    pub b: f32,
    /// Inhibitor decay rate
    pub c: f32,
    /// Diffusion coefficient for spatial coupling
    pub diffusion: f32,
    /// Time step
    pub dt: f32,
    /// Spontaneous excitation probability per step
    pub spontaneous_rate: f32,
}

impl BZReactionRule {
    /// Creates a new BZ reaction rule.
    #[must_use]
    pub const fn new(
        field_id: FieldId,
        a: f32,
        b: f32,
        c: f32,
        diffusion: f32,
        dt: f32,
        spontaneous_rate: f32,
    ) -> Self {
        Self { field_id, a, b, c, diffusion, dt, spontaneous_rate }
    }
}

impl BehaviorRule for BZReactionRule {
    fn name(&self) -> &str {
        "bz_reaction"
    }

    fn execute(&self, read: &ReadContext<'_>, write: &mut WriteContext<'_>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule");

        let field = match read.fields.get(&self.field_id) {
            Some(f) => f,
            None => return,
        };

        let u = read.agent.get_state("u");
        let v = read.agent.get_state("v");

        // Laplacian via field gradient
        let grad = field.gradient(&read.agent.position, 1.0);
        let laplacian = grad.x + grad.y; // simplified divergence

        // FitzHugh-Nagumo dynamics
        let mut du = self.a * u - u * u * u - v + self.diffusion * laplacian;
        let dv = self.b * u - self.c * v;

        // Spontaneous excitation (seeds wave initiation)
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(read.agent.rng_state);
        let noise = rng.next_u32() as f64 / u32::MAX as f64;
        write.agent.rng_state = rng.next_u64();
        let noise_f32 = noise as f32;
        if noise_f32 < self.spontaneous_rate && u < 0.1 {
            du += 0.5;
        }

        let new_u = (u + self.dt * du).clamp(-1.0, 1.5);
        let new_v = (v + self.dt * dv).clamp(-0.5, 1.0);

        write.agent.set_state("u", new_u);
        write.agent.set_state("v", new_v);

        // Deposit u into field for diffusion coupling
        if let Some(field) = write.fields.get_mut(&self.field_id) {
            field.add_at(&read.agent.position, new_u * 0.1);
        }
    }

    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule (buffer)");

        let field = match read.fields.get(&self.field_id) {
            Some(f) => f,
            None => return,
        };

        let u = read.agent.get_state("u");
        let v = read.agent.get_state("v");

        let grad = field.gradient(&read.agent.position, 1.0);
        let laplacian = grad.x + grad.y;

        let mut du = self.a * u - u * u * u - v + self.diffusion * laplacian;
        let dv = self.b * u - self.c * v;

        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(read.agent.rng_state);
        let noise = rng.next_u32() as f64 / u32::MAX as f64;
        let noise_f32 = noise as f32;
        if noise_f32 < self.spontaneous_rate && u < 0.1 {
            du += 0.5;
        }

        let new_u = (u + self.dt * du).clamp(-1.0, 1.5);
        let new_v = (v + self.dt * dv).clamp(-0.5, 1.0);

        buffer.push(AgentCommand::SetState("u".to_string(), new_u));
        buffer.push(AgentCommand::SetState("v".to_string(), new_v));
        buffer.push(AgentCommand::AccumulateState("rng".to_string(), rng.next_u64() as f32));
        buffer.push(AgentCommand::Deposit {
            field_id: self.field_id,
            offset: Vector::ZERO,
            amount: new_u * 0.1,
        });
    }
}

// ============================================================================
// Helper: Spatial-Hash-Accelerated Neighbor Query
// ============================================================================

/// Find neighbor agents using spatial hash (O(N) instead of O(N²)).
fn find_neighbors(
    spatial: &SpatialHashGrid,
    agent: &crate::core::Agent,
    all_agents: &SlotMap<AgentId, crate::core::Agent>,
    radius: f32,
) -> Vec<AgentId> {
    spatial.query_neighbor_ids(all_agents, agent.id, &agent.position, radius)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Agent, SpaceBounds};
    use crate::engine::{Engine, EngineConfig};

    #[test]
    fn test_boids_cohesion_rule() {
        let mut config = EngineConfig::default();
        config.parallel = false;
        config.bounds = SpaceBounds::new2(500.0, 500.0);
        let mut engine = Engine::new(config);

        engine.add_rule(Box::new(BoidsCohesionRule::new(50.0, 0.5)));
        engine.add_rule(Box::new(SpeedLimitRule::new(10.0)));

        // Three agents forming a triangle
        let mut a1 = Agent::new(AgentId::default());
        a1.position = Vector::new2(200.0, 200.0);
        a1.velocity = Vector::new2(0.0, 0.0);
        let _ = engine.spawn_agent(a1);

        let mut a2 = Agent::new(AgentId::default());
        a2.position = Vector::new2(210.0, 200.0);
        a2.velocity = Vector::new2(0.0, 0.0);
        let _ = engine.spawn_agent(a2);

        let mut a3 = Agent::new(AgentId::default());
        a3.position = Vector::new2(205.0, 215.0);
        a3.velocity = Vector::new2(0.0, 0.0);
        let _ = engine.spawn_agent(a3);

        engine.step(1.0);

        // Agents should have velocity from cohesion
        let agents: Vec<_> = engine.agents().values().collect();
        assert_eq!(agents.len(), 3);

        let any_moving = agents.iter().any(|agent| agent.velocity.magnitude() > 0.01);
        assert!(any_moving, "agents should have velocity from cohesion: velocities = {:?}",
            agents.iter().map(|a| a.velocity).collect::<Vec<_>>());
    }

    #[test]
    fn test_boids_parallel() {
        let config = EngineConfig::default();
        let mut engine = Engine::new(config);

        engine.add_rule(Box::new(BoidsCohesionRule::new(50.0, 0.01)));
        engine.add_rule(Box::new(BoidsSeparationRule::new(20.0, 0.05)));
        engine.add_rule(Box::new(BoidsAlignmentRule::new(50.0, 0.05)));
        engine.add_rule(Box::new(SpeedLimitRule::new(3.0)));

        // 200 agents triggers parallel path
        for i in 0..200 {
            let mut agent = Agent::new(AgentId::default());
            agent.position = Vector::new2(
                400.0 + (i as f32 % 20.0) * 5.0,
                400.0 + (i as f32 / 20.0) * 5.0,
            );
            let angle = (i as f32 / 200.0) * std::f32::consts::TAU;
            agent.velocity = Vector::new2(angle.cos() * 2.0, angle.sin() * 2.0);
            let _ = engine.spawn_agent(agent);
        }

        // Should not panic
        engine.step(1.0);
        assert_eq!(engine.agent_count(), 200);
    }
}
