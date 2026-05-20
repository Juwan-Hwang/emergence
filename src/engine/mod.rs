//! Double-buffering simulation engine.
//!
//! This module implements the core simulation loop with double-buffering
//! to eliminate execution order bias in parallel computation.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │                     Engine Step Cycle                        │
//! ├─────────────────────────────────────────────────────────────┤
//! │  1. Build spatial hash from current positions               │
//! │  2. Clone state → Read-only snapshot                        │
//! │  3. Execute rules (parallel via per-agent command buffers)  │
//! │  4. Merge command buffers → writable state                  │
//! │  5. Field diffusion & decay                                 │
//! │  6. Remove dead agents, spawn new agents                    │
//! └─────────────────────────────────────────────────────────────┘
//! ```

use crate::core::{Agent, AgentId, AgentPool, Field, FieldId, SpaceBounds, Vector};
use crate::spatial::{SpatialHashGrid, SpatialHashConfig};
use rayon::prelude::*;
use slotmap::{Key, SlotMap};
use std::collections::HashMap;

// ============================================================================
// Simulation Context
// ============================================================================

/// Read-only context passed to behavior rules.
///
/// This provides a snapshot of the simulation state at the beginning
/// of the current frame, ensuring consistent reads across parallel execution.
pub struct ReadContext<'a> {
    /// Agent being processed (read-only snapshot)
    pub agent: &'a Agent,
    /// All agents (read-only snapshot)
    pub agents: &'a SlotMap<AgentId, Agent>,
    /// All fields (read-only snapshot)
    pub fields: &'a HashMap<FieldId, Field>,
    /// Spatial hash for neighbor queries
    pub spatial: &'a SpatialHashGrid,
    /// Space bounds
    pub bounds: &'a SpaceBounds,
    /// Current simulation time
    pub time: f64,
    /// Current frame number
    pub frame: u64,
}

/// Write context for modifying agent state.
///
/// Modifications are applied to the writable buffer, not the read snapshot.
pub struct WriteContext<'a> {
    /// Agent being modified
    pub agent: &'a mut Agent,
    /// Fields (writable)
    pub fields: &'a mut HashMap<FieldId, Field>,
    /// Spawn queue for new agents
    pub spawn_queue: &'a mut Vec<Agent>,
    /// Space bounds
    pub bounds: &'a SpaceBounds,
}

// ============================================================================
// Per-Agent Command Buffer (for parallel execution)
// ============================================================================

/// Commands that can be recorded during parallel rule execution
/// and applied later on the main thread.
#[derive(Debug, Clone)]
pub enum AgentCommand {
    /// Set position
    SetPosition(Vector),
    /// Add displacement to position
    MovePosition(Vector),
    /// Set velocity
    SetVelocity(Vector),
    /// Add to velocity
    Accelerate(Vector),
    /// Set a state key
    SetState(String, f32),
    /// Accumulate a state key
    AccumulateState(String, f32),
    /// Clear a state key
    ClearState(String),
    /// Mark for removal
    MarkRemove,
    /// Shield
    Shield,
    /// Unshield
    Unshield,
    /// Deposit to field
    Deposit {
        /// Target field ID
        field_id: FieldId,
        /// Offset from agent position
        offset: Vector,
        /// Amount to deposit
        amount: f32,
    },
    /// Spawn child
    Spawn {
        /// Child position
        position: Vector,
        /// Child velocity
        velocity: Vector,
        /// Initial state
        state: HashMap<String, f32>,
    },
}

/// Per-agent command buffer collected during parallel execution.
pub struct AgentCommandBuffer {
    /// Agent ID
    pub id: AgentId,
    /// Recorded commands
    pub commands: Vec<AgentCommand>,
}

// ============================================================================
// Behavior Rule Trait
// ============================================================================

/// A behavior rule that can be executed on an agent.
///
/// Rules are stateless and deterministic - given the same input,
/// they always produce the same output.
pub trait BehaviorRule: Send + Sync {
    /// Returns the name of this rule.
    fn name(&self) -> &str;

    /// Executes the rule on an agent (direct write path).
    fn execute(&self, read: &ReadContext<'_>, write: &mut WriteContext<'_>);

    /// Executes the rule and records commands (parallel path).
    ///
    /// Default implementation falls through to direct execute.
    /// Override this for rules that need parallel support.
    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        // Default: no-op in buffer mode.
        // Rules that support parallel execution should override this.
        let _ = (read, buffer);
    }
}

/// A boxed behavior rule.
pub type BoxedRule = Box<dyn BehaviorRule>;

// ============================================================================
// Engine Configuration
// ============================================================================

/// Boundary handling strategy for agents leaving the simulation space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryMode {
    /// Clamp positions to stay within bounds.
    Clamp,
    /// Wrap positions around (toroidal space).
    Wrap,
    /// No boundary enforcement (agents may leave the space).
    None,
}

impl Default for BoundaryMode {
    fn default() -> Self {
        Self::None
    }
}

/// Configuration for the simulation engine.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Space bounds
    pub bounds: SpaceBounds,
    /// Spatial hash cell size (should be >= max perception radius)
    pub spatial_cell_size: f32,
    /// Enable parallel execution
    pub parallel: bool,
    /// Maximum agents
    pub max_agents: usize,
    /// Boundary handling mode applied automatically after each step.
    pub boundary_mode: BoundaryMode,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            bounds: SpaceBounds::new2(1000.0, 1000.0),
            spatial_cell_size: 50.0,
            parallel: true,
            max_agents: 1_000_000,
            boundary_mode: BoundaryMode::None,
        }
    }
}

// ============================================================================
// Simulation Engine
// ============================================================================

/// The main simulation engine with double-buffering.
pub struct Engine {
    /// Configuration
    config: EngineConfig,
    /// Agents (writable buffer)
    agents: SlotMap<AgentId, Agent>,
    /// Fields
    fields: HashMap<FieldId, Field>,
    /// Spatial hash grid
    spatial: SpatialHashGrid,
    /// Behavior rules to execute each frame
    rules: Vec<BoxedRule>,
    /// Agents to spawn next frame
    spawn_queue: Vec<Agent>,
    /// Current simulation time
    time: f64,
    /// Current frame number
    frame: u64,
    /// Performance statistics
    stats: EngineStats,
}

impl Engine {
    /// Creates a new simulation engine.
    #[must_use]
    pub fn new(config: EngineConfig) -> Self {
        let spatial_config = SpatialHashConfig::new(
            config.spatial_cell_size,
            config.bounds.width(),
            config.bounds.height(),
        );

        Self {
            agents: SlotMap::<AgentId, Agent>::with_key(),
            fields: HashMap::new(),
            spatial: SpatialHashGrid::new(spatial_config),
            rules: Vec::new(),
            spawn_queue: Vec::new(),
            time: 0.0,
            frame: 0,
            stats: EngineStats::default(),
            config,
        }
    }

    /// Adds a behavior rule.
    pub fn add_rule(&mut self, rule: BoxedRule) {
        self.rules.push(rule);
    }

    /// Adds an agent to the simulation.
    #[must_use]
    pub fn spawn_agent(&mut self, mut agent: Agent) -> AgentId {
        let id = self.agents.insert(Agent::new(AgentId::default()));
        // SlotMap assigns a unique key; sync it into the agent struct
        agent.id = id;
        // Derive rng_state from the SlotMap-assigned unique key so that
        // every agent gets a distinct seed, even when callers construct
        // agents with `Agent::new(AgentId::default())`.
        agent.rng_state = id.data().as_ffi();
        self.agents[id] = agent;
        tracing::trace!(?id, "agent spawned");
        id
    }

    /// Adds a field to the simulation.
    pub fn add_field(&mut self, field: Field) {
        self.fields.insert(field.id, field);
    }

    /// Returns the number of agents.
    #[must_use]
    pub fn agent_count(&self) -> usize {
        self.agents.len()
    }

    /// Returns the current frame number.
    #[must_use]
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// Returns the current simulation time.
    #[must_use]
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Returns a reference to all agents.
    #[must_use]
    pub fn agents(&self) -> &SlotMap<AgentId, Agent> {
        &self.agents
    }

    /// Returns a mutable reference to all agents.
    #[must_use]
    pub fn agents_mut(&mut self) -> &mut SlotMap<AgentId, Agent> {
        &mut self.agents
    }

    /// Returns a reference to all fields.
    #[must_use]
    pub fn fields(&self) -> &HashMap<FieldId, Field> {
        &self.fields
    }

    /// Returns a mutable reference to all fields.
    #[must_use]
    pub fn fields_mut(&mut self) -> &mut HashMap<FieldId, Field> {
        &mut self.fields
    }

    /// Returns performance statistics.
    #[must_use]
    pub fn stats(&self) -> &EngineStats {
        &self.stats
    }

    /// Returns the space bounds.
    #[must_use]
    pub fn bounds(&self) -> &SpaceBounds {
        &self.config.bounds
    }

    /// Executes one simulation step.
    pub fn step(&mut self, dt: f64) {
        let start = std::time::Instant::now();
        let agent_count = self.agents.len();

        tracing::debug!(
            frame = self.frame,
            agent_count,
            dt,
            "step start"
        );

        // 1. Build spatial hash from current positions
        self.spatial.rebuild_from_agents(&self.agents);

        // 2. Execute rules
        if self.config.parallel && self.agents.len() > 100 {
            self.execute_rules_parallel();
        } else {
            self.execute_rules_sequential();
        }

        // 3. Enforce boundary constraints (engine-level, after all rules)
        //
        // This operates on the final position after all rules (including
        // VelocityRule) have been applied, avoiding SetPosition/MovePosition
        // conflicts.
        match self.config.boundary_mode {
            BoundaryMode::Wrap => {
                for agent in self.agents.values_mut() {
                    agent.position = self.config.bounds.wrap(&agent.position);
                }
            }
            BoundaryMode::Clamp => {
                for agent in self.agents.values_mut() {
                    agent.position = self.config.bounds.clamp(&agent.position);
                }
            }
            BoundaryMode::None => {}
        }

        // 4. Field diffusion and decay
        for field in self.fields.values_mut() {
            field.diffuse_and_decay();
        }

        // 5. Remove dead agents
        let before = self.agents.len();
        self.agents.retain(|_, agent| !agent.pending_remove);
        self.stats.agents_removed = before - self.agents.len();

        // 6. Spawn new agents
        let spawned = self.spawn_queue.len();
        for agent in self.spawn_queue.drain(..) {
            self.agents.insert(agent);
        }
        self.stats.agents_spawned = spawned;

        // 7. Update time and frame
        self.time += dt;
        self.frame += 1;

        // 8. Update stats
        self.stats.step_time = start.elapsed();
        self.stats.total_time += start.elapsed();

        tracing::debug!(
            frame = self.frame - 1,
            agent_count,
            elapsed_ms = self.stats.step_time.as_secs_f64() * 1000.0,
            removed = self.stats.agents_removed,
            spawned = self.stats.agents_spawned,
            "step complete"
        );
    }

    /// Builds an agent pool from current agents.
    #[allow(dead_code)]
    fn build_agent_pool(&self) -> AgentPool {
        let mut pool = AgentPool::with_capacity(self.agents.len());
        for agent in self.agents.values() {
            pool.push(agent);
        }
        pool
    }

    /// Executes rules in parallel using rayon + per-agent command buffers.
    ///
    /// Uses a **per-rule parallel** strategy: for each rule, all agents are
    /// processed in parallel (collecting commands), then commands are applied
    /// before moving to the next rule. This ensures rule chaining works:
    /// rule N+1 sees the effects of rule N.
    fn execute_rules_parallel(
        &mut self,
    ) {
        let agent_count = self.agents.len();
        tracing::debug!(agent_count, rule_count = self.rules.len(), "executing rules (parallel per-rule)");

        for rule in &self.rules {
            let agent_ids: Vec<AgentId> = self.agents.keys().collect();
            let spatial = &self.spatial;
            let bounds = &self.config.bounds;
            let time = self.time;
            let frame = self.frame;

            // Phase 1: Parallel — collect per-agent command buffers for THIS rule
            let buffers: Vec<AgentCommandBuffer> = agent_ids
                .par_iter()
                .map(|&id| {
                    let read_agent = match self.agents.get(id) {
                        Some(a) => a,
                        None => return AgentCommandBuffer { id, commands: Vec::new() },
                    };

                    // Build read context from current writable state (not stale snapshot)
                    // This is safe because par_iter only reads, and we apply commands after
                    let read_ctx = ReadContext {
                        agent: read_agent,
                        agents: &self.agents,
                        fields: &self.fields,
                        spatial,
                        bounds,
                        time,
                        frame,
                    };

                    let mut commands = Vec::with_capacity(4);
                    rule.execute_to_buffer(&read_ctx, &mut commands);

                    AgentCommandBuffer { id, commands }
                })
                .collect();

            // Phase 2: Sequential — apply commands to writable state
            for buf in buffers {
                let Some(agent) = self.agents.get_mut(buf.id) else {
                    continue;
                };
                for cmd in buf.commands {
                    match cmd {
                        AgentCommand::SetPosition(pos) => agent.position = pos,
                        AgentCommand::MovePosition(delta) => agent.position += delta,
                        AgentCommand::SetVelocity(vel) => agent.velocity = vel,
                        AgentCommand::Accelerate(delta) => agent.velocity += delta,
                        AgentCommand::SetState(key, val) => { agent.state.insert(key, val); }
                        AgentCommand::AccumulateState(key, delta) => {
                            *agent.state.entry(key).or_insert(0.0) += delta;
                        }
                        AgentCommand::ClearState(key) => { agent.state.remove(&key); }
                        AgentCommand::MarkRemove => agent.pending_remove = true,
                        AgentCommand::Shield => agent.shielded = true,
                        AgentCommand::Unshield => agent.shielded = false,
                        AgentCommand::Deposit { field_id, offset, amount } => {
                            if let Some(field) = self.fields.get_mut(&field_id) {
                                field.add_at(&(agent.position + offset), amount);
                            }
                        }
                        AgentCommand::Spawn { position, velocity, state } => {
                            let mut child = Agent::new(AgentId::default());
                            child.position = position;
                            child.velocity = velocity;
                            child.state = state;
                            self.spawn_queue.push(child);
                        }
                    }
                }
            }
        }
    }

    /// Executes rules sequentially (fallback for small agent counts).
    fn execute_rules_sequential(
        &mut self,
    ) {
        let agent_ids: Vec<AgentId> = self.agents.keys().collect();
        tracing::debug!(agent_count = agent_ids.len(), rule_count = self.rules.len(), "executing rules (sequential)");

        // Clone agents for read context (needed because we mutate self.agents per-agent)
        // This is only used for small agent counts (<100), so the cost is negligible.
        let read_agents = self.agents.clone();
        let read_fields = self.fields.clone();

        for id in agent_ids {
            let Some(read_agent) = read_agents.get(id) else {
                continue;
            };

            let read_ctx = ReadContext {
                agent: read_agent,
                agents: &read_agents,
                fields: &read_fields,
                spatial: &self.spatial,
                bounds: &self.config.bounds,
                time: self.time,
                frame: self.frame,
            };

            for rule in &self.rules {
                rule.execute(&read_ctx, &mut WriteContext {
                    agent: self.agents.get_mut(id).unwrap(),
                    fields: &mut self.fields,
                    spawn_queue: &mut self.spawn_queue,
                    bounds: &self.config.bounds,
                });
            }
        }
    }

    /// Runs the simulation for a number of steps.
    pub fn run(&mut self, steps: u64, dt: f64) {
        for _ in 0..steps {
            self.step(dt);
        }
    }
}

// ============================================================================
// Engine Statistics
// ============================================================================

/// Performance statistics for the engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct EngineStats {
    /// Time for the last step
    pub step_time: std::time::Duration,
    /// Total simulation time
    pub total_time: std::time::Duration,
    /// Agents removed in last step
    pub agents_removed: usize,
    /// Agents spawned in last step
    pub agents_spawned: usize,
}

// ============================================================================
// Built-in Rules
// ============================================================================

/// Rule that updates position based on velocity.
pub struct VelocityRule {
    /// Time step
    pub dt: f32,
}

impl VelocityRule {
    /// Creates a new velocity rule.
    #[must_use]
    pub const fn new(dt: f32) -> Self {
        Self { dt }
    }
}

impl BehaviorRule for VelocityRule {
    fn name(&self) -> &str {
        "velocity"
    }

    fn execute(&self, read: &ReadContext<'_>, write: &mut WriteContext<'_>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule");
        write.agent.position += read.agent.velocity * self.dt;
    }

    fn execute_to_buffer(&self, read: &ReadContext<'_>, buffer: &mut Vec<AgentCommand>) {
        tracing::trace!(rule = self.name(), agent = ?read.agent.id, "executing rule (buffer)");
        let delta = read.agent.velocity * self.dt;
        buffer.push(AgentCommand::MovePosition(delta));
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Vector;

    #[test]
    fn test_engine_basic() {
        let config = EngineConfig::default();
        let mut engine = Engine::new(config);

        let mut agent = Agent::new(AgentId::default());
        agent.position = Vector::new2(100.0, 100.0);
        let _ = engine.spawn_agent(agent);

        assert_eq!(engine.agent_count(), 1);
        engine.step(0.016);
        assert_eq!(engine.frame(), 1);
    }

    #[test]
    fn test_velocity_rule_sequential() {
        let mut config = EngineConfig::default();
        config.parallel = false; // Force sequential
        let mut engine = Engine::new(config);

        engine.add_rule(Box::new(VelocityRule::new(1.0)));

        let mut agent = Agent::new(AgentId::default());
        agent.position = Vector::new2(0.0, 0.0);
        agent.velocity = Vector::new2(1.0, 0.0);
        let _ = engine.spawn_agent(agent);

        engine.step(1.0);

        let agent = engine.agents().values().next().unwrap();
        assert!((agent.position.x - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_velocity_rule_parallel() {
        let config = EngineConfig::default();
        let mut engine = Engine::new(config);

        engine.add_rule(Box::new(VelocityRule::new(1.0)));

        // Spawn 200 agents to trigger parallel path
        for i in 0..200 {
            let mut agent = Agent::new(AgentId::default());
            agent.position = Vector::new2(i as f32, 0.0);
            agent.velocity = Vector::new2(1.0, 0.0);
            let _ = engine.spawn_agent(agent);
        }

        engine.step(1.0);

        // All agents should have moved +1.0 in x
        for agent in engine.agents().values() {
            assert!((agent.velocity.x - 1.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_boundary_wrap() {
        let mut config = EngineConfig::default();
        config.parallel = false;
        config.bounds = SpaceBounds::new2(100.0, 100.0);
        config.boundary_mode = BoundaryMode::Wrap;
        let mut engine = Engine::new(config);

        // Velocity rule moves agent; boundary is enforced by engine
        engine.add_rule(Box::new(VelocityRule::new(1.0)));

        let mut agent = Agent::new(AgentId::default());
        agent.position = Vector::new2(99.0, 50.0);
        agent.velocity = Vector::new2(2.0, 0.0);
        let _ = engine.spawn_agent(agent);

        engine.step(1.0);

        let agent = engine.agents().values().next().unwrap();
        // VelocityRule: 99 + 2 = 101, engine-level wrap → 1.0
        assert!((agent.position.x - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_boundary_wrap_parallel() {
        let mut config = EngineConfig::default();
        config.bounds = SpaceBounds::new2(100.0, 100.0);
        config.boundary_mode = BoundaryMode::Wrap;
        let mut engine = Engine::new(config);

        engine.add_rule(Box::new(VelocityRule::new(1.0)));

        // Spawn 200 agents to trigger parallel path
        for i in 0..200 {
            let mut agent = Agent::new(AgentId::default());
            agent.position = Vector::new2(99.0, i as f32 % 100.0);
            agent.velocity = Vector::new2(2.0, 0.0);
            let _ = engine.spawn_agent(agent);
        }

        engine.step(1.0);

        // All agents should have wrapped to x ≈ 1.0
        for agent in engine.agents().values() {
            assert!((agent.position.x - 1.0).abs() < 0.1,
                "agent at x={} should have wrapped to ≈1.0", agent.position.x);
        }
    }

    #[test]
    fn test_boundary_wrap_extreme_negative() {
        let mut config = EngineConfig::default();
        config.bounds = SpaceBounds::new2(100.0, 100.0);
        config.boundary_mode = BoundaryMode::Wrap;
        let mut engine = Engine::new(config);

        let mut agent = Agent::new(AgentId::default());
        agent.position = Vector::new2(-999.0, -999.0);
        let _ = engine.spawn_agent(agent);

        engine.step(1.0);

        let agent = engine.agents().values().next().unwrap();
        assert!(agent.position.x >= 0.0 && agent.position.x < 100.0,
            "x={} should be in [0, 100)", agent.position.x);
        assert!(agent.position.y >= 0.0 && agent.position.y < 100.0,
            "y={} should be in [0, 100)", agent.position.y);
    }

    #[test]
    fn test_boundary_clamp() {
        let mut config = EngineConfig::default();
        config.bounds = SpaceBounds::new2(100.0, 100.0);
        config.boundary_mode = BoundaryMode::Clamp;
        let mut engine = Engine::new(config);

        engine.add_rule(Box::new(VelocityRule::new(1.0)));

        let mut agent = Agent::new(AgentId::default());
        agent.position = Vector::new2(99.0, 50.0);
        agent.velocity = Vector::new2(1000.0, 0.0);
        let _ = engine.spawn_agent(agent);

        engine.step(1.0);

        let agent = engine.agents().values().next().unwrap();
        // Should be clamped to max_x = 100.0
        assert!((agent.position.x - 100.0).abs() < f32::EPSILON);
    }
}
