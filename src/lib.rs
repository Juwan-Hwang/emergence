//! Emergence - A composable, high-performance agent-based simulation engine.
//!
//! This crate provides a framework for studying emergent phenomena through
//! the composition of simple, stateless behavior atoms.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────────────────────────────┐
//! │  Visualization Layer (egui / WebAssembly + WebGPU/WebGL)    │
//! ├─────────────────────────────────────────────────────────────┤
//! │  Orchestration Layer (DSL Parser => Dynamic WGSL Generator) │
//! ├─────────────────────────────────────────────────────────────┤
//! │  Simulation Engine (Double-Buffering + GPU Compute Shader)  │
//! ├─────────────────────────────────────────────────────────────┤
//! │  Spatial Index Layer (GPU Uniform Grid / Spatial Hash)      │
//! ├─────────────────────────────────────────────────────────────┤
//! │  Data Layer (Field Grid + Agent SoA Memory/VRAM)            │
//! └─────────────────────────────────────────────────────────────┘
//! ```

#![warn(missing_docs)]
#![allow(clippy::module_name_repetitions)]

pub mod core;
pub mod spatial;
pub mod engine;
pub mod atoms;
pub mod orchestration;
pub mod gpu;
pub mod rules;

// Re-exports for convenience
pub use core::{
    Agent, AgentId, AgentPool, AgentState, Field, FieldId, Link, LinkProperties, Message,
    SpaceBounds, Vector,
};

pub use engine::{AgentCommand, AgentCommandBuffer, BoundaryMode, BehaviorRule, Engine, EngineConfig, EngineStats, ReadContext, WriteContext};

pub use spatial::{GpuSpatialHash, SpatialHashConfig, SpatialHashGrid, SpatialHashStats};

pub use rules::{
    BoidsAlignmentRule, BoidsCohesionRule, BoidsSeparationRule, BZReactionRule,
    SchellingSegregationRule, SlimeDepositRule, SlimeSensorRule, SpeedLimitRule,
};

pub use orchestration::{AtomNode, AtomType, BehaviorBuilder, ShaderGenerator};

pub use gpu::{DepositBuffer, GpuConfig, GpuContext, GpuError};

/// Version of the emergence crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Common imports for emergence simulations.
pub mod prelude {
    pub use crate::core::{
        Agent, AgentId, AgentPool, Field, FieldId, Link, LinkProperties, SpaceBounds, Vector,
    };
    pub use crate::engine::{BehaviorRule, Engine, EngineConfig};
    pub use crate::rules::*;
}

/// Example simulations demonstrating the framework.
pub mod examples {
    use crate::prelude::*;
    use crate::rules::{BoidsAlignmentRule, BoidsCohesionRule, BoidsSeparationRule, BZReactionRule, SchellingSegregationRule, SpeedLimitRule, SlimeDepositRule, SlimeSensorRule};
    use crate::engine::{BoundaryMode, VelocityRule};
    use crate::core::{Field, FieldId};

    /// Creates a fully configured Boids simulation.
    ///
    /// Implements the three classic Boids rules:
    /// - Cohesion: Steer towards center of neighbors
    /// - Separation: Steer away from nearby neighbors
    /// - Alignment: Match velocity of neighbors
    pub fn create_boids_simulation(num_agents: usize, world_size: f32) -> Engine {
        let config = EngineConfig {
            bounds: SpaceBounds::new2(world_size, world_size),
            spatial_cell_size: 50.0,
            boundary_mode: BoundaryMode::Wrap,
            ..Default::default()
        };

        let mut engine = Engine::new(config);

        // Add Boids behavior rules
        engine.add_rule(Box::new(BoidsCohesionRule::new(50.0, 0.005)));
        engine.add_rule(Box::new(BoidsSeparationRule::new(25.0, 0.05)));
        engine.add_rule(Box::new(BoidsAlignmentRule::new(50.0, 0.05)));
        engine.add_rule(Box::new(SpeedLimitRule::new(4.0)));
        engine.add_rule(Box::new(VelocityRule::new(1.0)));

        // Spawn agents with random positions and velocities
        for i in 0..num_agents {
            let mut agent = Agent::new(AgentId::default());
            // Use index-based seed to ensure unique RNG state per agent
            agent.rng_state = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
            let x = ((agent.rng_state.wrapping_mul(1103515245).wrapping_add(12345)) % (world_size as u64 * 100)) as f32 / 100.0;
            let y = ((agent.rng_state.wrapping_mul(1103515245).wrapping_add(67890)) % (world_size as u64 * 100)) as f32 / 100.0;
            agent.position = Vector::new2(x, y);

            let angle = (agent.rng_state % 360) as f32 / 360.0 * std::f32::consts::TAU;
            agent.velocity = Vector::new2(angle.cos() * 2.0, angle.sin() * 2.0);

            let _ = engine.spawn_agent(agent);
        }

        engine
    }

    /// Creates a fully configured Slime Mold (Physarum) simulation.
    ///
    /// Agents deposit and follow chemical trails, creating
    /// emergent network structures.
    pub fn create_slime_simulation(num_agents: usize, world_size: f32) -> Engine {
        let config = EngineConfig {
            bounds: SpaceBounds::new2(world_size, world_size),
            spatial_cell_size: 10.0,
            boundary_mode: BoundaryMode::Wrap,
            ..Default::default()
        };

        let mut engine = Engine::new(config);

        // Create trail field
        let mut field = Field::new(FieldId::default(), 100, 100, world_size / 100.0);
        field.diffusion = 0.1;
        field.decay = 0.01;
        engine.add_field(field);

        // Add slime mold behavior rules
        engine.add_rule(Box::new(SlimeSensorRule::new(
            FieldId::default(),
            0.3,   // sensor angle
            9.0,   // sensor distance
            0.2,   // turn speed
            1.0,   // move speed
        )));
        engine.add_rule(Box::new(SlimeDepositRule::new(FieldId::default(), 0.5)));
        engine.add_rule(Box::new(VelocityRule::new(1.0)));

        // Spawn agents at center with random initial angles
        for i in 0..num_agents {
            let mut agent = Agent::new(AgentId::default());
            agent.rng_state = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(42);
            agent.position = Vector::new2(world_size / 2.0, world_size / 2.0);
            let initial_angle = (agent.rng_state % 360) as f32 / 360.0 * std::f32::consts::TAU;
            agent.set_state("angle", initial_angle);
            let _ = engine.spawn_agent(agent);
        }

        engine
    }

    /// Creates a Schelling segregation simulation.
    ///
    /// Agents have `type` 0 or 1 and `happy` state. When the fraction of
    /// same-type neighbors drops below `tolerance`, the agent relocates.
    /// **Emergence**: Even with tolerance = 0.3 (agents accept 70% different
    /// neighbors!), macro-scale segregation emerges — Schelling's Nobel-
    /// winning insight that mild individual preferences produce extreme
    /// collective outcomes.
    pub fn create_schelling_simulation(
        num_agents: usize,
        world_size: f32,
        tolerance: f32,
    ) -> Engine {
        let config = EngineConfig {
            bounds: SpaceBounds::new2(world_size, world_size),
            spatial_cell_size: 15.0,
            boundary_mode: BoundaryMode::Wrap,
            ..Default::default()
        };

        let mut engine = Engine::new(config);
        engine.add_rule(Box::new(SchellingSegregationRule::new(
            12.0, tolerance, world_size, world_size,
        )));

        // Spawn two types in roughly equal numbers
        for i in 0..num_agents {
            let mut agent = Agent::new(AgentId::default());
            agent.rng_state = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(7);
            let x = (agent.rng_state % (world_size as u64)) as f32;
            let y = ((agent.rng_state / 1000) % (world_size as u64)) as f32;
            agent.position = Vector::new2(x, y);
            agent.set_state("type", if i % 2 == 0 { 0.0 } else { 1.0 });
            agent.set_state("happy", 1.0);
            let _ = engine.spawn_agent(agent);
        }

        engine
    }

    /// Creates a Belousov-Zhabotinsky (BZ) reaction simulation.
    ///
    /// Agents are fixed on a grid and carry `u` (activator) and `v` (inhibitor)
    /// states. The FitzHugh-Nagumo dynamics produce traveling waves, spiral
    /// patterns, and target patterns — chemical oscillation emerging from
    /// a homogeneous steady state.
    ///
    /// **Emergence**: Tiny perturbations break symmetry and spawn rotating
    /// spiral waves — one of nature's most visually stunning examples of
    /// order from disorder.
    pub fn create_bz_reaction_simulation(
        grid_size: usize,
        world_size: f32,
    ) -> Engine {
        let config = EngineConfig {
            bounds: SpaceBounds::new2(world_size, world_size),
            spatial_cell_size: world_size / grid_size as f32 * 2.0,
            boundary_mode: BoundaryMode::None,
            ..Default::default()
        };

        let mut engine = Engine::new(config);

        // Create activator field for diffusion
        let field = Field::new(
            FieldId::default(),
            grid_size as u32,
            grid_size as u32,
            world_size / grid_size as f32,
        );
        engine.add_field(field);

        engine.add_rule(Box::new(BZReactionRule::new(
            FieldId::default(),
            0.75,  // a: excitability
            0.01,  // b: recovery
            0.02,  // c: inhibitor decay
            0.05,  // diffusion
            0.1,   // dt
            0.001, // spontaneous excitation rate
        )));

        // Place agents on a regular grid
        let spacing = world_size / grid_size as f32;
        let mut idx = 0u64;
        for row in 0..grid_size {
            for col in 0..grid_size {
                let mut agent = Agent::new(AgentId::default());
                agent.position = Vector::new2(
                    col as f32 * spacing + spacing * 0.5,
                    row as f32 * spacing + spacing * 0.5,
                );
                agent.rng_state = idx.wrapping_mul(6364136223846793005).wrapping_add(13);

                // Initial steady state (rest)
                agent.set_state("u", 0.0);
                agent.set_state("v", 0.0);

                // Seed a few excitation points
                let cx = grid_size as f32 / 2.0;
                let cy = grid_size as f32 / 2.0;
                let dist = ((col as f32 - cx).powi(2) + (row as f32 - cy).powi(2)).sqrt();
                if dist < 3.0 {
                    agent.set_state("u", 0.8);
                    agent.set_state("v", 0.0);
                }

                let _ = engine.spawn_agent(agent);
                idx += 1;
            }
        }

        engine
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn test_prelude() {
        let _agent = Agent::new(AgentId::default());
        let _vec = Vector::new2(1.0, 2.0);
    }
}
