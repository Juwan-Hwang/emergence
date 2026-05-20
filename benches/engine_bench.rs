//! Performance benchmarks for the emergence engine.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use emergence::prelude::*;
use emergence::{Engine, EngineConfig, Vector};

/// Benchmark agent creation.
fn bench_agent_creation(c: &mut Criterion) {
    c.bench_function("agent_creation", |b| {
        b.iter(|| {
            let mut agent = Agent::new(AgentId::default());
            agent.position = Vector::new2(100.0, 100.0);
            agent.velocity = Vector::new2(1.0, 0.0);
            black_box(agent)
        });
    });
}

/// Benchmark engine step with varying agent counts.
fn bench_engine_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("engine_step");

    for &num_agents in [100, 1_000, 10_000, 100_000].iter() {
        group.throughput(Throughput::Elements(num_agents as u64));

        let config = EngineConfig {
            bounds: SpaceBounds::new2(1000.0, 1000.0),
            spatial_cell_size: 50.0,
            parallel: num_agents > 1000,
            max_agents: num_agents,
        };

        let mut engine = Engine::new(config);

        // Spawn agents
        for i in 0..num_agents {
            let mut agent = Agent::new(AgentId::default());
            agent.position = Vector::new2(
                (i % 1000) as f32,
                (i / 1000) as f32,
            );
            engine.spawn_agent(agent);
        }

        group.bench_function(format!("{}_agents", num_agents), |b| {
            b.iter(|| {
                engine.step(0.016);
                black_box(&engine)
            });
        });
    }

    group.finish();
}

/// Benchmark spatial hash operations.
fn bench_spatial_hash(c: &mut Criterion) {
    use emergence::{SpatialHashGrid, SpatialHashConfig, AgentPool};

    let mut group = c.benchmark_group("spatial_hash");

    for &num_agents in [1_000, 10_000, 100_000].iter() {
        let config = SpatialHashConfig::new(50.0, 1000.0, 1000.0);
        let mut grid = SpatialHashGrid::new(config);

        let mut pool = AgentPool::with_capacity(num_agents);
        for i in 0..num_agents {
            let mut agent = Agent::new(AgentId::default());
            agent.position = Vector::new2(
                (i % 1000) as f32,
                (i / 1000) as f32,
            );
            pool.push(&agent);
        }

        group.bench_function(format!("rebuild_{}", num_agents), |b| {
            b.iter(|| {
                grid.rebuild(&pool);
                black_box(&grid)
            });
        });

        // Query benchmark
        grid.rebuild(&pool);
        group.bench_function(format!("query_{}", num_agents), |b| {
            b.iter(|| {
                let neighbors = grid.query_neighbors(&pool, &Vector::new2(500.0, 500.0), 50.0);
                black_box(neighbors)
            });
        });
    }

    group.finish();
}

/// Benchmark vector operations.
fn bench_vector_ops(c: &mut Criterion) {
    let v1 = Vector::new2(1.0, 2.0);
    let v2 = Vector::new2(3.0, 4.0);

    c.bench_function("vector_add", |b| {
        b.iter(|| {
            let result = v1 + v2;
            black_box(result)
        });
    });

    c.bench_function("vector_normalize", |b| {
        b.iter(|| {
            let result = v1.normalize();
            black_box(result)
        });
    });

    c.bench_function("vector_distance", |b| {
        b.iter(|| {
            let result = v1.distance_to(&v2);
            black_box(result)
        });
    });
}

/// Benchmark atom operations.
fn bench_atoms(c: &mut Criterion) {
    use emergence::atoms::*;

    let vectors: Vec<Vector> = (0..100)
        .map(|i| Vector::new2(i as f32, (i * 2) as f32))
        .collect();

    let scalars: Vec<f32> = (0..100).map(|i| i as f32).collect();

    c.bench_function("sum_vectors_100", |b| {
        b.iter(|| {
            let result = sum_vectors(&vectors);
            black_box(result)
        });
    });

    c.bench_function("sum_scalars_100", |b| {
        b.iter(|| {
            let result = sum(&scalars);
            black_box(result)
        });
    });

    c.bench_function("boids_cohesion", |b| {
        let self_pos = Vector::new2(50.0, 50.0);
        let positions: Vec<Vector> = vectors.clone();
        b.iter(|| {
            let result = boids_cohesion(&self_pos, &positions, 0.05);
            black_box(result)
        });
    });
}

criterion_group!(
    benches,
    bench_agent_creation,
    bench_engine_step,
    bench_spatial_hash,
    bench_vector_ops,
    bench_atoms,
);

criterion_main!(benches);
