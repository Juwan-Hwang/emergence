//! 综合测试套件 — 验证 Emergence 系统是否达到设计目标
//!
//! 测试维度：
//! 1. 规模压力测试：100 / 1K / 10K / 100K agents
//! 2. 行为组合测试：Boids / Slime / 粒子系统 / 捕食者-猎物
//! 3. 边界条件测试：极端参数、空世界、单 agent
//! 4. 涌现验证：谢林隔离 / BZ 反应
//! 5. 性能基准：每步耗时、内存占用

use emergence::examples::{
    create_boids_simulation, create_slime_simulation,
    create_schelling_simulation, create_bz_reaction_simulation,
};
use emergence::{Agent, AgentId, Engine, EngineConfig, SpaceBounds, Vector};
use emergence::engine::{BoundaryMode, VelocityRule};
use std::time::Instant;

// ============================================================================
// 问题记录
// ============================================================================

#[derive(Debug, Clone)]
struct Issue {
    category: String,
    description: String,
    severity: String, // "critical" | "major" | "minor"
    context: String,
}

static mut ISSUES: Vec<Issue> = Vec::new();

fn record_issue(category: &str, description: &str, severity: &str, context: &str) {
    unsafe {
        ISSUES.push(Issue {
            category: category.to_string(),
            description: description.to_string(),
            severity: severity.to_string(),
            context: context.to_string(),
        });
    }
}

fn print_issues() {
    unsafe {
        if ISSUES.is_empty() {
            println!("\n✅ 未发现问题！系统运行正常。");
            return;
        }

        println!("\n{}", "═".repeat(70));
        println!("发现 {} 个问题：", ISSUES.len());
        println!("{}", "═".repeat(70));

        let critical: Vec<_> = ISSUES.iter().filter(|i| i.severity == "critical").collect();
        let major: Vec<_> = ISSUES.iter().filter(|i| i.severity == "major").collect();
        let minor: Vec<_> = ISSUES.iter().filter(|i| i.severity == "minor").collect();

        if !critical.is_empty() {
            println!("\n🔴 严重问题 ({} 个):", critical.len());
            for i in critical {
                println!("   [{}] {}", i.category, i.description);
                println!("      上下文: {}", i.context);
            }
        }
        if !major.is_empty() {
            println!("\n🟡 主要问题 ({} 个):", major.len());
            for i in major {
                println!("   [{}] {}", i.category, i.description);
                println!("      上下文: {}", i.context);
            }
        }
        if !minor.is_empty() {
            println!("\n🟢 次要问题 ({} 个):", minor.len());
            for i in minor {
                println!("   [{}] {}", i.category, i.description);
            }
        }
    }
}

// ============================================================================
// 辅助函数
// ============================================================================

fn compute_alignment(agents: &slotmap::SlotMap<AgentId, Agent>) -> f32 {
    if agents.is_empty() { return 0.0; }
    let n = agents.len() as f32;
    let (sum_vx, sum_vy, sum_speed) = agents.values().fold((0.0f32, 0.0f32, 0.0f32), |(sx, sy, ss), a| {
        (sx + a.velocity.x, sy + a.velocity.y, ss + a.velocity.magnitude())
    });
    let avg_speed = sum_speed / n;
    (sum_vx * sum_vx + sum_vy * sum_vy).sqrt() / (n * avg_speed + 0.001)
}

/// 谢林隔离度：测量同类邻居比例的加权均值。
/// 0.5 = 完全混合, 1.0 = 完全隔离
fn compute_segregation(agents: &slotmap::SlotMap<AgentId, Agent>, radius: f32) -> f32 {
    let mut total_same_ratio = 0.0f32;
    let mut count = 0usize;

    for agent in agents.values() {
        let my_type = agent.get_state("type");
        if my_type < 0.0 { continue; }

        let mut same = 0usize;
        let mut diff = 0usize;

        for other in agents.values() {
            if other.id == agent.id { continue; }
            let dx = other.position.x - agent.position.x;
            let dy = other.position.y - agent.position.y;
            if dx * dx + dy * dy <= radius * radius {
                if (other.get_state("type") - my_type).abs() < 0.5 {
                    same += 1;
                } else {
                    diff += 1;
                }
            }
        }

        let total = same + diff;
        if total > 0 {
            total_same_ratio += same as f32 / total as f32;
            count += 1;
        }
    }

    if count == 0 { return 0.5; }
    total_same_ratio / count as f32
}

/// BZ 反应激活比例：测量当前有多少 agent 处于激发态 (u > 0.3)
fn compute_excitation_ratio(agents: &slotmap::SlotMap<AgentId, Agent>) -> f32 {
    if agents.is_empty() { return 0.0; }
    let excited = agents.values()
        .filter(|a| a.get_state("u") > 0.3)
        .count();
    excited as f32 / agents.len() as f32
}

/// BZ 反应空间变异度：测量 u 值的空间不均匀程度
fn compute_spatial_variance(agents: &slotmap::SlotMap<AgentId, Agent>) -> f32 {
    if agents.is_empty() { return 0.0; }
    let n = agents.len() as f32;
    let mean_u: f32 = agents.values().map(|a| a.get_state("u")).sum::<f32>() / n;
    let variance: f32 = agents.values()
        .map(|a| (a.get_state("u") - mean_u).powi(2))
        .sum::<f32>() / n;
    variance.sqrt()
}

#[allow(dead_code)]
fn compute_cluster_radius(agents: &slotmap::SlotMap<AgentId, Agent>) -> f32 {
    if agents.len() < 2 { return 0.0; }
    let n = agents.len() as f32;
    let (cx, cy) = agents.values().fold((0.0f32, 0.0f32), |(x, y), a| (x + a.position.x, y + a.position.y));
    let (cx, cy) = (cx / n, cy / n);
    let avg_dist = agents.values().fold(0.0f32, |d, a| {
        let dx = a.position.x - cx;
        let dy = a.position.y - cy;
        d + (dx * dx + dy * dy).sqrt()
    }) / n;
    avg_dist
}

// ============================================================================
// T1: 规模压力测试
// ============================================================================

fn test_scale() {
    println!("\n{}", "═".repeat(70));
    println!("T1: 规模压力测试");
    println!("{}", "═".repeat(70));

    let scales = vec![
        ("100 agents", 100, 500.0, 100),
        ("1K agents", 1_000, 1000.0, 100),
        ("10K agents", 10_000, 2000.0, 50),
        ("50K agents", 50_000, 4000.0, 20),
        ("100K agents", 100_000, 6000.0, 10),
    ];

    println!("\n{:<15} {:>12} {:>12} {:>12} {:>12}", "Scale", "Step Time", "Total Time", "Alignment", "Status");
    println!("{}", "─".repeat(70));

    for (name, n, world, steps) in scales {
        let start = Instant::now();
        let mut engine = create_boids_simulation(n, world);

        let mut step_times = Vec::new();
        for _ in 0..steps {
            let t0 = Instant::now();
            engine.step(0.016);
            step_times.push(t0.elapsed().as_millis());
        }

        let total = start.elapsed();
        let avg_step = step_times.iter().sum::<u128>() as f64 / steps as f64;
        let alignment = compute_alignment(engine.agents());

        // 性能期望：每步 < 100ms for 10K, < 1s for 100K
        let expected_ms = if n <= 10_000 { 100.0 } else { 1000.0 };
        let status = if avg_step < expected_ms { "✅ OK" } else { "⚠️ SLOW" };

        println!("{:<15} {:>10.1}ms {:>10.1}s {:>12.3} {:>12}", 
                 name, avg_step, total.as_secs_f64(), alignment, status);

        // 记录性能问题
        if avg_step > expected_ms * 2.0 {
            record_issue("performance", 
                &format!("平均每步 {:.1}ms，超过预期 {:.0}ms", avg_step, expected_ms),
                if n <= 10_000 { "major" } else { "minor" },
                &format!("{} Boids 模拟", name));
        }

        // 检查涌现是否发生（只在步数足够时检查，避免低步数误报）
        if alignment < 0.1 && steps >= 100 {
            record_issue("emergence",
                &format!("对齐度 {:.3} 过低，涌现未发生", alignment),
                "major",
                &format!("{} Boids 模拟，{} 步", name, steps));
        }
    }
}

// ============================================================================
// T2: 行为组合测试
// ============================================================================

/// 粒子系统：只有速度更新 + 边界，测试基础引擎
fn create_particle_simulation(num_agents: usize, world_size: f32) -> Engine {
    let config = EngineConfig {
        bounds: SpaceBounds::new2(world_size, world_size),
        parallel: true,
        boundary_mode: BoundaryMode::Wrap,
        ..Default::default()
    };
    let mut engine = Engine::new(config);
    engine.add_rule(Box::new(VelocityRule::new(0.016)));

    for i in 0..num_agents {
        let mut agent = Agent::new(AgentId::default());
        agent.rng_state = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
        agent.position = Vector::new2(
            (agent.rng_state % (world_size as u64)) as f32,
            ((agent.rng_state / 1000) % (world_size as u64)) as f32,
        );
        agent.velocity = Vector::new2(
            ((agent.rng_state % 100) as f32 / 100.0 - 0.5) * 4.0,
            (((agent.rng_state / 100) % 100) as f32 / 100.0 - 0.5) * 4.0,
        );
        let _ = engine.spawn_agent(agent);
    }
    engine
}

/// 捕食者-猎物系统：两种 agent 类型
fn create_predator_prey_simulation(num_prey: usize, num_predators: usize, world_size: f32) -> Engine {
    let config = EngineConfig {
        bounds: SpaceBounds::new2(world_size, world_size),
        parallel: true,
        boundary_mode: BoundaryMode::Wrap,
        ..Default::default()
    };
    let mut engine = Engine::new(config);
    engine.add_rule(Box::new(VelocityRule::new(0.016)));

    // 猎物：绿色，随机移动
    for i in 0..num_prey {
        let mut agent = Agent::new(AgentId::default());
        agent.rng_state = (i as u64).wrapping_mul(6364136223846793005);
        agent.position = Vector::new2(
            (agent.rng_state % (world_size as u64)) as f32,
            ((agent.rng_state / 1000) % (world_size as u64)) as f32,
        );
        agent.velocity = Vector::new2(1.0, 0.5);
        agent.set_state("type", 0.0); // 0 = prey
        let _ = engine.spawn_agent(agent);
    }

    // 捕食者：红色，追逐猎物
    for i in 0..num_predators {
        let mut agent = Agent::new(AgentId::default());
        agent.rng_state = ((num_prey + i) as u64).wrapping_mul(6364136223846793005).wrapping_add(12345);
        agent.position = Vector::new2(
            world_size / 2.0 + (agent.rng_state % 100) as f32 / 100.0 * 100.0,
            world_size / 2.0 + ((agent.rng_state / 100) % 100) as f32 / 100.0 * 100.0,
        );
        agent.velocity = Vector::new2(0.8, 0.8);
        agent.set_state("type", 1.0); // 1 = predator
        let _ = engine.spawn_agent(agent);
    }

    engine
}

fn test_behaviors() {
    println!("\n{}", "═".repeat(70));
    println!("T2: 行为组合测试");
    println!("{}", "═".repeat(70));

    // 2.1 Boids 群集
    println!("\n--- 2.1 Boids 群集 ---");
    let mut engine = create_boids_simulation(500, 800.0);
    for _ in 0..200 { engine.step(0.016); }
    let alignment = compute_alignment(engine.agents());
    println!("   200步后对齐度: {:.3} (期望 > 0.3)", alignment);
    if alignment < 0.3 {
        record_issue("emergence", "Boids 对齐度未达预期", "major", "500 agents, 200 steps");
    }

    // 2.2 黏菌网络
    println!("\n--- 2.2 黏菌网络 ---");
    let mut engine = create_slime_simulation(300, 400.0);
    for _ in 0..150 { engine.step(0.016); }
    let field_sum: f64 = engine.fields().values()
        .map(|f| f.grid.iter().map(|&v| v as f64).sum::<f64>())
        .sum();
    println!("   150步后场总量: {:.1} (期望 > 5000)", field_sum);
    if field_sum < 5000.0 {
        record_issue("emergence", "黏菌场积累不足", "major", "300 agents, 150 steps");
    }

    // 2.3 粒子系统
    println!("\n--- 2.3 粒子系统 ---");
    let mut engine = create_particle_simulation(1000, 500.0);
    let start = Instant::now();
    for _ in 0..100 { engine.step(0.016); }
    let elapsed = start.elapsed();
    println!("   100步耗时: {:?}", elapsed);
    
    // 检查粒子是否在边界内
    let out_of_bounds = engine.agents().values()
        .filter(|a| a.position.x < 0.0 || a.position.x > 500.0 || a.position.y < 0.0 || a.position.y > 500.0)
        .count();
    if out_of_bounds > 0 {
        record_issue("boundary", &format!("{} 个粒子超出边界", out_of_bounds), "critical", "粒子系统");
    }

    // 2.4 捕食者-猎物
    println!("\n--- 2.4 捕食者-猎物 ---");
    let mut engine = create_predator_prey_simulation(200, 20, 600.0);
    let start = Instant::now();
    for _ in 0..100 { engine.step(0.016); }
    println!("   100步耗时: {:?}", start.elapsed());
    
    // 检查 agent 数量是否正确
    let prey_count = engine.agents().values().filter(|a| a.state.get("type") == Some(&0.0)).count();
    let pred_count = engine.agents().values().filter(|a| a.state.get("type") == Some(&1.0)).count();
    println!("   猎物: {}, 捕食者: {}", prey_count, pred_count);
    if prey_count != 200 || pred_count != 20 {
        record_issue("agent_count", "agent 数量异常", "major", &format!("期望 200/20, 实际 {}/{}", prey_count, pred_count));
    }
}

// ============================================================================
// T3: 边界条件测试
// ============================================================================

fn test_edge_cases() {
    println!("\n{}", "═".repeat(70));
    println!("T3: 边界条件测试");
    println!("{}", "═".repeat(70));

    // 3.1 空 world
    println!("\n--- 3.1 空 world ---");
    let config = EngineConfig::default();
    let mut engine = Engine::new(config);
    engine.add_rule(Box::new(VelocityRule::new(0.016)));
    
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        for _ in 0..10 { engine.step(0.016); }
    }));
    if result.is_err() {
        record_issue("crash", "空 world 导致崩溃", "critical", "0 agents");
    } else {
        println!("   ✅ 空 world 正常运行");
    }

    // 3.2 单 agent
    println!("\n--- 3.2 单 agent ---");
    let mut engine = create_boids_simulation(1, 100.0);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        for _ in 0..50 { engine.step(0.016); }
    }));
    if result.is_err() {
        record_issue("crash", "单 agent 导致崩溃", "critical", "1 agent");
    } else {
        println!("   ✅ 单 agent 正常运行");
    }

    // 3.3 极端世界尺寸
    println!("\n--- 3.3 极端世界尺寸 ---");
    // 极小世界
    let mut engine = create_boids_simulation(10, 10.0);
    for _ in 0..20 { engine.step(0.016); }
    let out_of_bounds = engine.agents().values()
        .filter(|a| a.position.x < 0.0 || a.position.x > 10.0 || a.position.y < 0.0 || a.position.y > 10.0)
        .count();
    if out_of_bounds > 0 {
        record_issue("boundary", &format!("极小世界: {} agent 超出边界", out_of_bounds), "major", "10x10 world");
    } else {
        println!("   ✅ 极小世界 (10x10) 正常");
    }

    // 3.4 高密度
    println!("\n--- 3.4 高密度 ---");
    let mut engine = create_boids_simulation(1000, 50.0); // 1000 agents in 50x50 = 0.4 agents/unit²
    let start = Instant::now();
    for _ in 0..50 { engine.step(0.016); }
    let elapsed = start.elapsed();
    println!("   高密度 (1000 in 50x50) 50步耗时: {:?}", elapsed);
    if elapsed.as_millis() > 500 {
        record_issue("performance", "高密度场景性能下降", "minor", "1000 agents in 50x50");
    }

    // 3.5 极端速度
    println!("\n--- 3.5 极端速度 ---");
    let config = EngineConfig {
        bounds: SpaceBounds::new2(100.0, 100.0),
        boundary_mode: BoundaryMode::Wrap,
        ..Default::default()
    };
    let mut engine = Engine::new(config);
    engine.add_rule(Box::new(VelocityRule::new(0.016)));
    
    let mut agent = Agent::new(AgentId::default());
    agent.position = Vector::new2(50.0, 50.0);
    agent.velocity = Vector::new2(1000.0, 1000.0); // 极高速度
    let _ = engine.spawn_agent(agent);
    
    for _ in 0..10 { engine.step(0.016); }
    let a = engine.agents().values().next().unwrap();
    println!("   极端速度后位置: ({:.1}, {:.1})", a.position.x, a.position.y);
    // 边界环绕应该保持 agent 在世界内
    if a.position.x < 0.0 || a.position.x > 100.0 || a.position.y < 0.0 || a.position.y > 100.0 {
        record_issue("boundary", "极端速度导致 agent 超出边界", "major", "velocity 1000,1000");
    }

    // 3.6 负坐标
    println!("\n--- 3.6 负坐标测试 ---");
    let config = EngineConfig {
        bounds: SpaceBounds::new2(100.0, 100.0),
        boundary_mode: BoundaryMode::Wrap,
        ..Default::default()
    };
    let mut engine = Engine::new(config);
    
    let mut agent = Agent::new(AgentId::default());
    agent.position = Vector::new2(-50.0, -50.0); // 负坐标
    let _ = engine.spawn_agent(agent);
    
    engine.step(0.016);
    let a = engine.agents().values().next().unwrap();
    println!("   负坐标处理后位置: ({:.1}, {:.1})", a.position.x, a.position.y);

    // 3.7 极端负数环绕测试
    println!("\n--- 3.7 极端负数环绕测试 ---");
    let config = EngineConfig {
        bounds: SpaceBounds::new2(100.0, 100.0),
        boundary_mode: BoundaryMode::Wrap,
        ..Default::default()
    };
    let mut engine = Engine::new(config);

    let mut agent = Agent::new(AgentId::default());
    agent.position = Vector::new2(-999.0, -999.0); // 远超边界的负坐标
    let _ = engine.spawn_agent(agent);

    engine.step(0.016);
    let a = engine.agents().values().next().unwrap();
    println!("   极端负数环绕后位置: ({:.1}, {:.1})", a.position.x, a.position.y);
    if a.position.x < 0.0 || a.position.x >= 100.0 || a.position.y < 0.0 || a.position.y >= 100.0 {
        record_issue("boundary", &format!("极端负数环绕失败，位置 ({:.1}, {:.1})", a.position.x, a.position.y), "major", "position -999,-999");
    }
}

// ============================================================================
// T4: 涌现验证 — 谢林隔离 & BZ 反应
// ============================================================================

fn test_emergence() {
    println!("\n{}", "═".repeat(70));
    println!("T4: 涌现验证 — 谢林隔离 & BZ 化学振荡");
    println!("{}", "═".repeat(70));

    // ── 4.1 谢林隔离模型 ──────────────────────────────────────────────
    //
    // Thomas Schelling (1971, Nobel 2005):
    //   即使每个个体只要求 30% 的邻居是同类（即 70% 可以是异类），
    //   整体也会涌现出几乎完全隔离的居住模式。
    //   这是"微观意图 ≠ 宏观结果"的经典案例。
    //
    println!("\n--- 4.1 谢林隔离模型 (Schelling Segregation) ---");
    println!("   个体容忍度: 30% (即 70% 邻居可以是异类)");

    let world = 200.0;
    let n = 800;
    let tolerance = 0.3; // 只要求 30% 同类邻居

    let mut engine = create_schelling_simulation(n, world, tolerance);

    // 初始隔离度
    let initial_seg = compute_segregation(engine.agents(), 12.0);
    println!("   初始隔离度: {:.3} (0.5=完全混合, 1.0=完全隔离)", initial_seg);

    // 运行 50 步
    let start = Instant::now();
    for _ in 0..50 { engine.step(0.016); }
    let elapsed = start.elapsed();

    let final_seg = compute_segregation(engine.agents(), 12.0);
    let happy_ratio = engine.agents().values()
        .filter(|a| a.get_state("happy") > 0.5)
        .count() as f32 / engine.agent_count() as f32;

    println!("   50步后隔离度: {:.3}", final_seg);
    println!("   满意率: {:.1}%", happy_ratio * 100.0);
    println!("   耗时: {:?}", elapsed);

    // 核心断言：隔离度应显著上升
    let segregation_increase = final_seg - initial_seg;
    println!("   隔离度增幅: +{:.3}", segregation_increase);

    if final_seg < 0.55 {
        record_issue("emergence",
            &format!("谢林隔离度 {:.3} 过低，隔离涌现未发生 (期望 > 0.55)", final_seg),
            "major",
            &format!("{} agents, tolerance={}", n, tolerance));
    }

    // ── 4.2 BZ 反应 (Belousov-Zhabotinsky) ───────────────────────────
    //
    // 化学振荡波：在均匀的化学场中，微小的随机扰动激发出
    // 螺旋波和同心环波纹——从无序到有序的壮丽涌现。
    // FitzHugh-Nagumo 简化模型:
    //   u' = a·u - u³ - v + D·∇²u      (激活子)
    //   v' = b·u - c·v                   (抑制子)
    //
    println!("\n--- 4.2 BZ 化学振荡波 (Belousov-Zhabotinsky) ---");
    println!("   FitzHugh-Nagumo 激发介质模型");

    let grid = 40; // 40×40 = 1600 agents
    let world_size = 200.0;

    let mut engine = create_bz_reaction_simulation(grid, world_size);

    // 初始状态：几乎均匀 (只有中心小区域被激发)
    let initial_variance = compute_spatial_variance(engine.agents());
    let initial_excitation = compute_excitation_ratio(engine.agents());
    println!("   初始空间变异度: {:.4}", initial_variance);
    println!("   初始激发比例: {:.1}%", initial_excitation * 100.0);

    // 运行 200 步
    let start = Instant::now();
    for _ in 0..200 { engine.step(0.016); }
    let elapsed = start.elapsed();

    let final_variance = compute_spatial_variance(engine.agents());
    let final_excitation = compute_excitation_ratio(engine.agents());

    println!("   200步后空间变异度: {:.4}", final_variance);
    println!("   200步后激发比例: {:.1}%", final_excitation * 100.0);
    println!("   耗时: {:?}", elapsed);

    // 核心断言：空间变异度应显著增长（波纹形成）
    let variance_ratio = final_variance / (initial_variance + 0.0001);
    println!("   变异度增长倍数: {:.1}x", variance_ratio);

    if variance_ratio < 2.0 {
        record_issue("emergence",
            &format!("BZ 反应变异度仅增长 {:.1}x，波纹涌现未发生 (期望 > 2.0x)", variance_ratio),
            "major",
            &format!("{}×{} grid, 200 steps", grid, grid));
    }

    // 检查是否有持续振荡（激发比例应在合理范围内）
    if final_excitation < 0.01 || final_excitation > 0.9 {
        record_issue("emergence",
            &format!("BZ 激发比例 {:.1}% 异常，振荡可能失效", final_excitation * 100.0),
            "minor",
            &format!("{}×{} grid", grid, grid));
    }

    // ── 4.3 低容忍度对照实验 ─────────────────────────────────────────
    //
    // 如果容忍度设为 0.0（完全不容忍异类），隔离应该更极端。
    // 如果容忍度设为 0.5（50%同类就够了），隔离应该较轻。
    // 这验证了 Schelling 的核心洞见：即使温和偏好也产生强隔离。
    //
    println!("\n--- 4.3 谢林对照实验 (tolerance=0.5 vs 0.3 vs 0.1) ---");
    for &tol in &[0.5, 0.3, 0.1] {
        let mut eng = create_schelling_simulation(n, world, tol);
        let init = compute_segregation(eng.agents(), 12.0);
        for _ in 0..50 { eng.step(0.016); }
        let fin = compute_segregation(eng.agents(), 12.0);
        println!("   tolerance={:.1}: 隔离度 {:.3} → {:.3} (增幅 +{:.3})",
                 tol, init, fin, fin - init);
    }
}

// ============================================================================
// Main
// ============================================================================

fn main() {
    println!("╔════════════════════════════════════════════════════════════╗");
    println!("║        EMERGENCE 系统综合测试套件                          ║");
    println!("╚════════════════════════════════════════════════════════════╝");

    test_scale();
    test_behaviors();
    test_edge_cases();
    test_emergence();
    
    print_issues();
}
