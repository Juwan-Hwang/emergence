# Emergence - 可组合涌现研究系统

> 一个高性能、可组合的涌现现象模拟引擎，支持 >100 万个体的实时模拟。

## 🚀 特性

- **43 个行为原子** - 无状态、可组合的操作单元
- **双缓冲引擎** - 消除并行执行顺序偏差
- **GPU 加速** - wgpu compute shaders 实现 >1M 个体模拟
- **空间索引** - Uniform Grid 实现 O(N) 邻居查询
- **动态 Shader 生成** - 运行时 WGSL 编译解决动态编排问题
- **WebAssembly 支持** - 浏览器中运行，支持 WebGPU

## 📁 项目结构

```
emergence/
├── Cargo.toml              # 项目配置
├── src/
│   ├── lib.rs              # 库入口
│   ├── main.rs             # 可执行入口
│   ├── core/
│   │   └── mod.rs          # 核心数据结构 (Vector, Agent, Field, Link)
│   ├── spatial/
│   │   └── mod.rs          # 空间索引层 (Uniform Grid, Spatial Hash)
│   ├── engine/
│   │   └── mod.rs          # 双缓冲引擎
│   ├── atoms/
│   │   └── mod.rs          # 43 个行为原子
│   ├── orchestration/
│   │   └── mod.rs          # WGSL 动态生成器
│   └── gpu/
│       └── mod.rs          # GPU 计算层
└── benches/
    └── engine_bench.rs     # 性能基准
```

## 🏗️ 架构

```
┌─────────────────────────────────────────────────────────────┐
│  可视化层 (egui / WebAssembly + WebGPU/WebGL)              │
├─────────────────────────────────────────────────────────────┤
│  编排层 (DSL 解析器 => 动态 WGSL 代码生成器)                 │
├─────────────────────────────────────────────────────────────┤
│  模拟引擎 (双缓冲 + GPU Compute Shader / Rayon)             │
├─────────────────────────────────────────────────────────────┤
│  空间索引层 (GPU Uniform Grid / Spatial Hash)              │
├─────────────────────────────────────────────────────────────┤
│  数据层 (Field 网格 + Agent SoA 显存/内存)                   │
└─────────────────────────────────────────────────────────────┘
```

## 🔧 关键技术决策

### 挑战 1：动态编排 vs GPU 静态编译

**解决方案**：运行时 WGSL 生成
- 用户调整原子组合时，CPU 端动态拼接 WGSL 代码
- wgpu 实时编译（毫秒级）
- 缓存已编译的 pipeline

### 挑战 2：O(N²) 邻居查询瓶颈

**解决方案**：GPU Uniform Grid
- 每帧构建空间哈希网格
- NEIGHBORS 只查询周围 3×3 格元
- 复杂度降至 O(N)

### 挑战 3：场并发写入原子性

**解决方案**：私有 Deposit Buffer
- 每个个体写入私有缓冲区
- 帧末单独合并着色器归并到场格点
- 避免 atomicAdd 的精度和性能问题

### 挑战 4：随机数可重现性

**解决方案**：每 Agent 独立 RNG 状态
- 使用 PCG/xoshiro 算法
- 状态作为 Agent 内部状态的一部分
- 相同种子 → 相同序列

## 📦 依赖

```toml
[dependencies]
wgpu = "0.20"           # GPU 计算
nalgebra = "0.33"       # 线性代数
rayon = "1.10"          # CPU 并行
slotmap = "1.0"         # 稳定 ID 存储
rand_xoshiro = "0.7"    # 可重现随机数
egui = "0.28"           # 可视化
```

## 🏃 快速开始

```rust
use emergence::prelude::*;

// 创建引擎
let config = EngineConfig {
    bounds: SpaceBounds::new2(1000.0, 1000.0),
    max_agents: 100_000,
    ..Default::default()
};
let mut engine = Engine::new(config);

// 生成个体
for i in 0..10_000 {
    let mut agent = Agent::new(AgentId::default());
    agent.position = Vector::new2(i as f32 % 1000.0, (i / 1000) as f32);
    engine.spawn_agent(agent);
}

// 运行模拟
engine.run(100, 0.016);
```

## 🧪 行为原子示例

### Boids 内聚行为

```rust
use emergence::atoms::*;

// 5 行代码实现 Boids 内聚
let neighbors = neighbors(&ctx, 15.0);
let vectors: Vec<Vector> = neighbors.iter()
    .map(|&id| vector_to(&pos, &all_agents[id].position))
    .collect();
let avg = sum_vectors(&vectors);
let cohesion = scale(avg, 0.05);
update_position(&mut agent, &cohesion, &bounds, true);
```

### 布朗运动 + 场交互

```rust
// 随机步长
let noise = Vector::new2(
    random(&mut agent, -1.0, 1.0),
    random(&mut agent, -1.0, 1.0),
);

// 沿梯度方向
let grad = gradient(&field, &pos, 1.0);
let move_dir = sum_vectors(&[noise, scale(grad, 2.0)]);
update_position(&mut agent, &move_dir, &bounds, true);

// 沉积化学物质
deposit(&mut field, &pos, 0.5);
```

## 📊 性能目标

| 规模 | 目标 FPS | 实现方式 |
|------|----------|----------|
| 10K | 60+ | CPU (rayon) |
| 100K | 60+ | GPU (wgpu) |
| 1M+ | 30+ | GPU + 空间索引 |

## 🔬 测试

```bash
# 运行单元测试
cargo test

# 运行性能基准
cargo bench
```

## 📄 许可证

MIT License

## 🙏 致谢

设计灵感来源于：
- [Boids](http://www.red3d.com/cwr/boids/) - Craig Reynolds
- [Physarum](https://www.sagejenson.com/physarum) - Sage Jenson
- [wgpu](https://wgpu.rs/) - Rust GPU 工作组
