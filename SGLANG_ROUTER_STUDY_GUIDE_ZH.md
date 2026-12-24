# SGLang Router & KV Indexer 架构与背景深度指南

> 本文档在 SGLang 官方 [sgl-router/ARCHITECTURE.md](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/ARCHITECTURE.md) 与 [sgl-kv-indexer/README.md](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/sgl-kv-indexer/README.md) 的基础上，用中文讲清 SGLang 路由与 KV 索引的背景原理，并重点**补充官方文档中缺失的底层 Rust 实现细节与性能瓶颈**。
>
> 本地仓库路径：[sglang](file:///usr/local/google/home/warrenzhu/github/sglang)（Rust 路由核心在 [sgl-router](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router) 与 [rust/](file:///usr/local/google/home/warrenzhu/github/sglang/rust)）

---

## 1. SGLang 的核心标签与 Router 要解决什么问题？

SGLang（40k+ ★）能成为当前最火的 LLM 推理框架之一，靠的是三板斧：
1. **RadixAttention（基数树前缀复用）**：引擎内部把所有请求的 KV Cache 组织成一棵 **Radix Tree（前缀树）**，天然支持多轮对话、System Prompt、Few-Shot、Tree-of-Thought 的自动前缀共享。
2. **HiCache（分层 KV Cache）**：把 Radix Tree 里的冷 KV Cache 从 **L1（GPU HBM）** 异步卸载到 **L2（本机 Host DRAM）** 和 **L3（外部共享存储，如 Mooncake / SSD）**，需要时再异步预取回来。
3. **P/D 分离 + Rust `sgl-router`（集群路由层）**：单机 RadixAttention 再强，到了多机集群也面临和 Dynamo 一样的问题——**请求打偏了就白算**。所以 SGLang 用纯 Rust 写了高性能网关 **`sgl-router`** 和独立元数据服务 **`sgl-kv-indexer`**，把集群级的请求分发、桶路由（Bucket）、缓存感知、会话粘性、P/D 协调全包下来。

---

## 2. `sgl-router` 核心设计（基于官方 `ARCHITECTURE.md` 提炼）

### 2.1 分层概念：Bucket（桶） → Engine Group（引擎组） → Worker
SGLang Router 把后端引擎按**上下文长度 SLO** 划分成多个 **Bucket**（例如 `short` 桶处理 ≤4K 输入、追求 300ms TTFT；`long` 桶处理 128K 长上下文）：
- 每个 Bucket 里可以是**统一引擎组**（同时做 Prefill + Decode），也可以是 **P/D 分离组**（Prefill 组 + Decode 组，Prefill 算完后直接把 KV 传给 Decode）。
- 请求进来先按长度匹配最紧凑的 Bucket；如果该桶所有 Worker 都触发准入上限（Admission Reject），就降级尝试下一个更大的 Bucket；全拒才返回 `503`。

### 2.2 请求路由生命周期与三种策略

```mermaid
flowchart TD
    Req["用户请求 (OpenAI / Anthropic API)"] --> Pre["预处理: 模板渲染 + Tokenize"]
    Pre --> Bkt["1. 按上下文长度选择 Bucket"]
    Bkt --> Adm["2. Admission 准入过滤<br/>(max_kv_usage / max_waiting / max_inflight)"]
    Adm --> Pol{"3. 路由策略选 Worker"}
    Pol -->|"power_of_two<br/>(默认 / Decode 组)"| P2["随机抽样 2 台健康 Worker<br/>按负载向量选更轻的那台"]
    Pol -->|"cache_aware<br/>(Prefill / 统一组)"| CA["查本地树或外部 sgl-kv-indexer<br/>找出最佳前缀持有者 A"]
    Pol -->|"session_aware<br/>(多轮 Agent)"| SA["查 Session 绑定表<br/>找出绑定 Worker A"]
    CA --> Mode{"prefer 还是 balanced?"}
    SA --> Mode
    Mode -->|"prefer"| UseA["只要 A 通过准入就用 A"]
    Mode -->|"balanced"| Bal["抽一台普通 Worker B 对比:<br/>仅当 load(A) > factor*load(B)<br/>且差值 > gap 时才切到 B"]
    P2 --> Fwd["4. 转发请求 (P/D 协调 + 流式输出/Tool 解析)"]
    UseA --> Fwd
    Bal --> Fwd
```

- **负载向量（Load Vector）比较顺序**（非常讲究！）：
  - **Prefill / Unified 引擎**：预估 Prefill 排队时间 → 等待中的未缓存 token 数 → 等待请求数 → 运行中请求数 → Router 在途请求数。
  - **Decode 引擎**：等待请求数 → 运行中请求数 → KV 显存利用率。
- **`balanced` 模式的核心防倾斜公式**：
  $$\text{switch to B} \iff \text{load}(A) > \text{load\_factor} \times \text{load}(B) \;\land\; \text{load}(A) - \text{load}(B) > \text{load\_gap}$$
  默认 `load_factor = 2`，`load_gap = 1024 tokens`（或 4 个请求）。这样既保留了绝大部分缓存命中，又防止热点前缀把单台 Worker 打死。

---

## 3. 官方 `ARCHITECTURE.md` 里没写透的底层细节（我们读代码补齐）

你让我看看 SGLang 官方文档有没有可以补充的地方——读完 `sgl-router/ARCHITECTURE.md` 和代码后，发现官方文档**偏向运维配置视角**，以下 **4 块核心底层架构**在主架构文档里几乎没展开，但却是写 PR 和面试最值钱的地方：

### 补充 1：Rust 仓库的真实代码布局
SGLang 的 Rust 代码其实分在两个目录：
- [sgl-router/](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router)：网关主 crate（路由策略、Bucket、Admission、Prometheus 监控、Benchmark），以及内嵌的独立子 crate **[sgl-kv-indexer](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/sgl-kv-indexer)**。
- [rust/](file:///usr/local/google/home/warrenzhu/github/sglang/rust)：更底层的公共 Rust 组件，包括 **`sglang-radix-tree`**（前缀树核心）、`sglang-processor`、`sglang-mm`（多模态）、`sglang-bench`。

### 补充 2：`sgl-kv-indexer` 的异步事件采集链路与软状态模型
官方文档只一笔带过“可选外部 KV Indexer”，实际链路是：
```text
SGLang Worker ──(ZMQ PUB: BlockStored/Removed/Cleared)──> kv-indexer-bridge ──(gRPC 批量切分 ≤16384 hashes)──> kv-indexer-server (纯内存软状态)
```
- **LoRA 隔离**：`kv-indexer-bridge` 会把 `tokens + lora_name + cache_salt` 组合成外部查找 Key，保证卸载一个 LoRA 不会误删别的适配器缓存。
- **软状态契约（Soft State）**：当前 `kv-indexer-server` 是单实例进程内纯内存索引——没有持久化、没有副本同步、没有 Worker 心跳 TTL、也没有断线重放（所以社区正在提 `#54705` 快照恢复与 `#45189` 编排层）。

### 补充 3：混合架构模型的 Component Mask（FULL / SWA / MAMBA）
现代大模型（如 Gemma / DeepSeek / Qwen 混合注意力、Mamba-Transformer 混合架构）不再只有单一的全注意力 KV Cache！`sgl-kv-indexer` 给每个 `(worker, tier, block)` 存了一个**位掩码（Component Mask）**：
- `FULL = 1`（标准全注意力 KV）
- `SWA = 2`（Sliding Window Attention 滑动窗口 KV）
- `MAMBA = 4`（状态空间模型状态）
- 只有纯 `FULL` 或老版本 Worker 能走快速匹配路径；只要包含 `SWA` 或 `MAMBA`，查询就会进入全量组件校验慢路径——这正是下面 `#52575` 性能雪崩的直接导火索！

### 补充 4：当前的致命并发瓶颈（Issue `#52575`）
`InMemoryKvIndexerBackend`（[memory_backend.rs](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/sgl-kv-indexer/src/memory_backend.rs)）把全部索引状态塞在**同一把 `std::sync::RwLock`** 后面：
- 一次 `do_match_prefix` 前缀查询在 Tonic 异步 handler 里**同步拿住 read guard 跑完整个扫描**（最多 16,384 个 hash × 128 台 Worker，耗时 **44ms**，且占死 Tokio 工作线程、不 yield）；
- 同时默认允许 32 个并发查询在飞（`DEFAULT_PREFIX_QUERY_MAX_INFLIGHT = 32`），导致唯一的写路径 `apply`（消费引擎 KV 事件）被严重饿死：
  - 空闲时 `apply`：**36,500 ~ 44,800 ops/s**（p50 = **0.02 ms**）
  - 32 并发扫描时 `apply`：**暴跌到 18 ops/s**（p50 = **50.2 ms**，吞吐崩塌 **2,200 倍**！）
- 一旦 `apply` 饿死，Indexer 里的缓存视图迅速过时，整个集群的 `cache_aware` 路由静默退化成盲选。

---

## 4. `sgl-router` vs `ai-dynamo` 对比（为什么两者能联动讲故事？）

| 维度 | **NVIDIA Dynamo (`lib/router`)** | **SGLang (`sgl-router` + `sgl-kv-indexer`)** |
| :--- | :--- | :--- |
| **架构定位** | 跨引擎编排框架（同时管 vLLM / SGLang / TRT-LLM），13 个精细拆分的纯 Rust Crate | SGLang 原生高性能网关，聚焦低延迟 Bucket + Affinity + 独立 KV Indexer |
| **KV 索引并发模型** | 演进了压缩 Radix Tree + `BranchShardedIndexer` 分片并发 + 后台维护线程 | 目前 `sgl-kv-indexer` 还是单 `std::sync::RwLock`（非常早期的原型阶段，优化空间巨大！） |
| **多 Router 副本同步** | 原生支持 ZMQ/NATS 状态同步与 Slot Tracker 复制 | 目前单实例软状态，正在往分布式编排（`#45189`）演进 |
| **无 GPU 测试友好度** | ⭐⭐⭐⭐⭐（自带完整 `dynamo-mocker` 仿真集群） | ⭐⭐⭐⭐（`sgl-kv-indexer` 和 `sgl-router` 单元测试 + 压测完全纯 CPU，但跨到 HiCache 引擎侧需要 GPU） |

---

## 5. SGLang 纯 Rust 侧高价值候选 Issue

1. **`#52575`（`sgl-kv-indexer` 单 `RwLock` 写饥饿，吞吐崩塌 2,200×）**：
   - **状态**：社区已提供完整纯 CPU `--release` 复现 Harness；目前在等 PR `#46995`（给 `memory_backend.rs` 加 shared DRAM pool）合入或关闭以避免代码冲突，同时需要向 `CODEOWNERS` 确认“分块释放锁（per-block snapshot）” vs “读写锁域分离/分片并发映射（类似 `DashMap` / RCU）”的架构取舍。
   - **适合你的打法**：非常契合你的 `Rudis` 并发功底！可以先关注 `#46995` 进度，甚至提前设计一个零快照撕裂（如 `ArcSwap` / 分片索引 / `spawn_blocking`）的方案。
2. **`#57723`（`KV-preserving drain`：Worker 优雅下线前保活迁移会话 KV）**：
   - 还没看到完整合并的 PR；其中 Router 侧的 Drain 调度、按负载+剩余内存分散挑目标 Worker、原子改写 `SessionAwarePolicy` 绑定表，完全是纯 Rust 逻辑。
3. **`#53570` / `#53066`**：`sgl-router` K8s EndpointSlice 动态 P/D 角色发现与 Headless Service DNS 发现（偏工程控制面，纯 Rust）。
