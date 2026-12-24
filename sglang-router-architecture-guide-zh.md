# 深入 SGLang Rust 路由与 KV Indexer：从 Bucket SLO、混合模型掩码到单 `RwLock` 写饥饿根治

> **阅读定位与前置说明**：你本地 [oss-study/blogs/sglang/05-cache-aware-router-and-tradeoffs.md](file:///usr/local/google/home/warrenzhu/github/oss-study/blogs/sglang/05-cache-aware-router-and-tradeoffs.md) 已经把 SGLang 引擎与早期缓存路由讲得很清楚了；本文是面向 **2026 年底最新 SGLang 主仓 Rust 控制面**（[sgl-router](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router) + [sgl-kv-indexer](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/sgl-kv-indexer) + [rust/sglang-radix-tree](file:///usr/local/google/home/warrenzhu/github/sglang/rust)）的深度源码级长文。
>
> 我们会把官方 `ARCHITECTURE.md` 里一笔带过、但新人最容易一头雾水的核心概念——**Load Vector、Bucket SLO、LoRA `cache_salt`、Hybrid SWA/Mamba `Component Mask`、HiCache L1/L2/L3、Soft-State 契约、PD 交接故障模式，以及 `#52575` 单 `RwLock` 吞吐崩塌 2,200 倍的 Rust 并发根因与演进方案**——全部配具体算例、从第一性原理彻底讲透。

---

## 一、三组件全景图：SGLang 的 Rust 代码到底长什么样？

很多新人刚克隆 `sgl-project/sglang` 会懵：为什么有 `sgl-router/` 又有 `rust/`？其实 SGLang 把集群控制面按职责分成了三块纯 Rust 资产：

1. **`sgl-router/`（高性能集群网关与策略执行器）**：
   - 负责 HTTP/OpenAI/Anthropic 协议接入、Tokenizer 预处理、Bucket 分桶、Admission 准入控制、路由策略（`power_of_two` / `cache_aware` / `session_aware`）、P/D 分离协调、重试与健康检查。
2. **`sgl-router/sgl-kv-indexer/`（独立的全局 KV 元数据服务）**：
   - 拆成两个二进制：**`kv-indexer-bridge`**（旁挂在引擎侧采集 ZMQ 事件并做批量/LoRA 转换）和 **`kv-indexer-server`**（中心内存索引服务，接收 gRPC 批量更新并回答路由器的前缀查询）。
3. **`rust/`（底层共享基础库）**：
   - 包含 `sglang-radix-tree`（底层压缩前缀树）、`sglang-processor`、`sglang-mm`（多模态）、`sglang-bench`。

```mermaid
flowchart LR
    Client["用户请求<br/>(OpenAI / Anthropic)"] --> Router["sgl-router (Rust 网关)<br/>1. Tokenize 2. Bucket 3. Admission<br/>4. Policy (power_of_two / cache / session)"]
    Router -->|"gRPC 前缀匹配查询"| Server["kv-indexer-server<br/>(进程内软状态索引)<br/>当前瓶颈: 单 RwLock (#52575)"]
    Router -->|"转发请求 / P-D 协调"| W1["SGLang Worker 1<br/>(RadixCache + HiCache)"]
    Router -->|"转发请求 / P-D 协调"| W2["SGLang Worker N<br/>(RadixCache + HiCache)"]
    W1 -->|"ZMQ PUB (非阻塞)<br/>BlockStored / Removed / Cleared"| Bridge["kv-indexer-bridge<br/>(批量切分 ≤16384 hashes<br/>+ LoRA cache_salt 映射)"]
    W2 -->|"ZMQ PUB"| Bridge
    Bridge -->|"gRPC 批量上报"| Server
```

---

## 二、路由策略家族与两大调度哲学：`prefer` vs. `balanced`

### 1. 三种策略各自解决什么问题？
在 `sgl-router` 里，不同引擎组可以配不同策略：
- **`power_of_two`（二选一取轻载，默认策略 / Decode 组主力）**：
  - 每次随机挑 2 台通过准入的 Worker，比较负载向量选更轻的那台。
  - **为什么不遍历全集群找最轻的？** 分布式经典理论（Power of Two Random Choices）：$O(1)$ 开销、不需要全局同步、且在多 Router 并发时天然抗“羊群效应”（避免所有 Router 同时把流量砸向同一台全集群最闲的机器）。缺点是完全不看缓存，所以主要用在 **Decode 组**或无前缀复用的短任务。
- **`cache_aware`（缓存感知，仅用于 Prefill / Unified 组）**：
  - 查本地近似树或外部 `sgl-kv-indexer`，先按命中门槛过滤（默认至少命中 `1024 tokens` 且占 Prompt ≥ `20%`），选出最佳前缀持有者 **A**；再根据当前模式决定是死磕 A 还是溢出分流给普通节点 **B**。
- **`session_aware`（会话粘性，Prefill 和 Decode 组都可用）**：
  - 根据请求头（如 `x-session-id`）直接把同一会话的多轮请求粘在绑定 Worker **A** 上。适合 Agent 工具调用循环——即使两轮之间隔了 30 秒，只要绑定还在、节点没过载，就能持续吃满该会话的局部缓存与状态。

### 2. `prefer` vs. `balanced`：两种截然不同的工程权衡
拿到首选节点 **A**（最佳缓存命中者或 Session 绑定者）和备选普通节点 **B**（由 `power_of_two` 抽出来的轻载节点）后，SGLang 提供两种模式：
- **`prefer`（默认，亲和优先）**：只要 A 没撞到硬准入上限（如 `max_waiting_requests` / `max_kv_usage`），无脑发给 A。
  - *特点*：P50 TTFT 最低、总算力最省，但在 80% 请求共享同一热点 System Prompt 时，A 排队变长，**P99 尾延迟容易抬头**。
- **`balanced`（均衡优先，防热点雪崩）**：同时看 A 和 B 的负载，只有当 A **明显比 B 忙得多**时才切去 B：
  $$\text{切去 B} \iff \text{load}(A) > \text{load\_factor} \times \text{load}(B) \;\land\; \text{load}(A) - \text{load}(B) > \text{load\_gap}$$
  - 默认 `load_factor = 2`，`load_gap = 1024 tokens`（按 `prefill_tokens` 算）或 `4 requests`（按 `running_requests` 算）。
  - **优雅的自愈效应**：一旦热点把 A 挤过阈值，溢出请求切给 B；B 算完第一条后自己也缓存了这份热门前缀，下一秒事件上报后，整个集群自动完成**热前缀的弹性多副本扩散**！

---

## 三、进阶调度核心：Load Vector、Buckets 与 SLO Routing

### 1. 为什么“活跃请求数”是失真指标？——`Load Vector`（多维负载向量）
1 个 32K Prompt 的 Prefill 请求 vs. 1 个只剩 10 个 Token 的 Decode 请求，请求数都是 `1`，但算力差两个数量级。所以 `sgl-router` 比较两台 Worker 谁更轻时，不是看单一数字，而是**按字典序逐字段比较负载向量**：
- **Unified / Prefill 引擎比较顺序**：① 预估 Prefill 排队时间 → ② 等待中的未缓存 Token 总数 → ③ 等待请求数 → ④ 运行请求数 → ⑤ Router 在途请求数。
- **Decode 引擎比较顺序**：① 等待请求数 → ② 运行请求数 → ③ KV 显存占用率。

### 2. `Buckets`（分桶隔离）与 `SLO Routing`（追求 Goodput）
在真实线上业务里，4K 短问答（要求 TTFT ≤ 300ms）和 128K 长文档分析（能容忍 5s 首字）如果混在同一组 GPU 里，长文档（Elephant）会瞬间把短问答（Mouse）的批处理周期拖爆。

`sgl-router` 引入了 **Bucket（桶）配置**（`--bucket-config buckets.json`）：
- 按 `max_input_tokens` / `max_context_tokens` 和目标 `ttft_ms` 把后端划成 `short` 桶和 `long` 桶；
- 短请求优先尝试 `short` 桶（保证低 TTFT）；如果 `short` 桶全员触发准入上限，自动溢出借用 `long` 桶的算力；长请求则直接路由去 `long` 桶，绝不污染短桶！
- **SLO Routing 的反直觉算例（为什么 Goodput ≠ 盲追缓存命中）**：
  - 假设业务 SLO 为 `TTFT ≤ 500ms, ITL ≤ 50ms`。
  - Worker A 命中 90% 前缀，新请求预计 TTFT = **100ms**，但接入后该卡存量 40 个 Decode 请求的 ITL 会从 48ms 恶化到 **55ms（全员违约！）**。
  - Worker B 命中 0%，新请求预计 TTFT = **350ms**，存量 Decode ITL 保持 **30ms（全员达标！）**。
  - 传统缓存路由必选 A，而追求 **Goodput（双达标请求占比）** 的 SLO 路由器会果断选 B！

---

## 四、新人最容易一头雾水的 3 个硬核领域抽象

读 `sgl-kv-indexer` 源码时，几乎每个非模型算法出身的系统工程师都会卡在下面这三个概念上——我们用大白话一次讲穿：

### 4.1 LoRA `cache_salt`：为什么相同 Token 必须“加盐”隔离？
**LoRA（Low-Rank Adaptation）** 允许同一台 GPU 在共享基础大模型权重 $W_0$ 的前提下，同时服务几十个不同客户微调出来的轻量化适配器 $\Delta W = A \cdot B$。
- **物理事实**：虽然底座模型一样、用户输入的文字 Token 也完全一样，但因为叠加了不同的 $\Delta W$，算出来的 K/V 数值**完全不同**！
- **解法（【Redis 类比】：多租户 Key 前缀 `{lora_id}:key`）**：`kv-indexer-bridge` 在上报块时，把 `tokens + lora_name + cache_salt` 混在一起生成外部查找 Key。这样既从数据结构层面杜绝了跨租户/跨 LoRA 的缓存投毒（数据泄露或胡言乱语），又保证卸载某个 LoRA 适配器时不会误删别的适配器的缓存，还能把同 LoRA 流量聚到同一批 Worker 复用 GPU 里的 LoRA 权重池。

### 4.2 Hybrid SWA / Mamba `Component Mask`（混合模型状态掩码）
老一代纯 Transformer 模型（Llama-2/3）每层都是标准全注意力（Full Attention），KV Cache 像磁带一样线性连续，从任意块截断都能接着算。但 2025–2026 年的新一代混合架构模型（如 Gemma-2/3、Jamba、DeepSeek/Qwen 混合注意力、Nemotron-H）在同一网络里混排了 **3 种完全不同的层**：
1. **Full Attention 层（`COMPONENT_FULL = 1`）**：全历史 KV，任意块边界都可截断复用。
2. **SWA（Sliding Window Attention，滑动窗口注意力，`COMPONENT_SWA = 2`）**：每层只保留最近 $W$ 个 Token 的 KV，滑出窗口的旧块会被引擎主动扔掉。
3. **Mamba / SSM / Linear Attention（状态空间模型，`COMPONENT_MAMBA = 4`）**：它根本没有逐 Token 的 KV 列表，而是一个固定大小的**循环隐藏状态（Recurrent State）**，只能在引擎专门打过快照的 **Checkpoint 块位置**恢复，**绝对不能从任意中间位置截断回退**！

**手算一个例子，你就瞬间明白 `Component Mask` 的威力**：
> 假设某 Full+Mamba 混合模型要求完整组件掩码为 `0b101`（`FULL | MAMBA`）。
> Worker A 上某段 100 块的前缀，每一块都有 Full KV（`0b001`），但 Mamba 状态只在第 **32、64、96** 块打了检查点（`0b101`）。
> 现在来了一条 80 块的匹配请求：虽然前 80 块都有 Full KV，但第 80 块缺 Mamba 状态，根本接不上！`sgl-kv-indexer` 必须沿前缀回退到最近一个满足全掩码的祖先块——**有效可复用长度只能算 64 块，绝不能算 80 块**！
>
> 正是因为 SWA/Mamba 需要逐块校验位掩码，`memory_backend.rs` 无法走纯 `FULL` 模型的快速路径，被迫进入全量慢路径扫描——这也直接引爆了下面要讲的 `#52575` 锁饥饿灾难！

### 4.3 `HiCache` L1 / L2 / L3：当缓存脱离单机，路由规则怎么变？
SGLang 的 **HiCache** 把单机 RadixCache 扩展成了三级存储（【Redis 类比】：内存 → 本地 NVMe → 远端共享存储）：
- **L1（GPU HBM）**：最快、零拷贝，但容量最小。
- **L2（本机 Host DRAM）**：通过 PCIe 异步卸载/回填，拉回比重新 Prefill 快得多。
- **L3（分布式共享存储，如 Mooncake Store / 3FS / NVMe-oF）**：**跨节点全局共享**！
- **对路由的颠覆**：当某段前缀命中在 L1/L2 时，它绑定在某台物理 Worker 上，Router 必须“把请求送去数据所在处”；但一旦命中在**跨机共享的 L3**，所有 Worker 都能直接从 L3 拉取 KV，Router 就可以放心地把请求派给**全集群最空闲的 Worker**，从架构根源打破“缓存亲和 vs. 负载均衡”的两难！

---

## 五、事件管线、Soft-State 契约与 PD 交接边界

### 1. 为什么是 `ZMQ PUB -> kv-indexer-bridge -> gRPC server` 三段式？
- **引擎侧用 `ZMQ PUB`**：GPU 推理主循环对毫秒级抖动零容忍，本地 ZMQ PUB 发射极轻量且非阻塞，慢消费者绝不会反压拖死 GPU。
- **`kv-indexer-bridge`**：旁挂进程，负责吸收 ZMQ 事件流、按每批 ≤16,384 hashes / ≤256 actions 切分打包、处理 LoRA 映射，再经 gRPC 发给中心 `kv-indexer-server`。

### 2. Soft-State（软状态）契约（【Redis 工程师秒懂】）
打开 [sgl-kv-indexer/README.md](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/sgl-kv-indexer/README.md) 会看到一句非常诚实的声明：当前 `kv-indexer-server` 是**单实例纯内存软状态**——无持久化、无副本同步、重启即清空、不检测 Worker 宕机、不重放断线事件。
- **为什么敢这么设计？** 因为 KV Indexer 只是**路由建议（Advisory Hint）**，真正的 Truth Source 永远在 GPU 显存页表里：
  - **假阳性（以为有，实际已被淘汰）**：顶多退化为本地重新 Prefill，**结果 100% 正确**；
  - **假阴性（实际有，索引漏记）**：顶多少赚一次缓存命中，**正确性零受损**。
- 当然，要上大规模高可用生产，未来仍需要补齐 Snapshot + Event Replay（如 Issue `#54705`）和 Worker Incarnation 防僵尸机制。

### 3. PD Disaggregation Handoff（预填充-解码分离交接）的 3 个边界故障
`sgl-router` 协调一次 PD 分离请求分三步：① 分别选 P 节点（看缓存/TTFT）和 D 节点（看显存/ITL）；② 生成 Bootstrap 握手元信息同时下发两端，D 节点先在 `DecodePreallocQueue` 预占显存页；③ P 算完 Prefill（甚至边命中边 **Early Send**）经 Mooncake / NIXL GPUDirect RDMA 把 KV 直推给 D，D 接管后续流式吐字。
必须注意的 3 个工程边界：
1. **D 端显存预留死锁**：大量长请求同时在 D 端预占位但等 P 端传输，可能把 D 显存占满互等死锁（必须配预留超时释放与准入上限）。
2. **故障重试边界**：P 节点挂了或传输中途失败时，因为还没给客户端发任何吐字，Router 可以无感重试并通知 D 释放预留显存；一旦 D 开始流式吐字后挂了，只能向客户端报流中断并熔断该 D 节点。
3. **双边账本解耦**：P 的算力负载在 Prefill 结束时释放，D 的显存负载要持续到整个流式输出结束。

---

## 六、Rust 并发深水区：`#52575` 单 `RwLock` 写饥饿根因与四大演进方案

如果你准备给 SGLang 提一个能当面试压轴故事的硬核 Rust PR，[memory_backend.rs](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/sgl-kv-indexer/src/memory_backend.rs) 的 **Issue `#52575`** 是教科书级的并发教材：

### 1. 为什么吞吐会暴跌 2,200 倍？
`InMemoryKvIndexerBackend` 把全集群所有 `blocks`、`workers`、`hit_counts` 全塞在**同一把 `std::sync::RwLock<State>`** 后面：
- 一次 `do_match_prefix` 查询（针对 SWA/Mamba 混合模型走慢路径）在 Tonic 异步 handler 里**同步拿住 read guard 跑完整个扫描**（最多 16,384 hashes × 128 workers，单次持锁 **44ms**，且不 `spawn_blocking`、不 yield，直接把 Tokio 工作线程也占死！）；
- 默认允许 32 个并发查询在飞（`DEFAULT_PREFIX_QUERY_MAX_INFLIGHT = 32`），导致唯一的写路径 `apply`（消费引擎 KV 事件）被死死堵在门外：
  - 空闲时 `apply`：**36,500 ~ 44,800 ops/s**（p50 = **0.02 ms**）
  - 32 并发扫描时 `apply`：**暴跌到 18 ops/s**（p50 = **50.2 ms**，**吞吐崩塌 2,200×**！）
- 无论是读优先 `RwLock`（写彻底饥饿、事件积压）还是写公平 `RwLock`（写者一排队就把所有读堵在门外形成 **Convoy Effect 护航效应**、读 P99 剧烈抖动），单把全局大锁在高并发读写下都无解。

### 2. 四大 Rust 并发改造方案的权衡（给准备写 PR 的你）

| 方案 | 核心思路 | 优点 | 局限 / 隐蔽深坑 |
| :--- | :--- | :--- | :--- |
| **A. 分块释放锁（Chunked Scan）** | 每扫 256 个 hash 释放一次读锁 + `yield_now()` 让写者插队 | 改动最小，立刻解除写饥饿 | 把单次查询快照从“原子时间点”变成“逐块时间点”，可能看到半个批次的撕裂视图（需要 CODEOWNERS 确认是否接受） |
| **B. 写批处理合并 + `spawn_blocking`** | 无锁队列攒一批 `apply` 再抢一次写锁；长扫描挪出 Tokio 异步线程 | 防止 Tokio 执行器饿死，降低抢锁次数 | 写锁单次持有时间变长，大扫描期间读/写仍互相阻塞 |
| **C. 分片并发映射（Sharded `DashMap`）** | 把 `blocks` 拆成按 `block_hash` 分片的并发 Map，和 `workers` 锁域分离 | 读和写落在不同分片时完全并行（类似 `Rudis` / Dynamo） | 跨多块的 `CLEAR_ALL_AT_TIER` 和全图重算需要精心设计锁顺序，防止死锁 |
| **D. 不可变持久化结构 + RCU / `arc-swap`** | 读路径完全 **Wait-Free** 原子读当前 `Arc<Snapshot>`；单写者在后台构造新版本后原子 `swap` | **读 P99 恒定且零阻塞、单次查询保持完美原子快照一致性、彻底消除写饥饿** | **隐藏深坑**：若旧 `Arc` 在最后一个热路径读线程上触发同步递归 `Drop`，会把析构开销转嫁给读延迟！必须用后台线程做延迟回收（Deferred Reclamation） |

---

## 七、终极横向对照：Dynamo Router vs. SGLang Router

| 维度 | NVIDIA Dynamo (`lib/router`) | SGLang (`sgl-router` + `sgl-kv-indexer`) |
| :--- | :--- | :--- |
| **定位与引擎绑定** | 跨引擎统一编排层（同时管 vLLM / SGLang / TRT-LLM），抽象出引擎无关的 Block Hash 链 | 深度贴合 SGLang 原生基因（RadixAttention、SWA/Mamba Component Mask、LoRA `cache_salt`、HiCache） |
| **并发索引成熟度** | 非常高：已演进出 `ConcurrentRadixTreeCompressed`（路径压缩+Cutoff+LaneLookup+64位XOR跳过求交）与 `BranchShardedIndexer` | 处于早期演进期：`sgl-kv-indexer` 还是单 `std::sync::RwLock`（`#52575` 存在巨大并发优化红利） |
| **在途负载与同步** | 强依赖 `slot-tracker`（`PromptMembershipTrie`）做精细在途记账 + 多 Router 副本同步 | 侧重多维 `Load Vector` + Bucket SLO 分桶 + `prefer/balanced` 阈值切换 |
| **事件契约** | 强调整合序列号 Gap 检测 + Replay/Snapshot 恢复 | `ZMQ PUB -> bridge -> gRPC` 三段解耦 + 极简 Soft-State 哲学 |
| **无 GPU 压测条件** | ⭐⭐⭐⭐⭐（自带高保真 `dynamo-mocker` + `mooncake_bench`） | ⭐⭐⭐⭐（`sgl-router` 与 `sgl-kv-indexer` 纯 CPU 单测/压测极快，但跨到 HiCache 引擎侧需 GPU） |
