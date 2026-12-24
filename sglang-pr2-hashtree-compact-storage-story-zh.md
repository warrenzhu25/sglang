# SGLang Router 优化实战（二）：一棵路由树如何省掉 3× 内存、提速 5×？——`HashTree` 紧凑存储与 K8s Pod 轮转防泄漏复盘

> **对应模块**：SGLang Rust Router 实时缓存感知路由树（[tree.rs](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/src/state/kv_events/tree.rs) & [snapshot.rs](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/src/state/kv_events/tree/snapshot.rs)）
> **实测收益（98,000 节点、16 Worker、`--release`）**：RSS 内存 **`~70 MiB → ~23 MiB`（省 3×）**，`insert` **`~150 ms → ~30 ms`（快 5×）**，`prefix_depths` 路由热路径 **`~502 ms → ~147 ms`（快 3.4×）**，`remove` **`~35 ms → ~14 ms`（快 2.5×）**
> **最终验证**：372/372 `state::kv_events` 单元测试 + `clippy --lib -- -D warnings` 零警告 + 三方红队（Claude Opus 5.5 / Gemini 4 Neon / GPT-6.3 Astra）**3:0 全票 PASS**

---

## 第一章：背景——`HashTree` 在 SGLang Router 里干什么？

在 SGLang 的 Rust 路由器（`sgl-router`）里，**`HashTree`** 是缓存感知路由（Cache-Aware Routing）的核心大脑。
集群里每台推理引擎（Worker）把新生成的 KV Cache 块通过 ZMQ 事件（`BlockStored` / `BlockRemoved` / `AllBlocksCleared`）推送给路由器，路由器把这些块挂进 64 分片的 `HashTree` 前缀树里。每来一条新请求，路由策略调用 `HashTree::prefix_depths()`，沿着请求的 block hash 序列从树根往下走，算出**每台 Worker 连续命中了多少个前缀块**，从而把请求精准发给命中率最高的 GPU。

为了避免锁竞争，原实现已经做了 64 分片 + arena（`FxHashMap<NodeId, Node>`）+ 原子时间戳 `AtomicU64`。但当我们把 `Node` 和 `TreeState` 摊开在显微镜下时，立刻发现了 **4 个叠在一起的内存与 CPU 吞噬黑洞**。

---

## 第二章：解剖 4 个隐蔽的性能黑洞

### 黑洞 1：每个节点都在重复克隆 `String` URL + 做加密级 `SipHash`
原版 `Node` 里这样存每块被哪些 Worker 持有：
```rust
workers: HashMap<KvWorkerId, Tiers>
```
其中 `KvWorkerId { pub url: String, pub dp_rank: u32 }` 直接存着堆分配的 URL 字符串（如 `"http://10.0.0.12:8000"`），而且用的是标准库 `std::collections::HashMap`（默认加密级 `SipHash-1-3`）。
这意味着：在一个 10 万节点的树里，哪怕只有 16 台 Worker，**每个节点都要克隆一遍 URL 字符串、每个节点都要在堆上分配一张 `HashMap`、每次 `insert` / `remove` / `prefix_depths` 都要对 URL 字符串做一遍 `SipHash`！**

### 黑洞 2：95% 的树节点只有 0 或 1 个子节点，却每个节点分配一张 `FxHashMap`
前缀树里绝大多数节点是线性链中间节点（1 个子节点）或叶子节点（0 个子节点），只有极少数分叉点有 ≥2 个子节点。但原版 `Node.children: FxHashMap<i64, NodeId>` 给**每个节点**都分配了一张哈希表。

### 黑洞 3：反向索引 `by_hash` 为每个唯一 block hash 单独分配一个 `FxHashSet<NodeId>`
`TreeState.by_hash: FxHashMap<i64, FxHashSet<NodeId>>` 里，99.9% 的 block hash 在全树只出现 1 次，却每次都在堆上 `new` 一个 `FxHashSet`！

### 黑洞 4：路由热路径 `prefix_depths` 每走 1 个 block 就重新分配一次 `Vec`
在每次请求必经的 `prefix_depths` 循环里：
```rust
let mut still = Vec::with_capacity(alive.len());
for w in alive {
    if child.workers.contains_key(w) { still.push(w); }
    else { depths.insert(w, reached - 1); }
}
alive = still;
```
一条 64 块（或 512 块）的 prompt，每次路由查询就要反复 `malloc + free` 64～512 次小 `Vec`！

---

## 第三章：第一版优化与压倒性的 `--release` A/B 实测

我们在不改变任何公共 API 的前提下，在分片内部做了四项紧凑改造：
1. **分片内 `WorkerInterner`**：把 `KvWorkerId`（含 `String` URL）映射成 4 字节整数 `WorkerIdx(u32)`；对外返回时才还原成 `KvWorkerId`。
2. **三大紧凑枚举（单元素零堆分配）**：
   - `CompactWorkers`：`Empty` / `Single(WorkerIdx, Tiers)` / `Map(Box<FxHashMap<WorkerIdx, Tiers>>)`（≤16 字节）
   - `CompactChildren`：`Empty` / `Single(i64, NodeId)` / `Map(Box<FxHashMap<i64, NodeId>>)`（≤24 字节）
   - `CompactNodeIds`：`Single(NodeId)` / `Many(Box<FxHashSet<NodeId>>)`（≤16 字节）
3. **原地 `alive.retain(...)` 消灭 `prefix_depths` 块级堆分配**，且全程用 4 字节 `u32` 做 `contains` 查表。

在 98,000 节点、16 台 Worker 的真实共享前缀 + 独立后缀 workload 上跑 `--release` A/B（校验和完全一致 `6,080,000`）：

| 指标（`--release`） | 优化前（`main`） | 优化后 | 改善 |
|---|---:|---:|---:|
| **RSS 内存增量** | ~70 MiB | ~23 MiB | **省 3× 内存** |
| **`insert`（2,000 条 64 块链）** | ~150 ms | ~30 ms | **快 5×** |
| **`prefix_depths`（20,000 次查询）** | ~502 ms | ~147 ms | **快 3.4×** |
| **`remove`（1,000 条链）** | ~35 ms | ~14 ms | **快 2.5×** |

---

## 第四章：三轮红队对抗——拦住 K8s Pod 轮转下的隐蔽内存泄漏！

数据虽然漂亮，但紧接着跑的**三方红队（Claude Opus 5.5 + Gemini 4 Neon + GPT-6.3 Astra）**一针见血地拦下了生产上线前最致命的两个隐患：

### 第 1 轮红队：三方一致抓出 2 个生产级阻断项（v1 → v2）
1. **🔴 `WorkerInterner` 只增不减，K8s Pod 轮转下内存永久泄漏**
   - 在 Kubernetes 集群里，Worker URL 通常是 Pod IP。每次扩缩容、滚动发布、Pod 重启都会诞生新 IP。
   - v1 的 `WorkerInterner` 从不回收离开的 Worker，路由器跑上几个月就会在 64 个分片里泄漏无数旧 IP 的字符串。
2. **🔴 `snapshot.rs` 恢复快照时每个 chunk 急切 intern 全量 Worker 表**
   - 原本只在部分分片出现的 Worker、甚至 tiers 为空的无效条目，在恢复快照时被塞进了所有分片的 interner，还每个 chunk 重复分配和哈希。

### 第 2 轮红队：GPT-6.3 Astra 再抓出 `remove`/`evict_leaf` 路径泄漏 + Claude 加固 chunk 缓存（v2 → v3）
- v2 里我们把槽位回收放在了 `clear_worker` 和空分片里，Claude 和 Gemini 都给了 `PASS`，但 **GPT-6.3 Astra** 敏锐指出：如果某个热门分片里一直有常驻 Worker 锚点（分片永远不空），临时 Worker 只通过 `remove` 或 `evict_leaf` 退出而不调 `clear_worker`，槽位仍然不会被回收！
- 同时 **Claude** 建议在 `snapshot.rs` 每个 chunk 开始时顺手 `interned_workers.fill(None)`，彻底杜绝跨 chunk 锁间隙缓存句柄失效的理论可能。

### v3 终极解法：**独立精确 `node_refs: usize` 引用计数 + Free-List 槽位复用**
- `WorkerInterner` 的每个槽位存 `Option<(KvWorkerId, usize)>`（`node_refs` 精确记录当前分片里有多少个非根节点引用了这个 `WorkerIdx`），**完全独立于 `occupancy` 指标记账**（即便未来记账出现漂移，也绝不会过早复用活跃槽位导致串台！）。
- `CompactWorkers::add_tiers` 返回 `(added_tiers, newly_present)`，仅在 Worker 首次进入某节点时 `add_ref`；`remove_tiers` / `remove` / `evict_leaf` / `clear_worker` 在 Worker 彻底离开某节点时 `dec_refs`，归零立即把槽位放回 `free` 列表供后续新 Pod 复用。
- 同时 `CompactWorkers` / `CompactChildren` / `CompactNodeIds` 在元素从 2 降到 1 时自动**降级回 `Single`**，立刻释放 `Box` 堆内存。
- 补上**三路径锚点轮转回归测试**（分别用 `clear_worker`、纯 `remove`、纯 `evict_leaf` 在同一常驻分片上轮转上千个临时 Pod IP，断言 `slots.len() == 2` 精确复用！）以及**稀疏快照恢复测试**。

### 第 3 轮三方最终仲裁：**3:0 全票 PASS（0 阻断项）**
- **Claude Opus 5.5 (High)**：`PASS`（逐条核验全部 5 条变更路径的引用计数守恒）
- **Gemini 4 Neon (Medium)**：`PASS`
- **GPT-6.3 Astra (High)**：`PASS`
- **本地验证**：`372/372` `state::kv_events` 单元测试 + `cargo clippy --lib -- -D warnings` 全部零警告绿灯通过！

---

## 第五章：可复用的工程心得

1. **高基数结构里的低基数键一定要驻留（Intern）**：几百万个节点共享几十个 Worker URL 时，把 `String` 键驻留成 4 字节 `u32` 不仅立省数倍内存，还顺带把 `SipHash` 换成了几乎免费的整数比较/FxHash。
2. **任何 Interner 都必须从第一天就设计回收策略**：在云原生 K8s 环境下，“Worker 集合很小”只对**瞬时在线数**成立，对**历史累计 IP 数**并不成立；用独立于业务指标的精确 `node_refs` + `free` 列表，能以不到 20 行代码做到零泄漏、零串台。
3. **热路径循环里盯紧每一次隐式堆分配**：`prefix_depths` 里一句不起眼的 `Vec::with_capacity` 在 64～512 块链上放大成几百次 `malloc/free`，一行 `alive.retain(...)` 就能彻底消灭。
