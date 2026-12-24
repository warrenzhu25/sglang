# 吞吐暴跌 2,005 倍！——一次给 SGLang `sgl-kv-indexer` 根治单 `RwLock` 写饥饿、并被红队逼出“防幽灵前缀”神设计的实战手记

> **引子**
>
> 在高性能 Rust 服务里，有一句老话叫 **“千万别在异步执行器里同步持有一把全局重锁”**。道理谁都懂，但真正在高并发线上流量下撞上时，破坏力依然触目惊心——我们在 **64 核 Linux 服务器**上实测 `sgl-project/sglang` 的 **`sgl-kv-indexer`**（Issue [#52575](https://github.com/sgl-project/sglang/issues/52575)），仅仅 32 个并发长前缀查询，就把负责消费全集群 GPU 缓存事件的写路径 `apply` 从 **20,046 ops/s 直接打崩到 10 ops/s（吞吐暴跌 2,005 倍！）**，延迟从 **0.045 ms 飙升到 98.3 ms**。
>
> 更精彩的是，我们花了 10 分钟写出的第一版修复（只改了十几行代码）就立刻把写吞吐拉高了 **36 倍**、延迟压低了 **37 倍**——但在按流程送进三方模型红队对抗审查后，却被揪出了一个极其隐蔽的并发一致性陷阱：**“跨分块拼出历史上从未存在过的幽灵前缀”**，以及一条藏在快路径里的 **`O(H × W)` 倾斜退化**和**安慰剂回归测试**。
>
> 这篇文章按时间线完整还原从复现、初版修复、红队交锋到终极加固的每一步，所有涉及的系统与 Rust 异步并发概念都会在出场处用大白话讲透。

---

## 第一章：案发现场——为什么 32 个查询能把整个索引器“活活饿死”？

先用 30 秒交代 `sgl-kv-indexer`（位于 [sgl-router/sgl-kv-indexer](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/sgl-kv-indexer)）的角色。

在 SGLang 生产集群里，几十上百台 GPU Worker 通过 ZMQ 源源不断地把本地 RadixCache 的块变更事件（`REPORT` 写入、`REVOKE` 淘汰、`CLEAR_ALL_AT_TIER` 清空）发给 `kv-indexer-bridge`，再汇总到**全集群唯一的一台 `kv-indexer-server`**。`sgl-router` 每次路由请求前，都会发 gRPC 请求 `match_external_kv_prefix` 问这台服务器：“这串 Prompt 前缀，哪台 GPU 命中最多？”

打开它的核心存储文件 [memory_backend.rs](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/sgl-kv-indexer/src/memory_backend.rs)，你会看到全集群的所有块索引、Worker 元数据、命中计数，全部被塞在**同一把标准库同步读写锁**后面：

```rust
pub struct InMemoryKvIndexerBackend {
    state: std::sync::RwLock<State>,
}
```

如果模型是老一代纯全注意力（Full Attention）模型，`do_match_prefix` 能走预计算好的快速路径。**但 2026 年的主流模型（如 Gemma、DeepSeek/Qwen 混合架构、Mamba 混合模型）带有滑动窗口注意力（SWA）或状态空间（MAMBA）组件**——每个块都必须逐个校验位掩码（Component Mask），查询被迫进入**全量慢路径**：
- 一个长上下文请求最多可以带 **16,384 个块哈希**；
- 集群里可能有 **128 台 Worker** 同时共享这段公共前缀；
- `do_match_prefix` 在 Tonic 异步 gRPC 处理函数里**同步拿住 `std::sync::RwLock` 的读锁，一口气跑完 `16,384 × 128 = 209 万次` 哈希查表，中途既不释放锁、也不 `await` 让出 Tokio 线程**！
- 与此同时，服务端默认允许 **32 个并发查询同时在飞**（`DEFAULT_PREFIX_QUERY_MAX_INFLIGHT = 32`）。

我们在 64 核 Linux 上用 `--release` 跑通了 Issue `#52575` 的三组压测矩阵，亲眼见证了这场惨案：

| 压测规模 | 空闲单次查询持锁 | 空闲 `apply` 吞吐 | **并发扫描下的 `apply` 吞吐 / 延迟** | 崩塌倍数 |
| :--- | ---: | ---: | ---: | ---: |
| `64 workers × 4,096 blocks @ 4 scanners` | ~15 ms | ~20,000 /s | **160 /s**（p99 ~51 ms，max ~158 ms） | **~125×** |
| `64 workers × 4,096 blocks @ 32 scanners` | ~16 ms | ~21,000 /s | **68 /s**（p50 ~16 ms，p99 ~41 ms） | **~300×** |
| `128 workers × 16,384 blocks @ 32 scanners` | **~97 ms** | ~20,000 /s | **10 /s**（p50 ~98 ms，p99 ~133 ms） | **~2,000×** |

一旦唯一的写路径 `apply` 被打崩到 **10 次/秒**，全集群几十张卡每秒发来的几万条缓存变更事件就会在队列里瞬间积压——路由器看到的缓存视图迅速过时，整个集群的缓存感知路由在**没有任何报错日志的情况下静默退化**！

---

## 第二章：第一版修复（v1）——十几行代码换来 36 倍写吞吐恢复

怎么破局？我们的第一原则是**极简、零新依赖、绝不破坏 `apply` 的单批次原子性**。

翻了一下 `sgl-kv-indexer/Cargo.toml`，发现 `tokio` 已经开启了 `sync` feature。于是 v1 的思路非常直白：
1. 把 `std::sync::RwLock<State>` 换成 **`tokio::sync::RwLock<State>`**（异步读写锁，严格 FIFO 排队，等锁时不阻塞 OS 线程）；
2. 在 `do_match_prefix` 的慢路径扫描循环里，**每扫 128 个块就主动松开一次读锁，并调用 `tokio::task::yield_now().await` 把 CPU 和锁的机会让给排队等待的 `apply` 写者**！

改完跑了一遍完全相同的三组 `--release` 压测，效果立竿见影：

| 压测规模 | 指标 | 优化前 (`main`) | v1 优化后 | 改善幅度 |
| :--- | :--- | ---: | ---: | ---: |
| `64w × 4,096 @ 4 scanners` | `apply` p99 / 吞吐 | ~51 ms / 160/s | **~2 ms / 1,050/s** | **p99 降 ~30× / 吞吐涨 ~7×** |
| `64w × 4,096 @ 32 scanners` | `apply` p50 / 吞吐 | ~16 ms / 68/s | **~2 ms / 580/s** | **p50 降 ~10× / 吞吐涨 ~9×** |
| `128w × 16,384 @ 32 scanners` | `apply` p50 / p99 | ~98 ms / ~133 ms | **~3 ms / ~4 ms** | **p50 降 ~37× / p99 降 ~32×** |
| `128w × 16,384 @ 32 scanners` | `apply` 吞吐 | **10 /s** | **360 /s** | **36× 提速** |
| 空闲单次长查询 (`128w × 16,384`) | query p50 | ~97 ms | **~97 ms** | **零额外开销** |

不仅如此，因为每 128 个块都有一个 `.await` 取消检查点，一旦上游 `sgl-router` 超时取消了 gRPC 查询，慢路径扫描能在 **< 1 ms** 内立刻中止退出，不再傻傻把剩下 96 ms 算完！

---

## 第三章：三方红队“灵魂拷问”——揪出幽灵前缀、倾斜快路径与安慰剂测试

按我们的新规矩，v1 全套 137 个测试和 `clippy -D warnings` 全绿后，立刻送进 **三方模型（Claude Opus 5.5 / Gemini 4 Neon / GPT-6.3 Astra）红队对抗审查**。

果然，红队一上来就精准扎中了 3 处我们第一眼根本没意识到的深水区问题：

### 1. 🔴 跨 chunk 拼出“幽灵前缀（Phantom Prefix）”与新旧地址串台
在 `main` 上，整次查询在同一把读锁内完成，结果必然对应**历史上某个真实瞬间的一致快照**。但 v1 把扫描切成了多个 chunk 后，看看这个交错时间线：

```text
T0（Chunk 0，扫块 1..=128）：Worker w0 此时确实持有 1..=128 → 命中 128 块，释放读锁。
T1（并发 apply 插队运行）：  w0 淘汰（REVOKE）了 1..=128，同时新上报（REPORT）了 129..=512！
T2（Chunk 1..3，扫块 129..=512）：扫描恢复，看到 w0 持有 129..=512 → 接着累加！
最终返回：w0 命中 512 块！
```

**但 `1..=512` 这 512 块在宇宙中的任何一个时间点都从未同时在 w0 上存在过！** 同理，如果 T1 时 w0 重启换了新的 `address` 或新的 `WorkerCacheSpec`，查询就会用 T0 的旧地址/旧 spec 去拼 T2 的新数据！

### 2. 🟠 藏在“快路径”里的 `O(H × W)` 定时炸弹
红队顺手翻到了 setup 阶段的那段倒序快路径循环：
```rust
for (index, hash) in hashes[..known_prefix_len].iter().enumerate().rev() {
    if unresolved.is_empty() { break; }
    if let Some(block) = state.blocks.get(hash) {
        for worker_id in &block.prefix_complete_workers { // ← 坑在这！
            if !unresolved.remove(worker_id.as_str()) { continue; }
            ...
        }
    }
}
```
构造一个极其真实的倾斜场景：127 台 Worker 缓存了全部 16,384 块，只有 **1 台** Worker 只缓存了第 0 块。于是 `unresolved` 集合在从 16,383 倒着扫到 1 的全程都非空——**每一块都在傻傻遍历那 127 台早就已经结算完毕的 Worker**，总共白做 **208 万次**无效哈希查找，且全程不释放锁！

### 3. 🔴 回归测试是“安慰剂”
我们在 v1 里写的 `chunked_prefix_scan_interleaves_with_concurrent_apply` 用 `tokio::spawn` 起扫描任务，再给 `apply` 加了个 2 秒 `timeout`。红队毫不客气地指出：**512 块 × 1 台 Worker 哪怕在老代码 `main` 上一口气扫完也就不到 1 毫秒，你的 2 秒 timeout 测试在老代码上照样 100% 绿灯，根本没证明写者在扫描中途拿到了锁！**

---

## 第四章：多轮三方红队深水对抗——从 v2 一路锤炼到 v5 的 3:0 全票通过

你以为 v2 修完就万事大吉了？恰恰相反——接下来我们对 v2、v3、v4 连续发起的**多轮三方红队对抗（Claude Opus 5.5 + Gemini 4 Neon + GPT-6.3 Astra）**，把隐藏在生产高并发、极端数据倾斜和长上下文下的 4 个深水炸弹全部挖了出来，每一轮都是一次教科书级的系统设计演进：

### 第 2 轮红队抓出的 3 个深水隐患（v2 → v3）
1. **高淘汰负载下粗粒度 `invalidation_generation` 导致“误冻结”（Claude 抓出，最具生产杀伤力）**
   - v2 里只要一个 Worker 发生**任意一次 `REVOKE`**，就把它的整机 `invalidation_generation + 1`。
   - 但在真实生产环境中，满载的 GPU Worker 每秒都在做 LRU 淘汰（淘汰的是**其他请求的无关块**）。如果请求 A 正在分块扫描它的长前缀，刚扫完 chunk 0，该 Worker 淘汰了请求 B 的一个块，v2 就会把请求 A 在该 Worker 上直接冻结在 chunk 0——**写不饿死了，但高淘汰负载下长上下文的 KV Cache 命中率被误伤！**
   - **解法**：把**整机级失效**（`CLEAR_ALL_AT_TIER`、`address`/`spec` 变更）和**单块级淘汰**（`REVOKE`、组件掩码缩减）彻底拆分！每个 Worker 维护一个有界淘汰环形日志 `recent_revokes: VecDeque<i64>`（上限 256 条）+ 单调递增的 `revoke_seq`，**只有当被淘汰的 hash 确实落在“本请求已经扫过的前缀”里（或环形缓冲溢出）时才冻结**；无关块的 LRU 淘汰和组件掩码增长完全不误伤！
2. **静态 chunk 预算被非候选 Worker 击穿（GPT 抓出）**
   - v2 用 `8192 / candidates.len()` 静态估算 chunk 大小。但如果 block 0 只有 1 个慢路径候选，而后面某些块挂了 10,000 个无关 Worker 的 placement，`scan_prefix_chunk` 仍然会遍历完每块的全部 placement，单次持锁时间重新爆表。
   - **解法（v4 升级为动态计费）**：放弃拍脑袋估算，在扫描循环里**按块实时累计实际访问量** `work_in_chunk += block.placements.len() + candidates.len()`，达到 8,192 预算或 128 块上限立即释放读锁并让出（保证每次至少推进 1 块，绝不饿死）。
3. **反向快路径的“反向倾斜”与 `HashSet::retain` 陷阱（GPT + Claude 抓出）**
   - v2 改成 `unresolved.retain(...)` 虽然修了一种倾斜，但 Rust 的 `HashSet::retain` 复杂度是 **$O(\text{capacity})$ 而不是 $O(\text{len})$**！如果在尾部结算完几千台 Worker 后还剩 1 台未结算，每块都会反复扫完整张空哈希表；而且这属于独立优化，容易造成 scope creep。
   - **解法**：把反向快路径还原为与 `main` 完全一致，保持 PR 高度聚焦、零副作用。

### 第 3 轮红队抓出的 2 个隐蔽边界（v3 → v4）
1. **`CLEAR_ALL_AT_TIER` 漏设整机失效 + 测试本身“不可能失败”（Claude + GPT 同时抓出）**
   - 如果 Worker 在中途执行 `CLEAR_ALL_AT_TIER` 后紧接着重新 `REPORT` 了后半段 `hashes[chunk0..]`，不递增全局 `invalidation_generation` 就会拼出幽灵前缀；而如果测试里只做 `CLEAR` 不重新 `REPORT` 后半段，哪怕冻结逻辑坏了测试也会假绿。
   - **解法**：`CLEAR_ALL_AT_TIER` 显式从 `State::next_invalidation_generation`（全局单调计数器，同时彻底消灭 Worker 重建时的 ABA 冲突）分配新 generation；测试改为 `CLEAR + 重报后半段` 的真对抗用例。
2. **SWA 滑动窗口的组件掩码缩减复用精准淘汰日志（Claude 抓出）**
   - 混合注意力/SWA Worker 会频繁在无关旧块上缩减 SWA 组件位；如果走整机 generation，同样会误冻结。将其并入 `recent_revokes` 后，只有缩减到“本请求已扫前缀”的块才会冻结。

### 第 4 轮红队三方 100% 共同指向的最后一个炸弹（v4 → v5）
- 在 v4 里，遇到任何无关 `REVOKE` 时，我们为了零大内存分配，选择扫一遍 `&hashes[..next_idx]` 来检查是否相交，并把 `next_idx` 计入 `work_in_chunk`。
- **Claude Opus 5.5、Gemini 4 Neon、GPT-6.3 Astra 三方不约而同抓出了同一个致命退化**：一旦 `next_idx >= 8,192` 且每个 chunk 间都有 1 个无关 `REVOKE`，`work_in_chunk += next_idx` 会瞬间打满预算，导致后续每拿一次锁只能推进 **1 块**，整条长请求退化成 **$O(N^2)$**！
- **v5 终极解法（优雅且严格线性）**：
  - 在释放读锁**之后**（锁外！），把刚扫完的 chunk 增量插入有界集合 `scanned_hashes: HashSet<i64>`（上限 `MAX_TRACKED_SCANNED_HASHES = 16,384`，短查询 ≤1 个 chunk 零分配、零开销；超过 16,384 块则标记 `scanned_overflowed = true`，仅在真发生淘汰时保守冻结）。
  - 这样在读锁内部，淘汰校验严格降为 **$O(\text{missed} \le 256)$**，彻底消灭 $O(N^2)$，并补上 `> 8,192` 块、每次让出都注入真实无关淘汰的确定性线性进度回归测试！
  - 同时 `revoke_one` 改为返回 `bool`，只记录真实移除的 placement，避免无效 `REVOKE` 浪费环形日志容量。

### 第 5 轮三方最终仲裁：**3:0 全票 PASS（0 阻断项）**
- **Claude Opus 5.5 (High)**：`PASS`（逐条核验 7 种幽灵前缀路径，零漏洞）
- **Gemini 4 Neon (Medium)**：`PASS`（0 阻断项）
- **GPT-6.3 Astra (High)**：`PASS — Approved for submission`（0 阻断项）
- 本地全套 **140/140 测试（93 单元 + 4 二进制 + 10 gRPC 契约 + 4 KVCM + 29 内存集成）** + **`cargo clippy --all-targets -- -D warnings`** 全部零警告绿灯通过！

---

## 第五章：可复用的工程心得

1. **分块让出（Chunked Yielding）必须伴随精确的一致性边界设计**：把同步大锁拆成分块异步让出很容易，但真正的 Staff 级细节在于同时守住两条底线——既不能拼出“幽灵前缀”（正确性），也不能在生产持续 LRU 淘汰下频繁误冻结（命中率）。用“全局单调整机 generation + 有界单块淘汰环形日志 + 锁外增量有界已扫集合”实现了 $O(\text{missed})$ 的精准判定。
2. **用动态实际工作量预算（Work Budget）而不是静态块数来切分时间片**：静态估算很容易被后序热点块上的非候选 placement 击穿；按块实时累加 `block.placements.len() + candidates.len()` 才能在任意倾斜场景下守住持锁上界。
3. **测试并发让出不要用 `timeout` 碰运气**：手动 `poll` 一次断言 `Poll::Pending`、在挂起期间用单次 `poll`（配合 `tokio::task::unconstrained` 绕开单任务 coop 计数）断言竞争写立刻 `Poll::Ready(Ok(_))`、再恢复断言最终不变量，是 Rust 异步并发最硬核、100% 确定性不 flaky 的回归测试写法。
4. **对抗式多模型红队是发现隐蔽退化的利器**：从幽灵前缀、误冻结、非候选预算击穿到 `next_idx >= 8192` 下的 $O(N^2)$ 退化，每一轮红队都实打实挡住了会在生产高负载下爆发的深坑。
