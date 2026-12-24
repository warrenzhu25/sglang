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

| 压测规模 | 空闲单次查询持锁 | 空闲 `apply` 吞吐 / p50 | **并发扫描下的 `apply` 吞吐 / p50 / p99** | 崩塌倍数 |
| :--- | ---: | ---: | ---: | ---: |
| `64 workers × 4,096 blocks @ 4 scanners` | 15.35 ms | 20,039 /s (0.045 ms) | **160 /s** (p99 **50.99 ms**, max **158.2 ms**) | **125×** |
| `64 workers × 4,096 blocks @ 32 scanners` | 16.34 ms | 20,819 /s (0.042 ms) | **68 /s** (p50 **16.18 ms**, p99 **40.68 ms**) | **306×** |
| `128 workers × 16,384 blocks @ 32 scanners` | **97.07 ms** | 20,046 /s (0.046 ms) | **10 /s** (p50 **98.32 ms**, p99 **132.95 ms**) | **2,005×** |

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
| `64w × 4,096 @ 4 scanners` | `apply` p99 / 吞吐 | 50.99 ms / 160/s | **1.62 ms / 1,051/s** | **p99 降 31.5× / 吞吐涨 6.6×** |
| `64w × 4,096 @ 32 scanners` | `apply` p50 / 吞吐 | 16.18 ms / 68/s | **1.64 ms / 583/s** | **p50 降 9.9× / 吞吐涨 8.6×** |
| `128w × 16,384 @ 32 scanners` | `apply` p50 / p99 | 98.32 ms / 132.95 ms | **2.66 ms / 4.21 ms** | **p50 降 36.9× / p99 降 31.6×** |
| `128w × 16,384 @ 32 scanners` | `apply` 吞吐 | **10 /s** | **360 /s** | **36.0× 提速** |
| 空闲单次长查询 (`128w × 16,384`) | query p50 | 97.07 ms | **96.99 ms** | **0% 额外开销** |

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

## 第四章：v2 终极加固——3 个极其优雅的四两拨千斤设计

针对红队的 3 记重拳，我们在 [memory_backend.rs](file:///usr/local/google/home/warrenzhu/github/sglang/sgl-router/sgl-kv-indexer/src/memory_backend.rs) 里打出了 3 套极其干净的解法：

### 1. 用 `invalidation_generation` 彻底消灭“幽灵前缀”（数学级严密！）
给每个 `WorkerRecord` 加一个单调递增的 64 位计数器 **`invalidation_generation`**，**仅在发生破坏性或元数据变更时递增**：
- `REVOKE` 淘汰块；
- `CLEAR_ALL_AT_TIER` 清空层；
- `REPORT` 覆盖已有块且缩小了组件掩码（局部淘汰）；
- `address` 或 `WorkerCacheSpec` 发生变化。

扫描时的规则简单到极致：
- Setup 阶段记下每个候选 Worker 的 `expected_generation`；
- 之后每个 chunk 拿到读锁时，花 $O(\text{候选数})$ 检查它的 `invalidation_generation` 是否变了——**一旦变了，立刻把该候选标记 `frozen = true`，把它定格在上一个 chunk 的安全前缀边界**！
- **为什么这在数学上保证零幽灵前缀？** 因为只要某个 Worker 的 `invalidation_generation` 没变，期间它最多只发生过单调递增的 `REPORT` 新增块（早期 chunk 读到的块 100% 依然健在，且 `address`/`spec` 100% 没变）——所以最终拼出来的前缀**一定在最后一个 chunk 的时间点真实完整存在过**！

### 2. 三行代码把倾斜快路径提速 128 倍 + 按工作量预算动态算 Chunk 大小
- **修复倾斜快路径**：把外层遍历 `block.prefix_complete_workers` 改成 **`unresolved.retain(|&w| !block.prefix_complete_workers.contains(w))`**！上面那个 127 台长链 + 1 台短链的场景，第 1 步 `unresolved` 就从 128 缩到 1，剩下 16,383 步每步只做 **1 次** `contains` 查表，直接提速 **128 倍**！
- **按工作量预算动态定 Chunk**：`chunk_blocks = (8192 / candidates.len().max(1)).clamp(1, 128)`。不管是 64 台 Worker 还是 1,024 台 Worker，每次持锁扫描的 placement 访问量恒定在 ~8,192 次以内（**亚毫秒级持锁**），而且 chunk 0 直接复用 setup 读锁，短查询（≤128 块）全程只需拿 **1 次锁**！

### 3. 写一个 100% 确定性的“单次 `poll` 挂起 + 防幽灵冻结”回归测试
彻底扔掉 `timeout(2s)` 安慰剂！在单线程 `#[tokio::test]` 里直接手动对 `match_external_kv_prefix` 的 Future 调用 **1 次 `.poll(&mut cx)`**：
1. 断言它返回 **`Poll::Pending`**（证明扫描完 chunk 0 后确实主动让出，**在老代码 `main` 上这一行必红失败**！）；
2. 在扫描 Future 悬停半空期间，**同步 `.await` 执行一次 `apply`**：把 `w0` 的 chunk 0 全量 `REVOKE` 掉、再 `REPORT` 上 chunk 1~2；
3. 恢复扫描直到结束，断言：**未受影响的 `w1` 依然精确匹配全链，而中途被淘汰重写的 `w0` 被安全冻结在 `chunk0`，绝不拼出幽灵全链前缀**！

全套 **137/137 测试（90 单元 + 4 二进制 + 10 gRPC 契约 + 4 KVCM + 29 内存集成）** + **`cargo clippy --all-targets -D warnings`** 全部零警告绿灯通过！

---

## 第五章：可复用的工程心得

1. **分块让出（Chunked Yielding）必须伴随一致性边界设计**：把同步大锁拆成分块异步让出很容易，但真正的 Staff 级细节在于想清楚“**两个 chunk 之间发生并发写会破坏什么不变量**”——一个小小的单调 `invalidation_generation` 就能以极低开销保住“绝不虚构幽灵状态”的硬底线。
2. **用工作量预算（Work Budget）而不是固定条目数来切分时间片**：128 块在 1 台 Worker 上只要几微秒，在 1,024 台 Worker 上却要 6 毫秒；按 `BUDGET / candidates.len()` 动态切块才能在任意集群规模下守住亚毫秒锁持仓。
3. **测试并发让出不要用 `timeout` 碰运气**：手动 `poll` 一次断言 `Poll::Pending`、在挂起期间插入竞争写、再恢复断言最终不变量，是 Rust 异步并发最硬核、100% 确定性不 flaky 的红绿回归测试写法。
