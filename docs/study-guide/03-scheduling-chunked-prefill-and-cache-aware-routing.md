# 03. 缓存感知调度、分块预填充与 Rust 路由器

## 1. 为什么「先来先服务（FCFS）」会毁掉前缀缓存命中率？

假设一台 GPU 服务器上同时涌来 4 个等待中的请求：

- 请求 A：系统提示词 S1（2000 Token）+ 用户问题 1
- 请求 B：系统提示词 S2（2000 Token）+ 用户问题 2
- 请求 C：系统提示词 S1（2000 Token）+ 用户问题 3
- 请求 D：系统提示词 S2（2000 Token）+ 用户问题 4

假设显存只够缓存一个系统提示词。如果按传统的 **FCFS（先来先服务）** 顺序 `A -> B -> C -> D` 调度：

- 跑完 A，显存缓存了 S1；
- 跑 B 时显存不够，把 S1 淘汰掉，换成了 S2；
- 跑 C 时又要重算 S1，把 S2 淘汰掉；
- 跑 D 时又要重算 S2——**缓存命中率暴跌到 0%**（经典缓存抖动，Thrashing）！

如果把顺序重排成 **`A -> C -> B -> D`**，把命中同一缓存前缀的请求扎堆处理，S1 和 S2 都只需要算一次，吞吐量瞬间翻倍。

这就是 SGLang 调度层的核心思想——**Cache-Aware Scheduling（缓存感知调度）**，它在两个层级同时发力：

1. **单机调度器（`Scheduler` + `SchedulePlanner`）**：默认采用 **LPM（Longest Prefix Match，最长前缀匹配）** 对等待队列排序，同时配合 **Chunked Prefill（分块预填充）** 防止超长 Prompt 阻塞正在 Decode 的请求，并在显存告急时执行 **Retract（显存抢占退回）**。
2. **集群路由器（Rust `sgl-router`）**：在多机多实例场景下，结合实时 KV 索引器（`sgl-kv-indexer`）和负载向量，把请求精准路由到「前缀命中长、且排队不太挤」的节点。

---

## 2. 单机等待队列排序：`SchedulePlanner` 与 LPM 策略

在 SGLang 中，等待队列的排序逻辑被抽象在 `python/sglang/srt/managers/schedule_policies/` 目录下，由 `SchedulePlanner`（`planner.py:72`）统一编排，支持 `lpm`（默认）、`fcfs`、`dfs-weight`、`lof`、`random`、`shortest-prefill-first`、`uniboost` 等多种 Ranker。

### 核心源码导读：`LpmRanker`

`LpmRanker` 的实现非常干净——在每轮调度前，先对等待队列中的请求做一次前缀树匹配（计算 `r.num_matched_prefix_tokens`），然后按**命中前缀长度从大到小**排序：

```python
# python/sglang/srt/managers/schedule_policies/rankers/lpm.py:13-44
class LpmRanker(BaseRanker):
    match_plan = QueueMatch()
    falls_back_to_fcfs = True

    def __init__(self, priority_sign: Optional[int] = None):
        """``priority_sign`` orders by request priority first; None skips it."""
        self.priority_sign = priority_sign

    def sort(
        self,
        waiting_queue: List[Req],
        temporary_deprioritized: Set[int],
        *,
        processed_tokens: int = 0,
        running_reqs: Optional[List[Req]] = None,
    ) -> None:
        if self.priority_sign is not None:
            waiting_queue.sort(
                key=lambda r: (
                    r.priority * self.priority_sign,   # 1. 若开启优先级调度，先按请求优先级
                    r.rid in temporary_deprioritized,  # 2. 批内同前缀去重：暂时降权的排后面
                    -r.num_matched_prefix_tokens,      # 3. 命中前缀越长，越优先调度
                )
            )
            return
        waiting_queue.sort(
            key=lambda r: (
                -r.num_matched_prefix_tokens
                if r.rid not in temporary_deprioritized
                else float("inf")
            )
        )
```

这里有两个特别巧妙的工程细节（见 `planner.py:53-63` 和 `bounded_lpm.py`）：

- **批内前缀去重（`temporary_deprioritized`）**：如果等待队列里有 2 个新请求共享同一个「尚未进入显存」的长前缀，不要让它们在同一批里重复算两遍！调度器会暂时把后面那个降权，让第一个先算完并写入 `RadixCache`，下一轮第二个直接 100% 命中缓存。
- **防饥饿保护（`BoundedLpmAdmission`）**：纯 LPM 可能导致某个完全没命中缓存的新请求一直被插队饿死；`bounded_lpm.py` 通过限制连续插队次数，保证最坏情况下的尾部延迟（P99 TTFT）依然可控。

---

## 3. 分块预填充（Chunked Prefill）与 `PrefillAdder`

排序之后，调度器需要决定这一步把多少个等待请求、每个请求塞多少 Token 进 GPU。

假设一个用户发来一篇 **32,000 Token** 的长文档，而此时 GPU 上还有 40 个正在流畅吐字的 Decode 用户：

- 如果一次性把 32,000 Token 全部塞进 GPU 做 Prefill，这一次计算可能耗时 **1.5 秒**，那 40 个在线用户就会集体卡顿 1.5 秒（TPOT 暴涨）；
- 启用 **Chunked Prefill** 后，调度器设置一个单步 Token 预算（例如 `--chunked-prefill-size 8192`），把这 32,000 Token 切成 4 个 8,192 Token 的分块（Chunk），甚至可以把一个 Chunk 和当前正在运行的 Decode 请求打包成 **Mixed Chunk** 一起送进 GPU。既吃满了 GPU 算力，又把在线用户的卡顿压到几十毫秒级别！

这一整套准入核算逻辑由 `PrefillAdder`（`python/sglang/srt/managers/scheduler_components/prefill_admission.py:222`）完成：

```python
# python/sglang/srt/managers/scheduler_components/prefill_admission.py:1295-1375 (节选)
    @capacity_decision
    def add_one_req(
        self, req: Req, has_chunked_req: bool, truncation_align_size: Optional[int]
    ):
        # 1. 检查本批最大 Prefill 请求数上限
        if (x := self.prefill_max_requests) is not None and len(self.can_run_list) >= x:
            return AddReqResult.OTHER

        # 2. 若上一个被切分的 chunked 请求因显存不足仍在等待，后续请求暂停准入
        if self.chunked_req_waits:
            return AddReqResult.NO_TOKEN

        max_new = self._swa_new_tokens(req)
        total_tokens, state_slots = self._prefill_charge(req)
        if not self.memory_budget.state_slots_fit(state_slots):
            return AddReqResult.NO_TOKEN

        # 3. 临时锁定该请求命中的 RadixCache 前缀节点，防止估算可用显存时把自己的前缀误算成可淘汰空间
        with self._lock_node(req.last_node):
            admission = self._select_prefill_admission(
                req,
                total_tokens=total_tokens,
                state_slots=state_slots,
                host_hit_length=req.host_hit_length,
                window_host_hit_lengths=req.window_host_hit_lengths,
                truncation_align_size=truncation_align_size,
                has_chunked_req=has_chunked_req,
            )
            if isinstance(admission, AddReqResult):
                return admission

            # 4. 如果命中的前缀在 Host RAM (HiCache)，触发异步 H2D load_back 预算检查
            if req.needs_host_load_back():
                ...
```

---

## 4. 显存耗尽怎么办？Retract（抢占退回）机制

在连续批处理中，一个请求在进入 Prefill 时，调度器并不知道它最终会生成 50 个 Token 还是 4,000 个 Token。如果几十个运行中的 Decode 请求越生成越长，把 GPU 物理 KV 显存池和所有可淘汰的 `RadixCache` 叶子都吃光了，怎么办？

SGLang 在每次 Decode 前调用 `batch.check_decode_mem()`（`schedule_batch.py:1580`）。一旦显存不够分配下一批 Decode 所需的槽位，就会触发 **`retract_decode()`**（`schedule_batch.py:368`）：

1. 按既定退回顺序（优先牺牲最新进入、已生成 Token 较少的请求，保护快要完成的长请求）挑选受害者请求；
2. 释放受害者占用的 KV 显存槽位（若其前缀已在 `RadixCache` 中，只需解锁引用计数；其已生成的输出 Token 会拼回它的输入序列里）；
3. 把受害者重新放回 `waiting_queue`，等显存充裕后再作为新请求重新 Prefill 续写（由于已生成的 Token 已经拼进输入，用户侧完全无感知，不会丢失任何已吐出的内容）；
4. 如果哪怕只剩最后 1 个请求依然放不下显存，则优雅地将其 Abort 返回 500 错误，避免整个调度进程 OOM 崩溃。

### 核心源码导读：`retract_decode`

```python
# python/sglang/srt/managers/schedule_batch.py:367-424 (节选)
@capacity_decision
def retract_decode(
    *, batch: ScheduleBatch, request_retirer: RequestRetirer
) -> Tuple[List[Req], float, List[Req]]:
    """Retract the decoding requests when there is not enough memory."""
    # 按退回优先级排序（队尾是最先被牺牲的受害者）
    sorted_indices = decode_retraction_order(batch.reqs)
    sorted_indices = beam_retraction_order(sorted_indices, batch.reqs)

    retracted_reqs = []
    reqs_to_abort: List[Req] = []
    first_iter = True
    while first_iter or (not batch.check_decode_mem(selected_indices=sorted_indices)):
        if len(sorted_indices) == 1:
            # 至少保留 1 个请求继续尝试，避免全部清空
            break

        first_iter = False
        idx = sorted_indices.pop()
        req = batch.reqs[idx]
        # 释放该请求的 KV 显存并退回等待队列（或无法退回时标记为 abort）
        if _retract_victim(
            req,
            request_retirer=request_retirer,
            evict_for_req_count=len(sorted_indices),
        ):
            retracted_reqs.append(req)
        else:
            reqs_to_abort.append(req)

    # 极端兜底：仅剩 1 个请求仍 OOM 时优雅中止，防止引擎崩盘
    if len(sorted_indices) <= 1 and not batch.check_decode_mem(
        selected_indices=sorted_indices
    ):
        last_idx = sorted_indices.pop()
        last_req = batch.reqs[last_idx]
        _retract_to_abort(last_req, FINISH_ABORT(...), request_retirer=request_retirer, evict_for_req_count=0)
        reqs_to_abort.append(last_req)

    # 收缩当前运行批次，并重新估算后续新 Token 显存预留比例
    batch.filter_batch(keep_indices=sorted_indices)
    new_estimate_ratio = NewTokenRatioTracker.estimate_new_token_ratio_after_retract(
        batch.reqs
    )
    return retracted_reqs, new_estimate_ratio, reqs_to_abort
```

---

## 5. 集群级缓存感知路由：Rust `sgl-router`

当部署规模扩大到 8 台、32 台甚至上百台 SGLang 实例时，如果前面只放一个普通的 Nginx 轮询（Round-Robin）负载均衡器，同一会话的第 1 轮打到机器 A，第 2 轮打到机器 B，每台机器上的 `RadixCache` 几乎全部失效！

SGLang 在仓库根目录直接内置了用 **Rust** 编写的高性能路由器 **`sgl-router/`**（含独立的分布式前缀索引组件 **`sgl-router/sgl-kv-indexer/`**）。

### 5.1 路由架构与两级决策

根据 `sgl-router/ARCHITECTURE.md` 的设计，每个 SGLang 引擎节点会持续上报两类信号：
- **负载报告（Load Reports）**：预估 Prefill 排队时间、等待中的未缓存 Token 数、运行中请求数、KV 显存利用率；
- **KV 事件流（KV Events）**：就是第 2 篇里 `RadixCache` 记录的 `record_store` / `record_remove` 事件，汇聚到 `sgl-kv-indexer`。

当一个请求进入 `sgl-router` 时，走如下极速决策流水线：

```text
HTTP 请求 ─► 1. 预处理与分词 ─► 2. 选择长度匹配的 Bucket (短上下文/长上下文)
                                       │
                                       ▼
                        3. 查询 sgl-kv-indexer 获取前缀命中列表
                                       │
                     ┌─────────────────┴─────────────────┐
                     ▼                                   ▼
            候选集 A (命中前缀的节点)              候选集 B (普通节点)
            - 经过最小命中 Token / 比例门槛过滤    - 用 Power-of-Two 负载采样选最轻节点
            - 按「命中前缀越长 > 负载越轻」排序
                     │                                   │
                     └─────────────────┬─────────────────┘
                                       ▼
                        4. 均衡决策 (prefer 或 balanced 模式)
                           若 A 明显过载 (load(A) > factor * load(B) 且差值 > gap)
                           则主动切到 B，防止热点节点被打爆！
```

这个 **`balanced` 过载保护** 非常实用：如果某个爆款 System Prompt 突然引发海量并发，路由器不会死板地把所有流量全灌进唯一缓存了该前缀的节点 A，而是在检测到 `load(A)` 远超节点 B 时自动溢出分流到 B，很快节点 B 也会建立起同一份前缀缓存，实现集群级弹性扩容。

### 5.2 核心源码导读：`CacheAwarePolicy`

```rust
// sgl-router/src/policies/cache_aware.rs:51-106 (节选)
        for entry in matches {
            let Some(worker) = by_url.get(entry.address.as_str()) else {
                continue;
            };
            if entry.matched_prefix_blocks == 0 || !seen.insert(worker.id.clone()) {
                continue;
            }
            let matched_prefix_blocks =
                cap_matched_prefix_blocks(signal.query_blocks, entry.matched_prefix_blocks);
            let matched_prefix_tokens = estimate_matched_prefix_tokens(
                input_tokens,
                signal.query_blocks,
                matched_prefix_blocks,
            );
            // 门槛过滤：命中前缀必须达到最小 Token 数与最小命中比例，避免为了极短前缀牺牲负载均衡
            let remembered = !signal.media_winners.is_empty();
            if !self.passes_cache_gate(input_tokens, matched_prefix_tokens, remembered) {
                continue;
            }
            candidates.push(CacheCandidate {
                worker: Arc::clone(worker),
                matched_prefix_tokens,
                uncached_tokens: input_tokens.saturating_sub(matched_prefix_tokens),
                matched_prefix_blocks,
                candidate_range_id: ctx.candidate_range_id().to_string(),
                max_pending_prefill_tokens: None,
            });
        }
        ...
        // 用 select_nth_unstable_by 在 O(N) 内截断出 Top-K 候选，再按「命中前缀降序 -> 负载升序」精排
        if candidates.len() > limit {
            candidates.select_nth_unstable_by(limit, |left, right| {
                compare_candidate_seed(left, right, &loads)
            });
            candidates.truncate(limit);
        }
        candidates.sort_by(|left, right| compare_candidate_seed(left, right, &loads));
```

---

## 6. 小结

| 层级 | 核心机制 | 解决的问题 | 关键源码 |
| --- | --- | --- | --- |
| 单机排序 | `LpmRanker` + `BoundedLpmAdmission` | 避免缓存抖动，同时防止冷请求饥饿 | `schedule_policies/rankers/lpm.py`、`bounded_lpm.py` |
| 单机准入 | `PrefillAdder` + Chunked Prefill | 切分超长 Prompt，保护在线 Decode 的低延迟 | `scheduler_components/prefill_admission.py:1296` |
| 显存兜底 | `retract_decode` | 显存耗尽时有序退回受害请求，保证不崩溃不丢字 | `managers/schedule_batch.py:368` |
| 集群路由 | Rust `CacheAwarePolicy` + `sgl-kv-indexer` | 多实例间精准命中前缀，并防单点热点过载 | `sgl-router/src/policies/cache_aware.rs:28` |

到这里，我们已经打通了「请求如何进入 -> 怎么缓存 -> 怎么调度和路由」的完整控制面。下一篇进入推理加速的两大杀器：**超高速结构化输出（约束解码）与投机解码（EAGLE / MTP）**。
