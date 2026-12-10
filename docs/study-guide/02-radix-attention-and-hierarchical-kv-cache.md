# 02. RadixAttention 前缀树与 HiCache 分层 KV 缓存

## 1. 什么是 KV Cache 复用？为什么不用普通哈希表而用「基数树」？

在真实生产流量里，大量 LLM 请求都共享着极长的相同前缀：

- **多轮对话**：第 5 轮的输入里包含了前 4 轮全部历史对话；
- **系统提示词（System Prompt）与 Few-Shot 示例**：同一个 Agent 或客服应用，成千上万个请求的前 2,000 个 Token 完全一模一样；
- **树状推理 / 并发分支**：Self-Consistency、Tree-of-Thought 或并行工具调用会从同一个上下文分叉出多条生成路径。

如果没有前缀缓存，每个请求都要把这些一模一样的 Token 重新做一次 Prefill（计算一遍昂贵的自注意力矩阵），算力浪费高达 50%–90%。

传统做法（如早期的 Block-Hash 方案）是把 Token 序列按固定大小（比如 16 个 Token）切成块，用块内容算哈希放进字典。这种做法简单，但有两个天然局限：

1. **无法直观表达前缀树拓扑**：删除缓存时很难知道哪些块是「整条公共前缀的根部」，哪些块是「只被单个请求用过的叶子尾部」；
2. **动态切分不灵活**：如果两个请求在第 10 个 Token 就分叉了，固定大块哈希在块边界之前无法细粒度复用（SGLang 默认 `page_size=1` 时甚至支持 **Token 级精确匹配**，也支持按页对齐的 `page_size > 1`）。

SGLang 提出的 **RadixAttention** 把所有已计算的 KV Cache 组织成一棵 **基数树（Radix Tree，又称压缩前缀树）**：

```text
                       [Root (lock_ref=1)]
                             │
              key: "你是一个资深的架构师..." (1200 tokens, lock_ref=2)
                             │
               ┌─────────────┴─────────────┐
               ▼                           ▼
   key: "请帮我写一段SQL..."       key: "请帮我审查这段Go代码..."
   (lock_ref=1, 运行中，不可淘汰)   (lock_ref=0, 已完成，可被 LRU 淘汰)
```

这棵树只保存 **Token ID 序列 -> GPU 显存物理槽位索引（`kv_indices`）** 的映射，不拷贝任何实际的 KV 浮点张量。它具备三大优雅特性：

1. **动态节点分裂（Split）**：当新请求只匹配了某个节点的前半段 Token 时，树会把该节点原地一分为二（父节点保留公共前缀，子节点保留后缀），零拷贝地共享显存索引；
2. **引用计数保护（`lock_ref`）**：正在运行的请求会沿路径向上把所有祖先节点的 `lock_ref` 加 1，保证正在使用的 KV 显存绝不会被误淘汰；
3. **LRU 叶子优先淘汰（Eviction）**：显存不够时，只从 `lock_ref == 0` 的叶子节点集合里，按最小堆（默认 LRU，也支持 LFU / 优先级策略）从树梢往树根逐个回收。一旦某个节点的所有子节点都被删光且它自己 `lock_ref == 0`，它就变成新的可淘汰叶子！

---

## 2. 显存池的双层映射：`ReqToTokenPool` 与 `TokenToKVPool`

在看基数树代码之前，先理解 SGLang 怎么管理 GPU 显存。它采用非常清晰的 **两级页表** 结构（位于 `python/sglang/srt/mem_cache/memory_pool.py`）：

```text
逻辑请求视角                  中间索引表 (ReqToTokenPool)            物理 KV 显存池 (TokenToKVPool)
┌──────────────┐            ┌──────────────────────────────┐       ┌──────────────────────────────┐
│ Req #3       │──row 3──►  │ [102, 103, 104, 588, 589, ..]│──────►│ Slot 102: Layer 0..L 的 K, V │
│ (len = 5)    │            │  ↑ 每个元素是物理槽位编号     │       │ Slot 103: Layer 0..L 的 K, V │
└──────────────┘            └──────────────────────────────┘       │ ...                          │
                                                                   │ Slot 588: Layer 0..L 的 K, V │
                                                                   └──────────────────────────────┘
```

- **`ReqToTokenPool`**（`memory_pool.py:494`）：一个形状为 `(max_running_reqs + 1, max_context_len)` 的 `int32` GPU 张量。每一行代表一个正在服务的请求，记录它的第 `t` 个 Token 存放在物理 KV 池的哪个槽位。注意第 0 行永远留作 CUDA Graph 的 Padding 哑元行，防止越界写入污染真实请求。
- **物理 KV 显存池**：按模型注意力架构分为两大族：
  - **`MHATokenToKVPool`**（`memory_pool.py:2563`）：用于标准 MHA / GQA 模型（如 Llama、Qwen），按层存放独立的 `k_buffer` 和 `v_buffer`（还衍生出 `MHATokenToKVPoolFP4`、`MHATokenToKVPoolMXFP8` 等量化版本）；
  - **`MLATokenToKVPool`**（`memory_pool.py:5191`）：用于 DeepSeek-V2/V3/R1 的 **MLA（Multi-head Latent Attention）**，只存储压缩后的低维潜在向量（Latent KV + RoPE K），把单 Token KV 显存占用压缩了一个数量级！

### 核心源码导读：`ReqToTokenPool`

```python
# python/sglang/srt/mem_cache/memory_pool.py:494-538 (节选)
class ReqToTokenPool:
    """A memory pool that maps a request to its token locations."""

    def __init__(
        self,
        size: int,
        row_width: int,
        device: str,
        enable_memory_saver: bool,
    ):
        self.size = size
        # +1 预留索引 0 作为 Padding 行：CUDA Graph 填充的假请求默认指向 0，读写安全无害
        self._alloc_size = size + 1
        self.device = device
        with memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.req_to_token = torch.zeros(
                (self._alloc_size, row_width), dtype=torch.int32, device=device
            )
        # 可用行号从 1 开始分配
        self.free_slots = list(range(1, self._alloc_size))
        self.req_generation = torch.zeros(self._alloc_size, dtype=torch.int64)
```

---

## 3. `RadixCache` 核心源码导读

`RadixCache`（`python/sglang/srt/mem_cache/radix_cache.py`）的核心数据结构只有几十行，却极其精炼。

### 3.1 节点定义：`TreeNode`

```python
# python/sglang/srt/mem_cache/radix_cache.py:330-358
class TreeNode:
    counter = 0

    def __init__(self, id: Optional[int] = None, priority: int = 0):
        self.children = defaultdict(TreeNode)
        self.parent: TreeNode = None
        # key 是 RadixKey（包含 token_ids 序列 + 可选 extra_key，用于隔离不同 LoRA/命名空间）
        self.key: RadixKey = None
        # value 是对应的物理显存槽位张量（1D int64 Tensor）
        self.value: Optional[torch.Tensor] = None
        # 引用计数：> 0 表示有活跃请求正在使用该节点或其子孙节点，不可淘汰
        self.lock_ref = 0
        self.last_access_time = time.monotonic()
        self.creation_time = time.monotonic()

        self.hit_count = 0
        self.hash_value: Optional[List[str]] = None
        self.event_hash_value: Optional[List[str]] = None
        self.priority = priority

        self.id = TreeNode.counter if id is None else id
        TreeNode.counter += 1

    def __lt__(self, other: TreeNode):
        # 默认用于 heapq 最小堆比较：越久未访问的节点越早被淘汰（LRU）
        return self.last_access_time < other.last_access_time
```

注意注释里的 `extra_key`：如果两个请求输入文本完全一样，但挂载了不同的 LoRA 适配器，它们的 `extra_key` 不同，在树中天然走不同分支，绝不会发生 KV Cache 串味。

### 3.2 前缀匹配与原地分裂：`_match_prefix_helper` 与 `_split_node`

当新请求进入时，调度器调用 `match_prefix()` 从根节点一路向下匹配；如果匹配停在某个节点内部，就调用 `_split_node` 把节点切开：

```python
# python/sglang/srt/mem_cache/radix_cache.py:741-790 (节选)
    def _match_prefix_helper(self, node: TreeNode, key: RadixKey):
        access_time = time.monotonic()
        node.last_access_time = access_time

        # 按 page_size 取前缀第一个分片作为子节点字典的查找键
        child_key = key.child_key(self.page_size)

        value = []
        while len(key) > 0 and child_key in node.children.keys():
            child = node.children[child_key]
            child.last_access_time = access_time
            prefix_len = child.key.match(key, page_size=self.page_size)
            if prefix_len < len(child.key):
                # 部分匹配：把 child 原地拆分为 [0:prefix_len] 和 [prefix_len:]
                new_node = self._split_node(child.key, child, prefix_len)
                value.append(new_node.value)
                node = new_node
                break
            else:
                # 整段匹配：收集显存槽位，继续向下一层匹配剩余 key
                value.append(child.value)
                node = child
                key = key[prefix_len:]
                if len(key):
                    child_key = key.child_key(self.page_size)

        return value, node

    def _split_node(self, key: RadixKey, child: TreeNode, split_len: int):
        # 构造父节点 new_node 承接前半段共享前缀，继承原节点的 lock_ref 与 priority
        new_node = TreeNode(priority=child.priority)
        new_node.hit_count = child.hit_count
        new_node.children = {key[split_len:].child_key(self.page_size): child}
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.key = child.key[:split_len]
        new_node.value = child.value[:split_len].clone()
        # 原 child 退居为子节点，只保留后半段
        child.parent = new_node
        child.key = child.key[split_len:]
        child.value = child.value[split_len:].clone()
        new_node.parent.children[key.child_key(self.page_size)] = new_node
        return new_node
```

### 3.3 引用计数加解锁与最小堆淘汰：`inc_lock_ref`、`dec_lock_ref`、`evict`

```python
# python/sglang/srt/mem_cache/radix_cache.py:642-706 (节选)
    def evict(self, params: EvictParams) -> EvictResult:
        if self.disable:
            return EvictResult()

        num_tokens = params.num_tokens
        # 仅从「无子节点且 lock_ref == 0」的可淘汰叶子集合构造最小堆
        leaves = list(self.evictable_leaves)
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and len(eviction_heap):
            _priority, x = heapq.heappop(eviction_heap)

            # 归还该节点占用的物理 KV 槽位给显存分配器
            self.token_to_kv_pool_allocator.free_segment(x.value, start_pos=0)
            num_evicted += len(x.value)
            self._delete_leaf(x)

            # 如果父节点因此变成了新的无锁叶子，立刻压入堆中继续参与淘汰
            if len(x.parent.children) == 0 and x.parent.lock_ref == 0:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

            # 记录 KV 删除事件（用于同步给外部路由器 / sgl-kv-indexer）
            self.kv_events.record_remove(x)

        return EvictResult(num_tokens_evicted=num_evicted)

    def inc_lock_ref(self, node: TreeNode) -> IncLockRefResult:
        delta = 0
        while node != self.root_node:
            if node.lock_ref == 0:
                # 首次加锁：从可淘汰容量转为受保护容量
                self.evictable_size_ -= len(node.key)
                self.protected_size_ += len(node.key)
                delta -= len(node.key)
            node.lock_ref += 1
            self._update_leaf_status(node)
            node = node.parent
        return IncLockRefResult(delta=delta)
```

注意第 667 行的 `self.kv_events.record_remove(x)` 和 `_insert_helper` 第 848 行的 `self.kv_events.record_store(new_node)`：每当基数树写入或淘汰节点时，SGLang 会产生增量 KV 事件流，实时发布给外部集群路由器（我们在第 3 篇会看到 `sgl-router` 如何消费它）。

---

## 4. HiCache：从 GPU HBM 扩展到 Host RAM 与分布式存储

单卡 GPU 显存（HBM）虽然快，但极其昂贵且容量有限（例如 80GB–192GB，扣除模型权重后留给 KV Cache 的往往只有几十 GB）。在多轮长对话或 Agent 工作流中，用户每隔 30 秒才发下一轮消息，如果显存周转太快，上一轮的 KV Cache 还没等到下一轮就被淘汰了。

为此，SGLang 构建了 **HiCache（Hierarchical KV Cache，分层缓存）**，把 Radix Tree 延伸到三级存储体系：

```text
L1: GPU HBM (TokenToKVPool)        ── 带宽最高 (~3-8 TB/s)，容量最小，直接参与 Attention 计算
        ▲  异步 H2D 加载 (load_back) / D2H 卸载 (write_back / write_through)
        ▼
L2: Host DRAM (HostKVCache 锁页内存) ── 带宽中等 (PCIe Gen5 ~64 GB/s)，容量大 (数百 GB ~ 数 TB)
        ▲  后台线程异步预取 (prefetch_thread) / 异步备份 (backup_thread)
        ▼
L3: 分布式/外部存储 (mem_cache/storage/) ── 容量几乎无限，支持跨机共享
    支持后端：Mooncake Store、HF3FS、LMCache、NIXL、AIBrix、FlexKV、SeaweedFS、File/Mmap 等
```

在当前代码库中，这一体系由三大核心模块协同完成：

1. **`UnifiedRadixCache`**（`python/sglang/srt/mem_cache/unified_radix_cache.py`）：统一管理位于 GPU（Device）与主机内存（Host）的树节点，记录哪些前缀在 GPU 上、哪些前缀已被卸载到 Host RAM 或 L3 存储。
2. **`HiCacheController`**（`python/sglang/srt/managers/cache_controller.py:377`）：负责 GPU 与 Host 之间的异步 DMA 搬运，以及与 L3 存储交互的后台线程池。
3. **`mem_cache/storage/`**：可插拔的 L3 存储后端工厂（`backend_factory.py`），内置 Mooncake、HF3FS、LMCache、NIXL、本地文件等多种实现。

### 核心源码导读：`HiCacheController` 的三种写策略与后台流水线

```python
# python/sglang/srt/managers/cache_controller.py:377-465 (节选)
class HiCacheController:
    def __init__(
        self,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        mem_pool_host: HostKVCache,
        page_size: int,
        ...
        write_policy: str = "write_through_selective",
        io_backend: str = "",
        storage_backend: Optional[str] = None,
        prefetch_threshold: int = 256,
        ...
    ):
        ...
        # 负责 L2 <-> L3 异步交互的后台工作线程
        self.prefetch_thread: Optional[threading.Thread] = None
        self.prefetch_io_aux_thread: Optional[threading.Thread] = None
        self.prefetch_sync_thread: Optional[threading.Thread] = None
        self.backup_thread: Optional[threading.Thread] = None
        ...
        # 按层传输完成计数器：允许 GPU 计算与逐层 KV 拷贝流水线重叠
        self.transfer_layer_id_max = self.mem_pool_device.layer_num
        self.layer_done_counter = LayerDoneCounter(self.transfer_layer_id_max)
        self.mem_pool_device.register_layer_transfer_counter(self.layer_done_counter)

        # 三种写回策略：
        # 1. write_through: 写入 GPU 后立即异步同步到 Host（最稳妥，PCIe 带宽消耗最高）
        # 2. write_through_selective (默认): 仅对命中次数达标的热点前缀异步写穿到 Host
        # 3. write_back: 仅在 GPU 显存淘汰前才写回 Host（PCIe 压力最小，延迟略高）
        if write_policy not in [
            "write_through",
            "write_through_selective",
            "write_back",
        ]:
            raise ValueError(f"Invalid write policy: {write_policy}")
```

下表总结了三种写策略的权衡：

| 写策略 (`write_policy`) | 何时写入 Host RAM | PCIe 带宽开销 | 适用场景 |
| --- | --- | --- | --- |
| `write_through` | 新 KV 生成后立即异步写穿 | 高 | 高复用率、PCIe 充裕的集群 |
| `write_through_selective`（默认） | 前缀被复用（热点）后才写穿 | 中 | 通用生产流量，避免一次性请求污染 Host RAM |
| `write_back` | 仅当 GPU 显存淘汰该叶子前才写回 | 低 | PCIe 带宽紧张或 GPU 容量较大的场景 |

---

## 5. 小结

SGLang 用 `ReqToTokenPool` + `TokenToKVPool` 搭建了高效的显存页表底座，用 `RadixCache` 实现了任意前缀的零拷贝共享、引用计数保护与 LRU 叶子淘汰，再用 `HiCacheController` 和 `UnifiedRadixCache` 把缓存边界从几十 GB 的 GPU HBM 扩展到了 TB 级的 Host DRAM 与分布式存储。

有了这么强大的前缀缓存，下一个自然的问题就是：**如果等待队列里有 50 个新请求，先调度谁、怎么切分长请求、显存不够怎么办？集群里有 10 台机器，怎么把请求发到恰好有缓存的那一台？** 这正是第 3 篇的主题。
