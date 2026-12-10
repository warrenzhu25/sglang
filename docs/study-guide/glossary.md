# 核心术语表（Glossary）

本词典面向通用后端与系统工程师，用最直白的中文解释本指南中涉及的 **LLM 推理核心概念** 以及 **Python / CUDA / Rust 系统底层术语**。

---

## 一、LLM 推理与 SGLang 核心概念

| 术语 | 英文全称 / 对应模块 | 通俗解释 |
| --- | --- | --- |
| **Prefill（预填充）** | Prefill / Extend Phase | 推理的第一阶段：把用户输入的整段 Prompt 一次性并行送进 GPU 计算注意力，生成所有输入 Token 的 KV Cache 并吐出第 1 个输出 Token。特点是**计算密集（Compute-Bound）**。 |
| **Decode（解码）** | Decode Phase | 推理的第二阶段：每一步只输入刚刚生成的 1 个新 Token，读取历史全部 KV Cache 算出下一个 Token，循环往复直到命中停止词。特点是**显存带宽受限（Memory-Bandwidth Bound）**。 |
| **TTFT** | Time To First Token | 首字延迟：从用户发出请求到收到第 1 个字的时间，主要由排队时间和 Prefill 耗时决定。 |
| **TPOT / ITL** | Time Per Output Token | 每词生成延迟：吐字阶段平均每生成一个 Token 的间隔，决定用户看到的打字机流式体验是否顺滑。 |
| **KV Cache** | Key-Value Cache | 注意力机制中每个历史 Token 算出来的 Key 和 Value 矩阵缓存。存下来之后，后续每生成一个新词就不用把历史文本从头再算一遍，是用「显存空间换算力」的核心技术。 |
| **RadixAttention / RadixCache** | `mem_cache/radix_cache.py` | SGLang 提出的基数树前缀缓存技术：把所有请求算过的 KV Cache 按 Token 前缀组织成一棵压缩前缀树，支持零拷贝共享、动态分裂、引用计数锁定（`lock_ref`）和 LRU 叶子淘汰。 |
| **LPM** | Longest Prefix Match | 最长前缀匹配调度策略：优先调度在 `RadixCache` 中命中缓存前缀最长的等待请求，避免不同前缀交替执行导致缓存反复被冲掉（缓存抖动）。 |
| **Chunked Prefill** | 分块预填充 | 把超长 Prompt（如 32K Token）切成多个固定大小的块（如 8K）分步计算，防止单个长请求长时间霸占 GPU 卡死正在 Decode 的在线用户。 |
| **Retract（抢占退回）** | `retract_decode` | 当 GPU 显存被不断变长的 Decode 请求吃光时，调度器挑出部分请求释放其 KV 显存、退回等待队列，等显存有空余后再重新 Prefill 续写，避免整个进程 OOM 崩溃。 |
| **HiCache** | Hierarchical KV Cache (`cache_controller.py`) | 分层 KV 缓存体系：把 KV Cache 从容量有限的 GPU HBM 逐级卸载到 Host DRAM（锁页内存）乃至分布式存储（Mooncake、HF3FS、LMCache、NIXL 等），大幅拉长前缀缓存存活时间。 |
| **Overlap Scheduling** | Zero-Overhead Batch Scheduler (`event_loop_overlap`) | 零开销重叠调度：CPU 在 GPU 计算第 `i` 批的同时提前调度并发射第 `i+1` 批，靠 GPU 常驻缓冲区 `FutureMap` 在设备端直接接力上一批的输出 Token，彻底隐藏 CPU 调度耗时。 |
| **Compressed FSM & Jump-Forward** | 压缩有限状态机与前向跳跃解码 | SGLang 早期在结构化输出上的核心创新：把 JSON 等语法中唯一确定的连续字符（如 `{"name": "`）压缩为单边，直接跳过逐词自回归生成，一步填完并用 Prefill 补齐 KV。 |
| **Constrained Decoding / Bitmask** | 约束解码与词表位掩码 (`xgrammar` / `llguidance`) | 每步采样前，根据语法状态机生成一个紧凑的二进制位掩码（1 bit 对应 1 个词表 Token），在 GPU 上把所有非法 Token 的概率压成 0，确保输出 100% 符合 JSON Schema 或正则。 |
| **Speculative Decoding** | 投机解码（EAGLE / EAGLE-3 / MTP） | 用极轻量的草稿头（Draft）连续猜多个候选 Token（甚至一棵树），再让大模型（Target）仅读 1 遍权重并行验证整棵树，通过无损拒收采样一次吐出多个 Token，打破 Decode 显存带宽墙。 |
| **MLA** | Multi-head Latent Attention | DeepSeek-V2/V3/R1 采用的新型注意力架构，通过低秩压缩把每个 Token 的 KV Cache 压成一个极小的潜在向量，使同样显存能装下数倍并发或超长上下文。 |
| **FlashInfer / FlashMLA** | 高性能注意力算子库 | 专门针对 Paged KV Cache、共享前缀树和 MLA 架构手工极致优化的 CUDA 算子库，直接决定了注意力层的 GPU 硬件利用率。 |
| **MoE & EP** | Mixture of Experts & Expert Parallelism | 混合专家模型（如 DeepSeek-V3 含 256 个专家，每个 Token 只激活其中 8 个）；专家并行（EP）把不同专家分散到多张卡/多台机器上，通过 All-to-All 通信分发和回收 Token。 |
| **DP Attention** | Data Parallel Attention | 针对 MLA+MoE 大模型的并行范式：Attention 层做数据并行（每卡服务不同请求、KV 零冗余），MoE 层做专家并行（全局汇总 Token 吃满专家算力）。 |
| **DeepEP** | `sgl-deep-ep` (`deepep.py`) | 专为 MoE 专家并行打造的超低延迟 All-to-All 通信库，支持高吞吐 Normal 模式（Prefill）和基于 NVSHMEM/RDMA 的微秒级 Low-Latency 模式（Decode）。 |
| **TBO** | Two-Batch Overlap (`two_batch_overlap.py`) | 双微批计算通信重叠：把一个大 Batch 拆成 A、B 两个微批，当微批 A 在网络上做 DeepEP 跨机通信时，GPU 立刻计算微批 B 的 Attention/MoE，把通信延迟藏在计算背后。 |
| **PD Disaggregation** | Prefill-Decode 分离部署 | 把计算密集的 Prefill 和带宽密集的 Decode 拆到两组独立机器上分别扩容，算完 Prefill 后通过 RDMA（Mooncake / NIXL）把 KV Cache 直接推给 Decode 节点，彻底消除两者互相干扰。 |

---

## 二、Python / CUDA / Rust 系统底层术语

| 术语 | 所属领域 | 通俗解释 |
| --- | --- | --- |
| **GIL** | Python | 全局解释器锁（Global Interpreter Lock）：同一时刻一个 Python 进程里只能有一个线程执行 Python 字节码。这就是 SGLang 必须把 Tokenizer、Scheduler、Detokenizer 拆成 3 个独立进程的原因。 |
| **ZeroMQ (ZMQ)** | 进程间通信 | 轻量级高性能异步消息库，支持 `ipc://`（本机 Unix 域套接字）和 `tcp://`，无需中心 Broker 即可在三进程间搭建低延迟 `PUSH/PULL` 流水线。 |
| **uvloop** | Python 异步 | 基于 C 语言 `libuv` 实现的 Python `asyncio` 事件循环替代品，`TokenizerManager` 用它来高并发处理 HTTP 和 SSE 流式连接。 |
| **CUDA Stream** | CUDA / GPU | GPU 上的异步指令队列。同一个 Stream 内的 Kernel 按顺序执行，不同 Stream（如 `schedule_stream` 和 `forward_stream`）可以并发重叠，通过轻量级 `CUDA Event` 做精确依赖同步。 |
| **CUDA Graph** | CUDA / GPU | 把成百上千个零碎的 CUDA Kernel 及其依赖提前录制成一张静态执行图，运行期 CPU 只需 1 次回放（Replay）即可发射整张图，彻底消除 Python 逐个发 Kernel 的 CPU 开销。 |
| **HBM / Pinned Memory (锁页内存)** | 硬件内存 | HBM 是 GPU 芯片旁边的高带宽显存（TB/s 级）；Pinned Memory 是主机内存中禁止被操作系统换出到磁盘的物理页，只有锁页内存才能通过 PCIe DMA 与 GPU 做真正的异步零阻塞拷贝（H2D/D2H）。 |
| **H2D / D2H** | GPU 数据传输 | Host-to-Device（主机内存拷到 GPU 显存）和 Device-to-Host（GPU 显存拷回主机内存）。零开销调度的核心就是尽量减少和隐藏同步 D2H。 |
| **RDMA / NVSHMEM** | 集群高速网络 | 远程直接内存访问技术，允许一台机器的 GPU 显存绕过操作系统内核和 CPU，直接通过 InfiniBand / RoCE 网卡把数据写进另一台机器的 GPU 显存，是 DeepEP 和 PD 分离传输 KV 的基石。 |
| **WAR 屏障** | 并发控制 | Write-After-Read Barrier（写后读屏障）：确保后续的写入/释放操作必须等前一条异步流水线把共享数据读完之后再发生，防止数据竞争。 |
| **Tokio / Rust `sgl-router`** | Rust 后端 | Rust 异步运行时（无 GC 停顿、极低内存与微秒级尾延迟）。SGLang 用 Rust 编写集群路由器 `sgl-router`、前缀索引器 `sgl-kv-indexer` 及高性能服务端组件 `rust/sglang-server`。 |
