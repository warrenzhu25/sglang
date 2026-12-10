# SGLang 原理与源码导读（完整单页版）

> 本文件由分章文档自动汇总，方便在 GitHub 浏览器中一页到底连续阅读。需要离线或 Kindle 阅读可下载 [sglang-study-guide-zh-CN.epub](sglang-study-guide-zh-CN.epub)。

## 目录

- [SGLang 深度技术指南：原理博客、核心源码导读与术语表](#part-0)
- [01. SGLang 运行时架构与零开销重叠调度器](#part-1)
- [02. RadixAttention 前缀树与 HiCache 分层 KV 缓存](#part-2)
- [03. 缓存感知调度、分块预填充与 Rust 路由器](#part-3)
- [04. 超高速结构化输出与投机解码](#part-4)
- [05. GPU 执行层：ModelRunner、算子生态、MoE 优化与 PD 分离](#part-5)
- [06. SGLang vs. vLLM V1 深度架构对比与工程启示](#part-6)
- [核心术语表（Glossary）](#part-7)

---

<a id="part-0"></a>

## SGLang 深度技术指南：原理博客、核心源码导读与术语表

> 基于 SGLang 源码仓库（commit `7b45c74`）编写，面向具备后端或系统开发经验的工程师，用通俗中文拆解大语言模型推理引擎的底层架构与核心代码。

---

## 为什么学习 SGLang？

在大语言模型（LLM）服务领域，**SGLang**（Structured Generation Language）最初以「面向复杂 LLM 程序的前端语言 + 后端运行时」起步，如今已演进为与 **vLLM V1**、**TensorRT-LLM** 并驾齐驱的生产级高性能推理引擎。

相比传统推理框架，SGLang 在以下几个工程维度上最具代表性：

1. **Zero-Overhead Batch Scheduler（零开销重叠调度）**：把第 `i+1` 批的 CPU 调度、内存分配和元数据准备，与第 `i` 批的 GPU 前向计算完全重叠，通过 GPU 侧的 `FutureMap` 接力缓冲区消除高频 CPU-GPU 同步停顿。
2. **RadixAttention（基数树前缀缓存）与 HiCache（分层缓存）**：不再只把 KV Cache 当成一次性用完即丢的显存块，而是用一棵动态分裂、带引用计数和 LRU 淘汰的基数树（Radix Tree）统一管理 GPU 显存、主机内存（DRAM）乃至外部存储（Mooncake、HF3FS、LMCache、NIXL 等）的 KV 缓存。
3. **Cache-Aware Scheduling & Routing（缓存感知调度与路由）**：单机内通过 LPM（最长前缀匹配）排序调度提升显存命中率；集群层面通过 Rust 编写的 `sgl-router` 结合外部 KV 索引器（`sgl-kv-indexer`）与负载感知策略，把同一前缀的请求精准路由到已缓存该前缀的节点。
4. **超高速结构化输出与投机解码**：集成 `xgrammar` / `llguidance` / `outlines` 并支持推理模型思考阶段切换（`ReasonerGrammarObject`），同时在投机解码上原生支持 EAGLE / EAGLE-3 / MTP / DFlash / N-gram 等多代算法与树状并行验证。
5. **面向 DeepSeek-V3/R1 等 MoE 大模型的极致优化**：深度整合 MLA（多头潜在注意力）、DP Attention（注意力数据并行）、DeepEP（专家并行 All-to-All 通信）、TBO（双批次计算通信重叠）以及 Prefill-Decode 分离部署（PD Disaggregation）。

---

## 阅读路线图

本指南共 8 篇，建议按顺序阅读；如果你已经熟悉 LLM 推理基础，也可以按主题跳读：

| 章节 | 文件 | 核心主题 | 适合读者 |
| --- | --- | --- | --- |
| 导读 | [README.md](README.md) | 仓库全景地图、模块职责与三大引擎对比 | 所有读者 |
| 第 1 篇 | [01-architecture-and-zero-overhead-scheduler.md](01-architecture-and-zero-overhead-scheduler.md) | `srt` 三进程 ZMQ 架构、Zero-Overhead 重叠调度与 `FutureMap` | 想理解请求全链路与低延迟调度 |
| 第 2 篇 | [02-radix-attention-and-hierarchical-kv-cache.md](02-radix-attention-and-hierarchical-kv-cache.md) | `RadixCache` 前缀树、引用计数、LRU 淘汰、`ReqToTokenPool` 与 `HiCache` | 想掌握 KV Cache 复用与分层存储 |
| 第 3 篇 | [03-scheduling-chunked-prefill-and-cache-aware-routing.md](03-scheduling-chunked-prefill-and-cache-aware-routing.md) | `SchedulePlanner`（LPM）、`PrefillAdder`（分块预填充）、显存抢占与 Rust `sgl-router` | 想深入单机调度与集群路由 |
| 第 4 篇 | [04-constrained-decoding-and-speculative-execution.md](04-constrained-decoding-and-speculative-execution.md) | 结构化输出（压缩 FSM / Jump-Forward / XGrammar / LLGuidance）与 EAGLE/MTP 投机解码 | 关注 JSON/工具调用与生成加速 |
| 第 5 篇 | [05-model-runner-flashinfer-moe-and-disaggregation.md](05-model-runner-flashinfer-moe-and-disaggregation.md) | `TpModelWorker` / `ModelRunner`、CUDA Graph、FlashInfer/FlashMLA、DeepEP/TBO 与 PD 分离 | 关注 GPU 执行层与大规模集群部署 |
| 第 6 篇 | [06-sglang-vs-vllm-deep-comparison-and-lessons.md](06-sglang-vs-vllm-deep-comparison-and-lessons.md) | SGLang 与 vLLM V1 逐维度架构对比与工程选型建议 | 技术选型与架构师 |
| 附录 | [glossary.md](glossary.md) | LLM 推理与 Python/CUDA/Rust 系统术语通俗词典 | 随时速查 |

---

## 仓库目录全景地图

SGLang 仓库采用 **Python 运行时 + Rust 路由/服务端组件 + 独立高性能 CUDA 算子轮子** 的混合架构：

```text
sglang/
├── python/
│   ├── pyproject.toml                   # 依赖声明：sglang-kernel、flashinfer_python、sgl-deep-ep、sgl-flash-mla 等
│   └── sglang/
│       ├── launch_server.py             # CLI 启动入口
│       ├── kernels/                     # 轻量级 JIT CUDA 算子与算子组封装
│       ├── lang/                        # 前端 DSL（历史 SGLang 编程接口）
│       └── srt/                         # SGLang Runtime 核心运行时（本指南重点）
│           ├── entrypoints/             # HTTP/gRPC Server 与 Engine 启动编排（engine.py）
│           ├── managers/                # 三大常驻进程管理器与调度器
│           │   ├── tokenizer_manager.py # 进程 1：HTTP 接入、分词、请求分发与流式返回
│           │   ├── scheduler.py         # 进程 2：核心调度循环（event_loop_overlap / run_batch）
│           │   ├── detokenizer_manager.py # 进程 3：增量反分词
│           │   ├── overlap_utils.py     # FutureMap 跨步 GPU 中继缓冲区
│           │   ├── schedule_policies/   # LPM / FCFS / DFS / UniBoost 排序策略
│           │   ├── scheduler_components/# PrefillAdder、DP Attention、结果处理器等子组件
│           │   ├── cache_controller.py  # HiCacheController 分层缓存异步搬运控制器
│           │   └── tp_worker.py         # TpModelWorker（封装 ModelRunner）
│           ├── mem_cache/               # KV Cache 内存池与前缀树
│           │   ├── radix_cache.py       # RadixCache 与 TreeNode
│           │   ├── unified_radix_cache.py # 统一分层前缀树（GPU + Host + L3 Storage）
│           │   ├── memory_pool.py       # ReqToTokenPool、MHATokenToKVPool、MLATokenToKVPool
│           │   └── storage/             # HiCache L3 存储后端（Mooncake/HF3FS/LMCache/NIXL 等）
│           ├── constrained/             # 结构化输出约束解码（xgrammar / llguidance / outlines / reasoner）
│           ├── speculative/             # 投机解码（EAGLE / EAGLE-3 / MTP / DFlash / N-gram）
│           ├── model_executor/          # ModelRunner、ForwardBatch 与 CUDA Graph 捕获回放
│           ├── batch_overlap/           # TBO（Two-Batch Overlap）双微批计算通信重叠
│           ├── layers/                  # Attention 后端（FlashInfer/FlashMLA/FA3）与 MoE（DeepEP）
│           └── disaggregation/          # Prefill-Decode 分离部署（Mooncake / NIXL / Mori）
├── sgl-router/                          # Rust 编写的缓存感知与负载均衡路由器（含 sgl-kv-indexer）
└── rust/                                # Rust 扩展与服务端（sglang-server / sglang-processor / sglang-radix-tree）
```

> **关于 `sgl-kernel` 的说明**：在当前仓库（`python/pyproject.toml:84-89`）中，重型预编译 CUDA/C++ 算子以独立 PyPI 包形式发布和引入，包括 `sglang-kernel`、`sgl-deep-ep`、`sgl-deep-gemm`、`sgl-flash-mla`、`sgl-fa3` 以及 `flashinfer_python`；而仓库内的 `python/sglang/kernels/` 则承载轻量级 JIT CUDA 算子与算子注册层。

---

## SGLang vs. vLLM V1 vs. TensorRT-LLM 速览

在正式进入源码前，先用一张表建立三大主流推理引擎的宏观定位（更深入的 SGLang vs. vLLM V1 源码级对比见第 6 篇）：

| 对比维度 | SGLang (`srt`) | vLLM V1 | TensorRT-LLM |
| --- | --- | --- | --- |
| 主导语言与核心形态 | Python 运行时 + Rust 路由/前端 + 独立 CUDA 算子包 | Python 运行时（多进程 ZMQ）+ C++/CUDA 算子 | C++ 核心引擎（TensorRT 编译图）+ Python 封装 |
| 前缀缓存数据结构 | **Radix Tree（基数树）**，支持任意长度动态分裂与分层 HiCache | **块哈希表（Block-Hash APC）**，固定 Block 大小 O(1) 查找 | 块级 KV Cache Reuse（Paged KV Cache） |
| 调度与 GPU 重叠机制 | **Zero-Overhead Overlap**（`event_loop_overlap` + `FutureMap`） | V1 独立 EngineCore 进程 + 异步调度与持久化批处理 | C++ 飞行中批处理（In-flight Batching），CPU 开销极低 |
| 结构化输出 | XGrammar / LLGuidance / Outlines，支持推理模型思考标签切换 | XGrammar / Guidance / Outlines（集成在 V1 结构化输出模块） | XGrammar / Guided Decoding |
| 集群级缓存感知路由 | 原生内置 Rust `sgl-router` + `sgl-kv-indexer` | 依赖外部网关（如 vLLM Production Stack / Dynamo / Gateway） | 依赖 Triton / Dynamo 编排层 |
| MoE 与超大规模模型 | DeepSeek-V3/R1 首发级优化（MLA、DP Attention、DeepEP、TBO、PD 分离） | 快速跟进，生态模型覆盖面最广 | NVIDIA 硬件极致优化（FP8/FP4、定制 TensorRT 算子），编译门槛较高 |
| 典型上手与扩展成本 | 低（纯 PyTorch 模型定义，热启动快） | 低（模型生态最丰富，社区默认标准） | 中高（历史需提前编译 Engine，PyTorch 后端正在简化） |

准备好后，请进入第 1 篇：[SGLang 运行时架构与零开销重叠调度器](01-architecture-and-zero-overhead-scheduler.md)。


---

<a id="part-1"></a>

## 01. SGLang 运行时架构与零开销重叠调度器

## 1. 为什么传统 LLM 推理服务容易出现「GPU 闲着等 CPU」？

如果你写过普通的 Web 后端服务，通常会觉得 CPU 很快、I/O 很慢。但在大语言模型推理中，角色发生了微妙的反转：

一次 Decode（逐词生成）步骤在高端 GPU（如 H100/B200）上可能只需要 **5 到 20 毫秒**。如果在这 10 毫秒里，Python 主进程还要同步干下面这些活：

1. 接收 HTTP 请求、做 JSON 解析和文本分词（Tokenization）；
2. 在等待队列里挑请求、查前缀树、分配显存页、拼装 Batch 张量；
3. 调用 `logits.argmax()` 后立刻把结果拷贝回 CPU，检查有没有命中停止词（EOS）；
4. 把新生成的 Token ID 反分词（Detokenization）成 UTF-8 文本，再通过 SSE 流式写回客户端。

更致命的是 Python 还有 **GIL（全局解释器锁）**。如果 HTTP 服务、分词、调度、GPU 发射和反分词全部挤在同一个 Python 进程里，哪怕只是做一次长文本分词或 JSON 序列化，都会直接卡住 GPU 的 Kernel 发射，导致 GPU 利用率出现明显的「锯齿状空泡（Bubble）」。

SGLang Runtime（简称 **`srt`**）用两招彻底解决这个问题：

- **宏观上（进程隔离）**：把推理服务拆成 **3 个独立进程**，用 **ZeroMQ（ZMQ）IPC** 异步流水线连接，彻底绕开 Python GIL 互锁。
- **微观上（指令级重叠）**：在核心的 `Scheduler` 进程里实现 **Zero-Overhead Batch Scheduler（零开销重叠调度器）**——当 GPU 正在埋头计算第 `i` 批时，CPU 提前把第 `i+1` 批调度好并直接发射到 GPU 队列，彻底隐藏 CPU 调度开销。

---

## 2. `srt` 三进程 ZMQ 流水线架构

当你运行 `python -m sglang.launch_server` 启动服务时，`Engine._launch_subprocesses()` 会拉起如下三类核心进程，它们之间只通过 ZMQ 本地套接字（`ipc://` 或 `tcp://`）传递轻量消息：

```text
客户端 (HTTP / OpenAI API / gRPC)
        │
        ▼
┌────────────────────────────────────────────────────────┐
│ 进程 1：TokenizerManager（主进程，uvloop 异步事件循环） │
│  - 接收 HTTP 请求，解析参数，执行分词（Tokenize）        │
│  - 维护 req_id -> asyncio.Future 映射，流式吐出文本     │
└──────────────┬─────────────────────────────▲───────────┘
               │ ZMQ PUSH -> PULL            │ ZMQ PULL <- PUSH
               │ (TokenizedGenerateReqInput) │ (BatchStrOut)
               ▼                             │
┌─────────────────────────────┐   ┌──────────┴───────────────────┐
│ 进程 2：Scheduler（每张 GPU  │   │ 进程 3：DetokenizerManager    │
│ 一个进程，TP 组内协同）       │   │  - 增量把 Token ID 解码为文本 │
│  - 维护 RadixCache 与显存池  ├──►│  - 处理多字节 UTF-8 截断与     │
│  - 执行零开销重叠调度循环    │   │    Tool Call / 推理标签解析   │
│  - 驱动 TpModelWorker 跑 GPU │   └──────────────────────────────┘
└─────────────────────────────┘   ZMQ PUSH -> PULL (BatchTokenIDOutput)
```

为什么这样拆分如此干净？

- **TokenizerManager** 运行在 `uvloop` 上，擅长处理成千上万的高并发网络长连接，分词和流式回包都在这里完成，绝不阻塞 GPU。
- **Scheduler** 是纯同步的紧凑事件循环（没有 `asyncio` 协程切换开销），只和 Token ID 打交道，完全不碰字符串；多卡张量并行（TP）时，每张卡起一个 `Scheduler` 进程，Rank 0 收请求后广播给同组其他 Rank。
- **DetokenizerManager** 专门处理极其琐碎的增量反分词（例如中文 UTF-8 字符可能跨多个 Token 才能拼完整），把这部分纯 CPU 字符串操作完全剥离出调度热路径。

### 核心源码导读：三进程启动与 ZMQ 信道

先看 `Engine._launch_subprocesses` 如何把三个角色组织起来：

```python
# python/sglang/srt/entrypoints/engine.py:1181-1276 (节选)
    @classmethod
    def _launch_subprocesses(
        cls,
        server_args: ServerArgs,
        init_tokenizer_manager_func: Callable,
        run_scheduler_process_func: Callable,
        run_detokenizer_process_func: Callable,
        port_args: Optional[PortArgs] = None,
        placement_group=None,
    ):
        """Launch the TokenizerManager in the main process, the Scheduler in a subprocess,
        and the DetokenizerManager in another subprocess."""
        ...
        # 1. 为三进程之间的 ZMQ IPC 分配端口/套接字路径
        if port_args is None:
            port_args = PortArgs.init_new(server_args)
        ...
        # 2. 拉起 Scheduler 子进程（多卡 TP/DP 时按 Rank 启动多个）
        scheduler_init_result, scheduler_procs = cls._launch_scheduler_processes(
            server_args, port_args, run_scheduler_process_func, **launch_kwargs
        )
```

再看 `DetokenizerManager.init_ipc_channels`，可以清楚看到 ZMQ `PULL` / `PUSH` 单向无锁管道的连接方式：

```python
# python/sglang/srt/managers/detokenizer_manager.py:100-111
    def init_ipc_channels(self, port_args: PortArgs, server_args: ServerArgs):
        context = zmq.Context(2)
        # 从 Scheduler 拉取每一步生成的 BatchTokenIDOutput
        self.recv_from_scheduler = get_zmq_socket(
            context, zmq.PULL, port_args.detokenizer_ipc_name, True
        )
        # 单 Tokenizer 模式下，反分词后直接推回 TokenizerManager
        if get_serving().tokenizer_worker_num == 1:
            self.send_to_tokenizer = get_zmq_socket(
                context, zmq.PUSH, port_args.tokenizer_ipc_name, False
            )
```

`TokenizerManager`（`python/sglang/srt/managers/tokenizer_manager.py:901-911`）则对称地持有 `zmq.PUSH`（发往 `scheduler_input_ipc_name`）和 `zmq.PULL`（收自 `tokenizer_ipc_name`），形成一个单向闭环流水线。

---

## 3. 零开销重叠调度器（Zero-Overhead Batch Scheduler）

把进程拆开只是第一步。在 `Scheduler` 进程内部，最核心的性能瓶颈在于 **CPU 调度循环与 GPU 异步执行之间的同步点**。

### 3.1 普通循环 vs. 重叠循环

先看普通的同步调度循环（`event_loop_normal`）发生了什么：

```text
普通模式 (event_loop_normal)：串行等待，GPU 出现空泡
CPU: [调度 Batch i] ─► [发射 GPU] ──(干等 GPU 算完并拷回 CPU)──► [处理结果 i] ─► [调度 Batch i+1] ─► [发射 GPU]
GPU:                  [======= 计算 Batch i =======]  (空泡!)                    [====== 计算 Batch i+1 ======]
```

再看 SGLang 默认开启的重叠调度循环（`event_loop_overlap`）：

```text
重叠模式 (event_loop_overlap)：CPU 始终超前 GPU 一步
CPU: [调度 i] ─► [发射 i] ─► [调度 i+1] ─► [发射 i+1] ─► [处理 i 结果] ─► [调度 i+2] ─► [发射 i+2] ─► [处理 i+1 结果]
GPU:            [====== 计算 Batch i ======][====== 计算 Batch i+1 ======][====== 计算 Batch i+2 ======]
```

注意这个精妙的时序差：
- 当 CPU 发射完 `Batch i` 后，**不等待 `Batch i` 算完**，立刻进入下一轮循环去调度并**发射 `Batch i+1`**；
- 等 `Batch i+1` 也已经塞进 GPU 的 CUDA Stream 队列后，CPU 才回头去 `pop_and_process()` 处理上一轮 `Batch i` 的结果（检查停止词、把 Token ID 发给 `DetokenizerManager`）。
- 这样一来，GPU 的命令队列里永远有「下一批」在排队，Kernel 之间无缝衔接，CPU 调度和后处理的耗时被完全隐藏在 GPU 计算时间背后！

### 3.2 核心源码导读：`event_loop_overlap`

打开 `python/sglang/srt/managers/scheduler.py`，对比 `event_loop_normal`（2442 行）和 `event_loop_overlap`（2479 行），逻辑非常直观：

```python
# python/sglang/srt/managers/scheduler.py:2479-2545 (节选)
    @DynamicGradMode()
    def event_loop_overlap(self):
        """A scheduler loop that overlaps the CPU processing and GPU computation."""
        self.enable_skip_finishing_decode = True
        # 结果队列：暂存已经发射到 GPU、但尚未做 CPU 后处理的 (batch, batch_result)
        self.result_queue: Deque[
            Tuple[ScheduleBatch, Union[GenerationBatchResult, EmbeddingBatchResult]]
        ] = deque()

        def pop_and_process():
            # 取出上一轮的 batch 与结果，等待其 D2H 拷贝完成后做后处理并流式发包
            tmp_batch, tmp_result = self.result_queue.popleft()
            self.process_batch_result(tmp_batch, tmp_result)

        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()
            self.tick_elastic_scale()

            # 1. 非阻塞接收来自 TokenizerManager 的新请求
            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            # 2. 特殊情况（如约束解码 FSM 需要同步、或配置了 Prefill 后关闭重叠）需提前处理上一批
            process_last_batch_early = self.should_process_last_batch_early(
                self.last_batch
            )
            if process_last_batch_early:
                pop_and_process()

            # 3. 调度下一批（此时上一批还在 GPU 上跑！）
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # 4. 异步发射当前批到 GPU，把副本和结果句柄压入 result_queue
            if batch:
                batch_result = self.run_batch(batch)
                # WAR（写后读）屏障：防止后续结果处理覆盖本次前向仍需读取的共享状态
                self._apply_war_barrier()
                self.result_queue.append((batch.copy(), batch_result))
            else:
                self._sched_idled = True

            # 5. 现在才回头处理「上一批」的结果，与刚刚发射的「当前批」GPU 计算完全重叠
            if self.last_batch:
                if not process_last_batch_early:
                    pop_and_process()
            elif batch is None:
                self.on_idle()

            # 6. 推进滑动窗口
            self.last_batch = batch
            self.invariant_checker.run(CheckPhase.BUSY, batch)
```

---

## 4. 关键难题：第 `i` 批还没算完，第 `i+1` 批怎么知道输入 Token 是什么？

细心的读者一定会马上想到一个「鸡生蛋」的问题：

在自回归解码中，请求 R 在第 `i+1` 步的输入 Token，正是它在第 `i` 步刚刚生成出来的输出 Token。既然 CPU 在发射 `Batch i+1` 时，根本还没等 `Batch i` 把结果拷回 CPU，**那 CPU 怎么构造 `Batch i+1` 的 `input_ids`？**

SGLang 的解法非常漂亮——**数据留在 GPU 上接力，CPU 只管发占位符和索引**！这就是 `FutureMap`（`python/sglang/srt/managers/overlap_utils.py`）的核心职责：

1. **按请求槽位索引的常驻 GPU 缓冲区**：`FutureMap` 在 GPU 显存中按 `req_pool_size` 预先分配好两个数组：
   - `output_tokens_buf`：存放每个请求最新生成的输出 Token ID；
   - `new_seq_lens_buf`：存放每个请求最新的序列长度（投机解码时单步可能接收多个 Token，长度不一定是 `+1`）。
2. **双 CUDA Stream 协作**：
   - `schedule_stream`：准备下一批的元数据；
   - `forward_stream`：执行模型前向计算。
3. **发布（Publish / Stash）与解析（Resolve）**：
   - 第 `i` 批在 `forward_stream` 上采样出新 Token 后，直接把新 Token 写入 GPU 上的 `output_tokens_buf[req_pool_idx]`（`FutureMap.stash` / `publish`），**完全不需要经过 CPU**；
   - 第 `i+1` 批发射前，`forward_stream` 只需等待 `schedule_stream`（GPU 内部事件同步，微秒级），然后调用 `resolve_forward_inputs(batch, self.future_map)` 直接在 GPU 上从 `output_tokens_buf` 把真正的 `input_ids` 搬进前向输入张量；
   - 与此同时，如果某个请求其实在第 `i` 批已经命中了 EOS 停止词，第 `i+1` 批会多算 1 个无效 Token（称为 **1-token overshoot**），等 `pop_and_process()` 发现它已结束时直接丢弃这 1 个多余结果并回收显存。用极小的冗余计算（< 1%），换取全链路零同步停顿！

### 核心源码导读：`FutureMap` 与 `run_batch`

先看 `FutureMap` 的核心缓冲区定义：

```python
# python/sglang/srt/managers/overlap_utils.py:313-366 (节选)
class FutureMap:
    """Always-on pool-indexed relay for cross-iter values. Forward writes via
    publish/stash; next iter reads via resolve_forward_inputs / resolve_seq_lens_cpu.
    """

    def __init__(
        self,
        device: torch.device,
        spec_algo: SpeculativeAlgorithm,
        req_to_token_pool: ReqToTokenPool,
        needs_cpu_seq_lens: bool = True,
        needs_confidence_relay: bool = False,
    ):
        self.device = device
        self.req_pool_size = req_to_token_pool.req_to_token.shape[0]

        # 按 req_pool_idx 索引的 GPU 常驻接力缓冲区（slot 0 留作 CUDA Graph padding 槽）
        self.output_tokens_buf = torch.empty(
            (self.req_pool_size,), dtype=torch.int64, device=self.device
        )
        self.new_seq_lens_buf = torch.empty(
            (self.req_pool_size,), dtype=torch.int64, device=self.device
        )
        # CUDA 平台上额外准备锁页内存 + 私有 D2H Stream，异步拉取长度信息
        if _is_cuda:
            self.new_seq_lens_cpu_pinned = torch.empty(
                (self.req_pool_size,), dtype=torch.int64, pin_memory=True
            )
            self.fwd_prepare_d2h_stream = torch.get_device_module(self.device).Stream(
                priority=envs.SGLANG_PLB_STREAM_PRIORITY.get()
            )
```

再看 `Scheduler.run_batch` 中如何把 `schedule_stream`、`forward_stream` 与 `future_map` 串联起来：

```python
# python/sglang/srt/managers/scheduler.py:6163-6217 (节选)
                with self.forward_stream_ctx:
                    # 1. GPU 内部同步：等待 schedule_stream 把本批元数据准备完毕
                    self.forward_stream.wait_stream(self.schedule_stream)
                    # 2. 在 GPU 上把上一批暂存在 future_map 里的真实输出 Token 解析为本批输入
                    input_ids_from_graph = self.resolve_forward_inputs(
                        batch, self.future_map
                    )

                    with self._forward_isolation(batch, overlap=True):
                        future_indices = batch.req_pool_indices
                        ...
                        # 3. 执行模型前向计算（异步发射 CUDA Kernel / 回放 CUDA Graph）
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, **fwd_kwargs
                        )
                        # 4. 非投机解码场景：直接把新序列长度发布到 future_map 供下一批读取
                        if batch.spec_algorithm.is_none() and not input_ids_from_graph:
                            self.future_map.publish(future_indices, batch.seq_lens + 1)
                        ...
                        # 5. 记录拷贝完成事件，并把本批新生成的 Token 写入 future_map
                        batch_result.copy_done = self.device_module.Event()
                        self._relay_forward_payload(batch, future_indices, batch_result)
```

---

## 5. 小结：这一层架构带来了什么？

| 机制 | 解决的核心痛点 | 关键源码位置 |
| --- | --- | --- |
| 三进程 ZMQ 架构 | 消除 HTTP、分词、反分词与 Python GIL 对 GPU 调度的阻塞 | `entrypoints/engine.py:1181`、`detokenizer_manager.py:100` |
| `event_loop_overlap` | 隐藏 CPU 调度与后处理时间，消除 GPU 步间空泡 | `managers/scheduler.py:2479-2545` |
| `FutureMap` GPU 接力 | 在不等待上一批拷贝回 CPU 的前提下，让下一批在 GPU 侧直接拿到真实输入 Token | `managers/overlap_utils.py:313-366`、`scheduler.py:6163-6217` |
| `should_process_last_batch_early` | 遇到需要严格同步状态（如部分约束解码 FSM）时优雅退化为提前处理，保证正确性 | `managers/scheduler.py:2547-2571` |

理解了请求的「高速公路」之后，下一篇我们深入 SGLang 最负盛名的核心发明——**RadixAttention 基数树前缀缓存与 HiCache 分层显存管理**。


---

<a id="part-2"></a>

## 02. RadixAttention 前缀树与 HiCache 分层 KV 缓存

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


---

<a id="part-3"></a>

## 03. 缓存感知调度、分块预填充与 Rust 路由器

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


---

<a id="part-4"></a>

## 04. 超高速结构化输出与投机解码

## 1. 结构化输出（Constrained Decoding）：从「逐词试错」到「微秒级位掩码」

在 Agent、工具调用（Function Calling）和企业级工作流中，我们常常要求大模型必须输出严格合法的 **JSON Schema** 或 **正则表达式**（例如 `{"name": "张三", "age": 28}`）。

如果只靠 Prompt 提醒「请务必输出合法 JSON」，模型仍然有 1%–5% 的概率多打一个逗号或漏掉右括号，导致下游解析崩溃。

**约束解码（Constrained Decoding）** 的本质非常直接：
在每一步采样前，根据语法状态机判断当前词表（比如 128,000 个 Token）里**哪些 Token 合法、哪些非法**，把所有非法 Token 的 logits 强行设为负无穷（`-inf`），保证模型 100% 只能采出符合语法的 Token。

听起来简单，但朴素实现有两个致命性能坑：

1. **逐 Token 遍历词表太慢**：每生成 1 个词就在 Python 里遍历 128,000 个 Token 做正则匹配，CPU 耗时可能高达几十毫秒，比 GPU 前向还慢；
2. **浪费算力在固定模板上**：JSON 里的 `{"name": "`、`", "age": ` 这些字段名和标点其实是完全确定的，根本没必要让大模型一个词一个词地猜。

SGLang 在这个问题上经历了两代极具代表性的技术演进：

### 第一代：压缩有限状态机（Compressed FSM）与 Jump-Forward Decoding

SGLang 早期论文提出的经典创新是 **Compressed FSM + Jump-Forward Decoding（前向跳跃解码）**：

- 当有限状态机（FSM）进入一串**只有唯一出边**的确定性状态链（比如 `{"name": "`）时，把这串连续字符压缩成一条单边；
- 解码到达这里时，直接**跳过 GPU 的自回归生成**，一次性把 `{"name": "` 整段塞进序列，再用一次并行 Prefill（且能复用 RadixCache！）把 KV 补齐，直接跳到需要模型真正思考的字段值位置。
- 这种思路至今仍保留在如 `inkling2_grammar.py:229`（`try_jump_forward`）等特定语法后端中，且对于 JSON 模板占比高的任务能把吞吐提升 2–3 倍。

### 第二代（当前主力）：XGrammar / LLGuidance 零开销位掩码引擎

随着现代模型词表越来越大、语法越来越复杂（支持嵌套 JSON、EBNF、递归结构，超出普通正则 FSM 表达能力，需要下推自动机 PDA），以及需要与 **Overlap Scheduler（零开销重叠调度）** 和 **推理模型思考阶段（`<think>...</think>`）** 完美配合，SGLang 当前在 `python/sglang/srt/constrained/` 下构建了高度统一的插件化约束解码架构：

| 后端模块 | 底层引擎 | 核心优势 | 适用场景 |
| --- | --- | --- | --- |
| `xgrammar_backend.py` | **XGrammar** (C++ 下推自动机) | 上下文无关 Token 预分类 + 极致紧凑的 **int32 Bitmask（位掩码）** + GPU 融合 Masked Kernel，单步掩码开销 < 50 微秒 | **默认首选**，高并发 JSON Schema / EBNF / Regex |
| `llguidance_backend.py` | **LLGuidance** (Rust Earley 解析器) | 编译极快（毫秒级冷启动），支持极复杂语法与约束组合 | 动态 Schema 变化频繁、对编译首字延迟敏感的场景 |
| `outlines_backend.py` | **Outlines** | 经典正则 FSM 实现 | 兼容存量 Outlines 配置 |
| `reasoner_grammar_backend.py` | **ReasonerGrammarObject** | 包装任意后端：思考阶段（`<think>` 内）放开约束，检测到 `</think>` 后无缝激活 JSON 约束 | DeepSeek-R1、QwQ 等推理模型做结构化输出 |

### 核心源码导读：`BaseGrammarObject`、`XGrammarGrammar` 与 `GrammarManager`

先看统一的抽象接口 `BaseGrammarObject`——所有后端都必须实现 **分配位掩码 -> CPU 填充位掩码 -> 异步拷到 GPU -> GPU 原地应用掩码** 四个原语，并且支持 **`rollback(k)`**（为了兼容投机解码拒收 Token 后的状态回滚！）：

```python
# python/sglang/srt/constrained/base_grammar_backend.py:72-116 (节选)
class BaseGrammarObject:
    def accept_token(self, token: int) -> None:
        """推进语法状态机接受一个新采样的 token。"""
        raise NotImplementedError()

    def rollback(self, k: int):
        """回滚最近 k 个 token（投机解码验证失败回退、或重试时使用）。"""
        raise NotImplementedError()

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        raise NotImplementedError()

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        raise NotImplementedError()

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        raise NotImplementedError()
```

再看 `XGrammarGrammar` 如何用极低开销实现位掩码和异步拷贝：

```python
# python/sglang/srt/constrained/xgrammar_backend.py:161-175
    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        # 1 个 bit 表示 1 个词表 Token，128K 词表仅需 16 KB 内存！
        return _allocate_token_bitmask(vocab_size, batch_size)

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        # C++ 层直接把当前状态合法 Token 写入第 idx 行的 bitmask
        self.matcher.fill_next_token_bitmask(vocab_mask, idx)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        # 非阻塞 H2D 异步拷贝，与 GPU 前向计算重叠
        return vocab_mask.to(device, non_blocking=True)

    def apply_vocab_mask(self, logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        # 调用融合 CUDA Kernel 原地把非法 bit 对应的 logits 置为 -inf
        _apply_token_bitmask(logits, vocab_mask)
```

而在调度层面，`GrammarManager`（`python/sglang/srt/constrained/grammar_manager.py:39`）维护了一个独立的 `grammar_queue` 和后台编译线程池：
- 新请求带着 JSON Schema 进来时，**不会阻塞 GPU 调度循环**，而是放入 `grammar_queue` 在后台线程异步编译（已编译过的相同 Schema 直接复用缓存对象 `ctx`，通过 `.copy()` 创建轻量级 Matcher）；
- 多卡 TP/DP/CP 环境下，`GrammarManager` 通过 CPU 通信组保证所有 Rank 对「哪些请求的语法已经编译就绪」达成完全一致，避免分布式死锁。

---

## 2. 投机解码（Speculative Decoding）：打破 Decode 的「显存带宽墙」

为什么大语言模型生成文字（Decode）这么慢？

本质上，Decode 阶段是典型的 **Memory-Bandwidth Bound（显存带宽受限）**：每生成 **1 个 Token**，GPU 都必须把几百 GB 的模型权重从 HBM 显存完整读进计算单元一遍，而真正做的浮点乘加（FLOPs）却少得可怜，Tensor Core 大部分时间都在空等数据搬运。

**投机解码（Speculative Decoding）** 的核心直觉是「**用廉价草稿模型猜多个词，用大模型一次并行验收**」：

```text
传统自回归：读 4 遍大模型权重 -> 生成 4 个 Token（耗时 4T）
投机解码：
  1. Draft（起草）：用极轻量的 Draft 头/小模型连续猜 4~8 个候选 Token（甚至猜出一棵候选树！）
  2. Verify（验证）：大模型仅读 1 遍权重，并行验证整棵候选树上的所有 Token
  3. Accept（接受）：用无损拒收采样（Rejection Sampling）挑出与原模型分布 100% 等价的最长合法路径
  -> 读 1 遍大模型权重，平均一次吐出 2.5 ~ 4.5 个 Token，延迟直接降低 2~3 倍！
```

### 2.1 SGLang 支持的投机解码全家桶

查看 `python/sglang/srt/speculative/spec_info.py:45-61`，可以看到 SGLang 原生内置了极为丰富的投机算法枚举，并支持插件注册：

```python
# python/sglang/srt/speculative/spec_info.py:45-61
class SpeculativeAlgorithm(Enum):
    DFLASH = auto()         # 并行扩散/块级起草算法
    UNO = auto()
    DSPARK = auto()
    DFLY = auto()
    EAGLE = auto()          # EAGLE / EAGLE-2：复用目标模型最后一层 hidden states 的轻量级 Draft
    EAGLE3 = auto()         # EAGLE-3：融合多层特征（低/中/高层 hidden states），接受率更高
    FROZEN_KV_MTP = auto()  # 冻结 KV 的多 Token 预测（MTP）
    STANDALONE = auto()     # 传统独立小模型起草
    NGRAM = auto()          # 无模型 N-gram 历史检索起草（适合代码编辑/文档改写）
    NONE = auto()
```

> **提示**：DeepSeek-V3/R1 原生训练自带的 **MTP（Multi-Token Prediction）** 权重头，在 SGLang 中也复用高度优化的 EAGLE 架构通道（通过 `_RESERVED_ALIASES` 映射或 `FROZEN_KV_MTP`）执行，无需额外训练草稿模型就能开箱提速！

### 2.2 EAGLE / EAGLE-2 / EAGLE-3 的树状起草与验证流水线

以生产中最常用的 **EAGLE / EAGLE-3**（核心实现位于 `python/sglang/srt/speculative/eagle_worker_v2.py`）为例，单步执行分为三段紧密衔接的流水线：

```text
                 ┌───────────────────────────────────────────┐
                 │  1. draft()  [eagle_worker_v2.py:757]     │
                 │  - 消费上一轮 Target 留下的 hidden_states  │
                 │  - 在 CUDA Graph 中跑 k 步轻量级 Draft     │
                 │  - 动态剪枝构造 Top-K 候选树 (Tree Mask)   │
                 └─────────────────────┬─────────────────────┘
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │  2. verify() [eagle_worker_v2.py:2296]    │
                 │  - Target 大模型带 Tree Attention Mask     │
                 │    一次性前向并行验证整棵候选树             │
                 │  - 执行无损树状采样，确定最长接受路径       │
                 │  - 立即触发 on_publish 写回 FutureMap！    │
                 └─────────────────────┬─────────────────────┘
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │  3. draft_extend() [eagle_worker_v2.py:1117]│
                 │  - 把本轮被接受的 Token 喂回 Draft 模型    │
                 │    更新 Draft 的 KV Cache 状态             │
                 │  - 与下一轮 CPU 调度完全重叠执行！          │
                 └───────────────────────────────────────────┘
```

### 2.3 核心源码导读：`EAGLEWorkerV2.draft` 与重叠发布钩子

仔细看 `eagle_worker_v2.py:757-840`，Draft 阶段同样全面拥抱 CUDA Graph，并且通过 `build_eagle_verify_input` 构建树状注意力掩码：

```python
# python/sglang/srt/speculative/eagle_worker_v2.py:757-840 (节选)
    def draft(self, batch: ScheduleBatch, *, with_topology: bool = False):
        draft_input: EagleDraftInput = batch.spec_info
        # 1. 准备 Draft 前向元数据，判断是否命中预捕获的 Decode CUDA Graph
        forward_batch, can_run_decode_cuda_graph, iteration_ids = prepare_for_draft(
            draft_input,
            self.req_to_token_pool,
            batch,
            self.cuda_graph_runner,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
            ...
        )
        ...
        # 2. 运行多步 Draft 起草（优先走 CUDA Graph，消除多步小 Kernel 发射延迟）
        if can_run_decode_cuda_graph:
            parent_list, top_scores_index, draft_tokens, draft_probs = (
                self.cuda_graph_runner.execute(forward_batch)
            )
        else:
            parent_list, top_scores_index, draft_tokens, draft_probs = (
                self.draft_forward(
                    forward_batch,
                    greedy=forward_batch.sampling_info.facts.all_greedy,
                )
            )

        # 3. 根据草稿节点的父子关系和得分，构造 Target 模型验证所需的 Tree Mask 与输入
        verify_input = build_eagle_verify_input(
            batch,
            draft_input,
            parent_list,
            top_scores_index,
            draft_tokens,
            draft_probs,
            target_worker=self.target_worker,
            topk=self.topk,
            num_steps=self.speculative_num_steps,
            num_draft_tokens=self.speculative_num_draft_tokens,
            tree_mask_mode=self.tree_mask_mode,
            device=self.device,
        )
```

还记得第 1 篇 `scheduler.py:6180-6187` 里的那句注释吗？

```python
# Spec_v2 fires on_publish mid-worker (between verify and draft_extend)
# so schedule prep can overlap with draft_extend.
```

这是一个极其精妙的系统优化：在 `verify()` 刚算出每个请求本轮真正接受了几个 Token 后，**不等 `draft_extend()` 跑完**，立刻通过 `on_publish` 回调把新长度写入 `FutureMap` 并记录 `publish_ready` 事件。这样 CPU 就能在 GPU 跑 `draft_extend()` 的同时，提前拉取新长度并调度下一批，把投机解码和 Zero-Overhead Overlap 调度无缝拧成一股绳！

---

## 3. 小结

- **结构化输出**：从早期的 Compressed FSM + Jump-Forward 演进到当前以 `XGrammar` / `LLGuidance` 为主力的微秒级位掩码流水线，并原生支持 `ReasonerGrammarObject` 推理思考阶段切换与投机回滚（`rollback`）。
- **投机解码**：`EAGLEWorkerV2` 通过 CUDA Graph 加速多步树状起草、Target 树状并行验证，以及在 `verify` 与 `draft_extend` 之间提前发布 `FutureMap`，把单请求的 Decode 延迟压到极致。

下一篇，我们将下潜到最底层的 **GPU 执行引擎、Attention / MoE 算子栈与 Prefill-Decode 分离部署架构**。


---

<a id="part-5"></a>

## 05. GPU 执行层：ModelRunner、算子生态、MoE 优化与 PD 分离

如果说前四篇讲的是推理引擎的「大脑」（调度、缓存、路由、语法与投机），那么这一篇就是它的「肌肉与血管」——看一个 `ScheduleBatch` 究竟怎么落到 GPU 上跑出接近硬件理论极限的算力和带宽。

---

## 1. 执行层两级封装：`TpModelWorker` 与 `ModelRunner`

在每个 `Scheduler` 进程内部，GPU 计算由两层对象协同驱动：

1. **`TpModelWorker`**（`python/sglang/srt/managers/tp_worker.py:296`）：面向调度器的适配器。它把调度器传来的 `ScheduleBatch` 转换成面向底层的 `ForwardBatch`，处理模型配置、多模态/Tokenizer 绑定、投机解码中的 Draft/Target 协调，并调用 `self.model_runner.forward()`。
2. **`ModelRunner`**（`python/sglang/srt/model_executor/model_runner.py:370`）：真正掌控 GPU 硬件资源的执行器。它的核心职责包括：
   - 初始化分布式进程组（TP / PP / DP / EP / CP）；
   - 加载模型权重（支持 Safetensors、FP8/FP4/AWQ/GPTQ 量化、在线权重热更新）；
   - 分配 `ReqToTokenPool` 和 `TokenToKVPool` 显存池；
   - 选择并初始化最适合当前模型与 GPU 架构的 **Attention 后端**；
   - 在启动阶段预捕获 **CUDA Graph**，并在运行期决定走 Eager 模式还是 Graph 回放模式。

---

## 2. CUDA Graph 捕获与回放：消灭数千次 Python Kernel 发射延迟

一个 60~80 层的 Transformer 模型，单次 Decode 前向需要发射 **数百甚至上千个细碎的 CUDA Kernel**（RMSNorm、RoPE、Attention、Linear、AllReduce 等）。如果每一步都靠 Python 逐行调用 PyTorch 发射 Kernel，单是 CPU 侧的发射开销就可能超过 3~5 毫秒，在中小 Batch 下甚至比 GPU 实际算力耗时还长！

**CUDA Graph** 的原理类似数据库的「预编译存储过程」：

1. **启动期捕获（Capture）**：针对一组预设的 Batch Size（如 `[1, 2, 4, 8, 16, 32, 64, 128, 256]`），预先分配静态输入/输出显存缓冲区（`DecodeInputBuffers`），在录制模式下跑一遍完整的前向计算，把成百上千个 CUDA Kernel 及其依赖关系固化成一张静态图。
2. **运行期回放（Replay）**：收到实际 Batch（比如 13 个请求）时，向上对齐到最近的图档位（16，多出的 3 个 Padding 槽位指向第 2 篇提到的 `ReqToTokenPool` 第 0 行安全哑元行），把真实输入拷贝进静态缓冲区，然后 CPU 只需发 **1 次 `graph.replay()`** 就能触发整张图在 GPU 上全速狂飙！

在 SGLang 中，CUDA Graph 运行器位于 `python/sglang/srt/model_executor/runner/`：
- **`DecodeCudaGraphRunner`**（`decode_cuda_graph_runner.py:278`）：负责 Decode 阶段的全图捕获与回放，同时支持 LoRA 变体图、投机验证图以及 Two-Batch Overlap 插件；
- **`PrefillCudaGraphRunner`**（`prefill_cuda_graph_runner.py`）：支持对固定分段长度的 Prefill / 分段图（Piecewise CUDA Graph）进行捕获，进一步压低短 Prompt 首字延迟。

```python
# python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:278-291
class DecodeCudaGraphRunner(BaseCudaGraphRunner):
    """Decode-phase CUDA graph runner.

    Owns: static input buffers (DecodeInputBuffers), capture-bs list,
    attention backend, two-batch-overlap plugin, DeepEP adapter, and the
    pluggable self.backend that handles the actual capture/replay.
    """
```

---

## 3. 算子栈全景：`sglang-kernel`、FlashInfer 与 FlashMLA

SGLang 之所以能在 NVIDIA Hopper（H100/H200）、Blackwell（B200）以及 AMD ROCm 等硬件上持续刷新吞吐纪录，很大程度上归功于其高度模块化的算子生态（依赖声明见 `python/pyproject.toml:41,84-89`）：

| 算子层 / 包名 | 仓库内集成位置 | 核心职责 |
| --- | --- | --- |
| **`sglang-kernel`** + `python/sglang/kernels/` | 预编译 AOT 轮子 + 轻量 JIT CUDA 算子 | 融合 RMSNorm、RoPE、FP8/FP4 量化 GEMM、Fused MoE、投机采样与树状验证核函数 |
| **`flashinfer_python`** | `layers/attention/flashinfer_backend.py`、`flashinfer_mla_backend.py` | 高性能 Paged Attention 与 Radix 树共享前缀（Cascade/Ragged Attention），兼顾 Prefill 与 Decode |
| **`sgl-flash-mla`** | `layers/attention/flashmla_backend.py` | 专为 DeepSeek-V2/V3/R1 的 **MLA（多头潜在注意力）** 定制的 Hopper/Blackwell 极致解码核函数 |
| **`sgl-fa3`** / `trtllm` / `triton` | `layers/attention/flashattention_backend.py`、`trtllm_mla_backend.py`、`triton_backend.py` | FlashAttention-3、TensorRT-LLM 融合核以及跨平台 Triton 回退实现 |
| **`sgl-deep-gemm`** | MoE / Linear 量化层 | 面向 FP8 分块缩放（Block-wise FP8）矩阵乘的 JIT 高性能 GEMM |

所有 Attention 后端都遵循统一的 `AttentionBackend` 抽象（`layers/attention/base_attn_backend.py`），通过 `attention_registry.py` 按硬件型号和模型架构自动择优，业务层和调度器完全无需关心底层跑的是 FlashInfer 还是 FlashMLA。

---

## 4. DeepSeek-V3 / R1 时代的三大系统级杀器

像 DeepSeek-V3/R1 这样的超大规模 MoE 模型（671B 总参数、256 个路由专家、MLA 注意力），直接打破了传统 Dense 模型的并行范式。如果还是简单做 8 卡 Tensor Parallelism（TP=8）：
- MLA 的 KV Cache 在 TP 组内会被重复存 8 份，显存白白浪费；
- 每个 Decode Batch 里的请求数有限，256 个专家分摊到的 Token 太少，MoE 的矩阵乘算力利用率暴跌。

SGLang 针对超大规模 MoE 打造了三套组合拳：

### 4.1 DP Attention（注意力数据并行）

在 Attention 层采用 **Data Parallelism（数据并行）**，而在 MoE FFN 层采用 **Expert Parallelism（专家并行）**：
- 每张 GPU 各自服务完全不同的请求子集，**KV Cache 零冗余**（每份 KV 只存 1 次），总并发 Batch Size 扩大 `DP` 倍；
- 到了 MoE 层之前，所有 DP Rank 通过全局同步把各自的 Token 汇总/分发给对应的专家，让每个专家都能吃满大 Batch 的算力！
- 核心协调逻辑位于 `python/sglang/srt/managers/scheduler_components/dp_attn.py`：即使某个 DP Rank 当前没有请求，也会通过 `exchange_sync_rows` 协同走完空步（Idle Batch），防止 MoE 层的跨卡集合通信死锁。

### 4.2 DeepEP（超低延迟专家并行 All-to-All 通信）

MoE 层的性能瓶颈在于把 Token 路由给分布在不同节点/GPU 上的专家（**Dispatch**），算完再把结果传回来（**Combine**）。传统的 NCCL All-to-All 在小数据包、高并发下延迟极高。

SGLang 深度集成了 **`sgl-deep-ep`**（封装于 `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:1186` 的 `DeepEPDispatcher`），并针对推理的两阶段提供双模式自动切换：
- **Normal 模式（面向 Prefill）**：高吞吐模式，走 NVLink + RDMA 流水线，最大化大 Token 批量的带宽利用率；
- **Low-Latency 模式（面向 Decode）**：纯 RDMA/NVSHMEM 异步零拷贝原语，通过 `return_recv_hook` 支持通信与计算重叠，把跨机专家通信延迟压到微秒级。

```python
# python/sglang/srt/layers/moe/token_dispatcher/deepep.py:1186-1240 (节选)
class DeepEPDispatcher(BaseDispatcher):
    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        ...
        deepep_mode: DeepEPMode = DeepEPMode.AUTO,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        runner_backend=None,
    ):
        ...
        # 自动初始化两套后端：Decode 用 Low-Latency（微秒级），Prefill 用 Normal（高吞吐）
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher = low_latency_impl_cls(
                return_recv_hook=return_recv_hook, **common_kwargs
            )
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher = normal_impl_cls(
                async_finish=async_finish, **common_kwargs
            )
```

### 4.3 Two-Batch Overlap（TBO，双微批计算通信重叠）

即便有了 DeepEP，跨节点 All-to-All 通信依然需要几十到几百微秒。如果单批数据干等通信完成才算下一层，GPU Tensor Core 就会出现大量空转。

**TBO（Two-Batch Overlap）**（实现位于 `python/sglang/srt/batch_overlap/two_batch_overlap.py:504` 的 `TboForwardBatchPreparer`）把一个大的 `ForwardBatch` 水平切分成 **`child_a` 和 `child_b` 两个微批（Micro-batch）**：

```text
时间轴 ──────────────────────────────────────────────────────────────►
微批 A: [Attention A] ─► [DeepEP Dispatch A (通信)] ────────► [MoE 计算 A] ─► [Combine A]
微批 B:                  [Attention B (计算!)]     ─► [Dispatch B (通信)] ─► [MoE 计算 B]
```

当微批 A 正在网络上做 DeepEP 跨机通信时，GPU 的计算单元一刻不闲着，立刻去算微批 B 的 Attention 或 MoE！这种 Ping-Pong 双缓冲把通信延迟几乎完全隐藏在计算背后。

```python
# python/sglang/srt/batch_overlap/two_batch_overlap.py:565-586 (节选)
        # 将当前 ForwardBatch 按 tbo_split_seq_index 切分为两个独立微批 child_a 和 child_b
        child_a = cls.filter_batch(
            batch,
            start_token_index=0,
            end_token_index=tbo_split_token_index,
            start_seq_index=0,
            end_seq_index=(
                batch.tbo_split_seq_index + 1
                if is_enable_two_chunk
                else batch.tbo_split_seq_index
            ),
            ...
        )
        child_b = cls.filter_batch(
            batch,
            start_token_index=tbo_split_token_index,
            end_token_index=batch.input_ids.shape[0],
            start_seq_index=batch.tbo_split_seq_index,
            end_seq_index=batch.batch_size,
            ...
        )
```

---

## 5. Prefill-Decode 分离部署（PD Disaggregation）

最后一个架构级演进是 **PD 分离（Prefill-Decode Disaggregation）**。

为什么大厂在生产集群上普遍走向 PD 分离？因为 Prefill 和 Decode 的硬件画像截然相反：

| 阶段 | 性能瓶颈 | 理想并行与批大小 | 混部时的互相干扰 |
| --- | --- | --- | --- |
| **Prefill（预填充）** | 计算密集（Compute-Bound） | 较小 TP、大 Chunk，追求极低 TTFT | 抢占算力导致正在 Decode 的用户卡顿 |
| **Decode（解码）** | 带宽与显存密集（Memory-Bound） | 大 DP + EP、超大 Batch，追求极高吞吐与平稳 TPOT | 挤占显存导致新 Prefill 排队 |

SGLang 在 `python/sglang/srt/disaggregation/` 下实现了完备的生产级 PD 分离架构：

```text
                        ┌──────────────────────┐
                        │  Rust sgl-router     │
                        │  (同时下发 P 和 D)    │
                        └────┬────────────┬────┘
                             │            │
                             ▼            ▼
┌─────────────────────────────────┐  ┌─────────────────────────────────┐
│ Prefill 实例 (prefill.py)        │  │ Decode 实例 (decode.py)          │
│ 1. PrefillBootstrapQueue 握手    │  │ 1. DecodePreallocQueue 预分配KV │
│ 2. 跑 Prefill 计算 + 采出第1个词 │  │ 2. DecodeTransferQueue 异步拉取 │
│ 3. 通过 RDMA 把 KV 直推给 Decode │═►│ 3. 收到后无缝接入 Decode Batch  │
└─────────────────────────────────┘  └─────────────────────────────────┘
         ▲  高速传输后端：Mooncake Transfer Engine / NIXL / Mori  ▲
```

从源码中可以看到几个非常硬核的工程设计：
- **双端解耦队列**：Prefill 侧有 `PrefillBootstrapQueue`（`disaggregation/prefill.py:321`），Decode 侧有 `DecodePreallocQueue`（`disaggregation/decode.py:512`）和 `DecodeTransferQueue`（`disaggregation/decode.py:3441`），先握手预分配目标显存地址，再由 Prefill 侧执行零拷贝 RDMA 单边写入；
- **前缀缓存提前发送（Early Send）**：在 `scheduler.py:6140-6145` 中，如果 Prefill 实例在自己的 `RadixCache` 命中了长前缀，它会在计算剩余后缀的同时**提前把已缓存前缀的 KV 发给 Decode 节点**，把网络传输和 Prefill 计算完全重叠；
- **多传输引擎与在线角色切换**：原生支持 **Mooncake**（`disaggregation/mooncake/conn.py:254` 的 `MooncakeKVManager`）、**NIXL**（NVIDIA Inference Xfer Library）和 **Mori**，并且 `MooncakeKVManager` 甚至支持 `supports_role_switch = True`，允许集群根据昼夜流量波动，在不重启进程的情况下动态把一台机器从 Prefill 角色切换为 Decode 角色！

---

## 6. 小结

SGLang 的底层执行栈是一个高度协同的「系统工程杰作」：
- 单卡层面靠 `DecodeCudaGraphRunner` + `sglang-kernel` / `FlashInfer` / `FlashMLA` 榨干每一滴算力与显存带宽；
- 多卡 MoE 层面靠 **DP Attention + DeepEP + TBO** 破解显存冗余与跨机通信墙；
- 集群层面靠 **PD 分离 + Mooncake/NIXL RDMA 直传** 彻底消除 Prefill 与 Decode 的相互干扰。

下一篇，我们将把 SGLang 与另一大开源王者 **vLLM V1** 放在同一张手术台上，做一次客观、深入的逐维度架构对比与选型指南。


---

<a id="part-6"></a>

## 06. SGLang vs. vLLM V1 深度架构对比与工程启示

如果你正在为公司或团队选型开源 LLM 推理引擎，最终几乎一定会站在 **SGLang** 与 **vLLM V1** 这两个名字面前。

有趣的是，这两个项目在过去两年里呈现出强烈的「互相启发、双向奔赴」态势：vLLM V1 重写了自己的多进程 ZMQ 架构和异步调度循环，向 SGLang 的低 CPU 开销看齐；而 SGLang 也不断补齐多模态、生态模型覆盖与企业级可观测性。

即便如此，二者在底层数据结构、调度哲学与集群边界上依然存在深刻的设计分歧。本篇从核心架构出发，做一次不带偏见的深度横向拆解。

---

## 1. 全景架构对照表

| 对比维度 | SGLang (`srt`) | vLLM V1 | 架构差异的本质 |
| --- | --- | --- | --- |
| **前缀缓存结构** | **RadixCache（基数树）**，支持任意长度原地分裂、默认 `page_size=1`（也可配页对齐），原生扩展为 `UnifiedRadixCache` + `HiCache`（GPU/Host/L3） | **Block-Hash APC（自动前缀缓存）**，按固定 Block（如 16/32 Token）算链式哈希，O(1) 查表，支持 KV Connector 外接 LMCache/Nixl | SGLang 以树形拓扑统一管理单机与分层缓存；vLLM 以极简块哈希换取极低的元数据维护复杂度 |
| **重叠调度机制** | **Zero-Overhead Overlap**（`event_loop_overlap` + GPU 常驻 `FutureMap` 接力），CPU 永远超前 GPU 1 步发射 | **V1 独立 `EngineCore` 进程 + Persistent Batch + Async Scheduling**，通过最小化 Diff 传输与异步采样隐藏 CPU 开销 | 两者都消灭了 Python/GIL 与步间空泡；SGLang 的 `FutureMap` 深度打通了投机解码 `verify -> draft_extend` 中段发布 |
| **等待队列调度** | 默认 **LPM（最长前缀匹配）** + 批内同前缀去重 + `BoundedLpmAdmission` 防饥饿 | 默认 **FCFS（先来先服务）**，结合统一的 Chunked Prefill 预算与优先级调度 | SGLang 默认把「最大化前缀命中率」刻进调度器基因；vLLM 默认偏重公平性与简洁性 |
| **结构化输出** | XGrammar（默认）/ LLGuidance / Outlines，原生 `ReasonerGrammarObject` 思考标签切换，历史上首创 Compressed FSM / Jump-Forward | XGrammar / Guidance / Outlines，深度集成在 V1 `StructuredOutputManager`，支持 Bitmask 与异步编译 | 两者现阶段主力后端趋同（均以 XGrammar / LLGuidance 为核心），SGLang 在思考模型联动和历史演进上非常成熟 |
| **集群级缓存路由** | **开箱内置 Rust `sgl-router` + `sgl-kv-indexer`**，原生消费引擎 KV 事件，支持 `prefer`/`balanced` 过载保护与 P/D 编排 | 引擎本身专注单实例，集群路由依赖生态项目（如 vLLM Production Stack、NVIDIA Dynamo、llm-d） | SGLang 选择「引擎 + 路由器一体化交付」；vLLM 选择「核心引擎与编排网关解耦」 |
| **DeepSeek / MoE 极致优化** | 首发级标杆：MLA + FlashMLA + DP Attention + DeepEP（Normal/LL 双模式）+ TBO 双微批重叠 + PD 分离在线角色切换 | 完整跟进 MLA、DP Attention、EP/DeepEP、PD Disaggregation（KV Connector），并与 `torch.compile` 深度绑定 | SGLang 更偏向手工精细打磨的 CUDA Graph + 专用算子组合；vLLM V1 更强调 `torch.compile` 分段图与通用算子抽象 |
| **模型生态与硬件覆盖** | 主流模型（Llama、Qwen、DeepSeek、GLM、多模态、扩散模型等）更新极快，主打 NVIDIA/AMD/昇腾等主流卡 | **开源界最广的模型与硬件矩阵**（新发布小众模型、各类量化格式、CPU/TPU/AWS Neuron 等通常第一时间支持） | vLLM 是事实上的「模型兼容性基准」，SGLang 是前沿大模型「极致性能标杆」 |

---

## 2. 五大核心设计的深层权衡

### 2.1 Radix Tree vs. Block-Hash APC

为什么 SGLang 坚持用基数树，而 vLLM V1 坚持用固定块哈希？

- **RadixCache 的优势**：
  1. **天然支持前缀树拓扑感知**：淘汰时一定先删叶子、保护被多个请求共享的公共根前缀，且只需在叶子集合上维护一个最小堆；
  2. **粒度自由**：`page_size=1` 时能命中任意长度的前缀（适合短分支、Tree-of-Thought）；调大 `page_size` 时又能退化为页对齐，兼容 Paged FlashMLA/FlashInfer；
  3. **多级分层自然统一**：GPU 节点和 Host/L3 节点同在一棵树里（`UnifiedRadixCache`），一眼就能看出某条路径的前半段在 GPU、后半段在 Host RAM。
- **Block-Hash APC 的优势**：
  1. **实现极其简单、Bug 面小**：固定大小 Block 链式哈希，没有复杂的节点分裂（Split）与树合并逻辑；
  2. **O(1) 哈希查找**：不需要沿树指针逐层遍历，在超长上下文（如 128K Token）的纯哈希比对场景下 CPU 缓存局部性极好。

### 2.2 Zero-Overhead Overlap (`FutureMap`) vs. V1 Async Scheduling

- SGLang 从早期就围绕 **`event_loop_overlap` + `FutureMap`** 演化，它的核心特点是**显式管理 GPU 侧的接力张量（`output_tokens_buf`、`new_seq_lens_buf`）和双 CUDA Stream 同步**。这种设计在结合 EAGLE-3 / MTP 投机解码时威力巨大——可以在 `verify()` 和 `draft_extend()` 之间切入 `on_publish` 提前唤醒下一轮调度。代价是代码状态机更精细，需要显式维护 WAR 屏障和回滚逻辑。
- vLLM V1 采用 **Persistent Batch（持久化批状态）**：Worker 端缓存当前活跃请求的静态元数据，Scheduler 每次只通过 ZMQ 发送「新增/删除了哪些请求」的极小 Diff，大幅降低了进程间序列化与 CPU 组装张量的成本，架构边界非常清晰。

### 2.3 内置 Rust 路由器 vs. 外部网关解耦

在多机部署里，前缀缓存如果只做单机不做集群路由，收益会直接除以节点数（`1/N`）。
- SGLang 把 **Rust `sgl-router`** 和 **`sgl-kv-indexer`** 直接放进主仓，与引擎的 `KVCacheEventRecorder` 协议深度协同，中小团队只需要一条命令就能跑起「多机前缀感知 + PD 分离 + 热点过载保护」的完整集群。
- vLLM 则把路由层交给 Kubernetes 生态（如 `llm-d`、Gateway API Inference Extension、Dynamo），更契合已经拥有成熟云原生网关体系的大型平台团队。

### 2.4 CUDA Graph 工程路线

- SGLang 拥有专门的 `DecodeCudaGraphRunner`、`PrefillCudaGraphRunner` 以及针对 EAGLE Draft/Extend 的专用 Graph Runner，结合 `sglang-kernel` / `FlashInfer` / `FlashMLA` 对热路径逐微秒抠性能。
- vLLM V1 大力押注 **Piecewise `torch.compile` + CUDA Graph**，借助 PyTorch 编译器自动做算子融合与图切分，在面对海量异构新模型时维护成本更低。

---

## 3. 实战选型指南：什么时候选 SGLang，什么时候选 vLLM V1？

在实际落地时，可以按下面的决策清单快速判断：

### 优先选择 **SGLang** 的场景

1. **高前缀复用业务**：多轮对话、复杂 Agent 工作流、长 System Prompt + Few-Shot、批量树状推理，RadixAttention + LPM + `sgl-router` 组合能带来极显著的 TTFT 下降与吞吐提升。
2. **DeepSeek-V3 / R1 及超大规模 MoE 集群部署**：需要开箱即用的 MLA、DP Attention、DeepEP、TBO 以及 Mooncake/NIXL PD 分离与动态角色切换。
3. **重度结构化输出与投机解码**：高并发 JSON/Tool Calling（含推理模型 `<think>` 阶段切换），或追求极致单请求速度（EAGLE-3 / MTP）。
4. **希望快速搭建多机缓存感知集群**：不想自己拼装复杂的 K8s 路由网关，直接用内置 Rust `sgl-router` 一步到位。

### 优先选择 **vLLM V1** 的场景

1. **长尾/异构模型覆盖要求极高**：业务需要频繁接入刚发布的各类冷门开源模型、特殊量化格式或非 NVIDIA 异构加速器。
2. **已有成熟的云原生推理网关体系**：团队已经基于 `llm-d` / Envoy / K8s Gateway 构建了统一的流量调度与观测平台，只需要一个接口极度标准的单机引擎底座。
3. **追求最简运维与极低定制心智负担**：标准在线对话服务、前缀复用率不高，希望用默认配置（FCFS + `torch.compile`）稳定运行。

---

## 4. 给系统工程师的 5 条核心架构启示

跳出具体框架，通读 SGLang 源码后，有 5 条通用系统设计原则值得铭记：

1. **用进程隔离绕开语言级瓶颈，用异步接力消灭硬件空泡**：三进程 ZMQ 解决 Python GIL，双 Stream + `FutureMap` 解决 CPU-GPU 同步停顿——永远不要让慢设备（CPU）阻塞快设备（GPU）。
2. **让数据结构贴合业务访问模式**：LLM 的 KV Cache 本质是「前缀共享、尾部淘汰」的树状访问，选对 Radix Tree 让共享、保护、淘汰和分层扩展浑然一体。
3. **用微小冗余换取全局零同步**：重叠调度中允许结束请求多算 1 个无效 Token（1-token overshoot），用不到 1% 的算力换回 100% 的流水线满载。
4. **缓存优化必须贯穿「单机 -> 调度 -> 集群路由」全链路**：光有单机 RadixCache 不够，配上单机 LPM 排序防止抖动、再配上集群 Rust 缓存感知路由防止流量打散，才能把命中率从 20% 拉到 80%+。
5. **用 Rust/C++ 写热路径，用 Python 写编排胶水**：把高频网络转发、前缀索引、语法位掩码和 GPU 算子下沉到 Rust/C++/CUDA，把快速演进的调度策略和模型编排留在 Python，是当下 AI 基础设施最高效的语言分层模式。

如果在阅读过程中遇到任何不熟悉的专业名词，随时查阅下一篇 [核心术语表](glossary.md)。


---

<a id="part-7"></a>

## 核心术语表（Glossary）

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

