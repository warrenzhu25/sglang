> **零门槛先修**：如果直接读源码较吃力，建议先读 [原理与架构设计博客系列（通俗入门版）](../blog-zh-CN/README.md) · [原理博客单页版](../blog-zh-CN/sglang-blog-full.md) · [原理博客 EPUB](../blog-zh-CN/sglang-blog-zh-CN.epub)

> **在线阅读**：[单页完整版 Markdown（浏览器直接预览）](sglang-study-guide-full.md) · [Kindle EPUB 下载（2:1 等宽字体）](sglang-study-guide-zh-CN.epub)

# SGLang 深度技术指南：原理博客、核心源码导读与术语表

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
