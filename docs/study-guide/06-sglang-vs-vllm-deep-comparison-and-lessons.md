# 06. SGLang vs. vLLM V1 深度架构对比与工程启示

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
