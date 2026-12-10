# 05. GPU 执行层：ModelRunner、算子生态、MoE 优化与 PD 分离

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
