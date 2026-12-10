# 01. SGLang 运行时架构与零开销重叠调度器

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
