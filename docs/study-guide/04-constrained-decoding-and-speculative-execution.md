# 04. 超高速结构化输出与投机解码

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
