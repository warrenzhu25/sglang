> **在线阅读**：[单页完整版 Markdown（浏览器直接预览）](sglang-blog-full.md) · [Kindle EPUB 下载（2:1 等宽字体）](sglang-blog-zh-CN.epub) · [进阶：源码导读系列](../study-guide/README.md)

# SGLang 原理与架构设计：从零读懂 Agent 时代的高性能 LLM 推理引擎

> 面向普通软件工程师的原理与架构设计系列。不需要 GPU 底层开发经验，也不需要熟悉大模型推理内部机制——在打开源码之前，先把每一层的“为什么”和“怎么权衡”讲透。

---

## 为什么要先看这组原理博客？

如果你曾经调用过大模型 API、搭建过 AI Agent，或者试过在本地部署开源大模型，你大概率遇到过这些让人困惑的现象：

- 同一个多轮对话或 Agent 工作流，系统提示词（System Prompt）每次一字不差，为什么推理延迟还是居高不下？
- 让模型严格输出一段 JSON 格式的函数调用参数，为什么开启结构化约束后，有些框架的吞吐量会断崖式下跌？
- 明明 GPU 算力极其昂贵，为什么监控面板上经常看到 GPU 利用率锯齿状抖动，一大半时间在干等 CPU 下发指令？
- 面对 DeepSeek-V3 / R1 这类超大规模 MoE（混合专家）模型，为什么 SGLang 往往能第一时间跑出极高吞吐，甚至成为众多云厂商和大厂推理集群的首选？

直接一头扎进数万行 Python、Rust 与 CUDA 混合源码，很容易迷失在异步事件循环、显存池索引和分布式通信原语里。本系列博客旨在充当 **源码前的原理导游**：用生活化的工程类比、清晰的 ASCII 架构图和横向竞品对比，先把现代 LLM 推理引擎的通用原理与 SGLang 的独特取舍讲明白。

---

## 阅读路线图

本系列共 6 篇，每篇都严格遵循同一条认知路径：**零门槛前置背景 → 现有方案痛点与竞品对比 → 核心设计原理与架构权衡 → 性能收益与适用边界 → 下一步源码入口**。

| 章节 | 文件 | 核心主题 | 你将搞懂的问题 |
| :--- | :--- | :--- | :--- |
| 第 00 篇 | [00-why-sglang.md](00-why-sglang.md) | 为什么需要 SGLang | Agent 时代的复杂 LLM 工作流带来了什么新挑战？SGLang 与 vLLM、TensorRT-LLM 的本质差异 |
| 第 01 篇 | [01-radix-attention-and-kv-tree.md](01-radix-attention-and-kv-tree.md) | RadixAttention 与基数树缓存 | 什么是 KV Cache 前缀共享？为什么一棵带 LRU 淘汰的基数树能把多轮对话与分支搜索提速数倍 |
| 第 02 篇 | [02-zero-overhead-overlap-scheduler.md](02-zero-overhead-overlap-scheduler.md) | 零开销重叠调度器 | 为什么 CPU 调度会拖慢 GPU？如何用双流重叠和 Future 接力缓冲区彻底消除执行“气泡” |
| 第 03 篇 | [03-structured-output-and-compressed-fsm.md](03-structured-output-and-compressed-fsm.md) | 结构化输出与压缩有限状态机 | JSON Schema 如何变成有限状态机？压缩 FSM 与 Jump-Forward 如何让结构化生成快数倍 |
| 第 04 篇 | [04-cuda-graph-mla-and-moe.md](04-cuda-graph-mla-and-moe.md) | CUDA Graph、MLA 与 MoE 优化 | CUDA Graph 解决了什么开销？MLA、专家并行与双批次重叠为何让 SGLang 成为 DeepSeek 推理首选 |
| 第 05 篇 | [05-cache-aware-router-and-tradeoffs.md](05-cache-aware-router-and-tradeoffs.md) | 缓存感知路由、PD 分离与选型边界 | 集群层如何避免“缓存打偏”？Prefill-Decode 分离如何解耦延迟与吞吐？SGLang 与 vLLM 怎么选 |

---

## 全链路全景图（先建立直觉）

贯穿本系列的核心主线，就是一条用户请求在 SGLang 集群与单机运行时中如何被“复用、调度、约束、加速”的完整旅程：

```text
  客户端请求 (多轮对话 / Agent 工具调用 / JSON 约束)
       │
       ▼  [第 05 篇] 缓存感知路由 (Cache-Aware Router)
  选中已经缓存相同前缀的推理节点 (避免重复计算)
       │
       ▼  [第 01 篇] RadixAttention 基数树前缀匹配
  复用已计算的 KV Cache，只算新增的增量 Token
       │
       ▼  [第 02 篇] Zero-Overhead Overlap Scheduler
  CPU 提前准备下一批元数据，与 GPU 当前计算完全重叠
       │
       ▼  [第 03 篇] 压缩 FSM / XGrammar 约束解码
  动态屏蔽非法 Token，固定语法片段直接 Jump-Forward 跳过
       │
       ▼  [第 04 篇] CUDA Graph + MLA + MoE 极致执行
  消除内核启动开销，高效跑完大模型前向推理并返回结果
```

读完这 6 篇后，你可以无缝衔接配套的源码导读 [../study-guide/README.md](../study-guide/README.md)，带着清晰的架构地图逐层验证每一处实现细节。
