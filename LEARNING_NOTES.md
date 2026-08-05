# SGLang (srt) — Architecture & Request Flow

This note assumes no prior background in LLM inference. If you haven't
read nano-vllm's `LEARNING_NOTES.md`, read Part 0 there first — it builds
up the core concepts from scratch: why text generation is a token-by-token
loop, the prefill vs. decode split, why a KV cache exists, why continuous
batching matters, and why KV cache memory is managed in fixed-size "pages"
instead of one contiguous block per request. This note recaps those ideas
briefly where relevant and focuses on SGLang's take: a strict multi-process
pipeline from day one, and its signature feature, **RadixAttention** —
prefix caching implemented as a full tree instead of a hash map.

## 1. Component map

```
Engine (offline)  or  FastAPI http_server.py (online)
        │  both call TokenizerManager.generate_request()
   managers/tokenizer_manager.py   (main process)
        │  ZMQ PUSH  ──────────────► ZMQ PULL
   managers/scheduler.py           (own subprocess, 1 per TP/PP/DP shard)
        │  owns: ScheduleBatch, RadixCache, KV pools, ModelRunner
        │  ZMQ PUSH  ──────────────► ZMQ PULL
   managers/detokenizer_manager.py (own subprocess)
        │  ZMQ PUSH  ──────────────► ZMQ PULL
   back to TokenizerManager → streamed to caller
```

**What ZMQ is, briefly**: ZeroMQ, a library for passing messages between
processes (or over a network) without you hand-rolling raw sockets — think
of it as a lightweight message queue. "PUSH"/"PULL" is one of its
messaging patterns: a PUSH socket sends a message to whichever PULL
socket(s) are listening, roughly like dropping a task into a work queue.

Three hard process boundaries, *always* — unlike vLLM, where running the
scheduler in a separate process is a default you could in principle
disable. The docstring on `Engine` (`srt/entrypoints/engine.py:199`) is
explicit: the HTTP server, `Engine`, and `TokenizerManager` all share the
main process; the `Scheduler` and `DetokenizerManager` are always separate
subprocesses, always talking over ZMQ.

**Why split tokenizing, scheduling, and detokenizing into three separate
processes** (not just two, like vLLM's client/EngineCore split)? Same root
cause as vLLM's split (Python's GIL — only one thread per process executes
Python bytecode at a time, so CPU-heavy Python work shouldn't share a
process with the latency-sensitive scheduling loop), but SGLang further
separates *tokenizing incoming text* from *detokenizing outgoing tokens*,
since both are meaningful chunks of CPU work that would otherwise compete
with each other and with request-handling for the same GIL.

## 2. Entry points

- **Offline**: `Engine.__init__` (`entrypoints/engine.py:216`) calls
  `_launch_subprocesses()` (line 1025), which spawns the scheduler
  process(es) via `mp.Process(target=run_scheduler_process_func, ...)` and
  builds a `TokenizerManager` in the main process. `Engine.generate` /
  `async_generate` (lines 343, 444) both just call
  `self.tokenizer_manager.generate_request(...)`.
- **Online**: `entrypoints/http_server.py` builds a FastAPI `app` (a
  popular Python web framework, line 455); `POST /generate` (line 874)
  calls the *same* `tokenizer_manager.generate_request(...)` API. So,
  exactly like vLLM's offline/online convergence, both entry points end up
  calling one internal function — here it's
  `TokenizerManager.generate_request` rather than an `EngineCoreClient`.

`TokenizerManager.generate_request` (`tokenizer_manager.py:744`) tokenizes
the prompt (turns raw text into the integer token-id sequence the model
actually operates on — `_tokenize_one_request`, line 977) into a
`TokenizedGenerateReqInput` (`io_struct.py:847`) and pushes it over a ZMQ
PUSH socket (`send_to_scheduler`, set up in `init_ipc_channels`, line 519)
to the scheduler process.

## 3. Process wiring — message types are the contract

Where nano-vllm keeps everything as one mutable `Sequence` object in one
process, and vLLM passes around a richer `EngineCoreRequest` object across
its one process boundary, SGLang's contract across *three* process
boundaries is a small chain of purpose-built dataclasses in
`managers/io_struct.py`, changing shape at each hop:

```
GenerateReqInput            (HTTP/API layer — what the caller sent)
  → TokenizedGenerateReqInput   (tokenizer → scheduler, over ZMQ)
      → BatchTokenIDOutput        (scheduler → detokenizer, over ZMQ)
          → BatchStrOutput           (detokenizer → tokenizer, over ZMQ)
```

Each hop only carries what the next stage needs — the scheduler never sees
raw text (only token ids), the detokenizer never sees scheduling metadata
(only token ids to turn back into text).

For multi-GPU **data parallelism** (running several independent copies of
the whole serving pipeline, each with its own GPUs, to handle more
concurrent traffic — as opposed to tensor parallelism, which splits *one*
model's weights across GPUs, covered in Part 7),
`managers/data_parallel_controller.py` (`DataParallelController`) sits in
front of the schedulers and fans requests out across per-DP-rank scheduler
groups (`launch_tensor_parallel_group`) — the same role as vLLM's
`coordinator.py`.

## 4. Scheduler — continuous batching, plus cache-aware ordering

`managers/scheduler.py`, class `Scheduler`. Recall from nano-vllm Part 0.4:
continuous batching means re-deciding the batch every single step (not
waiting for a fixed batch to fully drain) so a finished request is
immediately replaced by a waiting one and the GPU is never idle.

Two event-loop variants implement this: `event_loop_normal` and
`event_loop_overlap`. The "overlap" variant is a latency optimization: the
GPU forward pass for the *current* step and the CPU-side scheduling
decision for the *next* step are independent work, so they can run
concurrently instead of sequentially — the CPU doesn't have to wait idle
for the GPU to finish before starting to plan the next batch. Both variants
do the same core sequence: `recv_requests()` → `process_input_requests` →
`get_next_batch_to_run()` → `run_batch()` → `process_batch_result()`.

`get_next_batch_to_run()` merges newly-prefilled requests into the ongoing
`running_batch` (the continuous-batching step), and tracks
`self.chunked_req` across steps to resume a prompt whose prefill didn't fit
in one step's token budget (`chunked_prefill_size`) — the same "split a
long prompt's initial processing across multiple steps" idea as nano-vllm's
chunked prefill, implemented via a `PrefillAdder` (`schedule_policy.py`)
that greedily packs waiting requests into the step's token budget.

**The distinctive piece: `SchedulePolicy`** (`schedule_policy.py:165`).
nano-vllm and vLLM both process waiting requests roughly first-come,
first-served. SGLang adds *cache-aware* ordering as an option:
`CacheAwarePolicy.LPM` ("longest prefix match") sorts waiting requests by
how much of their prompt is *already sitting in the prefix cache*
(`match_prefix_for_req` → `tree_cache.match_prefix`), so requests that
share a cached prefix get scheduled adjacently in time — maximizing how
much cached (already-computed) prefix work gets reused instead of evicted
before a sibling request arrives to benefit from it. The alternative
`CacheAgnosticPolicy` options (first-come-first-served, longest-output-first,
random) skip this. This kind of ordering is only worth doing *because* the
prefix cache is a structure you can efficiently query for "how much of this
new prompt do I already have" — which brings us to the main event:

## 5. RadixAttention — prefix caching as a radix tree

`mem_cache/radix_cache.py`. This is SGLang's headline feature, and the
biggest structural difference from nano-vllm's `BlockManager`.

Recap of the problem from nano-vllm Part 0.6: if two requests happen to
share an identical prefix of tokens (e.g. the same long system prompt, or
few-shot examples), you'd like them to reuse the same computed KV cache
for that shared portion instead of each computing it from scratch. nano-vllm
solves this with a **hash map**: chop every sequence into fixed 256-token
blocks, hash each block's contents, look up matching hashes. This only
finds matches that are **block-aligned** — if two prompts share their first
300 tokens but that boundary doesn't line up with a 256-token block edge,
part of the match gets missed (block 2 wouldn't be identical, even though
both prompts genuinely share tokens 257-300).

SGLang instead builds an actual **tree** over token sequences — a "radix
tree" (a tree where edges are labeled with sequences of tokens rather than
single characters, so common prefixes naturally collapse into shared
branches, the same data structure idea used for things like IP routing
tables and autocomplete). `TreeNode` (`radix_cache.py:216`) has `children`,
`parent`, a `key: RadixKey` (the edge's token-id slice), and `value` (the
GPU KV cache indices holding those tokens' K/V vectors; a node whose
`value is None` has been `evicted` — its KV data was freed but the tree
structure is kept so future requests can still be recognized as sharing
that prefix, just without the cached compute). `RadixCache` (line 279)
implements:
- `match_prefix`: walk down the tree following the longest path that
  matches an incoming prompt — because it's a real tree, this finds
  **arbitrary-length shared prefixes**, at exact token granularity, not
  just block-aligned matches.
- `insert` / `cache_finished_req` / `cache_unfinished_req`: add newly
  computed KV to the tree as requests progress.
- `evict`: reclaim space under memory pressure, an LRU policy over each
  node's `last_access_time`/`hit_count`, careful not to evict nodes still
  `lock_ref`'d (pinned because a live request is still using that KV data).

Concretely: two requests whose prompts share only their first 3 tokens
before diverging still share one tree node for those 3 tokens — something
a block-hash scheme can't express unless the shared portion happens to
land on a block boundary.

Variants: `HiRadixCache` (`hiradix_cache.py`) adds a `host_value` per
node, letting cold (infrequently used) KV data be pushed out to CPU memory
instead of discarded entirely, and pulled back to GPU if it's needed again
— a middle ground between "keep on GPU" and "evict completely."
`swa_radix_cache.py` adapts the same idea for sliding-window-attention
models. `cpp_radix_tree/` is a C++ reimplementation of the same structure,
for lower per-step overhead than pure Python tree traversal.

## 6. Memory pools — per-token indexing, not fixed blocks

`mem_cache/memory_pool.py`. Mirrors nano-vllm's `block_table` + physical
`kv_cache` tensor (Part 0.6/5 there), but at **token granularity by
default** rather than fixed 256-token blocks:

- `ReqToTokenPool`: a per-request row of KV **slot indices**, one entry per
  individual token position (`req_to_token: torch.zeros((size+1,
  max_context_len))`) — the direct analogue of nano-vllm's `block_table`,
  just indexed per-token instead of per-256-token-block.
- `KVCache` implementations (`MHATokenToKVPool` for standard
  multi-head-attention models, `MLATokenToKVPool` for DeepSeek-style MLA —
  a more memory-efficient attention variant — plus FP4/FP8-quantized and
  hybrid-linear-attention variants) hold the actual K/V tensors.
- Physical allocation is delegated to `mem_cache/allocator/`:
  `TokenToKVPoolAllocator` (plain, one slot per token — finer-grained than
  nano-vllm's 256-token blocks, trading a bigger index table for less
  wasted space per request) vs. `PagedTokenToKVPoolAllocator` (block/"page"
  style with a configurable page size, needed because some attention
  kernels, like paged FlashInfer, expect block-structured input, same as
  nano-vllm) vs. `SWATokenToKVPoolAllocator` (a ring-buffer-style pool for
  sliding-window attention, where only a bounded recent window of tokens
  ever needs cache space).

The key conceptual split this reveals: SGLang treats "who shares what
cache with whom" (the radix tree, an eviction/sharing *policy*) as
independent from "what physical memory layout backs the cache" (the
allocator, a storage *granularity* choice) — whereas in nano-vllm both
questions are answered by the same 256-token block.

## 7. Model executor — `ForwardBatch` and its many modes

`model_executor/model_runner.py`, class `ModelRunner` — plays the same role
as nano-vllm's `ModelRunner`: takes a scheduled batch and turns it into an
actual GPU forward pass. Parameterized by a `ParallelState` object tracking
`tp_rank`/`tp_size` (tensor-parallel rank/size — see nano-vllm Part 6 for
what TP means) plus `dcp_rank`/`dcp_size` for "decode context parallel" (a
scheme for splitting the *KV cache attention computation itself* across
GPUs during decode, useful for extremely long contexts where even reading
one sequence's KV cache is expensive).

Batch prep lives in `model_executor/forward_batch_info.py`. Where
nano-vllm's `Context` only ever needs an `is_prefill` boolean, SGLang's
`ForwardMode(IntEnum)` enumerates many distinct step shapes a forward pass
might take: `EXTEND` (prefill — "extend" the sequence by processing new
prompt tokens), `DECODE` (the familiar one-new-token step), `MIXED`
(chunked prefill mixed with decode in one batch, echoing vLLM's unified
scheduler idea from its own note), `IDLE` (no work this step, still needs
a formal batch shape), `TARGET_VERIFY`/`DRAFT_EXTEND_V2` (speculative
decoding's verify and draft-extend steps — see Part 9), `PREBUILT`
(disaggregated decode: this request's KV cache arrived pre-computed from a
*different machine* that did the prefill — see Part 9), `SPLIT_PREFILL`
(prefill work split up to interleave with decode for latency reasons),
`DLLM_EXTEND` (a diffusion-based generation mode, architecturally distinct
from normal autoregressive decoding). `ForwardBatch.init_new()` builds the
GPU-ready struct (positions, sequence lengths, KV cache locations, sampling
settings) from a `ScheduleBatch` — the `Context` equivalent — and is
required to be a pure, non-mutating transform (doesn't change the
`ScheduleBatch` it reads from), which keeps the scheduler's state
predictable across retries/debugging.

**CUDA graphs, split by mode**: recall from nano-vllm that a CUDA graph
records a fixed sequence of kernel launches to replay cheaply, but only
works for one fixed tensor shape, so nano-vllm graphs only plain decode.
SGLang, having more distinct step shapes (Part 7 above), has separate
graph-runner classes per shape that's worth graphing: `DecodeCudaGraphRunner`
and `PrefillCudaGraphRunner` (`model_executor/runner/`), plus dedicated
runners for the speculative-decode draft-extend step
(`eagle_draft_cuda_graph_runner.py`) — more granular than nano-vllm's single
decode-only graph set.

**Parallelism**: `distributed/parallel_state.py` builds the usual TP/PP/DP
process groups, *and* separate Mixture-of-Experts expert-parallel (EP)
groups (`get_moe_ep_group()`). Background on MoE, briefly: some large
models replace a single feed-forward network per layer with many
("experts") and route each token to only a handful of them, so the model
has far more total parameters than any single forward pass actually uses.
Serving this efficiently means spreading experts across GPUs (expert
parallelism) — a form of sharding orthogonal to, and independent from,
tensor-parallel rank. `elastic_ep/` and `eplb/` (expert-parallel load
balancer) handle rebalancing which GPU holds which experts at runtime, as
traffic patterns make some experts hotter than others — something with no
nano-vllm analogue, since nano-vllm doesn't support MoE models at all.

## 8. Attention backends

`layers/attention/base_attn_backend.py` defines `AttentionBackend(ABC)`
(same idea as vLLM's: `init_forward_metadata`, `forward_extend`,
`forward_decode`, ...), selected via a registry
(`attention_registry.py`, `@register_attention_backend(...)`) covering
roughly 20 implementations — FlashInfer, FlashAttention 3/4, Triton,
TensorRT-LLM's MHA/MLA kernels, FlashMLA, CUTLASS MLA, DeepSeek-style
sparse-attention variants, plus vendor-specific backends (AMD, Ascend,
Intel). Same role as nano-vllm's single hardcoded `Attention` layer, just
swappable per hardware/model instead of fixed to one kernel.

## 9. Speculative decoding and other features nano-vllm doesn't have

**Speculative decoding** (recap from the vLLM note: decode is
memory-bandwidth-bound, so producing several tokens per "expensive" full
model pass, by having a cheap method *guess* several tokens and having the
real model verify them all at once, can be a large speedup if the guesses
are usually right). `speculative/spec_info.py`'s `SpeculativeAlgorithm`
enum lists several strategies: `EAGLE`/`EAGLE3` (a small auxiliary model
trained to predict the big model's next tokens), `DFLASH`, `FROZEN_KV_MTP`
(multi-token prediction — some models are trained to natively predict
several future tokens at once), `STANDALONE` (a fully separate smaller
draft model), `NGRAM` (no model at all — just pattern-match recently seen
token sequences), plus a `CustomSpecAlgo.register` extension point for
adding new strategies. These hook into the `TARGET_VERIFY`/`DRAFT_EXTEND_V2`
step shapes from Part 7.

Other directories, no nano-vllm equivalent, worth knowing exist even if not
covered in depth here:
- **Disaggregated prefill/decode** (`disaggregation/`): run prefill and
  decode on *different machines* (prefill is compute-heavy, decode is
  memory-bandwidth-heavy — they have different optimal hardware profiles),
  transferring the computed KV cache over the network between them.
- **LoRA** (`lora/`): serve many lightweight fine-tuned model variants
  (small "adapter" weight deltas layered on top of one shared base model)
  concurrently, without loading a full separate copy of the model per
  variant.
- **Hierarchical/host KV offload** (`hiradix_cache.py`,
  `mem_cache/storage/`): push cold KV cache data to CPU memory (or further)
  instead of discarding it, for cheaper-but-slower reuse later.
- **Constrained/grammar-based decoding** (`constrained/`): the same idea as
  vLLM's structured output — force generated text to match a schema.
- **Diffusion-LLM mode** (`dllm/`): support for models that generate text
  via a fundamentally different (non-autoregressive, diffusion-based)
  process than the token-by-token loop this whole note assumes.

## 10. Quick reference: nano-vllm concept → SGLang location

| nano-vllm | SGLang |
|---|---|
| `LLMEngine` (single process) | `TokenizerManager` (main) + `Scheduler` (subprocess) + `DetokenizerManager` (subprocess), ZMQ-wired |
| `Scheduler` (prefill/decode deques) | `managers/scheduler.py` `Scheduler` + `SchedulePolicy` (cache-aware LPM ordering) |
| `BlockManager` (hash of 256-token blocks) | `RadixCache` (`mem_cache/radix_cache.py`, arbitrary-length prefix tree) + `mem_cache/allocator/` (physical slot/page allocation) |
| `Sequence` | request objects in `managers/io_struct.py` (`TokenizedGenerateReqInput` etc.) + `ScheduleBatch` |
| `Context` | `ForwardBatch` (`model_executor/forward_batch_info.py`) |
| shared-memory mailbox for TP | ZMQ sockets between tokenizer/scheduler/detokenizer; `distributed/parallel_state.py` for TP/PP/DP/EP groups |
| one flash-attn call, hardcoded | `AttentionBackend` registry (~20 backends) |
| one CUDA graph set (decode) | separate graph runners per `ForwardMode` (decode, prefill, draft-extend, ...) |
| — (none) | RadixAttention prefix sharing across *any* requests, not just exact block matches |
| — (none) | speculative decoding, MoE expert parallelism, disaggregated prefill/decode, LoRA |
