# vLLM 大模型推理流程解析

## 概述

vLLM 是一个高性能的大语言模型推理引擎，通过 PagedAttention、连续批处理（Continuous Batching）等优化技术实现高效的推理服务。

## 核心架构组件

### 1. LLMEngine（推理引擎入口）

**位置**: `vllm/engine/llm_engine.py` → `vllm/v1/engine/llm_engine.py`

**主要职责**:
- 管理整个推理生命周期
- 协调各个组件（Scheduler、Worker、Processor）
- 处理请求的添加和输出

**关键方法**:
- `add_request()`: 添加新的推理请求
- `step()`: 执行一步推理，返回输出结果
- `has_unfinished_requests()`: 检查是否还有未完成的请求

### 2. Scheduler（调度器）

**位置**: `vllm/v1/core/sched/scheduler.py`

**主要职责**:
- **请求调度**: 决定哪些请求在当前步骤执行
- **KV Cache 管理**: 分配和释放 KV cache 块
- **批处理**: 将多个请求组合成批次
- **抢占式调度**: 当资源不足时，抢占低优先级请求

**核心调度算法** (`schedule()` 方法):
```python
# 调度流程：
# 1. 首先调度 RUNNING 状态的请求（继续解码）
# 2. 然后调度 WAITING 状态的请求（新请求或恢复的请求）
# 3. 分配 KV cache 块
# 4. 处理编码器输入（多模态模型）
# 5. 处理推测解码（speculative decoding）
```

**关键特性**:
- **Chunked Prefill**: 将长 prompt 分块处理，避免阻塞
- **Prefix Caching**: 缓存公共前缀，提高效率
- **Continuous Batching**: 动态批处理，新请求可以立即加入

### 3. Worker（工作节点）

**位置**: `vllm/v1/worker/gpu_worker.py`

**主要职责**:
- 加载模型到 GPU
- 执行模型前向传播
- 管理 GPU 内存

**初始化流程**:
1. `init_device()`: 初始化 GPU 设备
2. `load_model()`: 加载模型权重
3. `determine_available_memory()`: 确定可用于 KV cache 的内存

### 4. ModelRunner（模型执行器）

**位置**: `vllm/v1/worker/gpu_model_runner.py`

**主要职责**:
- 执行模型的前向传播
- 处理输入批次的准备
- 调用采样器生成 token

**关键方法**:
- `_model_forward()`: 执行模型前向传播
- `execute_model()`: 执行模型并采样

## 推理流程详解

### 阶段 1: 请求添加

```python
# 用户调用
engine.add_request(
    request_id="req_1",
    prompt="Hello, how are you?",
    sampling_params=SamplingParams(temperature=0.7)
)

# 内部流程：
# 1. Processor 处理输入（tokenization）
# 2. 创建 EngineCoreRequest
# 3. 添加到 Scheduler 的等待队列
```

### 阶段 2: 调度决策

```python
# Scheduler.schedule() 执行：
# 1. 检查运行中的请求，继续解码
# 2. 从等待队列选择新请求
# 3. 分配 KV cache 块
# 4. 生成 SchedulerOutput，包含：
#    - 要执行的请求列表
#    - 每个请求的 token 数量
#    - KV cache 块分配信息
```

**调度策略**:
- **FCFS (First Come First Served)**: 先来先服务
- **Priority**: 基于优先级的调度

### 阶段 3: 批次准备

**位置**: `vllm/v1/worker/gpu_input_batch.py`

**InputBatch 准备**:
1. **Prefill 批次**: 新请求的 prompt tokens
2. **Decode 批次**: 运行中请求的单个 token
3. **注意力元数据**: 准备 attention mask 和位置信息

**关键优化**:
- **PagedAttention**: KV cache 分页管理，支持非连续内存
- **Flash Attention**: 高效的注意力计算
- **连续批处理**: 动态调整批次大小

### 阶段 4: 模型前向传播

```python
# GPUModelRunner.execute_model()
# 1. 准备输入批次（InputBatch）
# 2. 调用 model.forward()
# 3. 获取 logits
# 4. 采样生成 token
```

**模型执行流程**:
```
输入 Token IDs
    ↓
Embedding Layer
    ↓
Transformer Layers (N 层)
    ├─ Self-Attention (使用 KV Cache)
    ├─ Feed Forward Network
    └─ Layer Normalization
    ↓
Output Layer (LM Head)
    ↓
Logits
    ↓
Sampler (采样)
    ↓
生成的 Token IDs
```

### 阶段 5: KV Cache 管理

**位置**: `vllm/v1/core/kv_cache_manager.py`

**PagedAttention 机制**:
- KV cache 被分成固定大小的块（block）
- 每个请求的 KV cache 可以分散在多个块中
- 支持动态分配和释放
- 支持前缀共享（prefix caching）

**优势**:
- 减少内存碎片
- 支持更灵活的批处理
- 提高 GPU 利用率

### 阶段 6: 采样和输出

**位置**: `vllm/v1/sample/sampler.py`

**采样策略**:
- **Greedy**: 选择概率最高的 token
- **Sampling**: 基于温度采样的随机选择
- **Top-k/Top-p**: 限制候选 token 范围

**输出处理**:
- 检查停止条件（stop tokens, max tokens）
- 更新请求状态
- 返回生成的 token

### 阶段 7: 输出处理

**位置**: `vllm/v1/engine/output_processor.py`

**OutputProcessor**:
- 将 EngineCoreOutput 转换为 RequestOutput
- 处理流式输出
- 管理请求状态

## 关键优化技术

### 1. PagedAttention

**原理**: 将 KV cache 分页管理，类似操作系统的虚拟内存

**优势**:
- 消除内存碎片
- 支持更灵活的批处理
- 提高内存利用率

### 2. Continuous Batching

**原理**: 动态批处理，新请求可以立即加入，完成的请求可以立即退出

**优势**:
- 提高 GPU 利用率
- 降低延迟
- 提高吞吐量

### 3. Chunked Prefill

**原理**: 将长 prompt 分块处理，避免阻塞其他请求

**优势**:
- 避免长 prompt 阻塞短请求
- 提高系统响应性
- 更好的资源利用

### 4. Prefix Caching

**原理**: 缓存公共前缀的 KV cache，多个请求可以共享

**优势**:
- 减少重复计算
- 提高吞吐量
- 降低延迟

### 5. Flash Attention

**原理**: 优化的注意力计算，减少内存访问

**优势**:
- 更快的注意力计算
- 更低的内存占用
- 支持更长的序列

## 数据流图

```
用户请求
    ↓
LLMEngine.add_request()
    ↓
Processor (Tokenization)
    ↓
Scheduler (调度决策)
    ├─ 分配 KV Cache 块
    ├─ 选择要执行的请求
    └─ 生成 SchedulerOutput
    ↓
Worker (准备批次)
    ├─ InputBatch 准备
    └─ Attention Metadata
    ↓
ModelRunner (模型执行)
    ├─ Embedding
    ├─ Transformer Layers
    │   └─ Attention (使用 KV Cache)
    └─ Output Layer
    ↓
Sampler (采样)
    ↓
OutputProcessor (输出处理)
    ↓
返回结果给用户
```

## 并行策略

### 1. Tensor Parallelism (TP)
- 模型参数在多个 GPU 间分片
- 每层计算需要通信

### 2. Pipeline Parallelism (PP)
- 模型层在多个 GPU 间分布
- 流水线执行

### 3. Data Parallelism (DP)
- 多个模型副本
- 每个副本处理不同的请求批次

### 4. Context Parallelism (CP)
- Prefill 和 Decode 阶段并行
- DCP (Decode Context Parallelism)
- PCP (Prefill Context Parallelism)

## 内存管理

### KV Cache 内存分配
```python
# 计算可用内存
available_memory = total_gpu_memory * gpu_memory_utilization - model_memory

# 计算 KV cache 块数
num_blocks = available_memory / (block_size * kv_cache_dtype_size * 2)
```

### 内存优化
- **量化**: FP8, INT8, INT4 等
- **Offloading**: 将部分 KV cache 卸载到 CPU
- **Sleep Mode**: 空闲时释放权重内存

## EngineCore（核心引擎）

**位置**: `vllm/v1/engine/core.py`

**主要职责**:
- 协调 Scheduler 和 Worker 之间的通信
- 管理请求的生命周期
- 处理多进程/异步模式

**架构模式**:
- **InprocClient**: 进程内模式（V0 兼容）
- **SyncMPClient**: 同步多进程模式（ZMQ 通信）
- **AsyncMPClient**: 异步多进程模式（支持 asyncio）

## KV Cache 管理详解

### KVCacheManager

**位置**: `vllm/v1/core/kv_cache_manager.py`

**核心数据结构**:
```python
@dataclass
class KVCacheBlocks:
    blocks: tuple[Sequence[KVCacheBlock], ...]
    # blocks[i][j] 表示第 i 个 KV cache group 的第 j 个块
```

**关键方法**:
- `allocate_slots()`: 为请求分配 KV cache 块
- `get_computed_blocks()`: 获取已计算的块（用于 prefix caching）
- `free()`: 释放请求的 KV cache 块

**分配策略**:
1. 检查是否有足够的空闲块
2. 如果没有，触发抢占（preemption）
3. 分配块并更新请求状态

### Block Pool（块池）

**管理机制**:
- 预分配固定数量的块
- 每个块大小固定（通常 16 tokens）
- 支持多个 KV cache groups（用于不同注意力层）

## 注意力机制实现

### Attention Backend

**位置**: `vllm/attention/backends/`

**支持的 Backend**:
- **Flash Attention**: `flash_attn.py` - 最常用的优化实现
- **FlashInfer**: `flashinfer.py` - 另一个优化的实现
- **XFormers**: `xformers.py` - Meta 的 xFormers 库
- **Triton**: `triton_attn.py` - Triton 实现
- **Flex Attention**: `flex_attention.py` - PyTorch 2.4+ 的 FlexAttention

**选择策略**:
- 根据硬件和模型配置自动选择
- 优先使用 Flash Attention（如果可用）

### Attention Metadata

**关键信息**:
- `seq_lens`: 每个序列的长度
- `block_tables`: 每个序列的块表（PagedAttention）
- `context_lens`: 上下文长度
- `query_start_loc`: 查询的起始位置

## 执行流程时序图

```
时间轴 →
    
用户请求
    ↓
[LLMEngine] add_request()
    ↓
[Processor] tokenize()
    ↓
[Scheduler] schedule()
    ├─ 检查等待队列
    ├─ 分配 KV cache 块
    └─ 生成 SchedulerOutput
    ↓
[EngineCore] 协调执行
    ↓
[Worker] prepare_batch()
    ├─ 准备 InputBatch
    └─ 准备 Attention Metadata
    ↓
[ModelRunner] execute_model()
    ├─ Embedding
    ├─ Transformer Layers
    │   └─ Attention (使用 KV Cache)
    └─ Output Layer
    ↓
[Sampler] sample()
    ↓
[OutputProcessor] process_outputs()
    ↓
返回结果
```

## 性能优化细节

### 1. CUDA Graph

**位置**: `vllm/compilation/cuda_graph.py`

**原理**: 捕获 CUDA kernel 执行图，减少启动开销

**适用场景**: Decode 阶段（固定形状）

### 2. 编译优化

**位置**: `vllm/compilation/`

**优化技术**:
- **Activation Quantization Fusion**: 激活量化融合
- **Collective Fusion**: 集合通信融合
- **Attention Fusion**: 注意力计算融合

### 3. 内存优化

**技术**:
- **Weight Quantization**: 模型权重量化（FP8, INT8, INT4）
- **KV Cache Quantization**: KV cache 量化
- **CPU Offloading**: 将部分数据卸载到 CPU

## 多模态支持

### Encoder Cache Manager

**位置**: `vllm/v1/core/encoder_cache_manager.py`

**功能**:
- 管理视觉编码器的输出缓存
- 支持多模态输入（图像、视频、音频）

### MultiModal Registry

**位置**: `vllm/multimodal/`

**支持的模态**:
- 图像（Image）
- 视频（Video）
- 音频（Audio）

## 推测解码（Speculative Decoding）

### 支持的方法

1. **Eagle**: 基于小模型的推测解码
2. **Medusa**: 多头推测解码
3. **N-gram**: 基于 N-gram 的推测
4. **Suffix Decoding**: 后缀解码

**原理**: 使用小模型或简单方法生成多个候选 token，然后由主模型验证

**优势**: 提高吞吐量，特别是在高 batch size 时

## 总结

vLLM 的推理流程是一个高度优化的系统，通过以下关键技术实现高性能：

1. **PagedAttention**: 高效的 KV cache 管理
2. **Continuous Batching**: 动态批处理
3. **Chunked Prefill**: 分块处理长 prompt
4. **Prefix Caching**: 共享公共前缀
5. **Flash Attention**: 优化的注意力计算
6. **多种并行策略**: TP, PP, DP, CP
7. **CUDA Graph**: 减少 kernel 启动开销
8. **推测解码**: 提高吞吐量
9. **量化优化**: 降低内存和计算需求

这些技术共同作用，使得 vLLM 能够高效地处理大量并发请求，实现低延迟和高吞吐量的推理服务。

## 关键代码路径

### 推理入口
- `vllm/engine/llm_engine.py` → `vllm/v1/engine/llm_engine.py`
- `vllm/v1/engine/async_llm.py` (异步版本)

### 调度核心
- `vllm/v1/core/sched/scheduler.py` - 调度器实现
- `vllm/v1/core/kv_cache_manager.py` - KV cache 管理

### 模型执行
- `vllm/v1/worker/gpu_worker.py` - GPU Worker
- `vllm/v1/worker/gpu_model_runner.py` - 模型执行器
- `vllm/v1/worker/gpu_input_batch.py` - 批次准备

### 注意力实现
- `vllm/attention/backends/flash_attn.py` - Flash Attention
- `vllm/v1/attention/backends/` - V1 版本的注意力后端

### 采样
- `vllm/v1/sample/sampler.py` - 采样器
- `vllm/v1/sample/rejection_sampler.py` - 拒绝采样（用于推测解码）
