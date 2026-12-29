# Agent 记忆机制架构设计说明 (DESIGN.md)

## 1. 总体架构：Agent 四大核心组件闭环
本系统遵循现代 LLM Agent 标准闭环架构：**Planning（规划） → Memory（记忆） → Tool Use（工具使用） → Execution（执行） → Reflection & Consolidation（反思与巩固）**。

```text
                       ┌──────────────────────────────────┐
                       │         System Prompt &          │
                       │      Tool Schemas (固定前缀)      │
                       └────────────────┬─────────────────┘
                                        │ (Prefix Cache / KV Cache 对齐)
┌──────────────┐       ┌────────────────▼─────────────────┐       ┌──────────────┐
│  User Input  ├──────►│         Short-Term Memory        │◄─────►│  Long-Term   │
└──────────────┘       │  - Scratchpad (结构化工作状态)     │ 检索   │   Memory     │
                       │  - Rolling/Tree Summary (摘要)    │ /写入  │ - Episodic   │
                       │  - Sliding Window + Truncation   │       │ - Semantic   │
                       └────────────────┬─────────────────┘       │ - Procedural │
                                        │                         │ - Graph/KV   │
                                        ▼                         └──────▲───────┘
                       ┌──────────────────────────────────┐              │
                       │        Planning (任务规划)        │              │
                       │   结合状态与记忆拆解可执行步骤     │              │ 经验巩固
                       └────────────────┬─────────────────┘              │ (Consolidation)
                                        ▼                                │
                       ┌──────────────────────────────────┐              │
                       │   Tool Use & Execution (工具执行) │──────────────┘
                       │   调用 SQL/Logs/Status 并观察结果 │
                       └──────────────────────────────────┘
```

## 2. 短期记忆设计（Short-Term Memory）
短期记忆类比计算机的 **RAM 与 CPU 寄存器**，负责单次会话内的连贯性与 Token 预算控制。

### 2.1 上下文拼接与前缀缓存对齐（Prefix Caching / KV Cache）
- **设计原则**：LLM 的 KV Cache 依赖完全一致的前缀 Token 序列。
- **实现策略**：
  1. `System Prompt` 与 `Tool Definitions`（按工具名字典序排序，确保顺序绝对稳定）永远置于 Prompt 最前方。
  2. 摘要与长期记忆注入区尽量保持低频变动，**最新对话与工具输出仅在末尾追加（Append-Only）**。
  3. 项目通过计算前缀哈希（模拟 Token 前缀比对），精确统计每次请求的 `prefix_cache_hit_tokens` 与命中率。

### 2.2 滑窗控制与智能消息裁剪（Sliding Window & Truncation）
- **滑窗法**：在总 Token 预算扣除固定前缀、预留生成空间和摘要空间后，从最新消息往前倒序保留最近 `N` 轮或不超过 `K` Tokens 的消息。**关键工程保护**：若 `tool_call` 与 `tool_result` 配对被切断，自动补齐或整组丢弃，防止工具配对断裂。
- **消息裁剪**：针对单条超长工具输出（如日志、堆栈），采用 **首尾保留策略（Head + Tail Truncation）**，保留前部的上下文元信息与尾部的报错断言/异常堆栈，中间冗长无价值日志用 `[... 已裁剪 X 字符 ...]` 替代。

### 2.3 摘要压缩（Incremental & Tree-based Summarization）
- **增量滚动摘要**：当被滑窗挤出的早期消息累积达到阈值时，将其与 `existing_summary` 合并压缩，生成新的滚动摘要。
- **树状递归摘要**：提供 `tree_summarize()` 实现，将长轨迹切分为叶节点 → 分组生成中间节点摘要 → 汇总为根节点全局摘要，兼顾宏观脉络与局部细节保留。

### 2.4 结构化工作状态（State / Scratchpad）
- 用显式 dataclass 字段维护关键信息，避免早期约束被聊天记录冲淡：
  - `current_goal`：当前总目标
  - `plan_steps` / `current_step_idx`：执行计划与当前步骤
  - `active_constraints`：不可违背的约束（如“生产库禁止全表锁”）
  - `key_artifacts`：关键产物（如查出的订单号、SQL、错误码）

## 3. 长期记忆设计（Long-Term Memory）
长期记忆类比 **硬盘 / 知识库**，实现跨会话的知识沉淀、精准召回与新陈代谢。

### 3.1 分层存储模型
1. **情景记忆（Episodic Memory）**：强绑定时间戳、会话 ID、任务场景与因果轨迹（如某次 SQL 超时与修复过程）。
2. **语义记忆（Semantic Memory）**：去情境化的事实、用户画像与实体关系（包含 `subject / predicate / object` 三元组，支撑图谱更新与冲突检测）。
3. **程序性记忆（Procedural Memory）**：固化“如何做”的 SOP 与工具调用规则（如调用 `run_sql` 前必须校验分区键）。

### 3.2 写入与经验巩固（Consolidation）
- 不盲目把每句寒暄全量入库。
- 在 **任务结束 / 报错修复 / 用户明确纠错** 等关键节点触发 `consolidate_episode()`：
  1. 过滤低价值内容；
  2. 抽取可复用的语义事实与程序规则；
  3. 进行去重、抽象并交由冲突消解器入库。

### 3.3 多因子混合检索（Hybrid Retrieval & Multi-factor Ranking）
单一向量检索无法精确匹配错误码、表名，也无法感知信息新鲜度。本项目采用 **双路召回 + 多因子加权精排**：
$$
\text{FinalScore} = w_{sem} \cdot S_{dense} + w_{bm25} \cdot S_{bm25} + w_{time} \cdot e^{-\lambda \cdot \Delta t} + w_{imp} \cdot \text{Importance} + w_{freq} \cdot \text{FreqBoost}
$$
- **Dense 语义分**：模拟基于词袋/n-gram 的轻量向量余弦相似度。
- **BM25 稀疏分**：精确命中 `order_id`、`created_at`、`PostgreSQL` 等专有名词。
- **时间衰减因子**：指数衰减 `exp(-lambda * days_ago)`，抑制陈旧数据。
- **重要度与访问频次**：高价值且常被复用的记忆获得加分。

### 3.4 冲突覆盖、时序版本化与遗忘淘汰
- **冲突消解（Supersede / Upsert）**：当新语义记忆与已有有效记忆共享相同 `(subject, predicate)` 但 `object` 不同时（例如 `(user, preferred_db, MySQL)` → `(user, preferred_db, PostgreSQL)`），将旧记忆标记为 `status="superseded"`、`valid_to=now`，新记忆递增 `version` 并记录 `supersedes_id`，确保检索只返回最新有效事实，同时保留历史可追溯性。
- **混合淘汰机制（LRU + LFU + Decay）**：当长期记忆槽位超过 `MAX_LONG_TERM_MEMORIES` 时，计算综合保留分：
  $$
  \text{RetentionScore} = \text{Importance} \cdot e^{-\lambda \cdot \text{days\_since\_access}} + \alpha \cdot \log(1 + \text{access\_count}) - \beta \cdot \text{idle\_penalty}
  $$
  优先淘汰得分最低的冗余/陈旧条目。
