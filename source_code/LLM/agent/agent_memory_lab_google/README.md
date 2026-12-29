# DevOps 智能排障与知识助理 (Agent Memory Lab)

这是一个**零外部依赖（纯 Python 标准库实现）**的 LLM Agent 记忆机制教学与实战练习项目。
项目完整模拟了一个 **企业级 DevOps 智能运维排障助理（OpsAgent）** 在多轮对话、跨会话协作、执行工具排障、接收用户偏好变更过程中的完整记忆生命周期。

## 1. 业务说明
在真实的运维/研发辅助场景中，Agent 面对以下典型痛点：
1. **上下文爆炸与缓存失效**：工具调用（如 `run_sql`、`read_logs`）动辄返回数千 Token 的日志，若不加裁剪或随意改动 System Prompt 顺序，会导致 KV Cache/前缀缓存失效、成本飙升。
2. **早期约束遗忘**：在长对话中，用户在第 1 轮强调了“生产库禁止全表锁”，随着对话推进，如果仅用简单滑窗，该约束会被挤出窗口，酿成线上事故。
3. **跨会话经验断层**：上次排障发现“订单表必须加 `created_at` 分区过滤否则超时”，如果不能沉淀为长期语义记忆与程序性规则，下次还会重犯。
4. **记忆冲突与陈旧数据**：用户 earlier 说“默认使用 Python + MySQL”，后来改为“新微服务用 Go + PostgreSQL”，如果记忆库只增不删/不覆盖，Agent 会给出矛盾建议。

本项目通过模拟 **3 个连续会话（Session）** 的运行，直观演示并验证上述所有问题的工程解法。

## 2. 目录结构
```text
agent_memory_lab/
├── README.md                  # 项目说明、业务背景与运行指南（本文件）
├── DESIGN.md                  # 架构设计与记忆机制深度设计说明
├── config.py                  # 全局配置（Token预算、衰减系数、权重参数等）
├── schemas.py                 # 核心数据结构定义（消息、记忆条目、工作状态、图谱三元组）
├── short_term_memory.py       # 短期记忆模块（前缀缓存对齐、滑窗与消息裁剪、增量/树状摘要、Scratchpad）
├── long_term_memory.py        # 长期记忆模块（情景/语义/程序记忆、经验巩固、多因子混合检索、冲突覆盖与LRU/LFU淘汰）
├── tools.py                   # 模拟运维工具集（run_sql, read_logs, get_service_status）
├── agent_core.py              # Agent 核心闭环（Planning -> Memory -> Tool Use -> Execution -> Reflection）
├── main.py                    # 主入口：运行 3 个完整练习场景并打印详细观测日志
└── data/
    ├── practice_scenarios.json    # 练习用多会话交互脚本数据
    ├── initial_long_term_mem.json # 初始长期记忆种子数据（含旧偏好与历史经验）
    └── mock_tool_outputs.json     # 模拟超长工具日志、SQL超时与分区查询返回数据
```

## 3. 快速运行
在 `agent_memory_lab` 目录下执行：
```bash
python3 main.py
```
无需安装任何第三方包，运行后你将看到：
- **前缀缓存（KV Cache）命中率统计**
- **超长日志（6500+ 字符）智能裁剪前后对比**
- **滑窗与滚动摘要压缩过程**
- **结构化工作状态（State / Scratchpad）演化**
- **情景记忆 -> 语义记忆 -> 程序性规则的自动巩固（Consolidation）**
- **多因子混合检索（BM25 + 语义向量 + 时间衰减 + 重要度）打分明细**
- **冲突覆盖（Supersede）与基于综合得分的 LRU/LFU 淘汰日志**

## 4. 知识点练习自查表
| 知识点 | 对应文件 | 核心函数/类 |
| :--- | :--- | :--- |
| Agent 四大组件闭环 (规划/记忆/工具/执行) | `agent_core.py` | `OpsAgent.run_turn()` |
| 固定前缀与 KV Cache 对齐 | `short_term_memory.py` | `ContextBuilder.build_prompt()` |
| 滑窗控制与超长工具消息裁剪 | `short_term_memory.py` | `ShortTermMemory.truncate_tool_output()`, `apply_sliding_window()` |
| 增量滚动摘要 & 树状递归摘要 | `short_term_memory.py` | `ShortTermMemory.incremental_summarize()`, `tree_summarize()` |
| 结构化工作状态 (State / Scratchpad) | `schemas.py`, `short_term_memory.py` | `WorkingState` |
| 情景/语义/程序记忆分层存储 | `long_term_memory.py` | `LongTermMemory` (`episodic_store`, `semantic_store`, `procedural_store`) |
| 经验巩固 (Consolidation) | `long_term_memory.py` | `LongTermMemory.consolidate_episode()` |
| 多因子混合检索 (BM25 + 余弦 + 衰减 + 重要度) | `long_term_memory.py` | `LongTermMemory.hybrid_retrieve()` |
| 冲突检测、版本覆盖与时序图谱 | `long_term_memory.py` | `LongTermMemory.upsert_semantic_with_conflict_resolution()` |
| 遗忘与混合淘汰 (Time Decay + LRU/LFU) | `long_term_memory.py` | `LongTermMemory.evict_if_needed()` |
