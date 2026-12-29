# Agent Memory Lab

**Python 3.11 · 离线运行 · 确定性 Fixture · 本地 JSON 持久化**

这是一个用于学习 LLM Agent Memory、跨 Session 记忆、任务规划、工具调用与任务恢复的实验项目。无需数据库、API Key 或网络服务。

## 1. 设计目标

本项目遵循“只模拟外部依赖，不模拟业务流程”：

- **Python 真实执行**：Prompt 构造、记忆过滤与去重、检索排序、任务创建、步骤调度、工具路由、状态更新、文件读写。
- **本地 Fixture 模拟**：LLM 生成结果、Embedding 向量输入和外部工具返回。
- **可审计**：记录每次 LLM 请求/响应、工具执行结果和任务事件。
- **可复现**：同一输入命中同一 Fixture，得到固定模型输出和工具结果。当前时间戳仍取系统时间，因此文件不会逐字节完全一致。

## 2. 系统架构

采用分层架构 + Ports and Adapters（六边形架构思想）+ 显式 Workflow。

```text
CLI / Application
       |
       v
Application Services
  AgentService / MemoryService
       |
       v
Ports（抽象接口）
  MemoryRepository / LLMGateway
  EmbeddingProvider / Tool
       |
       v
Infrastructure（适配器）
  JsonStore / FixtureLLMGateway
  FixtureEmbeddingProvider / FixtureTool
       |
       v
Local Resources
  JSON 数据 / LLM Fixtures / Tool Fixtures
```

### 分层职责

| 层 | 对应模块 | 职责 |
|---|---|---|
| Domain | `models.py` | User、Session、Message、Memory、Task、Step 等领域对象 |
| Ports | `ports.py` | 仓储、LLM、Embedding、Tool 抽象协议 |
| Application | `memory.py`、`agent.py` | 记忆写入/检索、Agent 对话、规划和执行 |
| Infrastructure | `storage.py`、`mock_llm.py`、`fixtures.py` | JSON 仓储、Mock LLM、Embedding 和工具 |
| Composition Root | `bootstrap.py` | 创建 Adapter 并注入服务 |
| Interface | `cli.py` | 命令行启动入口 |

业务服务依赖抽象 Port，不直接依赖具体数据库或模型供应商。以后可以把 JSON Repository 替换为 SQLite/PostgreSQL，把 Fixture LLM 替换为真实模型 Gateway。

## 3. 核心工作流

### 3.1 Agent 对话

```text
用户消息 -> Message Repository
         -> Memory Retrieval(user_id)
         -> Prompt 构造（相关记忆 + 当前问题）
         -> LLMGateway
         -> Fixture 返回结构化答案
         -> Assistant Message Repository
```

每轮对话都会按 `user_id` 检索长期记忆。长期记忆不绑定某一个 Session，因此同一用户开启新 Session 后仍可检索此前的记忆。

### 3.2 Memory 写入

```text
对话文本
  -> 构造 Memory Writer Prompt
  -> Mock LLM Fixture 返回候选 memories
  -> Python 校验字段、过滤空内容
  -> 按 user_id 加载已有记忆
  -> 精确去重 / 新增
  -> JSON Repository 持久化
```

一条 Memory 是一个可独立检索和更新的信息单元；一个 User 对应多条 Memory。`memory_kind` 表示认知类型（semantic、episodic、procedural、reflection），`memory_domain` 表示业务主题（preference、interest、project 等），两个字段不是同一个维度。

### 3.3 任务规划与工具执行

```text
Goal -> Planner Prompt -> Mock TaskPlan
     -> Python 创建 Task / TaskStep
     -> Executor 顺序执行步骤
     -> Tool Registry 路由工具
     -> Fixture Tool 返回固定结果
     -> 更新状态并写事件日志
```

Planner 只负责提出计划；Python Executor 负责执行。工具返回值来自本地 JSON，但工具选择、调用顺序、异常处理和状态变更由真实代码完成。

## 4. Memory 模型

核心字段：

- `memory_id`：唯一标识。
- `user_id`：记忆归属用户。
- `memory_kind`：semantic / episodic / procedural / reflection。
- `memory_domain`：preference / interest / project / knowledge 等。
- `content` / `summary`：正文与摘要。
- `confidence` / `importance`：可信度与重要度。
- `status`：active / superseded / archived。
- `tags` / `entities`：检索辅助信息。
- `source_refs`：来源 Session。
- `related_memory_ids`：关联记忆。
- `access_count` / `version`：访问次数与版本号。

## 5. Mock LLM 的 STRICT 匹配

Fixture 文件命名规则：

```text
fixtures/llm/{operation}__{call_id}.json
```

例如 `memory_extract__extract_demo_001.json` 对应 `operation=memory_extract`、`call_id=extract_demo_001`。Fixture 内容是模型输出，不是 Prompt。Prompt 由业务代码实时构造，并写入运行目录的 `llm_calls/`。

STRICT 模式下，找不到对应 Fixture 就明确报错，不进行模糊匹配或默认 fallback，避免错误数据掩盖调用路径问题。

## 6. 目录结构

```text
agent-memory-lab/
├── README.md
├── pyproject.toml
├── src/agent_memory_lab/
│   ├── __init__.py     # 包元信息
│   ├── __main__.py     # python -m 启动入口
│   ├── models.py       # 领域模型
│   ├── ports.py        # 抽象端口
│   ├── storage.py      # JSON Repository
│   ├── mock_llm.py     # Fixture LLM Gateway
│   ├── fixtures.py     # Fixture Embedding / Tool
│   ├── memory.py       # Memory 写入、去重、检索
│   ├── agent.py        # Agent、Planner、Executor
│   ├── bootstrap.py    # 依赖组装
│   └── cli.py          # CLI
├── data/               # 随包附带的 Demo 样例运行数据
├── fixtures/
│   ├── llm/            # 模型返回数据
│   ├── tools/          # 工具返回数据
│   └── embeddings/     # 固定向量 Fixture（embeddings.json）
├── data/               # 运行时 JSON 文件
└── tests/
```

## 7. 安装和运行

要求 Python 3.11。

```bash
python3.11 -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m agent_memory_lab --demo
```

若不安装项目，也可以：

```bash
PYTHONPATH=src python -m agent_memory_lab --demo
```

指定数据目录：

```bash
python -m agent_memory_lab --demo --data-dir data/experiment_001
```

## 8. 演示内容

内置演示依次完成：

1. 创建新用户和 Session（新用户初始没有 Memory）。
2. Memory Writer Fixture 返回 Python 版本偏好和 Agent Memory 学习兴趣两条记忆。
3. Agent 对话检索相关记忆，构造 Prompt 并返回固定答案。
4. Planner 将目标拆为两个工具步骤。
5. Executor 调用天气工具和文本摘要工具的本地 Fixture。
6. 将记忆、消息、任务、工具执行、LLM 请求/响应和事件写入 JSON 文件。

## 9. 运行产物

压缩包内已附带一份 Demo 实际生成的样例数据，默认运行时也写入 `data/runtime/`：

| 文件 | 用途 |
|---|---|
| `users.json` / `sessions.json` | 用户和会话 |
| `messages.json` | 对话消息 |
| `memories.json` | 长期记忆 |
| `tasks.json` | Task 与步骤状态 |
| `tool_executions.json` | 工具执行记录 |
| `run_demo/llm_calls/` | 每次 Prompt 与 Fixture 响应 |
| `run_demo/events.jsonl` | 任务事件流 |

## 10. 测试

```bash
pytest
```

当前 6 个测试覆盖用户记忆隔离、重复记忆更新、缺少 LLM Fixture 时显式失败、Embedding Fixture 匹配/维度校验，以及完整离线 Demo 的运行产物。

## 11. 当前实现边界

这是教学实验版，尚不等同生产系统：

1. JSON 文件仓储适合单进程、单写者；不提供多进程事务和分布式锁。
2. Embedding Provider 优先读取 `fixtures/embeddings/embeddings.json` 中的固定向量；未命中时回退到确定性哈希向量。两者都只是教学 Fixture，不代表真实语义 Embedding。
3. 记忆去重当前是规范化精确匹配；语义冲突判断、MERGE / SUPERSEDE 决策待扩展。
4. 任务按顺序执行；完整 DAG 依赖检查、并行调度待扩展。
5. `recover_task` 演示跳过已完成步骤；跨进程加载、工具幂等账本仍待完善。
6. 当前时间戳使用系统 UTC 时间；若要完全可重放，应注入 FixedClock 和确定性 ID Provider。
7. 当前提供 Scenario Demo，尚未提供完整自由输入的交互式 CLI。

## 12. 推荐扩展路线

- Phase 2：FixedClock、DeterministicIdProvider、统一 RunContext、Fixture 输入指纹校验。
- Phase 3：记忆冲突决策、版本历史、衰减、归档和遗忘。
- Phase 4：Task DAG 校验、持久化恢复、工具幂等。
- Phase 5：交互式输入、实验配置、运行结果 diff。
- Phase 6：逐步替换 Adapter，接入真实 LLM、Embedding 和数据库。

**核心原则：Fixture 只替代外部依赖，不能替代本来应该由 Python 业务层执行的逻辑。**


## 13. 完整性检查说明

本项目压缩包应包含以下关键目录：

- `src/agent_memory_lab/`：全部 Python 源码模块（含 `__main__.py`）。
- `tests/`：自动化测试。
- `fixtures/llm/`、`fixtures/tools/`、`fixtures/embeddings/`：离线模拟数据。
- `data/runtime/`：随包提供的 Demo 实际运行产物，可直接查看；重新运行时可指定其他 `--data-dir`。

检查命令：

```bash
python -m compileall -q src tests
pytest -q
python -m agent_memory_lab --demo
```
