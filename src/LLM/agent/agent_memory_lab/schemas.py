"""核心数据结构定义"""
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any
import time


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"  # 消息发送方角色，用于区分指令、用户输入、模型回复与工具返回
    content: str                                            # 消息的具体文本内容，用于拼接上下文与估算 Token
    turn_id: int = 0                                        # 所属对话轮次编号，用于滑窗保留、摘要标注与顺序追踪
    tool_call_id: Optional[str] = None                      # 工具调用唯一标识，用于将工具返回结果与对应调用配对
    tool_name: Optional[str] = None                         # 被调用的工具名称，便于日志排查与裁剪统计
    timestamp: float = field(default_factory=time.time)   # 消息创建时间戳，记录该条消息生成的精确时间[cite: 1]

    def estimate_tokens(self) -> int:
        # 用近似估算：英文约4字符/token，中文约1.5字符/token，这里简化为 len // 2 + 4
        return max(1, len(self.content) // 2 + 4)


@dataclass
class WorkingState:
    """结构化工作状态 (State / Scratchpad)：比纯聊天记录更可控、不易遗忘"""
    session_id: str                                             # 当前会话 ID，用于标识这次独立对话；切换新会话时短期记忆会重置，但长期记忆会保留
    current_goal: str = ""                                      # 当前轮或当前阶段的核心目标
    plan_steps: List[str] = field(default_factory=list)         # 计划步骤列表。规划（Planning）阶段拆解出的子任务列表（如检查状态、读日志、查 SQL）
    current_step_idx: int = 0                                   # 当前执行到的步骤下标（从 0 开始），随任务推进递增并受限于 plan_steps 的长度边界
    active_constraints: List[str] = field(default_factory=list) # 当前生效的硬约束列表（如“生产库禁止全表锁”），通常去重追加，确保跨多轮仍被遵守
    key_artifacts: Dict[str, Any] = field(default_factory=dict) # 关键中间产物或结果的键值映射

    # 把内存里的结构化工作状态（WorkingState）渲染成一段可直接拼进 Prompt 的纯文本块
    def to_prompt_block(self) -> str:
        steps_str = "\n".join(
            f"  {'[x]' if i < self.current_step_idx else ('[>]' if i == self.current_step_idx else '[ ]')} {i+1}. {s}"
            for i, s in enumerate(self.plan_steps)
        )
        constraints_str = "; ".join(self.active_constraints) if self.active_constraints else "无"
        artifacts_str = "; ".join(f"{k}={v}" for k, v in self.key_artifacts.items()) if self.key_artifacts else "无"
        return (
            f"[WorkingState | Session: {self.session_id}]\n"
            f"- 当前目标: {self.current_goal}\n"
            f"- 硬性约束: {constraints_str}\n"
            f"- 关键产物: {artifacts_str}\n"
            f"- 执行计划:\n{steps_str if steps_str else '  (未规划)'}"
        )


@dataclass
class MemoryItem:
    """长期记忆统一条目（支持情景、语义、程序三类记忆与版本/冲突管理）"""
    id: str                                         # 记忆条目的唯一标识，用于检索引用、日志追踪与版本关联
    memory_type: str             # "episodic" | "semantic" | "procedural"  # 记忆类型，区分情景、语义与程序性记忆
    content: str                                    # 记忆内容	正文描述
    created_days_ago: float = 0.0                   # 已创建天数,距今创建天数，用于衡量时间跨度与衰减
    last_accessed_days_ago: float = 0.0             # 距今上次被访问天数，用于计算闲置惩罚与热度
    access_count: int = 1                           # 累计命中/访问次数，用于频次加权与淘汰判断
    importance: float = 0.5      # 0.0 ~ 1.0      # 基础重要度评分，影响检索排序与保留分数
    tags: List[str] = field(default_factory=list)   # 关键词标签列表，辅助过滤与精确匹配
    session_id: str = ""                            # 来源会话ID，记录该记忆最初产生的对话上下文
    # 用于语义冲突检测与图谱关系 (head, relation, tail)
    subject: Optional[str] = None                   # 知识三元组主语，标识所属实体或主体
    predicate: Optional[str] = None                 # 知识三元组谓语，标识属性或关系类型
    obj: Optional[str] = None                       # 知识三元组宾语，标识具体属性值或客体
    # 版本化与有效期控制
    version: int = 1                                # 记忆版本号，发生冲突覆盖后递增
    status: str = "active"       # "active" | "superseded" | "expired"  # 生命周期状态，区分生效中、已替代或已过期
    supersedes_id: Optional[str] = None             # 被替代的旧记忆 ID，用于保留历史追溯链
    metadata: Dict[str, Any] = field(default_factory=dict)  # 扩展元数据字典，存放额外属性与调试信息

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
