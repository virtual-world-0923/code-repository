"""核心数据结构定义"""
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any
import time


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    turn_id: int = 0
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def estimate_tokens(self) -> int:
        # 用近似估算：英文约4字符/token，中文约1.5字符/token，这里简化为 len // 2 + 4
        return max(1, len(self.content) // 2 + 4)


@dataclass
class WorkingState:
    """结构化工作状态 (State / Scratchpad)：比纯聊天记录更可控、不易遗忘"""
    session_id: str
    current_goal: str = ""
    plan_steps: List[str] = field(default_factory=list)
    current_step_idx: int = 0
    active_constraints: List[str] = field(default_factory=list)
    key_artifacts: Dict[str, Any] = field(default_factory=dict)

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
    id: str
    memory_type: str             # "episodic" | "semantic" | "procedural"
    content: str
    created_days_ago: float = 0.0
    last_accessed_days_ago: float = 0.0
    access_count: int = 1
    importance: float = 0.5      # 0.0 ~ 1.0
    tags: List[str] = field(default_factory=list)
    session_id: str = ""
    # 用于语义冲突检测与图谱关系 (head, relation, tail)
    subject: Optional[str] = None
    predicate: Optional[str] = None
    obj: Optional[str] = None
    # 版本化与有效期控制
    version: int = 1
    status: str = "active"       # "active" | "superseded" | "expired"
    supersedes_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
