"""领域对象：只描述业务数据，不处理外部 I/O。"""
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def now_utc():
    return datetime.now(timezone.utc)

class MemoryKind(str, Enum):
    SEMANTIC="semantic"; EPISODIC="episodic"; PROCEDURAL="procedural"; REFLECTION="reflection"
class MemoryStatus(str, Enum):
    ACTIVE="active"; SUPERSEDED="superseded"; ARCHIVED="archived"
class TaskStatus(str, Enum):
    PENDING="pending"; RUNNING="running"; COMPLETED="completed"; FAILED="failed"
class StepStatus(str, Enum):
    PENDING="pending"; RUNNING="running"; COMPLETED="completed"; FAILED="failed"

class User(BaseModel):
    user_id: str
    created_at: datetime = Field(default_factory=now_utc)
    metadata: dict[str, Any] = Field(default_factory=dict)

class Session(BaseModel):
    session_id: str
    user_id: str
    created_at: datetime = Field(default_factory=now_utc)
    status: str = "active"
    summary: str = ""

class Message(BaseModel):
    message_id: str
    user_id: str
    session_id: str
    role: str
    content: str
    created_at: datetime = Field(default_factory=now_utc)
    metadata: dict[str, Any] = Field(default_factory=dict)

class Memory(BaseModel):
    """一条记忆是可独立检索、更新和失效的信息单元。"""
    model_config = ConfigDict(use_enum_values=True)
    memory_id: str
    user_id: str
    memory_kind: MemoryKind
    memory_domain: str
    content: str
    summary: str = ""
    confidence: float = 0.9
    importance: float = 0.5
    status: MemoryStatus = MemoryStatus.ACTIVE
    tags: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    source_refs: list[str] = Field(default_factory=list)
    related_memory_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=now_utc)
    updated_at: datetime = Field(default_factory=now_utc)
    access_count: int = 0
    version: int = 1

class TaskStep(BaseModel):
    step_id: str
    task_id: str
    order: int
    description: str
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    result: Any = None
    error: str | None = None

class Task(BaseModel):
    task_id: str
    user_id: str
    session_id: str
    goal: str
    status: TaskStatus = TaskStatus.PENDING
    steps: list[TaskStep] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=now_utc)
    updated_at: datetime = Field(default_factory=now_utc)

class ToolExecution(BaseModel):
    execution_id: str
    task_id: str
    step_id: str
    tool_name: str
    arguments: dict[str, Any]
    result: Any
    idempotency_key: str
    created_at: datetime = Field(default_factory=now_utc)

class LLMRequest(BaseModel):
    operation: str
    call_id: str
    system_prompt: str
    user_prompt: str
    input_fingerprint: str
class LLMResponse(BaseModel):
    operation: str
    call_id: str
    output: dict[str, Any]
