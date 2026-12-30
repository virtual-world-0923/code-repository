"""JSON 文件仓储。适合本地单进程实验，不提供数据库级并发事务。"""

import json
import os
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from src.models import Memory, Message, Session, Task, ToolExecution, User

T = TypeVar("T", bound=BaseModel) # # 定义泛型变量 T，限制它必须是 BaseModel 或其子类


class JsonStore:
    def __init__(self, root: Path):
        self.root = root # data/runtime

    def read_all(self, name: str, model: type[T]) -> list[T]:
        """读取 name json，返回 model 实例 list """
        p = self.root / f"{name}.json"
        if not p.exists():
            return []
        return [model.model_validate(x) for x in json.loads(p.read_text(encoding="utf-8"))] # model_validate 把 Python 字典转成模型实例

    def write_all(self, name: str, items: list[BaseModel]):
        p = self.root / f"{name}.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps([x.model_dump(mode="json") for x in items], ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)


class FileMemoryRepository:
    def __init__(self, store: JsonStore):
        self.store = store

    def list_by_user(self, user_id):
        return [m for m in self.store.read_all("memories", Memory) if m.user_id == user_id]

    def get(self, memory_id):
        return next((m for m in self.store.read_all("memories", Memory) if m.memory_id == memory_id), None)

    def save(self, memory):
        items = self.store.read_all("memories", Memory)
        for i, old in enumerate(items):
            if old.memory_id == memory.memory_id:
                items[i] = memory
                break
        else:
            items.append(memory)
        self.store.write_all("memories", items)


class FileDataRepository:
    MODELS = {"users": User, "sessions": Session, "messages": Message, "tasks": Task, "tool_executions": ToolExecution}

    def __init__(self, store: JsonStore):
        self.store = store

    def add(self, collection: str, item:BaseModel):
        items = self.store.read_all(collection, self.MODELS[collection])
        items.append(item)
        self.store.write_all(collection, items)

    def list(self, collection):
        return self.store.read_all(collection, self.MODELS[collection])
