"""Agent Runtime：多轮对话、Planner、Executor 和工具路由。"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.fixtures import ToolRegistry
from src.memory import MemoryService
from src.mock_llm import FixtureLLMGateway
from src.models import LLMRequest, Message, Session, StepStatus, Task, TaskStatus, TaskStep, ToolExecution, User
from src.storage import FileDataRepository


class AgentService:
    def __init__(self, data, memory, llm, tools, run_dir: Path):
        self.data: FileDataRepository = data
        self.memory: MemoryService = memory
        self.llm: FixtureLLMGateway = llm
        self.tools: ToolRegistry = tools
        self.run_dir: Path = run_dir
        self.events: Path = run_dir / "events.jsonl"
        self.events.parent.mkdir(parents=True, exist_ok=True)

    def _event(self, event_type, payload):
        record = {"type": event_type, "at": datetime.now(timezone.utc).isoformat(), "payload": payload}
        with self.events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def create_user_and_session(self, user_id: str, session_id: str):
        user = User(user_id=user_id)
        session = Session(session_id=session_id, user_id=user_id)
        self.data.add("users", user)
        self.data.add("sessions", session)
        return user, session

    def chat(self, user_id, session_id, user_text, call_id):
        # 每轮先存用户消息，再检索同一 user_id 的长期记忆。
        self.data.add("messages", Message(message_id=f"{call_id}_user", user_id=user_id, session_id=session_id, role="user", content=user_text))
        memories = self.memory.retrieve(user_id, user_text)
        context = "\n".join("- " + m.content for m in memories) or "（无相关长期记忆）"
        request = LLMRequest(
            operation="agent_chat",
            call_id=call_id,
            system_prompt="你是带长期记忆的 Agent。结合相关记忆回答，不要编造。",
            user_prompt=f"相关长期记忆：\n{context}\n\n用户问题：{user_text}",
            input_fingerprint=hashlib.sha256(user_text.encode()).hexdigest(),
        )
        answer = str(self.llm.complete(request).output["answer"])
        self.data.add("messages", Message(message_id=f"{call_id}_assistant", user_id=user_id, session_id=session_id, role="assistant", content=answer))
        self._event("agent_replied", {"session_id": session_id, "call_id": call_id})
        return answer

    def plan_and_execute(self, user_id, session_id, goal, call_id):
        request = LLMRequest(
            operation="task_plan", call_id=call_id, system_prompt="将目标拆成步骤，工具名必须是已注册工具。", user_prompt=f"目标：{goal}", input_fingerprint=hashlib.sha256(goal.encode()).hexdigest()
        )
        plan = self.llm.complete(request).output
        task_id = f"task_{call_id}"
        steps = [
            TaskStep(
                step_id=f"{task_id}_step_{i}",
                task_id=task_id,
                order=i,
                description=x["description"],
                tool_name=x.get("tool_name"),
                tool_args=x.get("tool_args", {}),
                depends_on=x.get("depends_on", []),
            )
            for i, x in enumerate(plan.get("steps", []), 1)
        ]
        task = Task(task_id=task_id, user_id=user_id, session_id=session_id, goal=goal, status=TaskStatus.RUNNING, steps=steps)
        self._event("task_created", {"task_id": task_id, "steps": len(steps)})
        self._execute_pending(task)
        return task

    def _execute_pending(self, task):
        # 本版采用顺序执行。失败时停止后续步骤，并持久化失败状态。
        for step in task.steps:
            if step.status == StepStatus.COMPLETED:
                continue
            step.status = StepStatus.RUNNING
            self._event("step_started", {"task_id": task.task_id, "step_id": step.step_id})
            try:
                if step.tool_name:
                    result = self.tools.execute(step.tool_name, step.tool_args)
                    execution = ToolExecution(
                        execution_id=f"exec_{step.step_id}",
                        task_id=task.task_id,
                        step_id=step.step_id,
                        tool_name=step.tool_name,
                        arguments=step.tool_args,
                        result=result,
                        idempotency_key=f"{task.task_id}:{step.step_id}",
                    )
                    self.data.add("tool_executions", execution)
                    step.result = result
                else:
                    step.result = {"status": "completed", "note": "纯逻辑步骤"}
                step.status = StepStatus.COMPLETED
                self._event("step_completed", {"step_id": step.step_id})
            except Exception as exc:
                step.status = StepStatus.FAILED
                step.error = str(exc)
                task.status = TaskStatus.FAILED
                self._event("step_failed", {"step_id": step.step_id, "error": str(exc)})
                break
        else:
            task.status = TaskStatus.COMPLETED
        self.data.add("tasks", task)

    def recover_task(self, task):
        """对已加载任务跳过 completed 步骤；生产级恢复还需持久化加载和幂等账本。"""
        task.status = TaskStatus.RUNNING
        self._execute_pending(task)
        return task
