"""严格 Fixture 匹配的 Mock LLM；不会调用网络或真实模型。"""

import json
from pathlib import Path

from src.models import LLMRequest, LLMResponse


class FixtureNotFoundError(RuntimeError):
    pass


class FixtureLLMGateway:
    """模拟LLM大模型输入和返回"""
    def __init__(self, fixture_dir: Path):
        self.fixture_dir = fixture_dir # fixtures/llm
        self.calls_dir = None

    def set_run_dir(self, run_dir: Path):
        self.calls_dir = run_dir / "llm_calls" # data/runtime/run_demo/llm_calls

    def complete(self, request: LLMRequest) -> LLMResponse:
        path = self.fixture_dir / f"{request.operation}__{request.call_id}.json"
        if not path.exists():
            raise FixtureNotFoundError(f"缺少 Fixture：{path.name}；请检查 operation / call_id。")
        response = LLMResponse(operation=request.operation, call_id=request.call_id, output=json.loads(path.read_text(encoding="utf-8")))
        # 保存 Prompt 原文和模型模拟输出，便于理解“发给模型”的内容。
        if self.calls_dir:
            record = {"request": request.model_dump(mode="json"), "response": response.model_dump(mode="json")}
            (self.calls_dir / f"{request.call_id}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return response
