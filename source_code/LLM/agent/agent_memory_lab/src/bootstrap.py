"""Composition Root：唯一负责把具体 Adapter 注入业务服务的地方。"""

from pathlib import Path

from .agent import AgentService
from .fixtures import FixtureEmbeddingProvider, FixtureTool, ToolRegistry
from .memory import MemoryService
from .mock_llm import FixtureLLMGateway
from .storage import FileDataRepository, FileMemoryRepository, JsonStore


class Application:
    def __init__(self, agent, memory):
        self.agent = agent
        self.memory = memory

    def run_demo(self):
        uid, sid = "user_demo", "session_demo_001"
        self.agent.create_user_and_session(uid, sid)
        memories = self.memory.extract_and_save(uid, sid, "我偏好使用 Python 3.11，并且正在学习 Agent Memory。", "extract_demo_001")
        print(f"[Memory Writer] 写入/更新 {len(memories)} 条记忆")
        print("[Agent]", self.agent.chat(uid, sid, "我正在学习什么？", "chat_demo_001"))
        task = self.agent.plan_and_execute(uid, sid, "收集天气数据并生成简短摘要", "plan_demo_001")
        print(f"[Task] {task.status.value}，步骤数={len(task.steps)}")
        print("运行数据目录：", self.agent.run_dir.resolve())


def build_app(data_dir: Path, fixtures_dir: Path):
    data_dir.mkdir(parents=True, exist_ok=True)
    store = JsonStore(data_dir)

    tools = ToolRegistry()
    tools.register(FixtureTool("weather_lookup", fixtures_dir / "tools/weather_lookup.json"))
    tools.register(FixtureTool("summarize_text", fixtures_dir / "tools/summarize_text.json"))

    data_repo = FileDataRepository(store)

    mem_repo = FileMemoryRepository(store)

    llm = FixtureLLMGateway(fixtures_dir / "llm")
    run_dir = data_dir / "run_demo"
    run_dir.mkdir(parents=True, exist_ok=True)
    llm.set_run_dir(run_dir)

    fep = FixtureEmbeddingProvider(fixture_path=fixtures_dir / "embeddings" / "embeddings.json")

    memory = MemoryService(mem_repo, llm, fep)
    agent = AgentService(data_repo, memory, llm, tools, run_dir)
    
    return Application(agent, memory)


def main():
    app = build_app(Path("data/runtime"), Path("fixtures"))
    app.run_demo()

if __name__ == "__main__":
    main()