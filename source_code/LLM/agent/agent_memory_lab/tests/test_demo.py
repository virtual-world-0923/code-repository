import json

from agent_memory_lab.bootstrap import build_app


def test_full_offline_demo_creates_runtime_artifacts(tmp_path):
    project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
    app = build_app(tmp_path / "data", project_root / "fixtures")
    app.run_demo()

    runtime = tmp_path / "data"
    assert json.loads((runtime / "memories.json").read_text(encoding="utf-8"))
    assert json.loads((runtime / "messages.json").read_text(encoding="utf-8"))
    assert json.loads((runtime / "tasks.json").read_text(encoding="utf-8"))
    assert (runtime / "run_demo" / "events.jsonl").exists()
    assert len((runtime / "run_demo" / "events.jsonl").read_text(encoding="utf-8").splitlines()) >= 5
