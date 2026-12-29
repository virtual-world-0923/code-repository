from agent_memory_lab.storage import JsonStore,FileMemoryRepository
from agent_memory_lab.fixtures import FixtureEmbeddingProvider
from agent_memory_lab.memory import MemoryService
from agent_memory_lab.models import LLMResponse
class FakeLLM:
    def complete(self,request):
        return LLMResponse(operation=request.operation,call_id=request.call_id,output={"memories":[{
            "memory_id":"m1","memory_kind":"semantic","memory_domain":"preference",
            "content":"用户偏好 Python 3.11。","importance":0.8}]})
def test_memory_write_and_user_scope(tmp_path):
    repo=FileMemoryRepository(JsonStore(tmp_path))
    service=MemoryService(repo,FakeLLM(),FixtureEmbeddingProvider())
    service.extract_and_save("u1","s1","dialogue","c1")
    assert len(repo.list_by_user("u1"))==1
    assert repo.list_by_user("u2")==[]
def test_duplicate_updates_source_refs(tmp_path):
    repo=FileMemoryRepository(JsonStore(tmp_path))
    service=MemoryService(repo,FakeLLM(),FixtureEmbeddingProvider())
    service.extract_and_save("u1","s1","dialogue","c1")
    service.extract_and_save("u1","s2","dialogue","c2")
    items=repo.list_by_user("u1")
    assert len(items)==1
    assert set(items[0].source_refs)=={"s1","s2"}
