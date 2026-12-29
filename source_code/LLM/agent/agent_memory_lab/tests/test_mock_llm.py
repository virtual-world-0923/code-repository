import pytest
from agent_memory_lab.mock_llm import FixtureLLMGateway,FixtureNotFoundError
from agent_memory_lab.models import LLMRequest
def test_missing_fixture_raises(tmp_path):
    gateway=FixtureLLMGateway(tmp_path)
    request=LLMRequest(operation="missing",call_id="nope",system_prompt="s",user_prompt="u",input_fingerprint="fp")
    with pytest.raises(FixtureNotFoundError): gateway.complete(request)
