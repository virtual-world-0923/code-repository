import json

import pytest

from agent_memory_lab.fixtures import FixtureEmbeddingProvider


def test_embedding_fixture_exact_match_and_fallback(tmp_path):
    fixture = tmp_path / "embeddings.json"
    fixture.write_text(json.dumps({
        "dimensions": 3,
        "vectors": {"Hello": [1, 0, 0]},
    }), encoding="utf-8")

    provider = FixtureEmbeddingProvider(fixture_path=fixture)
    assert provider.embed(" hello ") == [1.0, 0.0, 0.0]
    assert len(provider.embed("not in fixture")) == 3
    assert provider.embed("not in fixture") == provider.embed("not in fixture")


def test_embedding_fixture_rejects_wrong_dimensions(tmp_path):
    fixture = tmp_path / "embeddings.json"
    fixture.write_text(json.dumps({
        "dimensions": 3,
        "vectors": {"bad": [1, 0]},
    }), encoding="utf-8")

    with pytest.raises(ValueError, match="Embedding 维度错误"):
        FixtureEmbeddingProvider(fixture_path=fixture)
