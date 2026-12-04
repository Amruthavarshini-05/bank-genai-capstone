"""Chunking, prompt rendering and JSON validation tests."""
import os

from app.extract import chunk_pages, count_tokens
from app.prompts import PromptRegistry
from app.schemas import parse_llm_answer


PROMPTS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts")


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(3000))
    chunks = chunk_pages([(1, text), (2, "short page two")], chunk_size=300, overlap=50)
    assert all(c.tokens <= 300 for c in chunks)
    assert chunks[-1].page == 2 and chunks[-1].text == "short page two"
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # overlap: end of chunk 0 appears at start of chunk 1
    assert chunks[0].text.split()[-1] in chunks[1].text


def test_count_tokens():
    assert 0 < count_tokens("What is the minimum balance?") < 20


def test_prompts_are_versioned_and_render():
    reg = PromptRegistry(PROMPTS)
    assert reg.active_versions()["rag_qa"] == "3"
    t = reg.get("rag_qa")
    msgs = t.render(context="[Source 1: a.pdf | page 1]\nX", question="Q?")
    assert msgs[0]["role"] == "system" and "answer ONLY from the provided context" in msgs[0]["content"]
    assert len(t.few_shot) >= 1 and msgs[-1]["content"].endswith("Q?")
    assert set(reg.list_all()["rag_qa"]) >= {"1", "2", "3"}


def test_json_validation():
    ok, err = parse_llm_answer('{"answer":"x","sources":[{"document":"a.pdf","page":1}],"confidence":"high"}')
    assert err is None and ok.confidence == 0.9
    bad, err = parse_llm_answer("not json")
    assert bad is None and err.startswith("invalid_json")
    bad, err = parse_llm_answer('{"answer":"x","sources":[],"confidence":7}')
    assert bad is None and err.startswith("schema_error")
