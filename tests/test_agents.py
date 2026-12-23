"""Agent katmanının sahte arama ve sahte LLM ile testleri (0 API çağrısı)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from eval.gemini_gateway import CallContext, GatewayGeneratorBackend, GeminiGateway
from src.agents.graph import AgenticRAG
from src.agents.langchain_example import ask, build_langchain_agent
from src.core.chunker import Chunk
from src.core.config import Settings
from src.core.generator import REFUSAL_MESSAGE, BaseLLMBackend, GenerationStats, RawLLMResponse
from src.core.retriever import RetrievedChunk

Q28 = "How do RAG-Sequence and RAG-Token differ, and why is RAG-Token better on Jeopardy?"
SUFFICIENT = json.dumps({"sufficient": True, "missing": "", "queries": []})


def _hit(chunk_id: str, page: int, p: float = 0.8) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=chunk_id, text=f"metin {chunk_id}", source="rag.pdf", page=page, chunk_index=0, doc_hash="h"
    )
    return RetrievedChunk(chunk=chunk, rank=1, score=p, mode="hybrid", rerank_score=p)


def _insufficient(*queries: str) -> str:
    return json.dumps({"sufficient": False, "missing": "eksik", "queries": list(queries)})


class FakePipeline:
    def __init__(self, results: dict[str, list[RetrievedChunk]]) -> None:
        self.results = results
        self.queries: list[str] = []

    def search(self, query, *, reranker_provider, use_rewrite):
        assert use_rewrite is False  # çekirdek rewriter kapıyı atlayıp Gemini'ye gider
        self.queries.append(query)
        return self.results[query]


class FakeLLM(BaseLLMBackend):
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.purposes: list[str] = []
        self.prompts: list[str] = []

    def factory(self, purpose, chunks):
        self.purposes.append(purpose)
        return self

    def generate(self, system_prompt, user_prompt, **_):
        self.prompts.append(user_prompt)
        return RawLLMResponse(self.replies.pop(0), GenerationStats("fake", "fake", "off", "", 0.0))


def _ids(state) -> list[str]:
    return [c.chunk.chunk_id for c in state["chunks"]]


def _nodes(state) -> list[str]:
    return [entry["node"] for entry in state["trace"]]


# --- İstenen dört senaryo ---


def test_sufficient_context_answers_directly():
    pipeline = FakePipeline({"soru": [_hit("a", 3)]})
    llm = FakeLLM(SUFFICIENT, "Cevap [rag.pdf, s.3].")
    state = AgenticRAG(pipeline, llm.factory).run("soru")
    assert _nodes(state) == ["retrieve", "grade", "generate"]
    assert state["answer"] == "Cevap [rag.pdf, s.3]."
    assert [(c.page, c.chunk_id) for c in state["citations"]] == [(3, "a")]
    assert (state["llm_calls"], state["refusal_layer"], state["stop_reason"]) == (2, None, "sufficient")


def test_partial_context_is_completed_and_merged():
    pipeline = FakePipeline(
        {
            Q28: [_hit("p6_c64", 6), _hit("p6_c62", 6)],
            "RAG-Token marginalization": [_hit("p3_c26", 3), _hit("p6_c64", 6, 0.2)],
        }
    )
    llm = FakeLLM(
        _insufficient("RAG-Token marginalization"),
        SUFFICIENT,
        "Fark [rag.pdf, s.3]. Neden [rag.pdf, s.6]. Uydurma [rag.pdf, s.99].",
    )
    state = AgenticRAG(pipeline, llm.factory).run(Q28)
    assert _nodes(state) == ["retrieve", "grade", "retrieve", "grade", "generate"]
    assert _ids(state) == ["p6_c64", "p6_c62", "p3_c26"]  # eskiler korunur, tekrar eklenmez
    assert state["chunks"][0].score == 0.8
    assert {c.page for c in state["citations"]} == {3, 6}
    assert state["unverified_citations"] == ["[rag.pdf, s.99]"]
    assert llm.purposes == ["grade:1", "grade:2", "answer"]
    assert Q28 in llm.prompts[-1] and "metin p6_c64" in llm.prompts[-1] and "metin p3_c26" in llm.prompts[-1]


def test_out_of_corpus_is_refused_without_llm_or_rewrite():
    pipeline = FakePipeline({"İstanbul nüfusu": [_hit("a", 1, 0.121)]})
    llm = FakeLLM()
    state = AgenticRAG(pipeline, llm.factory).run("İstanbul nüfusu")
    assert _nodes(state) == ["retrieve", "refuse"]
    assert pipeline.queries == ["İstanbul nüfusu"]
    assert (state["answer"], state["refusal_layer"], state["llm_calls"]) == (REFUSAL_MESSAGE, 1, 0)
    assert state["refusal_reason"].startswith("retrieval_gate:low_rerank_score")
    assert llm.purposes == []


def test_never_sufficient_context_stops_after_two_retries():
    pipeline = FakePipeline({"soru": [_hit("a", 1)], "r1": [_hit("b", 2)], "r2": [_hit("c", 3)]})
    llm = FakeLLM(_insufficient("r1"), _insufficient("r2"), REFUSAL_MESSAGE)
    state = AgenticRAG(pipeline, llm.factory).run("soru")
    assert pipeline.queries == ["soru", "r1", "r2"]
    assert _ids(state) == ["a", "b", "c"]
    assert (state["llm_calls"], state["stop_reason"]) == (3, "max_searches")
    assert (state["answer"], state["refusal_layer"]) == (REFUSAL_MESSAGE, 2)


# --- Sınır durumları ---


def test_split_queries_share_the_three_search_budget():
    pipeline = FakePipeline({"soru": [_hit("a", 1)], "r1": [_hit("b", 2)], "r2": [_hit("c", 3)]})
    llm = FakeLLM(_insufficient("r1", "r2", "r3"), "Cevap [rag.pdf, s.2].")
    state = AgenticRAG(pipeline, llm.factory).run("soru")
    assert pipeline.queries == ["soru", "r1", "r2"]
    assert (_ids(state), state["llm_calls"]) == (["a", "b", "c"], 2)


def test_second_round_split_cannot_exceed_budget():
    pipeline = FakePipeline({"soru": [_hit("a", 1)], "r1": [_hit("b", 2)], "r2": [_hit("c", 3)]})
    llm = FakeLLM(_insufficient("r1"), _insufficient("r2", "r3"), "Cevap [rag.pdf, s.2].")
    AgenticRAG(pipeline, llm.factory).run("soru")
    assert pipeline.queries == ["soru", "r1", "r2"]


def test_repeated_query_is_not_searched_again():
    pipeline = FakePipeline({"soru": [_hit("a", 1)]})
    llm = FakeLLM(_insufficient("  SORU "), REFUSAL_MESSAGE)
    state = AgenticRAG(pipeline, llm.factory).run("soru")
    assert (len(pipeline.queries), state["stop_reason"]) == (1, "no_new_queries")


@pytest.mark.parametrize("extra", [[_hit("a", 1)], [_hit("x", 9, 0.05)]])
def test_retry_without_useful_chunks_stops_early(extra):
    pipeline = FakePipeline({"soru": [_hit("a", 1)], "r1": extra})
    llm = FakeLLM(_insufficient("r1"), REFUSAL_MESSAGE)
    state = AgenticRAG(pipeline, llm.factory).run("soru")
    assert (_ids(state), state["stop_reason"], state["llm_calls"]) == (["a"], "no_new_chunks", 2)


@pytest.mark.parametrize("reply", ["yeterli", "{bozuk}", '{"queries": []}'])
def test_unparsable_grade_falls_through_to_grounded_answer(reply):
    llm = FakeLLM(reply, REFUSAL_MESSAGE)
    state = AgenticRAG(FakePipeline({"soru": [_hit("a", 1)]}), llm.factory).run("soru")
    assert (state["stop_reason"], state["sufficient"], state["refusal_layer"]) == ("grade_unparsable", None, 2)


def test_gemini_reranker_is_rejected():
    with pytest.raises(ValueError):
        AgenticRAG(FakePipeline({}), FakeLLM().factory, reranker_provider="gemini")


def test_agent_calls_go_through_the_gateway(tmp_path):
    sent = []

    def generate_content(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            text=SUFFICIENT if len(sent) == 1 else "Cevap [rag.pdf, s.3].",
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
            usage_metadata=None,
        )

    gateway = GeminiGateway(
        SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
        model="gemini-3.5-flash-lite",
        thinking=Settings.from_env().gemini_thinking,
        cache_dir=tmp_path,
        min_interval_s=6.2,
        daily_budget=10,
        sleep=lambda _: None,
    )

    def llm_for(purpose, chunks):
        ids = tuple(c.chunk.chunk_id for c in chunks)
        return GatewayGeneratorBackend(gateway, CallContext("Q28", f"agent:{purpose}", ids, 512))

    agent = AgenticRAG(FakePipeline({"soru": [_hit("a", 3)]}), llm_for)
    assert agent.run("soru")["answer"] == "Cevap [rag.pdf, s.3]."
    assert [a["purpose"] for a in gateway.attempts] == ["agent:grade:1", "agent:answer"]
    assert {kw["model"] for kw in sent} == {"gemini-3.5-flash-lite"}
    agent.run("soru")
    assert len(sent) == 2  # ikinci koşu önbellekten


# --- LangChain örneği ---


class FakeChatModel(BaseChatModel):
    replies: list[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **_):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **_):
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def _tool_call(query: str) -> AIMessage:
    call = {"name": "search_documents", "args": {"query": query}, "id": "1"}
    return AIMessage(content="", tool_calls=[call])


def test_langchain_agent_uses_tool_and_verifies_citations():
    model = FakeChatModel(
        replies=[_tool_call("adam"), AIMessage(content="Adam [rag.pdf, s.7]. Uydurma [rag.pdf, s.99].")]
    )
    result = ask(build_langchain_agent(model, FakePipeline({"adam": [_hit("a", 7)]})), "Optimizer?")
    assert [c.page for c in result.citations] == [7]
    assert result.unverified_citations == ["[rag.pdf, s.99]"]


def test_langchain_answer_without_evidence_is_refused():
    no_search = FakeChatModel(replies=[AIMessage(content="Bence 42.")])
    assert ask(build_langchain_agent(no_search, FakePipeline({})), "?").answer == REFUSAL_MESSAGE
    off_topic = FakeChatModel(replies=[_tool_call("ekmek"), AIMessage(content="Fırında pişer.")])
    pipeline = FakePipeline({"ekmek": [_hit("a", 1, 0.04)]})
    assert ask(build_langchain_agent(off_topic, pipeline), "?").answer == REFUSAL_MESSAGE
