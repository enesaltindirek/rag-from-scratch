"""Minimal LangChain örneği: retriever'ı `@tool` ile sarmalayan bir agent.

`graph.py` akışından farkı: burada ne zaman ve kaç kez aranacağına model karar verir.
Agentic RAG için asıl yol `graph.py`'dir; bu dosya karşılaştırma ve öğrenme amaçlıdır.

    agent = build_langchain_agent(chat_model, pipeline)   # chat_model: tool destekli BaseChatModel
    print(ask(agent, "What optimizer was used to train the Transformer?").answer)

Model dışarıdan verilir. Doğrudan `ChatGoogleGenerativeAI` verilirse çağrılar
`eval/gemini_gateway.py` hız sınırından ve kaydından GEÇMEZ.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool

from src.agents.graph import Searcher, merge_chunks
from src.core.generator import (
    REFUSAL_MESSAGE,
    Citation,
    evaluate_retrieval_gate,
    verify_and_extract_citations,
)
from src.core.retriever import RetrievedChunk

_SYSTEM_PROMPT = f"""Teknik doküman asistanısın. Cevaplamadan önce search_documents aracını kullan.
Yalnızca aracın döndürdüğü parçalara dayan, sorunun dilinde yaz ve her bilginin sonuna [dosya_adı, s.X] biçiminde atıf ekle.
Bilgi parçalarda yoksa yalnızca şunu yaz: {REFUSAL_MESSAGE}"""


@dataclass(slots=True)
class AgentAnswer:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    unverified_citations: list[str] = field(default_factory=list)


def build_search_tool(pipeline: Searcher) -> BaseTool:
    @tool(response_format="content_and_artifact")
    def search_documents(query: str) -> tuple[str, list[RetrievedChunk]]:
        """Search the indexed technical documents and return passages with file name and page."""
        hits = pipeline.search(query, reranker_provider="onnx", use_rewrite=False)
        if not evaluate_retrieval_gate(hits)[0]:
            return REFUSAL_MESSAGE, []
        text = "\n\n".join(f"[{h.chunk.source}, s.{h.chunk.page}]\n{h.chunk.text}" for h in hits)
        return text, hits

    return search_documents


def build_langchain_agent(model: BaseChatModel, pipeline: Searcher, *, max_model_calls: int = 4) -> Any:
    return create_agent(
        model,
        tools=[build_search_tool(pipeline)],
        system_prompt=_SYSTEM_PROMPT,
        middleware=[ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="error")],
    )


def ask(agent: Any, question: str) -> AgentAnswer:
    messages = agent.invoke({"messages": [{"role": "user", "content": question}]})["messages"]
    chunks: list[RetrievedChunk] = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.artifact:
            chunks = merge_chunks(chunks, message.artifact)
    if not chunks:  # model hiç aramadıysa veya hiçbir şey bulunmadıysa cevabı dayanaksızdır
        return AgentAnswer(REFUSAL_MESSAGE)
    return AgentAnswer(*verify_and_extract_citations(messages[-1].text, chunks))
