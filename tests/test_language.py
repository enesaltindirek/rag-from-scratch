"""Soru dilinin belirlenmesi ve cevap diline yansıması."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.core.chunker import Chunk
from src.core.generator import (
    REFUSAL_MESSAGE,
    REFUSAL_MESSAGE_EN,
    BaseLLMBackend,
    GenerationStats,
    RAGGenerator,
    RawLLMResponse,
    build_augmented_prompt,
)
from src.core.language import detect_language
from src.core.retriever import RetrievedChunk

EVAL = Path(__file__).resolve().parents[1] / "eval"


class _LLM(BaseLLMBackend):
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, system_prompt, user_prompt, **_):
        stats = GenerationStats("fake", "fake", "off", "off", 0.0)
        return RawLLMResponse(text=self.reply, stats=stats)


def _hit(score: float = 0.9) -> RetrievedChunk:
    chunk = Chunk(chunk_id="c", text="metin", source="a.pdf", page=1, doc_hash="h", chunk_index=0)
    return RetrievedChunk(chunk, rank=1, score=score, mode="hybrid", rerank_score=score)


@pytest.mark.parametrize("name", ["golden_dataset.json", "multipart_dataset.json"])
def test_every_evaluation_question_is_detected(name):
    questions = json.loads((EVAL / name).read_text(encoding="utf-8"))["questions"]
    wrong = [q["id"] for q in questions if detect_language(q["question"]) != q["language"]]
    assert wrong == []


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("BLEU skoru nedir?", "tr"),
        ("Transformer (big) modelinin EN-DE BLEU skoru kaç?", "tr"),
        ("İstanbul nüfusu", "tr"),
        ("Is RAG-Token better than BART?", "en"),
        ("Transformer EN-DE", None),
        ("What is the EN-DE score?", "en"),
        ("WHAT IS THE SCORE?", "en"),
        ("", None),
    ],
)
def test_short_and_mixed_questions(text, language):
    assert detect_language(text) == language


def test_prompt_states_the_answer_language():
    english = build_augmented_prompt("What is the BLEU score?", [_hit()])
    assert "Answer entirely in English" in english and REFUSAL_MESSAGE_EN in english
    assert REFUSAL_MESSAGE not in english
    turkish = build_augmented_prompt("BLEU skoru nedir?", [_hit()])
    assert "Cevabın tamamını Türkçe yaz" in turkish and REFUSAL_MESSAGE in turkish
    assert "sorunun dilinde" in build_augmented_prompt("Transformer EN-DE", [_hit()])


@pytest.mark.parametrize("reply", [REFUSAL_MESSAGE, REFUSAL_MESSAGE_EN])
def test_refusal_is_recognised_in_both_languages_and_shown_in_the_question_language(reply):
    generator = RAGGenerator(_LLM(reply))
    english = generator.generate_answer("What is the budget?", [_hit()])
    turkish = generator.generate_answer("Bütçe nedir?", [_hit()])
    assert (english.refused, english.answer) == (True, REFUSAL_MESSAGE_EN)
    assert (turkish.refused, turkish.answer) == (True, REFUSAL_MESSAGE)
    assert generator.generate_answer("What is the budget?", [_hit(0.01)]).answer == REFUSAL_MESSAGE_EN


def test_english_partial_answer_is_not_a_refusal():
    reply = "BART gets 15.1 [a.pdf, s.1].\nNot found in the documents: hourly pay."
    result = RAGGenerator(_LLM(reply)).generate_answer("What is the score and the pay?", [_hit()])
    assert (result.refused, result.answer) == (False, reply)
