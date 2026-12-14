import pytest
from src.rag_engine import ABSTENTION_TEXT, CourseRAGSystem


def test_in_scope_policy_answer():
    rag = CourseRAGSystem(pdf_folder=None, use_neural=False)
    res = rag.answer("How many late days are allowed for homework?", mode="hybrid_rerank", offline=True)
    assert "5 late days" in res["answer"]
    assert len(res["retrieved"]) == 3


def test_out_of_scope_abstention():
    rag = CourseRAGSystem(pdf_folder=None, use_neural=False)
    res = rag.answer("What is the exact room number for the in-person Final Exam?", mode="hybrid_rerank", offline=True)
    assert res["answer"] == ABSTENTION_TEXT


def test_invalid_inputs():
    rag = CourseRAGSystem(pdf_folder=None, use_neural=False)
    with pytest.raises(ValueError):
        rag.answer("   ", mode="hybrid_rerank", offline=True)
    with pytest.raises(ValueError):
        rag.answer("Valid question", mode="unknown_mode", offline=True)
