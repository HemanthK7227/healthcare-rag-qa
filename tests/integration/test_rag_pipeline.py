"""
Integration tests — require a running FAISS index with indexed documents.
Skip in CI unless INTEGRATION_TEST=1 is set.
"""
import os, pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("INTEGRATION_TEST") != "1",
    reason="Integration tests require indexed documents and API keys"
)

def test_rag_pipeline_returns_answer():
    from app.services.rag_pipeline import RAGPipeline
    rag = RAGPipeline()
    result = rag.query("What documents are available?", top_k=3)
    assert "answer" in result
    assert "sources" in result
    assert "confidence" in result
