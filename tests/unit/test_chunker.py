import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from app.utils.chunker import chunk_text

def test_chunker_returns_chunks():
    text = "This is a healthcare policy document. " * 50
    chunks = chunk_text(text, metadata={"document": "test.pdf", "page": 1})
    assert len(chunks) > 0
    assert all("text" in c and "metadata" in c for c in chunks)

def test_chunker_preserves_metadata():
    text = "Sample text. " * 30
    meta = {"document": "policy.pdf", "page": 3}
    chunks = chunk_text(text, metadata=meta)
    assert all(c["metadata"]["document"] == "policy.pdf" for c in chunks)

def test_chunker_no_empty_chunks():
    text = "   \n\n   \n   "
    chunks = chunk_text(text)
    assert len(chunks) == 0
