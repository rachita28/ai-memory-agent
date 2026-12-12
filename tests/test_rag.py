
from unittest.mock import MagicMock

import pytest

from rag_system import RAGSystem


@pytest.fixture
def rag():
    """Create RAGSystem with mocked memory dependencies."""
    memory = MagicMock()
    memory.embeddings = MagicMock()
    memory.chroma_client = MagicMock()

    return RAGSystem(memory)


def test_extract_text_from_txt(rag):
    content = b"Retrieval Augmented Generation"
    result = rag.extract_text("sample.txt", content)

    assert result == "Retrieval Augmented Generation"


def test_extract_text_unsupported_file(rag):
    with pytest.raises(ValueError, match="Unsupported file type"):
        rag.extract_text("sample.csv", b"some data")


def test_split_text_into_chunks(rag):
    text = "A" * 2000

    chunks = rag.split_text(text)

    assert len(chunks) > 1
    assert chunks[0] == "A" * 800
    assert chunks[1].startswith("A")


def test_add_empty_document(rag):
    with pytest.raises(ValueError, match="No readable text"):
        rag.add_document("empty.txt", b"   ", user_id="test_user")


def test_retrieve_context_empty_collection(rag):
    rag.collection.count.return_value = 0

    result = rag.retrieve_context("What is RAG?")

    assert result == []
