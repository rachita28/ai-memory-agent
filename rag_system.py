
import hashlib
from io import BytesIO

from docx import Document
from pypdf import PdfReader


class RAGSystem:

    def __init__(self, memory):
        # Reuse the existing memory system's embeddings and ChromaDB client
        self.embeddings = memory.embeddings
        self.client = memory.chroma_client

        # Separate collection for uploaded documents
        self.collection = self.client.get_or_create_collection(
            name="knowledge_documents",
            metadata={"hnsw:space": "cosine"}
        )

        self.chunk_size = 800
        self.chunk_overlap = 120

    # Extract text from uploaded files
    def extract_text(self, file_name, file_bytes):

        extension = file_name.lower().split(".")[-1]

        if extension == "pdf":
            pdf = PdfReader(BytesIO(file_bytes))

            return "\n".join(
                page.extract_text() or ""
                for page in pdf.pages
            )

        elif extension == "docx":
            document = Document(BytesIO(file_bytes))

            return "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

        elif extension == "txt":
            return file_bytes.decode("utf-8", errors="ignore")

        else:
            raise ValueError(
                "Unsupported file type. Upload PDF, DOCX or TXT."
            )

    # Split extracted text into overlapping chunks
    def split_text(self, text):

        text = " ".join(text.split())

        chunks = []
        start = 0

        while start < len(text):

            end = start + self.chunk_size
            chunks.append(text[start:end])

            if end >= len(text):
                break

            start = end - self.chunk_overlap

        return chunks

    # Store document chunks in ChromaDB
    def add_document(self, file_name, file_bytes, user_id="default"):

        text = self.extract_text(file_name, file_bytes)

        if not text.strip():
            raise ValueError("No readable text found in this document.")

        chunks = self.split_text(text)

        file_hash = hashlib.sha256(file_bytes).hexdigest()

        ids = [
            f"{user_id}_{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        metadatas = [
            {
                "user_id": user_id,
                "source": file_name,
                "file_hash": file_hash,
                "chunk_index": i
            }
            for i in range(len(chunks))
        ]

        vectors = self.embeddings.embed_documents(chunks)

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=vectors,
            metadatas=metadatas
        )

        return len(chunks)

    # Retrieve relevant document chunks for a question
    def retrieve_context(self, query, user_id="default", k=4):

        if self.collection.count() == 0:
            return []

        query_vector = self.embeddings.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, self.collection.count()),
            where={"user_id": user_id}
        )

        return results.get("documents", [[]])[0]
