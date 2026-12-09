import os
from pathlib import Path
from uuid import uuid4

import chromadb
import ollama


EMBEDDING_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 180
EMBED_BATCH_SIZE = 32
RESULT_COUNT = 4
CHROMA_PATH = Path(__file__).resolve().parent / "instance" / "chroma"

_collection = None


def _get_collection():
    global _collection

    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _collection = client.get_or_create_collection(
            name="assistant_knowledge",
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    return _collection


def chunk_text(text):
    normalized_text = " ".join(text.split())
    chunks = []
    start = 0

    while start < len(normalized_text):
        end = min(start + CHUNK_SIZE, len(normalized_text))
        if end < len(normalized_text):
            boundary = normalized_text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = normalized_text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end == len(normalized_text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


def _embed_texts(texts):
    embeddings = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        response = ollama.embed(model=EMBEDDING_MODEL, input=batch)
        embeddings.extend([list(embedding) for embedding in response.embeddings])

    if len(embeddings) != len(texts):
        raise RuntimeError("Ollama returned an unexpected number of embeddings.")

    return embeddings


def index_document(source, text):
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("The document does not contain any readable text.")

    collection = _get_collection()
    existing_ids = collection.get(
        where={"source": source},
        include=["metadatas"],
    )["ids"]
    revision = uuid4().hex
    embeddings = _embed_texts(chunks)

    collection.add(
        ids=[f"{revision}-{index}" for index in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {"source": source, "revision": revision, "chunk": index}
            for index in range(len(chunks))
        ],
    )

    if existing_ids:
        collection.delete(ids=existing_ids)

    return len(chunks)


def retrieve_context(query):
    collection = _get_collection()
    document_count = collection.count()
    if not document_count:
        return []

    query_embedding = _embed_texts([query])[0]
    matches = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(RESULT_COUNT, document_count),
        include=["documents", "metadatas"],
    )

    documents = matches["documents"][0]
    metadatas = matches["metadatas"][0]
    return [
        {"source": metadata["source"], "text": document}
        for document, metadata in zip(documents, metadatas)
        if document and metadata and metadata.get("source")
    ]


def list_sources():
    metadatas = _get_collection().get(include=["metadatas"])["metadatas"]
    return sorted({metadata["source"] for metadata in metadatas if metadata.get("source")})
