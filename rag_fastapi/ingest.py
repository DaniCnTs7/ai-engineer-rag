from pathlib import Path

import chromadb
from fastembed import TextEmbedding

DATA_DIR = Path("../data/docs")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
MODEL = "BAAI/bge-small-en-v1.5"

def chunk_text(text: str):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks

def main():
    model = TextEmbedding(MODEL)
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection("fastapi_docs")
    files = sorted(DATA_DIR.rglob("*.md"))

    for file in files:
        text = file.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        embeddings = [e.tolist() for e in model.embed([f"passage: {c}" for c in chunks])]
        rel = str(file.relative_to(DATA_DIR))
        metadata=[{"source": rel} for _ in chunks]

        collection.add(
            ids=[f"{rel}-{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadata,
        )

        print(f"{file.name}: {len(chunks)} documents")

if __name__ == "__main__":
    main()