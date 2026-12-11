from pathlib import Path
import chromadb
from fastembed import TextEmbedding

DATA_DIR = Path("../data/cv")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

model = TextEmbedding("BAAI/bge-small-en-v1.5")

def chunk_text(text):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

def main():
    chroma_client = chromadb.PersistentClient(path="chroma_db")
    collection = chroma_client.get_or_create_collection("cv_docs")
    files = sorted(DATA_DIR.rglob("*.md"))

    for file in files:
        text = file.read_text(encoding="utf-8")
        chunks = chunk_text(text)
        embeddings = [e.tolist() for e in model.embed([f"passage: {c}" for c in chunks])]
        rel = str(file.relative_to(DATA_DIR))
        collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{"source": rel} for _ in chunks],
            ids=[f"{rel}-{i}" for i in range(len(chunks))],
        )
        print(f"{rel}: {len(chunks)} trozos")

if __name__ == "__main__":
    main()