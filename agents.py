import chromadb
from chromadb.api.models.Collection import Collection
from dotenv import load_dotenv
from fastembed import TextEmbedding


load_dotenv()
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent



embed_model = TextEmbedding("BAAI/bge-small-en-v1.5")

fastapi_collection = chromadb.PersistentClient(
    path="rag_fastapi/chroma_db"
).get_or_create_collection("fastapi_docs")

cv_collection = chromadb.PersistentClient(
    path="rag_cv/chroma_db"
).get_or_create_collection("cv_docs")

def search(collection: Collection, query: str) -> str:
    embedding = [e.tolist() for e in embed_model.embed([f"query: {query}"])]
    results = collection.query(
        query_embeddings=embedding,
        n_results=4
    )

    docs = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    return "\n\n".join(
        f"[Source: {source}]\n{doc}" for doc, source in zip(docs, sources)
    )

@tool
def search_fastapi_docs(query: str) -> str:
    """Search the official FastAPI documentation. Use for questions about FastAPI."""
    return search(fastapi_collection, query)

@tool
def search_cv_docs(query: str) -> str:
    """Search Daniel Cantos's CV. Use for questions about Daniel, his experience or his fit for a job."""
    return search(cv_collection, query)

model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

agent = create_agent(
    model,
    tools=[search_fastapi_docs, search_cv_docs],
    system_prompt=(
        "You are an assistant. "
        "Use search_fastapi_docs for FastAPI questions and search_cv for questions about Daniel. "
        "Search in English even if the question is in Spanish. "
        "Answer only from the retrieved context, cite the sources, "
        "and if the context does not contain the answer, say you do not know. "
        "Answer in the language of the question."
    )
)

if __name__ == "__main__":
    for question in [
        "¿Cómo se define un endpoint POST en FastAPI?",
        "¿Tiene Daniel experiencia con Java Spring?",
        "¿Qué hora es en Albacete?",
    ]:
        result = agent.invoke({"messages": [("user", question)]})
        print("\n---", question)
        print(result["messages"][-1].content)