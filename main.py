import json, os

import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq, RateLimitError
from fastapi.responses import FileResponse
from ingest import main as run_ingest
from sentence_transformers import SentenceTransformer

load_dotenv()
app = FastAPI()

@app.get("/")
def home():
    return FileResponse("frontend/index.html")

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

embed_model = SentenceTransformer("intfloat/multilingual-e5-small")
chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection("fastapi_docs")

# if collection.count() == 0:
#     run_ingest()
#     collection = chroma_client.get_collection("fastapi_docs")

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str

class RAGRequest(BaseModel):
    question: str

class RAGResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/api/health")
async def health_check():
    return {"ok": "True"}

@app.post("/api/ask", response_model=AskResponse)
def ask(data: AskRequest):
    try:
        question = data.question
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": "Answer only with JSON: {\"answer\": \"...\"}"},
                {"role": "user", "content": question}
            ],
            response_format={"type": "json_object"}
        )

        return AskResponse(**json.loads(response.choices[0].message.content))
    except RateLimitError:
        raise HTTPException(status_code=429, detail="Rate limit exceeded, try again later.")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error calling groq API: {e}")

@app.post("/api/rag", response_model=RAGResponse)
def rag(data: RAGRequest):
    translate = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": "Translate the following question to English. Return only the translation, no explanation."},
            {"role": "user", "content": data.question}
        ],
    )
    question_translated = translate.choices[0].message.content.strip()

    query_embedding = embed_model.encode([f"query: {question_translated}"]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=4,
        include=["documents", "metadatas"]
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    context = "\n\n".join(
        f"[Fuente: {m['source']}]\n{d}" for m, d in zip(metas, docs)
    )

    sources = sorted({str(m["source"]) for m in metas})

    system_content = """
        Responde solo con la información del contexto.
        Responde solo sobre FastAPI.
        Si te dicen hola, di exactamente: ¡Hola! ¿Qué necesitas saber sobre FastAPI?
        Si no te especifican, asume que te están preguntando por FastAPI.
        Si la pregunta es sobre otro framework o tecnología, como Express, Django o Angular, di exactamente: No lo sé, no está en la documentación.
        Si la respuesta no está en el contexto, di exactamente: No lo sé, no está en la documentación.
        Responde en el idioma de la pregunta y solo con JSON: '{"answer": "..."}'
    """

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": system_content},
                {"role": "user", "content": f"Contexto: \n{context}\n\nPregunta: {data.question}"}
            ],
            response_format={"type": "json_object"}
        )

        answer = json.loads(response.choices[0].message.content).get("answer")
        return RAGResponse(answer=answer, sources=sources)
    except RateLimitError:
        raise HTTPException(status_code=429, detail="Rate limit exceeded, try again later.")
    except Exception as e:
        raise HTTPException(status_code=502, detail="Error calling groq API: {e}")