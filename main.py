import json, os

import chromadb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq, RateLimitError
from fastapi.responses import FileResponse
from fastembed import TextEmbedding
from starlette.staticfiles import StaticFiles

load_dotenv()
app = FastAPI()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

embed_model = TextEmbedding("BAAI/bge-small-en-v1.5")
fastapi_chroma_client = chromadb.PersistentClient(path="rag_fastapi/chroma_db")
cv_chroma_client = chromadb.PersistentClient(path="rag_cv/chroma_db")
collection_fastapi = fastapi_chroma_client.get_or_create_collection("fastapi_docs")
collection_cv = cv_chroma_client.get_or_create_collection("cv_docs")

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

def translate(question: str):
    t = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": "Translate the following question to English. Return only the translation, no explanation."
            },
            {"role": "user", "content": question}
        ],
    )
    return t.choices[0].message.content.strip()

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

@app.post("/api/fastapi-rag", response_model=RAGResponse)
def fastapi_rag(data: RAGRequest):
    question_translated = translate(data.question)

    query_embedding = [e.tolist() for e in embed_model.embed([f"query: {question_translated}"])]
    results = collection_fastapi.query(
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

@app.post("/api/cv-rag", response_model=RAGResponse)
def cv_rag(data: RAGRequest):
    question_translated = translate(data.question)

    query_embedding = [e.tolist() for e in embed_model.embed([f"query: {question_translated}"])]
    results = collection_cv.query(
        query_embeddings=query_embedding,
        n_results=4,
        include=["documents", "metadatas"]
    )

    context = "\n\n".join(results["documents"][0])
    sources = sorted({str(m["source"]) for m in results["metadatas"][0]})

    system_prompt = """Responde solo a partir del CV que tienes en el contexto.
        Si la pregunta es una oferta de trabajo, compara la oferta con el CV y di qué encaja, qué no encaja y qué le falta, sin inventar experiencia.
        Si la respuesta no está en el CV, di exactamente: "No lo sé, el CV no muestra nada al respecto."
        No inventes años de experiencia, tecnologías ni puestos.
        Responde en el idioma de la pregunta.
        Devuelve solo JSON con "answer" y "sources"."""

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Contexto: \n{context}\n\nPregunta: {data.question}"
                }
            ],
            response_format={"type": "json_object"}
        )

        answer = json.loads(response.choices[0].message.content).get("answer")
        return RAGResponse(answer=answer, sources=sources)
    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded, try again later."
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail="Error calling groq API: {e}")

app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")