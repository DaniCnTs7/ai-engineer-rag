import json, os
from fastapi import FastAPI, HTTPException
from groq.types import model
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq, RateLimitError

load_dotenv()
app = FastAPI()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

class Request(BaseModel):
    question: str

class Response(BaseModel):
    answer: str


@app.get("/health")
async def health_check():
    return {"ok": "True"}

@app.post("/api/ask", response_model=Response)
def ask(data: Request):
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

        return Response(**json.loads(response.choices[0].message.content))
    except RateLimitError:
        raise HTTPException(status_code=429, detail="Rate limit exceeded, try again later.")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error calling groq API: {e}")
