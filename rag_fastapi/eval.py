import json
import time
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

with open("../eval.json", encoding="utf-8") as f:
    cases = json.load(f)

passed = 0

def call_rag(question):
    for attempt in range(3):
        response = client.post("/api/rag", json={"question": question})
        if response.status_code != 429:
            return response.json()
        print(f"RATE_LIMITED: {case["question"]}")
        time.sleep(10)
        continue
        print (f"Error 429 in attempt {attempt+1}, waiting 10 seconds...")
    return response

for case in cases:
    data = call_rag(case["question"])

    answer = data["answer"].lower()
    sources = data["sources"]

    if case["should_answer"]:
        source_ok = any(s.endswith(case["expected_source"]) for s in sources)
        keyword_ok = any(k.lower() for k in case["keywords"])
        ok = (source_ok and keyword_ok)
    else:
        ok = "no lo sé" in answer or "no está en la documentación" in answer
    time.sleep(3)
    passed += ok
    print(f"\n{passed}/{len(cases)} passed. Question: {case['question']}.\nAnswer: {answer}\nSource: {sources}.\nExpected source: {case['expected_source']}.\nKeywords: {case['keywords']}\n")