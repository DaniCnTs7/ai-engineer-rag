## Demo en vivo
https://ai-engineer-rag.onrender.com

Dos chats RAG con historial y fuentes citadas: uno sobre la documentación oficial de FastAPI y otro sobre mi CV, para preguntar si encajo con una oferta o pegarla directamente. Responden en español e inglés y rechazan con honestidad lo que no está en el corpus.

Stack: FastAPI, ChromaDB, FastEmbed (BAAI/bge-small-en-v1.5) y Groq (openai/gpt-oss-20b, temperature=0), desplegado en Render.

## Evaluación
11/11 en mi set de 11 preguntas, incluyendo rechazo correcto de preguntas fuera del corpus.