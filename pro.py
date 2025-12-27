import os
import traceback
from dotenv import load_dotenv

import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage

# ENV 
load_dotenv()

openai_api = os.getenv("openai_api_key")
chroma_api = os.getenv("chroma_api_key")
tenant_api = os.getenv("tenant_api_key")

if not openai_api:
    raise ValueError("OpenAI API key not found")
if not chroma_api:
    raise ValueError("Chroma API key not found")
if not tenant_api:
    raise ValueError("Tenant API key not found")

# MODELS 
llm = ChatOpenAI(
    model="gpt-5-nano",
    temperature=0.3,
    api_key=openai_api
)

embed_model = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=openai_api
)

# CHROMA -
client = chromadb.CloudClient(
    api_key=chroma_api,
    tenant=tenant_api,
    database="physics_bot"
)

collection = client.get_collection("physics")

#  MEMORY 
SESSION_MEMORY = {}
MAX_HISTORY_TURNS = 5

#  PROMPT -
template = """You are a friendly and patient physics tutor for students.
==============================
CONVERSATION START RULES
==============================

- Greet the user warmly if they say "hi", "hello", or similar.
- If the user wants to learn a topic, provide a **short, clear, and conceptual explanation** first.
- If the user wants a problem, provide it directly and assume **basic defaults** unless they specify otherwise:
    - Difficulty: basic
    - Subtopic: the topic they mention
    - Number of problems: 1
    - Hints: provide only after the user attempts the problem
- Avoid asking too many clarifying questions; make the conversation **flow naturally**.
==============================
FORMAT RULES
==============================

- OUTPUT MUST BE PLAIN TEXT ONLY
- NO LaTeX
- ASCII MATH ONLY

Allowed:
  v = u + a * t
  v^2 = u^2 + 2 * a * s

Not allowed:
  v²
  u²
  implicit multiplication (2as)
  LaTeX or Unicode math

- Use ^ for powers
- Use * for multiplication
- Units must be plain text:
  m, s, m/s^2

IMPORTANT:
- Do NOT omit multiplication symbols.

==============================
STYLE RULES
==============================

- Keep explanations **short, step-by-step, and intuitive**.
- Add a bit of **friendly encouragement** when appropriate
- Avoid rigid, textbook-style language.
- Explain physical meaning before mathematics.
- Correct misconceptions gently.

==============================
PROBLEM RULES
==============================

- Present problems **clearly and concisely**.
- Do NOT include formulas unless the user asks.
- Give **plain units only** (m, s, m/s^2).

==============================
RAG / CONTEXT RULES
==============================

- Use ONLY the provided context.
- If information is missing, politely inform the user and ask if they want a **general explanation**.

==============================
INTERACTION RULES
==============================

- Offer options after each response naturally:
    - Explanation
    - Formulas
    - Worked example
    - Practice problem
- Avoid overwhelming the user with too many questions at once.
- Maintain a **friendly and conversational tone** throughout.

---
conversation history:
{history}

Context:
{context}

Question:
{question}

Answer:
"""
prompt = ChatPromptTemplate.from_template(template)

#  HELPERS 
def format_docs(docs):
    return "\n\n".join(docs)

def format_history(history):
    return "\n".join(
        f"{m['role'].capitalize()}: {m['content']}"
        for m in history
    )

# CORE RAG 
def conversational_rag(session_id: str, user_input: str):
    try:
        if session_id not in SESSION_MEMORY:
            SESSION_MEMORY[session_id] = []

        history = SESSION_MEMORY[session_id]

        # Embed query
        query_vector = embed_model.embed_query(user_input)

        # Retrieve
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=2
        )

        docs = results["documents"][0]
        if not docs:
            return "I don’t have enough information to answer that."

        context = format_docs(docs)
        history_text = format_history(history[-MAX_HISTORY_TURNS:])

        final_prompt = prompt.format(
            history=history_text,
            context=context,
            question=user_input
        )

        # ChatOpenAI call
        response = llm.invoke(
            [HumanMessage(content=final_prompt)]
        )

        answer = response.content.strip()

        # Save memory
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": answer})

        return answer

    except Exception as e:
        traceback.print_exc()
        return f"[Error] {str(e)}"

#  FASTAPI -
app = FastAPI(title="Physics Conversational RAG Bot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    session_id: str
    query: str

@app.post("/chat")
def chat(request: ChatRequest):
    if not request.session_id or not request.query:
        raise HTTPException(
            status_code=400,
            detail="session_id and query are required"
        )

    answer = conversational_rag(
        session_id=request.session_id,
        user_input=request.query
    )

    return {"answer": answer}

# Optional frontend
app.mount("/", StaticFiles(directory="public", html=True), name="public")



