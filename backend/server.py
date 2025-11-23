import os
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# -------------------
# 1️⃣ SETUP
# -------------------
load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

app = FastAPI()

# Allow frontend JS access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "RAG API is running!"}

# -------------------
# 2️⃣ LLM + Embeddings
# -------------------
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    openai_api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
)

embeddings = OpenAIEmbeddings(
    openai_api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    model="text-embedding-3-small"
)

# -------------------
# 3️⃣ Load PDFs from data folder (dynamic path)
# -------------------
BASE_DIR = os.path.dirname(__file__)  # backend folder
loader = DirectoryLoader(
    path=os.path.join(BASE_DIR, "data"),  # dynamically find 'data' folder
    glob="*.pdf",
    loader_cls=PyPDFLoader
)

raw_docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

docs = text_splitter.split_documents(raw_docs)

db = FAISS.from_documents(docs, embeddings)
retriever = db.as_retriever(search_kwargs={"k": 2})

# -------------------
# 4️⃣ RAG Chain
# -------------------
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant. Use ONLY the context below to answer the question.

Context:
{context}

Question:
{question}

Answer:
""")

rag_chain = (
    RunnableParallel(
        {"context": retriever, "question": RunnablePassthrough()}
    )
    | prompt
    | llm
)

# -------------------
# 5️⃣ API Endpoint
# -------------------
@app.post("/chat")
async def chat(request: ChatRequest):
    result = rag_chain.invoke(request.question)
    return {"answer": result.content}
