from typing import List, TypedDict
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_mistralai import ChatMistralAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

## Loading Documents
documents_path = Path("./documents")
allowed_suffixes = {".pdf"}

docs: List[Document] = []
for document_file in sorted(documents_path.iterdir()):
    if document_file.suffix.lower() in allowed_suffixes and document_file.is_file():
        docs.extend(PyPDFLoader(str(document_file)).load())

## Chunking
chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150).split_documents(docs)

for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

## Embbeding Index (fresh collection each run)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector_store = FAISS.from_documents(chunks, embedding=embeddings)

## retreiver and it type
retreiver = vector_store.as_retriever(search_type='similarity', search_kwargs={'k' : 4})

## llm 
model = ChatMistralAI(model_name="mistral-small-2506", temperature=0)

## Defining the state
class State(TypedDict):
    question: str
    docs: List[Document]
    answer: str

def retreive(state):
    q = state["question"]
    return {"docs": retreiver.invoke(q)}

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Answer only from the context. If not in context, say you don't know."),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

def generate(state):
    context = "\n\n".join(d.page_content for d in state["docs"])
    out = (prompt | model).invoke({"question": state["question"], "context": context})
    return {"answer": out.content}

g = StateGraph(State)
g.add_node("retrieve",retreive)
g.add_node("generate",generate)
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "generate")
g.add_edge("generate", END)
app = g.compile()

res = app.invoke({"question": "How is python list is different from numpy array", "docs": [], "answer": ""})
print(res["answer"])
