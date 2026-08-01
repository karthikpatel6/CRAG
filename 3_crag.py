from dotenv import load_dotenv
from typing import TypedDict,List
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_community.vectorstores import FAISS
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re

from langgraph.graph import StateGraph,START,END
from pathlib import Path
load_dotenv()

documents_path = Path("./documents")
allowed_suffixes = {".pdf"}

docs: List[Document] = []
for document_file in sorted(documents_path.iterdir()):
    if document_file.suffix.lower() in allowed_suffixes and document_file.is_file():
        docs.extend(PyPDFLoader(str(document_file)).load())

chunks = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=150
).split_documents(docs)
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.from_documents(chunks,embedding=embeddings)

retreiver = vector_store.as_retriever(search_type='similarity', search_kwargs={'k' : 4})

model = ChatMistralAI(model_name="mistral-small-2506",temperature=0)

class State(TypedDict):
    question: str
    docs: List[Document]

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    answer: str

def retreive(state: State) -> dict[str, List[Document]]:
    q = state["question"]
    return {"docs": retreiver.invoke(q)}


def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ",text).strip()
    sentences = re.split(r"(?<=[,!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

class KeepOrDrop(BaseModel):
    keep: bool

filter_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict relevance filter.\n"
            "Return keep=true only if the sentence directly helps answer the question.\n"
            "Use ONLY the sentence. Output JSON only.",
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}"),
    ]
)

filter_chain = filter_prompt | model.with_structured_output(KeepOrDrop)

def refine(state: State) -> State:
    q = state["question"]

    context = "\n\n".join(d.page_content for d in state["docs"]).strip()

    strips = decompose_to_sentences(context)

    kept: List[str] = []

    for s in strips:
        if filter_chain.invoke({"question": q, "sentence": s}).keep:
            kept.append(s)

    refined_context = "\n".join(kept).strip()

    return {
        "strips": strips,
        "kept_strips": kept,
        "refined_context": refined_context,
    }

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful Data Science tutor. Answer ONLY using the provided refined bullets.\n"
            "If the bullets are empty or insufficient, say: 'I don't know based on the provided books.'",
        )
    ]
)

def generate(state: State) -> State:
    out = (answer_prompt | model).invoke({"question": state["question"], "refined_context": state['refined_context']})
    return {"answer": out.content}

g = StateGraph(State)
g.add_node("retrieve", retreive)
g.add_node("refine", refine)
g.add_node("generate", generate)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "refine")
g.add_edge("refine","generate")
g.add_edge("generate", END)

app = g.compile()

res = app.invoke({
    "question": "Explain broadcasting?",
    "docs": [],
    "strips": [],
    "kept_strips": [],
    "refined_context": "",
    "answer": ""
})
print(res["answer"])