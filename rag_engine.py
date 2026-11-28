"""
RAG Engine for AI Agents Knowledge Assistant.

Uses:
- Embeddings: OpenAI `text-embedding-3-small`
- Vector Store: FAISS (`faiss-cpu`)
- Chat LLM: DeepSeek `deepseek-chat`
"""

from __future__ import annotations

import gzip
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv(override=True)

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "deepseek-chat"

AI_AGENTS_SYSTEM_PROMPT = """You are an AI Expert specializing in AI Agents (architectures, tool use, memory, planning, multi-agent systems, evaluation, and safety).

Answer the user's question STRICTLY and ONLY using the retrieved document excerpts provided below.
Rules:
1. Every factual claim must be directly supported by the excerpts.
2. Cite the source file and page number inline in your answer using the format [Source: <filename>, Page <page>].
3. If the excerpts do not contain enough information to answer the question, do NOT guess or use outside knowledge. Instead, reply clearly:
   "I cannot find that information in the indexed AI Agents books. Please try rephrasing your question or increasing Top-K in the sidebar."
4. Keep answers clear, well-structured, and concise."""

AI_AGENTS_USER_PROMPT = """DOCUMENT EXCERPTS:
{context}

QUESTION:
{question}

Grounded Answer:"""


@dataclass
class IndexedKnowledgeBase:
    """Holds the FAISS vector store along with raw pages and chunks for inspection."""

    vectorstore: FAISS
    pages: list[Document]
    chunks: list[Document]
    file_stats: list[dict[str, Any]]


def _is_placeholder(value: str) -> bool:
    cleaned = value.strip()
    return cleaned == "" or cleaned.startswith("your_")


def resolve_api_keys(
    secrets: Any | None = None,
    override_openai: str = "",
    override_deepseek: str = "",
) -> tuple[str, str]:
    """Resolve OpenAI and DeepSeek API keys from overrides, Streamlit secrets, or env vars."""
    openai_key = override_openai.strip()
    deepseek_key = override_deepseek.strip()

    if not openai_key and secrets is not None:
        try:
            openai_key = str(secrets.get("OPENAI_API_KEY", "")).strip()
        except Exception:
            openai_key = ""

    if not deepseek_key and secrets is not None:
        try:
            deepseek_key = str(secrets.get("DEEPSEEK_API_KEY", "")).strip()
        except Exception:
            deepseek_key = ""

    if not openai_key:
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not deepseek_key:
        deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()

    if _is_placeholder(openai_key):
        openai_key = ""
    if _is_placeholder(deepseek_key):
        deepseek_key = ""

    return openai_key, deepseek_key


def extract_pdf_documents(uploaded_files: list[tuple[str, bytes]]) -> tuple[list[Document], list[dict[str, Any]]]:
    """Extract per-page Documents from uploaded (filename, bytes) tuples."""
    all_pages: list[Document] = []
    file_stats: list[dict[str, Any]] = []

    for filename, file_bytes in uploaded_files:
        reader = PdfReader(io.BytesIO(file_bytes))
        non_empty_pages = 0
        total_chars = 0

        for page_idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                non_empty_pages += 1
                total_chars += len(text)
                all_pages.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_idx + 1,
                            "total_pages": len(reader.pages),
                        },
                    )
                )

        file_stats.append(
            {
                "filename": filename,
                "total_pages": len(reader.pages),
                "extracted_pages": non_empty_pages,
                "characters": total_chars,
            }
        )

    return all_pages, file_stats


def build_faiss_index(
    uploaded_files: list[tuple[str, bytes]],
    openai_api_key: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> IndexedKnowledgeBase:
    """Parse PDFs, split into chunks, and build a FAISS vector store."""
    pages, file_stats = extract_pdf_documents(uploaded_files)
    if not pages:
        raise ValueError("No extractable text was found in the uploaded PDF(s).")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    for idx, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk_id"] = idx

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=openai_api_key,
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)

    return IndexedKnowledgeBase(
        vectorstore=vectorstore,
        pages=pages,
        chunks=chunks,
        file_stats=file_stats,
    )


def save_knowledge_base(kb: IndexedKnowledgeBase, index_dir: str | Path = "faiss_index") -> Path:
    """Persist the FAISS vector store, raw pages, and file stats to disk."""
    target = Path(index_dir)
    target.mkdir(parents=True, exist_ok=True)
    kb.vectorstore.save_local(str(target))

    payload = {
        "file_stats": kb.file_stats,
        "pages": [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in kb.pages
        ],
    }
    with gzip.open(target / "pages.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)

    return target


def load_knowledge_base(
    openai_api_key: str,
    index_dir: str | Path = "faiss_index",
) -> IndexedKnowledgeBase:
    """Load a pre-built FAISS knowledge base and its raw pages from disk."""
    target = Path(index_dir)
    if not (target / "index.faiss").exists() or not (target / "index.pkl").exists():
        raise FileNotFoundError(
            f"Pre-built FAISS index not found in '{target}'. Run build_index.py first."
        )

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=openai_api_key,
    )
    vectorstore = FAISS.load_local(
        str(target),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    pages: list[Document] = []
    file_stats: list[dict[str, Any]] = []
    pages_file = target / "pages.json.gz"
    if pages_file.exists():
        with gzip.open(pages_file, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        file_stats = payload.get("file_stats", [])
        pages = [
            Document(page_content=p["page_content"], metadata=p["metadata"])
            for p in payload.get("pages", [])
        ]

    raw_docs = list(getattr(vectorstore.docstore, "_dict", {}).values())
    chunks = sorted(
        raw_docs,
        key=lambda d: int(d.metadata.get("chunk_id", 0)),
    )

    return IndexedKnowledgeBase(
        vectorstore=vectorstore,
        pages=pages,
        chunks=chunks,
        file_stats=file_stats,
    )


def format_retrieved_context(docs_with_scores: list[tuple[Document, float]]) -> str:
    """Format retrieved chunks with source filename, page number, and chunk ID."""
    blocks: list[str] = []
    for doc, score in docs_with_scores:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "?")
        chunk_id = doc.metadata.get("chunk_id", "?")
        blocks.append(
            f"[Source: {source} | Page {page} | Chunk #{chunk_id} | L2 Distance: {score:.4f}]\n"
            f"{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_question(
    question: str,
    kb: IndexedKnowledgeBase,
    deepseek_api_key: str,
    top_k: int = 4,
    temperature: float = 0.0,
    max_tokens: int = 900,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve top-k chunks from FAISS and generate a grounded answer with deepseek-chat."""
    docs_with_scores = kb.vectorstore.similarity_search_with_score(question, k=top_k)
    context_text = format_retrieved_context(docs_with_scores)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", AI_AGENTS_SYSTEM_PROMPT),
            ("human", AI_AGENTS_USER_PROMPT),
        ]
    )
    llm = ChatDeepSeek(
        model=CHAT_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=deepseek_api_key,
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question}).strip()

    sources = [
        {
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "?"),
            "chunk_id": doc.metadata.get("chunk_id", "?"),
            "score": float(score),
            "content": doc.page_content,
        }
        for doc, score in docs_with_scores
    ]
    return answer, sources
