"""
Streamlit RAG Chatbot — Domain: AI Expert | Sub-domain: AI Agents

Embeddings : OpenAI text-embedding-3-small
Vector DB  : FAISS
LLM        : DeepSeek deepseek-chat
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import streamlit as st

from rag_engine import (
    CHAT_MODEL,
    EMBEDDING_MODEL,
    IndexedKnowledgeBase,
    answer_question,
    build_faiss_index,
    resolve_api_keys,
)

st.set_page_config(
    page_title="AI Agents RAG Chatbot",
    page_icon="🤖",
    layout="wide",
)

STARTER_QUESTIONS = [
    "What AI agent architectures or design patterns are discussed in the documents?",
    "How do tool calling, memory, or planning mechanisms work according to the text?",
    "What evaluation methods, limitations, or failure modes are mentioned?",
    "Summarize the key takeaways about AI Agents from these documents.",
]


def init_session_state() -> None:
    if "kb" not in st.session_state:
        st.session_state.kb = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def render_sidebar() -> tuple[str, str, int]:
    with st.sidebar:
        st.title("🤖 AI Agents RAG")
        st.caption("**Domain:** AI Expert · **Sub-domain:** AI Agents")
        st.markdown(
            f"- **Embeddings:** `{EMBEDDING_MODEL}`\n"
            f"- **LLM:** `{CHAT_MODEL}`\n"
            "- **Vector Store:** `FAISS`"
        )

        st.divider()
        st.subheader("1. Upload PDFs & Index FAISS")

        uploaded_files = st.file_uploader(
            "Upload AI Agents PDF(s)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to index into the FAISS vector database.",
        )

        with st.expander("⚙️ Chunking & Retrieval Settings", expanded=False):
            chunk_size = st.slider("Chunk size (chars)", 400, 1800, 900, 100)
            chunk_overlap = st.slider("Chunk overlap (chars)", 0, 400, 150, 50)
            top_k = st.slider("Top-K retrieved chunks", 1, 10, 4, 1)

        with st.expander("🔑 API Keys", expanded=False):
            override_openai = st.text_input(
                "OpenAI API Key (optional override)",
                type="password",
                placeholder="Uses .env or Streamlit Secrets if empty",
            )
            override_deepseek = st.text_input(
                "DeepSeek API Key (optional override)",
                type="password",
                placeholder="Uses .env or Streamlit Secrets if empty",
            )

        openai_key, deepseek_key = resolve_api_keys(
            secrets=st.secrets,
            override_openai=override_openai,
            override_deepseek=override_deepseek,
        )

        key_col1, key_col2 = st.columns(2)
        key_col1.markdown(f"OpenAI: {'🟢' if openai_key else '🔴'}")
        key_col2.markdown(f"DeepSeek: {'🟢' if deepseek_key else '🔴'}")

        index_clicked = st.button(
            "📥 Index PDFs into FAISS",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )

        if index_clicked:
            if not openai_key:
                st.error("Missing `OPENAI_API_KEY` for `text-embedding-3-small`.")
            else:
                file_payload = [(f.name, f.getvalue()) for f in uploaded_files]
                with st.spinner("Extracting PDF text, embedding chunks, and building FAISS index..."):
                    try:
                        kb = build_faiss_index(
                            uploaded_files=file_payload,
                            openai_api_key=openai_key,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                        )
                        st.session_state.kb = kb
                        st.session_state.messages = []
                        st.success(
                            f"Indexed {len(kb.file_stats)} PDF(s) → "
                            f"{len(kb.pages)} pages, {len(kb.chunks)} chunks."
                        )
                    except Exception as exc:
                        st.error(f"Failed to index PDFs: {exc}")

        kb: IndexedKnowledgeBase | None = st.session_state.kb
        if kb is not None:
            st.divider()
            st.subheader("📊 Indexed Knowledge Base")
            c1, c2, c3 = st.columns(3)
            c1.metric("PDFs", len(kb.file_stats))
            c2.metric("Pages", len(kb.pages))
            c3.metric("Chunks", len(kb.chunks))

            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

    return openai_key, deepseek_key, top_k


def render_sources_expander(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"🔍 Verify Grounding: {len(sources)} Retrieved Context Chunk(s)", expanded=False):
        for i, src in enumerate(sources, start=1):
            st.markdown(
                f"**{i}. `{src['source']}` — Page {src['page']} · Chunk #{src['chunk_id']}** "
                f"(L2 distance: `{src['score']:.4f}`)"
            )
            st.code(src["content"], language="text")


def handle_user_question(question: str, kb: IndexedKnowledgeBase, deepseek_key: str, top_k: int) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not deepseek_key:
            err_msg = "Missing `DEEPSEEK_API_KEY`. Add it in `.env`, Streamlit Secrets, or the sidebar."
            st.error(err_msg)
            st.session_state.messages.append({"role": "assistant", "content": err_msg, "sources": []})
            return

        with st.spinner("Retrieving context from FAISS and querying deepseek-chat..."):
            try:
                answer, sources = answer_question(
                    question=question,
                    kb=kb,
                    deepseek_api_key=deepseek_key,
                    top_k=top_k,
                )
            except Exception as exc:
                err_msg = f"Error generating answer: {exc}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg, "sources": []})
                return

        st.markdown(answer)
        render_sources_expander(sources)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


def render_chat_tab(kb: IndexedKnowledgeBase | None, deepseek_key: str, top_k: int) -> None:
    if kb is None:
        st.info(
            "👈 **Get started:** Upload one or more **AI Agents** PDFs in the sidebar and click "
            "**Index PDFs into FAISS**."
        )
        st.markdown(
            "Once indexed, you can ask questions grounded strictly in your uploaded documents "
            "and inspect both the **retrieved chunks** and the **full document pages** in the "
            "**Document Viewer** tab."
        )
        return

    st.caption("Suggested AI Agents questions (click to ask):")
    cols = st.columns(2)
    for idx, q in enumerate(STARTER_QUESTIONS):
        if cols[idx % 2].button(q, key=f"starter_{idx}", use_container_width=True):
            st.session_state.pending_question = q

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources_expander(msg["sources"])

    user_input = st.chat_input("Ask a question about your uploaded AI Agents PDF(s)...")
    question_to_run = user_input or st.session_state.pending_question
    if question_to_run:
        st.session_state.pending_question = None
        handle_user_question(question_to_run, kb, deepseek_key, top_k)


def render_document_viewer_tab(kb: IndexedKnowledgeBase | None) -> None:
    if kb is None:
        st.info("Upload and index at least one PDF in the sidebar to inspect its contents.")
        return

    st.subheader("📄 Document Viewer & Grounding Inspector")
    st.caption(
        "Browse the raw extracted pages or indexed FAISS chunks to verify that answers are grounded in the source text."
    )

    filenames = [item["filename"] for item in kb.file_stats]
    col_file, col_mode, col_search = st.columns([2, 1.5, 2])
    selected_file = col_file.selectbox("Select PDF", filenames)
    view_mode = col_mode.radio("View mode", ["Pages", "Indexed Chunks"], horizontal=True)
    search_query = col_search.text_input("Filter by keyword", placeholder="e.g. tool, memory, ReAct")

    if view_mode == "Pages":
        file_pages = [p for p in kb.pages if p.metadata.get("source") == selected_file]
        if search_query.strip():
            q_lower = search_query.strip().lower()
            file_pages = [p for p in file_pages if q_lower in p.page_content.lower()]

        st.write(f"Showing **{len(file_pages)}** page(s) from `{selected_file}`")
        if not file_pages:
            st.warning("No pages match your filter.")
            return

        page_numbers = [p.metadata["page"] for p in file_pages]
        if len(page_numbers) > 1:
            selected_page = st.select_slider("Jump to page", options=page_numbers, value=page_numbers[0])
            target_pages = [p for p in file_pages if p.metadata["page"] == selected_page]
        else:
            target_pages = file_pages

        for page_doc in target_pages:
            st.markdown(f"#### Page {page_doc.metadata['page']} of {page_doc.metadata.get('total_pages', '?')}")
            st.text_area(
                label=f"Page {page_doc.metadata['page']} content",
                value=page_doc.page_content,
                height=420,
                label_visibility="collapsed",
            )
    else:
        file_chunks = [c for c in kb.chunks if c.metadata.get("source") == selected_file]
        if search_query.strip():
            q_lower = search_query.strip().lower()
            file_chunks = [c for c in file_chunks if q_lower in c.page_content.lower()]

        st.write(f"Showing **{len(file_chunks)}** indexed chunk(s) from `{selected_file}`")
        for chunk in file_chunks[:50]:
            cid = chunk.metadata.get("chunk_id", "?")
            pg = chunk.metadata.get("page", "?")
            with st.expander(f"Chunk #{cid} — Page {pg} ({len(chunk.page_content)} chars)"):
                st.text(chunk.page_content)
        if len(file_chunks) > 50:
            st.info(f"Showing first 50 of {len(file_chunks)} matching chunks. Use keyword filter to narrow down.")


def main() -> None:
    init_session_state()
    _, deepseek_key, top_k = render_sidebar()

    st.title("AI Expert · AI Agents Knowledge Chatbot")
    st.caption(
        "Answers are strictly grounded in your uploaded PDFs using FAISS + OpenAI `text-embedding-3-small` + DeepSeek `deepseek-chat`."
    )

    tab_chat, tab_viewer = st.tabs(["💬 Grounded RAG Chat", "📄 Document Viewer"])
    with tab_chat:
        render_chat_tab(st.session_state.kb, deepseek_key, top_k)
    with tab_viewer:
        render_document_viewer_tab(st.session_state.kb)


if __name__ == "__main__":
    main()
