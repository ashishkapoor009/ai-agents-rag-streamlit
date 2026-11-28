"""
Streamlit RAG Chatbot — Domain: AI Expert | Sub-domain: AI Agents

Pre-indexed FAISS knowledge base built from the hardcoded AI Agents PDFs in `books/`.
Embeddings : OpenAI text-embedding-3-small
Vector DB  : FAISS (saved in `faiss_index/`)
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
    load_knowledge_base,
    resolve_api_keys,
)

INDEX_DIR = "faiss_index"

st.set_page_config(
    page_title="AI Agents RAG Chatbot",
    page_icon="🤖",
    layout="wide",
)

STARTER_QUESTIONS = [
    "What are the core principles of building AI agents?",
    "What agentic design patterns are covered across the documents?",
    "How do tool use, memory, and planning work in AI agents?",
    "How did the rise of LLMs enable modern AI agent architectures?",
]


@st.cache_resource(show_spinner="Loading pre-built FAISS knowledge base...")
def get_cached_knowledge_base(openai_api_key: str) -> IndexedKnowledgeBase:
    return load_knowledge_base(openai_api_key=openai_api_key, index_dir=INDEX_DIR)


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def render_sidebar() -> tuple[str, str, int, IndexedKnowledgeBase | None]:
    with st.sidebar:
        st.title("🤖 AI Agents RAG")
        st.caption("**Domain:** AI Expert · **Sub-domain:** AI Agents")
        st.markdown(
            f"- **Embeddings:** `{EMBEDDING_MODEL}`\n"
            f"- **LLM:** `{CHAT_MODEL}`\n"
            "- **Vector Store:** `FAISS` (Pre-indexed)"
        )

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

        top_k = st.slider("Top-K retrieved chunks", 1, 12, 6, 1)

        kb: IndexedKnowledgeBase | None = None
        if not openai_key:
            st.error("Missing `OPENAI_API_KEY` to initialize query embeddings.")
        else:
            try:
                kb = get_cached_knowledge_base(openai_key)
            except Exception as exc:
                st.error(f"Failed to load FAISS index: {exc}")

        if kb is not None:
            st.divider()
            st.subheader("📚 Hardcoded Knowledge Base")
            c1, c2, c3 = st.columns(3)
            c1.metric("PDFs", len(kb.file_stats))
            c2.metric("Pages", len(kb.pages))
            c3.metric("Chunks", len(kb.chunks))

            for stat in kb.file_stats:
                st.caption(
                    f"• **{stat['filename']}** ({stat['extracted_pages']} pages)"
                )

            st.divider()
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

    return openai_key, deepseek_key, top_k, kb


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
        st.warning("Knowledge base could not be loaded. Check the sidebar for details.")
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

    user_input = st.chat_input("Ask a question about AI Agents...")
    question_to_run = user_input or st.session_state.pending_question
    if question_to_run:
        st.session_state.pending_question = None
        handle_user_question(question_to_run, kb, deepseek_key, top_k)


def render_document_viewer_tab(kb: IndexedKnowledgeBase | None) -> None:
    if kb is None:
        st.warning("Knowledge base could not be loaded. Check the sidebar for details.")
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
    _, deepseek_key, top_k, kb = render_sidebar()

    st.title("AI Expert · AI Agents Knowledge Chatbot")
    st.caption(
        "Answers are strictly grounded in the pre-indexed AI Agents books using FAISS + OpenAI `text-embedding-3-small` + DeepSeek `deepseek-chat`."
    )

    tab_chat, tab_viewer = st.tabs(["💬 Grounded RAG Chat", "📄 Document Viewer"])
    with tab_chat:
        render_chat_tab(kb, deepseek_key, top_k)
    with tab_viewer:
        render_document_viewer_tab(kb)


if __name__ == "__main__":
    main()
