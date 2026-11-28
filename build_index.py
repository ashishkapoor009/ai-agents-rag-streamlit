"""
Build and persist the hardcoded FAISS knowledge base from the PDFs in `books/`.

Usage:
    uv run build_index.py
"""

from pathlib import Path

from rag_engine import build_faiss_index, resolve_api_keys, save_knowledge_base

BOOKS_DIR = Path("books")
INDEX_DIR = Path("faiss_index")


def main() -> None:
    openai_key, _ = resolve_api_keys()
    if not openai_key:
        raise SystemExit("OPENAI_API_KEY is required in .env to build embeddings.")

    pdf_paths = sorted(BOOKS_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDF files found in {BOOKS_DIR.resolve()}")

    print(f"Found {len(pdf_paths)} PDF(s) in {BOOKS_DIR}:")
    uploaded_files: list[tuple[str, bytes]] = []
    for path in pdf_paths:
        print(f"  - {path.name} ({path.stat().st_size / (1024 * 1024):.2f} MB)")
        uploaded_files.append((path.name, path.read_bytes()))

    print("\nExtracting text, chunking, and embedding with text-embedding-3-small...")
    kb = build_faiss_index(
        uploaded_files=uploaded_files,
        openai_api_key=openai_key,
        chunk_size=900,
        chunk_overlap=150,
    )

    out_dir = save_knowledge_base(kb, INDEX_DIR)
    print(f"\nSaved FAISS index to {out_dir.resolve()}:")
    for stat in kb.file_stats:
        print(
            f"  * {stat['filename']}: {stat['extracted_pages']}/{stat['total_pages']} pages, "
            f"{stat['characters']:,} chars"
        )
    print(f"Total pages: {len(kb.pages)} | Total chunks: {len(kb.chunks)}")


if __name__ == "__main__":
    main()
