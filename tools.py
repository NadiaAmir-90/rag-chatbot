from pathlib import Path
from uuid import uuid4
from typing import Annotated
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from services.chunk import chunking
from services.embedding import embedding_model

vector_store = embedding_model()


def document_reader(
    file_path: str, document_id: str | None = None, original_filename: str | None = None
):
    """Extract PDF text, chunk it, generate embeddings,and store the chunks in pgvector."""

    pdf_path = Path(file_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    document_id = document_id or str(uuid4())
    reader = PdfReader(str(pdf_path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if page_text.strip():
            documents.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "document_id": document_id,
                        "filename": original_filename or pdf_path.name,
                        "page_number": page_number,
                    },
                )
            )

    if not documents:
        raise ValueError("No extractable text found in this PDF")

    chunks = chunking(documents)
    vector_store.add_documents(documents=chunks["chunks"], ids=chunks["ids"])

    return {
        "document_id": document_id,
        "filename": original_filename or pdf_path.name,
        "total_pages": len(reader.pages),
        "total_chunks": len(chunks["chunks"]),
        "status": "success",
    }


@tool
def query_search(query: str, state: Annotated[dict, InjectedState]) -> str:
    """Search relevant information from uploaded PDF documents using semantic similarity."""

    document_id = state.get("document_id") or None
    search_filter = {"document_id": document_id} if document_id else None
    results = vector_store.similarity_search(query=query, k=5, filter=search_filter)
    if not results:
        return "No relevant information found in the documents."

    context = []

    for index, doc in enumerate(results, start=1):

        context.append(f"""
            Chunk {index}
            Source: {doc.metadata.get("filename")}
            Page: {doc.metadata.get("page_number")}
            Content: {doc.page_content}
            """)

    return "\n\n".join(context)