from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from uuid import uuid4

def chunking(documents) :
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    # Add a chunk index to metadata
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index

    ids = [str(uuid4()) for _ in chunks]

    return {
        "chunks" : chunks,
        "ids" :ids
    }