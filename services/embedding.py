import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

def embedding_model():
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    connection_string = os.getenv("PGVECTOR_CONNECTION_STRING")

    vector_store = PGVector(
      embeddings=embeddings,
      collection_name="rag_documents",
      connection=connection_string,
      use_jsonb=True,
    )
    return vector_store