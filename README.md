# Document-Based RAG Chatbot

## 1. Problem Statement

Reading and searching through large PDF documents can be time-consuming. Users often need to manually search for specific information, understand different sections, and locate relevant pages to get answers.This project solves that problem by building a **Document-Based RAG (Retrieval-Augmented Generation) Chatbot**
## 2. Project Description
The Document-Based RAG Chatbot is an AI-powered application that extracts information from uploaded PDF documents and generates relevant, context-aware answers using Retrieval-Augmented Generation (RAG).

## 3. Features

- **PDF Upload:** Upload PDF documents through a simple chatbot interface.
- **Document Processing:** Extract text and page information from uploaded PDF files.
- **Text Chunking:** Split extracted text into smaller, manageable chunks.
- **Text Embeddings:** Convert document chunks and user queries into vector embeddings using Google Gemini.
- **Vector Database:** Store document chunks, embeddings, and metadata in Neon PostgreSQL with pgvector.
- **Semantic Search:** Retrieve the top 5 relevant chunks based on the user's question.
- **AI-Powered Responses:** Generate context-aware answers using Google Gemini.
- **Source Citations:** Display source filenames and page numbers with generated answers.
- **Agent Workflow:** Use LangGraph to manage LLM calls, tool execution, and retrieval workflows.

## 4. API Endpoints

The application provides the following API endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the chatbot frontend |
| POST | `/api/documents/upload` | Uploads and processes a PDF document |
| POST | `/api/chat` | Accepts a question and returns an AI-generated answer |


### Step 1: Clone the Repository

```bash
git clone https://github.com/NadiaAmir-90/rag-chatbot
```

Navigate to the project directory:

```bash
cd rag-chatbot
```

### Step 2: Install Dependencies

Install uv if it is not already installed:

```bash
pip install uv
```

Install the project dependencies:

```bash
uv sync
```

### Step 3: Configure Environment Variables

Create a `.env` file in the root directory of the project.

Add the following environment variables:

```env
GOOGLE_API_KEY=your_google_gemini_api_key

PGVECTOR_CONNECTION_STRING=your_neon_database_connection_string
```

Replace the placeholder values with your actual API key and Neon PostgreSQL connection string.

**Note:** You need your own Google Gemini API key and Neon database credentials to run this project.

### Step 4: Run the Application

Start the FastAPI server:

```bash
uv run uvicorn api:app --reload
```

### Step 5: Open the Application

Open your browser and visit:

```text
http://127.0.0.1:8000
```

You can now upload a PDF document and start asking questions about its content.

## 5. Future Improvements

The following features can be added to improve the application:

- **Persistent Conversation Memory:** Maintain conversation history across application restarts.
- **User Authentication:** Allow users to create accounts and manage their documents securely.
- **Multiple Document Support:** Support PDF, DOCX, TXT, and other document formats.
- **Document Management:** Allow users to view, delete, and manage uploaded documents.
- **Advanced Retrieval:** Implement reranking, hybrid search, and improved metadata filtering.
- **RAG Evaluation:** Evaluate retrieval accuracy, answer relevance, and faithfulness.
- **Streaming Responses:** Display AI-generated answers in real time.
- **Multi-user Support:** Ensure each user can access only their own uploaded documents.

---

**Built with Python, FastAPI, LangGraph, Google Gemini, and PostgreSQL with pgvector.**