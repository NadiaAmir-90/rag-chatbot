from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from agent import graph
from tools import document_reader

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="RAG Chatbot")

templates = Jinja2Templates(directory=BASE_DIR / "templates")


MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    content = await file.read()

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="PDF size cannot exceed 20 MB.")

    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file.")

    temp_path = None

    try:

        with NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:

            temp_file.write(content)
            temp_path = temp_file.name

        result = await run_in_threadpool(
            document_reader, temp_path, None, file.filename
        )

        return {
            "status": "success",
            "document_id": result["document_id"],
            "filename": result["filename"],
            "total_pages": result["total_pages"],
            "total_chunks": result["total_chunks"],
        }

    except Exception as error:

        raise HTTPException(
            status_code=500, detail=f"PDF processing failed: {str(error)}"
        )

    finally:

        if temp_path and Path(temp_path).exists():
            Path(temp_path).unlink()


class ChatRequest(BaseModel):

    question: str = Field(min_length=1)
    document_id: str | None = None
    session_id: str | None = None


@app.post("/api/chat")
async def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Reuse session or create a new one.
    session_id = request.session_id or str(uuid4())

    config = {"configurable": {"thread_id": session_id}}

    input_data = {
        "messages": [
            SystemMessage(
                content="You are a document-based RAG assistant. "
                "Answer using the retrieved document information. "
                "If the information is unavailable, say so."
            ),
            HumanMessage(content=question),
        ],
        "document_id": request.document_id,
    }

    try:

        result = await run_in_threadpool(graph.invoke, input_data, config)

        # Get the final AI message.
        ai_message = next(
            (
                message
                for message in reversed(result["messages"])
                if isinstance(message, AIMessage)
                and message.content
                and not message.tool_calls
            ),
            None,
        )

        answer = ""
        if ai_message:
            content = ai_message.content

            if isinstance(content, str):
                answer = content

            elif isinstance(content, list):
                answer = "\n".join(
                    item["text"]
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                )

        return {
            "session_id": session_id,
            "document_id": request.document_id,
            "question": question,
            "answer": answer,
        }

    except Exception as error:

        raise HTTPException(status_code=500, detail=f"Chat failed: {str(error)}")