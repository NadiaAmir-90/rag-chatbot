from dotenv import load_dotenv

load_dotenv()
from typing import TypedDict, Annotated
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from tools import query_search


class State(TypedDict):
    messages: Annotated[list, add_messages]
    document_id: str | None


llm_model = init_chat_model(model="google_genai:gemini-3.5-flash-lite")

tools = [query_search]
models_with_tool = llm_model.bind_tools(tools)

SYSTEM_PROMPT = """
You are a document-based RAG assistant.

When the user asks a question about an uploaded PDF:
1. You MUST call the query_search tool first.
2. Use the retrieved document content to answer.
3. Do not invent information that is not present in the retrieved content.
4. If the answer is not found, clearly say that the PDF does not contain
   the required information.
5. Include the source filename and page number in your answer.
"""


def llm_call(state: State) -> State:
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]

    response = models_with_tool.invoke(messages)

    return {"messages": [response]}


tool_node = ToolNode(tools)

builder = StateGraph(State)
builder.add_node("llm_call_node", llm_call)
builder.add_node("tools", tool_node)
builder.add_edge(START, "llm_call_node")
builder.add_conditional_edges("llm_call_node", tools_condition)
builder.add_edge("tools", "llm_call_node")
graph = builder.compile(checkpointer=InMemorySaver())