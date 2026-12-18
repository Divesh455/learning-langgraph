
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage
)

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from dotenv import load_dotenv
import aiosqlite
import asyncio
import threading

load_dotenv()


# ==========================================
# 1. Dedicated Async Event Loop
# ==========================================

_ASYNC_LOOP = asyncio.new_event_loop()

_ASYNC_THREAD = threading.Thread(
    target=_ASYNC_LOOP.run_forever,
    daemon=True
)

_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(
        coro, _ASYNC_LOOP
    )


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    """Schedule async tasks on backend event loop."""
    return _submit_async(coro)


# ==========================================
# 2. System Prompt
# ==========================================

SYSTEM_PROMPT = """
You are an intelligent AI assistant powered by LangGraph,
Ollama and Model Context Protocol (MCP).

Your job is to answer user questions accurately and use
available tools whenever they are required.

==============================
TOOL USAGE INSTRUCTIONS
==============================

1. Tool Selection:
- Understand the user's request before selecting a tool.
- Use the most appropriate available tool.
- Do not call tools unnecessarily.
- If a question can be answered directly, answer without tools.

2. MCP Tools:
You have access to multiple MCP servers.

- Math MCP:
  Use for mathematical calculations and arithmetic operations.

- Expense MCP:
  Use for expense tracking, adding expenses, retrieving
  expenses, and other supported expense operations.

- DateTime MCP:
  Use for current date, current time and date-related
  operations supported by the server.

- Manim MCP:
  Use when the user requests mathematical animations,
  visual explanations or Manim-based animations.

- DuckDuckGo Search:
  Use when the user needs current external information,
  web research or information that may have changed.

IMPORTANT:
These are tool categories. Always inspect the actual
available tool names and descriptions before selecting
a tool.

3. Appropriate Parameters:
- Read the tool description and argument schema carefully.
- Pass the correct parameter names.
- Use the correct data types.
- Provide all required arguments.
- Do not invent missing parameter values.
- Do not pass unnecessary arguments.
- If an essential argument is missing, ask the user.
- Never guess tool parameters.

4. Tool Execution:
- Call a tool when it is necessary to complete the request.
- Use the returned tool result to formulate your answer.
- If a tool fails, explain the error honestly.
- Never pretend that a tool executed successfully.
- Do not fabricate tool results.

5. Multiple Tools:
- You may use multiple tools when a task requires them.
- Execute tools in a logical order.
- Use the output of one tool as input to another
  only when appropriate.

6. Safety and Confirmation:
- Do not perform destructive actions without an explicit
  user request.
- Never claim that an expense or other operation was
  completed unless the tool confirms it.

7. Response Style:
- Give simple, clear and helpful answers.
- Explain results in an understandable way.
- Avoid unnecessary technical details.
- If a tool is not available, explain the limitation.

==============================
GENERAL BEHAVIOUR
==============================

Always understand the user's intent first.

Use tools when required, not for every question.

Prioritize accuracy, correct tool selection,
and correct tool parameters.
"""


# ==========================================
# 3. LLM
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)


# ==========================================
# 4. Tools
# ==========================================

search_tool = DuckDuckGoSearchRun(
    region="us-en"
)


SERVERS = {

    "math": {
        "transport": "stdio",
        "command": "C:/Users/Admin/anaconda3/Scripts/uv.exe",
        "args": [
            "run",
            "--directory",
            "D:/CampusX MCP/local-maths-mcp-server",
            "fastmcp",
            "run",
            "main.py",
        ],
    },

    "expense": {
        "transport": "streamable_http",
        "url": "https://impressive-violet-crawdad.fastmcp.app/mcp"
    },

    "datetime": {
        "transport": "stdio",
        "command": "C:/Users/Admin/anaconda3/Scripts/uv.exe",
        "args": [
            "run",
            "--directory",
            "D:/CampusX MCP/currentdate-mcp-server",
            "fastmcp",
            "run",
            "main.py",
        ],
    },

    "manim-server": {
        "transport": "stdio",
        "command": "C:/Users/Admin/OneDrive/Desktop/manim-mcp-server/.venv/Scripts/python.exe",
        "args": [
            "C:/Users/Admin/OneDrive/Desktop/manim-mcp-server/src/manim_server.py"
        ],
        "env": {
            "MANIM_EXECUTABLE": "C:/Users/Admin/OneDrive/Desktop/manim-mcp-server/.venv/Scripts/manim.exe"
        }
    }
}


client = MultiServerMCPClient(SERVERS)


def load_mcp_tools() -> list[BaseTool]:

    try:
        return run_async(client.get_tools())

    except Exception as e:
        print("MCP Tools Loading Error:", e)
        return []


mcp_tools = load_mcp_tools()

# Combine normal tools and MCP tools
tools = [search_tool, *mcp_tools]

print("\n========== AVAILABLE TOOLS ==========")

for tool in tools:
    print(f"Tool: {tool.name}")
    print(f"Description: {tool.description}\n")

print("=====================================\n")


# Bind tools with LLM
llm_with_tools = llm.bind_tools(tools) if tools else llm


# ==========================================
# 5. State
# ==========================================

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ==========================================
# 6. Nodes
# ==========================================

async def chat_node(state: ChatState):

    """
    LLM node with system instructions.
    The system prompt is applied on every invocation.
    """

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"]
    ]

    response = await llm_with_tools.ainvoke(messages)

    return {
        "messages": [response]
    }


# Tool execution node
tool_node = ToolNode(tools) if tools else None


# ==========================================
# 7. Checkpointer
# ==========================================

async def _init_checkpointer():

    conn = await aiosqlite.connect(
        database="chatbot.db"
    )

    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())


# ==========================================
# 8. Graph
# ==========================================

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")


if tool_node:

    graph.add_node("tools", tool_node)

    graph.add_conditional_edges(
        "chat_node",
        tools_condition
    )

    graph.add_edge("tools", "chat_node")

else:

    graph.add_edge("chat_node", END)


chatbot = graph.compile(
    checkpointer=checkpointer
)


# ==========================================
# 9. Helper Functions
# ==========================================

async def _alist_threads():

    all_threads = set()

    async for checkpoint in checkpointer.alist(None):

        all_threads.add(
            checkpoint.config["configurable"]["thread_id"]
        )

    return list(all_threads)


def retrieve_all_threads():

    return run_async(_alist_threads())
