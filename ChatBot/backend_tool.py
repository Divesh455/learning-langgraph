from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from dotenv import load_dotenv
import sqlite3

load_dotenv()

llm = ChatOllama(model="qwen2.5:1.5b", temperature=0)

search_tool = DuckDuckGoSearchRun(region="us-en")

@tool
def calculator(first_num:float,secound_num:float,operation:str) -> dict:
    """Perform a basic arithmatic operation on two numbers.Supported operation:add,sub,mul,div"""
    try:
        if operation == "add" or operation == "+":
            result = first_num + secound_num
        elif operation == "sub" or operation == "-":
            result = first_num - secound_num
        elif operation == "mul" or operation == "*":
            result = first_num * secound_num
        elif operation == "div" or operation == "/":
            if secound_num == 0:
                return {'error':f'Division by Zero is noy allowed'}
            result = first_num / secound_num
        else:
            return {"error':f'Unsuported operation '{operation}"}
        return {'first_num':first_num,'secound_num':secound_num,'operation':operation,'result':result}
    except Exception as e:
        return {'error':str(e)}
    
tools = [search_tool,calculator]

llm_with_tools = llm.bind_tools(tools)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)
# Checkpointer
checkpointer = SqliteSaver(conn=conn)


tool_node = ToolNode(tools)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node('tools',tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges('chat_node',tools_condition)
graph.add_edge('tools','chat_node')
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)


