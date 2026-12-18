
import streamlit as st
import queue
import uuid

from backend_mcp import (
    chatbot,
    retrieve_all_threads,
    submit_async_task
)

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    ToolMessage
)


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="LangGraph MCP Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 LangGraph MCP Chatbot")


# ==========================================
# 2. Utilities
# ==========================================

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id):

    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():

    thread_id = generate_thread_id()

    st.session_state["thread_id"] = thread_id

    add_thread(thread_id)

    st.session_state["message_history"] = []


def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    return state.values.get("messages", [])


# ==========================================
# 3. Extract Text From Gemini / Ollama
# ==========================================

def extract_text(message_chunk):

    content = message_chunk.content

    # Normal string content
    if isinstance(content, str):
        return content

    # Structured content (Gemini)
    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":

                    text_parts.append(
                        block.get("text", "")
                    )

            elif isinstance(block, str):

                text_parts.append(block)

        return "".join(text_parts)

    return ""


# ==========================================
# 4. Session Initialization
# ==========================================

if "message_history" not in st.session_state:

    st.session_state["message_history"] = []


if "thread_id" not in st.session_state:

    st.session_state["thread_id"] = generate_thread_id()


if "chat_threads" not in st.session_state:

    st.session_state["chat_threads"] = retrieve_all_threads()


add_thread(st.session_state["thread_id"])


# ==========================================
# 5. Sidebar
# ==========================================

st.sidebar.title("💬 LangGraph MCP Chatbot")


if st.sidebar.button(
    "➕ New Chat",
    use_container_width=True
):

    reset_chat()

    st.rerun()


st.sidebar.divider()

st.sidebar.header("My Conversations")


for thread_id in st.session_state["chat_threads"][::-1]:

    if st.sidebar.button(
        f"💬 {str(thread_id)[:8]}",
        key=f"thread_{thread_id}",
        use_container_width=True
    ):

        st.session_state["thread_id"] = thread_id

        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:

            # Only display user and assistant messages
            if isinstance(msg, HumanMessage):

                temp_messages.append({
                    "role": "user",
                    "content": extract_text(msg)
                })

            elif isinstance(msg, (AIMessage, AIMessageChunk)):

                # Hide internal tool-call messages
                if not getattr(msg, "tool_calls", None):

                    text = extract_text(msg)

                    if text:

                        temp_messages.append({
                            "role": "assistant",
                            "content": text
                        })

        st.session_state["message_history"] = temp_messages

        st.rerun()


# ==========================================
# 6. Render Chat History
# ==========================================

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# 7. User Input
# ==========================================

user_input = st.chat_input("Ask me anything...")


if user_input:

    # Display user message
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):

        st.markdown(user_input)


    # ======================================
    # 8. LangGraph Configuration
    # ======================================

    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        },
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_turn"
    }


    # ======================================
    # 9. Assistant Streaming
    # ======================================

    with st.chat_message("assistant"):

        status_holder = {
            "box": None
        }


        def ai_only_stream():

            event_queue = queue.Queue()


            async def run_stream():

                try:

                    async for message_chunk, metadata in chatbot.astream(

                        {
                            "messages": [
                                HumanMessage(content=user_input)
                            ]
                        },

                        config=CONFIG,

                        stream_mode="messages"

                    ):

                        event_queue.put(
                            ("message", message_chunk, metadata)
                        )


                except Exception as exc:

                    event_queue.put(
                        ("error", exc, None)
                    )


                finally:

                    event_queue.put(
                        ("done", None, None)
                    )


            # Run async graph on backend event loop
            submit_async_task(run_stream())


            while True:

                event_type, message_chunk, metadata = event_queue.get()


                # Stream completed
                if event_type == "done":

                    break


                # Handle errors
                if event_type == "error":

                    raise message_chunk


                # ==================================
                # Tool Execution Status
                # ==================================

                if isinstance(message_chunk, ToolMessage):

                    tool_name = getattr(
                        message_chunk,
                        "name",
                        "tool"
                    )

                    if status_holder["box"] is None:

                        status_holder["box"] = st.status(
                            f"🔧 Using {tool_name}...",
                            expanded=True
                        )

                    else:

                        status_holder["box"].update(
                            label=f"🔧 Using {tool_name}...",
                            state="running",
                            expanded=True
                        )


                # ==================================
                # Assistant Text Streaming
                # ==================================

                if isinstance(
                    message_chunk,
                    (AIMessage, AIMessageChunk)
                ):

                    # Ignore tool-call-only chunks
                    if getattr(message_chunk, "tool_call_chunks", None):

                        if not message_chunk.content:
                            continue

                    text = extract_text(message_chunk)

                    if text:

                        yield text


        # Stream response
        try:

            ai_message = st.write_stream(
                ai_only_stream()
            )

        except Exception as e:

            ai_message = f"Error: {str(e)}"

            st.error(ai_message)


        # ==================================
        # 10. Finalize Tool Status
        # ==================================

        if status_holder["box"] is not None:

            status_holder["box"].update(
                label="✅ Tool execution finished",
                state="complete",
                expanded=False
            )


    # ======================================
    # 11. Save Assistant Message
    # ======================================

    st.session_state["message_history"].append({

        "role": "assistant",

        "content": ai_message

    })
