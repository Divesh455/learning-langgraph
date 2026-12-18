import queue
import uuid

import streamlit as st

from backend_rag import (
    chatbot,
    get_thread_metadata,
    ingest_pdf,
    load_conversation,
    retrieve_all_threads,
    submit_async_task,
)

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage


# ---------------------------------------------------------------------
# 1. Page configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="LangGraph MCP Chatbot",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 LangGraph MCP Chatbot")


# ---------------------------------------------------------------------
# 2. Helpers
# ---------------------------------------------------------------------

def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat() -> None:
    new_id = generate_thread_id()
    st.session_state["thread_id"] = new_id
    st.session_state["message_history"] = []
    add_thread(new_id)


def extract_text(message) -> str:
    """Handle normal string content and Gemini's structured content blocks."""
    content = getattr(message, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)

    return ""


def restore_history(thread_id: str) -> list[dict]:
    messages = load_conversation(thread_id)
    history = []

    for message in messages:
        if isinstance(message, HumanMessage):
            history.append({
                "role": "user",
                "content": extract_text(message),
            })

        elif isinstance(message, AIMessage):
            # Tool-call messages are internal orchestration, not chat replies.
            if getattr(message, "tool_calls", None):
                continue

            text = extract_text(message)
            if text:
                history.append({
                    "role": "assistant",
                    "content": text,
                })

    return history


# ---------------------------------------------------------------------
# 3. Session state initialization
# ---------------------------------------------------------------------

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])


# ---------------------------------------------------------------------
# 4. Sidebar and PDF upload
# ---------------------------------------------------------------------

thread_id = str(st.session_state["thread_id"])

if thread_id not in st.session_state["ingested_docs"]:
    st.session_state["ingested_docs"][thread_id] = get_thread_metadata(thread_id)

thread_docs = st.session_state["ingested_docs"][thread_id]

st.sidebar.title("💬 LangGraph MCP Chatbot")
st.sidebar.caption("PDF-aware assistant powered by LangGraph and MCP")
st.sidebar.markdown(f"**Thread ID:** `{thread_id}`")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

if thread_docs.get("files"):
    st.sidebar.success(
        f"Indexed PDFs: {len(thread_docs['files'])}\n\n"
        f"Chunks: {thread_docs.get('chunks', 0)}"
    )
    with st.sidebar.expander("Uploaded files"):
        for filename in thread_docs["files"]:
            st.write(f"📄 {filename}")
else:
    st.sidebar.info("No PDF indexed in this conversation.")

uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF for this chat",
    type=["pdf"],
    key=f"pdf_uploader_{thread_id}",
)

if uploaded_pdf is not None:
    if uploaded_pdf.name in thread_docs.get("files", []):
        st.sidebar.info(f"`{uploaded_pdf.name}` is already indexed.")
    else:
        try:
            with st.sidebar.status("Indexing PDF…", expanded=True) as status:
                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    thread_id=thread_id,
                    filename=uploaded_pdf.name,
                )
                st.session_state["ingested_docs"][thread_id] = get_thread_metadata(
                    thread_id
                )
                status.update(
                    label=f"✅ {uploaded_pdf.name} indexed",
                    state="complete",
                    expanded=False,
                )
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"PDF indexing failed: {exc}")

st.sidebar.divider()
st.sidebar.header("My Conversations")

for saved_thread_id in reversed(st.session_state["chat_threads"]):
    if st.sidebar.button(
        f"💬 {str(saved_thread_id)[:8]}",
        key=f"thread_{saved_thread_id}",
        use_container_width=True,
    ):
        st.session_state["thread_id"] = saved_thread_id
        st.session_state["message_history"] = restore_history(saved_thread_id)
        st.rerun()


# ---------------------------------------------------------------------
# 5. Render existing chat history
# ---------------------------------------------------------------------

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------------------------------------------------------------
# 6. User input and LangGraph streaming
# ---------------------------------------------------------------------

user_input = st.chat_input("Ask me anything...")

if user_input:
    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input,
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    config = {
        "configurable": {
            "thread_id": str(st.session_state["thread_id"]),
        },
        "metadata": {
            "thread_id": str(st.session_state["thread_id"]),
        },
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        response_holder = {"text": ""}

        def stream_assistant_text():
            event_queue = queue.Queue()

            async def run_stream():
                try:
                    async for chunk, metadata in chatbot.astream(
                        {
                            "messages": [
                                HumanMessage(content=user_input)
                            ]
                        },
                        config=config,
                        stream_mode="messages",
                    ):
                        event_queue.put(("message", chunk, metadata))

                except Exception as exc:
                    event_queue.put(("error", exc, None))

                finally:
                    event_queue.put(("done", None, None))

            submit_async_task(run_stream())

            while True:
                event_type, payload, metadata = event_queue.get()

                if event_type == "done":
                    break

                if event_type == "error":
                    raise payload

                if event_type == "message":
                    message_chunk = payload

                    if not isinstance(message_chunk, (AIMessage, AIMessageChunk)):
                        continue

                    # Do not display tool-call arguments as assistant text.
                    if (
                        getattr(message_chunk, "tool_call_chunks", None)
                        and not message_chunk.content
                    ):
                        continue

                    text = extract_text(message_chunk)
                    if text:
                        response_holder["text"] += text
                        yield text

        try:
            with st.spinner("Thinking..."):
                displayed_response = st.write_stream(stream_assistant_text())

            if isinstance(displayed_response, str):
                assistant_text = displayed_response
            else:
                assistant_text = response_holder["text"]

            if not assistant_text:
                assistant_text = "I couldn't generate a text response."

        except Exception as exc:
            assistant_text = f"Error: {exc}"
            st.error(assistant_text)

    st.session_state["message_history"].append({
        "role": "assistant",
        "content": assistant_text,
    })
