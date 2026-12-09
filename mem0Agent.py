from typing import Annotated, TypedDict
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from mem0 import Memory


# ---------- 1. LONG-TERM MEMORY (Mem0, fully local) ----------
MEM0_CONFIG = {
    "llm": {                                   # extracts facts, decides ADD/UPDATE/DELETE
        "provider": "ollama",
        "config": {"model": "gemma4:e2b", "temperature": 0},
    },
   'graph_store': {
    "provider": "neo4j",
    "config": {
        "url": "bolt://localhost:7687",
        "username": "neo4j",
        "password": "your_password"
    }},
    "embedder": {                              # turns text into vectors
        "provider": "ollama",
        "config": {"model": "embeddinggemma", "embedding_dims": 768},
    },

    "vector_store": {                          # saves the memories on disk
        "provider": "qdrant",
        "config": {
            "collection_name": "chat_memory",
            "path": "./mem0_db",               # local folder, no server needed
            "embedding_model_dims": 768,       # MUST match embeddinggemma
            "on_disk": True,
        },
    },
}
memory = Memory.from_config(MEM0_CONFIG)

# The chat model (the same small model here, but it could be a bigger one)
llm = ChatOllama(model="gemma4:e2b", temperature=0)


# ---------- 2. STATE ----------
class State(TypedDict):
    messages: Annotated[list, add_messages]    # history → accumulates
    user_id: str                               # whose memories to use
    memories: list[str]                        # recalled facts → overwritten each turn


# ---------- 3. NODES ----------
def recall(state: State):
    """Search Mem0 for facts related to the user's latest message."""
    query = state["messages"][-1].content
    found = memory.search(query, user_id=state["user_id"], limit=5)
    results = found["results"] if isinstance(found, dict) else found
    return {"memories": [r["memory"] for r in results]}


def chat(state: State):
    """Answer using recent history plus recalled long-term facts."""
    facts = "\n".join(f"- {m}" for m in state["memories"]) or "- (nothing yet)"
    system = SystemMessage(
        content=(
            "You are a friendly assistant. Keep answers short.\n"
            f"What you remember about this user:\n{facts}"
        )
    )
    recent = state["messages"][-10:]           # simple sliding window
    reply = llm.invoke([system] + recent)
    return {"messages": [reply]}


def remember(state: State):
    """Let Mem0 extract lasting facts from this turn and save them."""
    user_msg, ai_msg = state["messages"][-2], state["messages"][-1]
    memory.add(
        [
            {"role": "user", "content": user_msg.content},
            {"role": "assistant", "content": ai_msg.content},
        ],
        user_id=state["user_id"],
    )
    return {}                                  # nothing to change in the state


# ---------- 4. GRAPH ----------
builder = StateGraph(State)
builder.add_node("recall", recall)
builder.add_node("chat", chat)
builder.add_node("remember", remember)

builder.add_edge(START, "recall")
builder.add_edge("recall", "chat")
builder.add_edge("chat", "remember")
builder.add_edge("remember", END)

graph = builder.compile(checkpointer=InMemorySaver())   # short-term memory


# ---------- 5. RUN ----------
def ask(text: str, user_id: str, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [("user", text)], "user_id": user_id}, config)
    print(f"[{thread_id}] You: {text}")
    print(f"[{thread_id}] Recalled: {result['memories']}")
    print(f"[{thread_id}] AI: {result['messages'][-1].content}\n")


# Conversation 1
ask("Hi! I'm Rahul, I'm vegetarian and I'm learning LangGraph.", "rahul", "chat-1")
ask("What's a good small project for me?", "rahul", "chat-1")

# Conversation 2: a NEW thread, so short-term memory is empty
ask("Suggest a dinner recipe for me.", "rahul", "chat-2")

# What Mem0 saved
print("Saved memories:")
saved = memory.get_all(user_id="rahul")
for m in (saved["results"] if isinstance(saved, dict) else saved):
    print(" -", m["memory"])