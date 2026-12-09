from typing import TypedDict
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from langchain.checkpoint.mongodb import MongoDBSaver
# The only real change: a local model instead of OpenAI
llm = ChatOllama(model="llama3.2", temperature=0)

class State(TypedDict):
    question: str
    category: str
    answer: str


def classify(state: State):
    prompt = (
        "Is this question about maths or something general? "
        "Reply with exactly one word: math or general.\n\n"
        f"Question: {state['question']}"
    )
    reply = llm.invoke(prompt).content.strip().lower()
    category = "math" if "math" in reply else "general"
    return {"category": category}


def math_expert(state: State):
    reply = llm.invoke(f"You are a maths tutor. Solve step by step: {state['question']}")
    return {"answer": reply.content}


def general_expert(state: State):
    reply = llm.invoke(f"Answer briefly and simply: {state['question']}")
    return {"answer": reply.content}


def route(state: State):
    return state["category"]


builder = StateGraph(State)
builder.add_node("classify", classify)
builder.add_node("math_expert", math_expert)
builder.add_node("general_expert", general_expert)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {"math": "math_expert", "general": "general_expert"},
)
builder.add_edge("math_expert", END)
builder.add_edge("general_expert", END)

graph = builder.compile()
DB_URI='mongodb://admin:admin@localhost:27017/lg'
def compile_checkpoint():
    
    with MongoDBSaver.from_conn_string(DB_URI) as checkpointer:
        graph_checkpointed = builder.compile(checkpointer=checkpointer)

        config = {"configurable": {"thread_id": "user-1"}}

        for q in ["What is 15% of 240?", "What is the capital of Japan?"]:
            result = graph_checkpointed.invoke({"question": q}, config)
            print(f"Q: {q}")
            print(f"Route: {result['category']}")
            print(f"A: {result['answer']}\n")


graph_checkpointed=compile_checkpoint()
for q in ["What is 15% of 240?", "What is the capital of Japan?"]:
    result = graph_checkpointed.invoke({"question": q})
    print(f"Q: {q}")
    print(f"Route: {result['category']}")
    print(f"A: {result['answer']}\n")