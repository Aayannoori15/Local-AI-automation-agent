from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
import ollama
import subprocess
import os

embedding_model = OllamaEmbeddings(
    model="embeddinggemma"
)

vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="LocalRAGChunks",
    embedding=embedding_model
)


def run_command(cmd: str):
    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        timeout=15
    )

    return result.stdout + result.stderr


tools = [run_command]

available_functions = {
    "run_command": run_command
}

current_dir = os.getcwd()


messages = [
    {
        "role": "system",
        "content": f"""
        You are a local RAG based AI terminal assistant.

        Current working directory: {current_dir}

        Use retrieved context to answer questions.
        If terminal execution is needed, use run_command.

        Rules:
        - Never delete files.
        - Never modify system-critical files.
        - Do not invent command outputs.
        """
    }
]


while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    results = vector_db.similarity_search(
        query=user_input,
        k=4
    )

    context = "\n\n".join(
        [doc.page_content for doc in results]
    )

    messages.append({
        "role": "user",
        "content": f"""
        Retrieved context:
        {context}

        User query:
        {user_input}
        """
    })

    # First LLM call
    response = ollama.chat(
        model="gemma4:e2b",
        messages=messages,
        tools=tools
    )

    messages.append(response.message)

    while response.message.tool_calls:

        for tool_call in response.message.tool_calls:

            function_name = tool_call.function.name
            arguments = tool_call.function.arguments

            if function_name in available_functions:

                output = available_functions[function_name](**arguments)

                messages.append({
                    "role": "tool",
                    "name": function_name,
                    "content": str(output)
                })

        response = ollama.chat(
            model="gemma4:e2b",
            messages=messages,
            tools=tools
        )

        messages.append(response.message)

    print("\nAI:", response.message.content)