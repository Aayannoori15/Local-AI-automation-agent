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

messages = [
    {
        "role": "system",
        "content": f"""
        You are a local AI RAG assistant.

        

        Use retrieved context to answer questions.
        If terminal execution is needed, use run_command.

        Rules:
        - Never delete files.
        - Never modify system-critical files.
        - Do not invent command outputs.
        """
    }
]

def process(query:str):
    results = vector_db.similarity_search(
                query=query,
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
        {query}
        """
    })


    response = ollama.chat(
        model="gemma4:e2b",
        messages=messages,
    )

    messages.append(response.message)

    print("\nAI:", response.message.content)