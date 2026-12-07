from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
import os
from pathlib import Path

file_directory=Path(__file__).parent / 'RAG_files'
documents=[]

for filename in os.listdir(file_directory):
    file=os.path.join(file_directory, filename)
    loader=PyPDFLoader(file_path=file)
    documents.extend(loader.load())

text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=400)
chunks = text_splitter.split_documents(documents)


embedding_model = OllamaEmbeddings(
    model="embeddinggemma"
)

vector_store=QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    url='http://localhost:6333',
    collection_name='LocalRAGChunks'
)