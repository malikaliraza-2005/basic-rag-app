from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """Creating Embeddings and Store it in Vector Database"""
    print(f"Creating vector store in persist directory: {persist_directory}")
    
    # ADD THE model= KEYWORD HERE:
    embedding_model =HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

    # Create Chroma DB Vector Store
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print(f"Vector Store created and saved in {persist_directory}")
    return vectorstore
