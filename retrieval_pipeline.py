from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from dotenv import load_dotenv


load_dotenv()

persist_directory = "db/chroma_db"

vectorstore = Chroma(
    persist_directory=persist_directory,
    embedding_function=HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ),
    collection_metadata={"hnsw:space": "cosine"},
)

query = "Who is considered the GOAT in football?"

retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 5,
        "score_threshold": 0.47
    }
)

relevant_docs = retriever.invoke(query)

print(f"User Query: {query}")

for i, doc in enumerate(relevant_docs, start=1):
    print(f"\n--- RELEVANT DOC {i} ---")
    print(doc.page_content)

context = "\n".join(
    f"- {doc.page_content}"
    for doc in relevant_docs
)

prompt = f"""
Based on the retrieved documents, answer the user's question.

Question:
{query}

Documents:
{context}

If the answer is not contained in the documents, reply only:
I don't know.
"""

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
)

chathistory = []

while True:
    prompt = input("You: ")

    chathistory.append({
        "role": "user",
        "content": prompt
    })

    response = llm.invoke(chathistory)

    print(response.content)

    chathistory.append({
        "role": "assistant",
        "content": response.content
    })

