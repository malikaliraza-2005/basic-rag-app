from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Split documents into smaller chunks"""
    print(f"Splitting documents into chunks of size {chunk_size} with overlap {chunk_overlap}")
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks=text_splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        print(f"\n--- CHUNK ---")
        print(f"Chunk:{i+1}")
        print(f"Chunk Source: {chunk.metadata['source']}")
        print(f"Chunk Content: {chunk.page_content}")
        print(f"Chunk Character Count: {len(chunk.page_content)}")
        print(f"Chunk Metadata: {chunk.metadata}")
    return chunks