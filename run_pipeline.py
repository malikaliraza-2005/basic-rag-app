from dotenv import load_dotenv

# Step 3a: Import your custom functions from your local files
from document_loader import load_documents
from text_splitter import split_documents
from vector_store import create_vector_store

# Load environment variables just in case you need them later
load_dotenv()

def main():
    print("=== STARTING INGESTION PIPELINE ===")
    
    # Run Step 1: Load documents
    documents = load_documents(docs_path="docs")
    
    # Run Step 2: Split them into chunks
    chunks = split_documents(documents)
    
    # Run Step 3: Embed locally and save to database
    vector_store = create_vector_store(chunks)
    
    print("=== PIPELINE RUN COMPLETE AND DATABASE SAVED ===")

if __name__ == "__main__":
    main()