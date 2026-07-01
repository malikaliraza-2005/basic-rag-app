import os
from langchain_community.document_loaders import  TextLoader,DirectoryLoader

def load_documents(docs_path="docs"):
    """Load all text documents from directory"""
    print(f"Loading documents from {docs_path}")
    
    #Check if the directory exists
    if not os.path.exists(docs_path):
        print(f"Directory {docs_path} does not exist.")


    #Load documents using DirectoryLoader
    loader=DirectoryLoader(
       path=docs_path,
       glob="*.txt", 
       loader_cls=TextLoader
    )
    documents=loader.load() 

    if len(documents) == 0:
        print(f"No documents found in {docs_path}.")
    
    for i,doc in enumerate(documents):
        print(f"Document:{i+1}")
        print(f"Source: {doc.metadata['source']}")
        print(f"Content Length: {len(doc.page_content)} characters")
        print(f"Content Preview: {doc.page_content}")
        print(f"Metadata: {doc.metadata}")
        
    return documents