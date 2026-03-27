import os
from pydoc import doc
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()


# //Loading Method
def load_files(docs_path="docs"):
    """
    Loads all .txt files from a directory
    """
    print(f"Loading documents from {docs_path}...")

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"directory {docs_path} does not exist.")
  
    loader = DirectoryLoader(
        path= docs_path, 
        glob="*.txt", 
        loader_cls=TextLoader
    )
    
    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError(f"No .txt files found in {docs_path}, Please add your company docs...")

    for i, doc in enumerate(documents[:]):
        print(f"\nDocument {i+1}")
        print(f" Source:  {doc.metadata['source']}")
        print(f" Content Length:  {len(doc.page_content)} characters")
        print(f" Content Preview: {doc.page_content[:100]}....")
        print(f" metadata: {doc.metadata}")

    return documents


#  //CHunking Method

def split_docs(documents, chunk_sz=800, chunk_overlap = 0):
    print("Splitting docs into chunks")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_sz,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:

        for i, chunk in enumerate(chunks[:5]):
            print(f"\n-- Chunk {i+1} --")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(chunk.page_content)
            print("-"*50)

        if len(chunks) > 5:
            print(f"\n... and {len(chunks) - 5} more chunks")

    return chunks

def vector_store(chunk, persist_directory="db/chroma_db"):
    print("Creating embeddings and storing in ChromaDB")

    embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

    print("--- Creating vector store ---")
    store = Chroma.from_documents(
        documents = chunk,
        embedding = embedding_model,
        persist_directory= persist_directory,
        collection_metadata= {"hnsw:space": "cosine"}
    )

    print("-- Finished creating vector store--")
    print(f"Vector store created and saved to {persist_directory}")

    return store

def main():
    print("Main Function")

    documents = load_files(docs_path="docs")

    chunk = split_docs(documents)

    vectorStore = vector_store(chunk)
    







if __name__=="__main__":
    main()