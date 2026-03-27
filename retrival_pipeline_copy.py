from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from groq import Groq
import os
from dotenv import load_dotenv

# Load env
load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

persist_directory = "db/chroma_db"

# Embedding model (same)
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# Vector DB (same)
db = Chroma(
    persist_directory=persist_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

# Query input
query = input("Enter Your Query: ")

# Retriever
retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 5,
        "score_threshold": 0.3
    }
)

relevant_docs = retriever.invoke(query)

print(f"User Query: {query}")
print("--Context : --")

for i, doc in enumerate(relevant_docs, 1):
    print(f"\n--- Document {i} ---")
    print(f"Source: {doc.metadata.get('source')}")
    print(doc.page_content[:300])

# Handle empty case
if not relevant_docs:
    print("Could not find any relevant solution from the Documents Provided.")
    exit()

# Combine input
combined_input = f"""Based on the following documents, please answer this query: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

If answer not found, say:
"Could not find any relevant solution from the Documents Provided."
"""

# 🔥 Groq LLM Call
response = client.chat.completions.create(
    model="llama-3.1-8b-instant",   # best free model
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": combined_input}
    ]
)

print("\n--- Generated Response ---")
print(response.choices[0].message.content)