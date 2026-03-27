from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import requests
import os
# from langchain_openai import ChatOpenAI
# from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

persist_directory="db/chroma_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
    )


db = Chroma (
    persist_directory = persist_directory,
    embedding_function = embedding_model,
    collection_metadata = {"hnsw:space": "cosine"}
)


query = input("Enter Your Query: ")

# retriever = db.as_retriever(search_kwargs = {"k" : 3})

retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k" : 5,
        "score_threshold" : 0.3
    }

)

relevant_docs =  retriever.invoke(query)

print(f"User Query: {query}")

print("--Context : --")

# for i,doc in enumerate(relevant_docs, 1):
#     print(f"Document {i}: \n{doc.page_content}")

for i, doc in enumerate(relevant_docs, 1):
    print(f"\n--- Document {i} ---")
    print(f"Source: {doc.metadata.get('source')}")
    print(doc.page_content[:300])  # limit

# Handle empty case
if not relevant_docs:
    print("Could not find any relevant solution from the Documents Provided.")
    exit()

# Combine the query and the relevant docs

combined_input = f"""Based on the following documents, please answer this query: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

If answer not found, say:
"Could not find any relevant solution from the Documents Provided."
"""


API_URL = "https://router.huggingface.co/hf-inference/models/bigscience/bloomz-560m"

response = requests.post(
    "https://router.huggingface.co/hf-inference/models/bigscience/bloomz-560m",
    headers={
        "Authorization": f"Bearer {os.getenv('HF_TOKEN')}",
        "Content-Type": "application/json"
    },
    json={
        "inputs": combined_input
    }
)

print(response.status_code)
print(response.text)



result = response.json()


print("\n--- Generated Response ---")
# Handle response format
if isinstance(result, list):
    print(result[0]["generated_text"])
else:
    print(result)