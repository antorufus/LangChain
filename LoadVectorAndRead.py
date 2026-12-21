from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
import os

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

# A small, cheap, high-quality OpenAI embedding model
openai_embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=api_key
)

# Load the existing vector store
vector_store = FAISS.load_local(
    "faiss_index",
    openai_embeddings,
    allow_dangerous_deserialization=True
)

print("Vector store loaded successfully!")
print("Total vectors:", vector_store.index.ntotal)
print("Vector dimensions:", vector_store.index.d)

"""
for i, doc_id in vector_store.index_to_docstore_id.items():

    document = vector_store.docstore.search(doc_id)

    print(f"\nDocument {i+1}:")
    print(document.page_content)

vector = vector_store.index.reconstruct(0)
print("First 10 dimensions:", vector[:10])
"""

query = "What is RAG?"

"""
results = vector_store.similarity_search(query, k=2)

for i, document in enumerate(results):
    print(f"\nResult {i+1}:")
    print(document.page_content)
"""

'''
results = vector_store.similarity_search_with_score(
    query,
    k=4,
   # score_threshold=0.5
)

for i, (document, score) in enumerate(results):
    print(f"\nResult {i+1}:")
    print("Text:", document.page_content)
    print("Relevance Score:", score)

if not results:
    print("No relevant documents found.")
'''

retriever = vector_store.as_retriever(
    search_kwargs={"k": 2}
)

print("Retriever is ready!")

results = retriever.invoke(query)

for document in results:
    print(document.page_content)