long_text = """Python is a programming language. It is easy to learn.
Streamlit is used to build web apps. LangChain helps build AI apps.
RAG combines search with AI models. Embeddings turn text into numbers.
Vector stores save those numbers. Retrievers find the best matches."""

print("Total characters:", len(long_text))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
import os

splitter = RecursiveCharacterTextSplitter(
    chunk_size=80,      # each chunk is about 80 characters
    chunk_overlap=10    # 10 characters repeat between chunks
)

# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=80,
#     chunk_overlap=10,
#     separators=[""],
#     strip_whitespace=False
# )
chunks = splitter.split_text(long_text)

print("Number of chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}:")
    print(chunk)

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

# A small, cheap, high-quality OpenAI embedding model
openai_embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=api_key
)

#vector = openai_embeddings.embed_documents(chunks)

vector_store = FAISS.from_texts(chunks, openai_embeddings)

print("All texts are stored in the vector store!")

print("Total vectors:", vector_store.index.ntotal)
print("Vector dimensions:", vector_store.index.d)

vector_store.save_local("faiss_index")
# print("Vector dimensions:", len(vector))
# print("Dimensions per vector:", len(vector[0]))
# print("First 10 Dimensions:",vector[0][:10])