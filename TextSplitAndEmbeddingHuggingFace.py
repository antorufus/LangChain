long_text = """Python is a programming language. It is easy to learn.
Streamlit is used to build web apps. LangChain helps build AI apps.
RAG combines search with AI models. Embeddings turn text into numbers.
Vector stores save those numbers. Retrievers find the best matches."""

print("Total characters:", len(long_text))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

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

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector = embeddings.embed_documents(chunks)

print("Vector dimensions:", len(vector))
print("Dimensions per vector:", len(vector[0]))
print("First 10 Dimensions:",vector[0][:10])