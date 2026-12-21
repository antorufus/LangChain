from langchain_huggingface import HuggingFaceEmbeddings

# A small, free, popular embedding model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

print("Embedding model is ready!")

text = "Python is a programming language."

vector = embeddings.embed_query(text)

print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])