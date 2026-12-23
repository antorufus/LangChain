from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(override=True)
folder = Path("documents")

documents = []

for pdf_file in folder.glob("*.pdf"):

    print("Loading:", pdf_file.name)

    loader = PyPDFLoader(str(pdf_file))

    documents.extend(loader.load())

print("\nNumber of documents loaded:", len(documents))

#for doc in documents:
    #print("\nMetadata:", doc.metadata)
    #print("Contents:", doc.page_content)
    # Split documents into chunks

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print("\nNumber of documents:", len(documents))
print("Number of chunks:", len(chunks))

"""
for i, chunk in enumerate(chunks, start=1):

    print("\n" + "-" * 60)
    print("Chunk Number:", i)
    print("Chunk Length:", len(chunk.page_content))
    print("Source:", chunk.metadata["source"])
    print("Page:", chunk.metadata["page"] + 1)
    print("Content:", chunk.page_content)
"""

# Generate embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Create FAISS vector store
vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

# Save vector store locally
vector_store.save_local("faiss_pdf_index")

print("\nVector store created successfully!")
print("Number of vectors:", vector_store.index.ntotal)
print("Vector dimensions:", vector_store.index.d)