from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("dummy.pdf")
documents = loader.load()
print("Number of documents loaded:", len(documents))
print("Contents:")
for doc in documents:
    print(doc.page_content)

