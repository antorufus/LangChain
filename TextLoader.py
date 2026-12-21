from langchain_community.document_loaders import TextLoader
loader = TextLoader("sample.txt")
documents = loader.load()
print ("Number of documents loaded:", len(documents))
print("Contents:")
for doc in documents:
    print(doc.page_content)

print("Contents in :")
print(documents[0].page_content)
