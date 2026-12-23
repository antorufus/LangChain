from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough    

load_dotenv()

# Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Load existing vector store
vector_store = FAISS.load_local(
    "faiss_pdf_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# Get question from user
question = input("Enter your question: ")

# Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

'''
# Retrieve relevant documents
docs = retriever.invoke(question)

print("\nNumber of retrieved chunks:", len(docs))

for i, doc in enumerate(docs, start=1):
    print("\n" + "-" * 60)
    print("Chunk:", i)
    print("Source:", doc.metadata["source"])
    print("Page:", doc.metadata["page"] + 1)
    print("Content:", doc.page_content)
'''

# Format retrieved documents
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# Create prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the provided context.

If the answer is not available in the context,
say "I don't know based on the available documents."

Context:
{context}

Question:
{question}

Answer:
""")


# Initialize LLM
model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

output_parser = StrOutputParser()


# Create RAG chain using LCEL
'''
chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | output_parser
)
'''

chain = (
    {
        "docs": retriever,
        "question": RunnablePassthrough()
    }
    | RunnablePassthrough.assign(
        context=lambda x: format_docs(x["docs"])
    )
    | RunnablePassthrough.assign(
        answer=prompt | model | output_parser
    )
)

# Execute RAG chain
'''
result = chain.invoke(
    question,
    config={"run_name": "Naive-RAG-Multiple-PDFs"}
)
print("\nAnswer:", result)
'''

result = chain.invoke(
    question,
    config={"run_name": "Naive-RAG-with-Sources"}
)

print("\nAnswer:", result["answer"])

print("\nRetrieved Sources:")

sources = set()

for doc in result["docs"]:

    source = doc.metadata["source"]
    page = doc.metadata["page"] + 1

    sources.add((source, page))

for i, (source, page) in enumerate(sorted(sources), start=1):

    print(i, source, "- Page:", page)