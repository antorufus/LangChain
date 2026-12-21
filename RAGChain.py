from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv(override=True)

# 1. Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# 2. Load existing vector store
vector_store = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# 3. Create retriever
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 4,
        "score_threshold": 0.1
    }
)

# 4. Convert retrieved documents into plain text
def format_docs(docs):
    #return "\n\n".join(doc.page_content for doc in docs)
    print("\nNumber of retrieved documents:", len(docs))

    context = "\n\n".join(doc.page_content for doc in docs)

    print("\nContext sent to LLM:", context)

    return context

# 5. Create prompt template
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the context provided below.
If the answer is not available in the context, say you don't know.

Context:
{context}

Question:
{question}
""")

# 6. Initialize LLM
model = ChatOpenAI(model="gpt-4o-mini")

# 7. Initialize output parser
output_parser = StrOutputParser()

# 8. Build RAG chain
chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | output_parser
)

# 9. Execute RAG chain
query = input("Enter your question: ")

result = chain.invoke(
    query,
    config={
        "run_name": "My-First-RAG-Chain",
        "tags": ["RAG", "FAISS", "OpenAI"]
    }
)

print("\nAnswer:", result)