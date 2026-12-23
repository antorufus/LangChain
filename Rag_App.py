import streamlit as st
from dotenv import load_dotenv
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import re

load_dotenv()

st.set_page_config(
    page_title="Multi-PDF RAG Application"
)

st.title("Multi-PDF RAG Application")

st.write("Upload PDF documents and ask questions.")

files = st.file_uploader(
    "Upload PDF files",
    type="pdf",
    accept_multiple_files=True
)

if files and st.button("Build Vector Store"):

    with st.spinner("Processing PDF documents..."):

        documents = []

        for file in files:

            # Save uploaded PDF temporarily
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".pdf"
            ) as temp_file:

                temp_file.write(file.getvalue())
                temp_path = temp_file.name

            try:
                loader = PyPDFLoader(temp_path)
                docs = loader.load()

                # Preserve original filename
                for doc in docs:
                    doc.metadata["source"] = file.name

                documents.extend(docs)

            finally:
                os.remove(temp_path)

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(documents)

        # Initialize embeddings
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )

        # Create and store FAISS
        st.session_state.store = FAISS.from_documents(
            chunks, embeddings
        )

        st.session_state.chunk_count = len(chunks)

if "store" in st.session_state:
    st.success(
        f"Successfully indexed "
        f"{st.session_state.chunk_count} chunks."
    )

def format_docs(docs):

    formatted_docs = []

    for i, doc in enumerate(docs, start=1):

        source = doc.metadata["source"]
        page = doc.metadata["page"] + 1

        formatted_docs.append(
            f"[{i}]\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {doc.page_content}"
        )

    return "\n\n".join(formatted_docs)


# Extract
question = st.text_input("Enter your question")

#process vector store and generate answer using RAG chain
if st.button("Get Answer"):

    if "store" not in st.session_state:
        st.warning("Please build the vector store first.")

    elif not question.strip():
        st.warning("Please enter a question.")

    else:

        with st.spinner("Generating answer..."):

            vector_store = st.session_state.store

            retriever = vector_store.as_retriever(
                search_kwargs={"k": 3}
            )

            prompt = ChatPromptTemplate.from_template("""
Answer the question using only the provided context.

Include inline citations such as [1] or [2]
using the reference numbers provided in the context.

Only cite sources that support your answer.

If the documents contain conflicting information,
explain the differences and cite the respective sources.

If the answer is not available in the context,
say "I don't know based on the available documents."

Context:
{context}

Question:
{question}

Answer:
""")

            model = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0
            )

            output_parser = StrOutputParser()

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

            result = chain.invoke(
                question,
                config={"run_name": "Streamlit-Naive-RAG"}
            )

        st.subheader("Answer")
        st.write(result["answer"])

        citations = re.findall(
            r"\[(\d+)\]", result["answer"]
        )

        citations = sorted(set(map(int, citations)))

        if citations:

            st.subheader("References")

            for i in citations:

                if 1 <= i <= len(result["docs"]):

                    doc = result["docs"][i - 1]

                    st.write(
                        f"[{i}] {doc.metadata['source']}"
                        f" - Page: {doc.metadata['page'] + 1}"
                    )