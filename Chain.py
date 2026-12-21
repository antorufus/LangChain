from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

# 1. Prompt: a template with a blank {topic} to fill in
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} with one to two points."
)

# 2. Model: the OpenAI chat model
model = ChatOpenAI(model="gpt-4o-mini", api_key=api_key)

# 3. Output parser: turn the model's reply into plain text
output_parser = StrOutputParser()

print("All three pieces are ready!")

# 4. Chain: connect the three pieces together
chain = prompt | model | output_parser

result = chain.invoke({"topic": "RAG"})

print(result)