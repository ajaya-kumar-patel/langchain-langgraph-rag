from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser


# Step 1: Create prompt
# prompt = ChatPromptTemplate.from_template(
#     "Explain {topic} in simple terms."
# )

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} for a {level} student using a {style} style."
)



# Step 2: Create the model
model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# Step 3: Create the output parser
parser = StrOutputParser()


# Step 4: Build the chain
chain = prompt | model | parser


# Step 5: Invoke the chain
# query = {"topic": "machine learning"}
query = {
    "topic": "machine learning",
    "level": "beginner",
    "style": "simple"
}

result = chain.invoke(query)

print(result)