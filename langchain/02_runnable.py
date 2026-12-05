# Goal: ask the model to explain a topic, then use RunnableLambda to clean the generated text.

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

#1. prompt
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 2-3 sentence."
)

#2. Model
model = ChatOllama(
    model = 'llama3.2:3b',
    temperature = 0
)

#3. Parser
parser = StrOutputParser()

#4. custom function
def clean_text(text):
    return text.strip().lower()

#5. convert function into runnable
cleaner = RunnableLambda(clean_text)

#6. Build complete chain
chain = prompt | model | parser | cleaner

result = chain.invoke(
    {"topic": "machine learning"}
)

print(result)