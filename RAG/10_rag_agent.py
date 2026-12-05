"""
A RAG Agent is an Agent that can use a RAG pipeline as a tool. 
It is useful when an application has multiple tools or knowledge sources because 
the Agent can decide when to retrieve information from the knowledge base and which tool to use.
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool

from langchain.agents import create_agent


# -------------------------
# 1. Load document
# -------------------------

loader = TextLoader("data/payment_info.txt")
documents = loader.load()


# -------------------------
# 2. Split document
# -------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = text_splitter.split_documents(documents)


# -------------------------
# 3. Embeddings
# -------------------------

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# -------------------------
# 4. Chroma
# -------------------------

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="payment_info"
)


# -------------------------
# 5. Retriever
# -------------------------

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)


# -------------------------
# 6. Prompt
# -------------------------

prompt = ChatPromptTemplate.from_template("""
Answer the question using only the following context.

Context:
{context}

Question:
{question}

Answer:
""")


# -------------------------
# 7. LLM for RAG
# -------------------------

rag_model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# -------------------------
# 8. RAG chain
# -------------------------

rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | rag_model
    | StrOutputParser()
)


# -------------------------
# 9. RAG Tool
# -------------------------

@tool
def search_payment_information(question: str) -> str:
    """
    Search payment documentation for information
    about payment concepts and definitions.
    """
    return rag_chain.invoke(question)


# -------------------------
# 10. Agent model
# -------------------------

agent_model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# -------------------------
# 11. Create Agent
# -------------------------

agent = create_agent(
    model=agent_model,
    tools=[search_payment_information]
)


# -------------------------
# 12. Ask Agent
# -------------------------

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What is UPI?"
        }
    ]
})


# -------------------------
# 13. Print final answer
# -------------------------

print(result["messages"][-1].content)