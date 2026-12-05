"""
A RAG tool is a RAG pipeline exposed as a tool that an Agent can call when it needs information 
from a specific knowledge base. This allows the Agent to decide when to use RAG instead of always 
running the RAG pipeline.

"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool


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
# 7. LLM
# -------------------------
model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# -------------------------
# 8. Parser
# -------------------------
parser = StrOutputParser()


# -------------------------
# 9. RAG Chain
# -------------------------
rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | parser
)


# -------------------------
# 10. Convert RAG into Tool
# -------------------------
@tool
def search_payment_information(question: str) -> str:
    """
    Search payment documentation and answer questions
    about payment concepts and definitions.
    """
    return rag_chain.invoke(question)


# -------------------------
# 11. Test the tool
# -------------------------
result = search_payment_information.invoke(
    "What is UPI?"
)

print(result)
