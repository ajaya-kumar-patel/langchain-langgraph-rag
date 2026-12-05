"""
First, documents are loaded and split into chunks. The chunks are converted into embeddings and 
stored in a vector database. When a user asks a question, the retriever finds relevant chunks. 
These chunks are passed as context along with the question to the LLM, which generates the final answer.

Build the Full RAG Chain:
This is the important step where we connect the Retriever → Prompt → LLM → Parser into one pipeline.

Instead of doing this manually:
Question -> Retriever -> Context -> Prompt -> LLM -> Parser

we want:
Question -> RAG Chain -> Answer

"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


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
# 3. Create embeddings
# -------------------------
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# -------------------------
# 4. Create vector store
# -------------------------
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="payment_info"
)


# -------------------------
# 5. Create retriever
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
# 8. Output parser
# -------------------------
parser = StrOutputParser()


# -------------------------
# 9. RAG chain
# -------------------------
rag_chain = (
    {"context": retriever,
     "question": RunnablePassthrough()
    }
    | prompt
    | model
    | parser
)


# -------------------------
# 10. Ask question
# -------------------------

question = "What is UPI?"

answer = rag_chain.invoke(question)

print("Question:")
print(question)

print("\nAnswer:")
print(answer)
