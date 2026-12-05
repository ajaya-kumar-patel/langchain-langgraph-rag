from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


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
# 6. Prompt Template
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
# 8. Output Parser
# -------------------------

parser = StrOutputParser()


# -------------------------
# 9. Get user question
# -------------------------

question = "What is UPI?"


# -------------------------
# 10. Retrieve documents
# -------------------------

results = retriever.invoke(question)


# Convert documents → text
context = "\n\n".join(
    document.page_content
    for document in results
)


# -------------------------
# 11. Create LCEL chain
# -------------------------

chain = prompt | model | parser


# -------------------------
# 12. Run chain
# -------------------------

answer = chain.invoke({
    "context": context,
    "question": question
})


print("Answer:")
print(answer)