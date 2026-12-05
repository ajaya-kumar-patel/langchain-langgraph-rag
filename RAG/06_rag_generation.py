"""
Document -> Chunks -> Embeddings -> Chroma -> Retriever -> Relevant Text -> User Question -> LLM -> Final Answer

What is the generation step in RAG?
Ans: In the generation step, the retrieved relevant documents are provided as context along
with the user's question to the LLM, which generates the final answer.

"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma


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
# 4. Create Chroma
# -------------------------
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="payment_info"
)


# -------------------------
# 5. Create Retriever
# -------------------------
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)


# -------------------------
# 6. User question
# -------------------------
question = "What is UPI?"


# -------------------------
# 7. Retrieve context
# -------------------------
results = retriever.invoke(question)


# Combine retrieved chunks
context = "\n\n".join(
    document.page_content
    for document in results
)


# -------------------------
# 8. Create prompt
# -------------------------
prompt = f"""
Answer the question using only the following context.

Context:
{context}

Question:
{question}

Answer:
"""


# -------------------------
# 9. Create LLM
# -------------------------
model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# -------------------------
# 10. Generate answer
# -------------------------
response = model.invoke(prompt)


print("Question:")
print(question)

print("\nRetrieved Context:")
print(context)

print("\nAnswer:")
print(response.content)