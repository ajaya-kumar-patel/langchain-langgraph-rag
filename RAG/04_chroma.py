"""
Chroma is a vector database that stores vectors (embeddings) and helps us search 
for similar vectors. 

In RAG, it is commonly used to retrieve the most relevant document chunks 
based on the user's query.
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# 1. Load document
loader = TextLoader("data/payment_info.txt")
documents = loader.load()


# 2. Split document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = text_splitter.split_documents(documents)


# 3. Create embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# 4. Store chunks + embeddings in Chroma
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="payment_info"
)


print("Number of chunks stored:", len(chunks))
print("Chroma vector store created successfully.")

print("\nStored documents:")

for chunk in chunks:
    print(chunk.page_content)


# ----------------------------------------------------------
# Similarity Search
# ----------------------------------------------------------
"""
Similarity search finds the document chunks whose embeddings are most similar 
to the embedding of the user's query.

Vector databases can use different metrics, commonly:
- Cosine similarity → compares the angle between vectors
- Euclidean distance (L2) → measures straight-line distance
- Dot product / inner product → measures how strongly vectors align

"""

# User question
query = "What is UPI?"

# Similarity search
results = vectorstore.similarity_search(query, k=3)

# Display results
print("\nQuery:", query)

for i, result in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(result.page_content)

