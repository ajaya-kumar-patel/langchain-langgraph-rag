"""
A Retriever is a component in RAG that retrieves the most relevant documents or document chunks 
for a given user query. It provides a standard interface for retrieving documents from sources 
such as vector databases. For example, a Chroma Retriever uses Chroma's similarity search to 
find relevant chunks.

Note:
No. A Retriever is not a database. It is an interface/component used to retrieve relevant documents. 
The underlying data can be stored in a vector database such as Chroma.
"""


from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# Load document
loader = TextLoader("data/payment_info.txt")
documents = loader.load()


# Split document
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = text_splitter.split_documents(documents)


# Embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# Create vector store
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="payment_info"
)


# Convert vector store into a retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

# User question
query = "What is UPI?"


# Retrieve relevant documents
results = retriever.invoke(query)


# Display results
print("Query:", query)

for i, document in enumerate(results):
    print(f"\n--- Result {i + 1} ---")
    print(document.page_content)