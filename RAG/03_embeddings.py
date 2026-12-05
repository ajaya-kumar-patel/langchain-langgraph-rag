"""
Embeddings are numerical vector representations of text that capture its semantic meaning.
They allow us to compare the similarity between a user query and documents.
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings


# Load document
loader = TextLoader("data/payment_info.txt")
documents = loader.load()


# Split document
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = text_splitter.split_documents(documents)


# Create embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# Convert first chunk into vector
vector = embeddings.embed_query(chunks[0].page_content)


print("Text:")
print(chunks[0].page_content)

print("\nVector:")
print(vector)

print("\nVector dimension:")
print(len(vector))