from langchain_community.document_loaders import TextLoader

# Load document
loader = TextLoader("data/payment_info.txt")

documents = loader.load()

# documents is a list of Document objects.
print(documents)

print("\n\nNumber of documents:", len(documents))

# Contains the actual text:
print("\n--- CONTENT ---")
print(documents[0].page_content)

# metadata
# Contains information about the source:
print("\n--- METADATA ---")
print(documents[0].metadata)