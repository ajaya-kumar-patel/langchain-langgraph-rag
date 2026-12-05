# from langchain_community.document_loaders import TextLoader
# loader = TextLoader("data/sample.txt")
# documents = loader.load()

# print(documents)


# # Make the output easier to understand
# print("\n\nNumber of documents:", len(documents))
# print("Content:")
# print(documents[0].page_content)

# print("\nMetadata:")
# print(documents[0].metadata)


## ===============================================
##               CSV Loader
## =================================================
# from langchain_community.document_loaders import CSVLoader

# loader = CSVLoader("data/sample.csv")

# documents = loader.load()

# print("Number of documents:", len(documents))

# for doc in documents:
#     print("\nContent:")
#     print(doc.page_content)

#     print("Metadata:")
#     print(doc.metadata)


## ==============================================
##        Load multiple files from a directory
## ==============================================
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import CSVLoader

loader = DirectoryLoader(
    "data",
    glob="**/*.csv",
    loader_cls=CSVLoader
)

documents = loader.load()

print(f"Number of documents: {len(documents)}")

for doc in documents:
    print(doc)