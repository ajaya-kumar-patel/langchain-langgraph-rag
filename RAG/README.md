# RAG (Retrieval-Augmented Generation)

## 1. What is RAG?

**RAG = Retrieval-Augmented Generation**

RAG combines two steps:

1. **Retrieval** → Retrieve relevant information from an external knowledge base.
2. **Generation** → Give the retrieved information to an LLM and generate the answer.

### Interview Answer

> RAG is a technique where relevant information is retrieved from an external knowledge base and provided to an LLM as context before generating the final answer.

---

# 2. Why Do We Need RAG?

An LLM may not know:

* Private/company documents
* Internal databases
* New information
* Domain-specific information

Instead of retraining the LLM, we can retrieve the required information and provide it as context.

### Without RAG

```text
User Question
      ↓
     LLM
      ↓
   Answer
```

### With RAG

```text
User Question
      ↓
   Retriever
      ↓
Relevant Documents
      ↓
Context + Question
      ↓
     LLM
      ↓
   Final Answer
```

---

# 3. RAG Architecture

```text
                 KNOWLEDGE BASE
                       │
                       ▼
                   Documents
                       │
                       ▼
                     Chunks
                       │
                       ▼
                   Embeddings
                       │
                       ▼
                 Vector Database
                    (Chroma)
                       │
                       │
                       ▼
USER QUESTION → Retriever
                       │
                       ▼
                Relevant Chunks
                       │
                       ▼
              Context + Question
                       │
                       ▼
                      LLM
                       │
                       ▼
                  Final Answer
```

---

# 4. RAG Pipeline

The complete RAG pipeline is:

```text
Document Loading
       ↓
Chunking
       ↓
Embeddings
       ↓
Vector Database
       ↓
Similarity Search
       ↓
Retriever
       ↓
Prompt
       ↓
LLM
       ↓
Final Answer
```

---

# 5. Step 1 — Document Loading

First, we load our documents.

For example:

```text
data/payment_info.txt
```

Using LangChain:

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("data/payment_info.txt")
documents = loader.load()
```

The loader converts the file into a LangChain `Document` object.

A `Document` contains:

```text
page_content
metadata
```

Example:

```python
print(documents[0].page_content)
print(documents[0].metadata)
```

Mental model:

```text
Text File
   ↓
TextLoader
   ↓
Document Object
```

### Interview Question

**Q: What is a LangChain Document?**

> A Document is a LangChain object that stores text content along with metadata such as its source.

---

# 6. Step 2 — Chunking

Large documents are divided into smaller pieces called **chunks**.

```text
Large Document
      ↓
 Text Splitter
      ↓
 ┌─────────┐
 │ Chunk 1 │
 ├─────────┤
 │ Chunk 2 │
 ├─────────┤
 │ Chunk 3 │
 └─────────┘
```

We can use:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = text_splitter.split_documents(documents)
```

### `chunk_size`

Controls the approximate size of each chunk.

### `chunk_overlap`

Keeps some common text between neighboring chunks.

```text
Chunk 1:
A B C D E F

Chunk 2:
        F G H I J
        ↑
      overlap
```

### Why chunk?

If the document is very large, retrieving the complete document is inefficient.

Chunking allows us to retrieve only the relevant part.

### Interview Answer

> Chunking divides large documents into smaller meaningful pieces so that retrieval becomes more efficient and precise.

---

# 7. Step 3 — Embeddings

An **embedding** converts text into a numerical vector.

```text
Text
 ↓
Embedding Model
 ↓
Vector
```

Example:

```text
"UPI is a digital payment method"

        ↓

[0.21, -0.43, 0.87, ...]
```

The vector represents the semantic meaning of the text.

Texts with similar meanings generally have similar vectors.

### Using Ollama

```python
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)
```

For a single query:

```python
vector = embeddings.embed_query(
    "What is UPI?"
)
```

For multiple documents:

```python
vectors = embeddings.embed_documents(
    [chunk.page_content for chunk in chunks]
)
```

### Important

> **Embedding model creates vectors. Vector database stores and searches vectors.**

---

# 8. Step 4 — Vector Database

A vector database stores embeddings and allows similarity search.

Examples:

* Chroma
* FAISS
* Pinecone
* Weaviate
* Milvus

We use **Chroma** in our project.

```python
from langchain_chroma import Chroma

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="payment_info"
)
```

Flow:

```text
Chunk
 ↓
Embedding
 ↓
Vector
 ↓
Chroma
```

### Interview Answer

> A vector database stores embeddings and allows us to efficiently search for semantically similar information.

---

# 9. Step 5 — Similarity Search

When the user asks a question, we want to find the most relevant chunks.

```python
results = vectorstore.similarity_search(
    "What is UPI?",
    k=2
)
```

Here:

```text
k = 2
```

means:

> Return the 2 most relevant chunks.

Flow:

```text
User Question
      ↓
Query Embedding
      ↓
Chroma
      ↓
Similarity Search
      ↓
Relevant Chunks
```

---

# 10. Similarity Measures

Common similarity/distance measures include:

* Cosine similarity
* Euclidean distance
* Dot product

Be careful about the direction:

### Similarity

```text
Higher value
    ↓
More similar
```

### Distance

```text
Lower value
    ↓
More similar
```

The exact behavior depends on the metric used by the vector store.

---

# 11. Step 6 — Retriever

A **Retriever** is the component responsible for retrieving relevant documents.

```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)
```

Then:

```python
results = retriever.invoke(
    "What is UPI?"
)
```

Mental model:

```text
User Question
      ↓
  Retriever
      ↓
  Chroma
      ↓
Relevant Documents
```

### Chroma vs Retriever

**Chroma**

> Vector store that stores/searches embeddings.

**Retriever**

> Interface that takes a query and returns relevant documents.

### Interview Answer

> A Retriever is a component that takes a user query and retrieves the most relevant documents or chunks from a knowledge source.

---

# 12. Step 7 — Context

The retrieved chunks are given to the LLM as **context**.

Example:

```text
Context:
UPI is a digital payment method used for
instant bank-to-bank transactions.

Question:
What is UPI?
```

The LLM uses the context to generate the answer.

### Important

> Context is the relevant information retrieved from the knowledge base and provided to the LLM.

---

# 13. Step 8 — Prompt Template

We can use LangChain's `ChatPromptTemplate`.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("""
Answer the question using only the following context.

Context:
{context}

Question:
{question}

Answer:
""")
```

The values of:

```text
{context}
{question}
```

are provided at runtime.

---

# 14. Step 9 — LLM Generation

We then send the context and question to the LLM.

Using Ollama:

```python
from langchain_ollama import ChatOllama

model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)
```

Flow:

```text
Relevant Context
       +
User Question
       ↓
      LLM
       ↓
Final Answer
```

### Interview Answer

> The LLM uses the retrieved context along with the user's question to generate the final answer.

---

# 15. Step 10 — LCEL

**LCEL = LangChain Expression Language**

LCEL allows us to connect LangChain components using `|`.

Example:

```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | model | StrOutputParser()
```

Flow:

```text
Prompt
  ↓
LLM
  ↓
Output Parser
  ↓
String Answer
```

### Interview Answer

> LCEL is LangChain Expression Language, which allows us to compose different LangChain components into a pipeline.

---

# 16. RunnablePassthrough

`RunnablePassthrough()` passes the original input unchanged.

Example:

```python
from langchain_core.runnables import RunnablePassthrough
```

If input is:

```text
"What is UPI?"
```

then:

```text
RunnablePassthrough()
        ↓
"What is UPI?"
```

In RAG, we use it to pass the original question to the prompt.

---

# 17. Step 11 — Full RAG Chain

Now we can combine Retriever + Prompt + LLM + Parser.

```python
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | StrOutputParser()
)
```

Now:

```python
answer = rag_chain.invoke(
    "What is UPI?"
)

print(answer)
```

### Internal Flow

```text
"What is UPI?"
       │
       ├────────────→ Retriever
       │                  ↓
       │            Relevant Context
       │
       └────────────→ RunnablePassthrough
                            ↓
                     Original Question
                            │
                            ▼
                          Prompt
                            ↓
                           LLM
                            ↓
                         Parser
                            ↓
                         Answer
```

---

# 18. Step 12 — RAG as a Tool

We can convert the RAG chain into a LangChain Tool.

```python
from langchain_core.tools import tool

@tool
def search_payment_information(question: str) -> str:
    """
    Search payment documentation for information
    about payment concepts and definitions.
    """
    return rag_chain.invoke(question)
```

Now:

```text
RAG Chain
    ↓
   Tool
    ↓
RAG Tool
```

The Agent can call this tool when it needs information from the knowledge base.

---

# 19. RAG + Agent

Our final application can have multiple tools.

```text
                         User
                           ↓
                         Agent
                           ↓
             ┌─────────────┼─────────────┐
             ↓             ↓             ↓
          SQL Tool      RAG Tool     Python Tool
             ↓             ↓             ↓
           MySQL        Chroma       Calculation
```

### Example 1

```text
What does a failed transaction mean?
```

Agent → **RAG Tool**

### Example 2

```text
What is the failure rate of UPI transactions?
```

Agent → **SQL Tool**

### Example 3

```text
Calculate the percentage increase from 4% to 5%.
```

Agent → **Python/Calculator Tool**

### Important Difference

> **RAG retrieves information. Agent decides which tool/capability to use.**

---

# 20. Complete RAG Mental Model

Memorize this:

```text
DOCUMENT SIDE
────────────────────────

Documents
    ↓
Chunking
    ↓
Embeddings
    ↓
Vector Database


QUERY SIDE
────────────────────────

User Question
    ↓
Retriever
    ↓
Relevant Chunks
    ↓
Context + Question
    ↓
Prompt
    ↓
LLM
    ↓
Final Answer
```

---

# 21. RAG vs Fine-Tuning

| RAG                                       | Fine-Tuning                   |
| ----------------------------------------- | ----------------------------- |
| Retrieves external information            | Changes model behavior        |
| Good for private/changing knowledge       | Good for specialized behavior |
| Knowledge can be updated easily           | Requires additional training  |
| No model retraining for new documents     | Requires training/fine-tuning |
| Information is supplied at inference time | Model learns during training  |

### Simple Rule

If the problem is:

> "The model needs access to my documents."

Think **RAG**.

If the problem is:

> "The model needs to behave differently."

Consider **Fine-Tuning**.

---

# 22. Common RAG Problems

## 22.1 Wrong chunks retrieved

If irrelevant chunks are retrieved, the LLM may generate a poor answer.

Solutions:

* Improve chunking
* Use better embeddings
* Tune `k`
* Use metadata filtering
* Use reranking
* Improve retrieval strategy

---

## 22.2 Chunk Too Small

```text
Too little context
```

Important information may be split across different chunks.

---

## 22.3 Chunk Too Large

```text
Too much irrelevant information
```

Retrieval becomes less precise and more context is sent to the LLM.

---

## 22.4 Hallucination

RAG reduces hallucination but does **not** guarantee zero hallucination.

A useful instruction is:

```text
Answer only using the provided context.

If the answer is not present in the context,
say that the information is not available.
```

---

# 23. How to Choose Chunk Size?

There is no single best chunk size.

It depends on:

* Document structure
* Type of information
* Query type
* Embedding model
* LLM context window
* Retrieval quality

Practical approach:

```text
Choose a reasonable value
        ↓
Test retrieval
        ↓
Inspect retrieved chunks
        ↓
Adjust chunk size/overlap
```

---

# 24. Metadata

Metadata provides additional information about documents.

Example:

```python
document.metadata
```

Possible metadata:

```python
{
    "source": "data/payment_info.txt"
}
```

Other examples:

```text
document_id
category
date
department
product
```

Metadata can also be used for filtering.

```text
Query
 ↓
Metadata Filter
 ↓
Similarity Search
 ↓
Relevant Chunks
```

---

# 25. RAG Evaluation

RAG should be evaluated at different stages.

### Retrieval Quality

Did we retrieve the correct chunks?

Examples:

* Recall@k
* Precision@k
* MRR

### Generation Quality

Did the LLM produce a good answer?

Examples:

* Answer relevance
* Correctness
* Faithfulness / groundedness

### Important

A good RAG system needs both:

```text
Good Retrieval
      +
Good Generation
      ↓
Good RAG System
```

---

# 26. RAG vs Traditional Search

### Keyword Search

Searches mainly for matching words.

```text
"UPI payment"
       ↓
Keyword Matching
```

### Semantic Search

Searches based on meaning using embeddings.

```text
"How can I make an instant bank payment?"
                    ↓
                Embedding
                    ↓
             Semantic Search
                    ↓
"UPI is a digital payment method..."
```

Therefore, semantic search can find relevant information even when the exact words are different.

---

# 27. Important Interview Questions

### Q1. What is RAG?

> RAG stands for Retrieval-Augmented Generation. It retrieves relevant information from an external knowledge base and provides it as context to an LLM to generate a grounded answer.

### Q2. Why use RAG?

> RAG allows an LLM to use private, domain-specific, or frequently changing information without retraining the model.

### Q3. What are the main steps in RAG?

> Document loading, chunking, embedding generation, vector storage, retrieval, prompt construction, and LLM generation.

### Q4. What is an embedding?

> An embedding is a numerical vector representation of text that captures its semantic meaning.

### Q5. What is a vector database?

> A vector database stores embeddings and supports similarity search.

### Q6. What is a Retriever?

> A Retriever takes a query and returns the most relevant documents or chunks.

### Q7. Why is chunking required?

> Chunking breaks large documents into smaller pieces so relevant information can be retrieved more efficiently and precisely.

### Q8. Why use chunk overlap?

> Chunk overlap preserves surrounding context between neighboring chunks and reduces information loss at chunk boundaries.

### Q9. What does `k` mean?

> `k` specifies the number of top relevant documents/chunks returned by retrieval.

### Q10. Can RAG eliminate hallucination?

> No. RAG can reduce hallucination by grounding the answer in retrieved context, but it cannot guarantee zero hallucination.

### Q11. What is the difference between RAG and fine-tuning?

> RAG provides external information at inference time, while fine-tuning changes the model's learned behavior through additional training.

### Q12. What is the role of the embedding model?

> It converts text into vectors so semantic similarity can be measured.

### Q13. What is the difference between embedding model and vector database?

> The embedding model creates vectors; the vector database stores and searches those vectors.

### Q14. What is the difference between Retriever and Vector Database?

> The vector database stores and searches vector representations, while the Retriever provides an interface for retrieving relevant documents.

### Q15. Why convert RAG into a Tool?

> So that an Agent can dynamically decide when to use the RAG capability.

### Q16. What happens if the Retriever returns irrelevant chunks?

> The final answer may be incorrect or irrelevant. We can improve chunking, embeddings, `k`, metadata filtering, reranking, or the retrieval strategy.

---

# 28. One-Minute Interview Answer

> "In my RAG pipeline, I first load documents and split them into smaller chunks. I convert these chunks into embeddings and store them in a vector database such as Chroma. When a user asks a question, the retriever finds the most relevant chunks using semantic similarity. I provide those chunks as context along with the user's question to the LLM. The LLM then generates the final answer based on the retrieved context. In my Agent-based application, I expose this RAG pipeline as a tool so the Agent can decide when to use it."

---

# 29. Payment Project Mapping

For the **GenAI-Powered Digital Payment SQL Analyst**:

```text
Payment Documentation
        ↓
      Chunks
        ↓
    Embeddings
        ↓
      Chroma
        ↓
    Retriever
        ↓
     RAG Tool
        ↓
       Agent
```

Overall application:

```text
                         User
                           ↓
                         Agent
                           ↓
             ┌─────────────┼─────────────┐
             ↓             ↓             ↓
          SQL Tool      RAG Tool     Python Tool
             ↓             ↓             ↓
           MySQL        Chroma       Calculation
             ↓             ↓             ↓
             └─────────────┼─────────────┘
                           ↓
                          LLM
                           ↓
                      Final Answer
```

### Example

```text
"What is a pending transaction?"
```

→ **RAG Tool**

```text
"What is the failure rate of UPI transactions?"
```

→ **SQL Tool**

```text
"What is the percentage change between 4% and 5%?"
```

→ **Python/Calculator Tool**

---

# 30. Final Cheat Sheet

```text
RAG
= Retrieve + Generate

Document
→ Chunk
→ Embedding
→ Vector DB
→ Retriever
→ Relevant Context
→ Prompt
→ LLM
→ Answer

Embedding Model
= Text → Vector

Vector Database
= Store + Search Vectors

Retriever
= Query → Relevant Documents

Context
= Retrieved information given to LLM

LLM
= Context + Question → Answer

RAG Tool
= RAG capability exposed to Agent

Agent
= Decides which tool/capability to use
```

## Final Mental Model

```text
                 RAG
                  │
        ┌─────────┴─────────┐
        │                   │
    RETRIEVAL           GENERATION
        │                   │
   Documents              LLM
        ↓                   ↑
     Chunks                 │
        ↓                   │
   Embeddings               │
        ↓                   │
   Vector DB                │
        ↓                   │
    Retriever ─── Context ──┘
```
