# Chapter 05 — LangChain & LlamaIndex

> You've built RAG from scratch. You understand every piece.  
> Now use frameworks that handle the boilerplate so you can ship faster.

---

## 05.1 Why Frameworks Exist

In Chapters 03 and 04 you wrote:
- Chunking logic
- Embedding API calls
- Vector similarity search
- Prompt construction
- LLM API calls

Every RAG application needs all of this. Frameworks package it up.

| Framework | Best For |
|-----------|----------|
| **LangChain** | General purpose, large ecosystem, lots of integrations |
| **LlamaIndex** | Document Q&A specifically, simpler RAG setup |

Both do the same job. LlamaIndex has a cleaner API for document Q&A.  
LangChain has more integrations (databases, tools, agents).

**Important:** Now that you've built RAG from scratch, frameworks won't be magic —  
you'll understand what they're doing under the hood.

---

## 05.2 LlamaIndex — Document Q&A in 20 Lines

```python
# 01_llamaindex_basic.py
from llama_index.core import VectorStoreIndex, Document
from llama_index.core import Settings
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.openai import OpenAIEmbedding
from dotenv import load_dotenv

load_dotenv()

# Configure which models to use
Settings.llm = Anthropic(model="claude-sonnet-4-6")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

# Load document
with open("../03-rag/sample_lease.txt") as f:
    text = f.read()

# Index it — handles chunking, embedding, and storage automatically
index = VectorStoreIndex.from_documents([Document(text=text)])

# Create a query engine
query_engine = index.as_query_engine()

# Ask questions
response = query_engine.query("Can I bring my dog?")
print(response)
```

Compare this to the 80+ lines in Chapter 04. The framework handles:
- Chunking the document
- Calling the embedding API
- Storing vectors
- Retrieving relevant chunks at query time
- Building the prompt
- Calling the LLM
- Returning the response

---

## 05.3 LlamaIndex — With Source Citations

```python
# 02_llamaindex_with_sources.py
from llama_index.core import VectorStoreIndex, Document
from llama_index.core import Settings
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.openai import OpenAIEmbedding
from dotenv import load_dotenv

load_dotenv()

Settings.llm = Anthropic(model="claude-sonnet-4-6")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

with open("../03-rag/sample_lease.txt") as f:
    text = f.read()

index = VectorStoreIndex.from_documents([
    Document(text=text, metadata={"filename": "lease_john_smith.txt"})
])

# response_mode="compact" returns answer + source nodes
query_engine = index.as_query_engine(response_mode="compact", similarity_top_k=3)

questions = [
    "Can I bring my dog?",
    "What is the monthly rent?",
    "Can I smoke inside?",
]

for question in questions:
    print(f"Q: {question}")
    response = query_engine.query(question)
    print(f"A: {response}")
    print(f"\nSource excerpts used:")
    for node in response.source_nodes:
        print(f"  Score: {node.score:.3f}")
        print(f"  Text:  {node.text[:100]}...")
    print()
```

---

## 05.4 LangChain — More Control, More Integrations

LangChain gives you explicit control over each step:

```python
# 03_langchain_rag.py
from langchain_anthropic import ChatAnthropic
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# Models
llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Load and chunk document
with open("../03-rag/sample_lease.txt") as f:
    text = f.read()

# LangChain's splitter respects sentence boundaries better than naive char split
splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " "]  # tries these in order
)
chunks = splitter.create_documents([text])

# Build vector store
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Build RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

# Ask questions
result = qa_chain.invoke({"query": "Can I bring my dog?"})
print("Answer:", result["result"])
print("\nSources:")
for doc in result["source_documents"]:
    print(f"  {doc.page_content[:100]}...")
```

---

## 05.5 Persistent Storage — Documents Survive Restarts

```python
# 04_persistent_index.py
"""
Index once, query many times.
The index is saved to disk and reloaded on subsequent runs.
"""
import os
from llama_index.core import (
    VectorStoreIndex,
    Document,
    StorageContext,
    load_index_from_storage,
    Settings,
)
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.openai import OpenAIEmbedding
from dotenv import load_dotenv

load_dotenv()

Settings.llm = Anthropic(model="claude-sonnet-4-6")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

INDEX_DIR = "./saved_index"

def get_or_create_index(document_path: str) -> VectorStoreIndex:
    if os.path.exists(INDEX_DIR):
        print("Loading existing index from disk...")
        storage = StorageContext.from_defaults(persist_dir=INDEX_DIR)
        return load_index_from_storage(storage)
    else:
        print("Creating new index...")
        with open(document_path) as f:
            text = f.read()
        index = VectorStoreIndex.from_documents([Document(text=text)])
        index.storage_context.persist(persist_dir=INDEX_DIR)
        print(f"Index saved to {INDEX_DIR}")
        return index


index = get_or_create_index("../03-rag/sample_lease.txt")
engine = index.as_query_engine()

# Run this script twice — second run loads from disk, no embedding API calls
print(engine.query("What is the security deposit?"))
```

---

## 05.6 Multi-Document RAG

Real apps have multiple documents per user:

```python
# 05_multi_document.py
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.openai import OpenAIEmbedding
from dotenv import load_dotenv

load_dotenv()
Settings.llm = Anthropic(model="claude-sonnet-4-6")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

# Simulate multiple user documents
documents = [
    Document(
        text=open("../03-rag/sample_lease.txt").read(),
        metadata={"doc_type": "lease", "doc_id": "lease_001", "tenant": "john_smith"}
    ),
    Document(
        text="""
        EMPLOYMENT AGREEMENT
        Employee: John Smith
        Employer: Tech Corp LLC
        Start Date: January 15, 2024
        Annual Salary: $95,000
        Position: Senior Software Developer
        Notice Period: 30 days written notice required for resignation.
        """,
        metadata={"doc_type": "employment", "doc_id": "emp_001", "tenant": "john_smith"}
    ),
]

index = VectorStoreIndex.from_documents(documents)

# Query across all documents
engine = index.as_query_engine(similarity_top_k=3)

questions = [
    "What is my monthly rent?",                    # from lease
    "What is my annual salary?",                   # from employment contract
    "How much notice do I need to give to move?",  # could be from either
]

for q in questions:
    print(f"Q: {q}")
    response = engine.query(q)
    print(f"A: {response}")
    # Show which doc the answer came from
    for node in response.source_nodes:
        print(f"   [from: {node.metadata.get('doc_type', 'unknown')}]")
    print()
```

---

## 05.7 LangChain vs LlamaIndex — When to Use Which

| Situation | Use |
|-----------|-----|
| Building document Q&A quickly | **LlamaIndex** — cleaner API for this use case |
| Need custom retrieval logic | **LangChain** — more explicit control |
| Connecting to many data sources | **LangChain** — huge integrations library |
| Building agents (AI that takes actions) | **LangChain** — better agent tooling |
| You want to understand what's happening | **Build from scratch** (you did — Chapters 03-04) |

---

## 05.8 Check Your Understanding

1. What is the framework actually doing when you call `VectorStoreIndex.from_documents()`?
2. Why does the persistent index (05.5) not call the embedding API on the second run?
3. If you were building a feature where the AI can search the web AND your documents, which framework would you lean toward and why?

---

## Next Chapter

→ [Chapter 06 — Real World Projects](../06-real-world-projects/)

---

## References

- [LlamaIndex Docs](https://docs.llamaindex.ai)
- [LangChain Docs](https://python.langchain.com/docs/get_started/introduction)
- [LangChain vs LlamaIndex comparison](https://www.pinecone.io/learn/langchain-vs-llamaindex/)
