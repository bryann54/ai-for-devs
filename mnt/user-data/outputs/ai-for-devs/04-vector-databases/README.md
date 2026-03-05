# Chapter 04 — Embeddings & Vector Databases

> This chapter explains the technology that makes semantic search possible.  
> After this, "dog" and "animals" will mean the same thing to your search.

---

## 04.1 What Is an Embedding?

An embedding is a list of numbers (a vector) that represents the *meaning* of text.

```python
"I love dogs"   → [0.23, -0.81, 0.44, 0.12, ..., -0.33]  # 1536 numbers
"I love cats"   → [0.21, -0.79, 0.41, 0.15, ..., -0.30]  # similar numbers
"Stock market"  → [0.89,  0.12, -0.67, 0.55, ...,  0.71]  # very different numbers
```

The key insight:

> **Text with similar meaning produces similar vectors.**  
> Text with different meaning produces different vectors.

"I love dogs" and "I love cats" are about pets → their vectors are close together.  
"Stock market" is about finance → its vector is far away.

This is how we make "Can I bring my dog?" match "No animals permitted" —  
both are semantically related to the topic of keeping animals.

---

## 04.2 How Embeddings Are Created

An embedding model (separate from the LLM) converts text to vectors.

```
TEXT                        EMBEDDING MODEL              VECTOR
"No animals permitted"  →   [Voyage / OpenAI]   →   [0.23, -0.81, ..., 0.44]
                                                        1024 or 1536 numbers
```

You don't train this model. You call an API:

```python
import anthropic

client = anthropic.Anthropic()

response = client.messages.create(...)  # LLM for generating text
# vs
response = client.embeddings  # NOT THIS — Anthropic uses Voyage for embeddings
```

Anthropic recommends **Voyage AI** for embeddings when using Claude.  
OpenAI has its own embedding models (`text-embedding-3-small`).

---

## 04.3 Similarity — How We Compare Vectors

Once you have vectors, you measure similarity using **cosine similarity**:

```
Cosine similarity of 1.0  = identical meaning
Cosine similarity of 0.9  = very similar
Cosine similarity of 0.5  = somewhat related
Cosine similarity of 0.0  = completely unrelated
Cosine similarity of -1.0 = opposite meaning
```

```python
import numpy as np

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# Example
similarity = cosine_similarity(embedding_of_question, embedding_of_chunk)
# If similarity > 0.8, the chunk is probably relevant
```

---

## 04.4 The Vector Search Flow

```
INDEXING (done once when document is uploaded)
─────────────────────────────────────────────
Document → Chunk into pieces → Embed each chunk → Store vectors in DB

          "No animals permitted"  → [0.23, -0.81, ..., 0.44]
          "Rent is $1,500/month"  → [0.89,  0.12, ..., -0.67]
          "Quiet hours 10pm-8am"  → [-0.12, 0.55, ..., 0.33]


QUERYING (done each time user asks a question)
─────────────────────────────────────────────
Question → Embed the question → Find most similar vectors → Return those chunks

          "Can I bring my dog?"   → [0.20, -0.77, ..., 0.41]
          
          Compare to all stored vectors:
          "No animals permitted"  similarity: 0.89  ✓ RELEVANT
          "Rent is $1,500/month"  similarity: 0.12  ✗ not relevant
          "Quiet hours 10pm-8am"  similarity: 0.08  ✗ not relevant
          
          → Return "No animals permitted" chunk to the LLM
```

---

## 04.5 In-Memory Vector Search (No Database)

Start here — no external services needed:

```python
# 01_embeddings_intro.py
# Uses OpenAI embeddings (free tier available)
import openai
import numpy as np
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

def get_embedding(text: str) -> list[float]:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))

# Embed some lease clauses
clauses = [
    "No animals of any kind shall be kept on the premises without consent.",
    "The monthly rent is $1,500 due on the first of each month.",
    "Tenant shall not sublet without prior written consent of the landlord.",
    "Quiet hours are from 10pm to 8am on weekdays.",
    "A late fee of $75 applies after the 5th of the month.",
]

print("Embedding clauses...")
clause_embeddings = [(clause, get_embedding(clause)) for clause in clauses]

# Now embed a question and find the most similar clause
question = "Can I bring my dog?"
print(f"\nQuestion: {question}")
question_embedding = get_embedding(question)

# Score each clause
results = []
for clause, embedding in clause_embeddings:
    score = cosine_similarity(question_embedding, embedding)
    results.append((score, clause))

results.sort(reverse=True)

print("\nMost similar clauses:")
for score, clause in results:
    print(f"  {score:.3f} | {clause[:60]}...")
```

---

## 04.6 Full Semantic RAG Pipeline

Combining everything: embed chunks, store in memory, retrieve semantically:

```python
# 02_semantic_rag.py
import openai
import anthropic
import numpy as np
from dotenv import load_dotenv

load_dotenv()
oai = openai.OpenAI()
claude = anthropic.Anthropic()


def get_embedding(text: str) -> list[float]:
    r = oai.embeddings.create(model="text-embedding-3-small", input=text)
    return r.data[0].embedding

def cosine_similarity(a, b) -> float:
    va, vb = np.array(a), np.array(b)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))

def chunk_document(text: str, size: int = 400, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        if end < len(text):
            ls = text.rfind(" ", start, end)
            if ls > start:
                end = ls
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
    return chunks


class SemanticDocumentQA:
    def __init__(self, document: str):
        print("Indexing document...")
        self.chunks = chunk_document(document)
        self.embeddings = []
        for i, chunk in enumerate(self.chunks):
            print(f"  Embedding chunk {i+1}/{len(self.chunks)}...")
            self.embeddings.append(get_embedding(chunk))
        print(f"Done. {len(self.chunks)} chunks indexed.\n")

    def retrieve(self, question: str, top_k: int = 3) -> list[str]:
        q_embedding = get_embedding(question)
        scores = [
            (cosine_similarity(q_embedding, emb), chunk)
            for emb, chunk in zip(self.embeddings, self.chunks)
        ]
        scores.sort(reverse=True)
        return [chunk for _, chunk in scores[:top_k]]

    def answer(self, question: str) -> str:
        relevant = self.retrieve(question)
        context = "\n\n---\n\n".join(relevant)

        response = claude.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            temperature=0,
            system="""
            You are a document assistant.
            Answer based ONLY on the provided excerpts.
            If the answer is not there, say so clearly.
            """,
            messages=[{
                "role": "user",
                "content": f"""
<document_excerpts>
{context}
</document_excerpts>

<question>{question}</question>
                """
            }]
        )
        return response.content[0].text


if __name__ == "__main__":
    with open("../03-rag/sample_lease.txt") as f:
        document = f.read()

    qa = SemanticDocumentQA(document)

    # These all work now — including semantic matches
    questions = [
        "Can I bring my dog?",        # "dog" not in doc but "animals" is — ✓ works
        "Am I allowed to have a cat?", # same — ✓ works
        "What is the monthly rent?",   # direct keyword — ✓ works
        "What time do I need to be quiet?",  # semantic — ✓ works
    ]

    for q in questions:
        print(f"Q: {q}")
        print(f"A: {qa.answer(q)}")
        print()
```

---

## 04.7 Vector Databases — When You Need One

In-memory vectors work for small demos. For production you need a vector DB.

| You Need a Vector DB When... | In-Memory Is Fine When... |
|------------------------------|--------------------------|
| Documents > a few MB | Single document Q&A |
| Multiple users, many documents | Prototyping / demos |
| Vectors must persist after restart | Small fixed dataset |
| Need filtering (by user, by date, etc.) | Learning the concept |

### Popular Options

| Database | Best For | Free Tier |
|----------|----------|-----------|
| **Pinecone** | Managed, production-ready, easiest setup | Yes |
| **Weaviate** | Open source, self-hostable | Yes |
| **Chroma** | Local development, Python-native | Yes (local) |
| **pgvector** | Already using PostgreSQL | Yes |
| **Qdrant** | Open source, high performance | Yes |

---

## 04.8 Chroma — Local Vector Database

Chroma runs locally, no signup required. Perfect for development:

```python
# 03_chroma_rag.py
import chromadb
import openai
import anthropic
from dotenv import load_dotenv

load_dotenv()
oai = openai.OpenAI()
claude = anthropic.Anthropic()

# In-memory Chroma (use chromadb.PersistentClient("./db") for disk persistence)
chroma = chromadb.Client()
collection = chroma.create_collection("documents")


def get_embedding(text: str) -> list[float]:
    r = oai.embeddings.create(model="text-embedding-3-small", input=text)
    return r.data[0].embedding

def chunk_document(text: str, size: int = 400, overlap: int = 50) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        if end < len(text):
            ls = text.rfind(" ", start, end)
            if ls > start: end = ls
        chunk = text[start:end].strip()
        if chunk: chunks.append(chunk)
        start = end - overlap
    return chunks


def index_document(doc_id: str, text: str, metadata: dict = {}):
    """Add a document to the vector store."""
    chunks = chunk_document(text)
    embeddings = [get_embedding(chunk) for chunk in chunks]
    ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{**metadata, "doc_id": doc_id} for _ in chunks]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas
    )
    print(f"Indexed {len(chunks)} chunks for {doc_id}")


def query(question: str, doc_id: str = None, top_k: int = 3) -> str:
    q_embedding = get_embedding(question)

    where = {"doc_id": doc_id} if doc_id else None
    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=top_k,
        where=where
    )

    relevant_chunks = results["documents"][0]
    context = "\n\n---\n\n".join(relevant_chunks)

    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        temperature=0,
        system="Answer based ONLY on the provided excerpts. If not there, say so.",
        messages=[{
            "role": "user",
            "content": f"<excerpts>\n{context}\n</excerpts>\n\n<question>{question}</question>"
        }]
    )
    return response.content[0].text


if __name__ == "__main__":
    # Index documents
    with open("../03-rag/sample_lease.txt") as f:
        index_document("lease_john_smith", f.read(), {"type": "lease", "tenant": "john_smith"})

    # Query — filtered to a specific document
    questions = [
        "Can I bring my dog?",
        "What is the monthly rent?",
        "Who is responsible for electricity?",
    ]

    for q in questions:
        print(f"Q: {q}")
        print(f"A: {query(q, doc_id='lease_john_smith')}")
        print()
```

---

## 04.9 Check Your Understanding

1. What makes vector search better than keyword search for a question like "Can I bring my dog?"
2. What does a cosine similarity score of 0.9 mean?
3. What two steps happen at "index time" vs "query time"?
4. When would you use Chroma vs Pinecone?

---

## Next Chapter

→ [Chapter 05 — LangChain & LlamaIndex](../05-langchain/)

You've built RAG from scratch. Now we use frameworks that handle all of this  
boilerplate — so you can focus on the features, not the plumbing.

---

## References

- [What Are Embeddings? — OpenAI](https://platform.openai.com/docs/guides/embeddings)
- [Voyage AI — Anthropic's Recommended Embeddings](https://docs.voyageai.com)
- [Chroma Docs](https://docs.trychroma.com)
- [Pinecone — Vector Database Basics](https://www.pinecone.io/learn/vector-database/)
- [Cosine Similarity Explained](https://www.pinecone.io/learn/cosine-similarity/)
