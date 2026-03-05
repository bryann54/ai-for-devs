# Chapter 03 — RAG (Retrieval-Augmented Generation)

> This is the most important chapter for building real AI features.  
> RAG is how you make an LLM answer questions about YOUR data.

---

## 03.1 The Problem RAG Solves

Remember the question from Chapter 00:

> User: "Does my lease say I can sublet?"

If you send that directly to an LLM, it answers from general knowledge —  
not from the user's actual lease. That is useless and potentially harmful.

The model has two fundamental limitations:
1. **Knowledge cutoff** — it doesn't know about documents created after training
2. **No access to private data** — it has never seen your user's documents

RAG solves both by giving the model the relevant information at query time.

---

## 03.2 The RAG Pattern — How It Works

```
                    USER QUESTION
                         │
                         ▼
              ┌──────────────────────┐
              │   1. RETRIEVE        │
              │                      │
              │   Search your docs   │
              │   for the most       │
              │   relevant chunks    │
              └──────────┬───────────┘
                         │
                    relevant chunks
                         │
                         ▼
              ┌──────────────────────┐
              │   2. AUGMENT         │
              │                      │
              │   Build a prompt     │
              │   that includes the  │
              │   chunks + question  │
              └──────────┬───────────┘
                         │
                    augmented prompt
                         │
                         ▼
              ┌──────────────────────┐
              │   3. GENERATE        │
              │                      │
              │   LLM answers based  │
              │   on the chunks,     │
              │   not memory         │
              └──────────────────────┘
```

The name comes from the three steps: **R**etrieve → **A**ugment → **G**enerate.

---

## 03.3 A Concrete Walkthrough

### User uploads a lease document. User asks: "Can I have a pet?"

**Step 1 — Retrieve**
```
Search the lease document for text related to "pet"
→ Found: "No animals of any kind shall be kept on the premises 
   without written consent from the landlord. A pet deposit of 
   $500 is required for approved pets."
```

**Step 2 — Augment (build the prompt)**
```
System: Answer only based on the document provided.

Document excerpt:
"No animals of any kind shall be kept on the premises 
 without written consent from the landlord. A pet deposit of 
 $500 is required for approved pets."

Question: Can I have a pet?
```

**Step 3 — Generate**
```
LLM: According to your lease, you can have a pet but only with 
written consent from your landlord. A $500 pet deposit is also 
required for any approved pets.
```

The model answered using the actual document, not general knowledge.

---

## 03.4 Naive RAG — Start Here

The simplest version: load the whole document into the prompt.

```python
# 01_naive_rag.py
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

def load_document(filepath: str) -> str:
    with open(filepath, "r") as f:
        return f.read()

def answer_question(document: str, question: str) -> str:
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        temperature=0,
        system="""
        You are a document assistant.
        Answer questions based ONLY on the document provided.
        If the answer is not in the document, say exactly:
        "I couldn't find that information in your document."
        Quote the relevant section when you answer.
        """,
        messages=[
            {
                "role": "user",
                "content": f"""
<document>
{document}
</document>

<question>
{question}
</question>
                """
            }
        ]
    )
    return response.content[0].text


# Try it
doc = load_document("sample_lease.txt")
questions = [
    "Can I have a pet?",
    "What is the monthly rent?",
    "Can I sublet the apartment?",
    "What happens if I pay rent late?",
]

for q in questions:
    print(f"Q: {q}")
    print(f"A: {answer_question(doc, q)}")
    print()
```

---

## 03.5 The Limit of Naive RAG

Naive RAG works for small documents. It breaks for large ones.

**Why:** Context windows are limited. A large legal case might be 500 pages.  
That is far too much text to fit in one prompt — and even if it did fit,  
it would be expensive and slow.

**The solution:** Don't send the whole document. Send only the relevant parts.

This is where **chunking** and **vector search** come in.

---

## 03.6 Chunking — Breaking Documents Into Pieces

```python
# 02_chunking.py

def chunk_document(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks.
    
    chunk_size: target characters per chunk
    overlap: characters shared between consecutive chunks
    
    Why overlap? So that a sentence split across two chunks
    appears in full in at least one of them.
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # Don't cut in the middle of a word — find the last space
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move forward but with overlap
        start = end - overlap

    return chunks


# Example
sample_text = """
This lease agreement is entered into between John Smith (Tenant) 
and ABC Properties LLC (Landlord) for the premises at 123 Main St.

RENT: The monthly rent is $1,500 due on the first of each month. 
A late fee of $50 applies after the 5th of each month.

PETS: No animals of any kind shall be kept on the premises without 
written consent from the landlord. A pet deposit of $500 is required.

SUBLETTING: Tenant shall not sublet the premises without prior 
written consent. Violation results in immediate lease termination.
"""

chunks = chunk_document(sample_text, chunk_size=200, overlap=30)

for i, chunk in enumerate(chunks):
    print(f"--- Chunk {i+1} ---")
    print(chunk)
    print()
```

---

## 03.7 Retrieval Without Vectors — Keyword Search

Before learning vector search (Chapter 04), here's simple keyword-based retrieval:

```python
# 03_keyword_retrieval.py
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()


def chunk_document(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
    return chunks


def keyword_retrieve(chunks: list[str], question: str, top_k: int = 3) -> list[str]:
    """
    Simple retrieval: score chunks by how many question words they contain.
    Not semantic — just keyword overlap. Good enough to demonstrate the concept.
    """
    question_words = set(question.lower().split())
    # Remove common words that aren't useful for search
    stop_words = {"the", "a", "an", "is", "are", "was", "what", "how", "do", "i", "my", "can"}
    question_words -= stop_words

    scored = []
    for chunk in chunks:
        chunk_lower = chunk.lower()
        score = sum(1 for word in question_words if word in chunk_lower)
        scored.append((score, chunk))

    # Sort by score descending, return top_k
    scored.sort(reverse=True, key=lambda x: x[0])
    return [chunk for _, chunk in scored[:top_k]]


def rag_answer(document: str, question: str) -> str:
    chunks = chunk_document(document)
    relevant_chunks = keyword_retrieve(chunks, question)

    # Build context from retrieved chunks
    context = "\n\n---\n\n".join(relevant_chunks)

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        temperature=0,
        system="""
        You are a document assistant.
        Answer questions based ONLY on the provided document excerpts.
        If the answer is not present, say: "I couldn't find that in your document."
        """,
        messages=[
            {
                "role": "user",
                "content": f"""
<document_excerpts>
{context}
</document_excerpts>

<question>
{question}
</question>
                """
            }
        ]
    )
    return response.content[0].text


# Try it
document = open("sample_lease.txt").read()

questions = [
    "What is the monthly rent?",
    "Can I have a pet?",
    "What is the late fee?",
]

for q in questions:
    print(f"Q: {q}")
    print(f"A: {rag_answer(document, q)}")
    print()
```

---

## 03.8 The Weakness of Keyword Search

Keyword search fails when the user's words don't match the document's words:

```
User asks:   "Can I bring my dog?"
Document:    "No animals shall be kept on the premises"

Keyword search: "dog" not in document → retrieves wrong chunks → bad answer
```

The word "dog" and the word "animals" are semantically the same here —  
but keyword search doesn't know that. It only matches exact words.

This is the problem that **vector embeddings** solve.  
When you convert text to vectors, "dog" and "animals" end up close together  
in vector space because they appear in similar contexts across training data.

→ [Chapter 04 — Vector Databases](../04-vector-databases/)

---

## 03.9 Check Your Understanding

1. What are the three steps in RAG and what does each one do?
2. Why can't you just send the whole document to the LLM for every question?
3. What is a chunk and why do we use overlap between chunks?
4. A user asks "Is my dog allowed?" and the lease says "No animals permitted". Why would keyword search fail here?

---

## Sample Files

- `sample_lease.txt` — a realistic lease document to test with
- `01_naive_rag.py` — full document in prompt
- `02_chunking.py` — breaking documents into pieces
- `03_keyword_retrieval.py` — RAG with keyword search

---

## Next Chapter

→ [Chapter 04 — Vector Databases](../04-vector-databases/)

---

## References

- [RAG Paper — Lewis et al. 2020](https://arxiv.org/abs/2005.11401) — original RAG research
- [Anthropic — Embeddings Guide](https://docs.anthropic.com/en/docs/build-with-claude/embeddings)
- [Chunking Strategies](https://www.pinecone.io/learn/chunking-strategies/) — Pinecone's practical guide
