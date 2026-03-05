# Chapter 06 — Real World Projects

> Everything you've learned, applied to features you can actually ship.  
> Each project is self-contained and production-aware.

---

## Project 01 — Document Q&A API (FastAPI + RAG)

A REST API that accepts document uploads and answers questions about them.  
This is what you'd build as the backend for a mobile app like LegalDefender.

```
POST /documents          — upload and index a document
POST /documents/{id}/ask — ask a question about a document
GET  /documents          — list indexed documents
DELETE /documents/{id}   — remove a document
```

```python
# project_01_document_api/main.py
import uuid
import anthropic
import openai
import numpy as np
from fastapi import FastAPI, UploadFile, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Document Q&A API")
oai = openai.OpenAI()
claude = anthropic.Anthropic()

# In-memory store — replace with Chroma/Pinecone for production
document_store: dict[str, dict] = {}  # doc_id → {chunks, embeddings, metadata}


# ── Helpers ──────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    r = oai.embeddings.create(model="text-embedding-3-small", input=text)
    return r.data[0].embedding

def cosine_similarity(a, b) -> float:
    va, vb = np.array(a), np.array(b)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))

def chunk_text(text: str, size: int = 400, overlap: int = 50) -> list[str]:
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

def retrieve(doc_id: str, question: str, top_k: int = 3) -> list[str]:
    doc = document_store[doc_id]
    q_emb = get_embedding(question)
    scored = sorted(
        [(cosine_similarity(q_emb, emb), chunk)
         for emb, chunk in zip(doc["embeddings"], doc["chunks"])],
        reverse=True
    )
    return [chunk for _, chunk in scored[:top_k]]


# ── Routes ───────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str
    doc_id: str

class DocumentResponse(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int


@app.post("/documents", response_model=DocumentResponse)
async def upload_document(file: UploadFile):
    """Upload and index a document."""
    content = await file.read()
    text = content.decode("utf-8", errors="ignore")

    if not text.strip():
        raise HTTPException(400, "Document is empty or unreadable")

    doc_id = str(uuid.uuid4())
    chunks = chunk_text(text)
    embeddings = [get_embedding(chunk) for chunk in chunks]

    document_store[doc_id] = {
        "filename": file.filename,
        "chunks": chunks,
        "embeddings": embeddings,
    }

    return DocumentResponse(
        doc_id=doc_id,
        filename=file.filename,
        chunk_count=len(chunks)
    )


@app.post("/documents/{doc_id}/ask", response_model=AskResponse)
async def ask_question(doc_id: str, body: AskRequest):
    """Ask a question about a specific document."""
    if doc_id not in document_store:
        raise HTTPException(404, "Document not found")

    relevant_chunks = retrieve(doc_id, body.question)
    context = "\n\n---\n\n".join(relevant_chunks)

    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        temperature=0,
        system="""
        You are a document assistant.
        Answer based ONLY on the provided document excerpts.
        If the answer is not present, say: "I couldn't find that in your document."
        Be concise and quote relevant sections when possible.
        """,
        messages=[{
            "role": "user",
            "content": f"<excerpts>\n{context}\n</excerpts>\n\n<question>{body.question}</question>"
        }]
    )

    return AskResponse(
        answer=response.content[0].text,
        doc_id=doc_id
    )


@app.get("/documents")
async def list_documents():
    """List all indexed documents."""
    return [
        {"doc_id": doc_id, "filename": data["filename"], "chunks": len(data["chunks"])}
        for doc_id, data in document_store.items()
    ]


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Remove a document from the index."""
    if doc_id not in document_store:
        raise HTTPException(404, "Document not found")
    del document_store[doc_id]
    return {"message": f"Document {doc_id} deleted"}


# Run with: uvicorn main:app --reload
```

### Test It

```bash
# Upload a document
curl -X POST http://localhost:8000/documents \
  -F "file=@../03-rag/sample_lease.txt"

# Ask a question (use the doc_id from the upload response)
curl -X POST http://localhost:8000/documents/YOUR_DOC_ID/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Can I bring my dog?"}'
```

---

## Project 02 — Chat with Your Documents (Streaming)

A terminal chat interface with memory — the model remembers context across turns:

```python
# project_02_document_chat.py
import anthropic
import openai
import numpy as np
from dotenv import load_dotenv

load_dotenv()
claude = anthropic.Anthropic()
oai = openai.OpenAI()

# ── RAG helpers (same as before) ──────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    r = oai.embeddings.create(model="text-embedding-3-small", input=text)
    return r.data[0].embedding

def cosine_similarity(a, b) -> float:
    va, vb = np.array(a), np.array(b)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))

def chunk_text(text: str, size: int = 400, overlap: int = 50) -> list[str]:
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

def retrieve(chunks, embeddings, question: str, top_k: int = 3) -> list[str]:
    q_emb = get_embedding(question)
    scored = sorted(
        [(cosine_similarity(q_emb, e), c) for e, c in zip(embeddings, chunks)],
        reverse=True
    )
    return [c for _, c in scored[:top_k]]


# ── Chat ──────────────────────────────────────────────────────────────────────

def run_chat(document_path: str):
    print(f"Indexing {document_path}...")
    with open(document_path) as f:
        text = f.read()

    chunks = chunk_text(text)
    embeddings = [get_embedding(c) for c in chunks]
    print(f"✓ Ready. {len(chunks)} chunks indexed.\n")
    print("Ask questions about your document. Type 'quit' to exit.\n")

    conversation_history = []

    SYSTEM = """
    You are a document assistant. The user is asking questions about their document.
    Relevant excerpts from the document will be provided with each question.
    Answer based ONLY on those excerpts and the conversation history.
    If the answer is not in the excerpts, say so.
    """

    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        # Retrieve relevant context for this question
        relevant = retrieve(chunks, embeddings, question)
        context = "\n\n---\n\n".join(relevant)

        # Build user message with injected context
        user_message = f"""
<document_excerpts>
{context}
</document_excerpts>

<question>{question}</question>
        """

        conversation_history.append({"role": "user", "content": user_message})

        print("Assistant: ", end="", flush=True)

        # Stream the response
        full_response = ""
        with claude.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=SYSTEM,
            messages=conversation_history
        ) as stream:
            for token in stream.text_stream:
                print(token, end="", flush=True)
                full_response += token

        print("\n")
        conversation_history.append({"role": "assistant", "content": full_response})


if __name__ == "__main__":
    run_chat("../03-rag/sample_lease.txt")
```

---

## Project 03 — Document Classifier

Automatically classify uploaded documents by type:

```python
# project_03_classifier.py
import anthropic
import json
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

DOCUMENT_TYPES = [
    "lease_agreement",
    "employment_contract",
    "immigration_document",
    "insurance_policy",
    "court_filing",
    "medical_record",
    "financial_statement",
    "unknown",
]

def classify_document(text: str) -> dict:
    """
    Classify a document and extract key metadata.
    Returns structured JSON.
    """
    # Take first 2000 chars — enough for classification, saves tokens
    excerpt = text[:2000]

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        temperature=0,
        system=f"""
        You are a document classification assistant.
        Classify documents and extract key information.
        Return ONLY valid JSON. No explanation. No markdown.
        
        Valid document types: {', '.join(DOCUMENT_TYPES)}
        """,
        messages=[{
            "role": "user",
            "content": f"""
Classify this document and extract:
- document_type (from the valid types list)
- confidence (high / medium / low)
- parties_involved (list of names/organizations mentioned)
- key_dates (list of dates found, in YYYY-MM-DD format)
- summary (one sentence)

Document excerpt:
{excerpt}
            """
        }]
    )

    return json.loads(response.content[0].text)


if __name__ == "__main__":
    test_documents = [
        ("../03-rag/sample_lease.txt", "Should be: lease_agreement"),
    ]

    for path, expected in test_documents:
        with open(path) as f:
            text = f.read()

        print(f"Document: {path}")
        print(f"Expected: {expected}")
        result = classify_document(text)
        print(f"Result:   {json.dumps(result, indent=2)}")
        print()
```

---

## Project 04 — Putting It Together: Full Feature Design

This is how you'd design the AI feature in a real mobile app backend:

```
USER FLOW
─────────
1. User uploads passport photo → POST /documents
   → Extract text with OCR (pytesseract or cloud OCR)
   → Classify document type
   → Chunk and embed
   → Store in vector DB with user_id metadata
   → Return document_id

2. User asks "Does my passport expire soon?" → POST /chat
   → Embed the question
   → Retrieve relevant chunks from THIS user's documents only
   → Build prompt with context
   → Stream response back to mobile app

ARCHITECTURE
────────────
Mobile App (Flutter)
    │
    ▼
Backend API (FastAPI / Django)
    │
    ├── Document Service
    │   ├── OCR (extract text from images/PDFs)
    │   ├── Classifier (document type detection)
    │   └── Indexer (chunk → embed → store)
    │
    ├── Vector Store (Chroma local / Pinecone cloud)
    │   └── Partitioned by user_id
    │
    └── Chat Service
        ├── Retriever (semantic search per user)
        └── Generator (Claude API with streaming)

SECURITY NOTES
──────────────
- Always filter vector search by user_id — never cross-contaminate
- Never log document contents (PII)
- Set max document size (prevent abuse)
- Rate limit the /ask endpoint
- Consider encrypting stored chunks at rest
```

---

## What to Build Next

Now that you have the full foundation:

| Project Idea | Skills Used |
|-------------|-------------|
| Legal document summariser | RAG + structured output |
| Contract diff tool (compare two docs) | Multi-doc RAG |
| Auto-fill form from documents | Data extraction + JSON output |
| Document expiry reminder system | Classification + date extraction |
| Multilingual document Q&A | Translation + RAG |
| Voice Q&A about documents | Speech-to-text + RAG + text-to-speech |

---

## Congratulations

You've gone from "what is a token" to building a full RAG-powered document API.

**What you can now do:**
- Explain what an LLM is and what it can't do
- Write reliable, structured prompts
- Call AI APIs from real code
- Build RAG systems that answer questions from private data
- Use vector embeddings for semantic search
- Use LangChain/LlamaIndex to ship faster
- Design production AI features

---

## References

- [FastAPI Docs](https://fastapi.tiangolo.com)
- [Production RAG — Patterns and Anti-patterns](https://www.pinecone.io/learn/rag/)
- [Anthropic — Building with Claude](https://docs.anthropic.com/en/docs/build-with-claude)
- [LlamaIndex Production Guide](https://docs.llamaindex.ai/en/stable/optimizing/production_rag/)
