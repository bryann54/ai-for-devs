# Chapter 02 — Calling AI APIs

> You now know what an LLM does and how to prompt it.  
> This chapter is where you write real code that talks to one.

---

## 02.1 How Every AI API Works

Every major AI API (Anthropic, OpenAI, Google) follows the same pattern:

```
YOUR CODE                           AI SERVER
    │                                   │
    │── POST /v1/messages ──────────────►│
    │   {                               │
    │     model: "claude-...",          │
    │     messages: [...],              │  Model runs inference
    │     max_tokens: 1000              │
    │   }                               │
    │                                   │
    │◄── Response ──────────────────────│
    │   {                               │
    │     content: [{                   │
    │       type: "text",               │
    │       text: "..."                 │
    │     }]                            │
    │   }                               │
```

It is just an HTTP POST with JSON in and JSON out.  
The SDKs (anthropic, openai Python packages) are just wrappers around this.

---

## 02.2 Setup

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install
pip install anthropic openai python-dotenv
```

Create a `.env` file in this folder (never commit this):
```bash
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

Create a `.gitignore`:
```
.env
venv/
__pycache__/
*.pyc
```

---

## 02.3 Your First API Call — Anthropic (Claude)

```python
# 01_hello_claude.py
import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "What is a token in the context of LLMs?"}
    ]
)

print(response.content[0].text)
```

Run it:
```bash
python 01_hello_claude.py
```

---

## 02.4 Adding a System Prompt

```python
# 02_with_system_prompt.py
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    system="""
    You are a document assistant for a legal aid app.
    Answer questions based only on documents provided.
    If the answer is not in the document, say: 
    "I couldn't find that in your documents."
    Be concise — 2-3 sentences max.
    """,
    messages=[
        {
            "role": "user",
            "content": """
            <document>
            The tenant shall not sublet the premises or any part thereof 
            without the prior written consent of the landlord. Violation 
            of this clause will result in immediate termination of the lease.
            </document>

            <question>
            Can I sublet my apartment?
            </question>
            """
        }
    ]
)

print(response.content[0].text)
```

---

## 02.5 Multi-Turn Conversation (Chat)

The model has no memory. You build the memory by sending history each time:

```python
# 03_conversation.py
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

# You manage this list — add to it after every turn
conversation_history = []

def chat(user_message: str) -> str:
    # Add user message to history
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system="You are a helpful assistant.",
        messages=conversation_history  # send full history every time
    )

    assistant_reply = response.content[0].text

    # Add assistant reply to history so next turn includes it
    conversation_history.append({
        "role": "assistant",
        "content": assistant_reply
    })

    return assistant_reply


# Simulate a conversation
print(chat("My name is James."))
print("---")
print(chat("What is my name?"))  # Model can answer because history is included
```

Output:
```
Hello James! How can I help you today?
---
Your name is James.
```

---

## 02.6 Getting Structured Output (JSON)

For real apps you need parseable output, not prose:

```python
# 04_structured_output.py
import anthropic
import json
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

document = """
This lease agreement is entered into on March 1, 2024, between 
John Smith (Tenant) and ABC Properties LLC (Landlord).
The monthly rent is $1,500, due on the first of each month.
The security deposit is $3,000.
The lease term is 12 months, ending February 28, 2025.
"""

response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    # Low temperature = consistent, deterministic output
    temperature=0,
    system="""
    You are a data extraction assistant.
    Extract information from documents and return ONLY valid JSON.
    No explanation. No markdown. Just the JSON object.
    """,
    messages=[
        {
            "role": "user",
            "content": f"""
            Extract the following from this lease document:
            - tenant_name
            - landlord_name  
            - monthly_rent (number only)
            - security_deposit (number only)
            - start_date (YYYY-MM-DD)
            - end_date (YYYY-MM-DD)

            Document:
            {document}
            """
        }
    ]
)

raw = response.content[0].text
data = json.loads(raw)  # parse the JSON

print(f"Tenant: {data['tenant_name']}")
print(f"Monthly Rent: ${data['monthly_rent']}")
print(f"Lease ends: {data['end_date']}")
```

---

## 02.7 Understanding the Response Object

```python
response = client.messages.create(...)

# The actual text
response.content[0].text

# Token usage — important for cost tracking
response.usage.input_tokens   # tokens in your prompt
response.usage.output_tokens  # tokens in the response

# Why the model stopped
response.stop_reason  
# "end_turn"    = model finished naturally
# "max_tokens"  = you hit your max_tokens limit (increase it)
# "stop_sequence" = hit a custom stop string

# Which model was used
response.model
```

---

## 02.8 Handling Errors

APIs fail. Networks fail. Rate limits happen. Always handle errors:

```python
# 05_error_handling.py
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

def ask_claude(question: str) -> str | None:
    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": question}]
        )
        return response.content[0].text

    except anthropic.AuthenticationError:
        print("Bad API key — check your .env file")
        return None

    except anthropic.RateLimitError:
        print("Rate limited — slow down requests or upgrade plan")
        return None

    except anthropic.APIConnectionError:
        print("Network error — check your connection")
        return None

    except anthropic.BadRequestError as e:
        print(f"Bad request: {e}")
        return None

result = ask_claude("Explain embeddings in one sentence.")
if result:
    print(result)
```

---

## 02.9 Streaming Responses

For long responses, stream tokens as they arrive (better UX):

```python
# 06_streaming.py
import anthropic
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

# Tokens print as they arrive, no waiting for full response
with client.messages.stream(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Summarise how RAG works in 3 paragraphs."}]
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)

print()  # newline at end
```

---

## 02.10 Cost Awareness

| Model | Input (per 1M tokens) | Output (per 1M tokens) |
|-------|-----------------------|------------------------|
| Claude Haiku 3.5 | $0.80 | $4.00 |
| Claude Sonnet 4 | $3.00 | $15.00 |
| GPT-4o mini | $0.15 | $0.60 |
| GPT-4o | $2.50 | $10.00 |

**Rule of thumb:** 1,000 tokens ≈ 750 words.  
A typical Q&A exchange (prompt + response) is roughly 500-1,500 tokens.

Always log `response.usage` in production so you can track costs.

---

## 02.11 Check Your Understanding

1. Why do you have to send the full conversation history on every API call?
2. What `stop_reason` tells you the model ran out of space before finishing?
3. You're building a feature that extracts dates from contracts. What temperature do you use?
4. What two numbers in `response.usage` determine your API cost?

---

## Next Chapter

→ [Chapter 03 — RAG](../03-rag/)

You can now call a model. But the model only knows what you tell it.  
Next we solve the core problem: making the model answer questions  
about documents it has never seen.

---

## References

- [Anthropic API Docs](https://docs.anthropic.com/en/api/getting-started)
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python)
- [OpenAI API Docs](https://platform.openai.com/docs/api-reference)
- [OpenAI Python SDK](https://github.com/openai/openai-python)
- [Anthropic Model Pricing](https://www.anthropic.com/pricing)
- [OpenAI Model Pricing](https://openai.com/pricing)
