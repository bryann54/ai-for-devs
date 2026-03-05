# Chapter 01 — Prompt Engineering

> Prompting is not a soft skill. It is programming in natural language.  
> Done right, it produces consistent, structured, reliable output.

---

## 01.1 The Three Parts of Every Prompt

Every prompt sent to an LLM has (or should have) three parts:

```
┌─────────────────────────────────────────────────┐
│  SYSTEM PROMPT                                  │
│  Who the model is. What it can and can't do.    │
│  Tone, format, constraints. Set once.           │
├─────────────────────────────────────────────────┤
│  CONVERSATION HISTORY                           │
│  All previous messages (you send this manually) │
├─────────────────────────────────────────────────┤
│  USER MESSAGE                                   │
│  The current question or instruction            │
└─────────────────────────────────────────────────┘
```

Most beginners skip the system prompt entirely. Don't.  
It is where you shape the model's behaviour for your entire use case.

---

## 01.2 System Prompt — The Foundation

A weak system prompt:
```
You are a helpful assistant.
```

A strong system prompt for a legal document app:
```
You are a legal document assistant for the LegalDefender app.

Your job:
- Answer questions about documents the user has uploaded
- Be precise and cite specific clauses when possible
- If the answer is not in the provided documents, say so clearly
- Never give general legal advice — only summarise what the document says
- Always respond in plain English, not legal jargon

You will receive document excerpts tagged as <document> in each message.
Base your answers only on those excerpts.
```

Notice the difference:
- It defines a **role** (not just "assistant")
- It defines **what to do** and **what not to do**
- It tells the model **what format the data arrives in**
- It handles the hallucination risk explicitly ("if not in documents, say so")

---

## 01.3 The Core Techniques

### 1. Be Specific About Output Format

Vague:
```
Summarise this document.
```

Specific:
```
Summarise this document in exactly 3 bullet points.
Each bullet must be one sentence.
Do not include any introduction or conclusion.
```

LLMs will match the format you describe. Use this to get JSON, markdown tables,  
numbered lists, or any structure your code needs to parse.

---

### 2. Use Examples (Few-Shot Prompting)

One of the most powerful techniques. Show the model what you want:

```
Extract the key dates from legal documents. 

Example input:
"The lease commences on January 1, 2024 and expires on December 31, 2024."

Example output:
{
  "start_date": "2024-01-01",
  "end_date": "2024-12-31"
}

Now extract dates from this document:
[document text here]
```

The model learns your exact format from the example.  
Two or three examples is usually enough. This is called **few-shot prompting**.

---

### 3. Chain of Thought — Make It Reason Step by Step

For complex tasks, tell the model to show its work:

```
Analyse whether this lease allows subletting.
Think through it step by step before giving your final answer.
```

Why this works: forcing the model to generate intermediate reasoning tokens  
actually improves accuracy. The model "thinks" by writing.

---

### 4. Constrain the Output to Reduce Hallucination

```
Answer ONLY based on the document provided.
If the document does not contain enough information to answer, 
respond with exactly: "This information is not in the provided document."
Do not make assumptions or use outside knowledge.
```

You cannot eliminate hallucination — but you can make the model more likely  
to admit uncertainty rather than invent an answer.

---

### 5. XML Tags for Structure (Anthropic Models)

Claude responds especially well to XML-structured inputs:

```
<document>
  <name>Lease Agreement - John Smith</name>
  <content>
    The tenant shall not sublet the premises without prior written 
    consent from the landlord...
  </content>
</document>

<question>
  Can the tenant sublet this property?
</question>
```

This makes it unambiguous what is data and what is instruction.

---

## 01.4 Temperature — Controlling Randomness

Every LLM API has a `temperature` parameter (usually 0.0 to 1.0 or 2.0):

| Temperature | Behaviour | Use Case |
|-------------|-----------|----------|
| `0.0` | Deterministic — same input = same output | Data extraction, classification |
| `0.3` | Mostly consistent, slight variation | Summarisation, Q&A |
| `0.7` | Balanced creativity | General conversation |
| `1.0+` | High creativity, less predictable | Creative writing, brainstorming |

**Rule of thumb:** If you need your app to behave consistently, use low temperature.  
Extracting dates from a document? Use `0.0`. Writing a poem? Use `0.9`.

---

## 01.5 Practical Example — Document Q&A Prompt

Here is a complete, production-ready prompt for the legal document use case:

```python
system_prompt = """
You are a document assistant for LegalDefender, a legal aid app.

Your role:
- Answer user questions based ONLY on the documents provided
- Quote relevant sections directly when they support your answer
- If the answer is not in the documents, respond: "I couldn't find that information in your documents."
- Keep answers concise — 2-3 sentences unless more detail is clearly needed
- Never provide legal advice — you summarise documents, you do not interpret law

Format:
- Plain English only
- No bullet points unless the user asks for a list
- If quoting, use "..." around the quote
"""

user_message = f"""
<document>
{document_content}
</document>

<question>
{user_question}
</question>
"""
```

---

## 01.6 Common Mistakes

| Mistake | Why It's a Problem | Fix |
|---------|-------------------|-----|
| No system prompt | Model has no context for its role | Always write one |
| Vague instructions | Model fills gaps with its own judgement | Be explicit about format and constraints |
| Asking multiple questions at once | Model may answer only some | One clear question per message |
| Not handling "I don't know" | Model invents an answer | Explicitly tell it to say when it doesn't know |
| High temperature for factual tasks | Inconsistent, unpredictable output | Use `temperature=0` for extraction/Q&A |

---

## 01.7 Check Your Understanding

1. What is the difference between a system prompt and a user message?
2. You want to extract a JSON object from a user's document reliably. What temperature do you use and why?
3. A user asks your app a question that isn't covered in their documents. What should the prompt make the model do?
4. What is few-shot prompting and when would you use it?

---

## Next Chapter

→ [Chapter 02 — APIs](../02-apis/)

Now that you know how to construct a solid prompt,  
let's write actual code that calls a model and handles the response.

---

## References

- [Anthropic Prompt Engineering Guide](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview)
- [OpenAI Prompt Engineering Guide](https://platform.openai.com/docs/guides/prompt-engineering)
- [Chain-of-Thought Prompting Paper](https://arxiv.org/abs/2201.11903) — original research
- [Few-Shot Learners Paper](https://arxiv.org/abs/2005.14165) — GPT-3 paper that introduced the concept
