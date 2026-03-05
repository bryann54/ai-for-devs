# Chapter 00 — Foundations

> Before writing a single line of AI code, you need one solid mental model.  
> Everything in this guide builds on what's in this chapter.

---

## 00.1 What Is an LLM, Actually?

LLM stands for **Large Language Model**.

Forget the marketing. Here is the most accurate one-sentence description:

> **An LLM is a function that takes text as input and predicts the most statistically likely next token, repeatedly, until it decides to stop.**

That's it. No reasoning. No consciousness. No database lookup.  
It is a very sophisticated pattern-matching and completion machine.

### What Is a Token?

A token is roughly a word, or a piece of a word. LLMs don't read character by character or word by word — they read in chunks called tokens.

```
"Hello world"        → ["Hello", " world"]           = 2 tokens
"Unbelievable"       → ["Un", "believ", "able"]       = 3 tokens  
"Flutter developer"  → ["Flutter", " developer"]      = 2 tokens
```

**Why this matters:**
- APIs charge per token (input + output)
- Models have a maximum number of tokens they can process at once (context window)
- Longer prompts = more tokens = higher cost + slower response

### The Completion Mental Model

When you send this to an LLM:

```
"The capital of France is"
```

The model doesn't "look up" Paris. It predicts that ` Paris` is the most statistically  
likely continuation of that sentence — because in its training data, that sentence  
appeared with ` Paris` after it millions of times.

This is why LLMs:
- **Hallucinate** — they predict likely text, not true text
- **Are sensitive to phrasing** — different words shift the probability distribution
- **Can be confidently wrong** — high confidence = high probability, not high accuracy

---

## 00.2 Context Window

The context window is the maximum amount of text an LLM can "see" at once.  
Think of it as the model's working memory.

```
┌─────────────────────────────────────────────────────┐
│                   CONTEXT WINDOW                    │
│                                                     │
│  [System prompt] + [Conversation history] + [Your   │
│   current message] + [Model's response so far]      │
│                                                     │
│  Claude Sonnet:  ~200,000 tokens (~150,000 words)   │
│  GPT-4o:         ~128,000 tokens (~96,000 words)    │
└─────────────────────────────────────────────────────┘
```

**Key insight:** The model has NO memory between separate conversations.  
Every call is stateless. If you want it to remember something, you must include  
it in the context window yourself. This is why chat apps send the full conversation  
history with every message.

---

## 00.3 Training vs Inference

Two distinct phases:

| Phase | What Happens | When |
|-------|-------------|------|
| **Training** | Model learns patterns from billions of documents | Once, by the AI company |
| **Inference** | Model generates a response to your input | Every time you call the API |

You only interact with **inference**. You are not modifying the model.  
This is why an LLM has a **knowledge cutoff** — it only knows what was in its training data.

```
Training data: everything up to, say, early 2024
Your question: "Who won the 2025 World Cup?"
Model's problem: It genuinely doesn't know — that's after its cutoff
Model's behavior: Makes a plausible-sounding guess (hallucination risk)
```

---

## 00.4 The Real-World Problem This Creates

Here's the scenario that motivates everything in this guide:

You're building a legal document app. A user uploads their passport, their lease,  
their immigration paperwork. They ask: *"Does my lease say I can sublet?"*

If you just forward that question to an LLM:

```
User:  "Does my lease say I can sublet?"
LLM:   "Most standard leases prohibit subletting without landlord approval..."
```

The LLM answered with general knowledge — **not the user's actual lease.**  
It has no idea what's in that document. It's pattern-matching on what leases  
typically say.

This is the gap that **RAG (Retrieval-Augmented Generation)** solves.  
But we'll get there. First, let's learn how to talk to models properly.

---

## 00.5 Quick Vocabulary Reference

| Term | Plain English |
|------|--------------|
| **Token** | A chunk of text (~¾ of a word on average) |
| **Context window** | How much text the model can see at once |
| **Prompt** | The input you send to the model |
| **Completion / Response** | What the model sends back |
| **Hallucination** | Model generates confident but false information |
| **Training cutoff** | The date after which the model has no knowledge |
| **Inference** | Running the model to get a response |
| **Temperature** | How random/creative vs predictable the output is (0 = deterministic, 1+ = creative) |
| **Embeddings** | Numbers that represent the meaning of text (Chapter 04) |
| **RAG** | Giving the model relevant documents at query time (Chapter 03) |

---

## 00.6 Check Your Understanding

Before moving on, make sure you can answer these without looking:

1. Why can an LLM give a confident but wrong answer?
2. If a user sends 5 messages in a chat, how does the model remember messages 1-4?
3. A model was trained with data up to Jan 2024. A user asks about a law passed in March 2024. What will the model do?
4. Why does longer prompt = higher cost?

---

## Next Chapter

→ [Chapter 01 — Prompt Engineering](../01-prompt-engineering/)

Now that you know what the model is doing under the hood,  
let's learn how to talk to it in a way that gets reliable, structured results.

---

## References

- [Andrej Karpathy — Intro to LLMs (YouTube)](https://www.youtube.com/watch?v=zjkBMFhNj_g) — Watch this. Seriously. Best free explanation.
- [OpenAI Tokenizer](https://platform.openai.com/tokenizer) — Paste any text and see how it gets tokenized
- [What Are Tokens? — OpenAI Help](https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them)
- [Anthropic — Core Concepts](https://docs.anthropic.com/en/docs/intro-to-claude)
