# AI for Software Developers — A Practical Guide

> A ground-up, no-fluff guide to understanding and building with AI.  
> Written by a developer, for developers. Every concept earns its place.

---

## Who This Is For

You write real software. You understand APIs, state management, clean architecture.  
You want to add AI to your toolkit — not just call an API blindly, but actually  
understand what's happening so you can build reliable, production-grade AI features.

No PhD required. No math-heavy theory. Just the mental models that matter.

---

## How This Repo Is Structured

Each folder is a chapter. Each chapter has:
- A `README.md` explaining the concept clearly
- Code examples you can run
- A "why this matters" section connecting it to real apps
- References to go deeper if you want

**Work through them in order** — each chapter builds on the last.

---

## Chapters

| # | Chapter | What You'll Learn |
|---|---------|-------------------|
| 00 | [Foundations](./00-foundations/) | What LLMs actually are, tokens, context windows |
| 01 | [Prompt Engineering](./01-prompt-engineering/) | How to talk to models reliably |
| 02 | [APIs](./02-apis/) | OpenAI, Anthropic — calling models from your code |
| 03 | [RAG](./03-rag/) | Making AI answer questions about YOUR data |
| 04 | [Vector Databases](./04-vector-databases/) | How semantic search works under the hood |
| 05 | [LangChain / LlamaIndex](./05-langchain/) | Frameworks that wire everything together |
| 06 | [Real World Projects](./06-real-world-projects/) | Full features you can ship |

---

## Prerequisites

- Comfortable with at least one programming language (examples use Python)
- Know what an API and JSON are
- That's it

---

## References

These are the sources this guide pulls from and where to go deeper:

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — the original Transformer paper (don't worry, we won't read the math)
- [Andrej Karpathy — Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) — best 1hr video overview that exists
- [Anthropic Documentation](https://docs.anthropic.com) — Claude API reference
- [OpenAI Documentation](https://platform.openai.com/docs) — GPT API reference
- [LangChain Documentation](https://python.langchain.com/docs/get_started/introduction)
- [LlamaIndex Documentation](https://docs.llamaindex.ai)

---

## Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/ai-for-devs.git
cd ai-for-devs

# Create a Python virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies as you go — each chapter has its own requirements.txt
```

---

*Built step by step. Updated as new chapters are added.*
