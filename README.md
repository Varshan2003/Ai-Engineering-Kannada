# AI Engineering in Kannada

This repository contains AI course materials and learning resources shared in Kannada for beginners and learners who want to understand AI and engineering concepts in a simple way.

## Course videos

<a href="https://youtube.com/playlist?list=PLEGzkK9VVrK8"><img src="assets/course-thumbnail.jpg" alt="AI Engineering in Kannada — watch the course on YouTube" width="50%"></a>

[![Watch the course on YouTube](https://img.shields.io/badge/YouTube-Watch%20the%20course%20playlist-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtube.com/playlist?list=PLEGzkK9VVrK8)

▶️ **Playlist:** <https://youtube.com/playlist?list=PLEGzkK9VVrK8>

## Overview

The goal of this repo is to organize learning content, slides, PDFs, and future course episodes in one place.

## Curriculum

The course covers running local LLMs with Ollama, prompt engineering, LangChain (prompt templates, runnables, chains and structured output), cloud LLMs with Groq and AWS Bedrock, RAG (including hybrid search and re-ranking), AI agents, tool calling, LangGraph, agentic RAG, multi-agent systems and MCP, across 23 episodes. Episodes 1–20 are out now. See the full plan in [CURRICULUM.md](CURRICULUM.md).

## Repository structure

- `Episode 01/` - Initial course material and introductory content
  - `AI Basics Video 1.pdf` - Introduction to AI basics
- `Episode 02/` - Running local AI models with Ollama and Python
  - `NOTES.md` - Theory notes: Ollama installation, `generate()` vs `chat()`, message roles, chatbot memory, glossary
  - `first_program.py` - A plain Python program to check that Python works
  - `first_ai_program.py` - One-shot text generation with `ollama.generate()`
  - `roles.py` - Using `system` and `user` message roles with `ollama.chat()`
  - `chat_bot.py` - A terminal chatbot that remembers the conversation history
- `Episode 03/` - Prompt engineering
  - `NOTES.md` - Theory notes: the five building blocks of a prompt, zero-shot vs few-shot, chain-of-thought, prompt checklist, glossary
  - `prompts.py` - One prompt improved step by step, plus zero-shot, few-shot and think-first examples
- `Episode 04/` - LangChain basics
  - `01_langchain_intro.py` - Calling a local model through LangChain's `ChatOllama`
  - `02_langchain_roles.py` - System and user messages in LangChain
  - `03_temperature.py` - The same question at different temperatures
- `Episode 05/` - Prompt templates, runnables and chains
  - `NOTES.md` - Theory notes: `ChatPromptTemplate`, Runnables, `StrOutputParser`, chains with `|`, streaming, glossary
  - `01_prompt_templates.py`, `02_runnables.py`, `03_sequences.py`
- `Episode 06/` - `RunnableSequence`, `RunnableParallel` and `RunnablePassthrough`
  - `NOTES.md` - Theory notes: what `|` builds, running chains in parallel, `.assign()`, glossary
  - `01_runnable_sequence.py`, `02_runnable_paralle.py`, `03_runnable_passthrough.py`
- `assets/` - Images used in this README (course thumbnail)

## Getting started (Episode 2)

The Episode 2 programs run an LLM locally using [Ollama](https://ollama.com/download).

1. Install Ollama from <https://ollama.com/download> and make sure it is running.
2. Download the model used in the examples:
   ```bash
   ollama pull llama3.2
   ```
3. Install the Python library:
   ```bash
   pip install ollama
   ```
4. Run a program:
   ```bash
   cd "Episode 2"
   python3 chat_bot.py
   ```
   Type `bye` to exit the chatbot.

See [Episode 02/NOTES.md](<Episode 02/NOTES.md>) for detailed setup steps, common errors, and explanations.

## Purpose

This project is a lightweight collection of course study materials for:

- learning foundational AI concepts
- following beginner-friendly lessons in Kannada
- keeping course resources organized in a single repo

## Notes

This is a growing repository. More episodes and materials can be added over time.
