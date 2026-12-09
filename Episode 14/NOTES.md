# Episode 14 — Notes: Advanced RAG (Hybrid Search, Re-ranking & Query Rewriting)

These notes cover the theory behind the program in this folder:

| File | What it shows |
|------|---------------|
| [advanced_rag.py](advanced_rag.py) | The Episode 13 chatbot, upgraded with **hybrid search**, **re-ranking** and **query rewriting** |
| [kaveri-hospital-handbook.pdf](kaveri-hospital-handbook.pdf) | The same Kaveri Hospital handbook from Episodes 12 and 13 |

The Episode 13 bot already remembers the conversation and cites pages. But sometimes it still answers "I don't know" for a question the handbook *does* answer, or picks the wrong chunk. This episode fixes **retrieval**, the part most beginner tutorials skip.

```
                 ┌──────────────┐   ┌──────────────────────────┐   ┌──────────────┐   ┌──────────┐
 question ──────►│   REWRITE    │──►│  HYBRID SEARCH (top 25)  │──►│   RE-RANK    │──►│ GENERATE │──► answer
 + history       │  (LLM call)  │   │  dense + BM25, RRF merge │   │ (top 4 kept) │   │  + cite  │
                 └──────────────┘   └──────────────────────────┘   └──────────────┘   └──────────┘
                  Section 4           Sections 2–3                   Section 5          Episode 13
```

---

## 1. Setup

You need four things:

1. **Ollama running**, with the embedding model from [Episode 11](<../Episode 11/NOTES.md>):

   ```bash
   ollama pull embeddinggemma-2:740m
   ```

2. **Your Bedrock key** in the `.env` file at the repo root (from [Episode 8](<../Episode 08/NOTES.md>)):

   ```
   aws_api_key=your_bedrock_key_here
   ```

3. **The packages** inside your virtual environment:

   ```bash
   source .venv/bin/activate
   pip install -qU langchain-unstructured "unstructured[pdf]" langchain-text-splitters \
                   langchain-ollama langchain-openai langchain-qdrant fastembed \
                   sentence-transformers python-dotenv
   ```

4. **Internet on the first run only.** `fastembed` downloads the small BM25 model and `sentence-transformers` downloads the cross-encoder (~90 MB). After that, both run offline from a local cache.

| Package | Used for | First seen in |
|---------|----------|---------------|
| `langchain-unstructured` | `UnstructuredLoader`: reads the PDF | Episode 10 |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter`: cuts text into chunks | Episode 10 |
| `langchain-ollama` | `OllamaEmbeddings`: dense (meaning) vectors | Episode 11 |
| `langchain-openai` | `ChatOpenAI`: talks to Kimi on AWS Bedrock | Episode 8 |
| `langchain-qdrant` | `QdrantVectorStore`: a vector store with **built-in hybrid search** | **New** |
| `fastembed` | `FastEmbedSparse`: sparse (keyword / BM25) vectors | **New** |
| `sentence-transformers` | `CrossEncoder`: re-ranks the candidate chunks | **New** |
| `python-dotenv` | Reads the API key from `.env` | Episode 8 |

> `qdrant-client` is installed automatically with `langchain-qdrant`. No Qdrant server or Docker is needed: we run Qdrant in **local mode**, saved to a folder, just like Chroma in Episode 11.

---

## 2. Why Semantic Search Alone Isn't Enough

In Episode 11 we learned that embeddings capture **meaning**: "When can I visit a patient?" finds the chunk about "visiting hours" even though the words are different. That's great, but it has a weak spot.

Embeddings are **fuzzy**. They are good at "this is about visiting", and bad at exact tokens:

| Query | What goes wrong with only embeddings |
|-------|--------------------------------------|
| "Ward **B3** visiting hours" | B3, B4 and C2 all "mean" roughly the same thing to an embedding model |
| "Dr. **Raghavendra**'s OPD" | Rare names often have no strong meaning, so the right chunk scores low |
| "Extension **4021**" | Numbers, codes and IDs are almost invisible to meaning-based search |
| "**ICU** rules" | Short acronyms give the model very little to work with |

Old-fashioned **keyword search** is the opposite: it is bad at synonyms, but perfect at exact words.

| | Keyword search (BM25) | Semantic search (embeddings) |
|---|---|---|
| Finds exact names, codes, numbers | ✅ | ❌ often misses |
| Finds synonyms ("visit" ↔ "visiting hours") | ❌ | ✅ |
| Works on any language with no model | ✅ | depends on the embedding model |

**Hybrid search** runs both and merges the results, so we get the best of each.

---

## 3. Hybrid Search with Qdrant

### 3.1 Dense vs sparse vectors

| | Dense vector | Sparse vector |
|---|---|---|
| Made by | `OllamaEmbeddings` (`embeddinggemma-2`) | `FastEmbedSparse` (`Qdrant/bm25`) |
| Looks like | 768 numbers, **all** filled in | thousands of slots, **almost all zero** |
| Each number means | nothing on its own; together they capture meaning | "how important is *this word* in the chunk" |
| Good at | meaning, synonyms | exact words, names, codes |

A sparse vector is just keyword search written as a vector. The chunk *"Cardiology OPD is on the 2nd floor"* becomes something like `{cardiology: 2.1, opd: 1.7, floor: 0.9, ...}`, and every other word in the dictionary is `0`.

### 3.2 What BM25 scores

**BM25** is the classic keyword-ranking formula used by search engines for decades. In simple words, a chunk scores higher when:

- it contains the **query words**,
- those words are **rare** across the whole handbook (matching "Raghavendra" counts far more than matching "the"),
- the chunk is **not padded** with lots of other text.

### 3.3 Why Qdrant and not Chroma?

In Episode 11 we used Chroma. Chroma stores **dense** vectors only, so hybrid search would mean running a second keyword index (`rank_bm25`) ourselves and merging by hand. The old shortcuts for this (`BM25Retriever`, `EnsembleRetriever`) live in `langchain-community` / `langchain-classic`, which we don't use in this course.

**Qdrant** stores dense **and** sparse vectors in the same collection and merges them itself, and `langchain-qdrant` is an official partner package. So hybrid search becomes one setting: `retrieval_mode=RetrievalMode.HYBRID`.

### 3.4 Merging two ranked lists: Reciprocal Rank Fusion (RRF)

Dense search gives cosine similarities (around `0.0`–`1.0`). BM25 gives scores like `7.3` or `12.8`. You can't simply add them, because they are on different scales.

**RRF** ignores the raw scores and uses only the **position** in each list:

```
RRF score of a chunk  =  1 / (60 + rank in dense list)  +  1 / (60 + rank in keyword list)
```

| Chunk | Dense rank | Keyword rank | RRF score |
|-------|-----------|--------------|-----------|
| A | 1 | 5 | 1/61 + 1/65 = **0.0318** |
| B | 2 | — (not found) | 1/62 = 0.0161 |
| C | 8 | 1 | 1/68 + 1/61 = **0.0311** |

A chunk that shows up near the top of **both** lists wins. `60` is just a standard constant that stops rank 1 from completely dominating. Qdrant does this for us in hybrid mode.

---

## 4. Walking Through [advanced_rag.py](advanced_rag.py)

### Step 1: Two embedding models

```python
embedding_model = OllamaEmbeddings(model="embeddinggemma-2:740m")   # dense: meaning
sparrse_model = FastEmbedSparse(model_name="Qdrant/bm25")           # sparse: keywords
```

Both run **locally**. Every chunk gets two vectors when it is stored, and every question gets two vectors when it is searched.

### Step 2: Load and group by page (from Episode 13)

```python
loader = UnstructuredLoader(file_path="kaveri-hospital-handbook.pdf")
docs = loader.load()
pages = {}
for doc in docs:
    page = doc.metadata.get("page_number", 0)
    pages[page] = pages.get(page, "") + doc.page_content + "\n"

docs = [Document(page_content=page_content, metadata={"page_number": page_number})
        for page_number, page_content in pages.items()]
```

`UnstructuredLoader` gives one tiny `Document` per element. We join them **per page** (not into one big string like Episode 12), so each page becomes one `Document` that still knows its `page_number`. Then `split_documents` copies that metadata onto every chunk, which is what makes the `[page 3]` citations work.

### Step 3: Build or reopen the Qdrant store

```python
if os.path.exists("VectorStore"):
    vector_store = QdrantVectorStore(
        client=QdrantClient(path="QdrantStore"),
        embedding=embedding_model,
        sparse_embedding=sparrse_model,
        collection_name="kaveri_hospital",
        retrieval_mode=RetrievalMode.HYBRID,
    )
else:
    # load, group, split, then:
    vector_store = QdrantVectorStore.from_documents(
        path="QdrantStore",
        embedding=embedding_model,
        sparse_embedding=sparrse_model,
        collection_name="kaveri_hospital",
        documents=chunks,
        retrieval_mode=RetrievalMode.HYBRID,
    )
```

| Setting | Meaning |
|---------|---------|
| `path="QdrantStore"` | **Local mode**: Qdrant saves everything in this folder. No server needed |
| `collection_name` | Like a table name. One store can hold many collections |
| `embedding` | Model for the dense vectors |
| `sparse_embedding` | Model for the sparse (BM25) vectors |
| `RetrievalMode.HYBRID` | Search with both and merge with RRF. Other options: `DENSE` (like Chroma) and `SPARSE` (keywords only) |

Same pattern as Episode 13: build the store once with `from_documents`, and next time just **reopen** it with `QdrantVectorStore(client=...)`.

> ⚠️ **Folder name mismatch:** the `if` checks for `"VectorStore"`, but the data is saved in `"QdrantStore"`. So the check never finds it, and the handbook is embedded and **added again on every run** (duplicate chunks, slow startup). Change the check to `os.path.exists("QdrantStore")`.

### Step 4: Query rewriting (from Episode 13)

```python
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the user's question so it makes sense without the chat history. "
               "Replace words like he, she, it and that with what they refer to. "
               "Do NOT answer it. Return only the question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])
rewrite_chain = rewrite_prompt | llm_model | parser
```

"What are **his** timings?" has no keywords and no meaning on its own, so **both** halves of hybrid search would fail. The rewrite turns it into "What are Dr. Raghavendra's cardiology OPD timings?", which now has a name for BM25 and a clear meaning for the embeddings.

```python
if chat_history:
    search_query = rewrite_chain.invoke({"chat_history": chat_history, "question": query})
else:
    search_query = query
```

On the first question there is no history, so we skip the rewrite and save one LLM call.

### Step 5: Retrieve many, keep few

```python
candidates = vector_store.similarity_search(query=search_query, k=25)
relevant_docs = rerank(question=search_query, docs=candidates)   # top 4
```

This is the key idea of **two-stage retrieval**:

| Stage | Tool | How many | Speed | Accuracy |
|-------|------|----------|-------|----------|
| 1. Recall | Hybrid search | 25 | very fast | rough, "probably in here somewhere" |
| 2. Precision | Cross-encoder | 25 → 4 | slower | much better ordering |

Stage 1 casts a wide net so the right chunk is **somewhere** in the 25. Stage 2 picks the best 4 from that small list. Only those 4 go to the LLM, so cost stays the same as Episode 12.

---

## 5. Re-ranking with a Cross-Encoder

```python
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(question, docs, top_n=4):
    scores = reranker.predict([(question, doc.page_content) for doc in docs])
    ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)
    return [doc for doc, score in ranked[:top_n]]
```

### Bi-encoder vs cross-encoder

The embedding model from Episode 11 is a **bi-encoder**: it reads the question and each chunk **separately**, makes a vector for each, and compares the vectors.

A **cross-encoder** reads the question and the chunk **together**, as one input, and outputs a single relevance score.

```
 BI-ENCODER (embeddings, Episode 11)          CROSS-ENCODER (re-ranker, this episode)

 question ──► model ──► vector ─┐             (question + chunk) ──► model ──► score: 7.4
                                ├─► cosine
 chunk    ──► model ──► vector ─┘
```

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Reads question and chunk | separately | together |
| Chunk vectors can be computed ahead of time | ✅ (that's what the vector store holds) | ❌ must run for every (question, chunk) pair |
| Speed over 1,000s of chunks | fast | far too slow |
| Accuracy | good | **better**: it sees how each word in the question relates to each word in the chunk |

That's why we use both: the bi-encoder (inside hybrid search) narrows thousands of chunks to 25, and the cross-encoder carefully orders those 25.

### Reading the code

| Line | What it does |
|------|--------------|
| `reranker.predict([...])` | Scores every `(question, chunk text)` pair in one batch |
| `zip(docs, scores)` | Pairs each `Document` with its score |
| `sorted(..., key=lambda pair: pair[1], reverse=True)` | Highest score first |
| `ranked[:top_n]` | Keeps the best 4 and drops the scores |

The scores are raw numbers (for example `8.2`, `-3.1`). Only their **order** matters, not their exact value.

`ms-marco-MiniLM-L-6-v2` is small (~90 MB) and runs fine on a laptop CPU. It was trained on English web search data (MS MARCO), so it is strongest on English questions.

---

## 6. Generating the Answer (from Episode 13)

```python
context = ""
for doc in relevant_docs:
    page_number = doc.metadata.get("page_number", 0)
    context += f"[page {page_number}] \n {doc.page_content} \n\n"
```

Each chunk is labelled with its page, so the prompt's instruction *"cite the page it came from, like this: [page 3]"* has something to cite. The answer is then **streamed** token by token, and the original question plus the answer are added to `chat_history`.

---

## 7. Things to Know About This Version

### 7.1 The store is rebuilt every run

See the ⚠️ in Step 3. Fix: `if os.path.exists("QdrantStore"):`. Until then, delete `QdrantStore/` before each run.

### 7.2 The answer is printed twice

The `for chunk in answer_chain.stream(...)` loop already prints the answer as it streams, and then `print(f"Assistant: {response}\n")` prints it again. Print `"Assistant: "` **before** the loop instead:

```python
print("Assistant: ", end="", flush=True)
for chunk in answer_chain.stream({...}):
    print(chunk, end="", flush=True)
    response += chunk
print("\n")
```

### 7.3 Add `QdrantStore/` to `.gitignore`

It is generated data, like `VectorStore/`, and shouldn't be committed.

### 7.4 No way to quit, history grows forever

Same as Episode 13: add an `exit` check, and keep the history short with `trim_messages()`.

### 7.5 Local mode allows only one program at a time

Qdrant local mode **locks** the `QdrantStore/` folder. If you run the script in two terminals, the second one fails. For several programs or users, run a real Qdrant server (Docker or Qdrant Cloud) and use `QdrantClient(url="http://localhost:6333")`. The rest of the code stays the same.

---

## 8. Debugging RAG: Check Retrieval First

When an answer is wrong, the LLM is usually **not** the problem. It can only answer from the 4 chunks it was given. Check each stage, in order:

```python
print("SEARCH QUERY:", search_query)               # 1. Did the rewrite make sense?

for d in candidates[:10]:                           # 2. Is the right chunk in the top 25?
    print("CANDIDATE", d.metadata["page_number"], d.page_content[:80])

for d in relevant_docs:                             # 3. Did the re-ranker keep it?
    print("KEPT", d.metadata["page_number"], d.page_content[:80])
```

| What you see | Problem | Fix |
|--------------|---------|-----|
| The rewritten question is wrong | Rewrite step | Improve the rewrite prompt |
| The right chunk isn't in the 25 candidates | Retrieval | Hybrid mode, bigger `k`, different `chunk_size` |
| It's in the 25 but not in the final 4 | Re-ranking | Bigger `top_n`, or a stronger re-ranker |
| It's in the final 4 but the answer is still wrong | Generation | Improve the answer prompt, or try a stronger LLM |

---

## 9. Experiments

**Experiment:** compare the three retrieval modes. Change `RetrievalMode.HYBRID` to `DENSE`, then `SPARSE` (delete `QdrantStore/` each time), and ask:
- a **meaning** question: "When can my family come to see me?"
- an **exact-word** question: a doctor's name, a ward number, or a phone extension from the handbook.

Which mode wins each one?

**Experiment:** turn re-ranking off by using `relevant_docs = candidates[:4]`. Print both lists side by side. How often does the re-ranker change the order?

**Experiment:** print the re-ranker scores:

```python
for doc, score in ranked:
    print(round(float(score), 2), doc.page_content[:60])
```

Is there a clear gap between relevant and irrelevant chunks? Could you keep only chunks above a score, instead of always 4?

**Experiment:** change `k=25` to `k=5` and to `k=50`. What happens to speed and answer quality?

**Experiment:** have a 3-question conversation using "he" or "that", and print `search_query` each time. Then remove the rewrite step and search with `query` directly. Which questions break?

**Experiment:** ask a question in **Kannada**. Which steps still work? (Hint: the BM25 model, the embedding model and the English-trained cross-encoder each handle Kannada differently.)

**Experiment:** apply the fixes from Section 7.

---

## 10. Running the Program

Run it **from inside the folder**, because the PDF path is relative:

```bash
cd "Epsisode 14"
python3 advanced_rag.py
```

```
You: Who is the cardiologist?
Assistant: ... [page 4]

You: What are his OPD timings?
Assistant: ... [page 4]
```

The first run creates a `QdrantStore/` folder and downloads the BM25 and cross-encoder models. Press **Ctrl+C** to quit.

### Common errors

| Error | Cause | Fix |
|-------|-------|-----|
| `FileNotFoundError: kaveri-hospital-handbook.pdf` | Ran from the repo root | `cd "Epsisode 14"` first |
| `ConnectionError` / `Connection refused` | Ollama isn't running | Open the Ollama app (or `ollama serve`) |
| `model "embeddinggemma-2:740m" not found` | Model not pulled | `ollama pull embeddinggemma-2:740m` |
| `ImportError: ... fastembed` | `fastembed` not installed | `pip install fastembed` |
| `ModuleNotFoundError: sentence_transformers` | Re-ranker package missing | `pip install sentence-transformers` |
| `Storage folder QdrantStore is already accessed by another instance` | The script is already running in another terminal | Close the other one (local mode allows one at a time) |
| Startup is slow every run, duplicate chunks | The `if` checks `VectorStore` instead of `QdrantStore` | Fix 7.1 |
| Download errors on the first run | No internet for the BM25 / cross-encoder models | Connect once; they are cached afterwards |
| `401` / `AuthenticationError` | Missing or wrong `aws_api_key` in `.env` | Check the key name and value (Episode 8) |

---

## 11. Quick Glossary

| Term | Meaning |
|------|---------|
| **Advanced RAG** | Improvements to the basic retrieve → generate pipeline, mostly to the retrieval step. |
| **Dense vector** | An embedding where every number is used; captures meaning. |
| **Sparse vector** | A huge vector that is mostly zeros, one slot per word; captures exact keywords. |
| **BM25** | The classic keyword-ranking formula: rare query words in short chunks score highest. |
| **Hybrid search** | Running keyword and semantic search together and merging the results. |
| **RRF (Reciprocal Rank Fusion)** | Merging ranked lists by position (`1 / (60 + rank)`), so different score scales don't matter. |
| **Qdrant** | A vector database that stores dense and sparse vectors together. |
| **Local mode** | Running Qdrant inside your Python program, saved to a folder, with no server. |
| **Two-stage retrieval** | Retrieve many candidates quickly, then re-rank them carefully and keep a few. |
| **Bi-encoder** | Embeds the question and chunk separately and compares the vectors. Fast. |
| **Cross-encoder** | Reads the question and chunk together and outputs one relevance score. Slower, more accurate. |
| **Re-ranking** | Re-ordering retrieved chunks by a better relevance score before sending them to the LLM. |
| **Query rewriting** | Using an LLM to turn a follow-up question into a full, searchable question. |
| **Recall vs precision** | Recall: did we find the right chunk at all? Precision: are the chunks we kept actually relevant? |

---

**Next: Episode 15 — AI Agents Explained.** So far, *we* decided every step: rewrite, search, re-rank, answer. Next episode, we look at what happens when the **LLM decides the steps itself**.
