# Combining Retrieval with Generation (RAG)

**A RAG Chain in 6 Lines (LangChain Expression Language)**

Adrija Chatterjee

A small, CPU-only demonstration of retrieval-augmented generation using LangChain LCEL, FAISS, all-MiniLM-L6-v2 and Qwen2.5-1.5B-Instruct. The same model answers three questions with and without retrieved context.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R[FAISS retriever]
    D[Wikipedia text chunks] --> R
    R --> C[Context + question]
    Q --> C
    C --> L[Qwen LLM]
    L --> A[Answer]
    R --> S[Retrieved source filenames]
```

## Setup and run

Use Python 3.12. The first run downloads the embedding and generation models from Hugging Face. No API key or GPU is required, but the model needs several GB of disk space and memory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python rag_demo.py
```

On Windows, activate with `.venv\Scripts\activate`.

## The one-line LCEL chain

```python
chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
```

The embedding model converts the text chunks and questions to vectors. FAISS finds the two nearest chunks. `format_docs` joins their text, while `RunnablePassthrough` supplies the original question. The prompt instructs Qwen to answer using only those chunks, and `StrOutputParser` returns the answer as text.

## Questions and expected behavior

| Question | With retrieval (expected) | Without retrieval |
|---|---|---|
| Who created Python? | Guido van Rossum (python.txt) | May answer from model knowledge |
| What does a plant release during photosynthesis? | Oxygen (photosynthesis.txt) | May answer from model knowledge |
| Who is the current president of France? | I don't know. | May answer from model knowledge, which can be outdated |

FAISS always returns the closest chunks, even for an unrelated question. Retrieved filenames show the context sent to the LLM. Q3 tests whether the prompt causes the model to abstain when that context lacks the answer. The prompt reduces unsupported answers but cannot guarantee abstention for every possible question.

## Corpus and attribution

The three text files contain introductory paragraphs from Wikipedia, with citation markers removed. Wikipedia contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- [python.txt](data/python.txt) — [Python (programming language)](https://en.wikipedia.org/wiki/Python_(programming_language))
- [football.txt](data/football.txt) — [Association football](https://en.wikipedia.org/wiki/Association_football)
- [photosynthesis.txt](data/photosynthesis.txt) — [Photosynthesis](https://en.wikipedia.org/wiki/Photosynthesis)
