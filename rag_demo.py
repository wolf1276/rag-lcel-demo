"""Minimal LCEL RAG demonstration with a local Qwen model."""
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import pipeline
import torch

DATA = Path(__file__).resolve().parent / "data"
QUESTIONS = [
    "Who created Python?",
    "What does a plant release during photosynthesis?",
    "Who is the current president of France?",
]


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def main():
    documents = [TextLoader(str(path), encoding="utf-8").load()[0]
                 for path in sorted(DATA.glob("*.txt"))]
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                                      model_kwargs={"device": "cpu"})
    retriever = FAISS.from_documents(chunks, embeddings).as_retriever(search_kwargs={"k": 2})

    generator = pipeline("text-generation", model="Qwen/Qwen2.5-1.5B-Instruct",
                         device="cpu", torch_dtype=torch.float32, max_new_tokens=48,
                         do_sample=False, return_full_text=False)
    llm = HuggingFacePipeline(pipeline=generator)

    # Render the instruction using Qwen's native chat template.
    template = generator.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Answer using only the context. If the answer is not in the context, say I don't know. Context: {context}\nQuestion: {question}"}],
        tokenize=False, add_generation_prompt=True)
    prompt = PromptTemplate.from_template(template)
    chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()

    baseline_template = generator.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Answer briefly. {question}"}],
        tokenize=False, add_generation_prompt=True)
    baseline = PromptTemplate.from_template(baseline_template) | llm | StrOutputParser()

    for number, question in enumerate(QUESTIONS, 1):
        sources = list(dict.fromkeys(Path(doc.metadata["source"]).name for doc in retriever.invoke(question)))
        print(f"\nQ{number}: {question}", flush=True)
        print(f"With retrieval: {chain.invoke(question).strip()}", flush=True)
        print(f"Retrieved sources: {', '.join(sources)}", flush=True)
        print(f"Without retrieval: {baseline.invoke({'question': question}).strip()}", flush=True)


if __name__ == "__main__":
    main()
