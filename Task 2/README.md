# Task 2: Customer Document Q&A Assistant with RAG & Vector Embeddings

A LangChain + FAISS Retrieval-Augmented Generation (RAG) system that loads custom `.pdf`, `.docx`, `.txt`, and `.md` customer documents, chunks text recursively with `RecursiveCharacterTextSplitter`, indexes dense vector embeddings in **FAISS**, and answers user queries strictly from retrieved passages with `[Source: <filename>, Page <page>]` citations.

## Project Files (Inside `Task 2` Only)

- `rag_components.py` — LangChain document loaders, `RecursiveCharacterTextSplitter`, `LocalHashingEmbeddings` / `GeminiEmbeddings` / `OpenAIEmbeddingsClient`, `FAISSVectorStore`, and `FAISSRetriever`.
- `rag_pipeline.py` — LangChain LCEL `RetrievalQA` pipeline with strict groundedness prompt, offline grounded synthesizer, Gemini/OpenAI connectors, and `.env` key manager.
- `app.py` — FastAPI server pre-indexing the 4-page sample `samples/customer_sla_handbook.pdf` and serving the workbench UI (`templates/index.html`, `static/styles.css`) with a floating API keys dock.
- `ask_docs.py` — Executable CLI script for indexing custom documents and asking questions with page citations.
- `samples/` — Multi-page sample `customer_sla_handbook.pdf` and `customer_billing_faq.txt`.
- `tests/test_rag.py` — Automated unit and API tests.

## Quick Start

1. Run the web app:
   ```powershell
   python app.py
   ```
   Open `http://127.0.0.1:8002`.

2. Or run via CLI:
   ```powershell
   python ask_docs.py --docs samples/customer_sla_handbook.pdf --question "What is the 30 day refund policy?"
   ```

3. Run tests:
   ```powershell
   python -m unittest discover -s tests -v
   ```
