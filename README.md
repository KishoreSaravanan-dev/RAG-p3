# DocMind AI

**Document Q&A Assistant Using Retrieval-Augmented Generation (RAG)**  
Developer: **Kishore S**  
Brand: *Your documents. Your knowledge. Your AI.*

DocMind AI is a fully local document assistant for PDF, TXT and Markdown sources. It uses semantic retrieval to find relevant passages and optionally grounds answers in a local Ollama model. If Ollama is unavailable, it clearly switches to retrieval-only mode.

## Features

- Streamlit AI SaaS-style dashboard
- PDF, TXT and Markdown ingestion
- Text cleaning and configurable chunking
- all-MiniLM-L6-v2 embeddings
- Local FAISS vector search
- Ollama Llama 3.2 1B integration
- Source citations and expandable excerpts
- Retrieval-only fallback
- Duplicate detection and index rebuild
- RAG playground and measured evaluation
- Synthetic college policy sample dataset

## Architecture

```mermaid
flowchart LR
    A[PDF / TXT / Markdown] --> B[Text Extraction]
    B --> C[Clean and Chunk]
    C --> D[MiniLM Embeddings]
    D --> E[FAISS Index]
    F[User Question] --> G[Question Embedding]
    G --> E
    E --> H[Top-K Chunks]
    H --> I[Grounded Prompt]
    I --> J[Ollama / Llama 3.2]
    J --> K[Answer + Citations]
```

## Setup

Requirements: Windows, Python 3.12, Ollama.

```bat
setup.bat
ollama serve
ollama pull llama3.2:1b
run.bat
```

Manual setup:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull llama3.2:1b
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501`.

## Project structure

```text
docmind-ai/
  app.py, config.py, requirements.txt
  src/           # loading, chunking, embeddings, FAISS, retrieval, LLM and evaluation
  assets/        # custom Streamlit styling
  data/          # synthetic samples and uploads
  storage/       # local FAISS index and metadata
  tests/         # pytest tests and 15-case dataset
  reports/       # PDF, CSV and viva guide
```

## Example questions

- What is the minimum attendance required to attend examinations?
- What is the pass mark in a theory paper?
- How many library books can a student borrow?
- What is the hostel weekday return time?
- What is the placement backlog requirement?

## Evaluation methodology

Hit@K checks whether the expected source appears among Top-K results. MRR is the mean reciprocal rank of the expected source. Answer correctness is measured by required terms from the 15-case JSON dataset. These are reproducible automated checks, not calibrated semantic correctness or human benchmarks.

## Limitations

- CPU-only local inference may be slow.
- Scanned PDFs require OCR.
- Retrieval similarity scores are not calibrated confidence scores.
- The included college documents are fictional demonstration data.
- Ollama and model availability are runtime-dependent.

## Future scope

Add OCR, hybrid search, reranking, chat memory, document-level access controls, multilingual models and deployment behind an API gateway.
