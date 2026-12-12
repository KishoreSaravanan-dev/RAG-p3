import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config
from src.document_loader import load_document
from src.chunker import make_chunks
from src.embeddings import load_embedding_model
from src.vector_store import FAISSStore
from src.retriever import retrieve
from src.llm import OllamaClient
from src.rag_pipeline import build_prompt, extractive_answer
from src.evaluation import run_evaluation

st.set_page_config(page_title="DocMind AI", page_icon="◈", layout="wide", initial_sidebar_state="expanded")

@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return load_embedding_model(config.EMBEDDING_MODEL)

class DocMindPipeline:
    def __init__(self, chunk_size, overlap, top_k, temperature, max_tokens, context_window, llm_model):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.context_window = context_window
        self.llm_model = llm_model
        self.store = FAISSStore(config.STORAGE_DIR)
        self.model = get_embedding_model()
        self.ollama = OllamaClient(config.OLLAMA_URL)

    def retrieve(self, question, top_k=None):
        return retrieve(self.store, self.model, question, top_k or self.top_k)

    def answer(self, question, top_k=None):
        chunks, retrieval_time = self.retrieve(question, top_k)
        start = time.perf_counter()
        prompt = build_prompt(question, chunks)
        ok, models = self.ollama.status()
        if ok and any(self.llm_model in m or m in self.llm_model for m in models):
            answer = "".join(self.ollama.generate(
                self.llm_model, prompt, self.temperature, self.max_tokens, self.context_window
            ))
        else:
            answer = extractive_answer(chunks)
        return answer, chunks, retrieval_time, time.perf_counter() - start


def local_css():
    css_path = ROOT / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

local_css()

for key, default in {
    "messages": [], "question_count": 0, "response_times": [],
    "indexed_docs": [], "chunk_count": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown("<div class='brand-mark'>◈</div>", unsafe_allow_html=True)
    st.markdown("### DocMind AI")
    st.caption("Your documents. Your knowledge. Your AI.")
    menu = st.radio("Workspace", ["Overview", "AI Chat", "Documents", "RAG Playground", "Evaluation", "Settings", "About"], label_visibility="collapsed")
    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.caption("Fully local • No external inference API")

# Settings shared by pages
if "chunk_size" not in st.session_state:
    st.session_state.chunk_size = config.DEFAULT_CHUNK_SIZE
    st.session_state.overlap = config.DEFAULT_CHUNK_OVERLAP
    st.session_state.top_k = config.DEFAULT_TOP_K
    st.session_state.temperature = config.DEFAULT_TEMPERATURE
    st.session_state.max_tokens = config.DEFAULT_MAX_TOKENS
    st.session_state.context_window = config.DEFAULT_CONTEXT_WINDOW
    st.session_state.llm_model = config.DEFAULT_LLM

pipeline = DocMindPipeline(
    st.session_state.chunk_size, st.session_state.overlap, st.session_state.top_k,
    st.session_state.temperature, st.session_state.max_tokens,
    st.session_state.context_window, st.session_state.llm_model,
)
ollama_ok, ollama_models = pipeline.ollama.status()
store_loaded = pipeline.store.load()

# Automatic sample indexing
if not pipeline.store.index_path.exists() and (config.SAMPLE_DIR.exists()):
    all_chunks = []
    for path in sorted(config.SAMPLE_DIR.iterdir()):
        if path.suffix.lower() in {".pdf", ".txt", ".md", ".markdown"}:
            try:
                doc = load_document(path)
                all_chunks.extend(make_chunks(doc, st.session_state.chunk_size, st.session_state.overlap))
            except Exception:
                continue
    if all_chunks:
        embeddings = pipeline.model.encode([c["text"] for c in all_chunks], normalize_embeddings=True, show_progress_bar=False)
        pipeline.store.build(embeddings, all_chunks)
        store_loaded = True
        st.session_state.chunk_count = len(all_chunks)
        st.session_state.indexed_docs = [p.name for p in sorted(config.SAMPLE_DIR.iterdir())]

if store_loaded:
    st.session_state.chunk_count = len(pipeline.store.metadata)
    st.session_state.indexed_docs = sorted(set(m["source"] for m in pipeline.store.metadata))

if menu == "Overview":
    st.markdown("# Overview")
    st.caption("Live workspace and pipeline status")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Uploaded documents", len(st.session_state.indexed_docs))
    c2.metric("Indexed chunks", st.session_state.chunk_count)
    c3.metric("Embedding model", "MiniLM-L6-v2")
    c4.metric("Questions answered", st.session_state.question_count)
    c1, c2, c3 = st.columns(3)
    c1.metric("Local LLM", "Connected" if ollama_ok else "Unavailable")
    c2.metric("Vector database", "Ready" if store_loaded else "Not indexed")
    avg = sum(st.session_state.response_times) / len(st.session_state.response_times) if st.session_state.response_times else 0
    c3.metric("Avg. response time", f"{avg:.2f}s")
    st.markdown("### Pipeline status")
    st.progress(1.0 if store_loaded else 0.2)
    st.markdown("`Documents`  →  `Chunking`  →  `Embeddings`  →  `FAISS`  →  `Retrieval`  →  `Local LLM`  →  `Answer`")

elif menu == "AI Chat":
    st.markdown("# AI Chat Assistant")
    st.caption("Answers grounded in your uploaded documents")
    if not store_loaded:
        st.warning("No vector index is available. Add documents in Document Management.")
    starters = ["What is the minimum attendance required to sit for examinations?", "What is the pass mark?", "How many books can a student borrow?"]
    cols = st.columns(3)
    for i, q in enumerate(starters):
        if cols[i].button(q, use_container_width=True):
            st.session_state.pending_question = q

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                st.markdown("**Sources**")
                for chunk in message["sources"]:
                    page = f" — page {chunk['page']}" if chunk.get("page") else ""
                    with st.expander(f"{chunk['source']}{page} • score {chunk['score']:.3f}"):
                        st.write(chunk["text"])

    prompt = st.chat_input("Ask a question about the documents...")
    if "pending_question" in st.session_state:
        prompt = st.session_state.pop("pending_question")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            placeholder = st.empty()
            if not store_loaded:
                answer = "The requested information could not be found because no documents are indexed."
                chunks = []
            else:
                answer, chunks, retrieval_time, generation_time = pipeline.answer(prompt)
                elapsed = retrieval_time + generation_time
            placeholder.markdown(answer)
            if chunks:
                st.markdown("**Sources**")
                for chunk in chunks:
                    page = f" — page {chunk['page']}" if chunk.get("page") else ""
                    with st.expander(f"{chunk['source']}{page} • score {chunk['score']:.3f}"):
                        st.write(chunk["text"])
            if chunks:
                st.caption(f"Response time: {elapsed:.2f}s • Retrieval: {retrieval_time:.2f}s")
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": chunks})
        st.session_state.question_count += 1
        if chunks:
            st.session_state.response_times.append(elapsed)
    if st.button("Clear conversation"):
        st.session_state.messages = []

elif menu == "Documents":
    st.markdown("# Document Management")
    uploaded = st.file_uploader("Upload PDF, TXT or Markdown files", type=["pdf", "txt", "md", "markdown"], accept_multiple_files=True)
    if uploaded:
        with st.status("Indexing uploaded documents...", expanded=True) as status:
            for file in uploaded:
                target = config.UPLOAD_DIR / file.name
                target.write_bytes(file.getbuffer())
                try:
                    doc = load_document(target)
                    existing_hashes = {m.get("document_hash") for m in pipeline.store.metadata} if pipeline.store.metadata else set()
                    if doc["hash"] in existing_hashes:
                        st.write(f"Skipped duplicate: {file.name}")
                        continue
                    doc_chunks = make_chunks(doc, st.session_state.chunk_size, st.session_state.overlap)
                    all_chunks = pipeline.store.metadata + doc_chunks if pipeline.store.metadata else doc_chunks
                    embeddings = pipeline.model.encode([c["text"] for c in all_chunks], normalize_embeddings=True, show_progress_bar=False)
                    pipeline.store.build(embeddings, all_chunks)
                    st.write(f"Indexed: {file.name} ({doc['page_count']} page(s), {len(doc_chunks)} chunks)")
                except Exception as exc:
                    st.write(f"Error: {file.name}: {exc}")
            status.update(label="Document indexing complete", state="complete")
        st.rerun()

    if st.session_state.indexed_docs:
        docs = []
        for source in st.session_state.indexed_docs:
            matches = [m for m in pipeline.store.metadata if m["source"] == source]
            path = next((Path(m["source_path"] ) for m in matches if Path(m["source_path"]).exists()), None)
            docs.append({"Document": source, "Chunks": len(matches), "Size": f"{path.stat().st_size / 1024:.1f} KB" if path else "N/A"})
        st.dataframe(pd.DataFrame(docs), use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    if c1.button("Rebuild index", use_container_width=True):
        paths = list(config.SAMPLE_DIR.iterdir()) + list(config.UPLOAD_DIR.iterdir())
        chunks = []
        seen = set()
        for path in paths:
            if path.suffix.lower() in {".pdf", ".txt", ".md", ".markdown"}:
                try:
                    doc = load_document(path)
                    if doc["hash"] in seen:
                        continue
                    seen.add(doc["hash"])
                    chunks.extend(make_chunks(doc, st.session_state.chunk_size, st.session_state.overlap))
                except Exception:
                    pass
        if chunks:
            embeddings = pipeline.model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=False)
            pipeline.store.build(embeddings, chunks)
            st.success(f"Rebuilt index with {len(chunks)} chunks")
            st.rerun()
    if c2.button("Delete index", use_container_width=True):
        pipeline.store.index_path.unlink(missing_ok=True)
        pipeline.store.meta_path.unlink(missing_ok=True)
        st.session_state.chunk_count = 0
        st.session_state.indexed_docs = []
        st.success("Vector index deleted")
        st.rerun()

elif menu == "RAG Playground":
    st.markdown("# RAG Playground")
    question = st.text_input("Retrieval question", value="What is the attendance requirement?")
    top_k = st.slider("Top-K", 1, 10, st.session_state.top_k)
    if st.button("Run retrieval") and store_loaded:
        results, elapsed = pipeline.retrieve(question, top_k)
        st.caption(f"Retrieved {len(results)} chunks in {elapsed:.3f} seconds")
        for chunk in results:
            st.markdown(f"### Chunk {chunk['chunk_id']} • {chunk['source']}")
            st.caption(f"Similarity score: {chunk['score']:.4f} • Page: {chunk.get('page', 'Not applicable')}")
            st.write(chunk["text"])

elif menu == "Evaluation":
    st.markdown("# Evaluation Dashboard")
    if st.button("Run 15-case evaluation"):
        result = run_evaluation(pipeline, ROOT / "tests" / "evaluation_dataset.json", ROOT / "reports" / "evaluation_results.csv")
        st.session_state.evaluation = result
    result = st.session_state.get("evaluation")
    if result:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hit@K", f"{result['hit_at_k']:.1%}")
        c2.metric("MRR", f"{result['mrr']:.3f}")
        c3.metric("Passed", result["passed"])
        c4.metric("Failed", result["failed"])
        st.metric("Average retrieval time", f"{result['average_retrieval_time']:.3f}s")
        st.metric("Average generation time", f"{result['average_generation_time']:.3f}s")
        st.caption("Answer correctness uses case-specific required terms from the evaluation dataset; this is a reproducible automated check, not human judgment.")
        st.dataframe(pd.DataFrame(result["rows"]), use_container_width=True)
    else:
        st.info("Run the evaluation to calculate measured metrics from the test dataset.")

elif menu == "Settings":
    st.markdown("# Settings")
    st.session_state.chunk_size = st.number_input("Chunk size", 200, 2000, st.session_state.chunk_size, 100)
    st.session_state.overlap = st.number_input("Chunk overlap", 0, 500, st.session_state.overlap, 20)
    st.session_state.top_k = st.slider("Top-K retrieval", 1, 10, st.session_state.top_k)
    st.session_state.temperature = st.slider("Temperature", 0.0, 1.0, st.session_state.temperature, 0.05)
    st.session_state.max_tokens = st.number_input("Maximum generated tokens", 64, 1024, st.session_state.max_tokens, 64)
    st.session_state.context_window = st.number_input("Context window", 512, 8192, st.session_state.context_window, 256)
    available = ollama_models if ollama_ok else []
    choices = available or [st.session_state.llm_model]
    st.session_state.llm_model = st.selectbox("Local model", choices, index=choices.index(st.session_state.llm_model) if st.session_state.llm_model in choices else 0)
    st.info("Ollama connected" if ollama_ok else "Ollama unavailable; retrieval-only fallback remains active")

elif menu == "About":
    st.markdown("# About DocMind AI")
    st.markdown("**Developer:** Kishore S")
    st.markdown("DocMind AI answers questions from uploaded documents using Retrieval-Augmented Generation. It does not use external inference APIs.")
    st.markdown("### Technology stack")
    st.write("Python • Streamlit • PyPDF2 • LangChain splitters • Sentence Transformers • FAISS • Ollama • Pandas • ReportLab")
    st.markdown("### RAG explanation")
    st.write("A document is cleaned and split into chunks. Chunks are embedded and stored in FAISS. A question is embedded and matched to relevant chunks. The local language model receives the question and retrieved context.")
    st.markdown("### Limitations")
    st.write("Scanned PDFs require OCR; very large collections need a persistent server architecture; similarity is not calibrated answer accuracy; local CPU generation may be slow.")
