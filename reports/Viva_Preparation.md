# DocMind AI — Viva Preparation

1. **What is RAG?** Retrieval-Augmented Generation retrieves relevant context before asking a language model to generate an answer.
2. **Why use RAG instead of model training?** It avoids retraining and keeps answers connected to the current document collection.
3. **What are embeddings?** Dense numeric vectors that represent text meaning.
4. **What is semantic search?** Search based on meaning rather than exact keyword matches.
5. **Why use FAISS?** It provides efficient local approximate or exact similarity search.
6. **What is cosine similarity?** A measure of similarity between vector directions; the app normalizes vectors and uses inner product.
7. **Why split documents into chunks?** Chunks fit retrieval and model context limits and increase passage-level relevance.
8. **Why use chunk overlap?** Overlap preserves information that crosses chunk boundaries.
9. **What is Top-K retrieval?** Selecting the K chunks with the highest similarity scores.
10. **Why use a local LLM?** Privacy, offline operation and no paid inference API.
11. **What is Ollama?** A local runtime for downloading and serving open language models.
12. **What is hallucination?** A model-generated statement unsupported by evidence.
13. **How are hallucinations reduced?** Grounded prompts, strict instructions, source citations and unsupported-answer fallback.
14. **How are source citations generated?** Each retrieved metadata record retains source filename and PDF page number.
15. **How is retrieval accuracy measured?** Hit@K and Mean Reciprocal Rank against expected sources.
16. **What is Hit@K?** The fraction of questions for which the expected source appears in the Top-K results.
17. **What is MRR?** The mean inverse rank of the first relevant retrieved document.
18. **RAG versus fine-tuning?** RAG supplies changing evidence at query time; fine-tuning changes model behavior or knowledge weights.
19. **What happens if evidence is absent?** The system tells the user the information could not be found.
20. **What is retrieval-only mode?** An extractive fallback shown when Ollama or the selected model is unavailable.
21. **Why all-MiniLM-L6-v2?** It is lightweight, efficient and suitable for CPU semantic retrieval.
22. **Why not use hardcoded answers?** The app indexes documents and retrieves evidence at runtime.
23. **How are PDF pages identified?** PyPDF2 extracts text page-by-page and stores the page number in chunk metadata.
24. **How are duplicate documents detected?** SHA-256 hashes identify identical files.
25. **What are project limitations?** OCR, CPU latency, context limits, metadata quality and non-calibrated similarity scores.
26. **How can it scale?** Add persistent databases, reranking, OCR, authentication and distributed serving.
27. **How does document ingestion work?** Load → clean → chunk → embed → normalize → store in FAISS.
28. **How does question answering work?** Embed question → retrieve chunks → construct prompt → invoke Ollama → render answer and citations.
29. **Why is temperature low?** 0.1 reduces randomness for evidence-focused answers.
30. **What is the complete workflow?** Upload or select documents, build the index, ask a question, retrieve Top-K context, generate or fallback, and display sources.
