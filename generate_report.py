from pathlib import Path
import csv

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parent

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleCenter", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#172554")))
styles.add(ParagraphStyle(name="H2Custom", parent=styles["Heading2"], textColor=colors.HexColor("#3730a3")))

out = ROOT / "reports" / "Project_Report.pdf"
out.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(out), pagesize=A4, rightMargin=50, leftMargin=50, topMargin=50, bottomMargin=50)
story = []

story += [Spacer(1, 0.7*inch), Paragraph("DocMind AI", styles["TitleCenter"]),
          Paragraph("Document Q&amp;A Assistant Using Retrieval-Augmented Generation", styles["TitleCenter"]),
          Spacer(1, 0.25*inch), Paragraph("Developer: Kishore S", styles["Normal"]),
          Paragraph("Purpose: Artificial Intelligence / Machine Learning Capstone Project", styles["Normal"]),
          Spacer(1, 0.4*inch)]

story += [Paragraph("Abstract", styles["H2Custom"]),
          Paragraph("DocMind AI is a local document question-answering system using retrieval-augmented generation. It extracts and chunks PDF, TXT and Markdown documents, creates Sentence Transformer embeddings, stores them in FAISS, retrieves relevant passages and sends grounded context to an Ollama-hosted language model. If the model is unavailable, the interface provides labelled extractive excerpts. Eight synthetic college-policy documents are included because network-provided authentic documents were not required or verified.", styles["Normal"]),
          Paragraph("Problem Statement and Objectives", styles["H2Custom"]),
          Paragraph("Organizations manage large collections of policies and manuals whose information is difficult to search manually. The objectives are to implement a genuine local RAG pipeline, show document-grounded citations, support practical document management, prevent unsupported answers and measure retrieval quality without external inference APIs.", styles["Normal"]),
          Paragraph("Technology Stack", styles["H2Custom"]),
          Paragraph("Python 3.12; Streamlit; PyPDF2; LangChain text splitters; Sentence Transformers all-MiniLM-L6-v2; FAISS; Ollama; Llama 3.2 1B; Pandas; and ReportLab.", styles["Normal"]),
          PageBreak()]

story += [Paragraph("System Architecture", styles["H2Custom"]),
          Paragraph("Document → Extraction/Cleaning → 800-character chunks with 120-character overlap → Embeddings → FAISS index → Question embedding → Top-K retrieval → Grounded prompt → Ollama → Answer + citations", styles["Normal"]),
          Spacer(1, 0.15*inch), Paragraph("Methodology", styles["H2Custom"]),
          Paragraph("Text is extracted page-by-page where page metadata exists. Recursive character splitting creates meaningful passages. all-MiniLM-L6-v2 generates 384-dimensional vectors. The vectors are normalized and stored in an IndexFlatIP FAISS index. Query vectors use the same normalization and retrieve the Top-K passages. A strict system prompt requires evidence-only answers and source references.", styles["Normal"]),
          Paragraph("Component Choices", styles["H2Custom"]),
          Paragraph("MiniLM-L6-v2 is lightweight for CPU-only laptops. FAISS provides local semantic search and persistent metadata. Ollama enables offline inference. Llama 3.2 1B is the default due to the 8 GB memory constraint; Llama 3.2 3B remains a configurable alternative.", styles["Normal"]),
          Paragraph("Evaluation and Results", styles["H2Custom"])]

csv_path = ROOT / "reports" / "evaluation_results.csv"
if csv_path.exists():
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    total = len(rows)
    passed = sum(r["status"] == "PASS" for r in rows)
    hit = sum(int(r["hit_at_k"]) for r in rows) / total if total else 0
    mrr_values = [float(r["reciprocal_rank"]) for r in rows]
    mrr = sum(mrr_values) / total if total else 0
    story.append(Paragraph(f"The measured 15-case run contains {total} cases: {passed} passed and {total-passed} failed. Retrieval Hit@K is {hit:.1%}; Mean Reciprocal Rank is {mrr:.3f}. Generated CSV: reports/evaluation_results.csv. Correctness uses required answer terms declared in the dataset.", styles["Normal"]))
else:
    story.append(Paragraph("Evaluation results are not yet available. Run the Evaluation page or evaluation script, then regenerate this report to include actual measured values.", styles["Normal"]))

story += [Paragraph("Limitations and Conclusion", styles["H2Custom"]),
          Paragraph("The system is limited by CPU latency, Ollama availability, PDF text quality, context window size and similarity not being calibrated accuracy. Scanned PDFs require OCR. The synthetic dataset is clearly fictional and must not be presented as institutional policy. Despite these limits, DocMind AI demonstrates a complete, locally runnable RAG workflow with retrieval, citations and a documented fallback.", styles["Normal"]),
          Paragraph("Future Enhancements", styles["H2Custom"]),
          Paragraph("Future work can add OCR, hybrid retrieval, reranking, conversational memory, role-based access, multilingual embeddings, telemetry and a production database.", styles["Normal"])]

doc.build(story)
print(out)
