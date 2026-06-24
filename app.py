"""
PDF Question-Answering Chatbot
Streamlit app that lets users upload a PDF and ask questions about its content.
"""

import os
import tempfile

import streamlit as st
import pdfplumber
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate

# ── Load environment variables ────────────────────────────────────────────────
load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Q&A Chatbot",
    page_icon="📄",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title  { font-size: 2.2rem; font-weight: 700; color: #1a1a2e; }
    .subtitle    { font-size: 1rem; color: #555; margin-bottom: 1.5rem; }
    .section-hdr { font-size: 1.1rem; font-weight: 600; color: #16213e; margin-top: 1rem; }
    .answer-box  { background: #f0f4ff; border-left: 4px solid #4361ee;
                   padding: 1rem; border-radius: 6px; margin-top: 0.5rem; }
    .source-box  { background: #fff8e7; border-left: 4px solid #f4a261;
                   padding: 1rem; border-radius: 6px; margin-top: 0.5rem;
                   font-size: 0.9rem; white-space: pre-wrap; }
    .info-box    { background: #e8f5e9; border-left: 4px solid #43a047;
                   padding: 0.75rem; border-radius: 6px; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">📄 PDF Q&A Chatbot</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Upload any PDF — research paper, manual, or report — '
    'and ask questions about its content.</p>',
    unsafe_allow_html=True,
)

# ── Sidebar — Analytical Questions ───────────────────────────────────────────
with st.sidebar:
    st.header("📚 Analytical Notes")
    with st.expander("Why split text into chunks?", expanded=False):
        st.write(
            "Splitting is essential because embedding models have a maximum token limit "
            "(e.g., 8 192 tokens for text-embedding-ada-002). Large documents exceed this "
            "limit. Additionally, smaller chunks improve retrieval precision — when a user "
            "asks a question, only the most relevant chunk is returned instead of the entire "
            "document, leading to more focused and accurate answers."
        )
    with st.expander("What if we embed the whole doc as one vector?", expanded=False):
        st.write(
            "Embedding the entire document as a single vector would produce one averaged "
            "representation that blurs all topics together. Similarity search would then "
            "compare the query against this single blurry vector, making it impossible to "
            "pinpoint which part of the document is actually relevant. You would lose "
            "retrieval granularity entirely, and answers would either be too vague or miss "
            "the relevant content altogether."
        )
    st.markdown("---")
    st.caption("Built with LangChain · FAISS · OpenAI · Streamlit")

# ── Step 1 — PDF Upload ───────────────────────────────────────────────────────
st.markdown('<p class="section-hdr">Step 1 — Upload your PDF</p>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file is not None:

    # ── Step 2 — Extract text with pdfplumber ─────────────────────────────────
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    with st.spinner("Extracting text from PDF…"):
        full_text = ""
        with pdfplumber.open(tmp_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"

    os.unlink(tmp_path)   # clean up temp file

    if not full_text.strip():
        st.error("Could not extract any text from this PDF. It may be scanned/image-based.")
        st.stop()

    st.markdown('<p class="section-hdr">Extracted Text Preview</p>', unsafe_allow_html=True)
    st.text_area("First 1 000 characters", full_text[:1000], height=160)
    st.markdown(
        f'<div class="info-box">✅ Extracted <b>{len(full_text):,}</b> characters '
        f'from <b>{uploaded_file.name}</b></div>',
        unsafe_allow_html=True,
    )

    # ── Step 3 — Chunk the text ───────────────────────────────────────────────
    with st.spinner("Splitting text into chunks…"):
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
        raw_chunks = splitter.split_text(full_text)
        documents  = [Document(page_content=c) for c in raw_chunks]

    st.markdown(
        f'<div class="info-box">✂️ Created <b>{len(documents)}</b> chunks '
        f'(size 500, overlap 80)</div>',
        unsafe_allow_html=True,
    )

    # ── Step 4 — Embeddings + FAISS ───────────────────────────────────────────
    with st.spinner("Generating embeddings and building vector database…"):
        embeddings = OpenAIEmbeddings()
        vector_db  = FAISS.from_documents(documents, embeddings)

    st.markdown(
        '<div class="info-box">🗄️ FAISS vector database ready.</div>',
        unsafe_allow_html=True,
    )

    # ── Step 5 — Retriever (k=3) ──────────────────────────────────────────────
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # ── Step 6 — Prompt + QA chain ────────────────────────────────────────────
    PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the
context provided below. If the answer is not in the context, reply with exactly:
"I don't know"

Limit your answer to a maximum of 150 words.

Context:
{context}

Question: {question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm    = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    def get_source_chunk(docs):
        return docs[0].page_content if docs else "No source chunk found."

    # Retrieve docs once, pass them to both the LLM chain and the source extractor
    retrieve_docs = RunnableLambda(lambda x: retriever.invoke(x["question"]))

    chain = (
        RunnableParallel(
            question=RunnablePassthrough(),
            docs=retrieve_docs,
        )
        | RunnableParallel(
            answer=(
                RunnableParallel(
                    context=RunnableLambda(lambda x: format_docs(x["docs"])),
                    question=RunnableLambda(lambda x: x["question"]["question"]),
                )
                | prompt
                | llm
                | StrOutputParser()
            ),
            source=RunnableLambda(lambda x: get_source_chunk(x["docs"])),
        )
    )

    # ── Step 7 — Q&A Interface ────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<p class="section-hdr">Step 2 — Ask a Question</p>', unsafe_allow_html=True)
    question = st.text_input(
        "Type your question about the PDF:",
        placeholder="e.g. What is the main topic of this document?",
    )

    if question:
        with st.spinner("Thinking…"):
            result = chain.invoke({"question": question})

        st.markdown('<p class="section-hdr">💬 Answer</p>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="answer-box">{result["answer"]}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<p class="section-hdr">📌 Source Chunk Used</p>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="source-box">{result["source"]}</div>',
            unsafe_allow_html=True,
        )

else:
    st.info("👆 Please upload a PDF file to get started.")
