import streamlit as st
import os
import pdfplumber
import hashlib
import tempfile
import glob
import chromadb
import numpy as np
import pickle

from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import pipeline

try:
    import tiktoken
    tokenizer = tiktoken.get_encoding("cl100k_base")
except ImportError:
    tokenizer = None

st.set_page_config(layout="wide", page_title="Tender RAG Q&A")

# Constants & global cache
PDF_DIR = tempfile.gettempdir() + "/rag_uploaded_pdfs"
os.makedirs(PDF_DIR, exist_ok=True)
CHROMA_COLLECTION = "tender_docs"
BIOENCODER_MODEL = "all-MiniLM-L6-v2"
CROSSENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GEN_MODEL = "google/flan-t5-base"
CHUNK_SIZE = 500

if "cross_encoder_cache" not in st.session_state:
    st.session_state.cross_encoder_cache = {}

# --- Helper functions --

def content_hash(text):
    """Deterministic SHA256 chunk ID."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def split_chunks(text, chunk_size=CHUNK_SIZE):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]

def get_sentence_spans(text):
    import re
    return re.split(r'(?<=[.!?\n])\s+', text)

def pdfs_to_chunks(pdf_dir):
    chunks = []
    pdf_paths = glob.glob(os.path.join(pdf_dir, "*.pdf"))
    for pdf_path in pdf_paths:
        with pdfplumber.open(pdf_path) as pdf:
            full_text = ""
            for page in pdf.pages:
                full_text += page.extract_text() or ""
            for chunk in split_chunks(full_text, CHUNK_SIZE):
                if chunk.strip():
                    chunk_id = content_hash(chunk)
                    chunks.append({
                        "id": chunk_id,
                        "doc": os.path.basename(pdf_path),
                        "text": chunk
                    })
    return chunks

def index_chunks_with_chroma(chunks, encoder, collection_name=CHROMA_COLLECTION):
    client = chromadb.Client()
    collection = client.get_or_create_collection(collection_name)
    # Query for existing IDs (skip existing)
    try:
        existing = collection.get(ids=[chunk['id'] for chunk in chunks])
        existing_ids = set(existing["ids"])
    except Exception:
        existing_ids = set()
    new_chunks = [chunk for chunk in chunks if chunk['id'] not in existing_ids]
    if new_chunks:
        embeddings = encoder.encode([chunk['text'] for chunk in new_chunks], convert_to_numpy=True)
        collection.add(
            documents=[chunk['text'] for chunk in new_chunks],
            ids=[chunk['id'] for chunk in new_chunks],
            metadatas=[{"doc": chunk["doc"]} for chunk in new_chunks],
            embeddings=embeddings,
        )
    return client, collection, len(new_chunks), len(chunks)-len(new_chunks)

def dense_retrieve(query, encoder, collection, top_k):
    query_emb = encoder.encode([query], convert_to_numpy=True)[0]
    results = collection.query(query_embeddings=query_emb, n_results=top_k)
    chunk_dicts = [
        {"id": id_, "text": doc, "doc": meta['doc']}
        for id_, doc, meta in zip(results['ids'], results['documents'], results['metadatas'])
    ]
    return chunk_dicts

def cross_encoder_rerank(query, passages, cross_encoder, m, cache):
    reranked = []
    for passage in passages[:m]:
        cache_key = (query, passage['id'])
        if cache_key in cache:
            score = cache[cache_key]
        else:
            score = float(cross_encoder.predict([[query, passage['text']]]))
            cache[cache_key] = score
        reranked.append((score, passage))
    reranked.sort(reverse=True, key=lambda x: x[0])
    return reranked

def token_budget_summarize(passages, prompt, token_limit=2048):
    if tokenizer:
        budget = token_limit
        assembled = ""
        for passage in passages:
            text = passage['text']
            tokens = len(tokenizer.encode(text))
            if budget - tokens < 0:
                break
            assembled += text + "\n"
            budget -= tokens
        return f'{prompt}\nContext:\n{assembled}'
    else:
        words = 0
        budget = token_limit * 0.75
        assembled = ""
        for passage in passages:
            text = passage['text']
            chunk_words = len(text.split())
            if words + chunk_words > budget:
                break
            assembled += text + "\n"
            words += chunk_words
        return f'{prompt}\nContext:\n{assembled}'

def answer_and_citations(query, passages, gen_pipeline, low_conf_threshold, output_tokens):
    assembled_text = " ".join([p['text'] for p in passages])
    prompt = f"Query: {query}\nContext: {assembled_text}\nAnswer:"
    gen = gen_pipeline(prompt, max_new_tokens=output_tokens)
    answer_text = gen[0]['generated_text'] if isinstance(gen, list) else gen
    sentences = get_sentence_spans(answer_text)
    citations = []
    for sent in sentences:
        best_pass, best_score = None, 0
        for p in passages:
            overlap = len(set(sent.split()) & set(p['text'].split())) / (len(set(sent.split())) + 1e-5)
            if overlap > best_score:
                best_pass, best_score = p, overlap
        low_conf = best_score < low_conf_threshold
        citations.append({
            "sentence": sent,
            "chunk_id": best_pass['id'] if best_pass else None,
            "doc": best_pass['doc'] if best_pass else None,
            "low_confidence": low_conf
        })
    return answer_text, citations

# --- Streamlit UI ---
st.title("Tender Document RAG Q&A (PDF, Chroma, Cross-Encoder, Generation)")

with st.sidebar:
    st.header("Settings")
    dense_topk = st.slider("Dense retrieval top-k", 5, 50, 25, 1)
    rerank_m = st.slider("Cross-encoder rerank M", 3, 15, 5, 1)
    conf_thresh = st.slider("Low confidence threshold", 0.05, 0.5, 0.25, 0.01)
    input_tokens = st.slider("Max input context tokens", 256, 2048, 1024, 32)
    output_tokens = st.slider("Max output tokens", 32, 512, 256, 8)
    st.write("Upload PDFs (multiple):")
    pdfs = st.file_uploader("PDF files", accept_multiple_files=True, type=['pdf'])

if pdfs:
    # Save PDFs
    for pdf in pdfs:
        pdf_path = os.path.join(PDF_DIR, pdf.name)
        if not os.path.exists(pdf_path) or os.path.getsize(pdf_path) == 0:
            with open(pdf_path, "wb") as f:
                f.write(pdf.read())
    st.sidebar.success(f"{len(pdfs)} PDF(s) uploaded.")

st.markdown("#### Enter your query below:")

query = st.text_area("Query", value="What is the deadline for submission of tenders?", height=80)
run = st.button("Run Retrieval & Generate Answer")

if run and query.strip():
    # Load models (cache for perf)
    bi_encoder = st.session_state.get("bi_encoder")
    cross_encoder = st.session_state.get("cross_encoder")
    gen_pipeline = st.session_state.get("gen_pipeline")
    if not bi_encoder:
        with st.spinner("Loading Bi-Encoder..."):
            bi_encoder = SentenceTransformer(BIOENCODER_MODEL)
            st.session_state.bi_encoder = bi_encoder
    if not cross_encoder:
        with st.spinner("Loading Cross-Encoder..."):
            cross_encoder = CrossEncoder(CROSSENCODER_MODEL)
            st.session_state.cross_encoder = cross_encoder
    if not gen_pipeline:
        with st.spinner("Loading Generation Model..."):
            gen_pipeline = pipeline('text2text-generation', model=GEN_MODEL)
            st.session_state.gen_pipeline = gen_pipeline

    with st.spinner("Processing PDFs..."):
        chunks = pdfs_to_chunks(PDF_DIR)
    st.write(f"Loaded/chunked {len(chunks)} passages from PDFs.")

    with st.spinner("Indexing chunks to Chroma..."):
        client, collection, new_count, skipped_count = index_chunks_with_chroma(chunks, bi_encoder)
    st.write(f"Indexed {new_count} new. Skipped {skipped_count} already present.")

    with st.spinner(f"Dense retrieving {dense_topk}..."):
        dense_results = dense_retrieve(query, bi_encoder, collection, top_k=dense_topk)
    st.write(f"Retrieved {len(dense_results)} chunks.")

    with st.spinner(f"Cross-encoder reranking (M={rerank_m})..."):
        reranked = cross_encoder_rerank(query, dense_results, cross_encoder, rerank_m, st.session_state.cross_encoder_cache)
    selected_chunks = [p for (score, p) in reranked]

    st.write("Token-budget assembling context...")
    prompt = f"Please answer: {query}"
    context = token_budget_summarize(selected_chunks, prompt, token_limit=input_tokens)

    with st.spinner(f"Generating answer ({output_tokens} max tokens)..."):
        answer, citations = answer_and_citations(query, selected_chunks, gen_pipeline, conf_thresh, output_tokens)
    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sentence-Level Citations & Confidence")
    for c in citations:
        icon = "⚠️" if c["low_confidence"] else "✅"
        st.markdown(f"- {icon} **{c['sentence']}**  <br/>Chunk: `{c['chunk_id']}` (<i>{c['doc']}</i>)", unsafe_allow_html=True)

    # Optionally allow cache download for session
    if st.button("Download Cross-Encoder Score Cache"):
        cache_bytes = pickle.dumps(st.session_state.cross_encoder_cache)
        st.download_button("Download Cache", data=cache_bytes, file_name="cross_encoder_cache.pkl")  
