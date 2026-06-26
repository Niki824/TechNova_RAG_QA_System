import os
os.environ["TRANSFORMERS_NO_TF"] = "1"

import streamlit as st
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

st.set_page_config(
    page_title="RAG Based Q&A System",
    layout="wide"
)

st.title("TechNova RAG-Based Q&A System")
st.write("Upload a PDF or TXT document and ask questions based on its content.")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QA_MODEL = "google/flan-t5-base"


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource
def load_qa_model():
    tokenizer = AutoTokenizer.from_pretrained(QA_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(QA_MODEL)
    return tokenizer, model


embedding_model = load_embedding_model()
tokenizer, qa_model = load_qa_model()


def read_pdf(file):
    reader = PdfReader(file)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def read_txt(file):
    return file.read().decode("utf-8")


def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def create_faiss_index(chunks):
    embeddings = embedding_model.encode(chunks)
    embeddings = np.array(embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index, embeddings


def retrieve_chunks(question, chunks, index, top_k=3):
    question_embedding = embedding_model.encode([question])
    question_embedding = np.array(question_embedding).astype("float32")

    distances, indices = index.search(question_embedding, top_k)

    retrieved = []
    for idx in indices[0]:
        if idx < len(chunks):
            retrieved.append(chunks[idx])

    return retrieved


def generate_answer(question, context):
    prompt = f"""Answer the question clearly in 2 to 3 sentences using only the context below.Do not give a one-word answer.Context:{context}Question:{question}Answer:"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )

    with torch.no_grad():
        outputs = qa_model.generate(
            inputs["input_ids"],
            max_length=250,min_length=30,
            num_beams=4,
            early_stopping=True
        )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer


uploaded_file = st.file_uploader("Upload your document", type=["pdf", "txt"])

if uploaded_file is not None:
    if uploaded_file.name.endswith(".pdf"):
        document_text = read_pdf(uploaded_file)
    else:
        document_text = read_txt(uploaded_file)

    st.success("Document uploaded successfully!")

    chunks = chunk_text(document_text)
    index, embeddings = create_faiss_index(chunks)

    st.write(f"Total Chunks Created: {len(chunks)}")
    st.write(f"Embedding Dimension: {embeddings.shape[1]}")

    question = st.text_input("Ask a question about the document:")

    if st.button("Get Answer"):
        if question.strip() == "":
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching document and generating answer..."):
                retrieved_chunks = retrieve_chunks(question, chunks, index)
                context = "\n\n".join(retrieved_chunks)
                answer = generate_answer(question, context)

            st.subheader("AI Answer")
            st.success(answer)

            st.subheader("Retrieved Context")
            for i, chunk in enumerate(retrieved_chunks, start=1):
                st.markdown(f"**Chunk {i}:**")
                st.info(chunk)
else:
    st.info("Please upload a PDF or TXT document to begin.")