import streamlit as st
import subprocess
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

st.title("AI Interview Assistant")

role = st.text_input("Enter Job Role", "Data Analyst")
uploaded_file = st.file_uploader("Upload Resume or Job Description", type="pdf")

model = SentenceTransformer('all-MiniLM-L6-v2')

def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_text(text)

def create_vector_store(chunks):
    embeddings = model.encode(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index, chunks

def retrieve_chunks(query, index, chunks, k=3):
    query_vector = model.encode([query])
    distances, indices = index.search(np.array(query_vector), k)
    return " ".join([chunks[i] for i in indices[0]])

def ask_ollama(prompt):
    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt,
        text=True,
        capture_output=True
    )
    return result.stdout

if uploaded_file:
    text = extract_text_from_pdf(uploaded_file)
    chunks = chunk_text(text)
    index, stored_chunks = create_vector_store(chunks)

    if st.button("Generate Question"):
        context = retrieve_chunks(role, index, stored_chunks)

        prompt = f"""
        You are an interviewer.

        Context:
        {context}

        Ask one interview question for {role}.
        """

        question = ask_ollama(prompt)
        st.session_state["question"] = question

        st.write("Question")
        st.write(question)

if "question" in st.session_state:

    answer = st.text_area("Your Answer")

    if st.button("Evaluate Answer"):

        retrieval_query = st.session_state["question"] + " " + answer
        context = retrieve_chunks(retrieval_query, index, stored_chunks)

        eval_prompt = f"""
        You are an expert interviewer.

        Context:
        {context}

        Question: {st.session_state['question']}
        Answer: {answer}

        Evaluate the answer and provide structured feedback.
        """

        feedback = ask_ollama(eval_prompt)

        st.write("Evaluation Result")
        st.write(feedback)