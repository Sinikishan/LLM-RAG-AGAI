import streamlit as st
import subprocess
import re
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -----------------------------
# CLEAN OUTPUT FUNCTION
# -----------------------------
def clean_output(text):
    text = re.sub(r'\x1B[@-_][0-?]*[ -/]*[@-~]', '', text)
    return text.strip()

# -----------------------------
# LLM CALL FUNCTION
# -----------------------------
def ask_ollama(prompt):
    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt,
        text=True,
        capture_output=True
    )
    return clean_output(result.stdout)

# -----------------------------
# TITLE
# -----------------------------
st.title("AI Interview Assistant")

# -----------------------------
# INPUTS
# -----------------------------
role = st.text_input("Enter Job Role", "Data Analyst")
uploaded_file = st.file_uploader("Upload Resume or Job Description", type="pdf")

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# PDF TEXT EXTRACTION
# -----------------------------
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# -----------------------------
# TEXT CHUNKING
# -----------------------------
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_text(text)

# -----------------------------
# VECTOR STORE CREATION
# -----------------------------
def create_vector_store(chunks):
    embeddings = model.encode(chunks)
    dim = embeddings.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    return index, chunks

# -----------------------------
# RETRIEVAL FUNCTION
# -----------------------------
def retrieve_chunks(query, index, chunks, k=3):
    query_vector = model.encode([query])
    distances, indices = index.search(np.array(query_vector), k)

    retrieved = [chunks[i] for i in indices[0]]
    return " ".join(retrieved)

# -----------------------------
# PROCESS PDF
# -----------------------------
if uploaded_file:
    text = extract_text_from_pdf(uploaded_file)
    chunks = chunk_text(text)
    index, stored_chunks = create_vector_store(chunks)

    st.session_state["index"] = index
    st.session_state["chunks"] = stored_chunks

    st.success("Document processed successfully")

# -----------------------------
# GENERATE QUESTION
# -----------------------------
if "index" in st.session_state and st.button("Generate Question"):

    context = retrieve_chunks(
        role,
        st.session_state["index"],
        st.session_state["chunks"]
    )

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

# -----------------------------
# ANSWER AND EVALUATION
# -----------------------------
if "question" in st.session_state:

    answer = st.text_area("Your Answer")

    if st.button("Evaluate Answer"):

        retrieval_query = st.session_state["question"] + " " + answer

        context = retrieve_chunks(
            retrieval_query,
            st.session_state["index"],
            st.session_state["chunks"]
        )

        eval_prompt = f"""
        You are an expert interviewer.

        Context:
        {context}

        Question: {st.session_state['question']}
        Answer: {answer}

        Evaluate the answer strictly.

        Provide output in the following format.

        Score out of ten
        Strengths
        Areas for improvement
        Suggested better answer
        Follow up question

        If the answer is weak, request clarification.
        If the answer is strong, ask a deeper question.
        """

        feedback = ask_ollama(eval_prompt)

        st.write("Evaluation Result")
        st.write(feedback)