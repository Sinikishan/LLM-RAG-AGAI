import streamlit as st
import subprocess
import re

def clean_output(text):
    text = re.sub(r'\x1B[@-_][0-?]*[ -/]*[@-~]', '', text)
    return text.strip()

def ask_ollama(prompt):
    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt,
        text=True,
        capture_output=True
    )
    return clean_output(result.stdout)

st.title("AI Interview Assistant")

role = st.text_input("Enter Job Role", "Data Analyst")
context = st.text_area("Paste Resume or Job Description")

if st.button("Generate Question"):
    prompt = f"""
    You are an interviewer.

    Based on this context:
    {context}

    Ask one interview question for the role: {role}.
    """

    question = ask_ollama(prompt)
    st.session_state["question"] = question

    st.write("Question")
    st.write(question)

if "question" in st.session_state:

    answer = st.text_area("Your Answer")

    if st.button("Evaluate Answer"):

        eval_prompt = f"""
        You are an expert interviewer.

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
