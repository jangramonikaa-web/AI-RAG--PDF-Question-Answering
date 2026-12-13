import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

st.title("📄 PDF Q&A")
st.write("Upload a PDF and ask questions from it.")

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    st.success("PDF uploaded successfully! ✅")
    st.write("Extracted text length:", len(text))


    question = st.text_input(
        "Ask a question about the PDF:"
    )

    if question:

        prompt = f"""
Answer the question using only the information from the PDF below.

PDF CONTENT:
{text}

QUESTION:
{question}

If the answer is not present in the PDF, say:
"Sorry, I could not find this information in the PDF."
"""

        response = client.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt
        )

        st.subheader("Answer:")
        st.write(response.text)