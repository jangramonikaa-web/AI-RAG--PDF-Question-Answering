import os
import pickle
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Load RAG data
with open("rag_data.pkl", "rb") as f:
    data = pickle.load(f)

chunks = data["chunks"]
embeddings = np.array(data["embeddings"])

# Page settings
st.set_page_config(
    page_title="PDF Q&A Assistant",
    page_icon="📚"
)

st.title("📚 PDF Q&A Assistant")
st.write("Ask questions about your PDF.")

# Question box
question = st.text_input(
    "Ask a question about the PDF:"
)

if question:

    with st.spinner("Searching the PDF..."):

        # Create question embedding
        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=question
        )

        question_embedding = np.array(
            result.embeddings[0].values
        )

        # Calculate similarity
        similarities = []

        for i, embedding in enumerate(embeddings):

            similarity = np.dot(
                question_embedding,
                embedding
            ) / (
                np.linalg.norm(question_embedding)
                * np.linalg.norm(embedding)
            )

            similarities.append(
                (similarity, i)
            )

        # Sort by similarity
        similarities.sort(reverse=True)

        # Get top 5 chunks
        top_chunks = [
            chunks[i]
            for score, i in similarities[:5]
        ]

        # Create context
        context = "\n\n".join(top_chunks)

        # Prompt
        prompt = f"""
You are a PDF question-answering assistant.

Answer the QUESTION using ONLY the information
present in the PDF CONTEXT.

Rules:
1. Do not use outside knowledge.
2. Do not make up information.
3. If the answer is not present in the context, say:
"Sorry, I could not find this information in the PDF."
4. Give a clear and easy-to-understand answer.
5. If there are multiple relevant points, include them all.

PDF CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

        # Generate answer
        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt
        )

    st.subheader("Answer")
    st.write(response.text)