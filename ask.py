import os
import pickle
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()

# Gemini client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Load saved RAG data
with open("rag_data.pkl", "rb") as f:
    data = pickle.load(f)

chunks = data["chunks"]
embeddings = np.array(data["embeddings"])

print("RAG data loaded successfully!")
print("Number of chunks:", len(chunks))

# Ask question
question = input("Ask a question about the PDF: ")

print("Creating question embedding...")

result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=question
)

question_embedding = np.array(result.embeddings[0].values)

print("Question embedding created!")

# Calculate similarity
similarities = []

for i, embedding in enumerate(embeddings):
    similarity = np.dot(question_embedding, embedding) / (
        np.linalg.norm(question_embedding) *
        np.linalg.norm(embedding)
    )

    similarities.append((similarity, i))

# Sort by similarity
similarities.sort(reverse=True)

# Get top 3 chunks
top_chunks = [
    chunks[i]
    for score, i in similarities[:5]
]

print("Relevant chunks retrieved:", len(top_chunks))

# Create context
context = "\n\n".join(top_chunks)

print("Sending information to Gemini...")

prompt = f"""
You are a PDF question-answering assistant.

Your task is to answer the QUESTION using ONLY the information present in the PDF CONTEXT below.

Rules:
1. Do not use outside knowledge.
2. Do not make up or guess information.
3. If the answer is clearly present, give a clear and complete answer.
4. If the answer is only partially present, answer only what is supported by the context.
5. If the answer is not present in the context, say exactly:
"Sorry, I could not find this information in the PDF."
6. Keep the answer easy to understand.
7. If the PDF lists multiple points, include all relevant points.

PDF CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""


response = client.models.generate_content(
    model="gemini-flash-latest",
    contents=prompt
)

print("\n==============================")
print("ANSWER")
print("==============================")
print(response.text)