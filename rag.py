import os
import pickle
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

# Gemini client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Read PDF
pdf_path = "Unit - III (1).pdf"
reader = PdfReader(pdf_path)

text = ""

for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        text += page_text + "\n"

print("PDF loaded successfully!")

# Create chunks
chunk_size = 1000
overlap = 200

chunks = []
start = 0

while start < len(text):
    end = start + chunk_size
    chunks.append(text[start:end])
    start += chunk_size - overlap

print("Number of chunks:", len(chunks))

# Create embeddings
print("Creating embeddings...")

result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=chunks
)

embeddings = [item.values for item in result.embeddings]

print("Embeddings created successfully!")

# Save chunks and embeddings
with open("rag_data.pkl", "wb") as f:
    pickle.dump(
        {
            "chunks": chunks,
            "embeddings": embeddings
        },
        f
    )

print("RAG data saved successfully!")