from flask import Flask, render_template, request, jsonify
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import subprocess

app = Flask(__name__)

# ===== Load FAQ data =====
with open("ktek.json", "r", encoding="utf-8") as f:
    faqs = json.load(f)

# ===== Prepare embeddings =====
model_embed = SentenceTransformer("all-MiniLM-L6-v2")
questions = [item["question"] for item in faqs]
answers = [item["answer"] for item in faqs]
embeddings = model_embed.encode(questions, convert_to_numpy=True)

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

print("✅ K Tek Chatbot running on http://127.0.0.1:5000")

# ===== Function to query Ollama =====
def ask_llama(prompt):
    try:
        result = subprocess.run(
            ["ollama", "run", "dolphin-llama3"],  # You can also use "p" or "llama3"
            input=prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60
        )
        return result.stdout.decode("utf-8").strip()
    except Exception as e:
        return f"(LLM Error: {e})"

# ===== Route for chatbot page =====
@app.route("/")
def home():
    return render_template("index.html")

# ===== Chat API =====
@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.json["message"]

    # Compare user question with K Tek FAQ
    user_embed = model_embed.encode([user_msg], convert_to_numpy=True)
    D, I = index.search(user_embed, 1)
    best_match_idx = I[0][0]
    similarity = 1 / (1 + D[0][0])  # Convert distance to similarity (0–1 range)

    # If question matches K Tek data
    if similarity > 0.80:
        answer = answers[best_match_idx] + "  📚(From K Tek Data)"
    else:
        answer = ask_llama(user_msg) + "  🧠(From AI Model)"

    return jsonify({"reply": answer})

if __name__ == "__main__":
    app.run(debug=True)
