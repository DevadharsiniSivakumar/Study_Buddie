import os
import glob
import time
import numpy as np
import ollama
import torch
from pypdf import PdfReader
from diffusers import StableDiffusionPipeline

# ⚠️ Ungakitta 'ollama list'-la irukura exact model names-ah inga set pannunga
EMBEDDING_MODEL = "nomic-embed-text:latest"
LLM_MODEL = "Llama-3.2-1B-Instruct-GGUF:latest"
SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"

DOCS_FOLDER = "docs"
OUTPUT_FOLDER = "outputs"

# Lazy load Stable Diffusion pipeline (memory save panna, diagram kekkumbodhu mattum load aagum)
sd_pipe = None


def get_sd_pipeline():
    global sd_pipe
    if sd_pipe is None:
        print("\n🎨 Loading Stable Diffusion model (first time konjam time edukkum)...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        sd_pipe = StableDiffusionPipeline.from_pretrained(
            SD_MODEL_ID,
            torch_dtype=dtype,
            safety_checker=None,
        ).to(device)
        print(f"✅ Stable Diffusion loaded on {device.upper()}!\n")
    return sd_pipe


def extract_text_from_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    text = ""
    if ext == ".pdf":
        reader = PdfReader(file_path)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n[Page {page_num + 1}]\n{page_text}"
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    return text


def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def cosine_similarity(a, b):
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def build_vector_db(folder_path):
    os.makedirs(folder_path, exist_ok=True)
    files = glob.glob(os.path.join(folder_path, "*.pdf")) + glob.glob(
        os.path.join(folder_path, "*.txt")
    )

    if not files:
        print(f"⚠️ '{folder_path}' folder-la endha PDF or TXT file-um illa.")
        return []

    vector_db = []
    print(f"Found {len(files)} file(s). Indexing started...\n")

    for file_path in files:
        filename = os.path.basename(file_path)
        print(f"📄 Reading: {filename}...")
        raw_text = extract_text_from_file(file_path)

        if not raw_text.strip():
            print(f"   ⚠️ No readable text in {filename}, skipping.")
            continue

        chunks = chunk_text(raw_text)
        for chunk in chunks:
            response = ollama.embed(model=EMBEDDING_MODEL, input=chunk)
            embedding = np.array(response["embeddings"][0], dtype=np.float32)
            vector_db.append((filename, chunk, embedding))

        print(f"   ✅ Indexed {len(chunks)} chunks from {filename}")

    return vector_db


def retrieve_context(user_query, vector_db, top_n=4):
    query_resp = ollama.embed(model=EMBEDDING_MODEL, input=user_query)
    query_vec = np.array(query_resp["embeddings"][0], dtype=np.float32)

    scored_chunks = []
    for filename, chunk_text_val, emb_vec in vector_db:
        score = cosine_similarity(query_vec, emb_vec)
        scored_chunks.append((score, filename, chunk_text_val))

    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    top_k = scored_chunks[:top_n]

    context_blocks = []
    sources_used = set()
    for score, filename, text_val in top_k:
        sources_used.add(filename)
        context_blocks.append(f"Source ({filename}):\n{text_val}")

    return "\n\n---\n\n".join(context_blocks), sorted(sources_used)


def wants_visual(query):
    visual_keywords = [
        "diagram",
        "architecture",
        "flowchart",
        "draw",
        "image",
        "picture",
        "visual",
        "visualize",
        "illustration",
        "sketch",
    ]
    q_lower = query.lower()
    return any(word in q_lower for word in visual_keywords)


def generate_diagram_from_context(user_query, context_str):
    # Step 1: Ollama context-ah padichitu Stable Diffusion-ku yetha visual prompt create pannum
    prompt_gen_system = (
        "You convert technical concepts from documents into a concise, descriptive image generation prompt "
        "for Stable Diffusion. Output ONLY the visual prompt (max 40 words). Describe shapes, flow, "
        "blocks, clean technical blueprint/architecture diagram style, white background, high clarity. No extra chatter."
    )
    prompt_gen_user = (
        f"Document context:\n{context_str}\n\n"
        f"User request: {user_query}\n\n"
        "Write the Stable Diffusion image prompt:"
    )

    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": prompt_gen_system},
            {"role": "user", "content": prompt_gen_user},
        ],
    )
    sd_prompt = resp["message"]["content"].strip()
    print(f"\n🖌️ Generated Visual Prompt: {sd_prompt}")

    # Step 2: Stable Diffusion image generate panni save pannum
    pipe = get_sd_pipeline()
    image = pipe(
        prompt=sd_prompt,
        negative_prompt="blurry, messy text, watermark, low quality, distorted, dark cluttered background",
        num_inference_steps=25,
        guidance_scale=7.5,
    ).images[0]

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    filename = f"diagram_{int(time.time())}.png"
    save_path = os.path.join(OUTPUT_FOLDER, filename)
    image.save(save_path)
    return save_path


def process_query(user_query, vector_db):
    context_str, sources_used = retrieve_context(user_query, vector_db)

    # First text explanation / summary generate pannum
    system_prompt = (
        "You are a research assistant like NotebookLM. Answer the user's question or summarize "
        "using ONLY the provided source excerpts. Cite the source file names clearly."
    )
    user_prompt = f"Context:\n\n{context_str}\n\nQuestion: {user_query}"

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    print("\n🤖 Answer:")
    print(response["message"]["content"])
    print(f"\n📚 Sources referenced: {', '.join(sources_used)}")

    # User architecture/diagram/image ketrundha Stable Diffusion trigger aagum
    if wants_visual(user_query):
        img_path = generate_diagram_from_context(user_query, context_str)
        print(f"\n🖼️ Diagram generated and saved at: {img_path}")

    print("-" * 60)


if __name__ == "__main__":
    db = build_vector_db(DOCS_FOLDER)

    if db:
        print(f"\n🚀 Ready! Total {len(db)} chunks indexed. Type 'exit' to quit.\n")
        while True:
            query = input("Ask a question (or request a diagram/architecture): ").strip()
            if query.lower() in ["exit", "quit"]:
                print("Bye! 👋")
                break
            if not query:
                continue
            process_query(query, db)