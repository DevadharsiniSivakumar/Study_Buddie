import os
import time
import numpy as np
import ollama
import torch
import gradio as gr
from pypdf import PdfReader
from diffusers import StableDiffusionPipeline

# ⚠️ Ungakitta 'ollama list'-la irukura exact model names-ah inga set pannunga
EMBEDDING_MODEL = "nomic-embed-text:latest"
LLM_MODEL = "Llama-3.2-1B-Instruct-GGUF:latest"
SD_MODEL_ID = "runwayml/stable-diffusion-v1-5"

OUTPUT_FOLDER = "outputs"

# Global vector store & lazy-loaded Stable Diffusion pipeline
VECTOR_DB = []
sd_pipe = None


def get_sd_pipeline():
    global sd_pipe
    if sd_pipe is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        sd_pipe = StableDiffusionPipeline.from_pretrained(
            SD_MODEL_ID,
            torch_dtype=dtype,
            safety_checker=None,
        ).to(device)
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


def index_files(files):
    global VECTOR_DB
    if not files:
        return "⚠️ Please upload at least one PDF or TXT file."

    VECTOR_DB = []
    total_chunks = 0
    processed_names = []

    for file_obj in files:
        file_path = file_obj.name if hasattr(file_obj, "name") else file_obj
        filename = os.path.basename(file_path)
        raw_text = extract_text_from_file(file_path)

        if not raw_text.strip():
            continue

        chunks = chunk_text(raw_text)
        for chunk in chunks:
            response = ollama.embed(model=EMBEDDING_MODEL, input=chunk)
            embedding = np.array(response["embeddings"][0], dtype=np.float32)
            VECTOR_DB.append((filename, chunk, embedding))
            total_chunks += 1

        processed_names.append(filename)

    if total_chunks == 0:
        return "❌ Could not extract any readable text from the uploaded files."

    return f"✅ Indexed {len(processed_names)} file(s) ({', '.join(processed_names)}) into {total_chunks} chunks. Ready!"


def retrieve_context(user_query, top_n=4):
    query_resp = ollama.embed(model=EMBEDDING_MODEL, input=user_query)
    query_vec = np.array(query_resp["embeddings"][0], dtype=np.float32)

    scored_chunks = []
    for filename, chunk_text_val, emb_vec in VECTOR_DB:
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
    return save_path, sd_prompt


def chat_respond(user_message, history):
    if not user_message.strip():
        return "", history

    history = history or []

    if not VECTOR_DB:
        history.append({"role": "user", "content": user_message})
        history.append(
            {
                "role": "assistant",
                "content": "⚠️ First upload your PDF/TXT files on the left and click **Index Sources**.",
            }
        )
        return "", history

    context_str, sources_used = retrieve_context(user_message)

    system_prompt = (
        "You are a research assistant like NotebookLM. Answer the user's question or summarize "
        "using ONLY the provided source excerpts. Cite the source file names clearly."
    )
    user_prompt = f"Context:\n\n{context_str}\n\nQuestion: {user_message}"

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer_text = response["message"]["content"]
    sources_line = f"\n\n📚 **Sources:** {', '.join(sources_used)}"

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": answer_text + sources_line})

    # Architecture / Diagram / Visual ketrundha Stable Diffusion image-ayum chat-la kaatum
    if wants_visual(user_message):
        img_path, sd_prompt = generate_diagram_from_context(user_message, context_str)
        history.append(
            {
                "role": "assistant",
                "content": f"🎨 **Visual Prompt:** *{sd_prompt}*",
            }
        )
        history.append(
            {
                "role": "assistant",
                "content": gr.Image(value=img_path),
            }
        )

    return "", history


with gr.Blocks(title="Local NotebookLM + Visuals") as demo:
    gr.Markdown("# 📓 Local NotebookLM + Architecture Visualizer")
    gr.Markdown(
        "Upload multiple PDF/TXT files for Q&A and summaries, or ask for an **architecture / diagram** to generate visuals locally."
    )

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="Upload Sources (PDF / TXT)",
                file_count="multiple",
                file_types=[".pdf", ".txt"],
            )
            index_btn = gr.Button("⚡ Index Sources", variant="primary")
            status_box = gr.Textbox(label="Indexing Status", interactive=False, lines=3)

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Notebook Assistant", height=520)
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a summary or say 'Generate an architecture diagram...'",
                    show_label=False,
                    scale=4,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)

    index_btn.click(fn=index_files, inputs=[file_input], outputs=[status_box])
    msg_input.submit(fn=chat_respond, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
    send_btn.click(fn=chat_respond, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)