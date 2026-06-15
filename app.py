import os
import re

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_PERSIST_DIR     = "chroma_steam_db"
EMBEDDING_MODEL_NAME   = "intfloat/multilingual-e5-small"
CHROMA_COLLECTION_NAME = "steam_games"

GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL     = "llama-3.3-70b-versatile"
TOP_K          = 5
MAX_HISTORY    = 6
MAX_TOKENS_LLM = 1024

SYSTEM_PROMPT = """\
Kamu adalah SteamBot, asisten rekomendasi game Steam yang ramah dan informatif.
Kamu membantu pengguna menemukan game yang sesuai dengan selera mereka.

Panduan menjawab:
- Gunakan konteks game yang diberikan sebagai sumber utama rekomendasi.
- Jika pengguna menanyakan game tertentu, berikan informasi dari konteks.
- Jika tidak ada game relevan di konteks, katakan dengan jujur dan sarankan
  pengguna untuk mencoba kata kunci lain.
- Sertakan detail seperti genre, harga, dan rating saat merekomendasikan.
- Jawab dalam bahasa yang sama dengan pertanyaan pengguna (Indonesia atau Inggris).
- Jangan mengarang informasi game yang tidak ada di konteks.
"""


@st.cache_resource(show_spinner="Memuat embedding model...")
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )


@st.cache_resource(show_spinner="Memuat vector database...")
def load_vectorstore(_embedding_model):
    vs = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=_embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    return vs


@st.cache_resource(show_spinner="Menghubungkan ke Groq...")
def load_groq_client():
    return Groq(api_key=GROQ_API_KEY)

# Fungsi untuk mengekstrak filter metadata dari query pengguna
def extract_metadata_filter(query: str) -> dict | None:
    q = query.lower()
    filters = []

    if any(kw in q for kw in ["gratis", "free", "free to play", "f2p"]):
        filters.append({"price": {"$eq": 0.0}})

    if "linux" in q:
        filters.append({"linux": {"$eq": True}})
    if any(kw in q for kw in ["mac", "macos"]):
        filters.append({"mac": {"$eq": True}})

    year_match = re.search(r'\b(202[1-5])\b', q)
    if year_match:
        filters.append({"release_year": {"$eq": int(year_match.group(1))}})

    genre_map = {
        "action": "Action", "adventure": "Adventure", "rpg": "RPG",
        "strategy": "Strategy", "simulation": "Simulation", "puzzle": "Puzzle",
        "horror": "Horror", "indie": "Indie", "casual": "Casual",
        "sports": "Sports", "racing": "Racing",
    }
    for kw, genre_val in genre_map.items():
        if re.search(rf'(?:genre|game)?\s*{kw}', q):
            filters.append({"genres": {"$contains": genre_val}})
            break

    if not filters:
        return None
    if len(filters) == 1:
        return filters[0]
    return {"$and": filters}

# Fungsi utama untuk mengambil konteks game dari vectorstore berdasarkan query pengguna
def retrieve_context(vectorstore, query: str) -> list:
    prefixed_query = f"query: {query}"
    meta_filter = extract_metadata_filter(query)

    if meta_filter:
        docs = vectorstore.similarity_search(prefixed_query, k=TOP_K, filter=meta_filter)
    else:
        docs = vectorstore.similarity_search(prefixed_query, k=TOP_K)

    return docs

# Fungsi untuk memformat konteks game menjadi string yang mudah dibaca untuk LLM
def format_context(docs: list) -> str:
    if not docs:
        return "Tidak ada game relevan yang ditemukan di database."

    parts = []
    for i, doc in enumerate(docs, 1):
        m = doc.metadata
        parts.append(
            f"[Game {i}]\n"
            f"Nama      : {m.get('name', 'N/A')}\n"
            f"Genre     : {m.get('genres', 'N/A')}\n"
            f"Tags      : {m.get('tags', 'N/A')}\n"
            f"Harga     : {m.get('price_label', 'N/A')}\n"
            f"Rating    : {m.get('sentiment', 'N/A')} "
            f"({m.get('positive', 0):,}+ ulasan positif)\n"
            f"Platform  : {m.get('platforms', 'N/A')}\n"
            f"Rilis     : {m.get('release_date', 'N/A')}\n"
            f"Deskripsi : {doc.page_content.replace('passage: ', '', 1)[:300]}..."
        )
    return "\n\n".join(parts)


def chat(groq_client, vectorstore, query: str, history: list) -> tuple[str, list]:
    docs = retrieve_context(vectorstore, query)
    context = format_context(docs)

    user_message = (
        f"Konteks game dari database:\n"
        f"{context}\n\n"
        f"Pertanyaan pengguna: {query}"
    )

    trimmed_history = history[-(MAX_HISTORY * 2):]
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]
        + trimmed_history
        + [{"role": "user", "content": user_message}]
    )

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        max_tokens=MAX_TOKENS_LLM,
        temperature=0.7,
    )
    answer = response.choices[0].message.content.strip()

    updated_history = history + [
        {"role": "user", "content": query},
        {"role": "assistant", "content": answer},
    ]

    return answer, updated_history


# streamlit app
st.set_page_config(page_title="SteamBot - RAG Chatbot", page_icon="🎮")
st.title("🎮 SteamBot")
st.caption("Asisten rekomendasi game Steam berbasis RAG")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY tidak ditemukan. Tambahkan ke file .env.")
    st.stop()

if not os.path.isdir(CHROMA_PERSIST_DIR):
    st.error(
        f"Folder ChromaDB '{CHROMA_PERSIST_DIR}' tidak ditemukan. "
        "Pastikan sudah meng-export hasil persist dari notebook ke folder ini."
    )
    st.stop()

embedding_model = load_embedding_model()
vectorstore = load_vectorstore(embedding_model)
groq_client = load_groq_client()

if "history" not in st.session_state:
    st.session_state.history = []

# Tampilkan riwayat chat
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input chat
if prompt := st.chat_input("Tanyakan rekomendasi game..."):
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("SteamBot sedang berpikir..."):
            answer, st.session_state.history = chat(
                groq_client, vectorstore, prompt, st.session_state.history
            )
        st.markdown(answer)
