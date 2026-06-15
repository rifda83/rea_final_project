import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# ── Konfigurasi ───────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR      = "chroma_steam_db"
EMBEDDING_MODEL_NAME    = "intfloat/multilingual-e5-small"
CHROMA_COLLECTION_NAME  = "steam_games"

GROQ_API_KEY            = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL              = "llama-3.3-70b-versatile"
MAX_TOKENS_LLM          = 1024

DEFAULT_RESULT_LIMIT    = 5
MAX_SEMANTIC_CANDIDATES = 20


# ── QueryIntent & QueryRouter ─────────────────────────────────────────────────

@dataclass
class QueryIntent:
    strategy: str                       # metadata_filter | semantic_search | hybrid
    filters: Dict[str, Any] = field(default_factory=dict)
    semantic_query: str = ""
    limit: int = DEFAULT_RESULT_LIMIT
    raw_query: str = ""
    explicit_title: str = ""

    def __post_init__(self):
        self.limit = max(1, min(20, int(self.limit) if self.limit is not None else DEFAULT_RESULT_LIMIT))


class QueryRouter:
    """
    Menganalisa query user via LLM untuk menentukan strategi retrieval.
    Mengembalikan QueryIntent berisi strategi, filter, dan semantic_query.
    """

    ROUTING_PROMPT = """\
Kamu adalah query analyzer untuk sistem rekomendasi game Steam.

Query user: "{query}"

Analisa query dan hasilkan JSON dengan struktur berikut:

{{
  "strategy": "metadata_filter" | "semantic_search" | "hybrid",
  "filters": {{
    "genre": null atau string (contoh: "Action", "RPG", "Strategy"),
    "platform": null atau string ("windows" / "mac" / "linux"),
    "price_max": null atau float (0.0 untuk gratis/free),
    "release_year": null atau integer,
    "sentiment": null atau string ("Very Positive", "Overwhelmingly Positive", "Mixed", dll),
    "developer": null atau string
  }},
  "semantic_query": "deskripsi panjang dan kaya dalam bahasa Inggris untuk similarity search",
  "limit": integer,
  "explicit_title": null atau string
}}

ATURAN STRATEGI:
- "metadata_filter": query berbasis atribut spesifik
    Contoh: "game gratis di Linux", "game Action rilis 2024"
- "semantic_search": berbasis vibe, tema, atau kemiripan
    Contoh: "game survival open world yang seru", "game mirip Hollow Knight"
- "hybrid": ada filter atribut DAN deskripsi vibe
    Contoh: "game RPG gratis yang mirip Dark Souls"

ATURAN explicit_title:
- Isi jika user menyebut nama game tertentu secara spesifik
    Contoh: "jelaskan mengenai Palworld" -> explicit_title: "Palworld"
    Contoh: "rekomendasikan game action" -> explicit_title: null

ATURAN semantic_query:
- Harus dalam BAHASA INGGRIS dan deskriptif
- Buruk : "game mirip Hollow Knight"
- Bagus : "2D metroidvania platformer dark atmospheric exploration challenging boss fights"
- Prefix "query:" sudah ditangani sistem, jangan tambahkan

ATURAN limit:
- "top 10" / "10 game" -> limit: 10, "beberapa" -> limit: 5
- tidak disebutkan -> limit: {default_limit}

ATURAN filters.price_max:
- "gratis" / "free" / "free to play" -> price_max: 0.0
- "murah" -> biarkan null

Jawab HANYA dengan JSON valid tanpa penjelasan tambahan.
"""

    def __init__(self, llm_client):
        self.client = llm_client

    def route(self, query: str) -> QueryIntent:
        prompt = self.ROUTING_PROMPT.format(
            query=query,
            default_limit=DEFAULT_RESULT_LIMIT,
        )
        try:
            response = self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
                temperature=0,
                response_format={"type": "json_object"},
            )
            data      = json.loads(response.choices[0].message.content)
            raw_limit = data.get("limit")
            return QueryIntent(
                strategy=data.get("strategy", "semantic_search"),
                filters=self._clean_filters(data.get("filters", {})),
                semantic_query=data.get("semantic_query", query),
                limit=int(raw_limit) if raw_limit is not None else DEFAULT_RESULT_LIMIT,
                raw_query=query,
                explicit_title=data.get("explicit_title") or "",
            )
        except Exception as e:
            st.toast(f"Router fallback ke semantic: {e}", icon="!")
            return QueryIntent(strategy="semantic_search", semantic_query=query, raw_query=query)

    @staticmethod
    def _clean_filters(filters: Dict) -> Dict:
        return {k: v for k, v in filters.items() if v is not None}


# ── GameSearchEngine ──────────────────────────────────────────────────────────

class GameSearchEngine:
    """
    Tiga strategi retrieval, semuanya re-rank berdasarkan ulasan positif.
    """

    def __init__(self, vs: Chroma):
        self.vs = vs

    def search(self, intent: QueryIntent) -> List:
        # Jika ada judul eksplisit, prioritaskan pencarian berdasarkan judul
        if intent.explicit_title:
            return self._title_search(intent.explicit_title, intent.limit)

        if intent.strategy == "metadata_filter":
            return self._metadata_search(intent)
        elif intent.strategy == "semantic_search":
            return self._semantic_search(intent)
        else:
            return self._hybrid_search(intent)

    def _title_search(self, title: str, limit: int = 1) -> List:
        query      = f"query: {title}"
        candidates = self.vs.similarity_search(query, k=max(limit * 3, 10))
        title_lower = title.lower()
        exact = [d for d in candidates if title_lower in d.metadata.get("name", "").lower()]
        rest  = [d for d in candidates if d not in exact]
        return (exact + rest)[:limit]

    def _metadata_search(self, intent: QueryIntent) -> List:
        candidate_limit = max(intent.limit * 5, 50)
        query = f"query: {intent.semantic_query or intent.raw_query or 'popular games'}"
        try:
            candidates = self.vs.similarity_search(query, k=candidate_limit)
            if intent.filters:
                filtered = [d for d in candidates if self._passes_filter(d.metadata, intent.filters)]
                if len(filtered) < intent.limit:
                    candidates = self.vs.similarity_search(query, k=candidate_limit * 3)
                    filtered   = [d for d in candidates if self._passes_filter(d.metadata, intent.filters)]
            else:
                filtered = candidates
            filtered.sort(key=lambda d: d.metadata.get("positive", 0), reverse=True)
            return filtered[:intent.limit]
        except Exception as e:
            st.toast(f"Metadata search error: {e}", icon="!")
            return self._semantic_search(intent)

    def _semantic_search(self, intent: QueryIntent) -> List:
        query = f"query: {intent.semantic_query or intent.raw_query}"
        try:
            candidates = self.vs.similarity_search(query, k=MAX_SEMANTIC_CANDIDATES)
            candidates.sort(key=lambda d: d.metadata.get("positive", 0), reverse=True)
            return candidates[:intent.limit]
        except Exception as e:
            st.toast(f"Semantic search error: {e}", icon="!")
            return []

    def _hybrid_search(self, intent: QueryIntent) -> List:
        query = f"query: {intent.semantic_query or intent.raw_query}"
        try:
            candidates = self.vs.similarity_search(query, k=MAX_SEMANTIC_CANDIDATES * 2)
            filtered   = [d for d in candidates if self._passes_filter(d.metadata, intent.filters)]
            filtered.sort(key=lambda d: d.metadata.get("positive", 0), reverse=True)
            if len(filtered) < intent.limit // 2:
                return self._semantic_search(intent)
            return filtered[:intent.limit]
        except Exception as e:
            st.toast(f"Hybrid search error: {e}", icon="!")
            return self._semantic_search(intent)

    @staticmethod
    def _passes_filter(metadata: Dict, filters: Dict) -> bool:
        if filters.get("genre"):
            genres_meta = str(metadata.get("genres", "")).lower()
            requested   = [g.strip() for g in re.split(r"[\s,|/]+", filters["genre"].lower()) if g.strip()]
            if not all(g in genres_meta for g in requested):
                return False
        if filters.get("platform"):
            if not metadata.get(filters["platform"].lower(), False):
                return False
        if filters.get("price_max") is not None:
            if metadata.get("price", 9999.0) > filters["price_max"]:
                return False
        if filters.get("release_year") is not None:
            if metadata.get("release_year", -1) != int(filters["release_year"]):
                return False
        if filters.get("sentiment"):
            if filters["sentiment"].lower() not in str(metadata.get("sentiment", "")).lower():
                return False
        if filters.get("developer"):
            if filters["developer"].lower() not in str(metadata.get("developer", "")).lower():
                return False
        return True


# ── ResponseGenerator ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
Kamu adalah SteamBot, asisten rekomendasi game Steam yang informatif dan membantu.

Panduan menjawab:
- Gunakan informasi dari [CONTEXT] sebagai satu-satunya sumber fakta.
- Jika pengguna menanyakan game tertentu, fokus pada game tersebut.
- Jika tidak ada game relevan di konteks, sampaikan dengan jujur.
- Sertakan detail seperti genre, harga, platform, dan ulasan saat relevan.
- Jawab dalam bahasa yang sama dengan pertanyaan pengguna (Indonesia atau Inggris).
- Jangan mengarang informasi game yang tidak ada di konteks.
- Untuk rekomendasi, format setiap game sebagai:
    **[Nama Game]** ([Tahun]) -- [Genre]
    Harga: [harga] | Rating: [sentiment] ([positif] ulasan positif)
    [Penjelasan singkat relevansi]
"""


class ResponseGenerator:

    def __init__(self, llm_client):
        self.client = llm_client

    def generate(self, query: str, docs: List, intent: QueryIntent) -> str:
        context = self._build_context(docs)

        if intent.explicit_title:
            limit_instruction = (
                "- Jawab pertanyaan user tentang game yang ada di [CONTEXT].\n"
                "- Fokus ke game yang paling relevan dengan pertanyaan.\n"
                "- Gunakan semua informasi yang tersedia."
            )
        else:
            limit_instruction = (
                f"- Tampilkan maksimal {intent.limit} game.\n"
                f"- Jika data kurang dari {intent.limit}, tampilkan semua tanpa mengarang.\n"
                "- Jangan menambahkan game yang tidak ada di konteks."
            )

        user_content = (
            f"[CONTEXT]\n{context}\n[/CONTEXT]\n\n"
            f"Pertanyaan user: {query}\n\n"
            f"Instruksi:\n{limit_instruction}"
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ]

        try:
            response = self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                max_tokens=MAX_TOKENS_LLM,
                temperature=0.7,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Maaf, terjadi kesalahan saat memproses jawaban: {e}"

    @staticmethod
    def _build_context(docs: List) -> str:
        if not docs:
            return "Tidak ada game relevan yang ditemukan di database."
        parts = []
        for i, doc in enumerate(docs, 1):
            m = doc.metadata
            parts.append(
                f"[Game {i}]\n"
                f"Nama       : {m.get('name', 'N/A')}\n"
                f"Genre      : {m.get('genres', 'N/A')}\n"
                f"Tags       : {m.get('tags', 'N/A')}\n"
                f"Harga      : {m.get('price_label', 'N/A')}\n"
                f"Ulasan     : {m.get('sentiment', 'N/A')} "
                f"({m.get('positive', 0):,} positif, {m.get('negative', 0):,} negatif)\n"
                f"Platform   : {m.get('platforms', 'N/A')}\n"
                f"Developer  : {m.get('developer', 'N/A')}\n"
                f"Rilis      : {m.get('release_date', 'N/A')}\n"
                f"Deskripsi  : {doc.page_content.replace('passage: ', '', 1)[:350]}"
            )
        return "\n\n".join(parts)


# ── Streamlit resource loaders ────────────────────────────────────────────────

@st.cache_resource(show_spinner="Memuat embedding model...")
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )


@st.cache_resource(show_spinner="Memuat vector database...")
def load_vectorstore(_embedding_model):
    return Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=_embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )


@st.cache_resource(show_spinner="Menghubungkan ke Groq...")
def load_groq_client():
    return Groq(api_key=GROQ_API_KEY)


# ── Streamlit UI ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="SteamBot - RAG Chatbot", page_icon="🎮")
st.title("SteamBot")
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
vectorstore     = load_vectorstore(embedding_model)
groq_client     = load_groq_client()

router   = QueryRouter(groq_client)
engine   = GameSearchEngine(vectorstore)
gen      = ResponseGenerator(groq_client)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar: tombol reset
with st.sidebar:
    st.header("Info")
    st.metric("Jumlah percakapan", len(st.session_state.messages) // 2)
    if st.button("Reset percakapan"):
        st.session_state.messages = []
        st.rerun()

show_debug = st.toggle("Tampilkan info retrieval", value=False)

# Tampilkan riwayat chat
for entry in st.session_state.messages:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
    if show_debug and entry["role"] == "assistant" and entry.get("debug"):
        st.caption(entry["debug"])

# Input chat
if prompt := st.chat_input("Tanyakan rekomendasi game..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("SteamBot sedang memproses..."):
            intent = router.route(prompt)
            docs   = engine.search(intent)
            answer = gen.generate(prompt, docs, intent)

        st.markdown(answer)

        debug_info = (
            f"strategy={intent.strategy} | docs={len(docs)} | "
            f"filters={intent.filters or '-'} | "
            f"explicit_title={intent.explicit_title or '-'}"
        )
        if show_debug:
            st.caption(debug_info)

    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "debug":   debug_info,
    })