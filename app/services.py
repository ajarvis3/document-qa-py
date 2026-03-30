from typing import List, Dict, Optional, Callable, Any
from uuid import uuid4
import numpy as np
from pypdf import PdfReader
from io import BytesIO
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os
import logging

logger = logging.getLogger(__name__)


def get_health_status() -> Dict[str, str]:
    return {'status': 'ok'}


def query_documents(query: Optional[str] = None) -> Dict[str, Any]:
    """Run a semantic search for the query and return an answer with provenance.

    Returns a dict with keys:
      - 'answer': str - the model's response
      - 'matches': List[Dict] - the retrieved chunk records
    """
    if query is None:
        raise RuntimeError("Query is required")

    # Compute embedding for the query (gemini_embeddings_fn expects a list)
    try:
        q_emb = hugging_face_embeddings_fn([query])[0]
    except Exception as exc:
        raise RuntimeError(f"Failed to compute Hugging Face embedding for query: {exc}") from exc

    # Retrieve top matches from the in-memory store
    matches = vector_store.similarity_search(query, k=5)
    # matches = vector_store.similarity_search(q_emb, k=5)

    # Build a context string from the matches to send to the Gemini model
    ctx_pieces = []
    for i, m in enumerate(matches, start=1):
        meta = m.metadata or {}
        page = meta.get('page') or meta.get('page_number') or meta.get('p')
        src = meta.get('filename') or meta.get('source')
        header = f"Chunk {i}"
        if src:
            header += f" from {src}"
        if page:
            header += f" (page {page})"
        text = m.page_content
        ctx_pieces.append(f"{header}:\n{text}")

    context = "\n\n".join(ctx_pieces) if ctx_pieces else ""

    prompt = (
        "You are a helpful assistant. Use the provided context snippets to answer the user query. "
        "If the answer is not contained in the context, say you don't know. Be concise.\n\n"
        f"User question: {query}\n\nContext:\n{context}\n\nAnswer:"
    )

    # Call Gemini text model gemini-2.5-flash with the prompt
    try:
        import google.genai as genai
    except Exception as exc:
        raise RuntimeError(
            "google.genai is required to call gemini-2.5-flash. "
            "Install with `pip install google-generativeai` and set GOOGLE_API_KEY."
        ) from exc

    # Ensure configuration if possible (no-op if already configured)
    try:
        api_key = os.environ.get('GOOGLE_API_KEY')
        if api_key:
            try:
                genai.configure(api_key=api_key)
            except Exception:
                pass
    except Exception:
        # ignore configuration errors here
        pass

    # Perform the generation; use a conservative token limit
    try:
        genai_client = genai.Client()
        content = """
        Context:{conext}
        Question:{query}
        """
        resp = genai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=content,
            config=genai.types.GenerateContentConfig(
            system_instruction=prompt,
            temperature=0.1)
        )
    except Exception as exc:
        logger.exception("Gemini generation failed")
        raise RuntimeError(f"Failed to generate response from Gemini model: {exc}") from exc

    # Log a concise representation of the response for debugging
    logger.debug("Gemini response: %s", getattr(resp, 'text', str(resp)))

    answer = resp.text

    # Return answer along with the raw matches for provenance
    return {
        'answer': answer,
        'matches': [
            {
                'text': m.page_content,
                'metadata': m.metadata,
            }
            for m in matches
        ],
    }


# class InMemoryVectorStore:
#     """Simple in-memory vector store for chunks.
#
#     Each stored item is a dict with keys: id, text, metadata, embedding (numpy array or None).
#     The store is NOT organized per-document; all chunks live in a flat list.
#     """
#
#     def __init__(self):
#         self._items: List[Dict[str, Any]] = []
#
#     def add_chunks(self, chunks: List[Dict], embeddings_fn: Optional[Callable[[List[str]], List[List[float]]]] = None) -> List[Dict]:
#         """Add a list of chunk dicts to the store.
#
#         Each chunk must be a dict with at least 'text' and optional 'metadata'.
#         If embeddings_fn is provided it should accept a list of texts and return a list of embeddings.
#         Returns the stored item records (with assigned ids).
#         """
#         texts = [c.get('text', '') for c in chunks]
#         embeddings = None
#         if embeddings_fn is not None:
#             embeddings = embeddings_fn(texts)
#
#         stored = []
#         for i, c in enumerate(chunks):
#             emb = None
#             if embeddings is not None and i < len(embeddings):
#                 emb = np.array(embeddings[i], dtype=float)
#             item = {
#                 'id': uuid4().hex,
#                 'text': c.get('text', ''),
#                 'metadata': c.get('metadata', {}),
#                 'embedding': emb,
#             }
#             self._items.append(item)
#             stored.append(item)
#         return stored
#
#     def get_all(self) -> List[Dict[str, Any]]:
#         """Return stored items (embeddings as numpy arrays)."""
#         return list(self._items)
#
#     def clear(self) -> None:
#         self._items.clear()
#
#     def similarity_search_by_vector(self, query_vector: List[float], k: int = 4) -> List[Dict[str, Any]]:
#         """Return top-k nearest items by cosine similarity using numpy.
#
#         Requires that items have non-None embeddings.
#         """
#         q = np.array(query_vector, dtype=float)
#         sims = []
#         for item in self._items:
#             emb = item.get('embedding')
#             if emb is None:
#                 continue
#             # cosine similarity
#             denom = (np.linalg.norm(q) * np.linalg.norm(emb))
#             if denom == 0:
#                 score = 0.0
#             else:
#                 score = float(np.dot(q, emb) / denom)
#             sims.append((score, item))
#         sims.sort(key=lambda x: x[0], reverse=True)
#         return [item for score, item in sims[:k]]


# Module-level singleton store
vector_store = InMemoryVectorStore(embedding=HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2"))

def hugging_face_embeddings_fn(texts: List[str]) -> List[List[float]]:
    """Compute embeddings using HuggingFace's embedding model."""

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    return embeddings.embed_documents(texts)

# Set the default embeddings function to Gemini. Callers may still pass a different
# embeddings_fn to `process_pdf_bytes`, but the module default will use Gemini.
default_embeddings_fn: Optional[Callable[[List[str]], List[List[float]]]] = hugging_face_embeddings_fn


def process_pdf_bytes(pdf_bytes: bytes, filename: Optional[str] = None, embeddings_fn: Optional[Callable[[List[str]], List[List[float]]]] = None) -> List[Dict]:
    """Parse PDF bytes in-memory, split into chunks, add to the in-memory vector store, and return the chunks.

    - pdf_bytes: raw bytes of the uploaded PDF
    - filename: optional filename to include in metadata
    - embeddings_fn: optional callable to compute embeddings for a list of texts

    The returned list contains stored item dicts (id, text, metadata, embedding).
    """
    logger.debug("process_pdf_bytes enter for filename=%s bytes=%d", filename, len(pdf_bytes) if pdf_bytes else 0)
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = []
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({'page': idx + 1, 'text': text, 'metadata': {'filename': filename}})

    # Attempt to use LangChain splitter if available
    chunks = []
    logger.debug("splitting into chunks")
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        lc_docs = [Document(page_content=p['text'], metadata={**p.get('metadata', {}), 'page': p['page']}) for p in pages]
        lc_chunks = splitter.split_documents(lc_docs)
        for c in lc_chunks:
            chunks.append({'text': c.page_content, 'metadata': c.metadata})
    except Exception:
        # Fallback: naive chunking
        chunk_size = 500
        overlap = 50
        for p in pages:
            text = p['text']
            start = 0
            while start < len(text):
                end = start + chunk_size
                piece = text[start:end]
                chunks.append({'text': piece, 'metadata': {**p.get('metadata', {}), 'page': p['page']}})
                start = max(0, end - overlap)

    logger.debug("computing/storing embeddings for %d chunks", len(chunks))
    # If embeddings_fn not provided, use the module default (Gemini)
    if embeddings_fn is None:
        embeddings_fn = default_embeddings_fn

    # Store chunks in the shared vector store (not grouped per-document)
    vector_store.add_texts([text['text'] for text in chunks], metadatas=[text['metadata'] for text in chunks], embeddings_fn=embeddings_fn)

    # Convert numpy embeddings to lists for JSON-serializable return
    # Not possible with the in-memory store
    # Possbily dump it and return the file someday
    out = []
    return out


