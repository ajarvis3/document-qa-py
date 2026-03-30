from typing import List, Dict, Optional, Callable, Any
from uuid import uuid4
import numpy as np
from pypdf import PdfReader
from io import BytesIO
from langchain_huggingface import HuggingFaceEmbeddings
import os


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
    matches = vector_store.similarity_search_by_vector(q_emb, k=5)

    # Build a context string from the matches to send to the Gemini model
    ctx_pieces = []
    for i, m in enumerate(matches, start=1):
        meta = m.get('metadata', {}) or {}
        page = meta.get('page') or meta.get('page_number') or meta.get('p')
        src = meta.get('filename') or meta.get('source')
        header = f"Chunk {i}"
        if src:
            header += f" from {src}"
        if page:
            header += f" (page {page})"
        text = m.get('text', '')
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
        raise RuntimeError(f"Failed to generate response from Gemini model: {exc}") from exc

    print(resp)
    # Robust extraction of text from response
    def _extract_text_from_genai(resp_obj: Any) -> str:
        if resp_obj is None:
            return ""
        # common patterns
        if isinstance(resp_obj, str):
            return resp_obj
        if hasattr(resp_obj, 'text') and isinstance(resp_obj.text, str):
            return resp_obj.text
        # candidates / output
        if hasattr(resp_obj, 'candidates') and resp_obj.candidates:
            cand = resp_obj.candidates[0]
            if hasattr(cand, 'content'):
                return cand.content
            if hasattr(cand, 'text'):
                return cand.text
            # dict-like
            try:
                cdict = dict(cand)
            except Exception:
                cdict = cand
            if isinstance(cdict, dict):
                for k in ('content', 'text', 'output'):
                    if k in cdict:
                        val = cdict[k]
                        if isinstance(val, str):
                            return val
        # 'output' list pattern
        if isinstance(resp_obj, dict) and 'candidates' in resp_obj:
            c0 = resp_obj['candidates'][0]
            if isinstance(c0, dict):
                for k in ('content', 'text', 'output'):
                    if k in c0 and isinstance(c0[k], str):
                        return c0[k]
        if isinstance(resp_obj, dict) and 'output' in resp_obj and isinstance(resp_obj['output'], list) and resp_obj['output']:
            out0 = resp_obj['output'][0]
            if isinstance(out0, dict) and 'content' in out0 and isinstance(out0['content'], str):
                return out0['content']
        # try attributes 'output' with .content
        if hasattr(resp_obj, 'output') and isinstance(resp_obj.output, list) and resp_obj.output:
            o0 = resp_obj.output[0]
            if hasattr(o0, 'content'):
                return o0.content
        # fallback to string conversion
        try:
            return str(resp_obj)
        except Exception:
            return ""

    answer = _extract_text_from_genai(resp)

    # Return answer along with the raw matches for provenance
    return {
        'answer': answer,
        'matches': [
            {
                'id': m.get('id'),
                'text': m.get('text'),
                'metadata': m.get('metadata'),
            }
            for m in matches
        ],
    }


class InMemoryVectorStore:
    """Simple in-memory vector store for chunks.

    Each stored item is a dict with keys: id, text, metadata, embedding (numpy array or None).
    The store is NOT organized per-document; all chunks live in a flat list.
    """

    def __init__(self):
        self._items: List[Dict[str, Any]] = []

    def add_chunks(self, chunks: List[Dict], embeddings_fn: Optional[Callable[[List[str]], List[List[float]]]] = None) -> List[Dict]:
        """Add a list of chunk dicts to the store.

        Each chunk must be a dict with at least 'text' and optional 'metadata'.
        If embeddings_fn is provided it should accept a list of texts and return a list of embeddings.
        Returns the stored item records (with assigned ids).
        """
        texts = [c.get('text', '') for c in chunks]
        embeddings = None
        if embeddings_fn is not None:
            embeddings = embeddings_fn(texts)

        stored = []
        for i, c in enumerate(chunks):
            emb = None
            if embeddings is not None and i < len(embeddings):
                emb = np.array(embeddings[i], dtype=float)
            item = {
                'id': uuid4().hex,
                'text': c.get('text', ''),
                'metadata': c.get('metadata', {}),
                'embedding': emb,
            }
            self._items.append(item)
            stored.append(item)
        return stored

    def get_all(self) -> List[Dict[str, Any]]:
        """Return stored items (embeddings as numpy arrays)."""
        return list(self._items)

    def clear(self) -> None:
        self._items.clear()

    def similarity_search_by_vector(self, query_vector: List[float], k: int = 4) -> List[Dict[str, Any]]:
        """Return top-k nearest items by cosine similarity using numpy.

        Requires that items have non-None embeddings.
        """
        q = np.array(query_vector, dtype=float)
        sims = []
        for item in self._items:
            emb = item.get('embedding')
            if emb is None:
                continue
            # cosine similarity
            denom = (np.linalg.norm(q) * np.linalg.norm(emb))
            if denom == 0:
                score = 0.0
            else:
                score = float(np.dot(q, emb) / denom)
            sims.append((score, item))
        sims.sort(key=lambda x: x[0], reverse=True)
        return [item for score, item in sims[:k]]


# Module-level singleton store
vector_store = InMemoryVectorStore()


# Module-default embeddings function. By default we use Gemini embeddings when available.
# This is a lazy wrapper that only imports the provider at call time.
def gemini_embeddings_fn(texts: List[str]) -> List[List[float]]:
    """Compute embeddings using Google's Gemini embedding model.

    This function uses the `google.genai` package (install with
    `pip install google-generativeai`) and requires an API key set in
    the environment variable `GOOGLE_API_KEY` or otherwise configured.

    Returns a list of float vectors (one per input text).
    """
    try:
        import google.genai as genai
    except Exception as exc:
        raise RuntimeError(
            "google.genai is required for gemini embeddings. "
            "Install with `pip install google-generativeai` and set GOOGLE_API_KEY."
        ) from exc

    api_key = os.environ.get('GOOGLE_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if api_key:
        # configure if not already configured
        try:
            genai.configure(api_key=api_key)
        except Exception:
            # some versions configure differently; ignore if already configured
            pass

    # Call the embeddings endpoint
    client = genai.client.Client()
    max_requests = 100
    print(len(texts))
    chunks = [texts[i:i + max_requests] for i in range(0, len(texts), max_requests)]
    for chunk in chunks:
        resp = client.models.embed_content(model="gemini-embedding-001", contents=chunk)

        # The response may contain objects or dicts depending on SDK version
        embs = []
        data = getattr(resp, 'data', None) or resp.get('data', None) if isinstance(resp, dict) else getattr(resp, 'data', None)
        if data is None:
            # Try to interpret resp as a mapping
            if isinstance(resp, dict) and 'data' in resp:
                data = resp['data']

        if not data:
            raise RuntimeError('No embedding data returned from Gemini API')

        for item in data:
            # item may be an object with attribute `embedding` or a dict
            if hasattr(item, 'embedding'):
                emb = item.embedding
            elif isinstance(item, dict) and 'embedding' in item:
                emb = item['embedding']
            else:
                # attempt to pull first value
                emb = None
                if isinstance(item, dict):
                    for v in item.values():
                        if isinstance(v, (list, tuple)):
                            emb = v
                            break
            if emb is None:
                raise RuntimeError('Unexpected embedding format from Gemini response')
            # ensure python list
            embs.append(list(emb))

    return embs

def hugging_face_embeddings_fn(texts: List[str]) -> List[List[float]]:
    """Compute embeddings using HuggingFace's embedding model."""

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    resp = embeddings.embed_documents(texts)
    embs = []
    for embedding in resp:
        if hasattr(embedding, 'embedding'):
            embedding = embedding['embedding']
        if embedding is None:
            raise RuntimeError('Unexpected embedding format gfrom Hugging Face response')
        # ensure python list
        embs.append(list(embedding))

    return embs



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
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = []
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({'page': idx + 1, 'text': text, 'metadata': {'filename': filename}})

    # Attempt to use LangChain splitter if available
    chunks = []
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        try:
            from langchain.schema import Document
        except Exception:
            from langchain.docstore.document import Document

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

    # If embeddings_fn not provided, use the module default (Gemini)
    if embeddings_fn is None:
        embeddings_fn = default_embeddings_fn

    # Store chunks in the shared vector store (not grouped per-document)
    stored = vector_store.add_chunks(chunks, embeddings_fn=embeddings_fn)

    # Convert numpy embeddings to lists for JSON-serializable return
    out = []
    for item in stored:
        emb = item.get('embedding')
        out.append({
            'id': item['id'],
            'text': item['text'],
            'metadata': item['metadata'],
            'embedding': 'true' if emb is not None else None,
        })
    return out


