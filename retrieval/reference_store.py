"""
Week 6 — Reference Corpus Store (Layer 2 RAG for classification quality)

A ChromaDB store of FACTUAL REFERENCE CHUNKS — technique and exotic-ingredient
definitions — used to sharpen the classifier on its rare-class blind spots
(Advanced complexity, adventurous vibe). Unlike the Week-3 RecipeVectorStore
(which retrieves labeled RECIPES as few-shot examples and hurt accuracy in
Week 4), this store retrieves DEFINITIONS TO REASON WITH: the retrieved chunk is
injected into the classifier prompt as reference knowledge, not as a label to
copy.

Design (locked in the Week 6 assignment-partner interview; see
specs/week6_implementation_specs.yaml and eureka #34):
  - Sources: three header-chunked markdown files, one concept per "## " section.
      data/advanced_techniques.md  -> category "adv-technique" (Advanced signal)
      data/exotic_ingredients.md   -> category "ingredient"    (adventurous signal)
  - Embedding: all-mpnet-base-v2 (same as RecipeVectorStore), cosine space.
  - Embedded doc text: "{concept}. {body}". Retrieval query: "{name}. Ingredients: {ings}".
  - Metadata per chunk: concept, category, target_signal (the explicit label hint
    injected with the chunk — "Advanced" / "adventurous" / "Intermediate").
  - GATING: retrieve() returns the top chunk ONLY if its cosine similarity clears
    a threshold; otherwise None (the classifier falls back to its plain path).
    This is what protects the common recipes from Week-4-style injected noise.
    Validation found the usable threshold window is ~0.42-0.50, NOT 0.8 — the
    query (recipe) and document (definition) are different text types, so
    cross-type similarity runs low. Calibrate empirically (scripts/eval_week6.py).
"""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions


DEFAULT_PERSIST_DIR = ".chroma"
DEFAULT_COLLECTION = "reference_corpus"
EMBEDDING_MODEL = "all-mpnet-base-v2"

# path -> (category, default target_signal for chunks from this file)
DEFAULT_SOURCES = {
    "data/advanced_techniques.md": ("adv-technique", "Advanced"),
    "data/exotic_ingredients.md": ("ingredient", "adventurous"),
}


def chunk_markdown(path: str | Path, category: str, target_signal: str) -> list[dict]:
    """Split a markdown reference file into one chunk per '## ' section.

    Returns dicts: {concept, text, category, target_signal}. Sections whose body
    is <= 50 chars (empty/near-empty) are skipped, matching the notebook chunker.
    """
    raw = Path(path).read_text(encoding="utf-8")
    chunks = []
    for section in raw.split("\n## ")[1:]:  # skip the file preamble/title
        lines = section.strip().split("\n")
        concept = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        if len(body) > 50:
            chunks.append({
                "concept": concept,
                "text": body,
                "category": category,
                "target_signal": target_signal,
            })
    return chunks


class ReferenceStore:
    """Persistent ChromaDB store of technique/ingredient reference chunks."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        model_name: str = EMBEDDING_MODEL,
        sources: dict | None = None,
    ):
        self.persist_dir = str(persist_dir)
        self.collection_name = collection_name
        self.model_name = model_name
        self.sources = sources if sources is not None else DEFAULT_SOURCES

        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    # -- Text representations --------------------------------------------------
    @staticmethod
    def doc_text(concept: str, body: str) -> str:
        """What we embed for a chunk. Concept name up front boosts keyword match."""
        return f"{concept}. {body}"

    @staticmethod
    def query_text(name: str, ingredients: str = "") -> str:
        """The retrieval query: name + ingredients only (highest signal density)."""
        ingredients = (ingredients or "").strip()
        if ingredients:
            return f"{name}. Ingredients: {ingredients}"
        return name

    # -- Build path ------------------------------------------------------------
    def ingest(self, force: bool = True) -> int:
        """Load all source files, chunk, and index. Deterministic rebuild.

        By default this deletes-and-recreates the collection so a re-run always
        yields a clean, fully-populated store (a partial prior run cannot leave
        stale/empty state — see eureka #33). Returns the number of chunks indexed.
        """
        if force:
            self.reset()
        elif self.count() > 0:
            return 0  # already populated, nothing to do

        all_chunks: list[dict] = []
        for path, (category, target_signal) in self.sources.items():
            if not Path(path).exists():
                raise FileNotFoundError(f"Reference source not found: {path}")
            all_chunks.extend(chunk_markdown(path, category, target_signal))

        ids, docs, metas = [], [], []
        for i, c in enumerate(all_chunks):
            ids.append(f"{c['category']}::{c['concept']}::{i}")
            docs.append(self.doc_text(c["concept"], c["text"]))
            metas.append({
                "concept": c["concept"],
                "category": c["category"],
                "target_signal": c["target_signal"],
                "text": c["text"],
            })
        if ids:
            self._collection.add(ids=ids, documents=docs, metadatas=metas)
        return len(ids)

    # -- Read path -------------------------------------------------------------
    def retrieve_topk(self, name: str, ingredients: str = "", k: int = 3) -> list[dict]:
        """Return the top-k chunks with cosine similarity (1 - distance), ungated."""
        if self.count() == 0:
            return []
        k = min(k, self.count())
        res = self._collection.query(
            query_texts=[self.query_text(name, ingredients)], n_results=k
        )
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        out = []
        for meta, dist in zip(metas, dists):
            out.append({
                "concept": meta.get("concept", ""),
                "category": meta.get("category", ""),
                "target_signal": meta.get("target_signal", ""),
                "text": meta.get("text", ""),
                "similarity": round(1.0 - float(dist), 4),  # cosine sim
            })
        return out

    def retrieve(self, name: str, ingredients: str = "", threshold: float = 0.50) -> dict | None:
        """Gated retrieval: return the top chunk ONLY if its similarity clears
        `threshold`, else None (so the classifier falls back to its plain path).
        """
        hits = self.retrieve_topk(name, ingredients, k=1)
        if not hits:
            return None
        top = hits[0]
        return top if top["similarity"] >= threshold else None

    # -- Utilities -------------------------------------------------------------
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed arbitrary texts with the store's own (already-loaded) model.

        chromadb's SentenceTransformerEmbeddingFunction caches models class-level
        per model name, so callers (e.g. the Streamlit app's Layer-1 skill
        inference) can reuse this instead of loading a second copy of mpnet.
        Vectors are NOT normalized — normalize before cosine math if needed.
        """
        return [list(map(float, v)) for v in self._embedding_fn(texts)]

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Delete and recreate the collection (clean rebuild)."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )


# -- CLI: build/inspect the store ---------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build/inspect the Week 6 reference store")
    ap.add_argument("--query", help="Run a gated retrieval for 'Name | ingredients'")
    ap.add_argument("--threshold", type=float, default=0.45)
    args = ap.parse_args()

    store = ReferenceStore()
    n = store.ingest(force=True)
    print(f"Indexed {n} reference chunks into '{store.collection_name}'.")

    if args.query:
        name, _, ings = args.query.partition("|")
        print(f"\nTop-3 for: {name.strip()!r}")
        for h in store.retrieve_topk(name.strip(), ings.strip(), k=3):
            print(f"  {h['similarity']:.3f}  [{h['category']:12}] {h['concept']} "
                  f"(signal: {h['target_signal']})")
        gated = store.retrieve(name.strip(), ings.strip(), threshold=args.threshold)
        print(f"\nGated (threshold {args.threshold}): "
              + (f"INJECT [{gated['category']}] {gated['concept']}" if gated else "inject nothing"))
