"""
Week 3 — Recipe Vector Store (ChromaDB + all-mpnet-base-v2)

A thin wrapper around a persistent ChromaDB collection that stores LABELED
recipes for retrieval-augmented classification. Given a new recipe, query()
returns the most semantically similar stored recipes along with their
cuisine / complexity / vibe labels, which main.py injects into the
classification prompt as few-shot examples.

Design decisions (validated in eval_week2.py during the Week 3 interview):
  - Embedding model: all-mpnet-base-v2. Chosen over MiniLM / nomic /
    gemma2:2b because it had the best overall per-category gaps and is the
    only model that made dish-to-dish similarity positive and passed the
    Vibe category. (It is more easily fooled by surface-overlap traps -
    an accepted tradeoff; we measure downstream accuracy to decide if it
    matters.)
  - Embedded text: "{name} - Ingredients: {ingredients}". This is the exact
    representation the eval measured. The ingredients add shared signal
    between related dishes.
  - Labels (cuisine/complexity/vibe) are stored in METADATA ONLY, never in
    the embedded text. Embedding the labels would cause label leakage: a
    new unlabeled query recipe has no labels, so its vector would be
    fundamentally different from stored vectors that DID include label
    words. Matching must be purely on dish + ingredients.
  - Distance space: cosine (matches how the eval scored similarity).
"""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions


DEFAULT_PERSIST_DIR = ".chroma"
DEFAULT_COLLECTION = "recipes"
EMBEDDING_MODEL = "all-mpnet-base-v2"


class RecipeVectorStore:
    """Persistent ChromaDB store of labeled recipes for RAG classification."""

    def __init__(
        self,
        persist_dir: str | Path = DEFAULT_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        model_name: str = EMBEDDING_MODEL,
    ):
        self.persist_dir = str(persist_dir)
        self.collection_name = collection_name
        self.model_name = model_name

        self._client = chromadb.PersistentClient(path=self.persist_dir)
        # ChromaDB calls this embedding function for BOTH add() and query(),
        # which guarantees documents and queries share the same model.
        self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    # -- Text representation ---------------------------------------------------
    @staticmethod
    def doc_text(name: str, ingredients: str) -> str:
        """The exact string we embed. Labels are NEVER included here."""
        ingredients = (ingredients or "").strip()
        if ingredients:
            return f"{name} - Ingredients: {ingredients}"
        return name

    # -- Write path ------------------------------------------------------------
    def add(self, recipes: list[dict]) -> int:
        """
        Add labeled recipes to the store. Each recipe dict needs:
            id           (str) unique identifier
            name         (str)
            ingredients  (str) pipe-separated, as in the dataset
            cuisine      (str) label  -> stored in metadata
            complexity   (str) label  -> stored in metadata
            vibe         (str) label  -> stored in metadata
        Recipes whose id is already in the collection are skipped (idempotent).
        Returns the number of NEW recipes added.
        """
        if not recipes:
            return 0

        existing = set(self._collection.get()["ids"])

        ids, documents, metadatas = [], [], []
        for r in recipes:
            rid = str(r["id"])
            if rid in existing:
                continue
            ids.append(rid)
            documents.append(self.doc_text(r["name"], r.get("ingredients", "")))
            metadatas.append({
                "name": r["name"],
                "cuisine": r.get("cuisine", ""),
                "complexity": r.get("complexity", ""),
                "vibe": r.get("vibe", ""),
            })

        if ids:
            self._collection.add(ids=ids, documents=documents, metadatas=metadatas)
        return len(ids)

    # -- Read path -------------------------------------------------------------
    def query(self, name: str, ingredients: str = "", n_results: int = 3) -> list[dict]:
        """
        Return the n most similar stored recipes to the given query recipe.
        Each result dict contains: name, cuisine, complexity, vibe, distance.
        Lower distance = more similar (cosine distance).
        """
        query_text = self.doc_text(name, ingredients)
        n = min(n_results, max(1, self.count()))
        if self.count() == 0:
            return []

        res = self._collection.query(query_texts=[query_text], n_results=n)

        out = []
        metadatas = res.get("metadatas", [[]])[0]
        distances = res.get("distances", [[]])[0]
        for meta, dist in zip(metadatas, distances):
            out.append({
                "name": meta.get("name", ""),
                "cuisine": meta.get("cuisine", ""),
                "complexity": meta.get("complexity", ""),
                "vibe": meta.get("vibe", ""),
                "distance": round(float(dist), 4),
            })
        return out

    # -- Utilities -------------------------------------------------------------
    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """Delete and recreate the collection (useful for clean re-seeds)."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
