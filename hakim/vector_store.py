"""Vector store implementation for document embeddings."""

import json
import os
import pickle
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np

from hakim.config import config


class VectorStore:
    """Manage document embeddings using FAISS."""

    def __init__(self, store_path: Optional[str] = None):
        """
        Initialize vector store.

        Args:
            store_path: Path to save/load the vector store
        """
        self.store_path = Path(store_path or config.vector_store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)

        self.index: Optional[faiss.Index] = None
        self.documents: List[dict] = []
        self.dimension: Optional[int] = None

        # Try to load existing store
        self._load()

    def add_documents(self, documents: List[dict], embeddings: np.ndarray) -> None:
        """
        Add documents and their embeddings to the store.

        Args:
            documents: List of document chunks with metadata
            embeddings: Numpy array of embeddings (shape: [num_docs, embedding_dim])
        """
        if embeddings.shape[0] != len(documents):
            raise ValueError("Number of embeddings must match number of documents")

        # Initialize index on first add
        if self.index is None:
            self.dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(self.dimension)

        # Add embeddings to FAISS index
        self.index.add(embeddings.astype(np.float32))

        # Store documents
        self.documents.extend(documents)

        print(f"Added {len(documents)} documents to vector store")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[dict]:
        """
        Search for similar documents.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return

        Returns:
            List of most similar documents with scores
        """
        if self.index is None or len(self.documents) == 0:
            return []

        # Ensure query embedding has correct shape
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)

        # Search
        distances, indices = self.index.search(query_embedding, min(top_k, len(self.documents)))

        # Format results
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.documents):
                results.append(
                    {
                        "document": self.documents[idx],
                        "score": float(dist),
                        "similarity": 1 / (1 + float(dist)),  # Convert distance to similarity
                    }
                )

        return results

    def save(self) -> None:
        """Save the vector store to disk."""
        if self.index is None:
            print("No index to save")
            return

        # Save FAISS index
        index_path = self.store_path / "index.faiss"
        faiss.write_index(self.index, str(index_path))

        # Save documents
        docs_path = self.store_path / "documents.pkl"
        with open(docs_path, "wb") as f:
            pickle.dump(self.documents, f)

        # Save metadata
        metadata_path = self.store_path / "metadata.json"
        metadata = {
            "dimension": self.dimension,
            "num_documents": len(self.documents),
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"✓ Vector store saved to {self.store_path}")

    def _load(self) -> None:
        """Load the vector store from disk."""
        index_path = self.store_path / "index.faiss"
        docs_path = self.store_path / "documents.pkl"
        metadata_path = self.store_path / "metadata.json"

        if not index_path.exists() or not docs_path.exists():
            return

        try:
            # Load FAISS index
            self.index = faiss.read_index(str(index_path))

            # Load documents
            with open(docs_path, "rb") as f:
                self.documents = pickle.load(f)

            # Load metadata
            if metadata_path.exists():
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
                    self.dimension = metadata.get("dimension")

            print(f"✓ Loaded vector store with {len(self.documents)} documents")
        except Exception as e:
            print(f"Warning: Could not load existing vector store: {e}")
            self.index = None
            self.documents = []

    def clear(self) -> None:
        """Clear the vector store."""
        self.index = None
        self.documents = []
        self.dimension = None
        print("Vector store cleared")

    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        return {
            "num_documents": len(self.documents),
            "dimension": self.dimension,
            "index_initialized": self.index is not None,
        }
