"""Audio, metadata, collaborative, and taste embeddings."""

from jellyfy_sr.embeddings.pipeline import EmbeddingReport, build_embeddings
from jellyfy_sr.embeddings.vector import cosine

__all__ = ["EmbeddingReport", "build_embeddings", "cosine"]
