"""Embedding strategy implementations: V1ChromaEmbedding (default fallback) / BGEM3Embedding (A1) / APIEmbedding.

Each implementation self-reports availability (whether it can initialize successfully); the registry degrades based on this — it never propagates initialization exceptions to the caller.
"""
from .base import EmbeddingProvider, NullEmbedding
from .v1_chroma import V1ChromaEmbedding
from .bge_m3 import BGEM3Embedding
from .api import APIEmbedding

__all__ = [
    "EmbeddingProvider",
    "NullEmbedding",
    "V1ChromaEmbedding",
    "BGEM3Embedding",
    "APIEmbedding",
]
