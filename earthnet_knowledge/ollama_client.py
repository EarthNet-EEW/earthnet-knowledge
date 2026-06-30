"""Thin Ollama client (embeddings + generation) + cosine similarity.

Local/sovereign inference: the data never leaves the operator — aligned with
EarthNet's privacy-first design. Models are configurable via env.
"""
from __future__ import annotations

import os

import numpy as np
import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EARTHNET_EMBED_MODEL", "nomic-embed-text")
GEN_MODEL = os.environ.get("EARTHNET_GEN_MODEL", "llama3.1:8b")


def embed(text: str) -> np.ndarray:
    """Embed text with the configured embedding model."""
    r = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    r.raise_for_status()
    return np.asarray(r.json()["embedding"], dtype=float)


def generate(prompt: str) -> str:
    """Generate a completion with the configured chat model."""
    r = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": GEN_MODEL, "prompt": prompt, "stream": False},
        timeout=180,
    )
    r.raise_for_status()
    return r.json()["response"].strip()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
