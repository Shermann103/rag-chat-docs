# rag/config.py
"""Configuración central del pipeline RAG.
Todas las rutas y parámetros ajustables viven aquí.
"""
from pathlib import Path

# Carpeta backend/ (dos niveles arriba de este archivo: rag/config.py -> rag/ -> backend/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Dónde están los PDFs a indexar
DATA_DIR = BASE_DIR / "data"

# Dónde ChromaDB persistirá los vectores en disco
CHROMA_DIR = BASE_DIR / "chroma_db"

# Modelos de Ollama (los que ya tienes descargados)
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
OLLAMA_BASE_URL = "http://localhost:11434"

# Parámetros de chunking
CHUNK_SIZE = 1000       # tamaño objetivo de cada trozo, en caracteres
CHUNK_OVERLAP = 200     # solape entre trozos consecutivos, en caracteres

# Nombre de la colección en ChromaDB
COLLECTION_NAME = "pdf_documents"

# Cuántos chunks recuperar por consulta
RETRIEVAL_K = 4