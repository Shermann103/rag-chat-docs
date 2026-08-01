# rag/llm.py
"""Construye el modelo de lenguaje (Ollama / llama3.2) para la generación."""
from langchain_ollama import ChatOllama

from rag.config import LLM_MODEL, OLLAMA_BASE_URL


def get_llm() -> ChatOllama:
    """Devuelve el LLM configurado, listo para generar respuestas."""
    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,  # 0 = respuestas más deterministas y fieles al contexto
    )
    return llm