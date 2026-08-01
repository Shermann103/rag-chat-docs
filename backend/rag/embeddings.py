# rag/embeddings.py
"""PASO 3 del pipeline: construir el modelo de embeddings (Ollama / nomic-embed-text).

Este mismo objeto se usa en DOS momentos:
  - al indexar: para vectorizar cada chunk
  - al consultar: para vectorizar la pregunta del usuario
Deben ser el mismo modelo, o los vectores no serían comparables.
"""
from langchain_ollama import OllamaEmbeddings

from rag.config import EMBEDDING_MODEL, OLLAMA_BASE_URL


def get_embeddings() -> OllamaEmbeddings:
    """Devuelve el modelo de embeddings configurado, listo para usar."""
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    return embeddings


if __name__ == "__main__":
    embeddings = get_embeddings()

    # Vectorizamos un texto de prueba para ver qué sale
    texto = "El mecanismo de atención permite al modelo enfocarse en partes relevantes."
    vector = embeddings.embed_query(texto)

    print("Texto vectorizado:", texto)
    print("Dimensiones del vector:", len(vector))
    print("Primeros 8 números del vector:")
    print(vector[:8])

    # Demostración de similitud semántica vs. texto no relacionado
    import math

    def coseno(a, b):
        producto = sum(x * y for x, y in zip(a, b))
        norma_a = math.sqrt(sum(x * x for x in a))
        norma_b = math.sqrt(sum(y * y for y in b))
        return producto / (norma_a * norma_b)

    v_parecido = embeddings.embed_query("La atención ayuda al modelo a mirar lo importante.")
    v_distinto = embeddings.embed_query("Hoy voy a preparar una sopa de tomate para la cena.")

    print("\nSimilitud con texto PARECIDO:", round(coseno(vector, v_parecido), 4))
    print("Similitud con texto DISTINTO:", round(coseno(vector, v_distinto), 4))