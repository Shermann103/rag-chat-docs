# rag/query.py
"""PASO 5 del pipeline: consulta completa — recuperación (retrieval) + generación."""
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from rag.config import RETRIEVAL_K
from rag.vectorstore import get_vectorstore
from rag.llm import get_llm


# Plantilla del prompt aumentado. {context} y {question} se rellenan en cada consulta.
PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un asistente que responde preguntas usando ÚNICAMENTE el contexto "
     "proporcionado. Si la respuesta no está en el contexto, di que no tienes "
     "esa información. Sé claro y conciso. Puedes responder en español aunque "
     "el contexto esté en inglés."),
    ("human",
     "Contexto:\n{context}\n\nPregunta: {question}"),
])


def retrieve(pregunta: str, k: int = RETRIEVAL_K) -> list[Document]:
    """Recupera los k chunks más relevantes (búsqueda por similitud, sin LLM)."""
    vectorstore = get_vectorstore()
    return vectorstore.similarity_search(pregunta, k=k)


def format_context(chunks: list[Document]) -> str:
    """Junta los chunks recuperados en un solo bloque de texto para el prompt."""
    partes = []
    for chunk in chunks:
        pagina = chunk.metadata.get("page_label", "?")
        partes.append(f"[Página {pagina}]\n{chunk.page_content}")
    return "\n\n".join(partes)


def answer(pregunta: str, k: int = RETRIEVAL_K) -> dict:
    """Pipeline de consulta completo: recupera contexto y genera una respuesta.

    Devuelve un dict con la respuesta y las fuentes (para poder citar).
    """
    # 1. Recuperación
    chunks = retrieve(pregunta, k=k)
    context = format_context(chunks)

    # 2. Construcción del prompt aumentado
    prompt = PROMPT_TEMPLATE.invoke({"context": context, "question": pregunta})

    # 3. Generación
    llm = get_llm()
    respuesta = llm.invoke(prompt)

    # Reunimos las fuentes (páginas usadas) para trazabilidad
    fuentes = sorted({c.metadata.get("page_label", "?") for c in chunks})

    return {
        "respuesta": respuesta.content,
        "fuentes": fuentes,
    }


if __name__ == "__main__":
    pregunta = "¿Qué es self-attention y por qué es útil?"

    print(f"Pregunta: {pregunta}\n")
    resultado = answer(pregunta)

    print("=== Respuesta ===")
    print(resultado["respuesta"])
    print("\n=== Fuentes (páginas) ===")
    print(", ".join(resultado["fuentes"]))