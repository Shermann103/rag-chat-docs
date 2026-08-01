# rag/splitter.py
"""PASO 2 del pipeline: trocear (chunking) los Documents en fragmentos más pequeños."""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from rag.config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(documents: list[Document]) -> list[Document]:
    """Divide una lista de Documents (páginas) en chunks más pequeños.

    Cada chunk sigue siendo un Document y HEREDA el metadata de su página de origen,
    así que conserva 'source' y 'page' para poder citar la fuente después.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Orden de separadores: párrafo -> línea -> espacio -> carácter
        separators=["\n\n", "\n", " ", ""],
        length_function=len,  # medimos longitud en caracteres
    )

    chunks = splitter.split_documents(documents)
    return chunks


if __name__ == "__main__":
    from rag.loader import load_all_pdfs

    # Cargamos y troceamos
    documents = load_all_pdfs()
    chunks = split_documents(documents)

    print(f"\n{len(documents)} páginas -> {len(chunks)} chunks")

    # Inspeccionamos un chunk del medio para ver el resultado
    ejemplo = chunks[len(chunks) // 2]
    print("\n--- Inspección de un chunk ---")
    print("Metadata:", ejemplo.metadata)
    print("Longitud:", len(ejemplo.page_content), "caracteres")
    print("Contenido:")
    print(ejemplo.page_content)