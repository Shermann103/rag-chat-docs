# rag/vectorstore.py
"""PASO 4 del pipeline: indexar los chunks en ChromaDB (persistente en disco).

Aquí se juntan las piezas anteriores:
  loader -> splitter -> embeddings -> ChromaDB
"""
from langchain_chroma import Chroma

from rag.config import CHROMA_DIR, COLLECTION_NAME
from rag.embeddings import get_embeddings


def build_vectorstore() -> Chroma:
    """Ejecuta el pipeline completo de indexado y persiste los vectores en disco.

    Devuelve el objeto Chroma ya poblado.
    """
    # Importamos aquí dentro para no cargar los PDFs si solo queremos consultar
    from rag.loader import load_all_pdfs
    from rag.splitter import split_documents

    print("== Fase de indexado ==")
    documents = load_all_pdfs()
    chunks = split_documents(documents)
    print(f"\nIndexando {len(chunks)} chunks en ChromaDB...")

    embeddings = get_embeddings()

    # from_documents: vectoriza cada chunk y lo guarda, todo en un paso
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )

    print(f"Listo. Vectores persistidos en: {CHROMA_DIR}")
    return vectorstore


def get_vectorstore() -> Chroma:
    """Abre el vector store YA EXISTENTE en disco, sin re-indexar.

    Se usa en la fase de consulta: conecta a la colección persistida.
    """
    embeddings = get_embeddings()
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    return vectorstore


if __name__ == "__main__":
    vectorstore = build_vectorstore()

    # Verificamos que quedó poblado
    count = vectorstore._collection.count()
    print(f"\nLa colección '{COLLECTION_NAME}' tiene {count} vectores.")