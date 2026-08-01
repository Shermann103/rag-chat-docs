# rag/loader.py
"""PASO 1 del pipeline: cargar PDFs y convertirlos en Documents de LangChain."""
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from rag.config import DATA_DIR


def load_pdf(pdf_path: Path) -> list[Document]:
    """Carga un solo PDF y devuelve una lista de Documents (uno por página)."""
    loader = PyPDFLoader(str(pdf_path))
    documents = loader.load()
    return documents


def load_all_pdfs(data_dir: Path = DATA_DIR) -> list[Document]:
    """Carga todos los PDFs de la carpeta data/ y los junta en una sola lista."""
    all_documents: list[Document] = []

    pdf_files = list(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No se encontraron PDFs en {data_dir}")

    for pdf_path in pdf_files:
        print(f"Cargando: {pdf_path.name}")
        docs = load_pdf(pdf_path)
        print(f"  -> {len(docs)} páginas extraídas")
        all_documents.extend(docs)

    print(f"\nTotal: {len(all_documents)} páginas de {len(pdf_files)} PDF(s)")
    return all_documents


# Bloque de prueba: se ejecuta solo si corres este archivo directamente
if __name__ == "__main__":
    docs = load_all_pdfs()

    # Inspeccionamos el primer Document para entender su estructura
    primer_doc = docs[0]
    print("\n--- Inspección del primer Document ---")
    print("Metadata:", primer_doc.metadata)
    print("Primeros 300 caracteres del contenido:")
    print(primer_doc.page_content[:300])