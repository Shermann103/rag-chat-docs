# RAG Chat sobre Documentos

Chat que responde preguntas sobre tus propios documentos (PDF) usando **RAG** (Retrieval-Augmented Generation). El sistema indexa documentos localmente y responde preguntas fundamentando cada respuesta en el contenido recuperado, en lugar de depender solo del conocimiento interno del modelo.

Todo corre en local y sin costo: los modelos se ejecutan con [Ollama](https://ollama.com), así que no se requieren claves de API ni servicios de pago.

## Stack

- **Backend:** FastAPI + LangChain + ChromaDB
- **LLM y embeddings:** Ollama (local, gratis) — `llama3.2` (generación) y `nomic-embed-text` (embeddings)
- **Frontend:** React

## Estado del proyecto

| Componente | Estado |
|---|---|
| Pipeline RAG (carga, chunking, embeddings, indexado, consulta) | Funcional (CLI) |
| API REST (FastAPI) | Pendiente |
| Frontend (React) | Pendiente |
| Orquestación con LangGraph | Pendiente |
| Integración MCP | Pendiente |

Actualmente el pipeline RAG funciona de punta a punta desde la línea de comandos. La capa de API y el frontend están en desarrollo.

## Cómo funciona el RAG

El sistema opera en dos fases.

**Fase de indexado (una sola vez por documento).** Los PDF se cargan y se dividen en fragmentos pequeños (*chunks*). Cada chunk se convierte en un vector numérico (*embedding*) que representa su significado, y esos vectores se guardan en una base de datos vectorial (ChromaDB) que persiste en disco.

**Fase de consulta (en cada pregunta).** La pregunta del usuario se convierte en un embedding con el mismo modelo, se buscan en ChromaDB los chunks cuyos vectores son más cercanos (búsqueda por similitud), y esos chunks se inyectan como contexto en el prompt que se envía al LLM. El modelo redacta la respuesta apoyándose en ese contexto recuperado.

Este enfoque reduce las alucinaciones porque obliga al modelo a responder desde documentos verificables, y permite citar la fuente (página) de cada respuesta gracias a los metadatos que se preservan a lo largo del pipeline.

```
Indexado:  PDF → chunks → embeddings → ChromaDB (en disco)
Consulta:  pregunta → embedding → búsqueda por similitud → contexto + pregunta → LLM → respuesta
```

## Arquitectura del backend

El pipeline está dividido en módulos con una responsabilidad cada uno, bajo `backend/rag/`:

| Módulo | Responsabilidad |
|---|---|
| `config.py` | Rutas y parámetros centralizados (modelo, tamaño de chunk, `k`, etc.) |
| `loader.py` | Carga de PDF y extracción de texto (una página por `Document`) |
| `splitter.py` | Chunking con `RecursiveCharacterTextSplitter` |
| `embeddings.py` | Modelo de embeddings (`nomic-embed-text` vía Ollama) |
| `vectorstore.py` | Indexado y acceso a ChromaDB |
| `llm.py` | Modelo de generación (`llama3.2` vía Ollama) |
| `query.py` | Consulta completa: recuperación + generación |

Parámetros por defecto (en `config.py`): tamaño de chunk 1000 caracteres, solape 200, y recuperación de los 4 chunks más relevantes por consulta.

## Requisitos previos

- **Python 3.10+**
- **[Ollama](https://ollama.com)** instalado y en ejecución
- Los modelos descargados en Ollama:

  ```bash
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```

## Instalación

```bash
# Clonar el repositorio
git clone https://github.com/Shermann103/rag-chat-docs.git
cd rag-chat-docs/backend

# Crear y activar el entorno virtual
python -m venv venv
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

# Instalar dependencias
pip install fastapi uvicorn langchain langchain-community langchain-ollama langchain-chroma chromadb pypdf python-multipart
```

> Nota: la carpeta `backend/data/` se incluye vacía en el repo. Debes colocar ahí al menos un PDF antes de indexar.

## Uso

Con Ollama en ejecución y desde la carpeta `backend/` (con el entorno virtual activo):

```bash
# 1. Coloca uno o más PDF en backend/data/

# 2. Indexa los documentos (fase de indexado, una sola vez)
python -m rag.vectorstore

# 3. Haz una consulta (fase de consulta)
python -m rag.query
```

Cada módulo puede ejecutarse de forma individual para inspeccionar su salida, gracias a un bloque de prueba en cada uno:

```bash
python -m rag.loader      # ver páginas y metadatos extraídos
python -m rag.splitter    # ver cómo se trocea el texto
python -m rag.embeddings  # ver un vector y una prueba de similitud
```

## Estructura del proyecto

```
rag-chat-docs/
├── backend/
│   ├── data/            # PDFs a indexar (contenido ignorado por Git)
│   ├── rag/             # Pipeline RAG modular
│   │   ├── config.py
│   │   ├── loader.py
│   │   ├── splitter.py
│   │   ├── embeddings.py
│   │   ├── vectorstore.py
│   │   ├── llm.py
│   │   └── query.py
│   ├── chroma_db/       # Índice vectorial persistido (generado, ignorado por Git)
│   └── venv/            # Entorno virtual (ignorado por Git)
└── frontend/            # Aplicación React (en desarrollo)
```

## Próximos pasos

- Exponer el pipeline mediante una API REST con FastAPI
- Construir el frontend en React para el chat
- Orquestar el flujo de consulta con LangGraph
- Integrar herramientas externas vía MCP
