import json
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

# ==========================
# CONFIGURACIÓN
# ==========================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

DOCUMENTOS_PATH = OUTPUT_DIR / "documentos_procesados.json"
INDICE_PATH = OUTPUT_DIR / "indice.faiss"
METADATA_PATH = OUTPUT_DIR / "metadata.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ==========================
# CARGAR DOCUMENTOS
# ==========================

def cargar_documentos():
    if not DOCUMENTOS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró {DOCUMENTOS_PATH}. Ejecuta primero procesar_pdfs.py"
        )

    with open(DOCUMENTOS_PATH, "r", encoding="utf-8") as f:
        documentos = json.load(f)

    textos = [doc["content"] for doc in documentos]

    return documentos, textos


# ==========================
# CONSTRUIR ÍNDICE
# ==========================

def construir_indice():
    print("📚 Cargando documentos...")
    documentos, textos = cargar_documentos()

    print("🧠 Cargando modelo de embeddings...")
    modelo = SentenceTransformer(EMBEDDING_MODEL)

    print("🔄 Generando embeddings...")
    embeddings = modelo.encode(
        textos,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    dimension = embeddings.shape[1]

    print("📦 Creando índice FAISS...")
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    print("💾 Guardando índice...")
    faiss.write_index(index, str(INDICE_PATH))

    print("💾 Guardando metadata...")
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(documentos, f, ensure_ascii=False, indent=2)

    print("\n✅ Índice construido correctamente")
    print(f"📌 Total documentos indexados: {len(textos)}")
    print(f"📁 Índice guardado en: {INDICE_PATH}")
    print(f"📁 Metadata guardada en: {METADATA_PATH}")


if __name__ == "__main__":
    construir_indice()
