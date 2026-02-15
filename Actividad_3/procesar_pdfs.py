import os
import json
import re
import time
from pathlib import Path
import pdfplumber

# ==========================
# CONFIGURACIÓN DE RUTAS
# ==========================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 250

# ==========================
# UTILIDADES
# ==========================

def limpiar_texto(texto: str) -> str:
    """
    Limpieza básica de texto jurídico.
    """
    texto = re.sub(r'\n{2,}', '\n', texto)
    texto = re.sub(r'[ \t]+', ' ', texto)
    texto = texto.strip()
    return texto


def dividir_en_chunks(texto: str, chunk_size: int, overlap: int):
    chunks = []
    inicio = 0
    longitud = len(texto)

    while inicio < longitud:
        fin = inicio + chunk_size
        chunk = texto[inicio:fin]
        chunks.append(chunk)
        inicio = fin - overlap

    return chunks


def extraer_texto_pdf(ruta_pdf: Path) -> str:
    texto_completo = ""

    with pdfplumber.open(ruta_pdf) as pdf:
        for pagina in pdf.pages:
            texto = pagina.extract_text()
            if texto:
                texto_completo += texto + "\n"

    return texto_completo


# ==========================
# PROCESAMIENTO PRINCIPAL
# ==========================



def procesar_pdfs():
    inicio_tiempo = time.perf_counter()

    if not DATA_DIR.exists():
        print(f"❌ No existe la carpeta: {DATA_DIR}")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)

    documentos_procesados = []
    total_pdfs = 0

    for archivo in DATA_DIR.glob("*.pdf"):
        total_pdfs += 1
        print(f"\n📄 Procesando: {archivo.name}")

        inicio_pdf = time.perf_counter()

        texto = extraer_texto_pdf(archivo)

        if not texto:
            print(f"⚠ No se pudo extraer texto de {archivo.name}")
            continue

        texto_limpio = limpiar_texto(texto)

        chunks = dividir_en_chunks(
            texto_limpio,
            CHUNK_SIZE,
            CHUNK_OVERLAP
        )

        for i, chunk in enumerate(chunks):
            documentos_procesados.append({
                "source": archivo.name,
                "chunk_id": i,
                "content": chunk
            })

        fin_pdf = time.perf_counter()
        duracion_pdf = fin_pdf - inicio_pdf

        print(f"   📦 Chunks generados: {len(chunks)}")
        print(f"   ⏱ Tiempo de procesamiento: {duracion_pdf:.2f} segundos")

    output_file = OUTPUT_DIR / "documentos_procesados.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(documentos_procesados, f, ensure_ascii=False, indent=2)

    fin_tiempo = time.perf_counter()
    duracion = fin_tiempo - inicio_tiempo

    print("\n✅ Procesamiento finalizado")
    print(f"📚 PDFs procesados: {total_pdfs}")
    print(f"📦 Total chunks generados: {len(documentos_procesados)}")
    print(f"💾 Archivo creado en: {output_file}")
    print(f"⏱ Tiempo total de procesamiento: {duracion:.2f} segundos")


if __name__ == "__main__":
    procesar_pdfs()
