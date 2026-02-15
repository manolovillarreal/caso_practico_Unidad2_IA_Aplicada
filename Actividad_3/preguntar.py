import json
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# ==========================
# CONFIGURACIÓN
# ==========================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

INDICE_PATH = OUTPUT_DIR / "indice.faiss"
METADATA_PATH = OUTPUT_DIR / "metadata.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "google/flan-t5-base"

TOP_K = 2

# ==========================
# CARGAR ÍNDICE Y MODELOS
# ==========================

def cargar_sistema():
    print("📦 Cargando índice FAISS...")
    index = faiss.read_index(str(INDICE_PATH))

    print("📚 Cargando metadata...")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print("🧠 Cargando modelo de embeddings...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    print("🤖 Cargando modelo generativo...")
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL)

    return index, metadata, embedder, tokenizer, model


# ==========================
# RECUPERACIÓN
# ==========================

def recuperar_contexto(pregunta, index, metadata, embedder):
    pregunta_embedding = embedder.encode([pregunta], convert_to_numpy=True)

    distances, indices = index.search(pregunta_embedding, TOP_K)

    resultados = []
    for idx in indices[0]:
        resultados.append(metadata[idx])

    return resultados


# ==========================
# GENERACIÓN
# ==========================

def generar_respuesta(pregunta, contexto_docs, tokenizer, model):

    contexto_texto = "\n\n".join([doc["content"] for doc in contexto_docs])

    prompt = f"""
    Eres un asistente jurídico experto en derecho colombiano.

    Responde únicamente con base en el contexto proporcionado.
    Si el contexto no contiene la información suficiente, responde:
    "No se encontró información suficiente en la base jurídica."

    Contexto:
    {contexto_texto}

    Pregunta:
    {pregunta}

    Respuesta:
    """


    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)

    outputs = model.generate(
        **inputs,
        max_new_tokens=250,
        do_sample=False
    )


    respuesta = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return respuesta


# ==========================
# MAIN INTERACTIVO
# ==========================

def main():
    index, metadata, embedder, tokenizer, model = cargar_sistema()

    print("\n==============================")
    print("📚 Sistema RAG Jurídico listo")
    print("Escribe 'salir' para terminar")
    print("==============================\n")

    while True:
        pregunta = input("❓ Tu pregunta: ")

        if pregunta.lower() == "salir":
            break

        contexto = recuperar_contexto(pregunta, index, metadata, embedder)

        respuesta = generar_respuesta(
            pregunta,
            contexto,
            tokenizer,
            model
        )

        print("\n🧾 Respuesta:")
        print(respuesta)

        print("\n📌 Fuentes utilizadas:")
        for doc in contexto:
            print(f"- {doc['source']} (chunk {doc['chunk_id']})")

        print("\n-----------------------------------\n")


if __name__ == "__main__":
    main()
