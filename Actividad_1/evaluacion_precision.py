# ============================================================
# EVALUACIÓN DE PRECISIÓN - JustIA
# ============================================================

import os
import sys
import time
import torch
import argparse

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F


# ============================================================
# CONFIGURACIÓN
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "modelo_justia")

# ============================================================
# VALIDAR EXISTENCIA DEL MODELO
# ============================================================

if not os.path.exists(MODEL_PATH):
    print(f"❌ Error: No existe el modelo en '{MODEL_PATH}'")
    print("Primero debes entrenar el modelo.")
    sys.exit(1)

# ============================================================
# ARGUMENTOS DE CONSOLA
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--texto", type=str, required=True, help="Texto a evaluar")
args = parser.parse_args()

texto_input = args.texto.strip()

if not texto_input:
    print("❌ El texto no puede estar vacío.")
    sys.exit(1)

# ============================================================
# CARGA DEL MODELO
# ============================================================

print("🔄 Cargando modelo...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

print(f"✅ Modelo cargado en dispositivo: {device}")

# ============================================================
# TOKENIZACIÓN
# ============================================================

inputs = tokenizer(
    texto_input,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=128
)

inputs = {k: v.to(device) for k, v in inputs.items()}

# ============================================================
# INFERENCIA
# ============================================================

start_time = time.time()

with torch.no_grad():
    outputs = model(**inputs)

end_time = time.time()
elapsed_time = end_time - start_time

logits = outputs.logits
probabilities = F.softmax(logits, dim=1)

predicted_class_id = torch.argmax(probabilities, dim=1).item()
confidence = probabilities[0][predicted_class_id].item()

label_name = model.config.id2label[predicted_class_id]

# ============================================================
# RESULTADOS
# ============================================================

print("\n================ RESULTADO ================")
print(f"📄 Texto evaluado: {texto_input}")
print(f"🏷 Clase predicha: {label_name}")
print(f"🎯 Confianza: {confidence:.4f}")
print(f"⏱ Tiempo de inferencia: {elapsed_time:.4f} segundos")
print("===========================================\n")
