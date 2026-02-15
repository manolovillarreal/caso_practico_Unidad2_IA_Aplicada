# ============================================================
# PROYECTO: JustIA - Clasificación Jurídica con BETO
# ============================================================

import os
import sys
import json
import re
import torch
import time


from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


# ============================================================
# CONFIGURACIÓN
# ============================================================

MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "textos_juridicos.json")
RESULTADOS_DIR = os.path.join(BASE_DIR, "resultados")
MODEL_OUTPUT_DIR = os.path.join(BASE_DIR, "modelo_justia")

# ============================================================
#  VALIDACIÓN Y CARGA SEGURA DEL JSON
# ============================================================

if not os.path.exists(DATASET_PATH):
    print(f"❌ Error: El archivo '{DATASET_PATH}' no existe.")
    sys.exit(1)

try:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
except json.JSONDecodeError:
    print(f"❌ Error: El archivo '{DATASET_PATH}' no es un JSON válido.")
    sys.exit(1)
except Exception as e:
    print(f"❌ Error inesperado al leer el archivo: {e}")
    sys.exit(1)

if not isinstance(data, list) or len(data) == 0:
    print("❌ Error: El dataset debe ser una lista no vacía.")
    sys.exit(1)

print(f"✅ Dataset cargado correctamente. Registros: {len(data)}")

# ============================================================
# VALIDACIÓN DE ESTRUCTURA
# ============================================================

required_keys = {"text", "label"}

for i, item in enumerate(data):
    if not isinstance(item, dict):
        print(f"❌ Error: El registro en índice {i} no es un objeto JSON válido.")
        sys.exit(1)

    missing = required_keys - item.keys()
    if missing:
        print(f"❌ Error: El registro en índice {i} no contiene las claves: {missing}")
        sys.exit(1)

    if not isinstance(item["text"], str) or not item["text"].strip():
        print(f"❌ Error: El campo 'text' en índice {i} es inválido o vacío.")
        sys.exit(1)

    if not isinstance(item["label"], str) or not item["label"].strip():
        print(f"❌ Error: El campo 'label' en índice {i} es inválido o vacío.")
        sys.exit(1)

print("✅ Validación de estructura completada.")

# ============================================================
# CREAR DATASET HUGGINGFACE
# ============================================================

dataset = Dataset.from_list(data)

# ============================================================
# PREPROCESAMIENTO DE TEXTO
# ============================================================

def preprocess_text(example):
    texto = example["text"]
    texto = re.sub(r"\s+", " ", texto)
    texto = re.sub(r"[^\w\sáéíóúÁÉÍÓÚñÑ.,]", "", texto)
    texto = texto.strip()
    example["text"] = texto
    return example

dataset = dataset.map(preprocess_text)

print("✅ Preprocesamiento completado.")

# ============================================================
# CODIFICACIÓN DE ETIQUETAS
# ============================================================

labels = sorted(list(set(item["label"] for item in data)))
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for label, i in label2id.items()}

def encode_labels(example):
    example["label"] = label2id[example["label"]]
    return example

dataset = dataset.map(encode_labels)

print("✅ Etiquetas codificadas:", label2id)

# ============================================================
# DIVISIÓN TRAIN / TEST
# ============================================================

dataset = dataset.train_test_split(test_size=0.2, seed=42)

print("Train size:", len(dataset["train"]))
print("Test size:", len(dataset["test"]))

# ============================================================
# CARGA DEL MODELO Y TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)

# Detectar dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print(f"✅ Usando dispositivo: {device}")

# ============================================================
# TOKENIZACIÓN
# ============================================================

def tokenize_function(example):
    return tokenizer(
        example["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

dataset = dataset.map(tokenize_function, batched=True)

# Quitar columna text (ya tokenizada)
dataset = dataset.remove_columns(["text"])

# Formato PyTorch
dataset.set_format("torch")

print("✅ Tokenización completada.")

# ============================================================
# MÉTRICAS DE EVALUACIÓN
# ============================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="weighted")
    precision = precision_score(labels, predictions, average="weighted")
    recall = recall_score(labels, predictions, average="weighted")

    return {
        "accuracy": accuracy,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }

# ============================================================
# CONFIGURACIÓN DE ENTRENAMIENTO
# ============================================================

training_args = TrainingArguments(
    output_dir=RESULTADOS_DIR,
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
    load_best_model_at_end=True
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
    compute_metrics=compute_metrics
)

# ============================================================
# ENTRENAMIENTO
# ============================================================

print("🚀 Iniciando fine-tuning...")

start_time = time.time()

trainer.train()

print("\n📊 Evaluación final sobre el conjunto de prueba:")
metrics = trainer.evaluate()
for k, v in metrics.items():
    print(f"{k}: {v}")


elapsed_time = time.time() - start_time

minutes = int(elapsed_time // 60)
seconds = int(elapsed_time % 60)

print(f"\n⏱ Tiempo total de entrenamiento: {minutes} min {seconds} seg")

# ============================================================
# GUARDAR MODELO
# ============================================================

trainer.save_model(MODEL_OUTPUT_DIR)
tokenizer.save_pretrained(MODEL_OUTPUT_DIR)

print(f"✅ Modelo entrenado y guardado en {MODEL_OUTPUT_DIR}")
