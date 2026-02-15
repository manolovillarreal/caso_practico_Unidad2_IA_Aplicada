import os
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

# ==========================================================
# CONFIGURACIÓN DE RUTAS
# ==========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "..", "Actividad_1", "textos_juridicos.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "Actividad_4_resultados")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# 1️⃣ CARGAR DATASET
# ==========================================================
if not os.path.exists(JSON_PATH):
    raise FileNotFoundError(f"No se encontró el archivo: {JSON_PATH}")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)

if "text" not in df.columns or "label" not in df.columns:
    raise ValueError("El JSON debe contener las claves 'text' y 'label'.")

print(f"✅ Dataset cargado correctamente. Total fragmentos: {len(df)}")

# ==========================================================
# 2️⃣ CARGAR MODELO DE EMBEDDINGS
# ==========================================================
start_time = time.time()

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

print(f"✅ Modelo cargado en {round(time.time() - start_time, 2)} segundos.")

# ==========================================================
# 3️⃣ GENERAR EMBEDDINGS
# ==========================================================
print("🔄 Generando embeddings semánticos...")
start_time = time.time()

embeddings = model.encode(df["text"].tolist(), show_progress_bar=True)

print(f"✅ Embeddings generados en {round(time.time() - start_time, 2)} segundos.")

# ==========================================================
# 4️⃣ CLUSTERING CON KMEANS
# ==========================================================
n_clusters = df["label"].nunique()

print(f"📊 Aplicando KMeans con {n_clusters} clusters...")
start_time = time.time()

kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(embeddings)

print(f"✅ Clustering realizado en {round(time.time() - start_time, 2)} segundos.")

# ==========================================================
# 5️⃣ ASIGNAR TEMA DOMINANTE A CADA CLUSTER
# ==========================================================
print("🔎 Asignando tema dominante a cada cluster...")

cluster_topic_map = (
    df.groupby("cluster")["label"]
    .agg(lambda x: x.value_counts().idxmax())
    .to_dict()
)

df["cluster_tema"] = df["cluster"].map(cluster_topic_map)

print("📌 Mapeo cluster → tema:")
for k, v in cluster_topic_map.items():
    print(f"   Cluster {k} → {v}")

# ==========================================================
# 6️⃣ ESTADÍSTICAS
# ==========================================================
stats = df.groupby(["cluster", "cluster_tema"]).size().reset_index(name="num_fragmentos")
print("\n📊 Estadísticas por cluster:")
print(stats)

stats.to_csv(os.path.join(OUTPUT_DIR, "clusters_estadisticas.csv"), index=False)
df.to_csv(os.path.join(OUTPUT_DIR, "clusters_resultados.csv"), index=False)

# ==========================================================
# 7️⃣ VISUALIZACIÓN CON t-SNE
# ==========================================================
print("🎨 Reducción dimensional con t-SNE...")

tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
embeddings_2d = tsne.fit_transform(embeddings)

df["tsne_x"] = embeddings_2d[:, 0]
df["tsne_y"] = embeddings_2d[:, 1]

plt.figure(figsize=(10, 7))
sns.scatterplot(
    x="tsne_x",
    y="tsne_y",
    hue="cluster_tema",
    palette="Set1",
    data=df,
    s=70
)

plt.title("Clustering temático de fragmentos jurídicos (Sentence-BERT + KMeans)")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(title="Tema")

grafico_path = os.path.join(OUTPUT_DIR, "visualizacion_clusters.png")
plt.savefig(grafico_path)
plt.show()

print(f"\n💾 Visualización guardada en: {grafico_path}")
print("\n🎉 Proceso finalizado correctamente.")
