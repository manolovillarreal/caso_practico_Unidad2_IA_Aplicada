# Caso Práctico Unidad 2

## Implementación Progresiva de Modelos de IA para Análisis Jurídico (JustIA)

## 📌 Introducción

Este caso práctico tiene como objetivo aplicar técnicas de Inteligencia
Artificial y Procesamiento de Lenguaje Natural (NLP) en el análisis
automatizado de textos jurídicos.

A lo largo de las actividades se desarrollan diferentes enfoques:

-   Clasificación automática con BERT.
-   Extracción de entidades nombradas (NER).
-   Implementación de un sistema RAG (Retrieval-Augmented Generation).
-   Agrupamiento semántico mediante embeddings y clustering.

El proyecto simula componentes fundamentales de un sistema inteligente
de asistencia jurídica, integrando modelos preentrenados, embeddings
semánticos y técnicas de aprendizaje automático.

------------------------------------------------------------------------

# 📂 Estructura General del Proyecto

    Caso practico U2/
    │
    ├── Actividad_1/   → Clasificación con BERT
    ├── Actividad_2/   → Extracción de entidades (NER)
    ├── Actividad_3/   → Sistema RAG jurídico
    ├── Actividad_4/   → Clustering semántico
    └── venv/          → Entorno virtual

------------------------------------------------------------------------

# ⚙️ Instalación del Entorno

### 1️⃣ Crear entorno virtual

    python -m venv venv

### 2️⃣ Activarlo

Windows (PowerShell):

    venv\Scripts\activate

Mac/Linux:

    source venv/bin/activate

### 3️⃣ Instalar dependencias principales

    pip install torch transformers datasets scikit-learn
    pip install sentence-transformers faiss-cpu
    pip install spacy matplotlib seaborn
    python -m spacy download es_core_news_md

------------------------------------------------------------------------

# 🚀 Flujo de Ejecución por Actividad

## 🔹 Actividad 1 -- Clasificación Jurídica con BERT

Entrenamiento:

    python Actividad_1/entrenamiento_justia.py

Evaluación:

    python Actividad_1/evaluacion_precision.py --texto "Texto de prueba aquí"

------------------------------------------------------------------------

## 🔹 Actividad 2 -- Extracción de Entidades (NER)

Ejecución:

    python Actividad_2/analisis_ner.py

Resultado:\
HTML con entidades resaltadas y estadísticas.

------------------------------------------------------------------------

## 🔹 Actividad 3 -- Sistema RAG Jurídico

Procesar PDFs:

    python Actividad_3/procesar_pdfs.py

Construir índice:

    python Actividad_3/construir_indice.py

Realizar preguntas:

    python Actividad_3/preguntar.py

------------------------------------------------------------------------

## 🔹 Actividad 4 -- Clustering Temático con Embeddings

Ejecución:

    python Actividad_4/clustering_tematicas.py

Resultado: - Clusters generados con KMeans - Visualización con t-SNE -
Archivo CSV con agrupamientos

------------------------------------------------------------------------

# 🧠 Metodologías Aplicadas

-   Fine-tuning con Transformers (BERT)
-   Named Entity Recognition (spaCy)
-   Retrieval-Augmented Generation (RAG)
-   Embeddings semánticos (SentenceTransformers)
-   Clustering no supervisado (KMeans)
-   Reducción dimensional (t-SNE)

------------------------------------------------------------------------

# 💻 Consideraciones Técnicas

-   El entrenamiento se ejecutó en CPU (GPU AMD no compatible con CUDA).
-   Para datasets pequeños (200 fragmentos) el rendimiento en CPU es
    suficiente.
-   Algunos modelos se descargan la primera vez desde Hugging Face.
-   El clustering no utiliza etiquetas durante el entrenamiento
    (aprendizaje no supervisado).

------------------------------------------------------------------------

# 📈 Resultados Generales

El proyecto demuestra:

-   Clasificación automática con alta precisión.
-   Extracción efectiva de entidades jurídicas.
-   Recuperación contextual mediante RAG.
-   Agrupamiento temático coherente con las categorías reales.

Esto permite simular componentes clave de un sistema inteligente de
análisis jurídico automatizado.
