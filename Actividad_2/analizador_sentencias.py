import json
import os
import sys
import webbrowser
import spacy
from collections import Counter
from spacy.matcher import Matcher
from spacy.tokens import Span
from spacy.util import filter_spans
from spacy import displacy

# ==========================================
# CONFIGURACIÓN DE RUTAS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "sentencias.json")
RESULTADOS_DIR = os.path.join(BASE_DIR, "resultados")
OUTPUT_HTML = os.path.join(RESULTADOS_DIR, "analisis_completo.html")
MODELO = "es_core_news_md"

# Crear carpeta resultados si no existe
os.makedirs(RESULTADOS_DIR, exist_ok=True)

# ==========================================
# COLORES HTML
# ==========================================

COLORS_HTML = {
    "NORMA": "#1f77b4",
    "DELITO": "#d62728",
    "VIOLENCIA": "#9467bd",
    "JURISDICCION": "#2ca02c",
    "PER": "#ffdd57",
    "DATE": "#ff7f0e"
}

# ==========================================
# VALIDAR JSON
# ==========================================

if not os.path.exists(JSON_PATH):
    print(f"❌ No existe {JSON_PATH}")
    sys.exit(1)

try:
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        sentencias = json.load(f)
except json.JSONDecodeError:
    print("❌ JSON mal formado.")
    sys.exit(1)

print("✅ JSON validado correctamente.")

# ==========================================
# CARGAR MODELO
# ==========================================

try:
    nlp = spacy.load(MODELO)
except OSError:
    print(f"❌ Instala el modelo: python -m spacy download {MODELO}")
    sys.exit(1)

print("✅ Modelo cargado.")

# ==========================================
# ENTITYRULER
# ==========================================

ruler = nlp.add_pipe("entity_ruler", before="ner")

patterns = [
    {"label": "DELITO", "pattern": "hurto agravado"},
    {"label": "DELITO", "pattern": "lesiones personales"},
    {"label": "DELITO", "pattern": "feminicidio"},
    {"label": "VIOLENCIA", "pattern": "violencia intrafamiliar"},
    {"label": "JURISDICCION", "pattern": "Corte Constitucional de Colombia"},
    {"label": "JURISDICCION", "pattern": "Procuraduría General de la Nación"},
    {"label": "JURISDICCION", "pattern": "Tribunal Superior de Medellín"},
    {"label": "JURISDICCION", "pattern": "Tribunal Superior de Cartagena"},
    {"label": "JURISDICCION", "pattern": "Juzgado Penal Municipal de Bogotá"},
    {"label": "JURISDICCION", "pattern": "Juzgado Penal del Circuito de Pereira"},
    {"label": "JURISDICCION", "pattern": "Juzgado de Familia de Bucaramanga"},
    {"label": "JURISDICCION", "pattern": "Juzgado Laboral del Circuito de Barranquilla"},
    {"label": "JURISDICCION", "pattern": "Superintendencia de Industria y Comercio"},
]

ruler.add_patterns(patterns)

# ==========================================
# MATCHER PARA NORMAS
# ==========================================

matcher = Matcher(nlp.vocab)

matcher.add("NORMA_LEY", [[
    {"LOWER": "ley"},
    {"IS_DIGIT": True},
    {"LOWER": "de"},
    {"IS_DIGIT": True}
]])

matcher.add("NORMA_ARTICULO", [[
    {"LOWER": {"IN": ["artículo", "articulo"]}},
    {"IS_DIGIT": True}
]])

matcher.add("NORMA_CODIGO", [[
    {"LOWER": {"IN": ["código", "codigo"]}},
    {"LOWER": {"IN": ["penal", "civil"]}},
    {"LOWER": {"IN": ["colombiano", "colombiana"]}, "OP": "?"}
]])


# ==========================================
# PROCESAMIENTO + ESTADÍSTICAS
# ==========================================

docs_procesados = []
contador_entidades = Counter()

for sentencia in sentencias:
    doc = nlp(sentencia["texto"])
    matches = matcher(doc)

    nuevas_entidades = list(doc.ents)

    for _, start, end in matches:
        span = Span(doc, start, end, label="NORMA")
        nuevas_entidades.append(span)

    entidades_limpias = [ent for ent in nuevas_entidades if ent.label_ != "MISC"]
    doc.ents = filter_spans(entidades_limpias)

    # Contar entidades
    for ent in doc.ents:
        contador_entidades[ent.label_] += 1

    docs_procesados.append(doc)

total_entidades = sum(contador_entidades.values())

# ==========================================
# GENERAR HTML
# ==========================================

opciones = {
    "ents": list(COLORS_HTML.keys()),
    "colors": COLORS_HTML
}

# --------- ESTADÍSTICAS VISUALES ---------

estadisticas_html = f"""
<section class="estadisticas">
    <div class="card">
        <h3>Sentencias Analizadas</h3>
        <p>{len(sentencias)}</p>
    </div>
    <div class="card">
        <h3>Total Entidades Detectadas</h3>
        <p>{total_entidades}</p>
    </div>
</section>
"""

# Tabla de conteo
tabla_html = """
<section class="tabla-estadisticas">
<h2>Resumen por Tipo de Entidad</h2>
<table>
<tr>
<th>Tipo</th>
<th>Cantidad</th>
</tr>
"""

for tipo, cantidad in contador_entidades.items():
    tabla_html += f"<tr><td>{tipo}</td><td>{cantidad}</td></tr>"

tabla_html += "</table></section>"

# --------- SENTENCIAS ---------

html_contenido = ""

for i, doc in enumerate(docs_procesados):
    html_contenido += f"<section class='sentencia'>"
    html_contenido += f"<h2>Sentencia {i+1}</h2>"
    html_contenido += displacy.render(doc, style="ent", options=opciones)
    html_contenido += "</section>"

# --------- HTML FINAL ---------

html_final = f"""
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Análisis Jurídico NER</title>
<link rel="stylesheet" href="styles.css">
</head>
<body>

<header>
    <h1>Análisis de Sentencias Jurídicas</h1>
    <p>Extracción automática de entidades con spaCy</p>
</header>

{estadisticas_html}
{tabla_html}
{html_contenido}

</body>
</html>
"""

with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
    f.write(html_final)

print("🎉 HTML con estadísticas generado correctamente.")

webbrowser.open(f"file://{OUTPUT_HTML}")
