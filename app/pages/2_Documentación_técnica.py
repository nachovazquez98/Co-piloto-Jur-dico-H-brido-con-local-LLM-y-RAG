"""Página "Documentación técnica": arquitectura, flujo de análisis, modelos, fundamentos, límites y evaluación
(la final, en la partición de prueba, y la del modo público). Lee los resultados guardados en
evaluacion/resultados/; no ejecuta mediciones."""

from __future__ import annotations

import importlib
import json
import statistics
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
importlib.import_module("arranque")  # ruta de src/ y modo de ejecución, antes de copiloto_juridico

from copiloto_juridico import config  # noqa: E402
from copiloto_juridico.ayudas import AVISO_LEGAL, FUNDAMENTOS  # noqa: E402
from copiloto_juridico.datos.indice import MANIFEST  # noqa: E402
from copiloto_juridico.evaluacion.reporte import ultimo_resultado  # noqa: E402
from copiloto_juridico.pipeline import DESCRIPCION_PASOS, PASOS  # noqa: E402

st.set_page_config(page_title="Documentación técnica · Co-piloto Jurídico", page_icon="⚖️", layout="wide")
from ui_common import inject_css  # noqa: E402

inject_css()
llm = config.LLMSettings()
NEURONAS_DIARIAS = 10_000


def _manifiesto() -> dict:
    try:
        return json.loads((config.INDICE_DIR / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _familias() -> tuple[int, int]:
    """(familias de delito, tipos del portal) de la tabla tipo → familia."""
    try:
        f = pd.read_csv(config.FAMILIAS_CSV)
        return f["familia"].nunique(), len(f)
    except (OSError, KeyError, ValueError):
        return 0, 0


def _tablas(datos: dict) -> None:
    for nombre, tabla in datos.get("tablas", {}).items():
        if not tabla.get("diagnostico"):
            st.markdown(f"**{nombre}**")
            st.dataframe(pd.DataFrame(tabla["filas"], columns=tabla["columnas"]), hide_index=True, width="stretch")


def _origen(datos: dict) -> str:
    particion = (datos.get("parametros") or {}).get("particion")
    return (f"{datos['fecha'][:10]} · commit {datos['commit']}" + (f" · partición de {particion}" if particion else "")
            + f" · modelo {datos.get('modelo_llm', '—')}"
            + (" · BORRADOR: no reportable" if datos.get("borrador") else ""))


m = _manifiesto()
n_familias, n_tipos = _familias()

st.title("Documentación técnica")
st.markdown("Esta página describe la arquitectura del sistema, sus modelos, sus controles de calidad y la evaluación "
            "de sus resultados. El uso del sistema y la interpretación jurídica de los resultados se exponen en la "
            "página **Guía jurídica**.")

st.header("Arquitectura")
st.markdown("El sistema aplica generación aumentada por recuperación (RAG) con búsqueda híbrida: un índice semántico "
            "y uno léxico localizan las sentencias semejantes a la consulta, y un modelo de lenguaje extrae los "
            "conceptos de la consulta y redacta la síntesis exclusivamente con las fichas de esas sentencias. El "
            "proceso se organiza en cinco fases.")
st.table(pd.DataFrame([
    {"Fase": "I · II. Corpus",
     "Descripción": "Descarga de las sentencias públicas de las Salas Penales (PDF) desde el portal del STJ, con "
                    "validación de que cada documento corresponda a la resolución esperada, y depuración con "
                    "expresiones regulares del VISTOS a los puntos resolutivos. "
                    + (f"{m['num_docs']:,} sentencias en {n_familias} familias de delito, que agrupan {n_tipos} "
                       "tipos del portal." if m.get("num_docs") and n_familias else "")},
    {"Fase": "III. Índice",
     "Descripción": f"Fragmentos de {config.CHUNK_SIZE_CHARS:,} caracteres con traslape de "
                    f"{m.get('chunk_overlap', 200)}; "
                    + (f"{m['num_chunks']:,} embeddings de {m['dim']} dimensiones " if m.get("num_chunks") else
                       "embeddings ")
                    + f"(`{config.EMBEDDING_MODEL_NAME.split('/')[-1]}`) e índice léxico BM25."},
    {"Fase": "IV. Análisis",
     "Descripción": "Cinco pasos por consulta: conceptos clave, clasificación, búsqueda híbrida, fichas verificadas "
                    "y síntesis con citas verificadas."},
    {"Fase": "V. Evaluación",
     "Descripción": "Referencia externa (categoría del STJ) y reglas sobre el texto; código y datos congelados; la "
                    "partición de prueba se mide una sola vez."},
]).set_index("Fase"))

st.header("Flujo de análisis por consulta")
for n, (clave, titulo) in enumerate(PASOS, 1):
    st.markdown(f"**{n}. {titulo}.** {DESCRIPCION_PASOS[clave]}")

st.header("Modos de ejecución")
st.markdown("La aplicación es una sola y ofrece la misma funcionalidad en dos modos. En el **modo privado** "
            "(predeterminado), el modelo de lenguaje se ejecuta en el propio equipo con Ollama, la búsqueda semántica "
            "emplea ChromaDB y la descripción del caso no sale del equipo. En el **modo público**, el que se publica "
            "en línea, los conceptos y la síntesis los elabora Gemma 4 en Cloudflare Workers AI, la búsqueda semántica"
            " es exacta con NumPy, los ejemplos se presentan ya analizados y cada sesión admite un número limitado de "
            "análisis. El modo público se activa con la variable `COPILOTO_MODO_PUBLICO` o con la credencial del "
            "servicio en los secretos de Streamlit (`app/arranque.py`); las fichas y el corpus son los mismos en ambos"
            " modos.")

st.header("Modelos")
st.table(pd.DataFrame([
    {"Función": "Conceptos clave y síntesis", "Modo privado (local)": "`llama3.1:8b` (Ollama)",
     "Modo público (en línea)": "Gemma 4, `gemma-4-26b-a4b-it` (Cloudflare Workers AI)"},
    {"Función": "Fichas de las sentencias", "Modo privado (local)":
        "`llama3.1:8b`, precalculadas; `qwen2.5:7b` como respaldo", "Modo público (en línea)": "Las mismas fichas"},
    {"Función": "Embeddings", "Modo privado (local)": f"`{config.EMBEDDING_MODEL_NAME.split('/')[-1]}`",
     "Modo público (en línea)": "El mismo modelo, en media precisión"},
    {"Función": "Búsqueda semántica", "Modo privado (local)": "ChromaDB (índice HNSW)",
     "Modo público (en línea)": "Búsqueda exacta con NumPy"},
    {"Función": "Lector de contraste (solo evaluación)", "Modo privado (local)": "`gemma2:9b`",
     "Modo público (en línea)": "—"},
]).set_index("Función"))

st.header("Fundamentos técnicos")
for titulo, texto in FUNDAMENTOS.items():
    with st.expander(titulo):
        st.markdown(texto)

st.header("Límites de tamaño")
st.table(pd.DataFrame([
    {"Límite": "Modelo de embeddings", "Valor": "512 tokens",
     "Tratamiento": f"Cada sentencia se divide en fragmentos de {config.CHUNK_SIZE_CHARS:,} caracteres (≈ 400 "
                    "tokens); las sentencias penales se indexan completas."},
    {"Límite": "Ventana de contexto del modelo que elabora las fichas", "Valor": f"{llm.num_ctx:,} tokens",
     "Tratamiento": f"Admite ≈ {llm.max_context_chars:,} caracteres. La sentencia que excede ese límite no se "
                    "resume: se envían el inicio, el estudio de los agravios y los puntos resolutivos."},
    {"Límite": "PDF", "Valor": "sin límite",
     "Tratamiento": "Se leen todas las páginas. Una parte del corpus se procesó con anterioridad mediante muestreo "
                    "de páginas; esas sentencias lo indican en su texto («páginas omitidas»)."},
]).set_index("Límite"))

st.header("Evaluación")
st.markdown("No se contó con anotadores expertos. La referencia se construyó de forma automática e independiente del "
            "sistema: la familia del delito proviene de la categoría que el STJ asignó en su portal; el acto "
            "impugnado, el apelante y el sentido del fallo, de reglas aplicadas al texto. Se examinó además un "
            "lector de contraste de otra familia de modelos (`gemma2:9b`): su exactitud frente a la categoría del "
            "STJ fue de 0.742, inferior al criterio de 0.80 fijado antes de la medición, por lo que la referencia no "
            "incorpora sus juicios. Las métricas finales se midieron una sola vez en la partición de prueba, con el "
            "código y los datos congelados (`evaluacion/resultados/`); lo no medido figura como «por medir».")
for comando, titulo in (("recuperacion", "Clasificación y recuperación"), ("qc", "Controles de calidad"),
                        ("fichas-referencia", "Calidad de la ficha"), ("esfuerzo", "Esfuerzo para encontrar precedentes"),
                        ("latencia", "Tiempo por consulta")):
    datos = ultimo_resultado(comando, particion=None if comando == "latencia" else "prueba")
    st.subheader(titulo)
    if datos is None:
        st.markdown(f"Por medir (`python -m copiloto_juridico.evaluacion {comando}`).")
        continue
    st.caption(f"{datos['fecha'][:10]} · commit {datos['commit']} · {datos.get('n_consultas', '—')} consultas"
               + (" · BORRADOR: no reportable" if datos.get("borrador") else ""))
    _tablas(datos)

st.header("Evaluación del modo público")
st.markdown("El modo público sustituye dos componentes del modo privado: la búsqueda semántica se "
            "realiza de forma exacta con NumPy, en lugar de ChromaDB, porque el servicio gratuito de alojamiento "
            "admite 2.7 GB de memoria; y los conceptos y la síntesis los elabora Gemma 4. Cada sustitución se midió "
            "en la partición de desarrollo con comparaciones pareadas (bootstrap) frente al modo privado; "
            "el criterio de adopción fue no empeorar de forma significativa ninguna métrica. En la comparación de "
            "modelos, la referencia se amplió con los precedentes que muestra cada uno y que carecían de juicio: de "
            "otro modo se contarían como no pertinentes (columna «precedentes sin juicio»).")
for comando, titulo in (("version-web", "Búsqueda exacta y media precisión frente a ChromaDB"),
                        ("version-web-llm", "Gemma 4 frente a llama3.1:8b"),
                        ("robustez", "Consultas difíciles con Gemma 4")):
    datos = ultimo_resultado(comando)
    st.subheader(titulo)
    if datos is None or (comando == "robustez" and not str(datos.get("modelo_llm", "")).startswith("@cf/")):
        st.markdown("Sin medición guardada.")
        continue
    st.caption(_origen(datos))
    _tablas(datos)

st.subheader("Costo y tiempo por análisis")
archivos = sorted(config.RESULTADOS_DIR.glob("*_neuronas-web.jsonl")) if config.RESULTADOS_DIR.exists() else []
filas = [json.loads(linea) for linea in archivos[-1].read_text(encoding="utf-8").splitlines()
         if linea.strip()] if archivos else []
filas = [f for f in filas if "ejemplo" in f and f.get("neuronas") is not None]
if filas:
    neuronas = [f["neuronas"] for f in filas]
    segundos = [f["segundos"] for f in filas]
    st.markdown(f"En {len(filas)} análisis de los ejemplos de la aplicación, cada uno consumió entre "
                f"{min(neuronas):.1f} y {max(neuronas):.1f} neuronas de Workers AI (mediana {statistics.median(neuronas):.1f}) en dos "
                f"llamadas al modelo, y tardó una mediana de {statistics.median(segundos):.1f} s. La cuota gratuita "
                f"de {NEURONAS_DIARIAS:,} neuronas diarias admite unos {int(NEURONAS_DIARIAS // max(neuronas))} "
                "análisis. La tarifa de Gemma 4 es de 9,091 neuronas por millón de tokens de entrada y 27,273 por "
                "millón de salida; la de `llama-3.1-8b-instruct`, que Cloudflare declaró obsoleto, es de 25,608 y "
                "75,147 ([tarifas de Workers AI](https://developers.cloudflare.com/workers-ai/platform/pricing/)).")
    st.caption(f"Resultado {archivos[-1].name} (`app/medir_neuronas.py`).")
else:
    st.markdown("Sin medición guardada.")

st.header("Limitaciones técnicas")
st.markdown("""
- La referencia proviene de la categoría del STJ y de reglas sobre el texto, no de la calificación de expertos; la
  etiqueta de relevancia por reglas tuvo una concordancia baja con el lector de contraste en el corpus anterior.
- La precisión del fundamento legal está limitada por el modelo de 8 mil millones de parámetros: ni el prompt ni la
  lectura de la parte considerativa la mejoraron.
- El modo público se evaluó en la partición de desarrollo; la medición única de la partición de prueba
  corresponde al modo privado.
- Una sentencia que excede la ventana de contexto se procesa parcialmente (inicio, estudio de los agravios y puntos
  resolutivos), y los documentos digitalizados sin capa de texto no se procesan (no se aplica reconocimiento óptico
  de caracteres).
""")

st.divider()
st.caption(AVISO_LEGAL)
